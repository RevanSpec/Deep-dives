//! mamba.rs — Moteur CPU *from scratch* pour `state-spaces/mamba-130m-hf` (SafeTensors F32 mmap).
//! Architecture réelle : 24 couches Mamba S6, d_model=768, d_inner=1536, d_state=16,
//! dt_rank=48, conv_kernel=4, RMSNorm eps=1e-5, SiLU, vocab=50280.

use crate::safetensors::SafeTensorsFile;
use rayon::prelude::*;

pub const MAMBA_LAYERS: usize = 24;
pub const MAMBA_DIM: usize = 768;
pub const MAMBA_INNER: usize = 1536;
pub const MAMBA_STATE: usize = 16;
pub const MAMBA_DT_RANK: usize = 48;
pub const MAMBA_CONV_K: usize = 4;
pub const MAMBA_VOCAB: usize = 50280;
pub const MAMBA_RMS_EPS: f32 = 1e-5;

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn matvec_f32_par(w: &[f32], x: &[f32], bias: Option<&[f32]>, out: &mut [f32], cols: usize) {
    out.par_iter_mut().enumerate().for_each(|(r, y)| {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let ch = cols / 4;
        for i in 0..ch {
            let j = i * 4;
            s0 += row[j] * x[j];
            s1 += row[j + 1] * x[j + 1];
            s2 += row[j + 2] * x[j + 2];
            s3 += row[j + 3] * x[j + 3];
        }
        let mut s = (s0 + s1) + (s2 + s3);
        for j in (ch * 4)..cols {
            s += row[j] * x[j];
        }
        *y = s + bias.map_or(0.0, |b| b[r]);
    });
}

fn matvec_f32_seq(w: &[f32], x: &[f32], bias: Option<&[f32]>, out: &mut [f32], cols: usize) {
    let ch = cols / 4;
    for (r, y) in out.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for i in 0..ch {
            let j = i * 4;
            s0 += row[j] * x[j];
            s1 += row[j + 1] * x[j + 1];
            s2 += row[j + 2] * x[j + 2];
            s3 += row[j + 3] * x[j + 3];
        }
        let mut s = (s0 + s1) + (s2 + s3);
        for j in (ch * 4)..cols {
            s += row[j] * x[j];
        }
        *y = s + bias.map_or(0.0, |b| b[r]);
    }
}

pub struct MambaState {
    pub conv_state: Vec<Vec<f32>>, // [24][1536 * 4]
    pub ssm_state: Vec<Vec<f32>>,  // [24][1536 * 16]
}

impl MambaState {
    pub fn new() -> Self {
        Self {
            conv_state: (0..MAMBA_LAYERS).map(|_| vec![0.0f32; MAMBA_INNER * MAMBA_CONV_K]).collect(),
            ssm_state: (0..MAMBA_LAYERS).map(|_| vec![0.0f32; MAMBA_INNER * MAMBA_STATE]).collect(),
        }
    }
    pub fn reset(&mut self) {
        for l in 0..MAMBA_LAYERS {
            self.conv_state[l].fill(0.0);
            self.ssm_state[l].fill(0.0);
        }
    }
}

pub struct Mamba130MCpu<'a> {
    pub st: &'a SafeTensorsFile,
}

impl<'a> Mamba130MCpu<'a> {
    pub fn new(st: &'a SafeTensorsFile) -> Self {
        Self { st }
    }

    /// Exécute un pas récurrent O(1) complet sur les 24 couches Mamba S6.
    pub fn step_token(
        &self,
        token_id: usize,
        state: &mut MambaState,
        compute_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let emb = self.st.tensor_f32("backbone.embeddings.weight")?;
        let mut x = emb[token_id * MAMBA_DIM..(token_id + 1) * MAMBA_DIM].to_vec();
        let mut xn = vec![0.0f32; MAMBA_DIM];
        let mut xz = vec![0.0f32; MAMBA_INNER * 2];
        let mut x_conv = vec![0.0f32; MAMBA_INNER];
        let mut x_dbl = vec![0.0f32; MAMBA_DT_RANK + 2 * MAMBA_STATE];
        let mut dt = vec![0.0f32; MAMBA_INNER];
        let mut y_ssm = vec![0.0f32; MAMBA_INNER];
        let mut out_proj = vec![0.0f32; MAMBA_DIM];

        for l in 0..MAMBA_LAYERS {
            let pfx = format!("backbone.layers.{l}");
            // RMSNorm
            let nw = self.st.tensor_f32(&format!("{pfx}.norm.weight"))?;
            let ss: f32 = x.iter().map(|&v| v * v).sum();
            let inv = 1.0f32 / (ss / (MAMBA_DIM as f32) + MAMBA_RMS_EPS).sqrt();
            for i in 0..MAMBA_DIM {
                xn[i] = x[i] * inv * nw[i];
            }

            // in_proj: [3072, 768] -> x_branch[0..1536], z_branch[1536..3072]
            matvec_f32_par(
                self.st.tensor_f32(&format!("{pfx}.mixer.in_proj.weight"))?,
                &xn,
                None,
                &mut xz,
                MAMBA_DIM,
            );

            // Causal Depthwise Conv1D (k=4) + SiLU
            let conv_w = self.st.tensor_f32(&format!("{pfx}.mixer.conv1d.weight"))?;
            let conv_b = self.st.tensor_f32(&format!("{pfx}.mixer.conv1d.bias"))?;
            let cstate = &mut state.conv_state[l];
            for e in 0..MAMBA_INNER {
                let cs = &mut cstate[e * MAMBA_CONV_K..(e + 1) * MAMBA_CONV_K];
                cs[0] = cs[1];
                cs[1] = cs[2];
                cs[2] = cs[3];
                cs[3] = xz[e];
                let cw = &conv_w[e * MAMBA_CONV_K..(e + 1) * MAMBA_CONV_K];
                let v = cs[0] * cw[0] + cs[1] * cw[1] + cs[2] * cw[2] + cs[3] * cw[3] + conv_b[e];
                x_conv[e] = silu(v);
            }

            // x_proj: [80, 1536] -> dt_raw[0..48], B[48..64], C[64..80]
            matvec_f32_par(
                self.st.tensor_f32(&format!("{pfx}.mixer.x_proj.weight"))?,
                &x_conv,
                None,
                &mut x_dbl,
                MAMBA_INNER,
            );
            let dt_raw = &x_dbl[0..MAMBA_DT_RANK];
            let b_vec = &x_dbl[MAMBA_DT_RANK..MAMBA_DT_RANK + MAMBA_STATE];
            let c_vec = &x_dbl[MAMBA_DT_RANK + MAMBA_STATE..MAMBA_DT_RANK + 2 * MAMBA_STATE];

            // dt_proj: [1536, 48] + bias -> softplus
            matvec_f32_par(
                self.st.tensor_f32(&format!("{pfx}.mixer.dt_proj.weight"))?,
                dt_raw,
                Some(self.st.tensor_f32(&format!("{pfx}.mixer.dt_proj.bias"))?),
                &mut dt,
                MAMBA_DT_RANK,
            );

            // Selective SSM S6 scan (parallel across d_inner=1536 channels)
            let a_log = self.st.tensor_f32(&format!("{pfx}.mixer.A_log"))?;
            let d_skip = self.st.tensor_f32(&format!("{pfx}.mixer.D"))?;
            let z_branch = &xz[MAMBA_INNER..2 * MAMBA_INNER];
            let ssm_st = &mut state.ssm_state[l];

            y_ssm.par_iter_mut()
                .zip(ssm_st.par_chunks_mut(MAMBA_STATE))
                .enumerate()
                .for_each(|(e, (ye, h_e))| {
                    let dte = softplus(dt[e]);
                    let xe = x_conv[e];
                    let al = &a_log[e * MAMBA_STATE..(e + 1) * MAMBA_STATE];
                    let mut sum = 0.0f32;
                    for n in 0..MAMBA_STATE {
                        let a = -al[n].exp();
                        let da = (dte * a).exp();
                        let hn = da * h_e[n] + dte * b_vec[n] * xe;
                        h_e[n] = hn;
                        sum += hn * c_vec[n];
                    }
                    *ye = (sum + d_skip[e] * xe) * silu(z_branch[e]);
                });

            // out_proj: [768, 1536] + residual
            matvec_f32_par(
                self.st.tensor_f32(&format!("{pfx}.mixer.out_proj.weight"))?,
                &y_ssm,
                None,
                &mut out_proj,
                MAMBA_INNER,
            );
            for i in 0..MAMBA_DIM {
                x[i] += out_proj[i];
            }
        }

        // Final RMSNorm
        let nfw = self.st.tensor_f32("backbone.norm_f.weight")?;
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let inv = 1.0f32 / (ss / (MAMBA_DIM as f32) + MAMBA_RMS_EPS).sqrt();
        for i in 0..MAMBA_DIM {
            xn[i] = x[i] * inv * nfw[i];
        }

        if !compute_logits {
            return Ok((xn, Vec::new()));
        }
        let mut logits = vec![0.0f32; MAMBA_VOCAB];
        matvec_f32_par(emb, &xn, None, &mut logits, MAMBA_DIM);
        Ok((xn, logits))
    }

    /// Pas récurrent O(1) strictement mono-thread (zéro Rayon, pour concurrence 1 thread / requête).
    pub fn step_token_1t(
        &self,
        token_id: usize,
        state: &mut MambaState,
    ) -> Result<Vec<f32>, String> {
        let emb = self.st.tensor_f32("backbone.embeddings.weight")?;
        let mut x = emb[token_id * MAMBA_DIM..(token_id + 1) * MAMBA_DIM].to_vec();
        let mut xn = vec![0.0f32; MAMBA_DIM];
        let mut xz = vec![0.0f32; MAMBA_INNER * 2];
        let mut x_conv = vec![0.0f32; MAMBA_INNER];
        let mut x_dbl = vec![0.0f32; MAMBA_DT_RANK + 2 * MAMBA_STATE];
        let mut dt = vec![0.0f32; MAMBA_INNER];
        let mut y_ssm = vec![0.0f32; MAMBA_INNER];
        let mut out_proj = vec![0.0f32; MAMBA_DIM];

        for l in 0..MAMBA_LAYERS {
            let pfx = format!("backbone.layers.{l}");
            let nw = self.st.tensor_f32(&format!("{pfx}.norm.weight"))?;
            let ss: f32 = x.iter().map(|&v| v * v).sum();
            let inv = 1.0f32 / (ss / (MAMBA_DIM as f32) + MAMBA_RMS_EPS).sqrt();
            for i in 0..MAMBA_DIM {
                xn[i] = x[i] * inv * nw[i];
            }
            matvec_f32_seq(self.st.tensor_f32(&format!("{pfx}.mixer.in_proj.weight"))?, &xn, None, &mut xz, MAMBA_DIM);
            let conv_w = self.st.tensor_f32(&format!("{pfx}.mixer.conv1d.weight"))?;
            let conv_b = self.st.tensor_f32(&format!("{pfx}.mixer.conv1d.bias"))?;
            let cstate = &mut state.conv_state[l];
            for e in 0..MAMBA_INNER {
                let cs = &mut cstate[e * MAMBA_CONV_K..(e + 1) * MAMBA_CONV_K];
                cs[0] = cs[1]; cs[1] = cs[2]; cs[2] = cs[3]; cs[3] = xz[e];
                let cw = &conv_w[e * MAMBA_CONV_K..(e + 1) * MAMBA_CONV_K];
                let v = cs[0] * cw[0] + cs[1] * cw[1] + cs[2] * cw[2] + cs[3] * cw[3] + conv_b[e];
                x_conv[e] = silu(v);
            }
            matvec_f32_seq(self.st.tensor_f32(&format!("{pfx}.mixer.x_proj.weight"))?, &x_conv, None, &mut x_dbl, MAMBA_INNER);
            let dt_raw = &x_dbl[0..MAMBA_DT_RANK];
            let b_vec = &x_dbl[MAMBA_DT_RANK..MAMBA_DT_RANK + MAMBA_STATE];
            let c_vec = &x_dbl[MAMBA_DT_RANK + MAMBA_STATE..MAMBA_DT_RANK + 2 * MAMBA_STATE];
            matvec_f32_seq(
                self.st.tensor_f32(&format!("{pfx}.mixer.dt_proj.weight"))?,
                dt_raw,
                Some(self.st.tensor_f32(&format!("{pfx}.mixer.dt_proj.bias"))?),
                &mut dt,
                MAMBA_DT_RANK,
            );
            let a_log = self.st.tensor_f32(&format!("{pfx}.mixer.A_log"))?;
            let d_skip = self.st.tensor_f32(&format!("{pfx}.mixer.D"))?;
            let z_branch = &xz[MAMBA_INNER..2 * MAMBA_INNER];
            let ssm_st = &mut state.ssm_state[l];
            for e in 0..MAMBA_INNER {
                let dte = softplus(dt[e]);
                let xe = x_conv[e];
                let al = &a_log[e * MAMBA_STATE..(e + 1) * MAMBA_STATE];
                let h_e = &mut ssm_st[e * MAMBA_STATE..(e + 1) * MAMBA_STATE];
                let mut sum = 0.0f32;
                for n in 0..MAMBA_STATE {
                    let a = -al[n].exp();
                    let da = (dte * a).exp();
                    let hn = da * h_e[n] + dte * b_vec[n] * xe;
                    h_e[n] = hn;
                    sum += hn * c_vec[n];
                }
                y_ssm[e] = (sum + d_skip[e] * xe) * silu(z_branch[e]);
            }
            matvec_f32_seq(self.st.tensor_f32(&format!("{pfx}.mixer.out_proj.weight"))?, &y_ssm, None, &mut out_proj, MAMBA_INNER);
            for i in 0..MAMBA_DIM {
                x[i] += out_proj[i];
            }
        }
        let nfw = self.st.tensor_f32("backbone.norm_f.weight")?;
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let inv = 1.0f32 / (ss / (MAMBA_DIM as f32) + MAMBA_RMS_EPS).sqrt();
        for i in 0..MAMBA_DIM {
            xn[i] = x[i] * inv * nfw[i];
        }
        Ok(xn)
    }
}
