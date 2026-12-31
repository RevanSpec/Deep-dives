//! bitnet.rs — Moteur CPU *from scratch* pour `microsoft/bitnet-b1.58-2B-4T-gguf` (`I2_S` mmap).
//! Architecture réelle : 30 couches, D=2560, FFN=6912 (ReLU²·up), GQA 4:1 (20Q / 5KV, HD=128),
//! attn_sub_norm & ffn_sub_norm, poids ternaires 2-bit I2_S {-1, 0, +1} (zéro multiplication float
//! dans la boucle interne !), embeddings F16 liés (vocab=128256).

use crate::gguf::GgufFile;
use crate::qwen2::rms_norm_cpu;
use half::f16;
use rayon::prelude::*;

pub const BITNET_LAYERS: usize = 30;
pub const BITNET_DIM: usize = 2560;
pub const BITNET_FFN: usize = 6912;
pub const BITNET_HEADS: usize = 20;
pub const BITNET_KV_HEADS: usize = 5;
pub const BITNET_HD: usize = 128;
pub const BITNET_KV_DIM: usize = BITNET_KV_HEADS * BITNET_HD; // 640
pub const BITNET_ROPE_THETA: f32 = 500_000.0;
pub const BITNET_RMS_EPS: f32 = 1e-5;

/// GEMV BitNet I2_S exact (128 poids ternaires dans 32 octets, 4 voies de 2 bits par octet).
/// Zéro multiplication float dans la boucle interne : uniquement additions/soustractions + scale final !
pub fn gemv_i2_s_cpu(packed: &[u8], scale: f32, x: &[f32], out: &mut [f32], cols: usize) {
    let row_bytes = cols / 4;
    let n_groups = cols / 128;
    const LUT: [f32; 4] = [-1.0, 0.0, 1.0, 0.0];
    out.par_iter_mut().enumerate().for_each(|(r, yr)| {
        let row = &packed[r * row_bytes..(r + 1) * row_bytes];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for g in 0..n_groups {
            let gp = &row[g * 32..(g + 1) * 32];
            let xg = &x[g * 128..(g + 1) * 128];
            for j in 0..32 {
                let b = gp[j] as usize;
                s0 += LUT[(b >> 6) & 3] * xg[j];
                s1 += LUT[(b >> 4) & 3] * xg[j + 32];
                s2 += LUT[(b >> 2) & 3] * xg[j + 64];
                s3 += LUT[b & 3] * xg[j + 96];
            }
        }
        *yr = ((s0 + s1) + (s2 + s3)) * scale;
    });
}

#[inline]
fn apply_rope_bitnet(vec: &mut [f32], n_heads: usize, pos: usize) {
    let half = BITNET_HD / 2;
    for h in 0..n_heads {
        let off = h * BITNET_HD;
        for i in 0..half {
            let freq = BITNET_ROPE_THETA.powf(-2.0 * (i as f32) / (BITNET_HD as f32));
            let ang = (pos as f32) * freq;
            let (sn, cs) = ang.sin_cos();
            let x0 = vec[off + i];
            let x1 = vec[off + half + i];
            vec[off + i] = x0 * cs - x1 * sn;
            vec[off + half + i] = x0 * sn + x1 * cs;
        }
    }
}

pub struct BitNetKvCache {
    pub k: Vec<Vec<f32>>, // [30][max_seq * 640]
    pub v: Vec<Vec<f32>>,
}

impl BitNetKvCache {
    pub fn new(max_seq: usize) -> Self {
        Self {
            k: (0..BITNET_LAYERS).map(|_| vec![0.0f32; max_seq * BITNET_KV_DIM]).collect(),
            v: (0..BITNET_LAYERS).map(|_| vec![0.0f32; max_seq * BITNET_KV_DIM]).collect(),
        }
    }
    pub fn clear(&mut self) {
        for l in 0..BITNET_LAYERS {
            self.k[l].fill(0.0);
            self.v[l].fill(0.0);
        }
    }
}

pub struct BitNet2BCpu<'a> {
    pub gguf: &'a GgufFile,
}

impl<'a> BitNet2BCpu<'a> {
    pub fn new(gguf: &'a GgufFile) -> Self {
        Self { gguf }
    }

    /// Forward complet d'un token sur les 30 couches BitNet 1.58-bit `I2_S` (ou `n_layers` si sous-ensemble).
    pub fn forward_token(
        &self,
        token_id: usize,
        pos: usize,
        cache: &mut BitNetKvCache,
        n_layers_run: usize,
    ) -> Result<Vec<f32>, String> {
        let emb_bytes = self.gguf.tensor_bytes("token_embd.weight")?;
        let mut x = vec![0.0f32; BITNET_DIM];
        let row_off = token_id * BITNET_DIM * 2;
        for d in 0..BITNET_DIM {
            let b0 = emb_bytes[row_off + d * 2];
            let b1 = emb_bytes[row_off + d * 2 + 1];
            x[d] = f16::from_le_bytes([b0, b1]).to_f32();
        }

        let mut xn = vec![0.0f32; BITNET_DIM];
        let mut q = vec![0.0f32; BITNET_DIM];
        let mut k = vec![0.0f32; BITNET_KV_DIM];
        let mut v = vec![0.0f32; BITNET_KV_DIM];
        let mut attn_out = vec![0.0f32; BITNET_DIM];
        let mut attn_normed = vec![0.0f32; BITNET_DIM];
        let mut proj = vec![0.0f32; BITNET_DIM];
        let mut gate = vec![0.0f32; BITNET_FFN];
        let mut up = vec![0.0f32; BITNET_FFN];
        let mut ffn_normed = vec![0.0f32; BITNET_FFN];

        let layers = n_layers_run.min(BITNET_LAYERS);
        let group = BITNET_HEADS / BITNET_KV_HEADS;
        let inv_sqrt_hd = 1.0f32 / (BITNET_HD as f32).sqrt();
        let seq_len = pos + 1;

        for l in 0..layers {
            let pfx = format!("blk.{l}");
            rms_norm_cpu(&x, self.gguf.tensor_f32(&format!("{pfx}.attn_norm.weight"))?, &mut xn, BITNET_RMS_EPS);

            let (wq, sq) = self.gguf.tensor_i2_s(&format!("{pfx}.attn_q.weight"))?;
            let (wk, sk) = self.gguf.tensor_i2_s(&format!("{pfx}.attn_k.weight"))?;
            let (wv, sv) = self.gguf.tensor_i2_s(&format!("{pfx}.attn_v.weight"))?;
            gemv_i2_s_cpu(wq, sq, &xn, &mut q, BITNET_DIM);
            gemv_i2_s_cpu(wk, sk, &xn, &mut k, BITNET_DIM);
            gemv_i2_s_cpu(wv, sv, &xn, &mut v, BITNET_DIM);

            apply_rope_bitnet(&mut q, BITNET_HEADS, pos);
            apply_rope_bitnet(&mut k, BITNET_KV_HEADS, pos);

            let kv_off = pos * BITNET_KV_DIM;
            cache.k[l][kv_off..kv_off + BITNET_KV_DIM].copy_from_slice(&k);
            cache.v[l][kv_off..kv_off + BITNET_KV_DIM].copy_from_slice(&v);

            attn_out.fill(0.0);
            for h in 0..BITNET_HEADS {
                let kvh = h / group;
                let qh = &q[h * BITNET_HD..(h + 1) * BITNET_HD];
                let mut scores = vec![0.0f32; seq_len];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kh = &cache.k[l][t * BITNET_KV_DIM + kvh * BITNET_HD..t * BITNET_KV_DIM + (kvh + 1) * BITNET_HD];
                    let mut dot = 0.0f32;
                    for d in 0..BITNET_HD { dot += qh[d] * kh[d]; }
                    let s = dot * inv_sqrt_hd;
                    scores[t] = s;
                    if s > max_s { max_s = s; }
                }
                let mut sum_e = 0.0f32;
                for t in 0..seq_len {
                    let e = (scores[t] - max_s).exp();
                    scores[t] = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e;
                let ah = &mut attn_out[h * BITNET_HD..(h + 1) * BITNET_HD];
                for t in 0..seq_len {
                    let w = scores[t] * inv_e;
                    let vh = &cache.v[l][t * BITNET_KV_DIM + kvh * BITNET_HD..t * BITNET_KV_DIM + (kvh + 1) * BITNET_HD];
                    for d in 0..BITNET_HD { ah[d] += w * vh[d]; }
                }
            }

            // BitNet attn_sub_norm before attn_output
            rms_norm_cpu(&attn_out, self.gguf.tensor_f32(&format!("{pfx}.attn_sub_norm.weight"))?, &mut attn_normed, BITNET_RMS_EPS);
            let (wo, so) = self.gguf.tensor_i2_s(&format!("{pfx}.attn_output.weight"))?;
            gemv_i2_s_cpu(wo, so, &attn_normed, &mut proj, BITNET_DIM);
            for i in 0..BITNET_DIM { x[i] += proj[i]; }

            // FFN: RMSNorm -> gate & up -> ReLU^2(gate) * up -> ffn_sub_norm -> down
            rms_norm_cpu(&x, self.gguf.tensor_f32(&format!("{pfx}.ffn_norm.weight"))?, &mut xn, BITNET_RMS_EPS);
            let (wg, sg) = self.gguf.tensor_i2_s(&format!("{pfx}.ffn_gate.weight"))?;
            let (wu, su) = self.gguf.tensor_i2_s(&format!("{pfx}.ffn_up.weight"))?;
            gemv_i2_s_cpu(wg, sg, &xn, &mut gate, BITNET_DIM);
            gemv_i2_s_cpu(wu, su, &xn, &mut up, BITNET_DIM);
            for i in 0..BITNET_FFN {
                let g = gate[i].max(0.0);
                gate[i] = (g * g) * up[i];
            }
            rms_norm_cpu(&gate, self.gguf.tensor_f32(&format!("{pfx}.ffn_sub_norm.weight"))?, &mut ffn_normed, BITNET_RMS_EPS);
            let (wd, sd) = self.gguf.tensor_i2_s(&format!("{pfx}.ffn_down.weight"))?;
            gemv_i2_s_cpu(wd, sd, &ffn_normed, &mut proj, BITNET_FFN);
            for i in 0..BITNET_DIM { x[i] += proj[i]; }
        }

        rms_norm_cpu(&x, self.gguf.tensor_f32("output_norm.weight")?, &mut xn, BITNET_RMS_EPS);
        Ok(xn)
    }
}
