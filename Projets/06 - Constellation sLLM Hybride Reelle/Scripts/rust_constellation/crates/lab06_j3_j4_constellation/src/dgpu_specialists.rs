//! dgpu_specialists.rs — BitNet `I2_S` & Mamba `F32` sur dGPU `RTX A1000` (CUDA `lab06_llm_kernels.ptx`)
//! partageant le même `CudaContext` que `Qwen2CudaEngine` pour mesurer `P1 — Tout-dGPU`
//! (contention VRAM <= 6 144 MiB & sérialisation sur un seul GPU vs placement hybride P2/P3).

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use half::f16;
use lab06_loaders::bitnet::{
    BitNetKvCache, BITNET_DIM, BITNET_FFN, BITNET_HD, BITNET_HEADS, BITNET_KV_DIM,
    BITNET_KV_HEADS, BITNET_LAYERS, BITNET_RMS_EPS, BITNET_ROPE_THETA,
};
use lab06_loaders::gguf::GgufFile;
use lab06_loaders::mamba::{
    MambaState, MAMBA_CONV_K, MAMBA_DIM, MAMBA_DT_RANK, MAMBA_INNER, MAMBA_LAYERS, MAMBA_RMS_EPS,
    MAMBA_STATE,
};
use lab06_loaders::qwen2::rms_norm_cpu;
use lab06_loaders::safetensors::SafeTensorsFile;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

struct BitNetCudaLayer {
    wq: (CudaSlice<u8>, f32),
    wk: (CudaSlice<u8>, f32),
    wv: (CudaSlice<u8>, f32),
    wo: (CudaSlice<u8>, f32),
    wgate: (CudaSlice<u8>, f32),
    wup: (CudaSlice<u8>, f32),
    wdown: (CudaSlice<u8>, f32),
}

struct BitNetCudaScratch {
    d_x: CudaSlice<f32>,
    d_y: CudaSlice<f32>,
}

pub struct BitNetCudaEngine {
    stream: Arc<CudaStream>,
    f_i2s: CudaFunction,
    layers: Vec<BitNetCudaLayer>,
    pub layers_loaded: usize,
    pub vram_allocated_mib: f64,
    scratch: Mutex<BitNetCudaScratch>,
}

impl BitNetCudaEngine {
    pub fn load(
        ctx: Arc<CudaContext>,
        gguf: &GgufFile,
        ptx_path: &Path,
        n_layers: usize,
    ) -> Result<Self, String> {
        let layers_loaded = n_layers.min(BITNET_LAYERS);
        let stream = ctx.default_stream();
        let ptx_src = fs::read_to_string(ptx_path).map_err(|e| e.to_string())?;
        let module = ctx.load_module(Ptx::from_src(ptx_src)).map_err(|e| e.to_string())?;
        let f_i2s = module.load_function("gemv_i2_s_f32").map_err(|e| e.to_string())?;

        let mut total_bytes: usize = 0;
        let mut up = |name: &str| -> Result<(CudaSlice<u8>, f32), String> {
            let (packed, scale) = gguf.tensor_i2_s(name)?;
            total_bytes += packed.len();
            let d = stream.clone_htod(packed).map_err(|e| e.to_string())?;
            Ok((d, scale))
        };

        let mut layers = Vec::with_capacity(layers_loaded);
        for l in 0..layers_loaded {
            let pfx = format!("blk.{l}");
            layers.push(BitNetCudaLayer {
                wq: up(&format!("{pfx}.attn_q.weight"))?,
                wk: up(&format!("{pfx}.attn_k.weight"))?,
                wv: up(&format!("{pfx}.attn_v.weight"))?,
                wo: up(&format!("{pfx}.attn_output.weight"))?,
                wgate: up(&format!("{pfx}.ffn_gate.weight"))?,
                wup: up(&format!("{pfx}.ffn_up.weight"))?,
                wdown: up(&format!("{pfx}.ffn_down.weight"))?,
            });
        }
        let scratch = BitNetCudaScratch {
            d_x: stream.alloc_zeros::<f32>(BITNET_FFN).map_err(|e| e.to_string())?,
            d_y: stream.alloc_zeros::<f32>(BITNET_FFN).map_err(|e| e.to_string())?,
        };
        stream.synchronize().map_err(|e| e.to_string())?;

        Ok(Self {
            stream,
            f_i2s,
            layers,
            layers_loaded,
            vram_allocated_mib: (total_bytes as f64) / (1024.0 * 1024.0),
            scratch: Mutex::new(scratch),
        })
    }

    fn run_matvec(
        &self,
        sc: &mut BitNetCudaScratch,
        mat: &(CudaSlice<u8>, f32),
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) {
        self.stream.memcpy_htod(x, &mut sc.d_x.slice_mut(0..cols)).unwrap();
        let r_i = rows as i32;
        let c_i = cols as i32;
        let scale = mat.1;
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(4), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.f_i2s)
                .arg(&mat.0)
                .arg(&sc.d_x)
                .arg(&mut sc.d_y)
                .arg(&r_i)
                .arg(&c_i)
                .arg(&scale)
                .launch(cfg)
                .unwrap();
        }
        self.stream.memcpy_dtoh(&sc.d_y.slice(0..rows), out).unwrap();
    }

    pub fn forward_token(
        &self,
        gguf: &GgufFile,
        token_id: usize,
        pos: usize,
        cache: &mut BitNetKvCache,
    ) -> Result<Vec<f32>, String> {
        let mut sc = self.scratch.lock().unwrap();
        let emb_bytes = gguf.tensor_bytes("token_embd.weight")?;
        let mut x = vec![0.0f32; BITNET_DIM];
        let row_off = token_id * BITNET_DIM * 2;
        for d in 0..BITNET_DIM {
            x[d] = f16::from_le_bytes([emb_bytes[row_off + d * 2], emb_bytes[row_off + d * 2 + 1]]).to_f32();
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

        let group = BITNET_HEADS / BITNET_KV_HEADS;
        let inv_sqrt_hd = 1.0f32 / (BITNET_HD as f32).sqrt();
        let seq_len = pos + 1;
        let half = BITNET_HD / 2;

        for l in 0..self.layers_loaded {
            let ly = &self.layers[l];
            let pfx = format!("blk.{l}");
            rms_norm_cpu(&x, gguf.tensor_f32(&format!("{pfx}.attn_norm.weight"))?, &mut xn, BITNET_RMS_EPS);

            self.run_matvec(&mut sc, &ly.wq, &xn, &mut q, BITNET_DIM, BITNET_DIM);
            self.run_matvec(&mut sc, &ly.wk, &xn, &mut k, BITNET_KV_DIM, BITNET_DIM);
            self.run_matvec(&mut sc, &ly.wv, &xn, &mut v, BITNET_KV_DIM, BITNET_DIM);

            for h in 0..BITNET_HEADS {
                let off = h * BITNET_HD;
                for i in 0..half {
                    let ang = (pos as f32) * BITNET_ROPE_THETA.powf(-2.0 * (i as f32) / (BITNET_HD as f32));
                    let (sn, cs) = ang.sin_cos();
                    let x0 = q[off + i]; let x1 = q[off + half + i];
                    q[off + i] = x0 * cs - x1 * sn;
                    q[off + half + i] = x0 * sn + x1 * cs;
                }
            }
            for h in 0..BITNET_KV_HEADS {
                let off = h * BITNET_HD;
                for i in 0..half {
                    let ang = (pos as f32) * BITNET_ROPE_THETA.powf(-2.0 * (i as f32) / (BITNET_HD as f32));
                    let (sn, cs) = ang.sin_cos();
                    let x0 = k[off + i]; let x1 = k[off + half + i];
                    k[off + i] = x0 * cs - x1 * sn;
                    k[off + half + i] = x0 * sn + x1 * cs;
                }
            }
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
                for t in 0..seq_len { let e = (scores[t] - max_s).exp(); scores[t] = e; sum_e += e; }
                let inv_e = 1.0 / sum_e;
                let ah = &mut attn_out[h * BITNET_HD..(h + 1) * BITNET_HD];
                for t in 0..seq_len {
                    let w = scores[t] * inv_e;
                    let vh = &cache.v[l][t * BITNET_KV_DIM + kvh * BITNET_HD..t * BITNET_KV_DIM + (kvh + 1) * BITNET_HD];
                    for d in 0..BITNET_HD { ah[d] += w * vh[d]; }
                }
            }

            rms_norm_cpu(&attn_out, gguf.tensor_f32(&format!("{pfx}.attn_sub_norm.weight"))?, &mut attn_normed, BITNET_RMS_EPS);
            self.run_matvec(&mut sc, &ly.wo, &attn_normed, &mut proj, BITNET_DIM, BITNET_DIM);
            for i in 0..BITNET_DIM { x[i] += proj[i]; }

            rms_norm_cpu(&x, gguf.tensor_f32(&format!("{pfx}.ffn_norm.weight"))?, &mut xn, BITNET_RMS_EPS);
            self.run_matvec(&mut sc, &ly.wgate, &xn, &mut gate, BITNET_FFN, BITNET_DIM);
            self.run_matvec(&mut sc, &ly.wup, &xn, &mut up, BITNET_FFN, BITNET_DIM);
            for i in 0..BITNET_FFN {
                let g = gate[i].max(0.0);
                gate[i] = (g * g) * up[i];
            }
            rms_norm_cpu(&gate, gguf.tensor_f32(&format!("{pfx}.ffn_sub_norm.weight"))?, &mut ffn_normed, BITNET_RMS_EPS);
            self.run_matvec(&mut sc, &ly.wdown, &ffn_normed, &mut proj, BITNET_DIM, BITNET_FFN);
            for i in 0..BITNET_DIM { x[i] += proj[i]; }
        }
        rms_norm_cpu(&x, gguf.tensor_f32("output_norm.weight")?, &mut xn, BITNET_RMS_EPS);
        Ok(xn)
    }
}

struct MambaCudaLayer {
    in_proj: CudaSlice<f32>,
    out_proj: CudaSlice<f32>,
    x_proj: CudaSlice<f32>,
    dt_proj: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
}

struct MambaCudaScratch {
    d_x: CudaSlice<f32>,
    d_y: CudaSlice<f32>,
}

pub struct MambaCudaEngine {
    stream: Arc<CudaStream>,
    f_gemv: CudaFunction,
    layers: Vec<MambaCudaLayer>,
    pub vram_allocated_mib: f64,
    scratch: Mutex<MambaCudaScratch>,
}

impl MambaCudaEngine {
    pub fn load(ctx: Arc<CudaContext>, st: &SafeTensorsFile, ptx_path: &Path) -> Result<Self, String> {
        let stream = ctx.default_stream();
        let ptx_src = fs::read_to_string(ptx_path).map_err(|e| e.to_string())?;
        let module = ctx.load_module(Ptx::from_src(ptx_src)).map_err(|e| e.to_string())?;
        let f_gemv = module.load_function("gemv_f32").map_err(|e| e.to_string())?;

        let mut total_bytes = 0usize;
        let mut up = |name: &str| -> Result<CudaSlice<f32>, String> {
            let f = st.tensor_f32(name)?;
            total_bytes += f.len() * 4;
            stream.clone_htod(f).map_err(|e| e.to_string())
        };
        let mut layers = Vec::with_capacity(MAMBA_LAYERS);
        for l in 0..MAMBA_LAYERS {
            let pfx = format!("backbone.layers.{l}.mixer");
            layers.push(MambaCudaLayer {
                in_proj: up(&format!("{pfx}.in_proj.weight"))?,
                out_proj: up(&format!("{pfx}.out_proj.weight"))?,
                x_proj: up(&format!("{pfx}.x_proj.weight"))?,
                dt_proj: up(&format!("{pfx}.dt_proj.weight"))?,
                dt_bias: up(&format!("{pfx}.dt_proj.bias"))?,
            });
        }
        let scratch = MambaCudaScratch {
            d_x: stream.alloc_zeros::<f32>(MAMBA_INNER * 2).map_err(|e| e.to_string())?,
            d_y: stream.alloc_zeros::<f32>(MAMBA_INNER * 2).map_err(|e| e.to_string())?,
        };
        stream.synchronize().map_err(|e| e.to_string())?;
        Ok(Self {
            stream,
            f_gemv,
            layers,
            vram_allocated_mib: (total_bytes as f64) / (1024.0 * 1024.0),
            scratch: Mutex::new(scratch),
        })
    }

    fn run_gemv(
        &self,
        sc: &mut MambaCudaScratch,
        w: &CudaSlice<f32>,
        bias: Option<&CudaSlice<f32>>,
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) {
        self.stream.memcpy_htod(x, &mut sc.d_x.slice_mut(0..cols)).unwrap();
        let r_i = rows as i32;
        let c_i = cols as i32;
        let null_ptr: u64 = 0;
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(4), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut b = self.stream.launch_builder(&self.f_gemv);
            b.arg(w).arg(&sc.d_x);
            if let Some(bi) = bias { b.arg(bi); } else { b.arg(&null_ptr); }
            b.arg(&mut sc.d_y).arg(&r_i).arg(&c_i);
            b.launch(cfg).unwrap();
        }
        self.stream.memcpy_dtoh(&sc.d_y.slice(0..rows), out).unwrap();
    }

    pub fn step_token(&self, st: &SafeTensorsFile, token_id: usize, state: &mut MambaState) -> Result<Vec<f32>, String> {
        let mut sc = self.scratch.lock().unwrap();
        let emb = st.tensor_f32("backbone.embeddings.weight")?;
        let mut x = emb[token_id * MAMBA_DIM..(token_id + 1) * MAMBA_DIM].to_vec();
        let mut xn = vec![0.0f32; MAMBA_DIM];
        let mut xz = vec![0.0f32; MAMBA_INNER * 2];
        let mut x_conv = vec![0.0f32; MAMBA_INNER];
        let mut x_dbl = vec![0.0f32; MAMBA_DT_RANK + 2 * MAMBA_STATE];
        let mut dt = vec![0.0f32; MAMBA_INNER];
        let mut y_ssm = vec![0.0f32; MAMBA_INNER];
        let mut out_proj = vec![0.0f32; MAMBA_DIM];

        for l in 0..MAMBA_LAYERS {
            let ly = &self.layers[l];
            let pfx = format!("backbone.layers.{l}");
            rms_norm_cpu(&x, st.tensor_f32(&format!("{pfx}.norm.weight"))?, &mut xn, MAMBA_RMS_EPS);
            self.run_gemv(&mut sc, &ly.in_proj, None, &xn, &mut xz, MAMBA_INNER * 2, MAMBA_DIM);

            let conv_w = st.tensor_f32(&format!("{pfx}.mixer.conv1d.weight"))?;
            let conv_b = st.tensor_f32(&format!("{pfx}.mixer.conv1d.bias"))?;
            let cstate = &mut state.conv_state[l];
            for e in 0..MAMBA_INNER {
                let cs = &mut cstate[e * MAMBA_CONV_K..(e + 1) * MAMBA_CONV_K];
                cs[0] = cs[1]; cs[1] = cs[2]; cs[2] = cs[3]; cs[3] = xz[e];
                let cw = &conv_w[e * MAMBA_CONV_K..(e + 1) * MAMBA_CONV_K];
                let v = cs[0] * cw[0] + cs[1] * cw[1] + cs[2] * cw[2] + cs[3] * cw[3] + conv_b[e];
                x_conv[e] = v / (1.0 + (-v).exp());
            }
            self.run_gemv(&mut sc, &ly.x_proj, None, &x_conv, &mut x_dbl, MAMBA_DT_RANK + 2 * MAMBA_STATE, MAMBA_INNER);
            let dt_raw = &x_dbl[0..MAMBA_DT_RANK];
            let b_vec = &x_dbl[MAMBA_DT_RANK..MAMBA_DT_RANK + MAMBA_STATE];
            let c_vec = &x_dbl[MAMBA_DT_RANK + MAMBA_STATE..MAMBA_DT_RANK + 2 * MAMBA_STATE];
            self.run_gemv(&mut sc, &ly.dt_proj, Some(&ly.dt_bias), dt_raw, &mut dt, MAMBA_INNER, MAMBA_DT_RANK);

            let a_log = st.tensor_f32(&format!("{pfx}.mixer.A_log"))?;
            let d_skip = st.tensor_f32(&format!("{pfx}.mixer.D"))?;
            let z_branch = &xz[MAMBA_INNER..2 * MAMBA_INNER];
            let ssm_st = &mut state.ssm_state[l];
            for e in 0..MAMBA_INNER {
                let dte = if dt[e] > 20.0 { dt[e] } else { (1.0 + dt[e].exp()).ln() };
                let xe = x_conv[e];
                let al = &a_log[e * MAMBA_STATE..(e + 1) * MAMBA_STATE];
                let he = &mut ssm_st[e * MAMBA_STATE..(e + 1) * MAMBA_STATE];
                let mut sum = 0.0f32;
                for n in 0..MAMBA_STATE {
                    let a = -al[n].exp();
                    let da = (dte * a).exp();
                    let hn = da * he[n] + dte * b_vec[n] * xe;
                    he[n] = hn;
                    sum += hn * c_vec[n];
                }
                let zb = z_branch[e];
                y_ssm[e] = (sum + d_skip[e] * xe) * (zb / (1.0 + (-zb).exp()));
            }
            self.run_gemv(&mut sc, &ly.out_proj, None, &y_ssm, &mut out_proj, MAMBA_DIM, MAMBA_INNER);
            for i in 0..MAMBA_DIM { x[i] += out_proj[i]; }
        }
        rms_norm_cpu(&x, st.tensor_f32("backbone.norm_f.weight")?, &mut xn, MAMBA_RMS_EPS);
        Ok(xn)
    }
}
