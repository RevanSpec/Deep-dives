//! qwen_cuda.rs — Moteur GPU RTX A1000 / RTX 3070 réel pour `Qwen2.5-0.5B-Instruct` (`Q4_0` + `Q8_0`)
//! avec pool de slots KV-Cache concurrents strictement borné par le budget `<= 6 144 MiB VRAM`.

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use lab06_loaders::gguf::GgufFile;
use lab06_loaders::qwen2::{dequant_q4_0_row, Qwen2Config};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const VRAM_BUDGET_MIB: f64 = 6144.0;

struct QwenGpuLayer {
    attn_norm: CudaSlice<f32>,
    wq: CudaSlice<u8>,
    bq: CudaSlice<f32>,
    wk: CudaSlice<u8>,
    bk: CudaSlice<f32>,
    wv: CudaSlice<u8>,
    bv: CudaSlice<f32>,
    wo: CudaSlice<u8>,
    ffn_norm: CudaSlice<f32>,
    wgate: CudaSlice<u8>,
    wup: CudaSlice<u8>,
    wdown: CudaSlice<u8>,
}

struct KvSlot {
    k_cache: Vec<CudaSlice<f32>>, // [n_layers][max_seq * kv_dim]
    v_cache: Vec<CudaSlice<f32>>,
}

struct QwenScratch {
    d_x: CudaSlice<f32>,
    d_xn: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_attn: CudaSlice<f32>,
    d_proj: CudaSlice<f32>,
    d_gate: CudaSlice<f32>,
    d_up: CudaSlice<f32>,
    d_ffn_act: CudaSlice<f32>,
    d_logits: CudaSlice<f32>,
    d_top_idx: CudaSlice<i32>,
    d_top_val: CudaSlice<f32>,
    x_host: Vec<f32>,
    slots: Vec<KvSlot>,
    next_slot: usize,
}

pub struct Qwen2CudaEngine {
    #[allow(dead_code)]
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub cfg: Qwen2Config,
    f_q4: CudaFunction,
    f_q8: CudaFunction,
    f_q6k: CudaFunction,
    f_rms: CudaFunction,
    f_rope: CudaFunction,
    f_gqa: CudaFunction,
    f_swiglu: CudaFunction,
    f_add: CudaFunction,
    f_argmax: CudaFunction,
    layers: Vec<QwenGpuLayer>,
    d_out_norm: CudaSlice<f32>,
    d_lm_head: CudaSlice<u8>,
    lm_head_type: lab06_loaders::gguf::GgmlType,
    emb_is_q8: bool,
    pub vram_allocated_mib: f64,
    pub max_kv_slots: usize,
    pub max_seq: usize,
    scratch: Mutex<QwenScratch>,
}

impl Qwen2CudaEngine {
    pub fn load(
        ctx: Arc<CudaContext>,
        gguf: &GgufFile,
        ptx_path: &Path,
        max_kv_slots: usize,
        max_seq: usize,
    ) -> Result<Self, String> {
        let cfg = Qwen2Config::from_gguf(gguf);
        let stream = ctx.default_stream();
        let ptx_src = fs::read_to_string(ptx_path).map_err(|e| e.to_string())?;
        let module = ctx.load_module(Ptx::from_src(ptx_src)).map_err(|e| e.to_string())?;

        let f_q4 = module.load_function("gemv_q4_0_f32").map_err(|e| e.to_string())?;
        let f_q8 = module.load_function("gemv_q8_0_f32").map_err(|e| e.to_string())?;
        let f_q6k = module.load_function("gemv_q6_k_f32").map_err(|e| e.to_string())?;
        let f_rms = module.load_function("rms_norm_f32").map_err(|e| e.to_string())?;
        let f_rope = module.load_function("rope_and_kv_store_f32").map_err(|e| e.to_string())?;
        let f_gqa = module.load_function("gqa_decode_attn_f32").map_err(|e| e.to_string())?;
        let f_swiglu = module.load_function("swiglu_mul_f32").map_err(|e| e.to_string())?;
        let f_add = module.load_function("vec_add_inplace_f32").map_err(|e| e.to_string())?;
        let f_argmax = module.load_function("argmax_f32").map_err(|e| e.to_string())?;

        let mut total_bytes: usize = 0;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let pfx = format!("blk.{l}");
            let up_u8 = |name: &str, tb: &mut usize| -> Result<CudaSlice<u8>, String> {
                let b = gguf.tensor_bytes(name)?;
                *tb += b.len();
                stream.clone_htod(b).map_err(|e| e.to_string())
            };
            let up_f32 = |name: &str, tb: &mut usize| -> Result<CudaSlice<f32>, String> {
                let f = gguf.tensor_f32(name)?;
                *tb += f.len() * 4;
                stream.clone_htod(f).map_err(|e| e.to_string())
            };
            layers.push(QwenGpuLayer {
                attn_norm: up_f32(&format!("{pfx}.attn_norm.weight"), &mut total_bytes)?,
                wq: up_u8(&format!("{pfx}.attn_q.weight"), &mut total_bytes)?,
                bq: up_f32(&format!("{pfx}.attn_q.bias"), &mut total_bytes)?,
                wk: up_u8(&format!("{pfx}.attn_k.weight"), &mut total_bytes)?,
                bk: up_f32(&format!("{pfx}.attn_k.bias"), &mut total_bytes)?,
                wv: up_u8(&format!("{pfx}.attn_v.weight"), &mut total_bytes)?,
                bv: up_f32(&format!("{pfx}.attn_v.bias"), &mut total_bytes)?,
                wo: up_u8(&format!("{pfx}.attn_output.weight"), &mut total_bytes)?,
                ffn_norm: up_f32(&format!("{pfx}.ffn_norm.weight"), &mut total_bytes)?,
                wgate: up_u8(&format!("{pfx}.ffn_gate.weight"), &mut total_bytes)?,
                wup: up_u8(&format!("{pfx}.ffn_up.weight"), &mut total_bytes)?,
                wdown: up_u8(&format!("{pfx}.ffn_down.weight"), &mut total_bytes)?,
            });
        }
        let on = gguf.tensor_f32("output_norm.weight")?;
        total_bytes += on.len() * 4;
        let d_out_norm = stream.clone_htod(on).map_err(|e| e.to_string())?;
        let lm_name = if gguf.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
        let lm_ti = gguf.tensors.get(lm_name).ok_or_else(|| format!("missing {lm_name}"))?;
        let lm_head_type = lm_ti.ggml_type;
        let emb_ti = gguf.tensors.get("token_embd.weight").ok_or("missing token_embd.weight")?;
        let emb_is_q8 = emb_ti.ggml_type == lab06_loaders::gguf::GgmlType::Q8_0;
        let lm = gguf.tensor_bytes(lm_name)?;
        total_bytes += lm.len();
        let d_lm_head = stream.clone_htod(lm).map_err(|e| e.to_string())?;

        // Alloc concurrent KV-cache slots (strictly checked against 6 GiB VRAM)
        let mut slots = Vec::with_capacity(max_kv_slots);
        for _ in 0..max_kv_slots {
            let mut k_cache = Vec::with_capacity(cfg.n_layers);
            let mut v_cache = Vec::with_capacity(cfg.n_layers);
            for _ in 0..cfg.n_layers {
                k_cache.push(stream.alloc_zeros::<f32>(max_seq * cfg.kv_dim).map_err(|e| e.to_string())?);
                v_cache.push(stream.alloc_zeros::<f32>(max_seq * cfg.kv_dim).map_err(|e| e.to_string())?);
                total_bytes += max_seq * cfg.kv_dim * 4 * 2;
            }
            slots.push(KvSlot { k_cache, v_cache });
        }

        let vram_allocated_mib = (total_bytes as f64) / (1024.0 * 1024.0);
        if vram_allocated_mib > VRAM_BUDGET_MIB {
            return Err(format!("Qwen2 VRAM {vram_allocated_mib:.1} MiB > 6144 MiB budget"));
        }

        let scratch = QwenScratch {
            d_x: stream.alloc_zeros::<f32>(cfg.dim).map_err(|e| e.to_string())?,
            d_xn: stream.alloc_zeros::<f32>(cfg.dim).map_err(|e| e.to_string())?,
            d_q: stream.alloc_zeros::<f32>(cfg.dim).map_err(|e| e.to_string())?,
            d_k: stream.alloc_zeros::<f32>(cfg.kv_dim).map_err(|e| e.to_string())?,
            d_v: stream.alloc_zeros::<f32>(cfg.kv_dim).map_err(|e| e.to_string())?,
            d_attn: stream.alloc_zeros::<f32>(cfg.dim).map_err(|e| e.to_string())?,
            d_proj: stream.alloc_zeros::<f32>(cfg.dim).map_err(|e| e.to_string())?,
            d_gate: stream.alloc_zeros::<f32>(cfg.ffn_dim).map_err(|e| e.to_string())?,
            d_up: stream.alloc_zeros::<f32>(cfg.ffn_dim).map_err(|e| e.to_string())?,
            d_ffn_act: stream.alloc_zeros::<f32>(cfg.ffn_dim).map_err(|e| e.to_string())?,
            d_logits: stream.alloc_zeros::<f32>(cfg.vocab_size).map_err(|e| e.to_string())?,
            d_top_idx: stream.alloc_zeros::<i32>(1).map_err(|e| e.to_string())?,
            d_top_val: stream.alloc_zeros::<f32>(1).map_err(|e| e.to_string())?,
            x_host: vec![0.0f32; cfg.dim],
            slots,
            next_slot: 0,
        };
        stream.synchronize().map_err(|e| e.to_string())?;

        Ok(Self {
            ctx,
            stream,
            cfg,
            f_q4,
            f_q8,
            f_q6k,
            f_rms,
            f_rope,
            f_gqa,
            f_swiglu,
            f_add,
            f_argmax,
            layers,
            d_out_norm,
            d_lm_head,
            lm_head_type,
            emb_is_q8,
            vram_allocated_mib,
            max_kv_slots,
            max_seq,
            scratch: Mutex::new(scratch),
        })
    }

    /// Exécute une requête complète (prefill prompt_ids + `gen_tokens` tokens) et renvoie
    /// `(ttft_ms, tpot_ms, gen_ids)`.
    pub fn generate(
        &self,
        gguf: &GgufFile,
        prompt_ids: &[usize],
        gen_tokens: usize,
    ) -> Result<(f64, f64, Vec<usize>), String> {
        let mut sc = self.scratch.lock().unwrap();
        let slot_idx = sc.next_slot % self.max_kv_slots;
        sc.next_slot = sc.next_slot.wrapping_add(1);

        let emb_bytes = gguf.tensor_bytes("token_embd.weight")?;
        let row_stride = if self.emb_is_q8 { (self.cfg.dim / 32) * 34 } else { (self.cfg.dim / 32) * 18 };
        let c = &self.cfg;
        let null_ptr: u64 = 0;

        let dim_i = c.dim as i32;
        let kv_i = c.kv_dim as i32;
        let ffn_i = c.ffn_dim as i32;
        let nh_i = c.n_heads as i32;
        let nkv_i = c.n_kv_heads as i32;
        let hd_i = c.head_dim as i32;
        let vocab_i = c.vocab_size as i32;
        let eps = c.rms_eps;
        let theta = c.rope_theta;

        let cfg_rms = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_q = LaunchConfig { grid_dim: ((c.dim as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_kv = LaunchConfig { grid_dim: ((c.kv_dim as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_ffn = LaunchConfig { grid_dim: ((c.ffn_dim as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_rope = LaunchConfig { grid_dim: (((c.n_heads * (c.head_dim / 2)) as u32).div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_gqa = LaunchConfig { grid_dim: (c.n_heads as u32, 1, 1), block_dim: (c.head_dim as u32, 1, 1), shared_mem_bytes: 0 };
        let cfg_swi = LaunchConfig { grid_dim: ((c.ffn_dim as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_add = LaunchConfig { grid_dim: ((c.dim as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_lm = LaunchConfig { grid_dim: ((c.vocab_size as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };

        let t0 = Instant::now();
        let mut ttft_ms = 0.0;
        let mut gen_ids = Vec::with_capacity(gen_tokens);
        let mut cur_tok = prompt_ids[0];
        let total_steps = prompt_ids.len() + gen_tokens.saturating_sub(1);

        let sc_ref = &mut *sc;
        let kv_slot = &mut sc_ref.slots[slot_idx];

        for step in 0..total_steps {
            let tid = if step < prompt_ids.len() { prompt_ids[step] } else { cur_tok };
            let need_logits = step + 1 >= prompt_ids.len();
            let row_slice = &emb_bytes[tid * row_stride..(tid + 1) * row_stride];
            if self.emb_is_q8 {
                for b in 0..(self.cfg.dim / 32) {
                    let blk = &row_slice[b * 34..(b + 1) * 34];
                    let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for j in 0..32 {
                        sc_ref.x_host[b * 32 + j] = (blk[2 + j] as i8 as f32) * d;
                    }
                }
            } else {
                dequant_q4_0_row(row_slice, &mut sc_ref.x_host);
            }
            self.stream.memcpy_htod(&sc_ref.x_host, &mut sc_ref.d_x).map_err(|e| e.to_string())?;

            let pos_i = step as i32;
            let seq_i = (step + 1) as i32;
            for l in 0..c.n_layers {
                let ly = &self.layers[l];
                unsafe {
                    self.stream.launch_builder(&self.f_rms).arg(&sc_ref.d_x).arg(&ly.attn_norm).arg(&mut sc_ref.d_xn).arg(&dim_i).arg(&eps).launch(cfg_rms).unwrap();
                    self.stream.launch_builder(&self.f_q4).arg(&ly.wq).arg(&sc_ref.d_xn).arg(&ly.bq).arg(&mut sc_ref.d_q).arg(&dim_i).arg(&dim_i).launch(cfg_q).unwrap();
                    self.stream.launch_builder(&self.f_q4).arg(&ly.wk).arg(&sc_ref.d_xn).arg(&ly.bk).arg(&mut sc_ref.d_k).arg(&kv_i).arg(&dim_i).launch(cfg_kv).unwrap();
                    self.stream.launch_builder(&self.f_q4).arg(&ly.wv).arg(&sc_ref.d_xn).arg(&ly.bv).arg(&mut sc_ref.d_v).arg(&kv_i).arg(&dim_i).launch(cfg_kv).unwrap();
                    self.stream.launch_builder(&self.f_rope).arg(&mut sc_ref.d_q).arg(&mut sc_ref.d_k).arg(&sc_ref.d_v).arg(&mut kv_slot.k_cache[l]).arg(&mut kv_slot.v_cache[l]).arg(&nh_i).arg(&nkv_i).arg(&hd_i).arg(&pos_i).arg(&theta).launch(cfg_rope).unwrap();
                    self.stream.launch_builder(&self.f_gqa).arg(&sc_ref.d_q).arg(&kv_slot.k_cache[l]).arg(&kv_slot.v_cache[l]).arg(&mut sc_ref.d_attn).arg(&nh_i).arg(&nkv_i).arg(&hd_i).arg(&seq_i).launch(cfg_gqa).unwrap();
                    self.stream.launch_builder(&self.f_q4).arg(&ly.wo).arg(&sc_ref.d_attn).arg(&null_ptr).arg(&mut sc_ref.d_proj).arg(&dim_i).arg(&dim_i).launch(cfg_q).unwrap();
                    self.stream.launch_builder(&self.f_add).arg(&mut sc_ref.d_x).arg(&sc_ref.d_proj).arg(&dim_i).launch(cfg_add).unwrap();

                    self.stream.launch_builder(&self.f_rms).arg(&sc_ref.d_x).arg(&ly.ffn_norm).arg(&mut sc_ref.d_xn).arg(&dim_i).arg(&eps).launch(cfg_rms).unwrap();
                    self.stream.launch_builder(&self.f_q4).arg(&ly.wgate).arg(&sc_ref.d_xn).arg(&null_ptr).arg(&mut sc_ref.d_gate).arg(&ffn_i).arg(&dim_i).launch(cfg_ffn).unwrap();
                    self.stream.launch_builder(&self.f_q4).arg(&ly.wup).arg(&sc_ref.d_xn).arg(&null_ptr).arg(&mut sc_ref.d_up).arg(&ffn_i).arg(&dim_i).launch(cfg_ffn).unwrap();
                    self.stream.launch_builder(&self.f_swiglu).arg(&sc_ref.d_gate).arg(&sc_ref.d_up).arg(&mut sc_ref.d_ffn_act).arg(&ffn_i).launch(cfg_swi).unwrap();
                    self.stream.launch_builder(&self.f_q4).arg(&ly.wdown).arg(&sc_ref.d_ffn_act).arg(&null_ptr).arg(&mut sc_ref.d_proj).arg(&dim_i).arg(&ffn_i).launch(cfg_q).unwrap();
                    self.stream.launch_builder(&self.f_add).arg(&mut sc_ref.d_x).arg(&sc_ref.d_proj).arg(&dim_i).launch(cfg_add).unwrap();
                }
            }
            if need_logits {
                unsafe {
                    self.stream.launch_builder(&self.f_rms).arg(&sc_ref.d_x).arg(&self.d_out_norm).arg(&mut sc_ref.d_xn).arg(&dim_i).arg(&eps).launch(cfg_rms).unwrap();
                    match self.lm_head_type {
                        lab06_loaders::gguf::GgmlType::Q4_0 => {
                            self.stream.launch_builder(&self.f_q4).arg(&self.d_lm_head).arg(&sc_ref.d_xn).arg(&null_ptr).arg(&mut sc_ref.d_logits).arg(&vocab_i).arg(&dim_i).launch(cfg_lm).unwrap();
                        }
                        lab06_loaders::gguf::GgmlType::Q6K => {
                            self.stream.launch_builder(&self.f_q6k).arg(&self.d_lm_head).arg(&sc_ref.d_xn).arg(&mut sc_ref.d_logits).arg(&vocab_i).arg(&dim_i).launch(cfg_lm).unwrap();
                        }
                        _ => {
                            self.stream.launch_builder(&self.f_q8).arg(&self.d_lm_head).arg(&sc_ref.d_xn).arg(&mut sc_ref.d_logits).arg(&vocab_i).arg(&dim_i).launch(cfg_lm).unwrap();
                        }
                    }
                    self.stream.launch_builder(&self.f_argmax).arg(&sc_ref.d_logits).arg(&vocab_i).arg(&mut sc_ref.d_top_idx).arg(&mut sc_ref.d_top_val).launch(cfg_rms).unwrap();
                }
                let top = self.stream.clone_dtoh(&sc_ref.d_top_idx).map_err(|e| e.to_string())?;
                cur_tok = top[0] as usize;
                if gen_ids.is_empty() {
                    ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                }
                gen_ids.push(cur_tok);
            }
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tpot_ms = if gen_tokens > 1 {
            (total_ms - ttft_ms) / ((gen_tokens - 1) as f64)
        } else {
            0.0
        };
        Ok((ttft_ms, tpot_ms, gen_ids))
    }
}
