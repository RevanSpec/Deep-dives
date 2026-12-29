use cudarc::driver::{sys, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use half::f16;
use std::fs;
use std::sync::Arc;

const LAYERS: usize = 12;
const D: usize = 1536;
const N_Q: usize = 12;
const N_KV: usize = 4;
const HEAD_DIM: usize = 128;
const KV_DIM: usize = N_KV * HEAD_DIM; // 512
const D_FF: usize = 4096;
const VOCAB: usize = 16384;
const PREFILL_LEN: usize = 128;
const DECODE_STEPS: usize = 64;
const MAX_SEQ: usize = PREFILL_LEN + DECODE_STEPS + 8; // 200

struct Q4Weight {
    p: CudaSlice<u8>,
    s: CudaSlice<f16>,
    n: usize,
    k: usize,
}

struct GpuLayer {
    wq: Q4Weight,
    wk: Q4Weight,
    wv: Q4Weight,
    wo: Q4Weight,
    wg: Q4Weight,
    wu: Q4Weight,
    wd: Q4Weight,
    k_cache: CudaSlice<f16>,
    v_cache: CudaSlice<f16>,
}

struct Kernels {
    gen_mat: CudaFunction,
    add_emb: CudaFunction,
    add_lm: CudaFunction,
    q_q4: CudaFunction,
    gemv_q4: CudaFunction,
    embed_l: CudaFunction,
    rms: CudaFunction,
    rope_kv: CudaFunction,
    attn: CudaFunction,
    swiglu: CudaFunction,
    res: CudaFunction,
    argmax: CudaFunction,
}

fn build_rope_tables_host() -> (Vec<f16>, Vec<f16>) {
    let half_hd = HEAD_DIM / 2;
    let mut cos = vec![f16::ZERO; MAX_SEQ * half_hd];
    let mut sin = vec![f16::ZERO; MAX_SEQ * half_hd];
    for pos in 0..MAX_SEQ {
        for k in 0..half_hd {
            let inv_f = 10000.0f64.powf(-(2.0 * k as f64) / (HEAD_DIM as f64));
            let ang = (pos as f64) * inv_f;
            cos[pos * half_hd + k] = f16::from_f32(ang.cos() as f32);
            sin[pos * half_hd + k] = f16::from_f32(ang.sin() as f32);
        }
    }
    (cos, sin)
}

fn gen_gpu_f16(stream: &Arc<CudaStream>, k: &Kernels, rows: usize, cols: usize, mul: u64, seed_off: u64, scale: f32) -> CudaSlice<f16> {
    let n = (rows * cols) as u64;
    let mut out: CudaSlice<f16> = stream.alloc_zeros(rows * cols).unwrap();
    let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    unsafe {
        stream.launch_builder(&k.gen_mat).arg(&mut out).arg(&n).arg(&mul).arg(&seed_off).arg(&scale).launch(cfg).unwrap();
    }
    out
}

fn pack_gpu_q4(stream: &Arc<CudaStream>, k: &Kernels, wf: CudaSlice<f16>, n: usize, kdim: usize) -> Q4Weight {
    let ng = (n * kdim) / 32;
    let mut p: CudaSlice<u8> = stream.alloc_zeros(n * (kdim / 2)).unwrap();
    let mut s: CudaSlice<f16> = stream.alloc_zeros(ng).unwrap();
    let ng_i = ng as i32;
    let cfg = LaunchConfig { grid_dim: ((ng as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    unsafe {
        stream.launch_builder(&k.q_q4).arg(&wf).arg(&mut p).arg(&mut s).arg(&ng_i).launch(cfg).unwrap();
    }
    Q4Weight { p, s, n, k: kdim }
}

fn linear_q4(stream: &Arc<CudaStream>, k: &Kernels, x: &CudaSlice<f16>, w: &Q4Weight, out: &mut CudaSlice<f16>, m: usize) {
    let cfg = LaunchConfig { grid_dim: ((w.n as u32).div_ceil(16), m as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let (mi, ni, ki) = (m as i32, w.n as i32, w.k as i32);
    unsafe {
        stream.launch_builder(&k.gemv_q4).arg(x).arg(&w.p).arg(&w.s).arg(out).arg(&mi).arg(&ni).arg(&ki).launch(cfg).unwrap();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut ptx_path = "ex11_q4_llm.ptx".to_string();
    let mut mode = "cuda_q4_cugraph".to_string();
    let mut warmup = 1usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ptx" if i + 1 < args.len() => { ptx_path = args[i + 1].clone(); i += 2; }
            "--mode" if i + 1 < args.len() => { mode = args[i + 1].clone(); i += 2; }
            "--warmup" if i + 1 < args.len() => { warmup = args[i + 1].parse().unwrap(); i += 2; }
            _ => { i += 1; }
        }
    }
    let use_graph = mode == "cuda_q4_cugraph";

    let ctx = CudaContext::new(0).unwrap();
    unsafe { ctx.disable_event_tracking(); }
    let stream = ctx.new_stream().unwrap();

    let ptx_src = fs::read_to_string(&ptx_path).expect("read ptx");
    let module = ctx.load_module(Ptx::from_src(ptx_src)).unwrap();
    let krn = Kernels {
        gen_mat: module.load_function("gen_mat_f16").unwrap(),
        add_emb: module.load_function("add_embed_diag_f16").unwrap(),
        add_lm: module.load_function("add_lm_diag_f16").unwrap(),
        q_q4: module.load_function("quantize_q4_0_g32").unwrap(),
        gemv_q4: module.load_function("gemv_q4_0_f16").unwrap(),
        embed_l: module.load_function("embed_lookup_1536").unwrap(),
        rms: module.load_function("rmsnorm_1536").unwrap(),
        rope_kv: module.load_function("rope_kv_write_1536").unwrap(),
        attn: module.load_function("gqa_causal_attn_128").unwrap(),
        swiglu: module.load_function("swiglu_f16").unwrap(),
        res: module.load_function("add_residual_f16").unwrap(),
        argmax: module.load_function("argmax_vocab_batch_f16").unwrap(),
    };

    let mut d_embed = gen_gpu_f16(&stream, &krn, VOCAB, D, 2654435761, 17, 0.003);
    unsafe {
        stream.launch_builder(&krn.add_emb).arg(&mut d_embed)
            .launch(LaunchConfig { grid_dim: ((VOCAB as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }).unwrap();
    }
    let (cos_h, sin_h) = build_rope_tables_host();
    let d_cos = stream.clone_htod(&cos_h).unwrap();
    let d_sin = stream.clone_htod(&sin_h).unwrap();
    let prompt_h: Vec<i32> = (0..PREFILL_LEN).map(|j| ((j * 131 + 17) % VOCAB) as i32).collect();
    let d_prompt = stream.clone_htod(&prompt_h).unwrap();
    let d_pos0 = stream.clone_htod(&[0i32]).unwrap();

    let mut layers = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let off = (l * 9973) as u64;
        let wq = pack_gpu_q4(&stream, &krn, gen_gpu_f16(&stream, &krn, D, D, 2654435761, off + 101, 0.00018), D, D);
        let wk = pack_gpu_q4(&stream, &krn, gen_gpu_f16(&stream, &krn, KV_DIM, D, 2246822519, off + 211, 0.00018), KV_DIM, D);
        let wv = pack_gpu_q4(&stream, &krn, gen_gpu_f16(&stream, &krn, KV_DIM, D, 3266489917, off + 307, 0.00018), KV_DIM, D);
        let wo = pack_gpu_q4(&stream, &krn, gen_gpu_f16(&stream, &krn, D, D, 668265263, off + 401, 0.00018), D, D);
        let wg = pack_gpu_q4(&stream, &krn, gen_gpu_f16(&stream, &krn, D_FF, D, 374761393, off + 503, 0.00014), D_FF, D);
        let wu = pack_gpu_q4(&stream, &krn, gen_gpu_f16(&stream, &krn, D_FF, D, 1597334677, off + 601, 0.00014), D_FF, D);
        let wd = pack_gpu_q4(&stream, &krn, gen_gpu_f16(&stream, &krn, D, D_FF, 2869860233, off + 701, 0.00014), D, D_FF);
        layers.push(GpuLayer {
            wq, wk, wv, wo, wg, wu, wd,
            k_cache: stream.alloc_zeros(N_KV * MAX_SEQ * HEAD_DIM).unwrap(),
            v_cache: stream.alloc_zeros(N_KV * MAX_SEQ * HEAD_DIM).unwrap(),
        });
    }
    let mut d_lm_f16 = gen_gpu_f16(&stream, &krn, VOCAB, D, 2246822519, 31, 0.0010);
    unsafe {
        stream.launch_builder(&krn.add_lm).arg(&mut d_lm_f16)
            .launch(LaunchConfig { grid_dim: ((VOCAB as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }).unwrap();
    }
    let lm_w = pack_gpu_q4(&stream, &krn, d_lm_f16, VOCAB, D);

    // Scratch prefill (T=128)
    let mut d_xp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D).unwrap();
    let mut d_hp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D).unwrap();
    let mut d_qp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D).unwrap();
    let mut d_kp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * KV_DIM).unwrap();
    let mut d_vp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * KV_DIM).unwrap();
    let mut d_ap: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D).unwrap();
    let mut d_gp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D_FF).unwrap();
    let mut d_up: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D_FF).unwrap();
    let mut d_mp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D_FF).unwrap();

    // Scratch decode (B=1)
    let mut d_tok = stream.alloc_zeros::<i32>(1).unwrap();
    let mut d_pos = stream.alloc_zeros::<i32>(1).unwrap();
    let mut d_xd = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_h1 = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_qd = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_kd = stream.alloc_zeros::<f16>(KV_DIM).unwrap();
    let mut d_vd = stream.alloc_zeros::<f16>(KV_DIM).unwrap();
    let mut d_ad = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_od = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_gd = stream.alloc_zeros::<f16>(D_FF).unwrap();
    let mut d_ud = stream.alloc_zeros::<f16>(D_FF).unwrap();
    let mut d_md = stream.alloc_zeros::<f16>(D_FF).unwrap();
    let mut d_logits1 = stream.alloc_zeros::<f16>(VOCAB).unwrap();

    let t_pf_i = PREFILL_LEN as i32;
    let cfg_pf = LaunchConfig { grid_dim: (PREFILL_LEN as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_rope_pf = LaunchConfig { grid_dim: (PREFILL_LEN as u32, N_Q as u32, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
    let cfg_attn_pf = LaunchConfig { grid_dim: (PREFILL_LEN as u32, N_Q as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
    let n_ff_pf = (PREFILL_LEN * D_FF) as i32;
    let n_d_pf = (PREFILL_LEN * D) as i32;
    let cfg_swi_pf = LaunchConfig { grid_dim: ((n_ff_pf as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_res_pf = LaunchConfig { grid_dim: ((n_d_pf as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    let run_prefill = |layers: &mut [GpuLayer],
                       d_xp: &mut CudaSlice<f16>, d_hp: &mut CudaSlice<f16>, d_qp: &mut CudaSlice<f16>,
                       d_kp: &mut CudaSlice<f16>, d_vp: &mut CudaSlice<f16>, d_ap: &mut CudaSlice<f16>,
                       d_gp: &mut CudaSlice<f16>, d_up: &mut CudaSlice<f16>, d_mp: &mut CudaSlice<f16>,
                       d_h1: &mut CudaSlice<f16>, d_logits1: &mut CudaSlice<f16>, d_tok: &mut CudaSlice<i32>| {
        unsafe {
            stream.launch_builder(&krn.embed_l).arg(&d_embed).arg(&d_prompt).arg(&mut *d_xp).arg(&t_pf_i).launch(cfg_pf).unwrap();
            for gl in layers.iter_mut() {
                stream.launch_builder(&krn.rms).arg(&*d_xp).arg(&mut *d_hp).launch(cfg_pf).unwrap();
                linear_q4(&stream, &krn, d_hp, &gl.wq, d_qp, PREFILL_LEN);
                linear_q4(&stream, &krn, d_hp, &gl.wk, d_kp, PREFILL_LEN);
                linear_q4(&stream, &krn, d_hp, &gl.wv, d_vp, PREFILL_LEN);
                stream.launch_builder(&krn.rope_kv).arg(&mut *d_qp).arg(&*d_kp).arg(&*d_vp).arg(&mut gl.k_cache).arg(&mut gl.v_cache).arg(&d_cos).arg(&d_sin).arg(&d_pos0).launch(cfg_rope_pf).unwrap();
                stream.launch_builder(&krn.attn).arg(&*d_qp).arg(&gl.k_cache).arg(&gl.v_cache).arg(&mut *d_ap).arg(&d_pos0).launch(cfg_attn_pf).unwrap();
                linear_q4(&stream, &krn, d_ap, &gl.wo, d_hp, PREFILL_LEN);
                stream.launch_builder(&krn.res).arg(&mut *d_xp).arg(&*d_hp).arg(&n_d_pf).launch(cfg_res_pf).unwrap();
                stream.launch_builder(&krn.rms).arg(&*d_xp).arg(&mut *d_hp).launch(cfg_pf).unwrap();
                linear_q4(&stream, &krn, d_hp, &gl.wg, d_gp, PREFILL_LEN);
                linear_q4(&stream, &krn, d_hp, &gl.wu, d_up, PREFILL_LEN);
                stream.launch_builder(&krn.swiglu).arg(&*d_gp).arg(&*d_up).arg(&mut *d_mp).arg(&n_ff_pf).launch(cfg_swi_pf).unwrap();
                linear_q4(&stream, &krn, d_mp, &gl.wd, d_hp, PREFILL_LEN);
                stream.launch_builder(&krn.res).arg(&mut *d_xp).arg(&*d_hp).arg(&n_d_pf).launch(cfg_res_pf).unwrap();
            }
            let last_sl = d_xp.slice((PREFILL_LEN - 1) * D..PREFILL_LEN * D);
            let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            stream.launch_builder(&krn.rms).arg(&last_sl).arg(&mut *d_h1).launch(cfg_1).unwrap();
            linear_q4(&stream, &krn, d_h1, &lm_w, d_logits1, 1);
            let one_r = 1i32;
            stream.launch_builder(&krn.argmax).arg(&*d_logits1).arg(&mut *d_tok).arg(&one_r).launch(cfg_1).unwrap();
        }
    };

    let enqueue_decode1 = |layers: &mut [GpuLayer],
                           d_tok: &mut CudaSlice<i32>, d_pos: &CudaSlice<i32>,
                           d_xd: &mut CudaSlice<f16>, d_h1: &mut CudaSlice<f16>,
                           d_qd: &mut CudaSlice<f16>, d_kd: &mut CudaSlice<f16>, d_vd: &mut CudaSlice<f16>,
                           d_ad: &mut CudaSlice<f16>, d_od: &mut CudaSlice<f16>,
                           d_gd: &mut CudaSlice<f16>, d_ud: &mut CudaSlice<f16>, d_md: &mut CudaSlice<f16>,
                           d_logits1: &mut CudaSlice<f16>| {
        let one_i = 1i32;
        let d_i = D as i32;
        let ff_i = D_FF as i32;
        let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_rope1 = LaunchConfig { grid_dim: (1, N_Q as u32, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
        let cfg_attn1 = LaunchConfig { grid_dim: (1, N_Q as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let cfg_res1 = LaunchConfig { grid_dim: ((D as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_swi1 = LaunchConfig { grid_dim: ((D_FF as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        unsafe {
            stream.launch_builder(&krn.embed_l).arg(&d_embed).arg(&*d_tok).arg(&mut *d_xd).arg(&one_i).launch(cfg_1).unwrap();
            for gl in layers.iter_mut() {
                stream.launch_builder(&krn.rms).arg(&*d_xd).arg(&mut *d_h1).launch(cfg_1).unwrap();
                linear_q4(&stream, &krn, d_h1, &gl.wq, d_qd, 1);
                linear_q4(&stream, &krn, d_h1, &gl.wk, d_kd, 1);
                linear_q4(&stream, &krn, d_h1, &gl.wv, d_vd, 1);
                stream.launch_builder(&krn.rope_kv).arg(&mut *d_qd).arg(&*d_kd).arg(&*d_vd).arg(&mut gl.k_cache).arg(&mut gl.v_cache).arg(&d_cos).arg(&d_sin).arg(d_pos).launch(cfg_rope1).unwrap();
                stream.launch_builder(&krn.attn).arg(&*d_qd).arg(&gl.k_cache).arg(&gl.v_cache).arg(&mut *d_ad).arg(d_pos).launch(cfg_attn1).unwrap();
                linear_q4(&stream, &krn, d_ad, &gl.wo, d_od, 1);
                stream.launch_builder(&krn.res).arg(&mut *d_xd).arg(&*d_od).arg(&d_i).launch(cfg_res1).unwrap();
                stream.launch_builder(&krn.rms).arg(&*d_xd).arg(&mut *d_h1).launch(cfg_1).unwrap();
                linear_q4(&stream, &krn, d_h1, &gl.wg, d_gd, 1);
                linear_q4(&stream, &krn, d_h1, &gl.wu, d_ud, 1);
                stream.launch_builder(&krn.swiglu).arg(&*d_gd).arg(&*d_ud).arg(&mut *d_md).arg(&ff_i).launch(cfg_swi1).unwrap();
                linear_q4(&stream, &krn, d_md, &gl.wd, d_od, 1);
                stream.launch_builder(&krn.res).arg(&mut *d_xd).arg(&*d_od).arg(&d_i).launch(cfg_res1).unwrap();
            }
            stream.launch_builder(&krn.rms).arg(&*d_xd).arg(&mut *d_h1).launch(cfg_1).unwrap();
            linear_q4(&stream, &krn, d_h1, &lm_w, d_logits1, 1);
            stream.launch_builder(&krn.argmax).arg(&*d_logits1).arg(&mut *d_tok).arg(&one_i).launch(cfg_1).unwrap();
        }
    };

    for _ in 0..warmup.max(1) {
        run_prefill(&mut layers, &mut d_xp, &mut d_hp, &mut d_qp, &mut d_kp, &mut d_vp, &mut d_ap, &mut d_gp, &mut d_up, &mut d_mp, &mut d_h1, &mut d_logits1, &mut d_tok);
        stream.memcpy_htod(&[PREFILL_LEN as i32], &mut d_pos).unwrap();
        enqueue_decode1(&mut layers, &mut d_tok, &d_pos, &mut d_xd, &mut d_h1, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits1);
        stream.synchronize().unwrap();
    }

    let decode_graph = if use_graph {
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        enqueue_decode1(&mut layers, &mut d_tok, &d_pos, &mut d_xd, &mut d_h1, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits1);
        let g = stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().expect("empty graph");
        g.upload().unwrap();
        stream.synchronize().unwrap();
        Some(g)
    } else {
        None
    };

    run_prefill(&mut layers, &mut d_xp, &mut d_hp, &mut d_qp, &mut d_kp, &mut d_vp, &mut d_ap, &mut d_gp, &mut d_up, &mut d_mp, &mut d_h1, &mut d_logits1, &mut d_tok);
    let mut tok_h = [0i32; 1];
    stream.memcpy_dtoh(&d_tok, &mut tok_h).unwrap();
    let mut target_toks = Vec::with_capacity(DECODE_STEPS + 1);
    target_toks.push(tok_h[0]);

    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for step in 0..DECODE_STEPS {
        stream.memcpy_htod(&[(PREFILL_LEN + step) as i32], &mut d_pos).unwrap();
        if let Some(ref g) = decode_graph {
            g.launch().unwrap();
        } else {
            enqueue_decode1(&mut layers, &mut d_tok, &d_pos, &mut d_xd, &mut d_h1, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits1);
        }
        stream.memcpy_dtoh(&d_tok, &mut tok_h).unwrap();
        target_toks.push(tok_h[0]);
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    ev_e.synchronize().unwrap();
    let dec_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;
    let last_logits_h = stream.clone_dtoh(&d_logits1).unwrap();

    let tpot_ms = dec_ms / (DECODE_STEPS as f64);
    let tok_s = 1000.0 / tpot_ms;
    let n_lin = LAYERS * (2 * D * D + 2 * D * KV_DIM + 3 * D * D_FF) + VOCAB * D;
    let kv_b = LAYERS * 2 * N_KV * (PREFILL_LEN + DECODE_STEPS / 2) * HEAD_DIM * 2;
    let eff_gbs = (n_lin as f64 * 0.5625 + kv_b as f64) / (tpot_ms * 1.0e6);

    let l2 = last_logits_h.iter().map(|&h| (h.to_f32() as f64).powi(2)).sum::<f64>().sqrt();
    let top_v = last_logits_h.iter().map(|&h| h.to_f32() as f64).fold(f64::NEG_INFINITY, f64::max);
    let mut th: u64 = 0xCBF29CE484222325;
    for &t in &target_toks { th = (th ^ (t as u64)).wrapping_mul(0x100000001B3); }

    let vram_bytes = (n_lin as f64 * 0.5625) as usize + VOCAB * D * 2 + LAYERS * 2 * N_KV * MAX_SEQ * HEAD_DIM * 2 + PREFILL_LEN * (4 * D + 2 * KV_DIM + 3 * D_FF) * 2;
    let vram_mb = (vram_bytes as f64) / (1024.0 * 1024.0);
    let chk = format!("fp:{:.1}:{:.4}:{:.5}:{:.1}:{:.1}", (th & 0xFFFF_FFFF) as f64, l2, top_v, target_toks[0] as f64, target_toks[target_toks.len() - 1] as f64);
    let lang = if use_graph { "rust_cuda_ptx_q4_cugraph" } else { "rust_cuda_ptx_q4" };

    println!(
        "RESULT|exercise=ex11_quantized_speculative|lang={}|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=tok/s|metric_val={:.2}|checksum={}",
        lang, tpot_ms, dec_ms, vram_mb, tok_s, chk
    );
    println!(
        "EXTRA|fmt=q4|tok_s={:.2}|tpot_ms={:.4}|eff_gbs={:.2}|tok_hash={}",
        tok_s, tpot_ms, eff_gbs, th & 0xFFFF_FFFF
    );
}
