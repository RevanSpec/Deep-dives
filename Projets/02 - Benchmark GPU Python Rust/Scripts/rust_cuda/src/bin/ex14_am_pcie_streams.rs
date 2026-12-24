use cudarc::driver::{CudaContext, LaunchConfig, PinnedHostSlice, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const TOTAL_N: usize = 16_777_216; // 64 MiB
const CHUNKS: usize = 16;
const CHUNK_N: usize = TOTAL_N / CHUNKS; // 1_048_576 (4 MiB)
const N_STREAMS: usize = 4;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void stream_compute_16sin(
    const float* __restrict__ inp,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = inp[i];
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        v = v * 0.92f + 0.08f * sinf(v * 1.5f + 0.3f);
    }
    out[i] = v;
}
"#;

fn build_input() -> Vec<f32> {
    let mut inp = vec![0.0f32; TOTAL_N];
    for i in 0..TOTAL_N {
        inp[i] = (((i as u32).wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.02;
    }
    inp
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let def_stream = ctx.default_stream();
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let func = module.load_function("stream_compute_16sin").expect("load func");

    let inp_pageable = build_input();
    let mut out_pageable = vec![0.0f32; TOTAL_N];

    // Memoire hote epinglee (Pinned DMA, cacheable flags=0) + 4 streams asynchrones
    let mut h_in: Vec<PinnedHostSlice<f32>> = Vec::with_capacity(CHUNKS);
    let mut h_out: Vec<PinnedHostSlice<f32>> = Vec::with_capacity(CHUNKS);
    for c in 0..CHUNKS {
        let mut pin_i = unsafe { ctx.alloc_pinned_with_flags::<f32>(CHUNK_N, 0).unwrap() };
        pin_i.as_mut_slice().unwrap().copy_from_slice(&inp_pageable[c * CHUNK_N..(c + 1) * CHUNK_N]);
        let mut pin_o = unsafe { ctx.alloc_pinned_with_flags::<f32>(CHUNK_N, 0).unwrap() };
        pin_o.as_mut_slice().unwrap().fill(0.0);
        h_in.push(pin_i);
        h_out.push(pin_o);
    }

    let streams: Vec<_> = (0..N_STREAMS).map(|_| ctx.new_stream().unwrap()).collect();
    let mut d_in_s: Vec<_> = streams.iter().map(|s| s.alloc_zeros::<f32>(CHUNK_N).unwrap()).collect();
    let mut d_out_s: Vec<_> = streams.iter().map(|s| s.alloc_zeros::<f32>(CHUNK_N).unwrap()).collect();

    let mut d_full_in = def_stream.alloc_zeros::<f32>(TOTAL_N).unwrap();
    let mut d_full_out = def_stream.alloc_zeros::<f32>(TOTAL_N).unwrap();

    let chunk_i32 = CHUNK_N as i32;
    let total_i32 = TOTAL_N as i32;
    let cfg_chunk = LaunchConfig { grid_dim: ((CHUNK_N as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_full = LaunchConfig { grid_dim: ((TOTAL_N as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    // Chauffe
    for c in 0..N_STREAMS {
        streams[c].memcpy_htod(&h_in[c], &mut d_in_s[c]).unwrap();
        unsafe {
            streams[c].launch_builder(&func).arg(&d_in_s[c]).arg(&mut d_out_s[c]).arg(&chunk_i32).launch(cfg_chunk).unwrap();
        }
        streams[c].memcpy_dtoh(&d_out_s[c], &mut h_out[c]).unwrap();
    }
    for s in &streams { s.synchronize().unwrap(); }

    // 1) Mesure principale : Pipeline asynchrone 4 streams + memoire epinglee (recouvrement H2D // Compute // D2H)
    let t_pipe = Instant::now();
    for c in 0..CHUNKS {
        let s = c % N_STREAMS;
        streams[s].memcpy_htod(&h_in[c], &mut d_in_s[s]).unwrap();
        unsafe {
            streams[s].launch_builder(&func).arg(&d_in_s[s]).arg(&mut d_out_s[s]).arg(&chunk_i32).launch(cfg_chunk).unwrap();
        }
        streams[s].memcpy_dtoh(&d_out_s[s], &mut h_out[c]).unwrap();
    }
    for s in &streams { s.synchronize().unwrap(); }
    let pipelined_ms = t_pipe.elapsed().as_secs_f64() * 1000.0;

    // 2) Sonde EXTRA : Transfert synchrone naif depuis memoire paginee (1 seul stream)
    let t_sync = Instant::now();
    def_stream.memcpy_htod(&inp_pageable, &mut d_full_in).unwrap();
    unsafe {
        def_stream.launch_builder(&func).arg(&d_full_in).arg(&mut d_full_out).arg(&total_i32).launch(cfg_full).unwrap();
    }
    def_stream.memcpy_dtoh(&d_full_out, &mut out_pageable).unwrap();
    def_stream.synchronize().unwrap();
    let sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;

    // Validation sur la sortie pipelinee
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut v0 = 0.0f32;
    let mut vmid = 0.0f32;
    let mut vlast = 0.0f32;
    for c in 0..CHUNKS {
        let sl = h_out[c].as_slice().unwrap();
        if c == 0 { v0 = sl[0]; }
        if c == CHUNKS / 2 { vmid = sl[0]; }
        if c == CHUNKS - 1 { vlast = sl[CHUNK_N - 1]; }
        for &v in sl {
            let vf = v as f64;
            sum += vf;
            sum_sq += vf * vf;
        }
    }
    let l2 = sum_sq.sqrt();
    let bytes = 2.0 * (TOTAL_N as f64) * 4.0;
    let gbs = bytes / (pipelined_ms * 1.0e6);
    let vram_mb = (N_STREAMS * 2 * CHUNK_N * 4) as f64 / (1024.0 * 1024.0);

    println!(
        "EXTRA|sync_pageable_ms={:.3}|pipelined_ms={:.3}|overlap_gain_x={:.2}",
        sync_ms, pipelined_ms, sync_ms / pipelined_ms
    );
    println!(
        "RESULT|exercise=ex14_am_pcie_streams|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        pipelined_ms, pipelined_ms, vram_mb, gbs, l2, sum, v0, vmid, vlast
    );
}
