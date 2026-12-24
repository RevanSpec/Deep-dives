use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const N: usize = 33_554_432; // 32 MiB par phase
const N_WORDS: usize = N / 4;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void hist256_privatized(
    const unsigned int* __restrict__ data,
    unsigned int* __restrict__ hist,
    unsigned int n_words
) {
    __shared__ unsigned int local_hist[256];
    unsigned int tid = threadIdx.x;
    local_hist[tid] = 0u;
    __syncthreads();

    unsigned int stride = blockDim.x * gridDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + tid; i < n_words; i += stride) {
        unsigned int w = data[i];
        atomicAdd(&local_hist[w & 0xFFu], 1u);
        atomicAdd(&local_hist[(w >> 8u) & 0xFFu], 1u);
        atomicAdd(&local_hist[(w >> 16u) & 0xFFu], 1u);
        atomicAdd(&local_hist[(w >> 24u) & 0xFFu], 1u);
    }

    __syncthreads();
    unsigned int cnt = local_hist[tid];
    if (cnt > 0u) {
        atomicAdd(&hist[tid], cnt);
    }
}
"#;

fn build_inputs() -> (Vec<u32>, Vec<u32>) {
    let mut uni_b = vec![0u8; N];
    let mut hot_b = vec![0u8; N];
    for i in 0..N {
        let iu = i as u32;
        uni_b[i] = (iu.wrapping_mul(2654435761) >> 24) as u8;
        let r = iu.wrapping_mul(2246822519) >> 22;
        hot_b[i] = if (r % 10) != 0 {
            (r & 3) as u8
        } else {
            ((r >> 2) & 255) as u8
        };
    }
    let to_u32 = |v: Vec<u8>| -> Vec<u32> {
        v.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    (to_u32(uni_b), to_u32(hot_b))
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions {
        arch: Some("sm_86"),
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC");
    let module = ctx.load_module(ptx).expect("module");
    let func = module.load_function("hist256_privatized").unwrap();

    let (uni, hot) = build_inputs();
    let mut d_uni = stream.alloc_zeros::<u32>(N_WORDS).unwrap();
    let mut d_hot = stream.alloc_zeros::<u32>(N_WORDS).unwrap();
    let mut d_ha = stream.alloc_zeros::<u32>(256).unwrap();
    let mut d_hb = stream.alloc_zeros::<u32>(256).unwrap();

    let cfg = LaunchConfig {
        grid_dim: (2048, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let nw_u32 = N_WORDS as u32;

    // Chauffe
    stream.memcpy_htod(&uni, &mut d_uni).unwrap();
    stream.memset_zeros(&mut d_ha).unwrap();
    unsafe { stream.launch_builder(&func).arg(&d_uni).arg(&mut d_ha).arg(&nw_u32).launch(cfg).unwrap() };
    stream.synchronize().unwrap();

    // Mesure E2E + Kernel (Phase A + Phase B)
    let t_e2e = Instant::now();
    stream.memcpy_htod(&uni, &mut d_uni).unwrap();
    stream.memcpy_htod(&hot, &mut d_hot).unwrap();
    stream.memset_zeros(&mut d_ha).unwrap();
    stream.memset_zeros(&mut d_hb).unwrap();

    let ev_a0 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe { stream.launch_builder(&func).arg(&d_uni).arg(&mut d_ha).arg(&nw_u32).launch(cfg).unwrap() };
    let ev_a1 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();

    let ev_b0 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe { stream.launch_builder(&func).arg(&d_hot).arg(&mut d_hb).arg(&nw_u32).launch(cfg).unwrap() };
    let ev_b1 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();

    let hist_a = stream.clone_dtoh(&d_ha).unwrap();
    let hist_b = stream.clone_dtoh(&d_hb).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_b1.synchronize().unwrap();

    let uni_ms = ev_a0.elapsed_ms(&ev_a1).unwrap() as f64;
    let hot_ms = ev_b0.elapsed_ms(&ev_b1).unwrap() as f64;
    let kernel_ms = uni_ms + hot_ms;

    let mut h: u64 = 0xCBF29CE484222325;
    let mut sum_a: u64 = 0;
    let mut sum_b: u64 = 0;
    for &c in &hist_a {
        sum_a += c as u64;
        h = (h ^ (c as u64)).wrapping_mul(0x100000001B3);
    }
    for &c in &hist_b {
        sum_b += c as u64;
        h = (h ^ (c as u64)).wrapping_mul(0x100000001B3);
    }
    let gbs = (2.0 * N as f64) / (kernel_ms * 1.0e6);
    let vram_mb = (N * 2) as f64 / (1024.0 * 1024.0);
    println!("EXTRA|uniform_ms={:.3}|hotspot_ms={:.3}", uni_ms, hot_ms);
    println!(
        "RESULT|exercise=ex04_histogram_atomics|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=exact:{}:{}:{}:{:016x}",
        kernel_ms, e2e_ms, vram_mb, gbs, sum_a, sum_b, hist_b[0], h
    );
}
