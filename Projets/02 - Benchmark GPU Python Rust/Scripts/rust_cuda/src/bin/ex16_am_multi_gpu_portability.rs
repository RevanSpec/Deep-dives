use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const W: usize = 4096;
const H: usize = 2048;
const N: usize = W * H;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void blur_h(const float* __restrict__ src, float* __restrict__ dst, int w, int h) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;
    int row = r * w;
    int cm2 = max(c - 2, 0);
    int cm1 = max(c - 1, 0);
    int cp1 = min(c + 1, w - 1);
    int cp2 = min(c + 2, w - 1);
    dst[row + c] = 0.0625f * src[row + cm2]
        + 0.25f * src[row + cm1]
        + 0.375f * src[row + c]
        + 0.25f * src[row + cp1]
        + 0.0625f * src[row + cp2];
}

extern "C" __global__ void blur_v(const float* __restrict__ src, float* __restrict__ dst, int w, int h) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;
    int rm2 = max(r - 2, 0) * w;
    int rm1 = max(r - 1, 0) * w;
    int rc = r * w;
    int rp1 = min(r + 1, h - 1) * w;
    int rp2 = min(r + 2, h - 1) * w;
    dst[rc + c] = 0.0625f * src[rm2 + c]
        + 0.25f * src[rm1 + c]
        + 0.375f * src[rc + c]
        + 0.25f * src[rp1 + c]
        + 0.0625f * src[rp2 + c];
}

extern "C" __global__ void aces_gamma(const float* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = src[i];
    float m = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    m = fminf(fmaxf(m, 0.0f), 1.0f);
    dst[i] = powf(m, 0.45454545f);
}
"#;

fn build_hdr() -> Vec<f32> {
    let mut img = vec![0.0f32; N];
    let scale = 4.0f32 / 4096.0f32;
    for i in 0..N {
        img[i] = (((i as u32).wrapping_mul(2654435761) >> 20) as f32) * scale;
    }
    img
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let f_bh = module.load_function("blur_h").unwrap();
    let f_bv = module.load_function("blur_v").unwrap();
    let f_ac = module.load_function("aces_gamma").unwrap();

    let img = build_hdr();
    let mut d_in = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_t1 = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_t2 = stream.alloc_zeros::<f32>(N).unwrap();

    let w_i = W as i32;
    let h_i = H as i32;
    let n_i = N as i32;
    let cfg_2d = LaunchConfig { grid_dim: ((W as u32) / 16, (H as u32) / 16, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };
    let cfg_1d = LaunchConfig { grid_dim: ((N as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    // Chauffe
    stream.memcpy_htod(&img, &mut d_in).unwrap();
    unsafe {
        stream.launch_builder(&f_bh).arg(&d_in).arg(&mut d_t1).arg(&w_i).arg(&h_i).launch(cfg_2d).unwrap();
        stream.launch_builder(&f_bv).arg(&d_t1).arg(&mut d_t2).arg(&w_i).arg(&h_i).launch(cfg_2d).unwrap();
        stream.launch_builder(&f_ac).arg(&d_t2).arg(&mut d_t1).arg(&n_i).launch(cfg_1d).unwrap();
    }
    stream.synchronize().unwrap();

    // Mesure E2E + Kernel (3 passes)
    let t_e2e = Instant::now();
    stream.memcpy_htod(&img, &mut d_in).unwrap();
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe {
        stream.launch_builder(&f_bh).arg(&d_in).arg(&mut d_t1).arg(&w_i).arg(&h_i).launch(cfg_2d).unwrap();
        stream.launch_builder(&f_bv).arg(&d_t1).arg(&mut d_t2).arg(&w_i).arg(&h_i).launch(cfg_2d).unwrap();
        stream.launch_builder(&f_ac).arg(&d_t2).arg(&mut d_t1).arg(&n_i).launch(cfg_1d).unwrap();
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let out = stream.clone_dtoh(&d_t1).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &out {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = 3.0 * 2.0 * (N as f64) * 4.0;
    let gbs = bytes / (kernel_ms * 1.0e6);
    let vram_mb = (3 * N * 4) as f64 / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex16_am_multi_gpu_portability|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, gbs, l2, sum, out[0], out[(H / 2) * W + (W / 2)], out[N - 1]
    );
}
