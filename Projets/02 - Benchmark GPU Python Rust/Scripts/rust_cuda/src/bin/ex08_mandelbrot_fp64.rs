use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const W: usize = 2048;
const H: usize = 2048;
const MAX_ITER: u32 = 1024;
const X0: f64 = -0.748;
const X1: f64 = -0.742;
const Y0: f64 = 0.098;
const Y1: f64 = 0.104;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void mandelbrot_f32(
    unsigned int* __restrict__ out,
    int w,
    int h,
    float x0,
    float y0,
    float dx,
    float dy,
    unsigned int max_iter
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;

    float cx = x0 + (float)c * dx;
    float cy = y0 + (float)r * dy;
    float zr = 0.0f;
    float zi = 0.0f;
    unsigned int it = 0;
    while (it < max_iter) {
        float zr2 = zr * zr;
        float zi2 = zi * zi;
        if (zr2 + zi2 > 4.0f) break;
        zi = 2.0f * zr * zi + cy;
        zr = zr2 - zi2 + cx;
        ++it;
    }
    out[r * w + c] = it;
}

extern "C" __global__ void mandelbrot_f64(
    unsigned int* __restrict__ out,
    int w,
    int h,
    double x0,
    double y0,
    double dx,
    double dy,
    unsigned int max_iter
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;

    double cx = x0 + (double)c * dx;
    double cy = y0 + (double)r * dy;
    double zr = 0.0;
    double zi = 0.0;
    unsigned int it = 0;
    while (it < max_iter) {
        double zr2 = zr * zr;
        double zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) break;
        zi = 2.0 * zr * zi + cy;
        zr = zr2 - zi2 + cx;
        ++it;
    }
    out[r * w + c] = it;
}
"#;

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions {
        arch: Some("sm_86"),
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let f32_k = module.load_function("mandelbrot_f32").expect("load f32");
    let f64_k = module.load_function("mandelbrot_f64").expect("load f64");

    let mut d_out = stream.alloc_zeros::<u32>(W * H).unwrap();
    let mut d_out64 = stream.alloc_zeros::<u32>(512 * 512).unwrap();

    let w_i32 = W as i32;
    let h_i32 = H as i32;
    let x0_f = X0 as f32;
    let y0_f = Y0 as f32;
    let dx_f = (X1 as f32 - X0 as f32) / (W as f32);
    let dy_f = (Y1 as f32 - Y0 as f32) / (H as f32);
    let max_it = MAX_ITER;

    let cfg32 = LaunchConfig {
        grid_dim: ((W as u32) / 16, (H as u32) / 16, 1),
        block_dim: (16, 16, 1),
        shared_mem_bytes: 0,
    };

    let w64_i32 = 512i32;
    let h64_i32 = 512i32;
    let x0_d = X0;
    let y0_d = Y0;
    let dx_d = (X1 - X0) / 512.0;
    let dy_d = (Y1 - Y0) / 512.0;
    let cfg64 = LaunchConfig {
        grid_dim: (512 / 16, 512 / 16, 1),
        block_dim: (16, 16, 1),
        shared_mem_bytes: 0,
    };

    // Chauffe
    unsafe {
        stream.launch_builder(&f32_k).arg(&mut d_out).arg(&w_i32).arg(&h_i32).arg(&x0_f).arg(&y0_f).arg(&dx_f).arg(&dy_f).arg(&max_it).launch(cfg32).unwrap();
        stream.launch_builder(&f64_k).arg(&mut d_out64).arg(&w64_i32).arg(&h64_i32).arg(&x0_d).arg(&y0_d).arg(&dx_d).arg(&dy_d).arg(&max_it).launch(cfg64).unwrap();
    }
    stream.synchronize().unwrap();

    // Mesure principale FP32 (E2E + Kernel)
    let t_e2e = Instant::now();
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe {
        stream.launch_builder(&f32_k).arg(&mut d_out).arg(&w_i32).arg(&h_i32).arg(&x0_f).arg(&y0_f).arg(&dx_f).arg(&dy_f).arg(&max_it).launch(cfg32).unwrap();
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let out = stream.clone_dtoh(&d_out).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    // Sonde EXTRA : FP64 (512 x 512) sur Ampere sm_86 (ratio materiel 1:64)
    let ev64_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe {
        stream.launch_builder(&f64_k).arg(&mut d_out64).arg(&w64_i32).arg(&h64_i32).arg(&x0_d).arg(&y0_d).arg(&dx_d).arg(&dy_d).arg(&max_it).launch(cfg64).unwrap();
    }
    let ev64_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    ev64_e.synchronize().unwrap();
    let fp64_ms = ev64_s.elapsed_ms(&ev64_e).unwrap() as f64;
    let fp64_slowdown = (fp64_ms * 16.0) / kernel_ms;

    let mut total_iters: u64 = 0;
    let mut inside: u64 = 0;
    let mut q0: u64 = 0;
    let mut q1: u64 = 0;
    let mut q2: u64 = 0;
    for r in 0..H {
        for c in 0..W {
            let v = out[r * W + c] as u64;
            total_iters += v;
            if v == MAX_ITER as u64 {
                inside += 1;
            }
            if r < H / 2 && c < W / 2 {
                q0 += v;
            } else if r < H / 2 && c >= W / 2 {
                q1 += v;
            } else if r >= H / 2 && c < W / 2 {
                q2 += v;
            }
        }
    }
    let giters_s = (total_iters as f64) / (kernel_ms * 1.0e6);
    let vram_mb = (W * H * 4) as f64 / (1024.0 * 1024.0);

    println!(
        "EXTRA|fp64_512_ms={:.3}|fp64_vs_fp32_slowdown={:.2}",
        fp64_ms, fp64_slowdown
    );
    println!(
        "RESULT|exercise=ex08_mandelbrot_fp64|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GIters/s|metric_val={:.3}|checksum=fp:{}:{}:{}:{}:{}",
        kernel_ms, e2e_ms, vram_mb, giters_s, total_iters, inside, q0, q1, q2
    );
}
