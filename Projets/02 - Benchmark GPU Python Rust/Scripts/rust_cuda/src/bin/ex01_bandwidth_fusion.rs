use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const N: usize = 16_777_217; // 2^24 + 1

const KERNEL_SRC: &str = r#"
extern "C" __global__ void fused_ex01(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    float* __restrict__ y,
    int n
) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float z = 1.75f * a[i] - 0.65f * b[i] + c[i];
        float s = z / (1.0f + expf(-z));
        y[i] = s * s + 0.125f * z;
    }
}
"#;

fn build_inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut a = vec![0.0f32; N];
    let mut b = vec![0.0f32; N];
    let mut c = vec![0.0f32; N];
    for i in 0..N {
        a[i] = ((((i.wrapping_mul(17).wrapping_add(3)) & 1023) as i32) - 512) as f32 * 0.015625;
        b[i] = ((((i.wrapping_mul(31).wrapping_add(7)) & 1023) as i32) - 512) as f32 * 0.015625;
        c[i] = ((((i.wrapping_mul(13).wrapping_add(11)) & 255) as i32) - 128) as f32 * 0.0078125;
    }
    a[0] = 0.0;
    b[0] = 0.0;
    c[0] = -0.0;
    a[1] = 10.0;
    b[1] = 0.0;
    c[1] = 0.5;
    a[N - 1] = -10.0;
    b[N - 1] = 0.0;
    c[N - 1] = -0.5;
    (a, b, c)
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();

    let opts = CompileOptions {
        arch: Some("sm_86"),
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load_module");
    let func = module.load_function("fused_ex01").expect("load_function");

    let (a, b, c) = build_inputs();
    let mut d_a = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_b = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_c = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_y = stream.alloc_zeros::<f32>(N).unwrap();

    let cfg = LaunchConfig {
        grid_dim: (4096, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let n_i32 = N as i32;

    // Chauffe GPU
    stream.memcpy_htod(&a, &mut d_a).unwrap();
    stream.memcpy_htod(&b, &mut d_b).unwrap();
    stream.memcpy_htod(&c, &mut d_c).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_a)
            .arg(&d_b)
            .arg(&d_c)
            .arg(&mut d_y)
            .arg(&n_i32)
            .launch(cfg)
            .unwrap();
    }
    stream.synchronize().unwrap();

    // Mesure E2E + Kernel (CUDA Events)
    let t_e2e = Instant::now();
    stream.memcpy_htod(&a, &mut d_a).unwrap();
    stream.memcpy_htod(&b, &mut d_b).unwrap();
    stream.memcpy_htod(&c, &mut d_c).unwrap();
    let ev_start = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_a)
            .arg(&d_b)
            .arg(&d_c)
            .arg(&mut d_y)
            .arg(&n_i32)
            .launch(cfg)
            .unwrap();
    }
    let ev_end = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let y = stream.clone_dtoh(&d_y).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_end.synchronize().unwrap();
    let kernel_ms = ev_start.elapsed_ms(&ev_end).unwrap() as f64;

    let mut sum_y = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &y {
        let vf = v as f64;
        sum_y += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let gbs = (16.0 * N as f64) / (kernel_ms * 1.0e6);
    let vram_mb = (N * 4 * 4) as f64 / (1024.0 * 1024.0);
    let chk = format!(
        "fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}",
        sum_y, l2, y[0], y[1], y[N / 2], y[N - 1]
    );
    println!(
        "RESULT|exercise=ex01_bandwidth_fusion|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum={}",
        kernel_ms, e2e_ms, vram_mb, gbs, chk
    );
}
