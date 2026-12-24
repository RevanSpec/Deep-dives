use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const N: usize = 4096;
const LAUNCHES: usize = 10_000;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void micro_fma_step(
    const float* __restrict__ b,
    const float* __restrict__ x,
    const float* __restrict__ a,
    float* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = b[i] + x[i] * a[i];
    }
}
"#;

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let func = module.load_function("micro_fma_step").expect("load func");

    let mut x0 = vec![0.0f32; N];
    let a = vec![0.9995f32; N];
    let mut b = vec![0.0f32; N];
    for i in 0..N {
        x0[i] = 0.5 + ((i & 31) as f32) * 0.01;
        b[i] = 0.001 + ((i % 17) as f32) * 0.0001;
    }

    let mut d_x = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_y = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_a = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_b = stream.alloc_zeros::<f32>(N).unwrap();

    let n_i32 = N as i32;
    let cfg = LaunchConfig {
        grid_dim: ((N as u32) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    // Chauffe (100 lancements)
    stream.memcpy_htod(&x0, &mut d_x).unwrap();
    stream.memcpy_htod(&a, &mut d_a).unwrap();
    stream.memcpy_htod(&b, &mut d_b).unwrap();
    for k in 0..100 {
        unsafe {
            if k % 2 == 0 {
                stream.launch_builder(&func).arg(&d_b).arg(&d_x).arg(&d_a).arg(&mut d_y).arg(&n_i32).launch(cfg).unwrap();
            } else {
                stream.launch_builder(&func).arg(&d_b).arg(&d_y).arg(&d_a).arg(&mut d_x).arg(&n_i32).launch(cfg).unwrap();
            }
        }
    }
    stream.synchronize().unwrap();

    // Mesure principale : 10 000 lancements de micro-kernels (latence soumission hote + execution GPU)
    let t_e2e = Instant::now();
    stream.memcpy_htod(&x0, &mut d_x).unwrap();
    stream.memcpy_htod(&a, &mut d_a).unwrap();
    stream.memcpy_htod(&b, &mut d_b).unwrap();
    stream.synchronize().unwrap();

    let t_k = Instant::now();
    for k in 0..LAUNCHES {
        unsafe {
            if k % 2 == 0 {
                stream.launch_builder(&func).arg(&d_b).arg(&d_x).arg(&d_a).arg(&mut d_y).arg(&n_i32).launch(cfg).unwrap();
            } else {
                stream.launch_builder(&func).arg(&d_b).arg(&d_y).arg(&d_a).arg(&mut d_x).arg(&n_i32).launch(cfg).unwrap();
            }
        }
    }
    stream.synchronize().unwrap();
    let kernel_ms = t_k.elapsed().as_secs_f64() * 1000.0;

    let out = stream.clone_dtoh(&d_x).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &out {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let k_launches_s = (LAUNCHES as f64) / kernel_ms;
    let us_per = (kernel_ms * 1000.0) / (LAUNCHES as f64);
    let vram_mb = (N * 4 * 4) as f64 / (1024.0 * 1024.0);

    println!("EXTRA|us_per_launch={:.3}", us_per);
    println!(
        "RESULT|exercise=ex13_am_launch_overhead|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=kLaunches/s|metric_val={:.2}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, k_launches_s, l2, sum, out[0], out[N / 2], out[N - 1]
    );
}
