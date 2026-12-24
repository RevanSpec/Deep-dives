use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const N: usize = 16_387; // 2^14 + 3
const EPS2: f32 = 1.0e-5;
const BLOCK: u32 = 256;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void nbody_tiled(
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ pz,
    const float* __restrict__ mass,
    float* __restrict__ ax,
    float* __restrict__ ay,
    float* __restrict__ az,
    int n,
    float eps2
) {
    __shared__ float sx[256];
    __shared__ float sy[256];
    __shared__ float sz[256];
    __shared__ float sm[256];

    int i = blockIdx.x * 256 + threadIdx.x;
    float xi = (i < n) ? px[i] : 0.0f;
    float yi = (i < n) ? py[i] : 0.0f;
    float zi = (i < n) ? pz[i] : 0.0f;

    float fx = 0.0f;
    float fy = 0.0f;
    float fz = 0.0f;

    int num_tiles = (n + 255) / 256;
    for (int t = 0; t < num_tiles; ++t) {
        int j = t * 256 + threadIdx.x;
        if (j < n) {
            sx[threadIdx.x] = px[j];
            sy[threadIdx.x] = py[j];
            sz[threadIdx.x] = pz[j];
            sm[threadIdx.x] = mass[j];
        } else {
            sx[threadIdx.x] = 0.0f;
            sy[threadIdx.x] = 0.0f;
            sz[threadIdx.x] = 0.0f;
            sm[threadIdx.x] = 0.0f;
        }
        __syncthreads();

        #pragma unroll 8
        for (int k = 0; k < 256; ++k) {
            float dx = sx[k] - xi;
            float dy = sy[k] - yi;
            float dz = sz[k] - zi;
            float d2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv_d = rsqrtf(d2);
            float inv_d3 = inv_d * inv_d * inv_d;
            float s = sm[k] * inv_d3;
            fx += dx * s;
            fy += dy * s;
            fz += dz * s;
        }
        __syncthreads();
    }

    if (i < n) {
        ax[i] = fx;
        ay[i] = fy;
        az[i] = fz;
    }
}
"#;

fn build_bodies() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut px = vec![0.0f32; N];
    let mut py = vec![0.0f32; N];
    let mut pz = vec![0.0f32; N];
    let mut mass = vec![0.0f32; N];
    let inv = 1.0f32 / 16_777_216.0f32;
    for i in 0..N {
        if i < 4 {
            px[i] = if (i & 1) == 0 { -5.0 } else { 5.0 };
            py[i] = if (i & 2) == 0 { -5.0 } else { 5.0 };
            pz[i] = 0.0;
            mass[i] = 10_000.0;
        } else if i < 20 {
            px[i] = 0.5 + (i - 4) as f32 * 0.0002;
            py[i] = -0.5 + ((i * 7) % 11) as f32 * 0.0002;
            pz[i] = 0.25 + ((i * 3) % 5) as f32 * 0.0002;
            mass[i] = 1.0;
        } else {
            let iu = i as u32;
            let h1 = (iu.wrapping_mul(2654435761) >> 8) as f32 * inv;
            let h2 = (iu.wrapping_mul(2246822519) >> 8) as f32 * inv;
            let h3 = (iu.wrapping_mul(3266489917) >> 8) as f32 * inv;
            let h4 = (iu.wrapping_mul(668265263) >> 8) as f32 * inv;
            px[i] = h1 * 20.0 - 10.0;
            py[i] = h2 * 20.0 - 10.0;
            pz[i] = h3 * 20.0 - 10.0;
            mass[i] = 0.1 + 0.9 * h4;
        }
    }
    (px, py, pz, mass)
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions {
        arch: Some("sm_86"),
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let func = module.load_function("nbody_tiled").expect("load kernel");

    let (px, py, pz, mass) = build_bodies();
    let mut d_px = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_py = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_pz = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_m = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_ax = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_ay = stream.alloc_zeros::<f32>(N).unwrap();
    let mut d_az = stream.alloc_zeros::<f32>(N).unwrap();

    let n_i32 = N as i32;
    let eps2 = EPS2;
    let cfg = LaunchConfig {
        grid_dim: (((N as u32) + BLOCK - 1) / BLOCK, 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };

    // Chauffe
    stream.memcpy_htod(&px, &mut d_px).unwrap();
    stream.memcpy_htod(&py, &mut d_py).unwrap();
    stream.memcpy_htod(&pz, &mut d_pz).unwrap();
    stream.memcpy_htod(&mass, &mut d_m).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_px)
            .arg(&d_py)
            .arg(&d_pz)
            .arg(&d_m)
            .arg(&mut d_ax)
            .arg(&mut d_ay)
            .arg(&mut d_az)
            .arg(&n_i32)
            .arg(&eps2)
            .launch(cfg)
            .unwrap();
    }
    stream.synchronize().unwrap();

    // Mesure E2E + Kernel
    let t_e2e = Instant::now();
    stream.memcpy_htod(&px, &mut d_px).unwrap();
    stream.memcpy_htod(&py, &mut d_py).unwrap();
    stream.memcpy_htod(&pz, &mut d_pz).unwrap();
    stream.memcpy_htod(&mass, &mut d_m).unwrap();
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_px)
            .arg(&d_py)
            .arg(&d_pz)
            .arg(&d_m)
            .arg(&mut d_ax)
            .arg(&mut d_ay)
            .arg(&mut d_az)
            .arg(&n_i32)
            .arg(&eps2)
            .launch(cfg)
            .unwrap();
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let ax = stream.clone_dtoh(&d_ax).unwrap();
    let ay = stream.clone_dtoh(&d_ay).unwrap();
    let az = stream.clone_dtoh(&d_az).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    let l2_ax = ax.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let l2_ay = ay.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let l2_az = az.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let flops = 20.0 * (N as f64) * (N as f64);
    let tflops = flops / (kernel_ms * 1.0e9);
    let vram_mb = (N * 4 * 7) as f64 / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex05_nbody_3d|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=TFLOP/s|metric_val={:.4}|checksum=fp:{:.4}:{:.4}:{:.4}:{:.4}:{:.4}:{:.4}",
        kernel_ms, e2e_ms, vram_mb, tflops, l2_ax, l2_ay, l2_az, ax[0], ay[4], az[N - 1]
    );
}
