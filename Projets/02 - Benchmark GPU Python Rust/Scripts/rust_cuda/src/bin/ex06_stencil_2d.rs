use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const H: usize = 2050;
const W: usize = 2050;
const STEPS: usize = 40;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void stencil_halo_2d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int h,
    int w
) {
    // Tuile 16x16 + halo 1 cellule -> 18x19 (padding +1 anti bank-conflicts)
    __shared__ float tile[18][19];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int r0 = blockIdx.y * 16;
    int c0 = blockIdx.x * 16;

    // Chargement cooperatif de la tuile 18x18 (324 elements par 256 threads)
    int tid = ty * 16 + tx;
    for (int idx = tid; idx < 324; idx += 256) {
        int lr = idx / 18;
        int lc = idx - lr * 18;
        int gr = r0 + lr;
        int gc = c0 + lc;
        tile[lr][lc] = (gr < h && gc < w) ? src[gr * w + gc] : 0.0f;
    }
    __syncthreads();

    int gr = r0 + ty + 1;
    int gc = c0 + tx + 1;
    if (gr < h - 1 && gc < w - 1) {
        int sr = ty + 1;
        int sc = tx + 1;
        float val = 0.50f * tile[sr][sc]
            + 0.10f * (tile[sr - 1][sc] + tile[sr + 1][sc] + tile[sr][sc - 1] + tile[sr][sc + 1])
            + 0.025f * (tile[sr - 1][sc - 1] + tile[sr - 1][sc + 1] + tile[sr + 1][sc - 1] + tile[sr + 1][sc + 1]);
        dst[gr * w + gc] = val;
    }
}

extern "C" __global__ void stencil_strided_2d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int h,
    int w
) {
    // Acces non-coalesces intentionnels (threadIdx.x varie la ligne -> stride = W = 2050 floats)
    int gr = blockIdx.x * 16 + threadIdx.x + 1;
    int gc = blockIdx.y * 16 + threadIdx.y + 1;
    if (gr < h - 1 && gc < w - 1) {
        int up = (gr - 1) * w;
        int mid = gr * w;
        int dn = (gr + 1) * w;
        dst[mid + gc] = 0.50f * src[mid + gc]
            + 0.10f * (src[up + gc] + src[dn + gc] + src[mid + gc - 1] + src[mid + gc + 1])
            + 0.025f * (src[up + gc - 1] + src[up + gc + 1] + src[dn + gc - 1] + src[dn + gc + 1]);
    }
}
"#;

fn build_grid() -> Vec<f32> {
    let mut g = vec![0.0f32; H * W];
    let inv = 1.0f32 / 65536.0f32;
    for r in 0..H {
        let row = r * W;
        for c in 0..W {
            if r == 0 {
                g[row + c] = 50.0;
            } else if c == 0 {
                g[row + c] = 25.0;
            } else if r == H - 1 || c == W - 1 {
                g[row + c] = 0.0;
            } else {
                let idx = (row + c) as u32;
                let mut v = ((idx.wrapping_mul(2654435761) >> 16) as f32) * inv;
                if (960..1090).contains(&r) && (960..1090).contains(&c) {
                    v += 100.0;
                }
                g[row + c] = v;
            }
        }
    }
    g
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
    let f_halo = module.load_function("stencil_halo_2d").expect("load halo");
    let f_strided = module.load_function("stencil_strided_2d").expect("load strided");

    let init = build_grid();
    let mut d_a = stream.alloc_zeros::<f32>(H * W).unwrap();
    let mut d_b = stream.alloc_zeros::<f32>(H * W).unwrap();

    let h_i32 = H as i32;
    let w_i32 = W as i32;
    let gx = ((W - 2) as u32 + 15) / 16;
    let gy = ((H - 2) as u32 + 15) / 16;
    let cfg = LaunchConfig {
        grid_dim: (gx, gy, 1),
        block_dim: (16, 16, 1),
        shared_mem_bytes: 0,
    };

    // Chauffe
    stream.memcpy_htod(&init, &mut d_a).unwrap();
    stream.memcpy_htod(&init, &mut d_b).unwrap();
    unsafe {
        stream.launch_builder(&f_halo).arg(&d_a).arg(&mut d_b).arg(&h_i32).arg(&w_i32).launch(cfg).unwrap();
        stream.launch_builder(&f_strided).arg(&d_b).arg(&mut d_a).arg(&h_i32).arg(&w_i32).launch(cfg).unwrap();
    }
    stream.synchronize().unwrap();

    // Mesure principale : 40 pas halo SRAM (E2E + Kernel)
    let t_e2e = Instant::now();
    stream.memcpy_htod(&init, &mut d_a).unwrap();
    stream.memcpy_htod(&init, &mut d_b).unwrap();
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for step in 0..STEPS {
        if step % 2 == 0 {
            unsafe {
                stream.launch_builder(&f_halo).arg(&d_a).arg(&mut d_b).arg(&h_i32).arg(&w_i32).launch(cfg).unwrap();
            }
        } else {
            unsafe {
                stream.launch_builder(&f_halo).arg(&d_b).arg(&mut d_a).arg(&h_i32).arg(&w_i32).launch(cfg).unwrap();
            }
        }
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let res = stream.clone_dtoh(&d_a).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    // Sonde EXTRA : 10 pas coalesces vs 10 pas strided
    let ev_c0 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for step in 0..10 {
        if step % 2 == 0 {
            unsafe { stream.launch_builder(&f_halo).arg(&d_a).arg(&mut d_b).arg(&h_i32).arg(&w_i32).launch(cfg).unwrap(); }
        } else {
            unsafe { stream.launch_builder(&f_halo).arg(&d_b).arg(&mut d_a).arg(&h_i32).arg(&w_i32).launch(cfg).unwrap(); }
        }
    }
    let ev_c1 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let ev_s0 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for step in 0..10 {
        if step % 2 == 0 {
            unsafe { stream.launch_builder(&f_strided).arg(&d_a).arg(&mut d_b).arg(&h_i32).arg(&w_i32).launch(cfg).unwrap(); }
        } else {
            unsafe { stream.launch_builder(&f_strided).arg(&d_b).arg(&mut d_a).arg(&h_i32).arg(&w_i32).launch(cfg).unwrap(); }
        }
    }
    let ev_s1 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    ev_s1.synchronize().unwrap();
    let coal_ms = ev_c0.elapsed_ms(&ev_c1).unwrap() as f64;
    let strided_ms = ev_s0.elapsed_ms(&ev_s1).unwrap() as f64;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &res {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (STEPS as f64) * 2.0 * ((H - 2) as f64) * ((W - 2) as f64) * 4.0;
    let gbs = bytes / (kernel_ms * 1.0e6);
    let vram_mb = (H * W * 4 * 2) as f64 / (1024.0 * 1024.0);

    println!(
        "EXTRA|coalesced_10_ms={:.3}|strided_10_ms={:.3}|penalty_x={:.2}",
        coal_ms,
        strided_ms,
        strided_ms / coal_ms
    );
    println!(
        "RESULT|exercise=ex06_stencil_2d|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms,
        e2e_ms,
        vram_mb,
        gbs,
        sum,
        l2,
        res[1 * W + 1],
        res[1024 * W + 1024],
        res[2048 * W + 2048]
    );
}
