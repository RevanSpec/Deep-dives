use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const M: usize = 262_144; // 2^18
const ITERS: usize = 20;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void spmv_light_rows(
    const unsigned int* __restrict__ light_rows,
    int n_light,
    const unsigned int* __restrict__ row_ptr,
    const unsigned int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ x,
    const float* __restrict__ b,
    float* __restrict__ y
) {
    // CSR-Vector : 16 threads (demi-warp) par ligne legere -> acces 100% coalesces sur col_idx/vals
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int row_slot = gid >> 4;
    int lane = gid & 15;
    if (row_slot >= n_light) return;

    unsigned int r = light_rows[row_slot];
    unsigned int start = row_ptr[r];
    unsigned int end = row_ptr[r + 1];
    float acc = 0.0f;
    for (unsigned int p = start + lane; p < end; p += 16) {
        acc += vals[p] * __ldg(&x[col_idx[p]]);
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane == 0) {
        y[r] = acc + b[r];
    }
}

extern "C" __global__ void spmv_heavy_rows(
    const unsigned int* __restrict__ heavy_rows,
    int n_heavy,
    const unsigned int* __restrict__ row_ptr,
    const unsigned int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ x,
    const float* __restrict__ b,
    float* __restrict__ y
) {
    __shared__ float sdata[256];
    int bidx = blockIdx.x;
    if (bidx >= n_heavy) return;
    unsigned int r = heavy_rows[bidx];
    unsigned int start = row_ptr[r];
    unsigned int end = row_ptr[r + 1];
    int tx = threadIdx.x;

    float acc = 0.0f;
    for (unsigned int p = start + tx; p < end; p += 256) {
        acc += vals[p] * __ldg(&x[col_idx[p]]);
    }
    sdata[tx] = acc;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) {
            sdata[tx] += sdata[tx + stride];
        }
        __syncthreads();
    }
    if (tx == 0) {
        y[r] = sdata[0] + b[r];
    }
}

extern "C" __global__ void spmv_naive_1t(
    int m,
    const unsigned int* __restrict__ row_ptr,
    const unsigned int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ x,
    const float* __restrict__ b,
    float* __restrict__ y
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    unsigned int start = row_ptr[r];
    unsigned int end = row_ptr[r + 1];
    float acc = 0.0f;
    for (unsigned int p = start; p < end; ++p) {
        acc += vals[p] * __ldg(&x[col_idx[p]]);
    }
    y[r] = acc + b[r];
}
"#;

fn build_csr() -> (Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut row_ptr = Vec::with_capacity(M + 1);
    row_ptr.push(0u32);
    let mut total: u32 = 0;
    for r in 0..M {
        let deg: u32 = if (r & 4095) == 0 {
            16_384
        } else if (r & 255) == 0 {
            512
        } else {
            16
        };
        total += deg;
        row_ptr.push(total);
    }
    let nnz = total as usize;
    let mut col_idx = vec![0u32; nnz];
    let mut vals = vec![0.0f32; nnz];
    for r in 0..M {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        let deg = end - start;
        let scale = 0.85f32 / (deg as f32);
        let rh = (r as u32).wrapping_mul(2654435761);
        for k in 0..deg {
            let p = start + k;
            let col = ((rh ^ (k as u32).wrapping_mul(2246822519)) >> 14) & 0x3FFFF;
            col_idx[p] = col;
            let sign = if ((r ^ k) & 1) == 0 { 1.0f32 } else { -0.5f32 };
            vals[p] = sign * scale;
        }
    }
    let mut x = vec![0.0f32; M];
    let mut b = vec![0.0f32; M];
    for r in 0..M {
        x[r] = 1.0 + ((r & 63) as f32) * 0.01;
        b[r] = 0.15 + (((r.wrapping_mul(17)) & 31) as f32) * 0.01;
    }
    (row_ptr, col_idx, vals, x, b)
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
    let f_light = module.load_function("spmv_light_rows").expect("load light");
    let f_heavy = module.load_function("spmv_heavy_rows").expect("load heavy");
    let f_naive = module.load_function("spmv_naive_1t").expect("load naive");

    let (row_ptr, col_idx, vals, x0, b) = build_csr();
    let nnz = col_idx.len();

    let mut d_rp = stream.alloc_zeros::<u32>(M + 1).unwrap();
    let mut d_ci = stream.alloc_zeros::<u32>(nnz).unwrap();
    let mut d_va = stream.alloc_zeros::<f32>(nnz).unwrap();
    let mut d_x = stream.alloc_zeros::<f32>(M).unwrap();
    let mut d_y = stream.alloc_zeros::<f32>(M).unwrap();
    let mut d_b = stream.alloc_zeros::<f32>(M).unwrap();

    // Chauffe
    let mut heavy_w = Vec::new();
    let mut light_w = Vec::with_capacity(M);
    for r in 0..M {
        if row_ptr[r + 1] - row_ptr[r] >= 256 {
            heavy_w.push(r as u32);
        } else {
            light_w.push(r as u32);
        }
    }
    let mut d_heavy = stream.clone_htod(&heavy_w).unwrap();
    let mut d_light = stream.clone_htod(&light_w).unwrap();
    let n_heavy = heavy_w.len() as i32;
    let n_light = light_w.len() as i32;
    let m_i32 = M as i32;

    // 16 threads par ligne legere -> 16 lignes par bloc de 256 threads
    let cfg_light = LaunchConfig {
        grid_dim: (((light_w.len() as u32) + 15) / 16, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_heavy = LaunchConfig {
        grid_dim: (heavy_w.len() as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_naive = LaunchConfig {
        grid_dim: (((M as u32) + 255) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    stream.memcpy_htod(&row_ptr, &mut d_rp).unwrap();
    stream.memcpy_htod(&col_idx, &mut d_ci).unwrap();
    stream.memcpy_htod(&vals, &mut d_va).unwrap();
    stream.memcpy_htod(&x0, &mut d_x).unwrap();
    stream.memcpy_htod(&b, &mut d_b).unwrap();
    unsafe {
        stream.launch_builder(&f_light).arg(&d_light).arg(&n_light).arg(&d_rp).arg(&d_ci).arg(&d_va).arg(&d_x).arg(&d_b).arg(&mut d_y).launch(cfg_light).unwrap();
        stream.launch_builder(&f_heavy).arg(&d_heavy).arg(&n_heavy).arg(&d_rp).arg(&d_ci).arg(&d_va).arg(&d_x).arg(&d_b).arg(&mut d_y).launch(cfg_heavy).unwrap();
        stream.launch_builder(&f_naive).arg(&m_i32).arg(&d_rp).arg(&d_ci).arg(&d_va).arg(&d_y).arg(&d_b).arg(&mut d_x).launch(cfg_naive).unwrap();
    }
    stream.synchronize().unwrap();

    // Mesure principale : CSR-Adaptatif (partitionnement inclus dans E2E + 20 iters dans Kernel)
    let t_e2e = Instant::now();
    let mut heavy = Vec::with_capacity(2048);
    let mut light = Vec::with_capacity(M);
    for r in 0..M {
        if row_ptr[r + 1] - row_ptr[r] >= 256 {
            heavy.push(r as u32);
        } else {
            light.push(r as u32);
        }
    }
    stream.memcpy_htod(&row_ptr, &mut d_rp).unwrap();
    stream.memcpy_htod(&col_idx, &mut d_ci).unwrap();
    stream.memcpy_htod(&vals, &mut d_va).unwrap();
    stream.memcpy_htod(&x0, &mut d_x).unwrap();
    stream.memcpy_htod(&b, &mut d_b).unwrap();
    stream.memcpy_htod(&heavy, &mut d_heavy).unwrap();
    stream.memcpy_htod(&light, &mut d_light).unwrap();

    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for it in 0..ITERS {
        if it % 2 == 0 {
            unsafe {
                stream.launch_builder(&f_light).arg(&d_light).arg(&n_light).arg(&d_rp).arg(&d_ci).arg(&d_va).arg(&d_x).arg(&d_b).arg(&mut d_y).launch(cfg_light).unwrap();
                stream.launch_builder(&f_heavy).arg(&d_heavy).arg(&n_heavy).arg(&d_rp).arg(&d_ci).arg(&d_va).arg(&d_x).arg(&d_b).arg(&mut d_y).launch(cfg_heavy).unwrap();
            }
        } else {
            unsafe {
                stream.launch_builder(&f_light).arg(&d_light).arg(&n_light).arg(&d_rp).arg(&d_ci).arg(&d_va).arg(&d_y).arg(&d_b).arg(&mut d_x).launch(cfg_light).unwrap();
                stream.launch_builder(&f_heavy).arg(&d_heavy).arg(&n_heavy).arg(&d_rp).arg(&d_ci).arg(&d_va).arg(&d_y).arg(&d_b).arg(&mut d_x).launch(cfg_heavy).unwrap();
            }
        }
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let res = stream.clone_dtoh(&d_x).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    // Sonde EXTRA : SpMV naif 1-thread-par-ligne (20 iters) pour mesurer la catastrophe de load imbalance
    let ev_n0 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for it in 0..ITERS {
        if it % 2 == 0 {
            unsafe {
                stream.launch_builder(&f_naive).arg(&m_i32).arg(&d_rp).arg(&d_ci).arg(&d_va).arg(&d_x).arg(&d_b).arg(&mut d_y).launch(cfg_naive).unwrap();
            }
        } else {
            unsafe {
                stream.launch_builder(&f_naive).arg(&m_i32).arg(&d_rp).arg(&d_ci).arg(&d_va).arg(&d_y).arg(&d_b).arg(&mut d_x).launch(cfg_naive).unwrap();
            }
        }
    }
    let ev_n1 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    ev_n1.synchronize().unwrap();
    let naive_ms = ev_n0.elapsed_ms(&ev_n1).unwrap() as f64;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &res {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (ITERS as f64) * ((nnz as f64) * 8.0 + (M as f64) * 16.0);
    let gbs = bytes / (kernel_ms * 1.0e6);
    let vram_mb = (nnz * 8 + M * 20) as f64 / (1024.0 * 1024.0);

    println!(
        "EXTRA|naive_20_ms={:.3}|adaptive_20_ms={:.3}|speedup_x={:.2}",
        naive_ms,
        kernel_ms,
        naive_ms / kernel_ms
    );
    println!(
        "RESULT|exercise=ex07_spmv_csr_powerlaw|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, gbs, sum, l2, res[0], res[4096], res[12345], res[M - 1]
    );
}
