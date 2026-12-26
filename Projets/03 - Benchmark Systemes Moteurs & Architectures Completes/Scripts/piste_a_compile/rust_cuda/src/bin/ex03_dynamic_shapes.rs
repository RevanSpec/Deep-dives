use cudarc::cublas::{sys as cublas_sys, CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const NUM_REQS: usize = 64;
const D: usize = 512;
const D_FF: usize = 1024;
const BATCHES: [usize; 6] = [1, 2, 3, 4, 6, 8];
const FIXED_L: [usize; 12] = [17, 63, 127, 257, 509, 1021, 1531, 2048, 37, 193, 769, 1409];

const KERNEL_SRC: &str = r#"
extern "C" __global__ void layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ h,
    float* __restrict__ h_col0,
    unsigned char* __restrict__ active_mask,
    int d_val
) {
    __shared__ float sbuf[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * (size_t)d_val;

    float v0 = x[base + tx];
    float v1 = x[base + tx + 256];
    sbuf[tx] = v0 + v1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) sbuf[tx] += sbuf[tx + s];
        __syncthreads();
    }
    float mean = sbuf[0] / (float)d_val;
    __syncthreads();

    float d0 = v0 - mean;
    float d1 = v1 - mean;
    sbuf[tx] = d0 * d0 + d1 * d1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) sbuf[tx] += sbuf[tx + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(sbuf[0] / (float)d_val + 1.0e-5f);

    float o0 = d0 * inv_std * gamma[tx] + beta[tx];
    float o1 = d1 * inv_std * gamma[tx + 256] + beta[tx + 256];
    h[base + tx] = o0;
    h[base + tx + 256] = o1;
    __syncthreads();
    if (tx == 0) {
        float c0 = h[base];
        float c1 = h[base + 1];
        h_col0[row] = c0;
        active_mask[row] = (c0 + c1 > 0.0f) ? 1 : 0;
    }
}

extern "C" __global__ void gather_rows_f32(
    const float* __restrict__ h,
    const int* __restrict__ idx,
    float* __restrict__ h_act,
    int d_val
) {
    int k = blockIdx.x;
    int tx = threadIdx.x;
    int src_row = idx[k];
    size_t sbase = (size_t)src_row * (size_t)d_val;
    size_t dbase = (size_t)k * (size_t)d_val;
    h_act[dbase + tx] = h[sbase + tx];
    h_act[dbase + tx + 256] = h[sbase + tx + 256];
}

extern "C" __global__ void swiglu_elem_f32(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ out,
    int n_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        float gv = g[i];
        out[i] = (gv / (1.0f + expf(-gv))) * u[i];
    }
}

extern "C" __global__ void scatter_add_rows_f32(
    float* __restrict__ out,
    const int* __restrict__ idx,
    const float* __restrict__ ff,
    int d_val
) {
    int k = blockIdx.x;
    int tx = threadIdx.x;
    int dst_row = idx[k];
    size_t dbase = (size_t)dst_row * (size_t)d_val;
    size_t sbase = (size_t)k * (size_t)d_val;
    out[dbase + tx] += ff[sbase + tx];
    out[dbase + tx + 256] += ff[sbase + tx + 256];
}
"#;

fn make_schedule() -> Vec<(usize, usize)> {
    let mut sched = Vec::with_capacity(NUM_REQS);
    let mut state: u32 = 0x9E3779B9;
    for r in 0..NUM_REQS {
        let b = BATCHES[r % BATCHES.len()];
        let l_val = if r < FIXED_L.len() {
            FIXED_L[r]
        } else {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            17 + ((state as usize) % (2048 - 17 + 1))
        };
        sched.push((b, l_val));
    }
    sched
}

fn gen_matrix(rows: usize, cols: usize, mul: u32, scale: f32) -> Vec<f32> {
    let total = rows * cols;
    let mut v = vec![0.0f32; total];
    for i in 0..total {
        v[i] = ((((i as u32).wrapping_mul(mul) >> 24) as i32 - 128) as f32) * scale;
    }
    v
}

fn gen_request(req_idx: usize, t_len: usize) -> Vec<f32> {
    let total = t_len * D;
    let mut x = vec![0.0f32; total];
    let seed_off = (req_idx * 1009 + 17) as u32;
    for i in 0..total {
        let idx = (i as u32).wrapping_add(seed_off);
        x[i] = (((idx.wrapping_mul(2654435761) >> 24) as i32 - 128) as f32) * 0.02;
    }
    let sign_req: f32 = if (req_idx & 1) == 0 { 0.20 } else { -0.20 };
    for row in 0..t_len {
        let sign_row: f32 = if ((row + req_idx) & 1) == 0 { 0.35 } else { -0.35 };
        x[row * D] += sign_row + sign_req;
        x[row * D + 1] += sign_row * 0.5;
    }
    x
}

fn gemm_nn(m: usize, n: usize, k: usize) -> GemmConfig<f32> {
    // Row-major C[m, n] = A[m, k] @ B[k, n] -> Col-major C^T[n, m] = B^T[n, k] @ A^T[k, m]
    GemmConfig {
        transa: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
        transb: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
        m: n as i32,
        n: m as i32,
        k: k as i32,
        alpha: 1.0f32,
        lda: n as i32,
        ldb: k as i32,
        beta: 0.0f32,
        ldc: n as i32,
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    let idx = (p / 100.0) * ((n - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let blas = CudaBlas::new(stream.clone()).expect("cuBLAS init");

    let t_cold = Instant::now();
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let f_ln = module.load_function("layernorm_f32").unwrap();
    let f_gather = module.load_function("gather_rows_f32").unwrap();
    let f_swiglu = module.load_function("swiglu_elem_f32").unwrap();
    let f_scatter = module.load_function("scatter_add_rows_f32").unwrap();
    let cold_compile_s = t_cold.elapsed().as_secs_f64();

    let sched = make_schedule();
    let max_t = sched.iter().map(|&(b, l)| b * l).max().unwrap();

    let gamma_h: Vec<f32> = (0..D).map(|d| 0.8 + (((d as u32).wrapping_mul(13) & 31) as f32) * 0.01).collect();
    let beta_h: Vec<f32> = (0..D).map(|d| ((((d as u32).wrapping_mul(7) & 31) as i32 - 16) as f32) * 0.005).collect();

    let d_gamma = stream.clone_htod(&gamma_h).unwrap();
    let d_beta = stream.clone_htod(&beta_h).unwrap();
    let d_wga = stream.clone_htod(&gen_matrix(D, D_FF, 2246822519, 0.0008)).unwrap();
    let d_wua = stream.clone_htod(&gen_matrix(D, D_FF, 3266489917, 0.0008)).unwrap();
    let d_wda = stream.clone_htod(&gen_matrix(D_FF, D, 668265263, 0.0008)).unwrap();
    let d_wgb = stream.clone_htod(&gen_matrix(D, D_FF, 374761393, 0.0008)).unwrap();
    let d_wub = stream.clone_htod(&gen_matrix(D, D_FF, 1597334677, 0.0008)).unwrap();
    let d_wdb = stream.clone_htod(&gen_matrix(D_FF, D, 2869860233, 0.0008)).unwrap();

    // Pre-charge les 64 requetes en VRAM (identique a Python)
    let mut d_reqs = Vec::with_capacity(NUM_REQS);
    let mut req_lens = Vec::with_capacity(NUM_REQS);
    for (r, &(b, l_val)) in sched.iter().enumerate() {
        let t_len = b * l_val;
        req_lens.push(t_len);
        d_reqs.push(stream.clone_htod(&gen_request(r, t_len)).unwrap());
    }

    // Tampons reutilisables dimensionnes au max_t (zero reallocation, zero recompilation!)
    let mut d_h = stream.alloc_zeros::<f32>(max_t * D).unwrap();
    let mut d_out = stream.alloc_zeros::<f32>(max_t * D).unwrap();
    let mut d_h_col0 = stream.alloc_zeros::<f32>(max_t).unwrap();
    let mut d_mask = stream.alloc_zeros::<u8>(max_t).unwrap();
    let mut d_idx = stream.alloc_zeros::<i32>(max_t).unwrap();
    let mut d_h_act = stream.alloc_zeros::<f32>(max_t * D).unwrap();
    let mut d_g_mat = stream.alloc_zeros::<f32>(max_t * D_FF).unwrap();
    let mut d_u_mat = stream.alloc_zeros::<f32>(max_t * D_FF).unwrap();
    let mut d_mid = stream.alloc_zeros::<f32>(max_t * D_FF).unwrap();
    let mut d_ff = stream.alloc_zeros::<f32>(max_t * D).unwrap();

    let d_i32 = D as i32;

    // Warmup rapide sur les 2 tailles GEMM (init contexte cuBLAS sans biais de premiere requete)
    {
        let t_len = req_lens[7]; // grande requete (B=2, L=2048)
        let cfg_ln = LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            stream.launch_builder(&f_ln).arg(&d_reqs[7]).arg(&d_gamma).arg(&d_beta).arg(&mut d_h).arg(&mut d_h_col0).arg(&mut d_mask).arg(&d_i32).launch(cfg_ln).unwrap();
            blas.gemm(gemm_nn(t_len, D_FF, D), &d_wga, &d_h, &mut d_g_mat).unwrap();
            blas.gemm(gemm_nn(t_len, D, D_FF), &d_wda, &d_g_mat, &mut d_ff).unwrap();
        }
        stream.synchronize().unwrap();
    }

    let mut latencies_ms = Vec::with_capacity(NUM_REQS);
    let mut sum_l2 = 0.0f64;
    let mut sum_tot = 0.0f64;
    let mut first_val = 0.0f64;
    let mut last_val = 0.0f64;

    let mut h_col0_host = vec![0.0f32; max_t];
    let mut mask_host = vec![0u8; max_t];
    let mut active_indices = Vec::with_capacity(max_t);
    let mut y_host = vec![0.0f32; max_t * D];

    let t_total_start = Instant::now();
    for r in 0..NUM_REQS {
        let t_len = req_lens[r];
        let elems = t_len * D;
        stream.synchronize().unwrap();
        let t0 = Instant::now();

        let cfg_ln = LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            stream
                .launch_builder(&f_ln)
                .arg(&d_reqs[r])
                .arg(&d_gamma)
                .arg(&d_beta)
                .arg(&mut d_h)
                .arg(&mut d_h_col0)
                .arg(&mut d_mask)
                .arg(&d_i32)
                .launch(cfg_ln)
                .unwrap();
        }
        stream.memcpy_dtoh(&d_h_col0.slice(0..t_len), &mut h_col0_host[0..t_len]).unwrap();
        stream.memcpy_dtoh(&d_mask.slice(0..t_len), &mut mask_host[0..t_len]).unwrap();

        let route_score: f64 = h_col0_host[0..t_len].iter().map(|&v| v as f64).sum::<f64>() / (t_len as f64);
        active_indices.clear();
        for i in 0..t_len {
            if mask_host[i] != 0 {
                active_indices.push(i as i32);
            }
        }
        let k_cnt = active_indices.len();

        stream.memcpy_dtod(&d_reqs[r], &mut d_out.slice_mut(0..elems)).unwrap();
        if k_cnt > 0 {
            stream.memcpy_htod(&active_indices, &mut d_idx.slice_mut(0..k_cnt)).unwrap();
            let cfg_k = LaunchConfig { grid_dim: (k_cnt as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let n_swi = (k_cnt * D_FF) as i32;
            let cfg_swi = LaunchConfig {
                grid_dim: (((k_cnt * D_FF) as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (wg, wu, wd) = if route_score > 0.0 { (&d_wga, &d_wua, &d_wda) } else { (&d_wgb, &d_wub, &d_wdb) };
            unsafe {
                stream.launch_builder(&f_gather).arg(&d_h).arg(&d_idx).arg(&mut d_h_act).arg(&d_i32).launch(cfg_k).unwrap();
                blas.gemm(gemm_nn(k_cnt, D_FF, D), wg, &d_h_act, &mut d_g_mat).unwrap();
                blas.gemm(gemm_nn(k_cnt, D_FF, D), wu, &d_h_act, &mut d_u_mat).unwrap();
                stream.launch_builder(&f_swiglu).arg(&d_g_mat).arg(&d_u_mat).arg(&mut d_mid).arg(&n_swi).launch(cfg_swi).unwrap();
                blas.gemm(gemm_nn(k_cnt, D, D_FF), wd, &d_mid, &mut d_ff).unwrap();
                stream.launch_builder(&f_scatter).arg(&mut d_out).arg(&d_idx).arg(&d_ff).arg(&d_i32).launch(cfg_k).unwrap();
            }
        }
        stream.synchronize().unwrap();
        latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        stream.memcpy_dtoh(&d_out.slice(0..elems), &mut y_host[0..elems]).unwrap();
        let mut r_sq = 0.0f64;
        let mut r_sum = 0.0f64;
        for &v in &y_host[0..elems] {
            let vf = v as f64;
            r_sq += vf * vf;
            r_sum += vf;
        }
        sum_l2 += r_sq.sqrt();
        sum_tot += r_sum;
        if r == 0 {
            first_val = y_host[0] as f64;
        }
        if r == NUM_REQS - 1 {
            last_val = y_host[elems - 1] as f64;
        }
    }
    let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;

    let sum_req_ms: f64 = latencies_ms.iter().sum();
    let mut sorted = latencies_ms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = percentile(&sorted, 50.0);
    let p95 = percentile(&sorted, 95.0);
    let p99 = percentile(&sorted, 99.0);
    let max_lat = *sorted.last().unwrap();

    let reqs_bytes: usize = req_lens.iter().map(|&t| t * D * 4).sum();
    let weights_bytes = (6 * D * D_FF + 2 * D) * 4;
    let scratch_bytes = (4 * max_t * D + 3 * max_t * D_FF + 2 * max_t) * 4 + max_t;
    let vram_mb = (reqs_bytes + weights_bytes + scratch_bytes) as f64 / (1024.0 * 1024.0);

    println!(
        "EXTRA|p50_ms={:.3}|p95_ms={:.3}|p99_ms={:.3}|max_ms={:.3}|recompiles=0|graph_breaks=0|cold_compile_s={:.4}",
        p50, p95, p99, max_lat, cold_compile_s
    );
    println!(
        "RESULT|exercise=ex03_dynamic_shapes|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=P99(ms)|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}",
        sum_req_ms, total_ms, vram_mb, p99, sum_l2, sum_tot, first_val, last_val
    );
}
