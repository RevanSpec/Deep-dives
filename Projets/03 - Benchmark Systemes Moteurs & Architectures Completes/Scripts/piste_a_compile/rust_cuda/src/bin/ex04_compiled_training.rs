use cudarc::cublas::{sys as cublas_sys, CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{sys, CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::env;
use std::time::Instant;

const M: usize = 6144;
const D: usize = 1024;
const D_FF: usize = 2048;
const LAYERS: usize = 8;
const STEPS: usize = 50;
const RES_SCALE: f32 = 0.25;

const LR: f32 = 1.0e-3;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1.0e-8;
const WD: f32 = 0.01;

const KERNEL_SRC: &str = r#"
// 1 bloc de 256 threads par ligne (D=1024 -> 4 elements/thread)
extern "C" __global__ void rmsnorm_fwd(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ x_norm,
    float* __restrict__ inv_rms_out
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * 1024;

    float v0 = x[base + tx];
    float v1 = x[base + tx + 256];
    float v2 = x[base + tx + 512];
    float v3 = x[base + tx + 768];
    ssum[tx] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) ssum[tx] += ssum[tx + s];
        __syncthreads();
    }
    float ir = rsqrtf(ssum[0] * (1.0f / 1024.0f) + 1.0e-6f);
    if (tx == 0) inv_rms_out[row] = ir;

    x_norm[base + tx]       = v0 * ir * gamma[tx];
    x_norm[base + tx + 256] = v1 * ir * gamma[tx + 256];
    x_norm[base + tx + 512] = v2 * ir * gamma[tx + 512];
    x_norm[base + tx + 768] = v3 * ir * gamma[tx + 768];
}

extern "C" __global__ void silu_fwd(const float* __restrict__ u, float* __restrict__ a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = u[i];
        a[i] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void residual_add(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] + scale * y[i];
    }
}

extern "C" __global__ void mse_loss_bwd(
    const float* __restrict__ out,
    const float* __restrict__ tgt,
    float* __restrict__ dout,
    float* __restrict__ row_losses,
    int total_elems
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * 1024;
    float inv_n = 1.0f / (float)total_elems;

    float d0 = out[base + tx] - tgt[base + tx];
    float d1 = out[base + tx + 256] - tgt[base + tx + 256];
    float d2 = out[base + tx + 512] - tgt[base + tx + 512];
    float d3 = out[base + tx + 768] - tgt[base + tx + 768];

    dout[base + tx]       = d0 * inv_n;
    dout[base + tx + 256] = d1 * inv_n;
    dout[base + tx + 512] = d2 * inv_n;
    dout[base + tx + 768] = d3 * inv_n;

    ssum[tx] = 0.5f * (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) ssum[tx] += ssum[tx + s];
        __syncthreads();
    }
    if (tx == 0) row_losses[row] = ssum[0] * inv_n;
}

extern "C" __global__ void scale_vec(const float* __restrict__ src, float* __restrict__ dst, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * s;
}

extern "C" __global__ void silu_bwd(const float* __restrict__ u, const float* __restrict__ ga, float* __restrict__ gu, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = u[i];
        float sig = 1.0f / (1.0f + expf(-v));
        float dsilu = sig * (1.0f + v * (1.0f - sig));
        gu[i] = ga[i] * dsilu;
    }
}

// RMSNorm backward dx + skip connection addition (dx_in = gout + dx_rms)
extern "C" __global__ void rmsnorm_bwd_dx(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ inv_rms,
    const float* __restrict__ gnorm,
    const float* __restrict__ gout,
    float* __restrict__ dx_in
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * 1024;
    float ir = inv_rms[row];

    float x0 = x[base + tx],       w0 = gnorm[base + tx]       * gamma[tx];
    float x1 = x[base + tx + 256], w1 = gnorm[base + tx + 256] * gamma[tx + 256];
    float x2 = x[base + tx + 512], w2 = gnorm[base + tx + 512] * gamma[tx + 512];
    float x3 = x[base + tx + 768], w3 = gnorm[base + tx + 768] * gamma[tx + 768];

    ssum[tx] = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) ssum[tx] += ssum[tx + s];
        __syncthreads();
    }
    float coeff = (ssum[0] * (1.0f / 1024.0f)) * ir * ir * ir;

    dx_in[base + tx]       = gout[base + tx]       + ir * w0 - coeff * x0;
    dx_in[base + tx + 256] = gout[base + tx + 256] + ir * w1 - coeff * x1;
    dx_in[base + tx + 512] = gout[base + tx + 512] + ir * w2 - coeff * x2;
    dx_in[base + tx + 768] = gout[base + tx + 768] + ir * w3 - coeff * x3;
}

// dgamma[d] = sum_r gnorm[r, d] * x[r, d] * inv_rms[r] (1 bloc par colonne ou 1 thread par colonne)
extern "C" __global__ void rmsnorm_bwd_dgamma(
    const float* __restrict__ x,
    const float* __restrict__ inv_rms,
    const float* __restrict__ gnorm,
    float* __restrict__ dgamma,
    int m_rows
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= 1024) return;
    float acc = 0.0f;
    for (int r = 0; r < m_rows; ++r) {
        size_t idx = (size_t)r * 1024 + (size_t)col;
        acc += gnorm[idx] * x[idx] * inv_rms[r];
    }
    dgamma[col] = acc;
}

extern "C" __global__ void adamw_step_buf(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ bc_buf,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float decay
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_bc1 = bc_buf[0];
    float inv_bc2 = bc_buf[1];
    float gi = g[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    p[i] = p[i] * decay - lr * m_hat / (sqrtf(v_hat) + eps);
}
"#;

fn gen_vec(n: usize, mul: u32, seed_off: u32, scale: f32) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    for i in 0..n {
        let idx = (i as u32).wrapping_add(seed_off);
        v[i] = (((idx.wrapping_mul(mul) >> 24) as i32 - 128) as f32) * scale;
    }
    v
}

fn gemm_cfg(
    ta: cublas_sys::cublasOperation_t,
    tb: cublas_sys::cublasOperation_t,
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    ldc: usize,
) -> GemmConfig<f32> {
    GemmConfig {
        transa: ta,
        transb: tb,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        alpha: 1.0f32,
        lda: lda as i32,
        ldb: ldb as i32,
        beta: 0.0f32,
        ldc: ldc as i32,
    }
}

struct LayerParams {
    gamma: CudaSlice<f32>,
    w_up: CudaSlice<f32>,
    w_down: CudaSlice<f32>,
    m_g: CudaSlice<f32>,
    v_g: CudaSlice<f32>,
    m_up: CudaSlice<f32>,
    v_up: CudaSlice<f32>,
    m_dn: CudaSlice<f32>,
    v_dn: CudaSlice<f32>,
}

struct LayerActs {
    inv_rms: CudaSlice<f32>,
    x_norm: CudaSlice<f32>,
    u_pre: CudaSlice<f32>,
    u_act: CudaSlice<f32>,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = "standard".to_string(); // standard | checkpointed | standard_cugraph | checkpointed_cugraph
    let mut steps = STEPS;
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--mode" if idx + 1 < args.len() => {
                mode = args[idx + 1].clone();
                idx += 2;
            }
            "--steps" if idx + 1 < args.len() => {
                steps = args[idx + 1].parse().unwrap_or(STEPS);
                idx += 2;
            }
            _ => idx += 1,
        }
    }

    let use_ckpt = mode.starts_with("checkpointed");
    let use_graph = mode.ends_with("_cugraph");

    let t_ttfs = Instant::now();
    let ctx = CudaContext::new(0).expect("CUDA init");
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream().expect("new stream");
    let blas = CudaBlas::new(stream.clone()).expect("cuBLAS init");

    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let f_rms_fwd = module.load_function("rmsnorm_fwd").unwrap();
    let f_silu_fwd = module.load_function("silu_fwd").unwrap();
    let f_res_add = module.load_function("residual_add").unwrap();
    let f_mse_bwd = module.load_function("mse_loss_bwd").unwrap();
    let f_scale = module.load_function("scale_vec").unwrap();
    let f_silu_bwd = module.load_function("silu_bwd").unwrap();
    let f_rms_dx = module.load_function("rmsnorm_bwd_dx").unwrap();
    let f_rms_dg = module.load_function("rmsnorm_bwd_dgamma").unwrap();
    let f_adamw = module.load_function("adamw_step_buf").unwrap();

    let d_x0 = stream.clone_htod(&gen_vec(M * D, 2654435761, 3, 0.01)).unwrap();
    let d_tgt = stream.clone_htod(&gen_vec(M * D, 668265263, 7, 0.01)).unwrap();

    let mut layers: Vec<LayerParams> = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let g_h = vec![1.0f32; D];
        let wup_h = gen_vec(D * D_FF, 2246822519, (l * 4099 + 11) as u32, 0.0004);
        let wdn_h = gen_vec(D_FF * D, 3266489917, (l * 4099 + 29) as u32, 0.0004);
        layers.push(LayerParams {
            gamma: stream.clone_htod(&g_h).unwrap(),
            w_up: stream.clone_htod(&wup_h).unwrap(),
            w_down: stream.clone_htod(&wdn_h).unwrap(),
            m_g: stream.alloc_zeros::<f32>(D).unwrap(),
            v_g: stream.alloc_zeros::<f32>(D).unwrap(),
            m_up: stream.alloc_zeros::<f32>(D * D_FF).unwrap(),
            v_up: stream.alloc_zeros::<f32>(D * D_FF).unwrap(),
            m_dn: stream.alloc_zeros::<f32>(D_FF * D).unwrap(),
            v_dn: stream.alloc_zeros::<f32>(D_FF * D).unwrap(),
        });
    }

    // x_states[0..=LAYERS] : entree de chaque couche + sortie finale (toujours garde pour skip / checkpoint)
    let mut x_states: Vec<CudaSlice<f32>> = Vec::with_capacity(LAYERS + 1);
    x_states.push(d_x0);
    for _ in 0..LAYERS {
        x_states.push(stream.alloc_zeros::<f32>(M * D).unwrap());
    }

    // Standard: 8 slots d'activations; Checkpointed: 1 seul slot reutilise!
    let act_slots = if use_ckpt { 1 } else { LAYERS };
    let mut acts: Vec<LayerActs> = Vec::with_capacity(act_slots);
    for _ in 0..act_slots {
        acts.push(LayerActs {
            inv_rms: stream.alloc_zeros::<f32>(M).unwrap(),
            x_norm: stream.alloc_zeros::<f32>(M * D).unwrap(),
            u_pre: stream.alloc_zeros::<f32>(M * D_FF).unwrap(),
            u_act: stream.alloc_zeros::<f32>(M * D_FF).unwrap(),
        });
    }

    // Scratch backward & gradients (1 jeu reutilise couche par couche -> empreinte minimale!)
    let mut d_y_tmp = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_gout_a = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_gout_b = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_gy = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_ga = stream.alloc_zeros::<f32>(M * D_FF).unwrap();
    let mut d_gu = stream.alloc_zeros::<f32>(M * D_FF).unwrap();
    let mut d_gnorm = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_dg = stream.alloc_zeros::<f32>(D).unwrap();
    let mut d_dw_up = stream.alloc_zeros::<f32>(D * D_FF).unwrap();
    let mut d_dw_dn = stream.alloc_zeros::<f32>(D_FF * D).unwrap();
    let mut d_row_losses = stream.alloc_zeros::<f32>(M).unwrap();
    let mut d_bc = stream.clone_htod(&[1.0f32, 1.0f32]).unwrap();

    let op_n = cublas_sys::cublasOperation_t::CUBLAS_OP_N;
    let op_t = cublas_sys::cublasOperation_t::CUBLAS_OP_T;
    // Row-major -> Col-major cuBLAS:
    let cfg_up = gemm_cfg(op_n, op_n, D_FF, M, D, D_FF, D, D_FF);       // u = x_norm @ W_up
    let cfg_dn = gemm_cfg(op_n, op_n, D, M, D_FF, D, D_FF, D);          // y = u_act @ W_down
    let cfg_dw_dn = gemm_cfg(op_n, op_t, D, D_FF, M, D, D_FF, D);       // dW_dn = u_act^T @ gy
    let cfg_ga = gemm_cfg(op_t, op_n, D_FF, M, D, D, D, D_FF);          // ga = gy @ W_dn^T
    let cfg_dw_up = gemm_cfg(op_n, op_t, D_FF, D, M, D_FF, D, D_FF);    // dW_up = x_norm^T @ gu
    let cfg_gnorm = gemm_cfg(op_t, op_n, D, M, D_FF, D_FF, D_FF, D);    // gnorm = gu @ W_up^T

    let cfg_rows = LaunchConfig { grid_dim: (M as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_md = LaunchConfig { grid_dim: ((M * D) as u32 / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_mff = LaunchConfig { grid_dim: ((M * D_FF) as u32 / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_d = LaunchConfig { grid_dim: (D as u32 / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_w = LaunchConfig { grid_dim: ((D * D_FF) as u32 / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    let md_i32 = (M * D) as i32;
    let mff_i32 = (M * D_FF) as i32;
    let m_i32 = M as i32;
    let d_i32 = D as i32;
    let w_i32 = (D * D_FF) as i32;
    let res_scale = RES_SCALE;
    let lr = LR;
    let b1 = BETA1;
    let b2 = BETA2;
    let aeps = ADAM_EPS;
    let decay = 1.0f32 - LR * WD;

    let enqueue_step = |layers: &mut [LayerParams],
                        x_states: &mut [CudaSlice<f32>],
                        acts: &mut [LayerActs],
                        d_y_tmp: &mut CudaSlice<f32>,
                        d_gout_a: &mut CudaSlice<f32>,
                        d_gout_b: &mut CudaSlice<f32>,
                        d_gy: &mut CudaSlice<f32>,
                        d_ga: &mut CudaSlice<f32>,
                        d_gu: &mut CudaSlice<f32>,
                        d_gnorm: &mut CudaSlice<f32>,
                        d_dg: &mut CudaSlice<f32>,
                        d_dw_up: &mut CudaSlice<f32>,
                        d_dw_dn: &mut CudaSlice<f32>,
                        d_row_losses: &mut CudaSlice<f32>,
                        d_bc: &CudaSlice<f32>| {
        // Forward
        for l in 0..LAYERS {
            let slot = if use_ckpt { 0 } else { l };
            let (left, right) = x_states.split_at_mut(l + 1);
            let x_in = &left[l];
            let x_out = &mut right[0];
            let act = &mut acts[slot];
            let lp = &layers[l];
            unsafe {
                stream.launch_builder(&f_rms_fwd).arg(x_in).arg(&lp.gamma).arg(&mut act.x_norm).arg(&mut act.inv_rms).launch(cfg_rows).unwrap();
                blas.gemm(cfg_up, &lp.w_up, &act.x_norm, &mut act.u_pre).unwrap();
                stream.launch_builder(&f_silu_fwd).arg(&act.u_pre).arg(&mut act.u_act).arg(&mff_i32).launch(cfg_mff).unwrap();
                blas.gemm(cfg_dn, &lp.w_down, &act.u_act, d_y_tmp).unwrap();
                stream.launch_builder(&f_res_add).arg(x_in).arg(&*d_y_tmp).arg(x_out).arg(&res_scale).arg(&md_i32).launch(cfg_md).unwrap();
            }
        }

        // Loss & dL/dx_L -> d_gout_a
        unsafe {
            stream.launch_builder(&f_mse_bwd).arg(&x_states[LAYERS]).arg(&d_tgt).arg(&mut *d_gout_a).arg(&mut *d_row_losses).arg(&md_i32).launch(cfg_rows).unwrap();
        }

        // Backward + AdamW immediat couche par couche
        for rev in 0..LAYERS {
            let l = LAYERS - 1 - rev;
            let slot = if use_ckpt { 0 } else { l };
            let x_in = &x_states[l];
            let act = &mut acts[slot];
            let lp = &mut layers[l];

            // Si checkpointing : recalcule les activations locales de la couche l
            if use_ckpt {
                unsafe {
                    stream.launch_builder(&f_rms_fwd).arg(x_in).arg(&lp.gamma).arg(&mut act.x_norm).arg(&mut act.inv_rms).launch(cfg_rows).unwrap();
                    blas.gemm(cfg_up, &lp.w_up, &act.x_norm, &mut act.u_pre).unwrap();
                    stream.launch_builder(&f_silu_fwd).arg(&act.u_pre).arg(&mut act.u_act).arg(&mff_i32).launch(cfg_mff).unwrap();
                }
            }

            let (g_in, g_prev) = if (rev & 1) == 0 { (&*d_gout_a, &mut *d_gout_b) } else { (&*d_gout_b, &mut *d_gout_a) };
            unsafe {
                stream.launch_builder(&f_scale).arg(g_in).arg(&mut *d_gy).arg(&res_scale).arg(&md_i32).launch(cfg_md).unwrap();
                blas.gemm(cfg_dw_dn, &*d_gy, &act.u_act, &mut *d_dw_dn).unwrap();
                blas.gemm(cfg_ga, &lp.w_down, &*d_gy, &mut *d_ga).unwrap();
                stream.launch_builder(&f_silu_bwd).arg(&act.u_pre).arg(&*d_ga).arg(&mut *d_gu).arg(&mff_i32).launch(cfg_mff).unwrap();
                blas.gemm(cfg_dw_up, &*d_gu, &act.x_norm, &mut *d_dw_up).unwrap();
                blas.gemm(cfg_gnorm, &lp.w_up, &*d_gu, &mut *d_gnorm).unwrap();
                stream.launch_builder(&f_rms_dg).arg(x_in).arg(&act.inv_rms).arg(&*d_gnorm).arg(&mut *d_dg).arg(&m_i32).launch(cfg_d).unwrap();
                stream.launch_builder(&f_rms_dx).arg(x_in).arg(&lp.gamma).arg(&act.inv_rms).arg(&*d_gnorm).arg(g_in).arg(g_prev).launch(cfg_rows).unwrap();

                // AdamW update sur la couche l (les gradients sont consommes -> 0 stockage multi-couches!)
                stream.launch_builder(&f_adamw).arg(&mut lp.gamma).arg(&*d_dg).arg(&mut lp.m_g).arg(&mut lp.v_g).arg(d_bc).arg(&d_i32).arg(&lr).arg(&b1).arg(&b2).arg(&aeps).arg(&decay).launch(cfg_d).unwrap();
                stream.launch_builder(&f_adamw).arg(&mut lp.w_up).arg(&*d_dw_up).arg(&mut lp.m_up).arg(&mut lp.v_up).arg(d_bc).arg(&w_i32).arg(&lr).arg(&b1).arg(&b2).arg(&aeps).arg(&decay).launch(cfg_w).unwrap();
                stream.launch_builder(&f_adamw).arg(&mut lp.w_down).arg(&*d_dw_dn).arg(&mut lp.m_dn).arg(&mut lp.v_dn).arg(d_bc).arg(&w_i32).arg(&lr).arg(&b1).arg(&b2).arg(&aeps).arg(&decay).launch(cfg_w).unwrap();
            }
        }
    };

    let loss_1: f64;
    let mut loss_mid = 0.0f64;
    let mut loss_end = 0.0f64;
    let ttfs_s: f64;
    let warm_total_ms: f64;

    if use_graph {
        // Step 1 direct (chauffe cuBLAS workspace) puis capture CUDA Graph pour steps 2..STEPS
        let bc1 = 1.0f32 / (1.0f32 - BETA1);
        let bc2 = 1.0f32 / (1.0f32 - BETA2);
        stream.memcpy_htod(&[bc1, bc2], &mut d_bc).unwrap();
        enqueue_step(
            &mut layers, &mut x_states, &mut acts, &mut d_y_tmp, &mut d_gout_a, &mut d_gout_b,
            &mut d_gy, &mut d_ga, &mut d_gu, &mut d_gnorm, &mut d_dg, &mut d_dw_up, &mut d_dw_dn, &mut d_row_losses, &d_bc,
        );
        stream.synchronize().unwrap();
        let rl = stream.clone_dtoh(&d_row_losses).unwrap();
        loss_1 = rl.iter().map(|&v| v as f64).sum();

        // Capture du graphe pour 1 pas d'entrainement complet
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        enqueue_step(
            &mut layers, &mut x_states, &mut acts, &mut d_y_tmp, &mut d_gout_a, &mut d_gout_b,
            &mut d_gy, &mut d_ga, &mut d_gu, &mut d_gnorm, &mut d_dg, &mut d_dw_up, &mut d_dw_dn, &mut d_row_losses, &d_bc,
        );
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().expect("empty graph");
        graph.upload().unwrap();
        stream.synchronize().unwrap();
        ttfs_s = t_ttfs.elapsed().as_secs_f64();

        let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        for s in 2..=steps {
            let ib1 = 1.0f32 / (1.0f32 - BETA1.powi(s as i32));
            let ib2 = 1.0f32 / (1.0f32 - BETA2.powi(s as i32));
            stream.memcpy_htod(&[ib1, ib2], &mut d_bc).unwrap();
            graph.launch().unwrap();
            if s == steps / 2 {
                let rlm = stream.clone_dtoh(&d_row_losses).unwrap();
                loss_mid = rlm.iter().map(|&v| v as f64).sum();
            }
            if s == steps {
                let rle = stream.clone_dtoh(&d_row_losses).unwrap();
                loss_end = rle.iter().map(|&v| v as f64).sum();
            }
        }
        let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        ev_e.synchronize().unwrap();
        warm_total_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;
    } else {
        // Step 1 (TTFS)
        let bc1 = 1.0f32 / (1.0f32 - BETA1);
        let bc2 = 1.0f32 / (1.0f32 - BETA2);
        stream.memcpy_htod(&[bc1, bc2], &mut d_bc).unwrap();
        enqueue_step(
            &mut layers, &mut x_states, &mut acts, &mut d_y_tmp, &mut d_gout_a, &mut d_gout_b,
            &mut d_gy, &mut d_ga, &mut d_gu, &mut d_gnorm, &mut d_dg, &mut d_dw_up, &mut d_dw_dn, &mut d_row_losses, &d_bc,
        );
        stream.synchronize().unwrap();
        ttfs_s = t_ttfs.elapsed().as_secs_f64();
        let rl = stream.clone_dtoh(&d_row_losses).unwrap();
        loss_1 = rl.iter().map(|&v| v as f64).sum();

        let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        for s in 2..=steps {
            let ib1 = 1.0f32 / (1.0f32 - BETA1.powi(s as i32));
            let ib2 = 1.0f32 / (1.0f32 - BETA2.powi(s as i32));
            stream.memcpy_htod(&[ib1, ib2], &mut d_bc).unwrap();
            enqueue_step(
                &mut layers, &mut x_states, &mut acts, &mut d_y_tmp, &mut d_gout_a, &mut d_gout_b,
                &mut d_gy, &mut d_ga, &mut d_gu, &mut d_gnorm, &mut d_dg, &mut d_dw_up, &mut d_dw_dn, &mut d_row_losses, &d_bc,
            );
            if s == steps / 2 {
                let rlm = stream.clone_dtoh(&d_row_losses).unwrap();
                loss_mid = rlm.iter().map(|&v| v as f64).sum();
            }
            if s == steps {
                let rle = stream.clone_dtoh(&d_row_losses).unwrap();
                loss_end = rle.iter().map(|&v| v as f64).sum();
            }
        }
        let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        ev_e.synchronize().unwrap();
        warm_total_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;
    }

    // Norme L2 des poids finaux
    let mut w_sq = 0.0f64;
    for lp in &layers {
        for &v in &stream.clone_dtoh(&lp.gamma).unwrap() { w_sq += (v as f64).powi(2); }
        for &v in &stream.clone_dtoh(&lp.w_up).unwrap() { w_sq += (v as f64).powi(2); }
        for &v in &stream.clone_dtoh(&lp.w_down).unwrap() { w_sq += (v as f64).powi(2); }
    }
    let w_l2 = w_sq.sqrt();

    let warm_steps = (steps - 1).max(1) as f64;
    let step_ms = warm_total_ms / warm_steps;
    let flops_per_step = 6.0 * (LAYERS as f64) * 2.0 * (M as f64) * (D as f64) * (D_FF as f64);
    let tflops = flops_per_step / (step_ms * 1.0e9);

    // Empreinte VRAM exacte allouee (tenseurs modele + AdamW + activations + scratch)
    let params_elems = LAYERS * 3 * (D + 2 * D * D_FF); // p, m, v
    let states_elems = (LAYERS + 2) * M * D; // x_states + d_tgt
    let acts_elems = act_slots * (M + M * D + 2 * M * D_FF);
    let scratch_elems = 5 * M * D + 2 * M * D_FF + D + 2 * D * D_FF + M + 2;
    let vram_mb = ((params_elems + states_elems + acts_elems + scratch_elems) * 4) as f64 / (1024.0 * 1024.0);

    let lang = format!("rust_cuda_{}", mode);
    println!(
        "EXTRA|ttfs_s={:.4}|step_ms={:.4}|loss_1={:.6}|loss_mid={:.6}|loss_end={:.6}|w_l2={:.4}",
        ttfs_s, step_ms, loss_1, loss_mid, loss_end, w_l2
    );
    println!(
        "RESULT|exercise=ex04_compiled_training|lang={}|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=TFLOP/s|metric_val={:.3}|checksum=fp:{:.6}:{:.6}:{:.6}:{:.4}",
        lang, step_ms, ttfs_s * 1000.0 + warm_total_ms, vram_mb, tflops, loss_1, loss_mid, loss_end, w_l2
    );
}
