use cudarc::cublas::{sys as cublas_sys, CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const BATCH: usize = 512;
const IN: usize = 1024;
const HID: usize = 2048;
const OUT: usize = 512;
const STEPS: usize = 8;

const LR: f32 = 1.0e-3;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1.0e-8;
const WD: f32 = 0.01;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void bias_relu_fwd(float* __restrict__ h, const float* __restrict__ b, int batch, int hid) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hid;
    if (idx >= total) return;
    int col = idx % hid;
    float v = h[idx] + b[col];
    h[idx] = (v > 0.0f) ? v : 0.0f;
}

// 1 bloc de 256 threads par sample (OUT = 512 -> 2 elements/thread)
extern "C" __global__ void bias_softmax_ce_bwd(
    const float* __restrict__ logits,
    const float* __restrict__ b2,
    const unsigned int* __restrict__ targets,
    float* __restrict__ dlogits,
    float* __restrict__ losses,
    int batch
) {
    __shared__ float sbuf[256];
    int r = blockIdx.x;
    if (r >= batch) return;
    int tx = threadIdx.x;
    int base = r * 512;

    float v0 = logits[base + tx] + b2[tx];
    float v1 = logits[base + tx + 256] + b2[tx + 256];
    sbuf[tx] = fmaxf(v0, v1);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) sbuf[tx] = fmaxf(sbuf[tx], sbuf[tx + s]);
        __syncthreads();
    }
    float max_v = sbuf[0];
    __syncthreads();

    float e0 = expf(v0 - max_v);
    float e1 = expf(v1 - max_v);
    sbuf[tx] = e0 + e1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) sbuf[tx] += sbuf[tx + s];
        __syncthreads();
    }
    float expsum = sbuf[0];
    __syncthreads();
    float inv_sum = 1.0f / expsum;
    float inv_b = 1.0f / (float)batch;
    unsigned int tgt = targets[r];

    float p0 = e0 * inv_sum;
    float p1 = e1 * inv_sum;
    dlogits[base + tx] = (p0 - ((unsigned int)tx == tgt ? 1.0f : 0.0f)) * inv_b;
    dlogits[base + tx + 256] = (p1 - ((unsigned int)(tx + 256) == tgt ? 1.0f : 0.0f)) * inv_b;

    if ((unsigned int)tx == tgt) {
        losses[r] = -(v0 - max_v - logf(expsum));
    } else if ((unsigned int)(tx + 256) == tgt) {
        losses[r] = -(v1 - max_v - logf(expsum));
    }
}

extern "C" __global__ void relu_bwd(const float* __restrict__ h, float* __restrict__ dh, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && h[i] <= 0.0f) {
        dh[i] = 0.0f;
    }
}

extern "C" __global__ void col_sum(const float* __restrict__ mat, float* __restrict__ out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += mat[r * cols + c];
    }
    out[c] = acc;
}

extern "C" __global__ void adamw_step(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float decay,
    float inv_bc1,
    float inv_bc2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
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

fn build_data() -> (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut x = vec![0.0f32; BATCH * IN];
    for i in 0..x.len() {
        x[i] = (((i as u32).wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.01;
    }
    let mut targets = vec![0u32; BATCH];
    for r in 0..BATCH {
        targets[r] = ((r as u32).wrapping_mul(17) + 5) % (OUT as u32);
    }
    let mut w1 = vec![0.0f32; IN * HID];
    for i in 0..w1.len() {
        w1[i] = (((i as u32).wrapping_mul(2246822519) >> 24) as i32 - 128) as f32 * 0.0005;
    }
    let mut w2 = vec![0.0f32; HID * OUT];
    for i in 0..w2.len() {
        w2[i] = (((i as u32).wrapping_mul(3266489917) >> 24) as i32 - 128) as f32 * 0.0005;
    }
    (x, targets, w1, w2)
}

fn gemm_cfg(ta: cublas_sys::cublasOperation_t, tb: cublas_sys::cublasOperation_t, m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize) -> GemmConfig<f32> {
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

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let blas = CudaBlas::new(stream.clone()).expect("cuBLAS init");
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");

    let f_bias_relu = module.load_function("bias_relu_fwd").unwrap();
    let f_ce = module.load_function("bias_softmax_ce_bwd").unwrap();
    let f_relu_bwd = module.load_function("relu_bwd").unwrap();
    let f_col_sum = module.load_function("col_sum").unwrap();
    let f_adamw = module.load_function("adamw_step").unwrap();

    let (x_h, tgt_h, w1_init, w2_init) = build_data();
    let z_b1 = vec![0.0f32; HID];
    let z_b2 = vec![0.0f32; OUT];
    let z_w1 = vec![0.0f32; IN * HID];
    let z_w2 = vec![0.0f32; HID * OUT];

    let mut d_x = stream.alloc_zeros::<f32>(BATCH * IN).unwrap();
    let mut d_tgt = stream.alloc_zeros::<u32>(BATCH).unwrap();
    let mut d_w1 = stream.alloc_zeros::<f32>(IN * HID).unwrap();
    let mut d_b1 = stream.alloc_zeros::<f32>(HID).unwrap();
    let mut d_w2 = stream.alloc_zeros::<f32>(HID * OUT).unwrap();
    let mut d_b2 = stream.alloc_zeros::<f32>(OUT).unwrap();

    let mut d_mw1 = stream.alloc_zeros::<f32>(IN * HID).unwrap();
    let mut d_vw1 = stream.alloc_zeros::<f32>(IN * HID).unwrap();
    let mut d_mb1 = stream.alloc_zeros::<f32>(HID).unwrap();
    let mut d_vb1 = stream.alloc_zeros::<f32>(HID).unwrap();
    let mut d_mw2 = stream.alloc_zeros::<f32>(HID * OUT).unwrap();
    let mut d_vw2 = stream.alloc_zeros::<f32>(HID * OUT).unwrap();
    let mut d_mb2 = stream.alloc_zeros::<f32>(OUT).unwrap();
    let mut d_vb2 = stream.alloc_zeros::<f32>(OUT).unwrap();

    let mut d_h = stream.alloc_zeros::<f32>(BATCH * HID).unwrap();
    let mut d_logits = stream.alloc_zeros::<f32>(BATCH * OUT).unwrap();
    let mut d_dlogits = stream.alloc_zeros::<f32>(BATCH * OUT).unwrap();
    let mut d_losses = stream.alloc_zeros::<f32>(BATCH).unwrap();
    let mut d_losses_start = stream.alloc_zeros::<f32>(BATCH).unwrap();
    let mut d_dh = stream.alloc_zeros::<f32>(BATCH * HID).unwrap();
    let mut d_dw2 = stream.alloc_zeros::<f32>(HID * OUT).unwrap();
    let mut d_db2 = stream.alloc_zeros::<f32>(OUT).unwrap();
    let mut d_dw1 = stream.alloc_zeros::<f32>(IN * HID).unwrap();
    let mut d_db1 = stream.alloc_zeros::<f32>(HID).unwrap();

    let op_n = cublas_sys::cublasOperation_t::CUBLAS_OP_N;
    let op_t = cublas_sys::cublasOperation_t::CUBLAS_OP_T;
    // Row-major mappings -> Col-major cuBLAS:
    let cfg_fwd1 = gemm_cfg(op_n, op_n, HID, BATCH, IN, HID, IN, HID);       // H = X @ W1
    let cfg_fwd2 = gemm_cfg(op_n, op_n, OUT, BATCH, HID, OUT, HID, OUT);     // Z = H @ W2
    let cfg_dw2 = gemm_cfg(op_n, op_t, OUT, HID, BATCH, OUT, HID, OUT);      // dW2 = H^T @ dZ
    let cfg_dh = gemm_cfg(op_t, op_n, HID, BATCH, OUT, OUT, OUT, HID);       // dH = dZ @ W2^T
    let cfg_dw1 = gemm_cfg(op_n, op_t, HID, IN, BATCH, HID, IN, HID);        // dW1 = X^T @ dH

    let run_train = |steps: usize,
                     d_x: &cudarc::driver::CudaSlice<f32>,
                     d_tgt: &cudarc::driver::CudaSlice<u32>,
                     d_w1: &mut cudarc::driver::CudaSlice<f32>,
                     d_b1: &mut cudarc::driver::CudaSlice<f32>,
                     d_w2: &mut cudarc::driver::CudaSlice<f32>,
                     d_b2: &mut cudarc::driver::CudaSlice<f32>,
                     d_mw1: &mut cudarc::driver::CudaSlice<f32>,
                     d_vw1: &mut cudarc::driver::CudaSlice<f32>,
                     d_mb1: &mut cudarc::driver::CudaSlice<f32>,
                     d_vb1: &mut cudarc::driver::CudaSlice<f32>,
                     d_mw2: &mut cudarc::driver::CudaSlice<f32>,
                     d_vw2: &mut cudarc::driver::CudaSlice<f32>,
                     d_mb2: &mut cudarc::driver::CudaSlice<f32>,
                     d_vb2: &mut cudarc::driver::CudaSlice<f32>,
                     d_h: &mut cudarc::driver::CudaSlice<f32>,
                     d_logits: &mut cudarc::driver::CudaSlice<f32>,
                     d_dlogits: &mut cudarc::driver::CudaSlice<f32>,
                     d_losses: &mut cudarc::driver::CudaSlice<f32>,
                     d_losses_start: &mut cudarc::driver::CudaSlice<f32>,
                     d_dh: &mut cudarc::driver::CudaSlice<f32>,
                     d_dw2: &mut cudarc::driver::CudaSlice<f32>,
                     d_db2: &mut cudarc::driver::CudaSlice<f32>,
                     d_dw1: &mut cudarc::driver::CudaSlice<f32>,
                     d_db1: &mut cudarc::driver::CudaSlice<f32>| {
        let b_i32 = BATCH as i32;
        let h_i32 = HID as i32;
        let o_i32 = OUT as i32;
        let nh_i32 = (BATCH * HID) as i32;
        let nw1_i32 = (IN * HID) as i32;
        let nw2_i32 = (HID * OUT) as i32;
        let lr = LR;
        let b1 = BETA1;
        let b2 = BETA2;
        let eps = EPS;
        let decay = 1.0f32 - LR * WD;

        let cfg_br = LaunchConfig { grid_dim: (((BATCH * HID) as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_ce = LaunchConfig { grid_dim: (BATCH as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_cs2 = LaunchConfig { grid_dim: ((OUT as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_cs1 = LaunchConfig { grid_dim: ((HID as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_w1 = LaunchConfig { grid_dim: (((IN * HID) as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_w2 = LaunchConfig { grid_dim: (((HID * OUT) as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        for step in 1..=steps {
            unsafe {
                blas.gemm(cfg_fwd1, &*d_w1, d_x, &mut *d_h).unwrap();
                stream.launch_builder(&f_bias_relu).arg(&mut *d_h).arg(&*d_b1).arg(&b_i32).arg(&h_i32).launch(cfg_br).unwrap();
                blas.gemm(cfg_fwd2, &*d_w2, &*d_h, &mut *d_logits).unwrap();
                let loss_dst = if step == 1 { &mut *d_losses_start } else { &mut *d_losses };
                stream.launch_builder(&f_ce).arg(&*d_logits).arg(&*d_b2).arg(d_tgt).arg(&mut *d_dlogits).arg(loss_dst).arg(&b_i32).launch(cfg_ce).unwrap();

                blas.gemm(cfg_dw2, &*d_dlogits, &*d_h, &mut *d_dw2).unwrap();
                stream.launch_builder(&f_col_sum).arg(&*d_dlogits).arg(&mut *d_db2).arg(&b_i32).arg(&o_i32).launch(cfg_cs2).unwrap();

                blas.gemm(cfg_dh, &*d_w2, &*d_dlogits, &mut *d_dh).unwrap();
                stream.launch_builder(&f_relu_bwd).arg(&*d_h).arg(&mut *d_dh).arg(&nh_i32).launch(cfg_br).unwrap();

                blas.gemm(cfg_dw1, &*d_dh, d_x, &mut *d_dw1).unwrap();
                stream.launch_builder(&f_col_sum).arg(&*d_dh).arg(&mut *d_db1).arg(&b_i32).arg(&h_i32).launch(cfg_cs1).unwrap();

                let inv_bc1 = 1.0f32 / (1.0f32 - BETA1.powi(step as i32));
                let inv_bc2 = 1.0f32 / (1.0f32 - BETA2.powi(step as i32));
                stream.launch_builder(&f_adamw).arg(&mut *d_w1).arg(&*d_dw1).arg(&mut *d_mw1).arg(&mut *d_vw1).arg(&nw1_i32).arg(&lr).arg(&b1).arg(&b2).arg(&eps).arg(&decay).arg(&inv_bc1).arg(&inv_bc2).launch(cfg_w1).unwrap();
                stream.launch_builder(&f_adamw).arg(&mut *d_b1).arg(&*d_db1).arg(&mut *d_mb1).arg(&mut *d_vb1).arg(&h_i32).arg(&lr).arg(&b1).arg(&b2).arg(&eps).arg(&decay).arg(&inv_bc1).arg(&inv_bc2).launch(cfg_cs1).unwrap();
                stream.launch_builder(&f_adamw).arg(&mut *d_w2).arg(&*d_dw2).arg(&mut *d_mw2).arg(&mut *d_vw2).arg(&nw2_i32).arg(&lr).arg(&b1).arg(&b2).arg(&eps).arg(&decay).arg(&inv_bc1).arg(&inv_bc2).launch(cfg_w2).unwrap();
                stream.launch_builder(&f_adamw).arg(&mut *d_b2).arg(&*d_db2).arg(&mut *d_mb2).arg(&mut *d_vb2).arg(&o_i32).arg(&lr).arg(&b1).arg(&b2).arg(&eps).arg(&decay).arg(&inv_bc1).arg(&inv_bc2).launch(cfg_cs2).unwrap();
            }
        }
    };

    // Chauffe (1 pas)
    stream.memcpy_htod(&x_h, &mut d_x).unwrap();
    stream.memcpy_htod(&tgt_h, &mut d_tgt).unwrap();
    stream.memcpy_htod(&w1_init, &mut d_w1).unwrap();
    stream.memcpy_htod(&w2_init, &mut d_w2).unwrap();
    run_train(
        1, &d_x, &d_tgt, &mut d_w1, &mut d_b1, &mut d_w2, &mut d_b2,
        &mut d_mw1, &mut d_vw1, &mut d_mb1, &mut d_vb1, &mut d_mw2, &mut d_vw2, &mut d_mb2, &mut d_vb2,
        &mut d_h, &mut d_logits, &mut d_dlogits, &mut d_losses, &mut d_losses_start, &mut d_dh, &mut d_dw2, &mut d_db2, &mut d_dw1, &mut d_db1,
    );
    stream.synchronize().unwrap();

    // Mesure principale : reset poids & moments + 8 pas complets (E2E + Kernel)
    let t_e2e = Instant::now();
    stream.memcpy_htod(&x_h, &mut d_x).unwrap();
    stream.memcpy_htod(&tgt_h, &mut d_tgt).unwrap();
    stream.memcpy_htod(&w1_init, &mut d_w1).unwrap();
    stream.memcpy_htod(&z_b1, &mut d_b1).unwrap();
    stream.memcpy_htod(&w2_init, &mut d_w2).unwrap();
    stream.memcpy_htod(&z_b2, &mut d_b2).unwrap();
    stream.memcpy_htod(&z_w1, &mut d_mw1).unwrap();
    stream.memcpy_htod(&z_w1, &mut d_vw1).unwrap();
    stream.memcpy_htod(&z_b1, &mut d_mb1).unwrap();
    stream.memcpy_htod(&z_b1, &mut d_vb1).unwrap();
    stream.memcpy_htod(&z_w2, &mut d_mw2).unwrap();
    stream.memcpy_htod(&z_w2, &mut d_vw2).unwrap();
    stream.memcpy_htod(&z_b2, &mut d_mb2).unwrap();
    stream.memcpy_htod(&z_b2, &mut d_vb2).unwrap();

    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    run_train(
        STEPS, &d_x, &d_tgt, &mut d_w1, &mut d_b1, &mut d_w2, &mut d_b2,
        &mut d_mw1, &mut d_vw1, &mut d_mb1, &mut d_vb1, &mut d_mw2, &mut d_vw2, &mut d_mb2, &mut d_vb2,
        &mut d_h, &mut d_logits, &mut d_dlogits, &mut d_losses, &mut d_losses_start, &mut d_dh, &mut d_dw2, &mut d_db2, &mut d_dw1, &mut d_db1,
    );
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();

    let w1_out = stream.clone_dtoh(&d_w1).unwrap();
    let w2_out = stream.clone_dtoh(&d_w2).unwrap();
    let b2_out = stream.clone_dtoh(&d_b2).unwrap();
    let ls_out = stream.clone_dtoh(&d_losses_start).unwrap();
    let le_out = stream.clone_dtoh(&d_losses).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    let loss_start: f64 = ls_out.iter().map(|&v| v as f64).sum::<f64>() / (BATCH as f64);
    let loss_end: f64 = le_out.iter().map(|&v| v as f64).sum::<f64>() / (BATCH as f64);
    let l2_w1 = w1_out.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let l2_w2 = w2_out.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let flops = (STEPS as f64) * 6.0 * (BATCH as f64) * ((IN * HID + HID * OUT) as f64);
    let tflops = flops / (kernel_ms * 1.0e9);
    let total_elems = BATCH * IN + BATCH + 4 * (IN * HID + HID + HID * OUT + OUT) + 2 * BATCH * HID + 2 * BATCH * OUT + 2 * BATCH;
    let vram_mb = (total_elems * 4) as f64 / (1024.0 * 1024.0);

    println!("EXTRA|loss_start={:.5}|loss_end={:.5}", loss_start, loss_end);
    println!(
        "RESULT|exercise=ex12_train_mlp_adamw|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=TFLOP/s|metric_val={:.4}|checksum=fp:{:.5}:{:.5}:{:.4}:{:.4}:{:.6}",
        kernel_ms, e2e_ms, vram_mb, tflops, loss_start, loss_end, l2_w1, l2_w2, b2_out[0]
    );
}
