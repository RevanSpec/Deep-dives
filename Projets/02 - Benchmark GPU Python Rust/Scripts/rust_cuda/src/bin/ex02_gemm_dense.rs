use cudarc::cublas::{sys as cublas_sys, CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{sys, CudaContext};
use half::f16;
use std::time::Instant;

const N: usize = 2049; // 2048 + 1

fn build_matrices() -> (Vec<f32>, Vec<f32>) {
    let mut a = vec![0.0f32; N * N];
    let mut b = vec![0.0f32; N * N];
    for r in 0..N {
        let row = r * N;
        for c in 0..N {
            a[row + c] = (((r * 31 + c * 17) % 97) as i32 - 48) as f32 * 0.01;
            b[row + c] = (((r * 13 + c * 29) % 89) as i32 - 44) as f32 * 0.01;
        }
    }
    (a, b)
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let blas = CudaBlas::new(stream.clone()).expect("cuBLAS init");

    let (a, b) = build_matrices();
    let mut d_a = stream.alloc_zeros::<f32>(N * N).unwrap();
    let mut d_b = stream.alloc_zeros::<f32>(N * N).unwrap();
    let mut d_c = stream.alloc_zeros::<f32>(N * N).unwrap();

    // Row-major C = A * B <=> Column-major C^T = B^T * A^T
    let cfg_f32 = GemmConfig {
        transa: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
        transb: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
        m: N as i32,
        n: N as i32,
        k: N as i32,
        alpha: 1.0f32,
        lda: N as i32,
        ldb: N as i32,
        beta: 0.0f32,
        ldc: N as i32,
    };

    // Chauffe cuBLAS FP32
    stream.memcpy_htod(&a, &mut d_a).unwrap();
    stream.memcpy_htod(&b, &mut d_b).unwrap();
    unsafe { blas.gemm(cfg_f32, &d_b, &d_a, &mut d_c).unwrap() };
    stream.synchronize().unwrap();

    // Mesure FP32 strict (E2E + Kernel)
    let t_e2e = Instant::now();
    stream.memcpy_htod(&a, &mut d_a).unwrap();
    stream.memcpy_htod(&b, &mut d_b).unwrap();
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe { blas.gemm(cfg_f32, &d_b, &d_a, &mut d_c).unwrap() };
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let c = stream.clone_dtoh(&d_c).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    // Sonde complementaire Tensor Cores FP16 (accumulateur FP32)
    let a16: Vec<f16> = a.iter().map(|&v| f16::from_f32(v)).collect();
    let b16: Vec<f16> = b.iter().map(|&v| f16::from_f32(v)).collect();
    let d_a16 = stream.clone_htod(&a16).unwrap();
    let d_b16 = stream.clone_htod(&b16).unwrap();
    let mut d_c16 = stream.alloc_zeros::<f16>(N * N).unwrap();
    let cfg_f16 = GemmConfig {
        transa: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
        transb: cublas_sys::cublasOperation_t::CUBLAS_OP_N,
        m: N as i32,
        n: N as i32,
        k: N as i32,
        alpha: f16::from_f32(1.0),
        lda: N as i32,
        ldb: N as i32,
        beta: f16::from_f32(0.0),
        ldc: N as i32,
    };
    unsafe { blas.gemm(cfg_f16, &d_b16, &d_a16, &mut d_c16).unwrap() };
    stream.synchronize().unwrap();
    let ev16_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe { blas.gemm(cfg_f16, &d_b16, &d_a16, &mut d_c16).unwrap() };
    let ev16_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    ev16_e.synchronize().unwrap();
    let fp16_ms = ev16_s.elapsed_ms(&ev16_e).unwrap() as f64;

    let mut sum_sq = 0.0f64;
    for &v in &c {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let flops = 2.0 * (N as f64) * (N as f64) * (N as f64);
    let tflops = flops / (kernel_ms * 1.0e9);
    let fp16_tflops = flops / (fp16_ms * 1.0e9);
    let vram_mb = (N * N * 4 * 3) as f64 / (1024.0 * 1024.0);
    let chk = format!(
        "fp:{:.4}:{:.4}:{:.4}:{:.4}:{:.4}",
        l2,
        c[0],
        c[N - 1],
        c[(N - 1) * N],
        c[N * N - 1]
    );
    println!("EXTRA|fp16_kernel_ms={:.4}|fp16_tflops={:.3}", fp16_ms, fp16_tflops);
    println!(
        "RESULT|exercise=ex02_gemm_dense|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=TFLOP/s|metric_val={:.4}|checksum={}",
        kernel_ms, e2e_ms, vram_mb, tflops, chk
    );
}
