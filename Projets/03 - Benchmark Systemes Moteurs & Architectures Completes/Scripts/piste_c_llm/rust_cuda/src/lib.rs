use cudarc::cublas::{sys as cublas_sys, CudaBlas};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use half::f16;
use std::sync::Arc;

/// Row-major FP16 GEMM avec accumulation FP32 sur Tensor Cores (parite exacte PyTorch FP16) :
/// C[m, n] = alpha * A[m, k] @ B[k, n] + beta * C[m, n]
/// (si trans_b = true : B est stockee [n, k] et on calcule A[m, k] @ B^T[k, n])
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_f16_acc32(
    blas: &CudaBlas,
    stream: &Arc<CudaStream>,
    a: &CudaSlice<f16>,
    b: &CudaSlice<f16>,
    c: &mut CudaSlice<f16>,
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
    beta: f32,
) {
    let alpha: f32 = 1.0;
    let (a_ptr, _ga) = a.device_ptr(stream);
    let (b_ptr, _gb) = b.device_ptr(stream);
    let (c_ptr, _gc) = c.device_ptr_mut(stream);

    // Row-major C[m, n] = A[m, k] @ B_op[k, n]  <=>  Col-major C^T[n, m] = B_op^T[n, k] @ A^T[k, m]
    let op_b = if trans_b {
        cublas_sys::cublasOperation_t::CUBLAS_OP_T
    } else {
        cublas_sys::cublasOperation_t::CUBLAS_OP_N
    };
    let op_a = cublas_sys::cublasOperation_t::CUBLAS_OP_N;
    let ldb = if trans_b { k as i32 } else { n as i32 };

    let status = unsafe {
        cublas_sys::cublasGemmEx(
            *blas.handle(),
            op_b,
            op_a,
            n as i32,
            m as i32,
            k as i32,
            &alpha as *const f32 as *const _,
            b_ptr as *const _,
            cublas_sys::cudaDataType_t::CUDA_R_16F,
            ldb,
            a_ptr as *const _,
            cublas_sys::cudaDataType_t::CUDA_R_16F,
            k as i32,
            &beta as *const f32 as *const _,
            c_ptr as *mut _,
            cublas_sys::cudaDataType_t::CUDA_R_16F,
            n as i32,
            cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    };
    assert_eq!(
        status,
        cublas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx FP16 failed: {:?}",
        status
    );
}

/// Row-major strict IEEE-754 FP32 GEMM (sans TF32) :
/// C[m, n] = alpha * A[m, k] @ B_op[k, n] + beta * C[m, n]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_f32(
    blas: &CudaBlas,
    stream: &Arc<CudaStream>,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    c: &mut CudaSlice<f32>,
    m: usize,
    n: usize,
    k: usize,
    trans_b: bool,
    beta: f32,
) {
    let alpha: f32 = 1.0;
    let (a_ptr, _ga) = a.device_ptr(stream);
    let (b_ptr, _gb) = b.device_ptr(stream);
    let (c_ptr, _gc) = c.device_ptr_mut(stream);

    let op_b = if trans_b {
        cublas_sys::cublasOperation_t::CUBLAS_OP_T
    } else {
        cublas_sys::cublasOperation_t::CUBLAS_OP_N
    };
    let op_a = cublas_sys::cublasOperation_t::CUBLAS_OP_N;
    let ldb = if trans_b { k as i32 } else { n as i32 };

    let status = unsafe {
        cublas_sys::cublasSgemm_v2(
            *blas.handle(),
            op_b,
            op_a,
            n as i32,
            m as i32,
            k as i32,
            &alpha as *const f32,
            b_ptr as *const f32,
            ldb,
            a_ptr as *const f32,
            k as i32,
            &beta as *const f32,
            c_ptr as *mut f32,
            n as i32,
        )
    };
    assert_eq!(
        status,
        cublas_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
        "cublasSgemm_v2 FP32 failed: {:?}",
        status
    );
}
