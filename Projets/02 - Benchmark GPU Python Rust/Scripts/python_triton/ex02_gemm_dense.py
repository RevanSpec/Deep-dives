#!/usr/bin/env python3
"""LAB-02 EX02 - GEMM Dense FP32 & Tensor Cores FP16 (2049 x 2049) - Python / Triton (kernel tuile L2-swizzled)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

N = 2049  # 2048 + 1


@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N_dim,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IEEE_FP32: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N_dim, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a_mask = (offs_am[:, None] < M) & (offs_k[None, :] < k_rem)
        b_mask = (offs_k[:, None] < k_rem) & (offs_bn[None, :] < N_dim)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        if IEEE_FP32:
            acc = tl.dot(a, b, acc, input_precision="ieee")
        else:
            acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + (offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn)
    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N_dim)
    if IEEE_FP32:
        tl.store(c_ptrs, acc, mask=c_mask)
    else:
        tl.store(c_ptrs, acc.to(tl.float16), mask=c_mask)


def build_matrices() -> tuple[np.ndarray, np.ndarray]:
    r = np.arange(N, dtype=np.int64)[:, None]
    c = np.arange(N, dtype=np.int64)[None, :]
    a = (((r * 31 + c * 17) % 97) - 48).astype(np.float32) * np.float32(0.01)
    b = (((r * 13 + c * 29) % 89) - 44).astype(np.float32) * np.float32(0.01)
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


def main() -> None:
    a_np, b_np = build_matrices()
    a_h = torch.from_numpy(a_np)
    b_h = torch.from_numpy(b_np)

    bm, bn, bk, gm = 64, 64, 32, 8
    grid = (triton.cdiv(N, bm) * triton.cdiv(N, bn),)

    # Chauffe JIT Triton FP32
    da = a_h.cuda()
    db = b_h.cuda()
    dc = torch.empty((N, N), device="cuda", dtype=torch.float32)
    matmul_kernel[grid](
        da, db, dc, N, N, N, da.stride(0), da.stride(1), db.stride(0), db.stride(1), dc.stride(0), dc.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, IEEE_FP32=True, num_warps=4, num_stages=3,
    )
    torch.cuda.synchronize()
    del da, db, dc
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    # Mesure FP32 strict (E2E + Kernel)
    t_e2e = time.perf_counter_ns()
    da = a_h.cuda()
    db = b_h.cuda()
    dc = torch.empty((N, N), device="cuda", dtype=torch.float32)
    ev_s.record()
    matmul_kernel[grid](
        da, db, dc, N, N, N, da.stride(0), da.stride(1), db.stride(0), db.stride(1), dc.stride(0), dc.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=gm, IEEE_FP32=True, num_warps=4, num_stages=3,
    )
    ev_e.record()
    c_np = dc.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()
    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    # Sonde complementaire Tensor Cores FP16 (Triton)
    da16 = da.half()
    db16 = db.half()
    dc16 = torch.empty((N, N), device="cuda", dtype=torch.float16)
    bm16, bn16, bk16 = 64, 64, 32
    grid16 = (triton.cdiv(N, bm16) * triton.cdiv(N, bn16),)
    matmul_kernel[grid16](
        da16, db16, dc16, N, N, N, da16.stride(0), da16.stride(1), db16.stride(0), db16.stride(1), dc16.stride(0), dc16.stride(1),
        BLOCK_M=bm16, BLOCK_N=bn16, BLOCK_K=bk16, GROUP_M=gm, IEEE_FP32=False, num_warps=4, num_stages=3,
    )
    torch.cuda.synchronize()
    ev16_s = torch.cuda.Event(enable_timing=True)
    ev16_e = torch.cuda.Event(enable_timing=True)
    ev16_s.record()
    matmul_kernel[grid16](
        da16, db16, dc16, N, N, N, da16.stride(0), da16.stride(1), db16.stride(0), db16.stride(1), dc16.stride(0), dc16.stride(1),
        BLOCK_M=bm16, BLOCK_N=bn16, BLOCK_K=bk16, GROUP_M=gm, IEEE_FP32=False, num_warps=4, num_stages=3,
    )
    ev16_e.record()
    torch.cuda.synchronize()
    fp16_ms = float(ev16_s.elapsed_time(ev16_e))

    c_flat = c_np.ravel().astype(np.float64)
    l2 = float(np.sqrt(np.dot(c_flat, c_flat)))
    flops = 2.0 * N * N * N
    tflops = flops / (kernel_ms * 1.0e9)
    fp16_tflops = flops / (fp16_ms * 1.0e9)
    chk = f"fp:{l2:.4f}:{float(c_np[0, 0]):.4f}:{float(c_np[0, N - 1]):.4f}:{float(c_np[N - 1, 0]):.4f}:{float(c_np[N - 1, N - 1]):.4f}"
    print(f"EXTRA|fp16_kernel_ms={fp16_ms:.4f}|fp16_tflops={fp16_tflops:.3f}")
    print(
        f"RESULT|exercise=ex02_gemm_dense|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=TFLOP/s|metric_val={tflops:.4f}|checksum={chk}"
    )


if __name__ == "__main__":
    main()
