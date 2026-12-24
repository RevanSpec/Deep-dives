#!/usr/bin/env python3
"""LAB-02 EX07 - Algebre Creuse SpMV CSR Power-Law (262K lignes, 5.72M NNZ) - Python / Triton (CSR-Adaptatif 2 niveaux)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

M = 262_144  # 2^18
ITERS = 20


@triton.jit
def spmv_light_kernel(
    light_rows_ptr,
    n_light,
    row_ptr,
    col_idx_ptr,
    vals_ptr,
    x_ptr,
    b_ptr,
    y_ptr,
    BLOCK_R: tl.constexpr,
    DEG_CAP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    idx = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = idx < n_light
    r = tl.load(light_rows_ptr + idx, mask=rmask, other=0)
    start = tl.load(row_ptr + r, mask=rmask, other=0)
    end = tl.load(row_ptr + r + 1, mask=rmask, other=0)

    k = tl.arange(0, DEG_CAP)[None, :]
    p = start[:, None] + k
    pmask = rmask[:, None] & (p < end[:, None])
    cols = tl.load(col_idx_ptr + p, mask=pmask, other=0)
    v = tl.load(vals_ptr + p, mask=pmask, other=0.0)
    xv = tl.load(x_ptr + cols, mask=pmask, other=0.0)
    acc = tl.sum(v * xv, axis=1)
    bv = tl.load(b_ptr + r, mask=rmask, other=0.0)
    tl.store(y_ptr + r, acc + bv, mask=rmask)


@triton.jit
def spmv_heavy_kernel(
    heavy_rows_ptr,
    row_ptr,
    col_idx_ptr,
    vals_ptr,
    x_ptr,
    b_ptr,
    y_ptr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    r = tl.load(heavy_rows_ptr + pid)
    start = tl.load(row_ptr + r)
    end = tl.load(row_ptr + r + 1)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    n_k = end - start
    for off in range(0, n_k, BLOCK_K):
        p = start + off + tl.arange(0, BLOCK_K)
        mask = p < end
        cols = tl.load(col_idx_ptr + p, mask=mask, other=0)
        v = tl.load(vals_ptr + p, mask=mask, other=0.0)
        xv = tl.load(x_ptr + cols, mask=mask, other=0.0)
        acc += v * xv
    bv = tl.load(b_ptr + r)
    tl.store(y_ptr + r, tl.sum(acc, axis=0) + bv)


def build_csr() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r_idx = np.arange(M, dtype=np.uint32)
    deg = np.full(M, 16, dtype=np.int32)
    deg[(r_idx & 255) == 0] = 512
    deg[(r_idx & 4095) == 0] = 16_384

    row_ptr = np.empty(M + 1, dtype=np.int32)
    row_ptr[0] = 0
    np.cumsum(deg, out=row_ptr[1:])
    nnz = int(row_ptr[-1])

    row_id = np.repeat(r_idx, deg)
    k = np.arange(nnz, dtype=np.uint32) - np.repeat(row_ptr[:-1].astype(np.uint32), deg)
    col_idx = (((row_id * np.uint32(2654435761)) ^ (k * np.uint32(2246822519))) >> np.uint32(14)) & np.uint32(0x3FFFF)
    sign = np.where(((row_id ^ k) & np.uint32(1)) == 0, np.float32(1.0), np.float32(-0.5))
    scale = np.float32(0.85) / deg.astype(np.float32)
    vals = sign * np.repeat(scale, deg)

    x0 = (np.float32(1.0) + (r_idx & np.uint32(63)).astype(np.float32) * np.float32(0.01)).astype(np.float32)
    b = (np.float32(0.15) + ((r_idx * np.uint32(17)) & np.uint32(31)).astype(np.float32) * np.float32(0.01)).astype(np.float32)
    return row_ptr, col_idx.astype(np.int32), vals.astype(np.float32), x0, b


def main() -> None:
    row_ptr, col_idx, vals, x0_np, b_np = build_csr()
    nnz = len(col_idx)

    rp_h = torch.from_numpy(row_ptr)
    ci_h = torch.from_numpy(col_idx)
    va_h = torch.from_numpy(vals)
    x0_h = torch.from_numpy(x0_np)
    b_h = torch.from_numpy(b_np)

    # Chauffe JIT Triton
    degs = row_ptr[1:] - row_ptr[:-1]
    heavy_np = np.flatnonzero(degs >= 256).astype(np.int32)
    light_np = np.flatnonzero(degs < 256).astype(np.int32)
    d_rp, d_ci, d_va = rp_h.cuda(), ci_h.cuda(), va_h.cuda()
    d_x, d_b = x0_h.cuda(), b_h.cuda()
    d_y = torch.empty_like(d_x)
    d_heavy = torch.from_numpy(heavy_np).cuda()
    d_light = torch.from_numpy(light_np).cuda()
    n_light = len(light_np)
    n_heavy = len(heavy_np)

    grid_l = (triton.cdiv(n_light, 64),)
    grid_h = (n_heavy,)
    spmv_light_kernel[grid_l](d_light, n_light, d_rp, d_ci, d_va, d_x, d_b, d_y, BLOCK_R=64, DEG_CAP=16, num_warps=4)
    spmv_heavy_kernel[grid_h](d_heavy, d_rp, d_ci, d_va, d_x, d_b, d_y, BLOCK_K=512, num_warps=4)
    torch.cuda.synchronize()
    del d_rp, d_ci, d_va, d_x, d_b, d_y, d_heavy, d_light
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    degs = row_ptr[1:] - row_ptr[:-1]
    heavy_h = torch.from_numpy(np.flatnonzero(degs >= 256).astype(np.int32))
    light_h = torch.from_numpy(np.flatnonzero(degs < 256).astype(np.int32))
    d_rp, d_ci, d_va = rp_h.cuda(), ci_h.cuda(), va_h.cuda()
    d_x, d_b = x0_h.cuda(), b_h.cuda()
    d_y = torch.empty_like(d_x)
    d_heavy = heavy_h.cuda()
    d_light = light_h.cuda()

    ev_s.record()
    for it in range(ITERS):
        if it % 2 == 0:
            spmv_light_kernel[grid_l](d_light, n_light, d_rp, d_ci, d_va, d_x, d_b, d_y, BLOCK_R=64, DEG_CAP=16, num_warps=4)
            spmv_heavy_kernel[grid_h](d_heavy, d_rp, d_ci, d_va, d_x, d_b, d_y, BLOCK_K=512, num_warps=4)
        else:
            spmv_light_kernel[grid_l](d_light, n_light, d_rp, d_ci, d_va, d_y, d_b, d_x, BLOCK_R=64, DEG_CAP=16, num_warps=4)
            spmv_heavy_kernel[grid_h](d_heavy, d_rp, d_ci, d_va, d_y, d_b, d_x, BLOCK_K=512, num_warps=4)
    ev_e.record()
    res = d_x.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    r64 = res.astype(np.float64)
    total = float(r64.sum())
    l2 = float(np.sqrt(np.dot(r64, r64)))
    bytes_tot = ITERS * (nnz * 8.0 + M * 16.0)
    gbs = bytes_tot / (kernel_ms * 1.0e6)

    print(
        f"RESULT|exercise=ex07_spmv_csr_powerlaw|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{total:.4f}:{l2:.4f}:{float(res[0]):.5f}:{float(res[4096]):.5f}:{float(res[12345]):.5f}:{float(res[M - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
