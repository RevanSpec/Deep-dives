#!/usr/bin/env python3
"""LAB-02 EX07 - Algebre Creuse SpMV CSR Power-Law (262K lignes, 5.72M NNZ) - Python / PyTorch (cuSPARSE)."""

import time

import numpy as np
import torch

M = 262_144  # 2^18
ITERS = 20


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
    scale = (np.float32(0.85) / deg.astype(np.float32))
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

    # Chauffe cuSPARSE
    d_a = torch.sparse_csr_tensor(rp_h.cuda(), ci_h.cuda(), va_h.cuda(), size=(M, M), check_invariants=False)
    d_x = x0_h.cuda()
    d_b = b_h.cuda()
    _ = torch.mv(d_a, d_x) + d_b
    torch.cuda.synchronize()
    del d_a, d_x, d_b
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    d_a = torch.sparse_csr_tensor(rp_h.cuda(), ci_h.cuda(), va_h.cuda(), size=(M, M), check_invariants=False)
    d_x = x0_h.cuda()
    d_b = b_h.cuda()
    ev_s.record()
    for _ in range(ITERS):
        d_x = torch.mv(d_a, d_x) + d_b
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
        f"RESULT|exercise=ex07_spmv_csr_powerlaw|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{total:.4f}:{l2:.4f}:{float(res[0]):.5f}:{float(res[4096]):.5f}:{float(res[12345]):.5f}:{float(res[M - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
