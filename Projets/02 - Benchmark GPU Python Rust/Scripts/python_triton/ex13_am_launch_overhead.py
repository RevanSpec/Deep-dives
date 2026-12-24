#!/usr/bin/env python3
"""LAB-02 EX13 - Angle Mort #1 : Kernel Launch Overhead (10 000 micro-kernels) - Python / Triton."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

N = 4096
LAUNCHES = 10_000


@triton.jit
def micro_fma_kernel(b_ptr, x_ptr, a_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    bv = tl.load(b_ptr + offs, mask=mask, other=0.0)
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    av = tl.load(a_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, bv + xv * av, mask=mask)


def main() -> None:
    i = np.arange(N, dtype=np.int32)
    x0_np = (0.5 + (i & 31) * 0.01).astype(np.float32)
    a_np = np.full(N, 0.9995, dtype=np.float32)
    b_np = (0.001 + (i % 17) * 0.0001).astype(np.float32)

    xh, ah, bh = map(torch.from_numpy, (x0_np, a_np, b_np))
    grid = (N // 1024,)

    # Chauffe JIT Triton (100 lancements)
    dx, da, db = xh.cuda(), ah.cuda(), bh.cuda()
    dy = torch.empty_like(dx)
    for _ in range(100):
        micro_fma_kernel[grid](db, dx, da, dy, N, BLOCK=1024)
        dx, dy = dy, dx
    torch.cuda.synchronize()
    del dx, dy, da, db
    torch.cuda.reset_peak_memory_stats()

    t_e2e = time.perf_counter_ns()
    dx, da, db = xh.cuda(), ah.cuda(), bh.cuda()
    dy = torch.empty_like(dx)
    torch.cuda.synchronize()

    t_k = time.perf_counter_ns()
    for _ in range(LAUNCHES):
        micro_fma_kernel[grid](db, dx, da, dy, N, BLOCK=1024)
        dx, dy = dy, dx
    torch.cuda.synchronize()
    kernel_ms = (time.perf_counter_ns() - t_k) / 1_000_000.0

    out = dx.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    o64 = out.astype(np.float64)
    total = float(o64.sum())
    l2 = float(np.sqrt(np.dot(o64, o64)))
    k_launches_s = LAUNCHES / kernel_ms
    us_per = (kernel_ms * 1000.0) / LAUNCHES

    print(f"EXTRA|us_per_launch={us_per:.3f}")
    print(
        f"RESULT|exercise=ex13_am_launch_overhead|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=kLaunches/s|metric_val={k_launches_s:.2f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(out[0]):.5f}:{float(out[N // 2]):.5f}:{float(out[N - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
