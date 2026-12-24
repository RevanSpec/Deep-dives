#!/usr/bin/env python3
"""LAB-02 EX15 - Angle Mort #3 : Pression VRAM (6 GiB), Fragmentation & P99 - Python / Triton (CUDACachingAllocator + kernel fusionne)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

RESIDENT_FLOATS = 2048 * 262_144  # 2.0 GiB resident
RING = 12
STEPS = 120
SIZES_MB = [8, 32, 96, 16, 128, 24, 64, 48]
CHK_N = 65_536


@triton.jit
def fill_churn_triton_kernel(buf_ptr, res_ptr, n_elements, seed, BLOCK: tl.constexpr):
    rv = tl.load(res_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    u = offs.to(tl.uint32)
    s = tl.full((), seed, tl.uint32)
    h = ((u * tl.full((), 2654435761, tl.uint32)) ^ s) >> tl.full((), 24, tl.uint32)
    val = h.to(tl.float32) * 0.001 + rv
    tl.store(buf_ptr + offs, val, mask=mask)


def main() -> None:
    resident = torch.empty(RESIDENT_FLOATS, device="cuda", dtype=torch.float32)
    resident[0] = 0.25

    # Chauffe JIT Triton + allocateur
    tmp = torch.empty(16 * 262_144, device="cuda", dtype=torch.float32)
    fill_churn_triton_kernel[(triton.cdiv(tmp.numel(), 1024),)](tmp, resident, tmp.numel(), 0, BLOCK=1024)
    torch.cuda.synchronize()
    del tmp
    torch.cuda.reset_peak_memory_stats()

    ring: list[torch.Tensor | None] = [None] * RING
    lats: list[float] = []

    t_total = time.perf_counter_ns()
    for s in range(STEPS):
        ts = time.perf_counter_ns()
        slot = s % RING
        ring[slot] = None
        sz_mb = SIZES_MB[(s * 5 + 3) % 8]
        n_elems = sz_mb * 262_144
        seed = (s * 2246822519) & 0xFFFFFFFF
        buf = torch.empty(n_elems, device="cuda", dtype=torch.float32)
        fill_churn_triton_kernel[(triton.cdiv(n_elems, 1024),)](buf, resident, n_elems, seed, BLOCK=1024)
        torch.cuda.synchronize()
        ring[slot] = buf
        lats.append((time.perf_counter_ns() - ts) / 1_000_000.0)
    total_ms = (time.perf_counter_ns() - t_total) / 1_000_000.0

    last = ring[(STEPS - 1) % RING]
    sample = last[:CHK_N].cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_total) / 1_000_000.0
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    s64 = sample.astype(np.float64)
    total = float(s64.sum())
    l2 = float(np.sqrt(np.dot(s64, s64)))

    lats.sort()
    p50 = lats[STEPS // 2]
    p99 = lats[(STEPS * 99) // 100]
    max_l = lats[-1]
    ops_s = (STEPS * 1000.0) / total_ms

    print(f"EXTRA|p50_ms={p50:.3f}|p99_ms={p99:.3f}|max_ms={max_l:.3f}")
    print(
        f"RESULT|exercise=ex15_am_vram_pressure_p99|lang=python_triton|kernel_ms={total_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=ops/s|metric_val={ops_s:.2f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(sample[0]):.5f}:{float(sample[CHK_N // 2]):.5f}:{float(sample[CHK_N - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
