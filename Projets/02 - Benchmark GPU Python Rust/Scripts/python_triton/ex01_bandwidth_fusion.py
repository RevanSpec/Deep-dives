#!/usr/bin/env python3
"""LAB-02 EX01 - Streaming, Bande Passante VRAM & Fusion de Kernels - Python / Triton (1 passe fusionnee)."""

import math
import time

import numpy as np
import torch
import triton
import triton.language as tl

N = 16_777_217  # 2^24 + 1


@triton.jit
def fused_ex01_kernel(a_ptr, b_ptr, c_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    c = tl.load(c_ptr + offs, mask=mask, other=0.0)
    z = 1.75 * a - 0.65 * b + c
    s = z / (1.0 + tl.exp(-z))
    y = s * s + 0.125 * z
    tl.store(y_ptr + offs, y, mask=mask)


def build_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i = np.arange(N, dtype=np.uint64)
    a = ((((i * np.uint64(17) + np.uint64(3)) & np.uint64(1023)).astype(np.int32) - 512).astype(np.float32)) * np.float32(0.015625)
    b = ((((i * np.uint64(31) + np.uint64(7)) & np.uint64(1023)).astype(np.int32) - 512).astype(np.float32)) * np.float32(0.015625)
    c = ((((i * np.uint64(13) + np.uint64(11)) & np.uint64(255)).astype(np.int32) - 128).astype(np.float32)) * np.float32(0.0078125)
    a[0], b[0], c[0] = 0.0, 0.0, -0.0
    a[1], b[1], c[1] = 10.0, 0.0, 0.5
    a[N - 1], b[N - 1], c[N - 1] = -10.0, 0.0, -0.5
    return a, b, c


def main() -> None:
    a_np, b_np, c_np = build_inputs()
    a_h = torch.from_numpy(a_np)
    b_h = torch.from_numpy(b_np)
    c_h = torch.from_numpy(c_np)

    block_size = 1024
    grid = (triton.cdiv(N, block_size),)

    # Chauffe JIT Triton + GPU hors chrono
    da = a_h.cuda()
    db = b_h.cuda()
    dc = c_h.cuda()
    dy = torch.empty_like(da)
    fused_ex01_kernel[grid](da, db, dc, dy, N, BLOCK_SIZE=block_size)
    torch.cuda.synchronize()
    del da, db, dc, dy
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    da = a_h.cuda()
    db = b_h.cuda()
    dc = c_h.cuda()
    dy = torch.empty_like(da)
    ev_s.record()
    fused_ex01_kernel[grid](da, db, dc, dy, N, BLOCK_SIZE=block_size)
    ev_e.record()
    y_np = dy.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()
    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    y64 = y_np.astype(np.float64)
    sum_y = float(y64.sum())
    l2 = math.sqrt(float(np.dot(y64, y64)))
    gbs = (16.0 * N) / (kernel_ms * 1.0e6)
    chk = f"fp:{sum_y:.4f}:{l2:.4f}:{float(y_np[0]):.5f}:{float(y_np[1]):.5f}:{float(y_np[N // 2]):.5f}:{float(y_np[N - 1]):.5f}"
    print(
        f"RESULT|exercise=ex01_bandwidth_fusion|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|checksum={chk}"
    )


if __name__ == "__main__":
    main()
