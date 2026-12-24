#!/usr/bin/env python3
"""LAB-02 EX01 - Streaming, Bande Passante VRAM & Fusion de Kernels - Python / PyTorch (CUDA eager)."""

import math
import time

import numpy as np
import torch

N = 16_777_217  # 2^24 + 1 (tail effect impair)


def build_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i = np.arange(N, dtype=np.uint64)
    a = ((((i * np.uint64(17) + np.uint64(3)) & np.uint64(1023)).astype(np.int32) - 512).astype(np.float32)) * np.float32(0.015625)
    b = ((((i * np.uint64(31) + np.uint64(7)) & np.uint64(1023)).astype(np.int32) - 512).astype(np.float32)) * np.float32(0.015625)
    c = ((((i * np.uint64(13) + np.uint64(11)) & np.uint64(255)).astype(np.int32) - 128).astype(np.float32)) * np.float32(0.0078125)
    a[0], b[0], c[0] = 0.0, 0.0, -0.0
    a[1], b[1], c[1] = 10.0, 0.0, 0.5
    a[N - 1], b[N - 1], c[N - 1] = -10.0, 0.0, -0.5
    return a, b, c


def compute_eager(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    z = 1.75 * a - 0.65 * b + c
    s = z / (1.0 + torch.exp(-z))
    return s * s + 0.125 * z


def main() -> None:
    a_np, b_np, c_np = build_inputs()
    a_h = torch.from_numpy(a_np)
    b_h = torch.from_numpy(b_np)
    c_h = torch.from_numpy(c_np)

    # Chauffe GPU
    da = a_h.cuda()
    db = b_h.cuda()
    dc = c_h.cuda()
    _ = compute_eager(da, db, dc)
    torch.cuda.synchronize()
    del da, db, dc
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    # Mesure E2E + Kernel pur (CUDA Events)
    t_e2e = time.perf_counter_ns()
    da = a_h.cuda()
    db = b_h.cuda()
    dc = c_h.cuda()
    ev_s.record()
    dy = compute_eager(da, db, dc)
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
        f"RESULT|exercise=ex01_bandwidth_fusion|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|checksum={chk}"
    )


if __name__ == "__main__":
    main()
