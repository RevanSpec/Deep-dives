#!/usr/bin/env python3
"""LAB-02 EX08 - Mandelbrot Profond 2048^2 (Divergence Warps) & Torture FP64 - Python / PyTorch."""

import time

import numpy as np
import torch

W = 2048
H = 2048
MAX_ITER = 1024
X0, X1 = -0.748, -0.742
Y0, Y1 = 0.098, 0.104


def mandelbrot_torch(w: int, h: int, dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.float32:
        x0 = float(np.float32(X0))
        y0 = float(np.float32(Y0))
        dx = float((np.float32(X1) - np.float32(X0)) / np.float32(w))
        dy = float((np.float32(Y1) - np.float32(Y0)) / np.float32(h))
    else:
        x0, y0 = X0, Y0
        dx = (X1 - X0) / w
        dy = (Y1 - Y0) / h
    cx = torch.arange(w, device="cuda", dtype=dtype) * dx + x0
    cy = torch.arange(h, device="cuda", dtype=dtype) * dy + y0
    cx = cx.unsqueeze(0).expand(h, w).contiguous()
    cy = cy.unsqueeze(1).expand(h, w).contiguous()

    zr = torch.zeros((h, w), device="cuda", dtype=dtype)
    zi = torch.zeros((h, w), device="cuda", dtype=dtype)
    iters = torch.zeros((h, w), device="cuda", dtype=torch.int32)
    active = torch.ones((h, w), device="cuda", dtype=torch.bool)

    for _ in range(MAX_ITER):
        zr2 = zr * zr
        zi2 = zi * zi
        active = active & ((zr2 + zi2) <= 4.0)
        iters.add_(active)
        new_zi = 2.0 * zr * zi + cy
        new_zr = zr2 - zi2 + cx
        zr = torch.where(active, new_zr, zr)
        zi = torch.where(active, new_zi, zi)
    return iters


def main() -> None:
    # Chauffe FP32 & FP64 (petite grille)
    _ = mandelbrot_torch(256, 256, torch.float32)
    _ = mandelbrot_torch(128, 128, torch.float64)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    ev_s.record()
    d_out = mandelbrot_torch(W, H, torch.float32)
    ev_e.record()
    out = d_out.cpu().numpy().astype(np.uint32)
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    # Sonde EXTRA : FP64 (512 x 512)
    ev64_s = torch.cuda.Event(enable_timing=True)
    ev64_e = torch.cuda.Event(enable_timing=True)
    ev64_s.record()
    d_out64 = mandelbrot_torch(512, 512, torch.float64)
    ev64_e.record()
    torch.cuda.synchronize()
    fp64_ms = float(ev64_s.elapsed_time(ev64_e))
    del d_out64
    fp64_slowdown = (fp64_ms * 16.0) / kernel_ms

    o64 = out.astype(np.uint64)
    total_iters = int(o64.sum())
    inside = int((out == MAX_ITER).sum())
    q0 = int(o64[: H // 2, : W // 2].sum())
    q1 = int(o64[: H // 2, W // 2 :].sum())
    q2 = int(o64[H // 2 :, : W // 2].sum())
    giters_s = total_iters / (kernel_ms * 1.0e6)

    print(f"EXTRA|fp64_512_ms={fp64_ms:.3f}|fp64_vs_fp32_slowdown={fp64_slowdown:.2f}")
    print(
        f"RESULT|exercise=ex08_mandelbrot_fp64|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GIters/s|metric_val={giters_s:.3f}|"
        f"checksum=fp:{total_iters}:{inside}:{q0}:{q1}:{q2}"
    )


if __name__ == "__main__":
    main()
