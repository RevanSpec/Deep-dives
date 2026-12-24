#!/usr/bin/env python3
"""LAB-02 EX08 - Mandelbrot Profond 2048^2 (Divergence Warps) & Torture FP64 - Python / Triton."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

W = 2048
H = 2048
MAX_ITER = 1024
X0, X1 = -0.748, -0.742
Y0, Y1 = 0.098, 0.104


@triton.jit
def mandelbrot_triton_kernel(
    out_ptr,
    w,
    h,
    x0,
    y0,
    dx,
    dy,
    MAX_ITER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = w * h
    mask = offs < total
    r = offs // w
    c = offs - r * w

    if IS_FP64:
        cx = x0 + c.to(tl.float64) * dx
        cy = y0 + r.to(tl.float64) * dy
        zr = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
        zi = tl.zeros((BLOCK_SIZE,), dtype=tl.float64)
        four = 4.0
    else:
        cx = tl.full((), x0, tl.float32) + c.to(tl.float32) * tl.full((), dx, tl.float32)
        cy = tl.full((), y0, tl.float32) + r.to(tl.float32) * tl.full((), dy, tl.float32)
        zr = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        zi = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        four = tl.full((), 4.0, tl.float32)

    iters = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    active = mask

    # Early-exit par paquets de 16 iterations quand tout le bloc a diverge
    step = 0
    while (step < MAX_ITER) and (tl.max(active.to(tl.int32), axis=0) > 0):
        for _ in range(16):
            zr2 = zr * zr
            zi2 = zi * zi
            active = active & ((zr2 + zi2) <= four)
            iters += active.to(tl.int32)
            new_zi = 2.0 * zr * zi + cy
            new_zr = zr2 - zi2 + cx
            zr = tl.where(active, new_zr, zr)
            zi = tl.where(active, new_zi, zi)
        step += 16

    tl.store(out_ptr + offs, iters, mask=mask)


def main() -> None:
    block = 128
    grid32 = (triton.cdiv(W * H, block),)
    grid64 = (triton.cdiv(512 * 512, block),)

    x0_32 = np.float32(X0)
    y0_32 = np.float32(Y0)
    dx32 = (np.float32(X1) - x0_32) / np.float32(W)
    dy32 = (np.float32(Y1) - y0_32) / np.float32(H)

    dx64 = float((X1 - X0) / 512.0)
    dy64 = float((Y1 - Y0) / 512.0)

    # Chauffe JIT Triton FP32 + FP64
    d_out = torch.empty(W * H, device="cuda", dtype=torch.int32)
    d_out64 = torch.empty(512 * 512, device="cuda", dtype=torch.int32)
    mandelbrot_triton_kernel[grid32](
        d_out, W, H, float(x0_32), float(y0_32), float(dx32), float(dy32), MAX_ITER=MAX_ITER, BLOCK_SIZE=block, IS_FP64=False, num_warps=4
    )
    mandelbrot_triton_kernel[grid64](
        d_out64, 512, 512, float(X0), float(Y0), dx64, dy64, MAX_ITER=MAX_ITER, BLOCK_SIZE=block, IS_FP64=True, num_warps=4
    )
    torch.cuda.synchronize()
    del d_out
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    d_out = torch.empty(W * H, device="cuda", dtype=torch.int32)
    ev_s.record()
    mandelbrot_triton_kernel[grid32](
        d_out, W, H, float(x0_32), float(y0_32), float(dx32), float(dy32), MAX_ITER=MAX_ITER, BLOCK_SIZE=block, IS_FP64=False, num_warps=4
    )
    ev_e.record()
    out = d_out.cpu().numpy().reshape(H, W).astype(np.uint32)
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    # Sonde EXTRA : FP64 (512 x 512)
    ev64_s = torch.cuda.Event(enable_timing=True)
    ev64_e = torch.cuda.Event(enable_timing=True)
    ev64_s.record()
    mandelbrot_triton_kernel[grid64](
        d_out64, 512, 512, float(X0), float(Y0), dx64, dy64, MAX_ITER=MAX_ITER, BLOCK_SIZE=block, IS_FP64=True, num_warps=4
    )
    ev64_e.record()
    torch.cuda.synchronize()
    fp64_ms = float(ev64_s.elapsed_time(ev64_e))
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
        f"RESULT|exercise=ex08_mandelbrot_fp64|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GIters/s|metric_val={giters_s:.3f}|"
        f"checksum=fp:{total_iters}:{inside}:{q0}:{q1}:{q2}"
    )


if __name__ == "__main__":
    main()
