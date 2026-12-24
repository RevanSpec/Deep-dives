#!/usr/bin/env python3
"""LAB-02 EX16 - Angle Mort #4 : Portabilite Multi-GPU (Pipeline HDR 3 passes) - Python / Triton (CUDA NVIDIA-only)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

W = 4096
H = 2048
N = W * H


@triton.jit
def blur_h_kernel(src_ptr, dst_ptr, w, h, BLOCK_C: tl.constexpr):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < w
    row = r * w
    cm2 = tl.maximum(c - 2, 0)
    cm1 = tl.maximum(c - 1, 0)
    cp1 = tl.minimum(c + 1, w - 1)
    cp2 = tl.minimum(c + 2, w - 1)
    val = (
        0.0625 * tl.load(src_ptr + row + cm2, mask=mask, other=0.0)
        + 0.25 * tl.load(src_ptr + row + cm1, mask=mask, other=0.0)
        + 0.375 * tl.load(src_ptr + row + c, mask=mask, other=0.0)
        + 0.25 * tl.load(src_ptr + row + cp1, mask=mask, other=0.0)
        + 0.0625 * tl.load(src_ptr + row + cp2, mask=mask, other=0.0)
    )
    tl.store(dst_ptr + row + c, val, mask=mask)


@triton.jit
def blur_v_kernel(src_ptr, dst_ptr, w, h, BLOCK_C: tl.constexpr):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < w
    rm2 = tl.maximum(r - 2, 0) * w
    rm1 = tl.maximum(r - 1, 0) * w
    rc = r * w
    rp1 = tl.minimum(r + 1, h - 1) * w
    rp2 = tl.minimum(r + 2, h - 1) * w
    val = (
        0.0625 * tl.load(src_ptr + rm2 + c, mask=mask, other=0.0)
        + 0.25 * tl.load(src_ptr + rm1 + c, mask=mask, other=0.0)
        + 0.375 * tl.load(src_ptr + rc + c, mask=mask, other=0.0)
        + 0.25 * tl.load(src_ptr + rp1 + c, mask=mask, other=0.0)
        + 0.0625 * tl.load(src_ptr + rp2 + c, mask=mask, other=0.0)
    )
    tl.store(dst_ptr + rc + c, val, mask=mask)


@triton.jit
def aces_gamma_kernel(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0)
    m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    m = tl.minimum(tl.maximum(m, 0.0), 1.0)
    # pow(m, 1/2.2) = exp(0.45454545 * log(max(m, 1e-12)))
    y = tl.where(m > 0.0, tl.exp(0.45454545 * tl.log(tl.maximum(m, 1.0e-12))), 0.0)
    tl.store(dst_ptr + offs, y, mask=mask)


def build_hdr() -> np.ndarray:
    i = np.arange(N, dtype=np.uint32)
    return ((i * np.uint32(2654435761)) >> np.uint32(20)).astype(np.float32) * np.float32(4.0 / 4096.0)


def main() -> None:
    img_np = build_hdr()
    img_h = torch.from_numpy(img_np)

    bc = 512
    grid_2d = (H, W // bc)
    grid_1d = (N // 1024,)

    # Chauffe JIT Triton
    di = img_h.cuda()
    dt1 = torch.empty_like(di)
    dt2 = torch.empty_like(di)
    blur_h_kernel[grid_2d](di, dt1, W, H, BLOCK_C=bc)
    blur_v_kernel[grid_2d](dt1, dt2, W, H, BLOCK_C=bc)
    aces_gamma_kernel[grid_1d](dt2, dt1, N, BLOCK=1024)
    torch.cuda.synchronize()
    del di, dt1, dt2
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    di = img_h.cuda()
    dt1 = torch.empty_like(di)
    dt2 = torch.empty_like(di)
    ev_s.record()
    blur_h_kernel[grid_2d](di, dt1, W, H, BLOCK_C=bc)
    blur_v_kernel[grid_2d](dt1, dt2, W, H, BLOCK_C=bc)
    aces_gamma_kernel[grid_1d](dt2, dt1, N, BLOCK=1024)
    ev_e.record()
    out = dt1.cpu().numpy().reshape(H, W)
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    flat = out.ravel().astype(np.float64)
    total = float(flat.sum())
    l2 = float(np.sqrt(np.dot(flat, flat)))
    bytes_tot = 3.0 * 2.0 * N * 4.0
    gbs = bytes_tot / (kernel_ms * 1.0e6)

    print(
        f"RESULT|exercise=ex16_am_multi_gpu_portability|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(out[0, 0]):.5f}:{float(out[H // 2, W // 2]):.5f}:{float(out[H - 1, W - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
