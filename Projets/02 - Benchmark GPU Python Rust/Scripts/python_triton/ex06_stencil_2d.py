#!/usr/bin/env python3
"""LAB-02 EX06 - Pochoir 2D 9-Points (2050 x 2050, 40 pas) - Python / Triton (coalesce vs strided)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

H = 2050
W = 2050
STEPS = 40


@triton.jit
def stencil_coalesced_kernel(src_ptr, dst_ptr, h, w, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(axis=0)
    pid_c = tl.program_id(axis=1)
    r = 1 + pid_r * BLOCK_R + tl.arange(0, BLOCK_R)[:, None]
    c = 1 + pid_c * BLOCK_C + tl.arange(0, BLOCK_C)[None, :]
    mask = (r < h - 1) & (c < w - 1)

    c0 = r * w + c
    up = (r - 1) * w + c
    dn = (r + 1) * w + c

    center = tl.load(src_ptr + c0, mask=mask, other=0.0)
    n = tl.load(src_ptr + up, mask=mask, other=0.0)
    s = tl.load(src_ptr + dn, mask=mask, other=0.0)
    west = tl.load(src_ptr + c0 - 1, mask=mask, other=0.0)
    east = tl.load(src_ptr + c0 + 1, mask=mask, other=0.0)
    nw = tl.load(src_ptr + up - 1, mask=mask, other=0.0)
    ne = tl.load(src_ptr + up + 1, mask=mask, other=0.0)
    sw = tl.load(src_ptr + dn - 1, mask=mask, other=0.0)
    se = tl.load(src_ptr + dn + 1, mask=mask, other=0.0)

    out = 0.50 * center + 0.10 * (n + s + west + east) + 0.025 * (nw + ne + sw + se)
    tl.store(dst_ptr + c0, out, mask=mask)


@triton.jit
def stencil_strided_kernel(src_ptr, dst_ptr, h, w, BLOCK_R: tl.constexpr):
    # Acces colonnes non-coalesces (1 colonne par programme, vecteur 1D sur les lignes -> stride = W)
    pid_r = tl.program_id(axis=0)
    c = 1 + tl.program_id(axis=1)
    r = 1 + pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    mask = (r < h - 1) & (c < w - 1)

    c0 = r * w + c
    up = (r - 1) * w + c
    dn = (r + 1) * w + c

    center = tl.load(src_ptr + c0, mask=mask, other=0.0)
    n = tl.load(src_ptr + up, mask=mask, other=0.0)
    s = tl.load(src_ptr + dn, mask=mask, other=0.0)
    west = tl.load(src_ptr + c0 - 1, mask=mask, other=0.0)
    east = tl.load(src_ptr + c0 + 1, mask=mask, other=0.0)
    nw = tl.load(src_ptr + up - 1, mask=mask, other=0.0)
    ne = tl.load(src_ptr + up + 1, mask=mask, other=0.0)
    sw = tl.load(src_ptr + dn - 1, mask=mask, other=0.0)
    se = tl.load(src_ptr + dn + 1, mask=mask, other=0.0)

    out = 0.50 * center + 0.10 * (n + s + west + east) + 0.025 * (nw + ne + sw + se)
    tl.store(dst_ptr + c0, out, mask=mask)


def build_grid() -> np.ndarray:
    idx = np.arange(H * W, dtype=np.uint32).reshape(H, W)
    g = ((idx * np.uint32(2654435761)) >> np.uint32(16)).astype(np.float32) * np.float32(1.0 / 65536.0)
    g[960:1090, 960:1090] += np.float32(100.0)
    g[0, :] = np.float32(50.0)
    g[1:, 0] = np.float32(25.0)
    g[H - 1, 1:] = np.float32(0.0)
    g[1 : H - 1, W - 1] = np.float32(0.0)
    return np.ascontiguousarray(g, dtype=np.float32)


def main() -> None:
    init_np = build_grid()
    init_h = torch.from_numpy(init_np)

    br, bc = 8, 128
    grid_c = (triton.cdiv(H - 2, br), triton.cdiv(W - 2, bc))
    grid_s = (triton.cdiv(H - 2, 128), W - 2)

    # Chauffe JIT Triton
    da = init_h.cuda()
    db = da.clone()
    stencil_coalesced_kernel[grid_c](da, db, H, W, BLOCK_R=br, BLOCK_C=bc, num_warps=4)
    stencil_strided_kernel[grid_s](db, da, H, W, BLOCK_R=128, num_warps=4)
    torch.cuda.synchronize()
    del da, db
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    da = init_h.cuda()
    db = da.clone()
    ev_s.record()
    for step in range(STEPS):
        if step % 2 == 0:
            stencil_coalesced_kernel[grid_c](da, db, H, W, BLOCK_R=br, BLOCK_C=bc, num_warps=4)
        else:
            stencil_coalesced_kernel[grid_c](db, da, H, W, BLOCK_R=br, BLOCK_C=bc, num_warps=4)
    ev_e.record()
    res = da.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    # Sonde EXTRA : 10 pas coalesces vs 10 pas strided
    ev_c0 = torch.cuda.Event(enable_timing=True)
    ev_c1 = torch.cuda.Event(enable_timing=True)
    ev_s0 = torch.cuda.Event(enable_timing=True)
    ev_s1 = torch.cuda.Event(enable_timing=True)

    ev_c0.record()
    for step in range(10):
        if step % 2 == 0:
            stencil_coalesced_kernel[grid_c](da, db, H, W, BLOCK_R=br, BLOCK_C=bc, num_warps=4)
        else:
            stencil_coalesced_kernel[grid_c](db, da, H, W, BLOCK_R=br, BLOCK_C=bc, num_warps=4)
    ev_c1.record()

    ev_s0.record()
    for step in range(10):
        if step % 2 == 0:
            stencil_strided_kernel[grid_s](da, db, H, W, BLOCK_R=128, num_warps=4)
        else:
            stencil_strided_kernel[grid_s](db, da, H, W, BLOCK_R=128, num_warps=4)
    ev_s1.record()
    torch.cuda.synchronize()

    coal_ms = float(ev_c0.elapsed_time(ev_c1))
    strided_ms = float(ev_s0.elapsed_time(ev_s1))

    flat = res.ravel().astype(np.float64)
    total = float(flat.sum())
    l2 = float(np.sqrt(np.dot(flat, flat)))
    bytes_tot = STEPS * 2.0 * (H - 2) * (W - 2) * 4.0
    gbs = bytes_tot / (kernel_ms * 1.0e6)

    print(f"EXTRA|coalesced_10_ms={coal_ms:.3f}|strided_10_ms={strided_ms:.3f}|penalty_x={strided_ms / coal_ms:.2f}")
    print(
        f"RESULT|exercise=ex06_stencil_2d|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{total:.4f}:{l2:.4f}:{float(res[1, 1]):.5f}:{float(res[1024, 1024]):.5f}:{float(res[2048, 2048]):.5f}"
    )


if __name__ == "__main__":
    main()
