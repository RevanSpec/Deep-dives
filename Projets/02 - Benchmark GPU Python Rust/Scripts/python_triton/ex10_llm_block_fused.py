#!/usr/bin/env python3
"""LAB-02 EX10 - Bloc LLM Fusionne (RMSNorm + RoPE + SwiGLU, 8192 x 4096) - Python / Triton (1 passe SRAM)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

BATCH = 4
SEQ = 2048
M = BATCH * SEQ
D = 4096
HALF_D = D // 2


@triton.jit
def llm_block_fused_kernel(
    x_ptr,
    u_ptr,
    g_ptr,
    cos_ptr,
    sin_ptr,
    y_ptr,
    seq_len,
    HALF_D: tl.constexpr,
):
    t = tl.program_id(0)
    k = tl.arange(0, HALF_D)
    d0 = 2 * k
    d1 = d0 + 1
    row_base = t * (2 * HALF_D)

    x0 = tl.load(x_ptr + row_base + d0)
    x1 = tl.load(x_ptr + row_base + d1)

    ss = tl.sum(x0 * x0 + x1 * x1, axis=0)
    inv_rms = tl.rsqrt(ss * (1.0 / (2.0 * HALF_D)) + 1.0e-6)

    g0 = tl.load(g_ptr + d0)
    g1 = tl.load(g_ptr + d1)
    nx0 = x0 * inv_rms * g0
    nx1 = x1 * inv_rms * g1

    pos = t % seq_len
    rope_base = pos * HALF_D
    cs = tl.load(cos_ptr + rope_base + k)
    sn = tl.load(sin_ptr + rope_base + k)
    r0 = nx0 * cs - nx1 * sn
    r1 = nx0 * sn + nx1 * cs

    u0 = tl.load(u_ptr + row_base + d0)
    u1 = tl.load(u_ptr + row_base + d1)
    y0 = (r0 / (1.0 + tl.exp(-r0))) * u0
    y1 = (r1 / (1.0 + tl.exp(-r1))) * u1

    tl.store(y_ptr + row_base + d0, y0)
    tl.store(y_ptr + row_base + d1, y1)


def build_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(M * D, dtype=np.uint32)
    x = (((idx * np.uint32(2654435761)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.02)
    u = (((idx * np.uint32(2246822519)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.02)
    x = x.reshape(M, D)
    u = u.reshape(M, D)
    rows = np.arange(M)
    row_scale = np.ones((M, 1), dtype=np.float32)
    row_scale[rows % 97 == 0] = np.float32(10.0)
    row_scale[rows % 64 == 0] = np.float32(1.0e-4)
    x *= row_scale

    d_idx = np.arange(D, dtype=np.uint32)
    gamma = (np.float32(0.75) + ((d_idx * np.uint32(17)) & np.uint32(63)).astype(np.float32) * np.float32(0.01)).astype(np.float32)

    k = np.arange(HALF_D, dtype=np.float64)
    inv_freq = np.power(10000.0, -(2.0 * k) / float(D))
    pos = np.arange(SEQ, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    cos_tab = np.cos(ang).astype(np.float32)
    sin_tab = np.sin(ang).astype(np.float32)
    return np.ascontiguousarray(x), np.ascontiguousarray(u), gamma, cos_tab, sin_tab


def main() -> None:
    x_np, u_np, g_np, c_np, s_np = build_inputs()
    xh, uh, gh, ch, sh = map(torch.from_numpy, (x_np, u_np, g_np, c_np, s_np))

    # Chauffe JIT Triton
    dx, du, dg, dc, ds = xh.cuda(), uh.cuda(), gh.cuda(), ch.cuda(), sh.cuda()
    dy = torch.empty_like(dx)
    llm_block_fused_kernel[(M,)](dx, du, dg, dc, ds, dy, SEQ, HALF_D=HALF_D, num_warps=8)
    torch.cuda.synchronize()
    del dx, du, dg, dc, ds, dy
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    dx, du, dg, dc, ds = xh.cuda(), uh.cuda(), gh.cuda(), ch.cuda(), sh.cuda()
    dy = torch.empty_like(dx)
    ev_s.record()
    llm_block_fused_kernel[(M,)](dx, du, dg, dc, ds, dy, SEQ, HALF_D=HALF_D, num_warps=8)
    ev_e.record()
    y = dy.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    flat = y.ravel().astype(np.float64)
    total = float(flat.sum())
    l2 = float(np.sqrt(np.dot(flat, flat)))
    bytes_tot = (3.0 * M * D + 2.0 * SEQ * HALF_D) * 4.0
    gbs = bytes_tot / (kernel_ms * 1.0e6)

    print(
        f"RESULT|exercise=ex10_llm_block_fused|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(y[0, 0]):.5f}:{float(y[64, 1]):.5f}:{float(y[97, 2048]):.5f}:{float(y[M - 1, D - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
