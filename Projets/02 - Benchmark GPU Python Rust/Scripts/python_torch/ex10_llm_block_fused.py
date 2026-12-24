#!/usr/bin/env python3
"""LAB-02 EX10 - Bloc LLM Fusionne (RMSNorm + RoPE + SwiGLU, 8192 x 4096) - Python / PyTorch eager."""

import time

import numpy as np
import torch
import torch.nn.functional as F

BATCH = 4
SEQ = 2048
M = BATCH * SEQ
D = 4096
HALF_D = D // 2
EPS = 1.0e-6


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


def run_llm_eager(x, u, gamma, cos_tab, sin_tab):
    # RMSNorm
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
    nx = (x * inv_rms) * gamma
    # RoPE par paires (2k, 2k+1) sur (BATCH, SEQ, HALF_D, 2)
    nx_p = nx.view(BATCH, SEQ, HALF_D, 2)
    x0 = nx_p[..., 0]
    x1 = nx_p[..., 1]
    cs = cos_tab.unsqueeze(0)
    sn = sin_tab.unsqueeze(0)
    r0 = x0 * cs - x1 * sn
    r1 = x0 * sn + x1 * cs
    r = torch.stack((r0, r1), dim=-1).view(M, D)
    # SwiGLU
    return F.silu(r) * u


def main() -> None:
    x_np, u_np, g_np, c_np, s_np = build_inputs()
    xh, uh, gh, ch, sh = map(torch.from_numpy, (x_np, u_np, g_np, c_np, s_np))

    # Chauffe
    dx, du, dg, dc, ds = xh.cuda(), uh.cuda(), gh.cuda(), ch.cuda(), sh.cuda()
    _ = run_llm_eager(dx, du, dg, dc, ds)
    torch.cuda.synchronize()
    del dx, du, dg, dc, ds
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    dx, du, dg, dc, ds = xh.cuda(), uh.cuda(), gh.cuda(), ch.cuda(), sh.cuda()
    ev_s.record()
    dy = run_llm_eager(dx, du, dg, dc, ds)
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
        f"RESULT|exercise=ex10_llm_block_fused|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(y[0, 0]):.5f}:{float(y[64, 1]):.5f}:{float(y[97, 2048]):.5f}:{float(y[M - 1, D - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
