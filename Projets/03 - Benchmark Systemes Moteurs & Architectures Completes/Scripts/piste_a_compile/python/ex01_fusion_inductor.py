#!/usr/bin/env python3
"""
LAB-03 Piste A — EX01 : Fusion Automatique torch.compile (Inductor) vs Kernels Manuels.
Modes : eager | compile_default | compile_reduce_overhead | compile_max_autotune | triton

Pipeline 8 ops (M=8192, D=4096, FP32 + sondes FP16 et tail impair 8193x4097) :
  1. RMSNorm(x, gamma, eps=1e-6)
  2. RoPE sur paires (2k, 2k+1) (element D-1 inchange si D impair)
  3. SiLU(p)
  4. SwiGLU : silu(p) * u
  5. Ajout residuel : + r
  6. Clamping de stabilite : clamp(-25.0, +25.0)
  7. Normalisation quadratique de sortie (RMS sur la derniere dimension, eps=1e-6)
"""

from __future__ import annotations

import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

BATCH = 4
SEQ = 2048
M = BATCH * SEQ  # 8192
D = 4096
EPS = 1e-6

ODD_M = 8193
ODD_D = 4097
ODD_SEQ = 2049


def build_inputs_np(m: int, d: int, seq: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(m * d, dtype=np.uint32)
    rows = np.arange(m, dtype=np.int32)
    row_scale = np.ones(m, dtype=np.float32)
    row_scale[rows % 97 == 0] = 10.0  # Excursion large [-25, +25]
    row_scale[rows % 64 == 0] = 1e-4  # Quasi-zero (teste eps)

    x = ((((idx * np.uint32(2654435761)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.02)).reshape(m, d)
    x *= row_scale[:, None]
    u = ((((idx * np.uint32(2246822519)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.02)).reshape(m, d)
    r = ((((idx * np.uint32(3266489917)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.015)).reshape(m, d)

    d_idx = np.arange(d, dtype=np.uint32)
    gamma = (0.75 + ((d_idx * np.uint32(17)) & np.uint32(63)).astype(np.float32) * np.float32(0.01)).astype(np.float32)

    half_d = d // 2
    k = np.arange(half_d, dtype=np.float64)
    inv_freq = np.power(10000.0, -(2.0 * k) / float(d))
    pos = np.arange(seq, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    cos_tab = np.cos(ang).astype(np.float32)
    sin_tab = np.sin(ang).astype(np.float32)
    return x, u, r, gamma, cos_tab, sin_tab


def pipeline_torch(
    x: torch.Tensor,
    u: torch.Tensor,
    r: torch.Tensor,
    gamma: torch.Tensor,
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    pos_idx: torch.Tensor,
) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    inv_rms1 = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    nx = xf * inv_rms1 * gamma.float()

    d = x.shape[-1]
    half_d = d // 2
    even_d = half_d * 2
    cos_p = cos_tab.index_select(0, pos_idx).float()
    sin_p = sin_tab.index_select(0, pos_idx).float()

    nx_pairs = nx[:, :even_d].reshape(-1, half_d, 2)
    nx0 = nx_pairs[..., 0]
    nx1 = nx_pairs[..., 1]
    r0 = nx0 * cos_p - nx1 * sin_p
    r1 = nx0 * sin_p + nx1 * cos_p
    rot = torch.stack((r0, r1), dim=-1).reshape(-1, even_d)
    if even_d < d:
        rot = torch.cat((rot, nx[:, even_d:]), dim=-1)

    z = F.silu(rot) * u.float() + r.float()
    c = torch.clamp(z, -25.0, 25.0)
    inv_rms2 = torch.rsqrt(c.pow(2).mean(dim=-1, keepdim=True) + EPS)
    y = c * inv_rms2
    return y.to(orig_dtype)


@triton.jit
def ex01_fused_kernel(
    x_ptr,
    u_ptr,
    r_ptr,
    g_ptr,
    cos_ptr,
    sin_ptr,
    y_ptr,
    seq_len,
    D_VAL: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * D_VAL
    pos = row % seq_len
    rope_base = pos * HALF_D

    offs_k = tl.arange(0, BLOCK_HALF)
    mask_k = offs_k < HALF_D
    d0 = offs_k * 2
    d1 = d0 + 1

    x0 = tl.load(x_ptr + base + d0, mask=mask_k, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base + d1, mask=mask_k, other=0.0).to(tl.float32)
    ss1 = tl.sum(x0 * x0 + x1 * x1, axis=0)

    has_tail: tl.constexpr = (D_VAL % 2) == 1
    if has_tail:
        xt = tl.load(x_ptr + base + (D_VAL - 1)).to(tl.float32)
        ss1 = ss1 + xt * xt

    inv_rms1 = tl.rsqrt(ss1 * (1.0 / D_VAL) + 1e-6)

    g0 = tl.load(g_ptr + d0, mask=mask_k, other=0.0).to(tl.float32)
    g1 = tl.load(g_ptr + d1, mask=mask_k, other=0.0).to(tl.float32)
    nx0 = x0 * inv_rms1 * g0
    nx1 = x1 * inv_rms1 * g1

    cs = tl.load(cos_ptr + rope_base + offs_k, mask=mask_k, other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + rope_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    p0 = nx0 * cs - nx1 * sn
    p1 = nx0 * sn + nx1 * cs

    u0 = tl.load(u_ptr + base + d0, mask=mask_k, other=0.0).to(tl.float32)
    u1 = tl.load(u_ptr + base + d1, mask=mask_k, other=0.0).to(tl.float32)
    r0 = tl.load(r_ptr + base + d0, mask=mask_k, other=0.0).to(tl.float32)
    r1 = tl.load(r_ptr + base + d1, mask=mask_k, other=0.0).to(tl.float32)

    s0 = p0 * tl.sigmoid(p0)
    s1 = p1 * tl.sigmoid(p1)
    c0 = tl.minimum(tl.maximum(s0 * u0 + r0, -25.0), 25.0)
    c1 = tl.minimum(tl.maximum(s1 * u1 + r1, -25.0), 25.0)
    c0 = tl.where(mask_k, c0, 0.0)
    c1 = tl.where(mask_k, c1, 0.0)
    ss2 = tl.sum(c0 * c0 + c1 * c1, axis=0)

    if has_tail:
        gt = tl.load(g_ptr + (D_VAL - 1)).to(tl.float32)
        ut = tl.load(u_ptr + base + (D_VAL - 1)).to(tl.float32)
        rt = tl.load(r_ptr + base + (D_VAL - 1)).to(tl.float32)
        pt = xt * inv_rms1 * gt
        st = pt * tl.sigmoid(pt)
        ct = tl.minimum(tl.maximum(st * ut + rt, -25.0), 25.0)
        ss2 = ss2 + ct * ct

    inv_rms2 = tl.rsqrt(ss2 * (1.0 / D_VAL) + 1e-6)
    tl.store(y_ptr + base + d0, c0 * inv_rms2, mask=mask_k)
    tl.store(y_ptr + base + d1, c1 * inv_rms2, mask=mask_k)
    if has_tail:
        tl.store(y_ptr + base + (D_VAL - 1), ct * inv_rms2)


def run_triton(x, u, r, gamma, cos_tab, sin_tab, seq_len):
    m, d = x.shape
    half_d = d // 2
    block_half = triton.next_power_of_2(half_d)
    y = torch.empty_like(x)
    ex01_fused_kernel[(m,)](
        x, u, r, gamma, cos_tab, sin_tab, y, seq_len,
        D_VAL=d, HALF_D=half_d, BLOCK_HALF=block_half,
        num_warps=8,
    )
    return y


def make_runner(mode: str):
    if mode == "eager":
        return lambda x, u, r, g, c, s, pidx, seq: pipeline_torch(x, u, r, g, c, s, pidx)
    if mode == "triton":
        return lambda x, u, r, g, c, s, pidx, seq: run_triton(x, u, r, g, c, s, seq)
    compile_map = {
        "compile_default": "default",
        "compile_reduce_overhead": "reduce-overhead",
        "compile_max_autotune": "max-autotune",
    }
    cmode = compile_map[mode]
    compiled = torch.compile(pipeline_torch, mode=cmode)
    return lambda x, u, r, g, c, s, pidx, seq: compiled(x, u, r, g, c, s, pidx)


def time_cuda_fn(fn, iters: int = 10) -> tuple[float, torch.Tensor]:
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    ev_s.record()
    out = None
    for _ in range(iters):
        out = fn()
    ev_e.record()
    torch.cuda.synchronize()
    return ev_s.elapsed_time(ev_e) / float(iters), out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["eager", "compile_default", "compile_reduce_overhead", "compile_max_autotune", "triton"],
        default="eager",
    )
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--skip-probes", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda")
    x_np, u_np, r_np, g_np, c_np, s_np = build_inputs_np(M, D, SEQ)
    pos_np = (np.arange(M, dtype=np.int64) % SEQ)

    x_d = torch.from_numpy(x_np).to(device)
    u_d = torch.from_numpy(u_np).to(device)
    r_d = torch.from_numpy(r_np).to(device)
    g_d = torch.from_numpy(g_np).to(device)
    c_d = torch.from_numpy(c_np).to(device)
    s_d = torch.from_numpy(s_np).to(device)
    p_d = torch.from_numpy(pos_np).to(device)

    runner = make_runner(args.mode)

    # 1. Mesure compilation a froid (1er appel)
    torch.cuda.synchronize()
    t_cold = time.perf_counter()
    _ = runner(x_d, u_d, r_d, g_d, c_d, s_d, p_d, SEQ)
    torch.cuda.synchronize()
    cold_compile_s = time.perf_counter() - t_cold

    # Warmup supplementaire
    for _ in range(3):
        _ = runner(x_d, u_d, r_d, g_d, c_d, s_d, p_d, SEQ)
    torch.cuda.synchronize()

    # 2. Mesure VRAM pic sur l'execution principale
    torch.cuda.reset_peak_memory_stats(device)
    y_vram = runner(x_d, u_d, r_d, g_d, c_d, s_d, p_d, SEQ)
    torch.cuda.synchronize()
    vram_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    del y_vram

    # 3. Mesure warm kernel (CUDA Events) + E2E (H2D + kernel + D2H)
    warm_kernel_ms, y_out = time_cuda_fn(lambda: runner(x_d, u_d, r_d, g_d, c_d, s_d, p_d, SEQ), iters=args.iters)

    torch.cuda.synchronize()
    t_e2e = time.perf_counter()
    x_e = torch.from_numpy(x_np).to(device)
    u_e = torch.from_numpy(u_np).to(device)
    r_e = torch.from_numpy(r_np).to(device)
    g_e = torch.from_numpy(g_np).to(device)
    c_e = torch.from_numpy(c_np).to(device)
    s_e = torch.from_numpy(s_np).to(device)
    y_e = runner(x_e, u_e, r_e, g_e, c_e, s_e, p_d, SEQ)
    y_host = y_e.cpu().numpy()
    e2e_ms = (time.perf_counter() - t_e2e) * 1000.0
    del x_e, u_e, r_e, g_e, c_e, s_e, y_e

    y64 = y_host.astype(np.float64)
    l2 = float(np.sqrt(np.sum(y64 * y64)))
    s_tot = float(np.sum(y64))

    bytes_eff = (4.0 * M * D + D + 2.0 * SEQ * (D // 2)) * 4.0
    gbs = bytes_eff / (warm_kernel_ms * 1e6)

    # 4. Sondes secondaires : FP16 + tail impair (8193 x 4097)
    fp16_ms = 0.0
    fp16_gbs = 0.0
    fp16_l2 = 0.0
    odd_ms = 0.0
    odd_l2 = 0.0

    if not args.skip_probes:
        # Sonde FP16
        runner_fp16 = make_runner(args.mode)
        x16, u16, r16 = x_d.half(), u_d.half(), r_d.half()
        g16, c16, s16 = g_d.half(), c_d.half(), s_d.half()
        for _ in range(3):
            _ = runner_fp16(x16, u16, r16, g16, c16, s16, p_d, SEQ)
        fp16_ms, y16 = time_cuda_fn(lambda: runner_fp16(x16, u16, r16, g16, c16, s16, p_d, SEQ), iters=args.iters)
        y16_h = y16.float().cpu().numpy().astype(np.float64)
        fp16_l2 = float(np.sqrt(np.sum(y16_h * y16_h)))
        bytes_fp16 = (4.0 * M * D + D + 2.0 * SEQ * (D // 2)) * 2.0
        fp16_gbs = bytes_fp16 / (fp16_ms * 1e6)
        del x16, u16, r16, g16, c16, s16, y16

        # Sonde dimensions impaires (8193 x 4097)
        ox, ou, or_, og, oc, os_ = build_inputs_np(ODD_M, ODD_D, ODD_SEQ)
        op_d = torch.from_numpy(np.arange(ODD_M, dtype=np.int64) % ODD_SEQ).to(device)
        ox_d = torch.from_numpy(ox).to(device)
        ou_d = torch.from_numpy(ou).to(device)
        or_d = torch.from_numpy(or_).to(device)
        og_d = torch.from_numpy(og).to(device)
        oc_d = torch.from_numpy(oc).to(device)
        os_d = torch.from_numpy(os_).to(device)
        runner_odd = make_runner(args.mode)
        for _ in range(3):
            _ = runner_odd(ox_d, ou_d, or_d, og_d, oc_d, os_d, op_d, ODD_SEQ)
        odd_ms, yodd = time_cuda_fn(lambda: runner_odd(ox_d, ou_d, or_d, og_d, oc_d, os_d, op_d, ODD_SEQ), iters=args.iters)
        yodd_h = yodd.cpu().numpy().astype(np.float64)
        odd_l2 = float(np.sqrt(np.sum(yodd_h * yodd_h)))

    lang_name = f"torch_{args.mode}" if args.mode != "triton" else "python_triton"
    print(
        f"EXTRA|cold_compile_s={cold_compile_s:.4f}|fp16_ms={fp16_ms:.4f}|fp16_gbs={fp16_gbs:.2f}"
        f"|fp16_l2={fp16_l2:.4f}|odd_ms={odd_ms:.4f}|odd_l2={odd_l2:.4f}"
    )
    print(
        f"RESULT|exercise=ex01_fusion_inductor|lang={lang_name}"
        f"|kernel_ms={warm_kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|vram_mb={vram_peak_mb:.2f}"
        f"|metric_name=GB/s|metric_val={gbs:.3f}"
        f"|checksum=fp:{l2:.4f}:{s_tot:.4f}:{y_host[0, 0]:.5f}:{y_host[64, 1]:.5f}:{y_host[97, 2048]:.5f}:{y_host[M - 1, D - 1]:.5f}:{odd_l2:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
