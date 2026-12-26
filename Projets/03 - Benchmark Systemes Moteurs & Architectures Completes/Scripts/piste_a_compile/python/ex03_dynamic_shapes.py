#!/usr/bin/env python3
"""
LAB-03 Piste A — EX03 : Formes Dynamiques, Graph Breaks & Tempete de Recompilations.
Modes : eager | compile_static | compile_dynamic | triton

Flux deterministe de 64 requetes consecutives :
  - batch_size B in {1, 2, 3, 4, 6, 8}, seq_len L in [17, 2048] (incluant premiers / non-multiples)
  - LayerNorm -> routage conditionnel dependant des donnees (scalar.item() + filtrage nonzero)
  - FFN SwiGLU (Expert A ou B selon le routage) sur les K tokens actifs + scatter residuel
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

NUM_REQS = 64
D = 512
D_FF = 1024
EPS = 1e-5
BATCHES = [1, 2, 3, 4, 6, 8]
FIXED_L = [17, 63, 127, 257, 509, 1021, 1531, 2048, 37, 193, 769, 1409]


def make_schedule() -> list[tuple[int, int]]:
    sched: list[tuple[int, int]] = []
    state = 0x9E3779B9
    for r in range(NUM_REQS):
        b = BATCHES[r % len(BATCHES)]
        if r < len(FIXED_L):
            l_val = FIXED_L[r]
        else:
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            l_val = 17 + (state % (2048 - 17 + 1))
        sched.append((b, l_val))
    return sched


def gen_matrix_np(rows: int, cols: int, mul: int, scale: float) -> np.ndarray:
    idx = np.arange(rows * cols, dtype=np.uint32)
    arr = (((idx * np.uint32(mul)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(scale)
    return arr.reshape(rows, cols)


def gen_request_np(req_idx: int, t_len: int) -> np.ndarray:
    idx = np.arange(t_len * D, dtype=np.uint32)
    seed_off = np.uint32(req_idx * 1009 + 17)
    arr = ((((idx + seed_off) * np.uint32(2654435761)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.02)
    x = arr.reshape(t_len, D)
    rows = np.arange(t_len, dtype=np.int32)
    sign_row = np.where(((rows + req_idx) & 1) == 0, np.float32(0.35), np.float32(-0.35))
    sign_req = np.float32(0.20) if (req_idx & 1) == 0 else np.float32(-0.20)
    x[:, 0] += sign_row + sign_req
    x[:, 1] += sign_row * np.float32(0.5)
    return x


def block_torch(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    wga: torch.Tensor,
    wua: torch.Tensor,
    wda: torch.Tensor,
    wgb: torch.Tensor,
    wub: torch.Tensor,
    wdb: torch.Tensor,
) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
    h = (x - mean) * torch.rsqrt(var + EPS) * gamma + beta

    # Branchement conditionnel dependant des donnees (provoque un graph break + forme dynamique K)
    route_score = h[:, 0].mean().item()
    active_idx = torch.nonzero((h[:, 0] + h[:, 1]) > 0.0, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return x.clone()

    h_act = h.index_select(0, active_idx)
    if route_score > 0.0:
        ff = (F.silu(h_act @ wga) * (h_act @ wua)) @ wda
    else:
        ff = (F.silu(h_act @ wgb) * (h_act @ wub)) @ wdb

    out = x.clone()
    out.index_add_(0, active_idx, ff)
    return out


@triton.jit
def layernorm_kernel(x_ptr, g_ptr, b_ptr, h_ptr, D_VAL: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D_VAL
    base = row * D_VAL
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / D_VAL
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D_VAL
    inv_std = tl.rsqrt(var + 1e-5)
    g = tl.load(g_ptr + offs, mask=mask, other=1.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    h = diff * inv_std * g + b
    tl.store(h_ptr + base + offs, h, mask=mask)


@triton.jit
def swiglu_elem_kernel(g_ptr, u_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    g = tl.load(g_ptr + offs, mask=mask, other=0.0)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0)
    y = g * tl.sigmoid(g) * u
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def scatter_add_rows_kernel(out_ptr, idx_ptr, ff_ptr, D_VAL: tl.constexpr, BLOCK_D: tl.constexpr):
    k = tl.program_id(0)
    dst_row = tl.load(idx_ptr + k)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D_VAL
    src_val = tl.load(ff_ptr + k * D_VAL + offs, mask=mask, other=0.0)
    cur_val = tl.load(out_ptr + dst_row * D_VAL + offs, mask=mask, other=0.0)
    tl.store(out_ptr + dst_row * D_VAL + offs, cur_val + src_val, mask=mask)


def block_triton(
    x: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    wga: torch.Tensor,
    wua: torch.Tensor,
    wda: torch.Tensor,
    wgb: torch.Tensor,
    wub: torch.Tensor,
    wdb: torch.Tensor,
) -> torch.Tensor:
    t_len = x.shape[0]
    h = torch.empty_like(x)
    layernorm_kernel[(t_len,)](x, gamma, beta, h, D_VAL=D, BLOCK_D=512, num_warps=4)

    route_score = h[:, 0].mean().item()
    active_idx = torch.nonzero((h[:, 0] + h[:, 1]) > 0.0, as_tuple=False).squeeze(-1)
    k_cnt = int(active_idx.numel())
    out = x.clone()
    if k_cnt == 0:
        return out

    h_act = h.index_select(0, active_idx)
    if route_score > 0.0:
        g_mat = torch.mm(h_act, wga)
        u_mat = torch.mm(h_act, wua)
        w_down = wda
    else:
        g_mat = torch.mm(h_act, wgb)
        u_mat = torch.mm(h_act, wub)
        w_down = wdb

    n_elems = k_cnt * D_FF
    mid = torch.empty_like(g_mat)
    swiglu_elem_kernel[(triton.cdiv(n_elems, 256),)](g_mat, u_mat, mid, n_elems, BLOCK=256)
    ff = torch.mm(mid, w_down)
    scatter_add_rows_kernel[(k_cnt,)](out, active_idx, ff, D_VAL=D, BLOCK_D=512, num_warps=4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["eager", "compile_static", "compile_dynamic", "triton"],
        default="eager",
    )
    args = ap.parse_args()

    device = torch.device("cuda")
    sched = make_schedule()

    d_idx = np.arange(D, dtype=np.uint32)
    gamma = torch.from_numpy((0.8 + ((d_idx * np.uint32(13)) & np.uint32(31)).astype(np.float32) * np.float32(0.01)).astype(np.float32)).to(device)
    beta = torch.from_numpy(((((d_idx * np.uint32(7)) & np.uint32(31)).astype(np.int32) - 16).astype(np.float32) * np.float32(0.005)).astype(np.float32)).to(device)

    wga = torch.from_numpy(gen_matrix_np(D, D_FF, 2246822519, 0.0008)).to(device)
    wua = torch.from_numpy(gen_matrix_np(D, D_FF, 3266489917, 0.0008)).to(device)
    wda = torch.from_numpy(gen_matrix_np(D_FF, D, 668265263, 0.0008)).to(device)
    wgb = torch.from_numpy(gen_matrix_np(D, D_FF, 374761393, 0.0008)).to(device)
    wub = torch.from_numpy(gen_matrix_np(D, D_FF, 1597334677, 0.0008)).to(device)
    wdb = torch.from_numpy(gen_matrix_np(D_FF, D, 2869860233, 0.0008)).to(device)

    reqs = [torch.from_numpy(gen_request_np(r, b * l_val)).to(device) for r, (b, l_val) in enumerate(sched)]

    recompiles = 0
    graph_breaks = 0

    if args.mode == "eager":
        fn = block_torch
        # Chauffe contexte CUDA / cuBLAS (identique a Triton et Rust CUDA)
        _ = fn(reqs[0], gamma, beta, wga, wua, wda, wgb, wub, wdb)
        _ = fn(reqs[1], gamma, beta, wga, wua, wda, wgb, wub, wdb)
        torch.cuda.synchronize()
    elif args.mode == "triton":
        fn = block_triton
        # Chauffe kernels Triton (0 recompilation ensuite sur les 64 formes)
        _ = fn(reqs[0], gamma, beta, wga, wua, wda, wgb, wub, wdb)
        _ = fn(reqs[1], gamma, beta, wga, wua, wda, wgb, wub, wdb)
        torch.cuda.synchronize()
    elif args.mode == "compile_static":
        torch._dynamo.reset()
        torch._dynamo.config.recompile_limit = 16
        fn = torch.compile(block_torch, dynamic=False)
    else:  # compile_dynamic
        torch._dynamo.reset()
        torch._dynamo.config.recompile_limit = 16
        fn = torch.compile(block_torch, dynamic=True)

    # Execution du flux complet des 64 requetes (mesure incluant recompilations dynamiques!)
    torch.cuda.reset_peak_memory_stats(device)
    latencies_ms: list[float] = []
    sum_l2 = 0.0
    sum_tot = 0.0
    first_val = 0.0
    last_val = 0.0

    torch.cuda.synchronize()
    t_total_start = time.perf_counter()
    for r, x in enumerate(reqs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = fn(x, gamma, beta, wga, wua, wda, wgb, wub, wdb)
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        y64 = y.cpu().numpy().astype(np.float64)
        sum_l2 += float(np.sqrt(np.sum(y64 * y64)))
        sum_tot += float(np.sum(y64))
        if r == 0:
            first_val = float(y64[0, 0])
        if r == NUM_REQS - 1:
            last_val = float(y64[-1, -1])

    total_ms = (time.perf_counter() - t_total_start) * 1000.0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    if args.mode in ("compile_static", "compile_dynamic"):
        try:
            counters = torch._dynamo.utils.counters
            graph_breaks = int(sum(counters.get("graph_break", {}).values()))
            recompiles = int(counters.get("frames", {}).get("ok", 0))
        except Exception:
            pass

    arr_lat = np.array(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr_lat, 50))
    p95 = float(np.percentile(arr_lat, 95))
    p99 = float(np.percentile(arr_lat, 99))
    max_lat = float(np.max(arr_lat))
    sum_req_ms = float(np.sum(arr_lat))

    lang_map = {
        "eager": "torch_eager",
        "compile_static": "torch_compile_static",
        "compile_dynamic": "torch_compile_dynamic",
        "triton": "python_triton",
    }
    print(
        f"EXTRA|p50_ms={p50:.3f}|p95_ms={p95:.3f}|p99_ms={p99:.3f}|max_ms={max_lat:.3f}"
        f"|recompiles={recompiles}|graph_breaks={graph_breaks}"
    )
    print(
        f"RESULT|exercise=ex03_dynamic_shapes|lang={lang_map[args.mode]}"
        f"|kernel_ms={sum_req_ms:.6f}|e2e_ms={total_ms:.6f}|vram_mb={vram_mb:.2f}"
        f"|metric_name=P99(ms)|metric_val={p99:.3f}"
        f"|checksum=fp:{sum_l2:.4f}:{sum_tot:.4f}:{first_val:.5f}:{last_val:.5f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
