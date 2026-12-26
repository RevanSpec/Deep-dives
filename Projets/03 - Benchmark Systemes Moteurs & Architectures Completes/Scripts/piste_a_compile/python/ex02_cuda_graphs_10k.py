#!/usr/bin/env python3
"""
LAB-03 Piste A — EX02 : CUDA Graphs — Capture & Replay de 10 000 Micro-Kernels.
Modes : eager | cudagraph | compile_reduce_overhead | triton_direct | triton_cudagraph

Chaine dependante stricte de 10 000 micro-operations (N = 4 096 f32, 16 KiB en L2 GPU) :
  y^(k+1)[i] = scale * (alpha[k] * y^(k)[i] + beta[k] * x[i] + gamma[k])   (k = 0..9999)

Deux variantes validees :
  1. Replay statique pur (scale = 1.0)
  2. Mise a jour dynamique du tampon VRAM `scale_buf` (scale = 1.00005) sans recapturer le graphe
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import torch
import triton
import triton.language as tl

N = 4096
STEPS = 10_000
DYN_SCALE = 1.00005


def build_inputs_np() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i = np.arange(N, dtype=np.int32)
    x = (0.5 + (i & 31).astype(np.float32) * np.float32(0.01)).astype(np.float32)
    y0 = (1.0 - (i % 17).astype(np.float32) * np.float32(0.02)).astype(np.float32)

    k = np.arange(STEPS, dtype=np.int32)
    alpha = (0.9990 + (k % 7).astype(np.float32) * np.float32(0.0001)).astype(np.float32)
    beta = (0.0005 + (k % 11).astype(np.float32) * np.float32(0.00005)).astype(np.float32)
    gamma = (0.0002 * (1.0 - 2.0 * (k % 2).astype(np.float32))).astype(np.float32)
    return x, y0, alpha, beta, gamma


@triton.jit
def micro_step_kernel(
    y_in_ptr,
    x_ptr,
    y_out_ptr,
    alpha_ptr,
    beta_ptr,
    gamma_ptr,
    scale_ptr,
    step_k,
    N_VAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_VAL
    yi = tl.load(y_in_ptr + offs, mask=mask, other=0.0)
    xi = tl.load(x_ptr + offs, mask=mask, other=0.0)
    a = tl.load(alpha_ptr + step_k)
    b = tl.load(beta_ptr + step_k)
    g = tl.load(gamma_ptr + step_k)
    sc = tl.load(scale_ptr)
    out = sc * (a * yi + b * xi + g)
    tl.store(y_out_ptr + offs, out, mask=mask)


def step_torch_fn(y: torch.Tensor, x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, g: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    return sc * (a * y + b * x + g)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["eager", "cudagraph", "compile_reduce_overhead", "triton_direct", "triton_cudagraph"],
        default="cudagraph",
    )
    ap.add_argument("--replays", type=int, default=5)
    args = ap.parse_args()

    device = torch.device("cuda")
    x_np, y0_np, a_np, b_np, g_np = build_inputs_np()

    x_d = torch.from_numpy(x_np).to(device)
    y0_d = torch.from_numpy(y0_np).to(device)
    a_d = torch.from_numpy(a_np).to(device)
    b_d = torch.from_numpy(b_np).to(device)
    g_d = torch.from_numpy(g_np).to(device)
    sc_d = torch.tensor([1.0], dtype=torch.float32, device=device)

    y_a = y0_d.clone()
    y_b = torch.empty_like(y0_d)
    grid = (N // 256,)

    capture_ms = 0.0
    cold_compile_s = 0.0

    # Pre-split 1-element views for PyTorch eager/cudagraph (avoids indexing op inside graph)
    a_views = [a_d[k : k + 1] for k in range(STEPS)]
    b_views = [b_d[k : k + 1] for k in range(STEPS)]
    g_views = [g_d[k : k + 1] for k in range(STEPS)]

    if args.mode == "triton_direct":
        t_cold = time.perf_counter()
        micro_step_kernel[grid](y_a, x_d, y_b, a_d, b_d, g_d, sc_d, 0, N_VAL=N, BLOCK=256)
        torch.cuda.synchronize()
        cold_compile_s = time.perf_counter() - t_cold

        def run_chain():
            y_a.copy_(y0_d)
            for k in range(STEPS):
                if (k & 1) == 0:
                    micro_step_kernel[grid](y_a, x_d, y_b, a_d, b_d, g_d, sc_d, k, N_VAL=N, BLOCK=256)
                else:
                    micro_step_kernel[grid](y_b, x_d, y_a, a_d, b_d, g_d, sc_d, k, N_VAL=N, BLOCK=256)

        run_chain()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(args.replays):
            run_chain()
        torch.cuda.synchronize()
        replay_ms = (time.perf_counter() - t0) * 1000.0 / float(args.replays)
        y_static = y_a.cpu().numpy()

        # Dynamique
        sc_d.fill_(DYN_SCALE)
        run_chain()
        torch.cuda.synchronize()
        y_dyn = y_a.cpu().numpy()

    elif args.mode == "triton_cudagraph":
        # Compilation Triton avant capture
        t_cold = time.perf_counter()
        micro_step_kernel[grid](y_a, x_d, y_b, a_d, b_d, g_d, sc_d, 0, N_VAL=N, BLOCK=256)
        torch.cuda.synchronize()
        cold_compile_s = time.perf_counter() - t_cold

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for k in range(4):
                if (k & 1) == 0:
                    micro_step_kernel[grid](y_a, x_d, y_b, a_d, b_d, g_d, sc_d, k, N_VAL=N, BLOCK=256)
                else:
                    micro_step_kernel[grid](y_b, x_d, y_a, a_d, b_d, g_d, sc_d, k, N_VAL=N, BLOCK=256)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g_obj = torch.cuda.CUDAGraph()
        t_cap = time.perf_counter()
        with torch.cuda.graph(g_obj, stream=s):
            for k in range(STEPS):
                if (k & 1) == 0:
                    micro_step_kernel[grid](y_a, x_d, y_b, a_d, b_d, g_d, sc_d, k, N_VAL=N, BLOCK=256)
                else:
                    micro_step_kernel[grid](y_b, x_d, y_a, a_d, b_d, g_d, sc_d, k, N_VAL=N, BLOCK=256)
        torch.cuda.synchronize()
        capture_ms = (time.perf_counter() - t_cap) * 1000.0

        # Warmup replay
        y_a.copy_(y0_d)
        g_obj.replay()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats(device)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t_wall = time.perf_counter()
        ev_s.record()
        for _ in range(args.replays):
            y_a.copy_(y0_d)
            g_obj.replay()
        ev_e.record()
        torch.cuda.synchronize()
        replay_ms = ev_s.elapsed_time(ev_e) / float(args.replays)
        _ = time.perf_counter() - t_wall
        y_static = y_a.cpu().numpy()

        # Mise a jour dynamique VRAM sans recapture
        sc_d.fill_(DYN_SCALE)
        y_a.copy_(y0_d)
        g_obj.replay()
        torch.cuda.synchronize()
        y_dyn = y_a.cpu().numpy()

    elif args.mode == "cudagraph":
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            tmp = torch.empty_like(y0_d)
            for _ in range(3):
                torch.mul(y_a, a_views[0], out=tmp)
                tmp.addcmul_(x_d, b_views[0])
                tmp.add_(g_views[0])
                torch.mul(tmp, sc_d, out=y_b)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g_obj = torch.cuda.CUDAGraph()
        t_cap = time.perf_counter()
        with torch.cuda.graph(g_obj, stream=s):
            for k in range(STEPS):
                src = y_a if (k & 1) == 0 else y_b
                dst = y_b if (k & 1) == 0 else y_a
                torch.mul(src, a_views[k], out=tmp)
                tmp.addcmul_(x_d, b_views[k])
                tmp.add_(g_views[k])
                torch.mul(tmp, sc_d, out=dst)
        torch.cuda.synchronize()
        capture_ms = (time.perf_counter() - t_cap) * 1000.0

        y_a.copy_(y0_d)
        g_obj.replay()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats(device)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        ev_s.record()
        for _ in range(args.replays):
            y_a.copy_(y0_d)
            g_obj.replay()
        ev_e.record()
        torch.cuda.synchronize()
        replay_ms = ev_s.elapsed_time(ev_e) / float(args.replays)
        y_static = y_a.cpu().numpy()

        sc_d.fill_(DYN_SCALE)
        y_a.copy_(y0_d)
        g_obj.replay()
        torch.cuda.synchronize()
        y_dyn = y_a.cpu().numpy()

    elif args.mode == "compile_reduce_overhead":
        # Compile 1 micro-step avec CUDAGraph Trees (mode="reduce-overhead")
        compiled_step = torch.compile(step_torch_fn, mode="reduce-overhead")
        t_cold = time.perf_counter()
        _ = compiled_step(y_a, x_d, a_views[0], b_views[0], g_views[0], sc_d)
        torch.cuda.synchronize()
        cold_compile_s = time.perf_counter() - t_cold

        for k in range(5):
            _ = compiled_step(y_a, x_d, a_views[k], b_views[k], g_views[k], sc_d)
        torch.cuda.synchronize()

        def run_chain():
            y = y0_d.clone()
            for k in range(STEPS):
                y = compiled_step(y, x_d, a_views[k], b_views[k], g_views[k], sc_d)
            return y

        _ = run_chain()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        y_fin = None
        for _ in range(args.replays):
            y_fin = run_chain()
        torch.cuda.synchronize()
        replay_ms = (time.perf_counter() - t0) * 1000.0 / float(args.replays)
        y_static = y_fin.cpu().numpy()

        sc_d.fill_(DYN_SCALE)
        y_dyn = run_chain().cpu().numpy()

    else:  # eager
        tmp = torch.empty_like(y0_d)

        def run_chain():
            y_a.copy_(y0_d)
            for k in range(STEPS):
                src = y_a if (k & 1) == 0 else y_b
                dst = y_b if (k & 1) == 0 else y_a
                torch.mul(src, a_views[k], out=tmp)
                tmp.addcmul_(x_d, b_views[k])
                tmp.add_(g_views[k])
                torch.mul(tmp, sc_d, out=dst)

        run_chain()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for _ in range(args.replays):
            run_chain()
        torch.cuda.synchronize()
        replay_ms = (time.perf_counter() - t0) * 1000.0 / float(args.replays)
        y_static = y_a.cpu().numpy()

        sc_d.fill_(DYN_SCALE)
        run_chain()
        torch.cuda.synchronize()
        y_dyn = y_a.cpu().numpy()

    vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    y64 = y_static.astype(np.float64)
    l2 = float(np.sqrt(np.sum(y64 * y64)))
    s_tot = float(np.sum(y64))
    yd64 = y_dyn.astype(np.float64)
    dyn_l2 = float(np.sqrt(np.sum(yd64 * yd64)))

    ns_per_node = (replay_ms * 1e6) / float(STEPS)
    klaunches_s = float(STEPS) / replay_ms

    lang_map = {
        "eager": "torch_eager",
        "cudagraph": "torch_cudagraph",
        "compile_reduce_overhead": "torch_compile_reduce_overhead",
        "triton_direct": "triton_direct",
        "triton_cudagraph": "triton_cudagraph",
    }
    print(
        f"EXTRA|ns_per_node={ns_per_node:.2f}|capture_ms={capture_ms:.3f}"
        f"|cold_compile_s={cold_compile_s:.4f}|dyn_l2={dyn_l2:.4f}"
    )
    print(
        f"RESULT|exercise=ex02_cuda_graphs_10k|lang={lang_map[args.mode]}"
        f"|kernel_ms={replay_ms:.6f}|e2e_ms={replay_ms + capture_ms:.6f}|vram_mb={vram_mb:.2f}"
        f"|metric_name=ns/node|metric_val={ns_per_node:.2f}"
        f"|checksum=fp:{l2:.4f}:{s_tot:.4f}:{y_static[0]:.5f}:{y_static[N // 2]:.5f}:{y_static[N - 1]:.5f}:{dyn_l2:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
