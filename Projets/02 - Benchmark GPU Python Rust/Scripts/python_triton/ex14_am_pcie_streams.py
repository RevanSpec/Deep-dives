#!/usr/bin/env python3
"""LAB-02 EX14 - Angle Mort #2 : PCIe Gen4, Pinned Memory & 4 Streams Asynchrones - Python / Triton (kernel fusionne)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

TOTAL_N = 16_777_216  # 64 MiB
CHUNKS = 16
CHUNK_N = TOTAL_N // CHUNKS  # 4 MiB
N_STREAMS = 4


@triton.jit
def stream_16sin_kernel(inp_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    v = tl.load(inp_ptr + offs, mask=mask, other=0.0)
    for _ in range(16):
        v = v * 0.92 + 0.08 * tl.sin(v * 1.5 + 0.3)
    tl.store(out_ptr + offs, v, mask=mask)


def build_input() -> np.ndarray:
    i = np.arange(TOTAL_N, dtype=np.uint32)
    return (((i * np.uint32(2654435761)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.02)


def main() -> None:
    inp_np = build_input()
    inp_pageable = torch.from_numpy(inp_np)

    h_in = [torch.from_numpy(inp_np[c * CHUNK_N : (c + 1) * CHUNK_N]).pin_memory() for c in range(CHUNKS)]
    h_out = [torch.empty(CHUNK_N, dtype=torch.float32, pin_memory=True) for _ in range(CHUNKS)]
    streams = [torch.cuda.Stream() for _ in range(N_STREAMS)]
    d_in_s = [torch.empty(CHUNK_N, device="cuda", dtype=torch.float32) for _ in range(N_STREAMS)]
    d_out_s = [torch.empty(CHUNK_N, device="cuda", dtype=torch.float32) for _ in range(N_STREAMS)]

    grid_c = (CHUNK_N // 1024,)
    grid_f = (TOTAL_N // 1024,)

    # Chauffe JIT Triton + streams
    for c in range(N_STREAMS):
        with torch.cuda.stream(streams[c]):
            d_in_s[c].copy_(h_in[c], non_blocking=True)
            stream_16sin_kernel[grid_c](d_in_s[c], d_out_s[c], CHUNK_N, BLOCK=1024)
            h_out[c].copy_(d_out_s[c], non_blocking=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # 1) Mesure principale : Pipeline asynchrone 4 streams + memoire epinglee
    t_pipe = time.perf_counter_ns()
    for c in range(CHUNKS):
        s = c % N_STREAMS
        with torch.cuda.stream(streams[s]):
            d_in_s[s].copy_(h_in[c], non_blocking=True)
            stream_16sin_kernel[grid_c](d_in_s[s], d_out_s[s], CHUNK_N, BLOCK=1024)
            h_out[c].copy_(d_out_s[s], non_blocking=True)
    torch.cuda.synchronize()
    pipelined_ms = (time.perf_counter_ns() - t_pipe) / 1_000_000.0
    vram_mb = (N_STREAMS * 2 * CHUNK_N * 4) / (1024.0 * 1024.0)

    # 2) Sonde EXTRA : Transfert synchrone naif depuis memoire paginee
    d_full_out = torch.empty(TOTAL_N, device="cuda", dtype=torch.float32)
    t_sync = time.perf_counter_ns()
    d_full_in = inp_pageable.cuda()
    stream_16sin_kernel[grid_f](d_full_in, d_full_out, TOTAL_N, BLOCK=1024)
    _ = d_full_out.cpu()
    torch.cuda.synchronize()
    sync_ms = (time.perf_counter_ns() - t_sync) / 1_000_000.0

    out_np = np.concatenate([c.numpy() for c in h_out])
    o64 = out_np.astype(np.float64)
    total = float(o64.sum())
    l2 = float(np.sqrt(np.dot(o64, o64)))
    bytes_tot = 2.0 * TOTAL_N * 4.0
    gbs = bytes_tot / (pipelined_ms * 1.0e6)

    print(f"EXTRA|sync_pageable_ms={sync_ms:.3f}|pipelined_ms={pipelined_ms:.3f}|overlap_gain_x={sync_ms / pipelined_ms:.2f}")
    print(
        f"RESULT|exercise=ex14_am_pcie_streams|lang=python_triton|kernel_ms={pipelined_ms:.6f}|e2e_ms={pipelined_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(out_np[0]):.5f}:{float(out_np[TOTAL_N // 2]):.5f}:{float(out_np[TOTAL_N - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
