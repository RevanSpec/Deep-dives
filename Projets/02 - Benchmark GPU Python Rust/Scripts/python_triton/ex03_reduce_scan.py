#!/usr/bin/env python3
"""LAB-02 EX03 - Reduction Parallele & Prefix-Sum Exclusif (N = 2^24 - 3) - Python / Triton (scan 3 niveaux)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

N = 16_777_213  # 2^24 - 3
BLOCK_SIZE = 1024


@triton.jit
def scan_blocks_kernel(in_ptr, out_ptr, block_sums_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(in_ptr + offs, mask=mask, other=0)
    inc = tl.cumsum(x, axis=0)
    exc = inc - x
    tl.store(out_ptr + offs, exc, mask=mask)
    bsum = tl.sum(x, axis=0)
    tl.store(block_sums_ptr + pid, bsum)


@triton.jit
def add_offsets_kernel(offsets_ptr, data_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    off = tl.load(offsets_ptr + pid)
    val = tl.load(data_ptr + offs, mask=mask, other=0)
    tl.store(data_ptr + offs, val + off, mask=mask)


def build_input() -> np.ndarray:
    i = np.arange(N, dtype=np.uint32)
    return ((i * np.uint32(2654435761)) >> np.uint32(28)) & np.uint32(15)


def checksum_scan(out: np.ndarray, total: int) -> str:
    h = 0xCBF29CE484222325
    mask64 = 0xFFFFFFFFFFFFFFFF
    for k in range(4096):
        idx = 0 if k == 0 else (N - 1 if k == 4095 else (k * 4099) % N)
        h = ((h ^ int(out[idx])) * 0x100000001B3) & mask64
    return f"exact:{total}:{h:016x}"


def run_scan_triton(d_in, d_out, d_s1, d_s1_scan, d_s2, d_s2_scan, d_s3, n_b1, n_b2):
    scan_blocks_kernel[(n_b1,)](d_in, d_out, d_s1, N, BLOCK_SIZE=BLOCK_SIZE)
    scan_blocks_kernel[(n_b2,)](d_s1, d_s1_scan, d_s2, n_b1, BLOCK_SIZE=BLOCK_SIZE)
    scan_blocks_kernel[(1,)](d_s2, d_s2_scan, d_s3, n_b2, BLOCK_SIZE=BLOCK_SIZE)
    add_offsets_kernel[(n_b2,)](d_s2_scan, d_s1_scan, n_b1, BLOCK_SIZE=BLOCK_SIZE)
    add_offsets_kernel[(n_b1,)](d_s1_scan, d_out, N, BLOCK_SIZE=BLOCK_SIZE)


def main() -> None:
    inp_u32 = build_input()
    inp_h = torch.from_numpy(inp_u32.astype(np.int32))
    n_b1 = triton.cdiv(N, BLOCK_SIZE)  # 16_384
    n_b2 = triton.cdiv(n_b1, BLOCK_SIZE)  # 16

    # Chauffe JIT Triton
    d_in = inp_h.cuda()
    d_out = torch.empty_like(d_in)
    d_s1 = torch.empty(n_b1, device="cuda", dtype=torch.int32)
    d_s1_scan = torch.empty(n_b1, device="cuda", dtype=torch.int32)
    d_s2 = torch.empty(n_b2, device="cuda", dtype=torch.int32)
    d_s2_scan = torch.empty(n_b2, device="cuda", dtype=torch.int32)
    d_s3 = torch.empty(1, device="cuda", dtype=torch.int32)
    run_scan_triton(d_in, d_out, d_s1, d_s1_scan, d_s2, d_s2_scan, d_s3, n_b1, n_b2)
    torch.cuda.synchronize()
    del d_in
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    d_in = inp_h.cuda()
    ev_s.record()
    run_scan_triton(d_in, d_out, d_s1, d_s1_scan, d_s2, d_s2_scan, d_s3, n_b1, n_b2)
    ev_e.record()
    out_np = d_out.cpu().numpy().astype(np.uint32)
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()
    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    total = int(out_np[N - 1]) + int(inp_u32[N - 1])
    gbs = (8.0 * N) / (kernel_ms * 1.0e6)
    chk = checksum_scan(out_np, total)
    print(
        f"RESULT|exercise=ex03_reduce_scan|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|checksum={chk}"
    )


if __name__ == "__main__":
    main()
