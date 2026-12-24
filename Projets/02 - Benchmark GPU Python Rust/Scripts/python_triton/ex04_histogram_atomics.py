#!/usr/bin/env python3
"""LAB-02 EX04 - Histogramme 256 Bins & Contention Atomique Hotspot - Python / Triton (tl.histogram privatise par bloc)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

N = 33_554_432  # 32 MiB par phase
BLOCK_SIZE = 4096
NUM_BLOCKS = 256


@triton.jit
def hist256_triton_kernel(data_ptr, hist_ptr, n_elements, BLOCK_SIZE: tl.constexpr, NUM_BLOCKS: tl.constexpr):
    pid = tl.program_id(axis=0)
    acc = tl.zeros((256,), dtype=tl.int32)
    stride = NUM_BLOCKS * BLOCK_SIZE
    start = pid * BLOCK_SIZE
    n_iters = tl.cdiv(n_elements - start, stride)
    for it in range(0, n_iters):
        offs = start + it * stride + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        vals = tl.load(data_ptr + offs, mask=mask, other=0).to(tl.int32)
        acc += tl.histogram(vals, 256, mask=mask)
    bins = tl.arange(0, 256)
    tl.atomic_add(hist_ptr + bins, acc)


def build_inputs() -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(N, dtype=np.uint32)
    uni = ((i * np.uint32(2654435761)) >> np.uint32(24)).astype(np.uint8)
    r = (i * np.uint32(2246822519)) >> np.uint32(22)
    hot = np.where((r % np.uint32(10)) != 0, r & np.uint32(3), (r >> np.uint32(2)) & np.uint32(255)).astype(np.uint8)
    return uni, hot


def main() -> None:
    uni_np, hot_np = build_inputs()
    uni_h = torch.from_numpy(uni_np)
    hot_h = torch.from_numpy(hot_np)

    # Chauffe JIT Triton
    d_u = uni_h.cuda()
    d_ha = torch.zeros(256, device="cuda", dtype=torch.int32)
    hist256_triton_kernel[(NUM_BLOCKS,)](d_u, d_ha, N, BLOCK_SIZE=BLOCK_SIZE, NUM_BLOCKS=NUM_BLOCKS)
    torch.cuda.synchronize()
    del d_u, d_ha
    torch.cuda.reset_peak_memory_stats()

    ev_a0 = torch.cuda.Event(enable_timing=True)
    ev_a1 = torch.cuda.Event(enable_timing=True)
    ev_b0 = torch.cuda.Event(enable_timing=True)
    ev_b1 = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    d_uni = uni_h.cuda()
    d_hot = hot_h.cuda()
    d_ha = torch.zeros(256, device="cuda", dtype=torch.int32)
    d_hb = torch.zeros(256, device="cuda", dtype=torch.int32)

    ev_a0.record()
    hist256_triton_kernel[(NUM_BLOCKS,)](d_uni, d_ha, N, BLOCK_SIZE=BLOCK_SIZE, NUM_BLOCKS=NUM_BLOCKS)
    ev_a1.record()

    ev_b0.record()
    hist256_triton_kernel[(NUM_BLOCKS,)](d_hot, d_hb, N, BLOCK_SIZE=BLOCK_SIZE, NUM_BLOCKS=NUM_BLOCKS)
    ev_b1.record()

    hist_a = d_ha.cpu().numpy().astype(np.uint32)
    hist_b = d_hb.cpu().numpy().astype(np.uint32)
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    uni_ms = float(ev_a0.elapsed_time(ev_a1))
    hot_ms = float(ev_b0.elapsed_time(ev_b1))
    kernel_ms = uni_ms + hot_ms
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    h = 0xCBF29CE484222325
    mask64 = 0xFFFFFFFFFFFFFFFF
    sum_a = 0
    sum_b = 0
    for c in hist_a:
        ci = int(c)
        sum_a += ci
        h = ((h ^ ci) * 0x100000001B3) & mask64
    for c in hist_b:
        ci = int(c)
        sum_b += ci
        h = ((h ^ ci) * 0x100000001B3) & mask64

    gbs = (2.0 * N) / (kernel_ms * 1.0e6)
    print(f"EXTRA|uniform_ms={uni_ms:.3f}|hotspot_ms={hot_ms:.3f}")
    print(
        f"RESULT|exercise=ex04_histogram_atomics|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|checksum=exact:{sum_a}:{sum_b}:{int(hist_b[0])}:{h:016x}"
    )


if __name__ == "__main__":
    main()
