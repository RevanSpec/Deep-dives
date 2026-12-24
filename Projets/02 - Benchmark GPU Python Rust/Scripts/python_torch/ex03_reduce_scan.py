#!/usr/bin/env python3
"""LAB-02 EX03 - Reduction Parallele & Prefix-Sum Exclusif (N = 2^24 - 3) - Python / PyTorch (CUDA CUB cumsum)."""

import time

import numpy as np
import torch

N = 16_777_213  # 2^24 - 3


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


def main() -> None:
    inp_u32 = build_input()
    # Somme totale < 2^31 : tient exactement en int32 sans debordement
    inp_h = torch.from_numpy(inp_u32.astype(np.int32))

    # Chauffe
    d_in = inp_h.cuda()
    _ = torch.cumsum(d_in, dim=0, dtype=torch.int32) - d_in
    torch.cuda.synchronize()
    del d_in
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    d_in = inp_h.cuda()
    ev_s.record()
    d_inc = torch.cumsum(d_in, dim=0, dtype=torch.int32)
    d_out = d_inc - d_in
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
        f"RESULT|exercise=ex03_reduce_scan|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|checksum={chk}"
    )


if __name__ == "__main__":
    main()
