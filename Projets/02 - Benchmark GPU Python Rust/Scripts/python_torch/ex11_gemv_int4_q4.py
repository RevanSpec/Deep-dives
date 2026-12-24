#!/usr/bin/env python3
"""LAB-02 EX11 - GEMV Quantifie INT4 Q4_0 (11008 x 4096 x 10 couches) - Python / PyTorch eager (dequant VRAM)."""

import time

import numpy as np
import torch

OUT = 11_008
IN = 4_096
GROUP = 32
NB = IN // GROUP  # 128
WORDS_PER_BLK = 4
ITERS = 10


def build_q4() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_words = OUT * NB * WORDS_PER_BLK
    n_blks = OUT * NB
    w_idx = np.arange(n_words, dtype=np.uint32)
    qs = (w_idx * np.uint32(2654435761)) ^ np.uint32(0xA5A55A5A)
    b_idx = np.arange(n_blks, dtype=np.uint32)
    scales = (np.float32(0.005) + ((b_idx * np.uint32(2246822519)) >> np.uint32(24)).astype(np.float32) * np.float32(0.0001))
    c_idx = np.arange(IN, dtype=np.uint32)
    x0 = (((c_idx * np.uint32(3266489917)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.01)
    # Stockage int32 pour PyTorch CUDA bitwise_right_shift
    return qs.view(np.int32).reshape(OUT, NB, 4), scales.reshape(OUT, NB), x0


def dequant_and_mv(d_qs, d_sc, d_x, shifts):
    # PyTorch eager sans kernel Q4_0 natif : dequantification complete en VRAM FP32 (180 Mo) puis mv
    nibbles = ((d_qs.unsqueeze(-1) >> shifts) & 0xF).to(torch.float32) - 8.0
    w_f32 = (nibbles.view(OUT, NB, GROUP) * d_sc.unsqueeze(-1)).view(OUT, IN)
    return torch.mv(w_f32, d_x)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    qs_np, sc_np, x0_np = build_q4()
    qsh = torch.from_numpy(qs_np)
    sch = torch.from_numpy(sc_np)
    x0h = torch.from_numpy(x0_np)
    shifts = torch.arange(0, 32, 4, device="cuda", dtype=torch.int32)

    # Chauffe
    d_qs, d_sc, d_x0 = qsh.cuda(), sch.cuda(), x0h.cuda()
    _ = dequant_and_mv(d_qs, d_sc, d_x0, shifts)
    torch.cuda.synchronize()
    del d_qs, d_sc, d_x0
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    d_qs, d_sc, d_x0 = qsh.cuda(), sch.cuda(), x0h.cuda()
    d_x = d_x0.clone()
    ev_s.record()
    for _ in range(ITERS):
        d_y = dequant_and_mv(d_qs, d_sc, d_x, shifts)
        d_x = d_x0 + 0.001 * d_y[:IN]
    ev_e.record()
    y = d_y.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    y64 = y.astype(np.float64)
    total = float(y64.sum())
    l2 = float(np.sqrt(np.dot(y64, y64)))
    bytes_tot = ITERS * (OUT * IN / 2.0 + OUT * NB * 4.0)
    gbs = bytes_tot / (kernel_ms * 1.0e6)
    eff_fp32_gbs = (ITERS * OUT * IN * 4.0) / (kernel_ms * 1.0e6)

    print(f"EXTRA|effective_fp32_gbs={eff_fp32_gbs:.2f}")
    print(
        f"RESULT|exercise=ex11_gemv_int4_q4|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(y[0]):.5f}:{float(y[OUT // 2]):.5f}:{float(y[OUT - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
