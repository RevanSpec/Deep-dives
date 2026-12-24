#!/usr/bin/env python3
"""LAB-02 EX02 - GEMM Dense FP32 & Tensor Cores FP16 (2049 x 2049) - Python / PyTorch (CUDA cuBLAS)."""

import time

import numpy as np
import torch

N = 2049  # 2048 + 1 (non-multiple de 16/32/64/128)


def build_matrices() -> tuple[np.ndarray, np.ndarray]:
    r = np.arange(N, dtype=np.int64)[:, None]
    c = np.arange(N, dtype=np.int64)[None, :]
    a = (((r * 31 + c * 17) % 97) - 48).astype(np.float32) * np.float32(0.01)
    b = (((r * 13 + c * 29) % 89) - 44).astype(np.float32) * np.float32(0.01)
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


def main() -> None:
    # FP32 strict (desactiver TF32 pour equite avec Rust/wgpu/CPU)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    a_np, b_np = build_matrices()
    a_h = torch.from_numpy(a_np)
    b_h = torch.from_numpy(b_np)

    # Chauffe cuBLAS FP32
    da = a_h.cuda()
    db = b_h.cuda()
    _ = torch.matmul(da, db)
    torch.cuda.synchronize()
    del da, db
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    # Mesure FP32 strict (E2E + Kernel)
    t_e2e = time.perf_counter_ns()
    da = a_h.cuda()
    db = b_h.cuda()
    ev_s.record()
    dc = torch.matmul(da, db)
    ev_e.record()
    c_np = dc.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()
    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    # Sonde complementaire Tensor Cores FP16
    da16 = da.half()
    db16 = db.half()
    _ = torch.matmul(da16, db16)
    torch.cuda.synchronize()
    ev16_s = torch.cuda.Event(enable_timing=True)
    ev16_e = torch.cuda.Event(enable_timing=True)
    ev16_s.record()
    _ = torch.matmul(da16, db16)
    ev16_e.record()
    torch.cuda.synchronize()
    fp16_ms = float(ev16_s.elapsed_time(ev16_e))

    c_flat = c_np.ravel().astype(np.float64)
    l2 = float(np.sqrt(np.dot(c_flat, c_flat)))

    flops = 2.0 * N * N * N
    tflops = flops / (kernel_ms * 1.0e9)
    fp16_tflops = flops / (fp16_ms * 1.0e9)
    chk = f"fp:{l2:.4f}:{float(c_np[0, 0]):.4f}:{float(c_np[0, N - 1]):.4f}:{float(c_np[N - 1, 0]):.4f}:{float(c_np[N - 1, N - 1]):.4f}"
    print(f"EXTRA|fp16_kernel_ms={fp16_ms:.4f}|fp16_tflops={fp16_tflops:.3f}")
    print(
        f"RESULT|exercise=ex02_gemm_dense|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=TFLOP/s|metric_val={tflops:.4f}|checksum={chk}"
    )


if __name__ == "__main__":
    main()
