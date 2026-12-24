#!/usr/bin/env python3
"""LAB-02 EX09 - Attention Causale Fusionnee (FlashAttention SRAM) - Python / PyTorch (SDPA)."""

import time

import numpy as np
import torch
import torch.nn.functional as F

BH = 16
T = 2048
D = 64


def build_qkv() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = BH * T * D
    idx = np.arange(total, dtype=np.uint32)
    q = (((idx * np.uint32(2654435761)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.015)
    k = (((idx * np.uint32(2246822519)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.015)
    v = (((idx * np.uint32(3266489917)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.015)
    q = q.reshape(BH, T, D)
    k = k.reshape(BH, T, D)
    v = v.reshape(BH, T, D)
    q[:, ::127, :8] *= np.float32(4.0)
    k[:, ::127, :8] *= np.float32(4.0)
    return np.ascontiguousarray(q), np.ascontiguousarray(k), np.ascontiguousarray(v)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    q_np, k_np, v_np = build_qkv()
    qh = torch.from_numpy(q_np).unsqueeze(0)
    kh = torch.from_numpy(k_np).unsqueeze(0)
    vh = torch.from_numpy(v_np).unsqueeze(0)

    # Chauffe SDPA FP32
    dq, dk, dv = qh.cuda(), kh.cuda(), vh.cuda()
    _ = F.scaled_dot_product_attention(dq, dk, dv, is_causal=True)
    torch.cuda.synchronize()
    del dq, dk, dv
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    dq, dk, dv = qh.cuda(), kh.cuda(), vh.cuda()
    ev_s.record()
    do = F.scaled_dot_product_attention(dq, dk, dv, is_causal=True)
    ev_e.record()
    out = do.squeeze(0).cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    # Sonde EXTRA : SDPA FlashAttention FP16 Tensor Cores
    dq16, dk16, dv16 = dq.half(), dk.half(), dv.half()
    _ = F.scaled_dot_product_attention(dq16, dk16, dv16, is_causal=True)
    torch.cuda.synchronize()
    ev16_s = torch.cuda.Event(enable_timing=True)
    ev16_e = torch.cuda.Event(enable_timing=True)
    ev16_s.record()
    _ = F.scaled_dot_product_attention(dq16, dk16, dv16, is_causal=True)
    ev16_e.record()
    torch.cuda.synchronize()
    fp16_ms = float(ev16_s.elapsed_time(ev16_e))

    flat = out.ravel().astype(np.float64)
    total = float(flat.sum())
    l2 = float(np.sqrt(np.dot(flat, flat)))
    flops = 2.0 * BH * T * T * D
    tflops = flops / (kernel_ms * 1.0e9)
    fp16_tflops = flops / (fp16_ms * 1.0e9)

    print(f"EXTRA|fp16_ms={fp16_ms:.4f}|fp16_tflops={fp16_tflops:.3f}")
    print(
        f"RESULT|exercise=ex09_flash_attention|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=TFLOP/s|metric_val={tflops:.4f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(out[0, 0, 0]):.5f}:{float(out[0, 1024, 31]):.5f}:{float(out[BH - 1, T - 1, D - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
