#!/usr/bin/env python3
"""LAB-02 EX09 - Attention Causale Fusionnee (FlashAttention-2 SRAM) - Python / Triton."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

BH = 16
T = 2048
D = 64


@triton.jit
def flash_attn_causal_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    seq_len,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IEEE_FP32: tl.constexpr,
):
    start_m = tl.program_id(0)
    h = tl.program_id(1)
    head_off = h * seq_len * HEAD_DIM

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_ptrs = Q_ptr + head_off + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
    q = tl.load(q_ptrs)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    # Limite causale : inutile de lire les blocs K/V au-dela de la derniere requete du bloc
    hi = (start_m + 1) * BLOCK_M
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = K_ptr + head_off + offs_n[:, None] * HEAD_DIM + offs_d[None, :]
        v_ptrs = V_ptr + head_off + offs_n[:, None] * HEAD_DIM + offs_d[None, :]
        k = tl.load(k_ptrs)
        v = tl.load(v_ptrs)

        if IEEE_FP32:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * 0.125
        else:
            qk = tl.dot(q, tl.trans(k)) * 0.125

        causal_mask = offs_m[:, None] >= offs_n[None, :]
        qk = tl.where(causal_mask, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        if IEEE_FP32:
            acc = tl.dot(p, v, acc, input_precision="ieee")
        else:
            acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_ij

    out = acc / l_i[:, None]
    o_ptrs = O_ptr + head_off + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
    if IEEE_FP32:
        tl.store(o_ptrs, out)
    else:
        tl.store(o_ptrs, out.to(tl.float16))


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
    q_np, k_np, v_np = build_qkv()
    qh, kh, vh = map(torch.from_numpy, (q_np, k_np, v_np))

    bm, bn = 64, 64
    grid = (T // bm, BH)

    # Chauffe JIT Triton FP32
    dq, dk, dv = qh.cuda(), kh.cuda(), vh.cuda()
    do = torch.empty_like(dq)
    flash_attn_causal_kernel[grid](dq, dk, dv, do, T, BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=D, IEEE_FP32=True, num_warps=4, num_stages=2)
    torch.cuda.synchronize()
    del dq, dk, dv, do
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    dq, dk, dv = qh.cuda(), kh.cuda(), vh.cuda()
    do = torch.empty_like(dq)
    ev_s.record()
    flash_attn_causal_kernel[grid](dq, dk, dv, do, T, BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=D, IEEE_FP32=True, num_warps=4, num_stages=2)
    ev_e.record()
    out = do.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    # Sonde EXTRA : FlashAttention FP16 Tensor Cores (Triton)
    dq16, dk16, dv16 = dq.half(), dk.half(), dv.half()
    do16 = torch.empty_like(dq16)
    flash_attn_causal_kernel[grid](dq16, dk16, dv16, do16, T, BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=D, IEEE_FP32=False, num_warps=4, num_stages=2)
    torch.cuda.synchronize()
    ev16_s = torch.cuda.Event(enable_timing=True)
    ev16_e = torch.cuda.Event(enable_timing=True)
    ev16_s.record()
    flash_attn_causal_kernel[grid](dq16, dk16, dv16, do16, T, BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=D, IEEE_FP32=False, num_warps=4, num_stages=2)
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
        f"RESULT|exercise=ex09_flash_attention|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=TFLOP/s|metric_val={tflops:.4f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(out[0, 0, 0]):.5f}:{float(out[0, 1024, 31]):.5f}:{float(out[BH - 1, T - 1, D - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
