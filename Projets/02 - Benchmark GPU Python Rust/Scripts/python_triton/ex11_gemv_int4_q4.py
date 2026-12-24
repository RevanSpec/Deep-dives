#!/usr/bin/env python3
"""LAB-02 EX11 - GEMV Quantifie INT4 Q4_0 (11008 x 4096 x 10 couches) - Python / Triton (decompression registres)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

OUT = 11_008
IN = 4_096
GROUP = 32
NB = IN // GROUP  # 128
WORDS_PER_BLK = 4
ITERS = 10


@triton.jit
def gemv_q4_triton_kernel(
    qs_ptr,
    sc_ptr,
    x_ptr,
    y_ptr,
    out_rows,
    BLOCK_R: tl.constexpr,
    BLK_WORDS: tl.constexpr,  # 64 words = 16 Q4_0 blocks = 512 poids par passe
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < out_rows
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)

    w_offs = tl.arange(0, BLK_WORDS)  # 0..63
    for w0 in range(0, 512, BLK_WORDS):
        wi = w0 + w_offs
        words = tl.load(qs_ptr + rows[:, None] * 512 + wi[None, :], mask=rmask[:, None], other=0)
        sc = tl.load(sc_ptr + rows[:, None] * 128 + (wi >> 2)[None, :], mask=rmask[:, None], other=0.0)
        xb = wi * 8

        # Decompression des 8 quartets 4 bits directement en registres (zero VRAM FP32)
        b_acc = tl.zeros((BLOCK_R, BLK_WORDS), dtype=tl.float32)
        b_acc += (((words) & 0xF).to(tl.float32) - 8.0) * tl.load(x_ptr + xb + 0)[None, :]
        b_acc += (((words >> 4) & 0xF).to(tl.float32) - 8.0) * tl.load(x_ptr + xb + 1)[None, :]
        b_acc += (((words >> 8) & 0xF).to(tl.float32) - 8.0) * tl.load(x_ptr + xb + 2)[None, :]
        b_acc += (((words >> 12) & 0xF).to(tl.float32) - 8.0) * tl.load(x_ptr + xb + 3)[None, :]
        b_acc += (((words >> 16) & 0xF).to(tl.float32) - 8.0) * tl.load(x_ptr + xb + 4)[None, :]
        b_acc += (((words >> 20) & 0xF).to(tl.float32) - 8.0) * tl.load(x_ptr + xb + 5)[None, :]
        b_acc += (((words >> 24) & 0xF).to(tl.float32) - 8.0) * tl.load(x_ptr + xb + 6)[None, :]
        b_acc += (((words >> 28) & 0xF).to(tl.float32) - 8.0) * tl.load(x_ptr + xb + 7)[None, :]
        acc += tl.sum(b_acc * sc, axis=1)

    tl.store(y_ptr + rows, acc, mask=rmask)


@triton.jit
def update_x_kernel(x0_ptr, y_ptr, x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x0 = tl.load(x0_ptr + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(x_ptr + offs, x0 + 0.001 * yv, mask=mask)


def build_q4() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_words = OUT * NB * WORDS_PER_BLK
    n_blks = OUT * NB
    w_idx = np.arange(n_words, dtype=np.uint32)
    qs = (w_idx * np.uint32(2654435761)) ^ np.uint32(0xA5A55A5A)
    b_idx = np.arange(n_blks, dtype=np.uint32)
    scales = np.float32(0.005) + ((b_idx * np.uint32(2246822519)) >> np.uint32(24)).astype(np.float32) * np.float32(0.0001)
    c_idx = np.arange(IN, dtype=np.uint32)
    x0 = (((c_idx * np.uint32(3266489917)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.01)
    return qs.view(np.int32), scales, x0


def main() -> None:
    qs_np, sc_np, x0_np = build_q4()
    qsh, sch, x0h = map(torch.from_numpy, (qs_np, sc_np, x0_np))

    br = 4
    grid_g = (triton.cdiv(OUT, br),)
    grid_u = (triton.cdiv(IN, 256),)

    # Chauffe JIT Triton
    d_qs, d_sc, d_x0 = qsh.cuda(), sch.cuda(), x0h.cuda()
    d_x = d_x0.clone()
    d_y = torch.empty(OUT, device="cuda", dtype=torch.float32)
    gemv_q4_triton_kernel[grid_g](d_qs, d_sc, d_x, d_y, OUT, BLOCK_R=br, BLK_WORDS=64, num_warps=4)
    update_x_kernel[grid_u](d_x0, d_y, d_x, IN, BLOCK=256)
    torch.cuda.synchronize()
    del d_qs, d_sc, d_x0, d_x, d_y
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    d_qs, d_sc, d_x0 = qsh.cuda(), sch.cuda(), x0h.cuda()
    d_x = d_x0.clone()
    d_y = torch.empty(OUT, device="cuda", dtype=torch.float32)
    ev_s.record()
    for _ in range(ITERS):
        gemv_q4_triton_kernel[grid_g](d_qs, d_sc, d_x, d_y, OUT, BLOCK_R=br, BLK_WORDS=64, num_warps=4)
        update_x_kernel[grid_u](d_x0, d_y, d_x, IN, BLOCK=256)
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
        f"RESULT|exercise=ex11_gemv_int4_q4|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(y[0]):.5f}:{float(y[OUT // 2]):.5f}:{float(y[OUT - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
