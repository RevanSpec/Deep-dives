#!/usr/bin/env python3
"""LAB-02 EX12 - Entrainement Complet MLP + AdamW (8 pas) - Python / Triton (kernels 100% Triton : GEMM + SoftmaxCE + AdamW)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

BATCH = 512
IN = 1024
HID = 2048
OUT = 512
STEPS = 8

LR = 1.0e-3
BETA1 = 0.9
BETA2 = 0.999
EPS = 1.0e-8
WD = 0.01


@triton.jit
def matmul_triton_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N_dim,
    K,
    sa_m,
    sa_k,
    sb_k,
    sb_n,
    sc_m,
    sc_n,
    HAS_BIAS_RELU: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N_dim, BLOCK_N)
    num_in_grp = GROUP_M * num_pid_n
    grp_id = pid // num_in_grp
    first_m = grp_id * GROUP_M
    grp_m = min(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % num_in_grp) % grp_m)
    pid_n = (pid % num_in_grp) // grp_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * sa_m + offs_k[None, :] * sa_k
    b_ptrs = b_ptr + offs_k[:, None] * sb_k + offs_n[None, :] * sb_n

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BLOCK_K * sa_k
        b_ptrs += BLOCK_K * sb_k

    if HAS_BIAS_RELU:
        bv = tl.load(bias_ptr + offs_n)
        acc = tl.maximum(acc + bv[None, :], 0.0)

    c_ptrs = c_ptr + offs_m[:, None] * sc_m + offs_n[None, :] * sc_n
    tl.store(c_ptrs, acc)


@triton.jit
def softmax_ce_bwd_kernel(logits_ptr, b2_ptr, tgt_ptr, dlogits_ptr, losses_ptr, batch, OUT_DIM: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, OUT_DIM)
    base = r * OUT_DIM
    v = tl.load(logits_ptr + base + c) + tl.load(b2_ptr + c)
    max_v = tl.max(v, axis=0)
    ex = tl.exp(v - max_v)
    expsum = tl.sum(ex, axis=0)
    p = ex / expsum
    tgt = tl.load(tgt_ptr + r)
    is_tgt = c == tgt
    dlog = (p - tl.where(is_tgt, 1.0, 0.0)) / batch
    tl.store(dlogits_ptr + base + c, dlog)
    tgt_v = tl.sum(tl.where(is_tgt, v, 0.0), axis=0)
    tl.store(losses_ptr + r, -(tgt_v - max_v - tl.log(expsum)))


@triton.jit
def relu_bwd_kernel(h_ptr, dh_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    hv = tl.load(h_ptr + offs, mask=mask, other=0.0)
    dhv = tl.load(dh_ptr + offs, mask=mask, other=0.0)
    tl.store(dh_ptr + offs, tl.where(hv > 0.0, dhv, 0.0), mask=mask)


@triton.jit
def col_sum_kernel(mat_ptr, out_ptr, rows, cols, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = c < cols
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for r0 in range(0, rows, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        vals = tl.load(mat_ptr + r[:, None] * cols + c[None, :], mask=cmask[None, :], other=0.0)
        acc += tl.sum(vals, axis=0)
    tl.store(out_ptr + c, acc, mask=cmask)


@triton.jit
def adamw_triton_kernel(
    p_ptr, g_ptr, m_ptr, v_ptr, n_elements, lr, beta1, beta2, eps, decay, inv_bc1, inv_bc2, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)

    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    m_hat = m * inv_bc1
    v_hat = v * inv_bc2
    p = p * decay - lr * m_hat / (tl.sqrt(v_hat) + eps)

    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)
    tl.store(p_ptr + offs, p, mask=mask)


def triton_mm(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, bias: torch.Tensor | None = None) -> None:
    M, K = a.shape
    _, N_dim = b.shape
    bm, bn, bk = 64, 64, 32
    grid = ((M // bm) * (N_dim // bn),)
    matmul_triton_kernel[grid](
        a, b, c, bias if bias is not None else c, M, N_dim, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        HAS_BIAS_RELU=(bias is not None), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8, num_warps=4, num_stages=3,
    )


def build_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ix = np.arange(BATCH * IN, dtype=np.uint32)
    x = (((ix * np.uint32(2654435761)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.01)
    r = np.arange(BATCH, dtype=np.uint32)
    targets = ((r * np.uint32(17) + np.uint32(5)) % np.uint32(OUT)).astype(np.int32)
    iw1 = np.arange(IN * HID, dtype=np.uint32)
    w1 = (((iw1 * np.uint32(2246822519)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.0005)
    iw2 = np.arange(HID * OUT, dtype=np.uint32)
    w2 = (((iw2 * np.uint32(3266489917)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.0005)
    return x.reshape(BATCH, IN), targets, w1.reshape(IN, HID), w2.reshape(HID, OUT)


def run_steps(steps: int, dx, dt, w1, b1, w2, b2, mw1, vw1, mb1, vb1, mw2, vw2, mb2, vb2, h, logits, dlogits, ls, le, dh, dw2, db2, dw1, db1):
    decay = 1.0 - LR * WD
    for step in range(1, steps + 1):
        # Forward 1 (fusionne GEMM + bias + ReLU !)
        triton_mm(dx, w1, h, bias=b1)
        # Forward 2 + Softmax CE + Backward dLogits
        triton_mm(h, w2, logits)
        loss_dst = ls if step == 1 else le
        softmax_ce_bwd_kernel[(BATCH,)](logits, b2, dt, dlogits, loss_dst, BATCH, OUT_DIM=OUT, num_warps=4)
        # Backward 2
        triton_mm(h.t(), dlogits, dw2)
        col_sum_kernel[(OUT // 64,)](dlogits, db2, BATCH, OUT, BLOCK_R=64, BLOCK_C=64)
        # Backward 1
        triton_mm(dlogits, w2.t(), dh)
        relu_bwd_kernel[(triton.cdiv(BATCH * HID, 1024),)](h, dh, BATCH * HID, BLOCK=1024)
        triton_mm(dx.t(), dh, dw1)
        col_sum_kernel[(HID // 64,)](dh, db1, BATCH, HID, BLOCK_R=64, BLOCK_C=64)
        # AdamW
        inv_bc1 = 1.0 / (1.0 - BETA1**step)
        inv_bc2 = 1.0 / (1.0 - BETA2**step)
        for p, g, m, v in ((w1, dw1, mw1, vw1), (b1, db1, mb1, vb1), (w2, dw2, mw2, vw2), (b2, db2, mb2, vb2)):
            n = p.numel()
            adamw_triton_kernel[(triton.cdiv(n, 1024),)](p, g, m, v, n, LR, BETA1, BETA2, EPS, decay, inv_bc1, inv_bc2, BLOCK=1024)


def main() -> None:
    x_np, tgt_np, w1_np, w2_np = build_data()
    xh, th, w1h, w2h = map(torch.from_numpy, (x_np, tgt_np, w1_np, w2_np))

    def alloc_state():
        dx, dt = xh.cuda(), th.cuda()
        w1, w2 = w1h.cuda(), w2h.cuda()
        b1 = torch.zeros(HID, device="cuda", dtype=torch.float32)
        b2 = torch.zeros(OUT, device="cuda", dtype=torch.float32)
        mw1, vw1 = torch.zeros_like(w1), torch.zeros_like(w1)
        mb1, vb1 = torch.zeros_like(b1), torch.zeros_like(b1)
        mw2, vw2 = torch.zeros_like(w2), torch.zeros_like(w2)
        mb2, vb2 = torch.zeros_like(b2), torch.zeros_like(b2)
        h = torch.empty((BATCH, HID), device="cuda", dtype=torch.float32)
        logits = torch.empty((BATCH, OUT), device="cuda", dtype=torch.float32)
        dlogits = torch.empty((BATCH, OUT), device="cuda", dtype=torch.float32)
        ls = torch.empty(BATCH, device="cuda", dtype=torch.float32)
        le = torch.empty(BATCH, device="cuda", dtype=torch.float32)
        dh = torch.empty((BATCH, HID), device="cuda", dtype=torch.float32)
        dw2 = torch.empty((HID, OUT), device="cuda", dtype=torch.float32)
        db2 = torch.empty(OUT, device="cuda", dtype=torch.float32)
        dw1 = torch.empty((IN, HID), device="cuda", dtype=torch.float32)
        db1 = torch.empty(HID, device="cuda", dtype=torch.float32)
        return (dx, dt, w1, b1, w2, b2, mw1, vw1, mb1, vb1, mw2, vw2, mb2, vb2, h, logits, dlogits, ls, le, dh, dw2, db2, dw1, db1)

    # Chauffe JIT Triton (1 pas)
    st = alloc_state()
    run_steps(1, *st)
    torch.cuda.synchronize()
    del st
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    st = alloc_state()
    ev_s.record()
    run_steps(STEPS, *st)
    ev_e.record()
    w1_out = st[2].cpu().numpy()
    w2_out = st[4].cpu().numpy()
    b2_out = st[5].cpu().numpy()
    ls_out = st[17].cpu().numpy()
    le_out = st[18].cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    loss_start = float(ls_out.astype(np.float64).mean())
    loss_end = float(le_out.astype(np.float64).mean())
    l2_w1 = float(np.sqrt(np.dot(w1_out.ravel().astype(np.float64), w1_out.ravel().astype(np.float64))))
    l2_w2 = float(np.sqrt(np.dot(w2_out.ravel().astype(np.float64), w2_out.ravel().astype(np.float64))))
    flops = STEPS * 6.0 * BATCH * (IN * HID + HID * OUT)
    tflops = flops / (kernel_ms * 1.0e9)

    print(f"EXTRA|loss_start={loss_start:.5f}|loss_end={loss_end:.5f}")
    print(
        f"RESULT|exercise=ex12_train_mlp_adamw|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=TFLOP/s|metric_val={tflops:.4f}|"
        f"checksum=fp:{loss_start:.5f}:{loss_end:.5f}:{l2_w1:.4f}:{l2_w2:.4f}:{float(b2_out[0]):.6f}"
    )


if __name__ == "__main__":
    main()
