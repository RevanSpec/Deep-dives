#!/usr/bin/env python3
"""
LAB-03 Piste C — EX09 : Transformer Multi-Couches (GQA 16Q/4KV) — Prefill vs Decode (KV-Cache).
Modes : eager | compile | cudagraph | triton

Architecture Llama-like (12 couches, d=1024, 16Q/4KV head_dim=64, d_ff=2816, vocab=4096, FP16) :
  - Prefill prompt L = 1024 tokens -> TTFT (ms)
  - Decode auto-regressif 128 tokens (greedy argmax, KV-Cache statique sans duplication GQA) -> TPOT (ms/tok) & tok/s
"""

from __future__ import annotations

import argparse
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

LAYERS = 12
D = 1024
N_Q = 16
N_KV = 4
GQA_GROUP = N_Q // N_KV  # 4
HEAD_DIM = 64
KV_DIM = N_KV * HEAD_DIM  # 256
D_FF = 2816
VOCAB = 4096
PREFILL_LEN = 1024
DECODE_STEPS = 128
MAX_SEQ = PREFILL_LEN + DECODE_STEPS  # 1152
EPS = 1e-5
INV_SQRT_HD = 1.0 / math.sqrt(HEAD_DIM)


def gen_f16_mat(rows: int, cols: int, mul: int, seed_off: int, scale: float) -> np.ndarray:
    idx = np.arange(rows * cols, dtype=np.uint32) + np.uint32(seed_off)
    vals = (((idx * np.uint32(mul)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(scale)
    return vals.reshape(rows, cols).astype(np.float16)


def build_model_weights_np() -> dict:
    embed = gen_f16_mat(VOCAB, D, 2654435761, 17, 0.004)
    # Signal structure deterministe dans embed & lm_head pour des marges argmax nettes (comme un LLM entraine)
    e32 = embed.astype(np.float32)
    for v in range(VOCAB):
        e32[v, v % D] += 0.35
        e32[v, (v * 7 + 13) % D] -= 0.20
    embed = e32.astype(np.float16)

    lm_head = gen_f16_mat(D, VOCAB, 2246822519, 31, 0.002)
    lm32 = lm_head.astype(np.float32)
    for v in range(VOCAB):
        lm32[(v * 3 + 5) % D, v] += 0.45
        lm32[((v // D) * 197 + v * 11 + 29) % D, v] += 0.35
    lm_head = lm32.astype(np.float16)

    layers = []
    for l in range(LAYERS):
        off = l * 9973
        layers.append(
            {
                "wq": gen_f16_mat(D, D, 2654435761, off + 101, 0.00022),
                "wk": gen_f16_mat(D, KV_DIM, 2246822519, off + 211, 0.00022),
                "wv": gen_f16_mat(D, KV_DIM, 3266489917, off + 307, 0.00022),
                "wo": gen_f16_mat(D, D, 668265263, off + 401, 0.00022),
                "wg": gen_f16_mat(D, D_FF, 374761393, off + 503, 0.00018),
                "wu": gen_f16_mat(D, D_FF, 1597334677, off + 601, 0.00018),
                "wd": gen_f16_mat(D_FF, D, 2869860233, off + 701, 0.00018),
            }
        )

    # Tables RoPE precalculees [MAX_SEQ, HEAD_DIM // 2]
    half_hd = HEAD_DIM // 2
    k = np.arange(half_hd, dtype=np.float64)
    inv_freq = np.power(10000.0, -(2.0 * k) / float(HEAD_DIM))
    pos = np.arange(MAX_SEQ, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    cos_tab = np.cos(ang).astype(np.float16)
    sin_tab = np.sin(ang).astype(np.float16)

    prompt = np.array([(i * 131 + 17) % VOCAB for i in range(PREFILL_LEN)], dtype=np.int64)
    return {
        "embed": embed,
        "lm_head": lm_head,
        "layers": layers,
        "cos": cos_tab,
        "sin": sin_tab,
        "prompt": prompt,
    }


# ---------- Kernels Triton fusionnes (RMSNorm, RoPE+KV-Update, GQA Decode Attention, SwiGLU) ----------
@triton.jit
def rmsnorm_f16_kernel(x_ptr, y_ptr, D_VAL: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D_VAL
    base = row * D_VAL
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    ss = tl.sum(x * x, axis=0)
    inv_rms = tl.rsqrt(ss * (1.0 / D_VAL) + 1e-5)
    tl.store(y_ptr + base + offs, (x * inv_rms).to(tl.float16), mask=mask)


@triton.jit
def rope_kv_write_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    k_cache_ptr,
    v_cache_ptr,
    cos_ptr,
    sin_ptr,
    pos_start,
    T_LEN,
    HALF_HD: tl.constexpr,
):
    # grid = (T_LEN, N_Q) -> threads 0..31 = paires RoPE (2k, 2k+1)
    t = tl.program_id(0)
    h = tl.program_id(1)
    pos = pos_start + t
    k_idx = tl.arange(0, HALF_HD)
    cs = tl.load(cos_ptr + pos * HALF_HD + k_idx).to(tl.float32)
    sn = tl.load(sin_ptr + pos * HALF_HD + k_idx).to(tl.float32)

    q_base = (t * 16 + h) * 64
    q0 = tl.load(q_ptr + q_base + k_idx * 2).to(tl.float32)
    q1 = tl.load(q_ptr + q_base + k_idx * 2 + 1).to(tl.float32)
    tl.store(q_ptr + q_base + k_idx * 2, (q0 * cs - q1 * sn).to(tl.float16))
    tl.store(q_ptr + q_base + k_idx * 2 + 1, (q0 * sn + q1 * cs).to(tl.float16))

    if h < 4:
        kv_base = (t * 4 + h) * 64
        k0 = tl.load(k_ptr + kv_base + k_idx * 2).to(tl.float32)
        k1 = tl.load(k_ptr + kv_base + k_idx * 2 + 1).to(tl.float32)
        v0 = tl.load(v_ptr + kv_base + k_idx * 2)
        v1 = tl.load(v_ptr + kv_base + k_idx * 2 + 1)
        # KV cache layout : [N_KV, MAX_SEQ, HEAD_DIM]
        c_base = (h * 1152 + pos) * 64
        tl.store(k_cache_ptr + c_base + k_idx * 2, (k0 * cs - k1 * sn).to(tl.float16))
        tl.store(k_cache_ptr + c_base + k_idx * 2 + 1, (k0 * sn + k1 * cs).to(tl.float16))
        tl.store(v_cache_ptr + c_base + k_idx * 2, v0)
        tl.store(v_cache_ptr + c_base + k_idx * 2 + 1, v1)


@triton.jit
def gqa_decode_attn_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    out_ptr,
    seq_len,
    BLOCK_S: tl.constexpr,
    HD: tl.constexpr,
):
    # 1 programme par tete Q (16 programmes) -> lit K/V directement sur h//4 sans duplication GQA !
    h = tl.program_id(0)
    kv_h = h // 4
    d_offs = tl.arange(0, HD)
    q = tl.load(q_ptr + h * HD + d_offs).to(tl.float32)

    m_i = -1e20
    l_i = 0.0
    acc = tl.zeros([HD], dtype=tl.float32)
    kv_base = kv_h * 1152 * HD

    for start in range(0, seq_len, BLOCK_S):
        s_offs = start + tl.arange(0, BLOCK_S)
        s_mask = s_offs < seq_len
        ptrs = kv_base + s_offs[:, None] * HD + d_offs[None, :]
        k_blk = tl.load(k_cache_ptr + ptrs, mask=s_mask[:, None], other=0.0).to(tl.float32)
        v_blk = tl.load(v_cache_ptr + ptrs, mask=s_mask[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k_blk * q[None, :], axis=1) * 0.125
        scores = tl.where(s_mask, scores, -1e20)
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
        m_i = m_new

    tl.store(out_ptr + h * HD + d_offs, (acc / l_i).to(tl.float16))


@triton.jit
def swiglu_f16_kernel(g_ptr, u_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g) * u).to(tl.float16)
    tl.store(out_ptr + offs, y, mask=mask)


# ---------- PyTorch helpers ----------
def rmsnorm_torch(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)).half()


def apply_rope_torch(t_in: torch.Tensor, cos_s: torch.Tensor, sin_s: torch.Tensor) -> torch.Tensor:
    # t_in: [T, H, 64], cos_s/sin_s: [T, 32]
    tf = t_in.float().view(t_in.shape[0], t_in.shape[1], 32, 2)
    x0 = tf[..., 0]
    x1 = tf[..., 1]
    c = cos_s.float().unsqueeze(1)
    s = sin_s.float().unsqueeze(1)
    r0 = x0 * c - x1 * s
    r1 = x0 * s + x1 * c
    return torch.stack((r0, r1), dim=-1).reshape_as(t_in).half()


def prefill_torch(x: torch.Tensor, w_gpu: list[dict], k_caches: list[torch.Tensor], v_caches: list[torch.Tensor],
                  cos_d: torch.Tensor, sin_d: torch.Tensor, lm_head: torch.Tensor) -> torch.Tensor:
    t_len = x.shape[0]
    cos_p = cos_d[:t_len]
    sin_p = sin_d[:t_len]
    for l in range(LAYERS):
        w = w_gpu[l]
        h = rmsnorm_torch(x)
        q = apply_rope_torch((h @ w["wq"]).view(t_len, N_Q, HEAD_DIM), cos_p, sin_p)
        k = apply_rope_torch((h @ w["wk"]).view(t_len, N_KV, HEAD_DIM), cos_p, sin_p)
        v = (h @ w["wv"]).view(t_len, N_KV, HEAD_DIM)
        k_caches[l][:, :t_len, :] = k.transpose(0, 1)
        v_caches[l][:, :t_len, :] = v.transpose(0, 1)

        # SDPA causale GQA (enable_gqa=True sans duplication VRAM !)
        q_b = q.transpose(0, 1).unsqueeze(0)  # [1, 16, T, 64]
        k_b = k_caches[l][:, :t_len, :].unsqueeze(0)  # [1, 4, T, 64]
        v_b = v_caches[l][:, :t_len, :].unsqueeze(0)
        attn = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True, enable_gqa=True)
        attn_out = attn.squeeze(0).transpose(0, 1).contiguous().view(t_len, D)
        x = x + (attn_out @ w["wo"])

        h2 = rmsnorm_torch(x)
        ff = (F.silu((h2 @ w["wg"]).float()).half() * (h2 @ w["wu"])) @ w["wd"]
        x = x + ff

    last_h = rmsnorm_torch(x[-1:])
    return (last_h @ lm_head).squeeze(0)


def decode_step_torch(x: torch.Tensor, pos: int, w_gpu: list[dict], k_caches: list[torch.Tensor], v_caches: list[torch.Tensor],
                      cos_d: torch.Tensor, sin_d: torch.Tensor, lm_head: torch.Tensor) -> torch.Tensor:
    cos_p = cos_d[pos : pos + 1]
    sin_p = sin_d[pos : pos + 1]
    seq_len = pos + 1
    for l in range(LAYERS):
        w = w_gpu[l]
        h = rmsnorm_torch(x)
        q = apply_rope_torch((h @ w["wq"]).view(1, N_Q, HEAD_DIM), cos_p, sin_p)
        k = apply_rope_torch((h @ w["wk"]).view(1, N_KV, HEAD_DIM), cos_p, sin_p)
        v = (h @ w["wv"]).view(1, N_KV, HEAD_DIM)
        k_caches[l][:, pos : pos + 1, :] = k.transpose(0, 1)
        v_caches[l][:, pos : pos + 1, :] = v.transpose(0, 1)

        q_b = q.transpose(0, 1).unsqueeze(0)  # [1, 16, 1, 64]
        k_b = k_caches[l][:, :seq_len, :].unsqueeze(0)  # [1, 4, S, 64]
        v_b = v_caches[l][:, :seq_len, :].unsqueeze(0)
        attn = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=False, enable_gqa=True)
        attn_out = attn.squeeze(0).transpose(0, 1).contiguous().view(1, D)
        x = x + (attn_out @ w["wo"])

        h2 = rmsnorm_torch(x)
        ff = (F.silu((h2 @ w["wg"]).float()).half() * (h2 @ w["wu"])) @ w["wd"]
        x = x + ff

    last_h = rmsnorm_torch(x)
    return (last_h @ lm_head).squeeze(0)


# Decode step statique sur KV-cache masque (pour CUDAGraph & torch.compile(reduce-overhead)!)
def decode_step_static_masked(
    tok_id_buf: torch.Tensor,
    pos_idx_buf: torch.Tensor,
    attn_mask_buf: torch.Tensor,
    embed: torch.Tensor,
    w_gpu: list[dict],
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    cos_d: torch.Tensor,
    sin_d: torch.Tensor,
    lm_head: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = embed.index_select(0, tok_id_buf)  # [1, D]
    cos_p = cos_d.index_select(0, pos_idx_buf)  # [1, 32]
    sin_p = sin_d.index_select(0, pos_idx_buf)
    for l in range(LAYERS):
        w = w_gpu[l]
        h = rmsnorm_torch(x)
        q = apply_rope_torch((h @ w["wq"]).view(1, N_Q, HEAD_DIM), cos_p, sin_p)
        k = apply_rope_torch((h @ w["wk"]).view(1, N_KV, HEAD_DIM), cos_p, sin_p)
        v = (h @ w["wv"]).view(1, N_KV, HEAD_DIM)
        k_caches[l].index_copy_(1, pos_idx_buf, k.transpose(0, 1))
        v_caches[l].index_copy_(1, pos_idx_buf, v.transpose(0, 1))

        q_b = q.transpose(0, 1).unsqueeze(0)  # [1, 16, 1, 64]
        k_b = k_caches[l].unsqueeze(0)        # [1, 4, MAX_SEQ, 64]
        v_b = v_caches[l].unsqueeze(0)
        attn = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=attn_mask_buf, enable_gqa=True)
        attn_out = attn.squeeze(0).transpose(0, 1).contiguous().view(1, D)
        x = x + (attn_out @ w["wo"])

        h2 = rmsnorm_torch(x)
        ff = (F.silu((h2 @ w["wg"]).float()).half() * (h2 @ w["wu"])) @ w["wd"]
        x = x + ff

    logits = (rmsnorm_torch(x) @ lm_head).squeeze(0)
    next_tok = torch.argmax(logits).view(1)
    return logits, next_tok


def prefill_triton(x: torch.Tensor, w_gpu: list[dict], k_caches: list[torch.Tensor], v_caches: list[torch.Tensor],
                   cos_d: torch.Tensor, sin_d: torch.Tensor, lm_head: torch.Tensor) -> torch.Tensor:
    t_len = x.shape[0]
    h = torch.empty_like(x)
    for l in range(LAYERS):
        w = w_gpu[l]
        rmsnorm_f16_kernel[(t_len,)](x, h, D_VAL=D, BLOCK_D=1024, num_warps=4)
        q = torch.mm(h, w["wq"])
        k = torch.mm(h, w["wk"])
        v = torch.mm(h, w["wv"])
        rope_kv_write_kernel[(t_len, N_Q)](q, k, v, k_caches[l], v_caches[l], cos_d, sin_d, 0, t_len, HALF_HD=32, num_warps=1)

        q_b = q.view(t_len, N_Q, HEAD_DIM).transpose(0, 1).unsqueeze(0)
        k_b = k_caches[l][:, :t_len, :].unsqueeze(0)
        v_b = v_caches[l][:, :t_len, :].unsqueeze(0)
        attn = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True, enable_gqa=True)
        attn_out = attn.squeeze(0).transpose(0, 1).contiguous().view(t_len, D)
        x = x + torch.mm(attn_out, w["wo"])

        rmsnorm_f16_kernel[(t_len,)](x, h, D_VAL=D, BLOCK_D=1024, num_warps=4)
        g_m = torch.mm(h, w["wg"])
        u_m = torch.mm(h, w["wu"])
        mid = torch.empty_like(g_m)
        n_ff = t_len * D_FF
        swiglu_f16_kernel[(triton.cdiv(n_ff, 256),)](g_m, u_m, mid, n_ff, BLOCK=256)
        x = x + torch.mm(mid, w["wd"])

    last_h = torch.empty((1, D), dtype=torch.float16, device=x.device)
    rmsnorm_f16_kernel[(1,)](x[-1:], last_h, D_VAL=D, BLOCK_D=1024, num_warps=4)
    return torch.mm(last_h, lm_head).squeeze(0)


def decode_step_triton(x: torch.Tensor, pos: int, w_gpu: list[dict], k_caches: list[torch.Tensor], v_caches: list[torch.Tensor],
                       cos_d: torch.Tensor, sin_d: torch.Tensor, lm_head: torch.Tensor,
                       h_buf: torch.Tensor, attn_buf: torch.Tensor, mid_buf: torch.Tensor) -> torch.Tensor:
    seq_len = pos + 1
    for l in range(LAYERS):
        w = w_gpu[l]
        rmsnorm_f16_kernel[(1,)](x, h_buf, D_VAL=D, BLOCK_D=1024, num_warps=4)
        q = torch.mm(h_buf, w["wq"])
        k = torch.mm(h_buf, w["wk"])
        v = torch.mm(h_buf, w["wv"])
        rope_kv_write_kernel[(1, N_Q)](q, k, v, k_caches[l], v_caches[l], cos_d, sin_d, pos, 1, HALF_HD=32, num_warps=1)
        gqa_decode_attn_kernel[(N_Q,)](q, k_caches[l], v_caches[l], attn_buf, seq_len, BLOCK_S=64, HD=64, num_warps=4)
        x = x + torch.mm(attn_buf, w["wo"])

        rmsnorm_f16_kernel[(1,)](x, h_buf, D_VAL=D, BLOCK_D=1024, num_warps=4)
        g_m = torch.mm(h_buf, w["wg"])
        u_m = torch.mm(h_buf, w["wu"])
        swiglu_f16_kernel[(triton.cdiv(D_FF, 256),)](g_m, u_m, mid_buf, D_FF, BLOCK=256)
        x = x + torch.mm(mid_buf, w["wd"])

    rmsnorm_f16_kernel[(1,)](x, h_buf, D_VAL=D, BLOCK_D=1024, num_warps=4)
    return torch.mm(h_buf, lm_head).squeeze(0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eager", "compile", "cudagraph", "triton"], default="eager")
    args = ap.parse_args()

    device = torch.device("cuda")
    wm = build_model_weights_np()
    embed = torch.from_numpy(wm["embed"]).to(device)
    lm_head = torch.from_numpy(wm["lm_head"]).to(device)
    cos_d = torch.from_numpy(wm["cos"]).to(device)
    sin_d = torch.from_numpy(wm["sin"]).to(device)
    prompt_d = torch.from_numpy(wm["prompt"]).to(device)
    w_gpu = [{k: torch.from_numpy(v).to(device) for k, v in ldict.items()} for ldict in wm["layers"]]

    k_caches = [torch.zeros((N_KV, MAX_SEQ, HEAD_DIM), dtype=torch.float16, device=device) for _ in range(LAYERS)]
    v_caches = [torch.zeros((N_KV, MAX_SEQ, HEAD_DIM), dtype=torch.float16, device=device) for _ in range(LAYERS)]

    cold_compile_s = 0.0
    h_buf = torch.empty((1, D), dtype=torch.float16, device=device)
    attn_buf = torch.empty((1, D), dtype=torch.float16, device=device)
    mid_buf = torch.empty((1, D_FF), dtype=torch.float16, device=device)

    # Preparation / Warmup selon le mode
    if args.mode == "compile":
        torch._dynamo.reset()
        compiled_prefill = torch.compile(prefill_torch, mode="default")
        compiled_decode = torch.compile(decode_step_static_masked, mode="reduce-overhead")
        tok_buf = torch.zeros((1,), dtype=torch.long, device=device)
        pos_buf = torch.tensor([PREFILL_LEN], dtype=torch.long, device=device)
        mask_buf = torch.zeros((1, 1, 1, MAX_SEQ), dtype=torch.bool, device=device)
        mask_buf[..., : PREFILL_LEN + 1] = True
        t_c = time.perf_counter()
        _ = compiled_prefill(embed.index_select(0, prompt_d), w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
        _ = compiled_decode(tok_buf, pos_buf, mask_buf, embed, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
        torch.cuda.synchronize()
        cold_compile_s = time.perf_counter() - t_c
        for _ in range(2):
            _ = compiled_decode(tok_buf, pos_buf, mask_buf, embed, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
        torch.cuda.synchronize()

    elif args.mode == "cudagraph":
        tok_buf = torch.zeros((1,), dtype=torch.long, device=device)
        pos_buf = torch.tensor([PREFILL_LEN], dtype=torch.long, device=device)
        mask_buf = torch.zeros((1, 1, 1, MAX_SEQ), dtype=torch.bool, device=device)
        mask_buf[..., : PREFILL_LEN + 1] = True
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = decode_step_static_masked(tok_buf, pos_buf, mask_buf, embed, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        t_c = time.perf_counter()
        g_dec = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dec, stream=s):
            logits_out, next_tok_out = decode_step_static_masked(
                tok_buf, pos_buf, mask_buf, embed, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head
            )
        torch.cuda.synchronize()
        cold_compile_s = time.perf_counter() - t_c
        # Chauffe prefill
        _ = prefill_torch(embed.index_select(0, prompt_d), w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
        torch.cuda.synchronize()

    elif args.mode == "triton":
        t_c = time.perf_counter()
        _ = prefill_triton(embed.index_select(0, prompt_d), w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
        _ = decode_step_triton(embed[:1], PREFILL_LEN, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head, h_buf, attn_buf, mid_buf)
        torch.cuda.synchronize()
        cold_compile_s = time.perf_counter() - t_c
    else:
        _ = prefill_torch(embed.index_select(0, prompt_d), w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
        _ = decode_step_torch(embed[:1], PREFILL_LEN, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
        torch.cuda.synchronize()

    # Reset caches & VRAM stats pour la mesure officielle
    for l in range(LAYERS):
        k_caches[l].zero_()
        v_caches[l].zero_()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    # 1. PREFILL (TTFT)
    ev_ps = torch.cuda.Event(enable_timing=True)
    ev_pe = torch.cuda.Event(enable_timing=True)
    ev_ps.record()
    x_prefill = embed.index_select(0, prompt_d)
    if args.mode == "triton":
        first_logits = prefill_triton(x_prefill, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
    elif args.mode == "compile":
        first_logits = compiled_prefill(x_prefill, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
    else:
        first_logits = prefill_torch(x_prefill, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
    first_tok = int(torch.argmax(first_logits).item())
    ev_pe.record()
    torch.cuda.synchronize()
    ttft_ms = ev_ps.elapsed_time(ev_pe)

    generated: list[int] = [first_tok]
    last_logits = first_logits

    # 2. DECODE (128 tokens)
    ev_ds = torch.cuda.Event(enable_timing=True)
    ev_de = torch.cuda.Event(enable_timing=True)
    if args.mode in ("compile", "cudagraph"):
        mask_buf.zero_()
        mask_buf[..., :PREFILL_LEN] = True
        tok_buf.fill_(first_tok)

    ev_ds.record()
    cur_tok = first_tok
    for step in range(DECODE_STEPS):
        pos = PREFILL_LEN + step
        if args.mode == "cudagraph":
            pos_buf.fill_(pos)
            mask_buf[0, 0, 0, pos] = True
            g_dec.replay()
            tok_buf.copy_(next_tok_out)
            cur_tok = int(next_tok_out.item())
            last_logits = logits_out
        elif args.mode == "compile":
            pos_buf.fill_(pos)
            mask_buf[0, 0, 0, pos] = True
            logits_c, next_c = compiled_decode(tok_buf, pos_buf, mask_buf, embed, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
            tok_buf.copy_(next_c)
            cur_tok = int(next_c.item())
            last_logits = logits_c
        elif args.mode == "triton":
            x_tok = embed[cur_tok : cur_tok + 1]
            last_logits = decode_step_triton(x_tok, pos, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head, h_buf, attn_buf, mid_buf)
            cur_tok = int(torch.argmax(last_logits).item())
        else:
            x_tok = embed[cur_tok : cur_tok + 1]
            last_logits = decode_step_torch(x_tok, pos, w_gpu, k_caches, v_caches, cos_d, sin_d, lm_head)
            cur_tok = int(torch.argmax(last_logits).item())
        generated.append(cur_tok)
    ev_de.record()
    torch.cuda.synchronize()
    decode_ms = ev_ds.elapsed_time(ev_de)

    tpot_ms = decode_ms / float(DECODE_STEPS)
    tok_s = 1000.0 / tpot_ms
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    # Bande passante effective Decode : lecture poids 12 couches + lm_head + KV cache moyen
    weight_bytes = (LAYERS * (D * D * 2 + D * KV_DIM * 2 + D * D_FF * 3) + D * VOCAB) * 2
    kv_bytes = LAYERS * 2 * N_KV * (PREFILL_LEN + DECODE_STEPS // 2) * HEAD_DIM * 2
    eff_gbs = (weight_bytes + kv_bytes) / (tpot_ms * 1e6)

    # Empreinte deterministe : hash exact des 129 token IDs + L2/sum des logits finaux
    tok_hash = 0xCBF29CE484222325
    for tid in generated:
        tok_hash = ((tok_hash ^ tid) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    ll64 = last_logits.float().cpu().numpy().astype(np.float64)
    l2 = float(np.sqrt(np.sum(ll64 * ll64)))
    top_v = float(np.max(ll64))

    lang_map = {
        "eager": "torch_eager",
        "compile": "torch_compile",
        "cudagraph": "torch_cudagraph",
        "triton": "python_triton",
    }
    print(
        f"EXTRA|ttft_ms={ttft_ms:.3f}|tpot_ms={tpot_ms:.4f}|tok_s={tok_s:.2f}|eff_gbs={eff_gbs:.2f}"
        f"|cold_compile_s={cold_compile_s:.4f}|tok_hash={tok_hash & 0xFFFFFFFF}"
    )
    print(
        f"RESULT|exercise=ex09_llm_prefill_decode|lang={lang_map[args.mode]}"
        f"|kernel_ms={tpot_ms:.6f}|e2e_ms={ttft_ms + decode_ms:.6f}|vram_mb={vram_mb:.2f}"
        f"|metric_name=tok/s|metric_val={tok_s:.2f}"
        f"|checksum=fp:{float(tok_hash & 0xFFFFFFFF):.1f}:{l2:.4f}:{top_v:.5f}:{float(generated[0]):.1f}:{float(generated[-1]):.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
