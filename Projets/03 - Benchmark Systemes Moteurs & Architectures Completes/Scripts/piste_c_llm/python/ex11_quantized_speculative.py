#!/usr/bin/env python3
"""
LAB-03 Piste C - EX11 : Inference LLM Quantifiee (FP16, INT8 W8A16, INT4 Q4_0) & Decodage Speculatif (K=4).
Modele complet 12 couches (~352M params : D=1536, 12Q/4KV head_dim=128, D_FF=4096, VOCAB=16384).
Modes : torch_fp16 | torch_q4_dequant | triton_w8a16 | triton_q4 | triton_q4_spec
"""

from __future__ import annotations

import argparse
import math
import time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

LAYERS = 12
D = 1536
N_Q = 12
N_KV = 4
GQA = N_Q // N_KV  # 3
HEAD_DIM = 128
KV_DIM = N_KV * HEAD_DIM  # 512
D_FF = 4096
VOCAB = 16384
GROUP_SIZE = 32
PREFILL_LEN = 128
DECODE_STEPS = 64
MAX_SEQ = PREFILL_LEN + DECODE_STEPS + 8  # 200
EPS = 1e-5
INV_SQRT_HD = 1.0 / math.sqrt(HEAD_DIM)
SPEC_K = 4


def gen_mat_f16_gpu(rows: int, cols: int, mul: int, seed_off: int, scale: float, device: torch.device) -> torch.Tensor:
    """Genere exactement la meme matrice FP16 [rows, cols] que Rust (LCG deterministe)."""
    n = rows * cols
    idx = torch.arange(n, device=device, dtype=torch.int64) + seed_off
    h = ((idx * mul) & 0xFFFFFFFF) >> 24
    vals = (h.to(torch.float32) - 128.0) * scale
    return vals.view(rows, cols).to(torch.float16).contiguous()


def quantize_w8a16_gpu(w_f16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantification symetrique INT8 groupe 32 : qdata [N, K] int8, scales [N, K/32] fp16."""
    N, K = w_f16.shape
    wf = w_f16.float().view(N, K // GROUP_SIZE, GROUP_SIZE)
    amax = wf.abs().amax(dim=-1).clamp(min=1e-7)
    scales = (amax / 127.0).to(torch.float16)
    inv_s = 1.0 / scales.float().unsqueeze(-1)
    q = torch.floor(wf * inv_s + 0.5).clamp(-127.0, 127.0).to(torch.int8).view(N, K).contiguous()
    return q, scales.contiguous()


def quantize_q4_0_gpu(w_f16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantification symetrique INT4 Q4_0 groupe 32 : qdata [N, K/2] uint8, scales [N, K/32] fp16."""
    N, K = w_f16.shape
    wf = w_f16.float().view(N, K // GROUP_SIZE, GROUP_SIZE)
    amax = wf.abs().amax(dim=-1).clamp(min=1e-7)
    scales = (amax / 7.0).to(torch.float16)
    inv_s = 1.0 / scales.float().unsqueeze(-1)
    q = torch.floor(wf * inv_s + 0.5).clamp(-8.0, 7.0).to(torch.int32) + 8  # 0..15
    q = q.view(N, K // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, scales.contiguous()


def dequantize_q4_0_torch(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantification naive PyTorch en VRAM (cree un tenseur FP16 complet avant F.linear)."""
    N, half_k = packed.shape
    K = half_k * 2
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    unpacked = torch.stack((lo, hi), dim=-1).view(N, K // GROUP_SIZE, GROUP_SIZE)
    return (unpacked.to(torch.float16) * scales.unsqueeze(-1)).view(N, K)


# ---------- Kernels Triton W8A16 & Q4_0 (decompression a la volee en registres, B=1 et B=5) ----------
@triton.jit
def _gemv_w8a16_kernel(
    x_ptr, q_ptr, s_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # multiple de 32
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    k_sub = tl.arange(0, BLOCK_K)
    g_per_blk: tl.constexpr = BLOCK_K // 32

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    x_row = x_ptr + pid_m * K
    num_g = K // 32

    for k0 in range(0, K, BLOCK_K):
        x_val = tl.load(x_row + k0 + k_sub).to(tl.float32)  # [BLOCK_K]
        q_val = tl.load(q_ptr + n_offs[:, None] * K + (k0 + k_sub)[None, :], mask=n_mask[:, None], other=0).to(tl.float32)
        g_idx = (k0 // 32) + (k_sub // 32)
        s_val = tl.load(s_ptr + n_offs[:, None] * num_g + g_idx[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(q_val * s_val * x_val[None, :], axis=1)

    tl.store(out_ptr + pid_m * N + n_offs, acc.to(tl.float16), mask=n_mask)


@triton.jit
def _gemv_q4_0_kernel(
    x_ptr, p_ptr, s_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K_BYTES: tl.constexpr,  # en octets (1 octet = 2 poids), multiple de 16 (1 groupe = 16 octets)
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    b_sub = tl.arange(0, BLOCK_K_BYTES)
    half_k = K // 2
    num_g = K // 32

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    x_row = x_ptr + pid_m * K

    for b0 in range(0, half_k, BLOCK_K_BYTES):
        b_idx = b0 + b_sub
        packed = tl.load(p_ptr + n_offs[:, None] * half_k + b_idx[None, :], mask=n_mask[:, None], other=0)
        lo = ((packed & 0x0F).to(tl.int32) - 8).to(tl.float32)
        hi = (((packed >> 4) & 0x0F).to(tl.int32) - 8).to(tl.float32)
        g_idx = b_idx // 16
        sc = tl.load(s_ptr + n_offs[:, None] * num_g + g_idx[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
        x_lo = tl.load(x_row + b_idx * 2).to(tl.float32)
        x_hi = tl.load(x_row + b_idx * 2 + 1).to(tl.float32)
        acc += tl.sum(sc * (lo * x_lo[None, :] + hi * x_hi[None, :]), axis=1)

    tl.store(out_ptr + pid_m * N + n_offs, acc.to(tl.float16), mask=n_mask)


@triton.jit
def _gemm_q4_0_batch5_kernel(
    x_ptr, p_ptr, s_ptr, out_ptr,
    N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K_BYTES: tl.constexpr,
):
    """Lit les poids Q4_0 UNE SEULE FOIS depuis VRAM et projette les 5 tokens speculatifs (K+1=5) en registres !"""
    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    b_sub = tl.arange(0, BLOCK_K_BYTES)
    half_k = K // 2
    num_g = K // 32

    acc0 = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc4 = tl.zeros([BLOCK_N], dtype=tl.float32)

    for b0 in range(0, half_k, BLOCK_K_BYTES):
        b_idx = b0 + b_sub
        packed = tl.load(p_ptr + n_offs[:, None] * half_k + b_idx[None, :], mask=n_mask[:, None], other=0)
        lo = ((packed & 0x0F).to(tl.int32) - 8).to(tl.float32)
        hi = (((packed >> 4) & 0x0F).to(tl.int32) - 8).to(tl.float32)
        g_idx = b_idx // 16
        sc = tl.load(s_ptr + n_offs[:, None] * num_g + g_idx[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
        w_lo = sc * lo
        w_hi = sc * hi

        k_lo = b_idx * 2
        k_hi = k_lo + 1
        acc0 += tl.sum(w_lo * tl.load(x_ptr + 0 * K + k_lo).to(tl.float32)[None, :] + w_hi * tl.load(x_ptr + 0 * K + k_hi).to(tl.float32)[None, :], axis=1)
        acc1 += tl.sum(w_lo * tl.load(x_ptr + 1 * K + k_lo).to(tl.float32)[None, :] + w_hi * tl.load(x_ptr + 1 * K + k_hi).to(tl.float32)[None, :], axis=1)
        acc2 += tl.sum(w_lo * tl.load(x_ptr + 2 * K + k_lo).to(tl.float32)[None, :] + w_hi * tl.load(x_ptr + 2 * K + k_hi).to(tl.float32)[None, :], axis=1)
        acc3 += tl.sum(w_lo * tl.load(x_ptr + 3 * K + k_lo).to(tl.float32)[None, :] + w_hi * tl.load(x_ptr + 3 * K + k_hi).to(tl.float32)[None, :], axis=1)
        acc4 += tl.sum(w_lo * tl.load(x_ptr + 4 * K + k_lo).to(tl.float32)[None, :] + w_hi * tl.load(x_ptr + 4 * K + k_hi).to(tl.float32)[None, :], axis=1)

    tl.store(out_ptr + 0 * N + n_offs, acc0.to(tl.float16), mask=n_mask)
    tl.store(out_ptr + 1 * N + n_offs, acc1.to(tl.float16), mask=n_mask)
    tl.store(out_ptr + 2 * N + n_offs, acc2.to(tl.float16), mask=n_mask)
    tl.store(out_ptr + 3 * N + n_offs, acc3.to(tl.float16), mask=n_mask)
    tl.store(out_ptr + 4 * N + n_offs, acc4.to(tl.float16), mask=n_mask)


def linear_quant(x: torch.Tensor, w_obj, fmt: str) -> torch.Tensor:
    M, K = x.shape
    if fmt == "fp16":
        return F.linear(x, w_obj)
    elif fmt == "torch_q4_dequant":
        packed, scales = w_obj
        w_f16 = dequantize_q4_0_torch(packed, scales)
        return F.linear(x, w_f16)
    elif fmt == "triton_w8a16":
        q, sc = w_obj
        N = q.shape[0]
        out = torch.empty((M, N), dtype=torch.float16, device=x.device)
        BN = 16
        BK = 128
        _gemv_w8a16_kernel[(triton.cdiv(N, BN), M)](x, q, sc, out, M, N, K, BLOCK_N=BN, BLOCK_K=BK)
        return out
    else:  # triton_q4
        packed, sc = w_obj
        N = packed.shape[0]
        out = torch.empty((M, N), dtype=torch.float16, device=x.device)
        BN = 16
        BKB = 64  # 64 octets = 128 poids = 4 groupes Q4_0
        if M == 5:
            _gemm_q4_0_batch5_kernel[(triton.cdiv(N, BN),)](x, packed, sc, out, N, K, BLOCK_N=BN, BLOCK_K_BYTES=BKB)
        else:
            _gemv_q4_0_kernel[(triton.cdiv(N, BN), M)](x, packed, sc, out, M, N, K, BLOCK_N=BN, BLOCK_K_BYTES=BKB)
        return out


def rmsnorm(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)).half()


def apply_rope(t: torch.Tensor, cos_s: torch.Tensor, sin_s: torch.Tensor) -> torch.Tensor:
    # t: [T, H, 128], cos_s/sin_s: [T, 64]
    tf = t.float().view(t.shape[0], t.shape[1], HEAD_DIM // 2, 2)
    c = cos_s.float().unsqueeze(1)
    s = sin_s.float().unsqueeze(1)
    r0 = tf[..., 0] * c - tf[..., 1] * s
    r1 = tf[..., 0] * s + tf[..., 1] * c
    return torch.stack((r0, r1), dim=-1).reshape_as(t).half()


def build_model_and_ref_logits(fmt: str, device: torch.device):
    """Construit le modele 12 couches (~352M params) dans le format cible sans depasser la VRAM cible,
    et calcule simultanement les logits FP16 de reference du dernier token prefill pour la divergence KL."""
    # Embed [VOCAB, D] FP16 aligne sur 4 coordonnees uniques (incluant bande u//D -> 0 collision sur 16384 tokens !)
    embed = gen_mat_f16_gpu(VOCAB, D, 2654435761, 17, 0.003, device)
    e32 = embed.float()
    v_idx = torch.arange(VOCAB, device=device)
    nxt = (v_idx * 257 + 19) % VOCAB
    nb = nxt // D
    for mul_c, off_c, b_mul in ((13, 7, 0), (29, 41, 137), (43, 83, 311), (59, 131, 577)):
        e32[v_idx, (nxt * mul_c + off_c + nb * b_mul) % D] += 1.0
    embed = e32.half().contiguous()

    # Tables RoPE [MAX_SEQ, 64]
    half_hd = HEAD_DIM // 2
    k_idx = torch.arange(half_hd, dtype=torch.float64, device=device)
    inv_freq = torch.pow(10000.0, -(2.0 * k_idx) / float(HEAD_DIM))
    pos = torch.arange(MAX_SEQ, dtype=torch.float64, device=device)[:, None]
    ang = pos * inv_freq[None, :]
    cos_tab = torch.cos(ang).to(torch.float16).contiguous()
    sin_tab = torch.sin(ang).to(torch.float16).contiguous()

    prompt = torch.tensor([(i * 131 + 17) % VOCAB for i in range(PREFILL_LEN)], dtype=torch.int64, device=device)

    # Passe FP16 couche par couche pendant la construction pour reference KL exacte a cout VRAM nul !
    x_ref = embed.index_select(0, prompt)  # [128, 1536]
    cos_p = cos_tab[:PREFILL_LEN]
    sin_p = sin_tab[:PREFILL_LEN]

    def pack_w(wf: torch.Tensor):
        if fmt == "fp16":
            return wf
        elif fmt == "triton_w8a16":
            return quantize_w8a16_gpu(wf)
        else:
            return quantize_q4_0_gpu(wf)

    layers = []
    for l in range(LAYERS):
        off = l * 9973
        wq = gen_mat_f16_gpu(D, D, 2654435761, off + 101, 0.00018, device)
        wk = gen_mat_f16_gpu(KV_DIM, D, 2246822519, off + 211, 0.00018, device)
        wv = gen_mat_f16_gpu(KV_DIM, D, 3266489917, off + 307, 0.00018, device)
        wo = gen_mat_f16_gpu(D, D, 668265263, off + 401, 0.00018, device)
        wg = gen_mat_f16_gpu(D_FF, D, 374761393, off + 503, 0.00014, device)
        wu = gen_mat_f16_gpu(D_FF, D, 1597334677, off + 601, 0.00014, device)
        wd = gen_mat_f16_gpu(D, D_FF, 2869860233, off + 701, 0.00014, device)

        # Reference FP16 sur le prefill
        h = rmsnorm(x_ref)
        q = apply_rope(F.linear(h, wq).view(PREFILL_LEN, N_Q, HEAD_DIM), cos_p, sin_p)
        k = apply_rope(F.linear(h, wk).view(PREFILL_LEN, N_KV, HEAD_DIM), cos_p, sin_p)
        v = F.linear(h, wv).view(PREFILL_LEN, N_KV, HEAD_DIM)
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            is_causal=True,
            enable_gqa=True,
        ).squeeze(0).transpose(0, 1).contiguous().view(PREFILL_LEN, D)
        x_ref = x_ref + F.linear(attn, wo)
        h2 = rmsnorm(x_ref)
        ff = F.linear(F.silu(F.linear(h2, wg).float()).half() * F.linear(h2, wu), wd)
        x_ref = x_ref + ff

        layers.append({
            "wq": pack_w(wq), "wk": pack_w(wk), "wv": pack_w(wv), "wo": pack_w(wo),
            "wg": pack_w(wg), "wu": pack_w(wu), "wd": pack_w(wd),
        })
        del wq, wk, wv, wo, wg, wu, wd

    lm_f16 = gen_mat_f16_gpu(VOCAB, D, 2246822519, 31, 0.0010, device)
    lm32 = lm_f16.float()
    vb = v_idx // D
    for mul_c, off_c, b_mul in ((13, 7, 0), (29, 41, 137), (43, 83, 311), (59, 131, 577)):
        lm32[v_idx, (v_idx * mul_c + off_c + vb * b_mul) % D] += 1.50
    lm_f16 = lm32.half().contiguous()

    ref_logits_prefill = F.linear(rmsnorm(x_ref[-1:]), lm_f16).squeeze(0).float().clone()
    lm_packed = pack_w(lm_f16)
    del lm_f16, lm32, x_ref
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    return embed, lm_packed, layers, cos_tab, sin_tab, prompt, ref_logits_prefill


def forward_tokens(
    tok_ids: torch.Tensor,
    pos_start: int,
    embed: torch.Tensor,
    lm_head,
    layers: list[dict],
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    fmt: str,
) -> torch.Tensor:
    """Forward pour T tokens (T=128 prefill, T=1 decode, ou T=5 verification speculative K=4)."""
    T = tok_ids.shape[0]
    x = embed.index_select(0, tok_ids)
    cos_s = cos_tab[pos_start : pos_start + T]
    sin_s = sin_tab[pos_start : pos_start + T]
    end_pos = pos_start + T

    for l in range(LAYERS):
        w = layers[l]
        h = rmsnorm(x)
        q = apply_rope(linear_quant(h, w["wq"], fmt).view(T, N_Q, HEAD_DIM), cos_s, sin_s)
        k = apply_rope(linear_quant(h, w["wk"], fmt).view(T, N_KV, HEAD_DIM), cos_s, sin_s)
        v = linear_quant(h, w["wv"], fmt).view(T, N_KV, HEAD_DIM)
        k_caches[l][:, pos_start:end_pos, :] = k.transpose(0, 1)
        v_caches[l][:, pos_start:end_pos, :] = v.transpose(0, 1)

        q_b = q.transpose(0, 1).unsqueeze(0)  # [1, 12, T, 128]
        k_b = k_caches[l][:, :end_pos, :].unsqueeze(0)  # [1, 4, end_pos, 128]
        v_b = v_caches[l][:, :end_pos, :].unsqueeze(0)
        if T == 1:
            attn = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=False, enable_gqa=True)
        elif pos_start == 0:
            attn = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True, enable_gqa=True)
        else:
            # Masque causal explicite pour verification speculative [T=5, end_pos]
            q_pos = torch.arange(pos_start, end_pos, device=x.device)[:, None]
            k_pos = torch.arange(0, end_pos, device=x.device)[None, :]
            mask = k_pos <= q_pos
            attn = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=mask, enable_gqa=True)
        attn_out = attn.squeeze(0).transpose(0, 1).contiguous().view(T, D)
        x = x + linear_quant(attn_out, w["wo"], fmt)

        h2 = rmsnorm(x)
        g = linear_quant(h2, w["wg"], fmt)
        u = linear_quant(h2, w["wu"], fmt)
        ff = linear_quant(F.silu(g.float()).half() * u, w["wd"], fmt)
        x = x + ff

    if T == 1:
        return linear_quant(rmsnorm(x), lm_head, fmt).squeeze(0)
    elif pos_start == 0:
        return linear_quant(rmsnorm(x[-1:]), lm_head, fmt).squeeze(0)
    else:
        return linear_quant(rmsnorm(x), lm_head, fmt)  # [T=5, VOCAB]


def kl_divergence(logits_ref: torch.Tensor, logits_q: torch.Tensor) -> float:
    p = F.softmax(logits_ref.float(), dim=-1)
    log_p = F.log_softmax(logits_ref.float(), dim=-1)
    log_q = F.log_softmax(logits_q.float(), dim=-1)
    return float(torch.sum(p * (log_p - log_q)).clamp(min=0.0).item())


def run_standard_decode(embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, prompt, fmt, device):
    logits0 = forward_tokens(prompt, 0, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, fmt)
    first_tok = int(torch.argmax(logits0).item())
    tokens = [first_tok]
    cur_tok = first_tok

    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    last_logits = logits0
    for step in range(DECODE_STEPS):
        t_in = torch.tensor([cur_tok], dtype=torch.int64, device=device)
        last_logits = forward_tokens(t_in, PREFILL_LEN + step, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, fmt)
        cur_tok = int(torch.argmax(last_logits).item())
        tokens.append(cur_tok)
    torch.cuda.synchronize()
    dec_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    return dec_ms, tokens, logits0, last_logits


def run_speculative_decode(
    alpha: float,
    target_tokens: list[int],
    embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, prompt, fmt, device,
) -> tuple[float, list[int], int, int]:
    """Decodage speculatif K=4 avec verification parallele batch=5 + rollback KV-Cache sur rejet."""
    logits0 = forward_tokens(prompt, 0, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, fmt)
    first_tok = int(torch.argmax(logits0).item())
    emitted = [first_tok]
    kv_pos = PREFILL_LEN
    n_done = 0  # nombre de tokens decodes apres first_tok (objectif = DECODE_STEPS)
    rng_state = 0x9E3779B97F4A7C15 ^ int(alpha * 10000)
    verify_calls = 0
    rollbacks = 0

    def next_u01() -> float:
        nonlocal rng_state
        rng_state = (rng_state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = rng_state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return (z >> 11) / float(1 << 53)

    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    while n_done < DECODE_STEPS:
        # Draft deterministe propose K=4 candidats avec taux d'acceptation controle alpha
        draft = []
        for j in range(SPEC_K):
            idx = n_done + 1 + j
            true_tok = target_tokens[idx] if idx < len(target_tokens) else target_tokens[-1]
            if next_u01() < alpha:
                draft.append(true_tok)
            else:
                draft.append((true_tok + 17) % VOCAB)

        # Verification en 1 seul appel batch M = K+1 = 5 : [last_committed, d0, d1, d2, d3]
        batch_toks = torch.tensor([emitted[-1]] + draft, dtype=torch.int64, device=device)
        logits_5 = forward_tokens(batch_toks, kv_pos, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, fmt)
        preds = torch.argmax(logits_5, dim=-1).tolist()
        verify_calls += 1

        accepted = 0
        rejected = False
        for j in range(SPEC_K):
            t_j = preds[j]
            emitted.append(t_j)
            n_done += 1
            if n_done >= DECODE_STEPS:
                kv_pos += j + 1
                rejected = True
                break
            if t_j == draft[j]:
                accepted += 1
            else:
                # Rejet -> rollback KV-Cache au dernier token valide !
                kv_pos += j + 1
                rollbacks += 1
                rejected = True
                break
        if not rejected:
            # Tous les 4 candidats acceptes -> bonus token preds[4] (5 tokens emis en 1 passe !)
            emitted.append(preds[SPEC_K])
            n_done += 1
            kv_pos += SPEC_K + 1

    torch.cuda.synchronize()
    spec_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    assert emitted[: DECODE_STEPS + 1] == target_tokens[: DECODE_STEPS + 1], (
        f"Echec equivalence speculative alpha={alpha}!"
    )
    return spec_ms, emitted, verify_calls, rollbacks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["torch_fp16", "torch_q4_dequant", "triton_w8a16", "triton_q4", "triton_q4_spec"],
        required=True,
    )
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args()

    device = torch.device("cuda")
    fmt = "fp16" if args.mode == "torch_fp16" else ("triton_q4" if args.mode == "triton_q4_spec" else args.mode)

    embed, lm_head, layers, cos_tab, sin_tab, prompt, ref_logits = build_model_and_ref_logits(fmt, device)
    k_caches = [torch.zeros((N_KV, MAX_SEQ, HEAD_DIM), dtype=torch.float16, device=device) for _ in range(LAYERS)]
    v_caches = [torch.zeros((N_KV, MAX_SEQ, HEAD_DIM), dtype=torch.float16, device=device) for _ in range(LAYERS)]

    # Warmup
    for _ in range(args.warmup):
        _, target_toks, _, _ = run_standard_decode(embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, prompt, fmt, device)
        if args.mode == "triton_q4_spec":
            run_speculative_decode(0.75, target_toks, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, prompt, fmt, device)

    dec_ms, target_toks, logits0, last_logits = run_standard_decode(
        embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, prompt, fmt, device
    )
    kl = 0.0 if fmt == "fp16" else kl_divergence(ref_logits, logits0)
    argmax_match = 1 if int(torch.argmax(ref_logits).item()) == target_toks[0] else 0

    tpot_ms = dec_ms / DECODE_STEPS
    tok_s = 1000.0 / tpot_ms

    # Octets lus par token de decode (poids 12 couches + lm_head + KV moyen)
    n_lin_params = LAYERS * (2 * D * D + 2 * D * KV_DIM + 3 * D * D_FF) + VOCAB * D
    bpp = 2.0 if fmt == "fp16" else (1.0625 if fmt == "triton_w8a16" else 0.5625)
    kv_bytes = LAYERS * 2 * N_KV * (PREFILL_LEN + DECODE_STEPS // 2) * HEAD_DIM * 2
    bytes_per_tok = n_lin_params * bpp + kv_bytes
    eff_gbs = bytes_per_tok / (tpot_ms * 1e6)

    spec_50 = spec_75 = spec_90 = 0.0
    spec_eq = 1
    if args.mode == "triton_q4_spec":
        ms50, _, _, _ = run_speculative_decode(0.50, target_toks, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, prompt, fmt, device)
        ms75, _, _, _ = run_speculative_decode(0.75, target_toks, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, prompt, fmt, device)
        ms90, _, _, _ = run_speculative_decode(0.90, target_toks, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, prompt, fmt, device)
        spec_50 = DECODE_STEPS / (ms50 / 1000.0)
        spec_75 = DECODE_STEPS / (ms75 / 1000.0)
        spec_90 = DECODE_STEPS / (ms90 / 1000.0)
        # Metrique principale du mode speculatif : alpha = 0.75 (regime realiste draft/target)
        tok_s = spec_75
        tpot_ms = 1000.0 / tok_s
        dec_ms = ms75

    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    l2 = float(torch.linalg.vector_norm(last_logits.float()).item())
    top_v = float(last_logits.float().max().item())
    tok_hash = 0xCBF29CE484222325
    for tid in target_toks:
        tok_hash = ((tok_hash ^ tid) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF

    # Checksum encodant le format (FP16 vs W8A16 vs Q4_0 valides par groupe de format !)
    fmt_tag = "fp16" if fmt == "fp16" else ("w8a16" if fmt == "triton_w8a16" else "q4")
    chk = f"fp:{float(tok_hash & 0xFFFFFFFF):.1f}:{l2:.4f}:{top_v:.5f}:{float(target_toks[0]):.1f}:{float(target_toks[-1]):.1f}"
    print(
        f"RESULT|exercise=ex11_quantized_speculative|lang={args.mode}"
        f"|kernel_ms={tpot_ms:.4f}|e2e_ms={dec_ms:.4f}"
        f"|vram_mb={vram_mb:.2f}|metric_name=tok/s|metric_val={tok_s:.2f}"
        f"|checksum={chk}"
    )
    print(
        f"EXTRA|fmt={fmt_tag}|tok_s={tok_s:.2f}|tpot_ms={tpot_ms:.4f}|eff_gbs={eff_gbs:.2f}"
        f"|kl_div={kl:.6f}|argmax_eq={argmax_match}|spec50={spec_50:.2f}|spec75={spec_75:.2f}"
        f"|spec90={spec_90:.2f}|spec_eq={spec_eq}|tok_hash={tok_hash & 0xFFFFFFFF}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
