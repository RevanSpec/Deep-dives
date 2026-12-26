#!/usr/bin/env python3
"""
LAB-03 Piste C - EX10 : KV-Cache Pagine (PagedAttention) & Continuous Batching sous 6 GiB VRAM.
Modes : torch_padded | torch_paged | triton_paged
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl

# Architecture KV Llama-3-8B style (24 couches, GQA 4:1 : 32 Q heads / 8 KV heads, D=128)
# 1 token K+V sur 24 couches (FP16) = 24 * 2 * 8 * 128 * 2 B = 96 KiB
# 1 bloc physique de 16 tokens = 1.5 MiB
# 1 slot contigu padde a 2048 tokens = 192 MiB -> 32 requetes = 6144 MiB (6.0 GiB -> OOM sous 5 GiB !)
# Budget KV-Cache sous plafond 5.0 GiB (apres ~3.56 GiB poids modele 7B-Q4) = 1440 MiB = 960 blocs (ou 768 blocs en pression)
N_LAYERS = 24
N_Q_HEADS = 32
N_KV_HEADS = 8
GQA_RATIO = N_Q_HEADS // N_KV_HEADS
HEAD_DIM = 128
BLOCK_SIZE = 16
MAX_SEQ_LEN = 2048
MAX_BLOCKS_PER_SEQ = MAX_SEQ_LEN // BLOCK_SIZE  # 128
TABLE_SIZE = 2048

# Pool physique fixe : 800 blocs = 1200 MiB (simule budget KV libre sous plafond 5 GiB avec poids 7B-Q4 ~3.8 GiB)
# Permet ~25+ sequences actives en PagedAttention avec vraie pression/preemption, vs 6 slots max en contigu padde (6*192=1152 MiB)
POOL_BLOCKS = 800
PADDED_MAX_SLOTS = (POOL_BLOCKS * BLOCK_SIZE) // MAX_SEQ_LEN  # 800*16/2048 = 6 slots max dans le meme budget VRAM !

# 32 requetes deterministes heavy-tail (arrive_iter, prompt_len, gen_len), melangees court/moyen/long
REQUESTS_SPEC: list[tuple[int, int, int]] = [
    (0, 128, 64), (0, 1024, 320), (0, 96, 48), (0, 512, 160),
    (2, 64, 32), (2, 1536, 512), (4, 192, 80), (4, 384, 128),
    (6, 144, 64), (8, 1280, 384), (8, 80, 40), (10, 640, 192),
    (12, 224, 96), (12, 1152, 352), (14, 112, 48), (16, 448, 144),
    (18, 160, 72), (20, 1408, 448), (20, 96, 36), (22, 704, 224),
    (24, 208, 88), (26, 320, 112), (28, 128, 56), (30, 1344, 416),
    (32, 72, 32), (34, 576, 176), (36, 176, 80), (38, 768, 256),
    (40, 240, 96), (44, 480, 160), (48, 136, 64), (52, 608, 208),
]


@dataclass
class SeqState:
    req_id: int
    arrive_iter: int
    prompt_len: int
    target_gen: int
    generated: int = 0
    blocks: list[int] = field(default_factory=list)
    padded_slot: int = -1
    finished: bool = False

    @property
    def cur_len(self) -> int:
        return self.prompt_len + self.generated


def build_deterministic_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tables deterministes identiques entre Python et Rust (sin/cos sur indices entiers)."""
    pos = torch.arange(TABLE_SIZE, device=device, dtype=torch.float32)
    hq = torch.arange(N_Q_HEADS, device=device, dtype=torch.float32)
    hkv = torch.arange(N_KV_HEADS, device=device, dtype=torch.float32)
    d = torch.arange(HEAD_DIM, device=device, dtype=torch.float32)

    q_arg = pos[:, None, None] * 0.0173 + hq[None, :, None] * 0.131 + d[None, None, :] * 0.029
    q_tab = (0.35 * torch.sin(q_arg) + 0.15 * torch.cos(q_arg * 1.7)).to(torch.float16).contiguous()

    k_arg = pos[:, None, None] * 0.0137 + hkv[None, :, None] * 0.193 + d[None, None, :] * 0.037
    k_tab = (0.35 * torch.cos(k_arg) + 0.15 * torch.sin(k_arg * 1.3)).to(torch.float16).contiguous()

    v_arg = pos[:, None, None] * 0.0191 + hkv[None, :, None] * 0.157 + d[None, None, :] * 0.023
    v_tab = (0.40 * torch.sin(v_arg) - 0.10 * torch.cos(v_arg * 2.1)).to(torch.float16).contiguous()

    layer_scales = (0.85 + 0.012 * torch.arange(N_LAYERS, device=device, dtype=torch.float32)).to(torch.float16).contiguous()
    return q_tab, k_tab, v_tab, layer_scales


@triton.jit
def _write_kv_paged_kernel(
    k_tab_ptr, v_tab_ptr,
    k_pool_ptr, v_pool_ptr,
    tab_idx_ptr, phys_blk_ptr, blk_off_ptr,
    layer_scale,
    layer_idx,
    N_TOKENS,
    stride_pool_l: tl.constexpr,
    stride_pool_b: tl.constexpr,
    stride_pool_h: tl.constexpr,
    stride_pool_t: tl.constexpr,
    N_KV_H: tl.constexpr,
    D: tl.constexpr,
):
    tok_i = tl.program_id(0)
    kv_h = tl.program_id(1)
    if tok_i >= N_TOKENS:
        return
    tidx = tl.load(tab_idx_ptr + tok_i)
    pblk = tl.load(phys_blk_ptr + tok_i)
    boff = tl.load(blk_off_ptr + tok_i)
    d_offs = tl.arange(0, D)

    src_off = (tidx * N_KV_H + kv_h) * D + d_offs
    dst_off = (
        layer_idx * stride_pool_l
        + pblk * stride_pool_b
        + kv_h * stride_pool_h
        + boff * stride_pool_t
        + d_offs
    )
    kv = tl.load(k_tab_ptr + src_off).to(tl.float32) * layer_scale
    vv = tl.load(v_tab_ptr + src_off).to(tl.float32) * layer_scale
    tl.store(k_pool_ptr + dst_off, kv.to(tl.float16))
    tl.store(v_pool_ptr + dst_off, vv.to(tl.float16))


@triton.jit
def _paged_attention_kernel(
    q_tab_ptr,
    k_pool_ptr, v_pool_ptr,
    tab_idx_ptr,
    block_table_ptr,
    ctx_lens_ptr,
    out_ptr,
    layer_scale,
    inv_sqrt_d,
    layer_idx,
    stride_bt_b,
    stride_pool_l: tl.constexpr,
    stride_pool_b: tl.constexpr,
    stride_pool_h: tl.constexpr,
    stride_pool_t: tl.constexpr,
    N_Q_H: tl.constexpr,
    GQA: tl.constexpr,
    BLK_SZ: tl.constexpr,
    D: tl.constexpr,
):
    b = tl.program_id(0)
    qh = tl.program_id(1)
    kvh = qh // GQA

    ctx_len = tl.load(ctx_lens_ptr + b)
    tidx = tl.load(tab_idx_ptr + b)
    d_offs = tl.arange(0, D)
    t_offs = tl.arange(0, BLK_SZ)

    q_vec = tl.load(q_tab_ptr + (tidx * N_Q_H + qh) * D + d_offs).to(tl.float32) * (layer_scale * inv_sqrt_d)

    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    num_blks = (ctx_len + BLK_SZ - 1) // BLK_SZ
    base_l_h = layer_idx * stride_pool_l + kvh * stride_pool_h

    for lb in range(0, num_blks):
        pblk = tl.load(block_table_ptr + b * stride_bt_b + lb)
        blk_start = lb * BLK_SZ
        mask_t = (blk_start + t_offs) < ctx_len

        kv_offs = base_l_h + pblk * stride_pool_b + t_offs[:, None] * stride_pool_t + d_offs[None, :]
        k_blk = tl.load(k_pool_ptr + kv_offs, mask=mask_t[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k_blk * q_vec[None, :], axis=1)
        scores = tl.where(mask_t, scores, -1.0e30)

        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(mask_t, tl.exp(scores - m_new), 0.0)

        v_blk = tl.load(v_pool_ptr + kv_offs, mask=mask_t[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_blk, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out_vec = acc / l_i
    tl.store(out_ptr + (b * N_Q_H + qh) * D + d_offs, out_vec.to(tl.float16))


def verify_paged_vs_contiguous(
    q_tab: torch.Tensor,
    k_tab: torch.Tensor,
    v_tab: torch.Tensor,
    layer_scales: torch.Tensor,
    mode: str,
    device: torch.device,
) -> float:
    """Verification stricte PagedAttention vs attention contigue de reference sur batch heterogene."""
    test_lens = [17, 64, 131, 513]
    B = len(test_lens)
    max_blks = (max(test_lens) + BLOCK_SIZE - 1) // BLOCK_SIZE
    k_pool = torch.zeros((1, 128, N_KV_HEADS, BLOCK_SIZE, HEAD_DIM), dtype=torch.float16, device=device)
    v_pool = torch.zeros_like(k_pool)

    # Allocation volontairement fragmentee (ordre melange)
    perm_blks = [(i * 37 + 11) % 128 for i in range(128)]
    ptr = 0
    bt_host = [[0] * max_blks for _ in range(B)]
    tab_q = []
    scale0 = float(layer_scales[0].item())
    inv_sqrt_d = 1.0 / math.sqrt(HEAD_DIM)

    ref_outs = []
    for b, L in enumerate(test_lens):
        req_id = b * 5 + 3
        idxs = [(req_id * 67 + p) % TABLE_SIZE for p in range(L)]
        idx_t = torch.tensor(idxs, dtype=torch.int64, device=device)
        k_seq = (k_tab[idx_t].float() * scale0).to(torch.float16)  # [L, 8, 128]
        v_seq = (v_tab[idx_t].float() * scale0).to(torch.float16)

        n_b = (L + BLOCK_SIZE - 1) // BLOCK_SIZE
        for lb in range(n_b):
            pb = perm_blks[ptr]
            ptr += 1
            bt_host[b][lb] = pb
            s0 = lb * BLOCK_SIZE
            s1 = min(L, s0 + BLOCK_SIZE)
            k_pool[0, pb, :, : (s1 - s0), :] = k_seq[s0:s1].permute(1, 0, 2)
            v_pool[0, pb, :, : (s1 - s0), :] = v_seq[s0:s1].permute(1, 0, 2)

        q_idx = (req_id * 67 + (L - 1)) % TABLE_SIZE
        tab_q.append(q_idx)
        # Reference contigue FP32 exacte
        q_ref = q_tab[q_idx].float() * scale0 * inv_sqrt_d  # [32, 128]
        k_ref = k_seq.float().repeat_interleave(GQA_RATIO, dim=1)  # [L, 32, 128]
        v_ref = v_seq.float().repeat_interleave(GQA_RATIO, dim=1)
        scores = torch.einsum("hd,lhd->hl", q_ref, k_ref)
        probs = torch.softmax(scores, dim=-1)
        o_ref = torch.einsum("hl,lhd->hd", probs, v_ref)
        ref_outs.append(o_ref)

    ref_t = torch.stack(ref_outs, dim=0)  # [B, 32, 128]
    bt_dev = torch.tensor(bt_host, dtype=torch.int32, device=device)
    ctx_dev = torch.tensor(test_lens, dtype=torch.int32, device=device)
    tq_dev = torch.tensor(tab_q, dtype=torch.int32, device=device)

    if mode == "triton_paged":
        out = torch.empty((B, N_Q_HEADS, HEAD_DIM), dtype=torch.float16, device=device)
        _paged_attention_kernel[(B, N_Q_HEADS)](
            q_tab, k_pool, v_pool, tq_dev, bt_dev, ctx_dev, out,
            scale0, inv_sqrt_d, 0,
            stride_bt_b=max_blks,
            stride_pool_l=128 * N_KV_HEADS * BLOCK_SIZE * HEAD_DIM,
            stride_pool_b=N_KV_HEADS * BLOCK_SIZE * HEAD_DIM,
            stride_pool_h=BLOCK_SIZE * HEAD_DIM,
            stride_pool_t=HEAD_DIM,
            N_Q_H=N_Q_HEADS, GQA=GQA_RATIO, BLK_SZ=BLOCK_SIZE, D=HEAD_DIM,
        )
        test_t = out.float()
    else:
        # PyTorch paged gather + masked attention
        max_L = max(test_lens)
        k_g = k_pool[0, bt_dev.long()]  # [B, max_blks, 8, 16, 128]
        v_g = v_pool[0, bt_dev.long()]
        k_c = k_g.permute(0, 2, 1, 3, 4).reshape(B, N_KV_HEADS, max_blks * BLOCK_SIZE, HEAD_DIM)[:, :, :max_L, :]
        v_c = v_g.permute(0, 2, 1, 3, 4).reshape(B, N_KV_HEADS, max_blks * BLOCK_SIZE, HEAD_DIM)[:, :, :max_L, :]
        q_b = (q_tab[tq_dev.long()].float() * scale0 * inv_sqrt_d).view(B, N_KV_HEADS, GQA_RATIO, HEAD_DIM)
        scores = torch.matmul(q_b, k_c.float().transpose(-1, -2))  # [B, 8, 4, max_L]
        pos_mask = torch.arange(max_L, device=device)[None, :] < ctx_dev[:, None]
        scores = scores.masked_fill(~pos_mask[:, None, None, :], -1.0e30)
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v_c.float()).reshape(B, N_Q_HEADS, HEAD_DIM).to(torch.float16)
        test_t = out.float()

    max_diff = (test_t - ref_t).abs().max().item()
    denom = max(ref_t.abs().max().item(), 1e-6)
    return max_diff / denom


def run_paged_simulation(
    mode: str,
    q_tab: torch.Tensor,
    k_tab: torch.Tensor,
    v_tab: torch.Tensor,
    layer_scales: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    inv_sqrt_d = 1.0 / math.sqrt(HEAD_DIM)
    layer_scales_f = [float(x) for x in layer_scales.cpu().tolist()]
    stride_pool_l = POOL_BLOCKS * N_KV_HEADS * BLOCK_SIZE * HEAD_DIM
    stride_pool_b = N_KV_HEADS * BLOCK_SIZE * HEAD_DIM
    stride_pool_h = BLOCK_SIZE * HEAD_DIM

    all_reqs = [SeqState(i, arr, pl, gl) for i, (arr, pl, gl) in enumerate(REQUESTS_SPEC)]
    waiting: list[SeqState] = []
    running: list[SeqState] = []
    finished_cnt = 0
    next_arrival = 0
    free_blocks: list[int] = list(range(POOL_BLOCKS - 1, -1, -1))  # LIFO stack

    preemptions = 0
    total_gen_tokens = 0
    total_useful_tok_iters = 0
    total_alloc_cap_iters = 0
    max_concurrent = 0
    sched_times_us: list[float] = []
    iter_times_ms: list[float] = []

    req_sum_gpu = torch.zeros(len(all_reqs), dtype=torch.float32, device=device)
    req_l2_gpu = torch.zeros(len(all_reqs), dtype=torch.float32, device=device)
    out_buf = torch.empty((len(all_reqs), N_Q_HEADS, HEAD_DIM), dtype=torch.float16, device=device)

    torch.cuda.synchronize()
    t_total_0 = time.perf_counter_ns()
    step = 0

    while finished_cnt < len(all_reqs):
        t_iter_0 = time.perf_counter_ns()
        t_sched_0 = time.perf_counter_ns()

        # 1. Arrivee des nouvelles requetes
        while next_arrival < len(all_reqs) and all_reqs[next_arrival].arrive_iter <= step:
            waiting.append(all_reqs[next_arrival])
            next_arrival += 1

        # 2. Allocation pour les sequences en cours (+1 token a ecrire)
        # Si plus de blocs libres -> preemption de la derniere sequence active (politique vLLM FCFS)
        prefill_jobs: list[tuple[SeqState, int]] = []  # (seq, n_tokens_to_write)
        i = 0
        while i < len(running):
            seq = running[i]
            needed_total_blks = (seq.cur_len + 1 + BLOCK_SIZE - 1) // BLOCK_SIZE
            while len(seq.blocks) < needed_total_blks:
                if free_blocks:
                    seq.blocks.append(free_blocks.pop())
                else:
                    # Preemption de la sequence la plus recente (tail de running)
                    victim = running.pop()
                    free_blocks.extend(victim.blocks)
                    victim.blocks.clear()
                    waiting.insert(0, victim)
                    preemptions += 1
                    if victim is seq:
                        break
            if seq in running:
                i += 1

        # 3. Admission depuis waiting tant que le pool libre suffit (+ 1 bloc de marge)
        while waiting:
            cand = waiting[0]
            # Si preemption anterieure, on recompute prompt + generated deja produits + 1 nouveau token
            need_toks = cand.cur_len + 1
            need_blks = (need_toks + BLOCK_SIZE - 1) // BLOCK_SIZE
            # Toujours permettre d'admettre si running est vide
            reserve = 2 if running else 0
            if len(free_blocks) >= need_blks + reserve:
                waiting.pop(0)
                for _ in range(need_blks):
                    cand.blocks.append(free_blocks.pop())
                running.append(cand)
                prefill_jobs.append((cand, cand.cur_len))  # ecrit tous les tokens precedents avant le decode courant
            else:
                break

        B = len(running)
        if B == 0:
            step += 1
            continue

        if B > max_concurrent:
            max_concurrent = B

        # 4. Preparation des metadonnees de lot pour le GPU
        pf_tab_idx: list[int] = []
        pf_pblk: list[int] = []
        pf_boff: list[int] = []
        for seq, n_pf in prefill_jobs:
            rid = seq.req_id
            for pos in range(n_pf):
                pf_tab_idx.append((rid * 67 + pos) % TABLE_SIZE)
                pf_pblk.append(seq.blocks[pos // BLOCK_SIZE])
                pf_boff.append(pos % BLOCK_SIZE)

        dec_tab_idx: list[int] = []
        dec_pblk: list[int] = []
        dec_boff: list[int] = []
        ctx_lens: list[int] = []
        req_ids: list[int] = []
        max_blks = max(len(s.blocks) for s in running)
        bt_flat = [0] * (B * max_blks)

        for bi, seq in enumerate(running):
            new_pos = seq.cur_len  # position 0-indexee du token genere a cette etape
            dec_tab_idx.append((seq.req_id * 67 + new_pos) % TABLE_SIZE)
            dec_pblk.append(seq.blocks[new_pos // BLOCK_SIZE])
            dec_boff.append(new_pos % BLOCK_SIZE)
            c_len = new_pos + 1
            ctx_lens.append(c_len)
            req_ids.append(seq.req_id)
            row_off = bi * max_blks
            for lb, pb in enumerate(seq.blocks):
                bt_flat[row_off + lb] = pb
            total_useful_tok_iters += c_len
            total_alloc_cap_iters += len(seq.blocks) * BLOCK_SIZE

        t_sched_us = (time.perf_counter_ns() - t_sched_0) / 1000.0
        sched_times_us.append(t_sched_us)

        # 5. Transfert H2D metadonnees
        if pf_tab_idx:
            pf_tidx_d = torch.tensor(pf_tab_idx, dtype=torch.int32, device=device)
            pf_pblk_d = torch.tensor(pf_pblk, dtype=torch.int32, device=device)
            pf_boff_d = torch.tensor(pf_boff, dtype=torch.int32, device=device)
            n_pf_tot = len(pf_tab_idx)
        else:
            n_pf_tot = 0

        dec_tidx_d = torch.tensor(dec_tab_idx, dtype=torch.int32, device=device)
        dec_pblk_d = torch.tensor(dec_pblk, dtype=torch.int32, device=device)
        dec_boff_d = torch.tensor(dec_boff, dtype=torch.int32, device=device)
        bt_d = torch.tensor(bt_flat, dtype=torch.int32, device=device).view(B, max_blks)
        ctx_d = torch.tensor(ctx_lens, dtype=torch.int32, device=device)
        rids_d = torch.tensor(req_ids, dtype=torch.int64, device=device)

        max_ctx = max(ctx_lens)
        out_b = out_buf[:B]

        # 6. Execution des N_LAYERS couches : write KV + PagedAttention
        if mode == "triton_paged":
            for l_idx in range(N_LAYERS):
                sc = layer_scales_f[l_idx]
                if n_pf_tot > 0:
                    _write_kv_paged_kernel[(n_pf_tot, N_KV_HEADS)](
                        k_tab, v_tab, k_pool, v_pool,
                        pf_tidx_d, pf_pblk_d, pf_boff_d,
                        sc, l_idx, n_pf_tot,
                        stride_pool_l=stride_pool_l, stride_pool_b=stride_pool_b,
                        stride_pool_h=stride_pool_h, stride_pool_t=HEAD_DIM,
                        N_KV_H=N_KV_HEADS, D=HEAD_DIM,
                    )
                _write_kv_paged_kernel[(B, N_KV_HEADS)](
                    k_tab, v_tab, k_pool, v_pool,
                    dec_tidx_d, dec_pblk_d, dec_boff_d,
                    sc, l_idx, B,
                    stride_pool_l=stride_pool_l, stride_pool_b=stride_pool_b,
                    stride_pool_h=stride_pool_h, stride_pool_t=HEAD_DIM,
                    N_KV_H=N_KV_HEADS, D=HEAD_DIM,
                )
                _paged_attention_kernel[(B, N_Q_HEADS)](
                    q_tab, k_pool, v_pool, dec_tidx_d, bt_d, ctx_d, out_b,
                    sc, inv_sqrt_d, l_idx,
                    stride_bt_b=max_blks,
                    stride_pool_l=stride_pool_l, stride_pool_b=stride_pool_b,
                    stride_pool_h=stride_pool_h, stride_pool_t=HEAD_DIM,
                    N_Q_H=N_Q_HEADS, GQA=GQA_RATIO, BLK_SZ=BLOCK_SIZE, D=HEAD_DIM,
                )
                out_f = out_b.float()
                req_sum_gpu.index_add_(0, rids_d, out_f.sum(dim=(1, 2)))
                req_l2_gpu.index_add_(0, rids_d, (out_f * out_f).sum(dim=(1, 2)))
        else:
            # PyTorch PagedAttention (sans kernel custom : gather blocs + matmul masque)
            pf_tidx_l = pf_tidx_d.long() if n_pf_tot > 0 else None
            pf_pblk_l = pf_pblk_d.long() if n_pf_tot > 0 else None
            pf_boff_l = pf_boff_d.long() if n_pf_tot > 0 else None
            dec_tidx_l = dec_tidx_d.long()
            dec_pblk_l = dec_pblk_d.long()
            dec_boff_l = dec_boff_d.long()
            bt_l = bt_d.long()
            pos_mask = torch.arange(max_ctx, device=device)[None, :] < ctx_d[:, None]
            pos_mask_4d = ~pos_mask[:, None, None, :]

            for l_idx in range(N_LAYERS):
                sc = layer_scales_f[l_idx]
                if n_pf_tot > 0:
                    k_pf = (k_tab[pf_tidx_l].float() * sc).to(torch.float16)
                    v_pf = (v_tab[pf_tidx_l].float() * sc).to(torch.float16)
                    k_pool[l_idx, pf_pblk_l, :, pf_boff_l, :] = k_pf
                    v_pool[l_idx, pf_pblk_l, :, pf_boff_l, :] = v_pf

                k_dec = (k_tab[dec_tidx_l].float() * sc).to(torch.float16)
                v_dec = (v_tab[dec_tidx_l].float() * sc).to(torch.float16)
                k_pool[l_idx, dec_pblk_l, :, dec_boff_l, :] = k_dec
                v_pool[l_idx, dec_pblk_l, :, dec_boff_l, :] = v_dec

                k_g = k_pool[l_idx, bt_l].permute(0, 2, 1, 3, 4).reshape(B, N_KV_HEADS, max_blks * BLOCK_SIZE, HEAD_DIM)[:, :, :max_ctx, :]
                v_g = v_pool[l_idx, bt_l].permute(0, 2, 1, 3, 4).reshape(B, N_KV_HEADS, max_blks * BLOCK_SIZE, HEAD_DIM)[:, :, :max_ctx, :]
                q_b = (q_tab[dec_tidx_l].float() * (sc * inv_sqrt_d)).view(B, N_KV_HEADS, GQA_RATIO, HEAD_DIM)
                scores = torch.matmul(q_b, k_g.float().transpose(-1, -2))
                scores.masked_fill_(pos_mask_4d, -1.0e30)
                probs = torch.softmax(scores, dim=-1)
                out_f = torch.matmul(probs, v_g.float()).reshape(B, N_Q_HEADS, HEAD_DIM).to(torch.float16).float()
                req_sum_gpu.index_add_(0, rids_d, out_f.sum(dim=(1, 2)))
                req_l2_gpu.index_add_(0, rids_d, (out_f * out_f).sum(dim=(1, 2)))

        torch.cuda.synchronize()
        iter_times_ms.append((time.perf_counter_ns() - t_iter_0) / 1_000_000.0)

        # 7. Avancement et liberation immediate EOS
        still_running: list[SeqState] = []
        for seq in running:
            seq.generated += 1
            total_gen_tokens += 1
            if seq.generated >= seq.target_gen:
                seq.finished = True
                free_blocks.extend(seq.blocks)
                seq.blocks.clear()
                finished_cnt += 1
            else:
                still_running.append(seq)
        running = still_running
        step += 1

    total_ms = (time.perf_counter_ns() - t_total_0) / 1_000_000.0
    assert len(free_blocks) == POOL_BLOCKS, f"Fuite blocs KV: {len(free_blocks)} != {POOL_BLOCKS}"

    iter_sorted = sorted(iter_times_ms)
    p50_ms = iter_sorted[len(iter_sorted) // 2]
    p99_ms = iter_sorted[min(len(iter_sorted) - 1, int(len(iter_sorted) * 0.99))]
    sched_med_us = statistics.median(sched_times_us)

    s_tot = float(req_sum_gpu.sum().item())
    l2_tot = math.sqrt(float(req_l2_gpu.sum().item()))
    s_first = float(req_sum_gpu[0].item())
    s_last = float(req_sum_gpu[-1].item())

    return {
        "total_ms": total_ms,
        "tok_s": total_gen_tokens / (total_ms / 1000.0),
        "p50_ms": p50_ms,
        "p99_ms": p99_ms,
        "useful_vram_pct": 100.0 * total_useful_tok_iters / max(total_alloc_cap_iters, 1),
        "sched_us": sched_med_us,
        "preemptions": float(preemptions),
        "oom_capped": 0.0,
        "max_batch": float(max_concurrent),
        "iters": float(len(iter_times_ms)),
        "gen_tokens": float(total_gen_tokens),
        "chk_sum": s_tot,
        "chk_l2": l2_tot,
        "chk_first": s_first,
        "chk_last": s_last,
    }


def run_padded_simulation(
    q_tab: torch.Tensor,
    k_tab: torch.Tensor,
    v_tab: torch.Tensor,
    layer_scales: torch.Tensor,
    k_pad: torch.Tensor,
    v_pad: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Reference contigue paddee a MAX_SEQ_LEN=2048 : plafonnee a PADDED_MAX_SLOTS=6 dans le meme budget VRAM."""
    inv_sqrt_d = 1.0 / math.sqrt(HEAD_DIM)
    layer_scales_f = [float(x) for x in layer_scales.cpu().tolist()]

    all_reqs = [SeqState(i, arr, pl, gl) for i, (arr, pl, gl) in enumerate(REQUESTS_SPEC)]
    waiting: list[SeqState] = []
    running: list[SeqState] = []
    free_slots: list[int] = list(range(PADDED_MAX_SLOTS - 1, -1, -1))
    finished_cnt = 0
    next_arrival = 0

    total_gen_tokens = 0
    total_useful_tok_iters = 0
    total_alloc_cap_iters = 0
    max_concurrent = 0
    sched_times_us: list[float] = []
    iter_times_ms: list[float] = []

    req_sum_gpu = torch.zeros(len(all_reqs), dtype=torch.float32, device=device)
    req_l2_gpu = torch.zeros(len(all_reqs), dtype=torch.float32, device=device)

    torch.cuda.synchronize()
    t_total_0 = time.perf_counter_ns()
    step = 0

    while finished_cnt < len(all_reqs):
        t_iter_0 = time.perf_counter_ns()
        t_sched_0 = time.perf_counter_ns()

        while next_arrival < len(all_reqs) and all_reqs[next_arrival].arrive_iter <= step:
            waiting.append(all_reqs[next_arrival])
            next_arrival += 1

        prefill_jobs: list[SeqState] = []
        while waiting and free_slots:
            cand = waiting.pop(0)
            cand.padded_slot = free_slots.pop()
            running.append(cand)
            prefill_jobs.append(cand)

        B = len(running)
        if B == 0:
            step += 1
            continue
        if B > max_concurrent:
            max_concurrent = B

        slots = [s.padded_slot for s in running]
        dec_tab_idx = [(s.req_id * 67 + s.cur_len) % TABLE_SIZE for s in running]
        dec_pos = [s.cur_len for s in running]
        ctx_lens = [s.cur_len + 1 for s in running]
        req_ids = [s.req_id for s in running]

        for c in ctx_lens:
            total_useful_tok_iters += c
            total_alloc_cap_iters += MAX_SEQ_LEN  # chaque slot padde monopolise MAX_SEQ_LEN en VRAM !

        sched_times_us.append((time.perf_counter_ns() - t_sched_0) / 1000.0)

        slots_l = torch.tensor(slots, dtype=torch.int64, device=device)
        dec_tidx_l = torch.tensor(dec_tab_idx, dtype=torch.int64, device=device)
        dec_pos_l = torch.tensor(dec_pos, dtype=torch.int64, device=device)
        ctx_d = torch.tensor(ctx_lens, dtype=torch.int32, device=device)
        rids_d = torch.tensor(req_ids, dtype=torch.int64, device=device)
        max_ctx = max(ctx_lens)

        pf_tensors = []
        for s in prefill_jobs:
            idxs = torch.tensor([(s.req_id * 67 + p) % TABLE_SIZE for p in range(s.prompt_len)], dtype=torch.int64, device=device)
            pf_tensors.append((s.padded_slot, s.prompt_len, idxs))

        pos_mask = torch.arange(max_ctx, device=device)[None, :] < ctx_d[:, None]
        pos_mask_4d = ~pos_mask[:, None, None, :]

        for l_idx in range(N_LAYERS):
            sc = layer_scales_f[l_idx]
            for sl, plen, idxs in pf_tensors:
                k_pad[l_idx, sl, :, :plen, :] = (k_tab[idxs].float() * sc).to(torch.float16).permute(1, 0, 2)
                v_pad[l_idx, sl, :, :plen, :] = (v_tab[idxs].float() * sc).to(torch.float16).permute(1, 0, 2)

            k_pad[l_idx, slots_l, :, dec_pos_l, :] = (k_tab[dec_tidx_l].float() * sc).to(torch.float16)
            v_pad[l_idx, slots_l, :, dec_pos_l, :] = (v_tab[dec_tidx_l].float() * sc).to(torch.float16)

            k_c = k_pad[l_idx, slots_l, :, :max_ctx, :]
            v_c = v_pad[l_idx, slots_l, :, :max_ctx, :]
            q_b = (q_tab[dec_tidx_l].float() * (sc * inv_sqrt_d)).view(B, N_KV_HEADS, GQA_RATIO, HEAD_DIM)
            scores = torch.matmul(q_b, k_c.float().transpose(-1, -2))
            scores.masked_fill_(pos_mask_4d, -1.0e30)
            probs = torch.softmax(scores, dim=-1)
            out_f = torch.matmul(probs, v_c.float()).reshape(B, N_Q_HEADS, HEAD_DIM).to(torch.float16).float()
            req_sum_gpu.index_add_(0, rids_d, out_f.sum(dim=(1, 2)))
            req_l2_gpu.index_add_(0, rids_d, (out_f * out_f).sum(dim=(1, 2)))

        torch.cuda.synchronize()
        iter_times_ms.append((time.perf_counter_ns() - t_iter_0) / 1_000_000.0)

        still_running = []
        for seq in running:
            seq.generated += 1
            total_gen_tokens += 1
            if seq.generated >= seq.target_gen:
                seq.finished = True
                free_slots.append(seq.padded_slot)
                seq.padded_slot = -1
                finished_cnt += 1
            else:
                still_running.append(seq)
        running = still_running
        step += 1

    total_ms = (time.perf_counter_ns() - t_total_0) / 1_000_000.0
    iter_sorted = sorted(iter_times_ms)
    return {
        "total_ms": total_ms,
        "tok_s": total_gen_tokens / (total_ms / 1000.0),
        "p50_ms": iter_sorted[len(iter_sorted) // 2],
        "p99_ms": iter_sorted[min(len(iter_sorted) - 1, int(len(iter_sorted) * 0.99))],
        "useful_vram_pct": 100.0 * total_useful_tok_iters / max(total_alloc_cap_iters, 1),
        "sched_us": statistics.median(sched_times_us),
        "preemptions": 0.0,
        "oom_capped": 1.0,  # 32 slots paddes = 6.0 GiB (> 5.0 GiB) -> limite a 6 slots !
        "max_batch": float(max_concurrent),
        "iters": float(len(iter_times_ms)),
        "gen_tokens": float(total_gen_tokens),
        "chk_sum": float(req_sum_gpu.sum().item()),
        "chk_l2": math.sqrt(float(req_l2_gpu.sum().item())),
        "chk_first": float(req_sum_gpu[0].item()),
        "chk_last": float(req_sum_gpu[-1].item()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["torch_padded", "torch_paged", "triton_paged"], required=True)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    q_tab, k_tab, v_tab, layer_scales = build_deterministic_tables(device)

    # Validation directe PagedAttention vs reference contigue (< 1e-3)
    paged_err = verify_paged_vs_contiguous(q_tab, k_tab, v_tab, layer_scales, args.mode, device)
    assert paged_err < 1e-3, f"Echec validation PagedAttention vs contigu: {paged_err}"

    if args.mode == "torch_padded":
        k_pad = torch.zeros((N_LAYERS, PADDED_MAX_SLOTS, N_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM), dtype=torch.float16, device=device)
        v_pad = torch.zeros_like(k_pad)
        for _ in range(args.warmup):
            run_padded_simulation(q_tab, k_tab, v_tab, layer_scales, k_pad, v_pad, device)
        res = None
        for _ in range(args.runs):
            res = run_padded_simulation(q_tab, k_tab, v_tab, layer_scales, k_pad, v_pad, device)
    else:
        k_pool = torch.zeros((N_LAYERS, POOL_BLOCKS, N_KV_HEADS, BLOCK_SIZE, HEAD_DIM), dtype=torch.float16, device=device)
        v_pool = torch.zeros_like(k_pool)
        for _ in range(args.warmup):
            run_paged_simulation(args.mode, q_tab, k_tab, v_tab, layer_scales, k_pool, v_pool, device)
        res = None
        for _ in range(args.runs):
            res = run_paged_simulation(args.mode, q_tab, k_tab, v_tab, layer_scales, k_pool, v_pool, device)

    assert res is not None
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    chk = f"fp:{res['chk_sum']:.4f}:{res['chk_l2']:.4f}:{res['chk_first']:.4f}:{res['chk_last']:.4f}"
    print(
        f"RESULT|exercise=ex10_paged_attention|lang={args.mode}"
        f"|kernel_ms={res['total_ms']:.4f}|e2e_ms={res['total_ms']:.4f}"
        f"|vram_mb={vram_mb:.2f}|metric_name=tok_s|metric_val={res['tok_s']:.2f}"
        f"|checksum={chk}"
    )
    print(
        f"EXTRA|tok_s={res['tok_s']:.2f}|p50_ms={res['p50_ms']:.3f}|p99_ms={res['p99_ms']:.3f}"
        f"|useful_vram_pct={res['useful_vram_pct']:.2f}|sched_us={res['sched_us']:.2f}"
        f"|preemptions={int(res['preemptions'])}|oom_capped={int(res['oom_capped'])}"
        f"|max_batch={int(res['max_batch'])}|iters={int(res['iters'])}"
        f"|paged_err={paged_err:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
