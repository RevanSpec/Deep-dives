#!/usr/bin/env python3
"""
LAB-03 Piste C - EX12 : Pipeline Complet Host <-> GPU (Tokenisation BPE 32k, Prefill + 256 Decode, Sampling GPU vs CPU).
Modes :
  - torch_cpu_sample  : BPE Python pur + PyTorch FP16 + copie D2H 32k logits (128 KiB/tok) + Sampling CPU
  - torch_gpu_sample  : BPE Python pur + PyTorch FP16 + Sampling GPU resident (4 octets D2H/tok)
  - triton_gpu_sample : BPE Python pur + Triton fusionne + Sampling GPU resident (4 octets D2H/tok)
  - torch_hf_bpe_gpu  : BPE HuggingFace tokenizers (Rust) si installe + PyTorch + Sampling GPU
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

VOCAB = 32000
LAYERS = 6
D = 1024
N_Q = 16
N_KV = 4
GQA = N_Q // N_KV
HEAD_DIM = 64
KV_DIM = N_KV * HEAD_DIM  # 256
D_FF = 2816
DECODE_STEPS = 256
MAX_SEQ = 3200
EPS = 1e-5

REP_PENALTY = 1.15
TEMPERATURE = 0.8
TOP_K = 40
TOP_P = 0.9
PRNG_SEED = 0x517CC1B727220A95


def build_deterministic_document() -> str:
    """Document deterministe ~4 KiB melant prose francaise UTF-8 multi-octets, maths et code."""
    blocks = [
        "L'inférence LLM complète combine tokenisation BPE, préfill et décodage incrémental UTF-8 🚀.\n",
        "Sur GPU Ampere (RTX), les transferts PCIe D2H de 32 000 logits coûtent ≈ 128 KiB/token ⚡.\n",
        "Formule : P(x_i) = exp(z_i / T) / Σ exp(z_j / T) avec θ = 1.15, Top-k = 40 et Top-p = 0.9 → fiable!\n",
        "fn sample_nucleus(logits: &[f32], theta: f32) -> u32 { /* œuvre clé : zéro-copie €≤∞ */ 42 }\n",
        "def encode_bpe(text: str, merges: dict) -> list[int]: # encodage déterministe café & naïve\n",
        "    return [b for b in text.encode('utf-8')]  # séquences é, è, ê, ç, œ, →, 🚀 préservées\n",
    ]
    out = []
    idx = 0
    total_b = 0
    while total_b < 4000:
        line = f"[{idx:02d}] " + blocks[idx % len(blocks)]
        out.append(line)
        total_b += len(line.encode("utf-8"))
        idx += 1
    return "".join(out)


def build_deterministic_bpe_32k() -> tuple[list[bytes], dict[tuple[int, int], int]]:
    """Construit une table BPE deterministe exacte de 32 000 tokens (identique bit-a-bit en Rust).
    Inclut des fusions realistes (compresse ~4 KiB -> ~1 400 tokens) ET des fusions coupant volontairement
    des sequences UTF-8 multi-octets (e.g. ' ' + 0xC3 de 'é', 0xE2+0x86 de '→', 0xF0+0x9F de '🚀')."""
    vocab: list[bytes] = [bytes([b]) for b in range(256)]
    merges: dict[tuple[int, int], int] = {}

    # Fusions prioritaires explicites (paires frequentes + coupures UTF-8 multi-octets intentionnelles)
    seed_pairs: list[tuple[int, int]] = [
        # Coupures UTF-8 multi-octets (force le decodeur incremental a bufferiser entre 2 tokens !)
        (0x20, 0xC3),  # ' ' + 1er octet de é/è/ê/à/ç -> laisse 0xA9/0xA8/0xA0 au token suivant !
        (0xE2, 0x86),  # 2 premiers octets de '→' (E2 86 92) -> laisse 0x92 au token suivant !
        (0xF0, 0x9F),  # 2 premiers octets de '🚀' (F0 9F 9A 80) -> laisse 9A 80 au token suivant !
        (0xE2, 0x89),  # 2 premiers octets de '≈'/'≤' -> coupe sur 3e octet !
        (0xC5, 0x93),  # 'œ' complet
        # Bigrammes ASCII frequents dans le document
        (ord('e'), ord('n')), (ord('t'), ord('i')), (ord('o'), ord('n')), (ord('d'), ord('e')),
        (ord(' '), ord('d')), (ord(' '), ord('l')), (ord('r'), ord('e')), (ord('e'), ord('s')),
        (ord('i'), ord('n')), (ord('a'), ord('n')), (ord('c'), ord('o')), (ord('t'), ord('o')),
        (ord('k'), ord('e')), (ord('l'), ord('e')), (ord(' '), ord('e')), (ord(' '), ord('p')),
        (ord(' '), ord('s')), (ord(' '), ord('a')), (ord(' '), ord('t')), (ord(' '), ord('c')),
        (ord('e'), ord('r')), (ord('a'), ord('r')), (ord('o'), ord('r')), (ord('i'), ord('s')),
        (ord('t'), ord('e')), (ord('s'), ord('e')), (ord('m'), ord('e')), (ord('n'), ord('t')),
        (ord('a'), ord('l')), (ord('u'), ord('r')), (ord('i'), ord('t')), (ord('s'), ord('t')),
        (ord(' '), ord('=')), (ord('='), ord(' ')), (ord(','), ord(' ')), (ord(':'), ord(' ')),
        (ord('('), ord('x')), (ord(')'), ord(' ')), (ord(' '), ord('#')), (ord(' '), ord(' ')),
        (ord('0'), ord('0')), (ord('1'), ord('5')), (ord('3'), ord('2')), (ord('f'), ord('3')),
        (ord('u'), ord('t')), (ord('f'), ord('-')), (ord('p'), ord('r')), (ord('o'), ord('g')),
        (ord('l'), ord('o')), (ord('g'), ord('i')), (ord('t'), ord('s')), (ord('b'), ord('p')),
        (ord('B'), ord('P')), (ord('G'), ord('P')), (ord('L'), ord('L')), (ord('U'), ord('T')),
        (ord('F'), ord('-')), (ord('R'), ord('T')), (ord('T'), ord('o')), (ord('p'), ord('-')),
        (ord('e'), ord('t')), (ord('c'), ord('h')), (ord('q'), ord('u')), (ord('v'), ord('e')),
        (ord('f'), ord('o')), (ord('r'), ord('m')), (ord('n'), ord('c')), (ord('d'), ord('a')),
        (ord('i'), ord('c')), (ord('a'), ord('g')), (ord('u'), ord('e')), (ord('l'), ord('a')),
        (ord('s'), ord('u')), (ord('p'), ord('a')), (ord('t'), ord('r')), (ord('d'), ord('i')),
        (ord('n'), ord('e')), (ord('c'), ord('e')), (ord('i'), ord('o')), (ord('e'), ord('l')),
        (ord('a'), ord('t')), (ord('o'), ord('u')), (ord('r'), ord('a')), (ord('i'), ord('l')),
        (ord('n'), ord('s')), (ord('s'), ord('i')), (ord(' '), ord('f')), (ord(' '), ord('r')),
        (ord(' '), ord('m')), (ord(' '), ord('n')), (ord(' '), ord('v')), (ord(' '), ord('b')),
        (ord('['), ord('0')), (ord(']'), ord(' ')), (ord('.'), ord('\n')), (ord('\n'), ord('[')),
    ]

    for a, b in seed_pairs:
        if (a, b) not in merges and len(vocab) < VOCAB:
            nid = len(vocab)
            merges[(a, b)] = nid
            vocab.append(vocab[a] + vocab[b])

    # Fusions multi-niveaux (trigrammes / mots courants)
    # 256+5 = 'en', 256+6 = 'ti', 256+7 = 'on', 256+16 = 'to', 256+17 = 'ke', 256+32 = 'nt', 256+44 = '  '
    hi_pairs = [
        (merges[(ord('t'), ord('o'))], merges[(ord('k'), ord('e'))]),  # 'toke'
        (merges[(ord('t'), ord('i'))], merges[(ord('o'), ord('n'))]),  # 'tion'
        (merges[(ord('m'), ord('e'))], merges[(ord('n'), ord('t'))]),  # 'ment'
        (merges[(ord(' '), ord(' '))], merges[(ord(' '), ord(' '))]),  # '    '
        (merges[(ord('l'), ord('o'))], merges[(ord('g'), ord('i'))]),  # 'logi'
        (merges[(ord('B'), ord('P'))], ord('E')),                      # 'BPE'
        (merges[(ord('G'), ord('P'))], ord('U')),                      # 'GPU'
        (merges[(ord('L'), ord('L'))], ord('M')),                      # 'LLM'
        (merges[(ord('U'), ord('T'))], merges[(ord('F'), ord('-'))]),  # 'UTF-'
        (merges[(ord('T'), ord('o'))], merges[(ord('p'), ord('-'))]),  # 'Top-'
        (merges[(ord('d'), ord('e'))], ord('f')),                      # 'def'
    ]
    for pair in hi_pairs:
        if pair not in merges and len(vocab) < VOCAB:
            nid = len(vocab)
            merges[pair] = nid
            vocab.append(vocab[pair[0]] + vocab[pair[1]])

    # Remplissage deterministe jusqu'a exactement 32 000 tokens (paires hors ASCII bas pour stabilite rapide,
    # mais toutes presentes dans la table de hash 31 744 regles !)
    cur = 0
    while len(vocab) < VOCAB:
        # Paires valides dans [128..360] (n'alterent pas les octets ASCII courants mais peuplent les 32k regles)
        a = 128 + (cur % 230)
        b = 128 + ((cur // 230 + (cur * 7)) % 230)
        cur += 1
        if (a, b) not in merges:
            nid = len(vocab)
            merges[(a, b)] = nid
            # Borne la longueur en octets pour un decodage propre des tokens generes
            ba = vocab[a]
            bb = vocab[b]
            comb = ba + bb
            if len(comb) > 8:
                comb = comb[:8]
            vocab.append(comb)

    return vocab, merges


def bpe_encode_python(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    """Encodage BPE exact par priorite de rang minimal (implementation Python pure)."""
    ids = list(text.encode("utf-8"))
    if len(ids) < 2:
        return ids
    while True:
        best_rank = 1 << 30
        best_pair: tuple[int, int] | None = None
        for i in range(len(ids) - 1):
            p = (ids[i], ids[i + 1])
            r = merges.get(p)
            if r is not None and r < best_rank:
                best_rank = r
                best_pair = p
        if best_pair is None:
            break
        a, b = best_pair
        new_ids: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                new_ids.append(best_rank)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        ids = new_ids
    return ids


class IncrementalUtf8Decoder:
    """Decodeur incremental UTF-8 gerant les sequences multi-octets coupees entre 2 tokens."""
    def __init__(self, vocab: list[bytes]):
        self.vocab = vocab
        self.pending = bytearray()
        self.out_chunks: list[str] = []

    def push_token(self, tid: int) -> None:
        self.pending.extend(self.vocab[tid])
        # Trouve le plus long prefixe UTF-8 valide (sans couper un caractere incomplet en fin de buffer)
        n = len(self.pending)
        if n == 0:
            return
        # Verifie les 1..3 derniers octets pour une sequence UTF-8 incomplete
        cut = n
        for back in range(1, min(4, n) + 1):
            b = self.pending[n - back]
            if (b & 0x80) == 0:
                break  # ASCII complet
            elif (b & 0xE0) == 0xC0:
                if back < 2:
                    cut = n - back
                break
            elif (b & 0xF0) == 0xE0:
                if back < 3:
                    cut = n - back
                break
            elif (b & 0xF8) == 0xF0:
                if back < 4:
                    cut = n - back
                break
        if cut > 0:
            self.out_chunks.append(bytes(self.pending[:cut]).decode("utf-8", errors="replace"))
            del self.pending[:cut]

    def finalize(self) -> str:
        if self.pending:
            self.out_chunks.append(bytes(self.pending).decode("utf-8", errors="replace"))
            self.pending.clear()
        return "".join(self.out_chunks)


def splitmix64_u01(step: int) -> float:
    z = (PRNG_SEED + (step + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return (z >> 11) / float(1 << 53)


# ---------- Modele 6 couches FP32 strict (D=1024, 16Q/4KV, D_FF=2816, VOCAB=32000 -> 128 KiB logits) ----------
def gen_mat_f32_gpu(rows: int, cols: int, mul: int, seed_off: int, scale: float, device: torch.device) -> torch.Tensor:
    n = rows * cols
    idx = torch.arange(n, device=device, dtype=torch.int64) + seed_off
    h = ((idx * mul) & 0xFFFFFFFF) >> 24
    return ((h.to(torch.float32) - 128.0) * scale).view(rows, cols).contiguous()


def build_model_gpu(device: torch.device):
    embed = gen_mat_f32_gpu(VOCAB, D, 2654435761, 17, 0.004, device)
    v_idx = torch.arange(VOCAB, device=device)
    embed[v_idx, v_idx % D] += 0.35
    embed[v_idx, (v_idx * 7 + 13) % D] -= 0.20

    # LM_Head [VOCAB=32000, D=1024] FP32 (32 000 logits = 128 KiB exacts !)
    lm_head = gen_mat_f32_gpu(VOCAB, D, 2246822519, 31, 0.0018, device)
    lm_head[v_idx, (v_idx * 3 + 5) % D] += 1.40
    lm_head[v_idx, ((v_idx // D) * 197 + v_idx * 11 + 29) % D] += 1.10
    lm_head[:380, :] *= 1.6

    layers = []
    for l in range(LAYERS):
        off = l * 9973
        layers.append({
            "wq": gen_mat_f32_gpu(D, D, 2654435761, off + 101, 0.00022, device),
            "wk": gen_mat_f32_gpu(KV_DIM, D, 2246822519, off + 211, 0.00022, device),
            "wv": gen_mat_f32_gpu(KV_DIM, D, 3266489917, off + 307, 0.00022, device),
            "wo": gen_mat_f32_gpu(D, D, 668265263, off + 401, 0.00022, device),
            "wg": gen_mat_f32_gpu(D_FF, D, 374761393, off + 503, 0.00018, device),
            "wu": gen_mat_f32_gpu(D_FF, D, 1597334677, off + 601, 0.00018, device),
            "wd": gen_mat_f32_gpu(D, D_FF, 2869860233, off + 701, 0.00018, device),
        })

    half_hd = HEAD_DIM // 2
    k = torch.arange(half_hd, dtype=torch.float64, device=device)
    inv_f = torch.pow(10000.0, -(2.0 * k) / float(HEAD_DIM))
    pos = torch.arange(MAX_SEQ, dtype=torch.float64, device=device)[:, None]
    ang = pos * inv_f[None, :]
    cos_tab = torch.cos(ang).to(torch.float32).contiguous()
    sin_tab = torch.sin(ang).to(torch.float32).contiguous()
    return embed, lm_head, layers, cos_tab, sin_tab


# ---------- Kernels Triton (RMSNorm FP32, Penalty+Temp sur 32k logits) ----------
@triton.jit
def _rmsnorm_kernel(x_ptr, y_ptr, D_VAL: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, D_VAL)
    x = tl.load(x_ptr + row * D_VAL + offs).to(tl.float32)
    ir = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D_VAL) + 1e-5)
    tl.store(y_ptr + row * D_VAL + offs, x * ir)


@triton.jit
def _penalty_temp_kernel(logits_ptr, seen_ptr, out_ptr, theta, inv_temp, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(logits_ptr + offs, mask=mask, other=-1e30).to(tl.float32)
    s = tl.load(seen_ptr + offs, mask=mask, other=0)
    pen = tl.where(v > 0.0, v / theta, v * theta)
    v2 = tl.where(s != 0, pen, v) * inv_temp
    tl.store(out_ptr + offs, v2, mask=mask)


def rmsnorm(x: torch.Tensor, use_triton: bool) -> torch.Tensor:
    if use_triton:
        y = torch.empty_like(x)
        _rmsnorm_kernel[(x.shape[0],)](x, y, D_VAL=D, num_warps=4)
        return y
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)


def apply_rope(t: torch.Tensor, cos_s: torch.Tensor, sin_s: torch.Tensor) -> torch.Tensor:
    tf = t.view(t.shape[0], t.shape[1], HEAD_DIM // 2, 2)
    c = cos_s.unsqueeze(1)
    s = sin_s.unsqueeze(1)
    return torch.stack((tf[..., 0] * c - tf[..., 1] * s, tf[..., 0] * s + tf[..., 1] * c), dim=-1).reshape_as(t)


def forward_transformer(
    tok_ids: torch.Tensor,
    pos_start: int,
    embed: torch.Tensor,
    lm_head: torch.Tensor,
    layers: list[dict],
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    use_triton: bool,
) -> torch.Tensor:
    T = tok_ids.shape[0]
    x = embed.index_select(0, tok_ids)
    cos_s = cos_tab[pos_start : pos_start + T]
    sin_s = sin_tab[pos_start : pos_start + T]
    end_pos = pos_start + T

    for l in range(LAYERS):
        w = layers[l]
        h = rmsnorm(x, use_triton)
        q = apply_rope(F.linear(h, w["wq"]).view(T, N_Q, HEAD_DIM), cos_s, sin_s)
        k = apply_rope(F.linear(h, w["wk"]).view(T, N_KV, HEAD_DIM), cos_s, sin_s)
        v = F.linear(h, w["wv"]).view(T, N_KV, HEAD_DIM)
        k_caches[l][:, pos_start:end_pos, :] = k.transpose(0, 1)
        v_caches[l][:, pos_start:end_pos, :] = v.transpose(0, 1)

        q_b = q.transpose(0, 1).unsqueeze(0)
        k_b = k_caches[l][:, :end_pos, :].unsqueeze(0)
        v_b = v_caches[l][:, :end_pos, :].unsqueeze(0)
        attn = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=(T > 1), enable_gqa=True)
        x = x + F.linear(attn.squeeze(0).transpose(0, 1).contiguous().view(T, D), w["wo"])

        h2 = rmsnorm(x, use_triton)
        ff = F.linear(F.silu(F.linear(h2, w["wg"])) * F.linear(h2, w["wu"]), w["wd"])
        x = x + ff

    last_h = rmsnorm(x[-1:], use_triton)
    return F.linear(last_h, lm_head).squeeze(0)  # [VOCAB=32000] fp32 (128 KiB)


def sample_cpu_naive(logits_gpu: torch.Tensor, seen_cpu: bytearray, u_rand: float) -> tuple[int, float, float]:
    """Chemin naif : copie D2H des 32 000 logits (128 KiB) + penalite/Top-k/Top-p sur CPU."""
    t_sync0 = time.perf_counter_ns()
    logits_cpu = logits_gpu.float().cpu().tolist()  # D2H 128 KiB + sync GPU !
    sync_ms = (time.perf_counter_ns() - t_sync0) / 1e6

    t_samp0 = time.perf_counter_ns()
    inv_t = 1.0 / TEMPERATURE
    # Penalite de repetition + temperature + Top-k=40 exact (tri deterministe par (-val, idx))
    scaled = [0.0] * VOCAB
    for i in range(VOCAB):
        v = logits_cpu[i]
        if seen_cpu[i]:
            v = v / REP_PENALTY if v > 0.0 else v * REP_PENALTY
        scaled[i] = v * inv_t

    # Extraction exacte Top-40 (tie-break strict par plus petit idx)
    import heapq
    top40 = heapq.nsmallest(TOP_K, range(VOCAB), key=lambda idx: (-scaled[idx], idx))
    vals = [scaled[i] for i in top40]
    m0 = vals[0]
    exps = [math.exp(v - m0) for v in vals]
    z = sum(exps)
    probs = [e / z for e in exps]

    # Top-p = 0.9 nucleus cutoff (inclut le 1er token faisant passer cumsum >= 0.9)
    cum = 0.0
    keep = 0
    for j, p in enumerate(probs):
        cum += p
        keep = j + 1
        if cum >= TOP_P:
            break
    # Renormalisation sur [0..keep]
    z_nuc = sum(probs[:keep])
    acc = 0.0
    picked = top40[keep - 1]
    for j in range(keep):
        acc += probs[j] / z_nuc
        if u_rand <= acc:
            picked = top40[j]
            break
    seen_cpu[picked] = 1
    samp_ms = (time.perf_counter_ns() - t_samp0) / 1e6
    return picked, sync_ms, samp_ms


def sample_gpu_resident(
    logits_gpu: torch.Tensor,
    seen_gpu: torch.Tensor,
    scaled_buf: torch.Tensor,
    u_rand: float,
    use_triton: bool,
) -> tuple[int, float, float]:
    """Sampling 100 % resident GPU : seul 1 int32 (4 octets) remonte D2H !"""
    t_samp0 = time.perf_counter_ns()
    inv_t = 1.0 / TEMPERATURE
    if use_triton:
        _penalty_temp_kernel[(triton.cdiv(VOCAB, 1024),)](
            logits_gpu, seen_gpu, scaled_buf, REP_PENALTY, inv_t, N=VOCAB, BLOCK=1024
        )
    else:
        lf = logits_gpu.float()
        pen = torch.where(lf > 0.0, lf / REP_PENALTY, lf * REP_PENALTY)
        scaled_buf.copy_(torch.where(seen_gpu != 0, pen, lf) * inv_t)

    top_vals, top_idx = torch.topk(scaled_buf, TOP_K, largest=True, sorted=True)
    probs = torch.softmax(top_vals, dim=-1)
    cumsum = torch.cumsum(probs, dim=-1)
    # Garde tous les tokens jusqu'au 1er faisant atteindre cumsum >= TOP_P inclus
    keep_mask = (cumsum - probs) < TOP_P
    keep_mask[0] = True
    nuc_probs = torch.where(keep_mask, probs, torch.zeros_like(probs))
    nuc_probs = nuc_probs / nuc_probs.sum()
    nuc_cdf = torch.cumsum(nuc_probs, dim=-1)
    slot = torch.searchsorted(nuc_cdf, torch.tensor(u_rand, device=logits_gpu.device, dtype=torch.float32)).clamp(max=TOP_K - 1)
    tok_gpu = top_idx[slot]
    seen_gpu[tok_gpu] = 1
    samp_ms = (time.perf_counter_ns() - t_samp0) / 1e6

    t_sync0 = time.perf_counter_ns()
    tok_id = int(tok_gpu.item())  # SEULEMENT 4 OCTETS D2H !
    sync_ms = (time.perf_counter_ns() - t_sync0) / 1e6
    return tok_id, sync_ms, samp_ms


def build_hf_tokenizer(vocab: list[bytes], merges: dict[tuple[int, int], int]):
    """Construit le meme tokenizer BPE 32k dans HuggingFace tokenizers (moteur Rust en Python)."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE

    # Mapping bijectif 256 octets -> 256 caracteres Unicode imprimables (convention GPT-2 byte-level)
    byte_to_char = [chr(0x0100 + b) for b in range(256)]
    tok_strs: list[str] = [byte_to_char[b] for b in range(256)]
    hf_vocab: dict[str, int] = {tok_strs[b]: b for b in range(256)}
    # Ordonne les fusions par rang croissant (256..31999)
    ordered = sorted(merges.items(), key=lambda kv: kv[1])
    hf_merges: list[tuple[str, str]] = []
    for (a, b), nid in ordered:
        sa = tok_strs[a]
        sb = tok_strs[b]
        sc = sa + sb
        tok_strs.append(sc)
        hf_vocab[sc] = nid
        hf_merges.append((sa, sb))
    tok = Tokenizer(BPE(vocab=hf_vocab, merges=hf_merges))
    if not hasattr(tok, "encode") and hasattr(tok, "compile"):
        tok = tok.compile()
    return tok, byte_to_char


def bpe_encode_hf(text: str, hf_tok, byte_to_char: list[str]) -> list[int]:
    mapped = "".join(byte_to_char[b] for b in text.encode("utf-8"))
    return hf_tok.encode(mapped).ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["torch_cpu_sample", "torch_gpu_sample", "torch_hf_bpe_gpu", "triton_gpu_sample"],
        required=True,
    )
    args = ap.parse_args()

    t_cold0 = time.perf_counter_ns()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    use_triton = args.mode == "triton_gpu_sample"
    use_gpu_samp = args.mode != "torch_cpu_sample"
    use_hf_bpe = args.mode == "torch_hf_bpe_gpu"

    doc = build_deterministic_document()
    vocab, merges = build_deterministic_bpe_32k()
    hf_tok, hf_b2c = build_hf_tokenizer(vocab, merges) if use_hf_bpe else (None, None)
    embed, lm_head, layers, cos_tab, sin_tab = build_model_gpu(device)
    k_caches = [torch.zeros((N_KV, MAX_SEQ, HEAD_DIM), dtype=torch.float32, device=device) for _ in range(LAYERS)]
    v_caches = [torch.zeros((N_KV, MAX_SEQ, HEAD_DIM), dtype=torch.float32, device=device) for _ in range(LAYERS)]
    seen_gpu = torch.zeros(VOCAB, dtype=torch.uint8, device=device)
    scaled_buf = torch.empty(VOCAB, dtype=torch.float32, device=device)

    # Warmup minimal GPU pour decharger l'init CUDA/Triton hors de la mesure E2E du pipeline
    w_tok = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
    wl = forward_transformer(w_tok, 0, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, use_triton)
    if use_gpu_samp:
        sample_gpu_resident(wl, seen_gpu, scaled_buf, 0.5, use_triton)
    seen_gpu.zero_()
    for l in range(LAYERS):
        k_caches[l].zero_()
        v_caches[l].zero_()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # ---------- MESURE PIPELINE COMPLET E2E ----------
    t_e2e0 = time.perf_counter_ns()

    # 1. Encodage BPE CPU
    t_bpe0 = time.perf_counter_ns()
    if use_hf_bpe:
        prompt_ids = bpe_encode_hf(doc, hf_tok, hf_b2c)
    else:
        prompt_ids = bpe_encode_python(doc, merges)
    bpe_ms = (time.perf_counter_ns() - t_bpe0) / 1e6

    # 2. Transfert H2D + Prefill
    t_tr0 = time.perf_counter_ns()
    prompt_gpu = torch.tensor(prompt_ids, dtype=torch.int64, device=device)
    seen_cpu = bytearray(VOCAB)
    for tid in prompt_ids:
        seen_cpu[tid] = 1
    if use_gpu_samp:
        seen_gpu.zero_()
        seen_gpu[prompt_gpu] = 1

    logits = forward_transformer(prompt_gpu, 0, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, use_triton)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter_ns() - t_tr0) / 1e6
    ttft_e2e_ms = (time.perf_counter_ns() - t_e2e0) / 1e6

    # 3. 256 etapes Decode + Sampling + Decodage incremental UTF-8
    decoder = IncrementalUtf8Decoder(vocab)
    gen_ids: list[int] = []
    tr_ms = prefill_ms
    samp_ms_tot = 0.0
    sync_ms_tot = 0.0
    utf8_ms_tot = 0.0

    # Premier token issu du prefill
    u0 = splitmix64_u01(0)
    if use_gpu_samp:
        cur_tok, sy, sa = sample_gpu_resident(logits, seen_gpu, scaled_buf, u0, use_triton)
    else:
        cur_tok, sy, sa = sample_cpu_naive(logits, seen_cpu, u0)
    sync_ms_tot += sy
    samp_ms_tot += sa
    t_u0 = time.perf_counter_ns()
    decoder.push_token(cur_tok)
    utf8_ms_tot += (time.perf_counter_ns() - t_u0) / 1e6
    gen_ids.append(cur_tok)

    prefill_len = len(prompt_ids)
    tok_buf = torch.empty((1,), dtype=torch.int64, device=device)
    for step in range(1, DECODE_STEPS):
        t_f0 = time.perf_counter_ns()
        tok_buf[0] = cur_tok
        logits = forward_transformer(tok_buf, prefill_len + step - 1, embed, lm_head, layers, k_caches, v_caches, cos_tab, sin_tab, use_triton)
        if not use_gpu_samp:
            # Dans le mode naif, la sync GPU se produit dans .cpu() mesuree par sync_ms
            tr_ms += (time.perf_counter_ns() - t_f0) / 1e6
        else:
            torch.cuda.synchronize()
            tr_ms += (time.perf_counter_ns() - t_f0) / 1e6

        u = splitmix64_u01(step)
        if use_gpu_samp:
            cur_tok, sy, sa = sample_gpu_resident(logits, seen_gpu, scaled_buf, u, use_triton)
        else:
            cur_tok, sy, sa = sample_cpu_naive(logits, seen_cpu, u)
        sync_ms_tot += sy
        samp_ms_tot += sa

        t_u0 = time.perf_counter_ns()
        decoder.push_token(cur_tok)
        utf8_ms_tot += (time.perf_counter_ns() - t_u0) / 1e6
        gen_ids.append(cur_tok)

    final_text = decoder.finalize()
    e2e_ms = (time.perf_counter_ns() - t_e2e0) / 1e6
    cold_wall_ms = (time.perf_counter_ns() - t_cold0) / 1e6

    # Decodage complet + empreinte bit-a-bit (prompt BPE + 256 tokens generes + texte UTF-8)
    e2e_tok_s = DECODE_STEPS / ((e2e_ms - bpe_ms - prefill_ms) / 1000.0)
    ms_per_tok = (e2e_ms - bpe_ms - prefill_ms) / DECODE_STEPS
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    tot_parts = max(bpe_ms + tr_ms + samp_ms_tot + sync_ms_tot + utf8_ms_tot, 1e-6)
    bpe_pct = 100.0 * (bpe_ms + utf8_ms_tot) / tot_parts
    tr_pct = 100.0 * tr_ms / tot_parts
    samp_pct = 100.0 * samp_ms_tot / tot_parts
    sync_pct = 100.0 * sync_ms_tot / tot_parts
    non_gpu_pct = 100.0 - tr_pct

    h = hashlib.sha256()
    for tid in prompt_ids:
        h.update(tid.to_bytes(4, "little"))
    for tid in gen_ids:
        h.update(tid.to_bytes(4, "little"))
    h.update(final_text.encode("utf-8"))
    digest = h.hexdigest()[:16]

    print(
        f"RESULT|exercise=ex12_pipeline_bpe_sampling|lang={args.mode}"
        f"|kernel_ms={ms_per_tok:.4f}|e2e_ms={e2e_ms:.4f}"
        f"|vram_mb={vram_mb:.2f}|metric_name=e2e_tok_s|metric_val={e2e_tok_s:.2f}"
        f"|checksum=sha256:{digest}"
    )
    print(
        f"EXTRA|e2e_tok_s={e2e_tok_s:.2f}|ms_per_tok={ms_per_tok:.4f}|ttft_e2e_ms={ttft_e2e_ms:.2f}"
        f"|bpe_ms={bpe_ms:.2f}|prefill_ms={prefill_ms:.2f}|cold_wall_ms={cold_wall_ms:.1f}"
        f"|bpe_pct={bpe_pct:.1f}|tr_pct={tr_pct:.1f}|samp_pct={samp_pct:.1f}|sync_pct={sync_pct:.1f}"
        f"|non_gpu_pct={non_gpu_pct:.1f}|prompt_toks={prefill_len}|d2h_bytes_tok={4 if use_gpu_samp else VOCAB*4}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
