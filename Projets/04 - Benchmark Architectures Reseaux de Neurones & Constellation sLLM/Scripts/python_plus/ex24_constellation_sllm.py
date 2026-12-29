"""
EX24 — Constellation sLLM Bout-en-Bout (6 Micro-Modèles hétérogènes) (Python+ : NumPy + Numba).
Pipeline complet par requête :
  1. Encodeur Sémantique (Transformer Encodeur 2 couches D=128, 4H, L=16 -> MeanPool+L2)
  2. Routeur d'Intention (ResMLP 2 blocs -> dispatch dynamique vers 1 des 4 spécialistes)
  3. Spécialiste 0 : BitNet 1.58-bit (2 couches ternaires bit-packées D=128, H=512)
  4. Spécialiste 1 : Mamba Selective SSM S6 (2 couches D=128, E=256, N=8, L=32)
  5. Spécialiste 2 : GNN GraphSAGE CSR (2-hop ego-graphe V=1024 deg=10 D=128)
  6. Spécialiste 3 : Transformer Décodeur GQA (4Q/2KV + RoPE + KV-Cache, prefill 16 + 16 tok)
  7. Vérifieur / Garde-fou (MLP 256->64->8 classes + score de confiance)
Streaming 32 requêtes séquentielles (avec chronométrage fin par étage) + Batch concurrent 4×32.
"""

from __future__ import annotations

import math
import time
import numpy as np
from numba import njit, prange
import nn_common as C

D = 128
L_Q = 16
HEADS = 4
HD = 32
KV_HEADS = 2
H_ENC = 256
H_BIT = 512
E_SSM = 256
N_SSM = 8
L_SSM = 32
V_G = 1024
DEG_G = 10
GEN_TOKS = 16
N_VER = 8
N_QUERIES = 32
BATCH_REPS = 4


@njit(cache=True)
def rms_norm(x: np.ndarray, out: np.ndarray) -> None:
    n = x.shape[0]
    ss = np.float32(0.0)
    for i in range(n):
        ss += x[i] * x[i]
    inv = np.float32(1.0 / math.sqrt(float(ss) / float(n) + 1e-5))
    for i in range(n):
        out[i] = x[i] * inv


@njit(cache=True)
def mv(w: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
    m, k = w.shape
    for r in range(m):
        acc = np.float32(0.0)
        for c in range(k):
            acc += w[r, c] * x[c]
        out[r] = acc


@njit(cache=True)
def pack_bitnet(out_dim: int, in_dim: int, seed: np.uint64) -> tuple[np.ndarray, np.ndarray]:
    nb = in_dim // 4
    packed = np.empty((out_dim, nb), dtype=np.uint8)
    scales = np.empty(out_dim, dtype=np.float32)
    state = seed
    inv_u53 = np.float64(1.0 / 9007199254740992.0)
    base = 1.0 / math.sqrt(float(in_dim))
    for r in range(out_dim):
        state, su = C.splitmix64_next(state)
        scales[r] = np.float32(base * (0.8 + 0.4 * np.float64(su >> np.uint64(11)) * inv_u53))
        for b in range(nb):
            bv = np.uint8(0)
            for k in range(4):
                state, u = C.splitmix64_next(state)
                bv = np.uint8(bv | (np.uint8(u % np.uint64(3)) << np.uint8(2 * k)))
            packed[r, b] = bv
    return packed, scales


@njit(cache=True)
def bitnet_mv(packed: np.ndarray, scales: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
    m, nb = packed.shape
    for r in range(m):
        acc = np.float32(0.0)
        for b in range(nb):
            bv = packed[r, b]
            c = b * 4
            c0 = bv & np.uint8(3)
            if c0 == 1: acc += x[c]
            elif c0 == 2: acc -= x[c]
            c1 = (bv >> np.uint8(2)) & np.uint8(3)
            if c1 == 1: acc += x[c + 1]
            elif c1 == 2: acc -= x[c + 1]
            c2 = (bv >> np.uint8(4)) & np.uint8(3)
            if c2 == 1: acc += x[c + 2]
            elif c2 == 2: acc -= x[c + 2]
            c3 = (bv >> np.uint8(6)) & np.uint8(3)
            if c3 == 1: acc += x[c + 3]
            elif c3 == 2: acc -= x[c + 3]
        out[r] = acc * scales[r]


@njit(cache=True)
def build_kg_csr(seed: np.uint64) -> tuple[np.ndarray, np.ndarray]:
    rp = np.empty(V_G + 1, dtype=np.int64)
    ci = np.empty(V_G * DEG_G, dtype=np.int64)
    state = seed
    for u in range(V_G):
        rp[u] = u * DEG_G
        ci[u * DEG_G] = u
        for e in range(1, DEG_G):
            state, r = C.splitmix64_next(state)
            ci[u * DEG_G + e] = int(r % np.uint64(32)) if e < 3 else int(r % np.uint64(V_G))
    rp[V_G] = V_G * DEG_G
    return rp, ci


@njit(cache=True)
def apply_rope(vec: np.ndarray, n_heads: int, pos: int) -> None:
    half = HD // 2
    for h in range(n_heads):
        off = h * HD
        for i in range(half):
            theta = float(pos) * (10000.0 ** (-2.0 * float(i) / float(HD)))
            cs = np.float32(math.cos(theta))
            sn = np.float32(math.sin(theta))
            x0 = vec[off + i]
            x1 = vec[off + half + i]
            vec[off + i] = x0 * cs - x1 * sn
            vec[off + half + i] = x0 * sn + x1 * cs


# 1) Encodeur Sémantique (Transformer 2 couches)
@njit(cache=True)
def run_encoder(
    xq: np.ndarray,
    wq: np.ndarray, wk: np.ndarray, wv: np.ndarray, wo: np.ndarray,
    wf1: np.ndarray, wf2: np.ndarray,
    emb_out: np.ndarray,
) -> None:
    h = xq.copy()
    xn = np.empty(D, dtype=np.float32)
    q = np.empty((L_Q, D), dtype=np.float32)
    k = np.empty((L_Q, D), dtype=np.float32)
    v = np.empty((L_Q, D), dtype=np.float32)
    ctx = np.empty(D, dtype=np.float32)
    proj = np.empty(D, dtype=np.float32)
    ff = np.empty(H_ENC, dtype=np.float32)
    scores = np.empty(L_Q, dtype=np.float32)
    scale = np.float32(1.0 / math.sqrt(float(HD)))

    for l in range(2):
        for t in range(L_Q):
            rms_norm(h[t], xn)
            mv(wq[l], xn, q[t])
            mv(wk[l], xn, k[t])
            mv(wv[l], xn, v[t])
        for t in range(L_Q):
            for hd in range(HEADS):
                off = hd * HD
                mx = np.float32(-1e30)
                for s in range(L_Q):
                    dot = np.float32(0.0)
                    for d in range(HD):
                        dot += q[t, off + d] * k[s, off + d]
                    sv = dot * scale
                    scores[s] = sv
                    if sv > mx: mx = sv
                sm = np.float32(0.0)
                for s in range(L_Q):
                    ev = np.float32(math.exp(float(scores[s] - mx)))
                    scores[s] = ev
                    sm += ev
                inv = np.float32(1.0) / sm
                for d in range(HD):
                    acc = np.float32(0.0)
                    for s in range(L_Q):
                        acc += (scores[s] * inv) * v[s, off + d]
                    ctx[off + d] = acc
            mv(wo[l], ctx, proj)
            for d in range(D):
                h[t, d] += proj[d]
            rms_norm(h[t], xn)
            mv(wf1[l], xn, ff)
            for i in range(H_ENC):
                fv = ff[i]
                ff[i] = np.float32(float(fv) / (1.0 + math.exp(-float(fv))))
            mv(wf2[l], ff, proj)
            for d in range(D):
                h[t, d] += proj[d]

    inv_l = np.float32(1.0 / L_Q)
    ss = np.float32(0.0)
    for d in range(D):
        acc = np.float32(0.0)
        for t in range(L_Q):
            acc += h[t, d]
        val = acc * inv_l
        emb_out[d] = val
        ss += val * val
    inv_n = np.float32(1.0 / (math.sqrt(float(ss)) + 1e-6))
    for d in range(D):
        emb_out[d] *= inv_n


# 2) Routeur d'Intention (ResMLP 2 blocs)
@njit(cache=True)
def run_router(
    emb: np.ndarray,
    wr1: np.ndarray, wr2: np.ndarray, wr_head: np.ndarray,
) -> int:
    h = emb.copy()
    xn = np.empty(D, dtype=np.float32)
    mid = np.empty(H_ENC, dtype=np.float32)
    delta = np.empty(D, dtype=np.float32)
    for l in range(2):
        rms_norm(h, xn)
        mv(wr1[l], xn, mid)
        for i in range(H_ENC):
            v = mid[i]
            mid[i] = np.float32(float(v) / (1.0 + math.exp(-float(v))))
        mv(wr2[l], mid, delta)
        for d in range(D):
            h[d] += delta[d]
    logits = np.empty(4, dtype=np.float32)
    mv(wr_head, h, logits)
    best = 0
    for c in range(1, 4):
        if logits[c] > logits[best]:
            best = c
    return best


# 3) Spécialiste 0 : BitNet 1.58-bit
@njit(cache=True)
def run_spec_bitnet(
    emb: np.ndarray,
    bu0: np.ndarray, bsu0: np.ndarray, bd0: np.ndarray, bsd0: np.ndarray,
    bu1: np.ndarray, bsu1: np.ndarray, bd1: np.ndarray, bsd1: np.ndarray,
    out: np.ndarray,
) -> None:
    for d in range(D):
        out[d] = emb[d]
    xn = np.empty(D, dtype=np.float32)
    mid = np.empty(H_BIT, dtype=np.float32)
    dl = np.empty(D, dtype=np.float32)
    rms_norm(out, xn)
    bitnet_mv(bu0, bsu0, xn, mid)
    for i in range(H_BIT):
        v = mid[i]
        mid[i] = v * v if v > np.float32(0.0) else np.float32(0.0)
    bitnet_mv(bd0, bsd0, mid, dl)
    for d in range(D):
        out[d] += dl[d]
    rms_norm(out, xn)
    bitnet_mv(bu1, bsu1, xn, mid)
    for i in range(H_BIT):
        v = mid[i]
        mid[i] = v * v if v > np.float32(0.0) else np.float32(0.0)
    bitnet_mv(bd1, bsd1, mid, dl)
    for d in range(D):
        out[d] += dl[d]


# 4) Spécialiste 1 : Mamba Selective SSM S6
@njit(cache=True)
def run_spec_mamba(
    emb: np.ndarray, xq: np.ndarray,
    w_in: np.ndarray, w_dt: np.ndarray, w_b: np.ndarray, w_c: np.ndarray, w_out: np.ndarray, a_log: np.ndarray,
    out: np.ndarray,
) -> None:
    seq = np.empty((L_SSM, D), dtype=np.float32)
    for t in range(L_SSM):
        src = t % L_Q
        for d in range(D):
            seq[t, d] = np.float32(0.5) * xq[src, d] + np.float32(0.5) * emb[d]
    xn = np.empty(D, dtype=np.float32)
    u_vec = np.empty(E_SSM, dtype=np.float32)
    z_vec = np.empty(E_SSM, dtype=np.float32)
    dt_v = np.empty(E_SSM, dtype=np.float32)
    b_v = np.empty(N_SSM, dtype=np.float32)
    c_v = np.empty(N_SSM, dtype=np.float32)
    y_e = np.empty(E_SSM, dtype=np.float32)
    proj = np.empty(D, dtype=np.float32)

    for l in range(2):
        ssm_h = np.zeros((E_SSM, N_SSM), dtype=np.float32)
        for t in range(L_SSM):
            rms_norm(seq[t], xn)
            # Projection in -> u et z
            for e in range(E_SSM):
                au = np.float32(0.0)
                az = np.float32(0.0)
                for d in range(D):
                    au += w_in[l, e, d] * xn[d]
                    az += w_in[l, E_SSM + e, d] * xn[d]
                u_vec[e] = np.float32(float(au) / (1.0 + math.exp(-float(au))))
                z_vec[e] = np.float32(float(az) / (1.0 + math.exp(-float(az))))
            mv(w_dt[l], u_vec, dt_v)
            mv(w_b[l], u_vec, b_v)
            mv(w_c[l], u_vec, c_v)
            for e in range(E_SSM):
                dt_raw = float(dt_v[e])
                dt = np.float32(dt_raw if dt_raw > 15.0 else math.log(1.0 + math.exp(dt_raw))) * np.float32(0.1)
                ue = u_vec[e]
                acc_y = np.float32(0.0)
                for n in range(N_SSM):
                    a_val = -np.float32(math.exp(float(a_log[l, e, n])))
                    da = np.float32(math.exp(float(dt * a_val)))
                    st = da * ssm_h[e, n] + (dt * b_v[n]) * ue
                    ssm_h[e, n] = st
                    acc_y += st * c_v[n]
                y_e[e] = (acc_y + ue) * z_vec[e]
            mv(w_out[l], y_e, proj)
            for d in range(D):
                seq[t, d] += proj[d]
    for d in range(D):
        out[d] = seq[L_SSM - 1, d]


# 5) Spécialiste 2 : GNN GraphSAGE CSR (2-hop ego-graphe)
@njit(cache=True)
def run_spec_gnn(
    emb: np.ndarray, target_u: int,
    rp: np.ndarray, ci: np.ndarray, kg_x: np.ndarray,
    ws1: np.ndarray, wn1: np.ndarray, ws2: np.ndarray, wn2: np.ndarray,
    out: np.ndarray,
) -> None:
    inv_deg = np.float32(1.0 / DEG_G)
    h1_loc = np.empty((DEG_G, D), dtype=np.float32)
    agg = np.empty(D, dtype=np.float32)
    p1 = np.empty(D, dtype=np.float32)
    p2 = np.empty(D, dtype=np.float32)
    u_st = rp[target_u]
    for k in range(DEG_G):
        wk = ci[u_st + k]
        w_st = rp[wk]
        for d in range(D):
            agg[d] = np.float32(0.0)
        for j in range(DEG_G):
            nb = ci[w_st + j]
            for d in range(D):
                agg[d] += kg_x[nb, d]
        for d in range(D):
            agg[d] *= inv_deg
        mv(ws1, kg_x[wk], p1)
        mv(wn1, agg, p2)
        for d in range(D):
            v = p1[d] + p2[d] + np.float32(0.25) * emb[d]
            h1_loc[k, d] = v if v > np.float32(0.0) else np.float32(0.0)

    for d in range(D):
        agg[d] = np.float32(0.0)
    for k in range(DEG_G):
        for d in range(D):
            agg[d] += h1_loc[k, d]
    for d in range(D):
        agg[d] *= inv_deg
    mv(ws2, h1_loc[0], p1)
    mv(wn2, agg, p2)
    for d in range(D):
        out[d] = p1[d] + p2[d] + emb[d]


# 6) Spécialiste 3 : Transformer Décodeur GQA (4Q/2KV + RoPE + KV-Cache)
@njit(cache=True)
def run_spec_decoder(
    emb: np.ndarray, xq: np.ndarray,
    wq: np.ndarray, wk: np.ndarray, wv: np.ndarray, wo: np.ndarray,
    wf1: np.ndarray, wf2: np.ndarray,
    out: np.ndarray,
) -> None:
    max_len = L_Q + GEN_TOKS
    kv_dim = KV_HEADS * HD
    k_cache = np.empty((2, max_len, kv_dim), dtype=np.float32)
    v_cache = np.empty((2, max_len, kv_dim), dtype=np.float32)
    xn = np.empty(D, dtype=np.float32)
    qv = np.empty(D, dtype=np.float32)
    kv = np.empty(kv_dim, dtype=np.float32)
    vv = np.empty(kv_dim, dtype=np.float32)
    ctx = np.empty(D, dtype=np.float32)
    proj = np.empty(D, dtype=np.float32)
    ff = np.empty(H_ENC, dtype=np.float32)
    scores = np.empty(max_len, dtype=np.float32)
    scale = np.float32(1.0 / math.sqrt(float(HD)))
    cur = np.empty(D, dtype=np.float32)

    for step in range(max_len):
        if step < L_Q:
            for d in range(D):
                cur[d] = xq[step, d]
        else:
            for d in range(D):
                cur[d] = np.float32(0.8) * cur[d] + np.float32(0.2) * emb[d]

        for l in range(2):
            rms_norm(cur, xn)
            mv(wq[l], xn, qv)
            mv(wk[l], xn, kv)
            mv(wv[l], xn, vv)
            apply_rope(qv, HEADS, step)
            apply_rope(kv, KV_HEADS, step)
            for j in range(kv_dim):
                k_cache[l, step, j] = kv[j]
                v_cache[l, step, j] = vv[j]
            for h in range(HEADS):
                kvh = h // 2
                q_off = h * HD
                k_off = kvh * HD
                mx = np.float32(-1e30)
                for s in range(step + 1):
                    dot = np.float32(0.0)
                    for d in range(HD):
                        dot += qv[q_off + d] * k_cache[l, s, k_off + d]
                    sv = dot * scale
                    scores[s] = sv
                    if sv > mx: mx = sv
                sm = np.float32(0.0)
                for s in range(step + 1):
                    ev = np.float32(math.exp(float(scores[s] - mx)))
                    scores[s] = ev
                    sm += ev
                inv = np.float32(1.0) / sm
                for d in range(HD):
                    acc = np.float32(0.0)
                    for s in range(step + 1):
                        acc += (scores[s] * inv) * v_cache[l, s, k_off + d]
                    ctx[q_off + d] = acc
            mv(wo[l], ctx, proj)
            for d in range(D):
                cur[d] += proj[d]
            rms_norm(cur, xn)
            mv(wf1[l], xn, ff)
            for i in range(H_ENC):
                fv = ff[i]
                ff[i] = np.float32(float(fv) / (1.0 + math.exp(-float(fv))))
            mv(wf2[l], ff, proj)
            for d in range(D):
                cur[d] += proj[d]

    for d in range(D):
        out[d] = cur[d]


# 7) Vérifieur / Garde-fou
@njit(cache=True)
def run_verifier(
    emb: np.ndarray, spec_out: np.ndarray,
    wv1: np.ndarray, wv2: np.ndarray,
    verdict_out: np.ndarray,
) -> int:
    cat = np.empty(D * 2, dtype=np.float32)
    for d in range(D):
        cat[d] = emb[d]
        cat[D + d] = spec_out[d]
    hid = np.empty(64, dtype=np.float32)
    mv(wv1, cat, hid)
    for i in range(64):
        v = hid[i]
        hid[i] = np.float32(float(v) / (1.0 + math.exp(-float(v))))
    mv(wv2, hid, verdict_out)
    best = 0
    for c in range(1, N_VER):
        if verdict_out[c] > verdict_out[best]:
            best = c
    return best


@njit(cache=True)
def run_batch_seq(
    x_all,
    ewq, ewk, ewv, ewo, ewf1, ewf2,
    wr1, wr2, wrh,
    bu0, bsu0, bd0, bsd0, bu1, bsu1, bd1, bsd1,
    m_in, m_dt, m_b, m_c, m_out, m_alog,
    rp, ci, kg_x, ws1, wn1, ws2, wn2,
    dwq, dwk, dwv, dwo, dwf1, dwf2,
    wv1, wv2,
):
    n = x_all.shape[0]
    verdicts = np.empty((n, N_VER), dtype=np.float32)
    exp_ids = np.empty(n, dtype=np.int64)
    ver_cls = np.empty(n, dtype=np.int64)
    emb = np.empty(D, dtype=np.float32)
    sout = np.empty(D, dtype=np.float32)
    for q in range(n):
        run_encoder(x_all[q], ewq, ewk, ewv, ewo, ewf1, ewf2, emb)
        eid = run_router(emb, wr1, wr2, wrh)
        exp_ids[q] = eid
        if eid == 0:
            run_spec_bitnet(emb, bu0, bsu0, bd0, bsd0, bu1, bsu1, bd1, bsd1, sout)
        elif eid == 1:
            run_spec_mamba(emb, x_all[q], m_in, m_dt, m_b, m_c, m_out, m_alog, sout)
        elif eid == 2:
            run_spec_gnn(emb, (q * 47 + 13) % V_G, rp, ci, kg_x, ws1, wn1, ws2, wn2, sout)
        else:
            run_spec_decoder(emb, x_all[q], dwq, dwk, dwv, dwo, dwf1, dwf2, sout)
        ver_cls[q] = run_verifier(emb, sout, wv1, wv2, verdicts[q])
    return verdicts, exp_ids, ver_cls


@njit(cache=True, parallel=True)
def run_batch_par(
    x_all,
    ewq, ewk, ewv, ewo, ewf1, ewf2,
    wr1, wr2, wrh,
    bu0, bsu0, bd0, bsd0, bu1, bsu1, bd1, bsd1,
    m_in, m_dt, m_b, m_c, m_out, m_alog,
    rp, ci, kg_x, ws1, wn1, ws2, wn2,
    dwq, dwk, dwv, dwo, dwf1, dwf2,
    wv1, wv2,
):
    n = x_all.shape[0]
    verdicts = np.empty((n, N_VER), dtype=np.float32)
    exp_ids = np.empty(n, dtype=np.int64)
    ver_cls = np.empty(n, dtype=np.int64)
    for q in prange(n):
        emb = np.empty(D, dtype=np.float32)
        sout = np.empty(D, dtype=np.float32)
        run_encoder(x_all[q], ewq, ewk, ewv, ewo, ewf1, ewf2, emb)
        eid = run_router(emb, wr1, wr2, wrh)
        exp_ids[q] = eid
        if eid == 0:
            run_spec_bitnet(emb, bu0, bsu0, bd0, bsd0, bu1, bsu1, bd1, bsd1, sout)
        elif eid == 1:
            run_spec_mamba(emb, x_all[q], m_in, m_dt, m_b, m_c, m_out, m_alog, sout)
        elif eid == 2:
            run_spec_gnn(emb, (q * 47 + 13) % V_G, rp, ci, kg_x, ws1, wn1, ws2, wn2, sout)
        else:
            run_spec_decoder(emb, x_all[q], dwq, dwk, dwv, dwo, dwf1, dwf2, sout)
        ver_cls[q] = run_verifier(emb, sout, wv1, wv2, verdicts[q])
    return verdicts, exp_ids, ver_cls


def init_all():
    ewq = C.init_uniform((2, D, D), 0.08, 0x2410)
    ewk = C.init_uniform((2, D, D), 0.08, 0x2411)
    ewv = C.init_uniform((2, D, D), 0.08, 0x2412)
    ewo = C.init_uniform((2, D, D), 0.06, 0x2413)
    ewf1 = C.init_uniform((2, H_ENC, D), 0.07, 0x2414)
    ewf2 = C.init_uniform((2, D, H_ENC), 0.05, 0x2415)

    wr1 = C.init_uniform((2, H_ENC, D), 0.07, 0x2420)
    wr2 = C.init_uniform((2, D, H_ENC), 0.05, 0x2421)
    wrh = C.init_uniform((4, D), 0.06, 0x2422)
    for c in range(4):
        wrh[c, c * 32 : (c + 1) * 32] += np.float32(0.35)

    bu0, bsu0 = pack_bitnet(H_BIT, D, np.uint64(0x2430))
    bd0, bsd0 = pack_bitnet(D, H_BIT, np.uint64(0x2431))
    bu1, bsu1 = pack_bitnet(H_BIT, D, np.uint64(0x2432))
    bd1, bsd1 = pack_bitnet(D, H_BIT, np.uint64(0x2433))

    m_in = C.init_uniform((2, 2 * E_SSM, D), 0.07, 0x2440)
    m_dt = C.init_uniform((2, E_SSM, E_SSM), 0.04, 0x2441)
    m_b = C.init_uniform((2, N_SSM, E_SSM), 0.06, 0x2442)
    m_c = C.init_uniform((2, N_SSM, E_SSM), 0.06, 0x2443)
    m_out = C.init_uniform((2, D, E_SSM), 0.05, 0x2444)
    m_alog = C.init_uniform((2, E_SSM, N_SSM), 0.5, 0x2445)

    rp, ci = build_kg_csr(np.uint64(0x2450))
    kg_x = C.init_normal((V_G, D), 0.5, 0x2451)
    ws1 = C.init_uniform((D, D), 0.08, 0x2452)
    wn1 = C.init_uniform((D, D), 0.08, 0x2453)
    ws2 = C.init_uniform((D, D), 0.08, 0x2454)
    wn2 = C.init_uniform((D, D), 0.08, 0x2455)

    kv_dim = KV_HEADS * HD
    dwq = C.init_uniform((2, D, D), 0.08, 0x2460)
    dwk = C.init_uniform((2, kv_dim, D), 0.08, 0x2461)
    dwv = C.init_uniform((2, kv_dim, D), 0.08, 0x2462)
    dwo = C.init_uniform((2, D, D), 0.06, 0x2463)
    dwf1 = C.init_uniform((2, H_ENC, D), 0.07, 0x2464)
    dwf2 = C.init_uniform((2, D, H_ENC), 0.05, 0x2465)

    wv1 = C.init_uniform((64, D * 2), 0.07, 0x2470)
    wv2 = C.init_uniform((N_VER, 64), 0.12, 0x2471)

    x_all = C.init_normal((N_QUERIES, L_Q, D), 0.45, 0x2401)
    for q in range(N_QUERIES):
        dom = q % 4
        x_all[q, :, dom * 32 : (dom + 1) * 32] += np.float32(0.8)

    return (
        x_all,
        ewq, ewk, ewv, ewo, ewf1, ewf2,
        wr1, wr2, wrh,
        bu0, bsu0, bd0, bsd0, bu1, bsu1, bd1, bsd1,
        m_in, m_dt, m_b, m_c, m_out, m_alog,
        rp, ci, kg_x, ws1, wn1, ws2, wn2,
        dwq, dwk, dwv, dwo, dwf1, dwf2,
        wv1, wv2,
    )


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    C.warmup_common()
    args = init_all()
    x_all = args[0]
    (
        _,
        ewq, ewk, ewv, ewo, ewf1, ewf2,
        wr1, wr2, wrh,
        bu0, bsu0, bd0, bsd0, bu1, bsu1, bd1, bsd1,
        m_in, m_dt, m_b, m_c, m_out, m_alog,
        rp, ci, kg_x, ws1, wn1, ws2, wn2,
        dwq, dwk, dwv, dwo, dwf1, dwf2,
        wv1, wv2,
    ) = args

    # Warmup JIT des 2 modes batch (sur 4 requêtes couvrant les 4 experts)
    _ = run_batch_seq(x_all[:4], *args[1:])
    _ = run_batch_par(x_all[:4], *args[1:])

    emb = np.empty(D, dtype=np.float32)
    sout = np.empty(D, dtype=np.float32)
    v_log = np.empty(N_VER, dtype=np.float32)

    enc_ns = rtr_ns = s0_ns = s1_ns = s2_ns = s3_ns = ver_ns = 0
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    stream_norm = 0.0
    conf_sum = 0.0

    t0 = time.perf_counter_ns()
    for q in range(N_QUERIES):
        tq0 = time.perf_counter_ns()

        te0 = time.perf_counter_ns()
        run_encoder(x_all[q], ewq, ewk, ewv, ewo, ewf1, ewf2, emb)
        te1 = time.perf_counter_ns()
        enc_ns += te1 - te0

        eid = run_router(emb, wr1, wr2, wrh)
        tr1 = time.perf_counter_ns()
        rtr_ns += tr1 - te1

        if eid == 0:
            run_spec_bitnet(emb, bu0, bsu0, bd0, bsd0, bu1, bsu1, bd1, bsd1, sout)
            ts1 = time.perf_counter_ns()
            s0_ns += ts1 - tr1
        elif eid == 1:
            run_spec_mamba(emb, x_all[q], m_in, m_dt, m_b, m_c, m_out, m_alog, sout)
            ts1 = time.perf_counter_ns()
            s1_ns += ts1 - tr1
        elif eid == 2:
            run_spec_gnn(emb, (q * 47 + 13) % V_G, rp, ci, kg_x, ws1, wn1, ws2, wn2, sout)
            ts1 = time.perf_counter_ns()
            s2_ns += ts1 - tr1
        else:
            run_spec_decoder(emb, x_all[q], dwq, dwk, dwv, dwo, dwf1, dwf2, sout)
            ts1 = time.perf_counter_ns()
            s3_ns += ts1 - tr1

        vc = run_verifier(emb, sout, wv1, wv2, v_log)
        tv1 = time.perf_counter_ns()
        ver_ns += tv1 - ts1

        b1_lat_us.append((tv1 - tq0) / 1_000.0)
        exact_vals.append(int(eid * 16 + vc))
        stream_norm += C.l2_norm_f64(v_log)
        conf_sum += 1.0 / (1.0 + math.exp(-float(v_log[vc])))

    tb = time.perf_counter_ns()
    batch_fn = run_batch_par if n_threads > 1 else run_batch_seq
    verdicts = np.empty((N_QUERIES, N_VER), dtype=np.float32)
    b_eids = np.empty(N_QUERIES, dtype=np.int64)
    b_vcs = np.empty(N_QUERIES, dtype=np.int64)
    for _ in range(BATCH_REPS):
        verdicts, b_eids, b_vcs = batch_fn(x_all, *args[1:])
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for q in range(N_QUERIES):
        exact_vals.append(int(b_eids[q] * 16 + b_vcs[q]))

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    v0 = stream_norm / N_QUERIES
    v1 = conf_sum / N_QUERIES
    v2 = C.l2_norm_f64(verdicts)
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = (N_QUERIES * (1 + BATCH_REPS)) / (elapsed_ms / 1000.0)
    mode = C.get_mode(n_threads)
    print(f"RESULT|exercise=ex24_constellation_sllm|lang=python_plus|mode={mode}|elapsed_ms={elapsed_ms:.3f}|checksum={chk}")
    print(
        f"EXTRA|b1_p50_us={C.percentile_us(b1_lat_us, 50.0):.2f}|b1_p99_us={C.percentile_us(b1_lat_us, 99.0):.2f}|"
        f"batch_ms={batch_ms:.3f}|train_ms=0.000|throughput={throughput:.2f}|unit=queries/s|"
        f"enc_ms={enc_ns/1e6:.3f}|rtr_ms={rtr_ns/1e6:.3f}|s0_bitnet_ms={s0_ns/1e6:.3f}|"
        f"s1_mamba_ms={s1_ns/1e6:.3f}|s2_gnn_ms={s2_ns/1e6:.3f}|s3_dec_ms={s3_ns/1e6:.3f}|ver_ms={ver_ns/1e6:.3f}"
    )


if __name__ == "__main__":
    main()
