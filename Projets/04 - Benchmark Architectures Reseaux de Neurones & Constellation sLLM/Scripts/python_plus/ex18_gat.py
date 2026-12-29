"""
EX18 — GAT (Graph Attention Network, 2 couches, 4 têtes, CSR Power-Law) (Python+).
V=2048 nœuds, E=24 576 arêtes (deg=12), D=64 (4 têtes × 16), N_CLS=16.
Streaming B=1 (64 requêtes locales 2-hop) + Full-Graph (8 passes complètes).
"""

from __future__ import annotations

import math
import time
import numpy as np
from numba import njit, prange
import nn_common as C

V_NODES = 2048
DEG = 12
N_EDGES = V_NODES * DEG
D = 64
HEADS = 4
HD = 16
N_CLS = 16
B1_N = 64
FULL_REPS = 8
ALPHA = np.float32(0.2)


@njit(cache=True)
def build_powerlaw_csr(seed: np.uint64) -> tuple[np.ndarray, np.ndarray]:
    row_ptr = np.empty(V_NODES + 1, dtype=np.int64)
    col_idx = np.empty(N_EDGES, dtype=np.int64)
    state = seed
    for u in range(V_NODES):
        row_ptr[u] = u * DEG
        base = u * DEG
        col_idx[base] = u
        for e in range(1, DEG):
            state, r = C.splitmix64_next(state)
            if e < 4:
                col_idx[base + e] = int(r % np.uint64(64))
            else:
                col_idx[base + e] = int(r % np.uint64(V_NODES))
    row_ptr[V_NODES] = N_EDGES
    return row_ptr, col_idx


@njit(cache=True)
def gat_attn_scores(z: np.ndarray, a_src: np.ndarray, a_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = z.shape[0]
    s_src = np.empty((v, HEADS), dtype=np.float32)
    s_dst = np.empty((v, HEADS), dtype=np.float32)
    for u in range(v):
        for h in range(HEADS):
            off = h * HD
            asum = np.float32(0.0)
            bsum = np.float32(0.0)
            for d in range(HD):
                zv = z[u, off + d]
                asum += zv * a_src[off + d]
                bsum += zv * a_dst[off + d]
            s_src[u, h] = asum
            s_dst[u, h] = bsum
    return s_src, s_dst


@njit(cache=True)
def gat_layer_agg_seq(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    z: np.ndarray,
    s_src: np.ndarray,
    s_dst: np.ndarray,
) -> np.ndarray:
    v = z.shape[0]
    out = np.empty((v, D), dtype=np.float32)
    e_buf = np.empty(DEG, dtype=np.float32)
    for u in range(v):
        start = row_ptr[u]
        for h in range(HEADS):
            off = h * HD
            su = s_src[u, h]
            mx = np.float32(-1e30)
            for k in range(DEG):
                nb = col_idx[start + k]
                val = su + s_dst[nb, h]
                if val < np.float32(0.0):
                    val = val * ALPHA
                e_buf[k] = val
                if val > mx:
                    mx = val
            sm = np.float32(0.0)
            for k in range(DEG):
                ev = np.float32(math.exp(float(e_buf[k] - mx)))
                e_buf[k] = ev
                sm += ev
            inv_sm = np.float32(1.0) / sm
            for d in range(HD):
                acc = np.float32(0.0)
                for k in range(DEG):
                    nb = col_idx[start + k]
                    acc += (e_buf[k] * inv_sm) * z[nb, off + d]
                if acc <= np.float32(0.0):
                    acc = np.float32(math.exp(float(acc)) - 1.0)
                out[u, off + d] = acc
    return out


@njit(cache=True, parallel=True)
def gat_layer_agg_par(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    z: np.ndarray,
    s_src: np.ndarray,
    s_dst: np.ndarray,
) -> np.ndarray:
    v = z.shape[0]
    out = np.empty((v, D), dtype=np.float32)
    for u in prange(v):
        start = row_ptr[u]
        e_buf = np.empty(DEG, dtype=np.float32)
        for h in range(HEADS):
            off = h * HD
            su = s_src[u, h]
            mx = np.float32(-1e30)
            for k in range(DEG):
                nb = col_idx[start + k]
                val = su + s_dst[nb, h]
                if val < np.float32(0.0):
                    val = val * ALPHA
                e_buf[k] = val
                if val > mx:
                    mx = val
            sm = np.float32(0.0)
            for k in range(DEG):
                ev = np.float32(math.exp(float(e_buf[k] - mx)))
                e_buf[k] = ev
                sm += ev
            inv_sm = np.float32(1.0) / sm
            for d in range(HD):
                acc = np.float32(0.0)
                for k in range(DEG):
                    nb = col_idx[start + k]
                    acc += (e_buf[k] * inv_sm) * z[nb, off + d]
                if acc <= np.float32(0.0):
                    acc = np.float32(math.exp(float(acc)) - 1.0)
                out[u, off + d] = acc
    return out


@njit(cache=True)
def matvec_nt(w: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
    m, k = w.shape
    for r in range(m):
        acc = np.float32(0.0)
        for c in range(k):
            acc += w[r, c] * x[c]
        out[r] = acc


@njit(cache=True)
def gat_b1_query(
    u: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    x: np.ndarray,
    w1: np.ndarray,
    a1_src: np.ndarray,
    a1_dst: np.ndarray,
    w2: np.ndarray,
    a2_src: np.ndarray,
    a2_dst: np.ndarray,
    w_cls: np.ndarray,
) -> np.ndarray:
    h1_loc = np.empty((DEG, D), dtype=np.float32)
    z_w = np.empty(D, dtype=np.float32)
    z_nb = np.empty((DEG, D), dtype=np.float32)
    e_buf = np.empty(DEG, dtype=np.float32)

    u_start = row_ptr[u]
    # Layer 1 on each 1-hop neighbor w_k of u
    for k in range(DEG):
        wk = col_idx[u_start + k]
        matvec_nt(w1, x[wk], z_w)
        w_start = row_ptr[wk]
        for j in range(DEG):
            nb = col_idx[w_start + j]
            matvec_nt(w1, x[nb], z_nb[j])
        for h in range(HEADS):
            off = h * HD
            sw = np.float32(0.0)
            for d in range(HD):
                sw += z_w[off + d] * a1_src[off + d]
            mx = np.float32(-1e30)
            for j in range(DEG):
                sd = np.float32(0.0)
                for d in range(HD):
                    sd += z_nb[j, off + d] * a1_dst[off + d]
                val = sw + sd
                if val < np.float32(0.0):
                    val = val * ALPHA
                e_buf[j] = val
                if val > mx:
                    mx = val
            sm = np.float32(0.0)
            for j in range(DEG):
                ev = np.float32(math.exp(float(e_buf[j] - mx)))
                e_buf[j] = ev
                sm += ev
            inv_sm = np.float32(1.0) / sm
            for d in range(HD):
                acc = np.float32(0.0)
                for j in range(DEG):
                    acc += (e_buf[j] * inv_sm) * z_nb[j, off + d]
                if acc <= np.float32(0.0):
                    acc = np.float32(math.exp(float(acc)) - 1.0)
                h1_loc[k, off + d] = acc

    # Layer 2 on target node u (k=0 is self-loop u)
    z2 = np.empty((DEG, D), dtype=np.float32)
    for k in range(DEG):
        matvec_nt(w2, h1_loc[k], z2[k])
    h2_u = np.empty(D, dtype=np.float32)
    for h in range(HEADS):
        off = h * HD
        su = np.float32(0.0)
        for d in range(HD):
            su += z2[0, off + d] * a2_src[off + d]
        mx = np.float32(-1e30)
        for k in range(DEG):
            sd = np.float32(0.0)
            for d in range(HD):
                sd += z2[k, off + d] * a2_dst[off + d]
            val = su + sd
            if val < np.float32(0.0):
                val = val * ALPHA
            e_buf[k] = val
            if val > mx:
                mx = val
        sm = np.float32(0.0)
        for k in range(DEG):
            ev = np.float32(math.exp(float(e_buf[k] - mx)))
            e_buf[k] = ev
            sm += ev
        inv_sm = np.float32(1.0) / sm
        for d in range(HD):
            acc = np.float32(0.0)
            for k in range(DEG):
                acc += (e_buf[k] * inv_sm) * z2[k, off + d]
            if acc <= np.float32(0.0):
                acc = np.float32(math.exp(float(acc)) - 1.0)
            h2_u[off + d] = acc

    logits = np.empty(N_CLS, dtype=np.float32)
    matvec_nt(w_cls, h2_u, logits)
    return logits


def warmup() -> None:
    C.warmup_common()
    rp, ci = build_powerlaw_csr(np.uint64(1))
    x = np.ones((V_NODES, D), dtype=np.float32)
    a = np.ones(D, dtype=np.float32)
    s1, s2 = gat_attn_scores(x, a, a)
    _ = gat_layer_agg_seq(rp, ci, x, s1, s2)
    _ = gat_layer_agg_par(rp, ci, x, s1, s2)
    w = np.ones((D, D), dtype=np.float32)
    w_cls = np.ones((N_CLS, D), dtype=np.float32)
    _ = gat_b1_query(0, rp, ci, x, w, a, a, w, a, a, w_cls)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    row_ptr, col_idx = build_powerlaw_csr(np.uint64(0x1801))
    x = C.init_normal((V_NODES, D), 0.5, 0x1802)
    w1 = C.init_uniform((D, D), 0.125, 0x1810)
    a1_src = C.init_uniform((D,), 0.25, 0x1811)
    a1_dst = C.init_uniform((D,), 0.25, 0x1812)
    w2 = C.init_uniform((D, D), 0.125, 0x1820)
    a2_src = C.init_uniform((D,), 0.25, 0x1821)
    a2_dst = C.init_uniform((D,), 0.25, 0x1822)
    w_cls = C.init_uniform((N_CLS, D), 0.125, 0x1830)

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    b1_norm_sum = 0.0
    for q in range(B1_N):
        u = (q * 31 + 7) % V_NODES
        ts = time.perf_counter_ns()
        log_u = gat_b1_query(u, row_ptr, col_idx, x, w1, a1_src, a1_dst, w2, a2_src, a2_dst, w_cls)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log_u)))
        b1_norm_sum += C.l2_norm_f64(log_u)

    tb = time.perf_counter_ns()
    agg_fn = gat_layer_agg_par if n_threads > 1 else gat_layer_agg_seq
    h1 = np.empty((V_NODES, D), dtype=np.float32)
    logits = np.empty((V_NODES, N_CLS), dtype=np.float32)
    for _ in range(FULL_REPS):
        z1 = x @ w1.T
        s1_s, s1_d = gat_attn_scores(z1, a1_src, a1_dst)
        h1 = agg_fn(row_ptr, col_idx, z1, s1_s, s1_d)
        z2 = h1 @ w2.T
        s2_s, s2_d = gat_attn_scores(z2, a2_src, a2_dst)
        h2 = agg_fn(row_ptr, col_idx, z2, s2_s, s2_d)
        logits = h2 @ w_cls.T
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0

    for u in range(0, V_NODES, 32):
        exact_vals.append(int(np.argmax(logits[u])))

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    v0 = b1_norm_sum / B1_N
    v1 = C.l2_norm_f64(h1) / V_NODES
    v2 = C.l2_norm_f64(logits) / V_NODES
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = (N_EDGES * 2 * FULL_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex18_gat", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=0.0, throughput=throughput, unit="edges/s",
    )


if __name__ == "__main__":
    main()
