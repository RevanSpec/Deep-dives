"""
EX17 — GNN (GCN + GraphSAGE CSR sur graphe Power-Law + Backprop + AdamW) (Python+).
V=4096 nœuds, E=49 152 arêtes CSR Power-Law, D=64, 3 couches (2× GraphSAGE + 1× GCN -> 16 classes).
Streaming B=1 (64 ego-graphes 2-hop) + Full-graph (4 reps) + Backprop CSR complète + AdamW (8 epochs).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit, prange
import nn_common as C

V_NODES = 4096
DEG = 12
N_EDGES = V_NODES * DEG
D = 64
N_CLS = 16
B1_N = 64
FULL_REPS = 4
TRAIN_NODES = 512
TRAIN_EPOCHS = 8


@njit(cache=True)
def build_powerlaw_csr(seed: np.uint64) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Renvoie row_ptr, col_idx, edge_w, ainsi que le graphe transposé (t_row_ptr, t_col_idx)
    row_ptr = np.empty(V_NODES + 1, dtype=np.int64)
    col_idx = np.empty(N_EDGES, dtype=np.int64)
    state = seed
    for u in range(V_NODES):
        row_ptr[u] = u * DEG
        base = u * DEG
        col_idx[base] = u  # self-loop
        for e in range(1, DEG):
            state, r = C.splitmix64_next(state)
            if e < 4:
                col_idx[base + e] = int(r % np.uint64(64))  # hubs Power-Law
            else:
                col_idx[base + e] = int(r % np.uint64(V_NODES))
    row_ptr[V_NODES] = N_EDGES
    # Construction CSR transposé pour SpMM^T en backprop
    deg_in = np.zeros(V_NODES, dtype=np.int64)
    for e in range(N_EDGES):
        deg_in[col_idx[e]] += 1
    t_row_ptr = np.empty(V_NODES + 1, dtype=np.int64)
    t_row_ptr[0] = 0
    for v in range(V_NODES):
        t_row_ptr[v + 1] = t_row_ptr[v] + deg_in[v]
    t_col_idx = np.empty(N_EDGES, dtype=np.int64)
    cur = t_row_ptr[:-1].copy()
    for u in range(V_NODES):
        for e in range(row_ptr[u], row_ptr[u + 1]):
            v = col_idx[e]
            t_col_idx[cur[v]] = u
            cur[v] += 1
    return row_ptr, col_idx, t_row_ptr, t_col_idx


@njit(cache=True)
def spmm_csr_mean(row_ptr: np.ndarray, col_idx: np.ndarray, h: np.ndarray) -> np.ndarray:
    v, d = h.shape
    out = np.zeros((v, d), dtype=np.float32)
    inv_deg = np.float32(1.0 / DEG)
    for u in range(v):
        s = row_ptr[u]
        e = row_ptr[u + 1]
        for idx in range(s, e):
            nb = col_idx[idx]
            for f in range(d):
                out[u, f] += h[nb, f]
        for f in range(d):
            out[u, f] *= inv_deg
    return out


@njit(cache=True, parallel=True)
def spmm_csr_mean_par(row_ptr: np.ndarray, col_idx: np.ndarray, h: np.ndarray) -> np.ndarray:
    v, d = h.shape
    out = np.zeros((v, d), dtype=np.float32)
    inv_deg = np.float32(1.0 / DEG)
    for u in prange(v):
        s = row_ptr[u]
        e = row_ptr[u + 1]
        for idx in range(s, e):
            nb = col_idx[idx]
            for f in range(d):
                out[u, f] += h[nb, f]
        for f in range(d):
            out[u, f] *= inv_deg
    return out


@njit(cache=True)
def spmm_csr_transpose(t_row_ptr: np.ndarray, t_col_idx: np.ndarray, dh: np.ndarray) -> np.ndarray:
    v, d = dh.shape
    out = np.zeros((v, d), dtype=np.float32)
    inv_deg = np.float32(1.0 / DEG)
    for u in range(v):
        s = t_row_ptr[u]
        e = t_row_ptr[u + 1]
        for idx in range(s, e):
            src = t_col_idx[idx]
            for f in range(d):
                out[u, f] += dh[src, f]
        for f in range(d):
            out[u, f] *= inv_deg
    return out


@njit(cache=True)
def ego_2hop_infer(
    q_node: int,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    h0: np.ndarray,
    w1_s: np.ndarray,
    w1_n: np.ndarray,
    b1: np.ndarray,
    w2_s: np.ndarray,
    w2_n: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
) -> np.ndarray:
    # Inférence locale exacte sur le sous-graphe 2-hop d'un nœud requête q_node
    inv_deg = np.float32(1.0 / DEG)
    # 1. Voisins 1-hop de q_node (taille DEG)
    s0 = row_ptr[q_node]
    nbs1 = col_idx[s0 : s0 + DEG]
    # Calcul h1 pour chaque voisin u1 dans nbs1 + q_node lui-même
    h1_nbs = np.empty((DEG, D), dtype=np.float32)
    agg = np.empty(D, dtype=np.float32)
    for k in range(DEG):
        u1 = nbs1[k]
        for f in range(D):
            agg[f] = np.float32(0.0)
        e0 = row_ptr[u1]
        for j in range(DEG):
            nb2 = col_idx[e0 + j]
            for f in range(D):
                agg[f] += h0[nb2, f]
        for f in range(D):
            agg[f] *= inv_deg
        for o in range(D):
            acc = b1[o]
            for f in range(D):
                acc += h0[u1, f] * w1_s[o, f] + agg[f] * w1_n[o, f]
            h1_nbs[k, o] = acc if acc > np.float32(0.0) else np.float32(0.0)

    # Layer 2 sur q_node (h1[q_node] est h1_nbs[0] car e=0 est self-loop!)
    for f in range(D):
        agg[f] = np.float32(0.0)
    for k in range(DEG):
        for f in range(D):
            agg[f] += h1_nbs[k, f]
    for f in range(D):
        agg[f] *= inv_deg
    h2_q = np.empty(D, dtype=np.float32)
    for o in range(D):
        acc = b2[o]
        for f in range(D):
            acc += h1_nbs[0, f] * w2_s[o, f] + agg[f] * w2_n[o, f]
        h2_q[o] = acc if acc > np.float32(0.0) else np.float32(0.0)

    # Head linéaire sur h2_q
    logits = np.empty(N_CLS, dtype=np.float32)
    for c in range(N_CLS):
        acc = b3[c]
        for f in range(D):
            acc += h2_q[f] * w3[c, f]
        logits[c] = acc
    return logits


@njit(cache=True)
def ce_train_nodes(logits: np.ndarray, targets: np.ndarray, n_train: int) -> tuple[float, np.ndarray]:
    v, c = logits.shape
    dl = np.zeros((v, c), dtype=np.float32)
    loss = 0.0
    inv_n = np.float32(1.0 / n_train)
    for i in range(n_train):
        mx = logits[i, 0]
        for j in range(1, c):
            if logits[i, j] > mx: mx = logits[i, j]
        s = np.float32(0.0)
        for j in range(c):
            e = np.float32(np.exp(logits[i, j] - mx))
            dl[i, j] = e
            s += e
        inv_s = np.float32(1.0 / s)
        t = targets[i]
        for j in range(c):
            p = dl[i, j] * inv_s
            if j == t:
                loss -= float(np.log(max(float(p), 1e-12)))
                dl[i, j] = (p - np.float32(1.0)) * inv_n
            else:
                dl[i, j] = p * inv_n
    return loss / n_train, dl


@njit(cache=True)
def adamw_inplace(w: np.ndarray, g: np.ndarray, m: np.ndarray, v: np.ndarray, lr: np.float32, wd: np.float32, step: int) -> None:
    b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    bc1 = np.float32(1.0 - (0.9 ** step))
    bc2 = np.float32(1.0 - (0.999 ** step))
    step_lr = lr / bc1
    inv_sqrt_bc2 = np.float32(1.0 / np.sqrt(bc2))
    decay = np.float32(1.0) - lr * wd
    wf, gf, mf, vf = w.ravel(), g.ravel(), m.ravel(), v.ravel()
    for i in range(wf.size):
        gi = gf[i]
        mi = b1 * mf[i] + (np.float32(1.0) - b1) * gi
        vi = b2 * vf[i] + (np.float32(1.0) - b2) * gi * gi
        mf[i], vf[i] = mi, vi
        wf[i] = wf[i] * decay - step_lr * mi / (np.float32(np.sqrt(vi)) * inv_sqrt_bc2 + eps)


class GNNModel:
    def __init__(self) -> None:
        self.w1_s = C.init_uniform((D, D), 0.14, 0x2401)
        self.w1_n = C.init_uniform((D, D), 0.14, 0x2402)
        self.b1 = C.init_uniform((D,), 0.02, 0x2403)
        self.w2_s = C.init_uniform((D, D), 0.14, 0x2404)
        self.w2_n = C.init_uniform((D, D), 0.14, 0x2405)
        self.b2 = C.init_uniform((D,), 0.02, 0x2406)
        self.w3 = C.init_uniform((N_CLS, D), 0.16, 0x2407)
        self.b3 = C.init_uniform((N_CLS,), 0.02, 0x2408)

    def params(self) -> list[np.ndarray]:
        return [self.w1_s, self.w1_n, self.b1, self.w2_s, self.w2_n, self.b2, self.w3, self.b3]

    def forward_full(self, row_ptr, col_idx, h0, n_threads: int):
        sp = spmm_csr_mean_par if n_threads > 1 else spmm_csr_mean
        agg1 = sp(row_ptr, col_idx, h0)
        z1 = h0 @ self.w1_s.T + agg1 @ self.w1_n.T + self.b1
        h1 = np.maximum(z1, np.float32(0.0))
        agg2 = sp(row_ptr, col_idx, h1)
        z2 = h1 @ self.w2_s.T + agg2 @ self.w2_n.T + self.b2
        h2 = np.maximum(z2, np.float32(0.0))
        agg3 = sp(row_ptr, col_idx, h2)
        logits = agg3 @ self.w3.T + self.b3
        return logits, (agg1, z1, h1, agg2, z2, h2, agg3)

    def train_epoch(self, row_ptr, col_idx, t_row_ptr, t_col_idx, h0, targets, m_buf, v_buf, step: int, n_threads: int) -> float:
        logits, (agg1, z1, h1, agg2, z2, h2, agg3) = self.forward_full(row_ptr, col_idx, h0, n_threads)
        loss, dlogits = ce_train_nodes(logits, targets, TRAIN_NODES)
        dw3 = dlogits.T @ agg3
        db3 = dlogits.sum(axis=0)
        dagg3 = dlogits @ self.w3
        dh2 = spmm_csr_transpose(t_row_ptr, t_col_idx, dagg3)
        dz2 = dh2 * (z2 > np.float32(0.0)).astype(np.float32)
        dw2_s = dz2.T @ h1
        dw2_n = dz2.T @ agg2
        db2 = dz2.sum(axis=0)
        dh1 = dz2 @ self.w2_s + spmm_csr_transpose(t_row_ptr, t_col_idx, dz2 @ self.w2_n)
        dz1 = dh1 * (z1 > np.float32(0.0)).astype(np.float32)
        dw1_s = dz1.T @ h0
        dw1_n = dz1.T @ agg1
        db1 = dz1.sum(axis=0)

        grads = [dw1_s, dw1_n, db1, dw2_s, dw2_n, db2, dw3, db3]
        lr, wd = np.float32(5e-3), np.float32(1e-3)
        for p, g, mb, vb in zip(self.params(), grads, m_buf, v_buf):
            adamw_inplace(p, g, mb, vb, lr, wd, step)
        return loss


def warmup() -> None:
    C.warmup_common()
    rp, ci, trp, tci = build_powerlaw_csr(np.uint64(1))
    h = np.ones((V_NODES, D), dtype=np.float32)
    _ = spmm_csr_mean(rp, ci, h)
    _ = spmm_csr_mean_par(rp, ci, h)
    _ = spmm_csr_transpose(trp, tci, h)
    w = np.ones((D, D), dtype=np.float32)
    b = np.zeros(D, dtype=np.float32)
    w3 = np.ones((N_CLS, D), dtype=np.float32)
    b3 = np.zeros(N_CLS, dtype=np.float32)
    _ = ego_2hop_infer(0, rp, ci, h, w, w, b, w, w, b, w3, b3)
    _ = ce_train_nodes(np.ones((4, N_CLS), dtype=np.float32), np.array([0, 1, 2, 3], dtype=np.int64), 4)
    adamw_inplace(b, b, np.zeros(D, dtype=np.float32), np.zeros(D, dtype=np.float32), np.float32(1e-3), np.float32(1e-3), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    row_ptr, col_idx, t_row_ptr, t_col_idx = build_powerlaw_csr(np.uint64(0x2501))
    h0 = C.init_uniform((V_NODES, D), 1.0, 0x2502)
    targets = np.array([(i * 11 + 3) % N_CLS for i in range(TRAIN_NODES)], dtype=np.int64)
    model = GNNModel()
    m_buf = [np.zeros_like(p) for p in model.params()]
    v_buf = [np.zeros_like(p) for p in model.params()]

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        qn = (i * 53 + 17) % V_NODES
        ts = time.perf_counter_ns()
        log1 = ego_2hop_infer(qn, row_ptr, col_idx, h0, model.w1_s, model.w1_n, model.b1, model.w2_s, model.w2_n, model.b2, model.w3, model.b3)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log1)))

    tb = time.perf_counter_ns()
    logf = np.empty((V_NODES, N_CLS), dtype=np.float32)
    for _ in range(FULL_REPS):
        logf, _ = model.forward_full(row_ptr, col_idx, h0, n_threads)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(0, V_NODES, 32):
        exact_vals.append(int(np.argmax(logf[i])))
    full_norm = C.l2_norm_f64(logf)

    tt = time.perf_counter_ns()
    loss_init = 0.0
    loss_final = 0.0
    for ep in range(1, TRAIN_EPOCHS + 1):
        loss = model.train_epoch(row_ptr, col_idx, t_row_ptr, t_col_idx, h0, targets, m_buf, v_buf, ep, n_threads)
        if ep == 1: loss_init = loss
        loss_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, full_norm)
    throughput = (V_NODES * FULL_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex17_gnn_gcn_sage", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=train_ms, throughput=throughput, unit="nodes/s",
    )


if __name__ == "__main__":
    main()
