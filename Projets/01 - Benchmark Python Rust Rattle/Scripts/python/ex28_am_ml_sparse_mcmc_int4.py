#!/usr/bin/env python3
"""EX28 (Angle mort #8) : Dernières niches ML — GNN Creux (SpMM CSR) + MCMC Bayésien + GEMV INT4 (Q4_0)."""

import math
import time

MASK64 = (1 << 64) - 1
SCALE = 1.0 / 9007199254740992.0
TWO_PI = 6.283185307179586

# Bloc 1 : GNN Creux (2 couches GCN)
GNN_V = 2_048
GNN_DEG = 12
GNN_F0 = 16
GNN_F1 = 16
GNN_F2 = 8

# Bloc 2 : MCMC Bayésien 4D (Metropolis-Hastings)
MCMC_CHAINS = 8
MCMC_STEPS = 6_000
MCMC_BURN = 1_000

# Bloc 3 : GEMV Quantifié INT4 Bit-Packé (Q4_0)
Q4_M = 256
Q4_K = 256
Q4_GROUP = 32
Q4_VECS = 32


def splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def next_u01(state: int) -> tuple[int, float]:
    state, u = splitmix64(state)
    return state, (u >> 11) * SCALE


def round_i64(x: float) -> int:
    return int(x + 0.5) if x >= 0.0 else int(x - 0.5)


def log_posterior_4d(x0: float, x1: float, x2: float, x3: float) -> float:
    d1 = x1 - 0.5 * x0 * x0
    d2 = x2 - 0.3 * x1
    return -0.5 * (x0 * x0 + 4.0 * d1 * d1 + 2.0 * d2 * d2 + x3 * x3)


def run_benchmark() -> str:
    state = 0x2828282828282828

    # =========================================================================
    # BLOC 1 : GNN Creux (2 couches GCN : SpMM CSR + projection linéaire + ReLU)
    # =========================================================================
    n_edges = GNN_V * GNN_DEG
    row_ptr = [u * GNN_DEG for u in range(GNN_V + 1)]
    col_idx = [0] * n_edges
    edge_val = [1.0 / GNN_DEG] * n_edges
    for e in range(n_edges):
        state, r = splitmix64(state)
        col_idx[e] = r % GNN_V

    h0 = [0.0] * (GNN_V * GNN_F0)
    for i in range(len(h0)):
        state, u = next_u01(state)
        h0[i] = u * 2.0 - 1.0

    w1 = [0.0] * (GNN_F0 * GNN_F1)
    for i in range(len(w1)):
        state, u = next_u01(state)
        w1[i] = (u * 2.0 - 1.0) * 0.35

    w2 = [0.0] * (GNN_F1 * GNN_F2)
    for i in range(len(w2)):
        state, u = next_u01(state)
        w2[i] = (u * 2.0 - 1.0) * 0.35

    # Couche 1 : SpMM CSR -> MatMul -> ReLU
    agg1 = [0.0] * (GNN_V * GNN_F0)
    for u in range(GNN_V):
        base_u = u * GNN_F0
        for e in range(row_ptr[u], row_ptr[u + 1]):
            base_v = col_idx[e] * GNN_F0
            w = edge_val[e]
            for f in range(GNN_F0):
                agg1[base_u + f] += w * h0[base_v + f]

    h1 = [0.0] * (GNN_V * GNN_F1)
    for u in range(GNN_V):
        bu = u * GNN_F0
        bo = u * GNN_F1
        for o in range(GNN_F1):
            s = 0.0
            for f in range(GNN_F0):
                s += agg1[bu + f] * w1[f * GNN_F1 + o]
            h1[bo + o] = s if s > 0.0 else 0.0

    # Couche 2 : SpMM CSR -> MatMul -> ReLU
    agg2 = [0.0] * (GNN_V * GNN_F1)
    for u in range(GNN_V):
        base_u = u * GNN_F1
        for e in range(row_ptr[u], row_ptr[u + 1]):
            base_v = col_idx[e] * GNN_F1
            w = edge_val[e]
            for f in range(GNN_F1):
                agg2[base_u + f] += w * h1[base_v + f]

    gnn_sum = 0.0
    for u in range(GNN_V):
        bu = u * GNN_F1
        for o in range(GNN_F2):
            s = 0.0
            for f in range(GNN_F1):
                s += agg2[bu + f] * w2[f * GNN_F2 + o]
            if s > 0.0:
                gnn_sum += s

    gnn_q = round_i64(gnn_sum * 100.0)

    # =========================================================================
    # BLOC 2 : Inférence Bayésienne MCMC (Metropolis-Hastings 4D)
    # =========================================================================
    log_fn = math.log
    sqrt_fn = math.sqrt
    cos_fn = math.cos
    sin_fn = math.sin

    mcmc_accept = 0
    post_sum = 0.0
    post_n = 0

    for c in range(MCMC_CHAINS):
        x0 = -0.8 + c * 0.25
        x1 = 0.2 * c - 0.7
        x2 = 0.1 * c
        x3 = -0.3 + 0.08 * c
        lp = log_posterior_4d(x0, x1, x2, x3)

        for step in range(MCMC_STEPS):
            state, u1 = next_u01(state)
            state, u2 = next_u01(state)
            state, u3 = next_u01(state)
            state, u4 = next_u01(state)
            state, ua = next_u01(state)

            if u1 < 1e-12:
                u1 = 1e-12
            if u3 < 1e-12:
                u3 = 1e-12
            if ua < 1e-12:
                ua = 1e-12

            r1 = sqrt_fn(-2.0 * log_fn(u1)) * 0.35
            t1 = TWO_PI * u2
            r2 = sqrt_fn(-2.0 * log_fn(u3)) * 0.35
            t2 = TWO_PI * u4

            p0 = x0 + r1 * cos_fn(t1)
            p1 = x1 + r1 * sin_fn(t1)
            p2 = x2 + r2 * cos_fn(t2)
            p3 = x3 + r2 * sin_fn(t2)

            lp_new = log_posterior_4d(p0, p1, p2, p3)
            if log_fn(ua) < lp_new - lp:
                x0, x1, x2, x3 = p0, p1, p2, p3
                lp = lp_new
                mcmc_accept += 1

            if step >= MCMC_BURN:
                post_sum += x0 + x1 + x2 + x3
                post_n += 1

    mcmc_q = round_i64((post_sum / post_n) * 1000.0)

    # =========================================================================
    # BLOC 3 : GEMV Quantifié INT4 Bit-Packé (Q4_0 : 2 poids/octet, groupes 32)
    # =========================================================================
    packed = bytearray(Q4_M * (Q4_K // 2))
    for i in range(len(packed)):
        state, r = splitmix64(state)
        packed[i] = r & 0xFF

    n_groups = Q4_K // Q4_GROUP
    scales = [0.0] * (Q4_M * n_groups)
    for i in range(len(scales)):
        state, u = next_u01(state)
        scales[i] = 0.02 + u * 0.08

    acts = [0.0] * (Q4_VECS * Q4_K)
    for i in range(len(acts)):
        state, u = next_u01(state)
        acts[i] = u * 2.0 - 1.0

    int4_sum = 0.0
    for b in range(Q4_VECS):
        a_base = b * Q4_K
        for m in range(Q4_M):
            w_row = m * (Q4_K // 2)
            s_row = m * n_groups
            acc = 0.0
            for g in range(n_groups):
                sc = scales[s_row + g]
                p_off = w_row + g * 16
                a_off = a_base + g * 32
                g_acc = 0.0
                for j in range(16):
                    byte = packed[p_off + j]
                    w_lo = (byte & 0x0F) - 8
                    w_hi = ((byte >> 4) & 0x0F) - 8
                    g_acc += w_lo * acts[a_off + 2 * j] + w_hi * acts[a_off + 2 * j + 1]
                acc += g_acc * sc
            int4_sum += acc

    int4_q = round_i64(int4_sum * 10.0)
    return f"{gnn_q}:{mcmc_accept}:{mcmc_q}:{int4_q}"


def main() -> None:
    t0 = time.perf_counter_ns()
    checksum = run_benchmark()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex28_am_ml_sparse_mcmc_int4|lang=python|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
