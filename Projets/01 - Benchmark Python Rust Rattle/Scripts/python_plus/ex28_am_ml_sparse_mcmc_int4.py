#!/usr/bin/env python3
"""EX28 (Angle mort #8) : Dernieres niches ML - GNN Creux (SpMM CSR) + MCMC Bayesien + GEMV INT4 (Q4_0) - Python+ (Numba @njit)."""

import math
import time

import numba as nb
import numpy as np

TWO_PI = 6.283185307179586

GNN_V = 2_048
GNN_DEG = 12
GNN_F0 = 16
GNN_F1 = 16
GNN_F2 = 8

MCMC_CHAINS = 8
MCMC_STEPS = 6_000
MCMC_BURN = 1_000

Q4_M = 256
Q4_K = 256
Q4_GROUP = 32
Q4_VECS = 32


@nb.njit(cache=True, inline="always")
def splitmix64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state, z ^ (z >> np.uint64(31))


@nb.njit(cache=True, inline="always")
def next_u01(state: np.uint64) -> tuple[np.uint64, float]:
    state, u = splitmix64(state)
    return state, np.float64(u >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@nb.njit(cache=True, inline="always")
def round_i64(x: float) -> np.int64:
    return np.int64(x + 0.5) if x >= 0.0 else np.int64(x - 0.5)


@nb.njit(cache=True, inline="always")
def log_posterior_4d(x0: float, x1: float, x2: float, x3: float) -> float:
    d1 = x1 - 0.5 * x0 * x0
    d2 = x2 - 0.3 * x1
    return -0.5 * (x0 * x0 + 4.0 * d1 * d1 + 2.0 * d2 * d2 + x3 * x3)


@nb.njit(cache=True)
def run_benchmark(gnn_v: int, mcmc_steps: int, mcmc_burn: int, q4_vecs: int) -> tuple[int, int, int, int]:
    state = np.uint64(0x2828282828282828)

    # =========================================================================
    # BLOC 1 : GNN Creux (2 couches GCN : SpMM CSR + projection lineaire + ReLU)
    # =========================================================================
    n_edges = gnn_v * GNN_DEG
    col_idx = np.empty(n_edges, dtype=np.int32)
    edge_w = 1.0 / GNN_DEG
    gnn_v_u = np.uint64(gnn_v)
    for e in range(n_edges):
        state, r = splitmix64(state)
        col_idx[e] = np.int32(r % gnn_v_u)

    h0 = np.empty((gnn_v, GNN_F0), dtype=np.float64)
    for u in range(gnn_v):
        for f in range(GNN_F0):
            state, val = next_u01(state)
            h0[u, f] = val * 2.0 - 1.0

    w1 = np.empty((GNN_F0, GNN_F1), dtype=np.float64)
    for f in range(GNN_F0):
        for o in range(GNN_F1):
            state, val = next_u01(state)
            w1[f, o] = (val * 2.0 - 1.0) * 0.35

    w2 = np.empty((GNN_F1, GNN_F2), dtype=np.float64)
    for f in range(GNN_F1):
        for o in range(GNN_F2):
            state, val = next_u01(state)
            w2[f, o] = (val * 2.0 - 1.0) * 0.35

    # Couche 1 : SpMM CSR -> MatMul -> ReLU
    agg1 = np.zeros((gnn_v, GNN_F0), dtype=np.float64)
    for u in range(gnn_v):
        e0 = u * GNN_DEG
        for e in range(e0, e0 + GNN_DEG):
            v = col_idx[e]
            for f in range(GNN_F0):
                agg1[u, f] += edge_w * h0[v, f]

    h1 = np.dot(agg1, w1)
    for u in range(gnn_v):
        for o in range(GNN_F1):
            if h1[u, o] < 0.0:
                h1[u, o] = 0.0

    # Couche 2 : SpMM CSR -> MatMul -> ReLU
    agg2 = np.zeros((gnn_v, GNN_F1), dtype=np.float64)
    for u in range(gnn_v):
        e0 = u * GNN_DEG
        for e in range(e0, e0 + GNN_DEG):
            v = col_idx[e]
            for f in range(GNN_F1):
                agg2[u, f] += edge_w * h1[v, f]

    out2 = np.dot(agg2, w2)
    gnn_sum = 0.0
    for u in range(gnn_v):
        for o in range(GNN_F2):
            s = out2[u, o]
            if s > 0.0:
                gnn_sum += s
    gnn_q = round_i64(gnn_sum * 100.0)

    # =========================================================================
    # BLOC 2 : Inference Bayesienne MCMC (Metropolis-Hastings 4D)
    # =========================================================================
    mcmc_accept = np.int64(0)
    post_sum = 0.0
    post_n = np.int64(0)

    for c in range(MCMC_CHAINS):
        x0 = -0.8 + c * 0.25
        x1 = 0.2 * c - 0.7
        x2 = 0.1 * c
        x3 = -0.3 + 0.08 * c
        lp = log_posterior_4d(x0, x1, x2, x3)

        for step in range(mcmc_steps):
            state, u1 = next_u01(state)
            state, u2 = next_u01(state)
            state, u3 = next_u01(state)
            state, u4 = next_u01(state)
            state, ua = next_u01(state)

            if u1 < 1.0e-12:
                u1 = 1.0e-12
            if u3 < 1.0e-12:
                u3 = 1.0e-12
            if ua < 1.0e-12:
                ua = 1.0e-12

            r1 = math.sqrt(-2.0 * math.log(u1)) * 0.35
            t1 = TWO_PI * u2
            r2 = math.sqrt(-2.0 * math.log(u3)) * 0.35
            t2 = TWO_PI * u4

            p0 = x0 + r1 * math.cos(t1)
            p1 = x1 + r1 * math.sin(t1)
            p2 = x2 + r2 * math.cos(t2)
            p3 = x3 + r2 * math.sin(t2)

            lp_new = log_posterior_4d(p0, p1, p2, p3)
            if math.log(ua) < lp_new - lp:
                x0 = p0
                x1 = p1
                x2 = p2
                x3 = p3
                lp = lp_new
                mcmc_accept += 1

            if step >= mcmc_burn:
                post_sum += x0 + x1 + x2 + x3
                post_n += 1

    mcmc_q = round_i64((post_sum / post_n) * 1000.0)

    # =========================================================================
    # BLOC 3 : GEMV Quantifie INT4 Bit-Packe (Q4_0 : 2 poids/octet, groupes 32)
    # =========================================================================
    half_k = Q4_K // 2
    packed = np.empty((Q4_M, half_k), dtype=np.uint8)
    mask8 = np.uint64(0xFF)
    for m in range(Q4_M):
        for j in range(half_k):
            state, r = splitmix64(state)
            packed[m, j] = np.uint8(r & mask8)

    n_groups = Q4_K // Q4_GROUP
    scales = np.empty((Q4_M, n_groups), dtype=np.float64)
    for m in range(Q4_M):
        for g in range(n_groups):
            state, u = next_u01(state)
            scales[m, g] = 0.02 + u * 0.08

    acts = np.empty((q4_vecs, Q4_K), dtype=np.float64)
    for b in range(q4_vecs):
        for k in range(Q4_K):
            state, u = next_u01(state)
            acts[b, k] = u * 2.0 - 1.0

    int4_sum = 0.0
    for b in range(q4_vecs):
        for m in range(Q4_M):
            acc = 0.0
            for g in range(n_groups):
                sc = scales[m, g]
                p_off = g * 16
                a_off = g * 32
                g_acc = 0.0
                for j in range(16):
                    byte = int(packed[m, p_off + j])
                    w_lo = float((byte & 0x0F) - 8)
                    w_hi = float(((byte >> 4) & 0x0F) - 8)
                    g_acc += w_lo * acts[b, a_off + 2 * j] + w_hi * acts[b, a_off + 2 * j + 1]
                acc += g_acc * sc
            int4_sum += acc

    int4_q = round_i64(int4_sum * 10.0)
    return int(gnn_q), int(mcmc_accept), int(mcmc_q), int(int4_q)


def main() -> None:
    # Chauffe JIT + BLAS hors chrono
    _ = run_benchmark(32, 20, 5, 2)

    t0 = time.perf_counter_ns()
    gnn_q, mcmc_accept, mcmc_q, int4_q = run_benchmark(GNN_V, MCMC_STEPS, MCMC_BURN, Q4_VECS)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    checksum = f"{gnn_q}:{mcmc_accept}:{mcmc_q}:{int4_q}"
    print(f"RESULT|exercise=ex28_am_ml_sparse_mcmc_int4|lang=python_plus|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
