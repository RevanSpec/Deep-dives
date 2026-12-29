"""
EX04 — Modern Continuous Hopfield Network & RBF Memory (Python+ : NumPy / Numba).
M=512 motifs normalisés (d=128), 4 itérations β-softmax Hopfield + couche RBF K=128 + tête 16 classes.
Inférence streaming B=1 (64 requêtes) + Batch (16×B64).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import nn_common as C

M_PAT = 512
D = 128
K_RBF = 128
N_CLS = 16
N_ITERS = 4
BETA = np.float32(4.0)
GAMMA = np.float32(0.5)
B1_N = 64
BATCH_B = 64
BATCH_REPS = 16


@njit(cache=True)
def softmax_rows_beta(scores: np.ndarray, beta: np.float32) -> np.ndarray:
    b, m = scores.shape
    out = np.empty_like(scores)
    for i in range(b):
        mx = scores[i, 0] * beta
        for j in range(1, m):
            v = scores[i, j] * beta
            if v > mx:
                mx = v
        s = np.float32(0.0)
        for j in range(m):
            e = np.float32(np.exp(scores[i, j] * beta - mx))
            out[i, j] = e
            s += e
        inv_s = np.float32(1.0 / s)
        for j in range(m):
            out[i, j] *= inv_s
    return out


@njit(cache=True)
def rbf_kernel_batch(q: np.ndarray, centers: np.ndarray, gamma: np.float32) -> np.ndarray:
    b, d = q.shape
    k = centers.shape[0]
    phi = np.empty((b, k), dtype=np.float32)
    neg_g = -gamma
    for i in range(b):
        for c in range(k):
            dist2 = np.float32(0.0)
            for j in range(d):
                df = q[i, j] - centers[c, j]
                dist2 += df * df
            phi[i, c] = np.float32(np.exp(neg_g * dist2))
    return phi


def normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.sqrt(np.sum(mat * mat, axis=1, keepdims=True) + np.float32(1e-8))
    return (mat / norms).astype(np.float32)


def forward_hopfield_rbf(
    q_in: np.ndarray, xi: np.ndarray, centers: np.ndarray, w_rbf: np.ndarray, b_rbf: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = q_in
    attn = np.empty((q.shape[0], M_PAT), dtype=np.float32)
    for _ in range(N_ITERS):
        scores = q @ xi.T
        attn = softmax_rows_beta(scores, BETA)
        q = attn @ xi
    phi = rbf_kernel_batch(q, centers, GAMMA)
    logits = phi @ w_rbf.T + b_rbf
    return q, attn, logits


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 4), dtype=np.float32)
    _ = softmax_rows_beta(x, BETA)
    _ = rbf_kernel_batch(x, x, GAMMA)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    xi = normalize_rows(C.init_uniform((M_PAT, D), 1.0, 0x601))
    centers = normalize_rows(C.init_uniform((K_RBF, D), 1.0, 0x602))
    w_rbf = C.init_uniform((N_CLS, K_RBF), 0.25, 0x603)
    b_rbf = C.init_uniform((N_CLS,), 0.05, 0x604)

    # Requêtes = motifs perturbés (conditions réelles de récupération associative)
    q_b1_noise = C.init_uniform((B1_N, D), 0.35, 0x610)
    q_b1 = np.empty((B1_N, D), dtype=np.float32)
    for i in range(B1_N):
        q_b1[i] = xi[(i * 13 + 7) % M_PAT] + q_b1_noise[i]
    q_b1 = normalize_rows(q_b1)

    q_b_noise = C.init_uniform((BATCH_B, D), 0.35, 0x611)
    q_batch = np.empty((BATCH_B, D), dtype=np.float32)
    for i in range(BATCH_B):
        q_batch[i] = xi[(i * 19 + 5) % M_PAT] + q_b_noise[i]
    q_batch = normalize_rows(q_batch)

    t0 = time.perf_counter_ns()

    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        _, attn1, log1 = forward_hopfield_rbf(q_b1[i : i + 1], xi, centers, w_rbf, b_rbf)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(attn1[0])))
        exact_vals.append(int(np.argmax(log1[0])))

    tb = time.perf_counter_ns()
    qb_out = np.empty_like(q_batch)
    attnb = np.empty((BATCH_B, M_PAT), dtype=np.float32)
    logb = np.empty((BATCH_B, N_CLS), dtype=np.float32)
    for _ in range(BATCH_REPS):
        qb_out, attnb, logb = forward_hopfield_rbf(q_batch, xi, centers, w_rbf, b_rbf)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(attnb[i])))
        exact_vals.append(int(np.argmax(logb[i])))

    v0 = C.l2_norm_f64(qb_out)
    v1 = float(np.mean(np.max(attnb, axis=1).astype(np.float64)))
    v2 = C.l2_norm_f64(logb)

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = (BATCH_B * BATCH_REPS) / (batch_ms / 1000.0)

    C.print_result(
        "ex04_hopfield_rbf",
        n_threads,
        elapsed_ms,
        chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms,
        train_ms=0.0,
        throughput=throughput,
        unit="queries/s",
    )


if __name__ == "__main__":
    main()
