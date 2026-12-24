#!/usr/bin/env python3
"""EX17 - Machine Learning : PCA / SVD Spectrale (Power Iteration + Gram-Schmidt + Deflation) - Python+ (Numba + BLAS)."""

import math
import time

import numba as nb
import numpy as np

N_SAMPLES = 2400
D_DIM = 40
K_COMP = 8
POWER_ITERS = 60


@nb.njit(cache=True)
def generate_low_rank_data(n: int, d: int) -> np.ndarray:
    state = np.uint64(0x5043415F53564431)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    scales = np.array([12.0, 8.5, 6.0, 4.2, 2.8, 1.9, 1.2, 0.7], dtype=np.float64)
    n_lat = scales.shape[0]

    basis = np.empty((n_lat, d), dtype=np.float64)
    for k in range(n_lat):
        for j in range(d):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            basis[k, j] = u * 2.0 - 1.0

    x = np.empty((n, d), dtype=np.float64)
    z_lat = np.empty(n_lat, dtype=np.float64)
    for i in range(n):
        for k in range(n_lat):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            z_lat[k] = (u * 2.0 - 1.0) * scales[k]
        for j in range(d):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            un = np.float64((state * mult) >> s11) * scale
            val = (un * 2.0 - 1.0) * 0.15 + ((j % 5) - 2) * 1.3
            for k in range(n_lat):
                val += z_lat[k] * basis[k, j]
            x[i, j] = val
    return x


@nb.njit(cache=True)
def run_pca(x_in: np.ndarray, k_comp: int, power_iters: int) -> tuple[int, float, float]:
    n = x_in.shape[0]
    d = x_in.shape[1]

    # 1. Centrage des colonnes
    means = np.zeros(d, dtype=np.float64)
    for i in range(n):
        for j in range(d):
            means[j] += x_in[i, j]
    inv_n = 1.0 / n
    for j in range(d):
        means[j] *= inv_n

    xc = np.empty((n, d), dtype=np.float64)
    for i in range(n):
        for j in range(d):
            xc[i, j] = x_in[i, j] - means[j]

    # 2. Matrice de covariance empirique Sigma = (1 / (N - 1)) * Xc^T @ Xc (DGEMM BLAS)
    inv_nm1 = 1.0 / (n - 1)
    cov = np.dot(np.ascontiguousarray(xc.T), xc) * inv_nm1
    total_var = 0.0
    for r in range(d):
        total_var += cov[r, r]

    # 3. Extraction des K vecteurs propres dominants (Power Iteration + Gram-Schmidt + Deflation)
    cov_work = cov.copy()
    comps = np.empty((k_comp, d), dtype=np.float64)
    eigvals = np.empty(k_comp, dtype=np.float64)
    v = np.empty(d, dtype=np.float64)
    w = np.empty(d, dtype=np.float64)
    inv_sqrt_d = 1.0 / math.sqrt(float(d))

    for comp in range(k_comp):
        for j in range(d):
            v[j] = inv_sqrt_d + 0.01 * ((j * (comp + 3)) % 7)

        for _ in range(power_iters):
            for r in range(d):
                s = 0.0
                for c in range(d):
                    s += cov_work[r, c] * v[c]
                w[r] = s

            for prev in range(comp):
                dot = 0.0
                for j in range(d):
                    dot += w[j] * comps[prev, j]
                for j in range(d):
                    w[j] -= dot * comps[prev, j]

            norm2 = 0.0
            for j in range(d):
                norm2 += w[j] * w[j]
            inv_norm = 1.0 / math.sqrt(norm2)
            for j in range(d):
                v[j] = w[j] * inv_norm

        max_idx = 0
        max_abs = abs(v[0])
        for j in range(1, d):
            av = abs(v[j])
            if av > max_abs:
                max_abs = av
                max_idx = j
        if v[max_idx] < 0.0:
            for j in range(d):
                v[j] = -v[j]

        lam = 0.0
        for r in range(d):
            s = 0.0
            for c in range(d):
                s += cov_work[r, c] * v[c]
            lam += v[r] * s
        eigvals[comp] = lam

        for j in range(d):
            comps[comp, j] = v[j]
        for r in range(d):
            vr = lam * v[r]
            for c in range(d):
                cov_work[r, c] -= vr * v[c]

    # Verification orthonormalite
    ortho_ok = 1
    for a in range(k_comp):
        for b in range(k_comp):
            dot = 0.0
            for j in range(d):
                dot += comps[a, j] * comps[b, j]
            target = 1.0 if a == b else 0.0
            if abs(dot - target) > 1.0e-7:
                ortho_ok = 0

    # 4. Projection Z = Xc @ V_K^T et erreur MSE de reconstruction (DGEMM BLAS)
    scores = np.dot(xc, np.ascontiguousarray(comps.T))
    rec = np.dot(scores, comps)
    recon_err = 0.0
    for i in range(n):
        for j in range(d):
            diff = xc[i, j] - rec[i, j]
            recon_err += diff * diff

    eig_sum = 0.0
    for comp in range(k_comp):
        eig_sum += eigvals[comp]
    explained_ratio = eig_sum / total_var
    recon_mse = recon_err / (n * d)
    return ortho_ok, explained_ratio, recon_mse


def main() -> None:
    x = generate_low_rank_data(N_SAMPLES, D_DIM)
    # Chauffe JIT + BLAS hors chrono
    _ = run_pca(x[:64], 2, 2)

    t0 = time.perf_counter_ns()
    ortho_ok, explained, recon_mse = run_pca(x, K_COMP, POWER_ITERS)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    exp_q = int(explained * 10_000.0 + 0.5)
    mse_q = int(recon_mse * 100_000.0 + 0.5)
    print(f"RESULT|exercise=ex17_ml_pca_svd|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={ortho_ok}:{exp_q}:{mse_q}")


if __name__ == "__main__":
    main()
