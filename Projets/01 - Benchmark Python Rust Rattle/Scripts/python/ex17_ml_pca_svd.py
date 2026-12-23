#!/usr/bin/env python3
"""EX17 - Machine Learning : PCA / SVD Spectrale (Power Iteration + Gram-Schmidt + Deflation) - Python."""

import math
import time

N_SAMPLES = 2400
D_DIM = 40
K_COMP = 8
POWER_ITERS = 60
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def next_u01(state: int) -> tuple[int, float]:
    state ^= state >> 12
    state = (state ^ (state << 25)) & MASK64
    state ^= state >> 27
    r = (state * MULT) & MASK64
    return state, (r >> 11) * SCALE


def generate_low_rank_data(n: int, d: int) -> list[float]:
    state = 0x5043415F53564431
    scales = (12.0, 8.5, 6.0, 4.2, 2.8, 1.9, 1.2, 0.7)
    n_lat = len(scales)

    # Base latente aleatoire fixe [n_lat x d]
    basis = [0.0] * (n_lat * d)
    for k in range(n_lat):
        for j in range(d):
            state, u = next_u01(state)
            basis[k * d + j] = u * 2.0 - 1.0

    x = [0.0] * (n * d)
    for i in range(n):
        row = i * d
        z_lat = [0.0] * n_lat
        for k in range(n_lat):
            state, u = next_u01(state)
            z_lat[k] = (u * 2.0 - 1.0) * scales[k]
        for j in range(d):
            state, un = next_u01(state)
            val = (un * 2.0 - 1.0) * 0.15 + ((j % 5) - 2) * 1.3
            for k in range(n_lat):
                val += z_lat[k] * basis[k * d + j]
            x[row + j] = val
    return x


def run_pca(x_in: list[float], n: int, d: int, k_comp: int) -> tuple[int, float, float]:
    sqrt = math.sqrt
    # 1. Copie + centrage des colonnes
    xc = list(x_in)
    means = [0.0] * d
    for i in range(n):
        row = i * d
        for j in range(d):
            means[j] += xc[row + j]
    inv_n = 1.0 / n
    for j in range(d):
        means[j] *= inv_n
    for i in range(n):
        row = i * d
        for j in range(d):
            xc[row + j] -= means[j]

    # 2. Matrice de covariance empirique Sigma = (1 / (N - 1)) * Xc^T @ Xc [d x d]
    cov = [0.0] * (d * d)
    inv_nm1 = 1.0 / (n - 1)
    for i in range(n):
        row = i * d
        for r in range(d):
            xir = xc[row + r]
            c_off = r * d
            for c in range(r, d):
                cov[c_off + c] += xir * xc[row + c]
    total_var = 0.0
    for r in range(d):
        for c in range(r, d):
            val = cov[r * d + c] * inv_nm1
            cov[r * d + c] = val
            cov[c * d + r] = val
        total_var += cov[r * d + r]

    # 3. Extraction des K vecteurs propres dominants (Power Iteration + Gram-Schmidt + Deflation)
    cov_work = list(cov)
    comps = [0.0] * (k_comp * d)
    eigvals = [0.0] * k_comp

    for comp in range(k_comp):
        v = [1.0 / sqrt(d) + 0.01 * ((j * (comp + 3)) % 7) for j in range(d)]
        for _ in range(POWER_ITERS):
            # Multiplication matrice-vecteur w = cov_work @ v
            w = [0.0] * d
            for r in range(d):
                r_off = r * d
                s = 0.0
                for c in range(d):
                    s += cov_work[r_off + c] * v[c]
                w[r] = s

            # Re-orthogonalisation de Gram-Schmidt contre les composantes precedentes
            for prev in range(comp):
                p_off = prev * d
                dot = 0.0
                for j in range(d):
                    dot += w[j] * comps[p_off + j]
                for j in range(d):
                    w[j] -= dot * comps[p_off + j]

            norm2 = 0.0
            for j in range(d):
                norm2 += w[j] * w[j]
            inv_norm = 1.0 / sqrt(norm2)
            for j in range(d):
                v[j] = w[j] * inv_norm

        # Orientation canonique du signe : composante de plus grande amplitude > 0
        max_idx = 0
        max_abs = abs(v[0])
        for j in range(1, d):
            if abs(v[j]) > max_abs:
                max_abs = abs(v[j])
                max_idx = j
        if v[max_idx] < 0.0:
            for j in range(d):
                v[j] = -v[j]

        # Quotient de Rayleigh lambda = v^T @ cov_work @ v & Deflation de Hotelling
        lam = 0.0
        for r in range(d):
            r_off = r * d
            s = 0.0
            for c in range(d):
                s += cov_work[r_off + c] * v[c]
            lam += v[r] * s
        eigvals[comp] = lam

        dst_off = comp * d
        for j in range(d):
            comps[dst_off + j] = v[j]
        for r in range(d):
            vr = lam * v[r]
            r_off = r * d
            for c in range(d):
                cov_work[r_off + c] -= vr * v[c]

    # Verification d'orthonormalite V_K @ V_K^T == I_K
    ortho_ok = 1
    for a in range(k_comp):
        for b in range(k_comp):
            dot = 0.0
            for j in range(d):
                dot += comps[a * d + j] * comps[b * d + j]
            target = 1.0 if a == b else 0.0
            if abs(dot - target) > 1.0e-7:
                ortho_ok = 0

    # 4. Projection Z = Xc @ V_K^T et erreur MSE de reconstruction
    recon_err = 0.0
    for i in range(n):
        row = i * d
        scores = [0.0] * k_comp
        for comp in range(k_comp):
            c_off = comp * d
            s = 0.0
            for j in range(d):
                s += xc[row + j] * comps[c_off + j]
            scores[comp] = s
        for j in range(d):
            rec = 0.0
            for comp in range(k_comp):
                rec += scores[comp] * comps[comp * d + j]
            diff = xc[row + j] - rec
            recon_err += diff * diff

    explained_ratio = sum(eigvals) / total_var
    recon_mse = recon_err / (n * d)
    return ortho_ok, explained_ratio, recon_mse


def main() -> None:
    x = generate_low_rank_data(N_SAMPLES, D_DIM)
    t0 = time.perf_counter_ns()
    ortho_ok, explained, recon_mse = run_pca(x, N_SAMPLES, D_DIM, K_COMP)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    exp_q = int(explained * 10_000.0 + 0.5)
    mse_q = int(recon_mse * 100_000.0 + 0.5)
    print(f"RESULT|exercise=ex17_ml_pca_svd|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={ortho_ok}:{exp_q}:{mse_q}")


if __name__ == "__main__":
    main()
