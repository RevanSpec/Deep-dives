#!/usr/bin/env python3
"""EX16 - Machine Learning : SVM a Noyau RBF (Algorithme SMO de Platt, N=320, D=8) - Python+ (Numba @njit)."""

import math
import time

import numba as nb
import numpy as np

N_TRAIN = 320
N_TEST = 400
D_DIM = 8
C_BOX = 2.0
GAMMA = 0.35
MAX_PASSES = 20
TOL = 1.0e-4


@nb.njit(cache=True)
def make_dataset(n: int, d: int, seed: np.uint64) -> tuple[np.ndarray, np.ndarray]:
    state = seed
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    x = np.empty((n, d), dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    for i in range(n):
        r2 = 0.0
        parity = 0.0
        for j in range(d):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            v = u * 4.0 - 2.0
            x[i, j] = v
            if j < 4:
                r2 += v * v
            else:
                parity += v * (1.0 if (j % 2 == 0) else -1.0)
        score = (r2 - 5.2) * (0.8 + 0.25 * parity * parity) - (1.2 if (x[i, 0] * x[i, 1] < 0.0) else -1.2)
        y[i] = 1.0 if score >= 0.0 else -1.0
    return x, y


@nb.njit(cache=True)
def train_and_eval_svm(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    max_passes: int,
) -> tuple[int, int, float]:
    n = x_tr.shape[0]
    d = x_tr.shape[1]
    n_te = x_te.shape[0]

    # 1. Matrice de Gram RBF K(x_i, x_j) = exp(-gamma * ||x_i - x_j||^2)
    kmat = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        kmat[i, i] = 1.0
        for j in range(i + 1, n):
            dist2 = 0.0
            for col in range(d):
                diff = x_tr[i, col] - x_tr[j, col]
                dist2 += diff * diff
            kval = math.exp(-GAMMA * dist2)
            kmat[i, j] = kval
            kmat[j, i] = kval

    alpha = np.zeros(n, dtype=np.float64)
    b = 0.0
    err = -y_tr.copy()

    for p in range(max_passes):
        num_changed = 0
        for i in range(n):
            yi = y_tr[i]
            ai = alpha[i]
            ei = err[i]
            ri = yi * ei

            if (ri < -TOL and ai < C_BOX) or (ri > TOL and ai > 0.0):
                best_j = -1
                max_step = -1.0
                for j in range(n):
                    if j == i:
                        continue
                    aj_tmp = alpha[j]
                    if aj_tmp > 0.0 and aj_tmp < C_BOX:
                        step = abs(ei - err[j])
                        if step > max_step + 1.0e-12:
                            max_step = step
                            best_j = j
                if best_j < 0:
                    best_j = (i * 73 + p * 19 + 1) % n
                    if best_j == i:
                        best_j = (i + 1) % n

                j = best_j
                yj = y_tr[j]
                aj = alpha[j]
                ej = err[j]

                if yi != yj:
                    low = aj - ai if (aj - ai > 0.0) else 0.0
                    high = C_BOX + aj - ai if (C_BOX + aj - ai < C_BOX) else C_BOX
                else:
                    low = ai + aj - C_BOX if (ai + aj - C_BOX > 0.0) else 0.0
                    high = ai + aj if (ai + aj < C_BOX) else C_BOX

                if high - low < 1.0e-10:
                    continue

                kii = kmat[i, i]
                kjj = kmat[j, j]
                kij = kmat[i, j]
                eta = 2.0 * kij - kii - kjj
                if eta >= -1.0e-12:
                    continue

                aj_new = aj - yj * (ei - ej) / eta
                if aj_new > high:
                    aj_new = high
                elif aj_new < low:
                    aj_new = low

                if abs(aj_new - aj) < 1.0e-7:
                    continue

                ai_new = ai + yi * yj * (aj - aj_new)

                b1 = b - ei - yi * (ai_new - ai) * kii - yj * (aj_new - aj) * kij
                b2 = b - ej - yi * (ai_new - ai) * kij - yj * (aj_new - aj) * kjj
                if 0.0 < ai_new < C_BOX:
                    b_new = b1
                elif 0.0 < aj_new < C_BOX:
                    b_new = b2
                else:
                    b_new = 0.5 * (b1 + b2)

                dai = (ai_new - ai) * yi
                daj = (aj_new - aj) * yj
                db = b_new - b
                for k in range(n):
                    err[k] += dai * kmat[i, k] + daj * kmat[j, k] + db

                alpha[i] = ai_new
                alpha[j] = aj_new
                b = b_new
                num_changed += 1

        if num_changed == 0 and p >= 3:
            break

    # Evaluation sur les vecteurs de support
    sv_idx = np.empty(n, dtype=np.int32)
    n_sv = 0
    alpha_sum = 0.0
    for i in range(n):
        ai = alpha[i]
        alpha_sum += ai
        if ai > 1.0e-5:
            sv_idx[n_sv] = i
            n_sv += 1

    sv_w = np.empty(n_sv, dtype=np.float64)
    for k in range(n_sv):
        idx = sv_idx[k]
        sv_w[k] = alpha[idx] * y_tr[idx]

    correct = 0
    for q in range(n_te):
        s = b
        for k in range(n_sv):
            idx = sv_idx[k]
            dist2 = 0.0
            for col in range(d):
                diff = x_te[q, col] - x_tr[idx, col]
                dist2 += diff * diff
            s += sv_w[k] * math.exp(-GAMMA * dist2)
        pred = 1.0 if s >= 0.0 else -1.0
        if pred == y_te[q]:
            correct += 1

    return n_sv, correct, alpha_sum


def main() -> None:
    x_tr, y_tr = make_dataset(N_TRAIN, D_DIM, np.uint64(0x53564D5F52424631))
    x_te, y_te = make_dataset(N_TEST, D_DIM, np.uint64(0x53564D5F54455354))

    # Chauffe JIT hors chrono
    _ = train_and_eval_svm(x_tr[:16], y_tr[:16], x_te[:16], y_te[:16], 2)

    t0 = time.perf_counter_ns()
    n_sv, correct, alpha_sum = train_and_eval_svm(x_tr, y_tr, x_te, y_te, MAX_PASSES)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    asum_q = int(alpha_sum * 100.0 + 0.5)
    print(f"RESULT|exercise=ex16_ml_svm_rbf|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={n_sv}:{correct}:{asum_q}")


if __name__ == "__main__":
    main()
