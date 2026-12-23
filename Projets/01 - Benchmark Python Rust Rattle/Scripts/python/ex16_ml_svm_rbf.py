#!/usr/bin/env python3
"""EX16 - Machine Learning : SVM a Noyau RBF (Algorithme SMO de Platt, N=320, D=8) - Python."""

import math
import time

N_TRAIN = 320
N_TEST = 400
D_DIM = 8
C_BOX = 2.0
GAMMA = 0.35
MAX_PASSES = 20
TOL = 1.0e-4
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def next_u01(state: int) -> tuple[int, float]:
    state ^= state >> 12
    state = (state ^ (state << 25)) & MASK64
    state ^= state >> 27
    r = (state * MULT) & MASK64
    return state, (r >> 11) * SCALE


def make_dataset(n: int, d: int, seed: int) -> tuple[list[float], list[float]]:
    state = seed
    x = [0.0] * (n * d)
    y = [0.0] * n
    for i in range(n):
        row = i * d
        r2 = 0.0
        parity = 0.0
        for j in range(d):
            state, u = next_u01(state)
            v = u * 4.0 - 2.0
            x[row + j] = v
            if j < 4:
                r2 += v * v
            else:
                parity += v * (1.0 if (j % 2 == 0) else -1.0)
        # Frontiere radiale + interaction non-lineaire (impossible pour un SVM lineaire)
        score = (r2 - 5.2) * (0.8 + 0.25 * parity * parity) - (1.2 if (x[row] * x[row + 1] < 0.0) else -1.2)
        y[i] = 1.0 if score >= 0.0 else -1.0
    return x, y


def train_svm_smo(x: list[float], y: list[float], n: int, d: int) -> tuple[list[float], float]:
    exp = math.exp
    # 1. Matrice de Gram du noyau Gaussien RBF K(x_i, x_j) = exp(-gamma * ||x_i - x_j||^2)
    kmat = [0.0] * (n * n)
    for i in range(n):
        kmat[i * n + i] = 1.0
        ri = i * d
        for j in range(i + 1, n):
            rj = j * d
            dist2 = 0.0
            for col in range(d):
                diff = x[ri + col] - x[rj + col]
                dist2 += diff * diff
            kval = exp(-GAMMA * dist2)
            kmat[i * n + j] = kval
            kmat[j * n + i] = kval

    alpha = [0.0] * n
    b = 0.0
    # Cache des erreurs E_i = f(x_i) - y_i (initialement f(x_i) = 0 => E_i = -y_i)
    err = [-yi for yi in y]

    for p in range(MAX_PASSES):
        num_changed = 0
        for i in range(n):
            yi = y[i]
            ai = alpha[i]
            ei = err[i]
            ri = yi * ei

            if (ri < -TOL and ai < C_BOX) or (ri > TOL and ai > 0.0):
                # Selection deterministe du second multiplicateur j maximisant |E_i - E_j|
                best_j = -1
                max_step = -1.0
                for j in range(n):
                    if j == i:
                        continue
                    if alpha[j] > 0.0 and alpha[j] < C_BOX:
                        step = abs(ei - err[j])
                        if step > max_step + 1.0e-12:
                            max_step = step
                            best_j = j
                if best_j < 0:
                    best_j = (i * 73 + p * 19 + 1) % n
                    if best_j == i:
                        best_j = (i + 1) % n

                j = best_j
                yj = y[j]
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

                kii = kmat[i * n + i]
                kjj = kmat[j * n + j]
                kij = kmat[i * n + j]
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
                row_i = i * n
                row_j = j * n
                for k in range(n):
                    err[k] += dai * kmat[row_i + k] + daj * kmat[row_j + k] + db

                alpha[i] = ai_new
                alpha[j] = aj_new
                b = b_new
                num_changed += 1

        if num_changed == 0 and p >= 3:
            break

    return alpha, b


def evaluate_svm(
    x_tr: list[float], y_tr: list[float], alpha: list[float], b: float, x_te: list[float], y_te: list[float]
) -> tuple[int, int, float]:
    exp = math.exp
    sv_indices = [i for i in range(N_TRAIN) if alpha[i] > 1.0e-5]
    correct = 0
    for q in range(N_TEST):
        rq = q * D_DIM
        s = b
        for i in sv_indices:
            ri = i * D_DIM
            dist2 = 0.0
            for col in range(D_DIM):
                diff = x_te[rq + col] - x_tr[ri + col]
                dist2 += diff * diff
            s += alpha[i] * y_tr[i] * exp(-GAMMA * dist2)
        pred = 1.0 if s >= 0.0 else -1.0
        if pred == y_te[q]:
            correct += 1

    alpha_sum = sum(alpha)
    return len(sv_indices), correct, alpha_sum


def main() -> None:
    x_tr, y_tr = make_dataset(N_TRAIN, D_DIM, 0x53564D5F52424631)
    x_te, y_te = make_dataset(N_TEST, D_DIM, 0x53564D5F54455354)

    t0 = time.perf_counter_ns()
    alpha, b = train_svm_smo(x_tr, y_tr, N_TRAIN, D_DIM)
    n_sv, correct, alpha_sum = evaluate_svm(x_tr, y_tr, alpha, b, x_te, y_te)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    asum_q = int(alpha_sum * 100.0 + 0.5)
    print(f"RESULT|exercise=ex16_ml_svm_rbf|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={n_sv}:{correct}:{asum_q}")


if __name__ == "__main__":
    main()
