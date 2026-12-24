#!/usr/bin/env python3
"""EX23 (Angle mort #3) : Contrats formels & SIMD explicite (RBF K-Means D=32) - Python+ (Numba + BLAS DGEMM + NumPy SIMD exp)."""

import time

import numba as nb
import numpy as np

N = 2_048
D = 32
K = 16
ITERS = 15


@nb.njit(cache=True)
def generate_data(n: int) -> tuple[np.ndarray, np.ndarray]:
    state = np.uint64(0x2323232323232323)
    c_add = np.uint64(0x9E3779B97F4A7C15)
    c_m1 = np.uint64(0xBF58476D1CE4E5B9)
    c_m2 = np.uint64(0x94D049BB133111EB)
    s30 = np.uint64(30)
    s27 = np.uint64(27)
    s31 = np.uint64(31)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    x_data = np.empty((n, D), dtype=np.float64)
    for i in range(n):
        for j in range(D):
            state = state + c_add
            z = state
            z = (z ^ (z >> s30)) * c_m1
            z = (z ^ (z >> s27)) * c_m2
            u = z ^ (z >> s31)
            x_data[i, j] = (np.float64(u >> s11) * scale) * 3.0 - 1.5

    c_data = np.empty((K, D), dtype=np.float64)
    for k in range(K):
        for j in range(D):
            state = state + c_add
            z = state
            z = (z ^ (z >> s30)) * c_m1
            z = (z ^ (z >> s27)) * c_m2
            u = z ^ (z >> s31)
            c_data[k, j] = (np.float64(u >> s11) * scale) * 3.0 - 1.5

    return x_data, c_data


def run_benchmark(n: int, iters: int) -> tuple[int, int]:
    x_data, c_data = generate_data(n)
    c_t = np.ascontiguousarray(c_data.T)
    argmin_sum = 0
    total_score = 0.0

    # Recalcul complet des distances et exponentielles a chaque iteration (identique a Rust & Rattle)
    for it in range(iters):
        gamma = 0.08 + it * 0.0003
        x2 = np.einsum("ij,ij->i", x_data, x_data)
        c2 = np.einsum("ij,ij->i", c_data, c_data)
        d2 = x2[:, None] + c2[None, :] - 2.0 * (x_data @ c_t)
        argmin_sum += int(np.argmin(d2, axis=1).sum())
        total_score += float(np.exp(-gamma * d2).sum())

    quant = int(total_score * 100.0 + 0.5)
    return argmin_sum, quant


def main() -> None:
    # Chauffe JIT + BLAS + NumPy ufunc SIMD hors chrono
    _ = run_benchmark(16, 1)

    t0 = time.perf_counter_ns()
    argmin_sum, quant = run_benchmark(N, ITERS)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex23_am_simd_contracts|lang=python_plus|elapsed_ms={elapsed_ms:.3f}|checksum={argmin_sum}:{quant}")


if __name__ == "__main__":
    main()
