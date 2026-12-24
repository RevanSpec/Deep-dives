#!/usr/bin/env python3
"""EX02 - Multiplication de matrices denses f64 (256 x 256) - Python+ (NumPy / OpenBLAS mono-thread)."""

import time

import numpy as np

N = 256


def build_matrices(n: int) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n, dtype=np.int64)[:, None]
    j = np.arange(n, dtype=np.int64)[None, :]
    a = ((i * 31 + j * 17) % 97).astype(np.float64) * 0.01
    b = ((i * 13 + j * 29) % 89).astype(np.float64) * 0.01
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


def main() -> None:
    a, b = build_matrices(N)
    # Chauffe BLAS hors chrono
    _ = a[:8, :8] @ b[:8, :8]

    t0 = time.perf_counter_ns()
    c = a @ b
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    weights = (np.arange(N * N, dtype=np.int64) % 7 + 1).astype(np.float64)
    weighted = float(np.dot(c.ravel(), weights))
    checksum = int(weighted * 1000.0 + 0.5)
    print(f"RESULT|exercise=ex02_matmul|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={checksum}")


if __name__ == "__main__":
    main()
