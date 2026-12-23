#!/usr/bin/env python3
"""EX02 - Multiplication de matrices denses f64 (256 x 256, i-k-j) - Python."""

import time

N = 256


def build_matrices(n: int) -> tuple[list[float], list[float]]:
    a = [0.0] * (n * n)
    b = [0.0] * (n * n)
    for i in range(n):
        row = i * n
        for j in range(n):
            a[row + j] = ((i * 31 + j * 17) % 97) * 0.01
            b[row + j] = ((i * 13 + j * 29) % 89) * 0.01
    return a, b


def matmul_ikj(a: list[float], b: list[float], n: int) -> list[float]:
    c = [0.0] * (n * n)
    for i in range(n):
        row_i = i * n
        for k in range(n):
            aik = a[row_i + k]
            row_k = k * n
            for j in range(n):
                c[row_i + j] += aik * b[row_k + j]
    return c


def main() -> None:
    a, b = build_matrices(N)
    t0 = time.perf_counter_ns()
    c = matmul_ikj(a, b, N)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    weighted = 0.0
    for idx, val in enumerate(c):
        weighted += val * ((idx % 7) + 1)
    checksum = int(weighted * 1000.0 + 0.5)
    print(f"RESULT|exercise=ex02_matmul|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={checksum}")


if __name__ == "__main__":
    main()
