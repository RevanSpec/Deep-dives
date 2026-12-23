#!/usr/bin/env python3
"""EX01 - Crible d'Eratosthene (N = 5_000_000) - Python+ (NumPy).

Même crible que la version Python pur : on barre les multiples de p à partir de p*p,
mais chaque passe est une écriture vectorisée NumPy (slice à pas p) au lieu d'une boucle Python.
"""

import time

import numpy as np

N = 5_000_000


def run_sieve(n: int) -> tuple[int, int]:
    is_prime = np.ones(n + 1, dtype=np.uint8)
    is_prime[0] = 0
    is_prime[1] = 0
    p = 2
    while p * p <= n:
        if is_prime[p]:
            is_prime[p * p :: p] = 0
        p += 1
    primes = np.flatnonzero(is_prime)
    return int(primes.size), int(primes.sum(dtype=np.uint64))


def main() -> None:
    run_sieve(1_000)  # chauffe (allocations NumPy), hors chrono
    t0 = time.perf_counter_ns()
    count, total = run_sieve(N)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex01_sieve|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={count}:{total}")


if __name__ == "__main__":
    main()
