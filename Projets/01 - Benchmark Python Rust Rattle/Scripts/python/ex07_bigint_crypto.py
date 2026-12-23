#!/usr/bin/env python3
"""EX07 - Arithmetique 128 bits, Bornes u64::MAX, Carmichael & Pollard-Rho - Python."""

import time

MASK64 = 0xFFFFFFFFFFFFFFFF
WITNESSES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)

EDGE_CASES = (
    0,
    1,
    2,
    3,
    4,
    561,                  # Carmichael (3 * 11 * 17)
    1729,                 # Hardy-Ramanujan Carmichael (7 * 13 * 19)
    2047,                 # Pseudo-premier fort base 2 (23 * 89)
    41041,                # Carmichael (7 * 11 * 13 * 41)
    825265,               # Carmichael
    321197185,            # Carmichael
    341550071728321,      # Pseudo-premier fort bases 2..17 (10670053 * 32010157)
    (1 << 61) - 1,        # Premier de Mersenne M61
    1 << 63,              # Puissance de 2 (2^63)
    4294967291 * 4294967291,  # Carre du plus grand premier < 2^32 (~2^64)
    18446744073709551533, # Grand premier (u64::MAX - 82)
    18446744073709551557, # Plus grand premier < 2^64 (u64::MAX - 58)
    18446744073709551615, # u64::MAX lui-meme
)


def gcd_u64(a: int, b: int) -> int:
    while b != 0:
        a, b = b, a % b
    return a


def mod_mul(a: int, b: int, m: int) -> int:
    return (a * b) % m


def mod_pow(base: int, exp: int, m: int) -> int:
    if m <= 1:
        return 0
    res = 1
    b = base % m
    e = exp
    while e > 0:
        if (e & 1) == 1:
            res = (res * b) % m
        e >>= 1
        if e > 0:
            b = (b * b) % m
    return res


def is_prime_u64(n: int) -> bool:
    if n < 2:
        return False
    for p in SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False

    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1

    for a in WITNESSES:
        a_mod = a % n
        if a_mod == 0:
            continue
        x = mod_pow(a_mod, d, n)
        if x == 1 or x == n - 1:
            continue
        composite = True
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                composite = False
                break
        if composite:
            return False
    return True


def brent_rho(n: int) -> int:
    if (n & 1) == 0:
        return 2
    for p in SMALL_PRIMES:
        if n % p == 0:
            return p

    c = 1
    while True:
        y = 2
        m = 128
        g = 1
        r = 1
        q = 1
        x = 2
        ys = 2
        while g == 1:
            x = y
            for _ in range(r):
                y = ((y * y) + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = m if m < (r - k) else (r - k)
                for _ in range(lim):
                    y = ((y * y) + c) % n
                    diff = x - y if x >= y else y - x
                    q = (q * diff) % n
                g = gcd_u64(q, n)
                k += m
            r <<= 1
        if g == n:
            while True:
                ys = ((ys * ys) + c) % n
                diff = x - ys if x >= ys else ys - x
                g = gcd_u64(diff, n)
                if g > 1:
                    break
        if g != n:
            return g
        c += 1


def factorize(n: int, out: list[int]) -> None:
    if n <= 1:
        return
    if is_prime_u64(n):
        out.append(n)
        return
    d = brent_rho(n)
    factorize(d, out)
    factorize(n // d, out)


def run_suite() -> tuple[int, int, int]:
    edge_primes = 0
    h = 0xCBF29CE484222325

    # 1. Verification des cas limites & factorisation complete
    for n in EDGE_CASES:
        if is_prime_u64(n):
            edge_primes += 1
        if n >= 2:
            factors: list[int] = []
            factorize(n, factors)
            factors.sort()
            prod = 1
            for f in factors:
                prod = (prod * f) & MASK64
                h = ((h ^ f) * 0x100000001B3) & MASK64
            if prod != (n & MASK64):
                raise RuntimeError(f"Erreur factorisation sur {n}")

    # 2. 4000 tests de primalite sur grands impairs 62-64 bits
    state = 0xA5A5F0F012345678
    random_primes = 0
    for _ in range(4000):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        cand = ((z ^ (z >> 31)) | (1 << 62) | 1) & MASK64
        if is_prime_u64(cand):
            random_primes += 1

    # 3. 250 factorisations completes d'entiers 52-58 bits
    for _ in range(250):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        num = (((z ^ (z >> 31)) & ((1 << 56) - 1)) | (1 << 54) | 1)
        factors = []
        factorize(num, factors)
        factors.sort()
        for f in factors:
            h = ((h ^ f) * 0x100000001B3) & MASK64

    return edge_primes, random_primes, h


def main() -> None:
    t0 = time.perf_counter_ns()
    edge_p, rand_p, h = run_suite()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex07_bigint_crypto|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={edge_p}:{rand_p}:{h:016x}")


if __name__ == "__main__":
    main()
