#!/usr/bin/env python3
"""EX07 - Arithmetique 128 bits, Bornes u64::MAX, Carmichael & Pollard-Rho - Python+ (Numba @njit + Montgomery)."""

import time

import numba as nb
import numpy as np

EDGE_CASES_ARR = np.array(
    [
        0,
        1,
        2,
        3,
        4,
        561,
        1729,
        2047,
        41041,
        825265,
        321197185,
        341550071728321,
        (1 << 61) - 1,
        1 << 63,
        4294967291 * 4294967291,
        18446744073709551533,
        18446744073709551557,
        18446744073709551615,
    ],
    dtype=np.uint64,
)

WITNESSES_ARR = np.array([2, 325, 9375, 28178, 450775, 9780504, 1795265022], dtype=np.uint64)
SMALL_PRIMES_ARR = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37], dtype=np.uint64)


@nb.njit(cache=True, inline="always")
def mul128(a: np.uint64, b: np.uint64) -> tuple[np.uint64, np.uint64]:
    mask32 = np.uint64(0xFFFFFFFF)
    s32 = np.uint64(32)
    a_lo = a & mask32
    a_hi = a >> s32
    b_lo = b & mask32
    b_hi = b >> s32

    p0 = a_lo * b_lo
    p1 = a_lo * b_hi
    p2 = a_hi * b_lo
    p3 = a_hi * b_hi

    mid = (p0 >> s32) + (p1 & mask32) + (p2 & mask32)
    lo = (p0 & mask32) | (mid << s32)
    hi = p3 + (p1 >> s32) + (p2 >> s32) + (mid >> s32)
    return hi, lo


@nb.njit(cache=True, inline="always")
def mont_params(m: np.uint64) -> tuple[np.uint64, np.uint64]:
    # m doit etre impair et >= 3
    inv = np.uint64(1)
    two = np.uint64(2)
    for _ in range(6):
        inv = inv * (two - m * inv)
    nprime = np.uint64(0) - inv

    # r1 = 2^64 mod m ; r2 = (2^64)^2 mod m par 64 doublements modulaires sans debordement
    r2 = (np.uint64(0) - m) % m
    for _ in range(64):
        rem = m - r2
        if r2 >= rem:
            r2 = r2 - rem
        else:
            r2 = r2 + r2
    return nprime, r2


@nb.njit(cache=True, inline="always")
def mont_mul(a: np.uint64, b: np.uint64, m: np.uint64, nprime: np.uint64) -> np.uint64:
    hi, lo = mul128(a, b)
    q = lo * nprime
    qm_hi, _ = mul128(q, m)
    c = np.uint64(1) if lo != np.uint64(0) else np.uint64(0)
    s1 = hi + qm_hi
    ov = np.uint64(1) if s1 < hi else np.uint64(0)
    s2 = s1 + c
    if s2 < s1:
        ov = ov + np.uint64(1)
    if ov != np.uint64(0) or s2 >= m:
        return s2 - m
    return s2


@nb.njit(cache=True, inline="always")
def mont_add(a: np.uint64, b: np.uint64, m: np.uint64) -> np.uint64:
    rem = m - a
    if b >= rem:
        return b - rem
    return a + b


@nb.njit(cache=True, inline="always")
def gcd_u64(a: np.uint64, b: np.uint64) -> np.uint64:
    z = np.uint64(0)
    while b != z:
        t = a % b
        a = b
        b = t
    return a


@nb.njit(cache=True)
def is_prime_u64(n: np.uint64, witnesses: np.ndarray, small_primes: np.ndarray) -> bool:
    u0 = np.uint64(0)
    u1 = np.uint64(1)
    u2 = np.uint64(2)
    if n < u2:
        return False
    for idx in range(small_primes.shape[0]):
        p = small_primes[idx]
        if n == p:
            return True
        if n % p == u0:
            return False

    d = n - u1
    s = 0
    while (d & u1) == u0:
        d = d >> u1
        s += 1

    nprime, r2 = mont_params(n)
    one_m = mont_mul(u1, r2, n, nprime)
    neg_one_m = n - one_m  # (n - 1) * R mod n = -R mod n

    for idx in range(witnesses.shape[0]):
        a_mod = witnesses[idx] % n
        if a_mod == u0:
            continue
        base_m = mont_mul(a_mod, r2, n, nprime)
        res_m = one_m
        e = d
        while e > u0:
            if (e & u1) == u1:
                res_m = mont_mul(res_m, base_m, n, nprime)
            e = e >> u1
            if e > u0:
                base_m = mont_mul(base_m, base_m, n, nprime)

        if res_m == one_m or res_m == neg_one_m:
            continue
        composite = True
        for _ in range(s - 1):
            res_m = mont_mul(res_m, res_m, n, nprime)
            if res_m == neg_one_m:
                composite = False
                break
        if composite:
            return False
    return True


@nb.njit(cache=True)
def brent_rho(n: np.uint64, small_primes: np.ndarray) -> np.uint64:
    u0 = np.uint64(0)
    u1 = np.uint64(1)
    u2 = np.uint64(2)
    if (n & u1) == u0:
        return u2
    for idx in range(small_primes.shape[0]):
        p = small_primes[idx]
        if n % p == u0:
            return p

    nprime, r2 = mont_params(n)
    one_m = mont_mul(u1, r2, n, nprime)
    two_m = mont_mul(u2 % n, r2, n, nprime)

    c = u1
    while True:
        c_m = mont_mul(c % n, r2, n, nprime)
        y = two_m
        m = 128
        g = u1
        r = 1
        q = one_m
        x = two_m
        ys = two_m
        while g == u1:
            x = y
            for _ in range(r):
                y = mont_add(mont_mul(y, y, n, nprime), c_m, n)
            k = 0
            while k < r and g == u1:
                ys = y
                lim = m if m < (r - k) else (r - k)
                for _ in range(lim):
                    y = mont_add(mont_mul(y, y, n, nprime), c_m, n)
                    diff = x - y if x >= y else y - x
                    q = mont_mul(q, diff, n, nprime)
                g = gcd_u64(q, n)
                k += m
            r <<= 1
        if g == n:
            while True:
                ys = mont_add(mont_mul(ys, ys, n, nprime), c_m, n)
                diff = x - ys if x >= ys else ys - x
                g = gcd_u64(diff, n)
                if g > u1:
                    break
        if g != n:
            return g
        c = c + u1


@nb.njit(cache=True)
def factorize_into(n: np.uint64, out: np.ndarray, witnesses: np.ndarray, small_primes: np.ndarray) -> int:
    u1 = np.uint64(1)
    if n <= u1:
        return 0
    stack = np.empty(64, dtype=np.uint64)
    sp = 1
    stack[0] = n
    cnt = 0
    while sp > 0:
        sp -= 1
        cur = stack[sp]
        if cur <= u1:
            continue
        if is_prime_u64(cur, witnesses, small_primes):
            out[cnt] = cur
            cnt += 1
        else:
            d = brent_rho(cur, small_primes)
            stack[sp] = cur // d
            stack[sp + 1] = d
            sp += 2

    # Tri par insertion sur <= 64 facteurs
    for i in range(1, cnt):
        key = out[i]
        j = i
        while j > 0 and out[j - 1] > key:
            out[j] = out[j - 1]
            j -= 1
        out[j] = key
    return cnt


@nb.njit(cache=True)
def run_suite(
    edge_cases: np.ndarray,
    witnesses: np.ndarray,
    small_primes: np.ndarray,
    n_mr: int,
    n_rho: int,
) -> tuple[int, int, np.uint64]:
    u1 = np.uint64(1)
    u2 = np.uint64(2)
    fnv_prime = np.uint64(0x100000001B3)
    h = np.uint64(0xCBF29CE484222325)
    edge_primes = 0
    factors = np.empty(64, dtype=np.uint64)

    for idx in range(edge_cases.shape[0]):
        n = edge_cases[idx]
        if is_prime_u64(n, witnesses, small_primes):
            edge_primes += 1
        if n >= u2:
            fcnt = factorize_into(n, factors, witnesses, small_primes)
            prod = u1
            for k in range(fcnt):
                f = factors[k]
                prod = prod * f
                h = (h ^ f) * fnv_prime
            if prod != n:
                raise RuntimeError("Erreur factorisation")

    state = np.uint64(0xA5A5F0F012345678)
    c_add = np.uint64(0x9E3779B97F4A7C15)
    c_m1 = np.uint64(0xBF58476D1CE4E5B9)
    c_m2 = np.uint64(0x94D049BB133111EB)
    s30 = np.uint64(30)
    s27 = np.uint64(27)
    s31 = np.uint64(31)
    bit62 = np.uint64(1) << np.uint64(62)
    mask56 = (np.uint64(1) << np.uint64(56)) - u1
    bit54 = np.uint64(1) << np.uint64(54)

    random_primes = 0
    for _ in range(n_mr):
        state = state + c_add
        z = state
        z = (z ^ (z >> s30)) * c_m1
        z = (z ^ (z >> s27)) * c_m2
        cand = (z ^ (z >> s31)) | bit62 | u1
        if is_prime_u64(cand, witnesses, small_primes):
            random_primes += 1

    for _ in range(n_rho):
        state = state + c_add
        z = state
        z = (z ^ (z >> s30)) * c_m1
        z = (z ^ (z >> s27)) * c_m2
        num = ((z ^ (z >> s31)) & mask56) | bit54 | u1
        fcnt = factorize_into(num, factors, witnesses, small_primes)
        for k in range(fcnt):
            h = (h ^ factors[k]) * fnv_prime

    return edge_primes, random_primes, h


def main() -> None:
    # Chauffe JIT hors chrono
    _ = run_suite(EDGE_CASES_ARR[:6], WITNESSES_ARR, SMALL_PRIMES_ARR, 4, 2)

    t0 = time.perf_counter_ns()
    edge_p, rand_p, h = run_suite(EDGE_CASES_ARR, WITNESSES_ARR, SMALL_PRIMES_ARR, 4000, 250)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex07_bigint_crypto|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={edge_p}:{rand_p}:{int(h):016x}")


if __name__ == "__main__":
    main()
