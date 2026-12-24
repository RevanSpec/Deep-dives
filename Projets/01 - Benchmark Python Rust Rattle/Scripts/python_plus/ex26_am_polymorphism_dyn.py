#!/usr/bin/env python3
"""EX26 (Angle mort #6) : Polymorphisme Dynamique & Generiques - Python+ (Numba @njit dispatch tagge + specialisation)."""

import time

import numba as nb
import numpy as np

N_FILTERS = 2_048
N_STREAMS = 600
GEN_ITERS = 50_000


@nb.njit(cache=True, inline="always")
def splitmix64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state, z ^ (z >> np.uint64(31))


@nb.njit(cache=True, inline="always")
def rotl64(x: np.uint64, r: np.uint64) -> np.uint64:
    return (x << r) | (x >> (np.uint64(64) - r))


@nb.njit(cache=True)
def run_phase_a(n_filters: int, n_streams: int) -> np.uint64:
    state = np.uint64(0x2626262626262626)
    kinds = np.empty(n_filters, dtype=np.uint8)
    p1 = np.empty(n_filters, dtype=np.uint64)
    p2 = np.empty(n_filters, dtype=np.uint64)

    u1 = np.uint64(1)
    u7 = np.uint64(7)
    u19 = np.uint64(19)
    u63 = np.uint64(63)
    u1000 = np.uint64(1000)
    u65521 = np.uint64(65521)
    mask32 = np.uint64(0xFFFFFFFF)
    mask16 = np.uint64(0xFFFF)

    for idx in range(n_filters):
        state, u = splitmix64(state)
        state, v = splitmix64(state)
        kind = np.uint8(u & u7)
        kinds[idx] = kind
        if kind == 0:
            p1[idx] = u | u1
            p2[idx] = v
        elif kind == 1:
            p1[idx] = u1 + (u % u19)
            p2[idx] = u1 + (v % u19)
        elif kind == 2:
            p1[idx] = u1 + (u % u63)
            p2[idx] = v
        elif kind == 3:
            p1[idx] = u | mask16
            p2[idx] = v
        elif kind == 4:
            p1[idx] = u
            p2[idx] = v
        elif kind == 5:
            p1[idx] = v
            p2[idx] = np.uint64(0)
        elif kind == 6:
            p1[idx] = u1000 + (u % u65521)
            p2[idx] = v
        else:
            p1[idx] = u & mask32
            p2[idx] = v & mask32

    # Phase A : 1,23M appels polymorphiques imprevisibles (dispatch tagge sur 8 variantes)
    dyn_hash = np.uint64(0)
    c_mul = np.uint64(0x9E3779B97F4A7C15)
    c_xor = np.uint64(0x26262626)
    c_mod = np.uint64(0x517CC1B727220A95)
    c_swap = np.uint64(0x00FF00FF00FF00FF)
    s8 = np.uint64(8)
    s7 = np.uint64(7)
    s32 = np.uint64(32)

    for s in range(n_streams):
        su = np.uint64(s)
        acc = (su * c_mul) ^ c_xor
        for idx in range(n_filters):
            k = kinds[idx]
            a = p1[idx]
            b = p2[idx]
            if k == 0:
                acc = acc * a + b + su
            elif k == 1:
                y = acc ^ (acc >> a) ^ su
                acc = y ^ (y << b)
            elif k == 2:
                acc = rotl64(acc, a) ^ b ^ su
            elif k == 3:
                hi = acc >> s32
                lo = acc & mask32
                acc = ((lo ^ hi) & a) + b + su
            elif k == 4:
                acc = (acc * acc) ^ (acc * a) ^ (b + su)
            elif k == 5:
                swapped = ((acc & c_swap) << s8) | ((acc >> s8) & c_swap)
                acc = (swapped ^ a) + su
            elif k == 6:
                acc = (acc % a) * c_mod + b + su
            else:
                l = acc >> s32
                r = acc & mask32
                f = ((r * a + b + su) ^ (r >> s7)) & mask32
                nl = r
                nr = (l ^ f) & mask32
                acc = (nl << s32) | nr
        dyn_hash ^= acc

    for idx in range(n_filters):
        dyn_hash = dyn_hash + np.uint64(kinds[idx] + 1)

    return dyn_hash


@nb.njit(cache=True, inline="always")
def k_add(x: np.uint64, c: np.uint64) -> np.uint64:
    return x + c


@nb.njit(cache=True, inline="always")
def k_mul(x: np.uint64, c: np.uint64) -> np.uint64:
    return x * c


@nb.njit(cache=True, inline="always")
def k_rot(x: np.uint64, r: np.uint64) -> np.uint64:
    return rotl64(x, r) ^ (x >> np.uint64(13))


@nb.njit(cache=True, inline="always")
def k_xor(x: np.uint64, c: np.uint64) -> np.uint64:
    return x ^ c ^ (x >> np.uint64(17))


# Pipeline generique specialise (monomorphise) par Numba pour chaque triplet de noyaux
@nb.njit(cache=True)
def run_pipeline(fa, pa: np.uint64, fb, pb: np.uint64, fc, pc: np.uint64, seed: np.uint64, n: int) -> np.uint64:
    x = seed
    for _ in range(n):
        x = fc(fb(fa(x, pa), pb), pc)
    return x


def run_phase_b(gen_iters: int) -> np.uint64:
    pa = np.uint64(0x9E3779B97F4A7C15)
    pm = np.uint64(0xBF58476D1CE4E5B9 | 1)
    pr = np.uint64(23)
    px = np.uint64(0x94D049BB133111EB)

    gen_hash = np.uint64(0)
    gen_hash ^= run_pipeline(k_add, pa, k_mul, pm, k_rot, pr, np.uint64(1), gen_iters)
    gen_hash ^= run_pipeline(k_mul, pm, k_rot, pr, k_xor, px, np.uint64(2), gen_iters)
    gen_hash ^= run_pipeline(k_rot, pr, k_xor, px, k_add, pa, np.uint64(3), gen_iters)
    gen_hash ^= run_pipeline(k_xor, px, k_add, pa, k_mul, pm, np.uint64(4), gen_iters)
    gen_hash ^= run_pipeline(k_add, pa, k_rot, pr, k_mul, pm, np.uint64(5), gen_iters)
    gen_hash ^= run_pipeline(k_mul, pm, k_xor, px, k_rot, pr, np.uint64(6), gen_iters)
    gen_hash ^= run_pipeline(k_rot, pr, k_add, pa, k_xor, px, np.uint64(7), gen_iters)
    gen_hash ^= run_pipeline(k_xor, px, k_mul, pm, k_add, pa, np.uint64(8), gen_iters)
    gen_hash ^= run_pipeline(k_add, pa, k_xor, px, k_rot, pr, np.uint64(9), gen_iters)
    gen_hash ^= run_pipeline(k_mul, pm, k_add, pa, k_xor, px, np.uint64(10), gen_iters)
    gen_hash ^= run_pipeline(k_rot, pr, k_mul, pm, k_add, pa, np.uint64(11), gen_iters)
    gen_hash ^= run_pipeline(k_xor, px, k_rot, pr, k_mul, pm, np.uint64(12), gen_iters)
    return gen_hash


def main() -> None:
    # Chauffe JIT de Phase A et des 12 specialisations de Phase B hors chrono
    _ = run_phase_a(16, 2)
    _ = run_phase_b(4)

    t0 = time.perf_counter_ns()
    dyn_hash = run_phase_a(N_FILTERS, N_STREAMS)
    gen_hash = run_phase_b(GEN_ITERS)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(
        f"RESULT|exercise=ex26_am_polymorphism_dyn|lang=python_plus|elapsed_ms={elapsed_ms:.3f}|"
        f"checksum={int(dyn_hash):016x}:{int(gen_hash):016x}"
    )


if __name__ == "__main__":
    main()
