#!/usr/bin/env python3
"""EX10 - Backtracking Bitboard N-Reines (N=0..3, 8, 13, 14) & Levenshtein Adversarial - Python+ (Numba @njit)."""

import time

import numba as nb
import numpy as np

SEQ_LEN = 1200


@nb.njit(nb.int64(nb.int64, nb.int64, nb.int64, nb.int64), cache=True)
def _dfs_nqueens(cols: int, d1: int, d2: int, mask: int) -> int:
    if cols == mask:
        return 1
    avail = mask & ~(cols | d1 | d2)
    count = np.int64(0)
    while avail != 0:
        bit = avail & -avail
        avail ^= bit
        count += _dfs_nqueens(cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1, mask)
    return count


@nb.njit(cache=True)
def solve_nqueens(n: int) -> int:
    if n == 0:
        return 1
    mask = (np.int64(1) << n) - np.int64(1)
    return _dfs_nqueens(np.int64(0), np.int64(0), np.int64(0), mask)


@nb.njit(cache=True)
def levenshtein(a: np.ndarray, b: np.ndarray) -> int:
    na = a.shape[0]
    nb_len = b.shape[0]
    if na == 0:
        return nb_len
    if nb_len == 0:
        return na
    prev = np.arange(nb_len + 1, dtype=np.int32)
    curr = np.empty(nb_len + 1, dtype=np.int32)

    for i in range(1, na + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, nb_len + 1):
            cost = 0 if ai == b[j - 1] else 1
            del_c = prev[j] + 1
            ins_c = curr[j - 1] + 1
            sub_c = prev[j - 1] + cost
            m = del_c if del_c < ins_c else ins_c
            curr[j] = sub_c if sub_c < m else m
        prev, curr = curr, prev
    return int(prev[nb_len])


@nb.njit(cache=True)
def build_sequences(length: int) -> tuple[np.ndarray, np.ndarray]:
    alphabet = np.array([65, 67, 71, 84], dtype=np.uint8)  # ACGT
    state = np.uint64(0x777788889999AAAA)
    c_add = np.uint64(0x9E3779B97F4A7C15)
    c_m1 = np.uint64(0xBF58476D1CE4E5B9)
    c_m2 = np.uint64(0x94D049BB133111EB)
    s30 = np.uint64(30)
    s27 = np.uint64(27)
    s31 = np.uint64(31)
    s8 = np.uint64(8)
    u3 = np.uint64(3)
    u9 = np.uint64(9)
    u11 = np.uint64(11)
    u0 = np.uint64(0)

    s1 = np.empty(length, dtype=np.uint8)
    s2 = np.empty(length, dtype=np.uint8)
    for i in range(length):
        state = state + c_add
        z = state
        z = (z ^ (z >> s30)) * c_m1
        z = (z ^ (z >> s27)) * c_m2
        r = z ^ (z >> s31)
        base = alphabet[(i % 7 + (i // 19)) & 3]
        s1[i] = alphabet[np.int64(r & u3)] if (r % u11 == u0) else base
        s2[i] = alphabet[np.int64((r >> s8) & u3)] if (r % u9 == u0) else base
    return s1, s2


@nb.njit(cache=True)
def run_all(
    s1: np.ndarray,
    s2: np.ndarray,
    empty: np.ndarray,
    edge: np.ndarray,
    same: np.ndarray,
    disj_a: np.ndarray,
    disj_z: np.ndarray,
    n1: int,
    n2: int,
) -> tuple[int, int, int, int, int]:
    q0 = solve_nqueens(0)
    q1 = solve_nqueens(1)
    q2 = solve_nqueens(2)
    q3 = solve_nqueens(3)
    q8 = solve_nqueens(8)
    q13 = solve_nqueens(n1)
    q14 = solve_nqueens(n2)
    q_edges = q0 * 10000 + q1 * 1000 + q2 * 100 + q3 * 10 + q8

    d_empty = levenshtein(empty, empty)
    d_left = levenshtein(empty, edge)
    d_right = levenshtein(edge, empty)
    d_same = levenshtein(same, same)
    d_disjoint = levenshtein(disj_a, disj_z)
    edge_dp = d_empty + d_left + d_right + d_same + d_disjoint

    main_dp = levenshtein(s1, s2)
    return int(q_edges), int(q13), int(q14), int(edge_dp), int(main_dp)


def main() -> None:
    s1, s2 = build_sequences(SEQ_LEN)
    empty = np.empty(0, dtype=np.uint8)
    edge = np.frombuffer(b"edgecase", dtype=np.uint8)
    same = np.frombuffer(b"a" * 300, dtype=np.uint8)
    disj_a = np.frombuffer(b"a" * 200, dtype=np.uint8)
    disj_z = np.frombuffer(b"z" * 200, dtype=np.uint8)

    # Chauffe JIT hors chrono
    _ = run_all(edge, edge, empty, edge, edge, edge, edge, 4, 4)

    t0 = time.perf_counter_ns()
    q_edges, q13, q14, edge_dp, main_dp = run_all(s1, s2, empty, edge, same, disj_a, disj_z, 13, 14)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    chk = f"{q_edges}:{q13}:{q14}:{edge_dp}:{main_dp}"
    print(f"RESULT|exercise=ex10_backtrack_dp|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={chk}")


if __name__ == "__main__":
    main()
