#!/usr/bin/env python3
"""EX10 - Backtracking Bitboard N-Reines (N=0..3, 13, 14) & Levenshtein Adversarial - Python."""

import time

SEQ_LEN = 1200
MASK64 = 0xFFFFFFFFFFFFFFFF


def solve_nqueens(n: int) -> int:
    if n == 0:
        return 1
    mask = (1 << n) - 1

    def dfs(cols: int, d1: int, d2: int) -> int:
        if cols == mask:
            return 1
        avail = mask & ~(cols | d1 | d2)
        count = 0
        while avail:
            bit = avail & -avail
            avail ^= bit
            count += dfs(cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1)
        return count

    return dfs(0, 0, 0)


def levenshtein(a: bytes, b: bytes) -> int:
    na = len(a)
    nb = len(b)
    if na == 0:
        return nb
    if nb == 0:
        return na
    prev = list(range(nb + 1))
    curr = [0] * (nb + 1)

    for i in range(1, na + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, nb + 1):
            cost = 0 if ai == b[j - 1] else 1
            del_c = prev[j] + 1
            ins_c = curr[j - 1] + 1
            sub_c = prev[j - 1] + cost
            m = del_c if del_c < ins_c else ins_c
            curr[j] = sub_c if sub_c < m else m
        prev, curr = curr, prev
    return prev[nb]


def build_sequences(length: int) -> tuple[bytes, bytes]:
    alphabet = b"ACGT"
    state = 0x777788889999AAAA
    s1 = bytearray(length)
    s2 = bytearray(length)
    for i in range(length):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        r = (z ^ (z >> 31)) & MASK64
        # Motif quasi-periodique piege + mutations ponctuelles
        base = alphabet[(i % 7 + (i // 19)) & 3]
        s1[i] = alphabet[r & 3] if (r % 11 == 0) else base
        s2[i] = alphabet[(r >> 8) & 3] if (r % 9 == 0) else base
    return bytes(s1), bytes(s2)


def main() -> None:
    s1, s2 = build_sequences(SEQ_LEN)

    t0 = time.perf_counter_ns()
    # 1. Cas limites degeneres N-Reines (N=0, 1, 2, 3, 4, 8) + N=13 et N=14
    q0 = solve_nqueens(0)
    q1 = solve_nqueens(1)
    q2 = solve_nqueens(2)
    q3 = solve_nqueens(3)
    q8 = solve_nqueens(8)
    q13 = solve_nqueens(13)
    q14 = solve_nqueens(14)
    q_edges = q0 * 10000 + q1 * 1000 + q2 * 100 + q3 * 10 + q8

    # 2. Cas limites Levenshtein (vides, identiques, disjoints) + sequence 1200x1200
    d_empty = levenshtein(b"", b"")
    d_left = levenshtein(b"", b"edgecase")
    d_right = levenshtein(b"edgecase", b"")
    d_same = levenshtein(b"a" * 300, b"a" * 300)
    d_disjoint = levenshtein(b"a" * 200, b"z" * 200)
    edge_dp = d_empty + d_left + d_right + d_same + d_disjoint

    main_dp = levenshtein(s1, s2)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    chk = f"{q_edges}:{q13}:{q14}:{edge_dp}:{main_dp}"
    print(f"RESULT|exercise=ex10_backtrack_dp|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={chk}")


if __name__ == "__main__":
    main()
