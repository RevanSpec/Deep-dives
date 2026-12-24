#!/usr/bin/env python3
"""EX09 - Dijkstra sur graphe pathologique & cas limites (20_000 sommets, 14 sources) - Python+ (Numba @njit + CSR)."""

import time

import numba as nb
import numpy as np

V = 20_000
ACTIVE_V = 19_500


@nb.njit(cache=True)
def build_pathological_graph_csr() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Construction exacte des memes aretes que la version de reference, stockees en CSR
    u_cap = 140_000
    src_u = np.empty(u_cap, dtype=np.int32)
    dst_v = np.empty(u_cap, dtype=np.int32)
    w_arr = np.empty(u_cap, dtype=np.uint64)
    counts = np.zeros(V, dtype=np.int32)
    e = 0

    state = np.uint64(0xCAFEBABE12345678)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s32 = np.uint64(32)
    inf_u = np.uint64(0xFFFFFFFFFFFFFFFF)
    huge = inf_u - np.uint64(1000)

    multi_w = np.array([500, 250, 80, 15, 2], dtype=np.uint64)

    for u in range(ACTIVE_V):
        if u + 1 < ACTIVE_V:
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            r = state * mult
            src_u[e] = u
            dst_v[e] = u + 1
            w_arr[e] = np.uint64(1) + (r % np.uint64(50))
            counts[u] += 1
            e += 1

        if u % 25 == 0:
            src_u[e] = u
            dst_v[e] = u
            w_arr[e] = np.uint64(0)
            counts[u] += 1
            e += 1

            src_u[e] = u
            dst_v[e] = u
            w_arr[e] = np.uint64(7)
            counts[u] += 1
            e += 1

            if u + 2 < ACTIVE_V:
                src_u[e] = u
                dst_v[e] = u + 1
                w_arr[e] = np.uint64(0)
                counts[u] += 1
                e += 1

                src_u[e] = u + 1
                dst_v[e] = u + 2
                w_arr[e] = np.uint64(0)
                counts[u + 1] += 1
                e += 1

                src_u[e] = u + 2
                dst_v[e] = u
                w_arr[e] = np.uint64(0)
                counts[u + 2] += 1
                e += 1

        if u % 15 == 0 and u + 17 < ACTIVE_V:
            for k in range(5):
                src_u[e] = u
                dst_v[e] = u + 17
                w_arr[e] = multi_w[k]
                counts[u] += 1
                e += 1

        for _ in range(4):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            r = state * mult
            v = np.int32(r % np.uint64(ACTIVE_V))
            w = (r >> s32) % np.uint64(200)
            src_u[e] = u
            dst_v[e] = v
            w_arr[e] = w
            counts[u] += 1
            e += 1

    for u in range(19_400, ACTIVE_V - 1):
        src_u[e] = u
        dst_v[e] = u + 1
        w_arr[e] = huge
        counts[u] += 1
        e += 1

    src_u[e] = 19_600
    dst_v[e] = 19_601
    w_arr[e] = np.uint64(0)
    counts[19_600] += 1
    e += 1

    src_u[e] = 19_601
    dst_v[e] = 19_600
    w_arr[e] = np.uint64(0)
    counts[19_601] += 1
    e += 1

    row_ptr = np.empty(V + 1, dtype=np.int32)
    row_ptr[0] = 0
    for u in range(V):
        row_ptr[u + 1] = row_ptr[u] + counts[u]

    cursor = row_ptr[:-1].copy()
    col_idx = np.empty(e, dtype=np.int32)
    weights = np.empty(e, dtype=np.uint64)
    for idx in range(e):
        u = src_u[idx]
        pos = cursor[u]
        col_idx[pos] = dst_v[idx]
        weights[pos] = w_arr[idx]
        cursor[u] = pos + 1

    return row_ptr, col_idx, weights


@nb.njit(cache=True)
def run_all_dijkstra(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
    sources: np.ndarray,
) -> tuple[int, int, np.uint64]:
    n_v = row_ptr.shape[0] - 1
    inf_u = np.uint64(0xFFFFFFFFFFFFFFFF)
    fnv_prime = np.uint64(0x100000001B3)
    h = np.uint64(0xCBF29CE484222325)

    total_reachable = np.int64(0)
    total_stale = np.int64(0)

    dist = np.empty(n_v, dtype=np.uint64)
    heap_cap = 131_072
    heap_d = np.empty(heap_cap, dtype=np.uint64)
    heap_u = np.empty(heap_cap, dtype=np.int32)

    for s_idx in range(sources.shape[0]):
        start = sources[s_idx]
        for i in range(n_v):
            dist[i] = inf_u
        dist[start] = np.uint64(0)

        hsize = 1
        heap_d[0] = np.uint64(0)
        heap_u[0] = start
        stale = np.int64(0)

        while hsize > 0:
            d = heap_d[0]
            u = heap_u[0]
            hsize -= 1
            if hsize > 0:
                last_d = heap_d[hsize]
                last_u = heap_u[hsize]
                idx = 0
                half = hsize >> 1
                while idx < half:
                    left = (idx << 1) + 1
                    right = left + 1
                    sm = left
                    sm_d = heap_d[left]
                    sm_u = heap_u[left]
                    if right < hsize:
                        rd = heap_d[right]
                        ru = heap_u[right]
                        if rd < sm_d or (rd == sm_d and ru < sm_u):
                            sm = right
                            sm_d = rd
                            sm_u = ru
                    if sm_d < last_d or (sm_d == last_d and sm_u < last_u):
                        heap_d[idx] = sm_d
                        heap_u[idx] = sm_u
                        idx = sm
                    else:
                        break
                heap_d[idx] = last_d
                heap_u[idx] = last_u

            if d > dist[u]:
                stale += 1
                continue
            if d == inf_u:
                continue
            rem = inf_u - d
            e_start = row_ptr[u]
            e_end = row_ptr[u + 1]
            for ei in range(e_start, e_end):
                v = col_idx[ei]
                w = weights[ei]
                nd = inf_u if w > rem else d + w
                if nd < dist[v]:
                    dist[v] = nd
                    if hsize >= heap_cap:
                        new_cap = heap_cap * 2
                        nd_arr = np.empty(new_cap, dtype=np.uint64)
                        nu_arr = np.empty(new_cap, dtype=np.int32)
                        nd_arr[:heap_cap] = heap_d
                        nu_arr[:heap_cap] = heap_u
                        heap_d = nd_arr
                        heap_u = nu_arr
                        heap_cap = new_cap
                    pos = hsize
                    hsize += 1
                    while pos > 0:
                        parent = (pos - 1) >> 1
                        pd = heap_d[parent]
                        pu = heap_u[parent]
                        if nd < pd or (nd == pd and v < pu):
                            heap_d[pos] = pd
                            heap_u[pos] = pu
                            pos = parent
                        else:
                            break
                    heap_d[pos] = nd
                    heap_u[pos] = v

        total_stale += stale
        for i in range(n_v):
            di = dist[i]
            if di < inf_u:
                total_reachable += 1
            h = (h ^ di) * fnv_prime

    return int(total_reachable), int(total_stale), h


def main() -> None:
    row_ptr, col_idx, weights = build_pathological_graph_csr()
    sources = np.array([s * 1500 for s in range(13)] + [19_600], dtype=np.int32)

    # Chauffe JIT hors chrono
    _ = run_all_dijkstra(row_ptr, col_idx, weights, sources[:1])

    t0 = time.perf_counter_ns()
    total_reachable, total_stale, h = run_all_dijkstra(row_ptr, col_idx, weights, sources)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(
        f"RESULT|exercise=ex09_dijkstra_pathological|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|"
        f"checksum={total_reachable}:{total_stale}:{int(h):016x}"
    )


if __name__ == "__main__":
    main()
