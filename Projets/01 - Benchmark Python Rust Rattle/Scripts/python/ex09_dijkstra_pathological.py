#!/usr/bin/env python3
"""EX09 - Dijkstra sur graphe pathologique & cas limites (20_000 sommets, 13 sources) - Python."""

import time

V = 20_000
ACTIVE_V = 19_500
INF = 0xFFFFFFFFFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717


def build_pathological_graph() -> list[list[tuple[int, int]]]:
    adj: list[list[tuple[int, int]]] = [[] for _ in range(V)]
    state = 0xCAFEBABE12345678

    for u in range(ACTIVE_V):
        # 1. Epine dorsale connectee
        if u + 1 < ACTIVE_V:
            state ^= state >> 12
            state = (state ^ (state << 25)) & MASK64
            state ^= state >> 27
            r = (state * MULT) & MASK64
            adj[u].append((u + 1, 1 + (r % 50)))

        # 2. Boucles reflexives (w=0 et w=7) + cycle de poids zero
        if u % 25 == 0:
            adj[u].append((u, 0))
            adj[u].append((u, 7))
            if u + 2 < ACTIVE_V:
                adj[u].append((u + 1, 0))
                adj[u + 1].append((u + 2, 0))
                adj[u + 2].append((u, 0))

        # 3. Multi-arcs paralleles decroissants (inondation d'entrees obsoletes dans le tas)
        if u % 15 == 0 and u + 17 < ACTIVE_V:
            for w in (500, 250, 80, 15, 2):
                adj[u].append((u + 17, w))

        # 4. Raccourcis pseudo-aleatoires
        for _ in range(4):
            state ^= state >> 12
            state = (state ^ (state << 25)) & MASK64
            state ^= state >> 27
            r = (state * MULT) & MASK64
            v = r % ACTIVE_V
            w = (r >> 32) % 200
            adj[u].append((v, w))

    # 5. Zone piege proche de u64::MAX (test anti-debordement saturating_add)
    huge = INF - 1000
    for u in range(19_400, ACTIVE_V - 1):
        adj[u].append((u + 1, huge))

    # 6. Ilot totalement isole (19_600 <-> 19_601 de poids 0, inatteignable depuis 0..19_499)
    adj[19_600].append((19_601, 0))
    adj[19_601].append((19_600, 0))

    return adj


def heap_push(heap: list[tuple[int, int]], item: tuple[int, int]) -> None:
    heap.append(item)
    idx = len(heap) - 1
    while idx > 0:
        parent = (idx - 1) >> 1
        if item < heap[parent]:
            heap[idx] = heap[parent]
            idx = parent
        else:
            break
    heap[idx] = item


def heap_pop(heap: list[tuple[int, int]]) -> tuple[int, int]:
    top = heap[0]
    last = heap.pop()
    n = len(heap)
    if n > 0:
        idx = 0
        half = n >> 1
        while idx < half:
            left = (idx << 1) + 1
            right = left + 1
            smallest = left
            if right < n and heap[right] < heap[left]:
                smallest = right
            if heap[smallest] < last:
                heap[idx] = heap[smallest]
                idx = smallest
            else:
                break
        heap[idx] = last
    return top


def run_dijkstra(adj: list[list[tuple[int, int]]], start: int) -> tuple[list[int], int]:
    dist = [INF] * len(adj)
    dist[start] = 0
    heap: list[tuple[int, int]] = [(0, start)]
    stale = 0

    while heap:
        d, u = heap_pop(heap)
        if d > dist[u]:
            stale += 1
            continue
        if d == INF:
            continue
        rem = INF - d
        for v, w in adj[u]:
            nd = INF if w > rem else d + w
            if nd < dist[v]:
                dist[v] = nd
                heap_push(heap, (nd, v))
    return dist, stale


def main() -> None:
    adj = build_pathological_graph()
    sources = [s * 1500 for s in range(13)] + [19_600]

    t0 = time.perf_counter_ns()
    total_reachable = 0
    total_stale = 0
    h = 0xCBF29CE484222325

    for src in sources:
        dist, stale = run_dijkstra(adj, src)
        total_stale += stale
        for d in dist:
            if d < INF:
                total_reachable += 1
            h = ((h ^ d) * 0x100000001B3) & MASK64

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(
        f"RESULT|exercise=ex09_dijkstra_pathological|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={total_reachable}:{total_stale}:{h:016x}"
    )


if __name__ == "__main__":
    main()
