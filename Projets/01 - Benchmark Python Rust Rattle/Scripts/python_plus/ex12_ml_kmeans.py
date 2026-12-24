#!/usr/bin/env python3
"""EX12 - Machine Learning : K-Means++ Clustering Haute Dimension (N=3200, D=32, K=16) - Python+ (Numba @njit)."""

import time

import numba as nb
import numpy as np

N_POINTS = 3200
D_DIM = 32
K_CLUSTERS = 16
MAX_ITER = 50


@nb.njit(cache=True)
def generate_blobs(n: int, d: int, k: int) -> np.ndarray:
    state = np.uint64(0x4B4D45414E535050)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    centers = np.empty((k, d), dtype=np.float64)
    for c in range(k):
        for j in range(d):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            r = state * mult
            centers[c, j] = (np.float64(r >> s11) * scale) * 20.0 - 10.0

    data = np.empty((n, d), dtype=np.float64)
    for i in range(n):
        c = (i * 7 + (i // 50)) % k
        for j in range(d):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            r = state * mult
            offset = (np.float64(r >> s11) * scale) * 9.0 - 4.5
            data[i, j] = centers[c, j] + offset
    return data


@nb.njit(cache=True)
def run_kmeans_pp(data: np.ndarray, k: int, max_iter: int) -> tuple[int, float, np.ndarray]:
    n = data.shape[0]
    d = data.shape[1]
    state = np.uint64(0x1122334455667788)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    centroids = np.empty((k, d), dtype=np.float64)
    for j in range(d):
        centroids[0, j] = data[0, j]

    min_d2 = np.full(n, 1.0e300, dtype=np.float64)
    for m in range(1, k):
        total_d2 = 0.0
        for i in range(n):
            dist2 = 0.0
            for j in range(d):
                diff = data[i, j] - centroids[m - 1, j]
                dist2 += diff * diff
            if dist2 < min_d2[i]:
                min_d2[i] = dist2
            total_d2 += min_d2[i]

        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        r = state * mult
        target = (np.float64(r >> s11) * scale) * total_d2

        acc = 0.0
        chosen = n - 1
        for i in range(n):
            acc += min_d2[i]
            if acc >= target:
                chosen = i
                break
        for j in range(d):
            centroids[m, j] = data[chosen, j]

    labels = np.full(n, k + 1, dtype=np.int32)
    sums = np.zeros((k, d), dtype=np.float64)
    counts = np.zeros(k, dtype=np.int64)
    point_d2 = np.empty(n, dtype=np.float64)
    inertia = 0.0
    iters_done = 0

    for it in range(1, max_iter + 1):
        iters_done = it
        changed = 0
        inertia = 0.0
        for c in range(k):
            counts[c] = 0
            for j in range(d):
                sums[c, j] = 0.0

        for i in range(n):
            best_c = 0
            best_d2 = 1.0e300
            for c in range(k):
                dist2 = 0.0
                for j in range(d):
                    diff = data[i, j] - centroids[c, j]
                    dist2 += diff * diff
                if dist2 < best_d2:
                    best_d2 = dist2
                    best_c = c
            point_d2[i] = best_d2
            inertia += best_d2
            if labels[i] != best_c:
                labels[i] = best_c
                changed += 1
            counts[best_c] += 1
            for j in range(d):
                sums[best_c, j] += data[i, j]

        for c in range(k):
            if counts[c] > 0:
                inv = 1.0 / counts[c]
                for j in range(d):
                    centroids[c, j] = sums[c, j] * inv
            else:
                far_i = 0
                far_d2 = -1.0
                for i in range(n):
                    if point_d2[i] > far_d2:
                        far_d2 = point_d2[i]
                        far_i = i
                point_d2[far_i] = 0.0
                for j in range(d):
                    centroids[c, j] = data[far_i, j]

        if changed == 0:
            break

    counts.sort()
    return iters_done, inertia, counts


def main() -> None:
    data = generate_blobs(N_POINTS, D_DIM, K_CLUSTERS)
    # Chauffe JIT hors chrono
    _ = run_kmeans_pp(data[:64], 4, 2)

    t0 = time.perf_counter_ns()
    iters, inertia, sorted_counts = run_kmeans_pp(data, K_CLUSTERS, MAX_ITER)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    h = 0xCBF29CE484222325
    mask64 = 0xFFFFFFFFFFFFFFFF
    for c in sorted_counts:
        h = ((h ^ int(c)) * 0x100000001B3) & mask64
    inertia_q = int(inertia * 10.0 + 0.5)
    print(f"RESULT|exercise=ex12_ml_kmeans|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={iters}:{inertia_q}:{h:016x}")


if __name__ == "__main__":
    main()
