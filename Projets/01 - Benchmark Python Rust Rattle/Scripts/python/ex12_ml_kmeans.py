#!/usr/bin/env python3
"""EX12 - Machine Learning : K-Means++ Clustering Haute Dimension (N=3200, D=32, K=16) - Python."""

import time

N_POINTS = 3200
D_DIM = 32
K_CLUSTERS = 16
MAX_ITER = 50
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def generate_blobs(n: int, d: int, k: int) -> list[float]:
    state = 0x4B4D45414E535050
    centers = [0.0] * (k * d)
    for c in range(k):
        for j in range(d):
            state ^= state >> 12
            state = (state ^ (state << 25)) & MASK64
            state ^= state >> 27
            r = (state * MULT) & MASK64
            centers[c * d + j] = ((r >> 11) * SCALE) * 20.0 - 10.0

    data = [0.0] * (n * d)
    for i in range(n):
        c = (i * 7 + (i // 50)) % k
        c_row = c * d
        row = i * d
        for j in range(d):
            state ^= state >> 12
            state = (state ^ (state << 25)) & MASK64
            state ^= state >> 27
            r = (state * MULT) & MASK64
            offset = ((r >> 11) * SCALE) * 9.0 - 4.5
            data[row + j] = centers[c_row + j] + offset
    return data


def run_kmeans_pp(data: list[float], n: int, d: int, k: int) -> tuple[int, float, list[int]]:
    state = 0x1122334455667788
    centroids = [0.0] * (k * d)
    # 1. Init K-Means++ deterministe : premier centre = point 0
    for j in range(d):
        centroids[j] = data[j]

    min_d2 = [1.0e300] * n
    for m in range(1, k):
        prev_c = (m - 1) * d
        total_d2 = 0.0
        for i in range(n):
            row = i * d
            dist2 = 0.0
            for j in range(d):
                diff = data[row + j] - centroids[prev_c + j]
                dist2 += diff * diff
            if dist2 < min_d2[i]:
                min_d2[i] = dist2
            total_d2 += min_d2[i]

        state ^= state >> 12
        state = (state ^ (state << 25)) & MASK64
        state ^= state >> 27
        r = (state * MULT) & MASK64
        target = ((r >> 11) * SCALE) * total_d2

        acc = 0.0
        chosen = n - 1
        for i in range(n):
            acc += min_d2[i]
            if acc >= target:
                chosen = i
                break
        dst_c = m * d
        src_row = chosen * d
        for j in range(d):
            centroids[dst_c + j] = data[src_row + j]

    # 2. Iterations de Lloyd
    labels = [k + 1] * n
    sums = [0.0] * (k * d)
    counts = [0] * k
    point_d2 = [0.0] * n
    inertia = 0.0
    iters_done = 0

    for it in range(1, MAX_ITER + 1):
        iters_done = it
        changed = 0
        inertia = 0.0
        for c in range(k):
            counts[c] = 0
            c_off = c * d
            for j in range(d):
                sums[c_off + j] = 0.0

        for i in range(n):
            row = i * d
            best_c = 0
            best_d2 = 1.0e300
            for c in range(k):
                c_off = c * d
                dist2 = 0.0
                for j in range(d):
                    diff = data[row + j] - centroids[c_off + j]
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
            b_off = best_c * d
            for j in range(d):
                sums[b_off + j] += data[row + j]

        # Mise a jour + gestion cas limite cluster vide
        for c in range(k):
            c_off = c * d
            if counts[c] > 0:
                inv = 1.0 / counts[c]
                for j in range(d):
                    centroids[c_off + j] = sums[c_off + j] * inv
            else:
                far_i = 0
                far_d2 = -1.0
                for i in range(n):
                    if point_d2[i] > far_d2:
                        far_d2 = point_d2[i]
                        far_i = i
                point_d2[far_i] = 0.0
                for j in range(d):
                    centroids[c_off + j] = data[far_i * d + j]

        if changed == 0:
            break

    sorted_counts = sorted(counts)
    return iters_done, inertia, sorted_counts


def main() -> None:
    data = generate_blobs(N_POINTS, D_DIM, K_CLUSTERS)
    t0 = time.perf_counter_ns()
    iters, inertia, sorted_counts = run_kmeans_pp(data, N_POINTS, D_DIM, K_CLUSTERS)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    h = 0xCBF29CE484222325
    for c in sorted_counts:
        h = ((h ^ c) * 0x100000001B3) & MASK64
    inertia_q = int(inertia * 10.0 + 0.5)
    print(f"RESULT|exercise=ex12_ml_kmeans|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={iters}:{inertia_q}:{h:016x}")


if __name__ == "__main__":
    main()
