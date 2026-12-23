#!/usr/bin/env python3
"""EX18 - Machine Learning : KD-Tree Spatial Exact + Classification 5-NN Branch-and-Bound - Python."""

import time

N_TRAIN = 8192
N_QUERY = 2000
D_DIM = 8
K_NEIGHBORS = 5
N_CLASSES = 5
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def next_u01(state: int) -> tuple[int, float]:
    state ^= state >> 12
    state = (state ^ (state << 25)) & MASK64
    state ^= state >> 27
    r = (state * MULT) & MASK64
    return state, (r >> 11) * SCALE


def generate_spatial_data() -> tuple[list[float], list[int], list[float], list[int]]:
    state = 0x4B44545245454B4E
    prototypes = [0.0] * (15 * D_DIM)
    proto_cls = [p % N_CLASSES for p in range(15)]
    for p in range(15):
        for j in range(D_DIM):
            state, u = next_u01(state)
            prototypes[p * D_DIM + j] = u * 16.0 - 8.0

    def sample_points(count: int, st: int, jitter_tag: float) -> tuple[int, list[float], list[int]]:
        pts = [0.0] * (count * D_DIM)
        lbls = [0] * count
        for i in range(count):
            p = (i * 11 + (i // 37)) % 15
            lbls[i] = proto_cls[p]
            p_off = p * D_DIM
            row = i * D_DIM
            for j in range(D_DIM):
                st, u = next_u01(st)
                # Micro-offset deterministe unique pour interdire toute egalite sur les cles de tri median
                pts[row + j] = prototypes[p_off + j] + (u * 3.6 - 1.8) + (i * 1.0e-11) + jitter_tag
        return st, pts, lbls

    state, x_tr, y_tr = sample_points(N_TRAIN, state, 0.0)
    state, x_q, y_q = sample_points(N_QUERY, state, 5.0e-10)
    return x_tr, y_tr, x_q, y_q


def sort_indices_by_axis(indices: list[int], pts: list[float], lo: int, hi: int, axis: int) -> None:
    # Quicksort iteratif deterministe sur sous-tranche [lo..hi] par pts[idx * D_DIM + axis]
    if hi <= lo:
        return
    stack = [(lo, hi)]
    while stack:
        l, r = stack.pop()
        while r - l > 12:
            mid = l + ((r - l) >> 1)
            if pts[indices[mid] * D_DIM + axis] < pts[indices[l] * D_DIM + axis]:
                indices[l], indices[mid] = indices[mid], indices[l]
            if pts[indices[r] * D_DIM + axis] < pts[indices[l] * D_DIM + axis]:
                indices[l], indices[r] = indices[r], indices[l]
            if pts[indices[r] * D_DIM + axis] < pts[indices[mid] * D_DIM + axis]:
                indices[mid], indices[r] = indices[r], indices[mid]
            pivot = pts[indices[mid] * D_DIM + axis]
            i = l
            j = r
            while True:
                while pts[indices[i] * D_DIM + axis] < pivot:
                    i += 1
                while pts[indices[j] * D_DIM + axis] > pivot:
                    j -= 1
                if i >= j:
                    break
                indices[i], indices[j] = indices[j], indices[i]
                i += 1
                j -= 1
            if (j - l) > (r - j - 1):
                if j > l:
                    stack.append((l, j))
                l = j + 1
            else:
                if r > j + 1:
                    stack.append((j + 1, r))
                r = j

        for k in range(l + 1, r + 1):
            idx_val = indices[k]
            key = pts[idx_val * D_DIM + axis]
            m = k
            while m > l and pts[indices[m - 1] * D_DIM + axis] > key:
                indices[m] = indices[m - 1]
                m -= 1
            indices[m] = idx_val


def build_kdtree(
    indices: list[int],
    pts: list[float],
    lo: int,
    hi: int,
    depth: int,
    node_pt: list[int],
    node_axis: list[int],
    node_left: list[int],
    node_right: list[int],
) -> int:
    if lo > hi:
        return -1
    axis = depth % D_DIM
    sort_indices_by_axis(indices, pts, lo, hi, axis)
    mid = lo + ((hi - lo) >> 1)

    nid = len(node_pt)
    node_pt.append(indices[mid])
    node_axis.append(axis)
    node_left.append(-1)
    node_right.append(-1)

    if lo <= mid - 1:
        l_id = build_kdtree(indices, pts, lo, mid - 1, depth + 1, node_pt, node_axis, node_left, node_right)
        node_left[nid] = l_id
    if mid + 1 <= hi:
        r_id = build_kdtree(indices, pts, mid + 1, hi, depth + 1, node_pt, node_axis, node_left, node_right)
        node_right[nid] = r_id
    return nid


def knn_query(
    root: int,
    pts: list[float],
    q_off: int,
    queries: list[float],
    node_pt: list[int],
    node_axis: list[int],
    node_left: list[int],
    node_right: list[int],
) -> tuple[list[tuple[float, int]], int]:
    best: list[tuple[float, int]] = [(1.0e300, -1)] * K_NEIGHBORS
    visited = 0
    stack = [root]

    while stack:
        nid = stack.pop()
        if nid < 0:
            continue
        visited += 1
        p_idx = node_pt[nid]
        p_off = p_idx * D_DIM
        d2 = 0.0
        for j in range(D_DIM):
            diff = queries[q_off + j] - pts[p_off + j]
            d2 += diff * diff

        # Insertion triee dans le top-K si meilleur que le K-ieme voisin actuel
        if d2 < best[K_NEIGHBORS - 1][0]:
            pos = K_NEIGHBORS - 1
            while pos > 0 and d2 < best[pos - 1][0]:
                best[pos] = best[pos - 1]
                pos -= 1
            best[pos] = (d2, p_idx)

        axis = node_axis[nid]
        diff_ax = queries[q_off + axis] - pts[p_off + axis]
        if diff_ax <= 0.0:
            near_id = node_left[nid]
            far_id = node_right[nid]
        else:
            near_id = node_right[nid]
            far_id = node_left[nid]

        # On empile d'abord far_id (LIFO) uniquement si l'hyperplan coupe la sphere de rayon best[K-1]
        if far_id >= 0 and (diff_ax * diff_ax) < best[K_NEIGHBORS - 1][0]:
            stack.append(far_id)
        if near_id >= 0:
            stack.append(near_id)

    return best, visited


def main() -> None:
    x_tr, y_tr, x_q, y_q = generate_spatial_data()

    t0 = time.perf_counter_ns()
    indices = list(range(N_TRAIN))
    node_pt: list[int] = []
    node_axis: list[int] = []
    node_left: list[int] = []
    node_right: list[int] = []
    root = build_kdtree(indices, x_tr, 0, N_TRAIN - 1, 0, node_pt, node_axis, node_left, node_right)

    correct = 0
    total_visited = 0
    dist_sum = 0.0
    for q in range(N_QUERY):
        top_k, vis = knn_query(root, x_tr, q * D_DIM, x_q, node_pt, node_axis, node_left, node_right)
        total_visited += vis
        votes = [0] * N_CLASSES
        for d2, pidx in top_k:
            dist_sum += d2
            votes[y_tr[pidx]] += 1
        best_cls = 0
        best_v = votes[0]
        for c in range(1, N_CLASSES):
            if votes[c] > best_v:
                best_v = votes[c]
                best_cls = c
        if best_cls == y_q[q]:
            correct += 1

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    dsum_q = int(dist_sum * 100.0 + 0.5)
    print(f"RESULT|exercise=ex18_ml_kdtree_knn|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={correct}:{total_visited}:{dsum_q}")


if __name__ == "__main__":
    main()
