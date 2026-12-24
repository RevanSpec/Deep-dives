#!/usr/bin/env python3
"""EX18 - Machine Learning : KD-Tree Spatial Exact + Classification 5-NN Branch-and-Bound - Python+ (Numba @njit)."""

import time

import numba as nb
import numpy as np

N_TRAIN = 8192
N_QUERY = 2000
D_DIM = 8
K_NEIGHBORS = 5
N_CLASSES = 5


@nb.njit(cache=True)
def generate_spatial_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    state = np.uint64(0x4B44545245454B4E)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    prototypes = np.empty((15, D_DIM), dtype=np.float64)
    for p in range(15):
        for j in range(D_DIM):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            prototypes[p, j] = u * 16.0 - 8.0

    x_tr = np.empty((N_TRAIN, D_DIM), dtype=np.float64)
    y_tr = np.empty(N_TRAIN, dtype=np.int32)
    for i in range(N_TRAIN):
        p = (i * 11 + (i // 37)) % 15
        y_tr[i] = p % N_CLASSES
        for j in range(D_DIM):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            x_tr[i, j] = prototypes[p, j] + (u * 3.6 - 1.8) + (i * 1.0e-11)

    x_q = np.empty((N_QUERY, D_DIM), dtype=np.float64)
    y_q = np.empty(N_QUERY, dtype=np.int32)
    for i in range(N_QUERY):
        p = (i * 11 + (i // 37)) % 15
        y_q[i] = p % N_CLASSES
        for j in range(D_DIM):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            x_q[i, j] = prototypes[p, j] + (u * 3.6 - 1.8) + (i * 1.0e-11) + 5.0e-10

    return x_tr, y_tr, x_q, y_q


@nb.njit(cache=True)
def sort_indices_by_axis(indices: np.ndarray, pts: np.ndarray, lo: int, hi: int, axis: int) -> None:
    if hi <= lo:
        return
    st_l = np.empty(64, dtype=np.int32)
    st_r = np.empty(64, dtype=np.int32)
    sp = 1
    st_l[0] = lo
    st_r[0] = hi

    while sp > 0:
        sp -= 1
        l = st_l[sp]
        r = st_r[sp]
        while r - l > 12:
            mid = l + ((r - l) >> 1)
            if pts[indices[mid], axis] < pts[indices[l], axis]:
                indices[l], indices[mid] = indices[mid], indices[l]
            if pts[indices[r], axis] < pts[indices[l], axis]:
                indices[l], indices[r] = indices[r], indices[l]
            if pts[indices[r], axis] < pts[indices[mid], axis]:
                indices[mid], indices[r] = indices[r], indices[mid]
            pivot = pts[indices[mid], axis]
            i = l
            j = r
            while True:
                while pts[indices[i], axis] < pivot:
                    i += 1
                while pts[indices[j], axis] > pivot:
                    j -= 1
                if i >= j:
                    break
                indices[i], indices[j] = indices[j], indices[i]
                i += 1
                j -= 1
            if (j - l) > (r - j - 1):
                if j > l:
                    st_l[sp] = l
                    st_r[sp] = j
                    sp += 1
                l = j + 1
            else:
                if r > j + 1:
                    st_l[sp] = j + 1
                    st_r[sp] = r
                    sp += 1
                r = j

        for k in range(l + 1, r + 1):
            idx_val = indices[k]
            key = pts[idx_val, axis]
            m = k
            while m > l and pts[indices[m - 1], axis] > key:
                indices[m] = indices[m - 1]
                m -= 1
            indices[m] = idx_val


@nb.njit(cache=True)
def run_kdtree_knn(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_q: np.ndarray,
    y_q: np.ndarray,
) -> tuple[int, int, float]:
    n_tr = x_tr.shape[0]
    n_q = x_q.shape[0]

    indices = np.arange(n_tr, dtype=np.int32)
    node_pt = np.empty(n_tr, dtype=np.int32)
    node_axis = np.empty(n_tr, dtype=np.int32)
    node_left = np.full(n_tr, -1, dtype=np.int32)
    node_right = np.full(n_tr, -1, dtype=np.int32)

    # Construction iterative exacte du KD-Tree (meme mediane et meme topologie)
    st_lo = np.empty(64, dtype=np.int32)
    st_hi = np.empty(64, dtype=np.int32)
    st_depth = np.empty(64, dtype=np.int32)
    st_parent = np.empty(64, dtype=np.int32)
    st_side = np.empty(64, dtype=np.int8)  # 0=root, 1=left, 2=right

    sp = 1
    st_lo[0] = 0
    st_hi[0] = n_tr - 1
    st_depth[0] = 0
    st_parent[0] = -1
    st_side[0] = 0
    n_nodes = 0

    while sp > 0:
        sp -= 1
        lo = st_lo[sp]
        hi = st_hi[sp]
        depth = st_depth[sp]
        parent = st_parent[sp]
        side = st_side[sp]

        axis = depth % D_DIM
        sort_indices_by_axis(indices, x_tr, lo, hi, axis)
        mid = lo + ((hi - lo) >> 1)

        nid = n_nodes
        n_nodes += 1
        node_pt[nid] = indices[mid]
        node_axis[nid] = axis
        if side == 1:
            node_left[parent] = nid
        elif side == 2:
            node_right[parent] = nid

        if mid + 1 <= hi:
            st_lo[sp] = mid + 1
            st_hi[sp] = hi
            st_depth[sp] = depth + 1
            st_parent[sp] = nid
            st_side[sp] = 2
            sp += 1
        if lo <= mid - 1:
            st_lo[sp] = lo
            st_hi[sp] = mid - 1
            st_depth[sp] = depth + 1
            st_parent[sp] = nid
            st_side[sp] = 1
            sp += 1

    # Requetes 5-NN Branch-and-Bound
    correct = 0
    total_visited = np.int64(0)
    dist_sum = 0.0
    best_d2 = np.empty(K_NEIGHBORS, dtype=np.float64)
    best_idx = np.empty(K_NEIGHBORS, dtype=np.int32)
    qstack = np.empty(128, dtype=np.int32)
    votes = np.empty(N_CLASSES, dtype=np.int32)

    for q in range(n_q):
        for k in range(K_NEIGHBORS):
            best_d2[k] = 1.0e300
            best_idx[k] = -1
        visited = 0
        qsp = 1
        qstack[0] = 0

        while qsp > 0:
            qsp -= 1
            nid = qstack[qsp]
            visited += 1
            p_idx = node_pt[nid]
            d2 = 0.0
            for j in range(D_DIM):
                diff = x_q[q, j] - x_tr[p_idx, j]
                d2 += diff * diff

            if d2 < best_d2[K_NEIGHBORS - 1]:
                pos = K_NEIGHBORS - 1
                while pos > 0 and d2 < best_d2[pos - 1]:
                    best_d2[pos] = best_d2[pos - 1]
                    best_idx[pos] = best_idx[pos - 1]
                    pos -= 1
                best_d2[pos] = d2
                best_idx[pos] = p_idx

            axis = node_axis[nid]
            diff_ax = x_q[q, axis] - x_tr[p_idx, axis]
            if diff_ax <= 0.0:
                near_id = node_left[nid]
                far_id = node_right[nid]
            else:
                near_id = node_right[nid]
                far_id = node_left[nid]

            if far_id >= 0 and (diff_ax * diff_ax) < best_d2[K_NEIGHBORS - 1]:
                qstack[qsp] = far_id
                qsp += 1
            if near_id >= 0:
                qstack[qsp] = near_id
                qsp += 1

        total_visited += visited
        for c in range(N_CLASSES):
            votes[c] = 0
        for k in range(K_NEIGHBORS):
            dist_sum += best_d2[k]
            votes[y_tr[best_idx[k]]] += 1
        best_cls = 0
        best_v = votes[0]
        for c in range(1, N_CLASSES):
            if votes[c] > best_v:
                best_v = votes[c]
                best_cls = c
        if best_cls == y_q[q]:
            correct += 1

    return correct, int(total_visited), dist_sum


def main() -> None:
    x_tr, y_tr, x_q, y_q = generate_spatial_data()
    # Chauffe JIT hors chrono
    _ = run_kdtree_knn(x_tr[:32], y_tr[:32], x_q[:4], y_q[:4])

    t0 = time.perf_counter_ns()
    correct, total_visited, dist_sum = run_kdtree_knn(x_tr, y_tr, x_q, y_q)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    dsum_q = int(dist_sum * 100.0 + 0.5)
    print(f"RESULT|exercise=ex18_ml_kdtree_knn|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={correct}:{total_visited}:{dsum_q}")


if __name__ == "__main__":
    main()
