#!/usr/bin/env python3
"""EX13 - Machine Learning : Gradient Boosted Decision Trees (Histogram-GBDT, 40 arbres prof 4) - Python+ (Numba @njit)."""

import time

import numba as nb
import numpy as np

N_SAMPLES = 2500
N_FEATURES = 12
N_BINS = 32
N_TREES = 40
MAX_DEPTH = 4
MIN_SAMPLES = 8
LR = 0.15
REG_LAMBDA = 1.0


@nb.njit(cache=True)
def generate_tabular(n: int, f: int) -> tuple[np.ndarray, np.ndarray]:
    state = np.uint64(0x474244545F584742)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    xb = np.empty((n, f), dtype=np.uint8)
    y = np.empty(n, dtype=np.float64)
    vals = np.empty(f, dtype=np.float64)

    for i in range(n):
        for j in range(f):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            r = state * mult
            v = (np.float64(r >> s11) * scale) * 4.0 - 2.0
            vals[j] = v
            b = int((v + 2.0) * 8.0)
            if b < 0:
                b = 0
            elif b >= N_BINS:
                b = N_BINS - 1
            xb[i, j] = np.uint8(b)

        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        rn = state * mult
        noise = (np.float64(rn >> s11) * scale) * 0.4 - 0.2

        step_term = 2.5 if vals[2] > 0.2 else -2.0
        interaction = 1.8 if (vals[5] * vals[6] > 0.0) else -1.2
        y[i] = 3.0 * vals[0] * vals[1] + step_term - 1.5 * vals[3] * vals[3] + 0.8 * vals[4] + interaction + noise

    return xb, y


@nb.njit(cache=True)
def train_gbdt(xb: np.ndarray, y: np.ndarray, n_trees: int) -> tuple[int, float, float]:
    n = xb.shape[0]
    f_count = xb.shape[1]

    sum_y = 0.0
    for i in range(n):
        sum_y += y[i]
    mean_y = sum_y / n

    pred = np.full(n, mean_y, dtype=np.float64)
    init_mse_sum = 0.0
    for i in range(n):
        d = pred[i] - y[i]
        init_mse_sum += d * d
    init_mse = init_mse_sum / n

    grad = np.empty(n, dtype=np.float64)
    max_nodes = (1 << (MAX_DEPTH + 1)) - 1
    nodes_feat = np.empty(max_nodes, dtype=np.int32)
    nodes_thr = np.empty(max_nodes, dtype=np.int32)
    nodes_left = np.empty(max_nodes, dtype=np.int32)
    nodes_right = np.empty(max_nodes, dtype=np.int32)
    nodes_val = np.empty(max_nodes, dtype=np.float64)

    # Tampons d'indices par profondeur pour partition stable sans aucune allocation
    idx_buf = np.empty((MAX_DEPTH + 1, n), dtype=np.int32)
    hist_g = np.empty(N_BINS, dtype=np.float64)
    hist_c = np.empty(N_BINS, dtype=np.int32)

    st_nid = np.empty(max_nodes, dtype=np.int32)
    st_start = np.empty(max_nodes, dtype=np.int32)
    st_end = np.empty(max_nodes, dtype=np.int32)
    st_depth = np.empty(max_nodes, dtype=np.int32)

    total_splits = 0

    for _ in range(n_trees):
        for i in range(n):
            grad[i] = pred[i] - y[i]
            idx_buf[0, i] = i

        n_nodes = 1
        nodes_feat[0] = -1
        nodes_thr[0] = 0
        nodes_left[0] = -1
        nodes_right[0] = -1

        sp = 1
        st_nid[0] = 0
        st_start[0] = 0
        st_end[0] = n
        st_depth[0] = 0

        while sp > 0:
            sp -= 1
            nid = st_nid[sp]
            s_start = st_start[sp]
            s_end = st_end[sp]
            depth = st_depth[sp]
            cnt = s_end - s_start

            g_sum = 0.0
            for p in range(s_start, s_end):
                g_sum += grad[idx_buf[depth, p]]
            nodes_val[nid] = -g_sum / (cnt + REG_LAMBDA)

            if depth >= MAX_DEPTH or cnt < 2 * MIN_SAMPLES:
                continue

            parent_score = (g_sum * g_sum) / (cnt + REG_LAMBDA)
            best_gain = 1.0e-9
            best_feat = -1
            best_bin = 0

            for feat in range(f_count):
                for b in range(N_BINS):
                    hist_g[b] = 0.0
                    hist_c[b] = 0
                for p in range(s_start, s_end):
                    idx = idx_buf[depth, p]
                    b = xb[idx, feat]
                    hist_g[b] += grad[idx]
                    hist_c[b] += 1

                gl = 0.0
                cl = 0
                for b in range(N_BINS - 1):
                    gl += hist_g[b]
                    cl += hist_c[b]
                    cr = cnt - cl
                    if cl < MIN_SAMPLES or cr < MIN_SAMPLES:
                        continue
                    gr = g_sum - gl
                    gain = (gl * gl) / (cl + REG_LAMBDA) + (gr * gr) / (cr + REG_LAMBDA) - parent_score
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = feat
                        best_bin = b

            if best_feat < 0:
                continue

            total_splits += 1
            # Partition stable dans idx_buf[depth + 1]
            next_d = depth + 1
            l_cnt = 0
            for p in range(s_start, s_end):
                idx = idx_buf[depth, p]
                if xb[idx, best_feat] <= best_bin:
                    idx_buf[next_d, s_start + l_cnt] = idx
                    l_cnt += 1
            r_pos = s_start + l_cnt
            for p in range(s_start, s_end):
                idx = idx_buf[depth, p]
                if xb[idx, best_feat] > best_bin:
                    idx_buf[next_d, r_pos] = idx
                    r_pos += 1

            l_id = n_nodes
            r_id = n_nodes + 1
            n_nodes += 2
            nodes_feat[l_id] = -1
            nodes_thr[l_id] = 0
            nodes_left[l_id] = -1
            nodes_right[l_id] = -1
            nodes_feat[r_id] = -1
            nodes_thr[r_id] = 0
            nodes_left[r_id] = -1
            nodes_right[r_id] = -1

            nodes_feat[nid] = best_feat
            nodes_thr[nid] = best_bin
            nodes_left[nid] = l_id
            nodes_right[nid] = r_id

            st_nid[sp] = r_id
            st_start[sp] = s_start + l_cnt
            st_end[sp] = s_end
            st_depth[sp] = next_d
            sp += 1

            st_nid[sp] = l_id
            st_start[sp] = s_start
            st_end[sp] = s_start + l_cnt
            st_depth[sp] = next_d
            sp += 1

        for i in range(n):
            curr = 0
            while nodes_feat[curr] >= 0:
                if xb[i, nodes_feat[curr]] <= nodes_thr[curr]:
                    curr = nodes_left[curr]
                else:
                    curr = nodes_right[curr]
            pred[i] += LR * nodes_val[curr]

    final_mse_sum = 0.0
    for i in range(n):
        d = pred[i] - y[i]
        final_mse_sum += d * d
    final_mse = final_mse_sum / n
    return total_splits, init_mse, final_mse


def main() -> None:
    xb, y = generate_tabular(N_SAMPLES, N_FEATURES)
    # Chauffe JIT hors chrono
    _ = train_gbdt(xb[:64], y[:64], 1)

    t0 = time.perf_counter_ns()
    splits, init_mse, final_mse = train_gbdt(xb, y, N_TREES)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    imse_q = int(init_mse * 10_000.0 + 0.5)
    fmse_q = int(final_mse * 10_000.0 + 0.5)
    print(f"RESULT|exercise=ex13_ml_gbdt|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={splits}:{imse_q}:{fmse_q}")


if __name__ == "__main__":
    main()
