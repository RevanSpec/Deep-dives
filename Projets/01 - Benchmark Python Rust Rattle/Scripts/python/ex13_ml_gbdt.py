#!/usr/bin/env python3
"""EX13 - Machine Learning : Gradient Boosted Decision Trees (Histogram-GBDT, 40 arbres prof 4) - Python."""

import time

N_SAMPLES = 2500
N_FEATURES = 12
N_BINS = 32
N_TREES = 40
MAX_DEPTH = 4
MIN_SAMPLES = 8
LR = 0.15
REG_LAMBDA = 1.0
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def quantize_bin(val: float) -> int:
    b = int((val + 2.0) * 8.0)
    if b < 0:
        return 0
    if b >= N_BINS:
        return N_BINS - 1
    return b


def generate_tabular(n: int, f: int) -> tuple[list[int], list[float]]:
    state = 0x474244545F584742
    xb = [0] * (n * f)
    y = [0.0] * n

    for i in range(n):
        row = i * f
        vals = [0.0] * f
        for j in range(f):
            state ^= state >> 12
            state = (state ^ (state << 25)) & MASK64
            state ^= state >> 27
            r = (state * MULT) & MASK64
            v = ((r >> 11) * SCALE) * 4.0 - 2.0
            vals[j] = v
            xb[row + j] = quantize_bin(v)

        state ^= state >> 12
        state = (state ^ (state << 25)) & MASK64
        state ^= state >> 27
        rn = (state * MULT) & MASK64
        noise = ((rn >> 11) * SCALE) * 0.4 - 0.2

        step_term = 2.5 if vals[2] > 0.2 else -2.0
        interaction = 1.8 if (vals[5] * vals[6] > 0.0) else -1.2
        y[i] = 3.0 * vals[0] * vals[1] + step_term - 1.5 * vals[3] * vals[3] + 0.8 * vals[4] + interaction + noise

    return xb, y


def build_tree(
    xb: list[int],
    grad: list[float],
    samples: list[int],
    depth: int,
    f_count: int,
    nodes_feat: list[int],
    nodes_thr: list[int],
    nodes_left: list[int],
    nodes_right: list[int],
    nodes_val: list[float],
) -> tuple[int, int]:
    cnt = len(samples)
    g_sum = 0.0
    for idx in samples:
        g_sum += grad[idx]

    node_id = len(nodes_feat)
    nodes_feat.append(-1)
    nodes_thr.append(0)
    nodes_left.append(-1)
    nodes_right.append(-1)
    nodes_val.append(-g_sum / (cnt + REG_LAMBDA))

    if depth >= MAX_DEPTH or cnt < 2 * MIN_SAMPLES:
        return node_id, 0

    parent_score = (g_sum * g_sum) / (cnt + REG_LAMBDA)
    best_gain = 1.0e-9
    best_feat = -1
    best_bin = 0

    for feat in range(f_count):
        hist_g = [0.0] * N_BINS
        hist_c = [0] * N_BINS
        for idx in samples:
            b = xb[idx * f_count + feat]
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
        return node_id, 0

    left_samples: list[int] = []
    right_samples: list[int] = []
    for idx in samples:
        if xb[idx * f_count + best_feat] <= best_bin:
            left_samples.append(idx)
        else:
            right_samples.append(idx)

    l_id, l_splits = build_tree(
        xb, grad, left_samples, depth + 1, f_count, nodes_feat, nodes_thr, nodes_left, nodes_right, nodes_val
    )
    r_id, r_splits = build_tree(
        xb, grad, right_samples, depth + 1, f_count, nodes_feat, nodes_thr, nodes_left, nodes_right, nodes_val
    )
    nodes_feat[node_id] = best_feat
    nodes_thr[node_id] = best_bin
    nodes_left[node_id] = l_id
    nodes_right[node_id] = r_id
    return node_id, 1 + l_splits + r_splits


def train_gbdt(xb: list[int], y: list[float], n: int, f_count: int) -> tuple[int, float, float]:
    mean_y = sum(y) / n
    pred = [mean_y] * n
    init_mse = sum((pred[i] - y[i]) ** 2 for i in range(n)) / n

    grad = [0.0] * n
    all_indices = list(range(n))
    total_splits = 0

    for _ in range(N_TREES):
        for i in range(n):
            grad[i] = pred[i] - y[i]

        nodes_feat: list[int] = []
        nodes_thr: list[int] = []
        nodes_left: list[int] = []
        nodes_right: list[int] = []
        nodes_val: list[float] = []

        root, splits = build_tree(
            xb, grad, all_indices, 0, f_count, nodes_feat, nodes_thr, nodes_left, nodes_right, nodes_val
        )
        total_splits += splits

        for i in range(n):
            row = i * f_count
            curr = root
            while nodes_feat[curr] >= 0:
                if xb[row + nodes_feat[curr]] <= nodes_thr[curr]:
                    curr = nodes_left[curr]
                else:
                    curr = nodes_right[curr]
            pred[i] += LR * nodes_val[curr]

    final_mse = sum((pred[i] - y[i]) ** 2 for i in range(n)) / n
    return total_splits, init_mse, final_mse


def main() -> None:
    xb, y = generate_tabular(N_SAMPLES, N_FEATURES)
    t0 = time.perf_counter_ns()
    splits, init_mse, final_mse = train_gbdt(xb, y, N_SAMPLES, N_FEATURES)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    imse_q = int(init_mse * 10_000.0 + 0.5)
    fmse_q = int(final_mse * 10_000.0 + 0.5)
    print(f"RESULT|exercise=ex13_ml_gbdt|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={splits}:{imse_q}:{fmse_q}")


if __name__ == "__main__":
    main()
