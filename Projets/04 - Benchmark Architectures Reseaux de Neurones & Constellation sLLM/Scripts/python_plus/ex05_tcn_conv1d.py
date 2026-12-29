"""
EX05 — TCN (Temporal Convolutional Network — Causal Dilated Conv1D) (Python+ : NumPy / Numba).
Stem 1×1 (16->64) + 4 blocs résiduels Conv1D causales dilatées (d=1,2,4,8, K=3, C=64, L=256) + GAP + tête 16 classes.
Inférence B=1 (32 flux) + Batch (4×B16) + Backprop analytique Conv1D + AdamW (4 steps B=8, L=128).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit, prange
import nn_common as C

C_IN = 16
CH = 64
K_SZ = 3
DILATIONS = (1, 2, 4, 8)
N_CLS = 16
L_INF = 256
B1_N = 32
BATCH_B = 16
BATCH_REPS = 4
TRAIN_B = 8
L_TRN = 128
TRAIN_STEPS = 4


@njit(cache=True)
def conv1d_causal_fwd(x: np.ndarray, w: np.ndarray, bias: np.ndarray, dilation: int) -> np.ndarray:
    # x: [B, Cin, L], w: [Cout, Cin, K], bias: [Cout] -> out: [B, Cout, L]
    b, cin, l = x.shape
    cout = w.shape[0]
    out = np.empty((b, cout, l), dtype=np.float32)
    for bi in range(b):
        for co in range(cout):
            bv = bias[co]
            for t in range(l):
                out[bi, co, t] = bv
            for ci in range(cin):
                w0 = w[co, ci, 0]
                w1 = w[co, ci, 1]
                w2 = w[co, ci, 2]
                for t in range(l):
                    acc = w0 * x[bi, ci, t]
                    t1 = t - dilation
                    if t1 >= 0:
                        acc += w1 * x[bi, ci, t1]
                    t2 = t - 2 * dilation
                    if t2 >= 0:
                        acc += w2 * x[bi, ci, t2]
                    out[bi, co, t] += acc
    return out


@njit(cache=True, parallel=True)
def conv1d_causal_fwd_par(x: np.ndarray, w: np.ndarray, bias: np.ndarray, dilation: int) -> np.ndarray:
    b, cin, l = x.shape
    cout = w.shape[0]
    out = np.empty((b, cout, l), dtype=np.float32)
    for bi in prange(b):
        for co in range(cout):
            bv = bias[co]
            for t in range(l):
                out[bi, co, t] = bv
            for ci in range(cin):
                w0 = w[co, ci, 0]
                w1 = w[co, ci, 1]
                w2 = w[co, ci, 2]
                for t in range(l):
                    acc = w0 * x[bi, ci, t]
                    t1 = t - dilation
                    if t1 >= 0:
                        acc += w1 * x[bi, ci, t1]
                    t2 = t - 2 * dilation
                    if t2 >= 0:
                        acc += w2 * x[bi, ci, t2]
                    out[bi, co, t] += acc
    return out


@njit(cache=True)
def conv1d_causal_bwd(
    dy: np.ndarray, x: np.ndarray, w: np.ndarray, dilation: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, cout, l = dy.shape
    cin = x.shape[1]
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros(cout, dtype=np.float32)
    for bi in range(b):
        for co in range(cout):
            sb = np.float32(0.0)
            for t in range(l):
                sb += dy[bi, co, t]
            db[co] += sb
            for ci in range(cin):
                w0 = w[co, ci, 0]
                w1 = w[co, ci, 1]
                w2 = w[co, ci, 2]
                g0 = np.float32(0.0)
                g1 = np.float32(0.0)
                g2 = np.float32(0.0)
                for t in range(l):
                    dyt = dy[bi, co, t]
                    g0 += dyt * x[bi, ci, t]
                    dx[bi, ci, t] += dyt * w0
                    t1 = t - dilation
                    if t1 >= 0:
                        g1 += dyt * x[bi, ci, t1]
                        dx[bi, ci, t1] += dyt * w1
                    t2 = t - 2 * dilation
                    if t2 >= 0:
                        g2 += dyt * x[bi, ci, t2]
                        dx[bi, ci, t2] += dyt * w2
                dw[co, ci, 0] += g0
                dw[co, ci, 1] += g1
                dw[co, ci, 2] += g2
    return dx, dw, db


@njit(cache=True)
def relu_inplace(x: np.ndarray) -> None:
    xf = x.ravel()
    for i in range(xf.size):
        if xf[i] < np.float32(0.0):
            xf[i] = np.float32(0.0)


@njit(cache=True)
def relu_bwd(dy: np.ndarray, pre: np.ndarray) -> np.ndarray:
    out = np.empty_like(dy)
    df = dy.ravel()
    pf = pre.ravel()
    of = out.ravel()
    for i in range(df.size):
        of[i] = df[i] if pf[i] > np.float32(0.0) else np.float32(0.0)
    return out


@njit(cache=True)
def ce_fwd_bwd(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    b, c = logits.shape
    dl = np.empty_like(logits)
    loss = 0.0
    inv_b = np.float32(1.0 / b)
    for i in range(b):
        mx = logits[i, 0]
        for j in range(1, c):
            if logits[i, j] > mx:
                mx = logits[i, j]
        s = np.float32(0.0)
        for j in range(c):
            e = np.float32(np.exp(logits[i, j] - mx))
            dl[i, j] = e
            s += e
        inv_s = np.float32(1.0 / s)
        t = targets[i]
        for j in range(c):
            p = dl[i, j] * inv_s
            if j == t:
                loss -= float(np.log(max(float(p), 1e-12)))
                dl[i, j] = (p - np.float32(1.0)) * inv_b
            else:
                dl[i, j] = p * inv_b
    return loss / b, dl


@njit(cache=True)
def adamw_inplace(w: np.ndarray, g: np.ndarray, m: np.ndarray, v: np.ndarray, lr: np.float32, wd: np.float32, step: int) -> None:
    b1 = np.float32(0.9)
    b2 = np.float32(0.999)
    eps = np.float32(1e-8)
    bc1 = np.float32(1.0 - (0.9 ** step))
    bc2 = np.float32(1.0 - (0.999 ** step))
    step_lr = lr / bc1
    inv_sqrt_bc2 = np.float32(1.0 / np.sqrt(bc2))
    decay = np.float32(1.0) - lr * wd
    wf, gf, mf, vf = w.ravel(), g.ravel(), m.ravel(), v.ravel()
    for i in range(wf.size):
        gi = gf[i]
        mi = b1 * mf[i] + (np.float32(1.0) - b1) * gi
        vi = b2 * vf[i] + (np.float32(1.0) - b2) * gi * gi
        mf[i] = mi
        vf[i] = vi
        wf[i] = wf[i] * decay - step_lr * mi / (np.float32(np.sqrt(vi)) * inv_sqrt_bc2 + eps)


class TCN:
    def __init__(self) -> None:
        self.w_stem = C.init_uniform((CH, C_IN), 0.15, 0x501)
        self.b_stem = C.init_uniform((CH,), 0.02, 0x502)
        self.blocks = []
        for idx, dil in enumerate(DILATIONS):
            base = 0x510 + idx * 16
            self.blocks.append(
                {
                    "dil": dil,
                    "w1": C.init_uniform((CH, CH, K_SZ), 0.08, base + 1),
                    "b1": C.init_uniform((CH,), 0.01, base + 2),
                    "w2": C.init_uniform((CH, CH, K_SZ), 0.08, base + 3),
                    "b2": C.init_uniform((CH,), 0.01, base + 4),
                }
            )
        self.w_cls = C.init_uniform((N_CLS, CH), 0.12, 0x5F0)
        self.b_cls = C.init_uniform((N_CLS,), 0.02, 0x5F1)

    def params(self) -> list[np.ndarray]:
        ps = [self.w_stem, self.b_stem]
        for blk in self.blocks:
            ps.extend([blk["w1"], blk["b1"], blk["w2"], blk["b2"]])
        ps.extend([self.w_cls, self.b_cls])
        return ps

    def forward_infer(self, x: np.ndarray, n_threads: int) -> np.ndarray:
        # x: [B, C_IN, L]
        b, _, l = x.shape
        # Stem 1x1 via GEMM
        h = (self.w_stem @ x.transpose(1, 0, 2).reshape(C_IN, b * l)).reshape(CH, b, l).transpose(1, 0, 2) + self.b_stem[None, :, None]
        h = np.ascontiguousarray(h, dtype=np.float32)
        use_par = n_threads > 1 and b >= 4
        for blk in self.blocks:
            u = conv1d_causal_fwd_par(h, blk["w1"], blk["b1"], blk["dil"]) if use_par else conv1d_causal_fwd(h, blk["w1"], blk["b1"], blk["dil"])
            relu_inplace(u)
            v = conv1d_causal_fwd_par(u, blk["w2"], blk["b2"], blk["dil"]) if use_par else conv1d_causal_fwd(u, blk["w2"], blk["b2"], blk["dil"])
            relu_inplace(v)
            h = h + np.float32(0.5) * v
        pooled = h.mean(axis=2)
        return pooled @ self.w_cls.T + self.b_cls

    def train_step(self, x: np.ndarray, targets: np.ndarray, m_buf, v_buf, step: int, n_threads: int) -> float:
        b, _, l = x.shape
        h = (self.w_stem @ x.transpose(1, 0, 2).reshape(C_IN, b * l)).reshape(CH, b, l).transpose(1, 0, 2) + self.b_stem[None, :, None]
        h = np.ascontiguousarray(h, dtype=np.float32)
        use_par = n_threads > 1 and b >= 4
        caches = []
        for blk in self.blocks:
            h_in = h
            z1 = conv1d_causal_fwd_par(h_in, blk["w1"], blk["b1"], blk["dil"]) if use_par else conv1d_causal_fwd(h_in, blk["w1"], blk["b1"], blk["dil"])
            a1 = z1.copy()
            relu_inplace(a1)
            z2 = conv1d_causal_fwd_par(a1, blk["w2"], blk["b2"], blk["dil"]) if use_par else conv1d_causal_fwd(a1, blk["w2"], blk["b2"], blk["dil"])
            a2 = z2.copy()
            relu_inplace(a2)
            h = h_in + np.float32(0.5) * a2
            caches.append((h_in, z1, a1, z2))

        pooled = h.mean(axis=2)
        logits = pooled @ self.w_cls.T + self.b_cls
        loss, dlogits = ce_fwd_bwd(logits, targets)

        dw_cls = dlogits.T @ pooled
        db_cls = dlogits.sum(axis=0)
        dpooled = dlogits @ self.w_cls
        dh = np.broadcast_to((dpooled * np.float32(1.0 / l))[:, :, None], (b, CH, l)).copy()

        blk_grads = []
        for idx in range(len(self.blocks) - 1, -1, -1):
            blk = self.blocks[idx]
            h_in, z1, a1, z2 = caches[idx]
            da2 = np.float32(0.5) * dh
            dz2 = relu_bwd(da2, z2)
            da1, dw2, db2 = conv1d_causal_bwd(dz2, a1, blk["w2"], blk["dil"])
            dz1 = relu_bwd(da1, z1)
            dh_branch, dw1, db1 = conv1d_causal_bwd(dz1, h_in, blk["w1"], blk["dil"])
            dh = dh + dh_branch
            blk_grads.append((dw1, db1, dw2, db2))
        blk_grads.reverse()

        dh_2d = dh.transpose(1, 0, 2).reshape(CH, b * l)
        x_2d = x.transpose(1, 0, 2).reshape(C_IN, b * l)
        dw_stem = dh_2d @ x_2d.T
        db_stem = dh.sum(axis=(0, 2))

        grads = [dw_stem, db_stem]
        for g1, gb1, g2, gb2 in blk_grads:
            grads.extend([g1, gb1, g2, gb2])
        grads.extend([dw_cls, db_cls])

        lr = np.float32(2e-3)
        wd = np.float32(1e-3)
        for p, g_arr, mb, vb in zip(self.params(), grads, m_buf, v_buf):
            adamw_inplace(p, g_arr, mb, vb, lr, wd, step)
        return loss


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 4, 8), dtype=np.float32)
    w = np.ones((4, 4, 3), dtype=np.float32)
    b = np.zeros(4, dtype=np.float32)
    y = conv1d_causal_fwd(x, w, b, 1)
    _ = conv1d_causal_fwd_par(x, w, b, 1)
    _ = conv1d_causal_bwd(y, x, w, 1)
    relu_inplace(y)
    _ = relu_bwd(y, y)
    _ = ce_fwd_bwd(np.ones((2, 4), dtype=np.float32), np.array([0, 1], dtype=np.int64))
    adamw_inplace(b, b, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), np.float32(1e-3), np.float32(1e-3), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = TCN()
    x_b1 = C.init_uniform((B1_N, C_IN, L_INF), 1.0, 0x701)
    x_batch = C.init_uniform((BATCH_B, C_IN, L_INF), 1.0, 0x702)
    x_train = C.init_uniform((TRAIN_B, C_IN, L_TRN), 1.0, 0x703)
    y_train = np.array([(i * 5 + 1) % N_CLS for i in range(TRAIN_B)], dtype=np.int64)
    m_buf = [np.zeros_like(p) for p in model.params()]
    v_buf = [np.zeros_like(p) for p in model.params()]

    t0 = time.perf_counter_ns()

    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        log1 = model.forward_infer(x_b1[i : i + 1], n_threads)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log1[0])))

    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_B, N_CLS), dtype=np.float32)
    for _ in range(BATCH_REPS):
        logb = model.forward_infer(x_batch, n_threads)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(logb[i])))
    batch_norm = C.l2_norm_f64(logb)

    tt = time.perf_counter_ns()
    loss_init = 0.0
    loss_final = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        loss = model.train_step(x_train, y_train, m_buf, v_buf, step, n_threads)
        if step == 1:
            loss_init = loss
        loss_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, batch_norm)
    throughput = (BATCH_B * BATCH_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex05_tcn_conv1d",
        n_threads,
        elapsed_ms,
        chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms,
        train_ms=train_ms,
        throughput=throughput,
        unit="signals/s",
    )


if __name__ == "__main__":
    main()
