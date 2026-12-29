"""
EX21 — Diffusion / Flow Matching Latent (Rectified Flow + Heun ODE 20 pas + Train AdamW) (Python+).
D=256, H=512, T_DIM=32, 20 pas Heun ODE (t: 0->1).
Streaming 32×B=1 + Batch B=32 (2 reps) + 6 steps Flow-Matching MSE Backprop + AdamW.
"""

from __future__ import annotations

import math
import time
import numpy as np
from numba import njit
import nn_common as C

D = 256
H = 512
T_DIM = 32
STEPS = 20
B1_N = 32
BATCH = 32
BATCH_REPS = 2
TRAIN_STEPS = 6


def make_time_emb(t: float) -> np.ndarray:
    te = np.empty(T_DIM, dtype=np.float32)
    half = T_DIM // 2
    ln1000 = math.log(1000.0)
    for k in range(half):
        freq = math.exp(-ln1000 * float(k) / float(half))
        ang = t * 6.283185307179586 * freq
        te[k] = np.float32(math.sin(ang))
        te[half + k] = np.float32(math.cos(ang))
    return te


@njit(cache=True)
def silu_fwd(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sig = np.empty_like(x)
    out = np.empty_like(x)
    flat_x = x.ravel()
    flat_s = sig.ravel()
    flat_o = out.ravel()
    for i in range(flat_x.size):
        v = flat_x[i]
        s = np.float32(1.0 / (1.0 + math.exp(-float(v))))
        flat_s[i] = s
        flat_o[i] = v * s
    return out, sig


@njit(cache=True)
def silu_bwd(dout: np.ndarray, x: np.ndarray, sig: np.ndarray) -> np.ndarray:
    dx = np.empty_like(x)
    fd = dout.ravel()
    fx = x.ravel()
    fs = sig.ravel()
    fo = dx.ravel()
    for i in range(fx.size):
        s = fs[i]
        fo[i] = fd[i] * (s + fx[i] * s * (np.float32(1.0) - s))
    return dx


@njit(cache=True)
def adamw_inplace(w: np.ndarray, g: np.ndarray, m: np.ndarray, v: np.ndarray, lr: np.float32, wd: np.float32, step: int) -> None:
    b1 = np.float32(0.9)
    b2 = np.float32(0.999)
    eps = np.float32(1e-8)
    bc1 = np.float32(1.0 - 0.9 ** step)
    bc2 = np.float32(1.0 - 0.999 ** step)
    step_lr = lr / bc1
    inv_sqrt_bc2 = np.float32(1.0 / math.sqrt(float(bc2)))
    decay = np.float32(1.0) - lr * wd
    fw = w.ravel()
    fg = g.ravel()
    fm = m.ravel()
    fv = v.ravel()
    for i in range(fw.size):
        gi = fg[i]
        mi = b1 * fm[i] + (np.float32(1.0) - b1) * gi
        vi = b2 * fv[i] + (np.float32(1.0) - b2) * gi * gi
        fm[i] = mi
        fv[i] = vi
        fw[i] = fw[i] * decay - step_lr * mi / (np.float32(math.sqrt(float(vi))) * inv_sqrt_bc2 + eps)


@njit(cache=True)
def v_field_1d(
    z: np.ndarray,
    te: np.ndarray,
    wt: np.ndarray, bt: np.ndarray,
    w1: np.ndarray, b1: np.ndarray,
    w2: np.ndarray, b2: np.ndarray,
    w3: np.ndarray, b3: np.ndarray,
    w4: np.ndarray, b4: np.ndarray,
    out: np.ndarray,
) -> None:
    c = np.empty(D, dtype=np.float32)
    for r in range(D):
        acc = bt[r]
        for k in range(T_DIM):
            acc += wt[r, k] * te[k]
        c[r] = np.float32(float(acc) / (1.0 + math.exp(-float(acc))))

    u0 = np.empty(D, dtype=np.float32)
    for i in range(D):
        u0[i] = z[i] + c[i]

    h1 = np.empty(H, dtype=np.float32)
    for r in range(H):
        acc = b1[r]
        for k in range(D):
            acc += w1[r, k] * u0[k]
        h1[r] = np.float32(float(acc) / (1.0 + math.exp(-float(acc))))

    u1 = np.empty(D, dtype=np.float32)
    for r in range(D):
        acc = b2[r]
        for k in range(H):
            acc += w2[r, k] * h1[k]
        u1[r] = u0[r] + acc + c[r]

    h2 = np.empty(H, dtype=np.float32)
    for r in range(H):
        acc = b3[r]
        for k in range(D):
            acc += w3[r, k] * u1[k]
        h2[r] = np.float32(float(acc) / (1.0 + math.exp(-float(acc))))

    for r in range(D):
        acc = b4[r]
        for k in range(H):
            acc += w4[r, k] * h2[k]
        out[r] = acc


@njit(cache=True)
def heun_sample_1d(
    z0: np.ndarray,
    te_table: np.ndarray,
    wt: np.ndarray, bt: np.ndarray,
    w1: np.ndarray, b1: np.ndarray,
    w2: np.ndarray, b2: np.ndarray,
    w3: np.ndarray, b3: np.ndarray,
    w4: np.ndarray, b4: np.ndarray,
) -> np.ndarray:
    dt = np.float32(1.0 / STEPS)
    half_dt = np.float32(0.5 / STEPS)
    z = z0.copy()
    v0 = np.empty(D, dtype=np.float32)
    z_pred = np.empty(D, dtype=np.float32)
    v1 = np.empty(D, dtype=np.float32)
    for s in range(STEPS):
        v_field_1d(z, te_table[s], wt, bt, w1, b1, w2, b2, w3, b3, w4, b4, v0)
        for i in range(D):
            z_pred[i] = z[i] + dt * v0[i]
        v_field_1d(z_pred, te_table[s + 1], wt, bt, w1, b1, w2, b2, w3, b3, w4, b4, v1)
        for i in range(D):
            z[i] = z[i] + half_dt * (v0[i] + v1[i])
    return z


class FlowModel:
    def __init__(self) -> None:
        self.wt = C.init_uniform((D, T_DIM), 0.15, 0x2110)
        self.bt = np.zeros(D, dtype=np.float32)
        self.w1 = C.init_uniform((H, D), 0.06, 0x2111)
        self.b1 = np.zeros(H, dtype=np.float32)
        self.w2 = C.init_uniform((D, H), 0.04, 0x2112)
        self.b2 = np.zeros(D, dtype=np.float32)
        self.w3 = C.init_uniform((H, D), 0.06, 0x2113)
        self.b3 = np.zeros(H, dtype=np.float32)
        self.w4 = C.init_uniform((D, H), 0.04, 0x2114)
        self.b4 = np.zeros(D, dtype=np.float32)

    def params(self) -> list[np.ndarray]:
        return [self.wt, self.bt, self.w1, self.b1, self.w2, self.b2, self.w3, self.b3, self.w4, self.b4]

    def forward_batch(self, z: np.ndarray, te: np.ndarray):
        ct_pre = te @ self.wt.T + self.bt
        c, sig_c = silu_fwd(ct_pre)
        u0 = z + c[None, :]
        a1 = u0 @ self.w1.T + self.b1
        h1, sig_1 = silu_fwd(a1)
        u1 = u0 + (h1 @ self.w2.T + self.b2) + c[None, :]
        a2 = u1 @ self.w3.T + self.b3
        h2, sig_2 = silu_fwd(a2)
        v = h2 @ self.w4.T + self.b4
        return v, (ct_pre, sig_c, u0, a1, h1, sig_1, u1, a2, h2, sig_2)

    def heun_batch(self, z0: np.ndarray, te_table: np.ndarray) -> np.ndarray:
        dt = np.float32(1.0 / STEPS)
        half_dt = np.float32(0.5 / STEPS)
        z = z0.copy()
        for s in range(STEPS):
            v0, _ = self.forward_batch(z, te_table[s])
            z_pred = z + dt * v0
            v1, _ = self.forward_batch(z_pred, te_table[s + 1])
            z = z + half_dt * (v0 + v1)
        return z

    def train_step(self, x0: np.ndarray, x1: np.ndarray, te: np.ndarray, t_val: float, m_buf, v_buf, step: int) -> float:
        tf = np.float32(t_val)
        z_t = (np.float32(1.0) - tf) * x0 + tf * x1
        u_tgt = x1 - x0
        v_pred, cache = self.forward_batch(z_t, te)
        ct_pre, sig_c, u0, a1, h1, sig_1, u1, a2, h2, sig_2 = cache

        diff = v_pred - u_tgt
        loss = float(np.mean(diff.astype(np.float64) ** 2))
        dv = diff * np.float32(2.0 / float(diff.size))

        dw4 = dv.T @ h2
        db4 = dv.sum(axis=0)
        dh2 = dv @ self.w4
        da2 = silu_bwd(dh2, a2, sig_2)
        dw3 = da2.T @ u1
        db3 = da2.sum(axis=0)
        du1 = da2 @ self.w3

        dw2 = du1.T @ h1
        db2 = du1.sum(axis=0)
        dh1 = du1 @ self.w2
        da1 = silu_bwd(dh1, a1, sig_1)
        dw1 = da1.T @ u0
        db1 = da1.sum(axis=0)
        du0 = du1 + (da1 @ self.w1)

        dc = du0.sum(axis=0) + du1.sum(axis=0)
        dct_pre = silu_bwd(dc, ct_pre, sig_c)
        dwt = np.outer(dct_pre, te).astype(np.float32)
        dbt = dct_pre

        grads = [dwt, dbt, dw1, db1, dw2, db2, dw3, db3, dw4, db4]
        lr, wd = np.float32(3e-3), np.float32(1e-4)
        for p, g, mb, vb in zip(self.params(), grads, m_buf, v_buf):
            adamw_inplace(p, g, mb, vb, lr, wd, step)
        return loss


def warmup() -> None:
    C.warmup_common()
    mdl = FlowModel()
    te_tab = np.stack([make_time_emb(s / float(STEPS)) for s in range(STEPS + 1)])
    _ = heun_sample_1d(np.zeros(D, dtype=np.float32), te_tab, mdl.wt, mdl.bt, mdl.w1, mdl.b1, mdl.w2, mdl.b2, mdl.w3, mdl.b3, mdl.w4, mdl.b4)
    a = np.ones((2, 4), dtype=np.float32)
    _, s = silu_fwd(a)
    _ = silu_bwd(a, a, s)
    b = np.zeros(4, dtype=np.float32)
    adamw_inplace(b, b, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), np.float32(1e-3), np.float32(1e-4), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    mdl = FlowModel()
    te_tab = np.stack([make_time_emb(s / float(STEPS)) for s in range(STEPS + 1)])
    z_b1 = C.init_normal((B1_N, D), 0.8, 0x2101)
    z_batch = C.init_normal((BATCH, D), 0.8, 0x2102)
    x1_tr = C.init_normal((BATCH, D), 0.8, 0x2103)
    x0_tr = C.init_normal((BATCH, D), 0.8, 0x2104)
    m_buf = [np.zeros_like(p) for p in mdl.params()]
    v_buf = [np.zeros_like(p) for p in mdl.params()]

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        zf = heun_sample_1d(z_b1[i], te_tab, mdl.wt, mdl.bt, mdl.w1, mdl.b1, mdl.w2, mdl.b2, mdl.w3, mdl.b3, mdl.w4, mdl.b4)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(zf[:16])))

    tb = time.perf_counter_ns()
    zb_out = np.empty((BATCH, D), dtype=np.float32)
    for _ in range(BATCH_REPS):
        zb_out = mdl.heun_batch(z_batch, te_tab)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH):
        exact_vals.append(int(np.argmax(zb_out[i, :16])))
    batch_norm = C.l2_norm_f64(zb_out)

    tt = time.perf_counter_ns()
    loss_init = 0.0
    loss_final = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        tv = float(step) / 7.0
        te_s = make_time_emb(tv)
        loss = mdl.train_step(x0_tr, x1_tr, te_s, tv, m_buf, v_buf, step)
        if step == 1:
            loss_init = loss
        loss_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, batch_norm)
    inf_s = max(1e-6, (elapsed_ms - train_ms) / 1000.0)
    throughput = ((B1_N + BATCH * BATCH_REPS) * STEPS) / inf_s
    C.print_result(
        "ex21_flow_matching", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=train_ms, throughput=throughput, unit="ode-steps/s",
    )


if __name__ == "__main__":
    main()
