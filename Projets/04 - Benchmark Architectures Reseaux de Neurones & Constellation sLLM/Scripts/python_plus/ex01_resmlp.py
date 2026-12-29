"""
EX01 — ResMLP / SwiGLU + RMSNorm (Python+ : NumPy / Numba).
4 blocs résiduels SwiGLU (d=256, h=512), RMSNorm, tête 16 classes.
Inférence streaming B=1 (64 req) + Batch (8×B64) + Entraînement Backprop + AdamW (8 steps B=32).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit, prange
import nn_common as C

IN_DIM = 128
D = 256
H = 512
N_BLOCKS = 4
N_CLS = 16
B1_N = 64
BATCH_B = 64
BATCH_REPS = 8
TRAIN_B = 32
TRAIN_STEPS = 8
EPS = np.float32(1e-5)


@njit(cache=True)
def rmsnorm_fwd(x: np.ndarray, gamma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, d = x.shape
    out = np.empty_like(x)
    inv = np.empty(b, dtype=np.float32)
    inv_d = np.float32(1.0 / d)
    for i in range(b):
        ss = np.float32(0.0)
        for j in range(d):
            v = x[i, j]
            ss += v * v
        r = np.float32(1.0 / np.sqrt(ss * inv_d + EPS))
        inv[i] = r
        for j in range(d):
            out[i, j] = x[i, j] * r * gamma[j]
    return out, inv


@njit(cache=True)
def swiglu_fwd(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    b, h = g.shape
    out = np.empty_like(g)
    for i in range(b):
        for j in range(h):
            gv = g[i, j]
            sig = np.float32(1.0 / (1.0 + np.exp(-gv)))
            out[i, j] = (gv * sig) * u[i, j]
    return out


@njit(cache=True)
def swiglu_bwd(d_mid: np.ndarray, g: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, h = g.shape
    dg = np.empty_like(g)
    du = np.empty_like(u)
    for i in range(b):
        for j in range(h):
            dm = d_mid[i, j]
            gv = g[i, j]
            uv = u[i, j]
            sig = np.float32(1.0 / (1.0 + np.exp(-gv)))
            silu = gv * sig
            dsilu = sig * (np.float32(1.0) + gv * (np.float32(1.0) - sig))
            du[i, j] = dm * silu
            dg[i, j] = dm * uv * dsilu
    return dg, du


@njit(cache=True)
def rmsnorm_bwd(
    d_out: np.ndarray, x: np.ndarray, gamma: np.ndarray, inv: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    b, d = x.shape
    dx = np.empty_like(x)
    dgamma = np.zeros(d, dtype=np.float32)
    inv_d = np.float32(1.0 / d)
    for i in range(b):
        r = inv[i]
        dot_val = np.float32(0.0)
        for j in range(d):
            g_dy = d_out[i, j] * gamma[j]
            dot_val += g_dy * x[i, j]
            dgamma[j] += d_out[i, j] * x[i, j] * r
        c = dot_val * r * r * r * inv_d
        for j in range(d):
            dx[i, j] = d_out[i, j] * gamma[j] * r - x[i, j] * c
    return dx, dgamma


@njit(cache=True)
def cross_entropy_fwd_bwd(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    b, c = logits.shape
    dlogits = np.empty_like(logits)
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
            dlogits[i, j] = e
            s += e
        inv_s = np.float32(1.0 / s)
        t = targets[i]
        for j in range(c):
            p = dlogits[i, j] * inv_s
            if j == t:
                loss -= float(np.log(max(float(p), 1e-12)))
                dlogits[i, j] = (p - np.float32(1.0)) * inv_b
            else:
                dlogits[i, j] = p * inv_b
    return loss / b, dlogits


@njit(cache=True)
def adamw_inplace(
    w: np.ndarray, g: np.ndarray, m: np.ndarray, v: np.ndarray, lr: np.float32, wd: np.float32, step: int
) -> None:
    b1 = np.float32(0.9)
    b2 = np.float32(0.999)
    eps = np.float32(1e-8)
    bc1 = np.float32(1.0 - (0.9 ** step))
    bc2 = np.float32(1.0 - (0.999 ** step))
    step_lr = lr / bc1
    inv_sqrt_bc2 = np.float32(1.0 / np.sqrt(bc2))
    decay = np.float32(1.0) - lr * wd
    wf = w.ravel()
    gf = g.ravel()
    mf = m.ravel()
    vf = v.ravel()
    for i in range(wf.size):
        gi = gf[i]
        mi = b1 * mf[i] + (np.float32(1.0) - b1) * gi
        vi = b2 * vf[i] + (np.float32(1.0) - b2) * gi * gi
        mf[i] = mi
        vf[i] = vi
        wf[i] = wf[i] * decay - step_lr * mi / (np.float32(np.sqrt(vi)) * inv_sqrt_bc2 + eps)


class ResMLP:
    def __init__(self) -> None:
        self.w_in = C.init_uniform((D, IN_DIM), 0.12, 0x101)
        self.b_in = C.init_uniform((D,), 0.02, 0x102)
        self.blocks = []
        for l in range(N_BLOCKS):
            base = 0x110 + l * 16
            self.blocks.append(
                {
                    "gamma": np.ones(D, dtype=np.float32),
                    "w_gate": C.init_uniform((H, D), 0.08, base + 1),
                    "w_up": C.init_uniform((H, D), 0.08, base + 2),
                    "w_down": C.init_uniform((D, H), 0.06, base + 3),
                }
            )
        self.gamma_f = np.ones(D, dtype=np.float32)
        self.w_cls = C.init_uniform((N_CLS, D), 0.10, 0x1F0)
        self.b_cls = C.init_uniform((N_CLS,), 0.02, 0x1F1)

    def params(self) -> list[np.ndarray]:
        ps = [self.w_in, self.b_in]
        for blk in self.blocks:
            ps.extend([blk["gamma"], blk["w_gate"], blk["w_up"], blk["w_down"]])
        ps.extend([self.gamma_f, self.w_cls, self.b_cls])
        return ps

    def forward_infer(self, x: np.ndarray) -> np.ndarray:
        h = x @ self.w_in.T + self.b_in
        for blk in self.blocks:
            u, _ = rmsnorm_fwd(h, blk["gamma"])
            g = u @ blk["w_gate"].T
            v = u @ blk["w_up"].T
            mid = swiglu_fwd(g, v)
            h = h + mid @ blk["w_down"].T
        hf, _ = rmsnorm_fwd(h, self.gamma_f)
        return hf @ self.w_cls.T + self.b_cls

    def train_step(
        self, x: np.ndarray, targets: np.ndarray, m_buf: list[np.ndarray], v_buf: list[np.ndarray], step: int
    ) -> float:
        h0 = x @ self.w_in.T + self.b_in
        h = h0
        caches = []
        for blk in self.blocks:
            h_in = h
            u, inv = rmsnorm_fwd(h_in, blk["gamma"])
            g = u @ blk["w_gate"].T
            v = u @ blk["w_up"].T
            mid = swiglu_fwd(g, v)
            h = h_in + mid @ blk["w_down"].T
            caches.append((h_in, u, inv, g, v, mid))
        hf, inv_f = rmsnorm_fwd(h, self.gamma_f)
        logits = hf @ self.w_cls.T + self.b_cls

        loss, dlogits = cross_entropy_fwd_bwd(logits, targets)
        grads: list[np.ndarray] = []

        dw_cls = dlogits.T @ hf
        db_cls = dlogits.sum(axis=0)
        dhf = dlogits @ self.w_cls
        dh, dgamma_f = rmsnorm_bwd(dhf, h, self.gamma_f, inv_f)

        blk_grads = []
        for l in range(N_BLOCKS - 1, -1, -1):
            blk = self.blocks[l]
            h_in, u, inv, g, v, mid = caches[l]
            dw_down = dh.T @ mid
            dmid = dh @ blk["w_down"]
            dg, dv = swiglu_bwd(dmid, g, v)
            dw_gate = dg.T @ u
            dw_up = dv.T @ u
            du = dg @ blk["w_gate"] + dv @ blk["w_up"]
            dh_norm, dgamma = rmsnorm_bwd(du, h_in, blk["gamma"], inv)
            dh = dh + dh_norm
            blk_grads.append((dgamma, dw_gate, dw_up, dw_down))
        blk_grads.reverse()

        dw_in = dh.T @ x
        db_in = dh.sum(axis=0)

        grads.extend([dw_in, db_in])
        for dg_b, dwg, dwu, dwd in blk_grads:
            grads.extend([dg_b, dwg, dwu, dwd])
        grads.extend([dgamma_f, dw_cls, db_cls])

        lr = np.float32(2e-3)
        wd = np.float32(1e-2)
        for p, g_arr, mb, vb in zip(self.params(), grads, m_buf, v_buf):
            adamw_inplace(p, g_arr, mb, vb, lr, wd, step)
        return loss


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 4), dtype=np.float32)
    g = np.ones(4, dtype=np.float32)
    u, inv = rmsnorm_fwd(x, g)
    _ = rmsnorm_bwd(u, x, g, inv)
    s = swiglu_fwd(x, x)
    _ = swiglu_bwd(s, x, x)
    _ = cross_entropy_fwd_bwd(x, np.array([0, 1], dtype=np.int64))
    w = np.ones(4, dtype=np.float32)
    m = np.zeros(4, dtype=np.float32)
    v = np.zeros(4, dtype=np.float32)
    adamw_inplace(w, g, m, v, np.float32(1e-3), np.float32(1e-2), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = ResMLP()
    x_b1 = C.init_uniform((B1_N, IN_DIM), 1.0, 0x201)
    x_batch = C.init_uniform((BATCH_B, IN_DIM), 1.0, 0x202)
    x_train = C.init_uniform((TRAIN_B, IN_DIM), 1.0, 0x203)
    y_train = np.array([(i * 7 + 3) % N_CLS for i in range(TRAIN_B)], dtype=np.int64)
    m_buf = [np.zeros_like(p) for p in model.params()]
    v_buf = [np.zeros_like(p) for p in model.params()]

    t0 = time.perf_counter_ns()

    # Phase 1 : Streaming B=1
    b1_lat_us: list[float] = []
    exact_classes: list[int] = []
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        logits = model.forward_infer(x_b1[i : i + 1])
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_classes.append(int(np.argmax(logits[0])))

    # Phase 2 : Inférence Batch
    tb = time.perf_counter_ns()
    logits_b = np.empty((BATCH_B, N_CLS), dtype=np.float32)
    for _ in range(BATCH_REPS):
        logits_b = model.forward_infer(x_batch)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_classes.append(int(np.argmax(logits_b[i])))
    batch_norm = C.l2_norm_f64(logits_b)

    # Phase 3 : Entraînement Backprop + AdamW
    tt = time.perf_counter_ns()
    loss_init = 0.0
    loss_final = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        loss = model.train_step(x_train, y_train, m_buf, v_buf, step)
        if step == 1:
            loss_init = loss
        loss_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_classes):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, batch_norm)
    throughput = (BATCH_B * BATCH_REPS) / (batch_ms / 1000.0)

    C.print_result(
        "ex01_resmlp",
        n_threads,
        elapsed_ms,
        chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms,
        train_ms=train_ms,
        throughput=throughput,
        unit="samples/s",
    )


if __name__ == "__main__":
    main()
