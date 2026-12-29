"""
EX03 — KAN (Kolmogorov-Arnold Network à B-Splines cubiques sur arêtes) (Python+ : NumPy / Numba).
3 couches KAN : 32 -> 32 -> 16 -> 8, B-splines degré 3 sur grille G=8 (M=11 fonctions de base).
Inférence B=1 (64 req) + Batch (8×B64) + Backprop analytique complète (w_base + coeffs splines) + AdamW (6 steps B=32).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit, prange
import nn_common as C

D0, D1, D2, D3 = 32, 32, 16, 8
G = 8
K_DEG = 3
M_BASIS = G + K_DEG  # 11
H_STEP = np.float32(2.0 / G)  # 0.25
T0_KNOT = np.float32(-1.0 - K_DEG * (2.0 / G))  # -1.75

B1_N = 64
BATCH_B = 64
BATCH_REPS = 8
TRAIN_B = 32
TRAIN_STEPS = 6


@njit(cache=True)
def eval_bspline_and_silu(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Évalue pour chaque entrée x[b, d] :
    - silu[b, d], dsilu[b, d]
    - basis[b, d * M_BASIS], dbasis[b, d * M_BASIS] via Cox-de Boor degré 3
    """
    b, d = x.shape
    silu = np.empty((b, d), dtype=np.float32)
    dsilu = np.empty((b, d), dtype=np.float32)
    basis = np.empty((b, d * M_BASIS), dtype=np.float32)
    dbasis = np.empty((b, d * M_BASIS), dtype=np.float32)
    in_range = np.empty((b, d), dtype=np.float32)

    h = H_STEP
    inv_h = np.float32(1.0) / h
    inv_2h = np.float32(0.5) * inv_h
    inv_3h = np.float32(1.0 / 3.0) * inv_h
    t0 = T0_KNOT

    b0 = np.empty(14, dtype=np.float32)
    b1 = np.empty(13, dtype=np.float32)
    b2 = np.empty(12, dtype=np.float32)

    for i in range(b):
        for j in range(d):
            xv = x[i, j]
            sig = np.float32(1.0 / (1.0 + np.exp(-xv)))
            silu[i, j] = xv * sig
            dsilu[i, j] = sig * (np.float32(1.0) + xv * (np.float32(1.0) - sig))

            if xv < np.float32(-1.0):
                xc = np.float32(-1.0)
                in_range[i, j] = np.float32(0.0)
            elif xv >= np.float32(0.999999):
                xc = np.float32(0.999999)
                in_range[i, j] = np.float32(0.0)
            else:
                xc = xv
                in_range[i, j] = np.float32(1.0)

            for m in range(14):
                tm = t0 + np.float32(m) * h
                tm1 = tm + h
                b0[m] = np.float32(1.0) if (xc >= tm and xc < tm1) else np.float32(0.0)
            for m in range(13):
                tm = t0 + np.float32(m) * h
                tm2 = tm + np.float32(2.0) * h
                b1[m] = (xc - tm) * inv_h * b0[m] + (tm2 - xc) * inv_h * b0[m + 1]
            for m in range(12):
                tm = t0 + np.float32(m) * h
                tm3 = tm + np.float32(3.0) * h
                b2[m] = (xc - tm) * inv_2h * b1[m] + (tm3 - xc) * inv_2h * b1[m + 1]

            off = j * M_BASIS
            ir = in_range[i, j]
            for m in range(M_BASIS):
                tm = t0 + np.float32(m) * h
                tm4 = tm + np.float32(4.0) * h
                basis[i, off + m] = (xc - tm) * inv_3h * b2[m] + (tm4 - xc) * inv_3h * b2[m + 1]
                dbasis[i, off + m] = (b2[m] - b2[m + 1]) * inv_h * ir
    return silu, dsilu, basis, dbasis, in_range


@njit(cache=True)
def combine_dx_spline(d_basis: np.ndarray, dbasis: np.ndarray, d_silu: np.ndarray, dsilu: np.ndarray) -> np.ndarray:
    b, d = d_silu.shape
    dx = np.empty((b, d), dtype=np.float32)
    for i in range(b):
        for j in range(d):
            s = d_silu[i, j] * dsilu[i, j]
            off = j * M_BASIS
            for m in range(M_BASIS):
                s += d_basis[i, off + m] * dbasis[i, off + m]
            dx[i, j] = s
    return dx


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


class KANLayer:
    def __init__(self, in_d: int, out_d: int, seed: int) -> None:
        self.in_d = in_d
        self.out_d = out_d
        scale = float(0.45 / np.sqrt(in_d))
        self.w_base = C.init_uniform((out_d, in_d), scale, seed)
        self.coeff = C.init_uniform((out_d, in_d * M_BASIS), scale * 0.5, seed + 1)
        self.bias = C.init_uniform((out_d,), 0.02, seed + 2)
        self.m_wb = np.zeros_like(self.w_base)
        self.v_wb = np.zeros_like(self.w_base)
        self.m_c = np.zeros_like(self.coeff)
        self.v_c = np.zeros_like(self.coeff)
        self.m_b = np.zeros_like(self.bias)
        self.v_b = np.zeros_like(self.bias)

    def forward(self, x: np.ndarray):
        silu, dsilu, basis, dbasis, _ = eval_bspline_and_silu(x)
        y = silu @ self.w_base.T + basis @ self.coeff.T + self.bias
        return y, (silu, dsilu, basis, dbasis)

    def backward_and_step(self, dy: np.ndarray, cache, lr: np.float32, wd: np.float32, step: int) -> np.ndarray:
        silu, dsilu, basis, dbasis = cache
        d_wb = dy.T @ silu
        d_c = dy.T @ basis
        d_b = dy.sum(axis=0)
        d_silu = dy @ self.w_base
        d_basis = dy @ self.coeff
        dx = combine_dx_spline(d_basis, dbasis, d_silu, dsilu)
        adamw_inplace(self.w_base, d_wb, self.m_wb, self.v_wb, lr, wd, step)
        adamw_inplace(self.coeff, d_c, self.m_c, self.v_c, lr, wd, step)
        adamw_inplace(self.bias, d_b, self.m_b, self.v_b, lr, wd, step)
        return dx


class KAN:
    def __init__(self) -> None:
        self.layers = [
            KANLayer(D0, D1, 0x410),
            KANLayer(D1, D2, 0x420),
            KANLayer(D2, D3, 0x430),
        ]

    def forward_infer(self, x: np.ndarray) -> np.ndarray:
        h = x
        for lyr in self.layers:
            h, _ = lyr.forward(h)
        return h

    def train_step(self, x: np.ndarray, target: np.ndarray, step: int) -> float:
        h = x
        caches = []
        for lyr in self.layers:
            h, c = lyr.forward(h)
            caches.append(c)
        diff = h - target
        loss = float(np.mean(diff.astype(np.float64) ** 2))
        dy = (np.float32(2.0 / diff.size)) * diff
        lr = np.float32(5e-3)
        wd = np.float32(1e-3)
        for l in range(len(self.layers) - 1, -1, -1):
            dy = self.layers[l].backward_and_step(dy, caches[l], lr, wd, step)
        return loss


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 4), dtype=np.float32)
    silu, dsilu, basis, dbasis, _ = eval_bspline_and_silu(x)
    _ = combine_dx_spline(basis, dbasis, silu, dsilu)
    w = np.ones(4, dtype=np.float32)
    adamw_inplace(w, w, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), np.float32(1e-3), np.float32(1e-3), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = KAN()
    x_b1 = C.init_uniform((B1_N, D0), 0.9, 0x501)
    x_batch = C.init_uniform((BATCH_B, D0), 0.9, 0x502)
    x_train = C.init_uniform((TRAIN_B, D0), 0.9, 0x503)
    y_target = C.init_uniform((TRAIN_B, D3), 0.5, 0x504)

    t0 = time.perf_counter_ns()

    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        y1 = model.forward_infer(x_b1[i : i + 1])
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(y1[0])))

    tb = time.perf_counter_ns()
    yb = np.empty((BATCH_B, D3), dtype=np.float32)
    for _ in range(BATCH_REPS):
        yb = model.forward_infer(x_batch)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(yb[i])))
    batch_norm = C.l2_norm_f64(yb)

    tt = time.perf_counter_ns()
    loss_init = 0.0
    loss_final = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        loss = model.train_step(x_train, y_target, step)
        if step == 1:
            loss_init = loss
        loss_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, batch_norm)
    throughput = (BATCH_B * BATCH_REPS) / (batch_ms / 1000.0)

    C.print_result(
        "ex03_kan",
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
