"""
EX02 — Autoencodeur Variationnel (VAE) (Python+ : NumPy / Numba).
256 -> 128 (LN+GELU) -> mu/logvar(32) -> Reparam -> 128 (LN+GELU) -> 256.
Inférence streaming B=1 (64 req OOD) + Batch (16×B64) + ELBO Backprop + AdamW (8 steps B=64).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import nn_common as C

IN_DIM = 256
H_DIM = 128
Z_DIM = 32
B1_N = 64
BATCH_B = 64
BATCH_REPS = 16
TRAIN_B = 64
TRAIN_STEPS = 8
BETA = np.float32(0.05)
EPS = np.float32(1e-5)
OOD_THRESH = np.float32(0.35)


@njit(cache=True)
def ln_gelu_fwd(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b, d = x.shape
    xn = np.empty_like(x)
    y = np.empty_like(x)
    out = np.empty_like(x)
    inv_std = np.empty(b, dtype=np.float32)
    inv_d = np.float32(1.0 / d)
    k0 = np.float32(0.7978845608)
    k1 = np.float32(0.044715)
    for i in range(b):
        m = np.float32(0.0)
        for j in range(d):
            m += x[i, j]
        m *= inv_d
        var = np.float32(0.0)
        for j in range(d):
            df = x[i, j] - m
            var += df * df
        r = np.float32(1.0 / np.sqrt(var * inv_d + EPS))
        inv_std[i] = r
        for j in range(d):
            nval = (x[i, j] - m) * r
            xn[i, j] = nval
            yv = nval * gamma[j] + beta[j]
            y[i, j] = yv
            c = k0 * (yv + k1 * yv * yv * yv)
            out[i, j] = np.float32(0.5) * yv * (np.float32(1.0) + np.float32(np.tanh(c)))
    return out, y, xn, inv_std


@njit(cache=True)
def ln_gelu_bwd(
    d_out: np.ndarray, y: np.ndarray, xn: np.ndarray, inv_std: np.ndarray, gamma: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, d = y.shape
    dx = np.empty_like(y)
    dgamma = np.zeros(d, dtype=np.float32)
    dbeta = np.zeros(d, dtype=np.float32)
    inv_d = np.float32(1.0 / d)
    k0 = np.float32(0.7978845608)
    k1 = np.float32(0.044715)
    for i in range(b):
        s_dy = np.float32(0.0)
        s_dy_xn = np.float32(0.0)
        for j in range(d):
            yv = y[i, j]
            c = k0 * (yv + k1 * yv * yv * yv)
            th = np.float32(np.tanh(c))
            sech2 = np.float32(1.0) - th * th
            dc = k0 * (np.float32(1.0) + np.float32(3.0) * k1 * yv * yv)
            dgelu = np.float32(0.5) * (np.float32(1.0) + th) + np.float32(0.5) * yv * sech2 * dc
            dy = d_out[i, j] * dgelu
            dgamma[j] += dy * xn[i, j]
            dbeta[j] += dy
            dxn = dy * gamma[j]
            s_dy += dxn
            s_dy_xn += dxn * xn[i, j]
        r = inv_std[i]
        for j in range(d):
            yv = y[i, j]
            c = k0 * (yv + k1 * yv * yv * yv)
            th = np.float32(np.tanh(c))
            sech2 = np.float32(1.0) - th * th
            dc = k0 * (np.float32(1.0) + np.float32(3.0) * k1 * yv * yv)
            dgelu = np.float32(0.5) * (np.float32(1.0) + th) + np.float32(0.5) * yv * sech2 * dc
            dxn = d_out[i, j] * dgelu * gamma[j]
            dx[i, j] = (dxn - (s_dy + xn[i, j] * s_dy_xn) * inv_d) * r
    return dx, dgamma, dbeta


@njit(cache=True)
def reparam_fwd(mu: np.ndarray, lv_raw: np.ndarray, eps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, z = mu.shape
    lv = np.empty_like(lv_raw)
    std = np.empty_like(lv_raw)
    out = np.empty_like(mu)
    for i in range(b):
        for j in range(z):
            v = lv_raw[i, j]
            if v < np.float32(-6.0):
                v = np.float32(-6.0)
            elif v > np.float32(4.0):
                v = np.float32(4.0)
            lv[i, j] = v
            s = np.float32(np.exp(np.float32(0.5) * v))
            std[i, j] = s
            out[i, j] = mu[i, j] + s * eps[i, j]
    return out, lv, std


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


class VAE:
    def __init__(self) -> None:
        self.w_e1 = C.init_uniform((H_DIM, IN_DIM), 0.10, 0x201)
        self.b_e1 = C.init_uniform((H_DIM,), 0.02, 0x202)
        self.g_e1 = np.ones(H_DIM, dtype=np.float32)
        self.bt_e1 = np.zeros(H_DIM, dtype=np.float32)
        self.w_mu = C.init_uniform((Z_DIM, H_DIM), 0.10, 0x203)
        self.b_mu = C.init_uniform((Z_DIM,), 0.02, 0x204)
        self.w_lv = C.init_uniform((Z_DIM, H_DIM), 0.08, 0x205)
        self.b_lv = np.full(Z_DIM, -0.5, dtype=np.float32)
        self.w_d1 = C.init_uniform((H_DIM, Z_DIM), 0.14, 0x206)
        self.b_d1 = C.init_uniform((H_DIM,), 0.02, 0x207)
        self.g_d1 = np.ones(H_DIM, dtype=np.float32)
        self.bt_d1 = np.zeros(H_DIM, dtype=np.float32)
        self.w_d2 = C.init_uniform((IN_DIM, H_DIM), 0.10, 0x208)
        self.b_d2 = C.init_uniform((IN_DIM,), 0.02, 0x209)

    def params(self) -> list[np.ndarray]:
        return [
            self.w_e1, self.b_e1, self.g_e1, self.bt_e1,
            self.w_mu, self.b_mu, self.w_lv, self.b_lv,
            self.w_d1, self.b_d1, self.g_d1, self.bt_d1,
            self.w_d2, self.b_d2,
        ]

    def forward_infer(self, x: np.ndarray, eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h1 = x @ self.w_e1.T + self.b_e1
        a1, _, _, _ = ln_gelu_fwd(h1, self.g_e1, self.bt_e1)
        mu = a1 @ self.w_mu.T + self.b_mu
        lv_raw = a1 @ self.w_lv.T + self.b_lv
        z, _, _ = reparam_fwd(mu, lv_raw, eps)
        h2 = z @ self.w_d1.T + self.b_d1
        a2, _, _, _ = ln_gelu_fwd(h2, self.g_d1, self.bt_d1)
        x_hat = a2 @ self.w_d2.T + self.b_d2
        return x_hat, mu

    def train_step(
        self, x: np.ndarray, eps: np.ndarray, m_buf: list[np.ndarray], v_buf: list[np.ndarray], step: int
    ) -> float:
        b = x.shape[0]
        h1 = x @ self.w_e1.T + self.b_e1
        a1, y1, xn1, inv1 = ln_gelu_fwd(h1, self.g_e1, self.bt_e1)
        mu = a1 @ self.w_mu.T + self.b_mu
        lv_raw = a1 @ self.w_lv.T + self.b_lv
        z, lv, std = reparam_fwd(mu, lv_raw, eps)
        h2 = z @ self.w_d1.T + self.b_d1
        a2, y2, xn2, inv2 = ln_gelu_fwd(h2, self.g_d1, self.bt_d1)
        x_hat = a2 @ self.w_d2.T + self.b_d2

        diff = x_hat - x
        recon = float(np.mean(diff.astype(np.float64) ** 2))
        exp_lv = np.exp(lv)
        kl = float(-0.5 * np.mean((1.0 + lv - mu * mu - exp_lv).astype(np.float64)))
        elbo = recon + float(BETA) * kl

        dx_hat = (np.float32(2.0 / (b * IN_DIM))) * diff
        dw_d2 = dx_hat.T @ a2
        db_d2 = dx_hat.sum(axis=0)
        da2 = dx_hat @ self.w_d2
        dh2, dg_d1, dbt_d1 = ln_gelu_bwd(da2, y2, xn2, inv2, self.g_d1)
        dw_d1 = dh2.T @ z
        db_d1 = dh2.sum(axis=0)
        dz = dh2 @ self.w_d1

        kl_scale = np.float32(float(BETA) / (b * Z_DIM))
        dmu = dz + kl_scale * mu
        dlv_clamped = dz * (np.float32(0.5) * std * eps) + (np.float32(0.5) * kl_scale) * (exp_lv - np.float32(1.0))
        mask = ((lv_raw > np.float32(-6.0)) & (lv_raw < np.float32(4.0))).astype(np.float32)
        dlv = dlv_clamped * mask

        dw_mu = dmu.T @ a1
        db_mu = dmu.sum(axis=0)
        dw_lv = dlv.T @ a1
        db_lv = dlv.sum(axis=0)
        da1 = dmu @ self.w_mu + dlv @ self.w_lv
        dh1, dg_e1, dbt_e1 = ln_gelu_bwd(da1, y1, xn1, inv1, self.g_e1)
        dw_e1 = dh1.T @ x
        db_e1 = dh1.sum(axis=0)

        grads = [
            dw_e1, db_e1, dg_e1, dbt_e1,
            dw_mu, db_mu, dw_lv, db_lv,
            dw_d1, db_d1, dg_d1, dbt_d1,
            dw_d2, db_d2,
        ]
        lr = np.float32(3e-3)
        wd = np.float32(1e-3)
        for p, g_arr, mb, vb in zip(self.params(), grads, m_buf, v_buf):
            adamw_inplace(p, g_arr, mb, vb, lr, wd, step)
        return elbo


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 4), dtype=np.float32)
    g = np.ones(4, dtype=np.float32)
    b = np.zeros(4, dtype=np.float32)
    out, y, xn, inv = ln_gelu_fwd(x, g, b)
    _ = ln_gelu_bwd(out, y, xn, inv, g)
    _ = reparam_fwd(x, x, x)
    adamw_inplace(g, b, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), np.float32(1e-3), np.float32(1e-3), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = VAE()
    x_b1 = C.init_uniform((B1_N, IN_DIM), 1.0, 0x301)
    eps_b1 = C.init_normal((B1_N, Z_DIM), 1.0, 0x302)
    x_batch = C.init_uniform((BATCH_B, IN_DIM), 1.0, 0x303)
    eps_batch = C.init_normal((BATCH_B, Z_DIM), 1.0, 0x304)
    x_train = C.init_uniform((TRAIN_B, IN_DIM), 1.0, 0x305)
    eps_train = C.init_normal((TRAIN_B, Z_DIM), 1.0, 0x306)
    m_buf = [np.zeros_like(p) for p in model.params()]
    v_buf = [np.zeros_like(p) for p in model.params()]

    t0 = time.perf_counter_ns()

    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        xh, _ = model.forward_infer(x_b1[i : i + 1], eps_b1[i : i + 1])
        diff = xh[0] - x_b1[i]
        mse = float(np.dot(diff, diff)) / IN_DIM
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(1 if mse > float(OOD_THRESH) else 0)

    tb = time.perf_counter_ns()
    xh_b = np.empty_like(x_batch)
    mu_b = np.empty((BATCH_B, Z_DIM), dtype=np.float32)
    for _ in range(BATCH_REPS):
        xh_b, mu_b = model.forward_infer(x_batch, eps_batch)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(np.abs(mu_b[i]))))
    batch_norm = C.l2_norm_f64(xh_b)

    tt = time.perf_counter_ns()
    elbo_init = 0.0
    elbo_final = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        loss = model.train_step(x_train, eps_train, m_buf, v_buf, step)
        if step == 1:
            elbo_init = loss
        elbo_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, elbo_init, elbo_final, batch_norm)
    throughput = (BATCH_B * BATCH_REPS) / (batch_ms / 1000.0)

    C.print_result(
        "ex02_vae",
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
