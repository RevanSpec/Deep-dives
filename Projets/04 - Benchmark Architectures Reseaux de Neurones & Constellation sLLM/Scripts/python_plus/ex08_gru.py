"""
EX08 — GRU 2 Couches + Streaming O(1) + BPTT + AdamW (Python+ : NumPy / Numba).
2 couches GRU (IN=64 -> H=192 -> H=192) + tête 16 classes.
Inférence B=1 (32 séq × L=64) + Batch (4× B16×L64) + BPTT complet + AdamW (4 steps B=8, L=32).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import nn_common as C

IN_D = 64
H = 192
N_CLS = 16
L_INF = 64
B1_N = 32
BATCH_B = 16
BATCH_REPS = 4
TRAIN_B = 8
L_TRN = 32
TRAIN_STEPS = 4


@njit(cache=True)
def gru_gates_fwd(gx: np.ndarray, gh: np.ndarray, h_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b, h = h_prev.shape
    r = np.empty((b, h), dtype=np.float32)
    z = np.empty((b, h), dtype=np.float32)
    n = np.empty((b, h), dtype=np.float32)
    nh = np.empty((b, h), dtype=np.float32)
    h_new = np.empty((b, h), dtype=np.float32)
    for i in range(b):
        for j in range(h):
            rv = np.float32(1.0 / (1.0 + np.exp(-(gx[i, j] + gh[i, j]))))
            zv = np.float32(1.0 / (1.0 + np.exp(-(gx[i, h + j] + gh[i, h + j]))))
            nhv = gh[i, 2 * h + j]
            nv = np.float32(np.tanh(gx[i, 2 * h + j] + rv * nhv))
            r[i, j] = rv
            z[i, j] = zv
            n[i, j] = nv
            nh[i, j] = nhv
            h_new[i, j] = (np.float32(1.0) - zv) * nv + zv * h_prev[i, j]
    return h_new, r, z, n, nh


@njit(cache=True)
def gru_gates_bwd(
    dh: np.ndarray, h_prev: np.ndarray, r: np.ndarray, z: np.ndarray, n: np.ndarray, nh: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, h = h_prev.shape
    dgx = np.empty((b, 3 * h), dtype=np.float32)
    dgh = np.empty((b, 3 * h), dtype=np.float32)
    dh_prev = np.empty((b, h), dtype=np.float32)
    for i in range(b):
        for j in range(h):
            dhv = dh[i, j]
            rv = r[i, j]
            zv = z[i, j]
            nv = n[i, j]
            nhv = nh[i, j]
            hp = h_prev[i, j]
            dz = dhv * (hp - nv) * zv * (np.float32(1.0) - zv)
            dn = dhv * (np.float32(1.0) - zv) * (np.float32(1.0) - nv * nv)
            dr = dn * nhv * rv * (np.float32(1.0) - rv)
            dgx[i, j] = dr
            dgh[i, j] = dr
            dgx[i, h + j] = dz
            dgh[i, h + j] = dz
            dgx[i, 2 * h + j] = dn
            dgh[i, 2 * h + j] = dn * rv
            dh_prev[i, j] = dhv * zv
    return dgx, dgh, dh_prev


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
def adamw_clip(w: np.ndarray, g: np.ndarray, m: np.ndarray, v: np.ndarray, lr: np.float32, wd: np.float32, step: int) -> None:
    b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    bc1 = np.float32(1.0 - (0.9 ** step))
    bc2 = np.float32(1.0 - (0.999 ** step))
    step_lr = lr / bc1
    inv_sqrt_bc2 = np.float32(1.0 / np.sqrt(bc2))
    decay = np.float32(1.0) - lr * wd
    wf, gf, mf, vf = w.ravel(), g.ravel(), m.ravel(), v.ravel()
    for i in range(wf.size):
        gi = gf[i]
        if gi > np.float32(5.0):
            gi = np.float32(5.0)
        elif gi < np.float32(-5.0):
            gi = np.float32(-5.0)
        mi = b1 * mf[i] + (np.float32(1.0) - b1) * gi
        vi = b2 * vf[i] + (np.float32(1.0) - b2) * gi * gi
        mf[i] = mi
        vf[i] = vi
        wf[i] = wf[i] * decay - step_lr * mi / (np.float32(np.sqrt(vi)) * inv_sqrt_bc2 + eps)


class GRULayer:
    def __init__(self, in_d: int, h_d: int, seed: int) -> None:
        self.in_d = in_d
        self.h_d = h_d
        sc_x = float(0.12 / np.sqrt(in_d / 64.0))
        sc_h = float(0.08 / np.sqrt(h_d / 192.0))
        self.w_ih = C.init_uniform((3 * h_d, in_d), sc_x, seed + 1)
        self.b_ih = C.init_uniform((3 * h_d,), 0.02, seed + 2)
        self.w_hh = C.init_uniform((3 * h_d, h_d), sc_h, seed + 3)
        self.b_hh = C.init_uniform((3 * h_d,), 0.02, seed + 4)

    def params(self) -> list[np.ndarray]:
        return [self.w_ih, self.b_ih, self.w_hh, self.b_hh]

    def forward_seq(self, x_seq: np.ndarray, save_cache: bool):
        # x_seq: [L, B, in_d] -> out_seq: [L, B, h_d]
        l, b, _ = x_seq.shape
        gx_all = (x_seq.reshape(l * b, self.in_d) @ self.w_ih.T + self.b_ih).reshape(l, b, 3 * self.h_d)
        h = np.zeros((b, self.h_d), dtype=np.float32)
        out = np.empty((l, b, self.h_d), dtype=np.float32)
        caches = [] if save_cache else None
        for t in range(l):
            gh = h @ self.w_hh.T + self.b_hh
            h_new, r, z, n, nh = gru_gates_fwd(gx_all[t], gh, h)
            if save_cache:
                caches.append((h, r, z, n, nh))
            h = h_new
            out[t] = h
        return out, caches

    def backward_seq(self, d_out_seq: np.ndarray, x_seq: np.ndarray, caches):
        l, b, _ = x_seq.shape
        dw_ih = np.zeros_like(self.w_ih)
        db_ih = np.zeros_like(self.b_ih)
        dw_hh = np.zeros_like(self.w_hh)
        db_hh = np.zeros_like(self.b_hh)
        dx_seq = np.empty_like(x_seq)
        dh_next = np.zeros((b, self.h_d), dtype=np.float32)
        for t in range(l - 1, -1, -1):
            h_prev, r, z, n, nh = caches[t]
            dh = d_out_seq[t] + dh_next
            dgx, dgh, dh_dir = gru_gates_bwd(dh, h_prev, r, z, n, nh)
            dw_ih += dgx.T @ x_seq[t]
            db_ih += dgx.sum(axis=0)
            dw_hh += dgh.T @ h_prev
            db_hh += dgh.sum(axis=0)
            dx_seq[t] = dgx @ self.w_ih
            dh_next = dh_dir + dgh @ self.w_hh
        return dx_seq, [dw_ih, db_ih, dw_hh, db_hh]


class GRUModel:
    def __init__(self) -> None:
        self.l1 = GRULayer(IN_D, H, 0xC10)
        self.l2 = GRULayer(H, H, 0xC20)
        self.w_cls = C.init_uniform((N_CLS, H), 0.12, 0xCF0)
        self.b_cls = C.init_uniform((N_CLS,), 0.02, 0xCF1)

    def params(self) -> list[np.ndarray]:
        return self.l1.params() + self.l2.params() + [self.w_cls, self.b_cls]

    def forward_infer(self, x_seq: np.ndarray) -> np.ndarray:
        h1, _ = self.l1.forward_seq(x_seq, False)
        h2, _ = self.l2.forward_seq(h1, False)
        return h2[-1] @ self.w_cls.T + self.b_cls

    def train_step(self, x_seq: np.ndarray, targets: np.ndarray, m_buf, v_buf, step: int) -> float:
        l, b, _ = x_seq.shape
        h1, c1 = self.l1.forward_seq(x_seq, True)
        h2, c2 = self.l2.forward_seq(h1, True)
        logits = h2[-1] @ self.w_cls.T + self.b_cls
        loss, dlogits = ce_fwd_bwd(logits, targets)
        dw_cls = dlogits.T @ h2[-1]
        db_cls = dlogits.sum(axis=0)
        dh2_seq = np.zeros((l, b, H), dtype=np.float32)
        dh2_seq[-1] = dlogits @ self.w_cls
        dh1_seq, g2 = self.l2.backward_seq(dh2_seq, h1, c2)
        _, g1 = self.l1.backward_seq(dh1_seq, x_seq, c1)
        grads = g1 + g2 + [dw_cls, db_cls]
        lr, wd = np.float32(3e-3), np.float32(1e-3)
        for p, g, mb, vb in zip(self.params(), grads, m_buf, v_buf):
            adamw_clip(p, g, mb, vb, lr, wd, step)
        return loss


def warmup() -> None:
    C.warmup_common()
    gx = np.ones((2, 12), dtype=np.float32)
    h = np.zeros((2, 4), dtype=np.float32)
    hn, r, z, n, nh = gru_gates_fwd(gx, gx, h)
    _ = gru_gates_bwd(hn, h, r, z, n, nh)
    _ = ce_fwd_bwd(np.ones((2, 4), dtype=np.float32), np.array([0, 1], dtype=np.int64))
    w = np.ones(4, dtype=np.float32)
    adamw_clip(w, w, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), np.float32(1e-3), np.float32(1e-3), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = GRUModel()
    # [B1_N, L_INF, IN_D]
    x_b1 = C.init_uniform((B1_N, L_INF, IN_D), 1.0, 0xD01)
    x_batch = C.init_uniform((L_INF, BATCH_B, IN_D), 1.0, 0xD02)
    x_train = C.init_uniform((L_TRN, TRAIN_B, IN_D), 1.0, 0xD03)
    y_train = np.array([(i * 5 + 3) % N_CLS for i in range(TRAIN_B)], dtype=np.int64)
    m_buf = [np.zeros_like(p) for p in model.params()]
    v_buf = [np.zeros_like(p) for p in model.params()]

    t0 = time.perf_counter_ns()

    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        seq = x_b1[i : i + 1].transpose(1, 0, 2)  # [L, 1, IN_D]
        ts = time.perf_counter_ns()
        log1 = model.forward_infer(seq)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log1[0])))

    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_B, N_CLS), dtype=np.float32)
    for _ in range(BATCH_REPS):
        logb = model.forward_infer(x_batch)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(logb[i])))
    batch_norm = C.l2_norm_f64(logb)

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
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, batch_norm)
    throughput = (BATCH_B * BATCH_REPS * L_INF) / (batch_ms / 1000.0)
    C.print_result(
        "ex08_gru",
        n_threads,
        elapsed_ms,
        chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms,
        train_ms=train_ms,
        throughput=throughput,
        unit="steps/s",
    )


if __name__ == "__main__":
    main()
