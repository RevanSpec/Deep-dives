"""
EX15 — Sparse Mixture-of-Experts (Top-2 Routing, 8 Experts SwiGLU + Load Balancing) (Python+).
4 couches MoE (D=256, E_FFN=256, 8 experts, Top-2) + tête 16 classes.
Streaming B=1 (64 tok) + Batch dispatch dynamique (4× 512 tok) + Train routeur & experts (4 steps B=64).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import nn_common as C

N_LAYERS = 4
D = 256
E_FFN = 256
N_EXPERTS = 8
N_CLS = 16
B1_N = 64
BATCH_T = 512
BATCH_REPS = 4
TRAIN_T = 64
TRAIN_STEPS = 4
AUX_ALPHA = np.float32(0.05)
EPS = np.float32(1e-5)


@njit(cache=True)
def rmsnorm_2d(x: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    n, d = x.shape
    out = np.empty_like(x)
    inv_d = np.float32(1.0 / d)
    for i in range(n):
        ss = np.float32(0.0)
        for j in range(d):
            v = x[i, j]
            ss += v * v
        r = np.float32(1.0 / np.sqrt(ss * inv_d + EPS))
        for j in range(d):
            out[i, j] = x[i, j] * r * gamma[j]
    return out


@njit(cache=True)
def top2_router(r_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # r_logits: [N, 8] -> probs [N, 8], idx [N, 2], weights [N, 2]
    n, e = r_logits.shape
    probs = np.empty((n, e), dtype=np.float32)
    top_idx = np.empty((n, 2), dtype=np.int64)
    top_w = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        mx = r_logits[i, 0]
        for j in range(1, e):
            if r_logits[i, j] > mx:
                mx = r_logits[i, j]
        s = np.float32(0.0)
        for j in range(e):
            v = np.float32(np.exp(r_logits[i, j] - mx))
            probs[i, j] = v
            s += v
        inv_s = np.float32(1.0 / s)
        for j in range(e):
            probs[i, j] *= inv_s
        b0, v0 = 0, probs[i, 0]
        for j in range(1, e):
            if probs[i, j] > v0:
                v0 = probs[i, j]
                b0 = j
        b1 = 1 if b0 == 0 else 0
        v1 = probs[i, b1]
        for j in range(e):
            if j != b0 and probs[i, j] > v1:
                v1 = probs[i, j]
                b1 = j
        denom = v0 + v1 + np.float32(1e-8)
        top_idx[i, 0] = b0
        top_idx[i, 1] = b1
        top_w[i, 0] = v0 / denom
        top_w[i, 1] = v1 / denom
    return probs, top_idx, top_w


@njit(cache=True)
def swiglu_fwd(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    out = np.empty_like(g)
    gf, uf, of = g.ravel(), u.ravel(), out.ravel()
    for i in range(gf.size):
        gv = gf[i]
        of[i] = (gv / (np.float32(1.0) + np.float32(np.exp(-gv)))) * uf[i]
    return out


@njit(cache=True)
def swiglu_bwd(d_mid: np.ndarray, g: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dg = np.empty_like(g)
    du = np.empty_like(u)
    df, gf, uf, dgf, duf = d_mid.ravel(), g.ravel(), u.ravel(), dg.ravel(), du.ravel()
    for i in range(gf.size):
        gv = gf[i]
        sig = np.float32(1.0 / (1.0 + np.exp(-gv)))
        silu = gv * sig
        dsilu = sig * (np.float32(1.0) + gv * (np.float32(1.0) - sig))
        duf[i] = df[i] * silu
        dgf[i] = df[i] * uf[i] * dsilu
    return dg, du


@njit(cache=True)
def ce_fwd_bwd(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    b, c = logits.shape
    dl = np.empty_like(logits)
    loss = 0.0
    inv_b = np.float32(1.0 / b)
    for i in range(b):
        mx = logits[i, 0]
        for j in range(1, c):
            if logits[i, j] > mx: mx = logits[i, j]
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
    b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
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
        mf[i], vf[i] = mi, vi
        wf[i] = wf[i] * decay - step_lr * mi / (np.float32(np.sqrt(vi)) * inv_sqrt_bc2 + eps)


class Expert:
    def __init__(self, seed: int) -> None:
        self.w_gate = C.init_uniform((E_FFN, D), 0.08, seed + 1)
        self.w_up = C.init_uniform((E_FFN, D), 0.08, seed + 2)
        self.w_down = C.init_uniform((D, E_FFN), 0.06, seed + 3)
        self.mg, self.vg = np.zeros_like(self.w_gate), np.zeros_like(self.w_gate)
        self.mu, self.vu = np.zeros_like(self.w_up), np.zeros_like(self.w_up)
        self.md, self.vd = np.zeros_like(self.w_down), np.zeros_like(self.w_down)


class MoELayer:
    def __init__(self, idx: int) -> None:
        base = 0x2010 + idx * 64
        self.gamma = np.ones(D, dtype=np.float32)
        self.w_router = C.init_uniform((N_EXPERTS, D), 0.12, base + 1)
        self.mr, self.vr = np.zeros_like(self.w_router), np.zeros_like(self.w_router)
        self.experts = [Expert(base + 8 + e * 4) for e in range(N_EXPERTS)]

    def forward_infer(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = x.shape[0]
        u = rmsnorm_2d(x, self.gamma)
        r_logits = u @ self.w_router.T
        _, top_idx, top_w = top2_router(r_logits)
        out = x.copy()
        if n == 1:
            for k in range(2):
                e = int(top_idx[0, k])
                gw = top_w[0, k]
                exp = self.experts[e]
                mid = swiglu_fwd(u @ exp.w_gate.T, u @ exp.w_up.T)
                out += gw * (mid @ exp.w_down.T)
        else:
            for e in range(N_EXPERTS):
                toks = []
                ws = []
                for i in range(n):
                    if top_idx[i, 0] == e:
                        toks.append(i)
                        ws.append(top_w[i, 0])
                    elif top_idx[i, 1] == e:
                        toks.append(i)
                        ws.append(top_w[i, 1])
                if not toks:
                    continue
                idx_arr = np.array(toks, dtype=np.int64)
                w_arr = np.array(ws, dtype=np.float32)[:, None]
                ue = u[idx_arr]
                exp = self.experts[e]
                mid = swiglu_fwd(ue @ exp.w_gate.T, ue @ exp.w_up.T)
                ye = mid @ exp.w_down.T
                out[idx_arr] += w_arr * ye
        return out, top_idx

    def forward_train(self, x: np.ndarray):
        n = x.shape[0]
        u = rmsnorm_2d(x, self.gamma)
        r_logits = u @ self.w_router.T
        probs, top_idx, top_w = top2_router(r_logits)
        # Load-balancing aux loss = N_EXPERTS * sum_e (f_e * P_e)
        f_e = np.zeros(N_EXPERTS, dtype=np.float32)
        for i in range(n):
            f_e[top_idx[i, 0]] += 0.5
            f_e[top_idx[i, 1]] += 0.5
        f_e /= float(n)
        p_mean = probs.mean(axis=0)
        aux_loss = float(N_EXPERTS * np.dot(f_e.astype(np.float64), p_mean.astype(np.float64)))

        out = x.copy()
        exp_caches = []
        for e in range(N_EXPERTS):
            toks = []
            slots = []
            ws = []
            for i in range(n):
                if top_idx[i, 0] == e:
                    toks.append(i); slots.append(0); ws.append(top_w[i, 0])
                elif top_idx[i, 1] == e:
                    toks.append(i); slots.append(1); ws.append(top_w[i, 1])
            if not toks:
                exp_caches.append(None)
                continue
            idx_arr = np.array(toks, dtype=np.int64)
            w_arr = np.array(ws, dtype=np.float32)
            ue = u[idx_arr]
            exp = self.experts[e]
            g = ue @ exp.w_gate.T
            v = ue @ exp.w_up.T
            mid = swiglu_fwd(g, v)
            ye = mid @ exp.w_down.T
            out[idx_arr] += w_arr[:, None] * ye
            exp_caches.append((idx_arr, np.array(slots, dtype=np.int64), w_arr, ue, g, v, mid, ye))
        return out, aux_loss, (u, probs, top_idx, top_w, f_e, exp_caches)

    def backward_and_step(self, dy: np.ndarray, cache, lr: np.float32, wd: np.float32, step: int) -> np.ndarray:
        u, probs, top_idx, top_w, f_e, exp_caches = cache
        n = u.shape[0]
        du_total = np.zeros_like(u)
        d_top_w = np.zeros((n, 2), dtype=np.float32)

        for e in range(N_EXPERTS):
            ec = exp_caches[e]
            if ec is None:
                continue
            idx_arr, slots, w_arr, ue, g, v, mid, ye = ec
            exp = self.experts[e]
            dy_e = dy[idx_arr]
            # grad wrt gate weight
            d_g_w = np.sum(dy_e * ye, axis=1)
            for k in range(idx_arr.size):
                d_top_w[idx_arr[k], slots[k]] = d_g_w[k]
            dye = dy_e * w_arr[:, None]
            dw_down = dye.T @ mid
            dmid = dye @ exp.w_down
            dg, dv = swiglu_bwd(dmid, g, v)
            dw_gate = dg.T @ ue
            dw_up = dv.T @ ue
            due = dg @ exp.w_gate + dv @ exp.w_up
            du_total[idx_arr] += due
            adamw_inplace(exp.w_gate, dw_gate, exp.mg, exp.vg, lr, wd, step)
            adamw_inplace(exp.w_up, dw_up, exp.mu, exp.vu, lr, wd, step)
            adamw_inplace(exp.w_down, dw_down, exp.md, exp.vd, lr, wd, step)

        # Router gradient (task + aux load balancing)
        d_probs = np.zeros_like(probs)
        for i in range(n):
            e0, e1 = int(top_idx[i, 0]), int(top_idx[i, 1])
            p0, p1 = probs[i, e0], probs[i, e1]
            s = p0 + p1 + np.float32(1e-8)
            inv_s2 = np.float32(1.0) / (s * s)
            dw0, dw1 = d_top_w[i, 0], d_top_w[i, 1]
            d_probs[i, e0] += (dw0 * p1 - dw1 * p1) * inv_s2
            d_probs[i, e1] += (dw1 * p0 - dw0 * p0) * inv_s2
            for e in range(N_EXPERTS):
                d_probs[i, e] += AUX_ALPHA * np.float32(N_EXPERTS / float(n)) * f_e[e]
        # Softmax backward
        dot_dp = np.sum(d_probs * probs, axis=1, keepdims=True)
        d_rlog = probs * (d_probs - dot_dp)
        dw_router = d_rlog.T @ u
        adamw_inplace(self.w_router, dw_router, self.mr, self.vr, lr, wd, step)
        return dy + du_total


class SparseMoE:
    def __init__(self) -> None:
        self.layers = [MoELayer(i) for i in range(N_LAYERS)]
        self.gf = np.ones(D, dtype=np.float32)
        self.w_cls = C.init_uniform((N_CLS, D), 0.12, 0x20F0)
        self.b_cls = C.init_uniform((N_CLS,), 0.02, 0x20F1)
        self.m_wc, self.v_wc = np.zeros_like(self.w_cls), np.zeros_like(self.w_cls)
        self.m_bc, self.v_bc = np.zeros_like(self.b_cls), np.zeros_like(self.b_cls)

    def forward_infer(self, x: np.ndarray):
        h = x
        routes = []
        for lyr in self.layers:
            h, idx = lyr.forward_infer(h)
            routes.append(idx)
        hf = rmsnorm_2d(h, self.gf)
        return hf @ self.w_cls.T + self.b_cls, routes

    def train_step(self, x: np.ndarray, targets: np.ndarray, step: int) -> float:
        h = x
        caches = []
        aux_tot = 0.0
        for lyr in self.layers:
            h, aux, c = lyr.forward_train(h)
            aux_tot += aux
            caches.append(c)
        hf = rmsnorm_2d(h, self.gf)
        logits = hf @ self.w_cls.T + self.b_cls
        ce_loss, dlogits = ce_fwd_bwd(logits, targets)
        total_loss = ce_loss + float(AUX_ALPHA) * aux_tot

        dw_cls = dlogits.T @ hf
        db_cls = dlogits.sum(axis=0)
        dh = dlogits @ self.w_cls
        lr, wd = np.float32(2e-3), np.float32(1e-3)
        for l in range(N_LAYERS - 1, -1, -1):
            dh = self.layers[l].backward_and_step(dh, caches[l], lr, wd, step)
        adamw_inplace(self.w_cls, dw_cls, self.m_wc, self.v_wc, lr, wd, step)
        adamw_inplace(self.b_cls, db_cls, self.m_bc, self.v_bc, lr, wd, step)
        return total_loss


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 8), dtype=np.float32)
    _ = rmsnorm_2d(x, np.ones(8, dtype=np.float32))
    _ = top2_router(x)
    s = swiglu_fwd(x, x)
    _ = swiglu_bwd(s, x, x)
    _ = ce_fwd_bwd(x, np.array([0, 1], dtype=np.int64))
    w = np.ones(4, dtype=np.float32)
    adamw_inplace(w, w, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), np.float32(1e-3), np.float32(1e-3), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = SparseMoE()
    x_b1 = C.init_uniform((B1_N, D), 1.0, 0x2101)
    x_batch = C.init_uniform((BATCH_T, D), 1.0, 0x2102)
    x_train = C.init_uniform((TRAIN_T, D), 1.0, 0x2103)
    y_train = np.array([(i * 7 + 1) % N_CLS for i in range(TRAIN_T)], dtype=np.int64)

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        log1, r1 = model.forward_infer(x_b1[i : i + 1])
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(r1[0][0, 0]) * 8 + int(r1[0][0, 1]))
        exact_vals.append(int(np.argmax(log1[0])))

    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_T, N_CLS), dtype=np.float32)
    rb = []
    for _ in range(BATCH_REPS):
        logb, rb = model.forward_infer(x_batch)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(0, BATCH_T, 8):
        exact_vals.append(int(rb[-1][i, 0]) * 8 + int(rb[-1][i, 1]))
        exact_vals.append(int(np.argmax(logb[i])))
    batch_norm = C.l2_norm_f64(logb)

    tt = time.perf_counter_ns()
    loss_init = 0.0
    loss_final = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        loss = model.train_step(x_train, y_train, step)
        if step == 1: loss_init = loss
        loss_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, batch_norm)
    throughput = (BATCH_T * BATCH_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex15_sparse_moe", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=train_ms, throughput=throughput, unit="tok/s",
    )


if __name__ == "__main__":
    main()
