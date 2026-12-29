//! EX15 — Sparse Mixture-of-Experts (Top-2 Routing, 8 Experts SwiGLU + Load Balancing) (Rust natif).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const N_LAYERS: usize = 4;
const D: usize = 256;
const E_FFN: usize = 256;
const N_EXPERTS: usize = 8;
const N_CLS: usize = 16;
const B1_N: usize = 64;
const BATCH_T: usize = 512;
const BATCH_REPS: usize = 4;
const TRAIN_T: usize = 64;
const TRAIN_STEPS: usize = 4;
const AUX_ALPHA: f32 = 0.05;
const EPS: f32 = 1e-5;

struct Param { w: Vec<f32>, m: Vec<f32>, v: Vec<f32> }
impl Param {
    fn new(w: Vec<f32>) -> Self { let n = w.len(); Self { w, m: vec![0.0; n], v: vec![0.0; n] } }
    fn step(&mut self, g: &[f32], lr: f32, wd: f32, step: usize) { C::adamw_step(&mut self.w, g, &mut self.m, &mut self.v, lr, wd, step); }
}

fn top2_router(r_logits: &[f32], n: usize) -> (Vec<f32>, Vec<[usize; 2]>, Vec<[f32; 2]>) {
    let mut probs = vec![0.0_f32; n * N_EXPERTS];
    let mut top_idx = vec![[0usize; 2]; n];
    let mut top_w = vec![[0.0_f32; 2]; n];
    for i in 0..n {
        let off = i * N_EXPERTS;
        let mut mx = r_logits[off];
        for j in 1..N_EXPERTS { if r_logits[off + j] > mx { mx = r_logits[off + j]; } }
        let mut s = 0.0_f32;
        for j in 0..N_EXPERTS { let e = (r_logits[off + j] - mx).exp(); probs[off + j] = e; s += e; }
        let inv = 1.0_f32 / s;
        for j in 0..N_EXPERTS { probs[off + j] *= inv; }
        let mut b0 = 0usize;
        let mut v0 = probs[off];
        for j in 1..N_EXPERTS { if probs[off + j] > v0 { v0 = probs[off + j]; b0 = j; } }
        let mut b1 = if b0 == 0 { 1 } else { 0 };
        let mut v1 = probs[off + b1];
        for j in 0..N_EXPERTS { if j != b0 && probs[off + j] > v1 { v1 = probs[off + j]; b1 = j; } }
        let denom = v0 + v1 + 1e-8_f32;
        top_idx[i] = [b0, b1];
        top_w[i] = [v0 / denom, v1 / denom];
    }
    (probs, top_idx, top_w)
}

struct Expert { w_gate: Param, w_up: Param, w_down: Param }
impl Expert {
    fn new(seed: u64) -> Self {
        Self {
            w_gate: Param::new(C::init_uniform(E_FFN * D, 0.08, seed + 1)),
            w_up: Param::new(C::init_uniform(E_FFN * D, 0.08, seed + 2)),
            w_down: Param::new(C::init_uniform(D * E_FFN, 0.06, seed + 3)),
        }
    }
}

struct ExpertCache {
    toks: Vec<usize>,
    slots: Vec<usize>,
    ws: Vec<f32>,
    ue: Vec<f32>,
    g: Vec<f32>,
    v: Vec<f32>,
    mid: Vec<f32>,
    ye: Vec<f32>,
}

struct MoECache {
    u: Vec<f32>,
    probs: Vec<f32>,
    top_idx: Vec<[usize; 2]>,
    f_e: [f32; N_EXPERTS],
    exp_caches: Vec<Option<ExpertCache>>,
}

struct MoELayer {
    gamma: Vec<f32>,
    w_router: Param,
    experts: Vec<Expert>,
}

impl MoELayer {
    fn new(idx: usize) -> Self {
        let base = 0x2010 + (idx as u64) * 64;
        Self {
            gamma: vec![1.0; D],
            w_router: Param::new(C::init_uniform(N_EXPERTS * D, 0.12, base + 1)),
            experts: (0..N_EXPERTS).map(|e| Expert::new(base + 8 + (e as u64) * 4)).collect(),
        }
    }

    fn forward_infer(&self, x: &[f32], n: usize, n_threads: usize) -> (Vec<f32>, Vec<[usize; 2]>) {
        let mut u = vec![0.0_f32; n * D];
        for i in 0..n { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.gamma, &mut u[i * D..(i + 1) * D], EPS); }
        let mut r_logits = vec![0.0_f32; n * N_EXPERTS];
        C::gemm_nt(&u, &self.w_router.w, None, &mut r_logits, n, D, N_EXPERTS, n_threads);
        let (_, top_idx, top_w) = top2_router(&r_logits, n);

        let mut out = x.to_vec();
        if n == 1 {
            let mut g = vec![0.0_f32; E_FFN];
            let mut v = vec![0.0_f32; E_FFN];
            let mut y = vec![0.0_f32; D];
            for k in 0..2 {
                let e = top_idx[0][k];
                let gw = top_w[0][k];
                let exp = &self.experts[e];
                C::gemv_nt(&exp.w_gate.w, &u, None, &mut g, E_FFN, D, 1);
                C::gemv_nt(&exp.w_up.w, &u, None, &mut v, E_FFN, D, 1);
                for j in 0..E_FFN { g[j] = C::silu(g[j]) * v[j]; }
                C::gemv_nt(&exp.w_down.w, &g, None, &mut y, D, E_FFN, 1);
                C::axpy_f32(gw, &y, &mut out);
            }
        } else {
            let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); N_EXPERTS];
            for i in 0..n {
                buckets[top_idx[i][0]].push((i, top_w[i][0]));
                buckets[top_idx[i][1]].push((i, top_w[i][1]));
            }
            // Exécuter les 8 experts en parallèle sur Rayon en mode MT !
            let exp_outputs: Vec<Vec<(usize, f32, Vec<f32>)>> = if n_threads > 1 {
                (0..N_EXPERTS)
                    .into_par_iter()
                    .map(|e| {
                        let bk = &buckets[e];
                        let m = bk.len();
                        if m == 0 { return Vec::new(); }
                        let mut ue = vec![0.0_f32; m * D];
                        for (r, &(ti, _)) in bk.iter().enumerate() {
                            ue[r * D..(r + 1) * D].copy_from_slice(&u[ti * D..(ti + 1) * D]);
                        }
                        let exp = &self.experts[e];
                        let mut g = vec![0.0_f32; m * E_FFN];
                        let mut v = vec![0.0_f32; m * E_FFN];
                        C::gemm_nt(&ue, &exp.w_gate.w, None, &mut g, m, D, E_FFN, 1);
                        C::gemm_nt(&ue, &exp.w_up.w, None, &mut v, m, D, E_FFN, 1);
                        for j in 0..m * E_FFN { g[j] = C::silu(g[j]) * v[j]; }
                        let mut ye = vec![0.0_f32; m * D];
                        C::gemm_nt(&g, &exp.w_down.w, None, &mut ye, m, E_FFN, D, 1);
                        bk.iter().enumerate().map(|(r, &(ti, gw))| (ti, gw, ye[r * D..(r + 1) * D].to_vec())).collect()
                    })
                    .collect()
            } else {
                (0..N_EXPERTS)
                    .map(|e| {
                        let bk = &buckets[e];
                        let m = bk.len();
                        if m == 0 { return Vec::new(); }
                        let mut ue = vec![0.0_f32; m * D];
                        for (r, &(ti, _)) in bk.iter().enumerate() {
                            ue[r * D..(r + 1) * D].copy_from_slice(&u[ti * D..(ti + 1) * D]);
                        }
                        let exp = &self.experts[e];
                        let mut g = vec![0.0_f32; m * E_FFN];
                        let mut v = vec![0.0_f32; m * E_FFN];
                        C::gemm_nt(&ue, &exp.w_gate.w, None, &mut g, m, D, E_FFN, 1);
                        C::gemm_nt(&ue, &exp.w_up.w, None, &mut v, m, D, E_FFN, 1);
                        for j in 0..m * E_FFN { g[j] = C::silu(g[j]) * v[j]; }
                        let mut ye = vec![0.0_f32; m * D];
                        C::gemm_nt(&g, &exp.w_down.w, None, &mut ye, m, E_FFN, D, 1);
                        bk.iter().enumerate().map(|(r, &(ti, gw))| (ti, gw, ye[r * D..(r + 1) * D].to_vec())).collect()
                    })
                    .collect()
            };
            for eo in exp_outputs {
                for (ti, gw, row) in eo {
                    C::axpy_f32(gw, &row, &mut out[ti * D..(ti + 1) * D]);
                }
            }
        }
        (out, top_idx)
    }

    fn forward_train(&self, x: &[f32], n: usize, n_threads: usize) -> (Vec<f32>, f64, MoECache) {
        let mut u = vec![0.0_f32; n * D];
        for i in 0..n { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.gamma, &mut u[i * D..(i + 1) * D], EPS); }
        let mut r_logits = vec![0.0_f32; n * N_EXPERTS];
        C::gemm_nt(&u, &self.w_router.w, None, &mut r_logits, n, D, N_EXPERTS, n_threads);
        let (probs, top_idx, top_w) = top2_router(&r_logits, n);

        let mut f_e = [0.0_f32; N_EXPERTS];
        let mut p_mean = [0.0_f64; N_EXPERTS];
        for i in 0..n {
            f_e[top_idx[i][0]] += 0.5_f32;
            f_e[top_idx[i][1]] += 0.5_f32;
            for e in 0..N_EXPERTS { p_mean[e] += probs[i * N_EXPERTS + e] as f64; }
        }
        let mut aux_loss = 0.0_f64;
        for e in 0..N_EXPERTS {
            f_e[e] /= n as f32;
            p_mean[e] /= n as f64;
            aux_loss += (f_e[e] as f64) * p_mean[e];
        }
        aux_loss *= N_EXPERTS as f64;

        let mut out = x.to_vec();
        let mut exp_caches = Vec::with_capacity(N_EXPERTS);
        for e in 0..N_EXPERTS {
            let mut toks = Vec::new();
            let mut slots = Vec::new();
            let mut ws = Vec::new();
            for i in 0..n {
                if top_idx[i][0] == e { toks.push(i); slots.push(0); ws.push(top_w[i][0]); }
                else if top_idx[i][1] == e { toks.push(i); slots.push(1); ws.push(top_w[i][1]); }
            }
            if toks.is_empty() {
                exp_caches.push(None);
                continue;
            }
            let m = toks.len();
            let mut ue = vec![0.0_f32; m * D];
            for (r, &ti) in toks.iter().enumerate() {
                ue[r * D..(r + 1) * D].copy_from_slice(&u[ti * D..(ti + 1) * D]);
            }
            let exp = &self.experts[e];
            let mut g = vec![0.0_f32; m * E_FFN];
            let mut v = vec![0.0_f32; m * E_FFN];
            let mut mid = vec![0.0_f32; m * E_FFN];
            C::gemm_nt(&ue, &exp.w_gate.w, None, &mut g, m, D, E_FFN, 1);
            C::gemm_nt(&ue, &exp.w_up.w, None, &mut v, m, D, E_FFN, 1);
            for j in 0..m * E_FFN { mid[j] = C::silu(g[j]) * v[j]; }
            let mut ye = vec![0.0_f32; m * D];
            C::gemm_nt(&mid, &exp.w_down.w, None, &mut ye, m, E_FFN, D, 1);
            for (r, &ti) in toks.iter().enumerate() {
                C::axpy_f32(ws[r], &ye[r * D..(r + 1) * D], &mut out[ti * D..(ti + 1) * D]);
            }
            exp_caches.push(Some(ExpertCache { toks, slots, ws, ue, g, v, mid, ye }));
        }
        (out, aux_loss, MoECache { u, probs, top_idx, f_e, exp_caches })
    }

    fn backward_and_step(&mut self, dy: &[f32], cache: &MoECache, n: usize, lr: f32, wd: f32, step: usize) -> Vec<f32> {
        let mut du_tot = vec![0.0_f32; n * D];
        let mut d_top_w = vec![[0.0_f32; 2]; n];

        for e in 0..N_EXPERTS {
            let Some(ec) = cache.exp_caches[e].as_ref() else { continue; };
            let m = ec.toks.len();
            let mut dye = vec![0.0_f32; m * D];
            for r in 0..m {
                let ti = ec.toks[r];
                let dyr = &dy[ti * D..(ti + 1) * D];
                let yer = &ec.ye[r * D..(r + 1) * D];
                d_top_w[ti][ec.slots[r]] = C::dot_f32(dyr, yer);
                let gw = ec.ws[r];
                for j in 0..D { dye[r * D + j] = dyr[j] * gw; }
            }
            let exp = &mut self.experts[e];
            let mut dw_down = vec![0.0_f32; D * E_FFN];
            let mut dmid = vec![0.0_f32; m * E_FFN];
            C::gemm_tn(&dye, &ec.mid, &mut dw_down, D, m, E_FFN, 1);
            C::gemm(&dye, &exp.w_down.w, None, &mut dmid, m, D, E_FFN, 1);
            let mut dg = vec![0.0_f32; m * E_FFN];
            let mut dv = vec![0.0_f32; m * E_FFN];
            for j in 0..m * E_FFN {
                let gv = ec.g[j];
                let sig = C::sigmoid(gv);
                let silu = gv * sig;
                let dsilu = sig * (1.0_f32 + gv * (1.0_f32 - sig));
                dv[j] = dmid[j] * silu;
                dg[j] = dmid[j] * ec.v[j] * dsilu;
            }
            let mut dw_gate = vec![0.0_f32; E_FFN * D];
            let mut dw_up = vec![0.0_f32; E_FFN * D];
            let mut due = vec![0.0_f32; m * D];
            let mut due2 = vec![0.0_f32; m * D];
            C::gemm_tn(&dg, &ec.ue, &mut dw_gate, E_FFN, m, D, 1);
            C::gemm_tn(&dv, &ec.ue, &mut dw_up, E_FFN, m, D, 1);
            C::gemm(&dg, &exp.w_gate.w, None, &mut due, m, E_FFN, D, 1);
            C::gemm(&dv, &exp.w_up.w, None, &mut due2, m, E_FFN, D, 1);
            for r in 0..m {
                let ti = ec.toks[r];
                for j in 0..D { du_tot[ti * D + j] += due[r * D + j] + due2[r * D + j]; }
            }
            exp.w_gate.step(&dw_gate, lr, wd, step);
            exp.w_up.step(&dw_up, lr, wd, step);
            exp.w_down.step(&dw_down, lr, wd, step);
        }

        let mut d_rlog = vec![0.0_f32; n * N_EXPERTS];
        let aux_c = AUX_ALPHA * (N_EXPERTS as f32) / (n as f32);
        for i in 0..n {
            let off = i * N_EXPERTS;
            let [e0, e1] = cache.top_idx[i];
            let p0 = cache.probs[off + e0];
            let p1 = cache.probs[off + e1];
            let s = p0 + p1 + 1e-8_f32;
            let inv_s2 = 1.0_f32 / (s * s);
            let mut dp = [0.0_f32; N_EXPERTS];
            dp[e0] += (d_top_w[i][0] * p1 - d_top_w[i][1] * p1) * inv_s2;
            dp[e1] += (d_top_w[i][1] * p0 - d_top_w[i][0] * p0) * inv_s2;
            let mut dot = 0.0_f32;
            for e in 0..N_EXPERTS {
                dp[e] += aux_c * cache.f_e[e];
                dot += dp[e] * cache.probs[off + e];
            }
            for e in 0..N_EXPERTS {
                d_rlog[off + e] = cache.probs[off + e] * (dp[e] - dot);
            }
        }
        let mut dw_router = vec![0.0_f32; N_EXPERTS * D];
        C::gemm_tn(&d_rlog, &cache.u, &mut dw_router, N_EXPERTS, n, D, 1);
        self.w_router.step(&dw_router, lr, wd, step);
        for i in 0..n * D { du_tot[i] += dy[i]; }
        du_tot
    }
}

struct SparseMoE { layers: Vec<MoELayer>, gf: Vec<f32>, w_cls: Param, b_cls: Param }

impl SparseMoE {
    fn new() -> Self {
        Self {
            layers: (0..N_LAYERS).map(MoELayer::new).collect(),
            gf: vec![1.0; D],
            w_cls: Param::new(C::init_uniform(N_CLS * D, 0.12, 0x20F0)),
            b_cls: Param::new(C::init_uniform(N_CLS, 0.02, 0x20F1)),
        }
    }

    fn forward_infer(&self, x: &[f32], n: usize, logits: &mut [f32], n_threads: usize) -> Vec<Vec<[usize; 2]>> {
        let mut h = x.to_vec();
        let mut routes = Vec::with_capacity(N_LAYERS);
        for lyr in &self.layers {
            let (nh, r) = lyr.forward_infer(&h, n, n_threads);
            h = nh;
            routes.push(r);
        }
        let mut hf = vec![0.0_f32; n * D];
        for i in 0..n { C::rms_norm_row(&h[i * D..(i + 1) * D], &self.gf, &mut hf[i * D..(i + 1) * D], EPS); }
        C::gemm_nt(&hf, &self.w_cls.w, Some(&self.b_cls.w), logits, n, D, N_CLS, n_threads);
        routes
    }

    fn train_step(&mut self, x: &[f32], targets: &[usize], step: usize, n_threads: usize) -> f64 {
        let n = TRAIN_T;
        let mut h = x.to_vec();
        let mut caches = Vec::with_capacity(N_LAYERS);
        let mut aux_tot = 0.0_f64;
        for lyr in &self.layers {
            let (nh, aux, c) = lyr.forward_train(&h, n, n_threads);
            h = nh;
            aux_tot += aux;
            caches.push(c);
        }
        let mut hf = vec![0.0_f32; n * D];
        for i in 0..n { C::rms_norm_row(&h[i * D..(i + 1) * D], &self.gf, &mut hf[i * D..(i + 1) * D], EPS); }
        let mut logits = vec![0.0_f32; n * N_CLS];
        C::gemm_nt(&hf, &self.w_cls.w, Some(&self.b_cls.w), &mut logits, n, D, N_CLS, n_threads);

        let mut dlogits = vec![0.0_f32; n * N_CLS];
        let mut ce_loss = 0.0_f64;
        let inv_n = 1.0_f32 / (n as f32);
        for i in 0..n {
            let row = &logits[i * N_CLS..(i + 1) * N_CLS];
            let drow = &mut dlogits[i * N_CLS..(i + 1) * N_CLS];
            let mut mx = row[0];
            for j in 1..N_CLS { if row[j] > mx { mx = row[j]; } }
            let mut s = 0.0_f32;
            for j in 0..N_CLS { let e = (row[j] - mx).exp(); drow[j] = e; s += e; }
            let inv_s = 1.0_f32 / s;
            for j in 0..N_CLS {
                let p = drow[j] * inv_s;
                if j == targets[i] { ce_loss -= (p as f64).max(1e-12).ln(); drow[j] = (p - 1.0_f32) * inv_n; }
                else { drow[j] = p * inv_n; }
            }
        }
        ce_loss /= n as f64;

        let mut dw_cls = vec![0.0_f32; N_CLS * D];
        C::gemm_tn(&dlogits, &hf, &mut dw_cls, N_CLS, n, D, n_threads);
        let mut db_cls = vec![0.0_f32; N_CLS];
        for i in 0..n { for j in 0..N_CLS { db_cls[j] += dlogits[i * N_CLS + j]; } }
        let mut dh = vec![0.0_f32; n * D];
        C::gemm(&dlogits, &self.w_cls.w, None, &mut dh, n, N_CLS, D, n_threads);

        let lr = 2e-3_f32;
        let wd = 1e-3_f32;
        for l in (0..N_LAYERS).rev() {
            dh = self.layers[l].backward_and_step(&dh, &caches[l], n, lr, wd, step);
        }
        self.w_cls.step(&dw_cls, lr, wd, step);
        self.b_cls.step(&db_cls, lr, wd, step);
        ce_loss + (AUX_ALPHA as f64) * aux_tot
    }
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0; let mut bv = row[0];
    for i in 1..row.len() { if row[i] > bv { bv = row[i]; best = i; } }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let mut model = SparseMoE::new();
    let x_b1 = C::init_uniform(B1_N * D, 1.0, 0x2101);
    let x_batch = C::init_uniform(BATCH_T * D, 1.0, 0x2102);
    let x_train = C::init_uniform(TRAIN_T * D, 1.0, 0x2103);
    let y_train: Vec<usize> = (0..TRAIN_T).map(|i| (i * 7 + 1) % N_CLS).collect();

    let t0 = Instant::now();
    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut log1 = vec![0.0_f32; N_CLS];
    for i in 0..B1_N {
        let ts = Instant::now();
        let r1 = model.forward_infer(&x_b1[i * D..(i + 1) * D], 1, &mut log1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, (r1[0][0][0] * 8 + r1[0][0][1]) as u64);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&log1) as u64);
    }

    let tb = Instant::now();
    let mut logb = vec![0.0_f32; BATCH_T * N_CLS];
    let mut rb = Vec::new();
    for _ in 0..BATCH_REPS { rb = model.forward_infer(&x_batch, BATCH_T, &mut logb, n_threads); }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    let last_r = &rb[N_LAYERS - 1];
    let mut i = 0;
    while i < BATCH_T {
        exact_hash = C::fnv1a_u64_step(exact_hash, (last_r[i][0] * 8 + last_r[i][1]) as u64);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * N_CLS..(i + 1) * N_CLS]) as u64);
        i += 8;
    }
    let batch_norm = C::l2_norm_f64(&logb);

    let tt = Instant::now();
    let mut loss_init = 0.0_f64;
    let mut loss_final = 0.0_f64;
    for step in 1..=TRAIN_STEPS {
        let loss = model.train_step(&x_train, &y_train, step, n_threads);
        if step == 1 { loss_init = loss; }
        loss_final = loss;
    }
    let train_ms = tt.elapsed().as_secs_f64() * 1000.0;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, loss_init, loss_final, batch_norm);
    let throughput = ((BATCH_T * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex15_sparse_moe", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, train_ms, throughput, "tok/s");
}
