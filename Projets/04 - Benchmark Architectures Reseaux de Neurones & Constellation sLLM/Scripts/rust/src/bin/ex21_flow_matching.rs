//! EX21 — Diffusion / Flow Matching Latent (Rectified Flow + Heun ODE + AdamW) (Rust natif).

use lab04_nn as C;
use std::time::Instant;

const D: usize = 256;
const H: usize = 512;
const T_DIM: usize = 32;
const STEPS: usize = 20;
const B1_N: usize = 32;
const BATCH: usize = 32;
const BATCH_REPS: usize = 2;
const TRAIN_STEPS: usize = 6;

struct Param { w: Vec<f32>, m: Vec<f32>, v: Vec<f32> }
impl Param {
    fn new(w: Vec<f32>) -> Self { let n = w.len(); Self { w, m: vec![0.0; n], v: vec![0.0; n] } }
    fn step(&mut self, g: &[f32], lr: f32, wd: f32, step: usize) { C::adamw_step(&mut self.w, g, &mut self.m, &mut self.v, lr, wd, step); }
}

fn make_time_emb(t: f64) -> [f32; T_DIM] {
    let mut te = [0.0_f32; T_DIM];
    let half = T_DIM / 2;
    let ln1000 = 1000.0_f64.ln();
    for k in 0..half {
        let freq = (-ln1000 * (k as f64) / (half as f64)).exp();
        let ang = t * 6.283185307179586_f64 * freq;
        te[k] = ang.sin() as f32;
        te[half + k] = ang.cos() as f32;
    }
    te
}

struct FlowModel {
    wt: Param, bt: Param,
    w1: Param, b1: Param,
    w2: Param, b2: Param,
    w3: Param, b3: Param,
    w4: Param, b4: Param,
}

impl FlowModel {
    fn new() -> Self {
        Self {
            wt: Param::new(C::init_uniform(D * T_DIM, 0.15, 0x2110)),
            bt: Param::new(vec![0.0; D]),
            w1: Param::new(C::init_uniform(H * D, 0.06, 0x2111)),
            b1: Param::new(vec![0.0; H]),
            w2: Param::new(C::init_uniform(D * H, 0.04, 0x2112)),
            b2: Param::new(vec![0.0; D]),
            w3: Param::new(C::init_uniform(H * D, 0.06, 0x2113)),
            b3: Param::new(vec![0.0; H]),
            w4: Param::new(C::init_uniform(D * H, 0.04, 0x2114)),
            b4: Param::new(vec![0.0; D]),
        }
    }

    fn v_field_1d(
        &self, z: &[f32], te: &[f32; T_DIM],
        c: &mut [f32], u0: &mut [f32], h1: &mut [f32], u1: &mut [f32], h2: &mut [f32], out: &mut [f32],
    ) {
        C::gemv_nt(&self.wt.w, te, Some(&self.bt.w), c, D, T_DIM, 1);
        for i in 0..D { c[i] = C::silu(c[i]); u0[i] = z[i] + c[i]; }
        C::gemv_nt(&self.w1.w, u0, Some(&self.b1.w), h1, H, D, 1);
        for v in h1.iter_mut() { *v = C::silu(*v); }
        C::gemv_nt(&self.w2.w, h1, Some(&self.b2.w), u1, D, H, 1);
        for i in 0..D { u1[i] += u0[i] + c[i]; }
        C::gemv_nt(&self.w3.w, u1, Some(&self.b3.w), h2, H, D, 1);
        for v in h2.iter_mut() { *v = C::silu(*v); }
        C::gemv_nt(&self.w4.w, h2, Some(&self.b4.w), out, D, H, 1);
    }

    fn v_field_batch(
        &self, z: &[f32], b: usize, te: &[f32; T_DIM], n_threads: usize,
        ct_pre: &mut [f32], c: &mut [f32], u0: &mut [f32],
        a1: &mut [f32], h1: &mut [f32], u1: &mut [f32],
        a2: &mut [f32], h2: &mut [f32], v_out: &mut [f32],
    ) {
        C::gemv_nt(&self.wt.w, te, Some(&self.bt.w), ct_pre, D, T_DIM, 1);
        for i in 0..D { c[i] = C::silu(ct_pre[i]); }
        for bi in 0..b {
            for i in 0..D { u0[bi * D + i] = z[bi * D + i] + c[i]; }
        }
        C::gemm_nt(u0, &self.w1.w, Some(&self.b1.w), a1, b, D, H, n_threads);
        for i in 0..b * H { h1[i] = C::silu(a1[i]); }
        C::gemm_nt(h1, &self.w2.w, Some(&self.b2.w), u1, b, H, D, n_threads);
        for bi in 0..b {
            for i in 0..D { u1[bi * D + i] += u0[bi * D + i] + c[i]; }
        }
        C::gemm_nt(u1, &self.w3.w, Some(&self.b3.w), a2, b, D, H, n_threads);
        for i in 0..b * H { h2[i] = C::silu(a2[i]); }
        C::gemm_nt(h2, &self.w4.w, Some(&self.b4.w), v_out, b, H, D, n_threads);
    }
}

fn argmax16(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..16 { if v[i] > v[best] { best = i; } }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let mut mdl = FlowModel::new();
    let mut te_tab = [[0.0_f32; T_DIM]; STEPS + 1];
    for s in 0..=STEPS { te_tab[s] = make_time_emb((s as f64) / (STEPS as f64)); }

    let z_b1 = C::init_normal(B1_N * D, 0.8, 0x2101);
    let z_batch = C::init_normal(BATCH * D, 0.8, 0x2102);
    let x1_tr = C::init_normal(BATCH * D, 0.8, 0x2103);
    let x0_tr = C::init_normal(BATCH * D, 0.8, 0x2104);

    // Scratch B=1
    let mut c1 = vec![0.0_f32; D];
    let mut u0_1 = vec![0.0_f32; D];
    let mut h1_1 = vec![0.0_f32; H];
    let mut u1_1 = vec![0.0_f32; D];
    let mut h2_1 = vec![0.0_f32; H];
    let mut z_cur = vec![0.0_f32; D];
    let mut z_pred = vec![0.0_f32; D];
    let mut v0_1 = vec![0.0_f32; D];
    let mut v1_1 = vec![0.0_f32; D];

    // Scratch Batch & Train
    let mut ct_pre = vec![0.0_f32; D];
    let mut cb = vec![0.0_f32; D];
    let mut u0_b = vec![0.0_f32; BATCH * D];
    let mut a1_b = vec![0.0_f32; BATCH * H];
    let mut h1_b = vec![0.0_f32; BATCH * H];
    let mut u1_b = vec![0.0_f32; BATCH * D];
    let mut a2_b = vec![0.0_f32; BATCH * H];
    let mut h2_b = vec![0.0_f32; BATCH * H];
    let mut v0_b = vec![0.0_f32; BATCH * D];
    let mut v1_b = vec![0.0_f32; BATCH * D];
    let mut zb = vec![0.0_f32; BATCH * D];
    let mut zb_pred = vec![0.0_f32; BATCH * D];

    let dt = 1.0_f32 / (STEPS as f32);
    let half_dt = 0.5_f32 / (STEPS as f32);

    let t0 = Instant::now();
    let mut b1_lat = Vec::with_capacity(B1_N);
    let mut h_exact = 0xCBF29CE484222325_u64;
    for i in 0..B1_N {
        let ts = Instant::now();
        z_cur.copy_from_slice(&z_b1[i * D..(i + 1) * D]);
        for s in 0..STEPS {
            mdl.v_field_1d(&z_cur, &te_tab[s], &mut c1, &mut u0_1, &mut h1_1, &mut u1_1, &mut h2_1, &mut v0_1);
            for k in 0..D { z_pred[k] = z_cur[k] + dt * v0_1[k]; }
            mdl.v_field_1d(&z_pred, &te_tab[s + 1], &mut c1, &mut u0_1, &mut h1_1, &mut u1_1, &mut h2_1, &mut v1_1);
            for k in 0..D { z_cur[k] += half_dt * (v0_1[k] + v1_1[k]); }
        }
        b1_lat.push(ts.elapsed().as_secs_f64() * 1e6);
        h_exact = C::fnv1a_u64_step(h_exact, argmax16(&z_cur) as u64);
    }

    let tb = Instant::now();
    for _ in 0..BATCH_REPS {
        zb.copy_from_slice(&z_batch);
        for s in 0..STEPS {
            mdl.v_field_batch(&zb, BATCH, &te_tab[s], n_threads, &mut ct_pre, &mut cb, &mut u0_b, &mut a1_b, &mut h1_b, &mut u1_b, &mut a2_b, &mut h2_b, &mut v0_b);
            for k in 0..BATCH * D { zb_pred[k] = zb[k] + dt * v0_b[k]; }
            mdl.v_field_batch(&zb_pred, BATCH, &te_tab[s + 1], n_threads, &mut ct_pre, &mut cb, &mut u0_b, &mut a1_b, &mut h1_b, &mut u1_b, &mut a2_b, &mut h2_b, &mut v1_b);
            for k in 0..BATCH * D { zb[k] += half_dt * (v0_b[k] + v1_b[k]); }
        }
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1e3;
    for i in 0..BATCH {
        h_exact = C::fnv1a_u64_step(h_exact, argmax16(&zb[i * D..(i + 1) * D]) as u64);
    }
    let batch_norm = C::l2_norm_f64(&zb);

    // Training (Flow-Matching MSE Backprop + AdamW)
    let mut z_t = vec![0.0_f32; BATCH * D];
    let mut dv = vec![0.0_f32; BATCH * D];
    let mut dh2 = vec![0.0_f32; BATCH * H];
    let mut da2 = vec![0.0_f32; BATCH * H];
    let mut du1 = vec![0.0_f32; BATCH * D];
    let mut dh1 = vec![0.0_f32; BATCH * H];
    let mut da1 = vec![0.0_f32; BATCH * H];
    let mut du0 = vec![0.0_f32; BATCH * D];
    let mut dw4 = vec![0.0_f32; D * H]; let mut db4 = vec![0.0_f32; D];
    let mut dw3 = vec![0.0_f32; H * D]; let mut db3 = vec![0.0_f32; H];
    let mut dw2 = vec![0.0_f32; D * H]; let mut db2 = vec![0.0_f32; D];
    let mut dw1 = vec![0.0_f32; H * D]; let mut db1 = vec![0.0_f32; H];
    let mut dwt = vec![0.0_f32; D * T_DIM]; let mut dbt = vec![0.0_f32; D];

    let tt = Instant::now();
    let mut loss_init = 0.0_f64;
    let mut loss_final = 0.0_f64;
    let inv_n = 2.0_f32 / ((BATCH * D) as f32);
    for step in 1..=TRAIN_STEPS {
        let tv = (step as f64) / 7.0_f64;
        let tf = tv as f32;
        let te_s = make_time_emb(tv);
        for i in 0..BATCH * D { z_t[i] = (1.0 - tf) * x0_tr[i] + tf * x1_tr[i]; }
        mdl.v_field_batch(&z_t, BATCH, &te_s, n_threads, &mut ct_pre, &mut cb, &mut u0_b, &mut a1_b, &mut h1_b, &mut u1_b, &mut a2_b, &mut h2_b, &mut v0_b);
        let mut mse = 0.0_f64;
        for i in 0..BATCH * D {
            let d = v0_b[i] - (x1_tr[i] - x0_tr[i]);
            mse += (d as f64) * (d as f64);
            dv[i] = d * inv_n;
        }
        let loss = mse / ((BATCH * D) as f64);
        if step == 1 { loss_init = loss; }
        loss_final = loss;

        C::gemm_tn(&dv, &h2_b, &mut dw4, D, BATCH, H, n_threads);
        db4.fill(0.0);
        for bi in 0..BATCH { for j in 0..D { db4[j] += dv[bi * D + j]; } }
        C::gemm(&dv, &mdl.w4.w, None, &mut dh2, BATCH, D, H, n_threads);
        for i in 0..BATCH * H {
            let s = C::sigmoid(a2_b[i]);
            da2[i] = dh2[i] * (s + a2_b[i] * s * (1.0 - s));
        }
        C::gemm_tn(&da2, &u1_b, &mut dw3, H, BATCH, D, n_threads);
        db3.fill(0.0);
        for bi in 0..BATCH { for j in 0..H { db3[j] += da2[bi * H + j]; } }
        C::gemm(&da2, &mdl.w3.w, None, &mut du1, BATCH, H, D, n_threads);

        C::gemm_tn(&du1, &h1_b, &mut dw2, D, BATCH, H, n_threads);
        db2.fill(0.0);
        for bi in 0..BATCH { for j in 0..D { db2[j] += du1[bi * D + j]; } }
        C::gemm(&du1, &mdl.w2.w, None, &mut dh1, BATCH, D, H, n_threads);
        for i in 0..BATCH * H {
            let s = C::sigmoid(a1_b[i]);
            da1[i] = dh1[i] * (s + a1_b[i] * s * (1.0 - s));
        }
        C::gemm_tn(&da1, &u0_b, &mut dw1, H, BATCH, D, n_threads);
        db1.fill(0.0);
        for bi in 0..BATCH { for j in 0..H { db1[j] += da1[bi * H + j]; } }
        C::gemm(&da1, &mdl.w1.w, None, &mut du0, BATCH, H, D, n_threads);
        for i in 0..BATCH * D { du0[i] += du1[i]; }

        for j in 0..D {
            let mut dc = 0.0_f32;
            for bi in 0..BATCH { dc += du0[bi * D + j] + du1[bi * D + j]; }
            let s = C::sigmoid(ct_pre[j]);
            let dct = dc * (s + ct_pre[j] * s * (1.0 - s));
            dbt[j] = dct;
            for k in 0..T_DIM { dwt[j * T_DIM + k] = dct * te_s[k]; }
        }

        let lr = 3e-3_f32; let wd = 1e-4_f32;
        mdl.wt.step(&dwt, lr, wd, step); mdl.bt.step(&dbt, lr, wd, step);
        mdl.w1.step(&dw1, lr, wd, step); mdl.b1.step(&db1, lr, wd, step);
        mdl.w2.step(&dw2, lr, wd, step); mdl.b2.step(&db2, lr, wd, step);
        mdl.w3.step(&dw3, lr, wd, step); mdl.b3.step(&db3, lr, wd, step);
        mdl.w4.step(&dw4, lr, wd, step); mdl.b4.step(&db4, lr, wd, step);
    }
    let train_ms = tt.elapsed().as_secs_f64() * 1e3;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let exact_str = format!("{h_exact:016x}");
    let chk = C::format_validation(&exact_str, loss_init, loss_final, batch_norm);
    let inf_s = ((elapsed_ms - train_ms) / 1000.0).max(1e-6);
    let throughput = (((B1_N + BATCH * BATCH_REPS) * STEPS) as f64) / inf_s;
    C::print_result(
        "ex21_flow_matching", n_threads, elapsed_ms, &chk,
        C::percentile_us(&mut b1_lat, 50.0),
        C::percentile_us(&mut b1_lat, 99.0),
        batch_ms, train_ms, throughput, "ode-steps/s",
    );
}
