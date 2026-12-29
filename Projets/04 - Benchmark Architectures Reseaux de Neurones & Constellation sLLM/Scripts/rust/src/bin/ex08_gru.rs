//! EX08 — GRU 2 Couches + Streaming O(1) + BPTT + AdamW (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use std::time::Instant;

const IN_D: usize = 64;
const H: usize = 192;
const N_CLS: usize = 16;
const L_INF: usize = 64;
const B1_N: usize = 32;
const BATCH_B: usize = 16;
const BATCH_REPS: usize = 4;
const TRAIN_B: usize = 8;
const L_TRN: usize = 32;
const TRAIN_STEPS: usize = 4;

struct Param { w: Vec<f32>, m: Vec<f32>, v: Vec<f32> }
impl Param {
    fn new(w: Vec<f32>) -> Self { let n = w.len(); Self { w, m: vec![0.0; n], v: vec![0.0; n] } }
    fn step_clip(&mut self, g: &[f32], lr: f32, wd: f32, step: usize) {
        let mut gc = vec![0.0_f32; g.len()];
        for i in 0..g.len() { gc[i] = g[i].clamp(-5.0, 5.0); }
        C::adamw_step(&mut self.w, &gc, &mut self.m, &mut self.v, lr, wd, step);
    }
}

struct StepCache { h_prev: Vec<f32>, r: Vec<f32>, z: Vec<f32>, n: Vec<f32>, nh: Vec<f32> }

struct GRULayer {
    in_d: usize,
    h_d: usize,
    w_ih: Param,
    b_ih: Param,
    w_hh: Param,
    b_hh: Param,
}

impl GRULayer {
    fn new(in_d: usize, h_d: usize, seed: u64) -> Self {
        let sc_x = 0.12_f32 / ((in_d as f32) / 64.0).sqrt();
        let sc_h = 0.08_f32 / ((h_d as f32) / 192.0).sqrt();
        Self {
            in_d,
            h_d,
            w_ih: Param::new(C::init_uniform(3 * h_d * in_d, sc_x, seed + 1)),
            b_ih: Param::new(C::init_uniform(3 * h_d, 0.02, seed + 2)),
            w_hh: Param::new(C::init_uniform(3 * h_d * h_d, sc_h, seed + 3)),
            b_hh: Param::new(C::init_uniform(3 * h_d, 0.02, seed + 4)),
        }
    }

    fn forward_seq(&self, x_seq: &[f32], l: usize, b: usize, save_cache: bool, n_threads: usize) -> (Vec<f32>, Vec<StepCache>) {
        let g3 = 3 * self.h_d;
        let mut gx_all = vec![0.0_f32; l * b * g3];
        C::gemm_nt(x_seq, &self.w_ih.w, Some(&self.b_ih.w), &mut gx_all, l * b, self.in_d, g3, n_threads);

        let mut h = vec![0.0_f32; b * self.h_d];
        let mut gh = vec![0.0_f32; b * g3];
        let mut out = vec![0.0_f32; l * b * self.h_d];
        let mut caches = if save_cache { Vec::with_capacity(l) } else { Vec::new() };

        for t in 0..l {
            C::gemm_nt(&h, &self.w_hh.w, Some(&self.b_hh.w), &mut gh, b, self.h_d, g3, n_threads);
            let gx_t = &gx_all[t * b * g3..(t + 1) * b * g3];
            let mut h_new = vec![0.0_f32; b * self.h_d];
            let mut r_v = if save_cache { vec![0.0_f32; b * self.h_d] } else { Vec::new() };
            let mut z_v = if save_cache { vec![0.0_f32; b * self.h_d] } else { Vec::new() };
            let mut n_v = if save_cache { vec![0.0_f32; b * self.h_d] } else { Vec::new() };
            let mut nh_v = if save_cache { vec![0.0_f32; b * self.h_d] } else { Vec::new() };

            for bi in 0..b {
                let hb = bi * self.h_d;
                let gb = bi * g3;
                for j in 0..self.h_d {
                    let rv = C::sigmoid(gx_t[gb + j] + gh[gb + j]);
                    let zv = C::sigmoid(gx_t[gb + self.h_d + j] + gh[gb + self.h_d + j]);
                    let nh = gh[gb + 2 * self.h_d + j];
                    let nv = (gx_t[gb + 2 * self.h_d + j] + rv * nh).tanh();
                    h_new[hb + j] = (1.0_f32 - zv) * nv + zv * h[hb + j];
                    if save_cache {
                        r_v[hb + j] = rv;
                        z_v[hb + j] = zv;
                        n_v[hb + j] = nv;
                        nh_v[hb + j] = nh;
                    }
                }
            }
            if save_cache {
                caches.push(StepCache { h_prev: h, r: r_v, z: z_v, n: n_v, nh: nh_v });
            }
            h = h_new;
            out[t * b * self.h_d..(t + 1) * b * self.h_d].copy_from_slice(&h);
        }
        (out, caches)
    }

    fn backward_and_step(&mut self, d_out: &[f32], x_seq: &[f32], caches: &[StepCache], l: usize, b: usize, lr: f32, wd: f32, step: usize, n_threads: usize) -> Vec<f32> {
        let g3 = 3 * self.h_d;
        let mut dw_ih = vec![0.0_f32; g3 * self.in_d];
        let mut db_ih = vec![0.0_f32; g3];
        let mut dw_hh = vec![0.0_f32; g3 * self.h_d];
        let mut db_hh = vec![0.0_f32; g3];
        let mut dx_seq = vec![0.0_f32; l * b * self.in_d];
        let mut dh_next = vec![0.0_f32; b * self.h_d];

        let mut dgx = vec![0.0_f32; b * g3];
        let mut dgh = vec![0.0_f32; b * g3];
        let mut tmp_dw_ih = vec![0.0_f32; g3 * self.in_d];
        let mut tmp_dw_hh = vec![0.0_f32; g3 * self.h_d];
        let mut dh_hh = vec![0.0_f32; b * self.h_d];

        for t in (0..l).rev() {
            let c = &caches[t];
            let do_t = &d_out[t * b * self.h_d..(t + 1) * b * self.h_d];
            let mut dh_dir = vec![0.0_f32; b * self.h_d];
            for bi in 0..b {
                let hb = bi * self.h_d;
                let gb = bi * g3;
                for j in 0..self.h_d {
                    let dhv = do_t[hb + j] + dh_next[hb + j];
                    let rv = c.r[hb + j];
                    let zv = c.z[hb + j];
                    let nv = c.n[hb + j];
                    let nh = c.nh[hb + j];
                    let hp = c.h_prev[hb + j];
                    let dz = dhv * (hp - nv) * zv * (1.0_f32 - zv);
                    let dn = dhv * (1.0_f32 - zv) * (1.0_f32 - nv * nv);
                    let dr = dn * nh * rv * (1.0_f32 - rv);
                    dgx[gb + j] = dr;
                    dgh[gb + j] = dr;
                    dgx[gb + self.h_d + j] = dz;
                    dgh[gb + self.h_d + j] = dz;
                    dgx[gb + 2 * self.h_d + j] = dn;
                    dgh[gb + 2 * self.h_d + j] = dn * rv;
                    dh_dir[hb + j] = dhv * zv;
                }
            }
            let xt = &x_seq[t * b * self.in_d..(t + 1) * b * self.in_d];
            C::gemm_tn(&dgx, xt, &mut tmp_dw_ih, g3, b, self.in_d, n_threads);
            C::gemm_tn(&dgh, &c.h_prev, &mut tmp_dw_hh, g3, b, self.h_d, n_threads);
            for i in 0..dw_ih.len() { dw_ih[i] += tmp_dw_ih[i]; }
            for i in 0..dw_hh.len() { dw_hh[i] += tmp_dw_hh[i]; }
            for bi in 0..b {
                for j in 0..g3 {
                    db_ih[j] += dgx[bi * g3 + j];
                    db_hh[j] += dgh[bi * g3 + j];
                }
            }
            C::gemm(&dgx, &self.w_ih.w, None, &mut dx_seq[t * b * self.in_d..(t + 1) * b * self.in_d], b, g3, self.in_d, n_threads);
            C::gemm(&dgh, &self.w_hh.w, None, &mut dh_hh, b, g3, self.h_d, n_threads);
            for i in 0..b * self.h_d { dh_next[i] = dh_dir[i] + dh_hh[i]; }
        }
        self.w_ih.step_clip(&dw_ih, lr, wd, step);
        self.b_ih.step_clip(&db_ih, lr, wd, step);
        self.w_hh.step_clip(&dw_hh, lr, wd, step);
        self.b_hh.step_clip(&db_hh, lr, wd, step);
        dx_seq
    }
}

struct GRUModel {
    l1: GRULayer,
    l2: GRULayer,
    w_cls: Param,
    b_cls: Param,
}

impl GRUModel {
    fn new() -> Self {
        Self {
            l1: GRULayer::new(IN_D, H, 0xC10),
            l2: GRULayer::new(H, H, 0xC20),
            w_cls: Param::new(C::init_uniform(N_CLS * H, 0.12, 0xCF0)),
            b_cls: Param::new(C::init_uniform(N_CLS, 0.02, 0xCF1)),
        }
    }

    fn forward_infer(&self, x_seq: &[f32], l: usize, b: usize, logits: &mut [f32], n_threads: usize) {
        let (h1, _) = self.l1.forward_seq(x_seq, l, b, false, n_threads);
        let (h2, _) = self.l2.forward_seq(&h1, l, b, false, n_threads);
        let last = &h2[(l - 1) * b * H..l * b * H];
        C::gemm_nt(last, &self.w_cls.w, Some(&self.b_cls.w), logits, b, H, N_CLS, n_threads);
    }

    fn train_step(&mut self, x_seq: &[f32], targets: &[usize], step: usize, n_threads: usize) -> f64 {
        let l = L_TRN;
        let b = TRAIN_B;
        let (h1, c1) = self.l1.forward_seq(x_seq, l, b, true, n_threads);
        let (h2, c2) = self.l2.forward_seq(&h1, l, b, true, n_threads);
        let last = &h2[(l - 1) * b * H..l * b * H];
        let mut logits = vec![0.0_f32; b * N_CLS];
        C::gemm_nt(last, &self.w_cls.w, Some(&self.b_cls.w), &mut logits, b, H, N_CLS, n_threads);

        let mut dlogits = vec![0.0_f32; b * N_CLS];
        let mut loss = 0.0_f64;
        let inv_b = 1.0_f32 / (b as f32);
        for i in 0..b {
            let row = &logits[i * N_CLS..(i + 1) * N_CLS];
            let drow = &mut dlogits[i * N_CLS..(i + 1) * N_CLS];
            let mut mx = row[0];
            for j in 1..N_CLS { if row[j] > mx { mx = row[j]; } }
            let mut s = 0.0_f32;
            for j in 0..N_CLS { let e = (row[j] - mx).exp(); drow[j] = e; s += e; }
            let inv_s = 1.0_f32 / s;
            for j in 0..N_CLS {
                let p = drow[j] * inv_s;
                if j == targets[i] { loss -= (p as f64).max(1e-12).ln(); drow[j] = (p - 1.0_f32) * inv_b; }
                else { drow[j] = p * inv_b; }
            }
        }
        loss /= b as f64;

        let lr = 3e-3_f32;
        let wd = 1e-3_f32;
        let mut dw_cls = vec![0.0_f32; N_CLS * H];
        C::gemm_tn(&dlogits, last, &mut dw_cls, N_CLS, b, H, n_threads);
        let mut db_cls = vec![0.0_f32; N_CLS];
        for i in 0..b { for j in 0..N_CLS { db_cls[j] += dlogits[i * N_CLS + j]; } }
        let mut dh2_seq = vec![0.0_f32; l * b * H];
        C::gemm(&dlogits, &self.w_cls.w, None, &mut dh2_seq[(l - 1) * b * H..l * b * H], b, N_CLS, H, n_threads);

        let dh1_seq = self.l2.backward_and_step(&dh2_seq, &h1, &c2, l, b, lr, wd, step, n_threads);
        let _ = self.l1.backward_and_step(&dh1_seq, x_seq, &c1, l, b, lr, wd, step, n_threads);
        self.w_cls.step_clip(&dw_cls, lr, wd, step);
        self.b_cls.step_clip(&db_cls, lr, wd, step);
        loss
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

    let mut model = GRUModel::new();
    let x_b1 = C::init_uniform(B1_N * L_INF * IN_D, 1.0, 0xD01);
    let x_batch = C::init_uniform(L_INF * BATCH_B * IN_D, 1.0, 0xD02);
    let x_train = C::init_uniform(L_TRN * TRAIN_B * IN_D, 1.0, 0xD03);
    let y_train: Vec<usize> = (0..TRAIN_B).map(|i| (i * 5 + 3) % N_CLS).collect();

    let t0 = Instant::now();
    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut log1 = vec![0.0_f32; N_CLS];
    for i in 0..B1_N {
        let ts = Instant::now();
        model.forward_infer(&x_b1[i * L_INF * IN_D..(i + 1) * L_INF * IN_D], L_INF, 1, &mut log1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&log1) as u64);
    }

    let tb = Instant::now();
    let mut logb = vec![0.0_f32; BATCH_B * N_CLS];
    for _ in 0..BATCH_REPS { model.forward_infer(&x_batch, L_INF, BATCH_B, &mut logb, n_threads); }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B { exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * N_CLS..(i + 1) * N_CLS]) as u64); }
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
    let throughput = ((BATCH_B * BATCH_REPS * L_INF) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex08_gru", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, train_ms, throughput, "steps/s");
}
