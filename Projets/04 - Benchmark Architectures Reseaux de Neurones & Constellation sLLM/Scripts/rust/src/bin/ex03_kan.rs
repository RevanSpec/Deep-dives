//! EX03 — KAN (Kolmogorov-Arnold Network à B-Splines cubiques) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const D0: usize = 32;
const D1: usize = 32;
const D2: usize = 16;
const D3: usize = 8;
const G: usize = 8;
const K_DEG: usize = 3;
const M_BASIS: usize = G + K_DEG; // 11
const H_STEP: f32 = 2.0 / (G as f32); // 0.25
const T0_KNOT: f32 = -1.0 - (K_DEG as f32) * H_STEP; // -1.75

const B1_N: usize = 64;
const BATCH_B: usize = 64;
const BATCH_REPS: usize = 8;
const TRAIN_B: usize = 32;
const TRAIN_STEPS: usize = 6;

fn eval_bspline_and_silu_row(
    x_row: &[f32],
    silu_row: &mut [f32],
    dsilu_row: &mut [f32],
    basis_row: &mut [f32],
    dbasis_row: &mut [f32],
) {
    let d = x_row.len();
    let h = H_STEP;
    let inv_h = 1.0_f32 / h;
    let inv_2h = 0.5_f32 * inv_h;
    let inv_3h = (1.0_f32 / 3.0_f32) * inv_h;
    let t0 = T0_KNOT;

    let mut b0 = [0.0_f32; 14];
    let mut b1 = [0.0_f32; 13];
    let mut b2 = [0.0_f32; 12];

    for j in 0..d {
        let xv = x_row[j];
        let sig = C::sigmoid(xv);
        silu_row[j] = xv * sig;
        dsilu_row[j] = sig * (1.0_f32 + xv * (1.0_f32 - sig));

        let (xc, ir) = if xv < -1.0_f32 {
            (-1.0_f32, 0.0_f32)
        } else if xv >= 0.999999_f32 {
            (0.999999_f32, 0.0_f32)
        } else {
            (xv, 1.0_f32)
        };

        for m in 0..14 {
            let tm = t0 + (m as f32) * h;
            b0[m] = if xc >= tm && xc < tm + h { 1.0 } else { 0.0 };
        }
        for m in 0..13 {
            let tm = t0 + (m as f32) * h;
            b1[m] = (xc - tm) * inv_h * b0[m] + (tm + 2.0 * h - xc) * inv_h * b0[m + 1];
        }
        for m in 0..12 {
            let tm = t0 + (m as f32) * h;
            b2[m] = (xc - tm) * inv_2h * b1[m] + (tm + 3.0 * h - xc) * inv_2h * b1[m + 1];
        }
        let off = j * M_BASIS;
        for m in 0..M_BASIS {
            let tm = t0 + (m as f32) * h;
            basis_row[off + m] = (xc - tm) * inv_3h * b2[m] + (tm + 4.0 * h - xc) * inv_3h * b2[m + 1];
            dbasis_row[off + m] = (b2[m] - b2[m + 1]) * inv_h * ir;
        }
    }
}

fn eval_bspline_and_silu(
    x: &[f32],
    b: usize,
    d: usize,
    silu: &mut [f32],
    dsilu: &mut [f32],
    basis: &mut [f32],
    dbasis: &mut [f32],
    n_threads: usize,
) {
    let bm = d * M_BASIS;
    if n_threads > 1 && b * d >= 8192 {
        silu.par_chunks_mut(d)
            .zip(dsilu.par_chunks_mut(d))
            .zip(basis.par_chunks_mut(bm))
            .zip(dbasis.par_chunks_mut(bm))
            .enumerate()
            .for_each(|(i, (((sr, dsr), br), dbr))| {
                eval_bspline_and_silu_row(&x[i * d..(i + 1) * d], sr, dsr, br, dbr);
            });
    } else {
        for i in 0..b {
            eval_bspline_and_silu_row(
                &x[i * d..(i + 1) * d],
                &mut silu[i * d..(i + 1) * d],
                &mut dsilu[i * d..(i + 1) * d],
                &mut basis[i * bm..(i + 1) * bm],
                &mut dbasis[i * bm..(i + 1) * bm],
            );
        }
    }
}

struct KANCache {
    silu: Vec<f32>,
    dsilu: Vec<f32>,
    basis: Vec<f32>,
    dbasis: Vec<f32>,
}

struct KANLayer {
    in_d: usize,
    out_d: usize,
    w_base: Vec<f32>,
    coeff: Vec<f32>,
    bias: Vec<f32>,
    m_wb: Vec<f32>,
    v_wb: Vec<f32>,
    m_c: Vec<f32>,
    v_c: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
}

impl KANLayer {
    fn new(in_d: usize, out_d: usize, seed: u64) -> Self {
        let scale = 0.45_f32 / (in_d as f32).sqrt();
        let wb = C::init_uniform(out_d * in_d, scale, seed);
        let c = C::init_uniform(out_d * in_d * M_BASIS, scale * 0.5, seed + 1);
        let b = C::init_uniform(out_d, 0.02, seed + 2);
        Self {
            in_d,
            out_d,
            m_wb: vec![0.0; wb.len()],
            v_wb: vec![0.0; wb.len()],
            m_c: vec![0.0; c.len()],
            v_c: vec![0.0; c.len()],
            m_b: vec![0.0; b.len()],
            v_b: vec![0.0; b.len()],
            w_base: wb,
            coeff: c,
            bias: b,
        }
    }

    fn forward(&self, x: &[f32], b: usize, n_threads: usize) -> (Vec<f32>, KANCache) {
        let mut silu = vec![0.0_f32; b * self.in_d];
        let mut dsilu = vec![0.0_f32; b * self.in_d];
        let mut basis = vec![0.0_f32; b * self.in_d * M_BASIS];
        let mut dbasis = vec![0.0_f32; b * self.in_d * M_BASIS];
        eval_bspline_and_silu(x, b, self.in_d, &mut silu, &mut dsilu, &mut basis, &mut dbasis, n_threads);

        let mut y = vec![0.0_f32; b * self.out_d];
        let mut y_sp = vec![0.0_f32; b * self.out_d];
        C::gemm_nt(&silu, &self.w_base, Some(&self.bias), &mut y, b, self.in_d, self.out_d, n_threads);
        C::gemm_nt(&basis, &self.coeff, None, &mut y_sp, b, self.in_d * M_BASIS, self.out_d, n_threads);
        for i in 0..y.len() {
            y[i] += y_sp[i];
        }
        (y, KANCache { silu, dsilu, basis, dbasis })
    }

    fn backward_and_step(&mut self, dy: &[f32], cache: &KANCache, b: usize, lr: f32, wd: f32, step: usize, n_threads: usize) -> Vec<f32> {
        let bm = self.in_d * M_BASIS;
        let mut d_wb = vec![0.0_f32; self.out_d * self.in_d];
        let mut d_c = vec![0.0_f32; self.out_d * bm];
        let mut d_b = vec![0.0_f32; self.out_d];
        C::gemm_tn(dy, &cache.silu, &mut d_wb, self.out_d, b, self.in_d, n_threads);
        C::gemm_tn(dy, &cache.basis, &mut d_c, self.out_d, b, bm, n_threads);
        for i in 0..b {
            for j in 0..self.out_d {
                d_b[j] += dy[i * self.out_d + j];
            }
        }
        let mut d_silu = vec![0.0_f32; b * self.in_d];
        let mut d_basis = vec![0.0_f32; b * bm];
        C::gemm(dy, &self.w_base, None, &mut d_silu, b, self.out_d, self.in_d, n_threads);
        C::gemm(dy, &self.coeff, None, &mut d_basis, b, self.out_d, bm, n_threads);

        let mut dx = vec![0.0_f32; b * self.in_d];
        for i in 0..b {
            for j in 0..self.in_d {
                let mut s = d_silu[i * self.in_d + j] * cache.dsilu[i * self.in_d + j];
                let off = i * bm + j * M_BASIS;
                for m in 0..M_BASIS {
                    s += d_basis[off + m] * cache.dbasis[off + m];
                }
                dx[i * self.in_d + j] = s;
            }
        }
        C::adamw_step(&mut self.w_base, &d_wb, &mut self.m_wb, &mut self.v_wb, lr, wd, step);
        C::adamw_step(&mut self.coeff, &d_c, &mut self.m_c, &mut self.v_c, lr, wd, step);
        C::adamw_step(&mut self.bias, &d_b, &mut self.m_b, &mut self.v_b, lr, wd, step);
        dx
    }
}

struct KAN {
    layers: Vec<KANLayer>,
}

impl KAN {
    fn new() -> Self {
        Self {
            layers: vec![
                KANLayer::new(D0, D1, 0x410),
                KANLayer::new(D1, D2, 0x420),
                KANLayer::new(D2, D3, 0x430),
            ],
        }
    }

    fn forward_infer(&self, x: &[f32], b: usize, n_threads: usize) -> Vec<f32> {
        let mut h = x.to_vec();
        for lyr in &self.layers {
            let (next_h, _) = lyr.forward(&h, b, n_threads);
            h = next_h;
        }
        h
    }

    fn train_step(&mut self, x: &[f32], target: &[f32], b: usize, step: usize, n_threads: usize) -> f64 {
        let mut h = x.to_vec();
        let mut caches = Vec::with_capacity(self.layers.len());
        for lyr in &self.layers {
            let (next_h, c) = lyr.forward(&h, b, n_threads);
            h = next_h;
            caches.push(c);
        }
        let n_el = h.len();
        let mut loss = 0.0_f64;
        let mut dy = vec![0.0_f32; n_el];
        let scale = 2.0_f32 / (n_el as f32);
        for i in 0..n_el {
            let df = h[i] - target[i];
            loss += (df as f64) * (df as f64);
            dy[i] = scale * df;
        }
        loss /= n_el as f64;
        let lr = 5e-3_f32;
        let wd = 1e-3_f32;
        for l in (0..self.layers.len()).rev() {
            dy = self.layers[l].backward_and_step(&dy, &caches[l], b, lr, wd, step, n_threads);
        }
        loss
    }
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    let mut bv = row[0];
    for i in 1..row.len() {
        if row[i] > bv { bv = row[i]; best = i; }
    }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let mut model = KAN::new();
    let x_b1 = C::init_uniform(B1_N * D0, 0.9, 0x501);
    let x_batch = C::init_uniform(BATCH_B * D0, 0.9, 0x502);
    let x_train = C::init_uniform(TRAIN_B * D0, 0.9, 0x503);
    let y_target = C::init_uniform(TRAIN_B * D3, 0.5, 0x504);

    let t0 = Instant::now();

    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    for i in 0..B1_N {
        let ts = Instant::now();
        let y1 = model.forward_infer(&x_b1[i * D0..(i + 1) * D0], 1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&y1) as u64);
    }

    let tb = Instant::now();
    let mut yb = Vec::new();
    for _ in 0..BATCH_REPS {
        yb = model.forward_infer(&x_batch, BATCH_B, n_threads);
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B {
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&yb[i * D3..(i + 1) * D3]) as u64);
    }
    let batch_norm = C::l2_norm_f64(&yb);

    let tt = Instant::now();
    let mut loss_init = 0.0_f64;
    let mut loss_final = 0.0_f64;
    for step in 1..=TRAIN_STEPS {
        let loss = model.train_step(&x_train, &y_target, TRAIN_B, step, n_threads);
        if step == 1 { loss_init = loss; }
        loss_final = loss;
    }
    let train_ms = tt.elapsed().as_secs_f64() * 1000.0;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, loss_init, loss_final, batch_norm);
    let throughput = ((BATCH_B * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex03_kan", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, train_ms, throughput, "samples/s");
}
