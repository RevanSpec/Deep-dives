//! EX05 — TCN (Causal Dilated Conv1D) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const C_IN: usize = 16;
const CH: usize = 64;
const K_SZ: usize = 3;
const DILATIONS: [usize; 4] = [1, 2, 4, 8];
const N_CLS: usize = 16;
const L_INF: usize = 256;
const B1_N: usize = 32;
const BATCH_B: usize = 16;
const BATCH_REPS: usize = 4;
const TRAIN_B: usize = 8;
const L_TRN: usize = 128;
const TRAIN_STEPS: usize = 4;

fn conv1d_causal_sample(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], cin: usize, cout: usize, l: usize, dil: usize) {
    let d2 = 2 * dil;
    for co in 0..cout {
        let o_row = &mut out[co * l..(co + 1) * l];
        o_row.fill(bias[co]);
        for ci in 0..cin {
            let x_row = &x[ci * l..(ci + 1) * l];
            let wb = (co * cin + ci) * K_SZ;
            let w0 = w[wb];
            let w1 = w[wb + 1];
            let w2 = w[wb + 2];
            C::axpy_f32(w0, x_row, o_row);
            if dil < l {
                C::axpy_f32(w1, &x_row[..l - dil], &mut o_row[dil..l]);
            }
            if d2 < l {
                C::axpy_f32(w2, &x_row[..l - d2], &mut o_row[d2..l]);
            }
        }
    }
}

fn conv1d_causal_fwd(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], b: usize, cin: usize, cout: usize, l: usize, dil: usize, n_threads: usize) {
    let in_s = cin * l;
    let out_s = cout * l;
    if n_threads > 1 && b >= 4 {
        out.par_chunks_mut(out_s).enumerate().for_each(|(bi, o_s)| {
            conv1d_causal_sample(&x[bi * in_s..(bi + 1) * in_s], w, bias, o_s, cin, cout, l, dil);
        });
    } else {
        for bi in 0..b {
            conv1d_causal_sample(&x[bi * in_s..(bi + 1) * in_s], w, bias, &mut out[bi * out_s..(bi + 1) * out_s], cin, cout, l, dil);
        }
    }
}

fn conv1d_causal_bwd(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    dx: &mut [f32],
    dw: &mut [f32],
    db: &mut [f32],
    b: usize,
    cin: usize,
    cout: usize,
    l: usize,
    dil: usize,
) {
    dx.fill(0.0);
    dw.fill(0.0);
    db.fill(0.0);
    let d2 = 2 * dil;
    let in_s = cin * l;
    let out_s = cout * l;
    for bi in 0..b {
        let xb = &x[bi * in_s..(bi + 1) * in_s];
        let dxb = &mut dx[bi * in_s..(bi + 1) * in_s];
        let dyb = &dy[bi * out_s..(bi + 1) * out_s];
        for co in 0..cout {
            let dy_row = &dyb[co * l..(co + 1) * l];
            let mut sb = 0.0_f32;
            for &v in dy_row { sb += v; }
            db[co] += sb;
            for ci in 0..cin {
                let x_row = &xb[ci * l..(ci + 1) * l];
                let dx_row = &mut dxb[ci * l..(ci + 1) * l];
                let wb = (co * cin + ci) * K_SZ;
                let (w0, w1, w2) = (w[wb], w[wb + 1], w[wb + 2]);
                dw[wb] += C::dot_f32(dy_row, x_row);
                C::axpy_f32(w0, dy_row, dx_row);
                if dil < l {
                    dw[wb + 1] += C::dot_f32(&dy_row[dil..l], &x_row[..l - dil]);
                    C::axpy_f32(w1, &dy_row[dil..l], &mut dx_row[..l - dil]);
                }
                if d2 < l {
                    dw[wb + 2] += C::dot_f32(&dy_row[d2..l], &x_row[..l - d2]);
                    C::axpy_f32(w2, &dy_row[d2..l], &mut dx_row[..l - d2]);
                }
            }
        }
    }
}

struct Param { w: Vec<f32>, m: Vec<f32>, v: Vec<f32> }
impl Param {
    fn new(w: Vec<f32>) -> Self { let n = w.len(); Self { w, m: vec![0.0; n], v: vec![0.0; n] } }
    fn step(&mut self, g: &[f32], lr: f32, wd: f32, step: usize) { C::adamw_step(&mut self.w, g, &mut self.m, &mut self.v, lr, wd, step); }
}

struct TcnBlock { dil: usize, w1: Param, b1: Param, w2: Param, b2: Param }
struct TcnCache { h_in: Vec<f32>, z1: Vec<f32>, a1: Vec<f32>, z2: Vec<f32> }

struct TCN {
    w_stem: Param,
    b_stem: Param,
    blocks: Vec<TcnBlock>,
    w_cls: Param,
    b_cls: Param,
}

impl TCN {
    fn new() -> Self {
        let mut blocks = Vec::with_capacity(4);
        for (idx, &dil) in DILATIONS.iter().enumerate() {
            let base = 0x510 + (idx as u64) * 16;
            blocks.push(TcnBlock {
                dil,
                w1: Param::new(C::init_uniform(CH * CH * K_SZ, 0.08, base + 1)),
                b1: Param::new(C::init_uniform(CH, 0.01, base + 2)),
                w2: Param::new(C::init_uniform(CH * CH * K_SZ, 0.08, base + 3)),
                b2: Param::new(C::init_uniform(CH, 0.01, base + 4)),
            });
        }
        Self {
            w_stem: Param::new(C::init_uniform(CH * C_IN, 0.15, 0x501)),
            b_stem: Param::new(C::init_uniform(CH, 0.02, 0x502)),
            blocks,
            w_cls: Param::new(C::init_uniform(N_CLS * CH, 0.12, 0x5F0)),
            b_cls: Param::new(C::init_uniform(N_CLS, 0.02, 0x5F1)),
        }
    }

    fn stem_fwd(&self, x: &[f32], h: &mut [f32], b: usize, l: usize) {
        for bi in 0..b {
            for co in 0..CH {
                let o_row = &mut h[(bi * CH + co) * l..(bi * CH + co + 1) * l];
                o_row.fill(self.b_stem.w[co]);
                for ci in 0..C_IN {
                    let wv = self.w_stem.w[co * C_IN + ci];
                    let xr = &x[(bi * C_IN + ci) * l..(bi * C_IN + ci + 1) * l];
                    for t in 0..l { o_row[t] += wv * xr[t]; }
                }
            }
        }
    }

    fn forward_infer(&self, x: &[f32], b: usize, l: usize, logits: &mut [f32], n_threads: usize) {
        let mut h = vec![0.0_f32; b * CH * l];
        let mut u = vec![0.0_f32; b * CH * l];
        let mut v = vec![0.0_f32; b * CH * l];
        self.stem_fwd(x, &mut h, b, l);
        for blk in &self.blocks {
            conv1d_causal_fwd(&h, &blk.w1.w, &blk.b1.w, &mut u, b, CH, CH, l, blk.dil, n_threads);
            for val in &mut u { if *val < 0.0 { *val = 0.0; } }
            conv1d_causal_fwd(&u, &blk.w2.w, &blk.b2.w, &mut v, b, CH, CH, l, blk.dil, n_threads);
            for i in 0..h.len() {
                let vv = if v[i] > 0.0 { v[i] } else { 0.0 };
                h[i] += 0.5_f32 * vv;
            }
        }
        let mut pooled = vec![0.0_f32; b * CH];
        let inv_l = 1.0_f32 / (l as f32);
        for bi in 0..b {
            for co in 0..CH {
                let row = &h[(bi * CH + co) * l..(bi * CH + co + 1) * l];
                let mut s = 0.0_f32;
                for &val in row { s += val; }
                pooled[bi * CH + co] = s * inv_l;
            }
        }
        C::gemm_nt(&pooled, &self.w_cls.w, Some(&self.b_cls.w), logits, b, CH, N_CLS, n_threads);
    }

    fn train_step(&mut self, x: &[f32], targets: &[usize], step: usize, n_threads: usize) -> f64 {
        let b = TRAIN_B;
        let l = L_TRN;
        let mut h = vec![0.0_f32; b * CH * l];
        self.stem_fwd(x, &mut h, b, l);

        let mut caches = Vec::with_capacity(4);
        for blk in &self.blocks {
            let h_in = h.clone();
            let mut z1 = vec![0.0_f32; b * CH * l];
            conv1d_causal_fwd(&h_in, &blk.w1.w, &blk.b1.w, &mut z1, b, CH, CH, l, blk.dil, n_threads);
            let mut a1 = z1.clone();
            for val in &mut a1 { if *val < 0.0 { *val = 0.0; } }
            let mut z2 = vec![0.0_f32; b * CH * l];
            conv1d_causal_fwd(&a1, &blk.w2.w, &blk.b2.w, &mut z2, b, CH, CH, l, blk.dil, n_threads);
            for i in 0..h.len() {
                let a2 = if z2[i] > 0.0 { z2[i] } else { 0.0 };
                h[i] = h_in[i] + 0.5_f32 * a2;
            }
            caches.push(TcnCache { h_in, z1, a1, z2 });
        }

        let mut pooled = vec![0.0_f32; b * CH];
        let inv_l = 1.0_f32 / (l as f32);
        for bi in 0..b {
            for co in 0..CH {
                let mut s = 0.0_f32;
                for t in 0..l { s += h[(bi * CH + co) * l + t]; }
                pooled[bi * CH + co] = s * inv_l;
            }
        }
        let mut logits = vec![0.0_f32; b * N_CLS];
        C::gemm_nt(&pooled, &self.w_cls.w, Some(&self.b_cls.w), &mut logits, b, CH, N_CLS, n_threads);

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
                if j == targets[i] {
                    loss -= (p as f64).max(1e-12).ln();
                    drow[j] = (p - 1.0_f32) * inv_b;
                } else {
                    drow[j] = p * inv_b;
                }
            }
        }
        loss /= b as f64;

        let mut dw_cls = vec![0.0_f32; N_CLS * CH];
        C::gemm_tn(&dlogits, &pooled, &mut dw_cls, N_CLS, b, CH, n_threads);
        let mut db_cls = vec![0.0_f32; N_CLS];
        for i in 0..b { for j in 0..N_CLS { db_cls[j] += dlogits[i * N_CLS + j]; } }
        let mut dpooled = vec![0.0_f32; b * CH];
        C::gemm(&dlogits, &self.w_cls.w, None, &mut dpooled, b, N_CLS, CH, n_threads);

        let mut dh = vec![0.0_f32; b * CH * l];
        for bi in 0..b {
            for co in 0..CH {
                let v = dpooled[bi * CH + co] * inv_l;
                dh[(bi * CH + co) * l..(bi * CH + co + 1) * l].fill(v);
            }
        }

        let lr = 2e-3_f32;
        let wd = 1e-3_f32;
        let mut dz2 = vec![0.0_f32; b * CH * l];
        let mut da1 = vec![0.0_f32; b * CH * l];
        let mut dz1 = vec![0.0_f32; b * CH * l];
        let mut dh_br = vec![0.0_f32; b * CH * l];
        let mut dw2 = vec![0.0_f32; CH * CH * K_SZ];
        let mut db2 = vec![0.0_f32; CH];
        let mut dw1 = vec![0.0_f32; CH * CH * K_SZ];
        let mut db1 = vec![0.0_f32; CH];

        for idx in (0..4).rev() {
            let c = &caches[idx];
            let dil = self.blocks[idx].dil;
            for i in 0..dh.len() {
                dz2[i] = if c.z2[i] > 0.0 { 0.5_f32 * dh[i] } else { 0.0 };
            }
            conv1d_causal_bwd(&dz2, &c.a1, &self.blocks[idx].w2.w, &mut da1, &mut dw2, &mut db2, b, CH, CH, l, dil);
            for i in 0..dh.len() {
                dz1[i] = if c.z1[i] > 0.0 { da1[i] } else { 0.0 };
            }
            conv1d_causal_bwd(&dz1, &c.h_in, &self.blocks[idx].w1.w, &mut dh_br, &mut dw1, &mut db1, b, CH, CH, l, dil);
            for i in 0..dh.len() { dh[i] += dh_br[i]; }
            self.blocks[idx].w1.step(&dw1, lr, wd, step);
            self.blocks[idx].b1.step(&db1, lr, wd, step);
            self.blocks[idx].w2.step(&dw2, lr, wd, step);
            self.blocks[idx].b2.step(&db2, lr, wd, step);
        }

        let mut dw_stem = vec![0.0_f32; CH * C_IN];
        let mut db_stem = vec![0.0_f32; CH];
        for bi in 0..b {
            for co in 0..CH {
                let dhr = &dh[(bi * CH + co) * l..(bi * CH + co + 1) * l];
                let mut sb = 0.0_f32;
                for &v in dhr { sb += v; }
                db_stem[co] += sb;
                for ci in 0..C_IN {
                    let xr = &x[(bi * C_IN + ci) * l..(bi * C_IN + ci + 1) * l];
                    dw_stem[co * C_IN + ci] += C::dot_f32(dhr, xr);
                }
            }
        }
        self.w_stem.step(&dw_stem, lr, wd, step);
        self.b_stem.step(&db_stem, lr, wd, step);
        self.w_cls.step(&dw_cls, lr, wd, step);
        self.b_cls.step(&db_cls, lr, wd, step);
        loss
    }
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    let mut bv = row[0];
    for i in 1..row.len() { if row[i] > bv { bv = row[i]; best = i; } }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let mut model = TCN::new();
    let x_b1 = C::init_uniform(B1_N * C_IN * L_INF, 1.0, 0x701);
    let x_batch = C::init_uniform(BATCH_B * C_IN * L_INF, 1.0, 0x702);
    let x_train = C::init_uniform(TRAIN_B * C_IN * L_TRN, 1.0, 0x703);
    let y_train: Vec<usize> = (0..TRAIN_B).map(|i| (i * 5 + 1) % N_CLS).collect();

    let t0 = Instant::now();

    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut log1 = vec![0.0_f32; N_CLS];
    for i in 0..B1_N {
        let ts = Instant::now();
        model.forward_infer(&x_b1[i * C_IN * L_INF..(i + 1) * C_IN * L_INF], 1, L_INF, &mut log1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&log1) as u64);
    }

    let tb = Instant::now();
    let mut logb = vec![0.0_f32; BATCH_B * N_CLS];
    for _ in 0..BATCH_REPS {
        model.forward_infer(&x_batch, BATCH_B, L_INF, &mut logb, n_threads);
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B {
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * N_CLS..(i + 1) * N_CLS]) as u64);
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
    let throughput = ((BATCH_B * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex05_tcn_conv1d", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, train_ms, throughput, "signals/s");
}
