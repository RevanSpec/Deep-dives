//! EX17 — GNN (GCN + GraphSAGE CSR Power-Law + Backprop + AdamW) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const V_NODES: usize = 4096;
const DEG: usize = 12;
const N_EDGES: usize = V_NODES * DEG;
const D: usize = 64;
const N_CLS: usize = 16;
const B1_N: usize = 64;
const FULL_REPS: usize = 4;
const TRAIN_NODES: usize = 512;
const TRAIN_EPOCHS: usize = 8;

struct Param { w: Vec<f32>, m: Vec<f32>, v: Vec<f32> }
impl Param {
    fn new(w: Vec<f32>) -> Self { let n = w.len(); Self { w, m: vec![0.0; n], v: vec![0.0; n] } }
    fn step(&mut self, g: &[f32], lr: f32, wd: f32, step: usize) { C::adamw_step(&mut self.w, g, &mut self.m, &mut self.v, lr, wd, step); }
}

fn build_powerlaw_csr(seed: u64) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut row_ptr = vec![0usize; V_NODES + 1];
    let mut col_idx = vec![0usize; N_EDGES];
    let mut state = seed;
    for u in 0..V_NODES {
        row_ptr[u] = u * DEG;
        let base = u * DEG;
        col_idx[base] = u;
        for e in 1..DEG {
            let r = C::splitmix64(&mut state);
            col_idx[base + e] = if e < 4 { (r % 64) as usize } else { (r % (V_NODES as u64)) as usize };
        }
    }
    row_ptr[V_NODES] = N_EDGES;
    let mut deg_in = vec![0usize; V_NODES];
    for &v in &col_idx { deg_in[v] += 1; }
    let mut t_row_ptr = vec![0usize; V_NODES + 1];
    for v in 0..V_NODES { t_row_ptr[v + 1] = t_row_ptr[v] + deg_in[v]; }
    let mut t_col_idx = vec![0usize; N_EDGES];
    let mut cur = t_row_ptr[..V_NODES].to_vec();
    for u in 0..V_NODES {
        for e in row_ptr[u]..row_ptr[u + 1] {
            let v = col_idx[e];
            t_col_idx[cur[v]] = u;
            cur[v] += 1;
        }
    }
    (row_ptr, col_idx, t_row_ptr, t_col_idx)
}

fn spmm_csr_mean(row_ptr: &[usize], col_idx: &[usize], h: &[f32], out: &mut [f32], n_threads: usize) {
    let inv_deg = 1.0_f32 / (DEG as f32);
    if n_threads > 1 {
        let chunk = (V_NODES / n_threads).max(128);
        out.par_chunks_mut(chunk * D).enumerate().for_each(|(ci, oc)| {
            let u0 = ci * chunk;
            let rows = oc.len() / D;
            oc.fill(0.0);
            for dr in 0..rows {
                let u = u0 + dr;
                let or = &mut oc[dr * D..(dr + 1) * D];
                for e in row_ptr[u]..row_ptr[u + 1] {
                    let nb = col_idx[e];
                    let nr = &h[nb * D..(nb + 1) * D];
                    for f in 0..D { or[f] += nr[f]; }
                }
                for f in 0..D { or[f] *= inv_deg; }
            }
        });
    } else {
        out.fill(0.0);
        for u in 0..V_NODES {
            let or = &mut out[u * D..(u + 1) * D];
            for e in row_ptr[u]..row_ptr[u + 1] {
                let nb = col_idx[e];
                let nr = &h[nb * D..(nb + 1) * D];
                for f in 0..D { or[f] += nr[f]; }
            }
            for f in 0..D { or[f] *= inv_deg; }
        }
    }
}

fn spmm_csr_transpose(t_row_ptr: &[usize], t_col_idx: &[usize], dh: &[f32], out: &mut [f32], n_threads: usize) {
    let inv_deg = 1.0_f32 / (DEG as f32);
    if n_threads > 1 {
        let chunk = (V_NODES / n_threads).max(128);
        out.par_chunks_mut(chunk * D).enumerate().for_each(|(ci, oc)| {
            let u0 = ci * chunk;
            let rows = oc.len() / D;
            oc.fill(0.0);
            for dr in 0..rows {
                let u = u0 + dr;
                let or = &mut oc[dr * D..(dr + 1) * D];
                for e in t_row_ptr[u]..t_row_ptr[u + 1] {
                    let src = t_col_idx[e];
                    let sr = &dh[src * D..(src + 1) * D];
                    for f in 0..D { or[f] += sr[f]; }
                }
                for f in 0..D { or[f] *= inv_deg; }
            }
        });
    } else {
        out.fill(0.0);
        for u in 0..V_NODES {
            let or = &mut out[u * D..(u + 1) * D];
            for e in t_row_ptr[u]..t_row_ptr[u + 1] {
                let src = t_col_idx[e];
                let sr = &dh[src * D..(src + 1) * D];
                for f in 0..D { or[f] += sr[f]; }
            }
            for f in 0..D { or[f] *= inv_deg; }
        }
    }
}

struct GNNModel {
    w1_s: Param, w1_n: Param, b1: Param,
    w2_s: Param, w2_n: Param, b2: Param,
    w3: Param, b3: Param,
}

impl GNNModel {
    fn new() -> Self {
        Self {
            w1_s: Param::new(C::init_uniform(D * D, 0.14, 0x2401)),
            w1_n: Param::new(C::init_uniform(D * D, 0.14, 0x2402)),
            b1: Param::new(C::init_uniform(D, 0.02, 0x2403)),
            w2_s: Param::new(C::init_uniform(D * D, 0.14, 0x2404)),
            w2_n: Param::new(C::init_uniform(D * D, 0.14, 0x2405)),
            b2: Param::new(C::init_uniform(D, 0.02, 0x2406)),
            w3: Param::new(C::init_uniform(N_CLS * D, 0.16, 0x2407)),
            b3: Param::new(C::init_uniform(N_CLS, 0.02, 0x2408)),
        }
    }

    fn ego_2hop_infer(&self, q_node: usize, row_ptr: &[usize], col_idx: &[usize], h0: &[f32], logits: &mut [f32]) {
        let inv_deg = 1.0_f32 / (DEG as f32);
        let s0 = row_ptr[q_node];
        let mut h1_nbs = [0.0_f32; DEG * D];
        let mut agg = [0.0_f32; D];
        for k in 0..DEG {
            let u1 = col_idx[s0 + k];
            agg.fill(0.0);
            let e0 = row_ptr[u1];
            for j in 0..DEG {
                let nb2 = col_idx[e0 + j];
                let nr = &h0[nb2 * D..(nb2 + 1) * D];
                for f in 0..D { agg[f] += nr[f]; }
            }
            for f in 0..D { agg[f] *= inv_deg; }
            let h0u = &h0[u1 * D..(u1 + 1) * D];
            for o in 0..D {
                let acc = self.b1.w[o]
                    + C::dot_f32(h0u, &self.w1_s.w[o * D..(o + 1) * D])
                    + C::dot_f32(&agg, &self.w1_n.w[o * D..(o + 1) * D]);
                h1_nbs[k * D + o] = if acc > 0.0 { acc } else { 0.0 };
            }
        }
        agg.fill(0.0);
        for k in 0..DEG { for f in 0..D { agg[f] += h1_nbs[k * D + f]; } }
        for f in 0..D { agg[f] *= inv_deg; }
        let mut h2_q = [0.0_f32; D];
        let h1q = &h1_nbs[0..D];
        for o in 0..D {
            let acc = self.b2.w[o]
                + C::dot_f32(h1q, &self.w2_s.w[o * D..(o + 1) * D])
                + C::dot_f32(&agg, &self.w2_n.w[o * D..(o + 1) * D]);
            h2_q[o] = if acc > 0.0 { acc } else { 0.0 };
        }
        for c in 0..N_CLS {
            logits[c] = self.b3.w[c] + C::dot_f32(&h2_q, &self.w3.w[c * D..(c + 1) * D]);
        }
    }

    fn forward_full(&self, row_ptr: &[usize], col_idx: &[usize], h0: &[f32], n_threads: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut agg1 = vec![0.0_f32; V_NODES * D];
        spmm_csr_mean(row_ptr, col_idx, h0, &mut agg1, n_threads);
        let mut z1 = vec![0.0_f32; V_NODES * D];
        let mut z1_n = vec![0.0_f32; V_NODES * D];
        C::gemm_nt(h0, &self.w1_s.w, Some(&self.b1.w), &mut z1, V_NODES, D, D, n_threads);
        C::gemm_nt(&agg1, &self.w1_n.w, None, &mut z1_n, V_NODES, D, D, n_threads);
        let mut h1 = vec![0.0_f32; V_NODES * D];
        for i in 0..V_NODES * D { z1[i] += z1_n[i]; h1[i] = if z1[i] > 0.0 { z1[i] } else { 0.0 }; }

        let mut agg2 = vec![0.0_f32; V_NODES * D];
        spmm_csr_mean(row_ptr, col_idx, &h1, &mut agg2, n_threads);
        let mut z2 = vec![0.0_f32; V_NODES * D];
        let mut z2_n = vec![0.0_f32; V_NODES * D];
        C::gemm_nt(&h1, &self.w2_s.w, Some(&self.b2.w), &mut z2, V_NODES, D, D, n_threads);
        C::gemm_nt(&agg2, &self.w2_n.w, None, &mut z2_n, V_NODES, D, D, n_threads);
        let mut h2 = vec![0.0_f32; V_NODES * D];
        for i in 0..V_NODES * D { z2[i] += z2_n[i]; h2[i] = if z2[i] > 0.0 { z2[i] } else { 0.0 }; }

        let mut agg3 = vec![0.0_f32; V_NODES * D];
        spmm_csr_mean(row_ptr, col_idx, &h2, &mut agg3, n_threads);
        let mut logits = vec![0.0_f32; V_NODES * N_CLS];
        C::gemm_nt(&agg3, &self.w3.w, Some(&self.b3.w), &mut logits, V_NODES, D, N_CLS, n_threads);
        (logits, agg1, z1, h1, agg2, z2, h2, agg3)
    }

    fn train_epoch(&mut self, row_ptr: &[usize], col_idx: &[usize], t_rp: &[usize], t_ci: &[usize], h0: &[f32], targets: &[usize], step: usize, n_threads: usize) -> f64 {
        let (logits, agg1, z1, h1, agg2, z2, _h2, agg3) = self.forward_full(row_ptr, col_idx, h0, n_threads);
        let mut dlogits = vec![0.0_f32; V_NODES * N_CLS];
        let mut loss = 0.0_f64;
        let inv_n = 1.0_f32 / (TRAIN_NODES as f32);
        for i in 0..TRAIN_NODES {
            let row = &logits[i * N_CLS..(i + 1) * N_CLS];
            let drow = &mut dlogits[i * N_CLS..(i + 1) * N_CLS];
            let mut mx = row[0];
            for j in 1..N_CLS { if row[j] > mx { mx = row[j]; } }
            let mut s = 0.0_f32;
            for j in 0..N_CLS { let e = (row[j] - mx).exp(); drow[j] = e; s += e; }
            let inv_s = 1.0_f32 / s;
            for j in 0..N_CLS {
                let p = drow[j] * inv_s;
                if j == targets[i] { loss -= (p as f64).max(1e-12).ln(); drow[j] = (p - 1.0_f32) * inv_n; }
                else { drow[j] = p * inv_n; }
            }
        }
        loss /= TRAIN_NODES as f64;

        let mut dw3 = vec![0.0_f32; N_CLS * D];
        C::gemm_tn(&dlogits, &agg3, &mut dw3, N_CLS, V_NODES, D, n_threads);
        let mut db3 = vec![0.0_f32; N_CLS];
        for i in 0..TRAIN_NODES { for j in 0..N_CLS { db3[j] += dlogits[i * N_CLS + j]; } }
        let mut dagg3 = vec![0.0_f32; V_NODES * D];
        C::gemm(&dlogits, &self.w3.w, None, &mut dagg3, V_NODES, N_CLS, D, n_threads);

        let mut dh2 = vec![0.0_f32; V_NODES * D];
        spmm_csr_transpose(t_rp, t_ci, &dagg3, &mut dh2, n_threads);
        let mut dz2 = vec![0.0_f32; V_NODES * D];
        for i in 0..V_NODES * D { dz2[i] = if z2[i] > 0.0 { dh2[i] } else { 0.0 }; }
        let mut dw2_s = vec![0.0_f32; D * D];
        let mut dw2_n = vec![0.0_f32; D * D];
        C::gemm_tn(&dz2, &h1, &mut dw2_s, D, V_NODES, D, n_threads);
        C::gemm_tn(&dz2, &agg2, &mut dw2_n, D, V_NODES, D, n_threads);
        let mut db2 = vec![0.0_f32; D];
        for i in 0..V_NODES { for j in 0..D { db2[j] += dz2[i * D + j]; } }

        let mut dh1 = vec![0.0_f32; V_NODES * D];
        let mut dagg2 = vec![0.0_f32; V_NODES * D];
        let mut dh1_n = vec![0.0_f32; V_NODES * D];
        C::gemm(&dz2, &self.w2_s.w, None, &mut dh1, V_NODES, D, D, n_threads);
        C::gemm(&dz2, &self.w2_n.w, None, &mut dagg2, V_NODES, D, D, n_threads);
        spmm_csr_transpose(t_rp, t_ci, &dagg2, &mut dh1_n, n_threads);
        let mut dz1 = vec![0.0_f32; V_NODES * D];
        for i in 0..V_NODES * D { dz1[i] = if z1[i] > 0.0 { dh1[i] + dh1_n[i] } else { 0.0 }; }

        let mut dw1_s = vec![0.0_f32; D * D];
        let mut dw1_n = vec![0.0_f32; D * D];
        C::gemm_tn(&dz1, h0, &mut dw1_s, D, V_NODES, D, n_threads);
        C::gemm_tn(&dz1, &agg1, &mut dw1_n, D, V_NODES, D, n_threads);
        let mut db1 = vec![0.0_f32; D];
        for i in 0..V_NODES { for j in 0..D { db1[j] += dz1[i * D + j]; } }

        let lr = 5e-3_f32;
        let wd = 1e-3_f32;
        self.w1_s.step(&dw1_s, lr, wd, step); self.w1_n.step(&dw1_n, lr, wd, step); self.b1.step(&db1, lr, wd, step);
        self.w2_s.step(&dw2_s, lr, wd, step); self.w2_n.step(&dw2_n, lr, wd, step); self.b2.step(&db2, lr, wd, step);
        self.w3.step(&dw3, lr, wd, step); self.b3.step(&db3, lr, wd, step);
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

    let (row_ptr, col_idx, t_rp, t_ci) = build_powerlaw_csr(0x2501);
    let h0 = C::init_uniform(V_NODES * D, 1.0, 0x2502);
    let targets: Vec<usize> = (0..TRAIN_NODES).map(|i| (i * 11 + 3) % N_CLS).collect();
    let mut model = GNNModel::new();

    let t0 = Instant::now();
    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut log1 = vec![0.0_f32; N_CLS];
    for i in 0..B1_N {
        let qn = (i * 53 + 17) % V_NODES;
        let ts = Instant::now();
        model.ego_2hop_infer(qn, &row_ptr, &col_idx, &h0, &mut log1);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&log1) as u64);
    }

    let tb = Instant::now();
    let mut logf = Vec::new();
    for _ in 0..FULL_REPS { logf = model.forward_full(&row_ptr, &col_idx, &h0, n_threads).0; }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    let mut i = 0;
    while i < V_NODES {
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logf[i * N_CLS..(i + 1) * N_CLS]) as u64);
        i += 32;
    }
    let full_norm = C::l2_norm_f64(&logf);

    let tt = Instant::now();
    let mut loss_init = 0.0_f64;
    let mut loss_final = 0.0_f64;
    for ep in 1..=TRAIN_EPOCHS {
        let loss = model.train_epoch(&row_ptr, &col_idx, &t_rp, &t_ci, &h0, &targets, ep, n_threads);
        if ep == 1 { loss_init = loss; }
        loss_final = loss;
    }
    let train_ms = tt.elapsed().as_secs_f64() * 1000.0;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, loss_init, loss_final, full_norm);
    let throughput = ((V_NODES * FULL_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex17_gnn_gcn_sage", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, train_ms, throughput, "nodes/s");
}
