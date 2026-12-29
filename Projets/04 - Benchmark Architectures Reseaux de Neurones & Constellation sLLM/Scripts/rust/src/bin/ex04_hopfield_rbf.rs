//! EX04 — Modern Continuous Hopfield Network & RBF Memory (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const M_PAT: usize = 512;
const D: usize = 128;
const K_RBF: usize = 128;
const N_CLS: usize = 16;
const N_ITERS: usize = 4;
const BETA: f32 = 4.0;
const GAMMA: f32 = 0.5;
const B1_N: usize = 64;
const BATCH_B: usize = 64;
const BATCH_REPS: usize = 16;

fn normalize_rows(mat: &mut [f32], rows: usize, d: usize) {
    for i in 0..rows {
        let r = &mut mat[i * d..(i + 1) * d];
        let norm = (C::dot_f32(r, r) + 1e-8_f32).sqrt();
        let inv = 1.0_f32 / norm;
        for v in r.iter_mut() {
            *v *= inv;
        }
    }
}

fn softmax_rows_beta(scores: &mut [f32], b: usize, m: usize) {
    for i in 0..b {
        let row = &mut scores[i * m..(i + 1) * m];
        let mut mx = f32::NEG_INFINITY;
        for &v in row.iter() {
            let bv = v * BETA;
            if bv > mx { mx = bv; }
        }
        let mut s = 0.0_f32;
        for v in row.iter_mut() {
            let e = (*v * BETA - mx).exp();
            *v = e;
            s += e;
        }
        let inv = 1.0_f32 / s;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

fn rbf_kernel_batch(q: &[f32], centers: &[f32], phi: &mut [f32], b: usize, n_threads: usize) {
    let neg_g = -GAMMA;
    if n_threads > 1 && b >= 16 {
        phi.par_chunks_mut(K_RBF).enumerate().for_each(|(i, p_row)| {
            let qr = &q[i * D..(i + 1) * D];
            for c in 0..K_RBF {
                let cr = &centers[c * D..(c + 1) * D];
                let mut dist2 = 0.0_f32;
                for j in 0..D {
                    let df = qr[j] - cr[j];
                    dist2 += df * df;
                }
                p_row[c] = (neg_g * dist2).exp();
            }
        });
    } else {
        for i in 0..b {
            let qr = &q[i * D..(i + 1) * D];
            let p_row = &mut phi[i * K_RBF..(i + 1) * K_RBF];
            for c in 0..K_RBF {
                let cr = &centers[c * D..(c + 1) * D];
                let mut dist2 = 0.0_f32;
                for j in 0..D {
                    let df = qr[j] - cr[j];
                    dist2 += df * df;
                }
                p_row[c] = (neg_g * dist2).exp();
            }
        }
    }
}

fn forward_hopfield_rbf(
    q_in: &[f32],
    xi: &[f32],
    centers: &[f32],
    w_rbf: &[f32],
    b_rbf: &[f32],
    b: usize,
    q_out: &mut [f32],
    attn: &mut [f32],
    logits: &mut [f32],
    n_threads: usize,
) {
    q_out.copy_from_slice(q_in);
    let mut q_next = vec![0.0_f32; b * D];
    for _ in 0..N_ITERS {
        C::gemm_nt(q_out, xi, None, attn, b, D, M_PAT, n_threads);
        softmax_rows_beta(attn, b, M_PAT);
        C::gemm(attn, xi, None, &mut q_next, b, M_PAT, D, n_threads);
        q_out.copy_from_slice(&q_next);
    }
    let mut phi = vec![0.0_f32; b * K_RBF];
    rbf_kernel_batch(q_out, centers, &mut phi, b, n_threads);
    C::gemm_nt(&phi, w_rbf, Some(b_rbf), logits, b, K_RBF, N_CLS, n_threads);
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

    let mut xi = C::init_uniform(M_PAT * D, 1.0, 0x601);
    normalize_rows(&mut xi, M_PAT, D);
    let mut centers = C::init_uniform(K_RBF * D, 1.0, 0x602);
    normalize_rows(&mut centers, K_RBF, D);
    let w_rbf = C::init_uniform(N_CLS * K_RBF, 0.25, 0x603);
    let b_rbf = C::init_uniform(N_CLS, 0.05, 0x604);

    let q_b1_noise = C::init_uniform(B1_N * D, 0.35, 0x610);
    let mut q_b1 = vec![0.0_f32; B1_N * D];
    for i in 0..B1_N {
        let p = (i * 13 + 7) % M_PAT;
        for j in 0..D { q_b1[i * D + j] = xi[p * D + j] + q_b1_noise[i * D + j]; }
    }
    normalize_rows(&mut q_b1, B1_N, D);

    let q_b_noise = C::init_uniform(BATCH_B * D, 0.35, 0x611);
    let mut q_batch = vec![0.0_f32; BATCH_B * D];
    for i in 0..BATCH_B {
        let p = (i * 19 + 5) % M_PAT;
        for j in 0..D { q_batch[i * D + j] = xi[p * D + j] + q_b_noise[i * D + j]; }
    }
    normalize_rows(&mut q_batch, BATCH_B, D);

    let t0 = Instant::now();

    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut q1 = vec![0.0_f32; D];
    let mut a1 = vec![0.0_f32; M_PAT];
    let mut l1 = vec![0.0_f32; N_CLS];
    for i in 0..B1_N {
        let ts = Instant::now();
        forward_hopfield_rbf(&q_b1[i * D..(i + 1) * D], &xi, &centers, &w_rbf, &b_rbf, 1, &mut q1, &mut a1, &mut l1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&a1) as u64);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&l1) as u64);
    }

    let tb = Instant::now();
    let mut qb_out = vec![0.0_f32; BATCH_B * D];
    let mut attnb = vec![0.0_f32; BATCH_B * M_PAT];
    let mut logb = vec![0.0_f32; BATCH_B * N_CLS];
    for _ in 0..BATCH_REPS {
        forward_hopfield_rbf(&q_batch, &xi, &centers, &w_rbf, &b_rbf, BATCH_B, &mut qb_out, &mut attnb, &mut logb, n_threads);
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    let mut mean_max_attn = 0.0_f64;
    for i in 0..BATCH_B {
        let ar = &attnb[i * M_PAT..(i + 1) * M_PAT];
        let bi = argmax(ar);
        mean_max_attn += ar[bi] as f64;
        exact_hash = C::fnv1a_u64_step(exact_hash, bi as u64);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * N_CLS..(i + 1) * N_CLS]) as u64);
    }
    mean_max_attn /= BATCH_B as f64;

    let v0 = C::l2_norm_f64(&qb_out);
    let v2 = C::l2_norm_f64(&logb);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, v0, mean_max_attn, v2);
    let throughput = ((BATCH_B * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex04_hopfield_rbf", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, 0.0, throughput, "queries/s");
}
