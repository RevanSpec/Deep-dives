//! EX19 — BitNet 1.58-bit ({-1, 0, +1}) & INT4 Q4_0 (Rust natif : bit-unpacking + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const D: usize = 512;
const H: usize = 1024;
const Q_GRP: usize = 32;
const N_CLS: usize = 16;
const B1_N: usize = 64;
const BATCH: usize = 32;
const BATCH_REPS: usize = 4;
const INV_U53: f64 = 1.0 / 9007199254740992.0;

struct BitNetMat {
    out_dim: usize,
    n_bytes: usize,
    packed: Vec<u8>,
    scales: Vec<f32>,
}

struct Q4Mat {
    out_dim: usize,
    n_grps: usize,
    packed: Vec<u8>,
    scales: Vec<f32>,
}

fn pack_bitnet_weights(out_dim: usize, in_dim: usize, seed: u64) -> BitNetMat {
    let n_bytes = in_dim / 4;
    let mut packed = vec![0u8; out_dim * n_bytes];
    let mut scales = vec![0.0_f32; out_dim];
    let mut state = seed;
    let base_scale = 1.0_f64 / (in_dim as f64).sqrt();
    for r in 0..out_dim {
        let su = C::splitmix64(&mut state);
        let u01 = ((su >> 11) as f64) * INV_U53;
        scales[r] = (base_scale * (0.8 + 0.4 * u01)) as f32;
        let row = &mut packed[r * n_bytes..(r + 1) * n_bytes];
        for b in 0..n_bytes {
            let mut bv = 0u8;
            for k in 0..4 {
                let u = C::splitmix64(&mut state);
                let code = (u % 3) as u8;
                bv |= code << (2 * k);
            }
            row[b] = bv;
        }
    }
    BitNetMat { out_dim, n_bytes, packed, scales }
}

fn pack_q4_0_weights(out_dim: usize, in_dim: usize, seed: u64) -> Q4Mat {
    let n_bytes = in_dim / 2;
    let n_grps = in_dim / Q_GRP;
    let half_g = Q_GRP / 2;
    let mut packed = vec![0u8; out_dim * n_bytes];
    let mut scales = vec![0.0_f32; out_dim * n_grps];
    let mut state = seed;
    let base_scale = 0.25_f64 / (in_dim as f64).sqrt();
    for r in 0..out_dim {
        let prow = &mut packed[r * n_bytes..(r + 1) * n_bytes];
        let srow = &mut scales[r * n_grps..(r + 1) * n_grps];
        for g in 0..n_grps {
            let su = C::splitmix64(&mut state);
            let u01 = ((su >> 11) as f64) * INV_U53;
            srow[g] = (base_scale * (0.7 + 0.6 * u01)) as f32;
            let base_b = g * half_g;
            for k in 0..half_g {
                let q0 = (C::splitmix64(&mut state) & 15) as u8;
                let q1 = (C::splitmix64(&mut state) & 15) as u8;
                prow[base_b + k] = q0 | (q1 << 4);
            }
        }
    }
    Q4Mat { out_dim, n_grps, packed, scales }
}

#[inline]
fn bitnet_matvec(m: &BitNetMat, x: &[f32], out: &mut [f32]) {
    let nb = m.n_bytes;
    // Table sans branchement pour {-1, 0, +1} : code 0->0.0, 1->+1.0, 2->-1.0
    const LUT: [f32; 4] = [0.0, 1.0, -1.0, 0.0];
    for r in 0..m.out_dim {
        let row = &m.packed[r * nb..(r + 1) * nb];
        let mut a0 = 0.0_f32;
        let mut a1 = 0.0_f32;
        let mut a2 = 0.0_f32;
        let mut a3 = 0.0_f32;
        for b in 0..nb {
            let bv = row[b] as usize;
            let c = b * 4;
            a0 += LUT[bv & 3] * x[c];
            a1 += LUT[(bv >> 2) & 3] * x[c + 1];
            a2 += LUT[(bv >> 4) & 3] * x[c + 2];
            a3 += LUT[(bv >> 6) & 3] * x[c + 3];
        }
        out[r] = ((a0 + a1) + (a2 + a3)) * m.scales[r];
    }
}

#[inline]
fn q4_0_matvec(m: &Q4Mat, x: &[f32], out: &mut [f32]) {
    let n_grps = m.n_grps;
    let half_g = Q_GRP / 2;
    let n_bytes = n_grps * half_g;
    for r in 0..m.out_dim {
        let prow = &m.packed[r * n_bytes..(r + 1) * n_bytes];
        let srow = &m.scales[r * n_grps..(r + 1) * n_grps];
        let mut total = 0.0_f32;
        for g in 0..n_grps {
            let base_b = g * half_g;
            let base_c = g * Q_GRP;
            let mut g_acc0 = 0.0_f32;
            let mut g_acc1 = 0.0_f32;
            for k in 0..half_g {
                let bv = prow[base_b + k];
                let q0 = ((bv & 15) as i32 - 8) as f32;
                let q1 = (((bv >> 4) & 15) as i32 - 8) as f32;
                g_acc0 += q0 * x[base_c + 2 * k];
                g_acc1 += q1 * x[base_c + 2 * k + 1];
            }
            total += (g_acc0 + g_acc1) * srow[g];
        }
        out[r] = total;
    }
}

struct Model {
    g0: Vec<f32>, bu0: BitNetMat, bd0: BitNetMat,
    g1: Vec<f32>, bu1: BitNetMat, bd1: BitNetMat,
    g2: Vec<f32>, qu2: Q4Mat, qd2: Q4Mat,
    g3: Vec<f32>, qu3: Q4Mat, qd3: Q4Mat,
    w_out: Vec<f32>,
}

fn forward_sample(
    mdl: &Model,
    x_in: &[f32],
    h_cur: &mut [f32],
    h_norm: &mut [f32],
    mid: &mut [f32],
    delta: &mut [f32],
    h_mid_out: &mut [f32],
    logits_out: &mut [f32],
) {
    h_cur.copy_from_slice(x_in);

    // Layer 0 (BitNet 1.58-bit + ReLU^2)
    C::rms_norm_row(h_cur, &mdl.g0, h_norm, 1e-5);
    bitnet_matvec(&mdl.bu0, h_norm, mid);
    for v in mid.iter_mut() { *v = if *v > 0.0 { *v * *v } else { 0.0 }; }
    bitnet_matvec(&mdl.bd0, mid, delta);
    for i in 0..D { h_cur[i] += delta[i]; }

    // Layer 1 (BitNet 1.58-bit + ReLU^2)
    C::rms_norm_row(h_cur, &mdl.g1, h_norm, 1e-5);
    bitnet_matvec(&mdl.bu1, h_norm, mid);
    for v in mid.iter_mut() { *v = if *v > 0.0 { *v * *v } else { 0.0 }; }
    bitnet_matvec(&mdl.bd1, mid, delta);
    for i in 0..D { h_cur[i] += delta[i]; }
    h_mid_out.copy_from_slice(h_cur);

    // Layer 2 (INT4 Q4_0 + SiLU)
    C::rms_norm_row(h_cur, &mdl.g2, h_norm, 1e-5);
    q4_0_matvec(&mdl.qu2, h_norm, mid);
    for v in mid.iter_mut() { *v = C::silu(*v); }
    q4_0_matvec(&mdl.qd2, mid, delta);
    for i in 0..D { h_cur[i] += delta[i]; }

    // Layer 3 (INT4 Q4_0 + SiLU)
    C::rms_norm_row(h_cur, &mdl.g3, h_norm, 1e-5);
    q4_0_matvec(&mdl.qu3, h_norm, mid);
    for v in mid.iter_mut() { *v = C::silu(*v); }
    q4_0_matvec(&mdl.qd3, mid, delta);
    for i in 0..D { h_cur[i] += delta[i]; }

    C::gemv_nt(&mdl.w_out, h_cur, None, logits_out, N_CLS, D, 1);
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() { if v[i] > v[best] { best = i; } }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let mdl = Model {
        g0: vec![1.0_f32; D], bu0: pack_bitnet_weights(H, D, 0x1910), bd0: pack_bitnet_weights(D, H, 0x1911),
        g1: vec![1.0_f32; D], bu1: pack_bitnet_weights(H, D, 0x1912), bd1: pack_bitnet_weights(D, H, 0x1913),
        g2: vec![1.0_f32; D], qu2: pack_q4_0_weights(H, D, 0x1920), qd2: pack_q4_0_weights(D, H, 0x1921),
        g3: vec![1.0_f32; D], qu3: pack_q4_0_weights(H, D, 0x1922), qd3: pack_q4_0_weights(D, H, 0x1923),
        w_out: C::init_uniform(N_CLS * D, 0.05, 0x1930),
    };
    let x_b1 = C::init_normal(B1_N * D, 0.5, 0x1901);
    let x_batch = C::init_normal(BATCH * D, 0.5, 0x1902);

    let mut h_cur = vec![0.0_f32; D];
    let mut h_norm = vec![0.0_f32; D];
    let mut mid = vec![0.0_f32; H];
    let mut delta = vec![0.0_f32; D];
    let mut h_mid_1 = vec![0.0_f32; D];
    let mut log_1 = vec![0.0_f32; N_CLS];

    let t0 = Instant::now();
    let mut b1_lat = Vec::with_capacity(B1_N);
    let mut h_exact = 0xCBF29CE484222325_u64;
    let mut b1_norm_sum = 0.0_f64;
    for i in 0..B1_N {
        let ts = Instant::now();
        forward_sample(
            &mdl, &x_b1[i * D..(i + 1) * D], &mut h_cur, &mut h_norm, &mut mid, &mut delta,
            &mut h_mid_1, &mut log_1,
        );
        b1_lat.push(ts.elapsed().as_secs_f64() * 1e6);
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&log_1) as u64);
        b1_norm_sum += C::l2_norm_f64(&log_1);
    }

    let tb = Instant::now();
    let mut h_mid = vec![0.0_f32; BATCH * D];
    let mut logits = vec![0.0_f32; BATCH * N_CLS];
    for _ in 0..BATCH_REPS {
        if n_threads > 1 {
            h_mid.par_chunks_mut(D)
                .zip(logits.par_chunks_mut(N_CLS))
                .enumerate()
                .for_each(|(i, (hm, lg))| {
                    let mut hc = vec![0.0_f32; D];
                    let mut hn = vec![0.0_f32; D];
                    let mut md = vec![0.0_f32; H];
                    let mut dl = vec![0.0_f32; D];
                    forward_sample(&mdl, &x_batch[i * D..(i + 1) * D], &mut hc, &mut hn, &mut md, &mut dl, hm, lg);
                });
        } else {
            for i in 0..BATCH {
                forward_sample(
                    &mdl, &x_batch[i * D..(i + 1) * D], &mut h_cur, &mut h_norm, &mut mid, &mut delta,
                    &mut h_mid[i * D..(i + 1) * D], &mut logits[i * N_CLS..(i + 1) * N_CLS],
                );
            }
        }
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1e3;
    for i in 0..BATCH {
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&logits[i * N_CLS..(i + 1) * N_CLS]) as u64);
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let exact_str = format!("{h_exact:016x}");
    let v0 = b1_norm_sum / (B1_N as f64);
    let v1 = C::l2_norm_f64(&h_mid);
    let v2 = C::l2_norm_f64(&logits);
    let chk = C::format_validation(&exact_str, v0, v1, v2);
    let throughput = ((B1_N + BATCH * BATCH_REPS) as f64) / (elapsed_ms / 1000.0);
    C::print_result(
        "ex19_bitnet_q4", n_threads, elapsed_ms, &chk,
        C::percentile_us(&mut b1_lat, 50.0),
        C::percentile_us(&mut b1_lat, 99.0),
        batch_ms, 0.0, throughput, "tok/s",
    );
}
