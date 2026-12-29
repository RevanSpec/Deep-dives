//! EX22 — Neural ODE / Liquid Time-Constant Network (LTC + RK4 sur Δt irréguliers) (Rust natif).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const D: usize = 128;
const IN_DIM: usize = 64;
const N_CLS: usize = 16;
const T_STEPS: usize = 32;
const B1_N: usize = 64;
const BATCH: usize = 32;
const BATCH_REPS: usize = 4;

#[inline]
fn ltc_rhs(h: &[f32], u: &[f32], w_rec: &[f32], inv_tau: &[f32], eq_a: &[f32], out: &mut [f32]) {
    C::gemv_nt(w_rec, h, Some(u), out, D, D, 1);
    for r in 0..D {
        let f = C::sigmoid(out[r]);
        out[r] = -(inv_tau[r] + f) * h[r] + f * eq_a[r];
    }
}

fn ltc_forward_sample(
    x_seq: &[f32],
    dt_seq: &[f32],
    w_in: &[f32],
    b_in: &[f32],
    w_rec: &[f32],
    inv_tau: &[f32],
    eq_a: &[f32],
    w_out: &[f32],
    h_out: &mut [f32],
    logits_out: &mut [f32],
) {
    let mut h = [0.0_f32; D];
    let mut u = [0.0_f32; D];
    let mut k1 = [0.0_f32; D];
    let mut k2 = [0.0_f32; D];
    let mut k3 = [0.0_f32; D];
    let mut k4 = [0.0_f32; D];
    let mut tmp = [0.0_f32; D];

    for t in 0..T_STEPS {
        let dt = dt_seq[t];
        let half_dt = 0.5_f32 * dt;
        let sixth_dt = dt / 6.0_f32;
        C::gemv_nt(w_in, &x_seq[t * IN_DIM..(t + 1) * IN_DIM], Some(b_in), &mut u, D, IN_DIM, 1);

        ltc_rhs(&h, &u, w_rec, inv_tau, eq_a, &mut k1);
        for i in 0..D { tmp[i] = h[i] + half_dt * k1[i]; }
        ltc_rhs(&tmp, &u, w_rec, inv_tau, eq_a, &mut k2);
        for i in 0..D { tmp[i] = h[i] + half_dt * k2[i]; }
        ltc_rhs(&tmp, &u, w_rec, inv_tau, eq_a, &mut k3);
        for i in 0..D { tmp[i] = h[i] + dt * k3[i]; }
        ltc_rhs(&tmp, &u, w_rec, inv_tau, eq_a, &mut k4);
        for i in 0..D { h[i] += sixth_dt * (k1[i] + 2.0_f32 * (k2[i] + k3[i]) + k4[i]); }
    }
    h_out.copy_from_slice(&h);
    C::gemv_nt(w_out, &h, None, logits_out, N_CLS, D, 1);
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() { if v[i] > v[best] { best = i; } }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let w_in = C::init_uniform(D * IN_DIM, 0.15, 0x2210);
    let b_in = C::init_uniform(D, 0.1, 0x2211);
    let w_rec = C::init_uniform(D * D, 0.10, 0x2212);
    let mut inv_tau = C::init_uniform(D, 0.45, 0x2213);
    for v in &mut inv_tau { *v += 1.0_f32; }
    let eq_a = C::init_uniform(D, 1.2, 0x2214);
    let w_out = C::init_uniform(N_CLS * D, 0.12, 0x2215);

    let x_b1 = C::init_normal(B1_N * T_STEPS * IN_DIM, 0.6, 0x2201);
    let mut dt_b1 = C::init_uniform(B1_N * T_STEPS, 0.115, 0x2202);
    for v in &mut dt_b1 { *v += 0.135_f32; }
    let x_batch = C::init_normal(BATCH * T_STEPS * IN_DIM, 0.6, 0x2203);
    let mut dt_batch = C::init_uniform(BATCH * T_STEPS, 0.115, 0x2204);
    for v in &mut dt_batch { *v += 0.135_f32; }

    let mut h1 = [0.0_f32; D];
    let mut log1 = [0.0_f32; N_CLS];
    let t0 = Instant::now();
    let mut b1_lat = Vec::with_capacity(B1_N);
    let mut h_exact = 0xCBF29CE484222325_u64;
    let mut b1_norm_sum = 0.0_f64;
    for i in 0..B1_N {
        let ts = Instant::now();
        ltc_forward_sample(
            &x_b1[i * T_STEPS * IN_DIM..(i + 1) * T_STEPS * IN_DIM],
            &dt_b1[i * T_STEPS..(i + 1) * T_STEPS],
            &w_in, &b_in, &w_rec, &inv_tau, &eq_a, &w_out, &mut h1, &mut log1,
        );
        b1_lat.push(ts.elapsed().as_secs_f64() * 1e6);
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&log1) as u64);
        b1_norm_sum += C::l2_norm_f64(&log1);
    }

    let tb = Instant::now();
    let mut hb = vec![0.0_f32; BATCH * D];
    let mut lg = vec![0.0_f32; BATCH * N_CLS];
    for _ in 0..BATCH_REPS {
        if n_threads > 1 {
            hb.par_chunks_mut(D)
                .zip(lg.par_chunks_mut(N_CLS))
                .enumerate()
                .for_each(|(i, (ho, lo))| {
                    ltc_forward_sample(
                        &x_batch[i * T_STEPS * IN_DIM..(i + 1) * T_STEPS * IN_DIM],
                        &dt_batch[i * T_STEPS..(i + 1) * T_STEPS],
                        &w_in, &b_in, &w_rec, &inv_tau, &eq_a, &w_out, ho, lo,
                    );
                });
        } else {
            for i in 0..BATCH {
                ltc_forward_sample(
                    &x_batch[i * T_STEPS * IN_DIM..(i + 1) * T_STEPS * IN_DIM],
                    &dt_batch[i * T_STEPS..(i + 1) * T_STEPS],
                    &w_in, &b_in, &w_rec, &inv_tau, &eq_a, &w_out,
                    &mut hb[i * D..(i + 1) * D], &mut lg[i * N_CLS..(i + 1) * N_CLS],
                );
            }
        }
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1e3;
    for i in 0..BATCH {
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&lg[i * N_CLS..(i + 1) * N_CLS]) as u64);
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let exact_str = format!("{h_exact:016x}");
    let v0 = b1_norm_sum / (B1_N as f64);
    let v1 = C::l2_norm_f64(&hb);
    let v2 = C::l2_norm_f64(&lg);
    let chk = C::format_validation(&exact_str, v0, v1, v2);
    let throughput = (((B1_N + BATCH * BATCH_REPS) * T_STEPS) as f64) / (elapsed_ms / 1000.0);
    C::print_result(
        "ex22_neural_ode_ltc", n_threads, elapsed_ms, &chk,
        C::percentile_us(&mut b1_lat, 50.0),
        C::percentile_us(&mut b1_lat, 99.0),
        batch_ms, 0.0, throughput, "rk4-steps/s",
    );
}
