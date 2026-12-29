//! EX20 — SNN (Spiking Neural Network LIF événementiel creux) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const D0: usize = 256;
const D1: usize = 512;
const D2: usize = 256;
const D3: usize = 16;
const T_STEPS: usize = 64;
const B1_N: usize = 64;
const BATCH: usize = 32;
const BATCH_REPS: usize = 4;
const DECAY: f32 = 0.85;
const DECAY_OUT: f32 = 0.92;
const V_TH: f32 = 1.0;
const I_BIAS1: f32 = 0.09;
const I_BIAS2: f32 = 0.08;

#[inline(always)]
fn add_slice(dst: &mut [f32], src: &[f32]) {
    for i in 0..dst.len() {
        dst[i] += src[i];
    }
}

fn snn_forward_sample(
    rates: &[f32],
    w01: &[f32],
    w12: &[f32],
    w23: &[f32],
    out_logits: &mut [f32],
) -> u64 {
    let mut u_in = [0.0_f32; D0];
    let mut v1 = [0.0_f32; D1];
    let mut v2 = [0.0_f32; D2];
    let mut v3 = [0.0_f32; D3];
    let mut acc = [0.0_f32; D3];
    let mut s0 = [0usize; D0];
    let mut s1 = [0usize; D1];
    let mut s2 = [0usize; D2];
    let mut total_spikes = 0u64;

    for _t in 0..T_STEPS {
        let mut n0 = 0usize;
        for i in 0..D0 {
            let mut val = u_in[i] + rates[i];
            if val >= V_TH {
                val -= V_TH;
                s0[n0] = i;
                n0 += 1;
            }
            u_in[i] = val;
        }

        for j in 0..D1 { v1[j] = v1[j] * DECAY + I_BIAS1; }
        for k in 0..n0 {
            let src = s0[k];
            add_slice(&mut v1, &w01[src * D1..(src + 1) * D1]);
        }
        let mut n1 = 0usize;
        for j in 0..D1 {
            if v1[j] >= V_TH {
                v1[j] -= V_TH;
                s1[n1] = j;
                n1 += 1;
            }
        }
        total_spikes += n1 as u64;

        for j in 0..D2 { v2[j] = v2[j] * DECAY + I_BIAS2; }
        for k in 0..n1 {
            let src = s1[k];
            add_slice(&mut v2, &w12[src * D2..(src + 1) * D2]);
        }
        let mut n2 = 0usize;
        for j in 0..D2 {
            if v2[j] >= V_TH {
                v2[j] -= V_TH;
                s2[n2] = j;
                n2 += 1;
            }
        }
        total_spikes += n2 as u64;

        for c in 0..D3 { v3[c] *= DECAY_OUT; }
        for k in 0..n2 {
            let src = s2[k];
            add_slice(&mut v3, &w23[src * D3..(src + 1) * D3]);
        }
        for c in 0..D3 { acc[c] += v3[c]; }
    }

    let inv_t = 1.0_f32 / (T_STEPS as f32);
    for c in 0..D3 { out_logits[c] = acc[c] * inv_t; }
    total_spikes
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() { if v[i] > v[best] { best = i; } }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let w01 = C::init_uniform(D0 * D1, 0.28, 0x2010);
    let w12 = C::init_uniform(D1 * D2, 0.24, 0x2011);
    let w23 = C::init_uniform(D2 * D3, 0.30, 0x2012);
    let mut r_b1 = C::init_uniform(B1_N * D0, 0.07, 0x2001);
    for v in &mut r_b1 { *v += 0.11_f32; }
    let mut r_batch = C::init_uniform(BATCH * D0, 0.07, 0x2002);
    for v in &mut r_batch { *v += 0.11_f32; }

    let mut out1 = [0.0_f32; D3];
    let t0 = Instant::now();
    let mut b1_lat = Vec::with_capacity(B1_N);
    let mut h_exact = 0xCBF29CE484222325_u64;
    let mut b1_norm_sum = 0.0_f64;
    let mut total_spikes_b1 = 0u64;
    for i in 0..B1_N {
        let ts = Instant::now();
        let sp = snn_forward_sample(&r_b1[i * D0..(i + 1) * D0], &w01, &w12, &w23, &mut out1);
        b1_lat.push(ts.elapsed().as_secs_f64() * 1e6);
        total_spikes_b1 += sp;
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&out1) as u64);
        b1_norm_sum += C::l2_norm_f64(&out1);
    }

    let tb = Instant::now();
    let mut bout = vec![0.0_f32; BATCH * D3];
    for _ in 0..BATCH_REPS {
        if n_threads > 1 {
            bout.par_chunks_mut(D3).enumerate().for_each(|(i, oc)| {
                let _ = snn_forward_sample(&r_batch[i * D0..(i + 1) * D0], &w01, &w12, &w23, oc);
            });
        } else {
            for i in 0..BATCH {
                let _ = snn_forward_sample(
                    &r_batch[i * D0..(i + 1) * D0], &w01, &w12, &w23,
                    &mut bout[i * D3..(i + 1) * D3],
                );
            }
        }
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1e3;
    for i in 0..BATCH {
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&bout[i * D3..(i + 1) * D3]) as u64);
    }
    h_exact = C::fnv1a_u64_step(h_exact, total_spikes_b1);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let exact_str = format!("{h_exact:016x}");
    let v0 = (total_spikes_b1 as f64) / ((B1_N * T_STEPS * (D1 + D2)) as f64);
    let v1 = b1_norm_sum / (B1_N as f64);
    let v2 = C::l2_norm_f64(&bout);
    let chk = C::format_validation(&exact_str, v0, v1, v2);
    let throughput = (((B1_N + BATCH * BATCH_REPS) * T_STEPS) as f64) / (elapsed_ms / 1000.0);
    C::print_result(
        "ex20_snn_lif", n_threads, elapsed_ms, &chk,
        C::percentile_us(&mut b1_lat, 50.0),
        C::percentile_us(&mut b1_lat, 99.0),
        batch_ms, 0.0, throughput, "steps/s",
    );
}
