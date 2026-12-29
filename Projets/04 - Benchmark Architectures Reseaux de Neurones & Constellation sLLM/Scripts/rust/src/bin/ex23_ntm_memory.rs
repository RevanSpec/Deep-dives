//! EX23 — Neural Turing Machine / Mémoire Épisodique Différentiable (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const M_SLOTS: usize = 256;
const D_MEM: usize = 128;
const H_CTRL: usize = 128;
const N_CLS: usize = 16;
const T_B1: usize = 64;
const BATCH: usize = 16;
const T_BATCH: usize = 32;

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0_f32 + x.exp()).ln() }
}

fn cosine_address(mem: &[f32], key: &[f32], beta: f32, w_out: &mut [f32]) {
    let kn = C::dot_f32(key, key).sqrt() + 1e-6_f32;
    let mut mx = f32::NEG_INFINITY;
    for m in 0..M_SLOTS {
        let row = &mem[m * D_MEM..(m + 1) * D_MEM];
        let dot = C::dot_f32(row, key);
        let mn = C::dot_f32(row, row).sqrt();
        let val = beta * (dot / (mn * kn + 1e-6_f32));
        w_out[m] = val;
        if val > mx { mx = val; }
    }
    let mut sm = 0.0_f32;
    for m in 0..M_SLOTS {
        let ev = (w_out[m] - mx).exp();
        w_out[m] = ev;
        sm += ev;
    }
    let inv = 1.0_f32 / sm;
    for m in 0..M_SLOTS { w_out[m] *= inv; }
}

struct NtmModel {
    wc: Vec<f32>, bc: Vec<f32>,
    w_kr: Vec<f32>, w_kw: Vec<f32>,
    w_e: Vec<f32>, w_a: Vec<f32>,
    w_sc: Vec<f32>, w_out: Vec<f32>,
}

fn ntm_step(
    mdl: &NtmModel,
    x_t: &[f32],
    mem: &mut [f32],
    r_prev: &mut [f32],
    ww_prev: &mut [f32],
    logits_out: &mut [f32],
) {
    let mut inp = [0.0_f32; D_MEM * 2];
    inp[..D_MEM].copy_from_slice(x_t);
    inp[D_MEM..].copy_from_slice(r_prev);
    let mut h = [0.0_f32; H_CTRL];
    C::gemv_nt(&mdl.wc, &inp, Some(&mdl.bc), &mut h, H_CTRL, D_MEM * 2, 1);
    for v in &mut h { *v = v.tanh(); }

    let mut kr = [0.0_f32; D_MEM];
    let mut kw = [0.0_f32; D_MEM];
    let mut er = [0.0_f32; D_MEM];
    let mut ad = [0.0_f32; D_MEM];
    C::gemv_nt(&mdl.w_kr, &h, None, &mut kr, D_MEM, H_CTRL, 1);
    C::gemv_nt(&mdl.w_kw, &h, None, &mut kw, D_MEM, H_CTRL, 1);
    C::gemv_nt(&mdl.w_e, &h, None, &mut er, D_MEM, H_CTRL, 1);
    C::gemv_nt(&mdl.w_a, &h, None, &mut ad, D_MEM, H_CTRL, 1);
    for d in 0..D_MEM {
        er[d] = C::sigmoid(er[d]);
        ad[d] = ad[d].tanh();
    }

    let mut sc_val = [0.0_f32; 3];
    C::gemv_nt(&mdl.w_sc, &h, None, &mut sc_val, 3, H_CTRL, 1);
    let beta_r = softplus(sc_val[0]) + 1.0_f32;
    let beta_w = softplus(sc_val[1]) + 1.0_f32;
    let g_w = C::sigmoid(sc_val[2]);

    let mut ww_c = [0.0_f32; M_SLOTS];
    cosine_address(mem, &kw, beta_w, &mut ww_c);
    let mut ww = [0.0_f32; M_SLOTS];
    let one_m_g = 1.0_f32 - g_w;
    for m in 0..M_SLOTS {
        let prev_m = (m + M_SLOTS - 1) % M_SLOTS;
        ww[m] = g_w * ww_c[m] + one_m_g * ww_prev[prev_m];
    }
    ww_prev.copy_from_slice(&ww);

    // Erase + Add in-place
    for m in 0..M_SLOTS {
        let wm = ww[m];
        let row = &mut mem[m * D_MEM..(m + 1) * D_MEM];
        for d in 0..D_MEM {
            row[d] = row[d] * (1.0_f32 - wm * er[d]) + wm * ad[d];
        }
    }

    // Read addressing + weighted read
    let mut wr = [0.0_f32; M_SLOTS];
    cosine_address(mem, &kr, beta_r, &mut wr);
    r_prev.fill(0.0);
    for m in 0..M_SLOTS {
        C::axpy_f32(wr[m], &mem[m * D_MEM..(m + 1) * D_MEM], r_prev);
    }

    let mut comb = [0.0_f32; D_MEM];
    for d in 0..D_MEM { comb[d] = h[d] + r_prev[d]; }
    C::gemv_nt(&mdl.w_out, &comb, None, logits_out, N_CLS, D_MEM, 1);
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() { if v[i] > v[best] { best = i; } }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let mem_init = C::init_uniform(M_SLOTS * D_MEM, 0.25, 0x2300);
    let mdl = NtmModel {
        wc: C::init_uniform(H_CTRL * D_MEM * 2, 0.08, 0x2310),
        bc: vec![0.0; H_CTRL],
        w_kr: C::init_uniform(D_MEM * H_CTRL, 0.10, 0x2311),
        w_kw: C::init_uniform(D_MEM * H_CTRL, 0.10, 0x2312),
        w_e: C::init_uniform(D_MEM * H_CTRL, 0.10, 0x2313),
        w_a: C::init_uniform(D_MEM * H_CTRL, 0.10, 0x2314),
        w_sc: C::init_uniform(3 * H_CTRL, 0.12, 0x2315),
        w_out: C::init_uniform(N_CLS * D_MEM, 0.12, 0x2316),
    };

    let x_b1 = C::init_normal(T_B1 * D_MEM, 0.5, 0x2301);
    let x_batch = C::init_normal(BATCH * T_BATCH * D_MEM, 0.5, 0x2302);

    let mut mem_b1 = mem_init.clone();
    let mut r_prev = vec![0.0_f32; D_MEM];
    let mut ww_prev = vec![0.0_f32; M_SLOTS];
    ww_prev[0] = 1.0_f32;
    let mut log1 = [0.0_f32; N_CLS];

    let t0 = Instant::now();
    let mut b1_lat = Vec::with_capacity(T_B1);
    let mut h_exact = 0xCBF29CE484222325_u64;
    let mut b1_norm_sum = 0.0_f64;
    for t in 0..T_B1 {
        let ts = Instant::now();
        ntm_step(&mdl, &x_b1[t * D_MEM..(t + 1) * D_MEM], &mut mem_b1, &mut r_prev, &mut ww_prev, &mut log1);
        b1_lat.push(ts.elapsed().as_secs_f64() * 1e6);
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&log1) as u64);
        b1_norm_sum += C::l2_norm_f64(&log1);
    }

    let tb = Instant::now();
    let mut bout = vec![0.0_f32; BATCH * N_CLS];
    if n_threads > 1 {
        bout.par_chunks_mut(N_CLS).enumerate().for_each(|(i, lo)| {
            let mut mem = mem_init.clone();
            let mut rp = vec![0.0_f32; D_MEM];
            let mut wwp = vec![0.0_f32; M_SLOTS];
            wwp[0] = 1.0_f32;
            for t in 0..T_BATCH {
                let off = (i * T_BATCH + t) * D_MEM;
                ntm_step(&mdl, &x_batch[off..off + D_MEM], &mut mem, &mut rp, &mut wwp, lo);
            }
        });
    } else {
        for i in 0..BATCH {
            let mut mem = mem_init.clone();
            let mut rp = vec![0.0_f32; D_MEM];
            let mut wwp = vec![0.0_f32; M_SLOTS];
            wwp[0] = 1.0_f32;
            for t in 0..T_BATCH {
                let off = (i * T_BATCH + t) * D_MEM;
                ntm_step(&mdl, &x_batch[off..off + D_MEM], &mut mem, &mut rp, &mut wwp, &mut bout[i * N_CLS..(i + 1) * N_CLS]);
            }
        }
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1e3;
    for i in 0..BATCH {
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&bout[i * N_CLS..(i + 1) * N_CLS]) as u64);
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let exact_str = format!("{h_exact:016x}");
    let v0 = b1_norm_sum / (T_B1 as f64);
    let v1 = C::l2_norm_f64(&mem_b1);
    let v2 = C::l2_norm_f64(&bout);
    let chk = C::format_validation(&exact_str, v0, v1, v2);
    let throughput = ((T_B1 + BATCH * T_BATCH) as f64) / (elapsed_ms / 1000.0);
    C::print_result(
        "ex23_ntm_memory", n_threads, elapsed_ms, &chk,
        C::percentile_us(&mut b1_lat, 50.0),
        C::percentile_us(&mut b1_lat, 99.0),
        batch_ms, 0.0, throughput, "mem-ops/s",
    );
}
