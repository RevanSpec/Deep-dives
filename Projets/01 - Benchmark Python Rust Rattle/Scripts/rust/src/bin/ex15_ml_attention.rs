// EX15 - Machine Learning : Transformer Causal Multi-Head Self-Attention + LayerNorm - Rust.

use std::time::Instant;

const SEQ_LEN: usize = 96;
const D_MODEL: usize = 64;
const N_HEADS: usize = 4;
const D_HEAD: usize = 16;
const N_BATCHES: usize = 16;
const LN_EPS: f64 = 1.0e-5;
const MULT: u64 = 2685821657736338717;
const SCALE: f64 = 1.0 / 9007199254740992.0;

fn init_matrix(rows: usize, cols: usize, state: &mut u64, scale: f64) -> Vec<f64> {
    let mut mat = vec![0.0f64; rows * cols];
    for val in mat.iter_mut() {
        *state ^= *state >> 12;
        *state ^= *state << 25;
        *state ^= *state >> 27;
        let r = state.wrapping_mul(MULT);
        *val = (((r >> 11) as f64) * SCALE * 2.0 - 1.0) * scale;
    }
    mat
}

fn matmul(a: &[f64], b: &[f64], m: usize, k_dim: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        let a_off = i * k_dim;
        let o_off = i * n;
        for k in 0..k_dim {
            let aik = a[a_off + k];
            let b_off = k * n;
            for j in 0..n {
                out[o_off + j] += aik * b[b_off + j];
            }
        }
    }
    out
}

fn transformer_block(x: &[f64], wq: &[f64], wk: &[f64], wv: &[f64], wo: &[f64]) -> Vec<f64> {
    let q = matmul(x, wq, SEQ_LEN, D_MODEL, D_MODEL);
    let k = matmul(x, wk, SEQ_LEN, D_MODEL, D_MODEL);
    let v = matmul(x, wv, SEQ_LEN, D_MODEL, D_MODEL);

    let mut attn_out = vec![0.0f64; SEQ_LEN * D_MODEL];
    let inv_sqrt_dk = 1.0 / (D_HEAD as f64).sqrt();
    let mut scores = [0.0f64; SEQ_LEN];

    for h in 0..N_HEADS {
        let h_off = h * D_HEAD;
        for i in 0..SEQ_LEN {
            let qi_off = i * D_MODEL + h_off;
            let mut max_s = -1.0e300f64;
            for j in 0..=i {
                let kj_off = j * D_MODEL + h_off;
                let mut dot = 0.0f64;
                for d in 0..D_HEAD {
                    dot += q[qi_off + d] * k[kj_off + d];
                }
                let s = dot * inv_sqrt_dk;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_w = 0.0f64;
            for j in 0..=i {
                let w = (scores[j] - max_s).exp();
                scores[j] = w;
                sum_w += w;
            }
            let inv_sum = 1.0 / sum_w;

            let out_off = i * D_MODEL + h_off;
            for j in 0..=i {
                let wj = scores[j] * inv_sum;
                let vj_off = j * D_MODEL + h_off;
                for d in 0..D_HEAD {
                    attn_out[out_off + d] += wj * v[vj_off + d];
                }
            }
        }
    }

    let proj = matmul(&attn_out, wo, SEQ_LEN, D_MODEL, D_MODEL);

    let mut y = vec![0.0f64; SEQ_LEN * D_MODEL];
    let inv_d = 1.0 / (D_MODEL as f64);
    for i in 0..SEQ_LEN {
        let off = i * D_MODEL;
        let mut mean = 0.0f64;
        for d in 0..D_MODEL {
            let val = x[off + d] + proj[off + d];
            y[off + d] = val;
            mean += val;
        }
        mean *= inv_d;
        let mut var = 0.0f64;
        for d in 0..D_MODEL {
            let diff = y[off + d] - mean;
            var += diff * diff;
        }
        let inv_std = 1.0 / (var * inv_d + LN_EPS).sqrt();
        for d in 0..D_MODEL {
            y[off + d] = (y[off + d] - mean) * inv_std;
        }
    }
    y
}

fn main() {
    let mut state: u64 = 0x5452414E53464F52;
    let w_scale = (6.0 / ((D_MODEL + D_MODEL) as f64)).sqrt();
    let wq = init_matrix(D_MODEL, D_MODEL, &mut state, w_scale);
    let wk = init_matrix(D_MODEL, D_MODEL, &mut state, w_scale);
    let wv = init_matrix(D_MODEL, D_MODEL, &mut state, w_scale);
    let wo = init_matrix(D_MODEL, D_MODEL, &mut state, w_scale);

    let mut batches: Vec<Vec<f64>> = Vec::with_capacity(N_BATCHES);
    for _ in 0..N_BATCHES {
        batches.push(init_matrix(SEQ_LEN, D_MODEL, &mut state, 1.0));
    }

    let t0 = Instant::now();
    let mut norm_ok: u8 = 1;
    let mut total_energy = 0.0f64;
    let mut weighted_acc = 0.0f64;

    for b_idx in 0..N_BATCHES {
        let out = transformer_block(&batches[b_idx], &wq, &wk, &wv, &wo);
        let last_off = (SEQ_LEN - 1) * D_MODEL;
        let mut m = 0.0f64;
        for d in 0..D_MODEL {
            m += out[last_off + d];
        }
        m /= D_MODEL as f64;
        let mut v = 0.0f64;
        for d in 0..D_MODEL {
            let diff = out[last_off + d] - m;
            v += diff * diff;
        }
        v /= D_MODEL as f64;
        if m.abs() > 1.0e-6 || (v - 1.0).abs() > 1.0e-3 {
            norm_ok = 0;
        }
        for (idx, &val) in out.iter().enumerate() {
            total_energy += val * val;
            let coeff = (((idx + b_idx) % 11) as isize - 5) as f64;
            weighted_acc += val * coeff;
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let en_q = (total_energy * 10.0 + 0.5) as i64;
    let wa_q = (weighted_acc.abs() * 100.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex15_ml_attention|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{}",
        elapsed_ms, norm_ok, en_q, wa_q
    );
}
