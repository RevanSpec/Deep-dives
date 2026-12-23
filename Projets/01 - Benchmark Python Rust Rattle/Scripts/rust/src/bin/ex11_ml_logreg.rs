// EX11 - Machine Learning : Regression Logistique L2 Mini-Batch SGD (N=4000, D=32, 120 epochs) - Rust.

use std::time::Instant;

const N_SAMPLES: usize = 4000;
const D_FEATURES: usize = 32;
const EPOCHS: usize = 120;
const BATCH_SIZE: usize = 64;
const LR: f64 = 0.08;
const L2_REG: f64 = 0.001;
const MULT: u64 = 2685821657736338717;
const SCALE: f64 = 1.0 / 9007199254740992.0;

fn generate_dataset(n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut state: u64 = 0x4D4C5F4C4F475245;
    let mut w_true = vec![0.0f64; d];
    for j in 0..d {
        let centered = (((j * 17) % 13) as isize) - 6;
        w_true[j] = (centered as f64) * 0.35;
    }
    let b_true = -0.25f64;

    let mut x = vec![0.0f64; n * d];
    let mut y = vec![0.0f64; n];

    for i in 0..n {
        let row = i * d;
        let mut dot = b_true;
        let is_outlier = i % 125 == 0;
        for j in 0..d {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let r = state.wrapping_mul(MULT);
            let u = ((r >> 11) as f64) * SCALE;
            let mult = if is_outlier && j < 4 { 120.0 } else { 1.0 };
            let val = (u * 4.0 - 2.0) * mult;
            x[row + j] = val;
            dot += w_true[j] * val;
        }
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let rn = state.wrapping_mul(MULT);
        let noise = ((rn >> 11) as f64) * SCALE * 1.6 - 0.8;
        y[i] = if dot + noise > 0.0 { 1.0 } else { 0.0 };
    }
    (x, y)
}

fn train_logreg(x: &[f64], y: &[f64], n: usize, d: usize) -> (Vec<f64>, f64, usize, f64) {
    let mut w = vec![0.0f64; d];
    let mut b = 0.0f64;
    let mut grad_w = vec![0.0f64; d];

    for _ in 0..EPOCHS {
        let mut start = 0usize;
        while start < n {
            let end = if start + BATCH_SIZE > n { n } else { start + BATCH_SIZE };
            let inv_b = 1.0 / ((end - start) as f64);
            for j in 0..d {
                grad_w[j] = 0.0;
            }
            let mut grad_b = 0.0f64;

            for i in start..end {
                let row = i * d;
                let mut z = b;
                for j in 0..d {
                    z += w[j] * x[row + j];
                }
                let p = if z >= 0.0 {
                    1.0 / (1.0 + (-z).exp())
                } else {
                    let ez = z.exp();
                    ez / (1.0 + ez)
                };
                let err = p - y[i];
                grad_b += err;
                for j in 0..d {
                    grad_w[j] += err * x[row + j];
                }
            }

            for j in 0..d {
                w[j] -= LR * (grad_w[j] * inv_b + L2_REG * w[j]);
            }
            b -= LR * (grad_b * inv_b);
            start = end;
        }
    }

    let mut loss_sum = 0.0f64;
    let mut correct: usize = 0;
    for i in 0..n {
        let row = i * d;
        let mut z = b;
        for j in 0..d {
            z += w[j] * x[row + j];
        }
        let az = z.abs();
        let softplus = (if z > 0.0 { z } else { 0.0 }) + (1.0 + (-az).exp()).ln();
        loss_sum += softplus - y[i] * z;
        let pred = if z >= 0.0 { 1.0 } else { 0.0 };
        if pred == y[i] {
            correct += 1;
        }
    }

    let mut w_norm2 = 0.0f64;
    for &wj in &w {
        w_norm2 += wj * wj;
    }
    let final_loss = (loss_sum / (n as f64)) + 0.5 * L2_REG * w_norm2;
    (w, b, correct, final_loss)
}

fn main() {
    let (x, y) = generate_dataset(N_SAMPLES, D_FEATURES);
    let t0 = Instant::now();
    let (w, _b, correct, final_loss) = train_logreg(&x, &y, N_SAMPLES, D_FEATURES);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut w_norm2 = 0.0f64;
    for &wj in &w {
        w_norm2 += wj * wj;
    }
    let loss_q = (final_loss * 1_000_000.0 + 0.5) as i64;
    let wnorm_q = (w_norm2.sqrt() * 100_000.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex11_ml_logreg|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{}",
        elapsed_ms, correct, loss_q, wnorm_q
    );
}
