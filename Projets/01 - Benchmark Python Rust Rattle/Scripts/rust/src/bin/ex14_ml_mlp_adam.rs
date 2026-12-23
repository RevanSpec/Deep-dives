// EX14 - Machine Learning : Reseau de Neurones MLP (16->48->4) + Backprop + Adam - Rust.

use std::time::Instant;

const N_SAMPLES: usize = 512;
const D_IN: usize = 16;
const D_HID: usize = 48;
const D_OUT: usize = 4;
const EPOCHS: usize = 120;
const LR: f64 = 0.015;
const BETA1: f64 = 0.9;
const BETA2: f64 = 0.999;
const EPS: f64 = 1.0e-8;
const MULT: u64 = 2685821657736338717;
const SCALE: f64 = 1.0 / 9007199254740992.0;

#[inline]
fn next_u01(state: &mut u64) -> f64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    let r = state.wrapping_mul(MULT);
    ((r >> 11) as f64) * SCALE
}

fn generate_nonlinear_4class(n: usize, d_in: usize) -> (Vec<f64>, Vec<usize>) {
    let mut state: u64 = 0x4D4C505F4144414D;
    let mut x = vec![0.0f64; n * d_in];
    let mut y = vec![0usize; n];

    for i in 0..n {
        let row = i * d_in;
        let u0 = next_u01(&mut state);
        let u1 = next_u01(&mut state);
        let px = u0 * 4.0 - 2.0;
        let py = u1 * 4.0 - 2.0;
        let r2 = px * px + py * py;
        let xor_bit = if px * py >= 0.0 { 1usize } else { 0usize };
        let ring_bit = if r2 >= 1.6 { 1usize } else { 0usize };
        y[i] = (ring_bit << 1) | xor_bit;

        x[row] = px;
        x[row + 1] = py;
        x[row + 2] = px * px - py * py;
        x[row + 3] = px * py;
        for j in 4..d_in {
            let uj = next_u01(&mut state);
            let noise = uj * 0.5 - 0.25;
            let c1 = ((j % 3) as isize - 1) as f64;
            let c2 = (((j % 2) as isize) * 2 - 1) as f64;
            x[row + j] = 0.4 * px * c1 - 0.3 * py * c2 + noise;
        }
    }
    (x, y)
}

fn adam_step(
    param: &mut [f64],
    grad: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    lr_corr: f64,
    inv_bc2_sqrt: f64,
) {
    let one_m_b1 = 1.0 - BETA1;
    let one_m_b2 = 1.0 - BETA2;
    for idx in 0..param.len() {
        let g = grad[idx];
        let mi = BETA1 * m[idx] + one_m_b1 * g;
        let vi = BETA2 * v[idx] + one_m_b2 * (g * g);
        m[idx] = mi;
        v[idx] = vi;
        param[idx] -= lr_corr * mi / (vi.sqrt() * inv_bc2_sqrt + EPS);
    }
}

fn eval_loss_acc(
    x: &[f64],
    y: &[usize],
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
) -> (f64, usize) {
    let mut loss = 0.0f64;
    let mut correct = 0usize;
    let mut h = [0.0f64; D_HID];
    let mut logits = [0.0f64; D_OUT];

    for i in 0..N_SAMPLES {
        let x_off = i * D_IN;
        for j in 0..D_HID {
            let mut s = b1[j];
            for k in 0..D_IN {
                s += x[x_off + k] * w1[k * D_HID + j];
            }
            h[j] = if s > 0.0 { s } else { 0.01 * s };
        }

        let mut max_l = -1.0e300f64;
        let mut best_c = 0usize;
        for c in 0..D_OUT {
            let mut s = b2[c];
            for j in 0..D_HID {
                s += h[j] * w2[j * D_OUT + c];
            }
            logits[c] = s;
            if s > max_l {
                max_l = s;
                best_c = c;
            }
        }
        if best_c == y[i] {
            correct += 1;
        }
        let mut sum_exp = 0.0f64;
        for c in 0..D_OUT {
            sum_exp += (logits[c] - max_l).exp();
        }
        let log_prob = (logits[y[i]] - max_l) - sum_exp.ln();
        loss -= log_prob;
    }
    (loss / (N_SAMPLES as f64), correct)
}

fn train_mlp(x: &[f64], y: &[usize]) -> (usize, f64, f64, f64) {
    let mut state: u64 = 0x9988776655443322;
    let s1 = (6.0 / ((D_IN + D_HID) as f64)).sqrt();
    let s2 = (6.0 / ((D_HID + D_OUT) as f64)).sqrt();

    let mut w1 = vec![0.0f64; D_IN * D_HID];
    for val in w1.iter_mut() {
        *val = (next_u01(&mut state) * 2.0 - 1.0) * s1;
    }
    let mut b1 = vec![0.0f64; D_HID];

    let mut w2 = vec![0.0f64; D_HID * D_OUT];
    for val in w2.iter_mut() {
        *val = (next_u01(&mut state) * 2.0 - 1.0) * s2;
    }
    let mut b2 = vec![0.0f64; D_OUT];

    let (init_loss, _) = eval_loss_acc(x, y, &w1, &b1, &w2, &b2);

    let (mut mw1, mut vw1) = (vec![0.0; w1.len()], vec![0.0; w1.len()]);
    let (mut mb1, mut vb1) = (vec![0.0; b1.len()], vec![0.0; b1.len()]);
    let (mut mw2, mut vw2) = (vec![0.0; w2.len()], vec![0.0; w2.len()]);
    let (mut mb2, mut vb2) = (vec![0.0; b2.len()], vec![0.0; b2.len()]);

    let mut h_pre = vec![0.0f64; N_SAMPLES * D_HID];
    let mut h_act = vec![0.0f64; N_SAMPLES * D_HID];
    let mut dw1 = vec![0.0f64; w1.len()];
    let mut db1 = vec![0.0f64; b1.len()];
    let mut dw2 = vec![0.0f64; w2.len()];
    let mut db2 = vec![0.0f64; b2.len()];

    let mut b1_pow = 1.0f64;
    let mut b2_pow = 1.0f64;
    let inv_n = 1.0 / (N_SAMPLES as f64);

    for _ in 0..EPOCHS {
        dw1.fill(0.0);
        db1.fill(0.0);
        dw2.fill(0.0);
        db2.fill(0.0);

        for i in 0..N_SAMPLES {
            let x_off = i * D_IN;
            let h_off = i * D_HID;

            for j in 0..D_HID {
                let mut s = b1[j];
                for k in 0..D_IN {
                    s += x[x_off + k] * w1[k * D_HID + j];
                }
                h_pre[h_off + j] = s;
                h_act[h_off + j] = if s > 0.0 { s } else { 0.01 * s };
            }

            let mut logits = [b2[0], b2[1], b2[2], b2[3]];
            for j in 0..D_HID {
                let hj = h_act[h_off + j];
                let w_off = j * D_OUT;
                logits[0] += hj * w2[w_off];
                logits[1] += hj * w2[w_off + 1];
                logits[2] += hj * w2[w_off + 2];
                logits[3] += hj * w2[w_off + 3];
            }

            let mut max_l = logits[0];
            for c in 1..D_OUT {
                if logits[c] > max_l {
                    max_l = logits[c];
                }
            }
            let e0 = (logits[0] - max_l).exp();
            let e1 = (logits[1] - max_l).exp();
            let e2 = (logits[2] - max_l).exp();
            let e3 = (logits[3] - max_l).exp();
            let inv_s = 1.0 / (e0 + e1 + e2 + e3);

            let mut dlogits = [
                e0 * inv_s * inv_n,
                e1 * inv_s * inv_n,
                e2 * inv_s * inv_n,
                e3 * inv_s * inv_n,
            ];
            dlogits[y[i]] -= inv_n;

            for c in 0..D_OUT {
                db2[c] += dlogits[c];
            }
            let mut dh = [0.0f64; D_HID];
            for j in 0..D_HID {
                let hj = h_act[h_off + j];
                let w_off = j * D_OUT;
                let mut s_dh = 0.0f64;
                for c in 0..D_OUT {
                    let dl = dlogits[c];
                    dw2[w_off + c] += hj * dl;
                    s_dh += dl * w2[w_off + c];
                }
                dh[j] = if h_pre[h_off + j] > 0.0 { s_dh } else { 0.01 * s_dh };
            }

            for j in 0..D_HID {
                db1[j] += dh[j];
            }
            for k in 0..D_IN {
                let xk = x[x_off + k];
                let w1_off = k * D_HID;
                for j in 0..D_HID {
                    dw1[w1_off + j] += xk * dh[j];
                }
            }
        }

        b1_pow *= BETA1;
        b2_pow *= BETA2;
        let lr_corr = LR / (1.0 - b1_pow);
        let inv_bc2_sqrt = 1.0 / (1.0 - b2_pow).sqrt();

        adam_step(&mut w1, &dw1, &mut mw1, &mut vw1, lr_corr, inv_bc2_sqrt);
        adam_step(&mut b1, &db1, &mut mb1, &mut vb1, lr_corr, inv_bc2_sqrt);
        adam_step(&mut w2, &dw2, &mut mw2, &mut vw2, lr_corr, inv_bc2_sqrt);
        adam_step(&mut b2, &db2, &mut mb2, &mut vb2, lr_corr, inv_bc2_sqrt);
    }

    let (final_loss, correct) = eval_loss_acc(x, y, &w1, &b1, &w2, &b2);
    let mut wn2 = 0.0f64;
    for &v in &w1 {
        wn2 += v * v;
    }
    for &v in &w2 {
        wn2 += v * v;
    }
    (correct, init_loss, final_loss, wn2.sqrt())
}

fn main() {
    let (x, y) = generate_nonlinear_4class(N_SAMPLES, D_IN);
    let t0 = Instant::now();
    let (correct, init_l, final_l, w_norm) = train_mlp(&x, &y);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let il_q = (init_l * 10_000.0 + 0.5) as i64;
    let fl_q = (final_l * 10_000.0 + 0.5) as i64;
    let wn_q = (w_norm * 10_000.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex14_ml_mlp_adam|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{}:{}",
        elapsed_ms, correct, il_q, fl_q, wn_q
    );
}
