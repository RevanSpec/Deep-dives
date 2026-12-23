// EX16 - Machine Learning : SVM a Noyau RBF (Algorithme SMO de Platt, N=320, D=8) - Rust.

use std::time::Instant;

const N_TRAIN: usize = 320;
const N_TEST: usize = 400;
const D_DIM: usize = 8;
const C_BOX: f64 = 2.0;
const GAMMA: f64 = 0.35;
const MAX_PASSES: usize = 20;
const TOL: f64 = 1.0e-4;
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

fn make_dataset(n: usize, d: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut state = seed;
    let mut x = vec![0.0f64; n * d];
    let mut y = vec![0.0f64; n];

    for i in 0..n {
        let row = i * d;
        let mut r2 = 0.0f64;
        let mut parity = 0.0f64;
        for j in 0..d {
            let v = next_u01(&mut state) * 4.0 - 2.0;
            x[row + j] = v;
            if j < 4 {
                r2 += v * v;
            } else {
                parity += v * (if j % 2 == 0 { 1.0 } else { -1.0 });
            }
        }
        let quad_sign = if x[row] * x[row + 1] < 0.0 { 1.2 } else { -1.2 };
        let score = (r2 - 5.2) * (0.8 + 0.25 * parity * parity) - quad_sign;
        y[i] = if score >= 0.0 { 1.0 } else { -1.0 };
    }
    (x, y)
}

fn train_svm_smo(x: &[f64], y: &[f64], n: usize, d: usize) -> (Vec<f64>, f64) {
    let mut kmat = vec![0.0f64; n * n];
    for i in 0..n {
        kmat[i * n + i] = 1.0;
        let ri = i * d;
        for j in (i + 1)..n {
            let rj = j * d;
            let mut dist2 = 0.0f64;
            for col in 0..d {
                let diff = x[ri + col] - x[rj + col];
                dist2 += diff * diff;
            }
            let kval = (-GAMMA * dist2).exp();
            kmat[i * n + j] = kval;
            kmat[j * n + i] = kval;
        }
    }

    let mut alpha = vec![0.0f64; n];
    let mut b = 0.0f64;
    let mut err: Vec<f64> = y.iter().map(|&yi| -yi).collect();

    for p in 0..MAX_PASSES {
        let mut num_changed = 0usize;
        for i in 0..n {
            let yi = y[i];
            let ai = alpha[i];
            let ei = err[i];
            let ri = yi * ei;

            if (ri < -TOL && ai < C_BOX) || (ri > TOL && ai > 0.0) {
                let mut best_j: isize = -1;
                let mut max_step = -1.0f64;
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    if alpha[j] > 0.0 && alpha[j] < C_BOX {
                        let step = (ei - err[j]).abs();
                        if step > max_step + 1.0e-12 {
                            max_step = step;
                            best_j = j as isize;
                        }
                    }
                }
                let j = if best_j >= 0 {
                    best_j as usize
                } else {
                    let cand = (i * 73 + p * 19 + 1) % n;
                    if cand == i { (i + 1) % n } else { cand }
                };

                let yj = y[j];
                let aj = alpha[j];
                let ej = err[j];

                let (low, high) = if yi != yj {
                    let l = if aj - ai > 0.0 { aj - ai } else { 0.0 };
                    let h = if C_BOX + aj - ai < C_BOX { C_BOX + aj - ai } else { C_BOX };
                    (l, h)
                } else {
                    let l = if ai + aj - C_BOX > 0.0 { ai + aj - C_BOX } else { 0.0 };
                    let h = if ai + aj < C_BOX { ai + aj } else { C_BOX };
                    (l, h)
                };

                if high - low < 1.0e-10 {
                    continue;
                }

                let kii = kmat[i * n + i];
                let kjj = kmat[j * n + j];
                let kij = kmat[i * n + j];
                let eta = 2.0 * kij - kii - kjj;
                if eta >= -1.0e-12 {
                    continue;
                }

                let mut aj_new = aj - yj * (ei - ej) / eta;
                if aj_new > high {
                    aj_new = high;
                } else if aj_new < low {
                    aj_new = low;
                }

                if (aj_new - aj).abs() < 1.0e-7 {
                    continue;
                }

                let ai_new = ai + yi * yj * (aj - aj_new);

                let b1 = b - ei - yi * (ai_new - ai) * kii - yj * (aj_new - aj) * kij;
                let b2 = b - ej - yi * (ai_new - ai) * kij - yj * (aj_new - aj) * kjj;
                let b_new = if ai_new > 0.0 && ai_new < C_BOX {
                    b1
                } else if aj_new > 0.0 && aj_new < C_BOX {
                    b2
                } else {
                    0.5 * (b1 + b2)
                };

                let dai = (ai_new - ai) * yi;
                let daj = (aj_new - aj) * yj;
                let db = b_new - b;
                let row_i = i * n;
                let row_j = j * n;
                for k in 0..n {
                    err[k] += dai * kmat[row_i + k] + daj * kmat[row_j + k] + db;
                }

                alpha[i] = ai_new;
                alpha[j] = aj_new;
                b = b_new;
                num_changed += 1;
            }
        }
        if num_changed == 0 && p >= 3 {
            break;
        }
    }
    (alpha, b)
}

fn evaluate_svm(
    x_tr: &[f64],
    y_tr: &[f64],
    alpha: &[f64],
    b: f64,
    x_te: &[f64],
    y_te: &[f64],
) -> (usize, usize, f64) {
    let sv_indices: Vec<usize> = (0..N_TRAIN).filter(|&i| alpha[i] > 1.0e-5).collect();
    let mut correct = 0usize;

    for q in 0..N_TEST {
        let rq = q * D_DIM;
        let mut s = b;
        for &i in &sv_indices {
            let ri = i * D_DIM;
            let mut dist2 = 0.0f64;
            for col in 0..D_DIM {
                let diff = x_te[rq + col] - x_tr[ri + col];
                dist2 += diff * diff;
            }
            s += alpha[i] * y_tr[i] * (-GAMMA * dist2).exp();
        }
        let pred = if s >= 0.0 { 1.0 } else { -1.0 };
        if pred == y_te[q] {
            correct += 1;
        }
    }

    let mut alpha_sum = 0.0f64;
    for &a in alpha {
        alpha_sum += a;
    }
    (sv_indices.len(), correct, alpha_sum)
}

fn main() {
    let (x_tr, y_tr) = make_dataset(N_TRAIN, D_DIM, 0x53564D5F52424631);
    let (x_te, y_te) = make_dataset(N_TEST, D_DIM, 0x53564D5F54455354);

    let t0 = Instant::now();
    let (alpha, b) = train_svm_smo(&x_tr, &y_tr, N_TRAIN, D_DIM);
    let (n_sv, correct, alpha_sum) = evaluate_svm(&x_tr, &y_tr, &alpha, b, &x_te, &y_te);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let asum_q = (alpha_sum * 100.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex16_ml_svm_rbf|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{}",
        elapsed_ms, n_sv, correct, asum_q
    );
}
