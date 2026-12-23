// EX19 - Machine Learning : Hidden Markov Model (Forward Log-Sum-Exp + Decodage de Viterbi) - Rust.

use std::time::Instant;

const N_STATES: usize = 20;
const N_OBS: usize = 24;
const SEQ_LEN: usize = 100;
const N_SEQS: usize = 180;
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

fn sample_cat(probs: &[f64], off: usize, length: usize, u: f64) -> usize {
    let mut acc = 0.0f64;
    for k in 0..length {
        acc += probs[off + k];
        if u <= acc {
            return k;
        }
    }
    length - 1
}

fn build_hmm_and_sequences() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>, Vec<usize>) {
    let mut state: u64 = 0x484D4D5F56495445;

    let mut pi = vec![0.0f64; N_STATES];
    let mut s_pi = 0.0f64;
    for s in 0..N_STATES {
        pi[s] = 0.2 + next_u01(&mut state);
        s_pi += pi[s];
    }
    let pi_norm: Vec<f64> = pi.iter().map(|&p| p / s_pi).collect();
    let log_pi: Vec<f64> = pi_norm.iter().map(|&p| p.ln()).collect();

    let mut a_prob = vec![0.0f64; N_STATES * N_STATES];
    let mut log_a = vec![0.0f64; N_STATES * N_STATES];
    for i in 0..N_STATES {
        let row = i * N_STATES;
        let mut tot = 0.0f64;
        for j in 0..N_STATES {
            let mut base = 0.02 + 0.03 * next_u01(&mut state);
            if j == (i + 1) % N_STATES {
                base += 3.2;
            } else if j == i {
                base += 1.4;
            } else if j == (i + 2) % N_STATES {
                base += 0.6;
            }
            a_prob[row + j] = base;
            tot += base;
        }
        for j in 0..N_STATES {
            a_prob[row + j] /= tot;
            log_a[row + j] = a_prob[row + j].ln();
        }
    }

    let mut b_prob = vec![0.0f64; N_STATES * N_OBS];
    let mut log_b = vec![0.0f64; N_STATES * N_OBS];
    for i in 0..N_STATES {
        let row = i * N_OBS;
        let mut tot = 0.0f64;
        for o in 0..N_OBS {
            let mut base = 0.03 + 0.04 * next_u01(&mut state);
            if o == (i % N_OBS) {
                base += 4.0;
            } else if o == ((i + 1) % N_OBS) {
                base += 1.3;
            }
            b_prob[row + o] = base;
            tot += base;
        }
        for o in 0..N_OBS {
            b_prob[row + o] /= tot;
            log_b[row + o] = b_prob[row + o].ln();
        }
    }

    let mut obs_all = vec![0usize; N_SEQS * SEQ_LEN];
    let mut true_states = vec![0usize; N_SEQS * SEQ_LEN];
    for seq in 0..N_SEQS {
        let base_off = seq * SEQ_LEN;
        let u0 = next_u01(&mut state);
        let mut st = sample_cat(&pi_norm, 0, N_STATES, u0);
        for t in 0..SEQ_LEN {
            true_states[base_off + t] = st;
            let uo = next_u01(&mut state);
            obs_all[base_off + t] = sample_cat(&b_prob, st * N_OBS, N_OBS, uo);
            if t + 1 < SEQ_LEN {
                let ut = next_u01(&mut state);
                st = sample_cat(&a_prob, st * N_STATES, N_STATES, ut);
            }
        }
    }

    (log_pi, log_a, log_b, obs_all, true_states)
}

fn forward_and_viterbi(
    log_pi: &[f64],
    log_a: &[f64],
    log_b: &[f64],
    obs: &[usize],
    off: usize,
    backptr: &mut [usize],
    path: &mut [usize],
) -> f64 {
    let o0 = obs[off];
    let mut alpha = [0.0f64; N_STATES];
    let mut vit = [0.0f64; N_STATES];
    for s in 0..N_STATES {
        let init = log_pi[s] + log_b[s * N_OBS + o0];
        alpha[s] = init;
        vit[s] = init;
    }

    let mut alpha_next = [0.0f64; N_STATES];
    let mut vit_next = [0.0f64; N_STATES];
    let mut buf = [0.0f64; N_STATES];

    for t in 1..SEQ_LEN {
        let ot = obs[off + t];
        let bp_off = t * N_STATES;
        for j in 0..N_STATES {
            let emit = log_b[j * N_OBS + ot];
            let mut max_a = -1.0e300f64;
            let mut best_v = -1.0e300f64;
            let mut best_prev = 0usize;
            for i in 0..N_STATES {
                let tr = log_a[i * N_STATES + j];
                let va = alpha[i] + tr;
                buf[i] = va;
                if va > max_a {
                    max_a = va;
                }
                let vv = vit[i] + tr;
                if vv > best_v {
                    best_v = vv;
                    best_prev = i;
                }
            }
            let mut sum_exp = 0.0f64;
            for i in 0..N_STATES {
                sum_exp += (buf[i] - max_a).exp();
            }
            alpha_next[j] = emit + max_a + sum_exp.ln();
            vit_next[j] = emit + best_v;
            backptr[bp_off + j] = best_prev;
        }
        alpha = alpha_next;
        vit = vit_next;
    }

    let mut max_f = alpha[0];
    for s in 1..N_STATES {
        if alpha[s] > max_f {
            max_f = alpha[s];
        }
    }
    let mut sum_f = 0.0f64;
    for s in 0..N_STATES {
        sum_f += (alpha[s] - max_f).exp();
    }
    let log_lik = max_f + sum_f.ln();

    let mut best_last = 0usize;
    let mut best_score = vit[0];
    for s in 1..N_STATES {
        if vit[s] > best_score {
            best_score = vit[s];
            best_last = s;
        }
    }
    path[SEQ_LEN - 1] = best_last;
    let mut t = SEQ_LEN - 1;
    while t > 0 {
        path[t - 1] = backptr[t * N_STATES + path[t]];
        t -= 1;
    }
    log_lik
}

fn main() {
    let (log_pi, log_a, log_b, obs_all, true_states) = build_hmm_and_sequences();

    let t0 = Instant::now();
    let mut matched = 0usize;
    let mut total_ll = 0.0f64;
    let mut h: u64 = 0xCBF29CE484222325;
    let mut backptr = vec![0usize; SEQ_LEN * N_STATES];
    let mut path = [0usize; SEQ_LEN];

    for seq in 0..N_SEQS {
        let off = seq * SEQ_LEN;
        let ll = forward_and_viterbi(&log_pi, &log_a, &log_b, &obs_all, off, &mut backptr, &mut path);
        total_ll += ll;
        for t in 0..SEQ_LEN {
            let ps = path[t];
            if ps == true_states[off + t] {
                matched += 1;
            }
            h = (h ^ (ps as u64)).wrapping_mul(0x100000001B3);
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let ll_q = (total_ll.abs() * 10.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex19_ml_hmm_viterbi|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{:016x}",
        elapsed_ms, matched, ll_q, h
    );
}
