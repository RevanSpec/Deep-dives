// EX13 - Machine Learning : Gradient Boosted Decision Trees (Histogram-GBDT, 40 arbres prof 4) - Rust.

use std::time::Instant;

const N_SAMPLES: usize = 2500;
const N_FEATURES: usize = 12;
const N_BINS: usize = 32;
const N_TREES: usize = 40;
const MAX_DEPTH: usize = 4;
const MIN_SAMPLES: usize = 8;
const LR: f64 = 0.15;
const REG_LAMBDA: f64 = 1.0;
const MULT: u64 = 2685821657736338717;
const SCALE: f64 = 1.0 / 9007199254740992.0;

struct Tree {
    feat: Vec<isize>,
    thr: Vec<u8>,
    left: Vec<usize>,
    right: Vec<usize>,
    val: Vec<f64>,
}

#[inline]
fn quantize_bin(val: f64) -> u8 {
    let scaled = (val + 2.0) * 8.0;
    if scaled <= 0.0 {
        0
    } else if scaled >= (N_BINS as f64) {
        (N_BINS - 1) as u8
    } else {
        scaled as u8
    }
}

fn generate_tabular(n: usize, f: usize) -> (Vec<u8>, Vec<f64>) {
    let mut state: u64 = 0x474244545F584742;
    let mut xb = vec![0u8; n * f];
    let mut y = vec![0.0f64; n];
    let mut vals = vec![0.0f64; f];

    for i in 0..n {
        let row = i * f;
        for j in 0..f {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let r = state.wrapping_mul(MULT);
            let v = ((r >> 11) as f64) * SCALE * 4.0 - 2.0;
            vals[j] = v;
            xb[row + j] = quantize_bin(v);
        }
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let rn = state.wrapping_mul(MULT);
        let noise = ((rn >> 11) as f64) * SCALE * 0.4 - 0.2;

        let step_term = if vals[2] > 0.2 { 2.5 } else { -2.0 };
        let interaction = if vals[5] * vals[6] > 0.0 { 1.8 } else { -1.2 };
        y[i] = 3.0 * vals[0] * vals[1] + step_term - 1.5 * vals[3] * vals[3] + 0.8 * vals[4] + interaction + noise;
    }
    (xb, y)
}

fn build_tree(
    xb: &[u8],
    grad: &[f64],
    samples: &[usize],
    depth: usize,
    f_count: usize,
    tree: &mut Tree,
) -> (usize, usize) {
    let cnt = samples.len();
    let mut g_sum = 0.0f64;
    for &idx in samples {
        g_sum += grad[idx];
    }

    let node_id = tree.feat.len();
    tree.feat.push(-1);
    tree.thr.push(0);
    tree.left.push(0);
    tree.right.push(0);
    tree.val.push(-g_sum / ((cnt as f64) + REG_LAMBDA));

    if depth >= MAX_DEPTH || cnt < 2 * MIN_SAMPLES {
        return (node_id, 0);
    }

    let parent_score = (g_sum * g_sum) / ((cnt as f64) + REG_LAMBDA);
    let mut best_gain = 1.0e-9f64;
    let mut best_feat: isize = -1;
    let mut best_bin: u8 = 0;

    for feat in 0..f_count {
        let mut hist_g = [0.0f64; N_BINS];
        let mut hist_c = [0usize; N_BINS];
        for &idx in samples {
            let b = xb[idx * f_count + feat] as usize;
            hist_g[b] += grad[idx];
            hist_c[b] += 1;
        }

        let mut gl = 0.0f64;
        let mut cl = 0usize;
        for b in 0..(N_BINS - 1) {
            gl += hist_g[b];
            cl += hist_c[b];
            let cr = cnt - cl;
            if cl < MIN_SAMPLES || cr < MIN_SAMPLES {
                continue;
            }
            let gr = g_sum - gl;
            let gain = (gl * gl) / ((cl as f64) + REG_LAMBDA)
                + (gr * gr) / ((cr as f64) + REG_LAMBDA)
                - parent_score;
            if gain > best_gain {
                best_gain = gain;
                best_feat = feat as isize;
                best_bin = b as u8;
            }
        }
    }

    if best_feat < 0 {
        return (node_id, 0);
    }

    let bf = best_feat as usize;
    let mut left_samples = Vec::with_capacity(cnt / 2 + 16);
    let mut right_samples = Vec::with_capacity(cnt / 2 + 16);
    for &idx in samples {
        if xb[idx * f_count + bf] <= best_bin {
            left_samples.push(idx);
        } else {
            right_samples.push(idx);
        }
    }

    let (l_id, l_splits) = build_tree(xb, grad, &left_samples, depth + 1, f_count, tree);
    let (r_id, r_splits) = build_tree(xb, grad, &right_samples, depth + 1, f_count, tree);
    tree.feat[node_id] = best_feat;
    tree.thr[node_id] = best_bin;
    tree.left[node_id] = l_id;
    tree.right[node_id] = r_id;
    (node_id, 1 + l_splits + r_splits)
}

fn train_gbdt(xb: &[u8], y: &[f64], n: usize, f_count: usize) -> (usize, f64, f64) {
    let mut sum_y = 0.0f64;
    for &yi in y {
        sum_y += yi;
    }
    let mean_y = sum_y / (n as f64);
    let mut pred = vec![mean_y; n];

    let mut init_mse = 0.0f64;
    for i in 0..n {
        let d = pred[i] - y[i];
        init_mse += d * d;
    }
    init_mse /= n as f64;

    let mut grad = vec![0.0f64; n];
    let all_indices: Vec<usize> = (0..n).collect();
    let mut total_splits = 0usize;

    let mut tree = Tree {
        feat: Vec::with_capacity(32),
        thr: Vec::with_capacity(32),
        left: Vec::with_capacity(32),
        right: Vec::with_capacity(32),
        val: Vec::with_capacity(32),
    };

    for _ in 0..N_TREES {
        for i in 0..n {
            grad[i] = pred[i] - y[i];
        }
        tree.feat.clear();
        tree.thr.clear();
        tree.left.clear();
        tree.right.clear();
        tree.val.clear();

        let (root, splits) = build_tree(xb, &grad, &all_indices, 0, f_count, &mut tree);
        total_splits += splits;

        for i in 0..n {
            let row = i * f_count;
            let mut curr = root;
            while tree.feat[curr] >= 0 {
                let feat = tree.feat[curr] as usize;
                if xb[row + feat] <= tree.thr[curr] {
                    curr = tree.left[curr];
                } else {
                    curr = tree.right[curr];
                }
            }
            pred[i] += LR * tree.val[curr];
        }
    }

    let mut final_mse = 0.0f64;
    for i in 0..n {
        let d = pred[i] - y[i];
        final_mse += d * d;
    }
    final_mse /= n as f64;
    (total_splits, init_mse, final_mse)
}

fn main() {
    let (xb, y) = generate_tabular(N_SAMPLES, N_FEATURES);
    let t0 = Instant::now();
    let (splits, init_mse, final_mse) = train_gbdt(&xb, &y, N_SAMPLES, N_FEATURES);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let imse_q = (init_mse * 10_000.0 + 0.5) as i64;
    let fmse_q = (final_mse * 10_000.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex13_ml_gbdt|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{}",
        elapsed_ms, splits, imse_q, fmse_q
    );
}
