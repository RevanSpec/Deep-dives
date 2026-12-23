// EX12 - Machine Learning : K-Means++ Clustering Haute Dimension (N=3200, D=32, K=16) - Rust.

use std::time::Instant;

const N_POINTS: usize = 3200;
const D_DIM: usize = 32;
const K_CLUSTERS: usize = 16;
const MAX_ITER: usize = 50;
const MULT: u64 = 2685821657736338717;
const SCALE: f64 = 1.0 / 9007199254740992.0;

fn generate_blobs(n: usize, d: usize, k: usize) -> Vec<f64> {
    let mut state: u64 = 0x4B4D45414E535050;
    let mut centers = vec![0.0f64; k * d];
    for c in 0..k {
        for j in 0..d {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let r = state.wrapping_mul(MULT);
            centers[c * d + j] = ((r >> 11) as f64) * SCALE * 20.0 - 10.0;
        }
    }

    let mut data = vec![0.0f64; n * d];
    for i in 0..n {
        let c = (i * 7 + (i / 50)) % k;
        let c_row = c * d;
        let row = i * d;
        for j in 0..d {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let r = state.wrapping_mul(MULT);
            let offset = ((r >> 11) as f64) * SCALE * 9.0 - 4.5;
            data[row + j] = centers[c_row + j] + offset;
        }
    }
    data
}

fn run_kmeans_pp(data: &[f64], n: usize, d: usize, k: usize) -> (usize, f64, Vec<usize>) {
    let mut state: u64 = 0x1122334455667788;
    let mut centroids = vec![0.0f64; k * d];
    for j in 0..d {
        centroids[j] = data[j];
    }

    let mut min_d2 = vec![1.0e300f64; n];
    for m in 1..k {
        let prev_c = (m - 1) * d;
        let mut total_d2 = 0.0f64;
        for i in 0..n {
            let row = i * d;
            let mut dist2 = 0.0f64;
            for j in 0..d {
                let diff = data[row + j] - centroids[prev_c + j];
                dist2 += diff * diff;
            }
            if dist2 < min_d2[i] {
                min_d2[i] = dist2;
            }
            total_d2 += min_d2[i];
        }

        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r = state.wrapping_mul(MULT);
        let target = ((r >> 11) as f64) * SCALE * total_d2;

        let mut acc = 0.0f64;
        let mut chosen = n - 1;
        for i in 0..n {
            acc += min_d2[i];
            if acc >= target {
                chosen = i;
                break;
            }
        }
        let dst_c = m * d;
        let src_row = chosen * d;
        for j in 0..d {
            centroids[dst_c + j] = data[src_row + j];
        }
    }

    let mut labels = vec![k + 1; n];
    let mut sums = vec![0.0f64; k * d];
    let mut counts = vec![0usize; k];
    let mut point_d2 = vec![0.0f64; n];
    let mut inertia = 0.0f64;
    let mut iters_done = 0usize;

    for it in 1..=MAX_ITER {
        iters_done = it;
        let mut changed = 0usize;
        inertia = 0.0;
        for c in 0..k {
            counts[c] = 0;
            let c_off = c * d;
            for j in 0..d {
                sums[c_off + j] = 0.0;
            }
        }

        for i in 0..n {
            let row = i * d;
            let mut best_c = 0usize;
            let mut best_d2 = 1.0e300f64;
            for c in 0..k {
                let c_off = c * d;
                let mut dist2 = 0.0f64;
                for j in 0..d {
                    let diff = data[row + j] - centroids[c_off + j];
                    dist2 += diff * diff;
                }
                if dist2 < best_d2 {
                    best_d2 = dist2;
                    best_c = c;
                }
            }
            point_d2[i] = best_d2;
            inertia += best_d2;
            if labels[i] != best_c {
                labels[i] = best_c;
                changed += 1;
            }
            counts[best_c] += 1;
            let b_off = best_c * d;
            for j in 0..d {
                sums[b_off + j] += data[row + j];
            }
        }

        for c in 0..k {
            let c_off = c * d;
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f64);
                for j in 0..d {
                    centroids[c_off + j] = sums[c_off + j] * inv;
                }
            } else {
                let mut far_i = 0usize;
                let mut far_d2 = -1.0f64;
                for i in 0..n {
                    if point_d2[i] > far_d2 {
                        far_d2 = point_d2[i];
                        far_i = i;
                    }
                }
                point_d2[far_i] = 0.0;
                for j in 0..d {
                    centroids[c_off + j] = data[far_i * d + j];
                }
            }
        }

        if changed == 0 {
            break;
        }
    }

    counts.sort();
    (iters_done, inertia, counts)
}

fn main() {
    let data = generate_blobs(N_POINTS, D_DIM, K_CLUSTERS);
    let t0 = Instant::now();
    let (iters, inertia, sorted_counts) = run_kmeans_pp(&data, N_POINTS, D_DIM, K_CLUSTERS);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut h: u64 = 0xCBF29CE484222325;
    for c in sorted_counts {
        h = (h ^ (c as u64)).wrapping_mul(0x100000001B3);
    }
    let inertia_q = (inertia * 10.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex12_ml_kmeans|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{:016x}",
        elapsed_ms, iters, inertia_q, h
    );
}
