// EX18 - Machine Learning : KD-Tree Spatial Exact + Classification 5-NN Branch-and-Bound - Rust.

use std::time::Instant;

const N_TRAIN: usize = 8192;
const N_QUERY: usize = 2000;
const D_DIM: usize = 8;
const K_NEIGHBORS: usize = 5;
const N_CLASSES: usize = 5;
const MULT: u64 = 2685821657736338717;
const SCALE: f64 = 1.0 / 9007199254740992.0;

struct KdTree {
    pt: Vec<usize>,
    axis: Vec<usize>,
    left: Vec<isize>,
    right: Vec<isize>,
}

#[inline]
fn next_u01(state: &mut u64) -> f64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    let r = state.wrapping_mul(MULT);
    ((r >> 11) as f64) * SCALE
}

fn sample_points(
    count: usize,
    prototypes: &[f64],
    proto_cls: &[usize],
    state: &mut u64,
    jitter_tag: f64,
) -> (Vec<f64>, Vec<usize>) {
    let mut pts = vec![0.0f64; count * D_DIM];
    let mut lbls = vec![0usize; count];
    for i in 0..count {
        let p = (i * 11 + (i / 37)) % 15;
        lbls[i] = proto_cls[p];
        let p_off = p * D_DIM;
        let row = i * D_DIM;
        for j in 0..D_DIM {
            let u = next_u01(state);
            pts[row + j] = prototypes[p_off + j] + (u * 3.6 - 1.8) + ((i as f64) * 1.0e-11) + jitter_tag;
        }
    }
    (pts, lbls)
}

fn generate_spatial_data() -> (Vec<f64>, Vec<usize>, Vec<f64>, Vec<usize>) {
    let mut state: u64 = 0x4B44545245454B4E;
    let mut prototypes = vec![0.0f64; 15 * D_DIM];
    let proto_cls: Vec<usize> = (0..15).map(|p| p % N_CLASSES).collect();
    for val in prototypes.iter_mut() {
        *val = next_u01(&mut state) * 16.0 - 8.0;
    }
    let (x_tr, y_tr) = sample_points(N_TRAIN, &prototypes, &proto_cls, &mut state, 0.0);
    let (x_q, y_q) = sample_points(N_QUERY, &prototypes, &proto_cls, &mut state, 5.0e-10);
    (x_tr, y_tr, x_q, y_q)
}

fn sort_indices_by_axis(indices: &mut [usize], pts: &[f64], lo: usize, hi: usize, axis: usize) {
    if hi <= lo {
        return;
    }
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(32);
    stack.push((lo, hi));
    while let Some((mut l, mut r)) = stack.pop() {
        while r - l > 12 {
            let mid = l + ((r - l) >> 1);
            if pts[indices[mid] * D_DIM + axis] < pts[indices[l] * D_DIM + axis] {
                indices.swap(l, mid);
            }
            if pts[indices[r] * D_DIM + axis] < pts[indices[l] * D_DIM + axis] {
                indices.swap(l, r);
            }
            if pts[indices[r] * D_DIM + axis] < pts[indices[mid] * D_DIM + axis] {
                indices.swap(mid, r);
            }
            let pivot = pts[indices[mid] * D_DIM + axis];
            let mut i = l;
            let mut j = r;
            loop {
                while pts[indices[i] * D_DIM + axis] < pivot {
                    i += 1;
                }
                while pts[indices[j] * D_DIM + axis] > pivot {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                indices.swap(i, j);
                i += 1;
                j -= 1;
            }
            if (j - l) > (r - (j + 1)) {
                if j > l {
                    stack.push((l, j));
                }
                l = j + 1;
            } else {
                if r > j + 1 {
                    stack.push((j + 1, r));
                }
                r = j;
            }
        }
        let mut k = l + 1;
        while k <= r {
            let idx_val = indices[k];
            let key = pts[idx_val * D_DIM + axis];
            let mut m = k;
            while m > l && pts[indices[m - 1] * D_DIM + axis] > key {
                indices[m] = indices[m - 1];
                m -= 1;
            }
            indices[m] = idx_val;
            k += 1;
        }
    }
}

fn build_kdtree(
    indices: &mut [usize],
    pts: &[f64],
    lo: usize,
    hi: usize,
    depth: usize,
    tree: &mut KdTree,
) -> isize {
    let axis = depth % D_DIM;
    sort_indices_by_axis(indices, pts, lo, hi, axis);
    let mid = lo + ((hi - lo) >> 1);

    let nid = tree.pt.len();
    tree.pt.push(indices[mid]);
    tree.axis.push(axis);
    tree.left.push(-1);
    tree.right.push(-1);

    if mid > lo {
        let l_id = build_kdtree(indices, pts, lo, mid - 1, depth + 1, tree);
        tree.left[nid] = l_id;
    }
    if mid < hi {
        let r_id = build_kdtree(indices, pts, mid + 1, hi, depth + 1, tree);
        tree.right[nid] = r_id;
    }
    nid as isize
}

fn knn_query(
    root: isize,
    pts: &[f64],
    q_off: usize,
    queries: &[f64],
    tree: &KdTree,
    stack: &mut Vec<isize>,
) -> ([(f64, usize); K_NEIGHBORS], u64) {
    let mut best = [(1.0e300f64, 0usize); K_NEIGHBORS];
    let mut visited: u64 = 0;
    stack.clear();
    stack.push(root);

    while let Some(nid_signed) = stack.pop() {
        if nid_signed < 0 {
            continue;
        }
        let nid = nid_signed as usize;
        visited += 1;
        let p_idx = tree.pt[nid];
        let p_off = p_idx * D_DIM;
        let mut d2 = 0.0f64;
        for j in 0..D_DIM {
            let diff = queries[q_off + j] - pts[p_off + j];
            d2 += diff * diff;
        }

        if d2 < best[K_NEIGHBORS - 1].0 {
            let mut pos = K_NEIGHBORS - 1;
            while pos > 0 && d2 < best[pos - 1].0 {
                best[pos] = best[pos - 1];
                pos -= 1;
            }
            best[pos] = (d2, p_idx);
        }

        let axis = tree.axis[nid];
        let diff_ax = queries[q_off + axis] - pts[p_off + axis];
        let (near_id, far_id) = if diff_ax <= 0.0 {
            (tree.left[nid], tree.right[nid])
        } else {
            (tree.right[nid], tree.left[nid])
        };

        if far_id >= 0 && (diff_ax * diff_ax) < best[K_NEIGHBORS - 1].0 {
            stack.push(far_id);
        }
        if near_id >= 0 {
            stack.push(near_id);
        }
    }
    (best, visited)
}

fn main() {
    let (x_tr, y_tr, x_q, y_q) = generate_spatial_data();

    let t0 = Instant::now();
    let mut indices: Vec<usize> = (0..N_TRAIN).collect();
    let mut tree = KdTree {
        pt: Vec::with_capacity(N_TRAIN),
        axis: Vec::with_capacity(N_TRAIN),
        left: Vec::with_capacity(N_TRAIN),
        right: Vec::with_capacity(N_TRAIN),
    };
    let root = build_kdtree(&mut indices, &x_tr, 0, N_TRAIN - 1, 0, &mut tree);

    let mut correct = 0usize;
    let mut total_visited: u64 = 0;
    let mut dist_sum = 0.0f64;
    let mut stack: Vec<isize> = Vec::with_capacity(64);

    for q in 0..N_QUERY {
        let (top_k, vis) = knn_query(root, &x_tr, q * D_DIM, &x_q, &tree, &mut stack);
        total_visited += vis;
        let mut votes = [0usize; N_CLASSES];
        for &(d2, pidx) in &top_k {
            dist_sum += d2;
            votes[y_tr[pidx]] += 1;
        }
        let mut best_cls = 0usize;
        let mut best_v = votes[0];
        for c in 1..N_CLASSES {
            if votes[c] > best_v {
                best_v = votes[c];
                best_cls = c;
            }
        }
        if best_cls == y_q[q] {
            correct += 1;
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let dsum_q = (dist_sum * 100.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex18_ml_kdtree_knn|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{}",
        elapsed_ms, correct, total_visited, dsum_q
    );
}
