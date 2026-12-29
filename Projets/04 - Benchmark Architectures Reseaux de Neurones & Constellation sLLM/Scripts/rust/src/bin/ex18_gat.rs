//! EX18 — GAT (Graph Attention Network, 2 couches, 4 têtes, CSR Power-Law) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const V_NODES: usize = 2048;
const DEG: usize = 12;
const N_EDGES: usize = V_NODES * DEG;
const D: usize = 64;
const HEADS: usize = 4;
const HD: usize = 16;
const N_CLS: usize = 16;
const B1_N: usize = 64;
const FULL_REPS: usize = 8;
const ALPHA: f32 = 0.2;

fn build_powerlaw_csr(seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut row_ptr = vec![0usize; V_NODES + 1];
    let mut col_idx = vec![0usize; N_EDGES];
    let mut state = seed;
    for u in 0..V_NODES {
        row_ptr[u] = u * DEG;
        let base = u * DEG;
        col_idx[base] = u;
        for e in 1..DEG {
            let r = C::splitmix64(&mut state);
            col_idx[base + e] = if e < 4 { (r % 64) as usize } else { (r % (V_NODES as u64)) as usize };
        }
    }
    row_ptr[V_NODES] = N_EDGES;
    (row_ptr, col_idx)
}

#[inline(always)]
fn elu(x: f32) -> f32 {
    if x > 0.0 { x } else { x.exp() - 1.0 }
}

fn gat_attn_scores(z: &[f32], a_src: &[f32], a_dst: &[f32], s_src: &mut [f32], s_dst: &mut [f32]) {
    for u in 0..V_NODES {
        let zu = &z[u * D..(u + 1) * D];
        for h in 0..HEADS {
            let off = h * HD;
            s_src[u * HEADS + h] = C::dot_f32(&zu[off..off + HD], &a_src[off..off + HD]);
            s_dst[u * HEADS + h] = C::dot_f32(&zu[off..off + HD], &a_dst[off..off + HD]);
        }
    }
}

fn gat_layer_agg_range(
    row_ptr: &[usize],
    col_idx: &[usize],
    z: &[f32],
    s_src: &[f32],
    s_dst: &[f32],
    out: &mut [f32],
    u0: usize,
    rows: usize,
) {
    let mut e_buf = [0.0_f32; DEG];
    let mut acc = [0.0_f32; HD];
    for dr in 0..rows {
        let u = u0 + dr;
        let start = row_ptr[u];
        let ou = &mut out[dr * D..(dr + 1) * D];
        for h in 0..HEADS {
            let off = h * HD;
            let su = s_src[u * HEADS + h];
            let mut mx = f32::NEG_INFINITY;
            for k in 0..DEG {
                let nb = col_idx[start + k];
                let mut val = su + s_dst[nb * HEADS + h];
                if val < 0.0 { val *= ALPHA; }
                e_buf[k] = val;
                if val > mx { mx = val; }
            }
            let mut sm = 0.0_f32;
            for k in 0..DEG {
                let ev = (e_buf[k] - mx).exp();
                e_buf[k] = ev;
                sm += ev;
            }
            let inv_sm = 1.0_f32 / sm;
            acc.fill(0.0);
            for k in 0..DEG {
                let nb = col_idx[start + k];
                let w = e_buf[k] * inv_sm;
                C::axpy_f32(w, &z[nb * D + off..nb * D + off + HD], &mut acc);
            }
            for d in 0..HD {
                ou[off + d] = elu(acc[d]);
            }
        }
    }
}

fn gat_layer_agg(
    row_ptr: &[usize],
    col_idx: &[usize],
    z: &[f32],
    s_src: &[f32],
    s_dst: &[f32],
    out: &mut [f32],
    n_threads: usize,
) {
    if n_threads > 1 {
        let chunk = (V_NODES / n_threads).max(64);
        out.par_chunks_mut(chunk * D).enumerate().for_each(|(ci, oc)| {
            let u0 = ci * chunk;
            let rows = oc.len() / D;
            gat_layer_agg_range(row_ptr, col_idx, z, s_src, s_dst, oc, u0, rows);
        });
    } else {
        gat_layer_agg_range(row_ptr, col_idx, z, s_src, s_dst, out, 0, V_NODES);
    }
}

fn gat_b1_query(
    u: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    x: &[f32],
    w1: &[f32],
    a1_src: &[f32],
    a1_dst: &[f32],
    w2: &[f32],
    a2_src: &[f32],
    a2_dst: &[f32],
    w_cls: &[f32],
    h1_loc: &mut [f32],
    z_w: &mut [f32],
    z_nb: &mut [f32],
    z2: &mut [f32],
    h2_u: &mut [f32],
    logits: &mut [f32],
) {
    let mut e_buf = [0.0_f32; DEG];
    let mut acc = [0.0_f32; HD];
    let u_start = row_ptr[u];
    for k in 0..DEG {
        let wk = col_idx[u_start + k];
        C::gemv_nt(w1, &x[wk * D..(wk + 1) * D], None, z_w, D, D, 1);
        let w_start = row_ptr[wk];
        for j in 0..DEG {
            let nb = col_idx[w_start + j];
            C::gemv_nt(w1, &x[nb * D..(nb + 1) * D], None, &mut z_nb[j * D..(j + 1) * D], D, D, 1);
        }
        let h1k = &mut h1_loc[k * D..(k + 1) * D];
        for h in 0..HEADS {
            let off = h * HD;
            let sw = C::dot_f32(&z_w[off..off + HD], &a1_src[off..off + HD]);
            let mut mx = f32::NEG_INFINITY;
            for j in 0..DEG {
                let sd = C::dot_f32(&z_nb[j * D + off..j * D + off + HD], &a1_dst[off..off + HD]);
                let mut val = sw + sd;
                if val < 0.0 { val *= ALPHA; }
                e_buf[j] = val;
                if val > mx { mx = val; }
            }
            let mut sm = 0.0_f32;
            for j in 0..DEG {
                let ev = (e_buf[j] - mx).exp();
                e_buf[j] = ev;
                sm += ev;
            }
            let inv_sm = 1.0_f32 / sm;
            acc.fill(0.0);
            for j in 0..DEG {
                C::axpy_f32(e_buf[j] * inv_sm, &z_nb[j * D + off..j * D + off + HD], &mut acc);
            }
            for d in 0..HD { h1k[off + d] = elu(acc[d]); }
        }
    }
    for k in 0..DEG {
        C::gemv_nt(w2, &h1_loc[k * D..(k + 1) * D], None, &mut z2[k * D..(k + 1) * D], D, D, 1);
    }
    for h in 0..HEADS {
        let off = h * HD;
        let su = C::dot_f32(&z2[off..off + HD], &a2_src[off..off + HD]);
        let mut mx = f32::NEG_INFINITY;
        for k in 0..DEG {
            let sd = C::dot_f32(&z2[k * D + off..k * D + off + HD], &a2_dst[off..off + HD]);
            let mut val = su + sd;
            if val < 0.0 { val *= ALPHA; }
            e_buf[k] = val;
            if val > mx { mx = val; }
        }
        let mut sm = 0.0_f32;
        for k in 0..DEG {
            let ev = (e_buf[k] - mx).exp();
            e_buf[k] = ev;
            sm += ev;
        }
        let inv_sm = 1.0_f32 / sm;
        acc.fill(0.0);
        for k in 0..DEG {
            C::axpy_f32(e_buf[k] * inv_sm, &z2[k * D + off..k * D + off + HD], &mut acc);
        }
        for d in 0..HD { h2_u[off + d] = elu(acc[d]); }
    }
    C::gemv_nt(w_cls, h2_u, None, logits, N_CLS, D, 1);
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..v.len() { if v[i] > v[best] { best = i; } }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let (row_ptr, col_idx) = build_powerlaw_csr(0x1801);
    let x = C::init_normal(V_NODES * D, 0.5, 0x1802);
    let w1 = C::init_uniform(D * D, 0.125, 0x1810);
    let a1_src = C::init_uniform(D, 0.25, 0x1811);
    let a1_dst = C::init_uniform(D, 0.25, 0x1812);
    let w2 = C::init_uniform(D * D, 0.125, 0x1820);
    let a2_src = C::init_uniform(D, 0.25, 0x1821);
    let a2_dst = C::init_uniform(D, 0.25, 0x1822);
    let w_cls = C::init_uniform(N_CLS * D, 0.125, 0x1830);

    let mut h1_loc = vec![0.0_f32; DEG * D];
    let mut z_w = vec![0.0_f32; D];
    let mut z_nb = vec![0.0_f32; DEG * D];
    let mut z2_loc = vec![0.0_f32; DEG * D];
    let mut h2_u = vec![0.0_f32; D];
    let mut log_u = vec![0.0_f32; N_CLS];

    let mut z1 = vec![0.0_f32; V_NODES * D];
    let mut s1_s = vec![0.0_f32; V_NODES * HEADS];
    let mut s1_d = vec![0.0_f32; V_NODES * HEADS];
    let mut h1 = vec![0.0_f32; V_NODES * D];
    let mut z2 = vec![0.0_f32; V_NODES * D];
    let mut s2_s = vec![0.0_f32; V_NODES * HEADS];
    let mut s2_d = vec![0.0_f32; V_NODES * HEADS];
    let mut h2 = vec![0.0_f32; V_NODES * D];
    let mut logits = vec![0.0_f32; V_NODES * N_CLS];

    let t0 = Instant::now();
    let mut b1_lat = Vec::with_capacity(B1_N);
    let mut h_exact = 0xCBF29CE484222325_u64;
    let mut b1_norm_sum = 0.0_f64;
    for q in 0..B1_N {
        let u = (q * 31 + 7) % V_NODES;
        let ts = Instant::now();
        gat_b1_query(
            u, &row_ptr, &col_idx, &x, &w1, &a1_src, &a1_dst, &w2, &a2_src, &a2_dst, &w_cls,
            &mut h1_loc, &mut z_w, &mut z_nb, &mut z2_loc, &mut h2_u, &mut log_u,
        );
        b1_lat.push(ts.elapsed().as_secs_f64() * 1e6);
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&log_u) as u64);
        b1_norm_sum += C::l2_norm_f64(&log_u);
    }

    let tb = Instant::now();
    for _ in 0..FULL_REPS {
        C::gemm_nt(&x, &w1, None, &mut z1, V_NODES, D, D, n_threads);
        gat_attn_scores(&z1, &a1_src, &a1_dst, &mut s1_s, &mut s1_d);
        gat_layer_agg(&row_ptr, &col_idx, &z1, &s1_s, &s1_d, &mut h1, n_threads);
        C::gemm_nt(&h1, &w2, None, &mut z2, V_NODES, D, D, n_threads);
        gat_attn_scores(&z2, &a2_src, &a2_dst, &mut s2_s, &mut s2_d);
        gat_layer_agg(&row_ptr, &col_idx, &z2, &s2_s, &s2_d, &mut h2, n_threads);
        C::gemm_nt(&h2, &w_cls, None, &mut logits, V_NODES, D, N_CLS, n_threads);
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1e3;

    let mut u = 0;
    while u < V_NODES {
        h_exact = C::fnv1a_u64_step(h_exact, argmax(&logits[u * N_CLS..(u + 1) * N_CLS]) as u64);
        u += 32;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let exact_str = format!("{h_exact:016x}");
    let v0 = b1_norm_sum / (B1_N as f64);
    let v1 = C::l2_norm_f64(&h1) / (V_NODES as f64);
    let v2 = C::l2_norm_f64(&logits) / (V_NODES as f64);
    let chk = C::format_validation(&exact_str, v0, v1, v2);
    let throughput = ((N_EDGES * 2 * FULL_REPS) as f64) / (batch_ms / 1000.0);
    C::print_result(
        "ex18_gat", n_threads, elapsed_ms, &chk,
        C::percentile_us(&mut b1_lat, 50.0),
        C::percentile_us(&mut b1_lat, 99.0),
        batch_ms, 0.0, throughput, "edges/s",
    );
}
