//! Bibliothèque commune LAB-04 (Rust natif : -C target-cpu=native AVX2/FMA + Rayon).
//! Noyaux SGEMM / SGEMV tuilés en registres AVX2/FMA (4×4 micro-kernel), PRNG SplitMix64,
//! primitives NN et formatage RESULT/EXTRA.

use rayon::prelude::*;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::*;

const SCALE_U53: f64 = 1.0 / 9007199254740992.0;

#[inline(always)]
pub fn get_threads() -> usize {
    std::env::var("LAB04_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(8)
        .max(1)
}

#[inline(always)]
pub fn get_mode(n_threads: usize) -> &'static str {
    if n_threads <= 1 { "1t" } else { "mt" }
}

pub fn init_rayon(n_threads: usize) {
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build_global();
}

#[inline(always)]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn init_uniform(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let sc = scale as f64;
    let mut out = vec![0.0_f32; n];
    for v in &mut out {
        let u = splitmix64(&mut state);
        *v = (((u >> 11) as f64 * SCALE_U53) * 2.0 - 1.0) as f32 * (sc as f32);
    }
    out
}

pub fn init_normal(n: usize, std: f32, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mult = 1.4142135623730951_f64 * (std as f64);
    let mut out = vec![0.0_f32; n];
    for v in &mut out {
        let mut s = 0.0_f64;
        for _ in 0..6 {
            let u = splitmix64(&mut state);
            s += (u >> 11) as f64 * SCALE_U53;
        }
        *v = ((s - 3.0) * mult) as f32;
    }
    out
}

pub fn init_u64(n: usize, seed: u64) -> Vec<u64> {
    let mut state = seed;
    let mut out = vec![0_u64; n];
    for v in &mut out {
        *v = splitmix64(&mut state);
    }
    out
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Produit scalaire AVX2+FMA (2 accumulateurs 256-bit indépendants)
#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let a0 = _mm256_loadu_ps(ap.add(i));
            let b0 = _mm256_loadu_ps(bp.add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            let a1 = _mm256_loadu_ps(ap.add(i + 8));
            let b1 = _mm256_loadu_ps(bp.add(i + 8));
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let a0 = _mm256_loadu_ps(ap.add(i));
            let b0 = _mm256_loadu_ps(bp.add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            i += 8;
        }
        let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        return sum;
    }
    #[allow(unreachable_code)]
    {
        let mut acc = [0.0_f32; 8];
        let mut i = 0;
        while i + 8 <= n {
            for k in 0..8 { acc[k] += a[i + k] * b[i + k]; }
            i += 8;
        }
        let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        while i < n { sum += a[i] * b[i]; i += 1; }
        sum
    }
}

/// AXPY AVX2+FMA : y[j] += alpha * x[j]
#[inline(always)]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        let va = _mm256_set1_ps(alpha);
        let mut i = 0usize;
        while i + 16 <= n {
            let x0 = _mm256_loadu_ps(xp.add(i));
            let y0 = _mm256_loadu_ps(yp.add(i));
            _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(va, x0, y0));
            let x1 = _mm256_loadu_ps(xp.add(i + 8));
            let y1 = _mm256_loadu_ps(yp.add(i + 8));
            _mm256_storeu_ps(yp.add(i + 8), _mm256_fmadd_ps(va, x1, y1));
            i += 16;
        }
        while i + 8 <= n {
            let x0 = _mm256_loadu_ps(xp.add(i));
            let y0 = _mm256_loadu_ps(yp.add(i));
            _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(va, x0, y0));
            i += 8;
        }
        while i < n {
            *yp.add(i) += alpha * *xp.add(i);
            i += 1;
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n { y[i] += alpha * x[i]; }
}

/// 4-row GEMV micro-kernel : lit `x` 1 seule fois pour 4 lignes de W
#[inline]
fn gemv_4rows(w: &[f32], x: &[f32], r0: usize, in_dim: usize) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        let xp = x.as_ptr();
        let w0 = w.as_ptr().add(r0 * in_dim);
        let w1 = w.as_ptr().add((r0 + 1) * in_dim);
        let w2 = w.as_ptr().add((r0 + 2) * in_dim);
        let w3 = w.as_ptr().add((r0 + 3) * in_dim);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= in_dim {
            let xv = _mm256_loadu_ps(xp.add(i));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(i)), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(i)), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(i)), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3.add(i)), xv, a3);
            i += 8;
        }
        let mut s = [hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3)];
        while i < in_dim {
            let xv = *xp.add(i);
            s[0] += *w0.add(i) * xv;
            s[1] += *w1.add(i) * xv;
            s[2] += *w2.add(i) * xv;
            s[3] += *w3.add(i) * xv;
            i += 1;
        }
        return s;
    }
    #[allow(unreachable_code)]
    [
        dot_f32(&w[r0 * in_dim..(r0 + 1) * in_dim], x),
        dot_f32(&w[(r0 + 1) * in_dim..(r0 + 2) * in_dim], x),
        dot_f32(&w[(r0 + 2) * in_dim..(r0 + 3) * in_dim], x),
        dot_f32(&w[(r0 + 3) * in_dim..(r0 + 4) * in_dim], x),
    ]
}

/// GEMV : y[out_dim] = W[out_dim, in_dim] * x[in_dim] (+ bias optionnel)
pub fn gemv_nt(
    w: &[f32],
    x: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    out_dim: usize,
    in_dim: usize,
    n_threads: usize,
) {
    let work = out_dim * in_dim;
    // Seuil réaliste pour éviter le coût de wake-up threads sur les micro-GEMV B=1
    if n_threads > 1 && work >= 1_048_576 && out_dim >= 128 {
        let chunk = ((out_dim / n_threads) & !3).max(32);
        y[..out_dim].par_chunks_mut(chunk).enumerate().for_each(|(ci, yc)| {
            let r_base = ci * chunk;
            let len = yc.len();
            let mut dr = 0;
            while dr + 4 <= len {
                let s = gemv_4rows(w, x, r_base + dr, in_dim);
                if let Some(b) = bias {
                    for u in 0..4 { yc[dr + u] = s[u] + b[r_base + dr + u]; }
                } else {
                    for u in 0..4 { yc[dr + u] = s[u]; }
                }
                dr += 4;
            }
            while dr < len {
                let r = r_base + dr;
                let mut acc = dot_f32(&w[r * in_dim..(r + 1) * in_dim], x);
                if let Some(b) = bias { acc += b[r]; }
                yc[dr] = acc;
                dr += 1;
            }
        });
    } else {
        let mut r = 0;
        while r + 4 <= out_dim {
            let s = gemv_4rows(w, x, r, in_dim);
            if let Some(b) = bias {
                for u in 0..4 { y[r + u] = s[u] + b[r + u]; }
            } else {
                for u in 0..4 { y[r + u] = s[u]; }
            }
            r += 4;
        }
        while r < out_dim {
            let mut acc = dot_f32(&w[r * in_dim..(r + 1) * in_dim], x);
            if let Some(b) = bias { acc += b[r]; }
            y[r] = acc;
            r += 1;
        }
    }
}

/// Micro-kernel 4×4 registre AVX2+FMA pour C[m,n] = A[m,k] * B[n,k]^T
#[inline]
fn gemm_nt_4x4(a: &[f32], b: &[f32], i0: usize, j0: usize, k: usize) -> [[f32; 4]; 4] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        let a0 = a.as_ptr().add(i0 * k);
        let a1 = a.as_ptr().add((i0 + 1) * k);
        let a2 = a.as_ptr().add((i0 + 2) * k);
        let a3 = a.as_ptr().add((i0 + 3) * k);
        let b0 = b.as_ptr().add(j0 * k);
        let b1 = b.as_ptr().add((j0 + 1) * k);
        let b2 = b.as_ptr().add((j0 + 2) * k);
        let b3 = b.as_ptr().add((j0 + 3) * k);
        let mut c00 = _mm256_setzero_ps(); let mut c01 = _mm256_setzero_ps();
        let mut c02 = _mm256_setzero_ps(); let mut c03 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps(); let mut c11 = _mm256_setzero_ps();
        let mut c12 = _mm256_setzero_ps(); let mut c13 = _mm256_setzero_ps();
        let mut c20 = _mm256_setzero_ps(); let mut c21 = _mm256_setzero_ps();
        let mut c22 = _mm256_setzero_ps(); let mut c23 = _mm256_setzero_ps();
        let mut c30 = _mm256_setzero_ps(); let mut c31 = _mm256_setzero_ps();
        let mut c32 = _mm256_setzero_ps(); let mut c33 = _mm256_setzero_ps();
        let mut kk = 0usize;
        while kk + 8 <= k {
            let bv0 = _mm256_loadu_ps(b0.add(kk));
            let bv1 = _mm256_loadu_ps(b1.add(kk));
            let bv2 = _mm256_loadu_ps(b2.add(kk));
            let bv3 = _mm256_loadu_ps(b3.add(kk));

            let av0 = _mm256_loadu_ps(a0.add(kk));
            c00 = _mm256_fmadd_ps(av0, bv0, c00); c01 = _mm256_fmadd_ps(av0, bv1, c01);
            c02 = _mm256_fmadd_ps(av0, bv2, c02); c03 = _mm256_fmadd_ps(av0, bv3, c03);

            let av1 = _mm256_loadu_ps(a1.add(kk));
            c10 = _mm256_fmadd_ps(av1, bv0, c10); c11 = _mm256_fmadd_ps(av1, bv1, c11);
            c12 = _mm256_fmadd_ps(av1, bv2, c12); c13 = _mm256_fmadd_ps(av1, bv3, c13);

            let av2 = _mm256_loadu_ps(a2.add(kk));
            c20 = _mm256_fmadd_ps(av2, bv0, c20); c21 = _mm256_fmadd_ps(av2, bv1, c21);
            c22 = _mm256_fmadd_ps(av2, bv2, c22); c23 = _mm256_fmadd_ps(av2, bv3, c23);

            let av3 = _mm256_loadu_ps(a3.add(kk));
            c30 = _mm256_fmadd_ps(av3, bv0, c30); c31 = _mm256_fmadd_ps(av3, bv1, c31);
            c32 = _mm256_fmadd_ps(av3, bv2, c32); c33 = _mm256_fmadd_ps(av3, bv3, c33);

            kk += 8;
        }
        let mut out = [
            [hsum256_ps(c00), hsum256_ps(c01), hsum256_ps(c02), hsum256_ps(c03)],
            [hsum256_ps(c10), hsum256_ps(c11), hsum256_ps(c12), hsum256_ps(c13)],
            [hsum256_ps(c20), hsum256_ps(c21), hsum256_ps(c22), hsum256_ps(c23)],
            [hsum256_ps(c30), hsum256_ps(c31), hsum256_ps(c32), hsum256_ps(c33)],
        ];
        while kk < k {
            let bv = [*b0.add(kk), *b1.add(kk), *b2.add(kk), *b3.add(kk)];
            let av = [*a0.add(kk), *a1.add(kk), *a2.add(kk), *a3.add(kk)];
            for r in 0..4 {
                for c in 0..4 { out[r][c] += av[r] * bv[c]; }
            }
            kk += 1;
        }
        return out;
    }
    #[allow(unreachable_code)]
    {
        let mut out = [[0.0_f32; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] = dot_f32(&a[(i0 + r) * k..(i0 + r + 1) * k], &b[(j0 + c) * k..(j0 + c + 1) * k]);
            }
        }
        out
    }
}

fn gemm_nt_rows(a: &[f32], b: &[f32], bias: Option<&[f32]>, c_chunk: &mut [f32], i0: usize, rows: usize, k: usize, n: usize) {
    let mut r = 0;
    while r + 4 <= rows {
        let mut j = 0;
        while j + 4 <= n {
            let tile = gemm_nt_4x4(a, b, i0 + r, j, k);
            if let Some(bi) = bias {
                for dr in 0..4 {
                    let row = &mut c_chunk[(r + dr) * n..(r + dr + 1) * n];
                    for dj in 0..4 { row[j + dj] = tile[dr][dj] + bi[j + dj]; }
                }
            } else {
                for dr in 0..4 {
                    let row = &mut c_chunk[(r + dr) * n..(r + dr + 1) * n];
                    for dj in 0..4 { row[j + dj] = tile[dr][dj]; }
                }
            }
            j += 4;
        }
        while j < n {
            let bj = &b[j * k..(j + 1) * k];
            let bv = bias.map(|bi| bi[j]).unwrap_or(0.0);
            for dr in 0..4 {
                c_chunk[(r + dr) * n + j] = dot_f32(&a[(i0 + r + dr) * k..(i0 + r + dr + 1) * k], bj) + bv;
            }
            j += 1;
        }
        r += 4;
    }
    while r < rows {
        let ar = &a[(i0 + r) * k..(i0 + r + 1) * k];
        let cr = &mut c_chunk[r * n..(r + 1) * n];
        let mut j = 0;
        while j + 4 <= n {
            let s = gemv_4rows(b, ar, j, k);
            if let Some(bi) = bias {
                for dj in 0..4 { cr[j + dj] = s[dj] + bi[j + dj]; }
            } else {
                for dj in 0..4 { cr[j + dj] = s[dj]; }
            }
            j += 4;
        }
        while j < n {
            let mut acc = dot_f32(ar, &b[j * k..(j + 1) * k]);
            if let Some(bi) = bias { acc += bi[j]; }
            cr[j] = acc;
            j += 1;
        }
        r += 1;
    }
}

/// GEMM NT : C[m, n] = A[m, k] * B[n, k]^T (+ bias[n] optionnel)
pub fn gemm_nt(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    n_threads: usize,
) {
    if m == 1 {
        gemv_nt(b, &a[..k], bias, &mut c[..n], n, k, n_threads);
        return;
    }
    let work = m * k * n;
    if n_threads > 1 && work >= 2_097_152 && m >= 16 {
        let row_chunk = ((m / n_threads) & !3).max(4);
        c[..m * n].par_chunks_mut(row_chunk * n).enumerate().for_each(|(ci, c_chunk)| {
            let i0 = ci * row_chunk;
            let rows = c_chunk.len() / n;
            gemm_nt_rows(a, b, bias, c_chunk, i0, rows, k, n);
        });
    } else {
        gemm_nt_rows(a, b, bias, &mut c[..m * n], 0, m, k, n);
    }
}

/// GEMM : C[m, n] = A[m, k] * B[k, n] (+ bias[n] optionnel) — ordre i-k-j AVX2+FMA + Rayon
pub fn gemm(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    n_threads: usize,
) {
    let work = m * k * n;
    if n_threads > 1 && work >= 2_097_152 && m >= 16 {
        let row_chunk = (m / n_threads).max(4);
        c[..m * n].par_chunks_mut(row_chunk * n).enumerate().for_each(|(ci, c_chunk)| {
            let i0 = ci * row_chunk;
            let rows = c_chunk.len() / n;
            gemm_block_rows(a, b, bias, c_chunk, i0, rows, k, n);
        });
    } else {
        gemm_block_rows(a, b, bias, &mut c[..m * n], 0, m, k, n);
    }
}

#[inline]
fn gemm_block_rows(
    a: &[f32],
    b: &[f32],
    bias: Option<&[f32]>,
    c_chunk: &mut [f32],
    i0: usize,
    rows: usize,
    k: usize,
    n: usize,
) {
    for r in 0..rows {
        let c_row = &mut c_chunk[r * n..(r + 1) * n];
        if let Some(bi) = bias {
            c_row.copy_from_slice(bi);
        } else {
            c_row.fill(0.0);
        }
        let a_row = &a[(i0 + r) * k..(i0 + r + 1) * k];
        for kk in 0..k {
            axpy_f32(a_row[kk], &b[kk * n..(kk + 1) * n], c_row);
        }
    }
}

/// GEMM TN : C[m, n] = A[k, m]^T * B[k, n]
pub fn gemm_tn(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    n_threads: usize,
) {
    let work = m * k * n;
    if n_threads > 1 && work >= 2_097_152 && m >= 16 {
        let row_chunk = (m / n_threads).max(8);
        c[..m * n].par_chunks_mut(row_chunk * n).enumerate().for_each(|(ci, c_chunk)| {
            let i0 = ci * row_chunk;
            let rows = c_chunk.len() / n;
            c_chunk.fill(0.0);
            for kk in 0..k {
                let b_row = &b[kk * n..(kk + 1) * n];
                for r in 0..rows {
                    let av = a[kk * m + (i0 + r)];
                    axpy_f32(av, b_row, &mut c_chunk[r * n..(r + 1) * n]);
                }
            }
        });
    } else {
        c[..m * n].fill(0.0);
        for kk in 0..k {
            let b_row = &b[kk * n..(kk + 1) * n];
            for i in 0..m {
                let av = a[kk * m + i];
                axpy_f32(av, b_row, &mut c[i * n..(i + 1) * n]);
            }
        }
    }
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    let c = 0.7978845608_f32 * (x + 0.044715_f32 * x * x * x);
    0.5_f32 * x * (1.0_f32 + c.tanh())
}

pub fn rms_norm_row(x: &[f32], gamma: &[f32], out: &mut [f32], eps: f32) -> f32 {
    let n = x.len();
    let ss = dot_f32(x, x);
    let inv = 1.0_f32 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * gamma[i];
    }
    inv
}

pub fn layer_norm_row(x: &[f32], gamma: &[f32], beta: &[f32], out: &mut [f32], eps: f32) {
    let n = x.len();
    let inv_n = 1.0_f32 / (n as f32);
    let mut mean = 0.0_f32;
    for &v in x { mean += v; }
    mean *= inv_n;
    let mut var = 0.0_f32;
    for &v in x { let d = v - mean; var += d * d; }
    let inv_std = 1.0_f32 / (var * inv_n + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for &v in x.iter() { if v > mx { mx = v; } }
    let mut sum = 0.0_f32;
    for v in x.iter_mut() { let e = (*v - mx).exp(); *v = e; sum += e; }
    let inv = 1.0_f32 / sum;
    for v in x.iter_mut() { *v *= inv; }
}

pub fn adamw_step(w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, step: usize) {
    let b1 = 0.9_f32;
    let b2 = 0.999_f32;
    let eps = 1e-8_f32;
    let bc1 = 1.0_f32 - b1.powi(step as i32);
    let bc2 = 1.0_f32 - b2.powi(step as i32);
    let step_lr = lr / bc1;
    let inv_sqrt_bc2 = 1.0_f32 / bc2.sqrt();
    let decay = 1.0_f32 - lr * wd;
    for i in 0..w.len() {
        let gi = g[i];
        let mi = b1 * m[i] + (1.0_f32 - b1) * gi;
        let vi = b2 * v[i] + (1.0_f32 - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        w[i] = w[i] * decay - step_lr * mi / (vi.sqrt() * inv_sqrt_bc2 + eps);
    }
}

pub fn percentile_us(samples: &mut [f64], p: f64) -> f64 {
    if samples.is_empty() { return 0.0; }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = (((p / 100.0) * ((samples.len() - 1) as f64)) as usize).min(samples.len() - 1);
    samples[idx]
}

pub fn l2_norm_f64(v: &[f32]) -> f64 {
    let mut s = 0.0_f64;
    for &x in v { let xd = x as f64; s += xd * xd; }
    s.sqrt()
}

pub fn fnv1a_u64_step(h: u64, val: u64) -> u64 {
    (h ^ val).wrapping_mul(0x100000001B3)
}

pub fn format_validation(exact: &str, v0: f64, v1: f64, v2: f64) -> String {
    format!("exact={exact},v0={v0:.5},v1={v1:.5},v2={v2:.5}")
}

#[allow(clippy::too_many_arguments)]
pub fn print_result(
    exercise: &str,
    n_threads: usize,
    elapsed_ms: f64,
    checksum: &str,
    b1_p50_us: f64,
    b1_p99_us: f64,
    batch_ms: f64,
    train_ms: f64,
    throughput: f64,
    unit: &str,
) {
    let mode = get_mode(n_threads);
    println!("RESULT|exercise={exercise}|lang=rust|mode={mode}|elapsed_ms={elapsed_ms:.3}|checksum={checksum}");
    println!("EXTRA|b1_p50_us={b1_p50_us:.2}|b1_p99_us={b1_p99_us:.2}|batch_ms={batch_ms:.3}|train_ms={train_ms:.3}|throughput={throughput:.2}|unit={unit}");
}
