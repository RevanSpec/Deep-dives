use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

const M: usize = 262_144; // 2^18
const ITERS: usize = 20;

fn build_csr() -> (Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut row_ptr = Vec::with_capacity(M + 1);
    row_ptr.push(0u32);
    let mut total: u32 = 0;
    for r in 0..M {
        let deg: u32 = if (r & 4095) == 0 {
            16_384
        } else if (r & 255) == 0 {
            512
        } else {
            16
        };
        total += deg;
        row_ptr.push(total);
    }
    let nnz = total as usize;
    let mut col_idx = vec![0u32; nnz];
    let mut vals = vec![0.0f32; nnz];
    for r in 0..M {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        let deg = end - start;
        let scale = 0.85f32 / (deg as f32);
        let rh = (r as u32).wrapping_mul(2654435761);
        for k in 0..deg {
            let p = start + k;
            let col = ((rh ^ (k as u32).wrapping_mul(2246822519)) >> 14) & 0x3FFFF;
            col_idx[p] = col;
            let sign = if ((r ^ k) & 1) == 0 { 1.0f32 } else { -0.5f32 };
            vals[p] = sign * scale;
        }
    }
    let mut x = vec![0.0f32; M];
    let mut b = vec![0.0f32; M];
    for r in 0..M {
        x[r] = 1.0 + ((r & 63) as f32) * 0.01;
        b[r] = 0.15 + (((r.wrapping_mul(17)) & 31) as f32) * 0.01;
    }
    (row_ptr, col_idx, vals, x, b)
}

fn spmv_dynamic(
    row_ptr: &[u32],
    col_idx: &[u32],
    vals: &[f32],
    x: &[f32],
    b: &[f32],
    y: &mut [f32],
    n_threads: usize,
) {
    // Work-stealing par blocs de 256 lignes pour equilibrer les hubs 16384 NNZ
    let next_block = AtomicUsize::new(0);
    let block_rows = 256usize;
    let n_blocks = (M + block_rows - 1) / block_rows;
    let y_ptr = y.as_mut_ptr() as usize;

    thread::scope(|s| {
        for _ in 0..n_threads {
            let nb = &next_block;
            s.spawn(move || {
                let yp = y_ptr as *mut f32;
                loop {
                    let blk = nb.fetch_add(1, Ordering::Relaxed);
                    if blk >= n_blocks {
                        break;
                    }
                    let r0 = blk * block_rows;
                    let r1 = (r0 + block_rows).min(M);
                    for r in r0..r1 {
                        let start = row_ptr[r] as usize;
                        let end = row_ptr[r + 1] as usize;
                        let mut acc = 0.0f32;
                        for p in start..end {
                            let c = col_idx[p] as usize;
                            acc += vals[p] * unsafe { *x.get_unchecked(c) };
                        }
                        unsafe {
                            *yp.add(r) = acc + b[r];
                        }
                    }
                }
            });
        }
    });
}

fn main() {
    let (row_ptr, col_idx, vals, mut x, b) = build_csr();
    let nnz = col_idx.len();
    let mut y = vec![0.0f32; M];
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);

    let t0 = Instant::now();
    for _ in 0..ITERS {
        spmv_dynamic(&row_ptr, &col_idx, &vals, &x, &b, &mut y, n_threads);
        std::mem::swap(&mut x, &mut y);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &x {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (ITERS as f64) * ((nnz as f64) * 8.0 + (M as f64) * 16.0);
    let gbs = bytes / (ms * 1.0e6);

    println!(
        "RESULT|exercise=ex07_spmv_csr_powerlaw|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}",
        ms, ms, gbs, sum, l2, x[0], x[4096], x[12345], x[M - 1]
    );
}
