use std::thread;
use std::time::Instant;

const H: usize = 2050;
const W: usize = 2050;
const STEPS: usize = 40;

fn build_grid() -> Vec<f32> {
    let mut g = vec![0.0f32; H * W];
    let inv = 1.0f32 / 65536.0f32;
    for r in 0..H {
        let row = r * W;
        for c in 0..W {
            if r == 0 {
                g[row + c] = 50.0;
            } else if c == 0 {
                g[row + c] = 25.0;
            } else if r == H - 1 || c == W - 1 {
                g[row + c] = 0.0;
            } else {
                let idx = (row + c) as u32;
                let mut v = ((idx.wrapping_mul(2654435761) >> 16) as f32) * inv;
                if (960..1090).contains(&r) && (960..1090).contains(&c) {
                    v += 100.0;
                }
                g[row + c] = v;
            }
        }
    }
    g
}

fn step_row_major(src: &[f32], dst: &mut [f32], n_threads: usize) {
    let inner_rows = H - 2;
    let chunk = (inner_rows + n_threads - 1) / n_threads;
    let dst_inner = &mut dst[W..(H - 1) * W];
    thread::scope(|s| {
        for (tid, out_slice) in dst_inner.chunks_mut(chunk * W).enumerate() {
            let r_start = 1 + tid * chunk;
            s.spawn(move || {
                let n_rows = out_slice.len() / W;
                for lr in 0..n_rows {
                    let r = r_start + lr;
                    let up = (r - 1) * W;
                    let mid = r * W;
                    let dn = (r + 1) * W;
                    let out_row = &mut out_slice[lr * W..(lr + 1) * W];
                    for c in 1..(W - 1) {
                        out_row[c] = 0.50 * src[mid + c]
                            + 0.10 * (src[up + c] + src[dn + c] + src[mid + c - 1] + src[mid + c + 1])
                            + 0.025 * (src[up + c - 1] + src[up + c + 1] + src[dn + c - 1] + src[dn + c + 1]);
                    }
                }
            });
        }
    });
}

fn step_col_strided(src: &[f32], dst: &mut [f32], n_threads: usize) {
    // Acces non-coalesces par colonnes (sonde EXTRA, meme nombre de threads que row_major)
    let inner_cols = W - 2;
    let chunk = (inner_cols + n_threads - 1) / n_threads;
    let dst_ptr = dst.as_mut_ptr() as usize;
    thread::scope(|s| {
        for tid in 0..n_threads {
            let c0 = 1 + tid * chunk;
            let c1 = (c0 + chunk).min(W - 1);
            if c0 >= c1 {
                continue;
            }
            s.spawn(move || {
                let dp = dst_ptr as *mut f32;
                for c in c0..c1 {
                    for r in 1..(H - 1) {
                        let up = (r - 1) * W;
                        let mid = r * W;
                        let dn = (r + 1) * W;
                        let val = 0.50 * src[mid + c]
                            + 0.10 * (src[up + c] + src[dn + c] + src[mid + c - 1] + src[mid + c + 1])
                            + 0.025 * (src[up + c - 1] + src[up + c + 1] + src[dn + c - 1] + src[dn + c + 1]);
                        unsafe {
                            *dp.add(mid + c) = val;
                        }
                    }
                }
            });
        }
    });
}

fn main() {
    let init = build_grid();
    let mut a = init.clone();
    let mut b = init.clone();
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);

    let t0 = Instant::now();
    for _ in 0..STEPS {
        step_row_major(&a, &mut b, n_threads);
        std::mem::swap(&mut a, &mut b);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Sonde EXTRA : 10 pas coalesces vs strided (1 thread vs multi-thread, mesure sur 10 pas)
    let mut c1 = init.clone();
    let mut c2 = init.clone();
    let tc = Instant::now();
    for _ in 0..10 {
        step_row_major(&c1, &mut c2, n_threads);
        std::mem::swap(&mut c1, &mut c2);
    }
    let coal_ms = tc.elapsed().as_secs_f64() * 1000.0;

    let mut s1 = init.clone();
    let mut s2 = init;
    let ts = Instant::now();
    for _ in 0..10 {
        step_col_strided(&s1, &mut s2, n_threads);
        std::mem::swap(&mut s1, &mut s2);
    }
    let strided_ms = ts.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &a {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (STEPS as f64) * 2.0 * ((H - 2) as f64) * ((W - 2) as f64) * 4.0;
    let gbs = bytes / (ms * 1.0e6);

    println!(
        "EXTRA|coalesced_10_ms={:.3}|strided_10_ms={:.3}|penalty_x={:.2}",
        coal_ms,
        strided_ms,
        strided_ms / coal_ms
    );
    println!(
        "RESULT|exercise=ex06_stencil_2d|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        ms,
        ms,
        gbs,
        sum,
        l2,
        a[1 * W + 1],
        a[1024 * W + 1024],
        a[2048 * W + 2048]
    );
}
