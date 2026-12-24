use std::thread;
use std::time::Instant;

const W: usize = 4096;
const H: usize = 2048;
const N: usize = W * H;

fn build_hdr() -> Vec<f32> {
    let mut img = vec![0.0f32; N];
    let scale = 4.0f32 / 4096.0f32;
    for i in 0..N {
        img[i] = (((i as u32).wrapping_mul(2654435761) >> 20) as f32) * scale;
    }
    img
}

fn main() {
    let img = build_hdr();
    let mut t1 = vec![0.0f32; N];
    let mut t2 = vec![0.0f32; N];
    let mut out = vec![0.0f32; N];
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
    let chunk_r = (H + n_threads - 1) / n_threads;

    let t0 = Instant::now();
    // Passe 1 : Flou gaussien horizontal 5-taps
    thread::scope(|s| {
        for (tid, slice) in t1.chunks_mut(chunk_r * W).enumerate() {
            let r0 = tid * chunk_r;
            let src = &img;
            s.spawn(move || {
                let rows = slice.len() / W;
                for lr in 0..rows {
                    let row = (r0 + lr) * W;
                    let dst = &mut slice[lr * W..(lr + 1) * W];
                    for c in 0..W {
                        let cm2 = c.saturating_sub(2);
                        let cm1 = c.saturating_sub(1);
                        let cp1 = (c + 1).min(W - 1);
                        let cp2 = (c + 2).min(W - 1);
                        dst[c] = 0.0625 * src[row + cm2]
                            + 0.25 * src[row + cm1]
                            + 0.375 * src[row + c]
                            + 0.25 * src[row + cp1]
                            + 0.0625 * src[row + cp2];
                    }
                }
            });
        }
    });
    // Passe 2 : Flou gaussien vertical 5-taps
    thread::scope(|s| {
        for (tid, slice) in t2.chunks_mut(chunk_r * W).enumerate() {
            let r0 = tid * chunk_r;
            let src = &t1;
            s.spawn(move || {
                let rows = slice.len() / W;
                for lr in 0..rows {
                    let r = r0 + lr;
                    let rm2 = r.saturating_sub(2) * W;
                    let rm1 = r.saturating_sub(1) * W;
                    let rc = r * W;
                    let rp1 = (r + 1).min(H - 1) * W;
                    let rp2 = (r + 2).min(H - 1) * W;
                    let dst = &mut slice[lr * W..(lr + 1) * W];
                    for c in 0..W {
                        dst[c] = 0.0625 * src[rm2 + c]
                            + 0.25 * src[rm1 + c]
                            + 0.375 * src[rc + c]
                            + 0.25 * src[rp1 + c]
                            + 0.0625 * src[rp2 + c];
                    }
                }
            });
        }
    });
    // Passe 3 : ACES Filmic Tone Mapping + Gamma
    let chunk_n = (N + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for (src_c, dst_c) in t2.chunks(chunk_n).zip(out.chunks_mut(chunk_n)) {
            s.spawn(move || {
                for (&x, y) in src_c.iter().zip(dst_c.iter_mut()) {
                    let num = x * (2.51 * x + 0.03);
                    let den = x * (2.43 * x + 0.59) + 0.14;
                    let m = (num / den).clamp(0.0, 1.0);
                    *y = m.powf(0.45454545);
                }
            });
        }
    });
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &out {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = 3.0 * 2.0 * (N as f64) * 4.0;
    let gbs = bytes / (ms * 1.0e6);

    println!(
        "RESULT|exercise=ex16_am_multi_gpu_portability|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        ms, ms, gbs, l2, sum, out[0], out[(H / 2) * W + (W / 2)], out[N - 1]
    );
}
