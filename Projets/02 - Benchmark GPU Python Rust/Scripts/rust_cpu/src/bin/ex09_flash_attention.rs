use std::thread;
use std::time::Instant;

const BH: usize = 16;
const T: usize = 2048;
const D: usize = 64;
const INV_SQRT_D: f32 = 0.125; // 1 / sqrt(64)

fn build_qkv() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = BH * T * D;
    let mut q = vec![0.0f32; total];
    let mut k = vec![0.0f32; total];
    let mut v = vec![0.0f32; total];
    for h in 0..BH {
        for t in 0..T {
            let outlier = t % 127 == 0;
            let base = (h * T + t) * D;
            for d in 0..D {
                let idx = (base + d) as u32;
                let mut qv = ((idx.wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.015;
                let mut kv = ((idx.wrapping_mul(2246822519) >> 24) as i32 - 128) as f32 * 0.015;
                let vv = ((idx.wrapping_mul(3266489917) >> 24) as i32 - 128) as f32 * 0.015;
                if outlier && d < 8 {
                    qv *= 4.0;
                    kv *= 4.0;
                }
                q[base + d] = qv;
                k[base + d] = kv;
                v[base + d] = vv;
            }
        }
    }
    (q, k, v)
}

fn main() {
    let (q, k, v) = build_qkv();
    let mut out = vec![0.0f32; BH * T * D];
    let head_stride = T * D;

    let t0 = Instant::now();
    thread::scope(|s| {
        for (h, out_h) in out.chunks_mut(head_stride).enumerate() {
            let q_h = &q[h * head_stride..(h + 1) * head_stride];
            let k_h = &k[h * head_stride..(h + 1) * head_stride];
            let v_h = &v[h * head_stride..(h + 1) * head_stride];
            s.spawn(move || {
                let mut acc = [0.0f32; D];
                for i in 0..T {
                    let qi = &q_h[i * D..(i + 1) * D];
                    let mut m = f32::NEG_INFINITY;
                    let mut l = 0.0f32;
                    acc.fill(0.0);
                    for j in 0..=i {
                        let kj = &k_h[j * D..(j + 1) * D];
                        let mut dot = 0.0f32;
                        for d in 0..D {
                            dot += qi[d] * kj[d];
                        }
                        let score = dot * INV_SQRT_D;
                        let m_new = m.max(score);
                        let alpha = (m - m_new).exp();
                        let p = (score - m_new).exp();
                        l = l * alpha + p;
                        let vj = &v_h[j * D..(j + 1) * D];
                        for d in 0..D {
                            acc[d] = acc[d] * alpha + p * vj[d];
                        }
                        m = m_new;
                    }
                    let inv_l = 1.0f32 / l;
                    let oi = &mut out_h[i * D..(i + 1) * D];
                    for d in 0..D {
                        oi[d] = acc[d] * inv_l;
                    }
                }
            });
        }
    });
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &x in &out {
        let xf = x as f64;
        sum += xf;
        sum_sq += xf * xf;
    }
    let l2 = sum_sq.sqrt();
    let flops = 2.0 * (BH as f64) * (T as f64) * (T as f64) * (D as f64);
    let tflops = flops / (ms * 1.0e9);

    println!(
        "RESULT|exercise=ex09_flash_attention|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=TFLOP/s|metric_val={:.4}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        ms,
        ms,
        tflops,
        l2,
        sum,
        out[0],
        out[1024 * D + 31],
        out[((BH - 1) * T + (T - 1)) * D + (D - 1)]
    );
}
