use std::thread;
use std::time::Instant;

const BATCH: usize = 512;
const IN: usize = 1024;
const HID: usize = 2048;
const OUT: usize = 512;
const STEPS: usize = 8;

const LR: f32 = 1.0e-3;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1.0e-8;
const WD: f32 = 0.01;

fn build_data() -> (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut x = vec![0.0f32; BATCH * IN];
    for i in 0..x.len() {
        x[i] = (((i as u32).wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.01;
    }
    let mut targets = vec![0u32; BATCH];
    for r in 0..BATCH {
        targets[r] = ((r as u32).wrapping_mul(17) + 5) % (OUT as u32);
    }
    let mut w1 = vec![0.0f32; IN * HID];
    for i in 0..w1.len() {
        w1[i] = (((i as u32).wrapping_mul(2246822519) >> 24) as i32 - 128) as f32 * 0.0005;
    }
    let mut w2 = vec![0.0f32; HID * OUT];
    for i in 0..w2.len() {
        w2[i] = (((i as u32).wrapping_mul(3266489917) >> 24) as i32 - 128) as f32 * 0.0005;
    }
    (x, targets, w1, w2)
}

// Cache-blocked multi-thread GEMM: C (m x n) = A (m x k) * B (k x n)
fn gemm_nn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, n_threads: usize) {
    let chunk = (m + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for (tid, c_slice) in c.chunks_mut(chunk * n).enumerate() {
            let r0 = tid * chunk;
            s.spawn(move || {
                let rows = c_slice.len() / n;
                c_slice.fill(0.0);
                for kk in (0..k).step_by(64) {
                    let k_end = (kk + 64).min(k);
                    for lr in 0..rows {
                        let a_row = &a[(r0 + lr) * k..(r0 + lr + 1) * k];
                        let c_row = &mut c_slice[lr * n..(lr + 1) * n];
                        for p in kk..k_end {
                            let av = a_row[p];
                            let b_row = &b[p * n..(p + 1) * n];
                            for j in 0..n {
                                c_row[j] += av * b_row[j];
                            }
                        }
                    }
                }
            });
        }
    });
}

// C (m x n) = A (m x k) * B^T (n x k)
fn gemm_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, n_threads: usize) {
    let chunk = (m + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for (tid, c_slice) in c.chunks_mut(chunk * n).enumerate() {
            let r0 = tid * chunk;
            s.spawn(move || {
                let rows = c_slice.len() / n;
                for lr in 0..rows {
                    let a_row = &a[(r0 + lr) * k..(r0 + lr + 1) * k];
                    let c_row = &mut c_slice[lr * n..(lr + 1) * n];
                    for j in 0..n {
                        let b_row = &b[j * k..(j + 1) * k];
                        let mut acc = 0.0f32;
                        for p in 0..k {
                            acc += a_row[p] * b_row[p];
                        }
                        c_row[j] = acc;
                    }
                }
            });
        }
    });
}

// C (m x n) = A^T (k x m) * B (k x n)
fn gemm_tn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, n_threads: usize) {
    let chunk = (m + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for (tid, c_slice) in c.chunks_mut(chunk * n).enumerate() {
            let r0 = tid * chunk;
            s.spawn(move || {
                let rows = c_slice.len() / n;
                c_slice.fill(0.0);
                for p in 0..k {
                    let a_p = &a[p * m..(p + 1) * m];
                    let b_p = &b[p * n..(p + 1) * n];
                    for lr in 0..rows {
                        let av = a_p[r0 + lr];
                        let c_row = &mut c_slice[lr * n..(lr + 1) * n];
                        for j in 0..n {
                            c_row[j] += av * b_p[j];
                        }
                    }
                }
            });
        }
    });
}

fn adamw_update(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], bc1: f32, bc2: f32) {
    let decay = 1.0 - LR * WD;
    for i in 0..p.len() {
        let gi = g[i];
        let mi = BETA1 * m[i] + (1.0 - BETA1) * gi;
        let vi = BETA2 * v[i] + (1.0 - BETA2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        let m_hat = mi / bc1;
        let v_hat = vi / bc2;
        p[i] = p[i] * decay - LR * m_hat / (v_hat.sqrt() + EPS);
    }
}

fn main() {
    let (x, targets, mut w1, mut w2) = build_data();
    let mut b1 = vec![0.0f32; HID];
    let mut b2 = vec![0.0f32; OUT];

    let mut mw1 = vec![0.0f32; w1.len()];
    let mut vw1 = vec![0.0f32; w1.len()];
    let mut mb1 = vec![0.0f32; b1.len()];
    let mut vb1 = vec![0.0f32; b1.len()];
    let mut mw2 = vec![0.0f32; w2.len()];
    let mut vw2 = vec![0.0f32; w2.len()];
    let mut mb2 = vec![0.0f32; b2.len()];
    let mut vb2 = vec![0.0f32; b2.len()];

    let mut h = vec![0.0f32; BATCH * HID];
    let mut logits = vec![0.0f32; BATCH * OUT];
    let mut dlogits = vec![0.0f32; BATCH * OUT];
    let mut dh = vec![0.0f32; BATCH * HID];
    let mut dw2 = vec![0.0f32; HID * OUT];
    let mut db2 = vec![0.0f32; OUT];
    let mut dw1 = vec![0.0f32; IN * HID];
    let mut db1 = vec![0.0f32; HID];

    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
    let mut loss_start = 0.0f64;
    let mut loss_end = 0.0f64;

    let t0 = Instant::now();
    for step in 1..=STEPS {
        // Forward 1: H = ReLU(X @ W1 + b1)
        gemm_nn(&x, &w1, &mut h, BATCH, HID, IN, n_threads);
        for r in 0..BATCH {
            let row = &mut h[r * HID..(r + 1) * HID];
            for j in 0..HID {
                let v = row[j] + b1[j];
                row[j] = if v > 0.0 { v } else { 0.0 };
            }
        }
        // Forward 2: Logits = H @ W2 + b2
        gemm_nn(&h, &w2, &mut logits, BATCH, OUT, HID, n_threads);
        let mut loss_sum = 0.0f64;
        let inv_b = 1.0f32 / (BATCH as f32);
        for r in 0..BATCH {
            let row = &mut logits[r * OUT..(r + 1) * OUT];
            let drow = &mut dlogits[r * OUT..(r + 1) * OUT];
            let mut max_v = f32::NEG_INFINITY;
            for j in 0..OUT {
                row[j] += b2[j];
                if row[j] > max_v {
                    max_v = row[j];
                }
            }
            let mut expsum = 0.0f32;
            for j in 0..OUT {
                let e = (row[j] - max_v).exp();
                drow[j] = e;
                expsum += e;
            }
            let inv_sum = 1.0f32 / expsum;
            let tgt = targets[r] as usize;
            loss_sum += -(row[tgt] - max_v - expsum.ln()) as f64;
            for j in 0..OUT {
                let p = drow[j] * inv_sum;
                drow[j] = (p - if j == tgt { 1.0 } else { 0.0 }) * inv_b;
            }
        }
        let loss = loss_sum / (BATCH as f64);
        if step == 1 {
            loss_start = loss;
        }
        loss_end = loss;

        // Backward 2: dW2 = H^T @ dLogits, db2 = sum(dLogits)
        gemm_tn(&h, &dlogits, &mut dw2, HID, OUT, BATCH, n_threads);
        db2.fill(0.0);
        for r in 0..BATCH {
            let drow = &dlogits[r * OUT..(r + 1) * OUT];
            for j in 0..OUT {
                db2[j] += drow[j];
            }
        }
        // Backward 1: dH = (dLogits @ W2^T) * (H > 0)
        gemm_nt(&dlogits, &w2, &mut dh, BATCH, HID, OUT, n_threads);
        for i in 0..dh.len() {
            if h[i] <= 0.0 {
                dh[i] = 0.0;
            }
        }
        gemm_tn(&x, &dh, &mut dw1, IN, HID, BATCH, n_threads);
        db1.fill(0.0);
        for r in 0..BATCH {
            let drow = &dh[r * HID..(r + 1) * HID];
            for j in 0..HID {
                db1[j] += drow[j];
            }
        }

        // AdamW update
        let bc1 = 1.0 - BETA1.powi(step as i32);
        let bc2 = 1.0 - BETA2.powi(step as i32);
        adamw_update(&mut w1, &dw1, &mut mw1, &mut vw1, bc1, bc2);
        adamw_update(&mut b1, &db1, &mut mb1, &mut vb1, bc1, bc2);
        adamw_update(&mut w2, &dw2, &mut mw2, &mut vw2, bc1, bc2);
        adamw_update(&mut b2, &db2, &mut mb2, &mut vb2, bc1, bc2);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let l2_w1 = w1.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let l2_w2 = w2.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let flops = (STEPS as f64) * 6.0 * (BATCH as f64) * ((IN * HID + HID * OUT) as f64);
    let tflops = flops / (ms * 1.0e9);

    println!("EXTRA|loss_start={:.5}|loss_end={:.5}", loss_start, loss_end);
    println!(
        "RESULT|exercise=ex12_train_mlp_adamw|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=TFLOP/s|metric_val={:.4}|checksum=fp:{:.5}:{:.5}:{:.4}:{:.4}:{:.6}",
        ms, ms, tflops, loss_start, loss_end, l2_w1, l2_w2, b2[0]
    );
}
