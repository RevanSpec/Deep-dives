// EX02 - Multiplication de matrices denses f64 (256 x 256, i-k-j) - Rust.

use std::time::Instant;

const N: usize = 256;

fn build_matrices(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0f64; n * n];
    let mut b = vec![0.0f64; n * n];
    for i in 0..n {
        let row = i * n;
        for j in 0..n {
            a[row + j] = ((i * 31 + j * 17) % 97) as f64 * 0.01;
            b[row + j] = ((i * 13 + j * 29) % 89) as f64 * 0.01;
        }
    }
    (a, b)
}

fn matmul_ikj(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; n * n];
    for i in 0..n {
        let row_i = i * n;
        for k in 0..n {
            let aik = a[row_i + k];
            let row_k = k * n;
            for j in 0..n {
                c[row_i + j] += aik * b[row_k + j];
            }
        }
    }
    c
}

fn main() {
    let (a, b) = build_matrices(N);
    let t0 = Instant::now();
    let c = matmul_ikj(&a, &b, N);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut weighted: f64 = 0.0;
    for (idx, &val) in c.iter().enumerate() {
        weighted += val * ((idx % 7) + 1) as f64;
    }
    let checksum = (weighted * 1000.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex02_matmul|lang=rust|elapsed_ms={:.6}|checksum={}",
        elapsed_ms, checksum
    );
}
