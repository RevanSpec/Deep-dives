// EX01 - Crible d'Eratosthene (N = 5_000_000) - Rust.

use std::time::Instant;

const N: usize = 5_000_000;

fn run_sieve(n: usize) -> (u64, u64) {
    let mut is_prime = vec![1u8; n + 1];
    is_prime[0] = 0;
    is_prime[1] = 0;

    let mut p: usize = 2;
    while p * p <= n {
        if is_prime[p] == 1 {
            let mut j = p * p;
            while j <= n {
                is_prime[j] = 0;
                j += p;
            }
        }
        p += 1;
    }

    let mut count: u64 = 0;
    let mut total: u64 = 0;
    for i in 2..=n {
        if is_prime[i] == 1 {
            count += 1;
            total += i as u64;
        }
    }
    (count, total)
}

fn main() {
    let t0 = Instant::now();
    let (count, total) = run_sieve(N);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RESULT|exercise=ex01_sieve|lang=rust|elapsed_ms={:.6}|checksum={}:{}",
        elapsed_ms, count, total
    );
}
