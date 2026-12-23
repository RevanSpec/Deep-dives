// EX04 - Simulation Monte Carlo Pi (N = 5_000_000 tirages, Xorshift64*) - Rust.

use std::time::Instant;

const N: u64 = 5_000_000;
const MULT: u64 = 2685821657736338717;
const SCALE: f64 = 1.0 / 9007199254740992.0; // 2^-53

fn run_montecarlo(n: u64) -> u64 {
    let mut state: u64 = 0x2545F4914F6CDD1D;
    let mut inside: u64 = 0;

    for _ in 0..n {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r1 = state.wrapping_mul(MULT);
        let x = ((r1 >> 11) as f64) * SCALE;

        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r2 = state.wrapping_mul(MULT);
        let y = ((r2 >> 11) as f64) * SCALE;

        if x * x + y * y <= 1.0 {
            inside += 1;
        }
    }
    inside
}

fn main() {
    let t0 = Instant::now();
    let inside = run_montecarlo(N);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let pi_est = 4.0 * (inside as f64) / (N as f64);
    println!(
        "RESULT|exercise=ex04_montecarlo|lang=rust|elapsed_ms={:.6}|checksum={}:{:.6}",
        elapsed_ms, inside, pi_est
    );
}
