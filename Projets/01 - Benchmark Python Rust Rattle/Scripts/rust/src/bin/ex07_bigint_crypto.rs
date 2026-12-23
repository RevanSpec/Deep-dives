// EX07 - Arithmetique 128 bits, Bornes u64::MAX, Carmichael & Pollard-Rho - Rust.

use std::time::Instant;

const WITNESSES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1795265022];
const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

const EDGE_CASES: [u64; 18] = [
    0,
    1,
    2,
    3,
    4,
    561,
    1729,
    2047,
    41041,
    825265,
    321197185,
    341550071728321,
    (1u64 << 61) - 1,
    1u64 << 63,
    4294967291u64 * 4294967291u64,
    18446744073709551533,
    18446744073709551557,
    18446744073709551615,
];

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn mod_mul(a: u64, b: u64, m: u64) -> u64 {
    (((a as u128) * (b as u128)) % (m as u128)) as u64
}

#[inline]
fn mod_sq_add(y: u64, c: u64, m: u64) -> u64 {
    ((((y as u128) * (y as u128)) + (c as u128)) % (m as u128)) as u64
}

fn mod_pow(base: u64, mut exp: u64, m: u64) -> u64 {
    if m <= 1 {
        return 0;
    }
    let mut res: u64 = 1;
    let mut b = base % m;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = mod_mul(res, b, m);
        }
        exp >>= 1;
        if exp > 0 {
            b = mod_mul(b, b, m);
        }
    }
    res
}

fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for &p in &SMALL_PRIMES {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s: u32 = 0;
    while (d & 1) == 0 {
        d >>= 1;
        s += 1;
    }
    for &a in &WITNESSES {
        let a_mod = a % n;
        if a_mod == 0 {
            continue;
        }
        let mut x = mod_pow(a_mod, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 0..(s - 1) {
            x = mod_mul(x, x, n);
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

fn brent_rho(n: u64) -> u64 {
    if (n & 1) == 0 {
        return 2;
    }
    for &p in &SMALL_PRIMES {
        if n % p == 0 {
            return p;
        }
    }
    let mut c: u64 = 1;
    loop {
        let mut y: u64 = 2;
        let m: u64 = 128;
        let mut g: u64 = 1;
        let mut r: u64 = 1;
        let mut q: u64 = 1;
        let mut x: u64 = 2;
        let mut ys: u64 = 2;

        while g == 1 {
            x = y;
            for _ in 0..r {
                y = mod_sq_add(y, c, n);
            }
            let mut k: u64 = 0;
            while k < r && g == 1 {
                ys = y;
                let lim = if m < (r - k) { m } else { r - k };
                for _ in 0..lim {
                    y = mod_sq_add(y, c, n);
                    let diff = if x >= y { x - y } else { y - x };
                    q = mod_mul(q, diff, n);
                }
                g = gcd_u64(q, n);
                k += m;
            }
            r <<= 1;
        }
        if g == n {
            loop {
                ys = mod_sq_add(ys, c, n);
                let diff = if x >= ys { x - ys } else { ys - x };
                g = gcd_u64(diff, n);
                if g > 1 {
                    break;
                }
            }
        }
        if g != n {
            return g;
        }
        c += 1;
    }
}

fn factorize(n: u64, out: &mut Vec<u64>) {
    if n <= 1 {
        return;
    }
    if is_prime_u64(n) {
        out.push(n);
        return;
    }
    let d = brent_rho(n);
    factorize(d, out);
    factorize(n / d, out);
}

fn run_suite() -> (usize, usize, u64) {
    let mut edge_primes: usize = 0;
    let mut h: u64 = 0xCBF29CE484222325;
    let mut factors: Vec<u64> = Vec::with_capacity(16);

    for &n in &EDGE_CASES {
        if is_prime_u64(n) {
            edge_primes += 1;
        }
        if n >= 2 {
            factors.clear();
            factorize(n, &mut factors);
            factors.sort();
            let mut prod: u64 = 1;
            for &f in &factors {
                prod = prod.wrapping_mul(f);
                h = (h ^ f).wrapping_mul(0x100000001B3);
            }
            assert_eq!(prod, n);
        }
    }

    let mut state: u64 = 0xA5A5F0F012345678;
    let mut random_primes: usize = 0;
    for _ in 0..4000 {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        let cand = (z ^ (z >> 31)) | (1u64 << 62) | 1;
        if is_prime_u64(cand) {
            random_primes += 1;
        }
    }

    for _ in 0..250 {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        let num = ((z ^ (z >> 31)) & ((1u64 << 56) - 1)) | (1u64 << 54) | 1;
        factors.clear();
        factorize(num, &mut factors);
        factors.sort();
        for &f in &factors {
            h = (h ^ f).wrapping_mul(0x100000001B3);
        }
    }

    (edge_primes, random_primes, h)
}

fn main() {
    let t0 = Instant::now();
    let (edge_p, rand_p, h) = run_suite();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RESULT|exercise=ex07_bigint_crypto|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{:016x}",
        elapsed_ms, edge_p, rand_p, h
    );
}
