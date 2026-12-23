// EX03 - Tri Quicksort iteratif (N = 300_000 entiers u64) - Rust.

use std::time::Instant;

const N: usize = 300_000;

fn generate_data(n: usize) -> Vec<u64> {
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let mut arr = vec![0u64; n];
    for item in arr.iter_mut() {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        *item = z ^ (z >> 31);
    }
    arr
}

fn quicksort_iterative(arr: &mut [u64]) {
    let n = arr.len();
    if n <= 1 {
        return;
    }
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
    stack.push((0, n - 1));

    while let Some((mut lo, mut hi)) = stack.pop() {
        while hi - lo > 16 {
            let mid = lo + ((hi - lo) >> 1);
            if arr[mid] < arr[lo] {
                arr.swap(lo, mid);
            }
            if arr[hi] < arr[lo] {
                arr.swap(lo, hi);
            }
            if arr[hi] < arr[mid] {
                arr.swap(mid, hi);
            }
            let pivot = arr[mid];

            let mut i = lo;
            let mut j = hi;
            loop {
                while arr[i] < pivot {
                    i += 1;
                }
                while arr[j] > pivot {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                arr.swap(i, j);
                i += 1;
                j -= 1;
            }

            let left_len = j - lo;
            let right_len = hi - (j + 1);
            if left_len > right_len {
                if j > lo {
                    stack.push((lo, j));
                }
                lo = j + 1;
            } else {
                if hi > j + 1 {
                    stack.push((j + 1, hi));
                }
                hi = j;
            }
        }

        let mut k = lo + 1;
        while k <= hi {
            let key = arr[k];
            let mut m = k;
            while m > lo && arr[m - 1] > key {
                arr[m] = arr[m - 1];
                m -= 1;
            }
            arr[m] = key;
            k += 1;
        }
    }
}

fn checksum_array(arr: &[u64]) -> (u8, u64) {
    let mut sorted_ok: u8 = 1;
    for i in 1..arr.len() {
        if arr[i - 1] > arr[i] {
            sorted_ok = 0;
            break;
        }
    }
    let mut h: u64 = 0xCBF29CE484222325;
    for &x in arr {
        h = (h ^ x).wrapping_mul(0x100000001B3);
    }
    (sorted_ok, h)
}

fn main() {
    let mut arr = generate_data(N);
    let t0 = Instant::now();
    quicksort_iterative(&mut arr);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (sorted_ok, h) = checksum_array(&arr);
    println!(
        "RESULT|exercise=ex03_sort|lang=rust|elapsed_ms={:.6}|checksum={}:{:016x}",
        elapsed_ms, sorted_ok, h
    );
}
