// EX10 - Backtracking Bitboard N-Reines (N=0..3, 13, 14) & Levenshtein Adversarial - Rust.

use std::time::Instant;

const SEQ_LEN: usize = 1200;

fn dfs_queens(cols: u32, d1: u32, d2: u32, mask: u32) -> u64 {
    if cols == mask {
        return 1;
    }
    let mut avail = mask & !(cols | d1 | d2);
    let mut count: u64 = 0;
    while avail != 0 {
        let bit = avail & avail.wrapping_neg();
        avail ^= bit;
        count += dfs_queens(cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1, mask);
    }
    count
}

fn solve_nqueens(n: u32) -> u64 {
    if n == 0 {
        return 1;
    }
    let mask = (1u32 << n) - 1;
    dfs_queens(0, 0, 0, mask)
}

fn levenshtein(a: &[u8], b: &[u8]) -> usize {
    let na = a.len();
    let nb = b.len();
    if na == 0 {
        return nb;
    }
    if nb == 0 {
        return na;
    }
    let mut prev: Vec<usize> = (0..=nb).collect();
    let mut curr: Vec<usize> = vec![0; nb + 1];

    for i in 1..=na {
        curr[0] = i;
        let ai = a[i - 1];
        for j in 1..=nb {
            let cost = if ai == b[j - 1] { 0 } else { 1 };
            let del_c = prev[j] + 1;
            let ins_c = curr[j - 1] + 1;
            let sub_c = prev[j - 1] + cost;
            let m = if del_c < ins_c { del_c } else { ins_c };
            curr[j] = if sub_c < m { sub_c } else { m };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[nb]
}

fn build_sequences(length: usize) -> (Vec<u8>, Vec<u8>) {
    let alphabet = b"ACGT";
    let mut state: u64 = 0x777788889999AAAA;
    let mut s1 = vec![0u8; length];
    let mut s2 = vec![0u8; length];

    for i in 0..length {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        let r = z ^ (z >> 31);
        let base = alphabet[((i % 7) + (i / 19)) & 3];
        s1[i] = if r % 11 == 0 { alphabet[(r & 3) as usize] } else { base };
        s2[i] = if r % 9 == 0 { alphabet[((r >> 8) & 3) as usize] } else { base };
    }
    (s1, s2)
}

fn main() {
    let (s1, s2) = build_sequences(SEQ_LEN);

    let t0 = Instant::now();
    let q0 = solve_nqueens(0);
    let q1 = solve_nqueens(1);
    let q2 = solve_nqueens(2);
    let q3 = solve_nqueens(3);
    let q8 = solve_nqueens(8);
    let q13 = solve_nqueens(13);
    let q14 = solve_nqueens(14);
    let q_edges = q0 * 10000 + q1 * 1000 + q2 * 100 + q3 * 10 + q8;

    let d_empty = levenshtein(b"", b"");
    let d_left = levenshtein(b"", b"edgecase");
    let d_right = levenshtein(b"edgecase", b"");
    let same_a = vec![b'a'; 300];
    let disj_z = vec![b'z'; 200];
    let d_same = levenshtein(&same_a, &same_a);
    let d_disjoint = levenshtein(&same_a[..200], &disj_z);
    let edge_dp = d_empty + d_left + d_right + d_same + d_disjoint;

    let main_dp = levenshtein(&s1, &s2);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "RESULT|exercise=ex10_backtrack_dp|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{}:{}:{}",
        elapsed_ms, q_edges, q13, q14, edge_dp, main_dp
    );
}
