// EX05 - Frequence de mots & HashMap (300_000 mots) - Rust.

use std::collections::HashMap;
use std::time::Instant;

const NUM_WORDS: usize = 300_000;
const VOCAB_SIZE: usize = 2048;
const MULT: u64 = 2685821657736338717;

fn build_vocab(size: usize) -> Vec<String> {
    let consonants = b"bcdfghjklmnpqrstvwxz";
    let vowels = b"aeiouy";
    let mut vocab = Vec::with_capacity(size);

    for idx in 0..size {
        let length = 4 + (idx % 6);
        let mut h: u64 = ((idx as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15);
        let mut bytes = Vec::with_capacity(length);
        for pos in 0..length {
            h = (h ^ (h >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            if pos % 2 == 0 {
                bytes.push(consonants[(h as usize) % consonants.len()]);
            } else {
                bytes.push(vowels[(h as usize) % vowels.len()]);
            }
        }
        vocab.push(String::from_utf8(bytes).unwrap());
    }
    vocab
}

fn build_corpus(num_words: usize, vocab: &[String]) -> String {
    let mut state: u64 = 0x123456789ABCDEF0;
    let vlen = vocab.len() as u64;
    let mut out = String::with_capacity(num_words * 8);

    for i in 0..num_words {
        if i > 0 {
            out.push(' ');
        }
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r = state.wrapping_mul(MULT);
        let u = (r % vlen) as usize;
        let v = ((r >> 16) % vlen) as usize;
        let w = &vocab[if u < v { u } else { v }];

        if i % 5 == 0 {
            let b = w.as_bytes();
            out.push((b[0] - 32) as char);
            out.push_str(&w[1..]);
        } else {
            out.push_str(w);
        }

        if i % 23 == 0 {
            out.push('.');
        } else if i % 11 == 0 {
            out.push(',');
        }
    }
    out
}

fn count_word_frequencies(text: &str) -> (usize, usize, Vec<(String, usize)>) {
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut total_tokens: usize = 0;
    let mut buf: Vec<u8> = Vec::with_capacity(32);

    for &b in text.as_bytes() {
        if (65..=90).contains(&b) {
            buf.push(b + 32);
        } else if (97..=122).contains(&b) {
            buf.push(b);
        } else if !buf.is_empty() {
            let word = String::from_utf8(buf.clone()).unwrap();
            buf.clear();
            if let Some(c) = counts.get_mut(&word) {
                *c += 1;
            } else {
                counts.insert(word, 1);
            }
            total_tokens += 1;
        }
    }
    if !buf.is_empty() {
        let word = String::from_utf8(buf).unwrap();
        if let Some(c) = counts.get_mut(&word) {
            *c += 1;
        } else {
            counts.insert(word, 1);
        }
        total_tokens += 1;
    }

    let distinct = counts.len();
    let mut items: Vec<(String, usize)> = counts.into_iter().collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items.truncate(10);
    (distinct, total_tokens, items)
}

fn fnv1a_top10(top10: &[(String, usize)]) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325;
    for (word, cnt) in top10 {
        let entry = format!("{}:{};", word, cnt);
        for &b in entry.as_bytes() {
            h = (h ^ (b as u64)).wrapping_mul(0x100000001B3);
        }
    }
    h
}

fn main() {
    let vocab = build_vocab(VOCAB_SIZE);
    let corpus = build_corpus(NUM_WORDS, &vocab);

    let t0 = Instant::now();
    let (distinct, total_tokens, top10) = count_word_frequencies(&corpus);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let h = fnv1a_top10(&top10);
    println!(
        "RESULT|exercise=ex05_wordfreq|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{:016x}",
        elapsed_ms, distinct, total_tokens, h
    );
}
