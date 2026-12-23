use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::time::Instant;

const CSV_ROWS: usize = 150_000;
const LZ_SIZE: usize = 1_048_576;
const LZ_WINDOW: usize = 4095;
const LZ_HASH_SIZE: usize = 4096;

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325;
    for &b in data {
        h = (h ^ (b as u64)).wrapping_mul(0x100000001B3);
    }
    h
}

fn build_lz_input() -> Vec<u8> {
    let tokens: [&[u8; 16]; 8] = [
        b"INFO:sensor=001;",
        b"WARN:temp=42.5C;",
        b"DATA:pressure=99",
        b"OK:checksum=1234",
        b"NODE:cluster=EU;",
        b"SYNC:epoch=9981;",
        b"FLOW:rate=1024b;",
        b"STAT:idle=0.012;",
    ];
    let mut out = vec![0u8; LZ_SIZE];
    let mut pos: usize = 0;
    let mut state: u64 = 0x2424242424242424;
    while pos < LZ_SIZE {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let tok = tokens[((state >> 32) & 7) as usize];
        let n = if LZ_SIZE - pos < 16 { LZ_SIZE - pos } else { 16 };
        for k in 0..n {
            out[pos + k] = tok[k];
        }
        if n == 16 && ((state >> 24) & 3) == 0 {
            out[pos + 12] = 48 + (((state >> 16) % 10) as u8);
            out[pos + 13] = 48 + (((state >> 8) % 10) as u8);
        }
        pos += n;
    }
    out
}

fn lz77_compress(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    let mut head = vec![-1_i32; LZ_HASH_SIZE];
    let mut out = Vec::with_capacity(n / 2);
    let mut pos: usize = 0;
    while pos < n {
        let mut best_len: usize = 0;
        let mut best_dist: usize = 0;
        if pos + 4 <= n {
            let h = (((src[pos] as usize) * 31 + (src[pos + 1] as usize)) * 31
                + (src[pos + 2] as usize))
                & 4095;
            let prev = head[h];
            head[h] = pos as i32;
            if prev >= 0 {
                let p = prev as usize;
                if pos - p <= LZ_WINDOW {
                    let max_l = if n - pos >= 18 { 18 } else { n - pos };
                    let mut mlen: usize = 0;
                    while mlen < max_l && src[p + mlen] == src[pos + mlen] {
                        mlen += 1;
                    }
                    if mlen >= 4 {
                        best_len = mlen;
                        best_dist = pos - p;
                    }
                }
            }
        }
        if best_len >= 4 {
            out.push(0xFF);
            out.push(((best_dist >> 4) & 0xFF) as u8);
            out.push((((best_dist & 0xF) << 4) | (best_len - 4)) as u8);
            pos += best_len;
        } else {
            let b = src[pos];
            if b == 0xFF {
                out.push(0xFF);
                out.push(0x00);
                out.push(0x00);
            } else {
                out.push(b);
            }
            pos += 1;
        }
    }
    out
}

fn lz77_decompress(comp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(LZ_SIZE);
    let mut i: usize = 0;
    let n = comp.len();
    while i < n {
        let b = comp[i];
        i += 1;
        if b == 0xFF {
            let hi = comp[i] as usize;
            let lo = comp[i + 1] as usize;
            i += 2;
            let dist = (hi << 4) | (lo >> 4);
            if dist == 0 {
                out.push(0xFF);
            } else {
                let mlen = (lo & 0xF) + 4;
                let start = out.len() - dist;
                for k in 0..mlen {
                    let v = out[start + k];
                    out.push(v);
                }
            }
        } else {
            out.push(b);
        }
    }
    out
}

#[inline(always)]
fn push_u64_ascii(buf: &mut Vec<u8>, mut val: u64) {
    if val == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut len = 0usize;
    while val > 0 {
        tmp[len] = b'0' + (val % 10) as u8;
        val /= 10;
        len += 1;
    }
    while len > 0 {
        len -= 1;
        buf.push(tmp[len]);
    }
}

#[inline(always)]
fn parse_csv_line(line: &[u8]) -> (u64, u64, u64, u64) {
    let mut vals = [0u64; 4];
    let mut idx = 0usize;
    let mut acc = 0u64;
    for &b in line {
        if b == b',' {
            if idx < 4 {
                vals[idx] = acc;
                idx += 1;
                acc = 0;
            }
        } else if b >= b'0' && b <= b'9' {
            acc = acc * 10 + (b - b'0') as u64;
        }
    }
    if idx < 4 {
        vals[idx] = acc;
    }
    (vals[0], vals[1], vals[2], vals[3])
}

fn run_benchmark() -> String {
    let csv_path = "/tmp/lab01_ex24_rust.csv";
    let lz_path = "/tmp/lab01_ex24_rust.lz";

    // Phase A : écriture streaming CSV puis lecture + parsing manuel
    {
        let file = File::create(csv_path).unwrap();
        let mut writer = BufWriter::with_capacity(65536, file);
        let mut chunk = Vec::with_capacity(65536);
        for i in 0..CSV_ROWS {
            let iu = i as u64;
            let sensor = iu & 63;
            let v1 = (iu.wrapping_mul(2654435761) >> 12) & 0xFFFF;
            let v2 = (iu.wrapping_mul(2246822519) >> 12) & 0xFFFF;
            push_u64_ascii(&mut chunk, iu);
            chunk.push(b',');
            push_u64_ascii(&mut chunk, sensor);
            chunk.push(b',');
            push_u64_ascii(&mut chunk, v1);
            chunk.push(b',');
            push_u64_ascii(&mut chunk, v2);
            chunk.push(b'\n');
            if chunk.len() >= 60000 {
                writer.write_all(&chunk).unwrap();
                chunk.clear();
            }
        }
        if !chunk.is_empty() {
            writer.write_all(&chunk).unwrap();
        }
        writer.flush().unwrap();
    }

    let mut csv_rows: usize = 0;
    let mut csv_sum: u64 = 0;
    {
        let file = File::open(csv_path).unwrap();
        let mut reader = BufReader::with_capacity(65536, file);
        let mut line = Vec::with_capacity(64);
        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line).unwrap();
            if n == 0 {
                break;
            }
            let (rid, sensor, v1, v2) = parse_csv_line(&line);
            csv_sum = csv_sum
                .wrapping_add(rid)
                .wrapping_add(sensor * 7)
                .wrapping_add(v1 * 13)
                .wrapping_add(v2 * 29);
            csv_rows += 1;
        }
    }
    let _ = fs::remove_file(csv_path);

    // Phase B : compression LZ77 + aller-retour disque + décompression + FNV-1a
    let orig = build_lz_input();
    let comp = lz77_compress(&orig);
    {
        let file = File::create(lz_path).unwrap();
        let mut writer = BufWriter::with_capacity(65536, file);
        writer.write_all(&comp).unwrap();
        writer.flush().unwrap();
    }
    let mut comp_read = Vec::with_capacity(comp.len());
    {
        let mut file = File::open(lz_path).unwrap();
        file.read_to_end(&mut comp_read).unwrap();
    }
    let _ = fs::remove_file(lz_path);

    let decomp = lz77_decompress(&comp_read);
    let h_orig = fnv1a_64(&orig);
    let h_dec = fnv1a_64(&decomp);
    format!("{csv_rows}:{csv_sum}:{}:{h_orig:016x}:{h_dec:016x}", comp_read.len())
}

fn main() {
    let t0 = Instant::now();
    let checksum = run_benchmark();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RESULT|exercise=ex24_am_io_compression|lang=rust|elapsed_ms={:.3}|checksum={}",
        elapsed_ms, checksum
    );
}
