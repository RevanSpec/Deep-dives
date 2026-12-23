use std::time::Instant;

const N_PACKETS: usize = 150_000;

#[derive(Clone, Copy)]
enum ParseError {
    Truncated,
    VarintOverflow,
    InvalidTag,
    InvalidUtf8,
    RangeViolation,
    BadCrc,
}

impl ParseError {
    #[inline(always)]
    fn idx(self) -> usize {
        match self {
            ParseError::Truncated => 0,
            ParseError::VarintOverflow => 1,
            ParseError::InvalidTag => 2,
            ParseError::InvalidUtf8 => 3,
            ParseError::RangeViolation => 4,
            ParseError::BadCrc => 5,
        }
    }
}

fn build_crc32_table() -> [u32; 256] {
    let mut tbl = [0u32; 256];
    for i in 0..256 {
        let mut c = i as u32;
        for _ in 0..8 {
            if (c & 1) != 0 {
                c = 0xEDB88320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
        }
        tbl[i] = c;
    }
    tbl
}

#[inline(always)]
fn crc32_bytes(tbl: &[u32; 256], data: &[u8]) -> u32 {
    let mut c = 0xFFFFFFFF_u32;
    for &b in data {
        c = tbl[((c ^ (b as u32)) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFFFFFF
}

fn encode_varint(out: &mut Vec<u8>, mut val: usize) {
    loop {
        let b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            out.push(b | 0x80);
        } else {
            out.push(b);
            break;
        }
    }
}

fn push_u32_le(out: &mut Vec<u8>, v: u32) {
    out.push((v & 0xFF) as u8);
    out.push(((v >> 8) & 0xFF) as u8);
    out.push(((v >> 16) & 0xFF) as u8);
    out.push(((v >> 24) & 0xFF) as u8);
}

#[inline(always)]
fn read_u32_le(data: &[u8], pos: usize) -> u32 {
    (data[pos] as u32)
        | ((data[pos + 1] as u32) << 8)
        | ((data[pos + 2] as u32) << 16)
        | ((data[pos + 3] as u32) << 24)
}

fn build_corpus(tbl: &[u32; 256]) -> Vec<Vec<u8>> {
    let p0: &[u8] = b"sensor_alpha_01";
    let p1: &[u8] = "météo_nord_42€".as_bytes();
    let p2: &[u8] = b"frame_ok_payload_99";
    let p3: &[u8] = "donnée_vérifiée_7".as_bytes();
    let valid_payloads = [p0, p1, p2, p3];
    let bad_utf8: [u8; 8] = [0x61, 0xFF, 0xFE, 0xC0, 0xAF, 0xED, 0xA0, 0x80];

    let mut packets = Vec::with_capacity(N_PACKETS);
    for i in 0..N_PACKETS {
        let mut buf = Vec::with_capacity(40);
        let tag = (1 + (i & 3)) as u8;
        let payload = valid_payloads[i & 3];
        let value = ((i * 17) % 900_000) as u32;

        if (i & 1) == 0 {
            buf.push(tag);
            encode_varint(&mut buf, payload.len());
            buf.extend_from_slice(payload);
            push_u32_le(&mut buf, value);
            let crc = crc32_bytes(tbl, &buf);
            push_u32_le(&mut buf, crc);
        } else {
            let mode = (i >> 1) % 6;
            if mode == 0 {
                buf.push(tag);
                encode_varint(&mut buf, payload.len());
                buf.extend_from_slice(&payload[..4]);
            } else if mode == 1 {
                buf.push(tag);
                for _ in 0..11 {
                    buf.push(0x81);
                }
                buf.push(0x01);
            } else if mode == 2 {
                buf.push(0x77);
                encode_varint(&mut buf, payload.len());
                buf.extend_from_slice(payload);
                push_u32_le(&mut buf, value);
                let crc = crc32_bytes(tbl, &buf);
                push_u32_le(&mut buf, crc);
            } else if mode == 3 {
                buf.push(tag);
                encode_varint(&mut buf, bad_utf8.len());
                buf.extend_from_slice(&bad_utf8);
                push_u32_le(&mut buf, value);
                let crc = crc32_bytes(tbl, &buf);
                push_u32_le(&mut buf, crc);
            } else if mode == 4 {
                buf.push(tag);
                encode_varint(&mut buf, payload.len());
                buf.extend_from_slice(payload);
                push_u32_le(&mut buf, 2_000_000 + ((i & 255) as u32));
                let crc = crc32_bytes(tbl, &buf);
                push_u32_le(&mut buf, crc);
            } else {
                buf.push(tag);
                encode_varint(&mut buf, payload.len());
                buf.extend_from_slice(payload);
                push_u32_le(&mut buf, value);
                let crc = crc32_bytes(tbl, &buf) ^ 1;
                push_u32_le(&mut buf, crc);
            }
        }
        packets.push(buf);
    }
    packets
}

fn read_varint(data: &[u8], offset: usize) -> Result<(usize, usize), ParseError> {
    let mut val: u64 = 0;
    let mut shift: u32 = 0;
    let mut pos = offset;
    loop {
        if pos >= data.len() {
            return Err(ParseError::Truncated);
        }
        if shift >= 64 {
            return Err(ParseError::VarintOverflow);
        }
        let b = data[pos];
        pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok((val as usize, pos));
        }
        shift += 7;
    }
}

fn read_utf8_hash(chunk: &[u8]) -> Result<u64, ParseError> {
    if std::str::from_utf8(chunk).is_err() {
        return Err(ParseError::InvalidUtf8);
    }
    let mut h: u64 = 0xCBF29CE484222325;
    for &b in chunk {
        h = (h ^ (b as u64)).wrapping_mul(0x100000001B3);
    }
    Ok(h)
}

fn read_value_and_crc(tbl: &[u32; 256], data: &[u8], val_pos: usize) -> Result<u32, ParseError> {
    let crc_pos = val_pos + 4;
    let value = read_u32_le(data, val_pos);
    let expected_crc = read_u32_le(data, crc_pos);
    let actual_crc = crc32_bytes(tbl, &data[..crc_pos]);
    if actual_crc != expected_crc {
        return Err(ParseError::BadCrc);
    }
    if value > 1_000_000 {
        return Err(ParseError::RangeViolation);
    }
    Ok(value)
}

fn parse_frame(tbl: &[u32; 256], data: &[u8]) -> Result<(u8, u64, u32), ParseError> {
    if data.is_empty() {
        return Err(ParseError::Truncated);
    }
    let tag = data[0];
    if tag < 1 || tag > 4 {
        return Err(ParseError::InvalidTag);
    }
    let (plen, pos) = read_varint(data, 1)?;
    if pos + plen + 8 > data.len() {
        return Err(ParseError::Truncated);
    }
    let phash = read_utf8_hash(&data[pos..pos + plen])?;
    let val = read_value_and_crc(tbl, data, pos + plen)?;
    Ok((tag, phash, val))
}

fn run_benchmark(tbl: &[u32; 256], corpus: &[Vec<u8>]) -> String {
    let mut ok_count: usize = 0;
    let mut err_counts = [0usize; 6];
    let mut ok_hash: u64 = 0;

    for pkt in corpus {
        match parse_frame(tbl, pkt) {
            Ok((tag, phash, val)) => {
                ok_count += 1;
                ok_hash ^= phash
                    .wrapping_add((tag as u64) << 40)
                    .wrapping_add(val as u64);
            }
            Err(e) => {
                err_counts[e.idx()] += 1;
            }
        }
    }

    format!(
        "{ok_count}:{}:{}:{}:{}:{}:{}:{ok_hash:016x}",
        err_counts[0], err_counts[1], err_counts[2], err_counts[3], err_counts[4], err_counts[5]
    )
}

fn main() {
    let tbl = build_crc32_table();
    let corpus = build_corpus(&tbl);
    let t0 = Instant::now();
    let checksum = run_benchmark(&tbl, &corpus);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RESULT|exercise=ex27_am_error_parser|lang=rust|elapsed_ms={:.3}|checksum={}",
        elapsed_ms, checksum
    );
}
