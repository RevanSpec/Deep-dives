use prost::Message as ProstMessage;
use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDe, Serialize as SerdeSer};
use std::env;
use std::time::Instant;

const TOTAL_MSGS: usize = 200_000;
const SYMBOLS: [&str; 8] = [
    "EUR/USD-é🚀",
    "BTC/EUR-\"quote\"",
    "NVDA-αβγ",
    "SOL/USD-⚡",
    "CAC40-été",
    "ETH/EUR-\\slash",
    "AAPL-ok",
    "MSFT-🔥",
];
const REGIONS: [&str; 4] = ["eu-west-1", "us-east-1", "ap-tokyo-1", "eu-central-2"];

#[derive(Clone, SerdeSer, SerdeDe, Archive, Serialize, Deserialize)]
#[rkyv(compare(PartialEq))]
struct TelemetryRecord {
    id: u64,
    ts_ns: i64,
    seq: u32,
    flags: u32,
    price: f64,
    qty: f64,
    bid: f64,
    ask: f64,
    symbol: String,
    region: String,
    note: Option<String>,
    levels: Vec<i64>,
}

#[derive(Clone, PartialEq, ProstMessage)]
struct TelemetryPb {
    #[prost(uint64, tag = "1")]
    id: u64,
    #[prost(int64, tag = "2")]
    ts_ns: i64,
    #[prost(uint32, tag = "3")]
    seq: u32,
    #[prost(uint32, tag = "4")]
    flags: u32,
    #[prost(double, tag = "5")]
    price: f64,
    #[prost(double, tag = "6")]
    qty: f64,
    #[prost(double, tag = "7")]
    bid: f64,
    #[prost(double, tag = "8")]
    ask: f64,
    #[prost(string, tag = "9")]
    symbol: String,
    #[prost(string, tag = "10")]
    region: String,
    #[prost(string, tag = "11")]
    note: String,
    #[prost(int64, repeated, tag = "12")]
    levels: Vec<i64>,
}

fn build_records() -> Vec<TelemetryRecord> {
    let mut recs = Vec::with_capacity(180_000);
    for i in 0..TOTAL_MSGS {
        if i % 10 == 9 {
            continue;
        }
        let price = 100.0 + ((i % 1000) as f64) * 0.125;
        let qty = 1.0 + ((i % 64) as f64) * 0.25;
        let n_lvl = 1 + (i % 16);
        let levels = (0..n_lvl).map(|k| (i as i64) * 7 + (k as i64) * 13).collect();
        recs.push(TelemetryRecord {
            id: 1_000_000 + i as u64,
            ts_ns: 1_700_000_000_000 + (i as i64) * 1337,
            seq: (((i as u32).wrapping_mul(2654435761)) >> 16) & 0xFFFF,
            flags: (i & 15) as u32,
            price,
            qty,
            bid: price - 0.125,
            ask: price + 0.125,
            symbol: SYMBOLS[i & 7].to_string(),
            region: REGIONS[i & 3].to_string(),
            note: if i % 3 == 0 { Some("note-valide".to_string()) } else { None },
            levels,
        });
    }
    recs
}

fn make_adv_json(cls_id: usize, sample: &[u8]) -> Vec<u8> {
    match cls_id {
        0 => sample[..sample.len() / 3].to_vec(),
        1 => b"{\"id\":1,\"price\":100.0,\"qty\":1.0,\"symbol\":\"\xff\xfe\",\"levels\":[1]}".to_vec(),
        2 => b"{\"id\":1,\"ts_ns\":1,\"seq\":1,\"flags\":1,\"price\":NaN,\"qty\":1.0,\"bid\":1.0,\"ask\":1.0,\"symbol\":\"A\",\"region\":\"r\",\"note\":null,\"levels\":[1]}".to_vec(),
        3 => b"{\"id\":1,\"ts_ns\":1,\"seq\":1,\"flags\":1,\"price\":100.0,\"qty\":-5.0,\"bid\":1.0,\"ask\":1.0,\"symbol\":\"A\",\"region\":\"r\",\"note\":null,\"levels\":[1]}".to_vec(),
        _ => b"{\"id\":1,\"levels\":[[[[broken".to_vec(),
    }
}

fn make_adv_pb(cls_id: usize, sample: &[u8]) -> Vec<u8> {
    match cls_id {
        0 => sample[..sample.len() / 3].to_vec(),
        1 => vec![0x4a, 0x04, 0xff, 0xfe, 0xff, 0xfe],
        2 => {
            let mut v = sample.to_vec();
            v.push(0x29);
            v.extend_from_slice(&f64::NAN.to_le_bytes());
            v
        }
        3 => {
            let mut v = sample.to_vec();
            v.push(0x31);
            v.extend_from_slice(&(-5.0f64).to_le_bytes());
            v
        }
        _ => vec![0xff; 11],
    }
}

fn make_adv_rkyv(cls_id: usize, sample: &[u8], bad_nan: &[u8], bad_neg: &[u8]) -> Vec<u8> {
    match cls_id {
        0 => sample[..sample.len() / 3].to_vec(),
        1 => {
            // Corrompt des octets UTF-8 au debut du buffer archive
            let mut v = sample.to_vec();
            for b in v.iter_mut().take(8) {
                *b = 0xFF;
            }
            v
        }
        2 => bad_nan.to_vec(),
        3 => bad_neg.to_vec(),
        _ => vec![0xFF; 24],
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = "rkyv_zerocopy".to_string();
    let mut idx = 1;
    while idx < args.len() {
        if args[idx] == "--mode" && idx + 1 < args.len() {
            mode = args[idx + 1].clone();
            idx += 2;
        } else {
            idx += 1;
        }
    }

    let mut valid_cnt: u64 = 0;
    let mut rejected_cnt: u64 = 0;
    let mut agg_price8: i64 = 0;
    let mut agg_id_xor: u64 = 0;
    let mut levels_total: u64 = 0;
    let encode_s: f64;
    let decode_s: f64;
    let enc_bytes: usize;
    let dec_bytes: usize;

    match mode.as_str() {
        "serde_json" => {
            let recs = build_records();
            let t0 = Instant::now();
            let encoded: Vec<Vec<u8>> = recs.iter().map(|r| serde_json::to_vec(r).unwrap()).collect();
            encode_s = t0.elapsed().as_secs_f64();
            enc_bytes = encoded.iter().map(|b| b.len()).sum();

            let mut frames: Vec<Vec<u8>> = Vec::with_capacity(TOTAL_MSGS);
            let mut vi = 0usize;
            for i in 0..TOTAL_MSGS {
                if i % 10 == 9 {
                    frames.push(make_adv_json((i / 10) % 5, &encoded[0]));
                } else {
                    frames.push(encoded[vi].clone());
                    vi += 1;
                }
            }
            dec_bytes = frames.iter().map(|b| b.len()).sum();

            let t1 = Instant::now();
            for raw in &frames {
                match serde_json::from_slice::<TelemetryRecord>(raw) {
                    Ok(obj) => {
                        if !obj.price.is_finite() || !obj.qty.is_finite()
                            || obj.price <= 0.0 || obj.qty <= 0.0
                            || obj.levels.is_empty() || obj.levels.len() > 16
                        {
                            rejected_cnt += 1;
                            continue;
                        }
                        valid_cnt += 1;
                        agg_id_xor ^= obj.id;
                        levels_total += obj.levels.len() as u64;
                        if (obj.flags & 1) != 0 {
                            agg_price8 += (obj.price * 8.0).round() as i64;
                        }
                    }
                    Err(_) => rejected_cnt += 1,
                }
            }
            decode_s = t1.elapsed().as_secs_f64();
        }
        "prost" => {
            let recs = build_records();
            let pb_recs: Vec<TelemetryPb> = recs
                .into_iter()
                .map(|r| TelemetryPb {
                    id: r.id, ts_ns: r.ts_ns, seq: r.seq, flags: r.flags,
                    price: r.price, qty: r.qty, bid: r.bid, ask: r.ask,
                    symbol: r.symbol, region: r.region, note: r.note.unwrap_or_default(),
                    levels: r.levels,
                })
                .collect();

            let t0 = Instant::now();
            let encoded: Vec<Vec<u8>> = pb_recs.iter().map(|r| r.encode_to_vec()).collect();
            encode_s = t0.elapsed().as_secs_f64();
            enc_bytes = encoded.iter().map(|b| b.len()).sum();

            let mut frames: Vec<Vec<u8>> = Vec::with_capacity(TOTAL_MSGS);
            let mut vi = 0usize;
            for i in 0..TOTAL_MSGS {
                if i % 10 == 9 {
                    frames.push(make_adv_pb((i / 10) % 5, &encoded[0]));
                } else {
                    frames.push(encoded[vi].clone());
                    vi += 1;
                }
            }
            dec_bytes = frames.iter().map(|b| b.len()).sum();

            let t1 = Instant::now();
            for raw in &frames {
                match TelemetryPb::decode(raw.as_slice()) {
                    Ok(obj) => {
                        if obj.id == 0 || !obj.price.is_finite() || !obj.qty.is_finite()
                            || obj.price <= 0.0 || obj.qty <= 0.0
                            || obj.levels.is_empty() || obj.levels.len() > 16 || obj.symbol.is_empty()
                        {
                            rejected_cnt += 1;
                            continue;
                        }
                        valid_cnt += 1;
                        agg_id_xor ^= obj.id;
                        levels_total += obj.levels.len() as u64;
                        if (obj.flags & 1) != 0 {
                            agg_price8 += (obj.price * 8.0).round() as i64;
                        }
                    }
                    Err(_) => rejected_cnt += 1,
                }
            }
            decode_s = t1.elapsed().as_secs_f64();
        }
        "rkyv_zerocopy" => {
            let recs = build_records();
            let t0 = Instant::now();
            let mut encoded: Vec<rkyv::util::AlignedVec<16>> = Vec::with_capacity(recs.len());
            for r in &recs {
                encoded.push(rkyv::to_bytes::<rkyv::rancor::Error>(r).unwrap());
            }
            encode_s = t0.elapsed().as_secs_f64();
            enc_bytes = encoded.iter().map(|b| b.len()).sum();

            // Modeles adversariaux NaN / qty<0 serialises proprement pour tester validation metier + bytecheck
            let mut r_nan = recs[0].clone();
            r_nan.price = f64::NAN;
            let bad_nan = rkyv::to_bytes::<rkyv::rancor::Error>(&r_nan).unwrap();
            let mut r_neg = recs[0].clone();
            r_neg.qty = -5.0;
            let bad_neg = rkyv::to_bytes::<rkyv::rancor::Error>(&r_neg).unwrap();

            let mut frames: Vec<rkyv::util::AlignedVec<16>> = Vec::with_capacity(TOTAL_MSGS);
            let mut vi = 0usize;
            for i in 0..TOTAL_MSGS {
                if i % 10 == 9 {
                    let adv = make_adv_rkyv((i / 10) % 5, encoded[0].as_slice(), bad_nan.as_slice(), bad_neg.as_slice());
                    let mut av = rkyv::util::AlignedVec::<16>::with_capacity(adv.len());
                    av.extend_from_slice(&adv);
                    frames.push(av);
                } else {
                    frames.push(encoded[vi].clone());
                    vi += 1;
                }
            }
            dec_bytes = frames.iter().map(|b| b.len()).sum();

            // Phase 2 : ZERO ALLOCATION PAR MESSAGE ! Validation bytecheck + acces O(1) en place
            let t1 = Instant::now();
            for raw in &frames {
                match rkyv::access::<ArchivedTelemetryRecord, rkyv::rancor::Error>(raw.as_slice()) {
                    Ok(arch) => {
                        let price: f64 = arch.price.to_native();
                        let qty: f64 = arch.qty.to_native();
                        let n_lvl = arch.levels.len();
                        if !price.is_finite() || !qty.is_finite()
                            || price <= 0.0 || qty <= 0.0
                            || n_lvl == 0 || n_lvl > 16
                        {
                            rejected_cnt += 1;
                            continue;
                        }
                        valid_cnt += 1;
                        agg_id_xor ^= arch.id.to_native();
                        levels_total += n_lvl as u64;
                        if (arch.flags.to_native() & 1) != 0 {
                            agg_price8 += (price * 8.0).round() as i64;
                        }
                    }
                    Err(_) => rejected_cnt += 1,
                }
            }
            decode_s = t1.elapsed().as_secs_f64();
        }
        other => panic!("mode inconnu: {}", other),
    }

    let total_ms = (encode_s + decode_s) * 1000.0;
    let enc_mbs = (enc_bytes as f64) / (encode_s * 1024.0 * 1024.0);
    let dec_mbs = (dec_bytes as f64) / (decode_s * 1024.0 * 1024.0);
    let msgs_s = (TOTAL_MSGS as f64) / decode_s;
    let lang = format!("rust_{}", mode);

    println!(
        "EXTRA|encode_ms={:.3}|decode_ms={:.3}|enc_mbs={:.2}|dec_mbs={:.2}|msgs_s={:.1}|valid={}|rejected={}|payload_mb={:.2}",
        encode_s * 1000.0, decode_s * 1000.0, enc_mbs, dec_mbs, msgs_s,
        valid_cnt, rejected_cnt, (dec_bytes as f64) / (1024.0 * 1024.0)
    );
    println!(
        "RESULT|exercise=ex06_serialization|lang={}|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=Mo/s|metric_val={:.2}|checksum=exact:{}:{}:{}:{:016x}:{}",
        lang, decode_s * 1000.0, total_ms, dec_mbs, valid_cnt, rejected_cnt, agg_price8, agg_id_xor, levels_total
    );
}
