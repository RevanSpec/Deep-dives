// LAB-03 Piste B — EX08 : Broker de Streaming Persistant (Log-Structured mmap, sendfile & CRC32C materiel)
// Modes : copy | sendfile_mmap
//
// Specification :
//   - Flux total 512 MiB decoupe en 8 segments de 64 MiB (16 B en-tete : offset(8) + len(4) + crc32c(4))
//   - 4 producteurs concurrents (2 segments/producteur -> rotation 64 MiB) + index creux d'offsets
//   - Reprise apres coupure simulee : enregistrement tronque en fin de segment detecte & tronque par CRC32C
//   - 4 consommateurs concurrents sur sockets UnixStream : mode `copy` (pread+write) vs `sendfile_mmap` (zero-copy noyau)

use memmap2::Mmap;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

const NUM_STREAMS: usize = 4;
const SEGS_PER_STREAM: usize = 2; // 4 * 2 * 64 MiB = 512 MiB !
const SEG_MAX_BYTES: usize = 64 * 1024 * 1024;
const HDR_SIZE: usize = 16;
const PAYLOAD_SIZES: [usize; 5] = [256, 1024, 4096, 16384, 65536];

fn get_rusage_full() -> (f64, f64, i64, i64) {
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut ru);
        let u = (ru.ru_utime.tv_sec as f64) * 1e6 + (ru.ru_utime.tv_usec as f64);
        let s = (ru.ru_stime.tv_sec as f64) * 1e6 + (ru.ru_stime.tv_usec as f64);
        (u, s, ru.ru_minflt, ru.ru_majflt)
    }
}

fn build_pattern_buf() -> Vec<u8> {
    let mut p = vec![0u8; 65536];
    for i in 0..p.len() {
        p[i] = ((i.wrapping_mul(131) + 17) & 0xFF) as u8;
    }
    p
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (p / 100.0) * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn send_all_fd(fd: i32, mut data: &[u8]) {
    while !data.is_empty() {
        let n = unsafe { libc::write(fd, data.as_ptr() as *const _, data.len()) };
        if n > 0 {
            data = &data[n as usize..];
        } else {
            panic!("write socket err");
        }
    }
}

fn sendfile_all(out_fd: i32, in_fd: i32, total: usize) {
    let mut off: libc::off_t = 0;
    let mut rem = total;
    while rem > 0 {
        let chunk = rem.min(1 << 22); // 4 MiB par appel sendfile
        let n = unsafe { libc::sendfile(out_fd, in_fd, &mut off, chunk) };
        if n > 0 {
            rem -= n as usize;
        } else {
            panic!("sendfile err: {}", std::io::Error::last_os_error());
        }
    }
}

// Reprise apres coupure : scanne un segment, detecte le dernier enregistrement partiel/corrompu et tronque proprement
fn recover_segment(path: &PathBuf, valid_size_hint: usize) -> (usize, bool) {
    let file = OpenOptions::new().read(true).write(true).open(path).unwrap();
    let len = file.metadata().unwrap().len() as usize;
    let mmap = unsafe { Mmap::map(&file).unwrap() };
    unsafe {
        let _ = libc::madvise(mmap.as_ptr() as *mut _, len, libc::MADV_SEQUENTIAL);
    }
    let mut pos = 0usize;
    let mut truncated = false;
    while pos < len {
        if pos + HDR_SIZE > len {
            truncated = true;
            break;
        }
        let plen = u32::from_le_bytes(mmap[pos + 8..pos + 12].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(mmap[pos + 12..pos + 16].try_into().unwrap());
        if pos + HDR_SIZE + plen > len {
            truncated = true;
            break;
        }
        let calc = crc32c::crc32c(&mmap[pos + HDR_SIZE..pos + HDR_SIZE + plen]);
        if calc != expected_crc {
            truncated = true;
            break;
        }
        pos += HDR_SIZE + plen;
    }
    drop(mmap);
    if truncated {
        file.set_len(pos as u64).unwrap();
    }
    assert_eq!(pos, valid_size_hint, "recovery mismatch!");
    (pos, truncated)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = "sendfile_mmap".to_string();
    let mut idx = 1;
    while idx < args.len() {
        if args[idx] == "--mode" && idx + 1 < args.len() {
            mode = args[idx + 1].clone();
            idx += 2;
        } else {
            idx += 1;
        }
    }
    let use_sendfile = mode == "sendfile_mmap";

    let home = env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let work_dir = PathBuf::from(home).join(format!(".cache/lab03_piste_b_io/ex08_rust_{}", mode));
    fs::create_dir_all(&work_dir).unwrap();

    let pat = Arc::new(build_pattern_buf());
    let (u0, s0, min0, maj0) = get_rusage_full();

    // --- Phase 1 : Ingestion concurrente (4 producteurs x 2 segments de 64 MiB = 512 MiB) ---
    let t_ing = Instant::now();
    let seg_infos: Vec<Vec<(PathBuf, usize, u64)>> = std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(NUM_STREAMS);
        for p in 0..NUM_STREAMS {
            let wd = work_dir.clone();
            let pat = pat.clone();
            handles.push(sc.spawn(move || {
                let mut segs = Vec::with_capacity(SEGS_PER_STREAM);
                let mut logical_offset: u64 = 0;
                for s in 0..SEGS_PER_STREAM {
                    let seg_path = wd.join(format!("stream{}_seg{}.log", p, s));
                    let idx_path = wd.join(format!("stream{}_seg{}.idx", p, s));
                    let mut f = OpenOptions::new().create(true).write(true).truncate(true).open(&seg_path).unwrap();
                    let mut idxf = OpenOptions::new().create(true).write(true).truncate(true).open(&idx_path).unwrap();
                    let mut seg_bytes: usize = 0;
                    let mut seg_recs: u64 = 0;
                    let mut out_chunk = Vec::with_capacity(1 << 20);
                    let mut idx_chunk = Vec::with_capacity(16384);

                    loop {
                        let plen = PAYLOAD_SIZES[((logical_offset as usize) + p) % PAYLOAD_SIZES.len()];
                        if seg_bytes + HDR_SIZE + plen > SEG_MAX_BYTES {
                            break;
                        }
                        let payload = &pat[..plen];
                        let crc = crc32c::crc32c(payload);
                        if seg_recs % 64 == 0 {
                            idx_chunk.extend_from_slice(&logical_offset.to_le_bytes());
                            idx_chunk.extend_from_slice(&(seg_bytes as u64).to_le_bytes());
                        }
                        out_chunk.extend_from_slice(&logical_offset.to_le_bytes());
                        out_chunk.extend_from_slice(&(plen as u32).to_le_bytes());
                        out_chunk.extend_from_slice(&crc.to_le_bytes());
                        out_chunk.extend_from_slice(payload);
                        if out_chunk.len() >= (512 * 1024) {
                            f.write_all(&out_chunk).unwrap();
                            out_chunk.clear();
                        }
                        seg_bytes += HDR_SIZE + plen;
                        logical_offset += 1;
                        seg_recs += 1;
                    }
                    if !out_chunk.is_empty() {
                        f.write_all(&out_chunk).unwrap();
                    }
                    idxf.write_all(&idx_chunk).unwrap();

                    // Injection d'une trame tronquee (simulation coupure) sur le dernier segment du stream 0
                    if p == 0 && s == SEGS_PER_STREAM - 1 {
                        f.write_all(&[0xAA; 23]).unwrap();
                    }
                    segs.push((seg_path, seg_bytes, seg_recs));
                }
                segs
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let ingest_s = t_ing.elapsed().as_secs_f64();

    // --- Phase 1b : Test de reprise apres coupure (detection & troncature CRC32C) ---
    let last_seg = &seg_infos[0][SEGS_PER_STREAM - 1];
    let (_, recovered) = recover_segment(&last_seg.0, last_seg.1);
    let recovered_flag: u64 = if recovered { 1 } else { 0 };

    // --- Phase 2 : Diffusion concurrente sur 4 paires de sockets Unix (copy vs sendfile zero-copy) ---
    let total_recs = Arc::new(AtomicU64::new(0));
    let total_pay_bytes = Arc::new(AtomicU64::new(0));
    let xor_crc = Arc::new(AtomicU64::new(0));
    let total_wire_bytes: usize = seg_infos.iter().flat_map(|v| v.iter()).map(|x| x.1).sum();

    let t_deliv = Instant::now();
    let all_lats: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let mut cons_handles = Vec::with_capacity(NUM_STREAMS);
        for p in 0..NUM_STREAMS {
            let (tx, rx) = UnixStream::pair().unwrap();
            let segs = seg_infos[p].clone();
            let tr = total_recs.clone();
            let tp = total_pay_bytes.clone();
            let xc = xor_crc.clone();

            // Thread broker (producteur reseau -> socket)
            let segs_b = segs.clone();
            sc.spawn(move || {
                let tx_fd = tx.as_raw_fd();
                let mut copy_buf = vec![0u8; 256 * 1024];
                for (path, valid_len, _) in segs_b {
                    let mut f = File::open(&path).unwrap();
                    if use_sendfile {
                        sendfile_all(tx_fd, f.as_raw_fd(), valid_len);
                    } else {
                        let mut rem = valid_len;
                        while rem > 0 {
                            let want = rem.min(copy_buf.len());
                            let n = f.read(&mut copy_buf[..want]).unwrap();
                            assert!(n > 0);
                            send_all_fd(tx_fd, &copy_buf[..n]);
                            rem -= n;
                        }
                    }
                }
                let _ = tx.shutdown(std::net::Shutdown::Write);
            });

            // Thread consommateur (lecture socket + verification ordre offsets + CRC32C)
            cons_handles.push(sc.spawn(move || {
                let mut expected_off: u64 = 0;
                let mut recs: u64 = 0;
                let mut pbytes: u64 = 0;
                let mut xcrc: u64 = 0;
                let mut lats = Vec::with_capacity(4096);
                let mut hdr = [0u8; HDR_SIZE];
                let mut payload = vec![0u8; 65536];
                let mut rbuf = std::io::BufReader::with_capacity(256 * 1024, rx);

                loop {
                    let ts = Instant::now();
                    match rbuf.read_exact(&mut hdr) {
                        Ok(()) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                        Err(e) => panic!("consumer read hdr err: {}", e),
                    }
                    let off = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
                    let plen = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
                    let crc = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
                    assert_eq!(off, expected_off, "offset out of order!");
                    rbuf.read_exact(&mut payload[..plen]).unwrap();
                    let calc = crc32c::crc32c(&payload[..plen]);
                    assert_eq!(calc, crc, "CRC32C mismatch!");
                    if (recs & 15) == 0 {
                        lats.push(ts.elapsed().as_secs_f64() * 1e6);
                    }
                    expected_off += 1;
                    recs += 1;
                    pbytes += plen as u64;
                    xcrc ^= (crc as u64) ^ (off.wrapping_mul(0x9E3779B97F4A7C15));
                }
                tr.fetch_add(recs, Ordering::Relaxed);
                tp.fetch_add(pbytes, Ordering::Relaxed);
                xc.fetch_xor(xcrc, Ordering::Relaxed);
                lats
            }));
        }
        cons_handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let deliv_s = t_deliv.elapsed().as_secs_f64();
    let (u1, s1, min1, maj1) = get_rusage_full();

    // Nettoyage fichiers temporaires
    let _ = fs::remove_dir_all(&work_dir);

    let mut lats: Vec<f64> = all_lats.into_iter().flatten().collect();
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = percentile(&lats, 50.0);
    let p99 = percentile(&lats, 99.0);

    let total_s = ingest_s + deliv_s;
    let wire_gb = (total_wire_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let ingest_gbs = wire_gb / ingest_s;
    let deliv_gbs = wire_gb / deliv_s;
    let wall_us = total_s * 1e6;
    let user_pct = 100.0 * (u1 - u0) / wall_us.max(1.0);
    let sys_pct = 100.0 * (s1 - s0) / wall_us.max(1.0);
    let minflt = (min1 - min0).max(0);
    let majflt = (maj1 - maj0).max(0);

    let recs = total_recs.load(Ordering::Relaxed);
    let pbytes = total_pay_bytes.load(Ordering::Relaxed);
    let xcrc = xor_crc.load(Ordering::Relaxed);
    let lang = format!("rust_{}", mode);

    println!(
        "EXTRA|ingest_gbs={:.3}|deliv_gbs={:.3}|p50_us={:.2}|p99_us={:.2}|user_pct={:.1}|sys_pct={:.1}|minflt={}|majflt={}|recovered={}",
        ingest_gbs, deliv_gbs, p50, p99, user_pct, sys_pct, minflt, majflt, recovered_flag
    );
    println!(
        "RESULT|exercise=ex08_streaming_broker|lang={}|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum=exact:{}:{}:{:016x}:{}",
        lang, deliv_s * 1000.0, total_s * 1000.0, deliv_gbs, recs, pbytes, xcrc, recovered_flag
    );
}
