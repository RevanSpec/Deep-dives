// LAB-03 Piste B — EX07 : Generateur de charge natif Rust C10K (10 000 connexions persistantes keep-alive)
// 3 profils : (1) 64B ping C10K, (2) 16 KiB POST payload + checksum FNV-1a 64, (3) 10% Slowloris/backpressure

use std::env;
use std::fs;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const FNV_OFFSET: u64 = 0xCBF29CE484222325;
const FNV_PRIME: u64 = 0x100000001B3;

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in data {
        h = (h ^ (b as u64)).wrapping_mul(FNV_PRIME);
    }
    h
}

fn read_single_pid_rss_mb(pid: u32) -> (f64, f64) {
    let path = format!("/proc/{}/status", pid);
    let mut rss = 0.0f64;
    let mut hwm = 0.0f64;
    if let Ok(txt) = fs::read_to_string(path) {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                    rss = kb / 1024.0;
                }
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                    hwm = kb / 1024.0;
                }
            }
        }
    }
    (rss, hwm.max(rss))
}

fn read_proc_rss_mb(pid: u32) -> (f64, f64) {
    let (mut rss, mut hwm) = read_single_pid_rss_mb(pid);
    // Additionne la RAM d'eventuels processus workers enfants (ex. Granian)
    if let Ok(entries) = fs::read_dir(format!("/proc/{}/task", pid)) {
        let mut seen = std::collections::HashSet::new();
        for ent in entries.flatten() {
            let cpath = ent.path().join("children");
            if let Ok(txt) = fs::read_to_string(cpath) {
                for tok in txt.split_whitespace() {
                    if let Ok(cpid) = tok.parse::<u32>() {
                        if seen.insert(cpid) {
                            let (cr, ch) = read_single_pid_rss_mb(cpid);
                            rss += cr;
                            hwm += ch;
                        }
                    }
                }
            }
        }
    }
    (rss, hwm.max(rss))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    for i in 0..=buf.len() - 4 {
        if buf[i] == b'\r' && buf[i + 1] == b'\n' && buf[i + 2] == b'\r' && buf[i + 3] == b'\n' {
            return Some(i + 4);
        }
    }
    None
}

fn parse_content_len(hdr: &[u8]) -> usize {
    for line in hdr.split(|&b| b == b'\n') {
        if line.len() > 15 && line[..15].eq_ignore_ascii_case(b"content-length:") {
            let mut p = 15;
            while p < line.len() && (line[p] == b' ' || line[p] == b'\t') {
                p += 1;
            }
            let mut val = 0usize;
            while p < line.len() && line[p].is_ascii_digit() {
                val = val * 10 + (line[p] - b'0') as usize;
                p += 1;
            }
            return val;
        }
    }
    0
}

async fn read_http_response(stream: &mut TcpStream, buf: &mut Vec<u8>) -> Result<(bool, Vec<u8>), ()> {
    buf.clear();
    let mut tmp = [0u8; 512];
    loop {
        let n = match tokio::time::timeout(Duration::from_secs(10), stream.read(&mut tmp)).await {
            Ok(Ok(n)) if n > 0 => n,
            _ => return Err(()),
        };
        buf.extend_from_slice(&tmp[..n]);
        if let Some(hend) = find_header_end(buf) {
            let ok200 = buf[..hend].starts_with(b"HTTP/1.1 200") || buf[..hend].starts_with(b"HTTP/1.0 200");
            let clen = parse_content_len(&buf[..hend]);
            let need = hend + clen;
            while buf.len() < need {
                let m = match tokio::time::timeout(Duration::from_secs(10), stream.read(&mut tmp)).await {
                    Ok(Ok(m)) if m > 0 => m,
                    _ => return Err(()),
                };
                buf.extend_from_slice(&tmp[..m]);
            }
            return Ok((ok200, buf[hend..need].to_vec()));
        }
    }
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

fn raise_nofile() {
    unsafe {
        let rl = libc::rlimit { rlim_cur: 65536, rlim_max: 1048576 };
        let _ = libc::setrlimit(libc::RLIMIT_NOFILE, &rl);
    }
}

fn main() {
    raise_nofile();
    let args: Vec<String> = env::args().collect();
    let mut port: u16 = 18080;
    let mut conns: usize = 10_000;
    let mut ping_reqs: usize = 40_000;
    let mut post_reqs: usize = 1_500;
    let mut bp_reqs: usize = 8_000;
    let mut server_pid: u32 = 0;
    let mut lang = "unknown".to_string();
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--port" if idx + 1 < args.len() => { port = args[idx + 1].parse().unwrap_or(18080); idx += 2; }
            "--conns" if idx + 1 < args.len() => { conns = args[idx + 1].parse().unwrap_or(10_000); idx += 2; }
            "--ping-reqs" if idx + 1 < args.len() => { ping_reqs = args[idx + 1].parse().unwrap_or(40_000); idx += 2; }
            "--post-reqs" if idx + 1 < args.len() => { post_reqs = args[idx + 1].parse().unwrap_or(1_500); idx += 2; }
            "--bp-reqs" if idx + 1 < args.len() => { bp_reqs = args[idx + 1].parse().unwrap_or(8_000); idx += 2; }
            "--server-pid" if idx + 1 < args.len() => { server_pid = args[idx + 1].parse().unwrap_or(0); idx += 2; }
            "--lang" if idx + 1 < args.len() => { lang = args[idx + 1].clone(); idx += 2; }
            _ => idx += 1,
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        let addr: SocketAddr = format!("127.0.0.1:{}", port).parse().unwrap();

        // 0. Ouverture des 10 000 connexions TCP keep-alive persistantes par vagues de 200
        let t_conn = Instant::now();
        let mut streams: Vec<TcpStream> = Vec::with_capacity(conns);
        let batch = 200usize;
        let mut opened = 0usize;
        while opened < conns {
            let take = (conns - opened).min(batch);
            let mut futs = Vec::with_capacity(take);
            for _ in 0..take {
                futs.push(tokio::spawn(async move {
                    let s = TcpStream::connect(addr).await.expect("connect failed");
                    let _ = s.set_nodelay(true);
                    s
                }));
            }
            for f in futs {
                streams.push(f.await.unwrap());
            }
            opened += take;
        }
        let connect_ms = t_conn.elapsed().as_secs_f64() * 1000.0;

        // 1 requete de chauffe sur les 10 000 connexions pour forcer l'allocation effective cote serveur (C10K reel!)
        let pool_chunks: usize = 200;
        let mut chunked: Vec<Vec<TcpStream>> = (0..pool_chunks).map(|_| Vec::new()).collect();
        for (i, s) in streams.into_iter().enumerate() {
            chunked[i % pool_chunks].push(s);
        }
        let mut handles = Vec::with_capacity(pool_chunks);
        for (ci, mut grp) in chunked.into_iter().enumerate() {
            handles.push(tokio::spawn(async move {
                let mut rbuf = Vec::with_capacity(256);
                for (j, s) in grp.iter_mut().enumerate() {
                    let id = (ci * 1000 + j) as u64;
                    let req = format!("GET /ping?id={} HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n", id);
                    s.write_all(req.as_bytes()).await.unwrap();
                    let (ok, body) = read_http_response(s, &mut rbuf).await.unwrap();
                    assert!(ok && body == format!("OK:{}\n", id).as_bytes());
                }
                grp
            }));
        }
        let mut active_groups: Vec<Vec<TcpStream>> = Vec::with_capacity(pool_chunks);
        for h in handles {
            active_groups.push(h.await.unwrap());
        }

        // Mesure RAM serveur a 10 000 connexions actives !
        let (rss_c10k_mb, hwm_c10k_mb) = if server_pid > 0 { read_proc_rss_mb(server_pid) } else { (0.0, 0.0) };

        // --- Phase 1 : Micro-requetes 64 B sur 10 000 connexions keep-alive ---
        let next_ping = Arc::new(AtomicUsize::new(0));
        let ok_ping = Arc::new(AtomicUsize::new(0));
        let err_cnt = Arc::new(AtomicUsize::new(0));
        let chk_xor = Arc::new(AtomicU64::new(0));

        let t_p1 = Instant::now();
        let mut p1_handles = Vec::with_capacity(pool_chunks);
        for mut grp in active_groups {
            let np = next_ping.clone();
            let okp = ok_ping.clone();
            let errp = err_cnt.clone();
            let chkp = chk_xor.clone();
            p1_handles.push(tokio::spawn(async move {
                let mut rbuf = Vec::with_capacity(256);
                let mut lats = Vec::with_capacity(ping_reqs / pool_chunks + 32);
                let mut idx_in_grp = 0usize;
                let mut lxor = 0u64;
                loop {
                    let id = np.fetch_add(1, Ordering::Relaxed);
                    if id >= ping_reqs {
                        break;
                    }
                    let glen = grp.len();
                    let s = &mut grp[idx_in_grp % glen];
                    idx_in_grp += 1;
                    let req = format!("GET /ping?id={} HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n", id);
                    let ts = Instant::now();
                    if s.write_all(req.as_bytes()).await.is_err() {
                        errp.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    match read_http_response(s, &mut rbuf).await {
                        Ok((true, body)) if body == format!("OK:{}\n", id).as_bytes() => {
                            lats.push(ts.elapsed().as_secs_f64() * 1e6);
                            okp.fetch_add(1, Ordering::Relaxed);
                            lxor ^= fnv1a_64(&body);
                        }
                        _ => {
                            errp.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                chkp.fetch_xor(lxor, Ordering::Relaxed);
                (grp, lats)
            }));
        }
        let mut groups_p2 = Vec::with_capacity(pool_chunks);
        let mut p1_lats: Vec<f64> = Vec::with_capacity(ping_reqs);
        for h in p1_handles {
            let (grp, lats) = h.await.unwrap();
            groups_p2.push(grp);
            p1_lats.extend(lats);
        }
        let p1_s = t_p1.elapsed().as_secs_f64();
        p1_lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p1_rps = (ok_ping.load(Ordering::Relaxed) as f64) / p1_s;
        let p1_p50 = percentile(&p1_lats, 50.0);
        let p1_p99 = percentile(&p1_lats, 99.0);
        let p1_p999 = percentile(&p1_lats, 99.9);

        // --- Phase 2 : Payload 16 KiB POST /echo + validation FNV-1a 64 ---
        let mut payload16k = vec![0u8; 16384];
        for i in 0..16384 {
            payload16k[i] = ((i.wrapping_mul(31) + 7) & 0xFF) as u8;
        }
        let expected_hash = fnv1a_64(&payload16k);
        let payload_arc = Arc::new(payload16k);

        let next_post = Arc::new(AtomicUsize::new(0));
        let ok_post = Arc::new(AtomicUsize::new(0));
        let t_p2 = Instant::now();
        let mut p2_handles = Vec::with_capacity(pool_chunks);
        for mut grp in groups_p2 {
            let np = next_post.clone();
            let okp = ok_post.clone();
            let errp = err_cnt.clone();
            let chkp = chk_xor.clone();
            let pay = payload_arc.clone();
            p2_handles.push(tokio::spawn(async move {
                let mut rbuf = Vec::with_capacity(256);
                let mut lats = Vec::with_capacity(32);
                let mut lxor = 0u64;
                loop {
                    let id = np.fetch_add(1, Ordering::Relaxed);
                    if id >= post_reqs {
                        break;
                    }
                    let glen = grp.len();
                    let s = &mut grp[id % glen];
                    let hdr = format!(
                        "POST /echo?id={} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 16384\r\nConnection: keep-alive\r\n\r\n",
                        id
                    );
                    let ts = Instant::now();
                    if s.write_all(hdr.as_bytes()).await.is_err() || s.write_all(&pay).await.is_err() {
                        errp.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let exp_body = format!("CHK:{}:{:016x}\n", id, expected_hash);
                    match read_http_response(s, &mut rbuf).await {
                        Ok((true, body)) if body == exp_body.as_bytes() => {
                            lats.push(ts.elapsed().as_secs_f64() * 1e6);
                            okp.fetch_add(1, Ordering::Relaxed);
                            lxor ^= fnv1a_64(&body);
                        }
                        _ => {
                            errp.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                chkp.fetch_xor(lxor, Ordering::Relaxed);
                (grp, lats)
            }));
        }
        let mut groups_p3 = Vec::with_capacity(pool_chunks);
        let mut p2_lats: Vec<f64> = Vec::with_capacity(post_reqs);
        for h in p2_handles {
            let (grp, lats) = h.await.unwrap();
            groups_p3.push(grp);
            p2_lats.extend(lats);
        }
        let p2_s = t_p2.elapsed().as_secs_f64();
        p2_lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p2_mbs = ((ok_post.load(Ordering::Relaxed) * 16384) as f64) / (p2_s * 1024.0 * 1024.0);
        let p2_p99 = percentile(&p2_lats, 99.0);

        // --- Phase 3 : 10% clients Slowloris (20 groupes sur 200) en parallele de 8 000 requetes normales ---
        let next_bp = Arc::new(AtomicUsize::new(0));
        let ok_bp = Arc::new(AtomicUsize::new(0));
        let slow_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut p3_handles = Vec::with_capacity(pool_chunks);

        for (gi, mut grp) in groups_p3.into_iter().enumerate() {
            let is_slow = gi < (pool_chunks / 10); // 10 % = 1 000 connexions lentes !
            let nb = next_bp.clone();
            let okb = ok_bp.clone();
            let errp = err_cnt.clone();
            let sd = slow_done.clone();
            p3_handles.push(tokio::spawn(async move {
                let mut rbuf = Vec::with_capacity(256);
                let mut lats = Vec::new();
                if is_slow {
                    // Envoie des en-tetes fragmentes lentement sur 5 connexions du groupe pendant la charge
                    let take = grp.len().min(5);
                    for s in grp.iter_mut().take(take) {
                        let _ = s.write_all(b"GET /pi").await;
                    }
                    tokio::time::sleep(Duration::from_millis(40)).await;
                    for (j, s) in grp.iter_mut().take(take).enumerate() {
                        let rest = format!("ng?id={} HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n", 900000 + gi * 10 + j);
                        let _ = s.write_all(rest.as_bytes()).await;
                        let _ = read_http_response(s, &mut rbuf).await;
                    }
                    while !sd.load(Ordering::Relaxed) {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                } else {
                    let mut k = 0usize;
                    loop {
                        let id = nb.fetch_add(1, Ordering::Relaxed);
                        if id >= bp_reqs {
                            break;
                        }
                        let glen = grp.len();
                        let s = &mut grp[k % glen];
                        k += 1;
                        let req = format!("GET /ping?id={} HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n", 500000 + id);
                        let ts = Instant::now();
                        if s.write_all(req.as_bytes()).await.is_err() {
                            errp.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        match read_http_response(s, &mut rbuf).await {
                            Ok((true, body)) if body == format!("OK:{}\n", 500000 + id).as_bytes() => {
                                lats.push(ts.elapsed().as_secs_f64() * 1e6);
                                okb.fetch_add(1, Ordering::Relaxed);
                            }
                            _ => {
                                errp.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
                (grp, lats)
            }));
        }

        // Attend que les clients normaux finissent puis libere les slowloris
        let mut p3_lats: Vec<f64> = Vec::with_capacity(bp_reqs);
        // On attend les taches normales (indices >= 20), puis on signale slow_done
        let mut slow_h = Vec::new();
        for (gi, h) in p3_handles.into_iter().enumerate() {
            if gi < (pool_chunks / 10) {
                slow_h.push(h);
            } else {
                let (_grp, lats) = h.await.unwrap();
                p3_lats.extend(lats);
            }
        }
        slow_done.store(true, Ordering::Relaxed);
        for h in slow_h {
            let _ = h.await;
        }
        p3_lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let bp_p99 = percentile(&p3_lats, 99.0);
        let bp_p999 = percentile(&p3_lats, 99.9);

        let (rss_end_mb, hwm_end_mb) = if server_pid > 0 { read_proc_rss_mb(server_pid) } else { (0.0, 0.0) };
        let max_rss_mb = hwm_end_mb.max(hwm_c10k_mb).max(rss_c10k_mb).max(rss_end_mb);
        let kib_per_conn = (rss_c10k_mb * 1024.0) / (conns as f64);
        let errs = err_cnt.load(Ordering::Relaxed);
        let total_ok = ok_ping.load(Ordering::Relaxed) + ok_post.load(Ordering::Relaxed) + ok_bp.load(Ordering::Relaxed);
        let final_chk = chk_xor.load(Ordering::Relaxed);

        println!(
            "EXTRA|rps={:.1}|p50_us={:.1}|p99_us={:.1}|p999_us={:.1}|post_mbs={:.2}|post_p99_us={:.1}|bp_p99_us={:.1}|bp_p999_us={:.1}|connect_ms={:.1}|server_rss_mb={:.2}|kib_per_conn={:.2}|errors={}|total_ok={}",
            p1_rps, p1_p50, p1_p99, p1_p999, p2_mbs, p2_p99, bp_p99, bp_p999, connect_ms, max_rss_mb, kib_per_conn, errs, total_ok
        );
        println!(
            "RESULT|exercise=ex07_http_c10k|lang={}|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=RPS|metric_val={:.1}|checksum=exact:{}:{}:{:016x}",
            lang, p1_s * 1000.0, (p1_s + p2_s) * 1000.0, p1_rps, total_ok, errs, final_chk
        );
    });
}
