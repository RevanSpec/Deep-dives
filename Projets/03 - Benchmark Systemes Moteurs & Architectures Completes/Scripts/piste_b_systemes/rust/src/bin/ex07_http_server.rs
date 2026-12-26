// LAB-03 Piste B — EX07 : Serveur HTTP/1.1 Keep-Alive (Rust tokio work-stealing & monoio thread-per-core io_uring)
// Modes : tokio | monoio

use std::env;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

const FNV_OFFSET: u64 = 0xCBF29CE484222325;
const FNV_PRIME: u64 = 0x100000001B3;

#[inline(always)]
fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in data {
        h = (h ^ (b as u64)).wrapping_mul(FNV_PRIME);
    }
    h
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

fn parse_request_header(hdr: &[u8]) -> (bool, usize, usize, u64) {
    // Returns (is_post, content_length, req_id)
    let is_post = hdr.starts_with(b"POST ");
    let mut req_id: u64 = 0;
    if let Some(pos) = hdr.windows(3).position(|w| w == b"id=") {
        let mut p = pos + 3;
        while p < hdr.len() && hdr[p].is_ascii_digit() {
            req_id = req_id * 10 + (hdr[p] - b'0') as u64;
            p += 1;
        }
    }
    let mut content_len: usize = 0;
    if is_post {
        // Case-insensitive search for "content-length:"
        for line in hdr.split(|&b| b == b'\n') {
            if line.len() > 15 && line[..15].eq_ignore_ascii_case(b"content-length:") {
                let mut p = 15;
                while p < line.len() && (line[p] == b' ' || line[p] == b'\t') {
                    p += 1;
                }
                while p < line.len() && line[p].is_ascii_digit() {
                    content_len = content_len * 10 + (line[p] - b'0') as usize;
                    p += 1;
                }
                break;
            }
        }
    }
    (is_post, content_len, 0, req_id)
}

fn build_response(is_post: bool, req_id: u64, body: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let payload = if is_post {
        format!("CHK:{}:{:016x}\n", req_id, fnv1a_64(body))
    } else {
        format!("OK:{}\n", req_id)
    };
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
        payload.len()
    );
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(payload.as_bytes());
}

fn raise_nofile() {
    unsafe {
        let rl = libc::rlimit { rlim_cur: 65536, rlim_max: 1048576 };
        let _ = libc::setrlimit(libc::RLIMIT_NOFILE, &rl);
    }
}

async fn handle_tokio_conn(mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let mut buf = Vec::with_capacity(512);
    let mut tmp = [0u8; 4096];
    let mut resp = Vec::with_capacity(128);
    loop {
        let n = match stream.read(&mut tmp).await {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        buf.extend_from_slice(&tmp[..n]);
        loop {
            let Some(hdr_end) = find_header_end(&buf) else {
                break;
            };
            let (is_post, content_len, _, req_id) = parse_request_header(&buf[..hdr_end]);
            let total_req = hdr_end + content_len;
            if buf.len() < total_req {
                break;
            }
            build_response(is_post, req_id, &buf[hdr_end..total_req], &mut resp);
            if stream.write_all(&resp).await.is_err() {
                return;
            }
            if total_req == buf.len() {
                buf.clear();
                break;
            } else {
                buf.drain(..total_req);
            }
        }
    }
}

fn run_tokio(port: u16, workers: usize) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async move {
        let addr: SocketAddr = format!("127.0.0.1:{}", port).parse().unwrap();
        let sock = tokio::net::TcpSocket::new_v4().unwrap();
        sock.set_reuseaddr(true).unwrap();
        sock.bind(addr).unwrap();
        let listener: TcpListener = sock.listen(4096).unwrap();
        println!("READY|mode=rust_tokio|port={}|pid={}", port, std::process::id());
        let _ = std::io::Write::flush(&mut std::io::stdout());
        loop {
            match listener.accept().await {
                Ok((stream, _)) => {
                    tokio::spawn(handle_tokio_conn(stream));
                }
                Err(_) => break,
            }
        }
    });
}

fn run_monoio(port: u16, workers: usize) {
    use monoio::net::{ListenerOpts, TcpListener as MonoListener};

    let ready_barrier = Arc::new(std::sync::Barrier::new(workers + 1));
    let mut threads = Vec::with_capacity(workers);

    for _ in 0..workers {
        let bar = ready_barrier.clone();
        threads.push(std::thread::spawn(move || {
            let mut rt = monoio::RuntimeBuilder::<monoio::IoUringDriver>::new()
                .with_entries(4096)
                .build()
                .expect("monoio io_uring runtime");
            rt.block_on(async move {
                let opts = ListenerOpts::new().reuse_addr(true).reuse_port(true).backlog(4096);
                let addr: SocketAddr = format!("127.0.0.1:{}", port).parse().unwrap();
                let listener = MonoListener::bind_with_config(addr, &opts).expect("monoio bind");
                bar.wait();
                loop {
                    let Ok((stream, _)) = listener.accept().await else {
                        break;
                    };
                    monoio::spawn(async move {
                        handle_monoio_conn(stream).await;
                    });
                }
            });
        }));
    }

    ready_barrier.wait();
    println!("READY|mode=rust_monoio|port={}|pid={}", port, std::process::id());
    let _ = std::io::Write::flush(&mut std::io::stdout());
    for t in threads {
        let _ = t.join();
    }
}

async fn handle_monoio_conn(mut stream: monoio::net::TcpStream) {
    use monoio::io::{AsyncReadRent, AsyncWriteRentExt};
    let _ = stream.set_nodelay(true);
    let mut acc = Vec::with_capacity(512);
    let mut read_buf = vec![0u8; 4096];
    loop {
        let (res, b) = stream.read(read_buf).await;
        read_buf = b;
        let n = match res {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        acc.extend_from_slice(&read_buf[..n]);
        loop {
            let Some(hdr_end) = find_header_end(&acc) else {
                break;
            };
            let (is_post, content_len, _, req_id) = parse_request_header(&acc[..hdr_end]);
            let total_req = hdr_end + content_len;
            if acc.len() < total_req {
                break;
            }
            let mut resp = Vec::with_capacity(128);
            build_response(is_post, req_id, &acc[hdr_end..total_req], &mut resp);
            let (wres, _) = stream.write_all(resp).await;
            if wres.is_err() {
                return;
            }
            if total_req == acc.len() {
                acc.clear();
                break;
            } else {
                acc.drain(..total_req);
            }
        }
    }
}

fn main() {
    raise_nofile();
    let args: Vec<String> = env::args().collect();
    let mut mode = "tokio".to_string();
    let mut port: u16 = 18080;
    let mut workers: usize = 4;
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--mode" if idx + 1 < args.len() => { mode = args[idx + 1].clone(); idx += 2; }
            "--port" if idx + 1 < args.len() => { port = args[idx + 1].parse().unwrap_or(18080); idx += 2; }
            "--workers" if idx + 1 < args.len() => { workers = args[idx + 1].parse().unwrap_or(4); idx += 2; }
            _ => idx += 1,
        }
    }
    match mode.as_str() {
        "tokio" => run_tokio(port, workers),
        "monoio" => run_monoio(port, workers),
        other => panic!("mode inconnu: {}", other),
    }
}
