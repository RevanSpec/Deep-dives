//! lab06_ipc_bench — Jalon 1 (J1) : Mesure réelle des frontières multi-langages & IPC
//! (Monolithique vs POSIX SHM lock-free vs UDS Binaire vs UDS JSON vs gRPC HTTP/2 Protobuf vs HTTP/1.1 JSON)
//! avec travailleurs Rust ET travailleurs Rattle `proved-o3` isolés.

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::{TokioExecutor, TokioIo};
use lab06_common::{
    deterministic_stage_work, grpc_decode_frame, grpc_encode_frame, make_payload, read_proc_mem_mb,
    GrpcStageRequest, GrpcStageResponse, JsonReq, JsonResp, LatencyStats, ShmHeader, UdsBinHeader,
    SHM_HEADER_SIZE, SHM_MAX_FLOATS, SHM_TOTAL_BYTES,
};
use std::env;
use std::ffi::CString;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::ptr;
use std::slice;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};

// ============================================================================
// POSIX SHM helper (mmap MAP_SHARED sur /dev/shm/<name>)
// ============================================================================

struct ShmRegion {
    name: String,
    ptr: *mut u8,
    len: usize,
    owner: bool,
}

impl ShmRegion {
    fn open(name: &str, create: bool) -> Self {
        let cname = CString::new(name).unwrap();
        let flags = if create {
            libc::O_CREAT | libc::O_RDWR
        } else {
            libc::O_RDWR
        };
        let fd = unsafe { libc::shm_open(cname.as_ptr(), flags, 0o600) };
        assert!(fd >= 0, "shm_open({name}) failed: {}", std::io::Error::last_os_error());
        if create {
            let rc = unsafe { libc::ftruncate(fd, SHM_TOTAL_BYTES as libc::off_t) };
            assert!(rc == 0, "ftruncate failed");
        }
        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                SHM_TOTAL_BYTES,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        unsafe { libc::close(fd) };
        assert!(ptr != libc::MAP_FAILED, "mmap shm failed");
        if create {
            unsafe {
                ptr::write_bytes(ptr as *mut u8, 0, SHM_HEADER_SIZE);
            }
        }
        Self {
            name: name.to_string(),
            ptr: ptr as *mut u8,
            len: SHM_TOTAL_BYTES,
            owner: create,
        }
    }

    fn header(&self) -> &ShmHeader {
        unsafe { &*(self.ptr as *const ShmHeader) }
    }

    fn in_slice_mut(&mut self, n: usize) -> &mut [f32] {
        assert!(n <= SHM_MAX_FLOATS);
        unsafe { slice::from_raw_parts_mut(self.ptr.add(SHM_HEADER_SIZE) as *mut f32, n) }
    }

    fn in_slice(&self, n: usize) -> &[f32] {
        assert!(n <= SHM_MAX_FLOATS);
        unsafe { slice::from_raw_parts(self.ptr.add(SHM_HEADER_SIZE) as *const f32, n) }
    }

    fn out_slice_mut(&mut self, n: usize) -> &mut [f32] {
        assert!(n <= SHM_MAX_FLOATS);
        let off = SHM_HEADER_SIZE + SHM_MAX_FLOATS * 4;
        unsafe { slice::from_raw_parts_mut(self.ptr.add(off) as *mut f32, n) }
    }

    fn out_slice(&self, n: usize) -> &[f32] {
        assert!(n <= SHM_MAX_FLOATS);
        let off = SHM_HEADER_SIZE + SHM_MAX_FLOATS * 4;
        unsafe { slice::from_raw_parts(self.ptr.add(off) as *const f32, n) }
    }
}

impl Drop for ShmRegion {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
            if self.owner {
                let cname = CString::new(self.name.as_str()).unwrap();
                libc::shm_unlink(cname.as_ptr());
            }
        }
    }
}

// ============================================================================
// Workers (SHM, UDS Bin, UDS JSON, gRPC HTTP/2 Protobuf, HTTP/1.1 JSON)
// ============================================================================

fn run_worker_shm(shm_name: &str) {
    let mut shm = ShmRegion::open(shm_name, false);
    println!("READY");
    let _ = std::io::stdout().flush();

    let mut seen: u64 = 0;
    loop {
        let mut spins = 0u32;
        let req_seq = loop {
            let cur = shm.header().seq_req.load(Ordering::Acquire);
            if cur != seen {
                break cur;
            }
            spins += 1;
            if spins < 2000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        };
        seen = req_seq;
        let cmd = shm.header().cmd.load(Ordering::Relaxed);
        if cmd == 99 {
            shm.header().seq_resp.store(req_seq, Ordering::Release);
            break;
        }
        let n = shm.header().n_floats.load(Ordering::Relaxed) as usize;
        let work_iters = shm.header().work_iters.load(Ordering::Relaxed) as u32;
        let t0 = Instant::now();
        let inp_ptr = shm.in_slice(n).as_ptr();
        let out_slice = shm.out_slice_mut(n);
        let inp_slice = unsafe { slice::from_raw_parts(inp_ptr, n) };
        let h = deterministic_stage_work(inp_slice, out_slice, work_iters);
        let dt_ns = t0.elapsed().as_nanos() as u64;
        shm.header().checksum.store(h, Ordering::Relaxed);
        shm.header().worker_ns.store(dt_ns, Ordering::Relaxed);
        shm.header().seq_resp.store(req_seq, Ordering::Release);
    }
}

fn run_worker_uds_bin(sock_path: &str) {
    let _ = std::fs::remove_file(sock_path);
    let listener = UnixListener::bind(sock_path).expect("bind uds bin");
    println!("READY");
    let _ = std::io::stdout().flush();

    let (mut stream, _) = listener.accept().expect("accept uds bin");
    let mut in_buf = vec![0.0f32; SHM_MAX_FLOATS];
    let mut out_buf = vec![0.0f32; SHM_MAX_FLOATS];
    let mut hdr_bytes = [0u8; UdsBinHeader::SIZE];

    while stream.read_exact(&mut hdr_bytes).is_ok() {
        let hdr = UdsBinHeader::from_bytes(&hdr_bytes);
        if hdr.cmd == 99 {
            break;
        }
        let n = hdr.n_floats as usize;
        let byte_len = n * 4;
        let in_raw = unsafe { slice::from_raw_parts_mut(in_buf.as_mut_ptr() as *mut u8, byte_len) };
        if stream.read_exact(in_raw).is_err() {
            break;
        }
        let t0 = Instant::now();
        let h = deterministic_stage_work(&in_buf[..n], &mut out_buf[..n], hdr.work_iters);
        let dt_ns = t0.elapsed().as_nanos() as u32;
        let resp_hdr = UdsBinHeader {
            cmd: hdr.cmd,
            work_iters: dt_ns,
            n_floats: hdr.n_floats,
            flags: 0,
            checksum: h,
        };
        if stream.write_all(&resp_hdr.to_bytes()).is_err() {
            break;
        }
        let out_raw = unsafe { slice::from_raw_parts(out_buf.as_ptr() as *const u8, byte_len) };
        if stream.write_all(out_raw).is_err() {
            break;
        }
    }
    let _ = std::fs::remove_file(sock_path);
}

fn run_worker_uds_json(sock_path: &str) {
    let _ = std::fs::remove_file(sock_path);
    let listener = UnixListener::bind(sock_path).expect("bind uds json");
    println!("READY");
    let _ = std::io::stdout().flush();

    let (mut stream, _) = listener.accept().expect("accept uds json");
    let mut len_buf = [0u8; 4];
    let mut raw = Vec::new();
    let mut out_buf = Vec::new();

    while stream.read_exact(&mut len_buf).is_ok() {
        let len = u32::from_le_bytes(len_buf) as usize;
        if len == 0 {
            break;
        }
        raw.resize(len, 0);
        if stream.read_exact(&mut raw).is_err() {
            break;
        }
        let req: JsonReq = serde_json::from_slice(&raw).expect("json req decode");
        if req.cmd == 99 {
            break;
        }
        let n = req.data.len();
        out_buf.resize(n, 0.0);
        let t0 = Instant::now();
        let h = deterministic_stage_work(&req.data, &mut out_buf, req.work_iters);
        let dt_ns = t0.elapsed().as_nanos() as u64;
        let resp = JsonResp {
            checksum: h,
            worker_ns: dt_ns,
            data: out_buf.clone(),
        };
        let encoded = serde_json::to_vec(&resp).expect("json resp encode");
        let rlen = (encoded.len() as u32).to_le_bytes();
        if stream.write_all(&rlen).is_err() || stream.write_all(&encoded).is_err() {
            break;
        }
    }
    let _ = std::fs::remove_file(sock_path);
}

async fn run_worker_grpc() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind grpc");
    let port = listener.local_addr().unwrap().port();
    println!("READY {port}");
    let _ = std::io::stdout().flush();

    let (tcp, _) = listener.accept().await.expect("accept grpc");
    let _ = tcp.set_nodelay(true);
    let io = TokioIo::new(tcp);

    let service = service_fn(|req: Request<Incoming>| async move {
        let body = req.into_body().collect().await.unwrap().to_bytes();
        let g_req: GrpcStageRequest = grpc_decode_frame(&body).expect("grpc decode");
        let n = g_req.data.len();
        let mut out = vec![0.0f32; n];
        let t0 = Instant::now();
        let h = deterministic_stage_work(&g_req.data, &mut out, g_req.work_iters);
        let dt_ns = t0.elapsed().as_nanos() as u64;
        let g_resp = GrpcStageResponse {
            checksum: h,
            worker_ns: dt_ns,
            data: out,
        };
        let frame = grpc_encode_frame(&g_resp);
        let resp = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/grpc")
            .header("grpc-status", "0")
            .body(Full::new(frame))
            .unwrap();
        Ok::<_, hyper::Error>(resp)
    });

    let _ = hyper::server::conn::http2::Builder::new(TokioExecutor::new())
        .initial_connection_window_size(16 * 1024 * 1024)
        .initial_stream_window_size(16 * 1024 * 1024)
        .max_frame_size(1024 * 1024)
        .serve_connection(io, service)
        .await;
}

async fn run_worker_http1() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind http1");
    let port = listener.local_addr().unwrap().port();
    println!("READY {port}");
    let _ = std::io::stdout().flush();

    let (tcp, _) = listener.accept().await.expect("accept http1");
    let _ = tcp.set_nodelay(true);
    let io = TokioIo::new(tcp);

    let service = service_fn(|req: Request<Incoming>| async move {
        let body = req.into_body().collect().await.unwrap().to_bytes();
        let j_req: JsonReq = serde_json::from_slice(&body).expect("http1 json decode");
        let n = j_req.data.len();
        let mut out = vec![0.0f32; n];
        let t0 = Instant::now();
        let h = deterministic_stage_work(&j_req.data, &mut out, j_req.work_iters);
        let dt_ns = t0.elapsed().as_nanos() as u64;
        let j_resp = JsonResp {
            checksum: h,
            worker_ns: dt_ns,
            data: out,
        };
        let encoded = serde_json::to_vec(&j_resp).expect("http1 json encode");
        let resp = Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(encoded)))
            .unwrap();
        Ok::<_, hyper::Error>(resp)
    });

    let _ = hyper::server::conn::http1::Builder::new()
        .keep_alive(true)
        .serve_connection(io, service)
        .await;
}

// ============================================================================
// Client / Orchestrator Benchmarking Helpers
// ============================================================================

fn spawn_and_wait_ready(exe: &str, args: &[&str]) -> (Child, String) {
    let mut child = Command::new(exe)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn {exe} {:?}: {e}", args));
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader.read_line(&mut line).expect("read READY line");
    assert!(line.starts_with("READY"), "worker {exe} did not emit READY, got: {line:?}");
    (child, line.trim().to_string())
}

fn bench_mono(payload: &[f32], work_iters: u32, warmup: usize, iters: usize) -> (LatencyStats, u64) {
    let mut out = vec![0.0f32; payload.len()];
    let mut last_h = 0u64;
    for _ in 0..warmup {
        last_h = deterministic_stage_work(payload, &mut out, work_iters);
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        last_h = deterministic_stage_work(payload, &mut out, work_iters);
        samples.push(t0.elapsed().as_nanos() as u64);
    }
    (LatencyStats::from_ns(&samples), last_h)
}

fn bench_shm_worker(
    worker_exe: &str,
    worker_args: &[&str],
    shm_name: &str,
    cases: &[(usize, u32, usize, usize)],
) -> Vec<(LatencyStats, u64)> {
    let mut shm = ShmRegion::open(shm_name, true);
    let (mut child, _) = spawn_and_wait_ready(worker_exe, worker_args);
    let mut results = Vec::new();
    let mut seq: u64 = 0;

    for &(n, work_iters, warmup, iters) in cases {
        let payload = make_payload(n, 0x1000 + n as u64);
        let mut last_h = 0u64;
        let mut samples = Vec::with_capacity(iters);

        for i in 0..(warmup + iters) {
            let t0 = Instant::now();
            // Write payload into shared memory (real producer -> consumer handoff)
            shm.in_slice_mut(n).copy_from_slice(&payload);
            shm.header().cmd.store(1, Ordering::Relaxed);
            shm.header().n_floats.store(n as u64, Ordering::Relaxed);
            shm.header().work_iters.store(work_iters as u64, Ordering::Relaxed);
            seq += 1;
            shm.header().seq_req.store(seq, Ordering::Release);

            // Wait for worker completion
            let mut spins = 0u32;
            while shm.header().seq_resp.load(Ordering::Acquire) != seq {
                spins += 1;
                if spins < 2000 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
            last_h = shm.header().checksum.load(Ordering::Relaxed);
            let _touch = std::hint::black_box(shm.out_slice(n)[0]);
            let dt = t0.elapsed().as_nanos() as u64;
            if i >= warmup {
                samples.push(dt);
            }
        }
        results.push((LatencyStats::from_ns(&samples), last_h));
    }

    // Shutdown worker cleanly
    shm.header().cmd.store(99, Ordering::Relaxed);
    seq += 1;
    shm.header().seq_req.store(seq, Ordering::Release);
    let _ = child.wait();
    results
}

fn bench_uds_bin_worker(
    worker_exe: &str,
    worker_args: &[&str],
    sock_path: &str,
    cases: &[(usize, u32, usize, usize)],
) -> Vec<(LatencyStats, u64)> {
    let (mut child, _) = spawn_and_wait_ready(worker_exe, worker_args);
    let mut stream = UnixStream::connect(sock_path).expect("connect uds bin");
    let mut out_buf = vec![0.0f32; SHM_MAX_FLOATS];
    let mut results = Vec::new();

    for &(n, work_iters, warmup, iters) in cases {
        let payload = make_payload(n, 0x1000 + n as u64);
        let byte_len = n * 4;
        let in_raw = unsafe { slice::from_raw_parts(payload.as_ptr() as *const u8, byte_len) };
        let out_raw = unsafe { slice::from_raw_parts_mut(out_buf.as_mut_ptr() as *mut u8, byte_len) };
        let mut last_h = 0u64;
        let mut samples = Vec::with_capacity(iters);

        for i in 0..(warmup + iters) {
            let t0 = Instant::now();
            let hdr = UdsBinHeader {
                cmd: 1,
                work_iters,
                n_floats: n as u32,
                flags: 0,
                checksum: 0,
            };
            stream.write_all(&hdr.to_bytes()).unwrap();
            stream.write_all(in_raw).unwrap();
            let mut rh = [0u8; UdsBinHeader::SIZE];
            stream.read_exact(&mut rh).unwrap();
            let resp_hdr = UdsBinHeader::from_bytes(&rh);
            stream.read_exact(out_raw).unwrap();
            last_h = resp_hdr.checksum;
            let _touch = std::hint::black_box(out_buf[0]);
            let dt = t0.elapsed().as_nanos() as u64;
            if i >= warmup {
                samples.push(dt);
            }
        }
        results.push((LatencyStats::from_ns(&samples), last_h));
    }

    let quit = UdsBinHeader { cmd: 99, work_iters: 0, n_floats: 0, flags: 0, checksum: 0 };
    let _ = stream.write_all(&quit.to_bytes());
    drop(stream);
    let _ = child.wait();
    results
}

fn bench_uds_json_worker(
    self_exe: &str,
    sock_path: &str,
    cases: &[(usize, u32, usize, usize)],
) -> Vec<(LatencyStats, u64)> {
    let (mut child, _) = spawn_and_wait_ready(self_exe, &["--mode", "worker-uds-json", "--sock", sock_path]);
    let mut stream = UnixStream::connect(sock_path).expect("connect uds json");
    let mut results = Vec::new();
    let mut resp_raw = Vec::new();

    for &(n, work_iters, warmup, iters) in cases {
        let payload = make_payload(n, 0x1000 + n as u64);
        let mut last_h = 0u64;
        let mut samples = Vec::with_capacity(iters);

        for i in 0..(warmup + iters) {
            let t0 = Instant::now();
            let req = JsonReq { cmd: 1, work_iters, data: payload.clone() };
            let enc = serde_json::to_vec(&req).unwrap();
            stream.write_all(&(enc.len() as u32).to_le_bytes()).unwrap();
            stream.write_all(&enc).unwrap();
            let mut lbuf = [0u8; 4];
            stream.read_exact(&mut lbuf).unwrap();
            let rlen = u32::from_le_bytes(lbuf) as usize;
            resp_raw.resize(rlen, 0);
            stream.read_exact(&mut resp_raw).unwrap();
            let resp: JsonResp = serde_json::from_slice(&resp_raw).unwrap();
            last_h = resp.checksum;
            let _touch = std::hint::black_box(resp.data[0]);
            let dt = t0.elapsed().as_nanos() as u64;
            if i >= warmup {
                samples.push(dt);
            }
        }
        results.push((LatencyStats::from_ns(&samples), last_h));
    }

    let _ = stream.write_all(&0u32.to_le_bytes());
    drop(stream);
    let _ = child.wait();
    results
}

async fn bench_grpc_worker(
    self_exe: &str,
    cases: &[(usize, u32, usize, usize)],
) -> Vec<(LatencyStats, u64)> {
    let (mut child, ready) = spawn_and_wait_ready(self_exe, &["--mode", "worker-grpc"]);
    let port: u16 = ready.split_whitespace().nth(1).unwrap().parse().unwrap();
    let tcp = TcpStream::connect(("127.0.0.1", port)).await.expect("connect grpc");
    let _ = tcp.set_nodelay(true);
    let io = TokioIo::new(tcp);
    let (mut sender, conn) = hyper::client::conn::http2::Builder::new(TokioExecutor::new())
        .initial_connection_window_size(16 * 1024 * 1024)
        .initial_stream_window_size(16 * 1024 * 1024)
        .max_frame_size(1024 * 1024)
        .handshake(io)
        .await
        .expect("grpc h2 handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut results = Vec::new();
    for &(n, work_iters, warmup, iters) in cases {
        let payload = make_payload(n, 0x1000 + n as u64);
        let mut last_h = 0u64;
        let mut samples = Vec::with_capacity(iters);

        for i in 0..(warmup + iters) {
            let t0 = Instant::now();
            let g_req = GrpcStageRequest { cmd: 1, work_iters, data: payload.clone() };
            let frame = grpc_encode_frame(&g_req);
            let req = Request::builder()
                .method("POST")
                .uri("/lab06.Constellation/RunStage")
                .header("content-type", "application/grpc")
                .header("te", "trailers")
                .body(Full::new(frame))
                .unwrap();
            let resp = sender.send_request(req).await.expect("grpc send");
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            let g_resp: GrpcStageResponse = grpc_decode_frame(&body).expect("grpc resp decode");
            last_h = g_resp.checksum;
            let _touch = std::hint::black_box(g_resp.data[0]);
            let dt = t0.elapsed().as_nanos() as u64;
            if i >= warmup {
                samples.push(dt);
            }
        }
        results.push((LatencyStats::from_ns(&samples), last_h));
    }

    drop(sender);
    let _ = child.kill();
    let _ = child.wait();
    results
}

async fn bench_http1_worker(
    self_exe: &str,
    cases: &[(usize, u32, usize, usize)],
) -> Vec<(LatencyStats, u64)> {
    let (mut child, ready) = spawn_and_wait_ready(self_exe, &["--mode", "worker-http1"]);
    let port: u16 = ready.split_whitespace().nth(1).unwrap().parse().unwrap();
    let tcp = TcpStream::connect(("127.0.0.1", port)).await.expect("connect http1");
    let _ = tcp.set_nodelay(true);
    let io = TokioIo::new(tcp);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .expect("http1 handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut results = Vec::new();
    for &(n, work_iters, warmup, iters) in cases {
        let payload = make_payload(n, 0x1000 + n as u64);
        let mut last_h = 0u64;
        let mut samples = Vec::with_capacity(iters);

        for i in 0..(warmup + iters) {
            let t0 = Instant::now();
            let j_req = JsonReq { cmd: 1, work_iters, data: payload.clone() };
            let encoded = serde_json::to_vec(&j_req).unwrap();
            let req = Request::builder()
                .method("POST")
                .uri("/v1/stage")
                .header("host", "127.0.0.1")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(encoded)))
                .unwrap();
            let resp = sender.send_request(req).await.expect("http1 send");
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            let j_resp: JsonResp = serde_json::from_slice(&body).unwrap();
            last_h = j_resp.checksum;
            let _touch = std::hint::black_box(j_resp.data[0]);
            let dt = t0.elapsed().as_nanos() as u64;
            if i >= warmup {
                samples.push(dt);
            }
        }
        results.push((LatencyStats::from_ns(&samples), last_h));
    }

    drop(sender);
    let _ = child.kill();
    let _ = child.wait();
    results
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().collect();
    let get_arg = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
    };

    let mode = get_arg("--mode").unwrap_or_else(|| "bench".to_string());
    match mode.as_str() {
        "worker-shm" => {
            let name = get_arg("--shm-name").expect("--shm-name required");
            run_worker_shm(&name);
            return;
        }
        "worker-uds-bin" => {
            let sock = get_arg("--sock").expect("--sock required");
            run_worker_uds_bin(&sock);
            return;
        }
        "worker-uds-json" => {
            let sock = get_arg("--sock").expect("--sock required");
            run_worker_uds_json(&sock);
            return;
        }
        "worker-grpc" => {
            run_worker_grpc().await;
            return;
        }
        "worker-http1" => {
            run_worker_http1().await;
            return;
        }
        _ => {}
    }

    let self_exe = env::current_exe().unwrap().to_string_lossy().to_string();
    let rattle_shm_bin = get_arg("--rattle-shm-bin");
    let rattle_uds_bin = get_arg("--rattle-uds-bin");

    // Matrix of (n_floats, work_iters, warmup, iters, label)
    // Covers 4 real tensor sizes (1.5 KiB, 3.5 KiB, 384 KiB, 2 MiB) pure transport
    // + 3 realistic constellation stage workloads (~50 us Router, ~500 us BitNet, ~5 ms Mamba)
    let matrix: Vec<(usize, u32, usize, usize, &str)> = vec![
        (384, 0, 50, 1000, "transport_1.5KiB_minilm_emb"),
        (896, 0, 50, 1000, "transport_3.5KiB_qwen_hidden"),
        (98_304, 0, 10, 200, "transport_384KiB_seq128x768"),
        (524_288, 0, 5, 60, "transport_2MiB_kv_slice"),
        (384, 80, 20, 400, "stage_router_1.5KiB_~50us"),
        (896, 350, 15, 250, "stage_bitnet_3.5KiB_~500us"),
        (896, 3500, 5, 60, "stage_mamba_3.5KiB_~5ms"),
    ];
    let cases: Vec<(usize, u32, usize, usize)> =
        matrix.iter().map(|&(n, w, wu, it, _)| (n, w, wu, it)).collect();

    // Wait briefly so OS settles
    tokio::time::sleep(Duration::from_millis(20)).await;

    let mut mono_res = Vec::new();
    for &(n, w, wu, it) in &cases {
        let p = make_payload(n, 0x1000 + n as u64);
        mono_res.push(bench_mono(&p, w, wu, it));
    }

    let pid = std::process::id();
    let shm_rust_name = format!("/lab06_shm_rs_{pid}");
    let shm_rust_res = bench_shm_worker(
        &self_exe,
        &["--mode", "worker-shm", "--shm-name", &shm_rust_name],
        &shm_rust_name,
        &cases,
    );

    let uds_bin_sock = format!("/tmp/lab06_uds_bin_rs_{pid}.sock");
    let uds_bin_rust_res = bench_uds_bin_worker(
        &self_exe,
        &["--mode", "worker-uds-bin", "--sock", &uds_bin_sock],
        &uds_bin_sock,
        &cases,
    );

    // For JSON transports, cap 2 MiB iterations so benchmark stays snappy (~few seconds)
    let json_cases: Vec<(usize, u32, usize, usize)> = matrix
        .iter()
        .map(|&(n, w, wu, it, _)| {
            if n >= 524_288 { (n, w, 2, 10) } else if n >= 98_304 { (n, w, 3, 25) } else { (n, w, wu.min(20), it.min(300)) }
        })
        .collect();
    let uds_json_sock = format!("/tmp/lab06_uds_json_rs_{pid}.sock");
    let uds_json_rust_res = bench_uds_json_worker(&self_exe, &uds_json_sock, &json_cases);

    let grpc_rust_res = bench_grpc_worker(&self_exe, &cases).await;
    let http1_rust_res = bench_http1_worker(&self_exe, &json_cases).await;

    // Optional Rattle proved-o3 workers (SHM + UDS Bin)
    let shm_rattle_res = rattle_shm_bin.as_ref().filter(|p| Path::new(p).exists()).map(|bin| {
        let shm_rt_name = format!("/lab06_shm_rt_{pid}");
        bench_shm_worker(bin, &["shm", &shm_rt_name], &shm_rt_name, &cases)
    });
    let uds_rattle_res = rattle_uds_bin.as_ref().filter(|p| Path::new(p).exists()).map(|bin| {
        let sock_rt = format!("/tmp/lab06_uds_rt_{pid}.sock");
        bench_uds_bin_worker(bin, &["uds", &sock_rt], &sock_rt, &cases)
    });

    // Assemble JSON report + strict checksum validation
    let mut rows = Vec::new();
    let mut all_valid = true;
    for (idx, &(n, w, _, _, label)) in matrix.iter().enumerate() {
        let ref_h = mono_res[idx].1;
        let check = |h: u64| -> bool { h == ref_h };
        let ok_shm = check(shm_rust_res[idx].1);
        let ok_uds = check(uds_bin_rust_res[idx].1);
        let ok_ujson = check(uds_json_rust_res[idx].1);
        let ok_grpc = check(grpc_rust_res[idx].1);
        let ok_http1 = check(http1_rust_res[idx].1);
        let ok_rt_shm = shm_rattle_res.as_ref().map(|r| check(r[idx].1)).unwrap_or(true);
        let ok_rt_uds = uds_rattle_res.as_ref().map(|r| check(r[idx].1)).unwrap_or(true);
        let row_ok = ok_shm && ok_uds && ok_ujson && ok_grpc && ok_http1 && ok_rt_shm && ok_rt_uds;
        if !row_ok {
            all_valid = false;
        }
        let mut entry = serde_json::json!({
            "case": label,
            "n_floats": n,
            "payload_bytes": n * 4,
            "work_iters": w,
            "ref_checksum": format!("{ref_h:016x}"),
            "validation_ok": row_ok,
            "mono_rust": mono_res[idx].0,
            "shm_rust": shm_rust_res[idx].0,
            "uds_bin_rust": uds_bin_rust_res[idx].0,
            "uds_json_rust": uds_json_rust_res[idx].0,
            "grpc_h2_proto_rust": grpc_rust_res[idx].0,
            "http1_json_rust": http1_rust_res[idx].0,
        });
        if let Some(ref rt) = shm_rattle_res {
            entry["shm_rattle_proved_o3"] = serde_json::to_value(&rt[idx].0).unwrap();
            entry["shm_rattle_checksum"] = serde_json::json!(format!("{:016x}", rt[idx].1));
        }
        if let Some(ref rt) = uds_rattle_res {
            entry["uds_bin_rattle_proved_o3"] = serde_json::to_value(&rt[idx].0).unwrap();
            entry["uds_rattle_checksum"] = serde_json::json!(format!("{:016x}", rt[idx].1));
        }
        rows.push(entry);
    }

    let (rss, hwm, pss) = read_proc_mem_mb();
    let report = serde_json::json!({
        "benchmark": "lab06_j1_ipc_boundaries",
        "all_checksums_exact": all_valid,
        "client_mem_mb": { "rss": rss, "hwm": hwm, "pss": pss },
        "cases": rows
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
