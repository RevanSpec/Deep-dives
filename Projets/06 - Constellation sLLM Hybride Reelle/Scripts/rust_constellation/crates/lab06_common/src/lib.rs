//! lab06_common — Primitives partagées LAB-06 : checksums, télémétrie matérielle,
//! protocole IPC (SHM ring-buffer, UDS binaire/JSON, gRPC HTTP/2 Protobuf) et
//! noyaux de calcul déterministes partagés entre Rust et Rattle proved-o3.

use prost::Message;
use serde::{Deserialize, Serialize};
use std::fs;
use std::process::Command;
use std::sync::atomic::AtomicU64;

/// FNV-1a 64-bit déterministe sur tranche d'octets.
#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// FNV-1a 64-bit sur tranche f32 quantifiée à 1e-4 (tolérance cross-backend FMA/SIMD).
#[inline]
pub fn hash_f32_q4(xs: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &v in xs {
        let q = (v * 1000.0).round() as i64;
        for b in q.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// SplitMix64 déterministe (aligné LAB-04).
#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Charge de calcul déterministe exacte (identique entre Rust et Rattle) sur un vecteur f32.
/// Simule un micro-étage de constellation (Routeur/Vérif/BitNet/Mamba) calibré par `work_iters`.
/// Chaque itération fait une passe RMS-scale + mélange non-linéaire + résiduel sur `len` floats.
#[inline(never)]
pub fn deterministic_stage_work(input: &[f32], output: &mut [f32], work_iters: u32) -> u64 {
    let n = input.len().min(output.len());
    if n == 0 {
        return 0xcbf29ce484222325;
    }
    output[..n].copy_from_slice(&input[..n]);
    if work_iters == 0 {
        // Pure echo/copy mode (isolated transport overhead measurement)
        let mut h: u64 = 0xcbf29ce484222325;
        let step = (n / 16).max(1);
        let mut i = 0;
        while i < n {
            let bits = output[i].to_bits();
            h ^= bits as u64;
            h = h.wrapping_mul(0x100000001b3);
            i += step;
        }
        return h;
    }
    // Calibrated linear-algebraic micro-pass (exact deterministic f32 arithmetic)
    let mut acc = 0.0f32;
    for iter in 0..work_iters {
        let mut ss = 0.0f32;
        for i in 0..n {
            let v = output[i];
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / (n as f32) + 1e-5f32).sqrt();
        let bias = ((iter & 7) as f32) * 0.001f32 + 0.0005f32;
        for i in 0..n {
            let x = output[i] * inv;
            // Smooth bounded nonlinearity (x / (1 + |x|)) avoiding libm divergence
            let y = x / (1.0f32 + x.abs()) + bias;
            output[i] = y;
            acc += y;
        }
    }
    // Include acc into first element lightly so compiler cannot DCE
    output[0] = (output[0] + acc * 1e-9f32).clamp(-10.0, 10.0);
    hash_f32_q4(&output[..n.min(64)])
}

/// Remplit un payload f32 déterministe de taille `n`.
pub fn make_payload(n: usize, seed: u64) -> Vec<f32> {
    let mut st = seed;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let u = splitmix64(&mut st);
        let f = (((u >> 11) as f64) / 9007199254740992.0) * 2.0 - 1.0;
        v.push(f as f32);
    }
    v
}

// ============================================================================
// Protocole SHM POSIX (mmap MAP_SHARED, 0-copy entre Rust et Rattle proved-o3)
// ============================================================================

/// En-tête aligné cache-line (64 octets) en tête du segment `/dev/shm/lab06_ipc_*`.
/// Partagé bit-à-bit entre Rust et le worker C/Rattle `proved-o3`.
#[repr(C, align(64))]
pub struct ShmHeader {
    pub seq_req: AtomicU64,   // Incrémenté par le client quand le payload requête est prêt
    pub seq_resp: AtomicU64,  // Incrémenté par le worker quand la réponse est écrite
    pub cmd: AtomicU64,       // 0 = noop, 1 = stage_work, 2 = router_verif, 99 = shutdown
    pub n_floats: AtomicU64,  // Nombre de f32 dans le buffer requête/réponse
    pub work_iters: AtomicU64,// Nombre d'itérations de calcul
    pub checksum: AtomicU64,  // Checksum retourné par le worker
    pub worker_ns: AtomicU64, // Temps pur côté worker (ns)
    pub _pad: AtomicU64,
}

pub const SHM_HEADER_SIZE: usize = 64;
pub const SHM_MAX_FLOATS: usize = 524_288; // 2 MiB of f32
pub const SHM_TOTAL_BYTES: usize = SHM_HEADER_SIZE + SHM_MAX_FLOATS * 4 * 2; // in + out buffers

// ============================================================================
// Protocole UDS Binaire / JSON & gRPC HTTP/2 Protobuf (prost)
// ============================================================================

/// En-tête binaire compact (24 octets little-endian) pour Unix Domain Socket.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UdsBinHeader {
    pub cmd: u32,
    pub work_iters: u32,
    pub n_floats: u32,
    pub flags: u32,
    pub checksum: u64,
}

impl UdsBinHeader {
    pub const SIZE: usize = 24;
    pub fn to_bytes(&self) -> [u8; 24] {
        let mut b = [0u8; 24];
        b[0..4].copy_from_slice(&self.cmd.to_le_bytes());
        b[4..8].copy_from_slice(&self.work_iters.to_le_bytes());
        b[8..12].copy_from_slice(&self.n_floats.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..24].copy_from_slice(&self.checksum.to_le_bytes());
        b
    }
    pub fn from_bytes(b: &[u8; 24]) -> Self {
        Self {
            cmd: u32::from_le_bytes(b[0..4].try_into().unwrap()),
            work_iters: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            n_floats: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            flags: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            checksum: u64::from_le_bytes(b[16..24].try_into().unwrap()),
        }
    }
}

/// Payload JSON pour UDS-JSON et HTTP/1.1-JSON.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JsonReq {
    pub cmd: u32,
    pub work_iters: u32,
    pub data: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JsonResp {
    pub checksum: u64,
    pub worker_ns: u64,
    pub data: Vec<f32>,
}

/// Message Protobuf réel (prost) pour gRPC sur HTTP/2 (`application/grpc`).
#[derive(Clone, PartialEq, Message)]
pub struct GrpcStageRequest {
    #[prost(uint32, tag = "1")]
    pub cmd: u32,
    #[prost(uint32, tag = "2")]
    pub work_iters: u32,
    #[prost(float, repeated, packed = "true", tag = "3")]
    pub data: Vec<f32>,
}

#[derive(Clone, PartialEq, Message)]
pub struct GrpcStageResponse {
    #[prost(uint64, tag = "1")]
    pub checksum: u64,
    #[prost(uint64, tag = "2")]
    pub worker_ns: u64,
    #[prost(float, repeated, packed = "true", tag = "3")]
    pub data: Vec<f32>,
}

/// Encode un message Protobuf dans un frame gRPC standard de 5 octets ([0x00][u32 BE len][msg]).
pub fn grpc_encode_frame<M: Message>(msg: &M) -> bytes::Bytes {
    let encoded_len = msg.encoded_len();
    let mut buf = bytes::BytesMut::with_capacity(5 + encoded_len);
    buf.extend_from_slice(&[0u8]);
    buf.extend_from_slice(&(encoded_len as u32).to_be_bytes());
    msg.encode(&mut buf).expect("protobuf encode");
    buf.freeze()
}

/// Décode un frame gRPC standard de 5 octets en message Protobuf.
pub fn grpc_decode_frame<M: Message + Default>(frame: &[u8]) -> Result<M, String> {
    if frame.len() < 5 {
        return Err(format!("gRPC frame too short: {}", frame.len()));
    }
    let len = u32::from_be_bytes(frame[1..5].try_into().unwrap()) as usize;
    if frame.len() < 5 + len {
        return Err(format!("gRPC frame truncated: {} < {}", frame.len(), 5 + len));
    }
    M::decode(&frame[5..5 + len]).map_err(|e| format!("protobuf decode: {e}"))
}

// ============================================================================
// Statistiques & Télémétrie Matérielle (CPU, iGPU Intel UHD, dGPU NVIDIA, RAM)
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LatencyStats {
    pub count: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub p999_us: f64,
    pub min_us: f64,
    pub max_us: f64,
    pub mean_us: f64,
}

impl LatencyStats {
    pub fn from_ns(samples_ns: &[u64]) -> Self {
        let mut s: Vec<f64> = samples_ns.iter().map(|&x| (x as f64) / 1000.0).collect();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = s.len();
        if n == 0 {
            return Self {
                count: 0,
                p50_us: 0.0,
                p95_us: 0.0,
                p99_us: 0.0,
                p999_us: 0.0,
                min_us: 0.0,
                max_us: 0.0,
                mean_us: 0.0,
            };
        }
        let pct = |p: f64| -> f64 {
            let idx = ((n as f64 - 1.0) * p).round() as usize;
            s[idx.min(n - 1)]
        };
        let mean_us = s.iter().sum::<f64>() / (n as f64);
        Self {
            count: n,
            p50_us: pct(0.50),
            p95_us: pct(0.95),
            p99_us: pct(0.99),
            p999_us: pct(0.999),
            min_us: s[0],
            max_us: s[n - 1],
            mean_us,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HardwareSnapshot {
    pub cpu_mhz: f64,
    pub cpu_temp_c: f64,
    pub ddr5_temp_c: f64,
    pub igpu_mhz: f64,
    pub dgpu_temp_c: f64,
    pub dgpu_sm_mhz: f64,
    pub dgpu_power_w: f64,
    pub dgpu_vram_used_mib: f64,
    pub dgpu_vram_total_mib: f64,
    pub proc_rss_mb: f64,
    pub proc_hwm_mb: f64,
    pub proc_pss_mb: f64,
}

pub fn read_proc_mem_mb() -> (f64, f64, f64) {
    let mut rss = 0.0;
    let mut hwm = 0.0;
    let mut pss = 0.0;
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(v) = rest.split_whitespace().next().and_then(|t| t.parse::<f64>().ok()) {
                    rss = v / 1024.0;
                }
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(v) = rest.split_whitespace().next().and_then(|t| t.parse::<f64>().ok()) {
                    hwm = v / 1024.0;
                }
            }
        }
    }
    if let Ok(s) = fs::read_to_string("/proc/self/smaps_rollup") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("Pss:") {
                if let Some(v) = rest.split_whitespace().next().and_then(|t| t.parse::<f64>().ok()) {
                    pss = v / 1024.0;
                }
            }
        }
    }
    (rss, hwm, pss)
}

pub fn sample_hardware() -> HardwareSnapshot {
    let mut snap = HardwareSnapshot::default();
    // Average CPU freq across active cores
    let mut sum_khz = 0.0;
    let mut cnt = 0usize;
    for c in 0..20 {
        let p = format!("/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq");
        if let Ok(txt) = fs::read_to_string(&p) {
            if let Ok(v) = txt.trim().parse::<f64>() {
                sum_khz += v;
                cnt += 1;
            }
        }
    }
    if cnt > 0 {
        snap.cpu_mhz = (sum_khz / cnt as f64) / 1000.0;
    }
    // iGPU actual MHz (Intel DRM)
    for card in ["card1", "card0"] {
        let p = format!("/sys/class/drm/{card}/gt_act_freq_mhz");
        if let Ok(txt) = fs::read_to_string(&p) {
            if let Ok(v) = txt.trim().parse::<f64>() {
                snap.igpu_mhz = v;
                break;
            }
        }
    }
    // coretemp & spd5118 (DDR5)
    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for ent in entries.flatten() {
            let dir = ent.path();
            let name = fs::read_to_string(dir.join("name")).unwrap_or_default();
            let name = name.trim();
            if name == "coretemp" {
                if let Ok(t) = fs::read_to_string(dir.join("temp1_input")) {
                    if let Ok(v) = t.trim().parse::<f64>() {
                        snap.cpu_temp_c = v / 1000.0;
                    }
                }
            } else if name == "spd5118" {
                if let Ok(t) = fs::read_to_string(dir.join("temp1_input")) {
                    if let Ok(v) = t.trim().parse::<f64>() {
                        snap.ddr5_temp_c = v / 1000.0;
                    }
                }
            }
        }
    }
    // nvidia-smi telemetry
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let line = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = line.lines().next() {
                let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 5 {
                    snap.dgpu_temp_c = parts[0].parse().unwrap_or(0.0);
                    snap.dgpu_sm_mhz = parts[1].parse().unwrap_or(0.0);
                    snap.dgpu_power_w = parts[2].parse().unwrap_or(0.0);
                    snap.dgpu_vram_used_mib = parts[3].parse().unwrap_or(0.0);
                    snap.dgpu_vram_total_mib = parts[4].parse().unwrap_or(0.0);
                }
            }
        }
    }
    let (rss, hwm, pss) = read_proc_mem_mb();
    snap.proc_rss_mb = rss;
    snap.proc_hwm_mb = hwm;
    snap.proc_pss_mb = pss;
    snap
}
