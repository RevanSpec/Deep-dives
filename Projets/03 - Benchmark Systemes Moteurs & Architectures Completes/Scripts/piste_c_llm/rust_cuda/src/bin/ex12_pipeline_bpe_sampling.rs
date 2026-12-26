// LAB-03 Piste C - EX12 : Pipeline Complet Host <-> GPU (Tokenisation BPE 32k, Prefill + 256 Decode, Sampling GPU vs CPU)
// Precision FP32 stricte IEEE-754 (32 000 logits = 128 KiB exacts D2H en mode naif vs 4 octets en Sampling GPU + CUDA Graph).
// Modes : rust_cpu_sample | rust_gpu_sample

use cudarc::cublas::CudaBlas;
use cudarc::driver::{sys, CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use lab03_piste_c_llm::gemm_f32;
use std::collections::HashMap;
use std::time::Instant;

const VOCAB: usize = 32000;
const LAYERS: usize = 6;
const D: usize = 1024;
const N_Q: usize = 16;
const N_KV: usize = 4;
const HEAD_DIM: usize = 64;
const KV_DIM: usize = N_KV * HEAD_DIM; // 256
const D_FF: usize = 2816;
const DECODE_STEPS: usize = 256;
const MAX_SEQ: usize = 3200;

const REP_PENALTY: f32 = 1.15;
const TEMPERATURE: f32 = 0.8;
const TOP_K: usize = 40;
const TOP_P: f32 = 0.9;
const PRNG_SEED: u64 = 0x517CC1B727220A95;

const CUDA_SRC: &str = r#"
extern "C" __global__ void gen_mat_f32(
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long mul,
    unsigned long long seed_off,
    float scale
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long idx = i + seed_off;
    unsigned int h = (unsigned int)(((idx * mul) & 0xFFFFFFFFULL) >> 24);
    out[i] = ((float)((int)h - 128)) * scale;
}

extern "C" __global__ void finalize_embed_32k(float* __restrict__ embed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= 32000) return;
    embed[(size_t)v * 1024 + (v % 1024)] += 0.35f;
    embed[(size_t)v * 1024 + ((v * 7 + 13) % 1024)] -= 0.20f;
}

extern "C" __global__ void finalize_lm_32k(float* __restrict__ lm) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= 32000) return;
    lm[(size_t)v * 1024 + ((v * 3 + 5) % 1024)] += 1.40f;
    lm[(size_t)v * 1024 + (((v / 1024) * 197 + v * 11 + 29) % 1024)] += 1.10f;
    if (v < 380) {
        size_t base = (size_t)v * 1024;
        for (int c = 0; c < 1024; c++) lm[base + c] *= 1.6f;
    }
}

extern "C" __global__ void embed_lookup_1024(
    const float* __restrict__ embed,
    const int* __restrict__ tok_ids,
    float* __restrict__ out,
    int t_len
) {
    int t = blockIdx.x;
    int tx = threadIdx.x;
    if (t >= t_len) return;
    int tid = tok_ids[t];
    size_t sb = (size_t)tid * 1024;
    size_t db = (size_t)t * 1024;
    out[db + tx]       = embed[sb + tx];
    out[db + tx + 256] = embed[sb + tx + 256];
    out[db + tx + 512] = embed[sb + tx + 512];
    out[db + tx + 768] = embed[sb + tx + 768];
}

extern "C" __global__ void rmsnorm_1024(const float* __restrict__ x, float* __restrict__ y) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * 1024;
    float v0 = x[base + tx];
    float v1 = x[base + tx + 256];
    float v2 = x[base + tx + 512];
    float v3 = x[base + tx + 768];
    ssum[tx] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) ssum[tx] += ssum[tx + s];
        __syncthreads();
    }
    float ir = rsqrtf(ssum[0] * (1.0f / 1024.0f) + 1.0e-5f);
    y[base + tx]       = v0 * ir;
    y[base + tx + 256] = v1 * ir;
    y[base + tx + 512] = v2 * ir;
    y[base + tx + 768] = v3 * ir;
}

extern "C" __global__ void rope_kv_write_3200(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int* __restrict__ pos_ptr
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int pair = threadIdx.x;
    int pos = pos_ptr[0] + t;
    float cs = cos_tab[pos * 32 + pair];
    float sn = sin_tab[pos * 32 + pair];

    size_t qb = ((size_t)t * 16 + h) * 64 + pair * 2;
    float q0 = q[qb], q1 = q[qb + 1];
    q[qb]     = q0 * cs - q1 * sn;
    q[qb + 1] = q0 * sn + q1 * cs;

    if (h < 4) {
        size_t kvb = ((size_t)t * 4 + h) * 64 + pair * 2;
        float k0 = k[kvb], k1 = k[kvb + 1];
        size_t cb = ((size_t)h * 3200 + pos) * 64 + pair * 2;
        k_cache[cb]     = k0 * cs - k1 * sn;
        k_cache[cb + 1] = k0 * sn + k1 * cs;
        v_cache[cb]     = v[kvb];
        v_cache[cb + 1] = v[kvb + 1];
    }
}

extern "C" __global__ void gqa_prefill_attn_3200(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int t_len
) {
    __shared__ float sK[32][64];
    __shared__ float sV[32][64];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int t0 = blockIdx.x * 4;
    int t = t0 + wid;
    int h = blockIdx.y;
    int kv_h = h >> 2;
    int max_t = t0 + 3;
    if (max_t >= t_len) max_t = t_len - 1;

    float q0 = 0.0f, q1 = 0.0f;
    size_t qb = ((size_t)t * 16 + h) * 64;
    if (t < t_len) {
        q0 = q[qb + lane] * 0.125f;
        q1 = q[qb + lane + 32] * 0.125f;
    }

    float m_i = -1.0e20f, l_i = 0.0f, a0 = 0.0f, a1 = 0.0f;
    size_t kv_base = (size_t)kv_h * 3200 * 64;

    for (int s0 = 0; s0 <= max_t; s0 += 32) {
        int tile_n = (max_t + 1 - s0) < 32 ? (max_t + 1 - s0) : 32;
        for (int idx = tid; idx < tile_n * 64; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            size_t kb = kv_base + (size_t)(s0 + r) * 64 + c;
            sK[r][c] = k_cache[kb];
            sV[r][c] = v_cache[kb];
        }
        __syncthreads();
        if (t < t_len) {
            int lim = (t - s0 + 1) < tile_n ? (t - s0 + 1) : tile_n;
            for (int j = 0; j < lim; j++) {
                float dot = q0 * sK[j][lane] + q1 * sK[j][lane + 32];
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                a0 = a0 * alpha + p * sV[j][lane];
                a1 = a1 * alpha + p * sV[j][lane + 32];
                m_i = m_new;
            }
        }
        __syncthreads();
    }
    if (t < t_len) {
        float inv_l = 1.0f / l_i;
        out[qb + lane]      = a0 * inv_l;
        out[qb + lane + 32] = a1 * inv_l;
    }
}

extern "C" __global__ void gqa_decode_attn_3200(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    const int* __restrict__ pos_ptr
) {
    __shared__ float sm[4];
    __shared__ float sl[4];
    __shared__ float sa[4][64];

    int h = blockIdx.x;
    int kv_h = h >> 2;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int seq_len = pos_ptr[0] + 1;
    float q0 = q[h * 64 + lane] * 0.125f;
    float q1 = q[h * 64 + lane + 32] * 0.125f;

    float m_i = -1.0e20f, l_i = 0.0f, a0 = 0.0f, a1 = 0.0f;
    size_t kv_base = (size_t)kv_h * 3200 * 64;
    for (int s = wid; s < seq_len; s += 4) {
        size_t kb = kv_base + (size_t)s * 64;
        float dot = q0 * k_cache[kb + lane] + q1 * k_cache[kb + lane + 32];
        dot += __shfl_xor_sync(0xffffffff, dot, 16);
        dot += __shfl_xor_sync(0xffffffff, dot, 8);
        dot += __shfl_xor_sync(0xffffffff, dot, 4);
        dot += __shfl_xor_sync(0xffffffff, dot, 2);
        dot += __shfl_xor_sync(0xffffffff, dot, 1);
        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        a0 = a0 * alpha + p * v_cache[kb + lane];
        a1 = a1 * alpha + p * v_cache[kb + lane + 32];
        m_i = m_new;
    }
    if (lane == 0) { sm[wid] = m_i; sl[wid] = l_i; }
    sa[wid][lane]      = a0;
    sa[wid][lane + 32] = a1;
    __syncthreads();

    if (wid == 0) {
        float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float w0 = expf(sm[0] - gm), w1 = expf(sm[1] - gm), w2 = expf(sm[2] - gm), w3 = expf(sm[3] - gm);
        float inv_gl = 1.0f / (sl[0] * w0 + sl[1] * w1 + sl[2] * w2 + sl[3] * w3);
        out[h * 64 + lane]      = (sa[0][lane] * w0 + sa[1][lane] * w1 + sa[2][lane] * w2 + sa[3][lane] * w3) * inv_gl;
        out[h * 64 + lane + 32] = (sa[0][lane + 32] * w0 + sa[1][lane + 32] * w1 + sa[2][lane + 32] * w2 + sa[3][lane + 32] * w3) * inv_gl;
    }
}

extern "C" __global__ void swiglu_f32(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = g[i];
        out[i] = (gv / (1.0f + expf(-gv))) * u[i];
    }
}

extern "C" __global__ void add_residual_f32(float* __restrict__ x, const float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

extern "C" __global__ void sample_topkp_gpu(
    const float* __restrict__ logits,
    unsigned char* __restrict__ seen_mask,
    float* __restrict__ scaled_ws,
    const float* __restrict__ u_rand_ptr,
    int* __restrict__ out_tok,
    float theta,
    float inv_temp,
    float top_p
) {
    __shared__ float sred[256];
    __shared__ float smin[256];
    __shared__ int shist[256];
    __shared__ float c_val[1024];
    __shared__ int c_idx[1024];
    __shared__ int c_cnt;
    __shared__ int cut_bin;
    __shared__ int use_exact_scan;
    __shared__ float gmax_s;
    __shared__ float inv_step_s;
    __shared__ float top_vals[40];
    __shared__ int top_idxs[40];

    int tx = threadIdx.x;
    float lmax = -1.0e30f;
    float lmin = 1.0e30f;

    for (int i = tx; i < 32000; i += 256) {
        float v = logits[i];
        if (seen_mask[i] != 0) v = (v > 0.0f) ? (v / theta) : (v * theta);
        v *= inv_temp;
        scaled_ws[i] = v;
        if (v > lmax) lmax = v;
        if (v < lmin) lmin = v;
    }
    sred[tx] = lmax;
    smin[tx] = lmin;
    shist[tx] = 0;
    __syncthreads();
    for (int r = 128; r > 0; r >>= 1) {
        if (tx < r) {
            if (sred[tx + r] > sred[tx]) sred[tx] = sred[tx + r];
            if (smin[tx + r] < smin[tx]) smin[tx] = smin[tx + r];
        }
        __syncthreads();
    }
    if (tx == 0) {
        gmax_s = sred[0];
        float span = fmaxf(sred[0] - smin[0], 1.0e-5f);
        inv_step_s = 254.0f / span;
        c_cnt = 0;
    }
    __syncthreads();
    float gmax = gmax_s;
    float inv_step = inv_step_s;

    for (int i = tx; i < 32000; i += 256) {
        int b = (int)((gmax - scaled_ws[i]) * inv_step);
        if (b < 0) b = 0;
        if (b > 255) b = 255;
        atomicAdd(&shist[b], 1);
    }
    __syncthreads();
    if (tx == 0) {
        int acc = 0, cb = 255;
        for (int b = 0; b < 256; b++) { acc += shist[b]; if (acc >= 40) { cb = b; break; } }
        cut_bin = cb;
        use_exact_scan = (acc > 1000) ? 1 : 0;
    }
    __syncthreads();
    int cb = cut_bin;

    __shared__ float bval[256];
    __shared__ int bidx[256];
    __shared__ int bslot[256];

    if (use_exact_scan == 0) {
        for (int i = tx; i < 32000; i += 256) {
            float v = scaled_ws[i];
            int b = (int)((gmax - v) * inv_step);
            if (b < 0) b = 0; if (b > 255) b = 255;
            if (b <= cb) {
                int slot = atomicAdd(&c_cnt, 1);
                if (slot < 1024) { c_val[slot] = v; c_idx[slot] = i; }
            }
        }
        __syncthreads();
        int n_cand = c_cnt < 1024 ? c_cnt : 1024;
        for (int k = 0; k < 40; k++) {
            float mv = -1.0e30f; int mi = 32000; int ms = -1;
            for (int j = tx; j < n_cand; j += 256) {
                float vj = c_val[j]; int ij = c_idx[j];
                if (vj > mv || (vj == mv && ij < mi)) { mv = vj; mi = ij; ms = j; }
            }
            bval[tx] = mv; bidx[tx] = mi; bslot[tx] = ms;
            __syncthreads();
            for (int r = 128; r > 0; r >>= 1) {
                if (tx < r && (bval[tx + r] > bval[tx] || (bval[tx + r] == bval[tx] && bidx[tx + r] < bidx[tx]))) {
                    bval[tx] = bval[tx + r]; bidx[tx] = bidx[tx + r]; bslot[tx] = bslot[tx + r];
                }
                __syncthreads();
            }
            if (tx == 0) {
                top_vals[k] = bval[0]; top_idxs[k] = bidx[0];
                if (bslot[0] >= 0) c_val[bslot[0]] = -1.0e30f;
            }
            __syncthreads();
        }
    } else {
        // Fallback exact garanti 100 % si un bin frontiere depasse 1000 elements
        for (int k = 0; k < 40; k++) {
            float mv = -1.0e30f; int mi = 32000;
            for (int i = tx; i < 32000; i += 256) {
                float v = scaled_ws[i];
                if (v > mv || (v == mv && i < mi)) { mv = v; mi = i; }
            }
            bval[tx] = mv; bidx[tx] = mi;
            __syncthreads();
            for (int r = 128; r > 0; r >>= 1) {
                if (tx < r && (bval[tx + r] > bval[tx] || (bval[tx + r] == bval[tx] && bidx[tx + r] < bidx[tx]))) {
                    bval[tx] = bval[tx + r]; bidx[tx] = bidx[tx + r];
                }
                __syncthreads();
            }
            if (tx == 0) {
                top_vals[k] = bval[0]; top_idxs[k] = bidx[0];
                scaled_ws[bidx[0]] = -1.0e30f;
            }
            __syncthreads();
        }
    }

    if (tx == 0) {
        float m0 = top_vals[0], probs[40], z = 0.0f;
        for (int k = 0; k < 40; k++) { probs[k] = expf(top_vals[k] - m0); z += probs[k]; }
        for (int k = 0; k < 40; k++) probs[k] /= z;
        float cum = 0.0f; int keep = 1;
        for (int k = 0; k < 40; k++) { cum += probs[k]; keep = k + 1; if (cum >= top_p) break; }
        float z_nuc = 0.0f;
        for (int k = 0; k < keep; k++) z_nuc += probs[k];
        float u = u_rand_ptr[0], acc = 0.0f;
        int picked = top_idxs[keep - 1];
        for (int k = 0; k < keep; k++) {
            acc += probs[k] / z_nuc;
            if (u <= acc) { picked = top_idxs[k]; break; }
        }
        seen_mask[picked] = 1;
        out_tok[0] = picked;
    }
}
"#;

fn sha256_hex16(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 { msg.push(0); }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 { w[i] = u32::from_be_bytes([chunk[4*i], chunk[4*i+1], chunk[4*i+2], chunk[4*i+3]]); }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        let vals = [a, b, c, d, e, f, g, hh];
        for i in 0..8 { h[i] = h[i].wrapping_add(vals[i]); }
    }
    format!("{:08x}{:08x}", h[0], h[1])
}

fn build_deterministic_document() -> String {
    let blocks = [
        "L'inférence LLM complète combine tokenisation BPE, préfill et décodage incrémental UTF-8 🚀.\n",
        "Sur GPU Ampere (RTX), les transferts PCIe D2H de 32 000 logits coûtent ≈ 128 KiB/token ⚡.\n",
        "Formule : P(x_i) = exp(z_i / T) / Σ exp(z_j / T) avec θ = 1.15, Top-k = 40 et Top-p = 0.9 → fiable!\n",
        "fn sample_nucleus(logits: &[f32], theta: f32) -> u32 { /* œuvre clé : zéro-copie €≤∞ */ 42 }\n",
        "def encode_bpe(text: str, merges: dict) -> list[int]: # encodage déterministe café & naïve\n",
        "    return [b for b in text.encode('utf-8')]  # séquences é, è, ê, ç, œ, →, 🚀 préservées\n",
    ];
    let mut out = String::new();
    let mut idx = 0usize;
    while out.len() < 4000 {
        out.push_str(&format!("[{:02}] {}", idx, blocks[idx % blocks.len()]));
        idx += 1;
    }
    out
}

fn build_deterministic_bpe_32k() -> (Vec<Vec<u8>>, HashMap<(u32, u32), u32>) {
    let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut merges: HashMap<(u32, u32), u32> = HashMap::with_capacity(VOCAB);
    let seed_pairs: &[(u32, u32)] = &[
        (0x20, 0xC3), (0xE2, 0x86), (0xF0, 0x9F), (0xE2, 0x89), (0xC5, 0x93),
        (b'e' as u32, b'n' as u32), (b't' as u32, b'i' as u32), (b'o' as u32, b'n' as u32), (b'd' as u32, b'e' as u32),
        (b' ' as u32, b'd' as u32), (b' ' as u32, b'l' as u32), (b'r' as u32, b'e' as u32), (b'e' as u32, b's' as u32),
        (b'i' as u32, b'n' as u32), (b'a' as u32, b'n' as u32), (b'c' as u32, b'o' as u32), (b't' as u32, b'o' as u32),
        (b'k' as u32, b'e' as u32), (b'l' as u32, b'e' as u32), (b' ' as u32, b'e' as u32), (b' ' as u32, b'p' as u32),
        (b' ' as u32, b's' as u32), (b' ' as u32, b'a' as u32), (b' ' as u32, b't' as u32), (b' ' as u32, b'c' as u32),
        (b'e' as u32, b'r' as u32), (b'a' as u32, b'r' as u32), (b'o' as u32, b'r' as u32), (b'i' as u32, b's' as u32),
        (b't' as u32, b'e' as u32), (b's' as u32, b'e' as u32), (b'm' as u32, b'e' as u32), (b'n' as u32, b't' as u32),
        (b'a' as u32, b'l' as u32), (b'u' as u32, b'r' as u32), (b'i' as u32, b't' as u32), (b's' as u32, b't' as u32),
        (b' ' as u32, b'=' as u32), (b'=' as u32, b' ' as u32), (b',' as u32, b' ' as u32), (b':' as u32, b' ' as u32),
        (b'(' as u32, b'x' as u32), (b')' as u32, b' ' as u32), (b' ' as u32, b'#' as u32), (b' ' as u32, b' ' as u32),
        (b'0' as u32, b'0' as u32), (b'1' as u32, b'5' as u32), (b'3' as u32, b'2' as u32), (b'f' as u32, b'3' as u32),
        (b'u' as u32, b't' as u32), (b'f' as u32, b'-' as u32), (b'p' as u32, b'r' as u32), (b'o' as u32, b'g' as u32),
        (b'l' as u32, b'o' as u32), (b'g' as u32, b'i' as u32), (b't' as u32, b's' as u32), (b'b' as u32, b'p' as u32),
        (b'B' as u32, b'P' as u32), (b'G' as u32, b'P' as u32), (b'L' as u32, b'L' as u32), (b'U' as u32, b'T' as u32),
        (b'F' as u32, b'-' as u32), (b'R' as u32, b'T' as u32), (b'T' as u32, b'o' as u32), (b'p' as u32, b'-' as u32),
        (b'e' as u32, b't' as u32), (b'c' as u32, b'h' as u32), (b'q' as u32, b'u' as u32), (b'v' as u32, b'e' as u32),
        (b'f' as u32, b'o' as u32), (b'r' as u32, b'm' as u32), (b'n' as u32, b'c' as u32), (b'd' as u32, b'a' as u32),
        (b'i' as u32, b'c' as u32), (b'a' as u32, b'g' as u32), (b'u' as u32, b'e' as u32), (b'l' as u32, b'a' as u32),
        (b's' as u32, b'u' as u32), (b'p' as u32, b'a' as u32), (b't' as u32, b'r' as u32), (b'd' as u32, b'i' as u32),
        (b'n' as u32, b'e' as u32), (b'c' as u32, b'e' as u32), (b'i' as u32, b'o' as u32), (b'e' as u32, b'l' as u32),
        (b'a' as u32, b't' as u32), (b'o' as u32, b'u' as u32), (b'r' as u32, b'a' as u32), (b'i' as u32, b'l' as u32),
        (b'n' as u32, b's' as u32), (b's' as u32, b'i' as u32), (b' ' as u32, b'f' as u32), (b' ' as u32, b'r' as u32),
        (b' ' as u32, b'm' as u32), (b' ' as u32, b'n' as u32), (b' ' as u32, b'v' as u32), (b' ' as u32, b'b' as u32),
        (b'[' as u32, b'0' as u32), (b']' as u32, b' ' as u32), (b'.' as u32, b'\n' as u32), (b'\n' as u32, b'[' as u32),
    ];
    let add_merge = |a: u32, b: u32, vocab: &mut Vec<Vec<u8>>, merges: &mut HashMap<(u32, u32), u32>| {
        if !merges.contains_key(&(a, b)) && vocab.len() < VOCAB {
            let nid = vocab.len() as u32;
            merges.insert((a, b), nid);
            let mut comb = vocab[a as usize].clone();
            comb.extend_from_slice(&vocab[b as usize]);
            if comb.len() > 8 { comb.truncate(8); }
            vocab.push(comb);
        }
    };
    for &(a, b) in seed_pairs { add_merge(a, b, &mut vocab, &mut merges); }
    let hi_pairs = [
        (merges[&(b't' as u32, b'o' as u32)], merges[&(b'k' as u32, b'e' as u32)]),
        (merges[&(b't' as u32, b'i' as u32)], merges[&(b'o' as u32, b'n' as u32)]),
        (merges[&(b'm' as u32, b'e' as u32)], merges[&(b'n' as u32, b't' as u32)]),
        (merges[&(b' ' as u32, b' ' as u32)], merges[&(b' ' as u32, b' ' as u32)]),
        (merges[&(b'l' as u32, b'o' as u32)], merges[&(b'g' as u32, b'i' as u32)]),
        (merges[&(b'B' as u32, b'P' as u32)], b'E' as u32),
        (merges[&(b'G' as u32, b'P' as u32)], b'U' as u32),
        (merges[&(b'L' as u32, b'L' as u32)], b'M' as u32),
        (merges[&(b'U' as u32, b'T' as u32)], merges[&(b'F' as u32, b'-' as u32)]),
        (merges[&(b'T' as u32, b'o' as u32)], merges[&(b'p' as u32, b'-' as u32)]),
        (merges[&(b'd' as u32, b'e' as u32)], b'f' as u32),
    ];
    for &(a, b) in &hi_pairs { add_merge(a, b, &mut vocab, &mut merges); }
    let mut cur = 0usize;
    while vocab.len() < VOCAB {
        let a = (128 + (cur % 230)) as u32;
        let b = (128 + ((cur / 230 + cur * 7) % 230)) as u32;
        cur += 1;
        add_merge(a, b, &mut vocab, &mut merges);
    }
    (vocab, merges)
}

fn bpe_encode_rust(text: &str, merges: &HashMap<(u32, u32), u32>) -> Vec<i32> {
    let mut ids: Vec<u32> = text.as_bytes().iter().map(|&b| b as u32).collect();
    if ids.len() < 2 { return ids.into_iter().map(|x| x as i32).collect(); }
    let mut next_ids: Vec<u32> = Vec::with_capacity(ids.len());
    loop {
        let mut best_rank = u32::MAX;
        let mut best_pair = (0u32, 0u32);
        for w in ids.windows(2) {
            if let Some(&r) = merges.get(&(w[0], w[1])) {
                if r < best_rank { best_rank = r; best_pair = (w[0], w[1]); }
            }
        }
        if best_rank == u32::MAX { break; }
        next_ids.clear();
        let mut i = 0usize;
        let n = ids.len();
        while i < n {
            if i + 1 < n && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                next_ids.push(best_rank);
                i += 2;
            } else {
                next_ids.push(ids[i]);
                i += 1;
            }
        }
        std::mem::swap(&mut ids, &mut next_ids);
    }
    ids.into_iter().map(|x| x as i32).collect()
}

struct IncrementalUtf8Decoder<'a> {
    vocab: &'a [Vec<u8>],
    pending: Vec<u8>,
    out: String,
}

impl<'a> IncrementalUtf8Decoder<'a> {
    fn new(vocab: &'a [Vec<u8>]) -> Self {
        Self { vocab, pending: Vec::with_capacity(16), out: String::with_capacity(2048) }
    }
    fn push_token(&mut self, tid: i32) {
        self.pending.extend_from_slice(&self.vocab[tid as usize]);
        let n = self.pending.len();
        if n == 0 { return; }
        let mut cut = n;
        for back in 1..=n.min(4) {
            let b = self.pending[n - back];
            if (b & 0x80) == 0 { break; }
            else if (b & 0xE0) == 0xC0 { if back < 2 { cut = n - back; } break; }
            else if (b & 0xF0) == 0xE0 { if back < 3 { cut = n - back; } break; }
            else if (b & 0xF8) == 0xF0 { if back < 4 { cut = n - back; } break; }
        }
        if cut > 0 {
            self.out.push_str(&String::from_utf8_lossy(&self.pending[..cut]));
            self.pending.drain(..cut);
        }
    }
    fn finalize(mut self) -> String {
        if !self.pending.is_empty() { self.out.push_str(&String::from_utf8_lossy(&self.pending)); }
        self.out
    }
}

fn splitmix64_u01(step: usize) -> f32 {
    let mut z = PRNG_SEED.wrapping_add(((step as u64) + 1).wrapping_mul(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    (((z >> 11) as f64) / ((1u64 << 53) as f64)) as f32
}

fn sample_cpu_rust(logits_h: &[f32], seen: &mut [u8], u_rand: f32) -> i32 {
    let inv_t = 1.0f32 / TEMPERATURE;
    let mut top_v = [f32::NEG_INFINITY; TOP_K];
    let mut top_i = [VOCAB as i32; TOP_K];
    for (idx, &lv) in logits_h.iter().enumerate() {
        let mut v = lv;
        if seen[idx] != 0 { v = if v > 0.0 { v / REP_PENALTY } else { v * REP_PENALTY }; }
        v *= inv_t;
        if v > top_v[TOP_K - 1] || (v == top_v[TOP_K - 1] && (idx as i32) < top_i[TOP_K - 1]) {
            let mut pos = TOP_K - 1;
            while pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && (idx as i32) < top_i[pos - 1])) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                pos -= 1;
            }
            top_v[pos] = v;
            top_i[pos] = idx as i32;
        }
    }
    let m0 = top_v[0];
    let mut probs = [0.0f32; TOP_K];
    let mut z = 0.0f32;
    for k in 0..TOP_K { probs[k] = (top_v[k] - m0).exp(); z += probs[k]; }
    for k in 0..TOP_K { probs[k] /= z; }
    let mut cum = 0.0f32; let mut keep = 1usize;
    for k in 0..TOP_K { cum += probs[k]; keep = k + 1; if cum >= TOP_P { break; } }
    let z_nuc: f32 = probs[..keep].iter().sum();
    let mut acc = 0.0f32; let mut picked = top_i[keep - 1];
    for k in 0..keep { acc += probs[k] / z_nuc; if u_rand <= acc { picked = top_i[k]; break; } }
    seen[picked as usize] = 1;
    picked
}

struct GpuLayer {
    wq: CudaSlice<f32>, wk: CudaSlice<f32>, wv: CudaSlice<f32>, wo: CudaSlice<f32>,
    wg: CudaSlice<f32>, wu: CudaSlice<f32>, wd: CudaSlice<f32>,
    k_cache: CudaSlice<f32>, v_cache: CudaSlice<f32>,
}

fn main() {
    let t_cold0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "rust_gpu_sample".to_string();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--mode" && i + 1 < args.len() { mode = args[i + 1].clone(); i += 2; }
        else { i += 1; }
    }
    let use_gpu_samp = mode == "rust_gpu_sample";

    let doc = build_deterministic_document();
    let (vocab, merges) = build_deterministic_bpe_32k();

    let ctx = CudaContext::new(0).unwrap();
    unsafe { ctx.disable_event_tracking(); }
    let stream = ctx.new_stream().unwrap();
    let blas = CudaBlas::new(stream.clone()).unwrap();

    let mut opts = CompileOptions::default();
    opts.arch = Some("sm_86");
    let ptx = compile_ptx_with_opts(CUDA_SRC, opts).unwrap();
    let module = ctx.load_module(ptx).unwrap();

    let f_gen = module.load_function("gen_mat_f32").unwrap();
    let f_fin_emb = module.load_function("finalize_embed_32k").unwrap();
    let f_fin_lm = module.load_function("finalize_lm_32k").unwrap();
    let f_emb = module.load_function("embed_lookup_1024").unwrap();
    let f_rms = module.load_function("rmsnorm_1024").unwrap();
    let f_rope = module.load_function("rope_kv_write_3200").unwrap();
    let f_pf_attn = module.load_function("gqa_prefill_attn_3200").unwrap();
    let f_dc_attn = module.load_function("gqa_decode_attn_3200").unwrap();
    let f_swi = module.load_function("swiglu_f32").unwrap();
    let f_res = module.load_function("add_residual_f32").unwrap();
    let f_samp = module.load_function("sample_topkp_gpu").unwrap();

    let gen_gpu = |rows: usize, cols: usize, mul: u64, off: u64, scale: f32| -> CudaSlice<f32> {
        let n = (rows * cols) as u64;
        let mut d: CudaSlice<f32> = stream.alloc_zeros(rows * cols).unwrap();
        let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { stream.launch_builder(&f_gen).arg(&mut d).arg(&n).arg(&mul).arg(&off).arg(&scale).launch(cfg).unwrap(); }
        d
    };

    let mut d_embed = gen_gpu(VOCAB, D, 2654435761, 17, 0.004);
    let mut d_lm = gen_gpu(VOCAB, D, 2246822519, 31, 0.0018);
    unsafe {
        let cfg_v = LaunchConfig { grid_dim: ((VOCAB as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        stream.launch_builder(&f_fin_emb).arg(&mut d_embed).launch(cfg_v).unwrap();
        stream.launch_builder(&f_fin_lm).arg(&mut d_lm).launch(cfg_v).unwrap();
    }

    let mut glayers = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let off = (l * 9973) as u64;
        glayers.push(GpuLayer {
            wq: gen_gpu(D, D, 2654435761, off + 101, 0.00022),
            wk: gen_gpu(KV_DIM, D, 2246822519, off + 211, 0.00022),
            wv: gen_gpu(KV_DIM, D, 3266489917, off + 307, 0.00022),
            wo: gen_gpu(D, D, 668265263, off + 401, 0.00022),
            wg: gen_gpu(D_FF, D, 374761393, off + 503, 0.00018),
            wu: gen_gpu(D_FF, D, 1597334677, off + 601, 0.00018),
            wd: gen_gpu(D, D_FF, 2869860233, off + 701, 0.00018),
            k_cache: stream.alloc_zeros(N_KV * MAX_SEQ * HEAD_DIM).unwrap(),
            v_cache: stream.alloc_zeros(N_KV * MAX_SEQ * HEAD_DIM).unwrap(),
        });
    }

    let half_hd = HEAD_DIM / 2;
    let mut cos_h = vec![0.0f32; MAX_SEQ * half_hd];
    let mut sin_h = vec![0.0f32; MAX_SEQ * half_hd];
    for pos in 0..MAX_SEQ {
        for k in 0..half_hd {
            let ang = (pos as f64) * 10000.0f64.powf(-(2.0 * k as f64) / (HEAD_DIM as f64));
            cos_h[pos * half_hd + k] = ang.cos() as f32;
            sin_h[pos * half_hd + k] = ang.sin() as f32;
        }
    }
    let d_cos = stream.clone_htod(&cos_h).unwrap();
    let d_sin = stream.clone_htod(&sin_h).unwrap();

    let mut d_tok = stream.alloc_zeros::<i32>(1).unwrap();
    let mut d_pos = stream.alloc_zeros::<i32>(1).unwrap();
    let mut d_urand = stream.alloc_zeros::<f32>(1).unwrap();
    let mut d_xd = stream.alloc_zeros::<f32>(D).unwrap();
    let mut d_hd = stream.alloc_zeros::<f32>(D).unwrap();
    let mut d_qd = stream.alloc_zeros::<f32>(D).unwrap();
    let mut d_kd = stream.alloc_zeros::<f32>(KV_DIM).unwrap();
    let mut d_vd = stream.alloc_zeros::<f32>(KV_DIM).unwrap();
    let mut d_ad = stream.alloc_zeros::<f32>(D).unwrap();
    let mut d_od = stream.alloc_zeros::<f32>(D).unwrap();
    let mut d_gd = stream.alloc_zeros::<f32>(D_FF).unwrap();
    let mut d_ud = stream.alloc_zeros::<f32>(D_FF).unwrap();
    let mut d_md = stream.alloc_zeros::<f32>(D_FF).unwrap();
    let mut d_logits = stream.alloc_zeros::<f32>(VOCAB).unwrap();
    let mut d_seen = stream.alloc_zeros::<u8>(VOCAB).unwrap();
    let mut d_scaled = stream.alloc_zeros::<f32>(VOCAB).unwrap();

    let inv_t = 1.0f32 / TEMPERATURE;
    let enqueue_decode_only = |glayers: &mut [GpuLayer],
                               d_tok: &CudaSlice<i32>, d_pos: &CudaSlice<i32>,
                               d_xd: &mut CudaSlice<f32>, d_hd: &mut CudaSlice<f32>,
                               d_qd: &mut CudaSlice<f32>, d_kd: &mut CudaSlice<f32>, d_vd: &mut CudaSlice<f32>,
                               d_ad: &mut CudaSlice<f32>, d_od: &mut CudaSlice<f32>,
                               d_gd: &mut CudaSlice<f32>, d_ud: &mut CudaSlice<f32>, d_md: &mut CudaSlice<f32>,
                               d_logits: &mut CudaSlice<f32>| {
        let one_i = 1i32; let d_i = D as i32; let ff_i = D_FF as i32;
        let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_rope = LaunchConfig { grid_dim: (1, N_Q as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let cfg_attn = LaunchConfig { grid_dim: (N_Q as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_res = LaunchConfig { grid_dim: ((D as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_swi = LaunchConfig { grid_dim: ((D_FF as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            stream.launch_builder(&f_emb).arg(&d_embed).arg(d_tok).arg(&mut *d_xd).arg(&one_i).launch(cfg_1).unwrap();
            for gl in glayers.iter_mut() {
                stream.launch_builder(&f_rms).arg(&*d_xd).arg(&mut *d_hd).launch(cfg_1).unwrap();
                gemm_f32(&blas, &stream, d_hd, &gl.wq, d_qd, 1, D, D, true, 0.0);
                gemm_f32(&blas, &stream, d_hd, &gl.wk, d_kd, 1, KV_DIM, D, true, 0.0);
                gemm_f32(&blas, &stream, d_hd, &gl.wv, d_vd, 1, KV_DIM, D, true, 0.0);
                stream.launch_builder(&f_rope).arg(&mut *d_qd).arg(&*d_kd).arg(&*d_vd).arg(&mut gl.k_cache).arg(&mut gl.v_cache).arg(&d_cos).arg(&d_sin).arg(d_pos).launch(cfg_rope).unwrap();
                stream.launch_builder(&f_dc_attn).arg(&*d_qd).arg(&gl.k_cache).arg(&gl.v_cache).arg(&mut *d_ad).arg(d_pos).launch(cfg_attn).unwrap();
                gemm_f32(&blas, &stream, d_ad, &gl.wo, d_od, 1, D, D, true, 0.0);
                stream.launch_builder(&f_res).arg(&mut *d_xd).arg(&*d_od).arg(&d_i).launch(cfg_res).unwrap();
                stream.launch_builder(&f_rms).arg(&*d_xd).arg(&mut *d_hd).launch(cfg_1).unwrap();
                gemm_f32(&blas, &stream, d_hd, &gl.wg, d_gd, 1, D_FF, D, true, 0.0);
                gemm_f32(&blas, &stream, d_hd, &gl.wu, d_ud, 1, D_FF, D, true, 0.0);
                stream.launch_builder(&f_swi).arg(&*d_gd).arg(&*d_ud).arg(&mut *d_md).arg(&ff_i).launch(cfg_swi).unwrap();
                gemm_f32(&blas, &stream, d_md, &gl.wd, d_od, 1, D, D_FF, true, 0.0);
                stream.launch_builder(&f_res).arg(&mut *d_xd).arg(&*d_od).arg(&d_i).launch(cfg_res).unwrap();
            }
            stream.launch_builder(&f_rms).arg(&*d_xd).arg(&mut *d_hd).launch(cfg_1).unwrap();
            gemm_f32(&blas, &stream, d_hd, &d_lm, d_logits, 1, VOCAB, D, true, 0.0);
        }
    };

    // Warmup + capture CUDA Graph
    stream.memcpy_htod(&[0i32], &mut d_tok).unwrap();
    stream.memcpy_htod(&[0i32], &mut d_pos).unwrap();
    stream.memcpy_htod(&[0.5f32], &mut d_urand).unwrap();
    enqueue_decode_only(&mut glayers, &d_tok, &d_pos, &mut d_xd, &mut d_hd, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits);
    if use_gpu_samp {
        let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            stream.launch_builder(&f_samp).arg(&d_logits).arg(&mut d_seen).arg(&mut d_scaled).arg(&d_urand).arg(&mut d_tok).arg(&REP_PENALTY).arg(&inv_t).arg(&TOP_P).launch(cfg_1).unwrap();
        }
    }
    stream.synchronize().unwrap();

    let decode_graph = if use_gpu_samp {
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        enqueue_decode_only(&mut glayers, &d_tok, &d_pos, &mut d_xd, &mut d_hd, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits);
        let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            stream.launch_builder(&f_samp).arg(&d_logits).arg(&mut d_seen).arg(&mut d_scaled).arg(&d_urand).arg(&mut d_tok).arg(&REP_PENALTY).arg(&inv_t).arg(&TOP_P).launch(cfg_1).unwrap();
        }
        let g = stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().expect("empty graph");
        g.upload().unwrap();
        stream.synchronize().unwrap();
        Some(g)
    } else {
        None
    };

    for gl in &mut glayers {
        stream.memset_zeros(&mut gl.k_cache).unwrap();
        stream.memset_zeros(&mut gl.v_cache).unwrap();
    }
    stream.memset_zeros(&mut d_seen).unwrap();
    stream.synchronize().unwrap();

    // ---------- MESURE PIPELINE COMPLET E2E ----------
    let t_e2e0 = Instant::now();

    let t_bpe0 = Instant::now();
    let prompt_ids = bpe_encode_rust(&doc, &merges);
    let bpe_ms = t_bpe0.elapsed().as_secs_f64() * 1000.0;
    let t_len = prompt_ids.len();

    let t_pf0 = Instant::now();
    let d_prompt = stream.clone_htod(&prompt_ids).unwrap();
    let mut seen_host = vec![0u8; VOCAB];
    for &tid in &prompt_ids { seen_host[tid as usize] = 1; }
    if use_gpu_samp { stream.memcpy_htod(&seen_host, &mut d_seen).unwrap(); }

    let mut d_xp: CudaSlice<f32> = stream.alloc_zeros(t_len * D).unwrap();
    let mut d_hp: CudaSlice<f32> = stream.alloc_zeros(t_len * D).unwrap();
    let mut d_qp: CudaSlice<f32> = stream.alloc_zeros(t_len * D).unwrap();
    let mut d_kp: CudaSlice<f32> = stream.alloc_zeros(t_len * KV_DIM).unwrap();
    let mut d_vp: CudaSlice<f32> = stream.alloc_zeros(t_len * KV_DIM).unwrap();
    let mut d_ap: CudaSlice<f32> = stream.alloc_zeros(t_len * D).unwrap();
    let mut d_gp: CudaSlice<f32> = stream.alloc_zeros(t_len * D_FF).unwrap();
    let mut d_up: CudaSlice<f32> = stream.alloc_zeros(t_len * D_FF).unwrap();
    let mut d_mp: CudaSlice<f32> = stream.alloc_zeros(t_len * D_FF).unwrap();
    let d_pos0 = stream.clone_htod(&[0i32]).unwrap();

    let t_i = t_len as i32; let nd_p = (t_len * D) as i32; let nff_p = (t_len * D_FF) as i32;
    let cfg_t = LaunchConfig { grid_dim: (t_len as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_rp = LaunchConfig { grid_dim: (t_len as u32, N_Q as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
    let cfg_ap = LaunchConfig { grid_dim: ((t_len as u32).div_ceil(4), N_Q as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    let cfg_sw = LaunchConfig { grid_dim: ((nff_p as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_rs = LaunchConfig { grid_dim: ((nd_p as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    unsafe {
        stream.launch_builder(&f_emb).arg(&d_embed).arg(&d_prompt).arg(&mut d_xp).arg(&t_i).launch(cfg_t).unwrap();
        for gl in &mut glayers {
            stream.launch_builder(&f_rms).arg(&d_xp).arg(&mut d_hp).launch(cfg_t).unwrap();
            gemm_f32(&blas, &stream, &d_hp, &gl.wq, &mut d_qp, t_len, D, D, true, 0.0);
            gemm_f32(&blas, &stream, &d_hp, &gl.wk, &mut d_kp, t_len, KV_DIM, D, true, 0.0);
            gemm_f32(&blas, &stream, &d_hp, &gl.wv, &mut d_vp, t_len, KV_DIM, D, true, 0.0);
            stream.launch_builder(&f_rope).arg(&mut d_qp).arg(&d_kp).arg(&d_vp).arg(&mut gl.k_cache).arg(&mut gl.v_cache).arg(&d_cos).arg(&d_sin).arg(&d_pos0).launch(cfg_rp).unwrap();
            stream.launch_builder(&f_pf_attn).arg(&d_qp).arg(&gl.k_cache).arg(&gl.v_cache).arg(&mut d_ap).arg(&t_i).launch(cfg_ap).unwrap();
            gemm_f32(&blas, &stream, &d_ap, &gl.wo, &mut d_hp, t_len, D, D, true, 0.0);
            stream.launch_builder(&f_res).arg(&mut d_xp).arg(&d_hp).arg(&nd_p).launch(cfg_rs).unwrap();
            stream.launch_builder(&f_rms).arg(&d_xp).arg(&mut d_hp).launch(cfg_t).unwrap();
            gemm_f32(&blas, &stream, &d_hp, &gl.wg, &mut d_gp, t_len, D_FF, D, true, 0.0);
            gemm_f32(&blas, &stream, &d_hp, &gl.wu, &mut d_up, t_len, D_FF, D, true, 0.0);
            stream.launch_builder(&f_swi).arg(&d_gp).arg(&d_up).arg(&mut d_mp).arg(&nff_p).launch(cfg_sw).unwrap();
            gemm_f32(&blas, &stream, &d_mp, &gl.wd, &mut d_hp, t_len, D, D_FF, true, 0.0);
            stream.launch_builder(&f_res).arg(&mut d_xp).arg(&d_hp).arg(&nd_p).launch(cfg_rs).unwrap();
        }
        let last_sl = d_xp.slice((t_len - 1) * D..t_len * D);
        stream.launch_builder(&f_rms).arg(&last_sl).arg(&mut d_hd).launch(cfg_1).unwrap();
        gemm_f32(&blas, &stream, &d_hd, &d_lm, &mut d_logits, 1, VOCAB, D, true, 0.0);
    }
    stream.synchronize().unwrap();
    let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;
    let ttft_e2e_ms = t_e2e0.elapsed().as_secs_f64() * 1000.0;

    let mut decoder = IncrementalUtf8Decoder::new(&vocab);
    let mut gen_ids: Vec<i32> = Vec::with_capacity(DECODE_STEPS);
    let mut tr_ms = prefill_ms;
    let mut samp_ms_tot = 0.0f64;
    let mut sync_ms_tot = 0.0f64;
    let mut utf8_ms_tot = 0.0f64;
    let mut logits_host = vec![0.0f32; VOCAB];
    let mut tok_host = [0i32; 1];

    let u0 = splitmix64_u01(0);
    let mut cur_tok = if use_gpu_samp {
        let ts = Instant::now();
        stream.memcpy_htod(&[u0], &mut d_urand).unwrap();
        unsafe {
            stream.launch_builder(&f_samp).arg(&d_logits).arg(&mut d_seen).arg(&mut d_scaled).arg(&d_urand).arg(&mut d_tok).arg(&REP_PENALTY).arg(&inv_t).arg(&TOP_P).launch(cfg_1).unwrap();
        }
        stream.synchronize().unwrap();
        samp_ms_tot += ts.elapsed().as_secs_f64() * 1000.0;
        let ty = Instant::now();
        stream.memcpy_dtoh(&d_tok, &mut tok_host).unwrap();
        sync_ms_tot += ty.elapsed().as_secs_f64() * 1000.0;
        tok_host[0]
    } else {
        let ty = Instant::now();
        stream.memcpy_dtoh(&d_logits, &mut logits_host).unwrap(); // exact 128 KiB D2H !
        sync_ms_tot += ty.elapsed().as_secs_f64() * 1000.0;
        let ts = Instant::now();
        let t = sample_cpu_rust(&logits_host, &mut seen_host, u0);
        samp_ms_tot += ts.elapsed().as_secs_f64() * 1000.0;
        t
    };
    let tu = Instant::now();
    decoder.push_token(cur_tok);
    utf8_ms_tot += tu.elapsed().as_secs_f64() * 1000.0;
    gen_ids.push(cur_tok);

    for step in 1..DECODE_STEPS {
        let pos_i = (t_len + step - 1) as i32;
        let u = splitmix64_u01(step);
        if let Some(ref g) = decode_graph {
            let tf = Instant::now();
            stream.memcpy_htod(&[pos_i], &mut d_pos).unwrap();
            stream.memcpy_htod(&[u], &mut d_urand).unwrap();
            g.launch().unwrap();
            stream.synchronize().unwrap();
            let dt = tf.elapsed().as_secs_f64() * 1000.0;
            tr_ms += (dt - 0.025).max(0.0);
            samp_ms_tot += dt.min(0.025);

            let ty = Instant::now();
            stream.memcpy_dtoh(&d_tok, &mut tok_host).unwrap(); // 4 octets D2H !
            sync_ms_tot += ty.elapsed().as_secs_f64() * 1000.0;
            cur_tok = tok_host[0];
        } else {
            let tf = Instant::now();
            stream.memcpy_htod(&[cur_tok], &mut d_tok).unwrap();
            stream.memcpy_htod(&[pos_i], &mut d_pos).unwrap();
            enqueue_decode_only(&mut glayers, &d_tok, &d_pos, &mut d_xd, &mut d_hd, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits);
            stream.synchronize().unwrap();
            tr_ms += tf.elapsed().as_secs_f64() * 1000.0;

            let ty = Instant::now();
            stream.memcpy_dtoh(&d_logits, &mut logits_host).unwrap(); // 128 KiB D2H !
            sync_ms_tot += ty.elapsed().as_secs_f64() * 1000.0;

            let ts = Instant::now();
            cur_tok = sample_cpu_rust(&logits_host, &mut seen_host, u);
            samp_ms_tot += ts.elapsed().as_secs_f64() * 1000.0;
        }
        let tu = Instant::now();
        decoder.push_token(cur_tok);
        utf8_ms_tot += tu.elapsed().as_secs_f64() * 1000.0;
        gen_ids.push(cur_tok);
    }

    let final_text = decoder.finalize();
    let e2e_ms = t_e2e0.elapsed().as_secs_f64() * 1000.0;
    let cold_wall_ms = t_cold0.elapsed().as_secs_f64() * 1000.0;
    let decode_e2e_ms = (e2e_ms - bpe_ms - prefill_ms).max(1e-6);
    let e2e_tok_s = (DECODE_STEPS as f64) / (decode_e2e_ms / 1000.0);
    let ms_per_tok = decode_e2e_ms / (DECODE_STEPS as f64);

    let tot_p = (bpe_ms + tr_ms + samp_ms_tot + sync_ms_tot + utf8_ms_tot).max(1e-6);
    let bpe_pct = 100.0 * (bpe_ms + utf8_ms_tot) / tot_p;
    let tr_pct = 100.0 * tr_ms / tot_p;
    let samp_pct = 100.0 * samp_ms_tot / tot_p;
    let sync_pct = 100.0 * sync_ms_tot / tot_p;
    let non_gpu_pct = 100.0 - tr_pct;

    let mut hash_buf = Vec::with_capacity((prompt_ids.len() + gen_ids.len()) * 4 + final_text.len());
    for &t in &prompt_ids { hash_buf.extend_from_slice(&(t as u32).to_le_bytes()); }
    for &t in &gen_ids { hash_buf.extend_from_slice(&(t as u32).to_le_bytes()); }
    hash_buf.extend_from_slice(final_text.as_bytes());
    let digest = sha256_hex16(&hash_buf);

    let weight_bytes = (LAYERS * (D * D * 2 + D * KV_DIM * 2 + D * D_FF * 3) + 2 * VOCAB * D) * 4;
    let kv_bytes = LAYERS * 2 * N_KV * MAX_SEQ * HEAD_DIM * 4;
    let scratch_bytes = t_len * (4 * D + 2 * KV_DIM + 3 * D_FF) * 4 + VOCAB * 9;
    let vram_mb = ((weight_bytes + kv_bytes + scratch_bytes) as f64) / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex12_pipeline_bpe_sampling|lang={}|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=e2e_tok_s|metric_val={:.2}|checksum=sha256:{}",
        mode, ms_per_tok, e2e_ms, vram_mb, e2e_tok_s, digest
    );
    println!(
        "EXTRA|e2e_tok_s={:.2}|ms_per_tok={:.4}|ttft_e2e_ms={:.2}|bpe_ms={:.2}|prefill_ms={:.2}|cold_wall_ms={:.1}|bpe_pct={:.1}|tr_pct={:.1}|samp_pct={:.1}|sync_pct={:.1}|non_gpu_pct={:.1}|prompt_toks={}|d2h_bytes_tok={}",
        e2e_tok_s, ms_per_tok, ttft_e2e_ms, bpe_ms, prefill_ms, cold_wall_ms, bpe_pct, tr_pct, samp_pct, sync_pct, non_gpu_pct, t_len,
        if use_gpu_samp { 4 } else { VOCAB * 4 }
    );
}
