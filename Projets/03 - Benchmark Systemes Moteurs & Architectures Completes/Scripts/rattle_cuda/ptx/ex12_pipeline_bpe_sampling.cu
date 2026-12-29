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
