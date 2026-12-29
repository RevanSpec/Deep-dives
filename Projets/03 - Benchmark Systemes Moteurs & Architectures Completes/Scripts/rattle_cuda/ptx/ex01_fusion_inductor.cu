#include <cuda_fp16.h>

// Kernel generique 1 passe fusionnee (supporte D pair et D impair) :
// RMSNorm -> RoPE -> SiLU -> SwiGLU -> Residual -> Clamp[-25,25] -> Output RMSNorm
extern "C" __global__ void ex01_fused_f32(
    const float* __restrict__ x,
    const float* __restrict__ u,
    const float* __restrict__ r,
    const float* __restrict__ gamma,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ y,
    int seq_len,
    int d_val
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    int half_d = d_val / 2;
    size_t base = (size_t)row * (size_t)d_val;

    float x0_reg[9];
    float x1_reg[9];
    float local_ss = 0.0f;

    if ((d_val & 1) == 0) {
        const float2* x2 = reinterpret_cast<const float2*>(x + base);
        const float2* u2 = reinterpret_cast<const float2*>(u + base);
        const float2* r2 = reinterpret_cast<const float2*>(r + base);
        const float2* g2 = reinterpret_cast<const float2*>(gamma);
        float2* y2 = reinterpret_cast<float2*>(y + base);

        int j = 0;
        #pragma unroll
        for (int k = tx; k < half_d; k += 256, ++j) {
            float2 v = x2[k];
            x0_reg[j] = v.x;
            x1_reg[j] = v.y;
            local_ss += v.x * v.x + v.y * v.y;
        }
        ssum[tx] = local_ss;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tx < stride) ssum[tx] += ssum[tx + stride];
            __syncthreads();
        }
        float inv_rms1 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);
        int pos = row % seq_len;
        size_t rope_base = (size_t)pos * (size_t)half_d;

        float c0_reg[9];
        float c1_reg[9];
        float local_ss2 = 0.0f;
        j = 0;
        #pragma unroll
        for (int k = tx; k < half_d; k += 256, ++j) {
            float2 gv = g2[k];
            float nx0 = x0_reg[j] * inv_rms1 * gv.x;
            float nx1 = x1_reg[j] * inv_rms1 * gv.y;
            float cs = cos_tab[rope_base + k];
            float sn = sin_tab[rope_base + k];
            float p0 = nx0 * cs - nx1 * sn;
            float p1 = nx0 * sn + nx1 * cs;
            float s0 = p0 / (1.0f + expf(-p0));
            float s1 = p1 / (1.0f + expf(-p1));
            float2 uv = u2[k];
            float2 rv = r2[k];
            float c0 = fminf(fmaxf(s0 * uv.x + rv.x, -25.0f), 25.0f);
            float c1 = fminf(fmaxf(s1 * uv.y + rv.y, -25.0f), 25.0f);
            c0_reg[j] = c0;
            c1_reg[j] = c1;
            local_ss2 += c0 * c0 + c1 * c1;
        }
        ssum[tx] = local_ss2;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tx < stride) ssum[tx] += ssum[tx + stride];
            __syncthreads();
        }
        float inv_rms2 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);
        j = 0;
        #pragma unroll
        for (int k = tx; k < half_d; k += 256, ++j) {
            y2[k] = make_float2(c0_reg[j] * inv_rms2, c1_reg[j] * inv_rms2);
        }
        return;
    }

    int j = 0;
    for (int k = tx; k < half_d; k += 256, ++j) {
        int d0 = k * 2;
        float v0 = x[base + d0];
        float v1 = x[base + d0 + 1];
        x0_reg[j] = v0;
        x1_reg[j] = v1;
        local_ss += v0 * v0 + v1 * v1;
    }
    float xt = 0.0f;
    if ((d_val & 1) && tx == 0) {
        xt = x[base + d_val - 1];
        local_ss += xt * xt;
    }

    ssum[tx] = local_ss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) ssum[tx] += ssum[tx + stride];
        __syncthreads();
    }
    float inv_rms1 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);

    int pos = row % seq_len;
    size_t rope_base = (size_t)pos * (size_t)half_d;

    float c0_reg[9];
    float c1_reg[9];
    float local_ss2 = 0.0f;
    j = 0;
    for (int k = tx; k < half_d; k += 256, ++j) {
        int d0 = k * 2;
        float nx0 = x0_reg[j] * inv_rms1 * gamma[d0];
        float nx1 = x1_reg[j] * inv_rms1 * gamma[d0 + 1];
        float cs = cos_tab[rope_base + k];
        float sn = sin_tab[rope_base + k];
        float p0 = nx0 * cs - nx1 * sn;
        float p1 = nx0 * sn + nx1 * cs;
        float s0 = p0 / (1.0f + expf(-p0));
        float s1 = p1 / (1.0f + expf(-p1));
        float z0 = s0 * u[base + d0] + r[base + d0];
        float z1 = s1 * u[base + d0 + 1] + r[base + d0 + 1];
        float c0 = fminf(fmaxf(z0, -25.0f), 25.0f);
        float c1 = fminf(fmaxf(z1, -25.0f), 25.0f);
        c0_reg[j] = c0;
        c1_reg[j] = c1;
        local_ss2 += c0 * c0 + c1 * c1;
    }
    float ct = 0.0f;
    if ((d_val & 1) && tx == 0) {
        int last = d_val - 1;
        float pt = xt * inv_rms1 * gamma[last];
        float st = pt / (1.0f + expf(-pt));
        float zt = st * u[base + last] + r[base + last];
        ct = fminf(fmaxf(zt, -25.0f), 25.0f);
        local_ss2 += ct * ct;
    }

    ssum[tx] = local_ss2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) ssum[tx] += ssum[tx + stride];
        __syncthreads();
    }
    float inv_rms2 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);

    j = 0;
    for (int k = tx; k < half_d; k += 256, ++j) {
        int d0 = k * 2;
        y[base + d0] = c0_reg[j] * inv_rms2;
        y[base + d0 + 1] = c1_reg[j] * inv_rms2;
    }
    if ((d_val & 1) && tx == 0) {
        y[base + d_val - 1] = ct * inv_rms2;
    }
}

extern "C" __global__ void ex01_fused_f16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ u,
    const unsigned short* __restrict__ r,
    const unsigned short* __restrict__ gamma,
    const unsigned short* __restrict__ cos_tab,
    const unsigned short* __restrict__ sin_tab,
    unsigned short* __restrict__ y,
    int seq_len,
    int d_val
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    int half_d = d_val / 2;
    size_t base = (size_t)row * (size_t)d_val;

    float x0_reg[8];
    float x1_reg[8];
    float local_ss = 0.0f;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256;
        int d0 = k * 2;
        float v0 = __half2float(__ushort_as_half(x[base + d0]));
        float v1 = __half2float(__ushort_as_half(x[base + d0 + 1]));
        x0_reg[j] = v0;
        x1_reg[j] = v1;
        local_ss += v0 * v0 + v1 * v1;
    }

    ssum[tx] = local_ss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) ssum[tx] += ssum[tx + stride];
        __syncthreads();
    }
    float inv_rms1 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);

    int pos = row % seq_len;
    size_t rope_base = (size_t)pos * (size_t)half_d;

    float c0_reg[8];
    float c1_reg[8];
    float local_ss2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256;
        int d0 = k * 2;
        float nx0 = x0_reg[j] * inv_rms1 * __half2float(__ushort_as_half(gamma[d0]));
        float nx1 = x1_reg[j] * inv_rms1 * __half2float(__ushort_as_half(gamma[d0 + 1]));
        float cs = __half2float(__ushort_as_half(cos_tab[rope_base + k]));
        float sn = __half2float(__ushort_as_half(sin_tab[rope_base + k]));
        float p0 = nx0 * cs - nx1 * sn;
        float p1 = nx0 * sn + nx1 * cs;
        float s0 = p0 / (1.0f + expf(-p0));
        float s1 = p1 / (1.0f + expf(-p1));
        float u0 = __half2float(__ushort_as_half(u[base + d0]));
        float u1 = __half2float(__ushort_as_half(u[base + d0 + 1]));
        float r0 = __half2float(__ushort_as_half(r[base + d0]));
        float r1 = __half2float(__ushort_as_half(r[base + d0 + 1]));
        float c0 = fminf(fmaxf(s0 * u0 + r0, -25.0f), 25.0f);
        float c1 = fminf(fmaxf(s1 * u1 + r1, -25.0f), 25.0f);
        c0_reg[j] = c0;
        c1_reg[j] = c1;
        local_ss2 += c0 * c0 + c1 * c1;
    }

    ssum[tx] = local_ss2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) ssum[tx] += ssum[tx + stride];
        __syncthreads();
    }
    float inv_rms2 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256;
        int d0 = k * 2;
        y[base + d0] = __half_as_ushort(__float2half(c0_reg[j] * inv_rms2));
        y[base + d0 + 1] = __half_as_ushort(__float2half(c1_reg[j] * inv_rms2));
    }
}
