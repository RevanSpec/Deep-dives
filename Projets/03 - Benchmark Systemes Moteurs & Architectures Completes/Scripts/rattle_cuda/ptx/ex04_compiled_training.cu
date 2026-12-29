// 1 bloc de 256 threads par ligne (D=1024 -> 4 elements/thread)
extern "C" __global__ void rmsnorm_fwd(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ x_norm,
    float* __restrict__ inv_rms_out
) {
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
    float ir = rsqrtf(ssum[0] * (1.0f / 1024.0f) + 1.0e-6f);
    if (tx == 0) inv_rms_out[row] = ir;

    x_norm[base + tx]       = v0 * ir * gamma[tx];
    x_norm[base + tx + 256] = v1 * ir * gamma[tx + 256];
    x_norm[base + tx + 512] = v2 * ir * gamma[tx + 512];
    x_norm[base + tx + 768] = v3 * ir * gamma[tx + 768];
}

extern "C" __global__ void silu_fwd(const float* __restrict__ u, float* __restrict__ a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = u[i];
        a[i] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void residual_add(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] + scale * y[i];
    }
}

extern "C" __global__ void mse_loss_bwd(
    const float* __restrict__ out,
    const float* __restrict__ tgt,
    float* __restrict__ dout,
    float* __restrict__ row_losses,
    int total_elems
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * 1024;
    float inv_n = 1.0f / (float)total_elems;

    float d0 = out[base + tx] - tgt[base + tx];
    float d1 = out[base + tx + 256] - tgt[base + tx + 256];
    float d2 = out[base + tx + 512] - tgt[base + tx + 512];
    float d3 = out[base + tx + 768] - tgt[base + tx + 768];

    dout[base + tx]       = d0 * inv_n;
    dout[base + tx + 256] = d1 * inv_n;
    dout[base + tx + 512] = d2 * inv_n;
    dout[base + tx + 768] = d3 * inv_n;

    ssum[tx] = 0.5f * (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) ssum[tx] += ssum[tx + s];
        __syncthreads();
    }
    if (tx == 0) row_losses[row] = ssum[0] * inv_n;
}

extern "C" __global__ void scale_vec(const float* __restrict__ src, float* __restrict__ dst, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * s;
}

extern "C" __global__ void silu_bwd(const float* __restrict__ u, const float* __restrict__ ga, float* __restrict__ gu, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = u[i];
        float sig = 1.0f / (1.0f + expf(-v));
        float dsilu = sig * (1.0f + v * (1.0f - sig));
        gu[i] = ga[i] * dsilu;
    }
}

// RMSNorm backward dx + skip connection addition (dx_in = gout + dx_rms)
extern "C" __global__ void rmsnorm_bwd_dx(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ inv_rms,
    const float* __restrict__ gnorm,
    const float* __restrict__ gout,
    float* __restrict__ dx_in
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * 1024;
    float ir = inv_rms[row];

    float x0 = x[base + tx],       w0 = gnorm[base + tx]       * gamma[tx];
    float x1 = x[base + tx + 256], w1 = gnorm[base + tx + 256] * gamma[tx + 256];
    float x2 = x[base + tx + 512], w2 = gnorm[base + tx + 512] * gamma[tx + 512];
    float x3 = x[base + tx + 768], w3 = gnorm[base + tx + 768] * gamma[tx + 768];

    ssum[tx] = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) ssum[tx] += ssum[tx + s];
        __syncthreads();
    }
    float coeff = (ssum[0] * (1.0f / 1024.0f)) * ir * ir * ir;

    dx_in[base + tx]       = gout[base + tx]       + ir * w0 - coeff * x0;
    dx_in[base + tx + 256] = gout[base + tx + 256] + ir * w1 - coeff * x1;
    dx_in[base + tx + 512] = gout[base + tx + 512] + ir * w2 - coeff * x2;
    dx_in[base + tx + 768] = gout[base + tx + 768] + ir * w3 - coeff * x3;
}

// dgamma[d] = sum_r gnorm[r, d] * x[r, d] * inv_rms[r] (1 bloc par colonne ou 1 thread par colonne)
extern "C" __global__ void rmsnorm_bwd_dgamma(
    const float* __restrict__ x,
    const float* __restrict__ inv_rms,
    const float* __restrict__ gnorm,
    float* __restrict__ dgamma,
    int m_rows
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= 1024) return;
    float acc = 0.0f;
    for (int r = 0; r < m_rows; ++r) {
        size_t idx = (size_t)r * 1024 + (size_t)col;
        acc += gnorm[idx] * x[idx] * inv_rms[r];
    }
    dgamma[col] = acc;
}

extern "C" __global__ void adamw_step_buf(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ bc_buf,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float decay
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_bc1 = bc_buf[0];
    float inv_bc2 = bc_buf[1];
    float gi = g[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    p[i] = p[i] * decay - lr * m_hat / (sqrtf(v_hat) + eps);
}
