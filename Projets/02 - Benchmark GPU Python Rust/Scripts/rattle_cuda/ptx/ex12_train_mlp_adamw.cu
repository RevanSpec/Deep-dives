extern "C" __global__ void bias_relu_fwd(float* __restrict__ h, const float* __restrict__ b, int batch, int hid) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hid;
    if (idx >= total) return;
    int col = idx % hid;
    float v = h[idx] + b[col];
    h[idx] = (v > 0.0f) ? v : 0.0f;
}

// 1 bloc de 256 threads par sample (OUT = 512 -> 2 elements/thread)
extern "C" __global__ void bias_softmax_ce_bwd(
    const float* __restrict__ logits,
    const float* __restrict__ b2,
    const unsigned int* __restrict__ targets,
    float* __restrict__ dlogits,
    float* __restrict__ losses,
    int batch
) {
    __shared__ float sbuf[256];
    int r = blockIdx.x;
    if (r >= batch) return;
    int tx = threadIdx.x;
    int base = r * 512;

    float v0 = logits[base + tx] + b2[tx];
    float v1 = logits[base + tx + 256] + b2[tx + 256];
    sbuf[tx] = fmaxf(v0, v1);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) sbuf[tx] = fmaxf(sbuf[tx], sbuf[tx + s]);
        __syncthreads();
    }
    float max_v = sbuf[0];
    __syncthreads();

    float e0 = expf(v0 - max_v);
    float e1 = expf(v1 - max_v);
    sbuf[tx] = e0 + e1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) sbuf[tx] += sbuf[tx + s];
        __syncthreads();
    }
    float expsum = sbuf[0];
    __syncthreads();
    float inv_sum = 1.0f / expsum;
    float inv_b = 1.0f / (float)batch;
    unsigned int tgt = targets[r];

    float p0 = e0 * inv_sum;
    float p1 = e1 * inv_sum;
    dlogits[base + tx] = (p0 - ((unsigned int)tx == tgt ? 1.0f : 0.0f)) * inv_b;
    dlogits[base + tx + 256] = (p1 - ((unsigned int)(tx + 256) == tgt ? 1.0f : 0.0f)) * inv_b;

    if ((unsigned int)tx == tgt) {
        losses[r] = -(v0 - max_v - logf(expsum));
    } else if ((unsigned int)(tx + 256) == tgt) {
        losses[r] = -(v1 - max_v - logf(expsum));
    }
}

extern "C" __global__ void relu_bwd(const float* __restrict__ h, float* __restrict__ dh, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && h[i] <= 0.0f) {
        dh[i] = 0.0f;
    }
}

extern "C" __global__ void col_sum(const float* __restrict__ mat, float* __restrict__ out, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += mat[r * cols + c];
    }
    out[c] = acc;
}

extern "C" __global__ void adamw_step(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float decay,
    float inv_bc1,
    float inv_bc2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi * inv_bc1;
    float v_hat = vi * inv_bc2;
    p[i] = p[i] * decay - lr * m_hat / (sqrtf(v_hat) + eps);
}
