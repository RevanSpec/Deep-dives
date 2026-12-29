extern "C" __global__ void layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ h,
    float* __restrict__ h_col0,
    unsigned char* __restrict__ active_mask,
    int d_val
) {
    __shared__ float sbuf[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * (size_t)d_val;

    float v0 = x[base + tx];
    float v1 = x[base + tx + 256];
    sbuf[tx] = v0 + v1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) sbuf[tx] += sbuf[tx + s];
        __syncthreads();
    }
    float mean = sbuf[0] / (float)d_val;
    __syncthreads();

    float d0 = v0 - mean;
    float d1 = v1 - mean;
    sbuf[tx] = d0 * d0 + d1 * d1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) sbuf[tx] += sbuf[tx + s];
        __syncthreads();
    }
    float inv_std = rsqrtf(sbuf[0] / (float)d_val + 1.0e-5f);

    float o0 = d0 * inv_std * gamma[tx] + beta[tx];
    float o1 = d1 * inv_std * gamma[tx + 256] + beta[tx + 256];
    h[base + tx] = o0;
    h[base + tx + 256] = o1;
    __syncthreads();
    if (tx == 0) {
        float c0 = h[base];
        float c1 = h[base + 1];
        h_col0[row] = c0;
        active_mask[row] = (c0 + c1 > 0.0f) ? 1 : 0;
    }
}

extern "C" __global__ void gather_rows_f32(
    const float* __restrict__ h,
    const int* __restrict__ idx,
    float* __restrict__ h_act,
    int d_val
) {
    int k = blockIdx.x;
    int tx = threadIdx.x;
    int src_row = idx[k];
    size_t sbase = (size_t)src_row * (size_t)d_val;
    size_t dbase = (size_t)k * (size_t)d_val;
    h_act[dbase + tx] = h[sbase + tx];
    h_act[dbase + tx + 256] = h[sbase + tx + 256];
}

extern "C" __global__ void swiglu_elem_f32(
    const float* __restrict__ g,
    const float* __restrict__ u,
    float* __restrict__ out,
    int n_elems
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        float gv = g[i];
        out[i] = (gv / (1.0f + expf(-gv))) * u[i];
    }
}

extern "C" __global__ void scatter_add_rows_f32(
    float* __restrict__ out,
    const int* __restrict__ idx,
    const float* __restrict__ ff,
    int d_val
) {
    int k = blockIdx.x;
    int tx = threadIdx.x;
    int dst_row = idx[k];
    size_t dbase = (size_t)dst_row * (size_t)d_val;
    size_t sbase = (size_t)k * (size_t)d_val;
    out[dbase + tx] += ff[sbase + tx];
    out[dbase + tx + 256] += ff[sbase + tx + 256];
}
