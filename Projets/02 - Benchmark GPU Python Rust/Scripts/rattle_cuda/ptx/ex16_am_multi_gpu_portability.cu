extern "C" __global__ void blur_h(const float* __restrict__ src, float* __restrict__ dst, int w, int h) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;
    int row = r * w;
    int cm2 = max(c - 2, 0);
    int cm1 = max(c - 1, 0);
    int cp1 = min(c + 1, w - 1);
    int cp2 = min(c + 2, w - 1);
    dst[row + c] = 0.0625f * src[row + cm2]
        + 0.25f * src[row + cm1]
        + 0.375f * src[row + c]
        + 0.25f * src[row + cp1]
        + 0.0625f * src[row + cp2];
}

extern "C" __global__ void blur_v(const float* __restrict__ src, float* __restrict__ dst, int w, int h) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;
    int rm2 = max(r - 2, 0) * w;
    int rm1 = max(r - 1, 0) * w;
    int rc = r * w;
    int rp1 = min(r + 1, h - 1) * w;
    int rp2 = min(r + 2, h - 1) * w;
    dst[rc + c] = 0.0625f * src[rm2 + c]
        + 0.25f * src[rm1 + c]
        + 0.375f * src[rc + c]
        + 0.25f * src[rp1 + c]
        + 0.0625f * src[rp2 + c];
}

extern "C" __global__ void aces_gamma(const float* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = src[i];
    float m = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    m = fminf(fmaxf(m, 0.0f), 1.0f);
    dst[i] = powf(m, 0.45454545f);
}
