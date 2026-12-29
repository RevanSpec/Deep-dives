extern "C" __global__ void stream_compute_16sin(
    const float* __restrict__ inp,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = inp[i];
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        v = v * 0.92f + 0.08f * sinf(v * 1.5f + 0.3f);
    }
    out[i] = v;
}
