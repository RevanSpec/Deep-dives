extern "C" __global__ void fused_ex01(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    float* __restrict__ y,
    int n
) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float z = 1.75f * a[i] - 0.65f * b[i] + c[i];
        float s = z / (1.0f + expf(-z));
        y[i] = s * s + 0.125f * z;
    }
}
