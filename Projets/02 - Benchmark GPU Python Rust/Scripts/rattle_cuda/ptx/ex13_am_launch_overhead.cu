extern "C" __global__ void micro_fma_step(
    const float* __restrict__ b,
    const float* __restrict__ x,
    const float* __restrict__ a,
    float* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = b[i] + x[i] * a[i];
    }
}
