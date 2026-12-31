// lab06_phase0.cu — Phase 0 V0.3/V0.4 CUDA kernel (sm_86) for RTX A1000 / RTX 3070
// Computes deterministic strided GEMV-like FMA reduction to stress VRAM bandwidth & SM compute.

extern "C" __global__ void phase0_gemv_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int repeats
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row = w + (size_t)r * (size_t)cols;
    float acc = 0.0f;
    for (int rep = 0; rep < repeats; ++rep) {
        float s = 0.0f;
        for (int c = 0; c < cols; ++c) {
            s = fmaf(row[c], x[c], s);
        }
        acc += s;
    }
    y[r] = acc / (float)repeats;
}
