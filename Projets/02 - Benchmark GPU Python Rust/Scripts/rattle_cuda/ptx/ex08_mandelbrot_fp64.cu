extern "C" __global__ void mandelbrot_f32(
    unsigned int* __restrict__ out,
    int w,
    int h,
    float x0,
    float y0,
    float dx,
    float dy,
    unsigned int max_iter
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;

    float cx = x0 + (float)c * dx;
    float cy = y0 + (float)r * dy;
    float zr = 0.0f;
    float zi = 0.0f;
    unsigned int it = 0;
    while (it < max_iter) {
        float zr2 = zr * zr;
        float zi2 = zi * zi;
        if (zr2 + zi2 > 4.0f) break;
        zi = 2.0f * zr * zi + cy;
        zr = zr2 - zi2 + cx;
        ++it;
    }
    out[r * w + c] = it;
}

extern "C" __global__ void mandelbrot_f64(
    unsigned int* __restrict__ out,
    int w,
    int h,
    double x0,
    double y0,
    double dx,
    double dy,
    unsigned int max_iter
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= w || r >= h) return;

    double cx = x0 + (double)c * dx;
    double cy = y0 + (double)r * dy;
    double zr = 0.0;
    double zi = 0.0;
    unsigned int it = 0;
    while (it < max_iter) {
        double zr2 = zr * zr;
        double zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) break;
        zi = 2.0 * zr * zi + cy;
        zr = zr2 - zi2 + cx;
        ++it;
    }
    out[r * w + c] = it;
}
