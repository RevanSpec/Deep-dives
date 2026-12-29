#define N_PART 262144
#define N_CELLS 262144
#define CLOTH_N 128
#define N_CLOTH 16384
#define DT 0.002f
#define GRAV -9.81f
#define H 0.048f
#define H2 (H * H)
#define RHO0 1000.0f
#define MASS 0.013824f
#define K_TAIT 14000.0f
#define MU_VISC 1.2f
#define SIGMA_ST 0.03f
#define POLY6_C 1159086600.0f // 315 / (64 * pi * 0.048^9) -> calcule exact en host/const
#define TANK_X 3.072f
#define TANK_Y 2.304f
#define TANK_Z 1.920f
#define CLOTH_X0 1.66f
#define CLOTH_Y0 0.25f
#define CLOTH_Z0 0.16f
#define CLOTH_SPAN 1.60f
#define CLOTH_REST (1.60f / 127.0f)

__device__ __forceinline__ unsigned int expand_bits_6(unsigned int v) {
    v &= 0x3Fu;
    v = (v | (v << 8u)) & 0x00F00Fu;
    v = (v | (v << 4u)) & 0x0C30C3u;
    v = (v | (v << 2u)) & 0x249249u;
    return v;
}
__device__ __forceinline__ unsigned int morton6(int cx, int cy, int cz) {
    return (expand_bits_6((unsigned int)cx) << 2u) | (expand_bits_6((unsigned int)cy) << 1u) | expand_bits_6((unsigned int)cz);
}
__device__ __forceinline__ int clamp_i(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

extern "C" __global__ void hash_and_count(
    const float4* __restrict__ pos,
    unsigned int* __restrict__ pcell,
    unsigned int* __restrict__ cell_cnt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PART) return;
    float4 p = pos[i];
    int cx = clamp_i((int)floorf(p.x / H), 0, 63);
    int cy = clamp_i((int)floorf(p.y / H), 0, 47);
    int cz = clamp_i((int)floorf(p.z / H), 0, 39);
    unsigned int m = morton6(cx, cy, cz);
    pcell[i] = m;
    atomicAdd(&cell_cnt[m], 1u);
}

// Prefix scan 2 niveaux pour 262 144 = 1024 blocs x 256 threads
extern "C" __global__ void scan_262k_p1(
    const unsigned int* __restrict__ in_cnt,
    unsigned int* __restrict__ out_start,
    unsigned int* __restrict__ bsums
) {
    __shared__ unsigned int s[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * 256 + tid;
    s[tid] = in_cnt[gid];
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        unsigned int add = (tid >= off) ? s[tid - off] : 0u;
        __syncthreads();
        s[tid] += add;
        __syncthreads();
    }
    out_start[gid] = (tid == 0) ? 0u : s[tid - 1];
    if (tid == 255) bsums[blockIdx.x] = s[255];
}

extern "C" __global__ void scan_1024_p2(unsigned int* __restrict__ bsums) {
    __shared__ unsigned int s[1024];
    int tid = threadIdx.x;
    s[tid] = bsums[tid];
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        unsigned int add = (tid >= off) ? s[tid - off] : 0u;
        __syncthreads();
        s[tid] += add;
        __syncthreads();
    }
    bsums[tid] = (tid == 0) ? 0u : s[tid - 1];
}

extern "C" __global__ void scan_262k_p3(
    unsigned int* __restrict__ out_start,
    unsigned int* __restrict__ cursor,
    const unsigned int* __restrict__ bsums
) {
    int gid = blockIdx.x * 256 + threadIdx.x;
    unsigned int v = out_start[gid] + bsums[blockIdx.x];
    out_start[gid] = v;
    cursor[gid] = v;
}

extern "C" __global__ void scatter_reorder_soa(
    const float4* __restrict__ pos_in,
    const float4* __restrict__ vel_in,
    const unsigned int* __restrict__ pcell,
    unsigned int* __restrict__ cursor,
    float4* __restrict__ pos_out,
    float4* __restrict__ vel_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PART) return;
    unsigned int m = pcell[i];
    unsigned int dst = atomicAdd(&cursor[m], 1u);
    pos_out[dst] = pos_in[i];
    vel_out[dst] = vel_in[i];
}

extern "C" __global__ void scatter_ids_only(
    const unsigned int* __restrict__ pcell,
    unsigned int* __restrict__ cursor,
    unsigned int* __restrict__ sorted_ids
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PART) return;
    unsigned int m = pcell[i];
    unsigned int dst = atomicAdd(&cursor[m], 1u);
    sorted_ids[dst] = (unsigned int)i;
}

extern "C" __global__ void sph_density_reordered(
    const float4* __restrict__ pos,
    const unsigned int* __restrict__ cstart,
    const unsigned int* __restrict__ ccnt,
    float2* __restrict__ rho_p,
    float poly6_c
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PART) return;
    float4 p = pos[i];
    int cx = clamp_i((int)floorf(p.x / H), 0, 63);
    int cy = clamp_i((int)floorf(p.y / H), 0, 47);
    int cz = clamp_i((int)floorf(p.z / H), 0, 39);
    float rho = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
        int ny = cy + dy; if (ny < 0 || ny >= 48) continue;
        for (int dz = -1; dz <= 1; dz++) {
            int nz = cz + dz; if (nz < 0 || nz >= 40) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = cx + dx; if (nx < 0 || nx >= 64) continue;
                unsigned int m = morton6(nx, ny, nz);
                unsigned int st = cstart[m];
                unsigned int en = st + ccnt[m];
                for (unsigned int j = st; j < en; j++) {
                    float4 q = pos[j];
                    float ddx = p.x - q.x, ddy = p.y - q.y, ddz = p.z - q.z;
                    float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (r2 < H2) {
                        float d = H2 - r2;
                        rho += MASS * poly6_c * d * d * d;
                    }
                }
            }
        }
    }
    float rcl = fmaxf(rho, RHO0 * 0.5f);
    float ratio = fminf(fmaxf(rcl / RHO0, 1.0f), 1.25f);
    float r2 = ratio * ratio;
    float prs = K_TAIT * (r2 * r2 * r2 * ratio - 1.0f);
    rho_p[i] = make_float2(rcl, prs);
}

extern "C" __global__ void sph_density_indirect(
    const float4* __restrict__ pos,
    const unsigned int* __restrict__ cstart,
    const unsigned int* __restrict__ ccnt,
    const unsigned int* __restrict__ sorted_ids,
    float2* __restrict__ rho_p,
    float poly6_c
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PART) return;
    float4 p = pos[i];
    int cx = clamp_i((int)floorf(p.x / H), 0, 63);
    int cy = clamp_i((int)floorf(p.y / H), 0, 47);
    int cz = clamp_i((int)floorf(p.z / H), 0, 39);
    float rho = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
        int ny = cy + dy; if (ny < 0 || ny >= 48) continue;
        for (int dz = -1; dz <= 1; dz++) {
            int nz = cz + dz; if (nz < 0 || nz >= 40) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = cx + dx; if (nx < 0 || nx >= 64) continue;
                unsigned int m = morton6(nx, ny, nz);
                unsigned int st = cstart[m];
                unsigned int en = st + ccnt[m];
                for (unsigned int s = st; s < en; s++) {
                    unsigned int j = sorted_ids[s];
                    float4 q = pos[j];
                    float ddx = p.x - q.x, ddy = p.y - q.y, ddz = p.z - q.z;
                    float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (r2 < H2) {
                        float d = H2 - r2;
                        rho += MASS * poly6_c * d * d * d;
                    }
                }
            }
        }
    }
    float rcl = fmaxf(rho, RHO0 * 0.5f);
    float ratio = fminf(fmaxf(rcl / RHO0, 1.0f), 1.25f);
    float r2 = ratio * ratio;
    float prs = K_TAIT * (r2 * r2 * r2 * ratio - 1.0f);
    rho_p[i] = make_float2(rcl, prs);
}

extern "C" __global__ void sph_forces_and_integrate(
    float4* __restrict__ pos_out,
    float4* __restrict__ vel_out,
    const float4* __restrict__ pos,
    const float4* __restrict__ vel,
    const unsigned int* __restrict__ cstart,
    const unsigned int* __restrict__ ccnt,
    const float2* __restrict__ rho_p,
    const float4* __restrict__ cpos,
    const float4* __restrict__ cvel,
    float spiky_c,
    float visc_c
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PART) return;
    float4 p = pos[i];
    float4 v = vel[i];
    float2 rpi = rho_p[i];
    float rho_i = rpi.x;
    float p_r2_i = rpi.y / (rho_i * rho_i);

    int cx = clamp_i((int)floorf(p.x / H), 0, 63);
    int cy = clamp_i((int)floorf(p.y / H), 0, 47);
    int cz = clamp_i((int)floorf(p.z / H), 0, 39);
    float fx = 0.0f, fy = GRAV, fz = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
        int ny = cy + dy; if (ny < 0 || ny >= 48) continue;
        for (int dz = -1; dz <= 1; dz++) {
            int nz = cz + dz; if (nz < 0 || nz >= 40) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = cx + dx; if (nx < 0 || nx >= 64) continue;
                unsigned int m = morton6(nx, ny, nz);
                unsigned int st = cstart[m];
                unsigned int en = st + ccnt[m];
                for (unsigned int j = st; j < en; j++) {
                    if (j == (unsigned int)i) continue;
                    float4 q = pos[j];
                    float ddx = p.x - q.x, ddy = p.y - q.y, ddz = p.z - q.z;
                    float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (r2 < H2 && r2 > 1e-12f) {
                        float r = sqrtf(r2);
                        float hr = H - r;
                        float2 rpj = rho_p[j];
                        float f_p = -MASS * (p_r2_i + rpj.y / (rpj.x * rpj.x)) * spiky_c * hr * hr / r;
                        fx += ddx * f_p; fy += ddy * f_p; fz += ddz * f_p;
                        float4 vj = vel[j];
                        float f_v = MU_VISC * MASS * visc_c * hr / (rho_i * rpj.x);
                        fx += (vj.x - v.x) * f_v; fy += (vj.y - v.y) * f_v; fz += (vj.z - v.z) * f_v;
                        float f_st = -SIGMA_ST * hr / r;
                        fx += ddx * f_st; fy += ddy * f_st; fz += ddz * f_st;
                    }
                }
            }
        }
    }

    if (fabsf(p.x - CLOTH_X0) < 0.35f && p.y >= CLOTH_Y0 - H && p.y <= CLOTH_Y0 + CLOTH_SPAN + H && p.z >= CLOTH_Z0 - H && p.z <= CLOTH_Z0 + CLOTH_SPAN + H) {
        int cr0 = clamp_i((int)rintf((p.y - CLOTH_Y0) / CLOTH_REST), 0, CLOTH_N - 1);
        int cc0 = clamp_i((int)rintf((p.z - CLOTH_Z0) / CLOTH_REST), 0, CLOTH_N - 1);
        for (int dr = -1; dr <= 1; dr++) {
            int rr = cr0 + dr; if (rr < 0 || rr >= CLOTH_N) continue;
            for (int dc = -1; dc <= 1; dc++) {
                int cc = cc0 + dc; if (cc < 0 || cc >= CLOTH_N) continue;
                int vi = rr * CLOTH_N + cc;
                float4 cp = cpos[vi]; float4 cv = cvel[vi];
                float ddx = p.x - cp.x, ddy = p.y - cp.y, ddz = p.z - cp.z;
                float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                if (d2 < H2 && d2 > 1e-12f) {
                    float d = sqrtf(d2);
                    float w = 1.0f - d / H;
                    fx += (cv.x - v.x) * (18.0f * w) + (ddx / d) * (12.0f * w);
                    fy += (cv.y - v.y) * (18.0f * w) + (ddy / d) * (12.0f * w);
                    fz += (cv.z - v.z) * (18.0f * w) + (ddz / d) * (12.0f * w);
                }
            }
        }
    }

    fx = fminf(fmaxf(fx, -120.0f), 120.0f);
    fy = fminf(fmaxf(fy, -120.0f), 120.0f);
    fz = fminf(fmaxf(fz, -120.0f), 120.0f);
    v.x = fminf(fmaxf(v.x + fx * DT, -15.0f), 15.0f);
    v.y = fminf(fmaxf(v.y + fy * DT, -15.0f), 15.0f);
    v.z = fminf(fmaxf(v.z + fz * DT, -15.0f), 15.0f);
    p.x += v.x * DT; p.y += v.y * DT; p.z += v.z * DT;
    const float eps = 0.012f;
    if (p.x < eps) { p.x = eps; v.x *= -0.3f; }
    if (p.x > TANK_X - eps) { p.x = TANK_X - eps; v.x *= -0.3f; }
    if (p.y < eps) { p.y = eps; v.y *= -0.3f; }
    if (p.y > TANK_Y - eps) { p.y = TANK_Y - eps; v.y *= -0.3f; }
    if (p.z < eps) { p.z = eps; v.z *= -0.3f; }
    if (p.z > TANK_Z - eps) { p.z = TANK_Z - eps; v.z *= -0.3f; }
    pos_out[i] = p;
    vel_out[i] = v;
}

extern "C" __global__ void sph_forces_indirect(
    float4* __restrict__ pos_out,
    float4* __restrict__ vel_out,
    const float4* __restrict__ pos,
    const float4* __restrict__ vel,
    const unsigned int* __restrict__ cstart,
    const unsigned int* __restrict__ ccnt,
    const unsigned int* __restrict__ sorted_ids,
    const float2* __restrict__ rho_p,
    const float4* __restrict__ cpos,
    const float4* __restrict__ cvel,
    float spiky_c,
    float visc_c
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_PART) return;
    float4 p = pos[i];
    float4 v = vel[i];
    float2 rpi = rho_p[i];
    float rho_i = rpi.x;
    float p_r2_i = rpi.y / (rho_i * rho_i);

    int cx = clamp_i((int)floorf(p.x / H), 0, 63);
    int cy = clamp_i((int)floorf(p.y / H), 0, 47);
    int cz = clamp_i((int)floorf(p.z / H), 0, 39);
    float fx = 0.0f, fy = GRAV, fz = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
        int ny = cy + dy; if (ny < 0 || ny >= 48) continue;
        for (int dz = -1; dz <= 1; dz++) {
            int nz = cz + dz; if (nz < 0 || nz >= 40) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = cx + dx; if (nx < 0 || nx >= 64) continue;
                unsigned int m = morton6(nx, ny, nz);
                unsigned int st = cstart[m];
                unsigned int en = st + ccnt[m];
                for (unsigned int s = st; s < en; s++) {
                    unsigned int j = sorted_ids[s];
                    if (j == (unsigned int)i) continue;
                    float4 q = pos[j];
                    float ddx = p.x - q.x, ddy = p.y - q.y, ddz = p.z - q.z;
                    float r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (r2 < H2 && r2 > 1e-12f) {
                        float r = sqrtf(r2);
                        float hr = H - r;
                        float2 rpj = rho_p[j];
                        float f_p = -MASS * (p_r2_i + rpj.y / (rpj.x * rpj.x)) * spiky_c * hr * hr / r;
                        fx += ddx * f_p; fy += ddy * f_p; fz += ddz * f_p;
                        float4 vj = vel[j];
                        float f_v = MU_VISC * MASS * visc_c * hr / (rho_i * rpj.x);
                        fx += (vj.x - v.x) * f_v; fy += (vj.y - v.y) * f_v; fz += (vj.z - v.z) * f_v;
                        float f_st = -SIGMA_ST * hr / r;
                        fx += ddx * f_st; fy += ddy * f_st; fz += ddz * f_st;
                    }
                }
            }
        }
    }
    if (fabsf(p.x - CLOTH_X0) < 0.35f && p.y >= CLOTH_Y0 - H && p.y <= CLOTH_Y0 + CLOTH_SPAN + H && p.z >= CLOTH_Z0 - H && p.z <= CLOTH_Z0 + CLOTH_SPAN + H) {
        int cr0 = clamp_i((int)rintf((p.y - CLOTH_Y0) / CLOTH_REST), 0, CLOTH_N - 1);
        int cc0 = clamp_i((int)rintf((p.z - CLOTH_Z0) / CLOTH_REST), 0, CLOTH_N - 1);
        for (int dr = -1; dr <= 1; dr++) {
            int rr = cr0 + dr; if (rr < 0 || rr >= CLOTH_N) continue;
            for (int dc = -1; dc <= 1; dc++) {
                int cc = cc0 + dc; if (cc < 0 || cc >= CLOTH_N) continue;
                int vi = rr * CLOTH_N + cc;
                float4 cp = cpos[vi]; float4 cv = cvel[vi];
                float ddx = p.x - cp.x, ddy = p.y - cp.y, ddz = p.z - cp.z;
                float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                if (d2 < H2 && d2 > 1e-12f) {
                    float d = sqrtf(d2);
                    float w = 1.0f - d / H;
                    fx += (cv.x - v.x) * (18.0f * w) + (ddx / d) * (12.0f * w);
                    fy += (cv.y - v.y) * (18.0f * w) + (ddy / d) * (12.0f * w);
                    fz += (cv.z - v.z) * (18.0f * w) + (ddz / d) * (12.0f * w);
                }
            }
        }
    }
    fx = fminf(fmaxf(fx, -120.0f), 120.0f);
    fy = fminf(fmaxf(fy, -120.0f), 120.0f);
    fz = fminf(fmaxf(fz, -120.0f), 120.0f);
    v.x = fminf(fmaxf(v.x + fx * DT, -15.0f), 15.0f);
    v.y = fminf(fmaxf(v.y + fy * DT, -15.0f), 15.0f);
    v.z = fminf(fmaxf(v.z + fz * DT, -15.0f), 15.0f);
    p.x += v.x * DT; p.y += v.y * DT; p.z += v.z * DT;
    const float eps = 0.012f;
    if (p.x < eps) { p.x = eps; v.x *= -0.3f; }
    if (p.x > TANK_X - eps) { p.x = TANK_X - eps; v.x *= -0.3f; }
    if (p.y < eps) { p.y = eps; v.y *= -0.3f; }
    if (p.y > TANK_Y - eps) { p.y = TANK_Y - eps; v.y *= -0.3f; }
    if (p.z < eps) { p.z = eps; v.z *= -0.3f; }
    if (p.z > TANK_Z - eps) { p.z = TANK_Z - eps; v.z *= -0.3f; }
    pos_out[i] = p;
    vel_out[i] = v;
}

extern "C" __global__ void cloth_predict_and_couple(
    float4* __restrict__ cpos,
    float4* __restrict__ cprev,
    float4* __restrict__ cvel,
    const float4* __restrict__ fpos,
    const float4* __restrict__ fvel,
    const unsigned int* __restrict__ cstart,
    const unsigned int* __restrict__ ccnt
) {
    int vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= N_CLOTH) return;
    float4 cp = cpos[vi];
    cprev[vi] = cp;
    if (cp.w <= 0.0f) return;
    float4 cv = cvel[vi];
    int cx = clamp_i((int)floorf(cp.x / H), 0, 63);
    int cy = clamp_i((int)floorf(cp.y / H), 0, 47);
    int cz = clamp_i((int)floorf(cp.z / H), 0, 39);
    float fx = 0.0f, fy = GRAV, fz = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
        int ny = cy + dy; if (ny < 0 || ny >= 48) continue;
        for (int dz = -1; dz <= 1; dz++) {
            int nz = cz + dz; if (nz < 0 || nz >= 40) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = cx + dx; if (nx < 0 || nx >= 64) continue;
                unsigned int m = morton6(nx, ny, nz);
                unsigned int st = cstart[m];
                unsigned int en = st + ccnt[m];
                for (unsigned int j = st; j < en; j++) {
                    float4 q = fpos[j]; float4 qv = fvel[j];
                    float ddx = q.x - cp.x, ddy = q.y - cp.y, ddz = q.z - cp.z;
                    float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (d2 < H2) {
                        float w = 1.0f - sqrtf(d2) / H;
                        fx += (qv.x - cv.x) * (10.0f * w);
                        fy += (qv.y - cv.y) * (10.0f * w);
                        fz += (qv.z - cv.z) * (10.0f * w);
                    }
                }
            }
        }
    }
    fx = fminf(fmaxf(fx, -80.0f), 80.0f);
    fy = fminf(fmaxf(fy, -80.0f), 80.0f);
    fz = fminf(fmaxf(fz, -80.0f), 80.0f);
    cv.x += fx * DT; cv.y += fy * DT; cv.z += fz * DT;
    cp.x += cv.x * DT; cp.y += cv.y * DT; cp.z += cv.z * DT;
    cpos[vi] = cp;
    cvel[vi] = cv;
}

extern "C" __global__ void cloth_predict_and_couple_indirect(
    float4* __restrict__ cpos,
    float4* __restrict__ cprev,
    float4* __restrict__ cvel,
    const float4* __restrict__ fpos,
    const float4* __restrict__ fvel,
    const unsigned int* __restrict__ cstart,
    const unsigned int* __restrict__ ccnt,
    const unsigned int* __restrict__ sorted_ids
) {
    int vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= N_CLOTH) return;
    float4 cp = cpos[vi];
    cprev[vi] = cp;
    if (cp.w <= 0.0f) return;
    float4 cv = cvel[vi];
    int cx = clamp_i((int)floorf(cp.x / H), 0, 63);
    int cy = clamp_i((int)floorf(cp.y / H), 0, 47);
    int cz = clamp_i((int)floorf(cp.z / H), 0, 39);
    float fx = 0.0f, fy = GRAV, fz = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
        int ny = cy + dy; if (ny < 0 || ny >= 48) continue;
        for (int dz = -1; dz <= 1; dz++) {
            int nz = cz + dz; if (nz < 0 || nz >= 40) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = cx + dx; if (nx < 0 || nx >= 64) continue;
                unsigned int m = morton6(nx, ny, nz);
                unsigned int st = cstart[m];
                unsigned int en = st + ccnt[m];
                for (unsigned int s = st; s < en; s++) {
                    unsigned int j = sorted_ids[s];
                    float4 q = fpos[j]; float4 qv = fvel[j];
                    float ddx = q.x - cp.x, ddy = q.y - cp.y, ddz = q.z - cp.z;
                    float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (d2 < H2) {
                        float w = 1.0f - sqrtf(d2) / H;
                        fx += (qv.x - cv.x) * (10.0f * w);
                        fy += (qv.y - cv.y) * (10.0f * w);
                        fz += (qv.z - cv.z) * (10.0f * w);
                    }
                }
            }
        }
    }
    fx = fminf(fmaxf(fx, -80.0f), 80.0f);
    fy = fminf(fmaxf(fy, -80.0f), 80.0f);
    fz = fminf(fmaxf(fz, -80.0f), 80.0f);
    cv.x += fx * DT; cv.y += fy * DT; cv.z += fz * DT;
    cp.x += cv.x * DT; cp.y += cv.y * DT; cp.z += cv.z * DT;
    cpos[vi] = cp;
    cvel[vi] = cv;
}

__device__ __forceinline__ void solve_pair(float4* cpos, int a, int b, float rest, float alpha) {
    float4 pa = cpos[a], pb = cpos[b];
    float wa = pa.w, wb = pb.w;
    float wsum = wa + wb;
    if (wsum <= 0.0f) return;
    float dx = pa.x - pb.x, dy = pa.y - pb.y, dz = pa.z - pb.z;
    float dist = fmaxf(sqrtf(dx * dx + dy * dy + dz * dz), 1e-6f);
    float s = (-(dist - rest) / (wsum + alpha)) / dist;
    if (wa > 0.0f) { pa.x += dx * s * wa; pa.y += dy * s * wa; pa.z += dz * s * wa; cpos[a] = pa; }
    if (wb > 0.0f) { pb.x -= dx * s * wb; pb.y -= dy * s * wb; pb.z -= dz * s * wb; cpos[b] = pb; }
}

// Mode 0: horiz (parity 0/1), Mode 1: vert (parity 0/1), Mode 2: diag1, Mode 3: diag2, Mode 4: bend
extern "C" __global__ void cloth_xpbd_color_pass(float4* __restrict__ cpos, int kind, int parity) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (kind == 0) {
        int r = tid / 64, c = (tid % 64) * 2 + parity;
        if (r < CLOTH_N && c + 1 < CLOTH_N) solve_pair(cpos, r * CLOTH_N + c, r * CLOTH_N + c + 1, CLOTH_REST, 1e-4f);
    } else if (kind == 1) {
        int c = tid / 64, r = (tid % 64) * 2 + parity;
        if (c < CLOTH_N && r + 1 < CLOTH_N) solve_pair(cpos, r * CLOTH_N + c, (r + 1) * CLOTH_N + c, CLOTH_REST, 1e-4f);
    } else if (kind == 2) {
        int r = (tid / 127) * 2 + parity, c = tid % 127;
        if (r + 1 < CLOTH_N && c + 1 < CLOTH_N) solve_pair(cpos, r * CLOTH_N + c, (r + 1) * CLOTH_N + c + 1, CLOTH_REST * 1.41421356f, 2e-4f);
    } else if (kind == 3) {
        int r = (tid / 127) * 2 + parity, c = tid % 127;
        if (r + 1 < CLOTH_N && c + 1 < CLOTH_N) solve_pair(cpos, r * CLOTH_N + c + 1, (r + 1) * CLOTH_N + c, CLOTH_REST * 1.41421356f, 2e-4f);
    } else {
        int r = tid / 32, c = (tid % 32) * 4 + parity * 2;
        if (r < CLOTH_N && c + 2 < CLOTH_N) solve_pair(cpos, r * CLOTH_N + c, r * CLOTH_N + c + 2, CLOTH_REST * 2.0f, 2e-3f);
    }
}

extern "C" __global__ void cloth_update_vel(float4* __restrict__ cpos, const float4* __restrict__ cprev, float4* __restrict__ cvel) {
    int vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= N_CLOTH) return;
    float4 p = cpos[vi];
    if (p.w <= 0.0f) return;
    p.x = fminf(fmaxf(p.x, 0.02f), TANK_X - 0.02f);
    p.y = fminf(fmaxf(p.y, 0.02f), TANK_Y - 0.02f);
    p.z = fminf(fmaxf(p.z, 0.02f), TANK_Z - 0.02f);
    cpos[vi] = p;
    float4 op = cprev[vi];
    float inv_dt = 1.0f / DT;
    cvel[vi] = make_float4(
        fminf(fmaxf((p.x - op.x) * inv_dt * 0.996f, -12.0f), 12.0f),
        fminf(fmaxf((p.y - op.y) * inv_dt * 0.996f, -12.0f), 12.0f),
        fminf(fmaxf((p.z - op.z) * inv_dt * 0.996f, -12.0f), 12.0f),
        0.0f
    );
}
