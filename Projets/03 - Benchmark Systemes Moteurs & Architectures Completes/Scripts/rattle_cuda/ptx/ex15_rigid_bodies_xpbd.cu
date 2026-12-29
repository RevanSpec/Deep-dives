#define N_BODIES 16384
#define MAX_NEIGH 24
#define CELL_SIZE 0.62f
#define GMIN_X -8.06f
#define GMIN_Y -0.20f
#define GMIN_Z -8.06f
#define GX 26
#define GY 48
#define GZ 26
#define N_CELLS 32448
#define N_CELLS_PAD 32768
#define SUB_DT (1.0f / 240.0f)
#define GRAV -9.81f
#define BOX_HX 7.5f
#define BOX_HZ 7.5f
#define BOX_YMAX 36.0f
#define RAMP_CX 4.80f
#define RAMP_CY 9.80f
#define RAMP_HX 4.15f
#define RAMP_HY 0.35f
#define RAMP_COS 0.80209576f
#define RAMP_SIN 0.59719544f
#define OMEGA_RELAX 0.45f
#define ALPHA_DT2 (1e-6f / (SUB_DT * SUB_DT))
#define MU_S 0.6f
#define MU_D 0.4f

__device__ __forceinline__ int cell_id(float x, float y, float z) {
    int cx = (int)floorf((x - GMIN_X) / CELL_SIZE);
    int cy = (int)floorf((y - GMIN_Y) / CELL_SIZE);
    int cz = (int)floorf((z - GMIN_Z) / CELL_SIZE);
    cx = cx < 0 ? 0 : (cx >= GX ? GX - 1 : cx);
    cy = cy < 0 ? 0 : (cy >= GY ? GY - 1 : cy);
    cz = cz < 0 ? 0 : (cz >= GZ ? GZ - 1 : cz);
    return (cy * GZ + cz) * GX + cx;
}

extern "C" __global__ void predict_and_count(
    float4* __restrict__ pos,
    float4* __restrict__ prev_pos,
    float4* __restrict__ vel,
    const float4* __restrict__ omega,
    float4* __restrict__ quat,
    unsigned int* __restrict__ cell_cnt,
    int* __restrict__ body_cell,
    float4* __restrict__ d_omega
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_BODIES) return;
    float4 p = pos[i];
    prev_pos[i] = p;
    float4 v = vel[i];
    v.y += GRAV * SUB_DT;
    p.x += v.x * SUB_DT;
    p.y += v.y * SUB_DT;
    p.z += v.z * SUB_DT;
    pos[i] = p;
    vel[i] = v;

    float4 w = omega[i];
    float4 q = quat[i];
    float hdt = 0.5f * SUB_DT;
    float nx = q.x + hdt * ( w.x * q.w + w.y * q.z - w.z * q.y);
    float ny = q.y + hdt * (-w.x * q.z + w.y * q.w + w.z * q.x);
    float nz = q.z + hdt * ( w.x * q.y - w.y * q.x + w.z * q.w);
    float nw = q.w + hdt * (-w.x * q.x - w.y * q.y - w.z * q.z);
    float inv_l = rsqrtf(fmaxf(nx * nx + ny * ny + nz * nz + nw * nw, 1e-24f));
    quat[i] = make_float4(nx * inv_l, ny * inv_l, nz * inv_l, nw * inv_l);
    d_omega[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    int c = cell_id(p.x, p.y, p.z);
    body_cell[i] = c;
    atomicAdd(&cell_cnt[c], 1u);
}

extern "C" __global__ void zero_u32(unsigned int* __restrict__ buf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = 0u;
}

// Prefix sum exclusif sur 32 768 = 128 blocs x 256 threads
extern "C" __global__ void scan_blocks_256(
    const unsigned int* __restrict__ in_cnt,
    unsigned int* __restrict__ out_start,
    unsigned int* __restrict__ block_sums
) {
    __shared__ unsigned int s[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * 256 + tid;
    unsigned int val = in_cnt[gid];
    s[tid] = val;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        unsigned int add = (tid >= off) ? s[tid - off] : 0u;
        __syncthreads();
        s[tid] += add;
        __syncthreads();
    }
    out_start[gid] = (tid == 0) ? 0u : s[tid - 1];
    if (tid == 255) block_sums[blockIdx.x] = s[255];
}

extern "C" __global__ void scan_block_sums_128(unsigned int* __restrict__ block_sums) {
    __shared__ unsigned int s[128];
    int tid = threadIdx.x;
    s[tid] = block_sums[tid];
    __syncthreads();
    for (int off = 1; off < 128; off <<= 1) {
        unsigned int add = (tid >= off) ? s[tid - off] : 0u;
        __syncthreads();
        s[tid] += add;
        __syncthreads();
    }
    block_sums[tid] = (tid == 0) ? 0u : s[tid - 1];
}

extern "C" __global__ void scan_add_offsets(
    unsigned int* __restrict__ out_start,
    unsigned int* __restrict__ cursor,
    const unsigned int* __restrict__ block_sums
) {
    int gid = blockIdx.x * 256 + threadIdx.x;
    unsigned int v = out_start[gid] + block_sums[blockIdx.x];
    out_start[gid] = v;
    cursor[gid] = v;
}

extern "C" __global__ void scatter_bodies(
    const int* __restrict__ body_cell,
    unsigned int* __restrict__ cursor,
    unsigned int* __restrict__ sorted_ids
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_BODIES) return;
    int c = body_cell[i];
    unsigned int slot = atomicAdd(&cursor[c], 1u);
    sorted_ids[slot] = (unsigned int)i;
}

extern "C" __global__ void narrowphase_contacts(
    const float4* __restrict__ pos,
    const unsigned int* __restrict__ cell_start,
    const unsigned int* __restrict__ cell_cnt,
    const unsigned int* __restrict__ sorted_ids,
    unsigned int* __restrict__ neigh_idx,
    unsigned int* __restrict__ neigh_cnt,
    unsigned long long* __restrict__ total_pairs
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_BODIES) return;
    float4 p = pos[i];
    float r = p.w;
    int cx = (int)floorf((p.x - GMIN_X) / CELL_SIZE);
    int cy = (int)floorf((p.y - GMIN_Y) / CELL_SIZE);
    int cz = (int)floorf((p.z - GMIN_Z) / CELL_SIZE);
    cx = cx < 0 ? 0 : (cx >= GX ? GX - 1 : cx);
    cy = cy < 0 ? 0 : (cy >= GY ? GY - 1 : cy);
    cz = cz < 0 ? 0 : (cz >= GZ ? GZ - 1 : cz);

    unsigned int k = 0;
    unsigned int pairs_hi = 0;
    int base = i * MAX_NEIGH;

    for (int dy = -1; dy <= 1; dy++) {
        int ny = cy + dy; if (ny < 0 || ny >= GY) continue;
        for (int dz = -1; dz <= 1; dz++) {
            int nz = cz + dz; if (nz < 0 || nz >= GZ) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = cx + dx; if (nx < 0 || nx >= GX) continue;
                int c = (ny * GZ + nz) * GX + nx;
                unsigned int st = cell_start[c];
                unsigned int en = st + cell_cnt[c];
                for (unsigned int s = st; s < en; s++) {
                    unsigned int j = sorted_ids[s];
                    if (j == (unsigned int)i) continue;
                    float4 q = pos[j];
                    float ddx = p.x - q.x, ddy = p.y - q.y, ddz = p.z - q.z;
                    float rs = r + q.w + 0.015f;
                    if (ddx * ddx + ddy * ddy + ddz * ddz < rs * rs) {
                        if (j > (unsigned int)i) pairs_hi++;
                        if (k < MAX_NEIGH) { neigh_idx[base + k] = j; k++; }
                    }
                }
            }
        }
    }
    neigh_cnt[i] = k;
    if (pairs_hi > 0) atomicAdd(total_pairs, (unsigned long long)pairs_hi);
}

__device__ __forceinline__ void apply_static_fric(
    float& px, float& py, float& pz,
    float ox, float oy, float oz,
    float nx, float ny, float nz, float pen, float r, float inv_i,
    float3& dw
) {
    float dx = px - ox, dy = py - oy, dz = pz - oz;
    float vn = dx * nx + dy * ny + dz * nz;
    float tx = dx - vn * nx, ty = dy - vn * ny, tz = dz - vn * nz;
    float tl = sqrtf(tx * tx + ty * ty + tz * tz);
    if (tl > 1e-7f && pen > 0.0f) {
        float sc = (tl <= MU_S * pen) ? 1.0f : fminf(MU_D * pen / tl, 1.0f);
        float fx = -tx * sc, fy = -ty * sc, fz = -tz * sc;
        px += fx; py += fy; pz += fz;
        float rx = -r * nx, ry = -r * ny, rz = -r * nz;
        dw.x += (ry * fz - rz * fy) * inv_i * 0.25f;
        dw.y += (rz * fx - rx * fz) * inv_i * 0.25f;
        dw.z += (rx * fy - ry * fx) * inv_i * 0.25f;
    }
}

__device__ __forceinline__ void solve_ramp(
    float& px, float& py, float& pz,
    float ox, float oy, float oz,
    float r, float inv_i, float side, float3& dw
) {
    float sx = (side < 0.0f) ? px : -px;
    float dx = sx + RAMP_CX;
    float dy = py - RAMP_CY;
    float lx = dx * RAMP_COS - dy * RAMP_SIN;
    float ly = dx * RAMP_SIN + dy * RAMP_COS;
    float qx = fminf(fmaxf(lx, -RAMP_HX), RAMP_HX);
    float qy = fminf(fmaxf(ly, -RAMP_HY), RAMP_HY);
    float rx = lx - qx, ry = ly - qy;
    float d2 = rx * rx + ry * ry;
    if (d2 >= r * r) return;
    float nlx, nly, pen;
    if (d2 > 1e-10f) {
        float d = sqrtf(d2);
        nlx = rx / d; nly = ry / d; pen = r - d;
    } else {
        float px_e = RAMP_HX - fabsf(lx), py_e = RAMP_HY - fabsf(ly);
        if (py_e <= px_e) { nlx = 0.0f; nly = (ly >= 0.0f ? 1.0f : -1.0f); pen = py_e + r; }
        else              { nlx = (lx >= 0.0f ? 1.0f : -1.0f); nly = 0.0f; pen = px_e + r; }
    }
    float nwx = nlx * RAMP_COS + nly * RAMP_SIN;
    float nwy = -nlx * RAMP_SIN + nly * RAMP_COS;
    if (side > 0.0f) nwx = -nwx;
    px += nwx * pen; py += nwy * pen;
    apply_static_fric(px, py, pz, ox, oy, oz, nwx, nwy, 0.0f, pen, r, inv_i, dw);
}

extern "C" __global__ void xpbd_jacobi_iter(
    const float4* __restrict__ pos_in,
    float4* __restrict__ pos_out,
    const float4* __restrict__ prev_pos,
    const float4* __restrict__ vel,
    const float4* __restrict__ omega,
    const unsigned int* __restrict__ neigh_idx,
    const unsigned int* __restrict__ neigh_cnt,
    float4* __restrict__ d_omega
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_BODIES) return;
    float4 p = pos_in[i];
    float4 op = prev_pos[i];
    float r = p.w;
    float wi = vel[i].w;
    float inv_i = omega[i].w;
    float4 dwo = d_omega[i];
    float3 dw = make_float3(dwo.x, dwo.y, dwo.z);

    float dpx = 0.0f, dpy = 0.0f, dpz = 0.0f;
    unsigned int cnt = neigh_cnt[i];
    int base = i * MAX_NEIGH;
    for (unsigned int k = 0; k < cnt; k++) {
        unsigned int j = neigh_idx[base + k];
        float4 q = pos_in[j];
        float4 oq = prev_pos[j];
        float dx = p.x - q.x, dy = p.y - q.y, dz = p.z - q.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        float rs = r + q.w;
        if (d2 < rs * rs) {
            float dist = fmaxf(sqrtf(d2), 1e-6f);
            float nx = dx / dist, ny = dy / dist, nz = dz / dist;
            float pen = rs - dist;
            float wj = vel[j].w;
            float corr_n = OMEGA_RELAX * (wi / (wi + wj + ALPHA_DT2)) * pen;
            dpx += nx * corr_n; dpy += ny * corr_n; dpz += nz * corr_n;

            float rdx = (p.x - op.x) - (q.x - oq.x);
            float rdy = (p.y - op.y) - (q.y - oq.y);
            float rdz = (p.z - op.z) - (q.z - oq.z);
            float rdn = rdx * nx + rdy * ny + rdz * nz;
            float tx = rdx - rdn * nx, ty = rdy - rdn * ny, tz = rdz - rdn * nz;
            float tl = sqrtf(tx * tx + ty * ty + tz * tz);
            if (tl > 1e-7f) {
                float wf = wi / (wi + wj);
                float fsc = (tl <= MU_S * corr_n) ? wf : fminf(MU_D * corr_n / tl, 1.0f) * wf;
                float fx = -tx * fsc, fy = -ty * fsc, fz = -tz * fsc;
                dpx += fx; dpy += fy; dpz += fz;
                float rx = -r * nx, ry = -r * ny, rz = -r * nz;
                dw.x += (ry * fz - rz * fy) * inv_i * 0.25f;
                dw.y += (rz * fx - rx * fz) * inv_i * 0.25f;
                dw.z += (rx * fy - ry * fx) * inv_i * 0.25f;
            }
        }
    }
    float px = p.x + dpx, py = p.y + dpy, pz = p.z + dpz;
    solve_ramp(px, py, pz, op.x, op.y, op.z, r, inv_i, -1.0f, dw);
    solve_ramp(px, py, pz, op.x, op.y, op.z, r, inv_i,  1.0f, dw);
    if (py < r) {
        float pen = r - py; py = r;
        apply_static_fric(px, py, pz, op.x, op.y, op.z, 0.0f, 1.0f, 0.0f, pen, r, inv_i, dw);
    }
    if (py > BOX_YMAX - r) py = BOX_YMAX - r;
    if (px < -BOX_HX + r) px = -BOX_HX + r;
    if (px > BOX_HX - r) px = BOX_HX - r;
    if (pz < -BOX_HZ + r) pz = -BOX_HZ + r;
    if (pz > BOX_HZ - r) pz = BOX_HZ - r;
    pos_out[i] = make_float4(px, py, pz, r);
    d_omega[i] = make_float4(dw.x, dw.y, dw.z, 0.0f);
}

extern "C" __global__ void update_velocities(
    const float4* __restrict__ pos,
    const float4* __restrict__ prev_pos,
    float4* __restrict__ vel,
    float4* __restrict__ omega,
    const float4* __restrict__ d_omega
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_BODIES) return;
    float4 p = pos[i];
    float4 op = prev_pos[i];
    float inv_dt = 1.0f / SUB_DT;
    float4 v = vel[i];
    v.x = fminf(fmaxf((p.x - op.x) * inv_dt * 0.999f, -25.0f), 25.0f);
    v.y = fminf(fmaxf((p.y - op.y) * inv_dt * 0.999f, -25.0f), 25.0f);
    v.z = fminf(fmaxf((p.z - op.z) * inv_dt * 0.999f, -25.0f), 25.0f);
    vel[i] = v;
    float4 w = omega[i];
    float4 dw = d_omega[i];
    w.x = fminf(fmaxf(w.x * 0.992f + dw.x * inv_dt, -20.0f), 20.0f);
    w.y = fminf(fmaxf(w.y * 0.992f + dw.y * inv_dt, -20.0f), 20.0f);
    w.z = fminf(fmaxf(w.z * 0.992f + dw.z * inv_dt, -20.0f), 20.0f);
    omega[i] = w;
}
