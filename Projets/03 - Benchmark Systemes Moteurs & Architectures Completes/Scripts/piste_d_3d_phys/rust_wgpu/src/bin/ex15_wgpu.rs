// LAB-03 Piste D - EX15 : Moteur Physique Corps Rigides XPBD sur GPU via Rust / wgpu (Vulkan WGSL Compute)
// 16 384 corps rigides, 240 pas x 4 sous-pas = 960 sous-pas, Broadphase 3D + Prefix Sum GPU + Narrowphase + XPBD + Friction Coulomb.

use lab03_piste_d_wgpu::GpuCtx;
use std::time::Instant;

const N_BODIES: usize = 16_384;
const N_STEPS: usize = 240;
const SUBSTEPS: usize = 4;
const MAX_NEIGH: usize = 24;
const CELL_SIZE: f32 = 0.62;
const GMIN_X: f32 = -8.06;
const GMIN_Y: f32 = -0.20;
const GMIN_Z: f32 = -8.06;
const GX: usize = 26;
const GY: usize = 48;
const GZ: usize = 26;
const N_CELLS: usize = GX * GY * GZ;
const N_CELLS_PAD: usize = 32_768;
const BOX_HX: f32 = 7.5;
const BOX_HZ: f32 = 7.5;
const BOX_YMAX: f32 = 36.0;

#[inline]
fn pcg_u32(mut v: u32) -> u32 {
    v = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((v >> ((v >> 28).wrapping_add(4))) ^ v).wrapping_mul(277803737);
    (w >> 22) ^ w
}

fn build_init_scene() -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let mut pos_r = Vec::with_capacity(N_BODIES);
    let mut vel_im = Vec::with_capacity(N_BODIES);
    let mut om_ii = Vec::with_capacity(N_BODIES);
    let mut quat = Vec::with_capacity(N_BODIES);
    for i in 0..N_BODIES {
        let ix = i % 32; let iz = (i / 32) % 32; let iy = i / 1024;
        let h = pcg_u32((i as u32).wrapping_mul(747796405).wrapping_add(12345));
        let u0 = ((h & 0xFFFF) as f32) / 65535.0;
        let u1 = (((h >> 16) & 0xFFFF) as f32) / 65535.0;
        let r = 0.10 + 0.20 * u0;
        let m = 1.0 + 9.0 * u1;
        let inv_m = 1.0 / m;
        let inv_i = 1.0 / (0.4 * m * r * r);
        let x = -6.7 + (ix as f32) * (13.4 / 31.0) + (u0 - 0.5) * 0.06;
        let z = -6.7 + (iz as f32) * (13.4 / 31.0) + (u1 - 0.5) * 0.06;
        let y = 13.0 + (iy as f32) * 0.68 + ((u0 + u1) - 1.0) * 0.04;
        pos_r.push([x, y, z, r]);
        vel_im.push([0.0, 0.0, 0.0, inv_m]);
        om_ii.push([0.0, 0.0, 0.0, inv_i]);
        quat.push([0.0, 0.0, 0.0, 1.0]);
    }
    (pos_r, vel_im, om_ii, quat)
}

#[inline]
fn cell_coords(p: [f32; 3]) -> (usize, usize, usize) {
    let cx = (((p[0] - GMIN_X) / CELL_SIZE).floor() as isize).clamp(0, (GX - 1) as isize) as usize;
    let cy = (((p[1] - GMIN_Y) / CELL_SIZE).floor() as isize).clamp(0, (GY - 1) as isize) as usize;
    let cz = (((p[2] - GMIN_Z) / CELL_SIZE).floor() as isize).clamp(0, (GZ - 1) as isize) as usize;
    (cx, cy, cz)
}

fn eval_final_stats(pos_r: &[[f32; 4]], vel_im: &[[f32; 4]], omega_ii: &[[f32; 4]]) -> (f64, f64, f64, f64, f64, usize, usize) {
    let mut cell_cnt = vec![0usize; N_CELLS];
    let mut bcell = vec![0usize; N_BODIES];
    for i in 0..N_BODIES {
        let (cx, cy, cz) = cell_coords([pos_r[i][0], pos_r[i][1], pos_r[i][2]]);
        let c = (cy * GZ + cz) * GX + cx;
        bcell[i] = c; cell_cnt[c] += 1;
    }
    let mut cstart = vec![0usize; N_CELLS + 1];
    for c in 0..N_CELLS { cstart[c + 1] = cstart[c] + cell_cnt[c]; }
    let mut cursor = cstart[..N_CELLS].to_vec();
    let mut sorted = vec![0usize; N_BODIES];
    for i in 0..N_BODIES { let c = bcell[i]; sorted[cursor[c]] = i; cursor[c] += 1; }

    let mut nan_cnt = 0usize; let mut oob_cnt = 0usize;
    let mut com_y = 0.0f64; let mut tot_m = 0.0f64; let mut max_y = 0.0f64;
    let mut energy = 0.0f64; let mut max_pen_mm = 0.0f64; let mut sum_pen_ratio = 0.0f64; let mut pen_cnt = 0u64;
    for i in 0..N_BODIES {
        let p = pos_r[i]; let v = vel_im[i]; let w = omega_ii[i];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() { nan_cnt += 1; continue; }
        let r = p[3];
        if p[0].abs() > BOX_HX + 0.05 || p[2].abs() > BOX_HZ + 0.05 || p[1] < -0.05 || p[1] > BOX_YMAX + 0.5 { oob_cnt += 1; }
        let m = (1.0 / v[3]) as f64; let inertia = (1.0 / w[3]) as f64;
        com_y += m * p[1] as f64; tot_m += m;
        if (p[1] + r) as f64 > max_y { max_y = (p[1] + r) as f64; }
        energy += 0.5 * m * ((v[0]*v[0] + v[1]*v[1] + v[2]*v[2]) as f64)
            + 0.5 * inertia * ((w[0]*w[0] + w[1]*w[1] + w[2]*w[2]) as f64) + m * 9.81 * (p[1] as f64);
        let (cx, cy, cz) = cell_coords([p[0], p[1], p[2]]);
        for dy in -1isize..=1 {
            let ny = cy as isize + dy; if ny < 0 || ny >= GY as isize { continue; }
            for dz in -1isize..=1 {
                let nz = cz as isize + dz; if nz < 0 || nz >= GZ as isize { continue; }
                for dx in -1isize..=1 {
                    let nx = cx as isize + dx; if nx < 0 || nx >= GX as isize { continue; }
                    let c = ((ny as usize) * GZ + (nz as usize)) * GX + (nx as usize);
                    for &j in &sorted[cstart[c]..cstart[c + 1]] {
                        if j <= i { continue; }
                        let q = pos_r[j];
                        let ddx = p[0]-q[0]; let ddy = p[1]-q[1]; let ddz = p[2]-q[2];
                        let rs = r + q[3];
                        let d2 = ddx*ddx + ddy*ddy + ddz*ddz;
                        if d2 < rs*rs {
                            let pen = (rs - d2.sqrt()) as f64;
                            if pen * 1000.0 > max_pen_mm { max_pen_mm = pen * 1000.0; }
                            sum_pen_ratio += pen / (0.5 * rs as f64);
                            pen_cnt += 1;
                        }
                    }
                }
            }
        }
    }
    let mean_pen_pct = if pen_cnt > 0 { 100.0 * sum_pen_ratio / (pen_cnt as f64) } else { 0.0 };
    (com_y / tot_m.max(1e-9), max_y, energy, max_pen_mm, mean_pen_pct, nan_cnt, oob_cnt)
}

const WGSL_BROAD: &str = r#"
const N_BODIES: u32 = 16384u;
const CELL_SIZE: f32 = 0.62;
const GMIN_X: f32 = -8.06;
const GMIN_Y: f32 = -0.20;
const GMIN_Z: f32 = -8.06;
const GX: i32 = 26;
const GY: i32 = 48;
const GZ: i32 = 26;
const SUB_DT: f32 = 1.0 / 240.0;

@group(0) @binding(0) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> prev_pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> omega: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> quat: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> cell_cnt: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> body_cell: array<u32>;
@group(0) @binding(7) var<storage, read_write> d_omega: array<vec4<f32>>;

@compute @workgroup_size(256)
fn zero_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < 32768u) { atomicStore(&cell_cnt[gid.x], 0u); }
}

@compute @workgroup_size(256)
fn predict_and_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N_BODIES) { return; }
    var p = pos[i];
    prev_pos[i] = p;
    var v = vel[i];
    v.y = v.y - 9.81 * SUB_DT;
    p.x = p.x + v.x * SUB_DT;
    p.y = p.y + v.y * SUB_DT;
    p.z = p.z + v.z * SUB_DT;
    pos[i] = p;
    vel[i] = v;

    let w = omega[i];
    let q = quat[i];
    let hdt = 0.5 * SUB_DT;
    let nq = vec4<f32>(
        q.x + hdt * ( w.x * q.w + w.y * q.z - w.z * q.y),
        q.y + hdt * (-w.x * q.z + w.y * q.w + w.z * q.x),
        q.z + hdt * ( w.x * q.y - w.y * q.x + w.z * q.w),
        q.w + hdt * (-w.x * q.x - w.y * q.y - w.z * q.z)
    );
    quat[i] = normalize(nq);
    d_omega[i] = vec4<f32>(0.0);

    let cx = clamp(i32(floor((p.x - GMIN_X) / CELL_SIZE)), 0, GX - 1);
    let cy = clamp(i32(floor((p.y - GMIN_Y) / CELL_SIZE)), 0, GY - 1);
    let cz = clamp(i32(floor((p.z - GMIN_Z) / CELL_SIZE)), 0, GZ - 1);
    let c = u32((cy * GZ + cz) * GX + cx);
    body_cell[i] = c;
    atomicAdd(&cell_cnt[c], 1u);
}
"#;

const WGSL_SCAN: &str = r#"
@group(0) @binding(0) var<storage, read> in_cnt: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_start: array<u32>;
@group(0) @binding(2) var<storage, read_write> cursor: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> block_sums: array<u32>;
@group(0) @binding(4) var<storage, read> body_cell: array<u32>;
@group(0) @binding(5) var<storage, read_write> sorted_ids: array<u32>;

var<workgroup> smem: array<u32, 256>;

@compute @workgroup_size(256)
fn scan_blocks(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let gid = wid.x * 256u + tid;
    smem[tid] = in_cnt[gid];
    workgroupBarrier();
    for (var off: u32 = 1u; off < 256u; off = off << 1u) {
        var add: u32 = 0u;
        if (tid >= off) { add = smem[tid - off]; }
        workgroupBarrier();
        smem[tid] = smem[tid] + add;
        workgroupBarrier();
    }
    out_start[gid] = select(0u, smem[tid - 1u], tid > 0u);
    if (tid == 255u) { block_sums[wid.x] = smem[255u]; }
}

@compute @workgroup_size(128)
fn scan_sums(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    smem[tid] = block_sums[tid];
    workgroupBarrier();
    for (var off: u32 = 1u; off < 128u; off = off << 1u) {
        var add: u32 = 0u;
        if (tid >= off) { add = smem[tid - off]; }
        workgroupBarrier();
        smem[tid] = smem[tid] + add;
        workgroupBarrier();
    }
    block_sums[tid] = select(0u, smem[tid - 1u], tid > 0u);
}

@compute @workgroup_size(256)
fn scan_add(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let gid = wid.x * 256u + lid.x;
    let v = out_start[gid] + block_sums[wid.x];
    out_start[gid] = v;
    atomicStore(&cursor[gid], v);
}

@compute @workgroup_size(256)
fn scatter_bodies(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= 16384u) { return; }
    let c = body_cell[i];
    let slot = atomicAdd(&cursor[c], 1u);
    sorted_ids[slot] = i;
}
"#;

const WGSL_NARROW: &str = r#"
const N_BODIES: u32 = 16384u;
const MAX_NEIGH: u32 = 24u;
const CELL_SIZE: f32 = 0.62;
const GMIN_X: f32 = -8.06;
const GMIN_Y: f32 = -0.20;
const GMIN_Z: f32 = -8.06;
const GX: i32 = 26;
const GY: i32 = 48;
const GZ: i32 = 26;

@group(0) @binding(0) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> cell_start: array<u32>;
@group(0) @binding(2) var<storage, read> cell_cnt: array<u32>;
@group(0) @binding(3) var<storage, read> sorted_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> neigh_idx: array<u32>;
@group(0) @binding(5) var<storage, read_write> neigh_cnt: array<u32>;
@group(0) @binding(6) var<storage, read_write> pair_bins: array<atomic<u32>>;

@compute @workgroup_size(256)
fn narrowphase(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N_BODIES) { return; }
    let p = pos[i];
    let r = p.w;
    let cx = clamp(i32(floor((p.x - GMIN_X) / CELL_SIZE)), 0, GX - 1);
    let cy = clamp(i32(floor((p.y - GMIN_Y) / CELL_SIZE)), 0, GY - 1);
    let cz = clamp(i32(floor((p.z - GMIN_Z) / CELL_SIZE)), 0, GZ - 1);

    var k: u32 = 0u;
    var pairs_hi: u32 = 0u;
    let base = i * MAX_NEIGH;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let ny = cy + dy; if (ny < 0 || ny >= GY) { continue; }
        for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
            let nz = cz + dz; if (nz < 0 || nz >= GZ) { continue; }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let nx = cx + dx; if (nx < 0 || nx >= GX) { continue; }
                let c = u32((ny * GZ + nz) * GX + nx);
                let st = cell_start[c];
                let en = st + cell_cnt[c];
                for (var s: u32 = st; s < en; s = s + 1u) {
                    let j = sorted_ids[s];
                    if (j == i) { continue; }
                    let q = pos[j];
                    let d = p.xyz - q.xyz;
                    let rs = r + q.w + 0.015;
                    if (dot(d, d) < rs * rs) {
                        if (j > i) { pairs_hi = pairs_hi + 1u; }
                        if (k < MAX_NEIGH) { neigh_idx[base + k] = j; k = k + 1u; }
                    }
                }
            }
        }
    }
    neigh_cnt[i] = k;
    if (pairs_hi > 0u) { atomicAdd(&pair_bins[i & 255u], pairs_hi); }
}
"#;

const WGSL_SOLVER: &str = r#"
const N_BODIES: u32 = 16384u;
const MAX_NEIGH: u32 = 24u;
const SUB_DT: f32 = 1.0 / 240.0;
const BOX_HX: f32 = 7.5;
const BOX_HZ: f32 = 7.5;
const BOX_YMAX: f32 = 36.0;
const RAMP_CX: f32 = 4.80;
const RAMP_CY: f32 = 9.80;
const RAMP_HX: f32 = 4.15;
const RAMP_HY: f32 = 0.35;
const RAMP_COS: f32 = 0.80209576;
const RAMP_SIN: f32 = 0.59719544;
const OMEGA_RELAX: f32 = 0.45;
const ALPHA_DT2: f32 = 0.0576; // 1e-6 * 240 * 240
const MU_S: f32 = 0.6;
const MU_D: f32 = 0.4;

@group(0) @binding(0) var<storage, read> pos_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> pos_out: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prev_pos: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> omega: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> neigh_idx: array<u32>;
@group(0) @binding(6) var<storage, read> neigh_cnt: array<u32>;
@group(0) @binding(7) var<storage, read_write> d_omega: array<vec4<f32>>;

fn apply_static_fric(p: ptr<function, vec3<f32>>, op: vec3<f32>, n: vec3<f32>, pen: f32, r: f32, inv_i: f32, dw: ptr<function, vec3<f32>>) {
    let d = *p - op;
    let t = d - dot(d, n) * n;
    let tl = length(t);
    if (tl > 1e-7 && pen > 0.0) {
        let sc = select(min(MU_D * pen / tl, 1.0), 1.0, tl <= MU_S * pen);
        let f = -t * sc;
        *p = *p + f;
        *dw = *dw + cross(-r * n, f) * (inv_i * 0.25);
    }
}

fn solve_ramp(p: ptr<function, vec3<f32>>, op: vec3<f32>, r: f32, inv_i: f32, side: f32, dw: ptr<function, vec3<f32>>) {
    let sx = select(-(*p).x, (*p).x, side < 0.0);
    let dx = sx + RAMP_CX;
    let dy = (*p).y - RAMP_CY;
    let lx = dx * RAMP_COS - dy * RAMP_SIN;
    let ly = dx * RAMP_SIN + dy * RAMP_COS;
    let qx = clamp(lx, -RAMP_HX, RAMP_HX);
    let qy = clamp(ly, -RAMP_HY, RAMP_HY);
    let rx = lx - qx; let ry = ly - qy;
    let d2 = rx * rx + ry * ry;
    if (d2 >= r * r) { return; }
    var nlx: f32; var nly: f32; var pen: f32;
    if (d2 > 1e-10) {
        let d = sqrt(d2); nlx = rx / d; nly = ry / d; pen = r - d;
    } else {
        let px_e = RAMP_HX - abs(lx); let py_e = RAMP_HY - abs(ly);
        if (py_e <= px_e) { nlx = 0.0; nly = select(-1.0, 1.0, ly >= 0.0); pen = py_e + r; }
        else              { nlx = select(-1.0, 1.0, lx >= 0.0); nly = 0.0; pen = px_e + r; }
    }
    var nwx = nlx * RAMP_COS + nly * RAMP_SIN;
    let nwy = -nlx * RAMP_SIN + nly * RAMP_COS;
    if (side > 0.0) { nwx = -nwx; }
    (*p).x = (*p).x + nwx * pen;
    (*p).y = (*p).y + nwy * pen;
    apply_static_fric(p, op, vec3<f32>(nwx, nwy, 0.0), pen, r, inv_i, dw);
}

@compute @workgroup_size(256)
fn xpbd_iter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N_BODIES) { return; }
    let p4 = pos_in[i];
    let op = prev_pos[i].xyz;
    let r = p4.w;
    let wi = vel[i].w;
    let inv_i = omega[i].w;
    var dw = d_omega[i].xyz;
    var dp = vec3<f32>(0.0);

    let cnt = neigh_cnt[i];
    let base = i * MAX_NEIGH;
    for (var k: u32 = 0u; k < cnt; k = k + 1u) {
        let j = neigh_idx[base + k];
        let q4 = pos_in[j];
        let oq = prev_pos[j].xyz;
        let d = p4.xyz - q4.xyz;
        let d2 = dot(d, d);
        let rs = r + q4.w;
        if (d2 < rs * rs) {
            let dist = max(sqrt(d2), 1e-6);
            let n = d / dist;
            let pen = rs - dist;
            let wj = vel[j].w;
            let corr_n = OMEGA_RELAX * (wi / (wi + wj + ALPHA_DT2)) * pen;
            dp = dp + n * corr_n;

            let rd = (p4.xyz - op) - (q4.xyz - oq);
            let t = rd - dot(rd, n) * n;
            let tl = length(t);
            if (tl > 1e-7) {
                let wf = wi / (wi + wj);
                let fsc = select(min(MU_D * corr_n / tl, 1.0) * wf, wf, tl <= MU_S * corr_n);
                let f = -t * fsc;
                dp = dp + f;
                dw = dw + cross(-r * n, f) * (inv_i * 0.25);
            }
        }
    }
    var np = p4.xyz + dp;
    solve_ramp(&np, op, r, inv_i, -1.0, &dw);
    solve_ramp(&np, op, r, inv_i,  1.0, &dw);
    if (np.y < r) {
        let pen = r - np.y; np.y = r;
        apply_static_fric(&np, op, vec3<f32>(0.0, 1.0, 0.0), pen, r, inv_i, &dw);
    }
    np.y = min(np.y, BOX_YMAX - r);
    np.x = clamp(np.x, -BOX_HX + r, BOX_HX - r);
    np.z = clamp(np.z, -BOX_HZ + r, BOX_HZ - r);
    pos_out[i] = vec4<f32>(np, r);
    d_omega[i] = vec4<f32>(dw, 0.0);
}

@compute @workgroup_size(256)
fn update_vel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N_BODIES) { return; }
    let p = pos_in[i].xyz;
    let op = prev_pos[i].xyz;
    let inv_dt = 1.0 / SUB_DT;
    let v_old = vel[i];
    let nv = clamp((p - op) * (inv_dt * 0.999), vec3<f32>(-25.0), vec3<f32>(25.0));
    vel[i] = vec4<f32>(nv, v_old.w);
    let w_old = omega[i];
    let nw = clamp(w_old.xyz * 0.992 + d_omega[i].xyz * inv_dt, vec3<f32>(-20.0), vec3<f32>(20.0));
    omega[i] = vec4<f32>(nw, w_old.w);
}
"#;

fn main() {
    let ctx = GpuCtx::init();
    let (pos0, vel0, om0, q0) = build_init_scene();
    let b_sz = (N_BODIES * 16) as u64;
    let c_sz = (N_CELLS_PAD * 4) as u64;

    let mk_rw = |bytes: u64, copy_src: bool| {
        let mut u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if copy_src { u |= wgpu::BufferUsages::COPY_SRC; }
        ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: u, mapped_at_creation: false })
    };

    let buf_pos_a = mk_rw(b_sz, true);
    let buf_pos_b = mk_rw(b_sz, false);
    let buf_prev = mk_rw(b_sz, false);
    let buf_vel = mk_rw(b_sz, true);
    let buf_om = mk_rw(b_sz, true);
    let buf_q = mk_rw(b_sz, false);
    let buf_dom = mk_rw(b_sz, false);
    let buf_ccnt = mk_rw(c_sz, false);
    let buf_cstart = mk_rw(c_sz, false);
    let buf_cursor = mk_rw(c_sz, false);
    let buf_bsums = mk_rw(128 * 4, false);
    let buf_bcell = mk_rw((N_BODIES * 4) as u64, false);
    let buf_sorted = mk_rw((N_BODIES * 4) as u64, false);
    let buf_nidx = mk_rw((N_BODIES * MAX_NEIGH * 4) as u64, false);
    let buf_ncnt = mk_rw((N_BODIES * 4) as u64, false);
    let buf_pbins = mk_rw(256 * 4, true);

    let mk_read = |bytes: u64| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let r_pos = mk_read(b_sz);
    let r_vel = mk_read(b_sz);
    let r_om = mk_read(b_sz);
    let r_pbins = mk_read(256 * 4);

    let m_broad = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL_BROAD.into()) });
    let m_scan = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL_SCAN.into()) });
    let m_narrow = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL_NARROW.into()) });
    let m_solver = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL_SOLVER.into()) });

    let mk_pipe = |m: &wgpu::ShaderModule, ep: &str| ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(ep), layout: None, module: m, entry_point: Some(ep), compilation_options: Default::default(), cache: None,
    });

    let p_zero = mk_pipe(&m_broad, "zero_cells");
    let p_pred = mk_pipe(&m_broad, "predict_and_count");
    let p_sc1 = mk_pipe(&m_scan, "scan_blocks");
    let p_sc2 = mk_pipe(&m_scan, "scan_sums");
    let p_sc3 = mk_pipe(&m_scan, "scan_add");
    let p_scat = mk_pipe(&m_scan, "scatter_bodies");
    let p_narrow = mk_pipe(&m_narrow, "narrowphase");
    let p_xpbd = mk_pipe(&m_solver, "xpbd_iter");
    let p_vel = mk_pipe(&m_solver, "update_vel");

    let bg_zero = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_zero.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 5, resource: buf_ccnt.as_entire_binding() }],
    });
    let bg_pred = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_pred.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_pos_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_prev.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_vel.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_om.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_q.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_ccnt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: buf_bcell.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: buf_dom.as_entire_binding() },
        ],
    });
    let bg_sc1 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_sc1.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_ccnt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_cstart.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_bsums.as_entire_binding() },
        ],
    });
    let bg_sc2 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_sc2.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 3, resource: buf_bsums.as_entire_binding() }],
    });
    let bg_sc3 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_sc3.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: buf_cstart.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_cursor.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_bsums.as_entire_binding() },
        ],
    });
    let bg_scat = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_scat.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 2, resource: buf_cursor.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_bcell.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_sorted.as_entire_binding() },
        ],
    });
    let bg_narrow = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_narrow.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_pos_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_cstart.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_ccnt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_sorted.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_nidx.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_ncnt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: buf_pbins.as_entire_binding() },
        ],
    });
    let mk_xpbd_bg = |pin: &wgpu::Buffer, pout: &wgpu::Buffer| ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_xpbd.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: pin.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: pout.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_prev.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_vel.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_om.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_nidx.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: buf_ncnt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: buf_dom.as_entire_binding() },
        ],
    });
    let bg_xpbd_ab = mk_xpbd_bg(&buf_pos_a, &buf_pos_b);
    let bg_xpbd_ba = mk_xpbd_bg(&buf_pos_b, &buf_pos_a);
    let bg_vel = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_vel.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_pos_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_prev.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_vel.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_om.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: buf_dom.as_entire_binding() },
        ],
    });

    let reset = || {
        ctx.queue.write_buffer(&buf_pos_a, 0, bytemuck::cast_slice(&pos0));
        ctx.queue.write_buffer(&buf_vel, 0, bytemuck::cast_slice(&vel0));
        ctx.queue.write_buffer(&buf_om, 0, bytemuck::cast_slice(&om0));
        ctx.queue.write_buffer(&buf_q, 0, bytemuck::cast_slice(&q0));
        ctx.queue.write_buffer(&buf_pbins, 0, &vec![0u8; 256 * 4]);
    };

    let submit_step = || {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            for _sub in 0..SUBSTEPS {
                cp.set_pipeline(&p_zero); cp.set_bind_group(0, &bg_zero, &[]); cp.dispatch_workgroups(128, 1, 1);
                cp.set_pipeline(&p_pred); cp.set_bind_group(0, &bg_pred, &[]); cp.dispatch_workgroups(64, 1, 1);
                cp.set_pipeline(&p_sc1); cp.set_bind_group(0, &bg_sc1, &[]); cp.dispatch_workgroups(128, 1, 1);
                cp.set_pipeline(&p_sc2); cp.set_bind_group(0, &bg_sc2, &[]); cp.dispatch_workgroups(1, 1, 1);
                cp.set_pipeline(&p_sc3); cp.set_bind_group(0, &bg_sc3, &[]); cp.dispatch_workgroups(128, 1, 1);
                cp.set_pipeline(&p_scat); cp.set_bind_group(0, &bg_scat, &[]); cp.dispatch_workgroups(64, 1, 1);
                cp.set_pipeline(&p_narrow); cp.set_bind_group(0, &bg_narrow, &[]); cp.dispatch_workgroups(64, 1, 1);
                cp.set_pipeline(&p_xpbd); cp.set_bind_group(0, &bg_xpbd_ab, &[]); cp.dispatch_workgroups(64, 1, 1);
                cp.set_pipeline(&p_xpbd); cp.set_bind_group(0, &bg_xpbd_ba, &[]); cp.dispatch_workgroups(64, 1, 1);
                cp.set_pipeline(&p_vel); cp.set_bind_group(0, &bg_vel, &[]); cp.dispatch_workgroups(64, 1, 1);
            }
        }
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    };

    // Warmup 2 steps
    reset();
    for _ in 0..2 { submit_step(); }

    reset();
    let mut step_ms = Vec::with_capacity(N_STEPS);
    let t_all = Instant::now();
    for _ in 0..N_STEPS {
        let ts0 = Instant::now();
        submit_step();
        step_ms.push(ts0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;

    let mut enc_r = ctx.device.create_command_encoder(&Default::default());
    enc_r.copy_buffer_to_buffer(&buf_pos_a, 0, &r_pos, 0, b_sz);
    enc_r.copy_buffer_to_buffer(&buf_vel, 0, &r_vel, 0, b_sz);
    enc_r.copy_buffer_to_buffer(&buf_om, 0, &r_om, 0, b_sz);
    enc_r.copy_buffer_to_buffer(&buf_pbins, 0, &r_pbins, 0, 256 * 4);
    ctx.queue.submit(Some(enc_r.finish()));

    let pos_f: Vec<[f32; 4]> = ctx.read_buffer(&r_pos, N_BODIES);
    let vel_f: Vec<[f32; 4]> = ctx.read_buffer(&r_vel, N_BODIES);
    let om_f: Vec<[f32; 4]> = ctx.read_buffer(&r_om, N_BODIES);
    let pbins: Vec<u32> = ctx.read_buffer(&r_pbins, 256);
    let pairs_tot: u64 = pbins.iter().map(|&x| x as u64).sum();

    let (com_y, max_y, energy, max_pen_mm, mean_pen_pct, nan_cnt, oob_cnt) = eval_final_stats(&pos_f, &vel_f, &om_f);
    assert_eq!(nan_cnt, 0, "NaN detectes!");
    assert_eq!(oob_cnt, 0, "Corps hors enceinte: {}", oob_cnt);

    step_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = total_ms / (N_STEPS as f64);
    let p50 = step_ms[N_STEPS / 2];
    let p99 = step_ms[((N_STEPS as f64) * 0.99).min((N_STEPS - 1) as f64) as usize];
    let pmax = *step_ms.last().unwrap();
    let avg_contacts = (pairs_tot as f64) / ((N_STEPS * SUBSTEPS) as f64);
    let vram_mb = ((N_BODIES * 16 * 7 + N_CELLS_PAD * 12 + N_BODIES * MAX_NEIGH * 4) as f64) / (1024.0 * 1024.0);
    let chk = format!("fp:{:.3}:{:.3}:{:.0}", com_y, max_y, energy);

    println!(
        "RESULT|exercise=ex15_rigid_bodies_xpbd|lang=rust_wgpu|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=ms/step|metric_val={:.3}|checksum={}",
        avg_ms, total_ms, vram_mb, p50, chk
    );
    println!(
        "EXTRA|p50_ms={:.3}|p99_ms={:.3}|max_ms={:.3}|broad_ms=0.000|narrow_ms=0.000|solver_ms=0.000|contacts={:.0}|max_pen_mm={:.2}|mean_pen_pct={:.2}|com_y={:.3}|pile_h={:.3}|energy={:.1}|nan={}|oob={}",
        p50, p99, pmax, avg_contacts, max_pen_mm, mean_pen_pct, com_y, max_y, energy, nan_cnt, oob_cnt
    );
}
