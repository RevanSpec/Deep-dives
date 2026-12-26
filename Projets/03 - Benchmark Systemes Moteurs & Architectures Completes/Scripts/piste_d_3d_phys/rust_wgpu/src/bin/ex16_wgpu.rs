// LAB-03 Piste D - EX16 : Fluide SPH 3D (262 144 particules) & Tissu XPBD (128x128) via Rust / wgpu (Vulkan WGSL Compute)
// Pipeline 100 % GPU : Morton Z-order 18 bits -> Scan 2 niveaux -> Scatter SoA -> Poly6 + Tait + Spiky + Viscosite + Tissu XPBD.

use bytemuck::{Pod, Zeroable};
use lab03_piste_d_wgpu::GpuCtx;
use std::f32::consts::PI;
use std::time::Instant;

const N_PART: usize = 262_144;
const N_CELLS: usize = 262_144;
const CLOTH_N: usize = 128;
const N_CLOTH: usize = 16_384;
const N_STEPS: usize = 100;
const D0: f32 = 0.024;
const H: f32 = 0.048;
const TANK_X: f32 = 3.072;
const TANK_Y: f32 = 2.304;
const TANK_Z: f32 = 1.920;
const CLOTH_X0: f32 = 1.66;
const CLOTH_Y0: f32 = 0.25;
const CLOTH_Z0: f32 = 0.16;
const CLOTH_SPAN: f32 = 1.60;
const CLOTH_REST: f32 = CLOTH_SPAN / 127.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SphParams {
    poly6_c: f32,
    spiky_c: f32,
    visc_c: f32,
    pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ClothPassParams {
    kind: u32,
    parity: u32,
    p0: u32,
    p1: u32,
}

fn build_init_fluid() -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let mut pos = Vec::with_capacity(N_PART);
    let vel = vec![[0.0f32; 4]; N_PART];
    for iy in 0..64 {
        for iz in 0..64 {
            for ix in 0..64 {
                pos.push([0.05 + ix as f32 * D0, 0.05 + iy as f32 * D0, 0.19 + iz as f32 * D0, 0.0]);
            }
        }
    }
    (pos, vel)
}

fn build_init_cloth() -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let mut cpos = Vec::with_capacity(N_CLOTH);
    let cvel = vec![[0.0f32; 4]; N_CLOTH];
    for r in 0..CLOTH_N {
        for c in 0..CLOTH_N {
            let inv_m = if r == CLOTH_N - 1 { 0.0 } else { 1.0 / 0.015 };
            cpos.push([CLOTH_X0, CLOTH_Y0 + r as f32 * CLOTH_REST, CLOTH_Z0 + c as f32 * CLOTH_REST, inv_m]);
        }
    }
    (cpos, cvel)
}

const WGSL_SORT: &str = r#"
const N_PART: u32 = 262144u;
const H: f32 = 0.048;

@group(0) @binding(0) var<storage, read> pos_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> vel_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> pcell: array<u32>;
@group(0) @binding(3) var<storage, read_write> cell_cnt: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> cstart: array<u32>;
@group(0) @binding(5) var<storage, read_write> cursor: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> bsums: array<u32>;
@group(0) @binding(7) var<storage, read_write> pos_out: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> vel_out: array<vec4<f32>>;

fn expand_bits_6(v_in: u32) -> u32 {
    var v = v_in & 0x3Fu;
    v = (v | (v << 8u)) & 0x00F00Fu;
    v = (v | (v << 4u)) & 0x0C30C3u;
    v = (v | (v << 2u)) & 0x249249u;
    return v;
}
fn morton6(cx: i32, cy: i32, cz: i32) -> u32 {
    return (expand_bits_6(u32(cx)) << 2u) | (expand_bits_6(u32(cy)) << 1u) | expand_bits_6(u32(cz));
}

@compute @workgroup_size(256)
fn zero_cnt(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < 262144u) { atomicStore(&cell_cnt[gid.x], 0u); }
}

@compute @workgroup_size(256)
fn hash_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N_PART) { return; }
    let p = pos_in[i];
    let cx = clamp(i32(floor(p.x / H)), 0, 63);
    let cy = clamp(i32(floor(p.y / H)), 0, 47);
    let cz = clamp(i32(floor(p.z / H)), 0, 39);
    let m = morton6(cx, cy, cz);
    pcell[i] = m;
    atomicAdd(&cell_cnt[m], 1u);
}

var<workgroup> smem: array<u32, 256>;
@compute @workgroup_size(256)
fn scan_p1(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let gid = wid.x * 256u + tid;
    smem[tid] = atomicLoad(&cell_cnt[gid]);
    workgroupBarrier();
    for (var off: u32 = 1u; off < 256u; off = off << 1u) {
        var add: u32 = 0u;
        if (tid >= off) { add = smem[tid - off]; }
        workgroupBarrier();
        smem[tid] = smem[tid] + add;
        workgroupBarrier();
    }
    cstart[gid] = select(0u, smem[tid - 1u], tid > 0u);
    if (tid == 255u) { bsums[wid.x] = smem[255u]; }
}

// 1024 block sums -> 1 workgroup de 256 threads (4 elements par thread)
var<workgroup> smem4: array<u32, 256>;
@compute @workgroup_size(256)
fn scan_p2_1024(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let base = tid * 4u;
    let a0 = bsums[base + 0u];
    let a1 = bsums[base + 1u];
    let a2 = bsums[base + 2u];
    let a3 = bsums[base + 3u];
    let tot = a0 + a1 + a2 + a3;
    smem4[tid] = tot;
    workgroupBarrier();
    for (var off: u32 = 1u; off < 256u; off = off << 1u) {
        var add: u32 = 0u;
        if (tid >= off) { add = smem4[tid - off]; }
        workgroupBarrier();
        smem4[tid] = smem4[tid] + add;
        workgroupBarrier();
    }
    let pref = select(0u, smem4[tid - 1u], tid > 0u);
    bsums[base + 0u] = pref;
    bsums[base + 1u] = pref + a0;
    bsums[base + 2u] = pref + a0 + a1;
    bsums[base + 3u] = pref + a0 + a1 + a2;
}

@compute @workgroup_size(256)
fn scan_p3(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let gid = wid.x * 256u + lid.x;
    let v = cstart[gid] + bsums[wid.x];
    cstart[gid] = v;
    atomicStore(&cursor[gid], v);
}

@compute @workgroup_size(256)
fn scatter_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N_PART) { return; }
    let m = pcell[i];
    let dst = atomicAdd(&cursor[m], 1u);
    pos_out[dst] = pos_in[i];
    vel_out[dst] = vel_in[i];
}
"#;

const WGSL_SPH: &str = r#"
const N_PART: u32 = 262144u;
const CLOTH_N: i32 = 128;
const DT: f32 = 0.002;
const GRAV: f32 = -9.81;
const H: f32 = 0.048;
const H2: f32 = 0.002304;
const RHO0: f32 = 1000.0;
const MASS: f32 = 0.013824;
const K_TAIT: f32 = 14000.0;
const MU_VISC: f32 = 1.2;
const SIGMA_ST: f32 = 0.03;
const TANK_X: f32 = 3.072;
const TANK_Y: f32 = 2.304;
const TANK_Z: f32 = 1.920;
const CLOTH_X0: f32 = 1.66;
const CLOTH_Y0: f32 = 0.25;
const CLOTH_Z0: f32 = 0.16;
const CLOTH_SPAN: f32 = 1.60;
const CLOTH_REST: f32 = 1.60 / 127.0;

struct SphParams {
    poly6_c: f32,
    spiky_c: f32,
    visc_c: f32,
    pad: f32,
};

@group(0) @binding(0) var<uniform> prm: SphParams;
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cstart: array<u32>;
@group(0) @binding(4) var<storage, read> ccnt: array<u32>;
@group(0) @binding(5) var<storage, read_write> rho_p: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> pos_out: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> vel_out: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> cpos: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> cvel: array<vec4<f32>>;

fn expand_bits_6(v_in: u32) -> u32 {
    var v = v_in & 0x3Fu;
    v = (v | (v << 8u)) & 0x00F00Fu;
    v = (v | (v << 4u)) & 0x0C30C3u;
    v = (v | (v << 2u)) & 0x249249u;
    return v;
}
fn morton6(cx: i32, cy: i32, cz: i32) -> u32 {
    return (expand_bits_6(u32(cx)) << 2u) | (expand_bits_6(u32(cy)) << 1u) | expand_bits_6(u32(cz));
}

@compute @workgroup_size(256)
fn sph_density(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N_PART) { return; }
    let p = pos[i].xyz;
    let cx = clamp(i32(floor(p.x / H)), 0, 63);
    let cy = clamp(i32(floor(p.y / H)), 0, 47);
    let cz = clamp(i32(floor(p.z / H)), 0, 39);
    var rho: f32 = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let ny = cy + dy; if (ny < 0 || ny >= 48) { continue; }
        for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
            let nz = cz + dz; if (nz < 0 || nz >= 40) { continue; }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let nx = cx + dx; if (nx < 0 || nx >= 64) { continue; }
                let m = morton6(nx, ny, nz);
                let st = cstart[m];
                let en = st + ccnt[m];
                for (var j: u32 = st; j < en; j = j + 1u) {
                    let d = p - pos[j].xyz;
                    let r2 = dot(d, d);
                    if (r2 < H2) {
                        let diff = H2 - r2;
                        rho = rho + MASS * prm.poly6_c * diff * diff * diff;
                    }
                }
            }
        }
    }
    let rcl = max(rho, RHO0 * 0.5);
    let ratio = clamp(rcl / RHO0, 1.0, 1.25);
    let r2 = ratio * ratio;
    let prs = K_TAIT * (r2 * r2 * r2 * ratio - 1.0);
    rho_p[i] = vec2<f32>(rcl, prs);
}

@compute @workgroup_size(256)
fn sph_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= N_PART) { return; }
    var p = pos[i].xyz;
    var v = vel[i].xyz;
    let rpi = rho_p[i];
    let rho_i = rpi.x;
    let p_r2_i = rpi.y / (rho_i * rho_i);

    let cx = clamp(i32(floor(p.x / H)), 0, 63);
    let cy = clamp(i32(floor(p.y / H)), 0, 47);
    let cz = clamp(i32(floor(p.z / H)), 0, 39);
    var f = vec3<f32>(0.0, GRAV, 0.0);

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let ny = cy + dy; if (ny < 0 || ny >= 48) { continue; }
        for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
            let nz = cz + dz; if (nz < 0 || nz >= 40) { continue; }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let nx = cx + dx; if (nx < 0 || nx >= 64) { continue; }
                let m = morton6(nx, ny, nz);
                let st = cstart[m];
                let en = st + ccnt[m];
                for (var j: u32 = st; j < en; j = j + 1u) {
                    if (j == i) { continue; }
                    let d = p - pos[j].xyz;
                    let r2 = dot(d, d);
                    if (r2 < H2 && r2 > 1e-12) {
                        let r = sqrt(r2);
                        let hr = H - r;
                        let rpj = rho_p[j];
                        let f_p = -MASS * (p_r2_i + rpj.y / (rpj.x * rpj.x)) * prm.spiky_c * hr * hr / r;
                        let f_v = MU_VISC * MASS * prm.visc_c * hr / (rho_i * rpj.x);
                        let f_st = -SIGMA_ST * hr / r;
                        f = f + d * (f_p + f_st) + (vel[j].xyz - v) * f_v;
                    }
                }
            }
        }
    }

    if (abs(p.x - CLOTH_X0) < 0.35 && p.y >= CLOTH_Y0 - H && p.y <= CLOTH_Y0 + CLOTH_SPAN + H && p.z >= CLOTH_Z0 - H && p.z <= CLOTH_Z0 + CLOTH_SPAN + H) {
        let cr0 = clamp(i32(round((p.y - CLOTH_Y0) / CLOTH_REST)), 0, CLOTH_N - 1);
        let cc0 = clamp(i32(round((p.z - CLOTH_Z0) / CLOTH_REST)), 0, CLOTH_N - 1);
        for (var dr: i32 = -1; dr <= 1; dr = dr + 1) {
            let rr = cr0 + dr; if (rr < 0 || rr >= CLOTH_N) { continue; }
            for (var dc: i32 = -1; dc <= 1; dc = dc + 1) {
                let cc = cc0 + dc; if (cc < 0 || cc >= CLOTH_N) { continue; }
                let vi = u32(rr * CLOTH_N + cc);
                let d = p - cpos[vi].xyz;
                let d2 = dot(d, d);
                if (d2 < H2 && d2 > 1e-12) {
                    let r = sqrt(d2);
                    let w = 1.0 - r / H;
                    f = f + (cvel[vi].xyz - v) * (18.0 * w) + (d / r) * (12.0 * w);
                }
            }
        }
    }

    f = clamp(f, vec3<f32>(-120.0), vec3<f32>(120.0));
    v = clamp(v + f * DT, vec3<f32>(-15.0), vec3<f32>(15.0));
    p = p + v * DT;
    let eps = 0.012;
    if (p.x < eps) { p.x = eps; v.x = v.x * -0.3; }
    if (p.x > TANK_X - eps) { p.x = TANK_X - eps; v.x = v.x * -0.3; }
    if (p.y < eps) { p.y = eps; v.y = v.y * -0.3; }
    if (p.y > TANK_Y - eps) { p.y = TANK_Y - eps; v.y = v.y * -0.3; }
    if (p.z < eps) { p.z = eps; v.z = v.z * -0.3; }
    if (p.z > TANK_Z - eps) { p.z = TANK_Z - eps; v.z = v.z * -0.3; }
    pos_out[i] = vec4<f32>(p, 0.0);
    vel_out[i] = vec4<f32>(v, 0.0);
}
"#;

const WGSL_CLOTH: &str = r#"
const CLOTH_N: u32 = 128u;
const N_CLOTH: u32 = 16384u;
const DT: f32 = 0.002;
const H: f32 = 0.048;
const H2: f32 = 0.002304;
const TANK_X: f32 = 3.072;
const TANK_Y: f32 = 2.304;
const TANK_Z: f32 = 1.920;
const CLOTH_REST: f32 = 1.60 / 127.0;

struct ClothPass {
    kind: u32,
    parity: u32,
    p0: u32,
    p1: u32,
};

@group(0) @binding(0) var<uniform> cp_prm: ClothPass;
@group(0) @binding(1) var<storage, read_write> cpos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> cprev: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> cvel: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> fpos: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> fvel: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> cstart: array<u32>;
@group(0) @binding(7) var<storage, read> ccnt: array<u32>;

fn expand_bits_6(v_in: u32) -> u32 {
    var v = v_in & 0x3Fu;
    v = (v | (v << 8u)) & 0x00F00Fu;
    v = (v | (v << 4u)) & 0x0C30C3u;
    v = (v | (v << 2u)) & 0x249249u;
    return v;
}
fn morton6(cx: i32, cy: i32, cz: i32) -> u32 {
    return (expand_bits_6(u32(cx)) << 2u) | (expand_bits_6(u32(cy)) << 1u) | expand_bits_6(u32(cz));
}

@compute @workgroup_size(256)
fn cloth_couple(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vi = gid.x;
    if (vi >= N_CLOTH) { return; }
    var cp = cpos[vi];
    cprev[vi] = cp;
    if (cp.w <= 0.0) { return; }
    var cv = cvel[vi].xyz;
    let cx = clamp(i32(floor(cp.x / H)), 0, 63);
    let cy = clamp(i32(floor(cp.y / H)), 0, 47);
    let cz = clamp(i32(floor(cp.z / H)), 0, 39);
    var f = vec3<f32>(0.0, -9.81, 0.0);

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let ny = cy + dy; if (ny < 0 || ny >= 48) { continue; }
        for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
            let nz = cz + dz; if (nz < 0 || nz >= 40) { continue; }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let nx = cx + dx; if (nx < 0 || nx >= 64) { continue; }
                let m = morton6(nx, ny, nz);
                let st = cstart[m];
                let en = st + ccnt[m];
                for (var j: u32 = st; j < en; j = j + 1u) {
                    let d = fpos[j].xyz - cp.xyz;
                    let d2 = dot(d, d);
                    if (d2 < H2) {
                        let w = 1.0 - sqrt(d2) / H;
                        f = f + (fvel[j].xyz - cv) * (10.0 * w);
                    }
                }
            }
        }
    }
    f = clamp(f, vec3<f32>(-80.0), vec3<f32>(80.0));
    cv = cv + f * DT;
    cp = vec4<f32>(cp.xyz + cv * DT, cp.w);
    cpos[vi] = cp;
    cvel[vi] = vec4<f32>(cv, 0.0);
}

fn solve_pair(a: u32, b: u32, rest: f32, alpha: f32) {
    var pa = cpos[a]; var pb = cpos[b];
    let wa = pa.w; let wb = pb.w;
    let wsum = wa + wb;
    if (wsum <= 0.0) { return; }
    let d = pa.xyz - pb.xyz;
    let dist = max(length(d), 1e-6);
    let s = (-(dist - rest) / (wsum + alpha)) / dist;
    if (wa > 0.0) { cpos[a] = vec4<f32>(pa.xyz + d * (s * wa), wa); }
    if (wb > 0.0) { cpos[b] = vec4<f32>(pb.xyz - d * (s * wb), wb); }
}

@compute @workgroup_size(256)
fn cloth_xpbd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let k = cp_prm.kind;
    let par = cp_prm.parity;
    if (k == 0u) {
        let r = tid / 64u; let c = (tid % 64u) * 2u + par;
        if (r < CLOTH_N && c + 1u < CLOTH_N) { solve_pair(r * CLOTH_N + c, r * CLOTH_N + c + 1u, CLOTH_REST, 1e-4); }
    } else if (k == 1u) {
        let c = tid / 64u; let r = (tid % 64u) * 2u + par;
        if (c < CLOTH_N && r + 1u < CLOTH_N) { solve_pair(r * CLOTH_N + c, (r + 1u) * CLOTH_N + c, CLOTH_REST, 1e-4); }
    } else if (k == 2u) {
        let r = (tid / 127u) * 2u + par; let c = tid % 127u;
        if (r + 1u < CLOTH_N && c + 1u < CLOTH_N) { solve_pair(r * CLOTH_N + c, (r + 1u) * CLOTH_N + c + 1u, CLOTH_REST * 1.41421356, 2e-4); }
    } else if (k == 3u) {
        let r = (tid / 127u) * 2u + par; let c = tid % 127u;
        if (r + 1u < CLOTH_N && c + 1u < CLOTH_N) { solve_pair(r * CLOTH_N + c + 1u, (r + 1u) * CLOTH_N + c, CLOTH_REST * 1.41421356, 2e-4); }
    } else {
        let r = tid / 32u; let c = (tid % 32u) * 4u + par * 2u;
        if (r < CLOTH_N && c + 2u < CLOTH_N) { solve_pair(r * CLOTH_N + c, r * CLOTH_N + c + 2u, CLOTH_REST * 2.0, 2e-3); }
    }
}

@compute @workgroup_size(256)
fn cloth_vel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let vi = gid.x;
    if (vi >= N_CLOTH) { return; }
    var p = cpos[vi];
    if (p.w <= 0.0) { return; }
    let np = clamp(p.xyz, vec3<f32>(0.02), vec3<f32>(TANK_X - 0.02, TANK_Y - 0.02, TANK_Z - 0.02));
    cpos[vi] = vec4<f32>(np, p.w);
    let nv = clamp((np - cprev[vi].xyz) * (0.996 / DT), vec3<f32>(-12.0), vec3<f32>(12.0));
    cvel[vi] = vec4<f32>(nv, 0.0);
}
"#;

fn main() {
    let ctx = GpuCtx::init();
    let (pos0, vel0) = build_init_fluid();
    let (cpos0, cvel0) = build_init_cloth();
    let sph_prm = SphParams {
        poly6_c: 315.0 / (64.0 * PI * H.powi(9)),
        spiky_c: -45.0 / (PI * H.powi(6)),
        visc_c: 45.0 / (PI * H.powi(6)),
        pad: 0.0,
    };

    let p_sz = (N_PART * 16) as u64;
    let u_sz = (N_PART * 4) as u64;
    let c_sz = (N_CLOTH * 16) as u64;

    let mk_rw = |bytes: u64, src: bool| {
        let mut u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if src { u |= wgpu::BufferUsages::COPY_SRC; }
        ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: u, mapped_at_creation: false })
    };
    let buf_pos_a = mk_rw(p_sz, true);
    let buf_pos_b = mk_rw(p_sz, false);
    let buf_vel_a = mk_rw(p_sz, true);
    let buf_vel_b = mk_rw(p_sz, false);
    let buf_rhop = mk_rw((N_PART * 8) as u64, true);
    let buf_pcell = mk_rw(u_sz, false);
    let buf_ccnt = mk_rw(u_sz, false);
    let buf_cstart = mk_rw(u_sz, false);
    let buf_cursor = mk_rw(u_sz, false);
    let buf_bsums = mk_rw(1024 * 4, false);
    let buf_cpos = mk_rw(c_sz, true);
    let buf_cprev = mk_rw(c_sz, false);
    let buf_cvel = mk_rw(c_sz, false);

    let buf_sph_prm = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: std::mem::size_of::<SphParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    ctx.queue.write_buffer(&buf_sph_prm, 0, bytemuck::bytes_of(&sph_prm));

    // 10 buffers uniformes statiques (kind=0..4 x parity=0..1) pour 0 write_buffer dans les passes XPBD !
    let mut cp_bufs = Vec::new();
    for kind in 0..5u32 {
        for parity in 0..2u32 {
            let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None, size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&b, 0, bytemuck::bytes_of(&ClothPassParams { kind, parity, p0: 0, p1: 0 }));
            cp_bufs.push(b);
        }
    }

    let mk_read = |bytes: u64| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let r_pos = mk_read(p_sz); let r_vel = mk_read(p_sz);
    let r_rhop = mk_read((N_PART * 8) as u64); let r_cpos = mk_read(c_sz);

    let m_sort = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL_SORT.into()) });
    let m_sph = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL_SPH.into()) });
    let m_cloth = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(WGSL_CLOTH.into()) });
    let mk_pipe = |m: &wgpu::ShaderModule, ep: &str| ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(ep), layout: None, module: m, entry_point: Some(ep), compilation_options: Default::default(), cache: None,
    });

    let p_zero = mk_pipe(&m_sort, "zero_cnt");
    let p_hash = mk_pipe(&m_sort, "hash_count");
    let p_sc1 = mk_pipe(&m_sort, "scan_p1");
    let p_sc2 = mk_pipe(&m_sort, "scan_p2_1024");
    let p_sc3 = mk_pipe(&m_sort, "scan_p3");
    let p_scat = mk_pipe(&m_sort, "scatter_soa");
    let p_dens = mk_pipe(&m_sph, "sph_density");
    let p_frc = mk_pipe(&m_sph, "sph_forces");
    let p_ccoup = mk_pipe(&m_cloth, "cloth_couple");
    let p_cxpbd = mk_pipe(&m_cloth, "cloth_xpbd");
    let p_cvel = mk_pipe(&m_cloth, "cloth_vel");

    let bg_zero = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_zero.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 3, resource: buf_ccnt.as_entire_binding() }],
    });
    let bg_hash = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_hash.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_pos_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_pcell.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_ccnt.as_entire_binding() },
        ],
    });
    let bg_sc1 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_sc1.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 3, resource: buf_ccnt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_cstart.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: buf_bsums.as_entire_binding() },
        ],
    });
    let bg_sc2 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_sc2.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 6, resource: buf_bsums.as_entire_binding() }],
    });
    let bg_sc3 = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_sc3.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 4, resource: buf_cstart.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_cursor.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: buf_bsums.as_entire_binding() },
        ],
    });
    let bg_scat = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_scat.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_pos_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_vel_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_pcell.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_cursor.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: buf_pos_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: buf_vel_b.as_entire_binding() },
        ],
    });
    let bg_dens = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_dens.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_sph_prm.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_pos_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_cstart.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_ccnt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_rhop.as_entire_binding() },
        ],
    });
    let bg_frc = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_frc.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_sph_prm.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_pos_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_vel_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_cstart.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_ccnt.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_rhop.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: buf_pos_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: buf_vel_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: buf_cpos.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: buf_cvel.as_entire_binding() },
        ],
    });
    let bg_ccoup = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_ccoup.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: buf_cpos.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_cprev.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_cvel.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_pos_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_vel_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: buf_cstart.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: buf_ccnt.as_entire_binding() },
        ],
    });
    let bg_cxpbds: Vec<wgpu::BindGroup> = cp_bufs.iter().map(|b| ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_cxpbd.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_cpos.as_entire_binding() },
        ],
    })).collect();
    let bg_cvel = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &p_cvel.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: buf_cpos.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_cprev.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_cvel.as_entire_binding() },
        ],
    });

    let reset = || {
        ctx.queue.write_buffer(&buf_pos_a, 0, bytemuck::cast_slice(&pos0));
        ctx.queue.write_buffer(&buf_vel_a, 0, bytemuck::cast_slice(&vel0));
        ctx.queue.write_buffer(&buf_cpos, 0, bytemuck::cast_slice(&cpos0));
        ctx.queue.write_buffer(&buf_cvel, 0, bytemuck::cast_slice(&cvel0));
    };

    let submit_step = || {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&p_zero); cp.set_bind_group(0, &bg_zero, &[]); cp.dispatch_workgroups(1024, 1, 1);
            cp.set_pipeline(&p_hash); cp.set_bind_group(0, &bg_hash, &[]); cp.dispatch_workgroups(1024, 1, 1);
            cp.set_pipeline(&p_sc1); cp.set_bind_group(0, &bg_sc1, &[]); cp.dispatch_workgroups(1024, 1, 1);
            cp.set_pipeline(&p_sc2); cp.set_bind_group(0, &bg_sc2, &[]); cp.dispatch_workgroups(1, 1, 1);
            cp.set_pipeline(&p_sc3); cp.set_bind_group(0, &bg_sc3, &[]); cp.dispatch_workgroups(1024, 1, 1);
            cp.set_pipeline(&p_scat); cp.set_bind_group(0, &bg_scat, &[]); cp.dispatch_workgroups(1024, 1, 1);
            cp.set_pipeline(&p_dens); cp.set_bind_group(0, &bg_dens, &[]); cp.dispatch_workgroups(1024, 1, 1);
            cp.set_pipeline(&p_frc); cp.set_bind_group(0, &bg_frc, &[]); cp.dispatch_workgroups(1024, 1, 1);
            cp.set_pipeline(&p_ccoup); cp.set_bind_group(0, &bg_ccoup, &[]); cp.dispatch_workgroups(64, 1, 1);
            cp.set_pipeline(&p_cxpbd);
            for _it in 0..4 {
                for parity in 0..2 {
                    for kind in 0..5 {
                        cp.set_bind_group(0, &bg_cxpbds[kind * 2 + parity], &[]);
                        cp.dispatch_workgroups(32, 1, 1);
                    }
                }
            }
            cp.set_pipeline(&p_cvel); cp.set_bind_group(0, &bg_cvel, &[]); cp.dispatch_workgroups(64, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    };

    reset();
    for _ in 0..3 { submit_step(); }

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
    enc_r.copy_buffer_to_buffer(&buf_pos_a, 0, &r_pos, 0, p_sz);
    enc_r.copy_buffer_to_buffer(&buf_vel_a, 0, &r_vel, 0, p_sz);
    enc_r.copy_buffer_to_buffer(&buf_rhop, 0, &r_rhop, 0, (N_PART * 8) as u64);
    enc_r.copy_buffer_to_buffer(&buf_cpos, 0, &r_cpos, 0, c_sz);
    ctx.queue.submit(Some(enc_r.finish()));

    let pf: Vec<[f32; 4]> = ctx.read_buffer(&r_pos, N_PART);
    let vf: Vec<[f32; 4]> = ctx.read_buffer(&r_vel, N_PART);
    let rpf: Vec<[f32; 2]> = ctx.read_buffer(&r_rhop, N_PART);
    let cpf: Vec<[f32; 4]> = ctx.read_buffer(&r_cpos, N_CLOTH);

    let mut nan_cnt = 0usize; let mut oob_cnt = 0usize;
    let mut rho_sum = 0.0f64; let mut front_x = 0.0f64; let mut mean_x = 0.0f64;
    for i in 0..N_PART {
        let p = pf[i]; let v = vf[i];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() || !v[0].is_finite() { nan_cnt += 1; continue; }
        if p[0] < -0.02 || p[0] > TANK_X + 0.02 || p[1] < -0.02 || p[1] > TANK_Y + 0.02 || p[2] < -0.02 || p[2] > TANK_Z + 0.02 { oob_cnt += 1; }
        rho_sum += rpf[i][0] as f64; mean_x += p[0] as f64;
        if (p[0] as f64) > front_x { front_x = p[0] as f64; }
    }
    let mut max_defl = 0.0f64;
    for v in &cpf {
        if !v[0].is_finite() { nan_cnt += 1; continue; }
        let d = (v[0] - CLOTH_X0).abs() as f64;
        if d > max_defl { max_defl = d; }
    }
    assert_eq!(nan_cnt, 0); assert_eq!(oob_cnt, 0);

    step_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = total_ms / (N_STEPS as f64);
    let p50 = step_ms[N_STEPS / 2];
    let p99 = step_ms[((N_STEPS as f64) * 0.99).min((N_STEPS - 1) as f64) as usize];
    let mpart_s = ((N_PART as f64) / (avg_ms / 1000.0)) / 1e6;
    let mean_rho = rho_sum / (N_PART as f64);
    let mean_x = mean_x / (N_PART as f64);
    let vram_mb = ((N_PART * 16 * 4 + N_PART * 8 + N_CELLS * 16 + N_CLOTH * 16 * 3) as f64) / (1024.0 * 1024.0);
    let chk = format!("fp:{:.1}:{:.3}:{:.3}", mean_rho, mean_x, max_defl);

    println!(
        "RESULT|exercise=ex16_sph_fluid_cloth|lang=rust_wgpu|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=MPart.steps/s|metric_val={:.2}|checksum={}",
        avg_ms, total_ms, vram_mb, mpart_s, chk
    );
    println!(
        "EXTRA|p50_ms={:.3}|p99_ms={:.3}|mpart_s={:.2}|pct_sort=0.0|pct_sph=0.0|pct_cloth=0.0|mean_rho={:.1}|front_x={:.3}|mean_x={:.3}|cloth_defl={:.3}|nan={}|oob={}",
        p50, p99, mpart_s, mean_rho, front_x, mean_x, max_defl, nan_cnt, oob_cnt
    );
}
