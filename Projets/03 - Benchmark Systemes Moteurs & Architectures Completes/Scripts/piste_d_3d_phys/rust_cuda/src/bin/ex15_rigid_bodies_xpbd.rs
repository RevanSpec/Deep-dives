// LAB-03 Piste D - EX15 : Moteur Physique Corps Rigides (Broadphase Spatiale, Narrowphase & XPBD + Friction Coulomb)
// Scenario : "Entonnoir & Avalanche" - 16 384 corps rigides (rayons 1:3, masses 1:10), 240 pas x 4 sous-pas = 960 sous-pas.
// Modes : cpu | cuda | cuda_cugraph

use cudarc::driver::{sys, CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use rayon::prelude::*;
use std::time::Instant;

const N_BODIES: usize = 16_384;
const N_STEPS: usize = 240;
const SUBSTEPS: usize = 4;
const SUB_DT: f32 = 1.0 / 240.0;
const GRAV: f32 = -9.81;
const SOLVER_ITERS: usize = 2;
const MAX_NEIGH: usize = 24;

const CELL_SIZE: f32 = 0.62;
const GMIN_X: f32 = -8.06;
const GMIN_Y: f32 = -0.20;
const GMIN_Z: f32 = -8.06;
const GX: usize = 26;
const GY: usize = 48;
const GZ: usize = 26;
const N_CELLS: usize = GX * GY * GZ; // 32 448
const N_CELLS_PAD: usize = 32_768;   // 128 * 256 (exact pour scan 2 passes GPU)

const BOX_HX: f32 = 7.5;
const BOX_HZ: f32 = 7.5;
const BOX_YMAX: f32 = 36.0;
const RAMP_CX: f32 = 4.80;
const RAMP_CY: f32 = 9.80;
const RAMP_HX: f32 = 4.15;
const RAMP_HY: f32 = 0.35;
const RAMP_COS: f32 = 0.80209576; // cos(0.64)
const RAMP_SIN: f32 = 0.59719544; // sin(0.64)
const OMEGA_RELAX: f32 = 0.45;
const ALPHA_COMPL: f32 = 1e-6;
const MU_S: f32 = 0.6;
const MU_D: f32 = 0.4;

#[inline]
fn pcg_u32(mut v: u32) -> u32 {
    v = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((v >> ((v >> 28).wrapping_add(4))) ^ v).wrapping_mul(277803737);
    (w >> 22) ^ w
}

struct InitScene {
    pos_r: Vec<[f32; 4]>,     // x, y, z, r
    vel_im: Vec<[f32; 4]>,    // vx, vy, vz, inv_m
    omega_ii: Vec<[f32; 4]>,  // wx, wy, wz, inv_I
    quat: Vec<[f32; 4]>,      // qx, qy, qz, qw
}

fn build_init_scene() -> InitScene {
    let mut pos_r = Vec::with_capacity(N_BODIES);
    let mut vel_im = Vec::with_capacity(N_BODIES);
    let mut omega_ii = Vec::with_capacity(N_BODIES);
    let mut quat = Vec::with_capacity(N_BODIES);
    for i in 0..N_BODIES {
        let ix = i % 32;
        let iz = (i / 32) % 32;
        let iy = i / 1024;
        let h = pcg_u32((i as u32).wrapping_mul(747796405).wrapping_add(12345));
        let u0 = ((h & 0xFFFF) as f32) / 65535.0;
        let u1 = (((h >> 16) & 0xFFFF) as f32) / 65535.0;
        let r = 0.10 + 0.20 * u0; // ratio 1:3 exact
        let m = 1.0 + 9.0 * u1;   // ratio 1:10 exact
        let inv_m = 1.0 / m;
        let inv_i = 1.0 / (0.4 * m * r * r);
        let x = -6.7 + (ix as f32) * (13.4 / 31.0) + (u0 - 0.5) * 0.06;
        let z = -6.7 + (iz as f32) * (13.4 / 31.0) + (u1 - 0.5) * 0.06;
        let y = 13.0 + (iy as f32) * 0.68 + ((u0 + u1) - 1.0) * 0.04;
        pos_r.push([x, y, z, r]);
        vel_im.push([0.0, 0.0, 0.0, inv_m]);
        omega_ii.push([0.0, 0.0, 0.0, inv_i]);
        quat.push([0.0, 0.0, 0.0, 1.0]);
    }
    InitScene { pos_r, vel_im, omega_ii, quat }
}

#[inline]
fn cell_coords(p: [f32; 3]) -> (usize, usize, usize) {
    let cx = (((p[0] - GMIN_X) / CELL_SIZE).floor() as isize).clamp(0, (GX - 1) as isize) as usize;
    let cy = (((p[1] - GMIN_Y) / CELL_SIZE).floor() as isize).clamp(0, (GY - 1) as isize) as usize;
    let cz = (((p[2] - GMIN_Z) / CELL_SIZE).floor() as isize).clamp(0, (GZ - 1) as isize) as usize;
    (cx, cy, cz)
}

#[inline]
fn solve_ramp_obb(px: f32, py: f32, r: f32, side: f32) -> (f32, f32, f32, f32, bool) {
    // side = -1 (rampe gauche), +1 (rampe droite) -> miroir sur X
    let sx = if side < 0.0 { px } else { -px };
    let dx = sx + RAMP_CX; // centre gauche = -RAMP_CX
    let dy = py - RAMP_CY;
    let lx = dx * RAMP_COS - dy * RAMP_SIN;
    let ly = dx * RAMP_SIN + dy * RAMP_COS;
    let qx = lx.clamp(-RAMP_HX, RAMP_HX);
    let qy = ly.clamp(-RAMP_HY, RAMP_HY);
    let rx = lx - qx;
    let ry = ly - qy;
    let d2 = rx * rx + ry * ry;
    if d2 >= r * r { return (0.0, 0.0, 0.0, 0.0, false); }
    let (nlx, nly, pen) = if d2 > 1e-10 {
        let d = d2.sqrt();
        (rx / d, ry / d, r - d)
    } else {
        // Centre dans l'OBB : repousser vers la face la plus proche
        let pen_x = RAMP_HX - lx.abs();
        let pen_y = RAMP_HY - ly.abs();
        if pen_y <= pen_x {
            (0.0, if ly >= 0.0 { 1.0 } else { -1.0 }, pen_y + r)
        } else {
            (if lx >= 0.0 { 1.0 } else { -1.0 }, 0.0, pen_x + r)
        }
    };
    let mut nwx = nlx * RAMP_COS + nly * RAMP_SIN;
    let nwy = -nlx * RAMP_SIN + nly * RAMP_COS;
    if side > 0.0 { nwx = -nwx; }
    (nwx * pen, nwy * pen, nwx, nwy, true)
}

#[inline]
fn apply_static_friction(
    px: &mut f32, py: &mut f32, pz: &mut f32,
    ox: f32, oy: f32, oz: f32,
    nx: f32, ny: f32, nz: f32, pen: f32, r: f32, inv_i: f32,
    dw: &mut [f32; 3],
) {
    let dx = *px - ox; let dy = *py - oy; let dz = *pz - oz;
    let vn = dx * nx + dy * ny + dz * nz;
    let tx = dx - vn * nx; let ty = dy - vn * ny; let tz = dz - vn * nz;
    let tl = (tx * tx + ty * ty + tz * tz).sqrt();
    if tl > 1e-7 && pen > 0.0 {
        let scale = if tl <= MU_S * pen { 1.0 } else { (MU_D * pen / tl).min(1.0) };
        let fx = -tx * scale; let fy = -ty * scale; let fz = -tz * scale;
        *px += fx; *py += fy; *pz += fz;
        // Couple angulaire r_vec x dp_t (r_vec = -r * n)
        let rx = -r * nx; let ry = -r * ny; let rz = -r * nz;
        dw[0] += (ry * fz - rz * fy) * inv_i * 0.25;
        dw[1] += (rz * fx - rx * fz) * inv_i * 0.25;
        dw[2] += (rx * fy - ry * fx) * inv_i * 0.25;
    }
}

fn eval_final_stats(pos_r: &[[f32; 4]], vel_im: &[[f32; 4]], omega_ii: &[[f32; 4]]) -> (f64, f64, f64, f64, f64, usize, usize) {
    // Recalcule grille pour mesurer penetration exacte sur l'etat final
    let mut cell_cnt = vec![0usize; N_CELLS];
    let mut bcell = vec![0usize; N_BODIES];
    for i in 0..N_BODIES {
        let (cx, cy, cz) = cell_coords([pos_r[i][0], pos_r[i][1], pos_r[i][2]]);
        let c = (cy * GZ + cz) * GX + cx;
        bcell[i] = c;
        cell_cnt[c] += 1;
    }
    let mut cstart = vec![0usize; N_CELLS + 1];
    for c in 0..N_CELLS { cstart[c + 1] = cstart[c] + cell_cnt[c]; }
    let mut cursor = cstart[..N_CELLS].to_vec();
    let mut sorted = vec![0usize; N_BODIES];
    for i in 0..N_BODIES {
        let c = bcell[i];
        sorted[cursor[c]] = i;
        cursor[c] += 1;
    }

    let mut nan_cnt = 0usize;
    let mut oob_cnt = 0usize;
    let mut com_y = 0.0f64;
    let mut tot_m = 0.0f64;
    let mut max_y = 0.0f64;
    let mut total_energy = 0.0f64;
    let mut max_pen_mm = 0.0f64;
    let mut sum_pen_ratio = 0.0f64;
    let mut pen_cnt = 0u64;

    for i in 0..N_BODIES {
        let p = pos_r[i]; let v = vel_im[i]; let w = omega_ii[i];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() || !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
            nan_cnt += 1; continue;
        }
        let r = p[3];
        if p[0].abs() > BOX_HX + 0.05 || p[2].abs() > BOX_HZ + 0.05 || p[1] < -0.05 || p[1] > BOX_YMAX + 0.5 {
            oob_cnt += 1;
        }
        let m = (1.0 / v[3]) as f64;
        let inertia = (1.0 / w[3]) as f64;
        com_y += m * (p[1] as f64);
        tot_m += m;
        if (p[1] + r) as f64 > max_y { max_y = (p[1] + r) as f64; }
        let v2 = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64;
        let w2 = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) as f64;
        total_energy += 0.5 * m * v2 + 0.5 * inertia * w2 + m * 9.81 * (p[1] as f64);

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
                        let ddx = p[0] - q[0]; let ddy = p[1] - q[1]; let ddz = p[2] - q[2];
                        let rs = r + q[3];
                        let d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                        if d2 < rs * rs {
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
    (com_y / tot_m.max(1e-9), max_y, total_energy, max_pen_mm, mean_pen_pct, nan_cnt, oob_cnt)
}

fn run_cpu() {
    let sc = build_init_scene();
    let mut pos = sc.pos_r;
    let mut prev_pos = pos.clone();
    let mut pos_next = pos.clone();
    let mut vel = sc.vel_im;
    let mut omega = sc.omega_ii;
    let mut quat = sc.quat;

    let mut cell_cnt = vec![0usize; N_CELLS];
    let mut cstart = vec![0usize; N_CELLS + 1];
    let mut cursor = vec![0usize; N_CELLS];
    let mut bcell = vec![0usize; N_BODIES];
    let mut sorted = vec![0usize; N_BODIES];
    let mut neigh_idx = vec![0u32; N_BODIES * MAX_NEIGH];
    let mut neigh_cnt = vec![0u32; N_BODIES];
    let mut d_omega = vec![[0.0f32; 3]; N_BODIES];

    let mut step_ms = Vec::with_capacity(N_STEPS);
    let mut broad_ms_tot = 0.0f64;
    let mut narrow_ms_tot = 0.0f64;
    let mut solver_ms_tot = 0.0f64;
    let mut contacts_tot = 0u64;

    let t_all = Instant::now();
    for _step in 0..N_STEPS {
        let ts0 = Instant::now();
        for _sub in 0..SUBSTEPS {
            // 1. Predict
            prev_pos.copy_from_slice(&pos);
            pos.par_iter_mut().zip(vel.par_iter_mut()).zip(omega.par_iter()).zip(quat.par_iter_mut()).for_each(|(((p, v), w), q)| {
                v[1] += GRAV * SUB_DT;
                p[0] += v[0] * SUB_DT;
                p[1] += v[1] * SUB_DT;
                p[2] += v[2] * SUB_DT;
                let hdt = 0.5 * SUB_DT;
                let qx = q[0]; let qy = q[1]; let qz = q[2]; let qw = q[3];
                let dqx = hdt * ( w[0] * qw + w[1] * qz - w[2] * qy);
                let dqy = hdt * (-w[0] * qz + w[1] * qw + w[2] * qx);
                let dqz = hdt * ( w[0] * qy - w[1] * qx + w[2] * qw);
                let dqw = hdt * (-w[0] * qx - w[1] * qy - w[2] * qz);
                let nx = qx + dqx; let ny = qy + dqy; let nz = qz + dqz; let nw = qw + dqw;
                let inv_l = 1.0 / (nx * nx + ny * ny + nz * nz + nw * nw).sqrt().max(1e-12);
                *q = [nx * inv_l, ny * inv_l, nz * inv_l, nw * inv_l];
            });

            // 2. Broadphase (uniform 3D spatial hash)
            let tb0 = Instant::now();
            cell_cnt.fill(0);
            for i in 0..N_BODIES {
                let (cx, cy, cz) = cell_coords([pos[i][0], pos[i][1], pos[i][2]]);
                let c = (cy * GZ + cz) * GX + cx;
                bcell[i] = c;
                cell_cnt[c] += 1;
            }
            cstart[0] = 0;
            for c in 0..N_CELLS { cstart[c + 1] = cstart[c] + cell_cnt[c]; }
            cursor.copy_from_slice(&cstart[..N_CELLS]);
            for i in 0..N_BODIES {
                let c = bcell[i];
                sorted[cursor[c]] = i;
                cursor[c] += 1;
            }
            broad_ms_tot += tb0.elapsed().as_secs_f64() * 1000.0;

            // 3. Narrowphase (27 cellules voisines -> liste de contacts)
            let tn0 = Instant::now();
            let pos_ref = &pos;
            let sorted_ref = &sorted;
            let cstart_ref = &cstart;
            let pair_sum: u64 = neigh_idx
                .par_chunks_mut(MAX_NEIGH)
                .zip(neigh_cnt.par_iter_mut())
                .enumerate()
                .map(|(i, (nlist, ncnt))| {
                    let p = pos_ref[i];
                    let r = p[3];
                    let (cx, cy, cz) = cell_coords([p[0], p[1], p[2]]);
                    let mut k = 0usize;
                    let mut pairs_hi = 0u64;
                    for dy in -1isize..=1 {
                        let ny = cy as isize + dy; if ny < 0 || ny >= GY as isize { continue; }
                        for dz in -1isize..=1 {
                            let nz = cz as isize + dz; if nz < 0 || nz >= GZ as isize { continue; }
                            for dx in -1isize..=1 {
                                let nx = cx as isize + dx; if nx < 0 || nx >= GX as isize { continue; }
                                let c = ((ny as usize) * GZ + (nz as usize)) * GX + (nx as usize);
                                for &j in &sorted_ref[cstart_ref[c]..cstart_ref[c + 1]] {
                                    if j == i { continue; }
                                    let q = pos_ref[j];
                                    let ddx = p[0] - q[0]; let ddy = p[1] - q[1]; let ddz = p[2] - q[2];
                                    let rs = r + q[3] + 0.015;
                                    if ddx * ddx + ddy * ddy + ddz * ddz < rs * rs {
                                        if j > i { pairs_hi += 1; }
                                        if k < MAX_NEIGH { nlist[k] = j as u32; k += 1; }
                                    }
                                }
                            }
                        }
                    }
                    *ncnt = k as u32;
                    pairs_hi
                })
                .sum();
            contacts_tot += pair_sum;
            narrow_ms_tot += tn0.elapsed().as_secs_f64() * 1000.0;

            // 4. XPBD Solver (2 iterations Jacobi amorti + friction Coulomb statique/dynamique + parois/rampes)
            let tsv0 = Instant::now();
            d_omega.par_iter_mut().for_each(|dw| *dw = [0.0; 3]);
            let alpha_dt2 = ALPHA_COMPL / (SUB_DT * SUB_DT);
            for _it in 0..SOLVER_ITERS {
                let pos_r = &pos;
                let prev_r = &prev_pos;
                let vel_r = &vel;
                let om_r = &omega;
                let nidx_r = &neigh_idx;
                let ncnt_r = &neigh_cnt;
                pos_next.par_iter_mut().zip(d_omega.par_iter_mut()).enumerate().for_each(|(i, (pn, dw))| {
                    let p = pos_r[i];
                    let op = prev_r[i];
                    let r = p[3];
                    let wi = vel_r[i][3];
                    let inv_i = om_r[i][3];
                    let mut dpx = 0.0f32; let mut dpy = 0.0f32; let mut dpz = 0.0f32;
                    let cnt = ncnt_r[i] as usize;
                    let base = i * MAX_NEIGH;
                    for k in 0..cnt {
                        let j = nidx_r[base + k] as usize;
                        let q = pos_r[j];
                        let oq = prev_r[j];
                        let dx = p[0] - q[0]; let dy = p[1] - q[1]; let dz = p[2] - q[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        let rs = r + q[3];
                        if d2 < rs * rs {
                            let dist = d2.sqrt().max(1e-6);
                            let nx = dx / dist; let ny = dy / dist; let nz = dz / dist;
                            let pen = rs - dist;
                            let wj = vel_r[j][3];
                            let wsum = wi + wj + alpha_dt2;
                            let corr_n = OMEGA_RELAX * (wi / wsum) * pen;
                            dpx += nx * corr_n; dpy += ny * corr_n; dpz += nz * corr_n;

                            // Friction Coulomb relative
                            let rdx = (p[0] - op[0]) - (q[0] - oq[0]);
                            let rdy = (p[1] - op[1]) - (q[1] - oq[1]);
                            let rdz = (p[2] - op[2]) - (q[2] - oq[2]);
                            let rdn = rdx * nx + rdy * ny + rdz * nz;
                            let tx = rdx - rdn * nx; let ty = rdy - rdn * ny; let tz = rdz - rdn * nz;
                            let tl = (tx * tx + ty * ty + tz * tz).sqrt();
                            if tl > 1e-7 {
                                let w_frac = wi / (wi + wj);
                                let fscale = if tl <= MU_S * corr_n { w_frac } else { ((MU_D * corr_n / tl).min(1.0)) * w_frac };
                                let fx = -tx * fscale; let fy = -ty * fscale; let fz = -tz * fscale;
                                dpx += fx; dpy += fy; dpz += fz;
                                let rx = -r * nx; let ry = -r * ny; let rz = -r * nz;
                                dw[0] += (ry * fz - rz * fy) * inv_i * 0.25;
                                dw[1] += (rz * fx - rx * fz) * inv_i * 0.25;
                                dw[2] += (rx * fy - ry * fx) * inv_i * 0.25;
                            }
                        }
                    }
                    let mut nx_p = p[0] + dpx; let mut ny_p = p[1] + dpy; let mut nz_p = p[2] + dpz;

                    // 2 rampes OBB de l'entonnoir
                    for &side in &[-1.0f32, 1.0f32] {
                        let (cx, cy, rnx, rny, hit) = solve_ramp_obb(nx_p, ny_p, r, side);
                        if hit {
                            let pen = (cx * cx + cy * cy).sqrt();
                            nx_p += cx; ny_p += cy;
                            apply_static_friction(&mut nx_p, &mut ny_p, &mut nz_p, op[0], op[1], op[2], rnx, rny, 0.0, pen, r, inv_i, dw);
                        }
                    }
                    // Parois de l'enceinte
                    if ny_p < r {
                        let pen = r - ny_p; ny_p = r;
                        apply_static_friction(&mut nx_p, &mut ny_p, &mut nz_p, op[0], op[1], op[2], 0.0, 1.0, 0.0, pen, r, inv_i, dw);
                    }
                    if ny_p > BOX_YMAX - r { ny_p = BOX_YMAX - r; }
                    if nx_p < -BOX_HX + r { nx_p = -BOX_HX + r; }
                    if nx_p > BOX_HX - r { nx_p = BOX_HX - r; }
                    if nz_p < -BOX_HZ + r { nz_p = -BOX_HZ + r; }
                    if nz_p > BOX_HZ - r { nz_p = BOX_HZ - r; }
                    *pn = [nx_p, ny_p, nz_p, r];
                });
                std::mem::swap(&mut pos, &mut pos_next);
            }

            // 5. Velocity update
            let inv_dt = 1.0 / SUB_DT;
            vel.par_iter_mut().zip(omega.par_iter_mut()).enumerate().for_each(|(i, (v, w))| {
                let p = pos[i]; let op = prev_pos[i];
                v[0] = ((p[0] - op[0]) * inv_dt * 0.999).clamp(-25.0, 25.0);
                v[1] = ((p[1] - op[1]) * inv_dt * 0.999).clamp(-25.0, 25.0);
                v[2] = ((p[2] - op[2]) * inv_dt * 0.999).clamp(-25.0, 25.0);
                w[0] = (w[0] * 0.992 + d_omega[i][0] * inv_dt).clamp(-20.0, 20.0);
                w[1] = (w[1] * 0.992 + d_omega[i][1] * inv_dt).clamp(-20.0, 20.0);
                w[2] = (w[2] * 0.992 + d_omega[i][2] * inv_dt).clamp(-20.0, 20.0);
            });
            solver_ms_tot += tsv0.elapsed().as_secs_f64() * 1000.0;
        }
        step_ms.push(ts0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;

    let (com_y, max_y, energy, max_pen_mm, mean_pen_pct, nan_cnt, oob_cnt) = eval_final_stats(&pos, &vel, &omega);
    assert_eq!(nan_cnt, 0, "NaN detectes!");
    assert_eq!(oob_cnt, 0, "Corps hors enceinte: {}", oob_cnt);
    step_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = total_ms / (N_STEPS as f64);
    let p50 = step_ms[N_STEPS / 2];
    let p99 = step_ms[((N_STEPS as f64) * 0.99).min((N_STEPS - 1) as f64) as usize];
    let pmax = *step_ms.last().unwrap();
    let avg_contacts = (contacts_tot as f64) / ((N_STEPS * SUBSTEPS) as f64);
    let chk = format!("fp:{:.3}:{:.3}:{:.0}", com_y, max_y, energy);

    println!(
        "RESULT|exercise=ex15_rigid_bodies_xpbd|lang=rust_cpu|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb=0.00|metric_name=ms/step|metric_val={:.3}|checksum={}",
        avg_ms, total_ms, p50, chk
    );
    println!(
        "EXTRA|p50_ms={:.3}|p99_ms={:.3}|max_ms={:.3}|broad_ms={:.3}|narrow_ms={:.3}|solver_ms={:.3}|contacts={:.0}|max_pen_mm={:.2}|mean_pen_pct={:.2}|com_y={:.3}|pile_h={:.3}|energy={:.1}|nan={}|oob={}",
        p50, p99, pmax, broad_ms_tot / N_STEPS as f64, narrow_ms_tot / N_STEPS as f64, solver_ms_tot / N_STEPS as f64,
        avg_contacts, max_pen_mm, mean_pen_pct, com_y, max_y, energy, nan_cnt, oob_cnt
    );
}

const CUDA_SRC: &str = r#"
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
"#;

fn run_cuda(use_graph: bool) {
    let sc = build_init_scene();
    let ctx = CudaContext::new(0).unwrap();
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream().unwrap();
    let mut opts = CompileOptions::default();
    opts.arch = Some("sm_86");
    let ptx = compile_ptx_with_opts(CUDA_SRC, opts).unwrap();
    let module = ctx.load_module(ptx).unwrap();

    let f_zero = module.load_function("zero_u32").unwrap();
    let f_pred = module.load_function("predict_and_count").unwrap();
    let f_scan1 = module.load_function("scan_blocks_256").unwrap();
    let f_scan2 = module.load_function("scan_block_sums_128").unwrap();
    let f_scan3 = module.load_function("scan_add_offsets").unwrap();
    let f_scat = module.load_function("scatter_bodies").unwrap();
    let f_narrow = module.load_function("narrowphase_contacts").unwrap();
    let f_xpbd = module.load_function("xpbd_jacobi_iter").unwrap();
    let f_vel = module.load_function("update_velocities").unwrap();

    let flat = |v: &[[f32; 4]]| -> &[f32] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f32, v.len() * 4) } };
    let d_pos0 = stream.clone_htod(flat(&sc.pos_r)).unwrap();
    let d_vel0 = stream.clone_htod(flat(&sc.vel_im)).unwrap();
    let d_om0 = stream.clone_htod(flat(&sc.omega_ii)).unwrap();
    let d_q0 = stream.clone_htod(flat(&sc.quat)).unwrap();

    let mut d_pos_a: CudaSlice<f32> = stream.alloc_zeros(N_BODIES * 4).unwrap();
    let mut d_pos_b: CudaSlice<f32> = stream.alloc_zeros(N_BODIES * 4).unwrap();
    let mut d_prev: CudaSlice<f32> = stream.alloc_zeros(N_BODIES * 4).unwrap();
    let mut d_vel: CudaSlice<f32> = stream.alloc_zeros(N_BODIES * 4).unwrap();
    let mut d_om: CudaSlice<f32> = stream.alloc_zeros(N_BODIES * 4).unwrap();
    let mut d_q: CudaSlice<f32> = stream.alloc_zeros(N_BODIES * 4).unwrap();
    let mut d_dom: CudaSlice<f32> = stream.alloc_zeros(N_BODIES * 4).unwrap();

    let mut d_ccnt: CudaSlice<u32> = stream.alloc_zeros(N_CELLS_PAD).unwrap();
    let mut d_cstart: CudaSlice<u32> = stream.alloc_zeros(N_CELLS_PAD).unwrap();
    let mut d_cursor: CudaSlice<u32> = stream.alloc_zeros(N_CELLS_PAD).unwrap();
    let mut d_bsums: CudaSlice<u32> = stream.alloc_zeros(128).unwrap();
    let mut d_bcell: CudaSlice<i32> = stream.alloc_zeros(N_BODIES).unwrap();
    let mut d_sorted: CudaSlice<u32> = stream.alloc_zeros(N_BODIES).unwrap();
    let mut d_nidx: CudaSlice<u32> = stream.alloc_zeros(N_BODIES * MAX_NEIGH).unwrap();
    let mut d_ncnt: CudaSlice<u32> = stream.alloc_zeros(N_BODIES).unwrap();
    let mut d_pairs: CudaSlice<u64> = stream.alloc_zeros(1).unwrap();

    let cfg_b = LaunchConfig { grid_dim: ((N_BODIES as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_c = LaunchConfig { grid_dim: ((N_CELLS_PAD as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_s2 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    let n_cells_i32 = N_CELLS_PAD as i32;

    // Warmup 2 steps
    stream.memcpy_dtod(&d_pos0, &mut d_pos_a).unwrap();
    stream.memcpy_dtod(&d_vel0, &mut d_vel).unwrap();
    stream.memcpy_dtod(&d_om0, &mut d_om).unwrap();
    stream.memcpy_dtod(&d_q0, &mut d_q).unwrap();
    stream.memset_zeros(&mut d_pairs).unwrap();
    for _ in 0..(2 * SUBSTEPS) {
        unsafe {
            stream.launch_builder(&f_zero).arg(&mut d_ccnt).arg(&n_cells_i32).launch(cfg_c).unwrap();
            stream.launch_builder(&f_pred).arg(&mut d_pos_a).arg(&mut d_prev).arg(&mut d_vel).arg(&d_om).arg(&mut d_q).arg(&mut d_ccnt).arg(&mut d_bcell).arg(&mut d_dom).launch(cfg_b).unwrap();
            stream.launch_builder(&f_scan1).arg(&d_ccnt).arg(&mut d_cstart).arg(&mut d_bsums).launch(cfg_c).unwrap();
            stream.launch_builder(&f_scan2).arg(&mut d_bsums).launch(cfg_s2).unwrap();
            stream.launch_builder(&f_scan3).arg(&mut d_cstart).arg(&mut d_cursor).arg(&d_bsums).launch(cfg_c).unwrap();
            stream.launch_builder(&f_scat).arg(&d_bcell).arg(&mut d_cursor).arg(&mut d_sorted).launch(cfg_b).unwrap();
            stream.launch_builder(&f_narrow).arg(&d_pos_a).arg(&d_cstart).arg(&d_ccnt).arg(&d_sorted).arg(&mut d_nidx).arg(&mut d_ncnt).arg(&mut d_pairs).launch(cfg_b).unwrap();
            // 2 iterations Jacobi : A->B puis B->A (d_pos_a toujours a jour !)
            stream.launch_builder(&f_xpbd).arg(&d_pos_a).arg(&mut d_pos_b).arg(&d_prev).arg(&d_vel).arg(&d_om).arg(&d_nidx).arg(&d_ncnt).arg(&mut d_dom).launch(cfg_b).unwrap();
            stream.launch_builder(&f_xpbd).arg(&d_pos_b).arg(&mut d_pos_a).arg(&d_prev).arg(&d_vel).arg(&d_om).arg(&d_nidx).arg(&d_ncnt).arg(&mut d_dom).launch(cfg_b).unwrap();
            stream.launch_builder(&f_vel).arg(&d_pos_a).arg(&d_prev).arg(&mut d_vel).arg(&mut d_om).arg(&d_dom).launch(cfg_b).unwrap();
        }
    }
    stream.synchronize().unwrap();

    let mut step_ms = Vec::with_capacity(N_STEPS);
    let mut broad_ms_tot = 0.0f64;
    let mut narrow_ms_tot = 0.0f64;
    let mut solver_ms_tot = 0.0f64;

    stream.memcpy_dtod(&d_pos0, &mut d_pos_a).unwrap();
    stream.memcpy_dtod(&d_vel0, &mut d_vel).unwrap();
    stream.memcpy_dtod(&d_om0, &mut d_om).unwrap();
    stream.memcpy_dtod(&d_q0, &mut d_q).unwrap();
    stream.memset_zeros(&mut d_pairs).unwrap();
    stream.synchronize().unwrap();

    let total_ms = if use_graph {
        // Capture 1 pas complet (4 sous-pas = 40 kernels) en 1 seul CUDA Graph !
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        for _sub in 0..SUBSTEPS {
            unsafe {
                stream.launch_builder(&f_zero).arg(&mut d_ccnt).arg(&n_cells_i32).launch(cfg_c).unwrap();
                stream.launch_builder(&f_pred).arg(&mut d_pos_a).arg(&mut d_prev).arg(&mut d_vel).arg(&d_om).arg(&mut d_q).arg(&mut d_ccnt).arg(&mut d_bcell).arg(&mut d_dom).launch(cfg_b).unwrap();
                stream.launch_builder(&f_scan1).arg(&d_ccnt).arg(&mut d_cstart).arg(&mut d_bsums).launch(cfg_c).unwrap();
                stream.launch_builder(&f_scan2).arg(&mut d_bsums).launch(cfg_s2).unwrap();
                stream.launch_builder(&f_scan3).arg(&mut d_cstart).arg(&mut d_cursor).arg(&d_bsums).launch(cfg_c).unwrap();
                stream.launch_builder(&f_scat).arg(&d_bcell).arg(&mut d_cursor).arg(&mut d_sorted).launch(cfg_b).unwrap();
                stream.launch_builder(&f_narrow).arg(&d_pos_a).arg(&d_cstart).arg(&d_ccnt).arg(&d_sorted).arg(&mut d_nidx).arg(&mut d_ncnt).arg(&mut d_pairs).launch(cfg_b).unwrap();
                stream.launch_builder(&f_xpbd).arg(&d_pos_a).arg(&mut d_pos_b).arg(&d_prev).arg(&d_vel).arg(&d_om).arg(&d_nidx).arg(&d_ncnt).arg(&mut d_dom).launch(cfg_b).unwrap();
                stream.launch_builder(&f_xpbd).arg(&d_pos_b).arg(&mut d_pos_a).arg(&d_prev).arg(&d_vel).arg(&d_om).arg(&d_nidx).arg(&d_ncnt).arg(&mut d_dom).launch(cfg_b).unwrap();
                stream.launch_builder(&f_vel).arg(&d_pos_a).arg(&d_prev).arg(&mut d_vel).arg(&mut d_om).arg(&d_dom).launch(cfg_b).unwrap();
            }
        }
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().expect("empty graph");
        graph.upload().unwrap();
        stream.synchronize().unwrap();

        let t_all = Instant::now();
        for _step in 0..N_STEPS {
            let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
            graph.launch().unwrap();
            let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
            ev_e.synchronize().unwrap();
            step_ms.push(ev_s.elapsed_ms(&ev_e).unwrap() as f64);
        }
        t_all.elapsed().as_secs_f64() * 1000.0
    } else {
        let t_all = Instant::now();
        for step in 0..N_STEPS {
            let ts0 = Instant::now();
            // Echantillonne ventilation detaillee tous les 12 pas pour zero overhead sur le reste
            let profile = (step % 12) == 0;
            for _sub in 0..SUBSTEPS {
                let ev0 = if profile { Some(stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap()) } else { None };
                unsafe {
                    stream.launch_builder(&f_zero).arg(&mut d_ccnt).arg(&n_cells_i32).launch(cfg_c).unwrap();
                    stream.launch_builder(&f_pred).arg(&mut d_pos_a).arg(&mut d_prev).arg(&mut d_vel).arg(&d_om).arg(&mut d_q).arg(&mut d_ccnt).arg(&mut d_bcell).arg(&mut d_dom).launch(cfg_b).unwrap();
                    stream.launch_builder(&f_scan1).arg(&d_ccnt).arg(&mut d_cstart).arg(&mut d_bsums).launch(cfg_c).unwrap();
                    stream.launch_builder(&f_scan2).arg(&mut d_bsums).launch(cfg_s2).unwrap();
                    stream.launch_builder(&f_scan3).arg(&mut d_cstart).arg(&mut d_cursor).arg(&d_bsums).launch(cfg_c).unwrap();
                    stream.launch_builder(&f_scat).arg(&d_bcell).arg(&mut d_cursor).arg(&mut d_sorted).launch(cfg_b).unwrap();
                }
                let ev1 = if profile { Some(stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap()) } else { None };
                unsafe {
                    stream.launch_builder(&f_narrow).arg(&d_pos_a).arg(&d_cstart).arg(&d_ccnt).arg(&d_sorted).arg(&mut d_nidx).arg(&mut d_ncnt).arg(&mut d_pairs).launch(cfg_b).unwrap();
                }
                let ev2 = if profile { Some(stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap()) } else { None };
                unsafe {
                    stream.launch_builder(&f_xpbd).arg(&d_pos_a).arg(&mut d_pos_b).arg(&d_prev).arg(&d_vel).arg(&d_om).arg(&d_nidx).arg(&d_ncnt).arg(&mut d_dom).launch(cfg_b).unwrap();
                    stream.launch_builder(&f_xpbd).arg(&d_pos_b).arg(&mut d_pos_a).arg(&d_prev).arg(&d_vel).arg(&d_om).arg(&d_nidx).arg(&d_ncnt).arg(&mut d_dom).launch(cfg_b).unwrap();
                    stream.launch_builder(&f_vel).arg(&d_pos_a).arg(&d_prev).arg(&mut d_vel).arg(&mut d_om).arg(&d_dom).launch(cfg_b).unwrap();
                }
                if profile {
                    let ev3 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
                    ev3.synchronize().unwrap();
                    broad_ms_tot += ev0.unwrap().elapsed_ms(ev1.as_ref().unwrap()).unwrap() as f64;
                    narrow_ms_tot += ev1.unwrap().elapsed_ms(ev2.as_ref().unwrap()).unwrap() as f64;
                    solver_ms_tot += ev2.unwrap().elapsed_ms(&ev3).unwrap() as f64;
                }
            }
            stream.synchronize().unwrap();
            step_ms.push(ts0.elapsed().as_secs_f64() * 1000.0);
        }
        t_all.elapsed().as_secs_f64() * 1000.0
    };

    let pos_f = stream.clone_dtoh(&d_pos_a).unwrap();
    let vel_f = stream.clone_dtoh(&d_vel).unwrap();
    let om_f = stream.clone_dtoh(&d_om).unwrap();
    let pairs_tot = stream.clone_dtoh(&d_pairs).unwrap()[0];

    let to_arr4 = |v: &[f32]| -> Vec<[f32; 4]> {
        v.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
    };
    let (com_y, max_y, energy, max_pen_mm, mean_pen_pct, nan_cnt, oob_cnt) =
        eval_final_stats(&to_arr4(&pos_f), &to_arr4(&vel_f), &to_arr4(&om_f));
    assert_eq!(nan_cnt, 0, "NaN detectes!");
    assert_eq!(oob_cnt, 0, "Corps hors enceinte: {}", oob_cnt);

    step_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = total_ms / (N_STEPS as f64);
    let p50 = step_ms[N_STEPS / 2];
    let p99 = step_ms[((N_STEPS as f64) * 0.99).min((N_STEPS - 1) as f64) as usize];
    let pmax = *step_ms.last().unwrap();
    let avg_contacts = (pairs_tot as f64) / ((N_STEPS * SUBSTEPS) as f64);
    let prof_steps = (N_STEPS / 12) as f64;
    let (bm, nm, sm) = if use_graph { (0.0, 0.0, 0.0) } else { (broad_ms_tot / prof_steps, narrow_ms_tot / prof_steps, solver_ms_tot / prof_steps) };
    let vram_mb = ((N_BODIES * 16 * 11 + N_CELLS_PAD * 12 + N_BODIES * MAX_NEIGH * 4) as f64) / (1024.0 * 1024.0);
    let lang = if use_graph { "rust_cuda_cugraph" } else { "rust_cuda" };
    let chk = format!("fp:{:.3}:{:.3}:{:.0}", com_y, max_y, energy);

    println!(
        "RESULT|exercise=ex15_rigid_bodies_xpbd|lang={}|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=ms/step|metric_val={:.3}|checksum={}",
        lang, avg_ms, total_ms, vram_mb, p50, chk
    );
    println!(
        "EXTRA|p50_ms={:.3}|p99_ms={:.3}|max_ms={:.3}|broad_ms={:.3}|narrow_ms={:.3}|solver_ms={:.3}|contacts={:.0}|max_pen_mm={:.2}|mean_pen_pct={:.2}|com_y={:.3}|pile_h={:.3}|energy={:.1}|nan={}|oob={}",
        p50, p99, pmax, bm, nm, sm, avg_contacts, max_pen_mm, mean_pen_pct, com_y, max_y, energy, nan_cnt, oob_cnt
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "cuda".to_string();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--mode" && i + 1 < args.len() { mode = args[i + 1].clone(); i += 2; }
        else { i += 1; }
    }
    match mode.as_str() {
        "cpu" => run_cpu(),
        "cuda_cugraph" => run_cuda(true),
        _ => run_cuda(false),
    }
}
