// LAB-03 Piste D - EX16 : Fluide SPH 3D (262 144 particules) & Couplage Tissu Deformable XPBD (128x128)
// Dam Break 3D -> Grille spatiale Morton Z-order 18 bits (262 144 cellules) -> Tri + Reordonnancement SoA ->
// Poly6 + Tait EOS + Spiky + Viscosite + Tension surface + Couplage bidirectionnel <-> Tissu XPBD 4 iterations graph-coloring.
// Modes : cpu | cuda | cuda_no_reorder

use cudarc::driver::{sys, CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use rayon::prelude::*;
use std::f32::consts::PI;
use std::time::Instant;

const NX_COL: usize = 64;
const NY_COL: usize = 64;
const NZ_COL: usize = 64;
const N_PART: usize = NX_COL * NY_COL * NZ_COL; // 262 144
const CLOTH_N: usize = 128;
const N_CLOTH: usize = CLOTH_N * CLOTH_N; // 16 384
const N_STEPS: usize = 100;
const DT: f32 = 0.002;
const GRAV: f32 = -9.81;

const D0: f32 = 0.024;
const H: f32 = 0.048;
const H2: f32 = H * H;
const RHO0: f32 = 1000.0;
const MASS: f32 = RHO0 * D0 * D0 * D0; // 0.013824 kg
const K_TAIT: f32 = 14000.0;
const MU_VISC: f32 = 1.2;
const SIGMA_ST: f32 = 0.03;

const TANK_X: f32 = 3.072; // 64 * 0.048
const TANK_Y: f32 = 2.304; // 48 * 0.048
const TANK_Z: f32 = 1.920; // 40 * 0.048
const N_CELLS: usize = 262_144; // 2^18 exact (Morton 6x6x6 bits = 1024 * 256)

const CLOTH_X0: f32 = 1.66;
const CLOTH_Y0: f32 = 0.25;
const CLOTH_Z0: f32 = 0.16;
const CLOTH_SPAN: f32 = 1.60;
const CLOTH_REST: f32 = CLOTH_SPAN / ((CLOTH_N - 1) as f32);

#[inline]
fn expand_bits_6(mut v: u32) -> u32 {
    v &= 0x3F;
    v = (v | (v << 8)) & 0x00F00F;
    v = (v | (v << 4)) & 0x0C30C3;
    v = (v | (v << 2)) & 0x249249;
    v
}

#[inline]
fn morton6(cx: u32, cy: u32, cz: u32) -> u32 {
    (expand_bits_6(cx) << 2) | (expand_bits_6(cy) << 1) | expand_bits_6(cz)
}

#[inline]
fn cell_xyz(p: [f32; 3]) -> (i32, i32, i32) {
    let cx = ((p[0] / H).floor() as i32).clamp(0, 63);
    let cy = ((p[1] / H).floor() as i32).clamp(0, 47);
    let cz = ((p[2] / H).floor() as i32).clamp(0, 39);
    (cx, cy, cz)
}

fn build_init_fluid() -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    // Bijection deterministe (k * 100003 % 262144) : meme ensemble exact de 262 144 particules,
    // mais ordre memoire melange (realiste en turbulence) afin d'eprouver reellement le cache-miss sans tri Z-order !
    let mut pos = vec![[0.0f32; 4]; N_PART];
    let vel = vec![[0.0f32; 4]; N_PART];
    let mut k = 0usize;
    for iy in 0..NY_COL {
        for iz in 0..NZ_COL {
            for ix in 0..NX_COL {
                let x = 0.05 + (ix as f32) * D0;
                let y = 0.05 + (iy as f32) * D0;
                let z = 0.19 + (iz as f32) * D0;
                let slot = (k.wrapping_mul(100_003)) & (N_PART - 1);
                pos[slot] = [x, y, z, 0.0];
                k += 1;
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
            let y = CLOTH_Y0 + (r as f32) * CLOTH_REST;
            let z = CLOTH_Z0 + (c as f32) * CLOTH_REST;
            let inv_m = if r == CLOTH_N - 1 { 0.0 } else { 1.0 / 0.015 };
            cpos.push([CLOTH_X0, y, z, inv_m]);
        }
    }
    (cpos, cvel)
}

fn eval_stats(pos: &[[f32; 4]], vel: &[[f32; 4]], rho_p: &[[f32; 2]], cpos: &[[f32; 4]]) -> (f64, f64, f64, f64, usize, usize) {
    let mut nan_cnt = 0usize;
    let mut oob_cnt = 0usize;
    let mut rho_sum = 0.0f64;
    let mut front_x = 0.0f64;
    let mut mean_x = 0.0f64;
    for i in 0..N_PART {
        let p = pos[i]; let v = vel[i];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() || !v[0].is_finite() { nan_cnt += 1; continue; }
        if p[0] < -0.02 || p[0] > TANK_X + 0.02 || p[1] < -0.02 || p[1] > TANK_Y + 0.02 || p[2] < -0.02 || p[2] > TANK_Z + 0.02 {
            oob_cnt += 1;
        }
        rho_sum += rho_p[i][0] as f64;
        mean_x += p[0] as f64;
        if (p[0] as f64) > front_x { front_x = p[0] as f64; }
    }
    let mut max_defl = 0.0f64;
    for v in cpos {
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() { nan_cnt += 1; continue; }
        let d = (v[0] - CLOTH_X0).abs() as f64;
        if d > max_defl { max_defl = d; }
    }
    (rho_sum / (N_PART as f64), front_x, mean_x / (N_PART as f64), max_defl, nan_cnt, oob_cnt)
}

fn solve_cloth_pair_cpu(cpos: &mut [[f32; 4]], a: usize, b: usize, rest: f32, alpha: f32) {
    let pa = cpos[a]; let pb = cpos[b];
    let wa = pa[3]; let wb = pb[3];
    let wsum = wa + wb;
    if wsum <= 0.0 { return; }
    let dx = pa[0] - pb[0]; let dy = pa[1] - pb[1]; let dz = pa[2] - pb[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
    let c_err = dist - rest;
    let lam = -c_err / (wsum + alpha);
    let s = lam / dist;
    if wa > 0.0 { cpos[a][0] += dx * s * wa; cpos[a][1] += dy * s * wa; cpos[a][2] += dz * s * wa; }
    if wb > 0.0 { cpos[b][0] -= dx * s * wb; cpos[b][1] -= dy * s * wb; cpos[b][2] -= dz * s * wb; }
}

fn run_cpu() {
    let (mut pos, mut vel) = build_init_fluid();
    let (mut cpos, mut cvel) = build_init_cloth();
    let mut pos_s = vec![[0.0f32; 4]; N_PART];
    let mut vel_s = vec![[0.0f32; 4]; N_PART];
    let mut rho_p = vec![[RHO0, 0.0f32]; N_PART];
    let mut acc = vec![[0.0f32; 4]; N_PART];
    let mut cprev = cpos.clone();
    let mut cforce = vec![[0.0f32; 3]; N_CLOTH];

    let mut cell_cnt = vec![0u32; N_CELLS];
    let mut cstart = vec![0u32; N_CELLS + 1];
    let mut cursor = vec![0u32; N_CELLS];
    let mut pcell = vec![0u32; N_PART];

    let poly6_c = 315.0 / (64.0 * PI * H.powi(9));
    let spiky_c = -45.0 / (PI * H.powi(6));
    let visc_c = 45.0 / (PI * H.powi(6));
    let rest_diag = CLOTH_REST * 1.41421356;
    let rest_bend = CLOTH_REST * 2.0;

    let mut step_ms = Vec::with_capacity(N_STEPS);
    let mut sort_ms = 0.0f64;
    let mut sph_ms = 0.0f64;
    let mut cloth_ms = 0.0f64;

    let t_all = Instant::now();
    for _step in 0..N_STEPS {
        let ts0 = Instant::now();

        // 1. Morton Z-order hash + Counting Sort + SoA Reorder
        let t0 = Instant::now();
        cell_cnt.fill(0);
        for i in 0..N_PART {
            let (cx, cy, cz) = cell_xyz([pos[i][0], pos[i][1], pos[i][2]]);
            let m = morton6(cx as u32, cy as u32, cz as u32);
            pcell[i] = m;
            cell_cnt[m as usize] += 1;
        }
        cstart[0] = 0;
        for c in 0..N_CELLS { cstart[c + 1] = cstart[c] + cell_cnt[c]; }
        cursor.copy_from_slice(&cstart[..N_CELLS]);
        for i in 0..N_PART {
            let c = pcell[i] as usize;
            let dst = cursor[c] as usize;
            cursor[c] += 1;
            pos_s[dst] = pos[i];
            vel_s[dst] = vel[i];
        }
        std::mem::swap(&mut pos, &mut pos_s);
        std::mem::swap(&mut vel, &mut vel_s);
        sort_ms += t0.elapsed().as_secs_f64() * 1000.0;

        // 2. SPH Density (Poly6 + Tait EOS) & Forces (Spiky + Viscosity + Surface Tension + Fluid<-Cloth)
        let t1 = Instant::now();
        let pos_r = &pos; let vel_r = &vel; let cs_r = &cstart;
        rho_p.par_iter_mut().enumerate().for_each(|(i, rp)| {
            let p = pos_r[i];
            let (cx, cy, cz) = cell_xyz([p[0], p[1], p[2]]);
            let mut rho = 0.0f32;
            for dy in -1..=1 {
                let ny = cy + dy; if ny < 0 || ny >= 48 { continue; }
                for dz in -1..=1 {
                    let nz = cz + dz; if nz < 0 || nz >= 40 { continue; }
                    for dx in -1..=1 {
                        let nx = cx + dx; if nx < 0 || nx >= 64 { continue; }
                        let m = morton6(nx as u32, ny as u32, nz as u32) as usize;
                        let st = cs_r[m] as usize;
                        let en = cs_r[m + 1] as usize;
                        for j in st..en {
                            let q = pos_r[j];
                            let ddx = p[0] - q[0]; let ddy = p[1] - q[1]; let ddz = p[2] - q[2];
                            let r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            if r2 < H2 {
                                let d = H2 - r2;
                                rho += MASS * poly6_c * d * d * d;
                            }
                        }
                    }
                }
            }
            let r_cl = rho.max(RHO0 * 0.5);
            let ratio = (r_cl / RHO0).clamp(1.0, 1.25);
            let r2 = ratio * ratio;
            let r7 = r2 * r2 * r2 * ratio;
            let prs = K_TAIT * (r7 - 1.0);
            *rp = [r_cl, prs];
        });

        let rp_r = &rho_p;
        let cp_r = &cpos; let cv_r = &cvel;
        acc.par_iter_mut().enumerate().for_each(|(i, ai)| {
            let p = pos_r[i]; let v = vel_r[i];
            let rho_i = rp_r[i][0]; let prs_i = rp_r[i][1];
            let p_over_r2_i = prs_i / (rho_i * rho_i);
            let (cx, cy, cz) = cell_xyz([p[0], p[1], p[2]]);
            let mut fx = 0.0f32; let mut fy = GRAV; let mut fz = 0.0f32;

            for dy in -1..=1 {
                let ny = cy + dy; if ny < 0 || ny >= 48 { continue; }
                for dz in -1..=1 {
                    let nz = cz + dz; if nz < 0 || nz >= 40 { continue; }
                    for dx in -1..=1 {
                        let nx = cx + dx; if nx < 0 || nx >= 64 { continue; }
                        let m = morton6(nx as u32, ny as u32, nz as u32) as usize;
                        let st = cs_r[m] as usize;
                        let en = cs_r[m + 1] as usize;
                        for j in st..en {
                            if j == i { continue; }
                            let q = pos_r[j];
                            let ddx = p[0] - q[0]; let ddy = p[1] - q[1]; let ddz = p[2] - q[2];
                            let r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            if r2 < H2 && r2 > 1e-12 {
                                let r = r2.sqrt();
                                let hr = H - r;
                                let rho_j = rp_r[j][0]; let prs_j = rp_r[j][1];
                                let f_p = -MASS * (p_over_r2_i + prs_j / (rho_j * rho_j)) * spiky_c * hr * hr / r;
                                fx += ddx * f_p; fy += ddy * f_p; fz += ddz * f_p;

                                let vj = vel_r[j];
                                let f_v = MU_VISC * MASS * visc_c * hr / (rho_i * rho_j);
                                fx += (vj[0] - v[0]) * f_v; fy += (vj[1] - v[1]) * f_v; fz += (vj[2] - v[2]) * f_v;

                                // Tension de surface (cohesion douce)
                                let f_st = -SIGMA_ST * hr;
                                fx += (ddx / r) * f_st; fy += (ddy / r) * f_st; fz += (ddz / r) * f_st;
                            }
                        }
                    }
                }
            }
            // Reaction tissu -> fluide (zone proche rideau)
            if (p[0] - CLOTH_X0).abs() < 0.35 && p[1] >= CLOTH_Y0 - H && p[1] <= CLOTH_Y0 + CLOTH_SPAN + H && p[2] >= CLOTH_Z0 - H && p[2] <= CLOTH_Z0 + CLOTH_SPAN + H {
                let cr0 = (((p[1] - CLOTH_Y0) / CLOTH_REST).round() as i32).clamp(0, (CLOTH_N - 1) as i32);
                let cc0 = (((p[2] - CLOTH_Z0) / CLOTH_REST).round() as i32).clamp(0, (CLOTH_N - 1) as i32);
                for dr in -1..=1 {
                    let rr = cr0 + dr; if rr < 0 || rr >= CLOTH_N as i32 { continue; }
                    for dc in -1..=1 {
                        let cc = cc0 + dc; if cc < 0 || cc >= CLOTH_N as i32 { continue; }
                        let vi = (rr as usize) * CLOTH_N + (cc as usize);
                        let cp = cp_r[vi]; let cv = cv_r[vi];
                        let ddx = p[0] - cp[0]; let ddy = p[1] - cp[1]; let ddz = p[2] - cp[2];
                        let d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                        if d2 < H2 && d2 > 1e-12 {
                            let d = d2.sqrt();
                            let w = 1.0 - d / H;
                            fx += (cv[0] - v[0]) * (18.0 * w) + (ddx / d) * (12.0 * w);
                            fy += (cv[1] - v[1]) * (18.0 * w) + (ddy / d) * (12.0 * w);
                            fz += (cv[2] - v[2]) * (18.0 * w) + (ddz / d) * (12.0 * w);
                        }
                    }
                }
            }
            *ai = [fx.clamp(-120.0, 120.0), fy.clamp(-120.0, 120.0), fz.clamp(-120.0, 120.0), 0.0];
        });

        // Integration fluide + confinement bassin
        pos.par_iter_mut().zip(vel.par_iter_mut()).zip(acc.par_iter()).for_each(|((p, v), a)| {
            v[0] = (v[0] + a[0] * DT).clamp(-15.0, 15.0);
            v[1] = (v[1] + a[1] * DT).clamp(-15.0, 15.0);
            v[2] = (v[2] + a[2] * DT).clamp(-15.0, 15.0);
            p[0] += v[0] * DT; p[1] += v[1] * DT; p[2] += v[2] * DT;
            let eps = 0.012f32;
            if p[0] < eps { p[0] = eps; v[0] *= -0.3; }
            if p[0] > TANK_X - eps { p[0] = TANK_X - eps; v[0] *= -0.3; }
            if p[1] < eps { p[1] = eps; v[1] *= -0.3; }
            if p[1] > TANK_Y - eps { p[1] = TANK_Y - eps; v[1] *= -0.3; }
            if p[2] < eps { p[2] = eps; v[2] *= -0.3; }
            if p[2] > TANK_Z - eps { p[2] = TANK_Z - eps; v[2] *= -0.3; }
        });
        sph_ms += t1.elapsed().as_secs_f64() * 1000.0;

        // 3. Couplage Fluide -> Tissu + Solveur XPBD 4 iterations (graph coloring)
        let t2 = Instant::now();
        let pos_r2 = &pos; let vel_r2 = &vel;
        cforce.par_iter_mut().enumerate().for_each(|(vi, cf)| {
            let cp = cpos[vi]; let cv = cvel[vi];
            if cp[3] <= 0.0 { *cf = [0.0; 3]; return; }
            let (cx, cy, cz) = cell_xyz([cp[0], cp[1], cp[2]]);
            let mut fx = 0.0f32; let mut fy = GRAV; let mut fz = 0.0f32;
            for dy in -1..=1 {
                let ny = cy + dy; if ny < 0 || ny >= 48 { continue; }
                for dz in -1..=1 {
                    let nz = cz + dz; if nz < 0 || nz >= 40 { continue; }
                    for dx in -1..=1 {
                        let nx = cx + dx; if nx < 0 || nx >= 64 { continue; }
                        let m = morton6(nx as u32, ny as u32, nz as u32) as usize;
                        let st = cs_r[m] as usize; let en = cs_r[m + 1] as usize;
                        for j in st..en {
                            let q = pos_r2[j]; let qv = vel_r2[j];
                            let ddx = q[0] - cp[0]; let ddy = q[1] - cp[1]; let ddz = q[2] - cp[2];
                            let d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                            if d2 < H2 {
                                let w = 1.0 - d2.sqrt() / H;
                                fx += (qv[0] - cv[0]) * (10.0 * w);
                                fy += (qv[1] - cv[1]) * (10.0 * w);
                                fz += (qv[2] - cv[2]) * (10.0 * w);
                            }
                        }
                    }
                }
            }
            *cf = [fx.clamp(-80.0, 80.0), fy.clamp(-80.0, 80.0), fz.clamp(-80.0, 80.0)];
        });

        cprev.copy_from_slice(&cpos);
        for vi in 0..N_CLOTH {
            if cpos[vi][3] > 0.0 {
                cvel[vi][0] += cforce[vi][0] * DT;
                cvel[vi][1] += cforce[vi][1] * DT;
                cvel[vi][2] += cforce[vi][2] * DT;
                cpos[vi][0] += cvel[vi][0] * DT;
                cpos[vi][1] += cvel[vi][1] * DT;
                cpos[vi][2] += cvel[vi][2] * DT;
            }
        }
        // 4 iterations XPBD graph-coloring (distance + cisaillement + flexion)
        for _it in 0..4 {
            for parity in 0..2 {
                for r in 0..CLOTH_N {
                    let mut c = parity;
                    while c + 1 < CLOTH_N { solve_cloth_pair_cpu(&mut cpos, r * CLOTH_N + c, r * CLOTH_N + c + 1, CLOTH_REST, 1e-4); c += 2; }
                }
                let mut r = parity;
                while r + 1 < CLOTH_N {
                    for c in 0..CLOTH_N { solve_cloth_pair_cpu(&mut cpos, r * CLOTH_N + c, (r + 1) * CLOTH_N + c, CLOTH_REST, 1e-4); }
                    r += 2;
                }
                let mut r2 = parity;
                while r2 + 1 < CLOTH_N {
                    for c in 0..(CLOTH_N - 1) {
                        solve_cloth_pair_cpu(&mut cpos, r2 * CLOTH_N + c, (r2 + 1) * CLOTH_N + c + 1, rest_diag, 2e-4);
                        solve_cloth_pair_cpu(&mut cpos, r2 * CLOTH_N + c + 1, (r2 + 1) * CLOTH_N + c, rest_diag, 2e-4);
                    }
                    r2 += 2;
                }
                for r3 in 0..CLOTH_N {
                    let mut c = parity * 2;
                    while c + 2 < CLOTH_N { solve_cloth_pair_cpu(&mut cpos, r3 * CLOTH_N + c, r3 * CLOTH_N + c + 2, rest_bend, 2e-3); c += 4; }
                }
            }
        }
        let inv_dt = 1.0 / DT;
        for vi in 0..N_CLOTH {
            if cpos[vi][3] > 0.0 {
                cpos[vi][0] = cpos[vi][0].clamp(0.02, TANK_X - 0.02);
                cpos[vi][1] = cpos[vi][1].clamp(0.02, TANK_Y - 0.02);
                cpos[vi][2] = cpos[vi][2].clamp(0.02, TANK_Z - 0.02);
                cvel[vi][0] = ((cpos[vi][0] - cprev[vi][0]) * inv_dt * 0.996).clamp(-12.0, 12.0);
                cvel[vi][1] = ((cpos[vi][1] - cprev[vi][1]) * inv_dt * 0.996).clamp(-12.0, 12.0);
                cvel[vi][2] = ((cpos[vi][2] - cprev[vi][2]) * inv_dt * 0.996).clamp(-12.0, 12.0);
            }
        }
        cloth_ms += t2.elapsed().as_secs_f64() * 1000.0;
        step_ms.push(ts0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
    let (mean_rho, front_x, mean_x, max_defl, nan_cnt, oob_cnt) = eval_stats(&pos, &vel, &rho_p, &cpos);
    assert_eq!(nan_cnt, 0); assert_eq!(oob_cnt, 0);

    step_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = total_ms / (N_STEPS as f64);
    let p50 = step_ms[N_STEPS / 2];
    let p99 = step_ms[((N_STEPS as f64) * 0.99).min((N_STEPS - 1) as f64) as usize];
    let mpart_s = ((N_PART as f64) / (avg_ms / 1000.0)) / 1e6;
    let tot_br = (sort_ms + sph_ms + cloth_ms).max(1e-6);
    let chk = format!("fp:{:.1}:{:.3}:{:.3}", mean_rho, mean_x, max_defl);

    println!(
        "RESULT|exercise=ex16_sph_fluid_cloth|lang=rust_cpu|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb=0.00|metric_name=MPart.steps/s|metric_val={:.2}|checksum={}",
        avg_ms, total_ms, mpart_s, chk
    );
    println!(
        "EXTRA|p50_ms={:.3}|p99_ms={:.3}|mpart_s={:.2}|pct_sort={:.1}|pct_sph={:.1}|pct_cloth={:.1}|mean_rho={:.1}|front_x={:.3}|mean_x={:.3}|cloth_defl={:.3}|nan={}|oob={}",
        p50, p99, mpart_s, 100.0*sort_ms/tot_br, 100.0*sph_ms/tot_br, 100.0*cloth_ms/tot_br,
        mean_rho, front_x, mean_x, max_defl, nan_cnt, oob_cnt
    );
}

const CUDA_SRC: &str = r#"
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
"#;

fn run_cuda(no_reorder: bool) {
    let (pos0, vel0) = build_init_fluid();
    let (cpos0, cvel0) = build_init_cloth();
    let poly6_c = 315.0 / (64.0 * PI * H.powi(9));
    let spiky_c = -45.0 / (PI * H.powi(6));
    let visc_c = 45.0 / (PI * H.powi(6));

    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let mut opts = CompileOptions::default();
    opts.arch = Some("sm_86");
    let ptx = compile_ptx_with_opts(CUDA_SRC, opts).unwrap();
    let module = ctx.load_module(ptx).unwrap();

    let f_hash = module.load_function("hash_and_count").unwrap();
    let f_sc1 = module.load_function("scan_262k_p1").unwrap();
    let f_sc2 = module.load_function("scan_1024_p2").unwrap();
    let f_sc3 = module.load_function("scan_262k_p3").unwrap();
    let f_scat_soa = module.load_function("scatter_reorder_soa").unwrap();
    let f_scat_id = module.load_function("scatter_ids_only").unwrap();
    let f_dens_r = module.load_function("sph_density_reordered").unwrap();
    let f_dens_i = module.load_function("sph_density_indirect").unwrap();
    let f_frc_r = module.load_function("sph_forces_and_integrate").unwrap();
    let f_frc_i = module.load_function("sph_forces_indirect").unwrap();
    let f_cpred = module.load_function("cloth_predict_and_couple").unwrap();
    let f_cpred_i = module.load_function("cloth_predict_and_couple_indirect").unwrap();
    let f_cxpbd = module.load_function("cloth_xpbd_color_pass").unwrap();
    let f_cvel = module.load_function("cloth_update_vel").unwrap();

    let flat = |v: &[[f32; 4]]| -> &[f32] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const f32, v.len() * 4) } };
    let d_pos0 = stream.clone_htod(flat(&pos0)).unwrap();
    let d_vel0 = stream.clone_htod(flat(&vel0)).unwrap();
    let d_cpos0 = stream.clone_htod(flat(&cpos0)).unwrap();
    let d_cvel0 = stream.clone_htod(flat(&cvel0)).unwrap();

    let mut d_pos_a: CudaSlice<f32> = stream.alloc_zeros(N_PART * 4).unwrap();
    let mut d_pos_b: CudaSlice<f32> = stream.alloc_zeros(N_PART * 4).unwrap();
    let mut d_vel_a: CudaSlice<f32> = stream.alloc_zeros(N_PART * 4).unwrap();
    let mut d_vel_b: CudaSlice<f32> = stream.alloc_zeros(N_PART * 4).unwrap();
    let mut d_rhop: CudaSlice<f32> = stream.alloc_zeros(N_PART * 2).unwrap();
    let mut d_pcell: CudaSlice<u32> = stream.alloc_zeros(N_PART).unwrap();
    let mut d_ccnt: CudaSlice<u32> = stream.alloc_zeros(N_CELLS).unwrap();
    let mut d_cstart: CudaSlice<u32> = stream.alloc_zeros(N_CELLS).unwrap();
    let mut d_cursor: CudaSlice<u32> = stream.alloc_zeros(N_CELLS).unwrap();
    let mut d_bsums: CudaSlice<u32> = stream.alloc_zeros(1024).unwrap();
    let mut d_sids: CudaSlice<u32> = stream.alloc_zeros(N_PART).unwrap();

    let mut d_cpos: CudaSlice<f32> = stream.alloc_zeros(N_CLOTH * 4).unwrap();
    let mut d_cprev: CudaSlice<f32> = stream.alloc_zeros(N_CLOTH * 4).unwrap();
    let mut d_cvel: CudaSlice<f32> = stream.alloc_zeros(N_CLOTH * 4).unwrap();

    let cfg_p = LaunchConfig { grid_dim: ((N_PART as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_s2 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
    let cfg_c = LaunchConfig { grid_dim: ((N_CLOTH as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_cp = LaunchConfig { grid_dim: (32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    let mut run_steps = |n_steps: usize, record_prof: bool| -> (f64, Vec<f64>, f64, f64, f64) {
        stream.memcpy_dtod(&d_pos0, &mut d_pos_a).unwrap();
        stream.memcpy_dtod(&d_vel0, &mut d_vel_a).unwrap();
        stream.memcpy_dtod(&d_cpos0, &mut d_cpos).unwrap();
        stream.memcpy_dtod(&d_cvel0, &mut d_cvel).unwrap();
        stream.synchronize().unwrap();

        let mut step_ms = Vec::with_capacity(n_steps);
        let mut sort_ms = 0.0f64; let mut sph_ms = 0.0f64; let mut cloth_ms = 0.0f64;
        let t_all = Instant::now();
        for step in 0..n_steps {
            let ts0 = Instant::now();
            let prof = record_prof && (step % 5 == 0);
            let ev0 = if prof { Some(stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap()) } else { None };
            stream.memset_zeros(&mut d_ccnt).unwrap();
            unsafe {
                stream.launch_builder(&f_hash).arg(&d_pos_a).arg(&mut d_pcell).arg(&mut d_ccnt).launch(cfg_p).unwrap();
                stream.launch_builder(&f_sc1).arg(&d_ccnt).arg(&mut d_cstart).arg(&mut d_bsums).launch(cfg_p).unwrap();
                stream.launch_builder(&f_sc2).arg(&mut d_bsums).launch(cfg_s2).unwrap();
                stream.launch_builder(&f_sc3).arg(&mut d_cstart).arg(&mut d_cursor).arg(&d_bsums).launch(cfg_p).unwrap();
                if no_reorder {
                    stream.launch_builder(&f_scat_id).arg(&d_pcell).arg(&mut d_cursor).arg(&mut d_sids).launch(cfg_p).unwrap();
                } else {
                    stream.launch_builder(&f_scat_soa).arg(&d_pos_a).arg(&d_vel_a).arg(&d_pcell).arg(&mut d_cursor).arg(&mut d_pos_b).arg(&mut d_vel_b).launch(cfg_p).unwrap();
                }
            }
            let ev1 = if prof { Some(stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap()) } else { None };
            unsafe {
                if no_reorder {
                    stream.launch_builder(&f_dens_i).arg(&d_pos_a).arg(&d_cstart).arg(&d_ccnt).arg(&d_sids).arg(&mut d_rhop).arg(&poly6_c).launch(cfg_p).unwrap();
                    stream.launch_builder(&f_frc_i).arg(&mut d_pos_b).arg(&mut d_vel_b).arg(&d_pos_a).arg(&d_vel_a).arg(&d_cstart).arg(&d_ccnt).arg(&d_sids).arg(&d_rhop).arg(&d_cpos).arg(&d_cvel).arg(&spiky_c).arg(&visc_c).launch(cfg_p).unwrap();
                    // Swap B -> A pour le pas suivant
                    std::mem::swap(&mut d_pos_a, &mut d_pos_b);
                    std::mem::swap(&mut d_vel_a, &mut d_vel_b);
                } else {
                    // d_pos_b / d_vel_b contiennent deja les donnees reordonnees Morton !
                    stream.launch_builder(&f_dens_r).arg(&d_pos_b).arg(&d_cstart).arg(&d_ccnt).arg(&mut d_rhop).arg(&poly6_c).launch(cfg_p).unwrap();
                    stream.launch_builder(&f_frc_r).arg(&mut d_pos_a).arg(&mut d_vel_a).arg(&d_pos_b).arg(&d_vel_b).arg(&d_cstart).arg(&d_ccnt).arg(&d_rhop).arg(&d_cpos).arg(&d_cvel).arg(&spiky_c).arg(&visc_c).launch(cfg_p).unwrap();
                }
            }
            let ev2 = if prof { Some(stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap()) } else { None };
            unsafe {
                if no_reorder {
                    stream.launch_builder(&f_cpred_i).arg(&mut d_cpos).arg(&mut d_cprev).arg(&mut d_cvel).arg(&d_pos_a).arg(&d_vel_a).arg(&d_cstart).arg(&d_ccnt).arg(&d_sids).launch(cfg_c).unwrap();
                } else {
                    stream.launch_builder(&f_cpred).arg(&mut d_cpos).arg(&mut d_cprev).arg(&mut d_cvel).arg(&d_pos_b).arg(&d_vel_b).arg(&d_cstart).arg(&d_ccnt).launch(cfg_c).unwrap();
                }
                for _it in 0..4 {
                    for parity in 0..2i32 {
                        for kind in 0..5i32 {
                            stream.launch_builder(&f_cxpbd).arg(&mut d_cpos).arg(&kind).arg(&parity).launch(cfg_cp).unwrap();
                        }
                    }
                }
                stream.launch_builder(&f_cvel).arg(&mut d_cpos).arg(&d_cprev).arg(&mut d_cvel).launch(cfg_c).unwrap();
            }
            if prof {
                let ev3 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
                ev3.synchronize().unwrap();
                sort_ms += ev0.unwrap().elapsed_ms(ev1.as_ref().unwrap()).unwrap() as f64;
                sph_ms += ev1.unwrap().elapsed_ms(ev2.as_ref().unwrap()).unwrap() as f64;
                cloth_ms += ev2.unwrap().elapsed_ms(&ev3).unwrap() as f64;
            } else {
                stream.synchronize().unwrap();
            }
            step_ms.push(ts0.elapsed().as_secs_f64() * 1000.0);
        }
        (t_all.elapsed().as_secs_f64() * 1000.0, step_ms, sort_ms, sph_ms, cloth_ms)
    };

    // Warmup 3 steps
    let _ = run_steps(3, false);
    let (total_ms, mut step_ms, sort_ms, sph_ms, cloth_ms) = run_steps(N_STEPS, true);

    let pf = stream.clone_dtoh(&d_pos_a).unwrap();
    let vf = stream.clone_dtoh(&d_vel_a).unwrap();
    let rpf = stream.clone_dtoh(&d_rhop).unwrap();
    let cpf = stream.clone_dtoh(&d_cpos).unwrap();
    let to4 = |v: &[f32]| -> Vec<[f32; 4]> { v.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect() };
    let to2 = |v: &[f32]| -> Vec<[f32; 2]> { v.chunks_exact(2).map(|c| [c[0], c[1]]).collect() };
    let (mean_rho, front_x, mean_x, max_defl, nan_cnt, oob_cnt) = eval_stats(&to4(&pf), &to4(&vf), &to2(&rpf), &to4(&cpf));
    assert_eq!(nan_cnt, 0); assert_eq!(oob_cnt, 0);

    step_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = total_ms / (N_STEPS as f64);
    let p50 = step_ms[N_STEPS / 2];
    let p99 = step_ms[((N_STEPS as f64) * 0.99).min((N_STEPS - 1) as f64) as usize];
    let mpart_s = ((N_PART as f64) / (avg_ms / 1000.0)) / 1e6;
    let tot_br = (sort_ms + sph_ms + cloth_ms).max(1e-6);
    let vram_mb = ((N_PART * 16 * 6 + N_PART * 8 + N_CELLS * 12 + N_PART * 8 + N_CLOTH * 16 * 5) as f64) / (1024.0 * 1024.0);
    let lang = if no_reorder { "rust_cuda_no_reorder" } else { "rust_cuda" };
    let chk = format!("fp:{:.1}:{:.3}:{:.3}", mean_rho, mean_x, max_defl);

    println!(
        "RESULT|exercise=ex16_sph_fluid_cloth|lang={}|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=MPart.steps/s|metric_val={:.2}|checksum={}",
        lang, avg_ms, total_ms, vram_mb, mpart_s, chk
    );
    println!(
        "EXTRA|p50_ms={:.3}|p99_ms={:.3}|mpart_s={:.2}|pct_sort={:.1}|pct_sph={:.1}|pct_cloth={:.1}|mean_rho={:.1}|front_x={:.3}|mean_x={:.3}|cloth_defl={:.3}|nan={}|oob={}",
        p50, p99, mpart_s, 100.0*sort_ms/tot_br, 100.0*sph_ms/tot_br, 100.0*cloth_ms/tot_br,
        mean_rho, front_x, mean_x, max_defl, nan_cnt, oob_cnt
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
        "cuda_no_reorder" => run_cuda(true),
        _ => run_cuda(false),
    }
}
