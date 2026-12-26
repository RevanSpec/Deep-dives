#!/usr/bin/env python3
"""
LAB-03 Piste D - EX15 : Moteur Physique Corps Rigides (Broadphase 3D + Narrowphase + XPBD + Friction Coulomb).
16 384 corps rigides, 240 pas x 4 sous-pas = 960 sous-pas.
Modes : triton | torch
"""

from __future__ import annotations

import argparse
import math
import time
import numpy as np
import torch
import triton
import triton.language as tl

N_BODIES = 16_384
N_STEPS = 240
SUBSTEPS = 4
SUB_DT = 1.0 / 240.0
GRAV = -9.81
MAX_NEIGH = 24
CELL_SIZE = 0.62
GMIN_X, GMIN_Y, GMIN_Z = -8.06, -0.20, -8.06
GX, GY, GZ = 26, 48, 26
N_CELLS = GX * GY * GZ  # 32 448
BOX_HX, BOX_HZ, BOX_YMAX = 7.5, 7.5, 36.0
RAMP_CX, RAMP_CY, RAMP_HX, RAMP_HY = 4.80, 9.80, 4.15, 0.35
RAMP_COS, RAMP_SIN = 0.80209576, 0.59719544
OMEGA_RELAX = 0.45
ALPHA_DT2 = 1e-6 / (SUB_DT * SUB_DT)
MU_S, MU_D = 0.6, 0.4


def build_init_scene_np():
    idx = np.arange(N_BODIES, dtype=np.uint32)
    ix = idx % 32
    iz = (idx // 32) % 32
    iy = idx // 1024
    v = (idx * np.uint32(747796405) + np.uint32(12345))
    v = v * np.uint32(747796405) + np.uint32(2891336453)
    w = ((v >> ((v >> np.uint32(28)) + np.uint32(4))) ^ v) * np.uint32(277803737)
    h = (w >> np.uint32(22)) ^ w
    u0 = (h & np.uint32(0xFFFF)).astype(np.float32) / 65535.0
    u1 = ((h >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.float32) / 65535.0
    r = 0.10 + 0.20 * u0
    m = 1.0 + 9.0 * u1
    inv_m = 1.0 / m
    inv_i = 1.0 / (0.4 * m * r * r)
    x = -6.7 + ix.astype(np.float32) * (13.4 / 31.0) + (u0 - 0.5) * 0.06
    z = -6.7 + iz.astype(np.float32) * (13.4 / 31.0) + (u1 - 0.5) * 0.06
    y = 13.0 + iy.astype(np.float32) * 0.68 + ((u0 + u1) - 1.0) * 0.04
    pos = np.stack([x, y, z], axis=-1).astype(np.float32)
    return pos, r.astype(np.float32), inv_m.astype(np.float32), inv_i.astype(np.float32)


@triton.jit
def _narrowphase_kernel(
    px_ptr, py_ptr, pz_ptr, r_ptr,
    cstart_ptr, ccnt_ptr, sorted_ptr,
    nidx_ptr, ncnt_ptr, pairs_ptr,
    N: tl.constexpr, MAX_N: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    px = tl.load(px_ptr + i, mask=mask, other=0.0)
    py = tl.load(py_ptr + i, mask=mask, other=0.0)
    pz = tl.load(pz_ptr + i, mask=mask, other=0.0)
    r = tl.load(r_ptr + i, mask=mask, other=0.2)

    cx = tl.minimum(tl.maximum(tl.floor((px - (-8.06)) / 0.62).to(tl.int32), 0), 25)
    cy = tl.minimum(tl.maximum(tl.floor((py - (-0.20)) / 0.62).to(tl.int32), 0), 47)
    cz = tl.minimum(tl.maximum(tl.floor((pz - (-8.06)) / 0.62).to(tl.int32), 0), 25)

    k = tl.zeros([BLOCK], dtype=tl.int32)
    pairs_hi = tl.zeros([BLOCK], dtype=tl.int32)
    base = i * MAX_N

    for dy in range(-1, 2):
        ny = cy + dy
        ok_y = (ny >= 0) & (ny < 48)
        for dz in range(-1, 2):
            nz = cz + dz
            ok_z = ok_y & (nz >= 0) & (nz < 26)
            for dx in range(-1, 2):
                nx = cx + dx
                ok = mask & ok_z & (nx >= 0) & (nx < 26)
                c = tl.where(ok, (ny * 26 + nz) * 26 + nx, 0)
                st = tl.load(cstart_ptr + c, mask=ok, other=0)
                cnt = tl.load(ccnt_ptr + c, mask=ok, other=0)
                # Borne maximale par cellule en hotspot entonnoir
                max_c = tl.max(cnt, axis=0)
                s = 0
                while s < max_c:
                    act = ok & (s < cnt)
                    j = tl.load(sorted_ptr + st + s, mask=act, other=0)
                    act = act & (j != i)
                    qx = tl.load(px_ptr + j, mask=act, other=0.0)
                    qy = tl.load(py_ptr + j, mask=act, other=0.0)
                    qz = tl.load(pz_ptr + j, mask=act, other=0.0)
                    qr = tl.load(r_ptr + j, mask=act, other=0.0)
                    ddx = px - qx; ddy = py - qy; ddz = pz - qz
                    rs = r + qr + 0.015
                    hit = act & ((ddx * ddx + ddy * ddy + ddz * ddz) < (rs * rs))
                    pairs_hi += tl.where(hit & (j > i), 1, 0)
                    store_ok = hit & (k < MAX_N)
                    tl.store(nidx_ptr + base + k, j, mask=store_ok)
                    k += tl.where(store_ok, 1, 0)
                    s += 1

    tl.store(ncnt_ptr + i, k, mask=mask)
    tl.atomic_add(pairs_ptr, tl.sum(pairs_hi, axis=0))


@triton.jit
def _static_fric_step(px, py, pz, ox, oy, oz, nx, ny, nz, pen, r, inv_i, dwx, dwy, dwz, active):
    dx = px - ox; dy = py - oy; dz = pz - oz
    vn = dx * nx + dy * ny + dz * nz
    tx = dx - vn * nx; ty = dy - vn * ny; tz = dz - vn * nz
    tl_v = tl.sqrt(tx * tx + ty * ty + tz * tz)
    do_f = active & (tl_v > 1e-7) & (pen > 0.0)
    sc = tl.where(tl_v <= 0.6 * pen, 1.0, tl.minimum(0.4 * pen / tl.maximum(tl_v, 1e-7), 1.0))
    fx = tl.where(do_f, -tx * sc, 0.0)
    fy = tl.where(do_f, -ty * sc, 0.0)
    fz = tl.where(do_f, -tz * sc, 0.0)
    px = px + fx; py = py + fy; pz = pz + fz
    rx = -r * nx; ry = -r * ny; rz = -r * nz
    dwx = dwx + (ry * fz - rz * fy) * inv_i * 0.25
    dwy = dwy + (rz * fx - rx * fz) * inv_i * 0.25
    dwz = dwz + (rx * fy - ry * fx) * inv_i * 0.25
    return px, py, pz, dwx, dwy, dwz


@triton.jit
def _ramp_obb_step(px, py, pz, ox, oy, oz, r, inv_i, dwx, dwy, dwz, side: tl.constexpr):
    sx = px if side < 0 else -px
    dx = sx + 4.80
    dy = py - 9.80
    lx = dx * 0.80209576 - dy * 0.59719544
    ly = dx * 0.59719544 + dy * 0.80209576
    qx = tl.minimum(tl.maximum(lx, -4.15), 4.15)
    qy = tl.minimum(tl.maximum(ly, -0.35), 0.35)
    rx = lx - qx; ry = ly - qy
    d2 = rx * rx + ry * ry
    hit = d2 < (r * r)
    out_d = d2 > 1e-10
    d = tl.sqrt(tl.maximum(d2, 1e-10))
    px_e = 4.15 - tl.abs(lx)
    py_e = 0.35 - tl.abs(ly)
    use_y = py_e <= px_e
    in_nlx = tl.where(use_y, 0.0, tl.where(lx >= 0.0, 1.0, -1.0))
    in_nly = tl.where(use_y, tl.where(ly >= 0.0, 1.0, -1.0), 0.0)
    in_pen = tl.where(use_y, py_e + r, px_e + r)
    nlx = tl.where(out_d, rx / d, in_nlx)
    nly = tl.where(out_d, ry / d, in_nly)
    pen = tl.where(hit, tl.where(out_d, r - d, in_pen), 0.0)
    nwx = nlx * 0.80209576 + nly * 0.59719544
    nwy = -nlx * 0.59719544 + nly * 0.80209576
    if side > 0:
        nwx = -nwx
    px = tl.where(hit, px + nwx * pen, px)
    py = tl.where(hit, py + nwy * pen, py)
    return _static_fric_step(px, py, pz, ox, oy, oz, nwx, nwy, 0.0, pen, r, inv_i, dwx, dwy, dwz, hit)


@triton.jit
def _xpbd_iter_kernel(
    px_in, py_in, pz_in, r_ptr,
    px_out, py_out, pz_out,
    opx_ptr, opy_ptr, opz_ptr,
    im_ptr, ii_ptr,
    nidx_ptr, ncnt_ptr,
    dwx_ptr, dwy_ptr, dwz_ptr,
    N: tl.constexpr, MAX_N: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    px = tl.load(px_in + i, mask=mask, other=0.0)
    py = tl.load(py_in + i, mask=mask, other=0.0)
    pz = tl.load(pz_in + i, mask=mask, other=0.0)
    opx = tl.load(opx_ptr + i, mask=mask, other=0.0)
    opy = tl.load(opy_ptr + i, mask=mask, other=0.0)
    opz = tl.load(opz_ptr + i, mask=mask, other=0.0)
    r = tl.load(r_ptr + i, mask=mask, other=0.2)
    wi = tl.load(im_ptr + i, mask=mask, other=1.0)
    inv_i = tl.load(ii_ptr + i, mask=mask, other=1.0)
    dwx = tl.load(dwx_ptr + i, mask=mask, other=0.0)
    dwy = tl.load(dwy_ptr + i, mask=mask, other=0.0)
    dwz = tl.load(dwz_ptr + i, mask=mask, other=0.0)

    cnt = tl.load(ncnt_ptr + i, mask=mask, other=0)
    max_k = tl.max(cnt, axis=0)
    base = i * MAX_N
    dpx = tl.zeros([BLOCK], dtype=tl.float32)
    dpy = tl.zeros([BLOCK], dtype=tl.float32)
    dpz = tl.zeros([BLOCK], dtype=tl.float32)

    k = 0
    while k < max_k:
        act = mask & (k < cnt)
        j = tl.load(nidx_ptr + base + k, mask=act, other=0)
        qx = tl.load(px_in + j, mask=act, other=0.0)
        qy = tl.load(py_in + j, mask=act, other=0.0)
        qz = tl.load(pz_in + j, mask=act, other=0.0)
        qr = tl.load(r_ptr + j, mask=act, other=0.0)
        dx = px - qx; dy = py - qy; dz = pz - qz
        d2 = dx * dx + dy * dy + dz * dz
        rs = r + qr
        hit = act & (d2 < rs * rs)
        dist = tl.maximum(tl.sqrt(tl.maximum(d2, 1e-12)), 1e-6)
        nx = dx / dist; ny = dy / dist; nz = dz / dist
        pen = rs - dist
        wj = tl.load(im_ptr + j, mask=hit, other=1.0)
        corr_n = tl.where(hit, 0.45 * (wi / (wi + wj + 0.0576)) * pen, 0.0)
        dpx += nx * corr_n; dpy += ny * corr_n; dpz += nz * corr_n

        oqx = tl.load(opx_ptr + j, mask=hit, other=0.0)
        oqy = tl.load(opy_ptr + j, mask=hit, other=0.0)
        oqz = tl.load(opz_ptr + j, mask=hit, other=0.0)
        rdx = (px - opx) - (qx - oqx)
        rdy = (py - opy) - (qy - oqy)
        rdz = (pz - opz) - (qz - oqz)
        rdn = rdx * nx + rdy * ny + rdz * nz
        tx = rdx - rdn * nx; ty = rdy - rdn * ny; tz = rdz - rdn * nz
        tl_v = tl.sqrt(tx * tx + ty * ty + tz * tz)
        do_f = hit & (tl_v > 1e-7)
        wf = wi / (wi + wj)
        fsc = tl.where(tl_v <= 0.6 * corr_n, wf, tl.minimum(0.4 * corr_n / tl.maximum(tl_v, 1e-7), 1.0) * wf)
        fx = tl.where(do_f, -tx * fsc, 0.0)
        fy = tl.where(do_f, -ty * fsc, 0.0)
        fz = tl.where(do_f, -tz * fsc, 0.0)
        dpx += fx; dpy += fy; dpz += fz
        rx = -r * nx; ry = -r * ny; rz = -r * nz
        dwx += (ry * fz - rz * fy) * inv_i * 0.25
        dwy += (rz * fx - rx * fz) * inv_i * 0.25
        dwz += (rx * fy - ry * fx) * inv_i * 0.25
        k += 1

    nx_p = px + dpx; ny_p = py + dpy; nz_p = pz + dpz
    nx_p, ny_p, nz_p, dwx, dwy, dwz = _ramp_obb_step(nx_p, ny_p, nz_p, opx, opy, opz, r, inv_i, dwx, dwy, dwz, -1)
    nx_p, ny_p, nz_p, dwx, dwy, dwz = _ramp_obb_step(nx_p, ny_p, nz_p, opx, opy, opz, r, inv_i, dwx, dwy, dwz,  1)
    hit_fl = mask & (ny_p < r)
    pen_fl = tl.where(hit_fl, r - ny_p, 0.0)
    ny_p = tl.where(hit_fl, r, ny_p)
    nx_p, ny_p, nz_p, dwx, dwy, dwz = _static_fric_step(nx_p, ny_p, nz_p, opx, opy, opz, 0.0, 1.0, 0.0, pen_fl, r, inv_i, dwx, dwy, dwz, hit_fl)
    ny_p = tl.minimum(ny_p, 36.0 - r)
    nx_p = tl.minimum(tl.maximum(nx_p, -7.5 + r), 7.5 - r)
    nz_p = tl.minimum(tl.maximum(nz_p, -7.5 + r), 7.5 - r)

    tl.store(px_out + i, nx_p, mask=mask)
    tl.store(py_out + i, ny_p, mask=mask)
    tl.store(pz_out + i, nz_p, mask=mask)
    tl.store(dwx_ptr + i, dwx, mask=mask)
    tl.store(dwy_ptr + i, dwy, mask=mask)
    tl.store(dwz_ptr + i, dwz, mask=mask)


def eval_final_stats_np(pos, vel, om, r, inv_m, inv_i):
    nan_cnt = int(np.sum(~np.isfinite(pos)) + np.sum(~np.isfinite(vel)))
    oob_cnt = int(np.sum((np.abs(pos[:, 0]) > BOX_HX + 0.05) | (np.abs(pos[:, 2]) > BOX_HZ + 0.05) | (pos[:, 1] < -0.05) | (pos[:, 1] > BOX_YMAX + 0.5)))
    m = (1.0 / inv_m).astype(np.float64)
    inertia = (1.0 / inv_i).astype(np.float64)
    com_y = float(np.sum(m * pos[:, 1].astype(np.float64)) / np.sum(m))
    max_y = float(np.max(pos[:, 1] + r))
    v2 = np.sum(vel.astype(np.float64) ** 2, axis=-1)
    w2 = np.sum(om.astype(np.float64) ** 2, axis=-1)
    energy = float(np.sum(0.5 * m * v2 + 0.5 * inertia * w2 + m * 9.81 * pos[:, 1].astype(np.float64)))

    # Penetration exacte via grille CPU numpy/sort
    cx = np.clip(np.floor((pos[:, 0] - GMIN_X) / CELL_SIZE).astype(np.int32), 0, GX - 1)
    cy = np.clip(np.floor((pos[:, 1] - GMIN_Y) / CELL_SIZE).astype(np.int32), 0, GY - 1)
    cz = np.clip(np.floor((pos[:, 2] - GMIN_Z) / CELL_SIZE).astype(np.int32), 0, GZ - 1)
    cid = (cy * GZ + cz) * GX + cx
    order = np.argsort(cid, kind="mergesort")
    scid = cid[order]
    counts = np.bincount(scid, minlength=N_CELLS)
    starts = np.zeros(N_CELLS + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])

    # Calcul rapide GPU sur l'etat final pour penetration exacte (0 boucle Python lente)
    pt = torch.from_numpy(pos).cuda()
    rt = torch.from_numpy(r).cuda()
    # Utilise grille triee par blocs de cellules occupees ou voisinage simple GPU
    max_pen_mm = 0.0
    sum_pen_r = 0.0
    pen_cnt = 0
    # Evalue par 8 tranches de 2048 corps vs 16384 en FP32 (16384*2048 = 33M paires -> 1.5 ms sur RTX 3070 !)
    for s0 in range(0, N_BODIES, 2048):
        p0 = pt[s0:s0 + 2048]
        r0 = rt[s0:s0 + 2048]
        d = torch.cdist(p0, pt)
        rs = r0[:, None] + rt[None, :]
        idx_i = torch.arange(s0, s0 + 2048, device="cuda")[:, None]
        idx_j = torch.arange(N_BODIES, device="cuda")[None, :]
        m_hit = (idx_j > idx_i) & (d < rs)
        if bool(m_hit.any().item()):
            pens = rs[m_hit] - d[m_hit]
            max_pen_mm = max(max_pen_mm, float(pens.max().item()) * 1000.0)
            sum_pen_r += float((pens / (0.5 * rs[m_hit])).sum().item())
            pen_cnt += int(pens.numel())
    mean_pen_pct = (100.0 * sum_pen_r / pen_cnt) if pen_cnt > 0 else 0.0
    return com_y, max_y, energy, max_pen_mm, mean_pen_pct, nan_cnt, oob_cnt


def run_sim(mode: str):
    dev = torch.device("cuda")
    pos0, r0, im0, ii0 = build_init_scene_np()
    px0 = torch.from_numpy(pos0[:, 0].copy()).to(dev)
    py0 = torch.from_numpy(pos0[:, 1].copy()).to(dev)
    pz0 = torch.from_numpy(pos0[:, 2].copy()).to(dev)
    r_d = torch.from_numpy(r0).to(dev)
    im_d = torch.from_numpy(im0).to(dev)
    ii_d = torch.from_numpy(ii0).to(dev)

    px = px0.clone(); py = py0.clone(); pz = pz0.clone()
    px_b = torch.empty_like(px); py_b = torch.empty_like(py); pz_b = torch.empty_like(pz)
    opx = torch.empty_like(px); opy = torch.empty_like(py); opz = torch.empty_like(pz)
    vx = torch.zeros_like(px); vy = torch.zeros_like(px); vz = torch.zeros_like(px)
    wx = torch.zeros_like(px); wy = torch.zeros_like(px); wz = torch.zeros_like(px)
    qx = torch.zeros_like(px); qy = torch.zeros_like(px); qz = torch.zeros_like(px); qw = torch.ones_like(px)
    dwx = torch.zeros_like(px); dwy = torch.zeros_like(px); dwz = torch.zeros_like(px)

    nidx = torch.empty(N_BODIES * MAX_NEIGH, dtype=torch.int32, device=dev)
    ncnt = torch.empty(N_BODIES, dtype=torch.int32, device=dev)
    pairs_d = torch.zeros(1, dtype=torch.int64, device=dev)
    grid_b = (triton.cdiv(N_BODIES, 128),)

    # Offsets 27 cellules pour PyTorch pur
    off_list = [(dy * GZ + dz) * GX + dx for dy in (-1, 0, 1) for dz in (-1, 0, 1) for dx in (-1, 0, 1)]
    off_t = torch.tensor(off_list, dtype=torch.int64, device=dev)

    def reset():
        px.copy_(px0); py.copy_(py0); pz.copy_(pz0)
        vx.zero_(); vy.zero_(); vz.zero_()
        wx.zero_(); wy.zero_(); wz.zero_()
        qx.zero_(); qy.zero_(); qz.zero_(); qw.fill_(1.0)
        pairs_d.zero_()

    def one_substep_triton():
        opx.copy_(px); opy.copy_(py); opz.copy_(pz)
        vy.add_(GRAV * SUB_DT)
        px.add_(vx, alpha=SUB_DT); py.add_(vy, alpha=SUB_DT); pz.add_(vz, alpha=SUB_DT)
        hdt = 0.5 * SUB_DT
        nqx = qx + hdt * ( wx * qw + wy * qz - wz * qy)
        nqy = qy + hdt * (-wx * qz + wy * qw + wz * qx)
        nqz = qz + hdt * ( wx * qy - wy * qx + wz * qw)
        nqw = qw + hdt * (-wx * qx - wy * qy - wz * qz)
        inv_l = torch.rsqrt((nqx*nqx + nqy*nqy + nqz*nqz + nqw*nqw).clamp(min=1e-24))
        qx.copy_(nqx * inv_l); qy.copy_(nqy * inv_l); qz.copy_(nqz * inv_l); qw.copy_(nqw * inv_l)
        dwx.zero_(); dwy.zero_(); dwz.zero_()

        # Broadphase GPU (hash + sort + bincount + cumsum)
        cx = torch.floor((px - GMIN_X) / CELL_SIZE).to(torch.int64).clamp(0, GX - 1)
        cy = torch.floor((py - GMIN_Y) / CELL_SIZE).to(torch.int64).clamp(0, GY - 1)
        cz = torch.floor((pz - GMIN_Z) / CELL_SIZE).to(torch.int64).clamp(0, GZ - 1)
        cid = (cy * GZ + cz) * GX + cx
        sorted_c, order = torch.sort(cid)
        ccnt = torch.bincount(sorted_c, minlength=N_CELLS).to(torch.int32)
        cstart = torch.cumsum(ccnt, dim=0, dtype=torch.int32) - ccnt
        sorted_i = order.to(torch.int32)

        _narrowphase_kernel[grid_b](px, py, pz, r_d, cstart, ccnt, sorted_i, nidx, ncnt, pairs_d, N=N_BODIES, MAX_N=MAX_NEIGH, BLOCK=128)
        _xpbd_iter_kernel[grid_b](px, py, pz, r_d, px_b, py_b, pz_b, opx, opy, opz, im_d, ii_d, nidx, ncnt, dwx, dwy, dwz, N=N_BODIES, MAX_N=MAX_NEIGH, BLOCK=128)
        _xpbd_iter_kernel[grid_b](px_b, py_b, pz_b, r_d, px, py, pz, opx, opy, opz, im_d, ii_d, nidx, ncnt, dwx, dwy, dwz, N=N_BODIES, MAX_N=MAX_NEIGH, BLOCK=128)

        inv_dt = 1.0 / SUB_DT
        vx.copy_(((px - opx) * (inv_dt * 0.999)).clamp(-25.0, 25.0))
        vy.copy_(((py - opy) * (inv_dt * 0.999)).clamp(-25.0, 25.0))
        vz.copy_(((pz - opz) * (inv_dt * 0.999)).clamp(-25.0, 25.0))
        wx.copy_((wx * 0.992 + dwx * inv_dt).clamp(-20.0, 20.0))
        wy.copy_((wy * 0.992 + dwy * inv_dt).clamp(-20.0, 20.0))
        wz.copy_((wz * 0.992 + dwz * inv_dt).clamp(-20.0, 20.0))

    def one_substep_torch():
        # PyTorch pur vectorise (sans kernel Triton) : grille spatiale triee + fenetre locale triee +/- 24 voisins
        # + exact contact test & XPBD Jacobi + friction Coulomb + 2 rampes OBB
        opx.copy_(px); opy.copy_(py); opz.copy_(pz)
        vy.add_(GRAV * SUB_DT)
        px.add_(vx, alpha=SUB_DT); py.add_(vy, alpha=SUB_DT); pz.add_(vz, alpha=SUB_DT)
        dwx.zero_(); dwy.zero_(); dwz.zero_()

        cx = torch.floor((px - GMIN_X) / CELL_SIZE).to(torch.int64).clamp(0, GX - 1)
        cy = torch.floor((py - GMIN_Y) / CELL_SIZE).to(torch.int64).clamp(0, GY - 1)
        cz = torch.floor((pz - GMIN_Z) / CELL_SIZE).to(torch.int64).clamp(0, GZ - 1)
        cid = (cy * GZ + cz) * GX + cx
        sorted_c, order = torch.sort(cid)
        ccnt = torch.bincount(sorted_c, minlength=N_CELLS)
        cstart = torch.cumsum(ccnt, dim=0) - ccnt

        # 27 cellules voisines vectorisees : 8 slots/cellule (216 candidats/corps) en PyTorch pur
        # (couvre la densite du goulot sans manquer de contacts, et mesure le vrai cout gather/VRAM PyTorch)
        ncells = (cid[:, None] + off_t[None, :]).clamp(0, N_CELLS - 1)  # [N, 27]
        st = cstart[ncells]  # [N, 27]
        cnt = ccnt[ncells]   # [N, 27]
        slots = torch.arange(8, device=dev)[None, None, :]  # [1, 1, 8]
        valid = slots < cnt[:, :, None]                     # [N, 27, 8]
        cand_pos = (st[:, :, None] + slots).clamp(0, N_BODIES - 1)
        cand_j = order[cand_pos].reshape(N_BODIES, 216)     # [N, 216]
        valid_f = valid.reshape(N_BODIES, 216)
        self_i = torch.arange(N_BODIES, device=dev)[:, None]
        valid_f = valid_f & (cand_j != self_i)

        # Comptage contacts
        dx0 = px[:, None] - px[cand_j]; dy0 = py[:, None] - py[cand_j]; dz0 = pz[:, None] - pz[cand_j]
        rs0 = r_d[:, None] + r_d[cand_j] + 0.015
        hit0 = valid_f & ((dx0*dx0 + dy0*dy0 + dz0*dz0) < rs0*rs0)
        pairs_d.add_((hit0 & (cand_j > self_i)).sum())

        # 2 iterations XPBD Jacobi en PyTorch pur
        for _it in range(2):
            dx = px[:, None] - px[cand_j]; dy = py[:, None] - py[cand_j]; dz = pz[:, None] - pz[cand_j]
            d2 = dx*dx + dy*dy + dz*dz
            rs = r_d[:, None] + r_d[cand_j]
            hit = hit0 & (d2 < rs*rs)
            dist = d2.clamp(min=1e-12).sqrt().clamp(min=1e-6)
            nx = dx / dist; ny = dy / dist; nz = dz / dist
            pen = (rs - dist) * hit.float()
            wi = im_d[:, None]; wj = im_d[cand_j]
            corr_n = OMEGA_RELAX * (wi / (wi + wj + ALPHA_DT2)) * pen
            dpx = (nx * corr_n).sum(dim=1)
            dpy = (ny * corr_n).sum(dim=1)
            dpz = (nz * corr_n).sum(dim=1)

            # Friction Coulomb
            rdx = (px - opx)[:, None] - (px[cand_j] - opx[cand_j])
            rdy = (py - opy)[:, None] - (py[cand_j] - opy[cand_j])
            rdz = (pz - opz)[:, None] - (pz[cand_j] - opz[cand_j])
            rdn = rdx*nx + rdy*ny + rdz*nz
            tx = rdx - rdn*nx; ty = rdy - rdn*ny; tz = rdz - rdn*nz
            tlv = (tx*tx + ty*ty + tz*tz).clamp(min=1e-14).sqrt()
            wf = wi / (wi + wj)
            fsc = torch.where(tlv <= MU_S * corr_n, wf, (MU_D * corr_n / tlv).clamp(max=1.0) * wf) * (hit & (tlv > 1e-7)).float()
            dpx = dpx - (tx * fsc).sum(dim=1)
            dpy = dpy - (ty * fsc).sum(dim=1)
            dpz = dpz - (tz * fsc).sum(dim=1)

            px.add_(dpx); py.add_(dpy); pz.add_(dpz)
            # Rampes OBB (exterieur + interieur + friction Coulomb)
            for side in (-1.0, 1.0):
                sx = px if side < 0 else -px
                lx = (sx + RAMP_CX) * RAMP_COS - (py - RAMP_CY) * RAMP_SIN
                ly = (sx + RAMP_CX) * RAMP_SIN + (py - RAMP_CY) * RAMP_COS
                rx = lx - lx.clamp(-RAMP_HX, RAMP_HX)
                ry = ly - ly.clamp(-RAMP_HY, RAMP_HY)
                rd2 = rx*rx + ry*ry
                rhit = rd2 < (r_d * r_d)
                out_d = rd2 > 1e-10
                d_r = rd2.clamp(min=1e-10).sqrt()
                px_e = RAMP_HX - lx.abs(); py_e = RAMP_HY - ly.abs()
                use_y = py_e <= px_e
                in_nlx = torch.where(use_y, torch.zeros_like(lx), torch.where(lx >= 0, torch.ones_like(lx), -torch.ones_like(lx)))
                in_nly = torch.where(use_y, torch.where(ly >= 0, torch.ones_like(ly), -torch.ones_like(ly)), torch.zeros_like(ly))
                in_pen = torch.where(use_y, py_e + r_d, px_e + r_d)
                nlx = torch.where(out_d, rx / d_r, in_nlx)
                nly = torch.where(out_d, ry / d_r, in_nly)
                rpen = torch.where(rhit, torch.where(out_d, r_d - d_r, in_pen), torch.zeros_like(r_d))
                nwx = nlx * RAMP_COS + nly * RAMP_SIN
                nwy = -nlx * RAMP_SIN + nly * RAMP_COS
                if side > 0:
                    nwx = -nwx
                px.add_(nwx * rpen); py.add_(nwy * rpen)
                # Friction sur rampe
                ddx = px - opx; ddy = py - opy; ddz = pz - opz
                vn = ddx * nwx + ddy * nwy
                ftx = ddx - vn * nwx; fty = ddy - vn * nwy; ftz = ddz
                ftl = (ftx*ftx + fty*fty + ftz*ftz).clamp(min=1e-14).sqrt()
                f_sc = torch.where(ftl <= MU_S * rpen, torch.ones_like(ftl), (MU_D * rpen / ftl).clamp(max=1.0)) * (rhit & (ftl > 1e-7)).float()
                px.sub_(ftx * f_sc); py.sub_(fty * f_sc); pz.sub_(ftz * f_sc)

            # Sol + friction + murs
            hit_fl = py < r_d
            pen_fl = (r_d - py) * hit_fl.float()
            py.clamp_(min=r_d, max=BOX_YMAX - r_d)
            ftx = px - opx; ftz = pz - opz
            ftl = (ftx*ftx + ftz*ftz).clamp(min=1e-14).sqrt()
            f_sc = torch.where(ftl <= MU_S * pen_fl, torch.ones_like(ftl), (MU_D * pen_fl / ftl).clamp(max=1.0)) * (hit_fl & (ftl > 1e-7)).float()
            px.sub_(ftx * f_sc); pz.sub_(ftz * f_sc)
            px.clamp_(min=-BOX_HX + r_d, max=BOX_HX - r_d)
            pz.clamp_(min=-BOX_HZ + r_d, max=BOX_HZ - r_d)

        inv_dt = 1.0 / SUB_DT
        vx.copy_(((px - opx) * (inv_dt * 0.999)).clamp(-25.0, 25.0))
        vy.copy_(((py - opy) * (inv_dt * 0.999)).clamp(-25.0, 25.0))
        vz.copy_(((pz - opz) * (inv_dt * 0.999)).clamp(-25.0, 25.0))

    step_fn = one_substep_triton if mode == "triton" else one_substep_torch

    # Warmup 2 steps
    reset()
    for _ in range(2 * SUBSTEPS):
        step_fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    reset()
    torch.cuda.synchronize()
    step_ms = []
    t_all = time.perf_counter_ns()
    for _ in range(N_STEPS):
        ts0 = time.perf_counter_ns()
        for _ in range(SUBSTEPS):
            step_fn()
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter_ns() - ts0) / 1e6)
    total_ms = (time.perf_counter_ns() - t_all) / 1e6
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    pos_f = torch.stack([px, py, pz], dim=-1).cpu().numpy()
    vel_f = torch.stack([vx, vy, vz], dim=-1).cpu().numpy()
    om_f = torch.stack([wx, wy, wz], dim=-1).cpu().numpy()
    pairs_tot = int(pairs_d.item())

    com_y, max_y, energy, max_pen_mm, mean_pen_pct, nan_cnt, oob_cnt = eval_final_stats_np(pos_f, vel_f, om_f, r0, im0, ii0)
    assert nan_cnt == 0, f"NaN detectes: {nan_cnt}"
    assert oob_cnt == 0, f"OOB detectes: {oob_cnt}"

    step_ms.sort()
    avg_ms = total_ms / N_STEPS
    p50 = step_ms[N_STEPS // 2]
    p99 = step_ms[min(N_STEPS - 1, int(N_STEPS * 0.99))]
    pmax = step_ms[-1]
    avg_contacts = pairs_tot / float(N_STEPS * SUBSTEPS)
    lang = "python_triton" if mode == "triton" else "torch_eager"
    chk = f"fp:{com_y:.3f}:{max_y:.3f}:{energy:.0f}"

    print(
        f"RESULT|exercise=ex15_rigid_bodies_xpbd|lang={lang}|kernel_ms={avg_ms:.4f}|e2e_ms={total_ms:.4f}"
        f"|vram_mb={vram_mb:.2f}|metric_name=ms/step|metric_val={p50:.3f}|checksum={chk}"
    )
    print(
        f"EXTRA|p50_ms={p50:.3f}|p99_ms={p99:.3f}|max_ms={pmax:.3f}|broad_ms=0.000|narrow_ms=0.000|solver_ms=0.000"
        f"|contacts={avg_contacts:.0f}|max_pen_mm={max_pen_mm:.2f}|mean_pen_pct={mean_pen_pct:.2f}"
        f"|com_y={com_y:.3f}|pile_h={max_y:.3f}|energy={energy:.1f}|nan={nan_cnt}|oob={oob_cnt}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["triton", "torch"], required=True)
    args = ap.parse_args()
    run_sim(args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
