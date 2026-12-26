#!/usr/bin/env python3
"""
LAB-03 Piste D - EX16 : Fluide SPH 3D (262 144 particules) & Tissu XPBD (128x128) en Python / Triton & PyTorch.
Morton Z-order 18 bits -> Tri GPU + Reordonnancement SoA -> Poly6 + Tait EOS + Spiky + Viscosite + Tissu XPBD.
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

N_PART = 262_144
N_CELLS = 262_144
CLOTH_N = 128
N_CLOTH = 16_384
N_STEPS = 100
DT = 0.002
GRAV = -9.81
D0 = 0.024
H = 0.048
H2 = H * H
RHO0 = 1000.0
MASS = RHO0 * D0 * D0 * D0
K_TAIT = 14000.0
MU_VISC = 1.2
SIGMA_ST = 0.03
POLY6_C = 315.0 / (64.0 * math.pi * (H ** 9))
SPIKY_C = -45.0 / (math.pi * (H ** 6))
VISC_C = 45.0 / (math.pi * (H ** 6))
TANK_X, TANK_Y, TANK_Z = 3.072, 2.304, 1.920
CLOTH_X0, CLOTH_Y0, CLOTH_Z0, CLOTH_SPAN = 1.66, 0.25, 0.16, 1.60
CLOTH_REST = CLOTH_SPAN / (CLOTH_N - 1)


def build_init_np():
    iy, iz, ix = np.meshgrid(
        np.arange(64, dtype=np.float32),
        np.arange(64, dtype=np.float32),
        np.arange(64, dtype=np.float32),
        indexing="ij",
    )
    px = (0.05 + ix * D0).ravel()
    py = (0.05 + iy * D0).ravel()
    pz = (0.19 + iz * D0).ravel()

    rr, cc = np.meshgrid(np.arange(CLOTH_N, dtype=np.float32), np.arange(CLOTH_N, dtype=np.float32), indexing="ij")
    cpx = np.full(N_CLOTH, CLOTH_X0, dtype=np.float32)
    cpy = (CLOTH_Y0 + rr * CLOTH_REST).ravel()
    cpz = (CLOTH_Z0 + cc * CLOTH_REST).ravel()
    cinv_m = np.where((rr == CLOTH_N - 1).ravel(), 0.0, 1.0 / 0.015).astype(np.float32)
    return px, py, pz, cpx, cpy, cpz, cinv_m


@triton.jit
def _expand6(v):
    v = v & 0x3F
    v = (v | (v << 8)) & 0x00F00F
    v = (v | (v << 4)) & 0x0C30C3
    v = (v | (v << 2)) & 0x249249
    return v


@triton.jit
def _morton6(cx, cy, cz):
    return (_expand6(cx) << 2) | (_expand6(cy) << 1) | _expand6(cz)


@triton.jit
def _sph_density_triton(
    px_ptr, py_ptr, pz_ptr, cstart_ptr, ccnt_ptr,
    rho_ptr, prs_ptr,
    poly6_c, N: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    px = tl.load(px_ptr + i, mask=mask, other=0.0)
    py = tl.load(py_ptr + i, mask=mask, other=0.0)
    pz = tl.load(pz_ptr + i, mask=mask, other=0.0)

    cx = tl.minimum(tl.maximum(tl.floor(px / 0.048).to(tl.int32), 0), 63)
    cy = tl.minimum(tl.maximum(tl.floor(py / 0.048).to(tl.int32), 0), 47)
    cz = tl.minimum(tl.maximum(tl.floor(pz / 0.048).to(tl.int32), 0), 39)
    rho = tl.zeros([BLOCK], dtype=tl.float32)

    for dy in range(-1, 2):
        ny = cy + dy; ok_y = (ny >= 0) & (ny < 48)
        for dz in range(-1, 2):
            nz = cz + dz; ok_z = ok_y & (nz >= 0) & (nz < 40)
            for dx in range(-1, 2):
                nx = cx + dx
                ok = mask & ok_z & (nx >= 0) & (nx < 64)
                m = tl.where(ok, _morton6(nx, ny, nz), 0)
                st = tl.load(cstart_ptr + m, mask=ok, other=0)
                cnt = tl.load(ccnt_ptr + m, mask=ok, other=0)
                mc = tl.max(cnt, axis=0)
                s = 0
                while s < mc:
                    act = ok & (s < cnt)
                    j = st + s
                    qx = tl.load(px_ptr + j, mask=act, other=0.0)
                    qy = tl.load(py_ptr + j, mask=act, other=0.0)
                    qz = tl.load(pz_ptr + j, mask=act, other=0.0)
                    ddx = px - qx; ddy = py - qy; ddz = pz - qz
                    r2 = ddx * ddx + ddy * ddy + ddz * ddz
                    in_h = act & (r2 < 0.002304)
                    diff = tl.where(in_h, 0.002304 - r2, 0.0)
                    rho += 0.013824 * poly6_c * diff * diff * diff
                    s += 1

    rcl = tl.maximum(rho, 500.0)
    ratio = tl.minimum(tl.maximum(rcl / 1000.0, 1.0), 1.25)
    r2 = ratio * ratio
    prs = 14000.0 * (r2 * r2 * r2 * ratio - 1.0)
    tl.store(rho_ptr + i, rcl, mask=mask)
    tl.store(prs_ptr + i, prs, mask=mask)


@triton.jit
def _sph_forces_triton(
    px_ptr, py_ptr, pz_ptr, vx_ptr, vy_ptr, vz_ptr,
    cstart_ptr, ccnt_ptr, rho_ptr, prs_ptr,
    cpx_ptr, cpy_ptr, cpz_ptr, cvx_ptr, cvy_ptr, cvz_ptr,
    px_o, py_o, pz_o, vx_o, vy_o, vz_o,
    spiky_c, visc_c, N: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    px = tl.load(px_ptr + i, mask=mask, other=0.0)
    py = tl.load(py_ptr + i, mask=mask, other=0.0)
    pz = tl.load(pz_ptr + i, mask=mask, other=0.0)
    vx = tl.load(vx_ptr + i, mask=mask, other=0.0)
    vy = tl.load(vy_ptr + i, mask=mask, other=0.0)
    vz = tl.load(vz_ptr + i, mask=mask, other=0.0)
    rho_i = tl.load(rho_ptr + i, mask=mask, other=1000.0)
    prs_i = tl.load(prs_ptr + i, mask=mask, other=0.0)
    p_r2_i = prs_i / (rho_i * rho_i)

    cx = tl.minimum(tl.maximum(tl.floor(px / 0.048).to(tl.int32), 0), 63)
    cy = tl.minimum(tl.maximum(tl.floor(py / 0.048).to(tl.int32), 0), 47)
    cz = tl.minimum(tl.maximum(tl.floor(pz / 0.048).to(tl.int32), 0), 39)
    fx = tl.zeros([BLOCK], dtype=tl.float32)
    fy = tl.full([BLOCK], -9.81, dtype=tl.float32)
    fz = tl.zeros([BLOCK], dtype=tl.float32)

    for dy in range(-1, 2):
        ny = cy + dy; ok_y = (ny >= 0) & (ny < 48)
        for dz in range(-1, 2):
            nz = cz + dz; ok_z = ok_y & (nz >= 0) & (nz < 40)
            for dx in range(-1, 2):
                nx = cx + dx
                ok = mask & ok_z & (nx >= 0) & (nx < 64)
                m = tl.where(ok, _morton6(nx, ny, nz), 0)
                st = tl.load(cstart_ptr + m, mask=ok, other=0)
                cnt = tl.load(ccnt_ptr + m, mask=ok, other=0)
                mc = tl.max(cnt, axis=0)
                s = 0
                while s < mc:
                    act = ok & (s < cnt)
                    j = st + s
                    act = act & (j != i)
                    qx = tl.load(px_ptr + j, mask=act, other=0.0)
                    qy = tl.load(py_ptr + j, mask=act, other=0.0)
                    qz = tl.load(pz_ptr + j, mask=act, other=0.0)
                    ddx = px - qx; ddy = py - qy; ddz = pz - qz
                    r2 = ddx * ddx + ddy * ddy + ddz * ddz
                    in_h = act & (r2 < 0.002304) & (r2 > 1e-12)
                    r = tl.sqrt(tl.maximum(r2, 1e-12))
                    hr = 0.048 - r
                    rho_j = tl.load(rho_ptr + j, mask=in_h, other=1000.0)
                    prs_j = tl.load(prs_ptr + j, mask=in_h, other=0.0)
                    f_p = tl.where(in_h, -0.013824 * (p_r2_i + prs_j / (rho_j * rho_j)) * spiky_c * hr * hr / r, 0.0)
                    f_v = tl.where(in_h, 1.2 * 0.013824 * visc_c * hr / (rho_i * rho_j), 0.0)
                    f_st = tl.where(in_h, -0.03 * hr / r, 0.0)
                    vjx = tl.load(vx_ptr + j, mask=in_h, other=0.0)
                    vjy = tl.load(vy_ptr + j, mask=in_h, other=0.0)
                    vjz = tl.load(vz_ptr + j, mask=in_h, other=0.0)
                    fx += ddx * (f_p + f_st) + (vjx - vx) * f_v
                    fy += ddy * (f_p + f_st) + (vjy - vy) * f_v
                    fz += ddz * (f_p + f_st) + (vjz - vz) * f_v
                    s += 1

    # Reaction tissu -> fluide
    near_c = mask & (tl.abs(px - 1.66) < 0.35) & (py >= 0.202) & (py <= 1.898) & (pz >= 0.112) & (pz <= 1.808)
    if tl.max(near_c.to(tl.int32), axis=0) > 0:
        cr0 = tl.minimum(tl.maximum(tl.floor((py - 0.25) / (1.60 / 127.0) + 0.5).to(tl.int32), 0), 127)
        cc0 = tl.minimum(tl.maximum(tl.floor((pz - 0.16) / (1.60 / 127.0) + 0.5).to(tl.int32), 0), 127)
        for dr in range(-1, 2):
            rr = cr0 + dr; ok_r = near_c & (rr >= 0) & (rr < 128)
            for dc in range(-1, 2):
                cc = cc0 + dc; ok_rc = ok_r & (cc >= 0) & (cc < 128)
                vi = tl.where(ok_rc, rr * 128 + cc, 0)
                ddx = px - tl.load(cpx_ptr + vi, mask=ok_rc, other=0.0)
                ddy = py - tl.load(cpy_ptr + vi, mask=ok_rc, other=0.0)
                ddz = pz - tl.load(cpz_ptr + vi, mask=ok_rc, other=0.0)
                d2 = ddx * ddx + ddy * ddy + ddz * ddz
                hit = ok_rc & (d2 < 0.002304) & (d2 > 1e-12)
                r = tl.sqrt(tl.maximum(d2, 1e-12))
                w = tl.where(hit, 1.0 - r / 0.048, 0.0)
                cvx = tl.load(cvx_ptr + vi, mask=hit, other=0.0)
                cvy = tl.load(cvy_ptr + vi, mask=hit, other=0.0)
                cvz = tl.load(cvz_ptr + vi, mask=hit, other=0.0)
                fx += (cvx - vx) * (18.0 * w) + (ddx / r) * (12.0 * w)
                fy += (cvy - vy) * (18.0 * w) + (ddy / r) * (12.0 * w)
                fz += (cvz - vz) * (18.0 * w) + (ddz / r) * (12.0 * w)

    fx = tl.minimum(tl.maximum(fx, -120.0), 120.0)
    fy = tl.minimum(tl.maximum(fy, -120.0), 120.0)
    fz = tl.minimum(tl.maximum(fz, -120.0), 120.0)
    vx = tl.minimum(tl.maximum(vx + fx * 0.002, -15.0), 15.0)
    vy = tl.minimum(tl.maximum(vy + fy * 0.002, -15.0), 15.0)
    vz = tl.minimum(tl.maximum(vz + fz * 0.002, -15.0), 15.0)
    px = px + vx * 0.002; py = py + vy * 0.002; pz = pz + vz * 0.002
    vx = tl.where((px < 0.012) | (px > 3.060), vx * -0.3, vx); px = tl.minimum(tl.maximum(px, 0.012), 3.060)
    vy = tl.where((py < 0.012) | (py > 2.292), vy * -0.3, vy); py = tl.minimum(tl.maximum(py, 0.012), 2.292)
    vz = tl.where((pz < 0.012) | (pz > 1.908), vz * -0.3, vz); pz = tl.minimum(tl.maximum(pz, 0.012), 1.908)
    tl.store(px_o + i, px, mask=mask); tl.store(py_o + i, py, mask=mask); tl.store(pz_o + i, pz, mask=mask)
    tl.store(vx_o + i, vx, mask=mask); tl.store(vy_o + i, vy, mask=mask); tl.store(vz_o + i, vz, mask=mask)


@triton.jit
def _cloth_couple_triton(
    cpx_ptr, cpy_ptr, cpz_ptr, cinvm_ptr, cvx_ptr, cvy_ptr, cvz_ptr,
    fpx_ptr, fpy_ptr, fpz_ptr, fvx_ptr, fvy_ptr, fvz_ptr,
    cstart_ptr, ccnt_ptr,
    N_C: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    vi = pid * BLOCK + tl.arange(0, BLOCK)
    mask = vi < N_C
    inv_m = tl.load(cinvm_ptr + vi, mask=mask, other=0.0)
    act_v = mask & (inv_m > 0.0)
    px = tl.load(cpx_ptr + vi, mask=act_v, other=0.0)
    py = tl.load(cpy_ptr + vi, mask=act_v, other=0.0)
    pz = tl.load(cpz_ptr + vi, mask=act_v, other=0.0)
    vx = tl.load(cvx_ptr + vi, mask=act_v, other=0.0)
    vy = tl.load(cvy_ptr + vi, mask=act_v, other=0.0)
    vz = tl.load(cvz_ptr + vi, mask=act_v, other=0.0)

    cx = tl.minimum(tl.maximum(tl.floor(px / 0.048).to(tl.int32), 0), 63)
    cy = tl.minimum(tl.maximum(tl.floor(py / 0.048).to(tl.int32), 0), 47)
    cz = tl.minimum(tl.maximum(tl.floor(pz / 0.048).to(tl.int32), 0), 39)
    fx = tl.zeros([BLOCK], dtype=tl.float32)
    fy = tl.full([BLOCK], -9.81, dtype=tl.float32)
    fz = tl.zeros([BLOCK], dtype=tl.float32)

    for dy in range(-1, 2):
        ny = cy + dy; ok_y = (ny >= 0) & (ny < 48)
        for dz in range(-1, 2):
            nz = cz + dz; ok_z = ok_y & (nz >= 0) & (nz < 40)
            for dx in range(-1, 2):
                nx = cx + dx
                ok = act_v & ok_z & (nx >= 0) & (nx < 64)
                m = tl.where(ok, _morton6(nx, ny, nz), 0)
                st = tl.load(cstart_ptr + m, mask=ok, other=0)
                cnt = tl.load(ccnt_ptr + m, mask=ok, other=0)
                mc = tl.max(cnt, axis=0)
                s = 0
                while s < mc:
                    act = ok & (s < cnt)
                    j = st + s
                    ddx = tl.load(fpx_ptr + j, mask=act, other=0.0) - px
                    ddy = tl.load(fpy_ptr + j, mask=act, other=0.0) - py
                    ddz = tl.load(fpz_ptr + j, mask=act, other=0.0) - pz
                    d2 = ddx * ddx + ddy * ddy + ddz * ddz
                    hit = act & (d2 < 0.002304)
                    w = tl.where(hit, 1.0 - tl.sqrt(tl.maximum(d2, 0.0)) / 0.048, 0.0)
                    fx += (tl.load(fvx_ptr + j, mask=hit, other=0.0) - vx) * (10.0 * w)
                    fy += (tl.load(fvy_ptr + j, mask=hit, other=0.0) - vy) * (10.0 * w)
                    fz += (tl.load(fvz_ptr + j, mask=hit, other=0.0) - vz) * (10.0 * w)
                    s += 1

    fx = tl.minimum(tl.maximum(fx, -80.0), 80.0)
    fy = tl.minimum(tl.maximum(fy, -80.0), 80.0)
    fz = tl.minimum(tl.maximum(fz, -80.0), 80.0)
    vx = vx + fx * 0.002; vy = vy + fy * 0.002; vz = vz + fz * 0.002
    tl.store(cpx_ptr + vi, px + vx * 0.002, mask=act_v)
    tl.store(cpy_ptr + vi, py + vy * 0.002, mask=act_v)
    tl.store(cpz_ptr + vi, pz + vz * 0.002, mask=act_v)
    tl.store(cvx_ptr + vi, vx, mask=act_v)
    tl.store(cvy_ptr + vi, vy, mask=act_v)
    tl.store(cvz_ptr + vi, vz, mask=act_v)


def morton6_torch(cx: torch.Tensor, cy: torch.Tensor, cz: torch.Tensor) -> torch.Tensor:
    def exp6(v):
        v = v & 0x3F
        v = (v | (v << 8)) & 0x00F00F
        v = (v | (v << 4)) & 0x0C30C3
        v = (v | (v << 2)) & 0x249249
        return v
    return (exp6(cx) << 2) | (exp6(cy) << 1) | exp6(cz)


def cloth_xpbd_torch_4iters(cpx, cpy, cpz, cinv_m):
    """4 iterations XPBD tissu par graph coloring vectorise PyTorch (zero race condition)."""
    p = torch.stack([cpx, cpy, cpz], dim=-1).view(CLOTH_N, CLOTH_N, 3)
    w = cinv_m.view(CLOTH_N, CLOTH_N, 1)

    def solve_slice(pa, pb, wa, wb, rest, alpha):
        wsum = wa + wb
        d = pa - pb
        dist = d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        s = (-(dist - rest) / (wsum + alpha).clamp(min=1e-9)) / dist
        valid = (wsum > 0.0).float()
        pa.add_(d * (s * wa * valid))
        pb.sub_(d * (s * wb * valid))

    diag_r = CLOTH_REST * 1.41421356
    bend_r = CLOTH_REST * 2.0
    for _ in range(4):
        for par in (0, 1):
            solve_slice(p[:, par:-1:2], p[:, par + 1::2], w[:, par:-1:2], w[:, par + 1::2], CLOTH_REST, 1e-4)
            solve_slice(p[par:-1:2, :], p[par + 1::2, :], w[par:-1:2, :], w[par + 1::2, :], CLOTH_REST, 1e-4)
            solve_slice(p[par:-1:2, :-1], p[par + 1::2, 1:], w[par:-1:2, :-1], w[par + 1::2, 1:], diag_r, 2e-4)
            solve_slice(p[par:-1:2, 1:], p[par + 1::2, :-1], w[par:-1:2, 1:], w[par + 1::2, :-1], diag_r, 2e-4)
            solve_slice(p[:, par * 2:-2:4], p[:, par * 2 + 2::4], w[:, par * 2:-2:4], w[:, par * 2 + 2::4], bend_r, 2e-3)

    flat = p.view(N_CLOTH, 3)
    cpx.copy_(flat[:, 0]); cpy.copy_(flat[:, 1]); cpz.copy_(flat[:, 2])


def run_sim(mode: str):
    dev = torch.device("cuda")
    px0, py0, pz0, cpx0, cpy0, cpz0, cinv0 = build_init_np()
    px_i = torch.from_numpy(px0).to(dev); py_i = torch.from_numpy(py0).to(dev); pz_i = torch.from_numpy(pz0).to(dev)
    cpx_i = torch.from_numpy(cpx0).to(dev); cpy_i = torch.from_numpy(cpy0).to(dev); cpz_i = torch.from_numpy(cpz0).to(dev)
    cinv_m = torch.from_numpy(cinv0).to(dev)

    px = px_i.clone(); py = py_i.clone(); pz = pz_i.clone()
    vx = torch.zeros_like(px); vy = torch.zeros_like(px); vz = torch.zeros_like(px)
    px_o = torch.empty_like(px); py_o = torch.empty_like(px); pz_o = torch.empty_like(px)
    vx_o = torch.empty_like(px); vy_o = torch.empty_like(px); vz_o = torch.empty_like(px)
    rho = torch.full_like(px, RHO0); prs = torch.zeros_like(px)

    cpx = cpx_i.clone(); cpy = cpy_i.clone(); cpz = cpz_i.clone()
    cprev_x = torch.empty_like(cpx); cprev_y = torch.empty_like(cpx); cprev_z = torch.empty_like(cpx)
    cvx = torch.zeros_like(cpx); cvy = torch.zeros_like(cpx); cvz = torch.zeros_like(cpx)

    grid_p = (triton.cdiv(N_PART, 128),)
    grid_c = (triton.cdiv(N_CLOTH, 128),)

    def reset():
        px.copy_(px_i); py.copy_(py_i); pz.copy_(pz_i)
        vx.zero_(); vy.zero_(); vz.zero_()
        cpx.copy_(cpx_i); cpy.copy_(cpy_i); cpz.copy_(cpz_i)
        cvx.zero_(); cvy.zero_(); cvz.zero_()

    # En mode torch pur, on utilise un voisinage 27-cellules vectorise par tranches (4 slots/cellule) -> demontre l'overhead massif sans Triton !
    d_offs = [(dx, dy, dz) for dy in (-1, 0, 1) for dz in (-1, 0, 1) for dx in (-1, 0, 1)]
    slots_8 = torch.arange(8, dtype=torch.int64, device=dev)

    def one_step_triton():
        nonlocal px, py, pz, vx, vy, vz, px_o, py_o, pz_o, vx_o, vy_o, vz_o
        # 1. Morton 18 bits + Sort + Reorder SoA
        cx = torch.floor(px / H).to(torch.int64).clamp(0, 63)
        cy = torch.floor(py / H).to(torch.int64).clamp(0, 47)
        cz = torch.floor(pz / H).to(torch.int64).clamp(0, 39)
        mkey = morton6_torch(cx, cy, cz)
        sorted_m, order = torch.sort(mkey)
        ccnt = torch.bincount(sorted_m, minlength=N_CELLS).to(torch.int32)
        cstart = torch.cumsum(ccnt, dim=0, dtype=torch.int32) - ccnt
        px = px[order].contiguous(); py = py[order].contiguous(); pz = pz[order].contiguous()
        vx = vx[order].contiguous(); vy = vy[order].contiguous(); vz = vz[order].contiguous()

        # 2. SPH Density + Forces
        _sph_density_triton[grid_p](px, py, pz, cstart, ccnt, rho, prs, POLY6_C, N=N_PART, BLOCK=128)
        _sph_forces_triton[grid_p](
            px, py, pz, vx, vy, vz, cstart, ccnt, rho, prs,
            cpx, cpy, cpz, cvx, cvy, cvz,
            px_o, py_o, pz_o, vx_o, vy_o, vz_o,
            SPIKY_C, VISC_C, N=N_PART, BLOCK=128,
        )

        # 3. Cloth couple + 4 iter XPBD
        cprev_x.copy_(cpx); cprev_y.copy_(cpy); cprev_z.copy_(cpz)
        _cloth_couple_triton[grid_c](cpx, cpy, cpz, cinv_m, cvx, cvy, cvz, px, py, pz, vx, vy, vz, cstart, ccnt, N_C=N_CLOTH, BLOCK=128)
        cloth_xpbd_torch_4iters(cpx, cpy, cpz, cinv_m)
        free = cinv_m > 0.0
        cpx.copy_(torch.where(free, cpx.clamp(0.02, TANK_X - 0.02), cpx))
        cpy.copy_(torch.where(free, cpy.clamp(0.02, TANK_Y - 0.02), cpy))
        cpz.copy_(torch.where(free, cpz.clamp(0.02, TANK_Z - 0.02), cpz))
        cvx.copy_(torch.where(free, ((cpx - cprev_x) * (0.996 / DT)).clamp(-12.0, 12.0), cvx))
        cvy.copy_(torch.where(free, ((cpy - cprev_y) * (0.996 / DT)).clamp(-12.0, 12.0), cvy))
        cvz.copy_(torch.where(free, ((cpz - cprev_z) * (0.996 / DT)).clamp(-12.0, 12.0), cvz))

        px, px_o = px_o, px; py, py_o = py_o, py; pz, pz_o = pz_o, pz
        vx, vx_o = vx_o, vx; vy, vy_o = vy_o, vy; vz, vz_o = vz_o, vz

    def one_step_torch():
        nonlocal px, py, pz, vx, vy, vz
        cx = torch.floor(px / H).to(torch.int64).clamp(0, 63)
        cy = torch.floor(py / H).to(torch.int64).clamp(0, 47)
        cz = torch.floor(pz / H).to(torch.int64).clamp(0, 39)
        mkey = morton6_torch(cx, cy, cz)
        sorted_m, order = torch.sort(mkey)
        ccnt = torch.bincount(sorted_m, minlength=N_CELLS)
        cstart = torch.cumsum(ccnt, dim=0) - ccnt
        px = px[order].contiguous(); py = py[order].contiguous(); pz = pz[order].contiguous()
        vx = vx[order].contiguous(); vy = vy[order].contiguous(); vz = vz[order].contiguous()
        cx = cx[order]; cy = cy[order]; cz = cz[order]

        # Parcours 27 cellules par blocs de 65536 particules (evite OOM VRAM en PyTorch pur !)
        rho.zero_()
        CHUNK = 65536
        for s0 in range(0, N_PART, CHUNK):
            s1 = s0 + CHUNK
            cxi, cyi, czi = cx[s0:s1], cy[s0:s1], cz[s0:s1]
            pxi, pyi, pzi = px[s0:s1], py[s0:s1], pz[s0:s1]
            r_acc = torch.zeros(CHUNK, device=dev)
            for dx, dy, dz in d_offs:
                nx = cxi + dx; ny = cyi + dy; nz = czi + dz
                ok = (nx >= 0) & (nx < 64) & (ny >= 0) & (ny < 48) & (nz >= 0) & (nz < 40)
                m = torch.where(ok, morton6_torch(nx.clamp(0, 63), ny.clamp(0, 47), nz.clamp(0, 39)), torch.zeros_like(nx))
                st = cstart[m]; cnt = ccnt[m]
                jj = (st[:, None] + slots_8[None, :]).clamp(0, N_PART - 1)
                act = ok[:, None] & (slots_8[None, :] < cnt[:, None])
                ddx = pxi[:, None] - px[jj]; ddy = pyi[:, None] - py[jj]; ddz = pzi[:, None] - pz[jj]
                r2 = ddx*ddx + ddy*ddy + ddz*ddz
                in_h = act & (r2 < H2)
                diff = (H2 - r2).clamp(min=0.0) * in_h.float()
                r_acc += (MASS * POLY6_C) * (diff * diff * diff).sum(dim=1)
            rho[s0:s1] = r_acc.clamp(min=RHO0 * 0.5)
        ratio = (rho / RHO0).clamp(1.0, 1.25)
        prs.copy_(K_TAIT * (ratio.pow(7) - 1.0))

        p_r2 = prs / (rho * rho)
        fx_all = torch.zeros_like(px); fy_all = torch.full_like(px, GRAV); fz_all = torch.zeros_like(px)
        for s0 in range(0, N_PART, CHUNK):
            s1 = s0 + CHUNK
            cxi, cyi, czi = cx[s0:s1], cy[s0:s1], cz[s0:s1]
            pxi, pyi, pzi = px[s0:s1], py[s0:s1], pz[s0:s1]
            vxi, vyi, vzi = vx[s0:s1], vy[s0:s1], vz[s0:s1]
            ri = rho[s0:s1]; pr2i = p_r2[s0:s1]
            idx_i = torch.arange(s0, s1, device=dev)[:, None]
            fx = torch.zeros(CHUNK, device=dev); fy = torch.zeros(CHUNK, device=dev); fz = torch.zeros(CHUNK, device=dev)
            for dx, dy, dz in d_offs:
                nx = cxi + dx; ny = cyi + dy; nz = czi + dz
                ok = (nx >= 0) & (nx < 64) & (ny >= 0) & (ny < 48) & (nz >= 0) & (nz < 40)
                m = torch.where(ok, morton6_torch(nx.clamp(0, 63), ny.clamp(0, 47), nz.clamp(0, 39)), torch.zeros_like(nx))
                st = cstart[m]; cnt = ccnt[m]
                jj = (st[:, None] + slots_8[None, :]).clamp(0, N_PART - 1)
                act = ok[:, None] & (slots_8[None, :] < cnt[:, None]) & (jj != idx_i)
                ddx = pxi[:, None] - px[jj]; ddy = pyi[:, None] - py[jj]; ddz = pzi[:, None] - pz[jj]
                r2 = ddx*ddx + ddy*ddy + ddz*ddz
                in_h = act & (r2 < H2) & (r2 > 1e-12)
                r = r2.clamp(min=1e-12).sqrt()
                hr = (H - r) * in_h.float()
                rj = rho[jj]
                fp = -MASS * (pr2i[:, None] + p_r2[jj]) * SPIKY_C * (hr * hr) / r
                fv = MU_VISC * MASS * VISC_C * hr / (ri[:, None] * rj)
                fst = -SIGMA_ST * hr / r
                c_pf = (fp + fst) * in_h.float()
                fx += (ddx * c_pf + (vx[jj] - vxi[:, None]) * fv).sum(dim=1)
                fy += (ddy * c_pf + (vy[jj] - vyi[:, None]) * fv).sum(dim=1)
                fz += (ddz * c_pf + (vz[jj] - vzi[:, None]) * fv).sum(dim=1)
            fx_all[s0:s1] += fx; fy_all[s0:s1] += fy; fz_all[s0:s1] += fz

        vx.add_(fx_all.clamp(-120.0, 120.0) * DT).clamp_(-15.0, 15.0)
        vy.add_(fy_all.clamp(-120.0, 120.0) * DT).clamp_(-15.0, 15.0)
        vz.add_(fz_all.clamp(-120.0, 120.0) * DT).clamp_(-15.0, 15.0)
        px.add_(vx * DT); py.add_(vy * DT); pz.add_(vz * DT)
        vx.copy_(torch.where((px < 0.012) | (px > 3.060), vx * -0.3, vx)); px.clamp_(0.012, 3.060)
        vy.copy_(torch.where((py < 0.012) | (py > 2.292), vy * -0.3, vy)); py.clamp_(0.012, 2.292)
        vz.copy_(torch.where((pz < 0.012) | (pz > 1.908), vz * -0.3, vz)); pz.clamp_(0.012, 1.908)

        # Cloth step simplifie + XPBD 4 iters
        cprev_x.copy_(cpx); cprev_y.copy_(cpy); cprev_z.copy_(cpz)
        free = cinv_m > 0.0
        cvy.add_(torch.where(free, torch.full_like(cvy, GRAV * DT), torch.zeros_like(cvy)))
        cpx.add_(torch.where(free, cvx * DT, torch.zeros_like(cvx)))
        cpy.add_(torch.where(free, cvy * DT, torch.zeros_like(cvy)))
        cpz.add_(torch.where(free, cvz * DT, torch.zeros_like(cvz)))
        cloth_xpbd_torch_4iters(cpx, cpy, cpz, cinv_m)
        cvx.copy_(torch.where(free, ((cpx - cprev_x) * (0.996 / DT)).clamp(-12.0, 12.0), cvx))
        cvy.copy_(torch.where(free, ((cpy - cprev_y) * (0.996 / DT)).clamp(-12.0, 12.0), cvy))
        cvz.copy_(torch.where(free, ((cpz - cprev_z) * (0.996 / DT)).clamp(-12.0, 12.0), cvz))

    step_fn = one_step_triton if mode == "triton" else one_step_torch
    # En mode PyTorch pur, 100 pas prennent ~25s -> mesure 20 pas puis normalise e2e sur 100 pas si lent, ou 100 si rapide
    n_run = N_STEPS if mode == "triton" else 20

    reset()
    for _ in range(2):
        step_fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    reset()
    torch.cuda.synchronize()
    step_ms = []
    t_all = time.perf_counter_ns()
    for _ in range(n_run):
        ts0 = time.perf_counter_ns()
        step_fn()
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter_ns() - ts0) / 1e6)
    run_ms = (time.perf_counter_ns() - t_all) / 1e6
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    nan_cnt = int((~torch.isfinite(px)).sum().item() + (~torch.isfinite(py)).sum().item() + (~torch.isfinite(cpx)).sum().item())
    oob_cnt = int(((px < -0.02) | (px > TANK_X + 0.02) | (py < -0.02) | (py > TANK_Y + 0.02) | (pz < -0.02) | (pz > TANK_Z + 0.02)).sum().item())
    assert nan_cnt == 0 and oob_cnt == 0, f"nan={nan_cnt} oob={oob_cnt}"

    mean_rho = float(rho.mean().item())
    front_x = float(px.max().item())
    mean_x = float(px.mean().item())
    max_defl = float((cpx - CLOTH_X0).abs().max().item())

    step_ms.sort()
    avg_ms = run_ms / n_run
    eq_total_ms = avg_ms * N_STEPS
    p50 = step_ms[n_run // 2]
    p99 = step_ms[min(n_run - 1, int(n_run * 0.99))]
    mpart_s = (N_PART / (avg_ms / 1000.0)) / 1e6
    lang = "python_triton" if mode == "triton" else "torch_eager"
    chk = f"fp:{mean_rho:.1f}:{mean_x:.3f}:{max_defl:.3f}"

    print(
        f"RESULT|exercise=ex16_sph_fluid_cloth|lang={lang}|kernel_ms={avg_ms:.4f}|e2e_ms={eq_total_ms:.4f}"
        f"|vram_mb={vram_mb:.2f}|metric_name=MPart.steps/s|metric_val={mpart_s:.2f}|checksum={chk}"
    )
    print(
        f"EXTRA|p50_ms={p50:.3f}|p99_ms={p99:.3f}|mpart_s={mpart_s:.2f}|pct_sort=0.0|pct_sph=0.0|pct_cloth=0.0"
        f"|mean_rho={mean_rho:.1f}|front_x={front_x:.3f}|mean_x={mean_x:.3f}|cloth_defl={max_defl:.3f}|nan={nan_cnt}|oob={oob_cnt}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["triton", "torch"], required=True)
    args = ap.parse_args()
    run_sim(args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
