#!/usr/bin/env python3
"""EX06 - Simulation N-Corps 3D & Singularites rasantes (32 corps, 2000 pas) - Python+ (Numba @njit)."""

import math
import time

import numba as nb
import numpy as np

N_BODIES = 32
STEPS = 2000
DT = 0.00005
EPS2 = 1.0e-9


def init_system(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.zeros(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    vz = np.zeros(n, dtype=np.float64)
    m = np.zeros(n, dtype=np.float64)

    m[0] = 1_000_000.0

    x[1], y[1], z[1] = 10.0, 0.0, 0.0
    vx[1], vy[1], vz[1] = 50.0, 310.0, 0.5
    m[1] = 100.0

    x[2], y[2], z[2] = 10.0 + 1.0e-7, 1.0e-8, -1.0e-8
    vx[2], vy[2], vz[2] = -50.0, 310.0, -0.5
    m[2] = 100.0

    x[3], y[3], z[3] = -8.0, 0.5, -0.25
    vx[3], vy[3], vz[3] = -15.0, -350.0, 2.0
    m[3] = 1.0e-6

    for i in range(4, n):
        t = (((i * 19) % 97) - 48) / 25.0
        denom = 1.0 + t * t
        ct = (1.0 - t * t) / denom
        st = (2.0 * t) / denom
        radius = 6.0 + (i % 9) * 1.75
        speed = math.sqrt(m[0] / radius)
        x[i] = radius * ct
        y[i] = radius * st
        z[i] = ((i % 5) - 2) * 0.15
        vx[i] = -speed * st
        vy[i] = speed * ct
        vz[i] = ((i % 3) - 1) * 0.8
        m[i] = 1.0 + (i % 7) * 2.5

    px = float(np.sum(m[1:] * vx[1:]))
    py = float(np.sum(m[1:] * vy[1:]))
    pz = float(np.sum(m[1:] * vz[1:]))
    vx[0] = -px / m[0]
    vy[0] = -py / m[0]
    vz[0] = -pz / m[0]

    return x, y, z, vx, vy, vz, m


@nb.njit(cache=True)
def compute_acc(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    m: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    az: np.ndarray,
) -> None:
    n = m.shape[0]
    for i in range(n):
        ax[i] = 0.0
        ay[i] = 0.0
        az[i] = 0.0

    for i in range(n):
        xi = x[i]
        yi = y[i]
        zi = z[i]
        mi = m[i]
        axi = 0.0
        ayi = 0.0
        azi = 0.0
        for j in range(i + 1, n):
            dx = x[j] - xi
            dy = y[j] - yi
            dz = z[j] - zi
            r2 = dx * dx + dy * dy + dz * dz + EPS2
            inv_r = 1.0 / math.sqrt(r2)
            inv_r3 = inv_r * inv_r * inv_r
            fx = dx * inv_r3
            fy = dy * inv_r3
            fz = dz * inv_r3
            mj = m[j]
            axi += mj * fx
            ayi += mj * fy
            azi += mj * fz
            ax[j] -= mi * fx
            ay[j] -= mi * fy
            az[j] -= mi * fz
        ax[i] += axi
        ay[i] += ayi
        az[i] += azi


@nb.njit(cache=True)
def simulate(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    m: np.ndarray,
    steps: int,
) -> None:
    n = m.shape[0]
    ax = np.zeros(n, dtype=np.float64)
    ay = np.zeros(n, dtype=np.float64)
    az = np.zeros(n, dtype=np.float64)
    half_dt = 0.5 * DT
    dt = DT
    compute_acc(x, y, z, m, ax, ay, az)

    for _ in range(steps):
        for i in range(n):
            vxi = vx[i] + half_dt * ax[i]
            vyi = vy[i] + half_dt * ay[i]
            vzi = vz[i] + half_dt * az[i]
            vx[i] = vxi
            vy[i] = vyi
            vz[i] = vzi
            x[i] += dt * vxi
            y[i] += dt * vyi
            z[i] += dt * vzi
        compute_acc(x, y, z, m, ax, ay, az)
        for i in range(n):
            vx[i] += half_dt * ax[i]
            vy[i] += half_dt * ay[i]
            vz[i] += half_dt * az[i]


@nb.njit(cache=True)
def total_energy(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    m: np.ndarray,
) -> float:
    n = m.shape[0]
    e = 0.0
    for i in range(n):
        v2 = vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]
        e += 0.5 * m[i] * v2
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            dy = y[j] - y[i]
            dz = z[j] - z[i]
            r = math.sqrt(dx * dx + dy * dy + dz * dz + EPS2)
            e -= (m[i] * m[j]) / r
    return e


def main() -> None:
    # Chauffe JIT hors chrono
    wx, wy, wz, wvx, wvy, wvz, wm = init_system(N_BODIES)
    _ = total_energy(wx, wy, wz, wvx, wvy, wvz, wm)
    simulate(wx, wy, wz, wvx, wvy, wvz, wm, 2)

    x, y, z, vx, vy, vz, m = init_system(N_BODIES)
    e0 = total_energy(x, y, z, vx, vy, vz, m)

    t0 = time.perf_counter_ns()
    simulate(x, y, z, vx, vy, vz, m, STEPS)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    ef = total_energy(x, y, z, vx, vy, vz, m)
    all_finite = 1 if all(np.all(np.isfinite(arr)) for arr in (x, y, z, vx, vy, vz)) else 0
    mtot = float(np.sum(m))
    com_x = float(np.sum(m * x)) / mtot
    pvx = float(np.sum(m * vx))
    pvy = float(np.sum(m * vy))
    pvz = float(np.sum(m * vz))
    mom_ok = 1 if math.sqrt(pvx * pvx + pvy * pvy + pvz * pvz) < 1.0e-5 and abs(com_x) < 1.0 else 0
    rel_drift = abs(ef - e0) / abs(e0)
    energy_ok = 1 if rel_drift < 0.05 else 0

    e0_q = int(abs(e0) * 10.0 + 0.5)
    ef_q = int(abs(ef) * 10.0 + 0.5)
    chk = f"{all_finite}{mom_ok}{energy_ok}:{e0_q}:{ef_q}"
    print(f"RESULT|exercise=ex06_nbody|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={chk}")


if __name__ == "__main__":
    main()
