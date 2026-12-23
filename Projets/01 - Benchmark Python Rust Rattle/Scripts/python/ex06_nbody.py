#!/usr/bin/env python3
"""EX06 - Simulation N-Corps 3D & Singularites rasantes (32 corps, 2000 pas) - Python."""

import math
import time

N_BODIES = 32
STEPS = 2000
DT = 0.00005
EPS2 = 1.0e-9


def init_system(n: int) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float], list[float]]:
    x = [0.0] * n
    y = [0.0] * n
    z = [0.0] * n
    vx = [0.0] * n
    vy = [0.0] * n
    vz = [0.0] * n
    m = [0.0] * n

    # Corps 0 : masse centrale dominante (10^6)
    m[0] = 1_000_000.0

    # Corps 1 & 2 : quasi-collision rasante a 1e-7 de distance
    x[1], y[1], z[1] = 10.0, 0.0, 0.0
    vx[1], vy[1], vz[1] = 50.0, 310.0, 0.5
    m[1] = 100.0

    x[2], y[2], z[2] = 10.0 + 1.0e-7, 1.0e-8, -1.0e-8
    vx[2], vy[2], vz[2] = -50.0, 310.0, -0.5
    m[2] = 100.0

    # Corps 3 : micro-particule test (ratio 10^12 : 1 face au corps 0)
    x[3], y[3], z[3] = -8.0, 0.5, -0.25
    vx[3], vy[3], vz[3] = -15.0, -350.0, 2.0
    m[3] = 1.0e-6

    # Corps 4..n-1 : anneau orbital via parametrisation rationnelle exacte (sans sin/cos libm)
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

    # Compensation exacte de la quantite de mouvement totale (p_total = 0)
    px = py = pz = 0.0
    for i in range(1, n):
        px += m[i] * vx[i]
        py += m[i] * vy[i]
        pz += m[i] * vz[i]
    vx[0] = -px / m[0]
    vy[0] = -py / m[0]
    vz[0] = -pz / m[0]

    return x, y, z, vx, vy, vz, m


def compute_acc(
    x: list[float], y: list[float], z: list[float], m: list[float], ax: list[float], ay: list[float], az: list[float]
) -> None:
    n = len(m)
    for i in range(n):
        ax[i] = 0.0
        ay[i] = 0.0
        az[i] = 0.0
    sqrt = math.sqrt
    eps2 = EPS2
    for i in range(n):
        xi, yi, zi, mi = x[i], y[i], z[i], m[i]
        axi = ayi = azi = 0.0
        for j in range(i + 1, n):
            dx = x[j] - xi
            dy = y[j] - yi
            dz = z[j] - zi
            r2 = dx * dx + dy * dy + dz * dz + eps2
            inv_r = 1.0 / sqrt(r2)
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


def total_energy(
    x: list[float], y: list[float], z: list[float], vx: list[float], vy: list[float], vz: list[float], m: list[float]
) -> float:
    n = len(m)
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


def simulate(
    x: list[float], y: list[float], z: list[float], vx: list[float], vy: list[float], vz: list[float], m: list[float], steps: int
) -> None:
    n = len(m)
    ax = [0.0] * n
    ay = [0.0] * n
    az = [0.0] * n
    half_dt = 0.5 * DT
    dt = DT
    compute_acc(x, y, z, m, ax, ay, az)

    for _ in range(steps):
        for i in range(n):
            vxi = vx[i] + half_dt * ax[i]
            vyi = vy[i] + half_dt * ay[i]
            vzi = vz[i] + half_dt * az[i]
            vx[i], vy[i], vz[i] = vxi, vyi, vzi
            x[i] += dt * vxi
            y[i] += dt * vyi
            z[i] += dt * vzi
        compute_acc(x, y, z, m, ax, ay, az)
        for i in range(n):
            vx[i] += half_dt * ax[i]
            vy[i] += half_dt * ay[i]
            vz[i] += half_dt * az[i]


def main() -> None:
    x, y, z, vx, vy, vz, m = init_system(N_BODIES)
    e0 = total_energy(x, y, z, vx, vy, vz, m)

    t0 = time.perf_counter_ns()
    simulate(x, y, z, vx, vy, vz, m, STEPS)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    ef = total_energy(x, y, z, vx, vy, vz, m)
    all_finite = 1 if all(math.isfinite(v) for arr in (x, y, z, vx, vy, vz) for v in arr) else 0
    mtot = sum(m)
    com_x = sum(m[i] * x[i] for i in range(N_BODIES)) / mtot
    com_y = sum(m[i] * y[i] for i in range(N_BODIES)) / mtot
    com_z = sum(m[i] * z[i] for i in range(N_BODIES)) / mtot
    # Verifier conservation impulsion (somme m_i * v_i ~ 0)
    pvx = sum(m[i] * vx[i] for i in range(N_BODIES))
    pvy = sum(m[i] * vy[i] for i in range(N_BODIES))
    pvz = sum(m[i] * vz[i] for i in range(N_BODIES))
    mom_ok = 1 if math.sqrt(pvx * pvx + pvy * pvy + pvz * pvz) < 1.0e-5 and abs(com_x) < 1.0 else 0
    rel_drift = abs(ef - e0) / abs(e0)
    energy_ok = 1 if rel_drift < 0.05 else 0

    e0_q = int(abs(e0) * 10.0 + 0.5)
    ef_q = int(abs(ef) * 10.0 + 0.5)
    chk = f"{all_finite}{mom_ok}{energy_ok}:{e0_q}:{ef_q}"
    print(f"RESULT|exercise=ex06_nbody|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={chk}")


if __name__ == "__main__":
    main()
