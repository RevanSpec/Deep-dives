// EX06 - Simulation N-Corps 3D & Singularites rasantes (32 corps, 2000 pas) - Rust.

use std::time::Instant;

const N_BODIES: usize = 32;
const STEPS: usize = 2000;
const DT: f64 = 0.00005;
const EPS2: f64 = 1.0e-9;

struct System {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    vx: Vec<f64>,
    vy: Vec<f64>,
    vz: Vec<f64>,
    m: Vec<f64>,
}

fn init_system(n: usize) -> System {
    let mut s = System {
        x: vec![0.0; n],
        y: vec![0.0; n],
        z: vec![0.0; n],
        vx: vec![0.0; n],
        vy: vec![0.0; n],
        vz: vec![0.0; n],
        m: vec![0.0; n],
    };

    s.m[0] = 1_000_000.0;

    s.x[1] = 10.0;
    s.vx[1] = 50.0;
    s.vy[1] = 310.0;
    s.vz[1] = 0.5;
    s.m[1] = 100.0;

    s.x[2] = 10.0 + 1.0e-7;
    s.y[2] = 1.0e-8;
    s.z[2] = -1.0e-8;
    s.vx[2] = -50.0;
    s.vy[2] = 310.0;
    s.vz[2] = -0.5;
    s.m[2] = 100.0;

    s.x[3] = -8.0;
    s.y[3] = 0.5;
    s.z[3] = -0.25;
    s.vx[3] = -15.0;
    s.vy[3] = -350.0;
    s.vz[3] = 2.0;
    s.m[3] = 1.0e-6;

    for i in 4..n {
        let t_num = (((i * 19) % 97) as isize) - 48;
        let t = (t_num as f64) / 25.0;
        let denom = 1.0 + t * t;
        let ct = (1.0 - t * t) / denom;
        let st = (2.0 * t) / denom;
        let radius = 6.0 + ((i % 9) as f64) * 1.75;
        let speed = (s.m[0] / radius).sqrt();
        s.x[i] = radius * ct;
        s.y[i] = radius * st;
        s.z[i] = (((i % 5) as isize) - 2) as f64 * 0.15;
        s.vx[i] = -speed * st;
        s.vy[i] = speed * ct;
        s.vz[i] = (((i % 3) as isize) - 1) as f64 * 0.8;
        s.m[i] = 1.0 + ((i % 7) as f64) * 2.5;
    }

    let mut px = 0.0;
    let mut py = 0.0;
    let mut pz = 0.0;
    for i in 1..n {
        px += s.m[i] * s.vx[i];
        py += s.m[i] * s.vy[i];
        pz += s.m[i] * s.vz[i];
    }
    s.vx[0] = -px / s.m[0];
    s.vy[0] = -py / s.m[0];
    s.vz[0] = -pz / s.m[0];
    s
}

fn compute_acc(s: &System, ax: &mut [f64], ay: &mut [f64], az: &mut [f64]) {
    let n = s.m.len();
    for i in 0..n {
        ax[i] = 0.0;
        ay[i] = 0.0;
        az[i] = 0.0;
    }
    for i in 0..n {
        let (xi, yi, zi, mi) = (s.x[i], s.y[i], s.z[i], s.m[i]);
        let mut axi = 0.0;
        let mut ayi = 0.0;
        let mut azi = 0.0;
        for j in (i + 1)..n {
            let dx = s.x[j] - xi;
            let dy = s.y[j] - yi;
            let dz = s.z[j] - zi;
            let r2 = dx * dx + dy * dy + dz * dz + EPS2;
            let inv_r = 1.0 / r2.sqrt();
            let inv_r3 = inv_r * inv_r * inv_r;
            let fx = dx * inv_r3;
            let fy = dy * inv_r3;
            let fz = dz * inv_r3;
            let mj = s.m[j];
            axi += mj * fx;
            ayi += mj * fy;
            azi += mj * fz;
            ax[j] -= mi * fx;
            ay[j] -= mi * fy;
            az[j] -= mi * fz;
        }
        ax[i] += axi;
        ay[i] += ayi;
        az[i] += azi;
    }
}

fn total_energy(s: &System) -> f64 {
    let n = s.m.len();
    let mut e = 0.0;
    for i in 0..n {
        let v2 = s.vx[i] * s.vx[i] + s.vy[i] * s.vy[i] + s.vz[i] * s.vz[i];
        e += 0.5 * s.m[i] * v2;
        for j in (i + 1)..n {
            let dx = s.x[j] - s.x[i];
            let dy = s.y[j] - s.y[i];
            let dz = s.z[j] - s.z[i];
            let r = (dx * dx + dy * dy + dz * dz + EPS2).sqrt();
            e -= (s.m[i] * s.m[j]) / r;
        }
    }
    e
}

fn simulate(s: &mut System, steps: usize) {
    let n = s.m.len();
    let mut ax = vec![0.0; n];
    let mut ay = vec![0.0; n];
    let mut az = vec![0.0; n];
    let half_dt = 0.5 * DT;
    compute_acc(s, &mut ax, &mut ay, &mut az);

    for _ in 0..steps {
        for i in 0..n {
            let vxi = s.vx[i] + half_dt * ax[i];
            let vyi = s.vy[i] + half_dt * ay[i];
            let vzi = s.vz[i] + half_dt * az[i];
            s.vx[i] = vxi;
            s.vy[i] = vyi;
            s.vz[i] = vzi;
            s.x[i] += DT * vxi;
            s.y[i] += DT * vyi;
            s.z[i] += DT * vzi;
        }
        compute_acc(s, &mut ax, &mut ay, &mut az);
        for i in 0..n {
            s.vx[i] += half_dt * ax[i];
            s.vy[i] += half_dt * ay[i];
            s.vz[i] += half_dt * az[i];
        }
    }
}

fn main() {
    let mut s = init_system(N_BODIES);
    let e0 = total_energy(&s);

    let t0 = Instant::now();
    simulate(&mut s, STEPS);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let ef = total_energy(&s);
    let mut all_finite: u8 = 1;
    for i in 0..N_BODIES {
        if !(s.x[i].is_finite()
            && s.y[i].is_finite()
            && s.z[i].is_finite()
            && s.vx[i].is_finite()
            && s.vy[i].is_finite()
            && s.vz[i].is_finite())
        {
            all_finite = 0;
        }
    }
    let mut mtot = 0.0;
    let mut com_x = 0.0;
    let mut pvx = 0.0;
    let mut pvy = 0.0;
    let mut pvz = 0.0;
    for i in 0..N_BODIES {
        mtot += s.m[i];
        com_x += s.m[i] * s.x[i];
        pvx += s.m[i] * s.vx[i];
        pvy += s.m[i] * s.vy[i];
        pvz += s.m[i] * s.vz[i];
    }
    com_x /= mtot;
    let p_norm = (pvx * pvx + pvy * pvy + pvz * pvz).sqrt();
    let mom_ok: u8 = if p_norm < 1.0e-5 && com_x.abs() < 1.0 { 1 } else { 0 };
    let rel_drift = (ef - e0).abs() / e0.abs();
    let energy_ok: u8 = if rel_drift < 0.05 { 1 } else { 0 };

    let e0_q = (e0.abs() * 10.0 + 0.5) as i64;
    let ef_q = (ef.abs() * 10.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex06_nbody|lang=rust|elapsed_ms={:.6}|checksum={}{}{}:{}:{}",
        elapsed_ms, all_finite, mom_ok, energy_ok, e0_q, ef_q
    );
}
