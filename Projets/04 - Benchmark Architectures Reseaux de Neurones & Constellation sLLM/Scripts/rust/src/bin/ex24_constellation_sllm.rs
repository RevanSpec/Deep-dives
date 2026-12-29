//! EX24 — Constellation sLLM Bout-en-Bout (6 Micro-Modèles hétérogènes) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const D: usize = 128;
const L_Q: usize = 16;
const HEADS: usize = 4;
const HD: usize = 32;
const KV_HEADS: usize = 2;
const KV_DIM: usize = KV_HEADS * HD;
const H_ENC: usize = 256;
const H_BIT: usize = 512;
const E_SSM: usize = 256;
const N_SSM: usize = 8;
const L_SSM: usize = 32;
const V_G: usize = 1024;
const DEG_G: usize = 10;
const GEN_TOKS: usize = 16;
const N_VER: usize = 8;
const N_QUERIES: usize = 32;
const BATCH_REPS: usize = 4;
const INV_U53: f64 = 1.0 / 9007199254740992.0;

#[inline]
fn rms_norm(x: &[f32], out: &mut [f32]) {
    let ss = C::dot_f32(x, x);
    let inv = 1.0_f32 / (ss / (x.len() as f32) + 1e-5_f32).sqrt();
    for i in 0..x.len() { out[i] = x[i] * inv; }
}

struct BitNetW { out_dim: usize, nb: usize, packed: Vec<u8>, scales: Vec<f32> }

fn pack_bitnet(out_dim: usize, in_dim: usize, seed: u64) -> BitNetW {
    let nb = in_dim / 4;
    let mut packed = vec![0u8; out_dim * nb];
    let mut scales = vec![0.0_f32; out_dim];
    let mut state = seed;
    let base = 1.0_f64 / (in_dim as f64).sqrt();
    for r in 0..out_dim {
        let su = C::splitmix64(&mut state);
        scales[r] = (base * (0.8 + 0.4 * ((su >> 11) as f64) * INV_U53)) as f32;
        for b in 0..nb {
            let mut bv = 0u8;
            for k in 0..4 {
                let u = C::splitmix64(&mut state);
                bv |= ((u % 3) as u8) << (2 * k);
            }
            packed[r * nb + b] = bv;
        }
    }
    BitNetW { out_dim, nb, packed, scales }
}

#[inline]
fn bitnet_mv(m: &BitNetW, x: &[f32], out: &mut [f32]) {
    const LUT: [f32; 4] = [0.0, 1.0, -1.0, 0.0];
    let nb = m.nb;
    for r in 0..m.out_dim {
        let row = &m.packed[r * nb..(r + 1) * nb];
        let mut a0 = 0.0_f32; let mut a1 = 0.0_f32; let mut a2 = 0.0_f32; let mut a3 = 0.0_f32;
        for b in 0..nb {
            let bv = row[b] as usize;
            let c = b * 4;
            a0 += LUT[bv & 3] * x[c];
            a1 += LUT[(bv >> 2) & 3] * x[c + 1];
            a2 += LUT[(bv >> 4) & 3] * x[c + 2];
            a3 += LUT[(bv >> 6) & 3] * x[c + 3];
        }
        out[r] = ((a0 + a1) + (a2 + a3)) * m.scales[r];
    }
}

fn build_kg_csr(seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut rp = vec![0usize; V_G + 1];
    let mut ci = vec![0usize; V_G * DEG_G];
    let mut state = seed;
    for u in 0..V_G {
        rp[u] = u * DEG_G;
        ci[u * DEG_G] = u;
        for e in 1..DEG_G {
            let r = C::splitmix64(&mut state);
            ci[u * DEG_G + e] = if e < 3 { (r % 32) as usize } else { (r % (V_G as u64)) as usize };
        }
    }
    rp[V_G] = V_G * DEG_G;
    (rp, ci)
}

#[inline]
fn apply_rope(vec: &mut [f32], n_heads: usize, pos: usize) {
    let half = HD / 2;
    for h in 0..n_heads {
        let off = h * HD;
        for i in 0..half {
            let theta = (pos as f64) * 10000.0_f64.powf(-2.0 * (i as f64) / (HD as f64));
            let cs = theta.cos() as f32;
            let sn = theta.sin() as f32;
            let x0 = vec[off + i];
            let x1 = vec[off + half + i];
            vec[off + i] = x0 * cs - x1 * sn;
            vec[off + half + i] = x0 * sn + x1 * cs;
        }
    }
}

struct Constellation {
    ewq: Vec<f32>, ewk: Vec<f32>, ewv: Vec<f32>, ewo: Vec<f32>, ewf1: Vec<f32>, ewf2: Vec<f32>,
    wr1: Vec<f32>, wr2: Vec<f32>, wrh: Vec<f32>,
    bu0: BitNetW, bd0: BitNetW, bu1: BitNetW, bd1: BitNetW,
    m_in: Vec<f32>, m_dt: Vec<f32>, m_b: Vec<f32>, m_c: Vec<f32>, m_out: Vec<f32>, m_alog: Vec<f32>,
    rp: Vec<usize>, ci: Vec<usize>, kg_x: Vec<f32>, ws1: Vec<f32>, wn1: Vec<f32>, ws2: Vec<f32>, wn2: Vec<f32>,
    dwq: Vec<f32>, dwk: Vec<f32>, dwv: Vec<f32>, dwo: Vec<f32>, dwf1: Vec<f32>, dwf2: Vec<f32>,
    wv1: Vec<f32>, wv2: Vec<f32>,
}

impl Constellation {
    fn new() -> Self {
        let mut wrh = C::init_uniform(4 * D, 0.06, 0x2422);
        for c in 0..4 {
            for d in 0..32 { wrh[c * D + c * 32 + d] += 0.35_f32; }
        }
        let (rp, ci) = build_kg_csr(0x2450);
        Self {
            ewq: C::init_uniform(2 * D * D, 0.08, 0x2410),
            ewk: C::init_uniform(2 * D * D, 0.08, 0x2411),
            ewv: C::init_uniform(2 * D * D, 0.08, 0x2412),
            ewo: C::init_uniform(2 * D * D, 0.06, 0x2413),
            ewf1: C::init_uniform(2 * H_ENC * D, 0.07, 0x2414),
            ewf2: C::init_uniform(2 * D * H_ENC, 0.05, 0x2415),
            wr1: C::init_uniform(2 * H_ENC * D, 0.07, 0x2420),
            wr2: C::init_uniform(2 * D * H_ENC, 0.05, 0x2421),
            wrh,
            bu0: pack_bitnet(H_BIT, D, 0x2430), bd0: pack_bitnet(D, H_BIT, 0x2431),
            bu1: pack_bitnet(H_BIT, D, 0x2432), bd1: pack_bitnet(D, H_BIT, 0x2433),
            m_in: C::init_uniform(2 * 2 * E_SSM * D, 0.07, 0x2440),
            m_dt: C::init_uniform(2 * E_SSM * E_SSM, 0.04, 0x2441),
            m_b: C::init_uniform(2 * N_SSM * E_SSM, 0.06, 0x2442),
            m_c: C::init_uniform(2 * N_SSM * E_SSM, 0.06, 0x2443),
            m_out: C::init_uniform(2 * D * E_SSM, 0.05, 0x2444),
            m_alog: C::init_uniform(2 * E_SSM * N_SSM, 0.5, 0x2445),
            rp, ci,
            kg_x: C::init_normal(V_G * D, 0.5, 0x2451),
            ws1: C::init_uniform(D * D, 0.08, 0x2452),
            wn1: C::init_uniform(D * D, 0.08, 0x2453),
            ws2: C::init_uniform(D * D, 0.08, 0x2454),
            wn2: C::init_uniform(D * D, 0.08, 0x2455),
            dwq: C::init_uniform(2 * D * D, 0.08, 0x2460),
            dwk: C::init_uniform(2 * KV_DIM * D, 0.08, 0x2461),
            dwv: C::init_uniform(2 * KV_DIM * D, 0.08, 0x2462),
            dwo: C::init_uniform(2 * D * D, 0.06, 0x2463),
            dwf1: C::init_uniform(2 * H_ENC * D, 0.07, 0x2464),
            dwf2: C::init_uniform(2 * D * H_ENC, 0.05, 0x2465),
            wv1: C::init_uniform(64 * D * 2, 0.07, 0x2470),
            wv2: C::init_uniform(N_VER * 64, 0.12, 0x2471),
        }
    }

    fn run_encoder(&self, xq: &[f32], emb_out: &mut [f32]) {
        let mut h = xq.to_vec();
        let mut xn = [0.0_f32; D];
        let mut q = vec![0.0_f32; L_Q * D];
        let mut k = vec![0.0_f32; L_Q * D];
        let mut v = vec![0.0_f32; L_Q * D];
        let mut ctx = [0.0_f32; D];
        let mut proj = [0.0_f32; D];
        let mut ff = [0.0_f32; H_ENC];
        let mut scores = [0.0_f32; L_Q];
        let scale = 1.0_f32 / (HD as f32).sqrt();

        for l in 0..2 {
            let wq = &self.ewq[l * D * D..(l + 1) * D * D];
            let wk = &self.ewk[l * D * D..(l + 1) * D * D];
            let wv = &self.ewv[l * D * D..(l + 1) * D * D];
            let wo = &self.ewo[l * D * D..(l + 1) * D * D];
            let wf1 = &self.ewf1[l * H_ENC * D..(l + 1) * H_ENC * D];
            let wf2 = &self.ewf2[l * D * H_ENC..(l + 1) * D * H_ENC];
            for t in 0..L_Q {
                rms_norm(&h[t * D..(t + 1) * D], &mut xn);
                C::gemv_nt(wq, &xn, None, &mut q[t * D..(t + 1) * D], D, D, 1);
                C::gemv_nt(wk, &xn, None, &mut k[t * D..(t + 1) * D], D, D, 1);
                C::gemv_nt(wv, &xn, None, &mut v[t * D..(t + 1) * D], D, D, 1);
            }
            for t in 0..L_Q {
                for hd in 0..HEADS {
                    let off = hd * HD;
                    let qt = &q[t * D + off..t * D + off + HD];
                    let mut mx = f32::NEG_INFINITY;
                    for s in 0..L_Q {
                        let sv = C::dot_f32(qt, &k[s * D + off..s * D + off + HD]) * scale;
                        scores[s] = sv;
                        if sv > mx { mx = sv; }
                    }
                    let mut sm = 0.0_f32;
                    for s in 0..L_Q { let e = (scores[s] - mx).exp(); scores[s] = e; sm += e; }
                    let inv = 1.0_f32 / sm;
                    ctx[off..off + HD].fill(0.0);
                    for s in 0..L_Q {
                        C::axpy_f32(scores[s] * inv, &v[s * D + off..s * D + off + HD], &mut ctx[off..off + HD]);
                    }
                }
                C::gemv_nt(wo, &ctx, None, &mut proj, D, D, 1);
                for d in 0..D { h[t * D + d] += proj[d]; }
                rms_norm(&h[t * D..(t + 1) * D], &mut xn);
                C::gemv_nt(wf1, &xn, None, &mut ff, H_ENC, D, 1);
                for x in &mut ff { *x = C::silu(*x); }
                C::gemv_nt(wf2, &ff, None, &mut proj, D, H_ENC, 1);
                for d in 0..D { h[t * D + d] += proj[d]; }
            }
        }
        let inv_l = 1.0_f32 / (L_Q as f32);
        emb_out.fill(0.0);
        for t in 0..L_Q { for d in 0..D { emb_out[d] += h[t * D + d]; } }
        for d in 0..D { emb_out[d] *= inv_l; }
        let inv_n = 1.0_f32 / (C::dot_f32(emb_out, emb_out).sqrt() + 1e-6_f32);
        for d in 0..D { emb_out[d] *= inv_n; }
    }

    fn run_router(&self, emb: &[f32]) -> usize {
        let mut h = [0.0_f32; D];
        h.copy_from_slice(emb);
        let mut xn = [0.0_f32; D];
        let mut mid = [0.0_f32; H_ENC];
        let mut dl = [0.0_f32; D];
        for l in 0..2 {
            rms_norm(&h, &mut xn);
            C::gemv_nt(&self.wr1[l * H_ENC * D..(l + 1) * H_ENC * D], &xn, None, &mut mid, H_ENC, D, 1);
            for v in &mut mid { *v = C::silu(*v); }
            C::gemv_nt(&self.wr2[l * D * H_ENC..(l + 1) * D * H_ENC], &mid, None, &mut dl, D, H_ENC, 1);
            for d in 0..D { h[d] += dl[d]; }
        }
        let mut logits = [0.0_f32; 4];
        C::gemv_nt(&self.wrh, &h, None, &mut logits, 4, D, 1);
        let mut best = 0;
        for c in 1..4 { if logits[c] > logits[best] { best = c; } }
        best
    }

    fn run_spec_bitnet(&self, emb: &[f32], out: &mut [f32]) {
        out.copy_from_slice(emb);
        let mut xn = [0.0_f32; D];
        let mut mid = [0.0_f32; H_BIT];
        let mut dl = [0.0_f32; D];
        rms_norm(out, &mut xn);
        bitnet_mv(&self.bu0, &xn, &mut mid);
        for v in &mut mid { *v = if *v > 0.0 { *v * *v } else { 0.0 }; }
        bitnet_mv(&self.bd0, &mid, &mut dl);
        for d in 0..D { out[d] += dl[d]; }
        rms_norm(out, &mut xn);
        bitnet_mv(&self.bu1, &xn, &mut mid);
        for v in &mut mid { *v = if *v > 0.0 { *v * *v } else { 0.0 }; }
        bitnet_mv(&self.bd1, &mid, &mut dl);
        for d in 0..D { out[d] += dl[d]; }
    }

    fn run_spec_mamba(&self, emb: &[f32], xq: &[f32], out: &mut [f32]) {
        let mut seq = vec![0.0_f32; L_SSM * D];
        for t in 0..L_SSM {
            let src = t % L_Q;
            for d in 0..D { seq[t * D + d] = 0.5_f32 * xq[src * D + d] + 0.5_f32 * emb[d]; }
        }
        let mut xn = [0.0_f32; D];
        let mut uz = [0.0_f32; 2 * E_SSM];
        let mut dt_v = [0.0_f32; E_SSM];
        let mut b_v = [0.0_f32; N_SSM];
        let mut c_v = [0.0_f32; N_SSM];
        let mut y_e = [0.0_f32; E_SSM];
        let mut proj = [0.0_f32; D];

        for l in 0..2 {
            let mut ssm_h = vec![0.0_f32; E_SSM * N_SSM];
            let win = &self.m_in[l * 2 * E_SSM * D..(l + 1) * 2 * E_SSM * D];
            let wdt = &self.m_dt[l * E_SSM * E_SSM..(l + 1) * E_SSM * E_SSM];
            let wb = &self.m_b[l * N_SSM * E_SSM..(l + 1) * N_SSM * E_SSM];
            let wc = &self.m_c[l * N_SSM * E_SSM..(l + 1) * N_SSM * E_SSM];
            let wout = &self.m_out[l * D * E_SSM..(l + 1) * D * E_SSM];
            let alog = &self.m_alog[l * E_SSM * N_SSM..(l + 1) * E_SSM * N_SSM];
            for t in 0..L_SSM {
                rms_norm(&seq[t * D..(t + 1) * D], &mut xn);
                C::gemv_nt(win, &xn, None, &mut uz, 2 * E_SSM, D, 1);
                for v in &mut uz { *v = C::silu(*v); }
                let (u_vec, z_vec) = uz.split_at(E_SSM);
                C::gemv_nt(wdt, u_vec, None, &mut dt_v, E_SSM, E_SSM, 1);
                C::gemv_nt(wb, u_vec, None, &mut b_v, N_SSM, E_SSM, 1);
                C::gemv_nt(wc, u_vec, None, &mut c_v, N_SSM, E_SSM, 1);
                for e in 0..E_SSM {
                    let dr = dt_v[e];
                    let dt = (if dr > 15.0 { dr } else { (1.0_f32 + dr.exp()).ln() }) * 0.1_f32;
                    let ue = u_vec[e];
                    let mut acc_y = 0.0_f32;
                    let base = e * N_SSM;
                    for n in 0..N_SSM {
                        let a_val = -alog[base + n].exp();
                        let da = (dt * a_val).exp();
                        let st = da * ssm_h[base + n] + (dt * b_v[n]) * ue;
                        ssm_h[base + n] = st;
                        acc_y += st * c_v[n];
                    }
                    y_e[e] = (acc_y + ue) * z_vec[e];
                }
                C::gemv_nt(wout, &y_e, None, &mut proj, D, E_SSM, 1);
                for d in 0..D { seq[t * D + d] += proj[d]; }
            }
        }
        out.copy_from_slice(&seq[(L_SSM - 1) * D..L_SSM * D]);
    }

    fn run_spec_gnn(&self, emb: &[f32], target_u: usize, out: &mut [f32]) {
        let inv_deg = 1.0_f32 / (DEG_G as f32);
        let mut h1_loc = [0.0_f32; DEG_G * D];
        let mut agg = [0.0_f32; D];
        let mut p1 = [0.0_f32; D];
        let mut p2 = [0.0_f32; D];
        let u_st = self.rp[target_u];
        for k in 0..DEG_G {
            let wk = self.ci[u_st + k];
            let w_st = self.rp[wk];
            agg.fill(0.0);
            for j in 0..DEG_G {
                let nb = self.ci[w_st + j];
                C::axpy_f32(inv_deg, &self.kg_x[nb * D..(nb + 1) * D], &mut agg);
            }
            C::gemv_nt(&self.ws1, &self.kg_x[wk * D..(wk + 1) * D], None, &mut p1, D, D, 1);
            C::gemv_nt(&self.wn1, &agg, None, &mut p2, D, D, 1);
            for d in 0..D {
                let v = p1[d] + p2[d] + 0.25_f32 * emb[d];
                h1_loc[k * D + d] = if v > 0.0 { v } else { 0.0 };
            }
        }
        agg.fill(0.0);
        for k in 0..DEG_G { C::axpy_f32(inv_deg, &h1_loc[k * D..(k + 1) * D], &mut agg); }
        C::gemv_nt(&self.ws2, &h1_loc[0..D], None, &mut p1, D, D, 1);
        C::gemv_nt(&self.wn2, &agg, None, &mut p2, D, D, 1);
        for d in 0..D { out[d] = p1[d] + p2[d] + emb[d]; }
    }

    fn run_spec_decoder(&self, emb: &[f32], xq: &[f32], out: &mut [f32]) {
        const MAX_LEN: usize = L_Q + GEN_TOKS;
        let mut k_cache = vec![0.0_f32; 2 * MAX_LEN * KV_DIM];
        let mut v_cache = vec![0.0_f32; 2 * MAX_LEN * KV_DIM];
        let mut cur = [0.0_f32; D];
        let mut xn = [0.0_f32; D];
        let mut qv = [0.0_f32; D];
        let mut kv = [0.0_f32; KV_DIM];
        let mut vv = [0.0_f32; KV_DIM];
        let mut ctx = [0.0_f32; D];
        let mut proj = [0.0_f32; D];
        let mut ff = [0.0_f32; H_ENC];
        let mut scores = [0.0_f32; MAX_LEN];
        let scale = 1.0_f32 / (HD as f32).sqrt();

        for step in 0..MAX_LEN {
            if step < L_Q {
                cur.copy_from_slice(&xq[step * D..(step + 1) * D]);
            } else {
                for d in 0..D { cur[d] = 0.8_f32 * cur[d] + 0.2_f32 * emb[d]; }
            }
            for l in 0..2 {
                rms_norm(&cur, &mut xn);
                C::gemv_nt(&self.dwq[l * D * D..(l + 1) * D * D], &xn, None, &mut qv, D, D, 1);
                C::gemv_nt(&self.dwk[l * KV_DIM * D..(l + 1) * KV_DIM * D], &xn, None, &mut kv, KV_DIM, D, 1);
                C::gemv_nt(&self.dwv[l * KV_DIM * D..(l + 1) * KV_DIM * D], &xn, None, &mut vv, KV_DIM, D, 1);
                apply_rope(&mut qv, HEADS, step);
                apply_rope(&mut kv, KV_HEADS, step);
                let l_off = l * MAX_LEN * KV_DIM;
                k_cache[l_off + step * KV_DIM..l_off + (step + 1) * KV_DIM].copy_from_slice(&kv);
                v_cache[l_off + step * KV_DIM..l_off + (step + 1) * KV_DIM].copy_from_slice(&vv);
                for h in 0..HEADS {
                    let kvh = h / 2;
                    let q_off = h * HD;
                    let k_off = kvh * HD;
                    let mut mx = f32::NEG_INFINITY;
                    for s in 0..=step {
                        let sv = C::dot_f32(&qv[q_off..q_off + HD], &k_cache[l_off + s * KV_DIM + k_off..l_off + s * KV_DIM + k_off + HD]) * scale;
                        scores[s] = sv;
                        if sv > mx { mx = sv; }
                    }
                    let mut sm = 0.0_f32;
                    for s in 0..=step { let e = (scores[s] - mx).exp(); scores[s] = e; sm += e; }
                    let inv = 1.0_f32 / sm;
                    ctx[q_off..q_off + HD].fill(0.0);
                    for s in 0..=step {
                        C::axpy_f32(scores[s] * inv, &v_cache[l_off + s * KV_DIM + k_off..l_off + s * KV_DIM + k_off + HD], &mut ctx[q_off..q_off + HD]);
                    }
                }
                C::gemv_nt(&self.dwo[l * D * D..(l + 1) * D * D], &ctx, None, &mut proj, D, D, 1);
                for d in 0..D { cur[d] += proj[d]; }
                rms_norm(&cur, &mut xn);
                C::gemv_nt(&self.dwf1[l * H_ENC * D..(l + 1) * H_ENC * D], &xn, None, &mut ff, H_ENC, D, 1);
                for v in &mut ff { *v = C::silu(*v); }
                C::gemv_nt(&self.dwf2[l * D * H_ENC..(l + 1) * D * H_ENC], &ff, None, &mut proj, D, H_ENC, 1);
                for d in 0..D { cur[d] += proj[d]; }
            }
        }
        out.copy_from_slice(&cur);
    }

    fn run_verifier(&self, emb: &[f32], sout: &[f32], verdict_out: &mut [f32]) -> usize {
        let mut cat = [0.0_f32; D * 2];
        cat[..D].copy_from_slice(emb);
        cat[D..].copy_from_slice(sout);
        let mut hid = [0.0_f32; 64];
        C::gemv_nt(&self.wv1, &cat, None, &mut hid, 64, D * 2, 1);
        for v in &mut hid { *v = C::silu(*v); }
        C::gemv_nt(&self.wv2, &hid, None, verdict_out, N_VER, 64, 1);
        let mut best = 0;
        for c in 1..N_VER { if verdict_out[c] > verdict_out[best] { best = c; } }
        best
    }

    fn run_query(&self, q: usize, xq: &[f32], verdict_out: &mut [f32]) -> (usize, usize) {
        let mut emb = [0.0_f32; D];
        let mut sout = [0.0_f32; D];
        self.run_encoder(xq, &mut emb);
        let eid = self.run_router(&emb);
        match eid {
            0 => self.run_spec_bitnet(&emb, &mut sout),
            1 => self.run_spec_mamba(&emb, xq, &mut sout),
            2 => self.run_spec_gnn(&emb, (q * 47 + 13) % V_G, &mut sout),
            _ => self.run_spec_decoder(&emb, xq, &mut sout),
        }
        let vc = self.run_verifier(&emb, &sout, verdict_out);
        (eid, vc)
    }
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let cst = Constellation::new();
    let mut x_all = C::init_normal(N_QUERIES * L_Q * D, 0.45, 0x2401);
    for q in 0..N_QUERIES {
        let dom = q % 4;
        for t in 0..L_Q {
            for d in 0..32 {
                x_all[(q * L_Q + t) * D + dom * 32 + d] += 0.8_f32;
            }
        }
    }

    let mut enc_ms = 0.0_f64; let mut rtr_ms = 0.0_f64;
    let mut s0_ms = 0.0_f64; let mut s1_ms = 0.0_f64; let mut s2_ms = 0.0_f64; let mut s3_ms = 0.0_f64;
    let mut ver_ms = 0.0_f64;
    let mut b1_lat = Vec::with_capacity(N_QUERIES);
    let mut h_exact = 0xCBF29CE484222325_u64;
    let mut stream_norm = 0.0_f64;
    let mut conf_sum = 0.0_f64;
    let mut emb = [0.0_f32; D];
    let mut sout = [0.0_f32; D];
    let mut v_log = [0.0_f32; N_VER];

    let t0 = Instant::now();
    for q in 0..N_QUERIES {
        let xq = &x_all[q * L_Q * D..(q + 1) * L_Q * D];
        let tq0 = Instant::now();

        let te0 = Instant::now();
        cst.run_encoder(xq, &mut emb);
        enc_ms += te0.elapsed().as_secs_f64() * 1e3;

        let tr0 = Instant::now();
        let eid = cst.run_router(&emb);
        rtr_ms += tr0.elapsed().as_secs_f64() * 1e3;

        let ts0 = Instant::now();
        match eid {
            0 => { cst.run_spec_bitnet(&emb, &mut sout); s0_ms += ts0.elapsed().as_secs_f64() * 1e3; }
            1 => { cst.run_spec_mamba(&emb, xq, &mut sout); s1_ms += ts0.elapsed().as_secs_f64() * 1e3; }
            2 => { cst.run_spec_gnn(&emb, (q * 47 + 13) % V_G, &mut sout); s2_ms += ts0.elapsed().as_secs_f64() * 1e3; }
            _ => { cst.run_spec_decoder(&emb, xq, &mut sout); s3_ms += ts0.elapsed().as_secs_f64() * 1e3; }
        }

        let tv0 = Instant::now();
        let vc = cst.run_verifier(&emb, &sout, &mut v_log);
        ver_ms += tv0.elapsed().as_secs_f64() * 1e3;

        b1_lat.push(tq0.elapsed().as_secs_f64() * 1e6);
        h_exact = C::fnv1a_u64_step(h_exact, (eid * 16 + vc) as u64);
        stream_norm += C::l2_norm_f64(&v_log);
        conf_sum += 1.0_f64 / (1.0_f64 + (-(v_log[vc] as f64)).exp());
    }

    let tb = Instant::now();
    let mut verdicts = vec![0.0_f32; N_QUERIES * N_VER];
    let mut b_codes = vec![0u64; N_QUERIES];
    for _ in 0..BATCH_REPS {
        if n_threads > 1 {
            verdicts.par_chunks_mut(N_VER)
                .zip(b_codes.par_iter_mut())
                .enumerate()
                .for_each(|(q, (vo, bc))| {
                    let (eid, vc) = cst.run_query(q, &x_all[q * L_Q * D..(q + 1) * L_Q * D], vo);
                    *bc = (eid * 16 + vc) as u64;
                });
        } else {
            for q in 0..N_QUERIES {
                let (eid, vc) = cst.run_query(q, &x_all[q * L_Q * D..(q + 1) * L_Q * D], &mut verdicts[q * N_VER..(q + 1) * N_VER]);
                b_codes[q] = (eid * 16 + vc) as u64;
            }
        }
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1e3;
    for &bc in &b_codes { h_exact = C::fnv1a_u64_step(h_exact, bc); }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let exact_str = format!("{h_exact:016x}");
    let v0 = stream_norm / (N_QUERIES as f64);
    let v1 = conf_sum / (N_QUERIES as f64);
    let v2 = C::l2_norm_f64(&verdicts);
    let chk = C::format_validation(&exact_str, v0, v1, v2);
    let throughput = ((N_QUERIES * (1 + BATCH_REPS)) as f64) / (elapsed_ms / 1000.0);
    let mode = C::get_mode(n_threads);
    let p50 = C::percentile_us(&mut b1_lat, 50.0);
    let p99 = C::percentile_us(&mut b1_lat, 99.0);
    println!("RESULT|exercise=ex24_constellation_sllm|lang=rust|mode={mode}|elapsed_ms={elapsed_ms:.3}|checksum={chk}");
    println!(
        "EXTRA|b1_p50_us={p50:.2}|b1_p99_us={p99:.2}|batch_ms={batch_ms:.3}|train_ms=0.000|throughput={throughput:.2}|unit=queries/s|enc_ms={enc_ms:.3}|rtr_ms={rtr_ms:.3}|s0_bitnet_ms={s0_ms:.3}|s1_mamba_ms={s1_ms:.3}|s2_gnn_ms={s2_ms:.3}|s3_dec_ms={s3_ms:.3}|ver_ms={ver_ms:.3}"
    );
}
