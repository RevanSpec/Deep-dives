use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use half::f16;
use std::time::Instant;

const BATCH: usize = 4;
const SEQ: usize = 2048;
const M: usize = BATCH * SEQ; // 8192
const D: usize = 4096;
const ODD_M: usize = 8193;
const ODD_D: usize = 4097;
const ODD_SEQ: usize = 2049;
const ITERS: usize = 15;

const KERNEL_SRC: &str = r#"
#include <cuda_fp16.h>

// Kernel generique 1 passe fusionnee (supporte D pair et D impair) :
// RMSNorm -> RoPE -> SiLU -> SwiGLU -> Residual -> Clamp[-25,25] -> Output RMSNorm
extern "C" __global__ void ex01_fused_f32(
    const float* __restrict__ x,
    const float* __restrict__ u,
    const float* __restrict__ r,
    const float* __restrict__ gamma,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ y,
    int seq_len,
    int d_val
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    int half_d = d_val / 2;
    size_t base = (size_t)row * (size_t)d_val;

    float x0_reg[9];
    float x1_reg[9];
    float local_ss = 0.0f;

    if ((d_val & 1) == 0) {
        const float2* x2 = reinterpret_cast<const float2*>(x + base);
        const float2* u2 = reinterpret_cast<const float2*>(u + base);
        const float2* r2 = reinterpret_cast<const float2*>(r + base);
        const float2* g2 = reinterpret_cast<const float2*>(gamma);
        float2* y2 = reinterpret_cast<float2*>(y + base);

        int j = 0;
        #pragma unroll
        for (int k = tx; k < half_d; k += 256, ++j) {
            float2 v = x2[k];
            x0_reg[j] = v.x;
            x1_reg[j] = v.y;
            local_ss += v.x * v.x + v.y * v.y;
        }
        ssum[tx] = local_ss;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tx < stride) ssum[tx] += ssum[tx + stride];
            __syncthreads();
        }
        float inv_rms1 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);
        int pos = row % seq_len;
        size_t rope_base = (size_t)pos * (size_t)half_d;

        float c0_reg[9];
        float c1_reg[9];
        float local_ss2 = 0.0f;
        j = 0;
        #pragma unroll
        for (int k = tx; k < half_d; k += 256, ++j) {
            float2 gv = g2[k];
            float nx0 = x0_reg[j] * inv_rms1 * gv.x;
            float nx1 = x1_reg[j] * inv_rms1 * gv.y;
            float cs = cos_tab[rope_base + k];
            float sn = sin_tab[rope_base + k];
            float p0 = nx0 * cs - nx1 * sn;
            float p1 = nx0 * sn + nx1 * cs;
            float s0 = p0 / (1.0f + expf(-p0));
            float s1 = p1 / (1.0f + expf(-p1));
            float2 uv = u2[k];
            float2 rv = r2[k];
            float c0 = fminf(fmaxf(s0 * uv.x + rv.x, -25.0f), 25.0f);
            float c1 = fminf(fmaxf(s1 * uv.y + rv.y, -25.0f), 25.0f);
            c0_reg[j] = c0;
            c1_reg[j] = c1;
            local_ss2 += c0 * c0 + c1 * c1;
        }
        ssum[tx] = local_ss2;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tx < stride) ssum[tx] += ssum[tx + stride];
            __syncthreads();
        }
        float inv_rms2 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);
        j = 0;
        #pragma unroll
        for (int k = tx; k < half_d; k += 256, ++j) {
            y2[k] = make_float2(c0_reg[j] * inv_rms2, c1_reg[j] * inv_rms2);
        }
        return;
    }

    int j = 0;
    for (int k = tx; k < half_d; k += 256, ++j) {
        int d0 = k * 2;
        float v0 = x[base + d0];
        float v1 = x[base + d0 + 1];
        x0_reg[j] = v0;
        x1_reg[j] = v1;
        local_ss += v0 * v0 + v1 * v1;
    }
    float xt = 0.0f;
    if ((d_val & 1) && tx == 0) {
        xt = x[base + d_val - 1];
        local_ss += xt * xt;
    }

    ssum[tx] = local_ss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) ssum[tx] += ssum[tx + stride];
        __syncthreads();
    }
    float inv_rms1 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);

    int pos = row % seq_len;
    size_t rope_base = (size_t)pos * (size_t)half_d;

    float c0_reg[9];
    float c1_reg[9];
    float local_ss2 = 0.0f;
    j = 0;
    for (int k = tx; k < half_d; k += 256, ++j) {
        int d0 = k * 2;
        float nx0 = x0_reg[j] * inv_rms1 * gamma[d0];
        float nx1 = x1_reg[j] * inv_rms1 * gamma[d0 + 1];
        float cs = cos_tab[rope_base + k];
        float sn = sin_tab[rope_base + k];
        float p0 = nx0 * cs - nx1 * sn;
        float p1 = nx0 * sn + nx1 * cs;
        float s0 = p0 / (1.0f + expf(-p0));
        float s1 = p1 / (1.0f + expf(-p1));
        float z0 = s0 * u[base + d0] + r[base + d0];
        float z1 = s1 * u[base + d0 + 1] + r[base + d0 + 1];
        float c0 = fminf(fmaxf(z0, -25.0f), 25.0f);
        float c1 = fminf(fmaxf(z1, -25.0f), 25.0f);
        c0_reg[j] = c0;
        c1_reg[j] = c1;
        local_ss2 += c0 * c0 + c1 * c1;
    }
    float ct = 0.0f;
    if ((d_val & 1) && tx == 0) {
        int last = d_val - 1;
        float pt = xt * inv_rms1 * gamma[last];
        float st = pt / (1.0f + expf(-pt));
        float zt = st * u[base + last] + r[base + last];
        ct = fminf(fmaxf(zt, -25.0f), 25.0f);
        local_ss2 += ct * ct;
    }

    ssum[tx] = local_ss2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) ssum[tx] += ssum[tx + stride];
        __syncthreads();
    }
    float inv_rms2 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);

    j = 0;
    for (int k = tx; k < half_d; k += 256, ++j) {
        int d0 = k * 2;
        y[base + d0] = c0_reg[j] * inv_rms2;
        y[base + d0 + 1] = c1_reg[j] * inv_rms2;
    }
    if ((d_val & 1) && tx == 0) {
        y[base + d_val - 1] = ct * inv_rms2;
    }
}

extern "C" __global__ void ex01_fused_f16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ u,
    const unsigned short* __restrict__ r,
    const unsigned short* __restrict__ gamma,
    const unsigned short* __restrict__ cos_tab,
    const unsigned short* __restrict__ sin_tab,
    unsigned short* __restrict__ y,
    int seq_len,
    int d_val
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    int half_d = d_val / 2;
    size_t base = (size_t)row * (size_t)d_val;

    float x0_reg[8];
    float x1_reg[8];
    float local_ss = 0.0f;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256;
        int d0 = k * 2;
        float v0 = __half2float(__ushort_as_half(x[base + d0]));
        float v1 = __half2float(__ushort_as_half(x[base + d0 + 1]));
        x0_reg[j] = v0;
        x1_reg[j] = v1;
        local_ss += v0 * v0 + v1 * v1;
    }

    ssum[tx] = local_ss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) ssum[tx] += ssum[tx + stride];
        __syncthreads();
    }
    float inv_rms1 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);

    int pos = row % seq_len;
    size_t rope_base = (size_t)pos * (size_t)half_d;

    float c0_reg[8];
    float c1_reg[8];
    float local_ss2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256;
        int d0 = k * 2;
        float nx0 = x0_reg[j] * inv_rms1 * __half2float(__ushort_as_half(gamma[d0]));
        float nx1 = x1_reg[j] * inv_rms1 * __half2float(__ushort_as_half(gamma[d0 + 1]));
        float cs = __half2float(__ushort_as_half(cos_tab[rope_base + k]));
        float sn = __half2float(__ushort_as_half(sin_tab[rope_base + k]));
        float p0 = nx0 * cs - nx1 * sn;
        float p1 = nx0 * sn + nx1 * cs;
        float s0 = p0 / (1.0f + expf(-p0));
        float s1 = p1 / (1.0f + expf(-p1));
        float u0 = __half2float(__ushort_as_half(u[base + d0]));
        float u1 = __half2float(__ushort_as_half(u[base + d0 + 1]));
        float r0 = __half2float(__ushort_as_half(r[base + d0]));
        float r1 = __half2float(__ushort_as_half(r[base + d0 + 1]));
        float c0 = fminf(fmaxf(s0 * u0 + r0, -25.0f), 25.0f);
        float c1 = fminf(fmaxf(s1 * u1 + r1, -25.0f), 25.0f);
        c0_reg[j] = c0;
        c1_reg[j] = c1;
        local_ss2 += c0 * c0 + c1 * c1;
    }

    ssum[tx] = local_ss2;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) ssum[tx] += ssum[tx + stride];
        __syncthreads();
    }
    float inv_rms2 = rsqrtf(ssum[0] / (float)d_val + 1.0e-6f);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256;
        int d0 = k * 2;
        y[base + d0] = __half_as_ushort(__float2half(c0_reg[j] * inv_rms2));
        y[base + d0 + 1] = __half_as_ushort(__float2half(c1_reg[j] * inv_rms2));
    }
}
"#;

fn build_inputs(m: usize, d: usize, seq: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = m * d;
    let mut x = vec![0.0f32; total];
    let mut u = vec![0.0f32; total];
    let mut r = vec![0.0f32; total];
    for t in 0..m {
        let base = t * d;
        let row_scale = if t % 64 == 0 {
            1.0e-4f32
        } else if t % 97 == 0 {
            10.0f32
        } else {
            1.0f32
        };
        for j in 0..d {
            let idx = (base + j) as u32;
            x[base + j] = (((idx.wrapping_mul(2654435761) >> 24) as i32 - 128) as f32) * 0.02 * row_scale;
            u[base + j] = (((idx.wrapping_mul(2246822519) >> 24) as i32 - 128) as f32) * 0.02;
            r[base + j] = (((idx.wrapping_mul(3266489917) >> 24) as i32 - 128) as f32) * 0.015;
        }
    }
    let mut gamma = vec![0.0f32; d];
    for j in 0..d {
        gamma[j] = 0.75 + (((j as u32).wrapping_mul(17) & 63) as f32) * 0.01;
    }
    let half_d = d / 2;
    let mut cos_tab = vec![0.0f32; seq * half_d];
    let mut sin_tab = vec![0.0f32; seq * half_d];
    let mut inv_freq = vec![0.0f64; half_d];
    for k in 0..half_d {
        inv_freq[k] = 10000.0f64.powf(-(2.0 * k as f64) / (d as f64));
    }
    for pos in 0..seq {
        let row = pos * half_d;
        let pf = pos as f64;
        for k in 0..half_d {
            let ang = pf * inv_freq[k];
            cos_tab[row + k] = ang.cos() as f32;
            sin_tab[row + k] = ang.sin() as f32;
        }
    }
    (x, u, r, gamma, cos_tab, sin_tab)
}

fn to_f16_bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f16::from_f32(x).to_bits()).collect()
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();

    // 1. Mesure compilation a froid NVRTC + chargement PTX
    let t_cold = Instant::now();
    let mut inc_paths = vec![
        "/usr/include".to_string(),
        "/home/odin/.venvs/lab02_gpu/lib/python3.14/site-packages/nvidia/cu13/include".to_string(),
        "/home/odin/ComfyUI/venv/lib/python3.14/site-packages/nvidia/cu13/include".to_string(),
        "/usr/local/cuda/include".to_string(),
    ];
    if let Ok(extra) = std::env::var("CUDA_INCLUDE_DIR") {
        if !extra.is_empty() {
            inc_paths.insert(0, extra);
        }
    }
    let opts = CompileOptions {
        arch: Some("sm_86"),
        include_paths: inc_paths,
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let f_f32 = module.load_function("ex01_fused_f32").expect("load f32");
    let f_f16 = module.load_function("ex01_fused_f16").expect("load f16");
    let cold_compile_s = t_cold.elapsed().as_secs_f64();

    let (x, u, r, gamma, cos_tab, sin_tab) = build_inputs(M, D, SEQ);
    let mut d_x = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_u = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_r = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_g = stream.alloc_zeros::<f32>(D).unwrap();
    let mut d_c = stream.alloc_zeros::<f32>(SEQ * (D / 2)).unwrap();
    let mut d_s = stream.alloc_zeros::<f32>(SEQ * (D / 2)).unwrap();
    let mut d_y = stream.alloc_zeros::<f32>(M * D).unwrap();

    stream.memcpy_htod(&x, &mut d_x).unwrap();
    stream.memcpy_htod(&u, &mut d_u).unwrap();
    stream.memcpy_htod(&r, &mut d_r).unwrap();
    stream.memcpy_htod(&gamma, &mut d_g).unwrap();
    stream.memcpy_htod(&cos_tab, &mut d_c).unwrap();
    stream.memcpy_htod(&sin_tab, &mut d_s).unwrap();

    let seq_i32 = SEQ as i32;
    let d_i32 = D as i32;
    let cfg = LaunchConfig {
        grid_dim: (M as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    // Warmup
    for _ in 0..3 {
        unsafe {
            stream
                .launch_builder(&f_f32)
                .arg(&d_x)
                .arg(&d_u)
                .arg(&d_r)
                .arg(&d_g)
                .arg(&d_c)
                .arg(&d_s)
                .arg(&mut d_y)
                .arg(&seq_i32)
                .arg(&d_i32)
                .launch(cfg)
                .unwrap();
        }
    }
    stream.synchronize().unwrap();

    // Warm kernel timing (CUDA Events sur ITERS iterations)
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for _ in 0..ITERS {
        unsafe {
            stream
                .launch_builder(&f_f32)
                .arg(&d_x)
                .arg(&d_u)
                .arg(&d_r)
                .arg(&d_g)
                .arg(&d_c)
                .arg(&d_s)
                .arg(&mut d_y)
                .arg(&seq_i32)
                .arg(&d_i32)
                .launch(cfg)
                .unwrap();
        }
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    ev_e.synchronize().unwrap();
    let warm_kernel_ms = (ev_s.elapsed_ms(&ev_e).unwrap() as f64) / (ITERS as f64);

    // E2E (H2D + kernel + D2H)
    stream.synchronize().unwrap();
    let t_e2e = Instant::now();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    stream.memcpy_htod(&u, &mut d_u).unwrap();
    stream.memcpy_htod(&r, &mut d_r).unwrap();
    stream.memcpy_htod(&gamma, &mut d_g).unwrap();
    stream.memcpy_htod(&cos_tab, &mut d_c).unwrap();
    stream.memcpy_htod(&sin_tab, &mut d_s).unwrap();
    unsafe {
        stream
            .launch_builder(&f_f32)
            .arg(&d_x)
            .arg(&d_u)
            .arg(&d_r)
            .arg(&d_g)
            .arg(&d_c)
            .arg(&d_s)
            .arg(&mut d_y)
            .arg(&seq_i32)
            .arg(&d_i32)
            .launch(cfg)
            .unwrap();
    }
    let y = stream.clone_dtoh(&d_y).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &y {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes_eff = (4.0 * (M as f64) * (D as f64) + (D as f64) + 2.0 * (SEQ as f64) * ((D / 2) as f64)) * 4.0;
    let gbs = bytes_eff / (warm_kernel_ms * 1.0e6);
    let vram_mb = (4 * M * D + D + 2 * SEQ * (D / 2)) as f64 * 4.0 / (1024.0 * 1024.0);

    // Sonde FP16
    let x16 = to_f16_bits(&x);
    let u16 = to_f16_bits(&u);
    let r16 = to_f16_bits(&r);
    let g16 = to_f16_bits(&gamma);
    let c16 = to_f16_bits(&cos_tab);
    let s16 = to_f16_bits(&sin_tab);
    let d_x16 = stream.clone_htod(&x16).unwrap();
    let d_u16 = stream.clone_htod(&u16).unwrap();
    let d_r16 = stream.clone_htod(&r16).unwrap();
    let d_g16 = stream.clone_htod(&g16).unwrap();
    let d_c16 = stream.clone_htod(&c16).unwrap();
    let d_s16 = stream.clone_htod(&s16).unwrap();
    let mut d_y16 = stream.alloc_zeros::<u16>(M * D).unwrap();
    for _ in 0..3 {
        unsafe {
            stream
                .launch_builder(&f_f16)
                .arg(&d_x16)
                .arg(&d_u16)
                .arg(&d_r16)
                .arg(&d_g16)
                .arg(&d_c16)
                .arg(&d_s16)
                .arg(&mut d_y16)
                .arg(&seq_i32)
                .arg(&d_i32)
                .launch(cfg)
                .unwrap();
        }
    }
    stream.synchronize().unwrap();
    let ev16_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for _ in 0..ITERS {
        unsafe {
            stream
                .launch_builder(&f_f16)
                .arg(&d_x16)
                .arg(&d_u16)
                .arg(&d_r16)
                .arg(&d_g16)
                .arg(&d_c16)
                .arg(&d_s16)
                .arg(&mut d_y16)
                .arg(&seq_i32)
                .arg(&d_i32)
                .launch(cfg)
                .unwrap();
        }
    }
    let ev16_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    ev16_e.synchronize().unwrap();
    let fp16_ms = (ev16_s.elapsed_ms(&ev16_e).unwrap() as f64) / (ITERS as f64);
    let y16_bits = stream.clone_dtoh(&d_y16).unwrap();
    let fp16_l2 = y16_bits.iter().map(|&b| (f16::from_bits(b).to_f32() as f64).powi(2)).sum::<f64>().sqrt();
    let fp16_gbs = ((4.0 * (M as f64) * (D as f64) + (D as f64) + 2.0 * (SEQ as f64) * ((D / 2) as f64)) * 2.0) / (fp16_ms * 1.0e6);
    drop((d_x16, d_u16, d_r16, d_g16, d_c16, d_s16, d_y16));

    // Sonde dimensions impaires (8193 x 4097)
    let (ox, ou, or_, og, oc, os_) = build_inputs(ODD_M, ODD_D, ODD_SEQ);
    let d_ox = stream.clone_htod(&ox).unwrap();
    let d_ou = stream.clone_htod(&ou).unwrap();
    let d_or = stream.clone_htod(&or_).unwrap();
    let d_og = stream.clone_htod(&og).unwrap();
    let d_oc = stream.clone_htod(&oc).unwrap();
    let d_os = stream.clone_htod(&os_).unwrap();
    let mut d_oy = stream.alloc_zeros::<f32>(ODD_M * ODD_D).unwrap();
    let oseq_i32 = ODD_SEQ as i32;
    let od_i32 = ODD_D as i32;
    let ocfg = LaunchConfig {
        grid_dim: (ODD_M as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    for _ in 0..3 {
        unsafe {
            stream
                .launch_builder(&f_f32)
                .arg(&d_ox)
                .arg(&d_ou)
                .arg(&d_or)
                .arg(&d_og)
                .arg(&d_oc)
                .arg(&d_os)
                .arg(&mut d_oy)
                .arg(&oseq_i32)
                .arg(&od_i32)
                .launch(ocfg)
                .unwrap();
        }
    }
    stream.synchronize().unwrap();
    let evo_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for _ in 0..ITERS {
        unsafe {
            stream
                .launch_builder(&f_f32)
                .arg(&d_ox)
                .arg(&d_ou)
                .arg(&d_or)
                .arg(&d_og)
                .arg(&d_oc)
                .arg(&d_os)
                .arg(&mut d_oy)
                .arg(&oseq_i32)
                .arg(&od_i32)
                .launch(ocfg)
                .unwrap();
        }
    }
    let evo_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    evo_e.synchronize().unwrap();
    let odd_ms = (evo_s.elapsed_ms(&evo_e).unwrap() as f64) / (ITERS as f64);
    let yodd = stream.clone_dtoh(&d_oy).unwrap();
    let odd_l2 = yodd.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();

    println!(
        "EXTRA|cold_compile_s={:.4}|fp16_ms={:.4}|fp16_gbs={:.2}|fp16_l2={:.4}|odd_ms={:.4}|odd_l2={:.4}",
        cold_compile_s, fp16_ms, fp16_gbs, fp16_l2, odd_ms, odd_l2
    );
    println!(
        "RESULT|exercise=ex01_fusion_inductor|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}:{:.4}",
        warm_kernel_ms,
        e2e_ms,
        vram_mb,
        gbs,
        l2,
        sum,
        y[0],
        y[64 * D + 1],
        y[97 * D + 2048],
        y[(M - 1) * D + D - 1],
        odd_l2
    );
}
