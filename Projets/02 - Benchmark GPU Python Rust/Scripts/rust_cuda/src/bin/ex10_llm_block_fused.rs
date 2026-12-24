use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const BATCH: usize = 4;
const SEQ: usize = 2048;
const M: usize = BATCH * SEQ; // 8192
const D: usize = 4096;
const HALF_D: usize = D / 2;

const KERNEL_SRC: &str = r#"
// 1 passe fusionnee : RMSNorm + RoPE + SwiGLU (1 bloc de 256 threads par token de dim 4096 -> 8 paires/thread en registres)
extern "C" __global__ void llm_block_fused(
    const float* __restrict__ x,
    const float* __restrict__ u,
    const float* __restrict__ gamma,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ y,
    int seq_len
) {
    __shared__ float ssum[256];
    int t = blockIdx.x;
    int tx = threadIdx.x;
    int base = t * 4096;

    float x0_reg[8];
    float x1_reg[8];
    float local_ss = 0.0f;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256; // 0..2047
        int d0 = k * 2;
        float v0 = x[base + d0];
        float v1 = x[base + d0 + 1];
        x0_reg[j] = v0;
        x1_reg[j] = v1;
        local_ss += v0 * v0 + v1 * v1;
    }

    ssum[tx] = local_ss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) {
            ssum[tx] += ssum[tx + stride];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(ssum[0] * (1.0f / 4096.0f) + 1.0e-6f);

    int pos = t % seq_len;
    int rope_base = pos * 2048;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256;
        int d0 = k * 2;
        float nx0 = x0_reg[j] * inv_rms * gamma[d0];
        float nx1 = x1_reg[j] * inv_rms * gamma[d0 + 1];
        float cs = cos_tab[rope_base + k];
        float sn = sin_tab[rope_base + k];
        float r0 = nx0 * cs - nx1 * sn;
        float r1 = nx0 * sn + nx1 * cs;
        float s0 = r0 / (1.0f + expf(-r0));
        float s1 = r1 / (1.0f + expf(-r1));
        y[base + d0] = s0 * u[base + d0];
        y[base + d0 + 1] = s1 * u[base + d0 + 1];
    }
}
"#;

fn build_inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = M * D;
    let mut x = vec![0.0f32; total];
    let mut u = vec![0.0f32; total];
    for t in 0..M {
        let base = t * D;
        let row_scale = if t % 64 == 0 {
            1.0e-4f32
        } else if t % 97 == 0 {
            10.0f32
        } else {
            1.0f32
        };
        for d in 0..D {
            let idx = (base + d) as u32;
            x[base + d] = ((idx.wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.02 * row_scale;
            u[base + d] = ((idx.wrapping_mul(2246822519) >> 24) as i32 - 128) as f32 * 0.02;
        }
    }
    let mut gamma = vec![0.0f32; D];
    for d in 0..D {
        gamma[d] = 0.75 + (((d as u32).wrapping_mul(17) & 63) as f32) * 0.01;
    }
    let mut cos_tab = vec![0.0f32; SEQ * HALF_D];
    let mut sin_tab = vec![0.0f32; SEQ * HALF_D];
    let mut inv_freq = vec![0.0f64; HALF_D];
    for k in 0..HALF_D {
        inv_freq[k] = 10000.0f64.powf(-(2.0 * k as f64) / (D as f64));
    }
    for pos in 0..SEQ {
        let row = pos * HALF_D;
        let pf = pos as f64;
        for k in 0..HALF_D {
            let ang = pf * inv_freq[k];
            cos_tab[row + k] = ang.cos() as f32;
            sin_tab[row + k] = ang.sin() as f32;
        }
    }
    (x, u, gamma, cos_tab, sin_tab)
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let func = module.load_function("llm_block_fused").expect("load func");

    let (x, u, gamma, cos_tab, sin_tab) = build_inputs();
    let mut d_x = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_u = stream.alloc_zeros::<f32>(M * D).unwrap();
    let mut d_g = stream.alloc_zeros::<f32>(D).unwrap();
    let mut d_c = stream.alloc_zeros::<f32>(SEQ * HALF_D).unwrap();
    let mut d_s = stream.alloc_zeros::<f32>(SEQ * HALF_D).unwrap();
    let mut d_y = stream.alloc_zeros::<f32>(M * D).unwrap();

    let seq_i32 = SEQ as i32;
    let cfg = LaunchConfig {
        grid_dim: (M as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    // Chauffe
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    stream.memcpy_htod(&u, &mut d_u).unwrap();
    stream.memcpy_htod(&gamma, &mut d_g).unwrap();
    stream.memcpy_htod(&cos_tab, &mut d_c).unwrap();
    stream.memcpy_htod(&sin_tab, &mut d_s).unwrap();
    unsafe {
        stream.launch_builder(&func).arg(&d_x).arg(&d_u).arg(&d_g).arg(&d_c).arg(&d_s).arg(&mut d_y).arg(&seq_i32).launch(cfg).unwrap();
    }
    stream.synchronize().unwrap();

    // Mesure E2E + Kernel
    let t_e2e = Instant::now();
    stream.memcpy_htod(&x, &mut d_x).unwrap();
    stream.memcpy_htod(&u, &mut d_u).unwrap();
    stream.memcpy_htod(&gamma, &mut d_g).unwrap();
    stream.memcpy_htod(&cos_tab, &mut d_c).unwrap();
    stream.memcpy_htod(&sin_tab, &mut d_s).unwrap();
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe {
        stream.launch_builder(&func).arg(&d_x).arg(&d_u).arg(&d_g).arg(&d_c).arg(&d_s).arg(&mut d_y).arg(&seq_i32).launch(cfg).unwrap();
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let y = stream.clone_dtoh(&d_y).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &y {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (3.0 * (M as f64) * (D as f64) + 2.0 * (SEQ as f64) * (HALF_D as f64)) * 4.0;
    let gbs = bytes / (kernel_ms * 1.0e6);
    let vram_mb = (3 * M * D + 2 * SEQ * HALF_D + D) as f64 * 4.0 / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex10_llm_block_fused|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}",
        kernel_ms,
        e2e_ms,
        vram_mb,
        gbs,
        l2,
        sum,
        y[0],
        y[64 * D + 1],
        y[97 * D + 2048],
        y[(M - 1) * D + D - 1]
    );
}
