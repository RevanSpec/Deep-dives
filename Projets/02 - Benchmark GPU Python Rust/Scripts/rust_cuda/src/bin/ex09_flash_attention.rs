use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const BH: usize = 16;
const T: usize = 2048;
const D: usize = 64;

const KERNEL_SRC: &str = r#"
// Online-Softmax FlashAttention causale en SRAM (8 warps x 4 lignes Q = 32 lignes Q par bloc -> 4x moins de lectures K/V)
extern "C" __global__ void flash_attn_causal_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int seq_len
) {
    __shared__ float sk[32][64];
    __shared__ float sv[32][64];

    int h = blockIdx.y;
    int warp_id = threadIdx.x >> 5;   // 0..7
    int lane = threadIdx.x & 31;      // 0..31 (2 dims/lane -> D = 64)
    int q_base_row = blockIdx.x * 32 + warp_id * 4;
    int head_off = h * seq_len * 64;

    float q0[4], q1[4], o0[4], o1[4], m_i[4], l_i[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base_row + r;
        int qb = head_off + qr * 64;
        q0[r] = (qr < seq_len) ? Q[qb + lane] : 0.0f;
        q1[r] = (qr < seq_len) ? Q[qb + lane + 32] : 0.0f;
        o0[r] = 0.0f;
        o1[r] = 0.0f;
        m_i[r] = -1.0e30f;
        l_i[r] = 0.0f;
    }

    int max_q_in_block = blockIdx.x * 32 + 31;
    if (max_q_in_block >= seq_len) max_q_in_block = seq_len - 1;
    int num_kv_tiles = (max_q_in_block + 32) / 32;

    for (int tile = 0; tile < num_kv_tiles; ++tile) {
        int j0 = tile * 32;
        for (int idx = threadIdx.x; idx < 2048; idx += 256) {
            int r = idx >> 6;
            int d = idx & 63;
            int gj = j0 + r;
            int off = head_off + gj * 64 + d;
            sk[r][d] = (gj < seq_len) ? K[off] : 0.0f;
            sv[r][d] = (gj < seq_len) ? V[off] : 0.0f;
        }
        __syncthreads();

        int max_w_row = q_base_row + 3;
        int j_lim = max_w_row - j0 + 1;
        if (j_lim > 32) j_lim = 32;

        for (int kc = 0; kc < j_lim; ++kc) {
            int gj = j0 + kc;
            float k0 = sk[kc][lane];
            float k1 = sk[kc][lane + 32];
            float v0 = sv[kc][lane];
            float v1 = sv[kc][lane + 32];

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int qr = q_base_row + r;
                if (gj <= qr && qr < seq_len) {
                    float dot = q0[r] * k0 + q1[r] * k1;
                    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    float score = dot * 0.125f;
                    float m_new = fmaxf(m_i[r], score);
                    float alpha = expf(m_i[r] - m_new);
                    float p = expf(score - m_new);
                    l_i[r] = l_i[r] * alpha + p;
                    o0[r] = o0[r] * alpha + p * v0;
                    o1[r] = o1[r] * alpha + p * v1;
                    m_i[r] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base_row + r;
        if (qr < seq_len) {
            float inv_l = 1.0f / l_i[r];
            int ob = head_off + qr * 64;
            O[ob + lane] = o0[r] * inv_l;
            O[ob + lane + 32] = o1[r] * inv_l;
        }
    }
}
"#;

fn build_qkv() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = BH * T * D;
    let mut q = vec![0.0f32; total];
    let mut k = vec![0.0f32; total];
    let mut v = vec![0.0f32; total];
    for h in 0..BH {
        for t in 0..T {
            let outlier = t % 127 == 0;
            let base = (h * T + t) * D;
            for d in 0..D {
                let idx = (base + d) as u32;
                let mut qv = ((idx.wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.015;
                let mut kv = ((idx.wrapping_mul(2246822519) >> 24) as i32 - 128) as f32 * 0.015;
                let vv = ((idx.wrapping_mul(3266489917) >> 24) as i32 - 128) as f32 * 0.015;
                if outlier && d < 8 {
                    qv *= 4.0;
                    kv *= 4.0;
                }
                q[base + d] = qv;
                k[base + d] = kv;
                v[base + d] = vv;
            }
        }
    }
    (q, k, v)
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let func = module.load_function("flash_attn_causal_f32").expect("load func");

    let (q, k, v) = build_qkv();
    let total = BH * T * D;
    let mut d_q = stream.alloc_zeros::<f32>(total).unwrap();
    let mut d_k = stream.alloc_zeros::<f32>(total).unwrap();
    let mut d_v = stream.alloc_zeros::<f32>(total).unwrap();
    let mut d_o = stream.alloc_zeros::<f32>(total).unwrap();

    let seq_i32 = T as i32;
    let cfg = LaunchConfig {
        grid_dim: ((T as u32) / 32, BH as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    // Chauffe
    stream.memcpy_htod(&q, &mut d_q).unwrap();
    stream.memcpy_htod(&k, &mut d_k).unwrap();
    stream.memcpy_htod(&v, &mut d_v).unwrap();
    unsafe {
        stream.launch_builder(&func).arg(&d_q).arg(&d_k).arg(&d_v).arg(&mut d_o).arg(&seq_i32).launch(cfg).unwrap();
    }
    stream.synchronize().unwrap();

    // Mesure E2E + Kernel
    let t_e2e = Instant::now();
    stream.memcpy_htod(&q, &mut d_q).unwrap();
    stream.memcpy_htod(&k, &mut d_k).unwrap();
    stream.memcpy_htod(&v, &mut d_v).unwrap();
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    unsafe {
        stream.launch_builder(&func).arg(&d_q).arg(&d_k).arg(&d_v).arg(&mut d_o).arg(&seq_i32).launch(cfg).unwrap();
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let out = stream.clone_dtoh(&d_o).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &x in &out {
        let xf = x as f64;
        sum += xf;
        sum_sq += xf * xf;
    }
    let l2 = sum_sq.sqrt();
    let flops = 2.0 * (BH as f64) * (T as f64) * (T as f64) * (D as f64);
    let tflops = flops / (kernel_ms * 1.0e9);
    let vram_mb = (total * 4 * 4) as f64 / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex09_flash_attention|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=TFLOP/s|metric_val={:.4}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms,
        e2e_ms,
        vram_mb,
        tflops,
        l2,
        sum,
        out[0],
        out[1024 * D + 31],
        out[((BH - 1) * T + (T - 1)) * D + (D - 1)]
    );
}
