use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const OUT: usize = 11_008;
const IN: usize = 4_096;
const GROUP: usize = 32;
const NB: usize = IN / GROUP; // 128
const WORDS_PER_BLK: usize = 4;
const ITERS: usize = 10;

const KERNEL_SRC: &str = r#"
// GEMV Q4_0 : 8 warps = 8 lignes/bloc (256 threads), x[4096] en SRAM,
// 100% coalesced sur qs (32 threads lisent 32 uint32 consecutifs = 128 octets/transaction) !
extern "C" __global__ void gemv_q4_0(
    const unsigned int* __restrict__ qs,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_rows
) {
    __shared__ float sx[4096];
    for (int i = threadIdx.x; i < 4096; i += 256) {
        sx[i] = x[i];
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_rows) return;

    int word_row_base = row * 512;
    int blk_row_base = row * 128;
    float acc = 0.0f;

    #pragma unroll
    for (int w_idx = lane; w_idx < 512; w_idx += 32) {
        unsigned int w = qs[word_row_base + w_idx];
        float sc = scales[blk_row_base + (w_idx >> 2)];
        int xw = w_idx * 8;
        float b_acc = 0.0f;
        b_acc += ((float)((w) & 0xFu) - 8.0f) * sx[xw + 0];
        b_acc += ((float)((w >> 4) & 0xFu) - 8.0f) * sx[xw + 1];
        b_acc += ((float)((w >> 8) & 0xFu) - 8.0f) * sx[xw + 2];
        b_acc += ((float)((w >> 12) & 0xFu) - 8.0f) * sx[xw + 3];
        b_acc += ((float)((w >> 16) & 0xFu) - 8.0f) * sx[xw + 4];
        b_acc += ((float)((w >> 20) & 0xFu) - 8.0f) * sx[xw + 5];
        b_acc += ((float)((w >> 24) & 0xFu) - 8.0f) * sx[xw + 6];
        b_acc += ((float)((w >> 28) & 0xFu) - 8.0f) * sx[xw + 7];
        acc += b_acc * sc;
    }

    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane == 0) {
        y[row] = acc;
    }
}

extern "C" __global__ void update_x_step(
    const float* __restrict__ x0,
    const float* __restrict__ y,
    float* __restrict__ x,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = x0[i] + 0.001f * y[i];
    }
}
"#;

fn build_q4() -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let n_words = OUT * NB * WORDS_PER_BLK;
    let n_blks = OUT * NB;
    let mut qs = vec![0u32; n_words];
    let mut scales = vec![0.0f32; n_blks];
    let mut x0 = vec![0.0f32; IN];

    for w in 0..n_words {
        qs[w] = (w as u32).wrapping_mul(2654435761) ^ 0xA5A5_5A5A;
    }
    for b in 0..n_blks {
        scales[b] = 0.005 + ((b as u32).wrapping_mul(2246822519) >> 24) as f32 * 0.0001;
    }
    for c in 0..IN {
        x0[c] = (((c as u32).wrapping_mul(3266489917) >> 24) as i32 - 128) as f32 * 0.01;
    }
    (qs, scales, x0)
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let f_gemv = module.load_function("gemv_q4_0").expect("load gemv");
    let f_upd = module.load_function("update_x_step").expect("load upd");

    let (qs, scales, x0) = build_q4();
    let mut d_qs = stream.alloc_zeros::<u32>(qs.len()).unwrap();
    let mut d_sc = stream.alloc_zeros::<f32>(scales.len()).unwrap();
    let mut d_x0 = stream.alloc_zeros::<f32>(IN).unwrap();
    let mut d_x = stream.alloc_zeros::<f32>(IN).unwrap();
    let mut d_y = stream.alloc_zeros::<f32>(OUT).unwrap();

    let out_i32 = OUT as i32;
    let in_i32 = IN as i32;
    let cfg_gemv = LaunchConfig {
        grid_dim: (((OUT as u32) + 7) / 8, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let cfg_upd = LaunchConfig {
        grid_dim: ((IN as u32) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    // Chauffe
    stream.memcpy_htod(&qs, &mut d_qs).unwrap();
    stream.memcpy_htod(&scales, &mut d_sc).unwrap();
    stream.memcpy_htod(&x0, &mut d_x0).unwrap();
    stream.memcpy_htod(&x0, &mut d_x).unwrap();
    unsafe {
        stream.launch_builder(&f_gemv).arg(&d_qs).arg(&d_sc).arg(&d_x).arg(&mut d_y).arg(&out_i32).launch(cfg_gemv).unwrap();
        stream.launch_builder(&f_upd).arg(&d_x0).arg(&d_y).arg(&mut d_x).arg(&in_i32).launch(cfg_upd).unwrap();
    }
    stream.synchronize().unwrap();

    // Mesure E2E + Kernel (10 couches enchainees)
    let t_e2e = Instant::now();
    stream.memcpy_htod(&qs, &mut d_qs).unwrap();
    stream.memcpy_htod(&scales, &mut d_sc).unwrap();
    stream.memcpy_htod(&x0, &mut d_x0).unwrap();
    stream.memcpy_htod(&x0, &mut d_x).unwrap();
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for _ in 0..ITERS {
        unsafe {
            stream.launch_builder(&f_gemv).arg(&d_qs).arg(&d_sc).arg(&d_x).arg(&mut d_y).arg(&out_i32).launch(cfg_gemv).unwrap();
            stream.launch_builder(&f_upd).arg(&d_x0).arg(&d_y).arg(&mut d_x).arg(&in_i32).launch(cfg_upd).unwrap();
        }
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
    let bytes = (ITERS as f64) * ((OUT * IN / 2 + OUT * NB * 4) as f64);
    let gbs = bytes / (kernel_ms * 1.0e6);
    let eff_fp32_gbs = ((ITERS as f64) * (OUT * IN * 4) as f64) / (kernel_ms * 1.0e6);
    let vram_mb = (qs.len() * 4 + scales.len() * 4 + (2 * IN + OUT) * 4) as f64 / (1024.0 * 1024.0);

    println!("EXTRA|effective_fp32_gbs={:.2}", eff_fp32_gbs);
    println!(
        "RESULT|exercise=ex11_gemv_int4_q4|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, gbs, l2, sum, y[0], y[OUT / 2], y[OUT - 1]
    );
}
