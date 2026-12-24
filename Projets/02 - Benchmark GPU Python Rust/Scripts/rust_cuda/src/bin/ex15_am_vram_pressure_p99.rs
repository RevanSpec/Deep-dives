use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const RESIDENT_FLOATS: usize = 2048 * 262_144; // 2.0 GiB resident
const RING: usize = 12;
const STEPS: usize = 120;
const SIZES_MB: [usize; 8] = [8, 32, 96, 16, 128, 24, 64, 48];
const CHK_N: usize = 65_536;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void fill_churn(
    float* __restrict__ buf,
    const float* __restrict__ resident,
    int n,
    unsigned int seed
) {
    float rv = resident[0];
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        unsigned int u = (unsigned int)i;
        buf[i] = (float)(((u * 2654435761u) ^ seed) >> 24) * 0.001f + rv;
    }
}
"#;

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let func = module.load_function("fill_churn").expect("load func");

    // 2.0 GiB resident en VRAM
    let mut d_resident = unsafe { stream.alloc::<f32>(RESIDENT_FLOATS).expect("2 GiB resident alloc") };
    stream.memcpy_htod(&[0.25f32], &mut d_resident.slice_mut(0..1)).unwrap();

    let cfg = LaunchConfig { grid_dim: (256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    // Chauffe pool cuMemAllocAsync
    {
        let mut tmp = unsafe { stream.alloc::<f32>(16 * 262_144).unwrap() };
        let n_i = (16 * 262_144) as i32;
        let z = 0u32;
        unsafe {
            stream.launch_builder(&func).arg(&mut tmp).arg(&d_resident).arg(&n_i).arg(&z).launch(cfg).unwrap();
        }
        stream.synchronize().unwrap();
    }

    let mut ring: Vec<Option<CudaSlice<f32>>> = (0..RING).map(|_| None).collect();
    let mut lats = Vec::with_capacity(STEPS);
    let mut cur_bytes: usize = RESIDENT_FLOATS * 4;
    let mut peak_bytes: usize = cur_bytes;
    let mut ring_bytes = [0usize; RING];

    let t_total = Instant::now();
    for s in 0..STEPS {
        let ts = Instant::now();
        let slot = s % RING;
        if ring[slot].is_some() {
            cur_bytes -= ring_bytes[slot];
            ring[slot] = None; // free async
            ring_bytes[slot] = 0;
        }
        let sz_mb = SIZES_MB[(s * 5 + 3) % 8];
        let n_elems = sz_mb * 262_144;
        let mut buf = unsafe { stream.alloc::<f32>(n_elems).expect("alloc churn") };
        cur_bytes += n_elems * 4;
        ring_bytes[slot] = n_elems * 4;
        if cur_bytes > peak_bytes {
            peak_bytes = cur_bytes;
        }
        let n_i32 = n_elems as i32;
        let seed = (s as u32).wrapping_mul(2246822519);
        unsafe {
            stream.launch_builder(&func).arg(&mut buf).arg(&d_resident).arg(&n_i32).arg(&seed).launch(cfg).unwrap();
        }
        stream.synchronize().unwrap();
        ring[slot] = Some(buf);
        lats.push(ts.elapsed().as_secs_f64() * 1000.0);
    }
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let last_buf = ring[(STEPS - 1) % RING].as_ref().unwrap();
    let sample = stream.clone_dtoh(&last_buf.slice(0..CHK_N)).unwrap();
    let e2e_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &sample {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();

    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = lats[STEPS / 2];
    let p99 = lats[(STEPS * 99) / 100];
    let max_l = *lats.last().unwrap();
    let ops_s = (STEPS as f64) * 1000.0 / total_ms;
    let vram_mb = peak_bytes as f64 / (1024.0 * 1024.0);

    println!("EXTRA|p50_ms={:.3}|p99_ms={:.3}|max_ms={:.3}", p50, p99, max_l);
    println!(
        "RESULT|exercise=ex15_am_vram_pressure_p99|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=ops/s|metric_val={:.2}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        total_ms, e2e_ms, vram_mb, ops_s, l2, sum, sample[0], sample[CHK_N / 2], sample[CHK_N - 1]
    );
}
