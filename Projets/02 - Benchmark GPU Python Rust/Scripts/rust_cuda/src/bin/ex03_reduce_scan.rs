use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::time::Instant;

const N: usize = 16_777_213; // 2^24 - 3
const BLOCK_ELEMS: usize = 512;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void scan_blocks(
    const unsigned int* __restrict__ inp,
    unsigned int* __restrict__ out,
    unsigned int* __restrict__ block_sums,
    unsigned int n
) {
    __shared__ unsigned int temp[512];
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 512u;
    unsigned int i0 = base + tid;
    unsigned int i1 = base + tid + 256u;

    temp[tid] = (i0 < n) ? inp[i0] : 0u;
    temp[tid + 256u] = (i1 < n) ? inp[i1] : 0u;

    unsigned int offset = 1u;
    for (unsigned int d = 256u; d > 0u; d >>= 1u) {
        __syncthreads();
        if (tid < d) {
            unsigned int ai = offset * (2u * tid + 1u) - 1u;
            unsigned int bi = offset * (2u * tid + 2u) - 1u;
            temp[bi] += temp[ai];
        }
        offset <<= 1u;
    }

    if (tid == 0u) {
        block_sums[blockIdx.x] = temp[511u];
        temp[511u] = 0u;
    }

    for (unsigned int d = 1u; d < 512u; d <<= 1u) {
        offset >>= 1u;
        __syncthreads();
        if (tid < d) {
            unsigned int ai = offset * (2u * tid + 1u) - 1u;
            unsigned int bi = offset * (2u * tid + 2u) - 1u;
            unsigned int t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }

    __syncthreads();
    if (i0 < n) out[i0] = temp[tid];
    if (i1 < n) out[i1] = temp[tid + 256u];
}

extern "C" __global__ void add_offsets(
    const unsigned int* __restrict__ offsets,
    unsigned int* __restrict__ data,
    unsigned int n
) {
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 512u;
    unsigned int i0 = base + tid;
    unsigned int i1 = base + tid + 256u;
    unsigned int off = offsets[blockIdx.x];
    if (i0 < n) data[i0] += off;
    if (i1 < n) data[i1] += off;
}
"#;

fn build_input() -> Vec<u32> {
    let mut inp = vec![0u32; N];
    for i in 0..N {
        inp[i] = ((i as u32).wrapping_mul(2654435761) >> 28) & 15;
    }
    inp
}

fn checksum_scan(out: &[u32], total: u64) -> String {
    let mut h: u64 = 0xCBF29CE484222325;
    for k in 0..4096usize {
        let idx = if k == 0 {
            0
        } else if k == 4095 {
            N - 1
        } else {
            (k * 4099) % N
        };
        h = (h ^ (out[idx] as u64)).wrapping_mul(0x100000001B3);
    }
    format!("exact:{}:{:016x}", total, h)
}

fn main() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.default_stream();
    let opts = CompileOptions {
        arch: Some("sm_86"),
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC");
    let module = ctx.load_module(ptx).expect("module");
    let f_scan = module.load_function("scan_blocks").unwrap();
    let f_add = module.load_function("add_offsets").unwrap();

    let inp = build_input();
    let n_b1 = (N + BLOCK_ELEMS - 1) / BLOCK_ELEMS; // 32_768
    let n_b2 = (n_b1 + BLOCK_ELEMS - 1) / BLOCK_ELEMS; // 64

    let mut d_in = stream.alloc_zeros::<u32>(N).unwrap();
    let mut d_out = stream.alloc_zeros::<u32>(N).unwrap();
    let mut d_s1 = stream.alloc_zeros::<u32>(n_b1).unwrap();
    let mut d_s1_scan = stream.alloc_zeros::<u32>(n_b1).unwrap();
    let mut d_s2 = stream.alloc_zeros::<u32>(n_b2).unwrap();
    let mut d_s2_scan = stream.alloc_zeros::<u32>(n_b2).unwrap();
    let mut d_s3 = stream.alloc_zeros::<u32>(4).unwrap();

    let cfg1 = LaunchConfig { grid_dim: (n_b1 as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg2 = LaunchConfig { grid_dim: (n_b2 as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg3 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let n_u32 = N as u32;
    let b1_u32 = n_b1 as u32;
    let b2_u32 = n_b2 as u32;

    let run_gpu = |d_in: &cudarc::driver::CudaSlice<u32>,
                   d_out: &mut cudarc::driver::CudaSlice<u32>,
                   d_s1: &mut cudarc::driver::CudaSlice<u32>,
                   d_s1_scan: &mut cudarc::driver::CudaSlice<u32>,
                   d_s2: &mut cudarc::driver::CudaSlice<u32>,
                   d_s2_scan: &mut cudarc::driver::CudaSlice<u32>,
                   d_s3: &mut cudarc::driver::CudaSlice<u32>| unsafe {
        stream.launch_builder(&f_scan).arg(d_in).arg(&mut *d_out).arg(&mut *d_s1).arg(&n_u32).launch(cfg1).unwrap();
        stream.launch_builder(&f_scan).arg(&*d_s1).arg(&mut *d_s1_scan).arg(&mut *d_s2).arg(&b1_u32).launch(cfg2).unwrap();
        stream.launch_builder(&f_scan).arg(&*d_s2).arg(&mut *d_s2_scan).arg(&mut *d_s3).arg(&b2_u32).launch(cfg3).unwrap();
        stream.launch_builder(&f_add).arg(&*d_s2_scan).arg(&mut *d_s1_scan).arg(&b1_u32).launch(cfg2).unwrap();
        stream.launch_builder(&f_add).arg(&*d_s1_scan).arg(&mut *d_out).arg(&n_u32).launch(cfg1).unwrap();
    };

    // Chauffe
    stream.memcpy_htod(&inp, &mut d_in).unwrap();
    run_gpu(&d_in, &mut d_out, &mut d_s1, &mut d_s1_scan, &mut d_s2, &mut d_s2_scan, &mut d_s3);
    stream.synchronize().unwrap();

    // Mesure E2E + Kernel
    let t_e2e = Instant::now();
    stream.memcpy_htod(&inp, &mut d_in).unwrap();
    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    run_gpu(&d_in, &mut d_out, &mut d_s1, &mut d_s1_scan, &mut d_s2, &mut d_s2_scan, &mut d_s3);
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let out = stream.clone_dtoh(&d_out).unwrap();
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    ev_e.synchronize().unwrap();
    let kernel_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;

    let total = (out[N - 1] as u64) + (inp[N - 1] as u64);
    let gbs = (8.0 * N as f64) / (kernel_ms * 1.0e6);
    let vram_mb = (N * 8 + n_b1 * 8) as f64 / (1024.0 * 1024.0);
    let chk = checksum_scan(&out, total);
    println!(
        "RESULT|exercise=ex03_reduce_scan|lang=rust_cuda|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum={}",
        kernel_ms, e2e_ms, vram_mb, gbs, chk
    );
}
