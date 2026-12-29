use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::env;
use std::fs;
use std::time::Instant;

const N: usize = 1_048_576;

fn read_vm_hwm_kb() -> u64 {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    if let Ok(v) = tok.parse::<u64>() {
                        return v;
                    }
                }
            }
        }
    }
    0
}

fn read_vm_rss_kb() -> u64 {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    if let Ok(v) = tok.parse::<u64>() {
                        return v;
                    }
                }
            }
        }
    }
    0
}

fn main() {
    let t_start = Instant::now();
    let rss_before_kb = read_vm_rss_kb();
    let hwm_before_kb = read_vm_hwm_kb();

    let args: Vec<String> = env::args().collect();
    let mut ptx_path = String::from("vector_add.ptx");
    let mut iters: usize = 20;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ptx" if i + 1 < args.len() => {
                ptx_path = args[i + 1].clone();
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or(20);
                i += 2;
            }
            _ => i += 1,
        }
    }

    // Prepare host arrays before cuCtxCreate? No: measure pure GPU init + first launch in TTFK
    let mut a_h = vec![0.0f32; N];
    let mut b_h = vec![0.0f32; N];
    for idx in 0..N {
        a_h[idx] = ((idx & 1023) as f32) * 0.25 + 1.0;
        b_h[idx] = ((idx & 511) as f32) * 0.5 - 3.0;
    }

    let t_gpu_start = Instant::now();
    let ctx = CudaContext::new(0).expect("cuCtxCreate");
    let stream = ctx.default_stream();
    let ptx_src = fs::read_to_string(&ptx_path).expect("read ptx");
    let module = ctx.load_module(Ptx::from_src(ptx_src)).expect("load module");
    let func = module.load_function("vector_add").expect("load func");

    let mut d_a = stream.alloc_zeros::<f32>(N).expect("alloc a");
    let mut d_b = stream.alloc_zeros::<f32>(N).expect("alloc b");
    let mut d_c = stream.alloc_zeros::<f32>(N).expect("alloc c");

    stream.memcpy_htod(&a_h, &mut d_a).expect("htod a");
    stream.memcpy_htod(&b_h, &mut d_b).expect("htod b");

    let n_u32 = N as u32;
    let cfg = LaunchConfig {
        grid_dim: ((N as u32) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_a)
            .arg(&d_b)
            .arg(&mut d_c)
            .arg(&n_u32)
            .launch(cfg)
            .expect("launch 1");
    }
    stream.synchronize().expect("sync 1");
    let ttfk_ms = t_gpu_start.elapsed().as_secs_f64() * 1000.0;
    let rss_after_kb = read_vm_rss_kb();
    let hwm_after_kb = read_vm_hwm_kb();

    // Timed compute loop (kernel only)
    let t_comp = Instant::now();
    for _ in 0..iters {
        unsafe {
            stream
                .launch_builder(&func)
                .arg(&d_a)
                .arg(&d_b)
                .arg(&mut d_c)
                .arg(&n_u32)
                .launch(cfg)
                .expect("launch");
        }
    }
    stream.synchronize().expect("sync compute");
    let compute_ms = t_comp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    // Timed E2E (H2D + kernel + D2H)
    let mut c_h = vec![0.0f32; N];
    let t_e2e = Instant::now();
    stream.memcpy_htod(&a_h, &mut d_a).expect("htod a");
    stream.memcpy_htod(&b_h, &mut d_b).expect("htod b");
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&d_a)
            .arg(&d_b)
            .arg(&mut d_c)
            .arg(&n_u32)
            .launch(cfg)
            .expect("launch e2e");
    }
    stream.memcpy_dtoh(&d_c, &mut c_h).expect("dtoh c");
    stream.synchronize().expect("sync e2e");
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

    // Bit-exact CPU validation
    let mut mismatches = 0usize;
    let mut hash: u64 = 0xCBF29CE484222325;
    for idx in 0..N {
        let expected = a_h[idx] + b_h[idx];
        let bits = c_h[idx].to_bits();
        if bits != expected.to_bits() {
            mismatches += 1;
        }
        hash = (hash ^ (bits as u64)).wrapping_mul(0x100000001B3);
    }
    let wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let hwm_final_kb = read_vm_hwm_kb();
    let vram_mb = (3 * N * 4) as f64 / (1024.0 * 1024.0);

    println!(
        "EXTRA|ttfk_ms={:.4}|rss_before_mb={:.2}|hwm_before_mb={:.2}|rss_after_mb={:.2}|hwm_after_mb={:.2}|hwm_final_mb={:.2}|mismatches={}|wall_internal_ms={:.4}",
        ttfk_ms,
        rss_before_kb as f64 / 1024.0,
        hwm_before_kb as f64 / 1024.0,
        rss_after_kb as f64 / 1024.0,
        hwm_after_kb as f64 / 1024.0,
        hwm_final_kb as f64 / 1024.0,
        mismatches,
        wall_ms
    );
    println!(
        "RESULT|exercise=j1_vector_add|lang=rust_cuda_ptx|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=ttfk_ms|metric_val={:.4}|checksum=fnv:{:016x}",
        compute_ms, e2e_ms, vram_mb, ttfk_ms, hash
    );
    assert_eq!(mismatches, 0, "Bit-exact mismatch!");
}
