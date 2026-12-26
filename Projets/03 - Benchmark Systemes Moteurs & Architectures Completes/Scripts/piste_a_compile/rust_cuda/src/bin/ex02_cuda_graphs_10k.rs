use cudarc::driver::{sys, CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use std::env;
use std::time::Instant;

const N: usize = 4096;
const STEPS: usize = 10_000;
const DYN_SCALE: f32 = 1.00005;

const KERNEL_SRC: &str = r#"
extern "C" __global__ void micro_step(
    const float* __restrict__ y_in,
    const float* __restrict__ x,
    float* __restrict__ y_out,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ gamma,
    const float* __restrict__ scale_ptr,
    int step_k,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sc = scale_ptr[0];
        float a = alpha[step_k];
        float b = beta[step_k];
        float g = gamma[step_k];
        y_out[i] = sc * (a * y_in[i] + b * x[i] + g);
    }
}
"#;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = "cugraph".to_string();
    let mut replays: usize = 5;
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--mode" if idx + 1 < args.len() => {
                mode = args[idx + 1].clone();
                idx += 2;
            }
            "--replays" if idx + 1 < args.len() => {
                replays = args[idx + 1].parse().unwrap_or(5);
                idx += 2;
            }
            _ => idx += 1,
        }
    }

    let ctx = CudaContext::new(0).expect("CUDA init");
    // Un seul stream : desactive le tracking d'events inter-streams pour permettre la capture CUDA Graph
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream().expect("new stream");

    let t_cold = Instant::now();
    let opts = CompileOptions { arch: Some("sm_86"), ..Default::default() };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC compile");
    let module = ctx.load_module(ptx).expect("load module");
    let func = module.load_function("micro_step").expect("load func");
    let cold_compile_s = t_cold.elapsed().as_secs_f64();

    let mut x_h = vec![0.0f32; N];
    let mut y0_h = vec![0.0f32; N];
    for i in 0..N {
        x_h[i] = 0.5 + ((i & 31) as f32) * 0.01;
        y0_h[i] = 1.0 - ((i % 17) as f32) * 0.02;
    }
    let mut a_h = vec![0.0f32; STEPS];
    let mut b_h = vec![0.0f32; STEPS];
    let mut g_h = vec![0.0f32; STEPS];
    for k in 0..STEPS {
        a_h[k] = 0.9990 + ((k % 7) as f32) * 0.0001;
        b_h[k] = 0.0005 + ((k % 11) as f32) * 0.00005;
        g_h[k] = 0.0002 * (1.0 - 2.0 * ((k % 2) as f32));
    }

    let d_x = stream.clone_htod(&x_h).unwrap();
    let d_y0 = stream.clone_htod(&y0_h).unwrap();
    let mut d_ya = stream.clone_htod(&y0_h).unwrap();
    let mut d_yb = stream.alloc_zeros::<f32>(N).unwrap();
    let d_a = stream.clone_htod(&a_h).unwrap();
    let d_b = stream.clone_htod(&b_h).unwrap();
    let d_g = stream.clone_htod(&g_h).unwrap();
    let mut d_sc = stream.clone_htod(&[1.0f32]).unwrap();

    let n_i32 = N as i32;
    let cfg = LaunchConfig {
        grid_dim: ((N as u32) / 256, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    // Warmup court
    for k in 0..16i32 {
        unsafe {
            if (k & 1) == 0 {
                stream.launch_builder(&func).arg(&d_ya).arg(&d_x).arg(&mut d_yb).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
            } else {
                stream.launch_builder(&func).arg(&d_yb).arg(&d_x).arg(&mut d_ya).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
            }
        }
    }
    stream.synchronize().unwrap();

    let capture_ms: f64;
    let replay_ms: f64;
    let y_static: Vec<f32>;
    let y_dyn: Vec<f32>;

    if mode == "cugraph" {
        let t_cap = Instant::now();
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        for k in 0..(STEPS as i32) {
            unsafe {
                if (k & 1) == 0 {
                    stream.launch_builder(&func).arg(&d_ya).arg(&d_x).arg(&mut d_yb).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
                } else {
                    stream.launch_builder(&func).arg(&d_yb).arg(&d_x).arg(&mut d_ya).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
                }
            }
        }
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().expect("empty graph");
        graph.upload().unwrap();
        stream.synchronize().unwrap();
        capture_ms = t_cap.elapsed().as_secs_f64() * 1000.0;

        // Warmup replay
        stream.memcpy_dtod(&d_y0, &mut d_ya).unwrap();
        graph.launch().unwrap();
        stream.synchronize().unwrap();

        let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        for _ in 0..replays {
            stream.memcpy_dtod(&d_y0, &mut d_ya).unwrap();
            graph.launch().unwrap();
        }
        let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        ev_e.synchronize().unwrap();
        replay_ms = (ev_s.elapsed_ms(&ev_e).unwrap() as f64) / (replays as f64);
        y_static = stream.clone_dtoh(&d_ya).unwrap();

        // Mise a jour dynamique VRAM sans recapture
        stream.memcpy_htod(&[DYN_SCALE], &mut d_sc).unwrap();
        stream.memcpy_dtod(&d_y0, &mut d_ya).unwrap();
        graph.launch().unwrap();
        stream.synchronize().unwrap();
        y_dyn = stream.clone_dtoh(&d_ya).unwrap();
    } else {
        // Direct launch (10 000 soumissions CPU)
        capture_ms = 0.0;
        stream.memcpy_dtod(&d_y0, &mut d_ya).unwrap();
        for k in 0..(STEPS as i32) {
            unsafe {
                if (k & 1) == 0 {
                    stream.launch_builder(&func).arg(&d_ya).arg(&d_x).arg(&mut d_yb).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
                } else {
                    stream.launch_builder(&func).arg(&d_yb).arg(&d_x).arg(&mut d_ya).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
                }
            }
        }
        stream.synchronize().unwrap();

        let t0 = Instant::now();
        for _ in 0..replays {
            stream.memcpy_dtod(&d_y0, &mut d_ya).unwrap();
            for k in 0..(STEPS as i32) {
                unsafe {
                    if (k & 1) == 0 {
                        stream.launch_builder(&func).arg(&d_ya).arg(&d_x).arg(&mut d_yb).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
                    } else {
                        stream.launch_builder(&func).arg(&d_yb).arg(&d_x).arg(&mut d_ya).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
                    }
                }
            }
        }
        stream.synchronize().unwrap();
        replay_ms = t0.elapsed().as_secs_f64() * 1000.0 / (replays as f64);
        y_static = stream.clone_dtoh(&d_ya).unwrap();

        stream.memcpy_htod(&[DYN_SCALE], &mut d_sc).unwrap();
        stream.memcpy_dtod(&d_y0, &mut d_ya).unwrap();
        for k in 0..(STEPS as i32) {
            unsafe {
                if (k & 1) == 0 {
                    stream.launch_builder(&func).arg(&d_ya).arg(&d_x).arg(&mut d_yb).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
                } else {
                    stream.launch_builder(&func).arg(&d_yb).arg(&d_x).arg(&mut d_ya).arg(&d_a).arg(&d_b).arg(&d_g).arg(&d_sc).arg(&k).arg(&n_i32).launch(cfg).unwrap();
                }
            }
        }
        stream.synchronize().unwrap();
        y_dyn = stream.clone_dtoh(&d_ya).unwrap();
    }

    let l2: f64 = y_static.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let sum: f64 = y_static.iter().map(|&v| v as f64).sum();
    let dyn_l2: f64 = y_dyn.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let ns_per_node = (replay_ms * 1.0e6) / (STEPS as f64);
    let vram_mb = ((4 * N + 3 * STEPS + 1) * 4) as f64 / (1024.0 * 1024.0);
    let lang = if mode == "cugraph" { "rust_cuda_cugraph" } else { "rust_cuda_direct" };

    println!(
        "EXTRA|ns_per_node={:.2}|capture_ms={:.3}|cold_compile_s={:.4}|dyn_l2={:.4}",
        ns_per_node, capture_ms, cold_compile_s, dyn_l2
    );
    println!(
        "RESULT|exercise=ex02_cuda_graphs_10k|lang={}|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=ns/node|metric_val={:.2}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.4}",
        lang, replay_ms, replay_ms + capture_ms, vram_mb, ns_per_node, l2, sum, y_static[0], y_static[N / 2], y_static[N - 1], dyn_l2
    );
}
