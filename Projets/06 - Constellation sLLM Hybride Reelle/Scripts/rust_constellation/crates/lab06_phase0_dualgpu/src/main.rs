//! Phase 0 — V0.3 : Exécution simultanée Dual-GPU (NVIDIA RTX A1000 CUDA + Intel UHD wgpu)
//! + CPU DDR5 (Rayon) dans un même processus, validation numérique & première mesure de contention
//! DDR5 (CPU <-> iGPU) et TDP/fréquences.

use bytemuck::{Pod, Zeroable};
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use lab06_common::{hash_f32_q4, make_payload, sample_hardware};
use rayon::prelude::*;
use std::env;
use std::fs;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IgpuParams {
    rows: u32,
    cols: u32,
    repeats: u32,
    _pad: u32,
}

const IGPU_WGSL: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    repeats: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= params.rows) { return; }
    let base = r * params.cols;
    var acc: f32 = 0.0;
    for (var rep: u32 = 0u; rep < params.repeats; rep = rep + 1u) {
        var s: f32 = 0.0;
        for (var c: u32 = 0u; c < params.cols; c = c + 1u) {
            s = fma(w[base + c], x[c], s);
        }
        acc = acc + s;
    }
    y[r] = acc / f32(params.repeats);
}
"#;

struct IgpuState {
    adapter_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    out_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    rows: u32,
}

impl IgpuState {
    fn try_init(w_host: &[f32], x_host: &[f32], rows: u32, cols: u32, repeats: u32) -> Result<Self, String> {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
            let adapter = adapters
                .into_iter()
                .find(|a| a.get_info().device_type == wgpu::DeviceType::IntegratedGpu)
                .ok_or_else(|| "Aucun iGPU Vulkan (IntegratedGpu) trouvé".to_string())?;
            let info = adapter.get_info();
            let adapter_name = format!("{} ({:?}, {:?})", info.name, info.device_type, info.backend);

            let mut limits = wgpu::Limits::default();
            let alim = adapter.limits();
            limits.max_buffer_size = alim.max_buffer_size;
            limits.max_storage_buffer_binding_size = alim.max_storage_buffer_binding_size;

            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("lab06_igpu_uhd"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("request_device iGPU failed: {e}"))?;

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("igpu_gemv"),
                source: wgpu::ShaderSource::Wgsl(IGPU_WGSL.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("igpu_gemv_pipe"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });

            let params = IgpuParams { rows, cols, repeats, _pad: 0 };
            let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("w"),
                contents: bytemuck::cast_slice(w_host),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let x_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x"),
                contents: bytemuck::cast_slice(x_host),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let out_bytes = (rows as u64) * 4;
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y_out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y_read"),
                size: out_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let bgl = pipeline.get_bind_group_layout(0);
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: w_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
                ],
            });

            Ok(Self { adapter_name, device, queue, pipeline, bind_group, out_buf, read_buf, rows })
        })
    }

    fn run_once(&self) -> Vec<f32> {
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.rows.div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.out_buf, 0, &self.read_buf, 0, (self.rows as u64) * 4);
        self.queue.submit(Some(enc.finish()));
        let slice = self.read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().expect("map_async iGPU");
        let data = slice.get_mapped_range().unwrap();
        let out: Vec<f32> = bytemuck::cast_slice(&data)[..self.rows as usize].to_vec();
        drop(data);
        self.read_buf.unmap();
        out
    }
}

fn cpu_gemv_ddr5(w: &[f32], x: &[f32], rows: usize, cols: usize, repeats: usize) -> Vec<f32> {
    (0..rows)
        .into_par_iter()
        .map(|r| {
            let row = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for _ in 0..repeats {
                let mut s = 0.0f32;
                for c in 0..cols {
                    s += row[c] * x[c];
                }
                acc += s;
            }
            acc / (repeats as f32)
        })
        .collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let ptx_path = args
        .iter()
        .position(|a| a == "--ptx")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| "../ptx/lab06_phase0.ptx".to_string());

    // Matrix 4096 x 2048 f32 = 32 MiB (> L3 cache 24 MiB -> genuinely stresses DDR5 & VRAM!)
    let rows: usize = 4096;
    let cols: usize = 2048;
    let cpu_repeats: usize = 8;
    let igpu_repeats: u32 = 8;
    let dgpu_repeats: i32 = 64;

    let w_host = Arc::new(make_payload(rows * cols, 0x6001));
    let x_host = Arc::new(make_payload(cols, 0x6002));

    // 1. Init dGPU CUDA (RTX A1000)
    let t0 = Instant::now();
    let cuda_ctx = CudaContext::new(0).expect("cuCtxCreate RTX");
    let stream = cuda_ctx.default_stream();
    let ptx_src = fs::read_to_string(&ptx_path).expect("read ptx");
    let module = cuda_ctx.load_module(Ptx::from_src(ptx_src)).expect("load ptx");
    let func = module.load_function("phase0_gemv_f32").expect("load func");
    let d_w = stream.clone_htod(w_host.as_slice()).expect("htod w");
    let d_x = stream.clone_htod(x_host.as_slice()).expect("htod x");
    let mut d_y = stream.alloc_zeros::<f32>(rows).expect("alloc y");
    let cuda_init_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2. Init iGPU wgpu Vulkan (optional — desktop KF/F CPUs have no iGPU)
    let t1 = Instant::now();
    let igpu_opt = match IgpuState::try_init(&w_host, &x_host, rows as u32, cols as u32, igpu_repeats) {
        Ok(st) => Some(Arc::new(st)),
        Err(err) => {
            eprintln!("[Phase 0 V0.3] No IntegratedGpu detected ({err}); running 2-way CPU + dGPU CUDA validation.");
            None
        }
    };
    let igpu_init_ms = if igpu_opt.is_some() { t1.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

    // Warmups
    let _ = cpu_gemv_ddr5(&w_host, &x_host, rows, cols, 1);
    if let Some(ref igpu) = igpu_opt {
        let _ = igpu.run_once();
    }
    let run_dgpu = |d_y_buf: &mut cudarc::driver::CudaSlice<f32>| -> Vec<f32> {
        let r_i32 = rows as i32;
        let c_i32 = cols as i32;
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            stream
                .launch_builder(&func)
                .arg(&d_w)
                .arg(&d_x)
                .arg(&mut *d_y_buf)
                .arg(&r_i32)
                .arg(&c_i32)
                .arg(&dgpu_repeats)
                .launch(cfg)
                .expect("launch dGPU");
        }
        stream.synchronize().expect("sync dGPU");
        stream.clone_dtoh(d_y_buf).expect("dtoh y")
    };
    let _ = run_dgpu(&mut d_y);

    // 3. Isolated baselines (5 runs each, median)
    let mut cpu_iso = Vec::new();
    let mut y_cpu = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        y_cpu = cpu_gemv_ddr5(&w_host, &x_host, rows, cols, cpu_repeats);
        cpu_iso.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    cpu_iso.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let cpu_iso_ms = cpu_iso[2];

    let (igpu_iso_ms_opt, y_igpu_opt) = if let Some(ref igpu) = igpu_opt {
        let mut igpu_iso = Vec::new();
        let mut y_igpu = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            y_igpu = igpu.run_once();
            igpu_iso.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        igpu_iso.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (Some(igpu_iso[2]), Some(y_igpu))
    } else {
        (None, None)
    };

    let mut dgpu_iso = Vec::new();
    let mut y_dgpu = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        y_dgpu = run_dgpu(&mut d_y);
        dgpu_iso.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    dgpu_iso.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let dgpu_iso_ms = dgpu_iso[2];

    // Check numerical agreement across active processors!
    let max_diff_igpu_opt = y_igpu_opt
        .as_ref()
        .map(|y_i| y_cpu.iter().zip(y_i.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max));
    let max_diff_dgpu = y_cpu.iter().zip(y_dgpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let h_cpu = hash_f32_q4(&y_cpu[..256]);
    let h_igpu_opt = y_igpu_opt.as_ref().map(|y_i| format!("{:016x}", hash_f32_q4(&y_i[..256])));
    let h_dgpu = hash_f32_q4(&y_dgpu[..256]);

    // 4. Simultaneous execution (CPU + dGPU, plus iGPU when present)
    let mut cpu_sim = Vec::new();
    let mut igpu_sim = Vec::new();
    let mut dgpu_sim = Vec::new();
    let mut wall_sim = Vec::new();
    let mut snap_under_load = None;

    for run_idx in 0..5 {
        let n_parties = if igpu_opt.is_some() { 3 } else { 2 };
        let barrier = Arc::new(Barrier::new(n_parties));
        let b1 = barrier.clone();
        let w1 = w_host.clone();
        let x1 = x_host.clone();
        let t_cpu = thread::spawn(move || {
            b1.wait();
            let t = Instant::now();
            let out = cpu_gemv_ddr5(&w1, &x1, rows, cols, cpu_repeats);
            (t.elapsed().as_secs_f64() * 1000.0, out[0])
        });

        let t_igpu = igpu_opt.as_ref().map(|ig| {
            let b2 = barrier.clone();
            let ig2 = ig.clone();
            thread::spawn(move || {
                b2.wait();
                let t = Instant::now();
                let out = ig2.run_once();
                (t.elapsed().as_secs_f64() * 1000.0, out[0])
            })
        });

        barrier.wait();
        let t_wall = Instant::now();
        let td0 = Instant::now();
        let _yd = run_dgpu(&mut d_y);
        let d_ms = td0.elapsed().as_secs_f64() * 1000.0;
        if run_idx == 2 {
            snap_under_load = Some(sample_hardware());
        }
        let (c_ms, _) = t_cpu.join().unwrap();
        if let Some(ti) = t_igpu {
            let (i_ms, _) = ti.join().unwrap();
            igpu_sim.push(i_ms);
        }
        let w_ms = t_wall.elapsed().as_secs_f64() * 1000.0;

        cpu_sim.push(c_ms);
        dgpu_sim.push(d_ms);
        wall_sim.push(w_ms);
    }

    cpu_sim.sort_by(|a, b| a.partial_cmp(b).unwrap());
    igpu_sim.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dgpu_sim.sort_by(|a, b| a.partial_cmp(b).unwrap());
    wall_sim.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let seq_sum_ms = cpu_iso_ms + igpu_iso_ms_opt.unwrap_or(0.0) + dgpu_iso_ms;
    let par_wall_ms = wall_sim[2];
    let hw = snap_under_load.unwrap_or_else(sample_hardware);
    let igpu_sim_ms_opt = if igpu_sim.len() >= 3 { Some(igpu_sim[2]) } else { None };
    let igpu_slowdown_opt = match (igpu_sim_ms_opt, igpu_iso_ms_opt) {
        (Some(s), Some(i)) if i > 0.0 => Some(s / i),
        _ => None,
    };

    let report = serde_json::json!({
        "test": if igpu_opt.is_some() { "phase0_v03_dual_gpu_simultaneous" } else { "phase0_v03_cpu_dgpu_simultaneous_no_igpu" },
        "igpu_available": igpu_opt.is_some(),
        "matrix_mib": (rows * cols * 4) as f64 / (1024.0 * 1024.0),
        "cuda_init_ms": cuda_init_ms,
        "igpu_init_ms": igpu_init_ms,
        "igpu_adapter": igpu_opt.as_ref().map(|i| i.adapter_name.clone()).unwrap_or_else(|| "None (CPU without iGPU)".to_string()),
        "isolated_ms": {
            "cpu_ddr5": cpu_iso_ms,
            "igpu_uhd": igpu_iso_ms_opt,
            "dgpu_rtx": dgpu_iso_ms,
            "sequential_sum": seq_sum_ms
        },
        "simultaneous_ms": {
            "cpu_ddr5": cpu_sim[2],
            "igpu_uhd": igpu_sim_ms_opt,
            "dgpu_rtx": dgpu_sim[2],
            "wall_3way": par_wall_ms
        },
        "contention_ratio": {
            "cpu_slowdown": cpu_sim[2] / cpu_iso_ms,
            "igpu_slowdown": igpu_slowdown_opt,
            "dgpu_slowdown": dgpu_sim[2] / dgpu_iso_ms,
            "net_3way_speedup_vs_seq": seq_sum_ms / par_wall_ms
        },
        "validation": {
            "max_abs_diff_cpu_vs_igpu": max_diff_igpu_opt,
            "max_abs_diff_cpu_vs_dgpu": max_diff_dgpu,
            "hash_cpu": format!("{h_cpu:016x}"),
            "hash_igpu": h_igpu_opt,
            "hash_dgpu": format!("{h_dgpu:016x}"),
            "ok": max_diff_igpu_opt.map(|d| d < 1e-3).unwrap_or(true) && max_diff_dgpu < 1e-3
        },
        "telemetry": hw
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
}
