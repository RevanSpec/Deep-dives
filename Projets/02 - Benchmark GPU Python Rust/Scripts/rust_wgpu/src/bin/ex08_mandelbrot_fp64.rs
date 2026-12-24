use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const W: usize = 2048;
const H: usize = 2048;
const MAX_ITER: u32 = 1024;
const X0: f64 = -0.748;
const X1: f64 = -0.742;
const Y0: f64 = 0.098;
const Y1: f64 = 0.104;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct MandParams {
    w: u32,
    h: u32,
    max_iter: u32,
    _pad: u32,
    x0: f32,
    y0: f32,
    dx: f32,
    dy: f32,
}

const SHADER: &str = r#"
struct MandParams {
    w: u32,
    h: u32,
    max_iter: u32,
    _pad: u32,
    x0: f32,
    y0: f32,
    dx: f32,
    dy: f32,
}

@group(0) @binding(0) var<uniform> p: MandParams;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let r = gid.y;
    if (c >= p.w || r >= p.h) {
        return;
    }
    let cx = p.x0 + f32(c) * p.dx;
    let cy = p.y0 + f32(r) * p.dy;
    var zr: f32 = 0.0;
    var zi: f32 = 0.0;
    var it: u32 = 0u;
    loop {
        if (it >= p.max_iter) {
            break;
        }
        let zr2 = zr * zr;
        let zi2 = zi * zi;
        if (zr2 + zi2 > 4.0) {
            break;
        }
        zi = 2.0 * zr * zi + cy;
        zr = zr2 - zi2 + cx;
        it = it + 1u;
    }
    out_buf[r * p.w + c] = it;
}
"#;

fn main() {
    let ctx = GpuCtx::init();
    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex08_mandelbrot"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex08_pipe"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let params = MandParams {
        w: W as u32,
        h: H as u32,
        max_iter: MAX_ITER,
        _pad: 0,
        x0: X0 as f32,
        y0: Y0 as f32,
        dx: (X1 as f32 - X0 as f32) / (W as f32),
        dy: (Y1 as f32 - Y0 as f32) / (H as f32),
    };
    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let byte_len = (W * H * 4) as u64;
    let b_out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let b_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_out.as_entire_binding() },
        ],
    });

    let qset = ctx.has_timestamps.then(|| {
        ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        })
    });
    let ts_resolve = ctx.has_timestamps.then(|| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 16, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        })
    });
    let ts_read = ctx.has_timestamps.then(|| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        })
    });

    let gx = (W as u32) / 16;
    let gy = (H as u32) / 16;

    // Chauffe
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure E2E + Kernel (note : WGSL standard ne supporte pas f64 nativement)
    let t_e2e = Instant::now();
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mandelbrot"),
            timestamp_writes: qset.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    if let (Some(qs), Some(res), Some(rd)) = (&qset, &ts_resolve, &ts_read) {
        enc.resolve_query_set(qs, 0..2, res, 0);
        enc.copy_buffer_to_buffer(res, 0, rd, 0, 16);
    }
    enc.copy_buffer_to_buffer(&b_out, 0, &b_read, 0, byte_len);
    let t_k = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let out: Vec<u32> = ctx.read_buffer(&b_read, W * H);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    let fallback_ms = t_k.elapsed().as_secs_f64() * 1000.0;

    let kernel_ms = if let Some(rd) = &ts_read {
        let ts: Vec<u64> = ctx.read_buffer(rd, 2);
        (ts[1].saturating_sub(ts[0]) as f64) * (ctx.timestamp_period_ns as f64) / 1_000_000.0
    } else {
        fallback_ms
    };

    let mut total_iters: u64 = 0;
    let mut inside: u64 = 0;
    let mut q0: u64 = 0;
    let mut q1: u64 = 0;
    let mut q2: u64 = 0;
    for r in 0..H {
        for c in 0..W {
            let v = out[r * W + c] as u64;
            total_iters += v;
            if v == MAX_ITER as u64 {
                inside += 1;
            }
            if r < H / 2 && c < W / 2 {
                q0 += v;
            } else if r < H / 2 && c >= W / 2 {
                q1 += v;
            } else if r >= H / 2 && c < W / 2 {
                q2 += v;
            }
        }
    }
    let giters_s = (total_iters as f64) / (kernel_ms * 1.0e6);
    let vram_mb = byte_len as f64 / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex08_mandelbrot_fp64|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GIters/s|metric_val={:.3}|checksum=fp:{}:{}:{}:{}:{}",
        kernel_ms, e2e_ms, vram_mb, giters_s, total_iters, inside, q0, q1, q2
    );
}
