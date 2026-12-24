use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const N: usize = 16_777_217; // 2^24 + 1 (tail effect impair)

const SHADER: &str = r#"
struct Params {
    n: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> c: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let stride = nwg.x * 256u;
    var i = gid.x;
    let n = params.n;
    loop {
        if (i >= n) {
            break;
        }
        let z = 1.75 * a[i] - 0.65 * b[i] + c[i];
        let s = z / (1.0 + exp(-z));
        y[i] = s * s + 0.125 * z;
        i = i + stride;
    }
}
"#;

fn build_inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut a = vec![0.0f32; N];
    let mut b = vec![0.0f32; N];
    let mut c = vec![0.0f32; N];
    for i in 0..N {
        a[i] = ((((i.wrapping_mul(17).wrapping_add(3)) & 1023) as i32) - 512) as f32 * 0.015625;
        b[i] = ((((i.wrapping_mul(31).wrapping_add(7)) & 1023) as i32) - 512) as f32 * 0.015625;
        c[i] = ((((i.wrapping_mul(13).wrapping_add(11)) & 255) as i32) - 128) as f32 * 0.0078125;
    }
    a[0] = 0.0;
    b[0] = 0.0;
    c[0] = -0.0;
    a[1] = 10.0;
    b[1] = 0.0;
    c[1] = 0.5;
    a[N - 1] = -10.0;
    b[N - 1] = 0.0;
    c[N - 1] = -0.5;
    (a, b, c)
}

fn main() {
    let ctx = GpuCtx::init();
    let (a, b, c) = build_inputs();
    let byte_len = (N * 4) as u64;

    let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex01_shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex01_pipeline"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let params_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&(N as u32)),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let buf_a = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("a"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("b"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_c = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("c"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_y = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("y"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_c.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_y.as_entire_binding() },
        ],
    });

    let ts_query = if ctx.has_timestamps {
        Some(ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        }))
    } else {
        None
    };
    let ts_resolve = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ts_resolve"),
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let ts_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ts_read"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let workgroups = 16384u32;

    // Chauffe GPU
    ctx.queue.write_buffer(&buf_a, 0, bytemuck::cast_slice(&a));
    ctx.queue.write_buffer(&buf_b, 0, bytemuck::cast_slice(&b));
    ctx.queue.write_buffer(&buf_c, 0, bytemuck::cast_slice(&c));
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }

    // Mesure End-to-End + Kernel pur (Timestamp Query)
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&buf_a, 0, bytemuck::cast_slice(&a));
    ctx.queue.write_buffer(&buf_b, 0, bytemuck::cast_slice(&b));
    ctx.queue.write_buffer(&buf_c, 0, bytemuck::cast_slice(&c));

    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let ts_writes = ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ex01_pass"),
            timestamp_writes: ts_writes,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    enc.copy_buffer_to_buffer(&buf_y, 0, &staging, 0, byte_len);
    if let Some(qs) = ts_query.as_ref() {
        enc.resolve_query_set(qs, 0..2, &ts_resolve, 0);
        enc.copy_buffer_to_buffer(&ts_resolve, 0, &ts_read, 0, 16);
    }
    let t_kern_fallback = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let y: Vec<f32> = ctx.read_buffer(&staging, N);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

    let kernel_ms = if ts_query.is_some() {
        let ts: Vec<u64> = ctx.read_buffer(&ts_read, 2);
        (ts[1].saturating_sub(ts[0]) as f64) * (ctx.timestamp_period_ns as f64) / 1_000_000.0
    } else {
        t_kern_fallback.elapsed().as_secs_f64() * 1000.0
    };

    let mut sum_y = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &y {
        let vf = v as f64;
        sum_y += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let gbs = (16.0 * N as f64) / (kernel_ms * 1.0e6);
    let vram_mb = (byte_len * 4) as f64 / (1024.0 * 1024.0);
    let chk = format!(
        "fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}",
        sum_y, l2, y[0], y[1], y[N / 2], y[N - 1]
    );
    println!(
        "RESULT|exercise=ex01_bandwidth_fusion|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum={}",
        kernel_ms, e2e_ms, vram_mb, gbs, chk
    );
}
