use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const N: usize = 16_387; // 2^14 + 3
const EPS2: f32 = 1.0e-5;
const BLOCK: u32 = 256;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    eps2: f32,
    _p0: u32,
    _p1: u32,
}

const SHADER: &str = r#"
struct Params {
    n: u32,
    eps2: f32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> acc_out: array<vec4<f32>>;

var<workgroup> tile: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = gid.x;
    let n = params.n;
    let eps2 = params.eps2;
    var pi = vec3<f32>(0.0, 0.0, 0.0);
    if (i < n) {
        pi = bodies[i].xyz;
    }

    var f = vec3<f32>(0.0, 0.0, 0.0);
    let num_tiles = (n + 255u) / 256u;
    let lx = lid.x;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let j = t * 256u + lx;
        if (j < n) {
            tile[lx] = bodies[j];
        } else {
            tile[lx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        workgroupBarrier();

        for (var k: u32 = 0u; k < 256u; k = k + 1u) {
            let bj = tile[k];
            let d = bj.xyz - pi;
            let d2 = dot(d, d) + eps2;
            let inv_d = inverseSqrt(d2);
            let s = bj.w * inv_d * inv_d * inv_d;
            f = f + d * s;
        }
        workgroupBarrier();
    }

    if (i < n) {
        acc_out[i] = vec4<f32>(f, 0.0);
    }
}
"#;

fn build_bodies() -> Vec<[f32; 4]> {
    let mut b = vec![[0.0f32; 4]; N];
    let inv = 1.0f32 / 16_777_216.0f32;
    for i in 0..N {
        if i < 4 {
            let px = if (i & 1) == 0 { -5.0 } else { 5.0 };
            let py = if (i & 2) == 0 { -5.0 } else { 5.0 };
            b[i] = [px, py, 0.0, 10_000.0];
        } else if i < 20 {
            let px = 0.5 + (i - 4) as f32 * 0.0002;
            let py = -0.5 + ((i * 7) % 11) as f32 * 0.0002;
            let pz = 0.25 + ((i * 3) % 5) as f32 * 0.0002;
            b[i] = [px, py, pz, 1.0];
        } else {
            let iu = i as u32;
            let h1 = (iu.wrapping_mul(2654435761) >> 8) as f32 * inv;
            let h2 = (iu.wrapping_mul(2246822519) >> 8) as f32 * inv;
            let h3 = (iu.wrapping_mul(3266489917) >> 8) as f32 * inv;
            let h4 = (iu.wrapping_mul(668265263) >> 8) as f32 * inv;
            b[i] = [h1 * 20.0 - 10.0, h2 * 20.0 - 10.0, h3 * 20.0 - 10.0, 0.1 + 0.9 * h4];
        }
    }
    b
}

fn main() {
    let ctx = GpuCtx::init();
    let bodies = build_bodies();

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex05_nbody"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex05_pipe"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let params = Params {
        n: N as u32,
        eps2: EPS2,
        _p0: 0,
        _p1: 0,
    };
    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let byte_len = (N * 16) as u64;
    let b_in = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bodies"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let b_out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("acc_out"),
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
            wgpu::BindGroupEntry { binding: 1, resource: b_in.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_out.as_entire_binding() },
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
            label: Some("ts_res"),
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let ts_read = ctx.has_timestamps.then(|| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ts_read"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let workgroups = ((N as u32) + BLOCK - 1) / BLOCK;

    // Chauffe
    ctx.queue.write_buffer(&b_in, 0, bytemuck::cast_slice(&bodies));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure E2E + Kernel
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&b_in, 0, bytemuck::cast_slice(&bodies));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("nbody"),
            timestamp_writes: qset.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    if let (Some(qs), Some(res), Some(rd)) = (&qset, &ts_resolve, &ts_read) {
        enc.resolve_query_set(qs, 0..2, res, 0);
        enc.copy_buffer_to_buffer(res, 0, rd, 0, 16);
    }
    enc.copy_buffer_to_buffer(&b_out, 0, &b_read, 0, byte_len);
    let t_k = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let acc: Vec<[f32; 4]> = ctx.read_buffer(&b_read, N);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    let fallback_ms = t_k.elapsed().as_secs_f64() * 1000.0;

    let kernel_ms = if let Some(rd) = &ts_read {
        let ts: Vec<u64> = ctx.read_buffer(rd, 2);
        (ts[1].saturating_sub(ts[0]) as f64) * (ctx.timestamp_period_ns as f64) / 1_000_000.0
    } else {
        fallback_ms
    };

    let l2_ax = acc.iter().map(|v| (v[0] as f64).powi(2)).sum::<f64>().sqrt();
    let l2_ay = acc.iter().map(|v| (v[1] as f64).powi(2)).sum::<f64>().sqrt();
    let l2_az = acc.iter().map(|v| (v[2] as f64).powi(2)).sum::<f64>().sqrt();
    let flops = 20.0 * (N as f64) * (N as f64);
    let tflops = flops / (kernel_ms * 1.0e9);
    let vram_mb = (byte_len * 2) as f64 / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex05_nbody_3d|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=TFLOP/s|metric_val={:.4}|checksum=fp:{:.4}:{:.4}:{:.4}:{:.4}:{:.4}:{:.4}",
        kernel_ms, e2e_ms, vram_mb, tflops, l2_ax, l2_ay, l2_az, acc[0][0], acc[4][1], acc[N - 1][2]
    );
}
