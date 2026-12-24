use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const H: usize = 2050;
const W: usize = 2050;
const STEPS: usize = 40;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Dims {
    h: u32,
    w: u32,
    _p0: u32,
    _p1: u32,
}

const SHADER: &str = r#"
struct Dims {
    h: u32,
    w: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

// 18 x 19 = 342 (+1 padding anti bank-conflicts)
var<workgroup> tile: array<f32, 342>;

@compute @workgroup_size(16, 16)
fn stencil_halo(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = dims.h;
    let w = dims.w;
    let r0 = wid.y * 16u;
    let c0 = wid.x * 16u;
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    for (var idx: u32 = tid; idx < 324u; idx = idx + 256u) {
        let lr = idx / 18u;
        let lc = idx - lr * 18u;
        let gr = r0 + lr;
        let gc = c0 + lc;
        var v: f32 = 0.0;
        if (gr < h && gc < w) {
            v = src[gr * w + gc];
        }
        tile[lr * 19u + lc] = v;
    }
    workgroupBarrier();

    let gr = r0 + ty + 1u;
    let gc = c0 + tx + 1u;
    if (gr < h - 1u && gc < w - 1u) {
        let sr = ty + 1u;
        let sc = tx + 1u;
        let c_idx = sr * 19u + sc;
        let u_idx = (sr - 1u) * 19u + sc;
        let d_idx = (sr + 1u) * 19u + sc;
        let val = 0.50 * tile[c_idx]
            + 0.10 * (tile[u_idx] + tile[d_idx] + tile[c_idx - 1u] + tile[c_idx + 1u])
            + 0.025 * (tile[u_idx - 1u] + tile[u_idx + 1u] + tile[d_idx - 1u] + tile[d_idx + 1u]);
        dst[gr * w + gc] = val;
    }
}

@compute @workgroup_size(16, 16)
fn stencil_strided(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Acces non-coalesces (lid.x varie la ligne -> stride W)
    let h = dims.h;
    let w = dims.w;
    let gr = wid.x * 16u + lid.x + 1u;
    let gc = wid.y * 16u + lid.y + 1u;
    if (gr < h - 1u && gc < w - 1u) {
        let up = (gr - 1u) * w;
        let mid = gr * w;
        let dn = (gr + 1u) * w;
        dst[mid + gc] = 0.50 * src[mid + gc]
            + 0.10 * (src[up + gc] + src[dn + gc] + src[mid + gc - 1u] + src[mid + gc + 1u])
            + 0.025 * (src[up + gc - 1u] + src[up + gc + 1u] + src[dn + gc - 1u] + src[dn + gc + 1u]);
    }
}
"#;

fn build_grid() -> Vec<f32> {
    let mut g = vec![0.0f32; H * W];
    let inv = 1.0f32 / 65536.0f32;
    for r in 0..H {
        let row = r * W;
        for c in 0..W {
            if r == 0 {
                g[row + c] = 50.0;
            } else if c == 0 {
                g[row + c] = 25.0;
            } else if r == H - 1 || c == W - 1 {
                g[row + c] = 0.0;
            } else {
                let idx = (row + c) as u32;
                let mut v = ((idx.wrapping_mul(2654435761) >> 16) as f32) * inv;
                if (960..1090).contains(&r) && (960..1090).contains(&c) {
                    v += 100.0;
                }
                g[row + c] = v;
            }
        }
    }
    g
}

fn main() {
    let ctx = GpuCtx::init();
    let init = build_grid();

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex06_stencil"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipe_halo = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("halo"),
        layout: None,
        module: &shader,
        entry_point: Some("stencil_halo"),
        compilation_options: Default::default(),
        cache: None,
    });
    let pipe_strided = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("strided"),
        layout: None,
        module: &shader,
        entry_point: Some("stencil_strided"),
        compilation_options: Default::default(),
        cache: None,
    });

    let dims = Dims { h: H as u32, w: W as u32, _p0: 0, _p1: 0 };
    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dims"),
        contents: bytemuck::bytes_of(&dims),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let byte_len = (H * W * 4) as u64;
    let b_a = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("grid_a"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let b_b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("grid_b"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let b_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mk_bg = |pipe: &wgpu::ComputePipeline, s: &wgpu::Buffer, d: &wgpu::Buffer| {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: s.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: d.as_entire_binding() },
            ],
        })
    };
    let bg_h_ab = mk_bg(&pipe_halo, &b_a, &b_b);
    let bg_h_ba = mk_bg(&pipe_halo, &b_b, &b_a);
    let bg_s_ab = mk_bg(&pipe_strided, &b_a, &b_b);
    let bg_s_ba = mk_bg(&pipe_strided, &b_b, &b_a);

    let qset = ctx.has_timestamps.then(|| {
        ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 6,
        })
    });
    let ts_resolve = ctx.has_timestamps.then(|| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ts_res"),
            size: 48,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    });
    let ts_read = ctx.has_timestamps.then(|| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ts_read"),
            size: 48,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });

    let gx = ((W - 2) as u32 + 15) / 16;
    let gy = ((H - 2) as u32 + 15) / 16;

    // Chauffe
    ctx.queue.write_buffer(&b_a, 0, bytemuck::cast_slice(&init));
    ctx.queue.write_buffer(&b_b, 0, bytemuck::cast_slice(&init));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe_halo);
        pass.set_bind_group(0, &bg_h_ab, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure principale : 40 pas halo SRAM
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&b_a, 0, bytemuck::cast_slice(&init));
    ctx.queue.write_buffer(&b_b, 0, bytemuck::cast_slice(&init));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    for step in 0..STEPS {
        let tw = qset.as_ref().and_then(|qs| {
            if step == 0 {
                Some(wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: None,
                })
            } else if step == STEPS - 1 {
                Some(wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(1),
                })
            } else {
                None
            }
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: tw,
        });
        pass.set_pipeline(&pipe_halo);
        pass.set_bind_group(0, if step % 2 == 0 { &bg_h_ab } else { &bg_h_ba }, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    enc.copy_buffer_to_buffer(&b_a, 0, &b_read, 0, byte_len);

    // Sonde EXTRA : 10 pas coalesces (ts 2..3) + 10 pas strided (ts 4..5)
    for step in 0..10 {
        let tw = qset.as_ref().and_then(|qs| {
            if step == 0 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(2), end_of_pass_write_index: None })
            } else if step == 9 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(3) })
            } else { None }
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw });
        pass.set_pipeline(&pipe_halo);
        pass.set_bind_group(0, if step % 2 == 0 { &bg_h_ab } else { &bg_h_ba }, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    for step in 0..10 {
        let tw = qset.as_ref().and_then(|qs| {
            if step == 0 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(4), end_of_pass_write_index: None })
            } else if step == 9 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(5) })
            } else { None }
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw });
        pass.set_pipeline(&pipe_strided);
        pass.set_bind_group(0, if step % 2 == 0 { &bg_s_ab } else { &bg_s_ba }, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    if let (Some(qs), Some(res), Some(rd)) = (&qset, &ts_resolve, &ts_read) {
        enc.resolve_query_set(qs, 0..6, res, 0);
        enc.copy_buffer_to_buffer(res, 0, rd, 0, 48);
    }

    ctx.queue.submit(Some(enc.finish()));
    let res: Vec<f32> = ctx.read_buffer(&b_read, H * W);
    let e2e_total_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

    let (kernel_ms, coal_ms, strided_ms, e2e_ms) = if let Some(rd) = &ts_read {
        let ts: Vec<u64> = ctx.read_buffer(rd, 6);
        let p = ctx.timestamp_period_ns as f64 / 1_000_000.0;
        let k = (ts[1].saturating_sub(ts[0]) as f64) * p;
        let c = (ts[3].saturating_sub(ts[2]) as f64) * p;
        let s = (ts[5].saturating_sub(ts[4]) as f64) * p;
        (k, c, s, (e2e_total_ms - c - s).max(k))
    } else {
        (e2e_total_ms, 0.0, 0.0, e2e_total_ms)
    };

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &res {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (STEPS as f64) * 2.0 * ((H - 2) as f64) * ((W - 2) as f64) * 4.0;
    let gbs = bytes / (kernel_ms * 1.0e6);
    let vram_mb = (byte_len * 2) as f64 / (1024.0 * 1024.0);

    if coal_ms > 0.0 {
        println!(
            "EXTRA|coalesced_10_ms={:.3}|strided_10_ms={:.3}|penalty_x={:.2}",
            coal_ms, strided_ms, strided_ms / coal_ms
        );
    }
    println!(
        "RESULT|exercise=ex06_stencil_2d|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms,
        e2e_ms,
        vram_mb,
        gbs,
        sum,
        l2,
        res[1 * W + 1],
        res[1024 * W + 1024],
        res[2048 * W + 2048]
    );
}
