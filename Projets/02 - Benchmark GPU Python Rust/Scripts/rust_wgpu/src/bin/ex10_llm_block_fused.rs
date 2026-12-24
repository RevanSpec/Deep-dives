use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const BATCH: usize = 4;
const SEQ: usize = 2048;
const M: usize = BATCH * SEQ; // 8192
const D: usize = 4096;
const HALF_D: usize = D / 2;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct LlmParams {
    seq_len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

const SHADER: &str = r#"
struct LlmParams {
    seq_len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> params: LlmParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> u_in: array<f32>;
@group(0) @binding(3) var<storage, read> gamma: array<f32>;
@group(0) @binding(4) var<storage, read> cos_tab: array<f32>;
@group(0) @binding(5) var<storage, read> sin_tab: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_out: array<f32>;

var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = wid.x;
    let tx = lid.x;
    let base = t * 4096u;

    var x0_reg: array<f32, 8>;
    var x1_reg: array<f32, 8>;
    var local_ss: f32 = 0.0;

    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let k = tx + j * 256u;
        let d0 = k * 2u;
        let v0 = x_in[base + d0];
        let v1 = x_in[base + d0 + 1u];
        x0_reg[j] = v0;
        x1_reg[j] = v1;
        local_ss = local_ss + v0 * v0 + v1 * v1;
    }

    ssum[tx] = local_ss;
    workgroupBarrier();
    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tx < stride) {
            ssum[tx] = ssum[tx] + ssum[tx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_rms = inverseSqrt(ssum[0] * (1.0 / 4096.0) + 1.0e-6);

    let pos = t % params.seq_len;
    let rope_base = pos * 2048u;

    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let k = tx + j * 256u;
        let d0 = k * 2u;
        let nx0 = x0_reg[j] * inv_rms * gamma[d0];
        let nx1 = x1_reg[j] * inv_rms * gamma[d0 + 1u];
        let cs = cos_tab[rope_base + k];
        let sn = sin_tab[rope_base + k];
        let r0 = nx0 * cs - nx1 * sn;
        let r1 = nx0 * sn + nx1 * cs;
        let s0 = r0 / (1.0 + exp(-r0));
        let s1 = r1 / (1.0 + exp(-r1));
        y_out[base + d0] = s0 * u_in[base + d0];
        y_out[base + d0 + 1u] = s1 * u_in[base + d0 + 1u];
    }
}
"#;

fn build_inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = M * D;
    let mut x = vec![0.0f32; total];
    let mut u = vec![0.0f32; total];
    for t in 0..M {
        let base = t * D;
        let row_scale = if t % 64 == 0 { 1.0e-4f32 } else if t % 97 == 0 { 10.0f32 } else { 1.0f32 };
        for d in 0..D {
            let idx = (base + d) as u32;
            x[base + d] = ((idx.wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.02 * row_scale;
            u[base + d] = ((idx.wrapping_mul(2246822519) >> 24) as i32 - 128) as f32 * 0.02;
        }
    }
    let mut gamma = vec![0.0f32; D];
    for d in 0..D {
        gamma[d] = 0.75 + (((d as u32).wrapping_mul(17) & 63) as f32) * 0.01;
    }
    let mut cos_tab = vec![0.0f32; SEQ * HALF_D];
    let mut sin_tab = vec![0.0f32; SEQ * HALF_D];
    let mut inv_freq = vec![0.0f64; HALF_D];
    for k in 0..HALF_D {
        inv_freq[k] = 10000.0f64.powf(-(2.0 * k as f64) / (D as f64));
    }
    for pos in 0..SEQ {
        let row = pos * HALF_D;
        let pf = pos as f64;
        for k in 0..HALF_D {
            let ang = pf * inv_freq[k];
            cos_tab[row + k] = ang.cos() as f32;
            sin_tab[row + k] = ang.sin() as f32;
        }
    }
    (x, u, gamma, cos_tab, sin_tab)
}

fn main() {
    let ctx = GpuCtx::init();
    let (x, u, gamma, cos_tab, sin_tab) = build_inputs();

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex10_llm"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex10_pipe"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&LlmParams { seq_len: SEQ as u32, _p0: 0, _p1: 0, _p2: 0 }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let mk_in = |len: usize| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: (len * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let b_x = mk_in(M * D);
    let b_u = mk_in(M * D);
    let b_g = mk_in(D);
    let b_c = mk_in(SEQ * HALF_D);
    let b_s = mk_in(SEQ * HALF_D);
    let b_y = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: (M * D * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let b_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: (M * D * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });

    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_x.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_g.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: b_c.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: b_s.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: b_y.as_entire_binding() },
        ],
    });

    let qset = ctx.has_timestamps.then(|| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 }));
    let ts_res = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }));
    let ts_rd = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));

    // Chauffe
    ctx.queue.write_buffer(&b_x, 0, bytemuck::cast_slice(&x));
    ctx.queue.write_buffer(&b_u, 0, bytemuck::cast_slice(&u));
    ctx.queue.write_buffer(&b_g, 0, bytemuck::cast_slice(&gamma));
    ctx.queue.write_buffer(&b_c, 0, bytemuck::cast_slice(&cos_tab));
    ctx.queue.write_buffer(&b_s, 0, bytemuck::cast_slice(&sin_tab));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(M as u32, 1, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&b_x, 0, bytemuck::cast_slice(&x));
    ctx.queue.write_buffer(&b_u, 0, bytemuck::cast_slice(&u));
    ctx.queue.write_buffer(&b_g, 0, bytemuck::cast_slice(&gamma));
    ctx.queue.write_buffer(&b_c, 0, bytemuck::cast_slice(&cos_tab));
    ctx.queue.write_buffer(&b_s, 0, bytemuck::cast_slice(&sin_tab));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: qset.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1),
            }),
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(M as u32, 1, 1);
    }
    if let (Some(qs), Some(res), Some(rd)) = (&qset, &ts_res, &ts_rd) {
        enc.resolve_query_set(qs, 0..2, res, 0);
        enc.copy_buffer_to_buffer(res, 0, rd, 0, 16);
    }
    enc.copy_buffer_to_buffer(&b_y, 0, &b_read, 0, (M * D * 4) as u64);
    let t_k = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let y: Vec<f32> = ctx.read_buffer(&b_read, M * D);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    let fallback_ms = t_k.elapsed().as_secs_f64() * 1000.0;

    let kernel_ms = if let Some(rd) = &ts_rd {
        let ts: Vec<u64> = ctx.read_buffer(rd, 2);
        (ts[1].saturating_sub(ts[0]) as f64) * (ctx.timestamp_period_ns as f64) / 1_000_000.0
    } else {
        fallback_ms
    };

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &y {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (3.0 * (M as f64) * (D as f64) + 2.0 * (SEQ as f64) * (HALF_D as f64)) * 4.0;
    let gbs = bytes / (kernel_ms * 1.0e6);
    let vram_mb = (3 * M * D + 2 * SEQ * HALF_D + D) as f64 * 4.0 / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex10_llm_block_fused|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, gbs, l2, sum, y[0], y[64 * D + 1], y[97 * D + 2048], y[(M - 1) * D + D - 1]
    );
}
