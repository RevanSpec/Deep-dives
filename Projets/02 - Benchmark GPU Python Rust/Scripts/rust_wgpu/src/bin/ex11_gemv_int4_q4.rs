use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const OUT: usize = 11_008;
const IN: usize = 4_096;
const GROUP: usize = 32;
const NB: usize = IN / GROUP; // 128
const WORDS_PER_BLK: usize = 4;
const ITERS: usize = 10;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Q4Params {
    out_rows: u32,
    in_cols: u32,
    _p0: u32,
    _p1: u32,
}

const SHADER: &str = r#"
struct Q4Params {
    out_rows: u32,
    in_cols: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<uniform> params: Q4Params;
@group(0) @binding(1) var<storage, read> qs: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> x0_vec: array<f32>;
@group(0) @binding(4) var<storage, read_write> x_vec: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_vec: array<f32>;

// 8 lignes par workgroup de 256 threads (x[4096] en SRAM + lectures u32 100% coalesces sur qs !)
var<workgroup> sx: array<f32, 4096>;
var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256)
fn gemv_q4(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tx = lid.x;
    for (var i: u32 = tx; i < 4096u; i = i + 256u) {
        sx[i] = x_vec[i];
    }
    workgroupBarrier();

    let local_row = tx >> 5u;
    let lane = tx & 31u;
    let row = wid.x * 8u + local_row;

    var acc: f32 = 0.0;
    if (row < params.out_rows) {
        let word_row_base = row * 512u;
        let blk_row_base = row * 128u;
        for (var w_idx: u32 = lane; w_idx < 512u; w_idx = w_idx + 32u) {
            let w = qs[word_row_base + w_idx];
            let sc = scales[blk_row_base + (w_idx >> 2u)];
            let xw = w_idx * 8u;
            var b_acc: f32 = 0.0;
            b_acc = b_acc + (f32(w & 15u) - 8.0) * sx[xw + 0u];
            b_acc = b_acc + (f32((w >> 4u) & 15u) - 8.0) * sx[xw + 1u];
            b_acc = b_acc + (f32((w >> 8u) & 15u) - 8.0) * sx[xw + 2u];
            b_acc = b_acc + (f32((w >> 12u) & 15u) - 8.0) * sx[xw + 3u];
            b_acc = b_acc + (f32((w >> 16u) & 15u) - 8.0) * sx[xw + 4u];
            b_acc = b_acc + (f32((w >> 20u) & 15u) - 8.0) * sx[xw + 5u];
            b_acc = b_acc + (f32((w >> 24u) & 15u) - 8.0) * sx[xw + 6u];
            b_acc = b_acc + (f32((w >> 28u) & 15u) - 8.0) * sx[xw + 7u];
            acc = acc + b_acc * sc;
        }
    }

    sdata[tx] = acc;
    workgroupBarrier();
    if (lane < 16u) { sdata[tx] = sdata[tx] + sdata[tx + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { sdata[tx] = sdata[tx] + sdata[tx + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sdata[tx] = sdata[tx] + sdata[tx + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sdata[tx] = sdata[tx] + sdata[tx + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < params.out_rows) {
        y_vec[row] = sdata[tx] + sdata[tx + 1u];
    }
}

@compute @workgroup_size(256)
fn update_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.in_cols) {
        x_vec[i] = x0_vec[i] + 0.001 * y_vec[i];
    }
}
"#;

fn build_q4() -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let n_words = OUT * NB * WORDS_PER_BLK;
    let n_blks = OUT * NB;
    let mut qs = vec![0u32; n_words];
    let mut scales = vec![0.0f32; n_blks];
    let mut x0 = vec![0.0f32; IN];

    for w in 0..n_words {
        qs[w] = (w as u32).wrapping_mul(2654435761) ^ 0xA5A5_5A5A;
    }
    for b in 0..n_blks {
        scales[b] = 0.005 + ((b as u32).wrapping_mul(2246822519) >> 24) as f32 * 0.0001;
    }
    for c in 0..IN {
        x0[c] = (((c as u32).wrapping_mul(3266489917) >> 24) as i32 - 128) as f32 * 0.01;
    }
    (qs, scales, x0)
}

fn main() {
    let ctx = GpuCtx::init();
    let (qs, scales, x0) = build_q4();

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex11_q4"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });

    let bgl = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ],
    });
    let pl = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0,
    });
    let mk_pipe = |entry: &str| ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry), layout: Some(&pl), module: &shader, entry_point: Some(entry), compilation_options: Default::default(), cache: None,
    });
    let pipe_gemv = mk_pipe("gemv_q4");
    let pipe_upd = mk_pipe("update_x");

    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&Q4Params { out_rows: OUT as u32, in_cols: IN as u32, _p0: 0, _p1: 0 }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let mk_buf = |bytes: usize, extra: wgpu::BufferUsages| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: bytes as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra, mapped_at_creation: false,
    });
    let b_qs = mk_buf(qs.len() * 4, wgpu::BufferUsages::empty());
    let b_sc = mk_buf(scales.len() * 4, wgpu::BufferUsages::empty());
    let b_x0 = mk_buf(IN * 4, wgpu::BufferUsages::empty());
    let b_x = mk_buf(IN * 4, wgpu::BufferUsages::empty());
    let b_y = mk_buf(OUT * 4, wgpu::BufferUsages::COPY_SRC);
    let b_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: (OUT * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });

    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_qs.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_sc.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_x0.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: b_x.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: b_y.as_entire_binding() },
        ],
    });

    let qset = ctx.has_timestamps.then(|| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 }));
    let ts_res = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }));
    let ts_rd = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));

    let wg_gemv = ((OUT as u32) + 7) / 8;
    let wg_upd = (IN as u32) / 256;

    // Chauffe
    ctx.queue.write_buffer(&b_qs, 0, bytemuck::cast_slice(&qs));
    ctx.queue.write_buffer(&b_sc, 0, bytemuck::cast_slice(&scales));
    ctx.queue.write_buffer(&b_x0, 0, bytemuck::cast_slice(&x0));
    ctx.queue.write_buffer(&b_x, 0, bytemuck::cast_slice(&x0));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe_gemv);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_gemv, 1, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure (10 couches enchainees)
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&b_qs, 0, bytemuck::cast_slice(&qs));
    ctx.queue.write_buffer(&b_sc, 0, bytemuck::cast_slice(&scales));
    ctx.queue.write_buffer(&b_x0, 0, bytemuck::cast_slice(&x0));
    ctx.queue.write_buffer(&b_x, 0, bytemuck::cast_slice(&x0));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    for it in 0..ITERS {
        let tw_g = qset.as_ref().and_then(|qs_t| {
            if it == 0 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs_t, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: None })
            } else { None }
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw_g });
            pass.set_pipeline(&pipe_gemv);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_gemv, 1, 1);
        }
        let tw_u = qset.as_ref().and_then(|qs_t| {
            if it == ITERS - 1 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs_t, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(1) })
            } else { None }
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw_u });
            pass.set_pipeline(&pipe_upd);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_upd, 1, 1);
        }
    }
    if let (Some(qs_t), Some(res), Some(rd)) = (&qset, &ts_res, &ts_rd) {
        enc.resolve_query_set(qs_t, 0..2, res, 0);
        enc.copy_buffer_to_buffer(res, 0, rd, 0, 16);
    }
    enc.copy_buffer_to_buffer(&b_y, 0, &b_read, 0, (OUT * 4) as u64);
    let t_k = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let y: Vec<f32> = ctx.read_buffer(&b_read, OUT);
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
    let bytes = (ITERS as f64) * ((OUT * IN / 2 + OUT * NB * 4) as f64);
    let gbs = bytes / (kernel_ms * 1.0e6);
    let eff_fp32_gbs = ((ITERS as f64) * (OUT * IN * 4) as f64) / (kernel_ms * 1.0e6);
    let vram_mb = (qs.len() * 4 + scales.len() * 4 + (2 * IN + OUT) * 4) as f64 / (1024.0 * 1024.0);

    println!("EXTRA|effective_fp32_gbs={:.2}", eff_fp32_gbs);
    println!(
        "RESULT|exercise=ex11_gemv_int4_q4|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, gbs, l2, sum, y[0], y[OUT / 2], y[OUT - 1]
    );
}
