use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const M: usize = 262_144; // 2^18
const ITERS: usize = 20;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CountU {
    n: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

const SHADER: &str = r#"
struct CountU {
    n: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> cfg: CountU;
@group(0) @binding(1) var<storage, read> rows: array<u32>;
@group(0) @binding(2) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(3) var<storage, read> col_idx: array<u32>;
@group(0) @binding(4) var<storage, read> vals: array<f32>;
@group(0) @binding(5) var<storage, read> x_in: array<f32>;
@group(0) @binding(6) var<storage, read> b_vec: array<f32>;
@group(0) @binding(7) var<storage, read_write> y_out: array<f32>;

var<workgroup> sdata: array<f32, 256>;

@compute @workgroup_size(256)
fn spmv_light(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // 16 threads par ligne legere (16 lignes par workgroup de 256 threads) -> acces coalesces
    let local_row = lid.x >> 4u;
    let lane = lid.x & 15u;
    let row_slot = wid.x * 16u + local_row;
    var acc: f32 = 0.0;
    var r: u32 = 0u;
    if (row_slot < cfg.n) {
        r = rows[row_slot];
        let start = row_ptr[r];
        let end = row_ptr[r + 1u];
        var p = start + lane;
        while (p < end) {
            acc = acc + vals[p] * x_in[col_idx[p]];
            p = p + 16u;
        }
    }
    sdata[lid.x] = acc;
    workgroupBarrier();
    if (lane < 8u) { sdata[lid.x] = sdata[lid.x] + sdata[lid.x + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { sdata[lid.x] = sdata[lid.x] + sdata[lid.x + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sdata[lid.x] = sdata[lid.x] + sdata[lid.x + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row_slot < cfg.n) {
        y_out[r] = sdata[lid.x] + sdata[lid.x + 1u] + b_vec[r];
    }
}

@compute @workgroup_size(256)
fn spmv_heavy(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let bidx = wid.x;
    if (bidx >= cfg.n) {
        return;
    }
    let r = rows[bidx];
    let start = row_ptr[r];
    let end = row_ptr[r + 1u];
    let tx = lid.x;

    var acc: f32 = 0.0;
    var p = start + tx;
    while (p < end) {
        acc = acc + vals[p] * x_in[col_idx[p]];
        p = p + 256u;
    }
    sdata[tx] = acc;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (tx < stride) {
            sdata[tx] = sdata[tx] + sdata[tx + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tx == 0u) {
        y_out[r] = sdata[0] + b_vec[r];
    }
}

@compute @workgroup_size(256)
fn spmv_naive(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= cfg.n) {
        return;
    }
    let start = row_ptr[r];
    let end = row_ptr[r + 1u];
    var acc: f32 = 0.0;
    for (var p: u32 = start; p < end; p = p + 1u) {
        acc = acc + vals[p] * x_in[col_idx[p]];
    }
    y_out[r] = acc + b_vec[r];
}
"#;

fn build_csr() -> (Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut row_ptr = Vec::with_capacity(M + 1);
    row_ptr.push(0u32);
    let mut total: u32 = 0;
    for r in 0..M {
        let deg: u32 = if (r & 4095) == 0 {
            16_384
        } else if (r & 255) == 0 {
            512
        } else {
            16
        };
        total += deg;
        row_ptr.push(total);
    }
    let nnz = total as usize;
    let mut col_idx = vec![0u32; nnz];
    let mut vals = vec![0.0f32; nnz];
    for r in 0..M {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        let deg = end - start;
        let scale = 0.85f32 / (deg as f32);
        let rh = (r as u32).wrapping_mul(2654435761);
        for k in 0..deg {
            let p = start + k;
            let col = ((rh ^ (k as u32).wrapping_mul(2246822519)) >> 14) & 0x3FFFF;
            col_idx[p] = col;
            let sign = if ((r ^ k) & 1) == 0 { 1.0f32 } else { -0.5f32 };
            vals[p] = sign * scale;
        }
    }
    let mut x = vec![0.0f32; M];
    let mut b = vec![0.0f32; M];
    for r in 0..M {
        x[r] = 1.0 + ((r & 63) as f32) * 0.01;
        b[r] = 0.15 + (((r.wrapping_mul(17)) & 31) as f32) * 0.01;
    }
    (row_ptr, col_idx, vals, x, b)
}

fn main() {
    let ctx = GpuCtx::init();
    let (row_ptr, col_idx, vals, x0, b) = build_csr();
    let nnz = col_idx.len();

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex07_spmv"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });

    // Layout explicite partage (7 storage buffers + 1 uniform)
    let bgl = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("spmv_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
        ],
    });
    let pl = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("spmv_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let mk_pipe = |entry: &str| {
        ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let pipe_light = mk_pipe("spmv_light");
    let pipe_heavy = mk_pipe("spmv_heavy");
    let pipe_naive = mk_pipe("spmv_naive");

    let mut heavy_init = Vec::with_capacity(2048);
    let mut light_init = Vec::with_capacity(M);
    for r in 0..M {
        if row_ptr[r + 1] - row_ptr[r] >= 256 {
            heavy_init.push(r as u32);
        } else {
            light_init.push(r as u32);
        }
    }
    let n_heavy = heavy_init.len() as u32;
    let n_light = light_init.len() as u32;

    let u_light = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::bytes_of(&CountU { n: n_light, _p0: 0, _p1: 0, _p2: 0 }), usage: wgpu::BufferUsages::UNIFORM,
    });
    let u_heavy = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::bytes_of(&CountU { n: n_heavy, _p0: 0, _p1: 0, _p2: 0 }), usage: wgpu::BufferUsages::UNIFORM,
    });
    let u_naive = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::bytes_of(&CountU { n: M as u32, _p0: 0, _p1: 0, _p2: 0 }), usage: wgpu::BufferUsages::UNIFORM,
    });

    let mk_sbuf = |size: usize, extra: wgpu::BufferUsages| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: size as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
            mapped_at_creation: false,
        })
    };
    let b_rp = mk_sbuf((M + 1) * 4, wgpu::BufferUsages::empty());
    let b_ci = mk_sbuf(nnz * 4, wgpu::BufferUsages::empty());
    let b_va = mk_sbuf(nnz * 4, wgpu::BufferUsages::empty());
    let b_heavy = mk_sbuf(heavy_init.len() * 4, wgpu::BufferUsages::empty());
    let b_light = mk_sbuf(light_init.len() * 4, wgpu::BufferUsages::empty());
    let b_b = mk_sbuf(M * 4, wgpu::BufferUsages::empty());
    let b_x = mk_sbuf(M * 4, wgpu::BufferUsages::COPY_SRC);
    let b_y = mk_sbuf(M * 4, wgpu::BufferUsages::COPY_SRC);
    let b_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (M * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mk_bg = |u: &wgpu::Buffer, rows: &wgpu::Buffer, xin: &wgpu::Buffer, yout: &wgpu::Buffer| {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: rows.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_rp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_ci.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_va.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: xin.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: b_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: yout.as_entire_binding() },
            ],
        })
    };
    let bg_l_xy = mk_bg(&u_light, &b_light, &b_x, &b_y);
    let bg_l_yx = mk_bg(&u_light, &b_light, &b_y, &b_x);
    let bg_h_xy = mk_bg(&u_heavy, &b_heavy, &b_x, &b_y);
    let bg_h_yx = mk_bg(&u_heavy, &b_heavy, &b_y, &b_x);
    let bg_n_xy = mk_bg(&u_naive, &b_heavy, &b_x, &b_y);
    let bg_n_yx = mk_bg(&u_naive, &b_heavy, &b_y, &b_x);

    let qset = ctx.has_timestamps.then(|| {
        ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 4,
        })
    });
    let ts_resolve = ctx.has_timestamps.then(|| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 32, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        })
    });
    let ts_read = ctx.has_timestamps.then(|| {
        ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 32, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        })
    });

    // 16 lignes legeres par workgroup de 256 threads (16320 workgroups < 65535)
    let wg_light = (n_light + 15) / 16;
    let wg_heavy = n_heavy;
    let wg_naive = ((M as u32) + 255) / 256;

    // Chauffe
    ctx.queue.write_buffer(&b_rp, 0, bytemuck::cast_slice(&row_ptr));
    ctx.queue.write_buffer(&b_ci, 0, bytemuck::cast_slice(&col_idx));
    ctx.queue.write_buffer(&b_va, 0, bytemuck::cast_slice(&vals));
    ctx.queue.write_buffer(&b_heavy, 0, bytemuck::cast_slice(&heavy_init));
    ctx.queue.write_buffer(&b_light, 0, bytemuck::cast_slice(&light_init));
    ctx.queue.write_buffer(&b_b, 0, bytemuck::cast_slice(&b));
    ctx.queue.write_buffer(&b_x, 0, bytemuck::cast_slice(&x0));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe_light);
        pass.set_bind_group(0, &bg_l_xy, &[]);
        pass.dispatch_workgroups(wg_light, 1, 1);
        pass.set_pipeline(&pipe_heavy);
        pass.set_bind_group(0, &bg_h_xy, &[]);
        pass.dispatch_workgroups(wg_heavy, 1, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure principale : CSR-Adaptatif (20 iters) + sonde EXTRA naif (20 iters)
    let t_e2e = Instant::now();
    let mut heavy = Vec::with_capacity(2048);
    let mut light = Vec::with_capacity(M);
    for r in 0..M {
        if row_ptr[r + 1] - row_ptr[r] >= 256 {
            heavy.push(r as u32);
        } else {
            light.push(r as u32);
        }
    }
    ctx.queue.write_buffer(&b_rp, 0, bytemuck::cast_slice(&row_ptr));
    ctx.queue.write_buffer(&b_ci, 0, bytemuck::cast_slice(&col_idx));
    ctx.queue.write_buffer(&b_va, 0, bytemuck::cast_slice(&vals));
    ctx.queue.write_buffer(&b_heavy, 0, bytemuck::cast_slice(&heavy));
    ctx.queue.write_buffer(&b_light, 0, bytemuck::cast_slice(&light));
    ctx.queue.write_buffer(&b_b, 0, bytemuck::cast_slice(&b));
    ctx.queue.write_buffer(&b_x, 0, bytemuck::cast_slice(&x0));

    let mut enc = ctx.device.create_command_encoder(&Default::default());
    for it in 0..ITERS {
        let tw = qset.as_ref().and_then(|qs| {
            if it == 0 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: None })
            } else if it == ITERS - 1 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(1) })
            } else { None }
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw });
        pass.set_pipeline(&pipe_light);
        pass.set_bind_group(0, if it % 2 == 0 { &bg_l_xy } else { &bg_l_yx }, &[]);
        pass.dispatch_workgroups(wg_light, 1, 1);
        pass.set_pipeline(&pipe_heavy);
        pass.set_bind_group(0, if it % 2 == 0 { &bg_h_xy } else { &bg_h_yx }, &[]);
        pass.dispatch_workgroups(wg_heavy, 1, 1);
    }
    enc.copy_buffer_to_buffer(&b_x, 0, &b_read, 0, (M * 4) as u64);

    // Sonde EXTRA naif (ts 2..3)
    for it in 0..ITERS {
        let tw = qset.as_ref().and_then(|qs| {
            if it == 0 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(2), end_of_pass_write_index: None })
            } else if it == ITERS - 1 {
                Some(wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(3) })
            } else { None }
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw });
        pass.set_pipeline(&pipe_naive);
        pass.set_bind_group(0, if it % 2 == 0 { &bg_n_xy } else { &bg_n_yx }, &[]);
        pass.dispatch_workgroups(wg_naive, 1, 1);
    }
    if let (Some(qs), Some(res), Some(rd)) = (&qset, &ts_resolve, &ts_read) {
        enc.resolve_query_set(qs, 0..4, res, 0);
        enc.copy_buffer_to_buffer(res, 0, rd, 0, 32);
    }

    ctx.queue.submit(Some(enc.finish()));
    let res: Vec<f32> = ctx.read_buffer(&b_read, M);
    let e2e_total = t_e2e.elapsed().as_secs_f64() * 1000.0;

    let (kernel_ms, naive_ms, e2e_ms) = if let Some(rd) = &ts_read {
        let ts: Vec<u64> = ctx.read_buffer(rd, 4);
        let p = ctx.timestamp_period_ns as f64 / 1_000_000.0;
        let k = (ts[1].saturating_sub(ts[0]) as f64) * p;
        let n = (ts[3].saturating_sub(ts[2]) as f64) * p;
        (k, n, (e2e_total - n).max(k))
    } else {
        (e2e_total, 0.0, e2e_total)
    };

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &res {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (ITERS as f64) * ((nnz as f64) * 8.0 + (M as f64) * 16.0);
    let gbs = bytes / (kernel_ms * 1.0e6);
    let vram_mb = (nnz * 8 + M * 20) as f64 / (1024.0 * 1024.0);

    if naive_ms > 0.0 {
        println!(
            "EXTRA|naive_20_ms={:.3}|adaptive_20_ms={:.3}|speedup_x={:.2}",
            naive_ms, kernel_ms, naive_ms / kernel_ms
        );
    }
    println!(
        "RESULT|exercise=ex07_spmv_csr_powerlaw|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, gbs, sum, l2, res[0], res[4096], res[12345], res[M - 1]
    );
}
