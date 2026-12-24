use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const N: usize = 16_777_213; // 2^24 - 3
const BLOCK_ELEMS: usize = 512; // 256 threads * 2 elements

const SHADER: &str = r#"
struct Params {
    n: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> inp: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read_write> block_sums: array<u32>;

var<workgroup> temp: array<u32, 512>;

// Scan exclusif de Blelloch sur 512 elements par workgroup (256 threads)
@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let base = wgid.x * 512u;
    let i0 = base + tid;
    let i1 = base + tid + 256u;
    let n = params.n;

    temp[tid] = select(0u, inp[i0], i0 < n);
    temp[tid + 256u] = select(0u, inp[i1], i1 < n);

    // Up-sweep (reduction)
    var offset = 1u;
    for (var d = 256u; d > 0u; d = d >> 1u) {
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            temp[bi] = temp[bi] + temp[ai];
        }
        offset = offset << 1u;
    }

    if (tid == 0u) {
        block_sums[wgid.x] = temp[511u];
        temp[511u] = 0u;
    }

    // Down-sweep (distribution)
    for (var d = 1u; d < 512u; d = d << 1u) {
        offset = offset >> 1u;
        workgroupBarrier();
        if (tid < d) {
            let ai = offset * (2u * tid + 1u) - 1u;
            let bi = offset * (2u * tid + 2u) - 1u;
            let t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] = temp[bi] + t;
        }
    }

    workgroupBarrier();
    if (i0 < n) { out[i0] = temp[tid]; }
    if (i1 < n) { out[i1] = temp[tid + 256u]; }
}

@compute @workgroup_size(256)
fn add_offsets(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let base = wgid.x * 512u;
    let i0 = base + tid;
    let i1 = base + tid + 256u;
    let n = params.n;
    let off = inp[wgid.x];
    if (i0 < n) { out[i0] = out[i0] + off; }
    if (i1 < n) { out[i1] = out[i1] + off; }
}
"#;

fn build_input() -> Vec<u32> {
    let mut inp = vec![0u32; N];
    for i in 0..N {
        inp[i] = ((i as u32).wrapping_mul(2654435761) >> 28) & 15;
    }
    inp
}

fn checksum_scan(out: &[u32], total: u64) -> String {
    let mut h: u64 = 0xCBF29CE484222325;
    for k in 0..4096usize {
        let idx = if k == 0 {
            0
        } else if k == 4095 {
            N - 1
        } else {
            (k * 4099) % N
        };
        h = (h ^ (out[idx] as u64)).wrapping_mul(0x100000001B3);
    }
    format!("exact:{}:{:016x}", total, h)
}

fn main() {
    let ctx = GpuCtx::init();
    let inp = build_input();
    let n_b1 = (N + BLOCK_ELEMS - 1) / BLOCK_ELEMS; // 32_768
    let n_b2 = (n_b1 + BLOCK_ELEMS - 1) / BLOCK_ELEMS; // 64
    let byte_len = (N * 4) as u64;

    let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex03_shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let bgl = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
        ],
    });
    let pl_layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe_scan = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("scan"),
        layout: Some(&pl_layout),
        module: &module,
        entry_point: Some("scan_blocks"),
        compilation_options: Default::default(),
        cache: None,
    });
    let pipe_add = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("add"),
        layout: Some(&pl_layout),
        module: &module,
        entry_point: Some("add_offsets"),
        compilation_options: Default::default(),
        cache: None,
    });

    let p_n = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("p_n"),
        contents: bytemuck::bytes_of(&(N as u32)),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let p_b1 = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("p_b1"),
        contents: bytemuck::bytes_of(&(n_b1 as u32)),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let p_b2 = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("p_b2"),
        contents: bytemuck::bytes_of(&(n_b2 as u32)),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let buf_in = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("in"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let buf_s1 = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("s1"),
        size: (n_b1 * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let buf_s1_scan = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("s1_scan"),
        size: (n_b1 * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let buf_s2 = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("s2"),
        size: (n_b2 * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let buf_s2_scan = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("s2_scan"),
        size: (n_b2 * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let buf_s3 = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("s3"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mk_bg = |p: &wgpu::Buffer, i: &wgpu::Buffer, o: &wgpu::Buffer, s: &wgpu::Buffer| {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: i.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: o.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: s.as_entire_binding() },
            ],
        })
    };

    let bg_scan1 = mk_bg(&p_n, &buf_in, &buf_out, &buf_s1);
    let bg_scan2 = mk_bg(&p_b1, &buf_s1, &buf_s1_scan, &buf_s2);
    let bg_scan3 = mk_bg(&p_b2, &buf_s2, &buf_s2_scan, &buf_s3);
    let bg_add2 = mk_bg(&p_b1, &buf_s2_scan, &buf_s1_scan, &buf_s3);
    let bg_add1 = mk_bg(&p_n, &buf_s1_scan, &buf_out, &buf_s3);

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
        label: Some("ts_res"),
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

    let encode_all = |enc: &mut wgpu::CommandEncoder, with_ts: bool| {
        let ts_writes = if with_ts {
            ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            })
        } else {
            None
        };
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ex03_scan_all"),
            timestamp_writes: ts_writes,
        });
        pass.set_pipeline(&pipe_scan);
        pass.set_bind_group(0, &bg_scan1, &[]);
        pass.dispatch_workgroups(n_b1 as u32, 1, 1);
        pass.set_bind_group(0, &bg_scan2, &[]);
        pass.dispatch_workgroups(n_b2 as u32, 1, 1);
        pass.set_bind_group(0, &bg_scan3, &[]);
        pass.dispatch_workgroups(1, 1, 1);

        pass.set_pipeline(&pipe_add);
        pass.set_bind_group(0, &bg_add2, &[]);
        pass.dispatch_workgroups(n_b2 as u32, 1, 1);
        pass.set_bind_group(0, &bg_add1, &[]);
        pass.dispatch_workgroups(n_b1 as u32, 1, 1);
    };

    // Chauffe
    ctx.queue.write_buffer(&buf_in, 0, bytemuck::cast_slice(&inp));
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        encode_all(&mut enc, false);
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }

    // Mesure E2E + Kernel
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&buf_in, 0, bytemuck::cast_slice(&inp));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    encode_all(&mut enc, true);
    enc.copy_buffer_to_buffer(&buf_out, 0, &staging, 0, byte_len);
    if let Some(qs) = ts_query.as_ref() {
        enc.resolve_query_set(qs, 0..2, &ts_resolve, 0);
        enc.copy_buffer_to_buffer(&ts_resolve, 0, &ts_read, 0, 16);
    }
    let t_kern_fallback = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let out: Vec<u32> = ctx.read_buffer(&staging, N);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

    let kernel_ms = if ts_query.is_some() {
        let ts: Vec<u64> = ctx.read_buffer(&ts_read, 2);
        (ts[1].saturating_sub(ts[0]) as f64) * (ctx.timestamp_period_ns as f64) / 1_000_000.0
    } else {
        t_kern_fallback.elapsed().as_secs_f64() * 1000.0
    };

    let total = (out[N - 1] as u64) + (inp[N - 1] as u64);
    let gbs = (8.0 * N as f64) / (kernel_ms * 1.0e6);
    let vram_mb = (byte_len * 2 + (n_b1 * 8) as u64) as f64 / (1024.0 * 1024.0);
    let chk = checksum_scan(&out, total);
    println!(
        "RESULT|exercise=ex03_reduce_scan|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum={}",
        kernel_ms, e2e_ms, vram_mb, gbs, chk
    );
}
