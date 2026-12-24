use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const N: usize = 33_554_432; // 32 MiB par phase
const N_WORDS: usize = N / 4;

const SHADER: &str = r#"
struct Params {
    n_words: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> data: array<u32>;
@group(0) @binding(2) var<storage, read_write> hist: array<atomic<u32>, 256>;

var<workgroup> local_hist: array<atomic<u32>, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = lid.x;
    atomicStore(&local_hist[tid], 0u);
    workgroupBarrier();

    let stride = nwg.x * 256u;
    var i = gid.x;
    let nw = params.n_words;
    loop {
        if (i >= nw) {
            break;
        }
        let w = data[i];
        atomicAdd(&local_hist[w & 0xFFu], 1u);
        atomicAdd(&local_hist[(w >> 8u) & 0xFFu], 1u);
        atomicAdd(&local_hist[(w >> 16u) & 0xFFu], 1u);
        atomicAdd(&local_hist[(w >> 24u) & 0xFFu], 1u);
        i = i + stride;
    }

    workgroupBarrier();
    let cnt = atomicLoad(&local_hist[tid]);
    if (cnt > 0u) {
        atomicAdd(&hist[tid], cnt);
    }
}
"#;

fn build_inputs() -> (Vec<u8>, Vec<u8>) {
    let mut uni = vec![0u8; N];
    let mut hot = vec![0u8; N];
    for i in 0..N {
        let iu = i as u32;
        uni[i] = (iu.wrapping_mul(2654435761) >> 24) as u8;
        let r = iu.wrapping_mul(2246822519) >> 22;
        hot[i] = if (r % 10) != 0 {
            (r & 3) as u8
        } else {
            ((r >> 2) & 255) as u8
        };
    }
    (uni, hot)
}

fn main() {
    let ctx = GpuCtx::init();
    let (uni, hot) = build_inputs();
    let byte_len = N as u64;

    let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex04_shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex04_pipeline"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let params_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&(N_WORDS as u32)),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let buf_uni = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uni"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_hot = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hot"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_ha = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ha"),
        size: 256 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_hb = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hb"),
        size: 256 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let stg_a = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stg_a"),
        size: 256 * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let stg_b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stg_b"),
        size: 256 * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bg_a = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_a"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_uni.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_ha.as_entire_binding() },
        ],
    });
    let bg_b = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_b"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_hot.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_hb.as_entire_binding() },
        ],
    });

    let ts_query = if ctx.has_timestamps {
        Some(ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 4,
        }))
    } else {
        None
    };
    let ts_resolve = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ts_res"),
        size: 32,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let ts_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ts_read"),
        size: 32,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let zeros = [0u32; 256];
    let workgroups = 2048u32;

    // Chauffe
    ctx.queue.write_buffer(&buf_uni, 0, &uni);
    ctx.queue.write_buffer(&buf_ha, 0, bytemuck::cast_slice(&zeros));
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg_a, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }

    // Mesure E2E + Kernel (Phase A + Phase B)
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&buf_uni, 0, &uni);
    ctx.queue.write_buffer(&buf_hot, 0, &hot);
    ctx.queue.write_buffer(&buf_ha, 0, bytemuck::cast_slice(&zeros));
    ctx.queue.write_buffer(&buf_hb, 0, bytemuck::cast_slice(&zeros));

    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let ts_w = ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("phase_a"),
            timestamp_writes: ts_w,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg_a, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    {
        let ts_w = ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(2),
            end_of_pass_write_index: Some(3),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("phase_b"),
            timestamp_writes: ts_w,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg_b, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    enc.copy_buffer_to_buffer(&buf_ha, 0, &stg_a, 0, 256 * 4);
    enc.copy_buffer_to_buffer(&buf_hb, 0, &stg_b, 0, 256 * 4);
    if let Some(qs) = ts_query.as_ref() {
        enc.resolve_query_set(qs, 0..4, &ts_resolve, 0);
        enc.copy_buffer_to_buffer(&ts_resolve, 0, &ts_read, 0, 32);
    }
    let t_kern_fallback = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let hist_a: Vec<u32> = ctx.read_buffer(&stg_a, 256);
    let hist_b: Vec<u32> = ctx.read_buffer(&stg_b, 256);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

    let (uni_ms, hot_ms) = if ts_query.is_some() {
        let ts: Vec<u64> = ctx.read_buffer(&ts_read, 4);
        let p = ctx.timestamp_period_ns as f64 / 1_000_000.0;
        (
            (ts[1].saturating_sub(ts[0]) as f64) * p,
            (ts[3].saturating_sub(ts[2]) as f64) * p,
        )
    } else {
        let tot = t_kern_fallback.elapsed().as_secs_f64() * 1000.0;
        (tot * 0.5, tot * 0.5)
    };
    let kernel_ms = uni_ms + hot_ms;

    let mut h: u64 = 0xCBF29CE484222325;
    let mut sum_a: u64 = 0;
    let mut sum_b: u64 = 0;
    for &c in &hist_a {
        sum_a += c as u64;
        h = (h ^ (c as u64)).wrapping_mul(0x100000001B3);
    }
    for &c in &hist_b {
        sum_b += c as u64;
        h = (h ^ (c as u64)).wrapping_mul(0x100000001B3);
    }
    let gbs = (2.0 * N as f64) / (kernel_ms * 1.0e6);
    let vram_mb = (byte_len * 2) as f64 / (1024.0 * 1024.0);
    println!("EXTRA|uniform_ms={:.3}|hotspot_ms={:.3}", uni_ms, hot_ms);
    println!(
        "RESULT|exercise=ex04_histogram_atomics|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=exact:{}:{}:{}:{:016x}",
        kernel_ms, e2e_ms, vram_mb, gbs, sum_a, sum_b, hist_b[0], h
    );
}
