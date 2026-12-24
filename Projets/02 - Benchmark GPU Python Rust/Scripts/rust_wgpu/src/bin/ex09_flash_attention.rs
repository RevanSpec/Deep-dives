use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const BH: usize = 16;
const T: usize = 2048;
const D: usize = 64;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnParams {
    seq_len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

const SHADER: &str = r#"
struct AttnParams {
    seq_len: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;

// Online-Softmax FlashAttention portable WGSL sans spill de tableaux locaux :
// 256 threads = 8 lignes Q par workgroup (32 threads/ligne x 2 dims/thread = 64 -> 4 registres scalaires !)
var<workgroup> sk: array<f32, 2048>;
var<workgroup> sv: array<f32, 2048>;
var<workgroup> sdot: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let seq_len = params.seq_len;
    let h = wid.y;
    let tx = lid.x;
    let row_in_wg = tx >> 5u;
    let lane = tx & 31u;
    let q_row = wid.x * 8u + row_in_wg;
    let head_off = h * seq_len * 64u;

    var q0: f32 = 0.0;
    var q1: f32 = 0.0;
    if (q_row < seq_len) {
        let qb = head_off + q_row * 64u;
        q0 = Q[qb + lane];
        q1 = Q[qb + lane + 32u];
    }

    var o0: f32 = 0.0;
    var o1: f32 = 0.0;
    var m_i: f32 = -1.0e30;
    var l_i: f32 = 0.0;

    let max_q = min(wid.x * 8u + 7u, seq_len - 1u);
    let num_tiles = (max_q + 32u) / 32u;
    let rbase = row_in_wg * 32u;

    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let j0 = tile * 32u;
        for (var idx: u32 = tx; idx < 2048u; idx = idx + 256u) {
            let r = idx >> 6u;
            let d = idx & 63u;
            let gj = j0 + r;
            if (gj < seq_len) {
                let off = head_off + gj * 64u + d;
                sk[idx] = K[off];
                sv[idx] = V[off];
            } else {
                sk[idx] = 0.0;
                sv[idx] = 0.0;
            }
        }
        workgroupBarrier();

        let tile_end = min(32u, max_q - j0 + 1u);
        for (var kc: u32 = 0u; kc < tile_end; kc = kc + 1u) {
            let kbase = kc * 64u;
            sdot[tx] = q0 * sk[kbase + lane] + q1 * sk[kbase + lane + 32u];
            workgroupBarrier();
            if (lane < 16u) { sdot[tx] = sdot[tx] + sdot[tx + 16u]; }
            workgroupBarrier();
            if (lane < 8u) { sdot[tx] = sdot[tx] + sdot[tx + 8u]; }
            workgroupBarrier();
            if (lane < 4u) { sdot[tx] = sdot[tx] + sdot[tx + 4u]; }
            workgroupBarrier();
            if (lane < 2u) { sdot[tx] = sdot[tx] + sdot[tx + 2u]; }
            workgroupBarrier();
            let dot = sdot[rbase] + sdot[rbase + 1u];

            if (q_row < seq_len && (j0 + kc) <= q_row) {
                let score = dot * 0.125;
                let m_new = max(m_i, score);
                let alpha = exp(m_i - m_new);
                let p = exp(score - m_new);
                l_i = l_i * alpha + p;
                o0 = o0 * alpha + p * sv[kbase + lane];
                o1 = o1 * alpha + p * sv[kbase + lane + 32u];
                m_i = m_new;
            }
            workgroupBarrier();
        }
    }

    if (q_row < seq_len) {
        let inv_l = 1.0 / l_i;
        let ob = head_off + q_row * 64u;
        O[ob + lane] = o0 * inv_l;
        O[ob + lane + 32u] = o1 * inv_l;
    }
}
"#;

fn build_qkv() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = BH * T * D;
    let mut q = vec![0.0f32; total];
    let mut k = vec![0.0f32; total];
    let mut v = vec![0.0f32; total];
    for h in 0..BH {
        for t in 0..T {
            let outlier = t % 127 == 0;
            let base = (h * T + t) * D;
            for d in 0..D {
                let idx = (base + d) as u32;
                let mut qv = ((idx.wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.015;
                let mut kv = ((idx.wrapping_mul(2246822519) >> 24) as i32 - 128) as f32 * 0.015;
                let vv = ((idx.wrapping_mul(3266489917) >> 24) as i32 - 128) as f32 * 0.015;
                if outlier && d < 8 {
                    qv *= 4.0;
                    kv *= 4.0;
                }
                q[base + d] = qv;
                k[base + d] = kv;
                v[base + d] = vv;
            }
        }
    }
    (q, k, v)
}

fn main() {
    let ctx = GpuCtx::init();
    let (q, k, v) = build_qkv();
    let total = BH * T * D;
    let byte_len = (total * 4) as u64;

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex09_flash_attn"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex09_pipe"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&AttnParams { seq_len: T as u32, _p0: 0, _p1: 0, _p2: 0 }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let mk_in = || ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: byte_len, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let b_q = mk_in();
    let b_k = mk_in();
    let b_v = mk_in();
    let b_o = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: byte_len, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let b_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: byte_len, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });

    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_q.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_k.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_v.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: b_o.as_entire_binding() },
        ],
    });

    let qset = ctx.has_timestamps.then(|| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 }));
    let ts_res = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }));
    let ts_rd = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));

    let gx = (T as u32) / 8;
    let gy = BH as u32;

    // Chauffe
    ctx.queue.write_buffer(&b_q, 0, bytemuck::cast_slice(&q));
    ctx.queue.write_buffer(&b_k, 0, bytemuck::cast_slice(&k));
    ctx.queue.write_buffer(&b_v, 0, bytemuck::cast_slice(&v));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&b_q, 0, bytemuck::cast_slice(&q));
    ctx.queue.write_buffer(&b_k, 0, bytemuck::cast_slice(&k));
    ctx.queue.write_buffer(&b_v, 0, bytemuck::cast_slice(&v));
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
        pass.dispatch_workgroups(gx, gy, 1);
    }
    if let (Some(qs), Some(res), Some(rd)) = (&qset, &ts_res, &ts_rd) {
        enc.resolve_query_set(qs, 0..2, res, 0);
        enc.copy_buffer_to_buffer(res, 0, rd, 0, 16);
    }
    enc.copy_buffer_to_buffer(&b_o, 0, &b_read, 0, byte_len);
    let t_k = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let out: Vec<f32> = ctx.read_buffer(&b_read, total);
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
    for &x in &out {
        let xf = x as f64;
        sum += xf;
        sum_sq += xf * xf;
    }
    let l2 = sum_sq.sqrt();
    let flops = 2.0 * (BH as f64) * (T as f64) * (T as f64) * (D as f64);
    let tflops = flops / (kernel_ms * 1.0e9);
    let vram_mb = (byte_len * 4) as f64 / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex09_flash_attention|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=TFLOP/s|metric_val={:.4}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, tflops, l2, sum, out[0], out[1024 * D + 31], out[((BH - 1) * T + (T - 1)) * D + (D - 1)]
    );
}
