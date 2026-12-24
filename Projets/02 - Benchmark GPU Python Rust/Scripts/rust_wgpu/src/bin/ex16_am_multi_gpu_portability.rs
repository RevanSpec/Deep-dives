use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const W: usize = 4096;
const H: usize = 2048;
const N: usize = W * H;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ImgU {
    w: u32,
    h: u32,
    n: u32,
    _pad: u32,
}

const SHADER: &str = r#"
struct ImgU { w: u32, h: u32, n: u32, _pad: u32 }
@group(0) @binding(0) var<uniform> u: ImgU;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(16, 16)
fn blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = i32(gid.x);
    let r = i32(gid.y);
    let w = i32(u.w);
    let h = i32(u.h);
    if (c >= w || r >= h) { return; }
    let row = r * w;
    let cm2 = max(c - 2, 0);
    let cm1 = max(c - 1, 0);
    let cp1 = min(c + 1, w - 1);
    let cp2 = min(c + 2, w - 1);
    dst[row + c] = 0.0625 * src[row + cm2]
        + 0.25 * src[row + cm1]
        + 0.375 * src[row + c]
        + 0.25 * src[row + cp1]
        + 0.0625 * src[row + cp2];
}

@compute @workgroup_size(16, 16)
fn blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = i32(gid.x);
    let r = i32(gid.y);
    let w = i32(u.w);
    let h = i32(u.h);
    if (c >= w || r >= h) { return; }
    let rm2 = max(r - 2, 0) * w;
    let rm1 = max(r - 1, 0) * w;
    let rc = r * w;
    let rp1 = min(r + 1, h - 1) * w;
    let rp2 = min(r + 2, h - 1) * w;
    dst[rc + c] = 0.0625 * src[rm2 + c]
        + 0.25 * src[rm1 + c]
        + 0.375 * src[rc + c]
        + 0.25 * src[rp1 + c]
        + 0.0625 * src[rp2 + c];
}

@compute @workgroup_size(256)
fn aces_gamma(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n) { return; }
    let x = src[i];
    let m = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    dst[i] = pow(m, 0.45454545);
}
"#;

fn build_hdr() -> Vec<f32> {
    let mut img = vec![0.0f32; N];
    let scale = 4.0f32 / 4096.0f32;
    for i in 0..N {
        img[i] = (((i as u32).wrapping_mul(2654435761) >> 20) as f32) * scale;
    }
    img
}

fn run_on_ctx(ctx: &GpuCtx, img: &[f32]) -> (f64, f64, Vec<f32>) {
    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex16_hdr"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let mk_pipe = |ep: &str| ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(ep), layout: None, module: &shader, entry_point: Some(ep), compilation_options: Default::default(), cache: None,
    });
    let p_bh = mk_pipe("blur_h");
    let p_bv = mk_pipe("blur_v");
    let p_ac = mk_pipe("aces_gamma");

    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&ImgU { w: W as u32, h: H as u32, n: N as u32, _pad: 0 }),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let byte_len = (N * 4) as u64;
    let mk_buf = |usage: wgpu::BufferUsages| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: byte_len, usage, mapped_at_creation: false,
    });
    let b_in = mk_buf(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
    let b_t1 = mk_buf(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let b_t2 = mk_buf(wgpu::BufferUsages::STORAGE);
    let b_read = mk_buf(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);

    let mk_bg = |p: &wgpu::ComputePipeline, s: &wgpu::Buffer, d: &wgpu::Buffer| ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &p.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: s.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: d.as_entire_binding() },
        ],
    });
    let bg_bh = mk_bg(&p_bh, &b_in, &b_t1);
    let bg_bv = mk_bg(&p_bv, &b_t1, &b_t2);
    let bg_ac = mk_bg(&p_ac, &b_t2, &b_t1);

    let qset = ctx.has_timestamps.then(|| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 }));
    let ts_res = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }));
    let ts_rd = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));

    let gx = (W / 16) as u32;
    let gy = (H / 16) as u32;
    let wg1d = (N / 256) as u32; // 32768 < 65535

    // Chauffe
    ctx.queue.write_buffer(&b_in, 0, bytemuck::cast_slice(img));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&p_bh); pass.set_bind_group(0, &bg_bh, &[]); pass.dispatch_workgroups(gx, gy, 1);
        pass.set_pipeline(&p_bv); pass.set_bind_group(0, &bg_bv, &[]); pass.dispatch_workgroups(gx, gy, 1);
        pass.set_pipeline(&p_ac); pass.set_bind_group(0, &bg_ac, &[]); pass.dispatch_workgroups(wg1d, 1, 1);
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&b_in, 0, bytemuck::cast_slice(img));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: qset.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1),
            }),
        });
        pass.set_pipeline(&p_bh); pass.set_bind_group(0, &bg_bh, &[]); pass.dispatch_workgroups(gx, gy, 1);
        pass.set_pipeline(&p_bv); pass.set_bind_group(0, &bg_bv, &[]); pass.dispatch_workgroups(gx, gy, 1);
        pass.set_pipeline(&p_ac); pass.set_bind_group(0, &bg_ac, &[]); pass.dispatch_workgroups(wg1d, 1, 1);
    }
    if let (Some(qs), Some(res), Some(rd)) = (&qset, &ts_res, &ts_rd) {
        enc.resolve_query_set(qs, 0..2, res, 0);
        enc.copy_buffer_to_buffer(res, 0, rd, 0, 16);
    }
    enc.copy_buffer_to_buffer(&b_t1, 0, &b_read, 0, byte_len);
    let t_k = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let out: Vec<f32> = ctx.read_buffer(&b_read, N);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    let fallback_ms = t_k.elapsed().as_secs_f64() * 1000.0;

    let kernel_ms = if let Some(rd) = &ts_rd {
        let ts: Vec<u64> = ctx.read_buffer(rd, 2);
        (ts[1].saturating_sub(ts[0]) as f64) * (ctx.timestamp_period_ns as f64) / 1_000_000.0
    } else {
        fallback_ms
    };
    (kernel_ms, e2e_ms, out)
}

fn main() {
    let img = build_hdr();

    // 1) Execution principale sur GPU discret (NVIDIA RTX A1000)
    let dgpu_ctx = GpuCtx::init();
    let (kernel_ms, e2e_ms, out) = run_on_ctx(&dgpu_ctx, &img);

    // 2) Sonde EXTRA multi-constructeur : MEME binaire + MEMES shaders WGSL sur Intel UHD iGPU !
    if let Some(igpu_ctx) = GpuCtx::init_for_query("intel") {
        let (igpu_k, igpu_e, igpu_out) = run_on_ctx(&igpu_ctx, &img);
        // Verifier la coherence inter-constructeur NVIDIA vs Intel
        let diff = (out[(H / 2) * W + (W / 2)] - igpu_out[(H / 2) * W + (W / 2)]).abs();
        assert!(diff < 1e-3, "Divergence NVIDIA vs Intel: {}", diff);
        println!(
            "EXTRA|igpu_kernel_ms={:.3}|igpu_e2e_ms={:.3}|dgpu_vs_igpu_x={:.2}",
            igpu_k, igpu_e, igpu_k / kernel_ms
        );
    }

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &out {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = 3.0 * 2.0 * (N as f64) * 4.0;
    let gbs = bytes / (kernel_ms * 1.0e6);
    let vram_mb = (3 * N * 4) as f64 / (1024.0 * 1024.0);

    println!(
        "RESULT|exercise=ex16_am_multi_gpu_portability|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, gbs, l2, sum, out[0], out[(H / 2) * W + (W / 2)], out[N - 1]
    );
}
