use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;

const N: usize = 4096;
const LAUNCHES: usize = 10_000;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> b_vec: array<f32>;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> a_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < 4096u) {
        y_out[i] = b_vec[i] + x_in[i] * a_vec[i];
    }
}
"#;

fn main() {
    let ctx = GpuCtx::init();
    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex13_micro"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex13_pipe"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let mut x0 = vec![0.0f32; N];
    let a = vec![0.9995f32; N];
    let mut b = vec![0.0f32; N];
    for i in 0..N {
        x0[i] = 0.5 + ((i & 31) as f32) * 0.01;
        b[i] = 0.001 + ((i % 17) as f32) * 0.0001;
    }

    let byte_len = (N * 4) as u64;
    let mk_buf = |extra: wgpu::BufferUsages| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: byte_len, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra, mapped_at_creation: false,
    });
    let b_x = mk_buf(wgpu::BufferUsages::COPY_SRC);
    let b_y = mk_buf(wgpu::BufferUsages::COPY_SRC);
    let b_a = mk_buf(wgpu::BufferUsages::empty());
    let b_b = mk_buf(wgpu::BufferUsages::empty());
    let b_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: byte_len, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });

    let mk_bg = |xin: &wgpu::Buffer, yout: &wgpu::Buffer| ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: xin.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: yout.as_entire_binding() },
        ],
    });
    let bg_xy = mk_bg(&b_x, &b_y);
    let bg_yx = mk_bg(&b_y, &b_x);

    // Chauffe (100 dispatches)
    ctx.queue.write_buffer(&b_x, 0, bytemuck::cast_slice(&x0));
    ctx.queue.write_buffer(&b_a, 0, bytemuck::cast_slice(&a));
    ctx.queue.write_buffer(&b_b, 0, bytemuck::cast_slice(&b));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        for k in 0..100 {
            pass.set_bind_group(0, if k % 2 == 0 { &bg_xy } else { &bg_yx }, &[]);
            pass.dispatch_workgroups((N / 256) as u32, 1, 1);
        }
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure principale : 10 000 dispatches enregistres dans 1 Command Buffer Vulkan natif
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&b_x, 0, bytemuck::cast_slice(&x0));
    ctx.queue.write_buffer(&b_a, 0, bytemuck::cast_slice(&a));
    ctx.queue.write_buffer(&b_b, 0, bytemuck::cast_slice(&b));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    let t_k = Instant::now();
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        // Transitions READ_WRITE <-> READ_ONLY inserees automatiquement par wgpu entre bg_xy et bg_yx
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        for k in 0..LAUNCHES {
            pass.set_bind_group(0, if k % 2 == 0 { &bg_xy } else { &bg_yx }, &[]);
            pass.dispatch_workgroups((N / 256) as u32, 1, 1);
        }
    }
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    let kernel_ms = t_k.elapsed().as_secs_f64() * 1000.0;

    let mut enc_rd = ctx.device.create_command_encoder(&Default::default());
    enc_rd.copy_buffer_to_buffer(&b_x, 0, &b_read, 0, byte_len);
    ctx.queue.submit(Some(enc_rd.finish()));
    let out: Vec<f32> = ctx.read_buffer(&b_read, N);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &out {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let k_launches_s = (LAUNCHES as f64) / kernel_ms;
    let us_per = (kernel_ms * 1000.0) / (LAUNCHES as f64);
    let vram_mb = (byte_len * 4) as f64 / (1024.0 * 1024.0);

    println!("EXTRA|us_per_launch={:.3}", us_per);
    println!(
        "RESULT|exercise=ex13_am_launch_overhead|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=kLaunches/s|metric_val={:.2}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        kernel_ms, e2e_ms, vram_mb, k_launches_s, l2, sum, out[0], out[N / 2], out[N - 1]
    );
}
