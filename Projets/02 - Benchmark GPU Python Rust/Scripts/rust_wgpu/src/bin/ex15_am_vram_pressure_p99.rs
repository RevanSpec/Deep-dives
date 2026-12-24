use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const RESIDENT_CHUNKS: usize = 16; // 16 x 128 MiB = 2048 MiB (2.0 GiB resident)
const RESIDENT_CHUNK_BYTES: u64 = 128 * 1024 * 1024;
const RING: usize = 12;
const STEPS: usize = 120;
const SIZES_MB: [usize; 8] = [8, 32, 96, 16, 128, 24, 64, 48];
const CHK_N: usize = 65_536;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ChurnU {
    n: u32,
    seed: u32,
    _p0: u32,
    _p1: u32,
}

const SHADER: &str = r#"
struct ChurnU { n: u32, seed: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> u: ChurnU;
@group(0) @binding(1) var<storage, read> resident: array<f32>;
@group(0) @binding(2) var<storage, read_write> buf: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let rv = resident[0];
    let stride = nwg.x * 256u;
    var i = gid.x;
    while (i < u.n) {
        let h = ((i * 2654435761u) ^ u.seed) >> 24u;
        buf[i] = f32(h) * 0.001 + rv;
        i = i + stride;
    }
}
"#;

fn main() {
    let ctx = GpuCtx::init();
    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex15_churn"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex15_pipe"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    // 2.0 GiB resident en VRAM (16 x 128 MiB pour respecter max_storage_buffer_binding_size)
    let residents: Vec<wgpu::Buffer> = (0..RESIDENT_CHUNKS)
        .map(|_| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("resident"),
                size: RESIDENT_CHUNK_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
        .collect();
    ctx.queue.write_buffer(&residents[0], 0, bytemuck::bytes_of(&0.25f32));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    let b_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("chk_read"),
        size: (CHK_N * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut ring: Vec<Option<wgpu::Buffer>> = (0..RING).map(|_| None).collect();
    let mut ring_bytes = [0usize; RING];
    let mut cur_bytes: usize = (RESIDENT_CHUNKS as usize) * (RESIDENT_CHUNK_BYTES as usize);
    let mut peak_bytes: usize = cur_bytes;
    let mut lats = Vec::with_capacity(STEPS);

    let t_total = Instant::now();
    for s in 0..STEPS {
        let ts = Instant::now();
        let slot = s % RING;
        if let Some(old) = ring[slot].take() {
            old.destroy();
            cur_bytes -= ring_bytes[slot];
            ring_bytes[slot] = 0;
        }
        let sz_mb = SIZES_MB[(s * 5 + 3) % 8];
        let n_elems = sz_mb * 262_144;
        let bytes = (n_elems * 4) as u64;
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        cur_bytes += bytes as usize;
        ring_bytes[slot] = bytes as usize;
        if cur_bytes > peak_bytes {
            peak_bytes = cur_bytes;
        }

        let seed = (s as u32).wrapping_mul(2246822519);
        let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&ChurnU { n: n_elems as u32, seed, _p0: 0, _p1: 0 }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: residents[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf.as_entire_binding() },
            ],
        });

        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(256, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        ring[slot] = Some(buf);
        lats.push(ts.elapsed().as_secs_f64() * 1000.0);
    }
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let last_buf = ring[(STEPS - 1) % RING].as_ref().unwrap();
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(last_buf, 0, &b_read, 0, (CHK_N * 4) as u64);
    ctx.queue.submit(Some(enc.finish()));
    let sample: Vec<f32> = ctx.read_buffer(&b_read, CHK_N);
    let e2e_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &sample {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();

    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = lats[STEPS / 2];
    let p99 = lats[(STEPS * 99) / 100];
    let max_l = *lats.last().unwrap();
    let ops_s = (STEPS as f64) * 1000.0 / total_ms;
    let vram_mb = peak_bytes as f64 / (1024.0 * 1024.0);

    println!("EXTRA|p50_ms={:.3}|p99_ms={:.3}|max_ms={:.3}", p50, p99, max_l);
    println!(
        "RESULT|exercise=ex15_am_vram_pressure_p99|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=ops/s|metric_val={:.2}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        total_ms, e2e_ms, vram_mb, ops_s, l2, sum, sample[0], sample[CHK_N / 2], sample[CHK_N - 1]
    );
}
