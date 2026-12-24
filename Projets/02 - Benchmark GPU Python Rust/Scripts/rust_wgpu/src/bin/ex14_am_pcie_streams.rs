use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;

const TOTAL_N: usize = 16_777_216; // 64 MiB
const CHUNKS: usize = 16;
const CHUNK_N: usize = TOTAL_N / CHUNKS; // 4 MiB
const RING: usize = 4;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&inp)) {
        return;
    }
    var v = inp[i];
    for (var it: u32 = 0u; it < 16u; it = it + 1u) {
        v = v * 0.92 + 0.08 * sin(v * 1.5 + 0.3);
    }
    out_buf[i] = v;
}
"#;

fn build_input() -> Vec<f32> {
    let mut inp = vec![0.0f32; TOTAL_N];
    for i in 0..TOTAL_N {
        inp[i] = (((i as u32).wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.02;
    }
    inp
}

fn main() {
    let ctx = GpuCtx::init();
    let inp = build_input();

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex14_stream"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex14_pipe"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    // Ring de 4 slots (pipelining staging + soumissions par chunk)
    let chunk_bytes = (CHUNK_N * 4) as u64;
    let d_in_r: Vec<_> = (0..RING).map(|_| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: chunk_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    })).collect();
    let d_out_r: Vec<_> = (0..RING).map(|_| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: chunk_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    })).collect();
    let r_read: Vec<_> = (0..RING).map(|_| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: chunk_bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    })).collect();
    let bgs_r: Vec<_> = (0..RING).map(|s| ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: d_in_r[s].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: d_out_r[s].as_entire_binding() },
        ],
    })).collect();

    // Buffers monolithiques pour la sonde synchrone naive
    let total_bytes = (TOTAL_N * 4) as u64;
    let b_full_in = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: total_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let b_full_out = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: total_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let b_full_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: total_bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let bg_full = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_full_in.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_full_out.as_entire_binding() },
        ],
    });

    let wg_chunk = (CHUNK_N / 256) as u32;
    let wg_full = (TOTAL_N / 256) as u32; // 65536 > 65535 -> utiliser 32768 x 2? Wait: 16_777_216 / 256 = 65536!
    // Attention limite 65535 : utiliser 4096 x 16 = 65536? Non, notre shader utilise gid.x! Donc sur full on lance 16 chunks dans 1 pass ou on limite a 4096!
    let _ = wg_full;

    // Chauffe des 4 slots du ring (echauffe le staging belt interne de wgpu)
    for s in 0..RING {
        ctx.queue.write_buffer(&d_in_r[s], 0, bytemuck::cast_slice(&inp[..CHUNK_N]));
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bgs_r[s], &[]);
            pass.dispatch_workgroups(wg_chunk, 1, 1);
        }
        enc.copy_buffer_to_buffer(&d_out_r[s], 0, &r_read[s], 0, chunk_bytes);
        ctx.queue.submit(Some(enc.finish()));
        let _: Vec<f32> = ctx.read_buffer(&r_read[s], CHUNK_N);
    }

    // 1) Mesure principale : Pipeline 4-slot ring asynchrone (poll non-bloquant par slot)
    let mut out_pipe = vec![0.0f32; TOTAL_N];
    let mut inflight: [Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>; RING] = Default::default();
    let mut inflight_chunk: [usize; RING] = [0; RING];

    let t_pipe = Instant::now();
    for c in 0..CHUNKS {
        let s = c % RING;
        if let Some(rx) = inflight[s].take() {
            loop {
                match rx.try_recv() {
                    Ok(res) => { res.unwrap(); break; }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        let _ = ctx.device.poll(wgpu::PollType::Poll);
                    }
                    Err(e) => panic!("map_async recv error: {:?}", e),
                }
            }
            let prev_c = inflight_chunk[s];
            {
                let view = r_read[s].slice(..).get_mapped_range().unwrap();
                out_pipe[prev_c * CHUNK_N..(prev_c + 1) * CHUNK_N].copy_from_slice(bytemuck::cast_slice(&view));
            }
            r_read[s].unmap();
        }
        ctx.queue.write_buffer(&d_in_r[s], 0, bytemuck::cast_slice(&inp[c * CHUNK_N..(c + 1) * CHUNK_N]));
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bgs_r[s], &[]);
            pass.dispatch_workgroups(wg_chunk, 1, 1);
        }
        enc.copy_buffer_to_buffer(&d_out_r[s], 0, &r_read[s], 0, chunk_bytes);
        ctx.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        r_read[s].slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        inflight[s] = Some(rx);
        inflight_chunk[s] = c;
    }
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    for s in 0..RING {
        if let Some(rx) = inflight[s].take() {
            rx.recv().unwrap().unwrap();
            let prev_c = inflight_chunk[s];
            {
                let view = r_read[s].slice(..).get_mapped_range().unwrap();
                out_pipe[prev_c * CHUNK_N..(prev_c + 1) * CHUNK_N].copy_from_slice(bytemuck::cast_slice(&view));
            }
            r_read[s].unmap();
        }
    }
    let pipelined_ms = t_pipe.elapsed().as_secs_f64() * 1000.0;

    // 2) Sonde EXTRA : Transfert synchrone naif chunk-par-chunk (sans recouvrement)
    let _ = bg_full;
    let _ = b_full_read;
    let mut out_sync = vec![0.0f32; TOTAL_N];
    let t_sync = Instant::now();
    for c in 0..CHUNKS {
        ctx.queue.write_buffer(&d_in_r[0], 0, bytemuck::cast_slice(&inp[c * CHUNK_N..(c + 1) * CHUNK_N]));
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bgs_r[0], &[]);
            pass.dispatch_workgroups(wg_chunk, 1, 1);
        }
        enc.copy_buffer_to_buffer(&d_out_r[0], 0, &r_read[0], 0, chunk_bytes);
        ctx.queue.submit(Some(enc.finish()));
        let chunk_out: Vec<f32> = ctx.read_buffer(&r_read[0], CHUNK_N);
        out_sync[c * CHUNK_N..(c + 1) * CHUNK_N].copy_from_slice(&chunk_out);
    }
    let sync_ms = t_sync.elapsed().as_secs_f64() * 1000.0;
    let _ = out_sync[0];

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &out_pipe {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = 2.0 * (TOTAL_N as f64) * 4.0;
    let gbs = bytes / (pipelined_ms * 1.0e6);
    let vram_mb = (RING as u64 * 2 * chunk_bytes) as f64 / (1024.0 * 1024.0);

    println!(
        "EXTRA|sync_pageable_ms={:.3}|pipelined_ms={:.3}|overlap_gain_x={:.2}",
        sync_ms, pipelined_ms, sync_ms / pipelined_ms
    );
    println!(
        "RESULT|exercise=ex14_am_pcie_streams|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        pipelined_ms, pipelined_ms, vram_mb, gbs, l2, sum, out_pipe[0], out_pipe[TOTAL_N / 2], out_pipe[TOTAL_N - 1]
    );
}
