use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const N: usize = 2049; // 2048 + 1

// Tuilage registres 4x4 + memoire partagee 64x16 / 16x64 (workgroup 16x16 = 256 threads)
const SHADER: &str = r#"
struct Params {
    n: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

var<workgroup> asub: array<f32, 1024>; // 64 x 16
var<workgroup> bsub: array<f32, 1024>; // 16 x 64

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = params.n;
    let tx = lid.x; // 0..15
    let ty = lid.y; // 0..15
    let tid = ty * 16u + tx; // 0..255

    let row_base = wgid.y * 64u + ty * 4u;
    let col_base = wgid.x * 64u + tx * 4u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let num_tiles = (n + 15u) / 16u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * 16u;

        // Chaque thread charge 4 elements de As (64 x 16) et 4 elements de Bs (16 x 64)
        let a_row0 = tid / 16u; // 0..15
        let a_col = tid % 16u;  // 0..15
        for (var i = 0u; i < 4u; i = i + 1u) {
            let lr = a_row0 + i * 16u;
            let gr = wgid.y * 64u + lr;
            let gk = k_base + a_col;
            var val = 0.0;
            if (gr < n && gk < n) {
                val = a[gr * n + gk];
            }
            asub[lr * 16u + a_col] = val;
        }

        let b_row0 = tid / 64u; // 0..3
        let b_col = tid % 64u;  // 0..63
        for (var i = 0u; i < 4u; i = i + 1u) {
            let lk = b_row0 + i * 4u;
            let gk = k_base + lk;
            let gc = wgid.x * 64u + b_col;
            var val = 0.0;
            if (gk < n && gc < n) {
                val = b[gk * n + gc];
            }
            bsub[lk * 64u + b_col] = val;
        }

        workgroupBarrier();

        for (var k = 0u; k < 16u; k = k + 1u) {
            let a0 = asub[(ty * 4u + 0u) * 16u + k];
            let a1 = asub[(ty * 4u + 1u) * 16u + k];
            let a2 = asub[(ty * 4u + 2u) * 16u + k];
            let a3 = asub[(ty * 4u + 3u) * 16u + k];

            let b_off = k * 64u + tx * 4u;
            let bv = vec4<f32>(bsub[b_off], bsub[b_off + 1u], bsub[b_off + 2u], bsub[b_off + 3u]);

            acc0 = fma(vec4<f32>(a0), bv, acc0);
            acc1 = fma(vec4<f32>(a1), bv, acc1);
            acc2 = fma(vec4<f32>(a2), bv, acc2);
            acc3 = fma(vec4<f32>(a3), bv, acc3);
        }

        workgroupBarrier();
    }

    let rows = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gr = row_base + dr;
        if (gr < n) {
            let rv = rows[dr];
            if (col_base + 0u < n) { c[gr * n + col_base + 0u] = rv.x; }
            if (col_base + 1u < n) { c[gr * n + col_base + 1u] = rv.y; }
            if (col_base + 2u < n) { c[gr * n + col_base + 2u] = rv.z; }
            if (col_base + 3u < n) { c[gr * n + col_base + 3u] = rv.w; }
        }
    }
}
"#;

fn build_matrices() -> (Vec<f32>, Vec<f32>) {
    let mut a = vec![0.0f32; N * N];
    let mut b = vec![0.0f32; N * N];
    for r in 0..N {
        let row = r * N;
        for c in 0..N {
            a[row + c] = (((r * 31 + c * 17) % 97) as i32 - 48) as f32 * 0.01;
            b[row + c] = (((r * 13 + c * 29) % 89) as i32 - 44) as f32 * 0.01;
        }
    }
    (a, b)
}

fn main() {
    let ctx = GpuCtx::init();
    let (a, b) = build_matrices();
    let byte_len = (N * N * 4) as u64;

    let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex02_shader"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ex02_pipeline"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let params_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("params"),
        contents: bytemuck::bytes_of(&(N as u32)),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let buf_a = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("a"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("b"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let buf_c = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("c"),
        size: byte_len,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_c.as_entire_binding() },
        ],
    });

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
        label: Some("ts_resolve"),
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

    let grid = ((N + 63) / 64) as u32;

    // Chauffe GPU
    ctx.queue.write_buffer(&buf_a, 0, bytemuck::cast_slice(&a));
    ctx.queue.write_buffer(&buf_b, 0, bytemuck::cast_slice(&b));
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(grid, grid, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }

    // Mesure E2E + Kernel
    let t_e2e = Instant::now();
    ctx.queue.write_buffer(&buf_a, 0, bytemuck::cast_slice(&a));
    ctx.queue.write_buffer(&buf_b, 0, bytemuck::cast_slice(&b));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    {
        let ts_writes = ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ex02_pass"),
            timestamp_writes: ts_writes,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(grid, grid, 1);
    }
    enc.copy_buffer_to_buffer(&buf_c, 0, &staging, 0, byte_len);
    if let Some(qs) = ts_query.as_ref() {
        enc.resolve_query_set(qs, 0..2, &ts_resolve, 0);
        enc.copy_buffer_to_buffer(&ts_resolve, 0, &ts_read, 0, 16);
    }
    let t_kern_fallback = Instant::now();
    ctx.queue.submit(Some(enc.finish()));
    let c: Vec<f32> = ctx.read_buffer(&staging, N * N);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;

    let kernel_ms = if ts_query.is_some() {
        let ts: Vec<u64> = ctx.read_buffer(&ts_read, 2);
        (ts[1].saturating_sub(ts[0]) as f64) * (ctx.timestamp_period_ns as f64) / 1_000_000.0
    } else {
        t_kern_fallback.elapsed().as_secs_f64() * 1000.0
    };

    let mut sum_sq = 0.0f64;
    for &v in &c {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let flops = 2.0 * (N as f64) * (N as f64) * (N as f64);
    let tflops = flops / (kernel_ms * 1.0e9);
    let vram_mb = (byte_len * 3) as f64 / (1024.0 * 1024.0);
    let chk = format!(
        "fp:{:.4}:{:.4}:{:.4}:{:.4}:{:.4}",
        l2,
        c[0],
        c[N - 1],
        c[(N - 1) * N],
        c[N * N - 1]
    );
    println!(
        "RESULT|exercise=ex02_gemm_dense|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=TFLOP/s|metric_val={:.4}|checksum={}",
        kernel_ms, e2e_ms, vram_mb, tflops, chk
    );
}
