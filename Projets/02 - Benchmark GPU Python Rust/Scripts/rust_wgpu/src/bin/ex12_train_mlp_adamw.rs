use lab02_rust_wgpu::GpuCtx;
use std::time::Instant;
use wgpu::util::DeviceExt;

const BATCH: usize = 512;
const IN: usize = 1024;
const HID: usize = 2048;
const OUT: usize = 512;
const STEPS: usize = 8;

const LR: f32 = 1.0e-3;
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1.0e-8;
const WD: f32 = 0.01;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmU {
    m: u32,
    n: u32,
    k: u32,
    mode: u32, // 0=NN, 1=NT, 2=TN
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct AdamU {
    n: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    decay: f32,
    inv_bc1: f32,
    inv_bc2: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct ShapeU {
    rows: u32,
    cols: u32,
    _p0: u32,
    _p1: u32,
}

// GEMM tuile 64x64 (4x4 registres par thread, workgroup 16x16, K-tile 16) supportant NN / NT / TN
const GEMM_SHADER: &str = r#"
struct GemmU { m: u32, n: u32, k: u32, mode: u32 }
@group(0) @binding(0) var<uniform> u: GemmU;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> tileA: array<f32, 1024>; // 64 x 16
var<workgroup> tileB: array<f32, 1024>; // 16 x 64

@compute @workgroup_size(16, 16)
fn gemm_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m = u.m;
    let n = u.n;
    let k = u.k;
    let mode = u.mode;
    let tx = lid.x;
    let ty = lid.y;
    let row0 = wid.y * 64u;
    let col0 = wid.x * 64u;

    var acc: array<vec4<f32>, 4>;
    acc[0] = vec4<f32>(0.0);
    acc[1] = vec4<f32>(0.0);
    acc[2] = vec4<f32>(0.0);
    acc[3] = vec4<f32>(0.0);

    let tiles = k / 16u;
    for (var t: u32 = 0u; t < tiles; t = t + 1u) {
        let k0 = t * 16u;
        // Charger tileA (64x16) : chaque thread charge 4 lignes
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            let lr = ty + i * 16u;
            let gr = row0 + lr;
            let gk = k0 + tx;
            var va: f32 = 0.0;
            if (mode == 2u) {
                // A^T : A stockee (k, m) -> A[gk, gr]
                va = A[gk * m + gr];
            } else {
                // A stockee (m, k) -> A[gr, gk]
                va = A[gr * k + gk];
            }
            tileA[lr * 16u + tx] = va;
        }
        // Charger tileB (16x64) : chaque thread charge 4 colonnes
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let lc = tx + j * 16u;
            let gc = col0 + lc;
            let gk = k0 + ty;
            var vb: f32 = 0.0;
            if (mode == 1u) {
                // B^T : B stockee (n, k) -> B[gc, gk]
                vb = B[gc * k + gk];
            } else {
                // B stockee (k, n) -> B[gk, gc]
                vb = B[gk * n + gc];
            }
            tileB[ty * 64u + lc] = vb;
        }
        workgroupBarrier();

        let r_base = ty * 4u;
        let c_base = tx * 4u;
        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
            let bv = vec4<f32>(
                tileB[kk * 64u + c_base + 0u],
                tileB[kk * 64u + c_base + 1u],
                tileB[kk * 64u + c_base + 2u],
                tileB[kk * 64u + c_base + 3u],
            );
            acc[0] = acc[0] + vec4<f32>(tileA[(r_base + 0u) * 16u + kk]) * bv;
            acc[1] = acc[1] + vec4<f32>(tileA[(r_base + 1u) * 16u + kk]) * bv;
            acc[2] = acc[2] + vec4<f32>(tileA[(r_base + 2u) * 16u + kk]) * bv;
            acc[3] = acc[3] + vec4<f32>(tileA[(r_base + 3u) * 16u + kk]) * bv;
        }
        workgroupBarrier();
    }

    let r_base = row0 + ty * 4u;
    let c_base = col0 + tx * 4u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let out_off = (r_base + i) * n + c_base;
        C[out_off + 0u] = acc[i].x;
        C[out_off + 1u] = acc[i].y;
        C[out_off + 2u] = acc[i].z;
        C[out_off + 3u] = acc[i].w;
    }
}
"#;

const OPS_SHADER: &str = r#"
struct ShapeU { rows: u32, cols: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> sh: ShapeU;
@group(0) @binding(1) var<storage, read> in_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> io_b: array<f32>;

@compute @workgroup_size(256)
fn bias_relu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= sh.rows * sh.cols) { return; }
    let v = io_b[idx] + in_a[idx % sh.cols];
    io_b[idx] = max(0.0, v);
}

@compute @workgroup_size(256)
fn relu_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < sh.rows * sh.cols && in_a[idx] <= 0.0) {
        io_b[idx] = 0.0;
    }
}

@compute @workgroup_size(256)
fn col_sum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= sh.cols) { return; }
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < sh.rows; r = r + 1u) {
        acc = acc + in_a[r * sh.cols + c];
    }
    io_b[c] = acc;
}
"#;

const CE_SHADER: &str = r#"
struct ShapeU { rows: u32, cols: u32, _p0: u32, _p1: u32 }
@group(0) @binding(0) var<uniform> sh: ShapeU;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> b2: array<f32>;
@group(0) @binding(3) var<storage, read> targets: array<u32>;
@group(0) @binding(4) var<storage, read_write> dlogits: array<f32>;
@group(0) @binding(5) var<storage, read_write> losses: array<f32>;

var<workgroup> sbuf: array<f32, 256>;

@compute @workgroup_size(256)
fn softmax_ce_bwd(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wid.x;
    let tx = lid.x;
    let base = r * 512u;
    let v0 = logits[base + tx] + b2[tx];
    let v1 = logits[base + tx + 256u] + b2[tx + 256u];

    sbuf[tx] = max(v0, v1);
    workgroupBarrier();
    var s: u32 = 128u;
    while (s > 0u) {
        if (tx < s) { sbuf[tx] = max(sbuf[tx], sbuf[tx + s]); }
        workgroupBarrier();
        s = s >> 1u;
    }
    let max_v = sbuf[0];
    workgroupBarrier();

    let e0 = exp(v0 - max_v);
    let e1 = exp(v1 - max_v);
    sbuf[tx] = e0 + e1;
    workgroupBarrier();
    s = 128u;
    while (s > 0u) {
        if (tx < s) { sbuf[tx] = sbuf[tx] + sbuf[tx + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
    let expsum = sbuf[0];
    workgroupBarrier();
    let inv_sum = 1.0 / expsum;
    let inv_b = 1.0 / f32(sh.rows);
    let tgt = targets[r];

    let p0 = e0 * inv_sum;
    let p1 = e1 * inv_sum;
    dlogits[base + tx] = (p0 - select(0.0, 1.0, tx == tgt)) * inv_b;
    dlogits[base + tx + 256u] = (p1 - select(0.0, 1.0, (tx + 256u) == tgt)) * inv_b;
    if (tx == tgt) {
        losses[r] = -(v0 - max_v - log(expsum));
    } else if ((tx + 256u) == tgt) {
        losses[r] = -(v1 - max_v - log(expsum));
    }
}
"#;

const ADAM_SHADER: &str = r#"
struct AdamU {
    n: u32, lr: f32, beta1: f32, beta2: f32,
    eps: f32, decay: f32, inv_bc1: f32, inv_bc2: f32,
}
@group(0) @binding(0) var<uniform> u: AdamU;
@group(0) @binding(1) var<storage, read_write> p: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;

@compute @workgroup_size(256)
fn adamw_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n) { return; }
    let gi = g[i];
    let mi = u.beta1 * m[i] + (1.0 - u.beta1) * gi;
    let vi = u.beta2 * v[i] + (1.0 - u.beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    let m_hat = mi * u.inv_bc1;
    let v_hat = vi * u.inv_bc2;
    p[i] = p[i] * u.decay - u.lr * m_hat / (sqrt(v_hat) + u.eps);
}
"#;

fn build_data() -> (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut x = vec![0.0f32; BATCH * IN];
    for i in 0..x.len() {
        x[i] = (((i as u32).wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.01;
    }
    let mut targets = vec![0u32; BATCH];
    for r in 0..BATCH {
        targets[r] = ((r as u32).wrapping_mul(17) + 5) % (OUT as u32);
    }
    let mut w1 = vec![0.0f32; IN * HID];
    for i in 0..w1.len() {
        w1[i] = (((i as u32).wrapping_mul(2246822519) >> 24) as i32 - 128) as f32 * 0.0005;
    }
    let mut w2 = vec![0.0f32; HID * OUT];
    for i in 0..w2.len() {
        w2[i] = (((i as u32).wrapping_mul(3266489917) >> 24) as i32 - 128) as f32 * 0.0005;
    }
    (x, targets, w1, w2)
}

fn main() {
    let ctx = GpuCtx::init();
    let (x_h, tgt_h, w1_init, w2_init) = build_data();
    let z_w1 = vec![0.0f32; IN * HID];
    let z_b1 = vec![0.0f32; HID];
    let z_w2 = vec![0.0f32; HID * OUT];
    let z_b2 = vec![0.0f32; OUT];

    let s_gemm = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(GEMM_SHADER.into()) });
    let s_ops = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(OPS_SHADER.into()) });
    let s_ce = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(CE_SHADER.into()) });
    let s_adam = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(ADAM_SHADER.into()) });

    let mk_pipe = |m: &wgpu::ShaderModule, ep: &str| ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(ep), layout: None, module: m, entry_point: Some(ep), compilation_options: Default::default(), cache: None,
    });
    let p_gemm = mk_pipe(&s_gemm, "gemm_main");
    let p_bias_relu = mk_pipe(&s_ops, "bias_relu");
    let p_relu_bwd = mk_pipe(&s_ops, "relu_bwd");
    let p_col_sum = mk_pipe(&s_ops, "col_sum");
    let p_ce = mk_pipe(&s_ce, "softmax_ce_bwd");
    let p_adam = mk_pipe(&s_adam, "adamw_step");

    let mk_sbuf = |len: usize, extra: wgpu::BufferUsages| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: (len * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra, mapped_at_creation: false,
    });
    let b_x = mk_sbuf(BATCH * IN, wgpu::BufferUsages::empty());
    let b_tgt = mk_sbuf(BATCH, wgpu::BufferUsages::empty());
    let b_w1 = mk_sbuf(IN * HID, wgpu::BufferUsages::COPY_SRC);
    let b_b1 = mk_sbuf(HID, wgpu::BufferUsages::empty());
    let b_w2 = mk_sbuf(HID * OUT, wgpu::BufferUsages::COPY_SRC);
    let b_b2 = mk_sbuf(OUT, wgpu::BufferUsages::COPY_SRC);

    let b_mw1 = mk_sbuf(IN * HID, wgpu::BufferUsages::empty());
    let b_vw1 = mk_sbuf(IN * HID, wgpu::BufferUsages::empty());
    let b_mb1 = mk_sbuf(HID, wgpu::BufferUsages::empty());
    let b_vb1 = mk_sbuf(HID, wgpu::BufferUsages::empty());
    let b_mw2 = mk_sbuf(HID * OUT, wgpu::BufferUsages::empty());
    let b_vw2 = mk_sbuf(HID * OUT, wgpu::BufferUsages::empty());
    let b_mb2 = mk_sbuf(OUT, wgpu::BufferUsages::empty());
    let b_vb2 = mk_sbuf(OUT, wgpu::BufferUsages::empty());

    let b_h = mk_sbuf(BATCH * HID, wgpu::BufferUsages::empty());
    let b_logits = mk_sbuf(BATCH * OUT, wgpu::BufferUsages::empty());
    let b_dlogits = mk_sbuf(BATCH * OUT, wgpu::BufferUsages::empty());
    let b_lstart = mk_sbuf(BATCH, wgpu::BufferUsages::COPY_SRC);
    let b_lend = mk_sbuf(BATCH, wgpu::BufferUsages::COPY_SRC);
    let b_dh = mk_sbuf(BATCH * HID, wgpu::BufferUsages::empty());
    let b_dw2 = mk_sbuf(HID * OUT, wgpu::BufferUsages::empty());
    let b_db2 = mk_sbuf(OUT, wgpu::BufferUsages::empty());
    let b_dw1 = mk_sbuf(IN * HID, wgpu::BufferUsages::empty());
    let b_db1 = mk_sbuf(HID, wgpu::BufferUsages::empty());

    let mk_rd = |len: usize| ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: (len * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let r_w1 = mk_rd(IN * HID);
    let r_w2 = mk_rd(HID * OUT);
    let r_b2 = mk_rd(OUT);
    let r_ls = mk_rd(BATCH);
    let r_le = mk_rd(BATCH);

    let mk_ubuf = |bytes: &[u8]| ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytes, usage: wgpu::BufferUsages::UNIFORM,
    });
    let mk_gemm_bg = |m: usize, n: usize, k: usize, mode: u32, a: &wgpu::Buffer, b: &wgpu::Buffer, c: &wgpu::Buffer| {
        let ub = mk_ubuf(bytemuck::bytes_of(&GemmU { m: m as u32, n: n as u32, k: k as u32, mode }));
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &p_gemm.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c.as_entire_binding() },
            ],
        })
    };
    let bg_fwd1 = mk_gemm_bg(BATCH, HID, IN, 0, &b_x, &b_w1, &b_h);
    let bg_fwd2 = mk_gemm_bg(BATCH, OUT, HID, 0, &b_h, &b_w2, &b_logits);
    let bg_dw2 = mk_gemm_bg(HID, OUT, BATCH, 2, &b_h, &b_dlogits, &b_dw2);
    let bg_dh = mk_gemm_bg(BATCH, HID, OUT, 1, &b_dlogits, &b_w2, &b_dh);
    let bg_dw1 = mk_gemm_bg(IN, HID, BATCH, 2, &b_x, &b_dh, &b_dw1);

    let mk_op_bg = |pipe: &wgpu::ComputePipeline, rows: usize, cols: usize, a: &wgpu::Buffer, b: &wgpu::Buffer| {
        let ub = mk_ubuf(bytemuck::bytes_of(&ShapeU { rows: rows as u32, cols: cols as u32, _p0: 0, _p1: 0 }));
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
            ],
        })
    };
    let bg_br = mk_op_bg(&p_bias_relu, BATCH, HID, &b_b1, &b_h);
    let bg_rb = mk_op_bg(&p_relu_bwd, BATCH, HID, &b_h, &b_dh);
    let bg_cs2 = mk_op_bg(&p_col_sum, BATCH, OUT, &b_dlogits, &b_db2);
    let bg_cs1 = mk_op_bg(&p_col_sum, BATCH, HID, &b_dh, &b_db1);

    let mk_ce_bg = |loss_buf: &wgpu::Buffer| {
        let ub = mk_ubuf(bytemuck::bytes_of(&ShapeU { rows: BATCH as u32, cols: OUT as u32, _p0: 0, _p1: 0 }));
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &p_ce.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_logits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_b2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b_tgt.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b_dlogits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: loss_buf.as_entire_binding() },
            ],
        })
    };
    let bg_ce_start = mk_ce_bg(&b_lstart);
    let bg_ce_end = mk_ce_bg(&b_lend);

    // Pre-construire les bind groups AdamW pour chaque pas (1..=STEPS) afin d'encoder les 8 pas en 1 seul submit !
    let mut adam_bgs: Vec<[wgpu::BindGroup; 4]> = Vec::with_capacity(STEPS);
    for step in 1..=STEPS {
        let inv_bc1 = 1.0f32 / (1.0f32 - BETA1.powi(step as i32));
        let inv_bc2 = 1.0f32 / (1.0f32 - BETA2.powi(step as i32));
        let decay = 1.0f32 - LR * WD;
        let mk_a = |n: usize, p: &wgpu::Buffer, g: &wgpu::Buffer, m: &wgpu::Buffer, v: &wgpu::Buffer| {
            let ub = mk_ubuf(bytemuck::bytes_of(&AdamU { n: n as u32, lr: LR, beta1: BETA1, beta2: BETA2, eps: EPS, decay, inv_bc1, inv_bc2 }));
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &p_adam.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: p.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: g.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: m.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: v.as_entire_binding() },
                ],
            })
        };
        adam_bgs.push([
            mk_a(IN * HID, &b_w1, &b_dw1, &b_mw1, &b_vw1),
            mk_a(HID, &b_b1, &b_db1, &b_mb1, &b_vb1),
            mk_a(HID * OUT, &b_w2, &b_dw2, &b_mw2, &b_vw2),
            mk_a(OUT, &b_b2, &b_db2, &b_mb2, &b_vb2),
        ]);
    }

    let qset = ctx.has_timestamps.then(|| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 }));
    let ts_res = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }));
    let ts_rd = ctx.has_timestamps.then(|| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));

    let encode_steps = |enc: &mut wgpu::CommandEncoder, n_steps: usize, with_ts: bool| {
        for s in 0..n_steps {
            let tw_first = if with_ts && s == 0 {
                qset.as_ref().map(|qs| wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: None })
            } else { None };
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw_first });
                pass.set_pipeline(&p_gemm);
                pass.set_bind_group(0, &bg_fwd1, &[]);
                pass.dispatch_workgroups((HID / 64) as u32, (BATCH / 64) as u32, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&p_bias_relu);
                pass.set_bind_group(0, &bg_br, &[]);
                pass.dispatch_workgroups(((BATCH * HID) / 256) as u32, 1, 1);

                pass.set_pipeline(&p_gemm);
                pass.set_bind_group(0, &bg_fwd2, &[]);
                pass.dispatch_workgroups((OUT / 64) as u32, (BATCH / 64) as u32, 1);

                pass.set_pipeline(&p_ce);
                pass.set_bind_group(0, if s == 0 { &bg_ce_start } else { &bg_ce_end }, &[]);
                pass.dispatch_workgroups(BATCH as u32, 1, 1);

                pass.set_pipeline(&p_gemm);
                pass.set_bind_group(0, &bg_dw2, &[]);
                pass.dispatch_workgroups((OUT / 64) as u32, (HID / 64) as u32, 1);

                pass.set_pipeline(&p_col_sum);
                pass.set_bind_group(0, &bg_cs2, &[]);
                pass.dispatch_workgroups((OUT / 256) as u32, 1, 1);

                pass.set_pipeline(&p_gemm);
                pass.set_bind_group(0, &bg_dh, &[]);
                pass.dispatch_workgroups((HID / 64) as u32, (BATCH / 64) as u32, 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&p_relu_bwd);
                pass.set_bind_group(0, &bg_rb, &[]);
                pass.dispatch_workgroups(((BATCH * HID) / 256) as u32, 1, 1);

                pass.set_pipeline(&p_gemm);
                pass.set_bind_group(0, &bg_dw1, &[]);
                pass.dispatch_workgroups((HID / 64) as u32, (IN / 64) as u32, 1);

                pass.set_pipeline(&p_col_sum);
                pass.set_bind_group(0, &bg_cs1, &[]);
                pass.dispatch_workgroups((HID / 256) as u32, 1, 1);
            }
            let tw_last = if with_ts && s == n_steps - 1 {
                qset.as_ref().map(|qs| wgpu::ComputePassTimestampWrites { query_set: qs, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(1) })
            } else { None };
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw_last });
                pass.set_pipeline(&p_adam);
                pass.set_bind_group(0, &adam_bgs[s][0], &[]);
                pass.dispatch_workgroups(((IN * HID) / 256) as u32, 1, 1);
                pass.set_bind_group(0, &adam_bgs[s][1], &[]);
                pass.dispatch_workgroups((HID / 256) as u32, 1, 1);
                pass.set_bind_group(0, &adam_bgs[s][2], &[]);
                pass.dispatch_workgroups(((HID * OUT) / 256) as u32, 1, 1);
                pass.set_bind_group(0, &adam_bgs[s][3], &[]);
                pass.dispatch_workgroups((OUT / 256) as u32, 1, 1);
            }
        }
    };

    let upload_init = || {
        ctx.queue.write_buffer(&b_x, 0, bytemuck::cast_slice(&x_h));
        ctx.queue.write_buffer(&b_tgt, 0, bytemuck::cast_slice(&tgt_h));
        ctx.queue.write_buffer(&b_w1, 0, bytemuck::cast_slice(&w1_init));
        ctx.queue.write_buffer(&b_b1, 0, bytemuck::cast_slice(&z_b1));
        ctx.queue.write_buffer(&b_w2, 0, bytemuck::cast_slice(&w2_init));
        ctx.queue.write_buffer(&b_b2, 0, bytemuck::cast_slice(&z_b2));
        ctx.queue.write_buffer(&b_mw1, 0, bytemuck::cast_slice(&z_w1));
        ctx.queue.write_buffer(&b_vw1, 0, bytemuck::cast_slice(&z_w1));
        ctx.queue.write_buffer(&b_mb1, 0, bytemuck::cast_slice(&z_b1));
        ctx.queue.write_buffer(&b_vb1, 0, bytemuck::cast_slice(&z_b1));
        ctx.queue.write_buffer(&b_mw2, 0, bytemuck::cast_slice(&z_w2));
        ctx.queue.write_buffer(&b_vw2, 0, bytemuck::cast_slice(&z_w2));
        ctx.queue.write_buffer(&b_mb2, 0, bytemuck::cast_slice(&z_b2));
        ctx.queue.write_buffer(&b_vb2, 0, bytemuck::cast_slice(&z_b2));
    };

    // Chauffe (1 pas)
    upload_init();
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    encode_steps(&mut enc, 1, false);
    ctx.queue.submit(Some(enc.finish()));
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

    // Mesure (8 pas complets)
    let t_e2e = Instant::now();
    upload_init();
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    encode_steps(&mut enc, STEPS, true);
    if let (Some(qs), Some(res), Some(rd)) = (&qset, &ts_res, &ts_rd) {
        enc.resolve_query_set(qs, 0..2, res, 0);
        enc.copy_buffer_to_buffer(res, 0, rd, 0, 16);
    }
    enc.copy_buffer_to_buffer(&b_w1, 0, &r_w1, 0, (IN * HID * 4) as u64);
    enc.copy_buffer_to_buffer(&b_w2, 0, &r_w2, 0, (HID * OUT * 4) as u64);
    enc.copy_buffer_to_buffer(&b_b2, 0, &r_b2, 0, (OUT * 4) as u64);
    enc.copy_buffer_to_buffer(&b_lstart, 0, &r_ls, 0, (BATCH * 4) as u64);
    enc.copy_buffer_to_buffer(&b_lend, 0, &r_le, 0, (BATCH * 4) as u64);
    let t_k = Instant::now();
    ctx.queue.submit(Some(enc.finish()));

    let w1_out: Vec<f32> = ctx.read_buffer(&r_w1, IN * HID);
    let w2_out: Vec<f32> = ctx.read_buffer(&r_w2, HID * OUT);
    let b2_out: Vec<f32> = ctx.read_buffer(&r_b2, OUT);
    let ls_out: Vec<f32> = ctx.read_buffer(&r_ls, BATCH);
    let le_out: Vec<f32> = ctx.read_buffer(&r_le, BATCH);
    let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
    let fallback_ms = t_k.elapsed().as_secs_f64() * 1000.0;

    let kernel_ms = if let Some(rd) = &ts_rd {
        let ts: Vec<u64> = ctx.read_buffer(rd, 2);
        (ts[1].saturating_sub(ts[0]) as f64) * (ctx.timestamp_period_ns as f64) / 1_000_000.0
    } else {
        fallback_ms
    };

    let loss_start: f64 = ls_out.iter().map(|&v| v as f64).sum::<f64>() / (BATCH as f64);
    let loss_end: f64 = le_out.iter().map(|&v| v as f64).sum::<f64>() / (BATCH as f64);
    let l2_w1 = w1_out.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let l2_w2 = w2_out.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let flops = (STEPS as f64) * 6.0 * (BATCH as f64) * ((IN * HID + HID * OUT) as f64);
    let tflops = flops / (kernel_ms * 1.0e9);
    let total_elems = BATCH * IN + BATCH + 4 * (IN * HID + HID + HID * OUT + OUT) + 2 * BATCH * HID + 2 * BATCH * OUT + 2 * BATCH;
    let vram_mb = (total_elems * 4) as f64 / (1024.0 * 1024.0);

    println!("EXTRA|loss_start={:.5}|loss_end={:.5}", loss_start, loss_end);
    println!(
        "RESULT|exercise=ex12_train_mlp_adamw|lang=rust_wgpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=TFLOP/s|metric_val={:.4}|checksum=fp:{:.5}:{:.5}:{:.4}:{:.4}:{:.6}",
        kernel_ms, e2e_ms, vram_mb, tflops, loss_start, loss_end, l2_w1, l2_w2, b2_out[0]
    );
}
