// LAB-03 Piste D - EX14 : Pipeline Graphique GPU-Driven (Frustum Culling, LOD, DrawIndexedIndirect Vulkan)
// 100 000 instances (~2M triangles), 1920x1080 headless G-Buffer (Albedo + Normal + Depth32F), 120 frames.
// Modes : gpu_driven (Compute Culling + 3x draw_indexed_indirect, 0 readback) | cpu_draws (draw call par instance visible)

use bytemuck::{Pod, Zeroable};
use lab03_piste_d_wgpu::GpuCtx;
use std::f32::consts::PI;
use std::time::Instant;
use wgpu::util::DeviceExt;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const N_INST: usize = 100_000;
const N_FRAMES: usize = 120;
const LOD0_DIST: f32 = 42.0;
const LOD1_DIST: f32 = 95.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceData {
    pos_r: [f32; 4],    // x, base_y, z, radius
    phase_col: [f32; 4], // phase, r, g, b
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 3],
    norm: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    planes: [[f32; 4]; 6],
    cam_pos_time: [f32; 4], // cam.xyz, time_s
    counts: [u32; 4],       // n_inst, lod0_idx_cnt, lod1_idx_cnt, lod2_idx_cnt
    offsets: [u32; 4],      // lod0_first_idx, lod1_first_idx, lod2_first_idx, pad
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut c = [[0.0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            c[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    c
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn look_at_rh(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
    let f = norm3(sub3(target, eye));
    let s = norm3(cross3(f, up));
    let u = cross3(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0],
    ]
}

fn perspective_rh_zo(fov_y: f32, aspect: f32, znear: f32, zfar: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (0.5 * fov_y).tan();
    let nf = 1.0 / (znear - zfar);
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, zfar * nf, -1.0],
        [0.0, 0.0, znear * zfar * nf, 0.0],
    ]
}

fn extract_frustum_planes(vp: [[f32; 4]; 4]) -> [[f32; 4]; 6] {
    // Gribb-Hartmann sur matrice colonne-majeure (Vulkan Z in [0, 1])
    let row = |r: usize| [vp[0][r], vp[1][r], vp[2][r], vp[3][r]];
    let r0 = row(0); let r1 = row(1); let r2 = row(2); let r3 = row(3);
    let raw = [
        [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]], // Left
        [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]], // Right
        [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]], // Bottom
        [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]], // Top
        [r2[0],         r2[1],         r2[2],         r2[3]],         // Near (z >= 0)
        [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]], // Far
    ];
    let mut out = [[0.0f32; 4]; 6];
    for i in 0..6 {
        let len = (raw[i][0] * raw[i][0] + raw[i][1] * raw[i][1] + raw[i][2] * raw[i][2]).sqrt().max(1e-12);
        out[i] = [raw[i][0] / len, raw[i][1] / len, raw[i][2] / len, raw[i][3] / len];
    }
    out
}

fn build_instances() -> Vec<InstanceData> {
    let mut out = Vec::with_capacity(N_INST);
    let grid = 317usize;
    for i in 0..N_INST {
        let gx = i % grid;
        let gz = i / grid;
        let h = ((i as u32).wrapping_mul(2654435761)) >> 16;
        let jx = ((h & 255) as f32 / 255.0 - 0.5) * 0.45;
        let jz = (((h >> 8) & 255) as f32 / 255.0 - 0.5) * 0.45;
        let x = (gx as f32 - 158.0) * 1.05 + jx;
        let z = (gz as f32 - 158.0) * 1.05 + jz;
        let base_y = 0.6 + 2.8 * ((x * 0.045).sin() * (z * 0.045).cos()).abs();
        let rad = 0.34 + 0.14 * ((i % 7) as f32 / 6.0);
        let phase = (i as f32) * 0.037;
        let r = 0.25 + 0.70 * ((i * 37 % 101) as f32 / 100.0);
        let g = 0.25 + 0.70 * ((i * 73 % 101) as f32 / 100.0);
        let b = 0.25 + 0.70 * ((i * 19 % 101) as f32 / 100.0);
        out.push(InstanceData { pos_r: [x, base_y, z, rad], phase_col: [phase, r, g, b] });
    }
    out
}

fn build_lod_meshes() -> (Vec<Vertex>, Vec<u32>, [u32; 3], [u32; 3]) {
    let mut verts = Vec::new();
    let mut inds = Vec::new();
    let mut first_idx = [0u32; 3];
    let mut idx_cnt = [0u32; 3];

    fn push_tri(verts: &mut Vec<Vertex>, inds: &mut Vec<u32>, a: [f32; 3], b: [f32; 3], c: [f32; 3]) {
        let n = norm3(cross3(sub3(b, a), sub3(c, a)));
        let base = verts.len() as u32;
        verts.push(Vertex { pos: a, norm: n });
        verts.push(Vertex { pos: b, norm: n });
        verts.push(Vertex { pos: c, norm: n });
        inds.push(base); inds.push(base + 1); inds.push(base + 2);
    }

    // LOD 0 : 36 triangles (prisme/colonne facettee 9 segments x 2 x 2)
    first_idx[0] = inds.len() as u32;
    let seg = 9usize;
    for i in 0..seg {
        let a0 = 2.0 * PI * (i as f32) / (seg as f32);
        let a1 = 2.0 * PI * ((i + 1) as f32) / (seg as f32);
        let p0 = [a0.cos(), -1.0, a0.sin()]; let p1 = [a1.cos(), -1.0, a1.sin()];
        let q0 = [a0.cos(),  1.0, a0.sin()]; let q1 = [a1.cos(),  1.0, a1.sin()];
        push_tri(&mut verts, &mut inds, p0, p1, q1);
        push_tri(&mut verts, &mut inds, p0, q1, q0);
        push_tri(&mut verts, &mut inds, [0.0, 1.2, 0.0], q0, q1);
        push_tri(&mut verts, &mut inds, [0.0, -1.2, 0.0], p1, p0);
    }
    idx_cnt[0] = inds.len() as u32 - first_idx[0]; // 108 indices = 36 tris

    // LOD 1 : 12 triangles (cube)
    first_idx[1] = inds.len() as u32;
    let cv = [
        [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
        [-1.0, -1.0,  1.0], [1.0, -1.0,  1.0], [1.0, 1.0,  1.0], [-1.0, 1.0,  1.0],
    ];
    let faces = [
        (4,5,6,7), (1,0,3,2), (5,1,2,6), (0,4,7,3), (7,6,2,3), (0,1,5,4)
    ];
    for &(a, b, c, d) in &faces {
        push_tri(&mut verts, &mut inds, cv[a], cv[b], cv[c]);
        push_tri(&mut verts, &mut inds, cv[a], cv[c], cv[d]);
    }
    idx_cnt[1] = inds.len() as u32 - first_idx[1]; // 36 indices = 12 tris

    // LOD 2 : 4 triangles (tetraedre/pyramide basse)
    first_idx[2] = inds.len() as u32;
    let t0 = [0.0, 1.0, 0.0];
    let t1 = [-1.0, -1.0, 1.0];
    let t2 = [1.0, -1.0, 1.0];
    let t3 = [0.0, -1.0, -1.0];
    push_tri(&mut verts, &mut inds, t0, t1, t2); push_tri(&mut verts, &mut inds, t0, t2, t3);
    push_tri(&mut verts, &mut inds, t0, t3, t1); push_tri(&mut verts, &mut inds, t1, t3, t2);
    idx_cnt[2] = inds.len() as u32 - first_idx[2]; // 12 indices = 4 tris

    (verts, inds, first_idx, idx_cnt)
}

fn frame_camera(f: usize) -> ([f32; 3], [[f32; 4]; 4], [[f32; 4]; 6], f32) {
    let t = (f as f32) / (N_FRAMES as f32);
    let ang = 2.0 * PI * t;
    let cam_y = 14.0 + 75.0 * (0.5 - 0.5 * (2.0 * PI * t).cos()); // alterne horizon dense (y=14) & vue plongeante (y=89)
    let eye = [120.0 * ang.cos(), cam_y, 120.0 * ang.sin()];
    let target = [0.0, 1.5, 0.0];
    let view = look_at_rh(eye, target, [0.0, 1.0, 0.0]);
    let proj = perspective_rh_zo(55.0 * PI / 180.0, (WIDTH as f32) / (HEIGHT as f32), 0.5, 420.0);
    let vp = mat4_mul(proj, view);
    let planes = extract_frustum_planes(vp);
    (eye, vp, planes, (f as f32) * (1.0 / 60.0))
}

const CULL_WGSL: &str = r#"
struct InstanceData {
    pos_r: vec4<f32>,
    phase_col: vec4<f32>,
};
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    cam_pos_time: vec4<f32>,
    counts: vec4<u32>,
    offsets: vec4<u32>,
};
struct DrawArgs {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> uni: FrameUniforms;
@group(0) @binding(1) var<storage, read> inst_in: array<InstanceData>;
@group(0) @binding(2) var<storage, read_write> vis_lod0: array<u32>;
@group(0) @binding(3) var<storage, read_write> vis_lod1: array<u32>;
@group(0) @binding(4) var<storage, read_write> vis_lod2: array<u32>;
@group(0) @binding(5) var<storage, read_write> draw_args: array<DrawArgs, 3>;

@compute @workgroup_size(256)
fn cull_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= uni.counts.x) { return; }
    let d = inst_in[i];
    let y = d.pos_r.y + 0.35 * sin(uni.cam_pos_time.w * 2.0 + d.phase_col.x);
    let c = vec3<f32>(d.pos_r.x, y, d.pos_r.z);
    let r = d.pos_r.w * 1.45;

    for (var p: u32 = 0u; p < 6u; p = p + 1u) {
        let pl = uni.planes[p];
        if (dot(pl.xyz, c) + pl.w < -r) { return; }
    }

    let delta = c - uni.cam_pos_time.xyz;
    let dist = sqrt(dot(delta, delta));
    if (dist < 42.0) {
        let slot = atomicAdd(&draw_args[0].instance_count, 1u);
        vis_lod0[slot] = i;
    } else if (dist < 95.0) {
        let slot = atomicAdd(&draw_args[1].instance_count, 1u);
        vis_lod1[slot] = i;
    } else {
        let slot = atomicAdd(&draw_args[2].instance_count, 1u);
        vis_lod2[slot] = i;
    }
}
"#;

const RENDER_WGSL: &str = r#"
struct InstanceData {
    pos_r: vec4<f32>,
    phase_col: vec4<f32>,
};
struct FrameUniforms {
    view_proj: mat4x4<f32>,
    planes: array<vec4<f32>, 6>,
    cam_pos_time: vec4<f32>,
    counts: vec4<u32>,
    offsets: vec4<u32>,
};
struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) norm: vec3<f32>,
};
struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) col: vec3<f32>,
    @location(1) norm: vec3<f32>,
};
struct GBufferOut {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uni: FrameUniforms;
@group(0) @binding(1) var<storage, read> inst_in: array<InstanceData>;
@group(0) @binding(2) var<storage, read> vis_ids: array<u32>;

@vertex
fn vs_main(v: VsIn, @builtin(instance_index) inst_slot: u32) -> VsOut {
    let idx = vis_ids[inst_slot];
    let d = inst_in[idx];
    let y = d.pos_r.y + 0.35 * sin(uni.cam_pos_time.w * 2.0 + d.phase_col.x);
    let world_p = vec3<f32>(d.pos_r.x, y, d.pos_r.z) + v.pos * d.pos_r.w;
    var out: VsOut;
    out.clip_pos = uni.view_proj * vec4<f32>(world_p, 1.0);
    out.col = d.phase_col.yzw;
    out.norm = v.norm * 0.5 + 0.5;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> GBufferOut {
    var out: GBufferOut;
    out.albedo = vec4<f32>(in.col, 1.0);
    out.normal = vec4<f32>(in.norm, 1.0);
    return out;
}
"#;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "gpu_driven".to_string();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--mode" && i + 1 < args.len() { mode = args[i + 1].clone(); i += 2; }
        else { i += 1; }
    }

    let ctx = GpuCtx::init();
    let instances = build_instances();
    let (verts, inds, first_idx, idx_cnt) = build_lod_meshes();

    let buf_inst = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("inst"), contents: bytemuck::cast_slice(&instances), usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_verts = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("verts"), contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::VERTEX,
    });
    let buf_inds = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("inds"), contents: bytemuck::cast_slice(&inds), usage: wgpu::BufferUsages::INDEX,
    });
    let buf_uni = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uni"), size: std::mem::size_of::<FrameUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });

    let vis_bytes = (N_INST * 4) as u64;
    let buf_vis0 = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("v0"), size: vis_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let buf_vis1 = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("v1"), size: vis_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let buf_vis2 = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("v2"), size: vis_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

    let args_bytes = (3 * std::mem::size_of::<DrawIndexedIndirectArgs>()) as u64;
    let buf_args = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("draw_args"), size: args_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let buf_args_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("args_read"), size: args_bytes * (N_FRAMES as u64),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });

    // Headless 1920x1080 G-Buffer (Albedo RGBA8 + Normal RGBA8 + Depth32Float)
    let mk_tex = |fmt: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: fmt, usage, view_formats: &[], texture_binding_view_dimension: None,
        })
    };
    let tex_albedo = mk_tex(wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
    let tex_normal = mk_tex(wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let tex_depth = mk_tex(wgpu::TextureFormat::Depth32Float, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let view_albedo = tex_albedo.create_view(&Default::default());
    let view_normal = tex_normal.create_view(&Default::default());
    let view_depth = tex_depth.create_view(&Default::default());

    let cull_mod = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cull"), source: wgpu::ShaderSource::Wgsl(CULL_WGSL.into()),
    });
    let cull_pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cull_pipe"), layout: None, module: &cull_mod, entry_point: Some("cull_main"),
        compilation_options: Default::default(), cache: None,
    });
    let cull_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cull_bg"), layout: &cull_pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_uni.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_inst.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_vis0.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_vis1.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: buf_vis2.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: buf_args.as_entire_binding() },
        ],
    });

    let rend_mod = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("rend"), source: wgpu::ShaderSource::Wgsl(RENDER_WGSL.into()),
    });
    let rend_pipe = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("rend_pipe"), layout: None,
        vertex: wgpu::VertexState {
            module: &rend_mod, entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                ],
            })],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &rend_mod, entry_point: Some("fs_main"),
            targets: &[
                Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL }),
            ],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(), bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None, cache: None,
    });

    let mk_rend_bg = |buf_v: &wgpu::Buffer| {
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &rend_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf_uni.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_inst.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_v.as_entire_binding() },
            ],
        })
    };
    let rend_bg0 = mk_rend_bg(&buf_vis0);
    let rend_bg1 = mk_rend_bg(&buf_vis1);
    let rend_bg2 = mk_rend_bg(&buf_vis2);

    let init_args = [
        DrawIndexedIndirectArgs { index_count: idx_cnt[0], instance_count: 0, first_index: first_idx[0], base_vertex: 0, first_instance: 0 },
        DrawIndexedIndirectArgs { index_count: idx_cnt[1], instance_count: 0, first_index: first_idx[1], base_vertex: 0, first_instance: 0 },
        DrawIndexedIndirectArgs { index_count: idx_cnt[2], instance_count: 0, first_index: first_idx[2], base_vertex: 0, first_instance: 0 },
    ];

    // Warmup 2 frames
    for wf in 0..2 {
        let (eye, vp, planes, ts) = frame_camera(wf);
        let uni = FrameUniforms {
            view_proj: vp, planes, cam_pos_time: [eye[0], eye[1], eye[2], ts],
            counts: [N_INST as u32, idx_cnt[0], idx_cnt[1], idx_cnt[2]],
            offsets: [first_idx[0], first_idx[1], first_idx[2], 0],
        };
        ctx.queue.write_buffer(&buf_uni, 0, bytemuck::bytes_of(&uni));
        ctx.queue.write_buffer(&buf_args, 0, bytemuck::cast_slice(&init_args));
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&cull_pipe); cp.set_bind_group(0, &cull_bg, &[]);
            cp.dispatch_workgroups((N_INST as u32).div_ceil(256), 1, 1);
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment { view: &view_albedo, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store }, depth_slice: None }),
                    Some(wgpu::RenderPassColorAttachment { view: &view_normal, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store }, depth_slice: None }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view_depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            rp.set_pipeline(&rend_pipe);
            rp.set_vertex_buffer(0, buf_verts.slice(..));
            rp.set_index_buffer(buf_inds.slice(..), wgpu::IndexFormat::Uint32);
            rp.set_bind_group(0, &rend_bg0, &[]); rp.draw_indexed_indirect(&buf_args, 0);
            rp.set_bind_group(0, &rend_bg1, &[]); rp.draw_indexed_indirect(&buf_args, 20);
            rp.set_bind_group(0, &rend_bg2, &[]); rp.draw_indexed_indirect(&buf_args, 40);
        }
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }

    // ---------- MESURE 120 FRAMES ----------
    let mut frame_ms = Vec::with_capacity(N_FRAMES);
    let mut cpu_us = Vec::with_capacity(N_FRAMES);
    let mut tot_vis = [0u64; 3];
    let mut v0_h: Vec<u32> = Vec::with_capacity(N_INST);
    let mut v1_h: Vec<u32> = Vec::with_capacity(N_INST);
    let mut v2_h: Vec<u32> = Vec::with_capacity(N_INST);

    let t_all0 = Instant::now();
    for f in 0..N_FRAMES {
        let tf0 = Instant::now();
        let (eye, vp, planes, ts) = frame_camera(f);
        let uni = FrameUniforms {
            view_proj: vp, planes, cam_pos_time: [eye[0], eye[1], eye[2], ts],
            counts: [N_INST as u32, idx_cnt[0], idx_cnt[1], idx_cnt[2]],
            offsets: [first_idx[0], first_idx[1], first_idx[2], 0],
        };
        ctx.queue.write_buffer(&buf_uni, 0, bytemuck::bytes_of(&uni));

        if mode == "cpu_draws" {
            // Chemin CPU naif : culling CPU + 1 draw_indexed() par instance visible !
            v0_h.clear(); v1_h.clear(); v2_h.clear();
            for (idx, d) in instances.iter().enumerate() {
                let y = d.pos_r[1] + 0.35 * (ts * 2.0 + d.phase_col[0]).sin();
                let c = [d.pos_r[0], y, d.pos_r[2]];
                let r = d.pos_r[3] * 1.45;
                let mut vis = true;
                for pl in &planes {
                    if pl[0] * c[0] + pl[1] * c[1] + pl[2] * c[2] + pl[3] < -r { vis = false; break; }
                }
                if !vis { continue; }
                let dx = c[0] - eye[0]; let dy = c[1] - eye[1]; let dz = c[2] - eye[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist < LOD0_DIST { v0_h.push(idx as u32); }
                else if dist < LOD1_DIST { v1_h.push(idx as u32); }
                else { v2_h.push(idx as u32); }
            }
            tot_vis[0] += v0_h.len() as u64;
            tot_vis[1] += v1_h.len() as u64;
            tot_vis[2] += v2_h.len() as u64;
            if !v0_h.is_empty() { ctx.queue.write_buffer(&buf_vis0, 0, bytemuck::cast_slice(&v0_h)); }
            if !v1_h.is_empty() { ctx.queue.write_buffer(&buf_vis1, 0, bytemuck::cast_slice(&v1_h)); }
            if !v2_h.is_empty() { ctx.queue.write_buffer(&buf_vis2, 0, bytemuck::cast_slice(&v2_h)); }

            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment { view: &view_albedo, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store }, depth_slice: None }),
                        Some(wgpu::RenderPassColorAttachment { view: &view_normal, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store }, depth_slice: None }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &view_depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
                });
                rp.set_pipeline(&rend_pipe);
                rp.set_vertex_buffer(0, buf_verts.slice(..));
                rp.set_index_buffer(buf_inds.slice(..), wgpu::IndexFormat::Uint32);
                rp.set_bind_group(0, &rend_bg0, &[]);
                for s in 0..v0_h.len() as u32 { rp.draw_indexed(first_idx[0]..first_idx[0] + idx_cnt[0], 0, s..s + 1); }
                rp.set_bind_group(0, &rend_bg1, &[]);
                for s in 0..v1_h.len() as u32 { rp.draw_indexed(first_idx[1]..first_idx[1] + idx_cnt[1], 0, s..s + 1); }
                rp.set_bind_group(0, &rend_bg2, &[]);
                for s in 0..v2_h.len() as u32 { rp.draw_indexed(first_idx[2]..first_idx[2] + idx_cnt[2], 0, s..s + 1); }
            }
            let cmd = enc.finish();
            cpu_us.push(tf0.elapsed().as_secs_f64() * 1e6);
            ctx.queue.submit(Some(cmd));
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        } else {
            // Chemin GPU-Driven 0 readback : Compute Culling + 3x draw_indexed_indirect !
            ctx.queue.write_buffer(&buf_args, 0, bytemuck::cast_slice(&init_args));
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut cp = enc.begin_compute_pass(&Default::default());
                cp.set_pipeline(&cull_pipe); cp.set_bind_group(0, &cull_bg, &[]);
                cp.dispatch_workgroups((N_INST as u32).div_ceil(256), 1, 1);
            }
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment { view: &view_albedo, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store }, depth_slice: None }),
                        Some(wgpu::RenderPassColorAttachment { view: &view_normal, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store }, depth_slice: None }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &view_depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
                });
                rp.set_pipeline(&rend_pipe);
                rp.set_vertex_buffer(0, buf_verts.slice(..));
                rp.set_index_buffer(buf_inds.slice(..), wgpu::IndexFormat::Uint32);
                rp.set_bind_group(0, &rend_bg0, &[]); rp.draw_indexed_indirect(&buf_args, 0);
                rp.set_bind_group(0, &rend_bg1, &[]); rp.draw_indexed_indirect(&buf_args, 20);
                rp.set_bind_group(0, &rend_bg2, &[]); rp.draw_indexed_indirect(&buf_args, 40);
            }
            // Enregistre les compteurs dans un tampon differe (zero readback pendant la boucle !)
            enc.copy_buffer_to_buffer(&buf_args, 0, &buf_args_read, (f as u64) * args_bytes, args_bytes);
            let cmd = enc.finish();
            cpu_us.push(tf0.elapsed().as_secs_f64() * 1e6);
            ctx.queue.submit(Some(cmd));
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        }
        frame_ms.push(tf0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_ms = t_all0.elapsed().as_secs_f64() * 1000.0;

    if mode != "cpu_draws" {
        let all_args: Vec<DrawIndexedIndirectArgs> = ctx.read_buffer(&buf_args_read, N_FRAMES * 3);
        for f in 0..N_FRAMES {
            tot_vis[0] += all_args[f * 3 + 0].instance_count as u64;
            tot_vis[1] += all_args[f * 3 + 1].instance_count as u64;
            tot_vis[2] += all_args[f * 3 + 2].instance_count as u64;
        }
    }

    // Verification G-Buffer non vide sur la derniere frame (119)
    let row_bytes = WIDTH * 4;
    let buf_gb_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gb_read"), size: (row_bytes * HEIGHT) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let mut enc_r = ctx.device.create_command_encoder(&Default::default());
    enc_r.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: &tex_albedo, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf_gb_read, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row_bytes), rows_per_image: Some(HEIGHT) } },
        wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
    );
    ctx.queue.submit(Some(enc_r.finish()));
    let gb_bytes: Vec<u8> = ctx.read_buffer(&buf_gb_read, (row_bytes * HEIGHT) as usize);
    let non_zero_px = gb_bytes.chunks_exact(4).filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0).count();
    assert!(non_zero_px > 100_000, "G-Buffer vide: {} px", non_zero_px);

    frame_ms.sort_by(|a, b| a.total_cmp(b));
    cpu_us.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = total_ms / (N_FRAMES as f64);
    let fps = 1000.0 / avg_ms;
    let p50 = frame_ms[N_FRAMES / 2];
    let p99 = frame_ms[((N_FRAMES as f64) * 0.99).min((N_FRAMES - 1) as f64) as usize];
    let pmax = *frame_ms.last().unwrap();
    let cpu_med = cpu_us[N_FRAMES / 2];
    let avg_vis = (tot_vis[0] + tot_vis[1] + tot_vis[2]) as f64 / (N_FRAMES as f64);
    let vram_mb = ((N_INST * 32 + N_INST * 12 + (WIDTH * HEIGHT * 12) as usize) as f64) / (1024.0 * 1024.0);
    let lang = if mode == "cpu_draws" { "rust_wgpu_cpu_draws" } else { "rust_wgpu_gpu_driven" };
    // Empreinte bit-exact des compteurs visibles LOD0/LOD1/LOD2 cumules sur 120 frames
    let chk = format!("fp:{:.1}:{:.1}:{:.1}", tot_vis[0] as f64, tot_vis[1] as f64, tot_vis[2] as f64);

    println!(
        "RESULT|exercise=ex14_gpu_driven_3d|lang={}|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=FPS|metric_val={:.2}|checksum={}",
        lang, avg_ms, total_ms, vram_mb, fps, chk
    );
    println!(
        "EXTRA|fps={:.2}|avg_ms={:.3}|p50_ms={:.3}|p99_ms={:.3}|max_ms={:.3}|cpu_us={:.1}|avg_vis={:.0}|vis_l0={}|vis_l1={}|vis_l2={}|cov_px={}",
        fps, avg_ms, p50, p99, pmax, cpu_med, avg_vis, tot_vis[0], tot_vis[1], tot_vis[2], non_zero_px
    );
}
