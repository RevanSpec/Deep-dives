//! igpu_wgpu.rs — Moteur iGPU `Intel(R) Graphics (RPL-P)` via `wgpu 31.0.1` Vulkan
//! exécutant les VRAIS poids ternaires `microsoft/bitnet-b1.58-2B-4T` (`I2_S` 2-bit packed)
//! en compute shader WGSL directement sur la DDR5 unifiée !

use bytemuck::{Pod, Zeroable};
use half::f16;
use lab06_loaders::bitnet::{
    BitNetKvCache, BITNET_DIM, BITNET_FFN, BITNET_HD, BITNET_HEADS, BITNET_KV_DIM,
    BITNET_KV_HEADS, BITNET_LAYERS, BITNET_RMS_EPS, BITNET_ROPE_THETA,
};
use lab06_loaders::gguf::GgufFile;
use lab06_loaders::qwen2::rms_norm_cpu;
use std::sync::Mutex;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct I2sParams {
    rows: u32,
    cols: u32,
    scale: f32,
    _pad: u32,
}

/// Shader WGSL exact pour BitNet I2_S (128 poids ternaires = 32 octets = 8 mots u32).
/// 1 thread = 1 ligne de sortie (ou workgroup 64 lignes), unpacking bit-exact avec CPU & CUDA !
const BITNET_I2S_WGSL: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    scale: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> w_packed: array<u32>;
@group(0) @binding(2) var<storage, read> x_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= params.rows) { return; }
    let row_u32s = params.cols >> 4u; // cols / 16 (since 4 bytes = 16 ternary weights)
    let n_groups = params.cols >> 7u; // cols / 128
    let row_base = r * row_u32s;

    var s0: f32 = 0.0;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var s3: f32 = 0.0;

    for (var g: u32 = 0u; g < n_groups; g = g + 1u) {
        let g_u32 = row_base + g * 8u;
        let x_base = g * 128u;
        for (var w: u32 = 0u; w < 8u; w = w + 1u) {
            let word = w_packed[g_u32 + w];
            let j0 = w * 4u;
            for (var k: u32 = 0u; k < 4u; k = k + 1u) {
                let b = (word >> (k * 8u)) & 0xFFu;
                let j = j0 + k;
                let q0 = f32(i32((b >> 6u) & 3u) - 1);
                let q1 = f32(i32((b >> 4u) & 3u) - 1);
                let q2 = f32(i32((b >> 2u) & 3u) - 1);
                let q3 = f32(i32(b & 3u) - 1);
                s0 = fma(q0, x_in[x_base + j], s0);
                s1 = fma(q1, x_in[x_base + j + 32u], s1);
                s2 = fma(q2, x_in[x_base + j + 64u], s2);
                s3 = fma(q3, x_in[x_base + j + 96u], s3);
            }
        }
    }
    y_out[r] = ((s0 + s1) + (s2 + s3)) * params.scale;
}
"#;

struct IgpuMat {
    w_buf: wgpu::Buffer,
    p_buf: wgpu::Buffer,
    rows: u32,
}

struct IgpuBitNetLayer {
    wq: IgpuMat,
    wk: IgpuMat,
    wv: IgpuMat,
    wo: IgpuMat,
    wgate: IgpuMat,
    wup: IgpuMat,
    wdown: IgpuMat,
}

pub struct IntelUhdBitNetEngine {
    pub adapter_name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    layers: Vec<IgpuBitNetLayer>,
    x_buf: wgpu::Buffer,
    y_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    pub layers_loaded: usize,
    exec_lock: Mutex<()>,
}

impl IntelUhdBitNetEngine {
    pub fn load(gguf: &GgufFile, n_layers: usize) -> Result<Self, String> {
        let layers_to_load = n_layers.min(BITNET_LAYERS);
        pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
            let adapter = adapters
                .into_iter()
                .find(|a| a.get_info().device_type == wgpu::DeviceType::IntegratedGpu)
                .ok_or("Intel UHD iGPU Vulkan adapter not found")?;
            let info = adapter.get_info();
            let adapter_name = format!("{} ({:?})", info.name, info.backend);

            let mut limits = wgpu::Limits::default();
            let alim = adapter.limits();
            limits.max_buffer_size = alim.max_buffer_size;
            limits.max_storage_buffer_binding_size = alim.max_storage_buffer_binding_size;

            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("lab06_igpu_bitnet"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    ..Default::default()
                })
                .await
                .map_err(|e| format!("iGPU request_device: {e}"))?;

            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bitnet_i2s_wgsl"),
                source: wgpu::ShaderSource::Wgsl(BITNET_I2S_WGSL.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("bitnet_i2s_pipe"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let bgl = pipeline.get_bind_group_layout(0);

            let upload_mat = |name: &str, rows: usize, cols: usize| -> Result<IgpuMat, String> {
                let (packed, scale) = gguf.tensor_i2_s(name)?;
                let w_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(name),
                    contents: packed,
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let params = I2sParams { rows: rows as u32, cols: cols as u32, scale, _pad: 0 };
                let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                Ok(IgpuMat { w_buf, p_buf, rows: rows as u32 })
            };

            let mut layers = Vec::with_capacity(layers_to_load);
            for l in 0..layers_to_load {
                let pfx = format!("blk.{l}");
                layers.push(IgpuBitNetLayer {
                    wq: upload_mat(&format!("{pfx}.attn_q.weight"), BITNET_DIM, BITNET_DIM)?,
                    wk: upload_mat(&format!("{pfx}.attn_k.weight"), BITNET_KV_DIM, BITNET_DIM)?,
                    wv: upload_mat(&format!("{pfx}.attn_v.weight"), BITNET_KV_DIM, BITNET_DIM)?,
                    wo: upload_mat(&format!("{pfx}.attn_output.weight"), BITNET_DIM, BITNET_DIM)?,
                    wgate: upload_mat(&format!("{pfx}.ffn_gate.weight"), BITNET_FFN, BITNET_DIM)?,
                    wup: upload_mat(&format!("{pfx}.ffn_up.weight"), BITNET_FFN, BITNET_DIM)?,
                    wdown: upload_mat(&format!("{pfx}.ffn_down.weight"), BITNET_DIM, BITNET_FFN)?,
                });
            }

            let max_vec_bytes = (BITNET_FFN as u64) * 4;
            let x_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("x_in"),
                size: max_vec_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let y_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y_out"),
                size: max_vec_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y_read"),
                size: max_vec_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            Ok(Self {
                adapter_name,
                device,
                queue,
                pipeline,
                bgl,
                layers,
                x_buf,
                y_buf,
                read_buf,
                layers_loaded: layers_to_load,
                exec_lock: Mutex::new(()),
            })
        })
    }

    fn run_matvec(&self, mat: &IgpuMat, x: &[f32], out: &mut [f32]) {
        self.queue.write_buffer(&self.x_buf, 0, bytemuck::cast_slice(x));
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: mat.p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: mat.w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.y_buf.as_entire_binding() },
            ],
        });
        let out_bytes = (mat.rows as u64) * 4;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(mat.rows.div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.y_buf, 0, &self.read_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = self.read_buf.slice(..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().expect("iGPU map_async");
        let data = slice.get_mapped_range().unwrap();
        let vals: &[f32] = bytemuck::cast_slice(&data);
        out[..mat.rows as usize].copy_from_slice(&vals[..mat.rows as usize]);
        drop(data);
        self.read_buf.unmap();
    }

    /// Exécute un pas token BitNet `I2_S` complet sur l'iGPU Intel UHD (`layers_loaded` couches).
    pub fn forward_token(
        &self,
        gguf: &GgufFile,
        token_id: usize,
        pos: usize,
        cache: &mut BitNetKvCache,
    ) -> Result<Vec<f32>, String> {
        let _guard = self.exec_lock.lock().unwrap();
        let emb_bytes = gguf.tensor_bytes("token_embd.weight")?;
        let mut x = vec![0.0f32; BITNET_DIM];
        let row_off = token_id * BITNET_DIM * 2;
        for d in 0..BITNET_DIM {
            x[d] = f16::from_le_bytes([emb_bytes[row_off + d * 2], emb_bytes[row_off + d * 2 + 1]]).to_f32();
        }

        let mut xn = vec![0.0f32; BITNET_DIM];
        let mut q = vec![0.0f32; BITNET_DIM];
        let mut k = vec![0.0f32; BITNET_KV_DIM];
        let mut v = vec![0.0f32; BITNET_KV_DIM];
        let mut attn_out = vec![0.0f32; BITNET_DIM];
        let mut attn_normed = vec![0.0f32; BITNET_DIM];
        let mut proj = vec![0.0f32; BITNET_DIM];
        let mut gate = vec![0.0f32; BITNET_FFN];
        let mut up = vec![0.0f32; BITNET_FFN];
        let mut ffn_normed = vec![0.0f32; BITNET_FFN];

        let group = BITNET_HEADS / BITNET_KV_HEADS;
        let inv_sqrt_hd = 1.0f32 / (BITNET_HD as f32).sqrt();
        let seq_len = pos + 1;
        let half = BITNET_HD / 2;

        for l in 0..self.layers_loaded {
            let ly = &self.layers[l];
            let pfx = format!("blk.{l}");
            rms_norm_cpu(&x, gguf.tensor_f32(&format!("{pfx}.attn_norm.weight"))?, &mut xn, BITNET_RMS_EPS);

            self.run_matvec(&ly.wq, &xn, &mut q);
            self.run_matvec(&ly.wk, &xn, &mut k);
            self.run_matvec(&ly.wv, &xn, &mut v);

            // RoPE + KV cache
            for h in 0..BITNET_HEADS {
                let off = h * BITNET_HD;
                for i in 0..half {
                    let ang = (pos as f32) * BITNET_ROPE_THETA.powf(-2.0 * (i as f32) / (BITNET_HD as f32));
                    let (sn, cs) = ang.sin_cos();
                    let x0 = q[off + i]; let x1 = q[off + half + i];
                    q[off + i] = x0 * cs - x1 * sn;
                    q[off + half + i] = x0 * sn + x1 * cs;
                }
            }
            for h in 0..BITNET_KV_HEADS {
                let off = h * BITNET_HD;
                for i in 0..half {
                    let ang = (pos as f32) * BITNET_ROPE_THETA.powf(-2.0 * (i as f32) / (BITNET_HD as f32));
                    let (sn, cs) = ang.sin_cos();
                    let x0 = k[off + i]; let x1 = k[off + half + i];
                    k[off + i] = x0 * cs - x1 * sn;
                    k[off + half + i] = x0 * sn + x1 * cs;
                }
            }
            let kv_off = pos * BITNET_KV_DIM;
            cache.k[l][kv_off..kv_off + BITNET_KV_DIM].copy_from_slice(&k);
            cache.v[l][kv_off..kv_off + BITNET_KV_DIM].copy_from_slice(&v);

            attn_out.fill(0.0);
            for h in 0..BITNET_HEADS {
                let kvh = h / group;
                let qh = &q[h * BITNET_HD..(h + 1) * BITNET_HD];
                let mut scores = vec![0.0f32; seq_len];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kh = &cache.k[l][t * BITNET_KV_DIM + kvh * BITNET_HD..t * BITNET_KV_DIM + (kvh + 1) * BITNET_HD];
                    let mut dot = 0.0f32;
                    for d in 0..BITNET_HD { dot += qh[d] * kh[d]; }
                    let s = dot * inv_sqrt_hd;
                    scores[t] = s;
                    if s > max_s { max_s = s; }
                }
                let mut sum_e = 0.0f32;
                for t in 0..seq_len { let e = (scores[t] - max_s).exp(); scores[t] = e; sum_e += e; }
                let inv_e = 1.0 / sum_e;
                let ah = &mut attn_out[h * BITNET_HD..(h + 1) * BITNET_HD];
                for t in 0..seq_len {
                    let w = scores[t] * inv_e;
                    let vh = &cache.v[l][t * BITNET_KV_DIM + kvh * BITNET_HD..t * BITNET_KV_DIM + (kvh + 1) * BITNET_HD];
                    for d in 0..BITNET_HD { ah[d] += w * vh[d]; }
                }
            }

            rms_norm_cpu(&attn_out, gguf.tensor_f32(&format!("{pfx}.attn_sub_norm.weight"))?, &mut attn_normed, BITNET_RMS_EPS);
            self.run_matvec(&ly.wo, &attn_normed, &mut proj);
            for i in 0..BITNET_DIM { x[i] += proj[i]; }

            rms_norm_cpu(&x, gguf.tensor_f32(&format!("{pfx}.ffn_norm.weight"))?, &mut xn, BITNET_RMS_EPS);
            self.run_matvec(&ly.wgate, &xn, &mut gate);
            self.run_matvec(&ly.wup, &xn, &mut up);
            for i in 0..BITNET_FFN {
                let g = gate[i].max(0.0);
                gate[i] = (g * g) * up[i];
            }
            rms_norm_cpu(&gate, gguf.tensor_f32(&format!("{pfx}.ffn_sub_norm.weight"))?, &mut ffn_normed, BITNET_RMS_EPS);
            self.run_matvec(&ly.wdown, &ffn_normed, &mut proj);
            for i in 0..BITNET_DIM { x[i] += proj[i]; }
        }

        rms_norm_cpu(&x, gguf.tensor_f32("output_norm.weight")?, &mut xn, BITNET_RMS_EPS);
        Ok(xn)
    }
}
