//! qwen2.rs — Moteur CPU *from scratch* pour `Qwen2.5-0.5B-Instruct` (GGUF v3 Q4_0 + Q8_0 mmap).
//! Architecture réelle : 24 couches, D=896, FFN=4864 (SwiGLU), GQA 7:1 (14Q / 2KV, HD=64),
//! biais Q/K/V, RoPE theta=1e6, RMSNorm eps=1e-6, vocab=151936.

use crate::gguf::GgufFile;
use half::f16;
use rayon::prelude::*;

pub struct Qwen2Config {
    pub n_layers: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub kv_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub eos_id: usize,
}

impl Qwen2Config {
    pub fn from_gguf(g: &GgufFile) -> Self {
        let n_layers = g.kv.get("qwen2.block_count").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
        let dim = g.kv.get("qwen2.embedding_length").and_then(|v| v.as_u64()).unwrap_or(896) as usize;
        let ffn_dim = g.kv.get("qwen2.feed_forward_length").and_then(|v| v.as_u64()).unwrap_or(4864) as usize;
        let n_heads = g.kv.get("qwen2.attention.head_count").and_then(|v| v.as_u64()).unwrap_or(14) as usize;
        let n_kv_heads = g.kv.get("qwen2.attention.head_count_kv").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
        let head_dim = dim / n_heads;
        let kv_dim = n_kv_heads * head_dim;
        let vocab_size = g.tensors.get("token_embd.weight").map(|t| t.dims[1]).unwrap_or(151936);
        let rope_theta = g.kv.get("qwen2.rope.freq_base").and_then(|v| v.as_f32()).unwrap_or(1_000_000.0);
        let rms_eps = g.kv.get("qwen2.attention.layer_norm_rms_epsilon").and_then(|v| v.as_f32()).unwrap_or(1e-6);
        let eos_id = g.kv.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).unwrap_or(151645) as usize;
        Self {
            n_layers, dim, ffn_dim, n_heads, n_kv_heads, head_dim, kv_dim, vocab_size, rope_theta, rms_eps, eos_id,
        }
    }
}

#[inline]
pub fn dequant_q4_0_row(row_bytes: &[u8], out: &mut [f32]) {
    let n_blocks = out.len() / 32;
    for b in 0..n_blocks {
        let blk = &row_bytes[b * 18..(b + 1) * 18];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let base = b * 32;
        for j in 0..16 {
            let byte = qs[j];
            out[base + j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
            out[base + j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
        }
    }
}

pub fn gemv_q4_0_cpu(w_bytes: &[u8], x: &[f32], bias: Option<&[f32]>, out: &mut [f32], cols: usize) {
    let n_blocks = cols / 32;
    let row_stride = n_blocks * 18;
    out.par_iter_mut().enumerate().for_each(|(r, y_r)| {
        let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
        let mut sum = 0.0f32;
        for b in 0..n_blocks {
            let blk = &row[b * 18..(b + 1) * 18];
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let qs = &blk[2..18];
            let xb = &x[b * 32..(b + 1) * 32];
            let mut bsum = 0.0f32;
            for j in 0..16 {
                let byte = qs[j];
                let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                let q1 = ((byte >> 4) as i32 - 8) as f32;
                bsum += q0 * xb[j] + q1 * xb[j + 16];
            }
            sum += d * bsum;
        }
        *y_r = sum + bias.map_or(0.0, |bi| bi[r]);
    });
}

pub fn gemv_q8_0_cpu(w_bytes: &[u8], x: &[f32], out: &mut [f32], cols: usize) {
    let n_blocks = cols / 32;
    let row_stride = n_blocks * 34;
    out.par_iter_mut().enumerate().for_each(|(r, y_r)| {
        let row = &w_bytes[r * row_stride..(r + 1) * row_stride];
        let mut sum = 0.0f32;
        for b in 0..n_blocks {
            let blk = &row[b * 34..(b + 1) * 34];
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let qs = &blk[2..34];
            let xb = &x[b * 32..(b + 1) * 32];
            let mut bsum = 0.0f32;
            for j in 0..32 {
                bsum += (qs[j] as i8 as f32) * xb[j];
            }
            sum += d * bsum;
        }
        *y_r = sum;
    });
}

#[inline]
pub fn rms_norm_cpu(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn apply_rope_neox(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let off = h * head_dim;
        for i in 0..half {
            let freq = theta.powf(-2.0 * (i as f32) / (head_dim as f32));
            let ang = (pos as f32) * freq;
            let (sn, cs) = ang.sin_cos();
            let x0 = vec[off + i];
            let x1 = vec[off + half + i];
            vec[off + i] = x0 * cs - x1 * sn;
            vec[off + half + i] = x0 * sn + x1 * cs;
        }
    }
}

pub struct Qwen2KvCache {
    pub max_seq: usize,
    pub kv_dim: usize,
    pub k: Vec<Vec<f32>>, // [n_layers][max_seq * kv_dim]
    pub v: Vec<Vec<f32>>,
}

impl Qwen2KvCache {
    pub fn new(cfg: &Qwen2Config, max_seq: usize) -> Self {
        Self {
            max_seq,
            kv_dim: cfg.kv_dim,
            k: (0..cfg.n_layers).map(|_| vec![0.0f32; max_seq * cfg.kv_dim]).collect(),
            v: (0..cfg.n_layers).map(|_| vec![0.0f32; max_seq * cfg.kv_dim]).collect(),
        }
    }
    pub fn clear(&mut self) {
        for l in 0..self.k.len() {
            self.k[l].fill(0.0);
            self.v[l].fill(0.0);
        }
    }
}

pub struct Qwen2CpuModel<'a> {
    pub gguf: &'a GgufFile,
    pub cfg: Qwen2Config,
}

impl<'a> Qwen2CpuModel<'a> {
    pub fn new(gguf: &'a GgufFile) -> Self {
        let cfg = Qwen2Config::from_gguf(gguf);
        Self { gguf, cfg }
    }

    /// Forward d'un token à la position `pos`, met à jour `cache` et renvoie les logits (si `compute_logits`).
    pub fn forward_token(
        &self,
        token_id: usize,
        pos: usize,
        cache: &mut Qwen2KvCache,
        compute_logits: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let c = &self.cfg;
        let emb_bytes = self.gguf.tensor_bytes("token_embd.weight")?;
        let row_stride = (c.dim / 32) * 18;
        let mut x = vec![0.0f32; c.dim];
        dequant_q4_0_row(&emb_bytes[token_id * row_stride..(token_id + 1) * row_stride], &mut x);

        let mut xn = vec![0.0f32; c.dim];
        let mut q = vec![0.0f32; c.dim];
        let mut k = vec![0.0f32; c.kv_dim];
        let mut v = vec![0.0f32; c.kv_dim];
        let mut attn_out = vec![0.0f32; c.dim];
        let mut proj = vec![0.0f32; c.dim];
        let mut gate = vec![0.0f32; c.ffn_dim];
        let mut up = vec![0.0f32; c.ffn_dim];

        let group = c.n_heads / c.n_kv_heads;
        let inv_sqrt_hd = 1.0f32 / (c.head_dim as f32).sqrt();
        let seq_len = pos + 1;

        for l in 0..c.n_layers {
            let pfx = format!("blk.{l}");
            rms_norm_cpu(&x, self.gguf.tensor_f32(&format!("{pfx}.attn_norm.weight"))?, &mut xn, c.rms_eps);

            gemv_q4_0_cpu(
                self.gguf.tensor_bytes(&format!("{pfx}.attn_q.weight"))?,
                &xn,
                self.gguf.tensor_f32(&format!("{pfx}.attn_q.bias")).ok(),
                &mut q,
                c.dim,
            );
            gemv_q4_0_cpu(
                self.gguf.tensor_bytes(&format!("{pfx}.attn_k.weight"))?,
                &xn,
                self.gguf.tensor_f32(&format!("{pfx}.attn_k.bias")).ok(),
                &mut k,
                c.dim,
            );
            gemv_q4_0_cpu(
                self.gguf.tensor_bytes(&format!("{pfx}.attn_v.weight"))?,
                &xn,
                self.gguf.tensor_f32(&format!("{pfx}.attn_v.bias")).ok(),
                &mut v,
                c.dim,
            );

            apply_rope_neox(&mut q, c.n_heads, c.head_dim, pos, c.rope_theta);
            apply_rope_neox(&mut k, c.n_kv_heads, c.head_dim, pos, c.rope_theta);

            let kv_off = pos * c.kv_dim;
            cache.k[l][kv_off..kv_off + c.kv_dim].copy_from_slice(&k);
            cache.v[l][kv_off..kv_off + c.kv_dim].copy_from_slice(&v);

            // GQA decode attention over 0..=pos
            attn_out.fill(0.0);
            for h in 0..c.n_heads {
                let kvh = h / group;
                let qh = &q[h * c.head_dim..(h + 1) * c.head_dim];
                let mut scores = vec![0.0f32; seq_len];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kh = &cache.k[l][t * c.kv_dim + kvh * c.head_dim..t * c.kv_dim + (kvh + 1) * c.head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..c.head_dim {
                        dot += qh[d] * kh[d];
                    }
                    let s = dot * inv_sqrt_hd;
                    scores[t] = s;
                    if s > max_s { max_s = s; }
                }
                let mut sum_e = 0.0f32;
                for t in 0..seq_len {
                    let e = (scores[t] - max_s).exp();
                    scores[t] = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e;
                let ah = &mut attn_out[h * c.head_dim..(h + 1) * c.head_dim];
                for t in 0..seq_len {
                    let w = scores[t] * inv_e;
                    let vh = &cache.v[l][t * c.kv_dim + kvh * c.head_dim..t * c.kv_dim + (kvh + 1) * c.head_dim];
                    for d in 0..c.head_dim {
                        ah[d] += w * vh[d];
                    }
                }
            }

            gemv_q4_0_cpu(
                self.gguf.tensor_bytes(&format!("{pfx}.attn_output.weight"))?,
                &attn_out,
                None,
                &mut proj,
                c.dim,
            );
            for i in 0..c.dim { x[i] += proj[i]; }

            rms_norm_cpu(&x, self.gguf.tensor_f32(&format!("{pfx}.ffn_norm.weight"))?, &mut xn, c.rms_eps);
            gemv_q4_0_cpu(self.gguf.tensor_bytes(&format!("{pfx}.ffn_gate.weight"))?, &xn, None, &mut gate, c.dim);
            gemv_q4_0_cpu(self.gguf.tensor_bytes(&format!("{pfx}.ffn_up.weight"))?, &xn, None, &mut up, c.dim);
            for i in 0..c.ffn_dim {
                let g = gate[i];
                gate[i] = (g / (1.0 + (-g).exp())) * up[i];
            }
            gemv_q4_0_cpu(self.gguf.tensor_bytes(&format!("{pfx}.ffn_down.weight"))?, &gate, None, &mut proj, c.ffn_dim);
            for i in 0..c.dim { x[i] += proj[i]; }
        }

        rms_norm_cpu(&x, self.gguf.tensor_f32("output_norm.weight")?, &mut xn, c.rms_eps);
        if !compute_logits {
            return Ok((xn, Vec::new()));
        }
        let mut logits = vec![0.0f32; c.vocab_size];
        gemv_q8_0_cpu(self.gguf.tensor_bytes("output.weight")?, &xn, &mut logits, c.dim);
        Ok((xn, logits))
    }

    /// Décode un ID de token en chaîne lisible depuis `tokenizer.ggml.tokens` (Byte-level GPT-2 BPE).
    pub fn decode_token(&self, id: usize) -> String {
        if id >= self.gguf.vocab_tokens.len() {
            return format!("<{id}>");
        }
        self.gguf.vocab_tokens[id]
            .replace('\u{0120}', " ")
            .replace('\u{010A}', "\n")
    }
}
