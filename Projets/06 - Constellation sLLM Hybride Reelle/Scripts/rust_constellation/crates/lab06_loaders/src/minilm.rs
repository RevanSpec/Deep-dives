//! minilm.rs — Encodeur sémantique réel `sentence-transformers/all-MiniLM-L6-v2`
//! (BERT 6 couches, D=384, H=12, FFN=1536, GELU, LayerNorm, Mean-Pool + L2-Norm)
//! chargé zéro-copie via SafeTensors mmap + WordPiece natif depuis `tokenizer.json`.

use crate::safetensors::{LoadMode, SafeTensorsFile};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const MINILM_DIM: usize = 384;
pub const MINILM_HEADS: usize = 12;
pub const MINILM_HD: usize = 32;
pub const MINILM_FFN: usize = 1536;
pub const MINILM_LAYERS: usize = 6;
pub const MINILM_LN_EPS: f32 = 1e-12;

pub struct WordPieceTokenizer {
    vocab: HashMap<String, usize>,
    cls_id: usize,
    sep_id: usize,
    unk_id: usize,
}

impl WordPieceTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let v: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let map = v["model"]["vocab"]
            .as_object()
            .ok_or("missing model.vocab in tokenizer.json")?;
        let mut vocab = HashMap::with_capacity(map.len());
        for (k, id) in map {
            if let Some(n) = id.as_u64() {
                vocab.insert(k.clone(), n as usize);
            }
        }
        let cls_id = *vocab.get("[CLS]").unwrap_or(&101);
        let sep_id = *vocab.get("[SEP]").unwrap_or(&102);
        let unk_id = *vocab.get("[UNK]").unwrap_or(&100);
        Ok(Self { vocab, cls_id, sep_id, unk_id })
    }

    pub fn encode(&self, text: &str, max_len: usize) -> Vec<usize> {
        let mut ids = vec![self.cls_id];
        let lower = text.to_lowercase();
        // Basic BERT pre-tokenization: split whitespace and isolate ASCII punctuation
        let mut words = Vec::new();
        let mut cur = String::new();
        for ch in lower.chars() {
            if ch.is_whitespace() {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
            } else if ch.is_ascii_punctuation() {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
                words.push(ch.to_string());
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            words.push(cur);
        }

        for word in words {
            if ids.len() + 1 >= max_len {
                break;
            }
            if let Some(&id) = self.vocab.get(&word) {
                ids.push(id);
                continue;
            }
            let chars: Vec<char> = word.chars().collect();
            let mut start = 0usize;
            let mut sub_ids = Vec::new();
            let mut bad = false;
            while start < chars.len() {
                let mut end = chars.len();
                let mut found = None;
                while start < end {
                    let piece: String = if start == 0 {
                        chars[start..end].iter().collect()
                    } else {
                        let mut s = String::from("##");
                        for &c in &chars[start..end] {
                            s.push(c);
                        }
                        s
                    };
                    if let Some(&id) = self.vocab.get(&piece) {
                        found = Some(id);
                        break;
                    }
                    end -= 1;
                }
                if let Some(id) = found {
                    sub_ids.push(id);
                    start = end;
                } else {
                    bad = true;
                    break;
                }
            }
            if bad {
                ids.push(self.unk_id);
            } else {
                for id in sub_ids {
                    if ids.len() + 1 >= max_len {
                        break;
                    }
                    ids.push(id);
                }
            }
        }
        ids.push(self.sep_id);
        ids
    }
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    // Exact erf GELU (matches PyTorch BERT default): 0.5 * x * (1 + erf(x / sqrt(2)))
    // Fast accurate erf approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7)
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * az);
    let poly = t * (0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = sign * (1.0 - poly * (-az * az).exp());
    0.5 * x * (1.0 + erf)
}

#[inline]
fn layer_norm_inplace(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + MINILM_LN_EPS).sqrt();
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// Linear projection Y[T, out] = X[T, in] * W[out, in]^T + bias[out]
fn linear_seq(x: &[f32], w: &[f32], b: &[f32], t_len: usize, in_d: usize, out_d: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; t_len * out_d];
    y.par_chunks_mut(out_d).enumerate().for_each(|(t, y_row)| {
        let xr = &x[t * in_d..(t + 1) * in_d];
        for o in 0..out_d {
            let wr = &w[o * in_d..(o + 1) * in_d];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let chunks = in_d / 4;
            for k in 0..chunks {
                let j = k * 4;
                s0 += xr[j] * wr[j];
                s1 += xr[j + 1] * wr[j + 1];
                s2 += xr[j + 2] * wr[j + 2];
                s3 += xr[j + 3] * wr[j + 3];
            }
            let mut s = (s0 + s1) + (s2 + s3);
            for j in (chunks * 4)..in_d {
                s += xr[j] * wr[j];
            }
            y_row[o] = s + b[o];
        }
    });
    y
}

pub struct MiniLmEncoder {
    pub st: SafeTensorsFile,
    pub tokenizer: WordPieceTokenizer,
}

impl MiniLmEncoder {
    pub fn load(dir: &Path, mode: LoadMode) -> Result<Self, String> {
        let st = SafeTensorsFile::load(&dir.join("model.safetensors"), mode)?;
        let tokenizer = WordPieceTokenizer::from_file(&dir.join("tokenizer.json"))?;
        Ok(Self { st, tokenizer })
    }

    pub fn encode_text(&self, text: &str) -> Result<([f32; MINILM_DIM], Vec<usize>), String> {
        let ids = self.tokenizer.encode(text, 128);
        let emb = self.forward_ids(&ids)?;
        Ok((emb, ids))
    }

    pub fn forward_ids(&self, ids: &[usize]) -> Result<[f32; MINILM_DIM], String> {
        let t_len = ids.len();
        let word_emb = self.st.tensor_f32("embeddings.word_embeddings.weight")?;
        let pos_emb = self.st.tensor_f32("embeddings.position_embeddings.weight")?;
        let type_emb = self.st.tensor_f32("embeddings.token_type_embeddings.weight")?;
        let emb_ln_w = self.st.tensor_f32("embeddings.LayerNorm.weight")?;
        let emb_ln_b = self.st.tensor_f32("embeddings.LayerNorm.bias")?;

        let mut hidden = vec![0.0f32; t_len * MINILM_DIM];
        for (t, &tid) in ids.iter().enumerate() {
            let w_off = tid * MINILM_DIM;
            let p_off = t * MINILM_DIM;
            let row = &mut hidden[t * MINILM_DIM..(t + 1) * MINILM_DIM];
            for d in 0..MINILM_DIM {
                row[d] = word_emb[w_off + d] + pos_emb[p_off + d] + type_emb[d];
            }
            layer_norm_inplace(row, emb_ln_w, emb_ln_b);
        }

        let inv_sqrt_hd = 1.0f32 / (MINILM_HD as f32).sqrt();
        for l in 0..MINILM_LAYERS {
            let pfx = format!("encoder.layer.{l}");
            let q = linear_seq(
                &hidden,
                self.st.tensor_f32(&format!("{pfx}.attention.self.query.weight"))?,
                self.st.tensor_f32(&format!("{pfx}.attention.self.query.bias"))?,
                t_len,
                MINILM_DIM,
                MINILM_DIM,
            );
            let k = linear_seq(
                &hidden,
                self.st.tensor_f32(&format!("{pfx}.attention.self.key.weight"))?,
                self.st.tensor_f32(&format!("{pfx}.attention.self.key.bias"))?,
                t_len,
                MINILM_DIM,
                MINILM_DIM,
            );
            let v = linear_seq(
                &hidden,
                self.st.tensor_f32(&format!("{pfx}.attention.self.value.weight"))?,
                self.st.tensor_f32(&format!("{pfx}.attention.self.value.bias"))?,
                t_len,
                MINILM_DIM,
                MINILM_DIM,
            );

            // Multi-head bidirectional self-attention
            let mut ctx = vec![0.0f32; t_len * MINILM_DIM];
            for h in 0..MINILM_HEADS {
                let hoff = h * MINILM_HD;
                let mut scores = vec![0.0f32; t_len];
                for i in 0..t_len {
                    let qi = &q[i * MINILM_DIM + hoff..i * MINILM_DIM + hoff + MINILM_HD];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..t_len {
                        let kj = &k[j * MINILM_DIM + hoff..j * MINILM_DIM + hoff + MINILM_HD];
                        let mut dot = 0.0f32;
                        for d in 0..MINILM_HD {
                            dot += qi[d] * kj[d];
                        }
                        let s = dot * inv_sqrt_hd;
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for j in 0..t_len {
                        let e = (scores[j] - max_s).exp();
                        scores[j] = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e;
                    let ci = &mut ctx[i * MINILM_DIM + hoff..i * MINILM_DIM + hoff + MINILM_HD];
                    for j in 0..t_len {
                        let w = scores[j] * inv_e;
                        let vj = &v[j * MINILM_DIM + hoff..j * MINILM_DIM + hoff + MINILM_HD];
                        for d in 0..MINILM_HD {
                            ci[d] += w * vj[d];
                        }
                    }
                }
            }

            // Attention output dense + residual + LayerNorm
            let attn_out = linear_seq(
                &ctx,
                self.st.tensor_f32(&format!("{pfx}.attention.output.dense.weight"))?,
                self.st.tensor_f32(&format!("{pfx}.attention.output.dense.bias"))?,
                t_len,
                MINILM_DIM,
                MINILM_DIM,
            );
            let attn_ln_w = self.st.tensor_f32(&format!("{pfx}.attention.output.LayerNorm.weight"))?;
            let attn_ln_b = self.st.tensor_f32(&format!("{pfx}.attention.output.LayerNorm.bias"))?;
            for t in 0..t_len {
                let row = &mut hidden[t * MINILM_DIM..(t + 1) * MINILM_DIM];
                let arow = &attn_out[t * MINILM_DIM..(t + 1) * MINILM_DIM];
                for d in 0..MINILM_DIM {
                    row[d] += arow[d];
                }
                layer_norm_inplace(row, attn_ln_w, attn_ln_b);
            }

            // FFN: intermediate (384->1536) + GELU + output (1536->384) + residual + LayerNorm
            let mut inter = linear_seq(
                &hidden,
                self.st.tensor_f32(&format!("{pfx}.intermediate.dense.weight"))?,
                self.st.tensor_f32(&format!("{pfx}.intermediate.dense.bias"))?,
                t_len,
                MINILM_DIM,
                MINILM_FFN,
            );
            for v in &mut inter {
                *v = gelu_exact(*v);
            }
            let ffn_out = linear_seq(
                &inter,
                self.st.tensor_f32(&format!("{pfx}.output.dense.weight"))?,
                self.st.tensor_f32(&format!("{pfx}.output.dense.bias"))?,
                t_len,
                MINILM_FFN,
                MINILM_DIM,
            );
            let out_ln_w = self.st.tensor_f32(&format!("{pfx}.output.LayerNorm.weight"))?;
            let out_ln_b = self.st.tensor_f32(&format!("{pfx}.output.LayerNorm.bias"))?;
            for t in 0..t_len {
                let row = &mut hidden[t * MINILM_DIM..(t + 1) * MINILM_DIM];
                let frow = &ffn_out[t * MINILM_DIM..(t + 1) * MINILM_DIM];
                for d in 0..MINILM_DIM {
                    row[d] += frow[d];
                }
                layer_norm_inplace(row, out_ln_w, out_ln_b);
            }
        }

        // Mean pooling + L2 normalization (exact sentence-transformers/all-MiniLM-L6-v2 pipeline)
        let mut emb = [0.0f32; MINILM_DIM];
        let inv_t = 1.0f32 / (t_len as f32);
        for t in 0..t_len {
            for d in 0..MINILM_DIM {
                emb[d] += hidden[t * MINILM_DIM + d] * inv_t;
            }
        }
        let norm = emb.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
        for v in &mut emb {
            *v /= norm;
        }
        Ok(emb)
    }
}
