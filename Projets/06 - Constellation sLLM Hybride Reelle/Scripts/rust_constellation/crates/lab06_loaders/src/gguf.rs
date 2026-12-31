//! gguf.rs — Parseur GGUF v3 *from scratch* zéro-copie via mmap.
//! Supporte les types réels : F32 (0), F16 (1), Q4_0 (2), Q8_0 (8), BF16 (30), I2_S (36).

use crate::safetensors::{BackingStore, LoadMode};
use memmap2::{Advice, Mmap};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q6K = 14,
    BF16 = 30,
    I2S = 36,
    Other = 255,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            14 => Self::Q6K,
            30 => Self::BF16,
            36 => Self::I2S,
            _ => Self::Other,
        }
    }

    pub fn byte_size(&self, n_elements: usize) -> usize {
        match self {
            Self::F32 => n_elements * 4,
            Self::F16 | Self::BF16 => n_elements * 2,
            Self::Q4_0 => (n_elements / 32) * 18,
            Self::Q8_0 => (n_elements / 32) * 34,
            Self::Q6K => (n_elements / 256) * 210,
            // Microsoft BitNet I2_S: n_elements / 4 packed bytes + 32B trailing f32 scale block
            Self::I2S => (n_elements / 4) + 32,
            Self::Other => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    StrArray(Vec<String>),
    OtherArray(usize),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub raw_type: u32,
    pub offset: usize,
    pub byte_len: usize,
}

pub struct GgufFile {
    pub store: BackingStore,
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub file_bytes: usize,
    pub open_ms: f64,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub vocab_tokens: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos + 1 > self.buf.len() { return Err("EOF u8".into()); }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }
    fn read_u16(&mut self) -> Result<u16, String> {
        if self.pos + 2 > self.buf.len() { return Err("EOF u16".into()); }
        let v = u16::from_le_bytes(self.buf[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        Ok(v)
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.buf.len() { return Err("EOF u32".into()); }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        if self.pos + 8 > self.buf.len() { return Err("EOF u64".into()); }
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.read_u32()?))
    }
    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.read_u64()?))
    }
    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        if self.pos + len > self.buf.len() { return Err("EOF str".into()); }
        let s = String::from_utf8_lossy(&self.buf[self.pos..self.pos + len]).into_owned();
        self.pos += len;
        Ok(s)
    }
    fn skip_str(&mut self) -> Result<(), String> {
        let len = self.read_u64()? as usize;
        if self.pos + len > self.buf.len() { return Err("EOF skip_str".into()); }
        self.pos += len;
        Ok(())
    }
    fn read_val(&mut self, vtype: u32, keep_str_array: bool) -> Result<GgufValue, String> {
        Ok(match vtype {
            0 => GgufValue::U8(self.read_u8()?),
            1 => GgufValue::I8(self.read_u8()? as i8),
            2 => GgufValue::U16(self.read_u16()?),
            3 => GgufValue::I16(self.read_u16()? as i16),
            4 => GgufValue::U32(self.read_u32()?),
            5 => GgufValue::I32(self.read_u32()? as i32),
            6 => GgufValue::F32(self.read_f32()?),
            7 => GgufValue::Bool(self.read_u8()? != 0),
            8 => GgufValue::Str(self.read_str()?),
            9 => {
                let et = self.read_u32()?;
                let ln = self.read_u64()? as usize;
                if et == 8 && keep_str_array {
                    let mut out = Vec::with_capacity(ln);
                    for _ in 0..ln {
                        out.push(self.read_str()?);
                    }
                    GgufValue::StrArray(out)
                } else {
                    match et {
                        0 | 1 | 7 => { self.pos += ln; }
                        2 | 3 => { self.pos += ln * 2; }
                        4 | 5 | 6 => { self.pos += ln * 4; }
                        10 | 11 | 12 => { self.pos += ln * 8; }
                        8 => {
                            for _ in 0..ln {
                                self.skip_str()?;
                            }
                        }
                        _ => return Err(format!("unsupported array elem type {et}")),
                    }
                    if self.pos > self.buf.len() { return Err("EOF array".into()); }
                    GgufValue::OtherArray(ln)
                }
            }
            10 => GgufValue::U64(self.read_u64()?),
            11 => GgufValue::I64(self.read_u64()? as i64),
            12 => GgufValue::F64(self.read_f64()?),
            _ => return Err(format!("unknown gguf value type {vtype}")),
        })
    }
}

impl GgufFile {
    pub fn load(path: &Path, mode: LoadMode, load_vocab: bool) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let file_bytes = f.metadata().map_err(|e| e.to_string())?.len() as usize;

        if matches!(mode, LoadMode::MmapCold) {
            unsafe {
                libc::posix_fadvise(f.as_raw_fd(), 0, file_bytes as libc::off_t, libc::POSIX_FADV_DONTNEED);
            }
        }

        let t0 = Instant::now();
        let store = match mode {
            LoadMode::ReadCopy => {
                let mut buf = Vec::with_capacity(file_bytes);
                f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
                BackingStore::Owned(buf)
            }
            LoadMode::MmapCold | LoadMode::MmapWarm | LoadMode::MmapWillNeed => {
                let mmap = unsafe { Mmap::map(&f).map_err(|e| e.to_string())? };
                if matches!(mode, LoadMode::MmapWillNeed) {
                    let _ = mmap.advise(Advice::WillNeed);
                }
                BackingStore::Mmap(mmap)
            }
        };

        let bytes = store.as_bytes();
        if bytes.len() < 24 || &bytes[0..4] != b"GGUF" {
            return Err("Invalid GGUF magic".into());
        }
        let mut cur = Cursor { buf: bytes, pos: 4 };
        let version = cur.read_u32()?;
        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

        let mut kv = HashMap::with_capacity(n_kv);
        let mut vocab_tokens = Vec::new();
        for _ in 0..n_kv {
            let k = cur.read_str()?;
            let vt = cur.read_u32()?;
            let keep = load_vocab && k == "tokenizer.ggml.tokens";
            let v = cur.read_val(vt, keep)?;
            if keep {
                if let GgufValue::StrArray(toks) = v {
                    vocab_tokens = toks;
                    continue;
                }
            }
            kv.insert(k, v);
        }

        let alignment = kv
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_str()?;
            let nd = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            let mut nel: usize = 1;
            for _ in 0..nd {
                let d = cur.read_u64()? as usize;
                nel = nel.saturating_mul(d);
                dims.push(d);
            }
            let raw_type = cur.read_u32()?;
            let ggml_type = GgmlType::from_u32(raw_type);
            let offset = cur.read_u64()? as usize;
            let byte_len = ggml_type.byte_size(nel);
            raw_tensors.push(GgufTensorInfo {
                name,
                dims,
                ggml_type,
                raw_type,
                offset,
                byte_len,
            });
        }

        let rem = cur.pos % alignment;
        let data_offset = if rem == 0 { cur.pos } else { cur.pos + (alignment - rem) };

        let mut tensors = HashMap::with_capacity(n_tensors);
        for t in raw_tensors {
            if data_offset + t.offset + t.byte_len > bytes.len() {
                return Err(format!(
                    "GGUF tensor {} out of bounds: {} + {} + {} > {}",
                    t.name, data_offset, t.offset, t.byte_len, bytes.len()
                ));
            }
            tensors.insert(t.name.clone(), t);
        }

        let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            store,
            version,
            alignment,
            data_offset,
            file_bytes,
            open_ms,
            kv,
            tensors,
            vocab_tokens,
        })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("missing GGUF tensor {name}"))?;
        let s = self.data_offset + info.offset;
        let e = s + info.byte_len;
        Ok(&self.store.as_bytes()[s..e])
    }

    pub fn tensor_f32(&self, name: &str) -> Result<&[f32], String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("missing GGUF tensor {name}"))?;
        if info.ggml_type != GgmlType::F32 {
            return Err(format!("tensor {name} is {:?}, expected F32", info.ggml_type));
        }
        Ok(bytemuck::cast_slice(self.tensor_bytes(name)?))
    }

    /// Pour BitNet I2_S : renvoie (packed_bytes, per_tensor_f32_scale).
    pub fn tensor_i2_s(&self, name: &str) -> Result<(&[u8], f32), String> {
        let info = self.tensors.get(name).ok_or_else(|| format!("missing GGUF tensor {name}"))?;
        if info.ggml_type != GgmlType::I2S {
            return Err(format!("tensor {name} is {:?}, expected I2S", info.ggml_type));
        }
        let raw = self.tensor_bytes(name)?;
        let packed_len = raw.len() - 32;
        let scale = f32::from_le_bytes(raw[packed_len..packed_len + 4].try_into().unwrap());
        Ok((&raw[..packed_len], scale))
    }

    pub fn touch_all_pages(&self) -> u64 {
        let b = self.store.as_bytes();
        let mut acc = 0u64;
        let mut i = 0usize;
        while i < b.len() {
            acc = acc.wrapping_add(b[i] as u64);
            i += 4096;
        }
        acc
    }
}
