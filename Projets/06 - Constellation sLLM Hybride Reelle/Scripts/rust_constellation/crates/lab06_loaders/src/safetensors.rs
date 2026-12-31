//! safetensors.rs — Parseur SafeTensors zéro-copie via mmap (+ mode Cold/Warm/Read pour J2).

use memmap2::{Advice, Mmap};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Debug, Deserialize)]
pub struct StTensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

pub enum BackingStore {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl BackingStore {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            BackingStore::Mmap(m) => m.as_ref(),
            BackingStore::Owned(v) => v.as_slice(),
        }
    }
}

pub struct SafeTensorsFile {
    pub store: BackingStore,
    pub data_offset: usize,
    pub tensors: HashMap<String, StTensorMeta>,
    pub file_bytes: usize,
    pub open_ms: f64,
}

#[derive(Clone, Copy, Debug)]
pub enum LoadMode {
    MmapCold,       // posix_fadvise(DONTNEED) before mmap
    MmapWarm,       // direct mmap (warm page cache)
    MmapWillNeed,   // mmap + MADV_WILLNEED
    ReadCopy,       // standard File::read_to_end into heap Vec<u8>
}

impl SafeTensorsFile {
    pub fn load(path: &Path, mode: LoadMode) -> Result<Self, String> {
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
        if bytes.len() < 8 {
            return Err("SafeTensors file too short".into());
        }
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if 8 + hdr_len > bytes.len() {
            return Err(format!("SafeTensors header out of bounds: {hdr_len}"));
        }
        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&bytes[8..8 + hdr_len]).map_err(|e| e.to_string())?;
        let data_offset = 8 + hdr_len;
        let mut tensors = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let meta: StTensorMeta = serde_json::from_value(v).map_err(|e| format!("{k}: {e}"))?;
            if meta.data_offsets[1] > bytes.len() - data_offset || meta.data_offsets[0] > meta.data_offsets[1] {
                return Err(format!("Tensor {k} offsets out of bounds"));
            }
            tensors.insert(k, meta);
        }
        let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            store,
            data_offset,
            tensors,
            file_bytes,
            open_ms,
        })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let meta = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let s = self.data_offset + meta.data_offsets[0];
        let e = self.data_offset + meta.data_offsets[1];
        Ok(&self.store.as_bytes()[s..e])
    }

    /// Zéro-copie si aligné 4 octets (cas standard SafeTensors), retourne une vue `&[f32]` directe.
    pub fn tensor_f32(&self, name: &str) -> Result<&[f32], String> {
        let meta = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if meta.dtype != "F32" {
            return Err(format!("tensor {name} is {}, expected F32", meta.dtype));
        }
        let raw = self.tensor_bytes(name)?;
        Ok(bytemuck::cast_slice(raw))
    }

    /// Force la lecture de toutes les pages (mesure Cold vs Warm page-fault bandwidth).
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
