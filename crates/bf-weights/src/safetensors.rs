//! Low-overhead sharded `.safetensors` reader.
//!
//! Opening a checkpoint reads only the small JSON header of each shard via
//! positioned file I/O; shard payloads are never eagerly mapped or read. Tensor
//! reads use `pread` (`FileExt::read_exact_at`) or a lazily created `mmap`, and
//! [`SafetensorsStore::slice_file_range`] exposes exact `(path, offset, len)`
//! ranges for direct `MTLIOCommandQueue` NVMe-to-GPU loads.

use crate::{Result, WeightsError};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Best-effort hint on macOS to bypass the unified buffer cache when reading
/// large checkpoint shards so weight loads do not duplicate gigabytes in page cache.
#[cfg(target_os = "macos")]
pub fn set_file_nocache(file: &File) {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    let _ = unsafe { libc::fcntl(fd, libc::F_NOCACHE, 1 as libc::c_int) };
    let _ = unsafe { libc::fcntl(fd, libc::F_RDAHEAD, 0 as libc::c_int) };
}

#[cfg(not(target_os = "macos"))]
pub fn set_file_nocache(_file: &File) {}

fn set_nocache(file: &File) {
    set_file_nocache(file);
}

/// Safetensors tensor data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    BF16,
    F16,
    F32,
    F64,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F8E4M3,
    F8E8M0,
}

impl DType {
    /// Size in bytes of one element of this dtype.
    pub fn element_bytes(&self) -> usize {
        match self {
            DType::BF16 | DType::F16 | DType::U16 | DType::I16 => 2,
            DType::F32 | DType::U32 | DType::I32 => 4,
            DType::F64 | DType::U64 | DType::I64 => 8,
            DType::U8 | DType::I8 | DType::F8E4M3 | DType::F8E8M0 => 1,
        }
    }

    /// Parse the dtype string used in safetensors headers.
    pub fn from_header_str(value: &str) -> Option<Self> {
        match value {
            "BF16" => Some(DType::BF16),
            "F16" => Some(DType::F16),
            "F32" => Some(DType::F32),
            "F64" => Some(DType::F64),
            "U8" => Some(DType::U8),
            "I8" => Some(DType::I8),
            "U16" => Some(DType::U16),
            "I16" => Some(DType::I16),
            "U32" => Some(DType::U32),
            "I32" => Some(DType::I32),
            "U64" => Some(DType::U64),
            "I64" => Some(DType::I64),
            "F8_E4M3" => Some(DType::F8E4M3),
            "F8_E8M0" => Some(DType::F8E8M0),
            _ => None,
        }
    }

    /// Safetensors header spelling for this dtype.
    pub fn as_header_str(&self) -> &'static str {
        match self {
            DType::BF16 => "BF16",
            DType::F16 => "F16",
            DType::F32 => "F32",
            DType::F64 => "F64",
            DType::U8 => "U8",
            DType::I8 => "I8",
            DType::U16 => "U16",
            DType::I16 => "I16",
            DType::U32 => "U32",
            DType::I32 => "I32",
            DType::U64 => "U64",
            DType::I64 => "I64",
            DType::F8E4M3 => "F8_E4M3",
            DType::F8E8M0 => "F8_E8M0",
        }
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_header_str())
    }
}

/// Metadata for one tensor inside a safetensors shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub shard_path: PathBuf,
    pub file_offset: u64,
    pub byte_len: usize,
}

/// Exact contiguous byte range of one tensor slice inside a shard file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileByteRange {
    pub path: PathBuf,
    pub file_offset: u64,
    pub byte_len: usize,
}

/// A zero-copy view of a tensor backed by a lazily created `mmap`.
pub struct MappedTensor {
    mmap: Arc<Mmap>,
    offset: usize,
    len: usize,
}

impl MappedTensor {
    /// Borrow the tensor bytes directly from the memory map.
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap[self.offset..self.offset + self.len]
    }

    /// Length of the tensor in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the tensor has zero bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl std::fmt::Debug for MappedTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedTensor")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct RawHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Sharded `.safetensors` checkpoint reader.
pub struct SafetensorsStore {
    tensors: HashMap<String, TensorInfo>,
    files: HashMap<PathBuf, File>,
    mmaps: Mutex<HashMap<PathBuf, Arc<Mmap>>>,
}

impl std::fmt::Debug for SafetensorsStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafetensorsStore")
            .field("tensor_count", &self.tensors.len())
            .field("shard_count", &self.files.len())
            .finish()
    }
}

impl SafetensorsStore {
    /// Open a checkpoint directory containing either `model.safetensors.index.json`
    /// or a single `model.safetensors`.
    ///
    /// Only the 8-byte header length and JSON header of each shard are read at
    /// open time; tensor payloads are read lazily on demand.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let index_bytes = std::fs::read(&index_path).map_err(|source| WeightsError::Io {
                path: index_path.clone(),
                source,
            })?;
            let index: SafetensorsIndex = serde_json::from_slice(&index_bytes)
                .map_err(|source| WeightsError::IndexJson { path: index_path, source })?;

            let shard_names: BTreeSet<&str> =
                index.weight_map.values().map(String::as_str).collect();
            let mut store = Self {
                tensors: HashMap::new(),
                files: HashMap::new(),
                mmaps: Mutex::new(HashMap::new()),
            };
            for shard_name in shard_names {
                let shard_path = dir.join(shard_name);
                store.index_shard(&shard_path, Some((&index.weight_map, shard_name)))?;
            }

            for (tensor_name, shard_name) in &index.weight_map {
                let info = store.tensors.get(tensor_name).ok_or_else(|| {
                    WeightsError::InvalidHeader {
                        path: dir.join(shard_name),
                        message: format!(
                            "index references tensor `{tensor_name}` not present in declared shard `{shard_name}`"
                        ),
                    }
                })?;
                let expected_path = dir.join(shard_name);
                if info.shard_path != expected_path {
                    return Err(WeightsError::InvalidHeader {
                        path: expected_path,
                        message: format!(
                            "index maps tensor `{tensor_name}` to `{shard_name}`, but header came from `{}`",
                            info.shard_path.display()
                        ),
                    });
                }
            }
            Ok(store)
        } else {
            let single_path = dir.join("model.safetensors");
            if !single_path.exists() {
                return Err(WeightsError::MissingCheckpoint(dir.to_path_buf()));
            }
            let mut store = Self {
                tensors: HashMap::new(),
                files: HashMap::new(),
                mmaps: Mutex::new(HashMap::new()),
            };
            store.index_shard(&single_path, None)?;
            Ok(store)
        }
    }

    fn index_shard(
        &mut self,
        shard_path: &Path,
        weight_map_filter: Option<(&HashMap<String, String>, &str)>,
    ) -> Result<()> {
        if self.files.contains_key(shard_path) {
            return Ok(());
        }
        let file = File::open(shard_path).map_err(|source| WeightsError::Io {
            path: shard_path.to_path_buf(),
            source,
        })?;
        let file_len = file
            .metadata()
            .map_err(|source| WeightsError::Io {
                path: shard_path.to_path_buf(),
                source,
            })?
            .len();
        if file_len < 8 {
            return Err(WeightsError::InvalidHeader {
                path: shard_path.to_path_buf(),
                message: format!("file is too short for an 8-byte header length ({file_len} bytes)"),
            });
        }

        let mut len_buf = [0u8; 8];
        file.read_exact_at(&mut len_buf, 0)
            .map_err(|source| WeightsError::Io {
                path: shard_path.to_path_buf(),
                source,
            })?;
        let header_len = u64::from_le_bytes(len_buf);
        let data_start = 8u64.checked_add(header_len).ok_or_else(|| {
            WeightsError::InvalidHeader {
                path: shard_path.to_path_buf(),
                message: "header length overflow".to_string(),
            }
        })?;
        if data_start > file_len {
            return Err(WeightsError::InvalidHeader {
                path: shard_path.to_path_buf(),
                message: format!(
                    "header length {header_len} plus 8 exceeds file length {file_len}"
                ),
            });
        }
        const MAX_HEADER_BYTES: u64 = 256 * 1024 * 1024;
        if header_len > MAX_HEADER_BYTES {
            return Err(WeightsError::InvalidHeader {
                path: shard_path.to_path_buf(),
                message: format!("header length {header_len} exceeds {MAX_HEADER_BYTES} bytes"),
            });
        }
        let header_len_usize = usize::try_from(header_len).map_err(|_| {
            WeightsError::InvalidHeader {
                path: shard_path.to_path_buf(),
                message: format!("header length {header_len} does not fit in usize"),
            }
        })?;
        let mut header_bytes = vec![0u8; header_len_usize];
        file.read_exact_at(&mut header_bytes, 8)
            .map_err(|source| WeightsError::Io {
                path: shard_path.to_path_buf(),
                source,
            })?;

        let header_value: serde_json::Value =
            serde_json::from_slice(&header_bytes).map_err(|source| WeightsError::InvalidHeader {
                path: shard_path.to_path_buf(),
                message: format!("header is not valid JSON: {source}"),
            })?;
        let mut header_object = match header_value {
            serde_json::Value::Object(map) => map,
            _ => {
                return Err(WeightsError::InvalidHeader {
                    path: shard_path.to_path_buf(),
                    message: "header JSON root is not an object".to_string(),
                });
            }
        };
        header_object.remove("__metadata__");
        let entries: HashMap<String, RawHeaderEntry> =
            serde_json::from_value(serde_json::Value::Object(header_object)).map_err(|source| {
                WeightsError::InvalidHeader {
                    path: shard_path.to_path_buf(),
                    message: format!("invalid tensor entry in header: {source}"),
                }
            })?;

        for (name, raw) in entries {
            if let Some((weight_map, shard_name)) = weight_map_filter {
                if weight_map.get(&name).map(String::as_str) != Some(shard_name) {
                    continue;
                }
            }
            let dtype =
                DType::from_header_str(&raw.dtype).ok_or_else(|| WeightsError::UnsupportedDType {
                    tensor: name.clone(),
                    dtype: raw.dtype.clone(),
                })?;
            let begin = raw.data_offsets[0];
            let end = raw.data_offsets[1];
            if begin > end {
                return Err(WeightsError::InvalidTensorMeta {
                    tensor: name.clone(),
                    message: format!("data_offsets begin {begin} > end {end}"),
                });
            }
            let payload_end = data_start
                .checked_add(end)
                .ok_or_else(|| WeightsError::InvalidTensorMeta {
                    tensor: name.clone(),
                    message: "data_offsets overflow".to_string(),
                })?;
            if payload_end > file_len {
                return Err(WeightsError::InvalidTensorMeta {
                    tensor: name.clone(),
                    message: format!(
                        "data range ends at {payload_end}, beyond file length {file_len}"
                    ),
                });
            }
            let byte_len_u64 = end - begin;
            let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
                WeightsError::InvalidTensorMeta {
                    tensor: name.clone(),
                    message: format!("byte length {byte_len_u64} does not fit in usize"),
                }
            })?;
            let mut numel = 1usize;
            for &dim in &raw.shape {
                numel = numel.checked_mul(dim).ok_or_else(|| {
                    WeightsError::InvalidTensorMeta {
                        tensor: name.clone(),
                        message: "shape product overflow".to_string(),
                    }
                })?;
            }
            let expected_bytes =
                numel
                    .checked_mul(dtype.element_bytes())
                    .ok_or_else(|| WeightsError::InvalidTensorMeta {
                        tensor: name.clone(),
                        message: "shape byte length overflow".to_string(),
                    })?;
            if expected_bytes != byte_len {
                return Err(WeightsError::InvalidTensorMeta {
                    tensor: name.clone(),
                    message: format!(
                        "shape {:?} with dtype {dtype} needs {expected_bytes} bytes, header has {byte_len}",
                        raw.shape
                    ),
                });
            }
            let file_offset =
                data_start
                    .checked_add(begin)
                    .ok_or_else(|| WeightsError::InvalidTensorMeta {
                        tensor: name.clone(),
                        message: "file offset overflow".to_string(),
                    })?;
            let info = TensorInfo {
                name: name.clone(),
                dtype,
                shape: raw.shape,
                shard_path: shard_path.to_path_buf(),
                file_offset,
                byte_len,
            };
            if self.tensors.insert(name.clone(), info).is_some() {
                return Err(WeightsError::DuplicateTensor(name));
            }
        }
        self.files.insert(shard_path.to_path_buf(), file);
        Ok(())
    }

    /// Look up metadata for `name`.
    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_string()))
    }

    /// Whether the checkpoint contains `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Iterate over every tensor name in the checkpoint.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.tensors.keys().map(String::as_str)
    }

    fn file_for(&self, path: &Path) -> Result<&File> {
        self.files.get(path).ok_or_else(|| WeightsError::Io {
            path: path.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "shard file handle is not open",
            ),
        })
    }

    /// Read a complete tensor into a freshly allocated `Vec<u8>`.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.tensor_info(name)?;
        let mut out = vec![0u8; info.byte_len];
        if !out.is_empty() {
            let file = self.file_for(&info.shard_path)?;
            set_nocache(file);
            file.read_exact_at(&mut out, info.file_offset)
                .map_err(|source| WeightsError::Io {
                    path: info.shard_path.clone(),
                    source,
                })?;
        }
        Ok(out)
    }

    /// Read `byte_len` bytes starting at `byte_offset_in_tensor` within `name`.
    pub fn read_slice_bytes(
        &self,
        name: &str,
        byte_offset_in_tensor: usize,
        byte_len: usize,
    ) -> Result<Vec<u8>> {
        let info = self.tensor_info(name)?;
        let end = byte_offset_in_tensor.checked_add(byte_len).ok_or_else(|| {
            WeightsError::SliceOutOfBounds {
                tensor: name.to_string(),
                offset: byte_offset_in_tensor,
                len: byte_len,
                tensor_len: info.byte_len,
            }
        })?;
        if end > info.byte_len {
            return Err(WeightsError::SliceOutOfBounds {
                tensor: name.to_string(),
                offset: byte_offset_in_tensor,
                len: byte_len,
                tensor_len: info.byte_len,
            });
        }
        let mut out = vec![0u8; byte_len];
        if !out.is_empty() {
            let file_offset = info
                .file_offset
                .checked_add(byte_offset_in_tensor as u64)
                .ok_or_else(|| WeightsError::SliceOutOfBounds {
                    tensor: name.to_string(),
                    offset: byte_offset_in_tensor,
                    len: byte_len,
                    tensor_len: info.byte_len,
                })?;
            let file = self.file_for(&info.shard_path)?;
            set_nocache(file);
            file.read_exact_at(&mut out, file_offset)
                .map_err(|source| WeightsError::Io {
                    path: info.shard_path.clone(),
                    source,
                })?;
        }
        Ok(out)
    }

    /// Compute the exact contiguous file byte range of `tensor[outer_idx]`.
    ///
    /// For a tensor with shape `[E, N, K]`, `outer_idx = expert_id` returns the
    /// complete `[N, K]` expert payload range, ready for `MTLIOCommandQueue`.
    pub fn slice_file_range(&self, name: &str, outer_idx: usize) -> Result<FileByteRange> {
        let info = self.tensor_info(name)?;
        let Some(&outer_len) = info.shape.first() else {
            return Err(WeightsError::NoOuterDimension {
                tensor: name.to_string(),
            });
        };
        if outer_idx >= outer_len {
            return Err(WeightsError::OuterIndexOutOfBounds {
                tensor: name.to_string(),
                index: outer_idx,
                outer_len,
            });
        }
        let mut inner_bytes = info.dtype.element_bytes();
        for &dim in &info.shape[1..] {
            inner_bytes = inner_bytes.checked_mul(dim).ok_or_else(|| {
                WeightsError::InvalidTensorMeta {
                    tensor: name.to_string(),
                    message: "slice byte length overflow".to_string(),
                }
            })?;
        }
        if inner_bytes.checked_mul(outer_len) != Some(info.byte_len) {
            return Err(WeightsError::InvalidTensorMeta {
                tensor: name.to_string(),
                message: format!(
                    "shape {:?} does not evenly cover byte length {}",
                    info.shape, info.byte_len
                ),
            });
        }
        let offset_delta = (outer_idx as u64)
            .checked_mul(inner_bytes as u64)
            .ok_or_else(|| WeightsError::InvalidTensorMeta {
                tensor: name.to_string(),
                message: "slice file offset overflow".to_string(),
            })?;
        let file_offset =
            info.file_offset
                .checked_add(offset_delta)
                .ok_or_else(|| WeightsError::InvalidTensorMeta {
                    tensor: name.to_string(),
                    message: "slice file offset overflow".to_string(),
                })?;
        Ok(FileByteRange {
            path: info.shard_path.clone(),
            file_offset,
            byte_len: inner_bytes,
        })
    }

    /// Allocate a Metal shared buffer and read the whole tensor into it with no
    /// intermediate `Vec<u8>` copy.
    pub fn load_to_metal(&self, device: &bf_metal::Device, name: &str) -> Result<bf_metal::Buffer> {
        let info = self.tensor_info(name)?;
        let mut buffer = device.new_buffer(info.byte_len)?;
        if info.byte_len > 0 {
            let file = self.file_for(&info.shard_path)?;
            set_nocache(file);
            file.read_exact_at(buffer.as_bytes_mut(), info.file_offset)
                .map_err(|source| WeightsError::Io {
                    path: info.shard_path.clone(),
                    source,
                })?;
        }
        Ok(buffer)
    }

    /// Allocate a Metal shared buffer and read one outer slice directly into it
    /// with no intermediate `Vec<u8>` copy.
    pub fn load_slice_to_metal(
        &self,
        device: &bf_metal::Device,
        name: &str,
        outer_idx: usize,
    ) -> Result<bf_metal::Buffer> {
        let range = self.slice_file_range(name, outer_idx)?;
        let mut buffer = device.new_buffer(range.byte_len)?;
        if range.byte_len > 0 {
            let file = self.file_for(&range.path)?;
            set_nocache(file);
            file.read_exact_at(buffer.as_bytes_mut(), range.file_offset)
                .map_err(|source| WeightsError::Io {
                    path: range.path.clone(),
                    source,
                })?;
        }
        Ok(buffer)
    }

    /// Lazily `mmap` a shard and cache it for zero-copy tensor views.
    pub fn mmap_shard(&self, path: &Path) -> Result<Arc<Mmap>> {
        let mut cache = self
            .mmaps
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = cache.get(path) {
            return Ok(existing.clone());
        }
        let file = self.file_for(path)?;
        // SAFETY: the shard is opened read-only and kept alive by `self.files`
        // for at least as long as the returned mapping is cached.
        let mmap = unsafe { Mmap::map(file) }.map_err(|source| WeightsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mmap = Arc::new(mmap);
        cache.insert(path.to_path_buf(), mmap.clone());
        Ok(mmap)
    }

    /// Return a zero-copy memory-mapped view of `name`, creating the shard
    /// mapping lazily on first use.
    pub fn map_tensor(&self, name: &str) -> Result<MappedTensor> {
        let info = self.tensor_info(name)?;
        let mmap = self.mmap_shard(&info.shard_path)?;
        let offset = usize::try_from(info.file_offset).map_err(|_| {
            WeightsError::InvalidTensorMeta {
                tensor: name.to_string(),
                message: "file offset does not fit in usize".to_string(),
            }
        })?;
        let end = offset
            .checked_add(info.byte_len)
            .ok_or_else(|| WeightsError::InvalidTensorMeta {
                tensor: name.to_string(),
                message: "mapped tensor range overflow".to_string(),
            })?;
        if end > mmap.len() {
            return Err(WeightsError::InvalidTensorMeta {
                tensor: name.to_string(),
                message: format!(
                    "mapped tensor range {offset}..{end} exceeds shard length {}",
                    mmap.len()
                ),
            });
        }
        Ok(MappedTensor {
            mmap,
            offset,
            len: info.byte_len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "bf_weights_st_{tag}_{}_{}",
                std::process::id(),
                NEXT_TMP.fetch_add(1, Ordering::SeqCst)
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct TestTensor {
        name: &'static str,
        dtype: &'static str,
        shape: Vec<usize>,
        data: Vec<u8>,
    }

    fn write_shard(path: &Path, tensors: &[TestTensor]) -> u64 {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for tensor in tensors {
            let begin = payload.len();
            payload.extend_from_slice(&tensor.data);
            let end = payload.len();
            header.insert(
                tensor.name.to_string(),
                json!({
                    "dtype": tensor.dtype,
                    "shape": tensor.shape,
                    "data_offsets": [begin, end]
                }),
            );
        }
        header.insert(
            "__metadata__".to_string(),
            json!({"format": "pt", "note": "test shard"}),
        );
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file = fs::File::create(path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload).unwrap();
        file.flush().unwrap();
        8 + header_bytes.len() as u64
    }

    #[test]
    fn single_file_parses_dtypes_and_reads_bytes() {
        let tmp = TempDir::new("single");
        let bf16_data: Vec<u8> = (0..12u8).collect();
        let fp8_data: Vec<u8> = vec![0x38, 0x7f, 0x80, 0x00];
        let e8m0_data: Vec<u8> = vec![120, 121, 122, 123];
        let u32_data: Vec<u8> = (0..3u32)
            .flat_map(|value| (value * 7 + 1).to_le_bytes())
            .collect();
        let u8_data: Vec<u8> = vec![9, 8, 7, 6, 5];
        let shard_path = tmp.path.join("model.safetensors");
        let data_start = write_shard(
            &shard_path,
            &[
                TestTensor {
                    name: "bf16",
                    dtype: "BF16",
                    shape: vec![2, 3],
                    data: bf16_data.clone(),
                },
                TestTensor {
                    name: "fp8",
                    dtype: "F8_E4M3",
                    shape: vec![2, 2],
                    data: fp8_data.clone(),
                },
                TestTensor {
                    name: "e8m0",
                    dtype: "F8_E8M0",
                    shape: vec![4],
                    data: e8m0_data.clone(),
                },
                TestTensor {
                    name: "u32",
                    dtype: "U32",
                    shape: vec![3],
                    data: u32_data.clone(),
                },
                TestTensor {
                    name: "u8",
                    dtype: "U8",
                    shape: vec![5],
                    data: u8_data.clone(),
                },
            ],
        );

        let store = SafetensorsStore::open_dir(&tmp.path).unwrap();
        assert_eq!(store.tensor_names().count(), 5);
        let mut names: Vec<_> = store.tensor_names().collect();
        names.sort_unstable();
        assert_eq!(names, vec!["bf16", "e8m0", "fp8", "u32", "u8"]);
        assert!(store.contains("bf16"));
        assert!(!store.contains("missing"));

        let info = store.tensor_info("bf16").unwrap();
        assert_eq!(info.dtype, DType::BF16);
        assert_eq!(info.dtype.element_bytes(), 2);
        assert_eq!(info.shape, vec![2, 3]);
        assert_eq!(info.shard_path, shard_path);
        assert_eq!(info.file_offset, data_start);
        assert_eq!(info.byte_len, 12);
        assert_eq!(store.read_tensor_bytes("bf16").unwrap(), bf16_data);
        assert_eq!(
            store.read_slice_bytes("bf16", 2, 5).unwrap(),
            bf16_data[2..7]
        );
        assert!(matches!(
            store.read_slice_bytes("bf16", 10, 4),
            Err(WeightsError::SliceOutOfBounds { .. })
        ));
        assert!(matches!(
            store.tensor_info("missing"),
            Err(WeightsError::TensorNotFound(_))
        ));

        let info = store.tensor_info("fp8").unwrap();
        assert_eq!(info.dtype, DType::F8E4M3);
        assert_eq!(info.dtype.element_bytes(), 1);
        assert_eq!(store.read_tensor_bytes("fp8").unwrap(), fp8_data);

        let info = store.tensor_info("e8m0").unwrap();
        assert_eq!(info.dtype, DType::F8E8M0);
        assert_eq!(info.dtype.element_bytes(), 1);
        assert_eq!(store.read_tensor_bytes("e8m0").unwrap(), e8m0_data);

        let info = store.tensor_info("u32").unwrap();
        assert_eq!(info.dtype, DType::U32);
        assert_eq!(info.dtype.element_bytes(), 4);
        assert_eq!(store.read_tensor_bytes("u32").unwrap(), u32_data);

        let info = store.tensor_info("u8").unwrap();
        assert_eq!(info.dtype, DType::U8);
        assert_eq!(info.dtype.element_bytes(), 1);
        assert_eq!(store.read_tensor_bytes("u8").unwrap(), u8_data);

        // Zero-copy lazy mmap path matches pread exactly.
        let mapped = store.map_tensor("bf16").unwrap();
        assert_eq!(mapped.as_bytes(), bf16_data.as_slice());
        assert_eq!(mapped.len(), 12);
    }

    #[test]
    fn sharded_index_and_slice_file_ranges_are_exact() {
        let tmp = TempDir::new("sharded");
        let experts_shape = vec![3usize, 2, 4];
        let expert_elems = 2 * 4;
        let mut expert_data = Vec::new();
        for expert in 0..3u32 {
            for i in 0..expert_elems as u32 {
                expert_data.extend_from_slice(&(expert * 1000 + i).to_le_bytes());
            }
        }
        let other_data: Vec<u8> = (0..16u8).collect();

        let shard1 = tmp.path.join("model-00001-of-00002.safetensors");
        let shard2 = tmp.path.join("model-00002-of-00002.safetensors");
        let data_start1 = write_shard(
            &shard1,
            &[TestTensor {
                name: "language_model.layers.0.ffn.experts.w1.weight",
                dtype: "U32",
                shape: experts_shape.clone(),
                data: expert_data.clone(),
            }],
        );
        let data_start2 = write_shard(
            &shard2,
            &[TestTensor {
                name: "language_model.norm.weight",
                dtype: "BF16",
                shape: vec![8],
                data: other_data.clone(),
            }],
        );

        let index = json!({
            "metadata": {"total_size": expert_data.len() + other_data.len()},
            "weight_map": {
                "language_model.layers.0.ffn.experts.w1.weight": "model-00001-of-00002.safetensors",
                "language_model.norm.weight": "model-00002-of-00002.safetensors"
            }
        });
        fs::write(
            tmp.path.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let store = SafetensorsStore::open_dir(&tmp.path).unwrap();
        let tensor_name = "language_model.layers.0.ffn.experts.w1.weight";
        let info = store.tensor_info(tensor_name).unwrap();
        assert_eq!(info.shard_path, shard1);
        assert_eq!(info.file_offset, data_start1);
        assert_eq!(info.byte_len, expert_data.len());
        assert_eq!(info.shape, experts_shape);
        assert_eq!(store.read_tensor_bytes(tensor_name).unwrap(), expert_data);

        let slice_bytes = expert_elems * 4;
        for expert in 0..3usize {
            let range = store.slice_file_range(tensor_name, expert).unwrap();
            assert_eq!(range.path, shard1);
            assert_eq!(range.byte_len, slice_bytes);
            assert_eq!(range.file_offset, data_start1 + (expert * slice_bytes) as u64);
            let mut actual = vec![0u8; range.byte_len];
            let file = fs::File::open(&range.path).unwrap();
            file.read_exact_at(&mut actual, range.file_offset).unwrap();
            let expected = &expert_data[expert * slice_bytes..(expert + 1) * slice_bytes];
            assert_eq!(actual, expected);
        }
        assert!(matches!(
            store.slice_file_range(tensor_name, 3),
            Err(WeightsError::OuterIndexOutOfBounds {
                index: 3,
                outer_len: 3,
                ..
            })
        ));

        let other_info = store.tensor_info("language_model.norm.weight").unwrap();
        assert_eq!(other_info.shard_path, shard2);
        assert_eq!(other_info.file_offset, data_start2);
        assert_eq!(store.read_tensor_bytes("language_model.norm.weight").unwrap(), other_data);
        assert!(matches!(
            store.slice_file_range("language_model.norm.weight", 8),
            Err(WeightsError::OuterIndexOutOfBounds { outer_len: 8, .. })
        ));
        // A rank-1 tensor still slices by its single outer dimension.
        let range = store.slice_file_range("language_model.norm.weight", 7).unwrap();
        assert_eq!(range.byte_len, 2);
        assert_eq!(range.file_offset, data_start2 + 14);
    }

    #[test]
    fn rejects_bad_headers_and_missing_checkpoint() {
        let tmp = TempDir::new("errors");
        assert!(matches!(
            SafetensorsStore::open_dir(&tmp.path),
            Err(WeightsError::MissingCheckpoint(_))
        ));

        let shard_path = tmp.path.join("model.safetensors");
        // Declared shape does not match data length.
        write_shard(
            &shard_path,
            &[TestTensor {
                name: "bad",
                dtype: "BF16",
                shape: vec![2, 2],
                data: vec![0u8; 6],
            }],
        );
        let err = SafetensorsStore::open_dir(&tmp.path).unwrap_err();
        assert!(matches!(err, WeightsError::InvalidTensorMeta { .. }));

        // Unsupported dtype.
        write_shard(
            &shard_path,
            &[TestTensor {
                name: "weird",
                dtype: "F4_E2M1",
                shape: vec![2],
                data: vec![0u8; 2],
            }],
        );
        let err = SafetensorsStore::open_dir(&tmp.path).unwrap_err();
        assert!(matches!(
            err,
            WeightsError::UnsupportedDType { ref tensor, ref dtype }
                if tensor == "weird" && dtype == "F4_E2M1"
        ));

        // Truncated file (less than the 8-byte header length).
        fs::write(&shard_path, b"abc").unwrap();
        let err = SafetensorsStore::open_dir(&tmp.path).unwrap_err();
        assert!(matches!(err, WeightsError::InvalidHeader { .. }));
    }

    #[test]
    fn index_missing_tensor_is_reported() {
        let tmp = TempDir::new("index_missing");
        let shard = tmp.path.join("model-00001-of-00001.safetensors");
        write_shard(
            &shard,
            &[TestTensor {
                name: "present",
                dtype: "U8",
                shape: vec![4],
                data: vec![1, 2, 3, 4],
            }],
        );
        let index = json!({
            "weight_map": {
                "present": "model-00001-of-00001.safetensors",
                "absent": "model-00001-of-00001.safetensors"
            }
        });
        fs::write(
            tmp.path.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
        let err = SafetensorsStore::open_dir(&tmp.path).unwrap_err();
        assert!(matches!(err, WeightsError::InvalidHeader { .. }));
    }

    #[test]
    fn override_shard_respects_weight_map_precedence() {
        let tmp = TempDir::new("override_shard");
        let original_w = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let override_w = vec![0xAAu8, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x11, 0x22];
        let other_data = vec![9u8, 8, 7, 6];

        let shard1 = tmp.path.join("shard1.safetensors");
        let override_shard = tmp.path.join("override.safetensors");
        write_shard(
            &shard1,
            &[
                TestTensor {
                    name: "w",
                    dtype: "U8",
                    shape: vec![8],
                    data: original_w,
                },
                TestTensor {
                    name: "other",
                    dtype: "U8",
                    shape: vec![4],
                    data: other_data.clone(),
                },
            ],
        );
        write_shard(
            &override_shard,
            &[TestTensor {
                name: "w",
                dtype: "U8",
                shape: vec![8],
                data: override_w.clone(),
            }],
        );

        let index = json!({
            "weight_map": {
                "w": "override.safetensors",
                "other": "shard1.safetensors"
            }
        });
        fs::write(
            tmp.path.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let store = SafetensorsStore::open_dir(&tmp.path).unwrap();
        assert_eq!(store.tensor_names().count(), 2);
        assert_eq!(store.tensor_info("w").unwrap().shard_path, override_shard);
        assert_eq!(store.read_tensor_bytes("w").unwrap(), override_w);
        assert_eq!(store.tensor_info("other").unwrap().shard_path, shard1);
        assert_eq!(store.read_tensor_bytes("other").unwrap(), other_data);

        // If weight_map points a tensor to a shard that does not contain it
        // (even though another shard does), open_dir must fail clearly.
        let bad_index = json!({
            "weight_map": {
                "w": "override.safetensors",
                "other": "override.safetensors"
            }
        });
        fs::write(
            tmp.path.join("model.safetensors.index.json"),
            serde_json::to_vec(&bad_index).unwrap(),
        )
        .unwrap();
        let err = SafetensorsStore::open_dir(&tmp.path).unwrap_err();
        assert!(matches!(err, WeightsError::InvalidHeader { .. }));
    }

    #[test]
    fn dtype_element_bytes_cover_all_variants() {
        let expected = [
            (DType::BF16, "BF16", 2usize),
            (DType::F16, "F16", 2),
            (DType::F32, "F32", 4),
            (DType::F64, "F64", 8),
            (DType::U8, "U8", 1),
            (DType::I8, "I8", 1),
            (DType::U16, "U16", 2),
            (DType::I16, "I16", 2),
            (DType::U32, "U32", 4),
            (DType::I32, "I32", 4),
            (DType::U64, "U64", 8),
            (DType::I64, "I64", 8),
            (DType::F8E4M3, "F8_E4M3", 1),
            (DType::F8E8M0, "F8_E8M0", 1),
        ];
        for (dtype, name, bytes) in expected {
            assert_eq!(dtype.element_bytes(), bytes);
            assert_eq!(dtype.as_header_str(), name);
            assert_eq!(DType::from_header_str(name), Some(dtype));
        }
        assert_eq!(DType::from_header_str("NOPE"), None);
    }

}
