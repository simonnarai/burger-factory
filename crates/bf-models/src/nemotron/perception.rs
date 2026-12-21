//! Native Metal 4 ParallelExpertEncoder (ASR + Sortformer diarization) & CTC timestamp head.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use bf_metal::{Buffer, CommandQueue, ComputeEncoder, Device};
use bf_weights::safetensors::set_file_nocache;
use bf_weights::DType;
use half::{bf16, f16};
use serde::Deserialize;

use super::audio::{self, build_diarization_sinusoidal_kernel};
use super::config::{
    CtcDecoderConfig, DiarizationModulesConfig, NemotronTranscribeConfig, PeEncoderConfig,
    SpeakerFeatureMode, TransformerEncoderConfig,
};
use super::kernels::{NemotronKernels, QkNormBuffers};
use super::sortformer_aosc::{StreamingDiarState, sortformer_streaming_update_state};

const DEFAULT_LN_EPS: f32 = 1e-5;
const CTC_PROJ_SUB_BATCH: usize = 64;
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 256 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Multi-shard safetensors reader (scans all *.safetensors in model_dir)
// ---------------------------------------------------------------------------

/// Metadata for a tensor located in any `.safetensors` file under a model directory.
#[derive(Debug, Clone)]
pub(crate) struct ShardTensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub shard_path: PathBuf,
    pub file_offset: u64,
    pub byte_len: usize,
}

impl ShardTensorInfo {
    pub(crate) fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }
}

#[derive(Deserialize)]
struct RawHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct RawIndexFile {
    weight_map: HashMap<String, String>,
}

/// Lightweight positioned-I/O reader across every `.safetensors` shard in a
/// checkpoint directory (including standalone `perception.safetensors`,
/// `model-mtp-fp8.safetensors`, and `model-ctc-bf16.safetensors` that may not
/// appear in `model.safetensors.index.json`).
pub(crate) struct ShardReader {
    tensors: HashMap<String, ShardTensorInfo>,
    files: HashMap<PathBuf, File>,
}

impl ShardReader {
    pub(crate) fn open_dir(dir: &Path) -> Result<Self> {
        let mut shard_paths = BTreeSet::new();

        // Include any shard referenced by model.safetensors.index.json first.
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let bytes = std::fs::read(&index_path)
                .with_context(|| format!("reading `{}`", index_path.display()))?;
            let index: RawIndexFile = serde_json::from_slice(&bytes)
                .with_context(|| format!("parsing `{}`", index_path.display()))?;
            for shard_name in index.weight_map.values() {
                let path = dir.join(shard_name);
                if !path.is_file() {
                    bail!(
                        "index `{}` references missing shard `{}`",
                        index_path.display(),
                        path.display()
                    );
                }
                shard_paths.insert(path);
            }
        }

        // Also scan all *.safetensors files directly in `dir`.
        let entries = std::fs::read_dir(dir)
            .with_context(|| format!("reading checkpoint directory `{}`", dir.display()))?;
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.is_file()
                && path.extension().and_then(|e| e.to_str()) == Some("safetensors")
                && !path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
            {
                shard_paths.insert(path);
            }
        }

        if shard_paths.is_empty() {
            bail!("no .safetensors shards found in `{}`", dir.display());
        }

        let mut reader = Self {
            tensors: HashMap::new(),
            files: HashMap::new(),
        };
        for path in shard_paths {
            reader.index_shard(&path)?;
        }
        Ok(reader)
    }

    fn index_shard(&mut self, shard_path: &Path) -> Result<()> {
        let file = File::open(shard_path)
            .with_context(|| format!("opening shard `{}`", shard_path.display()))?;
        set_file_nocache(&file);
        let file_len = file
            .metadata()
            .with_context(|| format!("stat `{}`", shard_path.display()))?
            .len();
        if file_len < 8 {
            bail!("truncated safetensors shard `{}`", shard_path.display());
        }
        let mut len_buf = [0u8; 8];
        file.read_exact_at(&mut len_buf, 0)
            .with_context(|| format!("reading header length from `{}`", shard_path.display()))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > MAX_SAFETENSORS_HEADER_BYTES {
            bail!(
                "safetensors header too large ({header_len} bytes) in `{}`",
                shard_path.display()
            );
        }
        let data_start = 8u64
            .checked_add(header_len)
            .context("safetensors header offset overflow")?;
        if data_start > file_len {
            bail!(
                "safetensors header ({data_start}) exceeds file size ({file_len}) in `{}`",
                shard_path.display()
            );
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact_at(&mut header_bytes, 8)
            .with_context(|| format!("reading header JSON from `{}`", shard_path.display()))?;
        let mut map: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&header_bytes)
                .with_context(|| format!("parsing header JSON in `{}`", shard_path.display()))?;
        map.remove("__metadata__");

        for (name, val) in map {
            let entry: RawHeaderEntry = serde_json::from_value(val).with_context(|| {
                format!(
                    "invalid metadata for tensor `{name}` in `{}`",
                    shard_path.display()
                )
            })?;
            let dtype = DType::from_header_str(&entry.dtype).with_context(|| {
                format!(
                    "unsupported dtype `{}` for tensor `{name}` in `{}`",
                    entry.dtype,
                    shard_path.display()
                )
            })?;
            let [begin, end] = entry.data_offsets;
            if begin > end {
                bail!("invalid data_offsets [{begin}, {end}] for `{name}`");
            }
            let payload_end = data_start
                .checked_add(end)
                .context("tensor end offset overflow")?;
            if payload_end > file_len {
                bail!(
                    "tensor `{name}` payload end {payload_end} exceeds shard size {file_len}"
                );
            }
            let byte_len = usize::try_from(end - begin)
                .with_context(|| format!("tensor `{name}` byte length overflows usize"))?;
            let mut numel = 1usize;
            for &d in &entry.shape {
                numel = numel
                    .checked_mul(d)
                    .with_context(|| format!("tensor `{name}` shape overflows usize"))?;
            }
            let expected = numel
                .checked_mul(dtype.element_bytes())
                .with_context(|| format!("tensor `{name}` byte count overflows usize"))?;
            if expected != byte_len {
                bail!(
                    "tensor `{name}` shape {:?} ({dtype}) needs {expected} bytes, got {byte_len}",
                    entry.shape
                );
            }
            let file_offset = data_start + begin;
            if self.tensors.contains_key(&name) {
                bail!("duplicate tensor `{name}` across safetensors shards");
            }
            self.tensors.insert(
                name,
                ShardTensorInfo {
                    dtype,
                    shape: entry.shape,
                    shard_path: shard_path.to_path_buf(),
                    file_offset,
                    byte_len,
                },
            );
        }
        self.files.insert(shard_path.to_path_buf(), file);
        Ok(())
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub(crate) fn tensor_info(&self, name: &str) -> Result<&ShardTensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor `{name}`"))
    }

    #[allow(dead_code)]
    pub(crate) fn tensor_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.tensors.keys().map(String::as_str)
    }

    pub(crate) fn read_into_slice(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let info = self.tensor_info(name)?;
        if dst.len() != info.byte_len {
            bail!(
                "buffer size mismatch for `{name}`: expected {} bytes, got {}",
                info.byte_len,
                dst.len()
            );
        }
        if !dst.is_empty() {
            let file = self
                .files
                .get(&info.shard_path)
                .with_context(|| format!("shard `{}` not open", info.shard_path.display()))?;
            file.read_exact_at(dst, info.file_offset)
                .with_context(|| format!("reading `{name}` from `{}`", info.shard_path.display()))?;
        }
        Ok(())
    }

    pub(crate) fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.tensor_info(name)?;
        let mut out = vec![0u8; info.byte_len];
        self.read_into_slice(name, &mut out)?;
        Ok(out)
    }

    pub(crate) fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensor_info(name)?;
        let raw = self.read_bytes(name)?;
        decode_raw_to_f32(&raw, info.dtype)
            .with_context(|| format!("converting `{name}` ({}) to f32", info.dtype))
    }

    pub(crate) fn read_scalar_f32(&self, name: &str) -> Result<f32> {
        let vals = self.read_f32_vec(name)?;
        if vals.len() != 1 {
            bail!("expected scalar tensor for `{name}`, got {} elements", vals.len());
        }
        Ok(vals[0])
    }

    pub(crate) fn load_u8_buffer(&self, device: &Device, name: &str) -> Result<(Buffer, u64)> {
        let info = self.tensor_info(name)?;
        match info.dtype {
            DType::U8 | DType::I8 | DType::F8E4M3 | DType::F8E8M0 => {}
            other => bail!("expected 8-bit tensor for `{name}`, got {other}"),
        }
        let mut buf = device.new_buffer(info.byte_len.max(1))?;
        if info.byte_len > 0 {
            self.read_into_slice(name, &mut buf.as_bytes_mut()[..info.byte_len])?;
        }
        Ok((buf, info.byte_len as u64))
    }

    pub(crate) fn load_bf16_buffer(&self, device: &Device, name: &str) -> Result<(Buffer, u64)> {
        let info = self.tensor_info(name)?;
        if info.dtype == DType::BF16 {
            let mut buf = device.new_buffer(info.byte_len.max(2))?;
            if info.byte_len > 0 {
                self.read_into_slice(name, &mut buf.as_bytes_mut()[..info.byte_len])?;
            }
            return Ok((buf, info.byte_len as u64));
        }
        let raw = self.read_bytes(name)?;
        let converted = convert_raw_to_bf16_bytes(&raw, info.dtype)
            .with_context(|| format!("converting `{name}` ({}) to bf16", info.dtype))?;
        let byte_len = converted.len() as u64;
        let buf = device.new_buffer_with_bytes(&converted)?;
        Ok((buf, byte_len))
    }

    pub(crate) fn load_f32_buffer(&self, device: &Device, name: &str) -> Result<(Buffer, u64)> {
        let info = self.tensor_info(name)?;
        if info.dtype == DType::F32 {
            let mut buf = device.new_buffer(info.byte_len.max(4))?;
            if info.byte_len > 0 {
                self.read_into_slice(name, &mut buf.as_bytes_mut()[..info.byte_len])?;
            }
            return Ok((buf, info.byte_len as u64));
        }
        let raw = self.read_bytes(name)?;
        let converted = convert_raw_to_f32_bytes(&raw, info.dtype)
            .with_context(|| format!("converting `{name}` ({}) to f32", info.dtype))?;
        let byte_len = converted.len() as u64;
        let buf = device.new_buffer_with_bytes(&converted)?;
        Ok((buf, byte_len))
    }
}

pub(crate) fn decode_raw_to_f32(raw: &[u8], dtype: DType) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            if !raw.len().is_multiple_of(4) {
                bail!("f32 byte length {} is not divisible by 4", raw.len());
            }
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        DType::BF16 => {
            if !raw.len().is_multiple_of(2) {
                bail!("bf16 byte length {} is not divisible by 2", raw.len());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        DType::F16 => {
            if !raw.len().is_multiple_of(2) {
                bail!("f16 byte length {} is not divisible by 2", raw.len());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        other => bail!("cannot decode dtype {other} to f32"),
    }
}

pub(crate) fn convert_raw_to_bf16_bytes(raw: &[u8], dtype: DType) -> Result<Vec<u8>> {
    if dtype == DType::BF16 {
        return Ok(raw.to_vec());
    }
    let vals = decode_raw_to_f32(raw, dtype)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    Ok(out)
}

pub(crate) fn convert_raw_to_f32_bytes(raw: &[u8], dtype: DType) -> Result<Vec<u8>> {
    if dtype == DType::F32 {
        return Ok(raw.to_vec());
    }
    let vals = decode_raw_to_f32(raw, dtype)?;
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Shared Metal buffer helpers
// ---------------------------------------------------------------------------

pub(crate) fn submit_and_wait(
    queue: &CommandQueue,
    record: impl FnOnce(&mut ComputeEncoder<'_>),
) -> Result<()> {
    let cb = queue.new_command_buffer()?;
    let mut enc = cb.new_compute_encoder()?;
    record(&mut enc);
    enc.end();
    cb.commit();
    cb.wait_until_completed()?;
    Ok(())
}

pub(crate) fn write_f32_as_bf16(buf: &mut Buffer, src: &[f32]) {
    let dst = buf.as_bytes_mut();
    assert!(dst.len() >= src.len() * 2);
    for (i, &v) in src.iter().enumerate() {
        let bytes = bf16::from_f32(v).to_le_bytes();
        dst[i * 2] = bytes[0];
        dst[i * 2 + 1] = bytes[1];
    }
}

pub(crate) fn upload_bf16(device: &Device, src: &[f32]) -> Result<Buffer> {
    let mut buf = device.new_buffer((src.len() * 2).max(2))?;
    if !src.is_empty() {
        write_f32_as_bf16(&mut buf, src);
    }
    Ok(buf)
}

pub(crate) fn read_bf16_slice(buf: &Buffer, elem_offset: usize, count: usize) -> Vec<f32> {
    let bytes = &buf.as_bytes()[elem_offset * 2..(elem_offset + count) * 2];
    bytes
        .chunks_exact(2)
        .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

pub(crate) fn upload_f32(device: &Device, src: &[f32]) -> Result<Buffer> {
    let mut buf = device.new_buffer((src.len() * 4).max(4))?;
    if !src.is_empty() {
        let dst = buf.as_bytes_mut();
        for (i, &v) in src.iter().enumerate() {
            dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    Ok(buf)
}

pub(crate) fn read_f32_slice(buf: &Buffer, elem_offset: usize, count: usize) -> Vec<f32> {
    let bytes = &buf.as_bytes()[elem_offset * 4..(elem_offset + count) * 4];
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(crate) fn read_u32_slice(buf: &Buffer, count: usize) -> Vec<u32> {
    let bytes = &buf.as_bytes()[..count * 4];
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(crate) fn write_u32_slice(buf: &mut Buffer, src: &[u32]) {
    let dst = buf.as_bytes_mut();
    assert!(dst.len() >= src.len() * 4);
    for (i, &v) in src.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
}

pub(crate) fn apply_relu_bf16_inplace(buf: &mut Buffer, count: usize) {
    let bytes = &mut buf.as_bytes_mut()[..count * 2];
    for chunk in bytes.chunks_exact_mut(2) {
        let v = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        if v <= 0.0 || v.is_nan() {
            chunk[0] = 0;
            chunk[1] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Quantized & dense linear wrappers shared by perception.rs and model.rs
// ---------------------------------------------------------------------------

pub(crate) enum LinearWeight {
    Bf16 {
        weight: Buffer,
        bias: Option<Buffer>,
        out_dim: u32,
        in_dim: u32,
    },
    Fp8 {
        weight: Buffer,
        scale_scalar: f32,
        scale_buf: Option<Buffer>,
        per_row_scale: bool,
        bias: Option<Buffer>,
        out_dim: u32,
        in_dim: u32,
    },
    Nvfp4 {
        weight: Buffer,
        weight_scale: Buffer,
        scale2: f32,
        out_dim: u32,
        in_dim: u32,
    },
}

impl LinearWeight {
    /// Hint XNU/IOGPU to discard all underlying GPU weight pages immediately on drop.
    pub(crate) fn purge_gpu_buffers(&self) {
        match self {
            LinearWeight::Bf16 { weight, bias, .. } => {
                weight.mark_purgeable_empty();
                if let Some(b) = bias {
                    b.mark_purgeable_empty();
                }
            }
            LinearWeight::Fp8 {
                weight,
                scale_buf,
                bias,
                ..
            } => {
                weight.mark_purgeable_empty();
                if let Some(s) = scale_buf {
                    s.mark_purgeable_empty();
                }
                if let Some(b) = bias {
                    b.mark_purgeable_empty();
                }
            }
            LinearWeight::Nvfp4 {
                weight,
                weight_scale,
                ..
            } => {
                weight.mark_purgeable_empty();
                weight_scale.mark_purgeable_empty();
            }
        }
    }

    /// Load a linear projection that may be ModelOpt NVFP4, FP8 E4M3, or dense BF16/F32.
    pub(crate) fn load_auto(
        store: &ShardReader,
        device: &Device,
        prefix: &str,
        gpu_bytes: &mut u64,
    ) -> Result<Self> {
        let s2_name = format!("{prefix}.weight_scale_2");
        if store.contains(&s2_name) {
            return Self::load_nvfp4(store, device, prefix, gpu_bytes);
        }
        Self::load_bf16_or_fp8(store, device, prefix, gpu_bytes)
    }

    pub(crate) fn load_nvfp4(
        store: &ShardReader,
        device: &Device,
        prefix: &str,
        gpu_bytes: &mut u64,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.weight_scale");
        let s2_name = format!("{prefix}.weight_scale_2");
        let w_info = store.tensor_info(&w_name)?;
        if w_info.shape.len() != 2 {
            bail!("expected 2D NVFP4 weight for `{w_name}`, got {:?}", w_info.shape);
        }
        let out_dim = w_info.shape[0] as u32;
        let in_dim = (w_info.shape[1] * 2) as u32;
        let (weight, wb) = store.load_u8_buffer(device, &w_name)?;
        let (weight_scale, sb) = store.load_u8_buffer(device, &s_name)?;
        let scale2 = store.read_scalar_f32(&s2_name)?;
        *gpu_bytes += wb + sb;
        Ok(Self::Nvfp4 {
            weight,
            weight_scale,
            scale2,
            out_dim,
            in_dim,
        })
    }

    pub(crate) fn load_bf16_or_fp8(
        store: &ShardReader,
        device: &Device,
        prefix: &str,
        gpu_bytes: &mut u64,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let b_name = format!("{prefix}.bias");
        let w_info = store.tensor_info(&w_name)?;
        let (out_dim, in_dim) = match w_info.shape.as_slice() {
            [o, i] => (*o as u32, *i as u32),
            [o, i, 1] => (*o as u32, *i as u32),
            other => bail!("expected 2D linear weight for `{w_name}`, got {other:?}"),
        };
        let bias = if store.contains(&b_name) {
            let (b_buf, bb) = store.load_bf16_buffer(device, &b_name)?;
            *gpu_bytes += bb;
            Some(b_buf)
        } else {
            None
        };

        if w_info.dtype == DType::F8E4M3 {
            let s_name = format!("{prefix}.weight_scale");
            let (weight, wb) = store.load_u8_buffer(device, &w_name)?;
            *gpu_bytes += wb;
            let s_info = store.tensor_info(&s_name)?;
            if s_info.numel() == 1 {
                let scale_scalar = store.read_scalar_f32(&s_name)?;
                Ok(Self::Fp8 {
                    weight,
                    scale_scalar,
                    scale_buf: None,
                    per_row_scale: false,
                    bias,
                    out_dim,
                    in_dim,
                })
            } else {
                let (scale_buf, sb) = store.load_f32_buffer(device, &s_name)?;
                *gpu_bytes += sb;
                Ok(Self::Fp8 {
                    weight,
                    scale_scalar: 1.0,
                    scale_buf: Some(scale_buf),
                    per_row_scale: true,
                    bias,
                    out_dim,
                    in_dim,
                })
            }
        } else {
            let (weight, wb) = store.load_bf16_buffer(device, &w_name)?;
            *gpu_bytes += wb;
            Ok(Self::Bf16 {
                weight,
                bias,
                out_dim,
                in_dim,
            })
        }
    }

    pub(crate) fn out_dim(&self) -> u32 {
        match self {
            Self::Bf16 { out_dim, .. }
            | Self::Fp8 { out_dim, .. }
            | Self::Nvfp4 { out_dim, .. } => *out_dim,
        }
    }

    pub(crate) fn forward_bf16(
        &self,
        kernels: &NemotronKernels,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        y: &Buffer,
        m: u32,
    ) {
        match self {
            Self::Bf16 {
                weight,
                bias,
                out_dim,
                in_dim,
            } => {
                kernels.bf16_linear_bf16(enc, x, weight, bias.as_ref(), y, m, *out_dim, *in_dim);
            }
            Self::Fp8 {
                weight,
                scale_scalar,
                scale_buf,
                per_row_scale,
                bias,
                out_dim,
                in_dim,
            } => {
                if let Some(sb) = scale_buf {
                    kernels.fp8_linear_bf16(
                        enc,
                        x,
                        weight,
                        sb,
                        *per_row_scale,
                        bias.as_ref(),
                        y,
                        m,
                        *out_dim,
                        *in_dim,
                    );
                } else {
                    kernels.fp8_linear_scalar_bf16(
                        enc,
                        x,
                        weight,
                        *scale_scalar,
                        bias.as_ref(),
                        y,
                        m,
                        *out_dim,
                        *in_dim,
                    );
                }
            }
            Self::Nvfp4 {
                weight,
                weight_scale,
                scale2,
                out_dim,
                in_dim,
            } => {
                kernels.nvfp4_linear_bf16(
                    enc,
                    x,
                    weight,
                    weight_scale,
                    *scale2,
                    y,
                    m,
                    *out_dim,
                    *in_dim,
                );
            }
        }
    }
}

struct F32LinearWeight {
    weight: Buffer,
    bias: Option<Buffer>,
    out_dim: u32,
    in_dim: u32,
}

impl F32LinearWeight {
    fn load(
        store: &ShardReader,
        device: &Device,
        prefix: &str,
        gpu_bytes: &mut u64,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let b_name = format!("{prefix}.bias");
        let w_info = store.tensor_info(&w_name)?;
        let (out_dim, in_dim) = match w_info.shape.as_slice() {
            [o, i] => (*o as u32, *i as u32),
            [o, i, 1] => (*o as u32, *i as u32),
            other => bail!("expected 2D f32 weight for `{w_name}`, got {other:?}"),
        };
        let (weight, wb) = store.load_f32_buffer(device, &w_name)?;
        *gpu_bytes += wb;
        let bias = if store.contains(&b_name) {
            let (b_buf, bb) = store.load_f32_buffer(device, &b_name)?;
            *gpu_bytes += bb;
            Some(b_buf)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            out_dim,
            in_dim,
        })
    }
}

// ---------------------------------------------------------------------------
// BF16 Transformer encoder (ASR 32-layer FP8 + Sortformer diarization BF16)
// ---------------------------------------------------------------------------

struct LayerNormBf16 {
    weight: Buffer,
    bias: Option<Buffer>,
}

impl LayerNormBf16 {
    fn load(
        store: &ShardReader,
        device: &Device,
        prefix: &str,
        gpu_bytes: &mut u64,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let b_name = format!("{prefix}.bias");
        let (weight, wb) = store.load_bf16_buffer(device, &w_name)?;
        *gpu_bytes += wb;
        let bias = if store.contains(&b_name) {
            let (b_buf, bb) = store.load_bf16_buffer(device, &b_name)?;
            *gpu_bytes += bb;
            Some(b_buf)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }
}

struct Bf16EncoderBlock {
    norm1: LayerNormBf16,
    w_qkv: LinearWeight,
    q_norm: Option<LayerNormBf16>,
    k_norm: Option<LayerNormBf16>,
    out_proj: LinearWeight,
    norm2: LayerNormBf16,
    ffn_up: LinearWeight,
    ffn_down: LinearWeight,
}

fn pick_ffn_prefixes(store: &ShardReader, layer_prefix: &str) -> Result<(String, String)> {
    let net0 = format!("{layer_prefix}.ffn.net.0");
    let net3 = format!("{layer_prefix}.ffn.net.3");
    if store.contains(&format!("{net0}.weight")) && store.contains(&format!("{net3}.weight")) {
        return Ok((net0, net3));
    }
    let lin1 = format!("{layer_prefix}.ffn.linear1");
    let lin2 = format!("{layer_prefix}.ffn.linear2");
    if store.contains(&format!("{lin1}.weight")) && store.contains(&format!("{lin2}.weight")) {
        return Ok((lin1, lin2));
    }
    bail!("missing FFN weights under `{layer_prefix}.ffn` (expected net.0/net.3 or linear1/linear2)")
}

struct Bf16TransformerEncoder {
    cfg: TransformerEncoderConfig,
    pre_encode_proj: LinearWeight,
    embed_norm: Option<LayerNormBf16>,
    layers: Vec<Bf16EncoderBlock>,
    final_norm: LayerNormBf16,
    rotary_dim: u32,
}

impl Bf16TransformerEncoder {
    fn load(
        store: &ShardReader,
        device: &Device,
        prefix: &str,
        cfg: &TransformerEncoderConfig,
        gpu_bytes: &mut u64,
    ) -> Result<Self> {
        let pre_encode_proj = LinearWeight::load_bf16_or_fp8(
            store,
            device,
            &format!("{prefix}.pre_encode.proj"),
            gpu_bytes,
        )?;
        let embed_norm_prefix = format!("{prefix}.embed_norm");
        let embed_norm = if cfg.pre_block_norm && store.contains(&format!("{embed_norm_prefix}.weight")) {
            Some(LayerNormBf16::load(store, device, &embed_norm_prefix, gpu_bytes)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let lp = format!("{prefix}.layers.{i}");
            let norm1 = LayerNormBf16::load(store, device, &format!("{lp}.norm1"), gpu_bytes)?;
            let w_qkv = LinearWeight::load_bf16_or_fp8(
                store,
                device,
                &format!("{lp}.attn.w_qkv"),
                gpu_bytes,
            )?;
            let (q_norm, k_norm) = if cfg.qk_norm {
                let qn = LayerNormBf16::load(store, device, &format!("{lp}.attn.q_norm"), gpu_bytes)?;
                let kn = LayerNormBf16::load(store, device, &format!("{lp}.attn.k_norm"), gpu_bytes)?;
                (Some(qn), Some(kn))
            } else {
                (None, None)
            };
            let out_proj = LinearWeight::load_bf16_or_fp8(
                store,
                device,
                &format!("{lp}.attn.out_proj"),
                gpu_bytes,
            )?;
            let norm2 = LayerNormBf16::load(store, device, &format!("{lp}.norm2"), gpu_bytes)?;
            let (up_p, dn_p) = pick_ffn_prefixes(store, &lp)?;
            let ffn_up = LinearWeight::load_bf16_or_fp8(store, device, &up_p, gpu_bytes)?;
            let ffn_down = LinearWeight::load_bf16_or_fp8(store, device, &dn_p, gpu_bytes)?;
            layers.push(Bf16EncoderBlock {
                norm1,
                w_qkv,
                q_norm,
                k_norm,
                out_proj,
                norm2,
                ffn_up,
                ffn_down,
            });
        }

        let final_norm =
            LayerNormBf16::load(store, device, &format!("{prefix}.final_norm"), gpu_bytes)?;
        let rotary_dim = (cfg.head_dim() as f64 * cfg.rotary_fraction) as u32;

        Ok(Self {
            cfg: cfg.clone(),
            pre_encode_proj,
            embed_norm,
            layers,
            final_norm,
            rotary_dim,
        })
    }

    /// Run FeatureStacking + `pre_encode.proj` on mel slice `[n_mels, len]` (row-major).
    /// Returns `(bf16_embeddings [t_enc, d_model], t_enc)`.
    fn pre_encode(
        &self,
        kernels: &NemotronKernels,
        device: &Device,
        queue: &CommandQueue,
        features_slice: &[f32],
        n_mels: usize,
        len: usize,
    ) -> Result<(Buffer, usize)> {
        let stacked = stack_features_bf16(features_slice, n_mels, len, self.cfg.subsampling_factor);
        let t_enc = len.div_ceil(self.cfg.subsampling_factor);
        let x_in = upload_bf16(device, &stacked)?;
        let out = device.new_buffer(t_enc * self.cfg.d_model * 2)?;
        submit_and_wait(queue, |enc| {
            self.pre_encode_proj.forward_bf16(kernels, enc, &x_in, &out, t_enc as u32);
        })?;
        Ok((out, t_enc))
    }

    /// Encode `x` (`[t, d_model]` BF16) in-place-safe into `out` (`[t, d_model]` BF16).
    /// Note: caller must ensure `x` and `out` are distinct buffers or handle aliasing via `scratch`.
    fn encode_into_encoder(
        &self,
        kernels: &NemotronKernels,
        enc: &mut ComputeEncoder<'_>,
        x: &Buffer,
        out: &Buffer,
        t: u32,
        valid_len: u32,
        norm_buf: &Buffer,
        qkv_buf: &Buffer,
        attn_out: &Buffer,
        ff_hidden: &Buffer,
        proj_out: &Buffer,
    ) {
        let d = self.cfg.d_model as u32;
        let h = self.cfg.n_heads as u32;
        let hd = self.cfg.head_dim() as u32;
        let rope_base = self.cfg.rope_base as f32;

        if let Some(ref en) = self.embed_norm {
            kernels.layernorm_bf16(
                enc,
                x,
                &en.weight,
                en.bias.as_ref(),
                x,
                t,
                d,
                DEFAULT_LN_EPS,
            );
            enc.memory_barrier_buffers();
        }

        for layer in &self.layers {
            kernels.layernorm_bf16(
                enc,
                x,
                &layer.norm1.weight,
                layer.norm1.bias.as_ref(),
                norm_buf,
                t,
                d,
                DEFAULT_LN_EPS,
            );
            enc.memory_barrier_buffers();

            layer.w_qkv.forward_bf16(kernels, enc, norm_buf, qkv_buf, t);
            enc.memory_barrier_buffers();

            let qk = match (&layer.q_norm, &layer.k_norm) {
                (Some(qn), Some(kn)) => Some(QkNormBuffers {
                    q_weight: &qn.weight,
                    q_bias: qn.bias.as_ref().unwrap_or(&qn.weight),
                    k_weight: &kn.weight,
                    k_bias: kn.bias.as_ref().unwrap_or(&kn.weight),
                    eps: DEFAULT_LN_EPS,
                }),
                _ => None,
            };
            kernels.encoder_attn_bf16(
                enc,
                qkv_buf,
                qk,
                attn_out,
                t,
                h,
                hd,
                valid_len,
                self.rotary_dim,
                rope_base,
            );
            enc.memory_barrier_buffers();

            layer.out_proj.forward_bf16(kernels, enc, attn_out, proj_out, t);
            enc.memory_barrier_buffers();

            kernels.add_bf16(enc, x, proj_out, x, t * d);
            enc.memory_barrier_buffers();

            kernels.layernorm_bf16(
                enc,
                x,
                &layer.norm2.weight,
                layer.norm2.bias.as_ref(),
                norm_buf,
                t,
                d,
                DEFAULT_LN_EPS,
            );
            enc.memory_barrier_buffers();

            layer.ffn_up.forward_bf16(kernels, enc, norm_buf, ff_hidden, t);
            enc.memory_barrier_buffers();

            kernels.gelu_bf16(enc, ff_hidden, ff_hidden, t * layer.ffn_up.out_dim());
            enc.memory_barrier_buffers();

            layer.ffn_down.forward_bf16(kernels, enc, ff_hidden, proj_out, t);
            enc.memory_barrier_buffers();

            kernels.add_bf16(enc, x, proj_out, x, t * d);
            enc.memory_barrier_buffers();
        }

        kernels.layernorm_bf16(
            enc,
            x,
            &self.final_norm.weight,
            self.final_norm.bias.as_ref(),
            out,
            t,
            d,
            DEFAULT_LN_EPS,
        );
        enc.memory_barrier_buffers();
    }

    fn run_encode(
        &self,
        kernels: &NemotronKernels,
        device: &Device,
        queue: &CommandQueue,
        x: &Buffer,
        t: usize,
        valid_len: usize,
    ) -> Result<Buffer> {
        let d = self.cfg.d_model;
        let ff = self.layers.first().map_or(self.cfg.ff_hidden_size(), |l| l.ffn_up.out_dim() as usize);
        if self.cfg.xscaling {
            scale_bf16_buffer_inplace_host(x.clone(), t * d, (d as f32).sqrt());
        }
        let out = device.new_buffer(t * d * 2)?;
        let norm_buf = device.new_buffer(t * d * 2)?;
        let qkv_buf = device.new_buffer(t * 3 * d * 2)?;
        let attn_out = device.new_buffer(t * d * 2)?;
        let ff_hidden = device.new_buffer(t * ff * 2)?;
        let proj_out = device.new_buffer(t * d * 2)?;
        submit_and_wait(queue, |enc| {
            self.encode_into_encoder(
                kernels,
                enc,
                x,
                &out,
                t as u32,
                valid_len as u32,
                &norm_buf,
                &qkv_buf,
                &attn_out,
                &ff_hidden,
                &proj_out,
            );
        })?;
        Ok(out)
    }
}

fn scale_bf16_buffer_inplace_host(mut buf: Buffer, count: usize, scale: f32) {
    let bytes = &mut buf.as_bytes_mut()[..count * 2];
    for c in bytes.chunks_exact_mut(2) {
        let v = bf16::from_le_bytes([c[0], c[1]]).to_f32() * scale;
        let out = bf16::from_f32(v).to_le_bytes();
        c[0] = out[0];
        c[1] = out[1];
    }
}

/// Pure host FeatureStacking matching `nemotron_diarization.FeatureStacking`:
/// transposes `[n_mels, len]` -> `[len, n_mels]`, right-pads to multiple of `factor`,
/// and flattens into `[ceil(len / factor), factor * n_mels]`.
pub(crate) fn stack_features_bf16(
    features: &[f32],
    n_mels: usize,
    len: usize,
    factor: usize,
) -> Vec<f32> {
    assert_eq!(features.len(), n_mels * len);
    let t_enc = len.div_ceil(factor);
    let width = factor * n_mels;
    let mut out = vec![0.0f32; t_enc * width];
    for t in 0..len {
        let te = t / factor;
        let f = t % factor;
        let row_base = te * width + f * n_mels;
        for m in 0..n_mels {
            // Round input features to bf16 parity with MLX pre_encode cast.
            out[row_base + m] = features[m * len + t];
        }
    }
    out
}

/// Extract column slice `[start_col .. end_col)` from row-major `[n_mels, total_frames]`.
fn slice_mel_columns(
    features: &[f32],
    n_mels: usize,
    total_frames: usize,
    start_col: usize,
    end_col: usize,
) -> Vec<f32> {
    let len = end_col - start_col;
    let mut out = vec![0.0f32; n_mels * len];
    for m in 0..n_mels {
        let src = &features[m * total_frames + start_col..m * total_frames + end_col];
        out[m * len..(m + 1) * len].copy_from_slice(src);
    }
    out
}

// ---------------------------------------------------------------------------
// Sortformer speaker modules (subpixel_upsample + MLP + sigmoid)
// ---------------------------------------------------------------------------

struct SortformerSpeakerModules {
    encoder_proj: LinearWeight,
    subpixel_w: Buffer,
    subpixel_b: Option<Buffer>,
    first_hidden_to_hidden: LinearWeight,
    single_hidden_to_spks: LinearWeight,
    learnable_sil_emb: Vec<f32>,
    tf_d_model: usize,
    subsampling_factor: usize,
    num_speakers: usize,
}

impl SortformerSpeakerModules {
    fn load(
        store: &ShardReader,
        device: &Device,
        prefix: &str,
        cfg: &DiarizationModulesConfig,
        gpu_bytes: &mut u64,
    ) -> Result<Self> {
        let encoder_proj = LinearWeight::load_bf16_or_fp8(
            store,
            device,
            &format!("{prefix}.encoder_proj"),
            gpu_bytes,
        )?;
        let tf_d_model = encoder_proj.out_dim() as usize;

        let sp_w_name = format!("{prefix}.subpixel_upsample.weight");
        let sp_b_name = format!("{prefix}.subpixel_upsample.bias");
        let sp_info = store.tensor_info(&sp_w_name)?;
        if sp_info.shape.len() != 3 || sp_info.shape[2] != 3 {
            bail!(
                "expected subpixel_upsample.weight [out_c, in_c, 3], got {:?}",
                sp_info.shape
            );
        }
        let subsampling_factor = sp_info.shape[0] / tf_d_model;
        if subsampling_factor != cfg.subsampling_factor || sp_info.shape[0] != tf_d_model * subsampling_factor {
            bail!(
                "subpixel_upsample shape {:?} mismatches tf_d_model={tf_d_model} factor={}",
                sp_info.shape,
                cfg.subsampling_factor
            );
        }
        let (subpixel_w, wb) = store.load_bf16_buffer(device, &sp_w_name)?;
        *gpu_bytes += wb;
        let subpixel_b = if store.contains(&sp_b_name) {
            let (b_buf, bb) = store.load_bf16_buffer(device, &sp_b_name)?;
            *gpu_bytes += bb;
            Some(b_buf)
        } else {
            None
        };

        let first_hidden_to_hidden = LinearWeight::load_bf16_or_fp8(
            store,
            device,
            &format!("{prefix}.first_hidden_to_hidden"),
            gpu_bytes,
        )?;
        let single_hidden_to_spks = LinearWeight::load_bf16_or_fp8(
            store,
            device,
            &format!("{prefix}.single_hidden_to_spks"),
            gpu_bytes,
        )?;
        let num_speakers = single_hidden_to_spks.out_dim() as usize;

        let sil_name = format!("{prefix}.learnable_sil_emb");
        let learnable_sil_emb = if store.contains(&sil_name) {
            store.read_f32_vec(&sil_name)?
        } else {
            vec![0.0f32; cfg.fc_d_model]
        };

        Ok(Self {
            encoder_proj,
            subpixel_w,
            subpixel_b,
            first_hidden_to_hidden,
            single_hidden_to_spks,
            learnable_sil_emb,
            tf_d_model,
            subsampling_factor,
            num_speakers,
        })
    }

    /// Run `encoder_proj -> subpixel_upsample -> ReLU -> first_hidden_to_hidden -> ReLU -> single_hidden_to_spks -> sigmoid`.
    /// Returns FP32 probabilities `[t_enc * factor, num_speakers]`.
    fn forward(
        &self,
        kernels: &NemotronKernels,
        device: &Device,
        queue: &CommandQueue,
        encoded: &Buffer,
        t_enc: usize,
    ) -> Result<Vec<f32>> {
        let h = self.tf_d_model;
        let out_c = h * self.subsampling_factor;
        let t_high = t_enc * self.subsampling_factor;

        let proj_buf = device.new_buffer(t_enc * h * 2)?;
        let mut up_buf = device.new_buffer(t_high * h * 2)?;
        submit_and_wait(queue, |enc| {
            self.encoder_proj.forward_bf16(kernels, enc, encoded, &proj_buf, t_enc as u32);
            enc.memory_barrier_buffers();
            kernels.conv1d_k3_bf16(
                enc,
                &proj_buf,
                &self.subpixel_w,
                self.subpixel_b.as_ref(),
                &up_buf,
                t_enc as u32,
                h as u32,
                out_c as u32,
            );
        })?;

        apply_relu_bf16_inplace(&mut up_buf, t_high * h);
        let mut hid_buf = device.new_buffer(t_high * h * 2)?;
        submit_and_wait(queue, |enc| {
            self.first_hidden_to_hidden
                .forward_bf16(kernels, enc, &up_buf, &hid_buf, t_high as u32);
        })?;

        apply_relu_bf16_inplace(&mut hid_buf, t_high * h);
        let spk_logits = device.new_buffer(t_high * self.num_speakers * 2)?;
        submit_and_wait(queue, |enc| {
            self.single_hidden_to_spks
                .forward_bf16(kernels, enc, &hid_buf, &spk_logits, t_high as u32);
        })?;

        let raw = read_bf16_slice(&spk_logits, 0, t_high * self.num_speakers);
        Ok(raw.into_iter().map(sigmoid_f32).collect())
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// ---------------------------------------------------------------------------
// ParallelExpertEncoder & Perception
// ---------------------------------------------------------------------------

/// Output of [`Perception::forward`].
pub struct PerceptionOutput {
    /// Projected audio token embeddings `[num_audio_tokens, hidden_size]` (BF16).
    pub audio_embeds: Buffer,
    pub num_audio_tokens: usize,
    /// Unfused ASR encoder states `[num_audio_tokens, asr_d_model]` (BF16), when requested.
    pub asr_states: Option<Buffer>,
    /// Native 10ms speaker probabilities `[num_audio_tokens * factor, num_speakers]` (FP32), when requested.
    pub speaker_probs: Option<Vec<f32>>,
}

/// Complete Nemotron-3.5-Transcribe perception tower (log-mel + ASR + Sortformer + projection).
pub struct Perception {
    cfg: NemotronTranscribeConfig,
    mel_window: Vec<f32>,
    mel_fb: Vec<f32>,
    asr_encoder: Bf16TransformerEncoder,
    diar_encoder: Bf16TransformerEncoder,
    diar_modules: SortformerSpeakerModules,
    asr_norm_w: Vec<f32>,
    asr_norm_b: Vec<f32>,
    diar_norm_w: Vec<f32>,
    diar_norm_b: Vec<f32>,
    diar_kernel: Vec<f32>,
    proj: LinearWeight,
    pub memory_bytes: u64,
}

impl Perception {
    pub(crate) fn load(
        store: &ShardReader,
        device: &Device,
        cfg: &NemotronTranscribeConfig,
    ) -> Result<Self> {
        let mut gpu_bytes = 0u64;

        let fb_name = "perception.preprocessor.featurizer.fb";
        let win_name = "perception.preprocessor.featurizer.window";
        let mel_fb = if store.contains(fb_name) {
            let v = store.read_f32_vec(fb_name)?;
            let expected = cfg.mel.feature_size * (cfg.mel.n_fft / 2 + 1);
            if v.len() != expected {
                bail!("mel filterbank `{fb_name}` has {} elems, expected {expected}", v.len());
            }
            v
        } else {
            audio::slaney_mel_filterbank(
                cfg.mel.sampling_rate,
                cfg.mel.n_fft,
                cfg.mel.feature_size,
            )
        };
        let mel_window = if store.contains(win_name) {
            store.read_f32_vec(win_name)?
        } else {
            audio::hanning_periodic(cfg.mel.win_length)
        };

        let asr_encoder = Bf16TransformerEncoder::load(
            store,
            device,
            "perception.encoder.asr_encoder",
            &cfg.asr_encoder,
            &mut gpu_bytes,
        )?;
        let diar_encoder = Bf16TransformerEncoder::load(
            store,
            device,
            "perception.encoder.diarization_model.encoder",
            &cfg.diarization.encoder_config,
            &mut gpu_bytes,
        )?;
        let diar_modules = SortformerSpeakerModules::load(
            store,
            device,
            "perception.encoder.diarization_model.sortformer_modules",
            &cfg.diarization.modules_config,
            &mut gpu_bytes,
        )?;

        let asr_norm_w = store.read_f32_vec("perception.encoder.asr_norm.weight")?;
        let asr_norm_b = store.read_f32_vec("perception.encoder.asr_norm.bias")?;
        let diar_norm_w = store.read_f32_vec("perception.encoder.diar_norm.weight")?;
        let diar_norm_b = store.read_f32_vec("perception.encoder.diar_norm.bias")?;
        let diar_kernel =
            build_diarization_sinusoidal_kernel(cfg.diarization.num_speakers, cfg.asr_encoder.d_model);

        let proj =
            LinearWeight::load_bf16_or_fp8(store, device, "perception.proj", &mut gpu_bytes)?;

        Ok(Self {
            cfg: cfg.clone(),
            mel_window,
            mel_fb,
            asr_encoder,
            diar_encoder,
            diar_modules,
            asr_norm_w,
            asr_norm_b,
            diar_norm_w,
            diar_norm_b,
            diar_kernel,
            proj,
            memory_bytes: gpu_bytes,
        })
    }

    pub fn forward(
        &self,
        kernels: &NemotronKernels,
        device: &Device,
        queue: &CommandQueue,
        audio_16k: &[f32],
        return_alignment: bool,
    ) -> Result<PerceptionOutput> {
        if audio_16k.len() < self.cfg.mel.hop_length {
            bail!(
                "expected mono audio with at least {} samples (got {})",
                self.cfg.mel.hop_length,
                audio_16k.len()
            );
        }
        if !audio_16k.iter().all(|s| s.is_finite()) {
            bail!("audio contains non-finite samples");
        }

        let n_mels = self.cfg.mel.feature_size;
        let (features, total) =
            audio::compute_mel_features(audio_16k, &self.cfg.mel, &self.mel_window, &self.mel_fb);
        if total == 0 {
            bail!("audio produced zero log-mel frames");
        }
        let normalized = audio::normalize_features(&features, n_mels, total);

        let factor = self.cfg.asr_encoder.subsampling_factor;
        let size = self.cfg.pe_encoder.online_inference_length * factor;
        let left = self.cfg.pe_encoder.chunk_left_context * factor;
        let right = self.cfg.pe_encoder.chunk_right_context * factor;
        let asr_d = self.cfg.asr_encoder.d_model;
        let diar_d = self.cfg.diarization.encoder_config.d_model;
        let num_spk = self.cfg.diarization.num_speakers;
        let out_d = self.cfg.perception_output_dim;

        let mut state = StreamingDiarState::new(diar_d, num_spk);
        let mut proj_chunks: Vec<u8> = Vec::new();
        let mut asr_chunks: Vec<u8> = Vec::new();
        let mut spk_probs_all: Vec<f32> = Vec::new();
        let mut total_enc_frames = 0usize;

        let mut start = 0usize;
        while start < total {
            let end = (start + size).min(total);
            let ctx_start = start.saturating_sub(left);
            let ctx_end = (end + right).min(total);
            let length = ctx_end - ctx_start;

            // ASR encoder chunk.
            let norm_slice = slice_mel_columns(&normalized, n_mels, total, ctx_start, ctx_end);
            let (asr_pre, asr_t_enc) =
                self.asr_encoder
                    .pre_encode(kernels, device, queue, &norm_slice, n_mels, length)?;
            let asr_enc = self
                .asr_encoder
                .run_encode(kernels, device, queue, &asr_pre, asr_t_enc, asr_t_enc)?;
            let first = (start - ctx_start) / factor;
            let count = end.div_ceil(factor) - start.div_ceil(factor);
            let encoded_central = read_bf16_slice(&asr_enc, first * asr_d, count * asr_d);

            // Diarization streaming step.
            let feat_slice = slice_mel_columns(&features, n_mels, total, ctx_start, ctx_end);
            let (diar_chunk_buf, diar_chunk_len) =
                self.diar_encoder
                    .pre_encode(kernels, device, queue, &feat_slice, n_mels, length)?;
            let diar_chunk_f32 = read_bf16_slice(&diar_chunk_buf, 0, diar_chunk_len * diar_d);

            let cache_len = state.spkcache_frames;
            let fifo_len = state.fifo_frames;
            let combined_len = cache_len + fifo_len + diar_chunk_len;
            let mut combined_f32 = Vec::with_capacity(combined_len * diar_d);
            combined_f32.extend_from_slice(&state.spkcache);
            combined_f32.extend_from_slice(&state.fifo);
            combined_f32.extend_from_slice(&diar_chunk_f32);
            let combined_buf = upload_bf16(device, &combined_f32)?;

            let diar_enc = self.diar_encoder.run_encode(
                kernels,
                device,
                queue,
                &combined_buf,
                combined_len,
                combined_len,
            )?;
            let high_probs =
                self.diar_modules
                    .forward(kernels, device, queue, &diar_enc, combined_len)?;

            // Pool native 10 ms probabilities to 80 ms encoder frames for AOSC scoring.
            let mut low_preds = vec![0.0f32; combined_len * num_spk];
            let inv_factor = 1.0f32 / factor as f32;
            for t in 0..combined_len {
                for s in 0..num_spk {
                    let mut sum = 0.0f32;
                    for j in 0..factor {
                        sum += high_probs[(t * factor + j) * num_spk + s];
                    }
                    low_preds[t * num_spk + s] = sum * inv_factor;
                }
            }

            let central = count * factor;
            let left_enc = (start - ctx_start) / factor;
            let start_enc = cache_len + fifo_len + left_enc;
            let native_slice =
                &high_probs[start_enc * factor * num_spk..(start_enc * factor + central) * num_spk];

            let chunk_embs_central =
                &diar_chunk_f32[left_enc * diar_d..(left_enc + count) * diar_d];
            sortformer_streaming_update_state(
                &mut state,
                chunk_embs_central,
                &low_preds,
                left_enc,
                count,
                central,
                &self.diar_modules.learnable_sil_emb,
                &self.cfg.diarization.modules_config,
            );

            // Mean-pool central speaker probabilities across `factor` frames.
            let mut pooled_probs = vec![0.0f32; count * num_spk];
            for t in 0..count {
                for s in 0..num_spk {
                    let mut sum = 0.0f32;
                    for j in 0..factor {
                        sum += native_slice[(t * factor + j) * num_spk + s];
                    }
                    pooled_probs[t * num_spk + s] = sum * inv_factor;
                }
            }

            // Sinusoidal speaker fusion.
            let fused_f32 = fuse_asr_and_speaker(
                &encoded_central,
                &pooled_probs,
                count,
                asr_d,
                num_spk,
                &self.asr_norm_w,
                &self.asr_norm_b,
                &self.diar_norm_w,
                &self.diar_norm_b,
                &self.diar_kernel,
                self.cfg.pe_encoder.speaker_feature_mode,
                self.cfg.pe_encoder.spk_kernel_scale,
            );
            let fused_buf = upload_bf16(device, &fused_f32)?;
            let proj_buf = device.new_buffer(count * out_d * 2)?;
            submit_and_wait(queue, |enc| {
                self.proj.forward_bf16(kernels, enc, &fused_buf, &proj_buf, count as u32);
            })?;
            proj_chunks.extend_from_slice(&proj_buf.as_bytes()[..count * out_d * 2]);

            if return_alignment {
                let raw_start = first * asr_d * 2;
                let raw_end = (first + count) * asr_d * 2;
                asr_chunks.extend_from_slice(&asr_enc.as_bytes()[raw_start..raw_end]);
                spk_probs_all.extend_from_slice(native_slice);
            }

            total_enc_frames += count;
            start += size;
        }

        let audio_embeds = device.new_buffer_with_bytes(&proj_chunks)?;
        let (asr_states, speaker_probs) = if return_alignment {
            (
                Some(device.new_buffer_with_bytes(&asr_chunks)?),
                Some(spk_probs_all),
            )
        } else {
            (None, None)
        };

        Ok(PerceptionOutput {
            audio_embeds,
            num_audio_tokens: total_enc_frames,
            asr_states,
            speaker_probs,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fuse_asr_and_speaker(
    states: &[f32],
    probabilities: &[f32],
    frames: usize,
    asr_d: usize,
    num_spk: usize,
    asr_norm_w: &[f32],
    asr_norm_b: &[f32],
    diar_norm_w: &[f32],
    diar_norm_b: &[f32],
    diar_kernel: &[f32],
    mode: SpeakerFeatureMode,
    spk_kernel_scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * asr_d];
    let mut probs_row = vec![0.0f32; num_spk];
    let mut targets = vec![0.0f32; num_spk];

    for t in 0..frames {
        // Match MLX: cast probabilities to BF16 before optional threshold and LayerNorm.
        for s in 0..num_spk {
            let p = bf16::from_f32(probabilities[t * num_spk + s]).to_f32();
            probs_row[s] = match mode {
                SpeakerFeatureMode::Continuous => p,
                SpeakerFeatureMode::Thresholded { threshold } => {
                    if p > threshold {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
        }

        // LayerNorm over speakers.
        let p_mean = probs_row.iter().sum::<f32>() / num_spk as f32;
        let p_var = probs_row
            .iter()
            .map(|&v| {
                let d = v - p_mean;
                d * d
            })
            .sum::<f32>()
            / num_spk as f32;
        let p_inv = 1.0 / (p_var + DEFAULT_LN_EPS).sqrt();
        for s in 0..num_spk {
            let n = (probs_row[s] - p_mean) * p_inv * diar_norm_w[s] + diar_norm_b[s];
            targets[s] = bf16::from_f32(n).to_f32();
        }

        // LayerNorm over ASR state.
        let s_row = &states[t * asr_d..(t + 1) * asr_d];
        let s_mean = s_row.iter().sum::<f32>() / asr_d as f32;
        let s_var = s_row
            .iter()
            .map(|&v| {
                let d = v - s_mean;
                d * d
            })
            .sum::<f32>()
            / asr_d as f32;
        let s_inv = 1.0 / (s_var + DEFAULT_LN_EPS).sqrt();

        let dst = &mut out[t * asr_d..(t + 1) * asr_d];
        for d in 0..asr_d {
            let mut infusion = 0.0f32;
            for s in 0..num_spk {
                infusion += targets[s] * diar_kernel[s * asr_d + d];
            }
            let normed = (s_row[d] - s_mean) * s_inv * asr_norm_w[d] + asr_norm_b[d];
            dst[d] = normed + spk_kernel_scale * infusion;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// FP32 CTC timestamp head (chunked, compact-column projection)
// ---------------------------------------------------------------------------

struct LayerNormF32 {
    weight: Buffer,
    bias: Option<Buffer>,
}

impl LayerNormF32 {
    fn load(
        store: &ShardReader,
        device: &Device,
        prefix: &str,
        gpu_bytes: &mut u64,
    ) -> Result<Self> {
        let (weight, wb) = store.load_f32_buffer(device, &format!("{prefix}.weight"))?;
        *gpu_bytes += wb;
        let b_name = format!("{prefix}.bias");
        let bias = if store.contains(&b_name) {
            let (b_buf, bb) = store.load_f32_buffer(device, &b_name)?;
            *gpu_bytes += bb;
            Some(b_buf)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }
}

struct F32EncoderBlock {
    norm1: LayerNormF32,
    w_qkv: F32LinearWeight,
    q_norm: Option<LayerNormF32>,
    k_norm: Option<LayerNormF32>,
    out_proj: F32LinearWeight,
    norm2: LayerNormF32,
    ffn_up: F32LinearWeight,
    ffn_down: F32LinearWeight,
}

/// Optional FP32 residual-Transformer CTC timestamp decoder head.
pub struct CtcTimestampHead {
    upsampling_factor: usize,
    upsample_w: Option<Buffer>,
    upsample_b: Option<Buffer>,
    residual_scale: f32,
    embed_norm: Option<LayerNormF32>,
    layers: Vec<F32EncoderBlock>,
    final_norm: LayerNormF32,
    decoder_proj: F32LinearWeight,
    transformer_cfg: TransformerEncoderConfig,
    rotary_dim: u32,
    pub memory_bytes: u64,
}

impl CtcTimestampHead {
    pub(crate) fn load_if_present(
        store: &ShardReader,
        device: &Device,
        cfg: &NemotronTranscribeConfig,
    ) -> Result<Option<Self>> {
        let Some(ref ctc_cfg) = cfg.ctc_timestamps else {
            return Ok(None);
        };
        if !ctc_cfg.enabled {
            return Ok(None);
        }
        let Some(ref dec_cfg): Option<CtcDecoderConfig> = ctc_cfg.decoder_config else {
            return Ok(None);
        };
        let dec_w_name = "ctc_timestamp.decoder.decoder_layers.0.weight";
        if !store.contains(dec_w_name) {
            return Ok(None);
        }

        let mut gpu_bytes = 0u64;
        let base = "ctc_timestamp.decoder";

        let (upsample_w, upsample_b) = if dec_cfg.upsampling_factor > 1 {
            let uw_name = format!("{base}.upsample.weight");
            let ub_name = format!("{base}.upsample.bias");
            let (uw, uwb) = store.load_f32_buffer(device, &uw_name)?;
            gpu_bytes += uwb;
            let ub = if store.contains(&ub_name) {
                let (b, bb) = store.load_f32_buffer(device, &ub_name)?;
                gpu_bytes += bb;
                Some(b)
            } else {
                None
            };
            (Some(uw), ub)
        } else {
            (None, None)
        };

        let rs_name = format!("{base}.residual_scale");
        let residual_scale = if store.contains(&rs_name) {
            store.read_scalar_f32(&rs_name)?
        } else {
            dec_cfg.residual_scale
        };

        let tf_cfg = &dec_cfg.transformer;
        let tf_prefix = format!("{base}.transformer");
        let en_name = format!("{tf_prefix}.embed_norm");
        let embed_norm = if tf_cfg.pre_block_norm && store.contains(&format!("{en_name}.weight")) {
            Some(LayerNormF32::load(store, device, &en_name, &mut gpu_bytes)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(tf_cfg.n_layers);
        for i in 0..tf_cfg.n_layers {
            let lp = format!("{tf_prefix}.layers.{i}");
            let norm1 = LayerNormF32::load(store, device, &format!("{lp}.norm1"), &mut gpu_bytes)?;
            let w_qkv = F32LinearWeight::load(store, device, &format!("{lp}.attn.w_qkv"), &mut gpu_bytes)?;
            let (q_norm, k_norm) = if tf_cfg.qk_norm {
                let qn = LayerNormF32::load(store, device, &format!("{lp}.attn.q_norm"), &mut gpu_bytes)?;
                let kn = LayerNormF32::load(store, device, &format!("{lp}.attn.k_norm"), &mut gpu_bytes)?;
                (Some(qn), Some(kn))
            } else {
                (None, None)
            };
            let out_proj =
                F32LinearWeight::load(store, device, &format!("{lp}.attn.out_proj"), &mut gpu_bytes)?;
            let norm2 = LayerNormF32::load(store, device, &format!("{lp}.norm2"), &mut gpu_bytes)?;
            let (up_p, dn_p) = pick_ffn_prefixes(store, &lp)?;
            let ffn_up = F32LinearWeight::load(store, device, &up_p, &mut gpu_bytes)?;
            let ffn_down = F32LinearWeight::load(store, device, &dn_p, &mut gpu_bytes)?;
            layers.push(F32EncoderBlock {
                norm1,
                w_qkv,
                q_norm,
                k_norm,
                out_proj,
                norm2,
                ffn_up,
                ffn_down,
            });
        }

        let final_norm =
            LayerNormF32::load(store, device, &format!("{tf_prefix}.final_norm"), &mut gpu_bytes)?;
        let decoder_proj =
            F32LinearWeight::load(store, device, &format!("{base}.decoder_layers.0"), &mut gpu_bytes)?;
        let rotary_dim = (tf_cfg.head_dim() as f64 * tf_cfg.rotary_fraction) as u32;

        Ok(Some(Self {
            upsampling_factor: dec_cfg.upsampling_factor,
            upsample_w,
            upsample_b,
            residual_scale,
            embed_norm,
            layers,
            final_norm,
            decoder_proj,
            transformer_cfg: tf_cfg.clone(),
            rotary_dim,
            memory_bytes: gpu_bytes,
        }))
    }

    pub fn blank_id(&self) -> u32 {
        self.decoder_proj.out_dim - 1
    }

    pub fn upsampling_factor(&self) -> usize {
        self.upsampling_factor
    }

    /// Compute chunked compact CTC log-probabilities `[total_frames, columns.len()]`
    /// without ever allocating `total_frames x full_vocab`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_compact_log_probs(
        &self,
        kernels: &NemotronKernels,
        device: &Device,
        queue: &CommandQueue,
        asr_states_bf16: &Buffer,
        total_enc_frames: usize,
        pe_cfg: &PeEncoderConfig,
        columns: &[u32],
    ) -> Result<(Vec<f32>, usize)> {
        if columns.is_empty() || total_enc_frames == 0 {
            return Ok((Vec::new(), 0));
        }
        let d = self.transformer_cfg.d_model;
        let h = self.transformer_cfg.n_heads as u32;
        let hd = self.transformer_cfg.head_dim() as u32;
        let vocab = self.decoder_proj.out_dim as usize;
        let factor = self.upsampling_factor;
        let rope_base = self.transformer_cfg.rope_base as f32;
        let size = pe_cfg.online_inference_length;
        let left = pe_cfg.chunk_left_context;
        let right = pe_cfg.chunk_right_context;
        let ff = self
            .layers
            .first()
            .map_or(self.transformer_cfg.ff_hidden_size(), |l| l.ffn_up.out_dim as usize);

        let sub_batch_logits = device.new_buffer(CTC_PROJ_SUB_BATCH * vocab * 4)?;
        let mut out_log_probs = Vec::with_capacity(total_enc_frames * factor * columns.len());
        let mut total_out_frames = 0usize;

        let mut start = 0usize;
        while start < total_enc_frames {
            let end = (start + size).min(total_enc_frames);
            let first = start.saturating_sub(left);
            let last = (end + right).min(total_enc_frames);
            let chunk_in_t = last - first;
            let chunk_t = chunk_in_t * factor;

            let raw_states = read_bf16_slice(asr_states_bf16, first * d, chunk_in_t * d);
            let in_buf = upload_f32(device, &raw_states)?;

            let states_buf = if let Some(ref uw) = self.upsample_w {
                let up = device.new_buffer(chunk_t * d * 4)?;
                submit_and_wait(queue, |enc| {
                    kernels.conv_transpose1d_f32(
                        enc,
                        &in_buf,
                        uw,
                        self.upsample_b.as_ref(),
                        &up,
                        chunk_in_t as u32,
                        d as u32,
                        d as u32,
                        factor as u32,
                    );
                })?;
                up
            } else {
                in_buf
            };

            // Working copy for residual Transformer encoder.
            let x_buf = if self.transformer_cfg.xscaling {
                let scale = (d as f32).sqrt();
                let mut scaled = read_f32_slice(&states_buf, 0, chunk_t * d);
                for v in &mut scaled {
                    *v *= scale;
                }
                upload_f32(device, &scaled)?
            } else {
                device.new_buffer_with_bytes(&states_buf.as_bytes()[..chunk_t * d * 4])?
            };

            let encoded_buf = device.new_buffer(chunk_t * d * 4)?;
            let norm_buf = device.new_buffer(chunk_t * d * 4)?;
            let qkv_buf = device.new_buffer(chunk_t * 3 * d * 4)?;
            let attn_out = device.new_buffer(chunk_t * d * 4)?;
            let ff_hidden = device.new_buffer(chunk_t * ff * 4)?;
            let proj_out = device.new_buffer(chunk_t * d * 4)?;
            let hidden_buf = device.new_buffer(chunk_t * d * 4)?;

            submit_and_wait(queue, |enc| {
                let t = chunk_t as u32;
                let du = d as u32;
                if let Some(ref en) = self.embed_norm {
                    kernels.layernorm_f32(
                        enc,
                        &x_buf,
                        &en.weight,
                        en.bias.as_ref(),
                        &x_buf,
                        t,
                        du,
                        DEFAULT_LN_EPS,
                    );
                    enc.memory_barrier_buffers();
                }
                for layer in &self.layers {
                    kernels.layernorm_f32(
                        enc,
                        &x_buf,
                        &layer.norm1.weight,
                        layer.norm1.bias.as_ref(),
                        &norm_buf,
                        t,
                        du,
                        DEFAULT_LN_EPS,
                    );
                    enc.memory_barrier_buffers();

                    kernels.f32_linear_f32(
                        enc,
                        &norm_buf,
                        &layer.w_qkv.weight,
                        layer.w_qkv.bias.as_ref(),
                        &qkv_buf,
                        t,
                        layer.w_qkv.out_dim,
                        layer.w_qkv.in_dim,
                    );
                    enc.memory_barrier_buffers();

                    let qk = match (&layer.q_norm, &layer.k_norm) {
                        (Some(qn), Some(kn)) => Some(QkNormBuffers {
                            q_weight: &qn.weight,
                            q_bias: qn.bias.as_ref().unwrap_or(&qn.weight),
                            k_weight: &kn.weight,
                            k_bias: kn.bias.as_ref().unwrap_or(&kn.weight),
                            eps: DEFAULT_LN_EPS,
                        }),
                        _ => None,
                    };
                    kernels.encoder_attn_f32(
                        enc,
                        &qkv_buf,
                        qk,
                        &attn_out,
                        t,
                        h,
                        hd,
                        t,
                        self.rotary_dim,
                        rope_base,
                    );
                    enc.memory_barrier_buffers();

                    kernels.f32_linear_f32(
                        enc,
                        &attn_out,
                        &layer.out_proj.weight,
                        layer.out_proj.bias.as_ref(),
                        &proj_out,
                        t,
                        layer.out_proj.out_dim,
                        layer.out_proj.in_dim,
                    );
                    enc.memory_barrier_buffers();

                    kernels.add_f32(enc, &x_buf, &proj_out, &x_buf, t * du);
                    enc.memory_barrier_buffers();

                    kernels.layernorm_f32(
                        enc,
                        &x_buf,
                        &layer.norm2.weight,
                        layer.norm2.bias.as_ref(),
                        &norm_buf,
                        t,
                        du,
                        DEFAULT_LN_EPS,
                    );
                    enc.memory_barrier_buffers();

                    kernels.f32_linear_f32(
                        enc,
                        &norm_buf,
                        &layer.ffn_up.weight,
                        layer.ffn_up.bias.as_ref(),
                        &ff_hidden,
                        t,
                        layer.ffn_up.out_dim,
                        layer.ffn_up.in_dim,
                    );
                    enc.memory_barrier_buffers();

                    kernels.gelu_f32(enc, &ff_hidden, &ff_hidden, t * layer.ffn_up.out_dim);
                    enc.memory_barrier_buffers();

                    kernels.f32_linear_f32(
                        enc,
                        &ff_hidden,
                        &layer.ffn_down.weight,
                        layer.ffn_down.bias.as_ref(),
                        &proj_out,
                        t,
                        layer.ffn_down.out_dim,
                        layer.ffn_down.in_dim,
                    );
                    enc.memory_barrier_buffers();

                    kernels.add_f32(enc, &x_buf, &proj_out, &x_buf, t * du);
                    enc.memory_barrier_buffers();
                }

                kernels.layernorm_f32(
                    enc,
                    &x_buf,
                    &self.final_norm.weight,
                    self.final_norm.bias.as_ref(),
                    &encoded_buf,
                    t,
                    du,
                    DEFAULT_LN_EPS,
                );
                enc.memory_barrier_buffers();

                kernels.scaled_add_f32(
                    enc,
                    &states_buf,
                    &encoded_buf,
                    &hidden_buf,
                    self.residual_scale,
                    t * du,
                );
            })?;

            // Trim chunk context and project in small row sub-batches so only
            // compact columns + logsumexp are retained on host.
            let trim_start = (start - first) * factor;
            let trim_end = (end - first) * factor;
            let trimmed_t = trim_end - trim_start;
            let sub_in = device.new_buffer(CTC_PROJ_SUB_BATCH * d * 4)?;

            let mut row_off = 0usize;
            while row_off < trimmed_t {
                let m = CTC_PROJ_SUB_BATCH.min(trimmed_t - row_off);
                let byte_src = (trim_start + row_off) * d * 4;
                let byte_len = m * d * 4;
                let mut sub_in_copy = sub_in.clone();
                sub_in_copy.as_bytes_mut()[..byte_len]
                    .copy_from_slice(&hidden_buf.as_bytes()[byte_src..byte_src + byte_len]);

                submit_and_wait(queue, |enc| {
                    kernels.f32_linear_f32(
                        enc,
                        &sub_in_copy,
                        &self.decoder_proj.weight,
                        self.decoder_proj.bias.as_ref(),
                        &sub_batch_logits,
                        m as u32,
                        self.decoder_proj.out_dim,
                        self.decoder_proj.in_dim,
                    );
                })?;

                extract_compact_log_probs_rows(
                    &read_f32_slice(&sub_batch_logits, 0, m * vocab),
                    m,
                    vocab,
                    columns,
                    &mut out_log_probs,
                );
                row_off += m;
            }

            total_out_frames += trimmed_t;
            start += size;
        }

        Ok((out_log_probs, total_out_frames))
    }
}

pub(crate) fn extract_compact_log_probs_rows(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    columns: &[u32],
    out: &mut Vec<f32>,
) {
    assert_eq!(logits.len(), rows * vocab);
    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = row.iter().map(|&v| (v - max_v).exp()).sum();
        let lse = max_v + sum_exp.ln();
        for &col in columns {
            out.push(row[col as usize] - lse);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_features_pads_right_and_flattens_time_major() {
        // 2 mel bins x 3 frames:
        //   mel0: [1, 2, 3]
        //   mel1: [10, 20, 30]
        // factor = 2 -> t_enc = 2, width = 4
        //   row 0: [t0_m0, t0_m1, t1_m0, t1_m1] = [1, 10, 2, 20]
        //   row 1: [t2_m0, t2_m1, 0,     0    ] = [3, 30, 0, 0]
        let feats = vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
        let stacked = stack_features_bf16(&feats, 2, 3, 2);
        assert_eq!(stacked, vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 0.0, 0.0]);
    }

    #[test]
    fn compact_log_probs_matches_full_log_softmax() {
        let logits = vec![
            1.0, 2.0, 0.5, -1.0,
            -2.0, 0.0, 3.0, 1.0,
        ];
        let cols = [3u32, 1u32];
        let mut out = Vec::new();
        extract_compact_log_probs_rows(&logits, 2, 4, &cols, &mut out);
        assert_eq!(out.len(), 4);

        for r in 0..2 {
            let row = &logits[r * 4..(r + 1) * 4];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = max_v + row.iter().map(|&v| (v - max_v).exp()).sum::<f32>().ln();
            for (ci, &col) in cols.iter().enumerate() {
                let expected = row[col as usize] - lse;
                assert!((out[r * 2 + ci] - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn dtype_conversions_round_trip() {
        let src = [0.0f32, 1.5, -3.25, 42.0];
        let bf16_bytes: Vec<u8> = src
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let decoded = decode_raw_to_f32(&bf16_bytes, DType::BF16).unwrap();
        assert_eq!(decoded, src);

        let f32_bytes = convert_raw_to_f32_bytes(&bf16_bytes, DType::BF16).unwrap();
        let redecoded = decode_raw_to_f32(&f32_bytes, DType::F32).unwrap();
        assert_eq!(redecoded, src);

        let back_bf16 = convert_raw_to_bf16_bytes(&f32_bytes, DType::F32).unwrap();
        assert_eq!(back_bf16, bf16_bytes);
    }

    #[test]
    fn shard_reader_scans_standalone_shards() {
        let dir = std::env::temp_dir().join(format!(
            "bf_nemotron_shard_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let write_one = |name: &str, tensor: &str, vals: &[f32]| {
            let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let header = serde_json::json!({
                tensor: {
                    "dtype": "F32",
                    "shape": [vals.len()],
                    "data_offsets": [0, payload.len()]
                }
            });
            let hbytes = serde_json::to_vec(&header).unwrap();
            let mut file = Vec::with_capacity(8 + hbytes.len() + payload.len());
            file.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
            file.extend_from_slice(&hbytes);
            file.extend_from_slice(&payload);
            std::fs::write(dir.join(name), file).unwrap();
        };
        write_one("perception.safetensors", "a.weight", &[1.0, 2.0]);
        write_one("model-mtp-fp8.safetensors", "b.weight", &[3.0, 4.0, 5.0]);

        let reader = ShardReader::open_dir(&dir).unwrap();
        assert!(reader.contains("a.weight"));
        assert!(reader.contains("b.weight"));
        assert_eq!(reader.read_f32_vec("a.weight").unwrap(), vec![1.0, 2.0]);
        assert_eq!(reader.read_f32_vec("b.weight").unwrap(), vec![3.0, 4.0, 5.0]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fuse_speaker_thresholded_and_continuous() {
        let states = vec![1.0f32, -1.0, 2.0, -2.0];
        let probs = vec![0.9f32, 0.1];
        let w1 = vec![1.0f32; 4];
        let b1 = vec![0.0f32; 4];
        let w2 = vec![1.0f32; 2];
        let b2 = vec![0.0f32; 2];
        let kernel = build_diarization_sinusoidal_kernel(2, 4);

        let cont = fuse_asr_and_speaker(
            &states,
            &probs,
            1,
            4,
            2,
            &w1,
            &b1,
            &w2,
            &b2,
            &kernel,
            SpeakerFeatureMode::Continuous,
            1.0,
        );
        let thresh = fuse_asr_and_speaker(
            &states,
            &probs,
            1,
            4,
            2,
            &w1,
            &b1,
            &w2,
            &b2,
            &kernel,
            SpeakerFeatureMode::Thresholded { threshold: 0.5 },
            1.0,
        );
        assert_eq!(cont.len(), 4);
        assert_eq!(thresh.len(), 4);
        assert!(cont.iter().all(|v| v.is_finite()));
        assert!(thresh.iter().all(|v| v.is_finite()));
    }
}
