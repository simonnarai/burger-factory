//! Bounded-RAM LRU paged prefix-cache store for DeepSeek-V4.1 KV, Engram, and
//! DSpark state.
//!
//! Snapshots live in plain Rust heap memory (never wired Metal buffers) so
//! cached prefixes consume zero wired GPU memory. Compressed KV (`comp_kv`)
//! and index keys (`index_k`) are stored as immutable, reference-counted pages
//! (`Arc<[u8]>`) of [`KV_PAGE_COMP_ROWS`] compressed rows each plus an optional
//! partial tail:
//! - Extending a restored prefix reuses unchanged full prefix pages in O(1)
//!   via `Arc::clone` with zero bytes copied.
//! - Branching snapshots sharing a common token + image-span prefix deduplicate
//!   identical full pages inside [`PrefixKvStore`], counting shared page bytes
//!   once in [`PrefixKvStore::total_bytes`].
//! - Lookup verifies the exact token prefix and image spans, making 64-bit hash
//!   collisions harmless.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bf_cache::ImageSpan;
use bf_metal::{Buffer, Device};
use bf_models::deepseek_v41::{DSparkCache, LayerKvCache};

use crate::{EngineError, Result};

/// Snapshot alignment / radix block granularity in tokens.
pub const PREFIX_BLOCK_TOKENS: usize = 64;

/// Page granularity in compressed KV rows for immutable shared prefix pages.
///
/// 128 compressed rows corresponds to 256 tokens on `ratio=2` layers and 128
/// tokens on `ratio=1` layers.
pub const KV_PAGE_COMP_ROWS: usize = 128;

/// Default prefix-cache RAM budget in MiB.
pub const DEFAULT_PREFIX_CACHE_MB: usize = 1024;

const MIB: usize = 1024 * 1024;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Immutable, reference-counted page of compressed KV or index-key bytes.
pub type KvPage = Arc<[u8]>;

#[inline]
fn page_key(page: &KvPage) -> usize {
    Arc::as_ptr(page) as *const u8 as usize
}

/// Statistics for a [`PrefixKvStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixKvStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub bytes: usize,
    pub saved_tokens: u64,
}

/// Immutable paged byte storage for compressed KV (`comp_kv`) or index keys
/// (`index_k`).
///
/// Full pages each hold `KV_PAGE_COMP_ROWS * row_bytes` bytes and can be
/// shared across snapshots in O(1) via `Arc::clone`. Any trailing partial page
/// (`< KV_PAGE_COMP_ROWS` rows) is stored in `tail`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedKvBuffer {
    /// Bytes per compressed row (e.g. 288 or 1024 for `comp_kv`, 68 or 256 for
    /// `index_k`).
    pub row_bytes: usize,
    /// Total compressed rows represented (`full_pages.len() * KV_PAGE_COMP_ROWS
    /// + tail_rows`).
    pub num_rows: usize,
    /// Full immutable shared pages, each `KV_PAGE_COMP_ROWS * row_bytes` bytes.
    pub full_pages: Vec<KvPage>,
    /// Trailing partial page (`(num_rows % KV_PAGE_COMP_ROWS) * row_bytes`
    /// bytes).
    pub tail: Vec<u8>,
}

impl PagedKvBuffer {
    /// Build a paged buffer directly from a contiguous raw byte slice.
    pub fn from_bytes(src: &[u8], row_bytes: usize, num_rows: usize) -> Self {
        Self::capture_with_base(src, row_bytes, num_rows, None, 0)
    }

    /// Capture a paged buffer from `src`, reusing unchanged full pages from
    /// `base` within `shared_comp_rows` in O(1) time and zero bytes copied.
    pub fn capture_with_base(
        src: &[u8],
        row_bytes: usize,
        num_rows: usize,
        base: Option<&PagedKvBuffer>,
        shared_comp_rows: usize,
    ) -> Self {
        if row_bytes == 0 || num_rows == 0 || src.is_empty() {
            return Self {
                row_bytes,
                num_rows: 0,
                full_pages: Vec::new(),
                tail: Vec::new(),
            };
        }
        let max_rows_in_src = src.len() / row_bytes;
        let effective_rows = num_rows.min(max_rows_in_src);
        let page_bytes = KV_PAGE_COMP_ROWS.saturating_mul(row_bytes);
        let total_full_pages = effective_rows / KV_PAGE_COMP_ROWS;
        let tail_rows = effective_rows % KV_PAGE_COMP_ROWS;

        let reusable_full_pages = match base {
            Some(base_buf) if base_buf.row_bytes == row_bytes => {
                let valid_shared_rows = shared_comp_rows
                    .min(base_buf.num_rows)
                    .min(effective_rows);
                (valid_shared_rows / KV_PAGE_COMP_ROWS)
                    .min(base_buf.full_pages.len())
                    .min(total_full_pages)
            }
            _ => 0,
        };

        let mut full_pages = Vec::with_capacity(total_full_pages);
        if let Some(base_buf) = base {
            for page_idx in 0..reusable_full_pages {
                let page = &base_buf.full_pages[page_idx];
                if page.len() == page_bytes {
                    full_pages.push(Arc::clone(page));
                } else {
                    let start = page_idx * page_bytes;
                    let end = start + page_bytes;
                    full_pages.push(Arc::from(&src[start..end]));
                }
            }
        }
        for page_idx in reusable_full_pages..total_full_pages {
            let start = page_idx * page_bytes;
            let end = start + page_bytes;
            full_pages.push(Arc::from(&src[start..end]));
        }
        let tail = if tail_rows > 0 {
            let start = total_full_pages * page_bytes;
            let end = start + tail_rows * row_bytes;
            src[start..end].to_vec()
        } else {
            Vec::new()
        };

        Self {
            row_bytes,
            num_rows: effective_rows,
            full_pages,
            tail,
        }
    }

    /// Total logical payload length in bytes.
    pub fn len(&self) -> usize {
        self.shared_pages_byte_size() + self.tail.len()
    }

    /// True when no compressed bytes are stored.
    pub fn is_empty(&self) -> bool {
        self.full_pages.is_empty() && self.tail.is_empty()
    }

    /// Number of full shared pages.
    pub fn full_page_count(&self) -> usize {
        self.full_pages.len()
    }

    /// Borrow the immutable full pages.
    pub fn full_pages(&self) -> &[KvPage] {
        &self.full_pages
    }

    /// Borrow the trailing partial page bytes.
    pub fn tail(&self) -> &[u8] {
        &self.tail
    }

    /// Flatten all full pages and the trailing partial page into a contiguous
    /// byte vector.
    pub fn to_vec(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.len());
        for page in &self.full_pages {
            out.extend_from_slice(page);
        }
        out.extend_from_slice(&self.tail);
        out
    }

    /// Copy all stored bytes (full pages + tail) into `dst`.
    pub fn copy_into(&self, dst: &mut [u8], label: &str) -> Result<()> {
        let total_bytes = self.len();
        if total_bytes > dst.len() {
            return Err(EngineError::Backend(format!(
                "prefix snapshot {label} length {total_bytes} exceeds buffer length {}",
                dst.len()
            )));
        }
        let mut off = 0usize;
        for page in &self.full_pages {
            let end = off + page.len();
            dst[off..end].copy_from_slice(page);
            off = end;
        }
        if !self.tail.is_empty() {
            let end = off + self.tail.len();
            dst[off..end].copy_from_slice(&self.tail);
        }
        Ok(())
    }

    /// Copy the first `rows` compressed rows into `dst` (supporting exact
    /// partial-prefix / truncated restores).
    pub fn copy_prefix_rows_into(
        &self,
        dst: &mut [u8],
        rows: usize,
        label: &str,
    ) -> Result<()> {
        if rows > self.num_rows {
            return Err(EngineError::Backend(format!(
                "prefix snapshot {label} requested {rows} rows > stored {}",
                self.num_rows
            )));
        }
        let target_bytes = rows.saturating_mul(self.row_bytes);
        if target_bytes > dst.len() {
            return Err(EngineError::Backend(format!(
                "prefix snapshot {label} length {target_bytes} exceeds buffer length {}",
                dst.len()
            )));
        }
        let mut remaining = target_bytes;
        let mut off = 0usize;
        for page in &self.full_pages {
            if remaining == 0 {
                break;
            }
            let take = remaining.min(page.len());
            dst[off..off + take].copy_from_slice(&page[..take]);
            off += take;
            remaining -= take;
        }
        if remaining > 0 {
            let take = remaining.min(self.tail.len());
            dst[off..off + take].copy_from_slice(&self.tail[..take]);
        }
        Ok(())
    }

    /// Replace full pages within `shared_comp_rows` with `Arc::clone`s from
    /// `base` whenever they are already pointer-equal or byte-for-byte
    /// identical. Returns the number of pages shared after deduplication.
    pub fn deduplicate_against(
        &mut self,
        base: &PagedKvBuffer,
        shared_comp_rows: usize,
    ) -> usize {
        if self.row_bytes == 0 || self.row_bytes != base.row_bytes {
            return 0;
        }
        let valid_shared_rows = shared_comp_rows
            .min(self.num_rows)
            .min(base.num_rows);
        let max_pages = (valid_shared_rows / KV_PAGE_COMP_ROWS)
            .min(self.full_pages.len())
            .min(base.full_pages.len());
        let mut shared = 0usize;
        for idx in 0..max_pages {
            if Arc::ptr_eq(&self.full_pages[idx], &base.full_pages[idx]) {
                shared += 1;
            } else if self.full_pages[idx].as_ref() == base.full_pages[idx].as_ref() {
                self.full_pages[idx] = Arc::clone(&base.full_pages[idx]);
                shared += 1;
            }
        }
        shared
    }

    /// Private (non-shared-page) heap bytes owned exclusively by this buffer.
    pub fn private_byte_size(&self) -> usize {
        self.full_pages.len() * std::mem::size_of::<KvPage>() + self.tail.len()
    }

    /// Total payload bytes across all full shared pages.
    pub fn shared_pages_byte_size(&self) -> usize {
        self.full_pages.iter().map(|page| page.len()).sum()
    }

    /// Total logical heap bytes (`private_byte_size + shared_pages_byte_size`).
    pub fn byte_size(&self) -> usize {
        self.private_byte_size() + self.shared_pages_byte_size()
    }
}

/// Host-memory snapshot of one layer's KV state.
#[derive(Debug, Clone)]
pub struct LayerKvSnapshot {
    pub offset: usize,
    pub local_len: usize,
    pub comp_len: usize,
    pub pending_len: usize,
    pub comp_ratio: usize,
    pub local_kv: Vec<u8>,
    pub comp_kv: Option<PagedKvBuffer>,
    pub index_k: Option<PagedKvBuffer>,
    pub pending_kv: Option<Vec<u8>>,
    pub pending_gate: Option<Vec<u8>>,
}

/// Raw byte slices needed to build a [`LayerKvSnapshot`].
pub struct LayerKvCaptureParts<'a> {
    pub offset: usize,
    pub local_len: usize,
    pub comp_len: usize,
    pub pending_len: usize,
    pub head_dim: usize,
    pub max_comp: usize,
    pub local_kv: &'a [u8],
    pub comp_kv: Option<&'a [u8]>,
    pub index_k: Option<&'a [u8]>,
    pub pending_kv: Option<&'a [u8]>,
    pub pending_gate: Option<&'a [u8]>,
}

/// Compute the compressed-row stride dynamically from the allocated buffer.
///
/// This deliberately never hardcodes BF16 (`1024`) or packed FP4 (`288`) row
/// widths: both formats work bit-identically.
pub fn comp_row_bytes(buffer_len: usize, max_comp: usize) -> usize {
    if max_comp > 0 {
        buffer_len / max_comp
    } else {
        0
    }
}

fn infer_comp_ratio(parts: &LayerKvCaptureParts<'_>) -> usize {
    if parts.comp_kv.is_none() && parts.index_k.is_none() {
        return 0;
    }
    if parts.comp_len > 0 && parts.offset >= parts.pending_len {
        let covered = parts.offset - parts.pending_len;
        if covered > 0 && covered % parts.comp_len == 0 {
            return covered / parts.comp_len;
        }
    }
    if parts.pending_len > 0 {
        2
    } else {
        1
    }
}

fn copy_snapshot_bytes(dst: &mut [u8], src: &[u8], label: &str) -> Result<()> {
    if src.len() > dst.len() {
        return Err(EngineError::Backend(format!(
            "prefix snapshot {label} length {} exceeds buffer length {}",
            src.len(),
            dst.len()
        )));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

fn restore_arc_buffer(
    device: &Device,
    target: &mut Arc<Buffer>,
    src: &[u8],
    label: &str,
) -> Result<()> {
    if let Some(buf) = Arc::get_mut(target) {
        return copy_snapshot_bytes(buf.as_bytes_mut(), src, label);
    }
    let len = target.len();
    if src.len() > len {
        return Err(EngineError::Backend(format!(
            "prefix snapshot {label} length {} exceeds buffer length {len}",
            src.len()
        )));
    }
    let mut buf = device.new_buffer(len)?;
    buf.as_bytes_mut()[..src.len()].copy_from_slice(src);
    *target = Arc::new(buf);
    Ok(())
}

fn restore_arc_paged_buffer(
    device: &Device,
    target: &mut Arc<Buffer>,
    src: &PagedKvBuffer,
    label: &str,
) -> Result<()> {
    if let Some(buf) = Arc::get_mut(target) {
        return src.copy_into(buf.as_bytes_mut(), label);
    }
    let len = target.len();
    if src.len() > len {
        return Err(EngineError::Backend(format!(
            "prefix snapshot {label} length {} exceeds buffer length {len}",
            src.len()
        )));
    }
    let mut buf = device.new_buffer(len)?;
    src.copy_into(buf.as_bytes_mut(), label)?;
    *target = Arc::new(buf);
    Ok(())
}

impl LayerKvSnapshot {
    /// Capture a snapshot from a live Metal layer cache.
    pub fn capture(cache: &LayerKvCache) -> Self {
        Self::capture_with_base(cache, None, 0)
    }

    /// Capture a snapshot from a live Metal layer cache, incrementally reusing
    /// immutable full prefix pages from `base` covering `shared_prefix_tokens`
    /// in O(1) time with zero bytes copied for unchanged pages.
    pub fn capture_with_base(
        cache: &LayerKvCache,
        base: Option<&LayerKvSnapshot>,
        shared_prefix_tokens: usize,
    ) -> Self {
        let comp_ratio = if cache.layout.is_kv_source {
            cache.layout.ratio
        } else {
            0
        };
        let shared_comp_rows = match base {
            Some(base_layer)
                if comp_ratio > 0 && base_layer.comp_ratio == comp_ratio =>
            {
                (shared_prefix_tokens / comp_ratio)
                    .min(base_layer.comp_len)
                    .min(cache.comp_len)
            }
            _ => 0,
        };
        Self::capture_parts_with_base_and_ratio(
            LayerKvCaptureParts {
                offset: cache.offset,
                local_len: cache.local_len,
                comp_len: cache.comp_len,
                pending_len: cache.pending_len,
                head_dim: cache.layout.head_dim,
                max_comp: cache.layout.max_comp,
                local_kv: cache.local_kv.as_bytes(),
                comp_kv: cache.comp_kv.as_ref().map(|b| b.as_bytes()),
                index_k: cache.index_k.as_ref().map(|b| b.as_bytes()),
                pending_kv: cache.pending_kv.as_ref().map(|b| b.as_bytes()),
                pending_gate: cache.pending_gate.as_ref().map(|b| b.as_bytes()),
            },
            base,
            shared_comp_rows,
            comp_ratio,
        )
    }

    /// Capture a snapshot from raw byte slices (also used by host-side tests).
    pub fn capture_parts(parts: LayerKvCaptureParts<'_>) -> Self {
        Self::capture_parts_with_base(parts, None, 0)
    }

    /// Alias for [`LayerKvSnapshot::capture_parts`].
    pub fn capture_from_parts(parts: LayerKvCaptureParts<'_>) -> Self {
        Self::capture_parts(parts)
    }

    /// Capture a snapshot from raw byte slices while reusing immutable full
    /// prefix pages from `base` within `shared_comp_rows` compressed rows.
    pub fn capture_parts_with_base(
        parts: LayerKvCaptureParts<'_>,
        base: Option<&LayerKvSnapshot>,
        shared_comp_rows: usize,
    ) -> Self {
        let comp_ratio = infer_comp_ratio(&parts);
        Self::capture_parts_with_base_and_ratio(
            parts,
            base,
            shared_comp_rows,
            comp_ratio,
        )
    }

    fn capture_parts_with_base_and_ratio(
        parts: LayerKvCaptureParts<'_>,
        base: Option<&LayerKvSnapshot>,
        shared_comp_rows: usize,
        comp_ratio: usize,
    ) -> Self {
        let local_row_bytes = parts.head_dim.saturating_mul(2);
        let local_used = parts
            .local_len
            .saturating_mul(local_row_bytes)
            .min(parts.local_kv.len());
        let valid_shared_rows = match base {
            Some(base_layer) => shared_comp_rows
                .min(base_layer.comp_len)
                .min(parts.comp_len),
            None => 0,
        };
        let comp_kv = parts.comp_kv.map(|bytes| {
            let row_bytes = comp_row_bytes(bytes.len(), parts.max_comp);
            PagedKvBuffer::capture_with_base(
                bytes,
                row_bytes,
                parts.comp_len,
                base.and_then(|b| b.comp_kv.as_ref()),
                valid_shared_rows,
            )
        });
        let index_k = parts.index_k.map(|bytes| {
            let row_bytes = comp_row_bytes(bytes.len(), parts.max_comp);
            PagedKvBuffer::capture_with_base(
                bytes,
                row_bytes,
                parts.comp_len,
                base.and_then(|b| b.index_k.as_ref()),
                valid_shared_rows,
            )
        });
        let (pending_kv, pending_gate) = if parts.pending_len > 0 {
            (
                parts.pending_kv.map(|bytes| bytes.to_vec()),
                parts.pending_gate.map(|bytes| bytes.to_vec()),
            )
        } else {
            (None, None)
        };
        Self {
            offset: parts.offset,
            local_len: parts.local_len,
            comp_len: parts.comp_len,
            pending_len: parts.pending_len,
            comp_ratio,
            local_kv: parts.local_kv[..local_used].to_vec(),
            comp_kv,
            index_k,
            pending_kv,
            pending_gate,
        }
    }

    /// Number of compressed rows completely contained within `prefix_tokens`.
    pub fn comp_rows_for_prefix(&self, prefix_tokens: usize) -> usize {
        if self.comp_ratio > 0 {
            (prefix_tokens / self.comp_ratio).min(self.comp_len)
        } else {
            0
        }
    }

    /// Restore this snapshot into a freshly-created layer cache.
    pub fn restore(&self, device: &Device, cache: &mut LayerKvCache) -> Result<()> {
        restore_arc_buffer(device, &mut cache.local_kv, &self.local_kv, "local_kv")?;
        match (&mut cache.comp_kv, &self.comp_kv) {
            (Some(target), Some(src)) => {
                restore_arc_paged_buffer(device, target, src, "comp_kv")?;
            }
            (Some(_), None) => {
                if self.comp_len > 0 {
                    return Err(EngineError::Backend(
                        "prefix snapshot missing comp_kv bytes".to_string(),
                    ));
                }
            }
            (None, Some(_)) => {
                return Err(EngineError::Backend(
                    "prefix snapshot has comp_kv for a cache without one".to_string(),
                ));
            }
            (None, None) => {}
        }
        match (&mut cache.index_k, &self.index_k) {
            (Some(target), Some(src)) => {
                restore_arc_paged_buffer(device, target, src, "index_k")?;
            }
            (Some(_), None) => {
                if self.comp_len > 0 {
                    return Err(EngineError::Backend(
                        "prefix snapshot missing index_k bytes".to_string(),
                    ));
                }
            }
            (None, Some(_)) => {
                return Err(EngineError::Backend(
                    "prefix snapshot has index_k for a cache without one".to_string(),
                ));
            }
            (None, None) => {}
        }
        if self.pending_len > 0 {
            match (cache.pending_kv.as_mut(), self.pending_kv.as_ref()) {
                (Some(target), Some(src)) => {
                    copy_snapshot_bytes(target.as_bytes_mut(), src, "pending_kv")?;
                }
                (None, None) => {}
                _ => {
                    return Err(EngineError::Backend(
                        "prefix snapshot pending_kv mismatch".to_string(),
                    ));
                }
            }
            match (cache.pending_gate.as_mut(), self.pending_gate.as_ref()) {
                (Some(target), Some(src)) => {
                    copy_snapshot_bytes(target.as_bytes_mut(), src, "pending_gate")?;
                }
                (None, None) => {}
                _ => {
                    return Err(EngineError::Backend(
                        "prefix snapshot pending_gate mismatch".to_string(),
                    ));
                }
            }
        } else {
            if let Some(target) = cache.pending_kv.as_mut() {
                target.as_bytes_mut().fill(0);
            }
            if let Some(target) = cache.pending_gate.as_mut() {
                target.as_bytes_mut().fill(0);
            }
        }
        cache.offset = self.offset;
        cache.local_len = self.local_len;
        cache.comp_len = self.comp_len;
        cache.pending_len = self.pending_len;
        cache.verify_raw_len = 0;
        Ok(())
    }

    /// Alias for [`LayerKvSnapshot::restore`].
    pub fn restore_into(&self, device: &Device, cache: &mut LayerKvCache) -> Result<()> {
        self.restore(device, cache)
    }

    /// Visit every non-empty shared full page held by this layer snapshot.
    pub fn for_each_shared_page(&self, mut f: impl FnMut(&KvPage)) {
        if let Some(buf) = &self.comp_kv {
            for page in &buf.full_pages {
                if !page.is_empty() {
                    f(page);
                }
            }
        }
        if let Some(buf) = &self.index_k {
            for page in &buf.full_pages {
                if !page.is_empty() {
                    f(page);
                }
            }
        }
    }

    /// Private (non-shared-page) heap bytes owned exclusively by this layer.
    pub fn private_byte_size(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>();
        bytes += self.local_kv.len();
        if let Some(buf) = &self.comp_kv {
            bytes += buf.private_byte_size();
        }
        if let Some(buf) = &self.index_k {
            bytes += buf.private_byte_size();
        }
        if let Some(v) = &self.pending_kv {
            bytes += v.len();
        }
        if let Some(v) = &self.pending_gate {
            bytes += v.len();
        }
        bytes
    }

    /// Logical heap bytes represented by this snapshot (including shared page
    /// payloads).
    pub fn byte_size(&self) -> usize {
        let mut bytes = self.private_byte_size();
        if let Some(buf) = &self.comp_kv {
            bytes += buf.shared_pages_byte_size();
        }
        if let Some(buf) = &self.index_k {
            bytes += buf.shared_pages_byte_size();
        }
        bytes
    }
}

/// Host-memory snapshot of the DSpark sliding-window context cache.
#[derive(Debug, Clone)]
pub struct DSparkCacheSnapshot {
    pub offset: usize,
    pub ctx_len: usize,
    pub kv_window: [Vec<u8>; 3],
}

impl DSparkCacheSnapshot {
    /// Capture the three-stage DSpark context cache.
    pub fn capture(cache: &DSparkCache, head_dim: usize) -> Self {
        let used_bytes = cache.ctx_len.saturating_mul(head_dim.saturating_mul(2));
        let capture_stage = |buf: &Buffer| -> Vec<u8> {
            let bytes = buf.as_bytes();
            let used = used_bytes.min(bytes.len());
            bytes[..used].to_vec()
        };
        Self {
            offset: cache.offset,
            ctx_len: cache.ctx_len,
            kv_window: [
                capture_stage(&cache.kv_window[0]),
                capture_stage(&cache.kv_window[1]),
                capture_stage(&cache.kv_window[2]),
            ],
        }
    }

    /// Restore this snapshot into a freshly-created DSpark cache.
    pub fn restore(&self, cache: &mut DSparkCache) -> Result<()> {
        for (stage, src) in self.kv_window.iter().enumerate() {
            let dst = cache.kv_window[stage].as_bytes_mut();
            copy_snapshot_bytes(dst, src, "dspark_kv_window")?;
        }
        cache.offset = self.offset;
        cache.ctx_len = self.ctx_len;
        Ok(())
    }

    /// Heap bytes owned by this snapshot.
    pub fn byte_size(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>();
        for stage in &self.kv_window {
            bytes += stage.len();
        }
        bytes
    }
}

/// Complete host-memory snapshot for a cached token prefix.
#[derive(Debug, Clone)]
pub struct PrefixKvSnapshot {
    pub tokens: Vec<u32>,
    pub layers: Vec<LayerKvSnapshot>,
    pub engram_history: Vec<i64>,
    pub token_history: Vec<u32>,
    pub dspark_cache: Option<DSparkCacheSnapshot>,
}

impl PrefixKvSnapshot {
    /// Visit every non-empty shared full page held by this snapshot.
    pub fn for_each_shared_page(&self, mut f: impl FnMut(&KvPage)) {
        for layer in &self.layers {
            layer.for_each_shared_page(&mut f);
        }
    }

    /// Private (non-shared-page) heap bytes owned exclusively by this snapshot.
    pub fn private_byte_size(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>();
        bytes += self.tokens.len() * std::mem::size_of::<u32>();
        bytes += self
            .layers
            .iter()
            .map(LayerKvSnapshot::private_byte_size)
            .sum::<usize>();
        bytes += self.engram_history.len() * std::mem::size_of::<i64>();
        bytes += self.token_history.len() * std::mem::size_of::<u32>();
        if let Some(dspark) = &self.dspark_cache {
            bytes += dspark.byte_size();
        }
        bytes
    }

    /// Logical heap bytes represented by this snapshot (including full pages).
    pub fn byte_size(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>();
        bytes += self.tokens.len() * std::mem::size_of::<u32>();
        bytes += self
            .layers
            .iter()
            .map(LayerKvSnapshot::byte_size)
            .sum::<usize>();
        bytes += self.engram_history.len() * std::mem::size_of::<i64>();
        bytes += self.token_history.len() * std::mem::size_of::<u32>();
        if let Some(dspark) = &self.dspark_cache {
            bytes += dspark.byte_size();
        }
        bytes
    }

    /// Deduplicated standalone byte footprint of this snapshot (private bytes
    /// plus each unique shared page payload counted once).
    pub fn deduplicated_byte_size(&self) -> usize {
        let mut bytes = self.private_byte_size();
        let mut seen = HashSet::new();
        self.for_each_shared_page(|page| {
            if seen.insert(page_key(page)) {
                bytes = bytes.saturating_add(page.len());
            }
        });
        bytes
    }
}

fn fnv_update(mut hash: u64, token: u32) -> u64 {
    for byte in token.to_le_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn finalize_hash(hash: u64, len: usize) -> u64 {
    hash ^ (len as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_mul(FNV_PRIME)
}

/// Deterministic 64-bit chained hash over a token sequence.
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &token in tokens {
        hash = fnv_update(hash, token);
    }
    finalize_hash(hash, tokens.len())
}

/// Round `len` down to a [`PREFIX_BLOCK_TOKENS`] boundary.
pub fn block_aligned_len(len: usize) -> usize {
    (len / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS
}

/// Parse `BF_PREFIX_CACHE_MB` (or an explicit value) into MiB.
pub fn budget_mb_from_env_value(value: Option<&str>) -> usize {
    match value {
        Some(raw) => raw.trim().parse::<usize>().unwrap_or(DEFAULT_PREFIX_CACHE_MB),
        None => DEFAULT_PREFIX_CACHE_MB,
    }
}

/// Resolve the prefix-cache budget in bytes from `BF_PREFIX_CACHE_MB`.
pub fn prefix_cache_budget_bytes_from_env() -> usize {
    let raw = std::env::var("BF_PREFIX_CACHE_MB").ok();
    budget_mb_from_env_value(raw.as_deref()).saturating_mul(MIB)
}

/// Canonical image-span view covering the token prefix `[0, len)`.
///
/// Spans entirely after the cached prefix are ignored, and a span straddling
/// the boundary is clipped to the cached prefix length while keeping its
/// content hash. This lets two prefixes with identical token IDs but different
/// image bytes remain distinct in the KV cache.
pub fn image_spans_for_prefix(image_spans: &[ImageSpan], len: usize) -> Vec<ImageSpan> {
    image_spans
        .iter()
        .filter(|span| span.start_token < len && !span.is_empty())
        .map(|span| {
            ImageSpan::new(
                span.start_token,
                span.end_token.min(len),
                span.content_hash,
            )
        })
        .collect()
}

/// Longest token prefix over which `(tokens_a, spans_a)` and `(tokens_b,
/// spans_b)` have identical tokens AND identical non-split image spans.
///
/// Any differing image span (different content hash, bounds, or presence)
/// truncates the safe shared prefix to the earliest differing `start_token` so
/// pages at or after a mismatched image are never shared.
pub fn common_safe_prefix_len(
    tokens_a: &[u32],
    spans_a: &[ImageSpan],
    tokens_b: &[u32],
    spans_b: &[ImageSpan],
) -> usize {
    let mut lcp = tokens_a
        .iter()
        .zip(tokens_b.iter())
        .take_while(|(a, b)| a == b)
        .count();
    if lcp == 0 || (spans_a.is_empty() && spans_b.is_empty()) {
        return lcp;
    }

    let collect_sorted = |spans: &[ImageSpan], limit: usize| -> Vec<ImageSpan> {
        let mut out: Vec<ImageSpan> = spans
            .iter()
            .copied()
            .filter(|span| !span.is_empty() && span.start_token < limit)
            .collect();
        out.sort_unstable_by_key(|s| (s.start_token, s.end_token, s.content_hash));
        out
    };
    let a = collect_sorted(spans_a, lcp);
    let b = collect_sorted(spans_b, lcp);

    let max_len = a.len().max(b.len());
    for idx in 0..max_len {
        match (a.get(idx), b.get(idx)) {
            (Some(sa), Some(sb)) if sa == sb => {
                if sa.end_token > lcp {
                    lcp = lcp.min(sa.start_token);
                    break;
                }
            }
            (Some(sa), Some(sb)) => {
                lcp = lcp.min(sa.start_token.min(sb.start_token));
                break;
            }
            (Some(sa), None) => {
                lcp = lcp.min(sa.start_token);
                break;
            }
            (None, Some(sb)) => {
                lcp = lcp.min(sb.start_token);
                break;
            }
            (None, None) => break,
        }
    }
    lcp
}

struct PrefixKvEntry {
    id: u64,
    snapshot: Arc<PrefixKvSnapshot>,
    hash: u64,
    image_spans: Vec<ImageSpan>,
    private_bytes: usize,
    last_used: u64,
}

/// Bounded-RAM LRU store of paged prefix KV snapshots with deduplicated
/// shared-page memory accounting.
pub struct PrefixKvStore {
    entries: Vec<PrefixKvEntry>,
    /// Deduplicated shared full-page accounting: `page_key -> (refcount, bytes)`.
    shared_pages: HashMap<usize, (usize, usize)>,
    max_bytes: usize,
    private_bytes: usize,
    shared_page_bytes: usize,
    total_bytes: usize,
    next_id: u64,
    tick: u64,
    hits: u64,
    misses: u64,
    saved_tokens: u64,
}

impl Default for PrefixKvStore {
    fn default() -> Self {
        Self::with_budget_mb(DEFAULT_PREFIX_CACHE_MB)
    }
}

impl PrefixKvStore {
    /// Create a store with the given byte budget.
    pub fn with_budget_bytes(max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            shared_pages: HashMap::new(),
            max_bytes,
            private_bytes: 0,
            shared_page_bytes: 0,
            total_bytes: 0,
            next_id: 1,
            tick: 0,
            hits: 0,
            misses: 0,
            saved_tokens: 0,
        }
    }

    /// Create a store with the given MiB budget.
    pub fn with_budget_mb(mb: usize) -> Self {
        Self::with_budget_bytes(mb.saturating_mul(MIB))
    }

    /// Create a store configured from `BF_PREFIX_CACHE_MB` (default 1024 MiB).
    pub fn from_env() -> Self {
        Self::with_budget_bytes(prefix_cache_budget_bytes_from_env())
    }

    /// Configured byte budget.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// True when caching is disabled (`BF_PREFIX_CACHE_MB=0`).
    pub fn is_disabled(&self) -> bool {
        self.max_bytes == 0
    }

    /// Number of cached snapshots.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no snapshots are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Current deduplicated heap bytes used by cached snapshots.
    ///
    /// Full prefix pages shared across multiple snapshots are counted once.
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of unique full pages currently tracked in the store.
    pub fn shared_page_count(&self) -> usize {
        self.shared_pages.len()
    }

    /// Deduplicated payload bytes across all tracked full pages.
    pub fn shared_page_bytes(&self) -> usize {
        self.shared_page_bytes
    }

    /// Sum of private (non-shared-page) bytes across all cached snapshots.
    pub fn private_bytes(&self) -> usize {
        self.private_bytes
    }

    /// Undeduplicated logical bytes across all cached snapshots.
    pub fn logical_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.snapshot.byte_size())
            .sum()
    }

    /// Snapshot current statistics.
    pub fn stats(&self) -> PrefixKvStats {
        PrefixKvStats {
            hits: self.hits,
            misses: self.misses,
            entries: self.entries.len(),
            bytes: self.total_bytes,
            saved_tokens: self.saved_tokens,
        }
    }

    /// Drop all cached snapshots and reset byte accounting.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.shared_pages.clear();
        self.private_bytes = 0;
        self.shared_page_bytes = 0;
        self.total_bytes = 0;
    }

    /// Drop all cached snapshots, reset byte accounting, and return the
    /// evicted snapshot IDs.
    pub fn clear_tracked(&mut self) -> Vec<u64> {
        let evicted: Vec<u64> = self.entries.iter().map(|entry| entry.id).collect();
        self.clear();
        evicted
    }

    fn lru_entry_index(&self) -> usize {
        let mut evict_idx = 0usize;
        let mut evict_tick = u64::MAX;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.last_used < evict_tick {
                evict_tick = entry.last_used;
                evict_idx = idx;
            }
        }
        evict_idx
    }

    fn remove_entry(&mut self, idx: usize) -> u64 {
        let removed = self.entries.remove(idx);
        let removed_id = removed.id;
        self.private_bytes = self.private_bytes.saturating_sub(removed.private_bytes);
        removed.snapshot.for_each_shared_page(|page| {
            let key = page_key(page);
            if let Some((refcount, page_bytes)) = self.shared_pages.get_mut(&key) {
                *refcount = refcount.saturating_sub(1);
                if *refcount == 0 {
                    let bytes = *page_bytes;
                    self.shared_pages.remove(&key);
                    self.shared_page_bytes =
                        self.shared_page_bytes.saturating_sub(bytes);
                }
            }
        });
        self.total_bytes = self.private_bytes.saturating_add(self.shared_page_bytes);
        removed_id
    }

    /// Evict the least-recently-used entry, returning `true` if one was removed.
    pub fn evict_lru(&mut self) -> bool {
        if self.entries.is_empty() {
            return false;
        }
        let evict_idx = self.lru_entry_index();
        let _ = self.remove_entry(evict_idx);
        true
    }

    fn incremental_bytes_for(&self, snapshot: &PrefixKvSnapshot) -> usize {
        let mut added = snapshot.private_byte_size();
        let mut newly_seen = HashSet::new();
        snapshot.for_each_shared_page(|page| {
            let key = page_key(page);
            if !self.shared_pages.contains_key(&key) && newly_seen.insert(key) {
                added = added.saturating_add(page.len());
            }
        });
        added
    }

    fn deduplicate_snapshot(
        &self,
        snapshot: &mut PrefixKvSnapshot,
        canonical_spans: &[ImageSpan],
    ) {
        let Some(first_tok) = snapshot.tokens.first().copied() else {
            return;
        };
        let mut best_idx = None;
        let mut best_common = 0usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.snapshot.layers.len() != snapshot.layers.len() {
                continue;
            }
            if entry.snapshot.tokens.first().copied() != Some(first_tok) {
                continue;
            }
            let common = common_safe_prefix_len(
                &entry.snapshot.tokens,
                &entry.image_spans,
                &snapshot.tokens,
                canonical_spans,
            );
            if common > best_common {
                best_common = common;
                best_idx = Some(idx);
            }
        }
        let Some(idx) = best_idx else {
            return;
        };
        if best_common == 0 {
            return;
        }
        let base = &self.entries[idx].snapshot;
        for (new_layer, base_layer) in
            snapshot.layers.iter_mut().zip(base.layers.iter())
        {
            if new_layer.comp_ratio == 0 || new_layer.comp_ratio != base_layer.comp_ratio {
                continue;
            }
            let shared_comp_rows = new_layer
                .comp_rows_for_prefix(best_common)
                .min(base_layer.comp_rows_for_prefix(best_common));
            if shared_comp_rows < KV_PAGE_COMP_ROWS {
                continue;
            }
            if let (Some(new_buf), Some(base_buf)) =
                (new_layer.comp_kv.as_mut(), base_layer.comp_kv.as_ref())
            {
                new_buf.deduplicate_against(base_buf, shared_comp_rows);
            }
            if let (Some(new_buf), Some(base_buf)) =
                (new_layer.index_k.as_mut(), base_layer.index_k.as_ref())
            {
                new_buf.deduplicate_against(base_buf, shared_comp_rows);
            }
        }
    }

    /// Insert a snapshot, replacing an identical token sequence and evicting
    /// least-recently-used entries until it fits the budget.
    pub fn insert(&mut self, snapshot: PrefixKvSnapshot) -> bool {
        self.insert_with_image_spans(snapshot, &[])
    }

    /// Insert a snapshot keyed by its token sequence and overlapping image
    /// content spans.
    pub fn insert_with_image_spans(
        &mut self,
        snapshot: PrefixKvSnapshot,
        image_spans: &[ImageSpan],
    ) -> bool {
        self.insert_with_image_spans_arc(snapshot, image_spans)
            .is_some()
    }

    /// Insert a snapshot keyed by its token sequence and overlapping image
    /// content spans, returning the stored `Arc<PrefixKvSnapshot>` handle on
    /// success so callers can reuse its full pages in O(1) on subsequent turns.
    pub fn insert_with_image_spans_arc(
        &mut self,
        snapshot: PrefixKvSnapshot,
        image_spans: &[ImageSpan],
    ) -> Option<Arc<PrefixKvSnapshot>> {
        self.insert_with_image_spans_tracked(snapshot, image_spans)
            .map(|(_, arc, _)| arc)
    }

    /// Insert a snapshot keyed by its token sequence and overlapping image
    /// content spans, returning `(snapshot_id, arc, evicted_snapshot_ids)` on
    /// success so distributed ranks can mirror snapshot lifecycle in lockstep.
    pub fn insert_with_image_spans_tracked(
        &mut self,
        mut snapshot: PrefixKvSnapshot,
        image_spans: &[ImageSpan],
    ) -> Option<(u64, Arc<PrefixKvSnapshot>, Vec<u64>)> {
        if self.max_bytes == 0 || snapshot.tokens.is_empty() {
            return None;
        }
        let image_spans =
            image_spans_for_prefix(image_spans, snapshot.tokens.len());
        self.deduplicate_snapshot(&mut snapshot, &image_spans);

        let standalone_bytes = snapshot.deduplicated_byte_size();
        if standalone_bytes > self.max_bytes {
            return None;
        }

        let mut evicted_ids = Vec::new();
        let hash = hash_tokens(&snapshot.tokens);
        if let Some(pos) = self.entries.iter().position(|entry| {
            entry.hash == hash
                && entry.snapshot.tokens == snapshot.tokens
                && entry.image_spans == image_spans
        }) {
            evicted_ids.push(self.remove_entry(pos));
        }

        while self
            .total_bytes
            .saturating_add(self.incremental_bytes_for(&snapshot))
            > self.max_bytes
            && !self.entries.is_empty()
        {
            let evict_idx = self.lru_entry_index();
            evicted_ids.push(self.remove_entry(evict_idx));
        }

        let private_bytes = snapshot.private_byte_size();
        self.private_bytes = self.private_bytes.saturating_add(private_bytes);
        snapshot.for_each_shared_page(|page| {
            let key = page_key(page);
            let entry = self.shared_pages.entry(key).or_insert_with(|| {
                self.shared_page_bytes =
                    self.shared_page_bytes.saturating_add(page.len());
                (0, page.len())
            });
            entry.0 = entry.0.saturating_add(1);
        });
        self.total_bytes = self.private_bytes.saturating_add(self.shared_page_bytes);

        self.tick = self.tick.wrapping_add(1);
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let arc = Arc::new(snapshot);
        self.entries.push(PrefixKvEntry {
            id,
            snapshot: Arc::clone(&arc),
            hash,
            image_spans,
            private_bytes,
            last_used: self.tick,
        });
        Some((id, arc, evicted_ids))
    }

    /// Find the longest cached token prefix strictly shorter than
    /// `prompt_tokens` (always leaving at least one uncached suffix token).
    ///
    /// Returns `(matched_tokens, entry_index)` and updates LRU/statistics.
    pub fn lookup(&mut self, prompt_tokens: &[u32]) -> Option<(usize, usize)> {
        self.lookup_with_image_spans(prompt_tokens, &[])
    }

    /// Alias for [`PrefixKvStore::lookup`].
    pub fn lookup_longest(&mut self, prompt_tokens: &[u32]) -> Option<(usize, usize)> {
        self.lookup(prompt_tokens)
    }

    /// Image-aware variant of [`PrefixKvStore::lookup`].
    ///
    /// A candidate snapshot is only eligible when (a) its cached boundary does
    /// not split an image span in the incoming prompt, and (b) every image span
    /// overlapping the cached token prefix has the exact same bounds and
    /// content hash. This prevents restoring KV state computed for a different
    /// image whose placeholder tokens and grid geometry happen to be identical.
    pub fn lookup_with_image_spans(
        &mut self,
        prompt_tokens: &[u32],
        image_spans: &[ImageSpan],
    ) -> Option<(usize, usize)> {
        if self.max_bytes == 0 {
            return None;
        }
        if prompt_tokens.len() <= 1 || self.entries.is_empty() {
            self.misses += 1;
            return None;
        }
        let max_len = prompt_tokens.len() - 1;
        let mut max_candidate = 0usize;
        for entry in &self.entries {
            let len = entry.snapshot.tokens.len();
            if len <= max_len && len > max_candidate {
                max_candidate = len;
            }
        }
        if max_candidate == 0 {
            self.misses += 1;
            return None;
        }
        let mut hashes = Vec::with_capacity(max_candidate + 1);
        let mut raw_hash = FNV_OFFSET_BASIS;
        hashes.push(finalize_hash(raw_hash, 0));
        for (idx, &token) in prompt_tokens[..max_candidate].iter().enumerate() {
            raw_hash = fnv_update(raw_hash, token);
            hashes.push(finalize_hash(raw_hash, idx + 1));
        }
        let mut best_len = 0usize;
        let mut best_idx = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let len = entry.snapshot.tokens.len();
            if len <= max_len
                && len > best_len
                && hashes[len] == entry.hash
                && prompt_tokens[..len] == entry.snapshot.tokens[..]
                && !image_spans.iter().any(|span| span.splits_at(len))
                && image_spans_for_prefix(image_spans, len) == entry.image_spans
            {
                best_len = len;
                best_idx = Some(idx);
            }
        }
        let Some(idx) = best_idx else {
            self.misses += 1;
            return None;
        };
        self.tick = self.tick.wrapping_add(1);
        self.entries[idx].last_used = self.tick;
        self.hits += 1;
        self.saved_tokens = self.saved_tokens.saturating_add(best_len as u64);
        Some((best_len, idx))
    }

    /// Borrow the snapshot at `index` returned by [`Self::lookup`].
    pub fn snapshot(&self, index: usize) -> Option<&PrefixKvSnapshot> {
        self.entries.get(index).map(|entry| entry.snapshot.as_ref())
    }

    /// Clone a lightweight `Arc` handle to the snapshot at `index` returned by
    /// [`Self::lookup`].
    pub fn snapshot_arc(&self, index: usize) -> Option<Arc<PrefixKvSnapshot>> {
        self.entries.get(index).map(|entry| Arc::clone(&entry.snapshot))
    }

    /// Stable monotonic snapshot ID for the entry at `index`.
    pub fn entry_id(&self, index: usize) -> Option<u64> {
        self.entries.get(index).map(|entry| entry.id)
    }

    /// Canonical image spans stored alongside the snapshot at `index`.
    pub fn entry_image_spans(&self, index: usize) -> Option<&[ImageSpan]> {
        self.entries
            .get(index)
            .map(|entry| entry.image_spans.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use bf_cache::ImageSpan;

    use super::{
        DEFAULT_PREFIX_CACHE_MB, DSparkCacheSnapshot, KV_PAGE_COMP_ROWS,
        LayerKvCaptureParts, LayerKvSnapshot, PREFIX_BLOCK_TOKENS, PagedKvBuffer,
        PrefixKvSnapshot, PrefixKvStore, block_aligned_len,
        budget_mb_from_env_value, common_safe_prefix_len, comp_row_bytes,
        hash_tokens,
    };

    fn make_layer(payload_len: usize) -> LayerKvSnapshot {
        LayerKvSnapshot {
            offset: 0,
            local_len: 1,
            comp_len: 0,
            pending_len: 0,
            comp_ratio: 0,
            local_kv: vec![7u8; payload_len],
            comp_kv: None,
            index_k: None,
            pending_kv: None,
            pending_gate: None,
        }
    }

    fn make_snapshot(tokens: &[u32], payload_len: usize) -> PrefixKvSnapshot {
        PrefixKvSnapshot {
            tokens: tokens.to_vec(),
            layers: vec![make_layer(payload_len)],
            engram_history: vec![-1, 0],
            token_history: tokens.to_vec(),
            dspark_cache: None,
        }
    }

    fn deterministic_bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(seed as usize * 13 + 11)) % 251) as u8)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn make_paged_layer_snapshot(
        tokens_len: usize,
        ratio: usize,
        max_comp: usize,
        comp_row_width: usize,
        index_row_width: usize,
        head_dim: usize,
        comp_buf: &[u8],
        index_buf: &[u8],
        base: Option<&LayerKvSnapshot>,
        shared_comp_rows: usize,
    ) -> LayerKvSnapshot {
        let comp_len = tokens_len / ratio;
        let pending_len = if ratio > 1 { tokens_len % ratio } else { 0 };
        let local_len = tokens_len.min(16);
        let local_buf = deterministic_bytes(local_len * head_dim * 2, (tokens_len & 0xFF) as u8);
        let pending_kv = deterministic_bytes(head_dim * 2, 0x31);
        let pending_gate = deterministic_bytes(head_dim * 2, 0x73);
        assert_eq!(comp_buf.len(), max_comp * comp_row_width);
        assert_eq!(index_buf.len(), max_comp * index_row_width);
        LayerKvSnapshot::capture_parts_with_base(
            LayerKvCaptureParts {
                offset: tokens_len,
                local_len,
                comp_len,
                pending_len,
                head_dim,
                max_comp,
                local_kv: &local_buf,
                comp_kv: Some(comp_buf),
                index_k: Some(index_buf),
                pending_kv: if pending_len > 0 { Some(&pending_kv) } else { None },
                pending_gate: if pending_len > 0 { Some(&pending_gate) } else { None },
            },
            base,
            shared_comp_rows,
        )
    }

    #[test]
    fn longest_prefix_lookup_prefers_longest_exact_match() {
        let mut store = PrefixKvStore::with_budget_bytes(64 * 1024 * 1024);
        let short = vec![1u32, 2];
        let long = vec![1u32, 2, 3, 4, 5];
        assert!(store.insert(make_snapshot(&short, 16)));
        assert!(store.insert(make_snapshot(&long, 16)));

        let (matched, idx) = store
            .lookup(&[1, 2, 3, 4, 5, 6, 7])
            .expect("longest prefix should match");
        assert_eq!(matched, 5);
        assert_eq!(store.snapshot(idx).unwrap().tokens, long);

        // A shorter prompt matches the longest cached prefix that leaves a
        // suffix token.
        let (matched, _) = store
            .lookup(&[1, 2, 3])
            .expect("shorter prefix match");
        assert_eq!(matched, 2);
        assert_eq!(store.stats().hits, 2);
        assert_eq!(store.stats().saved_tokens, 7);

        // A prompt equal to the shortest cached snapshot must leave one suffix
        // token, so no cached prefix is short enough.
        assert!(store.lookup(&short).is_none());
        assert_eq!(store.stats().misses, 1);

        // No cached prefix at all.
        assert!(store.lookup(&[9, 9, 9, 9]).is_none());
        assert_eq!(store.stats().misses, 2);
    }

    #[test]
    fn exact_token_check_rejects_false_hash_matches() {
        let mut store = PrefixKvStore::with_budget_bytes(64 * 1024 * 1024);
        let prompt = vec![1u32, 2, 3, 4, 5];
        assert!(store.insert(make_snapshot(&[9, 9, 9, 9], 16)));
        // Force a colliding hash so lookup hashes match prompt[..4], but the
        // stored tokens differ and exact verification must reject them.
        store.entries[0].hash = hash_tokens(&prompt[..4]);
        assert!(store.lookup(&prompt).is_none());
        assert_eq!(store.stats().hits, 0);
        assert_eq!(store.stats().misses, 1);

        // Same length, different tokens never match even without collision.
        assert!(store.insert(make_snapshot(&[1, 2, 3, 4], 16)));
        assert!(store.lookup(&[1, 2, 3, 9, 5]).is_none());
        assert!(store.lookup(&[1, 2, 3, 4, 5]).is_some());
    }

    #[test]
    fn image_spans_key_prefix_snapshots_and_block_splits() {
        let mut store = PrefixKvStore::with_budget_bytes(64 * 1024 * 1024);
        let snapshot = make_snapshot(&[1, 2, 3, 4], 16);
        let span_a = ImageSpan::new(1, 4, 0xAAAA);
        assert!(store.insert_with_image_spans(snapshot.clone(), &[span_a]));

        // Same tokens + same image content restores.
        assert_eq!(
            store
                .lookup_with_image_spans(&[1, 2, 3, 4, 5], &[span_a])
                .unwrap()
                .0,
            4
        );

        // Same placeholder tokens/grid but different image bytes must miss.
        let span_b = ImageSpan::new(1, 4, 0xBBBB);
        assert!(
            store
                .lookup_with_image_spans(&[1, 2, 3, 4, 5], &[span_b])
                .is_none()
        );
        assert!(store.insert_with_image_spans(
            make_snapshot(&[1, 2, 3, 4], 16),
            &[span_b]
        ));
        assert_eq!(store.len(), 2);
        assert!(
            store
                .lookup_with_image_spans(&[1, 2, 3, 4, 5], &[span_b])
                .is_some()
        );

        // A cached boundary that splits an image span is never restored.
        let split_span = ImageSpan::new(2, 6, 0xCCCC);
        assert!(store.insert_with_image_spans(
            make_snapshot(&[1, 2, 3, 4], 16),
            &[split_span]
        ));
        assert!(
            store
                .lookup_with_image_spans(&[1, 2, 3, 4, 5, 6], &[split_span])
                .is_none()
        );
    }

    #[test]
    fn lru_eviction_respects_memory_budget() {
        let probe = make_snapshot(&[10, 11, 12, 13], 256);
        let budget = probe.byte_size() * 2;
        let mut store = PrefixKvStore::with_budget_bytes(budget);
        assert!(store.insert(make_snapshot(&[1, 2, 3, 4], 256)));
        assert!(store.insert(make_snapshot(&[5, 6, 7, 8], 256)));
        assert_eq!(store.len(), 2);
        assert!(store.total_bytes() <= budget);

        // Refresh the first entry so the second is least-recently-used.
        assert_eq!(store.lookup(&[1, 2, 3, 4, 9]).unwrap().0, 4);
        assert!(store.insert(make_snapshot(&[9, 10, 11, 12], 256)));
        assert_eq!(store.len(), 2);
        assert!(store.total_bytes() <= budget);
        assert_eq!(store.lookup(&[1, 2, 3, 4, 9]).unwrap().0, 4);
        assert!(store.lookup(&[5, 6, 7, 8, 9]).is_none());
    }

    #[test]
    fn tracked_insert_assigns_monotonic_ids_and_reports_evictions() {
        let probe = make_snapshot(&[10, 11, 12, 13], 256);
        let budget = probe.byte_size() * 2;
        let mut store = PrefixKvStore::with_budget_bytes(budget);
        let (id1, _, ev1) = store
            .insert_with_image_spans_tracked(make_snapshot(&[1, 2, 3, 4], 256), &[])
            .unwrap();
        assert_eq!(id1, 1);
        assert!(ev1.is_empty());

        let (id2, _, ev2) = store
            .insert_with_image_spans_tracked(make_snapshot(&[5, 6, 7, 8], 256), &[])
            .unwrap();
        assert_eq!(id2, 2);
        assert!(ev2.is_empty());

        // Touch id1 so id2 becomes LRU.
        let (_, idx1) = store.lookup(&[1, 2, 3, 4, 9]).unwrap();
        assert_eq!(store.entry_id(idx1), Some(id1));

        // Inserting a third entry must evict id2 and report it.
        let (id3, _, ev3) = store
            .insert_with_image_spans_tracked(make_snapshot(&[9, 10, 11, 12], 256), &[])
            .unwrap();
        assert_eq!(id3, 3);
        assert_eq!(ev3, vec![id2]);

        // Replacing an identical token sequence reports the replaced id as evicted.
        let (id4, _, ev4) = store
            .insert_with_image_spans_tracked(make_snapshot(&[1, 2, 3, 4], 256), &[])
            .unwrap();
        assert_eq!(id4, 4);
        assert_eq!(ev4, vec![id1]);

        let cleared = store.clear_tracked();
        assert_eq!(cleared, vec![id3, id4]);
        assert!(store.is_empty());
    }

    #[test]
    fn budget_zero_disables_cache_and_env_parses() {
        let mut store = PrefixKvStore::with_budget_mb(0);
        assert!(store.is_disabled());
        assert!(!store.insert(make_snapshot(&[1, 2, 3, 4], 16)));
        assert!(store.lookup(&[1, 2, 3, 4, 5]).is_none());
        let stats = store.stats();
        assert_eq!(stats.entries, 0);
        assert_eq!(stats.bytes, 0);
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0);

        assert_eq!(budget_mb_from_env_value(Some("0")), 0);
        assert_eq!(budget_mb_from_env_value(None), DEFAULT_PREFIX_CACHE_MB);
        assert_eq!(budget_mb_from_env_value(Some("256")), 256);
        assert_eq!(
            budget_mb_from_env_value(Some("not-a-number")),
            DEFAULT_PREFIX_CACHE_MB
        );
        assert_eq!(block_aligned_len(129), 2 * PREFIX_BLOCK_TOKENS);
    }

    #[test]
    fn env_bf_prefix_cache_mb_zero_disables() {
        static ENV_LOCK: Mutex<()> = Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap();
        let old = std::env::var_os("BF_PREFIX_CACHE_MB");
        // SAFETY: serialized by ENV_LOCK; only this test mutates this variable.
        unsafe {
            std::env::set_var("BF_PREFIX_CACHE_MB", "0");
        }
        let store = PrefixKvStore::from_env();
        // SAFETY: serialized by ENV_LOCK; restore previous value.
        unsafe {
            match old {
                Some(value) => std::env::set_var("BF_PREFIX_CACHE_MB", value),
                None => std::env::remove_var("BF_PREFIX_CACHE_MB"),
            }
        }
        assert_eq!(store.max_bytes(), 0);
        assert!(store.is_disabled());
    }

    #[test]
    fn comp_row_bytes_is_dynamic_for_bf16_and_packed_fp4() {
        assert_eq!(comp_row_bytes(128 * 1024, 128), 1024);
        assert_eq!(comp_row_bytes(128 * 288, 128), 288);
        assert_eq!(comp_row_bytes(128 * 288, 0), 0);

        let max_comp = 128usize;
        let comp_len = 64usize;
        let head_dim = 512usize;
        let index_row_bytes = 256usize;

        for row_bytes in [1024usize, 288usize] {
            let mut comp_buf = vec![0u8; max_comp * row_bytes];
            for (idx, byte) in comp_buf.iter_mut().enumerate() {
                *byte = (idx % 251) as u8;
            }
            let mut index_buf = vec![0u8; max_comp * index_row_bytes];
            for (idx, byte) in index_buf.iter_mut().enumerate() {
                *byte = (idx % 241) as u8;
            }
            let local_buf = vec![0xABu8; 4 * head_dim * 2];
            let pending = vec![0xCDu8; head_dim * 2];

            let snapshot = LayerKvSnapshot::capture_parts(LayerKvCaptureParts {
                offset: 129,
                local_len: 4,
                comp_len,
                pending_len: 1,
                head_dim,
                max_comp,
                local_kv: &local_buf,
                comp_kv: Some(&comp_buf),
                index_k: Some(&index_buf),
                pending_kv: Some(&pending),
                pending_gate: Some(&pending),
            });

            assert_eq!(snapshot.local_kv.len(), 4 * head_dim * 2);
            assert_eq!(
                snapshot.comp_kv.as_ref().unwrap().len(),
                comp_len * row_bytes
            );
            assert_eq!(
                snapshot.comp_kv.as_ref().unwrap().to_vec(),
                comp_buf[..comp_len * row_bytes]
            );
            assert_eq!(
                snapshot.index_k.as_ref().unwrap().len(),
                comp_len * index_row_bytes
            );
            assert_eq!(
                snapshot.index_k.as_ref().unwrap().to_vec(),
                index_buf[..comp_len * index_row_bytes]
            );
            assert_eq!(snapshot.pending_kv.as_ref().unwrap().len(), head_dim * 2);
            assert_eq!(snapshot.offset, 129);
            assert_eq!(snapshot.comp_len, comp_len);
            assert_eq!(snapshot.pending_len, 1);
            assert_eq!(snapshot.comp_ratio, 2);
        }
    }

    #[test]
    fn packed_index_k_68b_row_snapshot_capture_truncates_and_restores() {
        // 128-dim packed FP4 gs32 E8M0 index keys are 68 B/row.
        let max_comp = 64usize;
        let comp_len = 17usize;
        let index_row_bytes = 68usize;
        let head_dim = 512usize;
        assert_eq!(comp_row_bytes(max_comp * index_row_bytes, max_comp), 68);

        let mut index_buf = vec![0u8; max_comp * index_row_bytes];
        for (idx, byte) in index_buf.iter_mut().enumerate() {
            *byte = ((idx * 37 + 11) % 251) as u8;
        }
        let local_buf = vec![0x5Au8; 4 * head_dim * 2];
        let comp_buf = vec![0xC3u8; max_comp * 288];

        let snapshot = LayerKvSnapshot::capture_parts(LayerKvCaptureParts {
            offset: 129,
            local_len: 4,
            comp_len,
            pending_len: 0,
            head_dim,
            max_comp,
            local_kv: &local_buf,
            comp_kv: Some(&comp_buf),
            index_k: Some(&index_buf),
            pending_kv: None,
            pending_gate: None,
        });

        let captured = snapshot.index_k.as_ref().unwrap();
        assert_eq!(captured.len(), comp_len * index_row_bytes);
        assert_eq!(captured.to_vec(), index_buf[..comp_len * index_row_bytes]);
        // Bytes past `comp_len` are truncated from the snapshot.
        assert!(captured.len() < index_buf.len());

        // Restore into a fresh zeroed cache-sized buffer: the used 68 B/row
        // prefix is restored verbatim and the trailing rows stay zero.
        let mut restored = vec![0u8; max_comp * index_row_bytes];
        captured.copy_into(&mut restored, "index_k").unwrap();
        assert_eq!(
            &restored[..comp_len * index_row_bytes],
            &index_buf[..comp_len * index_row_bytes]
        );
        assert!(
            restored[comp_len * index_row_bytes..]
                .iter()
                .all(|&b| b == 0)
        );
        assert_eq!(snapshot.comp_len, comp_len);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn packed_index_k_68b_snapshot_restore_roundtrips_on_device() {
        use bf_metal::Device;
        use bf_models::deepseek_v41::LayerKvCache;
        use bf_weights::DeepSeekV41TextConfig;

        let device = Device::system_default().unwrap();
        let mut cfg = DeepSeekV41TextConfig::default();
        cfg.compress_ratios = vec![0, 0, 1];
        cfg.kv_source_layer_ids = vec![2];
        cfg.index_source_layer_ids = vec![2];
        cfg.index_head_dim = 128;
        let max_seq_len = 256usize;
        let mut cache = LayerKvCache::new(&device, &cfg, 2, max_seq_len).unwrap();
        assert!(cache.layout.index_k_fp4);
        let row_bytes =
            bf_models::deepseek_v41::layer::packed_index_k_row_bytes(128);
        assert_eq!(row_bytes, 68);
        let max_comp = cache.layout.max_comp;
        let bytes = Arc::get_mut(cache.index_k.as_mut().unwrap())
            .unwrap()
            .as_bytes_mut();
        assert_eq!(bytes.len(), max_comp * row_bytes);
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((i * 13 + 7) % 251) as u8;
        }
        let comp_len = 11usize;
        let expected = bytes[..comp_len * row_bytes].to_vec();
        cache.comp_len = comp_len;
        let snapshot = LayerKvSnapshot::capture(&cache);
        let captured = snapshot.index_k.as_ref().unwrap();
        assert_eq!(captured.len(), comp_len * row_bytes);
        assert_eq!(
            captured.to_vec().as_slice(),
            expected.as_slice(),
            "packed 68 B/row index_k capture"
        );

        let mut target = LayerKvCache::new(&device, &cfg, 2, max_seq_len).unwrap();
        Arc::get_mut(target.index_k.as_mut().unwrap())
            .unwrap()
            .as_bytes_mut()
            .fill(0xEE);
        snapshot.restore(&device, &mut target).unwrap();
        assert_eq!(target.comp_len, comp_len);
        assert_eq!(target.offset, cache.offset);
        let restored = target.index_k.as_ref().unwrap().as_bytes();
        assert_eq!(
            &restored[..comp_len * row_bytes],
            expected.as_slice(),
            "packed 68 B/row index_k restore"
        );
        assert!(
            restored[comp_len * row_bytes..]
                .iter()
                .all(|&b| b == 0xEE),
            "trailing index_k rows untouched by restore"
        );
    }

    #[test]
    fn snapshot_byte_size_accounts_for_all_payloads() {
        let comp_kv = PagedKvBuffer::from_bytes(&vec![2u8; 64], 16, 4);
        let index_k = PagedKvBuffer::from_bytes(&vec![3u8; 16], 4, 4);
        let layer = LayerKvSnapshot {
            offset: 8,
            local_len: 2,
            comp_len: 4,
            pending_len: 1,
            comp_ratio: 2,
            local_kv: vec![1; 32],
            comp_kv: Some(comp_kv),
            index_k: Some(index_k),
            pending_kv: Some(vec![4; 8]),
            pending_gate: Some(vec![5; 8]),
        };
        let snap = PrefixKvSnapshot {
            tokens: vec![1, 2, 3, 4],
            layers: vec![layer.clone()],
            engram_history: vec![-1, -1, -1],
            token_history: vec![1, 2, 3, 4],
            dspark_cache: Some(DSparkCacheSnapshot {
                offset: 4,
                ctx_len: 2,
                kv_window: [vec![1; 16], vec![2; 16], vec![3; 16]],
            }),
        };
        let expected_payload = layer.local_kv.len()
            + layer.comp_kv.as_ref().unwrap().len()
            + layer.index_k.as_ref().unwrap().len()
            + layer.pending_kv.as_ref().unwrap().len()
            + layer.pending_gate.as_ref().unwrap().len()
            + 4 * 4
            + 3 * 8
            + 4 * 4
            + 3 * 16;
        assert!(snap.byte_size() > expected_payload);
    }

    #[test]
    fn zero_copy_page_sharing_on_incremental_extension() {
        // Save a 2000-token prefix, extend to 2500 tokens via incremental CoW
        // capture: every full page within the unchanged prefix must share the
        // exact same `Arc::ptr_eq` pointer with zero bytes copied.
        let head_dim = 64usize;
        let comp_row_width = 288usize;
        let index_row_width = 68usize;

        for ratio in [1usize, 2usize] {
            let base_tokens = 2000usize;
            let ext_tokens = 2500usize;
            let max_comp = ext_tokens / ratio + 32;
            let base_comp_len = base_tokens / ratio;
            let expected_shared_full_pages = base_comp_len / KV_PAGE_COMP_ROWS;
            assert!(expected_shared_full_pages >= 7);

            let comp_buf = deterministic_bytes(max_comp * comp_row_width, 17);
            let index_buf = deterministic_bytes(max_comp * index_row_width, 29);

            let base_snap = make_paged_layer_snapshot(
                base_tokens,
                ratio,
                max_comp,
                comp_row_width,
                index_row_width,
                head_dim,
                &comp_buf,
                &index_buf,
                None,
                0,
            );
            let ext_snap = make_paged_layer_snapshot(
                ext_tokens,
                ratio,
                max_comp,
                comp_row_width,
                index_row_width,
                head_dim,
                &comp_buf,
                &index_buf,
                Some(&base_snap),
                base_comp_len,
            );

            let base_comp = base_snap.comp_kv.as_ref().unwrap();
            let ext_comp = ext_snap.comp_kv.as_ref().unwrap();
            assert_eq!(base_comp.full_page_count(), expected_shared_full_pages);
            assert!(ext_comp.full_page_count() > expected_shared_full_pages);
            for p in 0..expected_shared_full_pages {
                assert!(
                    Arc::ptr_eq(&base_comp.full_pages[p], &ext_comp.full_pages[p]),
                    "ratio={ratio} comp_kv full page {p} must be zero-copy shared"
                );
            }

            let base_idx = base_snap.index_k.as_ref().unwrap();
            let ext_idx = ext_snap.index_k.as_ref().unwrap();
            assert_eq!(base_idx.full_page_count(), expected_shared_full_pages);
            for p in 0..expected_shared_full_pages {
                assert!(
                    Arc::ptr_eq(&base_idx.full_pages[p], &ext_idx.full_pages[p]),
                    "ratio={ratio} index_k full page {p} must be zero-copy shared"
                );
            }

            // Prove zero bytes were read from the unchanged prefix region by
            // poisoning the prefix region in a copy of `comp_buf` and verifying
            // `capture_with_base` still yields the exact original base bytes.
            let mut poisoned_comp = comp_buf.clone();
            let prefix_page_bytes =
                expected_shared_full_pages * KV_PAGE_COMP_ROWS * comp_row_width;
            poisoned_comp[..prefix_page_bytes].fill(0xFF);
            let cow_check = make_paged_layer_snapshot(
                ext_tokens,
                ratio,
                max_comp,
                comp_row_width,
                index_row_width,
                head_dim,
                &poisoned_comp,
                &index_buf,
                Some(&base_snap),
                base_comp_len,
            );
            assert_eq!(
                cow_check.comp_kv.as_ref().unwrap().to_vec(),
                comp_buf[..(ext_tokens / ratio) * comp_row_width],
                "ratio={ratio} reused pages must come from base Arc without reading src"
            );
        }
    }

    #[test]
    fn paged_cow_capture_and_restore_is_bit_exact_across_ratios_and_truncation() {
        let head_dim = 64usize;
        // Test ratio=1, ratio=2 even (pending_len=0), ratio=2 odd (pending_len=1),
        // packed FP4 comp_kv (288 B/row) & BF16 comp_kv (1024 B/row), and packed
        // FP4 index_k (68 B/row).
        let cases = [
            (1usize, 512usize, 640usize, 288usize, 68usize),
            (1usize, 515usize, 777usize, 1024usize, 68usize),
            (2usize, 1024usize, 1536usize, 288usize, 68usize),
            (2usize, 1025usize, 1537usize, 288usize, 68usize),
            (2usize, 2001usize, 2501usize, 1024usize, 68usize),
            (2usize, 255usize, 513usize, 288usize, 68usize),
        ];

        for (ratio, base_tokens, ext_tokens, comp_row_width, index_row_width) in cases {
            let max_comp = ext_tokens / ratio + 16;
            let comp_buf = deterministic_bytes(max_comp * comp_row_width, 41);
            let index_buf = deterministic_bytes(max_comp * index_row_width, 59);
            let base_comp_len = base_tokens / ratio;
            let ext_comp_len = ext_tokens / ratio;

            let base_snap = make_paged_layer_snapshot(
                base_tokens,
                ratio,
                max_comp,
                comp_row_width,
                index_row_width,
                head_dim,
                &comp_buf,
                &index_buf,
                None,
                0,
            );
            let cow_snap = make_paged_layer_snapshot(
                ext_tokens,
                ratio,
                max_comp,
                comp_row_width,
                index_row_width,
                head_dim,
                &comp_buf,
                &index_buf,
                Some(&base_snap),
                base_comp_len,
            );
            let fresh_snap = make_paged_layer_snapshot(
                ext_tokens,
                ratio,
                max_comp,
                comp_row_width,
                index_row_width,
                head_dim,
                &comp_buf,
                &index_buf,
                None,
                0,
            );

            assert_eq!(cow_snap.offset, fresh_snap.offset);
            assert_eq!(cow_snap.local_len, fresh_snap.local_len);
            assert_eq!(cow_snap.comp_len, fresh_snap.comp_len);
            assert_eq!(cow_snap.pending_len, fresh_snap.pending_len);
            assert_eq!(cow_snap.comp_ratio, ratio);
            assert_eq!(cow_snap.local_kv, fresh_snap.local_kv);
            assert_eq!(cow_snap.pending_kv, fresh_snap.pending_kv);
            assert_eq!(cow_snap.pending_gate, fresh_snap.pending_gate);

            // Full restore comparison into fresh cache-sized buffers.
            let mut cow_comp_dst = vec![0xAAu8; max_comp * comp_row_width];
            let mut fresh_comp_dst = vec![0xAAu8; max_comp * comp_row_width];
            cow_snap
                .comp_kv
                .as_ref()
                .unwrap()
                .copy_into(&mut cow_comp_dst, "comp_kv")
                .unwrap();
            fresh_snap
                .comp_kv
                .as_ref()
                .unwrap()
                .copy_into(&mut fresh_comp_dst, "comp_kv")
                .unwrap();
            assert_eq!(cow_comp_dst, fresh_comp_dst);
            assert_eq!(
                &cow_comp_dst[..ext_comp_len * comp_row_width],
                &comp_buf[..ext_comp_len * comp_row_width]
            );
            assert!(
                cow_comp_dst[ext_comp_len * comp_row_width..]
                    .iter()
                    .all(|&b| b == 0xAA)
            );

            let mut cow_idx_dst = vec![0x55u8; max_comp * index_row_width];
            let mut fresh_idx_dst = vec![0x55u8; max_comp * index_row_width];
            cow_snap
                .index_k
                .as_ref()
                .unwrap()
                .copy_into(&mut cow_idx_dst, "index_k")
                .unwrap();
            fresh_snap
                .index_k
                .as_ref()
                .unwrap()
                .copy_into(&mut fresh_idx_dst, "index_k")
                .unwrap();
            assert_eq!(cow_idx_dst, fresh_idx_dst);
            assert_eq!(
                &cow_idx_dst[..ext_comp_len * index_row_width],
                &index_buf[..ext_comp_len * index_row_width]
            );

            // Truncated prefix restores across page boundaries, mid-page, and
            // partial tail rows.
            for trunc_rows in [
                0usize,
                1,
                KV_PAGE_COMP_ROWS - 1,
                KV_PAGE_COMP_ROWS,
                KV_PAGE_COMP_ROWS + 1,
                base_comp_len,
                ext_comp_len,
            ] {
                if trunc_rows > ext_comp_len {
                    continue;
                }
                let mut trunc_comp = vec![0u8; max_comp * comp_row_width];
                cow_snap
                    .comp_kv
                    .as_ref()
                    .unwrap()
                    .copy_prefix_rows_into(&mut trunc_comp, trunc_rows, "comp_kv")
                    .unwrap();
                assert_eq!(
                    &trunc_comp[..trunc_rows * comp_row_width],
                    &comp_buf[..trunc_rows * comp_row_width]
                );
                assert!(trunc_comp[trunc_rows * comp_row_width..].iter().all(|&b| b == 0));

                let mut trunc_idx = vec![0u8; max_comp * index_row_width];
                cow_snap
                    .index_k
                    .as_ref()
                    .unwrap()
                    .copy_prefix_rows_into(&mut trunc_idx, trunc_rows, "index_k")
                    .unwrap();
                assert_eq!(
                    &trunc_idx[..trunc_rows * index_row_width],
                    &index_buf[..trunc_rows * index_row_width]
                );
                assert!(trunc_idx[trunc_rows * index_row_width..].iter().all(|&b| b == 0));
            }
        }
    }

    #[test]
    fn deduplicated_byte_budget_and_eviction_across_four_branches() {
        let ratio = 2usize;
        let shared_tokens = 2048usize; // 1024 comp rows = 8 full pages
        let branch_suffix = 128usize; // 64 comp rows = partial tail only
        let total_tokens = shared_tokens + branch_suffix;
        let max_comp = total_tokens / ratio + 16;
        let comp_row_width = 288usize;
        let index_row_width = 68usize;
        let head_dim = 32usize;

        let shared_prefix_tokens: Vec<u32> =
            (1..=shared_tokens as u32).collect();
        let base_comp = deterministic_bytes(max_comp * comp_row_width, 7);
        let base_index = deterministic_bytes(max_comp * index_row_width, 19);

        let build_branch = |branch_id: u32| -> PrefixKvSnapshot {
            let mut tokens = shared_prefix_tokens.clone();
            for step in 0..branch_suffix as u32 {
                tokens.push(100_000 + branch_id * 1_000 + step);
            }
            // Identical shared prefix bytes, distinct branch tail bytes.
            let mut comp_buf = base_comp.clone();
            let mut index_buf = base_index.clone();
            let shared_comp_rows = shared_tokens / ratio;
            comp_buf[shared_comp_rows * comp_row_width..]
                .fill((branch_id as u8).wrapping_mul(31).wrapping_add(1));
            index_buf[shared_comp_rows * index_row_width..]
                .fill((branch_id as u8).wrapping_mul(17).wrapping_add(3));

            let layer = make_paged_layer_snapshot(
                total_tokens,
                ratio,
                max_comp,
                comp_row_width,
                index_row_width,
                head_dim,
                &comp_buf,
                &index_buf,
                None, // Independent capture: store must cross-deduplicate!
                0,
            );
            PrefixKvSnapshot {
                tokens: tokens.clone(),
                layers: vec![layer],
                engram_history: vec![-1, 0],
                token_history: tokens,
                dspark_cache: None,
            }
        };

        let branch0 = build_branch(0);
        let single_logical = branch0.byte_size();
        let expected_shared_pages_per_branch =
            (shared_tokens / ratio / KV_PAGE_COMP_ROWS) * 2; // comp_kv + index_k
        let expected_shared_bytes = (shared_tokens / ratio) * (comp_row_width + index_row_width);

        // Give a tight budget that fits 1 shared prefix + 4 private tails,
        // which is FAR smaller than 2 undeduplicated snapshots!
        let tight_budget = single_logical + branch0.private_byte_size() * 3 + 4096;
        assert!(
            tight_budget < single_logical * 2,
            "tight budget ({tight_budget}) must be < 2x undeduplicated ({})",
            single_logical * 2
        );

        let mut store = PrefixKvStore::with_budget_bytes(tight_budget);
        let mut arcs = Vec::new();
        for branch_id in 0..4u32 {
            let snap = build_branch(branch_id);
            let arc = store
                .insert_with_image_spans_arc(snap, &[])
                .expect("branch must fit with deduplicated shared pages");
            arcs.push(arc);
        }

        assert_eq!(store.len(), 4);
        assert_eq!(store.shared_page_count(), expected_shared_pages_per_branch);
        assert_eq!(store.shared_page_bytes(), expected_shared_bytes);
        assert_eq!(
            store.total_bytes(),
            store.private_bytes() + expected_shared_bytes
        );
        assert!(store.total_bytes() <= tight_budget);
        assert!(
            store.total_bytes() * 2 < store.logical_bytes(),
            "deduplicated bytes {} should be < half of logical bytes {}",
            store.total_bytes(),
            store.logical_bytes()
        );

        // Verify all 4 branches share the exact same Arc pointers for every
        // full prefix page.
        let p0 = &arcs[0].layers[0].comp_kv.as_ref().unwrap().full_pages;
        for branch in &arcs[1..] {
            let pb = &branch.layers[0].comp_kv.as_ref().unwrap().full_pages;
            assert_eq!(p0.len(), pb.len());
            for (a, b) in p0.iter().zip(pb.iter()) {
                assert!(Arc::ptr_eq(a, b));
            }
        }

        // Evict branches 1 by 1: shared pages remain intact until the LAST
        // referencing branch is evicted, at which point total_bytes hits 0.
        for remaining in [3usize, 2, 1] {
            assert!(store.evict_lru());
            assert_eq!(store.len(), remaining);
            assert_eq!(store.shared_page_count(), expected_shared_pages_per_branch);
            assert_eq!(store.shared_page_bytes(), expected_shared_bytes);
            assert_eq!(
                store.total_bytes(),
                store.private_bytes() + expected_shared_bytes
            );
        }
        assert!(store.evict_lru());
        assert_eq!(store.len(), 0);
        assert_eq!(store.shared_page_count(), 0);
        assert_eq!(store.shared_page_bytes(), 0);
        assert_eq!(store.private_bytes(), 0);
        assert_eq!(store.total_bytes(), 0);
    }

    #[test]
    fn image_span_mismatch_prevents_page_sharing_across_mismatched_spans() {
        let ratio = 2usize;
        let num_tokens = 2048usize; // 1024 comp rows = 8 full pages (256 tokens/page)
        let max_comp = num_tokens / ratio + 16;
        let comp_row_width = 288usize;
        let index_row_width = 68usize;
        let head_dim = 32usize;
        let tokens: Vec<u32> = (1..=num_tokens as u32).collect();

        // Even with identical raw bytes and identical token IDs, different
        // image_spans hashes MUST NOT share pages covering or after the image!
        let comp_buf = deterministic_bytes(max_comp * comp_row_width, 13);
        let index_buf = deterministic_bytes(max_comp * index_row_width, 23);

        let build_snap = || {
            let layer = make_paged_layer_snapshot(
                num_tokens,
                ratio,
                max_comp,
                comp_row_width,
                index_row_width,
                head_dim,
                &comp_buf,
                &index_buf,
                None,
                0,
            );
            PrefixKvSnapshot {
                tokens: tokens.clone(),
                layers: vec![layer],
                engram_history: vec![-1, 0],
                token_history: tokens.clone(),
                dspark_cache: None,
            }
        };

        // Case 1: Differing image at start of prompt [10, 50) -> ZERO pages shared.
        let span_early_a = ImageSpan::new(10, 50, 0x1111_AAAA);
        let span_early_b = ImageSpan::new(10, 50, 0x2222_BBBB);
        assert_eq!(
            common_safe_prefix_len(&tokens, &[span_early_a], &tokens, &[span_early_b]),
            10
        );
        let mut store = PrefixKvStore::with_budget_bytes(64 * 1024 * 1024);
        let arc_a = store
            .insert_with_image_spans_arc(build_snap(), &[span_early_a])
            .unwrap();
        let arc_b = store
            .insert_with_image_spans_arc(build_snap(), &[span_early_b])
            .unwrap();
        assert_eq!(store.len(), 2);
        let pages_a = &arc_a.layers[0].comp_kv.as_ref().unwrap().full_pages;
        let pages_b = &arc_b.layers[0].comp_kv.as_ref().unwrap().full_pages;
        for (pa, pb) in pages_a.iter().zip(pages_b.iter()) {
            assert!(
                !Arc::ptr_eq(pa, pb),
                "pages must not be shared across mismatched early image spans"
            );
        }
        assert_eq!(store.shared_page_count(), pages_a.len() * 4); // 2 snapshots * (comp_kv + index_k)

        // Case 2: Differing image mid-prompt [600, 650) -> pages strictly before
        // token 600 (pages 0..2 covering tokens 0..512) are safe to share, while
        // pages 2..8 (touching or after token 600) MUST NOT be shared.
        let span_mid_a = ImageSpan::new(600, 650, 0x3333_CCCC);
        let span_mid_b = ImageSpan::new(600, 650, 0x4444_DDDD);
        assert_eq!(
            common_safe_prefix_len(&tokens, &[span_mid_a], &tokens, &[span_mid_b]),
            600
        );
        let mut store_mid = PrefixKvStore::with_budget_bytes(64 * 1024 * 1024);
        let mid_a = store_mid
            .insert_with_image_spans_arc(build_snap(), &[span_mid_a])
            .unwrap();
        let mid_b = store_mid
            .insert_with_image_spans_arc(build_snap(), &[span_mid_b])
            .unwrap();
        let mp_a = &mid_a.layers[0].comp_kv.as_ref().unwrap().full_pages;
        let mp_b = &mid_b.layers[0].comp_kv.as_ref().unwrap().full_pages;
        // 600 / 2 = 300 comp rows -> 300 / 128 = 2 full pages strictly before the image.
        for p in 0..2 {
            assert!(Arc::ptr_eq(&mp_a[p], &mp_b[p]));
        }
        for p in 2..mp_a.len() {
            assert!(
                !Arc::ptr_eq(&mp_a[p], &mp_b[p]),
                "page {p} at/after mismatched image span must not be shared"
            );
        }

        // Case 3: Matching image span + same tokens shares all pages.
        let mut store_same = PrefixKvStore::with_budget_bytes(64 * 1024 * 1024);
        let mut ext_tokens = tokens.clone();
        ext_tokens.extend_from_slice(&[999_001, 999_002]);
        let same_a = store_same
            .insert_with_image_spans_arc(build_snap(), &[span_early_a])
            .unwrap();
        let mut snap_ext = build_snap();
        snap_ext.tokens = ext_tokens;
        let same_b = store_same
            .insert_with_image_spans_arc(snap_ext, &[span_early_a])
            .unwrap();
        let sp_a = &same_a.layers[0].comp_kv.as_ref().unwrap().full_pages;
        let sp_b = &same_b.layers[0].comp_kv.as_ref().unwrap().full_pages;
        for (pa, pb) in sp_a.iter().zip(sp_b.iter()) {
            assert!(Arc::ptr_eq(pa, pb));
        }
    }
}
