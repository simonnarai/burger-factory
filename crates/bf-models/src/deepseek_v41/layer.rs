//! DeepSeek-V4.1-Flash layer weights, KV caches, shared state, and full layer forward.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use bf_metal::{
    Buffer, CommandBuffer, CommandQueue, ComputeEncoder, ComputePipeline, Device, ResidencySet,
};
use bf_offload::{
    CacheStats, ENGRAM_ROW_BYTES, ENGRAM_SCALE_BYTES, ENGRAM_WEIGHT_BYTES, EngramRowCache,
    LayerExpertPool,
};
use bf_weights::config::DeepSeekV41TextConfig;
use bf_weights::{SafetensorsStore, pack_e8m0_rows};
use half::bf16;

use super::kernels::{
    DeepSeekKernels, TARGET_SPARSE_P_N, compute_yarn_rope_table, nax_mla_disabled,
};
use super::mla_dsa::MlaDsaKernels;
use super::shard::ShardConfig;

// ---------------------------------------------------------------------------
// Tensor name builders
// ---------------------------------------------------------------------------

/// Prefix for a backbone layer, e.g. `language_model.layers.14`.
pub fn layer_prefix(layer_idx: usize) -> String {
    format!("language_model.layers.{layer_idx}")
}

/// Prefix for a DSpark stage, e.g. `language_model.mtp.1`.
pub fn dspark_prefix(stage: usize) -> String {
    format!("language_model.mtp.{stage}")
}

/// Full tensor name for a layer prefix and suffix.
pub fn module_tensor_name(prefix: &str, suffix: &str) -> String {
    format!("{prefix}.{suffix}")
}

/// Full tensor name for a backbone layer and suffix.
pub fn layer_tensor_name(layer_idx: usize, suffix: &str) -> String {
    module_tensor_name(&layer_prefix(layer_idx), suffix)
}

/// Maximum verify/decode row count for Split-K MXFP8 verify GEMMs (`T = 2..=8`).
const SPLITK_VERIFY_MAX_T: u32 = 8;
/// Maximum Split-K split factor allocated in [`LayerScratch::splitk_partials`].
const SPLITK_VERIFY_MAX_K_SPLITS: u32 = 4;

fn fused_decode_norm_enabled_for(env_val: Option<&str>) -> bool {
    env_val.map(str::trim) != Some("0")
}

/// Returns `true` when fused `hc_pre_rmsnorm_act_quant_fp8` is enabled
/// (`BF_FUSED_DECODE_NORM != "0"`, default ON).
pub fn fused_decode_norm_enabled() -> bool {
    let env_val = std::env::var("BF_FUSED_DECODE_NORM").ok();
    fused_decode_norm_enabled_for(env_val.as_deref())
}

fn splitk_verify_enabled_for(env_val: Option<&str>) -> bool {
    env_val.map(str::trim) != Some("0")
}

/// Returns `true` when Split-K `M = 2..=8` MXFP8 verify GEMMs are enabled
/// (`BF_SPLITK_VERIFY != "0"`, default ON).
pub fn splitk_verify_enabled() -> bool {
    let env_val = std::env::var("BF_SPLITK_VERIFY").ok();
    splitk_verify_enabled_for(env_val.as_deref())
}

// ---------------------------------------------------------------------------
// Pure metadata / layout helpers
// ---------------------------------------------------------------------------

/// Packed FP4 compressed-KV row size in bytes for a given head dimension:
/// `D / 2` bytes of FP4 nibbles plus `D / 16` bytes of FP8 E4M3FN scales.
pub fn packed_row_bytes(head_dim: usize) -> usize {
    head_dim / 2 + head_dim / 16
}

/// Packed FP4 gs32 E8M0 index-key row size in bytes for a given index head
/// dimension: `D / 2` bytes of FP4 E2M1 nibbles plus `D / 32` bytes of E8M0
/// group scales. Requires `index_head_dim % 32 == 0` (68 B/row at `D = 128`).
pub fn packed_index_k_row_bytes(index_head_dim: usize) -> usize {
    assert!(
        index_head_dim % 32 == 0,
        "index_head_dim {index_head_dim} must be a multiple of 32"
    );
    index_head_dim / 2 + index_head_dim / 32
}

/// Keep the unified buffer cache active for small decode-cached files (e.g.
/// 8-byte Engram scale shards) while disabling kernel read-ahead.
#[cfg(target_os = "macos")]
fn set_file_decode_cached(file: &File) {
    use std::os::raw::c_int;
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_RDAHEAD: i32 = 45;
    let fd = file.as_raw_fd();
    let _ = unsafe { fcntl(fd, F_RDAHEAD, 0 as c_int) };
}

#[cfg(not(target_os = "macos"))]
fn set_file_decode_cached(_file: &File) {}

/// Pure per-layer cache layout derived from the model config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerKvLayout {
    pub layer_idx: usize,
    /// Cache compression ratio (0 when this layer does not own compressed KV).
    pub ratio: usize,
    /// Attention compression ratio from `compress_ratios[layer_idx]`.
    pub attn_ratio: usize,
    pub is_kv_source: bool,
    pub is_index_source: bool,
    pub has_compressor: bool,
    pub has_indexer: bool,
    pub window_size: usize,
    pub max_seq_len: usize,
    pub max_comp: usize,
    pub head_dim: usize,
    /// Whether compressed KV rows are stored in packed FP4 (`D/2 + D/16`
    /// bytes per row) rather than BF16 (`2 * D` bytes per row). Production
    /// caches always use packed FP4; synthetic BF16 test configs clear this.
    pub comp_kv_fp4: bool,
    pub index_head_dim: usize,
    /// Whether index keys are stored in packed FP4 gs32 E8M0 (`D/2 + D/32`
    /// bytes per row) rather than BF16 (`2 * D` bytes per row).
    pub index_k_fp4: bool,
    pub index_topk: usize,
}

impl LayerKvLayout {
    pub fn for_layer(
        cfg: &DeepSeekV41TextConfig,
        layer_idx: usize,
        max_seq_len: usize,
    ) -> Self {
        let is_kv_source = cfg.kv_source_layer_ids.contains(&layer_idx);
        let is_index_source = cfg.index_source_layer_ids.contains(&layer_idx);
        let attn_ratio = cfg
            .compress_ratios
            .get(layer_idx)
            .copied()
            .unwrap_or(0)
            .max(0) as usize;
        let ratio = if is_kv_source { attn_ratio } else { 0 };
        let max_comp = if ratio > 0 {
            max_seq_len.div_ceil(ratio) + 1
        } else {
            0
        };
        let comp_kv_fp4 = cfg.head_dim > 0 && cfg.head_dim % 16 == 0;
        let index_k_fp4 = cfg.index_head_dim > 0 && cfg.index_head_dim % 32 == 0;
        Self {
            layer_idx,
            ratio,
            attn_ratio,
            is_kv_source,
            is_index_source,
            has_compressor: is_kv_source && ratio > 0,
            has_indexer: is_index_source,
            window_size: cfg.sliding_window,
            max_seq_len,
            max_comp,
            head_dim: cfg.head_dim,
            comp_kv_fp4,
            index_head_dim: cfg.index_head_dim,
            index_k_fp4,
            index_topk: cfg.index_topk,
        }
    }
}

// ---------------------------------------------------------------------------
// LayerKvCache
// ---------------------------------------------------------------------------

/// Maximum verify-batch rows whose raw ratio>1 compressor KV/gate rows are
/// retained on-device for zero-replay odd rollbacks (`T <= 16` verify/decode).
pub const VERIFY_RAW_MAX_ROWS: usize = 16;

/// Per-layer GPU KV state: local sliding window, compressed KV, index keys,
/// and ratio=2 odd-token staging.
pub struct LayerKvCache {
    pub layer_idx: usize,
    pub layout: LayerKvLayout,
    pub offset: usize,
    pub local_len: usize,
    pub comp_len: usize,
    pub pending_len: usize,
    pub local_kv: Arc<Buffer>,
    pub comp_kv: Option<Arc<Buffer>>,
    pub index_k: Option<Arc<Buffer>>,
    pub pending_kv: Option<Buffer>,
    pub pending_gate: Option<Buffer>,
    pub verify_comp_kv_raw: Option<Buffer>,
    pub verify_comp_gate_raw: Option<Buffer>,
    pub verify_raw_len: usize,
    /// Staged raw post-RoPE KV rows for every tree node during a non-mutating
    /// speculative-tree verify step (`VERIFY_RAW_MAX_ROWS * head_dim * 2` B).
    pub verify_tree_local_kv: Buffer,
    /// Number of tree nodes staged by the most recent `forward_tree_verify`.
    pub verify_tree_len: usize,
    /// Per-index-source-layer host-staged tree `ci` buffer used when the
    /// tree key width fits within `index_topk` (avoiding the linear top-k
    /// short-circuit's assumption of contiguous visible columns).
    pub verify_tree_idx: Option<Arc<Buffer>>,
}

impl LayerKvCache {
    pub fn layout_for(
        cfg: &DeepSeekV41TextConfig,
        layer_idx: usize,
        max_seq_len: usize,
    ) -> LayerKvLayout {
        LayerKvLayout::for_layer(cfg, layer_idx, max_seq_len)
    }

    pub fn new(
        device: &Device,
        cfg: &DeepSeekV41TextConfig,
        layer_idx: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        let layout = LayerKvLayout::for_layer(cfg, layer_idx, max_seq_len);
        let win = layout.window_size.max(1);
        let local_bytes = win * layout.head_dim * 2;
        let local_kv = Arc::new(device.new_buffer(local_bytes)?);
        let verify_tree_local_kv =
            device.new_buffer(VERIFY_RAW_MAX_ROWS * layout.head_dim.max(1) * 2)?;
        let (
            comp_kv,
            index_k,
            pending_kv,
            pending_gate,
            verify_comp_kv_raw,
            verify_comp_gate_raw,
        ) = if layout.is_kv_source && layout.ratio > 0 {
            let comp_row_bytes = if layout.comp_kv_fp4 {
                packed_row_bytes(layout.head_dim)
            } else {
                layout.head_dim.saturating_mul(2)
            };
            let comp_bytes = layout.max_comp.max(1) * comp_row_bytes;
            let idx_row_bytes = if layout.index_k_fp4 {
                packed_index_k_row_bytes(layout.index_head_dim)
            } else {
                layout.index_head_dim.saturating_mul(2)
            };
            let idx_bytes = layout.max_comp.max(1) * idx_row_bytes;
            let comp_kv = Some(Arc::new(device.new_buffer(comp_bytes)?));
            let index_k = Some(Arc::new(device.new_buffer(idx_bytes)?));
            let verify_bytes = VERIFY_RAW_MAX_ROWS * layout.head_dim.max(1) * 2;
            // Ratio-1 layers stage per-token compressor rows for tree commit;
            // ratio>1 layers also allocate pending and gate staging buffers.
            let verify_comp_kv_raw = Some(device.new_buffer(verify_bytes)?);
            let (pending_kv, pending_gate, verify_comp_gate_raw) = if layout.ratio > 1 {
                (
                    Some(device.new_buffer(layout.head_dim * 2)?),
                    Some(device.new_buffer(layout.head_dim * 2)?),
                    Some(device.new_buffer(verify_bytes)?),
                )
            } else {
                (None, None, None)
            };
            (
                comp_kv,
                index_k,
                pending_kv,
                pending_gate,
                verify_comp_kv_raw,
                verify_comp_gate_raw,
            )
        } else {
            (None, None, None, None, None, None)
        };
        Ok(Self {
            layer_idx,
            layout,
            offset: 0,
            local_len: 0,
            comp_len: 0,
            pending_len: 0,
            local_kv,
            comp_kv,
            index_k,
            pending_kv,
            pending_gate,
            verify_comp_kv_raw,
            verify_comp_gate_raw,
            verify_raw_len: 0,
            verify_tree_local_kv,
            verify_tree_len: 0,
            verify_tree_idx: None,
        })
    }

    pub fn new_all(
        device: &Device,
        cfg: &DeepSeekV41TextConfig,
        max_seq_len: usize,
    ) -> Result<Vec<Self>> {
        (0..cfg.num_hidden_layers)
            .map(|i| Self::new(device, cfg, i, max_seq_len))
            .collect()
    }

    /// Advance host-side cache metadata by `t` tokens.
    pub fn advance_host(&mut self, t: usize, new_comp_rows: usize, new_pending: usize) {
        self.offset += t;
        self.local_len = self.offset.min(self.layout.window_size);
        if self.layout.is_kv_source && self.layout.ratio > 0 {
            self.comp_len += new_comp_rows;
            self.pending_len = new_pending;
        }
    }

    /// Reset host-side cache metadata to an empty sequence.
    pub fn reset(&mut self) {
        self.offset = 0;
        self.local_len = 0;
        self.comp_len = 0;
        self.pending_len = 0;
        self.verify_raw_len = 0;
        self.verify_tree_len = 0;
    }

    /// Retained no-op for `model.rs` compatibility.
    ///
    /// Tree verification now consumes packed FP4 rows directly from
    /// `comp_kv` (staging the `<= VERIFY_RAW_MAX_ROWS` temporary tree
    /// compressed rows into the committed cache's free slack rows at
    /// `comp_len..comp_len + T`), so no BF16 mirror or host unpack is needed.
    pub fn sync_tree_verify_comp_bf16(&mut self, _device: &Device) -> Result<()> {
        Ok(())
    }

}

// ---------------------------------------------------------------------------
// SharedLayerState
// ---------------------------------------------------------------------------

/// State passed between layers within one forward pass: shared compressed KV,
/// index keys, and selected top-k indices.
pub struct SharedLayerState {
    pub kv: Option<Arc<Buffer>>,
    /// Legacy BF16 mirror slot retained for `model.rs` shared-metadata
    /// capture/restore compatibility. Always `None`: tree verification now
    /// reads the packed FP4 `kv` buffer directly.
    pub kv_bf16: Option<Arc<Buffer>>,
    pub index_k: Option<Arc<Buffer>>,
    pub idx: Option<Arc<Buffer>>,
    /// Layer-20 candidate blocks `[rows, candidate_cols]` (int32).
    pub candidates: Option<Arc<Buffer>>,
    pub comp_len: usize,
    pub index_len: usize,
    pub idx_topk: usize,
    pub candidate_cols: usize,
    idx_buffer: Option<Arc<Buffer>>,
    idx_rows: usize,
    candidate_buffer: Option<Arc<Buffer>>,
    candidate_buffer_rows: usize,
    candidate_buffer_cols: usize,
}

impl Default for SharedLayerState {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedLayerState {
    pub fn new() -> Self {
        Self {
            kv: None,
            kv_bf16: None,
            index_k: None,
            idx: None,
            candidates: None,
            comp_len: 0,
            index_len: 0,
            idx_topk: 0,
            candidate_cols: 0,
            idx_buffer: None,
            idx_rows: 0,
            candidate_buffer: None,
            candidate_buffer_rows: 0,
            candidate_buffer_cols: 0,
        }
    }

    pub fn reset(&mut self) {
        self.kv = None;
        self.kv_bf16 = None;
        self.index_k = None;
        self.idx = None;
        self.candidates = None;
        self.comp_len = 0;
        self.index_len = 0;
        self.candidate_cols = 0;
    }

    pub fn with_idx_buffer(
        device: &Device,
        max_rows: usize,
        topk: usize,
    ) -> Result<Self> {
        let mut state = Self::new();
        state.ensure_idx_buffer(device, max_rows, topk)?;
        Ok(state)
    }

    pub fn ensure_idx_buffer(
        &mut self,
        device: &Device,
        rows: usize,
        topk: usize,
    ) -> Result<Arc<Buffer>> {
        let rows = rows.max(1);
        let topk = topk.max(1);
        let needs_new = match &self.idx_buffer {
            Some(_) => rows > self.idx_rows || topk != self.idx_topk,
            None => true,
        };
        if needs_new {
            let bytes = rows
                .checked_mul(topk)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| anyhow!("idx buffer size overflow"))?;
            let buf = Arc::new(device.new_buffer(bytes)?);
            self.idx_buffer = Some(buf);
            self.idx_rows = rows;
            self.idx_topk = topk;
        }
        Ok(self.idx_buffer.as_ref().unwrap().clone())
    }

    /// Ensure a candidate-block buffer `[rows, cols]` (int32) is allocated.
    pub fn ensure_candidate_buffer(
        &mut self,
        device: &Device,
        rows: usize,
        cols: usize,
    ) -> Result<Arc<Buffer>> {
        let rows = rows.max(1);
        let cols = cols.max(1);
        let needs_new = match &self.candidate_buffer {
            Some(_) => {
                rows > self.candidate_buffer_rows
                    || cols > self.candidate_buffer_cols
            }
            None => true,
        };
        if needs_new {
            // Grow monotonically (and geometrically in cols) so long-context
            // decode/ragged batches do not reallocate the candidate buffer on
            // every step as the candidate block count ramps up.
            let cap_rows = rows.max(self.candidate_buffer_rows);
            let cap_cols = if cols > self.candidate_buffer_cols {
                cols.max(self.candidate_buffer_cols.saturating_mul(2))
            } else {
                self.candidate_buffer_cols.max(1)
            };
            let bytes = cap_rows
                .checked_mul(cap_cols)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| anyhow!("candidate buffer size overflow"))?;
            let buf = Arc::new(device.new_buffer(bytes)?);
            self.candidate_buffer = Some(buf.clone());
            self.candidate_buffer_rows = cap_rows;
            self.candidate_buffer_cols = cap_cols;
            self.candidates = Some(buf);
        }
        self.candidate_cols = cols;
        let buf = self.candidate_buffer.as_ref().unwrap().clone();
        self.candidates = Some(buf.clone());
        Ok(buf)
    }
}

// ---------------------------------------------------------------------------
// Pre-allocated layer scratch buffers
// ---------------------------------------------------------------------------

/// Maximum route count supported by the expert-grouped MXFP4 path.
/// Covers `T <= 16` verify rows at `topk = 6` (`16 * 6 = 96` routes).
const MAX_GROUP_R: usize = 96;

/// Maximum route count supported by each dedicated decode-miss grouped-route
/// metadata bank (`MissAdmit` / `MissProb`). Covers the largest decode batch
/// (`T <= 32` rows at `topk <= 16` => `r <= 512` routes, at most 512 groups).
const DECODE_MISS_BANK_MAX_ROUTES: usize = 512;

/// Cap idx_scores scratch buffer at 256 MiB (64M f32 elements) so 500K-1M
/// context lengths tile cleanly instead of allocating 4-8 GiB.
pub const MAX_IDX_SCORE_FLOATS: usize = 64 * 1024 * 1024;

/// Number of query rows that fit in an `idx_scores` scratch tile of
/// `capacity` `f32` elements for a score width of `m_index`.
pub fn indexer_tile_rows(t: usize, m_index: usize, capacity: usize) -> usize {
    if t == 0 {
        return 0;
    }
    (capacity / m_index.max(1)).clamp(1, t.max(1))
}

/// True when sparse indexer score GEMMs can be skipped because every visible
/// compressed key already fits inside top-k (`m_index <= index_topk`).
///
/// `sparse_indexer_topk_select` short-circuits in that case and writes indices
/// `0..visible` (then `-1`) without reading scores. Callers must still dispatch
/// `sparse_indexer_topk_select` to populate the selected-index buffer and must
/// still compute/pack `cache.index_k` so later long-context turns see all
/// earlier compressed keys.
pub fn should_skip_indexer_scoring(m_index: usize, index_topk: usize) -> bool {
    m_index <= index_topk
}

/// Whether a KV-source indexer layer must project/norm/RoPE/pack new
/// `cache.index_k` rows, independent of whether score GEMMs are skipped.
fn index_k_cache_population_needed(
    is_kv_source: bool,
    n_new: usize,
    is_tree_verify: bool,
) -> bool {
    is_kv_source && (n_new > 0 || is_tree_verify)
}

/// Compact candidate-block score layout for speculative-tree indexer pruning.
///
/// The tree-verify candidate source selects top prefix blocks and forces every
/// block covering the trailing `tree_key_count` staged tree compressed columns
/// (`prefix_comp_len..m_index`). Those forced tree blocks therefore occupy the
/// last valid slots of each candidate row, making the tree columns a single
/// contiguous range in the compact `[t, width]` score tile so
/// `sparse_indexer_scores_tree_mask_f32` can mask non-ancestors in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TreeCandidateLayout {
    candidate_cols: usize,
    tree_key_start: usize,
    tree_key_count: usize,
    width: usize,
}

/// Candidate-block row width for the tree-verify candidate source layer.
///
/// Linear decode always forces its single latest block and spends the
/// remaining `candidate_topk_blocks - 1` slots on prefix blocks. Tree verify
/// may need several forced blocks to cover up to 16 tree compressed columns,
/// so each extra forced block adds one slot: the prefix-block budget remains
/// identical to linear decode while every tree block stays in the pool.
fn tree_candidate_source_cols(
    m_index: usize,
    prefix_comp_len: usize,
    block_size: usize,
    candidate_topk_blocks: usize,
) -> Result<usize> {
    if block_size == 0
        || candidate_topk_blocks == 0
        || m_index == 0
        || prefix_comp_len > m_index
    {
        bail!(
            "invalid tree candidate geometry m={m_index} prefix={prefix_comp_len} block={block_size} topk_blocks={candidate_topk_blocks}"
        );
    }
    let n_blocks = m_index.div_ceil(block_size);
    let first_tree_block = prefix_comp_len / block_size;
    let tree_blocks = n_blocks
        .checked_sub(first_tree_block)
        .filter(|&n| n > 0)
        .ok_or_else(|| anyhow!("tree candidate layout has no trailing tree blocks"))?;
    let cols = if n_blocks <= candidate_topk_blocks {
        n_blocks
    } else {
        candidate_topk_blocks - 1 + tree_blocks
    };
    Ok(cols.max(tree_blocks).max(1))
}

/// Validate/derive the compact tree-candidate score layout for an existing
/// candidate row width `candidate_cols`.
fn tree_candidate_layout(
    m_index: usize,
    prefix_comp_len: usize,
    tree_comp_rows: usize,
    block_size: usize,
    candidate_cols: usize,
) -> Result<TreeCandidateLayout> {
    if block_size == 0
        || m_index == 0
        || prefix_comp_len > m_index
        || tree_comp_rows == 0
    {
        bail!(
            "invalid tree candidate layout m={m_index} prefix={prefix_comp_len} tree_rows={tree_comp_rows} block={block_size}"
        );
    }
    let n_blocks = m_index.div_ceil(block_size);
    let first_tree_block = prefix_comp_len / block_size;
    let tree_blocks = n_blocks
        .checked_sub(first_tree_block)
        .filter(|&n| n > 0)
        .ok_or_else(|| anyhow!("tree candidate layout has no trailing tree blocks"))?;
    if candidate_cols < tree_blocks {
        bail!(
            "tree candidate cols {candidate_cols} < trailing tree blocks {tree_blocks}"
        );
    }
    let rank = candidate_cols.min(n_blocks);
    if rank < tree_blocks {
        bail!("tree candidate rank {rank} < trailing tree blocks {tree_blocks}");
    }
    let tree_key_start = (rank - tree_blocks)
        .checked_mul(block_size)
        .and_then(|v| v.checked_add(prefix_comp_len % block_size))
        .ok_or_else(|| anyhow!("tree candidate tree key offset overflow"))?;
    let width = candidate_cols
        .checked_mul(block_size)
        .ok_or_else(|| anyhow!("tree candidate score width overflow"))?;
    if tree_key_start
        .checked_add(tree_comp_rows)
        .is_none_or(|end| end > width)
    {
        bail!(
            "tree candidate columns {tree_key_start}..+{tree_comp_rows} exceed width {width}"
        );
    }
    Ok(TreeCandidateLayout {
        candidate_cols,
        tree_key_start,
        tree_key_count: tree_comp_rows,
        width,
    })
}

/// Byte-offset candidate scoring dispatch for one pruned-indexer query tile.
#[allow(clippy::too_many_arguments)]
fn encode_pruned_indexer_scores_tile(
    enc: &mut ComputeEncoder<'_>,
    mla: &MlaDsaKernels,
    q_idx: &Buffer,
    q_offset_bytes: usize,
    weights: &Buffer,
    weights_offset_bytes: usize,
    k_idx: &Buffer,
    blocks: &Buffer,
    blocks_offset_bytes: usize,
    scores: &Buffer,
    t: u32,
    h: u32,
    d: u32,
    m: u32,
    ratio: u32,
    q_start_pos: i32,
    block_size: u32,
    block_cols: u32,
    k_fp4: bool,
) {
    if t == 0 || h == 0 || d == 0 || m == 0 || block_cols == 0 || block_size == 0 {
        return;
    }
    let width = (block_cols as usize).saturating_mul(block_size as usize);
    if width == 0 {
        return;
    }
    if d == 128 && h % 16 == 0 && width >= 32 {
        let nax_pipe = if k_fp4 {
            mla.sparse_indexer_scores_candidates_nax_fp4.as_ref()
        } else {
            mla.sparse_indexer_scores_candidates_nax_bf16.as_ref()
        };
        if let Some(pipe) = nax_pipe {
            enc.set_pipeline(pipe);
            enc.set_buffer(0, q_idx, q_offset_bytes);
            enc.set_buffer(1, weights, weights_offset_bytes);
            enc.set_buffer(2, k_idx, 0);
            enc.set_buffer(3, blocks, blocks_offset_bytes);
            enc.set_buffer(4, scores, 0);
            set_u32(enc, 5, t);
            set_u32(enc, 6, h);
            set_u32(enc, 7, d);
            set_u32(enc, 8, m);
            set_u32(enc, 9, ratio);
            set_i32(enc, 10, q_start_pos);
            set_u32(enc, 11, block_size);
            set_u32(enc, 12, block_cols);
            enc.dispatch_threadgroups(
                (width.div_ceil(32), t as usize, 1),
                (128, 1, 1),
            );
            return;
        }
    }
    let pipe = if k_fp4 {
        &mla.sparse_indexer_scores_candidates_fp4
    } else {
        &mla.sparse_indexer_scores_candidates_bf16
    };
    enc.set_pipeline(pipe);
    enc.set_buffer(0, q_idx, q_offset_bytes);
    enc.set_buffer(1, weights, weights_offset_bytes);
    enc.set_buffer(2, k_idx, 0);
    enc.set_buffer(3, blocks, blocks_offset_bytes);
    enc.set_buffer(4, scores, 0);
    set_u32(enc, 5, t);
    set_u32(enc, 6, h);
    set_u32(enc, 7, d);
    set_u32(enc, 8, m);
    set_u32(enc, 9, ratio);
    set_i32(enc, 10, q_start_pos);
    set_u32(enc, 11, block_size);
    set_u32(enc, 12, block_cols);
    enc.dispatch_threadgroups(
        (width.div_ceil(4), t as usize, 1),
        (32, 1, 1),
    );
}

/// Byte-offset candidate-selection dispatch for one pruned-indexer tile.
#[allow(clippy::too_many_arguments)]
fn encode_pruned_indexer_candidate_select_tile(
    enc: &mut ComputeEncoder<'_>,
    mla: &MlaDsaKernels,
    scores: &Buffer,
    blocks: &Buffer,
    blocks_offset_bytes: usize,
    out_idx: &Buffer,
    out_idx_offset_bytes: usize,
    t: u32,
    w: u32,
    block_cols: u32,
    topk: u32,
    block_size: u32,
) {
    if t == 0 || topk == 0 || block_size == 0 {
        return;
    }
    enc.set_pipeline(&mla.sparse_indexer_candidate_select);
    enc.set_buffer(0, scores, 0);
    enc.set_buffer(1, blocks, blocks_offset_bytes);
    enc.set_buffer(2, out_idx, out_idx_offset_bytes);
    set_u32(enc, 3, t);
    set_u32(enc, 4, w);
    set_u32(enc, 5, block_cols);
    set_u32(enc, 6, topk);
    set_u32(enc, 7, block_size);
    enc.dispatch_threadgroups((t as usize, 1, 1), (256, 1, 1));
}

/// Dispatch Layer-20 candidate-block maxima top-k using the 2-pass multi-TG
/// path whenever `n_blocks >= 64` and `t * n_blocks` fits in
/// [`LayerScratch::cand_block_max`], falling back to the single-pass kernel
/// otherwise.
#[allow(clippy::too_many_arguments)]
fn encode_candidate_blocks_force_tail_at(
    enc: &mut ComputeEncoder<'_>,
    mla: &MlaDsaKernels,
    s: &LayerScratch,
    scores: &Buffer,
    out_blocks: &Buffer,
    out_blocks_offset_bytes: usize,
    t: u32,
    m: u32,
    block_cols: u32,
    block_size: u32,
    ratio: u32,
    q_start_pos: i32,
    force_tail_start: u32,
) {
    if t == 0 || m == 0 || block_cols == 0 || block_size == 0 {
        return;
    }
    let n_blocks = m.div_ceil(block_size) as usize;
    if n_blocks >= 64
        && (t as usize).saturating_mul(n_blocks) <= s.cand_block_max_floats
    {
        mla.sparse_indexer_candidate_blocks_2pass_force_tail_at(
            enc,
            scores,
            &s.cand_block_max,
            out_blocks,
            out_blocks_offset_bytes,
            t,
            m,
            block_cols,
            block_size,
            ratio,
            q_start_pos,
            force_tail_start,
        );
    } else {
        mla.sparse_indexer_candidate_blocks_force_tail_at(
            enc,
            scores,
            out_blocks,
            out_blocks_offset_bytes,
            t,
            m,
            block_cols,
            block_size,
            ratio,
            q_start_pos,
            force_tail_start,
        );
    }
}

/// Conservative upper bound on the number of indirect dispatch slots remaining
/// in the current speculative command buffer after `slot_start`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spec_tail_slot_bound(
    slot_start: u32,
    num_hidden_layers: usize,
    log_layer_idx: u32,
    rows: usize,
    max_pos: usize,
    idx_scores_capacity: usize,
    batch_reqs: usize,
    tree_len: usize,
    bos_rows: usize,
) -> u32 {
    let max_tail = (MAX_SPEC_INDIRECT_SLOTS as u32).saturating_sub(slot_start);
    let li = log_layer_idx as usize;
    if li >= num_hidden_layers {
        return max_tail;
    }
    let rem_after_cur = num_hidden_layers.saturating_sub(li + 1);
    let max_future_m = max_pos.saturating_add(rows).saturating_add(2);
    let max_tiles = if rows == 0 {
        1
    } else {
        let tile = indexer_tile_rows(rows, max_future_m, idx_scores_capacity).max(1);
        rows.div_ceil(tile)
    };
    let tree_extra = if tree_len > 0 { rows } else { 0 };
    let batch_extra = if batch_reqs > 1 {
        batch_reqs.saturating_mul(20)
    } else {
        0
    };
    let slots_per_layer = 64usize
        .saturating_add(batch_extra)
        .saturating_add(max_tiles.saturating_mul(4))
        .saturating_add(tree_extra)
        .saturating_add(bos_rows);
    // Current layer phase 2 (<= 16 slots) + remaining layers + final
    // head/sampling tail (<= 64 slots).
    let bound = rem_after_cur
        .saturating_mul(slots_per_layer)
        .saturating_add(80);
    bound.min(max_tail as usize) as u32
}

/// Partition `unique_experts` into resident-first waves where every wave
/// contains at most `capacity` unique experts.
///
/// Wave 0 contains all experts in `unique_experts` that are currently
/// resident (causing zero misses and zero evictions). Remaining non-resident
/// experts are split into subsequent waves of at most `capacity` experts.
///
/// When `unique_experts.len() <= capacity` all experts fit in the pool at once
/// and a single wave is returned.
pub fn partition_resident_first_waves(
    unique_experts: &[u16],
    is_resident: impl Fn(u16) -> bool,
    capacity: usize,
) -> Vec<Vec<u16>> {
    if unique_experts.is_empty() || capacity == 0 {
        return Vec::new();
    }
    if unique_experts.len() <= capacity {
        return vec![unique_experts.to_vec()];
    }
    let mut resident = Vec::new();
    let mut cold = Vec::new();
    for &e in unique_experts {
        if is_resident(e) {
            resident.push(e);
        } else {
            cold.push(e);
        }
    }
    if cold.is_empty() {
        return vec![unique_experts.to_vec()];
    }
    let mut waves = Vec::new();
    for chunk in resident.chunks(capacity) {
        waves.push(chunk.to_vec());
    }
    for chunk in cold.chunks(capacity) {
        waves.push(chunk.to_vec());
    }
    waves
}

/// Deduplicate routed expert ids in O(r) while preserving first-occurrence
/// order. Uses a 384-entry seen table for the real model shape and falls back
/// to a linear scan only when an id exceeds that table (larger synthetic
/// expert counts or malformed GPU output).
pub(crate) fn dedup_expert_ids(routed: &[u32]) -> Vec<u16> {
    const FAST_EXPERTS: usize = 384;
    if routed.iter().all(|&e| (e as usize) < FAST_EXPERTS) {
        let mut seen = [false; FAST_EXPERTS];
        let mut unique = Vec::with_capacity(routed.len().min(FAST_EXPERTS));
        for &e in routed {
            let id = e as u16;
            let idx = id as usize;
            if !seen[idx] {
                seen[idx] = true;
                unique.push(id);
            }
        }
        unique
    } else {
        let mut unique: Vec<u16> = Vec::with_capacity(routed.len());
        for &e in routed {
            let id = e as u16;
            if !unique.contains(&id) {
                unique.push(id);
            }
        }
        unique
    }
}

/// Pack `(tok, orig_route, slot)` triples into `<= 8`-route expert groups
/// matching the exact memory layout of `group_routes_by_expert` in `ops.metal`.
///
/// Returns `(num_groups, grp_expert, grp_count, grp_tokens, grp_routes)`.
pub fn pack_routes_into_groups(
    routes: &[(u32, u32, u32)],
) -> (usize, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut by_slot: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut slot_order: Vec<u32> = Vec::new();
    for &(tok, orig_route, slot) in routes {
        let entry = by_slot.entry(slot).or_default();
        if entry.is_empty() {
            slot_order.push(slot);
        }
        entry.push((tok, orig_route));
    }
    let mut grp_expert = Vec::new();
    let mut grp_count = Vec::new();
    let mut grp_tokens = Vec::new();
    let mut grp_routes = Vec::new();
    for slot in slot_order {
        let list = &by_slot[&slot];
        for chunk in list.chunks(8) {
            grp_expert.push(slot);
            grp_count.push(chunk.len() as u32);
            for q in 0..8usize {
                if let Some(&(tok, orig_route)) = chunk.get(q) {
                    grp_tokens.push(tok);
                    grp_routes.push(orig_route);
                } else {
                    grp_tokens.push(0);
                    grp_routes.push(0);
                }
            }
        }
    }
    let num_groups = grp_expert.len();
    (num_groups, grp_expert, grp_count, grp_tokens, grp_routes)
}

/// Pack `(tok, orig_route, slot)` triples into `<= 32`-route expert groups
/// for the stride-32 grouped MXFP4 NAX kernels.
///
/// Returns `(num_groups, grp_expert, grp_count, grp_tokens, grp_routes)`.
pub fn pack_routes_into_groups32(
    routes: &[(u32, u32, u32)],
) -> (usize, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut by_slot: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut slot_order: Vec<u32> = Vec::new();
    for &(tok, orig_route, slot) in routes {
        let entry = by_slot.entry(slot).or_default();
        if entry.is_empty() {
            slot_order.push(slot);
        }
        entry.push((tok, orig_route));
    }
    let mut grp_expert = Vec::new();
    let mut grp_count = Vec::new();
    let mut grp_tokens = Vec::new();
    let mut grp_routes = Vec::new();
    for slot in slot_order {
        let list = &by_slot[&slot];
        for chunk in list.chunks(32) {
            grp_expert.push(slot);
            grp_count.push(chunk.len() as u32);
            for q in 0..32usize {
                if let Some(&(tok, orig_route)) = chunk.get(q) {
                    grp_tokens.push(tok);
                    grp_routes.push(orig_route);
                } else {
                    grp_tokens.push(0);
                    grp_routes.push(0);
                }
            }
        }
    }
    let num_groups = grp_expert.len();
    (num_groups, grp_expert, grp_count, grp_tokens, grp_routes)
}

/// Logical grouped-route metadata bank inside [`LayerScratch`].
///
/// `Primary` is Bank 0 (`grp_*`), shared by prefill and the legacy decode
/// fallback. `MissAdmit` and `MissProb` are fixed-size decode-only banks
/// (Banks 1 and 2) that let the resident-hit, admitted-miss, and probation-miss
/// GPU phases be committed back-to-back without CPU pipeline drains.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GroupedRouteBank {
    Primary,
    MissAdmit,
    MissProb,
}

fn grouped_bank_mut(
    s: &mut LayerScratch,
    bank: GroupedRouteBank,
) -> (&mut Buffer, &mut Buffer, &mut Buffer, &mut Buffer) {
    match bank {
        GroupedRouteBank::Primary => (
            &mut s.grp_expert,
            &mut s.grp_count,
            &mut s.grp_tokens,
            &mut s.grp_routes,
        ),
        GroupedRouteBank::MissAdmit => (
            &mut s.miss_admit_grp_expert,
            &mut s.miss_admit_grp_count,
            &mut s.miss_admit_grp_tokens,
            &mut s.miss_admit_grp_routes,
        ),
        GroupedRouteBank::MissProb => (
            &mut s.miss_prob_grp_expert,
            &mut s.miss_prob_grp_count,
            &mut s.miss_prob_grp_tokens,
            &mut s.miss_prob_grp_routes,
        ),
    }
}

fn grouped_bank(
    s: &LayerScratch,
    bank: GroupedRouteBank,
) -> (&Buffer, &Buffer, &Buffer, &Buffer) {
    match bank {
        GroupedRouteBank::Primary => (
            &s.grp_expert,
            &s.grp_count,
            &s.grp_tokens,
            &s.grp_routes,
        ),
        GroupedRouteBank::MissAdmit => (
            &s.miss_admit_grp_expert,
            &s.miss_admit_grp_count,
            &s.miss_admit_grp_tokens,
            &s.miss_admit_grp_routes,
        ),
        GroupedRouteBank::MissProb => (
            &s.miss_prob_grp_expert,
            &s.miss_prob_grp_count,
            &s.miss_prob_grp_tokens,
            &s.miss_prob_grp_routes,
        ),
    }
}

fn grouped_bank_capacity(s: &LayerScratch, bank: GroupedRouteBank) -> usize {
    match bank {
        GroupedRouteBank::Primary => s.max_group_capacity,
        GroupedRouteBank::MissAdmit | GroupedRouteBank::MissProb => {
            DECODE_MISS_BANK_MAX_ROUTES
        }
    }
}

fn write_grouped_routes_to_bank(
    expert: &mut Buffer,
    count: &mut Buffer,
    tokens: &mut Buffer,
    routes: &mut Buffer,
    num_groups: usize,
    ge: &[u32],
    gc: &[u32],
    gt: &[u32],
    gr: &[u32],
) {
    let n4 = num_groups * 4;
    expert.as_bytes_mut()[..n4].copy_from_slice(bytemuck::cast_slice(ge));
    count.as_bytes_mut()[..n4].copy_from_slice(bytemuck::cast_slice(gc));
    let n32 = num_groups * 8 * 4;
    tokens.as_bytes_mut()[..n32].copy_from_slice(bytemuck::cast_slice(gt));
    routes.as_bytes_mut()[..n32].copy_from_slice(bytemuck::cast_slice(gr));
}

fn write_grouped_routes_to_scratch(
    s: &mut LayerScratch,
    num_groups: usize,
    ge: &[u32],
    gc: &[u32],
    gt: &[u32],
    gr: &[u32],
) {
    write_grouped_routes_to_bank(
        &mut s.grp_expert,
        &mut s.grp_count,
        &mut s.grp_tokens,
        &mut s.grp_routes,
        num_groups,
        ge,
        gc,
        gt,
        gr,
    );
}

fn write_grouped_routes_to_scratch32(
    s: &mut LayerScratch,
    num_groups: usize,
    ge: &[u32],
    gc: &[u32],
    gt: &[u32],
    gr: &[u32],
) {
    let n4 = num_groups * 4;
    s.grp_expert.as_bytes_mut()[..n4].copy_from_slice(bytemuck::cast_slice(ge));
    s.grp_count.as_bytes_mut()[..n4].copy_from_slice(bytemuck::cast_slice(gc));
    let nbytes = num_groups * 32 * 4;
    s.grp_tokens.as_bytes_mut()[..nbytes]
        .copy_from_slice(bytemuck::cast_slice(gt));
    s.grp_routes.as_bytes_mut()[..nbytes]
        .copy_from_slice(bytemuck::cast_slice(gr));
}

fn stage_overlapped_grouped_routes(
    s: &mut LayerScratch,
    bank: GroupedRouteBank,
    routes: &[(u32, u32, u32)],
    what: &str,
    layer_idx: usize,
) -> Result<usize> {
    let (num_groups, ge, gc, gt, gr) = pack_routes_into_groups(routes);
    let capacity = grouped_bank_capacity(s, bank);
    if num_groups > capacity {
        bail!(
            "{what} grouped route count {num_groups} exceeds bank capacity {capacity} (layer {layer_idx})"
        );
    }
    if num_groups > 0 {
        let (be, bc, bt, br) = grouped_bank_mut(s, bank);
        write_grouped_routes_to_bank(be, bc, bt, br, num_groups, &ge, &gc, &gt, &gr);
    }
    Ok(num_groups)
}

#[allow(clippy::too_many_arguments)]
fn encode_overlapped_grouped_phase(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    scratch: &LayerScratch,
    bank: GroupedRouteBank,
    t: usize,
    d: u32,
    inter: u32,
    topk: u32,
    num_groups: usize,
    w1_w: &Buffer,
    w1_s: &Buffer,
    w3_w: &Buffer,
    w3_s: &Buffer,
    w2_w: &Buffer,
    w2_s: &Buffer,
    e: u32,
    swiglu_limit: f32,
    packed: bool,
    include_combine: bool,
) {
    let s = scratch;
    let (grp_expert, grp_count, grp_tokens, grp_routes) = grouped_bank(s, bank);
    encode_expert_gate_up_grouped(
        enc,
        kernels,
        &s.xq,
        w1_w,
        w1_s,
        w3_w,
        w3_s,
        grp_expert,
        grp_count,
        grp_tokens,
        grp_routes,
        &s.gate_w,
        &s.routed_gate_up,
        t as u32,
        inter,
        d,
        e,
        num_groups as u32,
        swiglu_limit,
        packed,
    );
    enc.memory_barrier_buffers();
    encode_expert_down_grouped(
        enc,
        kernels,
        &s.routed_gate_up,
        w2_w,
        w2_s,
        grp_expert,
        grp_count,
        grp_routes,
        &s.routed_down,
        d,
        inter,
        e,
        num_groups as u32,
        packed,
    );
    enc.memory_barrier_buffers();
    if include_combine {
        kernels.moe_combine_hc_post_bf16(
            enc,
            &s.routed_down,
            &s.shared_out,
            &s.h,
            &s.mix_post,
            &s.mix_comb,
            &s.h,
            t as u32,
            topk,
            d,
        );
        enc.memory_barrier_buffers();
    }
}

/// Returns true when a decode batch of `r = t * topk` routes fits in the
/// dedicated decode-miss metadata banks, enabling the non-blocking three-bank
/// pipeline. Each `<= 8`-route group contains at least one route, so the number
/// of groups is at most `r`; `r <= max_bank_routes` therefore guarantees every
/// phase fits both the per-group metadata and stride-8 token/route arrays.
/// Oversized batches fall back to the legacy single-bank blocking path.
fn can_use_multibank_miss_pipeline(r: usize, max_bank_routes: usize) -> bool {
    r <= max_bank_routes
}

/// Returns whether decode probation routing is enabled via
/// `BF_DECODE_PROBATION` (`"0"` disables it). Cached once per process so the
/// decode miss hot path performs no environment lookup.
fn decode_probation_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BF_DECODE_PROBATION").ok().as_deref() != Some("0"))
}

/// Maximum expert id tracked inline by [`ExpertMembership`].
const EXPERT_MEMBERSHIP_INLINE_LIMIT: usize = 512;

/// Stack-allocated expert-id membership set for the decode miss hot path.
/// Expert ids `< 512` use a fixed inline bool table (zero heap allocation);
/// larger ids fall back to a lazily allocated `HashSet`.
struct ExpertMembership {
    small: [bool; EXPERT_MEMBERSHIP_INLINE_LIMIT],
    large: Option<HashSet<u16>>,
}

impl ExpertMembership {
    fn new() -> Self {
        Self {
            small: [false; EXPERT_MEMBERSHIP_INLINE_LIMIT],
            large: None,
        }
    }

    fn insert(&mut self, expert: u16) {
        let idx = expert as usize;
        if idx < EXPERT_MEMBERSHIP_INLINE_LIMIT {
            self.small[idx] = true;
        } else {
            self.large.get_or_insert_with(HashSet::new).insert(expert);
        }
    }

    fn contains(&self, expert: u16) -> bool {
        let idx = expert as usize;
        if idx < EXPERT_MEMBERSHIP_INLINE_LIMIT {
            self.small[idx]
        } else {
            self.large.as_ref().is_some_and(|set| set.contains(&expert))
        }
    }
}

/// Maximum number of indirect dispatch slots recorded in one speculative
/// command buffer (`8192 * 12 = 96 KiB`).
pub const MAX_SPEC_INDIRECT_SLOTS: usize = 8192;

/// Maximum number of token rows representable in the persistent sparse target
/// top-p buffers (`64 * 1024` entries each).
pub const MAX_SPARSE_TARGET_ROWS: usize = 64;

/// Pre-allocated activation scratch shared across layers and DSpark stages.
pub struct LayerScratch {
    pub max_rows: usize,
    pub max_comp: usize,
    pub max_topk: usize,
    /// Maximum number of `<= 8`-route expert groups the grouped MoE scratch
    /// buffers can hold (covers a full prefill chunk of `rows * max_topk`).
    pub max_group_capacity: usize,
    /// Maximum number of `<= 32`-route expert groups the stride-32 grouped MoE
    /// scratch buffers can hold.
    pub max_group32_capacity: usize,
    /// Number of `f32` elements allocated in [`Self::idx_scores`] (capped at
    /// [`MAX_IDX_SCORE_FLOATS`]).
    pub idx_scores_capacity: usize,

    pub h: Buffer,
    pub pre: Buffer,
    pub token_ids: Buffer,
    /// Per-token `u8` image mask (`1` = image token) for the active chunk.
    pub image_mask: Buffer,
    /// When true, layers use `image_mask` for vision-aware MoE/Engram paths.
    pub image_mask_active: bool,
    /// Active row indices in the current chunk/batch that sit at token position
    /// `0` (BOS), populated during attention encoding so MoE routing keeps
    /// unmodified gate bias on BOS rows and guarded `bias_no_bos` on `pos > 0`.
    bos_rows: Vec<usize>,
    pub mix_pre: Buffer,
    pub mix_post: Buffer,
    pub mix_comb: Buffer,
    pub x: Buffer,
    pub xq: Buffer,

    pub query_lora: Buffer,
    pub kv_input: Buffer,
    pub qr: Buffer,
    pub qr_q: Buffer,
    pub q_proj: Buffer,
    pub q_rope: Buffer,
    pub kv_norm: Buffer,
    pub kv_rope: Buffer,
    pub local_work: Buffer,
    pub attn_out: Buffer,
    pub attn_out_rope: Buffer,
    pub attn_out_q: Buffer,
    pub wo_a_out: Buffer,
    pub wo_a_out_q: Buffer,
    pub attn_sub: Buffer,

    pub comp_kv_raw: Buffer,
    pub comp_gate_raw: Buffer,
    pub comp_kv_all: Buffer,
    pub comp_gate_all: Buffer,
    pub comp_latent: Buffer,
    pub comp_rope: Buffer,

    pub idx_q_proj: Buffer,
    pub idx_q_rope: Buffer,
    pub idx_weights_bf16: Buffer,
    pub idx_weights: Buffer,
    pub idx_k_raw: Buffer,
    pub idx_k_norm: Buffer,
    pub idx_k_rope: Buffer,
    pub idx_scores: Buffer,

    pub engram_rows: Buffer,
    pub engram_rows_by_table: [Buffer; 2],
    engram_staged: [bool; 2],
    pub engram_dequant: Buffer,
    pub engram_flat_q: Buffer,
    pub engram_wkv_out: Buffer,

    pub gate_idx: Buffer,
    pub gate_w: Buffer,
    pub gate_scores: Buffer,
    pub route_token_idx: Buffer,
    pub route_identity: Buffer,
    pub route_expert_idx: Buffer,
    pub grp_expert: Buffer,
    pub grp_count: Buffer,
    pub grp_tokens: Buffer,
    pub grp_routes: Buffer,
    /// Bank 1: grouped-route metadata for admitted decode misses.
    pub miss_admit_grp_expert: Buffer,
    pub miss_admit_grp_count: Buffer,
    pub miss_admit_grp_tokens: Buffer,
    pub miss_admit_grp_routes: Buffer,
    /// Bank 2: grouped-route metadata for probation decode misses.
    pub miss_prob_grp_expert: Buffer,
    pub miss_prob_grp_count: Buffer,
    pub miss_prob_grp_tokens: Buffer,
    pub miss_prob_grp_routes: Buffer,
    pub routed_gate_up: Buffer,
    pub routed_down: Buffer,
    pub shared_gate_up: Buffer,
    pub shared_out: Buffer,
    pub ffn_out: Buffer,
    pub hc_partials: Buffer,
    pub spec_miss_layer: Buffer,
    pub spec_gate_log: Buffer,
    /// Indirect dispatch argument triples for speculative mid-CB abort.
    pub spec_indirect_args: Buffer,
    /// Total number of recorded indirect slots for the active command buffer.
    pub spec_indirect_total: Buffer,
    /// Scratch output for GPU greedy argmax (`u32` per row).
    pub argmax_out: Buffer,
    /// Sparse target extraction token ids `[MAX_SPARSE_TARGET_ROWS, TARGET_SPARSE_P_N]`.
    pub sparse_target_ids: Buffer,
    /// Sparse target extraction probabilities `[MAX_SPARSE_TARGET_ROWS, TARGET_SPARSE_P_N]`.
    pub sparse_target_probs: Buffer,
    /// Sparse target extraction surviving counts `[MAX_SPARSE_TARGET_ROWS]`.
    pub sparse_target_len: Buffer,
    /// Sparse target extraction exactness flags `[MAX_SPARSE_TARGET_ROWS]`
    /// (`1` = exact inside top-1024, `0` = CPU full-vocab fallback required).
    pub sparse_target_exact: Buffer,

    pub cos_main: Buffer,
    pub sin_main: Buffer,
    pub cos_comp_tok: Buffer,
    pub sin_comp_tok: Buffer,
    pub cos_comp: Buffer,
    pub sin_comp: Buffer,
    pub cos_comp_r1: Buffer,
    pub sin_comp_r1: Buffer,
    rope_main_key: Option<(i64, usize)>,
    rope_comp_tok_key: Option<(i64, usize)>,
    rope_comp_key: Option<(usize, usize, usize)>,
    rope_comp_r1_key: Option<(usize, usize)>,
    routes_key: Option<(usize, usize)>,

    pub dspark_main_q: Buffer,
    pub dspark_main_proj: Buffer,
    pub dspark_main_norm: Buffer,
    pub dspark_ctx_kv: Buffer,
    pub dspark_draft_kv: Buffer,
    pub dspark_kv_work: Buffer,
    pub markov_embed: Buffer,
    pub dspark_prop_hidden: Buffer,
    pub dspark_prop_logits: Buffer,
    pub markov_bias: Buffer,
    pub markov_confidence: Buffer,

    // ---- Speculative-tree verify metadata & staging -----------------------
    /// `T` ancestor-or-self bitmasks (`u32`) for the active tree step.
    pub tree_mask: Buffer,
    /// `T` absolute logical positions (`i32`) = `start_pos + depth[q]`.
    pub tree_pos: Buffer,
    /// Ratio-2 compressed-key visibility masks indexed by `pending_len & 1`
    /// (`u32` per node): bit `j` is set iff node `j` is a completing
    /// ancestor-or-self of query node `q`.
    pub tree_comp_mask: [Buffer; 2],
    /// Per-node single-row mask buffers for per-node sparse tree dispatches.
    pub tree_mask_nodes: Vec<Buffer>,
    /// Compact `[local window prefix | all T tree raw KV rows]` buffer for
    /// bit-identical batched sparse tree attention.
    pub tree_kv_local: Buffer,
    /// Pair staging `[2, T, D]` for ratio-2 tree compressed keys.
    pub tree_comp_kv_all: Buffer,
    pub tree_comp_gate_all: Buffer,
    pub tree_comp_latent: Buffer,
    pub tree_comp_rope: Buffer,
    pub tree_comp_bf16: Buffer,
    pub tree_idx_k_raw: Buffer,
    pub tree_idx_k_norm: Buffer,
    pub tree_idx_k_rope: Buffer,
    /// Non-zero while encoding a non-mutating tree-verify forward (`T` rows).
    pub tree_len: usize,

    // ---- Distributed EP indirect dispatch arguments -----------------------
    /// Indirect dispatch args `(grid_x, num_groups, 1)` for EP-sharded gate/up.
    pub ep_indirect_gu: Buffer,
    /// Indirect dispatch args `(grid_x, num_groups, 1)` for EP-sharded down.
    pub ep_indirect_dn: Buffer,
    /// FP32 `[rows, d]` sub-layer accumulator for lossless FP32 AllReduce
    /// across TP=2 Attention (`wo_b`) and EP=2 MoE (`moe_combine`).
    pub dist_sub_f32: Buffer,
    /// Single-CB Fast-Sync GPU->CPU sequence counter (64 B cache-line isolated).
    pub fast_sync_gpu_seq: Buffer,
    /// Single-CB Fast-Sync CPU->GPU sequence counter (64 B cache-line isolated).
    pub fast_sync_cpu_seq: Buffer,
    /// Single-CB Fast-Sync timeout / error abort flag (64 B cache-line isolated).
    pub fast_sync_timeout: Buffer,
    /// Reusable FP32 partials scratch for Split-K `M = 2..=8` MXFP8 verify GEMMs
    /// (`[split_k, T, N]`, sized via [`DeepSeekKernels::mxfp8_linear_splitk_partial_bytes`]).
    pub splitk_partials: Buffer,
    /// Allocated byte capacity of [`Self::splitk_partials`].
    pub splitk_partials_bytes: usize,
    /// Reusable FP32 O partials for Split-K FlashDecoding MLA
    /// (`[FLASH_MLA_MAX_ST, H, HD]`).
    pub flash_mla_o_partials: Buffer,
    /// Reusable `float2` `(max, denom)` partials for Split-K FlashDecoding MLA
    /// (`[FLASH_MLA_MAX_ST, H]`).
    pub flash_mla_lse_partials: Buffer,
    /// Reusable FP32 block-maxima scratch for 2-pass multi-TG candidate-block
    /// pruning (`[min(max_rows, 16), ceil(max_comp / block_size)]`).
    pub cand_block_max: Buffer,
    /// Allocated FP32 element capacity of [`Self::cand_block_max`].
    pub cand_block_max_floats: usize,
}

impl LayerScratch {
    pub fn new(
        device: &Device,
        cfg: &DeepSeekV41TextConfig,
        max_rows: usize,
        max_comp: usize,
    ) -> Result<Self> {
        Self::new_with_distributed(device, cfg, max_rows, max_comp, false)
    }

    pub fn new_with_distributed(
        device: &Device,
        cfg: &DeepSeekV41TextConfig,
        max_rows: usize,
        max_comp: usize,
        distributed: bool,
    ) -> Result<Self> {
        let max_rows = max_rows.max(1);
        let max_comp = max_comp.max(1);
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let h = cfg.num_attention_heads;
        let hd = cfg.head_dim;
        let q = cfg.q_lora_rank;
        let og = cfg.o_groups;
        let o = cfg.o_lora_rank;
        let inter = cfg.moe_intermediate_size;
        let idxh = cfg.index_n_heads;
        let idxd = cfg.index_head_dim;
        let max_topk = cfg
            .num_experts_per_tok
            .max(cfg.dspark_num_experts_per_tok)
            .max(1);
        let rows = max_rows;
        let rows1 = max_rows + 1;
        let max_group_capacity = (rows * max_topk).max(MAX_GROUP_R);
        let group_words = (rows * max_topk + 32 * cfg.n_routed_experts.max(1))
            .max(max_group_capacity * 8);
        let group_bytes = group_words * 4;
        let max_group32_capacity = group_bytes / (32 * 4);
        let decode_miss_bank_meta_bytes = DECODE_MISS_BANK_MAX_ROUTES * 4;
        let decode_miss_bank_route_bytes = DECODE_MISS_BANK_MAX_ROUTES * 8 * 4;
        let engram_depth = cfg.engram_max_ngram_size.saturating_sub(1);
        let engram_rpt = (engram_depth * cfg.engram_n_heads).max(1);
        let engram_in = (engram_rpt * cfg.engram_head_dim).max(1);
        let rd_half = (cfg.qk_rope_head_dim / 2).max(1);
        let win = cfg.sliding_window.max(1);
        let block = cfg.dspark_block_size.max(1);
        let batches = (max_rows / block).max(1);
        let kv_work_rows = max_rows + batches * win;
        let markov_rank = cfg.dspark_markov_rank.max(1);
        let target_layers = cfg.dspark_target_layer_ids.len().max(1).max(3);
        let idx_scores_capacity = rows
            .saturating_mul(max_comp)
            .min(MAX_IDX_SCORE_FLOATS)
            .max(max_comp)
            .max(1);
        let splitk_max_n = d
            .max(q)
            .max(hd)
            .max(h * hd)
            .max(inter)
            .max(idxh * idxd)
            .max(1);
        let splitk_partials_bytes = DeepSeekKernels::mxfp8_linear_splitk_partial_bytes(
            SPLITK_VERIFY_MAX_T,
            splitk_max_n as u32,
            SPLITK_VERIFY_MAX_K_SPLITS,
        );
        let flash_mla_o_bytes = DeepSeekKernels::sparse_mla_flash_o_partial_bytes(
            h as u32,
            hd as u32,
        );
        let flash_mla_lse_bytes =
            DeepSeekKernels::sparse_mla_flash_lse_partial_bytes(h as u32);
        let cand_block_size = cfg.candidate_block_size;
        let cand_block_max_floats = if cand_block_size > 0 {
            rows.min(16)
                .saturating_mul(max_comp.div_ceil(cand_block_size).max(1))
        } else {
            0
        };
        let cand_block_max_bytes = cand_block_max_floats.saturating_mul(4).max(4);

        let mk = |bytes: usize| -> Result<Buffer> {
            Ok(device.new_buffer(bytes.max(1))?)
        };

        let mut token_ids = mk(rows * 4)?;
        let mut route_token_idx = mk(rows * max_topk * 4)?;
        let mut route_identity = mk(rows * max_topk * 4)?;
        // Host initial fill of static identity route arrays and token ids.
        {
            let ids = bytemuck::cast_slice_mut::<u8, u32>(token_ids.as_bytes_mut());
            for v in ids.iter_mut() {
                *v = 0;
            }
            let tok = bytemuck::cast_slice_mut::<u8, u32>(route_token_idx.as_bytes_mut());
            let ident = bytemuck::cast_slice_mut::<u8, u32>(route_identity.as_bytes_mut());
            for i in 0..rows * max_topk {
                tok[i] = 0;
                ident[i] = i as u32;
            }
        }

        Ok(Self {
            max_rows,
            max_comp,
            max_topk,
            max_group_capacity,
            max_group32_capacity,
            idx_scores_capacity,
            h: mk(rows * hc * d * 2)?,
            pre: mk(rows * hc * 4)?,
            token_ids,
            image_mask: mk(rows)?,
            image_mask_active: false,
            mix_pre: mk(rows * hc * 4)?,
            mix_post: mk(rows * hc * 4)?,
            mix_comb: mk(rows * hc * hc * 4)?,
            x: mk(rows * d * 2)?,
            xq: mk(rows * d * 2)?,

            query_lora: mk(rows * q * 2)?,
            kv_input: mk(rows * hd * 2)?,
            qr: mk(rows * q * 2)?,
            qr_q: mk(rows * q * 2)?,
            q_proj: mk(rows * h * hd * 2)?,
            q_rope: mk(rows * h * hd * 2)?,
            kv_norm: mk(rows * hd * 2)?,
            kv_rope: mk(rows * hd * 2)?,
            local_work: mk((rows + win) * hd * 2)?,
            attn_out: mk(rows * h * hd * 2)?,
            attn_out_rope: mk(rows * h * hd * 2)?,
            attn_out_q: mk(rows * h * hd * 2)?,
            wo_a_out: mk(rows * og * o * 2)?,
            wo_a_out_q: mk(rows * og * o * 2)?,
            attn_sub: mk(rows * d * 2)?,

            comp_kv_raw: mk(rows * hd * 2)?,
            comp_gate_raw: mk(rows * hd * 2)?,
            comp_kv_all: mk(rows1 * hd * 2)?,
            comp_gate_all: mk(rows1 * hd * 2)?,
            comp_latent: mk(rows1 * hd * 2)?,
            comp_rope: mk(rows1 * hd * 2)?,

            idx_q_proj: mk(rows * idxh * idxd * 2)?,
            idx_q_rope: mk(rows * idxh * idxd * 2)?,
            idx_weights_bf16: mk(rows * idxh * 2)?,
            idx_weights: mk(rows * idxh * 4)?,
            idx_k_raw: mk(rows1 * idxd * 2)?,
            idx_k_norm: mk(rows1 * idxd * 2)?,
            idx_k_rope: mk(rows1 * idxd * 2)?,
            idx_scores: mk(idx_scores_capacity * 4)?,

            engram_rows: mk(rows * engram_rpt * 264)?,
            engram_rows_by_table: [
                mk(rows * engram_rpt * 264)?,
                mk(rows * engram_rpt * 264)?,
            ],
            engram_staged: [false, false],
            engram_dequant: mk(rows * engram_in * 2)?,
            engram_flat_q: mk(rows * engram_in * 2)?,
            engram_wkv_out: mk(rows * d * (hc + 1) * 2)?,

            gate_idx: mk(rows * max_topk * 4)?,
            gate_w: mk(rows * max_topk * 4)?,
            gate_scores: mk(
                rows
                    * cfg
                        .n_routed_experts
                        .max(cfg.dspark_n_routed_experts)
                        .max(1)
                    * 4,
            )?,
            route_token_idx,
            route_identity,
            route_expert_idx: mk(rows * max_topk * 4)?,
            grp_expert: mk(max_group_capacity * 4)?,
            grp_count: mk(max_group_capacity * 4)?,
            grp_tokens: mk(group_bytes)?,
            grp_routes: mk(group_bytes)?,
            miss_admit_grp_expert: mk(decode_miss_bank_meta_bytes)?,
            miss_admit_grp_count: mk(decode_miss_bank_meta_bytes)?,
            miss_admit_grp_tokens: mk(decode_miss_bank_route_bytes)?,
            miss_admit_grp_routes: mk(decode_miss_bank_route_bytes)?,
            miss_prob_grp_expert: mk(decode_miss_bank_meta_bytes)?,
            miss_prob_grp_count: mk(decode_miss_bank_meta_bytes)?,
            miss_prob_grp_tokens: mk(decode_miss_bank_route_bytes)?,
            miss_prob_grp_routes: mk(decode_miss_bank_route_bytes)?,
            routed_gate_up: mk(rows * max_topk * inter * 2)?,
            routed_down: mk(rows * max_topk * d * 4)?,
            shared_gate_up: mk(rows * inter * 2)?,
            shared_out: mk(rows * d * 2)?,
            ffn_out: mk(rows * d * 2)?,
            // F32 [rows, 4 splits, 25 dots] (+5 slots for T==1 pre-norm sumsq).
            hc_partials: mk((rows * 100 + 5) * 4)?,
            spec_miss_layer: mk(4)?,
            spec_gate_log: mk(
                cfg.num_hidden_layers.max(1) * rows * max_topk * 4,
            )?,
            spec_indirect_args: mk(MAX_SPEC_INDIRECT_SLOTS * 12)?,
            spec_indirect_total: mk(4)?,
            argmax_out: mk(64usize.max(rows * 4))?,
            sparse_target_ids: mk(MAX_SPARSE_TARGET_ROWS * TARGET_SPARSE_P_N * 4)?,
            sparse_target_probs: mk(MAX_SPARSE_TARGET_ROWS * TARGET_SPARSE_P_N * 4)?,
            sparse_target_len: mk(MAX_SPARSE_TARGET_ROWS * 4)?,
            sparse_target_exact: mk(MAX_SPARSE_TARGET_ROWS * 4)?,

            cos_main: mk(rows * rd_half * 4)?,
            sin_main: mk(rows * rd_half * 4)?,
            cos_comp_tok: mk(rows * rd_half * 4)?,
            sin_comp_tok: mk(rows * rd_half * 4)?,
            cos_comp: mk(rows1 * rd_half * 4)?,
            sin_comp: mk(rows1 * rd_half * 4)?,
            cos_comp_r1: mk(rows1 * rd_half * 4)?,
            sin_comp_r1: mk(rows1 * rd_half * 4)?,
            rope_main_key: None,
            rope_comp_tok_key: None,
            rope_comp_key: None,
            rope_comp_r1_key: None,
            routes_key: None,

            dspark_main_q: mk(rows * target_layers * d * 2)?,
            dspark_main_proj: mk(rows * d * 2)?,
            dspark_main_norm: mk(rows * d * 2)?,
            dspark_ctx_kv: mk(rows * hd * 2)?,
            dspark_draft_kv: mk(rows * hd * 2)?,
            dspark_kv_work: mk(kv_work_rows * hd * 2)?,
            markov_embed: mk(rows * markov_rank * 2)?,
            dspark_prop_hidden: mk(block * d * 2)?,
            dspark_prop_logits: mk(block * cfg.vocab_size * 4)?,
            markov_bias: mk(cfg.vocab_size * 4)?,
            markov_confidence: mk(16)?,

            tree_mask: mk(VERIFY_RAW_MAX_ROWS * 4)?,
            tree_pos: mk(VERIFY_RAW_MAX_ROWS * 4)?,
            tree_comp_mask: [
                mk(VERIFY_RAW_MAX_ROWS * 4)?,
                mk(VERIFY_RAW_MAX_ROWS * 4)?,
            ],
            tree_mask_nodes: {
                let mut nodes = Vec::with_capacity(VERIFY_RAW_MAX_ROWS);
                for _ in 0..VERIFY_RAW_MAX_ROWS {
                    nodes.push(mk(16)?);
                }
                nodes
            },
            tree_kv_local: mk((win + VERIFY_RAW_MAX_ROWS) * hd * 2)?,
            tree_comp_kv_all: mk(2 * VERIFY_RAW_MAX_ROWS * hd * 2)?,
            tree_comp_gate_all: mk(2 * VERIFY_RAW_MAX_ROWS * hd * 2)?,
            tree_comp_latent: mk(VERIFY_RAW_MAX_ROWS * hd * 2)?,
            tree_comp_rope: mk(VERIFY_RAW_MAX_ROWS * hd * 2)?,
            tree_comp_bf16: mk(VERIFY_RAW_MAX_ROWS * hd * 2)?,
            tree_idx_k_raw: mk(VERIFY_RAW_MAX_ROWS * idxd * 2)?,
            tree_idx_k_norm: mk(VERIFY_RAW_MAX_ROWS * idxd * 2)?,
            tree_idx_k_rope: mk(VERIFY_RAW_MAX_ROWS * idxd * 2)?,
            tree_len: 0,
            ep_indirect_gu: mk(16)?,
            ep_indirect_dn: mk(16)?,
            dist_sub_f32: mk(if distributed { rows * d * 4 } else { 1 })?,
            fast_sync_gpu_seq: mk(if distributed { 64 } else { 1 })?,
            fast_sync_cpu_seq: mk(if distributed { 64 } else { 1 })?,
            fast_sync_timeout: mk(if distributed { 64 } else { 1 })?,
            splitk_partials: mk(splitk_partials_bytes)?,
            splitk_partials_bytes,
            flash_mla_o_partials: mk(flash_mla_o_bytes)?,
            flash_mla_lse_partials: mk(flash_mla_lse_bytes)?,
            cand_block_max: mk(cand_block_max_bytes)?,
            cand_block_max_floats,
            bos_rows: Vec::new(),
        })
    }

    /// Write the initial HC pre vector `[1, 0, 0, 0]` for `rows` tokens.
    pub fn fill_pre_identity(&mut self, rows: usize) {
        let data = bytemuck::cast_slice_mut::<u8, f32>(self.pre.as_bytes_mut());
        let hc = 4usize;
        for r in 0..rows.min(self.max_rows) {
            for i in 0..hc {
                data[r * hc + i] = if i == 0 { 1.0 } else { 0.0 };
            }
        }
    }

    /// Copy `tokens` into the scratch token-id buffer.
    pub fn fill_tokens(&mut self, tokens: &[u32]) {
        let data = bytemuck::cast_slice_mut::<u8, u32>(self.token_ids.as_bytes_mut());
        let n = tokens.len().min(self.max_rows);
        data[..n].copy_from_slice(&tokens[..n]);
    }

    /// Write the per-token image mask and activate vision-aware gating for the
    /// current chunk.
    pub fn set_image_mask(&mut self, mask: &[u8]) {
        let n = mask.len().min(self.max_rows);
        let dst = self.image_mask.as_bytes_mut();
        dst[..n].copy_from_slice(&mask[..n]);
        self.image_mask_active = true;
    }

    /// Disable vision-aware gating (text-only fast paths).
    pub fn clear_image_mask(&mut self) {
        self.image_mask_active = false;
    }

    /// Fill per-route token indices for `t * topk` routes.
    pub fn fill_routes(&mut self, t: usize, topk: usize) {
        if self.routes_key == Some((t, topk)) {
            return;
        }
        let tok = bytemuck::cast_slice_mut::<u8, u32>(self.route_token_idx.as_bytes_mut());
        let ident = bytemuck::cast_slice_mut::<u8, u32>(self.route_identity.as_bytes_mut());
        let r = t * topk;
        for i in 0..r {
            tok[i] = (i / topk) as u32;
            ident[i] = i as u32;
        }
        self.routes_key = Some((t, topk));
    }

    /// Clear per-chunk host staging state (RoPE table keys, Engram row staging,
    /// and static route fill key) before precomputing a new chunk.
    pub(crate) fn begin_chunk_staging(&mut self) {
        self.engram_staged = [false, false];
        self.rope_main_key = None;
        self.rope_comp_tok_key = None;
        self.rope_comp_key = None;
        self.rope_comp_r1_key = None;
        self.routes_key = None;
    }

    /// Stage packed 264-byte Engram rows into the table-specific staging buffer.
    pub(crate) fn stage_engram_rows(
        &mut self,
        table_index: usize,
        engram: &EngramWeights,
        row_ids: &[u64],
    ) -> Result<()> {
        self.stage_engram_rows_with_overlays(table_index, engram, row_ids, &[])
    }

    /// Stage packed 264-byte Engram rows using zero-copy prefetched overlays
    /// before consulting the 4-way cache (eliminates intra-superchunk 4-way
    /// conflict evictions).
    pub(crate) fn stage_engram_rows_with_overlays(
        &mut self,
        table_index: usize,
        engram: &EngramWeights,
        row_ids: &[u64],
        overlays: &[&bf_offload::engram_cache::EngramFlatRows],
    ) -> Result<()> {
        let buf = if table_index < 2 {
            &mut self.engram_rows_by_table[table_index]
        } else {
            &mut self.engram_rows
        };
        engram.fill_rows_with_overlays(row_ids, overlays, buf.as_bytes_mut())?;
        if table_index < 2 {
            self.engram_staged[table_index] = true;
        }
        Ok(())
    }

    /// Precompute the RoPE cos/sin tables needed by all layers for one chunk.
    pub(crate) fn precompute_rope_for_chunk(
        &mut self,
        cfg: &DeepSeekV41TextConfig,
        layers: &[DeepSeekLayerWeights],
        kv_caches: &[LayerKvCache],
        start_pos: usize,
        t: usize,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let positions: Vec<i64> =
            (0..t as i64).map(|i| start_pos as i64 + i).collect();
        fill_rope_table(
            &mut self.cos_main,
            &mut self.sin_main,
            &positions,
            false,
            cfg,
        )?;
        self.rope_main_key = Some((start_pos as i64, t));
        fill_rope_table(
            &mut self.cos_comp_tok,
            &mut self.sin_comp_tok,
            &positions,
            true,
            cfg,
        )?;
        self.rope_comp_tok_key = Some((start_pos as i64, t));

        let n_layers = layers.len().min(kv_caches.len());
        for i in 0..n_layers {
            let layer = &layers[i];
            if !layer.is_kv_source || layer.ratio == 0 {
                continue;
            }
            let cache = &kv_caches[i];
            let ratio = layer.ratio;
            let pending_len = if ratio > 1 {
                cache.pending_len.min(1)
            } else {
                0
            };
            let total = pending_len + t;
            let n_new = total / ratio;
            if n_new == 0 {
                continue;
            }
            let old_comp_len = cache.comp_len;
            let comp_positions: Vec<i64> = (0..n_new)
                .map(|j| ((old_comp_len + j) * ratio) as i64)
                .collect();
            if ratio == 1 {
                let key = (old_comp_len, n_new);
                if self.rope_comp_r1_key == Some(key) {
                    continue;
                }
                fill_rope_table(
                    &mut self.cos_comp_r1,
                    &mut self.sin_comp_r1,
                    &comp_positions,
                    true,
                    cfg,
                )?;
                self.rope_comp_r1_key = Some(key);
            } else {
                let key = (old_comp_len, n_new, ratio);
                if self.rope_comp_key == Some(key) {
                    continue;
                }
                fill_rope_table(
                    &mut self.cos_comp,
                    &mut self.sin_comp,
                    &comp_positions,
                    true,
                    cfg,
                )?;
                self.rope_comp_key = Some(key);
            }
        }
        Ok(())
    }

    /// Precompute every RoPE table needed by a non-mutating tree-verify step.
    ///
    /// Token query/key rows use each node's logical position
    /// `start_pos + depth[q]`. Compressed-row tables use the pair-start
    /// position for ratio-2 nodes (`start_pos + depth[q] - 1` for completing
    /// nodes, where `(pending_len + depth[q] + 1) % 2 == 0`) and the token
    /// position for ratio-1 rows.
    pub(crate) fn precompute_rope_for_tree(
        &mut self,
        cfg: &DeepSeekV41TextConfig,
        kv_caches: &[LayerKvCache],
        start_pos: usize,
        depths: &[u16],
    ) -> Result<()> {
        let t = depths.len();
        if t == 0 {
            return Ok(());
        }
        let positions: Vec<i64> = depths
            .iter()
            .map(|&d| start_pos as i64 + d as i64)
            .collect();
        fill_rope_table(
            &mut self.cos_main,
            &mut self.sin_main,
            &positions,
            false,
            cfg,
        )?;
        fill_rope_table(
            &mut self.cos_comp_tok,
            &mut self.sin_comp_tok,
            &positions,
            true,
            cfg,
        )?;
        fill_rope_table(
            &mut self.cos_comp_r1,
            &mut self.sin_comp_r1,
            &positions,
            true,
            cfg,
        )?;
        let pending: i64 = kv_caches
            .iter()
            .find(|c| c.layout.is_kv_source && c.layout.ratio > 1)
            .map(|c| c.pending_len.min(1) as i64)
            .unwrap_or(0);
        let comp_positions: Vec<i64> = depths
            .iter()
            .map(|&d| {
                let depth = d as i64;
                let pos = start_pos as i64 + depth;
                if (pending + depth + 1) % 2 == 0 {
                    (pos - 1).max(0)
                } else {
                    pos
                }
            })
            .collect();
        fill_rope_table(
            &mut self.cos_comp,
            &mut self.sin_comp,
            &comp_positions,
            true,
            cfg,
        )?;
        self.rope_main_key = None;
        self.rope_comp_tok_key = None;
        self.rope_comp_key = None;
        self.rope_comp_r1_key = None;
        Ok(())
    }

    /// Read the host-staged absolute tree query positions `[T]`.
    pub(crate) fn tree_positions_host(&self, t: usize) -> Result<Vec<i32>> {
        let bytes = self.tree_pos.as_bytes();
        if t > VERIFY_RAW_MAX_ROWS || bytes.len() < t * 4 {
            bail!("tree_pos buffer capacity exceeded");
        }
        let mut out = Vec::with_capacity(t);
        for i in 0..t {
            let o = i * 4;
            out.push(i32::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
            ]));
        }
        Ok(out)
    }

    /// Read the host-staged ancestor-or-self tree masks `[T]`.
    pub(crate) fn tree_masks_host(&self, t: usize) -> Result<Vec<u32>> {
        let bytes = self.tree_mask.as_bytes();
        if t > VERIFY_RAW_MAX_ROWS || bytes.len() < t * 4 {
            bail!("tree_mask buffer capacity exceeded");
        }
        let mut out = Vec::with_capacity(t);
        for i in 0..t {
            let o = i * 4;
            out.push(u32::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
            ]));
        }
        Ok(out)
    }

    /// Read the host-staged ratio-2 compressed-key visibility masks `[T]` for
    /// pending parity `parity`.
    pub(crate) fn tree_comp_masks_host(
        &self,
        parity: usize,
        t: usize,
    ) -> Result<Vec<u32>> {
        let bytes = self.tree_comp_mask[parity & 1].as_bytes();
        if t > VERIFY_RAW_MAX_ROWS || bytes.len() < t * 4 {
            bail!("tree_comp_mask buffer capacity exceeded");
        }
        let mut out = Vec::with_capacity(t);
        for i in 0..t {
            let o = i * 4;
            out.push(u32::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
            ]));
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// Hyper-connection weights for one sublayer (`hc_attn_*` or `hc_ffn_*`).
pub struct HcWeights {
    pub fn_w: Buffer,
    pub base: Buffer,
    pub scale: Buffer,
}

pub struct AttentionWeights {
    pub attn_sink: Buffer,
    pub wq_a_w: Buffer,
    pub wq_a_s: Buffer,
    pub q_norm: Buffer,
    pub wq_b_w: Buffer,
    pub wq_b_s: Buffer,
    pub wkv_w: Buffer,
    pub wkv_s: Buffer,
    pub kv_norm: Buffer,
    pub wo_a_w: Buffer,
    pub wo_b_w: Buffer,
    pub wo_b_s: Buffer,
}

pub struct SharedExpertWeights {
    pub w1_w: Buffer,
    pub w1_s: Buffer,
    pub w3_w: Buffer,
    pub w3_s: Buffer,
    pub w2_w: Buffer,
    pub w2_s: Buffer,
}

/// Bias penalty added to 1214 BOS-sink routed experts for non-BOS (`pos > 0`) tokens
/// (oMLX #6571 / SGLang #58929).
pub const BOS_SINK_BIAS_PENALTY: f32 = -1e4;

/// Exact table of 22 BOS-sink routed experts across 19 layers on the
/// `DeepSeek-V4.1-Flash-1214` (`40` layers, `384` routed experts) checkpoint.
/// Routing these experts for `pos > 0` corrupts ~30% of short prompts.
pub fn bos_sink_experts_1214(layer_idx: usize) -> Option<&'static [usize]> {
    match layer_idx {
        15 => Some(&[355]),
        16 => Some(&[3]),
        18 => Some(&[147]),
        20 => Some(&[180]),
        21 => Some(&[320]),
        22 => Some(&[121]),
        23 => Some(&[268]),
        24 => Some(&[339]),
        25 => Some(&[244]),
        26 => Some(&[170]),
        27 => Some(&[223]),
        28 => Some(&[7]),
        29 => Some(&[18, 243]),
        30 => Some(&[50]),
        31 => Some(&[370]),
        33 => Some(&[332]),
        34 => Some(&[344]),
        35 => Some(&[282, 316, 364]),
        37 => Some(&[290]),
        _ => None,
    }
}

/// Match standalone `1214` not adjacent to ASCII digits (equivalent to `(?<!\d)1214(?!\d)`).
fn contains_standalone_1214(s: &str) -> bool {
    let bytes = s.as_bytes();
    let needle = b"1214";
    if bytes.len() < needle.len() {
        return false;
    }
    for i in 0..=bytes.len() - needle.len() {
        if &bytes[i..i + needle.len()] == needle {
            let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
            let next_digit =
                i + needle.len() < bytes.len() && bytes[i + needle.len()].is_ascii_digit();
            if !prev_digit && !next_digit {
                return true;
            }
        }
    }
    false
}

fn should_enable_bos_sink_guard_with_env(
    model_dir: &Path,
    cfg: &DeepSeekV41TextConfig,
    env_override: Option<&str>,
) -> bool {
    match env_override.map(str::trim) {
        Some("0") => return false,
        Some("1") => return true,
        _ => {}
    }
    if cfg.num_hidden_layers != 40 || cfg.n_routed_experts != 384 {
        return false;
    }
    let name_matches = |p: &Path| -> bool {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(contains_standalone_1214)
    };
    if name_matches(model_dir) {
        return true;
    }
    // HuggingFace cache layout: `.../models--<org>--<repo-1214>/snapshots/<rev>`
    if let Some(parent) = model_dir.parent() {
        if parent.file_name().and_then(|n| n.to_str()) == Some("snapshots")
            && parent.parent().is_some_and(name_matches)
        {
            return true;
        }
        if model_dir.file_name().and_then(|n| n.to_str()) == Some("snapshots")
            && name_matches(parent)
        {
            return true;
        }
    }
    false
}

/// Decide whether to enable the DeepSeek-V4.1-1214 BOS-sink expert routing guard.
///
/// Respects `BF_BOS_SINK_GUARD` (`"0"` disables, `"1"` forces on). Otherwise
/// auto-enables when `cfg.num_hidden_layers == 40 && cfg.n_routed_experts == 384`
/// and the model directory name (or HuggingFace repo parent above `snapshots/`)
/// contains standalone `1214`.
pub fn should_enable_bos_sink_guard(model_dir: &Path, cfg: &DeepSeekV41TextConfig) -> bool {
    let env_val = std::env::var("BF_BOS_SINK_GUARD").ok();
    should_enable_bos_sink_guard_with_env(model_dir, cfg, env_val.as_deref())
}

fn build_bos_sink_guarded_bias(
    dev: &Device,
    src: &Buffer,
    sink_experts: &[usize],
) -> Result<Buffer> {
    let raw = src.as_bytes();
    if raw.len() % std::mem::size_of::<f32>() != 0 {
        bail!(
            "gate bias buffer byte length {} is not a multiple of 4 (expected f32)",
            raw.len()
        );
    }
    let mut vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let vals_len = vals.len();
    for &expert_idx in sink_experts {
        let slot = vals.get_mut(expert_idx).ok_or_else(|| {
            anyhow!(
                "BOS-sink expert index {expert_idx} out of bounds for gate bias length {vals_len}"
            )
        })?;
        *slot += BOS_SINK_BIAS_PENALTY;
    }
    Ok(dev.new_buffer_with_bytes(bytemuck::cast_slice(&vals))?)
}

pub struct GateWeights {
    pub weight: Buffer,
    pub bias: Buffer,
    pub bias_vl: Option<Buffer>,
    pub bias_no_bos: Option<Buffer>,
    pub bias_vl_no_bos: Option<Buffer>,
}

impl GateWeights {
    /// Populate `bias_no_bos` (and `bias_vl_no_bos` when `bias_vl` is present)
    /// with a `-1e4` penalty on the 1214 BOS-sink experts for `layer_idx`.
    /// Returns `Ok(true)` if `layer_idx` has BOS-sink experts, `Ok(false)` otherwise.
    pub fn apply_bos_sink_guard(&mut self, dev: &Device, layer_idx: usize) -> Result<bool> {
        let Some(sink_experts) = bos_sink_experts_1214(layer_idx) else {
            return Ok(false);
        };
        self.bias_no_bos = Some(build_bos_sink_guarded_bias(dev, &self.bias, sink_experts)?);
        if let Some(bias_vl) = &self.bias_vl {
            self.bias_vl_no_bos = Some(build_bos_sink_guarded_bias(dev, bias_vl, sink_experts)?);
        }
        Ok(true)
    }

    /// Clear any BOS-sink guarded bias buffers, restoring unmodified gate bias
    /// routing for all token positions.
    pub fn clear_bos_sink_guard(&mut self) {
        self.bias_no_bos = None;
        self.bias_vl_no_bos = None;
    }
}

pub struct CompressorWeights {
    pub norm: Buffer,
    pub wkv: Buffer,
    pub wgate: Option<Buffer>,
}

pub struct IndexerWeights {
    pub wq_b_w: Buffer,
    pub wq_b_s: Buffer,
    pub weights_proj: Buffer,
    pub wk: Option<Buffer>,
    pub k_norm: Option<Buffer>,
}

/// Default bounded Engram row cache capacity per layer
/// (1,048,576 × 264 B ≈ 264 MiB per table, ~528 MiB across 2 tables).
pub const DEFAULT_ENGRAM_CACHE_ROWS: usize = 1_048_576;

fn configured_engram_cache_rows() -> usize {
    std::env::var("BF_ENGRAM_CACHE_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_ENGRAM_CACHE_ROWS)
}

/// Maximum number of missing rows eligible for the decode `mmap` + `MADV_WILLNEED`
/// batch page-advice path (oMLX #5274).
pub const ENGRAM_MADVISE_MAX_ROWS: usize = bf_offload::engram_cache::ENGRAM_MADVISE_MAX_ROWS;

/// Backing storage for an Engram embedding table (`engram.embed.weight` + `engram.embed.scales`).
///
/// On DeepSeek-V4.1-Flash, each Engram table has ~384M rows (~101.4 GiB), so
/// production checkpoints always use [`EngramTableSource::Offloaded`] (`pread`
/// for prefill chunks, read-only `mmap` + `MADV_WILLNEED` for small decode misses,
/// plus a bounded [`EngramRowCache`]) instead of loading the table into Metal RAM.
pub enum EngramTableSource {
    Offloaded {
        weight_path: PathBuf,
        weight_data_offset: u64,
        scales_path: PathBuf,
        scales_data_offset: u64,
        weight_file: Arc<File>,
        scales_file: Arc<File>,
        weight_mmap: Option<Arc<bf_offload::engram_cache::ReadOnlyMmap>>,
        scales_mmap: Option<Arc<bf_offload::engram_cache::ReadOnlyMmap>>,
        cache: Mutex<EngramRowCache>,
    },
    InMemory {
        embed_weight: Buffer,
        embed_scales: Buffer,
    },
}

impl EngramTableSource {
    /// Open an offloaded `pread` + read-only `mmap` (`MADV_RANDOM`) +
    /// [`EngramRowCache`] table directly from safetensors shard metadata without
    /// faulting the table payload into RAM.
    pub fn from_store(
        store: &SafetensorsStore,
        weight_name: &str,
        scales_name: &str,
        cache_rows: usize,
    ) -> Result<(Self, usize)> {
        let w_info = store
            .tensor_info(weight_name)
            .with_context(|| format!("missing tensor `{weight_name}`"))?;
        let s_info = store
            .tensor_info(scales_name)
            .with_context(|| format!("missing tensor `{scales_name}`"))?;
        let num_embeddings = w_info.shape.first().copied().unwrap_or(0);
        if num_embeddings == 0 {
            bail!("engram table `{weight_name}` has zero rows");
        }
        let scales_rows = s_info.shape.first().copied().unwrap_or(0);
        if scales_rows != num_embeddings {
            bail!(
                "engram table row count mismatch: `{weight_name}` has {num_embeddings}, `{scales_name}` has {scales_rows}"
            );
        }
        let expected_w_bytes = num_embeddings
            .checked_mul(ENGRAM_WEIGHT_BYTES)
            .ok_or_else(|| anyhow!("engram weight byte length overflow"))?;
        let expected_s_bytes = num_embeddings
            .checked_mul(ENGRAM_SCALE_BYTES)
            .ok_or_else(|| anyhow!("engram scales byte length overflow"))?;
        if w_info.byte_len < expected_w_bytes {
            bail!(
                "engram weight `{weight_name}` has {} bytes, expected at least {expected_w_bytes}",
                w_info.byte_len
            );
        }
        if s_info.byte_len < expected_s_bytes {
            bail!(
                "engram scales `{scales_name}` has {} bytes, expected at least {expected_s_bytes}",
                s_info.byte_len
            );
        }
        let weight_path = w_info.shard_path.clone();
        let scales_path = s_info.shard_path.clone();
        let weight_file = File::open(&weight_path)
            .with_context(|| format!("opening engram weight shard `{}`", weight_path.display()))?;
        bf_weights::safetensors::set_file_nocache(&weight_file);
        let weight_file = Arc::new(weight_file);
        let scales_file = File::open(&scales_path)
            .with_context(|| format!("opening engram scales shard `{}`", scales_path.display()))?;
        set_file_decode_cached(&scales_file);
        let scales_file = Arc::new(scales_file);
        let weight_mmap = bf_offload::engram_cache::ReadOnlyMmap::open_path(&weight_path)
            .ok()
            .flatten()
            .map(Arc::new);
        let scales_mmap = if scales_path == weight_path {
            weight_mmap.clone()
        } else {
            bf_offload::engram_cache::ReadOnlyMmap::open_path(&scales_path)
                .ok()
                .flatten()
                .map(Arc::new)
        };
        let effective_cache_rows = cache_rows.min(num_embeddings);
        Ok((
            Self::Offloaded {
                weight_path,
                weight_data_offset: w_info.file_offset,
                scales_path,
                scales_data_offset: s_info.file_offset,
                weight_file,
                scales_file,
                weight_mmap,
                scales_mmap,
                cache: Mutex::new(EngramRowCache::new(effective_cache_rows)),
            },
            num_embeddings,
        ))
    }

    /// Return cumulative cache statistics for [`Self::Offloaded`], or `None` for [`Self::InMemory`].
    pub fn cache_stats(&self) -> Option<CacheStats> {
        match self {
            Self::Offloaded { cache, .. } => {
                let guard = cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                Some(guard.stats())
            }
            Self::InMemory { .. } => None,
        }
    }

    /// Resize (and reset) the bounded row cache when backed by [`Self::Offloaded`].
    pub fn set_cache_capacity(&self, capacity_rows: usize, num_embeddings: usize) {
        if let Self::Offloaded { cache, .. } = self {
            let mut guard = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = EngramRowCache::new(capacity_rows.min(num_embeddings));
        }
    }

    /// Start an async prefetch of the cache-missing rows in `row_ids` for an
    /// [`Self::Offloaded`] table. Returns `None` for resident tables or when
    /// every requested row is already cached.
    pub fn start_prefetch(
        &self,
        num_embeddings: usize,
        row_ids: &[u64],
    ) -> Option<bf_offload::EngramPrefetchJob> {
        let Self::Offloaded {
            weight_path,
            weight_data_offset,
            scales_path,
            scales_data_offset,
            weight_file,
            scales_file,
            weight_mmap,
            scales_mmap,
            cache,
        } = self
        else {
            return None;
        };
        if num_embeddings == 0 || row_ids.is_empty() {
            return None;
        }
        let num_emb_u64 = num_embeddings as u64;
        let normalized_owned: Option<Vec<u64>> =
            if row_ids.iter().any(|&rid| rid >= num_emb_u64) {
                Some(row_ids.iter().map(|&rid| rid % num_emb_u64).collect())
            } else {
                None
            };
        let lookup_ids: &[u64] = normalized_owned.as_deref().unwrap_or(row_ids);
        let missing_ids = {
            let guard = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.plan_missing_rows(lookup_ids)
        };
        if missing_ids.is_empty() {
            return None;
        }
        if missing_ids.len() <= ENGRAM_MADVISE_MAX_ROWS
            && bf_offload::engram_cache::engram_madvise_enabled()
            && let (Some(w_mmap), Some(s_mmap)) = (weight_mmap.as_ref(), scales_mmap.as_ref())
        {
            return Some(
                bf_offload::engram_cache::prefetch_engram_rows_madvise_async(
                    Arc::clone(w_mmap),
                    *weight_data_offset,
                    Arc::clone(s_mmap),
                    *scales_data_offset,
                    missing_ids,
                ),
            );
        }
        Some(bf_offload::engram_cache::prefetch_engram_rows_async(
            Arc::clone(weight_file),
            weight_path.clone(),
            *weight_data_offset,
            Arc::clone(scales_file),
            scales_path.clone(),
            *scales_data_offset,
            missing_ids,
        ))
    }

    /// Join a prefetch started by [`Self::start_prefetch`] and insert the
    /// fetched rows into the bounded row cache.
    pub fn finish_prefetch(&self, job: bf_offload::EngramPrefetchJob) -> Result<()> {
        let rows = job
            .finish()
            .map_err(|err| anyhow!("engram prefetch failed: {err}"))?;
        if let Self::Offloaded { cache, .. } = self {
            let mut guard = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.insert_prefetched(&rows);
        }
        Ok(())
    }

    /// Start a zero-copy flat prefetch of cache-missing rows in `row_ids`.
    pub fn start_prefetch_flat(
        &self,
        num_embeddings: usize,
        row_ids: &[u64],
    ) -> Option<bf_offload::engram_cache::EngramFlatPrefetchJob> {
        let Self::Offloaded {
            weight_path,
            weight_data_offset,
            scales_path,
            scales_data_offset,
            weight_file,
            scales_file,
            weight_mmap,
            scales_mmap,
            cache,
        } = self
        else {
            return None;
        };
        if num_embeddings == 0 || row_ids.is_empty() {
            return None;
        }
        let num_emb_u64 = num_embeddings as u64;
        let normalized_owned: Option<Vec<u64>> =
            if row_ids.iter().any(|&rid| rid >= num_emb_u64) {
                Some(row_ids.iter().map(|&rid| rid % num_emb_u64).collect())
            } else {
                None
            };
        let lookup_ids: &[u64] = normalized_owned.as_deref().unwrap_or(row_ids);
        let missing_ids = {
            let guard = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.plan_missing_rows(lookup_ids)
        };
        if missing_ids.is_empty() {
            return None;
        }
        if missing_ids.len() <= ENGRAM_MADVISE_MAX_ROWS
            && bf_offload::engram_cache::engram_madvise_enabled()
            && let (Some(w_mmap), Some(s_mmap)) = (weight_mmap.as_ref(), scales_mmap.as_ref())
        {
            return Some(
                bf_offload::engram_cache::prefetch_engram_rows_flat_madvise_async(
                    Arc::clone(w_mmap),
                    *weight_data_offset,
                    Arc::clone(s_mmap),
                    *scales_data_offset,
                    missing_ids,
                ),
            );
        }
        Some(bf_offload::engram_cache::prefetch_engram_rows_flat_async(
            Arc::clone(weight_file),
            weight_path.clone(),
            *weight_data_offset,
            Arc::clone(scales_file),
            scales_path.clone(),
            *scales_data_offset,
            missing_ids,
        ))
    }

    /// Start a sequential per-chunk streaming prefetch across `chunks`,
    /// deduplicating against the cache, `already_scheduled`, and earlier chunks.
    pub fn start_prefetch_chunk_stream(
        &self,
        num_embeddings: usize,
        chunks: &[&[u64]],
        already_scheduled: &[u64],
    ) -> Option<bf_offload::engram_cache::EngramChunkStreamPrefetch> {
        let Self::Offloaded {
            weight_path,
            weight_data_offset,
            scales_path,
            scales_data_offset,
            weight_file,
            scales_file,
            cache,
            ..
        } = self
        else {
            return None;
        };
        if num_embeddings == 0 || chunks.is_empty() {
            return None;
        }
        let num_emb_u64 = num_embeddings as u64;
        let normalized_chunks: Vec<Option<Vec<u64>>> = chunks
            .iter()
            .map(|chunk| {
                if chunk.iter().any(|&rid| rid >= num_emb_u64) {
                    Some(chunk.iter().map(|&rid| rid % num_emb_u64).collect())
                } else {
                    None
                }
            })
            .collect();
        let chunk_refs: Vec<&[u64]> = chunks
            .iter()
            .zip(normalized_chunks.iter())
            .map(|(&raw, norm)| norm.as_deref().unwrap_or(raw))
            .collect();
        let norm_already: Option<Vec<u64>> =
            if already_scheduled.iter().any(|&rid| rid >= num_emb_u64) {
                Some(already_scheduled.iter().map(|&rid| rid % num_emb_u64).collect())
            } else {
                None
            };
        let already_ref: &[u64] = norm_already.as_deref().unwrap_or(already_scheduled);
        let chunk_missing_ids = {
            let guard = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.plan_missing_rows_by_chunk(&chunk_refs, already_ref)
        };
        if chunk_missing_ids.iter().all(Vec::is_empty) {
            return None;
        }
        Some(
            bf_offload::engram_cache::prefetch_engram_chunk_stream_async(
                Arc::clone(weight_file),
                weight_path.clone(),
                *weight_data_offset,
                Arc::clone(scales_file),
                scales_path.clone(),
                *scales_data_offset,
                chunk_missing_ids,
            ),
        )
    }

    /// Insert a zero-copy [`EngramFlatRows`] batch into the bounded row cache.
    pub fn insert_prefetched_flat(&self, rows: &bf_offload::engram_cache::EngramFlatRows) {
        if rows.is_empty() {
            return;
        }
        if let Self::Offloaded { cache, .. } = self {
            let mut guard = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.insert_prefetched_flat(rows);
        }
    }

    /// Gather `row_ids` into `dst`, checking prefetched `overlays` first so
    /// superchunk staging never triggers 4-way cache conflict evictions.
    pub fn fill_rows_with_overlays(
        &self,
        num_embeddings: usize,
        row_ids: &[u64],
        overlays: &[&bf_offload::engram_cache::EngramFlatRows],
        dst: &mut [u8],
    ) -> Result<()> {
        if overlays.is_empty() {
            return self.fill_rows(num_embeddings, row_ids, dst);
        }
        let needed = row_ids
            .len()
            .checked_mul(ENGRAM_ROW_BYTES)
            .ok_or_else(|| anyhow!("engram staging byte count overflow"))?;
        if dst.len() < needed {
            bail!(
                "engram staging buffer too small: need {needed} bytes, have {}",
                dst.len()
            );
        }
        if num_embeddings == 0 {
            bail!("engram table has zero rows");
        }
        if row_ids.is_empty() {
            return Ok(());
        }
        match self {
            Self::Offloaded {
                weight_path,
                weight_data_offset,
                scales_path,
                scales_data_offset,
                weight_file,
                scales_file,
                weight_mmap,
                scales_mmap,
                cache,
            } => {
                let num_emb_u64 = num_embeddings as u64;
                let normalized_owned: Option<Vec<u64>> =
                    if row_ids.iter().any(|&rid| rid >= num_emb_u64) {
                        Some(row_ids.iter().map(|&rid| rid % num_emb_u64).collect())
                    } else {
                        None
                    };
                let lookup_ids: &[u64] = normalized_owned.as_deref().unwrap_or(row_ids);
                let mut guard = cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard
                    .lookup_with_overlays_or_fetch_batch_into(
                        lookup_ids,
                        overlays,
                        &mut dst[..needed],
                        |miss_ids, miss_buf| {
                            if !miss_ids.is_empty()
                                && miss_ids.len() <= ENGRAM_MADVISE_MAX_ROWS
                                && bf_offload::engram_cache::engram_madvise_enabled()
                                && let (Some(w_mmap), Some(s_mmap)) =
                                    (weight_mmap.as_deref(), scales_mmap.as_deref())
                            {
                                bf_offload::engram_cache::fetch_engram_rows_madvise(
                                    miss_ids,
                                    miss_buf,
                                    w_mmap,
                                    *weight_data_offset,
                                    s_mmap,
                                    *scales_data_offset,
                                )
                            } else {
                                bf_offload::engram_cache::parallel_fetch_engram_rows(
                                    miss_ids,
                                    miss_buf,
                                    weight_file,
                                    weight_path,
                                    *weight_data_offset,
                                    scales_file,
                                    scales_path,
                                    *scales_data_offset,
                                )
                            }
                        },
                    )
                    .map_err(|e| anyhow!("engram row cache overlay lookup failed: {e}"))?;
                Ok(())
            }
            Self::InMemory { .. } => self.fill_rows(num_embeddings, row_ids, dst),
        }
    }

    /// Gather `row_ids` into `dst` as packed 264-byte rows (256 B weight + 8 B scales).
    pub fn fill_rows(
        &self,
        num_embeddings: usize,
        row_ids: &[u64],
        dst: &mut [u8],
    ) -> Result<()> {
        let needed = row_ids
            .len()
            .checked_mul(ENGRAM_ROW_BYTES)
            .ok_or_else(|| anyhow!("engram staging byte count overflow"))?;
        if dst.len() < needed {
            bail!(
                "engram staging buffer too small: need {needed} bytes, have {}",
                dst.len()
            );
        }
        if num_embeddings == 0 {
            bail!("engram table has zero rows");
        }
        if row_ids.is_empty() {
            return Ok(());
        }
        match self {
            Self::Offloaded {
                weight_path,
                weight_data_offset,
                scales_path,
                scales_data_offset,
                weight_file,
                scales_file,
                weight_mmap,
                scales_mmap,
                cache,
            } => {
                let num_emb_u64 = num_embeddings as u64;
                let normalized_owned: Option<Vec<u64>> =
                    if row_ids.iter().any(|&rid| rid >= num_emb_u64) {
                        Some(row_ids.iter().map(|&rid| rid % num_emb_u64).collect())
                    } else {
                        None
                    };
                let lookup_ids: &[u64] = normalized_owned.as_deref().unwrap_or(row_ids);
                let mut guard = cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard
                    .lookup_or_fetch_batch_into(
                        lookup_ids,
                        &mut dst[..needed],
                        |miss_ids, miss_buf| {
                            if !miss_ids.is_empty()
                                && miss_ids.len() <= ENGRAM_MADVISE_MAX_ROWS
                                && bf_offload::engram_cache::engram_madvise_enabled()
                                && let (Some(w_mmap), Some(s_mmap)) =
                                    (weight_mmap.as_deref(), scales_mmap.as_deref())
                            {
                                bf_offload::engram_cache::fetch_engram_rows_madvise(
                                    miss_ids,
                                    miss_buf,
                                    w_mmap,
                                    *weight_data_offset,
                                    s_mmap,
                                    *scales_data_offset,
                                )
                            } else {
                                bf_offload::engram_cache::parallel_fetch_engram_rows(
                                    miss_ids,
                                    miss_buf,
                                    weight_file,
                                    weight_path,
                                    *weight_data_offset,
                                    scales_file,
                                    scales_path,
                                    *scales_data_offset,
                                )
                            }
                        },
                    )
                    .map_err(|e| anyhow!("engram row cache lookup failed: {e}"))?;
                Ok(())
            }
            Self::InMemory {
                embed_weight,
                embed_scales,
            } => {
                let weight_bytes = embed_weight.as_bytes();
                let scale_bytes = embed_scales.as_bytes();
                for (j, &rid) in row_ids.iter().enumerate() {
                    let row = (rid as usize) % num_embeddings;
                    let w_off = row * ENGRAM_WEIGHT_BYTES;
                    let s_off = row * ENGRAM_SCALE_BYTES;
                    if w_off + ENGRAM_WEIGHT_BYTES > weight_bytes.len()
                        || s_off + ENGRAM_SCALE_BYTES > scale_bytes.len()
                    {
                        bail!("engram tensor buffers shorter than num_embeddings");
                    }
                    let base = j * ENGRAM_ROW_BYTES;
                    dst[base..base + ENGRAM_WEIGHT_BYTES]
                        .copy_from_slice(&weight_bytes[w_off..w_off + ENGRAM_WEIGHT_BYTES]);
                    dst[base + ENGRAM_WEIGHT_BYTES..base + ENGRAM_ROW_BYTES]
                        .copy_from_slice(&scale_bytes[s_off..s_off + ENGRAM_SCALE_BYTES]);
                }
                Ok(())
            }
        }
    }
}

pub struct EngramWeights {
    pub table: EngramTableSource,
    pub wkv_w: Buffer,
    pub wkv_s: Buffer,
    pub q_weight: Buffer,
    pub k_weight: Buffer,
    pub num_embeddings: usize,
    pub rows_per_token: usize,
    pub in_dim: usize,
}

impl EngramWeights {
    pub fn fill_rows(&self, row_ids: &[u64], dst: &mut [u8]) -> Result<()> {
        self.table.fill_rows(self.num_embeddings, row_ids, dst)
    }

    pub fn fill_rows_with_overlays(
        &self,
        row_ids: &[u64],
        overlays: &[&bf_offload::engram_cache::EngramFlatRows],
        dst: &mut [u8],
    ) -> Result<()> {
        self.table
            .fill_rows_with_overlays(self.num_embeddings, row_ids, overlays, dst)
    }

    /// Start an async background prefetch of cache-missing rows for an
    /// offloaded table. Returns `None` for resident tables or cache hits.
    pub fn start_prefetch(&self, row_ids: &[u64]) -> Option<bf_offload::EngramPrefetchJob> {
        self.table.start_prefetch(self.num_embeddings, row_ids)
    }

    /// Start a zero-copy flat async background prefetch of cache-missing rows.
    pub fn start_prefetch_flat(
        &self,
        row_ids: &[u64],
    ) -> Option<bf_offload::engram_cache::EngramFlatPrefetchJob> {
        self.table.start_prefetch_flat(self.num_embeddings, row_ids)
    }

    /// Start a sequential per-chunk streaming async prefetch across `chunks`.
    pub fn start_prefetch_chunk_stream(
        &self,
        chunks: &[&[u64]],
        already_scheduled: &[u64],
    ) -> Option<bf_offload::engram_cache::EngramChunkStreamPrefetch> {
        self.table.start_prefetch_chunk_stream(
            self.num_embeddings,
            chunks,
            already_scheduled,
        )
    }

    /// Insert a zero-copy [`EngramFlatRows`] batch into the bounded row cache.
    pub fn insert_prefetched_flat(&self, rows: &bf_offload::engram_cache::EngramFlatRows) {
        self.table.insert_prefetched_flat(rows);
    }

    /// Join a prefetch started by [`Self::start_prefetch`] and populate the
    /// bounded row cache so the next [`Self::fill_rows`] is a RAM hit.
    pub fn finish_prefetch(&self, job: bf_offload::EngramPrefetchJob) -> Result<()> {
        self.table.finish_prefetch(job)
    }

    pub fn cache_stats(&self) -> Option<CacheStats> {
        self.table.cache_stats()
    }

    pub fn set_cache_capacity(&self, capacity_rows: usize) {
        self.table.set_cache_capacity(capacity_rows, self.num_embeddings);
    }
}

/// Expert storage: either all 384/128 experts resident or an offload pool.
pub enum LayerExpertStorage {
    AllResident {
        w1_w: Buffer,
        w1_s: Buffer,
        w3_w: Buffer,
        w3_s: Buffer,
        w2_w: Buffer,
        w2_s: Buffer,
        packed_scales: bool,
    },
    Offloaded(LayerExpertPool),
}

/// How [`DeepSeekLayerWeights::load_layer`] should load routed experts.
pub enum ExpertLoad {
    AllResident { packed_scales: bool },
    Offloaded(LayerExpertPool),
}

impl ExpertLoad {
    pub fn all_resident() -> Self {
        Self::AllResident {
            packed_scales: false,
        }
    }
}

impl From<LayerExpertPool> for ExpertLoad {
    fn from(pool: LayerExpertPool) -> Self {
        Self::Offloaded(pool)
    }
}

impl From<Option<LayerExpertPool>> for ExpertLoad {
    fn from(pool: Option<LayerExpertPool>) -> Self {
        match pool {
            Some(pool) => Self::Offloaded(pool),
            None => Self::AllResident {
                packed_scales: false,
            },
        }
    }
}

impl From<bool> for ExpertLoad {
    fn from(packed_scales: bool) -> Self {
        Self::AllResident { packed_scales }
    }
}

/// All non-expert GPU buffers plus expert storage for one layer/stage.
pub struct DeepSeekLayerWeights {
    pub layer_idx: usize,
    pub cfg_layer_idx: usize,
    pub num_experts: usize,
    pub local_num_experts: usize,
    pub topk: usize,
    pub local_num_heads: usize,
    pub local_o_groups: usize,
    pub owns_shared_expert: bool,
    /// Local intermediate width of `shared_experts` (`0` when `!owns_shared_expert`,
    /// `cfg.moe_intermediate_size` when full-width, or `cfg.moe_intermediate_size / world_size`
    /// when `ShardConfig::shared_expert_tp_enabled` width-slices shared experts across ranks).
    pub shared_inter: usize,
    pub attn_ratio: usize,
    pub ratio: usize,
    pub is_kv_source: bool,
    pub is_index_source: bool,
    pub engram_table_index: Option<usize>,

    pub hc_attn: HcWeights,
    pub hc_ffn: HcWeights,
    pub attn_norm: Buffer,
    pub ffn_norm: Buffer,
    pub attn: AttentionWeights,
    pub shared_experts: SharedExpertWeights,
    pub gate: GateWeights,
    pub compressor: Option<CompressorWeights>,
    pub indexer: Option<IndexerWeights>,
    pub engram: Option<EngramWeights>,
    pub experts: LayerExpertStorage,
    pub expert_to_slot: Option<Buffer>,
    /// Static global expert ID -> packed local slot (`u32::MAX` if peer-owned)
    /// when loaded with a distributed [`ShardConfig`].
    pub expert_global_to_local: Option<Vec<u32>>,
}

/// Host-side per-layer state computed during preparation and consumed by the
/// phase-1 encoder and host metadata update.
struct LayerPrep {
    t: usize,
    ratio: usize,
    old_local_len: usize,
    old_comp_len: usize,
    pending_len: usize,
    n_new: usize,
    new_pending: usize,
    total_rows: usize,
    comp_len_new: usize,
    m_index: usize,
    comp_len_attn: usize,
    idx_buf: Option<Arc<Buffer>>,
    is_tree_verify: bool,
    tree_ci_host: bool,
}

/// Host-side per-request metadata for one row of a batched `t = B` layer pass.
struct BatchLayerPrep {
    row_off: usize,
    n_b: usize,
    comp_rope_off: usize,
    old_local_len: usize,
    old_comp_len: usize,
    pending_len: usize,
    n_new: usize,
    new_pending: usize,
    total_rows: usize,
    comp_len_new: usize,
    m_index: usize,
    comp_len_attn: usize,
}

impl DeepSeekLayerWeights {
    pub fn tensor_name(layer_idx: usize, suffix: &str) -> String {
        layer_tensor_name(layer_idx, suffix)
    }

    pub fn load_layer<E: Into<ExpertLoad>>(
        device: &Device,
        store: &SafetensorsStore,
        cfg: &DeepSeekV41TextConfig,
        layer_idx: usize,
        experts: E,
    ) -> Result<Self> {
        Self::load_layer_sharded(device, store, cfg, layer_idx, experts, None)
    }

    pub fn load_layer_sharded<E: Into<ExpertLoad>>(
        device: &Device,
        store: &SafetensorsStore,
        cfg: &DeepSeekV41TextConfig,
        layer_idx: usize,
        experts: E,
        shard: Option<&ShardConfig>,
    ) -> Result<Self> {
        let prefix = layer_prefix(layer_idx);
        let layer = Self::load_module_sharded(
            device,
            store,
            cfg,
            &prefix,
            layer_idx,
            layer_idx,
            cfg.n_routed_experts,
            cfg.num_experts_per_tok,
            experts.into(),
            shard,
        )?;
        if matches!(&layer.experts, LayerExpertStorage::Offloaded(_)) {
            layer.sync_expert_slot_map();
        }
        Ok(layer)
    }

    pub fn load_layer_all_resident(
        device: &Device,
        store: &SafetensorsStore,
        cfg: &DeepSeekV41TextConfig,
        layer_idx: usize,
        packed_scales: bool,
    ) -> Result<Self> {
        Self::load_layer(
            device,
            store,
            cfg,
            layer_idx,
            ExpertLoad::AllResident { packed_scales },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_module(
        device: &Device,
        store: &SafetensorsStore,
        cfg: &DeepSeekV41TextConfig,
        prefix: &str,
        layer_idx: usize,
        cfg_layer_idx: usize,
        num_experts: usize,
        topk: usize,
        experts: ExpertLoad,
    ) -> Result<Self> {
        Self::load_module_sharded(
            device,
            store,
            cfg,
            prefix,
            layer_idx,
            cfg_layer_idx,
            num_experts,
            topk,
            experts,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_module_sharded(
        device: &Device,
        store: &SafetensorsStore,
        cfg: &DeepSeekV41TextConfig,
        prefix: &str,
        layer_idx: usize,
        cfg_layer_idx: usize,
        num_experts: usize,
        topk: usize,
        experts: ExpertLoad,
        shard: Option<&ShardConfig>,
    ) -> Result<Self> {
        let active_shard = shard.filter(|s| s.is_distributed());
        if let Some(sc) = active_shard {
            sc.validate_for_config(cfg)?;
        }
        let name = |suffix: &str| module_tensor_name(prefix, suffix);
        let load_req = |suffix: &str| -> Result<Buffer> {
            let n = name(suffix);
            if !store.contains(&n) {
                return Err(anyhow!("missing tensor `{n}`"));
            }
            Ok(store
                .load_to_metal(device, &n)
                .with_context(|| format!("loading `{n}`"))?)
        };
        let load_opt = |suffix: &str| -> Result<Option<Buffer>> {
            let n = name(suffix);
            if !store.contains(&n) {
                return Ok(None);
            }
            Ok(Some(
                store
                    .load_to_metal(device, &n)
                    .with_context(|| format!("loading `{n}`"))?,
            ))
        };

        let is_kv_source = cfg.kv_source_layer_ids.contains(&cfg_layer_idx);
        let is_index_source = cfg.index_source_layer_ids.contains(&cfg_layer_idx);
        let attn_ratio = cfg
            .compress_ratios
            .get(cfg_layer_idx)
            .copied()
            .unwrap_or(0)
            .max(0) as usize;
        let ratio = if is_kv_source { attn_ratio } else { 0 };
        let engram_table_index = cfg
            .engram_layer_ids
            .iter()
            .position(|&id| id == cfg_layer_idx);

        let hc_attn = HcWeights {
            fn_w: load_req("hc_attn_fn")?,
            base: load_req("hc_attn_base")?,
            scale: load_req("hc_attn_scale")?,
        };
        let hc_ffn = HcWeights {
            fn_w: load_req("hc_ffn_fn")?,
            base: load_req("hc_ffn_base")?,
            scale: load_req("hc_ffn_scale")?,
        };
        let attn_norm = load_req("attn_norm.weight")?;
        let ffn_norm = load_req("ffn_norm.weight")?;

        let (local_num_heads, local_o_groups, attn) = if let Some(sc) = active_shard {
            let head_range = sc.local_heads(cfg.num_attention_heads);
            let og_range = sc.local_o_groups(cfg.o_groups);
            let local_h = head_range.len();
            let local_og = og_range.len();
            let hd = cfg.head_dim;
            let q_rank = cfg.q_lora_rank;
            let o_rank = cfg.o_lora_rank;
            let d = cfg.hidden_size;

            let attn_sink = load_tensor_row_range(
                device,
                store,
                &name("attn.attn_sink"),
                cfg.num_attention_heads,
                head_range.start,
                head_range.end,
            )?;
            let wq_b_w = load_tensor_row_range(
                device,
                store,
                &name("attn.wq_b.weight"),
                cfg.num_attention_heads * hd,
                head_range.start * hd,
                head_range.end * hd,
            )?;
            let wq_b_s = load_tensor_row_range(
                device,
                store,
                &name("attn.wq_b.scales"),
                cfg.num_attention_heads * hd,
                head_range.start * hd,
                head_range.end * hd,
            )?;
            let wo_a_w = load_tensor_row_range(
                device,
                store,
                &name("attn.wo_a.weight"),
                cfg.o_groups,
                og_range.start,
                og_range.end,
            )?;
            let total_wob_cols = cfg.o_groups * o_rank;
            let col_start = og_range.start * o_rank;
            let col_len = local_og * o_rank;
            let wo_b_w = load_tensor_col_slice(
                device,
                store,
                &name("attn.wo_b.weight"),
                d,
                total_wob_cols,
                col_start,
                col_len,
            )?;
            let wo_b_s = load_tensor_col_slice(
                device,
                store,
                &name("attn.wo_b.scales"),
                d,
                total_wob_cols / 32,
                col_start / 32,
                col_len / 32,
            )?;
            let _ = q_rank;
            (
                local_h,
                local_og,
                AttentionWeights {
                    attn_sink,
                    wq_a_w: load_req("attn.wq_a.weight")?,
                    wq_a_s: load_req("attn.wq_a.scales")?,
                    q_norm: load_req("attn.q_norm.weight")?,
                    wq_b_w,
                    wq_b_s,
                    wkv_w: load_req("attn.wkv.weight")?,
                    wkv_s: load_req("attn.wkv.scales")?,
                    kv_norm: load_req("attn.kv_norm.weight")?,
                    wo_a_w,
                    wo_b_w,
                    wo_b_s,
                },
            )
        } else {
            (
                cfg.num_attention_heads,
                cfg.o_groups,
                AttentionWeights {
                    attn_sink: load_req("attn.attn_sink")?,
                    wq_a_w: load_req("attn.wq_a.weight")?,
                    wq_a_s: load_req("attn.wq_a.scales")?,
                    q_norm: load_req("attn.q_norm.weight")?,
                    wq_b_w: load_req("attn.wq_b.weight")?,
                    wq_b_s: load_req("attn.wq_b.scales")?,
                    wkv_w: load_req("attn.wkv.weight")?,
                    wkv_s: load_req("attn.wkv.scales")?,
                    kv_norm: load_req("attn.kv_norm.weight")?,
                    wo_a_w: load_req("attn.wo_a.weight")?,
                    wo_b_w: load_req("attn.wo_b.weight")?,
                    wo_b_s: load_req("attn.wo_b.scales")?,
                },
            )
        };

        let full_shared_inter = cfg.moe_intermediate_size;
        let (shared_inter_start, shared_inter_end) = active_shard
            .map(|sc| sc.shared_expert_inter_range_for_layer(cfg_layer_idx, full_shared_inter))
            .unwrap_or((0, full_shared_inter));
        let shared_inter = shared_inter_end.saturating_sub(shared_inter_start);
        let owns_shared_expert = shared_inter > 0;
        let shared_experts = if !owns_shared_expert {
            SharedExpertWeights {
                w1_w: device.new_buffer(1)?,
                w1_s: device.new_buffer(1)?,
                w3_w: device.new_buffer(1)?,
                w3_s: device.new_buffer(1)?,
                w2_w: device.new_buffer(1)?,
                w2_s: device.new_buffer(1)?,
            }
        } else if shared_inter_start == 0 && shared_inter_end == full_shared_inter {
            SharedExpertWeights {
                w1_w: load_req("ffn.shared_experts.w1.weight")?,
                w1_s: load_req("ffn.shared_experts.w1.scales")?,
                w3_w: load_req("ffn.shared_experts.w3.weight")?,
                w3_s: load_req("ffn.shared_experts.w3.scales")?,
                w2_w: load_req("ffn.shared_experts.w2.weight")?,
                w2_s: load_req("ffn.shared_experts.w2.scales")?,
            }
        } else {
            // TP width-sliced shared expert: slice w1/w3 output rows and w2 input cols
            // along [shared_inter_start..shared_inter_end) (aligned to 64 -> whole quant groups).
            let d = cfg.hidden_size;
            SharedExpertWeights {
                w1_w: load_tensor_row_range(
                    device,
                    store,
                    &name("ffn.shared_experts.w1.weight"),
                    full_shared_inter,
                    shared_inter_start,
                    shared_inter_end,
                )?,
                w1_s: load_tensor_row_range(
                    device,
                    store,
                    &name("ffn.shared_experts.w1.scales"),
                    full_shared_inter,
                    shared_inter_start,
                    shared_inter_end,
                )?,
                w3_w: load_tensor_row_range(
                    device,
                    store,
                    &name("ffn.shared_experts.w3.weight"),
                    full_shared_inter,
                    shared_inter_start,
                    shared_inter_end,
                )?,
                w3_s: load_tensor_row_range(
                    device,
                    store,
                    &name("ffn.shared_experts.w3.scales"),
                    full_shared_inter,
                    shared_inter_start,
                    shared_inter_end,
                )?,
                w2_w: load_tensor_col_slice(
                    device,
                    store,
                    &name("ffn.shared_experts.w2.weight"),
                    d,
                    full_shared_inter,
                    shared_inter_start,
                    shared_inter,
                )?,
                w2_s: load_tensor_col_slice(
                    device,
                    store,
                    &name("ffn.shared_experts.w2.scales"),
                    d,
                    full_shared_inter / 32,
                    shared_inter_start / 32,
                    shared_inter / 32,
                )?,
            }
        };
        let gate = GateWeights {
            weight: load_req("ffn.gate.weight")?,
            bias: load_req("ffn.gate.bias")?,
            bias_vl: load_opt("ffn.gate.bias_vl")?,
            bias_no_bos: None,
            bias_vl_no_bos: None,
        };

        let compressor = if is_kv_source && ratio > 0 {
            Some(CompressorWeights {
                norm: load_req("attn.compressor.norm.weight")?,
                wkv: load_req("attn.compressor.wkv.weight")?,
                wgate: if ratio > 1 {
                    Some(load_req("attn.compressor.wgate.weight")?)
                } else {
                    None
                },
            })
        } else {
            None
        };
        let indexer = if is_index_source {
            Some(IndexerWeights {
                wq_b_w: load_req("attn.indexer.wq_b.weight")?,
                wq_b_s: load_req("attn.indexer.wq_b.scales")?,
                weights_proj: load_req("attn.indexer.weights_proj.weight")?,
                wk: if is_kv_source {
                    Some(load_req("attn.indexer.wk.weight")?)
                } else {
                    None
                },
                k_norm: if is_kv_source {
                    Some(load_req("attn.indexer.k_norm.weight")?)
                } else {
                    None
                },
            })
        } else {
            None
        };
        let engram = if let Some(_idx) = engram_table_index {
            let depth = cfg.engram_max_ngram_size.saturating_sub(1);
            let rows_per_token = depth * cfg.engram_n_heads;
            let in_dim = rows_per_token * cfg.engram_head_dim;
            let embed_weight_name = name("engram.embed.weight");
            let embed_scales_name = name("engram.embed.scales");
            let (table, num_embeddings) = EngramTableSource::from_store(
                store,
                &embed_weight_name,
                &embed_scales_name,
                configured_engram_cache_rows(),
            )?;
            Some(EngramWeights {
                table,
                wkv_w: load_req("engram.wkv.weight")?,
                wkv_s: load_req("engram.wkv.scales")?,
                q_weight: load_req("engram.q_weight")?,
                k_weight: load_req("engram.k_weight")?,
                num_embeddings,
                rows_per_token,
                in_dim,
            })
        } else {
            None
        };

        let (local_num_experts, expert_storage, expert_to_slot, expert_global_to_local) =
            if let Some(sc) = active_shard {
                let packed_scales = match experts {
                    ExpertLoad::AllResident { packed_scales } => packed_scales,
                    ExpertLoad::Offloaded(_) => {
                        bail!(
                            "distributed EP sharding loads owned experts resident (layer {cfg_layer_idx})"
                        );
                    }
                };
                let owned_experts = sc.local_experts_for_layer(cfg_layer_idx);
                let local_e = owned_experts.len();
                let w1_w = load_sharded_expert_weights(
                    device,
                    store,
                    &name("ffn.experts.w1.weight"),
                    num_experts,
                    &owned_experts,
                )?;
                let w3_w = load_sharded_expert_weights(
                    device,
                    store,
                    &name("ffn.experts.w3.weight"),
                    num_experts,
                    &owned_experts,
                )?;
                let w2_w = load_sharded_expert_weights(
                    device,
                    store,
                    &name("ffn.experts.w2.weight"),
                    num_experts,
                    &owned_experts,
                )?;
                let cols1 = cfg.hidden_size / 32;
                let cols2 = cfg.moe_intermediate_size / 32;
                let (w1_s, p1) = load_sharded_expert_scales(
                    device,
                    store,
                    &name("ffn.experts.w1.scales"),
                    num_experts,
                    &owned_experts,
                    cfg.moe_intermediate_size,
                    cols1,
                    packed_scales,
                )?;
                let (w3_s, p3) = load_sharded_expert_scales(
                    device,
                    store,
                    &name("ffn.experts.w3.scales"),
                    num_experts,
                    &owned_experts,
                    cfg.moe_intermediate_size,
                    cols1,
                    packed_scales,
                )?;
                let (w2_s, p2) = load_sharded_expert_scales(
                    device,
                    store,
                    &name("ffn.experts.w2.scales"),
                    num_experts,
                    &owned_experts,
                    cfg.hidden_size,
                    cols2,
                    packed_scales,
                )?;
                let packed_scales = p1 && p3 && p2;
                let table = sc.global_to_local_slot_table(cfg_layer_idx, num_experts);
                let slot_buf = device.new_buffer_with_bytes(bytemuck::cast_slice(&table))?;
                (
                    local_e,
                    LayerExpertStorage::AllResident {
                        w1_w,
                        w1_s,
                        w3_w,
                        w3_s,
                        w2_w,
                        w2_s,
                        packed_scales,
                    },
                    Some(slot_buf),
                    Some(table),
                )
            } else {
                let expert_storage = match experts {
                    ExpertLoad::Offloaded(pool) => LayerExpertStorage::Offloaded(pool),
                    ExpertLoad::AllResident { packed_scales } => {
                        let w1_w = load_req("ffn.experts.w1.weight")?;
                        let w3_w = load_req("ffn.experts.w3.weight")?;
                        let w2_w = load_req("ffn.experts.w2.weight")?;
                        let cols1 = cfg.hidden_size / 32;
                        let cols2 = cfg.moe_intermediate_size / 32;
                        let (w1_s, p1) = load_expert_scales(
                            device,
                            store,
                            &name("ffn.experts.w1.scales"),
                            num_experts,
                            cfg.moe_intermediate_size,
                            cols1,
                            packed_scales,
                        )?;
                        let (w3_s, p3) = load_expert_scales(
                            device,
                            store,
                            &name("ffn.experts.w3.scales"),
                            num_experts,
                            cfg.moe_intermediate_size,
                            cols1,
                            packed_scales,
                        )?;
                        let (w2_s, p2) = load_expert_scales(
                            device,
                            store,
                            &name("ffn.experts.w2.scales"),
                            num_experts,
                            cfg.hidden_size,
                            cols2,
                            packed_scales,
                        )?;
                        let packed_scales = p1 && p3 && p2;
                        LayerExpertStorage::AllResident {
                            w1_w,
                            w1_s,
                            w3_w,
                            w3_s,
                            w2_w,
                            w2_s,
                            packed_scales,
                        }
                    }
                };
                let expert_to_slot = match &expert_storage {
                    LayerExpertStorage::Offloaded(_) => {
                        Some(device.new_buffer(num_experts * 4)?)
                    }
                    LayerExpertStorage::AllResident { .. } => None,
                };
                (num_experts, expert_storage, expert_to_slot, None)
            };

        Ok(Self {
            layer_idx,
            cfg_layer_idx,
            num_experts,
            local_num_experts,
            topk,
            local_num_heads,
            local_o_groups,
            owns_shared_expert,
            shared_inter,
            attn_ratio,
            ratio,
            is_kv_source,
            is_index_source,
            engram_table_index,
            hc_attn,
            hc_ffn,
            attn_norm,
            ffn_norm,
            attn,
            shared_experts,
            gate,
            compressor,
            indexer,
            engram,
            experts: expert_storage,
            expert_to_slot,
            expert_global_to_local,
        })
    }

    /// Construct a small synthetic layer weight set entirely from supplied buffers
    /// (useful for host-side tests; GPU construction goes through [`Self::load_layer`]).
    pub fn packed_scales(&self) -> bool {
        match &self.experts {
            LayerExpertStorage::AllResident { packed_scales, .. } => *packed_scales,
            LayerExpertStorage::Offloaded(pool) => pool.layout().use_packed_scales,
        }
    }

    /// Start an async Engram row prefetch for this layer, if it owns an
    /// offloaded Engram table.
    pub fn start_engram_prefetch(
        &self,
        row_ids: &[u64],
    ) -> Option<bf_offload::EngramPrefetchJob> {
        self.engram.as_ref()?.start_prefetch(row_ids)
    }

    /// Join an Engram row prefetch started by [`Self::start_engram_prefetch`]
    /// and populate the layer's row cache.
    pub fn finish_engram_prefetch(&self, job: bf_offload::EngramPrefetchJob) -> Result<()> {
        match &self.engram {
            Some(engram) => engram.finish_prefetch(job),
            None => {
                drop(job);
                Ok(())
            }
        }
    }

    /// Start a zero-copy flat async Engram prefetch for this layer.
    pub fn start_engram_prefetch_flat(
        &self,
        row_ids: &[u64],
    ) -> Option<bf_offload::engram_cache::EngramFlatPrefetchJob> {
        self.engram.as_ref()?.start_prefetch_flat(row_ids)
    }

    /// Start a sequential per-chunk streaming Engram prefetch for this layer.
    pub fn start_engram_prefetch_chunk_stream(
        &self,
        chunks: &[&[u64]],
        already_scheduled: &[u64],
    ) -> Option<bf_offload::engram_cache::EngramChunkStreamPrefetch> {
        self.engram
            .as_ref()?
            .start_prefetch_chunk_stream(chunks, already_scheduled)
    }

    /// Insert a zero-copy [`EngramFlatRows`] batch into this layer's Engram cache.
    pub fn insert_engram_prefetched_flat(
        &self,
        rows: &bf_offload::engram_cache::EngramFlatRows,
    ) {
        if let Some(engram) = &self.engram {
            engram.insert_prefetched_flat(rows);
        }
    }

    /// Alias for [`Self::start_engram_prefetch`].
    pub fn start_prefetch(&self, row_ids: &[u64]) -> Option<bf_offload::EngramPrefetchJob> {
        self.start_engram_prefetch(row_ids)
    }

    /// Alias for [`Self::finish_engram_prefetch`].
    pub fn finish_prefetch(&self, job: bf_offload::EngramPrefetchJob) -> Result<()> {
        self.finish_engram_prefetch(job)
    }

    /// Enable the 1214 BOS-sink expert routing guard for this layer by creating
    /// penalized `bias_no_bos` (and `bias_vl_no_bos`) buffers used for non-BOS
    /// (`pos > 0`) tokens. Call before [`Self::register_residency`] so the new
    /// buffers are registered into the layer's residency set.
    pub fn enable_bos_sink_guard(&mut self, dev: &Device, layer_idx: usize) -> Result<bool> {
        self.gate.apply_bos_sink_guard(dev, layer_idx)
    }

    /// Disable the 1214 BOS-sink expert routing guard for this layer, clearing
    /// `bias_no_bos` and `bias_vl_no_bos` so all positions route with unmodified bias.
    pub fn disable_bos_sink_guard(&mut self) {
        self.gate.clear_bos_sink_guard();
    }

    /// Register all persistent Metal buffers owned by this layer into `set`.
    pub fn register_residency(&self, set: &ResidencySet) {
        set.add_buffer(&self.hc_attn.fn_w);
        set.add_buffer(&self.hc_attn.base);
        set.add_buffer(&self.hc_attn.scale);
        set.add_buffer(&self.hc_ffn.fn_w);
        set.add_buffer(&self.hc_ffn.base);
        set.add_buffer(&self.hc_ffn.scale);
        set.add_buffer(&self.attn_norm);
        set.add_buffer(&self.ffn_norm);
        set.add_buffer(&self.attn.attn_sink);
        set.add_buffer(&self.attn.wq_a_w);
        set.add_buffer(&self.attn.wq_a_s);
        set.add_buffer(&self.attn.q_norm);
        set.add_buffer(&self.attn.wq_b_w);
        set.add_buffer(&self.attn.wq_b_s);
        set.add_buffer(&self.attn.wkv_w);
        set.add_buffer(&self.attn.wkv_s);
        set.add_buffer(&self.attn.kv_norm);
        set.add_buffer(&self.attn.wo_a_w);
        set.add_buffer(&self.attn.wo_b_w);
        set.add_buffer(&self.attn.wo_b_s);
        if self.owns_shared_expert {
            set.add_buffer(&self.shared_experts.w1_w);
            set.add_buffer(&self.shared_experts.w1_s);
            set.add_buffer(&self.shared_experts.w3_w);
            set.add_buffer(&self.shared_experts.w3_s);
            set.add_buffer(&self.shared_experts.w2_w);
            set.add_buffer(&self.shared_experts.w2_s);
        }
        set.add_buffer(&self.gate.weight);
        set.add_buffer(&self.gate.bias);
        if let Some(bias_vl) = &self.gate.bias_vl {
            set.add_buffer(bias_vl);
        }
        if let Some(bias_no_bos) = &self.gate.bias_no_bos {
            set.add_buffer(bias_no_bos);
        }
        if let Some(bias_vl_no_bos) = &self.gate.bias_vl_no_bos {
            set.add_buffer(bias_vl_no_bos);
        }
        if let Some(comp) = &self.compressor {
            set.add_buffer(&comp.norm);
            set.add_buffer(&comp.wkv);
            if let Some(wgate) = &comp.wgate {
                set.add_buffer(wgate);
            }
        }
        if let Some(idx) = &self.indexer {
            set.add_buffer(&idx.wq_b_w);
            set.add_buffer(&idx.wq_b_s);
            set.add_buffer(&idx.weights_proj);
            if let Some(wk) = &idx.wk {
                set.add_buffer(wk);
            }
            if let Some(k_norm) = &idx.k_norm {
                set.add_buffer(k_norm);
            }
        }
        if let Some(engram) = &self.engram {
            set.add_buffer(&engram.wkv_w);
            set.add_buffer(&engram.wkv_s);
            set.add_buffer(&engram.q_weight);
            set.add_buffer(&engram.k_weight);
            if let EngramTableSource::InMemory {
                embed_weight,
                embed_scales,
            } = &engram.table
            {
                set.add_buffer(embed_weight);
                set.add_buffer(embed_scales);
            }
        }
        match &self.experts {
            LayerExpertStorage::AllResident {
                w1_w,
                w1_s,
                w3_w,
                w3_s,
                w2_w,
                w2_s,
                ..
            } => {
                set.add_buffer(w1_w);
                set.add_buffer(w1_s);
                set.add_buffer(w3_w);
                set.add_buffer(w3_s);
                set.add_buffer(w2_w);
                set.add_buffer(w2_s);
            }
            LayerExpertStorage::Offloaded(pool) => {
                set.add_buffer(pool.w1_w());
                set.add_buffer(pool.w1_s());
                set.add_buffer(pool.w3_w());
                set.add_buffer(pool.w3_s());
                set.add_buffer(pool.w2_w());
                set.add_buffer(pool.w2_s());
            }
        }
        if let Some(expert_to_slot) = &self.expert_to_slot {
            set.add_buffer(expert_to_slot);
        }
    }

    /// Refresh the GPU-side `expert_id -> slot` map from the offloaded expert
    /// pool's current [`SlotTable`](bf_offload::SlotTable).
    pub fn sync_expert_slot_map(&self) {
        let Some(buf) = &self.expert_to_slot else {
            return;
        };
        let pool = match &self.experts {
            LayerExpertStorage::Offloaded(pool) => pool,
            LayerExpertStorage::AllResident { .. } => return,
        };
        let n = self.num_experts;
        if buf.len() < n * 4 {
            return;
        }
        // SAFETY: `expert_to_slot` owns at least `n * 4` bytes; host writes are
        // ordered before the next command buffer by the caller's GPU wait.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u32, n)
        };
        for (e, slot) in dst.iter_mut().enumerate() {
            *slot = pool
                .slot_for(e as u16)
                .map(|s| s as u32)
                .unwrap_or(u32::MAX);
        }
    }

    /// Prepare host-side layer metadata, RoPE tables, Engram rows, and routes.
    fn prepare_forward(
        &self,
        args: &mut LayerForwardArgs<'_>,
        use_precomputed: bool,
    ) -> Result<Option<LayerPrep>> {
        self.prepare_forward_with_opts(args, use_precomputed, false)
    }

    fn prepare_forward_with_opts(
        &self,
        args: &mut LayerForwardArgs<'_>,
        use_precomputed: bool,
        skip_kv_compress: bool,
    ) -> Result<Option<LayerPrep>> {
        let cfg = args.cfg;
        let t = args.t;
        if t == 0 {
            return Ok(None);
        }
        if t > args.scratch.max_rows {
            bail!(
                "layer forward rows {t} exceeds scratch max_rows {}",
                args.scratch.max_rows
            );
        }
        let is_tree_verify = args.scratch.tree_len > 0;
        if is_tree_verify
            && (t != args.scratch.tree_len || t > VERIFY_RAW_MAX_ROWS)
        {
            bail!(
                "invalid tree verify row count {t} (staged {}, max {VERIFY_RAW_MAX_ROWS})",
                args.scratch.tree_len
            );
        }
        let start_pos = args.start_pos as i64;
        let positions: Vec<i64> = (0..t as i64).map(|i| start_pos + i).collect();
        let window = cfg.sliding_window.max(1);
        let ratio = self.ratio;

        let old_local_len = args.cache.local_len.min(window);
        let old_comp_len = args.cache.comp_len;
        let pending_len = if ratio > 1 {
            args.cache.pending_len.min(1)
        } else {
            0
        };
        let (n_new, new_pending, total_rows) = if is_tree_verify {
            (0usize, pending_len, 0usize)
        } else if self.is_kv_source && ratio > 0 {
            if skip_kv_compress {
                (0usize, pending_len, 0usize)
            } else if ratio == 1 {
                (t, 0usize, t)
            } else {
                let total = pending_len + t;
                (total / ratio, total % ratio, total)
            }
        } else {
            (0usize, 0usize, 0usize)
        };
        let comp_positions: Vec<i64> = if !is_tree_verify && self.is_kv_source && ratio > 0 {
            (0..n_new)
                .map(|j| ((old_comp_len + j) * ratio) as i64)
                .collect()
        } else {
            Vec::new()
        };

        let mut idx_buf = if self.is_index_source && !is_tree_verify {
            Some(args.shared.ensure_idx_buffer(
                args.device,
                t,
                cfg.index_topk.max(1),
            )?)
        } else {
            None
        };

        let engram_row_ids = args.engram_row_ids;
        let pos_key = (start_pos, t);
        {
            let scratch = &mut *args.scratch;
            if is_tree_verify {
                // Tree RoPE tables were staged by `precompute_rope_for_tree`.
            } else if self.attn_ratio == 0 {
                if !use_precomputed || scratch.rope_main_key != Some(pos_key) {
                    fill_rope_table(
                        &mut scratch.cos_main,
                        &mut scratch.sin_main,
                        &positions,
                        false,
                        cfg,
                    )?;
                    scratch.rope_main_key = Some(pos_key);
                }
            } else if !use_precomputed || scratch.rope_comp_tok_key != Some(pos_key) {
                fill_rope_table(
                    &mut scratch.cos_comp_tok,
                    &mut scratch.sin_comp_tok,
                    &positions,
                    true,
                    cfg,
                )?;
                scratch.rope_comp_tok_key = Some(pos_key);
            }
            if !is_tree_verify && self.is_kv_source && ratio > 0 && n_new > 0 {
                if ratio == 1 {
                    let key = (old_comp_len, n_new);
                    if !use_precomputed || scratch.rope_comp_r1_key != Some(key) {
                        fill_rope_table(
                            &mut scratch.cos_comp_r1,
                            &mut scratch.sin_comp_r1,
                            &comp_positions,
                            true,
                            cfg,
                        )?;
                        scratch.rope_comp_r1_key = Some(key);
                    }
                } else {
                    let key = (old_comp_len, n_new, ratio);
                    if !use_precomputed || scratch.rope_comp_key != Some(key) {
                        fill_rope_table(
                            &mut scratch.cos_comp,
                            &mut scratch.sin_comp,
                            &comp_positions,
                            true,
                            cfg,
                        )?;
                        scratch.rope_comp_key = Some(key);
                    }
                }
            }
            if let Some(engram) = &self.engram {
                let table_idx = self.engram_table_index.unwrap_or(0);
                let staged = table_idx < 2 && scratch.engram_staged[table_idx];
                if !use_precomputed || !staged {
                    let row_ids = engram_row_ids
                        .ok_or_else(|| anyhow!("engram layer missing row ids"))?;
                    let expected = t * engram.rows_per_token;
                    if row_ids.len() < expected {
                        bail!(
                            "engram row ids length {} < expected {}",
                            row_ids.len(),
                            expected
                        );
                    }
                    scratch.stage_engram_rows(table_idx, engram, &row_ids[..expected])?;
                }
            }
            scratch.fill_routes(t, self.topk);
        }

        let old_index_len = args.shared.index_len;
        let (comp_len_new, m_index, comp_len_attn) = if is_tree_verify {
            if self.is_kv_source {
                let tree_comp_len = old_comp_len + t;
                if ratio > 0
                    && args.cache.layout.max_comp > 0
                    && tree_comp_len > args.cache.layout.max_comp
                {
                    bail!(
                        "compressed KV tree staging capacity {} exceeded ({tree_comp_len}) at layer {}",
                        args.cache.layout.max_comp,
                        self.cfg_layer_idx
                    );
                }
                (old_comp_len, tree_comp_len, tree_comp_len)
            } else {
                (old_comp_len, old_index_len, args.shared.comp_len)
            }
        } else {
            let comp_len_new = old_comp_len + n_new;
            let m_index = if self.is_kv_source {
                comp_len_new
            } else {
                old_index_len
            };
            let comp_len_attn = if self.is_kv_source {
                comp_len_new
            } else {
                args.shared.comp_len
            };
            (comp_len_new, m_index, comp_len_attn)
        };
        let tree_ci_host = if is_tree_verify && self.is_index_source && m_index <= cfg.index_topk.max(1) {
            if m_index < t {
                bail!(
                    "tree indexer width {m_index} < tree rows {t} at layer {}",
                    self.cfg_layer_idx
                );
            }
            let topk = cfg.index_topk.max(1);
            let prefix = m_index - t;
            let masks = if self.attn_ratio > 1 {
                args.scratch.tree_comp_masks_host(pending_len & 1, t)?
            } else {
                args.scratch.tree_masks_host(t)?
            };
            let arc = if let Some(buf) = &args.cache.verify_tree_idx {
                buf.clone()
            } else {
                let buf = Arc::new(
                    args.device
                        .new_buffer(VERIFY_RAW_MAX_ROWS * topk * 4)?,
                );
                args.cache.verify_tree_idx = Some(buf.clone());
                buf
            };
            let needed_bytes = t
                .checked_mul(topk)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| anyhow!("tree ci staging size overflow"))?;
            if arc.len() < needed_bytes {
                bail!("tree ci staging buffer too small");
            }
            // Buffer is shared host/GPU memory and per-layer unique; no GPU
            // work is in flight while a command buffer is being encoded.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(arc.as_mut_ptr(), arc.len())
            };
            for q in 0..t {
                let row_base = q * topk * 4;
                for s in 0..topk {
                    let off = row_base + s * 4;
                    dst[off..off + 4].copy_from_slice(&(-1i32).to_le_bytes());
                }
                let mut slot = 0usize;
                for p in 0..prefix {
                    let off = row_base + slot * 4;
                    dst[off..off + 4].copy_from_slice(&(p as i32).to_le_bytes());
                    slot += 1;
                }
                let mask = masks[q];
                for j in 0..t {
                    if (mask & (1u32 << j)) == 0 {
                        continue;
                    }
                    if slot >= topk {
                        bail!(
                            "tree ci selection overflows topk {topk} at layer {}",
                            self.cfg_layer_idx
                        );
                    }
                    let off = row_base + slot * 4;
                    dst[off..off + 4]
                        .copy_from_slice(&((prefix + j) as i32).to_le_bytes());
                    slot += 1;
                }
            }
            idx_buf = Some(arc);
            true
        } else {
            false
        };
        if self.is_index_source && is_tree_verify && idx_buf.is_none() {
            idx_buf = Some(args.shared.ensure_idx_buffer(
                args.device,
                t,
                cfg.index_topk.max(1),
            )?);
        }
        if self.is_kv_source
            && ratio > 0
            && !is_tree_verify
            && args.cache.layout.max_comp > 0
            && comp_len_new > args.cache.layout.max_comp
        {
            bail!(
                "compressed KV capacity {} exceeded ({comp_len_new}) at layer {}",
                args.cache.layout.max_comp,
                self.cfg_layer_idx
            );
        }
        if m_index > args.scratch.max_comp {
            bail!(
                "index score width {m_index} exceeds scratch max_comp {}",
                args.scratch.max_comp
            );
        }
        Ok(Some(LayerPrep {
            t,
            ratio,
            old_local_len,
            old_comp_len,
            pending_len,
            n_new,
            new_pending,
            total_rows,
            comp_len_new,
            m_index,
            comp_len_attn,
            idx_buf,
            is_tree_verify,
            tree_ci_host,
        }))
    }

    fn encode_common_phase1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        prep: &LayerPrep,
    ) -> Result<()> {
        self.encode_common_phase1_with_opts(enc, args, prep, false)
    }

    fn encode_common_phase1_with_opts(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        prep: &LayerPrep,
        skip_kv_compress: bool,
    ) -> Result<()> {
        self.encode_common_attn_phase_with_opts(enc, args, prep, skip_kv_compress, false)?;
        self.encode_common_ffn_prep_phase(
            enc,
            args.cfg,
            prep.t,
            args.scratch,
            args.kernels,
            false,
            true,
        );
        Ok(())
    }

    fn encode_common_attn_phase_with_opts(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        prep: &LayerPrep,
        skip_kv_compress: bool,
        stop_before_hc_post: bool,
    ) -> Result<()> {
        let cfg = args.cfg;
        let t = prep.t;
        let d = cfg.hidden_size as u32;
        let hc = cfg.hc_mult as u32;
        let h_heads = self.local_num_heads as u32;
        let hd = cfg.head_dim as u32;
        let q_rank = cfg.q_lora_rank as u32;
        let og = self.local_o_groups as u32;
        let o_rank = cfg.o_lora_rank as u32;
        let idxh = cfg.index_n_heads as u32;
        let idxd = cfg.index_head_dim as u32;
        let rd = cfg.qk_rope_head_dim as u32;
        let eps = cfg.rms_norm_eps;
        let window = cfg.sliding_window.max(1);
        let old_local_len = prep.old_local_len;
        let old_comp_len = prep.old_comp_len;
        let ratio = prep.ratio;
        let pending_len = prep.pending_len;
        let n_new = prep.n_new;
        let new_pending = prep.new_pending;
        let total_rows = prep.total_rows;
        let comp_len_attn = prep.comp_len_attn;
        let m_index = prep.m_index;
        let idx_buf = prep.idx_buf.as_ref();
        let is_tree_verify = prep.is_tree_verify;
        let hd_bytes = cfg.head_dim * 2;
        let index_k_fp4 = args.cache.layout.index_k_fp4;
        let index_k_row_bytes = if index_k_fp4 {
            packed_index_k_row_bytes(cfg.index_head_dim)
        } else {
            cfg.index_head_dim * 2
        };

        args.scratch.bos_rows.clear();
        if args.start_pos == 0 {
            args.scratch.bos_rows.push(0);
        }
        let s = &*args.scratch;
        let kernels = args.kernels;
        let mla = args.mla_kernels;
        let t1 = t == 1usize;
        let image_mask = if s.image_mask_active {
            Some(&s.image_mask)
        } else {
            None
        };

        if let Some(engram) = &self.engram {
            let n_rows = (t * engram.rows_per_token) as u32;
            let table_idx = self.engram_table_index.unwrap_or(0);
            let engram_rows_buf: &Buffer = if table_idx < 2 {
                &s.engram_rows_by_table[table_idx]
            } else {
                &s.engram_rows
            };
            mla.engram_dequant_rows_bf16(enc, engram_rows_buf, &s.engram_dequant, n_rows);
            enc.memory_barrier_buffers();
            kernels.act_quant_fp8_gs32(
                enc,
                &s.engram_dequant,
                &s.engram_flat_q,
                t as u32,
                engram.in_dim as u32,
            );
            enc.memory_barrier_buffers();
            kernels.mxfp8_linear_bf16(
                enc,
                &s.engram_flat_q,
                &engram.wkv_w,
                &engram.wkv_s,
                &s.engram_wkv_out,
                t as u32,
                d * (hc + 1),
                engram.in_dim as u32,
            );
            enc.memory_barrier_buffers();
            if let Some(mask) = image_mask {
                mla.engram_gate_add_masked_bf16(
                    enc,
                    &s.h,
                    &s.engram_wkv_out,
                    &engram.q_weight,
                    &engram.k_weight,
                    mask,
                    t as u32,
                    d,
                    eps,
                );
            } else {
                mla.engram_gate_add_bf16(
                    enc,
                    &s.h,
                    &s.engram_wkv_out,
                    &engram.q_weight,
                    &engram.k_weight,
                    t as u32,
                    d,
                    eps,
                );
            }
            enc.memory_barrier_buffers();
        }

        if let Some(cap) = &args.capture_out {
            if let Some(ti) = cfg
                .dspark_target_layer_ids
                .iter()
                .position(|&id| id == self.cfg_layer_idx)
            {
                let cols = (cfg.dspark_target_layer_ids.len().max(1) * cfg.hidden_size) as u32;
                mla.mean_hc_bf16(
                    enc,
                    &s.h,
                    cap.buffer,
                    cap.byte_offset,
                    t as u32,
                    d,
                    cols,
                    (ti * cfg.hidden_size) as u32,
                );
            }
        }

        // HC attn mix + attention pre-norm.
        if t1 {
            kernels.hc_mix_pre_norm_t1(
                enc,
                &s.h,
                &self.hc_attn.fn_w,
                &self.hc_attn.scale,
                &self.hc_attn.base,
                &s.pre,
                &self.attn_norm,
                &s.hc_partials,
                &s.mix_pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else if (2..=32).contains(&t) {
            kernels.hc_mix_pre_norm_batch_bf16(
                enc,
                &s.h,
                &self.hc_attn.fn_w,
                &self.hc_attn.scale,
                &self.hc_attn.base,
                &s.pre,
                &self.attn_norm,
                &s.hc_partials,
                &s.mix_pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                t as u32,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else {
            kernels.hc_mix_sinkhorn_fast(
                enc,
                &s.h,
                &self.hc_attn.fn_w,
                &self.hc_attn.scale,
                &self.hc_attn.base,
                &s.hc_partials,
                &s.mix_pre,
                &s.mix_post,
                &s.mix_comb,
                t as u32,
                d,
                cfg.hc_eps,
            );
            // Attn pre-norm uses the incoming `pre` buffer.
            encode_hc_pre_norm_quant(
                enc,
                kernels,
                &s.h,
                &s.pre,
                &self.attn_norm,
                &s.x,
                &s.xq,
                t,
                cfg.hc_mult,
                d,
            );
            enc.memory_barrier_buffers();
        }

        let (cos_tok, sin_tok) = if self.attn_ratio == 0 {
            (&s.cos_main, &s.sin_main)
        } else {
            (&s.cos_comp_tok, &s.sin_comp_tok)
        };

        // Input projections (T == 1 fuses wq_a + wkv into one dispatch).
        if t1 {
            kernels.mxfp8_dual_linear_bf16(
                enc,
                &s.xq,
                &self.attn.wq_a_w,
                &self.attn.wq_a_s,
                &s.query_lora,
                &self.attn.wkv_w,
                &self.attn.wkv_s,
                &s.kv_input,
                q_rank,
                hd,
                d,
            );
        } else if !(2..=16).contains(&t)
            || !kernels.mxfp8_dual_linear_nax_bf16(
                enc,
                &s.xq,
                &self.attn.wq_a_w,
                &self.attn.wq_a_s,
                &s.query_lora,
                &self.attn.wkv_w,
                &self.attn.wkv_s,
                &s.kv_input,
                t as u32,
                q_rank,
                hd,
                d,
            )
        {
            let used_splitk = encode_mxfp8_linear_bf16_opt_splitk(
                enc,
                kernels,
                s,
                &s.xq,
                &self.attn.wq_a_w,
                &self.attn.wq_a_s,
                &s.query_lora,
                t as u32,
                q_rank,
                d,
            );
            if used_splitk {
                enc.memory_barrier_buffers();
            }
            encode_mxfp8_linear_bf16_opt_splitk(
                enc,
                kernels,
                s,
                &s.xq,
                &self.attn.wkv_w,
                &self.attn.wkv_s,
                &s.kv_input,
                t as u32,
                hd,
                d,
            );
        }
        enc.memory_barrier_buffers();

        let t1_mid = t1
            && q_rank > 0
            && hd > 0
            && q_rank % 32 == 0
            && hd % 32 == 0
            && rd <= hd
            && rd % 2 == 0;
        let batch_mid = (2..=16).contains(&t)
            && q_rank > 0
            && hd > 0
            && q_rank <= 8192
            && hd <= 8192
            && q_rank % 32 == 0
            && hd % 32 == 0
            && rd <= hd
            && rd % 2 == 0;
        let mid_fused = t1_mid || batch_mid;
        if t1_mid {
            kernels.attn_mid_norm_rope_aq_bf16(
                enc,
                &s.query_lora,
                &self.attn.q_norm,
                &s.qr,
                &s.qr_q,
                &s.kv_input,
                &self.attn.kv_norm,
                &s.kv_norm,
                &s.kv_rope,
                cos_tok,
                sin_tok,
                q_rank,
                hd,
                rd,
                eps,
            );
        } else if batch_mid {
            kernels.attn_mid_norm_rope_aq_batch_bf16(
                enc,
                &s.query_lora,
                &self.attn.q_norm,
                &s.qr,
                &s.qr_q,
                &s.kv_input,
                &self.attn.kv_norm,
                &s.kv_norm,
                &s.kv_rope,
                cos_tok,
                sin_tok,
                q_rank,
                hd,
                rd,
                eps,
                t as u32,
            );
        } else {
            kernels.rmsnorm_act_quant_bf16(
                enc,
                &s.query_lora,
                &self.attn.q_norm,
                &s.qr,
                &s.qr_q,
                t as u32,
                q_rank,
                eps,
            );
            kernels.rmsnorm_bf16(
                enc,
                &s.kv_input,
                &self.attn.kv_norm,
                &s.kv_norm,
                t as u32,
                hd,
                eps,
            );
        }
        enc.memory_barrier_buffers();

        let q_out = h_heads * hd;
        let t1_wqb = t1
            && q_out > 0
            && q_out % 4 == 0
            && q_rank % 32 == 0
            && hd > 0
            && hd % 4 == 0
            && rd > 0
            && rd <= hd
            && (hd - rd) % 4 == 0
            && rd % 2 == 0;
        let mut did_assemble = false;
        if t1_wqb {
            if !mid_fused {
                kernels.rope_act_quant_bf16(
                    enc,
                    &s.kv_norm,
                    cos_tok,
                    sin_tok,
                    &s.kv_rope,
                    1,
                    1,
                    hd,
                    rd,
                    false,
                );
            }
            kernels.mxfp8_wqb_rope_assemble_t1(
                enc,
                &s.qr_q,
                &self.attn.wq_b_w,
                &self.attn.wq_b_s,
                cos_tok,
                sin_tok,
                &s.q_rope,
                args.cache.local_kv.as_ref(),
                &s.kv_rope,
                &s.local_work,
                old_local_len as u32,
                t as u32,
                q_out,
                q_rank,
                hd,
                rd,
            );
            did_assemble = true;
            if !mid_fused {
                enc.memory_barrier_buffers();
            }
        } else {
            let fused_wqb = (2..=16).contains(&t)
                && kernels.mxfp8_wqb_rope_nax_bf16(
                    enc,
                    &s.qr_q,
                    &self.attn.wq_b_w,
                    &self.attn.wq_b_s,
                    cos_tok,
                    sin_tok,
                    &s.q_rope,
                    t as u32,
                    q_out,
                    q_rank,
                    hd,
                    rd,
                );
            if !fused_wqb {
                encode_mxfp8_linear_bf16_opt_splitk(
                    enc,
                    kernels,
                    s,
                    &s.qr_q,
                    &self.attn.wq_b_w,
                    &self.attn.wq_b_s,
                    &s.q_proj,
                    t as u32,
                    q_out,
                    q_rank,
                );
            }
            if !mid_fused {
                kernels.rope_act_quant_bf16(
                    enc,
                    &s.kv_norm,
                    cos_tok,
                    sin_tok,
                    &s.kv_rope,
                    t as u32,
                    1,
                    hd,
                    rd,
                    false,
                );
            }
            // With the fused mid norm+RoPE, `qr_q`/`kv_rope` are already
            // synced before the mid barrier and the fused `wq_b`+RoPE output
            // is only consumed after the local-KV assembly/attention barrier,
            // so the extra barrier can be skipped.
            if !mid_fused || !fused_wqb {
                enc.memory_barrier_buffers();
            }
            if !fused_wqb {
                encode_rope_offset(
                    enc,
                    &kernels.rope_bf16,
                    &s.q_proj,
                    0,
                    cos_tok,
                    sin_tok,
                    &s.q_rope,
                    0,
                    t as u32,
                    h_heads,
                    hd,
                    rd,
                    false,
                );
            }
        }

        // ---- Compressor -------------------------------------------------
        if !skip_kv_compress && self.is_kv_source && ratio > 0 {
            let comp = self
                .compressor
                .as_ref()
                .ok_or_else(|| anyhow!("missing compressor weights"))?;
            let wgate = if ratio > 1 {
                Some(
                    comp.wgate
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing compressor.wgate"))?,
                )
            } else {
                None
            };
            encode_bf16_linear(
                enc,
                kernels,
                mla,
                &s.x,
                &comp.wkv,
                &s.comp_kv_raw,
                t as u32,
                hd,
                d,
            );
            if let Some(wgate) = wgate {
                encode_bf16_linear(
                    enc,
                    kernels,
                    mla,
                    &s.x,
                    wgate,
                    &s.comp_gate_raw,
                    t as u32,
                    hd,
                    d,
                );
            }
            enc.memory_barrier_buffers();
            if is_tree_verify {
                // Preserve raw per-node compressor rows for the winning-path
                // commit and compute per-node tree compressed keys without
                // touching the committed `comp_kv` / `index_k` prefix.
                let verify_kv = args
                    .cache
                    .verify_comp_kv_raw
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing verify_comp_kv_raw buffer"))?;
                mla.copy_bf16(
                    enc,
                    &s.comp_kv_raw,
                    0,
                    verify_kv,
                    0,
                    t as u32 * hd,
                );
                if ratio > 1 {
                    let verify_gate = args
                        .cache
                        .verify_comp_gate_raw
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing verify_comp_gate_raw buffer"))?;
                    mla.copy_bf16(
                        enc,
                        &s.comp_gate_raw,
                        0,
                        verify_gate,
                        0,
                        t as u32 * hd,
                    );
                }
                enc.memory_barrier_buffers();
                if ratio == 1 {
                    mla.compress_kv_ratio1_bf16(
                        enc,
                        &s.comp_kv_raw,
                        &comp.norm,
                        &s.tree_comp_latent,
                        t as u32,
                        hd,
                        eps,
                    );
                    enc.memory_barrier_buffers();
                    encode_rope_offset(
                        enc,
                        &kernels.rope_bf16,
                        &s.tree_comp_latent,
                        0,
                        &s.cos_comp_r1,
                        &s.sin_comp_r1,
                        &s.tree_comp_rope,
                        0,
                        t as u32,
                        1,
                        hd,
                        rd,
                        false,
                    );
                    enc.memory_barrier_buffers();
                } else {
                    // Build one raw pair per tree node: completing nodes pair
                    // the branch parent with the node (or the pending prefix
                    // token with root node 0 when `pending_len == 1`).
                    let tree_pos = s.tree_positions_host(t)?;
                    let tree_masks = s.tree_masks_host(t)?;
                    let mask_limit = if t >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << t) - 1
                    };
                    for q in 0..t {
                        let depth = tree_pos[q]
                            .checked_sub(args.start_pos as i32)
                            .ok_or_else(|| {
                                anyhow!("tree node {q} position precedes start_pos")
                            })?;
                        if depth < 0 {
                            bail!("tree node {q} has negative depth");
                        }
                        let depth = depth as usize;
                        let completing = (pending_len + depth + 1) % ratio == 0;
                        let row0_src = if completing && depth == 0 {
                            let pkv = args
                                .cache
                                .pending_kv
                                .as_ref()
                                .ok_or_else(|| anyhow!("missing pending_kv buffer"))?;
                            let pgate = args
                                .cache
                                .pending_gate
                                .as_ref()
                                .ok_or_else(|| anyhow!("missing pending_gate buffer"))?;
                            mla.copy_bf16(
                                enc,
                                pkv,
                                0,
                                &s.tree_comp_kv_all,
                                (2 * q) * hd_bytes,
                                hd,
                            );
                            mla.copy_bf16(
                                enc,
                                pgate,
                                0,
                                &s.tree_comp_gate_all,
                                (2 * q) * hd_bytes,
                                hd,
                            );
                            None
                        } else if completing {
                            let anc = tree_masks[q] & !(1u32 << q) & mask_limit;
                            if anc == 0 {
                                bail!("tree node {q} missing parent in tree_mask");
                            }
                            let parent = 31 - anc.leading_zeros() as usize;
                            if parent >= q {
                                bail!("tree node {q} parent {parent} is not topological");
                            }
                            Some(parent)
                        } else {
                            Some(q)
                        };
                        if let Some(src) = row0_src {
                            mla.copy_bf16(
                                enc,
                                &s.comp_kv_raw,
                                src * hd_bytes,
                                &s.tree_comp_kv_all,
                                (2 * q) * hd_bytes,
                                hd,
                            );
                            mla.copy_bf16(
                                enc,
                                &s.comp_gate_raw,
                                src * hd_bytes,
                                &s.tree_comp_gate_all,
                                (2 * q) * hd_bytes,
                                hd,
                            );
                        }
                        mla.copy_bf16(
                            enc,
                            &s.comp_kv_raw,
                            q * hd_bytes,
                            &s.tree_comp_kv_all,
                            (2 * q + 1) * hd_bytes,
                            hd,
                        );
                        mla.copy_bf16(
                            enc,
                            &s.comp_gate_raw,
                            q * hd_bytes,
                            &s.tree_comp_gate_all,
                            (2 * q + 1) * hd_bytes,
                            hd,
                        );
                    }
                    enc.memory_barrier_buffers();
                    mla.compress_kv_ratio2_bf16(
                        enc,
                        &s.tree_comp_kv_all,
                        &s.tree_comp_gate_all,
                        &comp.norm,
                        &s.tree_comp_latent,
                        (2 * t) as u32,
                        hd,
                        eps,
                    );
                    enc.memory_barrier_buffers();
                    encode_rope_offset(
                        enc,
                        &kernels.rope_bf16,
                        &s.tree_comp_latent,
                        0,
                        &s.cos_comp,
                        &s.sin_comp,
                        &s.tree_comp_rope,
                        0,
                        t as u32,
                        1,
                        hd,
                        rd,
                        false,
                    );
                    enc.memory_barrier_buffers();
                }
                let staged_rows = old_comp_len.checked_add(t).ok_or_else(|| {
                    anyhow!("compressed KV tree staging row count overflow")
                })?;
                if args.cache.layout.max_comp > 0
                    && staged_rows > args.cache.layout.max_comp
                {
                    bail!(
                        "compressed KV tree staging capacity {} exceeded ({staged_rows}) at layer {}",
                        args.cache.layout.max_comp,
                        self.cfg_layer_idx
                    );
                }
                let ckv = args
                    .cache
                    .comp_kv
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing comp_kv cache buffer"))?;
                if args.cache.layout.comp_kv_fp4 {
                    let fp4_row_bytes = packed_row_bytes(hd as usize);
                    let end_bytes = staged_rows
                        .checked_mul(fp4_row_bytes)
                        .ok_or_else(|| anyhow!("compressed KV tree staging size overflow"))?;
                    if ckv.len() < end_bytes {
                        bail!(
                            "comp_kv buffer too short for tree staging ({end_bytes} bytes, have {}) at layer {}",
                            ckv.len(),
                            self.cfg_layer_idx
                        );
                    }
                    mla.pack_fp4_gs16_e4m3_at(
                        enc,
                        &s.tree_comp_rope,
                        ckv.as_ref(),
                        old_comp_len * fp4_row_bytes,
                        t as u32,
                        hd,
                    );
                } else {
                    let end_bytes = staged_rows
                        .checked_mul(hd_bytes)
                        .ok_or_else(|| anyhow!("compressed KV tree staging size overflow"))?;
                    if ckv.len() < end_bytes {
                        bail!(
                            "comp_kv buffer too short for tree staging ({end_bytes} bytes, have {}) at layer {}",
                            ckv.len(),
                            self.cfg_layer_idx
                        );
                    }
                    mla.act_quant_fp4_gs16_e4m3(
                        enc,
                        &s.tree_comp_rope,
                        &s.tree_comp_bf16,
                        t as u32,
                        hd,
                    );
                    enc.memory_barrier_buffers();
                    mla.copy_bf16(
                        enc,
                        &s.tree_comp_bf16,
                        0,
                        ckv.as_ref(),
                        old_comp_len * hd_bytes,
                        t as u32 * hd,
                    );
                }
                enc.memory_barrier_buffers();
            } else if ratio == 1 {
                mla.compress_kv_ratio1_bf16(
                    enc,
                    &s.comp_kv_raw,
                    &comp.norm,
                    &s.comp_latent,
                    t as u32,
                    hd,
                    eps,
                );
                enc.memory_barrier_buffers();
            } else {
                if t > 1
                    && t <= VERIFY_RAW_MAX_ROWS
                    && let (Some(verify_kv), Some(verify_gate)) = (
                        args.cache.verify_comp_kv_raw.as_ref(),
                        args.cache.verify_comp_gate_raw.as_ref(),
                    )
                {
                    mla.copy_bf16(
                        enc,
                        &s.comp_kv_raw,
                        0,
                        verify_kv,
                        0,
                        t as u32 * hd,
                    );
                    mla.copy_bf16(
                        enc,
                        &s.comp_gate_raw,
                        0,
                        verify_gate,
                        0,
                        t as u32 * hd,
                    );
                    enc.memory_barrier_buffers();
                }
                if pending_len == 1 {
                    let pkv = args
                        .cache
                        .pending_kv
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing pending_kv buffer"))?;
                    let pgate = args
                        .cache
                        .pending_gate
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing pending_gate buffer"))?;
                    mla.copy_bf16(enc, pkv, 0, &s.comp_kv_all, 0, hd);
                    mla.copy_bf16(enc, pgate, 0, &s.comp_gate_all, 0, hd);
                    enc.memory_barrier_buffers();
                }
                mla.copy_bf16(
                    enc,
                    &s.comp_kv_raw,
                    0,
                    &s.comp_kv_all,
                    pending_len * hd as usize * 2,
                    t as u32 * hd,
                );
                mla.copy_bf16(
                    enc,
                    &s.comp_gate_raw,
                    0,
                    &s.comp_gate_all,
                    pending_len * hd as usize * 2,
                    t as u32 * hd,
                );
                enc.memory_barrier_buffers();
                mla.compress_kv_ratio2_bf16(
                    enc,
                    &s.comp_kv_all,
                    &s.comp_gate_all,
                    &comp.norm,
                    &s.comp_latent,
                    total_rows as u32,
                    hd,
                    eps,
                );
                enc.memory_barrier_buffers();
                if new_pending == 1 {
                    let pkv = args
                        .cache
                        .pending_kv
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing pending_kv buffer"))?;
                    let pgate = args
                        .cache
                        .pending_gate
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing pending_gate buffer"))?;
                    let last_row = total_rows - 1;
                    mla.copy_bf16(
                        enc,
                        &s.comp_kv_all,
                        last_row * hd as usize * 2,
                        pkv,
                        0,
                        hd,
                    );
                    mla.copy_bf16(
                        enc,
                        &s.comp_gate_all,
                        last_row * hd as usize * 2,
                        pgate,
                        0,
                        hd,
                    );
                    enc.memory_barrier_buffers();
                }
            }
        }

        // ---- Indexer ----------------------------------------------------
        if self.is_index_source {
            let idx = self
                .indexer
                .as_ref()
                .ok_or_else(|| anyhow!("missing indexer weights"))?;
            let skip_indexer_scoring =
                !is_tree_verify && should_skip_indexer_scoring(m_index, cfg.index_topk);
            if !skip_indexer_scoring {
                encode_mxfp8_linear_bf16_opt_splitk(
                    enc,
                    kernels,
                    s,
                    &s.qr_q,
                    &idx.wq_b_w,
                    &idx.wq_b_s,
                    &s.idx_q_proj,
                    t as u32,
                    idxh * idxd,
                    q_rank,
                );
                encode_bf16_linear(
                    enc,
                    kernels,
                    mla,
                    &s.x,
                    &idx.weights_proj,
                    &s.idx_weights_bf16,
                    t as u32,
                    idxh,
                    d,
                );
                enc.memory_barrier_buffers();
                encode_rope_offset(
                    enc,
                    &kernels.rope_bf16,
                    &s.idx_q_proj,
                    0,
                    &s.cos_comp_tok,
                    &s.sin_comp_tok,
                    &s.idx_q_rope,
                    0,
                    t as u32,
                    idxh,
                    idxd,
                    rd,
                    false,
                );
                enc.memory_barrier_buffers();
                mla.act_quant_fp4_gs32_e8m0(
                    enc,
                    &s.idx_q_rope,
                    &s.idx_q_rope,
                    t as u32 * idxh,
                    idxd,
                );
                let wscale =
                    ((cfg.index_head_dim * cfg.index_n_heads) as f32).powf(-0.5);
                mla.scale_bf16_to_f32(
                    enc,
                    &s.idx_weights_bf16,
                    &s.idx_weights,
                    t as u32 * idxh,
                    wscale,
                );
                enc.memory_barrier_buffers();
            }

            let (cos_comp_buf, sin_comp_buf) = if ratio == 1 {
                (&s.cos_comp_r1, &s.sin_comp_r1)
            } else {
                (&s.cos_comp, &s.sin_comp)
            };

            if index_k_cache_population_needed(
                self.is_kv_source,
                n_new,
                is_tree_verify,
            ) {
                let wk = idx
                    .wk
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing indexer.wk"))?;
                let kn = idx
                    .k_norm
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing indexer.k_norm"))?;
                let (src_buf, dst_raw, dst_norm, dst_rope, rows) = if is_tree_verify {
                    (
                        &s.tree_comp_latent,
                        &s.tree_idx_k_raw,
                        &s.tree_idx_k_norm,
                        &s.tree_idx_k_rope,
                        t,
                    )
                } else {
                    (
                        &s.comp_latent,
                        &s.idx_k_raw,
                        &s.idx_k_norm,
                        &s.idx_k_rope,
                        n_new,
                    )
                };
                encode_bf16_linear(
                    enc,
                    kernels,
                    mla,
                    src_buf,
                    wk,
                    dst_raw,
                    rows as u32,
                    idxd,
                    hd,
                );
                enc.memory_barrier_buffers();
                kernels.rmsnorm_bf16(
                    enc,
                    dst_raw,
                    kn,
                    dst_norm,
                    rows as u32,
                    idxd,
                    eps,
                );
                enc.memory_barrier_buffers();
                encode_rope_offset(
                    enc,
                    &kernels.rope_bf16,
                    dst_norm,
                    0,
                    cos_comp_buf,
                    sin_comp_buf,
                    dst_rope,
                    0,
                    rows as u32,
                    1,
                    idxd,
                    rd,
                    false,
                );
                enc.memory_barrier_buffers();
                let ik = args
                    .cache
                    .index_k
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing index_k cache buffer"))?;
                if index_k_fp4 {
                    mla.pack_fp4_gs32_e8m0_at(
                        enc,
                        dst_rope,
                        ik,
                        old_comp_len * index_k_row_bytes,
                        rows as u32,
                        idxd,
                    );
                } else {
                    mla.act_quant_fp4_gs32_e8m0(
                        enc,
                        dst_rope,
                        dst_rope,
                        rows as u32,
                        idxd,
                    );
                    enc.memory_barrier_buffers();
                    mla.copy_bf16(
                        enc,
                        dst_rope,
                        0,
                        ik,
                        old_comp_len * index_k_row_bytes,
                        rows as u32 * idxd,
                    );
                }
                enc.memory_barrier_buffers();
            }

            let index_k_arc = if self.is_kv_source {
                args.cache
                    .index_k
                    .clone()
                    .ok_or_else(|| anyhow!("missing index_k cache buffer"))?
            } else {
                args.shared
                    .index_k
                    .clone()
                    .ok_or_else(|| anyhow!("missing shared index_k state"))?
            };
            let index_k_buf: &Buffer = index_k_arc.as_ref();
            if index_k_buf.len() < m_index.saturating_mul(index_k_row_bytes) {
                bail!(
                    "index_k buffer too short for scoring width {m_index} at layer {}",
                    self.cfg_layer_idx
                );
            }
            let topk_u32 = cfg.index_topk as u32;
            let out_idx = idx_buf.unwrap().as_ref();
            if skip_indexer_scoring {
                // Every visible compressed key fits inside top-k:
                // `sparse_indexer_topk_select` writes `0..visible` (then `-1`)
                // without reading scores, so skip the score GEMMs and
                // candidate pruning while still dispatching it to populate
                // `out_idx`.
                let tile = indexer_tile_rows(t, m_index, s.idx_scores_capacity);
                let mut row0 = 0usize;
                while row0 < t {
                    let tile_t = (t - row0).min(tile);
                    let tile_start_pos = (args.start_pos + row0) as i32;
                    mla.sparse_indexer_topk_select_at(
                        enc,
                        &s.idx_scores,
                        0,
                        out_idx,
                        row0 * cfg.index_topk * 4,
                        tile_t as u32,
                        m_index as u32,
                        topk_u32,
                        self.attn_ratio as u32,
                        tile_start_pos,
                    );
                    enc.memory_barrier_buffers();
                    row0 += tile_t;
                }
            } else if is_tree_verify {
                // Tree mode uses tree-masked scoring plus a host-staged `ci`
                // for the early-context case where the linear kernel
                // short-circuits. Once the compressed width exceeds the same
                // 2048-column candidate threshold as linear decode, the
                // candidate source layer prunes prefix blocks and downstream
                // index-source layers score only the selected candidate
                // blocks (plus the forced trailing tree-column blocks).
                if !prep.tree_ci_host {
                    if m_index < t {
                        bail!(
                            "tree indexer width {m_index} < tree rows {t} at layer {}",
                            self.cfg_layer_idx
                        );
                    }
                    let prefix_comp_len = m_index - t;
                    let topk_usize = cfg.index_topk.max(1);
                    let m_scores = m_index;
                    debug_assert!(m_scores > topk_usize);
                    if index_k_buf.len()
                        < m_scores.saturating_mul(index_k_row_bytes)
                    {
                        bail!(
                            "index_k buffer too short for tree scoring width {m_scores} at layer {}",
                            self.cfg_layer_idx
                        );
                    }
                    let ratio_i64 = self.attn_ratio.max(1) as i64;
                    let q_start_large_i64 = (m_scores as i64) * ratio_i64 - 1;
                    let q_start_large = i32::try_from(q_start_large_i64).map_err(|_| {
                        anyhow!("tree indexer q_start_pos overflow")
                    })?;
                    let block_size = cfg.candidate_block_size;
                    let use_candidates = m_scores > 2048
                        && block_size > 0
                        && cfg.candidate_topk_blocks > 0;
                    let is_candidate_source = use_candidates
                        && self.cfg_layer_idx == cfg.candidate_source_layer_id;
                    let use_pruned = use_candidates
                        && self.cfg_layer_idx > cfg.candidate_source_layer_id
                        && args.shared.candidates.is_some()
                        && args.shared.candidate_cols > 0;
                    let mask_buf = if self.attn_ratio > 1 {
                        &s.tree_comp_mask[pending_len & 1]
                    } else {
                        &s.tree_mask
                    };
                    if use_pruned {
                        let cand_cols = args.shared.candidate_cols;
                        let blocks =
                            args.shared.candidates.as_ref().unwrap().clone();
                        let layout = tree_candidate_layout(
                            m_scores,
                            prefix_comp_len,
                            t,
                            block_size,
                            cand_cols,
                        )?;
                        let width = layout.width;
                        if width > s.idx_scores_capacity {
                            bail!(
                                "pruned tree indexer score tile width {width} floats exceeds scratch capacity {}",
                                s.idx_scores_capacity
                            );
                        }
                        let tile =
                            indexer_tile_rows(t, width, s.idx_scores_capacity);
                        debug_assert!(
                            tile == 0
                                || tile.saturating_mul(width)
                                    <= s.idx_scores_capacity
                        );
                        let mut row0 = 0usize;
                        while row0 < t {
                            let tile_t = (t - row0).min(tile);
                            encode_pruned_indexer_scores_tile(
                                enc,
                                mla,
                                &s.idx_q_rope,
                                row0 * idxh as usize * idxd as usize * 2,
                                &s.idx_weights,
                                row0 * idxh as usize * 4,
                                index_k_buf,
                                blocks.as_ref(),
                                row0 * cand_cols * 4,
                                &s.idx_scores,
                                tile_t as u32,
                                idxh,
                                idxd,
                                m_scores as u32,
                                self.attn_ratio as u32,
                                q_start_large,
                                block_size as u32,
                                cand_cols as u32,
                                index_k_fp4,
                            );
                            enc.memory_barrier_buffers();
                            mla.sparse_indexer_scores_tree_mask_f32_masked_at(
                                enc,
                                &s.idx_scores,
                                0,
                                mask_buf,
                                row0 * 4,
                                tile_t as u32,
                                width as u32,
                                layout.tree_key_start as u32,
                                layout.tree_key_count as u32,
                            );
                            enc.memory_barrier_buffers();
                            encode_pruned_indexer_candidate_select_tile(
                                enc,
                                mla,
                                &s.idx_scores,
                                blocks.as_ref(),
                                row0 * cand_cols * 4,
                                out_idx,
                                row0 * cfg.index_topk * 4,
                                tile_t as u32,
                                width as u32,
                                cand_cols as u32,
                                topk_u32,
                                block_size as u32,
                            );
                            enc.memory_barrier_buffers();
                            row0 += tile_t;
                        }
                    } else {
                        let score_floats =
                            t.checked_mul(m_scores).ok_or_else(|| {
                                anyhow!("tree indexer score size overflow")
                            })?;
                        if score_floats > s.idx_scores_capacity {
                            bail!(
                                "tree indexer scores need {score_floats} floats, scratch capacity {} (layer {})",
                                s.idx_scores_capacity,
                                self.cfg_layer_idx
                            );
                        }
                        if index_k_fp4 {
                            mla.sparse_indexer_scores_fp4_at(
                                enc,
                                &s.idx_q_rope,
                                0,
                                &s.idx_weights,
                                0,
                                index_k_buf,
                                &s.idx_scores,
                                0,
                                t as u32,
                                idxh,
                                idxd,
                                m_scores as u32,
                                self.attn_ratio as u32,
                                q_start_large,
                            );
                        } else {
                            mla.sparse_indexer_scores_bf16_at(
                                enc,
                                &s.idx_q_rope,
                                0,
                                &s.idx_weights,
                                0,
                                index_k_buf,
                                &s.idx_scores,
                                0,
                                t as u32,
                                idxh,
                                idxd,
                                m_scores as u32,
                                self.attn_ratio as u32,
                                q_start_large,
                            );
                        }
                        enc.memory_barrier_buffers();
                        let mut chunk_start = prefix_comp_len;
                        while chunk_start < m_scores {
                            let chunk_len =
                                (m_scores - chunk_start).min(32);
                            mla.sparse_indexer_scores_tree_mask_f32_at(
                                enc,
                                &s.idx_scores,
                                0,
                                mask_buf,
                                t as u32,
                                m_scores as u32,
                                chunk_start as u32,
                                chunk_len as u32,
                            );
                            chunk_start += chunk_len;
                        }
                        enc.memory_barrier_buffers();
                        let mut candidate_blocks = None;
                        let mut candidate_cols = 0usize;
                        if is_candidate_source {
                            candidate_cols = tree_candidate_source_cols(
                                m_scores,
                                prefix_comp_len,
                                block_size,
                                cfg.candidate_topk_blocks,
                            )?;
                            let layout = tree_candidate_layout(
                                m_scores,
                                prefix_comp_len,
                                t,
                                block_size,
                                candidate_cols,
                            )?;
                            debug_assert_eq!(
                                layout.candidate_cols, candidate_cols
                            );
                            let blocks = args
                                .shared
                                .ensure_candidate_buffer(
                                    args.device,
                                    t,
                                    candidate_cols,
                                )?;
                            // Force every block covering the trailing staged
                            // tree compressed columns (prefix_comp_len..m_index)
                            // to +INFINITY so all visible tree keys stay in
                            // the candidate pool; the added candidate_cols
                            // slots preserve linear decode's prefix budget.
                            encode_candidate_blocks_force_tail_at(
                                enc,
                                mla,
                                s,
                                &s.idx_scores,
                                blocks.as_ref(),
                                0,
                                t as u32,
                                m_scores as u32,
                                candidate_cols as u32,
                                block_size as u32,
                                self.attn_ratio as u32,
                                q_start_large,
                                (prefix_comp_len / block_size) as u32,
                            );
                            enc.memory_barrier_buffers();
                            candidate_blocks = Some(blocks);
                        }
                        mla.sparse_indexer_topk_select_at(
                            enc,
                            &s.idx_scores,
                            0,
                            out_idx,
                            0,
                            t as u32,
                            m_scores as u32,
                            topk_u32,
                            self.attn_ratio as u32,
                            q_start_large,
                        );
                        enc.memory_barrier_buffers();
                        if let Some(blocks) = candidate_blocks {
                            args.shared.candidates = Some(blocks);
                            args.shared.candidate_cols = candidate_cols;
                        }
                    }
                }
            } else {
            let block_size = cfg.candidate_block_size;
            let use_candidates = m_index > 2048
                && block_size > 0
                && cfg.candidate_topk_blocks > 0;
            let is_candidate_source = use_candidates
                && self.cfg_layer_idx == cfg.candidate_source_layer_id;
            let use_pruned = use_candidates
                && self.cfg_layer_idx > cfg.candidate_source_layer_id
                && args.shared.candidates.is_some()
                && args.shared.candidate_cols > 0;
            if use_pruned {
                let cand_cols = args.shared.candidate_cols;
                let blocks = args.shared.candidates.as_ref().unwrap().clone();
                let width = cand_cols.saturating_mul(block_size);
                if width > s.idx_scores_capacity {
                    bail!(
                        "pruned indexer score tile width {width} floats exceeds scratch capacity {}",
                        s.idx_scores_capacity
                    );
                }
                let tile = indexer_tile_rows(t, width, s.idx_scores_capacity);
                debug_assert!(
                    tile == 0 || tile.saturating_mul(width) <= s.idx_scores_capacity
                );
                let mut row0 = 0usize;
                while row0 < t {
                    let tile_t = (t - row0).min(tile);
                    let tile_start_pos = (args.start_pos + row0) as i32;
                    encode_pruned_indexer_scores_tile(
                        enc,
                        mla,
                        &s.idx_q_rope,
                        row0 * idxh as usize * idxd as usize * 2,
                        &s.idx_weights,
                        row0 * idxh as usize * 4,
                        index_k_buf,
                        blocks.as_ref(),
                        row0 * cand_cols * 4,
                        &s.idx_scores,
                        tile_t as u32,
                        idxh,
                        idxd,
                        m_index as u32,
                        self.attn_ratio as u32,
                        tile_start_pos,
                        block_size as u32,
                        cand_cols as u32,
                        index_k_fp4,
                    );
                    enc.memory_barrier_buffers();
                    encode_pruned_indexer_candidate_select_tile(
                        enc,
                        mla,
                        &s.idx_scores,
                        blocks.as_ref(),
                        row0 * cand_cols * 4,
                        out_idx,
                        row0 * cfg.index_topk * 4,
                        tile_t as u32,
                        width as u32,
                        cand_cols as u32,
                        topk_u32,
                        block_size as u32,
                    );
                    enc.memory_barrier_buffers();
                    row0 += tile_t;
                }
            } else {
                let mut candidate_blocks = None;
                let mut candidate_cols = 0usize;
                if is_candidate_source {
                    let n_blocks = m_index.div_ceil(block_size);
                    candidate_cols = cfg.candidate_topk_blocks.min(n_blocks).max(1);
                    candidate_blocks = Some(args.shared.ensure_candidate_buffer(
                        args.device,
                        t,
                        candidate_cols,
                    )?);
                }
                let tile = indexer_tile_rows(t, m_index, s.idx_scores_capacity);
                let mut row0 = 0usize;
                while row0 < t {
                    let tile_t = (t - row0).min(tile);
                    let tile_start_pos = (args.start_pos + row0) as i32;
                    if m_index > 0 {
                        if index_k_fp4 {
                            mla.sparse_indexer_scores_fp4_at(
                                enc,
                                &s.idx_q_rope,
                                row0 * idxh as usize * idxd as usize * 2,
                                &s.idx_weights,
                                row0 * idxh as usize * 4,
                                index_k_buf,
                                &s.idx_scores,
                                0,
                                tile_t as u32,
                                idxh,
                                idxd,
                                m_index as u32,
                                self.attn_ratio as u32,
                                tile_start_pos,
                            );
                        } else {
                            mla.sparse_indexer_scores_bf16_at(
                                enc,
                                &s.idx_q_rope,
                                row0 * idxh as usize * idxd as usize * 2,
                                &s.idx_weights,
                                row0 * idxh as usize * 4,
                                index_k_buf,
                                &s.idx_scores,
                                0,
                                tile_t as u32,
                                idxh,
                                idxd,
                                m_index as u32,
                                self.attn_ratio as u32,
                                tile_start_pos,
                            );
                        }
                        enc.memory_barrier_buffers();
                    }
                    if let Some(blocks) = candidate_blocks.as_ref() {
                        encode_candidate_blocks_force_tail_at(
                            enc,
                            mla,
                            s,
                            &s.idx_scores,
                            blocks.as_ref(),
                            row0 * candidate_cols * 4,
                            tile_t as u32,
                            m_index as u32,
                            candidate_cols as u32,
                            block_size as u32,
                            self.attn_ratio as u32,
                            tile_start_pos,
                            u32::MAX,
                        );
                        enc.memory_barrier_buffers();
                    }
                    mla.sparse_indexer_topk_select_at(
                        enc,
                        &s.idx_scores,
                        0,
                        out_idx,
                        row0 * cfg.index_topk * 4,
                        tile_t as u32,
                        m_index as u32,
                        topk_u32,
                        self.attn_ratio as u32,
                        tile_start_pos,
                    );
                    enc.memory_barrier_buffers();
                    row0 += tile_t;
                }
                if let Some(blocks) = candidate_blocks {
                    args.shared.candidates = Some(blocks.clone());
                    args.shared.candidate_cols = candidate_cols;
                }
            }
            }
        }

        // ---- Compressed KV rope + append --------------------------------
        if !is_tree_verify && self.is_kv_source && ratio > 0 && n_new > 0 {
            let (cos_comp_buf, sin_comp_buf) = if ratio == 1 {
                (&s.cos_comp_r1, &s.sin_comp_r1)
            } else {
                (&s.cos_comp, &s.sin_comp)
            };
            encode_rope_offset(
                enc,
                &kernels.rope_bf16,
                &s.comp_latent,
                0,
                cos_comp_buf,
                sin_comp_buf,
                &s.comp_rope,
                0,
                n_new as u32,
                1,
                hd,
                rd,
                false,
            );
            enc.memory_barrier_buffers();
            let ckv = args
                .cache
                .comp_kv
                .as_ref()
                .ok_or_else(|| anyhow!("missing comp_kv cache buffer"))?;
            // DeepSeek V4.1 FP4-quantizes compressed KV (group_size=16, e4m3
            // scale) into packed 4-bit storage (288 B/row at D=512) directly.
            mla.pack_fp4_gs16_e4m3_at(
                enc,
                &s.comp_rope,
                ckv,
                old_comp_len * packed_row_bytes(hd as usize),
                n_new as u32,
                hd as u32,
            );
            enc.memory_barrier_buffers();
        }

        // ---- Assemble local window + attention --------------------------
        let keep = (old_local_len + t).min(window);
        let src_row = old_local_len + t - keep;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let mut did_rope_aq = false;
        let mut did_local_kv_copy = false;
        let nax_mla = nax_mla_available(kernels, h_heads, hd);
        if is_tree_verify {
            let prefix_start_pos = i32::try_from(
                args.cache.offset as i64 - old_local_len as i64,
            )
            .map_err(|_| anyhow!("tree local kv prefix start position overflow"))?;
            mla.copy_bf16(
                enc,
                &s.kv_rope,
                0,
                &args.cache.verify_tree_local_kv,
                0,
                t as u32 * hd,
            );
            if self.attn_ratio == 0 {
                if old_local_len > 0 {
                    kernels.assemble_local_kv_bf16(
                        enc,
                        args.cache.local_kv.as_ref(),
                        &s.kv_rope,
                        &s.local_work,
                        old_local_len as u32,
                        t as u32,
                        hd,
                    );
                } else {
                    mla.copy_bf16(
                        enc,
                        &s.kv_rope,
                        0,
                        &s.local_work,
                        0,
                        t as u32 * hd,
                    );
                }
                enc.memory_barrier_buffers();
                if !(nax_mla
                    && t <= 32
                    && kernels.local_attn_sink_tree_bf16_nax_h16(
                        enc,
                        &s.q_rope,
                        &s.local_work,
                        &self.attn.attn_sink,
                        &s.attn_out,
                        &s.tree_mask,
                        &s.tree_pos,
                        t as u32,
                        h_heads,
                        hd,
                        (old_local_len + t) as u32,
                        window as u32,
                        old_local_len as i32,
                        scale,
                        old_local_len as u32,
                        prefix_start_pos,
                    ))
                {
                    kernels.local_attn_sink_tree_bf16(
                        enc,
                        &s.q_rope,
                        &s.local_work,
                        &self.attn.attn_sink,
                        &s.attn_out,
                        &s.tree_mask,
                        &s.tree_pos,
                        t as u32,
                        h_heads,
                        hd,
                        (old_local_len + t) as u32,
                        window as u32,
                        old_local_len as i32,
                        scale,
                        old_local_len as u32,
                        prefix_start_pos,
                    );
                }
            } else {
                let kv_comp_buf: &Buffer = if self.is_kv_source {
                    args.cache
                        .comp_kv
                        .as_ref()
                        .ok_or_else(|| {
                            anyhow!("missing tree verify comp_kv cache buffer")
                        })?
                        .as_ref()
                } else {
                    args.shared
                        .kv
                        .as_ref()
                        .ok_or_else(|| {
                            anyhow!("missing shared tree compressed KV state")
                        })?
                        .as_ref()
                };
                let ci_buf: &Buffer = if self.is_index_source {
                    idx_buf.unwrap().as_ref()
                } else {
                    args.shared
                        .idx
                        .as_ref()
                        .ok_or_else(|| {
                            anyhow!("missing shared selected idx state")
                        })?
                        .as_ref()
                };
                let topk_u32 = cfg.index_topk.max(1) as u32;
                // Assemble the full local window prefix once and run a single
                // batched (H, T, 1) tree-attention dispatch; the kernel applies
                // each node's exact sliding-window prefix/ancestor visibility
                // internally while preserving linear-branch rank order.
                kernels.assemble_local_kv_bf16(
                    enc,
                    args.cache.local_kv.as_ref(),
                    &s.kv_rope,
                    &s.tree_kv_local,
                    old_local_len as u32,
                    t as u32,
                    hd,
                );
                enc.memory_barrier_buffers();
                if args.cache.layout.comp_kv_fp4 {
                    if !(nax_mla
                        && t <= 32
                        && kernels.sparse_mla_attn_tree_fp4_nax_h16(
                            enc,
                            &s.q_rope,
                            &s.tree_kv_local,
                            kv_comp_buf,
                            ci_buf,
                            &self.attn.attn_sink,
                            &s.attn_out,
                            &s.tree_mask,
                            &s.tree_pos,
                            t as u32,
                            h_heads,
                            hd,
                            (old_local_len + t) as u32,
                            window as u32,
                            comp_len_attn as u32,
                            topk_u32,
                            old_local_len as i32,
                            scale,
                            old_local_len as u32,
                            t as u32,
                            prefix_start_pos,
                        ))
                    {
                        mla.sparse_mla_attn_tree_fp4(
                            enc,
                            &s.q_rope,
                            &s.tree_kv_local,
                            kv_comp_buf,
                            ci_buf,
                            &self.attn.attn_sink,
                            &s.attn_out,
                            &s.tree_mask,
                            &s.tree_pos,
                            t as u32,
                            h_heads,
                            hd,
                            (old_local_len + t) as u32,
                            window as u32,
                            comp_len_attn as u32,
                            topk_u32,
                            old_local_len as i32,
                            scale,
                            old_local_len as u32,
                            t as u32,
                            prefix_start_pos,
                        );
                    }
                } else {
                    mla.sparse_mla_attn_tree_bf16(
                        enc,
                        &s.q_rope,
                        &s.tree_kv_local,
                        kv_comp_buf,
                        ci_buf,
                        &self.attn.attn_sink,
                        &s.attn_out,
                        &s.tree_mask,
                        &s.tree_pos,
                        t as u32,
                        h_heads,
                        hd,
                        (old_local_len + t) as u32,
                        window as u32,
                        comp_len_attn as u32,
                        topk_u32,
                        old_local_len as i32,
                        scale,
                        old_local_len as u32,
                        t as u32,
                        prefix_start_pos,
                    );
                }
            }
        } else {
        if t1 {
            if !did_assemble {
                kernels.assemble_local_kv_bf16(
                    enc,
                    args.cache.local_kv.as_ref(),
                    &s.kv_rope,
                    &s.local_work,
                    old_local_len as u32,
                    t as u32,
                    hd,
                );
            }
            enc.memory_barrier_buffers();
        } else if (2..=16).contains(&t) && hd > 0 {
            kernels.assemble_local_kv_bf16(
                enc,
                args.cache.local_kv.as_ref(),
                &s.kv_rope,
                &s.local_work,
                old_local_len as u32,
                t as u32,
                hd,
            );
            enc.memory_barrier_buffers();
        } else {
            if old_local_len > 0 {
                mla.copy_bf16(
                    enc,
                    args.cache.local_kv.as_ref(),
                    0,
                    &s.local_work,
                    0,
                    old_local_len as u32 * hd,
                );
            }
            mla.copy_bf16(
                enc,
                &s.kv_rope,
                0,
                &s.local_work,
                old_local_len * hd as usize * 2,
                t as u32 * hd,
            );
            enc.memory_barrier_buffers();
        }

        if self.attn_ratio == 0 {
            if t1 && hd == 512 && rd % 2 == 0 && rd <= hd {
                kernels.local_attn_sink_rope_aq_bf16(
                    enc,
                    &s.q_rope,
                    &s.local_work,
                    &self.attn.attn_sink,
                    cos_tok,
                    sin_tok,
                    &s.attn_out,
                    &s.attn_out_q,
                    args.cache.local_kv.as_ref(),
                    h_heads,
                    (old_local_len + t) as u32,
                    window as u32,
                    old_local_len as i32,
                    scale,
                    rd,
                    src_row as u32,
                    keep as u32,
                );
                did_rope_aq = true;
                did_local_kv_copy = true;
            } else if !(nax_mla
                && kernels.local_attn_sink_bf16_nax_h16_at(
                    enc,
                    &s.q_rope,
                    0,
                    &s.local_work,
                    0,
                    &self.attn.attn_sink,
                    &s.attn_out,
                    0,
                    t as u32,
                    h_heads,
                    hd,
                    (old_local_len + t) as u32,
                    window as u32,
                    old_local_len as i32,
                    scale,
                ))
            {
                encode_local_attn_offset(
                    enc,
                    &kernels.local_attn_sink_bf16,
                    &s.q_rope,
                    0,
                    &s.local_work,
                    0,
                    &self.attn.attn_sink,
                    &s.attn_out,
                    0,
                    t as u32,
                    h_heads,
                    hd,
                    (old_local_len + t) as u32,
                    window as u32,
                    old_local_len as i32,
                    scale,
                );
            }
        } else {
            let kv_comp_buf: &Buffer = if self.is_kv_source {
                args.cache
                    .comp_kv
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing comp_kv cache buffer"))?
                    .as_ref()
            } else {
                args.shared
                    .kv
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing shared compressed KV state"))?
                    .as_ref()
            };
            let ci_buf: &Buffer = if self.is_index_source {
                idx_buf.unwrap().as_ref()
            } else {
                args.shared
                    .idx
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing shared selected idx state"))?
                    .as_ref()
            };
            if nax_mla
                && kernels.sparse_mla_attn_sink_packed_fp4_flash_rope_aq_nax_h16_at(
                    enc,
                    &s.q_rope,
                    0,
                    &s.local_work,
                    0,
                    kv_comp_buf,
                    ci_buf,
                    0,
                    &self.attn.attn_sink,
                    cos_tok,
                    0,
                    sin_tok,
                    0,
                    &s.flash_mla_o_partials,
                    &s.flash_mla_lse_partials,
                    &s.attn_out,
                    0,
                    &s.attn_out_q,
                    0,
                    t as u32,
                    h_heads,
                    hd,
                    rd,
                    (old_local_len + t) as u32,
                    window as u32,
                    comp_len_attn as u32,
                    cfg.index_topk as u32,
                    old_local_len as i32,
                    scale,
                )
            {
                did_rope_aq = true;
            } else if !(nax_mla
                && kernels.sparse_mla_attn_sink_packed_fp4_nax_h16_at(
                    enc,
                    &s.q_rope,
                    0,
                    &s.local_work,
                    0,
                    kv_comp_buf,
                    ci_buf,
                    0,
                    &self.attn.attn_sink,
                    &s.attn_out,
                    0,
                    t as u32,
                    h_heads,
                    hd,
                    (old_local_len + t) as u32,
                    window as u32,
                    comp_len_attn as u32,
                    cfg.index_topk as u32,
                    old_local_len as i32,
                    scale,
                ))
            {
                mla.sparse_mla_attn_sink_packed_fp4_at(
                    enc,
                    &s.q_rope,
                    0,
                    &s.local_work,
                    0,
                    kv_comp_buf,
                    ci_buf,
                    0,
                    &self.attn.attn_sink,
                    &s.attn_out,
                    0,
                    t as u32,
                    h_heads,
                    hd,
                    (old_local_len + t) as u32,
                    window as u32,
                    comp_len_attn as u32,
                    cfg.index_topk as u32,
                    old_local_len as i32,
                    scale,
                );
            }
        }
        }
        enc.memory_barrier_buffers();

        if !did_rope_aq {
            kernels.rope_act_quant_bf16(
                enc,
                &s.attn_out,
                cos_tok,
                sin_tok,
                &s.attn_out_q,
                t as u32,
                h_heads,
                hd,
                rd,
                true,
            );
            enc.memory_barrier_buffers();
        }
        if t1 {
            kernels.mxfp8_woa_act_quant_bf16(
                enc,
                &s.attn_out_q,
                &self.attn.wo_a_w,
                &s.wo_a_out,
                &s.wo_a_out_q,
                og,
                o_rank,
                h_heads * hd / og,
            );
        } else if t == 1
            || !(kernels.wo_a_grouped_act_quant_only_nax_bf16(
                enc,
                &s.attn_out_q,
                &self.attn.wo_a_w,
                &s.wo_a_out_q,
                t as u32,
                og,
                o_rank,
                h_heads * hd / og,
            ) || kernels.wo_a_grouped_act_quant_nax_bf16(
                enc,
                &s.attn_out_q,
                &self.attn.wo_a_w,
                &s.wo_a_out,
                &s.wo_a_out_q,
                t as u32,
                og,
                o_rank,
                h_heads * hd / og,
            ))
        {
            kernels.wo_a_grouped_bf16(
                enc,
                &s.attn_out_q,
                &self.attn.wo_a_w,
                &s.wo_a_out,
                t as u32,
                og,
                o_rank,
                h_heads * hd / og,
            );
            enc.memory_barrier_buffers();
            kernels.act_quant_fp8_gs32(
                enc,
                &s.wo_a_out,
                &s.wo_a_out_q,
                t as u32,
                og * o_rank,
            );
        }
        enc.memory_barrier_buffers();
        let mut fused_wob_hc = false;
        if stop_before_hc_post {
            encode_mxfp8_linear_f32_opt_splitk(
                enc,
                kernels,
                s,
                &s.wo_a_out_q,
                &self.attn.wo_b_w,
                &self.attn.wo_b_s,
                &s.dist_sub_f32,
                t as u32,
                d,
                og * o_rank,
            );
        } else if t1 {
            kernels.mxfp8_wob_hc_post_t1(
                enc,
                &s.wo_a_out_q,
                &self.attn.wo_b_w,
                &self.attn.wo_b_s,
                &s.attn_sub,
                &s.h,
                &s.mix_post,
                &s.mix_comb,
                &s.h,
                d,
                og * o_rank,
                d,
            );
        } else if (2..=16).contains(&t)
            && kernels.mxfp8_wob_hc_post_nax_bf16(
                enc,
                &s.wo_a_out_q,
                &self.attn.wo_b_w,
                &self.attn.wo_b_s,
                &s.attn_sub,
                &s.h,
                &s.mix_post,
                &s.mix_comb,
                &s.h,
                t as u32,
                d,
                og * o_rank,
                d,
            )
        {
            fused_wob_hc = true;
        } else {
            encode_mxfp8_linear_bf16_opt_splitk(
                enc,
                kernels,
                s,
                &s.wo_a_out_q,
                &self.attn.wo_b_w,
                &self.attn.wo_b_s,
                &s.attn_sub,
                t as u32,
                d,
                og * o_rank,
            );
        }

        // Local cache update (independent of wo_b; shares the barrier before hc_post).
        if !is_tree_verify && !did_local_kv_copy {
            mla.copy_bf16(
                enc,
                &s.local_work,
                src_row * hd as usize * 2,
                args.cache.local_kv.as_ref(),
                0,
                keep as u32 * hd,
            );
        }
        enc.memory_barrier_buffers();

        if stop_before_hc_post {
            return Ok(());
        }

        // HC post attn (in place on h).
        if !t1 && !fused_wob_hc {
            kernels.hc_post_bf16(
                enc,
                &s.attn_sub,
                &s.h,
                &s.mix_post,
                &s.mix_comb,
                &s.h,
                t as u32,
                d,
            );
            enc.memory_barrier_buffers();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_common_ffn_prep_phase(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        t: usize,
        s: &LayerScratch,
        kernels: &DeepSeekKernels,
        apply_attn_hc_post: bool,
        allow_image_mask: bool,
    ) {
        let _ = self.encode_common_ffn_prep_phase_opts(
            enc,
            cfg,
            t,
            s,
            kernels,
            apply_attn_hc_post,
            allow_image_mask,
            false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_common_ffn_prep_phase_opts(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        t: usize,
        s: &LayerScratch,
        kernels: &DeepSeekKernels,
        apply_attn_hc_post: bool,
        allow_image_mask: bool,
        defer_shared_w2: bool,
    ) -> bool {
        let mut deferred_shared_w2 = false;
        let d = cfg.hidden_size as u32;
        let shared_inter = self.shared_inter as u32;
        let topk = self.topk as u32;
        let num_experts = self.num_experts as u32;
        let t1 = t == 1usize;
        let image_mask = if allow_image_mask && s.image_mask_active {
            Some(&s.image_mask)
        } else {
            None
        };

        if apply_attn_hc_post {
            kernels.hc_post_f32_bf16(
                enc,
                &s.dist_sub_f32,
                &s.h,
                &s.mix_post,
                &s.mix_comb,
                &s.h,
                t as u32,
                d,
            );
            enc.memory_barrier_buffers();
        }

        // FFN HC mix: writes outgoing pre = fp into `s.pre`.
        if t1 {
            kernels.hc_mix_pre_norm_t1(
                enc,
                &s.h,
                &self.hc_ffn.fn_w,
                &self.hc_ffn.scale,
                &self.hc_ffn.base,
                &s.mix_pre,
                &self.ffn_norm,
                &s.hc_partials,
                &s.pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else if (2..=32).contains(&t) {
            kernels.hc_mix_pre_norm_batch_bf16(
                enc,
                &s.h,
                &self.hc_ffn.fn_w,
                &self.hc_ffn.scale,
                &self.hc_ffn.base,
                &s.mix_pre,
                &self.ffn_norm,
                &s.hc_partials,
                &s.pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                t as u32,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else {
            kernels.hc_mix_sinkhorn_fast(
                enc,
                &s.h,
                &self.hc_ffn.fn_w,
                &self.hc_ffn.scale,
                &self.hc_ffn.base,
                &s.hc_partials,
                &s.pre,
                &s.mix_post,
                &s.mix_comb,
                t as u32,
                d,
                cfg.hc_eps,
            );
            // FFN pre-norm uses attn-mix pre `s.mix_pre`.
            encode_hc_pre_norm_quant(
                enc,
                kernels,
                &s.h,
                &s.mix_pre,
                &self.ffn_norm,
                &s.x,
                &s.xq,
                t,
                cfg.hc_mult,
                d,
            );
            enc.memory_barrier_buffers();
        }

        // Router + optional shared expert. Router scores and shared gate/up are
        // independent, as are top-K selection and shared w2.
        let masked_gate = image_mask.is_some() && self.gate.bias_vl.is_some();
        if self.owns_shared_expert {
            if t1 {
                kernels.mxfp8_shared_gate_up_swiglu_ssp_t1(
                    enc,
                    &s.xq,
                    &self.shared_experts.w1_w,
                    &self.shared_experts.w1_s,
                    &self.shared_experts.w3_w,
                    &self.shared_experts.w3_s,
                    &s.x,
                    &self.gate.weight,
                    &s.shared_gate_up,
                    &s.gate_scores,
                    shared_inter,
                    d,
                    num_experts,
                    cfg.swiglu_limit,
                );
            } else {
                kernels.gate_scores_ssp_bf16(
                    enc,
                    &s.x,
                    &self.gate.weight,
                    &s.gate_scores,
                    t as u32,
                    d,
                    num_experts,
                );
                kernels.mxfp8_shared_gate_up_swiglu(
                    enc,
                    &s.xq,
                    &self.shared_experts.w1_w,
                    &self.shared_experts.w1_s,
                    &self.shared_experts.w3_w,
                    &self.shared_experts.w3_s,
                    &s.shared_gate_up,
                    t as u32,
                    shared_inter,
                    d,
                    cfg.swiglu_limit,
                );
            }
            enc.memory_barrier_buffers();
            // When `shared_experts` is TP width-sliced across ranks (`shared_inter < full`),
            // write this rank's partial `w2` output in full FP32 directly into `s.dist_sub_f32`
            // (instead of truncating each half-sum to BF16 before AllReduce, which causes
            // cancellation rounding error vs 1-rank full-K FP32 accumulation).
            let shared_tp_f32 =
                apply_attn_hc_post && self.shared_inter < cfg.moe_intermediate_size;
            if shared_tp_f32 {
                self.encode_gate_topk(
                    enc,
                    kernels,
                    s,
                    image_mask,
                    t,
                    num_experts,
                    topk,
                    cfg.routed_scaling_factor,
                );
                encode_mxfp8_linear_f32_opt_splitk(
                    enc,
                    kernels,
                    s,
                    &s.shared_gate_up,
                    &self.shared_experts.w2_w,
                    &self.shared_experts.w2_s,
                    &s.dist_sub_f32,
                    t as u32,
                    d,
                    shared_inter,
                );
            } else if t1 && !masked_gate {
                let row0_is_bos = s.bos_rows.contains(&0);
                let bias = if row0_is_bos {
                    &self.gate.bias
                } else {
                    self.gate.bias_no_bos.as_ref().unwrap_or(&self.gate.bias)
                };
                kernels.mxfp8_shared_w2_gate_topk_t1(
                    enc,
                    &s.shared_gate_up,
                    &self.shared_experts.w2_w,
                    &self.shared_experts.w2_s,
                    &s.shared_out,
                    &s.gate_scores,
                    bias,
                    &s.gate_idx,
                    &s.gate_w,
                    d,
                    shared_inter,
                    num_experts,
                    topk,
                    cfg.routed_scaling_factor,
                );
            } else {
                self.encode_gate_topk(
                    enc,
                    kernels,
                    s,
                    image_mask,
                    t,
                    num_experts,
                    topk,
                    cfg.routed_scaling_factor,
                );
                if defer_shared_w2 {
                    deferred_shared_w2 = true;
                } else {
                    encode_mxfp8_linear_bf16_opt_splitk(
                        enc,
                        kernels,
                        s,
                        &s.shared_gate_up,
                        &self.shared_experts.w2_w,
                        &self.shared_experts.w2_s,
                        &s.shared_out,
                        t as u32,
                        d,
                        shared_inter,
                    );
                }
            }
        } else {
            kernels.gate_scores_ssp_bf16(
                enc,
                &s.x,
                &self.gate.weight,
                &s.gate_scores,
                t as u32,
                d,
                num_experts,
            );
            enc.memory_barrier_buffers();
            self.encode_gate_topk(
                enc,
                kernels,
                s,
                image_mask,
                t,
                num_experts,
                topk,
                cfg.routed_scaling_factor,
            );
        }
        enc.memory_barrier_buffers();
        deferred_shared_w2
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gate_topk(
        &self,
        enc: &mut ComputeEncoder<'_>,
        kernels: &DeepSeekKernels,
        s: &LayerScratch,
        image_mask: Option<&Buffer>,
        t: usize,
        num_experts: u32,
        topk: u32,
        route_scale: f32,
    ) {
        let masked_gate = image_mask.is_some() && self.gate.bias_vl.is_some();
        let bos_rows: &[usize] = &s.bos_rows;
        let all_bos = !bos_rows.is_empty() && bos_rows.len() >= t;
        let Some(bias_no_bos) = self.gate.bias_no_bos.as_ref() else {
            if masked_gate {
                kernels.gate_topk_from_scores_ssp_masked(
                    enc,
                    &s.gate_scores,
                    &self.gate.bias,
                    self.gate.bias_vl.as_ref().unwrap(),
                    image_mask.unwrap(),
                    &s.gate_idx,
                    &s.gate_w,
                    t as u32,
                    num_experts,
                    topk,
                    route_scale,
                );
            } else {
                kernels.gate_topk_from_scores_ssp(
                    enc,
                    &s.gate_scores,
                    &self.gate.bias,
                    &s.gate_idx,
                    &s.gate_w,
                    t as u32,
                    num_experts,
                    topk,
                    route_scale,
                );
            }
            return;
        };

        if all_bos {
            if masked_gate {
                kernels.gate_topk_from_scores_ssp_masked(
                    enc,
                    &s.gate_scores,
                    &self.gate.bias,
                    self.gate.bias_vl.as_ref().unwrap(),
                    image_mask.unwrap(),
                    &s.gate_idx,
                    &s.gate_w,
                    t as u32,
                    num_experts,
                    topk,
                    route_scale,
                );
            } else {
                kernels.gate_topk_from_scores_ssp(
                    enc,
                    &s.gate_scores,
                    &self.gate.bias,
                    &s.gate_idx,
                    &s.gate_w,
                    t as u32,
                    num_experts,
                    topk,
                    route_scale,
                );
            }
            return;
        }

        // Pass 1: route all `t` rows using the non-BOS guarded bias.
        let bias_vl_no_bos = self
            .gate
            .bias_vl_no_bos
            .as_ref()
            .or(self.gate.bias_vl.as_ref());
        if masked_gate {
            kernels.gate_topk_from_scores_ssp_masked(
                enc,
                &s.gate_scores,
                bias_no_bos,
                bias_vl_no_bos.unwrap(),
                image_mask.unwrap(),
                &s.gate_idx,
                &s.gate_w,
                t as u32,
                num_experts,
                topk,
                route_scale,
            );
        } else {
            kernels.gate_topk_from_scores_ssp(
                enc,
                &s.gate_scores,
                bias_no_bos,
                &s.gate_idx,
                &s.gate_w,
                t as u32,
                num_experts,
                topk,
                route_scale,
            );
        }

        // Pass 2 (only when the batch contains BOS rows, e.g. chunk 0 of a fresh
        // prompt): overwrite each BOS row in-place with the unmodified gate bias.
        if !bos_rows.is_empty() {
            enc.memory_barrier_buffers();
            for &row in bos_rows {
                if row >= t {
                    continue;
                }
                if row == 0 {
                    if masked_gate {
                        kernels.gate_topk_from_scores_ssp_masked(
                            enc,
                            &s.gate_scores,
                            &self.gate.bias,
                            self.gate.bias_vl.as_ref().unwrap(),
                            image_mask.unwrap(),
                            &s.gate_idx,
                            &s.gate_w,
                            1,
                            num_experts,
                            topk,
                            route_scale,
                        );
                    } else {
                        kernels.gate_topk_from_scores_ssp(
                            enc,
                            &s.gate_scores,
                            &self.gate.bias,
                            &s.gate_idx,
                            &s.gate_w,
                            1,
                            num_experts,
                            topk,
                            route_scale,
                        );
                    }
                } else {
                    encode_gate_topk_single_row_offset(
                        enc,
                        kernels,
                        &s.gate_scores,
                        &self.gate.bias,
                        if masked_gate {
                            self.gate.bias_vl.as_ref()
                        } else {
                            None
                        },
                        if masked_gate { image_mask } else { None },
                        &s.gate_idx,
                        &s.gate_w,
                        row,
                        num_experts,
                        topk,
                        route_scale,
                    );
                }
            }
        }
    }

    fn encode_resident_experts(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &LayerForwardArgs<'_>,
        prep: &LayerPrep,
    ) -> Result<()> {
        let t = prep.t;
        self.encode_resident_experts_common(
            enc,
            args.cfg,
            t,
            args.scratch,
            args.kernels,
            false,
        )
    }

    fn encode_resident_experts_common(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        t: usize,
        scratch: &LayerScratch,
        kernels: &DeepSeekKernels,
        deferred_shared_w2: bool,
    ) -> Result<()> {
        let d = cfg.hidden_size as u32;
        let inter = cfg.moe_intermediate_size as u32;
        let topk = self.topk as u32;
        let num_experts = self.num_experts as u32;
        let s = scratch;
        let r = t as u32 * topk;
        // Launch deferred shared_experts.w2 alongside routed expert work; it
        // reads only `s.shared_gate_up` and writes `s.shared_out`, so it shares
        // the existing barrier right before `moe_combine_hc_post_bf16`.
        if deferred_shared_w2 {
            encode_mxfp8_linear_bf16_opt_splitk(
                enc,
                kernels,
                s,
                &s.shared_gate_up,
                &self.shared_experts.w2_w,
                &self.shared_experts.w2_s,
                &s.shared_out,
                t as u32,
                d,
                self.shared_inter as u32,
            );
        }
        match &self.experts {
            LayerExpertStorage::AllResident {
                w1_w,
                w1_s,
                w3_w,
                w3_s,
                w2_w,
                w2_s,
                packed_scales,
            } => {
                if t > 1 && r <= MAX_GROUP_R as u32 {
                    kernels.group_routes_by_expert(
                        enc,
                        &s.route_token_idx,
                        &s.gate_idx,
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_tokens,
                        &s.grp_routes,
                        r,
                    );
                    enc.memory_barrier_buffers();
                    encode_expert_gate_up_grouped(
                        enc,
                        kernels,
                        &s.xq,
                        w1_w,
                        w1_s,
                        w3_w,
                        w3_s,
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_tokens,
                        &s.grp_routes,
                        &s.gate_w,
                        &s.routed_gate_up,
                        t as u32,
                        inter,
                        d,
                        num_experts,
                        r,
                        cfg.swiglu_limit,
                        *packed_scales,
                    );
                    enc.memory_barrier_buffers();
                    encode_expert_down_grouped(
                        enc,
                        kernels,
                        &s.routed_gate_up,
                        w2_w,
                        w2_s,
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_routes,
                        &s.routed_down,
                        d,
                        inter,
                        num_experts,
                        r,
                        *packed_scales,
                    );
                    enc.memory_barrier_buffers();
                } else {
                    encode_expert_gate_up(
                        enc,
                        kernels,
                        &s.xq,
                        w1_w,
                        w1_s,
                        w3_w,
                        w3_s,
                        &s.route_token_idx,
                        &s.gate_idx,
                        &s.gate_w,
                        &s.routed_gate_up,
                        t as u32,
                        inter,
                        d,
                        num_experts,
                        r,
                        cfg.swiglu_limit,
                        *packed_scales,
                    );
                    enc.memory_barrier_buffers();
                    encode_expert_down(
                        enc,
                        kernels,
                        &s.routed_gate_up,
                        w2_w,
                        w2_s,
                        &s.gate_idx,
                        &s.routed_down,
                        d,
                        inter,
                        num_experts,
                        r,
                        *packed_scales,
                    );
                    enc.memory_barrier_buffers();
                }
            }
            LayerExpertStorage::Offloaded(_) => {
                bail!(
                    "encode_resident requires resident experts (layer {})",
                    self.cfg_layer_idx
                );
            }
        }
        kernels.moe_combine_hc_post_bf16(
            enc,
            &s.routed_down,
            &s.shared_out,
            &s.h,
            &s.mix_post,
            &s.mix_comb,
            &s.h,
            t as u32,
            topk,
            d,
        );
        enc.memory_barrier_buffers();
        Ok(())
    }

    /// Encode a resident layer into an already-open compute encoder.
    ///
    /// Host staging (RoPE tables, Engram rows, routes) is assumed to have been
    /// precomputed for the current chunk when available; otherwise it is filled
    /// inline so standalone callers still work.
    pub fn encode_resident(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
    ) -> Result<()> {
        self.encode_resident_with_opts(enc, args, false)
    }

    /// Variant of [`Self::encode_resident`] with optional compressed-KV append
    /// suppression (used for CED decoder-tail layer 20).
    pub fn encode_resident_with_opts(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        skip_kv_compress: bool,
    ) -> Result<()> {
        let Some(prep) =
            self.prepare_forward_with_opts(args, true, skip_kv_compress)?
        else {
            return Ok(());
        };
        self.encode_common_attn_phase_with_opts(
            enc,
            args,
            &prep,
            skip_kv_compress,
            false,
        )?;
        let deferred_shared_w2 = self.encode_common_ffn_prep_phase_opts(
            enc,
            args.cfg,
            prep.t,
            args.scratch,
            args.kernels,
            false,
            true,
            true,
        );
        self.encode_resident_experts_common(
            enc,
            args.cfg,
            prep.t,
            args.scratch,
            args.kernels,
            deferred_shared_w2,
        )?;
        self.update_host_state_with_opts(args, &prep, skip_kv_compress);
        Ok(())
    }

    /// Encode the distributed `TP` attention phase of a sharded layer up through
    /// partial `wo_b` output in `scratch.attn_sub` (stopping before `hc_post_bf16`).
    ///
    /// After committing and waiting on this command buffer, the caller runs
    /// `all_reduce_sum_bf16` on `scratch.attn_sub[..t * d]` and then invokes
    /// [`Self::encode_distributed_moe`].
    pub fn encode_distributed_attn_with_opts(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        skip_kv_compress: bool,
    ) -> Result<Option<usize>> {
        let Some(prep) =
            self.prepare_forward_with_opts(args, true, skip_kv_compress)?
        else {
            return Ok(None);
        };
        let t = prep.t;
        self.encode_common_attn_phase_with_opts(enc, args, &prep, skip_kv_compress, true)?;
        self.update_host_state_with_opts(args, &prep, skip_kv_compress);
        Ok(Some(t))
    }

    /// Encode the distributed `EP` MoE phase of a sharded layer:
    /// 1. Applies `hc_post_bf16` to the AllReduced attention output in `scratch.attn_sub`.
    /// 2. Runs FFN HC mix + pre-norm + router (+ `shared_experts` iff `self.owns_shared_expert`).
    /// 3. Dispatches ONLY locally-owned routed experts via `v41_pack_routes_grouped`
    ///    and indirect grouped MXFP4 kernels.
    /// 4. Combines locally-owned routed outputs (+ optional `shared_out`) into
    ///    `scratch.attn_sub[..t * d]` BF16, ready for the post-MoE `all_reduce_sum_bf16`.
    pub fn encode_distributed_moe(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        t: usize,
        scratch: &LayerScratch,
        kernels: &DeepSeekKernels,
    ) -> Result<()> {
        self.encode_distributed_moe_common(enc, cfg, t, scratch, kernels, true)
    }

    fn encode_distributed_moe_common(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        t: usize,
        scratch: &LayerScratch,
        kernels: &DeepSeekKernels,
        allow_image_mask: bool,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        self.encode_common_ffn_prep_phase(
            enc,
            cfg,
            t,
            scratch,
            kernels,
            true,
            allow_image_mask,
        );

        let d = cfg.hidden_size as u32;
        let inter = cfg.moe_intermediate_size as u32;
        let topk = self.topk as u32;
        let num_experts = self.num_experts as u32;
        let local_e = self.local_num_experts as u32;
        let s = scratch;
        let r = t * self.topk;

        let expert_to_slot = self.expert_to_slot.as_ref().ok_or_else(|| {
            anyhow!(
                "distributed EP layer {} missing static expert_to_slot buffer",
                self.cfg_layer_idx
            )
        })?;
        if self.num_experts > 512 {
            bail!(
                "distributed EP v41_pack_routes_grouped supports at most 512 experts, got {} (layer {})",
                self.num_experts,
                self.cfg_layer_idx
            );
        }

        let (w1_w, w1_s, w3_w, w3_s, w2_w, w2_s, packed_scales) = match &self.experts {
            LayerExpertStorage::AllResident {
                w1_w,
                w1_s,
                w3_w,
                w3_s,
                w2_w,
                w2_s,
                packed_scales,
            } => (w1_w, w1_s, w3_w, w3_s, w2_w, w2_s, *packed_scales),
            LayerExpertStorage::Offloaded(_) => {
                bail!(
                    "encode_distributed_moe requires resident sharded experts (layer {})",
                    self.cfg_layer_idx
                );
            }
        };

        let max_g32 = s.max_group32_capacity.min(s.max_group_capacity);
        let worst_g32 = (r / 32 + self.num_experts).min(r);
        let use_grouped32 = kernels.has_nax()
            && t >= 32
            && d % 32 == 0
            && inter % 32 == 0
            && worst_g32 <= max_g32;
        let (max_per_group, grid_x_gu, grid_x_dn) =
            kernels.grouped_indirect_grid_dims(use_grouped32, t as u32, inter, d);
        let max_groups = if use_grouped32 {
            max_g32
        } else {
            s.max_group_capacity
        };
        let worst_groups = (r / max_per_group as usize + self.num_experts).min(r);
        if worst_groups > max_groups {
            bail!(
                "distributed EP worst-case group count {worst_groups} exceeds scratch capacity {max_groups} (layer {})",
                self.cfg_layer_idx
            );
        }

        kernels.v41_pack_routes_grouped(
            enc,
            &s.gate_idx,
            expert_to_slot,
            &s.grp_expert,
            &s.grp_count,
            &s.grp_tokens,
            &s.grp_routes,
            &s.ep_indirect_gu,
            &s.ep_indirect_dn,
            r as u32,
            topk,
            num_experts,
            max_per_group,
            grid_x_gu,
            grid_x_dn,
            max_groups as u32,
        );
        enc.memory_barrier_buffers();

        if local_e > 0 {
            if use_grouped32 {
                let ok_gu = encode_expert_gate_up_grouped32_indirect(
                    enc,
                    kernels,
                    &s.xq,
                    w1_w,
                    w1_s,
                    w3_w,
                    w3_s,
                    &s.grp_expert,
                    &s.grp_count,
                    &s.grp_tokens,
                    &s.grp_routes,
                    &s.gate_w,
                    &s.routed_gate_up,
                    &s.ep_indirect_gu,
                    t as u32,
                    inter,
                    d,
                    local_e,
                    max_groups as u32,
                    cfg.swiglu_limit,
                    packed_scales,
                );
                if !ok_gu {
                    bail!(
                        "grouped32 indirect gate_up unavailable despite NAX eligibility (layer {})",
                        self.cfg_layer_idx
                    );
                }
                enc.memory_barrier_buffers();
                let ok_dn = encode_expert_down_grouped32_indirect(
                    enc,
                    kernels,
                    &s.routed_gate_up,
                    w2_w,
                    w2_s,
                    &s.grp_expert,
                    &s.grp_count,
                    &s.grp_routes,
                    &s.routed_down,
                    &s.ep_indirect_dn,
                    d,
                    inter,
                    local_e,
                    max_groups as u32,
                    packed_scales,
                );
                if !ok_dn {
                    bail!(
                        "grouped32 indirect down unavailable despite NAX eligibility (layer {})",
                        self.cfg_layer_idx
                    );
                }
                enc.memory_barrier_buffers();
            } else {
                encode_expert_gate_up_grouped_indirect(
                    enc,
                    kernels,
                    &s.xq,
                    w1_w,
                    w1_s,
                    w3_w,
                    w3_s,
                    &s.grp_expert,
                    &s.grp_count,
                    &s.grp_tokens,
                    &s.grp_routes,
                    &s.gate_w,
                    &s.routed_gate_up,
                    &s.ep_indirect_gu,
                    t as u32,
                    inter,
                    d,
                    local_e,
                    max_groups as u32,
                    cfg.swiglu_limit,
                    packed_scales,
                );
                enc.memory_barrier_buffers();
                encode_expert_down_grouped_indirect(
                    enc,
                    kernels,
                    &s.routed_gate_up,
                    w2_w,
                    w2_s,
                    &s.grp_expert,
                    &s.grp_count,
                    &s.grp_routes,
                    &s.routed_down,
                    &s.ep_indirect_dn,
                    d,
                    inter,
                    local_e,
                    max_groups as u32,
                    packed_scales,
                );
                enc.memory_barrier_buffers();
            }
        }

        // Sum ONLY locally-owned routed outputs + optional shared_out into FP32 `s.dist_sub_f32`.
        let shared_mode = if !self.owns_shared_expert {
            0u32
        } else if self.shared_inter < cfg.moe_intermediate_size {
            2u32
        } else {
            1u32
        };
        kernels.moe_combine_local_routes_f32(
            enc,
            &s.routed_down,
            &s.shared_out,
            &s.gate_idx,
            expert_to_slot,
            &s.dist_sub_f32,
            t as u32,
            topk,
            d,
            num_experts,
            shared_mode,
        );
        enc.memory_barrier_buffers();
        Ok(())
    }

    /// Encode the non-expert phase of an offloaded layer into an open encoder.
    pub fn encode_offloaded_phase1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
    ) -> Result<()> {
        self.encode_offloaded_phase1_with_opts(enc, args, false)
    }

    /// Variant of [`Self::encode_offloaded_phase1`] with optional compressed-KV
    /// append suppression (used for CED decoder-tail layer 20).
    pub fn encode_offloaded_phase1_with_opts(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        skip_kv_compress: bool,
    ) -> Result<()> {
        if !matches!(self.experts, LayerExpertStorage::Offloaded(_)) {
            bail!(
                "encode_offloaded_phase1 requires offloaded experts (layer {})",
                self.cfg_layer_idx
            );
        }
        let Some(prep) =
            self.prepare_forward_with_opts(args, true, skip_kv_compress)?
        else {
            return Ok(());
        };
        self.encode_common_phase1_with_opts(enc, args, &prep, skip_kv_compress)?;
        self.update_host_state_with_opts(args, &prep, skip_kv_compress);
        Ok(())
    }

    /// Encode only the CED encoder-side prefix of a layer: Engram, attention
    /// HC mix/norm, KV projection/norm, compressor, indexer K, and compressed
    /// KV/index-K cache appends. Used for layer `ced_mid` during intermediate
    /// prefill chunks where the decoder is skipped.
    fn encode_ced_kv_prefix(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        prep: &LayerPrep,
    ) -> Result<()> {
        let cfg = args.cfg;
        let t = prep.t;
        let d = cfg.hidden_size as u32;
        let hc = cfg.hc_mult as u32;
        let hd = cfg.head_dim as u32;
        let idxd = cfg.index_head_dim as u32;
        let rd = cfg.qk_rope_head_dim as u32;
        let eps = cfg.rms_norm_eps;
        let ratio = prep.ratio;
        let old_comp_len = prep.old_comp_len;
        let pending_len = prep.pending_len;
        let n_new = prep.n_new;
        let new_pending = prep.new_pending;
        let total_rows = prep.total_rows;
        let t1 = t == 1usize;
        let s = &*args.scratch;
        let kernels = args.kernels;
        let mla = args.mla_kernels;
        let image_mask = if s.image_mask_active {
            Some(&s.image_mask)
        } else {
            None
        };

        if let Some(engram) = &self.engram {
            let n_rows = (t * engram.rows_per_token) as u32;
            let table_idx = self.engram_table_index.unwrap_or(0);
            let engram_rows_buf: &Buffer = if table_idx < 2 {
                &s.engram_rows_by_table[table_idx]
            } else {
                &s.engram_rows
            };
            mla.engram_dequant_rows_bf16(enc, engram_rows_buf, &s.engram_dequant, n_rows);
            enc.memory_barrier_buffers();
            kernels.act_quant_fp8_gs32(
                enc,
                &s.engram_dequant,
                &s.engram_flat_q,
                t as u32,
                engram.in_dim as u32,
            );
            enc.memory_barrier_buffers();
            kernels.mxfp8_linear_bf16(
                enc,
                &s.engram_flat_q,
                &engram.wkv_w,
                &engram.wkv_s,
                &s.engram_wkv_out,
                t as u32,
                d * (hc + 1),
                engram.in_dim as u32,
            );
            enc.memory_barrier_buffers();
            if let Some(mask) = image_mask {
                mla.engram_gate_add_masked_bf16(
                    enc,
                    &s.h,
                    &s.engram_wkv_out,
                    &engram.q_weight,
                    &engram.k_weight,
                    mask,
                    t as u32,
                    d,
                    eps,
                );
            } else {
                mla.engram_gate_add_bf16(
                    enc,
                    &s.h,
                    &s.engram_wkv_out,
                    &engram.q_weight,
                    &engram.k_weight,
                    t as u32,
                    d,
                    eps,
                );
            }
            enc.memory_barrier_buffers();
        }

        // HC attn mix + attention pre-norm -> `s.x` and quantized `s.xq`.
        if t1 {
            kernels.hc_mix_pre_norm_t1(
                enc,
                &s.h,
                &self.hc_attn.fn_w,
                &self.hc_attn.scale,
                &self.hc_attn.base,
                &s.pre,
                &self.attn_norm,
                &s.hc_partials,
                &s.mix_pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else if (2..=32).contains(&t) {
            kernels.hc_mix_pre_norm_batch_bf16(
                enc,
                &s.h,
                &self.hc_attn.fn_w,
                &self.hc_attn.scale,
                &self.hc_attn.base,
                &s.pre,
                &self.attn_norm,
                &s.hc_partials,
                &s.mix_pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                t as u32,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else {
            kernels.hc_mix_sinkhorn_fast(
                enc,
                &s.h,
                &self.hc_attn.fn_w,
                &self.hc_attn.scale,
                &self.hc_attn.base,
                &s.hc_partials,
                &s.mix_pre,
                &s.mix_post,
                &s.mix_comb,
                t as u32,
                d,
                cfg.hc_eps,
            );
            encode_hc_pre_norm_quant(
                enc,
                kernels,
                &s.h,
                &s.pre,
                &self.attn_norm,
                &s.x,
                &s.xq,
                t,
                cfg.hc_mult,
                d,
            );
            enc.memory_barrier_buffers();
        }

        // KV projection + norm.
        encode_mxfp8_linear_bf16_opt_splitk(
            enc,
            kernels,
            s,
            &s.xq,
            &self.attn.wkv_w,
            &self.attn.wkv_s,
            &s.kv_input,
            t as u32,
            hd,
            d,
        );
        enc.memory_barrier_buffers();
        kernels.rmsnorm_bf16(
            enc,
            &s.kv_input,
            &self.attn.kv_norm,
            &s.kv_norm,
            t as u32,
            hd,
            eps,
        );
        enc.memory_barrier_buffers();

        // ---- Compressor -------------------------------------------------
        if self.is_kv_source && ratio > 0 {
            let comp = self
                .compressor
                .as_ref()
                .ok_or_else(|| anyhow!("missing compressor weights"))?;
            let wgate = if ratio > 1 {
                Some(
                    comp.wgate
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing compressor.wgate"))?,
                )
            } else {
                None
            };
            encode_bf16_linear(
                enc,
                kernels,
                mla,
                &s.x,
                &comp.wkv,
                &s.comp_kv_raw,
                t as u32,
                hd,
                d,
            );
            if let Some(wgate) = wgate {
                encode_bf16_linear(
                    enc,
                    kernels,
                    mla,
                    &s.x,
                    wgate,
                    &s.comp_gate_raw,
                    t as u32,
                    hd,
                    d,
                );
            }
            enc.memory_barrier_buffers();
            if ratio == 1 {
                mla.compress_kv_ratio1_bf16(
                    enc,
                    &s.comp_kv_raw,
                    &comp.norm,
                    &s.comp_latent,
                    t as u32,
                    hd,
                    eps,
                );
                enc.memory_barrier_buffers();
            } else {
                if t > 1
                    && t <= VERIFY_RAW_MAX_ROWS
                    && let (Some(verify_kv), Some(verify_gate)) = (
                        args.cache.verify_comp_kv_raw.as_ref(),
                        args.cache.verify_comp_gate_raw.as_ref(),
                    )
                {
                    mla.copy_bf16(
                        enc,
                        &s.comp_kv_raw,
                        0,
                        verify_kv,
                        0,
                        t as u32 * hd,
                    );
                    mla.copy_bf16(
                        enc,
                        &s.comp_gate_raw,
                        0,
                        verify_gate,
                        0,
                        t as u32 * hd,
                    );
                    enc.memory_barrier_buffers();
                }
                if pending_len == 1 {
                    let pkv = args
                        .cache
                        .pending_kv
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing pending_kv buffer"))?;
                    let pgate = args
                        .cache
                        .pending_gate
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing pending_gate buffer"))?;
                    mla.copy_bf16(enc, pkv, 0, &s.comp_kv_all, 0, hd);
                    mla.copy_bf16(enc, pgate, 0, &s.comp_gate_all, 0, hd);
                    enc.memory_barrier_buffers();
                }
                mla.copy_bf16(
                    enc,
                    &s.comp_kv_raw,
                    0,
                    &s.comp_kv_all,
                    pending_len * hd as usize * 2,
                    t as u32 * hd,
                );
                mla.copy_bf16(
                    enc,
                    &s.comp_gate_raw,
                    0,
                    &s.comp_gate_all,
                    pending_len * hd as usize * 2,
                    t as u32 * hd,
                );
                enc.memory_barrier_buffers();
                mla.compress_kv_ratio2_bf16(
                    enc,
                    &s.comp_kv_all,
                    &s.comp_gate_all,
                    &comp.norm,
                    &s.comp_latent,
                    total_rows as u32,
                    hd,
                    eps,
                );
                enc.memory_barrier_buffers();
                if new_pending == 1 {
                    let pkv = args
                        .cache
                        .pending_kv
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing pending_kv buffer"))?;
                    let pgate = args
                        .cache
                        .pending_gate
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing pending_gate buffer"))?;
                    let last_row = total_rows - 1;
                    mla.copy_bf16(
                        enc,
                        &s.comp_kv_all,
                        last_row * hd as usize * 2,
                        pkv,
                        0,
                        hd,
                    );
                    mla.copy_bf16(
                        enc,
                        &s.comp_gate_all,
                        last_row * hd as usize * 2,
                        pgate,
                        0,
                        hd,
                    );
                    enc.memory_barrier_buffers();
                }
            }
        }

        // ---- Indexer K projection + append ------------------------------
        if self.is_index_source && self.is_kv_source && n_new > 0 {
            let idx = self
                .indexer
                .as_ref()
                .ok_or_else(|| anyhow!("missing indexer weights"))?;
            let (cos_comp_buf, sin_comp_buf) = if ratio == 1 {
                (&s.cos_comp_r1, &s.sin_comp_r1)
            } else {
                (&s.cos_comp, &s.sin_comp)
            };
            let wk = idx
                .wk
                .as_ref()
                .ok_or_else(|| anyhow!("missing indexer.wk"))?;
            let kn = idx
                .k_norm
                .as_ref()
                .ok_or_else(|| anyhow!("missing indexer.k_norm"))?;
            encode_bf16_linear(
                enc,
                kernels,
                mla,
                &s.comp_latent,
                wk,
                &s.idx_k_raw,
                n_new as u32,
                idxd,
                hd,
            );
            enc.memory_barrier_buffers();
            kernels.rmsnorm_bf16(
                enc,
                &s.idx_k_raw,
                kn,
                &s.idx_k_norm,
                n_new as u32,
                idxd,
                eps,
            );
            enc.memory_barrier_buffers();
            encode_rope_offset(
                enc,
                &kernels.rope_bf16,
                &s.idx_k_norm,
                0,
                cos_comp_buf,
                sin_comp_buf,
                &s.idx_k_rope,
                0,
                n_new as u32,
                1,
                idxd,
                rd,
                false,
            );
            enc.memory_barrier_buffers();
            let ik = args
                .cache
                .index_k
                .as_ref()
                .ok_or_else(|| anyhow!("missing index_k cache buffer"))?;
            if args.cache.layout.index_k_fp4 {
                let row_bytes = packed_index_k_row_bytes(cfg.index_head_dim);
                mla.pack_fp4_gs32_e8m0_at(
                    enc,
                    &s.idx_k_rope,
                    ik,
                    old_comp_len * row_bytes,
                    n_new as u32,
                    idxd,
                );
            } else {
                mla.act_quant_fp4_gs32_e8m0(
                    enc,
                    &s.idx_k_rope,
                    &s.idx_k_rope,
                    n_new as u32,
                    idxd,
                );
                enc.memory_barrier_buffers();
                mla.copy_bf16(
                    enc,
                    &s.idx_k_rope,
                    0,
                    ik,
                    old_comp_len * idxd as usize * 2,
                    n_new as u32 * idxd,
                );
            }
            enc.memory_barrier_buffers();
        }

        // ---- Compressed KV rope + FP4 pack + append ---------------------
        if self.is_kv_source && ratio > 0 && n_new > 0 {
            let (cos_comp_buf, sin_comp_buf) = if ratio == 1 {
                (&s.cos_comp_r1, &s.sin_comp_r1)
            } else {
                (&s.cos_comp, &s.sin_comp)
            };
            encode_rope_offset(
                enc,
                &kernels.rope_bf16,
                &s.comp_latent,
                0,
                cos_comp_buf,
                sin_comp_buf,
                &s.comp_rope,
                0,
                n_new as u32,
                1,
                hd,
                rd,
                false,
            );
            enc.memory_barrier_buffers();
            let ckv = args
                .cache
                .comp_kv
                .as_ref()
                .ok_or_else(|| anyhow!("missing comp_kv cache buffer"))?;
            mla.pack_fp4_gs16_e4m3_at(
                enc,
                &s.comp_rope,
                ckv,
                old_comp_len * packed_row_bytes(hd as usize),
                n_new as u32,
                hd as u32,
            );
            enc.memory_barrier_buffers();
        }
        Ok(())
    }

    /// CED encoder-only layer path for layer `ced_mid`: populates the
    /// compressed KV and index-K caches for all `args.t` tokens and marks the
    /// local decoder window as unpopulated (`local_len = 0`).
    pub fn encode_ced_kv_only(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
    ) -> Result<()> {
        if !(self.is_kv_source && self.ratio > 0) {
            args.cache.offset += args.t;
            args.cache.local_len = 0;
            return Ok(());
        }
        let Some(prep) = self.prepare_forward(args, true)? else {
            return Ok(());
        };
        self.encode_ced_kv_prefix(enc, args, &prep)?;
        self.update_host_state(args, &prep);
        args.cache.local_len = 0;
        Ok(())
    }

    /// CED layer-`ced_mid` path for a full/final chunk: runs the KV-only
    /// prefix over all `args.t` tokens, then shifts the last `tail` rows of
    /// `scratch.h` and `scratch.pre` to row 0 for the decoder-tail attention
    /// pass. Returns the number of dropped leading rows (`t - tail`).
    pub fn encode_ced_tail_kv_and_slice(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        tail: usize,
    ) -> Result<usize> {
        let t = args.t;
        let tail = tail.min(t);
        let drop_rows = t - tail;
        if self.is_kv_source && self.ratio > 0 {
            let Some(prep) = self.prepare_forward(args, true)? else {
                return Ok(drop_rows);
            };
            self.encode_ced_kv_prefix(enc, args, &prep)?;
            self.update_host_state(args, &prep);
            args.cache.local_len = 0;
        } else {
            args.cache.offset += t;
            args.cache.local_len = 0;
        }
        if drop_rows > 0 && tail > 0 {
            let hc = args.cfg.hc_mult;
            let d = args.cfg.hidden_size;
            let h_row_bytes = hc * d * 2;
            let pre_row_bytes = hc * 4;
            let mla = args.mla_kernels;
            encode_tail_memmove_bf16(
                enc,
                mla,
                &args.scratch.h,
                h_row_bytes,
                drop_rows,
                tail,
            );
            encode_tail_memmove_bf16(
                enc,
                mla,
                &args.scratch.pre,
                pre_row_bytes,
                drop_rows,
                tail,
            );
        }
        Ok(drop_rows)
    }

    /// Read the routed expert ids for an offloaded layer and resolve/fetch the
    /// required slots into the expert pool (host-side, after phase-1 wait).
    pub fn resolve_offloaded_routes(
        &mut self,
        args: &mut LayerForwardArgs<'_>,
    ) -> Result<()> {
        let t = args.t;
        if t == 0 {
            return Ok(());
        }
        self.resolve_offloaded_routes_common(
            t,
            args.scratch,
            args.offload.as_ref(),
        )
    }

    /// Batched variant of [`Self::resolve_offloaded_routes`] for `rows`
    /// independent requests whose gate ids occupy the first `rows * topk`
    /// entries of `scratch.gate_idx`.
    pub fn resolve_batch_offloaded_routes(
        &mut self,
        rows: usize,
        scratch: &mut LayerScratch,
        offload: Option<&OffloadCtx<'_>>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.resolve_offloaded_routes_common(rows, scratch, offload)
    }

    fn resolve_offloaded_routes_common(
        &mut self,
        t: usize,
        scratch: &mut LayerScratch,
        offload: Option<&OffloadCtx<'_>>,
    ) -> Result<()> {
        let r = t * self.topk;
        let gate_bytes = &scratch.gate_idx.as_bytes()[..r * 4];
        let gate_idx: Vec<u32> = gate_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let unique = dedup_expert_ids(&gate_idx);
        let off = offload
            .ok_or_else(|| anyhow!("offloaded layer forward requires OffloadCtx"))?;
        let snapshot = match &self.experts {
            LayerExpertStorage::Offloaded(pool) => pool.snapshot_slot_table(),
            _ => bail!(
                "resolve_offloaded_routes requires offloaded experts (layer {})",
                self.cfg_layer_idx
            ),
        };
        let slots_for_expert: Vec<u32> = {
            let pool = match &mut self.experts {
                LayerExpertStorage::Offloaded(p) => p,
                _ => unreachable!(),
            };
            let plan = pool.resolve_or_plan(&unique);
            if !plan.misses.is_empty() {
                if let Err(err) = pool.fetch_misses_io(
                    off.store,
                    off.io_queue,
                    off.io_files,
                    &plan.misses,
                    None,
                ) {
                    pool.rollback_slot_allocations(&snapshot);
                    return Err(err.into());
                }
            }
            let mut slots = Vec::with_capacity(r);
            for &e in &gate_idx {
                let Some(slot) = pool.slot_for(e as u16) else {
                    pool.rollback_slot_allocations(&snapshot);
                    bail!("offloaded expert {e} not resident after fetch");
                };
                slots.push(slot as u32);
            }
            slots
        };
        self.sync_expert_slot_map();
        {
            let dst = bytemuck::cast_slice_mut::<u8, u32>(
                scratch.route_expert_idx.as_bytes_mut(),
            );
            dst[..r].copy_from_slice(&slots_for_expert);
        }
        Ok(())
    }

    /// Encode the expert + combine + HC-post phase of an offloaded layer.
    pub fn encode_offloaded_phase2(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &LayerForwardArgs<'_>,
    ) -> Result<()> {
        let t = args.t;
        if t == 0 {
            return Ok(());
        }
        self.encode_offloaded_phase2_common(
            enc,
            args.cfg,
            t,
            args.scratch,
            args.kernels,
        )
    }

    fn encode_offloaded_phase2_common(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        t: usize,
        scratch: &LayerScratch,
        kernels: &DeepSeekKernels,
    ) -> Result<()> {
        let d = cfg.hidden_size as u32;
        let inter = cfg.moe_intermediate_size as u32;
        let topk = self.topk as u32;
        let r = t * self.topk;
        let s = scratch;
        let pool = match &self.experts {
            LayerExpertStorage::Offloaded(p) => p,
            _ => bail!(
                "encode_offloaded_phase2 requires offloaded experts (layer {})",
                self.cfg_layer_idx
            ),
        };
        let packed = pool.layout().use_packed_scales;
        let e = pool.table().max_capacity() as u32;
        let r_u32 = r as u32;
        if t > 1 && r <= MAX_GROUP_R {
            kernels.group_routes_by_expert(
                enc,
                &s.route_token_idx,
                &s.route_expert_idx,
                &s.grp_expert,
                &s.grp_count,
                &s.grp_tokens,
                &s.grp_routes,
                r_u32,
            );
            enc.memory_barrier_buffers();
            encode_expert_gate_up_grouped(
                enc,
                kernels,
                &s.xq,
                pool.w1_w(),
                pool.w1_s(),
                pool.w3_w(),
                pool.w3_s(),
                &s.grp_expert,
                &s.grp_count,
                &s.grp_tokens,
                &s.grp_routes,
                &s.gate_w,
                &s.routed_gate_up,
                t as u32,
                inter,
                d,
                e,
                r_u32,
                cfg.swiglu_limit,
                packed,
            );
            enc.memory_barrier_buffers();
            encode_expert_down_grouped(
                enc,
                kernels,
                &s.routed_gate_up,
                pool.w2_w(),
                pool.w2_s(),
                &s.grp_expert,
                &s.grp_count,
                &s.grp_routes,
                &s.routed_down,
                d,
                inter,
                e,
                r_u32,
                packed,
            );
            enc.memory_barrier_buffers();
        } else {
            encode_expert_gate_up(
                enc,
                kernels,
                &s.xq,
                pool.w1_w(),
                pool.w1_s(),
                pool.w3_w(),
                pool.w3_s(),
                &s.route_token_idx,
                &s.route_expert_idx,
                &s.gate_w,
                &s.routed_gate_up,
                t as u32,
                inter,
                d,
                e,
                r_u32,
                cfg.swiglu_limit,
                packed,
            );
            enc.memory_barrier_buffers();
            encode_expert_down(
                enc,
                kernels,
                &s.routed_gate_up,
                pool.w2_w(),
                pool.w2_s(),
                &s.route_expert_idx,
                &s.routed_down,
                d,
                inter,
                e,
                r_u32,
                packed,
            );
            enc.memory_barrier_buffers();
        }
        kernels.moe_combine_hc_post_bf16(
            enc,
            &s.routed_down,
            &s.shared_out,
            &s.h,
            &s.mix_post,
            &s.mix_comb,
            &s.h,
            t as u32,
            topk,
            d,
        );
        enc.memory_barrier_buffers();
        Ok(())
    }

    /// Run an offloaded layer's decode MoE phase 2 after a speculative miss
    /// abort, overlapping background SSD/UBC reads for the missed experts with
    /// a GPU command buffer computing all resident hit experts.
    ///
    /// Works for both single-stream decode (`t = 1..=8`) and ragged batched
    /// decode (`t = 1..=32`). Every route writes its unique `orig_route` slot
    /// in `routed_down`; `hits`, `admitted_misses`, and `probation_misses` form
    /// an exact disjoint partition of the layer's unique routed experts, so
    /// the final `moe_combine_hc_post_bf16` matches running all experts from
    /// the resident pool bit-for-bit.
    ///
    /// Returns `(total_misses, io_wait_us)` where `total_misses` is the number
    /// of non-resident unique experts (admitted + probation) and `io_wait_us`
    /// measures the blocking join of the background miss loads after the hit
    /// GPU work was launched.
    ///
    /// When the batch fits the dedicated decode-miss banks, resident hits,
    /// admitted misses, and probation misses are staged into separate
    /// metadata banks and committed back-to-back without CPU pipeline drains.
    pub fn run_decode_miss_phase2_overlapped(
        &mut self,
        queue: &CommandQueue,
        args: &mut LayerForwardArgs<'_>,
        probation: Option<&mut bf_offload::StagingBank>,
    ) -> Result<(usize, u64)> {
        let snapshot = match &self.experts {
            LayerExpertStorage::Offloaded(pool) => Some(pool.snapshot_slot_table()),
            _ => None,
        };
        let mut probation = probation;
        let result = self.run_decode_miss_phase2_overlapped_impl(
            queue,
            args,
            probation.as_deref_mut(),
        );
        if result.is_err() {
            if let Some(bank) = probation.as_deref_mut() {
                bank.cancel_or_drain();
            }
            if let Some(snapshot) = snapshot
                && let LayerExpertStorage::Offloaded(pool) = &mut self.experts
            {
                pool.rollback_slot_allocations(&snapshot);
                self.sync_expert_slot_map();
            }
        }
        result
    }

    fn run_decode_miss_phase2_overlapped_impl(
        &mut self,
        queue: &CommandQueue,
        args: &mut LayerForwardArgs<'_>,
        probation: Option<&mut bf_offload::StagingBank>,
    ) -> Result<(usize, u64)> {
        let t = args.t;
        if t == 0 {
            return Ok((0, 0));
        }
        let cfg = args.cfg;
        let kernels = args.kernels;
        let d = cfg.hidden_size as u32;
        let inter = cfg.moe_intermediate_size as u32;
        let swiglu_limit = cfg.swiglu_limit;
        let topk = self.topk;
        let r = t * topk;
        if r == 0 {
            return Ok((0, 0));
        }
        let gate_idx: Vec<u32> = {
            let bytes = args
                .scratch
                .gate_idx
                .as_bytes()
                .get(..r * 4)
                .ok_or_else(|| {
                    anyhow!(
                        "decode miss route count {r} exceeds gate_idx capacity (layer {})",
                        self.cfg_layer_idx
                    )
                })?;
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let unique = dedup_expert_ids(&gate_idx);
        let store = args
            .offload
            .as_ref()
            .ok_or_else(|| anyhow!("offloaded layer forward requires OffloadCtx"))?
            .store;
        let mut probation = probation;
        let probation_cap = if decode_probation_enabled() {
            probation.as_ref().map(|b| b.bank_slots()).unwrap_or(0)
        } else {
            0
        };
        if !matches!(&self.experts, LayerExpertStorage::Offloaded(_)) {
            bail!(
                "run_decode_miss_phase2_overlapped requires offloaded experts (layer {})",
                self.cfg_layer_idx
            );
        }
        let (plan, packed, max_cap) = {
            let pool = match &mut self.experts {
                LayerExpertStorage::Offloaded(pool) => pool,
                _ => unreachable!(),
            };
            let plan = pool.resolve_with_admission(&unique, probation_cap);
            (
                plan,
                pool.layout().use_packed_scales,
                pool.table().max_capacity() as u32,
            )
        };
        if !plan.probation_misses.is_empty() && probation.is_none() {
            bail!(
                "decode probation misses planned without a probation bank (layer {})",
                self.cfg_layer_idx
            );
        }
        if !plan.overflow_misses.is_empty() {
            bail!(
                "decode probation bank capacity {} exceeded by {} expert(s) with all resident slots protected (layer {})",
                probation_cap,
                plan.overflow_misses.len(),
                self.cfg_layer_idx
            );
        }
        let total_misses = plan.admitted_misses.len() + plan.probation_misses.len();
        // The three-bank pipeline needs every phase to fit the dedicated
        // decode-miss banks; oversized batches fall back to the legacy
        // single-bank path that drains each phase before reusing Bank 0.
        let use_multibank = can_use_multibank_miss_pipeline(r, DECODE_MISS_BANK_MAX_ROUTES);

        // Launch BOTH background miss loads BEFORE any GPU work so NVMe/UBC
        // reads overlap the resident-hit GPU phase.
        let mut pending_res: Option<bf_offload::PendingResidentMissLoad> = None;
        if !plan.admitted_misses.is_empty() {
            let pool = match &mut self.experts {
                LayerExpertStorage::Offloaded(pool) => pool,
                _ => unreachable!(),
            };
            pending_res = Some(
                pool.start_fetch_misses_decode_async(store, &plan.admitted_misses)?,
            );
        }
        if !plan.probation_misses.is_empty() {
            let pool = match &self.experts {
                LayerExpertStorage::Offloaded(pool) => pool,
                _ => unreachable!(),
            };
            let bank = probation
                .as_deref_mut()
                .expect("probation bank checked above");
            bank.start_load_decode_cached(&plan.probation_misses, pool.ranges(), store)?;
        }

        // OVERLAP: launch resident-hit GPU work while miss I/O runs.
        let no_misses = total_misses == 0;
        let mut cb_hits: Option<CommandBuffer> = None;
        if !plan.hits.is_empty() {
            let mut hit_set = ExpertMembership::new();
            for &e in &plan.hits {
                hit_set.insert(e);
            }
            let hit_routes: Vec<(u32, u32, u32)> = {
                let pool = match &self.experts {
                    LayerExpertStorage::Offloaded(pool) => pool,
                    _ => unreachable!(),
                };
                let mut routes = Vec::new();
                for (orig_route, &e_raw) in gate_idx.iter().enumerate() {
                    let e = e_raw as u16;
                    if !hit_set.contains(e) {
                        continue;
                    }
                    let slot = pool.slot_for(e).ok_or_else(|| {
                        anyhow!(
                            "offloaded hit expert {e} not resident (layer {})",
                            self.cfg_layer_idx
                        )
                    })?;
                    routes.push(((orig_route / topk) as u32, orig_route as u32, slot as u32));
                }
                routes
            };
            let num_groups = stage_overlapped_grouped_routes(
                args.scratch,
                GroupedRouteBank::Primary,
                &hit_routes,
                "resident hit",
                self.cfg_layer_idx,
            )?;
            if num_groups > 0 {
                let cb = queue.new_command_buffer()?;
                {
                    let pool = match &self.experts {
                        LayerExpertStorage::Offloaded(pool) => pool,
                        _ => unreachable!(),
                    };
                    let s = &*args.scratch;
                    let mut enc = cb.new_compute_encoder()?;
                    encode_overlapped_grouped_phase(
                        &mut enc,
                        kernels,
                        s,
                        GroupedRouteBank::Primary,
                        t,
                        d,
                        inter,
                        topk as u32,
                        num_groups,
                        pool.w1_w(),
                        pool.w1_s(),
                        pool.w3_w(),
                        pool.w3_s(),
                        pool.w2_w(),
                        pool.w2_s(),
                        max_cap,
                        swiglu_limit,
                        packed,
                        no_misses,
                    );
                    enc.end();
                }
                cb.commit();
                if no_misses {
                    // SAFETY: non-blocking final commit. This CB includes the
                    // MoE combine and is the last GPU work of layer `m`.
                    // `model.rs` continues encoding layers `m + 1..` onto the
                    // same `MTLCommandQueue`, whose FIFO hardware ordering
                    // completes this CB before any later CB. The CPU never
                    // touches `s.grp_*` or the resident slot buffers again
                    // until a subsequent speculative CB on this queue
                    // completes via `wait_until_completed()` (or the final
                    // LM-head CB does), which guarantees FIFO completion of
                    // this CB first.
                    return Ok((0, 0));
                }
                cb_hits = Some(cb);
            }
        }

        // Join background miss loads while `cb_hits` is still executing.
        let t_io0 = std::time::Instant::now();
        let mut pending_err: Option<anyhow::Error> = None;
        if let Some(job) = pending_res {
            if let Err(err) = job.finish() {
                pending_err = Some(err.into());
            }
        }
        let mut prob_map: Option<HashMap<u16, usize>> = None;
        if !plan.probation_misses.is_empty() {
            match probation.as_deref_mut() {
                Some(bank) => match bank.finish_load() {
                    Ok(map) => prob_map = Some(map),
                    Err(err) => {
                        if pending_err.is_none() {
                            pending_err = Some(err.into());
                        }
                    }
                },
                None => {
                    if pending_err.is_none() {
                        pending_err = Some(anyhow!(
                            "decode probation bank missing while joining load (layer {})",
                            self.cfg_layer_idx
                        ));
                    }
                }
            }
        }
        let io_wait_us = t_io0.elapsed().as_micros() as u64;

        // The legacy fallback reuses Bank 0 (`grp_*`) for the next phase, so
        // `cb_hits` must complete before the CPU overwrites it. On any error
        // path we also drain `cb_hits` before returning so the caller's
        // rollback cannot race with an in-flight GPU read of resident slots.
        if !use_multibank || pending_err.is_some() {
            if let Some(cb) = cb_hits.take() {
                if let Err(err) = cb.wait_until_completed() {
                    if pending_err.is_none() {
                        pending_err = Some(err.into());
                    }
                }
            }
            if let Some(err) = pending_err {
                return Err(err);
            }
        }
        if !plan.admitted_misses.is_empty() {
            // Updates only the host `expert_to_slot` table; neither `cb_hits`
            // nor the upcoming `cb_misses` reads it (both use the CPU-staged
            // grouped-route banks), and the next CB on the queue is submitted
            // after this write.
            self.sync_expert_slot_map();
        }

        // Encode the miss phases. The three-bank path stages admitted misses
        // into Bank 1 and probation misses into Bank 2, then fuses both phases
        // plus the final combine into a single non-blocking `cb_misses`
        // committed after `cb_hits` on the same FIFO queue. The fallback path
        // reuses Bank 0 and drains each phase before staging the next one.
        let miss_result: Result<()> = (|| {
            if use_multibank {
                let admitted_groups = if !plan.admitted_misses.is_empty() {
                    let mut admitted_set = ExpertMembership::new();
                    for miss in &plan.admitted_misses {
                        admitted_set.insert(miss.expert_id);
                    }
                    let admitted_routes: Vec<(u32, u32, u32)> = {
                        let pool = match &self.experts {
                            LayerExpertStorage::Offloaded(pool) => pool,
                            _ => unreachable!(),
                        };
                        let mut routes = Vec::new();
                        for (orig_route, &e_raw) in gate_idx.iter().enumerate() {
                            let e = e_raw as u16;
                            if !admitted_set.contains(e) {
                                continue;
                            }
                            let slot = pool.slot_for(e).ok_or_else(|| {
                                anyhow!(
                                    "admitted offloaded expert {e} missing slot (layer {})",
                                    self.cfg_layer_idx
                                )
                            })?;
                            routes.push((
                                (orig_route / topk) as u32,
                                orig_route as u32,
                                slot as u32,
                            ));
                        }
                        routes
                    };
                    let num_groups = stage_overlapped_grouped_routes(
                        args.scratch,
                        GroupedRouteBank::MissAdmit,
                        &admitted_routes,
                        "admitted miss",
                        self.cfg_layer_idx,
                    )?;
                    if num_groups == 0 {
                        bail!(
                            "admitted miss phase produced no routes (layer {})",
                            self.cfg_layer_idx
                        );
                    }
                    Some(num_groups)
                } else {
                    None
                };

                let prob_phase = if let Some(pmap) = &prob_map {
                    let mut prob_set = ExpertMembership::new();
                    for &e in &plan.probation_misses {
                        prob_set.insert(e);
                    }
                    let mut prob_routes = Vec::new();
                    for (orig_route, &e_raw) in gate_idx.iter().enumerate() {
                        let e = e_raw as u16;
                        if !prob_set.contains(e) {
                            continue;
                        }
                        let slot = *pmap.get(&e).ok_or_else(|| {
                            anyhow!(
                                "probation expert {e} missing from bank map (layer {})",
                                self.cfg_layer_idx
                            )
                        })?;
                        prob_routes.push((
                            (orig_route / topk) as u32,
                            orig_route as u32,
                            slot as u32,
                        ));
                    }
                    let num_groups = stage_overlapped_grouped_routes(
                        args.scratch,
                        GroupedRouteBank::MissProb,
                        &prob_routes,
                        "probation miss",
                        self.cfg_layer_idx,
                    )?;
                    if num_groups == 0 {
                        bail!(
                            "probation miss phase produced no routes (layer {})",
                            self.cfg_layer_idx
                        );
                    }
                    let bank = probation
                        .as_ref()
                        .map(|bank| &**bank)
                        .ok_or_else(|| anyhow!("decode probation bank missing for phase 2"))?;
                    Some((num_groups, bank))
                } else {
                    None
                };

                if admitted_groups.is_some() || prob_phase.is_some() {
                    let cb = queue.new_command_buffer()?;
                    {
                        let mut enc = cb.new_compute_encoder()?;
                        if let Some(num_groups) = admitted_groups {
                            let include_combine = prob_phase.is_none();
                            let pool = match &self.experts {
                                LayerExpertStorage::Offloaded(pool) => pool,
                                _ => unreachable!(),
                            };
                            let s = &*args.scratch;
                            encode_overlapped_grouped_phase(
                                &mut enc,
                                kernels,
                                s,
                                GroupedRouteBank::MissAdmit,
                                t,
                                d,
                                inter,
                                topk as u32,
                                num_groups,
                                pool.w1_w(),
                                pool.w1_s(),
                                pool.w3_w(),
                                pool.w3_s(),
                                pool.w2_w(),
                                pool.w2_s(),
                                max_cap,
                                swiglu_limit,
                                packed,
                                include_combine,
                            );
                        }
                        if let Some((num_groups, prob_bank)) = prob_phase {
                            if admitted_groups.is_some() {
                                // Both phases reuse `routed_gate_up` /
                                // `routed_down`; order the admitted writes
                                // before the probation phase overwrites the
                                // intermediate gate-up scratch.
                                enc.memory_barrier_buffers();
                            }
                            let prob_e = prob_bank.bank_slots() as u32;
                            let prob_packed = prob_bank.layout().use_packed_scales;
                            let s = &*args.scratch;
                            encode_overlapped_grouped_phase(
                                &mut enc,
                                kernels,
                                s,
                                GroupedRouteBank::MissProb,
                                t,
                                d,
                                inter,
                                topk as u32,
                                num_groups,
                                prob_bank.w1_w(),
                                prob_bank.w1_s(),
                                prob_bank.w3_w(),
                                prob_bank.w3_s(),
                                prob_bank.w2_w(),
                                prob_bank.w2_s(),
                                prob_e,
                                swiglu_limit,
                                prob_packed,
                                true,
                            );
                        }
                        enc.end();
                    }
                    cb.commit();
                    // SAFETY: non-blocking final commit. `cb_hits` (Bank 0
                    // resident hits) and `cb_misses` (Banks 1/2 + combine) are
                    // committed in order to the same FIFO `MTLCommandQueue`, so
                    // all `cb_hits` writes complete before `cb_misses` starts
                    // and `cb_misses` completes before any later CB on the
                    // queue. `pool.resolve_with_admission` never evicts a
                    // protected hit, so the asynchronous admitted-miss slot
                    // fills cannot overwrite any resident slot read by
                    // `cb_hits`. The CPU never touches Banks 0/1/2, those
                    // resident slots, or the probation bank again until a
                    // subsequent CB on this queue completes via
                    // `wait_until_completed()` (or the final LM-head CB does),
                    // which FIFO ordering guarantees is after both CBs.
                }
                return Ok(());
            }

            // Legacy single-bank fallback (oversized batch > Bank 1/2
            // capacity): stage into Bank 0 and drain each phase before the CPU
            // overwrites Bank 0.
            if !plan.admitted_misses.is_empty() {
                let mut admitted_set = ExpertMembership::new();
                for miss in &plan.admitted_misses {
                    admitted_set.insert(miss.expert_id);
                }
                let admitted_routes: Vec<(u32, u32, u32)> = {
                    let pool = match &self.experts {
                        LayerExpertStorage::Offloaded(pool) => pool,
                        _ => unreachable!(),
                    };
                    let mut routes = Vec::new();
                    for (orig_route, &e_raw) in gate_idx.iter().enumerate() {
                        let e = e_raw as u16;
                        if !admitted_set.contains(e) {
                            continue;
                        }
                        let slot = pool.slot_for(e).ok_or_else(|| {
                            anyhow!(
                                "admitted offloaded expert {e} missing slot (layer {})",
                                self.cfg_layer_idx
                            )
                        })?;
                        routes.push((
                            (orig_route / topk) as u32,
                            orig_route as u32,
                            slot as u32,
                        ));
                    }
                    routes
                };
                let num_groups = stage_overlapped_grouped_routes(
                    args.scratch,
                    GroupedRouteBank::Primary,
                    &admitted_routes,
                    "admitted miss",
                    self.cfg_layer_idx,
                )?;
                if num_groups == 0 {
                    bail!(
                        "admitted miss phase produced no routes (layer {})",
                        self.cfg_layer_idx
                    );
                }
                let include_combine = prob_map.is_none();
                let cb = queue.new_command_buffer()?;
                {
                    let pool = match &self.experts {
                        LayerExpertStorage::Offloaded(pool) => pool,
                        _ => unreachable!(),
                    };
                    let s = &*args.scratch;
                    let mut enc = cb.new_compute_encoder()?;
                    encode_overlapped_grouped_phase(
                        &mut enc,
                        kernels,
                        s,
                        GroupedRouteBank::Primary,
                        t,
                        d,
                        inter,
                        topk as u32,
                        num_groups,
                        pool.w1_w(),
                        pool.w1_s(),
                        pool.w3_w(),
                        pool.w3_s(),
                        pool.w2_w(),
                        pool.w2_s(),
                        max_cap,
                        swiglu_limit,
                        packed,
                        include_combine,
                    );
                    enc.end();
                }
                cb.commit();
                if include_combine {
                    // SAFETY: this CB is the final GPU work of layer `m`. We
                    // intentionally skip `wait_until_completed()`: `model.rs`
                    // continues encoding layers `m + 1..` onto the same
                    // `MTLCommandQueue` (strict FIFO hardware ordering), and
                    // the CPU never overwrites `s.grp_*` or the resident slot
                    // buffers again until a subsequent speculative CB on this
                    // queue completes via `wait_until_completed()` (or the
                    // final LM-head CB does). That wait guarantees this CB has
                    // already completed in FIFO order.
                } else {
                    // A probation phase will overwrite `s.grp_*` on the CPU
                    // next, so wait for this CB to finish reading it first.
                    cb.wait_until_completed()?;
                }
            }

            // Run probation-bank experts against the shared survival bank and
            // finish with `moe_combine_hc_post_bf16`.
            if let Some(pmap) = prob_map.as_ref() {
                let mut prob_set = ExpertMembership::new();
                for &e in &plan.probation_misses {
                    prob_set.insert(e);
                }
                let mut prob_routes = Vec::new();
                for (orig_route, &e_raw) in gate_idx.iter().enumerate() {
                    let e = e_raw as u16;
                    if !prob_set.contains(e) {
                        continue;
                    }
                    let slot = *pmap.get(&e).ok_or_else(|| {
                        anyhow!(
                            "probation expert {e} missing from bank map (layer {})",
                            self.cfg_layer_idx
                        )
                    })?;
                    prob_routes.push((
                        (orig_route / topk) as u32,
                        orig_route as u32,
                        slot as u32,
                    ));
                }
                let num_groups = stage_overlapped_grouped_routes(
                    args.scratch,
                    GroupedRouteBank::Primary,
                    &prob_routes,
                    "probation miss",
                    self.cfg_layer_idx,
                )?;
                if num_groups == 0 {
                    bail!(
                        "probation miss phase produced no routes (layer {})",
                        self.cfg_layer_idx
                    );
                }
                let prob_bank = probation
                    .as_ref()
                    .map(|bank| &**bank)
                    .ok_or_else(|| anyhow!("decode probation bank missing for phase 2"))?;
                let prob_e = prob_bank.bank_slots() as u32;
                let prob_packed = prob_bank.layout().use_packed_scales;
                let cb = queue.new_command_buffer()?;
                {
                    let s = &*args.scratch;
                    let mut enc = cb.new_compute_encoder()?;
                    encode_overlapped_grouped_phase(
                        &mut enc,
                        kernels,
                        s,
                        GroupedRouteBank::Primary,
                        t,
                        d,
                        inter,
                        topk as u32,
                        num_groups,
                        prob_bank.w1_w(),
                        prob_bank.w1_s(),
                        prob_bank.w3_w(),
                        prob_bank.w3_s(),
                        prob_bank.w2_w(),
                        prob_bank.w2_s(),
                        prob_e,
                        swiglu_limit,
                        prob_packed,
                        true,
                    );
                    enc.end();
                }
                cb.commit();
                // SAFETY: non-blocking final commit. This CB is the last GPU
                // work of layer `m`. `model.rs` immediately encodes layers
                // `m + 1..` onto the same `MTLCommandQueue`, so FIFO hardware
                // ordering runs this CB to completion before any later CB. The
                // probation bank and `s.grp_*` scratch buffers are never
                // overwritten again until a subsequent speculative CB on this
                // queue completes via `wait_until_completed()` (or the final
                // LM-head CB does), which guarantees this CB already finished
                // reading them; if layer `m + 1` runs purely on the GPU, FIFO
                // ordering likewise serializes its writes to `s.grp_*` after
                // this CB's reads.
            }

            Ok(())
        })();

        if let Err(err) = miss_result {
            // Error path safety: any failure after `cb_hits` was committed must
            // drain it before returning so the caller's rollback and
            // `cancel_or_drain()` cannot race with an in-flight GPU read.
            if let Some(cb) = cb_hits.take() {
                let _ = cb.wait_until_completed();
            }
            return Err(err);
        }
        Ok((total_misses, io_wait_us))
    }

    /// Execute offloaded MoE + HC combine for exact-path prefill (`t > 1`),
    /// supporting arbitrary `unique_experts > active_capacity` via
    /// resident-first waves and CPU-packed `<= 8`-token grouped MXFP4 kernels.
    pub fn run_offloaded_prefill_phase2(
        &mut self,
        queue: &CommandQueue,
        args: &mut LayerForwardArgs<'_>,
    ) -> Result<()> {
        let t = args.t;
        if t == 0 {
            return Ok(());
        }
        let cfg = args.cfg;
        let kernels = args.kernels;
        let d = cfg.hidden_size as u32;
        let inter = cfg.moe_intermediate_size as u32;
        let topk = self.topk;
        let r = t * topk;
        let use_grouped32 = kernels.has_nax()
            && t >= 32
            && d % 32 == 0
            && inter % 32 == 0;
        let gate_idx: Vec<u32> = {
            let bytes = &args.scratch.gate_idx.as_bytes()[..r * 4];
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let unique = dedup_expert_ids(&gate_idx);
        let capacity = match &self.experts {
            LayerExpertStorage::Offloaded(pool) => pool.table().active_capacity(),
            _ => bail!(
                "run_offloaded_prefill_phase2 requires offloaded experts (layer {})",
                self.cfg_layer_idx
            ),
        };
        let waves = partition_resident_first_waves(
            &unique,
            |e| match &self.experts {
                LayerExpertStorage::Offloaded(pool) => pool.slot_for(e).is_some(),
                _ => false,
            },
            capacity,
        );
        if waves.is_empty() {
            return Ok(());
        }
        let (store, io_queue, io_files) = {
            let off = args
                .offload
                .as_ref()
                .ok_or_else(|| anyhow!("offloaded layer forward requires OffloadCtx"))?;
            (off.store, off.io_queue, off.io_files)
        };
        for (wave_idx, wave) in waves.iter().enumerate() {
            // Resolve and fetch this wave's experts. Every wave has at most
            // `capacity` unique experts, so no miss overflows the slot table.
            let snapshot = match &self.experts {
                LayerExpertStorage::Offloaded(pool) => pool.snapshot_slot_table(),
                _ => unreachable!(),
            };
            {
                let pool = match &mut self.experts {
                    LayerExpertStorage::Offloaded(p) => p,
                    _ => unreachable!(),
                };
                let plan = pool.resolve_or_plan(wave);
                if !plan.misses.is_empty() {
                    if let Err(err) = pool.fetch_misses_io(
                        store,
                        io_queue,
                        io_files,
                        &plan.misses,
                        None,
                    ) {
                        pool.rollback_slot_allocations(&snapshot);
                        return Err(err.into());
                    }
                }
            }
            self.sync_expert_slot_map();

            // Gather this wave's routes and CPU-pack them into <=32-route
            // groups when the NAX prefill path is active, else <=8-route.
            let wave_set: HashSet<u16> = wave.iter().copied().collect();
            let (num_groups, ge, gc, gt, gr) = {
                let pool = match &self.experts {
                    LayerExpertStorage::Offloaded(p) => p,
                    _ => unreachable!(),
                };
                let mut wave_routes: Vec<(u32, u32, u32)> = Vec::new();
                for (orig_route, &e_raw) in gate_idx.iter().enumerate() {
                    let e = e_raw as u16;
                    if !wave_set.contains(&e) {
                        continue;
                    }
                    let slot = pool.slot_for(e).ok_or_else(|| {
                        anyhow!("offloaded expert {e} not resident after fetch")
                    })?;
                    let tok = (orig_route / topk) as u32;
                    wave_routes.push((tok, orig_route as u32, slot as u32));
                }
                if use_grouped32 {
                    pack_routes_into_groups32(&wave_routes)
                } else {
                    pack_routes_into_groups(&wave_routes)
                }
            };
            if num_groups == 0 {
                continue;
            }
            if use_grouped32 {
                if num_groups > args.scratch.max_group32_capacity {
                    bail!(
                        "grouped32 route count {num_groups} exceeds scratch max_group32_capacity {}",
                        args.scratch.max_group32_capacity
                    );
                }
                write_grouped_routes_to_scratch32(
                    args.scratch, num_groups, &ge, &gc, &gt, &gr,
                );
            } else {
                if num_groups > args.scratch.max_group_capacity {
                    bail!(
                        "grouped route count {num_groups} exceeds scratch max_group_capacity {}",
                        args.scratch.max_group_capacity
                    );
                }
                write_grouped_routes_to_scratch(
                    args.scratch, num_groups, &ge, &gc, &gt, &gr,
                );
            }

            let pool = match &self.experts {
                LayerExpertStorage::Offloaded(p) => p,
                _ => unreachable!(),
            };
            let packed = pool.layout().use_packed_scales;
            let e = pool.table().max_capacity() as u32;
            let s = &*args.scratch;
            let cb = queue.new_command_buffer()?;
            {
                let mut enc = cb.new_compute_encoder()?;
                if use_grouped32 {
                    encode_expert_gate_up_grouped32(
                        &mut enc,
                        kernels,
                        &s.xq,
                        pool.w1_w(),
                        pool.w1_s(),
                        pool.w3_w(),
                        pool.w3_s(),
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_tokens,
                        &s.grp_routes,
                        &s.gate_w,
                        &s.routed_gate_up,
                        t as u32,
                        inter,
                        d,
                        e,
                        num_groups as u32,
                        cfg.swiglu_limit,
                        packed,
                    );
                    enc.memory_barrier_buffers();
                    encode_expert_down_grouped32(
                        &mut enc,
                        kernels,
                        &s.routed_gate_up,
                        pool.w2_w(),
                        pool.w2_s(),
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_routes,
                        &s.routed_down,
                        d,
                        inter,
                        e,
                        num_groups as u32,
                        packed,
                    );
                } else {
                    encode_expert_gate_up_grouped(
                        &mut enc,
                        kernels,
                        &s.xq,
                        pool.w1_w(),
                        pool.w1_s(),
                        pool.w3_w(),
                        pool.w3_s(),
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_tokens,
                        &s.grp_routes,
                        &s.gate_w,
                        &s.routed_gate_up,
                        t as u32,
                        inter,
                        d,
                        e,
                        num_groups as u32,
                        cfg.swiglu_limit,
                        packed,
                    );
                    enc.memory_barrier_buffers();
                    encode_expert_down_grouped(
                        &mut enc,
                        kernels,
                        &s.routed_gate_up,
                        pool.w2_w(),
                        pool.w2_s(),
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_routes,
                        &s.routed_down,
                        d,
                        inter,
                        e,
                        num_groups as u32,
                        packed,
                    );
                }
                enc.memory_barrier_buffers();
                if wave_idx + 1 == waves.len() {
                    kernels.moe_combine_hc_post_bf16(
                        &mut enc,
                        &s.routed_down,
                        &s.shared_out,
                        &s.h,
                        &s.mix_post,
                        &s.mix_comb,
                        &s.h,
                        t as u32,
                        topk as u32,
                        d,
                    );
                    enc.memory_barrier_buffers();
                }
                enc.end();
            }
            cb.commit();
            cb.wait_until_completed()?;
        }
        Ok(())
    }

    /// Execute offloaded MoE + HC combine for prefill (`t > 1`) using the
    /// transient 2-bank zero-eviction [`bf_offload::PrefillStagingPool`].
    ///
    /// Resident experts execute directly from the decode pool (never evicted);
    /// non-resident experts stream through the two transient staging banks with
    /// cross-batch and cross-layer double-buffered NVMe loads overlapped with
    /// GPU work. Returns `(io_wait_us, gpu_wait_us)` for profiling.
    pub fn run_offloaded_prefill_phase2_staged(
        &mut self,
        queue: &CommandQueue,
        args: &mut LayerForwardArgs<'_>,
        staging: &mut bf_offload::PrefillStagingPool,
        next_prefetch: Option<(usize, &[u16], &[bf_offload::ExpertFileRanges])>,
    ) -> Result<(u64, u64)> {
        let t = args.t;
        if t == 0 {
            return Ok((0, 0));
        }
        let cfg = args.cfg;
        let kernels = args.kernels;
        let d = cfg.hidden_size as u32;
        let inter = cfg.moe_intermediate_size as u32;
        let topk = self.topk;
        let r = t * topk;
        let use_grouped32 = kernels.has_nax()
            && t >= 32
            && d % 32 == 0
            && inter % 32 == 0;
        let gate_idx: Vec<u32> = {
            let bytes = &args.scratch.gate_idx.as_bytes()[..r * 4];
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let unique = dedup_expert_ids(&gate_idx);
        let store = args
            .offload
            .as_ref()
            .ok_or_else(|| anyhow!("offloaded layer forward requires OffloadCtx"))?
            .store;
        let cfg_layer_idx = self.cfg_layer_idx;
        let (hits, misses, packed) = {
            let pool = match &mut self.experts {
                LayerExpertStorage::Offloaded(p) => p,
                _ => bail!(
                    "run_offloaded_prefill_phase2_staged requires offloaded experts (layer {})",
                    cfg_layer_idx
                ),
            };
            let mut hits = Vec::new();
            let mut misses = Vec::new();
            for &e in &unique {
                if pool.slot_for(e).is_some() {
                    hits.push(e);
                } else {
                    misses.push(e);
                }
            }
            // Feed every routed prefill occurrence back into slot-table hotness
            // so cold experts heavily routed by this prompt rank higher for
            // decode admission (resident hits are touched once per unique id).
            pool.record_prefill_routed_experts(&gate_idx);
            let packed = pool.layout().use_packed_scales;
            (hits, misses, packed)
        };

        let bank_slots = staging.bank_slots();
        let mut batches: Vec<(usize, Vec<u16>, bool)> = Vec::new();
        if let Some((pb_idx, pb_exps)) = staging.find_prefetched_bank(cfg_layer_idx) {
            let first_hit: Vec<u16> = misses
                .iter()
                .copied()
                .filter(|e| pb_exps.contains(e))
                .collect();
            if !first_hit.is_empty() {
                batches.push((pb_idx, first_hit, true));
                let rest: Vec<u16> = misses
                    .iter()
                    .copied()
                    .filter(|e| !pb_exps.contains(e))
                    .collect();
                let mut bank = 1 - pb_idx;
                for chunk in rest.chunks(bank_slots) {
                    batches.push((bank, chunk.to_vec(), false));
                    bank = 1 - bank;
                }
            } else {
                let mut bank = 0usize;
                for chunk in misses.chunks(bank_slots) {
                    batches.push((bank, chunk.to_vec(), false));
                    bank = 1 - bank;
                }
            }
        } else {
            let mut bank = 0usize;
            for chunk in misses.chunks(bank_slots) {
                batches.push((bank, chunk.to_vec(), false));
                bank = 1 - bank;
            }
        }

        // Start the first cold batch load before launching resident GPU work.
        if !batches.is_empty() && !batches[0].2 {
            let pool = match &self.experts {
                LayerExpertStorage::Offloaded(p) => p,
                _ => unreachable!(),
            };
            staging.start_bank_load(
                batches[0].0,
                cfg_layer_idx,
                &batches[0].1,
                pool.ranges(),
                store,
            )?;
            batches[0].2 = true;
        }

        let mut io_us = 0u64;
        let mut gpu_us = 0u64;
        let mut prev_cb: Option<CommandBuffer> = None;

        // Overlap #1: launch resident-hit GPU work without waiting.
        if !hits.is_empty() {
            let hit_set: HashSet<u16> = hits.iter().copied().collect();
            let (num_groups, ge, gc, gt, gr) = {
                let pool = match &self.experts {
                    LayerExpertStorage::Offloaded(p) => p,
                    _ => unreachable!(),
                };
                let mut hit_routes: Vec<(u32, u32, u32)> = Vec::new();
                for (orig_route, &e_raw) in gate_idx.iter().enumerate() {
                    let e = e_raw as u16;
                    if !hit_set.contains(&e) {
                        continue;
                    }
                    let slot = pool.slot_for(e).ok_or_else(|| {
                        anyhow!(
                            "offloaded expert {e} not resident during staged prefill (layer {cfg_layer_idx})"
                        )
                    })?;
                    hit_routes.push((
                        (orig_route / topk) as u32,
                        orig_route as u32,
                        slot as u32,
                    ));
                }
                if use_grouped32 {
                    pack_routes_into_groups32(&hit_routes)
                } else {
                    pack_routes_into_groups(&hit_routes)
                }
            };
            if num_groups > 0 {
                if use_grouped32 {
                    if num_groups > args.scratch.max_group32_capacity {
                        bail!(
                            "grouped32 route count {num_groups} exceeds scratch max_group32_capacity {}",
                            args.scratch.max_group32_capacity
                        );
                    }
                    write_grouped_routes_to_scratch32(
                        args.scratch, num_groups, &ge, &gc, &gt, &gr,
                    );
                } else {
                    if num_groups > args.scratch.max_group_capacity {
                        bail!(
                            "grouped route count {num_groups} exceeds scratch max_group_capacity {}",
                            args.scratch.max_group_capacity
                        );
                    }
                    write_grouped_routes_to_scratch(
                        args.scratch, num_groups, &ge, &gc, &gt, &gr,
                    );
                }
                let pool = match &self.experts {
                    LayerExpertStorage::Offloaded(p) => p,
                    _ => unreachable!(),
                };
                let e = pool.table().max_capacity() as u32;
                let s = &*args.scratch;
                let cb_hits = queue.new_command_buffer()?;
                {
                    let mut enc = cb_hits.new_compute_encoder()?;
                    if use_grouped32 {
                        encode_expert_gate_up_grouped32(
                            &mut enc,
                            kernels,
                            &s.xq,
                            pool.w1_w(),
                            pool.w1_s(),
                            pool.w3_w(),
                            pool.w3_s(),
                            &s.grp_expert,
                            &s.grp_count,
                            &s.grp_tokens,
                            &s.grp_routes,
                            &s.gate_w,
                            &s.routed_gate_up,
                            t as u32,
                            inter,
                            d,
                            e,
                            num_groups as u32,
                            cfg.swiglu_limit,
                            packed,
                        );
                        enc.memory_barrier_buffers();
                        encode_expert_down_grouped32(
                            &mut enc,
                            kernels,
                            &s.routed_gate_up,
                            pool.w2_w(),
                            pool.w2_s(),
                            &s.grp_expert,
                            &s.grp_count,
                            &s.grp_routes,
                            &s.routed_down,
                            d,
                            inter,
                            e,
                            num_groups as u32,
                            packed,
                        );
                    } else {
                        encode_expert_gate_up_grouped(
                            &mut enc,
                            kernels,
                            &s.xq,
                            pool.w1_w(),
                            pool.w1_s(),
                            pool.w3_w(),
                            pool.w3_s(),
                            &s.grp_expert,
                            &s.grp_count,
                            &s.grp_tokens,
                            &s.grp_routes,
                            &s.gate_w,
                            &s.routed_gate_up,
                            t as u32,
                            inter,
                            d,
                            e,
                            num_groups as u32,
                            cfg.swiglu_limit,
                            packed,
                        );
                        enc.memory_barrier_buffers();
                        encode_expert_down_grouped(
                            &mut enc,
                            kernels,
                            &s.routed_gate_up,
                            pool.w2_w(),
                            pool.w2_s(),
                            &s.grp_expert,
                            &s.grp_count,
                            &s.grp_routes,
                            &s.routed_down,
                            d,
                            inter,
                            e,
                            num_groups as u32,
                            packed,
                        );
                    }
                    enc.memory_barrier_buffers();
                    if batches.is_empty() {
                        kernels.moe_combine_hc_post_bf16(
                            &mut enc,
                            &s.routed_down,
                            &s.shared_out,
                            &s.h,
                            &s.mix_post,
                            &s.mix_comb,
                            &s.h,
                            t as u32,
                            topk as u32,
                            d,
                        );
                        enc.memory_barrier_buffers();
                    }
                    enc.end();
                }
                cb_hits.commit();
                prev_cb = Some(cb_hits);
            }
        }

        if batches.is_empty() {
            if let Some((next_l, next_cold, next_ranges)) = next_prefetch {
                if !next_cold.is_empty() {
                    let n = next_cold.len().min(staging.bank_slots());
                    staging.start_bank_load(0, next_l, &next_cold[..n], next_ranges, store)?;
                }
            }
            if let Some(cb) = prev_cb.take() {
                let t_gpu0 = std::time::Instant::now();
                cb.wait_until_completed()?;
                gpu_us += t_gpu0.elapsed().as_micros() as u64;
            }
            return Ok((0, gpu_us));
        }

        // Overlap #2 setup: preload batch 1 on the idle alternate bank while
        // `cb_hits` runs on the GPU.
        if batches.len() >= 2 && !batches[1].2 && batches[0].2 {
            let pool = match &self.experts {
                LayerExpertStorage::Offloaded(p) => p,
                _ => unreachable!(),
            };
            staging.start_bank_load(
                batches[1].0,
                cfg_layer_idx,
                &batches[1].1,
                pool.ranges(),
                store,
            )?;
            batches[1].2 = true;
        }

        for bi in 0..batches.len() {
            let b_idx = batches[bi].0;
            let t_io0 = std::time::Instant::now();
            let exp_to_slot = staging.finish_bank_load(b_idx)?.1;
            io_us += t_io0.elapsed().as_micros() as u64;

            // Overlap CPU route building/sorting/packing with `prev_cb` on the
            // GPU: none of these host-only steps touches `args.scratch.grp_*`,
            // so only `write_grouped_routes_to_scratch*` and `cb_cold`
            // encoding need to wait for the previous command buffer.
            let batch_set: HashSet<u16> = batches[bi].1.iter().copied().collect();
            let mut batch_routes: Vec<(u32, u32, u32)> = Vec::new();
            for (orig_route, &e_raw) in gate_idx.iter().enumerate() {
                let e = e_raw as u16;
                if !batch_set.contains(&e) {
                    continue;
                }
                let slot = *exp_to_slot.get(&e).ok_or_else(|| {
                    anyhow!(
                        "staged expert {e} missing from bank map (layer {cfg_layer_idx})"
                    )
                })?;
                batch_routes.push((
                    (orig_route / topk) as u32,
                    orig_route as u32,
                    slot as u32,
                ));
            }
            let (num_groups, ge, gc, gt, gr) = if use_grouped32 {
                pack_routes_into_groups32(&batch_routes)
            } else {
                pack_routes_into_groups(&batch_routes)
            };
            if num_groups == 0 {
                bail!("staged prefill batch for layer {cfg_layer_idx} produced no routes");
            }
            if use_grouped32 {
                if num_groups > args.scratch.max_group32_capacity {
                    bail!(
                        "grouped32 route count {num_groups} exceeds scratch max_group32_capacity {}",
                        args.scratch.max_group32_capacity
                    );
                }
            } else {
                if num_groups > args.scratch.max_group_capacity {
                    bail!(
                        "grouped route count {num_groups} exceeds scratch max_group_capacity {}",
                        args.scratch.max_group_capacity
                    );
                }
            }

            let t_gpu0 = std::time::Instant::now();
            if let Some(cb) = prev_cb.take() {
                cb.wait_until_completed()?;
            }
            gpu_us += t_gpu0.elapsed().as_micros() as u64;

            if use_grouped32 {
                write_grouped_routes_to_scratch32(
                    args.scratch, num_groups, &ge, &gc, &gt, &gr,
                );
            } else {
                write_grouped_routes_to_scratch(
                    args.scratch, num_groups, &ge, &gc, &gt, &gr,
                );
            }
            let is_final = bi + 1 == batches.len();
            let cb_cold = queue.new_command_buffer()?;
            {
                let bank = staging.bank(b_idx);
                let e = bank.bank_slots() as u32;
                let s = &*args.scratch;
                let mut enc = cb_cold.new_compute_encoder()?;
                if use_grouped32 {
                    encode_expert_gate_up_grouped32(
                        &mut enc,
                        kernels,
                        &s.xq,
                        bank.w1_w(),
                        bank.w1_s(),
                        bank.w3_w(),
                        bank.w3_s(),
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_tokens,
                        &s.grp_routes,
                        &s.gate_w,
                        &s.routed_gate_up,
                        t as u32,
                        inter,
                        d,
                        e,
                        num_groups as u32,
                        cfg.swiglu_limit,
                        packed,
                    );
                    enc.memory_barrier_buffers();
                    encode_expert_down_grouped32(
                        &mut enc,
                        kernels,
                        &s.routed_gate_up,
                        bank.w2_w(),
                        bank.w2_s(),
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_routes,
                        &s.routed_down,
                        d,
                        inter,
                        e,
                        num_groups as u32,
                        packed,
                    );
                } else {
                    encode_expert_gate_up_grouped(
                        &mut enc,
                        kernels,
                        &s.xq,
                        bank.w1_w(),
                        bank.w1_s(),
                        bank.w3_w(),
                        bank.w3_s(),
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_tokens,
                        &s.grp_routes,
                        &s.gate_w,
                        &s.routed_gate_up,
                        t as u32,
                        inter,
                        d,
                        e,
                        num_groups as u32,
                        cfg.swiglu_limit,
                        packed,
                    );
                    enc.memory_barrier_buffers();
                    encode_expert_down_grouped(
                        &mut enc,
                        kernels,
                        &s.routed_gate_up,
                        bank.w2_w(),
                        bank.w2_s(),
                        &s.grp_expert,
                        &s.grp_count,
                        &s.grp_routes,
                        &s.routed_down,
                        d,
                        inter,
                        e,
                        num_groups as u32,
                        packed,
                    );
                }
                enc.memory_barrier_buffers();
                if is_final {
                    kernels.moe_combine_hc_post_bf16(
                        &mut enc,
                        &s.routed_down,
                        &s.shared_out,
                        &s.h,
                        &s.mix_post,
                        &s.mix_comb,
                        &s.h,
                        t as u32,
                        topk as u32,
                        d,
                    );
                    enc.memory_barrier_buffers();
                }
                enc.end();
            }
            cb_cold.commit();

            let other = 1 - b_idx;
            if bi + 1 < batches.len() {
                if !batches[bi + 1].2 {
                    let pool = match &self.experts {
                        LayerExpertStorage::Offloaded(p) => p,
                        _ => unreachable!(),
                    };
                    staging.start_bank_load(
                        batches[bi + 1].0,
                        cfg_layer_idx,
                        &batches[bi + 1].1,
                        pool.ranges(),
                        store,
                    )?;
                    batches[bi + 1].2 = true;
                }
            } else if is_final {
                if let Some((next_l, next_cold, next_ranges)) = next_prefetch {
                    if !next_cold.is_empty() {
                        let n = next_cold.len().min(staging.bank_slots());
                        staging.start_bank_load(
                            other,
                            next_l,
                            &next_cold[..n],
                            next_ranges,
                            store,
                        )?;
                    }
                }
            }
            prev_cb = Some(cb_cold);
        }
        if let Some(cb) = prev_cb.take() {
            let t_gpu0 = std::time::Instant::now();
            cb.wait_until_completed()?;
            gpu_us += t_gpu0.elapsed().as_micros() as u64;
        }
        Ok((io_us, gpu_us))
    }

    /// Encode an offloaded layer's phase 1, GPU expert-to-slot mapping, and
    /// phase 2 into a single encoder (no host round-trip between phases).
    pub fn encode_offloaded_speculative(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        miss_layer_buf: &Buffer,
        gate_log_buf: &Buffer,
        log_layer_idx: u32,
    ) -> Result<()> {
        self.encode_offloaded_speculative_inner(
            enc,
            args,
            Some((miss_layer_buf, gate_log_buf)),
            log_layer_idx,
        )
    }

    /// Convenience variant of [`Self::encode_offloaded_speculative`] that uses
    /// `args.scratch.spec_miss_layer` and `args.scratch.spec_gate_log`.
    pub fn encode_offloaded_speculative_scratch(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        log_layer_idx: u32,
    ) -> Result<()> {
        self.encode_offloaded_speculative_inner(enc, args, None, log_layer_idx)
    }

    /// Re-map routed expert ids to current slot ids after the host has fetched
    /// missing experts and synced `expert_to_slot` for this layer.
    pub fn encode_map_experts_to_slots(
        &self,
        enc: &mut ComputeEncoder<'_>,
        scratch: &LayerScratch,
        kernels: &DeepSeekKernels,
        rows: usize,
        log_layer_idx: u32,
    ) -> Result<()> {
        if !matches!(&self.experts, LayerExpertStorage::Offloaded(_)) {
            bail!(
                "encode_map_experts_to_slots requires offloaded experts (layer {})",
                self.cfg_layer_idx
            );
        }
        let expert_to_slot = self.expert_to_slot.as_ref().ok_or_else(|| {
            anyhow!(
                "offloaded layer {} missing expert_to_slot buffer",
                self.cfg_layer_idx
            )
        })?;
        let r = (rows * self.topk) as u32;
        kernels.map_experts_to_slots(
            enc,
            &scratch.gate_idx,
            expert_to_slot,
            &scratch.route_expert_idx,
            &scratch.spec_gate_log,
            &scratch.spec_miss_layer,
            r,
            self.num_experts as u32,
            log_layer_idx,
        );
        enc.memory_barrier_buffers();
        Ok(())
    }

    fn encode_offloaded_speculative_inner(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut LayerForwardArgs<'_>,
        explicit_buffers: Option<(&Buffer, &Buffer)>,
        log_layer_idx: u32,
    ) -> Result<()> {
        if !matches!(&self.experts, LayerExpertStorage::Offloaded(_)) {
            bail!(
                "encode_offloaded_speculative requires offloaded experts (layer {})",
                self.cfg_layer_idx
            );
        }
        self.encode_offloaded_phase1(enc, args)?;
        let expert_to_slot = self.expert_to_slot.as_ref().ok_or_else(|| {
            anyhow!(
                "offloaded layer {} missing expert_to_slot buffer",
                self.cfg_layer_idx
            )
        })?;
        let r = (args.t * self.topk) as u32;
        let fully_resident = match &self.experts {
            LayerExpertStorage::Offloaded(pool) => pool.is_fully_resident(),
            LayerExpertStorage::AllResident { .. } => false,
        };
        {
            let kernels = args.kernels;
            let s = &*args.scratch;
            let (miss_buf, log_buf) = match explicit_buffers {
                Some((miss, log)) => (miss, log),
                None => (&s.spec_miss_layer, &s.spec_gate_log),
            };
            let slot_start = enc.indirect_slot_count() as u32
                + u32::from(r > 0);
            let slot_count = if fully_resident {
                0
            } else {
                spec_tail_slot_bound(
                    slot_start,
                    args.cfg.num_hidden_layers,
                    log_layer_idx,
                    args.t,
                    args.start_pos,
                    s.idx_scores_capacity,
                    0,
                    s.tree_len,
                    s.bos_rows.len(),
                )
            };
            kernels.map_experts_to_slots_and_zero_tail(
                enc,
                &s.gate_idx,
                expert_to_slot,
                &s.route_expert_idx,
                log_buf,
                miss_buf,
                r,
                self.num_experts as u32,
                log_layer_idx,
                &s.spec_indirect_args,
                slot_start,
                slot_count,
            );
        }
        enc.memory_barrier_buffers();
        self.encode_offloaded_phase2(enc, args)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Fused batched decode (`B >= 2` requests, each advancing by `t = 1`)
    // -----------------------------------------------------------------------

    /// Encode the shared-weight phase of a ragged batched pass for `B`
    /// independent requests. `req_rows[b]` is request `b`'s contiguous token
    /// count and `sum(req_rows)` is the shared row count. All dense projections
    /// run once over `total_rows`; only the per-request KV, indexer-score, and
    /// attention work loops over `b in 0..B`.
    pub fn encode_batch_phase1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut BatchLayerForwardArgs<'_>,
    ) -> Result<()> {
        self.encode_batch_phase1_inner(enc, args, false)?;
        Ok(())
    }

    /// Encode the distributed `TP` attention phase of a ragged batch up through
    /// partial `wo_b` output in `scratch.attn_sub` (stopping before `hc_post_bf16`).
    /// Returns the total batched row count `t`.
    pub fn encode_batch_distributed_attn(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut BatchLayerForwardArgs<'_>,
    ) -> Result<usize> {
        self.encode_batch_phase1_inner(enc, args, true)
    }

    /// Encode the distributed `EP` MoE phase of a ragged batch (applies attention
    /// `hc_post_bf16`, runs FFN HC mix + router + optional `shared_experts` +
    /// locally-owned routed experts, and combines partial MoE output into
    /// `scratch.attn_sub[..t * d]`).
    pub fn encode_batch_distributed_moe(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        t: usize,
        scratch: &LayerScratch,
        kernels: &DeepSeekKernels,
    ) -> Result<()> {
        self.encode_distributed_moe_common(enc, cfg, t, scratch, kernels, false)
    }

    fn encode_batch_phase1_inner(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut BatchLayerForwardArgs<'_>,
        stop_before_hc_post: bool,
    ) -> Result<usize> {
        Ok(self
            .encode_batch_phase1_inner_opts(enc, args, stop_before_hc_post, false)?
            .0)
    }

    fn encode_batch_phase1_inner_opts(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut BatchLayerForwardArgs<'_>,
        stop_before_hc_post: bool,
        defer_shared_w2: bool,
    ) -> Result<(usize, bool)> {
        let cfg = args.cfg;
        let kernels = args.kernels;
        let mla = args.mla_kernels;
        let start_positions = args.start_positions;
        let capture_outs = args.capture_outs;
        let req_rows = args.req_rows;
        let b_count = args.caches.len();
        if b_count == 0
            || b_count != args.shareds.len()
            || b_count != req_rows.len()
            || b_count > start_positions.len()
        {
            bail!(
                "batched layer forward requires matching non-empty caches/shareds/req_rows/start_positions"
            );
        }
        let mut t = 0usize;
        for &n in req_rows {
            if n == 0 {
                bail!("batched layer forward request rows must be >= 1");
            }
            t = t
                .checked_add(n)
                .ok_or_else(|| anyhow!("batched layer forward row count overflow"))?;
        }
        if t == 0 {
            bail!("batched layer forward requires at least one row");
        }
        if t > args.scratch.max_rows {
            bail!(
                "batched layer forward rows {t} exceeds scratch max_rows {}",
                args.scratch.max_rows
            );
        }
        args.scratch.bos_rows.clear();
        {
            let mut row_off = 0usize;
            for (&sp, &n) in start_positions.iter().zip(req_rows.iter()) {
                if sp == 0 {
                    args.scratch.bos_rows.push(row_off);
                }
                row_off += n;
            }
        }
        let d = cfg.hidden_size as u32;
        let hc = cfg.hc_mult as u32;
        let h_heads = self.local_num_heads as u32;
        let hd = cfg.head_dim as u32;
        let q_rank = cfg.q_lora_rank as u32;
        let og = self.local_o_groups as u32;
        let o_rank = cfg.o_lora_rank as u32;
        let idxh = cfg.index_n_heads as u32;
        let idxd = cfg.index_head_dim as u32;
        let rd = cfg.qk_rope_head_dim as u32;
        let rd_half_bytes = (cfg.qk_rope_head_dim / 2).max(1) * 4;
        let eps = cfg.rms_norm_eps;
        let window = cfg.sliding_window.max(1);
        let topk = self.topk as u32;
        let num_experts = self.num_experts as u32;
        let ratio = self.ratio;
        let hd_bytes = cfg.head_dim * 2;
        let q_row_bytes = self.local_num_heads * cfg.head_dim * 2;

        let shareds = &mut *args.shareds;
        let caches = &mut *args.caches;
        let device = args.device;
        let topk_idx = cfg.index_topk.max(1);
        if self.is_index_source {
            for (b, shared) in shareds.iter_mut().enumerate() {
                let buf = shared.ensure_idx_buffer(device, req_rows[b], topk_idx)?;
                shared.idx = Some(buf);
            }
        }

        let mut preps = Vec::with_capacity(b_count);
        let mut row_off = 0usize;
        let mut comp_rope_off = 0usize;
        for (b, cache) in caches.iter().enumerate() {
            let n_b = req_rows[b];
            let old_local_len = cache.local_len.min(window);
            let old_comp_len = cache.comp_len;
            let pending_len = if ratio > 1 {
                cache.pending_len.min(1)
            } else {
                0
            };
            let (n_new, new_pending, total_rows_b) = if self.is_kv_source && ratio > 0 {
                if ratio == 1 {
                    (n_b, 0usize, n_b)
                } else {
                    let total = pending_len + n_b;
                    (total / ratio, total % ratio, total)
                }
            } else {
                (0usize, 0usize, 0usize)
            };
            let comp_len_new = old_comp_len + n_new;
            let m_index = if self.is_kv_source {
                comp_len_new
            } else {
                shareds[b].index_len
            };
            let comp_len_attn = if self.is_kv_source {
                comp_len_new
            } else {
                shareds[b].comp_len
            };
            if self.is_kv_source
                && ratio > 0
                && cache.layout.max_comp > 0
                && comp_len_new > cache.layout.max_comp
            {
                bail!(
                    "compressed KV capacity {} exceeded ({comp_len_new}) at layer {} (request {b})",
                    cache.layout.max_comp,
                    self.cfg_layer_idx
                );
            }
            if m_index > args.scratch.max_comp {
                bail!(
                    "index score width {m_index} exceeds scratch max_comp {} (layer {}, request {b})",
                    args.scratch.max_comp,
                    self.cfg_layer_idx
                );
            }
            preps.push(BatchLayerPrep {
                row_off,
                n_b,
                comp_rope_off,
                old_local_len,
                old_comp_len,
                pending_len,
                n_new,
                new_pending,
                total_rows: total_rows_b,
                comp_len_new,
                m_index,
                comp_len_attn,
            });
            row_off += n_b;
            comp_rope_off += n_new;
        }

        let s = &*args.scratch;

        // ---- Shared t = total_rows phase: Engram -----------------------
        if let Some(engram) = &self.engram {
            let n_rows = (t * engram.rows_per_token) as u32;
            let table_idx = self.engram_table_index.unwrap_or(0);
            let engram_rows_buf: &Buffer = if table_idx < 2 {
                &s.engram_rows_by_table[table_idx]
            } else {
                &s.engram_rows
            };
            mla.engram_dequant_rows_bf16(enc, engram_rows_buf, &s.engram_dequant, n_rows);
            enc.memory_barrier_buffers();
            kernels.act_quant_fp8_gs32(
                enc,
                &s.engram_dequant,
                &s.engram_flat_q,
                t as u32,
                engram.in_dim as u32,
            );
            enc.memory_barrier_buffers();
            kernels.mxfp8_linear_bf16(
                enc,
                &s.engram_flat_q,
                &engram.wkv_w,
                &engram.wkv_s,
                &s.engram_wkv_out,
                t as u32,
                d * (hc + 1),
                engram.in_dim as u32,
            );
            enc.memory_barrier_buffers();
            mla.engram_gate_add_bf16(
                enc,
                &s.h,
                &s.engram_wkv_out,
                &engram.q_weight,
                &engram.k_weight,
                t as u32,
                d,
                eps,
            );
            enc.memory_barrier_buffers();
        }

        // ---- Optional DSpark hidden capture ----------------------------
        if let Some(caps) = capture_outs
            && !caps.is_empty()
            && let Some(ti) = cfg
                .dspark_target_layer_ids
                .iter()
                .position(|&id| id == self.cfg_layer_idx)
        {
            let target_count = cfg.dspark_target_layer_ids.len().max(1);
            let hc_stride = cfg.hc_mult * cfg.hidden_size * 2;
            if args.capture_per_target {
                if caps.len() < b_count * target_count {
                    bail!(
                        "capture_per_target requires {} capture buffers, got {}",
                        b_count * target_count,
                        caps.len()
                    );
                }
                for b in 0..b_count {
                    let cap = &caps[b * target_count + ti];
                    mla.mean_hc_bf16_at(
                        enc,
                        &s.h,
                        preps[b].row_off * hc_stride,
                        cap.buffer,
                        cap.byte_offset,
                        preps[b].n_b as u32,
                        d,
                        d,
                        0,
                    );
                }
            } else if caps.len() == 1 {
                let cols = (target_count * cfg.hidden_size) as u32;
                mla.mean_hc_bf16(
                    enc,
                    &s.h,
                    caps[0].buffer,
                    caps[0].byte_offset,
                    t as u32,
                    d,
                    cols,
                    (ti * cfg.hidden_size) as u32,
                );
            } else {
                let cols = (target_count * cfg.hidden_size) as u32;
                for b in 0..b_count.min(caps.len()) {
                    let cap = &caps[b];
                    mla.mean_hc_bf16_at(
                        enc,
                        &s.h,
                        preps[b].row_off * hc_stride,
                        cap.buffer,
                        cap.byte_offset,
                        preps[b].n_b as u32,
                        d,
                        cols,
                        (ti * cfg.hidden_size) as u32,
                    );
                }
            }
            enc.memory_barrier_buffers();
        }

        // ---- Shared t = total_rows phase: HC attn + attention projections
        if t == 1 {
            kernels.hc_mix_pre_norm_t1(
                enc,
                &s.h,
                &self.hc_attn.fn_w,
                &self.hc_attn.scale,
                &self.hc_attn.base,
                &s.pre,
                &self.attn_norm,
                &s.hc_partials,
                &s.mix_pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else if (2..=32).contains(&t) {
            kernels.hc_mix_pre_norm_batch_bf16(
                enc,
                &s.h,
                &self.hc_attn.fn_w,
                &self.hc_attn.scale,
                &self.hc_attn.base,
                &s.pre,
                &self.attn_norm,
                &s.hc_partials,
                &s.mix_pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                t as u32,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else {
            kernels.hc_mix_sinkhorn_fast(
                enc,
                &s.h,
                &self.hc_attn.fn_w,
                &self.hc_attn.scale,
                &self.hc_attn.base,
                &s.hc_partials,
                &s.mix_pre,
                &s.mix_post,
                &s.mix_comb,
                t as u32,
                d,
                cfg.hc_eps,
            );
            encode_hc_pre_norm_quant(
                enc,
                kernels,
                &s.h,
                &s.pre,
                &self.attn_norm,
                &s.x,
                &s.xq,
                t,
                cfg.hc_mult,
                d,
            );
            enc.memory_barrier_buffers();
        }
        if !(2..=16).contains(&t)
            || !kernels.mxfp8_dual_linear_nax_bf16(
                enc,
                &s.xq,
                &self.attn.wq_a_w,
                &self.attn.wq_a_s,
                &s.query_lora,
                &self.attn.wkv_w,
                &self.attn.wkv_s,
                &s.kv_input,
                t as u32,
                q_rank,
                hd,
                d,
            )
        {
            let used_splitk = encode_mxfp8_linear_bf16_opt_splitk(
                enc,
                kernels,
                s,
                &s.xq,
                &self.attn.wq_a_w,
                &self.attn.wq_a_s,
                &s.query_lora,
                t as u32,
                q_rank,
                d,
            );
            if used_splitk {
                enc.memory_barrier_buffers();
            }
            encode_mxfp8_linear_bf16_opt_splitk(
                enc,
                kernels,
                s,
                &s.xq,
                &self.attn.wkv_w,
                &self.attn.wkv_s,
                &s.kv_input,
                t as u32,
                hd,
                d,
            );
        }
        enc.memory_barrier_buffers();
        kernels.rmsnorm_act_quant_bf16(
            enc,
            &s.query_lora,
            &self.attn.q_norm,
            &s.qr,
            &s.qr_q,
            t as u32,
            q_rank,
            eps,
        );
        kernels.rmsnorm_bf16(
            enc,
            &s.kv_input,
            &self.attn.kv_norm,
            &s.kv_norm,
            t as u32,
            hd,
            eps,
        );
        enc.memory_barrier_buffers();
        let (cos_tok, sin_tok) = if self.attn_ratio == 0 {
            (&s.cos_main, &s.sin_main)
        } else {
            (&s.cos_comp_tok, &s.sin_comp_tok)
        };
        let fused_wqb = (2..=16).contains(&t)
            && kernels.mxfp8_wqb_rope_nax_bf16(
                enc,
                &s.qr_q,
                &self.attn.wq_b_w,
                &self.attn.wq_b_s,
                cos_tok,
                sin_tok,
                &s.q_rope,
                t as u32,
                h_heads * hd,
                q_rank,
                hd,
                rd,
            );
        if !fused_wqb {
            encode_mxfp8_linear_bf16_opt_splitk(
                enc,
                kernels,
                s,
                &s.qr_q,
                &self.attn.wq_b_w,
                &self.attn.wq_b_s,
                &s.q_proj,
                t as u32,
                h_heads * hd,
                q_rank,
            );
        }
        kernels.rope_act_quant_bf16(
            enc,
            &s.kv_norm,
            cos_tok,
            sin_tok,
            &s.kv_rope,
            t as u32,
            1,
            hd,
            rd,
            false,
        );
        enc.memory_barrier_buffers();
        if !fused_wqb {
            encode_rope_offset(
                enc,
                &kernels.rope_bf16,
                &s.q_proj,
                0,
                cos_tok,
                sin_tok,
                &s.q_rope,
                0,
                t as u32,
                h_heads,
                hd,
                rd,
                false,
            );
        }

        // ---- Shared t = total_rows phase: compressor linear projections -
        if self.is_kv_source && ratio > 0 {
            let comp = self
                .compressor
                .as_ref()
                .ok_or_else(|| anyhow!("missing compressor weights"))?;
            let wgate = if ratio > 1 {
                Some(
                    comp.wgate
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing compressor.wgate"))?,
                )
            } else {
                None
            };
            encode_bf16_linear(
                enc,
                kernels,
                mla,
                &s.x,
                &comp.wkv,
                &s.comp_kv_raw,
                t as u32,
                hd,
                d,
            );
            if let Some(wgate) = wgate {
                encode_bf16_linear(
                    enc,
                    kernels,
                    mla,
                    &s.x,
                    wgate,
                    &s.comp_gate_raw,
                    t as u32,
                    hd,
                    d,
                );
            }
            enc.memory_barrier_buffers();
        }

        // ---- Shared t = total_rows phase: indexer query/weights -------
        let skip_all_indexer_scoring = self.is_index_source
            && preps
                .iter()
                .all(|prep| should_skip_indexer_scoring(prep.m_index, cfg.index_topk));
        if self.is_index_source && !skip_all_indexer_scoring {
            let idx = self
                .indexer
                .as_ref()
                .ok_or_else(|| anyhow!("missing indexer weights"))?;
            encode_mxfp8_linear_bf16_opt_splitk(
                enc,
                kernels,
                s,
                &s.qr_q,
                &idx.wq_b_w,
                &idx.wq_b_s,
                &s.idx_q_proj,
                t as u32,
                idxh * idxd,
                q_rank,
            );
            encode_bf16_linear(
                enc,
                kernels,
                mla,
                &s.x,
                &idx.weights_proj,
                &s.idx_weights_bf16,
                t as u32,
                idxh,
                d,
            );
            enc.memory_barrier_buffers();
            encode_rope_offset(
                enc,
                &kernels.rope_bf16,
                &s.idx_q_proj,
                0,
                &s.cos_comp_tok,
                &s.sin_comp_tok,
                &s.idx_q_rope,
                0,
                t as u32,
                idxh,
                idxd,
                rd,
                false,
            );
            enc.memory_barrier_buffers();
            mla.act_quant_fp4_gs32_e8m0(
                enc,
                &s.idx_q_rope,
                &s.idx_q_rope,
                t as u32 * idxh,
                idxd,
            );
            let wscale = ((cfg.index_head_dim * cfg.index_n_heads) as f32).powf(-0.5);
            mla.scale_bf16_to_f32(
                enc,
                &s.idx_weights_bf16,
                &s.idx_weights,
                t as u32 * idxh,
                wscale,
            );
            enc.memory_barrier_buffers();
        }

        // ---- Per-request KV / indexer / attention ops ------------------
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let nax_mla = nax_mla_available(kernels, h_heads, hd);
        let topk_u32 = cfg.index_topk as u32;
        let block_size = cfg.candidate_block_size;
        let use_candidates = block_size > 0 && cfg.candidate_topk_blocks > 0;
        let is_candidate_source =
            use_candidates && self.cfg_layer_idx == cfg.candidate_source_layer_id;
        let mut all_did_rope_aq = b_count > 0;
        for b in 0..b_count {
            let prep = &preps[b];
            let row_off = prep.row_off;
            let n_b = prep.n_b;
            let old_local_len = prep.old_local_len;
            let old_comp_len = prep.old_comp_len;
            let n_new = prep.n_new;
            let q_start = start_positions[b] as i32;
            let cos_off = prep.comp_rope_off * rd_half_bytes;
            let (cos_comp_buf, sin_comp_buf) = if ratio == 1 {
                (&s.cos_comp_r1, &s.sin_comp_r1)
            } else {
                (&s.cos_comp, &s.sin_comp)
            };

            if self.is_kv_source && ratio > 0 {
                let comp = self
                    .compressor
                    .as_ref()
                    .ok_or_else(|| anyhow!("missing compressor weights"))?;
                if ratio > 1
                    && n_b > 1
                    && n_b <= VERIFY_RAW_MAX_ROWS
                    && let (Some(vkv), Some(vgate)) = (
                        caches[b].verify_comp_kv_raw.as_ref(),
                        caches[b].verify_comp_gate_raw.as_ref(),
                    )
                {
                    mla.copy_bf16(
                        enc,
                        &s.comp_kv_raw,
                        row_off * hd_bytes,
                        vkv,
                        0,
                        n_b as u32 * hd,
                    );
                    mla.copy_bf16(
                        enc,
                        &s.comp_gate_raw,
                        row_off * hd_bytes,
                        vgate,
                        0,
                        n_b as u32 * hd,
                    );
                }
                if ratio == 1 {
                    mla.compress_kv_ratio1_bf16_at_src(
                        enc,
                        &s.comp_kv_raw,
                        row_off * hd_bytes,
                        &comp.norm,
                        &s.comp_latent,
                        0,
                        n_b as u32,
                        hd,
                        eps,
                    );
                    enc.memory_barrier_buffers();
                } else {
                    if prep.pending_len == 1 {
                        let pkv = caches[b]
                            .pending_kv
                            .as_ref()
                            .ok_or_else(|| anyhow!("missing pending_kv buffer"))?;
                        let pgate = caches[b]
                            .pending_gate
                            .as_ref()
                            .ok_or_else(|| anyhow!("missing pending_gate buffer"))?;
                        mla.copy_bf16(enc, pkv, 0, &s.comp_kv_all, 0, hd);
                        mla.copy_bf16(enc, pgate, 0, &s.comp_gate_all, 0, hd);
                        enc.memory_barrier_buffers();
                    }
                    mla.copy_bf16(
                        enc,
                        &s.comp_kv_raw,
                        row_off * hd_bytes,
                        &s.comp_kv_all,
                        prep.pending_len * hd_bytes,
                        n_b as u32 * hd,
                    );
                    mla.copy_bf16(
                        enc,
                        &s.comp_gate_raw,
                        row_off * hd_bytes,
                        &s.comp_gate_all,
                        prep.pending_len * hd_bytes,
                        n_b as u32 * hd,
                    );
                    enc.memory_barrier_buffers();
                    if n_new > 0 {
                        mla.compress_kv_ratio2_bf16(
                            enc,
                            &s.comp_kv_all,
                            &s.comp_gate_all,
                            &comp.norm,
                            &s.comp_latent,
                            prep.total_rows as u32,
                            hd,
                            eps,
                        );
                        enc.memory_barrier_buffers();
                    }
                    if prep.new_pending == 1 {
                        let pkv = caches[b]
                            .pending_kv
                            .as_ref()
                            .ok_or_else(|| anyhow!("missing pending_kv buffer"))?;
                        let pgate = caches[b]
                            .pending_gate
                            .as_ref()
                            .ok_or_else(|| anyhow!("missing pending_gate buffer"))?;
                        let last_row = prep.total_rows - 1;
                        mla.copy_bf16(
                            enc,
                            &s.comp_kv_all,
                            last_row * hd_bytes,
                            pkv,
                            0,
                            hd,
                        );
                        mla.copy_bf16(
                            enc,
                            &s.comp_gate_all,
                            last_row * hd_bytes,
                            pgate,
                            0,
                            hd,
                        );
                        enc.memory_barrier_buffers();
                    }
                }

                if n_new > 0 {
                    encode_rope_offset_cos(
                        enc,
                        &kernels.rope_bf16,
                        &s.comp_latent,
                        0,
                        cos_comp_buf,
                        cos_off,
                        sin_comp_buf,
                        cos_off,
                        &s.comp_rope,
                        0,
                        n_new as u32,
                        1,
                        hd,
                        rd,
                        false,
                    );
                    enc.memory_barrier_buffers();
                    let ckv = caches[b]
                        .comp_kv
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing comp_kv cache buffer"))?;
                    mla.pack_fp4_gs16_e4m3_at(
                        enc,
                        &s.comp_rope,
                        ckv,
                        old_comp_len * packed_row_bytes(hd as usize),
                        n_new as u32,
                        hd as u32,
                    );
                    enc.memory_barrier_buffers();
                }

                if self.is_index_source && n_new > 0 {
                    let idx = self
                        .indexer
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing indexer weights"))?;
                    let wk = idx
                        .wk
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing indexer.wk"))?;
                    let kn = idx
                        .k_norm
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing indexer.k_norm"))?;
                    encode_bf16_linear(
                        enc,
                        kernels,
                        mla,
                        &s.comp_latent,
                        wk,
                        &s.idx_k_raw,
                        n_new as u32,
                        idxd,
                        hd,
                    );
                    enc.memory_barrier_buffers();
                    kernels.rmsnorm_bf16(
                        enc,
                        &s.idx_k_raw,
                        kn,
                        &s.idx_k_norm,
                        n_new as u32,
                        idxd,
                        eps,
                    );
                    enc.memory_barrier_buffers();
                    encode_rope_offset_cos(
                        enc,
                        &kernels.rope_bf16,
                        &s.idx_k_norm,
                        0,
                        cos_comp_buf,
                        cos_off,
                        sin_comp_buf,
                        cos_off,
                        &s.idx_k_rope,
                        0,
                        n_new as u32,
                        1,
                        idxd,
                        rd,
                        false,
                    );
                    enc.memory_barrier_buffers();
                    let index_k_fp4 = caches[b].layout.index_k_fp4;
                    let ik = caches[b]
                        .index_k
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing index_k cache buffer"))?;
                    if index_k_fp4 {
                        let row_bytes =
                            packed_index_k_row_bytes(cfg.index_head_dim);
                        mla.pack_fp4_gs32_e8m0_at(
                            enc,
                            &s.idx_k_rope,
                            ik,
                            old_comp_len * row_bytes,
                            n_new as u32,
                            idxd,
                        );
                    } else {
                        mla.act_quant_fp4_gs32_e8m0(
                            enc,
                            &s.idx_k_rope,
                            &s.idx_k_rope,
                            n_new as u32,
                            idxd,
                        );
                        enc.memory_barrier_buffers();
                        mla.copy_bf16(
                            enc,
                            &s.idx_k_rope,
                            0,
                            ik,
                            old_comp_len * idxd as usize * 2,
                            n_new as u32 * idxd,
                        );
                    }
                    enc.memory_barrier_buffers();
                }
            }

            if self.is_index_source {
                let index_k_arc = if self.is_kv_source {
                    caches[b].index_k.clone()
                } else {
                    shareds[b].index_k.clone()
                }
                .ok_or_else(|| anyhow!("missing index_k state"))?;
                let index_k_buf = index_k_arc.as_ref();
                let m_index = prep.m_index;
                let index_k_fp4 = caches[b].layout.index_k_fp4;
                let index_k_row_bytes = if index_k_fp4 {
                    packed_index_k_row_bytes(cfg.index_head_dim)
                } else {
                    cfg.index_head_dim * 2
                };
                if index_k_buf.len()
                    < m_index.saturating_mul(index_k_row_bytes)
                {
                    bail!(
                        "index_k buffer too short for scoring width {m_index} at layer {} (request {b})",
                        self.cfg_layer_idx
                    );
                }
                let use_pruned = use_candidates
                    && m_index > 2048
                    && self.cfg_layer_idx > cfg.candidate_source_layer_id
                    && shareds[b].candidates.is_some()
                    && shareds[b].candidate_cols > 0;
                let out_idx = shareds[b]
                    .idx
                    .clone()
                    .ok_or_else(|| anyhow!("missing shared selected idx state"))?;
                let skip_indexer_scoring =
                    should_skip_indexer_scoring(m_index, cfg.index_topk);
                if skip_indexer_scoring {
                    let needed = n_b.saturating_mul(m_index);
                    debug_assert!(needed <= s.idx_scores_capacity);
                    if needed > s.idx_scores_capacity {
                        bail!(
                            "ragged short-context indexer scores need {needed} floats, scratch capacity {} (layer {}, request {b})",
                            s.idx_scores_capacity,
                            self.cfg_layer_idx
                        );
                    }
                    mla.sparse_indexer_topk_select_at(
                        enc,
                        &s.idx_scores,
                        0,
                        out_idx.as_ref(),
                        0,
                        n_b as u32,
                        m_index as u32,
                        topk_u32,
                        self.attn_ratio as u32,
                        q_start,
                    );
                    enc.memory_barrier_buffers();
                } else if use_pruned {
                    let cand_cols = shareds[b].candidate_cols;
                    let blocks = shareds[b].candidates.as_ref().unwrap().clone();
                    let width = cand_cols.saturating_mul(block_size);
                    let needed = n_b.saturating_mul(width);
                    debug_assert!(needed <= s.idx_scores_capacity);
                    if needed > s.idx_scores_capacity {
                        bail!(
                            "ragged pruned indexer scores need {needed} floats, scratch capacity {} (layer {}, request {b})",
                            s.idx_scores_capacity,
                            self.cfg_layer_idx
                        );
                    }
                    if index_k_fp4 {
                        mla.sparse_indexer_scores_candidates_fp4(
                            enc,
                            &s.idx_q_rope,
                            row_off * idxh as usize * idxd as usize * 2,
                            &s.idx_weights,
                            row_off * idxh as usize * 4,
                            index_k_buf,
                            blocks.as_ref(),
                            &s.idx_scores,
                            n_b as u32,
                            idxh,
                            idxd,
                            m_index as u32,
                            self.attn_ratio as u32,
                            q_start,
                            block_size as u32,
                            cand_cols as u32,
                        );
                    } else {
                        mla.sparse_indexer_scores_candidates_bf16(
                            enc,
                            &s.idx_q_rope,
                            row_off * idxh as usize * idxd as usize * 2,
                            &s.idx_weights,
                            row_off * idxh as usize * 4,
                            index_k_buf,
                            blocks.as_ref(),
                            &s.idx_scores,
                            n_b as u32,
                            idxh,
                            idxd,
                            m_index as u32,
                            self.attn_ratio as u32,
                            q_start,
                            block_size as u32,
                            cand_cols as u32,
                        );
                    }
                    enc.memory_barrier_buffers();
                    mla.sparse_indexer_candidate_select(
                        enc,
                        &s.idx_scores,
                        blocks.as_ref(),
                        out_idx.as_ref(),
                        n_b as u32,
                        width as u32,
                        cand_cols as u32,
                        topk_u32,
                        block_size as u32,
                    );
                    enc.memory_barrier_buffers();
                } else {
                    let needed = n_b.saturating_mul(m_index);
                    debug_assert!(needed <= s.idx_scores_capacity);
                    if needed > s.idx_scores_capacity {
                        bail!(
                            "ragged indexer scores need {needed} floats, scratch capacity {} (layer {}, request {b})",
                            s.idx_scores_capacity,
                            self.cfg_layer_idx
                        );
                    }
                    if m_index > 0 {
                        if index_k_fp4 {
                            mla.sparse_indexer_scores_fp4_at(
                                enc,
                                &s.idx_q_rope,
                                row_off * idxh as usize * idxd as usize * 2,
                                &s.idx_weights,
                                row_off * idxh as usize * 4,
                                index_k_buf,
                                &s.idx_scores,
                                0,
                                n_b as u32,
                                idxh,
                                idxd,
                                m_index as u32,
                                self.attn_ratio as u32,
                                q_start,
                            );
                        } else {
                            mla.sparse_indexer_scores_bf16_at(
                                enc,
                                &s.idx_q_rope,
                                row_off * idxh as usize * idxd as usize * 2,
                                &s.idx_weights,
                                row_off * idxh as usize * 4,
                                index_k_buf,
                                &s.idx_scores,
                                0,
                                n_b as u32,
                                idxh,
                                idxd,
                                m_index as u32,
                                self.attn_ratio as u32,
                                q_start,
                            );
                        }
                        enc.memory_barrier_buffers();
                    }
                    if is_candidate_source && m_index > 2048 {
                        let n_blocks = m_index.div_ceil(block_size);
                        let cand_cols = cfg.candidate_topk_blocks.min(n_blocks).max(1);
                        let blocks = shareds[b].ensure_candidate_buffer(
                            device,
                            n_b,
                            cand_cols,
                        )?;
                        encode_candidate_blocks_force_tail_at(
                            enc,
                            mla,
                            s,
                            &s.idx_scores,
                            blocks.as_ref(),
                            0,
                            n_b as u32,
                            m_index as u32,
                            cand_cols as u32,
                            block_size as u32,
                            self.attn_ratio as u32,
                            q_start,
                            u32::MAX,
                        );
                        enc.memory_barrier_buffers();
                        shareds[b].candidates = Some(blocks);
                        shareds[b].candidate_cols = cand_cols;
                    }
                    mla.sparse_indexer_topk_select_at(
                        enc,
                        &s.idx_scores,
                        0,
                        out_idx.as_ref(),
                        0,
                        n_b as u32,
                        m_index as u32,
                        topk_u32,
                        self.attn_ratio as u32,
                        q_start,
                    );
                    enc.memory_barrier_buffers();
                }
            }

            // Assemble local window for this request and run attention.
            if old_local_len > 0 {
                mla.copy_bf16(
                    enc,
                    caches[b].local_kv.as_ref(),
                    0,
                    &s.local_work,
                    0,
                    old_local_len as u32 * hd,
                );
            }
            mla.copy_bf16(
                enc,
                &s.kv_rope,
                row_off * hd_bytes,
                &s.local_work,
                old_local_len * hd_bytes,
                n_b as u32 * hd,
            );
            enc.memory_barrier_buffers();

            let keep = (old_local_len + n_b).min(window);
            let src_row = old_local_len + n_b - keep;
            let q_off = row_off * q_row_bytes;
            if self.attn_ratio == 0 {
                all_did_rope_aq = false;
                if !(nax_mla
                    && kernels.local_attn_sink_bf16_nax_h16_at(
                        enc,
                        &s.q_rope,
                        q_off,
                        &s.local_work,
                        0,
                        &self.attn.attn_sink,
                        &s.attn_out,
                        q_off,
                        n_b as u32,
                        h_heads,
                        hd,
                        (old_local_len + n_b) as u32,
                        window as u32,
                        old_local_len as i32,
                        scale,
                    ))
                {
                    encode_local_attn_offset(
                        enc,
                        &kernels.local_attn_sink_bf16,
                        &s.q_rope,
                        q_off,
                        &s.local_work,
                        0,
                        &self.attn.attn_sink,
                        &s.attn_out,
                        q_off,
                        n_b as u32,
                        h_heads,
                        hd,
                        (old_local_len + n_b) as u32,
                        window as u32,
                        old_local_len as i32,
                        scale,
                    );
                }
            } else {
                let kv_comp_arc = if self.is_kv_source {
                    caches[b].comp_kv.clone()
                } else {
                    shareds[b].kv.clone()
                }
                .ok_or_else(|| anyhow!("missing shared compressed KV state"))?;
                let ci_arc = shareds[b]
                    .idx
                    .clone()
                    .ok_or_else(|| anyhow!("missing shared selected idx state"))?;
                let rope_off = row_off * (rd as usize / 2) * 4;
                if nax_mla
                    && kernels.sparse_mla_attn_sink_packed_fp4_flash_rope_aq_nax_h16_at(
                        enc,
                        &s.q_rope,
                        q_off,
                        &s.local_work,
                        0,
                        kv_comp_arc.as_ref(),
                        ci_arc.as_ref(),
                        0,
                        &self.attn.attn_sink,
                        cos_tok,
                        rope_off,
                        sin_tok,
                        rope_off,
                        &s.flash_mla_o_partials,
                        &s.flash_mla_lse_partials,
                        &s.attn_out,
                        q_off,
                        &s.attn_out_q,
                        q_off,
                        n_b as u32,
                        h_heads,
                        hd,
                        rd,
                        (old_local_len + n_b) as u32,
                        window as u32,
                        prep.comp_len_attn as u32,
                        topk_u32,
                        old_local_len as i32,
                        scale,
                    )
                {
                    // Fused FlashDecoding Pass 2 already wrote attn_out_q for this request.
                } else {
                    all_did_rope_aq = false;
                    if !(nax_mla
                        && kernels.sparse_mla_attn_sink_packed_fp4_nax_h16_at(
                            enc,
                            &s.q_rope,
                            q_off,
                            &s.local_work,
                            0,
                            kv_comp_arc.as_ref(),
                            ci_arc.as_ref(),
                            0,
                            &self.attn.attn_sink,
                            &s.attn_out,
                            q_off,
                            n_b as u32,
                            h_heads,
                            hd,
                            (old_local_len + n_b) as u32,
                            window as u32,
                            prep.comp_len_attn as u32,
                            topk_u32,
                            old_local_len as i32,
                            scale,
                        ))
                    {
                        mla.sparse_mla_attn_sink_packed_fp4_at(
                            enc,
                            &s.q_rope,
                            q_off,
                            &s.local_work,
                            0,
                            kv_comp_arc.as_ref(),
                            ci_arc.as_ref(),
                            0,
                            &self.attn.attn_sink,
                            &s.attn_out,
                            q_off,
                            n_b as u32,
                            h_heads,
                            hd,
                            (old_local_len + n_b) as u32,
                            window as u32,
                            prep.comp_len_attn as u32,
                            topk_u32,
                            old_local_len as i32,
                            scale,
                        );
                    }
                }
            }
            // The sliding-window cache update only reads `local_work`, which
            // attention also only reads, so it can run concurrently.
            mla.copy_bf16(
                enc,
                &s.local_work,
                src_row * hd_bytes,
                caches[b].local_kv.as_ref(),
                0,
                keep as u32 * hd,
            );
            enc.memory_barrier_buffers();

            // Update host metadata for this request.
            if self.is_kv_source && ratio > 0 {
                caches[b].comp_len = prep.comp_len_new;
                if ratio > 1 {
                    caches[b].pending_len = prep.new_pending;
                    caches[b].verify_raw_len =
                        if n_b > 1 && n_b <= VERIFY_RAW_MAX_ROWS {
                            n_b
                        } else {
                            0
                        };
                }
                shareds[b].kv = caches[b].comp_kv.clone();
                shareds[b].comp_len = prep.comp_len_new;
                if self.is_index_source {
                    shareds[b].index_k = caches[b].index_k.clone();
                    shareds[b].index_len = prep.comp_len_new;
                }
            }
            caches[b].offset += n_b;
            caches[b].local_len = caches[b].offset.min(window);
        }

        // ---- Shared t = total_rows phase: attention output + FFN prelude
        if !all_did_rope_aq {
            kernels.rope_act_quant_bf16(
                enc,
                &s.attn_out,
                cos_tok,
                sin_tok,
                &s.attn_out_q,
                t as u32,
                h_heads,
                hd,
                rd,
                true,
            );
            enc.memory_barrier_buffers();
        }
        if t == 1
            || !(kernels.wo_a_grouped_act_quant_only_nax_bf16(
                enc,
                &s.attn_out_q,
                &self.attn.wo_a_w,
                &s.wo_a_out_q,
                t as u32,
                og,
                o_rank,
                h_heads * hd / og,
            ) || kernels.wo_a_grouped_act_quant_nax_bf16(
                enc,
                &s.attn_out_q,
                &self.attn.wo_a_w,
                &s.wo_a_out,
                &s.wo_a_out_q,
                t as u32,
                og,
                o_rank,
                h_heads * hd / og,
            ))
        {
            kernels.wo_a_grouped_bf16(
                enc,
                &s.attn_out_q,
                &self.attn.wo_a_w,
                &s.wo_a_out,
                t as u32,
                og,
                o_rank,
                h_heads * hd / og,
            );
            enc.memory_barrier_buffers();
            kernels.act_quant_fp8_gs32(
                enc,
                &s.wo_a_out,
                &s.wo_a_out_q,
                t as u32,
                og * o_rank,
            );
        }
        enc.memory_barrier_buffers();
        if stop_before_hc_post {
            encode_mxfp8_linear_f32_opt_splitk(
                enc,
                kernels,
                s,
                &s.wo_a_out_q,
                &self.attn.wo_b_w,
                &self.attn.wo_b_s,
                &s.dist_sub_f32,
                t as u32,
                d,
                og * o_rank,
            );
            enc.memory_barrier_buffers();
            return Ok((t, false));
        }
        if !(2..=16).contains(&t)
            || !kernels.mxfp8_wob_hc_post_nax_bf16(
                enc,
                &s.wo_a_out_q,
                &self.attn.wo_b_w,
                &self.attn.wo_b_s,
                &s.attn_sub,
                &s.h,
                &s.mix_post,
                &s.mix_comb,
                &s.h,
                t as u32,
                d,
                og * o_rank,
                d,
            )
        {
            encode_mxfp8_linear_bf16_opt_splitk(
                enc,
                kernels,
                s,
                &s.wo_a_out_q,
                &self.attn.wo_b_w,
                &self.attn.wo_b_s,
                &s.attn_sub,
                t as u32,
                d,
                og * o_rank,
            );
            enc.memory_barrier_buffers();
            kernels.hc_post_bf16(
                enc,
                &s.attn_sub,
                &s.h,
                &s.mix_post,
                &s.mix_comb,
                &s.h,
                t as u32,
                d,
            );
        }
        enc.memory_barrier_buffers();
        if t == 1 {
            kernels.hc_mix_pre_norm_t1(
                enc,
                &s.h,
                &self.hc_ffn.fn_w,
                &self.hc_ffn.scale,
                &self.hc_ffn.base,
                &s.mix_pre,
                &self.ffn_norm,
                &s.hc_partials,
                &s.pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else if (2..=32).contains(&t) {
            kernels.hc_mix_pre_norm_batch_bf16(
                enc,
                &s.h,
                &self.hc_ffn.fn_w,
                &self.hc_ffn.scale,
                &self.hc_ffn.base,
                &s.mix_pre,
                &self.ffn_norm,
                &s.hc_partials,
                &s.pre,
                &s.mix_post,
                &s.mix_comb,
                &s.x,
                &s.xq,
                t as u32,
                d,
                cfg.hc_eps,
                true,
            );
            enc.memory_barrier_buffers();
        } else {
            kernels.hc_mix_sinkhorn_fast(
                enc,
                &s.h,
                &self.hc_ffn.fn_w,
                &self.hc_ffn.scale,
                &self.hc_ffn.base,
                &s.hc_partials,
                &s.pre,
                &s.mix_post,
                &s.mix_comb,
                t as u32,
                d,
                cfg.hc_eps,
            );
            encode_hc_pre_norm_quant(
                enc,
                kernels,
                &s.h,
                &s.mix_pre,
                &self.ffn_norm,
                &s.x,
                &s.xq,
                t,
                cfg.hc_mult,
                d,
            );
            enc.memory_barrier_buffers();
        }
        let shared_inter = self.shared_inter as u32;
        kernels.gate_scores_ssp_bf16(
            enc,
            &s.x,
            &self.gate.weight,
            &s.gate_scores,
            t as u32,
            d,
            num_experts,
        );
        if self.owns_shared_expert {
            kernels.mxfp8_shared_gate_up_swiglu(
                enc,
                &s.xq,
                &self.shared_experts.w1_w,
                &self.shared_experts.w1_s,
                &self.shared_experts.w3_w,
                &self.shared_experts.w3_s,
                &s.shared_gate_up,
                t as u32,
                shared_inter,
                d,
                cfg.swiglu_limit,
            );
        }
        enc.memory_barrier_buffers();
        self.encode_gate_topk(
            enc,
            kernels,
            s,
            None,
            t,
            num_experts,
            topk,
            cfg.routed_scaling_factor,
        );
        let mut deferred_shared_w2 = false;
        if self.owns_shared_expert {
            if defer_shared_w2 {
                deferred_shared_w2 = true;
            } else {
                encode_mxfp8_linear_bf16_opt_splitk(
                    enc,
                    kernels,
                    s,
                    &s.shared_gate_up,
                    &self.shared_experts.w2_w,
                    &self.shared_experts.w2_s,
                    &s.shared_out,
                    t as u32,
                    d,
                    shared_inter,
                );
            }
        }
        enc.memory_barrier_buffers();
        Ok((t, deferred_shared_w2))
    }

    /// Encode a resident layer for a fused `B`-request decode pass.
    pub fn encode_batch_resident(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut BatchLayerForwardArgs<'_>,
    ) -> Result<()> {
        let (t, deferred_shared_w2) =
            self.encode_batch_phase1_inner_opts(enc, args, false, true)?;
        let cfg = args.cfg;
        let scratch = &*args.scratch;
        let kernels = args.kernels;
        self.encode_resident_experts_common(
            enc,
            cfg,
            t,
            scratch,
            kernels,
            deferred_shared_w2,
        )?;
        Ok(())
    }

    /// Encode the non-expert phase of an offloaded layer for a fused decode
    /// pass.
    pub fn encode_batch_offloaded_phase1(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut BatchLayerForwardArgs<'_>,
    ) -> Result<()> {
        if !matches!(self.experts, LayerExpertStorage::Offloaded(_)) {
            bail!(
                "encode_batch_offloaded_phase1 requires offloaded experts (layer {})",
                self.cfg_layer_idx
            );
        }
        self.encode_batch_phase1(enc, args)
    }

    /// Encode the expert + combine + HC-post phase of an offloaded layer for a
    /// fused decode pass.
    pub fn encode_batch_offloaded_phase2(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &BatchLayerForwardArgs<'_>,
    ) -> Result<()> {
        let t: usize = args.req_rows.iter().sum();
        self.encode_offloaded_phase2_common(
            enc,
            args.cfg,
            t,
            args.scratch,
            args.kernels,
        )
    }

    /// Encode an offloaded layer's batched phase 1, GPU expert-to-slot
    /// mapping, and phase 2 into a single encoder with zero host syncs.
    pub fn encode_batch_offloaded_speculative(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut BatchLayerForwardArgs<'_>,
        miss_layer_buf: &Buffer,
        gate_log_buf: &Buffer,
        log_layer_idx: u32,
    ) -> Result<()> {
        self.encode_batch_offloaded_speculative_inner(
            enc,
            args,
            Some((miss_layer_buf, gate_log_buf)),
            log_layer_idx,
        )
    }

    /// Scratch-buffer convenience variant of
    /// [`Self::encode_batch_offloaded_speculative`].
    pub fn encode_batch_offloaded_speculative_scratch(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut BatchLayerForwardArgs<'_>,
        log_layer_idx: u32,
    ) -> Result<()> {
        self.encode_batch_offloaded_speculative_inner(
            enc,
            args,
            None,
            log_layer_idx,
        )
    }

    fn encode_batch_offloaded_speculative_inner(
        &self,
        enc: &mut ComputeEncoder<'_>,
        args: &mut BatchLayerForwardArgs<'_>,
        explicit_buffers: Option<(&Buffer, &Buffer)>,
        log_layer_idx: u32,
    ) -> Result<()> {
        if !matches!(&self.experts, LayerExpertStorage::Offloaded(_)) {
            bail!(
                "encode_batch_offloaded_speculative requires offloaded experts (layer {})",
                self.cfg_layer_idx
            );
        }
        let rows: usize = args.req_rows.iter().sum();
        self.encode_batch_phase1(enc, args)?;
        let expert_to_slot = self.expert_to_slot.as_ref().ok_or_else(|| {
            anyhow!(
                "offloaded layer {} missing expert_to_slot buffer",
                self.cfg_layer_idx
            )
        })?;
        let r = (rows * self.topk) as u32;
        let fully_resident = match &self.experts {
            LayerExpertStorage::Offloaded(pool) => pool.is_fully_resident(),
            LayerExpertStorage::AllResident { .. } => false,
        };
        {
            let kernels = args.kernels;
            let s = &*args.scratch;
            let (miss_buf, log_buf) = match explicit_buffers {
                Some((miss, log)) => (miss, log),
                None => (&s.spec_miss_layer, &s.spec_gate_log),
            };
            let slot_start = enc.indirect_slot_count() as u32
                + u32::from(r > 0);
            let max_pos = args
                .start_positions
                .iter()
                .copied()
                .max()
                .unwrap_or(0);
            let slot_count = if fully_resident {
                0
            } else {
                spec_tail_slot_bound(
                    slot_start,
                    args.cfg.num_hidden_layers,
                    log_layer_idx,
                    rows,
                    max_pos,
                    s.idx_scores_capacity,
                    args.req_rows.len(),
                    s.tree_len,
                    s.bos_rows.len(),
                )
            };
            kernels.map_experts_to_slots_and_zero_tail(
                enc,
                &s.gate_idx,
                expert_to_slot,
                &s.route_expert_idx,
                log_buf,
                miss_buf,
                r,
                self.num_experts as u32,
                log_layer_idx,
                &s.spec_indirect_args,
                slot_start,
                slot_count,
            );
        }
        enc.memory_barrier_buffers();
        self.encode_offloaded_phase2_common(
            enc,
            args.cfg,
            rows,
            args.scratch,
            args.kernels,
        )?;
        Ok(())
    }

    fn update_host_state(&self, args: &mut LayerForwardArgs<'_>, prep: &LayerPrep) {
        self.update_host_state_with_opts(args, prep, false);
    }

    fn update_host_state_with_opts(
        &self,
        args: &mut LayerForwardArgs<'_>,
        prep: &LayerPrep,
        skip_kv_compress: bool,
    ) {
        let window = args.cfg.sliding_window.max(1);
        if prep.is_tree_verify {
            if self.is_kv_source && prep.ratio > 0 {
                args.shared.kv = args.cache.comp_kv.clone();
                args.shared.kv_bf16 = None;
                args.shared.comp_len = prep.comp_len_attn;
                if self.is_index_source {
                    args.shared.index_k = args.cache.index_k.clone();
                    args.shared.index_len = prep.m_index;
                }
            }
            if let Some(buf) = &prep.idx_buf {
                args.shared.idx = Some(buf.clone());
            }
            // Keep the layer-20 candidate blocks alive for downstream
            // tree-verify index-source layers, exactly like linear decode.
            args.cache.verify_tree_len = prep.t;
            args.cache.verify_raw_len = 0;
            return;
        }
        if self.is_kv_source && prep.ratio > 0 {
            args.cache.comp_len = prep.comp_len_new;
            if prep.ratio > 1 && !skip_kv_compress {
                args.cache.pending_len = prep.new_pending;
                args.cache.verify_raw_len =
                    if prep.t > 1 && prep.t <= VERIFY_RAW_MAX_ROWS {
                        prep.t
                    } else {
                        0
                    };
            }
            args.shared.kv = args.cache.comp_kv.clone();
            args.shared.comp_len = prep.comp_len_new;
            if self.is_index_source {
                args.shared.index_k = args.cache.index_k.clone();
                args.shared.index_len = prep.comp_len_new;
            }
        }
        if let Some(buf) = &prep.idx_buf {
            args.shared.idx = Some(buf.clone());
        }
        if !skip_kv_compress {
            args.cache.offset += prep.t;
        }
        args.cache.local_len = args.cache.offset.min(window);
    }

    /// Execute one full layer, encoding into `cb`. Returns `true` when the layer
    /// already committed and waited on `cb` (offloaded two-phase path).
    pub fn forward(
        &mut self,
        args: LayerForwardArgs<'_>,
        cb: &CommandBuffer,
        queue: &CommandQueue,
    ) -> Result<bool> {
        let mut args = args;
        if args.t == 0 {
            return Ok(false);
        }
        let is_offloaded = matches!(self.experts, LayerExpertStorage::Offloaded(_));
        if !is_offloaded {
            let prep = {
                let mut enc = cb.new_compute_encoder()?;
                let prep = self.prepare_forward(&mut args, false)?;
                if let Some(prep) = &prep {
                    self.encode_common_phase1(&mut enc, &mut args, prep)?;
                    self.encode_resident_experts(&mut enc, &args, prep)?;
                }
                enc.end();
                prep
            };
            if let Some(prep) = prep {
                self.update_host_state(&mut args, &prep);
            }
            Ok(false)
        } else {
            let prep = {
                let mut enc = cb.new_compute_encoder()?;
                let prep = self.prepare_forward(&mut args, false)?;
                if let Some(prep) = &prep {
                    self.encode_common_phase1(&mut enc, &mut args, prep)?;
                }
                enc.end();
                prep
            };
            cb.commit();
            cb.wait_until_completed()?;
            let Some(prep) = prep else {
                return Ok(true);
            };
            self.update_host_state(&mut args, &prep);
            self.resolve_offloaded_routes(&mut args)?;
            let cb2 = queue.new_command_buffer()?;
            {
                let mut enc = cb2.new_compute_encoder()?;
                self.encode_offloaded_phase2(&mut enc, &args)?;
                enc.end();
            }
            cb2.commit();
            cb2.wait_until_completed()?;
            Ok(true)
        }
    }
}

/// Arguments to [`DeepSeekLayerWeights::forward`].
pub struct CaptureOut<'a> {
    pub buffer: &'a Buffer,
    pub byte_offset: usize,
}

pub struct OffloadCtx<'a> {
    pub device: &'a Device,
    pub store: &'a SafetensorsStore,
    pub io_queue: &'a bf_metal::IoCommandQueue,
    pub io_files: &'a HashMap<PathBuf, bf_metal::IoFileHandle>,
}

pub struct LayerForwardArgs<'a> {
    pub cfg: &'a DeepSeekV41TextConfig,
    pub kernels: &'a DeepSeekKernels,
    pub mla_kernels: &'a MlaDsaKernels,
    pub scratch: &'a mut LayerScratch,
    pub shared: &'a mut SharedLayerState,
    pub cache: &'a mut LayerKvCache,
    pub device: &'a Device,
    pub start_pos: usize,
    pub t: usize,
    pub engram_row_ids: Option<&'a [u64]>,
    pub capture_out: Option<CaptureOut<'a>>,
    pub offload: Option<OffloadCtx<'a>>,
}

/// Arguments to batched (`t = B`, `1 <= B <= 8`) multi-request layer encoding.
pub struct BatchLayerForwardArgs<'a> {
    pub cfg: &'a DeepSeekV41TextConfig,
    pub kernels: &'a DeepSeekKernels,
    pub mla_kernels: &'a MlaDsaKernels,
    pub scratch: &'a mut LayerScratch,
    pub shareds: &'a mut [SharedLayerState],
    pub caches: &'a mut [&'a mut LayerKvCache],
    pub device: &'a Device,
    pub start_positions: &'a [usize],
    /// Contiguous row count per request (`len() == caches.len()`).
    pub req_rows: &'a [usize],
    pub capture_outs: Option<&'a [CaptureOut<'a>]>,
    /// When true `capture_outs` holds `b_count * target_count` buffers, one
    /// per (request, DSpark target layer) with `[rows, hidden_size]` layout.
    pub capture_per_target: bool,
    pub offload: Option<OffloadCtx<'a>>,
}

/// Thin wrapper exposing the required `DeepSeekLayer::forward` entry point.
pub struct DeepSeekLayer;

impl DeepSeekLayer {
    pub fn forward(
        weights: &mut DeepSeekLayerWeights,
        args: LayerForwardArgs<'_>,
        cb: &CommandBuffer,
        queue: &CommandQueue,
    ) -> Result<bool> {
        weights.forward(args, cb, queue)
    }
}

// ---------------------------------------------------------------------------
// Loading / encoding helpers
// ---------------------------------------------------------------------------

/// Encode fused HC pre-mix + RMSNorm + `act_quant_fp8_gs32` (`hc_pre_rmsnorm_act_quant_fp8`)
/// when `BF_FUSED_DECODE_NORM != "0"` (default ON), falling back to `hc_pre_norm_bf16`
/// when explicitly disabled.
#[allow(clippy::too_many_arguments)]
fn encode_hc_pre_norm_quant(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    h: &Buffer,
    pre: &Buffer,
    norm_w: &Buffer,
    x: &Buffer,
    xq: &Buffer,
    t: usize,
    hc_mult: usize,
    d: u32,
) {
    if fused_decode_norm_enabled() {
        // Use `1e-20f32` to match `hc_pre_norm_bf16` / `hc_mix_pre_norm_*`
        // bit-for-bit across all configs (DeepSeek-V4.1 `rms_norm_eps = 1e-20`).
        kernels.hc_pre_rmsnorm_act_quant_fp8(
            enc,
            h,
            pre,
            norm_w,
            x,
            xq,
            t as u32,
            hc_mult as u32,
            d,
            1e-20f32,
        );
    } else {
        kernels.hc_pre_norm_bf16(enc, h, pre, norm_w, x, Some(xq), t as u32, d, true);
    }
}

/// Dispatch an MXFP8 linear projection (BF16 output), routing eligible `M = 2..=8`
/// verify GEMMs through [`DeepSeekKernels::mxfp8_linear_splitk_verify`] when
/// `BF_SPLITK_VERIFY != "0"` and `s.splitk_partials` has sufficient capacity.
/// Returns `true` when Split-K was dispatched (so back-to-back calls sharing
/// `s.splitk_partials` can insert a buffer barrier).
#[allow(clippy::too_many_arguments)]
fn encode_mxfp8_linear_bf16_opt_splitk(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    s: &LayerScratch,
    x: &Buffer,
    w: &Buffer,
    scales: &Buffer,
    y: &Buffer,
    t: u32,
    n: u32,
    k: u32,
) -> bool {
    let split_k = if splitk_verify_enabled() {
        DeepSeekKernels::mxfp8_linear_splitk_recommended(t, n, k)
    } else {
        1
    };
    if split_k > 1
        && DeepSeekKernels::mxfp8_linear_splitk_partial_bytes(t, n, split_k)
            <= s.splitk_partials_bytes
    {
        kernels.mxfp8_linear_splitk_verify(
            enc,
            x,
            w,
            scales,
            &s.splitk_partials,
            y,
            t,
            n,
            k,
            split_k,
        );
        true
    } else {
        kernels.mxfp8_linear_bf16(enc, x, w, scales, y, t, n, k);
        false
    }
}

/// Dispatch an MXFP8 linear projection (coherent FP32 output for distributed
/// `TP=2` AllReduce), routing eligible `M = 2..=8` verify GEMMs through
/// [`DeepSeekKernels::mxfp8_linear_splitk_verify_f32`] when `BF_SPLITK_VERIFY != "0"`.
#[allow(clippy::too_many_arguments)]
fn encode_mxfp8_linear_f32_opt_splitk(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    s: &LayerScratch,
    x: &Buffer,
    w: &Buffer,
    scales: &Buffer,
    y: &Buffer,
    t: u32,
    n: u32,
    k: u32,
) -> bool {
    let split_k = if splitk_verify_enabled() {
        DeepSeekKernels::mxfp8_linear_splitk_recommended(t, n, k)
    } else {
        1
    };
    if split_k > 1
        && DeepSeekKernels::mxfp8_linear_splitk_partial_bytes(t, n, split_k)
            <= s.splitk_partials_bytes
    {
        kernels.mxfp8_linear_splitk_verify_f32(
            enc,
            x,
            w,
            scales,
            &s.splitk_partials,
            y,
            t,
            n,
            k,
            split_k,
        );
        true
    } else {
        kernels.mxfp8_linear_f32(enc, x, w, scales, y, t, n, k);
        false
    }
}

fn read_tensor_row_range_bytes(
    store: &SafetensorsStore,
    name: &str,
    total_rows: usize,
    row_start: usize,
    row_end: usize,
) -> Result<Vec<u8>> {
    if !store.contains(name) {
        bail!("missing tensor `{name}`");
    }
    let info = store
        .tensor_info(name)
        .with_context(|| format!("inspecting `{name}`"))?;
    if total_rows == 0 || info.byte_len % total_rows != 0 {
        bail!(
            "tensor `{name}` byte length {} is not divisible by total_rows {total_rows}",
            info.byte_len
        );
    }
    if row_start > row_end || row_end > total_rows {
        bail!(
            "tensor `{name}` row slice {row_start}..{row_end} out of range for {total_rows} rows"
        );
    }
    let row_bytes = info.byte_len / total_rows;
    let byte_off = row_start
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("row offset overflow for `{name}`"))?;
    let byte_len = (row_end - row_start)
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow!("row byte length overflow for `{name}`"))?;
    store
        .read_slice_bytes(name, byte_off, byte_len)
        .with_context(|| format!("reading row slice {row_start}..{row_end} of `{name}`"))
}

fn load_tensor_row_range(
    device: &Device,
    store: &SafetensorsStore,
    name: &str,
    total_rows: usize,
    row_start: usize,
    row_end: usize,
) -> Result<Buffer> {
    let bytes = read_tensor_row_range_bytes(store, name, total_rows, row_start, row_end)?;
    Ok(device.new_buffer_with_bytes(&bytes)?)
}

fn read_tensor_col_slice_bytes(
    store: &SafetensorsStore,
    name: &str,
    rows: usize,
    total_row_bytes: usize,
    col_byte_start: usize,
    col_byte_len: usize,
) -> Result<Vec<u8>> {
    if !store.contains(name) {
        bail!("missing tensor `{name}`");
    }
    let expected = rows
        .checked_mul(total_row_bytes)
        .ok_or_else(|| anyhow!("byte size overflow for `{name}`"))?;
    let mapped = store
        .map_tensor(name)
        .with_context(|| format!("mapping `{name}`"))?;
    let src = mapped.as_bytes();
    if src.len() != expected {
        bail!(
            "tensor `{name}` byte length {} does not match expected {expected} ({rows} x {total_row_bytes})",
            src.len()
        );
    }
    if col_byte_start
        .checked_add(col_byte_len)
        .map(|end| end > total_row_bytes)
        .unwrap_or(true)
    {
        bail!(
            "tensor `{name}` column byte slice {col_byte_start}..+{col_byte_len} out of bounds for row bytes {total_row_bytes}"
        );
    }
    let out_len = rows
        .checked_mul(col_byte_len)
        .ok_or_else(|| anyhow!("output byte size overflow for `{name}`"))?;
    let mut dst = vec![0u8; out_len];
    for r in 0..rows {
        let s0 = r * total_row_bytes + col_byte_start;
        let d0 = r * col_byte_len;
        dst[d0..d0 + col_byte_len].copy_from_slice(&src[s0..s0 + col_byte_len]);
    }
    Ok(dst)
}

fn load_tensor_col_slice(
    device: &Device,
    store: &SafetensorsStore,
    name: &str,
    rows: usize,
    total_row_bytes: usize,
    col_byte_start: usize,
    col_byte_len: usize,
) -> Result<Buffer> {
    let bytes = read_tensor_col_slice_bytes(
        store,
        name,
        rows,
        total_row_bytes,
        col_byte_start,
        col_byte_len,
    )?;
    if bytes.is_empty() {
        return Ok(device.new_buffer(1)?);
    }
    Ok(device.new_buffer_with_bytes(&bytes)?)
}

fn load_sharded_expert_weights(
    device: &Device,
    store: &SafetensorsStore,
    name: &str,
    total_experts: usize,
    owned_experts: &[usize],
) -> Result<Buffer> {
    if !store.contains(name) {
        bail!("missing tensor `{name}`");
    }
    let info = store
        .tensor_info(name)
        .with_context(|| format!("inspecting `{name}`"))?;
    if total_experts == 0 || info.byte_len % total_experts != 0 {
        bail!(
            "expert tensor `{name}` byte length {} is not divisible by total_experts {total_experts}",
            info.byte_len
        );
    }
    let expert_bytes = info.byte_len / total_experts;
    let total_bytes = owned_experts
        .len()
        .checked_mul(expert_bytes)
        .ok_or_else(|| anyhow!("sharded expert buffer size overflow for `{name}`"))?;
    let mut buf = device.new_buffer(total_bytes.max(1))?;
    let dst = &mut buf.as_bytes_mut()[..total_bytes];
    for (slot, &global_e) in owned_experts.iter().enumerate() {
        let slice = store
            .read_slice_bytes(name, global_e * expert_bytes, expert_bytes)
            .with_context(|| format!("reading expert {global_e} of `{name}`"))?;
        let d0 = slot * expert_bytes;
        dst[d0..d0 + expert_bytes].copy_from_slice(&slice);
    }
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn load_sharded_expert_scales(
    device: &Device,
    store: &SafetensorsStore,
    name: &str,
    total_experts: usize,
    owned_experts: &[usize],
    rows: usize,
    cols: usize,
    want_packed: bool,
) -> Result<(Buffer, bool)> {
    if !store.contains(name) {
        bail!("missing tensor `{name}`");
    }
    let info = store
        .tensor_info(name)
        .with_context(|| format!("inspecting `{name}`"))?;
    let raw_per_expert = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("raw expert scale size overflow"))?;
    let raw_len = total_experts
        .checked_mul(raw_per_expert)
        .ok_or_else(|| anyhow!("scale length overflow"))?;
    let packed_cols = if cols % 8 == 0 { 1 + 3 * cols / 8 } else { 0 };
    let packed_per_expert = rows
        .checked_mul(packed_cols)
        .ok_or_else(|| anyhow!("packed expert scale size overflow"))?;
    let packed_len = total_experts
        .checked_mul(packed_per_expert)
        .ok_or_else(|| anyhow!("packed scale length overflow"))?;

    if info.byte_len == raw_len && (!want_packed || cols % 8 != 0) {
        let total_bytes = owned_experts.len() * raw_per_expert;
        let mut buf = device.new_buffer(total_bytes.max(1))?;
        let dst = &mut buf.as_bytes_mut()[..total_bytes];
        for (slot, &global_e) in owned_experts.iter().enumerate() {
            let chunk = store
                .read_slice_bytes(name, global_e * raw_per_expert, raw_per_expert)
                .with_context(|| format!("reading expert {global_e} scales of `{name}`"))?;
            let d0 = slot * raw_per_expert;
            dst[d0..d0 + raw_per_expert].copy_from_slice(&chunk);
        }
        return Ok((buf, false));
    }
    if info.byte_len == packed_len && packed_cols != 0 {
        let total_bytes = owned_experts.len() * packed_per_expert;
        let mut buf = device.new_buffer(total_bytes.max(1))?;
        let dst = &mut buf.as_bytes_mut()[..total_bytes];
        for (slot, &global_e) in owned_experts.iter().enumerate() {
            let chunk = store
                .read_slice_bytes(name, global_e * packed_per_expert, packed_per_expert)
                .with_context(|| format!("reading packed expert {global_e} scales of `{name}`"))?;
            let d0 = slot * packed_per_expert;
            dst[d0..d0 + packed_per_expert].copy_from_slice(&chunk);
        }
        return Ok((buf, true));
    }
    if info.byte_len == raw_len && want_packed && packed_cols != 0 {
        let total_bytes = owned_experts.len() * packed_per_expert;
        let mut buf = device.new_buffer(total_bytes.max(1))?;
        let dst = &mut buf.as_bytes_mut()[..total_bytes];
        for (slot, &global_e) in owned_experts.iter().enumerate() {
            let chunk = store
                .read_slice_bytes(name, global_e * raw_per_expert, raw_per_expert)
                .with_context(|| format!("reading expert {global_e} scales of `{name}`"))?;
            let packed = pack_e8m0_rows(&chunk, rows, cols)?;
            let d0 = slot * packed_per_expert;
            dst[d0..d0 + packed_per_expert].copy_from_slice(&packed);
        }
        return Ok((buf, true));
    }
    bail!(
        "unexpected scale tensor length {} for `{name}` (raw {raw_len}, packed {packed_len})",
        info.byte_len
    );
}

fn load_expert_scales(
    device: &Device,
    store: &SafetensorsStore,
    name: &str,
    num_experts: usize,
    rows: usize,
    cols: usize,
    want_packed: bool,
) -> Result<(Buffer, bool)> {
    if !store.contains(name) {
        bail!("missing tensor `{name}`");
    }
    let raw = store
        .read_tensor_bytes(name)
        .with_context(|| format!("reading `{name}`"))?;
    let raw_len = num_experts
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or_else(|| anyhow!("scale length overflow"))?;
    let packed_cols = if cols % 8 == 0 { 1 + 3 * cols / 8 } else { 0 };
    let packed_len = num_experts
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(packed_cols))
        .ok_or_else(|| anyhow!("packed scale length overflow"))?;

    if raw.len() == raw_len && (!want_packed || cols % 8 != 0) {
        return Ok((device.new_buffer_with_bytes(&raw)?, false));
    }
    if raw.len() == packed_len && packed_cols != 0 {
        return Ok((device.new_buffer_with_bytes(&raw)?, true));
    }
    if raw.len() == raw_len && want_packed && packed_cols != 0 {
        let mut out = Vec::with_capacity(packed_len);
        for e in 0..num_experts {
            let start = e * rows * cols;
            let chunk = &raw[start..start + rows * cols];
            let packed = pack_e8m0_rows(chunk, rows, cols)?;
            out.extend_from_slice(&packed);
        }
        return Ok((device.new_buffer_with_bytes(&out)?, true));
    }
    bail!(
        "unexpected scale tensor length {} for `{name}` (raw {raw_len}, packed {packed_len})",
        raw.len()
    );
}

pub(crate) fn fill_rope_table(
    cos_buf: &mut Buffer,
    sin_buf: &mut Buffer,
    positions: &[i64],
    compressed: bool,
    cfg: &DeepSeekV41TextConfig,
) -> Result<()> {
    if positions.is_empty() {
        return Ok(());
    }
    let rd = cfg.qk_rope_head_dim;
    let (base, orig) = if compressed {
        (
            cfg.compress_rope_theta,
            cfg.rope_scaling.original_max_position_embeddings,
        )
    } else {
        (cfg.rope_theta, 0)
    };
    let (cos, sin) = compute_yarn_rope_table(
        positions,
        rd,
        base,
        orig,
        cfg.rope_scaling.factor,
        cfg.rope_scaling.beta_fast,
        cfg.rope_scaling.beta_slow,
    );
    let cos_bytes = bytemuck::cast_slice(&cos);
    let sin_bytes = bytemuck::cast_slice(&sin);
    let c = cos_buf.as_bytes_mut();
    let s = sin_buf.as_bytes_mut();
    if cos_bytes.len() > c.len() || sin_bytes.len() > s.len() {
        bail!("RoPE table exceeds scratch buffer capacity");
    }
    c[..cos_bytes.len()].copy_from_slice(cos_bytes);
    s[..sin_bytes.len()].copy_from_slice(sin_bytes);
    Ok(())
}

/// In-place tail memmove of `tail_rows` rows (from offset `drop_rows`) to row
/// 0 using the existing BF16 copy kernel. Dispatches non-overlapping chunks so
/// overlapping source/destination ranges remain race-free.
fn encode_tail_memmove_bf16(
    enc: &mut ComputeEncoder<'_>,
    mla: &MlaDsaKernels,
    buf: &Buffer,
    row_bytes: usize,
    drop_rows: usize,
    tail_rows: usize,
) {
    if drop_rows == 0 || tail_rows == 0 || row_bytes == 0 {
        return;
    }
    let row_elems = row_bytes / 2;
    let chunk_rows = drop_rows.min(tail_rows).max(1);
    let mut done = 0usize;
    while done < tail_rows {
        let n = (tail_rows - done).min(chunk_rows);
        let src_off = (done + drop_rows) * row_bytes;
        let dst_off = done * row_bytes;
        mla.copy_bf16(
            enc,
            buf,
            src_off,
            buf,
            dst_off,
            (n * row_elems) as u32,
        );
        enc.memory_barrier_buffers();
        done += n;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rope_offset(
    enc: &mut ComputeEncoder<'_>,
    pipeline: &ComputePipeline,
    x: &Buffer,
    x_offset: usize,
    cos: &Buffer,
    sin: &Buffer,
    y: &Buffer,
    y_offset: usize,
    t: u32,
    h: u32,
    d: u32,
    rd: u32,
    inverse: bool,
) {
    encode_rope_offset_cos(
        enc,
        pipeline,
        x,
        x_offset,
        cos,
        0,
        sin,
        0,
        y,
        y_offset,
        t,
        h,
        d,
        rd,
        inverse,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rope_offset_cos(
    enc: &mut ComputeEncoder<'_>,
    pipeline: &ComputePipeline,
    x: &Buffer,
    x_offset: usize,
    cos: &Buffer,
    cos_offset: usize,
    sin: &Buffer,
    sin_offset: usize,
    y: &Buffer,
    y_offset: usize,
    t: u32,
    h: u32,
    d: u32,
    rd: u32,
    inverse: bool,
) {
    if t == 0 || h == 0 || d == 0 || rd == 0 {
        return;
    }
    let pairs = (t as usize) * (h as usize) * (d as usize / 2);
    enc.set_pipeline(pipeline);
    enc.set_buffer(0, x, x_offset);
    enc.set_buffer(1, cos, cos_offset);
    enc.set_buffer(2, sin, sin_offset);
    enc.set_buffer(3, y, y_offset);
    set_u32(enc, 4, t);
    set_u32(enc, 5, h);
    set_u32(enc, 6, d);
    set_u32(enc, 7, rd);
    set_u32(enc, 8, u32::from(inverse));
    enc.dispatch_threadgroups((pairs.div_ceil(256), 1, 1), (256, 1, 1));
}

/// Whether the Metal 4 NAX 16-head MLA attention kernels are usable for this
/// layer shape and not disabled via `BF_DISABLE_NAX_MLA=1`.
fn nax_mla_available(kernels: &DeepSeekKernels, h_heads: u32, hd: u32) -> bool {
    kernels.has_nax()
        && h_heads % 16 == 0
        && hd == 512
        && !nax_mla_disabled()
}

/// Dispatch a BF16 linear projection to the NAX prefill kernel when supported
/// (`T > 16`, `N % 32 == 0`, `K % 16 == 0`), falling back to `bf16_linear_bf16`.
#[allow(clippy::too_many_arguments)]
fn encode_bf16_linear(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    mla: &MlaDsaKernels,
    x: &Buffer,
    w: &Buffer,
    y: &Buffer,
    t: u32,
    n: u32,
    k: u32,
) {
    if t > 16
        && n % 32 == 0
        && k % 16 == 0
        && kernels.bf16_linear_nax_prefill(enc, x, w, y, t, n, k)
    {
        return;
    }
    mla.bf16_linear_bf16(enc, x, w, y, t, n, k);
}

#[allow(clippy::too_many_arguments)]
fn encode_gate_topk_single_row_offset(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    scores: &Buffer,
    bias: &Buffer,
    bias_vl: Option<&Buffer>,
    image_mask: Option<&Buffer>,
    out_idx: &Buffer,
    out_w: &Buffer,
    row: usize,
    e: u32,
    topk: u32,
    route_scale: f32,
) {
    if e == 0 || topk == 0 {
        return;
    }
    let scores_off = row * (e as usize) * std::mem::size_of::<f32>();
    let idx_off = row * (topk as usize) * std::mem::size_of::<u32>();
    let w_off = row * (topk as usize) * std::mem::size_of::<f32>();
    if let (Some(b_vl), Some(mask)) = (bias_vl, image_mask) {
        enc.set_pipeline(&kernels.gate_topk_from_scores_ssp_masked);
        enc.set_buffer(0, scores, scores_off);
        enc.set_buffer(1, bias, 0);
        enc.set_buffer(2, b_vl, 0);
        enc.set_buffer(3, mask, row);
        enc.set_buffer(4, out_idx, idx_off);
        enc.set_buffer(5, out_w, w_off);
        set_u32(enc, 6, 1);
        set_u32(enc, 7, e);
        set_u32(enc, 8, topk);
        set_f32(enc, 9, route_scale);
        enc.dispatch_threadgroups((1, 1, 1), (32, 1, 1));
    } else {
        enc.set_pipeline(&kernels.gate_topk_from_scores_ssp);
        enc.set_buffer(0, scores, scores_off);
        enc.set_buffer(1, bias, 0);
        enc.set_buffer(2, out_idx, idx_off);
        enc.set_buffer(3, out_w, w_off);
        set_u32(enc, 4, 1);
        set_u32(enc, 5, e);
        set_u32(enc, 6, topk);
        set_f32(enc, 7, route_scale);
        enc.dispatch_threadgroups((1, 1, 1), (32, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_local_attn_offset(
    enc: &mut ComputeEncoder<'_>,
    pipeline: &ComputePipeline,
    q: &Buffer,
    q_offset: usize,
    kv: &Buffer,
    kv_offset: usize,
    sink: &Buffer,
    out: &Buffer,
    out_offset: usize,
    t: u32,
    h: u32,
    d: u32,
    kv_len: u32,
    window_size: u32,
    q_start_pos: i32,
    scale: f32,
) {
    if t == 0 || h == 0 || d == 0 {
        return;
    }
    enc.set_pipeline(pipeline);
    enc.set_buffer(0, q, q_offset);
    enc.set_buffer(1, kv, kv_offset);
    enc.set_buffer(2, sink, 0);
    enc.set_buffer(3, out, out_offset);
    set_u32(enc, 4, t);
    set_u32(enc, 5, h);
    set_u32(enc, 6, d);
    set_u32(enc, 7, kv_len);
    set_u32(enc, 8, window_size);
    set_i32(enc, 9, q_start_pos);
    set_f32(enc, 10, scale);
    enc.dispatch_threadgroups((h as usize, t as usize, 1), (256, 1, 1));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_head_offset(
    enc: &mut ComputeEncoder<'_>,
    pipeline: &ComputePipeline,
    x: &Buffer,
    x_offset: usize,
    w: &Buffer,
    y: &Buffer,
    y_offset: usize,
    t: u32,
    n: u32,
    k: u32,
) {
    if t == 0 || n == 0 || k == 0 {
        return;
    }
    enc.set_pipeline(pipeline);
    enc.set_buffer(0, x, x_offset);
    enc.set_buffer(1, w, 0);
    enc.set_buffer(2, y, y_offset);
    set_u32(enc, 3, t);
    set_u32(enc, 4, n);
    set_u32(enc, 5, k);
    enc.dispatch_threadgroups(
        ((n as usize).div_ceil(8), (t as usize).div_ceil(8), 1),
        (256, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_gate_up(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    x: &Buffer,
    w1: &Buffer,
    s1: &Buffer,
    w3: &Buffer,
    s3: &Buffer,
    token_idx: &Buffer,
    expert_idx: &Buffer,
    gate_w: &Buffer,
    y: &Buffer,
    t: u32,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
    swiglu_limit: f32,
    packed_scales: bool,
) {
    if packed_scales {
        kernels.mxfp4_expert_gate_up_swiglu_ps3(
            enc, x, w1, s1, w3, s3, token_idx, expert_idx, gate_w, y, t, n, k,
            e, r, swiglu_limit,
        );
    } else {
        kernels.mxfp4_expert_gate_up_swiglu(
            enc, x, w1, s1, w3, s3, token_idx, expert_idx, gate_w, y, t, n, k,
            e, r, swiglu_limit,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_down(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    h_in: &Buffer,
    w2: &Buffer,
    s2: &Buffer,
    expert_idx: &Buffer,
    y: &Buffer,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
    packed_scales: bool,
) {
    if packed_scales {
        kernels.mxfp4_expert_down_weighted_ps3(
            enc, h_in, w2, s2, expert_idx, y, n, k, e, r,
        );
    } else {
        kernels.mxfp4_expert_down_weighted(
            enc, h_in, w2, s2, expert_idx, y, n, k, e, r,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_gate_up_grouped(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    x: &Buffer,
    w1: &Buffer,
    s1: &Buffer,
    w3: &Buffer,
    s3: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_tokens: &Buffer,
    grp_routes: &Buffer,
    gate_w: &Buffer,
    y: &Buffer,
    t: u32,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
    swiglu_limit: f32,
    packed_scales: bool,
) {
    if packed_scales {
        kernels.mxfp4_expert_gate_up_swiglu_grouped_ps3(
            enc, x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens,
            grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        );
    } else {
        kernels.mxfp4_expert_gate_up_swiglu_grouped(
            enc, x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens,
            grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_down_grouped(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    h_in: &Buffer,
    w2: &Buffer,
    s2: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_routes: &Buffer,
    y: &Buffer,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
    packed_scales: bool,
) {
    if packed_scales {
        kernels.mxfp4_expert_down_weighted_grouped_ps3(
            enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y, n, k, e,
            r,
        );
    } else {
        kernels.mxfp4_expert_down_weighted_grouped(
            enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y, n, k, e,
            r,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_gate_up_grouped32(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    x: &Buffer,
    w1: &Buffer,
    s1: &Buffer,
    w3: &Buffer,
    s3: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_tokens: &Buffer,
    grp_routes: &Buffer,
    gate_w: &Buffer,
    y: &Buffer,
    t: u32,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
    swiglu_limit: f32,
    packed_scales: bool,
) -> bool {
    if packed_scales {
        kernels.mxfp4_expert_gate_up_swiglu_grouped32_ps3(
            enc, x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens,
            grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        )
    } else {
        kernels.mxfp4_expert_gate_up_swiglu_grouped32(
            enc, x, w1, s1, w3, s3, grp_expert, grp_count, grp_tokens,
            grp_routes, gate_w, y, t, n, k, e, r, swiglu_limit,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_down_grouped32(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    h_in: &Buffer,
    w2: &Buffer,
    s2: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_routes: &Buffer,
    y: &Buffer,
    n: u32,
    k: u32,
    e: u32,
    r: u32,
    packed_scales: bool,
) -> bool {
    if packed_scales {
        kernels.mxfp4_expert_down_weighted_grouped32_ps3(
            enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y, n, k, e,
            r,
        )
    } else {
        kernels.mxfp4_expert_down_weighted_grouped32(
            enc, h_in, w2, s2, grp_expert, grp_count, grp_routes, y, n, k, e,
            r,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_gate_up_grouped_indirect(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    x: &Buffer,
    w1: &Buffer,
    s1: &Buffer,
    w3: &Buffer,
    s3: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_tokens: &Buffer,
    grp_routes: &Buffer,
    gate_w: &Buffer,
    y: &Buffer,
    indirect_args: &Buffer,
    t: u32,
    n: u32,
    k: u32,
    e: u32,
    max_groups: u32,
    swiglu_limit: f32,
    packed_scales: bool,
) {
    kernels.mxfp4_expert_gate_up_swiglu_grouped_indirect(
        enc,
        x,
        w1,
        s1,
        w3,
        s3,
        grp_expert,
        grp_count,
        grp_tokens,
        grp_routes,
        gate_w,
        y,
        indirect_args,
        0,
        t,
        n,
        k,
        e,
        max_groups,
        swiglu_limit,
        packed_scales,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_down_grouped_indirect(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    h_in: &Buffer,
    w2: &Buffer,
    s2: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_routes: &Buffer,
    y: &Buffer,
    indirect_args: &Buffer,
    n: u32,
    k: u32,
    e: u32,
    max_groups: u32,
    packed_scales: bool,
) {
    kernels.mxfp4_expert_down_weighted_grouped_indirect(
        enc,
        h_in,
        w2,
        s2,
        grp_expert,
        grp_count,
        grp_routes,
        y,
        indirect_args,
        0,
        n,
        k,
        e,
        max_groups,
        packed_scales,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_gate_up_grouped32_indirect(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    x: &Buffer,
    w1: &Buffer,
    s1: &Buffer,
    w3: &Buffer,
    s3: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_tokens: &Buffer,
    grp_routes: &Buffer,
    gate_w: &Buffer,
    y: &Buffer,
    indirect_args: &Buffer,
    t: u32,
    n: u32,
    k: u32,
    e: u32,
    max_groups: u32,
    swiglu_limit: f32,
    packed_scales: bool,
) -> bool {
    kernels.mxfp4_expert_gate_up_swiglu_grouped32_indirect(
        enc,
        x,
        w1,
        s1,
        w3,
        s3,
        grp_expert,
        grp_count,
        grp_tokens,
        grp_routes,
        gate_w,
        y,
        indirect_args,
        0,
        t,
        n,
        k,
        e,
        max_groups,
        swiglu_limit,
        packed_scales,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_expert_down_grouped32_indirect(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    h_in: &Buffer,
    w2: &Buffer,
    s2: &Buffer,
    grp_expert: &Buffer,
    grp_count: &Buffer,
    grp_routes: &Buffer,
    y: &Buffer,
    indirect_args: &Buffer,
    n: u32,
    k: u32,
    e: u32,
    max_groups: u32,
    packed_scales: bool,
) -> bool {
    kernels.mxfp4_expert_down_weighted_grouped32_indirect(
        enc,
        h_in,
        w2,
        s2,
        grp_expert,
        grp_count,
        grp_routes,
        y,
        indirect_args,
        0,
        n,
        k,
        e,
        max_groups,
        packed_scales,
    )
}

fn set_u32(enc: &mut ComputeEncoder<'_>, index: u32, value: u32) {
    enc.set_bytes(index, bytemuck::bytes_of(&value));
}

fn set_i32(enc: &mut ComputeEncoder<'_>, index: u32, value: i32) {
    enc.set_bytes(index, bytemuck::bytes_of(&value));
}

fn set_f32(enc: &mut ComputeEncoder<'_>, index: u32, value: f32) {
    enc.set_bytes(index, bytemuck::bytes_of(&value));
}

// Keep `bf16` and `HashMap` referenced for downstream helper code without warnings.
#[allow(dead_code)]
fn _unused_type_anchors(_: Option<bf16>, _: Option<HashMap<u32, u32>>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use bf_weights::DeepSeekV41TextConfig;

    fn cfg() -> DeepSeekV41TextConfig {
        let mut c = DeepSeekV41TextConfig::default();
        c.compress_ratios = vec![0, 0]
            .into_iter()
            .chain(std::iter::repeat_n(2, 18))
            .chain(std::iter::repeat_n(1, 20))
            .collect();
        c.kv_source_layer_ids = vec![2, 8, 14, 20];
        c.index_source_layer_ids = vec![2, 8, 14, 20, 24, 28, 32, 36];
        c.engram_layer_ids = vec![1, 14];
        c
    }

    #[test]
    fn max_group_r_covers_sixteen_row_verify_routes() {
        // 2x concurrent verify can reach T = 16 rows with topk = 6 (96 routes).
        assert_eq!(MAX_GROUP_R, 96);
        assert!(MAX_GROUP_R >= 16 * 6);
        // grp_tokens / grp_routes keep the 8-route stride per group.
        assert_eq!(MAX_GROUP_R * 8 * 4, 3072);
    }

    #[test]
    fn dedup_expert_ids_preserves_first_occurrence_order() {
        assert_eq!(dedup_expert_ids(&[]), Vec::<u16>::new());
        assert_eq!(
            dedup_expert_ids(&[5, 3, 5, 383, 3, 383, 0, 7, 7]),
            vec![5u16, 3, 383, 0, 7]
        );
        // Out-of-range ids above 384 use the linear-scan fallback safely.
        assert_eq!(
            dedup_expert_ids(&[400, 5, 400, 5, 65535]),
            vec![400u16, 5, 65535]
        );
    }

    #[test]
    fn decode_miss_multibank_capacity_guard_covers_decode_batches_and_falls_back() {
        // Largest decode batch: T = 32 rows * topk 16 = 512 routes / groups.
        assert_eq!(DECODE_MISS_BANK_MAX_ROUTES, 512);
        assert_eq!(32 * 16, DECODE_MISS_BANK_MAX_ROUTES);
        // Stride-8 route arrays hold 8 u32 entries per group.
        assert_eq!(DECODE_MISS_BANK_MAX_ROUTES * 8 * 4, 16_384);

        assert!(can_use_multibank_miss_pipeline(1, DECODE_MISS_BANK_MAX_ROUTES));
        assert!(can_use_multibank_miss_pipeline(96, DECODE_MISS_BANK_MAX_ROUTES));
        assert!(can_use_multibank_miss_pipeline(
            DECODE_MISS_BANK_MAX_ROUTES,
            DECODE_MISS_BANK_MAX_ROUTES
        ));
        // Oversized batches use the legacy single-bank blocking fallback.
        assert!(!can_use_multibank_miss_pipeline(
            DECODE_MISS_BANK_MAX_ROUTES + 1,
            DECODE_MISS_BANK_MAX_ROUTES
        ));
        assert!(!can_use_multibank_miss_pipeline(1024, 512));
        assert!(!can_use_multibank_miss_pipeline(8, 4));
        assert!(can_use_multibank_miss_pipeline(4, 4));
    }

    #[test]
    fn expert_membership_handles_inline_and_large_ids() {
        let mut membership = ExpertMembership::new();
        membership.insert(0);
        membership.insert(7);
        membership.insert(511);
        membership.insert(7);
        // Small ids stay entirely in the stack table (no heap allocation).
        assert!(membership.large.is_none());
        assert!(membership.contains(0));
        assert!(membership.contains(7));
        assert!(membership.contains(511));
        assert!(!membership.contains(1));
        assert!(!membership.contains(510));
        assert!(!membership.contains(512));

        membership.insert(512);
        membership.insert(u16::MAX);
        assert!(membership.large.is_some());
        assert!(membership.contains(512));
        assert!(membership.contains(u16::MAX));
        assert!(!membership.contains(513));
        assert!(!membership.contains(65_534));
        assert!(membership.contains(7));
    }

    #[test]
    fn indexer_tile_rows_tiles_long_contexts_and_keeps_small_contexts_single_shot() {
        let rows = 2048usize;
        let capacity_for = |max_comp: usize| -> usize {
            rows.saturating_mul(max_comp)
                .min(MAX_IDX_SCORE_FLOATS)
                .max(max_comp)
                .max(1)
        };

        // 16K context fits in one tile (capacity = 2048 * 16384 < 64M).
        let cap_16k = capacity_for(16_384);
        assert_eq!(cap_16k, rows * 16_384);
        assert_eq!(indexer_tile_rows(rows, 16_384, cap_16k), rows);

        // 524K context tiles at 128 rows per tile.
        let cap_524k = capacity_for(524_288);
        assert_eq!(cap_524k, MAX_IDX_SCORE_FLOATS);
        assert_eq!(indexer_tile_rows(rows, 524_288, cap_524k), 128);

        // 1M context tiles at 64 rows per tile.
        let cap_1m = capacity_for(1_048_576);
        assert_eq!(cap_1m, MAX_IDX_SCORE_FLOATS);
        assert_eq!(indexer_tile_rows(rows, 1_048_576, cap_1m), 64);

        // Edge cases: zero rows, zero score width, and tiny chunks.
        assert_eq!(indexer_tile_rows(0, 1024, 64), 0);
        assert_eq!(indexer_tile_rows(8, 0, 64), 8);
        assert_eq!(indexer_tile_rows(4, 1024, 64), 1);
        assert_eq!(indexer_tile_rows(100, 128, 256), 2);
    }

    #[test]
    fn short_context_indexer_skip_predicate_only_triggers_within_topk() {
        for topk in [0usize, 1, 128, 512, 2048] {
            for m in 0..=topk {
                assert!(
                    should_skip_indexer_scoring(m, topk),
                    "m={m} topk={topk}"
                );
            }
            assert!(
                !should_skip_indexer_scoring(topk + 1, topk),
                "topk={topk}"
            );
            assert!(!should_skip_indexer_scoring(usize::MAX, topk));
        }
        assert!(should_skip_indexer_scoring(0, 512));
        assert!(should_skip_indexer_scoring(512, 512));
        assert!(!should_skip_indexer_scoring(513, 512));

        // Skipping short-context score GEMMs must never skip populating
        // `cache.index_k` for newly compressed keys.
        assert!(should_skip_indexer_scoring(128, 512));
        assert!(index_k_cache_population_needed(true, 128, false));
        assert!(index_k_cache_population_needed(true, 0, true));
        assert!(!index_k_cache_population_needed(false, 128, false));
        assert!(!index_k_cache_population_needed(true, 0, false));
    }

    #[test]
    fn pruned_indexer_tiles_8192_rows_under_64m_score_cap() {
        let t = 8192usize;
        let width = 16_384usize;
        let cap = 67_108_864usize;
        assert_eq!(cap, MAX_IDX_SCORE_FLOATS);
        let tile = indexer_tile_rows(t, width, cap);
        assert_eq!(tile, 4096);
        assert!(tile * width <= cap);
        assert_eq!(t.div_ceil(tile), 2);
    }

    #[test]
    fn tree_candidate_layout_keeps_trailing_tree_columns_contiguous() {
        // Aligned prefix with T <= block_size: one forced tree block, same
        // width and prefix budget as linear decode.
        let cols = tree_candidate_source_cols(22_007, 22_000, 8, 2048).unwrap();
        assert_eq!(cols, 2048);
        let layout =
            tree_candidate_layout(22_007, 22_000, 7, 8, cols).unwrap();
        assert_eq!(layout.width, 2048 * 8);
        assert_eq!(layout.tree_key_start, (2048 - 1) * 8);
        assert_eq!(layout.tree_key_count, 7);
        assert!(
            layout.tree_key_start + layout.tree_key_count <= layout.width
        );

        // Small context selects every block; the compact layout is the
        // identity mapping and tree columns start at `prefix_comp_len`.
        let cols = tree_candidate_source_cols(31, 15, 8, 2048).unwrap();
        assert_eq!(cols, 4);
        let layout = tree_candidate_layout(31, 15, 16, 8, cols).unwrap();
        assert_eq!(layout.width, 32);
        assert_eq!(layout.tree_key_start, 15);
        assert_eq!(layout.tree_key_count, 16);

        // Unaligned large-context prefix spanning three tree blocks adds two
        // slots so the prefix-block budget remains 2047 blocks.
        let cols =
            tree_candidate_source_cols(22_023, 22_007, 8, 2048).unwrap();
        assert_eq!(cols, 2048 - 1 + 3);
        let layout =
            tree_candidate_layout(22_023, 22_007, 16, 8, cols).unwrap();
        assert_eq!(layout.tree_key_start, (2048 - 1) * 8 + 7);
        assert_eq!(layout.tree_key_count, 16);
        assert!(
            layout.tree_key_start + layout.tree_key_count <= layout.width
        );
    }

    #[test]
    fn partition_resident_first_waves_handles_single_and_multi_wave() {
        // Empty input and zero capacity produce no waves.
        assert!(partition_resident_first_waves(&[], |_| false, 8).is_empty());
        assert!(partition_resident_first_waves(&[1, 2], |_| true, 0).is_empty());

        // Everything fits in capacity: exactly one wave, no extra GPU wave.
        let unique: Vec<u16> = vec![1, 2, 3, 4, 5];
        let waves = partition_resident_first_waves(&unique, |e| e == 2, 8);
        assert_eq!(waves, vec![unique.clone()]);

        // All resident within capacity: one wave.
        let waves = partition_resident_first_waves(&unique, |_| true, 8);
        assert_eq!(waves, vec![unique.clone()]);

        // Mixed resident/cold with overflow: resident-first wave then chunks.
        let unique: Vec<u16> = (0..15u16).collect();
        let resident = [1u16, 5, 9];
        let waves = partition_resident_first_waves(
            &unique,
            |e| resident.contains(&e),
            4,
        );
        assert_eq!(waves.len(), 4);
        assert_eq!(waves[0], resident.to_vec());
        assert!(waves[0].len() <= 4);
        for w in &waves[1..] {
            assert!(!w.is_empty() && w.len() <= 4);
            for &e in w {
                assert!(!resident.contains(&e));
            }
        }
        let cold_count: usize = waves[1..].iter().map(|w| w.len()).sum();
        assert_eq!(cold_count, 12);
        // Union equals `unique` with zero duplicates.
        let mut all: Vec<u16> = waves.iter().flatten().copied().collect();
        all.sort_unstable();
        let mut expected = unique.clone();
        expected.sort_unstable();
        assert_eq!(all, expected);

        // None resident: waves of at most `capacity`.
        let waves = partition_resident_first_waves(&unique, |_| false, 4);
        assert_eq!(waves.len(), 4);
        assert!(waves.iter().all(|w| w.len() <= 4));
        assert_eq!(waves.iter().map(|w| w.len()).sum::<usize>(), 15);
    }

    #[test]
    fn pack_routes_into_groups_preserves_every_route_and_caps_at_8() {
        let mut routes: Vec<(u32, u32, u32)> = Vec::new();
        // 19 routes for slot 5, 5 for slot 2, 1 for slot 9 = 25 routes.
        for r in 0..19u32 {
            routes.push((r / 3, r, 5));
        }
        for r in 19..24u32 {
            routes.push((r / 3, r, 2));
        }
        routes.push((8, 24, 9));
        assert_eq!(routes.len(), 25);

        let (num_groups, ge, gc, gt, gr) = pack_routes_into_groups(&routes);
        assert_eq!(num_groups, ge.len());
        assert_eq!(ge.len(), gc.len());
        assert_eq!(gt.len(), num_groups * 8);
        assert_eq!(gr.len(), num_groups * 8);
        // slot 5 -> 8,8,3; slot 2 -> 5; slot 9 -> 1.
        assert_eq!(num_groups, 5);
        let slot5_counts: Vec<u32> = ge
            .iter()
            .zip(&gc)
            .filter(|(slot, _)| **slot == 5)
            .map(|(_, c)| *c)
            .collect();
        assert_eq!(slot5_counts, vec![8, 8, 3]);
        assert_eq!(gc.iter().copied().sum::<u32>(), 25);

        let mut reconstructed: Vec<(u32, u32, u32)> = Vec::new();
        for g in 0..num_groups {
            let m = gc[g] as usize;
            assert!((1..=8).contains(&m));
            let slot = ge[g];
            for q in 0..m {
                reconstructed.push((gt[g * 8 + q], gr[g * 8 + q], slot));
            }
            // Unused slots in the 8-wide group are zero-padded.
            for q in m..8 {
                assert_eq!(gt[g * 8 + q], 0);
                assert_eq!(gr[g * 8 + q], 0);
            }
        }
        assert_eq!(reconstructed.len(), routes.len());
        let mut a = reconstructed;
        let mut b = routes;
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);

        let (n, _, _, _, _) = pack_routes_into_groups(&[]);
        assert_eq!(n, 0);
    }

    #[test]
    fn pack_routes_into_groups32_preserves_every_route_and_caps_at_32() {
        let mut routes: Vec<(u32, u32, u32)> = Vec::new();
        // 70 routes for slot 5, 5 for slot 2, 1 for slot 9 = 76 routes.
        for r in 0..70u32 {
            routes.push((r / 3, r, 5));
        }
        for r in 70..75u32 {
            routes.push((r / 3, r, 2));
        }
        routes.push((25, 75, 9));
        assert_eq!(routes.len(), 76);

        let (num_groups, ge, gc, gt, gr) = pack_routes_into_groups32(&routes);
        assert_eq!(num_groups, ge.len());
        assert_eq!(ge.len(), gc.len());
        assert_eq!(gt.len(), num_groups * 32);
        assert_eq!(gr.len(), num_groups * 32);
        // slot 5 -> 32, 32, 6; slot 2 -> 5; slot 9 -> 1.
        assert_eq!(num_groups, 5);
        let slot5_counts: Vec<u32> = ge
            .iter()
            .zip(&gc)
            .filter(|(slot, _)| **slot == 5)
            .map(|(_, c)| *c)
            .collect();
        assert_eq!(slot5_counts, vec![32, 32, 6]);
        assert_eq!(gc.iter().copied().sum::<u32>(), 76);

        let mut reconstructed: Vec<(u32, u32, u32)> = Vec::new();
        for g in 0..num_groups {
            let m = gc[g] as usize;
            assert!((1..=32).contains(&m));
            let slot = ge[g];
            for q in 0..m {
                reconstructed.push((gt[g * 32 + q], gr[g * 32 + q], slot));
            }
            // Unused slots in the 32-wide group are zero-padded.
            for q in m..32 {
                assert_eq!(gt[g * 32 + q], 0);
                assert_eq!(gr[g * 32 + q], 0);
            }
        }
        assert_eq!(reconstructed.len(), routes.len());
        let mut a = reconstructed;
        let mut b = routes;
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);

        let (n, _, _, _, _) = pack_routes_into_groups32(&[]);
        assert_eq!(n, 0);
    }

    #[test]
    fn default_engram_cache_rows_matches_hot_cache_target() {
        assert_eq!(DEFAULT_ENGRAM_CACHE_ROWS, 1_048_576);
    }

    #[test]
    fn tensor_name_builders_match_layout() {
        assert_eq!(layer_prefix(14), "language_model.layers.14");
        assert_eq!(dspark_prefix(2), "language_model.mtp.2");
        assert_eq!(
            layer_tensor_name(3, "attn.wq_a.weight"),
            "language_model.layers.3.attn.wq_a.weight"
        );
        assert_eq!(
            DeepSeekLayerWeights::tensor_name(0, "ffn.experts.w1.scales"),
            "language_model.layers.0.ffn.experts.w1.scales"
        );
    }

    #[test]
    fn kv_layout_matches_source_layers_and_ratios() {
        assert_eq!(packed_index_k_row_bytes(128), 68);
        assert_eq!(packed_index_k_row_bytes(32), 17);
        let c = cfg();
        let l0 = LayerKvCache::layout_for(&c, 0, 8192);
        assert_eq!(l0.ratio, 0);
        assert_eq!(l0.attn_ratio, 0);
        assert!(!l0.is_kv_source && !l0.is_index_source);
        assert_eq!(l0.max_comp, 0);

        let l2 = LayerKvCache::layout_for(&c, 2, 8192);
        assert_eq!(l2.ratio, 2);
        assert_eq!(l2.attn_ratio, 2);
        assert!(l2.is_kv_source && l2.is_index_source);
        assert_eq!(l2.max_comp, 8192 / 2 + 1);
        assert!(l2.index_k_fp4);

        let l20 = LayerKvCache::layout_for(&c, 20, 8192);
        assert_eq!(l20.ratio, 1);
        assert_eq!(l20.max_comp, 8193);

        let l24 = LayerKvCache::layout_for(&c, 24, 8192);
        assert_eq!(l24.ratio, 0);
        assert_eq!(l24.attn_ratio, 1);
        assert!(!l24.is_kv_source && l24.is_index_source);
        assert_eq!(l24.max_comp, 0);
    }

    #[test]
    fn shared_state_reset_clears_forward_links() {
        let mut state = SharedLayerState::new();
        assert!(state.kv.is_none() && state.index_k.is_none() && state.idx.is_none());
        state.comp_len = 10;
        state.index_len = 12;
        state.reset();
        assert_eq!(state.comp_len, 0);
        assert_eq!(state.index_len, 0);
        assert!(state.kv.is_none() && state.index_k.is_none() && state.idx.is_none());
    }

    #[test]
    fn cache_advance_host_tracks_window_and_compression() {
        // Pure host bookkeeping test without a Metal device.
        let c = cfg();
        let mut layout = LayerKvCache::layout_for(&c, 2, 1024);
        layout.ratio = 2;
        assert_eq!(layout.ratio, 2);
        // Simulate metadata updates directly.
        let mut offset = 0usize;
        let mut local_len = 0usize;
        let mut comp_len = 0usize;
        let mut pending = 0usize;
        for t in [1usize, 1, 3, 128] {
            offset += t;
            local_len = offset.min(layout.window_size);
            let total = pending + t;
            let n_new = total / 2;
            pending = total % 2;
            comp_len += n_new;
        }
        assert_eq!(offset, 133);
        assert_eq!(local_len, 128);
        assert_eq!(comp_len, 66);
        assert_eq!(pending, 1);
    }

    #[test]
    fn engram_offloaded_table_pread_and_row_cache_work() {
        use serde_json::json;
        use std::io::Write;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bf_models_engram_offload_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 12usize;
        let mut w_data = vec![0u8; num_rows * ENGRAM_WEIGHT_BYTES];
        let mut s_data = vec![0u8; num_rows * ENGRAM_SCALE_BYTES];
        for r in 0..num_rows {
            for i in 0..ENGRAM_WEIGHT_BYTES {
                w_data[r * ENGRAM_WEIGHT_BYTES + i] = ((r * 37 + i) & 0xFF) as u8;
            }
            for i in 0..ENGRAM_SCALE_BYTES {
                s_data[r * ENGRAM_SCALE_BYTES + i] = ((r * 13 + i + 0x80) & 0xFF) as u8;
            }
        }

        let shard_path = dir.join("model.safetensors");
        let w_end = w_data.len();
        let s_end = w_end + s_data.len();
        let header = json!({
            "language_model.layers.1.engram.embed.weight": {
                "dtype": "F8_E4M3",
                "shape": [num_rows, ENGRAM_WEIGHT_BYTES],
                "data_offsets": [0, w_end]
            },
            "language_model.layers.1.engram.embed.scales": {
                "dtype": "F8_E8M0",
                "shape": [num_rows, ENGRAM_SCALE_BYTES],
                "data_offsets": [w_end, s_end]
            }
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(&shard_path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&header_bytes).unwrap();
        f.write_all(&w_data).unwrap();
        f.write_all(&s_data).unwrap();
        f.flush().unwrap();

        let store = SafetensorsStore::open_dir(&dir).unwrap();
        let (table, rows) = EngramTableSource::from_store(
            &store,
            "language_model.layers.1.engram.embed.weight",
            "language_model.layers.1.engram.embed.scales",
            8,
        )
        .unwrap();
        assert_eq!(rows, num_rows);

        let expected_row = |row: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(ENGRAM_ROW_BYTES);
            out.extend_from_slice(
                &w_data[row * ENGRAM_WEIGHT_BYTES..(row + 1) * ENGRAM_WEIGHT_BYTES],
            );
            out.extend_from_slice(
                &s_data[row * ENGRAM_SCALE_BYTES..(row + 1) * ENGRAM_SCALE_BYTES],
            );
            out
        };

        // Cold read (including wrap-around row_id 14 -> row 2)
        let mut dst = vec![0u8; 3 * ENGRAM_ROW_BYTES];
        table.fill_rows(rows, &[0, 5, 14], &mut dst).unwrap();
        assert_eq!(&dst[0..ENGRAM_ROW_BYTES], expected_row(0).as_slice());
        assert_eq!(
            &dst[ENGRAM_ROW_BYTES..2 * ENGRAM_ROW_BYTES],
            expected_row(5).as_slice()
        );
        assert_eq!(
            &dst[2 * ENGRAM_ROW_BYTES..3 * ENGRAM_ROW_BYTES],
            expected_row(2).as_slice()
        );
        let stats1 = table.cache_stats().unwrap();
        assert_eq!(stats1.misses, 3);
        assert_eq!(stats1.hits, 0);

        // Warm read of same rows hits cache with zero extra misses
        let mut dst2 = vec![0u8; 3 * ENGRAM_ROW_BYTES];
        table.fill_rows(rows, &[0, 5, 2], &mut dst2).unwrap();
        assert_eq!(dst, dst2);
        let stats2 = table.cache_stats().unwrap();
        assert_eq!(stats2.misses, 3);
        assert_eq!(stats2.hits, 3);

        // Buffer too small returns an error
        let mut small = vec![0u8; ENGRAM_ROW_BYTES - 1];
        assert!(table.fill_rows(rows, &[0], &mut small).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_offloaded_madvise_vs_pread_exact_byte_parity() {
        use serde_json::json;
        use std::io::Write;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static ENV_LOCK: Mutex<()> = Mutex::new(());
        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

        struct EnvRestore {
            key: &'static str,
            prev: Option<String>,
        }
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                // SAFETY: guarded by `ENV_LOCK` for the duration of the test.
                unsafe {
                    match &self.prev {
                        Some(v) => std::env::set_var(self.key, v),
                        None => std::env::remove_var(self.key),
                    }
                }
            }
        }

        let _env_guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = EnvRestore {
            key: "BF_ENGRAM_MADVISE",
            prev: std::env::var("BF_ENGRAM_MADVISE").ok(),
        };
        // SAFETY: guarded by `ENV_LOCK`.
        unsafe {
            std::env::remove_var("BF_ENGRAM_MADVISE");
        }

        let dir = std::env::temp_dir().join(format!(
            "bf_models_engram_madvise_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 96usize;
        assert!(num_rows > ENGRAM_MADVISE_MAX_ROWS);
        let mut w_data = vec![0u8; num_rows * ENGRAM_WEIGHT_BYTES];
        let mut s_data = vec![0u8; num_rows * ENGRAM_SCALE_BYTES];
        for r in 0..num_rows {
            for i in 0..ENGRAM_WEIGHT_BYTES {
                w_data[r * ENGRAM_WEIGHT_BYTES + i] =
                    ((r.wrapping_mul(53).wrapping_add(i.wrapping_mul(11))) & 0xFF) as u8;
            }
            for i in 0..ENGRAM_SCALE_BYTES {
                s_data[r * ENGRAM_SCALE_BYTES + i] =
                    ((r.wrapping_mul(17).wrapping_add(i).wrapping_add(0x40)) & 0xFF) as u8;
            }
        }

        // Put weights and scales in separate shard files (matching production layout).
        let w_shard = dir.join("model-00001-of-00002.safetensors");
        let s_shard = dir.join("model-00002-of-00002.safetensors");
        let write_shard = |path: &Path, tensor_name: &str, dtype: &str, shape: [usize; 2], data: &[u8]| {
            let header = json!({
                tensor_name: {
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [0, data.len()]
                }
            });
            let header_bytes = serde_json::to_vec(&header).unwrap();
            let mut f = File::create(path).unwrap();
            f.write_all(&(header_bytes.len() as u64).to_le_bytes())
                .unwrap();
            f.write_all(&header_bytes).unwrap();
            f.write_all(data).unwrap();
            f.flush().unwrap();
        };
        write_shard(
            &w_shard,
            "language_model.layers.1.engram.embed.weight",
            "F8_E4M3",
            [num_rows, ENGRAM_WEIGHT_BYTES],
            &w_data,
        );
        write_shard(
            &s_shard,
            "language_model.layers.1.engram.embed.scales",
            "F8_E8M0",
            [num_rows, ENGRAM_SCALE_BYTES],
            &s_data,
        );
        let index = json!({
            "weight_map": {
                "language_model.layers.1.engram.embed.weight": "model-00001-of-00002.safetensors",
                "language_model.layers.1.engram.embed.scales": "model-00002-of-00002.safetensors"
            }
        });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let expected_row = |row: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(ENGRAM_ROW_BYTES);
            out.extend_from_slice(
                &w_data[row * ENGRAM_WEIGHT_BYTES..(row + 1) * ENGRAM_WEIGHT_BYTES],
            );
            out.extend_from_slice(
                &s_data[row * ENGRAM_SCALE_BYTES..(row + 1) * ENGRAM_SCALE_BYTES],
            );
            out
        };

        let store = SafetensorsStore::open_dir(&dir).unwrap();
        let (table_madvise, rows) = EngramTableSource::from_store(
            &store,
            "language_model.layers.1.engram.embed.weight",
            "language_model.layers.1.engram.embed.scales",
            0, // zero cache capacity forces every read through the cold miss path
        )
        .unwrap();
        assert_eq!(rows, num_rows);
        #[cfg(all(unix, target_pointer_width = "64"))]
        if let EngramTableSource::Offloaded {
            weight_mmap,
            scales_mmap,
            ..
        } = &table_madvise
        {
            assert!(weight_mmap.is_some());
            assert!(scales_mmap.is_some());
        }

        // 1. Small decode batch (<= 64 rows, unsorted + wrap-around + duplicates):
        //    exercises read-only `mmap` + `MADV_WILLNEED` path.
        let small_ids: Vec<u64> = vec![
            47, 0, 19, 95, 47, 100, 12, 63, 1, 33, 88, 7, 25, 64, 91, 2, 18, 55, 76, 4, 29, 82,
            11, 39,
        ];
        assert!(small_ids.len() <= ENGRAM_MADVISE_MAX_ROWS);
        let mut madvise_small = vec![0u8; small_ids.len() * ENGRAM_ROW_BYTES];
        table_madvise
            .fill_rows(rows, &small_ids, &mut madvise_small)
            .unwrap();
        for (idx, &rid) in small_ids.iter().enumerate() {
            let got = &madvise_small[idx * ENGRAM_ROW_BYTES..(idx + 1) * ENGRAM_ROW_BYTES];
            assert_eq!(got, expected_row((rid as usize) % num_rows).as_slice());
        }

        // 2. Async prefetch (`start_prefetch` and `start_prefetch_flat`) for <= 64 rows.
        let job = table_madvise
            .start_prefetch(rows, &small_ids)
            .expect("cold small prefetch job");
        let prefetched = job.finish().unwrap();
        assert!(!prefetched.is_empty());
        for (rid, bytes) in &prefetched {
            assert_eq!(bytes.as_slice(), expected_row(*rid as usize).as_slice());
        }
        let flat_job = table_madvise
            .start_prefetch_flat(rows, &small_ids)
            .expect("cold small flat prefetch job");
        let flat = flat_job.finish().unwrap();
        for &rid in &small_ids {
            let norm = rid % (num_rows as u64);
            assert_eq!(
                flat.get(norm).unwrap(),
                expected_row(norm as usize).as_slice()
            );
        }

        // 3. Large prefill batch (> 64 rows): exercises parallel `pread` path.
        let large_ids: Vec<u64> = (0..80u64).rev().collect();
        assert!(large_ids.len() > ENGRAM_MADVISE_MAX_ROWS);
        let mut pread_large = vec![0u8; large_ids.len() * ENGRAM_ROW_BYTES];
        table_madvise
            .fill_rows(rows, &large_ids, &mut pread_large)
            .unwrap();
        for (idx, &rid) in large_ids.iter().enumerate() {
            let got = &pread_large[idx * ENGRAM_ROW_BYTES..(idx + 1) * ENGRAM_ROW_BYTES];
            assert_eq!(got, expected_row(rid as usize).as_slice());
        }

        // 4. Env kill-switch `BF_ENGRAM_MADVISE=0`: forces `pread` even for <= 64 rows
        //    and must match the `mmap` + `MADV_WILLNEED` output byte-for-byte.
        // SAFETY: guarded by `ENV_LOCK`.
        unsafe {
            std::env::set_var("BF_ENGRAM_MADVISE", "0");
        }
        assert!(!bf_offload::engram_cache::engram_madvise_enabled());
        let mut pread_small = vec![0u8; small_ids.len() * ENGRAM_ROW_BYTES];
        table_madvise
            .fill_rows(rows, &small_ids, &mut pread_small)
            .unwrap();
        assert_eq!(madvise_small, pread_small);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bos_sink_experts_1214_table_matches_exact_19_layers_22_experts() {
        let expected: &[(usize, &[usize])] = &[
            (15, &[355]),
            (16, &[3]),
            (18, &[147]),
            (20, &[180]),
            (21, &[320]),
            (22, &[121]),
            (23, &[268]),
            (24, &[339]),
            (25, &[244]),
            (26, &[170]),
            (27, &[223]),
            (28, &[7]),
            (29, &[18, 243]),
            (30, &[50]),
            (31, &[370]),
            (33, &[332]),
            (34, &[344]),
            (35, &[282, 316, 364]),
            (37, &[290]),
        ];
        assert_eq!(expected.len(), 19);
        let expected_map: HashMap<usize, &[usize]> = expected.iter().copied().collect();

        let mut layer_count = 0usize;
        let mut expert_count = 0usize;
        for layer_idx in 0..64 {
            let got = bos_sink_experts_1214(layer_idx);
            assert_eq!(
                got,
                expected_map.get(&layer_idx).copied(),
                "mismatch at layer {layer_idx}"
            );
            if let Some(experts) = got {
                layer_count += 1;
                expert_count += experts.len();
                for &e in experts {
                    assert!(e < 384, "expert {e} out of 384 range at layer {layer_idx}");
                }
            }
        }
        assert_eq!(layer_count, 19);
        assert_eq!(expert_count, 22);
    }

    #[test]
    fn should_enable_bos_sink_guard_matching_and_overrides() {
        let mut cfg_1214 = cfg();
        cfg_1214.num_hidden_layers = 40;
        cfg_1214.n_routed_experts = 384;

        // Positive 1214 matches.
        assert!(should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash-1214"),
            &cfg_1214,
            None,
        ));
        assert!(should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash-1214-MXFP4"),
            &cfg_1214,
            None,
        ));
        assert!(should_enable_bos_sink_guard_with_env(
            Path::new("/hub/models--deepseek--DeepSeek-V4.1-Flash-1214/snapshots/a1b2c3d4"),
            &cfg_1214,
            None,
        ));
        assert!(should_enable_bos_sink_guard_with_env(
            Path::new("/hub/models--deepseek--DeepSeek-V4.1-Flash-1214/snapshots"),
            &cfg_1214,
            None,
        ));

        // Negative non-1214 and digit-adjacent matches (`(?<!\d)1214(?!\d)`).
        assert!(!should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash"),
            &cfg_1214,
            None,
        ));
        assert!(!should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash-12140"),
            &cfg_1214,
            None,
        ));
        assert!(!should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash-01214"),
            &cfg_1214,
            None,
        ));
        assert!(!should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash-912148"),
            &cfg_1214,
            None,
        ));
        assert!(!should_enable_bos_sink_guard_with_env(
            Path::new("/data/1214/DeepSeek-V4.1-Flash"),
            &cfg_1214,
            None,
        ));

        // Wrong layer or expert count disables auto-detection.
        let mut wrong_layers = cfg_1214.clone();
        wrong_layers.num_hidden_layers = 32;
        assert!(!should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash-1214"),
            &wrong_layers,
            None,
        ));
        let mut wrong_experts = cfg_1214.clone();
        wrong_experts.n_routed_experts = 256;
        assert!(!should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash-1214"),
            &wrong_experts,
            None,
        ));

        // Explicit `BF_BOS_SINK_GUARD=0` and `BF_BOS_SINK_GUARD=1` overrides.
        assert!(!should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash-1214"),
            &cfg_1214,
            Some("0"),
        ));
        assert!(should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash"),
            &cfg_1214,
            Some("1"),
        ));
        assert!(should_enable_bos_sink_guard_with_env(
            Path::new("/models/DeepSeek-V4.1-Flash"),
            &wrong_layers,
            Some("1"),
        ));

        // Exercise live env-reading wrapper too.
        static GUARD_ENV_LOCK: Mutex<()> = Mutex::new(());
        let _lock = GUARD_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var("BF_BOS_SINK_GUARD").ok();
        // SAFETY: guarded by `GUARD_ENV_LOCK`.
        unsafe {
            std::env::remove_var("BF_BOS_SINK_GUARD");
        }
        assert!(should_enable_bos_sink_guard(
            Path::new("/models/DeepSeek-V4.1-Flash-1214"),
            &cfg_1214,
        ));
        assert!(!should_enable_bos_sink_guard(
            Path::new("/models/DeepSeek-V4.1-Flash-12140"),
            &cfg_1214,
        ));
        // SAFETY: guarded by `GUARD_ENV_LOCK`.
        unsafe {
            std::env::set_var("BF_BOS_SINK_GUARD", "0");
        }
        assert!(!should_enable_bos_sink_guard(
            Path::new("/models/DeepSeek-V4.1-Flash-1214"),
            &cfg_1214,
        ));
        // SAFETY: guarded by `GUARD_ENV_LOCK`.
        unsafe {
            std::env::set_var("BF_BOS_SINK_GUARD", "1");
        }
        assert!(should_enable_bos_sink_guard(
            Path::new("/models/DeepSeek-V4.1-Flash"),
            &cfg_1214,
        ));
        // SAFETY: guarded by `GUARD_ENV_LOCK`.
        unsafe {
            match prev {
                Some(v) => std::env::set_var("BF_BOS_SINK_GUARD", v),
                None => std::env::remove_var("BF_BOS_SINK_GUARD"),
            }
        }
    }

    #[test]
    fn fused_decode_norm_and_splitk_verify_kill_switches() {
        assert!(fused_decode_norm_enabled_for(None));
        assert!(fused_decode_norm_enabled_for(Some("1")));
        assert!(!fused_decode_norm_enabled_for(Some("0")));
        assert!(!fused_decode_norm_enabled_for(Some(" 0 ")));

        assert!(splitk_verify_enabled_for(None));
        assert!(splitk_verify_enabled_for(Some("1")));
        assert!(!splitk_verify_enabled_for(Some("0")));
        assert!(!splitk_verify_enabled_for(Some(" 0 ")));
    }

    #[test]
    fn shared_expert_tp2_width_slicing_matches_exact_row_and_col_slices() {
        // Verify row/col slicing geometry and byte extraction for a synthetic
        // TP=2 width-sliced shared expert (full_inter = 128 -> 64 per rank, d = 64).
        let shard0 = ShardConfig::new(0, 2, 4, 8).expect("rank 0");
        let shard1 = ShardConfig::new(1, 2, 4, 8).expect("rank 1");
        let full_inter = 128usize;
        let d = 64usize;
        assert!(shard0.shared_expert_tp_enabled_with_env(full_inter, None));
        assert!(shard1.shared_expert_tp_enabled_with_env(full_inter, None));
        assert_eq!(shard0.shared_expert_inter_range_with_env(full_inter, None), (0, 64));
        assert_eq!(shard1.shared_expert_inter_range_with_env(full_inter, None), (64, 128));

        // Build a tiny safetensors shard on disk with w1/w3 [128, 64] and w2 [64, 128]
        // plus scales [128, 2] and [64, 4] and verify row/col slice parity on host.
        let dir = std::env::temp_dir().join(format!(
            "bf_shared_tp2_slice_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let w1_w: Vec<u8> = (0..(full_inter * d)).map(|i| (i % 251) as u8).collect();
        let w1_s: Vec<u8> = (0..(full_inter * (d / 32))).map(|i| (i % 199) as u8).collect();
        let w2_w: Vec<u8> = (0..(d * full_inter)).map(|i| ((i * 7) % 241) as u8).collect();
        let w2_s: Vec<u8> = (0..(d * (full_inter / 32))).map(|i| ((i * 11) % 223) as u8).collect();

        let mut payload = Vec::new();
        let mut add = |data: &[u8]| -> (usize, usize) {
            let start = payload.len();
            payload.extend_from_slice(data);
            (start, payload.len())
        };
        let r_w1_w = add(&w1_w);
        let r_w1_s = add(&w1_s);
        let r_w2_w = add(&w2_w);
        let r_w2_s = add(&w2_s);
        let header = format!(
            "{{\"w1.w\":{{\"dtype\":\"U8\",\"shape\":[{full_inter},{d}],\"data_offsets\":[{},{}]}},\
              \"w1.s\":{{\"dtype\":\"U8\",\"shape\":[{full_inter},{}],\"data_offsets\":[{},{}]}},\
              \"w2.w\":{{\"dtype\":\"U8\",\"shape\":[{d},{full_inter}],\"data_offsets\":[{},{}]}},\
              \"w2.s\":{{\"dtype\":\"U8\",\"shape\":[{d},{}],\"data_offsets\":[{},{}]}}}}",
            r_w1_w.0,
            r_w1_w.1,
            d / 32,
            r_w1_s.0,
            r_w1_s.1,
            r_w2_w.0,
            r_w2_w.1,
            full_inter / 32,
            r_w2_s.0,
            r_w2_s.1,
        );
        let hbytes = header.as_bytes();
        let mut st_file = Vec::with_capacity(8 + hbytes.len() + payload.len());
        st_file.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(hbytes);
        st_file.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), &st_file).expect("write safetensors");

        let store = SafetensorsStore::open_dir(&dir).expect("open store");
        let half_inter = full_inter / 2;
        let r0_w1 = read_tensor_row_range_bytes(&store, "w1.w", full_inter, 0, half_inter)
            .expect("r0 w1");
        let r1_w1 = read_tensor_row_range_bytes(&store, "w1.w", full_inter, half_inter, full_inter)
            .expect("r1 w1");
        let r0_w1_s = read_tensor_row_range_bytes(&store, "w1.s", full_inter, 0, half_inter)
            .expect("r0 w1_s");
        let r1_w1_s =
            read_tensor_row_range_bytes(&store, "w1.s", full_inter, half_inter, full_inter)
                .expect("r1 w1_s");
        let r0_w2 = read_tensor_col_slice_bytes(&store, "w2.w", d, full_inter, 0, half_inter)
            .expect("r0 w2");
        let r1_w2 =
            read_tensor_col_slice_bytes(&store, "w2.w", d, full_inter, half_inter, half_inter)
                .expect("r1 w2");
        let r0_w2_s = read_tensor_col_slice_bytes(
            &store,
            "w2.s",
            d,
            full_inter / 32,
            0,
            half_inter / 32,
        )
        .expect("r0 w2_s");
        let r1_w2_s = read_tensor_col_slice_bytes(
            &store,
            "w2.s",
            d,
            full_inter / 32,
            half_inter / 32,
            half_inter / 32,
        )
        .expect("r1 w2_s");

        // Reassemble row-sliced w1/w1_s and col-sliced w2/w2_s and verify bit-exact match.
        let mut rebuilt_w1 = Vec::with_capacity(w1_w.len());
        rebuilt_w1.extend_from_slice(&r0_w1);
        rebuilt_w1.extend_from_slice(&r1_w1);
        assert_eq!(rebuilt_w1, w1_w);

        let mut rebuilt_w1_s = Vec::with_capacity(w1_s.len());
        rebuilt_w1_s.extend_from_slice(&r0_w1_s);
        rebuilt_w1_s.extend_from_slice(&r1_w1_s);
        assert_eq!(rebuilt_w1_s, w1_s);

        let mut rebuilt_w2 = vec![0u8; w2_w.len()];
        for row in 0..d {
            rebuilt_w2[row * full_inter..row * full_inter + half_inter]
                .copy_from_slice(&r0_w2[row * half_inter..(row + 1) * half_inter]);
            rebuilt_w2[row * full_inter + half_inter..(row + 1) * full_inter]
                .copy_from_slice(&r1_w2[row * half_inter..(row + 1) * half_inter]);
        }
        assert_eq!(rebuilt_w2, w2_w);

        let full_sg = full_inter / 32;
        let half_sg = half_inter / 32;
        let mut rebuilt_w2_s = vec![0u8; w2_s.len()];
        for row in 0..d {
            rebuilt_w2_s[row * full_sg..row * full_sg + half_sg]
                .copy_from_slice(&r0_w2_s[row * half_sg..(row + 1) * half_sg]);
            rebuilt_w2_s[row * full_sg + half_sg..(row + 1) * full_sg]
                .copy_from_slice(&r1_w2_s[row * half_sg..(row + 1) * half_sg]);
        }
        assert_eq!(rebuilt_w2_s, w2_s);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spec_tail_slot_bound_matches_expected_bounds() {
        // Last layer (layer 39 of 40) only needs phase 2 + final head tail.
        assert_eq!(
            spec_tail_slot_bound(120, 40, 39, 6, 4096, MAX_IDX_SCORE_FLOATS, 0, 0, 0),
            80
        );
        // Layer 36 (3 layers remaining after current) -> 3 * 68 + 80 = 284 (vs 8192).
        assert_eq!(
            spec_tail_slot_bound(100, 40, 36, 6, 4096, MAX_IDX_SCORE_FLOATS, 0, 0, 0),
            284
        );
        // Layer 0 of 40 -> 39 * 68 + 80 = 2732 (< MAX_SPEC_INDIRECT_SLOTS).
        assert_eq!(
            spec_tail_slot_bound(20, 40, 0, 6, 4096, MAX_IDX_SCORE_FLOATS, 0, 0, 0),
            2732
        );
        // Batch mode (4 requests) adds 4 * 20 = 80 slots/layer.
        assert_eq!(
            spec_tail_slot_bound(100, 40, 36, 8, 4096, MAX_IDX_SCORE_FLOATS, 4, 0, 0),
            3 * (64 + 80 + 4) + 80
        );
        // Out-of-range layer index falls back conservatively to max tail.
        assert_eq!(
            spec_tail_slot_bound(200, 40, 40, 6, 4096, MAX_IDX_SCORE_FLOATS, 0, 0, 0),
            (MAX_SPEC_INDIRECT_SLOTS as u32) - 200
        );
        // Respects slot_start near MAX_SPEC_INDIRECT_SLOTS.
        assert_eq!(
            spec_tail_slot_bound(
                MAX_SPEC_INDIRECT_SLOTS as u32 - 16,
                40,
                0,
                6,
                4096,
                MAX_IDX_SCORE_FLOATS,
                0,
                0,
                0
            ),
            16
        );
    }

}
