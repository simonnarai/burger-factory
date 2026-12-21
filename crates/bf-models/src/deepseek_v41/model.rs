//! DeepSeek-V4.1-Flash full model loader and forward pass.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use bf_cache::VisionFeatureCache;
use bf_metal::{
    Buffer, CommandBuffer, CommandQueue, ComputeEncoder, Device, IoCommandQueue, IoFileHandle,
    ResidencySet,
};
use bf_offload::engram_cache::{
    EngramChunkStreamPrefetch, EngramFlatPrefetchJob, EngramFlatRows,
};
use bf_offload::{
    DEFAULT_DECODE_PROBATION_SLOTS, DEFAULT_LEND_MIN_SLOTS_PER_LAYER, DEFAULT_PREFILL_BANK_SLOTS,
    ENGRAM_ROW_BYTES, EngramHasher, EngramPrefetchJob, ExpertLayout, LayerExpertPool,
    LiveRebalanceConfig, LiveRebalanceController, PrefillStagingPool, ResidencyPlan,
    ResidencyProfile, SlotTable, StagingBank, compute_lend_shrink_capacities_concentrated,
    compute_restore_capacities,
};
use bf_weights::config::{DeepSeekV41Config, DeepSeekV41TextConfig};
use bf_weights::SafetensorsStore;

use super::config::{
    DEFAULT_IMAGE_TOKEN_ID, DeepSeekV41VisionConfig, parse_top_level_vision_fields,
};
use super::dspark::DSparkWeights;
use super::kernels::{DeepSeekKernels, TARGET_SPARSE_P_N};
use super::layer::{
    BatchLayerForwardArgs, CaptureOut, DEFAULT_ENGRAM_CACHE_ROWS, DeepSeekLayerWeights,
    ExpertLoad, LayerExpertStorage,
    LayerForwardArgs, LayerKvCache, LayerScratch, MAX_SPARSE_TARGET_ROWS,
    MAX_SPEC_INDIRECT_SLOTS, OffloadCtx, SharedLayerState, dedup_expert_ids,
    encode_expert_down_grouped, encode_expert_down_grouped_indirect, encode_expert_down_grouped32,
    encode_expert_down_grouped32_indirect, encode_expert_gate_up_grouped,
    encode_expert_gate_up_grouped_indirect, encode_expert_gate_up_grouped32,
    encode_expert_gate_up_grouped32_indirect, encode_head_offset, fill_rope_table,
    encode_rope_offset, pack_routes_into_groups, pack_routes_into_groups32,
    packed_index_k_row_bytes, packed_row_bytes,
    VERIFY_RAW_MAX_ROWS,
};
use super::mla_dsa::MlaDsaKernels;
use super::shard::DistributedContext;
use super::vision::{VisionEncoder, VisionImageInput};

pub use bytemuck;

const DEFAULT_MAX_SEQ_LEN: usize = 131_072;

/// Resolve the prefill chunk / scratch row budget.
///
/// Defaults to the largest of the sliding window and 4096 rows, capped at the
/// model's maximum sequence length (never below the sliding window so small
/// synthetic test configs remain valid). An explicit `BF_PREFILL_CHUNK_SIZE`
/// override is clamped to `[window, max(8192, window)]`.
pub fn resolve_prefill_max_rows(
    sliding_window: usize,
    max_seq_len: usize,
    env_override: Option<usize>,
) -> usize {
    let win = sliding_window.max(1);
    match env_override {
        Some(v) => v.clamp(win, 8192usize.max(win)),
        None => win.max(4096).min(max_seq_len.max(win)),
    }
}

/// Cross-Layer Encoder-Decoder (CED) prefill mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillCedMode {
    /// Normal full 40-layer forward.
    Off,
    /// Encoder-only `0..=mid`; layer `mid` runs KV-compress only and layers
    /// `mid+1..N` are skipped.
    SkipDecoder,
    /// Encoder `0..mid` on all tokens, layer `mid` KV-compress on all tokens,
    /// then decoder `mid..N` on the trailing [`ced_decoder_tail_tokens`]
    /// receptive-field tail (2,541 tokens on 40-layer DeepSeek-V4.1 with
    /// `sliding_window = 128`).
    TailOnly,
}

/// Optional diagnostic env var overriding the exact CED decoder tail length.
pub const CED_TAIL_TOKENS_ENV: &str = "BF_CED_TAIL_TOKENS";

/// Exact number of trailing tokens that must execute through decoder layers
/// `mid..N` in CED `TailOnly` prefill so that both the final prompt token's
/// logits and every stored decoder sliding-window KV entry consulted by
/// subsequent decode steps match full non-CED prefill.
///
/// Each of the `D = N - N / 2` decoder layers attends a causal sliding window
/// of `W = sliding_window` tokens, expanding the required decoder context by
/// `W - 1` tokens per layer: `D * (W - 1) + 1` (`20 * 127 + 1 = 2,541` on
/// 40-layer DeepSeek-V4.1 with `W = 128`).
pub fn ced_decoder_tail_tokens(cfg: &DeepSeekV41TextConfig) -> usize {
    let n = cfg.num_hidden_layers;
    let mid = n / 2;
    let decoder_layers = n.saturating_sub(mid);
    let window = cfg.sliding_window.max(1);
    decoder_layers
        .saturating_mul(window.saturating_sub(1))
        .saturating_add(1)
        .max(1)
}

fn parse_ced_tail_tokens_override(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v >= 1)
}

fn resolve_ced_decoder_tail_tokens(cfg: &DeepSeekV41TextConfig) -> usize {
    parse_ced_tail_tokens_override(
        std::env::var(CED_TAIL_TOKENS_ENV).ok().as_deref(),
    )
    .unwrap_or_else(|| ced_decoder_tail_tokens(cfg))
}

/// Whether the model architecture is eligible for CED prefill acceleration.
///
/// Requires an even layer count, every compressed-KV source at or below
/// `mid = N / 2`, every Engram layer strictly below `mid`, every DSpark target
/// strictly above `mid`, a non-zero sliding window, and the
/// `BF_CED_PREFILL != "0"` kill-switch.
pub fn can_use_ced(cfg: &DeepSeekV41TextConfig) -> bool {
    if std::env::var("BF_CED_PREFILL").ok().as_deref() == Some("0") {
        return false;
    }
    let n = cfg.num_hidden_layers;
    if n < 4 || n % 2 != 0 || cfg.sliding_window == 0 {
        return false;
    }
    let mid = n / 2;
    if cfg.kv_source_layer_ids.iter().any(|&id| id > mid) {
        return false;
    }
    if cfg.engram_layer_ids.iter().any(|&id| id >= mid) {
        return false;
    }
    if cfg.dspark_target_layer_ids.iter().any(|&id| id <= mid) {
        return false;
    }
    true
}

/// Sampling filter parameters for GPU top-1024 nucleus extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StochasticTargetFilter {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
}

/// Per-row sparse top-p support extracted on the GPU.
///
/// Rows are in the same order as [`ForwardOutput::logits`]. Each `ids[row]` /
/// `probs[row]` pair contains the surviving nucleus entries sorted by
/// descending probability.
#[derive(Debug, Clone, Default)]
pub struct SparseTargetRows {
    pub ids: Vec<Vec<u32>>,
    pub probs: Vec<Vec<f64>>,
    pub exact_flags: Vec<bool>,
}

impl SparseTargetRows {
    pub fn all_exact(&self) -> bool {
        !self.exact_flags.is_empty() && self.exact_flags.iter().all(|&e| e)
    }
}

/// Output of [`DeepSeekV41Model::forward_tokens`].
pub struct ForwardOutput {
    /// FP32 logits `[T, vocab_size]`.
    pub logits: Buffer,
    pub rows: usize,
    pub vocab_size: usize,
    /// GPU greedy argmax tokens (`[T]`) when the greedy fast path was used.
    pub greedy_tokens: Option<Vec<u32>>,
    /// Optional GPU-extracted top-1024 nucleus support when a stochastic fast
    /// path was used. When `all_exact()` is true callers can skip copying and
    /// sampling the dense `logits` buffer; otherwise `logits` is still intact
    /// for a full-vocab CPU fallback.
    pub sparse_target_p: Option<SparseTargetRows>,
    /// Optional concatenated `[37,38,39]` target hidden states `[T, 3*D]` BF16.
    pub dspark_hidden: Option<Buffer>,
    pub dspark_hidden_rows: usize,
    pub dspark_hidden_cols: usize,
}

impl ForwardOutput {
    pub fn logits_f32(&self) -> Vec<f32> {
        let bytes = self.logits.as_bytes();
        let n = self.rows * self.vocab_size;
        if let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
            return slice[..n.min(slice.len())].to_vec();
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let b = &bytes[i * 4..i * 4 + 4];
            out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        out
    }

    pub fn logits_row_f32(&self, row: usize) -> Vec<f32> {
        let bytes = self.logits.as_bytes();
        let base = row * self.vocab_size * 4;
        let end = base.saturating_add(self.vocab_size * 4);
        if end <= bytes.len()
            && let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(&bytes[base..end])
        {
            return slice.to_vec();
        }
        let mut out = Vec::with_capacity(self.vocab_size);
        for i in 0..self.vocab_size {
            let b = &bytes[base + i * 4..base + i * 4 + 4];
            out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        out
    }

    pub fn dspark_hidden_f32(&self) -> Option<Vec<f32>> {
        let buf = self.dspark_hidden.as_ref()?;
        let bytes = buf.as_bytes();
        let n = self.dspark_hidden_rows * self.dspark_hidden_cols;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
            out.push(half::bf16::from_bits(bits).to_f32());
        }
        Some(out)
    }
}

/// One speculative-tree verification step for
/// [`DeepSeekV41Model::forward_tree_verify`].
///
/// Nodes are in topological order (`parents[i] < i`, `parents[0] == -1`,
/// `depths[0] == 0`) and `tree_mask[q]` has bit `j` set iff node `j` is an
/// ancestor of or equal to query node `q`.
pub struct TreeVerifyInput<'a> {
    pub tokens: &'a [u32],
    pub parents: &'a [i32],
    pub depths: &'a [u16],
    pub tree_mask: &'a [u32],
}

/// Alias retained for call sites that name the tree spec explicitly.
pub type TreeVerifySpec<'a> = TreeVerifyInput<'a>;

/// Validate a [`TreeVerifyInput`] tree shape, ancestor masks, and bounds.
pub fn validate_tree_verify_input(tree: &TreeVerifyInput<'_>) -> Result<()> {
    let t = tree.tokens.len();
    if t == 0 || t > VERIFY_RAW_MAX_ROWS || t > 16 {
        bail!(
            "tree verify requires 1 <= T <= {} nodes, got {t}",
            VERIFY_RAW_MAX_ROWS.min(16)
        );
    }
    if tree.parents.len() != t
        || tree.depths.len() != t
        || tree.tree_mask.len() != t
    {
        bail!(
            "tree verify input length mismatch: tokens={} parents={} depths={} mask={}",
            tree.tokens.len(),
            tree.parents.len(),
            tree.depths.len(),
            tree.tree_mask.len()
        );
    }
    if tree.parents[0] != -1 {
        bail!("tree verify root parent must be -1, got {}", tree.parents[0]);
    }
    if tree.depths[0] != 0 {
        bail!("tree verify root depth must be 0, got {}", tree.depths[0]);
    }
    for i in 0..t {
        if i > 0 {
            let p = tree.parents[i];
            if p < 0 || p as usize >= i {
                bail!(
                    "tree verify node {i} parent {p} must satisfy 0 <= parent < {i}"
                );
            }
            let expected_depth = tree.depths[p as usize].checked_add(1).ok_or_else(|| {
                anyhow!("tree verify node {i} depth overflow")
            })?;
            if tree.depths[i] != expected_depth {
                bail!(
                    "tree verify node {i} depth {} != parent depth + 1 ({expected_depth})",
                    tree.depths[i]
                );
            }
        }
        let mut mask = 0u32;
        let mut cur = i as i32;
        while cur >= 0 {
            let idx = cur as usize;
            if idx >= t {
                bail!("tree verify node {i} ancestor {idx} out of range");
            }
            mask |= 1u32 << idx;
            cur = tree.parents[idx];
        }
        if tree.tree_mask[i] != mask {
            bail!(
                "tree verify node {i} tree_mask {:#x} != ancestor mask {:#x}",
                tree.tree_mask[i],
                mask
            );
        }
    }
    Ok(())
}

/// True when `winning_path` is the contiguous prefix `[0, 1, ..., m-1]`.
pub fn winning_path_is_contiguous_prefix(winning_path: &[usize]) -> bool {
    winning_path
        .iter()
        .enumerate()
        .all(|(i, &node)| node == i)
}

/// Plan the compressed-row RoPE positions needed by
/// [`DeepSeekV41Model::commit_tree_winning_path`] for `m` committed rows.
///
/// `layer_specs` yields `(is_kv_source, ratio, old_comp_len, pending_len)`
/// per layer in commit order. Returns `(r1_positions, comp_positions)` for the
/// ratio-1 (`cos_comp_r1`/`sin_comp_r1`) and ratio>1 (`cos_comp`/`sin_comp`)
/// tables respectively. An empty vector means no KV-source layer of that kind
/// produces at least one new compressed row, so that table fill can be
/// skipped entirely. Duplicate `(old_comp_len, n_new[, ratio])` keys keep the
/// last table (matching `LayerScratch::precompute_rope_for_chunk`).
fn plan_commit_rope_comp<I>(layer_specs: I, m: usize) -> (Vec<i64>, Vec<i64>)
where
    I: IntoIterator<Item = (bool, usize, usize, usize)>,
{
    let mut r1_positions = Vec::new();
    let mut r1_key: Option<(usize, usize)> = None;
    let mut comp_positions = Vec::new();
    let mut comp_key: Option<(usize, usize, usize)> = None;
    if m == 0 {
        return (r1_positions, comp_positions);
    }
    for (is_kv_source, ratio, old_comp_len, pending_len) in layer_specs {
        if !is_kv_source || ratio == 0 {
            continue;
        }
        let pending = if ratio > 1 { pending_len.min(1) } else { 0 };
        let n_new = if ratio == 1 { m } else { (pending + m) / ratio };
        if n_new == 0 {
            continue;
        }
        let positions: Vec<i64> = (0..n_new)
            .map(|j| ((old_comp_len + j) * ratio) as i64)
            .collect();
        if ratio == 1 {
            let key = (old_comp_len, n_new);
            if r1_key != Some(key) {
                r1_positions = positions;
                r1_key = Some(key);
            }
        } else {
            let key = (old_comp_len, n_new, ratio);
            if comp_key != Some(key) {
                comp_positions = positions;
                comp_key = Some(key);
            }
        }
    }
    (r1_positions, comp_positions)
}

/// Fill only the compressed-row RoPE tables read by
/// [`DeepSeekV41Model::commit_tree_winning_path`].
///
/// Tree commit only feeds `cos_comp*`/`sin_comp*` to `encode_rope_offset`; it
/// never reads the token-position `cos_main`/`sin_main` or `cos_comp_tok`
/// tables. Skipping those fills (and skipping compressed fills when no
/// KV-source layer emits a new compressed row) keeps CPU RoPE setup minimal
/// and keeps the commit disjoint from the `cos_main`/`sin_main` host writes
/// performed by the next `DSpark` proposal's context setup.
fn fill_commit_rope_comp(
    scratch: &mut LayerScratch,
    cfg: &DeepSeekV41TextConfig,
    layers: &[DeepSeekLayerWeights],
    kv_caches: &[LayerKvCache],
    m: usize,
) -> Result<()> {
    let specs = layers
        .iter()
        .zip(kv_caches.iter())
        .map(|(layer, cache)| {
            (
                layer.is_kv_source,
                layer.ratio,
                cache.comp_len,
                cache.pending_len,
            )
        });
    let (r1_positions, comp_positions) = plan_commit_rope_comp(specs, m);
    if !r1_positions.is_empty() {
        fill_rope_table(
            &mut scratch.cos_comp_r1,
            &mut scratch.sin_comp_r1,
            &r1_positions,
            true,
            cfg,
        )?;
    }
    if !comp_positions.is_empty() {
        fill_rope_table(
            &mut scratch.cos_comp,
            &mut scratch.sin_comp,
            &comp_positions,
            true,
            cfg,
        )?;
    }
    Ok(())
}

/// Row layout for committing `m` winning tree rows onto a layer's local
/// sliding-window KV cache holding `old_local_len` valid rows.
///
/// The final window is the suffix of `[old_rows | winning_rows]` of length
/// `keep = min(old_local_len + m, window)`. It splits into `old_keep`
/// surviving old rows (copied from `old_kv[src_row..]`) followed by
/// `win_keep` winning rows starting at `win_start` in `winning_path` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TreeLocalWindowPlan {
    keep: usize,
    src_row: usize,
    old_keep: usize,
    win_start: usize,
    win_keep: usize,
    /// True when the window does not shift (append in place) or no old rows
    /// survive, so winning rows can be copied straight into `cache.local_kv`
    /// without shared scratch or a barrier.
    direct: bool,
}

fn plan_tree_local_window(
    old_local_len: usize,
    m: usize,
    window: usize,
) -> TreeLocalWindowPlan {
    let keep = (old_local_len + m).min(window);
    let src_row = old_local_len + m - keep;
    let (old_keep, win_start) = if src_row < old_local_len {
        (old_local_len - src_row, 0)
    } else {
        (0, src_row - old_local_len)
    };
    let win_keep = keep.saturating_sub(old_keep);
    let direct = old_local_len + m <= window || old_keep == 0;
    TreeLocalWindowPlan {
        keep,
        src_row,
        old_keep,
        win_start,
        win_keep,
        direct,
    }
}

/// Maximum verification depth covered by the pooled decode logits and DSpark
/// hidden-state buffers (`T = 1..=16`).
const MAX_POOLED_DECODE_ROWS: usize = 16;
/// Ring depth for pooled decode logits buffers. Covers every verification
/// depth `T = 1..=16` plus pending outputs still held by callers.
const DECODE_LOGITS_POOL_SLOTS: usize = 16;
/// Ring depth for pooled DSpark decode hidden buffers (covers per-request
/// pending hidden contexts for concurrent decode requests and verification
/// depths `T = 1..=16`).
const DECODE_HIDDEN_POOL_SLOTS: usize = 32;

/// Small round-robin pool of reusable fixed-capacity Metal buffers.
struct ReusableBufferRing {
    slots: Vec<Buffer>,
    next: usize,
}

impl ReusableBufferRing {
    fn new(
        device: &Device,
        slot_count: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        let slot_count = slot_count.max(1);
        let slot_bytes = slot_bytes.max(1);
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            slots.push(device.new_buffer(slot_bytes)?);
        }
        Ok(Self { slots, next: 0 })
    }

    fn next_buffer(&mut self) -> Buffer {
        let idx = self.next % self.slots.len();
        self.next = (idx + 1) % self.slots.len();
        self.slots[idx].clone()
    }

    fn slot_len(&self) -> usize {
        self.slots.first().map_or(0, Buffer::len)
    }
}

/// Full DeepSeek-V4.1-Flash model with pre-allocated scratch arena.
/// Progress callback invoked after each prefill chunk completes:
/// `(tokens_done_in_call, elapsed_secs_in_call)`.
pub type PrefillProgressCallback = std::sync::Arc<dyn Fn(usize, f64) + Send + Sync>;

pub struct DeepSeekV41Model {
    pub config: DeepSeekV41Config,
    /// Dropped before the weight buffers below so `end_residency` runs while
    /// all registered `MTLBuffer`s are still alive.
    pub residency_set: Option<ResidencySet>,
    pub embed: Buffer,
    pub final_norm: Buffer,
    pub head: Buffer,
    /// Full unsharded LM-head weight `[vocab_size, hidden_size]` kept on Rank 0
    /// when distributed mode has DSpark enabled (since `head` is TP-sharded to
    /// `local_vocab` rows for the main model, while DSpark drafts locally on
    /// Rank 0 with zero network round-trips). `None` in single-rank mode or on
    /// worker ranks (`rank > 0`).
    pub dspark_head: Option<Buffer>,
    pub layers: Vec<DeepSeekLayerWeights>,
    pub dspark: Option<DSparkWeights>,
    /// Vision tower + aligner loaded from the checkpoint when present.
    pub vision: Option<VisionEncoder>,
    /// Content-hashed per-image aligned feature cache.
    pub vision_cache: VisionFeatureCache,
    vision_cfg: Option<DeepSeekV41VisionConfig>,
    image_token_id: u32,
    pub kernels: DeepSeekKernels,
    pub mla_kernels: MlaDsaKernels,
    pub scratch: LayerScratch,
    pub shared: SharedLayerState,
    /// Reusable per-request shared state (with pre-allocated `idx` buffers) for
    /// fused batched decode (`B <= 8`).
    pub batch_shareds: Vec<SharedLayerState>,
    pub max_seq_len: usize,
    pub device: Device,
    pub engram_hasher: Option<EngramHasher>,
    pub engram_token_map: Option<Vec<i64>>,
    pub engram_history: Vec<i64>,
    /// Adaptive number of consecutive offloaded layers speculatively encoded
    /// into a single command buffer at decode (`t <= 16`).
    pub spec_group_size: usize,
    pub spec_groups_ok: u64,
    pub spec_groups_miss: u64,
    pub spec_encode_us: u64,
    pub spec_gpu_wait_us: u64,
    pub spec_miss_io_us: u64,
    pub spec_miss_experts: u64,
    pub spec_engram_us: u64,
    pub prefill_io_us: u64,
    pub prefill_gpu_us: u64,
    pub prefill_phase1_us: u64,
    /// Host setup time outside the layer loop (staging-pool lookup/allocation,
    /// CED superchunk `h`/embed/RoPE setup) reported as `setup_ms` in
    /// `[prefill] timing`.
    pub prefill_setup_us: u64,
    /// Lookahead Layer-1 Engram prefetch started for the next prefill chunk:
    /// `(first_engram_layer_idx, expected_row_ids, job)`.
    pub pending_next_chunk_engram: Option<(usize, Vec<u64>, EngramPrefetchJob)>,
    cached_prefill_staging: Option<PrefillStagingPool>,
    /// Persistent ring of decode-sized FP32 logits buffers reused across
    /// verification depths `T = 1..=16` (avoids per-step `MTLBuffer`
    /// allocations).
    decode_logits_pool: ReusableBufferRing,
    /// Persistent decode-sized DSpark hidden-state buffers `[T, 3*D]` BF16.
    decode_hidden_pool: ReusableBufferRing,
    /// Reusable layer-major CED superchunk scratch (`h`, `pre`, token ids,
    /// shared index state, and per-chunk RoPE tables).
    ced_superchunk_scratch: CedSuperchunkScratch,
    /// Shared 12-slot TinyLFU decode probation bank allocated once at load
    /// time when any layer is offloaded (`BF_DECODE_PROBATION=0` disables it).
    pub decode_probation: Option<bf_offload::StagingBank>,
    /// Per-layer decode miss expert counts driving zero-net-RAM residency
    /// rebalancing when profiles are exported.
    pub layer_decode_misses: Vec<u64>,
    /// Number of decode miss experts observed during the most recent
    /// forward call (queried by miss-aware verify-depth logic).
    pub last_step_miss_experts: u64,
    /// Consecutive speculative-group miss streak, used to smoothly shrink
    /// `spec_group_size` down to the indirect-mode floor during cold bursts.
    spec_miss_streak: u32,
    /// Optional progress callback fired after each prefill chunk completes.
    prefill_progress_cb: Option<PrefillProgressCallback>,
    spec_offload_enabled: bool,
    store: Option<SafetensorsStore>,
    io_queue: Option<IoCommandQueue>,
    io_files: HashMap<PathBuf, IoFileHandle>,
    /// Optional distributed TP/EP collective context (`None` when `world_size == 1`).
    pub dist: Option<DistributedContext>,
    /// Number of LM-head vocabulary rows owned by this rank (`vocab_size / world_size`).
    pub local_vocab: usize,
    /// Reusable local-shard FP32 logits buffer `[rows, local_vocab]` when distributed.
    dist_local_logits: Option<Buffer>,
    /// Whether the DeepSeek-V4.1-1214 BOS-sink routed expert guard is active.
    bos_sink_guard: bool,
    /// Optional runtime override for Single-CB Fast-Sync distributed execution
    /// (applied when cluster capability negotiation downgrades `fast_sync`).
    dist_fast_sync_override: Option<bool>,
    /// Optional runtime override for CED prefill skipping
    /// (applied when cluster capability negotiation downgrades `ced_prefill`).
    ced_prefill_override: Option<bool>,
    /// Periodic zero-net-RAM online expert residency rebalancer (single-node offloaded mode).
    live_rebalancer: LiveRebalanceController,
    /// Snapshot of per-layer expert capacities captured before dynamic memory
    /// lending (`Some` while memory is actively lent to a co-resident model).
    pre_lend_capacities: Option<Vec<usize>>,
    /// Total expert pool bytes currently lent out via [`Self::lend_expert_memory`].
    lent_expert_bytes: u64,
    /// Reusable host scratch buffers for speculative fast-path routed expert
    /// decoding, deduplication, and resident slot mapping (avoids per-layer
    /// heap allocations on decode and tree-verify steps).
    scratch_routed_ids: Vec<u32>,
    scratch_unique_ids: Vec<u16>,
    scratch_slot_map: Vec<u32>,
}

/// Pre-encoded multimodal inputs for one forward call.
#[derive(Clone, Copy)]
struct MultimodalPrefill<'a> {
    images: &'a [VisionImageInput],
    aligned: &'a [Buffer],
    types_bufs: &'a [Buffer],
}

/// One image span's overlap with a `[chunk_start, chunk_end)` prefill chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChunkSpliceSlice {
    image_idx: usize,
    types_offset: usize,
    feature_offset: usize,
    span_len: usize,
    local_span_start: usize,
}

/// Compute the exact splice parameters for every image overlapping
/// `[chunk_start, chunk_end)`.
fn plan_chunk_splices(
    images: &[VisionImageInput],
    chunk_start: usize,
    chunk_end: usize,
) -> Vec<ChunkSpliceSlice> {
    let mut out = Vec::new();
    for (image_idx, image) in images.iter().enumerate() {
        let img_start = image.span_start;
        let img_end = img_start + image.types.len();
        let overlap_start = img_start.max(chunk_start);
        let overlap_end = img_end.min(chunk_end);
        if overlap_start >= overlap_end {
            continue;
        }
        let types_offset = overlap_start - img_start;
        let span_len = overlap_end - overlap_start;
        let local_span_start = overlap_start - chunk_start;
        let feature_offset = image.types[..types_offset]
            .iter()
            .filter(|&&t| t == 1)
            .count();
        out.push(ChunkSpliceSlice {
            image_idx,
            types_offset,
            feature_offset,
            span_len,
            local_span_start,
        });
    }
    out
}

/// Pure decision helper for whether layer-major CED superchunks must be skipped.
///
/// Multimodal prefills are supported directly in
/// [`DeepSeekV41Model::run_ced_layer_major_superchunk`], so `multimodal` is not
/// a skip condition; only CED enablement, staging pool presence, and per-layer
/// layout/cold-expert fit determine eligibility.
fn evaluate_layer_major_ced_skip_reason(
    ced_enabled: bool,
    layer_major_enabled: bool,
    staging_bank_slots: Option<usize>,
    encoder_offloaded_layers: impl IntoIterator<Item = (usize, bool, usize)>,
) -> Option<String> {
    if !ced_enabled || !layer_major_enabled {
        return None;
    }
    let Some(bank_slots) = staging_bank_slots else {
        return Some("no prefill staging pool".to_string());
    };
    for (layer_idx, layout_matches, cold) in encoder_offloaded_layers {
        if !layout_matches {
            return Some(format!(
                "layer {layer_idx} expert layout differs from staging pool"
            ));
        }
        if cold > bank_slots {
            return Some(format!(
                "layer {layer_idx} cold_experts={cold} > bank_slots={bank_slots}"
            ));
        }
    }
    None
}

/// Encode the vision-embedding splice kernels for all image spans overlapping
/// `[chunk_start, chunk_end)` into `h`.
#[allow(clippy::too_many_arguments)]
fn encode_chunk_splice(
    vision: &VisionEncoder,
    enc: &mut ComputeEncoder<'_>,
    h: &Buffer,
    mm: MultimodalPrefill<'_>,
    chunk_start: usize,
    chunk_end: usize,
    hc_mult: u32,
    d: u32,
) {
    for slice in plan_chunk_splices(mm.images, chunk_start, chunk_end) {
        vision.encode_splice_slice(
            enc,
            h,
            &mm.aligned[slice.image_idx],
            &mm.types_bufs[slice.image_idx],
            slice.types_offset as u32,
            slice.feature_offset as u32,
            slice.span_len as u32,
            slice.local_span_start as u32,
            hc_mult,
            d,
        );
    }
}

/// Pure snapshot of the sliding-window front rows that a speculative layer
/// forward may evict from `local_kv`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalKvFrontSnapshot {
    pub old_local_len: usize,
    pub src_row: usize,
    pub row_bytes: usize,
    pub front_rows: Vec<u8>,
}

/// Compute the source row offset used when sliding `local_kv` forward by `t`.
pub fn local_kv_src_row(old_local_len: usize, t: usize, window: usize) -> usize {
    let keep = (old_local_len + t).min(window);
    old_local_len + t - keep
}

/// Capture the front rows of `local_kv` that will be evicted by a speculative
/// update with source offset `src_row`.
pub fn snapshot_local_kv_front(
    local_kv: &[u8],
    old_local_len: usize,
    src_row: usize,
    row_bytes: usize,
) -> LocalKvFrontSnapshot {
    let rows = src_row.min(old_local_len);
    let bytes = rows.saturating_mul(row_bytes).min(local_kv.len());
    LocalKvFrontSnapshot {
        old_local_len,
        src_row,
        row_bytes,
        front_rows: local_kv[..bytes].to_vec(),
    }
}

/// Restore `local_kv` to its pre-speculative bytes using a front snapshot.
/// Handles `src_row == 0`, `0 < src_row < old_local_len`, and
/// `src_row >= old_local_len` bit-exactly.
pub fn restore_local_kv_front(local_kv: &mut [u8], snap: &LocalKvFrontSnapshot) {
    if snap.src_row == 0 || snap.old_local_len == 0 || snap.row_bytes == 0 {
        return;
    }
    let rb = snap.row_bytes;
    if snap.src_row < snap.old_local_len {
        let preserved_bytes =
            (snap.old_local_len - snap.src_row).saturating_mul(rb);
        let dst_start = snap.src_row.saturating_mul(rb);
        if preserved_bytes > 0
            && preserved_bytes <= local_kv.len()
            && dst_start + preserved_bytes <= local_kv.len()
        {
            local_kv.copy_within(0..preserved_bytes, dst_start);
        }
    }
    let front_len = snap.front_rows.len().min(local_kv.len());
    local_kv[..front_len].copy_from_slice(&snap.front_rows[..front_len]);
}

#[derive(Clone)]
struct SharedMeta {
    kv: Option<Arc<Buffer>>,
    kv_bf16: Option<Arc<Buffer>>,
    index_k: Option<Arc<Buffer>>,
    idx: Option<Arc<Buffer>>,
    candidates: Option<Arc<Buffer>>,
    comp_len: usize,
    index_len: usize,
    idx_topk: usize,
    candidate_cols: usize,
}

impl SharedMeta {
    fn capture(shared: &SharedLayerState) -> Self {
        Self {
            kv: shared.kv.clone(),
            kv_bf16: shared.kv_bf16.clone(),
            index_k: shared.index_k.clone(),
            idx: shared.idx.clone(),
            candidates: shared.candidates.clone(),
            comp_len: shared.comp_len,
            index_len: shared.index_len,
            idx_topk: shared.idx_topk,
            candidate_cols: shared.candidate_cols,
        }
    }

    fn restore(&self, shared: &mut SharedLayerState) {
        shared.kv = self.kv.clone();
        shared.kv_bf16 = self.kv_bf16.clone();
        shared.index_k = self.index_k.clone();
        shared.idx = self.idx.clone();
        shared.candidates = self.candidates.clone();
        shared.comp_len = self.comp_len;
        shared.index_len = self.index_len;
        shared.idx_topk = self.idx_topk;
        shared.candidate_cols = self.candidate_cols;
    }
}

#[derive(Clone, Copy)]
struct LayerKvMeta {
    offset: usize,
    local_len: usize,
    comp_len: usize,
    pending_len: usize,
    verify_raw_len: usize,
    verify_tree_len: usize,
}

impl LayerKvMeta {
    fn capture(cache: &LayerKvCache) -> Self {
        Self {
            offset: cache.offset,
            local_len: cache.local_len,
            comp_len: cache.comp_len,
            pending_len: cache.pending_len,
            verify_raw_len: cache.verify_raw_len,
            verify_tree_len: cache.verify_tree_len,
        }
    }

    fn restore(&self, cache: &mut LayerKvCache) {
        cache.offset = self.offset;
        cache.local_len = self.local_len;
        cache.comp_len = self.comp_len;
        cache.pending_len = self.pending_len;
        cache.verify_raw_len = self.verify_raw_len;
        cache.verify_tree_len = self.verify_tree_len;
    }
}

/// Whether Engram row prefetching is enabled (`BF_ENGRAM_PREFETCH != "0"`).
fn engram_prefetch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("BF_ENGRAM_PREFETCH").ok().as_deref() != Some("0")
    })
}

/// `BF_PREFILL_STAGING` override (`Some("0")` disables, `Some(_)` enables).
fn prefill_staging_env() -> Option<&'static str> {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    ENV.get_or_init(|| std::env::var("BF_PREFILL_STAGING").ok())
        .as_deref()
}

/// Bank-slot clamp floor for `BF_PREFILL_BANK_SLOTS` and auto-sizing.
const PREFILL_BANK_SLOTS_MIN: usize = 8;
/// Bank-slot clamp ceiling for `BF_PREFILL_BANK_SLOTS` and auto-sizing.
const PREFILL_BANK_SLOTS_MAX: usize = 256;
/// Upper bound on the automatic CED encoder bank-size floor.
const PREFILL_BANK_SLOTS_CED_AUTO_MAX: usize = 192;
/// Minimum automatic staging bank size when CED prefill is active.
///
/// Decoder-tail layers keep up to 192 cold experts and route roughly 110-128
/// of them on a 128-token tail; 128 slots cover almost every decoder layer in
/// a single prefetched wave (2 banks x 128 x ~17.26 MiB = ~4.4 GiB transient
/// staging) instead of falling back to a second un-prefetched staging wave.
const PREFILL_BANK_SLOTS_CED_AUTO_FLOOR: usize = 128;

/// Explicit `BF_PREFILL_BANK_SLOTS` override, if set to a valid integer.
fn prefill_bank_slots_env_explicit() -> Option<usize> {
    static EXPLICIT: OnceLock<Option<usize>> = OnceLock::new();
    *EXPLICIT.get_or_init(|| {
        std::env::var("BF_PREFILL_BANK_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    })
}

/// `BF_PREFILL_BANK_SLOTS` override clamped to `[8, 256]`.
fn prefill_bank_slots_env() -> usize {
    static SLOTS: OnceLock<usize> = OnceLock::new();
    *SLOTS.get_or_init(|| {
        prefill_bank_slots_env_explicit()
            .unwrap_or(DEFAULT_PREFILL_BANK_SLOTS)
            .clamp(PREFILL_BANK_SLOTS_MIN, PREFILL_BANK_SLOTS_MAX)
    })
}

/// Default minimum per-layer token count at which prefill still blindly
/// prefetches every non-resident expert of the next offloaded layer.
///
/// Incremental cached turns (`t = 256..2047`, e.g. tool results) overlap
/// layer `i + 1`'s cold expert SSD reads with layer `i`'s GPU compute when
/// blind prefetch is enabled. Below this threshold (e.g. the 128-token decoder
/// tail) resident hot experts absorb most routings, so
/// `run_offloaded_prefill_phase2_staged` instead loads only routed misses
/// while overlapping them with resident-hit GPU work.
const DEFAULT_PREFILL_BLIND_PREFETCH_MIN_T: usize = 2048;

/// Parse `BF_PREFILL_BLIND_PREFETCH_MIN_T` (`None`/invalid -> default 2048;
/// `0` restores always-prefetch; `usize::MAX` disables blind prefetch).
fn parse_prefill_blind_prefetch_min_t(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_PREFILL_BLIND_PREFETCH_MIN_T)
}

/// Minimum next-layer token count for blind cold-expert prefetch
/// (`BF_PREFILL_BLIND_PREFETCH_MIN_T`, default 2048).
fn prefill_blind_prefetch_min_t() -> usize {
    static MIN_T: OnceLock<usize> = OnceLock::new();
    *MIN_T.get_or_init(|| {
        parse_prefill_blind_prefetch_min_t(
            std::env::var("BF_PREFILL_BLIND_PREFETCH_MIN_T")
                .ok()
                .as_deref(),
        )
    })
}

/// Parse `BF_PREFILL_SMALL_UBC` (`"1"` enables; default OFF so incremental
/// prefill bank loads do not pollute UBC on near-full 256 GB UMA systems).
fn parse_prefill_small_ubc_enabled(raw: Option<&str>) -> bool {
    raw.map(str::trim) == Some("1")
}

/// Whether small (`t <= 1024`) incremental prefill bank loads pass
/// `decode_cached = true` to [`PrefillStagingPool::start_bank_load_with_cache_mode`]
/// (`BF_PREFILL_SMALL_UBC != "0"`).
fn prefill_small_ubc_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_prefill_small_ubc_enabled(
            std::env::var("BF_PREFILL_SMALL_UBC").ok().as_deref(),
        )
    })
}

/// Whether the initial prefill staging bank load for a chunk of effective token
/// count `t_layer` at `cfg_layer_idx` should use UBC-cached shard handles.
fn prefill_bank_load_use_ubc(
    cfg_layer_idx: usize,
    t_layer: usize,
    small_ubc_enabled: bool,
) -> bool {
    (small_ubc_enabled && t_layer <= 1024)
        || bf_offload::prefill_staging::prefill_layer_uses_ubc(cfg_layer_idx)
}

/// Whether the next offloaded layer's effective token count is large enough
/// that blindly prefetching all of its cold experts pays off over routed-only
/// loading in phase 2.
fn should_blind_prefetch_next_layer(next_t_layer: usize, min_t: usize) -> bool {
    next_t_layer >= min_t
}

/// Effective token count for one offloaded layer in a single-chunk prefill.
///
/// In `TailOnly` CED mode, decoder layers (`layer_idx >= ced_mid`, or any
/// layer once `decoder_phase` has started) process only the retained `tail`
/// rows; encoder layers process the full chunk `t`.
fn prefill_layer_effective_t(
    eff_mode: PrefillCedMode,
    decoder_phase: bool,
    layer_idx: usize,
    ced_mid: usize,
    t: usize,
    tail: usize,
) -> usize {
    if eff_mode == PrefillCedMode::TailOnly
        && (decoder_phase || layer_idx >= ced_mid)
    {
        tail
    } else {
        t
    }
}

/// Resolve the effective prefill staging bank size.
///
/// An explicit `BF_PREFILL_BANK_SLOTS` override is respected (clamped to
/// `[8, 256]`). Without an override, the default
/// [`DEFAULT_PREFILL_BANK_SLOTS`] is used, elevated when layer-major CED is
/// wanted to at least [`PREFILL_BANK_SLOTS_CED_AUTO_FLOOR`] (`128`, covering
/// decoder-tail cold-expert waves) and to `max_enc_non_res.min(192)` so
/// learned per-layer capacities never silently disable the CED superchunk
/// path. The result is capped at `256` and at `max_non_res` so no staging bank
/// allocates unused slots.
fn resolve_prefill_bank_slots(
    max_non_res: usize,
    max_enc_non_res: usize,
    env_override: Option<usize>,
    ced_auto_floor_wanted: bool,
) -> usize {
    let configured = match env_override {
        Some(value) => value.clamp(PREFILL_BANK_SLOTS_MIN, PREFILL_BANK_SLOTS_MAX),
        None => {
            let default_slots = DEFAULT_PREFILL_BANK_SLOTS
                .clamp(PREFILL_BANK_SLOTS_MIN, PREFILL_BANK_SLOTS_MAX);
            if ced_auto_floor_wanted {
                let enc_needed = max_enc_non_res
                    .min(max_non_res)
                    .min(PREFILL_BANK_SLOTS_CED_AUTO_MAX);
                default_slots
                    .max(PREFILL_BANK_SLOTS_CED_AUTO_FLOOR)
                    .max(enc_needed)
                    .clamp(PREFILL_BANK_SLOTS_MIN, PREFILL_BANK_SLOTS_MAX)
            } else {
                default_slots
            }
        }
    };
    configured.min(max_non_res)
}

/// Whether decode-sized calls auto-drop any cached prefill staging pool
/// (`BF_DROP_PREFILL_STAGING=1`). Defaults to keeping it cached.
fn drop_prefill_staging_enabled() -> bool {
    static DROP: OnceLock<bool> = OnceLock::new();
    *DROP.get_or_init(|| {
        std::env::var("BF_DROP_PREFILL_STAGING").ok().as_deref() == Some("1")
    })
}

fn read_u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let b = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_f32_at(bytes: &[u8], offset: usize) -> Option<f32> {
    let b = bytes.get(offset..offset.checked_add(4)?)?;
    Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Parse `rows` sparse target rows out of the raw GPU buffer bytes.
///
/// `len` is clamped to `TARGET_SPARSE_P_N` (1024) per row and to the available
/// bytes in `ids_bytes` / `probs_bytes` so short or malformed buffers never
/// panic. Non-exact rows are still decoded (with their `exact_flags` entry set
/// to `false`) so callers can inspect them; callers must fall back to dense
/// logits whenever [`SparseTargetRows::all_exact`] is false.
pub(crate) fn parse_sparse_target_rows(
    ids_bytes: &[u8],
    probs_bytes: &[u8],
    len_bytes: &[u8],
    exact_bytes: &[u8],
    rows: usize,
) -> SparseTargetRows {
    if rows == 0 {
        return SparseTargetRows::default();
    }
    let mut out = SparseTargetRows {
        ids: Vec::with_capacity(rows),
        probs: Vec::with_capacity(rows),
        exact_flags: Vec::with_capacity(rows),
    };
    for row in 0..rows {
        let exact = read_u32_at(exact_bytes, row * 4).unwrap_or(0) != 0;
        let raw_len =
            read_u32_at(len_bytes, row * 4).unwrap_or(0) as usize;
        let base = row * TARGET_SPARSE_P_N * 4;
        let ids_avail = ids_bytes.len().saturating_sub(base) / 4;
        let probs_avail = probs_bytes.len().saturating_sub(base) / 4;
        let kept = raw_len
            .min(TARGET_SPARSE_P_N)
            .min(ids_avail)
            .min(probs_avail);
        let mut ids = Vec::with_capacity(kept);
        let mut probs = Vec::with_capacity(kept);
        for j in 0..kept {
            let off = base + j * 4;
            ids.push(read_u32_at(ids_bytes, off).unwrap_or(0));
            probs.push(read_f32_at(probs_bytes, off).unwrap_or(0.0) as f64);
        }
        out.ids.push(ids);
        out.probs.push(probs);
        out.exact_flags.push(exact);
    }
    out
}

fn read_scratch_sparse_target_rows(
    scratch: &LayerScratch,
    rows: usize,
) -> SparseTargetRows {
    parse_sparse_target_rows(
        scratch.sparse_target_ids.as_bytes(),
        scratch.sparse_target_probs.as_bytes(),
        scratch.sparse_target_len.as_bytes(),
        scratch.sparse_target_exact.as_bytes(),
        rows,
    )
}

fn append_sparse_rows(
    target: &mut Option<SparseTargetRows>,
    rows: SparseTargetRows,
) {
    match target {
        Some(existing) => {
            existing.ids.extend(rows.ids);
            existing.probs.extend(rows.probs);
            existing.exact_flags.extend(rows.exact_flags);
        }
        None => *target = Some(rows),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_sparse_target_extraction(
    kernels: &DeepSeekKernels,
    enc: &mut ComputeEncoder<'_>,
    logits: &Buffer,
    scratch: &LayerScratch,
    rows: usize,
    vocab_size: usize,
    filter: StochasticTargetFilter,
) {
    kernels.extract_target_topk_nucleus_f32(
        enc,
        logits,
        &scratch.sparse_target_ids,
        &scratch.sparse_target_probs,
        &scratch.sparse_target_len,
        &scratch.sparse_target_exact,
        rows as u32,
        vocab_size as u32,
        filter.temperature,
        filter.top_k,
        filter.top_p,
        filter.min_p,
    );
    enc.memory_barrier_buffers();
}

/// Decode the routed expert ids logged for `layer` from `spec_gate_log` into
/// `out` without allocating after warmup.
fn spec_routed_experts_into(
    scratch: &LayerScratch,
    layer: usize,
    r: usize,
    out: &mut Vec<u32>,
) {
    let start = layer * r * 4;
    let end = start + r * 4;
    let bytes = &scratch.spec_gate_log.as_bytes()[start..end];
    out.clear();
    out.extend(
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
    );
}

/// Deduplicate `routed` expert ids in first-occurrence order into `out`
/// without allocating after warmup.
fn dedup_expert_ids_into(routed: &[u32], out: &mut Vec<u16>) {
    const FAST_EXPERTS: usize = 384;
    out.clear();
    if routed.iter().all(|&e| (e as usize) < FAST_EXPERTS) {
        let mut seen = [false; FAST_EXPERTS];
        for &e in routed {
            let id = e as u16;
            let idx = id as usize;
            if !seen[idx] {
                seen[idx] = true;
                out.push(id);
            }
        }
    } else {
        for &e in routed {
            let id = e as u16;
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
}

/// Build the ordered warm-up expert list for one offloaded layer: ranked
/// `hot` experts first (filtered to valid ids and deduplicated), then padded
/// with remaining expert ids `0..num_experts` until `capacity` slots are filled.
fn fill_warm_expert_ids(hot: &[u16], num_experts: usize, capacity: usize) -> Vec<u16> {
    let limit = capacity.min(num_experts);
    let mut ids: Vec<u16> = Vec::with_capacity(limit);
    for &id in hot {
        if ids.len() >= limit {
            break;
        }
        if (id as usize) < num_experts && !ids.contains(&id) {
            ids.push(id);
        }
    }
    let mut candidate = 0usize;
    while ids.len() < limit && candidate < num_experts {
        let id = candidate as u16;
        if !ids.contains(&id) {
            ids.push(id);
        }
        candidate += 1;
    }
    ids
}

/// Row ids for `layer` covering exactly `t` tokens, when present.
fn engram_rows_for_layer<'a>(
    layer: &DeepSeekLayerWeights,
    engram_rows_by_layer: &'a [Vec<u64>],
    t: usize,
) -> Option<&'a [u64]> {
    let engram = layer.engram.as_ref()?;
    let table_idx = layer.engram_table_index?;
    let row_ids = engram_rows_by_layer.get(table_idx)?;
    let expected = t.checked_mul(engram.rows_per_token)?;
    if row_ids.len() < expected {
        return None;
    }
    Some(&row_ids[..expected])
}

/// Concatenate the exact expected Engram row-id slice for every chunk of a
/// superchunk into one flat vector, so a single deduplicated prefetch job can
/// cover all chunks of one Engram layer.
fn collect_superchunk_engram_rows(
    table_idx: usize,
    rows_per_token: usize,
    rows_by_chunk: &[Vec<Vec<u64>>],
    chunk_lens: &[usize],
) -> Option<Vec<u64>> {
    if rows_by_chunk.len() != chunk_lens.len() {
        return None;
    }
    let mut total_rows = 0usize;
    for &t_c in chunk_lens {
        total_rows = total_rows.checked_add(t_c.checked_mul(rows_per_token)?)?;
    }
    let mut out = Vec::with_capacity(total_rows);
    for (c, &t_c) in chunk_lens.iter().enumerate() {
        let expected = t_c.checked_mul(rows_per_token)?;
        let row_ids = rows_by_chunk.get(c)?.get(table_idx)?;
        if row_ids.len() < expected {
            return None;
        }
        out.extend_from_slice(&row_ids[..expected]);
    }
    Some(out)
}

/// Collect the superchunk-wide Engram row ids for `layer`, returning `None`
/// when the layer has no Engram table or its per-chunk rows are missing/short.
fn collect_superchunk_engram_rows_for_layer(
    layer: &DeepSeekLayerWeights,
    rows_by_chunk: &[Vec<Vec<u64>>],
    chunk_info: &[(usize, usize, usize)],
) -> Option<Vec<u64>> {
    let engram = layer.engram.as_ref()?;
    let table_idx = layer.engram_table_index?;
    let chunk_lens: Vec<usize> = chunk_info.iter().map(|&(_, _, t_c)| t_c).collect();
    collect_superchunk_engram_rows(
        table_idx,
        engram.rows_per_token,
        rows_by_chunk,
        &chunk_lens,
    )
}

/// Start an async Engram row prefetch for `layer` from the chunk's row ids,
/// returning `None` when the layer has no offloaded Engram table or no rows
/// are cache-missing.
fn start_engram_prefetch_for_layer(
    layer: &DeepSeekLayerWeights,
    engram_rows_by_layer: &[Vec<u64>],
    t: usize,
) -> Option<EngramPrefetchJob> {
    let row_ids = engram_rows_for_layer(layer, engram_rows_by_layer, t)?;
    layer.start_engram_prefetch(row_ids)
}

/// Start the next prefill chunk's Layer-1 Engram prefetch from explicit model
/// fields (kept separate from `&mut self` so callers holding an immutable
/// `self.device` borrow can still trigger it).
fn prefetch_next_chunk_engram_for_fields(
    layers: &[DeepSeekLayerWeights],
    engram_hasher: Option<&EngramHasher>,
    engram_token_map: Option<&[i64]>,
    pending: &mut Option<(usize, Vec<u64>, EngramPrefetchJob)>,
    next_tokens: &[u32],
    history_after_current: &[i64],
) {
    *pending = None;
    if next_tokens.is_empty() || !engram_prefetch_enabled() {
        return;
    }
    let Some(hasher) = engram_hasher else {
        return;
    };
    let Some(first_layer_idx) = layers
        .iter()
        .position(|layer| layer.engram_table_index.is_some())
    else {
        return;
    };
    let Some(layer) = layers.get(first_layer_idx) else {
        return;
    };
    let Some(engram) = layer.engram.as_ref() else {
        return;
    };
    let Some(table_idx) = layer.engram_table_index else {
        return;
    };
    let compressed = map_engram_tokens(next_tokens, engram_token_map);
    let (rows, _) =
        hasher.hash_tokens(&compressed, Some(history_after_current), None);
    let Some(row_ids) = rows.get(table_idx) else {
        return;
    };
    let expected = next_tokens.len().saturating_mul(engram.rows_per_token);
    if expected == 0 || row_ids.len() < expected {
        return;
    }
    let expected_row_ids = row_ids[..expected].to_vec();
    if let Some(job) = layer.start_engram_prefetch(&expected_row_ids) {
        *pending = Some((first_layer_idx, expected_row_ids, job));
    }
}

/// Cap a speculative command buffer's end layer so an active cold Engram
/// background prefetch at a high layer (e.g. Layer 14) overlaps with GPU
/// compute on the earlier layers.
///
/// A pending prefetch at Layer 1 is intentionally ignored as a split point:
/// Layer 0 alone is too short to hide the SSD read, so Layer 1 is joined
/// inline while a pending Layer 14 stays in flight for the `0..14` compute
/// window. When `l0` already equals the pending layer, there is nothing left
/// to split before it.
fn cap_spec_group_for_pending_engram(
    l0: usize,
    l1: usize,
    pending_layers: &[usize],
) -> usize {
    let mut capped = l1;
    for &layer in pending_layers {
        if layer >= 8 && layer > l0 && layer < capped {
            capped = layer;
        }
    }
    capped
}

/// Compute the end layer of a speculative command buffer given the currently
/// pending Engram prefetch layers.
///
/// Honors [`cap_spec_group_for_pending_engram`] directly so early Engram
/// layers (Layer 1, `< 8`) never force a tiny 1-layer command-buffer split
/// after Layer 0; callers join/stage Layer 1 before capping when `l0 == 0` so
/// Layer 14 is already queued and caps the first command buffer at `14`.
fn spec_group_end_for_pending_engram(
    l0: usize,
    l1: usize,
    pending_layers: &[usize],
) -> usize {
    cap_spec_group_for_pending_engram(l0, l1, pending_layers)
}

/// Engram layers to prelaunch before Layer 0 in decode and tree-verify paths.
///
/// Only the first active Engram layer (Layer 1) is launched upfront so it gets
/// the full Engram I/O worker pool during Layer 0. The next Engram layer
/// (Layer 14) is launched by [`prepare_engram_for_layer`] as soon as Layer 1
/// finishes staging, overlapping Layers 1..13 without contending with Layer 1.
fn initial_engram_prefetch_layers(engram_layers: &[usize]) -> &[usize] {
    engram_layers.get(..1).unwrap_or(&[])
}

/// Next Engram layer whose prefetch should start once `layer_idx` finishes
/// staging, or `None` when `layer_idx` is not an Engram layer, is the last
/// Engram layer, or its successor is already pending.
fn next_engram_layer_after(
    engram_layers: &[usize],
    layer_idx: usize,
    pending_layers: &[usize],
) -> Option<usize> {
    let pos = engram_layers.iter().position(|&l| l == layer_idx)?;
    let next_l = *engram_layers.get(pos + 1)?;
    if pending_layers.contains(&next_l) {
        None
    } else {
        Some(next_l)
    }
}

/// Which pending Engram prefetch job slot a layer-major CED superchunk step
/// joins before staging its chunk's Engram rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CedEngramJoin {
    /// No pending Engram job to join at this step.
    None,
    /// First Engram layer (`pos == 0`): join the per-chunk job in
    /// `pending_first_layer_job`.
    FirstLayerChunk,
    /// Later Engram layer (`pos >= 1`): join its single superchunk job in
    /// `pending_layer_jobs[pos]` at chunk 0.
    LayerSuperchunk,
}

/// What to prefetch immediately after joining the current step's job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CedEngramStart {
    /// Nothing to start.
    None,
    /// Start the next chunk of the first Engram layer (`pos == 0`) so it
    /// overlaps the current chunk's GPU compute.
    FirstLayerNextChunk,
    /// Start the next Engram layer's deduplicated cross-chunk superchunk
    /// prefetch so it overlaps the intervening encoder layers.
    NextLayerSuperchunk,
}

/// Pure scheduling decision for one `(engram layer position, chunk)` step of
/// a layer-major CED superchunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CedEngramStepPlan {
    join: CedEngramJoin,
    start: CedEngramStart,
}

/// Plan the Engram prefetch join/start actions for one superchunk step.
///
/// The first Engram layer (Layer 1, `pos == 0`) uses per-chunk pipelined
/// prefetching because it runs immediately after Layer 0; merging all chunks
/// into one blocking superchunk job there would stall the GPU for the whole
/// superchunk read. Its final chunk launches the next Engram layer's single
/// deduplicated superchunk job (Layer 14), which overlaps all intervening
/// layers (`L2..L13`) and is joined once at chunk 0; its chunks `1..k` then
/// hit 100% in the Engram row cache.
fn plan_ced_engram_step(
    pos: usize,
    chunk_idx: usize,
    num_chunks: usize,
    num_engram_layers: usize,
    prefetch_ok: bool,
) -> CedEngramStepPlan {
    if !prefetch_ok || num_chunks == 0 || num_engram_layers == 0 {
        return CedEngramStepPlan {
            join: CedEngramJoin::None,
            start: CedEngramStart::None,
        };
    }
    if pos == 0 {
        let start = if chunk_idx + 1 < num_chunks {
            CedEngramStart::FirstLayerNextChunk
        } else if num_engram_layers > 1 {
            CedEngramStart::NextLayerSuperchunk
        } else {
            CedEngramStart::None
        };
        CedEngramStepPlan {
            join: CedEngramJoin::FirstLayerChunk,
            start,
        }
    } else if chunk_idx == 0 {
        CedEngramStepPlan {
            join: CedEngramJoin::LayerSuperchunk,
            start: if pos + 1 < num_engram_layers {
                CedEngramStart::NextLayerSuperchunk
            } else {
                CedEngramStart::None
            },
        }
    } else {
        CedEngramStepPlan {
            join: CedEngramJoin::None,
            start: CedEngramStart::None,
        }
    }
}

/// Default token cap for one layer-major CED superchunk (`10 x 4,096` chunks).
pub const DEFAULT_CED_SUPERCHUNK_MAX_TOKENS: usize = 40_960;
/// Env var overriding the adaptive CED superchunk token cap.
pub const CED_SUPERCHUNK_MAX_TOKENS_ENV: &str = "BF_CED_SUPERCHUNK_MAX_TOKENS";
/// Granularity (and minimum) of the adaptive CED superchunk token cap.
const CED_SUPERCHUNK_CHUNK_TOKENS: usize = 4_096;
/// Maximum adaptive CED superchunk token cap (`16 x 4,096` chunks).
const CED_SUPERCHUNK_MAX_TOKENS_LIMIT: usize = 65_536;
/// Kill-switch env var: `BF_LAYER_MAJOR_CED=0` disables layer-major CED
/// superchunks and falls back to the chunk-outer loop.
const LAYER_MAJOR_CED_ENV: &str = "BF_LAYER_MAJOR_CED";
/// Env var enabling GPU-resident prefill expert dispatch in layer-major CED
/// superchunks (default ON; `BF_GPU_PREFILL_DISPATCH=0` falls back to CPU
/// route packing for A/B benchmarking).
pub const GPU_PREFILL_DISPATCH_ENV: &str = "BF_GPU_PREFILL_DISPATCH";
/// Maximum routed expert count supported by `v41_pack_routes_grouped`'s
/// threadgroup histogram buffers.
const GPU_PREFILL_MAX_EXPERTS: usize = 512;
/// Sentinel value in GPU `expert_to_slot` tables marking an expert absent from
/// a bank.
const EXPERT_SLOT_ABSENT: u32 = u32::MAX;

/// Parse `BF_GPU_PREFILL_DISPATCH` (default `true`; `"0"`, `"false"`, `"off"`,
/// `"no"` disable GPU-resident route packing).
pub fn parse_gpu_prefill_dispatch(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some("0") | Some("false") | Some("FALSE") | Some("off") | Some("OFF")
        | Some("no") | Some("NO") => false,
        _ => true,
    }
}

fn gpu_prefill_dispatch_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = std::env::var(GPU_PREFILL_DISPATCH_ENV).ok();
        parse_gpu_prefill_dispatch(raw.as_deref())
    })
}

/// Build the `[num_experts]` physical-slot lookup tables for the resident bank
/// and staged bank of an offloaded MoE layer.
///
/// Guarantees exact partitioning: every expert `e in 0..num_experts` is mapped
/// to EITHER its resident slot OR its staged slot (never both, and never
/// neither when `staged_map` covers all non-resident experts).
fn build_expert_slot_maps_from_fn<F>(
    num_experts: usize,
    resident_slot: F,
    staged_map: &HashMap<u16, usize>,
) -> Result<(Vec<u32>, Vec<u32>)>
where
    F: Fn(u16) -> Option<usize>,
{
    let mut res_slots = vec![EXPERT_SLOT_ABSENT; num_experts];
    let mut staged_slots = vec![EXPERT_SLOT_ABSENT; num_experts];
    for e in 0..num_experts {
        let id = e as u16;
        if let Some(slot) = resident_slot(id) {
            res_slots[e] = slot as u32;
        } else if let Some(&slot) = staged_map.get(&id) {
            staged_slots[e] = slot as u32;
        } else {
            bail!(
                "expert {e} is neither resident nor present in staging bank map"
            );
        }
    }
    Ok((res_slots, staged_slots))
}

/// Plan which chunks of the first Engram layer (Layer 1) are launched into the
/// sequential streaming prefetch pipeline before Layer 0 begins.
///
/// When chunk 0 was already launched by the previous superchunk's lookahead
/// (`reused_chunk0 == true`), the stream covers `1..num_chunks`; otherwise it
/// covers `0..num_chunks` with chunk 0 first so Layer 1 chunk 0 gets 100% of
/// the 96-worker NVMe pool (preserving the Wave 38B residency invariant).
fn plan_ced_engram_initial_stream_range(
    num_chunks: usize,
    reused_chunk0: bool,
) -> std::ops::Range<usize> {
    if reused_chunk0 {
        1.min(num_chunks)..num_chunks
    } else {
        0..num_chunks
    }
}

/// Parse `BF_CED_SUPERCHUNK_MAX_TOKENS` with the adaptive clamp/rounding
/// rules: default `40_960`, clamp to `[4_096, 65_536]`, and round down to a
/// multiple of `4_096` (minimum `4_096`).
pub fn parse_ced_superchunk_max_tokens(raw: Option<&str>) -> usize {
    let parsed = raw
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_CED_SUPERCHUNK_MAX_TOKENS);
    let clamped = parsed.clamp(
        CED_SUPERCHUNK_CHUNK_TOKENS,
        CED_SUPERCHUNK_MAX_TOKENS_LIMIT,
    );
    ((clamped / CED_SUPERCHUNK_CHUNK_TOKENS) * CED_SUPERCHUNK_CHUNK_TOKENS)
        .max(CED_SUPERCHUNK_CHUNK_TOKENS)
}

/// Adaptive token cap for one layer-major CED superchunk, read from
/// `BF_CED_SUPERCHUNK_MAX_TOKENS` (default `40_960`).
pub fn ced_superchunk_max_tokens() -> usize {
    parse_ced_superchunk_max_tokens(
        std::env::var(CED_SUPERCHUNK_MAX_TOKENS_ENV)
            .ok()
            .as_deref(),
    )
}

/// Adaptive maximum number of `chunk_size`-token chunks in one layer-major
/// CED superchunk.
pub fn ced_superchunk_max_chunks(chunk_size: usize) -> usize {
    (ced_superchunk_max_tokens() / chunk_size.max(1)).max(1)
}

/// One planned chunk of a prefill call in call-relative token coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefillChunkSpec {
    /// Start token offset within `tokens`.
    start: usize,
    /// End token offset within `tokens` (exclusive; `end > start`).
    end: usize,
    /// Effective CED mode for this chunk.
    eff_mode: PrefillCedMode,
    /// Number of trailing tokens processed by decoder layers `mid..N` when
    /// `eff_mode == PrefillCedMode::TailOnly`; equals `end - start` for `Off`
    /// and `0` for `SkipDecoder`.
    tail: usize,
}

/// One planned layer-major CED superchunk over a contiguous slice of
/// [`PrefillChunkSpec`] entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CedSuperchunk {
    /// Index of the first chunk in the call's chunk schedule.
    first_chunk: usize,
    /// Token offset (relative to the call's tokens) of the first chunk.
    start: usize,
    /// End token offset (relative to the call's tokens, exclusive) of the last
    /// chunk.
    end: usize,
    /// Number of chunks processed in this superchunk.
    chunks: usize,
    /// True when this superchunk includes the final `TailOnly` chunk and runs
    /// the decoder-tail pass inside the superchunk (so the encoder layers'
    /// cold experts are loaded exactly once for the whole call/group).
    fused_tail: bool,
}

/// Context/output handles for the fused final `TailOnly` decoder-tail pass
/// executed inside
/// [`DeepSeekV41Model::run_ced_layer_major_superchunk`].
struct CedTailDecoderCtx<'a> {
    capture_dspark: bool,
    hidden: Option<&'a Buffer>,
    greedy_only: bool,
    last_logit_only: bool,
    logits: &'a Buffer,
    stochastic_filter: Option<StochasticTargetFilter>,
    greedy_tokens: &'a mut Vec<u32>,
    sparse_target_parts: &'a mut Option<SparseTargetRows>,
    sparse_target_ok: &'a mut bool,
}

fn resolve_layer_major_ced(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(value)
            if value.eq_ignore_ascii_case("0")
                || value.eq_ignore_ascii_case("false")
                || value.eq_ignore_ascii_case("no")
                || value.eq_ignore_ascii_case("off") =>
        {
            false
        }
        _ => true,
    }
}

fn layer_major_ced_enabled() -> bool {
    resolve_layer_major_ced(std::env::var(LAYER_MAJOR_CED_ENV).ok().as_deref())
}

/// Plan the exact chunk spans and effective CED modes for a `TailOnly` prefill
/// of `total_t` tokens with chunk budget `chunk_size` and exact decoder
/// receptive-field tail `ced_tail`.
///
/// Guarantees that the final `min(total_t, ced_tail)` tokens ALWAYS run
/// contiguously through decoder layers `mid..N`:
/// - `total_t <= ced_tail`: every chunk runs `PrefillCedMode::Off` (no
///   `SkipDecoder` chunks, preserving any restored prefix-cache decoder
///   sliding-window KV entries).
/// - `total_t > ced_tail` and `chunk_size >= ced_tail`:
///   - `total_t <= chunk_size`: a single `TailOnly` chunk retaining `ced_tail`
///     decoder tokens.
///   - `total_t > chunk_size`: `n = ceil(total_t / chunk_size)` chunks where
///     all `n - 1` leading chunks are `SkipDecoder` and the final chunk runs
///     `TailOnly` on exactly `ced_tail` tokens. When the uniform last chunk
///     would be shorter than `ced_tail`, the boundary between chunks `n - 2`
///     and `n - 1` is adaptively pulled back to `total_t - ced_tail` so chunk
///     `n - 2` stays strictly within `1..chunk_size` and chunk `n - 1` has
///     exact length `ced_tail` (never adding an extra chunk and keeping
///     fused-tail superchunking active for all prompt lengths > `chunk_size`).
/// - `total_t > ced_tail` and `chunk_size < ced_tail`: uniform `chunk_size`
///   chunks where every chunk ending at or before `total_t - ced_tail` runs
///   `SkipDecoder` and all remaining chunks run full `Off` decoder mode,
///   covering at least `ced_tail` trailing tokens contiguously.
fn plan_ced_tail_only_chunks(
    total_t: usize,
    chunk_size: usize,
    ced_tail: usize,
) -> Vec<PrefillChunkSpec> {
    if total_t == 0 || chunk_size == 0 {
        return Vec::new();
    }
    let tail_tokens = ced_tail.max(1);

    if total_t <= tail_tokens {
        let mut chunks = Vec::with_capacity(total_t.div_ceil(chunk_size));
        let mut start = 0usize;
        while start < total_t {
            let end = start.saturating_add(chunk_size).min(total_t);
            chunks.push(PrefillChunkSpec {
                start,
                end,
                eff_mode: PrefillCedMode::Off,
                tail: end - start,
            });
            start = end;
        }
        return chunks;
    }

    if chunk_size >= tail_tokens {
        if total_t <= chunk_size {
            return vec![PrefillChunkSpec {
                start: 0,
                end: total_t,
                eff_mode: PrefillCedMode::TailOnly,
                tail: tail_tokens,
            }];
        }
        let n = total_t.div_ceil(chunk_size);
        let last_uniform_start = (n - 1) * chunk_size;
        let last_t = total_t - last_uniform_start;
        let mut chunks = Vec::with_capacity(n);
        if last_t >= tail_tokens {
            for c in 0..(n - 1) {
                let start = c * chunk_size;
                chunks.push(PrefillChunkSpec {
                    start,
                    end: start + chunk_size,
                    eff_mode: PrefillCedMode::SkipDecoder,
                    tail: 0,
                });
            }
            chunks.push(PrefillChunkSpec {
                start: last_uniform_start,
                end: total_t,
                eff_mode: PrefillCedMode::TailOnly,
                tail: tail_tokens,
            });
        } else {
            let final_start = total_t - tail_tokens;
            for c in 0..(n - 2) {
                let start = c * chunk_size;
                chunks.push(PrefillChunkSpec {
                    start,
                    end: start + chunk_size,
                    eff_mode: PrefillCedMode::SkipDecoder,
                    tail: 0,
                });
            }
            let penult_start = (n - 2) * chunk_size;
            chunks.push(PrefillChunkSpec {
                start: penult_start,
                end: final_start,
                eff_mode: PrefillCedMode::SkipDecoder,
                tail: 0,
            });
            chunks.push(PrefillChunkSpec {
                start: final_start,
                end: total_t,
                eff_mode: PrefillCedMode::TailOnly,
                tail: tail_tokens,
            });
        }
        return chunks;
    }

    let prefix_end = total_t - tail_tokens;
    let mut chunks = Vec::with_capacity(total_t.div_ceil(chunk_size));
    let mut start = 0usize;
    while start < total_t {
        let end = start.saturating_add(chunk_size).min(total_t);
        let (eff_mode, tail) = if end <= prefix_end {
            (PrefillCedMode::SkipDecoder, 0)
        } else {
            (PrefillCedMode::Off, end - start)
        };
        chunks.push(PrefillChunkSpec {
            start,
            end,
            eff_mode,
            tail,
        });
        start = end;
    }
    chunks
}

/// Plan the full chunk schedule for any prefill call.
fn plan_prefill_chunks(
    total_t: usize,
    chunk_size: usize,
    ced_enabled: bool,
    ced_mode: PrefillCedMode,
    ced_tail: usize,
) -> Vec<PrefillChunkSpec> {
    if total_t == 0 || chunk_size == 0 {
        return Vec::new();
    }
    if ced_enabled && ced_mode == PrefillCedMode::TailOnly {
        return plan_ced_tail_only_chunks(total_t, chunk_size, ced_tail);
    }
    let eff_mode = if ced_enabled && ced_mode == PrefillCedMode::SkipDecoder {
        PrefillCedMode::SkipDecoder
    } else {
        PrefillCedMode::Off
    };
    let mut chunks = Vec::with_capacity(total_t.div_ceil(chunk_size));
    let mut start = 0usize;
    while start < total_t {
        let end = start.saturating_add(chunk_size).min(total_t);
        let tail = if eff_mode == PrefillCedMode::SkipDecoder {
            0
        } else {
            end - start
        };
        chunks.push(PrefillChunkSpec {
            start,
            end,
            eff_mode,
            tail,
        });
        start = end;
    }
    chunks
}

/// Number of leading chunks that run in `PrefillCedMode::SkipDecoder` for a
/// `TailOnly` prefill of `total_t` tokens (`chunk_size` rows per chunk,
/// retaining `ced_tail` tail tokens for decoder layers `mid..N`).
#[cfg(test)]
fn ced_tail_only_skip_chunks(
    total_t: usize,
    chunk_size: usize,
    ced_tail: usize,
) -> usize {
    plan_ced_tail_only_chunks(total_t, chunk_size, ced_tail)
        .iter()
        .take_while(|c| c.eff_mode == PrefillCedMode::SkipDecoder)
        .count()
}

fn effective_max_ced_superchunk_chunks(max_tokens: usize, chunk_size: usize) -> usize {
    (max_tokens / chunk_size.max(1)).max(1)
}

fn greedy_skip_superchunk_sizes(
    skip_chunks: usize,
    max_chunks: usize,
) -> Vec<usize> {
    if skip_chunks < 2 || max_chunks < 2 {
        return Vec::new();
    }
    let mut sizes: Vec<usize> = Vec::new();
    let mut remaining = skip_chunks;
    while remaining >= 2 {
        let take = remaining.min(max_chunks);
        sizes.push(take);
        remaining -= take;
        if remaining == 1 {
            // Avoid a 1-chunk superchunk by peeling one chunk off the previous
            // block when possible; otherwise leave that chunk to the fallback
            // chunk-outer loop.
            if let Some(last) = sizes.last_mut()
                && *last >= 3
            {
                *last -= 1;
                sizes.push(2);
            }
            break;
        }
    }
    sizes
}

fn build_superchunks_from_sizes(
    chunks: &[PrefillChunkSpec],
    sizes: &[usize],
    fused_tail: bool,
) -> Vec<CedSuperchunk> {
    let mut plan = Vec::with_capacity(sizes.len());
    let mut chunk_idx = 0usize;
    let last = sizes.len().saturating_sub(1);
    for (i, &size) in sizes.iter().enumerate() {
        let start = chunks[chunk_idx].start;
        let end = chunks[chunk_idx + size - 1].end;
        plan.push(CedSuperchunk {
            first_chunk: chunk_idx,
            start,
            end,
            chunks: size,
            fused_tail: fused_tail && i == last,
        });
        chunk_idx += size;
    }
    plan
}

/// Partition `skip_chunks` consecutive `SkipDecoder` chunks into superchunks
/// of at least 2 and at most `max_tokens / chunk_size` chunks. Returns
/// `(first_chunk_token_offset, count)`.
///
/// A lone trailing skip chunk (only possible when `max_chunks == 2` and the
/// count is odd or the totals are capped) is left for the existing chunk-outer
/// loop rather than forcing an over-budget superchunk.
#[cfg(test)]
fn plan_superchunks_from_skip_count(
    skip_chunks: usize,
    chunk_size: usize,
    max_tokens: usize,
) -> Vec<(usize, usize)> {
    if skip_chunks < 2 || chunk_size == 0 {
        return Vec::new();
    }
    let max_chunks = effective_max_ced_superchunk_chunks(max_tokens, chunk_size);
    let sizes = greedy_skip_superchunk_sizes(skip_chunks, max_chunks);
    let mut plan = Vec::with_capacity(sizes.len());
    let mut chunk_idx = 0usize;
    for size in sizes {
        plan.push((chunk_idx * chunk_size, size));
        chunk_idx += size;
    }
    plan
}

fn plan_skip_superchunks_from_chunks(
    chunks: &[PrefillChunkSpec],
    skip_chunks: usize,
    chunk_size: usize,
    max_tokens: usize,
) -> Vec<CedSuperchunk> {
    if skip_chunks < 2 || chunk_size == 0 || chunks.len() < skip_chunks {
        return Vec::new();
    }
    let max_chunks = effective_max_ced_superchunk_chunks(max_tokens, chunk_size);
    let sizes = greedy_skip_superchunk_sizes(skip_chunks, max_chunks);
    build_superchunks_from_sizes(chunks, &sizes, false)
}

/// Partition `total_chunks` chunks into superchunk sizes in
/// `2..=max_group` (no lone trailing chunk). Returns `None` when no valid
/// partition exists (e.g. `max_group == 2` with an odd chunk count).
fn partition_superchunk_chunks(
    total_chunks: usize,
    max_group: usize,
) -> Option<Vec<usize>> {
    if total_chunks < 2 || max_group < 2 {
        return None;
    }
    let mut sizes = Vec::new();
    let mut remaining = total_chunks;
    while remaining > max_group {
        // Avoid leaving a final 1-chunk group by peeling one chunk off the
        // previous group when needed.
        let take = if remaining - max_group == 1 && max_group > 2 {
            max_group - 1
        } else {
            max_group
        };
        if take < 2 || remaining - take < 2 {
            return None;
        }
        sizes.push(take);
        remaining -= take;
    }
    if !(2..=max_group).contains(&remaining) {
        return None;
    }
    sizes.push(remaining);
    Some(sizes)
}

/// Plan layer-major `SkipDecoder` superchunks for a tail-only CED prefill.
///
/// Uses [`plan_ced_tail_only_chunks`] so every chunk before the final
/// `TailOnly` chunk is strictly `SkipDecoder` whenever `chunk_size >= ced_tail`
/// and `total_t > chunk_size`, allowing the trailing layer-major superchunk to
/// fuse the final `TailOnly` decoder-tail pass (`fused_tail = true`) without a
/// duplicate encoder cold-expert sweep. When `chunk_size < ced_tail` (or when
/// the total chunk count cannot be partitioned into groups of `2..=max_group`),
/// returns a superchunk plan over the strictly-`SkipDecoder` leading chunks
/// (leaving the trailing chunks to the chunk-outer loop). Returns an empty plan
/// when `BF_LAYER_MAJOR_CED=0` disables the optimization.
fn plan_ced_superchunks(
    total_t: usize,
    chunk_size: usize,
    ced_tail: usize,
    max_tokens: usize,
) -> Vec<CedSuperchunk> {
    if !layer_major_ced_enabled() || total_t == 0 || chunk_size == 0 {
        return Vec::new();
    }
    let max_group = effective_max_ced_superchunk_chunks(max_tokens, chunk_size);
    if max_group < 2 {
        return Vec::new();
    }
    let chunks = plan_ced_tail_only_chunks(total_t, chunk_size, ced_tail);
    let total_chunks = chunks.len();
    let skip_chunks = chunks
        .iter()
        .take_while(|c| c.eff_mode == PrefillCedMode::SkipDecoder)
        .count();
    if total_chunks >= 2
        && skip_chunks + 1 == total_chunks
        && chunks[total_chunks - 1].eff_mode == PrefillCedMode::TailOnly
        && chunks[total_chunks - 1].tail > 0
        && let Some(sizes) = partition_superchunk_chunks(total_chunks, max_group)
    {
        return build_superchunks_from_sizes(&chunks, &sizes, true);
    }
    plan_skip_superchunks_from_chunks(&chunks, skip_chunks, chunk_size, max_tokens)
}

/// Allocation plan for the per-chunk hidden (`h`) buffers of a CED
/// layer-major superchunk.
///
/// Chunk 0 reuses the caller-owned `scratch.h` buffer whenever it is large
/// enough, saving one full `[t_c, hc_mult, D]` BF16 allocation per superchunk
/// (168 MiB for a 4096-row chunk). Its `h_bufs[0]` slot holds a tiny
/// placeholder so `h_bufs` remains indexable by chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CedSuperchunkHPlan {
    /// Chunk 0 writes directly into the caller-owned `scratch.h` buffer.
    reuse_scratch_h0: bool,
    /// Chunks that receive a freshly allocated `[t_c, hc_mult, D]` BF16
    /// buffer (every chunk except a reused chunk 0).
    transient_h_allocs: usize,
    /// Chunk 0's `h_bufs` slot holds a tiny placeholder while `scratch.h` is
    /// in use.
    placeholder_h0: bool,
}

impl CedSuperchunkHPlan {
    /// Whether the layer-chunk loop must swap `scratch.h` with `h_bufs[c]`.
    fn swap_h_for_chunk(&self, c: usize) -> bool {
        !(self.reuse_scratch_h0 && c == 0)
    }
}

fn plan_ced_superchunk_h_buffers(
    scratch_h_bytes: usize,
    h_bytes_by_chunk: &[usize],
) -> CedSuperchunkHPlan {
    let reuse_scratch_h0 = h_bytes_by_chunk
        .first()
        .is_some_and(|&h0| scratch_h_bytes >= h0);
    let transient_h_allocs = h_bytes_by_chunk
        .iter()
        .enumerate()
        .filter(|&(c, _)| !(reuse_scratch_h0 && c == 0))
        .count();
    CedSuperchunkHPlan {
        reuse_scratch_h0,
        transient_h_allocs,
        placeholder_h0: reuse_scratch_h0,
    }
}

fn swap_ced_superchunk_h(
    scratch_h: &mut Buffer,
    h_bufs: &mut [Buffer],
    c: usize,
    plan: &CedSuperchunkHPlan,
) {
    if plan.swap_h_for_chunk(c) {
        std::mem::swap(scratch_h, &mut h_bufs[c]);
    }
}

/// Growth action for one pooled scratch buffer slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CedPoolSlotAction {
    /// Existing buffer is large enough and is reused as-is.
    Reuse,
    /// Buffer must be allocated (or grown) to at least this many bytes.
    Grow(usize),
}

fn plan_pool_slot_action(
    existing_len: Option<usize>,
    needed_bytes: usize,
) -> CedPoolSlotAction {
    let needed = needed_bytes.max(1);
    match existing_len {
        Some(len) if len >= needed => CedPoolSlotAction::Reuse,
        _ => CedPoolSlotAction::Grow(needed),
    }
}

/// Pure growth plan for the pooled per-chunk hidden (`h`) buffers.
///
/// Chunk 0 uses a 1-byte placeholder when it reuses the caller-owned
/// `scratch.h` buffer; every other chunk grows monotonically to its
/// `[t_c, hc_mult, D]` BF16 byte size.
fn plan_ced_superchunk_h_pool_growth(
    existing_lens: &[usize],
    h_bytes_by_chunk: &[usize],
    placeholder_h0: bool,
) -> Vec<CedPoolSlotAction> {
    h_bytes_by_chunk
        .iter()
        .enumerate()
        .map(|(c, &needed_bytes)| {
            let needed = if placeholder_h0 && c == 0 {
                1
            } else {
                needed_bytes
            };
            plan_pool_slot_action(existing_lens.get(c).copied(), needed)
        })
        .collect()
}

fn ensure_pool_buffer_slot(
    slots: &mut Vec<Buffer>,
    device: &Device,
    idx: usize,
    needed_bytes: usize,
) -> Result<()> {
    let needed = needed_bytes.max(1);
    if idx < slots.len() {
        if matches!(
            plan_pool_slot_action(Some(slots[idx].len()), needed),
            CedPoolSlotAction::Grow(_)
        ) {
            slots[idx] = device.new_buffer(needed)?;
        }
    } else {
        while slots.len() < idx {
            slots.push(device.new_buffer(1)?);
        }
        slots.push(device.new_buffer(needed)?);
    }
    Ok(())
}

/// Default number of CED superchunk chunks to pre-allocate during model load
/// (`5 × 4,096 = 20,480` tokens, eliminating the Turn-1 ~31.7 s macOS VM
/// page-reclaim stall on the first long prefill).
pub const DEFAULT_PREALLOC_CED_CHUNKS: usize = 5;
/// Upper clamp for `BF_PREALLOC_CED_CHUNKS` (`16 × 4,096 = 65,536` tokens).
pub const MAX_PREALLOC_CED_CHUNKS: usize = 16;

/// Resolve how many CED superchunk chunks to pre-allocate at model load time.
///
/// - Disabled (`0`) when `BF_PREALLOC_CED_SCRATCH=0` (`kill_switch == Some("0")`).
/// - Automatically skipped (`0`) on synthetic tiny models
///   (`num_hidden_layers < 8`) or when `prefill_staging` is absent (e.g.
///   distributed or all-resident models) so unit tests allocate nothing extra.
/// - Otherwise honors `BF_PREALLOC_CED_CHUNKS` (clamped to `0..=16`),
///   defaulting to [`DEFAULT_PREALLOC_CED_CHUNKS`] (`5`).
pub fn resolve_prealloc_ced_chunks(
    kill_switch: Option<&str>,
    env_chunks: Option<&str>,
    num_hidden_layers: usize,
    has_prefill_staging: bool,
) -> usize {
    if kill_switch.map(str::trim) == Some("0") {
        return 0;
    }
    if num_hidden_layers < 8 || !has_prefill_staging {
        return 0;
    }
    match env_chunks.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(0) => 0,
        Some(n) => n.min(MAX_PREALLOC_CED_CHUNKS),
        None => DEFAULT_PREALLOC_CED_CHUNKS,
    }
}

/// Estimated host RAM footprint per cached Engram row, including the 264-byte
/// payload (`ENGRAM_ROW_BYTES`) plus 4-way set metadata (`tags: u64`,
/// `valid`/`referenced`/`freq`: 3 B, set cursor: 0.25 B -> ~276 B).
pub const ENGRAM_CACHE_BYTES_PER_ROW: usize = ENGRAM_ROW_BYTES + 12;

/// Minimum estimated free UMA headroom required before auto-expanding the
/// distributed `EngramRowCache` beyond [`DEFAULT_ENGRAM_CACHE_ROWS`].
const ENGRAM_AUTO_MIN_FREE_BYTES: u64 = 32 * 1024 * 1024 * 1024;
/// Maximum total auto-allocated `EngramRowCache` budget across both Engram
/// tables on high-headroom distributed nodes (16 GiB total -> ~8 GiB/table).
const ENGRAM_AUTO_MAX_TOTAL_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Number of Engram tables across which the total cache budget is split.
const ENGRAM_AUTO_TABLE_COUNT: u64 = 2;

/// Resolve the per-table `EngramRowCache` row capacity.
///
/// - When `BF_ENGRAM_CACHE_MIB` (`env_mib`) is explicitly set, honors it
///   directly (total MiB split evenly across the 2 Engram tables; `0` disables).
/// - Otherwise, when `is_distributed && estimated_free_bytes >= 32 GiB`,
///   auto-allocates up to `16 GiB` total (capped at `25%` of
///   `estimated_free_bytes`), split evenly across the 2 Engram layers
///   (~8 GiB / ~30M hot rows per table on 2× 256 GB M5 Ultra).
/// - On single-node (`!is_distributed`) or tight RAM, preserves the exact
///   existing [`DEFAULT_ENGRAM_CACHE_ROWS`] budget unchanged.
pub fn resolve_engram_cache_rows(
    is_distributed: bool,
    estimated_free_bytes: u64,
    env_mib: Option<usize>,
    bytes_per_row: usize,
) -> usize {
    if let Some(mib) = env_mib {
        if mib == 0 || bytes_per_row == 0 {
            return 0;
        }
        let total_bytes = (mib as u64).saturating_mul(1024 * 1024);
        let per_table_bytes = total_bytes / ENGRAM_AUTO_TABLE_COUNT;
        return (per_table_bytes / bytes_per_row as u64) as usize;
    }
    if is_distributed && estimated_free_bytes >= ENGRAM_AUTO_MIN_FREE_BYTES && bytes_per_row > 0 {
        let total_budget = (estimated_free_bytes / 4).min(ENGRAM_AUTO_MAX_TOTAL_BYTES);
        let per_table_bytes = total_budget / ENGRAM_AUTO_TABLE_COUNT;
        let rows = (per_table_bytes / bytes_per_row as u64) as usize;
        return rows.max(DEFAULT_ENGRAM_CACHE_ROWS);
    }
    DEFAULT_ENGRAM_CACHE_ROWS
}

fn parallel_dspark_enabled_for(world_size: usize, env_val: Option<&str>) -> bool {
    world_size > 1 && env_val.map(str::trim) != Some("0")
}

/// Returns `true` when worker ranks (`rank > 0`) should also load the DSpark
/// drafter weights and full `dspark_head` so `c >= 2` concurrent streams can
/// draft in parallel across ranks (e.g., Stream 0 on Rank 0 and Stream 1 on
/// Rank 1 simultaneously).
///
/// Enabled when `world_size > 1` unless `BF_DIST_PARALLEL_DSPARK=0`.
pub fn parallel_dspark_enabled(world_size: usize) -> bool {
    let env_val = std::env::var("BF_DIST_PARALLEL_DSPARK").ok();
    parallel_dspark_enabled_for(world_size, env_val.as_deref())
}

/// Touch one byte per 4 KiB page (plus the final byte) of a Metal shared buffer
/// so macOS faults the backing physical pages during model boot instead of on
/// the first timed prefill superchunk.
fn touch_buffer_pages(buf: &mut Buffer) {
    let bytes = buf.as_bytes_mut();
    for i in (0..bytes.len()).step_by(4096) {
        bytes[i] = 0;
    }
    if let Some(last) = bytes.last_mut() {
        *last = 0;
    }
}

/// Fault pages of an `Arc<Buffer>` allocated by `SharedLayerState::ensure_idx_buffer`
/// on macOS (where `Buffer::as_mut_ptr` points to Metal `MTLStorageModeShared`
/// memory). No-op on non-macOS host stubs to preserve Rust aliasing rules.
fn touch_shared_buffer_pages(buf: &Arc<Buffer>) {
    #[cfg(target_os = "macos")]
    {
        let len = buf.len();
        if len == 0 {
            return;
        }
        let ptr = buf.as_mut_ptr();
        // SAFETY: `buf` is freshly allocated during single-threaded boot with
        // no in-flight GPU work; `ptr` points to `len` writable bytes of
        // `MTLStorageModeShared` memory.
        unsafe {
            let mut off = 0usize;
            while off < len {
                std::ptr::write_volatile(ptr.add(off), 0);
                off += 4096;
            }
            std::ptr::write_volatile(ptr.add(len - 1), 0);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = buf;
    }
}

/// Pre-allocate and fault all persistent Metal scratch buffers inside
/// [`CedSuperchunkScratch`] for `prealloc_chunks` chunks of `chunk_t` tokens
/// during model boot so Turn-1 CED superchunk setup pays zero large Metal
/// buffer allocations or VM page-reclaim stalls.
///
/// Returns the total byte count allocated across all scratch buffers.
#[allow(clippy::too_many_arguments)]
fn preallocate_ced_superchunk_scratch(
    ced_scratch: &mut CedSuperchunkScratch,
    device: &Device,
    cfg: &DeepSeekV41TextConfig,
    layers: &[DeepSeekLayerWeights],
    scratch: &LayerScratch,
    has_vision: bool,
    prealloc_chunks: usize,
    chunk_t: usize,
) -> Result<usize> {
    if prealloc_chunks == 0 || chunk_t == 0 {
        return Ok(0);
    }
    let d = cfg.hidden_size;
    let hc_mult = cfg.hc_mult;
    let topk_idx = cfg.index_topk.max(1);
    let ced_mid = layers.len() / 2;
    let mut total_bytes = 0usize;

    // 1. Per-chunk hidden (`h_bufs`), hyper-connection pre (`pre_bufs`), token
    //    staging (`tok_bufs`), and optional multimodal image masks.
    let h_bytes = chunk_t
        .checked_mul(hc_mult)
        .and_then(|v| v.checked_mul(d))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| anyhow!("CED prealloc hidden buffer size overflow"))?;
    let reuse_scratch_h0 = scratch.h.len() >= h_bytes;
    let pre_bytes = chunk_t
        .checked_mul(hc_mult)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| anyhow!("CED prealloc pre buffer size overflow"))?;
    let tok_bytes = chunk_t
        .checked_mul(4)
        .ok_or_else(|| anyhow!("CED prealloc tok buffer size overflow"))?;

    ced_scratch.h_bufs.reserve(prealloc_chunks);
    ced_scratch.pre_bufs.reserve(prealloc_chunks);
    ced_scratch.tok_bufs.reserve(prealloc_chunks);
    for c in 0..prealloc_chunks {
        let h_need = if reuse_scratch_h0 && c == 0 { 1 } else { h_bytes };
        ensure_pool_buffer_slot(&mut ced_scratch.h_bufs, device, c, h_need)?;
        touch_buffer_pages(&mut ced_scratch.h_bufs[c]);
        total_bytes = total_bytes.saturating_add(ced_scratch.h_bufs[c].len());

        ensure_pool_buffer_slot(&mut ced_scratch.pre_bufs, device, c, pre_bytes)?;
        touch_buffer_pages(&mut ced_scratch.pre_bufs[c]);
        total_bytes = total_bytes.saturating_add(ced_scratch.pre_bufs[c].len());

        ensure_pool_buffer_slot(&mut ced_scratch.tok_bufs, device, c, tok_bytes)?;
        touch_buffer_pages(&mut ced_scratch.tok_bufs[c]);
        total_bytes = total_bytes.saturating_add(ced_scratch.tok_bufs[c].len());

        if has_vision {
            ensure_pool_buffer_slot(&mut ced_scratch.image_mask_bufs, device, c, chunk_t)?;
            touch_buffer_pages(&mut ced_scratch.image_mask_bufs[c]);
            total_bytes = total_bytes.saturating_add(ced_scratch.image_mask_bufs[c].len());
        }
    }

    // 2. Per-chunk SharedLayerState index buffers (`c == 0` swaps with `self.shared`).
    while ced_scratch.shared_states.len() < prealloc_chunks {
        ced_scratch.shared_states.push(SharedLayerState::new());
    }
    for c in 1..prealloc_chunks {
        let idx_buf = ced_scratch.shared_states[c].ensure_idx_buffer(device, chunk_t, topk_idx)?;
        touch_shared_buffer_pages(&idx_buf);
        total_bytes = total_bytes.saturating_add(idx_buf.len());
    }

    // 3. Per-chunk precomputed RoPE tables matching `precompute_ced_chunk_rope_tables`.
    let enc_n = ced_mid.min(layers.len());
    let mut need_main = false;
    let mut need_comp_tok = false;
    let mut has_ratio1 = false;
    let mut comp_ratios: Vec<usize> = Vec::new();
    for layer in &layers[..enc_n] {
        if layer.attn_ratio == 0 {
            need_main = true;
        } else {
            need_comp_tok = true;
        }
        if layer.is_kv_source && layer.ratio > 0 {
            if layer.ratio == 1 {
                has_ratio1 = true;
            } else if !comp_ratios.contains(&layer.ratio) {
                comp_ratios.push(layer.ratio);
            }
        }
    }
    let row_bytes = (cfg.qk_rope_head_dim / 2).max(1) * 4;
    let token_rope_bytes = chunk_t.saturating_mul(row_bytes).max(1);
    while ced_scratch.chunk_rope.len() < prealloc_chunks {
        ced_scratch.chunk_rope.push(new_empty_rope_tables(device)?);
    }
    for table in ced_scratch.chunk_rope.iter_mut().take(prealloc_chunks) {
        if need_main {
            ensure_rope_pair_capacity(
                device,
                &mut table.cos_main,
                &mut table.sin_main,
                token_rope_bytes,
            )?;
            touch_buffer_pages(&mut table.cos_main);
            touch_buffer_pages(&mut table.sin_main);
            total_bytes = total_bytes
                .saturating_add(table.cos_main.len())
                .saturating_add(table.sin_main.len());
        }
        if need_comp_tok {
            ensure_rope_pair_capacity(
                device,
                &mut table.cos_comp_tok,
                &mut table.sin_comp_tok,
                token_rope_bytes,
            )?;
            touch_buffer_pages(&mut table.cos_comp_tok);
            touch_buffer_pages(&mut table.sin_comp_tok);
            total_bytes = total_bytes
                .saturating_add(table.cos_comp_tok.len())
                .saturating_add(table.sin_comp_tok.len());
        }
        table.comp.clear();
        for &ratio in &comp_ratios {
            // `+ 1` covers a carried-over `pending == 1` row without growing.
            let comp_rows = ((chunk_t + 1) / ratio).max(1);
            let comp_bytes = comp_rows.saturating_mul(row_bytes).max(1);
            let mut cos = device.new_buffer(comp_bytes)?;
            let mut sin = device.new_buffer(comp_bytes)?;
            touch_buffer_pages(&mut cos);
            touch_buffer_pages(&mut sin);
            total_bytes = total_bytes
                .saturating_add(cos.len())
                .saturating_add(sin.len());
            table.comp.push((ratio, cos, sin));
        }
        if has_ratio1 {
            let mut cos = device.new_buffer(token_rope_bytes)?;
            let mut sin = device.new_buffer(token_rope_bytes)?;
            touch_buffer_pages(&mut cos);
            touch_buffer_pages(&mut sin);
            total_bytes = total_bytes
                .saturating_add(cos.len())
                .saturating_add(sin.len());
            table.comp_r1 = Some((cos, sin));
        }
    }

    // 4. Double-buffered GPU prefill expert slot maps, indirect dispatch args,
    //    and Engram ping-pong staging buffer.
    let map_bytes = cfg.n_routed_experts.max(1).saturating_mul(4);
    for bank_idx in 0..2 {
        let res_buf = ensure_opt_buffer(
            &mut ced_scratch.res_slot_maps[bank_idx],
            device,
            map_bytes,
        )?;
        touch_buffer_pages(res_buf);
        total_bytes = total_bytes.saturating_add(res_buf.len());

        let staged_buf = ensure_opt_buffer(
            &mut ced_scratch.staged_slot_maps[bank_idx],
            device,
            map_bytes,
        )?;
        touch_buffer_pages(staged_buf);
        total_bytes = total_bytes.saturating_add(staged_buf.len());
    }
    let gate_up_ind = ensure_opt_buffer(&mut ced_scratch.indirect_gate_up, device, 16)?;
    touch_buffer_pages(gate_up_ind);
    total_bytes = total_bytes.saturating_add(gate_up_ind.len());

    let down_ind = ensure_opt_buffer(&mut ced_scratch.indirect_down, device, 16)?;
    touch_buffer_pages(down_ind);
    total_bytes = total_bytes.saturating_add(down_ind.len());

    let engram_alt_bytes = layers
        .iter()
        .take(enc_n)
        .filter_map(|layer| {
            let _ = layer.engram.as_ref()?;
            let idx = layer.engram_table_index.unwrap_or(0);
            scratch.engram_rows_by_table.get(idx).map(Buffer::len)
        })
        .max()
        .unwrap_or(0);
    if engram_alt_bytes > 0 {
        let alt_buf = ensure_opt_buffer(
            &mut ced_scratch.engram_alt_buf,
            device,
            engram_alt_bytes,
        )?;
        touch_buffer_pages(alt_buf);
        total_bytes = total_bytes.saturating_add(alt_buf.len());
    }

    Ok(total_bytes)
}

fn estimate_layer_weight_bytes(layer: &DeepSeekLayerWeights) -> u64 {
    let mut sum = 0u64;
    let add = |acc: &mut u64, buf: &Buffer| {
        *acc = acc.saturating_add(buf.len() as u64);
    };
    add(&mut sum, &layer.hc_attn.fn_w);
    add(&mut sum, &layer.hc_attn.base);
    add(&mut sum, &layer.hc_attn.scale);
    add(&mut sum, &layer.hc_ffn.fn_w);
    add(&mut sum, &layer.hc_ffn.base);
    add(&mut sum, &layer.hc_ffn.scale);
    add(&mut sum, &layer.attn_norm);
    add(&mut sum, &layer.ffn_norm);
    add(&mut sum, &layer.attn.attn_sink);
    add(&mut sum, &layer.attn.wq_a_w);
    add(&mut sum, &layer.attn.wq_a_s);
    add(&mut sum, &layer.attn.q_norm);
    add(&mut sum, &layer.attn.wq_b_w);
    add(&mut sum, &layer.attn.wq_b_s);
    add(&mut sum, &layer.attn.wkv_w);
    add(&mut sum, &layer.attn.wkv_s);
    add(&mut sum, &layer.attn.kv_norm);
    add(&mut sum, &layer.attn.wo_a_w);
    add(&mut sum, &layer.attn.wo_b_w);
    add(&mut sum, &layer.attn.wo_b_s);
    add(&mut sum, &layer.shared_experts.w1_w);
    add(&mut sum, &layer.shared_experts.w1_s);
    add(&mut sum, &layer.shared_experts.w3_w);
    add(&mut sum, &layer.shared_experts.w3_s);
    add(&mut sum, &layer.shared_experts.w2_w);
    add(&mut sum, &layer.shared_experts.w2_s);
    add(&mut sum, &layer.gate.weight);
    add(&mut sum, &layer.gate.bias);
    if let Some(b) = &layer.gate.bias_vl {
        add(&mut sum, b);
    }
    if let Some(c) = &layer.compressor {
        add(&mut sum, &c.norm);
        add(&mut sum, &c.wkv);
        if let Some(wg) = &c.wgate {
            add(&mut sum, wg);
        }
    }
    if let Some(ix) = &layer.indexer {
        add(&mut sum, &ix.wq_b_w);
        add(&mut sum, &ix.wq_b_s);
        add(&mut sum, &ix.weights_proj);
        if let Some(wk) = &ix.wk {
            add(&mut sum, wk);
        }
        if let Some(kn) = &ix.k_norm {
            add(&mut sum, kn);
        }
    }
    if let Some(eg) = &layer.engram {
        add(&mut sum, &eg.wkv_w);
        add(&mut sum, &eg.wkv_s);
        add(&mut sum, &eg.q_weight);
        add(&mut sum, &eg.k_weight);
    }
    match &layer.experts {
        LayerExpertStorage::AllResident {
            w1_w,
            w1_s,
            w3_w,
            w3_s,
            w2_w,
            w2_s,
            ..
        } => {
            add(&mut sum, w1_w);
            add(&mut sum, w1_s);
            add(&mut sum, w3_w);
            add(&mut sum, w3_s);
            add(&mut sum, w2_w);
            add(&mut sum, w2_s);
        }
        LayerExpertStorage::Offloaded(pool) => {
            let cap = pool.table().max_capacity() as u64;
            sum = sum.saturating_add(cap.saturating_mul(pool.layout().bytes_per_expert() as u64));
        }
    }
    sum
}

fn estimate_loaded_model_bytes(
    embed: &Buffer,
    final_norm: &Buffer,
    head: &Buffer,
    dspark_head: Option<&Buffer>,
    layers: &[DeepSeekLayerWeights],
    dspark: Option<&DSparkWeights>,
) -> u64 {
    let mut sum = (embed.len() as u64)
        .saturating_add(final_norm.len() as u64)
        .saturating_add(head.len() as u64);
    if let Some(dh) = dspark_head {
        sum = sum.saturating_add(dh.len() as u64);
    }
    for layer in layers {
        sum = sum.saturating_add(estimate_layer_weight_bytes(layer));
    }
    if let Some(ds) = dspark {
        sum = sum
            .saturating_add(ds.main_proj_w.len() as u64)
            .saturating_add(ds.main_proj_s.len() as u64)
            .saturating_add(ds.main_norm.len() as u64)
            .saturating_add(ds.final_norm.len() as u64)
            .saturating_add(ds.markov_embed.len() as u64)
            .saturating_add(ds.markov_head.len() as u64)
            .saturating_add(ds.confidence_proj.len() as u64);
        for layer in &ds.layers {
            sum = sum.saturating_add(estimate_layer_weight_bytes(layer));
        }
    }
    sum
}

/// Reusable scratch buffers for layer-major CED superchunks.
///
/// Retains per-chunk hidden (`h`), `pre`, token-id staging, shared index
/// state, and precomputed RoPE table buffers across consecutive superchunks
/// and across prefills. Buffers grow monotonically up to the active
/// `ced_superchunk_max_tokens()` cap so multi-superchunk prefills do not
/// reallocate hundreds of MiB of Metal buffers on every superchunk.
#[derive(Default)]
struct CedSuperchunkScratch {
    h_bufs: Vec<Buffer>,
    pre_bufs: Vec<Buffer>,
    tok_bufs: Vec<Buffer>,
    shared_states: Vec<SharedLayerState>,
    chunk_rope: Vec<CedChunkRopeTables>,
    /// Double-buffered `[num_experts]` u32 resident expert->slot maps
    /// (indexed by `bank_idx = j % 2`).
    res_slot_maps: [Option<Buffer>; 2],
    /// Double-buffered `[num_experts]` u32 staged expert->slot maps
    /// (indexed by `bank_idx = j % 2`).
    staged_slot_maps: [Option<Buffer>; 2],
    /// Indirect dispatch args for grouped gate_up (`3 * u32`, 16 bytes).
    indirect_gate_up: Option<Buffer>,
    /// Indirect dispatch args for grouped down (`3 * u32`, 16 bytes).
    indirect_down: Option<Buffer>,
    /// Alternate Engram row staging buffer for 2-slot ping-pong so chunk `c`
    /// CPU staging overlaps chunk `c-1` GPU compute on Engram layers.
    engram_alt_buf: Option<Buffer>,
    /// Per-chunk `[t_c]` u8 image placeholder masks (`1` for image tokens, `0`
    /// for text tokens) so pipelined multimodal superchunk dispatches never
    /// race on `LayerScratch::image_mask`.
    image_mask_bufs: Vec<Buffer>,
}

fn ensure_opt_buffer<'a>(
    slot: &'a mut Option<Buffer>,
    device: &Device,
    needed_bytes: usize,
) -> Result<&'a mut Buffer> {
    let needed = needed_bytes.max(1);
    let need_alloc = match slot.as_ref() {
        Some(buf) => matches!(
            plan_pool_slot_action(Some(buf.len()), needed),
            CedPoolSlotAction::Grow(_)
        ),
        None => true,
    };
    if need_alloc {
        *slot = Some(device.new_buffer(needed)?);
    }
    Ok(slot.as_mut().expect("buffer allocated above"))
}

/// One chunk's `embed_lookup_bf16` dispatch in the superchunk's single batched
/// embedding command buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CedSuperchunkEmbedDispatch {
    tok_start: usize,
    t_c: usize,
    /// `None` writes directly into `scratch.h` (chunk 0 reuse); `Some(c)`
    /// writes into `h_bufs[c]`.
    h_buf_index: Option<usize>,
}

fn plan_ced_superchunk_embeds(
    chunk_info: &[(usize, usize, usize)],
    reuse_scratch_h0: bool,
) -> Vec<CedSuperchunkEmbedDispatch> {
    chunk_info
        .iter()
        .enumerate()
        .map(|(c, &(tok_start, _, t_c))| CedSuperchunkEmbedDispatch {
            tok_start,
            t_c,
            h_buf_index: if reuse_scratch_h0 && c == 0 {
                None
            } else {
                Some(c)
            },
        })
        .collect()
}

fn start_ced_bank_load(
    staging: &mut PrefillStagingPool,
    layers: &[DeepSeekLayerWeights],
    store: &Option<SafetensorsStore>,
    layer_idx: usize,
    bank_idx: usize,
    cold: &[u16],
) -> Result<()> {
    if cold.is_empty() {
        return Ok(());
    }
    let store = store
        .as_ref()
        .ok_or_else(|| anyhow!("offloaded layer without store"))?;
    let pool = match &layers[layer_idx].experts {
        LayerExpertStorage::Offloaded(pool) => pool,
        LayerExpertStorage::AllResident { .. } => {
            bail!(
                "layer {} missing offloaded expert pool for CED superchunk",
                layers[layer_idx].cfg_layer_idx
            )
        }
    };
    staging.start_bank_load(
        bank_idx,
        layers[layer_idx].cfg_layer_idx,
        cold,
        pool.ranges(),
        store,
    )?;
    Ok(())
}

/// Per-superchunk Engram prefetch and zero-conflict overlay state.
struct CedSuperchunkEngramState {
    engram_layers: Vec<usize>,
    engram_prefetch_ok: bool,
    pending_first_layer_job: Option<EngramPrefetchJob>,
    first_layer_stream: Option<EngramChunkStreamPrefetch>,
    first_layer_stream_offset: usize,
    first_layer_overlays: Vec<EngramFlatRows>,
    pending_layer_flat_jobs: Vec<Option<EngramFlatPrefetchJob>>,
    layer_flat_overlays: Vec<Option<EngramFlatRows>>,
    superchunk_engram_rows: Vec<Option<Vec<u64>>>,
}

/// Flush accumulated temporary Engram overlays into the layer's 4-way cache
/// after its final chunk has been staged and submitted to the GPU, keeping
/// hot rows warm for subsequent prefills/decode without causing intra-superchunk
/// 4-way conflict evictions.
fn flush_ced_superchunk_engram_overlays(
    layer: &DeepSeekLayerWeights,
    state: &mut CedSuperchunkEngramState,
    layer_idx: usize,
) {
    let Some(pos) = state.engram_layers.iter().position(|&l| l == layer_idx) else {
        return;
    };
    if pos == 0 {
        state.first_layer_stream = None;
        for flat in state.first_layer_overlays.drain(..) {
            layer.insert_engram_prefetched_flat(&flat);
        }
    } else if let Some(flat) = state.layer_flat_overlays.get_mut(pos).and_then(Option::take) {
        layer.insert_engram_prefetched_flat(&flat);
    }
}

/// Join/stage one Engram layer for one chunk of a layer-major CED superchunk.
///
/// The first Engram layer (`pos == 0`, Layer 1) streams chunks `0..k`
/// sequentially in the background starting before Layer 0, so chunk 0 gets
/// 100% of the 96-worker NVMe pool (preserving Wave 38B) and chunks `1..k`
/// begin immediately during Layer 0 and overlap Layer 1 GPU compute with zero
/// inter-chunk gaps. Its final chunk launches the next Engram layer's single
/// deduplicated zero-copy superchunk prefetch (Layer 14), which overlaps all
/// intervening encoder layers (`L2..L13`). All prefetched rows are served from
/// temporary flat overlays before insertion into the 4-way cache, eliminating
/// intra-superchunk 4-way conflict evictions completely.
#[allow(clippy::too_many_arguments)]
fn prepare_ced_superchunk_engram_layer(
    layers: &[DeepSeekLayerWeights],
    scratch: &mut LayerScratch,
    layer_idx: usize,
    chunk_idx: usize,
    rows_by_chunk: &[Vec<Vec<u64>>],
    chunk_info: &[(usize, usize, usize)],
    state: &mut CedSuperchunkEngramState,
) -> Result<u64> {
    let t0 = std::time::Instant::now();
    let engram_pos = state.engram_layers.iter().position(|&l| l == layer_idx);
    if let Some(pos) = engram_pos {
        let plan = plan_ced_engram_step(
            pos,
            chunk_idx,
            chunk_info.len(),
            state.engram_layers.len(),
            state.engram_prefetch_ok,
        );
        match plan.join {
            CedEngramJoin::None => {}
            CedEngramJoin::FirstLayerChunk => {
                if chunk_idx == 0
                    && let Some(job) = state.pending_first_layer_job.take()
                {
                    layers[layer_idx].finish_engram_prefetch(job)?;
                } else if let Some(stream) = state.first_layer_stream.as_mut()
                    && chunk_idx >= state.first_layer_stream_offset
                {
                    let flat = stream
                        .finish_chunk(chunk_idx - state.first_layer_stream_offset)
                        .map_err(|err| anyhow!("engram chunk stream prefetch failed: {err}"))?;
                    if !flat.is_empty() {
                        state.first_layer_overlays.push(flat);
                    }
                } else if let Some(job) = state.pending_first_layer_job.take() {
                    layers[layer_idx].finish_engram_prefetch(job)?;
                }
            }
            CedEngramJoin::LayerSuperchunk => {
                if let Some(job) = state.pending_layer_flat_jobs[pos].take() {
                    let flat = job
                        .finish()
                        .map_err(|err| anyhow!("engram superchunk prefetch failed: {err}"))?;
                    if !flat.is_empty() {
                        state.layer_flat_overlays[pos] = Some(flat);
                    }
                }
            }
        }
        match plan.start {
            CedEngramStart::None => {}
            CedEngramStart::FirstLayerNextChunk => {
                // Sequential stream already prefetches chunks `0..k` back-to-back.
                // Only fall back to starting `next_c` individually if no stream is active.
                if state.first_layer_stream.is_none() {
                    let next_c = chunk_idx + 1;
                    if let (Some(&(_, _, next_t)), Some(next_rows)) =
                        (chunk_info.get(next_c), rows_by_chunk.get(next_c))
                        && let Some(rows) =
                            engram_rows_for_layer(&layers[layer_idx], next_rows, next_t)
                        && let Some(job) = layers[layer_idx].start_engram_prefetch(rows)
                    {
                        state.pending_first_layer_job = Some(job);
                    }
                }
            }
            CedEngramStart::NextLayerSuperchunk => {
                if let Some(&next_l) = state.engram_layers.get(pos + 1)
                    && let Some(rows) = state
                        .superchunk_engram_rows
                        .get(pos + 1)
                        .and_then(|rows| rows.as_deref())
                    && let Some(job) = layers[next_l].start_engram_prefetch_flat(rows)
                {
                    state.pending_layer_flat_jobs[pos + 1] = Some(job);
                }
            }
        }
    }
    if let Some(engram) = layers[layer_idx].engram.as_ref() {
        let table_idx = layers[layer_idx].engram_table_index.unwrap_or(0);
        let current_rows = rows_by_chunk.get(chunk_idx).ok_or_else(|| {
            anyhow!("missing engram rows for chunk {chunk_idx} at layer {layer_idx}")
        })?;
        let row_ids = current_rows.get(table_idx).ok_or_else(|| {
            anyhow!("missing engram rows for table {table_idx} at layer {layer_idx}")
        })?;
        let t = chunk_info
            .get(chunk_idx)
            .map(|&(_, _, t_c)| t_c)
            .unwrap_or(0);
        let expected = t * engram.rows_per_token;
        if row_ids.len() < expected {
            bail!(
                "engram row ids length {} < expected {}",
                row_ids.len(),
                expected
            );
        }
        let overlays: Vec<&EngramFlatRows> = match engram_pos {
            Some(0) => state.first_layer_overlays.iter().collect(),
            Some(pos) => state
                .layer_flat_overlays
                .get(pos)
                .and_then(Option::as_ref)
                .into_iter()
                .collect(),
            None => Vec::new(),
        };
        scratch.stage_engram_rows_with_overlays(
            table_idx,
            engram,
            &row_ids[..expected],
            &overlays,
        )?;
    }
    Ok(t0.elapsed().as_micros() as u64)
}

#[allow(clippy::too_many_arguments)]
fn maybe_prefetch_superchunk_lookahead_engram(
    layers: &[DeepSeekLayerWeights],
    engram_hasher: Option<&EngramHasher>,
    engram_token_map: Option<&[i64]>,
    pending: &mut Option<(usize, Vec<u64>, EngramPrefetchJob)>,
    next_chunk_tokens: Option<&[u32]>,
    last_chunk_t: usize,
    history_after_last: &[i64],
    engram_prefetch_enabled: bool,
) {
    if last_chunk_t <= 1 || !engram_prefetch_enabled {
        return;
    }
    if let Some(next_tokens) = next_chunk_tokens {
        prefetch_next_chunk_engram_for_fields(
            layers,
            engram_hasher,
            engram_token_map,
            pending,
            next_tokens,
            history_after_last,
        );
    }
}

fn write_ced_grouped_routes(
    scratch: &mut LayerScratch,
    num_groups: usize,
    ge: &[u32],
    gc: &[u32],
    gt: &[u32],
    gr: &[u32],
    grouped32: bool,
) {
    let n4 = num_groups * 4;
    scratch.grp_expert.as_bytes_mut()[..n4]
        .copy_from_slice(bytemuck::cast_slice(ge));
    scratch.grp_count.as_bytes_mut()[..n4]
        .copy_from_slice(bytemuck::cast_slice(gc));
    let width = if grouped32 { 32 } else { 8 };
    let nbytes = num_groups * width * 4;
    scratch.grp_tokens.as_bytes_mut()[..nbytes]
        .copy_from_slice(bytemuck::cast_slice(gt));
    scratch.grp_routes.as_bytes_mut()[..nbytes]
        .copy_from_slice(bytemuck::cast_slice(gr));
}

#[allow(clippy::too_many_arguments)]
fn encode_ced_grouped_experts(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    scratch: &LayerScratch,
    use_grouped32: bool,
    t: u32,
    topk: u32,
    swiglu_limit: f32,
    inter: u32,
    d: u32,
    e: u32,
    num_groups: u32,
    packed: bool,
    w1_w: &Buffer,
    w1_s: &Buffer,
    w3_w: &Buffer,
    w3_s: &Buffer,
    w2_w: &Buffer,
    w2_s: &Buffer,
    include_combine: bool,
) {
    if use_grouped32 {
        encode_expert_gate_up_grouped32(
            enc,
            kernels,
            &scratch.xq,
            w1_w,
            w1_s,
            w3_w,
            w3_s,
            &scratch.grp_expert,
            &scratch.grp_count,
            &scratch.grp_tokens,
            &scratch.grp_routes,
            &scratch.gate_w,
            &scratch.routed_gate_up,
            t,
            inter,
            d,
            e,
            num_groups,
            swiglu_limit,
            packed,
        );
        enc.memory_barrier_buffers();
        encode_expert_down_grouped32(
            enc,
            kernels,
            &scratch.routed_gate_up,
            w2_w,
            w2_s,
            &scratch.grp_expert,
            &scratch.grp_count,
            &scratch.grp_routes,
            &scratch.routed_down,
            d,
            inter,
            e,
            num_groups,
            packed,
        );
    } else {
        encode_expert_gate_up_grouped(
            enc,
            kernels,
            &scratch.xq,
            w1_w,
            w1_s,
            w3_w,
            w3_s,
            &scratch.grp_expert,
            &scratch.grp_count,
            &scratch.grp_tokens,
            &scratch.grp_routes,
            &scratch.gate_w,
            &scratch.routed_gate_up,
            t,
            inter,
            d,
            e,
            num_groups,
            swiglu_limit,
            packed,
        );
        enc.memory_barrier_buffers();
        encode_expert_down_grouped(
            enc,
            kernels,
            &scratch.routed_gate_up,
            w2_w,
            w2_s,
            &scratch.grp_expert,
            &scratch.grp_count,
            &scratch.grp_routes,
            &scratch.routed_down,
            d,
            inter,
            e,
            num_groups,
            packed,
        );
    }
    enc.memory_barrier_buffers();
    if include_combine {
        kernels.moe_combine_hc_post_bf16(
            enc,
            &scratch.routed_down,
            &scratch.shared_out,
            &scratch.h,
            &scratch.mix_post,
            &scratch.mix_comb,
            &scratch.h,
            t,
            topk,
            d,
        );
        enc.memory_barrier_buffers();
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_ced_grouped_experts_indirect(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    scratch: &LayerScratch,
    use_grouped32: bool,
    t: u32,
    topk: u32,
    swiglu_limit: f32,
    inter: u32,
    d: u32,
    e: u32,
    max_groups: u32,
    packed: bool,
    w1_w: &Buffer,
    w1_s: &Buffer,
    w3_w: &Buffer,
    w3_s: &Buffer,
    w2_w: &Buffer,
    w2_s: &Buffer,
    indirect_gate_up: &Buffer,
    indirect_down: &Buffer,
    include_combine: bool,
) {
    if use_grouped32 {
        encode_expert_gate_up_grouped32_indirect(
            enc,
            kernels,
            &scratch.xq,
            w1_w,
            w1_s,
            w3_w,
            w3_s,
            &scratch.grp_expert,
            &scratch.grp_count,
            &scratch.grp_tokens,
            &scratch.grp_routes,
            &scratch.gate_w,
            &scratch.routed_gate_up,
            indirect_gate_up,
            t,
            inter,
            d,
            e,
            max_groups,
            swiglu_limit,
            packed,
        );
        enc.memory_barrier_buffers();
        encode_expert_down_grouped32_indirect(
            enc,
            kernels,
            &scratch.routed_gate_up,
            w2_w,
            w2_s,
            &scratch.grp_expert,
            &scratch.grp_count,
            &scratch.grp_routes,
            &scratch.routed_down,
            indirect_down,
            d,
            inter,
            e,
            max_groups,
            packed,
        );
    } else {
        encode_expert_gate_up_grouped_indirect(
            enc,
            kernels,
            &scratch.xq,
            w1_w,
            w1_s,
            w3_w,
            w3_s,
            &scratch.grp_expert,
            &scratch.grp_count,
            &scratch.grp_tokens,
            &scratch.grp_routes,
            &scratch.gate_w,
            &scratch.routed_gate_up,
            indirect_gate_up,
            t,
            inter,
            d,
            e,
            max_groups,
            swiglu_limit,
            packed,
        );
        enc.memory_barrier_buffers();
        encode_expert_down_grouped_indirect(
            enc,
            kernels,
            &scratch.routed_gate_up,
            w2_w,
            w2_s,
            &scratch.grp_expert,
            &scratch.grp_count,
            &scratch.grp_routes,
            &scratch.routed_down,
            indirect_down,
            d,
            inter,
            e,
            max_groups,
            packed,
        );
    }
    enc.memory_barrier_buffers();
    if include_combine {
        kernels.moe_combine_hc_post_bf16(
            enc,
            &scratch.routed_down,
            &scratch.shared_out,
            &scratch.h,
            &scratch.mix_post,
            &scratch.mix_comb,
            &scratch.h,
            t,
            topk,
            d,
        );
        enc.memory_barrier_buffers();
    }
}

/// GPU-resident MoE phase 2 for one layer-major CED superchunk chunk:
/// encodes resident + staged GPU route packing, indirect grouped gate_up/down,
/// and `moe_combine_hc_post_bf16` directly into the active encoder with zero
/// CPU readback and zero mid-layer `wait_until_completed()`.
#[allow(clippy::too_many_arguments)]
fn encode_ced_layer_major_phase2_gpu(
    enc: &mut ComputeEncoder<'_>,
    layer: &DeepSeekLayerWeights,
    cfg: &DeepSeekV41TextConfig,
    kernels: &DeepSeekKernels,
    scratch: &LayerScratch,
    t: usize,
    bank: Option<&StagingBank>,
    res_slot_map_buf: &Buffer,
    staged_slot_map_buf: &Buffer,
    indirect_gate_up: &Buffer,
    indirect_down: &Buffer,
) -> Result<()> {
    if t == 0 {
        return Ok(());
    }
    let pool = match &layer.experts {
        LayerExpertStorage::Offloaded(pool) => pool,
        LayerExpertStorage::AllResident { .. } => {
            bail!(
                "CED layer-major GPU phase2 requires offloaded experts (layer {})",
                layer.cfg_layer_idx
            )
        }
    };
    let topk = layer.topk;
    let r = t * topk;
    let num_experts = cfg.n_routed_experts;
    let d = cfg.hidden_size as u32;
    let inter = cfg.moe_intermediate_size as u32;
    let use_grouped32 = kernels.has_nax() && t >= 32 && d % 32 == 0 && inter % 32 == 0;
    let (max_per_group, grid_x_gate_up, grid_x_down) =
        kernels.grouped_indirect_grid_dims(use_grouped32, t as u32, inter, d);
    let max_groups = if use_grouped32 {
        scratch.max_group32_capacity.min(scratch.max_group_capacity)
    } else {
        scratch.max_group_capacity
    };
    let worst_groups = (r / max_per_group as usize + num_experts).min(r);
    if worst_groups > max_groups {
        bail!(
            "worst-case GPU grouped route count {worst_groups} exceeds scratch capacity {max_groups} (layer {})",
            layer.cfg_layer_idx
        );
    }
    let packed = pool.layout().use_packed_scales;
    let pool_e = pool.table().max_capacity() as u32;

    // Bank A: resident experts.
    kernels.v41_pack_routes_grouped(
        enc,
        &scratch.gate_idx,
        res_slot_map_buf,
        &scratch.grp_expert,
        &scratch.grp_count,
        &scratch.grp_tokens,
        &scratch.grp_routes,
        indirect_gate_up,
        indirect_down,
        r as u32,
        topk as u32,
        num_experts as u32,
        max_per_group,
        grid_x_gate_up,
        grid_x_down,
        max_groups as u32,
    );
    enc.memory_barrier_buffers();
    encode_ced_grouped_experts_indirect(
        enc,
        kernels,
        scratch,
        use_grouped32,
        t as u32,
        topk as u32,
        cfg.swiglu_limit,
        inter,
        d,
        pool_e,
        max_groups as u32,
        packed,
        pool.w1_w(),
        pool.w1_s(),
        pool.w3_w(),
        pool.w3_s(),
        pool.w2_w(),
        pool.w2_s(),
        indirect_gate_up,
        indirect_down,
        bank.is_none(),
    );

    // Bank B: staged cold experts (if any).
    if let Some(bank) = bank {
        kernels.v41_pack_routes_grouped(
            enc,
            &scratch.gate_idx,
            staged_slot_map_buf,
            &scratch.grp_expert,
            &scratch.grp_count,
            &scratch.grp_tokens,
            &scratch.grp_routes,
            indirect_gate_up,
            indirect_down,
            r as u32,
            topk as u32,
            num_experts as u32,
            max_per_group,
            grid_x_gate_up,
            grid_x_down,
            max_groups as u32,
        );
        enc.memory_barrier_buffers();
        encode_ced_grouped_experts_indirect(
            enc,
            kernels,
            scratch,
            use_grouped32,
            t as u32,
            topk as u32,
            cfg.swiglu_limit,
            inter,
            d,
            bank.bank_slots() as u32,
            max_groups as u32,
            packed,
            bank.w1_w(),
            bank.w1_s(),
            bank.w3_w(),
            bank.w3_s(),
            bank.w2_w(),
            bank.w2_s(),
            indirect_gate_up,
            indirect_down,
            true,
        );
    }
    Ok(())
}

/// Upper bound for the stack-allocated expert-id membership bitmap.
const STACK_EXPERT_MEMBERSHIP_LIMIT: usize = 512;

/// Expert-id membership set with a zero-allocation stack bitmap for the
/// common `< 512` expert range and a heap `HashSet` fallback for larger ids.
struct ExpertMembership {
    table: [bool; STACK_EXPERT_MEMBERSHIP_LIMIT],
    overflow: Option<HashSet<u16>>,
}

impl ExpertMembership {
    fn new(ids: &[u16]) -> Self {
        let mut table = [false; STACK_EXPERT_MEMBERSHIP_LIMIT];
        let mut overflow = None;
        for &id in ids {
            let idx = id as usize;
            if idx < STACK_EXPERT_MEMBERSHIP_LIMIT {
                table[idx] = true;
            } else {
                overflow
                    .get_or_insert_with(HashSet::new)
                    .insert(id);
            }
        }
        Self { table, overflow }
    }

    fn contains(&self, id: u16) -> bool {
        let idx = id as usize;
        if idx < STACK_EXPERT_MEMBERSHIP_LIMIT {
            self.table[idx]
        } else {
            self.overflow
                .as_ref()
                .is_some_and(|set| set.contains(&id))
        }
    }
}

/// Per-chunk RoPE tables precomputed once for a layer-major CED superchunk so
/// every encoder layer reuses them instead of rebuilding `sin/cos` tables on
/// each of the `ced_mid × k` layer-chunk iterations.
struct CedChunkRopeTables {
    cos_main: Buffer,
    sin_main: Buffer,
    cos_comp_tok: Buffer,
    sin_comp_tok: Buffer,
    /// `(ratio, cos, sin)` tables for ratio > 1 KV-source encoder layers.
    comp: Vec<(usize, Buffer, Buffer)>,
    /// Ratio-1 KV-source table, when an encoder layer is ratio 1.
    comp_r1: Option<(Buffer, Buffer)>,
}

fn ensure_rope_pair_capacity(
    device: &Device,
    cos: &mut Buffer,
    sin: &mut Buffer,
    needed_bytes: usize,
) -> Result<()> {
    let needed = needed_bytes.max(1);
    if matches!(
        plan_pool_slot_action(Some(cos.len()), needed),
        CedPoolSlotAction::Grow(_)
    ) {
        *cos = device.new_buffer(needed)?;
    }
    if matches!(
        plan_pool_slot_action(Some(sin.len()), needed),
        CedPoolSlotAction::Grow(_)
    ) {
        *sin = device.new_buffer(needed)?;
    }
    Ok(())
}

fn new_empty_rope_tables(device: &Device) -> Result<CedChunkRopeTables> {
    Ok(CedChunkRopeTables {
        cos_main: device.new_buffer(1)?,
        sin_main: device.new_buffer(1)?,
        cos_comp_tok: device.new_buffer(1)?,
        sin_comp_tok: device.new_buffer(1)?,
        comp: Vec::new(),
        comp_r1: None,
    })
}

/// Precompute the per-chunk RoPE tables for every chunk in a layer-major CED
/// superchunk once, before the `0..ced_mid` layer loop, reusing and growing
/// the caller-owned `pool` across superchunks/prefills.
fn precompute_ced_chunk_rope_tables(
    device: &Device,
    cfg: &DeepSeekV41TextConfig,
    layers: &[DeepSeekLayerWeights],
    kv_caches: &[LayerKvCache],
    ced_mid: usize,
    chunk_info: &[(usize, usize, usize)],
    pool: &mut Vec<CedChunkRopeTables>,
) -> Result<()> {
    let enc_n = ced_mid.min(layers.len()).min(kv_caches.len());
    let mut need_main = false;
    let mut need_comp_tok = false;
    let mut has_ratio1 = false;
    let mut comp_ratios: Vec<usize> = Vec::new();
    for layer in &layers[..enc_n] {
        if layer.attn_ratio == 0 {
            need_main = true;
        } else {
            need_comp_tok = true;
        }
        if layer.is_kv_source && layer.ratio > 0 {
            if layer.ratio == 1 {
                has_ratio1 = true;
            } else if !comp_ratios.contains(&layer.ratio) {
                comp_ratios.push(layer.ratio);
            }
        }
    }

    // Compressed-KV cache state per ratio before the first superchunk chunk.
    // Every KV-source layer of a given ratio advances in lockstep through the
    // encoder chunks (chunk 0..k-1 run sequentially per layer).
    let mut r1_comp_len = if has_ratio1 {
        let i = (0..enc_n)
            .find(|&i| layers[i].is_kv_source && layers[i].ratio == 1)
            .ok_or_else(|| {
                anyhow!("missing ratio-1 KV-source layer in CED encoder")
            })?;
        Some(kv_caches[i].comp_len)
    } else {
        None
    };
    let mut comp_states: Vec<(usize, usize, usize)> =
        Vec::with_capacity(comp_ratios.len());
    for &ratio in &comp_ratios {
        let i = (0..enc_n)
            .find(|&i| layers[i].is_kv_source && layers[i].ratio == ratio)
            .ok_or_else(|| {
                anyhow!("missing ratio-{ratio} KV-source layer in CED encoder")
            })?;
        comp_states.push((
            ratio,
            kv_caches[i].comp_len,
            kv_caches[i].pending_len.min(1),
        ));
    }

    while pool.len() < chunk_info.len() {
        pool.push(new_empty_rope_tables(device)?);
    }
    let row_bytes = (cfg.qk_rope_head_dim / 2).max(1) * 4;
    for (chunk_idx, &(_, abs_start, t_c)) in chunk_info.iter().enumerate() {
        let table = &mut pool[chunk_idx];
        let positions: Vec<i64> = (0..t_c as i64)
            .map(|i| abs_start as i64 + i)
            .collect();
        let token_bytes = positions.len().saturating_mul(row_bytes).max(1);
        if need_main {
            ensure_rope_pair_capacity(
                device,
                &mut table.cos_main,
                &mut table.sin_main,
                token_bytes,
            )?;
            fill_rope_table(
                &mut table.cos_main,
                &mut table.sin_main,
                &positions,
                false,
                cfg,
            )?;
        } else {
            ensure_rope_pair_capacity(
                device,
                &mut table.cos_main,
                &mut table.sin_main,
                1,
            )?;
        }
        if need_comp_tok {
            ensure_rope_pair_capacity(
                device,
                &mut table.cos_comp_tok,
                &mut table.sin_comp_tok,
                token_bytes,
            )?;
            fill_rope_table(
                &mut table.cos_comp_tok,
                &mut table.sin_comp_tok,
                &positions,
                true,
                cfg,
            )?;
        } else {
            ensure_rope_pair_capacity(
                device,
                &mut table.cos_comp_tok,
                &mut table.sin_comp_tok,
                1,
            )?;
        }
        if table.comp.len() != comp_states.len() {
            table.comp.truncate(comp_states.len());
            while table.comp.len() < comp_states.len() {
                let ratio = comp_states[table.comp.len()].0;
                table.comp.push((
                    ratio,
                    device.new_buffer(1)?,
                    device.new_buffer(1)?,
                ));
            }
        }
        for (state, (ratio_slot, cos, sin)) in
            comp_states.iter_mut().zip(table.comp.iter_mut())
        {
            let (ratio, comp_len, pending) = *state;
            if *ratio_slot != ratio {
                *ratio_slot = ratio;
                *cos = device.new_buffer(1)?;
                *sin = device.new_buffer(1)?;
            }
            let total = pending + t_c;
            let n_new = total / ratio;
            let comp_positions: Vec<i64> = (0..n_new)
                .map(|j| ((comp_len + j) * ratio) as i64)
                .collect();
            ensure_rope_pair_capacity(
                device,
                cos,
                sin,
                comp_positions.len().saturating_mul(row_bytes).max(1),
            )?;
            fill_rope_table(cos, sin, &comp_positions, true, cfg)?;
            state.1 = comp_len + n_new;
            state.2 = total % ratio;
        }
        if let Some(comp_len) = r1_comp_len.as_mut() {
            let n_new = t_c;
            let comp_positions: Vec<i64> =
                (0..n_new).map(|j| (*comp_len + j) as i64).collect();
            if table.comp_r1.is_none() {
                table.comp_r1 =
                    Some((device.new_buffer(1)?, device.new_buffer(1)?));
            }
            let (cos, sin) = table.comp_r1.as_mut().unwrap();
            ensure_rope_pair_capacity(
                device,
                cos,
                sin,
                comp_positions.len().saturating_mul(row_bytes).max(1),
            )?;
            fill_rope_table(cos, sin, &comp_positions, true, cfg)?;
            *comp_len += n_new;
        } else {
            table.comp_r1 = None;
        }
    }
    Ok(())
}

/// Toggle the chunk's precomputed RoPE tables into/out of the shared
/// [`LayerScratch`] buffers. Calling this twice with the same layer restores
/// the scratch buffers (the GPU only reads the tables during encode).
fn swap_ced_rope_tables(
    scratch: &mut LayerScratch,
    tables: &mut CedChunkRopeTables,
    layer_ratio: usize,
    layer_is_kv_source: bool,
) {
    std::mem::swap(&mut scratch.cos_main, &mut tables.cos_main);
    std::mem::swap(&mut scratch.sin_main, &mut tables.sin_main);
    std::mem::swap(&mut scratch.cos_comp_tok, &mut tables.cos_comp_tok);
    std::mem::swap(&mut scratch.sin_comp_tok, &mut tables.sin_comp_tok);
    if layer_is_kv_source && layer_ratio == 1 {
        if let Some((cos, sin)) = tables.comp_r1.as_mut() {
            std::mem::swap(&mut scratch.cos_comp_r1, cos);
            std::mem::swap(&mut scratch.sin_comp_r1, sin);
        }
    } else if layer_is_kv_source && layer_ratio > 1 {
        for (ratio, cos, sin) in tables.comp.iter_mut() {
            if *ratio == layer_ratio {
                std::mem::swap(&mut scratch.cos_comp, cos);
                std::mem::swap(&mut scratch.sin_comp, sin);
                break;
            }
        }
    }
}

/// Staged MoE phase 2 for one layer-major CED superchunk chunk using an
/// already-loaded staging bank (no per-chunk re-fetch from SSD).
#[allow(clippy::too_many_arguments)]
fn encode_ced_layer_major_phase2(
    queue: &CommandQueue,
    layer: &mut DeepSeekLayerWeights,
    cfg: &DeepSeekV41TextConfig,
    kernels: &DeepSeekKernels,
    scratch: &mut LayerScratch,
    t: usize,
    bank: Option<&StagingBank>,
    exp_to_slot: &HashMap<u16, usize>,
) -> Result<u64> {
    if t == 0 {
        return Ok(0);
    }
    let topk = layer.topk;
    let r = t * topk;
    let gate_idx: Vec<u32> = {
        let bytes = &scratch.gate_idx.as_bytes()[..r * 4];
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let unique = dedup_expert_ids(&gate_idx);
    let d = cfg.hidden_size as u32;
    let inter = cfg.moe_intermediate_size as u32;
    let use_grouped32 = kernels.has_nax() && t >= 32 && d % 32 == 0 && inter % 32 == 0;
    let (misses, hit_routes, pool_e, packed) = {
        let pool = match &mut layer.experts {
            LayerExpertStorage::Offloaded(pool) => pool,
            LayerExpertStorage::AllResident { .. } => {
                bail!(
                    "CED layer-major phase2 requires offloaded experts (layer {})",
                    layer.cfg_layer_idx
                )
            }
        };
        let mut hits: Vec<u16> = Vec::with_capacity(unique.len());
        let mut misses: Vec<u16> = Vec::with_capacity(unique.len());
        for &e in &unique {
            if pool.slot_for(e).is_some() {
                hits.push(e);
            } else {
                misses.push(e);
            }
        }
        pool.record_prefill_routed_experts(&gate_idx);
        let packed = pool.layout().use_packed_scales;
        let pool_e = pool.table().max_capacity() as u32;
        let hit_set = ExpertMembership::new(&hits);
        let mut hit_routes: Vec<(u32, u32, u32)> = Vec::with_capacity(r);
        for (orig_route, &raw) in gate_idx.iter().enumerate() {
            let e = raw as u16;
            if hit_set.contains(e) {
                let slot = pool.slot_for(e).ok_or_else(|| {
                    anyhow!(
                        "offloaded expert {e} not resident during CED staged prefill (layer {})",
                        layer.cfg_layer_idx
                    )
                })?;
                hit_routes.push((
                    (orig_route / topk) as u32,
                    orig_route as u32,
                    slot as u32,
                ));
            }
        }
        (misses, hit_routes, pool_e, packed)
    };
    let mut miss_routes: Vec<(u32, u32, u32)> = Vec::with_capacity(r);
    if !misses.is_empty() {
        if bank.is_none() {
            bail!(
                "missing staging bank for CED layer-major cold experts (layer {})",
                layer.cfg_layer_idx
            );
        }
        let miss_set = ExpertMembership::new(&misses);
        for (orig_route, &raw) in gate_idx.iter().enumerate() {
            let e = raw as u16;
            if miss_set.contains(e) {
                let slot = *exp_to_slot.get(&e).ok_or_else(|| {
                    anyhow!(
                        "staged expert {e} missing from bank map (layer {})",
                        layer.cfg_layer_idx
                    )
                })?;
                miss_routes.push((
                    (orig_route / topk) as u32,
                    orig_route as u32,
                    slot as u32,
                ));
            }
        }
    }
    let max_groups = if use_grouped32 {
        scratch.max_group32_capacity
    } else {
        scratch.max_group_capacity
    };
    let mut gpu_us = 0u64;
    if !hit_routes.is_empty() {
        let (num_groups, ge, gc, gt, gr) = if use_grouped32 {
            pack_routes_into_groups32(&hit_routes)
        } else {
            pack_routes_into_groups(&hit_routes)
        };
        if num_groups > max_groups {
            bail!(
                "grouped route count {num_groups} exceeds scratch capacity {max_groups} (layer {})",
                layer.cfg_layer_idx
            );
        }
        if num_groups > 0 {
            write_ced_grouped_routes(
                scratch,
                num_groups,
                &ge,
                &gc,
                &gt,
                &gr,
                use_grouped32,
            );
            let include_combine = miss_routes.is_empty();
            let cb = queue.new_command_buffer()?;
            {
                let mut enc = cb.new_compute_encoder()?;
                let pool = match &layer.experts {
                    LayerExpertStorage::Offloaded(pool) => pool,
                    LayerExpertStorage::AllResident { .. } => unreachable!(),
                };
                encode_ced_grouped_experts(
                    &mut enc,
                    kernels,
                    scratch,
                    use_grouped32,
                    t as u32,
                    topk as u32,
                    cfg.swiglu_limit,
                    inter,
                    d,
                    pool_e,
                    num_groups as u32,
                    packed,
                    pool.w1_w(),
                    pool.w1_s(),
                    pool.w3_w(),
                    pool.w3_s(),
                    pool.w2_w(),
                    pool.w2_s(),
                    include_combine,
                );
                enc.end();
            }
            let t0 = std::time::Instant::now();
            cb.commit();
            cb.wait_until_completed()?;
            gpu_us += t0.elapsed().as_micros() as u64;
        }
    }
    if !miss_routes.is_empty() {
        let bank = bank.ok_or_else(|| {
            anyhow!(
                "missing staging bank for CED layer-major cold experts (layer {})",
                layer.cfg_layer_idx
            )
        })?;
        let (num_groups, ge, gc, gt, gr) = if use_grouped32 {
            pack_routes_into_groups32(&miss_routes)
        } else {
            pack_routes_into_groups(&miss_routes)
        };
        if num_groups == 0 {
            bail!(
                "staged CED prefill batch for layer {} produced no routes",
                layer.cfg_layer_idx
            );
        }
        if num_groups > max_groups {
            bail!(
                "grouped route count {num_groups} exceeds scratch capacity {max_groups} (layer {})",
                layer.cfg_layer_idx
            );
        }
        write_ced_grouped_routes(
            scratch,
            num_groups,
            &ge,
            &gc,
            &gt,
            &gr,
            use_grouped32,
        );
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            encode_ced_grouped_experts(
                &mut enc,
                kernels,
                scratch,
                use_grouped32,
                t as u32,
                topk as u32,
                cfg.swiglu_limit,
                inter,
                d,
                bank.bank_slots() as u32,
                num_groups as u32,
                packed,
                bank.w1_w(),
                bank.w1_s(),
                bank.w3_w(),
                bank.w3_s(),
                bank.w2_w(),
                bank.w2_s(),
                true,
            );
            enc.end();
        }
        let t0 = std::time::Instant::now();
        cb.commit();
        cb.wait_until_completed()?;
        gpu_us += t0.elapsed().as_micros() as u64;
    }
    Ok(gpu_us)
}

/// Join any Engram prefetch jobs still pending at the end of a chunk,
/// returning the total blocking wait time in microseconds.
fn drain_pending_engram_jobs(
    layers: &[DeepSeekLayerWeights],
    pending_engram_jobs: &mut Vec<(usize, EngramPrefetchJob)>,
) -> Result<u64> {
    if pending_engram_jobs.is_empty() {
        return Ok(0);
    }
    let t0 = std::time::Instant::now();
    while let Some((layer_idx, job)) = pending_engram_jobs.pop() {
        layers[layer_idx].finish_engram_prefetch(job)?;
    }
    Ok(t0.elapsed().as_micros() as u64)
}

/// Whether `prepare_engram_for_layer` can skip re-staging a layer's Engram
/// rows because the current chunk/step already staged that table (for example
/// via the post-commit lookahead) and no prefetch job is pending for the layer.
fn should_skip_engram_stage(
    table_idx: usize,
    staged_mask: u8,
    has_pending_job: bool,
) -> bool {
    !has_pending_job && table_idx < 2 && (staged_mask & (1u8 << table_idx)) != 0
}

/// Mark `table_idx` as staged in the per-chunk `staged_mask` bitmask.
fn mark_engram_staged(staged_mask: &mut u8, table_idx: usize) {
    if table_idx < 2 {
        *staged_mask |= 1u8 << table_idx;
    }
}

/// Finish any matching pending Engram prefetch before layer `layer_idx`
/// encodes, optionally start the next active Engram layer's prefetch (for
/// prefill chunks that do not pre-launch all Engram layers), and stage the
/// current layer's rows into scratch. Returns host wait/staging time in
/// microseconds (never includes time spent streaming in the background).
///
/// `staged_engram_mask` tracks which of the two per-table scratch staging
/// buffers have already been populated during the current chunk/step so a
/// post-commit lookahead `prepare_engram_for_layer(next_layer, ...)` call is
/// not repeated when the main layer loop reaches `next_layer` in the same
/// chunk. The caller must reset the mask to 0 at the start of every chunk or
/// tree-verify step.
#[allow(clippy::too_many_arguments)]
fn prepare_engram_for_layer(
    layers: &[DeepSeekLayerWeights],
    scratch: &mut LayerScratch,
    layer_idx: usize,
    engram_layers: &[usize],
    engram_rows_by_layer: &[Vec<u64>],
    t: usize,
    pending_engram_jobs: &mut Vec<(usize, EngramPrefetchJob)>,
    prefetch_next: bool,
    staged_engram_mask: &mut u8,
) -> Result<u64> {
    let t0 = std::time::Instant::now();
    let has_pending_job = pending_engram_jobs
        .iter()
        .any(|(layer, _)| *layer == layer_idx);
    let engram_table_idx = layers[layer_idx]
        .engram
        .as_ref()
        .map(|_| layers[layer_idx].engram_table_index.unwrap_or(0));
    if let Some(table_idx) = engram_table_idx
        && should_skip_engram_stage(table_idx, *staged_engram_mask, has_pending_job)
    {
        // A post-commit lookahead already joined this layer's prefetch,
        // launched the next Engram layer's prefetch, and staged its rows into
        // scratch during the current chunk/step: skip re-locking the Engram
        // cache and copying the rows again.
        return Ok(t0.elapsed().as_micros() as u64);
    }
    if engram_layers.contains(&layer_idx) {
        if let Some(job_pos) = pending_engram_jobs
            .iter()
            .position(|(layer, _)| *layer == layer_idx)
        {
            let (pending_layer, job) = pending_engram_jobs.remove(job_pos);
            layers[pending_layer].finish_engram_prefetch(job)?;
        }
        if prefetch_next {
            let pending_layers: Vec<usize> = pending_engram_jobs
                .iter()
                .map(|(layer, _)| *layer)
                .collect();
            if let Some(next_l) =
                next_engram_layer_after(engram_layers, layer_idx, &pending_layers)
                && let Some(job) = start_engram_prefetch_for_layer(
                    &layers[next_l],
                    engram_rows_by_layer,
                    t,
                )
            {
                pending_engram_jobs.push((next_l, job));
            }
        }
    }
    if let Some(engram) = &layers[layer_idx].engram {
        let table_idx = layers[layer_idx].engram_table_index.unwrap_or(0);
        let row_ids = engram_rows_by_layer.get(table_idx).ok_or_else(|| {
            anyhow!("missing engram rows for table {table_idx} at layer {layer_idx}")
        })?;
        let expected = t * engram.rows_per_token;
        if row_ids.len() < expected {
            bail!(
                "engram row ids length {} < expected {}",
                row_ids.len(),
                expected
            );
        }
        scratch.stage_engram_rows(table_idx, engram, &row_ids[..expected])?;
        mark_engram_staged(staged_engram_mask, table_idx);
    }
    Ok(t0.elapsed().as_micros() as u64)
}

/// Smoothly shrink `spec_group_size` after a miss fallback. Indirect-mode
/// speculative groups keep a floor of 8 layers (or `n_layers` for small models)
/// so each cold-burst command buffer only encodes a short window while still
/// preserving mid-CB hardware abort with zero rollback.
fn shrink_spec_group_size(
    spec_group_size: &mut usize,
    miss_streak: &mut u32,
    n_layers: usize,
) {
    *miss_streak = miss_streak.saturating_add(1);
    let max_group = n_layers.max(1);
    let floor = 8.min(max_group);
    let halved = (*spec_group_size / 2).max(1);
    *spec_group_size = halved.max(floor).min(max_group);
}

/// Compute the slice of a chunk's DSpark hidden rows that decoder-target
/// layers actually wrote and that falls inside the retained CED `TailOnly`
/// output window.
///
/// Returns `(source_row_start, dest_row_start, rows)` in call-level token
/// coordinates. Only rows in this range may be copied from the scratch hidden
/// buffer; this prevents copying uninitialized rows when a multi-chunk
/// `TailOnly` call ends with a small final chunk whose effective mode flips to
/// `Off` (or when an intermediate chunk is `SkipDecoder`).
fn ced_hidden_copy_span(
    ced_enabled: bool,
    ced_mode: PrefillCedMode,
    eff_mode: PrefillCedMode,
    chunk_start: usize,
    t: usize,
    tail: usize,
    total_t: usize,
    tail_out_rows: usize,
) -> Option<(usize, usize, usize)> {
    if !(ced_enabled && ced_mode == PrefillCedMode::TailOnly)
        || t == 0
        || total_t == 0
        || tail_out_rows == 0
    {
        return None;
    }
    let capture_end = chunk_start.checked_add(t)?;
    let capture_start = match eff_mode {
        PrefillCedMode::Off => chunk_start,
        PrefillCedMode::TailOnly => {
            let tail = tail.min(t);
            if tail == 0 {
                return None;
            }
            capture_end - tail
        }
        PrefillCedMode::SkipDecoder => return None,
    };
    let window_start = total_t.saturating_sub(tail_out_rows);
    let row_start = capture_start.max(window_start);
    let row_end = capture_end.min(total_t);
    if row_start >= row_end {
        return None;
    }
    let dst_row = row_start - window_start;
    let rows = row_end - row_start;
    if dst_row.checked_add(rows)? > tail_out_rows {
        return None;
    }
    Some((row_start, dst_row, rows))
}

/// Accept either `&ResidencyPlan` or `Option<&ResidencyPlan>` in
/// [`DeepSeekV41Model::load`].
pub trait AsResidencyPlan<'a> {
    fn as_plan(self) -> Option<&'a ResidencyPlan>;
}

impl<'a> AsResidencyPlan<'a> for Option<&'a ResidencyPlan> {
    fn as_plan(self) -> Option<&'a ResidencyPlan> {
        self
    }
}

impl<'a> AsResidencyPlan<'a> for &'a ResidencyPlan {
    fn as_plan(self) -> Option<&'a ResidencyPlan> {
        Some(self)
    }
}

/// Maximum token/row count eligible for Single-CB Fast-Sync distributed execution.
/// Larger cold-prefill chunks (`t > 256`) stay on the multi-CB path where the
/// AllReduce payload can take tens of milliseconds and CB sync overhead is negligible.
const DIST_FAST_SYNC_MAX_ROWS: usize = 256;

/// Default GPU spin-loop iteration cap (~2.2 s on Apple M5 Ultra, safely below
/// macOS's 5 s GPU watchdog while orders of magnitude above any RDMA/TCP AllReduce).
const DIST_FAST_SYNC_DEFAULT_MAX_ITERS: u32 = 15_000_000;

/// Safety host-side spin-wait timeout per sync point.
const DIST_FAST_SYNC_HOST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

fn dist_fast_sync_enabled_for(t: usize, env_val: Option<&str>, is_macos: bool) -> bool {
    is_macos && t > 0 && t <= DIST_FAST_SYNC_MAX_ROWS && env_val != Some("0")
}

/// Returns true when Single-CB Fast-Sync distributed execution should be used
/// for `t` tokens/rows. Enabled by default on macOS for `1 <= t <= 256` unless
/// `BF_DIST_FAST_SYNC=0`.
pub fn dist_fast_sync_enabled(t: usize) -> bool {
    let env_val = std::env::var("BF_DIST_FAST_SYNC").ok();
    dist_fast_sync_enabled_for(t, env_val.as_deref(), cfg!(target_os = "macos"))
}

fn dist_fast_sync_enabled_with_override(t: usize, override_val: Option<bool>) -> bool {
    match override_val {
        Some(false) => false,
        Some(true) => cfg!(target_os = "macos") && t > 0 && t <= DIST_FAST_SYNC_MAX_ROWS,
        None => dist_fast_sync_enabled(t),
    }
}

fn dist_fast_sync_max_iters() -> u32 {
    std::env::var("BF_DIST_FAST_SYNC_MAX_ITERS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DIST_FAST_SYNC_DEFAULT_MAX_ITERS)
}

#[inline(always)]
fn fast_sync_host_barrier() {
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

/// Host-side coordinator for Single-CB Fast-Sync distributed execution.
///
/// Records each GPU->CPU->GPU `dist_fast_sync_fence` point into a single open
/// Metal `CommandBuffer` + `ComputeEncoder`, then commits once and runs the
/// volatile spin-wait + FP32 AllReduce loop across all layers before waiting
/// on the `CommandBuffer` once.
struct FastSyncHostRunner {
    sync_elems: Vec<usize>,
    max_iters: u32,
}

impl FastSyncHostRunner {
    fn new(expected_syncs: usize) -> Self {
        Self {
            sync_elems: Vec::with_capacity(expected_syncs),
            max_iters: dist_fast_sync_max_iters(),
        }
    }

    fn reset_buffers(scratch: &mut LayerScratch) -> Result<()> {
        if scratch.fast_sync_gpu_seq.len() < 4
            || scratch.fast_sync_cpu_seq.len() < 4
            || scratch.fast_sync_timeout.len() < 4
        {
            bail!("fast-sync scratch buffers were not allocated for distributed execution");
        }
        // SAFETY: All three scratch buffers are 64-byte unified-memory Metal
        // buffers with >= 4-byte alignment; CB has not been committed yet.
        unsafe {
            std::ptr::write_volatile(scratch.fast_sync_gpu_seq.as_mut_ptr() as *mut u32, 0);
            std::ptr::write_volatile(scratch.fast_sync_cpu_seq.as_mut_ptr() as *mut u32, 0);
            std::ptr::write_volatile(scratch.fast_sync_timeout.as_mut_ptr() as *mut u32, 0);
        }
        fast_sync_host_barrier();
        Ok(())
    }

    fn encode_fence(
        &mut self,
        enc: &mut ComputeEncoder<'_>,
        kernels: &DeepSeekKernels,
        scratch: &LayerScratch,
        elem_count: usize,
    ) {
        let target = (self.sync_elems.len() + 1) as u32;
        enc.memory_barrier_buffers();
        kernels.dist_fast_sync_fence(
            enc,
            &scratch.fast_sync_gpu_seq,
            &scratch.fast_sync_cpu_seq,
            &scratch.fast_sync_timeout,
            target,
            self.max_iters,
        );
        enc.memory_barrier_buffers();
        self.sync_elems.push(elem_count);
    }

    fn commit_and_run(
        &self,
        cb: CommandBuffer,
        dist: &DistributedContext,
        scratch: &mut LayerScratch,
    ) -> Result<()> {
        Self::reset_buffers(scratch)?;

        let gpu_seq_ptr = scratch.fast_sync_gpu_seq.as_ptr() as *const u32;
        let cpu_seq_ptr = scratch.fast_sync_cpu_seq.as_mut_ptr() as *mut u32;
        let timeout_ptr = scratch.fast_sync_timeout.as_mut_ptr() as *mut u32;

        let abort_gpu = |target: u32| {
            // SAFETY: Coherent shared-memory control words; writing timeout_flag
            // and u32::MAX releases any spinning GPU fence immediately.
            unsafe {
                std::ptr::write_volatile(timeout_ptr, target.max(1));
                std::ptr::write_volatile(cpu_seq_ptr, u32::MAX);
            }
            fast_sync_host_barrier();
        };

        cb.commit();

        for (idx, &elem_count) in self.sync_elems.iter().enumerate() {
            let target = (idx + 1) as u32;
            let spin_start = std::time::Instant::now();
            let mut spin_checks: u32 = 0;
            loop {
                // SAFETY: Coherent shared-memory word written by GPU fence kernel.
                let gseq = unsafe { std::ptr::read_volatile(gpu_seq_ptr) };
                if gseq >= target {
                    break;
                }
                spin_checks = spin_checks.wrapping_add(1);
                if (spin_checks & 0xFF) == 0 {
                    // SAFETY: Coherent shared-memory word written by GPU on timeout.
                    let tflag = unsafe { std::ptr::read_volatile(timeout_ptr) };
                    if tflag != 0 {
                        abort_gpu(target);
                        let _ = cb.wait_until_completed();
                        bail!(
                            "distributed fast-sync GPU fence timed out at sync {tflag} (host awaiting {target}/{})",
                            self.sync_elems.len()
                        );
                    }
                    if (spin_checks & 0x3FFF) == 0
                        && spin_start.elapsed() >= DIST_FAST_SYNC_HOST_TIMEOUT
                    {
                        abort_gpu(target);
                        let _ = cb.wait_until_completed();
                        bail!(
                            "distributed fast-sync host wait timed out after {:?} at sync {target}/{} (gpu_seq={gseq})",
                            DIST_FAST_SYNC_HOST_TIMEOUT,
                            self.sync_elems.len()
                        );
                    }
                }
                std::hint::spin_loop();
            }

            // Order CPU reads of `dist_sub_f32` strictly after observing `gpu_seq >= target`.
            fast_sync_host_barrier();

            if let Err(err) = all_reduce_f32_buffer(dist, &mut scratch.dist_sub_f32, elem_count) {
                abort_gpu(target);
                let _ = cb.wait_until_completed();
                return Err(err);
            }

            // Drain AllReduced FP32 writes to unified memory before releasing the GPU fence.
            fast_sync_host_barrier();
            // SAFETY: Coherent shared-memory word read by GPU fence kernel.
            unsafe {
                std::ptr::write_volatile(cpu_seq_ptr, target);
            }
            fast_sync_host_barrier();
        }

        cb.wait_until_completed()?;
        fast_sync_host_barrier();
        // SAFETY: CB has completed; verify no GPU fence hit its watchdog cap.
        let final_timeout = unsafe { std::ptr::read_volatile(timeout_ptr) };
        if final_timeout != 0 {
            bail!(
                "distributed fast-sync GPU fence reported timeout at sync {final_timeout}/{}",
                self.sync_elems.len()
            );
        }
        Ok(())
    }
}

fn all_reduce_f32_buffer(
    dist: &DistributedContext,
    buf: &mut Buffer,
    elem_count: usize,
) -> Result<()> {
    if elem_count == 0 {
        return Ok(());
    }
    let bytes = elem_count
        .checked_mul(4)
        .ok_or_else(|| anyhow!("FP32 AllReduce byte length overflow"))?;
    if buf.len() < bytes {
        bail!(
            "FP32 AllReduce buffer too small: need {bytes} bytes, got {}",
            buf.len()
        );
    }
    let slice = bytemuck::cast_slice_mut::<u8, f32>(&mut buf.as_bytes_mut()[..bytes]);
    dist.group
        .all_reduce_sum_f32(slice)
        .map_err(|e| anyhow!("distributed FP32 AllReduce failed: {e}"))
}

fn gather_to_rank0_logits_slices(
    dist: &DistributedContext,
    local_f32: &[f32],
    full_f32: &mut [f32],
    dst_row_off: usize,
    out_rows: usize,
    local_vocab: usize,
    vocab: usize,
) -> Result<()> {
    if out_rows == 0 {
        return Ok(());
    }
    let world_size = dist.world_size();
    if local_vocab * world_size != vocab {
        bail!(
            "distributed LM-head shape mismatch: local_vocab {local_vocab} * world_size {world_size} != vocab {vocab}"
        );
    }
    let rank_elems = out_rows
        .checked_mul(local_vocab)
        .ok_or_else(|| anyhow!("distributed local logits element count overflow"))?;
    if local_f32.len() < rank_elems {
        bail!(
            "distributed local logits slice too small: need {rank_elems} f32s, got {}",
            local_f32.len()
        );
    }
    let send = &local_f32[..rank_elems];

    if dist.rank() != 0 {
        dist.group
            .gather_to_rank0_f32(send, None)
            .map_err(|e| anyhow!("distributed LM-head GatherToRank0 failed: {e}"))?;
        return Ok(());
    }

    let total_elems = rank_elems
        .checked_mul(world_size)
        .ok_or_else(|| anyhow!("distributed gathered logits element count overflow"))?;
    let dst_base = dst_row_off
        .checked_mul(vocab)
        .ok_or_else(|| anyhow!("distributed full logits offset overflow"))?;
    let dst_end = dst_base
        .checked_add(total_elems)
        .ok_or_else(|| anyhow!("distributed full logits end offset overflow"))?;
    if full_f32.len() < dst_end {
        bail!(
            "distributed full logits slice too small: need {dst_end} f32s, got {}",
            full_f32.len()
        );
    }
    let dst_f32 = &mut full_f32[dst_base..dst_end];

    if out_rows == 1 {
        // Zero-copy single-row fast path: gather rank shards directly into `[0..vocab]`.
        dist.group
            .gather_to_rank0_f32(send, Some(dst_f32))
            .map_err(|e| anyhow!("distributed LM-head GatherToRank0 failed: {e}"))?;
    } else {
        let mut gathered = vec![0.0f32; total_elems];
        dist.group
            .gather_to_rank0_f32(send, Some(&mut gathered))
            .map_err(|e| anyhow!("distributed LM-head GatherToRank0 failed: {e}"))?;
        for row in 0..out_rows {
            let dst_row = row * vocab;
            for r in 0..world_size {
                let src_off = r * rank_elems + row * local_vocab;
                let dst_off = dst_row + r * local_vocab;
                dst_f32[dst_off..dst_off + local_vocab]
                    .copy_from_slice(&gathered[src_off..src_off + local_vocab]);
            }
        }
    }
    Ok(())
}

fn gather_to_rank0_logits_rows(
    dist: &DistributedContext,
    local_logits: &Buffer,
    full_logits: &mut Buffer,
    dst_row_off: usize,
    out_rows: usize,
    local_vocab: usize,
    vocab: usize,
) -> Result<()> {
    if out_rows == 0 {
        return Ok(());
    }
    let rank_bytes = out_rows
        .checked_mul(local_vocab)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| anyhow!("distributed local logits byte overflow"))?;
    let local_f32 = bytemuck::cast_slice::<u8, f32>(&local_logits.as_bytes()[..rank_bytes]);
    let full_bytes = (full_logits.len() / 4) * 4;
    let full_f32 = bytemuck::cast_slice_mut::<u8, f32>(&mut full_logits.as_bytes_mut()[..full_bytes]);
    gather_to_rank0_logits_slices(
        dist,
        local_f32,
        full_f32,
        dst_row_off,
        out_rows,
        local_vocab,
        vocab,
    )
}

fn ensure_dist_local_logits(
    device: &Device,
    dist_local_logits: &mut Option<Buffer>,
    out_rows: usize,
    local_vocab: usize,
) -> Result<()> {
    let needed = out_rows
        .max(1)
        .checked_mul(local_vocab)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| anyhow!("distributed local logits buffer overflow"))?;
    let need_alloc = dist_local_logits
        .as_ref()
        .is_none_or(|buf| buf.len() < needed);
    if need_alloc {
        *dist_local_logits = Some(device.new_buffer(needed)?);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_distributed_lm_head_into_encoder(
    enc: &mut ComputeEncoder<'_>,
    kernels: &DeepSeekKernels,
    final_norm: &Buffer,
    head: &Buffer,
    scratch: &LayerScratch,
    local_logits: &Buffer,
    pending_moe_hc_post: Option<usize>,
    final_t: usize,
    src_row_off: usize,
    out_rows: usize,
    local_vocab: usize,
    d: usize,
) {
    if let Some(hc_t) = pending_moe_hc_post {
        kernels.hc_post_f32_bf16(
            enc,
            &scratch.dist_sub_f32,
            &scratch.h,
            &scratch.mix_post,
            &scratch.mix_comb,
            &scratch.h,
            hc_t as u32,
            d as u32,
        );
        enc.memory_barrier_buffers();
    }
    kernels.hc_pre_norm_bf16(
        enc,
        &scratch.h,
        &scratch.pre,
        final_norm,
        &scratch.x,
        None,
        final_t as u32,
        d as u32,
        false,
    );
    enc.memory_barrier_buffers();
    encode_head_offset(
        enc,
        &kernels.head_bf16_fp32,
        &scratch.x,
        src_row_off * d * 2,
        head,
        local_logits,
        0,
        out_rows as u32,
        local_vocab as u32,
        d as u32,
    );
    enc.memory_barrier_buffers();
}

#[allow(clippy::too_many_arguments)]
fn finish_distributed_lm_head(
    queue: &CommandQueue,
    kernels: &DeepSeekKernels,
    scratch: &LayerScratch,
    dist: &DistributedContext,
    local_logits: &Buffer,
    logits: &mut Buffer,
    dst_row_off: usize,
    out_rows: usize,
    local_vocab: usize,
    vocab: usize,
    greedy_only: bool,
    stochastic_filter: Option<StochasticTargetFilter>,
    sparse_logit_at_zero: bool,
) -> Result<Option<usize>> {
    gather_to_rank0_logits_rows(
        dist,
        local_logits,
        logits,
        dst_row_off,
        out_rows,
        local_vocab,
        vocab,
    )?;

    // Only Rank 0 receives full gathered logits and performs sampling/argmax/sparse filtering.
    if dist.rank() != 0 {
        return Ok(None);
    }

    let sparse_rows = if stochastic_filter.is_some()
        && sparse_logit_at_zero
        && out_rows > 0
        && out_rows <= MAX_SPARSE_TARGET_ROWS
    {
        Some(out_rows)
    } else {
        None
    };

    if greedy_only || sparse_rows.is_some() {
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            if let (Some(filter), Some(rows)) = (stochastic_filter, sparse_rows) {
                encode_sparse_target_extraction(
                    kernels,
                    &mut enc,
                    logits,
                    scratch,
                    rows,
                    vocab,
                    filter,
                );
            }
            if greedy_only {
                kernels.argmax_rows_f32_at(
                    &mut enc,
                    logits,
                    dst_row_off * vocab * 4,
                    &scratch.argmax_out,
                    0,
                    out_rows as u32,
                    vocab as u32,
                );
                enc.memory_barrier_buffers();
            }
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
    }

    Ok(sparse_rows)
}

#[allow(clippy::too_many_arguments)]
fn run_distributed_lm_head(
    device: &Device,
    queue: &CommandQueue,
    kernels: &DeepSeekKernels,
    final_norm: &Buffer,
    head: &Buffer,
    scratch: &LayerScratch,
    dist: &DistributedContext,
    dist_local_logits: &mut Option<Buffer>,
    pending_moe_hc_post: Option<usize>,
    final_t: usize,
    src_row_off: usize,
    out_rows: usize,
    dst_row_off: usize,
    local_vocab: usize,
    vocab: usize,
    d: usize,
    logits: &mut Buffer,
    greedy_only: bool,
    stochastic_filter: Option<StochasticTargetFilter>,
    sparse_logit_at_zero: bool,
) -> Result<Option<usize>> {
    ensure_dist_local_logits(device, dist_local_logits, out_rows, local_vocab)?;
    let local_logits = dist_local_logits
        .as_ref()
        .expect("dist_local_logits initialized above");

    {
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            encode_distributed_lm_head_into_encoder(
                &mut enc,
                kernels,
                final_norm,
                head,
                scratch,
                local_logits,
                pending_moe_hc_post,
                final_t,
                src_row_off,
                out_rows,
                local_vocab,
                d,
            );
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
    }

    finish_distributed_lm_head(
        queue,
        kernels,
        scratch,
        dist,
        local_logits,
        logits,
        dst_row_off,
        out_rows,
        local_vocab,
        vocab,
        greedy_only,
        stochastic_filter,
        sparse_logit_at_zero,
    )
}

impl DeepSeekV41Model {
    /// Load a model directory. `residency_plan` may request SSD-offloaded
    /// routed experts (`slot_capacity < num_experts`); `None` keeps all
    /// experts resident.
    pub fn load<'a, P: AsResidencyPlan<'a>>(
        device: &Device,
        model_dir: impl AsRef<Path>,
        residency_plan: P,
    ) -> Result<Self> {
        Self::load_sharded(device, model_dir, residency_plan, None)
    }

    /// Load a model directory with optional distributed hybrid `TP` attention +
    /// `EP` MoE + `TP` LM head sharding. When `dist` is `None` (or has
    /// `world_size == 1`), this takes the exact single-node loading path with
    /// zero overhead.
    pub fn load_sharded<'a, P: AsResidencyPlan<'a>>(
        device: &Device,
        model_dir: impl AsRef<Path>,
        residency_plan: P,
        dist: Option<DistributedContext>,
    ) -> Result<Self> {
        let dist = dist.filter(DistributedContext::is_distributed);
        let residency_plan = residency_plan.as_plan();
        let dir = model_dir.as_ref();
        let config = DeepSeekV41Config::from_model_dir(dir)?;
        let cfg = &config.text_config;
        if let Some(ctx) = &dist {
            ctx.shard.validate_for_config(cfg)?;
        }
        let store = SafetensorsStore::open_dir(dir)?;
        let (vision_cfg, raw_image_token_id) = parse_top_level_vision_fields(dir)?;
        let image_token_id = raw_image_token_id
            .or(config.image_token_id)
            .unwrap_or(DEFAULT_IMAGE_TOKEN_ID);
        let max_seq_len = detect_max_seq_len(dir).unwrap_or(DEFAULT_MAX_SEQ_LEN);

        let kernels = DeepSeekKernels::new(device)?;
        let mla_kernels = MlaDsaKernels::new(device)?;
        let vision = VisionEncoder::try_load(device, &store, vision_cfg.as_ref())?;

        let load_req = |name: &str| -> Result<Buffer> {
            if !store.contains(name) {
                return Err(anyhow!("missing tensor `{name}`"));
            }
            Ok(store
                .load_to_metal(device, name)
                .with_context(|| format!("loading `{name}`"))?)
        };
        let embed = load_req("language_model.embed.weight")?;
        let final_norm = load_req("language_model.norm.weight")?;
        let (local_vocab, head) = if let Some(ctx) = &dist {
            let vocab_range = ctx.shard.local_vocab_rows(cfg.vocab_size);
            let local_v = vocab_range.len();
            let head_name = "language_model.head.weight";
            let info = store
                .tensor_info(head_name)
                .with_context(|| format!("inspecting `{head_name}`"))?;
            if cfg.vocab_size == 0 || info.byte_len % cfg.vocab_size != 0 {
                bail!(
                    "tensor `{head_name}` byte length {} is not divisible by vocab_size {}",
                    info.byte_len,
                    cfg.vocab_size
                );
            }
            let row_bytes = info.byte_len / cfg.vocab_size;
            let bytes = store
                .read_slice_bytes(head_name, vocab_range.start * row_bytes, local_v * row_bytes)
                .with_context(|| {
                    format!(
                        "reading sharded `{head_name}` rows {}..{}",
                        vocab_range.start, vocab_range.end
                    )
                })?;
            (local_v, device.new_buffer_with_bytes(&bytes)?)
        } else {
            (cfg.vocab_size, load_req("language_model.head.weight")?)
        };

        let mut offload_any = false;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            if let Some(ctx) = &dist {
                let layer = DeepSeekLayerWeights::load_layer_sharded(
                    device,
                    &store,
                    cfg,
                    i,
                    ExpertLoad::AllResident {
                        packed_scales: false,
                    },
                    Some(&ctx.shard),
                )
                .with_context(|| format!("loading sharded layer {i}"))?;
                layers.push(layer);
                continue;
            }
            let mode = if let Some(plan) = residency_plan {
                let num_experts = cfg.n_routed_experts;
                let capacity = plan
                    .layer_capacities
                    .get(i)
                    .copied()
                    .unwrap_or(plan.slot_capacity)
                    .min(num_experts);
                if plan.num_layers == cfg.num_hidden_layers
                    && capacity > 0
                    && capacity < num_experts
                {
                    let packed_layout = ExpertLayout::new(
                        num_experts,
                        cfg.hidden_size,
                        cfg.moe_intermediate_size,
                        true,
                    )?;
                    let raw_layout = ExpertLayout::new(
                        num_experts,
                        cfg.hidden_size,
                        cfg.moe_intermediate_size,
                        false,
                    )?;
                    let use_packed = if plan.bytes_per_expert == packed_layout.bytes_per_expert() {
                        true
                    } else if plan.bytes_per_expert == raw_layout.bytes_per_expert() {
                        false
                    } else {
                        true
                    };
                    let layout = if use_packed {
                        packed_layout
                    } else {
                        raw_layout
                    };
                    let table = SlotTable::new(num_experts, capacity);
                    let pool = LayerExpertPool::for_layer(
                        device, &store, i, layout, table,
                    )
                    .with_context(|| format!("building expert pool for layer {i}"))?;
                    offload_any = true;
                    ExpertLoad::Offloaded(pool)
                } else {
                    ExpertLoad::AllResident {
                        packed_scales: false,
                    }
                }
            } else {
                ExpertLoad::AllResident {
                    packed_scales: false,
                }
            };
            let layer = DeepSeekLayerWeights::load_layer(device, &store, cfg, i, mode)
                .with_context(|| format!("loading layer {i}"))?;
            layers.push(layer);
        }

        // In distributed mode, Rank 0 always loads DSpark, and worker ranks
        // also load DSpark + full `dspark_head` when `BF_DIST_PARALLEL_DSPARK != "0"`
        // so concurrent `c >= 2` streams can draft in parallel across ranks.
        let load_dspark = dist.as_ref().is_none_or(|ctx| {
            ctx.rank() == 0 || parallel_dspark_enabled(ctx.world_size())
        });
        let dspark = if load_dspark
            && cfg.num_nextn_predict_layers > 0
            && store.contains("language_model.mtp.0.main_proj.weight")
        {
            Some(
                DSparkWeights::load(device, &store, cfg)
                    .context("loading DSpark drafter weights")?,
            )
        } else {
            None
        };
        let dspark_head = if dist.is_some() && dspark.is_some() {
            Some(load_req("language_model.head.weight")?)
        } else {
            None
        };
        if let Some(ctx) = &dist
            && ctx.rank() > 0
            && dspark.is_some()
        {
            eprintln!(
                "[bf-models] rank {}: loaded parallel DSpark drafter + full head (BF_DIST_PARALLEL_DSPARK)",
                ctx.rank()
            );
        }

        let prefill_chunk_env = std::env::var("BF_PREFILL_CHUNK_SIZE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        let num_layers = layers.len();
        let decode_probation = if offload_any
            && std::env::var("BF_DECODE_PROBATION").ok().as_deref() != Some("0")
        {
            let layout = layers
                .iter()
                .find_map(|layer| match &layer.experts {
                    LayerExpertStorage::Offloaded(pool) => Some(*pool.layout()),
                    LayerExpertStorage::AllResident { .. } => None,
                })
                .ok_or_else(|| anyhow!("offloaded model missing expert layout"))?;
            Some(bf_offload::StagingBank::new(
                device,
                layout,
                DEFAULT_DECODE_PROBATION_SLOTS,
            )?)
        } else {
            None
        };
        // Pre-allocate the transient prefill staging pool once at load time
        // (when offloading is active and eager dropping is disabled) so the
        // first prefill request does not pay the multi-second multi-GiB
        // buffer allocation/page-zeroing stall inside its timed wall.
        let cached_prefill_staging = if offload_any
            && prefill_staging_env().as_deref() != Some("0")
            && !drop_prefill_staging_enabled()
        {
            let enc_layers = num_layers / 2;
            let mut layout: Option<ExpertLayout> = None;
            let mut max_non_res = 0usize;
            let mut max_enc_non_res = 0usize;
            for (i, layer) in layers.iter().enumerate() {
                if let LayerExpertStorage::Offloaded(pool) = &layer.experts {
                    layout = Some(*pool.layout());
                    // At load time (before expert warming), all experts are
                    // non-resident; size the pre-allocated pool to the exact
                    // post-warm non-resident count (`num_experts - capacity`)
                    // so we don't over-allocate 192 slots (~6.6 GiB) when only
                    // ~93 slots (~3.2 GiB) are needed after warming.
                    let cold = pool
                        .layout()
                        .num_experts
                        .saturating_sub(pool.table().max_capacity());
                    max_non_res = max_non_res.max(cold);
                    if i < enc_layers {
                        max_enc_non_res = max_enc_non_res.max(cold);
                    }
                }
            }
            if max_non_res > 0
                && let Some(layout) = layout
            {
                let bank_slots = resolve_prefill_bank_slots(
                    max_non_res,
                    max_enc_non_res,
                    prefill_bank_slots_env_explicit().map(|_| prefill_bank_slots_env()),
                    true,
                );
                if bank_slots > 0 {
                    Some(PrefillStagingPool::new(device, layout, bank_slots)?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let max_rows =
            resolve_prefill_max_rows(cfg.sliding_window, max_seq_len, prefill_chunk_env);
        let scratch = LayerScratch::new_with_distributed(
            device,
            cfg,
            max_rows,
            max_seq_len,
            dist.is_some(),
        )?;
        let mut ced_superchunk_scratch = CedSuperchunkScratch::default();
        let prealloc_chunks = if can_use_ced(cfg) && layer_major_ced_enabled() {
            resolve_prealloc_ced_chunks(
                std::env::var("BF_PREALLOC_CED_SCRATCH").ok().as_deref(),
                std::env::var("BF_PREALLOC_CED_CHUNKS").ok().as_deref(),
                cfg.num_hidden_layers,
                cached_prefill_staging.is_some(),
            )
        } else {
            0
        };
        if prealloc_chunks > 0 {
            let chunk_t = max_rows.max(1);
            let prealloc_bytes = preallocate_ced_superchunk_scratch(
                &mut ced_superchunk_scratch,
                device,
                cfg,
                &layers,
                &scratch,
                vision.is_some(),
                prealloc_chunks,
                chunk_t,
            )?;
            let prealloc_tokens = prealloc_chunks * chunk_t;
            let prealloc_mib = prealloc_bytes as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[bf-models] pre-allocated CED superchunk scratch (chunks={prealloc_chunks}, tokens={prealloc_tokens}, ~{prealloc_mib:.1} MiB)"
            );
        }

        // Adaptive huge RAM `EngramRowCache` on high-headroom distributed nodes
        // (e.g. 2× 256 GB M5 Ultra with ~85–95 GiB free UMA per Mac) or when
        // explicitly configured via `BF_ENGRAM_CACHE_MIB`.
        let engram_layer_count = layers.iter().filter(|l| l.engram.is_some()).count();
        if engram_layer_count > 0 {
            let env_mib = std::env::var("BF_ENGRAM_CACHE_MIB")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok());
            let explicit_rows_env = std::env::var_os("BF_ENGRAM_CACHE_ROWS").is_some();
            if env_mib.is_some() || (!explicit_rows_env && dist.is_some()) {
                let loaded_weight_bytes = estimate_loaded_model_bytes(
                    &embed,
                    &final_norm,
                    &head,
                    dspark_head.as_ref(),
                    &layers,
                    dspark.as_ref(),
                );
                // Reserve ~8 GiB for scratch arenas, KV/prefix cache, and runtime
                // overhead when estimating free UMA headroom.
                let runtime_reserve_bytes = 8u64 * 1024 * 1024 * 1024;
                let working_set_bytes = device.info().recommended_max_working_set_bytes;
                let estimated_free_bytes = working_set_bytes
                    .saturating_sub(loaded_weight_bytes.saturating_add(runtime_reserve_bytes));
                let target_rows = resolve_engram_cache_rows(
                    dist.is_some(),
                    estimated_free_bytes,
                    env_mib,
                    ENGRAM_CACHE_BYTES_PER_ROW,
                );
                if env_mib.is_some() || target_rows > DEFAULT_ENGRAM_CACHE_ROWS {
                    for layer in &layers {
                        if let Some(engram) = &layer.engram {
                            engram.set_cache_capacity(target_rows);
                        }
                    }
                    let per_table_mib = (target_rows as f64 * ENGRAM_CACHE_BYTES_PER_ROW as f64)
                        / (1024.0 * 1024.0);
                    let total_mib = per_table_mib * engram_layer_count as f64;
                    let free_gib = estimated_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    eprintln!(
                        "[bf-models] expanded EngramRowCache (tables={engram_layer_count}, rows_per_table={target_rows}, ~{per_table_mib:.1} MiB/table, ~{total_mib:.1} MiB total, est_free_uma={free_gib:.1} GiB)"
                    );
                }
            }
        }
        let shared = SharedLayerState::with_idx_buffer(
            device,
            max_rows,
            cfg.index_topk.max(1),
        )?;
        let mut batch_shareds = Vec::with_capacity(8);
        for _ in 0..8 {
            batch_shareds.push(SharedLayerState::with_idx_buffer(
                device,
                MAX_POOLED_DECODE_ROWS,
                cfg.index_topk.max(1),
            )?);
        }
        let decode_logits_slot_bytes = MAX_POOLED_DECODE_ROWS
            .checked_mul(cfg.vocab_size)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("decode logits pool slot size overflow"))?;
        let decode_logits_pool = ReusableBufferRing::new(
            device,
            DECODE_LOGITS_POOL_SLOTS,
            decode_logits_slot_bytes,
        )?;
        let hidden_cols = cfg
            .dspark_target_layer_ids
            .len()
            .max(1)
            .checked_mul(cfg.hidden_size)
            .ok_or_else(|| anyhow!("decode hidden cols overflow"))?;
        let decode_hidden_slot_bytes = MAX_POOLED_DECODE_ROWS
            .checked_mul(hidden_cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow!("decode hidden pool slot size overflow"))?;
        let decode_hidden_pool = ReusableBufferRing::new(
            device,
            DECODE_HIDDEN_POOL_SLOTS,
            decode_hidden_slot_bytes,
        )?;
        let engram_token_map =
            if !cfg.engram_layer_ids.is_empty() && dir.join("tokenizer.json").exists() {
                let tok = bf_tokenizer::BfTokenizer::from_model_dir(dir)
                    .context("loading tokenizer for Engram compressed token map")?;
                let (map, compressed_size) = bf_tokenizer::build_engram_token_map(&tok)
                    .context("building Engram compressed token map")?;
                if cfg.engram_compressed_vocab_size > 0
                    && compressed_size != cfg.engram_compressed_vocab_size
                {
                    tracing::warn!(
                        compressed_size,
                        expected = cfg.engram_compressed_vocab_size,
                        "Engram compressed vocabulary size mismatch"
                    );
                }
                Some(map)
            } else {
                None
            };
        let engram_hasher = if cfg.engram_layer_ids.is_empty() {
            None
        } else {
            let mut hasher = EngramHasher::deepseek_v41();
            if let Some(map) = &engram_token_map {
                if let Some(&mapped_pad) = map.get(cfg.engram_pad_token_id as usize) {
                    hasher = hasher.with_pad_id(mapped_pad);
                }
            }
            Some(hasher)
        };
        let depth = cfg.engram_max_ngram_size.saturating_sub(1);
        let engram_history = vec![-1i64; depth];
        let io_queue = if offload_any {
            Some(device.new_io_command_queue()?)
        } else {
            None
        };
        let mut io_files: HashMap<PathBuf, IoFileHandle> = HashMap::new();
        if offload_any {
            for layer in &layers {
                if let LayerExpertStorage::Offloaded(pool) = &layer.experts {
                    for ranges in pool.ranges() {
                        for range in [
                            &ranges.w1_weight,
                            &ranges.w1_scale,
                            &ranges.w3_weight,
                            &ranges.w3_scale,
                            &ranges.w2_weight,
                            &ranges.w2_scale,
                        ] {
                            if !io_files.contains_key(&range.path) {
                                let handle = device.open_io_file(&range.path).with_context(|| {
                                    format!(
                                        "opening Metal I/O shard `{}`",
                                        range.path.display()
                                    )
                                })?;
                                io_files.insert(range.path.clone(), handle);
                            }
                        }
                    }
                }
            }
        }
        let spec_offload_enabled = !std::env::var("BF_DISABLE_SPEC_OFFLOAD")
            .map(|v| v == "1")
            .unwrap_or(false);
        let spec_group_size = if spec_offload_enabled {
            layers.len().max(1)
        } else {
            1
        };
        let bos_sink_guard = super::layer::should_enable_bos_sink_guard(dir, cfg);
        if bos_sink_guard {
            let mut guarded_layers = 0usize;
            for (layer_idx, layer) in layers.iter_mut().enumerate() {
                if layer
                    .enable_bos_sink_guard(device, layer_idx)
                    .with_context(|| {
                        format!("enabling 1214 BOS-sink routing guard on layer {layer_idx}")
                    })?
                {
                    guarded_layers += 1;
                }
            }
            eprintln!(
                "[bf-models] DeepSeek-V4.1 1214 BOS-sink expert guard enabled ({guarded_layers} layers)"
            );
        }
        let residency_set = match device.new_residency_set(1024) {
            Ok(set) => {
                set.add_buffer(&embed);
                set.add_buffer(&final_norm);
                set.add_buffer(&head);
                if let Some(dh) = &dspark_head {
                    set.add_buffer(dh);
                }
                for layer in &layers {
                    layer.register_residency(&set);
                }
                if let Some(ds) = &dspark {
                    ds.register_residency(&set);
                }
                if let Some(vision) = &vision {
                    vision.register_residency(&set);
                }
                set.commit();
                set.request_residency();
                Some(set)
            }
            Err(err) => {
                tracing::warn!(
                    "MTLResidencySet unavailable, continuing without pinned residency: {err}"
                );
                None
            }
        };

        let dist_local_logits = if dist.is_some() {
            let bytes = max_rows
                .max(1)
                .checked_mul(local_vocab)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| anyhow!("distributed local logits buffer overflow"))?;
            Some(device.new_buffer(bytes)?)
        } else {
            None
        };

        Ok(Self {
            config,
            residency_set,
            embed,
            final_norm,
            head,
            dspark_head,
            layers,
            dspark,
            vision,
            vision_cache: VisionFeatureCache::new(16),
            vision_cfg,
            image_token_id,
            kernels,
            mla_kernels,
            scratch,
            shared,
            batch_shareds,
            max_seq_len,
            device: device.clone(),
            engram_hasher,
            engram_token_map,
            engram_history,
            spec_group_size,
            spec_groups_ok: 0,
            spec_groups_miss: 0,
            spec_encode_us: 0,
            spec_gpu_wait_us: 0,
            spec_miss_io_us: 0,
            spec_miss_experts: 0,
            spec_engram_us: 0,
            prefill_io_us: 0,
            prefill_gpu_us: 0,
            prefill_phase1_us: 0,
            prefill_setup_us: 0,
            pending_next_chunk_engram: None,
            cached_prefill_staging,
            decode_logits_pool,
            decode_hidden_pool,
            ced_superchunk_scratch,
            decode_probation,
            layer_decode_misses: vec![0u64; num_layers],
            last_step_miss_experts: 0,
            spec_miss_streak: 0,
            prefill_progress_cb: None,
            spec_offload_enabled,
            store: if offload_any { Some(store) } else { None },
            io_queue,
            io_files,
            dist,
            local_vocab,
            dist_local_logits,
            bos_sink_guard,
            dist_fast_sync_override: None,
            ced_prefill_override: None,
            live_rebalancer: LiveRebalanceController::new(LiveRebalanceConfig::from_env()),
            pre_lend_capacities: None,
            lent_expert_bytes: 0,
            scratch_routed_ids: Vec::new(),
            scratch_unique_ids: Vec::new(),
            scratch_slot_map: Vec::new(),
        })
    }

    /// Install or clear an optional progress callback fired after each prefill chunk completes.
    pub fn set_prefill_progress_cb(&mut self, cb: Option<PrefillProgressCallback>) {
        self.prefill_progress_cb = cb;
    }

    /// Returns `true` when the DeepSeek-V4.1-1214 BOS-sink routed expert guard
    /// is currently active on this model.
    pub fn bos_sink_guard_enabled(&self) -> bool {
        self.bos_sink_guard
    }

    /// Disable the 1214 BOS-sink routed expert guard across all layers (used
    /// when cluster capability negotiation downgrades `bos_sink_guard` so every
    /// rank routes identically).
    pub fn disable_bos_sink_guard(&mut self) {
        self.bos_sink_guard = false;
        for layer in &mut self.layers {
            layer.disable_bos_sink_guard();
        }
    }

    /// Enable or disable the 1214 BOS-sink routed expert guard at runtime.
    pub fn set_bos_sink_guard(&mut self, enabled: bool) -> Result<()> {
        if !enabled {
            self.disable_bos_sink_guard();
            return Ok(());
        }
        if self.bos_sink_guard {
            return Ok(());
        }
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            layer
                .enable_bos_sink_guard(&self.device, layer_idx)
                .with_context(|| {
                    format!("enabling 1214 BOS-sink routing guard on layer {layer_idx}")
                })?;
            if let Some(set) = &self.residency_set {
                if let Some(bias_no_bos) = &layer.gate.bias_no_bos {
                    set.add_buffer(bias_no_bos);
                }
                if let Some(bias_vl_no_bos) = &layer.gate.bias_vl_no_bos {
                    set.add_buffer(bias_vl_no_bos);
                }
            }
        }
        if let Some(set) = &self.residency_set {
            set.commit();
            set.request_residency();
        }
        self.bos_sink_guard = true;
        Ok(())
    }

    /// Returns `true` when Single-CB Fast-Sync distributed execution is enabled
    /// for this model (respecting any cluster capability override and
    /// `BF_DIST_FAST_SYNC`).
    pub fn dist_fast_sync_enabled(&self) -> bool {
        dist_fast_sync_enabled_with_override(1, self.dist_fast_sync_override)
    }

    /// Override Single-CB Fast-Sync distributed execution (e.g., to downgrade
    /// to multi-CB when cluster capability negotiation disables `fast_sync`).
    pub fn set_dist_fast_sync_override(&mut self, enabled: bool) {
        self.dist_fast_sync_override = Some(enabled);
    }

    /// Returns `true` when CED prefill skipping is enabled for this model
    /// (architecture-compatible and not downgraded by cluster capability
    /// negotiation).
    pub fn ced_prefill_enabled(&self) -> bool {
        self.ced_prefill_override
            .unwrap_or_else(|| can_use_ced(&self.config.text_config))
    }

    /// Override CED prefill skipping (e.g., when cluster capability negotiation
    /// downgrades `ced_prefill`). Never enables CED on an incompatible config.
    pub fn set_ced_prefill_enabled(&mut self, enabled: bool) {
        self.ced_prefill_override = Some(enabled && can_use_ced(&self.config.text_config));
    }

    /// Returns `true` when this model is loaded with distributed TP/EP sharding
    /// (`world_size > 1`).
    pub fn is_distributed(&self) -> bool {
        self.dist
            .as_ref()
            .is_some_and(DistributedContext::is_distributed)
    }

    /// Active distributed context, or `None` for single-rank execution.
    pub fn distributed_context(&self) -> Option<&DistributedContext> {
        self.dist.as_ref()
    }

    /// Returns `true` when this model has both DSpark drafter weights and an
    /// unsharded LM head usable for local DSpark drafting (`dspark_head` in
    /// distributed mode, or `head` in single-rank mode).
    pub fn has_dspark_head(&self) -> bool {
        if self.dspark.is_none() {
            return false;
        }
        if self.is_distributed() {
            self.dspark_head.is_some()
        } else {
            true
        }
    }

    /// Returns `true` when distributed parallel `c >= 2` DSpark drafting across
    /// Rank 0 and Rank 1 is active (`world_size == 2`, `BF_DIST_PARALLEL_DSPARK != "0"`,
    /// and both DSpark weights and full unsharded `dspark_head` are loaded).
    pub fn parallel_dspark_active(&self) -> bool {
        self.dist.as_ref().is_some_and(|ctx| {
            ctx.world_size() == 2
                && parallel_dspark_enabled(ctx.world_size())
                && self.dspark.is_some()
                && self.dspark_head.is_some()
        })
    }

    /// Evaluate and execute a donor-first zero-net-RAM online expert residency
    /// rebalance across offloaded layers at a clean idle boundary between
    /// requests.
    ///
    /// Returns the total number of expert slots moved (`0` when distributed,
    /// non-offloaded, disabled via `BF_LIVE_REBALANCE=0`, within the cooldown
    /// interval, or below the minimum miss threshold).
    pub fn maybe_rebalance_expert_residency(&mut self) -> Result<usize> {
        if self.is_distributed() || self.pre_lend_capacities.is_some() {
            return Ok(0);
        }
        let mut offloaded_indices = Vec::new();
        let mut current_caps = Vec::new();
        let mut cumulative_misses = Vec::new();
        let mut total_experts = 0usize;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let LayerExpertStorage::Offloaded(pool) = &layer.experts {
                offloaded_indices.push(layer_idx);
                current_caps.push(pool.table().active_capacity());
                cumulative_misses.push(
                    self.layer_decode_misses.get(layer_idx).copied().unwrap_or(0),
                );
                total_experts = total_experts.max(layer.num_experts);
            }
        }
        if offloaded_indices.len() < 2 || total_experts == 0 {
            return Ok(0);
        }
        let min_cap = (total_experts / 2).max(1);
        let Some(plan) = self.live_rebalancer.plan_rebalance(
            &current_caps,
            &cumulative_misses,
            total_experts,
            min_cap,
        ) else {
            return Ok(0);
        };

        // Update the Metal residency set INCREMENTALLY per replaced matrix
        // buffer (`remove_buffer` + `add_buffer` + `commit`) while each old
        // buffer is still alive, before it is dropped and before the next
        // matrix allocates. Never drop the whole `residency_set`, which would
        // unwire the entire ~230 GiB model and trigger macOS VM thrashing.
        let mut resize_res: Result<()> = Ok(());
        let residency_set = &self.residency_set;
        // 1. Shrink all donors FIRST so freed VRAM drops immediately.
        for &(offload_pos, new_cap) in &plan.donors {
            let layer_idx = offloaded_indices[offload_pos];
            if let LayerExpertStorage::Offloaded(pool) = &mut self.layers[layer_idx].experts {
                let res = pool.resize_capacity_with_hook(
                    &self.device,
                    new_cap,
                    |old_buf, new_buf| {
                        if let Some(set) = residency_set {
                            set.remove_buffer(old_buf);
                            set.add_buffer(new_buf);
                            set.commit();
                        }
                        old_buf.mark_purgeable_empty();
                    },
                );
                if let Err(err) = res {
                    resize_res = Err(err).with_context(|| {
                        format!(
                            "live rebalance donor shrink failed on layer {layer_idx} -> {new_cap}"
                        )
                    });
                    break;
                }
            }
        }
        // 2. Grow all recipients SECOND (only if all donor shrinks succeeded).
        if resize_res.is_ok() {
            for &(offload_pos, new_cap) in &plan.recipients {
                let layer_idx = offloaded_indices[offload_pos];
                if let LayerExpertStorage::Offloaded(pool) = &mut self.layers[layer_idx].experts {
                    let res = pool.resize_capacity_with_hook(
                        &self.device,
                        new_cap,
                        |old_buf, new_buf| {
                            if let Some(set) = residency_set {
                                set.remove_buffer(old_buf);
                                set.add_buffer(new_buf);
                                set.commit();
                            }
                        },
                    );
                    if let Err(err) = res {
                        resize_res = Err(err).with_context(|| {
                            format!(
                                "live rebalance recipient grow failed on layer {layer_idx} -> {new_cap}"
                            )
                        });
                        break;
                    }
                }
            }
        }

        // Always refresh GPU slot maps so Metal tracks the live buffers even if
        // a later resize returned an error.
        self.sync_all_expert_slot_maps();
        resize_res?;

        let touched_layers = plan.donors.len() + plan.recipients.len();
        eprintln!(
            "[rebalance] moved {} slots across {} layers (donors={}, recipients={})",
            plan.total_moved,
            touched_layers,
            plan.donors.len(),
            plan.recipients.len(),
        );
        Ok(plan.total_moved)
    }

    /// Lend up to `target_bytes` (rounded up to whole expert slots, clamped at
    /// [`DEFAULT_LEND_MIN_SLOTS_PER_LAYER`]) of offloaded expert pool RAM for a
    /// co-resident model.
    ///
    /// Releases any cached idle prefill staging pool first for extra headroom,
    /// then shrinks layers using [`LayerExpertPool::resize_capacity_lazy_with_hooks`]
    /// with one batched `MTLResidencySet::commit()` on remove (before
    /// `mark_purgeable_empty()` + drop) and one on add per shrunk layer.
    pub fn lend_expert_memory(&mut self, target_bytes: u64) -> Result<u64> {
        if target_bytes == 0 {
            return Ok(0);
        }
        let mut staging_released = false;
        if let Some(mut pool) = self.cached_prefill_staging.take() {
            pool.drain_all();
            staging_released = true;
        }

        let mut offloaded_indices = Vec::new();
        let mut offloaded_caps = Vec::new();
        let mut bytes_per_expert = 0usize;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let LayerExpertStorage::Offloaded(pool) = &layer.experts {
                offloaded_indices.push(layer_idx);
                offloaded_caps.push(pool.table().active_capacity());
                if bytes_per_expert == 0 {
                    bytes_per_expert = pool.layout().bytes_per_expert();
                }
            }
        }
        if offloaded_indices.is_empty() || bytes_per_expert == 0 {
            return Ok(0);
        }

        let target_caps = compute_lend_shrink_capacities_concentrated(
            &offloaded_caps,
            target_bytes,
            bytes_per_expert,
            DEFAULT_LEND_MIN_SLOTS_PER_LAYER.max(48),
        );
        let old_total_slots: usize = offloaded_caps.iter().sum();
        let planned_new_slots: usize = target_caps.iter().sum();
        if planned_new_slots >= old_total_slots {
            return Ok(0);
        }

        // Preserve the original pre-lend snapshot across stacked lend calls.
        let snapshot_was_empty = self.pre_lend_capacities.is_none();
        if snapshot_was_empty {
            self.pre_lend_capacities = Some(self.current_layer_capacities());
        }

        let mut freed_bytes = 0u64;
        let mut shrunk_layers = 0usize;
        let mut new_total_slots = old_total_slots;
        let mut resize_res: Result<()> = Ok(());
        let residency_set = &self.residency_set;
        for (pos, &layer_idx) in offloaded_indices.iter().enumerate() {
            let old_cap = offloaded_caps[pos];
            let new_cap = target_caps[pos];
            if new_cap >= old_cap {
                continue;
            }
            if let LayerExpertStorage::Offloaded(pool) = &mut self.layers[layer_idx].experts {
                let layer_bytes_per_expert = pool.layout().bytes_per_expert() as u64;
                let res = pool.resize_capacity_lazy_with_hooks(
                    &self.device,
                    new_cap,
                    |old_bufs| {
                        if let Some(set) = residency_set {
                            for b in old_bufs {
                                set.remove_buffer(b);
                            }
                            set.commit();
                        }
                        for b in old_bufs {
                            b.mark_purgeable_empty();
                        }
                    },
                    |new_bufs| {
                        if let Some(set) = residency_set {
                            for b in new_bufs {
                                set.add_buffer(b);
                            }
                            set.commit();
                        }
                    },
                );
                if let Err(err) = res {
                    resize_res = Err(err).with_context(|| {
                        format!(
                            "expert memory lend shrink failed on layer {layer_idx} ({old_cap} -> {new_cap})"
                        )
                    });
                    break;
                }
                let actual_new_cap = pool.table().active_capacity();
                let delta_slots = old_cap.saturating_sub(actual_new_cap);
                freed_bytes = freed_bytes
                    .saturating_add((delta_slots as u64).saturating_mul(layer_bytes_per_expert));
                new_total_slots = new_total_slots.saturating_sub(delta_slots);
                shrunk_layers += 1;
            }
        }

        self.lent_expert_bytes = self.lent_expert_bytes.saturating_add(freed_bytes);
        if snapshot_was_empty && freed_bytes == 0 {
            self.pre_lend_capacities = None;
        }
        self.sync_all_expert_slot_maps();
        resize_res?;

        let gib = 1024.0 * 1024.0 * 1024.0;
        eprintln!(
            "[offload] lent {:.2} GiB across {} layers (slots {} -> {}, total_lent={:.2} GiB, staging_released={})",
            freed_bytes as f64 / gib,
            shrunk_layers,
            old_total_slots,
            new_total_slots,
            self.lent_expert_bytes as f64 / gib,
            staging_released,
        );
        Ok(freed_bytes)
    }

    /// Restore up to `bytes_to_restore` of previously lent expert pool memory
    /// lazily (zero eager SSD reads, zero untouched tail page faults), passing
    /// `u64::MAX` to restore all lent memory.
    ///
    /// Restores lent layers from the lowest shrunk index upward (reversing
    /// [`compute_lend_shrink_capacities_concentrated`]) so partial multi-guest
    /// restores only grow as many layers as needed.
    pub fn restore_expert_memory(&mut self, bytes_to_restore: u64) -> Result<u64> {
        if bytes_to_restore == 0 {
            return Ok(0);
        }
        let Some(saved_caps) = self.pre_lend_capacities.take() else {
            return Ok(0);
        };

        let mut offloaded_indices = Vec::new();
        let mut current_offloaded_caps = Vec::new();
        let mut saved_offloaded_caps = Vec::new();
        let mut bytes_per_expert = 0usize;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let LayerExpertStorage::Offloaded(pool) = &layer.experts {
                let cur = pool.table().active_capacity();
                let saved = saved_caps
                    .get(layer_idx)
                    .copied()
                    .unwrap_or(cur)
                    .min(pool.layout().num_experts);
                offloaded_indices.push(layer_idx);
                current_offloaded_caps.push(cur);
                saved_offloaded_caps.push(saved);
                if bytes_per_expert == 0 {
                    bytes_per_expert = pool.layout().bytes_per_expert();
                }
            }
        }
        if offloaded_indices.is_empty() || bytes_per_expert == 0 {
            self.lent_expert_bytes = 0;
            return Ok(0);
        }

        let target_caps = compute_restore_capacities(
            &current_offloaded_caps,
            &saved_offloaded_caps,
            bytes_to_restore,
            bytes_per_expert,
        );

        let old_total_slots: usize = current_offloaded_caps.iter().sum();
        let mut new_total_slots = old_total_slots;
        let mut restored_bytes = 0u64;
        let mut grown_layers = 0usize;
        let mut resize_res: Result<()> = Ok(());
        let residency_set = &self.residency_set;
        for (pos, &layer_idx) in offloaded_indices.iter().enumerate() {
            let old_cap = current_offloaded_caps[pos];
            let target_cap = target_caps[pos];
            if target_cap <= old_cap {
                continue;
            }
            if let LayerExpertStorage::Offloaded(pool) = &mut self.layers[layer_idx].experts {
                let layer_bytes_per_expert = pool.layout().bytes_per_expert() as u64;
                let target_cap = target_cap.min(pool.layout().num_experts);
                let res = pool.resize_capacity_lazy_with_hooks(
                    &self.device,
                    target_cap,
                    |old_bufs| {
                        if let Some(set) = residency_set {
                            for b in old_bufs {
                                set.remove_buffer(b);
                            }
                            set.commit();
                        }
                        for b in old_bufs {
                            b.mark_purgeable_empty();
                        }
                    },
                    |new_bufs| {
                        if let Some(set) = residency_set {
                            for b in new_bufs {
                                set.add_buffer(b);
                            }
                            set.commit();
                        }
                    },
                );
                if let Err(err) = res {
                    resize_res = Err(err).with_context(|| {
                        format!(
                            "expert memory restore failed on layer {layer_idx} ({old_cap} -> {target_cap})"
                        )
                    });
                    break;
                }
                let actual_new_cap = pool.table().active_capacity();
                let delta_slots = actual_new_cap.saturating_sub(old_cap);
                restored_bytes = restored_bytes
                    .saturating_add((delta_slots as u64).saturating_mul(layer_bytes_per_expert));
                new_total_slots = new_total_slots.saturating_add(delta_slots);
                grown_layers += 1;
            }
        }

        self.sync_all_expert_slot_maps();
        let all_restored = offloaded_indices
            .iter()
            .zip(saved_offloaded_caps.iter())
            .all(|(&layer_idx, &saved_cap)| match &self.layers[layer_idx].experts {
                LayerExpertStorage::Offloaded(pool) => pool.table().active_capacity() >= saved_cap,
                LayerExpertStorage::AllResident { .. } => true,
            });
        if let Err(err) = resize_res {
            self.lent_expert_bytes = self.lent_expert_bytes.saturating_sub(restored_bytes);
            self.pre_lend_capacities = Some(saved_caps);
            return Err(err);
        }

        if all_restored {
            self.lent_expert_bytes = 0;
        } else {
            self.lent_expert_bytes = self.lent_expert_bytes.saturating_sub(restored_bytes);
            self.pre_lend_capacities = Some(saved_caps);
        }
        let gib = 1024.0 * 1024.0 * 1024.0;
        eprintln!(
            "[offload] restored {:.2} GiB (lazy) across {} layers (slots {} -> {}, remaining_lent={:.2} GiB)",
            restored_bytes as f64 / gib,
            grown_layers,
            old_total_slots,
            new_total_slots,
            self.lent_expert_bytes as f64 / gib,
        );
        Ok(restored_bytes)
    }

    /// Restore all offloaded expert pool capacities previously reduced by
    /// [`Self::lend_expert_memory`].
    pub fn restore_lent_expert_memory(&mut self) -> Result<u64> {
        self.restore_expert_memory(u64::MAX)
    }

    /// Bytes of expert pool memory currently lent out via
    /// [`Self::lend_expert_memory`].
    pub fn lent_expert_bytes(&self) -> u64 {
        self.lent_expert_bytes
    }

    /// Current total resident expert buffer bytes across all layers.
    pub fn current_expert_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| match &layer.experts {
                LayerExpertStorage::Offloaded(pool) => (pool.table().active_capacity() as u64)
                    .saturating_mul(pool.layout().bytes_per_expert() as u64),
                LayerExpertStorage::AllResident {
                    w1_w,
                    w1_s,
                    w3_w,
                    w3_s,
                    w2_w,
                    w2_s,
                    ..
                } => [w1_w, w1_s, w3_w, w3_s, w2_w, w2_s]
                    .iter()
                    .fold(0u64, |acc, buf| acc.saturating_add(buf.len() as u64)),
            })
            .sum()
    }

    /// Current per-layer resident expert slot capacities across all layers.
    pub fn current_layer_capacities(&self) -> Vec<usize> {
        self.layers
            .iter()
            .map(|layer| match &layer.experts {
                LayerExpertStorage::Offloaded(pool) => pool.table().active_capacity(),
                LayerExpertStorage::AllResident { .. } => layer.num_experts,
            })
            .collect()
    }

    /// Refresh every offloaded layer's GPU-side `expert_id -> slot` map from
    /// its pool's current slot table.
    pub fn sync_all_expert_slot_maps(&self) {
        for layer in &self.layers {
            layer.sync_expert_slot_map();
        }
    }

    /// Drop any cached transient prefill staging pool when `BF_DROP_PREFILL_STAGING=1`
    /// is explicitly set. By default, keep the pre-allocated pool warm across turns
    /// so subsequent cold prefills avoid multi-second macOS VM page-reclaim stalls.
    pub fn release_prefill_staging(&mut self) {
        if drop_prefill_staging_enabled() {
            if let Some(mut pool) = self.cached_prefill_staging.take() {
                pool.drain_all();
            }
        }
    }

    /// Borrow the next pooled decode logits buffer (`T <= 16` rows).
    fn next_decode_logits(&mut self) -> Buffer {
        self.decode_logits_pool.next_buffer()
    }

    /// Borrow the next pooled decode DSpark hidden-state buffer.
    fn next_decode_hidden(&mut self) -> Buffer {
        self.decode_hidden_pool.next_buffer()
    }

    /// Start an async lookahead prefetch of the first Engram layer's rows for
    /// the next prefill chunk. `history_after_current` is the Engram lookback
    /// history after the current chunk's tokens have been processed.
    pub fn prefetch_next_prefill_chunk_engram(
        &mut self,
        next_tokens: &[u32],
        history_after_current: &[i64],
    ) {
        prefetch_next_chunk_engram_for_fields(
            &self.layers,
            self.engram_hasher.as_ref(),
            self.engram_token_map.as_deref(),
            &mut self.pending_next_chunk_engram,
            next_tokens,
            history_after_current,
        );
    }

    /// Pre-warm every offloaded layer with the ranked hot experts recorded in
    /// `profile`, returning how many experts had to be fetched from disk.
    pub fn warm_experts_from_profile(&mut self, profile: &ResidencyProfile) -> Result<usize> {
        let Self {
            layers,
            store,
            io_queue,
            io_files,
            device,
            residency_set,
            kernels,
            scratch,
            ..
        } = self;
        let warm_queue = device.new_command_queue().ok();
        if let (Some(q), Some(set)) = (warm_queue.as_ref(), residency_set.as_ref()) {
            q.add_residency_set(set);
        }
        scratch.spec_miss_layer.as_bytes_mut()[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let n_layers = layers.len();
        let mut warmed = 0usize;
        for (i, layer) in layers.iter_mut().enumerate() {
            let num_experts = layer.num_experts;
            let LayerExpertStorage::Offloaded(pool) = &mut layer.experts else {
                continue;
            };
            let capacity = pool.table().max_capacity();
            if capacity == 0 {
                continue;
            }
            let hot = profile.hot_experts(i);
            let ids = fill_warm_expert_ids(&hot, num_experts, capacity);
            if ids.is_empty() {
                continue;
            }
            let store = store
                .as_ref()
                .ok_or_else(|| anyhow!("offloaded layer {i} without store"))?;
            let io = io_queue
                .as_ref()
                .ok_or_else(|| anyhow!("offloaded layer {i} without io queue"))?;
            warmed += pool.warm_experts(store, io, io_files, &ids)?;
            layer.sync_expert_slot_map();
            // Establish Metal GPU residency incrementally (matching oMLX
            // loading.py) so macOS accounts warmed MTLBuffers against
            // iogpu.wired_limit_mb rather than host anonymous/file memory.
            if let Some(q) = warm_queue.as_ref() {
                if let Ok(cb) = q.new_command_buffer() {
                    if let Ok(mut enc) = cb.new_compute_encoder() {
                        kernels.spec_zero_indirect_tail(
                            &mut enc,
                            &scratch.spec_miss_layer,
                            &scratch.spec_indirect_args,
                            &scratch.spec_indirect_total,
                            0,
                        );
                        enc.end();
                    }
                    cb.commit();
                    let _ = cb.wait_until_completed();
                }
            }
            if (i + 1) % 8 == 0 || i + 1 == n_layers {
                eprintln!(
                    "[warm] layer {}/{} warmed={} experts (cap={})",
                    i + 1,
                    n_layers,
                    warmed,
                    capacity
                );
            }
        }
        Ok(warmed)
    }

    /// Pre-warm every offloaded layer with the lowest expert ids `0..cap`,
    /// where `cap` is `per_layer_limit` (or the full slot capacity when
    /// `None`), clamped to the pool's `max_capacity()`.
    pub fn warm_default_experts(&mut self, per_layer_limit: Option<usize>) -> Result<usize> {
        let Self {
            layers,
            store,
            io_queue,
            io_files,
            device,
            residency_set,
            kernels,
            scratch,
            ..
        } = self;
        let warm_queue = device.new_command_queue().ok();
        if let (Some(q), Some(set)) = (warm_queue.as_ref(), residency_set.as_ref()) {
            q.add_residency_set(set);
        }
        scratch.spec_miss_layer.as_bytes_mut()[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let n_layers = layers.len();
        let mut warmed = 0usize;
        for (i, layer) in layers.iter_mut().enumerate() {
            let LayerExpertStorage::Offloaded(pool) = &mut layer.experts else {
                continue;
            };
            let max_capacity = pool.table().max_capacity();
            let cap = per_layer_limit.unwrap_or(max_capacity).min(max_capacity);
            if cap == 0 {
                continue;
            }
            let ids: Vec<u16> = (0..cap).map(|e| e as u16).collect();
            let store = store
                .as_ref()
                .ok_or_else(|| anyhow!("offloaded layer {i} without store"))?;
            let io = io_queue
                .as_ref()
                .ok_or_else(|| anyhow!("offloaded layer {i} without io queue"))?;
            warmed += pool.warm_experts(store, io, io_files, &ids)?;
            layer.sync_expert_slot_map();
            if let Some(q) = warm_queue.as_ref() {
                if let Ok(cb) = q.new_command_buffer() {
                    if let Ok(mut enc) = cb.new_compute_encoder() {
                        kernels.spec_zero_indirect_tail(
                            &mut enc,
                            &scratch.spec_miss_layer,
                            &scratch.spec_indirect_args,
                            &scratch.spec_indirect_total,
                            0,
                        );
                        enc.end();
                    }
                    cb.commit();
                    let _ = cb.wait_until_completed();
                }
            }
            if (i + 1) % 8 == 0 || i + 1 == n_layers {
                eprintln!(
                    "[warm] layer {}/{} warmed={} experts (cap={})",
                    i + 1,
                    n_layers,
                    warmed,
                    cap
                );
            }
        }
        Ok(warmed)
    }

    /// Number of decode miss experts observed during the most recent decode or
    /// verify forward call.
    pub fn last_step_miss_experts(&self) -> u64 {
        self.last_step_miss_experts
    }

    /// Capture every offloaded layer's current resident experts and hit counts
    /// into a persistable [`ResidencyProfile`], applying zero-net-RAM
    /// rebalanced per-layer slot capacities once at least 64 decode misses have
    /// been observed.
    pub fn export_residency_profile(&self, model_id: &str) -> ResidencyProfile {
        self.rebalanced_residency_profile(model_id)
    }

    /// Capture a persisted [`ResidencyProfile`] with rebalanced per-layer slot
    /// capacities derived from live `layer_decode_misses` via
    /// [`bf_offload::rebalance_layer_capacities`].
    ///
    /// When total observed decode misses are below 64 (or not every layer is
    /// offloaded), `layer_capacities` stays empty so the emitted JSON is
    /// unchanged from the legacy format.
    pub fn rebalanced_residency_profile(&self, model_id: &str) -> ResidencyProfile {
        let mut profile = ResidencyProfile::new(model_id);
        for (i, layer) in self.layers.iter().enumerate() {
            if let LayerExpertStorage::Offloaded(pool) = &layer.experts {
                profile.record_layer(i, pool.table());
            }
        }
        let total_misses: u64 = self.layer_decode_misses.iter().sum();
        if total_misses >= 64 && !self.layers.is_empty() {
            let current_caps: Vec<usize> = self
                .layers
                .iter()
                .map(|layer| {
                    match &layer.experts {
                        LayerExpertStorage::Offloaded(pool) => pool.table().active_capacity(),
                        LayerExpertStorage::AllResident { .. } => layer.num_experts,
                    }
                })
                .collect();
            let num_experts = self
                .layers
                .iter()
                .map(|layer| layer.num_experts)
                .max()
                .unwrap_or(0);
            if num_experts > 0 {
                let min_floor = num_experts / 2;
                let mut misses = self.layer_decode_misses.clone();
                misses.resize(current_caps.len(), 0);
                let rebalanced = bf_offload::rebalance_layer_capacities(
                    &current_caps,
                    &misses,
                    num_experts,
                    min_floor,
                    16,
                );
                profile.layer_capacities = rebalanced;
            }
        }
        profile
    }

    /// Alias for [`Self::export_residency_profile`] matching the persisted
    /// `.residency.json` terminology.
    pub fn residency_profile(&self, model_id: &str) -> ResidencyProfile {
        self.export_residency_profile(model_id)
    }

    /// Default persistence path for a model's residency profile:
    /// `~/.cache/burger_factory/<model_dir_basename>.residency.json`.
    pub fn default_residency_profile_path(model_dir: &Path) -> Option<PathBuf> {
        let home = std::env::var_os("HOME")?;
        if home.is_empty() {
            return None;
        }
        let basename = model_dir.file_name()?.to_string_lossy();
        Some(
            PathBuf::from(home)
                .join(".cache")
                .join("burger_factory")
                .join(format!("{basename}.residency.json")),
        )
    }

    /// Attach the model's residency set (if available) to `queue` so Metal keeps
    /// model weight and expert-pool buffers wired across command buffers.
    pub fn attach_residency_to_queue(&self, queue: &CommandQueue) {
        if let Some(set) = &self.residency_set {
            queue.add_residency_set(set);
        }
    }

    /// Touch the model's Metal residency set so macOS's `iogpu` wired collector
    /// keeps the model's GPU allocations wired across idle gaps.
    ///
    /// Submits a minimal single-threadgroup no-op compute command buffer on
    /// `queue` (the same pattern used by [`Self::warm_experts_from_profile`])
    /// and waits for completion. This reads `scratch.spec_miss_layer` /
    /// `scratch.spec_indirect_args` / `scratch.spec_indirect_total`, which are
    /// only live inside a forward call; call it only when no forward pass is
    /// active (`active.is_empty()`).
    pub fn touch_residency(&mut self, queue: &CommandQueue) -> Result<()> {
        if self.residency_set.is_none() {
            return Ok(());
        }
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            self.kernels.spec_zero_indirect_tail(
                &mut enc,
                &self.scratch.spec_miss_layer,
                &self.scratch.spec_indirect_args,
                &self.scratch.spec_indirect_total,
                0,
            );
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
        Ok(())
    }

    /// Forward `tokens` starting at `start_pos`, updating `kv_caches` and
    /// `self.engram_history`.
    pub fn forward_tokens(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<ForwardOutput> {
        let mut history = std::mem::take(&mut self.engram_history);
        let result = self.forward_tokens_with_engram_history(
            queue,
            tokens,
            kv_caches,
            &mut history,
            start_pos,
            capture_dspark,
        );
        self.engram_history = history;
        result
    }

    /// Forward `tokens` starting at `start_pos`, updating `kv_caches` and the
    /// caller-owned `engram_history` buffer so concurrent requests stay isolated.
    pub fn forward_tokens_with_engram_history(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_engram_history_mode(
            queue,
            tokens,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            false,
            false,
            None,
            PrefillCedMode::Off,
            None,
            None,
        )
    }

    /// Greedy variant of [`Self::forward_tokens_with_engram_history`] that
    /// computes argmax on the GPU in the same command buffer and skips the
    /// host logits copy.
    pub fn forward_tokens_with_engram_history_greedy(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_engram_history_mode(
            queue,
            tokens,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            true,
            false,
            None,
            PrefillCedMode::Off,
            None,
            None,
        )
    }

    /// Last-row-only prefill variant of
    /// [`Self::forward_tokens_with_engram_history`]: skips final norm/head work
    /// on intermediate chunks and returns a single `[vocab]` logits row for the
    /// final token.
    pub fn forward_tokens_with_engram_history_last_logit(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_engram_history_mode(
            queue,
            tokens,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            false,
            true,
            None,
            PrefillCedMode::Off,
            None,
            None,
        )
    }

    /// Stochastic variant of [`Self::forward_tokens_with_engram_history`]
    /// that extracts the exact per-row top-1024 nucleus support in the same
    /// command buffer as the vocabulary head.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_with_engram_history_stochastic(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
        filter: StochasticTargetFilter,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_engram_history_mode(
            queue,
            tokens,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            false,
            false,
            None,
            PrefillCedMode::Off,
            None,
            Some(filter),
        )
    }

    /// Last-row-only stochastic variant of
    /// [`Self::forward_tokens_with_engram_history_stochastic`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_with_engram_history_last_logit_stochastic(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
        filter: StochasticTargetFilter,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_engram_history_mode(
            queue,
            tokens,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            false,
            true,
            None,
            PrefillCedMode::Off,
            None,
            Some(filter),
        )
    }

    /// CED-accelerated prefill forward returning the last token's logit row.
    ///
    /// `SkipDecoder` runs only the encoder half (`0..=mid`) and returns a
    /// zeroed single-row logits buffer with no DSpark hidden state. `TailOnly`
    /// runs the encoder over all tokens, then the decoder half over the exact
    /// [`ced_decoder_tail_tokens`] receptive-field tail (and captures DSpark
    /// hidden rows for the trailing sliding window). `Off` behaves like a
    /// normal full forward.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_prefill_ced(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
        ced_mode: PrefillCedMode,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_prefill_ced_with_lookahead(
            queue,
            tokens,
            None,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            ced_mode,
        )
    }

    /// CED-accelerated prefill variant that also accepts the next chunk's
    /// prompt tokens as a lookahead hint for cross-chunk Layer-1 Engram
    /// prefetch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_prefill_ced_with_lookahead(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        next_chunk_tokens: Option<&[u32]>,
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
        ced_mode: PrefillCedMode,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_engram_history_mode(
            queue,
            tokens,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            false,
            true,
            None,
            ced_mode,
            next_chunk_tokens,
            None,
        )
    }

    /// Greedy variant of [`Self::forward_tokens`].
    pub fn forward_tokens_greedy(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<ForwardOutput> {
        let mut history = std::mem::take(&mut self.engram_history);
        let result = self.forward_tokens_with_engram_history_greedy(
            queue,
            tokens,
            kv_caches,
            &mut history,
            start_pos,
            capture_dspark,
        );
        self.engram_history = history;
        result
    }

    /// True when a vision tower + aligner is loaded for multimodal prefill.
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// The checkpoint's vision tower configuration, if present.
    pub fn vision_config(&self) -> Option<&DeepSeekV41VisionConfig> {
        self.vision_cfg.as_ref()
    }

    /// Effective image placeholder token id (defaults to `129264`).
    pub fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    /// Multimodal prefill: encodes each image, splices aligned vision features
    /// into `scratch.h` per chunk, and applies per-token `image_mask` to MoE
    /// `gate.bias_vl` and Engram gating.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_with_images(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        images: &[VisionImageInput],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_images_mode(
            queue,
            tokens,
            images,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            false,
            false,
            PrefillCedMode::Off,
            None,
            None,
        )
    }

    /// Greedy variant of [`Self::forward_tokens_with_images`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_with_images_greedy(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        images: &[VisionImageInput],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_images_mode(
            queue,
            tokens,
            images,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            true,
            false,
            PrefillCedMode::Off,
            None,
            None,
        )
    }

    /// Last-row-only multimodal prefill variant of
    /// [`Self::forward_tokens_with_images`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_with_images_last_logit(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        images: &[VisionImageInput],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_images_mode(
            queue,
            tokens,
            images,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            false,
            true,
            PrefillCedMode::Off,
            None,
            None,
        )
    }

    /// CED-accelerated multimodal prefill returning the last token's logit row.
    ///
    /// Runs the vision tower + aligner for `images` (using `vision_cache`),
    /// splices aligned vision features into each chunk's hidden state, applies
    /// per-token `image_mask` to Engram hashing/gating and MoE `gate.bias_vl`,
    /// and uses the layer-major CED superchunk path when eligible.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_prefill_ced_with_images(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        images: &[VisionImageInput],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
        ced_mode: PrefillCedMode,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_prefill_ced_with_images_and_lookahead(
            queue,
            tokens,
            images,
            None,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            ced_mode,
        )
    }

    /// Multimodal CED-accelerated prefill variant that also accepts the next
    /// chunk's prompt tokens as a lookahead hint for cross-chunk Engram
    /// prefetch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_prefill_ced_with_images_and_lookahead(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        images: &[VisionImageInput],
        next_chunk_tokens: Option<&[u32]>,
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
        ced_mode: PrefillCedMode,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_images_mode(
            queue,
            tokens,
            images,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            false,
            true,
            ced_mode,
            next_chunk_tokens,
            None,
        )
    }

    /// Last-row-only stochastic variant of
    /// [`Self::forward_tokens_with_images`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_with_images_last_logit_stochastic(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        images: &[VisionImageInput],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
        filter: StochasticTargetFilter,
    ) -> Result<ForwardOutput> {
        self.forward_tokens_with_images_mode(
            queue,
            tokens,
            images,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            false,
            true,
            PrefillCedMode::Off,
            None,
            Some(filter),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_with_images_mode(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        images: &[VisionImageInput],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
        greedy_only: bool,
        last_logit_only: bool,
        ced_mode: PrefillCedMode,
        next_chunk_tokens: Option<&[u32]>,
        stochastic_filter: Option<StochasticTargetFilter>,
    ) -> Result<ForwardOutput> {
        if images.is_empty() {
            return self.forward_tokens_with_engram_history_mode(
                queue,
                tokens,
                kv_caches,
                engram_history,
                start_pos,
                capture_dspark,
                greedy_only,
                last_logit_only,
                None,
                ced_mode,
                next_chunk_tokens,
                stochastic_filter,
            );
        }
        let Some(vision) = self.vision.as_ref() else {
            bail!("forward_tokens_with_images requires a vision encoder in the checkpoint");
        };
        let image_token_id = self.image_token_id;
        let mut aligned_bufs: Vec<Buffer> = Vec::with_capacity(images.len());
        let mut types_bufs: Vec<Buffer> = Vec::with_capacity(images.len());
        for (idx, image) in images.iter().enumerate() {
            let n_patches = image
                .grid_h
                .checked_mul(image.grid_w)
                .ok_or_else(|| anyhow!("image {idx} grid overflow"))?;
            let expected_patches = n_patches
                .checked_mul(vision.config.patch_dim())
                .ok_or_else(|| anyhow!("image {idx} patch count overflow"))?;
            if image.patches_bf16.len() != expected_patches {
                bail!(
                    "image {idx} has {} patch values, expected {expected_patches}",
                    image.patches_bf16.len()
                );
            }
            let span_end = image
                .span_start
                .checked_add(image.types.len())
                .ok_or_else(|| anyhow!("image {idx} span overflow"))?;
            if span_end > tokens.len() {
                bail!(
                    "image {idx} span {}..{span_end} exceeds token count {}",
                    image.span_start,
                    tokens.len()
                );
            }
            for (k, &tok) in tokens[image.span_start..span_end].iter().enumerate() {
                if tok != image_token_id {
                    bail!(
                        "image {idx} span position {} has token {tok}, expected image_token_id {image_token_id}",
                        image.span_start + k
                    );
                }
            }
            if image.types.iter().any(|&kind| kind > 3) {
                bail!("image {idx} has an unknown span type (>3)");
            }
            let (out_h, out_w) = vision.config.aligned_grid(image.grid_h, image.grid_w);
            let expected_features = out_h * out_w;
            let feature_count = image.types.iter().filter(|&&t| t == 1).count();
            if feature_count != expected_features {
                bail!(
                    "image {idx} layout has {feature_count} feature tokens, expected {expected_features}"
                );
            }
            let aligned = vision.encode_image_cached(
                queue,
                &image.patches_bf16,
                image.grid_h,
                image.grid_w,
                image.content_hash,
                &mut self.vision_cache,
            )?;
            aligned_bufs.push(aligned);
            types_bufs.push(self.device.new_buffer_with_bytes(&image.types)?);
        }
        let mm = MultimodalPrefill {
            images,
            aligned: &aligned_bufs,
            types_bufs: &types_bufs,
        };
        self.forward_tokens_with_engram_history_mode(
            queue,
            tokens,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            greedy_only,
            last_logit_only,
            Some(mm),
            ced_mode,
            next_chunk_tokens,
            stochastic_filter,
        )
    }

    /// Layer-major superchunk CED encoder prefill: process `num_chunks`
    /// consecutive `SkipDecoder` chunks layer-outer/chunk-inner so every
    /// offloaded encoder layer's non-resident experts are staged from NVMe
    /// exactly once per superchunk instead of once per chunk.
    ///
    /// All per-token math is bit-identical to the chunk-outer loop:
    /// - each chunk keeps its own `h`, `pre`, and [`SharedLayerState`];
    /// - for a fixed layer, chunks run strictly `0..num_chunks` in order so
    ///   that layer's KV cache offsets, compressed-KV counts, ratio-2 pending
    ///   rows, and prefetch history advance identically;
    /// - the staging bank holding a layer's cold experts stays pinned while
    ///   all chunks run on that layer, while the alternate bank prefetches the
    ///   next offloaded layer's cold experts.
    #[allow(clippy::too_many_arguments)]
    fn run_ced_layer_major_superchunk(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        sc_chunks: &[PrefillChunkSpec],
        ced_mid: usize,
        staging: &mut PrefillStagingPool,
        multimodal: Option<MultimodalPrefill<'_>>,
        next_chunk_tokens: Option<&[u32]>,
        fused_tail: bool,
        tail_ctx: Option<&mut CedTailDecoderCtx<'_>>,
        prefill_timing_start: std::time::Instant,
    ) -> Result<u64> {
        let setup_start = std::time::Instant::now();
        let Self {
            config,
            embed,
            vision,
            image_token_id,
            layers,
            kernels,
            mla_kernels,
            scratch,
            shared,
            device,
            store,
            io_queue,
            io_files,
            engram_hasher,
            engram_token_map,
            pending_next_chunk_engram,
            final_norm,
            head,
            spec_engram_us,
            prefill_io_us,
            prefill_gpu_us,
            prefill_phase1_us,
            prefill_setup_us,
            ced_superchunk_scratch,
            prefill_progress_cb,
            ..
        } = self;
        let image_token_id = *image_token_id;
        let has_multimodal = multimodal.is_some();
        let cfg = &config.text_config;
        let ced_window = cfg.sliding_window.max(1);
        let d = cfg.hidden_size;
        let hc_mult = cfg.hc_mult;
        let topk_idx = cfg.index_topk.max(1);
        let max_ngram = cfg.engram_max_ngram_size;
        let vocab = cfg.vocab_size;
        scratch.clear_image_mask();

        // Chunk windows in this superchunk.
        let mut chunk_info: Vec<(usize, usize, usize)> =
            Vec::with_capacity(sc_chunks.len());
        for spec in sc_chunks {
            if spec.end > spec.start {
                chunk_info.push((
                    spec.start,
                    start_pos + spec.start,
                    spec.end - spec.start,
                ));
            }
        }
        let k = chunk_info.len();
        if k == 0 {
            *prefill_setup_us += setup_start.elapsed().as_micros() as u64;
            return Ok(0);
        }
        let last_spec = sc_chunks[k - 1];
        let t_last = chunk_info[k - 1].2;
        let final_tail = last_spec.tail.min(t_last);
        let run_final_tail_decoder = fused_tail
            && k >= 2
            && last_spec.eff_mode == PrefillCedMode::TailOnly
            && final_tail > 0
            && t_last >= final_tail;
        if fused_tail && !run_final_tail_decoder {
            bail!(
                "fused-tail CED superchunk requires TailOnly final chunk with tokens {t_last} >= tail {final_tail} > 0 (got k={k}, mode={:?})",
                last_spec.eff_mode
            );
        }
        let mut tail_ctx = if run_final_tail_decoder {
            Some(tail_ctx.ok_or_else(|| {
                anyhow!("fused-tail CED superchunk missing tail decoder context")
            })?)
        } else {
            None
        };

        // Offloaded full encoder layers (`0..ced_mid`) and their cold lists.
        let mut offload_layers: Vec<usize> = Vec::new();
        let mut offload_cold: Vec<Vec<u16>> = Vec::new();
        let mut offload_order: Vec<Option<usize>> = vec![None; ced_mid];
        for i in 0..ced_mid {
            if let LayerExpertStorage::Offloaded(pool) = &layers[i].experts {
                let j = offload_layers.len();
                offload_layers.push(i);
                offload_order[i] = Some(j);
                offload_cold.push(pool.non_resident_experts());
            }
        }
        let bank_slots = staging.bank_slots();
        for cold in &offload_cold {
            if cold.len() > bank_slots {
                bail!(
                    "CED superchunk cold expert count {} exceeds staging bank slots {bank_slots}",
                    cold.len()
                );
            }
        }

        // Start loading the first offloaded layer's cold experts immediately so
        // the NVMe read overlaps superchunk setup and Layer-0 phase 1.
        if let Some(&first_l) = offload_layers.first() {
            let t_io = std::time::Instant::now();
            start_ced_bank_load(staging, layers, store, first_l, 0, &offload_cold[0])?;
            *prefill_io_us += t_io.elapsed().as_micros() as u64;
        }

        // Per-chunk image placeholder flags for multimodal Engram hashing/gating
        // and MoE `gate.bias_vl` selection.
        let chunk_image_flags: Option<Vec<Vec<bool>>> = multimodal.map(|_| {
            chunk_info
                .iter()
                .map(|&(tok_start, _, t_c)| {
                    tokens[tok_start..tok_start + t_c]
                        .iter()
                        .map(|&id| id == image_token_id)
                        .collect()
                })
                .collect()
        });

        // Engram rows for every chunk, respecting exact sequential history.
        let mut rows_by_chunk: Vec<Vec<Vec<u64>>> = Vec::with_capacity(k);
        let mut hist_cur = engram_history.clone();
        for (c, &(tok_start, abs_start, t_c)) in chunk_info.iter().enumerate() {
            let chunk_slice = &tokens[tok_start..tok_start + t_c];
            let image_flags = chunk_image_flags
                .as_ref()
                .map(|flags| flags[c].as_slice());
            let rows = if let Some(hasher) = engram_hasher.as_ref() {
                let (rows, updated) = compute_engram_rows_for_chunk_with_image_mask(
                    hasher,
                    engram_token_map.as_deref(),
                    chunk_slice,
                    &hist_cur,
                    abs_start,
                    max_ngram,
                    image_flags,
                );
                hist_cur = updated;
                rows
            } else {
                Vec::new()
            };
            rows_by_chunk.push(rows);
        }
        let history_after_last = hist_cur;

        // Active Engram layers in the encoder half.
        let engram_layers: Vec<usize> = (0..ced_mid)
            .filter(|&i| layers[i].engram_table_index.is_some())
            .collect();
        let engram_prefetch_enabled = engram_prefetch_enabled();
        let engram_prefetch_ok = !rows_by_chunk.is_empty()
            && rows_by_chunk.first().is_some_and(|r| !r.is_empty())
            && engram_prefetch_enabled;
        // Per-superchunk Engram prefetch state:
        // - Layer 1 (`pos == 0`) runs a sequential per-chunk stream starting
        //   before Layer 0 so chunk 0 gets 100% of the 96-worker NVMe pool
        //   (preserving the Wave 38B residency invariant) and chunks `1..k`
        //   begin immediately during Layer 0 and overlap Layer 1 GPU compute.
        // - Layer 14 (`pos >= 1`) runs one deduplicated zero-copy flat
        //   superchunk prefetch launched at Layer 1's final chunk, overlapping
        //   all intervening encoder layers (`L2..L13`).
        let superchunk_engram_rows: Vec<Option<Vec<u64>>> = if engram_prefetch_ok {
            engram_layers
                .iter()
                .map(|&l| {
                    collect_superchunk_engram_rows_for_layer(
                        &layers[l],
                        &rows_by_chunk,
                        &chunk_info,
                    )
                })
                .collect()
        } else {
            (0..engram_layers.len()).map(|_| None).collect()
        };
        let mut engram_state = CedSuperchunkEngramState {
            engram_layers: engram_layers.clone(),
            engram_prefetch_ok,
            pending_first_layer_job: None,
            first_layer_stream: None,
            first_layer_stream_offset: 0,
            first_layer_overlays: Vec::new(),
            pending_layer_flat_jobs: (0..engram_layers.len()).map(|_| None).collect(),
            layer_flat_overlays: (0..engram_layers.len()).map(|_| None).collect(),
            superchunk_engram_rows,
        };
        let t_pref0 = std::time::Instant::now();
        if engram_prefetch_ok {
            if let Some(&first_l) = engram_layers.first() {
                let t0 = chunk_info[0].2;
                let expected =
                    engram_rows_for_layer(&layers[first_l], &rows_by_chunk[0], t0);
                let mut reused_chunk0 = false;
                if let Some((pending_layer, pending_rows, job)) =
                    pending_next_chunk_engram.take()
                {
                    if pending_layer == first_l
                        && expected == Some(pending_rows.as_slice())
                    {
                        engram_state.pending_first_layer_job = Some(job);
                        reused_chunk0 = true;
                    }
                }
                let stream_range = plan_ced_engram_initial_stream_range(k, reused_chunk0);
                if !stream_range.is_empty() {
                    let mut stream_chunks: Vec<&[u64]> =
                        Vec::with_capacity(stream_range.len());
                    let mut all_valid = true;
                    for c in stream_range.clone() {
                        if let Some(rows) = engram_rows_for_layer(
                            &layers[first_l],
                            &rows_by_chunk[c],
                            chunk_info[c].2,
                        ) {
                            stream_chunks.push(rows);
                        } else {
                            all_valid = false;
                            break;
                        }
                    }
                    if all_valid && !stream_chunks.is_empty() {
                        let already_scheduled = if reused_chunk0 {
                            expected.unwrap_or(&[])
                        } else {
                            &[]
                        };
                        engram_state.first_layer_stream_offset = stream_range.start;
                        engram_state.first_layer_stream = layers[first_l]
                            .start_engram_prefetch_chunk_stream(
                                &stream_chunks,
                                already_scheduled,
                            );
                    }
                }
            } else {
                *pending_next_chunk_engram = None;
            }
        } else {
            *pending_next_chunk_engram = None;
        }
        *spec_engram_us += t_pref0.elapsed().as_micros() as u64;
        let last_engram = engram_layers.last().copied();
        let superchunk_end = chunk_info[k - 1].0 + chunk_info[k - 1].2;
        let last_chunk_t = chunk_info[k - 1].2;

        // Per-chunk buffers for `h`, `pre`, token ids, shared index state, and
        // RoPE tables are retained in `ced_superchunk_scratch` across
        // consecutive superchunks and prefills, growing monotonically to the
        // active superchunk cap. Chunk 0 reuses the caller-owned `scratch.h`
        // buffer when it fits; its `h_bufs[0]` slot holds a tiny placeholder
        // so indexing stays valid.
        let mut h_bytes_by_chunk: Vec<usize> = Vec::with_capacity(k);
        for &(_, _, t_c) in &chunk_info {
            let h_bytes = t_c
                .checked_mul(hc_mult)
                .and_then(|v| v.checked_mul(d))
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| anyhow!("CED superchunk hidden buffer size overflow"))?;
            h_bytes_by_chunk.push(h_bytes);
        }
        let h_plan = plan_ced_superchunk_h_buffers(scratch.h.len(), &h_bytes_by_chunk);
        let existing_h_lens: Vec<usize> = ced_superchunk_scratch
            .h_bufs
            .iter()
            .map(Buffer::len)
            .collect();
        let h_actions = plan_ced_superchunk_h_pool_growth(
            &existing_h_lens,
            &h_bytes_by_chunk,
            h_plan.placeholder_h0,
        );
        ced_superchunk_scratch
            .h_bufs
            .reserve(h_plan.transient_h_allocs);
        for (c, action) in h_actions.into_iter().enumerate() {
            if let CedPoolSlotAction::Grow(needed) = action {
                ensure_pool_buffer_slot(
                    &mut ced_superchunk_scratch.h_bufs,
                    device,
                    c,
                    needed,
                )?;
            }
        }
        for (c, &(_, _, t_c)) in chunk_info.iter().enumerate() {
            let pre_bytes = t_c
                .checked_mul(hc_mult)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| anyhow!("CED superchunk pre buffer size overflow"))?;
            ensure_pool_buffer_slot(
                &mut ced_superchunk_scratch.pre_bufs,
                device,
                c,
                pre_bytes,
            )?;
            let pre_buf = &mut ced_superchunk_scratch.pre_bufs[c];
            let bytes_mut = &mut pre_buf.as_bytes_mut()[..pre_bytes];
            bytes_mut.fill(0);
            let data = bytemuck::cast_slice_mut::<u8, f32>(bytes_mut);
            for r in 0..t_c {
                data[r * hc_mult] = 1.0;
            }
        }
        if let Some(flags_by_chunk) = chunk_image_flags.as_ref() {
            for (c, flags) in flags_by_chunk.iter().enumerate() {
                ensure_pool_buffer_slot(
                    &mut ced_superchunk_scratch.image_mask_bufs,
                    device,
                    c,
                    flags.len(),
                )?;
                let dst = &mut ced_superchunk_scratch.image_mask_bufs[c]
                    .as_bytes_mut()[..flags.len()];
                for (out_byte, &flag) in dst.iter_mut().zip(flags.iter()) {
                    *out_byte = u8::from(flag);
                }
            }
        }

        // Embed all chunks into their h buffers in a single command buffer so
        // superchunk setup pays one Metal round-trip instead of `k`.
        let embed_plan =
            plan_ced_superchunk_embeds(&chunk_info, h_plan.reuse_scratch_h0);
        for (c, dispatch) in embed_plan.iter().enumerate() {
            let token_bytes: &[u8] = bytemuck::cast_slice(
                &tokens[dispatch.tok_start..dispatch.tok_start + dispatch.t_c],
            );
            ensure_pool_buffer_slot(
                &mut ced_superchunk_scratch.tok_bufs,
                device,
                c,
                token_bytes.len(),
            )?;
            let dst = &mut ced_superchunk_scratch.tok_bufs[c];
            dst.as_bytes_mut()[..token_bytes.len()].copy_from_slice(token_bytes);
        }
        let embed_res = (|| -> Result<()> {
            let cb = queue.new_command_buffer()?;
            {
                let mut enc = cb.new_compute_encoder()?;
                for (c, dispatch) in embed_plan.iter().enumerate() {
                    let out = match dispatch.h_buf_index {
                        None => &scratch.h,
                        Some(idx) => &ced_superchunk_scratch.h_bufs[idx],
                    };
                    mla_kernels.embed_lookup_bf16(
                        &mut enc,
                        &ced_superchunk_scratch.tok_bufs[c],
                        embed,
                        out,
                        dispatch.t_c as u32,
                        d as u32,
                        hc_mult as u32,
                        vocab as u32,
                    );
                }
                if let Some(mm) = multimodal {
                    let vision = vision.as_ref().ok_or_else(|| {
                        anyhow!(
                            "multimodal layer-major CED prefill requires a vision encoder"
                        )
                    })?;
                    enc.memory_barrier_buffers();
                    for dispatch in &embed_plan {
                        let out = match dispatch.h_buf_index {
                            None => &scratch.h,
                            Some(idx) => &ced_superchunk_scratch.h_bufs[idx],
                        };
                        encode_chunk_splice(
                            vision,
                            &mut enc,
                            out,
                            mm,
                            dispatch.tok_start,
                            dispatch.tok_start + dispatch.t_c,
                            hc_mult as u32,
                            d as u32,
                        );
                    }
                    enc.memory_barrier_buffers();
                }
                enc.end();
            }
            cb.commit();
            cb.wait_until_completed()?;
            Ok(())
        })();
        embed_res?;

        // Precompute the per-chunk RoPE tables once for all encoder layers so
        // the `ced_mid × k` layer-chunk loop below never rebuilds 4096-token
        // sin/cos tables per layer. Not calling `begin_chunk_staging` in that
        // loop also keeps `fill_routes`'s internal route cache warm across
        // same-shape chunks (chunks 0..k-2 share `t_c`).
        precompute_ced_chunk_rope_tables(
            device,
            cfg,
            layers,
            kv_caches,
            ced_mid,
            &chunk_info,
            &mut ced_superchunk_scratch.chunk_rope,
        )?;
        while ced_superchunk_scratch.shared_states.len() < k {
            ced_superchunk_scratch
                .shared_states
                .push(SharedLayerState::new());
        }
        for c in 1..k {
            let state = &mut ced_superchunk_scratch.shared_states[c];
            state.reset();
            let t_c = chunk_info[c].2;
            state.ensure_idx_buffer(device, t_c, topk_idx)?;
        }
        shared.reset();
        ced_superchunk_scratch.shared_states[0].reset();
        std::mem::swap(shared, &mut ced_superchunk_scratch.shared_states[0]);
        // `LayerScratch`'s RoPE cache keys are private to `layer.rs`; prime
        // them with a zero-width config (no YaRN ramp) so key priming does
        // zero sin/cos work and `prepare_forward_with_opts` hits its cache on
        // every iteration. The empty tables this writes into the scratch
        // buffers are immediately replaced by swapping in the precomputed
        // full-width chunk tables below.
        let mut rope_key_cfg = cfg.clone();
        rope_key_cfg.qk_rope_head_dim = 0;
        rope_key_cfg.rope_scaling.original_max_position_embeddings = 0;
        *prefill_setup_us += setup_start.elapsed().as_micros() as u64;

        // Layer-outer, chunk-inner over full encoder layers `0..ced_mid`.
        let use_gpu_prefill_dispatch = gpu_prefill_dispatch_enabled()
            && cfg.n_routed_experts <= GPU_PREFILL_MAX_EXPERTS;
        let mut last_bank_cb: [Option<CommandBuffer>; 2] = [None, None];
        let mut engram_slot_cb: [Option<CommandBuffer>; 2] = [None, None];
        let mut last_engram_final_bank: Option<usize> = None;
        let mut last_resident_cb: Option<CommandBuffer> = None;

        let wait_cb_timed = |slot: &mut Option<CommandBuffer>,
                             gpu_us: &mut u64|
         -> Result<()> {
            if let Some(cb) = slot.take() {
                let t_wait = std::time::Instant::now();
                cb.wait_until_completed()?;
                *gpu_us += t_wait.elapsed().as_micros() as u64;
            }
            Ok(())
        };

        let drain_all_encoder_cbs = |last_bank_cb: &mut [Option<CommandBuffer>; 2],
                                     engram_slot_cb: &mut [Option<CommandBuffer>; 2],
                                     last_resident_cb: &mut Option<CommandBuffer>,
                                     gpu_us: &mut u64|
         -> Result<()> {
            wait_cb_timed(&mut engram_slot_cb[0], gpu_us)?;
            wait_cb_timed(&mut engram_slot_cb[1], gpu_us)?;
            wait_cb_timed(&mut last_bank_cb[0], gpu_us)?;
            wait_cb_timed(&mut last_bank_cb[1], gpu_us)?;
            wait_cb_timed(last_resident_cb, gpu_us)?;
            Ok(())
        };

        for i in 0..ced_mid {
            let is_offloaded =
                matches!(&layers[i].experts, LayerExpertStorage::Offloaded(_));
            let is_engram_layer = layers[i].engram.is_some();
            let engram_table_idx = layers[i].engram_table_index.unwrap_or(0);
            let can_pingpong_engram =
                use_gpu_prefill_dispatch && is_engram_layer && engram_table_idx < 2;
            if is_engram_layer && use_gpu_prefill_dispatch {
                // Ensure any previous Engram layer finished reading the shared
                // ping-pong buffer before this Engram layer stages new rows.
                wait_cb_timed(&mut engram_slot_cb[0], prefill_gpu_us)?;
                wait_cb_timed(&mut engram_slot_cb[1], prefill_gpu_us)?;
                if let Some(prev_bank) = last_engram_final_bank.take() {
                    wait_cb_timed(&mut last_bank_cb[prev_bank], prefill_gpu_us)?;
                }
                if can_pingpong_engram {
                    let needed_bytes = scratch.engram_rows_by_table[engram_table_idx].len();
                    let _ = ensure_opt_buffer(
                        &mut ced_superchunk_scratch.engram_alt_buf,
                        device,
                        needed_bytes,
                    )?;
                }
            }
            if is_offloaded {
                let j = offload_order[i].ok_or_else(|| {
                    anyhow!("missing offload order for CED superchunk layer {i}")
                })?;
                let bank_idx = j % 2;
                let next_bank = (j + 1) % 2;
                let cold_nonempty = !offload_cold[j].is_empty();
                if use_gpu_prefill_dispatch {
                    // Ensure `bank_idx` and `slot_maps[bank_idx]` are idle from
                    // layer `j - 2` before updating `slot_maps[bank_idx]`.
                    wait_cb_timed(&mut last_bank_cb[bank_idx], prefill_gpu_us)?;
                    let exp_to_slot = if cold_nonempty {
                        let t_io = std::time::Instant::now();
                        let map = staging.finish_bank_load(bank_idx)?.1;
                        *prefill_io_us += t_io.elapsed().as_micros() as u64;
                        map
                    } else {
                        HashMap::new()
                    };
                    let num_experts = cfg.n_routed_experts;
                    let (res_slots, staged_slots) = {
                        let pool = match &layers[i].experts {
                            LayerExpertStorage::Offloaded(pool) => pool,
                            LayerExpertStorage::AllResident { .. } => unreachable!(),
                        };
                        build_expert_slot_maps_from_fn(
                            num_experts,
                            |id| pool.slot_for(id).map(usize::from),
                            &exp_to_slot,
                        )?
                    };
                    let map_bytes = num_experts.max(1) * 4;
                    {
                        let res_buf = ensure_opt_buffer(
                            &mut ced_superchunk_scratch.res_slot_maps[bank_idx],
                            device,
                            map_bytes,
                        )?;
                        res_buf.as_bytes_mut()[..res_slots.len() * 4]
                            .copy_from_slice(bytemuck::cast_slice(&res_slots));
                    }
                    {
                        let staged_buf = ensure_opt_buffer(
                            &mut ced_superchunk_scratch.staged_slot_maps[bank_idx],
                            device,
                            map_bytes,
                        )?;
                        staged_buf.as_bytes_mut()[..staged_slots.len() * 4]
                            .copy_from_slice(bytemuck::cast_slice(&staged_slots));
                    }
                    let _ = ensure_opt_buffer(
                        &mut ced_superchunk_scratch.indirect_gate_up,
                        device,
                        16,
                    )?;
                    let _ = ensure_opt_buffer(
                        &mut ced_superchunk_scratch.indirect_down,
                        device,
                        16,
                    )?;

                    // On `j == 0`, `next_bank` (bank 1) is idle immediately, so
                    // kick off `j + 1`'s NVMe load before chunk 0. On `j > 0`,
                    // commit chunk 0 first so the GPU rolls continuously into
                    // layer `j` with zero bubble, then wait on `last_bank_cb[next_bank]`
                    // before overwriting `next_bank` with `j + 1`'s cold experts.
                    let mut started_next_bank = false;
                    if j == 0 {
                        if let Some(&next_l) = offload_layers.get(j + 1)
                            && !offload_cold[j + 1].is_empty()
                        {
                            let t_io = std::time::Instant::now();
                            start_ced_bank_load(
                                staging,
                                layers,
                                store,
                                next_l,
                                next_bank,
                                &offload_cold[j + 1],
                            )?;
                            *prefill_io_us += t_io.elapsed().as_micros() as u64;
                        }
                        started_next_bank = true;
                    }

                    for c in 0..k {
                        let (_, abs_start, t_c) = chunk_info[c];
                        let engram_idx = layers[i].engram_table_index;
                        let engram_ids = engram_idx
                            .and_then(|idx| rows_by_chunk[c].get(idx))
                            .map(|v| v.as_slice());
                        let use_alt_engram = can_pingpong_engram && (c % 2 == 1);
                        if is_engram_layer {
                            wait_cb_timed(&mut engram_slot_cb[c % 2], prefill_gpu_us)?;
                        }
                        if use_alt_engram {
                            let alt = ced_superchunk_scratch
                                .engram_alt_buf
                                .as_mut()
                                .expect("engram alt buffer allocated");
                            std::mem::swap(
                                &mut scratch.engram_rows_by_table[engram_table_idx],
                                alt,
                            );
                        }
                        swap_ced_superchunk_h(
                            &mut scratch.h,
                            &mut ced_superchunk_scratch.h_bufs,
                            c,
                            &h_plan,
                        );
                        std::mem::swap(
                            &mut scratch.pre,
                            &mut ced_superchunk_scratch.pre_bufs[c],
                        );
                        std::mem::swap(
                            shared,
                            &mut ced_superchunk_scratch.shared_states[c],
                        );
                        if has_multimodal {
                            std::mem::swap(
                                &mut scratch.image_mask,
                                &mut ced_superchunk_scratch.image_mask_bufs[c],
                            );
                            scratch.image_mask_active = true;
                        }
                        let mut committed_cb: Option<CommandBuffer> = None;
                        let op_res = (|| -> Result<()> {
                            *spec_engram_us += prepare_ced_superchunk_engram_layer(
                                layers,
                                scratch,
                                i,
                                c,
                                &rows_by_chunk,
                                &chunk_info,
                                &mut engram_state,
                            )?;
                            if last_engram == Some(i) && c == k - 1 {
                                maybe_prefetch_superchunk_lookahead_engram(
                                    layers,
                                    engram_hasher.as_ref(),
                                    engram_token_map.as_deref(),
                                    pending_next_chunk_engram,
                                    next_chunk_tokens,
                                    last_chunk_t,
                                    &history_after_last,
                                    engram_prefetch_enabled && !has_multimodal,
                                );
                            }
                            scratch.precompute_rope_for_chunk(
                                &rope_key_cfg,
                                &layers[i..=i],
                                &kv_caches[i..=i],
                                abs_start,
                                t_c,
                            )?;
                            swap_ced_rope_tables(
                                scratch,
                                &mut ced_superchunk_scratch.chunk_rope[c],
                                layers[i].ratio,
                                layers[i].is_kv_source,
                            );
                            let bank = if cold_nonempty {
                                Some(staging.bank(bank_idx))
                            } else {
                                None
                            };
                            let res_slot_buf = ced_superchunk_scratch.res_slot_maps[bank_idx]
                                .as_ref()
                                .expect("res_slot_map allocated");
                            let staged_slot_buf = ced_superchunk_scratch.staged_slot_maps[bank_idx]
                                .as_ref()
                                .expect("staged_slot_map allocated");
                            let indirect_gate_up = ced_superchunk_scratch
                                .indirect_gate_up
                                .as_ref()
                                .expect("indirect_gate_up allocated");
                            let indirect_down = ced_superchunk_scratch
                                .indirect_down
                                .as_ref()
                                .expect("indirect_down allocated");
                            let cb = queue.new_command_buffer()?;
                            {
                                let mut enc = cb.new_compute_encoder()?;
                                let offload = Some(OffloadCtx {
                                    device: &*device,
                                    store: store.as_ref().ok_or_else(|| {
                                        anyhow!("offloaded layer without store")
                                    })?,
                                    io_queue: io_queue.as_ref().ok_or_else(|| {
                                        anyhow!("offloaded layer without io queue")
                                    })?,
                                    io_files: &*io_files,
                                });
                                let mut args = LayerForwardArgs {
                                    cfg,
                                    kernels: &*kernels,
                                    mla_kernels: &*mla_kernels,
                                    scratch: &mut *scratch,
                                    shared: &mut *shared,
                                    cache: &mut kv_caches[i],
                                    device: &*device,
                                    start_pos: abs_start,
                                    t: t_c,
                                    engram_row_ids: engram_ids,
                                    capture_out: None,
                                    offload,
                                };
                                layers[i].encode_offloaded_phase1_with_opts(
                                    &mut enc,
                                    &mut args,
                                    false,
                                )?;
                                enc.memory_barrier_buffers();
                                encode_ced_layer_major_phase2_gpu(
                                    &mut enc,
                                    &layers[i],
                                    cfg,
                                    &*kernels,
                                    &*scratch,
                                    t_c,
                                    bank,
                                    res_slot_buf,
                                    staged_slot_buf,
                                    indirect_gate_up,
                                    indirect_down,
                                )?;
                                enc.end();
                            }
                            cb.commit();
                            committed_cb = Some(cb);
                            Ok(())
                        })();
                        swap_ced_rope_tables(
                            scratch,
                            &mut ced_superchunk_scratch.chunk_rope[c],
                            layers[i].ratio,
                            layers[i].is_kv_source,
                        );
                        std::mem::swap(
                            shared,
                            &mut ced_superchunk_scratch.shared_states[c],
                        );
                        std::mem::swap(
                            &mut scratch.pre,
                            &mut ced_superchunk_scratch.pre_bufs[c],
                        );
                        swap_ced_superchunk_h(
                            &mut scratch.h,
                            &mut ced_superchunk_scratch.h_bufs,
                            c,
                            &h_plan,
                        );
                        if has_multimodal {
                            std::mem::swap(
                                &mut scratch.image_mask,
                                &mut ced_superchunk_scratch.image_mask_bufs[c],
                            );
                            scratch.image_mask_active = false;
                        }
                        if use_alt_engram {
                            let alt = ced_superchunk_scratch
                                .engram_alt_buf
                                .as_mut()
                                .expect("engram alt buffer allocated");
                            std::mem::swap(
                                &mut scratch.engram_rows_by_table[engram_table_idx],
                                alt,
                            );
                        }
                        if let Err(err) = op_res {
                            let _ = drain_all_encoder_cbs(
                                &mut last_bank_cb,
                                &mut engram_slot_cb,
                                &mut last_resident_cb,
                                prefill_gpu_us,
                            );
                            let restore = std::mem::replace(
                                &mut ced_superchunk_scratch.shared_states[0],
                                SharedLayerState::new(),
                            );
                            *shared = restore;
                            return Err(err);
                        }
                        if let Some(cb) = committed_cb {
                            if c == k - 1 {
                                last_bank_cb[bank_idx] = Some(cb);
                                if is_engram_layer {
                                    last_engram_final_bank = Some(bank_idx);
                                }
                            } else if is_engram_layer {
                                engram_slot_cb[c % 2] = Some(cb);
                            }
                        }
                        if is_engram_layer && c == k - 1 {
                            flush_ced_superchunk_engram_overlays(
                                &layers[i],
                                &mut engram_state,
                                i,
                            );
                        }
                        if !started_next_bank {
                            // Layer `j` chunk 0 is already queued on the GPU;
                            // wait for layer `j - 1` to finish reading `next_bank`,
                            // then kick off layer `j + 1`'s cold experts into `next_bank`.
                            wait_cb_timed(&mut last_bank_cb[next_bank], prefill_gpu_us)?;
                            if let Some(&next_l) = offload_layers.get(j + 1)
                                && !offload_cold[j + 1].is_empty()
                            {
                                let t_io = std::time::Instant::now();
                                start_ced_bank_load(
                                    staging,
                                    layers,
                                    store,
                                    next_l,
                                    next_bank,
                                    &offload_cold[j + 1],
                                )?;
                                *prefill_io_us += t_io.elapsed().as_micros() as u64;
                            }
                            started_next_bank = true;
                        }
                    }
                } else {
                    // Legacy CPU route-packing fallback (`BF_GPU_PREFILL_DISPATCH=0`).
                    drain_all_encoder_cbs(
                        &mut last_bank_cb,
                        &mut engram_slot_cb,
                        &mut last_resident_cb,
                        prefill_gpu_us,
                    )?;
                    if let Some(&next_l) = offload_layers.get(j + 1)
                        && !offload_cold[j + 1].is_empty()
                    {
                        let t_io = std::time::Instant::now();
                        start_ced_bank_load(
                            staging,
                            layers,
                            store,
                            next_l,
                            next_bank,
                            &offload_cold[j + 1],
                        )?;
                        *prefill_io_us += t_io.elapsed().as_micros() as u64;
                    }
                    let mut exp_to_slot: HashMap<u16, usize> = HashMap::new();
                    for c in 0..k {
                        let (_, abs_start, t_c) = chunk_info[c];
                        let engram_idx = layers[i].engram_table_index;
                        let engram_ids = engram_idx
                            .and_then(|idx| rows_by_chunk[c].get(idx))
                            .map(|v| v.as_slice());
                        swap_ced_superchunk_h(
                            &mut scratch.h,
                            &mut ced_superchunk_scratch.h_bufs,
                            c,
                            &h_plan,
                        );
                        std::mem::swap(
                            &mut scratch.pre,
                            &mut ced_superchunk_scratch.pre_bufs[c],
                        );
                        std::mem::swap(
                            shared,
                            &mut ced_superchunk_scratch.shared_states[c],
                        );
                        if has_multimodal {
                            std::mem::swap(
                                &mut scratch.image_mask,
                                &mut ced_superchunk_scratch.image_mask_bufs[c],
                            );
                            scratch.image_mask_active = true;
                        }
                        let op_res = (|| -> Result<()> {
                            *spec_engram_us += prepare_ced_superchunk_engram_layer(
                                layers,
                                scratch,
                                i,
                                c,
                                &rows_by_chunk,
                                &chunk_info,
                                &mut engram_state,
                            )?;
                            if last_engram == Some(i) && c == k - 1 {
                                maybe_prefetch_superchunk_lookahead_engram(
                                    layers,
                                    engram_hasher.as_ref(),
                                    engram_token_map.as_deref(),
                                    pending_next_chunk_engram,
                                    next_chunk_tokens,
                                    last_chunk_t,
                                    &history_after_last,
                                    engram_prefetch_enabled && !has_multimodal,
                                );
                            }
                            scratch.precompute_rope_for_chunk(
                                &rope_key_cfg,
                                &layers[i..=i],
                                &kv_caches[i..=i],
                                abs_start,
                                t_c,
                            )?;
                            swap_ced_rope_tables(
                                scratch,
                                &mut ced_superchunk_scratch.chunk_rope[c],
                                layers[i].ratio,
                                layers[i].is_kv_source,
                            );
                            let cb = queue.new_command_buffer()?;
                            {
                                let mut enc = cb.new_compute_encoder()?;
                                let offload = Some(OffloadCtx {
                                    device: &*device,
                                    store: store.as_ref().ok_or_else(|| {
                                        anyhow!("offloaded layer without store")
                                    })?,
                                    io_queue: io_queue.as_ref().ok_or_else(|| {
                                        anyhow!("offloaded layer without io queue")
                                    })?,
                                    io_files: &*io_files,
                                });
                                let mut args = LayerForwardArgs {
                                    cfg,
                                    kernels: &*kernels,
                                    mla_kernels: &*mla_kernels,
                                    scratch: &mut *scratch,
                                    shared: &mut *shared,
                                    cache: &mut kv_caches[i],
                                    device: &*device,
                                    start_pos: abs_start,
                                    t: t_c,
                                    engram_row_ids: engram_ids,
                                    capture_out: None,
                                    offload,
                                };
                                layers[i].encode_offloaded_phase1_with_opts(
                                    &mut enc,
                                    &mut args,
                                    false,
                                )?;
                                enc.memory_barrier_buffers();
                                enc.end();
                            }
                            let started = if t_c > 1 {
                                Some(std::time::Instant::now())
                            } else {
                                None
                            };
                            cb.commit();
                            cb.wait_until_completed()?;
                            if let Some(started) = started {
                                *prefill_phase1_us +=
                                    started.elapsed().as_micros() as u64;
                            }
                            if c == 0 && cold_nonempty {
                                let t_io = std::time::Instant::now();
                                exp_to_slot = staging.finish_bank_load(bank_idx)?.1;
                                *prefill_io_us += t_io.elapsed().as_micros() as u64;
                            }
                            let bank = if cold_nonempty {
                                Some(staging.bank(bank_idx))
                            } else {
                                None
                            };
                            let t_phase2 = std::time::Instant::now();
                            let gpu_us = encode_ced_layer_major_phase2(
                                queue,
                                &mut layers[i],
                                cfg,
                                &*kernels,
                                &mut *scratch,
                                t_c,
                                bank,
                                &exp_to_slot,
                            )?;
                            let phase2_wall_us =
                                t_phase2.elapsed().as_micros() as u64;
                            *prefill_gpu_us += gpu_us.saturating_add(
                                phase2_wall_us.saturating_sub(gpu_us),
                            );
                            Ok(())
                        })();
                        swap_ced_rope_tables(
                            scratch,
                            &mut ced_superchunk_scratch.chunk_rope[c],
                            layers[i].ratio,
                            layers[i].is_kv_source,
                        );
                        std::mem::swap(
                            shared,
                            &mut ced_superchunk_scratch.shared_states[c],
                        );
                        std::mem::swap(
                            &mut scratch.pre,
                            &mut ced_superchunk_scratch.pre_bufs[c],
                        );
                        swap_ced_superchunk_h(
                            &mut scratch.h,
                            &mut ced_superchunk_scratch.h_bufs,
                            c,
                            &h_plan,
                        );
                        if has_multimodal {
                            std::mem::swap(
                                &mut scratch.image_mask,
                                &mut ced_superchunk_scratch.image_mask_bufs[c],
                            );
                            scratch.image_mask_active = false;
                        }
                        if let Err(err) = op_res {
                            let restore = std::mem::replace(
                                &mut ced_superchunk_scratch.shared_states[0],
                                SharedLayerState::new(),
                            );
                            *shared = restore;
                            return Err(err);
                        }
                        if is_engram_layer && c == k - 1 {
                            flush_ced_superchunk_engram_overlays(
                                &layers[i],
                                &mut engram_state,
                                i,
                            );
                        }
                    }
                }
            } else {
                // Resident encoder layer: stream all chunks back-to-back on GPU
                // when `use_gpu_prefill_dispatch` is active (zero mid-layer waits).
                let is_resident_moe = layers[i].num_experts > 0 && layers[i].topk > 0;
                let mut prev_resident_t: Option<usize> = None;
                for c in 0..k {
                    let (_, abs_start, t_c) = chunk_info[c];
                    let engram_idx = layers[i].engram_table_index;
                    let engram_ids = engram_idx
                        .and_then(|idx| rows_by_chunk[c].get(idx))
                        .map(|v| v.as_slice());
                    let use_alt_engram = can_pingpong_engram && (c % 2 == 1);
                    if use_gpu_prefill_dispatch {
                        if is_engram_layer {
                            wait_cb_timed(&mut engram_slot_cb[c % 2], prefill_gpu_us)?;
                        }
                        // On resident MoE layers, `fill_routes` writes `route_token_idx`
                        // when `t_c` changes (typically only on the final partial chunk).
                        if is_resident_moe
                            && prev_resident_t.is_some_and(|prev| prev != t_c)
                        {
                            wait_cb_timed(&mut last_resident_cb, prefill_gpu_us)?;
                        }
                    }
                    if use_alt_engram {
                        let alt = ced_superchunk_scratch
                            .engram_alt_buf
                            .as_mut()
                            .expect("engram alt buffer allocated");
                        std::mem::swap(
                            &mut scratch.engram_rows_by_table[engram_table_idx],
                            alt,
                        );
                    }
                    swap_ced_superchunk_h(
                        &mut scratch.h,
                        &mut ced_superchunk_scratch.h_bufs,
                        c,
                        &h_plan,
                    );
                    std::mem::swap(
                        &mut scratch.pre,
                        &mut ced_superchunk_scratch.pre_bufs[c],
                    );
                    std::mem::swap(
                        shared,
                        &mut ced_superchunk_scratch.shared_states[c],
                    );
                    if has_multimodal {
                        std::mem::swap(
                            &mut scratch.image_mask,
                            &mut ced_superchunk_scratch.image_mask_bufs[c],
                        );
                        scratch.image_mask_active = true;
                    }
                    let mut committed_cb: Option<CommandBuffer> = None;
                    let op_res = (|| -> Result<()> {
                        *spec_engram_us += prepare_ced_superchunk_engram_layer(
                            layers,
                            scratch,
                            i,
                            c,
                            &rows_by_chunk,
                            &chunk_info,
                            &mut engram_state,
                        )?;
                        if last_engram == Some(i) && c == k - 1 {
                            maybe_prefetch_superchunk_lookahead_engram(
                                layers,
                                engram_hasher.as_ref(),
                                engram_token_map.as_deref(),
                                pending_next_chunk_engram,
                                next_chunk_tokens,
                                last_chunk_t,
                                &history_after_last,
                                engram_prefetch_enabled && !has_multimodal,
                            );
                        }
                        scratch.precompute_rope_for_chunk(
                            &rope_key_cfg,
                            &layers[i..=i],
                            &kv_caches[i..=i],
                            abs_start,
                            t_c,
                        )?;
                        swap_ced_rope_tables(
                            scratch,
                            &mut ced_superchunk_scratch.chunk_rope[c],
                            layers[i].ratio,
                            layers[i].is_kv_source,
                        );
                        let cb = queue.new_command_buffer()?;
                        {
                            let mut enc = cb.new_compute_encoder()?;
                            let mut args = LayerForwardArgs {
                                cfg,
                                kernels: &*kernels,
                                mla_kernels: &*mla_kernels,
                                scratch: &mut *scratch,
                                shared: &mut *shared,
                                cache: &mut kv_caches[i],
                                device: &*device,
                                start_pos: abs_start,
                                t: t_c,
                                engram_row_ids: engram_ids,
                                capture_out: None,
                                offload: None,
                            };
                            layers[i].encode_resident_with_opts(
                                &mut enc,
                                &mut args,
                                false,
                            )?;
                            enc.end();
                        }
                        if use_gpu_prefill_dispatch {
                            cb.commit();
                            committed_cb = Some(cb);
                        } else {
                            let started = if t_c > 1 {
                                Some(std::time::Instant::now())
                            } else {
                                None
                            };
                            cb.commit();
                            cb.wait_until_completed()?;
                            if let Some(started) = started {
                                *prefill_phase1_us +=
                                    started.elapsed().as_micros() as u64;
                            }
                        }
                        Ok(())
                    })();
                    swap_ced_rope_tables(
                        scratch,
                        &mut ced_superchunk_scratch.chunk_rope[c],
                        layers[i].ratio,
                        layers[i].is_kv_source,
                    );
                    std::mem::swap(
                        shared,
                        &mut ced_superchunk_scratch.shared_states[c],
                    );
                    std::mem::swap(
                        &mut scratch.pre,
                        &mut ced_superchunk_scratch.pre_bufs[c],
                    );
                    swap_ced_superchunk_h(
                        &mut scratch.h,
                        &mut ced_superchunk_scratch.h_bufs,
                        c,
                        &h_plan,
                    );
                    if has_multimodal {
                        std::mem::swap(
                            &mut scratch.image_mask,
                            &mut ced_superchunk_scratch.image_mask_bufs[c],
                        );
                        scratch.image_mask_active = false;
                    }
                    if use_alt_engram {
                        let alt = ced_superchunk_scratch
                            .engram_alt_buf
                            .as_mut()
                            .expect("engram alt buffer allocated");
                        std::mem::swap(
                            &mut scratch.engram_rows_by_table[engram_table_idx],
                            alt,
                        );
                    }
                    if let Err(err) = op_res {
                        let _ = drain_all_encoder_cbs(
                            &mut last_bank_cb,
                            &mut engram_slot_cb,
                            &mut last_resident_cb,
                            prefill_gpu_us,
                        );
                        let restore = std::mem::replace(
                            &mut ced_superchunk_scratch.shared_states[0],
                            SharedLayerState::new(),
                        );
                        *shared = restore;
                        return Err(err);
                    }
                    if let Some(cb) = committed_cb {
                        if is_engram_layer {
                            engram_slot_cb[c % 2] = Some(cb);
                        } else {
                            last_resident_cb = Some(cb);
                        }
                    }
                    if is_engram_layer && c == k - 1 {
                        flush_ced_superchunk_engram_overlays(
                            &layers[i],
                            &mut engram_state,
                            i,
                        );
                    }
                    prev_resident_t = Some(t_c);
                }
            }
            if let Some(cb) = prefill_progress_cb.as_ref()
                && !sc_chunks.is_empty()
            {
                let sc_start = sc_chunks[0].start;
                let sc_end = sc_chunks[sc_chunks.len() - 1].end;
                let sc_tokens = sc_end.saturating_sub(sc_start);
                let denom = ced_mid.saturating_add(if run_final_tail_decoder { 4 } else { 1 }).max(1);
                let approx_done = sc_start.saturating_add(
                    sc_tokens.saturating_mul(i.saturating_add(1)) / denom,
                );
                cb(approx_done, prefill_timing_start.elapsed().as_secs_f64());
            }
        }

        // Drain all pipelined encoder command buffers before layer `ced_mid`
        // re-stages RoPE scratch buffers or decoder tail reuses staging bank 0.
        drain_all_encoder_cbs(
            &mut last_bank_cb,
            &mut engram_slot_cb,
            &mut last_resident_cb,
            prefill_gpu_us,
        )?;

        // Layer `ced_mid`: KV-compress-only encoder layer across all chunks
        // before the final one; the final `TailOnly` chunk is handled by the
        // fused decoder-tail pass below when `run_final_tail_decoder` is set.
        let mid_skip_chunks = if run_final_tail_decoder { k - 1 } else { k };
        for c in 0..mid_skip_chunks {
            let (_, abs_start, t_c) = chunk_info[c];
            let engram_idx = layers[ced_mid].engram_table_index;
            let engram_ids = engram_idx
                .and_then(|idx| rows_by_chunk[c].get(idx))
                .map(|v| v.as_slice());
            swap_ced_superchunk_h(
                &mut scratch.h,
                &mut ced_superchunk_scratch.h_bufs,
                c,
                &h_plan,
            );
            std::mem::swap(
                &mut scratch.pre,
                &mut ced_superchunk_scratch.pre_bufs[c],
            );
            std::mem::swap(
                shared,
                &mut ced_superchunk_scratch.shared_states[c],
            );
            let op_res = (|| -> Result<()> {
                scratch.begin_chunk_staging();
                *spec_engram_us += prepare_ced_superchunk_engram_layer(
                    layers,
                    scratch,
                    ced_mid,
                    c,
                    &rows_by_chunk,
                    &chunk_info,
                    &mut engram_state,
                )?;
                let cb = queue.new_command_buffer()?;
                {
                    let mut enc = cb.new_compute_encoder()?;
                    let mut args = LayerForwardArgs {
                        cfg,
                        kernels: &*kernels,
                        mla_kernels: &*mla_kernels,
                        scratch: &mut *scratch,
                        shared: &mut *shared,
                        cache: &mut kv_caches[ced_mid],
                        device: &*device,
                        start_pos: abs_start,
                        t: t_c,
                        engram_row_ids: engram_ids,
                        capture_out: None,
                        offload: None,
                    };
                    layers[ced_mid].encode_ced_kv_only(&mut enc, &mut args)?;
                    enc.end();
                }
                let started = if t_c > 1 {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                cb.commit();
                cb.wait_until_completed()?;
                if let Some(started) = started {
                    *prefill_phase1_us += started.elapsed().as_micros() as u64;
                }
                Ok(())
            })();
            std::mem::swap(
                shared,
                &mut ced_superchunk_scratch.shared_states[c],
            );
            std::mem::swap(
                &mut scratch.pre,
                &mut ced_superchunk_scratch.pre_bufs[c],
            );
            swap_ced_superchunk_h(
                &mut scratch.h,
                &mut ced_superchunk_scratch.h_bufs,
                c,
                &h_plan,
            );
            if let Err(err) = op_res {
                let restore = std::mem::replace(
                    &mut ced_superchunk_scratch.shared_states[0],
                    SharedLayerState::new(),
                );
                *shared = restore;
                return Err(err);
            }
        }

        if !run_final_tail_decoder {
            // Mirror the chunk-outer SkipDecoder decoder-cache offset update.
            let decoder_abs_end = start_pos + superchunk_end;
            for cache in kv_caches.iter_mut().skip(ced_mid + 1) {
                cache.offset = decoder_abs_end;
                cache.local_len = 0;
            }
            *engram_history = history_after_last;
            let restore = std::mem::replace(
                &mut ced_superchunk_scratch.shared_states[0],
                SharedLayerState::new(),
            );
            *shared = restore;
            return Ok(0);
        }

        // Time the fused decoder-tail pass (including its decoder-layer
        // phase1/phase2 and final head) so `[prefill] timing` can report it
        // separately from the encoder superchunk prefix.
        let dec_wall_start = std::time::Instant::now();
        // Fused final `TailOnly` superchunk: swap the final chunk's pooled
        // hidden/pre/shared buffers into the active scratch slots for the
        // decoder-tail pass; the leading chunks' pooled buffers stay in
        // `ced_superchunk_scratch` for reuse by the next superchunk/prefill.
        let ctx = tail_ctx.take().expect("fused-tail context checked above");

        let (_, final_abs_start, final_t_last) = chunk_info[k - 1];
        debug_assert_eq!(final_t_last, t_last);
        let tail = final_tail;
        let tail_abs_start = final_abs_start + (t_last - tail);
        let final_abs_end = final_abs_start + t_last;
        let num_layers = layers.len();
        let blind_prefetch_min_t = prefill_blind_prefetch_min_t();

        // Prefetch the first offloaded decoder-tail layer's cold experts so
        // its NVMe load overlaps the layer-`ced_mid` prefix and decoder-tail
        // dense phase (mirrors the chunk-outer cross-layer prefetch).
        if should_blind_prefetch_next_layer(tail, blind_prefetch_min_t)
            && let Some(first_dec) = (ced_mid..num_layers).find(|&i| {
                matches!(&layers[i].experts, LayerExpertStorage::Offloaded(_))
            })
        {
            let (cfg_idx, cold, ranges) = match &layers[first_dec].experts {
                LayerExpertStorage::Offloaded(pool) => (
                    layers[first_dec].cfg_layer_idx,
                    pool.non_resident_experts(),
                    pool.ranges(),
                ),
                LayerExpertStorage::AllResident { .. } => unreachable!(),
            };
            if !cold.is_empty() {
                let n = cold.len().min(staging.bank_slots());
                let store_ref = store.as_ref().ok_or_else(|| {
                    anyhow!("offloaded layer without store")
                })?;
                let t_io = std::time::Instant::now();
                let use_ubc_cache = prefill_bank_load_use_ubc(
                    cfg_idx,
                    tail,
                    prefill_small_ubc_enabled(),
                );
                staging.start_bank_load_with_cache_mode(
                    0,
                    cfg_idx,
                    &cold[..n],
                    ranges,
                    store_ref,
                    use_ubc_cache,
                )?;
                *prefill_io_us += t_io.elapsed().as_micros() as u64;
            }
        }

        // Position the decoder caches at the start of the final chunk, then
        // swap the final chunk's buffers/shared state into the scratch slots
        // (the caller's scratch buffers are held in the final chunk's pooled
        // slots and restored before returning).
        for cache in kv_caches.iter_mut().skip(ced_mid + 1) {
            cache.offset = final_abs_start;
            cache.local_len = 0;
        }
        std::mem::swap(
            &mut scratch.h,
            &mut ced_superchunk_scratch.h_bufs[k - 1],
        );
        std::mem::swap(
            &mut scratch.pre,
            &mut ced_superchunk_scratch.pre_bufs[k - 1],
        );
        std::mem::swap(
            shared,
            &mut ced_superchunk_scratch.shared_states[k - 1],
        );

        let tail_result: Result<()> = (|| -> Result<()> {
            // Layer `ced_mid`: KV-compress all `t_last` rows, then slice the
            // last `tail` rows of h/pre to row 0.
            scratch.begin_chunk_staging();
            let engram_idx = layers[ced_mid].engram_table_index;
            let engram_ids = engram_idx
                .and_then(|idx| rows_by_chunk[k - 1].get(idx))
                .map(|v| v.as_slice());
            {
                let cb = queue.new_command_buffer()?;
                {
                    let mut enc = cb.new_compute_encoder()?;
                    let mut args = LayerForwardArgs {
                        cfg,
                        kernels: &*kernels,
                        mla_kernels: &*mla_kernels,
                        scratch: &mut *scratch,
                        shared: &mut *shared,
                        cache: &mut kv_caches[ced_mid],
                        device: &*device,
                        start_pos: final_abs_start,
                        t: t_last,
                        engram_row_ids: engram_ids,
                        capture_out: None,
                        offload: None,
                    };
                    layers[ced_mid].encode_ced_tail_kv_and_slice(
                        &mut enc,
                        &mut args,
                        tail,
                    )?;
                    enc.end();
                }
                let started = std::time::Instant::now();
                cb.commit();
                cb.wait_until_completed()?;
                *prefill_phase1_us += started.elapsed().as_micros() as u64;
            }
            // Mirror the chunk-outer `mid_split` reset after the layer
            // `ced_mid` side prefix.
            for cache in kv_caches.iter_mut().skip(ced_mid) {
                cache.local_len = 0;
            }
            if let Some(flags_by_chunk) = chunk_image_flags.as_ref() {
                let last_flags = &flags_by_chunk[k - 1];
                let tail_mask: Vec<u8> = last_flags[t_last - tail..t_last]
                    .iter()
                    .map(|&flag| u8::from(flag))
                    .collect();
                scratch.set_image_mask(&tail_mask);
            }

            // Decoder-tail loop over `ced_mid..num_layers` on the retained
            // `tail` rows, bit-identical to the chunk-outer `TailOnly` path.
            for i in ced_mid..num_layers {
                scratch.begin_chunk_staging();
                let is_offloaded = matches!(
                    &layers[i].experts,
                    LayerExpertStorage::Offloaded(_)
                );
                let skip_kv = i == ced_mid;
                let capture_out = if ctx.capture_dspark {
                    let buf = ctx.hidden.ok_or_else(|| {
                        anyhow!("fused-tail CED missing dspark hidden buffer")
                    })?;
                    Some(CaptureOut {
                        buffer: buf,
                        byte_offset: 0,
                    })
                } else {
                    None
                };
                let engram_idx = layers[i].engram_table_index;
                let engram_ids = engram_idx
                    .and_then(|idx| rows_by_chunk[k - 1].get(idx))
                    .map(|v| v.as_slice());
                {
                    let cb = queue.new_command_buffer()?;
                    {
                        let mut enc = cb.new_compute_encoder()?;
                        let offload = if is_offloaded {
                            Some(OffloadCtx {
                                device: &*device,
                                store: store.as_ref().ok_or_else(|| {
                                    anyhow!("offloaded layer without store")
                                })?,
                                io_queue: io_queue.as_ref().ok_or_else(|| {
                                    anyhow!("offloaded layer without io queue")
                                })?,
                                io_files: &*io_files,
                            })
                        } else {
                            None
                        };
                        let mut args = LayerForwardArgs {
                            cfg,
                            kernels: &*kernels,
                            mla_kernels: &*mla_kernels,
                            scratch: &mut *scratch,
                            shared: &mut *shared,
                            cache: &mut kv_caches[i],
                            device: &*device,
                            start_pos: tail_abs_start,
                            t: tail,
                            engram_row_ids: engram_ids,
                            capture_out,
                            offload,
                        };
                        if is_offloaded {
                            layers[i].encode_offloaded_phase1_with_opts(
                                &mut enc,
                                &mut args,
                                skip_kv,
                            )?;
                            enc.memory_barrier_buffers();
                        } else {
                            layers[i].encode_resident_with_opts(
                                &mut enc,
                                &mut args,
                                skip_kv,
                            )?;
                        }
                        enc.end();
                    }
                    if i > ced_mid {
                        kv_caches[i].offset = final_abs_end;
                    }
                    kv_caches[i].local_len = tail.min(ced_window);
                    let started = std::time::Instant::now();
                    cb.commit();
                    cb.wait_until_completed()?;
                    *prefill_phase1_us +=
                        started.elapsed().as_micros() as u64;
                }
                if is_offloaded {
                    if tail > 1 {
                        let t_phase2 = std::time::Instant::now();
                        let (io_us, gpu_us) = {
                            let next_j = ((i + 1)..num_layers).find(|&j| {
                                matches!(
                                    &layers[j].experts,
                                    LayerExpertStorage::Offloaded(_)
                                )
                            });
                            let (head_layers, tail_layers) =
                                layers.split_at_mut(i + 1);
                            let layer = &mut head_layers[i];
                            let next_prefetch: Option<(
                                usize,
                                Vec<u16>,
                                &[bf_offload::ExpertFileRanges],
                            )> = if should_blind_prefetch_next_layer(
                                tail,
                                blind_prefetch_min_t,
                            ) {
                                next_j.and_then(|j| {
                                    let next_layer = &tail_layers[j - (i + 1)];
                                    if let LayerExpertStorage::Offloaded(pool) =
                                        &next_layer.experts
                                    {
                                        Some((
                                            next_layer.cfg_layer_idx,
                                            pool.non_resident_experts(),
                                            pool.ranges(),
                                        ))
                                    } else {
                                        None
                                    }
                                })
                            } else {
                                None
                            };
                            let next_prefetch_ref = next_prefetch.as_ref().map(
                                |(j, cold, ranges)| {
                                    (*j, cold.as_slice(), *ranges)
                                },
                            );
                            let offload = Some(OffloadCtx {
                                device: &*device,
                                store: store.as_ref().ok_or_else(|| {
                                    anyhow!("offloaded layer without store")
                                })?,
                                io_queue: io_queue.as_ref().ok_or_else(|| {
                                    anyhow!("offloaded layer without io queue")
                                })?,
                                io_files: &*io_files,
                            });
                            let mut args = LayerForwardArgs {
                                cfg,
                                kernels: &*kernels,
                                mla_kernels: &*mla_kernels,
                                scratch: &mut *scratch,
                                shared: &mut *shared,
                                cache: &mut kv_caches[i],
                                device: &*device,
                                start_pos: tail_abs_start,
                                t: tail,
                                engram_row_ids: engram_ids,
                                capture_out: None,
                                offload,
                            };
                            layer.run_offloaded_prefill_phase2_staged(
                                queue,
                                &mut args,
                                staging,
                                next_prefetch_ref,
                            )?
                        };
                        let phase2_wall_us =
                            t_phase2.elapsed().as_micros() as u64;
                        *prefill_io_us += io_us;
                        // Attribute host route/encode overhead inside the
                        // staged phase2 call to `gpu` so the reported buckets
                        // account for the full phase2 wall time.
                        *prefill_gpu_us += gpu_us.saturating_add(
                            phase2_wall_us
                                .saturating_sub(io_us.saturating_add(gpu_us)),
                        );
                    } else {
                        let t_resolve = std::time::Instant::now();
                        {
                            let offload = Some(OffloadCtx {
                                device: &*device,
                                store: store.as_ref().ok_or_else(|| {
                                    anyhow!("offloaded layer without store")
                                })?,
                                io_queue: io_queue.as_ref().ok_or_else(|| {
                                    anyhow!("offloaded layer without io queue")
                                })?,
                                io_files: &*io_files,
                            });
                            let mut args = LayerForwardArgs {
                                cfg,
                                kernels: &*kernels,
                                mla_kernels: &*mla_kernels,
                                scratch: &mut *scratch,
                                shared: &mut *shared,
                                cache: &mut kv_caches[i],
                                device: &*device,
                                start_pos: tail_abs_start,
                                t: tail,
                                engram_row_ids: engram_ids,
                                capture_out: None,
                                offload,
                            };
                            layers[i].resolve_offloaded_routes(&mut args)?;
                        }
                        *prefill_io_us +=
                            t_resolve.elapsed().as_micros() as u64;
                        let t_gpu = std::time::Instant::now();
                        let cb = queue.new_command_buffer()?;
                        {
                            let mut enc = cb.new_compute_encoder()?;
                            layers[i].encode_map_experts_to_slots(
                                &mut enc,
                                &*scratch,
                                &*kernels,
                                tail,
                                i as u32,
                            )?;
                            let args = LayerForwardArgs {
                                cfg,
                                kernels: &*kernels,
                                mla_kernels: &*mla_kernels,
                                scratch: &mut *scratch,
                                shared: &mut *shared,
                                cache: &mut kv_caches[i],
                                device: &*device,
                                start_pos: tail_abs_start,
                                t: tail,
                                engram_row_ids: engram_ids,
                                capture_out: None,
                                offload: None,
                            };
                            layers[i]
                                .encode_offloaded_phase2(&mut enc, &args)?;
                            enc.end();
                        }
                        cb.commit();
                        cb.wait_until_completed()?;
                        *prefill_gpu_us +=
                            t_gpu.elapsed().as_micros() as u64;
                    }
                }
            }

            // Final HC pre-mix + norm + vocabulary head (+ optional sparse
            // target extraction / greedy argmax), identical to the TailOnly
            // chunk-outer tail pass.
            let final_t = tail;
            let mut cb_sparse_rows: Option<usize> = None;
            {
                let cb = queue.new_command_buffer()?;
                {
                    let mut enc = cb.new_compute_encoder()?;
                    kernels.hc_pre_norm_bf16(
                        &mut enc,
                        &scratch.h,
                        &scratch.pre,
                        final_norm,
                        &scratch.x,
                        None,
                        final_t as u32,
                        d as u32,
                        false,
                    );
                    enc.memory_barrier_buffers();
                    if ctx.last_logit_only {
                        encode_head_offset(
                            &mut enc,
                            &kernels.head_bf16_fp32,
                            &scratch.x,
                            (final_t - 1) * d * 2,
                            head,
                            ctx.logits,
                            0,
                            1,
                            vocab as u32,
                            d as u32,
                        );
                    } else {
                        kernels.head_bf16_fp32(
                            &mut enc,
                            &scratch.x,
                            head,
                            ctx.logits,
                            final_t as u32,
                            vocab as u32,
                            d as u32,
                        );
                    }
                    enc.memory_barrier_buffers();
                    if let Some(filter) = ctx.stochastic_filter {
                        let sparse_rows = if ctx.last_logit_only {
                            Some(1usize)
                        } else {
                            Some(final_t)
                        };
                        if let Some(rows) = sparse_rows.filter(|&r| {
                            r > 0 && r <= MAX_SPARSE_TARGET_ROWS
                        }) {
                            encode_sparse_target_extraction(
                                &kernels,
                                &mut enc,
                                ctx.logits,
                                &scratch,
                                rows,
                                vocab,
                                filter,
                            );
                            cb_sparse_rows = Some(rows);
                        } else {
                            *ctx.sparse_target_ok = false;
                        }
                    }
                    if ctx.greedy_only {
                        let (logit_off, argmax_rows) = if ctx.last_logit_only {
                            (0, 1)
                        } else {
                            (0, final_t as u32)
                        };
                        kernels.argmax_rows_f32_at(
                            &mut enc,
                            ctx.logits,
                            logit_off,
                            &scratch.argmax_out,
                            0,
                            argmax_rows,
                            vocab as u32,
                        );
                        enc.memory_barrier_buffers();
                    }
                    enc.end();
                }
                let started = std::time::Instant::now();
                cb.commit();
                cb.wait_until_completed()?;
                *prefill_phase1_us += started.elapsed().as_micros() as u64;
            }
            if let Some(rows) = cb_sparse_rows {
                let parsed = read_scratch_sparse_target_rows(&scratch, rows);
                append_sparse_rows(ctx.sparse_target_parts, parsed);
            }
            if ctx.greedy_only {
                let greedy_rows = if ctx.last_logit_only { 1 } else { tail };
                let bytes = scratch.argmax_out.as_bytes();
                for r in 0..greedy_rows {
                    let o = r * 4;
                    ctx.greedy_tokens.push(u32::from_le_bytes([
                        bytes[o],
                        bytes[o + 1],
                        bytes[o + 2],
                        bytes[o + 3],
                    ]));
                }
            }
            Ok(())
        })();

        // Restore the caller-owned scratch/shared slots before propagating any
        // error; the final chunk's transient buffers are dropped here.
        std::mem::swap(
            &mut scratch.h,
            &mut ced_superchunk_scratch.h_bufs[k - 1],
        );
        std::mem::swap(
            &mut scratch.pre,
            &mut ced_superchunk_scratch.pre_bufs[k - 1],
        );
        std::mem::swap(
            shared,
            &mut ced_superchunk_scratch.shared_states[k - 1],
        );
        let restore = std::mem::replace(
            &mut ced_superchunk_scratch.shared_states[0],
            SharedLayerState::new(),
        );
        *shared = restore;
        scratch.clear_image_mask();
        *engram_history = history_after_last;
        tail_result?;
        Ok(dec_wall_start.elapsed().as_micros() as u64)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_with_engram_history_mode(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        engram_history: &mut Vec<i64>,
        start_pos: usize,
        capture_dspark: bool,
        greedy_only: bool,
        last_logit_only: bool,
        multimodal: Option<MultimodalPrefill<'_>>,
        ced_mode: PrefillCedMode,
        next_chunk_tokens: Option<&[u32]>,
        stochastic_filter: Option<StochasticTargetFilter>,
    ) -> Result<ForwardOutput> {
        self.last_step_miss_experts = 0;
        let prefill_timing_start = std::time::Instant::now();
        let prefill_phase1_start = self.prefill_phase1_us;
        let prefill_setup_start = self.prefill_setup_us;
        let prefill_io_start = self.prefill_io_us;
        let prefill_gpu_start = self.prefill_gpu_us;
        let prefill_engram_start = self.spec_engram_us;
        let mut prefill_dec_wall_us = 0u64;
        let vocab = self.config.text_config.vocab_size;
        let d = self.config.text_config.hidden_size;
        let image_token_id = self.image_token_id;
        let total_t = tokens.len();
        if kv_caches.len() != self.layers.len() {
            bail!(
                "kv_caches length {} != layers {}",
                kv_caches.len(),
                self.layers.len()
            );
        }
        for (i, cache) in kv_caches.iter().enumerate() {
            if cache.offset != start_pos {
                bail!(
                    "layer {i} cache offset {} != start_pos {start_pos}",
                    cache.offset
                );
            }
        }
        let ced_window = self.config.text_config.sliding_window.max(1);
        let ced_tail = resolve_ced_decoder_tail_tokens(&self.config.text_config);
        let ced_mid = self.config.text_config.num_hidden_layers / 2;
        let ced_enabled = ced_mode != PrefillCedMode::Off && self.ced_prefill_enabled();
        let ced_skip_decoder =
            ced_enabled && ced_mode == PrefillCedMode::SkipDecoder;
        let chunk_size = self.scratch.max_rows.max(1);
        let chunk_schedule = plan_prefill_chunks(
            total_t,
            chunk_size,
            ced_enabled,
            ced_mode,
            ced_tail,
        );
        let logit_rows = if last_logit_only || ced_skip_decoder {
            1
        } else {
            total_t.max(1)
        };
        let logits_bytes = logit_rows
            .checked_mul(vocab)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("logits buffer size overflow"))?;
        // Clone the cheap Arc-backed device handle so the layer-major CED
        // superchunk path can mutably borrow `self` while `device` stays live.
        let device_owned = self.device.clone();
        let device = &device_owned;
        // Reuse a pooled decode-sized logits buffer across verification depths
        // (`T = 1..=16`) and single-row prefill heads so normal decode cycles
        // perform no Metal buffer allocations.
        let mut logits = if logit_rows <= MAX_POOLED_DECODE_ROWS
            && self.decode_logits_pool.slot_len() >= logits_bytes
        {
            self.next_decode_logits()
        } else {
            device.new_buffer(logits_bytes)?
        };
        let target_count = self
            .config
            .text_config
            .dspark_target_layer_ids
            .len()
            .max(1);
        let hidden_cols = target_count * d;
        let want_hidden = capture_dspark && !ced_skip_decoder;
        let tail_only_hidden =
            ced_enabled && ced_mode == PrefillCedMode::TailOnly;
        let tail_out_rows = if tail_only_hidden {
            total_t.min(ced_window).min(ced_tail).max(1)
        } else {
            total_t
        };
        // In CED TailOnly mode, decoder layers write at most one chunk's
        // decoder tail (`max(spec.tail)` <= `min(chunk_size, ced_tail)`) rows
        // into the scratch hidden buffer starting at offset 0, and only the
        // final `tail_out_rows` (sliding-window) rows are copied out for
        // DSpark.
        let small_tail_hidden = want_hidden && tail_only_hidden;
        let hidden_scratch_rows = if small_tail_hidden {
            chunk_schedule
                .iter()
                .map(|c| c.tail)
                .max()
                .unwrap_or(0)
                .max(tail_out_rows)
        } else {
            total_t
        };
        let hidden = if want_hidden {
            let bytes = hidden_scratch_rows
                .max(1)
                .checked_mul(hidden_cols)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| anyhow!("dspark hidden buffer size overflow"))?;
            if hidden_scratch_rows <= MAX_POOLED_DECODE_ROWS
                && self.decode_hidden_pool.slot_len() >= bytes
            {
                Some(self.next_decode_hidden())
            } else {
                Some(device.new_buffer(bytes)?)
            }
        } else {
            None
        };
        let hidden_out = if small_tail_hidden {
            let bytes = tail_out_rows
                .max(1)
                .checked_mul(hidden_cols)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| anyhow!("dspark hidden output size overflow"))?;
            if tail_out_rows <= MAX_POOLED_DECODE_ROWS
                && self.decode_hidden_pool.slot_len() >= bytes
            {
                Some(self.next_decode_hidden())
            } else {
                Some(device.new_buffer(bytes)?)
            }
        } else {
            None
        };

        let staging_env = prefill_staging_env();
        let max_chunk_t = chunk_size.min(total_t);
        let staging_wanted = match staging_env.as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => max_chunk_t >= 256,
        };
        let call_active_end = if ced_enabled && ced_mode == PrefillCedMode::SkipDecoder {
            ced_mid
        } else {
            self.layers.len()
        };
        let layer_major_ced_wanted = !self.is_distributed()
            && ced_enabled
            && ced_mode != PrefillCedMode::Off
            && layer_major_ced_enabled();
        // TailOnly prefills also run a decoder-tail pass (even when the
        // layer-major superchunk path is disabled), so both paths benefit
        // from the larger automatic staging bank floor.
        let ced_auto_floor_wanted = layer_major_ced_wanted
            || (ced_enabled && ced_mode == PrefillCedMode::TailOnly);
        let max_enc_non_res = if layer_major_ced_wanted {
            self.layers
                .iter()
                .take(ced_mid)
                .filter_map(|layer| match &layer.experts {
                    LayerExpertStorage::Offloaded(pool) => {
                        Some(pool.non_resident_experts().len())
                    }
                    LayerExpertStorage::AllResident { .. } => None,
                })
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        // Decode-sized calls never need the transient prefill staging pool.
        // Keep any cached pool alive across decode turns for reuse by the next
        // prefill unless `release_prefill_staging()` is called or
        // `BF_DROP_PREFILL_STAGING=1` requests eager dropping.
        let staging_setup_start = std::time::Instant::now();
        let decode_sized = total_t <= 16 || !staging_wanted;
        if decode_sized && drop_prefill_staging_enabled() {
            if let Some(mut pool) = self.cached_prefill_staging.take() {
                pool.drain_all();
            }
        }
        let mut staging: Option<PrefillStagingPool> = None;
        if staging_wanted && total_t > 0 {
            let mut layout: Option<ExpertLayout> = None;
            let mut max_non_res = 0usize;
            for layer in self.layers.iter().take(call_active_end) {
                if let LayerExpertStorage::Offloaded(pool) = &layer.experts {
                    layout = Some(*pool.layout());
                    max_non_res = max_non_res.max(pool.non_resident_experts().len());
                }
            }
            if max_non_res > 0 {
                let layout = layout
                    .ok_or_else(|| anyhow!("offloaded layer missing expert layout"))?;
                let env_bank_slots_explicit = prefill_bank_slots_env_explicit()
                    .map(|_| prefill_bank_slots_env());
                let bank_slots = resolve_prefill_bank_slots(
                    max_non_res,
                    max_enc_non_res,
                    env_bank_slots_explicit,
                    ced_auto_floor_wanted,
                );
                let reusable = self.cached_prefill_staging.as_ref().is_some_and(
                    |pool| {
                        pool.layout() == layout
                            && pool.bank_slots() >= bank_slots
                    },
                );
                if reusable {
                    let mut pool = self
                        .cached_prefill_staging
                        .take()
                        .expect("reusable prefill staging pool checked above");
                    pool.drain_all();
                    staging = Some(pool);
                } else {
                    self.cached_prefill_staging = None;
                    staging =
                        Some(PrefillStagingPool::new(device, layout, bank_slots)?);
                }
            } else {
                self.cached_prefill_staging = None;
            }
        }
        self.prefill_setup_us += staging_setup_start.elapsed().as_micros() as u64;
        let mut greedy_tokens: Vec<u32> = Vec::new();
        let mut sparse_target_parts: Option<SparseTargetRows> = None;
        let mut sparse_target_ok =
            stochastic_filter.is_some() && !ced_skip_decoder;
        let mut last_output_rows = if total_t == 0 {
            0
        } else if last_logit_only {
            1
        } else {
            total_t
        };
        let layers_ref = &self.layers;
        let layer_major_ced_skip_reason: Option<String> =
            evaluate_layer_major_ced_skip_reason(
                ced_enabled,
                layer_major_ced_enabled(),
                staging.as_ref().map(PrefillStagingPool::bank_slots),
                staging.as_ref().into_iter().flat_map(|staging_pool| {
                    let staging_layout = staging_pool.layout();
                    (0..ced_mid).filter_map(move |i| match &layers_ref[i].experts {
                        LayerExpertStorage::Offloaded(pool) => Some((
                            i,
                            *pool.layout() == staging_layout,
                            pool.non_resident_experts().len(),
                        )),
                        LayerExpertStorage::AllResident { .. } => None,
                    })
                }),
            );
        let layer_major_ced_ok =
            layer_major_ced_wanted && layer_major_ced_skip_reason.is_none();
        let superchunk_plan: Vec<CedSuperchunk> = if layer_major_ced_ok {
            let superchunk_max_tokens = ced_superchunk_max_tokens();
            match ced_mode {
                PrefillCedMode::SkipDecoder => {
                    plan_skip_superchunks_from_chunks(
                        &chunk_schedule,
                        chunk_schedule.len(),
                        chunk_size,
                        superchunk_max_tokens,
                    )
                }
                PrefillCedMode::TailOnly => plan_ced_superchunks(
                    total_t,
                    chunk_size,
                    ced_tail,
                    superchunk_max_tokens,
                ),
                PrefillCedMode::Off => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let staging_bank_slots = staging
            .as_ref()
            .map(PrefillStagingPool::bank_slots)
            .unwrap_or(0);
        if !superchunk_plan.is_empty() {
            eprintln!(
                "[prefill] layer-major CED: total_t={total_t} ced_tail={ced_tail} superchunks={superchunk_plan:?} bank_slots={staging_bank_slots} enc_cold_max={max_enc_non_res}"
            );
            if let Some(fused) = superchunk_plan.iter().find(|sc| sc.fused_tail) {
                eprintln!(
                    "[prefill] layer-major CED (fused-tail): total_t={total_t} ced_tail={ced_tail} chunks={} bank_slots={staging_bank_slots} enc_cold_max={max_enc_non_res}",
                    fused.chunks
                );
            }
        } else if layer_major_ced_enabled()
            && total_t > chunk_size.saturating_mul(2)
            && !layer_major_ced_ok
            && ced_enabled
            && ced_mode != PrefillCedMode::Off
            && let Some(reason) = layer_major_ced_skip_reason.as_deref()
        {
            eprintln!(
                "[prefill] layer-major CED skipped: total_t={total_t} chunk_size={chunk_size} bank_slots={staging_bank_slots} enc_cold_max={max_enc_non_res} reason={reason}"
            );
        }
        let mut chunk_idx = 0usize;
        let mut superchunk_plan_idx = 0usize;
        while chunk_idx < chunk_schedule.len() {
            if let Some(entry) =
                superchunk_plan.get(superchunk_plan_idx).copied()
                && chunk_idx == entry.first_chunk
            {
                let sc_slice = &chunk_schedule
                    [entry.first_chunk..entry.first_chunk + entry.chunks];
                let sc_next_tokens: Option<&[u32]> = chunk_schedule
                    .get(entry.first_chunk + entry.chunks)
                    .map(|next| &tokens[next.start..next.end])
                    .or(next_chunk_tokens);
                let staging_pool = staging.as_mut().ok_or_else(|| {
                    anyhow!("layer-major CED requires prefill staging pool")
                })?;
                let mut tail_ctx = if entry.fused_tail {
                    Some(CedTailDecoderCtx {
                        capture_dspark,
                        hidden: hidden.as_ref(),
                        greedy_only,
                        last_logit_only,
                        logits: &logits,
                        stochastic_filter,
                        greedy_tokens: &mut greedy_tokens,
                        sparse_target_parts: &mut sparse_target_parts,
                        sparse_target_ok: &mut sparse_target_ok,
                    })
                } else {
                    None
                };
                let sc_dec_wall_us = self.run_ced_layer_major_superchunk(
                    queue,
                    tokens,
                    kv_caches,
                    engram_history,
                    start_pos,
                    sc_slice,
                    ced_mid,
                    staging_pool,
                    multimodal,
                    sc_next_tokens,
                    entry.fused_tail,
                    tail_ctx.as_mut(),
                    prefill_timing_start,
                )?;
                prefill_dec_wall_us =
                    prefill_dec_wall_us.saturating_add(sc_dec_wall_us);
                drop(tail_ctx);
                if ced_mode == PrefillCedMode::SkipDecoder {
                    last_output_rows = 1;
                } else if entry.fused_tail {
                    // Mirror the chunk-outer TailOnly final-chunk output
                    // updates (returned logits/hidden window + row count).
                    let final_spec = sc_slice[sc_slice.len() - 1];
                    let final_chunk_start = final_spec.start;
                    let t_last = final_spec.end - final_spec.start;
                    let tail = final_spec.tail.min(t_last);
                    last_output_rows = if last_logit_only { 1 } else { tail };
                    if let Some(out_buf) = hidden_out.as_ref()
                        && let Some((src_row, dst_row, rows)) =
                            ced_hidden_copy_span(
                                ced_enabled,
                                ced_mode,
                                PrefillCedMode::TailOnly,
                                final_chunk_start,
                                t_last,
                                tail,
                                total_t,
                                tail_out_rows,
                            )
                    {
                        let src_buf_row = if small_tail_hidden {
                            let capture_base_row =
                                final_chunk_start + (t_last - tail);
                            src_row
                                .checked_sub(capture_base_row)
                                .ok_or_else(|| {
                                    anyhow!(
                                        "dspark hidden source row underflow"
                                    )
                                })?
                        } else {
                            src_row
                        };
                        let src_offset = src_buf_row
                            .checked_mul(hidden_cols)
                            .and_then(|v| v.checked_mul(2))
                            .ok_or_else(|| {
                                anyhow!(
                                    "dspark hidden source offset overflow"
                                )
                            })?;
                        let dst_offset = dst_row
                            .checked_mul(hidden_cols)
                            .and_then(|v| v.checked_mul(2))
                            .ok_or_else(|| {
                                anyhow!(
                                    "dspark hidden destination offset overflow"
                                )
                            })?;
                        let count = rows
                            .checked_mul(hidden_cols)
                            .and_then(|v| u32::try_from(v).ok())
                            .ok_or_else(|| {
                                anyhow!("dspark hidden copy count overflow")
                            })?;
                        let cb = queue.new_command_buffer()?;
                        {
                            let mut enc = cb.new_compute_encoder()?;
                            self.mla_kernels.copy_bf16(
                                &mut enc,
                                hidden.as_ref().unwrap(),
                                src_offset,
                                out_buf,
                                dst_offset,
                                count,
                            );
                            enc.memory_barrier_buffers();
                            enc.end();
                        }
                        cb.commit();
                        cb.wait_until_completed()?;
                    }
                }
                if let Some(cb) = &self.prefill_progress_cb {
                    cb(entry.end, prefill_timing_start.elapsed().as_secs_f64());
                }
                superchunk_plan_idx += 1;
                chunk_idx += entry.chunks;
                continue;
            }
            let spec = chunk_schedule[chunk_idx];
            let chunk_start = spec.start;
            let chunk_end = spec.end;
            let chunk = &tokens[chunk_start..chunk_end];
            let t = chunk.len();
            let abs_start = start_pos + chunk_start;
            let eff_mode = spec.eff_mode;
            let active_end_layer = if eff_mode == PrefillCedMode::SkipDecoder {
                ced_mid
            } else {
                self.layers.len()
            };
            let ced_chunk = eff_mode != PrefillCedMode::Off;
            let tail = if eff_mode == PrefillCedMode::TailOnly {
                spec.tail.min(t)
            } else {
                t
            };
            let tail_start = abs_start + t.saturating_sub(tail);
            let chunk_image_flags: Option<Vec<bool>> = multimodal.map(|_| {
                chunk.iter().map(|&id| id == image_token_id).collect()
            });
            let chunk_mask: Option<Vec<u8>> = chunk_image_flags
                .as_ref()
                .map(|flags| flags.iter().map(|&flag| u8::from(flag)).collect());

            self.shared.reset();
            self.scratch.begin_chunk_staging();
            // Reset per-chunk Engram staging bits so a post-commit lookahead
            // stage from the previous chunk can never suppress staging here.
            let mut staged_engram_mask: u8 = 0;
            self.scratch.fill_tokens(chunk);
            self.scratch.fill_pre_identity(t);
            if let Some(mask) = &chunk_mask {
                self.scratch.set_image_mask(mask);
            } else {
                self.scratch.clear_image_mask();
            }

            // Engram N-gram row ids for this chunk (mapped through compressed vocab).
            let mut engram_rows_by_layer: Vec<Vec<u64>> = Vec::new();
            let mut next_history = engram_history.clone();
            if let Some(hasher) = &self.engram_hasher {
                let (rows, updated) = compute_engram_rows_for_chunk_with_image_mask(
                    hasher,
                    self.engram_token_map.as_deref(),
                    chunk,
                    engram_history,
                    abs_start,
                    self.config.text_config.engram_max_ngram_size,
                    chunk_image_flags.as_deref(),
                );
                engram_rows_by_layer = rows;
                next_history = updated;
            }

            // Launch async Engram row prefetches before Layer 0 encodes so
            // cold SSD reads overlap GPU compute. Only the first active Engram
            // layer (L1) is launched upfront so it gets the full I/O pool
            // during Layer 0; `prepare_engram_for_layer(..., prefetch_next =
            // true)` launches the next Engram layer (L14) as soon as L1
            // finishes staging, overlapping Layers 1..13 without contending
            // with L1's reads. Reuse a lookahead job started by the previous
            // chunk's last Engram layer when its row ids match this chunk
            // exactly.
            let engram_prefetch_enabled = engram_prefetch_enabled();
            let mut engram_layers: Vec<usize> = Vec::new();
            let mut pending_engram_jobs: Vec<(usize, EngramPrefetchJob)> =
                Vec::with_capacity(2);
            let engram_prefetch_ok = !engram_rows_by_layer.is_empty()
                && engram_prefetch_enabled
                && multimodal.is_none();
            if engram_prefetch_ok {
                engram_layers = (0..active_end_layer)
                    .filter(|&i| self.layers[i].engram_table_index.is_some())
                    .collect();
                if let Some(&first_l) = engram_layers.first() {
                    let t_start = std::time::Instant::now();
                    let expected = engram_rows_for_layer(
                        &self.layers[first_l],
                        &engram_rows_by_layer,
                        t,
                    );
                    if let Some((pending_layer, pending_rows, job)) =
                        self.pending_next_chunk_engram.take()
                    {
                        if pending_layer == first_l
                            && expected == Some(pending_rows.as_slice())
                        {
                            pending_engram_jobs.push((first_l, job));
                        }
                    }
                    if !pending_engram_jobs
                        .iter()
                        .any(|(layer, _)| *layer == first_l)
                    {
                        if let Some(job) = start_engram_prefetch_for_layer(
                            &self.layers[first_l],
                            &engram_rows_by_layer,
                            t,
                        ) {
                            pending_engram_jobs.push((first_l, job));
                        }
                    }
                    self.spec_engram_us +=
                        t_start.elapsed().as_micros() as u64;
                } else {
                    self.pending_next_chunk_engram = None;
                }
            } else {
                self.pending_next_chunk_engram = None;
            }

            // Next chunk tokens for lookahead Layer-1 Engram prefetch (either
            // the next internal chunk of this call or the caller-provided
            // next external chunk).
            let next_chunk_tokens_for_lookahead: Option<&[u32]> =
                if t > 1 && multimodal.is_none() && engram_prefetch_enabled {
                    chunk_schedule
                        .get(chunk_idx + 1)
                        .map(|next| &tokens[next.start..next.end])
                        .or(next_chunk_tokens)
                } else {
                    None
                };
            let last_engram_layer = engram_layers.last().copied();
            let mut next_chunk_engram_started = false;

            // Precompute RoPE tables once for the whole chunk.
            self.scratch.precompute_rope_for_chunk(
                &self.config.text_config,
                &self.layers,
                kv_caches,
                abs_start,
                t,
            )?;
            let topk_for_routes = self
                .layers
                .first()
                .map(|layer| layer.topk)
                .unwrap_or(self.config.text_config.num_experts_per_tok);
            self.scratch.fill_routes(t, topk_for_routes);

            // Pre-start Bank 0 with the first active offloaded layer's
            // non-resident experts before Layer 0 encodes, but only when the
            // layer's effective token count is large enough that blind
            // all-cold prefetch pays off. Small tails/cached deltas instead
            // let phase 2 load only routed misses while overlapping resident
            // hits.
            let blind_prefetch_min_t = prefill_blind_prefetch_min_t();
            if let Some(staging_pool) = staging.as_mut() {
                let first_offloaded = (0..active_end_layer).find_map(|i| {
                    if let LayerExpertStorage::Offloaded(pool) = &self.layers[i].experts {
                        let cold = pool.non_resident_experts();
                        Some((i, cold))
                    } else {
                        None
                    }
                });
                if let Some((first_i, cold)) = first_offloaded {
                    let first_t_layer = prefill_layer_effective_t(
                        eff_mode,
                        false,
                        first_i,
                        ced_mid,
                        t,
                        tail,
                    );
                    if !cold.is_empty()
                        && should_blind_prefetch_next_layer(
                            first_t_layer,
                            blind_prefetch_min_t,
                        )
                    {
                        let n = cold.len().min(staging_pool.bank_slots());
                        let store = self
                            .store
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                        let pool = match &self.layers[first_i].experts {
                            LayerExpertStorage::Offloaded(pool) => pool,
                            _ => unreachable!(),
                        };
                        let first_cfg_idx = self.layers[first_i].cfg_layer_idx;
                        let use_ubc_cache = prefill_bank_load_use_ubc(
                            first_cfg_idx,
                            first_t_layer,
                            prefill_small_ubc_enabled(),
                        );
                        staging_pool.start_bank_load_with_cache_mode(
                            0,
                            first_cfg_idx,
                            &cold[..n],
                            pool.ranges(),
                            store,
                            use_ubc_cache,
                        )?;
                    }
                }
            }

            // Batch embed + resident layers + final norm/head into as few
            // command buffers as possible. Offloaded layers split the batch at
            // their phase-1 boundary because their gate ids are read on the host;
            // their phase 2 is batched with the following layers.
            let mut embed_encoded = false;
            let mut layer_idx = 0usize;
            let mut phase2_layer: Option<usize> = None;
            let mut decoder_phase = false;
            let mut mid_kv_done = false;
            let mut mid_split = false;
            let layer_stop = if eff_mode == PrefillCedMode::SkipDecoder {
                ced_mid + 1
            } else {
                self.layers.len()
            };
            let hc_mult = self.config.text_config.hc_mult;
            loop {
                if let Some(dist) = self.dist.clone() {
                    if eff_mode == PrefillCedMode::Off
                        && dist_fast_sync_enabled_with_override(t, self.dist_fast_sync_override)
                    {
                        let include_lm_head = !last_logit_only || chunk_end == total_t;
                        let (src_row_off, out_rows, dst_row_off, sparse_at_zero) =
                            if last_logit_only {
                                (t - 1, 1usize, 0usize, true)
                            } else if chunk_start == 0 {
                                (0usize, t, 0usize, true)
                            } else {
                                (0usize, t, chunk_start, false)
                            };
                        if include_lm_head {
                            ensure_dist_local_logits(
                                device,
                                &mut self.dist_local_logits,
                                out_rows,
                                self.local_vocab,
                            )?;
                        }
                        let mut fast_sync = FastSyncHostRunner::new(self.layers.len() * 2);
                        let mut pending_moe_hc_post: Option<usize> = None;
                        let cb = queue.new_command_buffer()?;
                        {
                            let mut enc = cb.new_compute_encoder()?;
                            if !embed_encoded {
                                self.mla_kernels.embed_lookup_bf16(
                                    &mut enc,
                                    &self.scratch.token_ids,
                                    &self.embed,
                                    &self.scratch.h,
                                    t as u32,
                                    d as u32,
                                    hc_mult as u32,
                                    vocab as u32,
                                );
                                enc.memory_barrier_buffers();
                                if let Some(mm) = multimodal {
                                    encode_chunk_splice(
                                        self.vision.as_ref().unwrap(),
                                        &mut enc,
                                        &self.scratch.h,
                                        mm,
                                        chunk_start,
                                        chunk_end,
                                        hc_mult as u32,
                                        d as u32,
                                    );
                                    enc.memory_barrier_buffers();
                                }
                            }
                            for i in 0..self.layers.len() {
                                self.spec_engram_us += prepare_engram_for_layer(
                                    &self.layers,
                                    &mut self.scratch,
                                    i,
                                    &engram_layers,
                                    &engram_rows_by_layer,
                                    t,
                                    &mut pending_engram_jobs,
                                    true,
                                    &mut staged_engram_mask,
                                )?;
                                if !next_chunk_engram_started
                                    && last_engram_layer == Some(i)
                                    && let Some(lookahead_tokens) =
                                        next_chunk_tokens_for_lookahead
                                {
                                    prefetch_next_chunk_engram_for_fields(
                                        &self.layers,
                                        self.engram_hasher.as_ref(),
                                        self.engram_token_map.as_deref(),
                                        &mut self.pending_next_chunk_engram,
                                        lookahead_tokens,
                                        &next_history,
                                    );
                                    next_chunk_engram_started = true;
                                }
                                if let Some(hc_t) = pending_moe_hc_post.take() {
                                    self.kernels.hc_post_f32_bf16(
                                        &mut enc,
                                        &self.scratch.dist_sub_f32,
                                        &self.scratch.h,
                                        &self.scratch.mix_post,
                                        &self.scratch.mix_comb,
                                        &self.scratch.h,
                                        hc_t as u32,
                                        d as u32,
                                    );
                                    enc.memory_barrier_buffers();
                                }
                                let capture = if capture_dspark && want_hidden {
                                    let buf = hidden.as_ref().unwrap();
                                    let byte_offset = if small_tail_hidden {
                                        0
                                    } else {
                                        chunk_start * hidden_cols * 2
                                    };
                                    Some(CaptureOut {
                                        buffer: buf,
                                        byte_offset,
                                    })
                                } else {
                                    None
                                };
                                let engram_idx = self.layers[i].engram_table_index;
                                let engram_ids = engram_idx
                                    .and_then(|idx| engram_rows_by_layer.get(idx))
                                    .map(|v| v.as_slice());
                                let eff_t = {
                                    let layer = &self.layers[i];
                                    let mut args = LayerForwardArgs {
                                        cfg: &self.config.text_config,
                                        kernels: &self.kernels,
                                        mla_kernels: &self.mla_kernels,
                                        scratch: &mut self.scratch,
                                        shared: &mut self.shared,
                                        cache: &mut kv_caches[i],
                                        device,
                                        start_pos: abs_start,
                                        t,
                                        engram_row_ids: engram_ids,
                                        capture_out: capture,
                                        offload: None,
                                    };
                                    layer.encode_distributed_attn_with_opts(
                                        &mut enc,
                                        &mut args,
                                        false,
                                    )?
                                };
                                if let Some(eff_t) = eff_t {
                                    fast_sync.encode_fence(
                                        &mut enc,
                                        &self.kernels,
                                        &self.scratch,
                                        eff_t * d,
                                    );
                                    self.layers[i].encode_distributed_moe(
                                        &mut enc,
                                        &self.config.text_config,
                                        eff_t,
                                        &self.scratch,
                                        &self.kernels,
                                    )?;
                                    fast_sync.encode_fence(
                                        &mut enc,
                                        &self.kernels,
                                        &self.scratch,
                                        eff_t * d,
                                    );
                                    pending_moe_hc_post = Some(eff_t);
                                }
                            }
                            if include_lm_head {
                                let local_logits = self
                                    .dist_local_logits
                                    .as_ref()
                                    .expect("dist_local_logits initialized above");
                                encode_distributed_lm_head_into_encoder(
                                    &mut enc,
                                    &self.kernels,
                                    &self.final_norm,
                                    &self.head,
                                    &self.scratch,
                                    local_logits,
                                    pending_moe_hc_post.take(),
                                    t,
                                    src_row_off,
                                    out_rows,
                                    self.local_vocab,
                                    d,
                                );
                            } else if let Some(hc_t) = pending_moe_hc_post.take() {
                                self.kernels.hc_post_f32_bf16(
                                    &mut enc,
                                    &self.scratch.dist_sub_f32,
                                    &self.scratch.h,
                                    &self.scratch.mix_post,
                                    &self.scratch.mix_comb,
                                    &self.scratch.h,
                                    hc_t as u32,
                                    d as u32,
                                );
                                enc.memory_barrier_buffers();
                            }
                            enc.end();
                        }
                        fast_sync.commit_and_run(cb, &dist, &mut self.scratch)?;
                        if include_lm_head {
                            let local_logits = self
                                .dist_local_logits
                                .as_ref()
                                .expect("dist_local_logits initialized above");
                            let cb_sparse = finish_distributed_lm_head(
                                queue,
                                &self.kernels,
                                &self.scratch,
                                &dist,
                                local_logits,
                                &mut logits,
                                dst_row_off,
                                out_rows,
                                self.local_vocab,
                                vocab,
                                greedy_only,
                                stochastic_filter,
                                sparse_at_zero,
                            )?;
                            if let Some(rows) = cb_sparse {
                                let parsed =
                                    read_scratch_sparse_target_rows(&self.scratch, rows);
                                append_sparse_rows(&mut sparse_target_parts, parsed);
                            } else if stochastic_filter.is_some() {
                                sparse_target_ok = false;
                            }
                        }
                        break;
                    }
                    let mut pending_moe_hc_post: Option<usize> = None;
                    while layer_idx < layer_stop {
                        let i = layer_idx;
                        self.spec_engram_us += prepare_engram_for_layer(
                            &self.layers,
                            &mut self.scratch,
                            i,
                            &engram_layers,
                            &engram_rows_by_layer,
                            t,
                            &mut pending_engram_jobs,
                            true,
                            &mut staged_engram_mask,
                        )?;
                        if !next_chunk_engram_started
                            && last_engram_layer == Some(i)
                            && let Some(lookahead_tokens) =
                                next_chunk_tokens_for_lookahead
                        {
                            prefetch_next_chunk_engram_for_fields(
                                &self.layers,
                                self.engram_hasher.as_ref(),
                                self.engram_token_map.as_deref(),
                                &mut self.pending_next_chunk_engram,
                                lookahead_tokens,
                                &next_history,
                            );
                            next_chunk_engram_started = true;
                        }
                        if eff_mode == PrefillCedMode::SkipDecoder && i == ced_mid {
                            let engram_idx = self.layers[i].engram_table_index;
                            let engram_ids = engram_idx
                                .and_then(|idx| engram_rows_by_layer.get(idx))
                                .map(|v| v.as_slice());
                            let cb = queue.new_command_buffer()?;
                            {
                                let mut enc = cb.new_compute_encoder()?;
                                if !embed_encoded {
                                    self.mla_kernels.embed_lookup_bf16(
                                        &mut enc,
                                        &self.scratch.token_ids,
                                        &self.embed,
                                        &self.scratch.h,
                                        t as u32,
                                        d as u32,
                                        hc_mult as u32,
                                        vocab as u32,
                                    );
                                    enc.memory_barrier_buffers();
                                    if let Some(mm) = multimodal {
                                        encode_chunk_splice(
                                            self.vision.as_ref().unwrap(),
                                            &mut enc,
                                            &self.scratch.h,
                                            mm,
                                            chunk_start,
                                            chunk_end,
                                            hc_mult as u32,
                                            d as u32,
                                        );
                                        enc.memory_barrier_buffers();
                                    }
                                    embed_encoded = true;
                                }
                                if let Some(hc_t) = pending_moe_hc_post.take() {
                                    self.kernels.hc_post_f32_bf16(
                                        &mut enc,
                                        &self.scratch.dist_sub_f32,
                                        &self.scratch.h,
                                        &self.scratch.mix_post,
                                        &self.scratch.mix_comb,
                                        &self.scratch.h,
                                        hc_t as u32,
                                        d as u32,
                                    );
                                    enc.memory_barrier_buffers();
                                }
                                let layer = &self.layers[i];
                                let mut args = LayerForwardArgs {
                                    cfg: &self.config.text_config,
                                    kernels: &self.kernels,
                                    mla_kernels: &self.mla_kernels,
                                    scratch: &mut self.scratch,
                                    shared: &mut self.shared,
                                    cache: &mut kv_caches[i],
                                    device,
                                    start_pos: abs_start,
                                    t,
                                    engram_row_ids: engram_ids,
                                    capture_out: None,
                                    offload: None,
                                };
                                layer.encode_ced_kv_only(&mut enc, &mut args)?;
                                enc.end();
                            }
                            cb.commit();
                            cb.wait_until_completed()?;
                            layer_idx += 1;
                            continue;
                        }
                        if eff_mode == PrefillCedMode::TailOnly
                            && i == ced_mid
                            && !mid_kv_done
                        {
                            let engram_idx = self.layers[i].engram_table_index;
                            let engram_ids = engram_idx
                                .and_then(|idx| engram_rows_by_layer.get(idx))
                                .map(|v| v.as_slice());
                            let capture_off = if small_tail_hidden {
                                0
                            } else {
                                (chunk_start + (t - tail)) * hidden_cols * 2
                            };
                            let cb = queue.new_command_buffer()?;
                            {
                                let mut enc = cb.new_compute_encoder()?;
                                if !embed_encoded {
                                    self.mla_kernels.embed_lookup_bf16(
                                        &mut enc,
                                        &self.scratch.token_ids,
                                        &self.embed,
                                        &self.scratch.h,
                                        t as u32,
                                        d as u32,
                                        hc_mult as u32,
                                        vocab as u32,
                                    );
                                    enc.memory_barrier_buffers();
                                    if let Some(mm) = multimodal {
                                        encode_chunk_splice(
                                            self.vision.as_ref().unwrap(),
                                            &mut enc,
                                            &self.scratch.h,
                                            mm,
                                            chunk_start,
                                            chunk_end,
                                            hc_mult as u32,
                                            d as u32,
                                        );
                                        enc.memory_barrier_buffers();
                                    }
                                    embed_encoded = true;
                                }
                                if let Some(hc_t) = pending_moe_hc_post.take() {
                                    self.kernels.hc_post_f32_bf16(
                                        &mut enc,
                                        &self.scratch.dist_sub_f32,
                                        &self.scratch.h,
                                        &self.scratch.mix_post,
                                        &self.scratch.mix_comb,
                                        &self.scratch.h,
                                        hc_t as u32,
                                        d as u32,
                                    );
                                    enc.memory_barrier_buffers();
                                }
                                let layer = &self.layers[i];
                                let mut args = LayerForwardArgs {
                                    cfg: &self.config.text_config,
                                    kernels: &self.kernels,
                                    mla_kernels: &self.mla_kernels,
                                    scratch: &mut self.scratch,
                                    shared: &mut self.shared,
                                    cache: &mut kv_caches[i],
                                    device,
                                    start_pos: abs_start,
                                    t,
                                    engram_row_ids: engram_ids,
                                    capture_out: if capture_dspark && want_hidden {
                                        let buf = hidden.as_ref().unwrap();
                                        Some(CaptureOut {
                                            buffer: buf,
                                            byte_offset: capture_off,
                                        })
                                    } else {
                                        None
                                    },
                                    offload: None,
                                };
                                layer.encode_ced_tail_kv_and_slice(
                                    &mut enc,
                                    &mut args,
                                    tail,
                                )?;
                                enc.end();
                            }
                            cb.commit();
                            cb.wait_until_completed()?;
                            mid_kv_done = true;
                            decoder_phase = true;
                            if let Some(mask) = &chunk_mask {
                                self.scratch.set_image_mask(&mask[t - tail..t]);
                            }
                            for cache in kv_caches.iter_mut().skip(ced_mid) {
                                cache.local_len = 0;
                            }
                            self.scratch.precompute_rope_for_chunk(
                                &self.config.text_config,
                                &self.layers,
                                kv_caches,
                                tail_start,
                                tail,
                            )?;
                            self.scratch.fill_routes(
                                tail,
                                self.config.text_config.num_experts_per_tok,
                            );
                            continue;
                        }

                        let layer_is_decoder = eff_mode == PrefillCedMode::TailOnly
                            && decoder_phase
                            && i >= ced_mid;
                        let t_layer = if layer_is_decoder { tail } else { t };
                        let start_layer = if layer_is_decoder {
                            tail_start
                        } else {
                            abs_start
                        };
                        let capture = if capture_dspark && want_hidden {
                            let buf = hidden.as_ref().unwrap();
                            let byte_offset = if small_tail_hidden {
                                0
                            } else if layer_is_decoder {
                                (chunk_start + (t - tail)) * hidden_cols * 2
                            } else {
                                chunk_start * hidden_cols * 2
                            };
                            Some(CaptureOut {
                                buffer: buf,
                                byte_offset,
                            })
                        } else {
                            None
                        };
                        let engram_idx = self.layers[i].engram_table_index;
                        let engram_ids = engram_idx
                            .and_then(|idx| engram_rows_by_layer.get(idx))
                            .map(|v| v.as_slice());
                        let skip_kv = eff_mode == PrefillCedMode::TailOnly
                            && decoder_phase
                            && i == ced_mid;

                        // CB #1: (embed / pending MoE hc_post) + TP attention up through wo_b.
                        let eff_t = {
                            let cb = queue.new_command_buffer()?;
                            let eff_t = {
                                let mut enc = cb.new_compute_encoder()?;
                                if !embed_encoded {
                                    self.mla_kernels.embed_lookup_bf16(
                                        &mut enc,
                                        &self.scratch.token_ids,
                                        &self.embed,
                                        &self.scratch.h,
                                        t as u32,
                                        d as u32,
                                        hc_mult as u32,
                                        vocab as u32,
                                    );
                                    enc.memory_barrier_buffers();
                                    if let Some(mm) = multimodal {
                                        encode_chunk_splice(
                                            self.vision.as_ref().unwrap(),
                                            &mut enc,
                                            &self.scratch.h,
                                            mm,
                                            chunk_start,
                                            chunk_end,
                                            hc_mult as u32,
                                            d as u32,
                                        );
                                        enc.memory_barrier_buffers();
                                    }
                                    embed_encoded = true;
                                }
                                if let Some(hc_t) = pending_moe_hc_post.take() {
                                    self.kernels.hc_post_f32_bf16(
                                        &mut enc,
                                        &self.scratch.dist_sub_f32,
                                        &self.scratch.h,
                                        &self.scratch.mix_post,
                                        &self.scratch.mix_comb,
                                        &self.scratch.h,
                                        hc_t as u32,
                                        d as u32,
                                    );
                                    enc.memory_barrier_buffers();
                                }
                                let layer = &self.layers[i];
                                let mut args = LayerForwardArgs {
                                    cfg: &self.config.text_config,
                                    kernels: &self.kernels,
                                    mla_kernels: &self.mla_kernels,
                                    scratch: &mut self.scratch,
                                    shared: &mut self.shared,
                                    cache: &mut kv_caches[i],
                                    device,
                                    start_pos: start_layer,
                                    t: t_layer,
                                    engram_row_ids: engram_ids,
                                    capture_out: capture,
                                    offload: None,
                                };
                                let eff = layer.encode_distributed_attn_with_opts(
                                    &mut enc,
                                    &mut args,
                                    skip_kv,
                                )?;
                                enc.end();
                                eff
                            };
                            cb.commit();
                            cb.wait_until_completed()?;
                            eff_t
                        };

                        if let Some(eff_t) = eff_t {
                            // AllReduce #1: sum partial BF16 attention outputs across TP ranks.
                            all_reduce_f32_buffer(&dist, &mut self.scratch.dist_sub_f32, eff_t * d)?;

                            // CB #2: attn hc_post + FFN prep + EP local MoE + local combine into attn_sub.
                            {
                                let cb = queue.new_command_buffer()?;
                                {
                                    let mut enc = cb.new_compute_encoder()?;
                                    self.layers[i].encode_distributed_moe(
                                        &mut enc,
                                        &self.config.text_config,
                                        eff_t,
                                        &self.scratch,
                                        &self.kernels,
                                    )?;
                                    enc.end();
                                }
                                cb.commit();
                                cb.wait_until_completed()?;
                            }

                            // AllReduce #2: sum partial BF16 MoE (+ alternating shared_experts) across EP ranks.
                            all_reduce_f32_buffer(&dist, &mut self.scratch.dist_sub_f32, eff_t * d)?;
                            pending_moe_hc_post = Some(eff_t);
                        }

                        if layer_is_decoder {
                            if i > ced_mid {
                                kv_caches[i].offset = abs_start + t;
                            }
                            kv_caches[i].local_len = tail.min(ced_window);
                        }
                        layer_idx += 1;
                    }

                    if layer_idx >= self.layers.len()
                        && (!last_logit_only || chunk_end == total_t)
                    {
                        let final_t = if eff_mode == PrefillCedMode::TailOnly
                            && decoder_phase
                        {
                            tail
                        } else {
                            t
                        };
                        let (src_row_off, out_rows, dst_row_off, sparse_at_zero) =
                            if last_logit_only {
                                (final_t - 1, 1usize, 0usize, true)
                            } else if eff_mode == PrefillCedMode::TailOnly
                                || chunk_start == 0
                            {
                                (0usize, final_t, 0usize, true)
                            } else {
                                (0usize, final_t, chunk_start, false)
                            };
                        let cb_sparse = run_distributed_lm_head(
                            device,
                            queue,
                            &self.kernels,
                            &self.final_norm,
                            &self.head,
                            &self.scratch,
                            &dist,
                            &mut self.dist_local_logits,
                            pending_moe_hc_post.take(),
                            final_t,
                            src_row_off,
                            out_rows,
                            dst_row_off,
                            self.local_vocab,
                            vocab,
                            d,
                            &mut logits,
                            greedy_only,
                            stochastic_filter,
                            sparse_at_zero,
                        )?;
                        if let Some(rows) = cb_sparse {
                            let parsed =
                                read_scratch_sparse_target_rows(&self.scratch, rows);
                            append_sparse_rows(&mut sparse_target_parts, parsed);
                        } else if stochastic_filter.is_some() {
                            sparse_target_ok = false;
                        }
                    } else if let Some(hc_t) = pending_moe_hc_post.take() {
                        // Flush final MoE hc_post when skipping LM head (e.g. last_logit_only intermediate chunk).
                        let cb = queue.new_command_buffer()?;
                        {
                            let mut enc = cb.new_compute_encoder()?;
                            self.kernels.hc_post_f32_bf16(
                                &mut enc,
                                &self.scratch.dist_sub_f32,
                                &self.scratch.h,
                                &self.scratch.mix_post,
                                &self.scratch.mix_comb,
                                &self.scratch.h,
                                hc_t as u32,
                                d as u32,
                            );
                            enc.memory_barrier_buffers();
                            enc.end();
                        }
                        cb.commit();
                        cb.wait_until_completed()?;
                    }

                    if eff_mode == PrefillCedMode::SkipDecoder {
                        for cache in kv_caches.iter_mut().skip(ced_mid + 1) {
                            cache.offset = abs_start + t;
                            cache.local_len = 0;
                        }
                    }
                    break;
                }
                let spec_eligible = !ced_chunk
                    && t <= 16
                    && self.spec_offload_enabled
                    && (phase2_layer.is_some()
                        || (layer_idx < self.layers.len()
                            && matches!(
                                &self.layers[layer_idx].experts,
                                LayerExpertStorage::Offloaded(_)
                            )));
                if spec_eligible {
                    let l0 = layer_idx;
                    let l1 = if l0 == self.layers.len() {
                        l0
                    } else {
                        (l0 + self.spec_group_size.max(8)).min(self.layers.len())
                    };
                    if l0 == 0
                        && let Some(&first_l) = engram_layers.first()
                        && first_l > l0
                        && first_l < 8
                        && first_l < l1
                        && self.layers[first_l]
                            .engram_table_index
                            .is_some_and(|idx| idx < 2)
                    {
                        self.spec_engram_us += prepare_engram_for_layer(
                            &self.layers,
                            &mut self.scratch,
                            first_l,
                            &engram_layers,
                            &engram_rows_by_layer,
                            t,
                            &mut pending_engram_jobs,
                            true,
                            &mut staged_engram_mask,
                        )?;
                    }
                    let pending_layers: Vec<usize> = pending_engram_jobs
                        .iter()
                        .map(|(layer, _)| *layer)
                        .collect();
                    let l1 = spec_group_end_for_pending_engram(
                        l0,
                        l1,
                        &pending_layers,
                    );
                    let phase2 = phase2_layer.take();
                    let pre_layer_kv_meta: Vec<LayerKvMeta> = (l0..l1)
                        .map(|i| LayerKvMeta::capture(&kv_caches[i]))
                        .collect();
                    self.scratch.spec_miss_layer.as_bytes_mut()[..4]
                        .copy_from_slice(&u32::MAX.to_le_bytes());

                    let t_enc0 = std::time::Instant::now();
                    let cb = queue.new_command_buffer()?;
                    let mut cb_sparse_rows: Option<usize> = None;
                    let mut shared_after: Vec<SharedMeta> =
                        Vec::with_capacity(l1 - l0);
                    {
                        let mut enc = cb.new_compute_encoder()?;
                        if !embed_encoded {
                            self.mla_kernels.embed_lookup_bf16(
                                &mut enc,
                                &self.scratch.token_ids,
                                &self.embed,
                                &self.scratch.h,
                                t as u32,
                                d as u32,
                                hc_mult as u32,
                                vocab as u32,
                            );
                            enc.memory_barrier_buffers();
                            if let Some(mm) = multimodal {
                                encode_chunk_splice(
                                    self.vision.as_ref().unwrap(),
                                    &mut enc,
                                    &self.scratch.h,
                                    mm,
                                    chunk_start,
                                    chunk_end,
                                    hc_mult as u32,
                                    d as u32,
                                );
                                enc.memory_barrier_buffers();
                            }
                        }
                        if let Some(p) = phase2 {
                            let offload = {
                                let store = self
                                    .store
                                    .as_ref()
                                    .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                                let io = self
                                    .io_queue
                                    .as_ref()
                                    .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                                Some(OffloadCtx {
                                    device,
                                    store,
                                    io_queue: io,
                                    io_files: &self.io_files,
                                })
                            };
                            let capture = if capture_dspark {
                                let buf = hidden.as_ref().unwrap();
                                Some(CaptureOut {
                                    buffer: buf,
                                    byte_offset: if small_tail_hidden {
                                        0
                                    } else {
                                        chunk_start * hidden_cols * 2
                                    },
                                })
                            } else {
                                None
                            };
                            let engram_idx = self.layers[p].engram_table_index;
                            let engram_ids = engram_idx
                                .and_then(|idx| engram_rows_by_layer.get(idx))
                                .map(|v| v.as_slice());
                            self.layers[p].encode_map_experts_to_slots(
                                &mut enc,
                                &self.scratch,
                                &self.kernels,
                                t,
                                p as u32,
                            )?;
                            {
                                let layer = &self.layers[p];
                                let args = LayerForwardArgs {
                                    cfg: &self.config.text_config,
                                    kernels: &self.kernels,
                                    mla_kernels: &self.mla_kernels,
                                    scratch: &mut self.scratch,
                                    shared: &mut self.shared,
                                    cache: &mut kv_caches[p],
                                    device,
                                    start_pos: abs_start,
                                    t,
                                    engram_row_ids: engram_ids,
                                    capture_out: capture,
                                    offload,
                                };
                                layer.encode_offloaded_phase2(&mut enc, &args)?;
                            }
                            enc.memory_barrier_buffers();
                        }
                        if l0 < l1 {
                            enc.begin_indirect_recording(
                                self.scratch.spec_indirect_args.clone(),
                                MAX_SPEC_INDIRECT_SLOTS,
                            );
                        }
                        for i in l0..l1 {
                            self.spec_engram_us += prepare_engram_for_layer(
                                &self.layers,
                                &mut self.scratch,
                                i,
                                &engram_layers,
                                &engram_rows_by_layer,
                                t,
                                &mut pending_engram_jobs,
                                true,
                                &mut staged_engram_mask,
                            )?;
                            if !next_chunk_engram_started
                                && last_engram_layer == Some(i)
                                && let Some(lookahead_tokens) =
                                    next_chunk_tokens_for_lookahead
                            {
                                prefetch_next_chunk_engram_for_fields(
                                    &self.layers,
                                    self.engram_hasher.as_ref(),
                                    self.engram_token_map.as_deref(),
                                    &mut self.pending_next_chunk_engram,
                                    lookahead_tokens,
                                    &next_history,
                                );
                                next_chunk_engram_started = true;
                            }
                            let is_offloaded = matches!(
                                &self.layers[i].experts,
                                LayerExpertStorage::Offloaded(_)
                            );
                            let offload = if is_offloaded {
                                let store = self
                                    .store
                                    .as_ref()
                                    .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                                let io = self
                                    .io_queue
                                    .as_ref()
                                    .ok_or_else(|| {
                                        anyhow!("offloaded layer without io queue")
                                    })?;
                                Some(OffloadCtx {
                                    device,
                                    store,
                                    io_queue: io,
                                    io_files: &self.io_files,
                                })
                            } else {
                                None
                            };
                            let capture = if capture_dspark {
                                let buf = hidden.as_ref().unwrap();
                                Some(CaptureOut {
                                    buffer: buf,
                                    byte_offset: if small_tail_hidden {
                                        0
                                    } else {
                                        chunk_start * hidden_cols * 2
                                    },
                                })
                            } else {
                                None
                            };
                            let engram_idx = self.layers[i].engram_table_index;
                            let engram_ids = engram_idx
                                .and_then(|idx| engram_rows_by_layer.get(idx))
                                .map(|v| v.as_slice());
                            {
                                let layer = &self.layers[i];
                                let mut args = LayerForwardArgs {
                                    cfg: &self.config.text_config,
                                    kernels: &self.kernels,
                                    mla_kernels: &self.mla_kernels,
                                    scratch: &mut self.scratch,
                                    shared: &mut self.shared,
                                    cache: &mut kv_caches[i],
                                    device,
                                    start_pos: abs_start,
                                    t,
                                    engram_row_ids: engram_ids,
                                    capture_out: capture,
                                    offload,
                                };
                                if is_offloaded {
                                    layer.encode_offloaded_speculative_scratch(
                                        &mut enc,
                                        &mut args,
                                        i as u32,
                                    )?;
                                } else {
                                    layer.encode_resident(&mut enc, &mut args)?;
                                }
                            }
                            shared_after
                                .push(SharedMeta::capture(&self.shared));
                        }
                        if l1 == self.layers.len()
                            && (!last_logit_only || chunk_end == total_t)
                        {
                            self.kernels.hc_pre_norm_bf16(
                                &mut enc,
                                &self.scratch.h,
                                &self.scratch.pre,
                                &self.final_norm,
                                &self.scratch.x,
                                None,
                                t as u32,
                                d as u32,
                                false,
                            );
                            enc.memory_barrier_buffers();
                            if last_logit_only {
                                encode_head_offset(
                                    &mut enc,
                                    &self.kernels.head_bf16_fp32,
                                    &self.scratch.x,
                                    (t - 1) * d * 2,
                                    &self.head,
                                    &logits,
                                    0,
                                    1,
                                    vocab as u32,
                                    d as u32,
                                );
                            } else if chunk_start == 0 {
                                self.kernels.head_bf16_fp32(
                                    &mut enc,
                                    &self.scratch.x,
                                    &self.head,
                                    &logits,
                                    t as u32,
                                    vocab as u32,
                                    d as u32,
                                );
                            } else {
                                encode_head_offset(
                                    &mut enc,
                                    &self.kernels.head_bf16_fp32,
                                    &self.scratch.x,
                                    0,
                                    &self.head,
                                    &logits,
                                    chunk_start * vocab * 4,
                                    t as u32,
                                    vocab as u32,
                                    d as u32,
                                );
                            }
                            enc.memory_barrier_buffers();
                            if let Some(filter) = stochastic_filter {
                                let sparse_rows = if last_logit_only {
                                    Some(1usize)
                                } else if chunk_start == 0 {
                                    Some(t)
                                } else {
                                    None
                                };
                                if let Some(rows) = sparse_rows
                                    .filter(|&r| {
                                        r > 0
                                            && r <= MAX_SPARSE_TARGET_ROWS
                                    })
                                {
                                    encode_sparse_target_extraction(
                                        &self.kernels,
                                        &mut enc,
                                        &logits,
                                        &self.scratch,
                                        rows,
                                        vocab,
                                        filter,
                                    );
                                    cb_sparse_rows = Some(rows);
                                } else {
                                    sparse_target_ok = false;
                                }
                            }
                            if greedy_only {
                                let (logit_off, argmax_rows) = if last_logit_only {
                                    (0, 1)
                                } else {
                                    (chunk_start * vocab * 4, t as u32)
                                };
                                self.kernels.argmax_rows_f32_at(
                                    &mut enc,
                                    &logits,
                                    logit_off,
                                    &self.scratch.argmax_out,
                                    0,
                                    argmax_rows,
                                    vocab as u32,
                                );
                                enc.memory_barrier_buffers();
                            }
                        }
                        if l0 < l1 {
                            let total_slots =
                                enc.flush_indirect_recording() as u32;
                            debug_assert!(
                                (total_slots as usize)
                                    < MAX_SPEC_INDIRECT_SLOTS,
                                "speculative indirect slot overflow: {total_slots}"
                            );
                            self.scratch.spec_indirect_total
                                .as_bytes_mut()[..4]
                                .copy_from_slice(&total_slots.to_le_bytes());
                        }
                        enc.end();
                    }
                    self.spec_encode_us += t_enc0.elapsed().as_micros() as u64;
                    cb.commit();
                    // The group was capped at `l1 == next_pending`, so the next
                    // pending Engram layer is not part of this command buffer.
                    // Join/stage its rows while the GPU executes this CB.
                    if let Some(next_layer) = pending_engram_jobs
                        .iter()
                        .map(|(layer, _)| *layer)
                        .min()
                        && next_layer == l1
                        && next_layer < self.layers.len()
                        && self.layers[next_layer]
                            .engram_table_index
                            .is_some_and(|idx| idx < 2)
                    {
                        self.spec_engram_us += prepare_engram_for_layer(
                            &self.layers,
                            &mut self.scratch,
                            next_layer,
                            &engram_layers,
                            &engram_rows_by_layer,
                            t,
                            &mut pending_engram_jobs,
                            true,
                            &mut staged_engram_mask,
                        )?;
                    }
                    let t_gpu0 = std::time::Instant::now();
                    cb.wait_until_completed()?;
                    let gpu_wait_us = t_gpu0.elapsed().as_micros() as u64;
                    self.spec_gpu_wait_us += gpu_wait_us;
                    if t > 1 {
                        self.prefill_phase1_us += gpu_wait_us;
                    }

                    let miss_bytes =
                        &self.scratch.spec_miss_layer.as_bytes()[..4];
                    let miss_layer = u32::from_le_bytes([
                        miss_bytes[0],
                        miss_bytes[1],
                        miss_bytes[2],
                        miss_bytes[3],
                    ]);
                    if miss_layer == u32::MAX {
                        if let Some(rows) = cb_sparse_rows {
                            let parsed =
                                read_scratch_sparse_target_rows(&self.scratch, rows);
                            append_sparse_rows(&mut sparse_target_parts, parsed);
                        }
                        for i in l0..l1 {
                            if !matches!(
                                &self.layers[i].experts,
                                LayerExpertStorage::Offloaded(_)
                            ) {
                                continue;
                            }
                            let r = t * self.layers[i].topk;
                            spec_routed_experts_into(
                                &self.scratch,
                                i,
                                r,
                                &mut self.scratch_routed_ids,
                            );
                            dedup_expert_ids_into(
                                &self.scratch_routed_ids,
                                &mut self.scratch_unique_ids,
                            );
                            if let LayerExpertStorage::Offloaded(pool) =
                                &mut self.layers[i].experts
                            {
                                self.scratch_slot_map.clear();
                                self.scratch_slot_map
                                    .resize(self.scratch_routed_ids.len(), 0);
                                if !pool.try_map_all_resident_hits(
                                    &self.scratch_routed_ids,
                                    &mut self.scratch_slot_map,
                                ) {
                                    bail!(
                                        "speculative fast path expert miss in layer {i}"
                                    );
                                }
                                pool.touch_resident(&self.scratch_unique_ids);
                            }
                        }
                        self.spec_groups_ok += 1;
                        self.spec_miss_streak = 0;
                        self.spec_group_size = (self.spec_group_size * 2)
                            .min(self.layers.len().max(1));
                        embed_encoded = true;
                        layer_idx = l1;
                        phase2_layer = None;
                        if l1 == self.layers.len() {
                            break;
                        }
                        continue;
                    }

                    // Mid-CB abort: layers `l0..=m` completed on the GPU and
                    // are kept; layers `(m+1)..l1` were hardware-skipped by
                    // `spec_zero_indirect_tail`. Restore only their lightweight
                    // CPU metadata (zero KV byte copies) and fetch layer `m`'s
                    // missing experts before continuing at layer `m` phase 2.
                    let m = miss_layer as usize;
                    debug_assert!(m >= l0 && m < l1);
                    for i in l0..m {
                        if !matches!(
                            &self.layers[i].experts,
                            LayerExpertStorage::Offloaded(_)
                        ) {
                            continue;
                        }
                        let r = t * self.layers[i].topk;
                        spec_routed_experts_into(
                            &self.scratch,
                            i,
                            r,
                            &mut self.scratch_routed_ids,
                        );
                        dedup_expert_ids_into(
                            &self.scratch_routed_ids,
                            &mut self.scratch_unique_ids,
                        );
                        if let LayerExpertStorage::Offloaded(pool) =
                            &mut self.layers[i].experts
                        {
                            pool.touch_resident(&self.scratch_unique_ids);
                        }
                    }
                    shared_after[m - l0].restore(&mut self.shared);
                    for i in (m + 1)..l1 {
                        pre_layer_kv_meta[i - l0].restore(&mut kv_caches[i]);
                    }
                    let offload = {
                        let store = self
                            .store
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                        let io = self
                            .io_queue
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                        Some(OffloadCtx {
                            device,
                            store,
                            io_queue: io,
                            io_files: &self.io_files,
                        })
                    };
                    let (misses, io_us) = {
                        let layer = &mut self.layers[m];
                        let mut args = LayerForwardArgs {
                            cfg: &self.config.text_config,
                            kernels: &self.kernels,
                            mla_kernels: &self.mla_kernels,
                            scratch: &mut self.scratch,
                            shared: &mut self.shared,
                            cache: &mut kv_caches[m],
                            device,
                            start_pos: abs_start,
                            t,
                            engram_row_ids: None,
                            capture_out: None,
                            offload,
                        };
                        layer.run_decode_miss_phase2_overlapped(
                            queue,
                            &mut args,
                            self.decode_probation.as_mut(),
                        )?
                    };
                    self.spec_miss_experts += misses as u64;
                    self.spec_miss_io_us += io_us;
                    if let Some(slot) = self.layer_decode_misses.get_mut(m) {
                        *slot += misses as u64;
                    }
                    self.last_step_miss_experts += misses as u64;
                    self.spec_groups_miss += 1;
                    shrink_spec_group_size(
                        &mut self.spec_group_size,
                        &mut self.spec_miss_streak,
                        self.layers.len(),
                    );
                    embed_encoded = true;
                    phase2_layer = None;
                    layer_idx = m + 1;
                    continue;
                }
                let cb = queue.new_command_buffer()?;
                let mut cb_sparse_rows: Option<usize> = None;
                let mut stop_offload: Option<usize> = None;
                {
                    let mut enc = cb.new_compute_encoder()?;
                    if !embed_encoded {
                        // Populate `scratch.h` [T, hc_mult, D] BF16 from `embed`
                        // broadcast across all `hc_mult` hyper-connection streams.
                        self.mla_kernels.embed_lookup_bf16(
                            &mut enc,
                            &self.scratch.token_ids,
                            &self.embed,
                            &self.scratch.h,
                            t as u32,
                            d as u32,
                            self.config.text_config.hc_mult as u32,
                            vocab as u32,
                        );
                        enc.memory_barrier_buffers();
                        if let Some(mm) = multimodal {
                            encode_chunk_splice(
                                self.vision.as_ref().unwrap(),
                                &mut enc,
                                &self.scratch.h,
                                mm,
                                chunk_start,
                                chunk_end,
                                self.config.text_config.hc_mult as u32,
                                d as u32,
                            );
                            enc.memory_barrier_buffers();
                        }
                        embed_encoded = true;
                    }
                    if let Some(i) = phase2_layer.take() {
                        let layer_is_decoder = eff_mode == PrefillCedMode::TailOnly
                            && decoder_phase
                            && i >= ced_mid;
                        let t_layer = if layer_is_decoder { tail } else { t };
                        let start_layer = if layer_is_decoder {
                            tail_start
                        } else {
                            abs_start
                        };
                        let offload = {
                            let store = self
                                .store
                                .as_ref()
                                .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                            let io = self
                                .io_queue
                                .as_ref()
                                .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                            Some(OffloadCtx {
                                device,
                                store,
                                io_queue: io,
                                io_files: &self.io_files,
                            })
                        };
                        let capture = if capture_dspark && want_hidden {
                            let buf = hidden.as_ref().unwrap();
                            let byte_offset = if small_tail_hidden {
                                0
                            } else if layer_is_decoder {
                                (chunk_start + (t - tail)) * hidden_cols * 2
                            } else {
                                chunk_start * hidden_cols * 2
                            };
                            Some(CaptureOut {
                                buffer: buf,
                                byte_offset,
                            })
                        } else {
                            None
                        };
                        let engram_idx = self.layers[i].engram_table_index;
                        let engram_ids = engram_idx
                            .and_then(|idx| engram_rows_by_layer.get(idx))
                            .map(|v| v.as_slice());
                        self.layers[i].encode_map_experts_to_slots(
                            &mut enc,
                            &self.scratch,
                            &self.kernels,
                            t_layer,
                            i as u32,
                        )?;
                        let layer = &self.layers[i];
                        let args = LayerForwardArgs {
                            cfg: &self.config.text_config,
                            kernels: &self.kernels,
                            mla_kernels: &self.mla_kernels,
                            scratch: &mut self.scratch,
                            shared: &mut self.shared,
                            cache: &mut kv_caches[i],
                            device,
                            start_pos: start_layer,
                            t: t_layer,
                            engram_row_ids: engram_ids,
                            capture_out: capture,
                            offload,
                        };
                        layer.encode_offloaded_phase2(&mut enc, &args)?;
                        enc.memory_barrier_buffers();
                    }
                    while layer_idx < layer_stop {
                        let i = layer_idx;
                        self.spec_engram_us += prepare_engram_for_layer(
                            &self.layers,
                            &mut self.scratch,
                            i,
                            &engram_layers,
                            &engram_rows_by_layer,
                            t,
                            &mut pending_engram_jobs,
                            true,
                            &mut staged_engram_mask,
                        )?;
                        if !next_chunk_engram_started
                            && last_engram_layer == Some(i)
                            && let Some(lookahead_tokens) =
                                next_chunk_tokens_for_lookahead
                        {
                            prefetch_next_chunk_engram_for_fields(
                                &self.layers,
                                self.engram_hasher.as_ref(),
                                self.engram_token_map.as_deref(),
                                &mut self.pending_next_chunk_engram,
                                lookahead_tokens,
                                &next_history,
                            );
                            next_chunk_engram_started = true;
                        }
                        if eff_mode == PrefillCedMode::SkipDecoder && i == ced_mid {
                            let engram_idx = self.layers[i].engram_table_index;
                            let engram_ids = engram_idx
                                .and_then(|idx| engram_rows_by_layer.get(idx))
                                .map(|v| v.as_slice());
                            {
                                let layer = &self.layers[i];
                                let mut args = LayerForwardArgs {
                                    cfg: &self.config.text_config,
                                    kernels: &self.kernels,
                                    mla_kernels: &self.mla_kernels,
                                    scratch: &mut self.scratch,
                                    shared: &mut self.shared,
                                    cache: &mut kv_caches[i],
                                    device,
                                    start_pos: abs_start,
                                    t,
                                    engram_row_ids: engram_ids,
                                    capture_out: None,
                                    offload: None,
                                };
                                layer.encode_ced_kv_only(&mut enc, &mut args)?;
                            }
                            layer_idx += 1;
                            continue;
                        }
                        if eff_mode == PrefillCedMode::TailOnly
                            && i == ced_mid
                            && !mid_kv_done
                        {
                            let engram_idx = self.layers[i].engram_table_index;
                            let engram_ids = engram_idx
                                .and_then(|idx| engram_rows_by_layer.get(idx))
                                .map(|v| v.as_slice());
                            let capture_off = if small_tail_hidden {
                                0
                            } else {
                                (chunk_start + (t - tail)) * hidden_cols * 2
                            };
                            {
                                let layer = &self.layers[i];
                                let mut args = LayerForwardArgs {
                                    cfg: &self.config.text_config,
                                    kernels: &self.kernels,
                                    mla_kernels: &self.mla_kernels,
                                    scratch: &mut self.scratch,
                                    shared: &mut self.shared,
                                    cache: &mut kv_caches[i],
                                    device,
                                    start_pos: abs_start,
                                    t,
                                    engram_row_ids: engram_ids,
                                    capture_out: if capture_dspark && want_hidden {
                                        let buf = hidden.as_ref().unwrap();
                                        Some(CaptureOut {
                                            buffer: buf,
                                            byte_offset: capture_off,
                                        })
                                    } else {
                                        None
                                    },
                                    offload: None,
                                };
                                layer.encode_ced_tail_kv_and_slice(
                                    &mut enc,
                                    &mut args,
                                    tail,
                                )?;
                            }
                            mid_kv_done = true;
                            decoder_phase = true;
                            // Commit/wait before the tail pass so host-side
                            // tail RoPE table staging cannot overwrite tables
                            // still needed by the encoder layers in this CB.
                            mid_split = true;
                            break;
                        }
                        let is_offloaded = matches!(
                            self.layers[i].experts,
                            LayerExpertStorage::Offloaded(_)
                        );
                        let offload = if is_offloaded {
                            let store = self
                                .store
                                .as_ref()
                                .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                            let io = self
                                .io_queue
                                .as_ref()
                                .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                            Some(OffloadCtx {
                                device,
                                store,
                                io_queue: io,
                                io_files: &self.io_files,
                            })
                        } else {
                            None
                        };
                        let layer_is_decoder = eff_mode == PrefillCedMode::TailOnly
                            && decoder_phase
                            && i >= ced_mid;
                        let t_layer = if layer_is_decoder { tail } else { t };
                        let start_layer = if layer_is_decoder {
                            tail_start
                        } else {
                            abs_start
                        };
                        let capture = if capture_dspark && want_hidden {
                            let buf = hidden.as_ref().unwrap();
                            let byte_offset = if small_tail_hidden {
                                0
                            } else if layer_is_decoder {
                                (chunk_start + (t - tail)) * hidden_cols * 2
                            } else {
                                chunk_start * hidden_cols * 2
                            };
                            Some(CaptureOut {
                                buffer: buf,
                                byte_offset,
                            })
                        } else {
                            None
                        };
                        let engram_idx = self.layers[i].engram_table_index;
                        let engram_ids = engram_idx
                            .and_then(|idx| engram_rows_by_layer.get(idx))
                            .map(|v| v.as_slice());
                        let skip_kv = eff_mode == PrefillCedMode::TailOnly
                            && decoder_phase
                            && i == ced_mid;
                        {
                            let layer = &self.layers[i];
                            let mut args = LayerForwardArgs {
                                cfg: &self.config.text_config,
                                kernels: &self.kernels,
                                mla_kernels: &self.mla_kernels,
                                scratch: &mut self.scratch,
                                shared: &mut self.shared,
                                cache: &mut kv_caches[i],
                                device,
                                start_pos: start_layer,
                                t: t_layer,
                                engram_row_ids: engram_ids,
                                capture_out: capture,
                                offload,
                            };
                            if is_offloaded {
                                layer.encode_offloaded_phase1_with_opts(
                                    &mut enc,
                                    &mut args,
                                    skip_kv,
                                )?;
                                enc.memory_barrier_buffers();
                            } else {
                                layer.encode_resident_with_opts(
                                    &mut enc,
                                    &mut args,
                                    skip_kv,
                                )?;
                            }
                        }
                        if layer_is_decoder {
                            if i > ced_mid {
                                kv_caches[i].offset = abs_start + t;
                            }
                            kv_caches[i].local_len = tail.min(ced_window);
                        }
                        if is_offloaded {
                            stop_offload = Some(i);
                            layer_idx += 1;
                            break;
                        } else {
                            layer_idx += 1;
                        }
                    }
                    if stop_offload.is_none()
                        && layer_idx >= self.layers.len()
                        && (!last_logit_only || chunk_end == total_t)
                    {
                        let final_t = if eff_mode == PrefillCedMode::TailOnly
                            && decoder_phase
                        {
                            tail
                        } else {
                            t
                        };
                        // Final HC pre-mix + norm + vocabulary head.
                        self.kernels.hc_pre_norm_bf16(
                            &mut enc,
                            &self.scratch.h,
                            &self.scratch.pre,
                            &self.final_norm,
                            &self.scratch.x,
                            None,
                            final_t as u32,
                            d as u32,
                            false,
                        );
                        enc.memory_barrier_buffers();
                        if last_logit_only {
                            encode_head_offset(
                                &mut enc,
                                &self.kernels.head_bf16_fp32,
                                &self.scratch.x,
                                (final_t - 1) * d * 2,
                                &self.head,
                                &logits,
                                0,
                                1,
                                vocab as u32,
                                d as u32,
                            );
                        } else if eff_mode == PrefillCedMode::TailOnly
                            || chunk_start == 0
                        {
                            self.kernels.head_bf16_fp32(
                                &mut enc,
                                &self.scratch.x,
                                &self.head,
                                &logits,
                                final_t as u32,
                                vocab as u32,
                                d as u32,
                            );
                        } else {
                            encode_head_offset(
                                &mut enc,
                                &self.kernels.head_bf16_fp32,
                                &self.scratch.x,
                                0,
                                &self.head,
                                &logits,
                                chunk_start * vocab * 4,
                                final_t as u32,
                                vocab as u32,
                                d as u32,
                            );
                        }
                        enc.memory_barrier_buffers();
                        if let Some(filter) = stochastic_filter {
                            let sparse_logit_at_zero = last_logit_only
                                || eff_mode == PrefillCedMode::TailOnly
                                || chunk_start == 0;
                            let sparse_rows = if !sparse_logit_at_zero {
                                None
                            } else if last_logit_only {
                                Some(1usize)
                            } else {
                                Some(final_t)
                            };
                            if let Some(rows) = sparse_rows
                                .filter(|&r| {
                                    r > 0
                                        && r <= MAX_SPARSE_TARGET_ROWS
                                })
                            {
                                encode_sparse_target_extraction(
                                    &self.kernels,
                                    &mut enc,
                                    &logits,
                                    &self.scratch,
                                    rows,
                                    vocab,
                                    filter,
                                );
                                cb_sparse_rows = Some(rows);
                            } else {
                                sparse_target_ok = false;
                            }
                        }
                        if greedy_only {
                            let (logit_off, argmax_rows) = if last_logit_only {
                                (0, 1)
                            } else if eff_mode == PrefillCedMode::TailOnly {
                                (0, final_t as u32)
                            } else {
                                (chunk_start * vocab * 4, final_t as u32)
                            };
                            self.kernels.argmax_rows_f32_at(
                                &mut enc,
                                &logits,
                                logit_off,
                                &self.scratch.argmax_out,
                                0,
                                argmax_rows,
                                vocab as u32,
                            );
                            enc.memory_barrier_buffers();
                        }
                    }
                    enc.end();
                }
                let phase1_started = if t > 1 {
                    Some(std::time::Instant::now())
                } else {
                    None
                };
                cb.commit();
                cb.wait_until_completed()?;
                if let Some(rows) = cb_sparse_rows {
                    let parsed =
                        read_scratch_sparse_target_rows(&self.scratch, rows);
                    append_sparse_rows(&mut sparse_target_parts, parsed);
                }
                if let Some(started) = phase1_started {
                    self.prefill_phase1_us +=
                        started.elapsed().as_micros() as u64;
                }
                if mid_split {
                    mid_split = false;
                    if let Some(mask) = &chunk_mask {
                        self.scratch.set_image_mask(&mask[t - tail..t]);
                    }
                    // Bounded CED replay skipped positions before the tail, so
                    // any previously-stored decoder local windows (e.g. after a
                    // prefix-cache restore) are non-contiguous and must be dropped.
                    for cache in kv_caches.iter_mut().skip(ced_mid) {
                        cache.local_len = 0;
                    }
                    continue;
                }
                if let Some(i) = stop_offload {
                    let layer_is_decoder = eff_mode == PrefillCedMode::TailOnly
                        && decoder_phase
                        && i >= ced_mid;
                    let t_layer = if layer_is_decoder { tail } else { t };
                    let start_layer = if layer_is_decoder {
                        tail_start
                    } else {
                        abs_start
                    };
                    let offload = {
                        let store = self
                            .store
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                        let io = self
                            .io_queue
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                        Some(OffloadCtx {
                            device,
                            store,
                            io_queue: io,
                            io_files: &self.io_files,
                        })
                    };
                    let engram_idx = self.layers[i].engram_table_index;
                    let engram_ids = engram_idx
                        .and_then(|idx| engram_rows_by_layer.get(idx))
                        .map(|v| v.as_slice());
                    if t_layer > 1 && staging.is_some() {
                        let (io_us, gpu_us) = {
                            let next_j = ((i + 1)..active_end_layer).find(|&j| {
                                matches!(
                                    &self.layers[j].experts,
                                    LayerExpertStorage::Offloaded(_)
                                )
                            });
                            let next_t_layer = next_j.map_or(t, |j| {
                                prefill_layer_effective_t(
                                    eff_mode,
                                    decoder_phase,
                                    j,
                                    ced_mid,
                                    t,
                                    tail,
                                )
                            });
                            let blind_next_prefetch =
                                should_blind_prefetch_next_layer(
                                    next_t_layer,
                                    blind_prefetch_min_t,
                                );
                            let (head, tail) = self.layers.split_at_mut(i + 1);
                            let layer = &mut head[i];
                            let next_prefetch: Option<(
                                usize,
                                Vec<u16>,
                                &[bf_offload::ExpertFileRanges],
                            )> = if blind_next_prefetch {
                                next_j.and_then(|j| {
                                    let next_layer = &tail[j - (i + 1)];
                                    if let LayerExpertStorage::Offloaded(pool) =
                                        &next_layer.experts
                                    {
                                        let next_cfg_idx = next_layer.cfg_layer_idx;
                                        Some((
                                            next_cfg_idx,
                                            pool.non_resident_experts(),
                                            pool.ranges(),
                                        ))
                                    } else {
                                        None
                                    }
                                })
                            } else {
                                None
                            };
                            let next_prefetch_ref = next_prefetch
                                .as_ref()
                                .map(|(j, cold, ranges)| (*j, cold.as_slice(), *ranges));
                            let mut args = LayerForwardArgs {
                                cfg: &self.config.text_config,
                                kernels: &self.kernels,
                                mla_kernels: &self.mla_kernels,
                                scratch: &mut self.scratch,
                                shared: &mut self.shared,
                                cache: &mut kv_caches[i],
                                device,
                                start_pos: start_layer,
                                t: t_layer,
                                engram_row_ids: engram_ids,
                                capture_out: None,
                                offload,
                            };
                            let staging_pool =
                                staging.as_mut().expect("staging checked above");
                            layer.run_offloaded_prefill_phase2_staged(
                                queue,
                                &mut args,
                                staging_pool,
                                next_prefetch_ref,
                            )?
                        };
                        self.prefill_io_us += io_us;
                        self.prefill_gpu_us += gpu_us;
                        phase2_layer = None;
                    } else {
                        let layer = &mut self.layers[i];
                        let mut args = LayerForwardArgs {
                            cfg: &self.config.text_config,
                            kernels: &self.kernels,
                            mla_kernels: &self.mla_kernels,
                            scratch: &mut self.scratch,
                            shared: &mut self.shared,
                            cache: &mut kv_caches[i],
                            device,
                            start_pos: start_layer,
                            t: t_layer,
                            engram_row_ids: engram_ids,
                            capture_out: None,
                            offload,
                        };
                        if t_layer > 1 {
                            layer.run_offloaded_prefill_phase2(queue, &mut args)?;
                            phase2_layer = None;
                        } else {
                            layer.resolve_offloaded_routes(&mut args)?;
                            phase2_layer = Some(i);
                        }
                    }
                } else {
                    if eff_mode == PrefillCedMode::SkipDecoder {
                        for cache in kv_caches.iter_mut().skip(ced_mid + 1) {
                            cache.offset = abs_start + t;
                            cache.local_len = 0;
                        }
                    }
                    break;
                }
            }
            // Copy only the DSpark hidden rows decoder-target layers actually
            // wrote in this chunk that belong to the retained CED TailOnly
            // window. This keeps a small final chunk whose effective mode
            // flips to Off (and SkipDecoder chunks) from copying
            // uninitialized scratch rows into `hidden_out`.
            if let Some(out_buf) = hidden_out.as_ref()
                && let Some((src_row, dst_row, rows)) = ced_hidden_copy_span(
                    ced_enabled,
                    ced_mode,
                    eff_mode,
                    chunk_start,
                    t,
                    tail,
                    total_t,
                    tail_out_rows,
                )
            {
                let src_buf_row = if small_tail_hidden {
                    let capture_base_row = match eff_mode {
                        PrefillCedMode::TailOnly => chunk_start + (t - tail),
                        _ => chunk_start,
                    };
                    src_row.checked_sub(capture_base_row).ok_or_else(|| {
                        anyhow!("dspark hidden source row underflow")
                    })?
                } else {
                    src_row
                };
                let src_offset = src_buf_row
                    .checked_mul(hidden_cols)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| anyhow!("dspark hidden source offset overflow"))?;
                let dst_offset = dst_row
                    .checked_mul(hidden_cols)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| anyhow!("dspark hidden destination offset overflow"))?;
                let count = rows
                    .checked_mul(hidden_cols)
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| anyhow!("dspark hidden copy count overflow"))?;
                let cb = queue.new_command_buffer()?;
                {
                    let mut enc = cb.new_compute_encoder()?;
                    self.mla_kernels.copy_bf16(
                        &mut enc,
                        hidden.as_ref().unwrap(),
                        src_offset,
                        out_buf,
                        dst_offset,
                        count,
                    );
                    enc.memory_barrier_buffers();
                    enc.end();
                }
                cb.commit();
                cb.wait_until_completed()?;
            }
            let drain_us =
                drain_pending_engram_jobs(&self.layers, &mut pending_engram_jobs)?;
            self.spec_engram_us += drain_us;
            if greedy_only
                && eff_mode != PrefillCedMode::SkipDecoder
                && (!last_logit_only || chunk_end == total_t)
            {
                let greedy_rows = if last_logit_only {
                    1
                } else if eff_mode == PrefillCedMode::TailOnly {
                    tail
                } else {
                    t
                };
                let bytes = self.scratch.argmax_out.as_bytes();
                for r in 0..greedy_rows {
                    let o = r * 4;
                    greedy_tokens.push(u32::from_le_bytes([
                        bytes[o],
                        bytes[o + 1],
                        bytes[o + 2],
                        bytes[o + 3],
                    ]));
                }
            }
            *engram_history = next_history;
            if ced_enabled {
                if ced_mode == PrefillCedMode::SkipDecoder {
                    last_output_rows = 1;
                } else if ced_mode == PrefillCedMode::TailOnly
                    && eff_mode != PrefillCedMode::SkipDecoder
                {
                    last_output_rows = if last_logit_only {
                        1
                    } else if eff_mode == PrefillCedMode::TailOnly {
                        tail
                    } else {
                        total_t
                    };
                }
            }

            if total_t > 1 {
                if let Some(cb) = &self.prefill_progress_cb {
                    cb(chunk_end, prefill_timing_start.elapsed().as_secs_f64());
                }
            }
            chunk_idx += 1;
        }
        self.scratch.clear_image_mask();
        if ced_skip_decoder {
            let zero_len = (vocab * 4).min(logits.as_bytes().len());
            logits.as_bytes_mut()[..zero_len].fill(0);
        }
        // Keep the staging pool alive across consecutive prefill slices and
        // decode turns so the next prefill reuses its banks.
        if let Some(pool) = staging {
            self.cached_prefill_staging = Some(pool);
        }
        if decode_sized && drop_prefill_staging_enabled() {
            if let Some(mut pool) = self.cached_prefill_staging.take() {
                pool.drain_all();
            }
        }

        let expected_sparse_rows = if total_t == 0 { 0 } else { last_output_rows };
        let sparse_target_p = if stochastic_filter.is_some()
            && sparse_target_ok
            && expected_sparse_rows > 0
        {
            sparse_target_parts
                .filter(|rows| rows.exact_flags.len() == expected_sparse_rows)
        } else {
            None
        };
        if total_t >= 256 {
            let wall_ms = prefill_timing_start.elapsed().as_secs_f64() * 1000.0;
            let phase1_ms =
                self.prefill_phase1_us.saturating_sub(prefill_phase1_start) as f64
                    / 1000.0;
            let io_ms = self.prefill_io_us.saturating_sub(prefill_io_start) as f64
                / 1000.0;
            let gpu_ms = self.prefill_gpu_us.saturating_sub(prefill_gpu_start) as f64
                / 1000.0;
            let engram_ms =
                self.spec_engram_us.saturating_sub(prefill_engram_start) as f64
                    / 1000.0;
            let setup_ms =
                self.prefill_setup_us.saturating_sub(prefill_setup_start) as f64
                    / 1000.0;
            let dec_wall_ms = prefill_dec_wall_us as f64 / 1000.0;
            eprintln!(
                "[prefill] timing: total_t={total_t} wall={wall_ms:.1}ms phase1={phase1_ms:.1}ms io={io_ms:.1}ms gpu={gpu_ms:.1}ms engram={engram_ms:.1}ms setup={setup_ms:.1}ms dec_wall={dec_wall_ms:.1}ms"
            );
        }

        Ok(ForwardOutput {
            logits,
            rows: if total_t == 0 { 0 } else { last_output_rows },
            vocab_size: vocab,
            greedy_tokens: if greedy_only {
                Some(greedy_tokens)
            } else {
                None
            },
            sparse_target_p,
            dspark_hidden: if ced_enabled
                && ced_mode == PrefillCedMode::TailOnly
            {
                hidden_out.or(hidden)
            } else {
                hidden
            },
            dspark_hidden_rows: if !capture_dspark || ced_skip_decoder {
                0
            } else if ced_enabled && ced_mode == PrefillCedMode::TailOnly {
                tail_out_rows
            } else {
                total_t
            },
            dspark_hidden_cols: if capture_dspark && !ced_skip_decoder {
                hidden_cols
            } else {
                0
            },
        })
    }

    /// Non-mutating speculative-tree verification forward for a `1 <= T <= 16`
    /// node tree.
    ///
    /// Every node's logits (and staged KV rows) are computed along its exact
    /// ancestor branch without mutating the committed `kv_caches` metadata or
    /// KV buffers. Per-node raw KV, compressor rows, and staged tree attention
    /// keys are saved in per-layer staging buffers for
    /// [`Self::commit_tree_winning_path`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tree_verify(
        &mut self,
        queue: &CommandQueue,
        tree: &TreeVerifyInput<'_>,
        kv_caches: &mut [LayerKvCache],
        engram_history: &[i64],
        start_pos: usize,
        capture_dspark: bool,
        greedy_only: bool,
        stochastic_filter: Option<StochasticTargetFilter>,
    ) -> Result<ForwardOutput> {
        validate_tree_verify_input(tree)?;
        let t = tree.tokens.len();
        self.scratch.tree_len = t;
        let result = self.forward_tree_verify_inner(
            queue,
            tree,
            kv_caches,
            engram_history,
            start_pos,
            capture_dspark,
            greedy_only,
            stochastic_filter,
        );
        // Never leak tree staging state or stale RoPE table keys into a later
        // linear forward even if verification returns an error.
        self.scratch.tree_len = 0;
        self.scratch.clear_image_mask();
        self.scratch.begin_chunk_staging();
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tree_verify_inner(
        &mut self,
        queue: &CommandQueue,
        tree: &TreeVerifyInput<'_>,
        kv_caches: &mut [LayerKvCache],
        engram_history: &[i64],
        start_pos: usize,
        capture_dspark: bool,
        greedy_only: bool,
        stochastic_filter: Option<StochasticTargetFilter>,
    ) -> Result<ForwardOutput> {
        self.last_step_miss_experts = 0;
        let vocab = self.config.text_config.vocab_size;
        let d = self.config.text_config.hidden_size;
        let t = tree.tokens.len();
        if kv_caches.len() != self.layers.len() {
            bail!(
                "kv_caches length {} != layers {}",
                kv_caches.len(),
                self.layers.len()
            );
        }
        for (i, cache) in kv_caches.iter().enumerate() {
            if cache.offset != start_pos {
                bail!(
                    "layer {i} cache offset {} != start_pos {start_pos}",
                    cache.offset
                );
            }
        }
        let max_depth = tree.depths.iter().copied().max().unwrap_or(0) as usize;
        let window = self.config.text_config.sliding_window.max(1);
        let has_sparse = self.layers.iter().any(|layer| layer.attn_ratio > 0);
        if has_sparse && max_depth >= window {
            bail!(
                "tree verify depth {max_depth} must be < sliding window {window} for sparse MLA layers"
            );
        }
        start_pos
            .checked_add(max_depth)
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| anyhow!("tree verify position exceeds i32"))?;

        // Hash Engram rows and launch the first Engram layer's prefetch as
        // early as possible: neither depends on KV sync, tree metadata, or
        // RoPE precomputation below. Only the first Engram layer (L1) is
        // launched upfront so it gets the full Engram I/O pool while Layer 0
        // runs; Layer 14 is launched once L1 finishes staging.
        let mut engram_rows_by_layer: Vec<Vec<u64>> = Vec::new();
        if let Some(hasher) = &self.engram_hasher {
            engram_rows_by_layer = compute_engram_rows_for_tree_with_image_mask(
                hasher,
                self.engram_token_map.as_deref(),
                tree.tokens,
                tree.parents,
                engram_history,
                start_pos,
                self.config.text_config.engram_max_ngram_size,
                None,
            );
        }

        let engram_layers: Vec<usize> = (0..self.layers.len())
            .filter(|&i| self.layers[i].engram_table_index.is_some())
            .collect();
        let mut pending_engram_jobs: Vec<(usize, EngramPrefetchJob)> =
            Vec::with_capacity(2);
        if engram_prefetch_enabled() && !engram_rows_by_layer.is_empty() {
            let t_start = std::time::Instant::now();
            for &engram_layer in initial_engram_prefetch_layers(&engram_layers) {
                if let Some(job) = start_engram_prefetch_for_layer(
                    &self.layers[engram_layer],
                    &engram_rows_by_layer,
                    t,
                ) {
                    pending_engram_jobs.push((engram_layer, job));
                }
            }
            self.spec_engram_us += t_start.elapsed().as_micros() as u64;
        }

        self.shared.reset();
        self.scratch.begin_chunk_staging();
        // Reset per-step Engram staging bits at the start of every tree-verify
        // step so stale staged tables are impossible.
        let mut staged_engram_mask: u8 = 0;
        self.scratch.fill_tokens(tree.tokens);
        self.scratch.fill_pre_identity(t);
        self.scratch.clear_image_mask();

        let mut ratio2_pending: Option<usize> = None;
        for (i, cache) in kv_caches.iter_mut().enumerate() {
            if cache.layout.is_kv_source && cache.layout.ratio > 0 {
                if cache.layout.ratio > 1 {
                    let pending = cache.pending_len.min(1);
                    if let Some(prev) = ratio2_pending {
                        if prev != pending {
                            bail!(
                                "inconsistent ratio-2 pending_len across KV source layers at layer {i}"
                            );
                        }
                    } else {
                        ratio2_pending = Some(pending);
                    }
                }
                let needed = cache.comp_len.checked_add(t).ok_or_else(|| {
                    anyhow!("tree compressed KV staging overflow at layer {i}")
                })?;
                if needed > cache.layout.max_comp {
                    bail!(
                        "tree compressed KV staging capacity {} exceeded ({needed}) at layer {i}",
                        cache.layout.max_comp
                    );
                }
                cache.sync_tree_verify_comp_bf16(&self.device)?;
            }
        }
        stage_tree_verify_metadata(&mut self.scratch, tree, start_pos)?;
        self.scratch.precompute_rope_for_tree(
            &self.config.text_config,
            kv_caches,
            start_pos,
            tree.depths,
        )?;

        let logits_bytes = t
            .checked_mul(vocab)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("tree verify logits buffer size overflow"))?;
        let mut logits = if t <= MAX_POOLED_DECODE_ROWS
            && self.decode_logits_pool.slot_len() >= logits_bytes
        {
            self.next_decode_logits()
        } else {
            self.device.new_buffer(logits_bytes)?
        };
        let target_count = self
            .config
            .text_config
            .dspark_target_layer_ids
            .len()
            .max(1);
        let hidden_cols = target_count * d;
        let hidden = if capture_dspark {
            let bytes = t
                .max(1)
                .checked_mul(hidden_cols)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| anyhow!("tree verify dspark hidden size overflow"))?;
            if t <= MAX_POOLED_DECODE_ROWS
                && self.decode_hidden_pool.slot_len() >= bytes
            {
                Some(self.next_decode_hidden())
            } else {
                Some(self.device.new_buffer(bytes)?)
            }
        } else {
            None
        };

        let mut greedy_tokens: Vec<u32> = Vec::new();
        let mut sparse_target_parts: Option<SparseTargetRows> = None;
        let mut sparse_target_ok = stochastic_filter.is_some();
        let mut embed_encoded = false;
        let mut layer_idx = 0usize;
        let mut tail_encoded = false;
        let hc_mult = self.config.text_config.hc_mult;
        let cfg = &self.config.text_config;

        if let Some(dist) = self.dist.clone() {
            if dist_fast_sync_enabled_with_override(t, self.dist_fast_sync_override) {
                ensure_dist_local_logits(
                    &self.device,
                    &mut self.dist_local_logits,
                    t,
                    self.local_vocab,
                )?;
                let mut fast_sync = FastSyncHostRunner::new(self.layers.len() * 2);
                let mut pending_moe_hc_post: Option<usize> = None;
                let cb = queue.new_command_buffer()?;
                {
                    let mut enc = cb.new_compute_encoder()?;
                    if !embed_encoded {
                        self.mla_kernels.embed_lookup_bf16(
                            &mut enc,
                            &self.scratch.token_ids,
                            &self.embed,
                            &self.scratch.h,
                            t as u32,
                            d as u32,
                            hc_mult as u32,
                            vocab as u32,
                        );
                        enc.memory_barrier_buffers();
                        embed_encoded = true;
                    }
                    for i in 0..self.layers.len() {
                        self.spec_engram_us += prepare_engram_for_layer(
                            &self.layers,
                            &mut self.scratch,
                            i,
                            &engram_layers,
                            &engram_rows_by_layer,
                            t,
                            &mut pending_engram_jobs,
                            engram_prefetch_enabled(),
                            &mut staged_engram_mask,
                        )?;
                        if let Some(hc_t) = pending_moe_hc_post.take() {
                            self.kernels.hc_post_f32_bf16(
                                &mut enc,
                                &self.scratch.dist_sub_f32,
                                &self.scratch.h,
                                &self.scratch.mix_post,
                                &self.scratch.mix_comb,
                                &self.scratch.h,
                                hc_t as u32,
                                d as u32,
                            );
                            enc.memory_barrier_buffers();
                        }
                        let capture = if capture_dspark {
                            Some(CaptureOut {
                                buffer: hidden.as_ref().unwrap(),
                                byte_offset: 0,
                            })
                        } else {
                            None
                        };
                        let engram_idx = self.layers[i].engram_table_index;
                        let engram_ids = engram_idx
                            .and_then(|idx| engram_rows_by_layer.get(idx))
                            .map(|v| v.as_slice());
                        let eff_t = {
                            let layer = &self.layers[i];
                            let mut args = LayerForwardArgs {
                                cfg,
                                kernels: &self.kernels,
                                mla_kernels: &self.mla_kernels,
                                scratch: &mut self.scratch,
                                shared: &mut self.shared,
                                cache: &mut kv_caches[i],
                                device: &self.device,
                                start_pos,
                                t,
                                engram_row_ids: engram_ids,
                                capture_out: capture,
                                offload: None,
                            };
                            layer.encode_distributed_attn_with_opts(
                                &mut enc,
                                &mut args,
                                false,
                            )?
                        };
                        if let Some(eff_t) = eff_t {
                            fast_sync.encode_fence(
                                &mut enc,
                                &self.kernels,
                                &self.scratch,
                                eff_t * d,
                            );
                            self.layers[i].encode_distributed_moe(
                                &mut enc,
                                cfg,
                                eff_t,
                                &self.scratch,
                                &self.kernels,
                            )?;
                            fast_sync.encode_fence(
                                &mut enc,
                                &self.kernels,
                                &self.scratch,
                                eff_t * d,
                            );
                            pending_moe_hc_post = Some(eff_t);
                        }
                    }
                    let local_logits = self
                        .dist_local_logits
                        .as_ref()
                        .expect("dist_local_logits initialized above");
                    encode_distributed_lm_head_into_encoder(
                        &mut enc,
                        &self.kernels,
                        &self.final_norm,
                        &self.head,
                        &self.scratch,
                        local_logits,
                        pending_moe_hc_post.take(),
                        t,
                        0,
                        t,
                        self.local_vocab,
                        d,
                    );
                    enc.end();
                }
                fast_sync.commit_and_run(cb, &dist, &mut self.scratch)?;
                let local_logits = self
                    .dist_local_logits
                    .as_ref()
                    .expect("dist_local_logits initialized above");
                let cb_sparse = finish_distributed_lm_head(
                    queue,
                    &self.kernels,
                    &self.scratch,
                    &dist,
                    local_logits,
                    &mut logits,
                    0,
                    t,
                    self.local_vocab,
                    vocab,
                    greedy_only,
                    stochastic_filter,
                    true,
                )?;
                if let Some(rows) = cb_sparse {
                    let parsed = read_scratch_sparse_target_rows(&self.scratch, rows);
                    append_sparse_rows(&mut sparse_target_parts, parsed);
                } else if stochastic_filter.is_some() {
                    sparse_target_ok = false;
                }
                layer_idx = self.layers.len();
                tail_encoded = true;
            } else {
            let mut pending_moe_hc_post: Option<usize> = None;
            for i in 0..self.layers.len() {
                self.spec_engram_us += prepare_engram_for_layer(
                    &self.layers,
                    &mut self.scratch,
                    i,
                    &engram_layers,
                    &engram_rows_by_layer,
                    t,
                    &mut pending_engram_jobs,
                    engram_prefetch_enabled(),
                    &mut staged_engram_mask,
                )?;
                let capture = if capture_dspark {
                    Some(CaptureOut {
                        buffer: hidden.as_ref().unwrap(),
                        byte_offset: 0,
                    })
                } else {
                    None
                };
                let engram_idx = self.layers[i].engram_table_index;
                let engram_ids = engram_idx
                    .and_then(|idx| engram_rows_by_layer.get(idx))
                    .map(|v| v.as_slice());

                // CB #1: (embed / pending MoE hc_post) + TP tree attention up through wo_b.
                let eff_t = {
                    let cb = queue.new_command_buffer()?;
                    let eff_t = {
                        let mut enc = cb.new_compute_encoder()?;
                        if !embed_encoded {
                            self.mla_kernels.embed_lookup_bf16(
                                &mut enc,
                                &self.scratch.token_ids,
                                &self.embed,
                                &self.scratch.h,
                                t as u32,
                                d as u32,
                                hc_mult as u32,
                                vocab as u32,
                            );
                            enc.memory_barrier_buffers();
                            embed_encoded = true;
                        }
                        if let Some(hc_t) = pending_moe_hc_post.take() {
                            self.kernels.hc_post_f32_bf16(
                                &mut enc,
                                &self.scratch.dist_sub_f32,
                                &self.scratch.h,
                                &self.scratch.mix_post,
                                &self.scratch.mix_comb,
                                &self.scratch.h,
                                hc_t as u32,
                                d as u32,
                            );
                            enc.memory_barrier_buffers();
                        }
                        let layer = &self.layers[i];
                        let mut args = LayerForwardArgs {
                            cfg,
                            kernels: &self.kernels,
                            mla_kernels: &self.mla_kernels,
                            scratch: &mut self.scratch,
                            shared: &mut self.shared,
                            cache: &mut kv_caches[i],
                            device: &self.device,
                            start_pos,
                            t,
                            engram_row_ids: engram_ids,
                            capture_out: capture,
                            offload: None,
                        };
                        let eff = layer.encode_distributed_attn_with_opts(
                            &mut enc,
                            &mut args,
                            false,
                        )?;
                        enc.end();
                        eff
                    };
                    cb.commit();
                    cb.wait_until_completed()?;
                    eff_t
                };

                if let Some(eff_t) = eff_t {
                    all_reduce_f32_buffer(&dist, &mut self.scratch.dist_sub_f32, eff_t * d)?;
                    {
                        let cb = queue.new_command_buffer()?;
                        {
                            let mut enc = cb.new_compute_encoder()?;
                            self.layers[i].encode_distributed_moe(
                                &mut enc,
                                cfg,
                                eff_t,
                                &self.scratch,
                                &self.kernels,
                            )?;
                            enc.end();
                        }
                        cb.commit();
                        cb.wait_until_completed()?;
                    }
                    all_reduce_f32_buffer(&dist, &mut self.scratch.dist_sub_f32, eff_t * d)?;
                    pending_moe_hc_post = Some(eff_t);
                }
            }

            let cb_sparse = run_distributed_lm_head(
                &self.device,
                queue,
                &self.kernels,
                &self.final_norm,
                &self.head,
                &self.scratch,
                &dist,
                &mut self.dist_local_logits,
                pending_moe_hc_post.take(),
                t,
                0,
                t,
                0,
                self.local_vocab,
                vocab,
                d,
                &mut logits,
                greedy_only,
                stochastic_filter,
                true,
            )?;
            if let Some(rows) = cb_sparse {
                let parsed = read_scratch_sparse_target_rows(&self.scratch, rows);
                append_sparse_rows(&mut sparse_target_parts, parsed);
            } else if stochastic_filter.is_some() {
                sparse_target_ok = false;
            }
            layer_idx = self.layers.len();
            tail_encoded = true;
            }
        }

        while layer_idx < self.layers.len() {
            let l0 = layer_idx;
            let mut l1 =
                (l0 + self.spec_group_size.max(8)).min(self.layers.len());
            if l0 == 0
                && let Some(&first_l) = engram_layers.first()
                && first_l > l0
                && first_l < 8
                && first_l < l1
                && self.layers[first_l]
                    .engram_table_index
                    .is_some_and(|idx| idx < 2)
            {
                self.spec_engram_us += prepare_engram_for_layer(
                    &self.layers,
                    &mut self.scratch,
                    first_l,
                    &engram_layers,
                    &engram_rows_by_layer,
                    t,
                    &mut pending_engram_jobs,
                    engram_prefetch_enabled(),
                    &mut staged_engram_mask,
                )?;
            }
            let pending_layers: Vec<usize> = pending_engram_jobs
                .iter()
                .map(|(layer, _)| *layer)
                .collect();
            l1 = spec_group_end_for_pending_engram(l0, l1, &pending_layers);
            if l1 <= l0 {
                l1 = (l0 + 1).min(self.layers.len());
            }
            let pre_layer_kv_meta: Vec<LayerKvMeta> = (l0..l1)
                .map(|i| LayerKvMeta::capture(&kv_caches[i]))
                .collect();
            self.scratch.spec_miss_layer.as_bytes_mut()[..4]
                .copy_from_slice(&u32::MAX.to_le_bytes());

            let t_enc0 = std::time::Instant::now();
            let cb = queue.new_command_buffer()?;
            let mut cb_sparse_rows: Option<usize> = None;
            let mut shared_after: Vec<SharedMeta> =
                Vec::with_capacity(l1 - l0);
            {
                let mut enc = cb.new_compute_encoder()?;
                if !embed_encoded {
                    self.mla_kernels.embed_lookup_bf16(
                        &mut enc,
                        &self.scratch.token_ids,
                        &self.embed,
                        &self.scratch.h,
                        t as u32,
                        d as u32,
                        hc_mult as u32,
                        vocab as u32,
                    );
                    enc.memory_barrier_buffers();
                    embed_encoded = true;
                }
                enc.begin_indirect_recording(
                    self.scratch.spec_indirect_args.clone(),
                    MAX_SPEC_INDIRECT_SLOTS,
                );
                for i in l0..l1 {
                    self.spec_engram_us += prepare_engram_for_layer(
                        &self.layers,
                        &mut self.scratch,
                        i,
                        &engram_layers,
                        &engram_rows_by_layer,
                        t,
                        &mut pending_engram_jobs,
                        engram_prefetch_enabled(),
                        &mut staged_engram_mask,
                    )?;
                    let is_offloaded = matches!(
                        &self.layers[i].experts,
                        LayerExpertStorage::Offloaded(_)
                    );
                    let offload = if is_offloaded {
                        let store = self
                            .store
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                        let io = self
                            .io_queue
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                        Some(OffloadCtx {
                            device: &self.device,
                            store,
                            io_queue: io,
                            io_files: &self.io_files,
                        })
                    } else {
                        None
                    };
                    let capture = if capture_dspark {
                        hidden.as_ref().map(|buf| CaptureOut {
                            buffer: buf,
                            byte_offset: 0,
                        })
                    } else {
                        None
                    };
                    let engram_idx = self.layers[i].engram_table_index;
                    let engram_ids = engram_idx
                        .and_then(|idx| engram_rows_by_layer.get(idx))
                        .map(|v| v.as_slice());
                    {
                        let layer = &self.layers[i];
                        let mut args = LayerForwardArgs {
                            cfg,
                            kernels: &self.kernels,
                            mla_kernels: &self.mla_kernels,
                            scratch: &mut self.scratch,
                            shared: &mut self.shared,
                            cache: &mut kv_caches[i],
                            device: &self.device,
                            start_pos,
                            t,
                            engram_row_ids: engram_ids,
                            capture_out: capture,
                            offload,
                        };
                        if is_offloaded {
                            layer.encode_offloaded_speculative_scratch(
                                &mut enc,
                                &mut args,
                                i as u32,
                            )?;
                        } else {
                            layer.encode_resident(&mut enc, &mut args)?;
                        }
                    }
                    shared_after.push(SharedMeta::capture(&self.shared));
                }
                if l1 == self.layers.len() {
                    self.kernels.hc_pre_norm_bf16(
                        &mut enc,
                        &self.scratch.h,
                        &self.scratch.pre,
                        &self.final_norm,
                        &self.scratch.x,
                        None,
                        t as u32,
                        d as u32,
                        false,
                    );
                    enc.memory_barrier_buffers();
                    self.kernels.head_bf16_fp32(
                        &mut enc,
                        &self.scratch.x,
                        &self.head,
                        &logits,
                        t as u32,
                        vocab as u32,
                        d as u32,
                    );
                    enc.memory_barrier_buffers();
                    if let Some(filter) = stochastic_filter {
                        if t <= MAX_SPARSE_TARGET_ROWS {
                            encode_sparse_target_extraction(
                                &self.kernels,
                                &mut enc,
                                &logits,
                                &self.scratch,
                                t,
                                vocab,
                                filter,
                            );
                            cb_sparse_rows = Some(t);
                        } else {
                            sparse_target_ok = false;
                        }
                    }
                    if greedy_only {
                        self.kernels.argmax_rows_f32_at(
                            &mut enc,
                            &logits,
                            0,
                            &self.scratch.argmax_out,
                            0,
                            t as u32,
                            vocab as u32,
                        );
                        enc.memory_barrier_buffers();
                    }
                }
                let total_slots = enc.flush_indirect_recording() as u32;
                debug_assert!(
                    (total_slots as usize) < MAX_SPEC_INDIRECT_SLOTS,
                    "speculative indirect slot overflow: {total_slots}"
                );
                self.scratch.spec_indirect_total.as_bytes_mut()[..4]
                    .copy_from_slice(&total_slots.to_le_bytes());
                enc.end();
            }
            self.spec_encode_us += t_enc0.elapsed().as_micros() as u64;
            cb.commit();
            if let Some(next_layer) = pending_engram_jobs
                .iter()
                .map(|(layer, _)| *layer)
                .min()
                && next_layer == l1
                && next_layer < self.layers.len()
                && self.layers[next_layer]
                    .engram_table_index
                    .is_some_and(|idx| idx < 2)
            {
                self.spec_engram_us += prepare_engram_for_layer(
                    &self.layers,
                    &mut self.scratch,
                    next_layer,
                    &engram_layers,
                    &engram_rows_by_layer,
                    t,
                    &mut pending_engram_jobs,
                    engram_prefetch_enabled(),
                    &mut staged_engram_mask,
                )?;
            }
            let t_gpu0 = std::time::Instant::now();
            cb.wait_until_completed()?;
            self.spec_gpu_wait_us += t_gpu0.elapsed().as_micros() as u64;

            let miss_bytes = &self.scratch.spec_miss_layer.as_bytes()[..4];
            let miss_layer = u32::from_le_bytes([
                miss_bytes[0],
                miss_bytes[1],
                miss_bytes[2],
                miss_bytes[3],
            ]);
            if miss_layer == u32::MAX {
                if let Some(rows) = cb_sparse_rows {
                    let parsed =
                        read_scratch_sparse_target_rows(&self.scratch, rows);
                    append_sparse_rows(&mut sparse_target_parts, parsed);
                }
                for i in l0..l1 {
                    if !matches!(
                        &self.layers[i].experts,
                        LayerExpertStorage::Offloaded(_)
                    ) {
                        continue;
                    }
                    let r = t * self.layers[i].topk;
                    spec_routed_experts_into(
                        &self.scratch,
                        i,
                        r,
                        &mut self.scratch_routed_ids,
                    );
                    dedup_expert_ids_into(
                        &self.scratch_routed_ids,
                        &mut self.scratch_unique_ids,
                    );
                    if let LayerExpertStorage::Offloaded(pool) =
                        &mut self.layers[i].experts
                    {
                        self.scratch_slot_map.clear();
                        self.scratch_slot_map
                            .resize(self.scratch_routed_ids.len(), 0);
                        if !pool.try_map_all_resident_hits(
                            &self.scratch_routed_ids,
                            &mut self.scratch_slot_map,
                        ) {
                            bail!(
                                "speculative fast path expert miss in layer {i}"
                            );
                        }
                        pool.touch_resident(&self.scratch_unique_ids);
                    }
                }
                self.spec_groups_ok += 1;
                self.spec_miss_streak = 0;
                self.spec_group_size = (self.spec_group_size * 2)
                    .min(self.layers.len().max(1));
                layer_idx = l1;
                if l1 == self.layers.len() {
                    tail_encoded = true;
                }
                continue;
            }

            let m = miss_layer as usize;
            debug_assert!(m >= l0 && m < l1);
            for i in l0..m {
                if !matches!(
                    &self.layers[i].experts,
                    LayerExpertStorage::Offloaded(_)
                ) {
                    continue;
                }
                let r = t * self.layers[i].topk;
                spec_routed_experts_into(
                    &self.scratch,
                    i,
                    r,
                    &mut self.scratch_routed_ids,
                );
                dedup_expert_ids_into(
                    &self.scratch_routed_ids,
                    &mut self.scratch_unique_ids,
                );
                if let LayerExpertStorage::Offloaded(pool) =
                    &mut self.layers[i].experts
                {
                    pool.touch_resident(&self.scratch_unique_ids);
                }
            }
            shared_after[m - l0].restore(&mut self.shared);
            for i in (m + 1)..l1 {
                pre_layer_kv_meta[i - l0].restore(&mut kv_caches[i]);
            }
            let offload = {
                let store = self
                    .store
                    .as_ref()
                    .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                let io = self
                    .io_queue
                    .as_ref()
                    .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                Some(OffloadCtx {
                    device: &self.device,
                    store,
                    io_queue: io,
                    io_files: &self.io_files,
                })
            };
            let (misses, io_us) = {
                let layer = &mut self.layers[m];
                let mut args = LayerForwardArgs {
                    cfg,
                    kernels: &self.kernels,
                    mla_kernels: &self.mla_kernels,
                    scratch: &mut self.scratch,
                    shared: &mut self.shared,
                    cache: &mut kv_caches[m],
                    device: &self.device,
                    start_pos,
                    t,
                    engram_row_ids: None,
                    capture_out: None,
                    offload,
                };
                layer.run_decode_miss_phase2_overlapped(
                    queue,
                    &mut args,
                    self.decode_probation.as_mut(),
                )?
            };
            self.spec_miss_experts += misses as u64;
            self.spec_miss_io_us += io_us;
            if let Some(slot) = self.layer_decode_misses.get_mut(m) {
                *slot += misses as u64;
            }
            self.last_step_miss_experts += misses as u64;
            self.spec_groups_miss += 1;
            shrink_spec_group_size(
                &mut self.spec_group_size,
                &mut self.spec_miss_streak,
                self.layers.len(),
            );
            layer_idx = m + 1;
        }

        if !tail_encoded {
            // The final layer missed in the last speculative CB, so the
            // indirect tail zeroed the final norm/head/sparse-extraction
            // dispatches. Run them in a fresh command buffer.
            let t_enc0 = std::time::Instant::now();
            let cb = queue.new_command_buffer()?;
            let mut cb_sparse_rows: Option<usize> = None;
            {
                let mut enc = cb.new_compute_encoder()?;
                self.kernels.hc_pre_norm_bf16(
                    &mut enc,
                    &self.scratch.h,
                    &self.scratch.pre,
                    &self.final_norm,
                    &self.scratch.x,
                    None,
                    t as u32,
                    d as u32,
                    false,
                );
                enc.memory_barrier_buffers();
                self.kernels.head_bf16_fp32(
                    &mut enc,
                    &self.scratch.x,
                    &self.head,
                    &logits,
                    t as u32,
                    vocab as u32,
                    d as u32,
                );
                enc.memory_barrier_buffers();
                if let Some(filter) = stochastic_filter {
                    if t <= MAX_SPARSE_TARGET_ROWS {
                        encode_sparse_target_extraction(
                            &self.kernels,
                            &mut enc,
                            &logits,
                            &self.scratch,
                            t,
                            vocab,
                            filter,
                        );
                        cb_sparse_rows = Some(t);
                    } else {
                        sparse_target_ok = false;
                    }
                }
                if greedy_only {
                    self.kernels.argmax_rows_f32_at(
                        &mut enc,
                        &logits,
                        0,
                        &self.scratch.argmax_out,
                        0,
                        t as u32,
                        vocab as u32,
                    );
                    enc.memory_barrier_buffers();
                }
                enc.end();
            }
            self.spec_encode_us += t_enc0.elapsed().as_micros() as u64;
            cb.commit();
            let t_gpu0 = std::time::Instant::now();
            cb.wait_until_completed()?;
            self.spec_gpu_wait_us += t_gpu0.elapsed().as_micros() as u64;
            if let Some(rows) = cb_sparse_rows {
                let parsed =
                    read_scratch_sparse_target_rows(&self.scratch, rows);
                append_sparse_rows(&mut sparse_target_parts, parsed);
            }
        }

        let drain_us =
            drain_pending_engram_jobs(&self.layers, &mut pending_engram_jobs)?;
        self.spec_engram_us += drain_us;
        if greedy_only {
            let bytes = self.scratch.argmax_out.as_bytes();
            for r in 0..t {
                let o = r * 4;
                greedy_tokens.push(u32::from_le_bytes([
                    bytes[o],
                    bytes[o + 1],
                    bytes[o + 2],
                    bytes[o + 3],
                ]));
            }
        }
        let sparse_target_p = if stochastic_filter.is_some()
            && sparse_target_ok
        {
            sparse_target_parts.filter(|rows| rows.exact_flags.len() == t)
        } else {
            None
        };
        Ok(ForwardOutput {
            logits,
            rows: t,
            vocab_size: vocab,
            greedy_tokens: if greedy_only {
                Some(greedy_tokens)
            } else {
                None
            },
            sparse_target_p,
            dspark_hidden: hidden,
            dspark_hidden_rows: if capture_dspark { t } else { 0 },
            dspark_hidden_cols: if capture_dspark { hidden_cols } else { 0 },
        })
    }

    /// Commit a winning root-to-node path after [`Self::forward_tree_verify`].
    ///
    /// Gathers each layer's staged raw KV rows in `winning_path` order and
    /// updates the sliding window plus (for KV-source layers) ratio-1/ratio-2
    /// compressed KV, index keys, and pending compressor state in one command
    /// buffer across all layers. Local sliding-window updates touch only
    /// per-layer buffers and are emitted in parallel (overflow layers batch
    /// through disjoint scratch slabs with a single barrier per batch); only
    /// the few KV-source layers share compressor scratch and need barriers.
    /// The resulting caches are bit-identical to running the model linearly on
    /// the winning branch tokens.
    pub fn commit_tree_winning_path(
        &mut self,
        queue: &CommandQueue,
        kv_caches: &mut [LayerKvCache],
        winning_path: &[usize],
    ) -> Result<()> {
        if kv_caches.is_empty() {
            bail!("commit_tree_winning_path requires at least one layer cache");
        }
        if kv_caches.len() != self.layers.len() {
            bail!(
                "kv_caches length {} != layers {}",
                kv_caches.len(),
                self.layers.len()
            );
        }
        let m = winning_path.len();
        if m == 0 || m > VERIFY_RAW_MAX_ROWS {
            bail!(
                "winning_path length {m} out of range 1..={VERIFY_RAW_MAX_ROWS}"
            );
        }
        if winning_path[0] != 0 {
            bail!(
                "winning_path must start at root node 0, got {}",
                winning_path[0]
            );
        }
        for (i, cache) in kv_caches.iter().enumerate() {
            let staged = cache.verify_tree_len;
            if staged == 0 {
                bail!("layer {i} has no staged tree verify rows");
            }
            if let Some(&idx) = winning_path.iter().find(|&&idx| idx >= staged)
            {
                bail!(
                    "winning_path index {idx} >= staged tree rows {staged} at layer {i}"
                );
            }
        }
        let start_pos = kv_caches[0].offset;
        if kv_caches.iter().any(|cache| cache.offset != start_pos) {
            bail!("commit_tree_winning_path requires uniform cache offsets");
        }

        self.shared.reset();
        self.scratch.begin_chunk_staging();
        let cfg = &self.config.text_config;
        fill_commit_rope_comp(
            &mut self.scratch,
            cfg,
            &self.layers,
            kv_caches,
            m,
        )?;

        struct CommitUpdate {
            is_kv_source: bool,
            ratio: usize,
            new_comp_rows: usize,
            new_pending: usize,
        }
        let contiguous = winning_path_is_contiguous_prefix(winning_path);
        let hd = cfg.head_dim as u32;
        let hd_bytes = cfg.head_dim * 2;
        let idxd = cfg.index_head_dim as u32;
        let rd = cfg.qk_rope_head_dim as u32;
        let eps = cfg.rms_norm_eps;
        let window = cfg.sliding_window.max(1);
        let kernels = &self.kernels;
        let mla = &self.mla_kernels;
        let mut updates: Vec<CommitUpdate> =
            Vec::with_capacity(self.layers.len());
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            for i in 0..self.layers.len() {
                let layer = &self.layers[i];
                let cache = &mut kv_caches[i];
                let s = &mut self.scratch;
                let old_comp_len = cache.comp_len;
                let ratio = layer.ratio;
                let old_pending = if ratio > 1 {
                    cache.pending_len.min(1)
                } else {
                    0
                };

                let mut new_comp_rows = 0usize;
                let mut new_pending = old_pending;
                if layer.is_kv_source && ratio > 0 {
                    let comp = layer.compressor.as_ref().ok_or_else(|| {
                        anyhow!("missing compressor weights at layer {i}")
                    })?;
                    let raw_kv = cache
                        .verify_comp_kv_raw
                        .as_ref()
                        .ok_or_else(|| {
                            anyhow!("missing staged compressor KV rows at layer {i}")
                        })?;
                    if ratio == 1 {
                        if contiguous {
                            mla.copy_bf16(
                                &mut enc,
                                raw_kv,
                                0,
                                &s.comp_kv_all,
                                0,
                                m as u32 * hd,
                            );
                        } else {
                            for (dst_row, &src_row) in
                                winning_path.iter().enumerate()
                            {
                                mla.copy_bf16(
                                    &mut enc,
                                    raw_kv,
                                    src_row * hd_bytes,
                                    &s.comp_kv_all,
                                    dst_row * hd_bytes,
                                    hd,
                                );
                            }
                        }
                        enc.memory_barrier_buffers();
                        mla.compress_kv_ratio1_bf16(
                            &mut enc,
                            &s.comp_kv_all,
                            &comp.norm,
                            &s.comp_latent,
                            m as u32,
                            hd,
                            eps,
                        );
                        enc.memory_barrier_buffers();
                        encode_rope_offset(
                            &mut enc,
                            &kernels.rope_bf16,
                            &s.comp_latent,
                            0,
                            &s.cos_comp_r1,
                            &s.sin_comp_r1,
                            &s.comp_rope,
                            0,
                            m as u32,
                            1,
                            hd,
                            rd,
                            false,
                        );
                        enc.memory_barrier_buffers();
                        let ckv =
                            cache.comp_kv.as_ref().ok_or_else(|| {
                                anyhow!("missing comp_kv at layer {i}")
                            })?;
                        mla.pack_fp4_gs16_e4m3_at(
                            &mut enc,
                            &s.comp_rope,
                            ckv,
                            old_comp_len
                                * packed_row_bytes(cfg.head_dim),
                            m as u32,
                            hd,
                        );
                        if layer.is_index_source {
                            let idx = layer.indexer.as_ref().ok_or_else(|| {
                                anyhow!("missing indexer weights at layer {i}")
                            })?;
                            let wk = idx.wk.as_ref().ok_or_else(|| {
                                anyhow!("missing indexer.wk at layer {i}")
                            })?;
                            let kn = idx.k_norm.as_ref().ok_or_else(|| {
                                anyhow!("missing indexer.k_norm at layer {i}")
                            })?;
                            mla.bf16_linear_bf16(
                                &mut enc,
                                &s.comp_latent,
                                wk,
                                &s.idx_k_raw,
                                m as u32,
                                idxd,
                                hd,
                            );
                            enc.memory_barrier_buffers();
                            kernels.rmsnorm_bf16(
                                &mut enc,
                                &s.idx_k_raw,
                                kn,
                                &s.idx_k_norm,
                                m as u32,
                                idxd,
                                eps,
                            );
                            enc.memory_barrier_buffers();
                            encode_rope_offset(
                                &mut enc,
                                &kernels.rope_bf16,
                                &s.idx_k_norm,
                                0,
                                &s.cos_comp_r1,
                                &s.sin_comp_r1,
                                &s.idx_k_rope,
                                0,
                                m as u32,
                                1,
                                idxd,
                                rd,
                                false,
                            );
                            enc.memory_barrier_buffers();
                            let index_k_fp4 = cache.layout.index_k_fp4;
                            let ik =
                                cache.index_k.as_ref().ok_or_else(|| {
                                    anyhow!("missing index_k at layer {i}")
                                })?;
                            if index_k_fp4 {
                                mla.pack_fp4_gs32_e8m0_at(
                                    &mut enc,
                                    &s.idx_k_rope,
                                    ik,
                                    old_comp_len
                                        * packed_index_k_row_bytes(
                                            cfg.index_head_dim,
                                        ),
                                    m as u32,
                                    idxd,
                                );
                            } else {
                                mla.act_quant_fp4_gs32_e8m0(
                                    &mut enc,
                                    &s.idx_k_rope,
                                    &s.idx_k_rope,
                                    m as u32,
                                    idxd,
                                );
                                enc.memory_barrier_buffers();
                                mla.copy_bf16(
                                    &mut enc,
                                    &s.idx_k_rope,
                                    0,
                                    ik,
                                    old_comp_len * cfg.index_head_dim * 2,
                                    m as u32 * idxd,
                                );
                            }
                        }
                        new_comp_rows = m;
                        new_pending = 0;
                    } else {
                        let raw_gate = cache
                            .verify_comp_gate_raw
                            .as_ref()
                            .ok_or_else(|| {
                                anyhow!(
                                    "missing staged compressor gate rows at layer {i}"
                                )
                            })?;
                        let total_rows = old_pending + m;
                        new_comp_rows = total_rows / ratio;
                        new_pending = total_rows % ratio;
                        if old_pending == 1 {
                            let pkv = cache
                                .pending_kv
                                .as_ref()
                                .ok_or_else(|| {
                                    anyhow!("missing pending_kv at layer {i}")
                                })?;
                            let pgate = cache
                                .pending_gate
                                .as_ref()
                                .ok_or_else(|| {
                                    anyhow!("missing pending_gate at layer {i}")
                                })?;
                            mla.copy_bf16(
                                &mut enc,
                                pkv,
                                0,
                                &s.comp_kv_all,
                                0,
                                hd,
                            );
                            mla.copy_bf16(
                                &mut enc,
                                pgate,
                                0,
                                &s.comp_gate_all,
                                0,
                                hd,
                            );
                        }
                        if contiguous {
                            mla.copy_bf16(
                                &mut enc,
                                raw_kv,
                                0,
                                &s.comp_kv_all,
                                old_pending * hd_bytes,
                                m as u32 * hd,
                            );
                            mla.copy_bf16(
                                &mut enc,
                                raw_gate,
                                0,
                                &s.comp_gate_all,
                                old_pending * hd_bytes,
                                m as u32 * hd,
                            );
                        } else {
                            for (dst_row, &src_row) in
                                winning_path.iter().enumerate()
                            {
                                let dst = old_pending + dst_row;
                                mla.copy_bf16(
                                    &mut enc,
                                    raw_kv,
                                    src_row * hd_bytes,
                                    &s.comp_kv_all,
                                    dst * hd_bytes,
                                    hd,
                                );
                                mla.copy_bf16(
                                    &mut enc,
                                    raw_gate,
                                    src_row * hd_bytes,
                                    &s.comp_gate_all,
                                    dst * hd_bytes,
                                    hd,
                                );
                            }
                        }
                        enc.memory_barrier_buffers();
                        mla.compress_kv_ratio2_bf16(
                            &mut enc,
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
                            let pkv = cache
                                .pending_kv
                                .as_ref()
                                .ok_or_else(|| {
                                    anyhow!("missing pending_kv at layer {i}")
                                })?;
                            let pgate = cache
                                .pending_gate
                                .as_ref()
                                .ok_or_else(|| {
                                    anyhow!("missing pending_gate at layer {i}")
                                })?;
                            let last_row = total_rows - 1;
                            mla.copy_bf16(
                                &mut enc,
                                &s.comp_kv_all,
                                last_row * hd_bytes,
                                pkv,
                                0,
                                hd,
                            );
                            mla.copy_bf16(
                                &mut enc,
                                &s.comp_gate_all,
                                last_row * hd_bytes,
                                pgate,
                                0,
                                hd,
                            );
                            enc.memory_barrier_buffers();
                        }
                        if new_comp_rows > 0 {
                            encode_rope_offset(
                                &mut enc,
                                &kernels.rope_bf16,
                                &s.comp_latent,
                                0,
                                &s.cos_comp,
                                &s.sin_comp,
                                &s.comp_rope,
                                0,
                                new_comp_rows as u32,
                                1,
                                hd,
                                rd,
                                false,
                            );
                            enc.memory_barrier_buffers();
                            let ckv =
                                cache.comp_kv.as_ref().ok_or_else(|| {
                                    anyhow!("missing comp_kv at layer {i}")
                                })?;
                            mla.pack_fp4_gs16_e4m3_at(
                                &mut enc,
                                &s.comp_rope,
                                ckv,
                                old_comp_len
                                    * packed_row_bytes(cfg.head_dim),
                                new_comp_rows as u32,
                                hd,
                            );
                            if layer.is_index_source {
                                let idx =
                                    layer.indexer.as_ref().ok_or_else(|| {
                                        anyhow!(
                                            "missing indexer weights at layer {i}"
                                        )
                                    })?;
                                let wk = idx.wk.as_ref().ok_or_else(|| {
                                    anyhow!("missing indexer.wk at layer {i}")
                                })?;
                                let kn = idx.k_norm.as_ref().ok_or_else(|| {
                                    anyhow!("missing indexer.k_norm at layer {i}")
                                })?;
                                mla.bf16_linear_bf16(
                                    &mut enc,
                                    &s.comp_latent,
                                    wk,
                                    &s.idx_k_raw,
                                    new_comp_rows as u32,
                                    idxd,
                                    hd,
                                );
                                enc.memory_barrier_buffers();
                                kernels.rmsnorm_bf16(
                                    &mut enc,
                                    &s.idx_k_raw,
                                    kn,
                                    &s.idx_k_norm,
                                    new_comp_rows as u32,
                                    idxd,
                                    eps,
                                );
                                enc.memory_barrier_buffers();
                                encode_rope_offset(
                                    &mut enc,
                                    &kernels.rope_bf16,
                                    &s.idx_k_norm,
                                    0,
                                    &s.cos_comp,
                                    &s.sin_comp,
                                    &s.idx_k_rope,
                                    0,
                                    new_comp_rows as u32,
                                    1,
                                    idxd,
                                    rd,
                                    false,
                                );
                                enc.memory_barrier_buffers();
                                let index_k_fp4 =
                                    cache.layout.index_k_fp4;
                                let ik = cache.index_k.as_ref().ok_or_else(|| {
                                    anyhow!("missing index_k at layer {i}")
                                })?;
                                if index_k_fp4 {
                                    mla.pack_fp4_gs32_e8m0_at(
                                        &mut enc,
                                        &s.idx_k_rope,
                                        ik,
                                        old_comp_len
                                            * packed_index_k_row_bytes(
                                                cfg.index_head_dim,
                                            ),
                                        new_comp_rows as u32,
                                        idxd,
                                    );
                                } else {
                                    mla.act_quant_fp4_gs32_e8m0(
                                        &mut enc,
                                        &s.idx_k_rope,
                                        &s.idx_k_rope,
                                        new_comp_rows as u32,
                                        idxd,
                                    );
                                    enc.memory_barrier_buffers();
                                    mla.copy_bf16(
                                        &mut enc,
                                        &s.idx_k_rope,
                                        0,
                                        ik,
                                        old_comp_len
                                            * cfg.index_head_dim * 2,
                                        new_comp_rows as u32 * idxd,
                                    );
                                }
                            }
                        }
                    }
                }
                updates.push(CommitUpdate {
                    is_kv_source: layer.is_kv_source,
                    ratio,
                    new_comp_rows,
                    new_pending,
                });
            }

            // ---- Local sliding-window KV updates for all layers ----------
            // Each layer updates only its own `cache.local_kv`, so the layers
            // are mutually independent. Direct layers (no window shift, or
            // no old rows survive) write winning rows straight into
            // `cache.local_kv` with zero shared scratch and zero barriers.
            // Overflow layers assemble the retained `window`-row window in
            // disjoint slices of the existing `s.local_work` / `s.kv_rope`
            // scratch slabs (`kv_rope` is unused by the KV-source compressor
            // path above), then copy back after a single barrier per batch.
            let s = &mut self.scratch;
            let hd_bytes_div = hd_bytes.max(1);
            let local_work_rows = s.local_work.len() / hd_bytes_div;
            let kv_rope_rows = s.kv_rope.len() / hd_bytes_div;
            let mut overflow_entries: Vec<(usize, TreeLocalWindowPlan)> =
                Vec::new();
            for i in 0..self.layers.len() {
                let cache = &mut kv_caches[i];
                let old_local_len = cache.local_len.min(window);
                let plan = plan_tree_local_window(old_local_len, m, window);
                if plan.direct {
                    let dst_row = plan.old_keep;
                    if contiguous {
                        mla.copy_bf16(
                            &mut enc,
                            &cache.verify_tree_local_kv,
                            plan.win_start * hd_bytes,
                            cache.local_kv.as_ref(),
                            dst_row * hd_bytes,
                            plan.win_keep as u32 * hd,
                        );
                    } else {
                        for j in 0..plan.win_keep {
                            let src_node = winning_path[plan.win_start + j];
                            mla.copy_bf16(
                                &mut enc,
                                &cache.verify_tree_local_kv,
                                src_node * hd_bytes,
                                cache.local_kv.as_ref(),
                                (dst_row + j) * hd_bytes,
                                hd,
                            );
                        }
                    }
                } else {
                    overflow_entries.push((i, plan));
                }
            }
            if !overflow_entries.is_empty() {
                let mut batches: Vec<
                    Vec<(usize, bool, usize, TreeLocalWindowPlan)>,
                > = Vec::new();
                let mut cur: Vec<(usize, bool, usize, TreeLocalWindowPlan)> =
                    Vec::new();
                let mut lw_used = 0usize;
                let mut kv_used = 0usize;
                for &(i, plan) in &overflow_entries {
                    if !cur.is_empty()
                        && lw_used + window > local_work_rows
                        && kv_used + window > kv_rope_rows
                    {
                        batches.push(std::mem::take(&mut cur));
                        lw_used = 0;
                        kv_used = 0;
                    }
                    if lw_used + window <= local_work_rows {
                        cur.push((i, false, lw_used, plan));
                        lw_used += window;
                    } else if kv_used + window <= kv_rope_rows {
                        cur.push((i, true, kv_used, plan));
                        kv_used += window;
                    } else {
                        // Defensive fallback for tiny scratch slabs: flush and
                        // reuse `local_work` from row 0.
                        batches.push(std::mem::take(&mut cur));
                        kv_used = 0;
                        cur.push((i, false, 0, plan));
                        lw_used = window;
                    }
                }
                if !cur.is_empty() {
                    batches.push(cur);
                }
                let num_batches = batches.len();
                for (batch_idx, batch) in batches.into_iter().enumerate() {
                    // Phase A: gather `[old tail | winning rows]` into slabs.
                    for &(i, use_kv_rope, slot_row, plan) in &batch {
                        let cache = &mut kv_caches[i];
                        let dst_off = slot_row * hd_bytes;
                        let slab = if use_kv_rope {
                            &s.kv_rope
                        } else {
                            &s.local_work
                        };
                        mla.copy_bf16(
                            &mut enc,
                            cache.local_kv.as_ref(),
                            plan.src_row * hd_bytes,
                            slab,
                            dst_off,
                            plan.old_keep as u32 * hd,
                        );
                        let win_dst_off = dst_off + plan.old_keep * hd_bytes;
                        if contiguous {
                            mla.copy_bf16(
                                &mut enc,
                                &cache.verify_tree_local_kv,
                                plan.win_start * hd_bytes,
                                slab,
                                win_dst_off,
                                plan.win_keep as u32 * hd,
                            );
                        } else {
                            for j in 0..plan.win_keep {
                                let src_node = winning_path[plan.win_start + j];
                                mla.copy_bf16(
                                    &mut enc,
                                    &cache.verify_tree_local_kv,
                                    src_node * hd_bytes,
                                    slab,
                                    win_dst_off + j * hd_bytes,
                                    hd,
                                );
                            }
                        }
                    }
                    enc.memory_barrier_buffers();
                    // Phase B: copy each assembled window back to its cache.
                    for &(i, use_kv_rope, slot_row, plan) in &batch {
                        let cache = &mut kv_caches[i];
                        let src_off = slot_row * hd_bytes;
                        let slab = if use_kv_rope {
                            &s.kv_rope
                        } else {
                            &s.local_work
                        };
                        mla.copy_bf16(
                            &mut enc,
                            slab,
                            src_off,
                            cache.local_kv.as_ref(),
                            0,
                            plan.keep as u32 * hd,
                        );
                    }
                    if batch_idx + 1 < num_batches {
                        enc.memory_barrier_buffers();
                    }
                }
            }
            enc.end();
        }
        cb.commit();
        // Non-blocking commit: the winning-path KV update is fully ordered on
        // the same FIFO `MTLCommandQueue` as the next GPU operation
        // (`dspark.propose`, `gather_dspark_winning_hidden`,
        // `forward_tree_verify`, or prefix-snapshot queue sync).
        //
        // Safety: commit writes only `kv_caches[0..N]` and reads
        // `verify_tree_local_kv`, `verify_comp_kv_raw`, `verify_comp_gate_raw`,
        // `pending_kv`, `pending_gate`, and `cos_comp*`/`sin_comp*`. CPU setup
        // for the next `dspark.propose` only writes `token_ids`, `pre`,
        // `route_*`, `cos_main`, `sin_main`, `gpu_ctx_cos/sin`, and
        // `gpu_draft_*` — all disjoint from those buffers. The previous
        // `forward_tree_verify` already waited, so `cos_comp*` is idle when
        // this commit's CPU RoPE fill writes it; any subsequent commit/forward
        // executes after an intervening FIFO queue wait (e.g. the proposal's
        // `wait_until_completed`).
        for (i, upd) in updates.into_iter().enumerate() {
            let cache = &mut kv_caches[i];
            cache.offset += m;
            cache.local_len = cache.offset.min(window);
            if upd.is_kv_source && upd.ratio > 0 {
                cache.comp_len += upd.new_comp_rows;
                if upd.ratio > 1 {
                    cache.pending_len = upd.new_pending;
                }
            }
            cache.verify_tree_len = 0;
            cache.verify_raw_len = 0;
        }
        Ok(())
    }

    /// Compact `dspark_hidden` rows `[T, cols]` to the winning path rows.
    ///
    /// Reuses `src_hidden` zero-copy when `winning_path` is the contiguous
    /// prefix `[0, 1, ..., m-1]`; otherwise allocates and gathers the selected
    /// rows on the GPU.
    pub fn gather_dspark_winning_hidden(
        &mut self,
        queue: &CommandQueue,
        src_hidden: &Buffer,
        winning_path: &[usize],
        cols: usize,
    ) -> Result<Buffer> {
        if winning_path.is_empty() {
            bail!("gather_dspark_winning_hidden requires a non-empty path");
        }
        if cols == 0 {
            bail!("gather_dspark_winning_hidden requires cols > 0");
        }
        let row_bytes = cols
            .checked_mul(2)
            .ok_or_else(|| anyhow!("dspark hidden row bytes overflow"))?;
        for &idx in winning_path {
            let end = idx
                .checked_add(1)
                .and_then(|r| r.checked_mul(row_bytes))
                .ok_or_else(|| anyhow!("dspark hidden source offset overflow"))?;
            if end > src_hidden.len() {
                bail!(
                    "gather_dspark_winning_hidden node {idx} out of bounds (need {end} bytes, have {})",
                    src_hidden.len()
                );
            }
        }
        if winning_path_is_contiguous_prefix(winning_path) {
            return Ok(src_hidden.clone());
        }
        let bytes = winning_path
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| anyhow!("dspark hidden compact size overflow"))?;
        let use_pool = winning_path.len() <= MAX_POOLED_DECODE_ROWS
            && bytes <= self.decode_hidden_pool.slot_len();
        let dst = if use_pool {
            self.next_decode_hidden()
        } else {
            self.device.new_buffer(bytes)?
        };
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            for (dst_row, &src_row) in winning_path.iter().enumerate() {
                self.mla_kernels.copy_bf16(
                    &mut enc,
                    src_hidden,
                    src_row * row_bytes,
                    &dst,
                    dst_row * row_bytes,
                    cols as u32,
                );
                enc.memory_barrier_buffers();
            }
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
        Ok(dst)
    }

    /// Fused ragged batched forward for `B` independent requests
    /// (`1 <= B <= 8`, `sum(n_b) <= 16`). Request `b` advances its own
    /// contiguous token slice of length `n_b = token_slices[b].len()` at
    /// `start_positions[b]`. Every layer runs one shared weight pass over all
    /// `T = sum(n_b)` rows, while KV, indexer-score, and attention work loops
    /// per request over its contiguous slice.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ragged_batch(
        &mut self,
        queue: &CommandQueue,
        token_slices: &[&[u32]],
        kv_caches: &mut [&mut [LayerKvCache]],
        engram_histories: &mut [&mut Vec<i64>],
        start_positions: &[usize],
        capture_dspark_outs: Option<&mut [&mut [Buffer]]>,
    ) -> Result<ForwardOutput> {
        self.forward_ragged_batch_mode(
            queue,
            token_slices,
            kv_caches,
            engram_histories,
            start_positions,
            capture_dspark_outs,
            false,
            None,
        )
    }

    /// Greedy variant of [`Self::forward_ragged_batch`] that computes GPU
    /// argmax tokens in the same command buffer and skips host logits copies.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ragged_batch_greedy(
        &mut self,
        queue: &CommandQueue,
        token_slices: &[&[u32]],
        kv_caches: &mut [&mut [LayerKvCache]],
        engram_histories: &mut [&mut Vec<i64>],
        start_positions: &[usize],
        capture_dspark_outs: Option<&mut [&mut [Buffer]]>,
    ) -> Result<ForwardOutput> {
        self.forward_ragged_batch_mode(
            queue,
            token_slices,
            kv_caches,
            engram_histories,
            start_positions,
            capture_dspark_outs,
            true,
            None,
        )
    }

    /// Stochastic variant of [`Self::forward_ragged_batch`] with per-request
    /// top-p nucleus filters.
    ///
    /// When every request in the batch shares the same filter and the total
    /// row count is at most [`MAX_SPARSE_TARGET_ROWS`], one GPU extraction
    /// launch produces the flat sparse top-1024 support rows for the whole
    /// batch. Otherwise `sparse_target_p` is `None` and callers fall back to
    /// the dense `logits` buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_ragged_batch_stochastic(
        &mut self,
        queue: &CommandQueue,
        token_slices: &[&[u32]],
        kv_caches: &mut [&mut [LayerKvCache]],
        engram_histories: &mut [&mut Vec<i64>],
        start_positions: &[usize],
        capture_dspark_outs: Option<&mut [&mut [Buffer]]>,
        filters: &[StochasticTargetFilter],
    ) -> Result<ForwardOutput> {
        self.forward_ragged_batch_mode(
            queue,
            token_slices,
            kv_caches,
            engram_histories,
            start_positions,
            capture_dspark_outs,
            false,
            Some(filters),
        )
    }

    /// Alias for [`Self::forward_ragged_batch_stochastic`] matching the
    /// `forward_tokens_*` entrypoint naming convention.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_batch_stochastic(
        &mut self,
        queue: &CommandQueue,
        token_slices: &[&[u32]],
        kv_caches: &mut [&mut [LayerKvCache]],
        engram_histories: &mut [&mut Vec<i64>],
        start_positions: &[usize],
        capture_dspark_outs: Option<&mut [&mut [Buffer]]>,
        filters: &[StochasticTargetFilter],
    ) -> Result<ForwardOutput> {
        self.forward_ragged_batch_stochastic(
            queue,
            token_slices,
            kv_caches,
            engram_histories,
            start_positions,
            capture_dspark_outs,
            filters,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_ragged_batch_mode(
        &mut self,
        queue: &CommandQueue,
        token_slices: &[&[u32]],
        kv_caches: &mut [&mut [LayerKvCache]],
        engram_histories: &mut [&mut Vec<i64>],
        start_positions: &[usize],
        capture_dspark_outs: Option<&mut [&mut [Buffer]]>,
        greedy_only: bool,
        stochastic_filters: Option<&[StochasticTargetFilter]>,
    ) -> Result<ForwardOutput> {
        self.last_step_miss_experts = 0;
        // Ragged batches are decode-sized (<= 16 rows); keep any cached
        // prefill staging pool for the next prefill unless eager drop is set.
        if drop_prefill_staging_enabled() {
            if let Some(mut pool) = self.cached_prefill_staging.take() {
                pool.drain_all();
            }
        }
        let b = token_slices.len();
        if b == 0 {
            bail!("forward_ragged_batch requires at least one request");
        }
        if b > 8 {
            bail!("forward_ragged_batch supports at most 8 requests (got {b})");
        }
        if let Some(filters) = stochastic_filters {
            if filters.len() != b {
                bail!(
                    "forward_ragged_batch_stochastic requires {b} filters (got {})",
                    filters.len()
                );
            }
        }
        if kv_caches.len() != b
            || engram_histories.len() != b
            || start_positions.len() < b
        {
            bail!(
                "forward_ragged_batch requires {b} kv_caches/engram_histories/start_positions"
            );
        }
        let mut req_rows: Vec<usize> = Vec::with_capacity(b);
        let mut total_rows = 0usize;
        for (req, slice) in token_slices.iter().enumerate() {
            if slice.is_empty() {
                bail!("forward_ragged_batch request {req} has zero tokens");
            }
            total_rows = total_rows
                .checked_add(slice.len())
                .ok_or_else(|| anyhow!("ragged batch row count overflow"))?;
            req_rows.push(slice.len());
        }
        if total_rows > 16 {
            bail!("forward_ragged_batch supports at most 16 total rows (got {total_rows})");
        }
        if total_rows > self.scratch.max_rows {
            bail!(
                "forward_ragged_batch rows {total_rows} exceeds scratch max_rows {}",
                self.scratch.max_rows
            );
        }
        let start_positions = &start_positions[..b];

        // Single-token single-request fast path keeps the classic decode path.
        if b == 1
            && total_rows == 1
            && capture_dspark_outs.is_none()
        {
            return if greedy_only {
                self.forward_tokens_with_engram_history_greedy(
                    queue,
                    token_slices[0],
                    kv_caches[0],
                    engram_histories[0],
                    start_positions[0],
                    false,
                )
            } else if let Some(filters) = stochastic_filters {
                self.forward_tokens_with_engram_history_stochastic(
                    queue,
                    token_slices[0],
                    kv_caches[0],
                    engram_histories[0],
                    start_positions[0],
                    false,
                    filters[0],
                )
            } else {
                self.forward_tokens_with_engram_history(
                    queue,
                    token_slices[0],
                    kv_caches[0],
                    engram_histories[0],
                    start_positions[0],
                    false,
                )
            };
        }

        let batch_stochastic_filter = if greedy_only {
            None
        } else {
            stochastic_filters.and_then(|filters| {
                let first = *filters.first()?;
                if filters.iter().all(|f| *f == first)
                    && total_rows <= MAX_SPARSE_TARGET_ROWS
                {
                    Some(first)
                } else {
                    None
                }
            })
        };

        let vocab = self.config.text_config.vocab_size;
        let d = self.config.text_config.hidden_size;
        let n_layers = self.layers.len();
        for req in 0..b {
            if kv_caches[req].len() != n_layers {
                bail!(
                    "request {req} kv_caches length {} != layers {n_layers}",
                    kv_caches[req].len()
                );
            }
            for (i, cache) in kv_caches[req].iter().enumerate() {
                if cache.offset != start_positions[req] {
                    bail!(
                        "request {req} layer {i} cache offset {} != start_pos {}",
                        cache.offset,
                        start_positions[req]
                    );
                }
            }
        }
        let target_count = self
            .config
            .text_config
            .dspark_target_layer_ids
            .len()
            .max(1);
        let hidden_cols = target_count * d;

        // Optional per-request DSpark hidden capture buffers.
        let mut capture_storage: Option<Vec<CaptureOut<'_>>> = None;
        let mut capture_per_target = false;
        if let Some(outs) = capture_dspark_outs.as_deref() {
            if outs.len() != b {
                bail!(
                    "capture_dspark_outs length {} != requests {b}",
                    outs.len()
                );
            }
            if outs.iter().any(|v| v.is_empty()) {
                bail!("capture_dspark_outs entries must be non-empty");
            }
            if outs.iter().all(|v| v.len() == 1) {
                let mut v = Vec::with_capacity(b);
                for out in outs {
                    v.push(CaptureOut {
                        buffer: &out[0],
                        byte_offset: 0,
                    });
                }
                capture_storage = Some(v);
            } else if outs.iter().all(|v| v.len() >= target_count) {
                capture_per_target = true;
                let mut v = Vec::with_capacity(b * target_count);
                for out in outs {
                    for ti in 0..target_count {
                        v.push(CaptureOut {
                            buffer: &out[ti],
                            byte_offset: 0,
                        });
                    }
                }
                capture_storage = Some(v);
            } else {
                bail!(
                    "capture_dspark_outs entries must each hold 1 combined buffer or {target_count} per-target buffers"
                );
            }
        }

        let logits_bytes = total_rows
            .checked_mul(vocab)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("logits buffer size overflow"))?;
        let mut logits = if total_rows <= MAX_POOLED_DECODE_ROWS
            && self.decode_logits_pool.slot_len() >= logits_bytes
        {
            self.next_decode_logits()
        } else {
            self.device.new_buffer(logits_bytes)?
        };

        let topk_idx = self.config.text_config.index_topk.max(1);
        while self.batch_shareds.len() < b {
            let state =
                SharedLayerState::with_idx_buffer(&self.device, 1, topk_idx)?;
            self.batch_shareds.push(state);
        }
        for state in &mut self.batch_shareds[..b] {
            state.reset();
        }

        self.scratch.begin_chunk_staging();
        // Reset per-call Engram staging bits so a post-commit lookahead stage
        // from an earlier batched forward can never suppress staging here.
        let mut staged_engram_mask: u8 = 0;
        self.scratch.clear_image_mask();
        let tokens_flat: Vec<u32> = token_slices
            .iter()
            .flat_map(|s| s.iter().copied())
            .collect();
        self.scratch.fill_tokens(&tokens_flat);
        self.scratch.fill_pre_identity(total_rows);

        // Per-request Engram rows concatenated in request order.
        let mut engram_rows_by_table: Vec<Vec<u64>> = Vec::new();
        if let Some(hasher) = &self.engram_hasher {
            let max_ngram = self.config.text_config.engram_max_ngram_size;
            let token_map = self.engram_token_map.as_deref();
            for req in 0..b {
                let (rows, updated) = compute_engram_rows_for_chunk(
                    hasher,
                    token_map,
                    token_slices[req],
                    engram_histories[req].as_slice(),
                    start_positions[req],
                    max_ngram,
                );
                *engram_histories[req] = updated;
                for (ti, row_ids) in rows.into_iter().enumerate() {
                    if ti >= engram_rows_by_table.len() {
                        engram_rows_by_table.resize(ti + 1, Vec::new());
                    }
                    engram_rows_by_table[ti].extend_from_slice(&row_ids);
                }
            }
        }
        // Launch async Engram row prefetches for ALL active Engram layers
        // concurrently before layer 0 encodes. Each layer's rows are joined
        // and staged into scratch just before that layer encodes, allowing a
        // cold L14 prefetch to overlap GPU compute on Layers 0..13.
        let engram_prefetch_enabled = engram_prefetch_enabled();
        let mut engram_layers: Vec<usize> = Vec::new();
        let mut pending_engram_jobs: Vec<(usize, EngramPrefetchJob)> =
            Vec::with_capacity(2);
        let t_engram0 = std::time::Instant::now();
        if engram_prefetch_enabled && !engram_rows_by_table.is_empty() {
            engram_layers = (0..self.layers.len())
                .filter(|&i| self.layers[i].engram_table_index.is_some())
                .collect();
            for &layer_idx in &engram_layers {
                if let Some(job) = start_engram_prefetch_for_layer(
                    &self.layers[layer_idx],
                    &engram_rows_by_table,
                    total_rows,
                ) {
                    pending_engram_jobs.push((layer_idx, job));
                }
            }
        }
        self.spec_engram_us += t_engram0.elapsed().as_micros() as u64;
        let topk_for_routes = self
            .layers
            .first()
            .map(|layer| layer.topk)
            .unwrap_or(self.config.text_config.num_experts_per_tok);
        self.scratch.fill_routes(total_rows, topk_for_routes);

        // RoPE tables: request rows concatenated in request order.
        let mut query_positions: Vec<i64> = Vec::with_capacity(total_rows);
        for req in 0..b {
            for j in 0..req_rows[req] {
                query_positions.push((start_positions[req] + j) as i64);
            }
        }
        fill_rope_table(
            &mut self.scratch.cos_main,
            &mut self.scratch.sin_main,
            &query_positions,
            false,
            &self.config.text_config,
        )?;
        fill_rope_table(
            &mut self.scratch.cos_comp_tok,
            &mut self.scratch.sin_comp_tok,
            &query_positions,
            true,
            &self.config.text_config,
        )?;
        let mut r1_layer: Option<usize> = None;
        let mut multi_layer: Option<usize> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if !layer.is_kv_source || layer.ratio == 0 {
                continue;
            }
            if layer.ratio == 1 {
                if r1_layer.is_none() {
                    r1_layer = Some(i);
                }
            } else if multi_layer.is_none() {
                multi_layer = Some(i);
            }
        }
        if let Some(i) = r1_layer {
            let ratio = self.layers[i].ratio;
            let mut comp_positions: Vec<i64> = Vec::new();
            for req in 0..b {
                let cache = &kv_caches[req][i];
                let pending = if ratio > 1 {
                    cache.pending_len.min(1)
                } else {
                    0
                };
                let total = pending + req_rows[req];
                let n_new = total / ratio;
                for j in 0..n_new {
                    comp_positions.push(((cache.comp_len + j) * ratio) as i64);
                }
            }
            fill_rope_table(
                &mut self.scratch.cos_comp_r1,
                &mut self.scratch.sin_comp_r1,
                &comp_positions,
                true,
                &self.config.text_config,
            )?;
        }
        if let Some(i) = multi_layer {
            let ratio = self.layers[i].ratio;
            let mut comp_positions: Vec<i64> = Vec::new();
            for req in 0..b {
                let cache = &kv_caches[req][i];
                let pending = if ratio > 1 {
                    cache.pending_len.min(1)
                } else {
                    0
                };
                let total = pending + req_rows[req];
                let n_new = total / ratio;
                for j in 0..n_new {
                    comp_positions.push(((cache.comp_len + j) * ratio) as i64);
                }
            }
            fill_rope_table(
                &mut self.scratch.cos_comp,
                &mut self.scratch.sin_comp,
                &comp_positions,
                true,
                &self.config.text_config,
            )?;
        }

        let Self {
            config,
            embed,
            final_norm,
            head,
            layers,
            kernels,
            mla_kernels,
            scratch,
            batch_shareds,
            spec_group_size,
            spec_groups_ok,
            spec_groups_miss,
            spec_miss_io_us,
            spec_miss_experts,
            spec_engram_us,
            decode_probation,
            layer_decode_misses,
            last_step_miss_experts,
            spec_miss_streak,
            spec_offload_enabled,
            store,
            io_queue,
            io_files,
            device,
            dist,
            local_vocab,
            dist_local_logits,
            dist_fast_sync_override,
            scratch_routed_ids,
            scratch_unique_ids,
            scratch_slot_map,
            ..
        } = self;
        let cfg = &config.text_config;
        let hc_mult = cfg.hc_mult;
        let mut greedy_tokens: Vec<u32> = Vec::new();
        let mut batch_sparse_encoded = false;
        let mut embed_encoded = false;
        let mut layer_idx = 0usize;
        let mut phase2_layer: Option<usize> = None;
        loop {
            if let Some(dist_ctx) = dist.as_ref() {
                if dist_fast_sync_enabled_with_override(total_rows, *dist_fast_sync_override) {
                    ensure_dist_local_logits(
                        device,
                        dist_local_logits,
                        total_rows,
                        *local_vocab,
                    )?;
                    let mut fast_sync = FastSyncHostRunner::new(layers.len() * 2);
                    let mut pending_moe_hc_post: Option<usize> = None;
                    let cb = queue.new_command_buffer()?;
                    {
                        let mut enc = cb.new_compute_encoder()?;
                        if !embed_encoded {
                            mla_kernels.embed_lookup_bf16(
                                &mut enc,
                                &scratch.token_ids,
                                embed,
                                &scratch.h,
                                total_rows as u32,
                                d as u32,
                                hc_mult as u32,
                                vocab as u32,
                            );
                            enc.memory_barrier_buffers();
                        }
                        for i in 0..layers.len() {
                            *spec_engram_us += prepare_engram_for_layer(
                                layers.as_slice(),
                                scratch,
                                i,
                                &engram_layers,
                                &engram_rows_by_table,
                                total_rows,
                                &mut pending_engram_jobs,
                                false,
                                &mut staged_engram_mask,
                            )?;
                            if let Some(hc_t) = pending_moe_hc_post.take() {
                                kernels.hc_post_f32_bf16(
                                    &mut enc,
                                    &scratch.dist_sub_f32,
                                    &scratch.h,
                                    &scratch.mix_post,
                                    &scratch.mix_comb,
                                    &scratch.h,
                                    hc_t as u32,
                                    d as u32,
                                );
                                enc.memory_barrier_buffers();
                            }
                            let mut layer_caches: Vec<&mut LayerKvCache> = kv_caches
                                .iter_mut()
                                .map(|req| &mut req[i])
                                .collect();
                            let eff_t = {
                                let mut args = BatchLayerForwardArgs {
                                    cfg,
                                    kernels: &*kernels,
                                    mla_kernels: &*mla_kernels,
                                    scratch: &mut *scratch,
                                    shareds: &mut batch_shareds[..b],
                                    caches: &mut layer_caches,
                                    device: &*device,
                                    start_positions,
                                    req_rows: &req_rows,
                                    capture_outs: capture_storage.as_deref(),
                                    capture_per_target,
                                    offload: None,
                                };
                                layers[i].encode_batch_distributed_attn(&mut enc, &mut args)?
                            };
                            fast_sync.encode_fence(&mut enc, kernels, scratch, eff_t * d);
                            layers[i].encode_batch_distributed_moe(
                                &mut enc,
                                cfg,
                                eff_t,
                                scratch,
                                kernels,
                            )?;
                            fast_sync.encode_fence(&mut enc, kernels, scratch, eff_t * d);
                            pending_moe_hc_post = Some(eff_t);
                        }
                        let local_logits = dist_local_logits
                            .as_ref()
                            .expect("dist_local_logits initialized above");
                        encode_distributed_lm_head_into_encoder(
                            &mut enc,
                            kernels,
                            final_norm,
                            head,
                            scratch,
                            local_logits,
                            pending_moe_hc_post.take(),
                            total_rows,
                            0,
                            total_rows,
                            *local_vocab,
                            d,
                        );
                        enc.end();
                    }
                    fast_sync.commit_and_run(cb, dist_ctx, scratch)?;
                    let local_logits = dist_local_logits
                        .as_ref()
                        .expect("dist_local_logits initialized above");
                    let sparse_rows = finish_distributed_lm_head(
                        queue,
                        kernels,
                        scratch,
                        dist_ctx,
                        local_logits,
                        &mut logits,
                        0,
                        total_rows,
                        *local_vocab,
                        vocab,
                        greedy_only,
                        batch_stochastic_filter,
                        true,
                    )?;
                    if sparse_rows.is_some() {
                        batch_sparse_encoded = true;
                    }
                    break;
                }
                let mut pending_moe_hc_post: Option<usize> = None;
                for i in 0..layers.len() {
                    *spec_engram_us += prepare_engram_for_layer(
                        layers.as_slice(),
                        scratch,
                        i,
                        &engram_layers,
                        &engram_rows_by_table,
                        total_rows,
                        &mut pending_engram_jobs,
                        false,
                        &mut staged_engram_mask,
                    )?;
                    let mut layer_caches: Vec<&mut LayerKvCache> = kv_caches
                        .iter_mut()
                        .map(|req| &mut req[i])
                        .collect();

                    // CB #1: (embed / pending MoE hc_post) + TP ragged-batch attention up through wo_b.
                    let eff_t = {
                        let cb = queue.new_command_buffer()?;
                        let eff_t = {
                            let mut enc = cb.new_compute_encoder()?;
                            if !embed_encoded {
                                mla_kernels.embed_lookup_bf16(
                                    &mut enc,
                                    &scratch.token_ids,
                                    embed,
                                    &scratch.h,
                                    total_rows as u32,
                                    d as u32,
                                    hc_mult as u32,
                                    vocab as u32,
                                );
                                enc.memory_barrier_buffers();
                                embed_encoded = true;
                            }
                            if let Some(hc_t) = pending_moe_hc_post.take() {
                                kernels.hc_post_f32_bf16(
                                    &mut enc,
                                    &scratch.dist_sub_f32,
                                    &scratch.h,
                                    &scratch.mix_post,
                                    &scratch.mix_comb,
                                    &scratch.h,
                                    hc_t as u32,
                                    d as u32,
                                );
                                enc.memory_barrier_buffers();
                            }
                            let mut args = BatchLayerForwardArgs {
                                cfg,
                                kernels: &*kernels,
                                mla_kernels: &*mla_kernels,
                                scratch: &mut *scratch,
                                shareds: &mut batch_shareds[..b],
                                caches: &mut layer_caches,
                                device: &*device,
                                start_positions,
                                req_rows: &req_rows,
                                capture_outs: capture_storage.as_deref(),
                                capture_per_target,
                                offload: None,
                            };
                            let eff =
                                layers[i].encode_batch_distributed_attn(&mut enc, &mut args)?;
                            enc.end();
                            eff
                        };
                        cb.commit();
                        cb.wait_until_completed()?;
                        eff_t
                    };

                    all_reduce_f32_buffer(dist_ctx, &mut scratch.dist_sub_f32, eff_t * d)?;

                    // CB #2: attn hc_post + FFN prep + EP local MoE + local combine into attn_sub.
                    {
                        let cb = queue.new_command_buffer()?;
                        {
                            let mut enc = cb.new_compute_encoder()?;
                            layers[i].encode_batch_distributed_moe(
                                &mut enc,
                                cfg,
                                eff_t,
                                scratch,
                                kernels,
                            )?;
                            enc.end();
                        }
                        cb.commit();
                        cb.wait_until_completed()?;
                    }

                    all_reduce_f32_buffer(dist_ctx, &mut scratch.dist_sub_f32, eff_t * d)?;
                    pending_moe_hc_post = Some(eff_t);
                }

                let sparse_rows = run_distributed_lm_head(
                    device,
                    queue,
                    kernels,
                    final_norm,
                    head,
                    scratch,
                    dist_ctx,
                    dist_local_logits,
                    pending_moe_hc_post.take(),
                    total_rows,
                    0,
                    total_rows,
                    0,
                    *local_vocab,
                    vocab,
                    d,
                    &mut logits,
                    greedy_only,
                    batch_stochastic_filter,
                    true,
                )?;
                if sparse_rows.is_some() {
                    batch_sparse_encoded = true;
                }
                break;
            }
            let spec_eligible = *spec_offload_enabled
                && (phase2_layer.is_some()
                    || (layer_idx < layers.len()
                        && matches!(
                            &layers[layer_idx].experts,
                            LayerExpertStorage::Offloaded(_)
                        )));
            if spec_eligible {
                let l0 = layer_idx;
                let l1 = if l0 == layers.len() {
                    l0
                } else {
                    (l0 + (*spec_group_size).max(8)).min(layers.len())
                };
                if l0 == 0
                    && let Some(&first_l) = engram_layers.first()
                    && first_l > l0
                    && first_l < 8
                    && first_l < l1
                    && layers[first_l]
                        .engram_table_index
                        .is_some_and(|idx| idx < 2)
                {
                    *spec_engram_us += prepare_engram_for_layer(
                        layers.as_slice(),
                        scratch,
                        first_l,
                        &engram_layers,
                        &engram_rows_by_table,
                        total_rows,
                        &mut pending_engram_jobs,
                        false,
                        &mut staged_engram_mask,
                    )?;
                }
                let pending_layers: Vec<usize> = pending_engram_jobs
                    .iter()
                    .map(|(layer, _)| *layer)
                    .collect();
                let l1 = spec_group_end_for_pending_engram(l0, l1, &pending_layers);
                let phase2 = phase2_layer.take();
                let mut pre_layer_kv_meta: Vec<Vec<LayerKvMeta>> =
                    Vec::with_capacity(l1 - l0);
                for i in l0..l1 {
                    let mut req_meta = Vec::with_capacity(b);
                    for req in 0..b {
                        req_meta.push(LayerKvMeta::capture(&kv_caches[req][i]));
                    }
                    pre_layer_kv_meta.push(req_meta);
                }
                scratch.spec_miss_layer.as_bytes_mut()[..4]
                    .copy_from_slice(&u32::MAX.to_le_bytes());

                let cb = queue.new_command_buffer()?;
                let mut shared_after: Vec<Vec<SharedMeta>> =
                    Vec::with_capacity(l1 - l0);
                {
                    let mut enc = cb.new_compute_encoder()?;
                    if !embed_encoded {
                        mla_kernels.embed_lookup_bf16(
                            &mut enc,
                            &scratch.token_ids,
                            embed,
                            &scratch.h,
                            total_rows as u32,
                            d as u32,
                            hc_mult as u32,
                            vocab as u32,
                        );
                        enc.memory_barrier_buffers();
                    }
                    if let Some(p) = phase2 {
                        let offload = {
                            let store_ref = store
                                .as_ref()
                                .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                            let io_ref = io_queue
                                .as_ref()
                                .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                            Some(OffloadCtx {
                                device: &*device,
                                store: store_ref,
                                io_queue: io_ref,
                                io_files: &*io_files,
                            })
                        };
                        let mut layer_caches: Vec<&mut LayerKvCache> = kv_caches
                            .iter_mut()
                            .map(|req| &mut req[p])
                            .collect();
                        layers[p].encode_map_experts_to_slots(
                            &mut enc,
                            &*scratch,
                            &*kernels,
                            total_rows,
                            p as u32,
                        )?;
                        let args = BatchLayerForwardArgs {
                            cfg,
                            kernels: &*kernels,
                            mla_kernels: &*mla_kernels,
                            scratch: &mut *scratch,
                            shareds: &mut batch_shareds[..b],
                            caches: &mut layer_caches,
                            device: &*device,
                            start_positions,
                            req_rows: &req_rows,
                            capture_outs: capture_storage.as_deref(),
                            capture_per_target,
                            offload,
                        };
                        layers[p].encode_batch_offloaded_phase2(&mut enc, &args)?;
                        enc.memory_barrier_buffers();
                    }
                    if l0 < l1 {
                        enc.begin_indirect_recording(
                            scratch.spec_indirect_args.clone(),
                            MAX_SPEC_INDIRECT_SLOTS,
                        );
                    }
                    for i in l0..l1 {
                        *spec_engram_us += prepare_engram_for_layer(
                            layers.as_slice(),
                            scratch,
                            i,
                            &engram_layers,
                            &engram_rows_by_table,
                            total_rows,
                            &mut pending_engram_jobs,
                            false,
                            &mut staged_engram_mask,
                        )?;
                        let is_offloaded = matches!(
                            &layers[i].experts,
                            LayerExpertStorage::Offloaded(_)
                        );
                        let offload = if is_offloaded {
                            let store_ref = store.as_ref().ok_or_else(|| {
                                anyhow!("offloaded layer without store")
                            })?;
                            let io_ref = io_queue.as_ref().ok_or_else(|| {
                                anyhow!("offloaded layer without io queue")
                            })?;
                            Some(OffloadCtx {
                                device: &*device,
                                store: store_ref,
                                io_queue: io_ref,
                                io_files: &*io_files,
                            })
                        } else {
                            None
                        };
                        let mut layer_caches: Vec<&mut LayerKvCache> = kv_caches
                            .iter_mut()
                            .map(|req| &mut req[i])
                            .collect();
                        {
                            let mut args = BatchLayerForwardArgs {
                                cfg,
                                kernels: &*kernels,
                                mla_kernels: &*mla_kernels,
                                scratch: &mut *scratch,
                                shareds: &mut batch_shareds[..b],
                                caches: &mut layer_caches,
                                device: &*device,
                                start_positions,
                                req_rows: &req_rows,
                                capture_outs: capture_storage.as_deref(),
                                capture_per_target,
                                offload,
                            };
                            if is_offloaded {
                                layers[i].encode_batch_offloaded_speculative_scratch(
                                    &mut enc,
                                    &mut args,
                                    i as u32,
                                )?;
                            } else {
                                layers[i].encode_batch_resident(&mut enc, &mut args)?;
                            }
                        }
                        let mut req_meta = Vec::with_capacity(b);
                        for state in &batch_shareds[..b] {
                            req_meta.push(SharedMeta::capture(state));
                        }
                        shared_after.push(req_meta);
                    }
                    if l1 == layers.len() {
                        kernels.hc_pre_norm_bf16(
                            &mut enc,
                            &scratch.h,
                            &scratch.pre,
                            final_norm,
                            &scratch.x,
                            None,
                            total_rows as u32,
                            d as u32,
                            false,
                        );
                        enc.memory_barrier_buffers();
                        kernels.head_bf16_fp32(
                            &mut enc,
                            &scratch.x,
                            head,
                            &logits,
                            total_rows as u32,
                            vocab as u32,
                            d as u32,
                        );
                        enc.memory_barrier_buffers();
                        if let Some(filter) = batch_stochastic_filter {
                            encode_sparse_target_extraction(
                                &*kernels,
                                &mut enc,
                                &logits,
                                &*scratch,
                                total_rows,
                                vocab,
                                filter,
                            );
                            batch_sparse_encoded = true;
                        }
                        if greedy_only {
                            kernels.argmax_rows_f32(
                                &mut enc,
                                &logits,
                                &scratch.argmax_out,
                                total_rows as u32,
                                vocab as u32,
                            );
                            enc.memory_barrier_buffers();
                        }
                    }
                    if l0 < l1 {
                        let total_slots =
                            enc.flush_indirect_recording() as u32;
                        debug_assert!(
                            (total_slots as usize) < MAX_SPEC_INDIRECT_SLOTS,
                            "batched speculative indirect slot overflow: {total_slots}"
                        );
                        scratch.spec_indirect_total.as_bytes_mut()[..4]
                            .copy_from_slice(&total_slots.to_le_bytes());
                    }
                    enc.end();
                }
                cb.commit();
                // Overlap the next pending Engram layer's host join/staging
                // with GPU execution of the command buffer just committed.
                if let Some(next_layer) = pending_engram_jobs
                    .iter()
                    .map(|(layer, _)| *layer)
                    .min()
                    && next_layer == l1
                    && next_layer < layers.len()
                    && layers[next_layer]
                        .engram_table_index
                        .is_some_and(|idx| idx < 2)
                {
                    *spec_engram_us += prepare_engram_for_layer(
                        layers.as_slice(),
                        scratch,
                        next_layer,
                        &engram_layers,
                        &engram_rows_by_table,
                        total_rows,
                        &mut pending_engram_jobs,
                        false,
                        &mut staged_engram_mask,
                    )?;
                }
                cb.wait_until_completed()?;

                let miss_bytes = &scratch.spec_miss_layer.as_bytes()[..4];
                let miss_layer = u32::from_le_bytes([
                    miss_bytes[0],
                    miss_bytes[1],
                    miss_bytes[2],
                    miss_bytes[3],
                ]);
                if miss_layer == u32::MAX {
                    for i in l0..l1 {
                        if !matches!(
                            &layers[i].experts,
                            LayerExpertStorage::Offloaded(_)
                        ) {
                            continue;
                        }
                        let r = total_rows * layers[i].topk;
                        spec_routed_experts_into(
                            scratch,
                            i,
                            r,
                            scratch_routed_ids,
                        );
                        dedup_expert_ids_into(
                            scratch_routed_ids,
                            scratch_unique_ids,
                        );
                        if let LayerExpertStorage::Offloaded(pool) =
                            &mut layers[i].experts
                        {
                            scratch_slot_map.clear();
                            scratch_slot_map
                                .resize(scratch_routed_ids.len(), 0);
                            if !pool.try_map_all_resident_hits(
                                scratch_routed_ids,
                                scratch_slot_map,
                            ) {
                                bail!(
                                    "batched speculative fast path expert miss in layer {i}"
                                );
                            }
                            pool.touch_resident(scratch_unique_ids);
                        }
                    }
                    *spec_groups_ok += 1;
                    *spec_miss_streak = 0;
                    *spec_group_size =
                        (*spec_group_size * 2).min(layers.len().max(1));
                    embed_encoded = true;
                    layer_idx = l1;
                    phase2_layer = None;
                    if l1 == layers.len() {
                        break;
                    }
                    continue;
                }

                // Mid-CB abort: keep completed layers `l0..=m`, restore only
                // lightweight CPU metadata for hardware-skipped layers
                // `(m+1)..l1`, and fetch layer `m`'s missing experts.
                let m = miss_layer as usize;
                debug_assert!(m >= l0 && m < l1);
                for i in l0..m {
                    if !matches!(
                        &layers[i].experts,
                        LayerExpertStorage::Offloaded(_)
                    ) {
                        continue;
                    }
                    let r = total_rows * layers[i].topk;
                    spec_routed_experts_into(
                        scratch,
                        i,
                        r,
                        scratch_routed_ids,
                    );
                    dedup_expert_ids_into(
                        scratch_routed_ids,
                        scratch_unique_ids,
                    );
                    if let LayerExpertStorage::Offloaded(pool) =
                        &mut layers[i].experts
                    {
                        pool.touch_resident(scratch_unique_ids);
                    }
                }
                let shared_meta = &shared_after[m - l0];
                for req in 0..b {
                    shared_meta[req].restore(&mut batch_shareds[req]);
                    for i in (m + 1)..l1 {
                        pre_layer_kv_meta[i - l0][req]
                            .restore(&mut kv_caches[req][i]);
                    }
                }
                let offload = {
                    let store_ref = store
                        .as_ref()
                        .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                    let io_ref = io_queue
                        .as_ref()
                        .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                    Some(OffloadCtx {
                        device: &*device,
                        store: store_ref,
                        io_queue: io_ref,
                        io_files: &*io_files,
                    })
                };
                let (misses, io_us) = {
                    let layer = &mut layers[m];
                    let mut args = LayerForwardArgs {
                        cfg,
                        kernels: &*kernels,
                        mla_kernels: &*mla_kernels,
                        scratch: &mut *scratch,
                        shared: &mut batch_shareds[0],
                        cache: &mut kv_caches[0][m],
                        device: &*device,
                        start_pos: start_positions[0],
                        t: total_rows,
                        engram_row_ids: None,
                        capture_out: None,
                        offload,
                    };
                    layer.run_decode_miss_phase2_overlapped(
                        queue,
                        &mut args,
                        decode_probation.as_mut(),
                    )?
                };
                *spec_miss_experts += misses as u64;
                *spec_miss_io_us += io_us;
                if let Some(slot) = layer_decode_misses.get_mut(m) {
                    *slot += misses as u64;
                }
                *last_step_miss_experts += misses as u64;
                *spec_groups_miss += 1;
                shrink_spec_group_size(
                    spec_group_size,
                    spec_miss_streak,
                    layers.len(),
                );
                embed_encoded = true;
                phase2_layer = None;
                layer_idx = m + 1;
                continue;
            }

            let cb = queue.new_command_buffer()?;
            let mut stop_offload: Option<usize> = None;
            {
                let mut enc = cb.new_compute_encoder()?;
                if !embed_encoded {
                    mla_kernels.embed_lookup_bf16(
                        &mut enc,
                        &scratch.token_ids,
                        embed,
                        &scratch.h,
                        total_rows as u32,
                        d as u32,
                        hc_mult as u32,
                        vocab as u32,
                    );
                    enc.memory_barrier_buffers();
                    embed_encoded = true;
                }
                if let Some(i) = phase2_layer.take() {
                    let offload = {
                        let store_ref = store
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                        let io_ref = io_queue
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                        Some(OffloadCtx {
                            device: &*device,
                            store: store_ref,
                            io_queue: io_ref,
                            io_files: &*io_files,
                        })
                    };
                    let mut layer_caches: Vec<&mut LayerKvCache> = kv_caches
                        .iter_mut()
                        .map(|req| &mut req[i])
                        .collect();
                    layers[i].encode_map_experts_to_slots(
                        &mut enc,
                        scratch,
                        kernels,
                        total_rows,
                        i as u32,
                    )?;
                    let args = BatchLayerForwardArgs {
                        cfg,
                        kernels: &*kernels,
                        mla_kernels: &*mla_kernels,
                        scratch: &mut *scratch,
                        shareds: &mut batch_shareds[..b],
                        caches: &mut layer_caches,
                        device: &*device,
                        start_positions,
                        req_rows: &req_rows,
                        capture_outs: capture_storage.as_deref(),
                        capture_per_target,
                        offload,
                    };
                    layers[i].encode_batch_offloaded_phase2(&mut enc, &args)?;
                    enc.memory_barrier_buffers();
                }
                while layer_idx < layers.len() {
                    let i = layer_idx;
                    *spec_engram_us += prepare_engram_for_layer(
                        layers.as_slice(),
                        scratch,
                        i,
                        &engram_layers,
                        &engram_rows_by_table,
                        total_rows,
                        &mut pending_engram_jobs,
                        false,
                        &mut staged_engram_mask,
                    )?;
                    let is_offloaded = matches!(
                        &layers[i].experts,
                        LayerExpertStorage::Offloaded(_)
                    );
                    let offload = if is_offloaded {
                        let store_ref = store
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                        let io_ref = io_queue
                            .as_ref()
                            .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                        Some(OffloadCtx {
                            device: &*device,
                            store: store_ref,
                            io_queue: io_ref,
                            io_files: &*io_files,
                        })
                    } else {
                        None
                    };
                    let mut layer_caches: Vec<&mut LayerKvCache> = kv_caches
                        .iter_mut()
                        .map(|req| &mut req[i])
                        .collect();
                    let mut args = BatchLayerForwardArgs {
                        cfg,
                        kernels: &*kernels,
                        mla_kernels: &*mla_kernels,
                        scratch: &mut *scratch,
                        shareds: &mut batch_shareds[..b],
                        caches: &mut layer_caches,
                        device: &*device,
                        start_positions,
                        req_rows: &req_rows,
                        capture_outs: capture_storage.as_deref(),
                        capture_per_target,
                        offload,
                    };
                    if is_offloaded {
                        layers[i].encode_batch_offloaded_phase1(
                            &mut enc,
                            &mut args,
                        )?;
                        enc.memory_barrier_buffers();
                        stop_offload = Some(i);
                        layer_idx += 1;
                        break;
                    } else {
                        layers[i].encode_batch_resident(&mut enc, &mut args)?;
                        layer_idx += 1;
                    }
                }
                if stop_offload.is_none() && layer_idx >= layers.len() {
                    kernels.hc_pre_norm_bf16(
                        &mut enc,
                        &scratch.h,
                        &scratch.pre,
                        final_norm,
                        &scratch.x,
                        None,
                        total_rows as u32,
                        d as u32,
                        false,
                    );
                    enc.memory_barrier_buffers();
                    kernels.head_bf16_fp32(
                        &mut enc,
                        &scratch.x,
                        head,
                        &logits,
                        total_rows as u32,
                        vocab as u32,
                        d as u32,
                    );
                    enc.memory_barrier_buffers();
                    if let Some(filter) = batch_stochastic_filter {
                        encode_sparse_target_extraction(
                            &*kernels,
                            &mut enc,
                            &logits,
                            &*scratch,
                            total_rows,
                            vocab,
                            filter,
                        );
                        batch_sparse_encoded = true;
                    }
                    if greedy_only {
                        kernels.argmax_rows_f32(
                            &mut enc,
                            &logits,
                            &scratch.argmax_out,
                            total_rows as u32,
                            vocab as u32,
                        );
                        enc.memory_barrier_buffers();
                    }
                }
                enc.end();
            }
            cb.commit();
            cb.wait_until_completed()?;
            if let Some(i) = stop_offload {
                let store_ref = store
                    .as_ref()
                    .ok_or_else(|| anyhow!("offloaded layer without store"))?;
                let io_ref = io_queue
                    .as_ref()
                    .ok_or_else(|| anyhow!("offloaded layer without io queue"))?;
                let offload = OffloadCtx {
                    device: &*device,
                    store: store_ref,
                    io_queue: io_ref,
                    io_files: &*io_files,
                };
                layers[i].resolve_batch_offloaded_routes(
                    total_rows,
                    scratch,
                    Some(&offload),
                )?;
                phase2_layer = Some(i);
            } else {
                break;
            }
        }
        let drain_us =
            drain_pending_engram_jobs(layers.as_slice(), &mut pending_engram_jobs)?;
        *spec_engram_us += drain_us;

        if greedy_only {
            let bytes = scratch.argmax_out.as_bytes();
            for r in 0..total_rows {
                let o = r * 4;
                greedy_tokens.push(u32::from_le_bytes([
                    bytes[o],
                    bytes[o + 1],
                    bytes[o + 2],
                    bytes[o + 3],
                ]));
            }
        }
        let sparse_target_p = if batch_stochastic_filter.is_some()
            && batch_sparse_encoded
        {
            Some(read_scratch_sparse_target_rows(&*scratch, total_rows))
        } else {
            None
        };

        Ok(ForwardOutput {
            logits,
            rows: total_rows,
            vocab_size: vocab,
            greedy_tokens: if greedy_only {
                Some(greedy_tokens)
            } else {
                None
            },
            sparse_target_p,
            dspark_hidden: None,
            dspark_hidden_rows: if capture_storage.is_some() {
                total_rows
            } else {
                0
            },
            dspark_hidden_cols: if capture_storage.is_some() {
                hidden_cols
            } else {
                0
            },
        })
    }

    /// Fused batched decode for `B` independent requests (`1 <= B <= 8`), each
    /// advancing by a single token at its own `start_positions[b]`.
    pub fn forward_decode_batch(
        &mut self,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [&mut [LayerKvCache]],
        engram_histories: &mut [&mut Vec<i64>],
        start_positions: &[usize],
    ) -> Result<ForwardOutput> {
        let slices: Vec<&[u32]> =
            tokens.iter().map(std::slice::from_ref).collect();
        self.forward_ragged_batch(
            queue,
            &slices,
            kv_caches,
            engram_histories,
            start_positions,
            None,
        )
    }

    pub fn text_config(&self) -> &DeepSeekV41TextConfig {
        &self.config.text_config
    }

    /// One-line diagnostic summary of speculative offload grouping counters.
    pub fn debug_profile_summary(&self) -> String {
        format!(
            "spec_groups_ok={} spec_groups_miss={} spec_group_size={} encode_ms={:.1} gpu_wait_ms={:.1} miss_io_ms={:.1} miss_experts={} engram_ms={:.1} prefill_io_ms={:.1} prefill_gpu_ms={:.1} prefill_phase1_ms={:.1}",
            self.spec_groups_ok,
            self.spec_groups_miss,
            self.spec_group_size,
            self.spec_encode_us as f64 / 1000.0,
            self.spec_gpu_wait_us as f64 / 1000.0,
            self.spec_miss_io_us as f64 / 1000.0,
            self.spec_miss_experts,
            self.spec_engram_us as f64 / 1000.0,
            self.prefill_io_us as f64 / 1000.0,
            self.prefill_gpu_us as f64 / 1000.0,
            self.prefill_phase1_us as f64 / 1000.0
        )
    }
}

impl DeepSeekV41Model {
    /// Forward pass with an explicit device handle (preferred when multiple
    /// devices or non-default queues are in use).
    pub fn forward_tokens_with_device(
        &mut self,
        device: &Device,
        queue: &CommandQueue,
        tokens: &[u32],
        kv_caches: &mut [LayerKvCache],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<ForwardOutput> {
        let _ = device;
        self.forward_tokens(queue, tokens, kv_caches, start_pos, capture_dspark)
    }
}

fn detect_max_seq_len(dir: &Path) -> Option<usize> {
    let bytes = std::fs::read(dir.join("config.json")).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let candidates = [
        value
            .get("text_config")
            .and_then(|v| v.get("max_position_embeddings")),
        value.get("max_position_embeddings"),
    ];
    for cand in candidates.into_iter().flatten() {
        if let Some(n) = cand.as_u64() {
            if n > 0 {
                return Some(n as usize);
            }
        }
    }
    None
}

/// Map raw tokenizer IDs through the optional Engram compressed token table.
///
/// When `token_map` is `Some(map)`, each raw token `v` resolves to
/// `map.get(v as usize).copied().unwrap_or(0)`. When `None`, raw IDs are
/// widened to `i64` unchanged.
pub fn map_engram_tokens(tokens: &[u32], token_map: Option<&[i64]>) -> Vec<i64> {
    match token_map {
        Some(map) => tokens
            .iter()
            .map(|&v| map.get(v as usize).copied().unwrap_or(0))
            .collect(),
        None => tokens.iter().map(|&v| v as i64).collect(),
    }
}

/// Compute per-layer Engram row IDs and updated history for a token chunk.
///
/// When `abs_start == 0`, lookback history is initialized to
/// `[-1; max_ngram_size - 1]` so a new sequence never inherits lookback state
/// from an earlier request or turn.
pub fn compute_engram_rows_for_chunk(
    hasher: &EngramHasher,
    token_map: Option<&[i64]>,
    chunk: &[u32],
    engram_history: &[i64],
    abs_start: usize,
    max_ngram_size: usize,
) -> (Vec<Vec<u64>>, Vec<i64>) {
    compute_engram_rows_for_chunk_with_image_mask(
        hasher,
        token_map,
        chunk,
        engram_history,
        abs_start,
        max_ngram_size,
        None,
    )
}

/// Variant of [`compute_engram_rows_for_chunk`] that accepts an optional
/// per-token `image_mask` (true for image placeholder tokens) so multimodal
/// rollback/replay recomputation hashes the exact same N-gram rows as the
/// original forward pass instead of passing `None`.
#[allow(clippy::too_many_arguments)]
pub fn compute_engram_rows_for_chunk_with_image_mask(
    hasher: &EngramHasher,
    token_map: Option<&[i64]>,
    chunk: &[u32],
    engram_history: &[i64],
    abs_start: usize,
    max_ngram_size: usize,
    image_mask: Option<&[bool]>,
) -> (Vec<Vec<u64>>, Vec<i64>) {
    let compressed_ids = map_engram_tokens(chunk, token_map);
    if abs_start == 0 {
        let depth = max_ngram_size.saturating_sub(1);
        let fresh_history = vec![-1i64; depth];
        hasher.hash_tokens(&compressed_ids, Some(&fresh_history), image_mask)
    } else {
        hasher.hash_tokens(&compressed_ids, Some(engram_history), image_mask)
    }
}

/// Compute per-node Engram row IDs for a speculative tree step.
///
/// Every node hashes its exact root-to-node branch path appended to
/// `engram_history`, so each node's rows are bit-identical to independent
/// linear chunk hashing along that branch.
pub fn compute_engram_rows_for_tree(
    hasher: &EngramHasher,
    token_map: Option<&[i64]>,
    tokens: &[u32],
    parents: &[i32],
    engram_history: &[i64],
    start_pos: usize,
    max_ngram_size: usize,
) -> Vec<Vec<u64>> {
    compute_engram_rows_for_tree_with_image_mask(
        hasher,
        token_map,
        tokens,
        parents,
        engram_history,
        start_pos,
        max_ngram_size,
        None,
    )
}

/// Image-mask-aware variant of [`compute_engram_rows_for_tree`]. `image_mask`
/// is indexed by tree node id (decode tokens are normally all text, and prior
/// prompt image positions are already encoded as `-1` in `engram_history`).
#[allow(clippy::too_many_arguments)]
pub fn compute_engram_rows_for_tree_with_image_mask(
    hasher: &EngramHasher,
    token_map: Option<&[i64]>,
    tokens: &[u32],
    parents: &[i32],
    engram_history: &[i64],
    start_pos: usize,
    max_ngram_size: usize,
    image_mask: Option<&[bool]>,
) -> Vec<Vec<u64>> {
    let n_layers = hasher.primes().len();
    let rows_per_token = hasher.rows_per_token();
    let t = tokens.len();
    let mut out: Vec<Vec<u64>> =
        vec![Vec::with_capacity(t * rows_per_token); n_layers];
    if t == 0 {
        return out;
    }
    let depth = max_ngram_size.saturating_sub(1);
    let fresh_history = vec![-1i64; depth];
    let history = if start_pos == 0 {
        fresh_history.as_slice()
    } else {
        engram_history
    };
    for node in 0..t {
        let mut path = Vec::new();
        let mut cur = node as i32;
        while cur >= 0 {
            let idx = cur as usize;
            if idx >= t {
                break;
            }
            path.push(idx);
            cur = parents.get(idx).copied().unwrap_or(-1);
        }
        path.reverse();
        if path.is_empty() {
            continue;
        }
        let raw: Vec<u32> = path.iter().map(|&n| tokens[n]).collect();
        let mut compressed = map_engram_tokens(&raw, token_map);
        if let Some(mask) = image_mask {
            for (k, &node_idx) in path.iter().enumerate() {
                if mask.get(node_idx).copied().unwrap_or(false) {
                    compressed[k] = -1;
                }
            }
        }
        let (rows, _) = hasher.hash_tokens(&compressed, Some(history), None);
        let last = path.len() - 1;
        let start = last * rows_per_token;
        for layer in 0..n_layers {
            if let Some(layer_rows) = rows.get(layer) {
                let end = (start + rows_per_token).min(layer_rows.len());
                if start < end {
                    out[layer].extend_from_slice(&layer_rows[start..end]);
                }
            }
        }
    }
    out
}

fn write_u32_word(buf: &mut Buffer, index: usize, value: u32) {
    let off = index * 4;
    buf.as_bytes_mut()[off..off + 4]
        .copy_from_slice(&value.to_le_bytes());
}

fn write_i32_word(buf: &mut Buffer, index: usize, value: i32) {
    let off = index * 4;
    buf.as_bytes_mut()[off..off + 4]
        .copy_from_slice(&value.to_le_bytes());
}

/// Visible ratio-2 compressed tree-key bitmask for one query node and pending
/// parity: keeps ancestor-or-self nodes whose depth completes a pair
/// (`(pending + depth[j] + 1) % 2 == 0`).
fn tree_comp_visibility_mask(
    ancestor_mask: u32,
    depths: &[u16],
    pending_parity: usize,
) -> u32 {
    let mut mask = 0u32;
    for (j, &depth) in depths.iter().enumerate() {
        if j >= 32 {
            break;
        }
        if (ancestor_mask & (1u32 << j)) != 0
            && (pending_parity + depth as usize + 1) % 2 == 0
        {
            mask |= 1u32 << j;
        }
    }
    mask
}

/// Stage host-side tree attention metadata into scratch buffers.
fn stage_tree_verify_metadata(
    scratch: &mut LayerScratch,
    tree: &TreeVerifyInput<'_>,
    start_pos: usize,
) -> Result<()> {
    let t = tree.tokens.len();
    let mask_limit = if t >= 32 { u32::MAX } else { (1u32 << t) - 1 };
    scratch.tree_mask.as_bytes_mut().fill(0);
    scratch.tree_pos.as_bytes_mut().fill(0);
    scratch.tree_comp_mask[0].as_bytes_mut().fill(0);
    scratch.tree_comp_mask[1].as_bytes_mut().fill(0);
    for buf in &mut scratch.tree_mask_nodes {
        buf.as_bytes_mut().fill(0);
    }
    for q in 0..t {
        let pos = start_pos
            .checked_add(tree.depths[q] as usize)
            .ok_or_else(|| anyhow!("tree node {q} position overflow"))?;
        let pos_i32 = i32::try_from(pos)
            .map_err(|_| anyhow!("tree node {q} position exceeds i32"))?;
        let mask = tree.tree_mask[q] & mask_limit;
        write_u32_word(&mut scratch.tree_mask, q, mask);
        write_i32_word(&mut scratch.tree_pos, q, pos_i32);
        write_u32_word(&mut scratch.tree_mask_nodes[q], 0, mask);
    }
    for parity in 0..2usize {
        for q in 0..t {
            let mask = tree_comp_visibility_mask(
                tree.tree_mask[q],
                tree.depths,
                parity,
            );
            write_u32_word(&mut scratch.tree_comp_mask[parity], q, mask);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_membership_uses_stack_bitmap_and_overflow_fallback() {
        let small = ExpertMembership::new(&[0, 7, 511]);
        assert!(small.overflow.is_none());
        assert!(small.contains(0));
        assert!(small.contains(7));
        assert!(small.contains(511));
        assert!(!small.contains(1));
        assert!(!small.contains(512));

        let mixed = ExpertMembership::new(&[3, 512, 600, 512]);
        assert!(mixed.overflow.is_some());
        assert!(mixed.contains(3));
        assert!(mixed.contains(512));
        assert!(mixed.contains(600));
        assert!(!mixed.contains(4));
        assert!(!mixed.contains(511));
        assert!(!mixed.contains(513));

        let empty = ExpertMembership::new(&[]);
        assert!(empty.overflow.is_none());
        assert!(!empty.contains(0));
    }

    #[test]
    fn plan_commit_rope_comp_fills_only_needed_compressed_tables() {
        // Ratio-1 KV source: one compressed row per committed row; the
        // ratio>1 table stays empty and is skipped.
        let (r1, comp) = plan_commit_rope_comp(
            [(true, 1usize, 10usize, 0usize), (false, 0, 0, 0)],
            3,
        );
        assert_eq!(r1, vec![10, 11, 12]);
        assert!(comp.is_empty());

        // Ratio-2 KV source with pending=1 and m=3 -> 4/2 = 2 new rows.
        let (r1, comp) = plan_commit_rope_comp([(true, 2, 5, 1)], 3);
        assert!(r1.is_empty());
        assert_eq!(comp, vec![10, 12]);

        // Ratio-2 with pending=0 and m=1 produces no new compressed row, so
        // both compressed tables are skipped entirely.
        let (r1, comp) = plan_commit_rope_comp([(true, 2, 5, 0)], 1);
        assert!(r1.is_empty());
        assert!(comp.is_empty());

        // Non-KV-source layers are ignored; duplicate keys dedup; ratio-1 and
        // ratio>1 positions are planned independently.
        let (r1, comp) = plan_commit_rope_comp(
            [
                (false, 1, 99, 0),
                (true, 1, 4, 0),
                (true, 1, 4, 0),
                (true, 2, 2, 1),
            ],
            2,
        );
        assert_eq!(r1, vec![4, 5]);
        assert_eq!(comp, vec![4]);
    }

    #[test]
    fn resolve_prefill_max_rows_defaults_and_clamps() {
        // Small synthetic configs keep scratch sized to the tiny sequence length.
        assert_eq!(resolve_prefill_max_rows(128, 32, None), 128);
        assert_eq!(resolve_prefill_max_rows(128, 64, None), 128);
        assert_eq!(resolve_prefill_max_rows(32, 64, None), 64);
        assert_eq!(resolve_prefill_max_rows(128, 2048, None), 2048);

        // Real 32K/65K contexts use 4096-row prefill chunks.
        assert_eq!(resolve_prefill_max_rows(128, 32_768, None), 4096);
        assert_eq!(resolve_prefill_max_rows(128, 65_536, None), 4096);
        assert_eq!(resolve_prefill_max_rows(4096, 65_536, None), 4096);

        // Env override clamps to [window, max(8192, window)].
        assert_eq!(resolve_prefill_max_rows(128, 65_536, Some(0)), 128);
        assert_eq!(resolve_prefill_max_rows(128, 65_536, Some(1)), 128);
        assert_eq!(resolve_prefill_max_rows(128, 65_536, Some(512)), 512);
        assert_eq!(resolve_prefill_max_rows(128, 65_536, Some(4096)), 4096);
        assert_eq!(resolve_prefill_max_rows(128, 65_536, Some(8192)), 8192);
        assert_eq!(resolve_prefill_max_rows(128, 65_536, Some(9999)), 8192);
        assert_eq!(resolve_prefill_max_rows(8192, 65_536, Some(1024)), 8192);
        assert_eq!(resolve_prefill_max_rows(8192, 65_536, Some(9000)), 8192);
    }

    #[test]
    fn resolve_prefill_bank_slots_auto_sizes_for_ced_and_respects_env() {
        // Default (no env override): default 96 capped by max_non_res.
        assert_eq!(resolve_prefill_bank_slots(192, 0, None, false), 96);
        assert_eq!(resolve_prefill_bank_slots(48, 0, None, false), 48);
        assert_eq!(resolve_prefill_bank_slots(0, 0, None, false), 0);

        // Real learned per-layer capacities (encoder cap 323/339 -> 61/45 cold,
        // decoder cap 192 -> 192 cold): the CED auto floor of 128 slots covers
        // decoder-tail cold-expert waves in one prefetched batch.
        assert_eq!(resolve_prefill_bank_slots(192, 61, None, true), 128);

        // Lower-residency encoder layers raise the default up to
        // max_enc_non_res, capped at 192 and at max_non_res.
        assert_eq!(resolve_prefill_bank_slots(384, 128, None, true), 128);
        assert_eq!(resolve_prefill_bank_slots(384, 192, None, true), 192);
        assert_eq!(resolve_prefill_bank_slots(384, 256, None, true), 192);
        assert_eq!(resolve_prefill_bank_slots(64, 64, None, true), 64);
        // Without CED the auto floor is not applied.
        assert_eq!(resolve_prefill_bank_slots(384, 128, None, false), 96);

        // Explicit env overrides win (clamped to [8, 256]), even when lower
        // than the default or the CED auto-size floor, and remain capped by
        // max_non_res.
        assert_eq!(resolve_prefill_bank_slots(192, 61, Some(48), true), 48);
        assert_eq!(resolve_prefill_bank_slots(192, 61, Some(32), false), 32);
        assert_eq!(resolve_prefill_bank_slots(192, 61, Some(1), true), 8);
        assert_eq!(resolve_prefill_bank_slots(400, 300, Some(512), true), 256);
        assert_eq!(resolve_prefill_bank_slots(100, 61, Some(256), true), 100);
        assert_eq!(resolve_prefill_bank_slots(4, 4, Some(96), true), 4);
    }

    #[test]
    fn prefill_blind_prefetch_threshold_parses_and_gates_small_t() {
        // Default threshold is 2048; unset/empty/invalid input falls back to it.
        assert_eq!(parse_prefill_blind_prefetch_min_t(None), 2048);
        assert_eq!(parse_prefill_blind_prefetch_min_t(Some("")), 2048);
        assert_eq!(parse_prefill_blind_prefetch_min_t(Some("   ")), 2048);
        assert_eq!(parse_prefill_blind_prefetch_min_t(Some("bogus")), 2048);
        assert_eq!(parse_prefill_blind_prefetch_min_t(Some("-1")), 2048);

        // Explicit overrides: 0 restores always-prefetch, usize::MAX disables.
        assert_eq!(parse_prefill_blind_prefetch_min_t(Some("0")), 0);
        assert_eq!(parse_prefill_blind_prefetch_min_t(Some(" 512 ")), 512);
        assert_eq!(parse_prefill_blind_prefetch_min_t(Some(" 2048 ")), 2048);
        assert_eq!(parse_prefill_blind_prefetch_min_t(Some("2592")), 2592);
        let max_t = usize::MAX.to_string();
        assert_eq!(
            parse_prefill_blind_prefetch_min_t(Some(max_t.as_str())),
            usize::MAX
        );

        let default_min = parse_prefill_blind_prefetch_min_t(None);
        assert!(!should_blind_prefetch_next_layer(128, default_min));
        assert!(!should_blind_prefetch_next_layer(255, default_min));
        assert!(!should_blind_prefetch_next_layer(256, default_min));
        assert!(!should_blind_prefetch_next_layer(477, default_min));
        assert!(!should_blind_prefetch_next_layer(511, default_min));
        assert!(!should_blind_prefetch_next_layer(512, default_min));
        assert!(!should_blind_prefetch_next_layer(560, default_min));
        assert!(!should_blind_prefetch_next_layer(924, default_min));
        assert!(!should_blind_prefetch_next_layer(1536, default_min));
        assert!(should_blind_prefetch_next_layer(2048, default_min));
        assert!(should_blind_prefetch_next_layer(2592, default_min));
        assert!(should_blind_prefetch_next_layer(4096, default_min));

        // Transition from a 2592-token encoder layer to the 128-token decoder
        // tail must disable blind prefetch for the first decoder layer.
        let encoder_t = 2592usize;
        let tail = 128usize;
        assert!(should_blind_prefetch_next_layer(encoder_t, default_min));
        assert!(!should_blind_prefetch_next_layer(tail, default_min));

        // `0` restores always-prefetch; `usize::MAX` disables it.
        assert!(should_blind_prefetch_next_layer(1, 0));
        assert!(should_blind_prefetch_next_layer(usize::MAX, 0));
        assert!(!should_blind_prefetch_next_layer(2592, usize::MAX));
        assert!(should_blind_prefetch_next_layer(usize::MAX, usize::MAX));

        // Custom thresholds gate at the exact boundary.
        assert!(!should_blind_prefetch_next_layer(128, 1024));
        assert!(should_blind_prefetch_next_layer(1024, 1024));

        // Small incremental prefill UBC mode is opt-in (`BF_PREFILL_SMALL_UBC=1`)
        // and applies only to t <= 1024.
        assert!(!parse_prefill_small_ubc_enabled(None));
        assert!(parse_prefill_small_ubc_enabled(Some("1")));
        assert!(!parse_prefill_small_ubc_enabled(Some("0")));
        assert!(!parse_prefill_small_ubc_enabled(Some(" 0 ")));
        assert!(prefill_bank_load_use_ubc(39, 933, true));
        assert!(prefill_bank_load_use_ubc(39, 1024, true));
        assert_eq!(
            prefill_bank_load_use_ubc(39, 1025, true),
            bf_offload::prefill_staging::prefill_layer_uses_ubc(39)
        );
        assert_eq!(
            prefill_bank_load_use_ubc(39, 933, false),
            bf_offload::prefill_staging::prefill_layer_uses_ubc(39)
        );
    }

    #[test]
    fn prefill_layer_effective_t_handles_encoder_to_decoder_transition() {
        let ced_mid = 20usize;
        let t = 2592usize;
        let tail = 128usize;

        // Encoder layer before mid runs the full chunk even in TailOnly mode.
        assert_eq!(
            prefill_layer_effective_t(
                PrefillCedMode::TailOnly,
                false,
                19,
                ced_mid,
                t,
                tail,
            ),
            2592
        );
        // The first decoder layer at/after mid runs only the retained tail,
        // even before `decoder_phase` flips (so the encoder's final layer does
        // not blindly prefetch its 93 cold experts).
        assert_eq!(
            prefill_layer_effective_t(
                PrefillCedMode::TailOnly,
                false,
                20,
                ced_mid,
                t,
                tail,
            ),
            128
        );
        assert_eq!(
            prefill_layer_effective_t(
                PrefillCedMode::TailOnly,
                true,
                21,
                ced_mid,
                t,
                tail,
            ),
            128
        );
        // Non-TailOnly modes always process the full chunk.
        assert_eq!(
            prefill_layer_effective_t(
                PrefillCedMode::Off,
                true,
                21,
                ced_mid,
                t,
                tail,
            ),
            2592
        );
        assert_eq!(
            prefill_layer_effective_t(
                PrefillCedMode::SkipDecoder,
                false,
                20,
                ced_mid,
                t,
                tail,
            ),
            2592
        );
    }

    #[test]
    fn can_use_ced_checks_architecture_constraints() {
        let old_ced = std::env::var_os("BF_CED_PREFILL");
        // SAFETY: only this test mutates `BF_CED_PREFILL` in the bf-models
        // test binary and restores it before returning.
        unsafe {
            std::env::remove_var("BF_CED_PREFILL");
        }
        let mut cfg = DeepSeekV41TextConfig::default();
        cfg.num_hidden_layers = 40;
        cfg.sliding_window = 128;
        cfg.kv_source_layer_ids = vec![2, 8, 14, 20];
        cfg.engram_layer_ids = vec![1, 14];
        cfg.dspark_target_layer_ids = vec![37, 38, 39];
        assert!(can_use_ced(&cfg));

        // KV source above mid.
        let mut bad_kv = cfg.clone();
        bad_kv.kv_source_layer_ids.push(24);
        assert!(!can_use_ced(&bad_kv));

        // Engram at or above mid.
        let mut bad_engram = cfg.clone();
        bad_engram.engram_layer_ids = vec![1, 20];
        assert!(!can_use_ced(&bad_engram));

        // DSpark target at or below mid.
        let mut bad_dspark = cfg.clone();
        bad_dspark.dspark_target_layer_ids = vec![20, 37, 38, 39];
        assert!(!can_use_ced(&bad_dspark));

        // Odd or too-few layers, and zero sliding window.
        let mut odd = cfg.clone();
        odd.num_hidden_layers = 39;
        assert!(!can_use_ced(&odd));
        let mut tiny = cfg.clone();
        tiny.num_hidden_layers = 2;
        assert!(!can_use_ced(&tiny));
        let mut no_window = cfg.clone();
        no_window.sliding_window = 0;
        assert!(!can_use_ced(&no_window));

        // Env kill-switch disables CED.
        unsafe {
            std::env::set_var("BF_CED_PREFILL", "0");
        }
        assert!(!can_use_ced(&cfg));
        match old_ced {
            Some(v) => unsafe {
                std::env::set_var("BF_CED_PREFILL", v);
            },
            None => unsafe {
                std::env::remove_var("BF_CED_PREFILL");
            },
        }
    }

    #[test]
    fn map_engram_tokens_applies_table_fallback_and_passthrough() {
        let token_map = vec![0i64, 1, 2, 10, 10, 42];
        let raw = vec![0u32, 3, 4, 5, 99];

        // Mapped IDs collapse equivalent tokens (3 & 4 -> 10) and clamp OOB (99 -> 0).
        let mapped = map_engram_tokens(&raw, Some(&token_map));
        assert_eq!(mapped, vec![0, 10, 10, 42, 0]);

        // Without a token map, raw IDs pass through widened to i64.
        let unmapped = map_engram_tokens(&raw, None);
        assert_eq!(unmapped, vec![0, 3, 4, 5, 99]);
    }

    #[test]
    fn engram_chunk_hashing_forwards_multimodal_image_mask() {
        let hasher = EngramHasher::deepseek_v41();
        let max_ngram_size = 4usize;
        let chunk = [10u32, 11, 12, 13];
        let mask = [false, true, false, false];

        let (masked_rows, masked_hist) = compute_engram_rows_for_chunk_with_image_mask(
            &hasher,
            None,
            &chunk,
            &[],
            0,
            max_ngram_size,
            Some(&mask),
        );
        let (plain_rows, plain_hist) = compute_engram_rows_for_chunk(
            &hasher,
            None,
            &chunk,
            &[],
            0,
            max_ngram_size,
        );
        assert_ne!(masked_rows, plain_rows);
        assert_ne!(masked_hist, plain_hist);

        let compressed = map_engram_tokens(&chunk, None);
        let fresh = vec![-1i64; max_ngram_size - 1];
        let (want_rows, want_hist) =
            hasher.hash_tokens(&compressed, Some(&fresh), Some(&mask));
        assert_eq!(masked_rows, want_rows);
        assert_eq!(masked_hist, want_hist);
    }

    #[test]
    fn ced_hidden_copy_span_avoids_uninitialized_small_final_chunk_rows() {
        let total = 8192 + 64;
        let window = 128;
        // Previous TailOnly chunk wrote [8064, 8192); only its last 64 rows
        // belong to the retained 128-row window starting at 8128.
        assert_eq!(
            ced_hidden_copy_span(
                true,
                PrefillCedMode::TailOnly,
                PrefillCedMode::TailOnly,
                4096,
                4096,
                128,
                total,
                window,
            ),
            Some((8128, 0, 64))
        );
        // Final small chunk flips to Off and writes its own 64 rows at the
        // end of hidden_out, never touching uninitialized earlier rows.
        assert_eq!(
            ced_hidden_copy_span(
                true,
                PrefillCedMode::TailOnly,
                PrefillCedMode::Off,
                8192,
                64,
                64,
                total,
                window,
            ),
            Some((8192, 64, 64))
        );
        // SkipDecoder chunks skip the target layers entirely.
        assert_eq!(
            ced_hidden_copy_span(
                true,
                PrefillCedMode::TailOnly,
                PrefillCedMode::SkipDecoder,
                0,
                4096,
                4096,
                total,
                window,
            ),
            None
        );
        // A TailOnly chunk ending before the retained window copies nothing.
        assert_eq!(
            ced_hidden_copy_span(
                true,
                PrefillCedMode::TailOnly,
                PrefillCedMode::TailOnly,
                0,
                4096,
                128,
                16_384,
                window,
            ),
            None
        );
    }

    #[test]
    fn engram_chunk_hashing_uses_compressed_ids_and_isolates_request_histories() {
        let hasher = EngramHasher::deepseek_v41();
        let max_ngram_size = 4usize;
        // Raw tokens 100 and 101 both compress to 7; raw tokens 200 and 201 to 13 and 19.
        let mut token_map: Vec<i64> = (0..256).map(|i| i as i64).collect();
        token_map[100] = 7;
        token_map[101] = 7;
        token_map[200] = 13;
        token_map[201] = 19;

        // Equivalent raw tokens (100 vs 101) must hash to identical Engram rows.
        let (rows_a0, hist_a0) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[100, 200],
            &[],
            0,
            max_ngram_size,
        );
        let (rows_equiv, hist_equiv) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[101, 200],
            &[],
            0,
            max_ngram_size,
        );
        assert_eq!(rows_a0, rows_equiv);
        assert_eq!(hist_a0, hist_equiv);
        assert_eq!(hist_a0, vec![-1, 7, 13]);

        // Must differ from hashing raw unmapped IDs directly.
        let (rows_raw, _) = compute_engram_rows_for_chunk(
            &hasher,
            None,
            &[100, 200],
            &[],
            0,
            max_ngram_size,
        );
        assert_ne!(rows_a0, rows_raw);

        // Standalone reference run for request A (prefill [100, 200], then decode [201], [50]).
        let mut ref_a_hist = vec![-1i64; 3];
        let (ref_a_p, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[100, 200],
            &ref_a_hist,
            0,
            max_ngram_size,
        );
        ref_a_hist = next;
        let (ref_a_d1, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[201],
            &ref_a_hist,
            2,
            max_ngram_size,
        );
        ref_a_hist = next;
        let (ref_a_d2, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[50],
            &ref_a_hist,
            3,
            max_ngram_size,
        );
        ref_a_hist = next;

        // Standalone reference run for request B (prefill [5, 6, 7], then decode [8]).
        let mut ref_b_hist = vec![-1i64; 3];
        let (ref_b_p, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[5, 6, 7],
            &ref_b_hist,
            0,
            max_ngram_size,
        );
        ref_b_hist = next;
        let (ref_b_d1, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[8],
            &ref_b_hist,
            3,
            max_ngram_size,
        );
        ref_b_hist = next;

        // Interleaved execution of request A and request B using separate per-request histories.
        // Start with dirty initial histories to verify abs_start == 0 resets lookback cleanly.
        let mut req_a_hist = vec![999i64, 888, 777];
        let mut req_b_hist = vec![555i64, 444, 333];

        let (a_p, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[100, 200],
            &req_a_hist,
            0,
            max_ngram_size,
        );
        req_a_hist = next;

        let (b_p, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[5, 6, 7],
            &req_b_hist,
            0,
            max_ngram_size,
        );
        req_b_hist = next;

        let (a_d1, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[201],
            &req_a_hist,
            2,
            max_ngram_size,
        );
        req_a_hist = next;

        let (b_d1, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[8],
            &req_b_hist,
            3,
            max_ngram_size,
        );
        req_b_hist = next;

        let (a_d2, next) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&token_map),
            &[50],
            &req_a_hist,
            3,
            max_ngram_size,
        );
        req_a_hist = next;

        assert_eq!(a_p, ref_a_p);
        assert_eq!(a_d1, ref_a_d1);
        assert_eq!(a_d2, ref_a_d2);
        assert_eq!(req_a_hist, ref_a_hist);
        assert_eq!(req_a_hist, vec![13, 19, 50]);

        assert_eq!(b_p, ref_b_p);
        assert_eq!(b_d1, ref_b_d1);
        assert_eq!(req_b_hist, ref_b_hist);
        assert_eq!(req_b_hist, vec![6, 7, 8]);
    }

    fn simulate_local_kv_update(
        buf: &mut [u8],
        old_local_len: usize,
        t: usize,
        window: usize,
        row_bytes: usize,
    ) {
        let keep = (old_local_len + t).min(window);
        let src_row = old_local_len + t - keep;
        let mut local_work =
            Vec::with_capacity((old_local_len + t) * row_bytes);
        local_work
            .extend_from_slice(&buf[..old_local_len * row_bytes]);
        for r in 0..t {
            let v = 0x80u8.wrapping_add(r as u8);
            local_work.extend(std::iter::repeat_n(v, row_bytes));
        }
        let src_off = src_row * row_bytes;
        buf[..keep * row_bytes].copy_from_slice(
            &local_work[src_off..src_off + keep * row_bytes],
        );
    }

    #[test]
    fn local_kv_front_snapshot_restores_all_eviction_cases() {
        let row_bytes = 8usize;
        // (old_local_len, t, window, expected_src_row)
        let cases = [
            (4usize, 2usize, 8usize, 0usize),
            (5, 4, 8, 1),
            (6, 5, 6, 5),
            (3, 4, 4, 3), // src_row == old_local_len
            (2, 6, 4, 4), // src_row > old_local_len
        ];
        for (old_local_len, t, window, expected_src_row) in cases {
            let src_row = local_kv_src_row(old_local_len, t, window);
            assert_eq!(
                src_row, expected_src_row,
                "src_row for old_len={old_local_len} t={t} window={window}"
            );
            let mut buf = vec![0u8; window * row_bytes];
            for r in 0..old_local_len {
                for c in 0..row_bytes {
                    buf[r * row_bytes + c] =
                        (r * 31 + c + 1) as u8;
                }
            }
            let original_front =
                buf[..old_local_len * row_bytes].to_vec();
            let snap = snapshot_local_kv_front(
                &buf,
                old_local_len,
                src_row,
                row_bytes,
            );
            assert_eq!(
                snap.front_rows.len(),
                src_row.min(old_local_len) * row_bytes
            );

            simulate_local_kv_update(
                &mut buf,
                old_local_len,
                t,
                window,
                row_bytes,
            );
            restore_local_kv_front(&mut buf, &snap);
            assert_eq!(
                &buf[..old_local_len * row_bytes],
                original_front.as_slice(),
                "restore failed for src_row={src_row} old_len={old_local_len}"
            );
        }
    }

    #[test]
    fn tree_local_window_plan_matches_reference_updates() {
        let row_bytes = 8usize;
        let window = 6usize;
        let path_cases: Vec<Vec<usize>> = vec![
            (0..4).collect(),
            vec![0, 3, 2, 1],
            vec![0, 2],
        ];
        let staged: Vec<u8> = (0..VERIFY_RAW_MAX_ROWS * row_bytes)
            .map(|i| (i as u8).wrapping_mul(7).wrapping_add(3))
            .collect();
        for old_local_len in 0..=window {
            let mut old_kv = vec![0u8; window * row_bytes];
            for r in 0..old_local_len {
                for c in 0..row_bytes {
                    old_kv[r * row_bytes + c] =
                        (r * 31 + c + 1) as u8;
                }
            }
            for raw_path in &path_cases {
                for m in 1..=raw_path.len() {
                    let path = &raw_path[..m];
                    if path[0] != 0 {
                        continue;
                    }
                    let plan =
                        plan_tree_local_window(old_local_len, m, window);
                    let mut concat = Vec::new();
                    concat.extend_from_slice(
                        &old_kv[..old_local_len * row_bytes],
                    );
                    for &node in path {
                        concat.extend_from_slice(
                            &staged[node * row_bytes..(node + 1) * row_bytes],
                        );
                    }
                    let src_row = old_local_len + m - plan.keep;
                    let expected = concat
                        [src_row * row_bytes..(src_row + plan.keep) * row_bytes]
                        .to_vec();
                    let mut out = old_kv.clone();
                    if plan.direct {
                        let dst_row = plan.old_keep;
                        for j in 0..plan.win_keep {
                            let src_node = path[plan.win_start + j];
                            out[(dst_row + j) * row_bytes
                                ..(dst_row + j + 1) * row_bytes]
                                .copy_from_slice(
                                    &staged[src_node * row_bytes
                                        ..(src_node + 1) * row_bytes],
                                );
                        }
                    } else {
                        let mut slab = vec![0u8; window * row_bytes];
                        let src_off = plan.src_row * row_bytes;
                        slab[..plan.old_keep * row_bytes].copy_from_slice(
                            &out[src_off
                                ..src_off + plan.old_keep * row_bytes],
                        );
                        for j in 0..plan.win_keep {
                            let src_node = path[plan.win_start + j];
                            let dst_off = (plan.old_keep + j) * row_bytes;
                            slab[dst_off..dst_off + row_bytes]
                                .copy_from_slice(
                                    &staged[src_node * row_bytes
                                        ..(src_node + 1) * row_bytes],
                                );
                        }
                        out[..plan.keep * row_bytes].copy_from_slice(
                            &slab[..plan.keep * row_bytes],
                        );
                    }
                    assert_eq!(
                        &out[..plan.keep * row_bytes],
                        expected.as_slice(),
                        "old={old_local_len} m={m} path={path:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn spec_miss_retry_rollback_is_bit_identical_to_exact() {
        const T: usize = 2;
        const HC: usize = 4;
        const D: usize = 8;
        const WINDOW: usize = 6;
        const ROW_BYTES: usize = D * 2;
        const TOPK: usize = 2;
        const LAYERS: usize = 6;
        const MISS_LAYER: usize = 4;

        #[derive(Clone, Debug, PartialEq, Eq)]
        struct LayerState {
            offset: usize,
            local_len: usize,
            comp_len: usize,
            pending_len: usize,
            verify_raw_len: usize,
            local_kv: Vec<u8>,
            pending_kv: Vec<u8>,
            pending_gate: Vec<u8>,
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        struct State {
            h: Vec<u8>,
            pre: Vec<u8>,
            idx: Vec<u8>,
            layers: Vec<LayerState>,
        }

        fn fill_bytes(seed: u32, len: usize) -> Vec<u8> {
            let mut x = seed;
            (0..len)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    (x >> 24) as u8
                })
                .collect()
        }

        fn layer_step(state: &mut State, layer: usize) {
            for (i, b) in state.h.iter_mut().enumerate() {
                *b = b
                    .wrapping_add((layer as u8).wrapping_mul(13).wrapping_add(i as u8))
                    .rotate_left(1);
            }
            for (i, b) in state.pre.iter_mut().enumerate() {
                *b ^= ((layer * 7 + i) as u8).wrapping_mul(3);
            }
            for (i, b) in state.idx.iter_mut().enumerate() {
                *b = b.wrapping_add(((layer * 11 + i) & 0xFF) as u8);
            }
            let l = &mut state.layers[layer];
            let old_local_len = l.local_len.min(WINDOW);
            let keep = (old_local_len + T).min(WINDOW);
            let src_row = old_local_len + T - keep;
            let new_rows = fill_bytes(
                (layer as u32 + 1) * 1009,
                T * ROW_BYTES,
            );
            // Mirror the model's sliding-window update.
            let mut work = vec![0u8; (old_local_len + T) * ROW_BYTES];
            let used = old_local_len * ROW_BYTES;
            work[..used].copy_from_slice(&l.local_kv[..used]);
            work[used..used + T * ROW_BYTES].copy_from_slice(&new_rows);
            let start = src_row * ROW_BYTES;
            l.local_kv[..keep * ROW_BYTES]
                .copy_from_slice(&work[start..start + keep * ROW_BYTES]);
            l.offset += T;
            l.local_len = l.offset.min(WINDOW);
            l.comp_len += T;
            l.pending_len = (l.pending_len + T) % 2;
            l.verify_raw_len = T;
            let p = fill_bytes((layer as u32 + 1) * 2017, ROW_BYTES);
            l.pending_kv.copy_from_slice(&p);
            l.pending_gate.copy_from_slice(&fill_bytes(
                (layer as u32 + 1) * 3019,
                ROW_BYTES,
            ));
        }

        fn logits_hash(state: &State) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&state.h);
            out.extend_from_slice(&state.pre);
            out.extend_from_slice(&state.idx);
            for l in &state.layers {
                out.extend_from_slice(&l.local_kv);
                out.extend_from_slice(&l.pending_kv);
                out.extend_from_slice(&l.pending_gate);
                out.extend_from_slice(&l.offset.to_le_bytes());
                out.extend_from_slice(&l.local_len.to_le_bytes());
                out.extend_from_slice(&l.comp_len.to_le_bytes());
                out.extend_from_slice(&l.pending_len.to_le_bytes());
                out.extend_from_slice(&l.verify_raw_len.to_le_bytes());
            }
            out
        }

        let initial = State {
            h: fill_bytes(11, T * HC * D * 2),
            pre: fill_bytes(12, T * HC * 4),
            idx: fill_bytes(13, T * TOPK * 4),
            layers: (0..LAYERS)
                .map(|layer| {
                    let old_local_len = 5usize;
                    let mut local_kv =
                        fill_bytes(20 + layer as u32, WINDOW * ROW_BYTES);
                    // Rows past local_len are intentionally stale/undefined.
                    let _ = &mut local_kv;
                    LayerState {
                        offset: 5,
                        local_len: old_local_len,
                        comp_len: 2,
                        pending_len: 1,
                        verify_raw_len: 0,
                        local_kv,
                        pending_kv: fill_bytes(40 + layer as u32, ROW_BYTES),
                        pending_gate: fill_bytes(60 + layer as u32, ROW_BYTES),
                    }
                })
                .collect(),
        };

        // Exact execution over the full layer stack.
        let mut exact = initial.clone();
        for layer in 0..LAYERS {
            layer_step(&mut exact, layer);
        }

        // Speculative attempt snapshots, runs all layers, misses at
        // MISS_LAYER, rolls back bit-exactly, and retries from l0 = 0.
        let mut spec = initial.clone();
        let h_save = spec.h.clone();
        let pre_save = spec.pre.clone();
        let idx_save = spec.idx.clone();
        let layer_snaps: Vec<(LayerState, LocalKvFrontSnapshot)> = spec
            .layers
            .iter()
            .map(|l| {
                let old_local_len = l.local_len.min(WINDOW);
                let src_row = local_kv_src_row(old_local_len, T, WINDOW);
                let snap = snapshot_local_kv_front(
                    &l.local_kv,
                    old_local_len,
                    src_row,
                    ROW_BYTES,
                );
                (l.clone(), snap)
            })
            .collect();
        for layer in 0..LAYERS {
            layer_step(&mut spec, layer);
        }
        // The speculative pass mutated the state up through the missing layer.
        assert_ne!(spec.layers[MISS_LAYER], initial.layers[MISS_LAYER]);
        // Rollback exactly as the model does on a speculative miss.
        spec.h = h_save;
        spec.pre = pre_save;
        spec.idx = idx_save;
        for (layer, (snap, front)) in
            spec.layers.iter_mut().zip(layer_snaps.iter())
        {
            // Production keeps the mutated GPU buffer and splices the old
            // front rows back in; mirror that here.
            let mutated_local_kv = std::mem::take(&mut layer.local_kv);
            *layer = snap.clone();
            layer.local_kv = mutated_local_kv;
            restore_local_kv_front(&mut layer.local_kv, front);
        }
        // Retry the group (in this simulation all layers are re-run).
        for layer in 0..LAYERS {
            layer_step(&mut spec, layer);
        }

        assert_eq!(logits_hash(&spec), logits_hash(&exact));
        assert_eq!(spec, exact);
    }

    #[test]
    fn spec_group_size_shrinks_smoothly_with_cold_streak_floor() {
        // Sustained cold misses decay smoothly down to the indirect-mode floor
        // of 8 layers.
        let mut group = 40usize;
        let mut streak = 0u32;
        for expected in [20usize, 10, 8, 8, 8, 8] {
            shrink_spec_group_size(&mut group, &mut streak, 40);
            assert_eq!(group, expected);
        }

        // Small models with fewer than 8 layers keep their full layer count.
        let mut small = 4usize;
        let mut small_streak = 0u32;
        for _ in 0..4 {
            shrink_spec_group_size(&mut small, &mut small_streak, 4);
            assert_eq!(small, 4);
        }
    }

    #[test]
    fn cap_spec_group_for_pending_engram_overlaps_cold_l14() {
        // Warm cache: no pending Engram jobs keeps the full speculative group
        // in one command buffer.
        assert_eq!(cap_spec_group_for_pending_engram(0, 40, &[]), 40);

        // Cold L14: split the CB at Layer 14 so Layers 0..13 execute on the
        // GPU while L14's rows stream from NVMe in the background.
        let pending_l14 = [14usize];
        assert_eq!(
            cap_spec_group_for_pending_engram(0, 40, &pending_l14),
            14
        );

        // Cold L1: Layer 0 is too short to justify a CB split, so L1 is
        // joined inline and the full group is kept (L14 still overlapped).
        let pending_l1 = [1usize];
        assert_eq!(
            cap_spec_group_for_pending_engram(0, 40, &pending_l1),
            40
        );

        // Both cold: split at L14, not at L1.
        let pending_both = [1usize, 14usize];
        assert_eq!(
            cap_spec_group_for_pending_engram(0, 40, &pending_both),
            14
        );

        // Once the group starts at L14 it joins L14 before encoding and runs
        // 14..40 in one command buffer without another split.
        assert_eq!(
            cap_spec_group_for_pending_engram(14, 40, &pending_l14),
            40
        );
    }

    #[test]
    fn decode_engram_prefetch_pipelines_first_layer_then_next() {
        let engram_layers = [1usize, 14usize];
        // Only the first Engram layer is queued before Layer 0; Layer 14 must
        // not contend with Layer 1 for the Engram I/O worker pool in decode.
        assert_eq!(initial_engram_prefetch_layers(&engram_layers), &[1]);
        assert_eq!(initial_engram_prefetch_layers(&[1]), &[1]);
        assert!(initial_engram_prefetch_layers(&[]).is_empty());

        let mut pending: Vec<usize> =
            initial_engram_prefetch_layers(&engram_layers).to_vec();
        assert_eq!(pending, vec![1]);
        // Layer 0 is not an Engram layer, so it does not trigger a prefetch.
        assert_eq!(next_engram_layer_after(&engram_layers, 0, &pending), None);
        // Once Layer 1 finishes staging (is popped from pending), its
        // `prepare_engram_for_layer(..., prefetch_next = true)` call queues
        // Layer 14.
        pending.retain(|&layer| layer != 1);
        let next = next_engram_layer_after(&engram_layers, 1, &pending);
        assert_eq!(next, Some(14));
        pending.push(next.unwrap());
        assert_eq!(pending, vec![14]);
        // Layer 14 is not queued twice if already pending, and has no
        // successor once it finishes.
        assert_eq!(next_engram_layer_after(&engram_layers, 1, &pending), None);
        assert_eq!(next_engram_layer_after(&engram_layers, 14, &pending), None);
        pending.retain(|&layer| layer != 14);
        assert!(pending.is_empty());

        // Speculative group splitting: early Layer 1 (`< 8`) must never force
        // a 1-layer CB split after Layer 0; once Layer 14 is pending, the
        // group caps cleanly at Layer 14 so Layers 0..13 (or 1..13) overlap
        // Layer 14's prefetch.
        assert_eq!(spec_group_end_for_pending_engram(0, 40, &[]), 40);
        assert_eq!(spec_group_end_for_pending_engram(0, 40, &[1]), 40);
        assert_eq!(spec_group_end_for_pending_engram(0, 8, &[1]), 8);
        assert_eq!(spec_group_end_for_pending_engram(0, 40, &[1, 14]), 14);
        assert_eq!(spec_group_end_for_pending_engram(0, 40, &[14]), 14);
        assert_eq!(spec_group_end_for_pending_engram(1, 40, &[14]), 14);
        assert_eq!(spec_group_end_for_pending_engram(14, 40, &[14]), 40);
        assert_eq!(spec_group_end_for_pending_engram(14, 40, &[]), 40);
    }

    #[test]
    fn dedup_expert_ids_into_reuses_buffer_and_preserves_order() {
        let mut out = Vec::new();
        dedup_expert_ids_into(&[5, 3, 5, 383, 3, 383, 0, 7, 7], &mut out);
        assert_eq!(out, vec![5u16, 3, 383, 0, 7]);
        let cap = out.capacity();
        dedup_expert_ids_into(&[9, 9, 2], &mut out);
        assert_eq!(out, vec![9u16, 2]);
        assert_eq!(out.capacity(), cap);
        // Out-of-range ids above 384 use the linear-scan fallback safely.
        dedup_expert_ids_into(&[400, 5, 400, 5, 65535], &mut out);
        assert_eq!(out, vec![400u16, 5, 65535]);
        dedup_expert_ids_into(&[], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn staged_engram_mask_skips_duplicate_restage_after_lookahead() {
        // Fresh chunk/step: nothing staged yet, so every table must stage.
        let mut mask = 0u8;
        assert!(!should_skip_engram_stage(0, mask, false));
        assert!(!should_skip_engram_stage(1, mask, false));

        // Post-commit lookahead stages table 0 (Layer 1); the main loop's
        // later prepare_engram_for_layer(1) sees the bit and skips re-staging.
        mark_engram_staged(&mut mask, 0);
        assert_eq!(mask, 0b01);
        assert!(should_skip_engram_stage(0, mask, false));
        assert!(!should_skip_engram_stage(1, mask, false));

        // If a prefetch job is still pending for the layer, never skip: the
        // job must still be joined before the layer encodes.
        assert!(!should_skip_engram_stage(0, mask, true));

        // Table indices >= 2 use the shared non-masked staging buffer and are
        // never skipped or marked.
        assert!(!should_skip_engram_stage(2, mask, false));
        mark_engram_staged(&mut mask, 2);
        assert_eq!(mask, 0b01);
        assert!(!should_skip_engram_stage(2, mask, false));

        // Layer 14's table 1 is tracked independently.
        mark_engram_staged(&mut mask, 1);
        assert_eq!(mask, 0b11);
        assert!(should_skip_engram_stage(1, mask, false));

        // Reset at the start of the next chunk/step clears both bits.
        mask = 0;
        assert!(!should_skip_engram_stage(0, mask, false));
        assert!(!should_skip_engram_stage(1, mask, false));
    }

    #[test]
    fn fill_warm_expert_ids_prefers_hot_and_pads_to_capacity() {
        let hot = [7u16, 3, 7, 99, 3, 5];
        assert_eq!(
            fill_warm_expert_ids(&hot, 10, 6),
            vec![7u16, 3, 5, 0, 1, 2]
        );
        assert_eq!(
            fill_warm_expert_ids(&[], 4, 4),
            vec![0u16, 1, 2, 3]
        );
        assert_eq!(
            fill_warm_expert_ids(&[9, 2], 8, 3),
            vec![2u16, 0, 1]
        );
        assert!(fill_warm_expert_ids(&[1, 2, 3], 8, 0).is_empty());
    }

    #[test]
    fn default_residency_profile_path_uses_home_cache_and_basename() {
        let old_home = std::env::var_os("HOME");
        // SAFETY: only this test mutates `HOME` in the bf-models test binary,
        // and it restores the original value before returning.
        unsafe {
            std::env::set_var("HOME", "/tmp/bf-home-test");
        }
        let path = DeepSeekV41Model::default_residency_profile_path(Path::new(
            "/models/DeepSeek-V4.1-Flash",
        ));
        unsafe {
            std::env::remove_var("HOME");
        }
        let no_home =
            DeepSeekV41Model::default_residency_profile_path(Path::new("/models/DeepSeek-V4.1-Flash"));
        match old_home {
            Some(home) => unsafe {
                std::env::set_var("HOME", home);
            },
            None => unsafe {
                std::env::remove_var("HOME");
            },
        }
        assert_eq!(
            path,
            Some(PathBuf::from(
                "/tmp/bf-home-test/.cache/burger_factory/DeepSeek-V4.1-Flash.residency.json"
            ))
        );
        assert_eq!(no_home, None);
    }

    #[test]
    fn residency_profile_round_trip_with_slot_table() {
        let mut table = SlotTable::new(16, 4);
        table.resolve_or_plan(&[3, 7]);
        table.resolve_or_plan(&[7]);
        let mut profile = ResidencyProfile::new("DeepSeek-V4.1-Flash");
        profile.record_layer(2, &table);
        assert_eq!(profile.hot_experts(2), vec![7, 3]);

        let path = std::env::temp_dir().join(format!(
            "bf_model_residency_profile_{}.json",
            std::process::id()
        ));
        profile.save_to_path(&path).unwrap();
        let loaded = ResidencyProfile::load_from_path(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, profile);
        assert_eq!(loaded.model_id, "DeepSeek-V4.1-Flash");
        assert_eq!(loaded.hot_experts(2), vec![7, 3]);
        assert!(loaded.hot_experts(0).is_empty());
    }

    fn encode_u32_le(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn encode_f32_le(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn sparse_target_rows_parsing_clamps_len_and_flags() {
        let limit = TARGET_SPARSE_P_N;
        let rows = 2usize;
        let mut ids = vec![0u32; rows * limit];
        let mut probs = vec![0.0f32; rows * limit];
        for (j, &id) in [123u32, 456, 789].iter().enumerate() {
            ids[j] = id;
            probs[j] = [0.6f32, 0.3, 0.1][j];
        }
        for j in 0..limit {
            ids[limit + j] = 10_000 + j as u32;
            probs[limit + j] = j as f32 / limit as f32;
        }
        let parsed = parse_sparse_target_rows(
            &encode_u32_le(&ids),
            &encode_f32_le(&probs),
            &encode_u32_le(&[3, 9999]),
            &encode_u32_le(&[1, 0]),
            rows,
        );
        assert_eq!(parsed.ids.len(), 2);
        assert_eq!(parsed.probs.len(), 2);
        assert_eq!(parsed.exact_flags, vec![true, false]);
        assert!(!parsed.all_exact());
        assert_eq!(parsed.ids[0], vec![123, 456, 789]);
        assert_eq!(
            parsed.probs[0],
            vec![0.6f32 as f64, 0.3f32 as f64, 0.1f32 as f64]
        );
        assert_eq!(parsed.ids[1].len(), limit);
        assert_eq!(parsed.probs[1].len(), limit);
        assert_eq!(parsed.ids[1][0], 10_000);
        assert_eq!(parsed.ids[1][limit - 1], 10_000 + limit as u32 - 1);
        assert_eq!(
            parsed.probs[1][limit - 1],
            ((limit - 1) as f32 / limit as f32) as f64
        );
    }

    #[test]
    fn sparse_target_rows_exact_flags_and_empty_case() {
        let empty = parse_sparse_target_rows(&[], &[], &[], &[], 0);
        assert!(empty.ids.is_empty());
        assert!(empty.probs.is_empty());
        assert!(empty.exact_flags.is_empty());
        assert!(!empty.all_exact());
        assert!(!SparseTargetRows::default().all_exact());

        let parsed = parse_sparse_target_rows(
            &encode_u32_le(&[7, 8]),
            &encode_f32_le(&[0.75, 0.25]),
            &encode_u32_le(&[2]),
            &encode_u32_le(&[1]),
            1,
        );
        assert_eq!(parsed.ids, vec![vec![7u32, 8]]);
        assert_eq!(
            parsed.probs,
            vec![vec![0.75f32 as f64, 0.25f32 as f64]]
        );
        assert_eq!(parsed.exact_flags, vec![true]);
        assert!(parsed.all_exact());

        // Length larger than the available buffer is clamped safely.
        let short = parse_sparse_target_rows(
            &encode_u32_le(&[5, 6]),
            &encode_f32_le(&[0.5, 0.5]),
            &encode_u32_le(&[512]),
            &encode_u32_le(&[1]),
            1,
        );
        assert_eq!(short.ids, vec![vec![5u32, 6]]);
        assert_eq!(short.probs[0].len(), 2);
        assert!(short.all_exact());
    }

    static CED_PLAN_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn with_layer_major_ced_env<R>(
        raw: Option<&str>,
        f: impl FnOnce() -> R,
    ) -> R {
        let _guard = CED_PLAN_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let old = std::env::var_os(LAYER_MAJOR_CED_ENV);
        match raw {
            Some(value) => unsafe {
                std::env::set_var(LAYER_MAJOR_CED_ENV, value);
            },
            None => unsafe {
                std::env::remove_var(LAYER_MAJOR_CED_ENV);
            },
        }
        let result = f();
        match old {
            Some(value) => unsafe {
                std::env::set_var(LAYER_MAJOR_CED_ENV, value);
            },
            None => unsafe {
                std::env::remove_var(LAYER_MAJOR_CED_ENV);
            },
        }
        result
    }

    fn sc(
        first_chunk: usize,
        start: usize,
        end: usize,
        chunks: usize,
        fused_tail: bool,
    ) -> CedSuperchunk {
        CedSuperchunk {
            first_chunk,
            start,
            end,
            chunks,
            fused_tail,
        }
    }

    #[test]
    fn ced_decoder_tail_tokens_formula_and_env_override() {
        // DeepSeek-V4.1: 40 layers (20 decoder layers), sliding_window = 128 -> 20 * 127 + 1 = 2,541.
        let mut cfg = DeepSeekV41TextConfig::default();
        cfg.num_hidden_layers = 40;
        cfg.sliding_window = 128;
        assert_eq!(ced_decoder_tail_tokens(&cfg), 2_541);

        // Synthetic 4-layer model (2 decoder layers), sliding_window = 4 -> 2 * 3 + 1 = 7.
        cfg.num_hidden_layers = 4;
        cfg.sliding_window = 4;
        assert_eq!(ced_decoder_tail_tokens(&cfg), 7);

        // Degenerate sliding_window = 1 -> 1.
        cfg.num_hidden_layers = 40;
        cfg.sliding_window = 1;
        assert_eq!(ced_decoder_tail_tokens(&cfg), 1);

        // Diagnostic env override parsing.
        assert_eq!(parse_ced_tail_tokens_override(None), None);
        assert_eq!(parse_ced_tail_tokens_override(Some("")), None);
        assert_eq!(parse_ced_tail_tokens_override(Some("0")), None);
        assert_eq!(parse_ced_tail_tokens_override(Some("-5")), None);
        assert_eq!(parse_ced_tail_tokens_override(Some("abc")), None);
        assert_eq!(parse_ced_tail_tokens_override(Some(" 2541 ")), Some(2541));
        assert_eq!(parse_ced_tail_tokens_override(Some("128")), Some(128));
    }

    #[test]
    fn plan_ced_tail_only_chunks_preserves_decoder_context_across_all_regimes() {
        let verify_invariants = |total_t: usize, chunk_size: usize, ced_tail: usize| {
            let plan = plan_ced_tail_only_chunks(total_t, chunk_size, ced_tail);
            if total_t == 0 || chunk_size == 0 {
                assert!(plan.is_empty());
                return plan;
            }
            // Contiguous cover of [0..total_t], every chunk in 1..=chunk_size.
            let mut pos = 0usize;
            for c in &plan {
                assert_eq!(c.start, pos, "gap/overlap for total_t={total_t}");
                assert!(c.end > c.start);
                assert!(c.end - c.start <= chunk_size);
                pos = c.end;
            }
            assert_eq!(pos, total_t);

            // Decoder coverage invariant: all trailing `min(total_t, ced_tail)`
            // tokens execute contiguously through decoder layers `mid..N`.
            let need_start = total_t.saturating_sub(ced_tail.max(1));
            let mut dec_start: Option<usize> = None;
            let mut dec_end = 0usize;
            for c in &plan {
                match c.eff_mode {
                    PrefillCedMode::SkipDecoder => {
                        assert_eq!(c.tail, 0);
                        assert!(dec_start.is_none(), "SkipDecoder after decoder chunk");
                        assert!(c.end <= need_start, "SkipDecoder intruded into decoder tail");
                    }
                    PrefillCedMode::TailOnly => {
                        let t = c.end - c.start;
                        assert!(c.tail > 0 && c.tail <= t);
                        let s = c.end - c.tail;
                        assert!(dec_start.is_none());
                        dec_start = Some(s);
                        dec_end = c.end;
                    }
                    PrefillCedMode::Off => {
                        assert_eq!(c.tail, c.end - c.start);
                        if dec_start.is_none() {
                            dec_start = Some(c.start);
                        } else {
                            assert_eq!(dec_end, c.start);
                        }
                        dec_end = c.end;
                    }
                }
            }
            assert_eq!(dec_end, total_t);
            assert!(
                dec_start.unwrap() <= need_start,
                "decoder start {} > required {need_start} for total_t={total_t}, chunk_size={chunk_size}, ced_tail={ced_tail}",
                dec_start.unwrap()
            );
            plan
        };

        // 1. total_t <= ced_tail: zero SkipDecoder chunks so cached decoder
        //    sliding windows from a prefix-cache hit are preserved.
        for total_t in [1usize, 128, 500, 2_541] {
            let plan = verify_invariants(total_t, 4096, 2_541);
            assert_eq!(plan.len(), 1);
            assert_eq!(plan[0].eff_mode, PrefillCedMode::Off);
            assert_eq!(plan[0].tail, total_t);
        }
        let multi_short = verify_invariants(2_541, 1024, 2_541);
        assert_eq!(multi_short.len(), 3);
        assert!(multi_short.iter().all(|c| c.eff_mode == PrefillCedMode::Off));

        // 2. total_t > ced_tail with chunk_size >= ced_tail:
        //    2a. Fits in one chunk -> single TailOnly chunk with exact tail = 2541.
        let single = verify_invariants(3_000, 4096, 2_541);
        assert_eq!(
            single,
            vec![PrefillChunkSpec {
                start: 0,
                end: 3_000,
                eff_mode: PrefillCedMode::TailOnly,
                tail: 2_541,
            }]
        );

        //    2b. Multi-chunk where uniform last chunk < ced_tail (e.g. 5000 = 4096 + 904):
        //        adaptively pull boundary back to 5000 - 2541 = 2459 so chunk count
        //        stays 2 and decoder runs on exact 2,541 tokens.
        let split_5k = verify_invariants(5_000, 4096, 2_541);
        assert_eq!(
            split_5k,
            vec![
                PrefillChunkSpec {
                    start: 0,
                    end: 2_459,
                    eff_mode: PrefillCedMode::SkipDecoder,
                    tail: 0,
                },
                PrefillChunkSpec {
                    start: 2_459,
                    end: 5_000,
                    eff_mode: PrefillCedMode::TailOnly,
                    tail: 2_541,
                },
            ]
        );
        assert_eq!(ced_tail_only_skip_chunks(5_000, 4096, 2_541), 1);

        //    2c. Multi-chunk where uniform last chunk >= ced_tail (e.g. 8192 = 4096 + 4096):
        //        keep uniform chunks, final chunk slices to tail = 2541.
        let split_8k = verify_invariants(8_192, 4096, 2_541);
        assert_eq!(
            split_8k,
            vec![
                PrefillChunkSpec {
                    start: 0,
                    end: 4_096,
                    eff_mode: PrefillCedMode::SkipDecoder,
                    tail: 0,
                },
                PrefillChunkSpec {
                    start: 4_096,
                    end: 8_192,
                    eff_mode: PrefillCedMode::TailOnly,
                    tail: 2_541,
                },
            ]
        );

        //    2d. 17,731 tokens (uniform last chunk 1,347 < 2,541):
        //        still 5 chunks, penultimate shortened to 2,902, final exact 2,541.
        let split_17k = verify_invariants(17_731, 4096, 2_541);
        assert_eq!(split_17k.len(), 5);
        assert_eq!(split_17k[3].start, 12_288);
        assert_eq!(split_17k[3].end, 15_190);
        assert_eq!(split_17k[3].eff_mode, PrefillCedMode::SkipDecoder);
        assert_eq!(split_17k[4].start, 15_190);
        assert_eq!(split_17k[4].end, 17_731);
        assert_eq!(split_17k[4].eff_mode, PrefillCedMode::TailOnly);
        assert_eq!(split_17k[4].tail, 2_541);

        //    2e. Sweep boundary cases around chunk_size and chunk_size + ced_tail.
        for total_t in [4_097usize, 6_636, 6_637, 6_638, 25_000, 65_536] {
            let plan = verify_invariants(total_t, 4096, 2_541);
            assert_eq!(plan.len(), total_t.div_ceil(4096));
            assert_eq!(plan.last().unwrap().eff_mode, PrefillCedMode::TailOnly);
            assert_eq!(plan.last().unwrap().tail, 2_541);
        }

        // 3. total_t > ced_tail with chunk_size < ced_tail:
        //    Leading chunks ending <= total_t - ced_tail skip decoder; trailing
        //    chunks run full `Off` covering >= ced_tail contiguously.
        let small_16 = verify_invariants(16, 4, 7);
        assert_eq!(
            small_16,
            vec![
                PrefillChunkSpec { start: 0, end: 4, eff_mode: PrefillCedMode::SkipDecoder, tail: 0 },
                PrefillChunkSpec { start: 4, end: 8, eff_mode: PrefillCedMode::SkipDecoder, tail: 0 },
                PrefillChunkSpec { start: 8, end: 12, eff_mode: PrefillCedMode::Off, tail: 4 },
                PrefillChunkSpec { start: 12, end: 16, eff_mode: PrefillCedMode::Off, tail: 4 },
            ]
        );
        assert_eq!(ced_tail_only_skip_chunks(16, 4, 7), 2);

        // total_t = 10, chunk_size = 4, ced_tail = 7 -> prefix_end = 3 < 4 -> 0 SkipDecoder chunks.
        let small_10 = verify_invariants(10, 4, 7);
        assert_eq!(ced_tail_only_skip_chunks(10, 4, 7), 0);
        assert!(small_10.iter().all(|c| c.eff_mode == PrefillCedMode::Off));

        // total_t = 11, chunk_size = 4, ced_tail = 7 -> prefix_end = 4 -> 1 SkipDecoder + 2 Off.
        let small_11 = verify_invariants(11, 4, 7);
        assert_eq!(ced_tail_only_skip_chunks(11, 4, 7), 1);
        assert_eq!(small_11[0].eff_mode, PrefillCedMode::SkipDecoder);
        assert_eq!(small_11[1].eff_mode, PrefillCedMode::Off);
        assert_eq!(small_11[2].eff_mode, PrefillCedMode::Off);

        // DeepSeek-V4.1 with small BF_PREFILL_CHUNK_SIZE=1024 and exact ced_tail=2541.
        let ds_small = verify_invariants(6_000, 1024, 2_541);
        // prefix_end = 3459 -> chunks 0..1024, 1024..2048, 2048..3072 skip (3 chunks);
        // 3072..4096, 4096..5120, 5120..6000 run Off (2928 >= 2541 tokens).
        assert_eq!(ced_tail_only_skip_chunks(6_000, 1024, 2_541), 3);
        assert_eq!(ds_small.len(), 6);
        assert_eq!(ds_small[2].eff_mode, PrefillCedMode::SkipDecoder);
        assert_eq!(ds_small[3].eff_mode, PrefillCedMode::Off);
    }

    #[test]
    fn plan_ced_superchunks_handles_fused_tail_and_fallback() {
        with_layer_major_ced_env(None, || {
            let max = DEFAULT_CED_SUPERCHUNK_MAX_TOKENS;
            assert_eq!(plan_ced_superchunks(0, 4096, 2_541, max), vec![]);
            assert_eq!(plan_ced_superchunks(4096, 4096, 2_541, max), vec![]);
            assert_eq!(plan_ced_superchunks(17_731, 0, 2_541, max), vec![]);
            assert_eq!(plan_ced_superchunks(17_731, 4096, 2_541, 1), vec![]);

            // Adaptive final-chunk alignment keeps fused-tail superchunking active
            // even when the uniform last chunk would be shorter than `ced_tail`.
            assert_eq!(
                plan_ced_superchunks(5_000, 4096, 2_541, max),
                vec![sc(0, 0, 5_000, 2, true)]
            );
            assert_eq!(
                plan_ced_superchunks(8_192, 4096, 2_541, max),
                vec![sc(0, 0, 8_192, 2, true)]
            );
            assert_eq!(
                plan_ced_superchunks(16_450, 4096, 2_541, max),
                vec![sc(0, 0, 16_450, 5, true)]
            );

            // When chunk_size < ced_tail, multiple trailing chunks run full `Off`
            // mode, so superchunking covers the strictly-SkipDecoder prefix only.
            assert_eq!(
                plan_ced_superchunks(16, 4, 7, 4096),
                vec![sc(0, 0, 8, 2, false)]
            );
            assert_eq!(
                plan_ced_superchunks(6_000, 1024, 2_541, max),
                vec![sc(0, 0, 3_072, 3, false)]
            );
        });
    }

    #[test]
    fn plan_ced_superchunks_partitions_exact_multiples() {
        with_layer_major_ced_env(None, || {
            let max = 20_480;
            // 8 full chunks + 129 tokens = 9 chunks (adaptively aligned final chunk
            // of 2,541 tokens): 5-chunk SkipDecoder + 4-chunk fused-tail.
            let total = 8 * 4096 + 129;
            assert_eq!(
                plan_ced_superchunks(total, 4096, 2_541, max),
                vec![sc(0, 0, 20_480, 5, false), sc(5, 20_480, total, 4, true)]
            );
            // 12 full chunks + 129 tokens = 13 chunks -> 5 + 5 + 3.
            let total12 = 12 * 4096 + 129;
            assert_eq!(
                plan_ced_superchunks(total12, 4096, 2_541, max),
                vec![
                    sc(0, 0, 20_480, 5, false),
                    sc(5, 20_480, 40_960, 5, false),
                    sc(10, 40_960, total12, 3, true),
                ]
            );
            // Exact chunk-size multiple: 8 chunks -> 5 + 3 with trailing group fused.
            assert_eq!(
                plan_ced_superchunks(8 * 4096, 4096, 2_541, max),
                vec![
                    sc(0, 0, 20_480, 5, false),
                    sc(5, 20_480, 8 * 4096, 3, true),
                ]
            );
        });
    }

    #[test]
    fn ced_superchunk_h_plan_reuses_scratch_and_batches_embed_dispatches() {
        let h0 = 4096 * 4 * 7168 * 2;
        let h_last = 16 * 4 * 7168 * 2;
        let h_bytes = [h0, h0, h_last];

        // `scratch.h` is large enough for chunk 0: reuse it and allocate only
        // chunks 1..k (one fewer 168 MiB transient buffer).
        let plan = plan_ced_superchunk_h_buffers(h0, &h_bytes);
        assert!(plan.reuse_scratch_h0);
        assert!(plan.placeholder_h0);
        assert_eq!(plan.transient_h_allocs, 2);
        assert!(!plan.swap_h_for_chunk(0));
        assert!(plan.swap_h_for_chunk(1));
        assert!(plan.swap_h_for_chunk(2));

        // All chunks are embedded in one command buffer; chunk 0 targets
        // `scratch.h` (`None`) while chunks 1..k target their own buffers.
        let chunk_info = [(0, 0, 4096), (4096, 4096, 4096), (8192, 8192, 16)];
        let embeds = plan_ced_superchunk_embeds(&chunk_info, plan.reuse_scratch_h0);
        assert_eq!(
            embeds,
            vec![
                CedSuperchunkEmbedDispatch {
                    tok_start: 0,
                    t_c: 4096,
                    h_buf_index: None,
                },
                CedSuperchunkEmbedDispatch {
                    tok_start: 4096,
                    t_c: 4096,
                    h_buf_index: Some(1),
                },
                CedSuperchunkEmbedDispatch {
                    tok_start: 8192,
                    t_c: 16,
                    h_buf_index: Some(2),
                },
            ]
        );

        // Fallback when `scratch.h` is smaller than chunk 0: allocate every
        // chunk buffer and swap `scratch.h` normally.
        let fallback = plan_ced_superchunk_h_buffers(h0 / 2, &h_bytes);
        assert!(!fallback.reuse_scratch_h0);
        assert!(!fallback.placeholder_h0);
        assert_eq!(fallback.transient_h_allocs, 3);
        assert!(fallback.swap_h_for_chunk(0));
        let fallback_embeds = plan_ced_superchunk_embeds(&chunk_info, false);
        assert_eq!(fallback_embeds[0].h_buf_index, Some(0));
        assert_eq!(fallback_embeds[1].h_buf_index, Some(1));
        assert_eq!(fallback_embeds[2].h_buf_index, Some(2));

        // Empty plan is trivially non-reusing and allocates nothing.
        let empty = plan_ced_superchunk_h_buffers(h0, &[]);
        assert!(!empty.reuse_scratch_h0);
        assert_eq!(empty.transient_h_allocs, 0);
        assert!(plan_ced_superchunk_embeds(&[], true).is_empty());
    }

    #[test]
    fn collect_superchunk_engram_rows_concatenates_exact_per_chunk_slices() {
        // Two Engram tables, three chunks with different token counts and
        // trailing unused rows in each per-chunk table slice.
        let rows_by_chunk = vec![
            vec![vec![10, 11, 12, 13, 99], vec![20, 21, 22, 23, 88]],
            vec![vec![14, 15], vec![24, 25]],
            vec![vec![16, 17, 18], vec![26, 27, 28]],
        ];
        let chunk_lens = [2usize, 1, 1];

        assert_eq!(
            collect_superchunk_engram_rows(0, 2, &rows_by_chunk, &chunk_lens),
            Some(vec![10, 11, 12, 13, 14, 15, 16, 17])
        );
        assert_eq!(
            collect_superchunk_engram_rows(1, 2, &rows_by_chunk, &chunk_lens),
            Some(vec![20, 21, 22, 23, 24, 25, 26, 27])
        );

        // Empty superchunk concatenates to an empty row list.
        assert_eq!(
            collect_superchunk_engram_rows(0, 2, &[], &[]),
            Some(Vec::new())
        );

        // Mismatched chunk counts, missing table index, short row slices, and
        // size overflow all report `None` cleanly.
        assert_eq!(
            collect_superchunk_engram_rows(0, 2, &rows_by_chunk[..2], &chunk_lens),
            None
        );
        assert_eq!(
            collect_superchunk_engram_rows(0, 2, &rows_by_chunk, &chunk_lens[..2]),
            None
        );
        assert_eq!(
            collect_superchunk_engram_rows(2, 2, &rows_by_chunk, &chunk_lens),
            None
        );
        let short = vec![vec![vec![1u64, 2]]];
        assert_eq!(
            collect_superchunk_engram_rows(0, 2, &short, &[2]),
            None
        );
        assert_eq!(
            collect_superchunk_engram_rows(0, usize::MAX, &rows_by_chunk, &chunk_lens),
            None
        );
    }

    #[test]
    fn ced_engram_step_schedule_pipelines_layer1_and_superchunks_layer14() {
        use CedEngramJoin as J;
        use CedEngramStart as S;
        let plan = |pos, chunk_idx, num_chunks, num_engram_layers, ok| {
            plan_ced_engram_step(
                pos,
                chunk_idx,
                num_chunks,
                num_engram_layers,
                ok,
            )
        };

        // Real model layout: Layer 1 (pos 0) + Layer 14 (pos 1), k = 5 chunks.
        let k = 5usize;
        let layers = 2usize;
        // Layer 1 prefetches chunks 0..k-1 one chunk at a time; its final
        // chunk launches Layer 14's single deduplicated superchunk job.
        for c in 0..k - 1 {
            assert_eq!(
                plan(0, c, k, layers, true),
                CedEngramStepPlan {
                    join: J::FirstLayerChunk,
                    start: S::FirstLayerNextChunk,
                },
                "layer 1 chunk {c}"
            );
        }
        assert_eq!(
            plan(0, k - 1, k, layers, true),
            CedEngramStepPlan {
                join: J::FirstLayerChunk,
                start: S::NextLayerSuperchunk,
            },
            "layer 1 final chunk launches layer 14 superchunk"
        );
        // Layer 14 joins its superchunk job once at chunk 0; chunks 1..k hit
        // 100% in the Engram row cache with no further prefetch work.
        assert_eq!(
            plan(1, 0, k, layers, true),
            CedEngramStepPlan {
                join: J::LayerSuperchunk,
                start: S::None,
            }
        );
        for c in 1..k {
            assert_eq!(
                plan(1, c, k, layers, true),
                CedEngramStepPlan {
                    join: J::None,
                    start: S::None,
                },
                "layer 14 chunk {c}"
            );
        }

        // k == 1: Layer 1 joins chunk 0 and immediately launches Layer 14.
        assert_eq!(
            plan(0, 0, 1, 2, true),
            CedEngramStepPlan {
                join: J::FirstLayerChunk,
                start: S::NextLayerSuperchunk,
            }
        );
        assert_eq!(
            plan(1, 0, 1, 2, true),
            CedEngramStepPlan {
                join: J::LayerSuperchunk,
                start: S::None,
            }
        );

        // Single Engram layer (Layer 1 only): no next-layer superchunk.
        assert_eq!(
            plan(0, k - 1, k, 1, true),
            CedEngramStepPlan {
                join: J::FirstLayerChunk,
                start: S::None,
            }
        );

        // Three Engram layers: later superchunk layers chain forward at
        // chunk 0.
        assert_eq!(
            plan(1, 0, k, 3, true),
            CedEngramStepPlan {
                join: J::LayerSuperchunk,
                start: S::NextLayerSuperchunk,
            }
        );
        assert_eq!(
            plan(2, 0, k, 3, true),
            CedEngramStepPlan {
                join: J::LayerSuperchunk,
                start: S::None,
            }
        );
        assert_eq!(
            plan(2, 1, k, 3, true),
            CedEngramStepPlan {
                join: J::None,
                start: S::None,
            }
        );

        // Prefetch disabled or no chunks/layers: nothing joins or starts.
        assert_eq!(
            plan(0, 0, k, 2, false),
            CedEngramStepPlan {
                join: J::None,
                start: S::None,
            }
        );
        assert_eq!(
            plan(0, 0, 0, 2, true),
            CedEngramStepPlan {
                join: J::None,
                start: S::None,
            }
        );
        assert_eq!(
            plan(0, 0, k, 0, true),
            CedEngramStepPlan {
                join: J::None,
                start: S::None,
            }
        );
    }

    #[test]
    fn plan_ced_superchunks_17731_tokens_fuses_final_tail() {
        with_layer_major_ced_env(None, || {
            let max = 20_480;
            // With exact DeepSeek-V4.1 tail (2,541 tokens), adaptive final-chunk
            // alignment keeps all 5 chunks fused into one superchunk (zero
            // duplicate encoder cold-expert pass).
            for total in [16_698usize, 17_730, 17_731, 17_734] {
                let plan = plan_ced_superchunks(total, 4096, 2_541, max);
                assert_eq!(plan, vec![sc(0, 0, total, 5, true)], "total={total}");
                assert_eq!(total.div_ceil(4096), 5);
            }
            // 25,000 tokens = 7 chunks: leading 5-chunk SkipDecoder
            // superchunk + trailing 2-chunk fused-tail superchunk.
            assert_eq!(
                plan_ced_superchunks(25_000, 4096, 2_541, max),
                vec![
                    sc(0, 0, 20_480, 5, false),
                    sc(5, 20_480, 25_000, 2, true),
                ]
            );
        });
    }

    #[test]
    fn plan_ced_superchunks_65536_tokens() {
        with_layer_major_ced_env(None, || {
            let max = 20_480;
            let total = 65_536usize;
            let plan = plan_ced_superchunks(total, 4096, 2_541, max);
            assert_eq!(
                plan,
                vec![
                    sc(0, 0, 20_480, 5, false),
                    sc(5, 20_480, 40_960, 5, false),
                    sc(10, 40_960, 57_344, 4, false),
                    sc(14, 57_344, 65_536, 2, true),
                ]
            );
            let covered: usize = plan.iter().map(|&e| e.chunks).sum();
            assert_eq!(covered, 16);
            assert_eq!(total.div_ceil(4096), covered);
            assert!(plan.last().unwrap().fused_tail);
        });
    }

    #[test]
    fn plan_ced_superchunks_kill_switch_disables_layer_major() {
        assert!(!resolve_layer_major_ced(Some("0")));
        assert!(!resolve_layer_major_ced(Some("false")));
        assert!(!resolve_layer_major_ced(Some("off")));
        assert!(resolve_layer_major_ced(None));
        assert!(resolve_layer_major_ced(Some("1")));
        with_layer_major_ced_env(Some("0"), || {
            let max = DEFAULT_CED_SUPERCHUNK_MAX_TOKENS;
            assert_eq!(plan_ced_superchunks(17_731, 4096, 2_541, max), vec![]);
            assert_eq!(plan_ced_superchunks(65_536, 4096, 2_541, max), vec![]);
        });
    }

    #[test]
    fn parse_ced_superchunk_max_tokens_defaults_clamps_and_rounds() {
        // Unset/invalid/empty values fall back to the 40,960-token default.
        for raw in [None, Some(""), Some("   "), Some("bogus"), Some("-1")] {
            assert_eq!(
                parse_ced_superchunk_max_tokens(raw),
                DEFAULT_CED_SUPERCHUNK_MAX_TOKENS,
                "raw={raw:?}"
            );
        }
        // Required adaptive presets.
        assert_eq!(parse_ced_superchunk_max_tokens(Some("20480")), 20_480);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("32768")), 32_768);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("40960")), 40_960);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("65536")), 65_536);
        assert_eq!(parse_ced_superchunk_max_tokens(Some(" 40960 ")), 40_960);

        // Clamp to [4,096, 65,536] and round down to a 4,096 multiple.
        assert_eq!(parse_ced_superchunk_max_tokens(Some("0")), 4_096);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("1")), 4_096);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("4095")), 4_096);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("4097")), 4_096);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("8191")), 4_096);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("8192")), 8_192);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("65535")), 61_440);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("65536")), 65_536);
        assert_eq!(parse_ced_superchunk_max_tokens(Some("999999")), 65_536);
        let max = usize::MAX.to_string();
        assert_eq!(
            parse_ced_superchunk_max_tokens(Some(max.as_str())),
            65_536
        );

        // Derived chunk counts and pure effective cap match the presets.
        for (tokens, chunks) in [
            (20_480usize, 5usize),
            (32_768, 8),
            (40_960, 10),
            (65_536, 16),
        ] {
            assert_eq!(
                effective_max_ced_superchunk_chunks(tokens, 4096),
                chunks
            );
            assert_eq!(
                ced_superchunk_max_chunks(4096),
                (ced_superchunk_max_tokens() / 4096).max(1)
            );
        }
    }

    #[test]
    fn plan_superchunks_from_skip_count_scales_with_max_tokens() {
        let chunk = 4096usize;
        assert_eq!(
            plan_superchunks_from_skip_count(20, chunk, 20_480),
            vec![
                (0, 5),
                (20_480, 5),
                (40_960, 5),
                (61_440, 5),
            ]
        );
        assert_eq!(
            plan_superchunks_from_skip_count(20, chunk, 32_768),
            vec![(0, 8), (32_768, 8), (65_536, 4)]
        );
        assert_eq!(
            plan_superchunks_from_skip_count(20, chunk, 40_960),
            vec![(0, 10), (40_960, 10)]
        );
        assert_eq!(
            plan_superchunks_from_skip_count(20, chunk, 65_536),
            vec![(0, 16), (65_536, 4)]
        );
        // A 10-chunk skip run fits in one superchunk at 40K/64K, but splits
        // into 5+5 or 8+2 at the smaller caps.
        assert_eq!(
            plan_superchunks_from_skip_count(10, chunk, 20_480),
            vec![(0, 5), (20_480, 5)]
        );
        assert_eq!(
            plan_superchunks_from_skip_count(10, chunk, 32_768),
            vec![(0, 8), (32_768, 2)]
        );
        assert_eq!(
            plan_superchunks_from_skip_count(10, chunk, 40_960),
            vec![(0, 10)]
        );
        assert_eq!(
            plan_superchunks_from_skip_count(10, chunk, 65_536),
            vec![(0, 10)]
        );
    }

    #[test]
    fn plan_ced_superchunks_scales_with_max_tokens() {
        with_layer_major_ced_env(None, || {
            let chunk = 4096usize;
            // 16 full chunks: one fused-tail superchunk per adaptive budget.
            assert_eq!(
                plan_ced_superchunks(65_536, chunk, 2_541, 20_480),
                vec![
                    sc(0, 0, 20_480, 5, false),
                    sc(5, 20_480, 40_960, 5, false),
                    sc(10, 40_960, 57_344, 4, false),
                    sc(14, 57_344, 65_536, 2, true),
                ]
            );
            assert_eq!(
                plan_ced_superchunks(65_536, chunk, 2_541, 32_768),
                vec![
                    sc(0, 0, 32_768, 8, false),
                    sc(8, 32_768, 65_536, 8, true),
                ]
            );
            assert_eq!(
                plan_ced_superchunks(65_536, chunk, 2_541, 40_960),
                vec![
                    sc(0, 0, 40_960, 10, false),
                    sc(10, 40_960, 65_536, 6, true),
                ]
            );
            assert_eq!(
                plan_ced_superchunks(65_536, chunk, 2_541, 65_536),
                vec![sc(0, 0, 65_536, 16, true)]
            );

            // 25,000 tokens = 7 chunks: the 20K cap splits 5+2, while the
            // adaptive 32K-64K caps fuse all 7 chunks into one superchunk.
            assert_eq!(
                plan_ced_superchunks(25_000, chunk, 2_541, 20_480),
                vec![
                    sc(0, 0, 20_480, 5, false),
                    sc(5, 20_480, 25_000, 2, true),
                ]
            );
            for max_tokens in [32_768usize, 40_960, 65_536] {
                assert_eq!(
                    plan_ced_superchunks(25_000, chunk, 2_541, max_tokens),
                    vec![sc(0, 0, 25_000, 7, true)],
                    "max_tokens={max_tokens}"
                );
            }
        });
    }

    #[test]
    fn ced_superchunk_scratch_pool_reuses_and_grows_monotonically() {
        assert_eq!(
            plan_pool_slot_action(None, 128),
            CedPoolSlotAction::Grow(128)
        );
        assert_eq!(
            plan_pool_slot_action(Some(128), 128),
            CedPoolSlotAction::Reuse
        );
        assert_eq!(
            plan_pool_slot_action(Some(256), 128),
            CedPoolSlotAction::Reuse
        );
        assert_eq!(
            plan_pool_slot_action(Some(64), 128),
            CedPoolSlotAction::Grow(128)
        );
        assert_eq!(
            plan_pool_slot_action(Some(0), 0),
            CedPoolSlotAction::Grow(1)
        );

        let h_bytes = [100usize, 200, 50];
        // First superchunk allocates chunk-0 placeholder (scratch.h reuse)
        // and the remaining per-chunk hidden buffers.
        let first = plan_ced_superchunk_h_pool_growth(&[], &h_bytes, true);
        assert_eq!(
            first,
            vec![
                CedPoolSlotAction::Grow(1),
                CedPoolSlotAction::Grow(200),
                CedPoolSlotAction::Grow(50),
            ]
        );
        // Same shape reuses every pooled buffer (zero allocations).
        let existing = [1usize, 200, 50];
        assert_eq!(
            plan_ced_superchunk_h_pool_growth(&existing, &h_bytes, true),
            vec![
                CedPoolSlotAction::Reuse,
                CedPoolSlotAction::Reuse,
                CedPoolSlotAction::Reuse,
            ]
        );
        // A later larger chunk grows only the undersized slot.
        let larger = [100usize, 400, 50];
        assert_eq!(
            plan_ced_superchunk_h_pool_growth(&existing, &larger, true),
            vec![
                CedPoolSlotAction::Reuse,
                CedPoolSlotAction::Grow(400),
                CedPoolSlotAction::Reuse,
            ]
        );
        // Without scratch.h reuse, chunk 0 grows to its full hidden size.
        assert_eq!(
            plan_ced_superchunk_h_pool_growth(&existing, &h_bytes, false),
            vec![
                CedPoolSlotAction::Grow(100),
                CedPoolSlotAction::Reuse,
                CedPoolSlotAction::Reuse,
            ]
        );

        let empty = CedSuperchunkScratch::default();
        assert!(empty.h_bufs.is_empty());
        assert!(empty.pre_bufs.is_empty());
        assert!(empty.tok_bufs.is_empty());
        assert!(empty.shared_states.is_empty());
        assert!(empty.chunk_rope.is_empty());
    }

    #[test]
    fn ced_engram_step_schedule_covers_8_to_16_chunk_superchunks() {
        use CedEngramJoin as J;
        use CedEngramStart as S;
        for k in 8..=16usize {
            for c in 0..k - 1 {
                assert_eq!(
                    plan_ced_engram_step(0, c, k, 2, true),
                    CedEngramStepPlan {
                        join: J::FirstLayerChunk,
                        start: S::FirstLayerNextChunk,
                    },
                    "layer 1 chunk {c}/{k}"
                );
            }
            assert_eq!(
                plan_ced_engram_step(0, k - 1, k, 2, true),
                CedEngramStepPlan {
                    join: J::FirstLayerChunk,
                    start: S::NextLayerSuperchunk,
                },
                "layer 1 final chunk {k}"
            );
            assert_eq!(
                plan_ced_engram_step(1, 0, k, 2, true),
                CedEngramStepPlan {
                    join: J::LayerSuperchunk,
                    start: S::None,
                },
                "layer 14 chunk 0/{k}"
            );
            for c in 1..k {
                assert_eq!(
                    plan_ced_engram_step(1, c, k, 2, true),
                    CedEngramStepPlan {
                        join: J::None,
                        start: S::None,
                    },
                    "layer 14 chunk {c}/{k}"
                );
            }
        }
    }

    fn branching_tree_7_input<'a>(
        tokens: &'a [u32],
        parents: &'a [i32],
        depths: &'a [u16],
        masks: &'a [u32],
    ) -> TreeVerifyInput<'a> {
        let tree = TreeVerifyInput {
            tokens,
            parents,
            depths,
            tree_mask: masks,
        };
        validate_tree_verify_input(&tree).unwrap();
        tree
    }

    #[test]
    fn tree_verify_input_validation_and_winning_path_prefix_detection() {
        // 7-node branching tree used throughout the tree kernel parity tests.
        let tokens = [10u32, 11, 12, 13, 14, 15, 16];
        let parents = [-1i32, 0, 1, 2, 0, 4, 0];
        let depths = [0u16, 1, 2, 3, 1, 2, 1];
        let masks = [1u32, 3, 7, 15, 17, 49, 65];
        let _ = branching_tree_7_input(&tokens, &parents, &depths, &masks);

        // Length mismatches.
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &[],
            parents: &[],
            depths: &[],
            tree_mask: &[],
        })
        .is_err());
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &tokens,
            parents: &parents[..6],
            depths: &depths,
            tree_mask: &masks,
        })
        .is_err());
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &tokens,
            parents: &parents,
            depths: &depths[..6],
            tree_mask: &masks,
        })
        .is_err());
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &tokens,
            parents: &parents,
            depths: &depths,
            tree_mask: &masks[..6],
        })
        .is_err());

        // Root invariants.
        let bad_parent = [-2i32, 0, 1, 2, 0, 4, 0];
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &tokens,
            parents: &bad_parent,
            depths: &depths,
            tree_mask: &masks,
        })
        .is_err());
        let bad_depth = [1u16, 1, 2, 3, 1, 2, 1];
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &tokens,
            parents: &parents,
            depths: &bad_depth,
            tree_mask: &masks,
        })
        .is_err());

        // Non-topological parent, inconsistent depth, and inconsistent mask.
        let bad_topo = [-1i32, 2, 0, 1, 0, 4, 0];
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &tokens,
            parents: &bad_topo,
            depths: &depths,
            tree_mask: &masks,
        })
        .is_err());
        let bad_depth2 = [0u16, 2, 2, 3, 1, 2, 1];
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &tokens,
            parents: &parents,
            depths: &bad_depth2,
            tree_mask: &masks,
        })
        .is_err());
        let bad_masks = [1u32, 1, 7, 15, 17, 49, 65];
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &tokens,
            parents: &parents,
            depths: &depths,
            tree_mask: &bad_masks,
        })
        .is_err());

        // More than 16 nodes is rejected.
        let n = 17usize;
        let big_tokens: Vec<u32> = (0..n as u32).collect();
        let big_parents: Vec<i32> =
            (0..n).map(|i| if i == 0 { -1 } else { (i - 1) as i32 }).collect();
        let big_depths: Vec<u16> = (0..n).map(|i| i as u16).collect();
        let big_masks: Vec<u32> =
            (0..n).map(|i| (1u32 << (i + 1)) - 1).collect();
        assert!(validate_tree_verify_input(&TreeVerifyInput {
            tokens: &big_tokens,
            parents: &big_parents,
            depths: &big_depths,
            tree_mask: &big_masks,
        })
        .is_err());

        // Contiguous-prefix detection.
        assert!(winning_path_is_contiguous_prefix(&[]));
        assert!(winning_path_is_contiguous_prefix(&[0]));
        assert!(winning_path_is_contiguous_prefix(&[0, 1, 2]));
        assert!(!winning_path_is_contiguous_prefix(&[1]));
        assert!(!winning_path_is_contiguous_prefix(&[0, 4, 5]));
        assert!(!winning_path_is_contiguous_prefix(&[0, 2]));
        assert!(!winning_path_is_contiguous_prefix(&[0, 1, 3]));

        // Ratio-2 compressed tree key masks filter ancestor bits by depth
        // parity (`pending=0` completes odd depths, `pending=1` even depths).
        let m0 = tree_comp_visibility_mask(masks[3], &depths, 0);
        assert_eq!(m0, (1 << 1) | (1 << 3)); // nodes 1 (d1) and 3 (d3)
        let m1 = tree_comp_visibility_mask(masks[3], &depths, 1);
        assert_eq!(m1, (1 << 0) | (1 << 2)); // nodes 0 (d0) and 2 (d2)
        assert_eq!(tree_comp_visibility_mask(masks[5], &depths, 0), 1 << 4);
        assert_eq!(
            tree_comp_visibility_mask(masks[5], &depths, 1),
            (1 << 0) | (1 << 5)
        );
        assert_eq!(tree_comp_visibility_mask(masks[6], &depths, 0), 1 << 6);
        assert_eq!(tree_comp_visibility_mask(masks[6], &depths, 1), 1 << 0);
    }

    #[test]
    fn tree_engram_hashing_matches_independent_linear_branches() {
        let hasher = EngramHasher::deepseek_v41();
        let max_ngram_size = 4usize;
        let tokens = [101u32, 203, 305, 407, 509, 611, 713];
        let parents = [-1i32, 0, 1, 2, 0, 4, 0];
        let history = [7i64, 8, 9];
        let start_pos = 123usize;
        let tree_rows = compute_engram_rows_for_tree(
            &hasher,
            None,
            &tokens,
            &parents,
            &history,
            start_pos,
            max_ngram_size,
        );
        assert_eq!(tree_rows.len(), 2);
        let rpt = hasher.rows_per_token();
        assert_eq!(rpt, 24);
        for rows in &tree_rows {
            assert_eq!(rows.len(), tokens.len() * rpt);
        }

        // Independent linear hashing along each root-to-leaf branch must
        // produce the exact same per-node Engram rows.
        let branches = [vec![0usize, 1, 2, 3], vec![0, 4, 5], vec![0, 6]];
        for path in &branches {
            let mut hist = history.to_vec();
            let mut expected = vec![Vec::new(), Vec::new()];
            for (step, &node) in path.iter().enumerate() {
                let (rows, updated) = compute_engram_rows_for_chunk(
                    &hasher,
                    None,
                    &[tokens[node]],
                    &hist,
                    start_pos + step,
                    max_ngram_size,
                );
                hist = updated;
                for layer in 0..2 {
                    expected[layer].extend_from_slice(&rows[layer]);
                }
            }
            for layer in 0..2 {
                assert_eq!(expected[layer].len(), path.len() * rpt);
                for (step, &node) in path.iter().enumerate() {
                    assert_eq!(
                        &tree_rows[layer][node * rpt..(node + 1) * rpt],
                        &expected[layer][step * rpt..(step + 1) * rpt],
                        "layer {layer} node {node} path {path:?}"
                    );
                }
            }
        }

        // `start_pos == 0` resets lookback history even when the caller passes
        // a dirty history buffer, matching fresh linear prefill hashing.
        let dirty_history = [999i64, 888, 777];
        let tree_start0 = compute_engram_rows_for_tree(
            &hasher,
            None,
            &tokens,
            &parents,
            &dirty_history,
            0,
            max_ngram_size,
        );
        for path in &branches {
            let mut hist = dirty_history.to_vec();
            for (step, &node) in path.iter().enumerate() {
                let (rows, updated) = compute_engram_rows_for_chunk(
                    &hasher,
                    None,
                    &[tokens[node]],
                    &hist,
                    step,
                    max_ngram_size,
                );
                hist = updated;
                for layer in 0..2 {
                    assert_eq!(
                        &tree_start0[layer][node * rpt..(node + 1) * rpt],
                        &rows[layer][..rpt],
                        "start0 layer {layer} node {node}"
                    );
                }
            }
        }

        // Image-masked tree tokens stop N-gram lookback identically to linear
        // hashing along each branch.
        let image_mask = [false, true, false, false, false, false, false];
        let tree_masked = compute_engram_rows_for_tree_with_image_mask(
            &hasher,
            None,
            &tokens,
            &parents,
            &history,
            start_pos,
            max_ngram_size,
            Some(&image_mask),
        );
        for path in &branches {
            let mut hist = history.to_vec();
            for (step, &node) in path.iter().enumerate() {
                let (rows, updated) =
                    compute_engram_rows_for_chunk_with_image_mask(
                        &hasher,
                        None,
                        &[tokens[node]],
                        &hist,
                        start_pos + step,
                        max_ngram_size,
                        Some(&[image_mask[node]]),
                    );
                hist = updated;
                for layer in 0..2 {
                    assert_eq!(
                        &tree_masked[layer][node * rpt..(node + 1) * rpt],
                        &rows[layer][..rpt],
                        "masked layer {layer} node {node}"
                    );
                }
            }
        }
    }

    #[test]
    fn expert_slot_maps_partition_resident_and_staged_with_zero_overlap() {
        let num_experts = 384usize;
        // Case 1: partial split (256 resident, 128 staged).
        let mut resident: HashMap<u16, usize> = HashMap::new();
        let mut staged: HashMap<u16, usize> = HashMap::new();
        let mut res_slot = 0usize;
        let mut stg_slot = 0usize;
        for e in 0..num_experts {
            if e % 3 != 0 {
                resident.insert(e as u16, res_slot);
                res_slot += 1;
            } else {
                staged.insert(e as u16, stg_slot);
                stg_slot += 1;
            }
        }
        let (res_map, stg_map) = build_expert_slot_maps_from_fn(
            num_experts,
            |id| resident.get(&id).copied(),
            &staged,
        )
        .unwrap();
        assert_eq!(res_map.len(), num_experts);
        assert_eq!(stg_map.len(), num_experts);
        for e in 0..num_experts {
            let in_res = res_map[e] != EXPERT_SLOT_ABSENT;
            let in_stg = stg_map[e] != EXPERT_SLOT_ABSENT;
            assert!(
                in_res ^ in_stg,
                "expert {e} must map to exactly one bank (res={}, stg={})",
                res_map[e],
                stg_map[e]
            );
            if in_res {
                assert_eq!(res_map[e] as usize, resident[&(e as u16)]);
            } else {
                assert_eq!(stg_map[e] as usize, staged[&(e as u16)]);
            }
        }

        // Case 2: all resident (0 staged).
        let all_res: HashMap<u16, usize> = (0..num_experts).map(|e| (e as u16, e)).collect();
        let empty: HashMap<u16, usize> = HashMap::new();
        let (res_only, stg_none) = build_expert_slot_maps_from_fn(
            num_experts,
            |id| all_res.get(&id).copied(),
            &empty,
        )
        .unwrap();
        assert!(res_only.iter().enumerate().all(|(e, &s)| s == e as u32));
        assert!(stg_none.iter().all(|&s| s == EXPERT_SLOT_ABSENT));

        // Case 3: all staged (0 resident).
        let (res_none, stg_only) = build_expert_slot_maps_from_fn(
            num_experts,
            |_| None,
            &all_res,
        )
        .unwrap();
        assert!(res_none.iter().all(|&s| s == EXPERT_SLOT_ABSENT));
        assert!(stg_only.iter().enumerate().all(|(e, &s)| s == e as u32));

        // Case 4: unmapped expert fails loudly.
        let mut incomplete = staged.clone();
        incomplete.remove(&0u16);
        assert!(
            build_expert_slot_maps_from_fn(
                num_experts,
                |id| resident.get(&id).copied(),
                &incomplete,
            )
            .is_err()
        );
    }

    #[test]
    fn parse_gpu_prefill_dispatch_env_kill_switch() {
        assert!(parse_gpu_prefill_dispatch(None));
        assert!(parse_gpu_prefill_dispatch(Some("")));
        assert!(parse_gpu_prefill_dispatch(Some("1")));
        assert!(parse_gpu_prefill_dispatch(Some("true")));
        assert!(parse_gpu_prefill_dispatch(Some("on")));
        assert!(!parse_gpu_prefill_dispatch(Some("0")));
        assert!(!parse_gpu_prefill_dispatch(Some(" 0 ")));
        assert!(!parse_gpu_prefill_dispatch(Some("false")));
        assert!(!parse_gpu_prefill_dispatch(Some("FALSE")));
        assert!(!parse_gpu_prefill_dispatch(Some("off")));
        assert!(!parse_gpu_prefill_dispatch(Some("no")));
    }

    #[test]
    fn ced_engram_step_plan_and_initial_stream_for_40k_10chunk_superchunk() {
        use CedEngramJoin as J;
        use CedEngramStart as S;

        // 40,960-token superchunk = 10 x 4,096 chunks.
        let k = 10usize;
        assert_eq!(plan_ced_engram_initial_stream_range(k, false), 0..10);
        assert_eq!(plan_ced_engram_initial_stream_range(k, true), 1..10);
        assert_eq!(plan_ced_engram_initial_stream_range(1, true), 1..1);
        assert_eq!(plan_ced_engram_initial_stream_range(0, false), 0..0);

        for c in 0..k - 1 {
            assert_eq!(
                plan_ced_engram_step(0, c, k, 2, true),
                CedEngramStepPlan {
                    join: J::FirstLayerChunk,
                    start: S::FirstLayerNextChunk,
                },
                "layer 1 chunk {c}/10"
            );
        }
        assert_eq!(
            plan_ced_engram_step(0, k - 1, k, 2, true),
            CedEngramStepPlan {
                join: J::FirstLayerChunk,
                start: S::NextLayerSuperchunk,
            }
        );
        assert_eq!(
            plan_ced_engram_step(1, 0, k, 2, true),
            CedEngramStepPlan {
                join: J::LayerSuperchunk,
                start: S::None,
            }
        );
        for c in 1..k {
            assert_eq!(
                plan_ced_engram_step(1, c, k, 2, true),
                CedEngramStepPlan {
                    join: J::None,
                    start: S::None,
                },
                "layer 14 chunk {c}/10"
            );
        }
    }

    #[test]
    fn layer_major_ced_skip_reason_allows_multimodal_when_staging_fits() {
        // Offloaded encoder layers whose cold experts fit in staging bank_slots
        // produce `None` (eligible for layer-major CED superchunks, including
        // multimodal prefills).
        let layers_ok = [(1usize, true, 64usize), (2, true, 96), (39, true, 128)];
        assert_eq!(
            evaluate_layer_major_ced_skip_reason(true, true, Some(128), layers_ok),
            None
        );

        // Missing staging pool still skips with the exact reason.
        assert_eq!(
            evaluate_layer_major_ced_skip_reason(true, true, None, layers_ok),
            Some("no prefill staging pool".to_string())
        );

        // Cold expert overflow still skips cleanly.
        let layers_overflow = [(1usize, true, 64usize), (7, true, 129)];
        assert_eq!(
            evaluate_layer_major_ced_skip_reason(
                true,
                true,
                Some(128),
                layers_overflow
            ),
            Some("layer 7 cold_experts=129 > bank_slots=128".to_string())
        );

        // Layout mismatch skips cleanly.
        let layers_bad_layout = [(4usize, false, 32usize)];
        assert_eq!(
            evaluate_layer_major_ced_skip_reason(
                true,
                true,
                Some(128),
                layers_bad_layout
            ),
            Some("layer 4 expert layout differs from staging pool".to_string())
        );

        // When CED or layer-major is disabled, no skip reason is reported.
        assert_eq!(
            evaluate_layer_major_ced_skip_reason(false, true, None, layers_ok),
            None
        );
        assert_eq!(
            evaluate_layer_major_ced_skip_reason(true, false, None, layers_ok),
            None
        );
    }

    #[test]
    fn multimodal_superchunk_splice_math_matches_chunk_outer_across_boundaries() {
        // Helper to build a realistic DeepSeek-V4.1 aligner type sequence:
        // [0] + ([1]*w + [2])*h + [3].
        let make_types = |h: usize, w: usize| -> Vec<u8> {
            let mut types = Vec::with_capacity(h * (w + 1) + 2);
            types.push(0);
            for _ in 0..h {
                types.extend(std::iter::repeat_n(1u8, w));
                types.push(2);
            }
            types.push(3);
            types
        };

        let img0_types = make_types(4, 5); // 26 tokens, 20 features — inside chunk 0
        let img1_types = make_types(8, 10); // 90 tokens, 80 features — straddles 4096 boundary!
        let img2_types = make_types(6, 7); // 50 tokens, 42 features — inside chunk 4 (tail chunk)
        let images = vec![
            VisionImageInput {
                patches_bf16: Vec::new(),
                grid_h: 12,
                grid_w: 15,
                span_start: 100,
                types: img0_types.clone(),
                content_hash: 1,
            },
            VisionImageInput {
                patches_bf16: Vec::new(),
                grid_h: 24,
                grid_w: 30,
                span_start: 4060, // [4060..4150) straddles chunk 0 [0..4096) and chunk 1 [4096..8192)
                types: img1_types.clone(),
                content_hash: 2,
            },
            VisionImageInput {
                patches_bf16: Vec::new(),
                grid_h: 18,
                grid_w: 21,
                span_start: 17_000, // inside chunk 4 [16384..17730)
                types: img2_types.clone(),
                content_hash: 3,
            },
        ];

        let total_t = 17_730usize;
        let chunk_size = 4096usize;
        let num_chunks = total_t.div_ceil(chunk_size);
        let chunk_info: Vec<(usize, usize, usize)> = (0..num_chunks)
            .map(|c| {
                let tok_start = c * chunk_size;
                let tok_end = (tok_start + chunk_size).min(total_t);
                (tok_start, tok_start, tok_end - tok_start)
            })
            .collect();
        let embed_plan = plan_ced_superchunk_embeds(&chunk_info, true);

        // Compare superchunk embed_plan chunk windows against chunk-outer windows.
        for (c, dispatch) in embed_plan.iter().enumerate() {
            let sc_start = dispatch.tok_start;
            let sc_end = dispatch.tok_start + dispatch.t_c;
            let outer_start = c * chunk_size;
            let outer_end = (outer_start + chunk_size).min(total_t);
            assert_eq!((sc_start, sc_end), (outer_start, outer_end));
            assert_eq!(
                plan_chunk_splices(&images, sc_start, sc_end),
                plan_chunk_splices(&images, outer_start, outer_end)
            );
        }

        // Verify chunk 0 gets all of img0 and the leading 36 tokens of img1.
        let c0 = plan_chunk_splices(&images, 0, 4096);
        assert_eq!(c0.len(), 2);
        assert_eq!(
            c0[0],
            ChunkSpliceSlice {
                image_idx: 0,
                types_offset: 0,
                feature_offset: 0,
                span_len: img0_types.len(),
                local_span_start: 100,
            }
        );
        assert_eq!(
            c0[1],
            ChunkSpliceSlice {
                image_idx: 1,
                types_offset: 0,
                feature_offset: 0,
                span_len: 36,
                local_span_start: 4060,
            }
        );

        // Verify chunk 1 gets the remaining 54 tokens of img1 starting at local row 0
        // with the exact feature_offset equal to count(types[..36] == 1).
        let expected_feat_off = img1_types[..36].iter().filter(|&&t| t == 1).count();
        let c1 = plan_chunk_splices(&images, 4096, 8192);
        assert_eq!(
            c1,
            vec![ChunkSpliceSlice {
                image_idx: 1,
                types_offset: 36,
                feature_offset: expected_feat_off,
                span_len: img1_types.len() - 36,
                local_span_start: 0,
            }]
        );

        // Chunks 2 and 3 have no images; chunk 4 has img2 at local offset 17000 - 16384 = 616.
        assert!(plan_chunk_splices(&images, 8192, 12_288).is_empty());
        assert!(plan_chunk_splices(&images, 12_288, 16_384).is_empty());
        assert_eq!(
            plan_chunk_splices(&images, 16_384, total_t),
            vec![ChunkSpliceSlice {
                image_idx: 2,
                types_offset: 0,
                feature_offset: 0,
                span_len: img2_types.len(),
                local_span_start: 17_000 - 16_384,
            }]
        );
    }

    #[test]
    fn dist_fast_sync_enabled_policy_and_staging_default() {
        // Enabled on macOS for 1..=256 unless BF_DIST_FAST_SYNC=0.
        assert!(dist_fast_sync_enabled_for(1, None, true));
        assert!(dist_fast_sync_enabled_for(16, None, true));
        assert!(dist_fast_sync_enabled_for(256, None, true));
        assert!(dist_fast_sync_enabled_for(16, Some("1"), true));
        assert!(!dist_fast_sync_enabled_for(1, Some("0"), true));
        assert!(!dist_fast_sync_enabled_for(16, Some("0"), true));
        assert!(!dist_fast_sync_enabled_for(0, None, true));
        assert!(!dist_fast_sync_enabled_for(257, None, true));
        assert!(!dist_fast_sync_enabled_for(4096, None, true));

        // Disabled on non-macOS targets.
        assert!(!dist_fast_sync_enabled_for(1, None, false));
        assert!(!dist_fast_sync_enabled_for(16, Some("1"), false));

        if std::env::var("BF_DIST_FAST_SYNC_MAX_ITERS").is_err() {
            assert_eq!(dist_fast_sync_max_iters(), DIST_FAST_SYNC_DEFAULT_MAX_ITERS);
        }

        // `release_prefill_staging()` keeps the warm staging pool by default
        // unless `BF_DROP_PREFILL_STAGING=1` is explicitly set.
        if std::env::var("BF_DROP_PREFILL_STAGING").ok().as_deref() != Some("1") {
            assert!(!drop_prefill_staging_enabled());
        }

        // Runtime override `Some(false)` always disables Fast-Sync.
        assert!(!dist_fast_sync_enabled_with_override(1, Some(false)));
        assert!(!dist_fast_sync_enabled_with_override(16, Some(false)));
        assert!(!dist_fast_sync_enabled_with_override(0, Some(true)));
        assert!(!dist_fast_sync_enabled_with_override(257, Some(true)));
        assert_eq!(
            dist_fast_sync_enabled_with_override(16, Some(true)),
            cfg!(target_os = "macos")
        );
    }

    #[test]
    fn gather_to_rank0_logits_slices_single_and_multi_row_one_way() {
        use std::sync::Arc;
        use bf_rdma::{CollectiveGroup, InProcessGroup};

        let (g0, g1) = InProcessGroup::pair();
        let shard0 = super::super::shard::ShardConfig::new(0, 2, 2, 4).unwrap();
        let shard1 = super::super::shard::ShardConfig::new(1, 2, 2, 4).unwrap();
        let dist0 = DistributedContext::new(shard0, Arc::new(g0) as Arc<dyn CollectiveGroup>).unwrap();
        let dist1 = DistributedContext::new(shard1, Arc::new(g1) as Arc<dyn CollectiveGroup>).unwrap();

        let local_vocab = 4usize;
        let vocab = 8usize;

        // 1) Single-row zero-copy fast path (`out_rows == 1`, `dst_row_off == 1`).
        let r0_row = vec![1.0f32, 2.0, 3.0, 4.0];
        let r1_row = vec![10.0f32, 20.0, 30.0, 40.0];
        let (full0, full1) = std::thread::scope(|s| {
            let d0 = dist0.clone();
            let d1 = dist1.clone();
            let s0 = r0_row.clone();
            let s1 = r1_row.clone();
            let h0 = s.spawn(move || {
                let mut full = vec![-1.0f32; 2 * vocab];
                gather_to_rank0_logits_slices(&d0, &s0, &mut full, 1, 1, local_vocab, vocab)
                    .unwrap();
                full
            });
            let h1 = s.spawn(move || {
                let mut full = vec![-99.0f32; 2 * vocab];
                gather_to_rank0_logits_slices(&d1, &s1, &mut full, 1, 1, local_vocab, vocab)
                    .unwrap();
                full
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert_eq!(&full0[..vocab], &[-1.0f32; 8]);
        assert_eq!(&full0[vocab..2 * vocab], &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]);
        // Rank 1 never receives Rank 0's logits and its buffer stays untouched!
        assert!(full1.iter().all(|&v| v == -99.0));

        // 2) Multi-row scatter path (`out_rows == 3`, `dst_row_off == 2`).
        let out_rows = 3usize;
        let r0_multi: Vec<f32> = (0..out_rows * local_vocab).map(|i| i as f32).collect();
        let r1_multi: Vec<f32> = (0..out_rows * local_vocab)
            .map(|i| 100.0 + i as f32)
            .collect();
        let (m0, m1) = std::thread::scope(|s| {
            let d0 = dist0.clone();
            let d1 = dist1.clone();
            let s0 = r0_multi.clone();
            let s1 = r1_multi.clone();
            let h0 = s.spawn(move || {
                let mut full = vec![-2.0f32; 5 * vocab];
                gather_to_rank0_logits_slices(&d0, &s0, &mut full, 2, out_rows, local_vocab, vocab)
                    .unwrap();
                full
            });
            let h1 = s.spawn(move || {
                let mut full = vec![-77.0f32; 5 * vocab];
                gather_to_rank0_logits_slices(&d1, &s1, &mut full, 2, out_rows, local_vocab, vocab)
                    .unwrap();
                full
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(m0[..2 * vocab].iter().all(|&v| v == -2.0));
        for row in 0..out_rows {
            let base = (2 + row) * vocab;
            let expected_r0: Vec<f32> =
                (row * local_vocab..(row + 1) * local_vocab).map(|i| i as f32).collect();
            let expected_r1: Vec<f32> = (row * local_vocab..(row + 1) * local_vocab)
                .map(|i| 100.0 + i as f32)
                .collect();
            assert_eq!(&m0[base..base + local_vocab], expected_r0.as_slice());
            assert_eq!(&m0[base + local_vocab..base + vocab], expected_r1.as_slice());
        }
        assert!(m1.iter().all(|&v| v == -77.0));
    }

    #[test]
    fn resolve_prealloc_ced_chunks_respects_defaults_kill_switch_and_guards() {
        // Default production offloaded model (40 layers, prefill staging present): 5 chunks.
        assert_eq!(
            resolve_prealloc_ced_chunks(None, None, 40, true),
            DEFAULT_PREALLOC_CED_CHUNKS
        );
        // Kill-switch BF_PREALLOC_CED_SCRATCH=0 disables pre-allocation.
        assert_eq!(resolve_prealloc_ced_chunks(Some("0"), None, 40, true), 0);
        assert_eq!(resolve_prealloc_ced_chunks(Some(" 0 "), Some("8"), 40, true), 0);
        assert_eq!(
            resolve_prealloc_ced_chunks(Some("1"), None, 40, true),
            DEFAULT_PREALLOC_CED_CHUNKS
        );
        // Explicit chunk override and clamping.
        assert_eq!(resolve_prealloc_ced_chunks(None, Some("0"), 40, true), 0);
        assert_eq!(resolve_prealloc_ced_chunks(None, Some("3"), 40, true), 3);
        assert_eq!(resolve_prealloc_ced_chunks(None, Some(" 8 "), 40, true), 8);
        assert_eq!(
            resolve_prealloc_ced_chunks(None, Some("999"), 40, true),
            MAX_PREALLOC_CED_CHUNKS
        );
        assert_eq!(
            resolve_prealloc_ced_chunks(None, Some("bad"), 40, true),
            DEFAULT_PREALLOC_CED_CHUNKS
        );
        // Skipped automatically on synthetic tiny models (< 8 layers) or when
        // prefill_staging is absent.
        assert_eq!(resolve_prealloc_ced_chunks(None, None, 0, true), 0);
        assert_eq!(resolve_prealloc_ced_chunks(None, None, 4, true), 0);
        assert_eq!(resolve_prealloc_ced_chunks(None, None, 7, true), 0);
        assert_eq!(resolve_prealloc_ced_chunks(None, None, 8, true), 5);
        assert_eq!(resolve_prealloc_ced_chunks(None, None, 40, false), 0);
    }

    #[test]
    fn resolve_engram_cache_rows_expands_on_distributed_headroom_and_honors_env() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let bpr = ENGRAM_CACHE_BYTES_PER_ROW;

        // Single-node preserves existing DEFAULT_ENGRAM_CACHE_ROWS even with huge RAM.
        assert_eq!(
            resolve_engram_cache_rows(false, 96 * GIB, None, bpr),
            DEFAULT_ENGRAM_CACHE_ROWS
        );
        // Distributed with tight RAM (< 32 GiB free) preserves existing default.
        assert_eq!(
            resolve_engram_cache_rows(true, 31 * GIB, None, bpr),
            DEFAULT_ENGRAM_CACHE_ROWS
        );
        // Distributed with 32 GiB free -> 25% = 8 GiB total -> 4 GiB per table.
        assert_eq!(
            resolve_engram_cache_rows(true, 32 * GIB, None, bpr),
            ((4 * GIB) / bpr as u64) as usize
        );
        // Distributed with 90 GiB free (2x 256 GB M5U) -> capped at 16 GiB total -> 8 GiB/table (~30M rows).
        let m5u_rows = resolve_engram_cache_rows(true, 90 * GIB, None, bpr);
        assert_eq!(m5u_rows, ((8 * GIB) / bpr as u64) as usize);
        assert!(m5u_rows > 30_000_000 && m5u_rows < 33_000_000);
        // Explicit BF_ENGRAM_CACHE_MIB honored directly on both single-node and distributed.
        let explicit_mib = 2048usize; // 2 GiB total -> 1 GiB/table
        assert_eq!(
            resolve_engram_cache_rows(false, 0, Some(explicit_mib), bpr),
            ((1 * GIB) / bpr as u64) as usize
        );
        assert_eq!(
            resolve_engram_cache_rows(true, 90 * GIB, Some(explicit_mib), bpr),
            ((1 * GIB) / bpr as u64) as usize
        );
        // Explicit 0 disables cache; zero bytes_per_row is safe.
        assert_eq!(resolve_engram_cache_rows(true, 90 * GIB, Some(0), bpr), 0);
        assert_eq!(resolve_engram_cache_rows(true, 90 * GIB, Some(1024), 0), 0);
    }

    #[test]
    fn parallel_dspark_enabled_checks_world_size_and_env() {
        assert!(!parallel_dspark_enabled_for(0, None));
        assert!(!parallel_dspark_enabled_for(1, None));
        assert!(parallel_dspark_enabled_for(2, None));
        assert!(parallel_dspark_enabled_for(4, None));
        assert!(parallel_dspark_enabled_for(2, Some("1")));
        assert!(!parallel_dspark_enabled_for(2, Some("0")));
        assert!(!parallel_dspark_enabled_for(2, Some(" 0 ")));
        // Public entrypoint for single-rank is always false regardless of env.
        assert!(!parallel_dspark_enabled(1));
    }

    #[test]
    fn live_rebalancer_donor_first_plan_respects_zero_net_ram_and_floor() {
        let t0 = std::time::Instant::now();
        let cfg = LiveRebalanceConfig {
            enabled: true,
            interval: std::time::Duration::from_secs(60),
            max_shift: 16,
            max_total_moved: 96,
            min_misses: 128,
        };
        let mut ctrl = LiveRebalanceController::new_at(cfg, t0);
        let caps = vec![256usize, 256, 256, 256];
        let misses = vec![0u64, 0, 200, 300];
        // Too early -> no plan.
        assert!(ctrl
            .plan_rebalance_at(t0 + std::time::Duration::from_secs(30), &caps, &misses, 384, 192)
            .is_none());
        // After interval -> donor-first zero-net-RAM plan.
        let plan = ctrl
            .plan_rebalance_at(t0 + std::time::Duration::from_secs(65), &caps, &misses, 384, 192)
            .expect("expected live rebalance plan");
        assert!(plan.total_moved > 0);
        assert!(!plan.donors.is_empty());
        assert!(!plan.recipients.is_empty());
        assert_eq!(
            plan.next_capacities.iter().sum::<usize>(),
            caps.iter().sum::<usize>()
        );
        assert!(plan.next_capacities.iter().all(|&c| c >= 192 && c <= 384));
        // Second call immediately with same misses -> no-op.
        assert!(ctrl
            .plan_rebalance_at(t0 + std::time::Duration::from_secs(130), &plan.next_capacities, &misses, 384, 192)
            .is_none());
    }
}
