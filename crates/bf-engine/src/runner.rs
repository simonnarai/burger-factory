//! Inference runner, Metal-backed DeepSeek-V4.1 execution, and continuous
//! batching [`InferenceEngine`].

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bf_cache::{ImageSpan, SsdBlockStore};
use bf_metal::{Buffer, CommandQueue, Device};
use bf_offload::EngramHasher;
use bf_models::deepseek_v41::model::bytemuck;
use bf_models::deepseek_v41::model::{
    PrefillCedMode, TreeVerifyInput,
    compute_engram_rows_for_chunk_with_image_mask,
    winning_path_is_contiguous_prefix,
};
use bf_models::deepseek_v41::{
    AsResidencyPlan, DeepSeekV41Model, DistributedContext, DSparkCache, DSparkDrafter,
    DSparkSamplingConfig, ForwardOutput, LayerExpertStorage, LayerKvCache,
    SingleStreamDraftResult, SparseTargetRows, StochasticTargetFilter, VisionImageInput,
};
use bf_models::deepseek_v41::kernels::RESIDUAL_SAMPLE_Q_MAX;
use bf_spec::{
    BlockVerifyDecision, ContextCopyProposer, MissAwareDepthTracker,
    SupportTargetP, build_free_sibling_tree_sampled,
    decide_tree_stochastic_from_support, normalized_draft_q_row,
    verify_block_exact_from_support, verify_tree_stochastic_sparse,
};
use bf_spec::tree_verify::should_use_tree_verify_for_q0;
use bf_tokenizer::{BfTokenizer, StreamingDetokenizer};
use bf_weights::DeepSeekV41TextConfig;

use crate::sampling::{
    Rng, SamplingParams, is_untruncated_softmax, sample_greedy, sample_token,
};
use crate::scheduler::{
    BatchPlan, ContinuousScheduler, DecodeSlice, FinishReason, PrefillSlice, RequestId,
    ScheduledRequest, SchedulerConfig,
};
use crate::spec_runner::{
    DSPARK_SURVIVE_FLOOR, DSPARK_TOKEN_FLOOR, SpecConfig, SpecController,
    SpecRoundResult, SpecStats, hybrid_copy_tail_conf_threshold, spec_tree_enabled,
};
use crate::distributed::{
    RaggedBatchItem, StepCommand, broadcast_step_command, decode_single_stream_draft_result,
    gather_draft_result_from_rank1,
};
use crate::prefix_kv::{
    DSparkCacheSnapshot, LayerKvSnapshot, PREFIX_BLOCK_TOKENS, PrefixKvSnapshot,
    PrefixKvStats, PrefixKvStore, common_safe_prefix_len, image_spans_for_prefix,
};
use crate::{EngineError, Result};

/// Save intermediate prefill prefix snapshots every 32K tokens instead of on
/// every 64-token block boundary (a multiple of both [`PREFIX_BLOCK_TOKENS`]
/// and the default 4096-token prefill chunk).
const INTERMEDIATE_PREFIX_SNAPSHOT_STRIDE: usize = 32_768;
const _: () = assert!(INTERMEDIATE_PREFIX_SNAPSHOT_STRIDE % PREFIX_BLOCK_TOKENS == 0);
const _: () = assert!(INTERMEDIATE_PREFIX_SNAPSHOT_STRIDE % 4096 == 0);
/// Maximum requests per fused ragged verify call supported by the model.
const MAX_FUSED_VERIFY_REQUESTS: usize = 8;
/// Maximum rows per fused ragged verify call. `DeepSeekV41Model`'s ragged
/// batch path hard-caps `total_rows` at 16 and its NAX decode kernels are
/// tuned for `t <= 16`; larger runner cohorts are split into fused chunks.
pub(crate) const MAX_FUSED_VERIFY_ROWS: usize = 16;
/// Maximum rows supported by the reusable softmax-normalization scratch.
const SOFTMAX_NORM_MAX_ROWS: usize = 32;
/// Maximum suffix-matched context-copy tokens appended to a full, high-tail-
/// confidence greedy DSpark draft.
const HYBRID_COPY_MAX_EXTRA: usize = 3;

/// Kill switch for hybrid DSpark + context-copy tail extension
/// (`BF_HYBRID_COPY=0` disables it).
fn hybrid_copy_enabled() -> bool {
    match std::env::var("BF_HYBRID_COPY") {
        Ok(value) => {
            let value = value.trim();
            !(value == "0"
                || value.eq_ignore_ascii_case("false")
                || value.eq_ignore_ascii_case("off"))
        }
        Err(_) => true,
    }
}

/// Optional `BF_SPEC_TREE_MAX_NODES` override for the free-sibling tree size.
fn spec_tree_max_nodes_override() -> Option<usize> {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("BF_SPEC_TREE_MAX_NODES")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
    })
}

/// Optional `BF_SPEC_TREE_MIN_EV` override for the sibling expected-yield floor.
fn spec_tree_min_ev_override() -> Option<f32> {
    static OVERRIDE: OnceLock<Option<f32>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("BF_SPEC_TREE_MIN_EV")
            .ok()
            .and_then(|value| value.trim().parse::<f32>().ok())
            .filter(|value| value.is_finite() && *value >= 0.0)
    })
}

/// Default minimum normalized 2nd-best candidate probability in `q[0]`
/// required to enter free-sibling tree verification (positive-EV gate).
const DEFAULT_SPEC_TREE_MIN_ALT_PROB: f32 = 0.25;

/// Minimum normalized 2nd-best candidate probability in `q[0]` required before
/// attaching more than one extra sibling node.
const SPEC_TREE_MULTI_EXTRA_MIN_ALT_PROB: f32 = 0.35;

/// Parse `BF_SPEC_TREE_MIN_ALT_PROB` (`None`/invalid -> default `0.25`;
/// `0.0` restores the legacy `bf-spec` gate).
fn parse_spec_tree_min_alt_prob(raw: Option<&str>) -> f32 {
    raw.and_then(|value| value.trim().parse::<f32>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(DEFAULT_SPEC_TREE_MIN_ALT_PROB)
}

/// `BF_SPEC_TREE_MIN_ALT_PROB` threshold for the history-only `q[0]`
/// 2nd-best probability gate (default `0.25`).
fn spec_tree_min_alt_prob() -> f32 {
    static THRESH: OnceLock<f32> = OnceLock::new();
    *THRESH.get_or_init(|| {
        parse_spec_tree_min_alt_prob(
            std::env::var("BF_SPEC_TREE_MIN_ALT_PROB").ok().as_deref(),
        )
    })
}

/// Normalized 2nd-best candidate probability in `q[0]` (`0.0` when fewer than
/// two distinct positive-weight tokens exist). Depends strictly on `q[0]`,
/// never on any sampled draft token (`TVD = 0`).
fn q0_second_best_prob(primary_q: &bf_spec::SparseDraftQ) -> f32 {
    let (Some(ids), Some(probs)) =
        (primary_q.ids.first(), primary_q.probs.first())
    else {
        return 0.0;
    };
    let n = ids.len().min(probs.len());
    if n < 2 {
        return 0.0;
    }
    let mut merged: Vec<(u32, f64)> = Vec::with_capacity(n);
    for (&id, &p) in ids[..n].iter().zip(probs[..n].iter()) {
        if !p.is_finite() || p <= 0.0 {
            continue;
        }
        if let Some((_, existing)) = merged.iter_mut().find(|(tid, _)| *tid == id) {
            *existing += p;
        } else {
            merged.push((id, p));
        }
    }
    if merged.len() < 2 {
        return 0.0;
    }
    let total: f64 = merged.iter().map(|&(_, p)| p).sum();
    if total <= 0.0 || !total.is_finite() {
        return 0.0;
    }
    let mut best = 0.0f64;
    let mut second = 0.0f64;
    for &(_, p) in &merged {
        let np = p / total;
        if np >= best {
            second = best;
            best = np;
        } else if np > second {
            second = np;
        }
    }
    second as f32
}

/// Positive-EV history-only gate deciding whether `q[0]` enters tree
/// verification. Depends exclusively on `q[0]` and configuration (never on a
/// sampled draft token), preserving exact marginal fidelity (`TVD = 0`).
fn should_enter_tree_verify_for_q0(
    primary_q: &bf_spec::SparseDraftQ,
    tree_cfg: &bf_spec::FreeSiblingTreeConfig,
    min_alt_prob: f32,
) -> bool {
    should_use_tree_verify_for_q0(std::slice::from_ref(primary_q), tree_cfg)
        && q0_second_best_prob(primary_q) >= min_alt_prob
}

fn hybrid_copy_max_extra(
    history_len: usize,
    draft_len: usize,
    remaining_max_tokens: usize,
    max_seq_len: usize,
    total_batch_rows: usize,
) -> usize {
    let verify_rows = 1 + draft_len;
    let row_budget_remaining =
        MAX_FUSED_VERIFY_ROWS.saturating_sub(total_batch_rows);
    let token_budget_remaining =
        remaining_max_tokens.saturating_sub(verify_rows);
    let seq_budget_remaining =
        max_seq_len.saturating_sub(history_len.saturating_add(verify_rows));
    row_budget_remaining
        .min(token_budget_remaining)
        .min(seq_budget_remaining)
        .min(HYBRID_COPY_MAX_EXTRA)
}

/// Minimum number of DSpark draft steps kept by the proposal-step ceiling.
const DSPARK_MIN_PROPOSE_STEPS: usize = 3;

/// Smoothing factor for the per-request planned DSpark depth EMA.
const DSPARK_DEPTH_EMA_ALPHA: f32 = 0.25;

/// Safe draft-step ceiling for one DSpark proposal call.
///
/// `cur_depth` is the request's smoothed planned draft depth. The ceiling
/// never drops below three draft steps (so shallow `d1..d3` proposals are
/// never starved) and always allows one step of upward growth (`cur_depth + 1`)
/// so acceptance can recover to deeper drafts. The caller's `max_drafts` upper
/// bound is always respected, including budgets below three.
pub fn effective_dspark_propose_cap(max_drafts: usize, cur_depth: usize) -> usize {
    if max_drafts == 0 {
        return 0;
    }
    max_drafts.min(cur_depth.saturating_add(1).max(DSPARK_MIN_PROPOSE_STEPS))
}

/// Incremental generation output for one request.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationDelta {
    pub request_id: RequestId,
    pub token_ids: Vec<u32>,
    pub text: String,
    pub finished: Option<FinishReason>,
    pub stats: Option<GenerationStats>,
}

impl GenerationDelta {
    /// Create an empty delta for `request_id`.
    pub fn new(request_id: RequestId) -> Self {
        Self {
            request_id,
            token_ids: Vec::new(),
            text: String::new(),
            finished: None,
            stats: None,
        }
    }

    /// Whether this delta carries no tokens, text, or terminal marker.
    pub fn is_empty(&self) -> bool {
        self.token_ids.is_empty() && self.text.is_empty() && self.finished.is_none()
    }
}

/// Per-request speculative decoding telemetry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestSpecTelemetry {
    pub spec_steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub depth_drafted: [u64; 8],
    pub depth_accepted: [u64; 8],
    pub copy_cycles: u64,
    pub copy_drafted: u64,
    pub copy_accepted: u64,
    pub sparse_exact_steps: u64,
    pub dense_fallback_steps: u64,
    pub sparse_partial_fallback_steps: u64,
    pub tree_cycles: u64,
    pub tree_extra_nodes: u64,
    pub tree_rescues: u64,
    pub draft_secs: f64,
    pub verify_secs: f64,
    pub rollback_secs: f64,
}

/// Final statistics for a completed request.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub prompt_tps: f64,
    pub generation_tps: f64,
    pub spec_stats: SpecStats,
    pub spec_telemetry: RequestSpecTelemetry,
    pub tree_cycles: u64,
    pub tree_extra_nodes: u64,
    pub tree_rescues: u64,
}

impl Default for GenerationStats {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            prefill_secs: 0.0,
            decode_secs: 0.0,
            prompt_tps: 0.0,
            generation_tps: 0.0,
            spec_stats: SpecStats::default(),
            spec_telemetry: RequestSpecTelemetry::default(),
            tree_cycles: 0,
            tree_extra_nodes: 0,
            tree_rescues: 0,
        }
    }
}

/// Completed result of [`InferenceEngine::generate_blocking`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationResult {
    pub request_id: RequestId,
    pub token_ids: Vec<u32>,
    pub text: String,
    pub finish_reason: FinishReason,
    pub stats: GenerationStats,
}

/// Optional real-time lifecycle sink for server telemetry endpoints
/// (`/api/status`, `/admin/api/activity`). Implementations must never block.
pub trait EngineTelemetrySink: Send + Sync {
    fn on_request_queued(&self, _id: RequestId, _prompt_tokens: usize, _max_tokens: usize) {}
    fn on_waiting_order(&self, _waiting_ids: &[RequestId]) {}
    fn on_prefill_started(
        &self,
        _id: RequestId,
        _prompt_tokens: usize,
        _cached_tokens: usize,
        _max_tokens: usize,
    ) {
    }
    fn on_prefill_progress(
        &self,
        _id: RequestId,
        _processed_tokens: usize,
        _new_tokens_done: usize,
        _elapsed_secs: f64,
    ) {
    }
    fn on_prefill_finished(
        &self,
        _id: RequestId,
        _prompt_tokens: usize,
        _cached_tokens: usize,
        _prefill_secs: f64,
    ) {
    }
    fn on_decode_progress(&self, _id: RequestId, _generated_tokens: usize, _elapsed_secs: f64) {}
    fn on_request_finished(&self, _id: RequestId, _stats: &GenerationStats, _aborted: bool) {}
}

/// Output of a stochastic sparse verification forward pass.
///
/// [`StochasticVerifyOutput::Sparse`] carries exact top-p nucleus support rows
/// extracted on the GPU, plus exact host-CPU fallback rows for any individual
/// non-exact rows, so callers never need to read the full dense logits buffer.
/// [`StochasticVerifyOutput::Dense`] is the lossless fallback when no sparse
/// target rows were produced.
#[derive(Debug, Clone, PartialEq)]
pub enum StochasticVerifyOutput {
    /// Sparse per-row target distributions (`p_0..=p_k`).
    Sparse(bf_spec::SparseTargetP),
    /// Dense per-row logits (`[rows][vocab]`).
    Dense(Vec<Vec<f32>>),
}

/// Output of a speculative-tree verification forward pass.
pub struct TreeVerifyForwardResult {
    /// Exact sparse per-node target distributions (one row per tree node in
    /// topological order).
    pub target_sparse: Option<bf_spec::SparseTargetP>,
    /// Dense per-node target logits (`[nodes][vocab]`) used when sparse rows
    /// are unavailable.
    pub dense_logits: Option<Vec<Vec<f32>>>,
    /// Captured DSpark hidden states `[nodes, cols]` BF16 for the tree rows.
    pub dspark_hidden: Option<Buffer>,
    pub dspark_hidden_rows: usize,
    pub dspark_hidden_cols: usize,
    /// Number of rows reconstructed from host dense-logit fallback.
    pub partial_fallback_rows: usize,
}

/// Outcome of a backend-side GPU-assisted untruncated-softmax linear
/// verification round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UntruncatedSoftmaxVerifyOutcome {
    /// Number of leading draft tokens accepted.
    pub accepted: usize,
    /// Replacement token after the rejected position, or bonus token.
    pub bonus_token: u32,
    /// Number of rows that used the single-row CPU FP64 fallback (`0` or `1`).
    pub partial_fallback_rows: usize,
}

/// Outcome of a backend-side GPU-assisted untruncated-softmax tree
/// verification round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UntruncatedSoftmaxTreeOutcome {
    /// Winning root-to-node path (starts at node `0`).
    pub winning_path: Vec<usize>,
    /// Replacement or bonus token sampled from the stop node.
    pub bonus_token: u32,
    /// Number of rows that used the single-row CPU FP64 fallback (`0` or `1`).
    pub partial_fallback_rows: usize,
}

/// One request in a ragged untruncated-softmax verification batch.
#[derive(Debug, Clone)]
pub struct UntruncatedSoftmaxBatchItem {
    pub request_id: RequestId,
    pub forward_tokens: Vec<u32>,
    pub draft_tokens: Vec<u32>,
    pub draft_q: Option<bf_spec::SparseDraftQ>,
    pub start_pos: usize,
    pub capture_dspark: bool,
    pub params: SamplingParams,
    /// `k` backward-decision uniforms for the drafted block.
    pub uniforms: Vec<f64>,
    /// Final replacement/bonus token sampling uniform.
    pub bonus_uniform: f64,
}

/// One single-token decode request in an untruncated-softmax batch.
#[derive(Debug, Clone, Copy)]
pub struct UntruncatedDecodeRequest {
    pub request_id: RequestId,
    pub token: u32,
    pub start_pos: usize,
    pub temperature: f32,
    pub uniform: f64,
}

enum SingleVerifyTarget {
    Greedy(Vec<u32>),
    Sparse(bf_spec::SparseTargetP),
    Dense(Vec<Vec<f32>>),
    UntruncatedBlock(UntruncatedSoftmaxVerifyOutcome),
    UntruncatedTree(UntruncatedSoftmaxTreeOutcome),
}

/// Synchronous model backend abstraction used by [`InferenceEngine`].
pub trait ModelBackend {
    /// Vocabulary size of the target model.
    fn vocab_size(&self) -> usize;

    /// Allocate an empty KV cache for `request_id`.
    fn create_kv_cache(&mut self, request_id: RequestId, max_seq_len: usize) -> Result<()>;

    /// Release all cache state for `request_id`.
    fn drop_kv_cache(&mut self, request_id: RequestId);

    /// Roll back a request's KV cache to `new_len` processed tokens.
    fn rollback_kv_cache(&mut self, request_id: RequestId, new_len: usize) -> Result<()>;

    /// Restore `request_id`'s cache state from the longest cached token prefix
    /// of `prompt_tokens`. Returns the restored prefix length, or `0` on a
    /// miss. A hit is always strictly shorter than `prompt_tokens.len()`.
    fn try_restore_prefix(
        &mut self,
        request_id: RequestId,
        prompt_tokens: &[u32],
    ) -> Result<usize> {
        let _ = (request_id, prompt_tokens);
        Ok(0)
    }

    /// Image-aware variant of [`ModelBackend::try_restore_prefix`].
    fn try_restore_prefix_with_images(
        &mut self,
        request_id: RequestId,
        prompt_tokens: &[u32],
        image_spans: &[ImageSpan],
    ) -> Result<usize> {
        let _ = image_spans;
        self.try_restore_prefix(request_id, prompt_tokens)
    }

    /// Snapshot `request_id`'s current cache state for `tokens`.
    fn save_prefix_snapshot(&mut self, request_id: RequestId, tokens: &[u32]) {
        let _ = (request_id, tokens);
    }

    /// Image-aware variant of [`ModelBackend::save_prefix_snapshot`].
    fn save_prefix_snapshot_with_images(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        image_spans: &[ImageSpan],
    ) {
        let _ = image_spans;
        self.save_prefix_snapshot(request_id, tokens);
    }

    /// Whether this backend persists prefix KV snapshots.
    ///
    /// Finish-time snapshotting can skip forwarding the final generated token
    /// (and the snapshot copy itself) when prefix caching is disabled.
    fn prefix_cache_enabled(&self) -> bool {
        false
    }

    /// Forward `tokens` at `start_pos`, returning `[tokens.len()][vocab]` logits.
    fn forward_logits(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Vec<Vec<f32>>>;

    /// Multimodal prefill variant of [`ModelBackend::forward_logits`].
    ///
    /// `images` carry `span_start` offsets relative to `tokens`. Backends
    /// without native vision support fall back to the text-only path.
    fn forward_logits_with_images(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let _ = images;
        self.forward_logits(request_id, tokens, start_pos, capture_dspark)
    }

    /// Prefill variant of [`ModelBackend::forward_logits`] returning only the
    /// final token's `[vocab]` logit row.
    fn forward_prefill_last_logit(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Option<Vec<f32>>> {
        Ok(self
            .forward_logits(request_id, tokens, start_pos, capture_dspark)?
            .pop())
    }

    /// Prefill variant that may skip the decoder half of the model on
    /// intermediate chunks (`skip_decoder = true`).
    fn forward_prefill_ced(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
        skip_decoder: bool,
    ) -> Result<Option<Vec<f32>>> {
        let _ = skip_decoder;
        self.forward_prefill_last_logit(
            request_id,
            tokens,
            start_pos,
            capture_dspark,
        )
    }

    /// Prefill variant of [`ModelBackend::forward_prefill_ced`] that also
    /// passes the next chunk's prompt tokens as a lookahead hint for
    /// cross-chunk Engram prefetch. Backends without lookahead support ignore
    /// `next_tokens` and delegate to [`ModelBackend::forward_prefill_ced`].
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_ced_with_lookahead(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        next_tokens: Option<&[u32]>,
        start_pos: usize,
        capture_dspark: bool,
        skip_decoder: bool,
    ) -> Result<Option<Vec<f32>>> {
        let _ = next_tokens;
        self.forward_prefill_ced(
            request_id,
            tokens,
            start_pos,
            capture_dspark,
            skip_decoder,
        )
    }

    /// Sliding-window length usable as the CED decoder-tail guard, when this
    /// backend supports CED prefill acceleration.
    fn ced_sliding_window(&self) -> Option<usize> {
        None
    }

    /// Multimodal prefill variant of
    /// [`ModelBackend::forward_prefill_last_logit`].
    fn forward_prefill_last_logit_with_images(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Option<Vec<f32>>> {
        Ok(self
            .forward_logits_with_images(
                request_id,
                tokens,
                images,
                start_pos,
                capture_dspark,
            )?
            .pop())
    }

    /// Multimodal CED-accelerated prefill variant of
    /// [`ModelBackend::forward_prefill_ced_with_lookahead`].
    ///
    /// Backends without multimodal CED support ignore `next_tokens` and
    /// `skip_decoder` and delegate to
    /// [`ModelBackend::forward_prefill_last_logit_with_images`].
    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_ced_with_images_and_lookahead(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        next_tokens: Option<&[u32]>,
        start_pos: usize,
        capture_dspark: bool,
        skip_decoder: bool,
    ) -> Result<Option<Vec<f32>>> {
        let _ = (next_tokens, skip_decoder);
        self.forward_prefill_last_logit_with_images(
            request_id,
            tokens,
            images,
            start_pos,
            capture_dspark,
        )
    }

    /// Forward one token for each of several independent decode requests in a
    /// single fused call. Backends without fused support fall back to
    /// sequential [`ModelBackend::forward_logits`] calls.
    fn forward_logits_batch(
        &mut self,
        requests: &[(RequestId, u32, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(requests.len());
        for &(id, tok, start_pos) in requests {
            let logits = self.forward_logits(id, &[tok], start_pos, false)?;
            out.push(logits.into_iter().next().unwrap_or_default());
        }
        Ok(out)
    }

    /// Install or clear an optional progress callback fired after each internal
    /// prefill chunk completes: `(tokens_done_in_call, elapsed_secs_in_call)`.
    fn set_prefill_progress_cb(
        &mut self,
        _cb: Option<std::sync::Arc<dyn Fn(usize, f64) + Send + Sync>>,
    ) {
    }

    /// Verify ragged multi-token speculative batches for several requests in
    /// one fused call. Returns per-request `[rows][vocab]` logits.
    ///
    /// Backends without fused ragged support fall back to sequential
    /// [`ModelBackend::forward_logits`] calls.
    fn forward_verify_batch(
        &mut self,
        requests: &[(RequestId, Vec<u32>, usize)],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let mut out = Vec::with_capacity(requests.len());
        for (id, tokens, start_pos) in requests {
            out.push(self.forward_logits(*id, tokens, *start_pos, true)?);
        }
        Ok(out)
    }

    /// Whether this backend provides native GPU greedy-token fast paths.
    fn supports_greedy_tokens(&self) -> bool {
        false
    }

    /// Forward `tokens` at `start_pos` and return greedy argmax tokens only.
    fn forward_tokens_greedy(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Vec<u32>> {
        let logits =
            self.forward_logits(request_id, tokens, start_pos, capture_dspark)?;
        Ok(logits.iter().map(|row| sample_greedy(row)).collect())
    }

    /// Multimodal greedy prefill variant of [`ModelBackend::forward_tokens_greedy`].
    fn forward_tokens_greedy_with_images(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Vec<u32>> {
        let logits = self.forward_logits_with_images(
            request_id,
            tokens,
            images,
            start_pos,
            capture_dspark,
        )?;
        Ok(logits.iter().map(|row| sample_greedy(row)).collect())
    }

    /// Batched greedy decode returning one argmax token per request.
    fn forward_logits_batch_greedy(
        &mut self,
        requests: &[(RequestId, u32, usize)],
    ) -> Result<Vec<u32>> {
        let logits = self.forward_logits_batch(requests)?;
        Ok(logits.iter().map(|row| sample_greedy(row)).collect())
    }

    /// Batched greedy verify returning one argmax token per verify row.
    fn forward_verify_batch_greedy(
        &mut self,
        requests: &[(RequestId, Vec<u32>, usize)],
    ) -> Result<Vec<Vec<u32>>> {
        let logits = self.forward_verify_batch(requests)?;
        Ok(logits
            .iter()
            .map(|rows| rows.iter().map(|row| sample_greedy(row)).collect())
            .collect())
    }

    /// Propose up to `max_draft` DSpark draft tokens after `anchor`.
    ///
    /// Returns `(draft_tokens, draft_probs, confidences)` when DSpark is
    /// available, or `None` when the backend has no drafter.
    fn propose_dspark(
        &mut self,
        request_id: RequestId,
        anchor: u32,
        max_draft: usize,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>>;

    /// Propose up to `max_draft` DSpark draft tokens after `anchor`, optionally
    /// skipping probability computation when the verifier is greedy.
    fn propose_dspark_with_mode(
        &mut self,
        request_id: RequestId,
        anchor: u32,
        max_draft: usize,
        need_probs: bool,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
        let _ = need_probs;
        self.propose_dspark(request_id, anchor, max_draft)
    }

    /// Batched DSpark draft proposal for multiple concurrent decode requests.
    /// Default implementation delegates per-request to [`Self::propose_dspark`].
    #[allow(clippy::type_complexity)]
    fn propose_dspark_batch(
        &mut self,
        requests: &[(RequestId, u32, usize, bool)],
    ) -> Result<Vec<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>>> {
        let mut out = Vec::with_capacity(requests.len());
        for &(id, anchor, max_drafts, need_probs) in requests {
            out.push(self.propose_dspark_with_mode(
                id,
                anchor,
                max_drafts,
                need_probs,
            )?);
        }
        Ok(out)
    }

    /// Whether this backend provides GPU stochastic sparse drafting and
    /// verification fast paths.
    fn supports_stochastic_sparse(&self) -> bool {
        false
    }

    /// Propose stochastic DSpark draft tokens with sparse proposal supports.
    ///
    /// Returns `(draft_tokens, sparse_q, confidences)` where `sparse_q` holds
    /// the exact per-position top-k support of the draft distributions.
    #[allow(clippy::type_complexity)]
    fn propose_dspark_stochastic(
        &mut self,
        request_id: RequestId,
        anchor: u32,
        max_draft: usize,
        params: &SamplingParams,
        uniforms: &[f32],
    ) -> Result<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>> {
        let _ = (request_id, anchor, max_draft, params, uniforms);
        Ok(None)
    }

    /// Batched stochastic DSpark draft proposal for concurrent requests.
    ///
    /// Default implementation delegates per-request to
    /// [`ModelBackend::propose_dspark_stochastic`].
    #[allow(clippy::type_complexity)]
    fn propose_dspark_stochastic_batch(
        &mut self,
        requests: &[(RequestId, u32, usize, SamplingParams, Vec<f32>)],
    ) -> Result<Vec<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>>> {
        let mut out = Vec::with_capacity(requests.len());
        for (id, anchor, max_draft, params, uniforms) in requests {
            out.push(self.propose_dspark_stochastic(
                *id,
                *anchor,
                *max_draft,
                params,
                uniforms,
            )?);
        }
        Ok(out)
    }

    /// Stochastic sparse forward verification for one request.
    ///
    /// Default implementation falls back to dense
    /// [`ModelBackend::forward_logits`].
    fn forward_tokens_stochastic_sparse(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
    ) -> Result<StochasticVerifyOutput> {
        let _ = params;
        let logits =
            self.forward_logits(request_id, tokens, start_pos, capture_dspark)?;
        Ok(StochasticVerifyOutput::Dense(logits))
    }

    /// Batched stochastic sparse verification for concurrent requests.
    ///
    /// `requests` entries are `(request_id, tokens, start_pos, capture_dspark,
    /// params)`. Default implementation delegates per-request to
    /// [`ModelBackend::forward_tokens_stochastic_sparse`].
    fn forward_verify_batch_stochastic_sparse(
        &mut self,
        requests: &[(RequestId, Vec<u32>, usize, bool, SamplingParams)],
    ) -> Result<Vec<StochasticVerifyOutput>> {
        let mut out = Vec::with_capacity(requests.len());
        for (id, tokens, start_pos, capture_dspark, params) in requests {
            out.push(self.forward_tokens_stochastic_sparse(
                *id,
                tokens,
                *start_pos,
                *capture_dspark,
                params,
            )?);
        }
        Ok(out)
    }

    /// Number of host-CPU fallback rows per request in the most recent
    /// stochastic sparse verification call.
    ///
    /// Backends that perform sparse extraction on the GPU expose how many
    /// non-exact rows required a per-row dense logits fallback so runners can
    /// distinguish fully-GPU sparse steps from mixed sparse/CPU steps.
    fn last_stochastic_partial_fallback_rows(&self) -> &[usize] {
        &[]
    }

    /// Whether this backend provides the GPU-assisted exact
    /// untruncated-softmax verification/sampling fast paths.
    fn supports_untruncated_softmax_verify(&self) -> bool {
        false
    }

    /// Forward + exact support-only block verification + single-row residual
    /// sampling for untruncated softmax (`top_p = 1.0`, no truncation, no
    /// repetition penalty).
    ///
    /// `draft_tokens` may be empty for a plain single-token bonus draw from
    /// row `0`. `uniforms` holds the `k` backward-decision draws and
    /// `bonus_uniform` drives the single replacement/bonus draw.
    #[allow(clippy::too_many_arguments)]
    fn verify_block_untruncated_softmax(
        &mut self,
        request_id: RequestId,
        forward_tokens: &[u32],
        draft_tokens: &[u32],
        draft_q: Option<&bf_spec::SparseDraftQ>,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
        uniforms: &[f64],
        bonus_uniform: f64,
    ) -> Result<UntruncatedSoftmaxVerifyOutcome> {
        let _ = (
            request_id,
            forward_tokens,
            draft_tokens,
            draft_q,
            start_pos,
            capture_dspark,
            params,
            uniforms,
            bonus_uniform,
        );
        Err(EngineError::Backend(
            "untruncated-softmax block verification is not supported by this backend"
                .to_string(),
        ))
    }

    /// Forward a linear draft tree as a dense token chain and verify it with
    /// the exact support-only SpecInfer tree walk.
    #[allow(clippy::too_many_arguments)]
    fn verify_linear_tree_untruncated_softmax(
        &mut self,
        request_id: RequestId,
        forward_tokens: &[u32],
        tree: &bf_spec::DraftTree,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<UntruncatedSoftmaxTreeOutcome> {
        let _ = (
            request_id,
            forward_tokens,
            tree,
            start_pos,
            capture_dspark,
            params,
            rng,
        );
        Err(EngineError::Backend(
            "untruncated-softmax linear tree verification is not supported by this backend"
                .to_string(),
        ))
    }

    /// Non-mutating branching-tree verification using dense target logits and
    /// the exact support-only SpecInfer tree walk.
    #[allow(clippy::too_many_arguments)]
    fn verify_tree_untruncated_softmax(
        &mut self,
        request_id: RequestId,
        tree: &bf_spec::DraftTree,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<UntruncatedSoftmaxTreeOutcome> {
        let _ = (
            request_id,
            tree,
            start_pos,
            capture_dspark,
            params,
            rng,
        );
        Err(EngineError::Backend(
            "untruncated-softmax tree verification is not supported by this backend"
                .to_string(),
        ))
    }

    /// Ragged-batch forward + exact support-only block verification +
    /// single-row residual sampling for untruncated-softmax requests.
    fn verify_batch_untruncated_softmax(
        &mut self,
        items: &[UntruncatedSoftmaxBatchItem],
    ) -> Result<Vec<UntruncatedSoftmaxVerifyOutcome>> {
        let _ = items;
        Err(EngineError::Backend(
            "untruncated-softmax batch verification is not supported by this backend"
                .to_string(),
        ))
    }

    /// Batched single-token decode sampling for untruncated-softmax requests.
    fn sample_batch_untruncated_softmax(
        &mut self,
        requests: &[UntruncatedDecodeRequest],
    ) -> Result<Vec<u32>> {
        let _ = requests;
        Err(EngineError::Backend(
            "untruncated-softmax batch sampling is not supported by this backend"
                .to_string(),
        ))
    }

    /// Whether this backend supports speculative-tree verification.
    fn supports_tree_verify(&self) -> bool {
        false
    }

    /// Non-mutating speculative-tree verification for one request.
    ///
    /// Computes target distributions for every tree node without committing
    /// KV cache metadata, Engram history, or pending DSpark context. Callers
    /// verify the tree on the host and then invoke
    /// [`ModelBackend::commit_tree_winning_path`].
    #[allow(clippy::too_many_arguments)]
    fn forward_tree_verify_sparse(
        &mut self,
        request_id: RequestId,
        tree: &bf_spec::DraftTree,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
    ) -> Result<TreeVerifyForwardResult> {
        let _ = (request_id, tree, start_pos, capture_dspark, params);
        Err(EngineError::Backend(
            "speculative tree verification is not supported by this backend"
                .to_string(),
        ))
    }

    /// Commit the verified winning root-to-node path after
    /// [`ModelBackend::forward_tree_verify_sparse`].
    ///
    /// Advances the committed KV cache, Engram/token histories, and pending
    /// DSpark context along `winning_path` with zero rollback.
    fn commit_tree_winning_path(
        &mut self,
        request_id: RequestId,
        winning_path: &[usize],
        winning_tokens: &[u32],
        dspark_start_pos: usize,
    ) -> Result<()> {
        let _ = (request_id, winning_path, winning_tokens, dspark_start_pos);
        Err(EngineError::Backend(
            "speculative tree verification is not supported by this backend"
                .to_string(),
        ))
    }

    /// Whether this backend serves routed experts from SSD offload pools.
    fn is_offloaded(&self) -> bool {
        false
    }

    /// Cumulative count of cold expert misses observed during decode/verify.
    ///
    /// Backends without offloaded experts leave this at zero.
    fn total_decode_miss_experts(&self) -> u64 {
        0
    }

    /// Optional one-line diagnostic summary for `BF_PROFILE_SPEC=1`.
    fn debug_profile_summary(&self) -> Option<String> {
        None
    }

    /// Drop any transient prefill staging buffers once prefill finishes so
    /// decode/idle memory stays at 0 GiB. Default is a no-op.
    fn release_prefill_staging(&mut self) {}

    /// Touch the backend's Metal residency set so macOS's `iogpu` wired
    /// collector keeps GPU allocations wired across idle gaps. Default is a
    /// no-op for mock and other non-Metal backends.
    fn touch_residency(&mut self) -> Result<()> {
        Ok(())
    }

    /// Evaluate and apply live zero-net-RAM online expert residency rebalancing
    /// across offloaded layers at a clean idle boundary between requests.
    /// Default is a no-op.
    fn maybe_rebalance_residency(&mut self) {}
}

/// Alias for callers that refer to the backend abstraction as `ModelRunner`.
pub use ModelBackend as ModelRunner;

#[allow(dead_code)]
fn read_f32_at(buf: &Buffer, index: usize) -> f32 {
    let bytes = buf.as_bytes();
    let start = index * 4;
    if start + 4 > bytes.len() {
        return 0.0;
    }
    f32::from_le_bytes([
        bytes[start],
        bytes[start + 1],
        bytes[start + 2],
        bytes[start + 3],
    ])
}

#[allow(dead_code)]
fn read_f32_row(buf: &Buffer, row: usize, cols: usize) -> Vec<f32> {
    let bytes = buf.as_bytes();
    let start = row.saturating_mul(cols).saturating_mul(4);
    let end = start.saturating_add(cols.saturating_mul(4));
    if end > bytes.len() || cols == 0 {
        return Vec::new();
    }
    let slice = &bytes[start..end];
    if let Ok(vals) = bytemuck::try_cast_slice::<u8, f32>(slice) {
        return vals.to_vec();
    }
    let mut out = Vec::with_capacity(cols);
    for chunk in slice.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

fn profile_spec_enabled() -> bool {
    static PROFILE_SPEC: OnceLock<bool> = OnceLock::new();
    *PROFILE_SPEC.get_or_init(|| {
        std::env::var("BF_PROFILE_SPEC")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

#[allow(dead_code)]
fn softmax_f32(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        let mut out = vec![0.0f32; logits.len()];
        out[0] = 1.0;
        return out;
    }
    let mut probs = vec![0.0f32; logits.len()];
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let e = ((v - max_val) as f64).exp();
        probs[i] = e as f32;
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let tok = sample_greedy(logits) as usize;
        if tok < probs.len() {
            probs[tok] = 1.0;
        }
        return probs;
    }
    for p in &mut probs {
        *p = (*p as f64 / sum) as f32;
    }
    probs
}

/// Sample the next token, using the allocation-free greedy path when possible
/// (matching [`sample_token`]'s greedy fast path).
fn sample_next_token(
    logits: &[f32],
    params: &SamplingParams,
    history: &[u32],
    rng: &mut Rng,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if params.temperature <= 0.0 || !params.temperature.is_finite() {
        let penalty_is_one = !params.repetition_penalty.is_finite()
            || params.repetition_penalty <= 0.0
            || (params.repetition_penalty - 1.0).abs() <= f32::EPSILON;
        if penalty_is_one || history.is_empty() {
            return sample_greedy(logits);
        }
    }
    sample_token(logits, params, history, rng).0
}

/// True when `sample_next_token` takes the allocation-free greedy fast path
/// (no temperature / repetition-penalty distortion).
fn greedy_fast_path(params: &SamplingParams) -> bool {
    let temp_greedy =
        params.temperature <= 0.0 || !params.temperature.is_finite();
    let penalty_noop = !params.repetition_penalty.is_finite()
        || params.repetition_penalty <= 0.0
        || (params.repetition_penalty - 1.0).abs() <= f32::EPSILON;
    temp_greedy && penalty_noop
}

/// True when stochastic sampling can use the GPU sparse fast path without a
/// history-dependent repetition-penalty distortion.
fn stochastic_gpu_fast_path(params: &SamplingParams) -> bool {
    let temp_stochastic = params.temperature > 0.0 && params.temperature.is_finite();
    let penalty_noop = !params.repetition_penalty.is_finite()
        || params.repetition_penalty <= 0.0
        || (params.repetition_penalty - 1.0).abs() <= f32::EPSILON;
    temp_stochastic && penalty_noop
}

/// Convert [`SamplingParams`] into GPU DSpark stochastic sampling settings.
fn dspark_sampling_config(params: &SamplingParams) -> DSparkSamplingConfig {
    DSparkSamplingConfig {
        temperature: params.temperature,
        top_k: params.top_k.unwrap_or(0).min(u32::MAX as usize) as u32,
        top_p: if params.top_p.is_finite() {
            params.top_p.clamp(0.0, 1.0)
        } else {
            1.0
        },
        min_p: params
            .min_p
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0),
    }
}

/// Convert [`SamplingParams`] into GPU target top-p nucleus filter settings.
fn stochastic_target_filter(params: &SamplingParams) -> StochasticTargetFilter {
    StochasticTargetFilter {
        temperature: params.temperature,
        top_k: params.top_k.unwrap_or(0).min(u32::MAX as usize) as u32,
        top_p: if params.top_p.is_finite() {
            params.top_p.clamp(0.0, 1.0)
        } else {
            1.0
        },
        min_p: params
            .min_p
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0),
    }
}

/// Expand sparse draft distributions into normalized dense probability rows
/// for the lossless dense verification fallback.
fn expand_sparse_draft_q_to_dense(
    draft_tokens: &[u32],
    draft_q: Option<&bf_spec::SparseDraftQ>,
    vocab: usize,
) -> Vec<Vec<f32>> {
    let k = draft_tokens.len();
    let mut rows = Vec::with_capacity(k);
    for (j, &draft_token) in draft_tokens.iter().enumerate() {
        let mut row = vec![0.0f32; vocab];
        let mut scattered = false;
        if let Some(q) = draft_q
            && let (Some(ids), Some(probs)) =
                (q.ids.get(j), q.probs.get(j))
            && !ids.is_empty()
        {
            let n = ids.len().min(probs.len());
            let total: f64 = probs[..n]
                .iter()
                .map(|&p| {
                    if p.is_finite() && p > 0.0 {
                        p
                    } else {
                        0.0
                    }
                })
                .sum();
            if total.is_finite() && total > 0.0 {
                for (&id, &p) in ids[..n].iter().zip(probs[..n].iter()) {
                    if !(p.is_finite() && p > 0.0) {
                        continue;
                    }
                    let idx = id as usize;
                    if idx < vocab {
                        row[idx] += (p / total) as f32;
                        scattered = true;
                    }
                }
            }
        }
        if !scattered {
            let idx = draft_token as usize;
            if idx < vocab {
                row[idx] = 1.0;
            }
        }
        rows.push(row);
    }
    rows
}

/// Append hybrid context-copy tokens to a draft chain, adding explicit one-hot
/// sparse proposal rows for stochastic sparse verification.
fn append_hybrid_copy_extra(
    draft_tokens: &mut Vec<u32>,
    draft_sparse_q: &mut Option<bf_spec::SparseDraftQ>,
    extra: &[u32],
    use_stochastic_sparse: bool,
) {
    if use_stochastic_sparse {
        let sparse_q = draft_sparse_q
            .get_or_insert_with(|| bf_spec::SparseDraftQ::one_hot(draft_tokens));
        for &tok in extra {
            sparse_q.push_one_hot(tok);
        }
    }
    draft_tokens.extend_from_slice(extra);
}

/// Mirror of [`SpecController::plan_dspark_depth`] with an explicit verify-row
/// cost slope so callers can apply miss-aware offload slope penalties.
fn plan_dspark_depth_with_slope(
    spec: &SpecController,
    confidences: &[f32],
    slope: f64,
) -> usize {
    let config = spec.config();
    let cap = config.max_draft_tokens;
    if !config.enabled || cap == 0 {
        return 0;
    }
    let calibrated: Vec<f64> = if confidences.is_empty() {
        spec.ema().ema().iter().copied().take(cap).collect()
    } else {
        confidences
            .iter()
            .take(cap)
            .map(|&c| spec.calibrator().probability(c as f64).clamp(0.0, 1.0))
            .collect()
    };
    if calibrated.is_empty() {
        return 0;
    }
    let threshold = config.confidence_threshold.max(0.0) as f64;
    let mut limit = calibrated.len();
    if threshold > 0.0 {
        for (i, &p) in calibrated.iter().enumerate() {
            if p < threshold {
                limit = i;
                break;
            }
        }
    }
    if limit == 0 {
        return 0;
    }
    // Genuinely low-confidence steps are still trimmed to zero: the
    // stochastic `temp=1.0` confidence head can dip, but below 0.20 the
    // expected accepted-token gain no longer pays for a verify row.
    if calibrated[0] < 0.20 {
        return 0;
    }
    let depth_cap = spec.recommended_dspark_depth(cap);
    let max_depth = limit.min(depth_cap);
    let mut prefix_cap = 0usize;
    let mut survive = 1.0f64;
    for (i, &p) in calibrated[..max_depth].iter().enumerate() {
        if p < DSPARK_TOKEN_FLOOR {
            break;
        }
        survive *= p;
        if survive < DSPARK_SURVIVE_FLOOR {
            break;
        }
        prefix_cap = i + 1;
    }
    let plan_cap = prefix_cap;
    if plan_cap == 0 {
        return 0;
    }
    // Mirror [`SpecController::plan_dspark_depth`]'s confidence-tiered floor
    // (bounded by the surviving prefix cap) so miss-aware planning trims the
    // same depths as hot-path planning under the current slope.
    let min_depth = if calibrated[0] >= 0.72 {
        4.min(plan_cap)
    } else if calibrated[0] >= 0.50 {
        3.min(plan_cap)
    } else if calibrated[0] >= 0.20 {
        1.min(plan_cap)
    } else {
        0
    };
    bf_spec::plan_depth(
        &calibrated[..limit],
        plan_cap,
        slope,
        min_depth,
    )
}

/// Direct greedy linear verification from GPU argmax tokens, matching
/// [`SpecController::verify_linear_full`] on `temperature == 0.0` with no
/// repetition penalty.
fn greedy_verify_from_tokens(
    draft_tokens: &[u32],
    target_tokens: &[u32],
) -> (usize, u32) {
    let k = draft_tokens.len();
    for i in 0..=k {
        let pred = target_tokens.get(i).copied().unwrap_or(0);
        if i == k {
            return (k, pred);
        }
        if pred != draft_tokens[i] {
            return (i, pred);
        }
    }
    (k, 0)
}

pub(crate) fn append_dspark_context(
    model: &mut DeepSeekV41Model,
    queue: &CommandQueue,
    cache: &mut DSparkCache,
    hidden: &Buffer,
    rows: usize,
    cols: usize,
    start_pos: usize,
) -> Result<()> {
    let DeepSeekV41Model {
        dspark,
        config,
        kernels,
        mla_kernels,
        scratch,
        device,
        ..
    } = model;
    let Some(weights) = dspark.as_ref() else {
        return Ok(());
    };
    let cfg = &config.text_config;
    let target_layers = cfg.dspark_target_layer_ids.len().max(1).max(3);
    let main_in = target_layers * cfg.hidden_size;
    if cols != main_in || rows == 0 {
        return Ok(());
    }
    let max_rows = scratch.max_rows.max(1);
    let row_bytes = cols * 2;
    let hidden_bytes = hidden.as_bytes();
    let mut offset = 0usize;
    while offset < rows {
        let chunk = (rows - offset).min(max_rows);
        let start_offset = start_pos + offset;
        if offset == 0 && chunk == rows {
            weights.append_context(
                device,
                queue,
                cfg,
                kernels,
                mla_kernels,
                cache,
                hidden,
                chunk,
                Some(start_offset),
                scratch,
            )?;
        } else {
            let byte_start = offset * row_bytes;
            let byte_end = byte_start + chunk * row_bytes;
            if byte_end > hidden_bytes.len() {
                break;
            }
            let tmp = device.new_buffer_with_bytes(&hidden_bytes[byte_start..byte_end])?;
            weights.append_context(
                device,
                queue,
                cfg,
                kernels,
                mla_kernels,
                cache,
                &tmp,
                chunk,
                Some(start_offset),
                scratch,
            )?;
        }
        offset += chunk;
    }
    Ok(())
}

/// Hidden columns appended to every DSpark context cache stage.
pub(crate) fn dspark_main_hidden_cols(cfg: &DeepSeekV41TextConfig) -> usize {
    let target_layers = cfg.dspark_target_layer_ids.len().max(1).max(3);
    target_layers * cfg.hidden_size
}

/// Deferred DSpark context append captured during a verify/decode forward.
///
/// Hidden rows stay on the GPU until the next DSpark draft proposal so
/// `append_context` is fused into the proposal command buffer. Rollback only
/// trims `kept_rows` on the CPU (zero GPU work, zero `kv_window` splice).
pub(crate) struct PendingDSparkContext {
    pub(crate) hidden: Buffer,
    pub(crate) start_pos: usize,
    pub(crate) total_rows: usize,
    pub(crate) kept_rows: usize,
}

/// Captured DSpark hidden rows from a non-mutating tree-verify forward, held
/// until the winning path is committed.
pub(crate) struct CapturedTreeDSparkHidden {
    pub(crate) hidden: Buffer,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

/// Rollback outcome for a pending DSpark context.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PendingDSparkRollbackDecision {
    /// Trim the live prefix in place to `kept_rows`.
    Trim { kept_rows: usize },
    /// Rollback target precedes the pending range: drop pending and fall back
    /// to the verify snapshot splice path.
    DropPending,
    /// Rollback target lies past the pending range (unreachable in decode):
    /// drop pending and fall back.
    OutOfRange,
}

/// Decide how a pending DSpark context responds to rolling back to `new_len`.
pub(crate) fn pending_dspark_rollback_decision(
    start_pos: usize,
    total_rows: usize,
    new_len: usize,
) -> PendingDSparkRollbackDecision {
    if new_len < start_pos {
        PendingDSparkRollbackDecision::DropPending
    } else if new_len <= start_pos.saturating_add(total_rows) {
        PendingDSparkRollbackDecision::Trim {
            kept_rows: new_len - start_pos,
        }
    } else {
        PendingDSparkRollbackDecision::OutOfRange
    }
}

/// Validate and plan a synchronous flush of a pending DSpark context into a
/// cache currently flushed through `flushed_offset`.
///
/// Returns `Ok(None)` when no live rows remain, otherwise the contiguous
/// `(start_pos, next_offset)` span written by `append_context`.
fn pending_dspark_flush_plan(
    flushed_offset: usize,
    start_pos: usize,
    kept_rows: usize,
) -> Result<Option<(usize, usize)>> {
    if kept_rows == 0 {
        return Ok(None);
    }
    if flushed_offset != 0 && flushed_offset != start_pos {
        return Err(EngineError::Backend(format!(
            "DSpark pending context not contiguous: flushed={flushed_offset}, pending={start_pos}",
        )));
    }
    Ok(Some((start_pos, start_pos.saturating_add(kept_rows))))
}

/// Flush one pending DSpark context entry through the standalone
/// `append_context` path.
pub(crate) fn flush_pending_dspark_entry(
    model: &mut DeepSeekV41Model,
    queue: &CommandQueue,
    cache: &mut DSparkCache,
    pending: &PendingDSparkContext,
) -> Result<()> {
    let Some((start_pos, next_offset)) = pending_dspark_flush_plan(
        cache.offset,
        pending.start_pos,
        pending.kept_rows,
    )?
    else {
        return Ok(());
    };
    let cols = dspark_main_hidden_cols(&model.config.text_config);
    append_dspark_context(
        model,
        queue,
        cache,
        &pending.hidden,
        pending.kept_rows,
        cols,
        start_pos,
    )?;
    debug_assert_eq!(
        cache.offset, next_offset,
        "pending DSpark flush must advance the cache offset contiguously"
    );
    Ok(())
}

/// Flush and remove any pending DSpark context for `request_id`.
fn flush_pending_dspark(
    model: &mut DeepSeekV41Model,
    queue: &CommandQueue,
    dspark_caches: &mut HashMap<RequestId, DSparkCache>,
    pending_dspark_hidden: &mut HashMap<RequestId, PendingDSparkContext>,
    request_id: RequestId,
) -> Result<()> {
    let Some(pending) = pending_dspark_hidden.remove(&request_id) else {
        return Ok(());
    };
    if pending.kept_rows == 0 {
        return Ok(());
    }
    let Some(cache) = dspark_caches.get_mut(&request_id) else {
        return Ok(());
    };
    let result = flush_pending_dspark_entry(model, queue, cache, &pending);
    if result.is_err() {
        pending_dspark_hidden.insert(request_id, pending);
    }
    result
}

pub(crate) struct LayerVerifySnapshot {
    pub(crate) old_local_len: usize,
    /// First `evicted` old window rows (`<= verify_len`) only; empty when
    /// `old_len + verify_len <= window`.
    pub(crate) evicted_kv: Vec<u8>,
    pub(crate) old_pending_len: usize,
    pub(crate) pending_kv: Option<Vec<u8>>,
    pub(crate) pending_gate: Option<Vec<u8>>,
}

#[derive(Clone)]
pub(crate) struct DSparkVerifySnapshot {
    pub(crate) old_ctx_len: usize,
    pub(crate) verify_len: usize,
    /// First `evicted` old window rows per stage; empty when no rows shift out.
    pub(crate) kv_window: [Vec<u8>; 3],
}

struct VerifySnapshot {
    start_pos: usize,
    verify_len: usize,
    layers: Vec<LayerVerifySnapshot>,
    dspark: Option<DSparkVerifySnapshot>,
}

/// Number of old sliding-window rows shifted out when appending `verify_len`
/// new rows to a window currently holding `old_len` rows.
fn window_evicted_rows(old_len: usize, window: usize, verify_len: usize) -> usize {
    if window == 0 || verify_len == 0 {
        return 0;
    }
    old_len
        .saturating_add(verify_len)
        .saturating_sub(window)
        .min(old_len)
}

/// Snapshot only the old window rows that verify will shift out.
///
/// When `old_len + verify_len <= window` no rows are evicted and this returns
/// an empty vector so the common non-overflow case copies `0` bytes.
fn snapshot_window_prefix(
    bytes: &[u8],
    old_len: usize,
    window: usize,
    verify_len: usize,
    row_bytes: usize,
) -> Vec<u8> {
    if row_bytes == 0 || window == 0 {
        return Vec::new();
    }
    let evicted = window_evicted_rows(old_len, window, verify_len);
    if evicted == 0 {
        return Vec::new();
    }
    let end = evicted.saturating_mul(row_bytes).min(bytes.len());
    bytes[..end].to_vec()
}

/// Restore the exact sliding-window KV contents after rolling back a
/// multi-token verify pass.
///
/// Before verify, the window held `old_len` rows; `evicted_rows` holds only
/// the first `evicted = (old_len + verify_len - window)` rows that verify
/// shifts out. Verify appended `verify_len` rows into `window_buf` (capacity
/// `window * row_bytes`), shifting left when `old_len + verify_len > window`.
/// Rolling back keeps only the first `accepted` (`0 <= accepted < verify_len`)
/// verify rows and returns the resulting window length `keep`.
pub(crate) fn splice_sliding_window_rollback(
    window_buf: &mut [u8],
    evicted_rows: &[u8],
    old_len: usize,
    window: usize,
    verify_len: usize,
    accepted: usize,
    row_bytes: usize,
) -> usize {
    let keep = (old_len + accepted).min(window);
    if row_bytes == 0 || window == 0 {
        return keep;
    }
    let evicted = window_evicted_rows(old_len, window, verify_len);
    if evicted == 0 {
        // No shift occurred during verify: the accepted new rows already sit
        // immediately after the intact old rows in `window_buf`.
        return keep;
    }
    if verify_len > window
        || accepted > verify_len
        || accepted > keep
        || old_len > window
    {
        return keep;
    }
    let surv = old_len.saturating_sub(evicted);
    let keep_old = keep - accepted;
    let old_start = old_len.saturating_sub(keep_old);
    let need_from_evicted = evicted.saturating_sub(old_start);
    let new_src_row = window - verify_len;

    let new_src_start = new_src_row * row_bytes;
    let new_src_end = (new_src_row + accepted) * row_bytes;
    let new_dst_start = keep_old * row_bytes;
    let new_dst_end = (keep_old + accepted) * row_bytes;
    let old_src_start = old_start * row_bytes;
    let evicted_end = evicted * row_bytes;
    let surv_src_end = surv * row_bytes;
    let need_bytes = need_from_evicted * row_bytes;

    if new_src_end > window_buf.len()
        || new_dst_end > window_buf.len()
        || evicted_end > evicted_rows.len()
        || surv_src_end > window_buf.len()
        || need_bytes > window_buf.len()
    {
        return keep;
    }

    // Move accepted verify rows first so the surviving-old shift cannot
    // overwrite their source range.
    if accepted > 0 {
        window_buf.copy_within(new_src_start..new_src_end, new_dst_start);
    }
    // Shift the surviving old suffix right into its final position. Its
    // destination ends exactly at `keep_old`.
    if surv > 0 {
        window_buf.copy_within(0..surv_src_end, need_bytes);
    }
    // Restore the evicted prefix rows that the rollback still needs.
    if need_from_evicted > 0 {
        window_buf[..need_bytes]
            .copy_from_slice(&evicted_rows[old_src_start..evicted_end]);
    }
    keep
}

/// Decide the extra even-boundary rollback needed for ratio-2 KV-source layers
/// after a partially accepted verify pass.
///
/// Verify compresses token pairs and stores the last verify token in
/// `pending_kv`/`pending_gate`. If a partial rollback lands on an odd length,
/// that pending row is a rejected token while the accepted prefix ends on an
/// odd token inside the verify batch. Rolling back one more token to an even
/// boundary and replaying the single accepted token restores `pending_kv`,
/// `pending_gate`, `local_kv`, `comp_kv`, and the DSpark context cache exactly.
fn ratio2_pending_replay_target(
    start_pos: usize,
    new_len: usize,
    verify_len: usize,
    has_ratio2_layer: bool,
) -> Option<usize> {
    if !has_ratio2_layer {
        return None;
    }
    if new_len <= start_pos || new_len >= start_pos + verify_len {
        return None;
    }
    if new_len % 2 == 0 {
        return None;
    }
    Some(new_len - 1)
}

/// Return the verify-batch row holding the raw compressor KV/gate for the last
/// accepted token when a partial rollback lands on `new_len % ratio == 1` and
/// the saved verify raw rows cover the accepted prefix.
fn verify_raw_pending_row(
    start_pos: usize,
    new_len: usize,
    verify_len: usize,
    ratio: usize,
    verify_raw_len: usize,
) -> Option<usize> {
    if ratio <= 1 || new_len <= start_pos || new_len >= start_pos + verify_len {
        return None;
    }
    if new_len % ratio != 1 {
        return None;
    }
    let accepted = new_len - start_pos;
    if accepted == 0 || verify_raw_len < accepted {
        return None;
    }
    Some(accepted - 1)
}

/// Copy one saved raw verify row into the ratio>1 `pending_kv`/`pending_gate`
/// staging buffers. Returns `true` when the copy succeeded.
fn copy_verify_raw_row_bytes(
    verify_kv: &[u8],
    verify_gate: &[u8],
    verify_raw_len: usize,
    accepted: usize,
    row_bytes: usize,
    pending_kv: &mut [u8],
    pending_gate: &mut [u8],
) -> bool {
    if accepted == 0 || verify_raw_len < accepted || row_bytes == 0 {
        return false;
    }
    let row_idx = accepted - 1;
    let start = row_idx.saturating_mul(row_bytes);
    let end = start.saturating_add(row_bytes);
    if end > verify_kv.len()
        || end > verify_gate.len()
        || row_bytes > pending_kv.len()
        || row_bytes > pending_gate.len()
    {
        return false;
    }
    pending_kv[..row_bytes].copy_from_slice(&verify_kv[start..end]);
    pending_gate[..row_bytes].copy_from_slice(&verify_gate[start..end]);
    true
}

pub(crate) fn snapshot_layer_kv(
    caches: &[LayerKvCache],
    verify_len: usize,
) -> Vec<LayerVerifySnapshot> {
    caches
        .iter()
        .map(|cache| {
            let row_bytes = cache.layout.head_dim * 2;
            let bytes = cache.local_kv.as_bytes();
            let evicted_kv = snapshot_window_prefix(
                bytes,
                cache.local_len,
                cache.layout.window_size,
                verify_len,
                row_bytes,
            );
            let (pending_kv, pending_gate) = if cache.pending_len > 0 {
                (
                    cache.pending_kv.as_ref().map(|b| b.as_bytes().to_vec()),
                    cache.pending_gate.as_ref().map(|b| b.as_bytes().to_vec()),
                )
            } else {
                (None, None)
            };
            LayerVerifySnapshot {
                old_local_len: cache.local_len,
                evicted_kv,
                old_pending_len: cache.pending_len,
                pending_kv,
                pending_gate,
            }
        })
        .collect()
}

pub(crate) fn snapshot_dspark_cache(
    cache: &DSparkCache,
    head_dim: usize,
    verify_len: usize,
) -> DSparkVerifySnapshot {
    let row_bytes = head_dim * 2;
    let slice_stage = |buf: &Buffer| -> Vec<u8> {
        snapshot_window_prefix(
            buf.as_bytes(),
            cache.ctx_len,
            cache.window_size,
            verify_len,
            row_bytes,
        )
    };
    DSparkVerifySnapshot {
        old_ctx_len: cache.ctx_len,
        verify_len,
        kv_window: [
            slice_stage(&cache.kv_window[0]),
            slice_stage(&cache.kv_window[1]),
            slice_stage(&cache.kv_window[2]),
        ],
    }
}

/// Recompute only the final `depth` Engram history entries for `tokens` in
/// `O(depth)` time, masking multimodal image-span positions to `-1`.
///
/// This is exactly equivalent to running
/// [`compute_engram_rows_for_chunk_with_image_mask`] over the full `tokens`
/// sequence from a fresh `-1` history, because only the last `depth` compressed
/// token ids survive as the updated lookback history.
/// Roll back a slice of per-layer KV caches to `target_len`, restoring evicted
/// sliding-window rows and ratio>1 pending compressor rows when `matching_snap`
/// (`(start_pos, verify_len, layer_snapshots)`) covers `target_len`.
pub(crate) fn rollback_layer_kv_caches(
    device: &Device,
    caches: &mut [LayerKvCache],
    matching_snap: Option<(usize, usize, &[LayerVerifySnapshot])>,
    target_len: usize,
) -> Result<()> {
    for (idx, cache) in caches.iter_mut().enumerate() {
        let mut spliced_local_len = None;
        if let Some((snap_start_pos, snap_verify_len, snap_layers)) = matching_snap
            && let Some(layer_snap) = snap_layers.get(idx)
        {
            let accepted = target_len.saturating_sub(snap_start_pos);
            let row_bytes = cache.layout.head_dim * 2;
            let window = cache.layout.window_size;
            let keep = if let Some(buf) = Arc::get_mut(&mut cache.local_kv) {
                splice_sliding_window_rollback(
                    buf.as_bytes_mut(),
                    &layer_snap.evicted_kv,
                    layer_snap.old_local_len,
                    window,
                    snap_verify_len,
                    accepted,
                    row_bytes,
                )
            } else {
                let mut bytes = cache.local_kv.as_bytes().to_vec();
                let keep = splice_sliding_window_rollback(
                    &mut bytes,
                    &layer_snap.evicted_kv,
                    layer_snap.old_local_len,
                    window,
                    snap_verify_len,
                    accepted,
                    row_bytes,
                );
                cache.local_kv = Arc::new(device.new_buffer_with_bytes(&bytes)?);
                keep
            };
            spliced_local_len = Some(keep);

            if cache.layout.is_kv_source
                && cache.layout.ratio > 1
                && target_len % cache.layout.ratio == 1
            {
                if accepted == 0 && layer_snap.old_pending_len == 1 {
                    if let (Some(buf), Some(saved)) =
                        (cache.pending_kv.as_mut(), layer_snap.pending_kv.as_ref())
                    {
                        let len = saved.len().min(buf.as_bytes().len());
                        buf.as_bytes_mut()[..len].copy_from_slice(&saved[..len]);
                    }
                    if let (Some(buf), Some(saved)) = (
                        cache.pending_gate.as_mut(),
                        layer_snap.pending_gate.as_ref(),
                    ) {
                        let len = saved.len().min(buf.as_bytes().len());
                        buf.as_bytes_mut()[..len].copy_from_slice(&saved[..len]);
                    }
                } else if verify_raw_pending_row(
                    snap_start_pos,
                    target_len,
                    snap_verify_len,
                    cache.layout.ratio,
                    cache.verify_raw_len,
                )
                .is_some()
                {
                    let verify_raw_len = cache.verify_raw_len;
                    if let (
                        Some(kv_src),
                        Some(gate_src),
                        Some(kv_dst),
                        Some(gate_dst),
                    ) = (
                        cache.verify_comp_kv_raw.as_ref(),
                        cache.verify_comp_gate_raw.as_ref(),
                        cache.pending_kv.as_mut(),
                        cache.pending_gate.as_mut(),
                    ) {
                        let ok = copy_verify_raw_row_bytes(
                            kv_src.as_bytes(),
                            gate_src.as_bytes(),
                            verify_raw_len,
                            accepted,
                            row_bytes,
                            kv_dst.as_bytes_mut(),
                            gate_dst.as_bytes_mut(),
                        );
                        debug_assert!(
                            ok,
                            "ratio>1 fast pending copy failed for layer {idx}"
                        );
                    }
                }
            }
        }

        cache.offset = target_len;
        cache.local_len =
            spliced_local_len.unwrap_or_else(|| target_len.min(cache.layout.window_size));
        if cache.layout.is_kv_source && cache.layout.ratio > 0 {
            let ratio = cache.layout.ratio;
            cache.comp_len = target_len / ratio;
            cache.pending_len = if ratio > 1 { target_len % ratio } else { 0 };
        } else {
            cache.comp_len = 0;
            cache.pending_len = 0;
        }
    }
    Ok(())
}

pub(crate) fn engram_history_tail_after_rollback(
    hasher: &EngramHasher,
    token_map: Option<&[i64]>,
    tokens: &[u32],
    depth: usize,
    max_ngram: usize,
    image_spans: &[ImageSpan],
) -> Vec<i64> {
    if tokens.is_empty() {
        return vec![-1i64; depth];
    }
    let start = tokens.len().saturating_sub(depth);
    let tail = &tokens[start..];
    let flags: Vec<bool> = (start..tokens.len())
        .map(|pos| {
            image_spans.iter().any(|span| {
                pos >= span.start_token && pos < span.end_token
            })
        })
        .collect();
    let mask = flags.iter().any(|&flag| flag).then_some(flags.as_slice());
    let (_, updated) = compute_engram_rows_for_chunk_with_image_mask(
        hasher,
        token_map,
        tail,
        &[],
        0,
        max_ngram,
        mask,
    );
    updated
}

/// Shared post-forward bookkeeping for single-request forward passes:
/// token-history update, DSpark context capture, and verify snapshot capture.
#[allow(clippy::too_many_arguments)]
fn record_single_forward_bookkeeping(
    model: &mut DeepSeekV41Model,
    queue: &CommandQueue,
    dspark_caches: &mut HashMap<RequestId, DSparkCache>,
    pending_dspark_hidden: &mut HashMap<RequestId, PendingDSparkContext>,
    token_histories: &mut HashMap<RequestId, Vec<u32>>,
    verify_snapshots: &mut HashMap<RequestId, VerifySnapshot>,
    request_id: RequestId,
    tokens: &[u32],
    start_pos: usize,
    should_snapshot: bool,
    layer_snapshots: Option<Vec<LayerVerifySnapshot>>,
    want_capture: bool,
    output: &ForwardOutput,
) -> Result<()> {
    flush_pending_dspark(
        model,
        queue,
        dspark_caches,
        pending_dspark_hidden,
        request_id,
    )?;
    let tokens_hist = token_histories.entry(request_id).or_default();
    if start_pos == 0 {
        tokens_hist.clear();
    }
    if tokens_hist.len() > start_pos {
        tokens_hist.truncate(start_pos);
    }
    if tokens_hist.len() < start_pos {
        tokens_hist.resize(start_pos, 0);
    }
    tokens_hist.extend_from_slice(tokens);

    let mut dspark_snapshot = None;
    if want_capture
        && let Some(hidden) = output.dspark_hidden.as_ref()
        && let Some(dspark_cache) = dspark_caches.get_mut(&request_id)
    {
        let rows = output.dspark_hidden_rows;
        let cols = output.dspark_hidden_cols;
        let main_cols = dspark_main_hidden_cols(&model.config.text_config);
        let use_pending = rows > 0
            && rows <= MAX_FUSED_VERIFY_ROWS
            && tokens.len() <= MAX_FUSED_VERIFY_ROWS
            && cols == main_cols;
        if use_pending {
            pending_dspark_hidden.insert(
                request_id,
                PendingDSparkContext {
                    hidden: hidden.clone(),
                    start_pos,
                    total_rows: rows,
                    kept_rows: rows,
                },
            );
        } else {
            let pre_dspark = if should_snapshot {
                Some(snapshot_dspark_cache(
                    dspark_cache,
                    model.config.text_config.head_dim,
                    rows,
                ))
            } else {
                None
            };
            append_dspark_context(
                model,
                queue,
                dspark_cache,
                hidden,
                rows,
                cols,
                start_pos,
            )?;
            if let Some(snap) = pre_dspark
                && rows > 0
                && dspark_cache.offset == start_pos + rows
            {
                dspark_snapshot = Some(snap);
            }
        }
    }

    if let Some(layers) = layer_snapshots {
        verify_snapshots.insert(
            request_id,
            VerifySnapshot {
                start_pos,
                verify_len: tokens.len(),
                layers,
                dspark: dspark_snapshot,
            },
        );
    }
    Ok(())
}

/// Read one `[vocab]` logits row from the raw FP32 buffer bytes without
/// copying or materializing the dense `[rows][vocab]` buffer.
fn read_logits_row_from_bytes(
    bytes: &[u8],
    row: usize,
    vocab: usize,
) -> Option<Vec<f32>> {
    if vocab == 0 {
        return Some(Vec::new());
    }
    let width = vocab.checked_mul(std::mem::size_of::<f32>())?;
    let base = row.checked_mul(width)?;
    let end = base.checked_add(width)?;
    let row_bytes = bytes.get(base..end)?;
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(row_bytes) {
        return Some(slice.to_vec());
    }
    let mut out = Vec::with_capacity(vocab);
    for chunk in row_bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3],
        ]));
    }
    Some(out)
}

fn read_logit_from_bytes(
    bytes: &[u8],
    flat: Option<&[f32]>,
    row: usize,
    vocab: usize,
    token: u32,
) -> f32 {
    if token as usize >= vocab {
        return f32::NAN;
    }
    if let Some(flat) = flat {
        let idx = row
            .checked_mul(vocab)
            .and_then(|v| v.checked_add(token as usize));
        if let Some(idx) = idx
            && let Some(&value) = flat.get(idx)
        {
            return value;
        }
        return f32::NAN;
    }
    let width = vocab.saturating_mul(4);
    let base = row
        .saturating_mul(width)
        .saturating_add(token as usize * 4);
    if base.checked_add(4).is_some_and(|end| end <= bytes.len()) {
        f32::from_le_bytes([
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ])
    } else {
        f32::NAN
    }
}

fn decode_f32_le(bytes: &[u8], count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * 4;
        if off + 4 <= bytes.len() {
            out.push(f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]));
        } else {
            out.push(f32::NAN);
        }
    }
    out
}

fn support_prob_from_gpu_norm(
    logit: f32,
    max_val: f32,
    sum_exp: f32,
    temperature: f32,
) -> f64 {
    if !logit.is_finite()
        || !max_val.is_finite()
        || !sum_exp.is_finite()
        || sum_exp <= 0.0
        || !temperature.is_finite()
        || temperature <= 0.0
    {
        return 0.0;
    }
    let e = ((logit as f64 - max_val as f64) / temperature as f64).exp();
    let p = e / sum_exp as f64;
    if p.is_finite() && p > 0.0 {
        p
    } else {
        0.0
    }
}

/// Full-row CPU FP64 softmax for pure untruncated softmax sampling.
///
/// Mirrors the lossless `logits_to_probs` fallback semantics for non-finite
/// logits (NaN / -Inf contribute zero mass; a non-finite row max falls back
/// to one-hot token `0`).
fn cpu_untruncated_softmax_f64(logits: &[f32], temperature: f32) -> Vec<f64> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    let mut max_val = f32::NEG_INFINITY;
    for &raw in logits {
        let v = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        let mut out = vec![0.0f64; n];
        out[0] = 1.0;
        return out;
    }
    let temp = temperature as f64;
    let mut probs = vec![0.0f64; n];
    let mut sum = 0.0f64;
    for (i, &raw) in logits.iter().enumerate() {
        let v = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        if !v.is_finite() {
            continue;
        }
        let e = ((v as f64 - max_val as f64) / temp).exp();
        probs[i] = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        for p in &mut probs {
            *p /= sum;
        }
    } else {
        probs.fill(0.0);
        probs[0] = 1.0;
    }
    probs
}

fn sample_dense_probs_f64(probs: &[f64], uniform: f64) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let sum: f64 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let mut best = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, &p) in probs.iter().enumerate() {
            if p > best_val {
                best_val = p;
                best = i;
            }
        }
        return best as u32;
    }
    let target = uniform * sum;
    let mut cdf = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        if p <= 0.0 {
            continue;
        }
        cdf += p;
        if target < cdf {
            return i as u32;
        }
    }
    for (i, &p) in probs.iter().enumerate().rev() {
        if p > 0.0 {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

fn clamp_u_draw_f32(uniform: f64) -> f32 {
    let mut u = uniform as f32;
    if !(u >= 0.0) {
        u = 0.0;
    }
    if u >= 1.0 {
        u = f32::from_bits(0x3F7F_FFFF);
    }
    u
}

fn q_row_pairs_from_sparse_row(
    draft_q: Option<&bf_spec::SparseDraftQ>,
    row: usize,
    draft_token: u32,
) -> Vec<(u32, f64)> {
    let (ids, probs) = normalized_draft_q_row(draft_q, row, draft_token);
    ids.into_iter().zip(probs.into_iter()).collect()
}

fn cpu_sample_untruncated_residual(
    logits: &[f32],
    temperature: f32,
    eta: f64,
    q_row: &[(u32, f64)],
    residual_mass: f64,
    uniform: f64,
) -> u32 {
    let probs = cpu_untruncated_softmax_f64(logits, temperature);
    if probs.is_empty() {
        return 0;
    }
    if q_row.is_empty() || !(residual_mass > 0.0) {
        return sample_dense_probs_f64(&probs, uniform);
    }
    let mut weights = vec![0.0f64; probs.len()];
    let mut total = 0.0f64;
    for (v, &p) in probs.iter().enumerate() {
        if !(p > 0.0) {
            continue;
        }
        let q = match q_row.binary_search_by_key(&(v as u32), |&(id, _)| id) {
            Ok(idx) => q_row[idx].1,
            Err(_) => 0.0,
        };
        let w = eta * p - q;
        if w > 0.0 && w.is_finite() {
            weights[v] = w;
            total += w;
        }
    }
    if total > 0.0 && total.is_finite() {
        sample_dense_probs_f64(&weights, uniform)
    } else {
        sample_dense_probs_f64(&probs, uniform)
    }
}

fn build_block_support_target(
    bytes: &[u8],
    flat: Option<&[f32]>,
    row_offset: usize,
    vocab: usize,
    draft_tokens: &[u32],
    draft_q: Option<&bf_spec::SparseDraftQ>,
    max_vals: &[f32],
    sum_exps: &[f32],
    temperature: f32,
) -> SupportTargetP {
    let k = draft_tokens.len();
    let mut ids_rows = Vec::with_capacity(k);
    let mut probs_rows = Vec::with_capacity(k);
    for j in 0..k {
        let mut ids: Vec<u32> = Vec::new();
        if let Some(q) = draft_q
            && let Some(q_ids) = q.ids.get(j)
            && !q_ids.is_empty()
        {
            ids.extend_from_slice(q_ids);
        }
        ids.push(draft_tokens[j]);
        ids.sort_unstable();
        ids.dedup();
        let global_row = row_offset.saturating_add(j);
        let max_val = max_vals.get(global_row).copied().unwrap_or(f32::NAN);
        let sum_exp = sum_exps.get(global_row).copied().unwrap_or(f32::NAN);
        let gpu_norm_ok = max_val.is_finite()
            && sum_exp.is_finite()
            && sum_exp > 0.0
            && temperature.is_finite()
            && temperature > 0.0;
        let cpu_probs = if gpu_norm_ok {
            None
        } else {
            let row_logits =
                read_logits_row_from_bytes(bytes, global_row, vocab)
                    .unwrap_or_default();
            Some(cpu_untruncated_softmax_f64(&row_logits, temperature))
        };
        let probs: Vec<f64> = ids
            .iter()
            .map(|&id| {
                if id as usize >= vocab {
                    return 0.0;
                }
                if let Some(cpu) = cpu_probs.as_ref() {
                    cpu.get(id as usize).copied().unwrap_or(0.0)
                } else {
                    let logit = read_logit_from_bytes(
                        bytes,
                        flat,
                        global_row,
                        vocab,
                        id,
                    );
                    support_prob_from_gpu_norm(
                        logit,
                        max_val,
                        sum_exp,
                        temperature,
                    )
                }
            })
            .collect();
        ids_rows.push(ids);
        probs_rows.push(probs);
    }
    SupportTargetP::new(ids_rows, probs_rows)
}

fn build_tree_support_target(
    bytes: &[u8],
    flat: Option<&[f32]>,
    tree: &bf_spec::DraftTree,
    vocab: usize,
    max_vals: &[f32],
    sum_exps: &[f32],
    temperature: f32,
) -> SupportTargetP {
    let n = tree.num_nodes();
    let mut ids_rows = Vec::with_capacity(n);
    let mut probs_rows = Vec::with_capacity(n);
    for u in 0..n {
        let children = tree.children.get(u).map_or(&[][..], Vec::as_slice);
        let branch = tree.branch_q.get(u).and_then(|b| b.as_ref());
        let mut ids: Vec<u32> = Vec::new();
        if let Some((q_ids, _)) = branch
            && !children.is_empty()
            && !q_ids.is_empty()
        {
            ids.extend_from_slice(q_ids);
            for &c in children {
                if let Some(&tok) = tree.tokens.get(c) {
                    ids.push(tok);
                }
            }
        }
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            ids_rows.push(Vec::new());
            probs_rows.push(Vec::new());
            continue;
        }
        let max_val = max_vals.get(u).copied().unwrap_or(f32::NAN);
        let sum_exp = sum_exps.get(u).copied().unwrap_or(f32::NAN);
        let gpu_norm_ok = max_val.is_finite()
            && sum_exp.is_finite()
            && sum_exp > 0.0
            && temperature.is_finite()
            && temperature > 0.0;
        let cpu_probs = if gpu_norm_ok {
            None
        } else {
            let row_logits =
                read_logits_row_from_bytes(bytes, u, vocab).unwrap_or_default();
            Some(cpu_untruncated_softmax_f64(&row_logits, temperature))
        };
        let probs: Vec<f64> = ids
            .iter()
            .map(|&id| {
                if id as usize >= vocab {
                    return 0.0;
                }
                if let Some(cpu) = cpu_probs.as_ref() {
                    cpu.get(id as usize).copied().unwrap_or(0.0)
                } else {
                    let logit =
                        read_logit_from_bytes(bytes, flat, u, vocab, id);
                    support_prob_from_gpu_norm(
                        logit,
                        max_val,
                        sum_exp,
                        temperature,
                    )
                }
            })
            .collect();
        ids_rows.push(ids);
        probs_rows.push(probs);
    }
    SupportTargetP::new(ids_rows, probs_rows)
}

/// Collect all positive entries of a dense probability row as sparse support.
fn sparse_support_from_prob_row(probs: &[f32]) -> (Vec<u32>, Vec<f64>) {
    let mut ids = Vec::new();
    let mut weights = Vec::new();
    for (token, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            ids.push(token as u32);
            weights.push(p as f64);
        }
    }
    (ids, weights)
}

#[cfg(test)]
thread_local! {
    static MERGE_CPU_SOFTMAX_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Merge per-row GPU-exact sparse target rows with host CPU fallbacks for the
/// rare non-exact rows in `first_row..first_row + num_rows`.
///
/// Returns `None` when no row in the range is GPU-exact or a non-exact row's
/// dense logits row cannot be read, signaling the caller to use the lossless
/// dense verification fallback. On success also returns the number of rows
/// reconstructed from host logits.
fn merge_sparse_rows_with_cpu_fallback(
    sparse: &SparseTargetRows,
    first_row: usize,
    num_rows: usize,
    vocab: usize,
    logits_bytes: &[u8],
    params: &SamplingParams,
) -> Option<(bf_spec::SparseTargetP, usize)> {
    if num_rows == 0 {
        return None;
    }
    let row_is_exact = |local: usize| -> bool {
        let Some(row) = first_row.checked_add(local) else {
            return false;
        };
        sparse.exact_flags.get(row).copied().unwrap_or(false)
            && sparse.ids.get(row).is_some()
            && sparse.probs.get(row).is_some()
    };
    // If no row in this range is GPU-exact, the caller will use the dense
    // fallback anyway: return immediately without computing a single
    // full-vocabulary CPU softmax.
    if !(0..num_rows).any(row_is_exact) {
        return None;
    }
    let mut ids = Vec::with_capacity(num_rows);
    let mut probs = Vec::with_capacity(num_rows);
    let mut cpu_rows = 0usize;
    for local in 0..num_rows {
        let row = first_row.checked_add(local)?;
        if row_is_exact(local) {
            ids.push(sparse.ids[row].clone());
            probs.push(sparse.probs[row].clone());
            continue;
        }
        // Only this non-exact row is read from the dense logits buffer.
        // `stochastic_gpu_fast_path` guarantees `repetition_penalty == 1.0`,
        // so the empty history produces the exact same distribution.
        let row_logits =
            read_logits_row_from_bytes(logits_bytes, row, vocab)?;
        #[cfg(test)]
        MERGE_CPU_SOFTMAX_CALLS.with(|calls| calls.set(calls.get() + 1));
        let dense_probs =
            crate::sampling::logits_to_probs(&row_logits, params, &[]);
        let (row_ids, row_probs) = sparse_support_from_prob_row(&dense_probs);
        ids.push(row_ids);
        probs.push(row_probs);
        cpu_rows += 1;
    }
    Some((bf_spec::SparseTargetP::new(ids, probs), cpu_rows))
}

/// Convert a single-request [`ForwardOutput`] into per-row exact sparse target
/// rows, reconstructing only non-exact rows from host logits.
///
/// Returns the verification output plus the number of host-CPU fallback rows.
fn stochastic_output_from_forward(
    mut output: ForwardOutput,
    params: &SamplingParams,
) -> (StochasticVerifyOutput, usize) {
    let rows = output.rows;
    let vocab = output.vocab_size;
    if let Some(sparse) = output.sparse_target_p.take() {
        if rows > 0
            && sparse.exact_flags.len() == rows
            && sparse.ids.len() == rows
            && sparse.probs.len() == rows
            && sparse.exact_flags.iter().all(|&exact| exact)
        {
            return (
                StochasticVerifyOutput::Sparse(bf_spec::SparseTargetP::new(
                    sparse.ids,
                    sparse.probs,
                )),
                0,
            );
        }
        if let Some((target_p, partial_rows)) =
            merge_sparse_rows_with_cpu_fallback(
                &sparse,
                0,
                rows,
                vocab,
                output.logits.as_bytes(),
                params,
            )
        {
            return (
                StochasticVerifyOutput::Sparse(target_p),
                partial_rows,
            );
        }
    }
    let bytes = output.logits.as_bytes();
    let mut dense = Vec::with_capacity(rows);
    if rows > 0 && vocab > 0 {
        for row in 0..rows {
            dense.push(
                read_logits_row_from_bytes(bytes, row, vocab)
                    .unwrap_or_default(),
            );
        }
    }
    (StochasticVerifyOutput::Dense(dense), 0)
}

/// Convert a ragged-batch [`ForwardOutput`] into per-request sparse/dense
/// outputs, reading only non-exact rows from the dense logits buffer.
fn stochastic_outputs_from_batch(
    mut output: ForwardOutput,
    row_counts: &[usize],
    params: &[&SamplingParams],
) -> (Vec<StochasticVerifyOutput>, Vec<usize>) {
    let rows = output.rows;
    let vocab = output.vocab_size;
    let sparse_rows = output.sparse_target_p.take();
    let logits_bytes = output.logits.as_bytes();
    let mut out = Vec::with_capacity(row_counts.len());
    let mut partial_rows = Vec::with_capacity(row_counts.len());
    let mut row_off = 0usize;
    for (idx, &n) in row_counts.iter().enumerate() {
        let merged = sparse_rows.as_ref().and_then(|sparse| {
            let request_params = params.get(idx).copied()?;
            merge_sparse_rows_with_cpu_fallback(
                sparse,
                row_off,
                n,
                vocab,
                logits_bytes,
                request_params,
            )
        });
        if let Some((target_p, cpu_rows)) = merged {
            out.push(StochasticVerifyOutput::Sparse(target_p));
            partial_rows.push(cpu_rows);
        } else {
            let mut dense = Vec::with_capacity(n);
            if vocab > 0 && rows > 0 {
                for r in row_off..(row_off + n).min(rows) {
                    dense.push(
                        read_logits_row_from_bytes(logits_bytes, r, vocab)
                            .unwrap_or_default(),
                    );
                }
            }
            out.push(StochasticVerifyOutput::Dense(dense));
            partial_rows.push(0);
        }
        row_off += n;
    }
    (out, partial_rows)
}

/// Lightweight handle to the most recently restored or saved prefix snapshot
/// for an active request, enabling O(delta) copy-on-write page reuse on
/// subsequent prefix saves.
#[derive(Debug, Clone)]
struct RestoredPrefixBase {
    snapshot_id: u64,
    snapshot: Arc<PrefixKvSnapshot>,
    image_spans: Vec<ImageSpan>,
}

/// Metal-backed DeepSeek-V4.1-Flash model runner.
pub struct DeepSeekV41Runner {
    model: DeepSeekV41Model,
    queue: CommandQueue,
    /// Optional distributed TP+EP coordinator context (`None` when single-node).
    dist: Option<DistributedContext>,
    /// Set once a distributed collective/heartbeat observes a dead peer so
    /// [`Drop`] skips broadcasting [`StepCommand::Shutdown`] and unwinds Metal
    /// residency immediately.
    peer_lost: std::sync::atomic::AtomicBool,
    /// Monotonic sequence ID allocator mirrored across distributed workers.
    next_seq_id: u64,
    /// Active mapping from scheduler `RequestId` to distributed `seq_id`.
    seq_ids: HashMap<RequestId, u64>,
    caches: HashMap<RequestId, Vec<LayerKvCache>>,
    engram_histories: HashMap<RequestId, Vec<i64>>,
    dspark_caches: HashMap<RequestId, DSparkCache>,
    pending_dspark_hidden: HashMap<RequestId, PendingDSparkContext>,
    tree_verify_hidden: HashMap<RequestId, CapturedTreeDSparkHidden>,
    token_histories: HashMap<RequestId, Vec<u32>>,
    image_spans: HashMap<RequestId, Vec<ImageSpan>>,
    verify_snapshots: HashMap<RequestId, VerifySnapshot>,
    restored_prefix_base: HashMap<RequestId, RestoredPrefixBase>,
    prefix_store: PrefixKvStore,
    last_stochastic_partial_fallback_rows: Vec<usize>,
    /// Set when `commit_tree_winning_path` returns with its KV commit command
    /// buffer still executing asynchronously on the FIFO queue.
    tree_commit_in_flight: bool,
    /// Reusable tiny UMA scratch for GPU softmax norm + residual sampling.
    softmax_inv_temps: Buffer,
    softmax_max: Buffer,
    softmax_sum_exp: Buffer,
    sample_q_ids: Buffer,
    sample_q_probs: Buffer,
    sample_out_token: Buffer,
    sample_out_mass: Buffer,
}

impl Drop for DeepSeekV41Runner {
    fn drop(&mut self) {
        if !self.peer_lost.load(std::sync::atomic::Ordering::Acquire)
            && let Some(dist) = &self.dist
        {
            let _ = broadcast_step_command(dist, &StepCommand::Shutdown);
        }
    }
}

impl DeepSeekV41Runner {
    /// Load the model and command queue for a model directory (single-node).
    pub fn load<'a, P: AsResidencyPlan<'a>>(
        device: &Device,
        model_dir: impl AsRef<Path>,
        residency_plan: P,
    ) -> Result<Self> {
        Self::load_sharded(device, model_dir, residency_plan, None)
    }

    /// Load the model and command queue with optional distributed TP+EP
    /// sharding (`dist = Some(...)` on Rank 0; `None` or `world_size == 1`
    /// runs the unmodified single-node path with zero overhead).
    pub fn load_sharded<'a, P: AsResidencyPlan<'a>>(
        device: &Device,
        model_dir: impl AsRef<Path>,
        residency_plan: P,
        dist: Option<DistributedContext>,
    ) -> Result<Self> {
        let dist = dist.filter(DistributedContext::is_distributed);
        if let Some(ctx) = &dist
            && ctx.rank() != 0
        {
            return Err(EngineError::InvalidRequest(format!(
                "DeepSeekV41Runner::load_sharded requires rank 0 (got rank {}); \
                 use run_distributed_worker_loop for worker ranks",
                ctx.rank()
            )));
        }
        let model =
            DeepSeekV41Model::load_sharded(device, model_dir, residency_plan, dist.clone())?;
        if let Some(ctx) = &dist {
            let cfg = &model.config.text_config;
            let local_experts = ctx.shard.local_experts_for_layer(0).len();
            tracing::info!(
                rank = ctx.rank(),
                world_size = ctx.world_size(),
                transport = ctx.group.backend_name(),
                rails = ctx.group.num_rails(),
                local_experts,
                total_experts = cfg.n_routed_experts,
                local_vocab = model.local_vocab,
                vocab = cfg.vocab_size,
                dspark = model.dspark.is_some(),
                "loaded distributed DeepSeek-V4.1 coordinator runner"
            );
        }
        let queue = device.new_command_queue()?;
        model.attach_residency_to_queue(&queue);
        let softmax_inv_temps =
            device.new_buffer(SOFTMAX_NORM_MAX_ROWS * 4)?;
        let softmax_max = device.new_buffer(SOFTMAX_NORM_MAX_ROWS * 4)?;
        let softmax_sum_exp = device.new_buffer(SOFTMAX_NORM_MAX_ROWS * 4)?;
        let sample_q_ids = device.new_buffer(RESIDUAL_SAMPLE_Q_MAX * 4)?;
        let sample_q_probs = device.new_buffer(RESIDUAL_SAMPLE_Q_MAX * 4)?;
        let sample_out_token = device.new_buffer(4)?;
        let sample_out_mass = device.new_buffer(4)?;
        Ok(Self {
            model,
            queue,
            dist,
            peer_lost: std::sync::atomic::AtomicBool::new(false),
            next_seq_id: 1,
            seq_ids: HashMap::new(),
            caches: HashMap::new(),
            engram_histories: HashMap::new(),
            dspark_caches: HashMap::new(),
            pending_dspark_hidden: HashMap::new(),
            tree_verify_hidden: HashMap::new(),
            token_histories: HashMap::new(),
            image_spans: HashMap::new(),
            verify_snapshots: HashMap::new(),
            restored_prefix_base: HashMap::new(),
            prefix_store: PrefixKvStore::from_env(),
            last_stochastic_partial_fallback_rows: Vec::new(),
            tree_commit_in_flight: false,
            softmax_inv_temps,
            softmax_max,
            softmax_sum_exp,
            sample_q_ids,
            sample_q_probs,
            sample_out_token,
            sample_out_mass,
        })
    }

    /// Active distributed context on Rank 0, or `None` in single-node mode.
    pub fn distributed_context(&self) -> Option<&DistributedContext> {
        self.dist.as_ref()
    }

    /// Returns `true` when running in distributed multi-rank mode (`world_size > 1`).
    pub fn is_distributed(&self) -> bool {
        self.dist.is_some()
    }

    /// Mark the distributed peer link as lost so [`Drop`] skips broadcasting
    /// [`StepCommand::Shutdown`] and releases Metal residency immediately.
    pub fn mark_peer_lost(&self) {
        self.peer_lost
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Broadcast a lightweight [`StepCommand::Ping`] liveness probe to all
    /// worker ranks and wait for barrier acknowledgement. No-op in single-node mode.
    pub fn broadcast_ping(&self, seq: u64) -> Result<()> {
        if let Some(dist) = &self.dist {
            if let Err(err) = crate::distributed::broadcast_ping(dist, seq) {
                self.mark_peer_lost();
                return Err(err);
            }
        }
        Ok(())
    }

    /// Reconfigure the prefix-cache RAM budget (clearing any cached snapshots
    /// on both Rank 0 and distributed workers).
    pub fn set_prefix_cache_budget_bytes(&mut self, max_bytes: usize) -> Result<()> {
        let evicted = self.prefix_store.clear_tracked();
        if !evicted.is_empty()
            && let Some(dist) = &self.dist
        {
            broadcast_step_command(dist, &StepCommand::ClearPrefixSnapshots)?;
        }
        self.prefix_store = PrefixKvStore::with_budget_bytes(max_bytes);
        self.restored_prefix_base.clear();
        Ok(())
    }

    /// Borrow the wrapped model.
    pub fn model(&self) -> &DeepSeekV41Model {
        &self.model
    }

    /// Mutably borrow the wrapped model.
    pub fn model_mut(&mut self) -> &mut DeepSeekV41Model {
        &mut self.model
    }

    /// Borrow the command queue.
    pub fn queue(&self) -> &CommandQueue {
        &self.queue
    }

    /// Submit and wait on an empty command buffer to drain the FIFO queue
    /// before CPU access to GPU KV-cache buffers.
    fn drain_queue_before_cpu_kv_access(&mut self) -> Result<()> {
        let cb = self.queue.new_command_buffer()?;
        cb.commit();
        cb.wait_until_completed()?;
        self.tree_commit_in_flight = false;
        Ok(())
    }

    /// Drain the queue only when an asynchronous tree KV commit may still be
    /// in flight. Normal decode cycles have already waited on the next DSpark
    /// proposal, so this is a single bool check on the hot path.
    fn sync_before_cpu_kv_access(&mut self) -> Result<()> {
        if self.tree_commit_in_flight {
            self.drain_queue_before_cpu_kv_access()
        } else {
            Ok(())
        }
    }

    /// Borrow the Metal device.
    pub fn device(&self) -> &Device {
        &self.model.device
    }

    /// Borrow the prefix KV snapshot store.
    pub fn prefix_store(&self) -> &PrefixKvStore {
        &self.prefix_store
    }

    /// Mutably borrow the prefix KV snapshot store.
    pub fn prefix_store_mut(&mut self) -> &mut PrefixKvStore {
        &mut self.prefix_store
    }

    /// Current prefix KV cache statistics.
    pub fn prefix_stats(&self) -> PrefixKvStats {
        self.prefix_store.stats()
    }

    fn engram_depth(&self) -> usize {
        self.model
            .config
            .text_config
            .engram_max_ngram_size
            .saturating_sub(1)
    }

    /// Run a tiny one-token dummy forward pass so Metal wires any freshly
    /// DMA'd expert buffers before the first real request arrives.
    pub fn warmup_compute(&mut self) -> Result<()> {
        if let Some(dist) = &self.dist {
            broadcast_step_command(dist, &StepCommand::WarmupCompute)?;
        }
        let Self { model, queue, .. } = self;
        model.attach_residency_to_queue(queue);
        let cfg = model.config.text_config.clone();
        let max_seq = cfg.sliding_window.max(1).min(8).max(1);
        let mut caches = LayerKvCache::new_all(&model.device, &cfg, max_seq)?;
        let depth = cfg.engram_max_ngram_size.saturating_sub(1);
        let mut history = vec![-1i64; depth];
        model.forward_tokens_with_engram_history(
            queue,
            &[0u32],
            &mut caches,
            &mut history,
            0,
            false,
        )?;
        Ok(())
    }

    /// Shared single-request forward driver: prepares KV/Engram state, runs
    /// the supplied model call, then performs the exact same token-history,
    /// DSpark, and verify-snapshot bookkeeping for every single-token call.
    #[allow(clippy::too_many_arguments)]
    fn execute_single_forward<F>(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        start_pos: usize,
        capture_dspark: bool,
        last_logit_only: bool,
        call: F,
    ) -> Result<ForwardOutput>
    where
        F: FnOnce(
            &mut DeepSeekV41Model,
            &CommandQueue,
            &mut Vec<LayerKvCache>,
            &mut Vec<i64>,
            bool,
        ) -> anyhow::Result<ForwardOutput>,
    {
        self.sync_before_cpu_kv_access()?;
        let Self {
            model,
            queue,
            dist,
            seq_ids,
            caches,
            engram_histories,
            dspark_caches,
            pending_dspark_hidden,
            tree_verify_hidden: _,
            token_histories,
            image_spans: _,
            verify_snapshots,
            prefix_store: _,
            last_stochastic_partial_fallback_rows: _,
            tree_commit_in_flight: _,
            ..
        } = self;
        verify_snapshots.remove(&request_id);
        let kv = caches
            .get_mut(&request_id)
            .ok_or(EngineError::RequestNotFound(request_id))?;

        if let Some(dist_ctx) = dist.as_ref() {
            let seq_id = *seq_ids
                .get(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            broadcast_step_command(
                dist_ctx,
                &StepCommand::ForwardLinear {
                    seq_id,
                    tokens: tokens.to_vec(),
                    start_pos,
                    last_logit_only,
                    capture_dspark: capture_dspark && model.dspark.is_some(),
                    ced_mode: PrefillCedMode::Off,
                    next_tokens: None,
                    images: images.to_vec(),
                },
            )?;
        }

        let should_snapshot = tokens.len() > 1
            && start_pos > 0
            && tokens.len() <= model.config.text_config.sliding_window.max(1);
        let layer_snapshots = if should_snapshot {
            Some(snapshot_layer_kv(kv, tokens.len()))
        } else {
            None
        };

        let depth = model
            .config
            .text_config
            .engram_max_ngram_size
            .saturating_sub(1);
        let history = engram_histories
            .entry(request_id)
            .or_insert_with(|| vec![-1i64; depth]);
        let want_capture = capture_dspark && model.dspark.is_some();
        let output = call(model, queue, kv, history, want_capture)?;

        record_single_forward_bookkeeping(
            model,
            queue,
            dspark_caches,
            pending_dspark_hidden,
            token_histories,
            verify_snapshots,
            request_id,
            tokens,
            start_pos,
            should_snapshot,
            layer_snapshots,
            want_capture,
            &output,
        )?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_impl(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        start_pos: usize,
        capture_dspark: bool,
        greedy: bool,
        last_logit_only: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        if !images.is_empty() {
            let stored = self.image_spans.entry(request_id).or_default();
            for image in images {
                let start = start_pos.saturating_add(image.span_start);
                let end = start.saturating_add(image.types.len());
                if !stored.iter().any(|span| {
                    span.start_token == start
                        && span.end_token == end
                        && span.content_hash == image.content_hash
                }) {
                    stored.push(ImageSpan::new(start, end, image.content_hash));
                }
            }
        }
        let output = self.execute_single_forward(
            request_id,
            tokens,
            images,
            start_pos,
            capture_dspark,
            last_logit_only,
            |model, queue, kv, history, want_capture| {
                if images.is_empty() {
                    if greedy {
                        model.forward_tokens_with_engram_history_greedy(
                            queue,
                            tokens,
                            kv.as_mut_slice(),
                            history,
                            start_pos,
                            want_capture,
                        )
                    } else if last_logit_only {
                        model.forward_tokens_with_engram_history_last_logit(
                            queue,
                            tokens,
                            kv.as_mut_slice(),
                            history,
                            start_pos,
                            want_capture,
                        )
                    } else {
                        model.forward_tokens_with_engram_history(
                            queue,
                            tokens,
                            kv.as_mut_slice(),
                            history,
                            start_pos,
                            want_capture,
                        )
                    }
                } else if greedy {
                    model.forward_tokens_with_images_greedy(
                        queue,
                        tokens,
                        images,
                        kv.as_mut_slice(),
                        history,
                        start_pos,
                        want_capture,
                    )
                } else if last_logit_only {
                    model.forward_tokens_with_images_last_logit(
                        queue,
                        tokens,
                        images,
                        kv.as_mut_slice(),
                        history,
                        start_pos,
                        want_capture,
                    )
                } else {
                    model.forward_tokens_with_images(
                        queue,
                        tokens,
                        images,
                        kv.as_mut_slice(),
                        history,
                        start_pos,
                        want_capture,
                    )
                }
            },
        )?;

        let rows = output.rows;
        let vocab = output.vocab_size;
        let mut logits = Vec::new();
        let mut greedy_tokens = Vec::new();
        if greedy {
            greedy_tokens = output.greedy_tokens.clone().unwrap_or_default();
        } else if vocab > 0 && rows > 0 {
            let bytes = output.logits.as_bytes();
            if let Ok(flat) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
                if flat.len() >= rows * vocab {
                    for row in 0..rows {
                        logits.push(flat[row * vocab..(row + 1) * vocab].to_vec());
                    }
                }
            } else {
                let flat = output.logits_f32();
                if flat.len() >= rows * vocab {
                    for row in 0..rows {
                        logits.push(flat[row * vocab..(row + 1) * vocab].to_vec());
                    }
                }
            }
        }
        Ok((logits, greedy_tokens))
    }

    fn forward_tokens_stochastic_sparse_impl(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
    ) -> Result<(StochasticVerifyOutput, usize)> {
        let filter = stochastic_target_filter(params);
        let untruncated = is_untruncated_softmax(params);
        let output = self.execute_single_forward(
            request_id,
            tokens,
            &[],
            start_pos,
            capture_dspark,
            false,
            |model, queue, kv, history, want_capture| {
                if untruncated {
                    model.forward_tokens_with_engram_history(
                        queue,
                        tokens,
                        kv.as_mut_slice(),
                        history,
                        start_pos,
                        want_capture,
                    )
                } else {
                    model.forward_tokens_with_engram_history_stochastic(
                        queue,
                        tokens,
                        kv.as_mut_slice(),
                        history,
                        start_pos,
                        want_capture,
                        filter,
                    )
                }
            },
        )?;
        Ok(stochastic_output_from_forward(output, params))
    }

    fn propose_dspark_stochastic_impl(
        &mut self,
        request_id: RequestId,
        anchor: u32,
        max_draft: usize,
        params: &SamplingParams,
        uniforms: &[f32],
    ) -> Result<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>> {
        if self.model.dspark.is_none() {
            return Ok(None);
        }
        if !self.dspark_caches.contains_key(&request_id) {
            return Ok(None);
        }
        let pending = self
            .pending_dspark_hidden
            .remove(&request_id)
            .filter(|pending| pending.kept_rows > 0);
        let cache = self
            .dspark_caches
            .get_mut(&request_id)
            .expect("dspark cache checked above");
        let DeepSeekV41Model {
            dspark,
            config,
            kernels,
            mla_kernels,
            embed,
            head,
            dspark_head,
            scratch,
            ..
        } = &mut self.model;
        let Some(weights) = dspark.as_ref() else {
            return Ok(None);
        };
        let cfg = &config.text_config;
        let drafter = DSparkDrafter {
            weights,
            cfg,
            kernels,
            mla_kernels,
            embed_weight: embed,
            head_weight: dspark_head.as_ref().unwrap_or(head),
        };
        let pending_ref = pending
            .as_ref()
            .map(|pending| (&pending.hidden, pending.kept_rows, pending.start_pos));
        let res = if pending_ref.is_some() {
            drafter.propose_draft_tokens_stochastic_with_pending_context(
                &self.queue,
                cache,
                pending_ref,
                anchor,
                max_draft,
                dspark_sampling_config(params),
                uniforms,
                scratch,
            )?
        } else {
            drafter.propose_draft_tokens_stochastic_fast(
                &self.queue,
                cache,
                anchor,
                max_draft,
                dspark_sampling_config(params),
                uniforms,
                scratch,
            )?
        };
        if !res.tokens.is_empty() {
            self.tree_commit_in_flight = false;
        }
        Ok(Some((
            res.tokens,
            bf_spec::SparseDraftQ::new(res.q_ids, res.q_probs),
            res.confidences,
        )))
    }

    /// Run two DSpark draft streams in parallel across Rank 0 (`req0`) and
    /// Rank 1 (`req1`) when distributed `world_size == 2` parallel drafting is
    /// active (`BF_DIST_PARALLEL_DSPARK != "0"`).
    #[allow(clippy::type_complexity)]
    fn propose_dspark_pair_parallel(
        &mut self,
        req0: (RequestId, u32, usize, Option<(DSparkSamplingConfig, &[f32])>),
        req1: (RequestId, u32, usize, Option<(DSparkSamplingConfig, &[f32])>),
    ) -> Result<(SingleStreamDraftResult, SingleStreamDraftResult)> {
        let Self {
            model,
            queue,
            dist,
            seq_ids,
            dspark_caches,
            pending_dspark_hidden,
            tree_commit_in_flight,
            ..
        } = self;
        let dist_ctx = dist.as_ref().ok_or_else(|| {
            EngineError::Backend(
                "propose_dspark_pair_parallel requires a distributed context".to_string(),
            )
        })?;
        let seq_id_1 = *seq_ids
            .get(&req1.0)
            .ok_or(EngineError::RequestNotFound(req1.0))?;
        let block = model.config.text_config.dspark_block_size.max(1);
        let draft_cap_0 = req0.2.min(block);
        let draft_cap_1 = req1.2.min(block);
        let (temperature, top_k, top_p, min_p, is_stochastic, uniforms) = match req1.3 {
            Some((cfg, u)) => (cfg.temperature, cfg.top_k, cfg.top_p, cfg.min_p, true, u.to_vec()),
            None => (0.0f32, 0u32, 1.0f32, 0.0f32, false, Vec::new()),
        };

        // 1. Broadcast Rank 1's assignment so Rank 1 starts GPU drafting immediately.
        broadcast_step_command(
            dist_ctx,
            &StepCommand::DraftParallel {
                seq_id: seq_id_1,
                anchor_token: req1.1,
                draft_cap: draft_cap_1,
                temperature,
                top_k,
                top_p,
                min_p,
                is_stochastic,
                uniforms,
            },
        )?;

        // 2. Concurrently draft Request 0 locally on Rank 0's GPU.
        let pending0 = pending_dspark_hidden
            .remove(&req0.0)
            .filter(|pending| pending.kept_rows > 0);
        let cache0 = dspark_caches
            .get_mut(&req0.0)
            .ok_or(EngineError::RequestNotFound(req0.0))?;
        let DeepSeekV41Model {
            dspark,
            config,
            kernels,
            mla_kernels,
            embed,
            head,
            dspark_head,
            scratch,
            ..
        } = model;
        let weights = dspark.as_ref().ok_or_else(|| {
            EngineError::Backend("parallel DSpark missing drafter weights".to_string())
        })?;
        let cfg = &config.text_config;
        let drafter = DSparkDrafter {
            weights,
            cfg,
            kernels,
            mla_kernels,
            embed_weight: embed,
            head_weight: dspark_head.as_ref().unwrap_or(head),
        };
        let pending0_ref = pending0
            .as_ref()
            .map(|pending| (&pending.hidden, pending.kept_rows, pending.start_pos));
        let res0 = drafter.propose_single_stream(
            queue,
            cache0,
            pending0_ref,
            req0.1,
            draft_cap_0,
            req0.3,
            scratch,
        )?;

        // 3. Gather Rank 1's serialized SingleStreamDraftResult back to Rank 0.
        let rank1_bytes = gather_draft_result_from_rank1(dist_ctx, None)?.ok_or_else(|| {
            EngineError::Backend(
                "Rank 0 expected SingleStreamDraftResult bytes from Rank 1".to_string(),
            )
        })?;
        let res1 = decode_single_stream_draft_result(&rank1_bytes)?;
        if !res0.tokens.is_empty() || !res1.tokens.is_empty() {
            *tree_commit_in_flight = false;
        }
        Ok((res0, res1))
    }

    #[allow(clippy::type_complexity)]
    fn propose_dspark_stochastic_batch_impl(
        &mut self,
        requests: &[(RequestId, u32, usize, SamplingParams, Vec<f32>)],
    ) -> Result<Vec<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if self.model.dspark.is_none() {
            return Ok(vec![None; requests.len()]);
        }
        let all_batchable = requests.len() >= 2
            && requests.iter().all(|(id, _, max_draft, _, _)| {
                *max_draft > 0 && self.dspark_caches.contains_key(id)
            });
        if !all_batchable {
            let mut out = Vec::with_capacity(requests.len());
            for (id, anchor, max_draft, params, uniforms) in requests {
                out.push(self.propose_dspark_stochastic_impl(
                    *id,
                    *anchor,
                    *max_draft,
                    params,
                    uniforms,
                )?);
            }
            return Ok(out);
        }
        if self.dist.is_some() && self.model.parallel_dspark_active() {
            let mut out = Vec::with_capacity(requests.len());
            for pair in requests.chunks(2) {
                if pair.len() == 2 {
                    let (id0, a0, cap0, ref p0, ref u0) = pair[0];
                    let (id1, a1, cap1, ref p1, ref u1) = pair[1];
                    let (r0, r1) = self.propose_dspark_pair_parallel(
                        (id0, a0, cap0, Some((dspark_sampling_config(p0), u0.as_slice()))),
                        (id1, a1, cap1, Some((dspark_sampling_config(p1), u1.as_slice()))),
                    )?;
                    out.push(Some((
                        r0.tokens,
                        bf_spec::SparseDraftQ::new(r0.q_ids, r0.q_probs),
                        r0.confidences,
                    )));
                    out.push(Some((
                        r1.tokens,
                        bf_spec::SparseDraftQ::new(r1.q_ids, r1.q_probs),
                        r1.confidences,
                    )));
                } else {
                    let (id, anchor, max_draft, ref params, ref uniforms) = pair[0];
                    out.push(self.propose_dspark_stochastic_impl(
                        id, anchor, max_draft, params, uniforms,
                    )?);
                }
            }
            return Ok(out);
        }
        for (id, _, _, _, _) in requests {
            flush_pending_dspark(
                &mut self.model,
                &self.queue,
                &mut self.dspark_caches,
                &mut self.pending_dspark_hidden,
                *id,
            )?;
        }
        let DeepSeekV41Model {
            dspark,
            config,
            kernels,
            mla_kernels,
            embed,
            head,
            dspark_head,
            scratch,
            ..
        } = &mut self.model;
        let Some(weights) = dspark.as_ref() else {
            return Ok(vec![None; requests.len()]);
        };
        let cfg = &config.text_config;
        let block = cfg.dspark_block_size.max(1);
        let mut caches = Vec::with_capacity(requests.len());
        let mut anchors = Vec::with_capacity(requests.len());
        let mut max_drafts_per_req = Vec::with_capacity(requests.len());
        let mut samplings = Vec::with_capacity(requests.len());
        let mut uniforms_per_req = Vec::with_capacity(requests.len());
        for (id, anchor, max_draft, params, uniforms) in requests {
            caches.push(
                self.dspark_caches
                    .get(id)
                    .expect("dspark cache checked above"),
            );
            anchors.push(*anchor);
            max_drafts_per_req.push((*max_draft).min(block));
            samplings.push(dspark_sampling_config(params));
            uniforms_per_req.push(uniforms.as_slice());
        }
        let drafter = DSparkDrafter {
            weights,
            cfg,
            kernels,
            mla_kernels,
            embed_weight: embed,
            head_weight: dspark_head.as_ref().unwrap_or(head),
        };
        let batch = drafter.propose_draft_tokens_stochastic_batch_fast(
            &self.queue,
            &caches,
            &anchors,
            &max_drafts_per_req,
            &samplings,
            &uniforms_per_req,
            scratch,
        )?;
        if batch.iter().any(|res| !res.tokens.is_empty()) {
            self.tree_commit_in_flight = false;
        }
        Ok(batch
            .into_iter()
            .map(|res| {
                Some((
                    res.tokens,
                    bf_spec::SparseDraftQ::new(res.q_ids, res.q_probs),
                    res.confidences,
                ))
            })
            .collect())
    }

    fn forward_logits_batch_impl(
        &mut self,
        requests: &[(RequestId, u32, usize)],
        greedy: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        if requests.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if requests.len() > 8 {
            let mut out_logits = Vec::with_capacity(requests.len());
            let mut out_tokens = Vec::with_capacity(requests.len());
            for chunk in requests.chunks(8) {
                let (logits, tokens) =
                    self.forward_logits_batch_impl(chunk, greedy)?;
                out_logits.extend(logits);
                out_tokens.extend(tokens);
            }
            return Ok((out_logits, out_tokens));
        }
        if requests.len() == 1 {
            let (id, tok, start_pos) = requests[0];
            let (logits, tokens) = self.forward_tokens_impl(
                id,
                &[tok],
                &[],
                start_pos,
                false,
                greedy,
                false,
            )?;
            if greedy {
                return Ok((Vec::new(), tokens));
            }
            return Ok((
                vec![logits.into_iter().next().unwrap_or_default()],
                Vec::new(),
            ));
        }
        let Self {
            model,
            queue,
            dist,
            seq_ids,
            caches,
            engram_histories,
            token_histories,
            verify_snapshots,
            ..
        } = self;
        let depth = model
            .config
            .text_config
            .engram_max_ngram_size
            .saturating_sub(1);
        let mut kv_storage: Vec<Vec<LayerKvCache>> =
            Vec::with_capacity(requests.len());
        let mut hist_storage: Vec<Vec<i64>> =
            Vec::with_capacity(requests.len());
        let mut tokens = Vec::with_capacity(requests.len());
        let mut start_positions = Vec::with_capacity(requests.len());
        let mut removed_ids: Vec<RequestId> = Vec::with_capacity(requests.len());
        let mut removed_snapshots: Vec<(RequestId, VerifySnapshot)> =
            Vec::new();
        for &(id, tok, start_pos) in requests {
            if let Some(snapshot) = verify_snapshots.remove(&id) {
                removed_snapshots.push((id, snapshot));
            }
            let Some(kv) = caches.remove(&id) else {
                for ((restored_id, kv), hist) in removed_ids
                    .iter()
                    .copied()
                    .zip(kv_storage.into_iter())
                    .zip(hist_storage.into_iter())
                {
                    caches.insert(restored_id, kv);
                    engram_histories.insert(restored_id, hist);
                }
                for (restored_id, snapshot) in removed_snapshots {
                    verify_snapshots.insert(restored_id, snapshot);
                }
                return Err(EngineError::RequestNotFound(id));
            };
            let hist = engram_histories
                .remove(&id)
                .unwrap_or_else(|| vec![-1i64; depth]);
            kv_storage.push(kv);
            hist_storage.push(hist);
            removed_ids.push(id);
            tokens.push(tok);
            start_positions.push(start_pos);
        }
        let broadcast_res = if let Some(dist_ctx) = dist.as_ref() {
            let mut items = Vec::with_capacity(requests.len());
            let mut missing = None;
            for &(id, tok, start_pos) in requests {
                if let Some(&seq_id) = seq_ids.get(&id) {
                    items.push(RaggedBatchItem {
                        seq_id,
                        tokens: vec![tok],
                        start_pos,
                        capture_dspark: false,
                    });
                } else {
                    missing = Some(id);
                    break;
                }
            }
            if let Some(id) = missing {
                Err(EngineError::RequestNotFound(id))
            } else {
                broadcast_step_command(dist_ctx, &StepCommand::ForwardRaggedBatch { items })
            }
        } else {
            Ok(())
        };
        let result = match broadcast_res {
            Ok(()) => {
                let mut kv_slices: Vec<&mut [LayerKvCache]> = kv_storage
                    .iter_mut()
                    .map(|kv| kv.as_mut_slice())
                    .collect();
                let mut hist_refs: Vec<&mut Vec<i64>> =
                    hist_storage.iter_mut().collect();
                if greedy {
                    let slices: Vec<&[u32]> =
                        tokens.iter().map(std::slice::from_ref).collect();
                    model
                        .forward_ragged_batch_greedy(
                            queue,
                            &slices,
                            &mut kv_slices,
                            &mut hist_refs,
                            &start_positions,
                            None,
                        )
                        .map_err(EngineError::from)
                } else {
                    model
                        .forward_decode_batch(
                            queue,
                            &tokens,
                            &mut kv_slices,
                            &mut hist_refs,
                            &start_positions,
                        )
                        .map_err(EngineError::from)
                }
            }
            Err(err) => Err(err),
        };
        for (((id, _, _), kv), hist) in requests
            .iter()
            .zip(kv_storage.into_iter())
            .zip(hist_storage.into_iter())
        {
            caches.insert(*id, kv);
            engram_histories.insert(*id, hist);
        }
        let output = result?;
        let rows = output.rows;
        let vocab = output.vocab_size;
        let mut logits = Vec::new();
        let mut greedy_tokens = Vec::new();
        if greedy {
            greedy_tokens = output.greedy_tokens.clone().unwrap_or_default();
        } else if vocab > 0 && rows > 0 {
            let bytes = output.logits.as_bytes();
            if let Ok(flat) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
                if flat.len() >= rows * vocab {
                    for row in 0..rows {
                        logits.push(flat[row * vocab..(row + 1) * vocab].to_vec());
                    }
                }
            } else {
                let flat = output.logits_f32();
                if flat.len() >= rows * vocab {
                    for row in 0..rows {
                        logits.push(flat[row * vocab..(row + 1) * vocab].to_vec());
                    }
                }
            }
        }
        for &(id, tok, start_pos) in requests {
            let tokens_hist = token_histories.entry(id).or_default();
            if start_pos == 0 {
                tokens_hist.clear();
            }
            if tokens_hist.len() > start_pos {
                tokens_hist.truncate(start_pos);
            }
            if tokens_hist.len() < start_pos {
                tokens_hist.resize(start_pos, 0);
            }
            tokens_hist.push(tok);
        }
        Ok((logits, greedy_tokens))
    }

    fn forward_verify_batch_impl(
        &mut self,
        requests: &[(RequestId, Vec<u32>, usize)],
        greedy: bool,
    ) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<u32>>)> {
        if requests.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if requests.len() == 1 {
            let (id, tokens, start_pos) = &requests[0];
            let (logits, greedy_tokens) =
                self.forward_tokens_impl(*id, tokens, &[], *start_pos, true, greedy, false)?;
            if greedy {
                return Ok((Vec::new(), vec![greedy_tokens]));
            }
            return Ok((vec![logits], Vec::new()));
        }
        let total_rows: usize = requests.iter().map(|(_, t, _)| t.len()).sum();
        if requests.len() > MAX_FUSED_VERIFY_REQUESTS
            || total_rows > MAX_FUSED_VERIFY_ROWS
        {
            // Partition into chunks that satisfy the model's ragged-batch
            // limits (<= 8 requests and <= 16 total rows) so concurrent
            // cohorts larger than the old single-batch cap still run fused
            // chunks instead of falling back to sequential per-request calls.
            let mut out_logits = Vec::with_capacity(requests.len());
            let mut out_tokens = Vec::with_capacity(requests.len());
            let mut start = 0usize;
            while start < requests.len() {
                let mut end = start + 1;
                let mut chunk_rows = requests[start].1.len();
                while end < requests.len()
                    && end - start < MAX_FUSED_VERIFY_REQUESTS
                {
                    let rows = requests[end].1.len();
                    if chunk_rows + rows > MAX_FUSED_VERIFY_ROWS {
                        break;
                    }
                    chunk_rows += rows;
                    end += 1;
                }
                let (logits, greedy_tokens) = self
                    .forward_verify_batch_impl(&requests[start..end], greedy)?;
                if greedy {
                    out_tokens.extend(greedy_tokens);
                } else {
                    out_logits.extend(logits);
                }
                start = end;
            }
            return Ok((out_logits, out_tokens));
        }
        let request_refs: Vec<(RequestId, &[u32], usize)> = requests
            .iter()
            .map(|(id, tokens, start_pos)| {
                (*id, tokens.as_slice(), *start_pos)
            })
            .collect();
        let capture_flags = vec![true; requests.len()];
        let output = self.execute_fused_verify_batch(
            &request_refs,
            &capture_flags,
            |model, queue, token_slices, kv_slices, hist_refs, start_positions, capture_opt| {
                if greedy {
                    model.forward_ragged_batch_greedy(
                        queue,
                        token_slices,
                        kv_slices,
                        hist_refs,
                        start_positions,
                        capture_opt,
                    )
                } else {
                    model.forward_ragged_batch(
                        queue,
                        token_slices,
                        kv_slices,
                        hist_refs,
                        start_positions,
                        capture_opt,
                    )
                }
            },
        )?;

        let rows = output.rows;
        let vocab = output.vocab_size;
        let mut all_logits: Vec<Vec<f32>> = Vec::new();
        let mut all_tokens: Vec<u32> = Vec::new();
        if greedy {
            all_tokens = output.greedy_tokens.clone().unwrap_or_default();
        } else if vocab > 0 && rows > 0 {
            let bytes = output.logits.as_bytes();
            if let Ok(flat) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
                if flat.len() >= rows * vocab {
                    for row in 0..rows {
                        all_logits
                            .push(flat[row * vocab..(row + 1) * vocab].to_vec());
                    }
                }
            } else {
                let flat = output.logits_f32();
                if flat.len() >= rows * vocab {
                    for row in 0..rows {
                        all_logits
                            .push(flat[row * vocab..(row + 1) * vocab].to_vec());
                    }
                }
            }
        }
        let mut logits = Vec::with_capacity(requests.len());
        let mut tokens_out = Vec::with_capacity(requests.len());
        let mut row_off = 0usize;
        for (_, tokens, _) in requests {
            let n = tokens.len();
            if greedy {
                let end = (row_off + n).min(all_tokens.len());
                tokens_out.push(if row_off < end {
                    all_tokens[row_off..end].to_vec()
                } else {
                    Vec::new()
                });
            } else {
                let end = (row_off + n).min(all_logits.len());
                logits.push(if row_off < end {
                    all_logits[row_off..end].to_vec()
                } else {
                    Vec::new()
                });
            }
            row_off += n;
        }

        Ok((logits, tokens_out))
    }

    /// Shared fused ragged-batch forward driver: manages per-request KV,
    /// Engram, DSpark capture buffers, and verify snapshots identically for
    /// greedy, dense, and stochastic sparse verification.
    #[allow(clippy::too_many_arguments)]
    fn execute_fused_verify_batch<F>(
        &mut self,
        requests: &[(RequestId, &[u32], usize)],
        capture_flags: &[bool],
        call: F,
    ) -> Result<ForwardOutput>
    where
        F: FnOnce(
            &mut DeepSeekV41Model,
            &CommandQueue,
            &[&[u32]],
            &mut [&mut [LayerKvCache]],
            &mut [&mut Vec<i64>],
            &[usize],
            Option<&mut [&mut [Buffer]]>,
        ) -> anyhow::Result<ForwardOutput>,
    {
        self.sync_before_cpu_kv_access()?;
        let Self {
            model,
            queue,
            dist,
            seq_ids,
            caches,
            engram_histories,
            dspark_caches,
            pending_dspark_hidden,
            tree_verify_hidden: _,
            token_histories,
            image_spans: _,
            verify_snapshots,
            prefix_store: _,
            last_stochastic_partial_fallback_rows: _,
            tree_commit_in_flight: _,
            ..
        } = self;
        let depth = model
            .config
            .text_config
            .engram_max_ngram_size
            .saturating_sub(1);
        let window = model.config.text_config.sliding_window.max(1);
        let head_dim = model.config.text_config.head_dim;
        let target_count = model
            .config
            .text_config
            .dspark_target_layer_ids
            .len()
            .max(1);
        let hidden_cols = target_count * model.config.text_config.hidden_size;
        let want_capture_flags: Vec<bool> = requests
            .iter()
            .enumerate()
            .map(|(req, _)| {
                capture_flags.get(req).copied().unwrap_or(true)
                    && model.dspark.is_some()
            })
            .collect();
        let any_capture = want_capture_flags.iter().any(|&flag| flag);

        let mut capture_bufs: Vec<Vec<Buffer>> = Vec::new();
        if any_capture {
            for (_, tokens, _) in requests {
                let bytes = tokens
                    .len()
                    .max(1)
                    .checked_mul(hidden_cols)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(|| {
                        anyhow::anyhow!("dspark capture buffer size overflow")
                    })?;
                capture_bufs.push(vec![model.device.new_buffer(bytes)?]);
            }
        }

        let mut kv_storage: Vec<Vec<LayerKvCache>> =
            Vec::with_capacity(requests.len());
        let mut hist_storage: Vec<Vec<i64>> =
            Vec::with_capacity(requests.len());
        let mut removed_ids: Vec<RequestId> = Vec::with_capacity(requests.len());
        let mut removed_snapshots: Vec<(RequestId, VerifySnapshot)> = Vec::new();
        let mut should_snaps: Vec<bool> = Vec::with_capacity(requests.len());
        let mut layer_snapshots: Vec<Option<Vec<LayerVerifySnapshot>>> =
            Vec::with_capacity(requests.len());
        for (id, tokens, start_pos) in requests {
            if let Some(snapshot) = verify_snapshots.remove(id) {
                removed_snapshots.push((*id, snapshot));
            }
            let Some(kv) = caches.remove(id) else {
                for ((restored_id, kv), hist) in removed_ids
                    .iter()
                    .copied()
                    .zip(kv_storage.into_iter())
                    .zip(hist_storage.into_iter())
                {
                    caches.insert(restored_id, kv);
                    engram_histories.insert(restored_id, hist);
                }
                for (restored_id, snapshot) in removed_snapshots {
                    verify_snapshots.insert(restored_id, snapshot);
                }
                return Err(EngineError::RequestNotFound(*id));
            };
            let hist = engram_histories
                .remove(id)
                .unwrap_or_else(|| vec![-1i64; depth]);
            let should_snapshot = tokens.len() > 1
                && *start_pos > 0
                && tokens.len() <= window;
            let snap = if should_snapshot {
                Some(snapshot_layer_kv(&kv, tokens.len()))
            } else {
                None
            };
            should_snaps.push(should_snapshot);
            layer_snapshots.push(snap);
            kv_storage.push(kv);
            hist_storage.push(hist);
            removed_ids.push(*id);
        }

        let token_slices: Vec<&[u32]> =
            requests.iter().map(|(_, t, _)| *t).collect();
        let start_positions: Vec<usize> =
            requests.iter().map(|(_, _, s)| *s).collect();
        let broadcast_res = if let Some(dist_ctx) = dist.as_ref() {
            let mut items = Vec::with_capacity(requests.len());
            let mut missing = None;
            for (req_idx, (id, tokens, start_pos)) in requests.iter().enumerate() {
                if let Some(&seq_id) = seq_ids.get(id) {
                    items.push(RaggedBatchItem {
                        seq_id,
                        tokens: tokens.to_vec(),
                        start_pos: *start_pos,
                        capture_dspark: want_capture_flags[req_idx],
                    });
                } else {
                    missing = Some(*id);
                    break;
                }
            }
            if let Some(id) = missing {
                Err(EngineError::RequestNotFound(id))
            } else {
                broadcast_step_command(dist_ctx, &StepCommand::ForwardRaggedBatch { items })
            }
        } else {
            Ok(())
        };
        let result = match broadcast_res {
            Ok(()) => {
                let mut kv_slices: Vec<&mut [LayerKvCache]> = kv_storage
                    .iter_mut()
                    .map(|kv| kv.as_mut_slice())
                    .collect();
                let mut hist_refs: Vec<&mut Vec<i64>> =
                    hist_storage.iter_mut().collect();
                let mut capture_slices: Vec<&mut [Buffer]> = capture_bufs
                    .iter_mut()
                    .map(|v| v.as_mut_slice())
                    .collect();
                let capture_opt = if any_capture {
                    Some(capture_slices.as_mut_slice())
                } else {
                    None
                };
                call(
                    model,
                    queue,
                    &token_slices,
                    &mut kv_slices,
                    &mut hist_refs,
                    &start_positions,
                    capture_opt,
                )
                .map_err(EngineError::from)
            }
            Err(err) => Err(err),
        };
        for (((id, _, _), kv), hist) in requests
            .iter()
            .zip(kv_storage.into_iter())
            .zip(hist_storage.into_iter())
        {
            caches.insert(*id, kv);
            engram_histories.insert(*id, hist);
        }
        let output = result?;

        for (id, _, _) in requests {
            flush_pending_dspark(
                model,
                queue,
                dspark_caches,
                pending_dspark_hidden,
                *id,
            )?;
        }

        for (id, tokens, start_pos) in requests {
            let tokens_hist = token_histories.entry(*id).or_default();
            if *start_pos == 0 {
                tokens_hist.clear();
            }
            if tokens_hist.len() > *start_pos {
                tokens_hist.truncate(*start_pos);
            }
            if tokens_hist.len() < *start_pos {
                tokens_hist.resize(*start_pos, 0);
            }
            tokens_hist.extend_from_slice(tokens);
        }

        let mut dspark_snaps: Vec<Option<DSparkVerifySnapshot>> =
            vec![None; requests.len()];
        if any_capture {
            let main_cols = dspark_main_hidden_cols(&model.config.text_config);
            for (req, (id, tokens, start_pos)) in requests.iter().enumerate() {
                if !want_capture_flags[req] {
                    continue;
                }
                let Some(dspark_cache) = dspark_caches.get_mut(id) else {
                    continue;
                };
                let n_rows = tokens.len();
                let hidden_ok = n_rows > 0
                    && !capture_bufs[req].is_empty()
                    && hidden_cols == main_cols;
                if hidden_ok && n_rows <= MAX_FUSED_VERIFY_ROWS {
                    pending_dspark_hidden.insert(
                        *id,
                        PendingDSparkContext {
                            hidden: capture_bufs[req][0].clone(),
                            start_pos: *start_pos,
                            total_rows: n_rows,
                            kept_rows: n_rows,
                        },
                    );
                    continue;
                }
                let pre_snap = if should_snaps[req] {
                    Some(snapshot_dspark_cache(dspark_cache, head_dim, n_rows))
                } else {
                    None
                };
                if hidden_ok {
                    append_dspark_context(
                        model,
                        queue,
                        dspark_cache,
                        &capture_bufs[req][0],
                        n_rows,
                        hidden_cols,
                        *start_pos,
                    )?;
                }
                if let Some(snap) = pre_snap
                    && n_rows > 0
                    && dspark_cache.offset == *start_pos + n_rows
                {
                    dspark_snaps[req] = Some(snap);
                }
            }
        }
        for (req, (id, tokens, start_pos)) in requests.iter().enumerate() {
            if should_snaps[req]
                && let Some(layers) = layer_snapshots[req].take()
            {
                verify_snapshots.insert(
                    *id,
                    VerifySnapshot {
                        start_pos: *start_pos,
                        verify_len: tokens.len(),
                        layers,
                        dspark: dspark_snaps[req].take(),
                    },
                );
            }
        }
        Ok(output)
    }

    fn forward_verify_batch_stochastic_sparse_impl(
        &mut self,
        requests: &[(RequestId, Vec<u32>, usize, bool, SamplingParams)],
    ) -> Result<(Vec<StochasticVerifyOutput>, Vec<usize>)> {
        if requests.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if requests.len() == 1 {
            let (id, tokens, start_pos, capture_dspark, params) = &requests[0];
            let (output, partial_rows) = self
                .forward_tokens_stochastic_sparse_impl(
                *id,
                tokens,
                *start_pos,
                *capture_dspark,
                params,
            )?;
            return Ok((vec![output], vec![partial_rows]));
        }
        let total_rows: usize =
            requests.iter().map(|(_, tokens, _, _, _)| tokens.len()).sum();
        if requests.len() > MAX_FUSED_VERIFY_REQUESTS
            || total_rows > MAX_FUSED_VERIFY_ROWS
        {
            let mut out = Vec::with_capacity(requests.len());
            let mut partial_rows = Vec::with_capacity(requests.len());
            let mut start = 0usize;
            while start < requests.len() {
                let mut end = start + 1;
                let mut chunk_rows = requests[start].1.len();
                while end < requests.len()
                    && end - start < MAX_FUSED_VERIFY_REQUESTS
                {
                    let rows = requests[end].1.len();
                    if chunk_rows + rows > MAX_FUSED_VERIFY_ROWS {
                        break;
                    }
                    chunk_rows += rows;
                    end += 1;
                }
                let (chunk_out, chunk_partials) = self
                    .forward_verify_batch_stochastic_sparse_impl(
                        &requests[start..end],
                    )?;
                out.extend(chunk_out);
                partial_rows.extend(chunk_partials);
                start = end;
            }
            return Ok((out, partial_rows));
        }

        let request_refs: Vec<(RequestId, &[u32], usize)> = requests
            .iter()
            .map(|(id, tokens, start_pos, _, _)| {
                (*id, tokens.as_slice(), *start_pos)
            })
            .collect();
        let capture_flags: Vec<bool> =
            requests.iter().map(|(_, _, _, flag, _)| *flag).collect();
        let all_untruncated = requests
            .iter()
            .all(|(_, _, _, _, params)| is_untruncated_softmax(params));
        let filters: Vec<StochasticTargetFilter> = if all_untruncated {
            Vec::new()
        } else {
            requests
                .iter()
                .map(|(_, _, _, _, params)| stochastic_target_filter(params))
                .collect()
        };
        let row_counts: Vec<usize> =
            requests.iter().map(|(_, tokens, _, _, _)| tokens.len()).collect();
        let params_list: Vec<&SamplingParams> =
            requests.iter().map(|(_, _, _, _, params)| params).collect();
        let output = self.execute_fused_verify_batch(
            &request_refs,
            &capture_flags,
            |model, queue, token_slices, kv_slices, hist_refs, start_positions, capture_opt| {
                if all_untruncated {
                    model.forward_ragged_batch(
                        queue,
                        token_slices,
                        kv_slices,
                        hist_refs,
                        start_positions,
                        capture_opt,
                    )
                } else {
                    model.forward_ragged_batch_stochastic(
                        queue,
                        token_slices,
                        kv_slices,
                        hist_refs,
                        start_positions,
                        capture_opt,
                        &filters,
                    )
                }
            },
        )?;
        Ok(stochastic_outputs_from_batch(
            output,
            &row_counts,
            &params_list,
        ))
    }

    /// Run the reusable GPU softmax-normalization kernel over `[rows, vocab]`
    /// and read back `(max, sum_exp)` per row.
    fn softmax_norm_rows(
        &mut self,
        logits: &Buffer,
        rows: usize,
        vocab: usize,
        inv_temps: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if rows == 0 || vocab == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if rows > SOFTMAX_NORM_MAX_ROWS || inv_temps.len() < rows {
            return Err(EngineError::Backend(format!(
                "softmax norm rows {rows} exceeds scratch capacity \
                 {SOFTMAX_NORM_MAX_ROWS}"
            )));
        }
        let temp_bytes = bytemuck::cast_slice::<f32, u8>(inv_temps);
        let write_len = rows * 4;
        self.softmax_inv_temps.as_bytes_mut()[..write_len]
            .copy_from_slice(&temp_bytes[..write_len]);
        let cb = self.queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            self.model.kernels.v41_softmax_row_norm_f32(
                &mut enc,
                logits,
                &self.softmax_inv_temps,
                &self.softmax_max,
                &self.softmax_sum_exp,
                rows as u32,
                vocab as u32,
            );
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
        let max_bytes = &self.softmax_max.as_bytes()[..rows * 4];
        let sum_bytes = &self.softmax_sum_exp.as_bytes()[..rows * 4];
        let max_vals = bytemuck::try_cast_slice::<u8, f32>(max_bytes)
            .map(|values| values.to_vec())
            .unwrap_or_else(|_| decode_f32_le(max_bytes, rows));
        let sum_exps = bytemuck::try_cast_slice::<u8, f32>(sum_bytes)
            .map(|values| values.to_vec())
            .unwrap_or_else(|_| decode_f32_le(sum_bytes, rows));
        Ok((max_vals, sum_exps))
    }

    /// Dispatch `v41_softmax_sample_residual_f32` on one selected logits row.
    #[allow(clippy::too_many_arguments)]
    fn sample_residual_row(
        &mut self,
        logits: &Buffer,
        row: usize,
        vocab: usize,
        max_val: f32,
        temperature: f32,
        sum_exp: f32,
        eta: f32,
        q_pairs: &[(u32, f64)],
        u_draw: f32,
    ) -> Result<(u32, f32)> {
        if vocab == 0 || q_pairs.len() > RESIDUAL_SAMPLE_Q_MAX {
            return Ok((u32::MAX, 0.0));
        }
        if !q_pairs.is_empty() {
            let id_bytes = self.sample_q_ids.as_bytes_mut();
            let prob_bytes = self.sample_q_probs.as_bytes_mut();
            for (idx, &(id, p)) in q_pairs.iter().enumerate() {
                let off = idx * 4;
                id_bytes[off..off + 4].copy_from_slice(&id.to_le_bytes());
                prob_bytes[off..off + 4]
                    .copy_from_slice(&(p as f32).to_le_bytes());
            }
        }
        let row_offset = row
            .checked_mul(vocab)
            .and_then(|value| value.checked_mul(4))
            .ok_or_else(|| {
                EngineError::Backend("logits row offset overflow".to_string())
            })?;
        let cb = self.queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            self.model.kernels.v41_softmax_sample_residual_f32(
                &mut enc,
                logits,
                row_offset,
                &self.sample_q_ids,
                &self.sample_q_probs,
                &self.sample_out_token,
                &self.sample_out_mass,
                vocab as u32,
                q_pairs.len() as u32,
                max_val,
                1.0 / temperature,
                1.0 / sum_exp,
                eta,
                u_draw,
            );
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
        let tok_bytes = &self.sample_out_token.as_bytes()[..4];
        let token = u32::from_le_bytes([
            tok_bytes[0],
            tok_bytes[1],
            tok_bytes[2],
            tok_bytes[3],
        ]);
        let mass_bytes = &self.sample_out_mass.as_bytes()[..4];
        let mass = f32::from_le_bytes([
            mass_bytes[0],
            mass_bytes[1],
            mass_bytes[2],
            mass_bytes[3],
        ]);
        Ok((token, mass))
    }

    /// Sample one replacement/bonus token for an untruncated-softmax row,
    /// using the GPU residual kernel unless the lossless safety gate requests
    /// the single-row CPU FP64 fallback.
    #[allow(clippy::too_many_arguments)]
    fn sample_untruncated_row_with_fallback(
        &mut self,
        logits: &Buffer,
        bytes: &[u8],
        global_row: usize,
        vocab: usize,
        temperature: f32,
        max_val: f32,
        sum_exp: f32,
        is_bonus: bool,
        eta: f64,
        q_pairs: &[(u32, f64)],
        residual_mass: f64,
        uniform: f64,
    ) -> Result<(u32, usize)> {
        let invalid_norm =
            !max_val.is_finite() || !sum_exp.is_finite() || sum_exp <= 0.0;
        let near_zero_residual = !is_bonus && residual_mass < 1e-4;
        let active_q_pairs: &[(u32, f64)] = if is_bonus { &[] } else { q_pairs };
        let q_supported = active_q_pairs.len() <= RESIDUAL_SAMPLE_Q_MAX;
        if invalid_norm || near_zero_residual || !q_supported {
            let row_logits =
                read_logits_row_from_bytes(bytes, global_row, vocab)
                    .unwrap_or_default();
            let token = cpu_sample_untruncated_residual(
                &row_logits,
                temperature,
                eta,
                active_q_pairs,
                if is_bonus { 1.0 } else { residual_mass },
                uniform,
            );
            return Ok((token, 1));
        }
        let u_draw = clamp_u_draw_f32(uniform);
        let eta_f32 = if is_bonus { 1.0 } else { eta as f32 };
        let (token, _mass) = self.sample_residual_row(
            logits,
            global_row,
            vocab,
            max_val,
            temperature,
            sum_exp,
            eta_f32,
            active_q_pairs,
            u_draw,
        )?;
        if token == u32::MAX {
            let row_logits =
                read_logits_row_from_bytes(bytes, global_row, vocab)
                    .unwrap_or_default();
            let token = cpu_sample_untruncated_residual(
                &row_logits,
                temperature,
                eta,
                active_q_pairs,
                if is_bonus { 1.0 } else { residual_mass },
                uniform,
            );
            return Ok((token, 1));
        }
        Ok((token, 0))
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_block_untruncated_impl(
        &mut self,
        request_id: RequestId,
        forward_tokens: &[u32],
        draft_tokens: &[u32],
        draft_q: Option<&bf_spec::SparseDraftQ>,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
        uniforms: &[f64],
        bonus_uniform: f64,
    ) -> Result<UntruncatedSoftmaxVerifyOutcome> {
        let output = self.execute_single_forward(
            request_id,
            forward_tokens,
            &[],
            start_pos,
            capture_dspark,
            false,
            |model, queue, kv, history, want_capture| {
                model.forward_tokens_with_engram_history(
                    queue,
                    forward_tokens,
                    kv.as_mut_slice(),
                    history,
                    start_pos,
                    want_capture,
                )
            },
        )?;
        let rows = output.rows;
        let vocab = output.vocab_size;
        let k = draft_tokens.len();
        if rows == 0 || vocab == 0 || rows <= k {
            let bytes = output.logits.as_bytes();
            let row_logits =
                read_logits_row_from_bytes(bytes, 0, vocab).unwrap_or_default();
            let token = cpu_sample_untruncated_residual(
                &row_logits,
                params.temperature,
                1.0,
                &[],
                1.0,
                bonus_uniform,
            );
            return Ok(UntruncatedSoftmaxVerifyOutcome {
                accepted: 0,
                bonus_token: token,
                partial_fallback_rows: 1,
            });
        }
        let temperature = params.temperature;
        let mut inv_temps = [0.0f32; SOFTMAX_NORM_MAX_ROWS];
        let inv_temp_len = rows.min(SOFTMAX_NORM_MAX_ROWS);
        inv_temps[..inv_temp_len].fill(1.0 / temperature);
        let (max_vals, sum_exps) = self.softmax_norm_rows(
            &output.logits,
            rows,
            vocab,
            &inv_temps[..inv_temp_len],
        )?;
        let bytes = output.logits.as_bytes();
        let flat = bytemuck::try_cast_slice::<u8, f32>(bytes).ok();
        let decision = if k == 0 {
            BlockVerifyDecision {
                accepted: 0,
                sample_row: 0,
                is_bonus: true,
                eta_at_row: 1.0,
                residual_mass: 1.0,
            }
        } else {
            let support = build_block_support_target(
                bytes,
                flat,
                0,
                vocab,
                draft_tokens,
                draft_q,
                &max_vals,
                &sum_exps,
                temperature,
            );
            verify_block_exact_from_support(
                draft_tokens,
                draft_q,
                &support,
                uniforms,
            )
        };
        let sample_row = decision.sample_row.min(rows - 1);
        let q_pairs = if decision.is_bonus {
            Vec::new()
        } else {
            q_row_pairs_from_sparse_row(
                draft_q,
                sample_row,
                draft_tokens.get(sample_row).copied().unwrap_or(0),
            )
        };
        let max_val = max_vals.get(sample_row).copied().unwrap_or(f32::NAN);
        let sum_exp = sum_exps.get(sample_row).copied().unwrap_or(f32::NAN);
        let (bonus_token, partial) = self.sample_untruncated_row_with_fallback(
            &output.logits,
            bytes,
            sample_row,
            vocab,
            temperature,
            max_val,
            sum_exp,
            decision.is_bonus,
            decision.eta_at_row,
            &q_pairs,
            decision.residual_mass,
            bonus_uniform,
        )?;
        Ok(UntruncatedSoftmaxVerifyOutcome {
            accepted: decision.accepted.min(k),
            bonus_token,
            partial_fallback_rows: partial,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_linear_tree_untruncated_impl(
        &mut self,
        request_id: RequestId,
        forward_tokens: &[u32],
        tree: &bf_spec::DraftTree,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<UntruncatedSoftmaxTreeOutcome> {
        let output = self.execute_single_forward(
            request_id,
            forward_tokens,
            &[],
            start_pos,
            capture_dspark,
            false,
            |model, queue, kv, history, want_capture| {
                model.forward_tokens_with_engram_history(
                    queue,
                    forward_tokens,
                    kv.as_mut_slice(),
                    history,
                    start_pos,
                    want_capture,
                )
            },
        )?;
        let rows = output.rows;
        let vocab = output.vocab_size;
        let n = tree.num_nodes();
        if rows < n || vocab == 0 || n == 0 {
            return Err(EngineError::Backend(format!(
                "linear tree untruncated verify rows={rows} vocab={vocab} \
                 tree_nodes={n}"
            )));
        }
        let temperature = params.temperature;
        let mut inv_temps = [0.0f32; SOFTMAX_NORM_MAX_ROWS];
        let inv_temp_len = rows.min(SOFTMAX_NORM_MAX_ROWS);
        inv_temps[..inv_temp_len].fill(1.0 / temperature);
        let (max_vals, sum_exps) = self.softmax_norm_rows(
            &output.logits,
            rows,
            vocab,
            &inv_temps[..inv_temp_len],
        )?;
        let bytes = output.logits.as_bytes();
        let flat = bytemuck::try_cast_slice::<u8, f32>(bytes).ok();
        let support = build_tree_support_target(
            bytes,
            flat,
            tree,
            vocab,
            &max_vals,
            &sum_exps,
            temperature,
        );
        let decision = {
            let mut uniform = || rng.next_f64();
            decide_tree_stochastic_from_support(tree, &support, &mut uniform)
        };
        let bonus_uniform = rng.next_f64();
        let sample_row = decision.sample_row.min(rows - 1);
        let q_pairs: &[(u32, f64)] = if decision.is_bonus {
            &[]
        } else {
            &decision.q_row_to_subtract
        };
        let max_val = max_vals.get(sample_row).copied().unwrap_or(f32::NAN);
        let sum_exp = sum_exps.get(sample_row).copied().unwrap_or(f32::NAN);
        let (bonus_token, partial) = self.sample_untruncated_row_with_fallback(
            &output.logits,
            bytes,
            sample_row,
            vocab,
            temperature,
            max_val,
            sum_exp,
            decision.is_bonus,
            decision.eta,
            q_pairs,
            decision.residual_mass,
            bonus_uniform,
        )?;
        Ok(UntruncatedSoftmaxTreeOutcome {
            winning_path: decision.path,
            bonus_token,
            partial_fallback_rows: partial,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_tree_untruncated_impl(
        &mut self,
        request_id: RequestId,
        tree: &bf_spec::DraftTree,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<UntruncatedSoftmaxTreeOutcome> {
        self.tree_verify_hidden.remove(&request_id);
        self.verify_snapshots.remove(&request_id);
        if let Some(cache) = self.dspark_caches.get(&request_id)
            && cache.offset != start_pos
        {
            return Err(EngineError::Backend(format!(
                "DSpark context offset {} != tree verify start_pos {start_pos}",
                cache.offset
            )));
        }
        if self.pending_dspark_hidden.contains_key(&request_id) {
            return Err(EngineError::Backend(
                "DSpark pending context must be consumed before tree verify"
                    .to_string(),
            ));
        }
        let want_capture = capture_dspark && self.model.dspark.is_some();
        let tree_mask = tree.ancestor_bitmasks();
        let input = TreeVerifyInput {
            tokens: &tree.tokens,
            parents: &tree.parents,
            depths: &tree.depths,
            tree_mask: &tree_mask,
        };
        let depth = self
            .model
            .config
            .text_config
            .engram_max_ngram_size
            .saturating_sub(1);
        let history = self
            .engram_histories
            .get(&request_id)
            .cloned()
            .unwrap_or_else(|| vec![-1i64; depth]);
        let mut output = {
            let Some(kv) = self.caches.get_mut(&request_id) else {
                return Err(EngineError::RequestNotFound(request_id));
            };
            if let Some(dist_ctx) = self.dist.as_ref() {
                let seq_id = *self
                    .seq_ids
                    .get(&request_id)
                    .ok_or(EngineError::RequestNotFound(request_id))?;
                broadcast_step_command(
                    dist_ctx,
                    &StepCommand::ForwardTreeVerify {
                        seq_id,
                        tokens: tree.tokens.clone(),
                        parents: tree.parents.clone(),
                        depths: tree.depths.clone(),
                        tree_mask: tree_mask.clone(),
                        start_pos,
                        capture_dspark: want_capture,
                    },
                )?;
            }
            self.model.forward_tree_verify(
                &self.queue,
                &input,
                kv,
                &history,
                start_pos,
                want_capture,
                false,
                None,
            )?
        };
        if output.rows != tree.num_nodes() {
            return Err(EngineError::Backend(format!(
                "tree verify returned {} rows for {} tree nodes",
                output.rows,
                tree.num_nodes()
            )));
        }
        let dspark_hidden_rows = output.dspark_hidden_rows;
        let dspark_hidden_cols = output.dspark_hidden_cols;
        let dspark_hidden = if want_capture {
            output.dspark_hidden.take()
        } else {
            None
        };
        let rows = output.rows;
        let vocab = output.vocab_size;
        let temperature = params.temperature;
        let mut inv_temps = [0.0f32; SOFTMAX_NORM_MAX_ROWS];
        let inv_temp_len = rows.min(SOFTMAX_NORM_MAX_ROWS);
        inv_temps[..inv_temp_len].fill(1.0 / temperature);
        let (max_vals, sum_exps) = self.softmax_norm_rows(
            &output.logits,
            rows,
            vocab,
            &inv_temps[..inv_temp_len],
        )?;
        let bytes = output.logits.as_bytes();
        let flat = bytemuck::try_cast_slice::<u8, f32>(bytes).ok();
        let support = build_tree_support_target(
            bytes,
            flat,
            tree,
            vocab,
            &max_vals,
            &sum_exps,
            temperature,
        );
        let decision = {
            let mut uniform = || rng.next_f64();
            decide_tree_stochastic_from_support(tree, &support, &mut uniform)
        };
        let bonus_uniform = rng.next_f64();
        let sample_row = decision.sample_row.min(rows - 1);
        let q_pairs: &[(u32, f64)] = if decision.is_bonus {
            &[]
        } else {
            &decision.q_row_to_subtract
        };
        let max_val = max_vals.get(sample_row).copied().unwrap_or(f32::NAN);
        let sum_exp = sum_exps.get(sample_row).copied().unwrap_or(f32::NAN);
        let (bonus_token, partial) = self.sample_untruncated_row_with_fallback(
            &output.logits,
            bytes,
            sample_row,
            vocab,
            temperature,
            max_val,
            sum_exp,
            decision.is_bonus,
            decision.eta,
            q_pairs,
            decision.residual_mass,
            bonus_uniform,
        )?;
        if let Some(hidden) = dspark_hidden.as_ref() {
            self.tree_verify_hidden.insert(
                request_id,
                CapturedTreeDSparkHidden {
                    hidden: hidden.clone(),
                    rows: dspark_hidden_rows,
                    cols: dspark_hidden_cols,
                },
            );
        }
        self.last_stochastic_partial_fallback_rows = vec![partial];
        Ok(UntruncatedSoftmaxTreeOutcome {
            winning_path: decision.path,
            bonus_token,
            partial_fallback_rows: partial,
        })
    }

    fn verify_batch_untruncated_impl(
        &mut self,
        items: &[UntruncatedSoftmaxBatchItem],
    ) -> Result<Vec<UntruncatedSoftmaxVerifyOutcome>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let total_rows: usize =
            items.iter().map(|item| item.forward_tokens.len()).sum();
        if items.len() > MAX_FUSED_VERIFY_REQUESTS
            || total_rows > MAX_FUSED_VERIFY_ROWS
        {
            let mut out = Vec::with_capacity(items.len());
            let mut start = 0usize;
            while start < items.len() {
                let mut end = start + 1;
                let mut chunk_rows = items[start].forward_tokens.len();
                while end < items.len()
                    && end - start < MAX_FUSED_VERIFY_REQUESTS
                {
                    let rows = items[end].forward_tokens.len();
                    if chunk_rows + rows > MAX_FUSED_VERIFY_ROWS {
                        break;
                    }
                    chunk_rows += rows;
                    end += 1;
                }
                let chunk =
                    self.verify_batch_untruncated_impl(&items[start..end])?;
                out.extend(chunk);
                start = end;
            }
            return Ok(out);
        }
        let request_refs: Vec<(RequestId, &[u32], usize)> = items
            .iter()
            .map(|item| {
                (
                    item.request_id,
                    item.forward_tokens.as_slice(),
                    item.start_pos,
                )
            })
            .collect();
        let capture_flags: Vec<bool> =
            items.iter().map(|item| item.capture_dspark).collect();
        let output = self.execute_fused_verify_batch(
            &request_refs,
            &capture_flags,
            |model,
             queue,
             token_slices,
             kv_slices,
             hist_refs,
             start_positions,
             capture_opt| {
                model.forward_ragged_batch(
                    queue,
                    token_slices,
                    kv_slices,
                    hist_refs,
                    start_positions,
                    capture_opt,
                )
            },
        )?;
        let rows = output.rows;
        let vocab = output.vocab_size;
        if rows == 0 || vocab == 0 {
            return Err(EngineError::Backend(format!(
                "batch untruncated verify returned rows={rows} vocab={vocab}"
            )));
        }
        let mut inv_temps = Vec::with_capacity(rows);
        for item in items {
            let inv = 1.0 / item.params.temperature;
            for _ in 0..item.forward_tokens.len() {
                inv_temps.push(inv);
            }
        }
        if inv_temps.len() != rows {
            return Err(EngineError::Backend(format!(
                "batch untruncated verify rows {rows} != expected {}",
                inv_temps.len()
            )));
        }
        let (max_vals, sum_exps) =
            self.softmax_norm_rows(&output.logits, rows, vocab, &inv_temps)?;
        let bytes = output.logits.as_bytes();
        let flat = bytemuck::try_cast_slice::<u8, f32>(bytes).ok();
        let mut out = Vec::with_capacity(items.len());
        let mut row_off = 0usize;
        for item in items {
            let item_rows = item.forward_tokens.len();
            let k = item.draft_tokens.len();
            if item_rows == 0 || k + 1 > item_rows {
                out.push(UntruncatedSoftmaxVerifyOutcome {
                    accepted: 0,
                    bonus_token: 0,
                    partial_fallback_rows: 1,
                });
                row_off += item_rows;
                continue;
            }
            let decision = if k == 0 {
                BlockVerifyDecision {
                    accepted: 0,
                    sample_row: 0,
                    is_bonus: true,
                    eta_at_row: 1.0,
                    residual_mass: 1.0,
                }
            } else {
                let support = build_block_support_target(
                    bytes,
                    flat,
                    row_off,
                    vocab,
                    &item.draft_tokens,
                    item.draft_q.as_ref(),
                    &max_vals,
                    &sum_exps,
                    item.params.temperature,
                );
                verify_block_exact_from_support(
                    &item.draft_tokens,
                    item.draft_q.as_ref(),
                    &support,
                    &item.uniforms,
                )
            };
            let local_sample_row = decision.sample_row.min(item_rows - 1);
            let global_row = row_off + local_sample_row;
            let q_pairs = if decision.is_bonus {
                Vec::new()
            } else {
                q_row_pairs_from_sparse_row(
                    item.draft_q.as_ref(),
                    local_sample_row,
                    item.draft_tokens
                        .get(local_sample_row)
                        .copied()
                        .unwrap_or(0),
                )
            };
            let max_val = max_vals.get(global_row).copied().unwrap_or(f32::NAN);
            let sum_exp = sum_exps.get(global_row).copied().unwrap_or(f32::NAN);
            let (bonus_token, partial) =
                self.sample_untruncated_row_with_fallback(
                    &output.logits,
                    bytes,
                    global_row,
                    vocab,
                    item.params.temperature,
                    max_val,
                    sum_exp,
                    decision.is_bonus,
                    decision.eta_at_row,
                    &q_pairs,
                    decision.residual_mass,
                    item.bonus_uniform,
                )?;
            out.push(UntruncatedSoftmaxVerifyOutcome {
                accepted: decision.accepted.min(k),
                bonus_token,
                partial_fallback_rows: partial,
            });
            row_off += item_rows;
        }
        Ok(out)
    }

    fn forward_decode_batch_raw(
        &mut self,
        requests: &[(RequestId, u32, usize)],
        greedy: bool,
    ) -> Result<ForwardOutput> {
        let Self {
            model,
            queue,
            dist,
            seq_ids,
            caches,
            engram_histories,
            token_histories,
            verify_snapshots,
            ..
        } = self;
        let depth = model
            .config
            .text_config
            .engram_max_ngram_size
            .saturating_sub(1);
        let mut kv_storage: Vec<Vec<LayerKvCache>> =
            Vec::with_capacity(requests.len());
        let mut hist_storage: Vec<Vec<i64>> =
            Vec::with_capacity(requests.len());
        let mut tokens = Vec::with_capacity(requests.len());
        let mut start_positions = Vec::with_capacity(requests.len());
        let mut removed_ids: Vec<RequestId> = Vec::with_capacity(requests.len());
        let mut removed_snapshots: Vec<(RequestId, VerifySnapshot)> =
            Vec::new();
        for &(id, tok, start_pos) in requests {
            if let Some(snapshot) = verify_snapshots.remove(&id) {
                removed_snapshots.push((id, snapshot));
            }
            let Some(kv) = caches.remove(&id) else {
                for ((restored_id, kv), hist) in removed_ids
                    .iter()
                    .copied()
                    .zip(kv_storage.into_iter())
                    .zip(hist_storage.into_iter())
                {
                    caches.insert(restored_id, kv);
                    engram_histories.insert(restored_id, hist);
                }
                for (restored_id, snapshot) in removed_snapshots {
                    verify_snapshots.insert(restored_id, snapshot);
                }
                return Err(EngineError::RequestNotFound(id));
            };
            let hist = engram_histories
                .remove(&id)
                .unwrap_or_else(|| vec![-1i64; depth]);
            kv_storage.push(kv);
            hist_storage.push(hist);
            removed_ids.push(id);
            tokens.push(tok);
            start_positions.push(start_pos);
        }
        let broadcast_res = if let Some(dist_ctx) = dist.as_ref() {
            let mut items = Vec::with_capacity(requests.len());
            let mut missing = None;
            for &(id, tok, start_pos) in requests {
                if let Some(&seq_id) = seq_ids.get(&id) {
                    items.push(RaggedBatchItem {
                        seq_id,
                        tokens: vec![tok],
                        start_pos,
                        capture_dspark: false,
                    });
                } else {
                    missing = Some(id);
                    break;
                }
            }
            if let Some(id) = missing {
                Err(EngineError::RequestNotFound(id))
            } else {
                broadcast_step_command(dist_ctx, &StepCommand::ForwardRaggedBatch { items })
            }
        } else {
            Ok(())
        };
        let result = match broadcast_res {
            Ok(()) => {
                let mut kv_slices: Vec<&mut [LayerKvCache]> = kv_storage
                    .iter_mut()
                    .map(|kv| kv.as_mut_slice())
                    .collect();
                let mut hist_refs: Vec<&mut Vec<i64>> =
                    hist_storage.iter_mut().collect();
                if greedy {
                    let slices: Vec<&[u32]> =
                        tokens.iter().map(std::slice::from_ref).collect();
                    model
                        .forward_ragged_batch_greedy(
                            queue,
                            &slices,
                            &mut kv_slices,
                            &mut hist_refs,
                            &start_positions,
                            None,
                        )
                        .map_err(EngineError::from)
                } else {
                    model
                        .forward_decode_batch(
                            queue,
                            &tokens,
                            &mut kv_slices,
                            &mut hist_refs,
                            &start_positions,
                        )
                        .map_err(EngineError::from)
                }
            }
            Err(err) => Err(err),
        };
        for (((id, _, _), kv), hist) in requests
            .iter()
            .zip(kv_storage.into_iter())
            .zip(hist_storage.into_iter())
        {
            caches.insert(*id, kv);
            engram_histories.insert(*id, hist);
        }
        let output = result?;
        for &(id, tok, start_pos) in requests {
            let tokens_hist = token_histories.entry(id).or_default();
            if start_pos == 0 {
                tokens_hist.clear();
            }
            if tokens_hist.len() > start_pos {
                tokens_hist.truncate(start_pos);
            }
            if tokens_hist.len() < start_pos {
                tokens_hist.resize(start_pos, 0);
            }
            tokens_hist.push(tok);
        }
        Ok(output)
    }

    fn sample_batch_untruncated_impl(
        &mut self,
        requests: &[UntruncatedDecodeRequest],
    ) -> Result<Vec<u32>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if requests.len() > 8 {
            let mut out = Vec::with_capacity(requests.len());
            for chunk in requests.chunks(8) {
                out.extend(self.sample_batch_untruncated_impl(chunk)?);
            }
            return Ok(out);
        }
        let output = if requests.len() == 1 {
            let req = requests[0];
            self.execute_single_forward(
                req.request_id,
                &[req.token],
                &[],
                req.start_pos,
                false,
                false,
                |model, queue, kv, history, _want_capture| {
                    model.forward_tokens_with_engram_history(
                        queue,
                        &[req.token],
                        kv.as_mut_slice(),
                        history,
                        req.start_pos,
                        false,
                    )
                },
            )?
        } else {
            let raw: Vec<(RequestId, u32, usize)> = requests
                .iter()
                .map(|r| (r.request_id, r.token, r.start_pos))
                .collect();
            self.forward_decode_batch_raw(&raw, false)?
        };
        let rows = output.rows;
        let vocab = output.vocab_size;
        if rows != requests.len() || vocab == 0 {
            return Err(EngineError::Backend(format!(
                "batch untruncated decode rows={rows} vocab={vocab} for {} requests",
                requests.len()
            )));
        }
        let inv_temps: Vec<f32> =
            requests.iter().map(|r| 1.0 / r.temperature).collect();
        let (max_vals, sum_exps) =
            self.softmax_norm_rows(&output.logits, rows, vocab, &inv_temps)?;
        let bytes = output.logits.as_bytes();
        let mut out = Vec::with_capacity(requests.len());
        for (row, req) in requests.iter().enumerate() {
            let max_val = max_vals.get(row).copied().unwrap_or(f32::NAN);
            let sum_exp = sum_exps.get(row).copied().unwrap_or(f32::NAN);
            let invalid = !max_val.is_finite()
                || !sum_exp.is_finite()
                || sum_exp <= 0.0;
            let token = if invalid {
                let row_logits =
                    read_logits_row_from_bytes(bytes, row, vocab)
                        .unwrap_or_default();
                cpu_sample_untruncated_residual(
                    &row_logits,
                    req.temperature,
                    1.0,
                    &[],
                    1.0,
                    req.uniform,
                )
            } else {
                let u_draw = clamp_u_draw_f32(req.uniform);
                let (tok, _mass) = self.sample_residual_row(
                    &output.logits,
                    row,
                    vocab,
                    max_val,
                    req.temperature,
                    sum_exp,
                    1.0,
                    &[],
                    u_draw,
                )?;
                if tok == u32::MAX {
                    let row_logits =
                        read_logits_row_from_bytes(bytes, row, vocab)
                            .unwrap_or_default();
                    cpu_sample_untruncated_residual(
                        &row_logits,
                        req.temperature,
                        1.0,
                        &[],
                        1.0,
                        req.uniform,
                    )
                } else {
                    tok
                }
            };
            out.push(token);
        }
        Ok(out)
    }
}

impl ModelBackend for DeepSeekV41Runner {
    fn vocab_size(&self) -> usize {
        self.model.config.text_config.vocab_size
    }

    fn set_prefill_progress_cb(
        &mut self,
        cb: Option<std::sync::Arc<dyn Fn(usize, f64) + Send + Sync>>,
    ) {
        self.model.set_prefill_progress_cb(cb);
    }

    fn create_kv_cache(&mut self, request_id: RequestId, max_seq_len: usize) -> Result<()> {
        let cfg = &self.model.config.text_config;
        let max_seq_len = max_seq_len.max(1).min(self.model.max_seq_len.max(1));
        if let Some(dist) = &self.dist {
            if let Some(old_seq_id) = self.seq_ids.remove(&request_id) {
                broadcast_step_command(dist, &StepCommand::FreeSequence { seq_id: old_seq_id })?;
            }
            let seq_id = self.next_seq_id;
            self.next_seq_id = self.next_seq_id.wrapping_add(1).max(1);
            broadcast_step_command(
                dist,
                &StepCommand::CreateSequence {
                    seq_id,
                    max_seq_len,
                },
            )?;
            self.seq_ids.insert(request_id, seq_id);
        }
        let caches = LayerKvCache::new_all(&self.model.device, cfg, max_seq_len)?;
        let depth = cfg.engram_max_ngram_size.saturating_sub(1);
        self.caches.insert(request_id, caches);
        self.engram_histories
            .insert(request_id, vec![-1i64; depth]);
        self.token_histories.insert(request_id, Vec::new());
        self.image_spans.remove(&request_id);
        self.verify_snapshots.remove(&request_id);
        self.restored_prefix_base.remove(&request_id);
        self.pending_dspark_hidden.remove(&request_id);
        self.tree_verify_hidden.remove(&request_id);
        if self.model.dspark.is_some() {
            let cache = DSparkCache::new(&self.model.device, cfg)?;
            self.dspark_caches.insert(request_id, cache);
        } else {
            self.dspark_caches.remove(&request_id);
        }
        Ok(())
    }

    fn drop_kv_cache(&mut self, request_id: RequestId) {
        if self.tree_commit_in_flight {
            let _ = self.drain_queue_before_cpu_kv_access();
        }
        if let Some(seq_id) = self.seq_ids.remove(&request_id)
            && let Some(dist) = &self.dist
        {
            let _ = broadcast_step_command(dist, &StepCommand::FreeSequence { seq_id });
        }
        self.caches.remove(&request_id);
        self.engram_histories.remove(&request_id);
        self.dspark_caches.remove(&request_id);
        self.pending_dspark_hidden.remove(&request_id);
        self.tree_verify_hidden.remove(&request_id);
        self.token_histories.remove(&request_id);
        self.image_spans.remove(&request_id);
        self.verify_snapshots.remove(&request_id);
        self.restored_prefix_base.remove(&request_id);
    }

    fn rollback_kv_cache(&mut self, request_id: RequestId, new_len: usize) -> Result<()> {
        self.sync_before_cpu_kv_access()?;
        self.tree_verify_hidden.remove(&request_id);
        let snapshot = self.verify_snapshots.remove(&request_id);
        let matching_snap = snapshot
            .as_ref()
            .filter(|s| new_len >= s.start_pos && new_len < s.start_pos + s.verify_len);

        let has_ratio2_kv_source = self.caches.get(&request_id).is_some_and(|caches| {
            caches
                .iter()
                .any(|cache| cache.layout.is_kv_source && cache.layout.ratio > 1)
        });
        let ratio2_fast_ok = matching_snap.is_some_and(|snap| {
            self.caches.get(&request_id).is_some_and(|caches| {
                let mut any = false;
                for cache in caches
                    .iter()
                    .filter(|c| c.layout.is_kv_source && c.layout.ratio > 1)
                {
                    any = true;
                    if verify_raw_pending_row(
                        snap.start_pos,
                        new_len,
                        snap.verify_len,
                        cache.layout.ratio,
                        cache.verify_raw_len,
                    )
                    .is_none()
                        || cache.verify_comp_kv_raw.is_none()
                        || cache.verify_comp_gate_raw.is_none()
                    {
                        return false;
                    }
                }
                any
            })
        });
        let replay_target = matching_snap.and_then(|snap| {
            ratio2_pending_replay_target(
                snap.start_pos,
                new_len,
                snap.verify_len,
                has_ratio2_kv_source && !ratio2_fast_ok,
            )
        });
        let replay_token = replay_target.and_then(|target| {
            if target < new_len {
                self.token_histories
                    .get(&request_id)
                    .and_then(|tokens| tokens.get(new_len - 1).copied())
            } else {
                None
            }
        });
        let target_len = replay_token.map_or(new_len, |_| new_len - 1);
        if self
            .restored_prefix_base
            .get(&request_id)
            .is_some_and(|base| target_len < base.snapshot.tokens.len())
        {
            self.restored_prefix_base.remove(&request_id);
        }
        let mut dspark_pending_handled = false;
        if let Some(pending) = self.pending_dspark_hidden.get(&request_id) {
            // Use `target_len` so a ratio-2 pending replay trims the old verify
            // rows before replaying the accepted token at `target_len` below.
            match pending_dspark_rollback_decision(
                pending.start_pos,
                pending.total_rows,
                target_len,
            ) {
                PendingDSparkRollbackDecision::Trim { kept_rows } => {
                    if let Some(pending) =
                        self.pending_dspark_hidden.get_mut(&request_id)
                    {
                        pending.kept_rows = kept_rows;
                    }
                    dspark_pending_handled = true;
                }
                PendingDSparkRollbackDecision::DropPending
                | PendingDSparkRollbackDecision::OutOfRange => {
                    self.pending_dspark_hidden.remove(&request_id);
                }
            }
        }

        if let Some(dist) = &self.dist
            && let Some(&seq_id) = self.seq_ids.get(&request_id)
        {
            broadcast_step_command(
                dist,
                &StepCommand::RollbackSequence { seq_id, target_len },
            )?;
        }

        if let Some(caches) = self.caches.get_mut(&request_id) {
            let snap_tuple = matching_snap
                .map(|snap| (snap.start_pos, snap.verify_len, snap.layers.as_slice()));
            rollback_layer_kv_caches(&self.model.device, caches, snap_tuple, target_len)?;
        }
        if !dspark_pending_handled {
            if let Some(dspark) = self.dspark_caches.get_mut(&request_id) {
                let mut spliced_ctx_len = None;
                if let Some(snap) = matching_snap
                    && let Some(dspark_snap) = snap.dspark.as_ref()
                    && target_len < snap.start_pos + dspark_snap.verify_len
                {
                    let accepted = target_len.saturating_sub(snap.start_pos);
                    let row_bytes = self.model.config.text_config.head_dim * 2;
                    let window = dspark.window_size;
                    let mut keep = dspark.ctx_len;
                    for stage in 0..3 {
                        keep = splice_sliding_window_rollback(
                            dspark.kv_window[stage].as_bytes_mut(),
                            &dspark_snap.kv_window[stage],
                            dspark_snap.old_ctx_len,
                            window,
                            dspark_snap.verify_len,
                            accepted,
                            row_bytes,
                        );
                    }
                    spliced_ctx_len = Some(keep);
                }
                dspark.offset = target_len;
                dspark.ctx_len =
                    spliced_ctx_len.unwrap_or_else(|| target_len.min(dspark.window_size));
            }
        }
        let depth = self.engram_depth();
        let max_ngram = self.model.config.text_config.engram_max_ngram_size;
        let hasher = self.model.engram_hasher.as_ref();
        let token_map = self.model.engram_token_map.as_deref();
        let active_image_spans = self
            .image_spans
            .get(&request_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if let Some(tokens) = self.token_histories.get_mut(&request_id) {
            if tokens.len() > target_len {
                tokens.truncate(target_len);
            }
            let updated = if let Some(hasher) = hasher {
                engram_history_tail_after_rollback(
                    hasher,
                    token_map,
                    tokens,
                    depth,
                    max_ngram,
                    active_image_spans,
                )
            } else {
                vec![-1i64; depth]
            };
            self.engram_histories.insert(request_id, updated);
        }
        if let Some(tok) = replay_token {
            flush_pending_dspark(
                &mut self.model,
                &self.queue,
                &mut self.dspark_caches,
                &mut self.pending_dspark_hidden,
                request_id,
            )?;
            let capture = self.dspark_caches.contains_key(&request_id)
                && self.model.dspark.is_some();
            self.forward_logits(request_id, &[tok], target_len, capture)?;
        }
        Ok(())
    }

    fn try_restore_prefix(
        &mut self,
        request_id: RequestId,
        prompt_tokens: &[u32],
    ) -> Result<usize> {
        self.try_restore_prefix_with_images(request_id, prompt_tokens, &[])
    }

    fn try_restore_prefix_with_images(
        &mut self,
        request_id: RequestId,
        prompt_tokens: &[u32],
        image_spans: &[ImageSpan],
    ) -> Result<usize> {
        if prompt_tokens.len() <= 1 || self.prefix_store.is_disabled() {
            return Ok(0);
        }
        self.sync_before_cpu_kv_access()?;
        let Self {
            model,
            dist,
            seq_ids,
            prefix_store,
            caches,
            engram_histories,
            dspark_caches,
            pending_dspark_hidden,
            tree_verify_hidden,
            token_histories,
            image_spans: stored_image_spans,
            verify_snapshots,
            restored_prefix_base,
            ..
        } = self;
        let Some((matched, idx)) =
            prefix_store.lookup_with_image_spans(prompt_tokens, image_spans)
        else {
            return Ok(0);
        };
        let Some(snapshot_id) = prefix_store.entry_id(idx) else {
            return Ok(0);
        };
        let Some(snapshot) = prefix_store.snapshot_arc(idx) else {
            return Ok(0);
        };
        let restored_spans = prefix_store
            .entry_image_spans(idx)
            .map(|spans| spans.to_vec())
            .unwrap_or_else(|| image_spans_for_prefix(image_spans, matched));
        let Some(cache_layers) = caches.get_mut(&request_id) else {
            return Ok(0);
        };
        if cache_layers.len() != snapshot.layers.len() {
            return Ok(0);
        }
        if let Some(dist_ctx) = dist.as_ref()
            && let Some(&seq_id) = seq_ids.get(&request_id)
        {
            broadcast_step_command(
                dist_ctx,
                &StepCommand::RestorePrefixSnapshot {
                    seq_id,
                    snapshot_id,
                    image_spans: image_spans.to_vec(),
                },
            )?;
        }
        for (cache, layer_snapshot) in
            cache_layers.iter_mut().zip(snapshot.layers.iter())
        {
            layer_snapshot.restore(&model.device, cache)?;
        }
        if let Some(history) = engram_histories.get_mut(&request_id) {
            *history = snapshot.engram_history.clone();
        } else {
            engram_histories
                .insert(request_id, snapshot.engram_history.clone());
        }
        if let Some(history) = token_histories.get_mut(&request_id) {
            *history = snapshot.token_history.clone();
        } else {
            token_histories.insert(request_id, snapshot.token_history.clone());
        }
        if let Some(cache) = dspark_caches.get_mut(&request_id) {
            if let Some(dspark_snapshot) = snapshot.dspark_cache.as_ref() {
                dspark_snapshot.restore(cache)?;
            } else {
                cache.reset();
            }
        }
        if image_spans.is_empty() {
            stored_image_spans.remove(&request_id);
        } else {
            stored_image_spans.insert(request_id, image_spans.to_vec());
        }
        restored_prefix_base.insert(
            request_id,
            RestoredPrefixBase {
                snapshot_id,
                snapshot,
                image_spans: restored_spans,
            },
        );
        pending_dspark_hidden.remove(&request_id);
        tree_verify_hidden.remove(&request_id);
        verify_snapshots.remove(&request_id);
        Ok(matched)
    }

    fn save_prefix_snapshot(&mut self, request_id: RequestId, tokens: &[u32]) {
        self.save_prefix_snapshot_with_images(request_id, tokens, &[]);
    }

    fn save_prefix_snapshot_with_images(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        image_spans: &[ImageSpan],
    ) {
        if !image_spans.is_empty() {
            self.image_spans
                .insert(request_id, image_spans.to_vec());
        }
        if tokens.is_empty() || self.prefix_store.is_disabled() {
            return;
        }
        let num_layers = self.model.config.text_config.num_hidden_layers;
        let cache_valid = self.caches.get(&request_id).is_some_and(|caches| {
            caches.len() == num_layers
                && caches.iter().all(|cache| cache.offset == tokens.len())
        });
        if !cache_valid {
            return;
        }
        if let Err(err) = self.sync_before_cpu_kv_access() {
            tracing::warn!(
                "failed to sync GPU queue before prefix snapshot: {err:#}"
            );
        }
        if let Err(err) = flush_pending_dspark(
            &mut self.model,
            &self.queue,
            &mut self.dspark_caches,
            &mut self.pending_dspark_hidden,
            request_id,
        ) {
            tracing::warn!(
                "failed to flush pending DSpark context before prefix snapshot: {err:#}"
            );
        }
        let Some(caches) = self.caches.get(&request_id) else {
            return;
        };
        let canonical_spans = image_spans_for_prefix(image_spans, tokens.len());
        let base_match = self
            .restored_prefix_base
            .get(&request_id)
            .and_then(|base| {
                if base.snapshot.layers.len() != caches.len() {
                    return None;
                }
                let shared_tokens = common_safe_prefix_len(
                    &base.snapshot.tokens,
                    &base.image_spans,
                    tokens,
                    &canonical_spans,
                );
                (shared_tokens > 0).then_some((
                    base.snapshot_id,
                    base.snapshot.as_ref(),
                    shared_tokens,
                ))
            });
        let (base_snapshot_id, shared_prefix_tokens, layers): (
            Option<u64>,
            usize,
            Vec<LayerKvSnapshot>,
        ) = match base_match {
            Some((base_id, base_snapshot, shared_tokens)) => (
                Some(base_id),
                shared_tokens,
                caches
                    .iter()
                    .zip(base_snapshot.layers.iter())
                    .map(|(cache, base_layer)| {
                        LayerKvSnapshot::capture_with_base(
                            cache,
                            Some(base_layer),
                            shared_tokens,
                        )
                    })
                    .collect(),
            ),
            None => (None, 0, caches.iter().map(LayerKvSnapshot::capture).collect()),
        };
        let engram_history = self
            .engram_histories
            .get(&request_id)
            .cloned()
            .unwrap_or_else(|| vec![-1i64; self.engram_depth()]);
        let token_history = self
            .token_histories
            .get(&request_id)
            .cloned()
            .unwrap_or_else(|| tokens.to_vec());
        let head_dim = self.model.config.text_config.head_dim;
        let dspark_cache = self
            .dspark_caches
            .get(&request_id)
            .map(|cache| DSparkCacheSnapshot::capture(cache, head_dim));
        let snapshot = PrefixKvSnapshot {
            tokens: tokens.to_vec(),
            layers,
            engram_history,
            token_history,
            dspark_cache,
        };
        if let Some((snapshot_id, inserted, evicted_ids)) = self
            .prefix_store
            .insert_with_image_spans_tracked(snapshot, image_spans)
        {
            self.restored_prefix_base.insert(
                request_id,
                RestoredPrefixBase {
                    snapshot_id,
                    snapshot: inserted,
                    image_spans: canonical_spans,
                },
            );
            if let Some(dist) = &self.dist
                && let Some(&seq_id) = self.seq_ids.get(&request_id)
            {
                if !evicted_ids.is_empty() {
                    let _ = broadcast_step_command(
                        dist,
                        &StepCommand::EvictPrefixSnapshots {
                            snapshot_ids: evicted_ids,
                        },
                    );
                }
                let _ = broadcast_step_command(
                    dist,
                    &StepCommand::SavePrefixSnapshot {
                        seq_id,
                        snapshot_id,
                        tokens: tokens.to_vec(),
                        image_spans: image_spans.to_vec(),
                        base_snapshot_id,
                        shared_prefix_tokens,
                    },
                );
            }
        }
    }

    fn forward_logits(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_tokens_impl(
            request_id,
            tokens,
            &[],
            start_pos,
            capture_dspark,
            false,
            false,
        )
            .map(|(logits, _)| logits)
    }

    fn forward_logits_with_images(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_tokens_impl(
            request_id,
            tokens,
            images,
            start_pos,
            capture_dspark,
            false,
            false,
        )
        .map(|(logits, _)| logits)
    }

    fn forward_prefill_last_logit(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.forward_tokens_impl(
            request_id,
            tokens,
            &[],
            start_pos,
            capture_dspark,
            false,
            true,
        )
        .map(|(logits, _)| logits.into_iter().next())
    }

    fn forward_prefill_ced(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
        skip_decoder: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.forward_prefill_ced_with_lookahead(
            request_id,
            tokens,
            None,
            start_pos,
            capture_dspark,
            skip_decoder,
        )
    }

    fn forward_prefill_ced_with_lookahead(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        next_tokens: Option<&[u32]>,
        start_pos: usize,
        capture_dspark: bool,
        skip_decoder: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.forward_prefill_ced_with_images_and_lookahead(
            request_id,
            tokens,
            &[],
            next_tokens,
            start_pos,
            capture_dspark,
            skip_decoder,
        )
    }

    fn forward_prefill_ced_with_images_and_lookahead(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        next_tokens: Option<&[u32]>,
        start_pos: usize,
        capture_dspark: bool,
        skip_decoder: bool,
    ) -> Result<Option<Vec<f32>>> {
        let window = self.model.config.text_config.sliding_window.max(1);
        let ced_ok = self.model.ced_prefill_enabled() && tokens.len() > window;
        let Self {
            model,
            queue,
            dist,
            seq_ids,
            caches,
            engram_histories,
            dspark_caches,
            pending_dspark_hidden,
            tree_verify_hidden: _,
            token_histories,
            image_spans,
            verify_snapshots,
            prefix_store: _,
            last_stochastic_partial_fallback_rows: _,
            tree_commit_in_flight: _,
            ..
        } = self;
        verify_snapshots.remove(&request_id);
        if !images.is_empty() {
            let stored = image_spans.entry(request_id).or_default();
            for image in images {
                let start = start_pos.saturating_add(image.span_start);
                let end = start.saturating_add(image.types.len());
                if !stored.iter().any(|span| {
                    span.start_token == start
                        && span.end_token == end
                        && span.content_hash == image.content_hash
                }) {
                    stored.push(ImageSpan::new(start, end, image.content_hash));
                }
            }
        }
        let kv = caches
            .get_mut(&request_id)
            .ok_or(EngineError::RequestNotFound(request_id))?;
        let depth = model
            .config
            .text_config
            .engram_max_ngram_size
            .saturating_sub(1);
        let history = engram_histories
            .entry(request_id)
            .or_insert_with(|| vec![-1i64; depth]);
        let want_capture = capture_dspark && model.dspark.is_some() && !skip_decoder;
        let ced_mode = if !ced_ok {
            PrefillCedMode::Off
        } else if skip_decoder {
            PrefillCedMode::SkipDecoder
        } else {
            PrefillCedMode::TailOnly
        };
        if let Some(dist_ctx) = dist.as_ref() {
            let seq_id = *seq_ids
                .get(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            broadcast_step_command(
                dist_ctx,
                &StepCommand::ForwardLinear {
                    seq_id,
                    tokens: tokens.to_vec(),
                    start_pos,
                    last_logit_only: true,
                    capture_dspark: want_capture,
                    ced_mode,
                    next_tokens: next_tokens.map(|s| s.to_vec()),
                    images: images.to_vec(),
                },
            )?;
        }
        let output = if images.is_empty() {
            model.forward_tokens_prefill_ced_with_lookahead(
                queue,
                tokens,
                next_tokens,
                kv,
                history,
                start_pos,
                want_capture,
                ced_mode,
            )?
        } else {
            model.forward_tokens_prefill_ced_with_images_and_lookahead(
                queue,
                tokens,
                images,
                next_tokens,
                kv,
                history,
                start_pos,
                want_capture,
                ced_mode,
            )?
        };
        flush_pending_dspark(
            model,
            queue,
            dspark_caches,
            pending_dspark_hidden,
            request_id,
        )?;

        let tokens_hist = token_histories.entry(request_id).or_default();
        if start_pos == 0 {
            tokens_hist.clear();
        }
        if tokens_hist.len() > start_pos {
            tokens_hist.truncate(start_pos);
        }
        if tokens_hist.len() < start_pos {
            tokens_hist.resize(start_pos, 0);
        }
        tokens_hist.extend_from_slice(tokens);

        if skip_decoder {
            return Ok(None);
        }
        if want_capture
            && let Some(hidden) = output.dspark_hidden.as_ref()
            && let Some(dspark_cache) = dspark_caches.get_mut(&request_id)
        {
            let rows = output.dspark_hidden_rows;
            let cols = output.dspark_hidden_cols;
            if rows > 0 && cols > 0 {
                let hidden_start = start_pos + tokens.len().saturating_sub(rows);
                if rows >= window {
                    dspark_cache.offset = 0;
                    dspark_cache.ctx_len = 0;
                }
                append_dspark_context(
                    model,
                    queue,
                    dspark_cache,
                    hidden,
                    rows,
                    cols,
                    hidden_start,
                )?;
            }
        }
        let vocab = output.vocab_size;
        if output.rows == 0 || vocab == 0 {
            return Ok(None);
        }
        Ok(Some(output.logits_row_f32(0)))
    }

    fn ced_sliding_window(&self) -> Option<usize> {
        let cfg = &self.model.config.text_config;
        if self.model.ced_prefill_enabled() {
            Some(cfg.sliding_window.max(1))
        } else {
            None
        }
    }

    fn forward_prefill_last_logit_with_images(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.forward_tokens_impl(
            request_id,
            tokens,
            images,
            start_pos,
            capture_dspark,
            false,
            true,
        )
        .map(|(logits, _)| logits.into_iter().next())
    }

    fn forward_logits_batch(
        &mut self,
        requests: &[(RequestId, u32, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_logits_batch_impl(requests, false)
            .map(|(logits, _)| logits)
    }

    fn forward_verify_batch(
        &mut self,
        requests: &[(RequestId, Vec<u32>, usize)],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        self.forward_verify_batch_impl(requests, false)
            .map(|(logits, _)| logits)
    }

    fn supports_greedy_tokens(&self) -> bool {
        true
    }

    fn supports_stochastic_sparse(&self) -> bool {
        true
    }

    fn supports_tree_verify(&self) -> bool {
        true
    }

    fn supports_untruncated_softmax_verify(&self) -> bool {
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_block_untruncated_softmax(
        &mut self,
        request_id: RequestId,
        forward_tokens: &[u32],
        draft_tokens: &[u32],
        draft_q: Option<&bf_spec::SparseDraftQ>,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
        uniforms: &[f64],
        bonus_uniform: f64,
    ) -> Result<UntruncatedSoftmaxVerifyOutcome> {
        self.verify_block_untruncated_impl(
            request_id,
            forward_tokens,
            draft_tokens,
            draft_q,
            start_pos,
            capture_dspark,
            params,
            uniforms,
            bonus_uniform,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_linear_tree_untruncated_softmax(
        &mut self,
        request_id: RequestId,
        forward_tokens: &[u32],
        tree: &bf_spec::DraftTree,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<UntruncatedSoftmaxTreeOutcome> {
        self.verify_linear_tree_untruncated_impl(
            request_id,
            forward_tokens,
            tree,
            start_pos,
            capture_dspark,
            params,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_tree_untruncated_softmax(
        &mut self,
        request_id: RequestId,
        tree: &bf_spec::DraftTree,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<UntruncatedSoftmaxTreeOutcome> {
        self.verify_tree_untruncated_impl(
            request_id,
            tree,
            start_pos,
            capture_dspark,
            params,
            rng,
        )
    }

    fn verify_batch_untruncated_softmax(
        &mut self,
        items: &[UntruncatedSoftmaxBatchItem],
    ) -> Result<Vec<UntruncatedSoftmaxVerifyOutcome>> {
        self.verify_batch_untruncated_impl(items)
    }

    fn sample_batch_untruncated_softmax(
        &mut self,
        requests: &[UntruncatedDecodeRequest],
    ) -> Result<Vec<u32>> {
        self.sample_batch_untruncated_impl(requests)
    }

    fn forward_tokens_greedy(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Vec<u32>> {
        self.forward_tokens_impl(
            request_id,
            tokens,
            &[],
            start_pos,
            capture_dspark,
            true,
            false,
        )
        .map(|(_, tokens)| tokens)
    }

    fn forward_tokens_greedy_with_images(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        start_pos: usize,
        capture_dspark: bool,
    ) -> Result<Vec<u32>> {
        self.forward_tokens_impl(
            request_id,
            tokens,
            images,
            start_pos,
            capture_dspark,
            true,
            false,
        )
        .map(|(_, tokens)| tokens)
    }

    fn forward_logits_batch_greedy(
        &mut self,
        requests: &[(RequestId, u32, usize)],
    ) -> Result<Vec<u32>> {
        self.forward_logits_batch_impl(requests, true)
            .map(|(_, tokens)| tokens)
    }

    fn forward_verify_batch_greedy(
        &mut self,
        requests: &[(RequestId, Vec<u32>, usize)],
    ) -> Result<Vec<Vec<u32>>> {
        self.forward_verify_batch_impl(requests, true)
            .map(|(_, tokens)| tokens)
    }

    fn propose_dspark(
        &mut self,
        request_id: RequestId,
        anchor: u32,
        max_draft: usize,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
        self.propose_dspark_with_mode(request_id, anchor, max_draft, true)
    }

    fn propose_dspark_with_mode(
        &mut self,
        request_id: RequestId,
        anchor: u32,
        max_draft: usize,
        need_probs: bool,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
        if self.model.dspark.is_none() {
            return Ok(None);
        }
        if !self.dspark_caches.contains_key(&request_id) {
            return Ok(None);
        }
        let pending = self
            .pending_dspark_hidden
            .remove(&request_id)
            .filter(|pending| pending.kept_rows > 0);
        let cache = self
            .dspark_caches
            .get_mut(&request_id)
            .expect("dspark cache checked above");
        let DeepSeekV41Model {
            dspark,
            config,
            kernels,
            mla_kernels,
            embed,
            head,
            dspark_head,
            scratch,
            ..
        } = &mut self.model;
        let Some(weights) = dspark.as_ref() else {
            return Ok(None);
        };
        let cfg = &config.text_config;
        let drafter = DSparkDrafter {
            weights,
            cfg,
            kernels,
            mla_kernels,
            embed_weight: embed,
            head_weight: dspark_head.as_ref().unwrap_or(head),
        };
        let pending_ref = pending
            .as_ref()
            .map(|pending| (&pending.hidden, pending.kept_rows, pending.start_pos));
        let result = if pending_ref.is_some() {
            drafter.propose_draft_tokens_fast_with_pending_context(
                &self.queue,
                cache,
                pending_ref,
                anchor,
                max_draft,
                need_probs,
                scratch,
            )?
        } else {
            drafter.propose_draft_tokens_fast(
                &self.queue,
                cache,
                anchor,
                max_draft,
                need_probs,
                scratch,
            )?
        };
        if !result.0.is_empty() {
            self.tree_commit_in_flight = false;
        }
        Ok(Some(result))
    }

    fn propose_dspark_batch(
        &mut self,
        requests: &[(RequestId, u32, usize, bool)],
    ) -> Result<Vec<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if self.model.dspark.is_none() {
            return Ok(vec![None; requests.len()]);
        }
        let all_greedy_batchable = requests.len() >= 2
            && requests.iter().all(|&(id, _, max_draft, need_probs)| {
                !need_probs && max_draft > 0 && self.dspark_caches.contains_key(&id)
            });
        if !all_greedy_batchable {
            let mut out = Vec::with_capacity(requests.len());
            for &(id, anchor, max_draft, need_probs) in requests {
                out.push(self.propose_dspark_with_mode(id, anchor, max_draft, need_probs)?);
            }
            return Ok(out);
        }
        if self.dist.is_some() && self.model.parallel_dspark_active() {
            let mut out = Vec::with_capacity(requests.len());
            for pair in requests.chunks(2) {
                if pair.len() == 2 {
                    let (id0, a0, cap0, _) = pair[0];
                    let (id1, a1, cap1, _) = pair[1];
                    let (r0, r1) = self.propose_dspark_pair_parallel(
                        (id0, a0, cap0, None),
                        (id1, a1, cap1, None),
                    )?;
                    out.push(Some((r0.tokens, Vec::new(), r0.confidences)));
                    out.push(Some((r1.tokens, Vec::new(), r1.confidences)));
                } else {
                    let (id, anchor, max_draft, need_probs) = pair[0];
                    out.push(self.propose_dspark_with_mode(id, anchor, max_draft, need_probs)?);
                }
            }
            return Ok(out);
        }
        for &(id, _, _, _) in requests {
            flush_pending_dspark(
                &mut self.model,
                &self.queue,
                &mut self.dspark_caches,
                &mut self.pending_dspark_hidden,
                id,
            )?;
        }
        let DeepSeekV41Model {
            dspark,
            config,
            kernels,
            mla_kernels,
            embed,
            head,
            dspark_head,
            scratch,
            ..
        } = &mut self.model;
        let Some(weights) = dspark.as_ref() else {
            return Ok(vec![None; requests.len()]);
        };
        let cfg = &config.text_config;
        let block = cfg.dspark_block_size.max(1);
        let mut caches = Vec::with_capacity(requests.len());
        let mut anchors = Vec::with_capacity(requests.len());
        let mut max_drafts_per_req = Vec::with_capacity(requests.len());
        for &(id, anchor, max_draft, _) in requests {
            caches.push(
                self.dspark_caches
                    .get(&id)
                    .expect("dspark cache checked above"),
            );
            anchors.push(anchor);
            max_drafts_per_req.push(max_draft.min(block));
        }
        let drafter = DSparkDrafter {
            weights,
            cfg,
            kernels,
            mla_kernels,
            embed_weight: embed,
            head_weight: dspark_head.as_ref().unwrap_or(head),
        };
        let batch = drafter.propose_draft_tokens_batch_fast(
            &self.queue,
            &caches,
            &anchors,
            &max_drafts_per_req,
            false,
            scratch,
        )?;
        if batch.iter().any(|res| !res.0.is_empty()) {
            self.tree_commit_in_flight = false;
        }
        Ok(batch.into_iter().map(Some).collect())
    }

    fn propose_dspark_stochastic(
        &mut self,
        request_id: RequestId,
        anchor: u32,
        max_draft: usize,
        params: &SamplingParams,
        uniforms: &[f32],
    ) -> Result<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>> {
        self.propose_dspark_stochastic_impl(
            request_id,
            anchor,
            max_draft,
            params,
            uniforms,
        )
    }

    #[allow(clippy::type_complexity)]
    fn propose_dspark_stochastic_batch(
        &mut self,
        requests: &[(RequestId, u32, usize, SamplingParams, Vec<f32>)],
    ) -> Result<Vec<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>>> {
        self.propose_dspark_stochastic_batch_impl(requests)
    }

    fn forward_tokens_stochastic_sparse(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
    ) -> Result<StochasticVerifyOutput> {
        let (output, partial_rows) = self.forward_tokens_stochastic_sparse_impl(
            request_id,
            tokens,
            start_pos,
            capture_dspark,
            params,
        )?;
        self.last_stochastic_partial_fallback_rows =
            vec![partial_rows];
        Ok(output)
    }

    fn forward_verify_batch_stochastic_sparse(
        &mut self,
        requests: &[(RequestId, Vec<u32>, usize, bool, SamplingParams)],
    ) -> Result<Vec<StochasticVerifyOutput>> {
        let (outputs, partial_rows) =
            self.forward_verify_batch_stochastic_sparse_impl(requests)?;
        self.last_stochastic_partial_fallback_rows = partial_rows;
        Ok(outputs)
    }

    fn forward_tree_verify_sparse(
        &mut self,
        request_id: RequestId,
        tree: &bf_spec::DraftTree,
        start_pos: usize,
        capture_dspark: bool,
        params: &SamplingParams,
    ) -> Result<TreeVerifyForwardResult> {
        let Self {
            model,
            queue,
            dist,
            seq_ids,
            caches,
            engram_histories,
            dspark_caches,
            pending_dspark_hidden,
            tree_verify_hidden,
            verify_snapshots,
            last_stochastic_partial_fallback_rows,
            ..
        } = self;
        tree_verify_hidden.remove(&request_id);
        verify_snapshots.remove(&request_id);
        if let Some(cache) = dspark_caches.get(&request_id)
            && cache.offset != start_pos
        {
            return Err(EngineError::Backend(format!(
                "DSpark context offset {} != tree verify start_pos {start_pos}",
                cache.offset
            )));
        }
        if pending_dspark_hidden.contains_key(&request_id) {
            return Err(EngineError::Backend(
                "DSpark pending context must be consumed before tree verify"
                    .to_string(),
            ));
        }
        let Some(kv) = caches.get_mut(&request_id) else {
            return Err(EngineError::RequestNotFound(request_id));
        };
        let depth = model
            .config
            .text_config
            .engram_max_ngram_size
            .saturating_sub(1);
        let history = engram_histories
            .get(&request_id)
            .cloned()
            .unwrap_or_else(|| vec![-1i64; depth]);
        let tree_mask = tree.ancestor_bitmasks();
        let want_capture = capture_dspark && model.dspark.is_some();
        if let Some(dist_ctx) = dist.as_ref() {
            let seq_id = *seq_ids
                .get(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            broadcast_step_command(
                dist_ctx,
                &StepCommand::ForwardTreeVerify {
                    seq_id,
                    tokens: tree.tokens.clone(),
                    parents: tree.parents.clone(),
                    depths: tree.depths.clone(),
                    tree_mask: tree_mask.clone(),
                    start_pos,
                    capture_dspark: want_capture,
                },
            )?;
        }
        let input = TreeVerifyInput {
            tokens: &tree.tokens,
            parents: &tree.parents,
            depths: &tree.depths,
            tree_mask: &tree_mask,
        };
        let filter = if is_untruncated_softmax(params) {
            None
        } else {
            Some(stochastic_target_filter(params))
        };
        let mut output = model.forward_tree_verify(
            queue,
            &input,
            kv,
            &history,
            start_pos,
            want_capture,
            false,
            filter,
        )?;
        if output.rows != tree.num_nodes() {
            return Err(EngineError::Backend(format!(
                "tree verify returned {} rows for {} tree nodes",
                output.rows,
                tree.num_nodes()
            )));
        }
        let dspark_hidden_rows = output.dspark_hidden_rows;
        let dspark_hidden_cols = output.dspark_hidden_cols;
        let dspark_hidden = if want_capture {
            output.dspark_hidden.take()
        } else {
            None
        };
        let (stochastic_output, partial_fallback_rows) =
            stochastic_output_from_forward(output, params);
        let (target_sparse, dense_logits) = match stochastic_output {
            StochasticVerifyOutput::Sparse(target_p) => (Some(target_p), None),
            StochasticVerifyOutput::Dense(rows) => (None, Some(rows)),
        };
        *last_stochastic_partial_fallback_rows = vec![partial_fallback_rows];
        if let Some(hidden) = dspark_hidden.as_ref() {
            tree_verify_hidden.insert(
                request_id,
                CapturedTreeDSparkHidden {
                    hidden: hidden.clone(),
                    rows: dspark_hidden_rows,
                    cols: dspark_hidden_cols,
                },
            );
        }
        Ok(TreeVerifyForwardResult {
            target_sparse,
            dense_logits,
            dspark_hidden,
            dspark_hidden_rows,
            dspark_hidden_cols,
            partial_fallback_rows,
        })
    }

    fn commit_tree_winning_path(
        &mut self,
        request_id: RequestId,
        winning_path: &[usize],
        winning_tokens: &[u32],
        dspark_start_pos: usize,
    ) -> Result<()> {
        if winning_path.is_empty() || winning_path.len() != winning_tokens.len()
        {
            return Err(EngineError::Backend(format!(
                "invalid tree commit: path_len={} tokens_len={}",
                winning_path.len(),
                winning_tokens.len()
            )));
        }
        let Self {
            model,
            queue,
            dist,
            seq_ids,
            caches,
            engram_histories,
            dspark_caches,
            pending_dspark_hidden,
            tree_verify_hidden,
            token_histories,
            verify_snapshots,
            tree_commit_in_flight,
            ..
        } = self;
        let kv = caches
            .get_mut(&request_id)
            .ok_or(EngineError::RequestNotFound(request_id))?;
        if let Some(dist_ctx) = dist.as_ref() {
            let seq_id = *seq_ids
                .get(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            broadcast_step_command(
                dist_ctx,
                &StepCommand::CommitTreeWinningPath {
                    seq_id,
                    winning_path: winning_path.to_vec(),
                    winning_tokens: winning_tokens.to_vec(),
                    start_pos: dspark_start_pos,
                },
            )?;
        }
        model.commit_tree_winning_path(queue, kv, winning_path)?;
        *tree_commit_in_flight = true;

        let max_ngram = model.config.text_config.engram_max_ngram_size;
        let depth = max_ngram.saturating_sub(1);
        let current_engram = engram_histories
            .get(&request_id)
            .cloned()
            .unwrap_or_else(|| vec![-1i64; depth]);
        let updated_engram = if let Some(hasher) = model.engram_hasher.as_ref()
        {
            let (_, updated) = compute_engram_rows_for_chunk_with_image_mask(
                hasher,
                model.engram_token_map.as_deref(),
                winning_tokens,
                &current_engram,
                dspark_start_pos,
                max_ngram,
                None,
            );
            updated
        } else {
            vec![-1i64; depth]
        };
        engram_histories.insert(request_id, updated_engram);

        let tokens_hist = token_histories.entry(request_id).or_default();
        if dspark_start_pos == 0 {
            tokens_hist.clear();
        }
        if tokens_hist.len() > dspark_start_pos {
            tokens_hist.truncate(dspark_start_pos);
        }
        if tokens_hist.len() < dspark_start_pos {
            tokens_hist.resize(dspark_start_pos, 0);
        }
        tokens_hist.extend_from_slice(winning_tokens);
        verify_snapshots.remove(&request_id);

        let captured = tree_verify_hidden.remove(&request_id);
        if let Some(captured) = captured
            && captured.rows > 0
            && captured.cols > 0
            && dspark_caches.contains_key(&request_id)
        {
            let kept_rows = winning_path.len();
            let main_cols = dspark_main_hidden_cols(&model.config.text_config);
            if captured.cols == main_cols {
                let hidden = if winning_path_is_contiguous_prefix(winning_path)
                {
                    captured.hidden.clone()
                } else {
                    model.gather_dspark_winning_hidden(
                        queue,
                        &captured.hidden,
                        winning_path,
                        captured.cols,
                    )?
                };
                pending_dspark_hidden.insert(
                    request_id,
                    PendingDSparkContext {
                        hidden,
                        start_pos: dspark_start_pos,
                        total_rows: kept_rows,
                        kept_rows,
                    },
                );
            } else if let Some(cache) = dspark_caches.get_mut(&request_id) {
                let hidden = if winning_path_is_contiguous_prefix(winning_path)
                {
                    captured.hidden.clone()
                } else {
                    model.gather_dspark_winning_hidden(
                        queue,
                        &captured.hidden,
                        winning_path,
                        captured.cols,
                    )?
                };
                append_dspark_context(
                    model,
                    queue,
                    cache,
                    &hidden,
                    kept_rows,
                    captured.cols,
                    dspark_start_pos,
                )?;
            }
        }
        Ok(())
    }

    fn last_stochastic_partial_fallback_rows(&self) -> &[usize] {
        &self.last_stochastic_partial_fallback_rows
    }

    fn prefix_cache_enabled(&self) -> bool {
        !self.prefix_store.is_disabled()
    }

    fn debug_profile_summary(&self) -> Option<String> {
        Some(self.model.debug_profile_summary())
    }

    fn is_offloaded(&self) -> bool {
        self.model
            .layers
            .iter()
            .any(|layer| matches!(&layer.experts, LayerExpertStorage::Offloaded(_)))
    }

    fn total_decode_miss_experts(&self) -> u64 {
        self.model.spec_miss_experts
    }

    fn release_prefill_staging(&mut self) {
        if let Some(dist) = &self.dist {
            let _ = broadcast_step_command(dist, &StepCommand::ReleasePrefillStaging);
        }
        self.model.release_prefill_staging();
    }

    fn touch_residency(&mut self) -> Result<()> {
        if self.tree_commit_in_flight {
            self.drain_queue_before_cpu_kv_access()?;
        }
        if let Some(dist) = &self.dist {
            broadcast_step_command(dist, &StepCommand::TouchResidency)?;
        }
        self.model.touch_residency(&self.queue)?;
        Ok(())
    }

    fn maybe_rebalance_residency(&mut self) {
        if let Err(err) = self.sync_before_cpu_kv_access() {
            tracing::warn!("failed to sync GPU queue before live rebalance: {err:#}");
            return;
        }
        match self.model.maybe_rebalance_expert_residency() {
            Ok(moved) if moved > 0 => {
                self.model.attach_residency_to_queue(&self.queue);
            }
            Ok(_) => {}
            Err(err) => {
                tracing::warn!("live expert residency rebalance failed: {err:#}");
            }
        }
    }
}

/// Compute honest end-to-end wall-clock decode duration and inter-token
/// throughput (`(completion_tokens - 1) / (last_token_at - first_token_at)`).
///
/// Includes DSpark drafting, target verification, KV rollback, host sampling,
/// and detokenization so reported `decode_secs` and `generation_tps` match
/// client-observed streaming throughput apples-to-apples (e.g. oMLX).
fn compute_wall_decode_metrics(
    completion_tokens: usize,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    legacy_decode_secs: f64,
    draft_secs: f64,
    verify_secs: f64,
    rollback_secs: f64,
) -> (f64, f64) {
    let component_sum = verify_secs.max(legacy_decode_secs) + draft_secs + rollback_secs;
    if let (Some(t_first), Some(t_last)) = (first_token_at, last_token_at) {
        if completion_tokens <= 1 {
            return (0.0, 0.0);
        }
        let wall = t_last.saturating_duration_since(t_first).as_secs_f64();
        let decode_secs = wall.max(component_sum);
        let decode_tokens = completion_tokens - 1;
        let tps = if decode_secs > 0.0 {
            decode_tokens as f64 / decode_secs
        } else {
            0.0
        };
        return (decode_secs, tps);
    }
    let decode_secs = component_sum;
    let tps = if decode_secs > 0.0 {
        completion_tokens as f64 / decode_secs
    } else {
        0.0
    };
    (decode_secs, tps)
}

struct RequestRuntime {
    rng: Rng,
    /// Incremental `prompt_tokens + generated_tokens` mirror; avoids
    /// rebuilding/cloning the full history on every decode cycle.
    history: Vec<u32>,
    detokenizer: Option<StreamingDetokenizer>,
    kv_created: bool,
    kv_len: usize,
    cached_tokens: usize,
    prefill_started_at: Option<Instant>,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    prefill_secs: f64,
    decode_secs: f64,
    spec_steps: u64,
    req_drafted: u64,
    req_accepted: u64,
    depth_drafted: [u64; 8],
    depth_accepted: [u64; 8],
    copy_cycles: u64,
    copy_drafted: u64,
    copy_accepted: u64,
    sparse_exact_steps: u64,
    dense_fallback_steps: u64,
    sparse_partial_fallback_steps: u64,
    tree_cycles: u64,
    tree_extra_nodes: u64,
    tree_rescues: u64,
    draft_secs: f64,
    verify_secs: f64,
    rollback_secs: f64,
    last_prefill_logits: Option<Vec<f32>>,
    context_proposer: ContextCopyProposer,
    /// EMA of the planned DSpark draft depth for this request.
    dspark_depth_ema: f32,
    raw_text: String,
    emitted_text_len: usize,
}

struct BatchDecodeItem {
    id: RequestId,
    anchor: u32,
    start_pos: usize,
    params: SamplingParams,
}

struct SpecDecodeItem {
    id: RequestId,
    anchor: u32,
    start_pos: usize,
    history_len: usize,
    params: SamplingParams,
    max_draft: usize,
    remaining_max_tokens: usize,
    max_seq_len: usize,
    draft_tokens: Vec<u32>,
    draft_probs: Vec<Vec<f32>>,
    draft_sparse_q: Option<bf_spec::SparseDraftQ>,
    confidences: Vec<f32>,
    from_context_copy: bool,
    from_dspark: bool,
}

impl RequestRuntime {
    fn new(
        id: RequestId,
        params: &SamplingParams,
        tokenizer: Option<&BfTokenizer>,
        prompt_tokens: &[u32],
    ) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 0xD1B5_4A32_D192_ED03
        });
        let mut context_proposer = ContextCopyProposer::for_spec_decode();
        context_proposer.ingest(prompt_tokens);
        let mut history =
            Vec::with_capacity(prompt_tokens.len().saturating_add(params.max_tokens.max(1)));
        history.extend_from_slice(prompt_tokens);
        Self {
            rng: Rng::new(seed),
            history,
            detokenizer: tokenizer.map(|tok| tok.streaming_detokenizer()),
            kv_created: false,
            kv_len: 0,
            cached_tokens: 0,
            prefill_started_at: None,
            first_token_at: None,
            last_token_at: None,
            prefill_secs: 0.0,
            decode_secs: 0.0,
            spec_steps: 0,
            req_drafted: 0,
            req_accepted: 0,
            depth_drafted: [0; 8],
            depth_accepted: [0; 8],
            copy_cycles: 0,
            copy_drafted: 0,
            copy_accepted: 0,
            sparse_exact_steps: 0,
            dense_fallback_steps: 0,
            sparse_partial_fallback_steps: 0,
            tree_cycles: 0,
            tree_extra_nodes: 0,
            tree_rescues: 0,
            draft_secs: 0.0,
            verify_secs: 0.0,
            rollback_secs: 0.0,
            last_prefill_logits: None,
            context_proposer,
            dspark_depth_ema: 0.0,
            raw_text: String::new(),
            emitted_text_len: 0,
        }
    }

    fn telemetry(&self) -> RequestSpecTelemetry {
        RequestSpecTelemetry {
            spec_steps: self.spec_steps,
            drafted: self.req_drafted,
            accepted: self.req_accepted,
            depth_drafted: self.depth_drafted,
            depth_accepted: self.depth_accepted,
            copy_cycles: self.copy_cycles,
            copy_drafted: self.copy_drafted,
            copy_accepted: self.copy_accepted,
            sparse_exact_steps: self.sparse_exact_steps,
            dense_fallback_steps: self.dense_fallback_steps,
            sparse_partial_fallback_steps: self.sparse_partial_fallback_steps,
            tree_cycles: self.tree_cycles,
            tree_extra_nodes: self.tree_extra_nodes,
            tree_rescues: self.tree_rescues,
            draft_secs: self.draft_secs,
            verify_secs: self.verify_secs,
            rollback_secs: self.rollback_secs,
        }
    }

    fn record_spec_round(
        &mut self,
        drafted: usize,
        accepted: usize,
        from_context_copy: bool,
        from_dspark: bool,
    ) {
        self.req_drafted = self.req_drafted.saturating_add(drafted as u64);
        self.req_accepted = self.req_accepted.saturating_add(accepted as u64);
        if from_dspark {
            let k = drafted.min(8);
            let a = accepted.min(k);
            for (j, slot) in self.depth_drafted.iter_mut().take(k).enumerate() {
                if j <= a {
                    *slot = slot.saturating_add(1);
                }
            }
            for slot in self.depth_accepted.iter_mut().take(a) {
                *slot = slot.saturating_add(1);
            }
        }
        if from_context_copy {
            self.copy_cycles = self.copy_cycles.saturating_add(1);
            self.copy_drafted = self.copy_drafted.saturating_add(drafted as u64);
            self.copy_accepted = self.copy_accepted.saturating_add(accepted as u64);
        }
    }

    fn record_tree_cycle(&mut self, extra_nodes: u64, rescued: bool) {
        self.tree_cycles = self.tree_cycles.saturating_add(1);
        self.tree_extra_nodes = self.tree_extra_nodes.saturating_add(extra_nodes);
        if rescued {
            self.tree_rescues = self.tree_rescues.saturating_add(1);
        }
    }

    /// Smoothed planned DSpark draft depth used to ceiling the next proposal.
    fn current_dspark_depth(&self, max_draft: usize) -> usize {
        if self.dspark_depth_ema <= 0.0 {
            return max_draft;
        }
        (self.dspark_depth_ema.round() as usize).clamp(1, max_draft.max(1))
    }

    /// Fold one DSpark proposal's planned depth into the request EMA.
    fn observe_dspark_depth(&mut self, planned_depth: usize) {
        let sample = planned_depth.max(1) as f32;
        if self.dspark_depth_ema <= 0.0 {
            self.dspark_depth_ema = sample;
        } else {
            self.dspark_depth_ema = (1.0 - DSPARK_DEPTH_EMA_ALPHA)
                * self.dspark_depth_ema
                + DSPARK_DEPTH_EMA_ALPHA * sample;
        }
    }
}

fn earliest_stop_sequence(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(stop.as_str()) {
            best = Some(best.map_or(pos, |current| current.min(pos)));
        }
    }
    best
}

/// Incremental tail-window variant of [`earliest_stop_sequence`].
///
/// `old_len` is the byte length of `text` before the most recent token's piece
/// was appended. Any newly completed stop sequence has byte length at most
/// `max_stop_len`, so it must start at or after
/// `old_len.saturating_sub(max_stop_len)`; scanning only that tail avoids
/// rescanning the entire accumulated 80 KB response on every token.
fn earliest_stop_sequence_in_tail(
    text: &str,
    old_len: usize,
    stops: &[String],
) -> Option<usize> {
    if stops.is_empty() || text.is_empty() {
        return None;
    }
    let max_stop_len = stops.iter().map(|stop| stop.len()).max().unwrap_or(0);
    if max_stop_len == 0 {
        return None;
    }
    let mut start = old_len.min(text.len()).saturating_sub(max_stop_len);
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    earliest_stop_sequence(&text[start..], stops).map(|idx| start + idx)
}

fn safe_emit_end(text: &str, stops: &[String]) -> usize {
    let mut safe = text.len();
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        let max_k = stop.len().saturating_sub(1).min(text.len());
        for k in (1..=max_k).rev() {
            if !stop.is_char_boundary(k) {
                continue;
            }
            if text.ends_with(&stop[..k]) {
                let candidate = text.len() - k;
                if text.is_char_boundary(candidate) && candidate < safe {
                    safe = candidate;
                }
                break;
            }
        }
    }
    while safe < text.len() && !text.is_char_boundary(safe) {
        safe += 1;
    }
    safe
}

/// Continuous batching inference engine.
pub struct InferenceEngine<B: ModelBackend> {
    backend: B,
    tokenizer: Option<BfTokenizer>,
    scheduler: ContinuousScheduler,
    spec: SpecController,
    ssd_store: Option<SsdBlockStore>,
    runtimes: HashMap<RequestId, RequestRuntime>,
    prev_miss_experts: u64,
    miss_depth_tracker: MissAwareDepthTracker,
    telemetry: Option<std::sync::Arc<dyn EngineTelemetrySink>>,
}

impl<B: ModelBackend> InferenceEngine<B> {
    /// Create an engine with default scheduler and speculative configs.
    pub fn new(backend: B, tokenizer: Option<BfTokenizer>) -> Self {
        Self::with_config(
            backend,
            tokenizer,
            SchedulerConfig::default(),
            SpecConfig::default(),
        )
    }

    /// Create an engine with explicit scheduler and speculative configs.
    pub fn with_config(
        backend: B,
        tokenizer: Option<BfTokenizer>,
        scheduler_config: SchedulerConfig,
        spec_config: SpecConfig,
    ) -> Self {
        let mut scheduler = ContinuousScheduler::new(scheduler_config);
        scheduler.set_spec_enabled(spec_config.enabled);
        scheduler.set_max_draft_depth(spec_config.max_draft_tokens);
        let spec = SpecController::new(spec_config);
        Self {
            backend,
            tokenizer,
            scheduler,
            spec,
            ssd_store: None,
            runtimes: HashMap::new(),
            prev_miss_experts: 0,
            miss_depth_tracker: MissAwareDepthTracker::from_env(),
            telemetry: None,
        }
    }

    /// Alias for [`InferenceEngine::with_config`].
    pub fn new_with_config(
        backend: B,
        tokenizer: Option<BfTokenizer>,
        scheduler_config: SchedulerConfig,
        spec_config: SpecConfig,
    ) -> Self {
        Self::with_config(backend, tokenizer, scheduler_config, spec_config)
    }

    /// Create an engine from pre-built scheduler and spec controller.
    pub fn with_scheduler(
        backend: B,
        tokenizer: Option<BfTokenizer>,
        scheduler: ContinuousScheduler,
        spec: SpecController,
    ) -> Self {
        Self {
            backend,
            tokenizer,
            scheduler,
            spec,
            ssd_store: None,
            runtimes: HashMap::new(),
            prev_miss_experts: 0,
            miss_depth_tracker: MissAwareDepthTracker::from_env(),
            telemetry: None,
        }
    }

    /// Attach or clear a real-time telemetry sink for live server metrics.
    pub fn set_telemetry_sink(&mut self, sink: Option<std::sync::Arc<dyn EngineTelemetrySink>>) {
        self.telemetry = sink;
    }

    /// Alias for [`InferenceEngine::with_scheduler`].
    pub fn from_parts(
        backend: B,
        tokenizer: Option<BfTokenizer>,
        scheduler: ContinuousScheduler,
        spec: SpecController,
    ) -> Self {
        Self::with_scheduler(backend, tokenizer, scheduler, spec)
    }

    /// Borrow the backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutably borrow the backend.
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Touch the backend's Metal residency set to keep model allocations wired
    /// across idle gaps.
    pub fn touch_residency(&mut self) -> Result<()> {
        self.backend.touch_residency()
    }

    /// Borrow the tokenizer, if configured.
    pub fn tokenizer(&self) -> Option<&BfTokenizer> {
        self.tokenizer.as_ref()
    }

    /// Borrow the scheduler.
    pub fn scheduler(&self) -> &ContinuousScheduler {
        &self.scheduler
    }

    /// Mutably borrow the scheduler.
    pub fn scheduler_mut(&mut self) -> &mut ContinuousScheduler {
        &mut self.scheduler
    }

    /// Borrow the speculative controller.
    pub fn spec(&self) -> &SpecController {
        &self.spec
    }

    /// Mutably borrow the speculative controller.
    pub fn spec_mut(&mut self) -> &mut SpecController {
        &mut self.spec
    }

    /// Borrow the miss-aware verify-depth slope tracker.
    pub fn miss_depth_tracker(&self) -> &MissAwareDepthTracker {
        &self.miss_depth_tracker
    }

    /// Mutably borrow the miss-aware verify-depth slope tracker.
    pub fn miss_depth_tracker_mut(&mut self) -> &mut MissAwareDepthTracker {
        &mut self.miss_depth_tracker
    }

    /// Borrow the optional SSD block store.
    pub fn ssd_store(&self) -> Option<&SsdBlockStore> {
        self.ssd_store.as_ref()
    }

    /// Attach an SSD block store for cold prefix blocks.
    pub fn set_ssd_store(&mut self, store: SsdBlockStore) {
        self.ssd_store = Some(store);
    }

    /// Enqueue a request without immediately running it.
    pub fn enqueue(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        image_spans: impl AsRef<[bf_cache::ImageSpan]>,
        params: SamplingParams,
    ) -> RequestId {
        let prompt_len = prompt_tokens.as_ref().len();
        let max_tokens = params.max_tokens;
        let id = self.scheduler.enqueue(prompt_tokens, image_spans, params);
        if let Some(sink) = &self.telemetry {
            sink.on_request_queued(id, prompt_len, max_tokens);
            sink.on_waiting_order(&self.scheduler.waiting_ids());
        }
        id
    }

    /// Enqueue a multimodal request carrying prepared image inputs and their
    /// image token spans.
    pub fn enqueue_with_images(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        images: impl AsRef<[VisionImageInput]>,
        image_spans: impl AsRef<[bf_cache::ImageSpan]>,
        params: SamplingParams,
    ) -> RequestId {
        let prompt_len = prompt_tokens.as_ref().len();
        let max_tokens = params.max_tokens;
        let id = self
            .scheduler
            .enqueue_with_images(prompt_tokens, images, image_spans, params);
        if let Some(sink) = &self.telemetry {
            sink.on_request_queued(id, prompt_len, max_tokens);
            sink.on_waiting_order(&self.scheduler.waiting_ids());
        }
        id
    }

    /// Alias for [`InferenceEngine::enqueue_with_images`].
    pub fn enqueue_multimodal(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        images: impl AsRef<[VisionImageInput]>,
        image_spans: impl AsRef<[bf_cache::ImageSpan]>,
        params: SamplingParams,
    ) -> RequestId {
        self.enqueue_with_images(prompt_tokens, images, image_spans, params)
    }

    /// Submit a text-only request without immediately running it.
    pub fn submit(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        params: SamplingParams,
    ) -> RequestId {
        self.enqueue(prompt_tokens, Vec::<bf_cache::ImageSpan>::new(), params)
    }

    /// Submit a multimodal request without immediately running it, deriving
    /// image spans from the prepared image payloads.
    pub fn submit_with_images(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        images: impl AsRef<[VisionImageInput]>,
        params: SamplingParams,
    ) -> RequestId {
        let images = images.as_ref();
        let spans: Vec<ImageSpan> = images
            .iter()
            .map(|image| {
                ImageSpan::new(
                    image.span_start,
                    image.span_start.saturating_add(image.types.len()),
                    image.content_hash,
                )
            })
            .collect();
        self.enqueue_with_images(prompt_tokens, images, spans, params)
    }

    /// Alias for [`InferenceEngine::submit_with_images`].
    pub fn submit_multimodal(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        images: impl AsRef<[VisionImageInput]>,
        params: SamplingParams,
    ) -> RequestId {
        self.submit_with_images(prompt_tokens, images, params)
    }

    /// Cancel a request, dropping its KV cache and releasing prefix pins.
    pub fn cancel_request(&mut self, id: RequestId) {
        let _ = self.cancel_request_with_stats(id);
    }

    /// Cancel a request, dropping its KV cache and releasing prefix pins, and
    /// return the telemetry accumulated up to the cancellation point.
    pub fn cancel_request_with_stats(
        &mut self,
        id: RequestId,
    ) -> Option<GenerationStats> {
        let req = self.scheduler.cancel_request(id)?;
        let stats = self.build_generation_stats(&req, self.runtimes.get(&id));
        self.backend.drop_kv_cache(id);
        self.runtimes.remove(&id);
        if let Some(sink) = &self.telemetry {
            sink.on_request_finished(id, &stats, true);
            sink.on_waiting_order(&self.scheduler.waiting_ids());
        }
        if self.scheduler.num_running() == 0 {
            self.backend.maybe_rebalance_residency();
        }
        Some(stats)
    }

    /// Alias for [`InferenceEngine::cancel_request`].
    pub fn cancel(&mut self, id: RequestId) {
        self.cancel_request(id);
    }

    fn ensure_runtime(&mut self, id: RequestId) {
        if self.runtimes.contains_key(&id) {
            return;
        }
        let Some(req) = self.scheduler.request(id) else {
            return;
        };
        let params = req.params.clone();
        let prompt = req.prompt_tokens.clone();
        let rt = RequestRuntime::new(id, &params, self.tokenizer.as_ref(), &prompt);
        self.runtimes.insert(id, rt);
    }

    /// Fold newly observed decode expert misses into the miss-aware tracker.
    fn observe_decode_misses(&mut self) {
        let current = self.backend.total_decode_miss_experts();
        let delta_misses = current.saturating_sub(self.prev_miss_experts);
        self.prev_miss_experts = current;
        if self.backend.is_offloaded()
            || delta_misses > 0
            || self.miss_depth_tracker.ema_misses() > 0.0
        {
            self.miss_depth_tracker.observe_misses(delta_misses);
        }
    }

    /// Plan DSpark depth with the measured latency slope lifted by recent
    /// cold expert misses. Hot/resident paths keep the measured slope
    /// unchanged and delegate directly to [`SpecController::plan_dspark_depth`].
    fn plan_dspark_depth_with_miss_slope(&self, confidences: &[f32]) -> usize {
        if self.miss_depth_tracker.ema_misses() <= 1e-6 {
            return self.spec.plan_dspark_depth(confidences);
        }
        let measured_slope = self.spec.latency().slope();
        let effective_slope =
            self.miss_depth_tracker.adjusted_slope(measured_slope);
        plan_dspark_depth_with_slope(&self.spec, confidences, effective_slope)
    }

    /// Truncate a stochastic DSpark proposal by request cap and planned depth.
    fn finish_sparse_dspark_proposal(
        &self,
        cap: usize,
        tokens: Vec<u32>,
        sparse_q: bf_spec::SparseDraftQ,
        confs: Vec<f32>,
    ) -> Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)> {
        let mut tokens = tokens;
        let mut sparse_q = sparse_q;
        let mut confs = confs;
        let cap = cap.min(tokens.len());
        tokens.truncate(cap);
        sparse_q.ids.truncate(cap);
        sparse_q.probs.truncate(cap);
        confs.truncate(cap);
        if tokens.is_empty() {
            return None;
        }
        let depth = if confs.is_empty() {
            tokens.len()
        } else {
            self.plan_dspark_depth_with_miss_slope(&confs)
                .min(tokens.len())
        };
        if depth == 0 {
            return None;
        }
        tokens.truncate(depth);
        sparse_q.ids.truncate(depth);
        sparse_q.probs.truncate(depth);
        confs.truncate(depth);
        Some((tokens, sparse_q, confs))
    }

    /// Adaptive DSpark `max_drafts` request cap.
    ///
    /// Tracks the acceptance-based depth controller and, under sustained cold
    /// on-demand expert misses, keeps at least two draft positions so
    /// acceptance can always recover upward. Also ceilings the proposal by the
    /// request's smoothed planned depth so shallow cycles do not pay for
    /// wasted `lm_head` rows and Markov + sampling steps.
    fn adaptive_dspark_draft_cap(
        &self,
        request_id: RequestId,
        max_draft: usize,
    ) -> usize {
        if max_draft == 0 {
            return 0;
        }
        let recommended = self.spec.recommended_dspark_depth(max_draft);
        let budget = if self.miss_depth_tracker.ema_misses() > 4.0
            && recommended < max_draft
        {
            recommended.clamp(2, max_draft)
        } else {
            recommended
        };
        let cur_depth = self
            .runtimes
            .get(&request_id)
            .map(|rt| rt.current_dspark_depth(max_draft))
            .unwrap_or(max_draft);
        effective_dspark_propose_cap(budget, cur_depth)
    }

    fn ensure_kv_cache(&mut self, id: RequestId) -> Result<()> {
        let already = self
            .runtimes
            .get(&id)
            .map(|rt| rt.kv_created)
            .unwrap_or(false);
        if already {
            return Ok(());
        }
        let Some(req) = self.scheduler.request(id) else {
            return Err(EngineError::RequestNotFound(id));
        };
        let prompt_len = req.prompt_tokens.len();
        let max_tokens = req.params.max_tokens;
        let max_draft = self.spec.config().max_draft_tokens;
        let max_seq_len = prompt_len
            .saturating_add(max_tokens)
            .saturating_add(max_draft)
            .saturating_add(16)
            .max(1);
        self.backend.create_kv_cache(id, max_seq_len)?;
        if let Some(rt) = self.runtimes.get_mut(&id) {
            rt.kv_created = true;
        }
        Ok(())
    }

    fn append_tokens(
        &mut self,
        id: RequestId,
        tokens: &[u32],
        delta: &mut GenerationDelta,
    ) -> Option<FinishReason> {
        let Self {
            scheduler, runtimes, ..
        } = self;
        let Some(rt) = runtimes.get_mut(&id) else {
            return Some(FinishReason::Cancelled);
        };
        let Some(req) = scheduler.request_mut(id) else {
            return Some(FinishReason::Cancelled);
        };
        let stops: &[String] = &req.params.stop_sequences;
        let mut finish_reason: Option<FinishReason> = None;
        for &tok in tokens {
            req.generated_tokens.push(tok);
            rt.history.push(tok);
            delta.token_ids.push(tok);
            rt.context_proposer.ingest(&[tok]);

            if req.params.stop_token_ids.contains(&tok) {
                finish_reason = Some(FinishReason::Stop);
                break;
            }

            let old_len = rt.raw_text.len();
            if let Some(detok) = rt.detokenizer.as_mut() {
                if let Ok(piece) = detok.push_token(tok) {
                    rt.raw_text.push_str(&piece);
                }
            }

            if let Some(idx) =
                earliest_stop_sequence_in_tail(&rt.raw_text, old_len, stops)
            {
                let start = rt.emitted_text_len.min(idx);
                if idx > start && rt.raw_text.is_char_boundary(start) {
                    delta.text.push_str(&rt.raw_text[start..idx]);
                    rt.emitted_text_len = idx;
                }
                finish_reason = Some(FinishReason::Stop);
                break;
            }

            let safe = safe_emit_end(&rt.raw_text, stops);
            if safe > rt.emitted_text_len && rt.raw_text.is_char_boundary(rt.emitted_text_len) {
                delta.text
                    .push_str(&rt.raw_text[rt.emitted_text_len..safe]);
                rt.emitted_text_len = safe;
            }

            if req.generated_tokens.len() >= req.params.max_tokens {
                finish_reason = Some(FinishReason::Length);
                break;
            }
        }
        if !tokens.is_empty() {
            let now = Instant::now();
            rt.last_token_at = Some(now);
            let elapsed_secs = rt
                .first_token_at
                .map(|t0| now.saturating_duration_since(t0).as_secs_f64())
                .unwrap_or(0.0);
            if let Some(sink) = &self.telemetry {
                sink.on_decode_progress(id, req.generated_tokens.len(), elapsed_secs);
            }
        }
        finish_reason
    }

    fn finish_request_internal(
        &mut self,
        id: RequestId,
        reason: FinishReason,
        delta: &mut GenerationDelta,
    ) {
        let stops = self
            .scheduler
            .request(id)
            .map(|r| r.params.stop_sequences.clone())
            .unwrap_or_default();
        if let Some(rt) = self.runtimes.get_mut(&id) {
            if let Some(detok) = rt.detokenizer.as_mut() {
                if let Ok(tail) = detok.finalize() {
                    rt.raw_text.push_str(&tail);
                }
            }
            let end = if matches!(reason, FinishReason::Stop) {
                earliest_stop_sequence(&rt.raw_text, &stops).unwrap_or(rt.raw_text.len())
            } else {
                rt.raw_text.len()
            };
            let start = rt.emitted_text_len.min(end);
            if end > start
                && rt.raw_text.is_char_boundary(start)
                && rt.raw_text.is_char_boundary(end)
            {
                delta.text.push_str(&rt.raw_text[start..end]);
                rt.emitted_text_len = end;
            }
        }
        let Some(req) = self.scheduler.finish_request(id, reason.clone()) else {
            return;
        };
        if matches!(reason, FinishReason::Stop | FinishReason::Length)
            && self.backend.prefix_cache_enabled()
        {
            let prompt_len = req.prompt_tokens.len();
            let full_len = prompt_len.saturating_add(req.generated_tokens.len());
            let current_kv_len = self
                .runtimes
                .get(&id)
                .map(|rt| rt.kv_len)
                .unwrap_or(0);
            // Make the final generated token part of the KV state so the
            // finish snapshot covers the complete prompt + reply.
            if full_len >= 16
                && current_kv_len < full_len
                && current_kv_len >= prompt_len
            {
                let missing =
                    req.generated_tokens[current_kv_len - prompt_len..].to_vec();
                if !missing.is_empty() {
                    let capture = self.spec.config().enabled;
                    if self
                        .backend
                        .forward_logits(id, &missing, current_kv_len, capture)
                        .is_ok()
                        && let Some(rt) = self.runtimes.get_mut(&id)
                    {
                        rt.kv_len = full_len;
                    }
                }
            }
            let kv_len = self
                .runtimes
                .get(&id)
                .map(|rt| rt.kv_len)
                .unwrap_or(0);
            if kv_len >= 16 && kv_len >= prompt_len && kv_len <= full_len {
                let mut full_tokens = req.prompt_tokens.clone();
                full_tokens.extend_from_slice(
                    &req.generated_tokens[..kv_len - prompt_len],
                );
                if full_tokens.len() == kv_len {
                    self.backend.save_prefix_snapshot_with_images(
                        id,
                        &full_tokens,
                        &req.image_spans,
                    );
                }
            }
        }
        let stats = self.build_generation_stats(&req, self.runtimes.get(&id));
        self.backend.drop_kv_cache(id);
        self.runtimes.remove(&id);
        if let Some(sink) = &self.telemetry {
            let aborted = matches!(reason, FinishReason::Cancelled | FinishReason::Error(_));
            sink.on_request_finished(id, &stats, aborted);
            sink.on_waiting_order(&self.scheduler.waiting_ids());
        }
        if self.scheduler.num_running() == 0 {
            self.backend.maybe_rebalance_residency();
        }
        if profile_spec_enabled() {
            let telemetry = &stats.spec_telemetry;
            let spec_steps = telemetry.spec_steps;
            let drafted = telemetry.drafted;
            let accepted = telemetry.accepted;
            let avg_acc = if spec_steps > 0 {
                accepted as f64 / spec_steps as f64
            } else {
                0.0
            };
            eprintln!(
                "[bf-profile] prompt={} cached={} gen={} prefill={:.1}ms decode={:.1}ms tps={:.1} spec_steps={} drafted={} accepted={} avg_acc={:.2} draft_ms={:.1} verify_ms={:.1} rollback_ms={:.1}",
                stats.prompt_tokens,
                stats.cached_tokens,
                stats.completion_tokens,
                stats.prefill_secs * 1000.0,
                stats.decode_secs * 1000.0,
                stats.generation_tps,
                spec_steps,
                drafted,
                accepted,
                avg_acc,
                telemetry.draft_secs * 1000.0,
                telemetry.verify_secs * 1000.0,
                telemetry.rollback_secs * 1000.0,
            );
            if let Some(extra) = self.backend.debug_profile_summary() {
                eprintln!("[bf-profile] {extra}");
            }
        }
        delta.finished = Some(reason);
        delta.stats = Some(stats);
    }

    fn build_generation_stats(
        &self,
        req: &ScheduledRequest,
        rt: Option<&RequestRuntime>,
    ) -> GenerationStats {
        let prompt_tokens = req.prompt_tokens.len();
        let completion_tokens = req.generated_tokens.len();
        let prefill_secs = rt.map(|r| r.prefill_secs).unwrap_or(0.0);
        let cached_tokens = rt
            .map(|r| r.cached_tokens)
            .unwrap_or(0)
            .max(req.matched_prefix_tokens)
            .min(prompt_tokens);
        let spec_telemetry = rt.map(|r| r.telemetry()).unwrap_or_default();
        let (decode_secs, generation_tps) = compute_wall_decode_metrics(
            completion_tokens,
            rt.and_then(|r| r.first_token_at),
            rt.and_then(|r| r.last_token_at),
            rt.map(|r| r.decode_secs).unwrap_or(0.0),
            spec_telemetry.draft_secs,
            spec_telemetry.verify_secs,
            spec_telemetry.rollback_secs,
        );
        GenerationStats {
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            prefill_secs,
            decode_secs,
            prompt_tps: if prefill_secs > 0.0 {
                prompt_tokens as f64 / prefill_secs
            } else {
                0.0
            },
            generation_tps,
            spec_stats: self.spec.stats().clone(),
            tree_cycles: spec_telemetry.tree_cycles,
            tree_extra_nodes: spec_telemetry.tree_extra_nodes,
            tree_rescues: spec_telemetry.tree_rescues,
            spec_telemetry,
        }
    }

    fn run_prefill_slice(
        &mut self,
        id: RequestId,
        slice: PrefillSlice,
    ) -> Result<Option<GenerationDelta>> {
        self.ensure_runtime(id);
        if let Some(rt) = self.runtimes.get_mut(&id) {
            rt.prefill_started_at.get_or_insert_with(Instant::now);
        }
        self.ensure_kv_cache(id)?;
        let (prompt_len, params, restored, image_spans) = {
            let Some(req) = self.scheduler.request(id) else {
                return Ok(None);
            };
            let prompt_len = req.prompt_tokens.len();
            let params = req.params.clone();
            let image_spans = req.image_spans.clone();
            let should_restore = prompt_len > 1
                && self
                    .runtimes
                    .get(&id)
                    .map(|rt| rt.kv_len == 0)
                    .unwrap_or(false);
            let restored = if should_restore {
                self.backend
                    .try_restore_prefix_with_images(
                        id,
                        &req.prompt_tokens,
                        &req.image_spans,
                    )?
                    .min(prompt_len.saturating_sub(1))
            } else {
                0
            };
            (prompt_len, params, restored, image_spans)
        };
        if restored > 0
            && let Some(rt) = self.runtimes.get_mut(&id)
        {
            rt.kv_created = true;
            rt.kv_len = restored;
            rt.cached_tokens = restored;
        }
        let cached_tokens = self
            .runtimes
            .get(&id)
            .map(|rt| rt.cached_tokens)
            .unwrap_or(0);
        if let Some(sink) = &self.telemetry {
            sink.on_prefill_started(id, prompt_len, cached_tokens, params.max_tokens);
        }
        let feed_start = self
            .runtimes
            .get(&id)
            .map(|rt| rt.kv_len.min(prompt_len))
            .unwrap_or(0);
        let mut desired_end = slice
            .token_offset
            .saturating_add(slice.tokens_len)
            .min(prompt_len)
            .max(feed_start);
        // Keep every image span whole within a single prefill forward call.
        loop {
            let mut extended = desired_end;
            for span in &image_spans {
                if span.start_token < extended && extended < span.end_token {
                    extended = span.end_token;
                }
            }
            let extended = extended.min(prompt_len);
            if extended <= desired_end {
                break;
            }
            desired_end = extended;
        }
        let capture = self.spec.config().enabled;
        let ced_window = self.backend.ced_sliding_window();
        let chunk_size = self.scheduler.config().prefill_chunk_size.max(1);

        // Snapshot at prompt_len - 1 as well so an exact prompt repeat leaves
        // one fresh suffix token to produce logits.
        let split_final = desired_end == prompt_len
            && restored == 0
            && prompt_len >= 16
            && feed_start + 1 < prompt_len
            && !image_spans.iter().any(|span| span.splits_at(prompt_len - 1));
        let chunks: Vec<(usize, usize)> = if split_final {
            vec![(feed_start, prompt_len - 1), (prompt_len - 1, prompt_len)]
        } else if desired_end > feed_start {
            vec![(feed_start, desired_end)]
        } else {
            Vec::new()
        };
        let mut saved_split_final_snapshot = false;
        for (start, end) in chunks {
            if end <= start {
                continue;
            }
            let (tokens, local_images, next_tokens) = {
                let Some(req) = self.scheduler.request(id) else {
                    return Ok(None);
                };
                let tokens = req.prompt_tokens[start..end].to_vec();
                let next_tokens = if end < prompt_len {
                    let next_end = (end + chunk_size).min(prompt_len);
                    Some(req.prompt_tokens[end..next_end].to_vec())
                } else {
                    None
                };
                let local_images: Vec<VisionImageInput> = req
                    .images
                    .iter()
                    .filter(|image| {
                        let image_end =
                            image.span_start.saturating_add(image.types.len());
                        image.span_start >= start && image_end <= end
                    })
                    .map(|image| {
                        let mut local = image.clone();
                        local.span_start -= start;
                        local
                    })
                    .collect();
                (tokens, local_images, next_tokens)
            };
            let started = Instant::now();
            let remaining_after = prompt_len.saturating_sub(end);
            let skip_decoder =
                ced_window.is_some_and(|window| remaining_after > window);
            if let Some(sink) = self.telemetry.clone() {
                let base_prefill_secs = self
                    .runtimes
                    .get(&id)
                    .map(|rt| rt.prefill_secs)
                    .unwrap_or(0.0);
                self.backend.set_prefill_progress_cb(Some(std::sync::Arc::new(
                    move |call_done, call_elapsed| {
                        let processed = start.saturating_add(call_done).min(prompt_len);
                        let new_done = processed.saturating_sub(cached_tokens);
                        sink.on_prefill_progress(
                            id,
                            processed,
                            new_done,
                            base_prefill_secs + call_elapsed,
                        );
                    },
                )));
            }
            let forward_res = if local_images.is_empty() {
                self.backend.forward_prefill_ced_with_lookahead(
                    id,
                    &tokens,
                    next_tokens.as_deref(),
                    start,
                    capture && !skip_decoder,
                    skip_decoder,
                )
            } else {
                self.backend.forward_prefill_ced_with_images_and_lookahead(
                    id,
                    &tokens,
                    &local_images,
                    next_tokens.as_deref(),
                    start,
                    capture && !skip_decoder,
                    skip_decoder,
                )
            };
            if self.telemetry.is_some() {
                self.backend.set_prefill_progress_cb(None);
            }
            let last_logit = forward_res?;
            let elapsed = started.elapsed().as_secs_f64();
            let total_prefill_secs = if let Some(rt) = self.runtimes.get_mut(&id) {
                rt.prefill_secs += elapsed;
                rt.kv_len = end;
                if let Some(last) = last_logit {
                    rt.last_prefill_logits = Some(last);
                }
                rt.prefill_secs
            } else {
                elapsed
            };
            if let Some(sink) = &self.telemetry {
                let new_done = end.saturating_sub(cached_tokens);
                sink.on_prefill_progress(id, end, new_done, total_prefill_secs);
            }
            let save_boundary = if split_final && end == prompt_len - 1 && !skip_decoder {
                true
            } else {
                !skip_decoder
                    && end < prompt_len
                    && end % INTERMEDIATE_PREFIX_SNAPSHOT_STRIDE == 0
            };
            if save_boundary
                && let Some(req) = self.scheduler.request(id)
            {
                self.backend.save_prefix_snapshot_with_images(
                    id,
                    &req.prompt_tokens[..end],
                    &req.image_spans,
                );
                if split_final && end == prompt_len - 1 {
                    saved_split_final_snapshot = true;
                }
            }
        }

        if desired_end < prompt_len {
            return Ok(None);
        }
        // Prefill is complete for this request: drop any cached transient
        // prefill staging before decode begins so idle RAM returns to 0 GiB.
        self.backend.release_prefill_staging();
        if let Some(rt) = self.runtimes.get_mut(&id) {
            rt.kv_len = prompt_len;
        }
        if !saved_split_final_snapshot
            && let Some(req) = self.scheduler.request(id)
        {
            self.backend.save_prefix_snapshot_with_images(
                id,
                &req.prompt_tokens,
                &req.image_spans,
            );
        }

        let mut delta = GenerationDelta::new(id);
        if params.max_tokens == 0 {
            let completed_prefill_secs = if let Some(rt) = self.runtimes.get_mut(&id) {
                if let Some(t0) = rt.prefill_started_at {
                    rt.prefill_secs = t0.elapsed().as_secs_f64().max(rt.prefill_secs);
                }
                rt.prefill_secs
            } else {
                0.0
            };
            if let Some(sink) = &self.telemetry {
                sink.on_prefill_finished(id, prompt_len, cached_tokens, completed_prefill_secs);
            }
            self.finish_request_internal(id, FinishReason::Length, &mut delta);
            return Ok(Some(delta));
        }

        let last_logits = self
            .runtimes
            .get(&id)
            .and_then(|rt| rt.last_prefill_logits.clone())
            .unwrap_or_else(|| vec![0.0f32; self.backend.vocab_size().max(1)]);
        let history = self
            .scheduler
            .request(id)
            .map(|req| req.prompt_tokens.clone())
            .unwrap_or_default();
        let token = {
            let Some(rt) = self.runtimes.get_mut(&id) else {
                return Ok(None);
            };
            sample_next_token(&last_logits, &params, &history, &mut rt.rng)
        };
        let completed_prefill_secs = if let Some(rt) = self.runtimes.get_mut(&id) {
            let now = Instant::now();
            rt.first_token_at = Some(now);
            rt.last_token_at = Some(now);
            if let Some(t0) = rt.prefill_started_at {
                rt.prefill_secs = now
                    .saturating_duration_since(t0)
                    .as_secs_f64()
                    .max(rt.prefill_secs);
            }
            rt.prefill_secs
        } else {
            0.0
        };
        if let Some(sink) = &self.telemetry {
            sink.on_prefill_finished(id, prompt_len, cached_tokens, completed_prefill_secs);
        }
        let finish = self.append_tokens(id, &[token], &mut delta);
        if let Some(reason) = finish {
            self.finish_request_internal(id, reason, &mut delta);
        }
        Ok(Some(delta))
    }

    /// Verify a greedy linear draft chain from GPU argmax tokens. Records the
    /// same spec statistics as [`SpecController::verify_linear_full`] by
    /// feeding one-hot sparse target rows (one token id per verify row, with
    /// no dense `vocab`-sized allocation).
    #[allow(clippy::too_many_arguments)]
    fn verify_linear_greedy_tokens(
        &mut self,
        draft_tokens: &[u32],
        target_tokens: &[u32],
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) -> SpecRoundResult {
        let row_count = draft_tokens.len() + 1;
        let mut ids = Vec::with_capacity(row_count);
        let mut probs = Vec::with_capacity(row_count);
        for i in 0..row_count {
            let tok = target_tokens.get(i).copied().unwrap_or(0);
            ids.push(vec![tok]);
            probs.push(vec![1.0]);
        }
        let target_p = bf_spec::SparseTargetP::new(ids, probs);
        let mut rng = Rng::new(0);
        let result = self.spec.verify_linear_sparse_full(
            draft_tokens,
            None,
            &target_p,
            &mut rng,
            confidences,
            from_context_copy,
            from_dspark,
        );
        let (accepted, bonus) =
            greedy_verify_from_tokens(draft_tokens, target_tokens);
        debug_assert_eq!(accepted, result.accepted);
        debug_assert_eq!(bonus, result.bonus_token);
        result
    }

    fn run_decode_slice(
        &mut self,
        id: RequestId,
        slice: DecodeSlice,
    ) -> Result<Option<GenerationDelta>> {
        self.ensure_runtime(id);
        let Some(req) = self.scheduler.request(id) else {
            return Ok(None);
        };
        let prompt_len = req.prompt_tokens.len();
        let params = req.params.clone();
        let generated_empty = req.generated_tokens.is_empty();
        let kv_ready = self
            .runtimes
            .get(&id)
            .map(|rt| rt.kv_created && rt.kv_len >= prompt_len)
            .unwrap_or(false);
        if !kv_ready || (generated_empty && prompt_len > 0) {
            let rt_len = self.runtimes.get(&id).map(|rt| rt.kv_len).unwrap_or(0);
            let tokens_len = prompt_len.saturating_sub(rt_len);
            let prefill = PrefillSlice {
                request_id: id,
                token_offset: rt_len,
                tokens_len,
            };
            return self.run_prefill_slice(id, prefill);
        }
        self.backend.release_prefill_staging();

        let Some(req) = self.scheduler.request(id) else {
            return Ok(None);
        };
        let generated_len = req.generated_tokens.len();
        let remaining_max_tokens = params.max_tokens.saturating_sub(generated_len);
        let history_len = prompt_len.saturating_add(generated_len);
        if history_len == 0 {
            let mut delta = GenerationDelta::new(id);
            self.finish_request_internal(id, FinishReason::Length, &mut delta);
            return Ok(Some(delta));
        }
        let anchor = req
            .generated_tokens
            .last()
            .copied()
            .or_else(|| req.prompt_tokens.last().copied())
            .unwrap_or(0);
        let start_pos = self.runtimes.get(&id).map(|rt| rt.kv_len).unwrap_or(0);
        let max_seq_len = prompt_len
            .saturating_add(params.max_tokens)
            .saturating_add(self.spec.config().max_draft_tokens)
            .saturating_add(16)
            .max(1);

        let spec_enabled = self.spec.config().enabled;
        let use_stochastic_sparse =
            stochastic_gpu_fast_path(&params)
                && self.backend.supports_stochastic_sparse();
        let use_untruncated_gpu = is_untruncated_softmax(&params)
            && self.backend.supports_untruncated_softmax_verify();
        let max_draft = if spec_enabled && slice.use_spec {
            self.spec
                .config()
                .max_draft_tokens
                .min(slice.row_budget.saturating_sub(1))
        } else {
            0
        };

        let mut from_context_copy = false;
        let mut from_dspark = false;
        let mut draft_tokens: Vec<u32> = Vec::new();
        let mut draft_probs: Vec<Vec<f32>> = Vec::new();
        let mut draft_sparse_q: Option<bf_spec::SparseDraftQ> = None;
        let mut confidences: Vec<f32> = Vec::new();

        if max_draft > 0 && spec_enabled {
            if self.spec.config().use_context_copy {
                let copy_wide_cap = MAX_FUSED_VERIFY_ROWS
                    .saturating_sub(1)
                    .min(remaining_max_tokens)
                    .min(max_seq_len.saturating_sub(history_len + 1));
                let copy_narrow_cap =
                    bf_spec::DEFAULT_NARROW_COPY.min(copy_wide_cap);
                let drafts = match self.runtimes.get(&id) {
                    Some(rt) if copy_wide_cap > 0 => rt
                        .context_proposer
                        .propose_adaptive(&rt.history, copy_narrow_cap, copy_wide_cap),
                    _ => Vec::new(),
                };
                if !drafts.is_empty() {
                    from_context_copy = true;
                    draft_tokens = drafts;
                }
            }
            if !from_context_copy {
                let draft_cap = self.adaptive_dspark_draft_cap(id, max_draft);
                if use_stochastic_sparse {
                    let uniforms: Vec<f32> = {
                        let Some(rt) = self.runtimes.get_mut(&id) else {
                            return Ok(None);
                        };
                        (0..draft_cap).map(|_| rt.rng.next_f32()).collect()
                    };
                    let started = Instant::now();
                    let proposed = self.backend.propose_dspark_stochastic(
                        id,
                        anchor,
                        draft_cap,
                        &params,
                        &uniforms,
                    )?;
                    let elapsed = started.elapsed().as_secs_f64();
                    if let Some(rt) = self.runtimes.get_mut(&id) {
                        rt.draft_secs += elapsed;
                    }
                    if let Some((tokens, sparse_q, confs)) = proposed {
                        let planned = self.finish_sparse_dspark_proposal(
                            max_draft, tokens, sparse_q, confs,
                        );
                        let planned_depth = planned
                            .as_ref()
                            .map_or(0, |(tokens, _, _)| tokens.len());
                        if let Some(rt) = self.runtimes.get_mut(&id) {
                            rt.observe_dspark_depth(planned_depth);
                        }
                        if let Some((tokens, sparse_q, confs)) = planned {
                            draft_tokens = tokens;
                            draft_sparse_q = Some(sparse_q);
                            confidences = confs;
                            from_dspark = true;
                        }
                    }
                } else {
                    let need_probs = params.temperature > 0.0;
                    let started = Instant::now();
                    let proposed = self.backend.propose_dspark_with_mode(
                        id, anchor, draft_cap, need_probs,
                    )?;
                    let elapsed = started.elapsed().as_secs_f64();
                    if let Some(rt) = self.runtimes.get_mut(&id) {
                        rt.draft_secs += elapsed;
                    }
                    if let Some((tokens, probs, confs)) = proposed {
                        let cap = max_draft.min(tokens.len());
                        let mut tokens = tokens;
                        let mut probs = probs;
                        let mut confs = confs;
                        tokens.truncate(cap);
                        probs.truncate(cap);
                        confs.truncate(cap);
                        let mut planned_depth = 0usize;
                        if !tokens.is_empty() {
                            let depth = if confs.is_empty() {
                                tokens.len()
                            } else {
                                self.plan_dspark_depth_with_miss_slope(&confs)
                                    .min(tokens.len())
                            };
                            if depth > 0 {
                                tokens.truncate(depth);
                                probs.truncate(depth);
                                confs.truncate(depth);
                                draft_tokens = tokens;
                                draft_probs = probs;
                                confidences = confs;
                                from_dspark = true;
                                planned_depth = depth;
                            }
                        }
                        if let Some(rt) = self.runtimes.get_mut(&id) {
                            rt.observe_dspark_depth(planned_depth);
                        }
                    }
                }
            }
        }

        if from_dspark
            && draft_tokens.len() == max_draft
            && (params.temperature <= 0.0
                || !params.temperature.is_finite()
                || use_stochastic_sparse)
            && hybrid_copy_enabled()
        {
            let max_extra = hybrid_copy_max_extra(
                history_len,
                draft_tokens.len(),
                remaining_max_tokens,
                max_seq_len,
                1 + draft_tokens.len(),
            );
            if max_extra > 0 {
                let extra = match self.runtimes.get(&id) {
                    Some(rt) => self
                        .spec
                        .extend_dspark_with_context_copy_using(
                            &rt.context_proposer,
                            &rt.history,
                            &draft_tokens,
                            &confidences,
                            max_extra,
                            hybrid_copy_tail_conf_threshold(),
                        ),
                    None => Vec::new(),
                };
                if !extra.is_empty() {
                    append_hybrid_copy_extra(
                        &mut draft_tokens,
                        &mut draft_sparse_q,
                        &extra,
                        use_stochastic_sparse,
                    );
                }
            }
        }

        let tree_path: Option<bf_spec::DraftTree> = if spec_tree_enabled()
            && self.spec.config().use_tree_verify
            && self.backend.supports_tree_verify()
            && use_stochastic_sparse
            && from_dspark
            && !from_context_copy
            && params.temperature > 0.0
            && params.temperature.is_finite()
            && !greedy_fast_path(&params)
            && !draft_tokens.is_empty()
            && let Some(primary_q) = draft_sparse_q.as_ref()
        {
            let mut tree_cfg = bf_spec::FreeSiblingTreeConfig::default();
            let min_alt_prob = spec_tree_min_alt_prob();
            let max_nodes_override = spec_tree_max_nodes_override();
            if let Some(max_nodes) = max_nodes_override {
                tree_cfg.max_tree_nodes = max_nodes;
            }
            if let Some(min_ev) = spec_tree_min_ev_override() {
                tree_cfg.min_expected_sibling_yield = min_ev;
            } else if min_alt_prob > 0.0 {
                tree_cfg.min_expected_sibling_yield =
                    tree_cfg.min_expected_sibling_yield.max(min_alt_prob);
            }
            if min_alt_prob > 0.0 {
                tree_cfg.min_sibling_prob =
                    tree_cfg.min_sibling_prob.max(min_alt_prob);
            }
            let row_budget = self
                .scheduler
                .config()
                .max_batch_rows
                .min(MAX_FUSED_VERIFY_ROWS);
            let alt_prob = q0_second_best_prob(primary_q);
            if max_nodes_override.is_none()
                && min_alt_prob > 0.0
                && alt_prob < SPEC_TREE_MULTI_EXTRA_MIN_ALT_PROB
            {
                tree_cfg.max_tree_nodes =
                    tree_cfg.max_tree_nodes.min(1 + draft_tokens.len() + 1);
            }
            tree_cfg.max_tree_nodes =
                tree_cfg.max_tree_nodes.min(row_budget).min(16).max(1);
            // Decide tree-vs-block purely from `q[0]` (history alone) before
            // observing any sampled draft token. When false, never build a
            // tree so 100% of draws from `q[0]` use coupled block verify.
            if should_enter_tree_verify_for_q0(
                primary_q,
                &tree_cfg,
                min_alt_prob,
            ) {
                if let Some(rt) = self.runtimes.get_mut(&id) {
                    let mut uniform = || rt.rng.next_f64();
                    Some(build_free_sibling_tree_sampled(
                        anchor,
                        &draft_tokens,
                        std::slice::from_ref(primary_q),
                        &tree_cfg,
                        &mut uniform,
                    ))
                } else {
                    return Ok(None);
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut delta = GenerationDelta::new(id);
        let finish_reason: Option<FinishReason>;

        let branching_tree =
            tree_path.as_ref().filter(|tree| !tree.is_linear());
        if !draft_tokens.is_empty()
            && let Some(tree) = branching_tree
        {
            let k = draft_tokens.len();
            let tree_nodes = tree.num_nodes();
            let tree_extra_nodes =
                tree_nodes.saturating_sub(1 + tree.linear_drafts().len());
            let started = Instant::now();
            let (winning_path, bonus_token, tree_partial_rows, tree_is_sparse_exact) =
                if use_untruncated_gpu {
                    let Some(rt) = self.runtimes.get_mut(&id) else {
                        return Ok(None);
                    };
                    let outcome = self.backend.verify_tree_untruncated_softmax(
                        id,
                        tree,
                        start_pos,
                        true,
                        &params,
                        &mut rt.rng,
                    )?;
                    (
                        outcome.winning_path,
                        outcome.bonus_token,
                        outcome.partial_fallback_rows,
                        true,
                    )
                } else {
                    let tree_output = self.backend.forward_tree_verify_sparse(
                        id,
                        tree,
                        start_pos,
                        true,
                        &params,
                    )?;
                    let sparse_refs: Vec<Option<&bf_spec::SparseTargetP>> =
                        match (&tree_output.target_sparse, &tree_output.dense_logits) {
                            (Some(sp), _) => {
                                if sp.len() != tree_nodes {
                                    return Err(EngineError::Backend(format!(
                                        "tree verify sparse target rows {} != tree nodes {tree_nodes}",
                                        sp.len()
                                    )));
                                }
                                vec![Some(sp); tree_nodes]
                            }
                            (None, Some(rows)) => {
                                if rows.len() != tree_nodes {
                                    return Err(EngineError::Backend(format!(
                                        "tree verify dense target rows {} != tree nodes {tree_nodes}",
                                        rows.len()
                                    )));
                                }
                                Vec::new()
                            }
                            (None, None) => {
                                return Err(EngineError::Backend(
                                    "tree verify returned no target distribution"
                                        .to_string(),
                                ));
                            }
                        };
                    let dense_fallback: Vec<Vec<f64>> = tree_output
                        .dense_logits
                        .as_ref()
                        .map(|rows| {
                            rows.iter()
                                .map(|row| {
                                    let probs =
                                        crate::sampling::logits_to_probs(
                                            row, &params, &[],
                                        );
                                    crate::spec_runner::probs_to_f64(&probs)
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let (winning_path, bonus_token) = {
                        let Some(rt) = self.runtimes.get_mut(&id) else {
                            return Ok(None);
                        };
                        let mut uniform = || rt.rng.next_f64();
                        verify_tree_stochastic_sparse(
                            tree,
                            &sparse_refs,
                            |u| dense_fallback.get(u).cloned().unwrap_or_default(),
                            &mut uniform,
                        )
                    };
                    let is_sparse_exact = tree_output.target_sparse.is_some();
                    (
                        winning_path,
                        bonus_token,
                        tree_output.partial_fallback_rows,
                        is_sparse_exact,
                    )
                };
            let elapsed = started.elapsed().as_secs_f64();
            self.observe_decode_misses();
            if let Some(rt) = self.runtimes.get_mut(&id) {
                rt.decode_secs += elapsed;
                rt.verify_secs += elapsed;
                rt.spec_steps += 1;
                if tree_is_sparse_exact {
                    rt.sparse_exact_steps =
                        rt.sparse_exact_steps.saturating_add(1);
                    if tree_partial_rows > 0 {
                        rt.sparse_partial_fallback_steps = rt
                            .sparse_partial_fallback_steps
                            .saturating_add(1);
                    }
                } else {
                    rt.dense_fallback_steps =
                        rt.dense_fallback_steps.saturating_add(1);
                }
            }
            if winning_path.is_empty() || winning_path[0] != 0 {
                return Err(EngineError::Backend(format!(
                    "tree verify returned invalid winning path {winning_path:?}"
                )));
            }
            let mut winning_tokens = Vec::with_capacity(winning_path.len());
            for &node in &winning_path {
                let Some(&token) = tree.tokens.get(node) else {
                    return Err(EngineError::Backend(format!(
                        "winning path node {node} out of range for {tree_nodes} tree nodes"
                    )));
                };
                winning_tokens.push(token);
            }
            let accepted = winning_path.len().saturating_sub(1);
            let commit_started = Instant::now();
            self.backend.commit_tree_winning_path(
                id,
                &winning_path,
                &winning_tokens,
                start_pos,
            )?;
            let commit_elapsed = commit_started.elapsed().as_secs_f64();
            let new_len = start_pos + winning_path.len();
            debug_assert_eq!(new_len, history_len + accepted);
            let rescued = !winning_path_is_contiguous_prefix(&winning_path);
            if let Some(rt) = self.runtimes.get_mut(&id) {
                rt.rollback_secs += commit_elapsed;
                rt.kv_len = new_len;
                rt.record_spec_round(k, accepted, false, true);
                rt.record_tree_cycle(tree_extra_nodes as u64, rescued);
                rt.context_proposer.tick_non_copy_cycle();
            }
            self.spec
                .record_round(k, accepted, &confidences, false, true);
            self.spec
                .note_tree_cycle(tree_extra_nodes as u64, rescued);
            if from_dspark {
                self.spec.observe_dspark_round(k, accepted);
            }
            self.spec.record_latency(
                tree_nodes,
                elapsed.max(1e-6) * 1000.0,
            );
            let mut emitted = Vec::with_capacity(winning_tokens.len());
            emitted.extend_from_slice(&winning_tokens[1..]);
            emitted.push(bonus_token);
            finish_reason = self.append_tokens(id, &emitted, &mut delta);
            if let Some(reason) = finish_reason {
                self.finish_request_internal(id, reason, &mut delta);
            }
            return Ok(if delta.is_empty() {
                None
            } else {
                Some(delta)
            });
        }

        let linear_tree =
            tree_path.as_ref().filter(|tree| tree.is_linear());
        if !draft_tokens.is_empty() {
            let k = draft_tokens.len();
            let mut forward_tokens = Vec::with_capacity(k + 1);
            forward_tokens.push(anchor);
            forward_tokens.extend_from_slice(&draft_tokens);
            let use_greedy =
                greedy_fast_path(&params) && self.backend.supports_greedy_tokens();
            let started = Instant::now();
            let mut partial_sparse_rows = 0usize;
            let target = if use_greedy {
                let tokens = self.backend.forward_tokens_greedy(
                    id,
                    &forward_tokens,
                    start_pos,
                    true,
                )?;
                SingleVerifyTarget::Greedy(tokens)
            } else if use_untruncated_gpu {
                if let Some(tree) = linear_tree {
                    let Some(rt) = self.runtimes.get_mut(&id) else {
                        return Ok(None);
                    };
                    let outcome = self
                        .backend
                        .verify_linear_tree_untruncated_softmax(
                            id,
                            &forward_tokens,
                            tree,
                            start_pos,
                            true,
                            &params,
                            &mut rt.rng,
                        )?;
                    partial_sparse_rows = outcome.partial_fallback_rows;
                    SingleVerifyTarget::UntruncatedTree(outcome)
                } else {
                    let (uniforms, bonus_uniform) = {
                        let Some(rt) = self.runtimes.get_mut(&id) else {
                            return Ok(None);
                        };
                        let mut uniforms = Vec::with_capacity(k);
                        for _ in 0..k {
                            uniforms.push(rt.rng.next_f64());
                        }
                        (uniforms, rt.rng.next_f64())
                    };
                    let outcome = self
                        .backend
                        .verify_block_untruncated_softmax(
                            id,
                            &forward_tokens,
                            &draft_tokens,
                            draft_sparse_q.as_ref(),
                            start_pos,
                            true,
                            &params,
                            &uniforms,
                            bonus_uniform,
                        )?;
                    partial_sparse_rows = outcome.partial_fallback_rows;
                    SingleVerifyTarget::UntruncatedBlock(outcome)
                }
            } else if use_stochastic_sparse {
                let output = self.backend.forward_tokens_stochastic_sparse(
                    id,
                    &forward_tokens,
                    start_pos,
                    true,
                    &params,
                )?;
                partial_sparse_rows = self
                    .backend
                    .last_stochastic_partial_fallback_rows()
                    .first()
                    .copied()
                    .unwrap_or(0);
                match output {
                    StochasticVerifyOutput::Sparse(target_p) => {
                        SingleVerifyTarget::Sparse(target_p)
                    }
                    StochasticVerifyOutput::Dense(rows) => {
                        SingleVerifyTarget::Dense(rows)
                    }
                }
            } else {
                let logits = self.backend.forward_logits(
                    id,
                    &forward_tokens,
                    start_pos,
                    true,
                )?;
                SingleVerifyTarget::Dense(logits)
            };
            self.observe_decode_misses();
            let elapsed = started.elapsed().as_secs_f64();
            if let Some(rt) = self.runtimes.get_mut(&id) {
                rt.decode_secs += elapsed;
                rt.verify_secs += elapsed;
                rt.spec_steps += 1;
                rt.kv_len = start_pos + forward_tokens.len();
                match &target {
                    SingleVerifyTarget::Sparse(_)
                    | SingleVerifyTarget::UntruncatedBlock(_)
                    | SingleVerifyTarget::UntruncatedTree(_) => {
                        rt.sparse_exact_steps =
                            rt.sparse_exact_steps.saturating_add(1);
                        if partial_sparse_rows > 0 {
                            rt.sparse_partial_fallback_steps = rt
                                .sparse_partial_fallback_steps
                                .saturating_add(1);
                        }
                    }
                    SingleVerifyTarget::Dense(_) if use_stochastic_sparse => {
                        rt.dense_fallback_steps =
                            rt.dense_fallback_steps.saturating_add(1);
                    }
                    _ => {}
                }
            }
            let result = match &target {
                SingleVerifyTarget::Greedy(target_tokens) => {
                    if !self.runtimes.contains_key(&id) {
                        return Ok(None);
                    }
                    self.verify_linear_greedy_tokens(
                        &draft_tokens,
                        target_tokens,
                        &confidences,
                        from_context_copy,
                        from_dspark,
                    )
                }
                SingleVerifyTarget::Sparse(target_p) => {
                    let Some(rt) = self.runtimes.get_mut(&id) else {
                        return Ok(None);
                    };
                    if let Some(tree) = linear_tree {
                        self.spec.verify_linear_tree_sparse_full(
                            &draft_tokens,
                            tree,
                            target_p,
                            &mut rt.rng,
                            &confidences,
                            from_context_copy,
                            from_dspark,
                        )
                    } else {
                        self.spec.verify_linear_sparse_full(
                            &draft_tokens,
                            draft_sparse_q.as_ref(),
                            target_p,
                            &mut rt.rng,
                            &confidences,
                            from_context_copy,
                            from_dspark,
                        )
                    }
                }
                SingleVerifyTarget::UntruncatedBlock(outcome) => {
                    self.spec.verify_linear_decided(
                        &draft_tokens,
                        outcome.accepted,
                        outcome.bonus_token,
                        &confidences,
                        from_context_copy,
                        from_dspark,
                    )
                }
                SingleVerifyTarget::UntruncatedTree(outcome) => {
                    let Some(tree) = linear_tree else {
                        return Err(EngineError::Backend(
                            "untruncated tree outcome without linear tree"
                                .to_string(),
                        ));
                    };
                    self.spec.verify_linear_tree_decided(
                        &draft_tokens,
                        tree,
                        &outcome.winning_path,
                        outcome.bonus_token,
                        &confidences,
                        from_context_copy,
                        from_dspark,
                    )
                }
                SingleVerifyTarget::Dense(target_logits) => {
                    if use_stochastic_sparse {
                        if let Some(tree) = linear_tree {
                            let Some(rt) = self.runtimes.get_mut(&id) else {
                                return Ok(None);
                            };
                            self.spec.verify_linear_tree_dense_full(
                                &rt.history,
                                &draft_tokens,
                                tree,
                                target_logits,
                                &params,
                                &mut rt.rng,
                                &confidences,
                                from_context_copy,
                                from_dspark,
                            )
                        } else {
                            let vocab =
                                target_logits.first().map(Vec::len).unwrap_or(0);
                            let dense_q = expand_sparse_draft_q_to_dense(
                                &draft_tokens,
                                draft_sparse_q.as_ref(),
                                vocab,
                            );
                            let Some(rt) = self.runtimes.get_mut(&id) else {
                                return Ok(None);
                            };
                            self.spec.verify_linear_full(
                                &rt.history,
                                &draft_tokens,
                                Some(&dense_q),
                                target_logits,
                                &params,
                                &mut rt.rng,
                                &confidences,
                                from_context_copy,
                                from_dspark,
                            )
                        }
                    } else {
                        let draft_probs_arg = if !draft_probs.is_empty()
                            && draft_probs.len() >= k
                        {
                            Some(draft_probs.as_slice())
                        } else {
                            None
                        };
                        let Some(rt) = self.runtimes.get_mut(&id) else {
                            return Ok(None);
                        };
                        self.spec.verify_linear_full(
                            &rt.history,
                            &draft_tokens,
                            draft_probs_arg,
                            target_logits,
                            &params,
                            &mut rt.rng,
                            &confidences,
                            from_context_copy,
                            from_dspark,
                        )
                    }
                }
            };
            if from_dspark {
                self.spec
                    .observe_dspark_round(result.drafted, result.accepted);
            }
            if let Some(rt) = self.runtimes.get_mut(&id) {
                rt.record_spec_round(
                    result.drafted,
                    result.accepted,
                    from_context_copy,
                    from_dspark,
                );
                if from_context_copy {
                    rt.context_proposer
                        .observe_copy_round(result.drafted, result.accepted);
                } else {
                    rt.context_proposer.tick_non_copy_cycle();
                }
            }
            let new_len = history_len + result.accepted;
            let current_len = start_pos + forward_tokens.len();
            if new_len < current_len {
                let started = Instant::now();
                self.backend.rollback_kv_cache(id, new_len)?;
                let elapsed = started.elapsed().as_secs_f64();
                if let Some(rt) = self.runtimes.get_mut(&id) {
                    rt.rollback_secs += elapsed;
                }
            }
            if let Some(rt) = self.runtimes.get_mut(&id) {
                rt.kv_len = new_len;
            }
            self.spec.record_latency(
                forward_tokens.len(),
                elapsed.max(1e-6) * 1000.0,
            );
            let emitted = result.emitted_tokens();
            finish_reason = self.append_tokens(id, &emitted, &mut delta);
        } else {
            let use_greedy =
                greedy_fast_path(&params) && self.backend.supports_greedy_tokens();
            let started = Instant::now();
            let target = if use_greedy {
                let tokens = self.backend.forward_tokens_greedy(
                    id,
                    &[anchor],
                    start_pos,
                    spec_enabled,
                )?;
                SingleVerifyTarget::Greedy(tokens)
            } else if use_untruncated_gpu {
                let bonus_uniform = {
                    let Some(rt) = self.runtimes.get_mut(&id) else {
                        return Ok(None);
                    };
                    rt.rng.next_f64()
                };
                let outcome = self
                    .backend
                    .verify_block_untruncated_softmax(
                        id,
                        &[anchor],
                        &[],
                        None,
                        start_pos,
                        spec_enabled,
                        &params,
                        &[],
                        bonus_uniform,
                    )?;
                SingleVerifyTarget::UntruncatedBlock(outcome)
            } else if use_stochastic_sparse {
                match self.backend.forward_tokens_stochastic_sparse(
                    id,
                    &[anchor],
                    start_pos,
                    spec_enabled,
                    &params,
                )? {
                    StochasticVerifyOutput::Sparse(target_p) => {
                        SingleVerifyTarget::Sparse(target_p)
                    }
                    StochasticVerifyOutput::Dense(rows) => {
                        SingleVerifyTarget::Dense(rows)
                    }
                }
            } else {
                let logits = self.backend.forward_logits(
                    id,
                    &[anchor],
                    start_pos,
                    spec_enabled,
                )?;
                SingleVerifyTarget::Dense(logits)
            };
            self.observe_decode_misses();
            let elapsed = started.elapsed().as_secs_f64();
            if let Some(rt) = self.runtimes.get_mut(&id) {
                rt.decode_secs += elapsed;
                rt.verify_secs += elapsed;
                rt.kv_len = start_pos + 1;
                rt.context_proposer.tick_non_copy_cycle();
            }
            let token = match &target {
                SingleVerifyTarget::Greedy(tokens) => {
                    tokens.first().copied().unwrap_or(0)
                }
                SingleVerifyTarget::Sparse(target_p) => {
                    let Some(rt) = self.runtimes.get_mut(&id) else {
                        return Ok(None);
                    };
                    let ids = target_p
                        .ids
                        .first()
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let probs = target_p
                        .probs
                        .first()
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    bf_spec::sample_sparse_categorical(
                        ids,
                        probs,
                        rt.rng.next_f64(),
                    )
                }
                SingleVerifyTarget::Dense(logits) => {
                    let row = logits
                        .first()
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let Some(rt) = self.runtimes.get_mut(&id) else {
                        return Ok(None);
                    };
                    sample_next_token(row, &params, &rt.history, &mut rt.rng)
                }
                SingleVerifyTarget::UntruncatedBlock(outcome) => {
                    outcome.bonus_token
                }
                SingleVerifyTarget::UntruncatedTree(outcome) => {
                    outcome.bonus_token
                }
            };
            finish_reason = self.append_tokens(id, &[token], &mut delta);
        }

        if let Some(reason) = finish_reason {
            self.finish_request_internal(id, reason, &mut delta);
        }
        if delta.is_empty() {
            Ok(None)
        } else {
            Ok(Some(delta))
        }
    }

    fn run_decode_batch(
        &mut self,
        slices: &[DecodeSlice],
    ) -> Result<Vec<GenerationDelta>> {
        let mut deltas = Vec::new();
        let mut items: Vec<BatchDecodeItem> = Vec::with_capacity(slices.len());
        for &slice in slices {
            let id = slice.request_id;
            self.ensure_runtime(id);
            let Some(req) = self.scheduler.request(id) else {
                continue;
            };
            let prompt_len = req.prompt_tokens.len();
            let params = req.params.clone();
            let generated_empty = req.generated_tokens.is_empty();
            let history_len =
                prompt_len.saturating_add(req.generated_tokens.len());
            let anchor = req
                .generated_tokens
                .last()
                .copied()
                .or_else(|| req.prompt_tokens.last().copied())
                .unwrap_or(0);
            let kv_ready = self
                .runtimes
                .get(&id)
                .map(|rt| rt.kv_created && rt.kv_len >= prompt_len)
                .unwrap_or(false);
            if !kv_ready || (generated_empty && prompt_len > 0) {
                let rt_len =
                    self.runtimes.get(&id).map(|rt| rt.kv_len).unwrap_or(0);
                let prefill = PrefillSlice {
                    request_id: id,
                    token_offset: rt_len,
                    tokens_len: prompt_len.saturating_sub(rt_len),
                };
                if let Some(delta) = self.run_prefill_slice(id, prefill)? {
                    deltas.push(delta);
                }
                continue;
            }
            if history_len == 0 {
                let mut delta = GenerationDelta::new(id);
                self.finish_request_internal(id, FinishReason::Length, &mut delta);
                deltas.push(delta);
                continue;
            }
            let start_pos =
                self.runtimes.get(&id).map(|rt| rt.kv_len).unwrap_or(0);
            items.push(BatchDecodeItem {
                id,
                anchor,
                start_pos,
                params,
            });
        }
        if items.is_empty() {
            return Ok(deltas);
        }
        self.backend.release_prefill_staging();
        let requests: Vec<(RequestId, u32, usize)> = items
            .iter()
            .map(|item| (item.id, item.anchor, item.start_pos))
            .collect();
        let all_greedy = items.iter().all(|item| greedy_fast_path(&item.params))
            && self.backend.supports_greedy_tokens();
        let all_untruncated_gpu = !all_greedy
            && self.backend.supports_untruncated_softmax_verify()
            && items
                .iter()
                .all(|item| is_untruncated_softmax(&item.params));
        let started = Instant::now();
        let (logits_batch, greedy_batch, untruncated_batch) = if all_greedy {
            let greedy =
                self.backend.forward_logits_batch_greedy(&requests)?;
            (vec![Vec::new(); items.len()], Some(greedy), None)
        } else if all_untruncated_gpu {
            let mut decode_requests =
                Vec::with_capacity(items.len());
            for item in &items {
                let uniform = self
                    .runtimes
                    .get_mut(&item.id)
                    .map(|rt| rt.rng.next_f64())
                    .unwrap_or(0.0);
                decode_requests.push(UntruncatedDecodeRequest {
                    request_id: item.id,
                    token: item.anchor,
                    start_pos: item.start_pos,
                    temperature: item.params.temperature,
                    uniform,
                });
            }
            let tokens = self
                .backend
                .sample_batch_untruncated_softmax(&decode_requests)?;
            (vec![Vec::new(); items.len()], None, Some(tokens))
        } else {
            let logits = self.backend.forward_logits_batch(&requests)?;
            (logits, None, None)
        };
        let elapsed = started.elapsed().as_secs_f64();
        self.observe_decode_misses();
        if all_greedy {
            let tokens = greedy_batch.as_deref().unwrap_or(&[]);
            if tokens.len() < items.len() {
                return Err(EngineError::Generation(format!(
                    "batched greedy forward returned {} tokens for {} requests",
                    tokens.len(),
                    items.len()
                )));
            }
        } else if all_untruncated_gpu {
            if untruncated_batch.as_ref().map_or(0, Vec::len)
                < items.len()
            {
                return Err(EngineError::Generation(format!(
                    "batched untruncated sampling returned {} tokens for {} requests",
                    untruncated_batch.as_ref().map_or(0, Vec::len),
                    items.len()
                )));
            }
        } else if logits_batch.len() < items.len() {
            return Err(EngineError::Generation(format!(
                "batched forward returned {} rows for {} requests",
                logits_batch.len(),
                items.len()
            )));
        }
        let mut greedy_tokens = greedy_batch.unwrap_or_default().into_iter();
        let mut untruncated_tokens =
            untruncated_batch.unwrap_or_default().into_iter();
        for (item, logits) in items.into_iter().zip(logits_batch.into_iter()) {
            let BatchDecodeItem {
                id,
                start_pos,
                params,
                ..
            } = item;
            if let Some(rt) = self.runtimes.get_mut(&id) {
                rt.decode_secs += elapsed;
                rt.verify_secs += elapsed;
                rt.kv_len = start_pos + 1;
                rt.context_proposer.tick_non_copy_cycle();
            }
            let token = if all_greedy {
                greedy_tokens.next().unwrap_or(0)
            } else if all_untruncated_gpu {
                untruncated_tokens.next().unwrap_or(0)
            } else {
                let row = logits.as_slice();
                let Some(rt) = self.runtimes.get_mut(&id) else {
                    continue;
                };
                sample_next_token(row, &params, &rt.history, &mut rt.rng)
            };
            let mut delta = GenerationDelta::new(id);
            let finish_reason = self.append_tokens(id, &[token], &mut delta);
            if let Some(reason) = finish_reason {
                self.finish_request_internal(id, reason, &mut delta);
            }
            if !delta.is_empty() {
                deltas.push(delta);
            }
        }
        Ok(deltas)
    }

    fn run_decode_spec_batch(
        &mut self,
        slices: &[DecodeSlice],
    ) -> Result<Vec<GenerationDelta>> {
        let mut deltas = Vec::new();
        let mut items: Vec<SpecDecodeItem> = Vec::with_capacity(slices.len());
        for &slice in slices {
            let id = slice.request_id;
            self.ensure_runtime(id);
            let Some(req) = self.scheduler.request(id) else {
                continue;
            };
            let prompt_len = req.prompt_tokens.len();
            let params = req.params.clone();
            let generated_empty = req.generated_tokens.is_empty();
            let generated_len = req.generated_tokens.len();
            let remaining_max_tokens =
                params.max_tokens.saturating_sub(generated_len);
            let max_seq_len = prompt_len
                .saturating_add(params.max_tokens)
                .saturating_add(self.spec.config().max_draft_tokens)
                .saturating_add(16)
                .max(1);
            let history_len = prompt_len.saturating_add(generated_len);
            let anchor = req
                .generated_tokens
                .last()
                .copied()
                .or_else(|| req.prompt_tokens.last().copied())
                .unwrap_or(0);
            let kv_ready = self
                .runtimes
                .get(&id)
                .map(|rt| rt.kv_created && rt.kv_len >= prompt_len)
                .unwrap_or(false);
            if !kv_ready || (generated_empty && prompt_len > 0) {
                let rt_len =
                    self.runtimes.get(&id).map(|rt| rt.kv_len).unwrap_or(0);
                let prefill = PrefillSlice {
                    request_id: id,
                    token_offset: rt_len,
                    tokens_len: prompt_len.saturating_sub(rt_len),
                };
                if let Some(delta) = self.run_prefill_slice(id, prefill)? {
                    deltas.push(delta);
                }
                continue;
            }
            if history_len == 0 {
                let mut delta = GenerationDelta::new(id);
                self.finish_request_internal(id, FinishReason::Length, &mut delta);
                deltas.push(delta);
                continue;
            }
            let start_pos =
                self.runtimes.get(&id).map(|rt| rt.kv_len).unwrap_or(0);
            let max_draft = if self.spec.config().enabled && slice.use_spec {
                self.spec
                    .config()
                    .max_draft_tokens
                    .min(slice.row_budget.saturating_sub(1))
            } else {
                0
            };
            items.push(SpecDecodeItem {
                id,
                anchor,
                start_pos,
                history_len,
                params,
                max_draft,
                remaining_max_tokens,
                max_seq_len,
                draft_tokens: Vec::new(),
                draft_probs: Vec::new(),
                draft_sparse_q: None,
                confidences: Vec::new(),
                from_context_copy: false,
                from_dspark: false,
            });
        }
        if items.is_empty() {
            return Ok(deltas);
        }
        self.backend.release_prefill_staging();

        // Budget total verify rows across all requests (anchor + drafts <= 32).
        // DeepSeekV41Runner splits wider cohorts into <= 16-row fused chunks
        // to respect the model's ragged-batch row cap.
        const MAX_SPEC_BATCH_ROWS: usize = bf_spec::MAX_BATCH;
        let n_items = items.len();
        let spec_enabled = self.spec.config().enabled;
        let mut rows_used = 0usize;
        let mut dspark_reqs: Vec<(RequestId, u32, usize, bool)> =
            Vec::with_capacity(n_items);
        let mut dspark_targets: Vec<(usize, usize)> =
            Vec::with_capacity(n_items);
        let mut dspark_stochastic_reqs: Vec<(
            RequestId,
            u32,
            usize,
            SamplingParams,
            Vec<f32>,
        )> = Vec::with_capacity(n_items);
        let mut dspark_stochastic_targets: Vec<(usize, usize)> =
            Vec::with_capacity(n_items);
        for idx in 0..n_items {
            let remaining_after = n_items - idx - 1;
            let remaining_budget = MAX_SPEC_BATCH_ROWS
                .saturating_sub(rows_used + remaining_after + 1);
            let cap = items[idx].max_draft.min(remaining_budget);
            if cap > 0 && spec_enabled {
                let id = items[idx].id;
                if self.spec.config().use_context_copy {
                    let copy_wide_cap = MAX_FUSED_VERIFY_ROWS
                        .saturating_sub(1)
                        .min(remaining_budget)
                        .min(items[idx].remaining_max_tokens)
                        .min(items[idx].max_seq_len.saturating_sub(
                            items[idx].history_len.saturating_add(1),
                        ));
                    let copy_narrow_cap =
                        bf_spec::DEFAULT_NARROW_COPY.min(copy_wide_cap);
                    let drafts = match self.runtimes.get(&id) {
                        Some(rt) if copy_wide_cap > 0 => rt
                            .context_proposer
                            .propose_adaptive(
                                &rt.history,
                                copy_narrow_cap,
                                copy_wide_cap,
                            ),
                        None => Vec::new(),
                        _ => Vec::new(),
                    };
                    if !drafts.is_empty() {
                        items[idx].from_context_copy = true;
                        items[idx].draft_tokens = drafts;
                    }
                }
                if !items[idx].from_context_copy {
                    let draft_cap = self.adaptive_dspark_draft_cap(id, cap);
                    if draft_cap > 0 {
                        let item_stochastic_sparse =
                            stochastic_gpu_fast_path(&items[idx].params)
                                && self.backend.supports_stochastic_sparse();
                        if item_stochastic_sparse {
                            let uniforms: Vec<f32> = match self.runtimes.get_mut(&id)
                            {
                                Some(rt) => (0..draft_cap)
                                    .map(|_| rt.rng.next_f32())
                                    .collect(),
                                None => Vec::new(),
                            };
                            dspark_stochastic_reqs.push((
                                id,
                                items[idx].anchor,
                                draft_cap,
                                items[idx].params.clone(),
                                uniforms,
                            ));
                            dspark_stochastic_targets.push((idx, cap));
                        } else {
                            let need_probs =
                                items[idx].params.temperature > 0.0;
                            dspark_reqs.push((
                                id,
                                items[idx].anchor,
                                draft_cap,
                                need_probs,
                            ));
                            dspark_targets.push((idx, cap));
                        }
                        rows_used += 1 + draft_cap;
                        continue;
                    }
                }
            }
            rows_used += 1 + items[idx].draft_tokens.len();
        }

        if !dspark_reqs.is_empty() {
            let started = Instant::now();
            let results = if dspark_reqs.len() >= 2 {
                self.backend.propose_dspark_batch(&dspark_reqs)?
            } else {
                let (id, anchor, max_drafts, need_probs) = dspark_reqs[0];
                vec![self.backend.propose_dspark_with_mode(
                    id,
                    anchor,
                    max_drafts,
                    need_probs,
                )?]
            };
            let elapsed = started.elapsed().as_secs_f64();
            if results.len() < dspark_reqs.len() {
                return Err(EngineError::Generation(format!(
                    "batched DSpark proposal returned {} results for {} requests",
                    results.len(),
                    dspark_reqs.len()
                )));
            }
            for (&(idx, cap), proposed) in
                dspark_targets.iter().zip(results.into_iter())
            {
                let id = items[idx].id;
                if let Some(rt) = self.runtimes.get_mut(&id) {
                    rt.draft_secs += elapsed;
                }
                if let Some((tokens, probs, confs)) = proposed {
                    let cap2 = cap.min(tokens.len());
                    let mut tokens = tokens;
                    let mut probs = probs;
                    let mut confs = confs;
                    tokens.truncate(cap2);
                    probs.truncate(cap2);
                    confs.truncate(cap2);
                    let mut planned_depth = 0usize;
                    if !tokens.is_empty() {
                        let depth = if confs.is_empty() {
                            tokens.len()
                        } else {
                            self.plan_dspark_depth_with_miss_slope(&confs)
                                .min(tokens.len())
                        };
                        if depth > 0 {
                            tokens.truncate(depth);
                            probs.truncate(depth);
                            confs.truncate(depth);
                            items[idx].draft_tokens = tokens;
                            items[idx].draft_probs = probs;
                            items[idx].confidences = confs;
                            items[idx].from_dspark = true;
                            planned_depth = depth;
                        }
                    }
                    if let Some(rt) = self.runtimes.get_mut(&id) {
                        rt.observe_dspark_depth(planned_depth);
                    }
                }
            }
        }

        if !dspark_stochastic_reqs.is_empty() {
            let started = Instant::now();
            let results = if dspark_stochastic_reqs.len() >= 2 {
                self.backend
                    .propose_dspark_stochastic_batch(&dspark_stochastic_reqs)?
            } else {
                let (id, anchor, max_drafts, params, uniforms) =
                    &dspark_stochastic_reqs[0];
                vec![self.backend.propose_dspark_stochastic(
                    *id,
                    *anchor,
                    *max_drafts,
                    params,
                    uniforms,
                )?]
            };
            let elapsed = started.elapsed().as_secs_f64();
            if results.len() < dspark_stochastic_reqs.len() {
                return Err(EngineError::Generation(format!(
                    "batched stochastic DSpark proposal returned {} results for {} requests",
                    results.len(),
                    dspark_stochastic_reqs.len()
                )));
            }
            for (&(idx, cap), proposed) in
                dspark_stochastic_targets.iter().zip(results.into_iter())
            {
                let id = items[idx].id;
                if let Some(rt) = self.runtimes.get_mut(&id) {
                    rt.draft_secs += elapsed;
                }
                if let Some((tokens, sparse_q, confs)) = proposed {
                    let planned = self.finish_sparse_dspark_proposal(
                        cap, tokens, sparse_q, confs,
                    );
                    let planned_depth = planned
                        .as_ref()
                        .map_or(0, |(tokens, _, _)| tokens.len());
                    if let Some(rt) = self.runtimes.get_mut(&id) {
                        rt.observe_dspark_depth(planned_depth);
                    }
                    if let Some((tokens, sparse_q, confs)) = planned {
                        items[idx].draft_tokens = tokens;
                        items[idx].draft_sparse_q = Some(sparse_q);
                        items[idx].confidences = confs;
                        items[idx].from_dspark = true;
                    }
                }
            }
        }

        if hybrid_copy_enabled() {
            let mut hybrid_rows: usize = items
                .iter()
                .map(|item| 1 + item.draft_tokens.len())
                .sum();
            for item in items.iter_mut() {
                let item_stochastic_sparse =
                    stochastic_gpu_fast_path(&item.params)
                        && self.backend.supports_stochastic_sparse();
                if !item.from_dspark
                    || item.draft_tokens.len() != item.max_draft
                    || !(item.params.temperature <= 0.0
                        || !item.params.temperature.is_finite()
                        || item_stochastic_sparse)
                {
                    continue;
                }
                let max_extra = hybrid_copy_max_extra(
                    item.history_len,
                    item.draft_tokens.len(),
                    item.remaining_max_tokens,
                    item.max_seq_len,
                    hybrid_rows,
                );
                if max_extra == 0 {
                    continue;
                }
                let extra = match self.runtimes.get(&item.id) {
                    Some(rt) => self
                        .spec
                        .extend_dspark_with_context_copy_using(
                            &rt.context_proposer,
                            &rt.history,
                            &item.draft_tokens,
                            &item.confidences,
                            max_extra,
                            hybrid_copy_tail_conf_threshold(),
                        ),
                    None => Vec::new(),
                };
                if !extra.is_empty() {
                    let mut sparse_q = item.draft_sparse_q.take();
                    append_hybrid_copy_extra(
                        &mut item.draft_tokens,
                        &mut sparse_q,
                        &extra,
                        item_stochastic_sparse,
                    );
                    item.draft_sparse_q = sparse_q;
                    hybrid_rows += extra.len();
                }
            }
        }

        let all_greedy = items.iter().all(|item| greedy_fast_path(&item.params))
            && self.backend.supports_greedy_tokens();
        let all_stochastic_sparse = !all_greedy
            && self.backend.supports_stochastic_sparse()
            && items
                .iter()
                .all(|item| stochastic_gpu_fast_path(&item.params));
        let all_untruncated_gpu = all_stochastic_sparse
            && self.backend.supports_untruncated_softmax_verify()
            && items
                .iter()
                .all(|item| is_untruncated_softmax(&item.params));
        let mut verify_requests: Vec<(RequestId, Vec<u32>, usize)> =
            Vec::with_capacity(items.len());
        let mut stochastic_verify_requests: Vec<(
            RequestId,
            Vec<u32>,
            usize,
            bool,
            SamplingParams,
        )> = Vec::with_capacity(items.len());
        let mut untruncated_batch_requests: Vec<UntruncatedSoftmaxBatchItem> =
            Vec::with_capacity(items.len());
        for item in &items {
            let mut forward_tokens =
                Vec::with_capacity(item.draft_tokens.len() + 1);
            forward_tokens.push(item.anchor);
            forward_tokens.extend_from_slice(&item.draft_tokens);
            if all_untruncated_gpu {
                let k = item.draft_tokens.len();
                let (uniforms, bonus_uniform) = {
                    let Some(rt) = self.runtimes.get_mut(&item.id) else {
                        return Ok(deltas);
                    };
                    let mut uniforms = Vec::with_capacity(k);
                    for _ in 0..k {
                        uniforms.push(rt.rng.next_f64());
                    }
                    (uniforms, rt.rng.next_f64())
                };
                untruncated_batch_requests.push(UntruncatedSoftmaxBatchItem {
                    request_id: item.id,
                    forward_tokens,
                    draft_tokens: item.draft_tokens.clone(),
                    draft_q: item.draft_sparse_q.clone(),
                    start_pos: item.start_pos,
                    capture_dspark: true,
                    params: item.params.clone(),
                    uniforms,
                    bonus_uniform,
                });
            } else if all_stochastic_sparse {
                stochastic_verify_requests.push((
                    item.id,
                    forward_tokens,
                    item.start_pos,
                    true,
                    item.params.clone(),
                ));
            } else {
                verify_requests.push((item.id, forward_tokens, item.start_pos));
            }
        }
        let started = Instant::now();
        let (
            untruncated_verify_outputs,
            stochastic_verify_outputs,
            partial_sparse_rows,
        ) = if all_untruncated_gpu {
            let outputs = self
                .backend
                .verify_batch_untruncated_softmax(
                    &untruncated_batch_requests,
                )?;
            let partials = outputs
                .iter()
                .map(|outcome| outcome.partial_fallback_rows)
                .collect();
            (Some(outputs), None, partials)
        } else if all_stochastic_sparse {
                let outputs = self
                    .backend
                    .forward_verify_batch_stochastic_sparse(
                        &stochastic_verify_requests,
                    )?;
                let partials = self
                    .backend
                    .last_stochastic_partial_fallback_rows()
                    .to_vec();
                (None, Some(outputs), partials)
            } else {
                (None, None, Vec::new())
            };
        let greedy_batch = if all_greedy {
            Some(self.backend.forward_verify_batch_greedy(&verify_requests)?)
        } else {
            None
        };
        let logits_batch = if all_greedy || all_stochastic_sparse {
            Vec::new()
        } else {
            self.backend.forward_verify_batch(&verify_requests)?
        };
        let elapsed = started.elapsed().as_secs_f64();
        self.observe_decode_misses();
        if all_untruncated_gpu {
            if untruncated_verify_outputs.as_ref().map_or(0, Vec::len)
                < items.len()
            {
                return Err(EngineError::Generation(format!(
                    "batched untruncated verify returned {} results for {} requests",
                    untruncated_verify_outputs.as_ref().map_or(0, Vec::len),
                    items.len()
                )));
            }
        } else if all_stochastic_sparse {
            if stochastic_verify_outputs.as_ref().map_or(0, Vec::len)
                < items.len()
            {
                return Err(EngineError::Generation(format!(
                    "batched stochastic verify returned {} results for {} requests",
                    stochastic_verify_outputs.as_ref().map_or(0, Vec::len),
                    items.len()
                )));
            }
        } else if all_greedy {
            if greedy_batch.as_ref().map_or(0, Vec::len) < items.len() {
                return Err(EngineError::Generation(format!(
                    "batched greedy verify returned {} results for {} requests",
                    greedy_batch.as_ref().map_or(0, Vec::len),
                    items.len()
                )));
            }
        } else if logits_batch.len() < items.len() {
            return Err(EngineError::Generation(format!(
                "batched verify returned {} results for {} requests",
                logits_batch.len(),
                items.len()
            )));
        }
        let mut greedy_iter = greedy_batch.unwrap_or_default().into_iter();
        let mut logits_iter = logits_batch.into_iter();
        let mut untruncated_iter =
            untruncated_verify_outputs.unwrap_or_default().into_iter();
        let mut stochastic_iter =
            stochastic_verify_outputs.unwrap_or_default().into_iter();
        for (item_idx, item) in items.into_iter().enumerate() {
            let target_tokens = if all_greedy {
                greedy_iter.next().unwrap_or_default()
            } else {
                Vec::new()
            };
            let target_logits = if all_greedy || all_stochastic_sparse {
                Vec::new()
            } else {
                logits_iter.next().unwrap_or_default()
            };
            let stochastic_target = if all_stochastic_sparse {
                stochastic_iter.next()
            } else {
                None
            };
            let untruncated_outcome = if all_untruncated_gpu {
                untruncated_iter.next()
            } else {
                None
            };
            let partial_rows =
                partial_sparse_rows.get(item_idx).copied().unwrap_or(0);
            let SpecDecodeItem {
                id,
                start_pos,
                history_len,
                params,
                draft_tokens,
                draft_probs,
                draft_sparse_q,
                confidences,
                from_context_copy,
                from_dspark,
                ..
            } = item;
            let mut delta = GenerationDelta::new(id);
            let finish_reason: Option<FinishReason>;
            if !draft_tokens.is_empty() {
                let k = draft_tokens.len();
                let forward_len = k + 1;
                if let Some(rt) = self.runtimes.get_mut(&id) {
                    rt.decode_secs += elapsed;
                    rt.verify_secs += elapsed;
                    rt.spec_steps += 1;
                    rt.kv_len = start_pos + forward_len;
                    if all_untruncated_gpu {
                        rt.sparse_exact_steps =
                            rt.sparse_exact_steps.saturating_add(1);
                        if partial_rows > 0 {
                            rt.sparse_partial_fallback_steps = rt
                                .sparse_partial_fallback_steps
                                .saturating_add(1);
                        }
                    } else if all_stochastic_sparse {
                        match &stochastic_target {
                            Some(StochasticVerifyOutput::Sparse(_)) => {
                                rt.sparse_exact_steps =
                                    rt.sparse_exact_steps.saturating_add(1);
                                if partial_rows > 0 {
                                    rt.sparse_partial_fallback_steps = rt
                                        .sparse_partial_fallback_steps
                                        .saturating_add(1);
                                }
                            }
                            _ => {
                                rt.dense_fallback_steps = rt
                                    .dense_fallback_steps
                                    .saturating_add(1);
                            }
                        }
                    }
                }
                let result = if all_greedy {
                    if !self.runtimes.contains_key(&id) {
                        continue;
                    }
                    self.verify_linear_greedy_tokens(
                        &draft_tokens,
                        &target_tokens,
                        &confidences,
                        from_context_copy,
                        from_dspark,
                    )
                } else if all_untruncated_gpu {
                    let outcome = untruncated_outcome.unwrap_or(
                        UntruncatedSoftmaxVerifyOutcome {
                            accepted: 0,
                            bonus_token: 0,
                            partial_fallback_rows: 1,
                        },
                    );
                    self.spec.verify_linear_decided(
                        &draft_tokens,
                        outcome.accepted,
                        outcome.bonus_token,
                        &confidences,
                        from_context_copy,
                        from_dspark,
                    )
                } else if all_stochastic_sparse {
                    match &stochastic_target {
                        Some(StochasticVerifyOutput::Sparse(target_p)) => {
                            let Some(rt) = self.runtimes.get_mut(&id) else {
                                continue;
                            };
                            self.spec.verify_linear_sparse_full(
                                &draft_tokens,
                                draft_sparse_q.as_ref(),
                                target_p,
                                &mut rt.rng,
                                &confidences,
                                from_context_copy,
                                from_dspark,
                            )
                        }
                        other => {
                            let dense_logits: &[Vec<f32>] = match other {
                                Some(StochasticVerifyOutput::Dense(rows)) => {
                                    rows.as_slice()
                                }
                                _ => &[][..],
                            };
                            let vocab = dense_logits
                                .first()
                                .map(Vec::len)
                                .unwrap_or(0);
                            let dense_q = expand_sparse_draft_q_to_dense(
                                &draft_tokens,
                                draft_sparse_q.as_ref(),
                                vocab,
                            );
                            let Some(rt) = self.runtimes.get_mut(&id) else {
                                continue;
                            };
                            self.spec.verify_linear_full(
                                &rt.history,
                                &draft_tokens,
                                Some(&dense_q),
                                dense_logits,
                                &params,
                                &mut rt.rng,
                                &confidences,
                                from_context_copy,
                                from_dspark,
                            )
                        }
                    }
                } else {
                    let expanded_q: Option<Vec<Vec<f32>>> =
                        if draft_probs.is_empty() && draft_sparse_q.is_some()
                        {
                            let vocab = target_logits
                                .first()
                                .map(Vec::len)
                                .unwrap_or(0);
                            Some(expand_sparse_draft_q_to_dense(
                                &draft_tokens,
                                draft_sparse_q.as_ref(),
                                vocab,
                            ))
                        } else {
                            None
                        };
                    let draft_probs_arg =
                        if !draft_probs.is_empty() && draft_probs.len() >= k {
                            Some(draft_probs.as_slice())
                        } else {
                            expanded_q.as_deref()
                        };
                    let Some(rt) = self.runtimes.get_mut(&id) else {
                        continue;
                    };
                    self.spec.verify_linear_full(
                        &rt.history,
                        &draft_tokens,
                        draft_probs_arg,
                        &target_logits,
                        &params,
                        &mut rt.rng,
                        &confidences,
                        from_context_copy,
                        from_dspark,
                    )
                };
                if from_dspark {
                    self.spec
                        .observe_dspark_round(result.drafted, result.accepted);
                }
                if let Some(rt) = self.runtimes.get_mut(&id) {
                    rt.record_spec_round(
                        result.drafted,
                        result.accepted,
                        from_context_copy,
                        from_dspark,
                    );
                    if from_context_copy {
                        rt.context_proposer
                            .observe_copy_round(result.drafted, result.accepted);
                    } else {
                        rt.context_proposer.tick_non_copy_cycle();
                    }
                }
                let new_len = history_len + result.accepted;
                let current_len = start_pos + forward_len;
                if new_len < current_len {
                    let started = Instant::now();
                    self.backend.rollback_kv_cache(id, new_len)?;
                    let rb = started.elapsed().as_secs_f64();
                    if let Some(rt) = self.runtimes.get_mut(&id) {
                        rt.rollback_secs += rb;
                    }
                }
                if let Some(rt) = self.runtimes.get_mut(&id) {
                    rt.kv_len = new_len;
                }
                self.spec.record_latency(
                    forward_len,
                    elapsed.max(1e-6) * 1000.0,
                );
                let emitted = result.emitted_tokens();
                finish_reason = self.append_tokens(id, &emitted, &mut delta);
            } else {
                if let Some(rt) = self.runtimes.get_mut(&id) {
                    rt.decode_secs += elapsed;
                    rt.verify_secs += elapsed;
                    rt.kv_len = start_pos + 1;
                    rt.context_proposer.tick_non_copy_cycle();
                }
                let token = if all_greedy {
                    if !self.runtimes.contains_key(&id) {
                        continue;
                    }
                    target_tokens.first().copied().unwrap_or(0)
                } else if all_untruncated_gpu {
                    untruncated_outcome
                        .map(|outcome| outcome.bonus_token)
                        .unwrap_or(0)
                } else if all_stochastic_sparse {
                    match &stochastic_target {
                        Some(StochasticVerifyOutput::Sparse(target_p)) => {
                            let ids = target_p
                                .ids
                                .first()
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            let probs = target_p
                                .probs
                                .first()
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            let Some(rt) = self.runtimes.get_mut(&id) else {
                                continue;
                            };
                            bf_spec::sample_sparse_categorical(
                                ids,
                                probs,
                                rt.rng.next_f64(),
                            )
                        }
                        other => {
                            let dense_logits: &[Vec<f32>] = match other {
                                Some(StochasticVerifyOutput::Dense(rows)) => {
                                    rows.as_slice()
                                }
                                _ => &[][..],
                            };
                            let row = dense_logits
                                .first()
                                .map(Vec::as_slice)
                                .unwrap_or(&[]);
                            let Some(rt) = self.runtimes.get_mut(&id) else {
                                continue;
                            };
                            sample_next_token(
                                row,
                                &params,
                                &rt.history,
                                &mut rt.rng,
                            )
                        }
                    }
                } else {
                    let row = target_logits
                        .first()
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let Some(rt) = self.runtimes.get_mut(&id) else {
                        continue;
                    };
                    sample_next_token(row, &params, &rt.history, &mut rt.rng)
                };
                finish_reason = self.append_tokens(id, &[token], &mut delta);
            }
            if let Some(reason) = finish_reason {
                self.finish_request_internal(id, reason, &mut delta);
            }
            if !delta.is_empty() {
                deltas.push(delta);
            }
        }
        Ok(deltas)
    }

    fn flush_spec_slices(
        &mut self,
        batch: &mut Vec<DecodeSlice>,
        deltas: &mut Vec<GenerationDelta>,
    ) {
        if batch.is_empty() {
            return;
        }
        if batch.len() == 1 {
            let slice = batch[0];
            let id = slice.request_id;
            match self.run_decode_slice(id, slice) {
                Ok(Some(delta)) => deltas.push(delta),
                Ok(None) => {}
                Err(err) => {
                    if let Some(delta) = self.fail_request(id, err.to_string()) {
                        deltas.push(delta);
                    }
                }
            }
        } else {
            match self.run_decode_spec_batch(batch) {
                Ok(batch_deltas) => deltas.extend(batch_deltas),
                Err(err) => {
                    let message = err.to_string();
                    let ids: Vec<RequestId> =
                        batch.iter().map(|slice| slice.request_id).collect();
                    for id in ids {
                        if let Some(delta) =
                            self.fail_request(id, message.clone())
                        {
                            deltas.push(delta);
                        }
                    }
                }
            }
        }
        batch.clear();
    }

    fn flush_decode_slices(
        &mut self,
        batch: &mut Vec<DecodeSlice>,
        deltas: &mut Vec<GenerationDelta>,
    ) {
        if batch.is_empty() {
            return;
        }
        if batch.len() == 1 {
            let slice = batch[0];
            let id = slice.request_id;
            match self.run_decode_slice(id, slice) {
                Ok(Some(delta)) => deltas.push(delta),
                Ok(None) => {}
                Err(err) => {
                    if let Some(delta) = self.fail_request(id, err.to_string()) {
                        deltas.push(delta);
                    }
                }
            }
        } else {
            match self.run_decode_batch(batch) {
                Ok(batch_deltas) => deltas.extend(batch_deltas),
                Err(err) => {
                    let message = err.to_string();
                    let ids: Vec<RequestId> =
                        batch.iter().map(|slice| slice.request_id).collect();
                    for id in ids {
                        if let Some(delta) =
                            self.fail_request(id, message.clone())
                        {
                            deltas.push(delta);
                        }
                    }
                }
            }
        }
        batch.clear();
    }

    /// Drive one continuous batching tick across all active requests.
    pub fn step_all(&mut self) -> Result<Vec<GenerationDelta>> {
        let plan: BatchPlan = self.scheduler.schedule_step();
        if let Some(sink) = &self.telemetry {
            sink.on_waiting_order(&self.scheduler.waiting_ids());
        }
        let mut deltas = Vec::new();
        if !plan.decode_steps.is_empty() {
            self.backend.release_prefill_staging();
        }
        let spec_enabled = self.spec.config().enabled;
        let mut batch: Vec<DecodeSlice> = Vec::new();
        let mut spec_batch: Vec<DecodeSlice> = Vec::new();
        for slice in plan.decode_steps {
            let id = slice.request_id;
            self.ensure_runtime(id);
            let ready = {
                match self.scheduler.request(id) {
                    None => false,
                    Some(req) => {
                        if req.prompt_tokens.is_empty()
                            && req.generated_tokens.is_empty()
                        {
                            true
                        } else {
                            let prompt_len = req.prompt_tokens.len();
                            let generated_empty =
                                req.generated_tokens.is_empty();
                            let kv_ready = self
                                .runtimes
                                .get(&id)
                                .map(|rt| {
                                    rt.kv_created && rt.kv_len >= prompt_len
                                })
                                .unwrap_or(false);
                            kv_ready && !(generated_empty && prompt_len > 0)
                        }
                    }
                }
            };
            if ready && spec_enabled {
                // Keep every ready request in the speculative batch even when
                // its allocated draft depth is zero, so mixed-depth cohorts
                // still share one fused verify call.
                self.flush_decode_slices(&mut batch, &mut deltas);
                spec_batch.push(slice);
                if spec_batch.len() >= 8 {
                    self.flush_spec_slices(&mut spec_batch, &mut deltas);
                }
            } else if ready {
                self.flush_spec_slices(&mut spec_batch, &mut deltas);
                batch.push(slice);
                if batch.len() >= 8 {
                    self.flush_decode_slices(&mut batch, &mut deltas);
                }
            } else {
                self.flush_decode_slices(&mut batch, &mut deltas);
                self.flush_spec_slices(&mut spec_batch, &mut deltas);
                match self.run_decode_slice(id, slice) {
                    Ok(Some(delta)) => deltas.push(delta),
                    Ok(None) => {}
                    Err(err) => {
                        if let Some(delta) =
                            self.fail_request(id, err.to_string())
                        {
                            deltas.push(delta);
                        }
                    }
                }
            }
        }
        self.flush_decode_slices(&mut batch, &mut deltas);
        self.flush_spec_slices(&mut spec_batch, &mut deltas);
        // Execute ready decode work before long prefill chunks so prefilling
        // peers do not add avoidable interleave jitter to decoding streams.
        for slice in plan.prefill_steps {
            let id = slice.request_id;
            match self.run_prefill_slice(id, slice) {
                Ok(Some(delta)) => deltas.push(delta),
                Ok(None) => {}
                Err(err) => {
                    if let Some(delta) = self.fail_request(id, err.to_string()) {
                        deltas.push(delta);
                    }
                }
            }
        }
        Ok(deltas)
    }

    /// Alias for [`Self::step_all`].
    pub fn step(&mut self) -> Result<Vec<GenerationDelta>> {
        self.step_all()
    }

    fn fail_request(&mut self, id: RequestId, message: String) -> Option<GenerationDelta> {
        if self.scheduler.request(id).is_none() {
            return None;
        }
        let mut delta = GenerationDelta::new(id);
        self.finish_request_internal(id, FinishReason::Error(message), &mut delta);
        Some(delta)
    }

    /// Run a single request synchronously to completion, invoking `on_delta`
    /// for each incremental generation delta.
    pub fn generate_blocking<F>(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        params: SamplingParams,
        on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(GenerationDelta),
    {
        let id = self
            .scheduler
            .enqueue(prompt_tokens, Vec::<bf_cache::ImageSpan>::new(), params);
        self.generate_blocking_enqueued(id, on_delta)
    }

    /// Run a multimodal request synchronously to completion, deriving image
    /// spans from the prepared image payloads.
    pub fn generate_blocking_with_images<F>(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        images: impl AsRef<[VisionImageInput]>,
        params: SamplingParams,
        on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(GenerationDelta),
    {
        let id = self.submit_with_images(prompt_tokens, images, params);
        self.generate_blocking_enqueued(id, on_delta)
    }

    /// Alias for [`InferenceEngine::generate_blocking_with_images`].
    pub fn generate_blocking_multimodal<F>(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        images: impl AsRef<[VisionImageInput]>,
        params: SamplingParams,
        on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(GenerationDelta),
    {
        self.generate_blocking_with_images(prompt_tokens, images, params, on_delta)
    }

    fn generate_blocking_enqueued<F>(
        &mut self,
        id: RequestId,
        mut on_delta: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(GenerationDelta),
    {
        let mut token_ids: Vec<u32> = Vec::new();
        let mut text = String::new();
        let mut finish_reason: Option<FinishReason> = None;
        let mut stats: Option<GenerationStats> = None;

        while finish_reason.is_none() {
            let deltas = self.step_all()?;
            for delta in deltas {
                if delta.request_id != id {
                    continue;
                }
                token_ids.extend_from_slice(&delta.token_ids);
                text.push_str(&delta.text);
                if let Some(reason) = delta.finished.clone() {
                    finish_reason = Some(reason);
                }
                if let Some(s) = delta.stats.clone() {
                    stats = Some(s);
                }
                on_delta(delta);
            }
            if finish_reason.is_none() && self.scheduler.request(id).is_none() {
                break;
            }
        }

        let reason = finish_reason.ok_or_else(|| {
            EngineError::Generation(format!("request {id} finished without a reason"))
        })?;
        if let FinishReason::Error(message) = &reason {
            return Err(EngineError::Generation(message.clone()));
        }
        Ok(GenerationResult {
            request_id: id,
            token_ids,
            text,
            finish_reason: reason,
            stats: stats.unwrap_or_default(),
        })
    }
}

/// Convenience alias for [`InferenceEngine`].
pub type Engine<B> = InferenceEngine<B>;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::{
        EngineError, FinishReason, InferenceEngine, ModelBackend, RequestId,
        SamplingParams, SchedulerConfig, SpecConfig, StochasticVerifyOutput,
        TreeVerifyForwardResult,
        append_hybrid_copy_extra, copy_verify_raw_row_bytes,
        effective_dspark_propose_cap,
        earliest_stop_sequence, earliest_stop_sequence_in_tail,
        engram_history_tail_after_rollback, expand_sparse_draft_q_to_dense,
        greedy_verify_from_tokens, ratio2_pending_replay_target,
        merge_sparse_rows_with_cpu_fallback,
        parse_spec_tree_min_alt_prob,
        pending_dspark_flush_plan, pending_dspark_rollback_decision,
        PendingDSparkRollbackDecision,
        q0_second_best_prob, should_enter_tree_verify_for_q0,
        snapshot_window_prefix, splice_sliding_window_rollback,
        verify_raw_pending_row, window_evicted_rows,
    };
    use crate::prefix_kv::{PrefixKvSnapshot, PrefixKvStore};

    const ROW_BYTES: usize = 8;

    #[test]
    fn effective_dspark_propose_cap_respects_depth_and_budget() {
        // Shallow smoothed depth never starves d1..d3.
        assert_eq!(effective_dspark_propose_cap(5, 0), 3);
        assert_eq!(effective_dspark_propose_cap(5, 1), 3);
        assert_eq!(effective_dspark_propose_cap(5, 2), 3);
        // One step of upward growth is always allowed.
        assert_eq!(effective_dspark_propose_cap(5, 3), 4);
        assert_eq!(effective_dspark_propose_cap(5, 4), 5);
        assert_eq!(effective_dspark_propose_cap(5, 5), 5);
        assert_eq!(effective_dspark_propose_cap(5, 9), 5);
        // Smaller caller budgets are always respected.
        assert_eq!(effective_dspark_propose_cap(0, 2), 0);
        assert_eq!(effective_dspark_propose_cap(1, 2), 1);
        assert_eq!(effective_dspark_propose_cap(2, 1), 2);
        assert_eq!(effective_dspark_propose_cap(3, 1), 3);
        assert_eq!(effective_dspark_propose_cap(3, 3), 3);
        assert_eq!(effective_dspark_propose_cap(4, 1), 3);
        assert_eq!(effective_dspark_propose_cap(4, 3), 4);
    }

    #[test]
    fn request_dspark_depth_ema_smooths_and_allows_upward_growth() {
        let params = SamplingParams::default();
        let mut rt = super::RequestRuntime::new(
            RequestId(1),
            &params,
            None,
            &[1, 2, 3],
        );
        // Uninitialized tracker preserves the full caller budget.
        assert_eq!(rt.current_dspark_depth(5), 5);
        rt.observe_dspark_depth(2);
        assert_eq!(rt.current_dspark_depth(5), 2);
        assert_eq!(
            effective_dspark_propose_cap(5, rt.current_dspark_depth(5)),
            3
        );
        rt.observe_dspark_depth(2);
        assert_eq!(rt.current_dspark_depth(5), 2);
        // Repeated deeper plans cross the rounding threshold and grow upward.
        for _ in 0..8 {
            rt.observe_dspark_depth(3);
        }
        assert_eq!(rt.current_dspark_depth(5), 3);
        assert_eq!(
            effective_dspark_propose_cap(5, rt.current_dspark_depth(5)),
            4
        );
        for _ in 0..4 {
            rt.observe_dspark_depth(5);
        }
        assert_eq!(rt.current_dspark_depth(5), 4);
        assert_eq!(
            effective_dspark_propose_cap(5, rt.current_dspark_depth(5)),
            5
        );
        for _ in 0..8 {
            rt.observe_dspark_depth(5);
        }
        assert_eq!(rt.current_dspark_depth(5), 5);
    }

    fn encode_token_row(tok: u32) -> [u8; ROW_BYTES] {
        let mut row = [0u8; ROW_BYTES];
        row[..4].copy_from_slice(&tok.to_le_bytes());
        row[4..].copy_from_slice(&(!tok).to_le_bytes());
        row
    }

    fn decode_rows(buf: &[u8], count: usize) -> Vec<u32> {
        (0..count)
            .map(|i| {
                let off = i * ROW_BYTES;
                let tok = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
                let check = u32::from_le_bytes([
                    buf[off + 4],
                    buf[off + 5],
                    buf[off + 6],
                    buf[off + 7],
                ]);
                assert_eq!(check, !tok, "corrupted row payload at index {i}");
                tok
            })
            .collect()
    }

    #[test]
    fn greedy_token_verify_matches_verify_linear_full() {
        let mut ctrl = crate::spec_runner::SpecController::with_defaults();
        let params = SamplingParams::default();
        let logits: Vec<Vec<f32>> = vec![
            vec![1.0, 3.0, 2.0, 0.0],
            vec![0.0, 2.0, 2.0, 1.0],
            vec![f32::NAN, -1.0, 0.5, 0.2],
            vec![0.0, 0.0, 0.0, 5.0],
        ];
        let target_tokens: Vec<u32> = logits
            .iter()
            .map(|row| crate::sampling::sample_greedy(row))
            .collect();
        let drafts: [Vec<u32>; 6] = [
            vec![],
            vec![1],
            vec![1, 1],
            vec![1, 1, 2],
            vec![0, 1, 2, 3],
            vec![3, 3, 3, 3],
        ];
        for draft_tokens in drafts {
            let mut rng = crate::sampling::Rng::new(1);
            let result = ctrl.verify_linear_full(
                &[],
                &draft_tokens,
                None,
                &logits,
                &params,
                &mut rng,
                &[],
                false,
                false,
            );
            let (accepted, bonus) =
                greedy_verify_from_tokens(&draft_tokens, &target_tokens);
            assert_eq!(accepted, result.accepted);
            assert_eq!(bonus, result.bonus_token);
        }
    }

    /// Simulate the sliding-window append performed during verify and then
    /// apply `splice_sliding_window_rollback`, returning `(keep, decoded_rows)`.
    fn simulate_verify_and_rollback(
        old_tokens: &[u32],
        verify_tokens: &[u32],
        window: usize,
        accepted: usize,
    ) -> (usize, Vec<u32>) {
        let old_len = old_tokens.len();
        let verify_len = verify_tokens.len();

        let evicted = window_evicted_rows(old_len, window, verify_len);
        let mut evicted_snapshot = Vec::with_capacity(evicted * ROW_BYTES);
        for &tok in old_tokens.iter().take(evicted) {
            evicted_snapshot.extend_from_slice(&encode_token_row(tok));
        }

        // Build post-verify sliding window exactly as LayerKvCache / DSparkCache do.
        let mut combined = Vec::with_capacity(old_len + verify_len);
        combined.extend_from_slice(old_tokens);
        combined.extend_from_slice(verify_tokens);
        let post_keep = combined.len().min(window);
        let post_start = combined.len() - post_keep;

        let mut window_buf = vec![0u8; window * ROW_BYTES];
        for (dst_idx, &tok) in combined[post_start..].iter().enumerate() {
            let off = dst_idx * ROW_BYTES;
            window_buf[off..off + ROW_BYTES].copy_from_slice(&encode_token_row(tok));
        }

        let keep = splice_sliding_window_rollback(
            &mut window_buf,
            &evicted_snapshot,
            old_len,
            window,
            verify_len,
            accepted,
            ROW_BYTES,
        );
        (keep, decode_rows(&window_buf, keep))
    }

    #[test]
    fn minimal_evicted_snapshot_splice_matches_naive_full_window_reference() {
        for &window in &[2usize, 5, 8, 16] {
            let mut old_cases = vec![0usize, 1, window / 2];
            old_cases.push(window.saturating_sub(1));
            old_cases.push(window);
            old_cases.sort_unstable();
            old_cases.dedup();
            let mut verify_cases = vec![1usize, 2];
            if window > 2 {
                verify_cases.push(window - 1);
            }
            verify_cases.push(window);
            verify_cases.sort_unstable();
            verify_cases.dedup();
            for &old_len in &old_cases {
                let old_tokens: Vec<u32> =
                    (1..=old_len as u32).collect();
                for &verify_len in &verify_cases {
                    if verify_len == 0 || verify_len > window {
                        continue;
                    }
                    let verify_tokens: Vec<u32> = (old_len as u32 + 1
                        ..=(old_len + verify_len) as u32)
                        .collect();
                    for accepted in 0..=verify_len {
                        let (keep, got) = simulate_verify_and_rollback(
                            &old_tokens,
                            &verify_tokens,
                            window,
                            accepted,
                        );
                        let expected_keep = (old_len + accepted).min(window);
                        let mut combined = old_tokens.clone();
                        combined.extend_from_slice(&verify_tokens[..accepted]);
                        let start = combined.len() - expected_keep;
                        let expected = combined[start..].to_vec();
                        assert_eq!(
                            keep, expected_keep,
                            "window={window} old={old_len} verify={verify_len} accepted={accepted}"
                        );
                        assert_eq!(
                            got, expected,
                            "window={window} old={old_len} verify={verify_len} accepted={accepted}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn snapshot_window_prefix_copies_only_evicted_rows() {
        let bytes: Vec<u8> = (0..10 * ROW_BYTES)
            .map(|i| (i % 251) as u8)
            .collect();
        // No eviction when old_len + verify_len <= window.
        assert_eq!(window_evicted_rows(123, 128, 5), 0);
        assert_eq!(window_evicted_rows(128, 128, 0), 0);
        assert_eq!(
            snapshot_window_prefix(&bytes, 6, 10, 4, ROW_BYTES),
            Vec::<u8>::new()
        );
        // Exactly one row evicted at the window + 1 boundary.
        assert_eq!(window_evicted_rows(124, 128, 5), 1);
        assert_eq!(
            snapshot_window_prefix(&bytes, 10, 10, 1, ROW_BYTES),
            bytes[..ROW_BYTES].to_vec()
        );
        // Evicted rows are capped at the old prefix (never the full 128-row window).
        assert_eq!(window_evicted_rows(128, 128, 5), 5);
        assert_eq!(
            snapshot_window_prefix(&bytes, 10, 10, 3, ROW_BYTES),
            bytes[..3 * ROW_BYTES].to_vec()
        );
    }

    #[test]
    fn engram_history_tail_matches_full_history_and_masks_images() {
        use bf_models::deepseek_v41::compute_engram_rows_for_chunk;
        use bf_models::deepseek_v41::model::compute_engram_rows_for_chunk_with_image_mask;
        use bf_offload::EngramHasher;

        let hasher = EngramHasher::deepseek_v41();
        let max_ngram = 4usize;
        let depth = max_ngram - 1;
        let fresh = vec![-1i64; depth];
        let token_map: Vec<i64> = (0..64u32)
            .map(|i| ((i as i64) * 7 + 3) % 50)
            .collect();
        let cases: Vec<Vec<u32>> = vec![
            vec![],
            vec![42],
            vec![1, 2],
            vec![1, 2, 3],
            vec![3, 9, 4, 2, 5, 7, 11, 13],
        ];
        for tokens in &cases {
            for map in [None, Some(token_map.as_slice())] {
                let (_, full) = compute_engram_rows_for_chunk(
                    &hasher,
                    map,
                    tokens,
                    &fresh,
                    0,
                    max_ngram,
                );
                let tail = engram_history_tail_after_rollback(
                    &hasher,
                    map,
                    tokens,
                    depth,
                    max_ngram,
                    &[],
                );
                assert_eq!(tail, full, "tokens={tokens:?}");
            }
        }

        // Long history: O(depth) tail matches full-history recomputation.
        let long: Vec<u32> = (0..50_000u32)
            .map(|i| (i * 13 + 7) % 1000)
            .collect();
        let long_map: Vec<i64> = (0..1000u32).map(|i| i as i64).collect();
        let (_, full_long) = compute_engram_rows_for_chunk(
            &hasher,
            Some(&long_map),
            &long,
            &fresh,
            0,
            max_ngram,
        );
        let tail_long = engram_history_tail_after_rollback(
            &hasher,
            Some(&long_map),
            &long,
            depth,
            max_ngram,
            &[],
        );
        assert_eq!(tail_long, full_long);

        // Multimodal image-span positions are masked to -1 in the tail.
        let tokens = vec![10u32, 11, 12, 13, 14, 15, 16, 17];
        let spans = vec![bf_cache::ImageSpan::new(3, 6, 99)];
        let flags: Vec<bool> =
            (0..tokens.len()).map(|pos| (3..6).contains(&pos)).collect();
        let (_, full_masked) = compute_engram_rows_for_chunk_with_image_mask(
            &hasher,
            None,
            &tokens,
            &fresh,
            0,
            max_ngram,
            Some(&flags),
        );
        let tail_masked = engram_history_tail_after_rollback(
            &hasher,
            None,
            &tokens,
            depth,
            max_ngram,
            &spans,
        );
        assert_eq!(tail_masked, full_masked);
        assert_eq!(tail_masked, vec![-1, 16, 17]);

        // Short sequence (< depth) with a leading image span.
        let short_tokens = vec![21u32, 22];
        let short_spans = vec![bf_cache::ImageSpan::new(0, 1, 7)];
        let (_, full_short) = compute_engram_rows_for_chunk_with_image_mask(
            &hasher,
            None,
            &short_tokens,
            &fresh,
            0,
            max_ngram,
            Some(&[true, false]),
        );
        let tail_short = engram_history_tail_after_rollback(
            &hasher,
            None,
            &short_tokens,
            depth,
            max_ngram,
            &short_spans,
        );
        assert_eq!(tail_short, full_short);
    }

    #[test]
    fn request_runtime_uses_spec_decode_proposer_and_records_telemetry() {
        let params = SamplingParams::default();
        let prompt: Vec<u32> = (0..16).collect();
        let mut rt =
            super::RequestRuntime::new(RequestId(1), &params, None, &prompt);
        assert_eq!(
            rt.context_proposer.min_match,
            bf_spec::DEFAULT_SPEC_MIN_MATCH
        );
        assert_eq!(rt.context_proposer.max_copy, bf_spec::DEFAULT_MAX_COPY);
        rt.spec_steps = 2;
        rt.record_spec_round(5, 2, false, true);
        rt.record_spec_round(4, 0, false, true);
        rt.record_spec_round(7, 7, true, false);
        let t = rt.telemetry();
        assert_eq!(t.spec_steps, 2);
        assert_eq!(t.drafted, 16);
        assert_eq!(t.accepted, 9);
        // DSpark round 1 (k=5,a=2): reached d1..d3, accepted d1..d2.
        // DSpark round 2 (k=4,a=0): reached d1 only, accepted none.
        assert_eq!(t.depth_drafted, [2, 1, 1, 0, 0, 0, 0, 0]);
        assert_eq!(t.depth_accepted, [1, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(t.copy_cycles, 1);
        assert_eq!(t.copy_drafted, 7);
        assert_eq!(t.copy_accepted, 7);
    }

    #[test]
    fn sliding_window_rollback_exact_boundary_splice() {
        // old_len = 126 (tokens 1..=126), window = 128, verify_len = 5 (127..=131),
        // accepted = 2 -> exact window [1..=128] with zero rejected tokens (129, 130, 131).
        let old_tokens: Vec<u32> = (1..=126).collect();
        let verify_tokens: Vec<u32> = (127..=131).collect();
        let (keep, got) = simulate_verify_and_rollback(&old_tokens, &verify_tokens, 128, 2);
        let expected: Vec<u32> = (1..=128).collect();
        assert_eq!(keep, 128);
        assert_eq!(got, expected);
    }

    #[test]
    fn sliding_window_rollback_all_cases() {
        let window = 128;

        // 1. Shift during verify, rollback shrinks below window (old=126, verify=5, accepted=1 -> keep=127).
        let old_126: Vec<u32> = (1..=126).collect();
        let verify_5: Vec<u32> = (127..=131).collect();
        let (keep, got) = simulate_verify_and_rollback(&old_126, &verify_5, window, 1);
        assert_eq!(keep, 127);
        assert_eq!(got, (1..=127).collect::<Vec<u32>>());

        // 2. Shift during verify, rollback keeps 3 (old=126, verify=5, accepted=3 -> [2..=129]).
        let (keep, got) = simulate_verify_and_rollback(&old_126, &verify_5, window, 3);
        assert_eq!(keep, 128);
        assert_eq!(got, (2..=129).collect::<Vec<u32>>());

        // 3. Full rollback after shift (accepted=0 -> exact pre-verify [1..=126]).
        let (keep, got) = simulate_verify_and_rollback(&old_126, &verify_5, window, 0);
        assert_eq!(keep, 126);
        assert_eq!(got, old_126);

        // 4. Full window before verify with overlapping copy_within (old=128, verify=5, accepted=4).
        let old_128: Vec<u32> = (101..=228).collect();
        let verify_full: Vec<u32> = (229..=233).collect();
        let (keep, got) = simulate_verify_and_rollback(&old_128, &verify_full, window, 4);
        assert_eq!(keep, 128);
        assert_eq!(got, (105..=232).collect::<Vec<u32>>());

        // 5. No shift during verify (old=100, verify=5, accepted=2 -> [1..=102]).
        let old_100: Vec<u32> = (1..=100).collect();
        let verify_noshift: Vec<u32> = (101..=105).collect();
        let (keep, got) = simulate_verify_and_rollback(&old_100, &verify_noshift, window, 2);
        assert_eq!(keep, 102);
        assert_eq!(got, (1..=102).collect::<Vec<u32>>());
    }

    #[test]
    fn ratio2_odd_partial_acceptance_rolls_back_even_and_replays_last_accepted() {
        let verify_tokens = [10u32, 11, 12, 13, 14];
        let verify_len = verify_tokens.len();

        // start_pos = 22, verify = 5, accepted = 1 -> new_len = 23.
        let start_pos = 22usize;
        let accepted = 1usize;
        let new_len = start_pos + accepted;
        assert_eq!(new_len, 23);
        let target = ratio2_pending_replay_target(start_pos, new_len, verify_len, true)
            .expect("odd rollback must replay");
        assert_eq!(target, 22);
        let replay_token = verify_tokens[new_len - 1 - start_pos];
        assert_eq!(replay_token, verify_tokens[accepted - 1]);
        assert_eq!(replay_token, 10);
        // Verify overwrote pending_kv with the final (rejected) verify token.
        assert_eq!(*verify_tokens.last().unwrap(), 14);
        assert_ne!(replay_token, *verify_tokens.last().unwrap());

        // start_pos = 23, verify = 5, accepted = 2 -> new_len = 25.
        let start_pos = 23usize;
        let accepted = 2usize;
        let new_len = start_pos + accepted;
        assert_eq!(new_len, 25);
        let target = ratio2_pending_replay_target(start_pos, new_len, verify_len, true)
            .expect("odd rollback must replay");
        assert_eq!(target, 24);
        let replay_token = verify_tokens[new_len - 1 - start_pos];
        assert_eq!(replay_token, verify_tokens[accepted - 1]);
        assert_eq!(replay_token, 11);
        assert_ne!(replay_token, *verify_tokens.last().unwrap());

        // Even lengths need no replay, non-ratio-2 layers never replay, and
        // full acceptance (no rollback) keeps the last token as pending.
        assert_eq!(ratio2_pending_replay_target(22, 24, verify_len, true), None);
        assert_eq!(ratio2_pending_replay_target(23, 25, verify_len, false), None);
        assert_eq!(ratio2_pending_replay_target(22, 27, verify_len, true), None);
    }

    #[test]
    fn ratio2_odd_partial_acceptance_fast_copies_verify_raw_rows_without_replay() {
        let row_bytes = 8usize;
        let verify_len = 5usize;
        let raw_len = verify_len;
        let mut verify_kv = vec![0u8; verify_len * row_bytes];
        let mut verify_gate = vec![0u8; verify_len * row_bytes];
        for row in 0..verify_len {
            for b in 0..row_bytes {
                verify_kv[row * row_bytes + b] = (0x10 + row * 7 + b) as u8;
                verify_gate[row * row_bytes + b] = (0x80 + row * 11 + b) as u8;
            }
        }
        // Verify leaves pending_kv/pending_gate holding the last (rejected) row.
        let stale_kv = verify_kv[(verify_len - 1) * row_bytes..].to_vec();
        let stale_gate = verify_gate[(verify_len - 1) * row_bytes..].to_vec();

        for (start_pos, accepted, new_len) in [(22usize, 1usize, 23usize), (23, 2, 25)] {
            let row_idx = verify_raw_pending_row(start_pos, new_len, verify_len, 2, raw_len)
                .expect("saved verify raw rows must cover accepted prefix");
            assert_eq!(row_idx, accepted - 1);
            assert_eq!(row_idx, new_len - start_pos - 1);

            let mut pending_kv = stale_kv.clone();
            let mut pending_gate = stale_gate.clone();
            assert!(copy_verify_raw_row_bytes(
                &verify_kv,
                &verify_gate,
                raw_len,
                accepted,
                row_bytes,
                &mut pending_kv,
                &mut pending_gate,
            ));
            assert_eq!(
                &pending_kv[..row_bytes],
                &verify_kv[row_idx * row_bytes..(row_idx + 1) * row_bytes]
            );
            assert_eq!(
                &pending_gate[..row_bytes],
                &verify_gate[row_idx * row_bytes..(row_idx + 1) * row_bytes]
            );
            assert_ne!(&pending_kv[..row_bytes], stale_kv.as_slice());
            assert_ne!(&pending_gate[..row_bytes], stale_gate.as_slice());

            // Fast path availability suppresses the replay fallback.
            let replay_target = ratio2_pending_replay_target(
                start_pos,
                new_len,
                verify_len,
                !verify_raw_pending_row(start_pos, new_len, verify_len, 2, raw_len)
                    .is_some(),
            );
            assert_eq!(replay_target, None);
        }

        // Fallback replay remains available when saved verify rows are absent.
        assert_eq!(verify_raw_pending_row(22, 23, 9, 2, 0), None);
        assert_eq!(ratio2_pending_replay_target(22, 23, 9, true), Some(22));
    }

    struct BatchRecordingBackend {
        vocab: usize,
        states: HashMap<RequestId, Vec<u32>>,
        batch_calls: Vec<Vec<(RequestId, u32, usize)>>,
    }

    impl BatchRecordingBackend {
        fn new(vocab: usize) -> Self {
            Self {
                vocab,
                states: HashMap::new(),
                batch_calls: Vec::new(),
            }
        }
    }

    fn mock_next_token(state: &[u32], vocab: usize) -> u32 {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for (i, &t) in state.iter().enumerate() {
            h ^= (t as u64)
                .wrapping_add(i as u64 * 17)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = h.rotate_left(13).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        (h % vocab.max(1) as u64) as u32
    }

    fn mock_logits(state: &[u32], vocab: usize) -> Vec<f32> {
        let next = mock_next_token(state, vocab) as usize;
        let mut row = vec![-4.0f32; vocab.max(1)];
        if next < row.len() {
            row[next] = 4.0;
        }
        row
    }

    impl ModelBackend for BatchRecordingBackend {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn create_kv_cache(
            &mut self,
            request_id: RequestId,
            _max_seq_len: usize,
        ) -> super::Result<()> {
            self.states.insert(request_id, Vec::new());
            Ok(())
        }

        fn drop_kv_cache(&mut self, request_id: RequestId) {
            self.states.remove(&request_id);
        }

        fn rollback_kv_cache(
            &mut self,
            request_id: RequestId,
            new_len: usize,
        ) -> super::Result<()> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if new_len < state.len() {
                state.truncate(new_len);
            }
            Ok(())
        }

        fn forward_logits(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<Vec<f32>>> {
            let vocab = self.vocab;
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if start_pos == 0 {
                state.clear();
            } else if state.len() > start_pos {
                state.truncate(start_pos);
            } else if state.len() < start_pos {
                return Err(EngineError::Generation(format!(
                    "start_pos {start_pos} exceeds cached length {}",
                    state.len()
                )));
            }
            let mut rows = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                state.push(tok);
                rows.push(mock_logits(state, vocab));
            }
            Ok(rows)
        }

        fn forward_logits_batch(
            &mut self,
            requests: &[(RequestId, u32, usize)],
        ) -> super::Result<Vec<Vec<f32>>> {
            self.batch_calls.push(requests.to_vec());
            let vocab = self.vocab;
            let mut out = Vec::with_capacity(requests.len());
            for &(request_id, tok, start_pos) in requests {
                let state = self
                    .states
                    .get_mut(&request_id)
                    .ok_or(EngineError::RequestNotFound(request_id))?;
                if start_pos == 0 {
                    state.clear();
                } else if state.len() > start_pos {
                    state.truncate(start_pos);
                } else if state.len() < start_pos {
                    return Err(EngineError::Generation(format!(
                        "start_pos {start_pos} exceeds cached length {}",
                        state.len()
                    )));
                }
                state.push(tok);
                out.push(mock_logits(state, vocab));
            }
            Ok(out)
        }

        fn propose_dspark(
            &mut self,
            _request_id: RequestId,
            _anchor: u32,
            _max_draft: usize,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(None)
        }
    }

    #[test]
    fn fused_batch_decode_batches_two_ready_requests_and_matches_sequential() {
        let vocab = 32usize;
        let prompts = vec![vec![1u32, 2, 3], vec![4u32, 5, 6]];
        let base_sched = SchedulerConfig {
            max_concurrent_requests: 2,
            max_batch_rows: 16,
            prefill_chunk_size: 8,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let spec = SpecConfig {
            enabled: false,
            ..SpecConfig::default()
        };
        let mut fused_engine = InferenceEngine::with_config(
            BatchRecordingBackend::new(vocab),
            None,
            base_sched.clone(),
            spec.clone(),
        );
        let mut seq_engine = InferenceEngine::with_config(
            BatchRecordingBackend::new(vocab),
            None,
            SchedulerConfig {
                max_concurrent_requests: 1,
                ..base_sched.clone()
            },
            spec,
        );
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 4,
            ..SamplingParams::default()
        };
        let fused_ids: Vec<RequestId> = prompts
            .iter()
            .map(|p| {
                fused_engine.enqueue(
                    p.clone(),
                    Vec::<bf_cache::ImageSpan>::new(),
                    params.clone(),
                )
            })
            .collect();
        let seq_ids: Vec<RequestId> = prompts
            .iter()
            .map(|p| {
                seq_engine.enqueue(
                    p.clone(),
                    Vec::<bf_cache::ImageSpan>::new(),
                    params.clone(),
                )
            })
            .collect();

        let mut fused_tokens: HashMap<RequestId, Vec<u32>> = HashMap::new();
        while fused_engine.scheduler().num_requests() > 0 {
            for delta in fused_engine.step_all().unwrap() {
                fused_tokens
                    .entry(delta.request_id)
                    .or_default()
                    .extend_from_slice(&delta.token_ids);
            }
        }
        let mut seq_tokens: HashMap<RequestId, Vec<u32>> = HashMap::new();
        while seq_engine.scheduler().num_requests() > 0 {
            for delta in seq_engine.step_all().unwrap() {
                seq_tokens
                    .entry(delta.request_id)
                    .or_default()
                    .extend_from_slice(&delta.token_ids);
            }
        }

        let calls = &fused_engine.backend().batch_calls;
        assert!(
            calls.iter().any(|call| call.len() == 2),
            "expected a single fused batch call for both ready decode requests, got {calls:?}"
        );
        for (idx, (&fid, &sid)) in
            fused_ids.iter().zip(seq_ids.iter()).enumerate()
        {
            let fused = fused_tokens.get(&fid).cloned().unwrap_or_default();
            let seq = seq_tokens.get(&sid).cloned().unwrap_or_default();
            assert_eq!(fused.len(), 4, "request {idx} generated token count");
            assert_eq!(fused, seq, "request {idx} tokens differ");
        }
    }

    #[test]
    fn submitted_requests_interleave_through_step_all_batch_calls() {
        let vocab = 32usize;
        let mut engine = InferenceEngine::with_config(
            BatchRecordingBackend::new(vocab),
            None,
            SchedulerConfig {
                max_concurrent_requests: 2,
                max_batch_rows: 16,
                prefill_chunk_size: 8,
                prefix_block_size: 4,
                max_ram_blocks: 64,
                kv_memory_budget_bytes: 0,
            },
            SpecConfig {
                enabled: false,
                ..SpecConfig::default()
            },
        );
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 4,
            ..SamplingParams::default()
        };
        let id0 = engine.submit([1u32, 2, 3], params.clone());
        let id1 = engine.submit([4u32, 5, 6], params.clone());

        let mut per_step: Vec<Vec<RequestId>> = Vec::new();
        let mut emitted: HashMap<RequestId, usize> = HashMap::new();
        while engine.scheduler().num_requests() > 0 {
            let deltas = engine.step_all().unwrap();
            let mut step_ids = Vec::new();
            for delta in deltas {
                *emitted.entry(delta.request_id).or_default() +=
                    delta.token_ids.len();
                if !step_ids.contains(&delta.request_id) {
                    step_ids.push(delta.request_id);
                }
            }
            per_step.push(step_ids);
        }

        assert_eq!(emitted.get(&id0), Some(&4));
        assert_eq!(emitted.get(&id1), Some(&4));
        let interleaved_steps = per_step
            .iter()
            .filter(|ids| ids.contains(&id0) && ids.contains(&id1))
            .count();
        assert!(
            interleaved_steps >= 3,
            "expected both requests to advance in the same step_all ticks, got {per_step:?}"
        );
        let batch_calls = &engine.backend().batch_calls;
        let paired_batches = batch_calls
            .iter()
            .filter(|call| call.len() == 2)
            .count();
        assert!(
            paired_batches >= 2,
            "expected repeated fused forward_logits_batch calls for both requests, got {batch_calls:?}"
        );
    }

    struct SpecBatchRecordingBackend {
        vocab: usize,
        states: HashMap<RequestId, Vec<u32>>,
        verify_calls: Vec<Vec<(RequestId, Vec<u32>, usize)>>,
        rollbacks: Vec<(RequestId, usize)>,
        dspark_batch_calls: Vec<Vec<(RequestId, u32, usize, bool)>>,
    }

    impl SpecBatchRecordingBackend {
        fn new(vocab: usize) -> Self {
            Self {
                vocab,
                states: HashMap::new(),
                verify_calls: Vec::new(),
                rollbacks: Vec::new(),
                dspark_batch_calls: Vec::new(),
            }
        }

        fn proposal(
            &self,
            request_id: RequestId,
            anchor: u32,
            max_draft: usize,
        ) -> (Vec<u32>, Vec<Vec<f32>>, Vec<f32>) {
            let mut temp = self.states.get(&request_id).cloned().unwrap_or_default();
            temp.push(anchor);
            let mut tokens = Vec::new();
            for i in 0..max_draft {
                let mut tok = mock_next_token(&temp, self.vocab);
                if i == 1 {
                    tok = (tok + 1) % self.vocab.max(1) as u32;
                }
                tokens.push(tok);
                temp.push(tok);
            }
            (tokens, Vec::new(), Vec::new())
        }

        fn advance_state(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
        ) -> super::Result<Vec<Vec<f32>>> {
            let vocab = self.vocab;
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if start_pos == 0 {
                state.clear();
            } else if state.len() > start_pos {
                state.truncate(start_pos);
            } else if state.len() < start_pos {
                return Err(EngineError::Generation(format!(
                    "start_pos {start_pos} exceeds cached length {}",
                    state.len()
                )));
            }
            let mut rows = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                state.push(tok);
                rows.push(mock_logits(state, vocab));
            }
            Ok(rows)
        }
    }

    impl ModelBackend for SpecBatchRecordingBackend {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn create_kv_cache(
            &mut self,
            request_id: RequestId,
            _max_seq_len: usize,
        ) -> super::Result<()> {
            self.states.insert(request_id, Vec::new());
            Ok(())
        }

        fn drop_kv_cache(&mut self, request_id: RequestId) {
            self.states.remove(&request_id);
        }

        fn rollback_kv_cache(
            &mut self,
            request_id: RequestId,
            new_len: usize,
        ) -> super::Result<()> {
            self.rollbacks.push((request_id, new_len));
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if new_len < state.len() {
                state.truncate(new_len);
            }
            Ok(())
        }

        fn forward_logits(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<Vec<f32>>> {
            self.advance_state(request_id, tokens, start_pos)
        }

        fn forward_verify_batch(
            &mut self,
            requests: &[(RequestId, Vec<u32>, usize)],
        ) -> super::Result<Vec<Vec<Vec<f32>>>> {
            self.verify_calls.push(requests.to_vec());
            let mut out = Vec::with_capacity(requests.len());
            for (id, tokens, start_pos) in requests {
                out.push(self.advance_state(*id, tokens, *start_pos)?);
            }
            Ok(out)
        }

        fn propose_dspark(
            &mut self,
            request_id: RequestId,
            anchor: u32,
            max_draft: usize,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(Some(self.proposal(request_id, anchor, max_draft)))
        }

        fn propose_dspark_with_mode(
            &mut self,
            request_id: RequestId,
            anchor: u32,
            max_draft: usize,
            _need_probs: bool,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(Some(self.proposal(request_id, anchor, max_draft)))
        }

        fn propose_dspark_batch(
            &mut self,
            requests: &[(RequestId, u32, usize, bool)],
        ) -> super::Result<Vec<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>>> {
            self.dspark_batch_calls.push(requests.to_vec());
            let mut out = Vec::with_capacity(requests.len());
            for &(id, anchor, max_draft, _need_probs) in requests {
                out.push(Some(self.proposal(id, anchor, max_draft)));
            }
            Ok(out)
        }
    }

    struct HybridCopyBackend {
        vocab: usize,
        states: HashMap<RequestId, Vec<u32>>,
        forward_calls: Vec<Vec<u32>>,
        propose_calls: Vec<(RequestId, u32, usize)>,
    }

    impl HybridCopyBackend {
        fn new(vocab: usize) -> Self {
            Self {
                vocab,
                states: HashMap::new(),
                forward_calls: Vec::new(),
                propose_calls: Vec::new(),
            }
        }

        fn next_token(&self, token: u32) -> u32 {
            (token + 1) % self.vocab.max(1) as u32
        }

        fn advance_state(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
        ) -> super::Result<Vec<Vec<f32>>> {
            let vocab = self.vocab;
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if start_pos == 0 {
                state.clear();
            } else if state.len() > start_pos {
                state.truncate(start_pos);
            } else if state.len() < start_pos {
                return Err(EngineError::Generation(format!(
                    "start_pos {start_pos} exceeds cached length {}",
                    state.len()
                )));
            }
            let mut rows = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                state.push(tok);
                let next = (tok + 1) % vocab.max(1) as u32;
                let mut row = vec![-4.0f32; vocab.max(1)];
                if (next as usize) < row.len() {
                    row[next as usize] = 4.0;
                }
                rows.push(row);
            }
            Ok(rows)
        }

        fn proposal(
            &self,
            _request_id: RequestId,
            anchor: u32,
            max_draft: usize,
        ) -> (Vec<u32>, Vec<Vec<f32>>, Vec<f32>) {
            let mut last = anchor;
            let mut tokens = Vec::with_capacity(max_draft);
            for _ in 0..max_draft {
                last = self.next_token(last);
                tokens.push(last);
            }
            let confidences = vec![0.97f32; tokens.len()];
            (tokens, Vec::new(), confidences)
        }
    }

    impl ModelBackend for HybridCopyBackend {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn create_kv_cache(
            &mut self,
            request_id: RequestId,
            _max_seq_len: usize,
        ) -> super::Result<()> {
            self.states.insert(request_id, Vec::new());
            Ok(())
        }

        fn drop_kv_cache(&mut self, request_id: RequestId) {
            self.states.remove(&request_id);
        }

        fn rollback_kv_cache(
            &mut self,
            request_id: RequestId,
            new_len: usize,
        ) -> super::Result<()> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if new_len < state.len() {
                state.truncate(new_len);
            }
            Ok(())
        }

        fn forward_logits(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<Vec<f32>>> {
            self.forward_calls.push(tokens.to_vec());
            self.advance_state(request_id, tokens, start_pos)
        }

        fn propose_dspark(
            &mut self,
            request_id: RequestId,
            anchor: u32,
            max_draft: usize,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            self.propose_calls.push((request_id, anchor, max_draft));
            Ok(Some(self.proposal(request_id, anchor, max_draft)))
        }
    }

    struct MissReportingBackend {
        vocab: usize,
        states: HashMap<RequestId, Vec<u32>>,
        verify_calls: Vec<Vec<(RequestId, Vec<u32>, usize)>>,
        greedy_verify_calls: Vec<Vec<(RequestId, Vec<u32>, usize)>>,
        greedy_calls: Vec<Vec<u32>>,
        miss_experts: u64,
        misses_per_cycle: u64,
        cold_rounds_remaining: u32,
        confidences: Vec<f32>,
        per_request_confidences: HashMap<RequestId, Vec<f32>>,
        offloaded: bool,
    }

    impl MissReportingBackend {
        fn new(
            vocab: usize,
            confidences: Vec<f32>,
            misses_per_cycle: u64,
            cold_rounds: u32,
            offloaded: bool,
        ) -> Self {
            Self {
                vocab,
                states: HashMap::new(),
                verify_calls: Vec::new(),
                greedy_verify_calls: Vec::new(),
                greedy_calls: Vec::new(),
                miss_experts: 0,
                misses_per_cycle,
                cold_rounds_remaining: cold_rounds,
                confidences,
                per_request_confidences: HashMap::new(),
                offloaded,
            }
        }

        fn confidences_for(&self, request_id: RequestId) -> Vec<f32> {
            self.per_request_confidences
                .get(&request_id)
                .cloned()
                .unwrap_or_else(|| self.confidences.clone())
        }

        fn record_miss_cycle(&mut self) {
            if self.cold_rounds_remaining > 0 {
                self.cold_rounds_remaining -= 1;
                self.miss_experts = self
                    .miss_experts
                    .saturating_add(self.misses_per_cycle);
            }
        }

        fn advance_state(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
        ) -> super::Result<Vec<Vec<f32>>> {
            let vocab = self.vocab;
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if start_pos == 0 {
                state.clear();
            } else if state.len() > start_pos {
                state.truncate(start_pos);
            } else if state.len() < start_pos {
                return Err(EngineError::Generation(format!(
                    "start_pos {start_pos} exceeds cached length {}",
                    state.len()
                )));
            }
            let mut rows = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                state.push(tok);
                rows.push(mock_logits(state, vocab));
            }
            Ok(rows)
        }

        fn proposal(
            &self,
            request_id: RequestId,
            anchor: u32,
            max_draft: usize,
        ) -> (Vec<u32>, Vec<Vec<f32>>, Vec<f32>) {
            let mut temp =
                self.states.get(&request_id).cloned().unwrap_or_default();
            temp.push(anchor);
            let mut tokens = Vec::with_capacity(max_draft);
            for _ in 0..max_draft {
                let tok = mock_next_token(&temp, self.vocab);
                tokens.push(tok);
                temp.push(tok);
            }
            let confidences = self
                .confidences_for(request_id)
                .into_iter()
                .take(tokens.len())
                .collect();
            (tokens, Vec::new(), confidences)
        }
    }

    impl ModelBackend for MissReportingBackend {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn create_kv_cache(
            &mut self,
            request_id: RequestId,
            _max_seq_len: usize,
        ) -> super::Result<()> {
            self.states.insert(request_id, Vec::new());
            Ok(())
        }

        fn drop_kv_cache(&mut self, request_id: RequestId) {
            self.states.remove(&request_id);
        }

        fn rollback_kv_cache(
            &mut self,
            request_id: RequestId,
            new_len: usize,
        ) -> super::Result<()> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if new_len < state.len() {
                state.truncate(new_len);
            }
            Ok(())
        }

        fn forward_logits(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<Vec<f32>>> {
            self.advance_state(request_id, tokens, start_pos)
        }

        fn forward_tokens_greedy(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<u32>> {
            self.greedy_calls.push(tokens.to_vec());
            let rows = self.advance_state(request_id, tokens, start_pos)?;
            self.record_miss_cycle();
            Ok(rows
                .iter()
                .map(|row| crate::sampling::sample_greedy(row))
                .collect())
        }

        fn forward_verify_batch(
            &mut self,
            requests: &[(RequestId, Vec<u32>, usize)],
        ) -> super::Result<Vec<Vec<Vec<f32>>>> {
            self.verify_calls.push(requests.to_vec());
            self.record_miss_cycle();
            let mut out = Vec::with_capacity(requests.len());
            for (id, tokens, start_pos) in requests {
                out.push(self.advance_state(*id, tokens, *start_pos)?);
            }
            Ok(out)
        }

        fn forward_verify_batch_greedy(
            &mut self,
            requests: &[(RequestId, Vec<u32>, usize)],
        ) -> super::Result<Vec<Vec<u32>>> {
            self.greedy_verify_calls.push(requests.to_vec());
            let logits = self.forward_verify_batch(requests)?;
            Ok(logits
                .iter()
                .map(|rows| {
                    rows.iter()
                        .map(|row| crate::sampling::sample_greedy(row))
                        .collect()
                })
                .collect())
        }

        fn supports_greedy_tokens(&self) -> bool {
            true
        }

        fn is_offloaded(&self) -> bool {
            self.offloaded
        }

        fn total_decode_miss_experts(&self) -> u64 {
            self.miss_experts
        }

        fn propose_dspark(
            &mut self,
            request_id: RequestId,
            anchor: u32,
            max_draft: usize,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(Some(self.proposal(request_id, anchor, max_draft)))
        }

        fn propose_dspark_with_mode(
            &mut self,
            request_id: RequestId,
            anchor: u32,
            max_draft: usize,
            _need_probs: bool,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(Some(self.proposal(request_id, anchor, max_draft)))
        }
    }

    fn miss_test_scheduler(max_concurrent: usize) -> SchedulerConfig {
        SchedulerConfig {
            max_concurrent_requests: max_concurrent,
            max_batch_rows: 16,
            prefill_chunk_size: 8,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        }
    }

    fn miss_test_spec() -> SpecConfig {
        SpecConfig {
            enabled: true,
            max_draft_tokens: 5,
            use_context_copy: false,
            use_tree_verify: false,
            confidence_threshold: 0.0,
        }
    }

    struct PrefixCachingBackend {
        vocab: usize,
        states: HashMap<RequestId, Vec<u32>>,
        prefix_store: PrefixKvStore,
        forward_calls: Vec<(RequestId, Vec<u32>, usize)>,
    }

    impl PrefixCachingBackend {
        fn new(vocab: usize, budget_mb: usize) -> Self {
            Self {
                vocab,
                states: HashMap::new(),
                prefix_store: PrefixKvStore::with_budget_mb(budget_mb),
                forward_calls: Vec::new(),
            }
        }

        fn advance_state(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
        ) -> super::Result<Vec<Vec<f32>>> {
            let vocab = self.vocab;
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if start_pos == 0 {
                state.clear();
            } else if state.len() > start_pos {
                state.truncate(start_pos);
            } else if state.len() < start_pos {
                return Err(EngineError::Generation(format!(
                    "start_pos {start_pos} exceeds cached length {}",
                    state.len()
                )));
            }
            let mut rows = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                state.push(tok);
                rows.push(mock_logits(state, vocab));
            }
            Ok(rows)
        }
    }

    impl ModelBackend for PrefixCachingBackend {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn create_kv_cache(
            &mut self,
            request_id: RequestId,
            _max_seq_len: usize,
        ) -> super::Result<()> {
            self.states.insert(request_id, Vec::new());
            Ok(())
        }

        fn drop_kv_cache(&mut self, request_id: RequestId) {
            self.states.remove(&request_id);
        }

        fn rollback_kv_cache(
            &mut self,
            request_id: RequestId,
            new_len: usize,
        ) -> super::Result<()> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if new_len < state.len() {
                state.truncate(new_len);
            }
            Ok(())
        }

        fn forward_logits(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<Vec<f32>>> {
            self.forward_calls
                .push((request_id, tokens.to_vec(), start_pos));
            self.advance_state(request_id, tokens, start_pos)
        }

        fn propose_dspark(
            &mut self,
            _request_id: RequestId,
            _anchor: u32,
            _max_draft: usize,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(None)
        }

        fn try_restore_prefix(
            &mut self,
            request_id: RequestId,
            prompt_tokens: &[u32],
        ) -> super::Result<usize> {
            let Some((matched, idx)) = self.prefix_store.lookup(prompt_tokens) else {
                return Ok(0);
            };
            let Some(snapshot) = self.prefix_store.snapshot(idx) else {
                return Ok(0);
            };
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            state.clear();
            state.extend_from_slice(&snapshot.tokens[..matched]);
            Ok(matched)
        }

        fn save_prefix_snapshot(&mut self, request_id: RequestId, tokens: &[u32]) {
            let Some(state) = self.states.get(&request_id) else {
                return;
            };
            if state.len() != tokens.len() {
                return;
            }
            let snapshot = PrefixKvSnapshot {
                tokens: tokens.to_vec(),
                layers: Vec::new(),
                engram_history: Vec::new(),
                token_history: state.clone(),
                dspark_cache: None,
            };
            self.prefix_store.insert(snapshot);
        }

        fn prefix_cache_enabled(&self) -> bool {
            true
        }
    }

    #[test]
    fn multi_turn_prefix_cache_restores_full_history_and_matches_uncached() {
        let vocab = 64usize;
        let prompt_a: Vec<u32> = (1..=24u32).map(|i| i % vocab as u32).collect();
        let suffix_b: Vec<u32> = vec![7, 11, 13, 17, 19];
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 6,
            ..SamplingParams::default()
        };
        let scheduler = SchedulerConfig {
            max_concurrent_requests: 2,
            max_batch_rows: 16,
            prefill_chunk_size: 64,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let spec = SpecConfig {
            enabled: false,
            ..SpecConfig::default()
        };

        let mut cached_engine = InferenceEngine::with_config(
            PrefixCachingBackend::new(vocab, 64),
            None,
            scheduler.clone(),
            spec.clone(),
        );
        let turn1 = cached_engine
            .generate_blocking(&prompt_a, params.clone(), |_| {})
            .unwrap();
        let reply_r = turn1.token_ids.clone();
        assert_eq!(reply_r.len(), 6);
        let full_history: Vec<u32> = prompt_a
            .iter()
            .copied()
            .chain(reply_r.iter().copied())
            .collect();
        assert!(full_history.len() >= 16);
        assert!(
            cached_engine
                .backend()
                .prefix_store
                .stats()
                .entries
                >= 2
        );

        let mut turn2_prompt = full_history.clone();
        turn2_prompt.extend_from_slice(&suffix_b);
        cached_engine.backend_mut().forward_calls.clear();
        let turn2_cached = cached_engine
            .generate_blocking(&turn2_prompt, params.clone(), |_| {})
            .unwrap();

        assert_eq!(turn2_cached.stats.prompt_tokens, turn2_prompt.len());
        assert_eq!(turn2_cached.stats.cached_tokens, full_history.len());
        let first_call = cached_engine
            .backend()
            .forward_calls
            .first()
            .expect("turn 2 should prefill");
        assert_eq!(first_call.1, suffix_b);
        assert_eq!(first_call.2, full_history.len());

        let mut uncached_engine = InferenceEngine::with_config(
            PrefixCachingBackend::new(vocab, 0),
            None,
            scheduler,
            spec,
        );
        let uncached_turn1 = uncached_engine
            .generate_blocking(&prompt_a, params.clone(), |_| {})
            .unwrap();
        assert_eq!(uncached_turn1.token_ids, reply_r);
        let uncached_turn2 = uncached_engine
            .generate_blocking(&turn2_prompt, params.clone(), |_| {})
            .unwrap();
        assert_eq!(uncached_turn2.stats.cached_tokens, 0);
        assert_eq!(turn2_cached.token_ids, uncached_turn2.token_ids);
    }

    #[test]
    fn concurrent_spec_requests_verify_in_one_batched_call_and_match_sequential() {
        let vocab = 32usize;
        let prompts = vec![vec![1u32, 2, 3], vec![4u32, 5, 6]];
        let base_sched = SchedulerConfig {
            max_concurrent_requests: 2,
            max_batch_rows: 16,
            prefill_chunk_size: 8,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let spec = SpecConfig {
            enabled: true,
            max_draft_tokens: 2,
            use_context_copy: false,
            use_tree_verify: false,
            confidence_threshold: 0.0,
        };
        let mut fused_engine = InferenceEngine::with_config(
            SpecBatchRecordingBackend::new(vocab),
            None,
            base_sched.clone(),
            spec.clone(),
        );
        let mut seq_engine = InferenceEngine::with_config(
            SpecBatchRecordingBackend::new(vocab),
            None,
            SchedulerConfig {
                max_concurrent_requests: 1,
                ..base_sched.clone()
            },
            spec,
        );
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 4,
            ..SamplingParams::default()
        };
        let fused_ids: Vec<RequestId> = prompts
            .iter()
            .map(|p| {
                fused_engine.enqueue(
                    p.clone(),
                    Vec::<bf_cache::ImageSpan>::new(),
                    params.clone(),
                )
            })
            .collect();
        let seq_ids: Vec<RequestId> = prompts
            .iter()
            .map(|p| {
                seq_engine.enqueue(
                    p.clone(),
                    Vec::<bf_cache::ImageSpan>::new(),
                    params.clone(),
                )
            })
            .collect();

        let mut fused_tokens: HashMap<RequestId, Vec<u32>> = HashMap::new();
        while fused_engine.scheduler().num_requests() > 0 {
            for delta in fused_engine.step_all().unwrap() {
                fused_tokens
                    .entry(delta.request_id)
                    .or_default()
                    .extend_from_slice(&delta.token_ids);
            }
        }
        let mut seq_tokens: HashMap<RequestId, Vec<u32>> = HashMap::new();
        while seq_engine.scheduler().num_requests() > 0 {
            for delta in seq_engine.step_all().unwrap() {
                seq_tokens
                    .entry(delta.request_id)
                    .or_default()
                    .extend_from_slice(&delta.token_ids);
            }
        }

        let calls = &fused_engine.backend().verify_calls;
        assert!(
            calls.iter().any(|call| call.len() == 2),
            "expected a single ragged verify call for both spec requests, got {calls:?}"
        );
        assert!(
            seq_engine.backend().verify_calls.is_empty(),
            "single-stream spec path should use forward_logits"
        );
        for (idx, (&fid, &sid)) in
            fused_ids.iter().zip(seq_ids.iter()).enumerate()
        {
            let fused = fused_tokens.get(&fid).cloned().unwrap_or_default();
            let seq = seq_tokens.get(&sid).cloned().unwrap_or_default();
            assert_eq!(fused.len(), 4, "request {idx} generated token count");
            assert_eq!(fused, seq, "request {idx} tokens differ");
        }
    }

    #[test]
    fn concurrent_spec_odd_and_even_requests_partial_rollback_match_sequential() {
        let vocab = 32usize;
        // Different prompt lengths: 3 (odd) and 4 (even), so partial-acceptance
        // rollback targets land on opposite parity boundaries.
        let prompts = vec![vec![1u32, 2, 3], vec![4u32, 5, 6, 7]];
        let base_sched = SchedulerConfig {
            max_concurrent_requests: 2,
            max_batch_rows: 16,
            prefill_chunk_size: 8,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let spec = SpecConfig {
            enabled: true,
            max_draft_tokens: 3,
            use_context_copy: false,
            use_tree_verify: false,
            confidence_threshold: 0.0,
        };
        let mut fused_engine = InferenceEngine::with_config(
            SpecBatchRecordingBackend::new(vocab),
            None,
            base_sched.clone(),
            spec.clone(),
        );
        let mut seq_engine = InferenceEngine::with_config(
            SpecBatchRecordingBackend::new(vocab),
            None,
            SchedulerConfig {
                max_concurrent_requests: 1,
                ..base_sched.clone()
            },
            spec,
        );
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 6,
            ..SamplingParams::default()
        };
        let fused_ids: Vec<RequestId> = prompts
            .iter()
            .map(|p| {
                fused_engine.enqueue(
                    p.clone(),
                    Vec::<bf_cache::ImageSpan>::new(),
                    params.clone(),
                )
            })
            .collect();
        let seq_ids: Vec<RequestId> = prompts
            .iter()
            .map(|p| {
                seq_engine.enqueue(
                    p.clone(),
                    Vec::<bf_cache::ImageSpan>::new(),
                    params.clone(),
                )
            })
            .collect();

        let mut fused_tokens: HashMap<RequestId, Vec<u32>> = HashMap::new();
        while fused_engine.scheduler().num_requests() > 0 {
            for delta in fused_engine.step_all().unwrap() {
                fused_tokens
                    .entry(delta.request_id)
                    .or_default()
                    .extend_from_slice(&delta.token_ids);
            }
        }
        let mut seq_tokens: HashMap<RequestId, Vec<u32>> = HashMap::new();
        while seq_engine.scheduler().num_requests() > 0 {
            for delta in seq_engine.step_all().unwrap() {
                seq_tokens
                    .entry(delta.request_id)
                    .or_default()
                    .extend_from_slice(&delta.token_ids);
            }
        }

        let calls = &fused_engine.backend().verify_calls;
        assert!(
            calls.iter().any(|call| call.len() == 2),
            "expected a single ragged verify call for both spec requests, got {calls:?}"
        );
        // Every verify round partially accepts (1 of 3 drafts) and rolls back.
        let rollbacks = &fused_engine.backend().rollbacks;
        for (idx, &id) in fused_ids.iter().enumerate() {
            let lens: Vec<usize> = rollbacks
                .iter()
                .filter_map(|&(rid, len)| (rid == id).then_some(len))
                .collect();
            assert!(
                !lens.is_empty(),
                "request {idx} never triggered partial rollback"
            );
            if idx == 0 {
                assert!(
                    lens.iter().all(|len| len % 2 == 1),
                    "odd prompt rollback lengths must stay odd: {lens:?}"
                );
            } else {
                assert!(
                    lens.iter().all(|len| len % 2 == 0),
                    "even prompt rollback lengths must stay even: {lens:?}"
                );
            }
        }
        for (idx, (&fid, &sid)) in
            fused_ids.iter().zip(seq_ids.iter()).enumerate()
        {
            let fused = fused_tokens.get(&fid).cloned().unwrap_or_default();
            let seq = seq_tokens.get(&sid).cloned().unwrap_or_default();
            assert_eq!(fused.len(), 6, "request {idx} generated token count");
            assert_eq!(fused, seq, "request {idx} tokens differ");
        }
    }

    #[test]
    fn miss_aware_depth_trims_marginal_batched_verify_and_keeps_high_confidence() {
        let vocab = 32usize;
        // Under the default 0.045 hot slope this plans depth 5 (6 verify rows
        // per request); with the cold-miss 0.08 slope it trims to depth 4.
        let marginal = vec![0.817, 0.819, 0.703, 0.593, 0.48];
        let high = vec![0.97, 0.96, 0.95, 0.93, 0.90];
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 8,
            ..SamplingParams::default()
        };

        let mut engine = InferenceEngine::with_config(
            MissReportingBackend::new(vocab, marginal.clone(), 200, 1, true),
            None,
            miss_test_scheduler(2),
            miss_test_spec(),
        );
        let id_marginal = engine.enqueue(
            [1u32, 2, 3],
            Vec::<bf_cache::ImageSpan>::new(),
            params.clone(),
        );
        let id_high = engine.enqueue(
            [4u32, 5, 6],
            Vec::<bf_cache::ImageSpan>::new(),
            params.clone(),
        );
        {
            let backend = engine.backend_mut();
            backend
                .per_request_confidences
                .insert(id_marginal, marginal);
            backend
                .per_request_confidences
                .insert(id_high, high.clone());
        }
        engine.step_all().unwrap(); // prefill both requests
        engine.step_all().unwrap(); // first speculative verify at base slope
        assert!(engine.miss_depth_tracker().ema_misses() > 10.0);
        {
            let calls = &engine.backend().verify_calls;
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].len(), 2);
            let total: usize = calls[0].iter().map(|(_, t, _)| t.len()).sum();
            assert_eq!(
                total, 12,
                "marginal tail should start at depth 5 per request: {calls:?}"
            );
            let greedy_calls = &engine.backend().greedy_verify_calls;
            assert_eq!(greedy_calls.len(), 1);
            assert_eq!(greedy_calls[0].len(), 2);
        }
        engine.step_all().unwrap(); // second verify uses miss-adjusted slope
        {
            let calls = &engine.backend().verify_calls;
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[1].len(), 2);
            let trimmed: usize =
                calls[1].iter().map(|(_, t, _)| t.len()).sum();
            assert_eq!(
                trimmed, 11,
                "cold misses should trim the marginal request 5 -> 4 and keep \
                 the high-confidence request full: {calls:?}"
            );
            let rows_for = |request_id: RequestId| {
                calls[1]
                    .iter()
                    .find(|(id, _, _)| *id == request_id)
                    .map(|(_, tokens, _)| tokens.len())
                    .unwrap_or(0)
            };
            assert_eq!(rows_for(id_marginal), 5);
            assert_eq!(rows_for(id_high), 6);
            let greedy_calls = &engine.backend().greedy_verify_calls;
            assert_eq!(greedy_calls.len(), 2);
            assert_eq!(greedy_calls[1].len(), 2);
        }

        // High-confidence drafts keep their full depth under the same misses.
        let mut high_engine = InferenceEngine::with_config(
            MissReportingBackend::new(vocab, high, 200, 1, true),
            None,
            miss_test_scheduler(2),
            miss_test_spec(),
        );
        for prompt in [[1u32, 2, 3], [4, 5, 6]] {
            high_engine.enqueue(
                prompt,
                Vec::<bf_cache::ImageSpan>::new(),
                params.clone(),
            );
        }
        high_engine.step_all().unwrap();
        high_engine.step_all().unwrap();
        let first_rows: Vec<usize> = high_engine.backend().verify_calls[0]
            .iter()
            .map(|(_, t, _)| t.len())
            .collect();
        assert!(
            first_rows.iter().all(|&n| n > 4),
            "expected full high-confidence depth: {first_rows:?}"
        );
        high_engine.step_all().unwrap();
        let second_rows: Vec<usize> = high_engine.backend().verify_calls[1]
            .iter()
            .map(|(_, t, _)| t.len())
            .collect();
        assert_eq!(
            second_rows, first_rows,
            "high-confidence depth must stay full under misses"
        );
    }

    #[test]
    fn miss_aware_depth_tracks_single_request_verify_and_recovers() {
        let vocab = 32usize;
        let backend = MissReportingBackend::new(
            vocab,
            vec![0.63, 0.72, 0.52, 0.42, 0.5],
            200,
            1,
            true,
        );
        let mut engine = InferenceEngine::with_config(
            backend,
            None,
            miss_test_scheduler(1),
            miss_test_spec(),
        );
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 600,
            ..SamplingParams::default()
        };
        engine.enqueue(
            [1u32, 2, 3],
            Vec::<bf_cache::ImageSpan>::new(),
            params,
        );
        engine.step_all().unwrap(); // prefill
        assert!(engine.backend().greedy_calls.is_empty());
        engine.step_all().unwrap(); // first single verify reports cold misses
        assert!(engine.miss_depth_tracker().ema_misses() > 10.0);
        assert_eq!(engine.backend().greedy_calls.len(), 1);
        assert_eq!(engine.backend().greedy_calls[0].len(), 5);
        engine.step_all().unwrap(); // second verify trimmed by misses
        assert_eq!(engine.backend().greedy_calls.len(), 2);
        assert_eq!(engine.backend().greedy_calls[1].len(), 4);
        while engine.scheduler().num_requests() > 0 {
            engine.step_all().unwrap();
        }
        let calls = &engine.backend().greedy_calls;
        assert!(calls.len() > 100, "expected many hot verify cycles");
        assert!(
            calls.iter().skip(40).any(|c| c.len() >= 5),
            "marginal depth should recover on hot cycles: tail={:?}",
            &calls[calls.len().saturating_sub(5)..]
        );
        assert!(
            engine.miss_depth_tracker().ema_misses() < 1e-4,
            "ema={}",
            engine.miss_depth_tracker().ema_misses()
        );
    }

    #[test]
    fn greedy_batched_verify_fuses_different_draft_depths() {
        let vocab = 32usize;
        let mut backend =
            MissReportingBackend::new(vocab, Vec::new(), 0, 0, false);
        backend.per_request_confidences.insert(
            RequestId(0),
            vec![0.97, 0.96, 0.95, 0.93, 0.90],
        );
        backend.per_request_confidences.insert(
            RequestId(1),
            vec![0.75, 0.65, 0.55, 0.45, 0.35],
        );
        let mut engine = InferenceEngine::with_config(
            backend,
            None,
            miss_test_scheduler(2),
            miss_test_spec(),
        );
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 8,
            ..SamplingParams::default()
        };
        engine.enqueue(
            [1u32, 2, 3],
            Vec::<bf_cache::ImageSpan>::new(),
            params.clone(),
        );
        engine.enqueue(
            [4u32, 5, 6],
            Vec::<bf_cache::ImageSpan>::new(),
            params,
        );
        engine.step_all().unwrap(); // prefill
        engine.step_all().unwrap(); // fused greedy verify
        let greedy_calls = &engine.backend().greedy_verify_calls;
        assert_eq!(greedy_calls.len(), 1, "expected one fused greedy verify call");
        assert_eq!(
            greedy_calls[0].len(),
            2,
            "both greedy requests must share the fused verify batch"
        );
        let lens: Vec<usize> =
            greedy_calls[0].iter().map(|(_, t, _)| t.len()).collect();
        assert_ne!(
            lens[0], lens[1],
            "requests should have different draft depths: {lens:?}"
        );
        assert_eq!(engine.backend().verify_calls.len(), 1);
        assert_eq!(engine.backend().verify_calls[0].len(), 2);
    }

    #[test]
    fn concurrent_spec_dspark_requests_use_single_batch_proposal_call() {
        let vocab = 32usize;
        let prompts = vec![vec![1u32, 2, 3], vec![4u32, 5, 6]];
        let scheduler = SchedulerConfig {
            max_concurrent_requests: 2,
            max_batch_rows: 16,
            prefill_chunk_size: 8,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let spec = SpecConfig {
            enabled: true,
            max_draft_tokens: 2,
            use_context_copy: false,
            use_tree_verify: false,
            confidence_threshold: 0.0,
        };
        let mut engine = InferenceEngine::with_config(
            SpecBatchRecordingBackend::new(vocab),
            None,
            scheduler,
            spec,
        );
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 3,
            ..SamplingParams::default()
        };
        for prompt in prompts {
            engine.enqueue(
                prompt,
                Vec::<bf_cache::ImageSpan>::new(),
                params.clone(),
            );
        }
        let mut tokens: HashMap<RequestId, Vec<u32>> = HashMap::new();
        while engine.scheduler().num_requests() > 0 {
            for delta in engine.step_all().unwrap() {
                tokens
                    .entry(delta.request_id)
                    .or_default()
                    .extend_from_slice(&delta.token_ids);
            }
        }
        let calls = &engine.backend().dspark_batch_calls;
        assert_eq!(
            calls.len(),
            1,
            "expected exactly one batched DSpark proposal call: {calls:?}"
        );
        assert_eq!(
            calls[0].len(),
            2,
            "expected both concurrent requests in one DSpark batch"
        );
        assert!(
            calls[0].iter().all(|&(_, _, max_draft, _)| max_draft == 2),
            "expected full draft budget for both requests: {calls:?}"
        );
        for (id, vals) in &tokens {
            assert_eq!(vals.len(), 3, "request {id} generated token count");
        }
    }

    #[test]
    fn hybrid_context_copy_tail_extends_full_high_conf_dspark_and_is_lossless() {
        let vocab = 32usize;
        // Earlier prompt occurrence of [15,25,26,27,28,5,6,7,8,9,10,11]
        // supplies the >=12-token suffix match needed by `for_spec_decode()`
        // while the tail keeps the pure context-copy fast path from firing
        // before DSpark (anchor 6 -> drafts [7..11] + hybrid [12,13,14]).
        let prompt = vec![
            15u32, 25, 26, 27, 28, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 25,
            26, 27, 28, 5,
        ];
        let scheduler = SchedulerConfig {
            max_concurrent_requests: 1,
            max_batch_rows: 16,
            prefill_chunk_size: 16,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let spec = SpecConfig {
            enabled: true,
            max_draft_tokens: 5,
            use_context_copy: true,
            use_tree_verify: true,
            confidence_threshold: 0.0,
        };
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 10,
            ..SamplingParams::default()
        };
        let mut spec_engine = InferenceEngine::with_config(
            HybridCopyBackend::new(vocab),
            None,
            scheduler.clone(),
            spec.clone(),
        );
        let spec_result = spec_engine
            .generate_blocking(&prompt, params.clone(), |_| {})
            .unwrap();
        let expected: Vec<u32> = (6..=15).collect();
        assert_eq!(spec_result.token_ids, expected);
        let backend = spec_engine.backend();
        assert!(
            backend
                .propose_calls
                .iter()
                .any(|&(_, anchor, max_draft)| anchor == 6 && max_draft == 5),
            "DSpark should be asked for a full 5-token draft: {:?}",
            backend.propose_calls
        );
        let expected_verify = vec![6u32, 7, 8, 9, 10, 11, 12, 13, 14];
        assert!(
            backend
                .forward_calls
                .iter()
                .any(|call| call == &expected_verify),
            "expected anchor + 5 DSpark drafts + 3 hybrid copy tokens: {:?}",
            backend.forward_calls
        );
        assert!(
            spec_result.stats.spec_stats.total_drafted >= 8,
            "hybrid extension should add 3 drafts: {:?}",
            spec_result.stats.spec_stats
        );
        assert_eq!(spec_result.stats.spec_stats.total_accepted, 8);

        let mut nonspec = spec;
        nonspec.enabled = false;
        let mut base_engine = InferenceEngine::with_config(
            HybridCopyBackend::new(vocab),
            None,
            scheduler,
            nonspec,
        );
        let base_result = base_engine
            .generate_blocking(&prompt, params, |_| {})
            .unwrap();
        assert_eq!(spec_result.token_ids, base_result.token_ids);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SparseTargetMode {
        NextOneHot,
        NextMix,
    }

    fn sparse_target_logits_row(
        last_token: u32,
        vocab: usize,
        mode: SparseTargetMode,
    ) -> Vec<f32> {
        let vocab_u32 = vocab.max(1) as u32;
        let t0 = (last_token + 1) % vocab_u32;
        let mut row = vec![f32::NEG_INFINITY; vocab.max(1)];
        row[t0 as usize] = 0.0;
        if mode == SparseTargetMode::NextMix {
            let t1 = (t0 + 1) % vocab_u32;
            row[t1 as usize] = 0.2;
        }
        row
    }

    fn sparse_support_from_dense_row(
        row: &[f32],
        params: &SamplingParams,
    ) -> (Vec<u32>, Vec<f64>) {
        let probs = crate::sampling::logits_to_probs(row, params, &[]);
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        for (token, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                ids.push(token as u32);
                weights.push(p as f64);
            }
        }
        (ids, weights)
    }

    struct StochasticSparseBackend {
        vocab: usize,
        target_mode: SparseTargetMode,
        dense_fallback: bool,
        wrong_second_draft: bool,
        states: HashMap<RequestId, Vec<u32>>,
        dense_forward_calls: Vec<(RequestId, Vec<u32>, usize)>,
        stochastic_forward_calls: Vec<(RequestId, Vec<u32>, usize, bool)>,
        stochastic_batch_forward_calls:
            Vec<Vec<(RequestId, Vec<u32>, usize, bool)>>,
        stochastic_dspark_calls:
            Vec<(RequestId, u32, usize, SamplingParams, Vec<f32>)>,
        stochastic_dspark_batch_calls:
            Vec<Vec<(RequestId, u32, usize, SamplingParams, Vec<f32>)>>,
        rollbacks: Vec<(RequestId, usize)>,
    }

    impl StochasticSparseBackend {
        fn new(vocab: usize, target_mode: SparseTargetMode) -> Self {
            Self {
                vocab,
                target_mode,
                dense_fallback: false,
                wrong_second_draft: true,
                states: HashMap::new(),
                dense_forward_calls: Vec::new(),
                stochastic_forward_calls: Vec::new(),
                stochastic_batch_forward_calls: Vec::new(),
                stochastic_dspark_calls: Vec::new(),
                stochastic_dspark_batch_calls: Vec::new(),
                rollbacks: Vec::new(),
            }
        }

        fn with_dense_fallback(mut self, dense_fallback: bool) -> Self {
            self.dense_fallback = dense_fallback;
            self
        }

        fn with_wrong_second_draft(
            mut self,
            wrong_second_draft: bool,
        ) -> Self {
            self.wrong_second_draft = wrong_second_draft;
            self
        }

        fn advance_state(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
        ) -> super::Result<Vec<Vec<f32>>> {
            let vocab = self.vocab;
            let mode = self.target_mode;
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if start_pos == 0 {
                state.clear();
            } else if state.len() > start_pos {
                state.truncate(start_pos);
            } else if state.len() < start_pos {
                return Err(EngineError::Generation(format!(
                    "start_pos {start_pos} exceeds cached length {}",
                    state.len()
                )));
            }
            let mut rows = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                state.push(tok);
                let last = *state.last().unwrap_or(&0);
                rows.push(sparse_target_logits_row(last, vocab, mode));
            }
            Ok(rows)
        }

        fn stochastic_proposal(
            &self,
            anchor: u32,
            max_draft: usize,
        ) -> (Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>) {
            let vocab = self.vocab.max(1) as u32;
            let mut tokens = Vec::with_capacity(max_draft);
            let mut q_ids = Vec::with_capacity(max_draft);
            let mut q_probs = Vec::with_capacity(max_draft);
            let mut prev = anchor;
            for i in 0..max_draft {
                let next = (prev + 1) % vocab;
                let chosen = if self.wrong_second_draft && i == 1 {
                    (next + 3) % vocab
                } else {
                    next
                };
                let alt = (chosen + 1) % vocab;
                let (first_p, alt_p) = match self.target_mode {
                    SparseTargetMode::NextOneHot => (0.7f64, 0.3f64),
                    SparseTargetMode::NextMix => (0.3f64, 0.7f64),
                };
                tokens.push(chosen);
                q_ids.push(vec![chosen, alt]);
                q_probs.push(vec![first_p, alt_p]);
                prev = chosen;
            }
            let confidences = vec![0.97f32; max_draft];
            (
                tokens,
                bf_spec::SparseDraftQ::new(q_ids, q_probs),
                confidences,
            )
        }

        fn sparse_result_from_rows(
            &self,
            rows: Vec<Vec<f32>>,
            params: &SamplingParams,
        ) -> StochasticVerifyOutput {
            if self.dense_fallback {
                return StochasticVerifyOutput::Dense(rows);
            }
            let mut ids = Vec::with_capacity(rows.len());
            let mut probs = Vec::with_capacity(rows.len());
            for row in &rows {
                let (row_ids, row_probs) =
                    sparse_support_from_dense_row(row, params);
                ids.push(row_ids);
                probs.push(row_probs);
            }
            StochasticVerifyOutput::Sparse(bf_spec::SparseTargetP::new(
                ids, probs,
            ))
        }
    }

    impl ModelBackend for StochasticSparseBackend {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn create_kv_cache(
            &mut self,
            request_id: RequestId,
            _max_seq_len: usize,
        ) -> super::Result<()> {
            self.states.insert(request_id, Vec::new());
            Ok(())
        }

        fn drop_kv_cache(&mut self, request_id: RequestId) {
            self.states.remove(&request_id);
        }

        fn rollback_kv_cache(
            &mut self,
            request_id: RequestId,
            new_len: usize,
        ) -> super::Result<()> {
            self.rollbacks.push((request_id, new_len));
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if new_len < state.len() {
                state.truncate(new_len);
            }
            Ok(())
        }

        fn forward_logits(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<Vec<f32>>> {
            self.dense_forward_calls
                .push((request_id, tokens.to_vec(), start_pos));
            self.advance_state(request_id, tokens, start_pos)
        }

        fn forward_prefill_ced_with_lookahead(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            _next_tokens: Option<&[u32]>,
            start_pos: usize,
            _capture_dspark: bool,
            _skip_decoder: bool,
        ) -> super::Result<Option<Vec<f32>>> {
            let rows = self.advance_state(request_id, tokens, start_pos)?;
            Ok(rows.last().cloned())
        }

        fn propose_dspark(
            &mut self,
            _request_id: RequestId,
            _anchor: u32,
            _max_draft: usize,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(None)
        }

        fn supports_stochastic_sparse(&self) -> bool {
            true
        }

        fn propose_dspark_stochastic(
            &mut self,
            request_id: RequestId,
            anchor: u32,
            max_draft: usize,
            params: &SamplingParams,
            uniforms: &[f32],
        ) -> super::Result<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>>
        {
            self.stochastic_dspark_calls.push((
                request_id,
                anchor,
                max_draft,
                params.clone(),
                uniforms.to_vec(),
            ));
            Ok(Some(self.stochastic_proposal(anchor, max_draft)))
        }

        fn propose_dspark_stochastic_batch(
            &mut self,
            requests: &[(RequestId, u32, usize, SamplingParams, Vec<f32>)],
        ) -> super::Result<
            Vec<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>>,
        > {
            self.stochastic_dspark_batch_calls
                .push(requests.to_vec());
            let mut out = Vec::with_capacity(requests.len());
            for (_, anchor, max_draft, _, _) in requests {
                out.push(Some(self.stochastic_proposal(*anchor, *max_draft)));
            }
            Ok(out)
        }

        fn forward_tokens_stochastic_sparse(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            capture_dspark: bool,
            params: &SamplingParams,
        ) -> super::Result<StochasticVerifyOutput> {
            self.stochastic_forward_calls.push((
                request_id,
                tokens.to_vec(),
                start_pos,
                capture_dspark,
            ));
            let rows = self.advance_state(request_id, tokens, start_pos)?;
            Ok(self.sparse_result_from_rows(rows, params))
        }

        fn forward_verify_batch_stochastic_sparse(
            &mut self,
            requests: &[(RequestId, Vec<u32>, usize, bool, SamplingParams)],
        ) -> super::Result<Vec<StochasticVerifyOutput>> {
            self.stochastic_batch_forward_calls.push(
                requests
                    .iter()
                    .map(|(id, tokens, start_pos, capture, _)| {
                        (*id, tokens.clone(), *start_pos, *capture)
                    })
                    .collect(),
            );
            let mut out = Vec::with_capacity(requests.len());
            for (id, tokens, start_pos, _, params) in requests {
                let rows =
                    self.advance_state(*id, tokens, *start_pos)?;
                out.push(self.sparse_result_from_rows(rows, params));
            }
            Ok(out)
        }
    }

    fn sparse_test_scheduler(max_concurrent: usize) -> SchedulerConfig {
        SchedulerConfig {
            max_concurrent_requests: max_concurrent,
            max_batch_rows: 16,
            prefill_chunk_size: 8,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        }
    }

    fn sparse_test_spec(max_draft_tokens: usize) -> SpecConfig {
        SpecConfig {
            enabled: true,
            max_draft_tokens,
            use_context_copy: false,
            use_tree_verify: false,
            confidence_threshold: 0.0,
        }
    }

    #[test]
    fn single_request_stochastic_sparse_dspark_uses_sparse_verify_and_rolls_back()
    {
        let vocab = 32usize;
        let mut engine = InferenceEngine::with_config(
            StochasticSparseBackend::new(
                vocab,
                SparseTargetMode::NextOneHot,
            ),
            None,
            sparse_test_scheduler(1),
            sparse_test_spec(2),
        );
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            max_tokens: 5,
            seed: Some(7),
            ..SamplingParams::default()
        };
        let result = engine
            .generate_blocking(vec![1u32, 2, 3], params, |_| {})
            .unwrap();
        let id = result.request_id;
        assert_eq!(result.token_ids, vec![4, 5, 6, 7, 8]);

        let backend = engine.backend();
        assert!(
            backend.dense_forward_calls.is_empty(),
            "dense logits must not be read when Sparse is returned: {:?}",
            backend.dense_forward_calls
        );
        assert_eq!(backend.stochastic_dspark_calls.len(), 2);
        assert_eq!(backend.stochastic_dspark_calls[0].1, 4);
        assert_eq!(backend.stochastic_dspark_calls[0].2, 2);
        assert_eq!(backend.stochastic_dspark_calls[0].4.len(), 2);
        assert!(
            backend.stochastic_dspark_calls[0]
                .4
                .iter()
                .all(|u| (0.0..1.0).contains(u))
        );
        assert_eq!(backend.stochastic_dspark_calls[1].1, 6);
        assert_eq!(
            backend.stochastic_forward_calls,
            vec![
                (id, vec![4u32, 5, 9], 3, true),
                (id, vec![6u32, 7, 11], 5, true),
            ]
        );
        assert_eq!(backend.rollbacks, vec![(id, 5), (id, 7)]);
        assert_eq!(result.stats.spec_stats.total_rounds, 2);
        assert_eq!(result.stats.spec_stats.total_drafted, 4);
        assert_eq!(result.stats.spec_stats.total_accepted, 2);
    }

    #[test]
    fn single_request_stochastic_hybrid_dspark_context_copy_pushes_one_hot_rows()
    {
        let vocab = 32usize;
        let prompt = vec![
            15u32, 25, 26, 27, 28, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 25,
            26, 27, 28, 5,
        ];
        let scheduler = SchedulerConfig {
            max_concurrent_requests: 1,
            max_batch_rows: 16,
            prefill_chunk_size: 16,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let spec = SpecConfig {
            enabled: true,
            max_draft_tokens: 5,
            use_context_copy: true,
            use_tree_verify: true,
            confidence_threshold: 0.0,
        };
        let backend = StochasticSparseBackend::new(
            vocab,
            SparseTargetMode::NextOneHot,
        )
        .with_wrong_second_draft(false);
        let mut engine = InferenceEngine::with_config(
            backend, None, scheduler, spec,
        );
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            max_tokens: 10,
            seed: Some(3),
            ..SamplingParams::default()
        };
        let result = engine
            .generate_blocking(&prompt, params, |_| {})
            .unwrap();
        let expected: Vec<u32> = (6..=15).collect();
        assert_eq!(result.token_ids, expected);
        let backend = engine.backend();
        assert!(
            backend.dense_forward_calls.iter().all(|(_, tokens, _)| {
                tokens.as_slice() == [15u32]
            }),
            "stochastic sparse verify must not fall back to dense logits; \
             only the finish-snapshot tail token may call forward_logits: {:?}",
            backend.dense_forward_calls
        );
        assert_eq!(backend.stochastic_forward_calls.len(), 1);
        assert_eq!(
            backend.stochastic_forward_calls[0].1,
            vec![6u32, 7, 8, 9, 10, 11, 12, 13, 14]
        );
        assert_eq!(result.stats.spec_stats.total_drafted, 8);
        assert_eq!(result.stats.spec_stats.total_accepted, 8);
    }

    #[test]
    fn append_hybrid_copy_extra_appends_explicit_one_hot_sparse_rows() {
        let mut tokens = vec![5u32, 9];
        let mut sparse_q = Some(bf_spec::SparseDraftQ::new(
            vec![vec![5, 6], vec![9, 10]],
            vec![vec![0.7, 0.3], vec![0.7, 0.3]],
        ));
        append_hybrid_copy_extra(
            &mut tokens,
            &mut sparse_q,
            &[12, 13, 14],
            true,
        );
        assert_eq!(tokens, vec![5, 9, 12, 13, 14]);
        let sparse_q = sparse_q.expect("sparse q must remain present");
        assert_eq!(sparse_q.len(), 5);
        assert_eq!(sparse_q.probs.len(), 5);
        for (row, &tok) in [12u32, 13, 14].iter().enumerate() {
            assert_eq!(sparse_q.ids[row + 2], vec![tok]);
            assert_eq!(sparse_q.probs[row + 2], vec![1.0]);
        }
    }

    #[test]
    fn expand_sparse_draft_q_to_dense_matches_sparse_rows() {
        let dense = expand_sparse_draft_q_to_dense(&[1, 2, 3], None, 4);
        assert_eq!(dense.len(), 3);
        assert_eq!(dense[0], vec![0.0, 1.0, 0.0, 0.0]);
        assert_eq!(dense[1], vec![0.0, 0.0, 1.0, 0.0]);
        assert_eq!(dense[2], vec![0.0, 0.0, 0.0, 1.0]);

        let sparse_q = bf_spec::SparseDraftQ::new(
            vec![vec![1, 3], vec![], vec![2]],
            vec![vec![0.25, 0.75], vec![], vec![1.5]],
        );
        let dense =
            expand_sparse_draft_q_to_dense(&[1, 2, 3], Some(&sparse_q), 4);
        assert_eq!(dense[0], vec![0.0, 0.25, 0.0, 0.75]);
        // Empty sparse row falls back to one-hot at the drafted token.
        assert_eq!(dense[1], vec![0.0, 0.0, 1.0, 0.0]);
        // Sparse row probs are renormalized.
        assert_eq!(dense[2], vec![0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn single_request_stochastic_dense_fallback_is_lossless() {
        let vocab = 32usize;
        let prompt = vec![1u32, 2, 3];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            max_tokens: 6,
            seed: Some(123),
            ..SamplingParams::default()
        };
        let scheduler = sparse_test_scheduler(1);
        let spec = sparse_test_spec(2);

        let mut sparse_engine = InferenceEngine::with_config(
            StochasticSparseBackend::new(vocab, SparseTargetMode::NextMix)
                .with_wrong_second_draft(false),
            None,
            scheduler.clone(),
            spec.clone(),
        );
        let sparse_result = sparse_engine
            .generate_blocking(&prompt, params.clone(), |_| {})
            .unwrap();

        let mut dense_engine = InferenceEngine::with_config(
            StochasticSparseBackend::new(vocab, SparseTargetMode::NextMix)
                .with_wrong_second_draft(false)
                .with_dense_fallback(true),
            None,
            scheduler,
            spec,
        );
        let dense_result = dense_engine
            .generate_blocking(&prompt, params, |_| {})
            .unwrap();

        assert_eq!(dense_result.token_ids, sparse_result.token_ids);
        assert_eq!(
            dense_result.stats.spec_stats.total_rounds,
            sparse_result.stats.spec_stats.total_rounds
        );
        assert_eq!(
            dense_result.stats.spec_stats.total_drafted,
            sparse_result.stats.spec_stats.total_drafted
        );
        assert_eq!(
            dense_result.stats.spec_stats.total_accepted,
            sparse_result.stats.spec_stats.total_accepted
        );
        assert!(sparse_result.stats.spec_stats.total_drafted > 0);
        assert_eq!(
            sparse_result.stats.spec_stats.total_accepted,
            sparse_result.stats.spec_stats.total_drafted
        );
        assert!(dense_engine.backend().dense_forward_calls.is_empty());
        assert!(!dense_engine.backend().stochastic_forward_calls.is_empty());
        assert!(sparse_engine.backend().dense_forward_calls.is_empty());
        assert!(!sparse_engine.backend().stochastic_forward_calls.is_empty());
    }

    #[test]
    fn batched_stochastic_sparse_dspark_uses_batch_proposal_and_sparse_verify()
    {
        let vocab = 32usize;
        let mut engine = InferenceEngine::with_config(
            StochasticSparseBackend::new(
                vocab,
                SparseTargetMode::NextOneHot,
            ),
            None,
            sparse_test_scheduler(2),
            sparse_test_spec(2),
        );
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            max_tokens: 4,
            seed: Some(5),
            ..SamplingParams::default()
        };
        let id0 = engine.enqueue(
            vec![1u32, 2, 3],
            Vec::<bf_cache::ImageSpan>::new(),
            params.clone(),
        );
        let id1 = engine.enqueue(
            vec![10u32, 11, 12],
            Vec::<bf_cache::ImageSpan>::new(),
            params,
        );
        let mut tokens: HashMap<RequestId, Vec<u32>> = HashMap::new();
        while engine.scheduler().num_requests() > 0 {
            for delta in engine.step_all().unwrap() {
                tokens
                    .entry(delta.request_id)
                    .or_default()
                    .extend_from_slice(&delta.token_ids);
            }
        }
        assert_eq!(tokens.get(&id0), Some(&vec![4u32, 5, 6, 7]));
        assert_eq!(tokens.get(&id1), Some(&vec![13u32, 14, 15, 16]));

        let backend = engine.backend();
        assert!(
            backend.dense_forward_calls.is_empty(),
            "batched sparse verify must not read dense logits: {:?}",
            backend.dense_forward_calls
        );
        assert!(
            backend.stochastic_dspark_calls.is_empty(),
            "batched stochastic drafting should use propose_dspark_stochastic_batch"
        );
        let dspark_calls = &backend.stochastic_dspark_batch_calls;
        assert!(!dspark_calls.is_empty());
        assert!(dspark_calls.iter().all(|call| call.len() == 2));
        assert!(dspark_calls.iter().all(|call| {
            call.iter().all(
                |(_, _, max_draft, _, uniforms)| {
                    *max_draft == 2 && uniforms.len() == 2
                },
            )
        }));
        let verify_calls = &backend.stochastic_batch_forward_calls;
        assert!(!verify_calls.is_empty());
        assert!(verify_calls.iter().all(|call| call.len() == 2));
        assert!(verify_calls.iter().all(|call| {
            call.iter().all(|(_, tokens, _, capture)| {
                *capture && tokens.len() == 3
            })
        }));
        for id in [id0, id1] {
            assert!(
                backend.rollbacks.iter().any(|&(rid, _)| rid == id),
                "request {id} should roll back rejected draft tokens: {:?}",
                backend.rollbacks
            );
        }
    }

    #[test]
    fn mixed_sparse_and_cpu_fallback_rows_match_full_dense_verification() {
        let vocab = 6usize;
        let logits_rows: Vec<Vec<f32>> = vec![
            vec![2.0, 1.0, -1.0, f32::NEG_INFINITY, 0.5, -2.0],
            vec![0.1, 3.0, 0.2, 0.4, -0.5, 0.0],
            vec![-1.0, 0.0, 2.5, 1.5, 0.3, f32::NEG_INFINITY],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
        ];
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 0.95,
            top_k: Some(5),
            min_p: Some(0.01),
            ..SamplingParams::default()
        };
        let expected_rows: Vec<(Vec<u32>, Vec<f64>)> = logits_rows
            .iter()
            .map(|row| sparse_support_from_dense_row(row, &params))
            .collect();
        let expected_ids: Vec<Vec<u32>> =
            expected_rows.iter().map(|(ids, _)| ids.clone()).collect();
        let expected_probs: Vec<Vec<f64>> = expected_rows
            .iter()
            .map(|(_, probs)| probs.clone())
            .collect();
        let expected =
            bf_spec::SparseTargetP::new(expected_ids, expected_probs);

        // Rows 0, 2, 3 came from the GPU exact sparse extraction; row 1 was
        // flagged non-exact and must be reconstructed exactly from host
        // logits without copying the other rows.
        let sparse = bf_models::deepseek_v41::SparseTargetRows {
            ids: vec![
                expected.ids[0].clone(),
                vec![0],
                expected.ids[2].clone(),
                expected.ids[3].clone(),
            ],
            probs: vec![
                expected.probs[0].clone(),
                vec![1.0],
                expected.probs[2].clone(),
                expected.probs[3].clone(),
            ],
            exact_flags: vec![true, false, true, true],
        };
        let mut logits_bytes = Vec::with_capacity(4 * vocab * 4);
        for row in &logits_rows {
            for &value in row {
                logits_bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let (merged, cpu_rows) = merge_sparse_rows_with_cpu_fallback(
            &sparse,
            0,
            4,
            vocab,
            &logits_bytes,
            &params,
        )
        .expect("mixed exact/non-exact rows should merge losslessly");
        assert_eq!(cpu_rows, 1);
        assert_eq!(merged, expected);

        // Sub-range merge (ragged batch request starting at row 1) applies the
        // same per-row exact/CPU policy with the correct row offset.
        let (sub_merged, sub_cpu_rows) = merge_sparse_rows_with_cpu_fallback(
            &sparse,
            1,
            2,
            vocab,
            &logits_bytes,
            &params,
        )
        .expect("row range with one exact and one fallback row should merge");
        assert_eq!(sub_cpu_rows, 1);
        assert_eq!(sub_merged.ids, expected.ids[1..3].to_vec());
        assert_eq!(sub_merged.probs, expected.probs[1..3].to_vec());

        let draft_tokens = vec![2u32, 4, 1];
        let draft_q = bf_spec::SparseDraftQ::new(
            vec![vec![2, 0], vec![4, 1], vec![1, 3]],
            vec![vec![0.6, 0.4], vec![0.7, 0.3], vec![0.25, 0.75]],
        );
        let uniforms = [0.15, 0.55, 0.85];
        let bonus_uniform = 0.37;
        let sparse_outcome = bf_spec::verify_block_exact_sparse(
            &draft_tokens,
            &merged,
            Some(&draft_q),
            &uniforms,
            bonus_uniform,
        );
        let expected_outcome = bf_spec::verify_block_exact_sparse(
            &draft_tokens,
            &expected,
            Some(&draft_q),
            &uniforms,
            bonus_uniform,
        );
        assert_eq!(sparse_outcome, expected_outcome);

        let dense_p: Vec<Vec<f64>> = logits_rows
            .iter()
            .map(|row| {
                let probs =
                    crate::sampling::logits_to_probs(row, &params, &[]);
                let sum: f64 = probs.iter().map(|&p| p as f64).sum();
                probs
                    .iter()
                    .map(|&p| {
                        if sum > 0.0 { p as f64 / sum } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let dense_p_refs: Vec<&[f64]> =
            dense_p.iter().map(Vec::as_slice).collect();
        let dense_q: Vec<Vec<f64>> = draft_q
            .ids
            .iter()
            .zip(draft_q.probs.iter())
            .map(|(ids, probs)| {
                let sum: f64 =
                    probs.iter().map(|&p| p as f64).sum::<f64>().max(1e-30);
                let mut row = vec![0.0f64; vocab];
                for (&id, &p) in ids.iter().zip(probs.iter()) {
                    if let Some(slot) = row.get_mut(id as usize) {
                        *slot += p as f64 / sum;
                    }
                }
                row
            })
            .collect();
        let dense_q_refs: Vec<&[f64]> =
            dense_q.iter().map(Vec::as_slice).collect();
        let dense_outcome = bf_spec::verify_block_exact(
            &draft_tokens,
            &dense_p_refs,
            Some(&dense_q_refs),
            &uniforms,
            bonus_uniform,
        );
        assert_eq!(sparse_outcome, dense_outcome);
    }

    #[test]
    fn merge_sparse_all_nonexact_rows_returns_none_with_zero_cpu_softmax() {
        let vocab = 4usize;
        let logits_rows: Vec<Vec<f32>> = vec![
            vec![0.2, 0.3, 0.1, 0.4],
            vec![0.1, 0.2, 0.3, 0.4],
        ];
        let mut logits_bytes = Vec::new();
        for row in &logits_rows {
            for &v in row {
                logits_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            ..SamplingParams::default()
        };
        let sparse = bf_models::deepseek_v41::SparseTargetRows {
            ids: vec![vec![0, 1], vec![2, 3]],
            probs: vec![vec![0.5, 0.5], vec![0.5, 0.5]],
            exact_flags: vec![false, false],
        };
        super::MERGE_CPU_SOFTMAX_CALLS.with(|calls| calls.set(0));
        let merged = merge_sparse_rows_with_cpu_fallback(
            &sparse,
            0,
            2,
            vocab,
            &logits_bytes,
            &params,
        );
        assert!(merged.is_none());
        assert_eq!(
            super::MERGE_CPU_SOFTMAX_CALLS.with(|calls| calls.get()),
            0,
            "all non-exact range must skip CPU softmax entirely"
        );

        // A range whose rows are all non-exact must also bail before any
        // CPU fallback even when other rows in the same buffer are exact.
        let sparse_outside_exact = bf_models::deepseek_v41::SparseTargetRows {
            ids: vec![vec![0], vec![1, 2]],
            probs: vec![vec![1.0], vec![0.4, 0.6]],
            exact_flags: vec![true, false],
        };
        super::MERGE_CPU_SOFTMAX_CALLS.with(|calls| calls.set(0));
        let merged = merge_sparse_rows_with_cpu_fallback(
            &sparse_outside_exact,
            1,
            1,
            vocab,
            &logits_bytes,
            &params,
        );
        assert!(merged.is_none());
        assert_eq!(
            super::MERGE_CPU_SOFTMAX_CALLS.with(|calls| calls.get()),
            0
        );
    }

    #[test]
    fn incremental_stop_sequence_tail_search_matches_full_scan() {
        fn assert_incremental_matches(pieces: &[String], stops: &[String]) {
            let mut text = String::new();
            for (idx, piece) in pieces.iter().enumerate() {
                let old_len = text.len();
                text.push_str(piece);
                let expected = earliest_stop_sequence(&text, stops);
                let incremental =
                    earliest_stop_sequence_in_tail(&text, old_len, stops);
                assert_eq!(
                    incremental, expected,
                    "piece {idx} old_len={old_len} text={text:?}"
                );
                if expected.is_some() {
                    return;
                }
            }
        }

        let to_strings = |items: &[&str]| -> Vec<String> {
            items.iter().map(|item| item.to_string()).collect()
        };
        let stops = to_strings(&["STOP", "é界", "🙂🚀"]);

        // ASCII stop sequence split across token boundary.
        assert_incremental_matches(
            &to_strings(&["hello ", "wor", "ld", "ST", "OP"]),
            &stops,
        );
        // No stop sequence appears anywhere.
        assert_incremental_matches(
            &to_strings(&["hello ", "world", " ST", "O"]),
            &stops,
        );
        // Multi-byte stop split across token boundaries after a long
        // multi-byte prefix (tail window starts inside a prior character).
        let multibyte_pieces = vec![
            "é".repeat(100),
            "é".to_string(),
            "界".to_string(),
        ];
        assert_incremental_matches(
            &multibyte_pieces,
            &to_strings(&["é界"]),
        );
        // ASCII stop completing after a multi-byte prefix whose byte length
        // makes `old_len - max_stop_len` land inside a 2-byte character.
        let ascii_after_multibyte = vec![
            "é".repeat(100),
            "NO".to_string(),
            "XYZ".to_string(),
        ];
        assert_incremental_matches(
            &ascii_after_multibyte,
            &to_strings(&["XYZ"]),
        );
        // Four-byte UTF-8 stop sequence split across token boundary.
        let emoji_pieces = vec![
            "🙂".repeat(21),
            "ab".to_string(),
            "🙂".to_string(),
            "🚀".to_string(),
        ];
        assert_incremental_matches(
            &emoji_pieces,
            &to_strings(&["🙂🚀"]),
        );
        // Empty stop list never triggers.
        assert_eq!(
            earliest_stop_sequence_in_tail("STOP", 0, &[]),
            None
        );
    }

    /// Pure-CPU model of the pending DSpark context lifecycle.
    ///
    /// Tracks flushed offsets exactly like `DSparkCache::{offset, ctx_len}` so
    /// tests can verify deferred append/rollback/snapshot ordering without a
    /// Metal device.
    struct FakePendingDSparkState {
        window: usize,
        flushed_offset: usize,
        flushed_ctx_len: usize,
        flushed_positions: Vec<usize>,
        /// `(start_pos, total_rows, kept_rows)`.
        pending: Option<(usize, usize, usize)>,
    }

    impl FakePendingDSparkState {
        fn new(window: usize) -> Self {
            Self {
                window,
                flushed_offset: 0,
                flushed_ctx_len: 0,
                flushed_positions: Vec::new(),
                pending: None,
            }
        }

        fn append_context_rows(&mut self, start: usize, rows: usize) {
            assert_eq!(start, self.flushed_offset);
            self.flushed_positions.extend(start..start + rows);
            self.flushed_offset = start + rows;
            self.flushed_ctx_len =
                (self.flushed_ctx_len + rows).min(self.window);
        }

        fn capture_verify(&mut self, start_pos: usize, rows: usize) {
            // Forward entry flushes any stale pending context first.
            self.flush_pending();
            assert_eq!(self.flushed_offset, start_pos);
            self.pending = Some((start_pos, rows, rows));
        }

        fn rollback(&mut self, new_len: usize) {
            let Some((start, total, _)) = self.pending else {
                self.flushed_offset = new_len;
                self.flushed_ctx_len = new_len.min(self.window);
                return;
            };
            match pending_dspark_rollback_decision(start, total, new_len) {
                PendingDSparkRollbackDecision::Trim { kept_rows } => {
                    let pending = self.pending.as_mut().expect("pending exists");
                    pending.2 = kept_rows;
                }
                PendingDSparkRollbackDecision::DropPending
                | PendingDSparkRollbackDecision::OutOfRange => {
                    self.pending = None;
                    self.flushed_offset = new_len;
                    self.flushed_ctx_len = new_len.min(self.window);
                }
            }
        }

        fn flush_pending(&mut self) {
            let Some((start, _total, kept)) = self.pending.take() else {
                return;
            };
            match pending_dspark_flush_plan(self.flushed_offset, start, kept)
                .expect("contiguous pending flush")
            {
                Some((plan_start, next)) => {
                    assert_eq!(plan_start, start);
                    assert_eq!(plan_start, self.flushed_offset);
                    self.flushed_positions
                        .extend(start..start + kept);
                    self.flushed_offset = next;
                    self.flushed_ctx_len = (self.flushed_ctx_len + kept)
                        .min(self.window);
                }
                None => {
                    assert_eq!(kept, 0);
                    assert_eq!(start, self.flushed_offset);
                }
            }
        }

        fn consume_pending_in_fused_proposal(&mut self) {
            let (start, _total, kept) =
                self.pending.take().expect("pending for fused proposal");
            assert!(kept > 0, "fused proposal expects at least the anchor row");
            let (plan_start, next) =
                pending_dspark_flush_plan(self.flushed_offset, start, kept)
                    .expect("contiguous fused append")
                    .expect("non-empty kept rows");
            assert_eq!(plan_start, start);
            assert_eq!(plan_start, self.flushed_offset);
            self.flushed_positions.extend(start..start + kept);
            self.flushed_offset = next;
            self.flushed_ctx_len =
                (self.flushed_ctx_len + kept).min(self.window);
            // Draft proposal positions begin at `new_offset` with no gap.
            assert_eq!(self.flushed_offset, start + kept);
        }
    }

    #[test]
    fn pending_dspark_context_trims_kept_rows_on_rollback() {
        assert_eq!(
            pending_dspark_rollback_decision(100, 6, 100),
            PendingDSparkRollbackDecision::Trim { kept_rows: 0 }
        );
        assert_eq!(
            pending_dspark_rollback_decision(100, 6, 101),
            PendingDSparkRollbackDecision::Trim { kept_rows: 1 }
        );
        assert_eq!(
            pending_dspark_rollback_decision(100, 6, 103),
            PendingDSparkRollbackDecision::Trim { kept_rows: 3 }
        );
        assert_eq!(
            pending_dspark_rollback_decision(100, 6, 106),
            PendingDSparkRollbackDecision::Trim { kept_rows: 6 }
        );
        assert_eq!(
            pending_dspark_rollback_decision(100, 6, 99),
            PendingDSparkRollbackDecision::DropPending
        );
        assert_eq!(
            pending_dspark_rollback_decision(100, 6, 107),
            PendingDSparkRollbackDecision::OutOfRange
        );

        let err = pending_dspark_flush_plan(7, 5, 2).unwrap_err();
        assert!(err.to_string().contains("not contiguous"));
        assert_eq!(
            pending_dspark_flush_plan(0, 10, 2).unwrap(),
            Some((10, 12))
        );
        assert_eq!(pending_dspark_flush_plan(10, 10, 0).unwrap(), None);

        // Rollback only trims `kept_rows = new_len - start_pos`; flushed cache
        // metadata and window contents stay untouched (zero GPU work).
        let mut state = FakePendingDSparkState::new(8);
        state.append_context_rows(0, 5);
        state.capture_verify(5, 6);
        state.rollback(8); // accepted 2 drafts -> kept 3 = 1 anchor + 2 drafts
        assert_eq!(state.pending, Some((5, 6, 3)));
        state.rollback(6); // accepted 0 drafts -> kept 1 (anchor only)
        assert_eq!(state.pending, Some((5, 6, 1)));
        assert_eq!(state.flushed_offset, 5);
        assert_eq!(state.flushed_ctx_len, 5);
        assert_eq!(state.flushed_positions, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn pending_dspark_context_offsets_stay_contiguous_across_accept_reject_and_context_copy() {
        let mut state = FakePendingDSparkState::new(8);
        // Prefill synchronously appends the first 5 rows.
        state.append_context_rows(0, 5);

        // Step 1: partial accept (2 of 5 drafts accepted -> 3 kept rows),
        // then fused append + proposal in one command buffer.
        state.capture_verify(5, 6);
        state.rollback(5 + 3);
        state.consume_pending_in_fused_proposal();
        assert_eq!(state.flushed_offset, 8);

        // Step 2: all drafts rejected (kept = anchor only), followed by a
        // context-copy step with no DSpark proposal. The context-copy verify
        // forward must flush the pending anchor row before capturing its own.
        state.capture_verify(8, 6);
        state.rollback(8 + 1);
        state.capture_verify(9, 4);
        assert_eq!(state.flushed_offset, 9);
        state.rollback(9 + 3); // context-copy accepted 2 drafts
        state.consume_pending_in_fused_proposal();
        assert_eq!(state.flushed_offset, 12);

        // Step 3: full accept (no rollback call) -> kept = all 6 rows.
        state.capture_verify(12, 6);
        state.consume_pending_in_fused_proposal();
        assert_eq!(state.flushed_offset, 18);

        // Every flushed row covers exact contiguous positions with no gaps or
        // duplicates across the whole sequence.
        assert_eq!(state.flushed_positions, (0..18).collect::<Vec<_>>());
        assert_eq!(state.flushed_ctx_len, 8); // clamped to window
        assert_eq!(state.pending, None);
    }

    #[test]
    fn pending_dspark_context_flushes_before_prefix_snapshot() {
        let mut state = FakePendingDSparkState::new(8);
        state.append_context_rows(0, 4);
        state.capture_verify(4, 5);
        state.rollback(4 + 2); // kept 2 rows
        assert_eq!(state.pending, Some((4, 5, 2)));

        // Prefix snapshot capture flushes pending first so DSparkCache is
        // fully up-to-date and matches the snapshot token length.
        state.flush_pending();
        assert_eq!(state.pending, None);
        assert_eq!(state.flushed_offset, 6);
        assert_eq!(state.flushed_ctx_len, 6);
        assert_eq!(
            state.flushed_ctx_len,
            state.flushed_offset.min(state.window)
        );
        assert_eq!(state.flushed_positions, (0..6).collect::<Vec<_>>());

        // Flushing an absent pending context is a no-op.
        state.flush_pending();
        assert_eq!(state.flushed_offset, 6);
        assert_eq!(state.flushed_positions, (0..6).collect::<Vec<_>>());

        // The next verify starts exactly at the flushed snapshot offset.
        state.capture_verify(6, 3);
        assert_eq!(state.pending, Some((6, 3, 3)));
    }

    #[test]
    fn pending_dspark_context_zero_kept_rows_replay_stays_contiguous() {
        let mut state = FakePendingDSparkState::new(16);
        state.append_context_rows(0, 5);
        state.capture_verify(5, 6);

        // Ratio-2 replay rolls back to `target_len = new_len - 1 = start_pos`,
        // so the old verify keeps zero rows; flushing removes it without
        // advancing the offset and the replay forward records a fresh 1-row
        // pending context at the same offset.
        state.rollback(5);
        assert_eq!(state.pending, Some((5, 6, 0)));
        state.flush_pending();
        assert_eq!(state.pending, None);
        assert_eq!(state.flushed_offset, 5);
        assert_eq!(state.flushed_positions, vec![0, 1, 2, 3, 4]);

        state.capture_verify(5, 1);
        state.consume_pending_in_fused_proposal();
        assert_eq!(state.flushed_offset, 6);
        assert_eq!(state.flushed_positions, (0..6).collect::<Vec<_>>());
    }

    struct PrefillTraceBackend {
        vocab: usize,
        states: HashMap<RequestId, Vec<u32>>,
        calls: Vec<(usize, usize, bool, Option<usize>)>,
    }

    impl PrefillTraceBackend {
        fn new(vocab: usize) -> Self {
            Self {
                vocab,
                states: HashMap::new(),
                calls: Vec::new(),
            }
        }

        fn advance(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
        ) -> super::Result<Vec<u32>> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if start_pos == 0 {
                state.clear();
            } else if state.len() > start_pos {
                state.truncate(start_pos);
            } else if state.len() < start_pos {
                return Err(EngineError::Generation(format!(
                    "start_pos {start_pos} exceeds cached length {}",
                    state.len()
                )));
            }
            state.extend_from_slice(tokens);
            Ok(state.clone())
        }
    }

    impl ModelBackend for PrefillTraceBackend {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn create_kv_cache(
            &mut self,
            request_id: RequestId,
            _max_seq_len: usize,
        ) -> super::Result<()> {
            self.states.insert(request_id, Vec::new());
            Ok(())
        }

        fn drop_kv_cache(&mut self, request_id: RequestId) {
            self.states.remove(&request_id);
        }

        fn rollback_kv_cache(
            &mut self,
            request_id: RequestId,
            new_len: usize,
        ) -> super::Result<()> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if new_len < state.len() {
                state.truncate(new_len);
            }
            Ok(())
        }

        fn forward_logits(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<Vec<f32>>> {
            let state = self.advance(request_id, tokens, start_pos)?;
            let row = mock_logits(&state, self.vocab);
            Ok(vec![row; tokens.len()])
        }

        fn forward_prefill_ced_with_lookahead(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            next_tokens: Option<&[u32]>,
            start_pos: usize,
            _capture_dspark: bool,
            skip_decoder: bool,
        ) -> super::Result<Option<Vec<f32>>> {
            let state = self.advance(request_id, tokens, start_pos)?;
            self.calls.push((
                tokens.len(),
                start_pos,
                skip_decoder,
                next_tokens.map(<[u32]>::len),
            ));
            if skip_decoder {
                Ok(None)
            } else {
                Ok(Some(mock_logits(&state, self.vocab)))
            }
        }

        fn forward_prefill_ced_with_images_and_lookahead(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            _images: &[super::VisionImageInput],
            next_tokens: Option<&[u32]>,
            start_pos: usize,
            capture_dspark: bool,
            skip_decoder: bool,
        ) -> super::Result<Option<Vec<f32>>> {
            self.forward_prefill_ced_with_lookahead(
                request_id,
                tokens,
                next_tokens,
                start_pos,
                capture_dspark,
                skip_decoder,
            )
        }

        fn ced_sliding_window(&self) -> Option<usize> {
            Some(128)
        }

        fn propose_dspark(
            &mut self,
            _request_id: RequestId,
            _anchor: u32,
            _max_draft: usize,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(None)
        }
    }

    #[test]
    fn solo_17731_prefill_runs_one_superchunk_then_ced_tail() {
        let vocab = 32usize;
        let prompt: Vec<u32> = (0..17_731u32).map(|i| i % vocab as u32).collect();
        let mut engine = InferenceEngine::with_config(
            PrefillTraceBackend::new(vocab),
            None,
            SchedulerConfig::default(),
            SpecConfig {
                enabled: false,
                ..SpecConfig::default()
            },
        );
        let result = engine
            .generate_blocking(
                &prompt,
                SamplingParams {
                    max_tokens: 1,
                    ..SamplingParams::default()
                },
                |_| {},
            )
            .unwrap();
        assert_eq!(result.finish_reason, FinishReason::Length);
        assert_eq!(result.stats.prompt_tokens, 17_731);
        assert_eq!(result.stats.completion_tokens, 1);
        assert_eq!(
            engine.backend().calls,
            vec![
                (17_730, 0, false, Some(1)),
                (1, 17_730, false, None),
            ]
        );
    }

    #[test]
    fn multimodal_prefill_uses_ced_superchunk_and_skip_decoder() {
        let vocab = 32usize;
        let prompt_len = 50_000usize;
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| i % vocab as u32).collect();
        let img = super::VisionImageInput {
            patches_bf16: vec![0u16; 12],
            grid_h: 2,
            grid_w: 2,
            span_start: 100,
            types: vec![0, 1, 2, 3],
            content_hash: 0xdead_beef,
        };
        let span = super::ImageSpan::new(100, 104, img.content_hash);
        let mut engine = InferenceEngine::with_config(
            PrefillTraceBackend::new(vocab),
            None,
            SchedulerConfig::default(),
            SpecConfig {
                enabled: false,
                ..SpecConfig::default()
            },
        );
        let id = engine.enqueue_with_images(
            prompt,
            vec![img],
            vec![span],
            SamplingParams {
                max_tokens: 1,
                ..SamplingParams::default()
            },
        );
        let mut finished = false;
        while !finished {
            for delta in engine.step_all().unwrap() {
                if delta.request_id == id && delta.finished.is_some() {
                    finished = true;
                }
            }
        }
        // First 40,960-token multimodal slice has remaining_after = 9,040 > 128,
        // so it runs with `skip_decoder = true` (CED SkipDecoder); the final
        // slice splits at `prompt_len - 1` for prefix-cache snapshot reuse and
        // runs with `skip_decoder = false` (CED TailOnly + 1-token final step).
        assert_eq!(
            engine.backend().calls,
            vec![
                (40_960, 0, true, Some(4096)),
                (9_039, 40_960, false, Some(1)),
                (1, 49_999, false, None),
            ]
        );
    }

    #[test]
    fn cancel_request_with_stats_returns_partial_spec_telemetry() {
        let vocab = 32usize;
        let mut engine = InferenceEngine::with_config(
            StochasticSparseBackend::new(vocab, SparseTargetMode::NextOneHot),
            None,
            sparse_test_scheduler(1),
            sparse_test_spec(2),
        );
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            max_tokens: 5,
            seed: Some(7),
            ..SamplingParams::default()
        };
        let id = engine.submit(vec![1u32, 2, 3], params);
        let first = engine.step_all().unwrap();
        assert_eq!(first.len(), 1);
        let second = engine.step_all().unwrap();
        assert!(!second.is_empty());

        let stats = engine
            .cancel_request_with_stats(id)
            .expect("active request stats");
        assert!(stats.completion_tokens >= 1);
        assert!(stats.spec_telemetry.spec_steps >= 1);
        assert!(stats.spec_telemetry.drafted >= 1);
        assert!(engine.cancel_request_with_stats(id).is_none());
        assert!(engine.scheduler().request(id).is_none());
    }

    struct RecordedTreeVerifyCall {
        request_id: RequestId,
        tokens: Vec<u32>,
        parents: Vec<i32>,
        depths: Vec<u16>,
        start_pos: usize,
    }

    struct MockTreeBackend {
        vocab: usize,
        branching_q: bool,
        dense_tree_fallback: bool,
        states: HashMap<RequestId, Vec<u32>>,
        engram_history: Vec<u32>,
        pending_dspark: Option<(usize, Vec<u32>)>,
        committed_state: Option<Vec<u32>>,
        linear_verify_calls: Vec<(RequestId, Vec<u32>, usize, bool)>,
        tree_verify_calls: Vec<RecordedTreeVerifyCall>,
        commit_calls: Vec<(RequestId, Vec<usize>, Vec<u32>, usize)>,
        rollbacks: Vec<(RequestId, usize)>,
    }

    impl MockTreeBackend {
        fn new(vocab: usize, branching_q: bool) -> Self {
            Self {
                vocab,
                branching_q,
                dense_tree_fallback: false,
                states: HashMap::new(),
                engram_history: Vec::new(),
                pending_dspark: None,
                committed_state: None,
                linear_verify_calls: Vec::new(),
                tree_verify_calls: Vec::new(),
                commit_calls: Vec::new(),
                rollbacks: Vec::new(),
            }
        }

        fn with_dense_tree_fallback(mut self) -> Self {
            self.dense_tree_fallback = true;
            self
        }

        fn advance_state(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
        ) -> super::Result<Vec<u32>> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if start_pos == 0 {
                state.clear();
            } else if state.len() > start_pos {
                state.truncate(start_pos);
            } else if state.len() < start_pos {
                return Err(EngineError::Generation(format!(
                    "start_pos {start_pos} exceeds cached length {}",
                    state.len()
                )));
            }
            state.extend_from_slice(tokens);
            Ok(state.clone())
        }

        fn one_hot_logits(&self, token: u32) -> Vec<f32> {
            let mut row = vec![f32::NEG_INFINITY; self.vocab.max(1)];
            let idx = token as usize;
            if idx < row.len() {
                row[idx] = 0.0;
            }
            row
        }

    }

    impl ModelBackend for MockTreeBackend {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn create_kv_cache(
            &mut self,
            request_id: RequestId,
            _max_seq_len: usize,
        ) -> super::Result<()> {
            self.states.insert(request_id, Vec::new());
            self.engram_history.clear();
            self.pending_dspark = None;
            Ok(())
        }

        fn drop_kv_cache(&mut self, request_id: RequestId) {
            self.states.remove(&request_id);
        }

        fn rollback_kv_cache(
            &mut self,
            request_id: RequestId,
            new_len: usize,
        ) -> super::Result<()> {
            self.rollbacks.push((request_id, new_len));
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if new_len < state.len() {
                state.truncate(new_len);
            }
            Ok(())
        }

        fn forward_logits(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<Vec<f32>>> {
            let state = self.advance_state(request_id, tokens, start_pos)?;
            let last = *state.last().unwrap_or(&0);
            let row = self.one_hot_logits((last + 1) % self.vocab as u32);
            Ok(vec![row; tokens.len()])
        }

        fn forward_prefill_ced_with_lookahead(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            _next_tokens: Option<&[u32]>,
            start_pos: usize,
            _capture_dspark: bool,
            skip_decoder: bool,
        ) -> super::Result<Option<Vec<f32>>> {
            let state = self.advance_state(request_id, tokens, start_pos)?;
            self.engram_history = state.clone();
            if skip_decoder {
                return Ok(None);
            }
            let last = *state.last().unwrap_or(&0);
            Ok(Some(self.one_hot_logits((last + 1) % self.vocab as u32)))
        }

        fn propose_dspark(
            &mut self,
            _request_id: RequestId,
            _anchor: u32,
            _max_draft: usize,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(None)
        }

        fn supports_stochastic_sparse(&self) -> bool {
            true
        }

        fn supports_tree_verify(&self) -> bool {
            true
        }

        fn propose_dspark_stochastic(
            &mut self,
            _request_id: RequestId,
            anchor: u32,
            max_draft: usize,
            _params: &SamplingParams,
            _uniforms: &[f32],
        ) -> super::Result<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>>
        {
            // The previous cycle's pending DSpark context is fused into the
            // proposal before new drafts are produced.
            self.pending_dspark = None;
            let vocab = self.vocab.max(1) as u32;
            let d1 = (anchor + 1) % vocab;
            let d2 = (anchor + 2) % vocab;
            let d1_alt = (anchor + 3) % vocab;
            let d2_alt = (anchor + 4) % vocab;
            let (p0, p0_alt) = if self.branching_q {
                (0.6, 0.4)
            } else {
                (0.95, 0.05)
            };
            let max_draft = max_draft.min(2);
            let tokens = vec![d1, d2][..max_draft].to_vec();
            let q_ids = vec![vec![d1, d1_alt], vec![d2, d2_alt]]
                [..max_draft]
                .to_vec();
            let q_probs = vec![vec![p0, p0_alt], vec![0.9, 0.1]]
                [..max_draft]
                .to_vec();
            let confidences = vec![0.97f32; max_draft];
            Ok(Some((
                tokens,
                bf_spec::SparseDraftQ::new(q_ids, q_probs),
                confidences,
            )))
        }

        fn forward_tokens_stochastic_sparse(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            capture_dspark: bool,
            _params: &SamplingParams,
        ) -> super::Result<StochasticVerifyOutput> {
            self.linear_verify_calls
                .push((request_id, tokens.to_vec(), start_pos, capture_dspark));
            self.advance_state(request_id, tokens, start_pos)?;
            let vocab = self.vocab.max(1) as u32;
            let mut ids = Vec::with_capacity(tokens.len());
            let mut probs = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                ids.push(vec![(tok + 1) % vocab]);
                probs.push(vec![1.0]);
            }
            Ok(StochasticVerifyOutput::Sparse(
                bf_spec::SparseTargetP::new(ids, probs),
            ))
        }

        fn forward_tree_verify_sparse(
            &mut self,
            request_id: RequestId,
            tree: &bf_spec::DraftTree,
            start_pos: usize,
            _capture_dspark: bool,
            _params: &SamplingParams,
        ) -> super::Result<TreeVerifyForwardResult> {
            self.tree_verify_calls.push(RecordedTreeVerifyCall {
                request_id,
                tokens: tree.tokens.clone(),
                parents: tree.parents.clone(),
                depths: tree.depths.clone(),
                start_pos,
            });
            let state_len = self
                .states
                .get(&request_id)
                .map(Vec::len)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if state_len != start_pos {
                return Err(EngineError::Backend(format!(
                    "tree verify start_pos {start_pos} != committed len {state_len}"
                )));
            }
            let root = tree.tokens.first().copied().unwrap_or(0) as u32;
            let d1 = tree.tokens.get(1).copied().unwrap_or(0);
            let alt = (1..tree.num_nodes())
                .find_map(|i| {
                    (tree.parents[i] == 0 && tree.tokens[i] != d1)
                        .then_some(tree.tokens[i])
                })
                .unwrap_or((root + 3) % self.vocab as u32);
            let bonus = (alt + 1) % self.vocab as u32;
            let mut targets = Vec::with_capacity(tree.num_nodes());
            for node in 0..tree.num_nodes() {
                let target = if node == 0 {
                    alt
                } else if tree.children[node].is_empty()
                    && tree.parents[node] == 0
                    && tree.tokens[node] == alt
                {
                    bonus
                } else {
                    (tree.tokens[node] + 1) % self.vocab as u32
                };
                targets.push(target);
            }
            if self.dense_tree_fallback {
                let dense_logits = targets
                    .iter()
                    .map(|&target| self.one_hot_logits(target))
                    .collect();
                return Ok(TreeVerifyForwardResult {
                    target_sparse: None,
                    dense_logits: Some(dense_logits),
                    dspark_hidden: None,
                    dspark_hidden_rows: 0,
                    dspark_hidden_cols: 0,
                    partial_fallback_rows: 0,
                });
            }
            let ids = targets.iter().map(|&t| vec![t]).collect();
            let probs = targets.iter().map(|_| vec![1.0]).collect();
            Ok(TreeVerifyForwardResult {
                target_sparse: Some(bf_spec::SparseTargetP::new(ids, probs)),
                dense_logits: None,
                dspark_hidden: None,
                dspark_hidden_rows: 0,
                dspark_hidden_cols: 0,
                partial_fallback_rows: 0,
            })
        }

        fn commit_tree_winning_path(
            &mut self,
            request_id: RequestId,
            winning_path: &[usize],
            winning_tokens: &[u32],
            dspark_start_pos: usize,
        ) -> super::Result<()> {
            self.commit_calls.push((
                request_id,
                winning_path.to_vec(),
                winning_tokens.to_vec(),
                dspark_start_pos,
            ));
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if state.len() != dspark_start_pos {
                return Err(EngineError::Backend(format!(
                    "tree commit start_pos {dspark_start_pos} != committed len {}",
                    state.len()
                )));
            }
            state.extend_from_slice(winning_tokens);
            self.committed_state = Some(state.clone());
            self.engram_history.extend_from_slice(winning_tokens);
            self.pending_dspark =
                Some((dspark_start_pos, winning_tokens.to_vec()));
            Ok(())
        }
    }

    fn tree_test_engine(
        branching_q: bool,
    ) -> InferenceEngine<MockTreeBackend> {
        tree_test_engine_with_backend(MockTreeBackend::new(32, branching_q))
    }

    fn tree_test_engine_with_backend(
        backend: MockTreeBackend,
    ) -> InferenceEngine<MockTreeBackend> {
        let scheduler = SchedulerConfig {
            max_concurrent_requests: 1,
            max_batch_rows: 16,
            prefill_chunk_size: 8,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let spec = SpecConfig {
            enabled: true,
            max_draft_tokens: 2,
            use_context_copy: false,
            use_tree_verify: true,
            confidence_threshold: 0.0,
        };
        InferenceEngine::with_config(
            backend,
            None,
            scheduler,
            spec,
        )
    }

    fn tree_test_params() -> SamplingParams {
        SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            max_tokens: 3,
            seed: Some(7),
            ..SamplingParams::default()
        }
    }

    #[test]
    fn single_request_tree_verify_rescues_rejected_primary_with_free_sibling()
    {
        let mut engine = tree_test_engine(true);
        let result = engine
            .generate_blocking(vec![1u32, 2, 3], tree_test_params(), |_| {})
            .unwrap();
        assert_eq!(result.token_ids, vec![4, 7, 8]);

        let backend = engine.backend();
        assert!(
            backend.linear_verify_calls.is_empty(),
            "branching tree cycle must not use linear verify: {:?}",
            backend.linear_verify_calls
        );
        assert_eq!(backend.tree_verify_calls.len(), 1);
        let call = &backend.tree_verify_calls[0];
        assert_eq!(call.request_id, result.request_id);
        assert_eq!(call.start_pos, 3);
        assert_eq!(call.tokens, vec![4u32, 5, 6, 7]);
        assert_eq!(call.parents, vec![-1i32, 0, 1, 0]);
        assert_eq!(call.depths, vec![0u16, 1, 2, 1]);

        assert_eq!(backend.commit_calls.len(), 1);
        assert_eq!(backend.commit_calls[0].0, result.request_id);
        assert_eq!(backend.commit_calls[0].1, vec![0usize, 3]);
        assert_eq!(backend.commit_calls[0].2, vec![4u32, 7]);
        assert_eq!(backend.commit_calls[0].3, 3);
        assert!(backend.rollbacks.is_empty());
        assert_eq!(backend.committed_state.as_deref(), Some(&[1u32, 2, 3, 4, 7][..]));
        assert_eq!(backend.engram_history, vec![1u32, 2, 3, 4, 7]);
        assert_eq!(
            backend.pending_dspark,
            Some((3usize, vec![4u32, 7]))
        );

        assert_eq!(result.stats.spec_stats.total_rounds, 1);
        assert_eq!(result.stats.spec_stats.total_drafted, 2);
        assert_eq!(result.stats.spec_stats.total_accepted, 1);
        assert_eq!(result.stats.spec_stats.tree_cycles, 1);
        assert_eq!(result.stats.spec_stats.tree_extra_nodes, 1);
        assert_eq!(result.stats.spec_stats.tree_rescues, 1);
        assert_eq!(result.stats.spec_telemetry.tree_cycles, 1);
        assert_eq!(result.stats.spec_telemetry.tree_extra_nodes, 1);
        assert_eq!(result.stats.spec_telemetry.tree_rescues, 1);
        assert_eq!(result.stats.spec_telemetry.drafted, 2);
        assert_eq!(result.stats.spec_telemetry.accepted, 1);
        assert_eq!(result.stats.tree_cycles, 1);
        assert_eq!(result.stats.tree_extra_nodes, 1);
        assert_eq!(result.stats.tree_rescues, 1);
    }

    #[test]
    fn single_request_tree_verify_dense_fallback_rescues_sibling_losslessly() {
        let mut engine = tree_test_engine_with_backend(
            MockTreeBackend::new(32, true).with_dense_tree_fallback(),
        );
        let result = engine
            .generate_blocking(vec![1u32, 2, 3], tree_test_params(), |_| {})
            .unwrap();
        assert_eq!(result.token_ids, vec![4, 7, 8]);
        let backend = engine.backend();
        assert!(backend.linear_verify_calls.is_empty());
        assert_eq!(backend.tree_verify_calls.len(), 1);
        assert_eq!(backend.commit_calls.len(), 1);
        assert_eq!(backend.commit_calls[0].1, vec![0usize, 3]);
        assert_eq!(backend.commit_calls[0].2, vec![4u32, 7]);
        assert_eq!(result.stats.spec_stats.tree_cycles, 1);
        assert_eq!(result.stats.spec_stats.tree_rescues, 1);
        assert_eq!(result.stats.spec_telemetry.dense_fallback_steps, 1);
        assert_eq!(result.stats.spec_telemetry.sparse_exact_steps, 0);
    }

    #[test]
    fn single_request_high_confidence_q_takes_linear_verify_path() {
        let mut engine = tree_test_engine(false);
        let result = engine
            .generate_blocking(vec![1u32, 2, 3], tree_test_params(), |_| {})
            .unwrap();
        assert_eq!(result.token_ids, vec![4, 5, 6]);

        let backend = engine.backend();
        assert!(
            backend.tree_verify_calls.is_empty(),
            "high-confidence q must stay linear: {:?}",
            backend
                .tree_verify_calls
                .iter()
                .map(|c| &c.tokens)
                .collect::<Vec<_>>()
        );
        assert!(backend.commit_calls.is_empty());
        assert_eq!(backend.linear_verify_calls.len(), 1);
        assert_eq!(backend.linear_verify_calls[0].1, vec![4u32, 5, 6]);
        assert_eq!(result.stats.spec_stats.tree_cycles, 0);
        assert_eq!(result.stats.spec_stats.tree_extra_nodes, 0);
        assert_eq!(result.stats.spec_stats.tree_rescues, 0);
        assert_eq!(result.stats.spec_telemetry.tree_cycles, 0);
        assert_eq!(result.stats.spec_stats.total_drafted, 2);
        assert_eq!(result.stats.spec_stats.total_accepted, 2);
    }

    #[test]
    fn spec_tree_env_kill_switch_disables_tree_verification() {
        const CHILD_MARKER: &str = "BF_TEST_SPEC_TREE_KILL_CHILD";
        if std::env::var_os(CHILD_MARKER).is_some() {
            assert!(!crate::spec_runner::spec_tree_enabled());
            let mut engine = tree_test_engine(true);
            let result = engine
                .generate_blocking(vec![1u32, 2, 3], tree_test_params(), |_| {})
                .unwrap();
            assert_eq!(result.token_ids, vec![4, 5, 6]);
            let backend = engine.backend();
            assert!(backend.tree_verify_calls.is_empty());
            assert!(backend.commit_calls.is_empty());
            assert_eq!(backend.linear_verify_calls.len(), 1);
            assert_eq!(result.stats.spec_stats.tree_cycles, 0);
            assert_eq!(result.stats.spec_telemetry.tree_cycles, 0);
            return;
        }
        let exe = std::env::current_exe().expect("current test executable");
        let status = std::process::Command::new(exe)
            .arg("spec_tree_env_kill_switch_disables_tree_verification")
            .env(CHILD_MARKER, "1")
            .env("BF_SPEC_TREE", "0")
            .status()
            .expect("spawn BF_SPEC_TREE=0 child test");
        assert!(
            status.success(),
            "BF_SPEC_TREE=0 child test must pass"
        );
    }

    #[test]
    fn spec_tree_positive_ev_gate_parses_env_and_depends_only_on_q0() {
        assert_eq!(parse_spec_tree_min_alt_prob(None), 0.25);
        assert_eq!(parse_spec_tree_min_alt_prob(Some("")), 0.25);
        assert_eq!(parse_spec_tree_min_alt_prob(Some("bogus")), 0.25);
        assert_eq!(parse_spec_tree_min_alt_prob(Some("-0.1")), 0.25);
        assert_eq!(parse_spec_tree_min_alt_prob(Some("NaN")), 0.25);
        assert_eq!(parse_spec_tree_min_alt_prob(Some("0")), 0.0);
        assert_eq!(parse_spec_tree_min_alt_prob(Some(" 0.30 ")), 0.30);

        let cfg = bf_spec::FreeSiblingTreeConfig::default();
        // Low 2nd-best probability (`0.20 < 0.25`) is rejected even though
        // `top1 = 0.70 < 0.78`.
        let low_alt = bf_spec::SparseDraftQ::new(
            vec![vec![1, 2, 3]],
            vec![vec![0.70, 0.20, 0.10]],
        );
        assert!((q0_second_best_prob(&low_alt) - 0.20).abs() < 1e-6);
        assert!(!should_enter_tree_verify_for_q0(&low_alt, &cfg, 0.25));
        // Legacy override `0.0` restores the `bf-spec` top1 gate.
        assert!(should_enter_tree_verify_for_q0(&low_alt, &cfg, 0.0));

        // High 2nd-best probability (`0.30 >= 0.25`) enters tree verify.
        let high_alt = bf_spec::SparseDraftQ::new(
            vec![vec![1, 2, 3]],
            vec![vec![0.60, 0.30, 0.10]],
        );
        assert!((q0_second_best_prob(&high_alt) - 0.30).abs() < 1e-6);
        assert!(should_enter_tree_verify_for_q0(&high_alt, &cfg, 0.25));

        // Duplicate token IDs are merged and unnormalized weights normalized.
        let dup_unnorm = bf_spec::SparseDraftQ::new(
            vec![vec![1, 2, 2]],
            vec![vec![1.2, 0.3, 0.5]],
        );
        assert!((q0_second_best_prob(&dup_unnorm) - 0.40).abs() < 1e-6);
        assert!(should_enter_tree_verify_for_q0(&dup_unnorm, &cfg, 0.25));

        // Single distinct token has `p2 = 0.0` and never branches.
        let single_tok = bf_spec::SparseDraftQ::new(
            vec![vec![7, 7]],
            vec![vec![0.5, 0.5]],
        );
        assert_eq!(q0_second_best_prob(&single_tok), 0.0);
        assert!(!should_enter_tree_verify_for_q0(&single_tok, &cfg, 0.25));
    }

    const SELECTION_A: u32 = 0;
    const SELECTION_B: u32 = 1;
    const SELECTION_C: u32 = 2;
    const SELECTION_D: u32 = 3;
    const SELECTION_E: u32 = 4;
    const SELECTION_C1: u32 = 5;
    const SELECTION_D1: u32 = 6;
    const SELECTION_T0: u32 = 7;
    const SELECTION_X: u32 = 8;
    const SELECTION_VOCAB: usize = 24;

    #[derive(Clone)]
    struct SelectionBiasCase {
        q0_ids: Vec<u32>,
        q0_probs: Vec<f64>,
        q1_ids: Vec<u32>,
        q1_probs: Vec<f64>,
        p0_ids: Vec<u32>,
        p0_probs: Vec<f64>,
        p1_ids: Vec<u32>,
        p1_probs: Vec<f64>,
        p2_ids: Vec<u32>,
        p2_probs: Vec<f64>,
    }

    impl SelectionBiasCase {
        /// Auditor's exact 36%-vs-45% reproduction case: `q_0(A)=0.80` is at
        /// or above the default `0.78` branch threshold, so every draw from
        /// `q_0` must use coupled block verification.
        fn top1_q0_at_or_above_thresh() -> Self {
            Self {
                q0_ids: vec![SELECTION_A, SELECTION_B],
                q0_probs: vec![0.80, 0.20],
                q1_ids: vec![SELECTION_C, SELECTION_D],
                q1_probs: vec![26.0 / 35.0, 9.0 / 35.0],
                p0_ids: vec![SELECTION_A, SELECTION_B],
                p0_probs: vec![0.45, 0.55],
                p1_ids: vec![SELECTION_C, SELECTION_D],
                p1_probs: vec![0.40, 0.60],
                p2_ids: vec![SELECTION_C, SELECTION_D],
                p2_probs: vec![0.50, 0.50],
            }
        }

        /// `top1(q_0)=0.55 < 0.78` and `p2(q_0)=0.25 >= 0.25`, so every draw
        /// must use token-by-token tree verification under the positive-EV
        /// gate. When `d1=A`, the node-0 sibling expected-yield gate fails
        /// (`0.0759/0.45 = 0.1687 < 0.25`); with `d2=C1` the tree stays linear
        /// and exercises the linear-tree token-by-token fallback, while other
        /// draws branch at node 0 or node 1.
        fn top1_q0_below_thresh_with_linear_fallback() -> Self {
            Self {
                q0_ids: vec![
                    SELECTION_A,
                    SELECTION_B,
                    SELECTION_C,
                    SELECTION_D,
                    SELECTION_E,
                ],
                q0_probs: vec![0.55, 0.25, 0.07, 0.07, 0.06],
                q1_ids: vec![SELECTION_C1, SELECTION_D1],
                q1_probs: vec![0.90, 0.10],
                p0_ids: vec![SELECTION_A, SELECTION_B],
                p0_probs: vec![0.45, 0.55],
                p1_ids: vec![SELECTION_C1, SELECTION_D1],
                p1_probs: vec![0.70, 0.30],
                p2_ids: vec![SELECTION_C1, SELECTION_D1],
                p2_probs: vec![0.50, 0.50],
            }
        }
    }

    struct SelectionBiasBackend {
        vocab: usize,
        case: SelectionBiasCase,
        states: HashMap<RequestId, Vec<u32>>,
        linear_forward_calls: usize,
        tree_forward_calls: usize,
        draft_caps: Vec<usize>,
        max_linear_forward_len: usize,
        rounds_with_extra: usize,
    }

    impl SelectionBiasBackend {
        fn new(case: SelectionBiasCase) -> Self {
            Self {
                vocab: SELECTION_VOCAB,
                case,
                states: HashMap::new(),
                linear_forward_calls: 0,
                tree_forward_calls: 0,
                draft_caps: Vec::new(),
                max_linear_forward_len: 0,
                rounds_with_extra: 0,
            }
        }

        fn advance_state(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
        ) -> super::Result<()> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if start_pos == 0 {
                state.clear();
            } else if state.len() > start_pos {
                state.truncate(start_pos);
            } else if state.len() < start_pos {
                return Err(EngineError::Generation(format!(
                    "start_pos {start_pos} exceeds cached length {}",
                    state.len()
                )));
            }
            state.extend_from_slice(tokens);
            Ok(())
        }

        fn row_at(&self, index: usize) -> (&[u32], &[f64]) {
            match index {
                0 => (&self.case.p0_ids, &self.case.p0_probs),
                1 => (&self.case.p1_ids, &self.case.p1_probs),
                _ => (&self.case.p2_ids, &self.case.p2_probs),
            }
        }

        fn sparse_target_for_indices(
            &self,
            indices: impl IntoIterator<Item = usize>,
        ) -> bf_spec::SparseTargetP {
            let mut ids = Vec::new();
            let mut probs = Vec::new();
            for index in indices {
                let (row_ids, row_probs) = self.row_at(index);
                ids.push(row_ids.to_vec());
                probs.push(row_probs.to_vec());
            }
            bf_spec::SparseTargetP::new(ids, probs)
        }

        fn dense_logits_row(&self, index: usize) -> Vec<f32> {
            let (ids, probs) = self.row_at(index);
            let mut row = vec![f32::NEG_INFINITY; self.vocab.max(1)];
            for (&id, &p) in ids.iter().zip(probs.iter()) {
                if (id as usize) < row.len() && p > 0.0 {
                    row[id as usize] = (p as f32).ln();
                }
            }
            row
        }

        fn prefill_logits(&self) -> Vec<f32> {
            let mut row = vec![f32::NEG_INFINITY; self.vocab.max(1)];
            row[SELECTION_T0 as usize] = 0.0;
            row
        }
    }

    impl ModelBackend for SelectionBiasBackend {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn create_kv_cache(
            &mut self,
            request_id: RequestId,
            _max_seq_len: usize,
        ) -> super::Result<()> {
            self.states.insert(request_id, Vec::new());
            Ok(())
        }

        fn drop_kv_cache(&mut self, request_id: RequestId) {
            self.states.remove(&request_id);
        }

        fn rollback_kv_cache(
            &mut self,
            request_id: RequestId,
            new_len: usize,
        ) -> super::Result<()> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if new_len < state.len() {
                state.truncate(new_len);
            }
            Ok(())
        }

        fn forward_logits(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
        ) -> super::Result<Vec<Vec<f32>>> {
            self.advance_state(request_id, tokens, start_pos)?;
            Ok((0..tokens.len())
                .map(|i| self.dense_logits_row(i.min(2)))
                .collect())
        }

        fn forward_prefill_ced_with_lookahead(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            _next_tokens: Option<&[u32]>,
            start_pos: usize,
            _capture_dspark: bool,
            _skip_decoder: bool,
        ) -> super::Result<Option<Vec<f32>>> {
            self.advance_state(request_id, tokens, start_pos)?;
            Ok(Some(self.prefill_logits()))
        }

        fn propose_dspark(
            &mut self,
            _request_id: RequestId,
            _anchor: u32,
            _max_draft: usize,
        ) -> super::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
            Ok(None)
        }

        fn supports_stochastic_sparse(&self) -> bool {
            true
        }

        fn supports_tree_verify(&self) -> bool {
            true
        }

        fn propose_dspark_stochastic(
            &mut self,
            _request_id: RequestId,
            _anchor: u32,
            max_draft: usize,
            _params: &SamplingParams,
            uniforms: &[f32],
        ) -> super::Result<Option<(Vec<u32>, bf_spec::SparseDraftQ, Vec<f32>)>>
        {
            self.draft_caps.push(max_draft);
            let rows = max_draft.min(2);
            let mut tokens = Vec::with_capacity(rows);
            let mut q_ids = Vec::with_capacity(rows);
            let mut q_probs = Vec::with_capacity(rows);
            for i in 0..rows {
                let (ids, probs) = if i == 0 {
                    (&self.case.q0_ids, &self.case.q0_probs)
                } else {
                    (&self.case.q1_ids, &self.case.q1_probs)
                };
                let uniform = uniforms.get(i).copied().unwrap_or(0.0) as f64;
                tokens.push(bf_spec::sample_sparse_categorical(
                    ids, probs, uniform,
                ));
                q_ids.push(ids.clone());
                q_probs.push(probs.clone());
            }
            Ok(Some((
                tokens,
                bf_spec::SparseDraftQ::new(q_ids, q_probs),
                vec![0.97f32; rows],
            )))
        }

        fn forward_tokens_stochastic_sparse(
            &mut self,
            request_id: RequestId,
            tokens: &[u32],
            start_pos: usize,
            _capture_dspark: bool,
            _params: &SamplingParams,
        ) -> super::Result<StochasticVerifyOutput> {
            self.linear_forward_calls += 1;
            self.max_linear_forward_len =
                self.max_linear_forward_len.max(tokens.len());
            if tokens.len() > 3 {
                self.rounds_with_extra += 1;
            }
            self.advance_state(request_id, tokens, start_pos)?;
            let target = self
                .sparse_target_for_indices((0..tokens.len()).map(|i| i.min(2)));
            Ok(StochasticVerifyOutput::Sparse(target))
        }

        fn forward_tree_verify_sparse(
            &mut self,
            request_id: RequestId,
            tree: &bf_spec::DraftTree,
            start_pos: usize,
            _capture_dspark: bool,
            _params: &SamplingParams,
        ) -> super::Result<TreeVerifyForwardResult> {
            self.tree_forward_calls += 1;
            let state_len = self
                .states
                .get(&request_id)
                .map(Vec::len)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if state_len != start_pos {
                return Err(EngineError::Backend(format!(
                    "tree verify start_pos {start_pos} != committed len {state_len}"
                )));
            }
            let target = self.sparse_target_for_indices(
                tree.depths.iter().map(|&depth| (depth as usize).min(2)),
            );
            Ok(TreeVerifyForwardResult {
                target_sparse: Some(target),
                dense_logits: None,
                dspark_hidden: None,
                dspark_hidden_rows: 0,
                dspark_hidden_cols: 0,
                partial_fallback_rows: 0,
            })
        }

        fn commit_tree_winning_path(
            &mut self,
            request_id: RequestId,
            _winning_path: &[usize],
            winning_tokens: &[u32],
            dspark_start_pos: usize,
        ) -> super::Result<()> {
            let state = self
                .states
                .get_mut(&request_id)
                .ok_or(EngineError::RequestNotFound(request_id))?;
            if state.len() != dspark_start_pos {
                return Err(EngineError::Backend(format!(
                    "tree commit start_pos {dspark_start_pos} != committed len {}",
                    state.len()
                )));
            }
            state.extend_from_slice(winning_tokens);
            Ok(())
        }
    }

    fn run_selection_bias_trials(
        case: SelectionBiasCase,
        spec: SpecConfig,
        trials: usize,
        prompt: &[u32],
        max_tokens: usize,
        seed_base: u64,
    ) -> (usize, InferenceEngine<SelectionBiasBackend>) {
        let scheduler = SchedulerConfig {
            max_concurrent_requests: 1,
            max_batch_rows: 16,
            prefill_chunk_size: 64,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let mut engine = InferenceEngine::with_config(
            SelectionBiasBackend::new(case),
            None,
            scheduler,
            spec,
        );
        let mut count_a = 0usize;
        for trial in 0..trials {
            let params = SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                max_tokens,
                seed: Some(seed_base.wrapping_add(trial as u64)),
                ..SamplingParams::default()
            };
            let id = engine.submit(prompt.to_vec(), params);
            let mut emitted = Vec::with_capacity(max_tokens);
            while emitted.len() < 2 {
                let deltas = engine.step_all().unwrap();
                for delta in deltas {
                    if delta.request_id == id {
                        emitted.extend_from_slice(&delta.token_ids);
                    }
                }
                assert!(
                    !(engine.scheduler().request(id).is_none()
                        && emitted.len() < 2),
                    "request finished after only {} tokens",
                    emitted.len()
                );
            }
            if emitted[1] == SELECTION_A {
                count_a += 1;
            }
            engine.cancel_request(id);
        }
        (count_a, engine)
    }

    fn run_tvd_audit_trials(
        case: SelectionBiasCase,
        spec: SpecConfig,
        trials: usize,
        prompt: &[u32],
        max_tokens: usize,
        seed_base: u64,
    ) -> (Vec<usize>, InferenceEngine<SelectionBiasBackend>) {
        let scheduler = SchedulerConfig {
            max_concurrent_requests: 1,
            max_batch_rows: 16,
            prefill_chunk_size: 64,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        };
        let mut engine = InferenceEngine::with_config(
            SelectionBiasBackend::new(case),
            None,
            scheduler,
            spec,
        );
        let mut counts = vec![0usize; SELECTION_VOCAB];
        for trial in 0..trials {
            let params = SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                max_tokens,
                seed: Some(seed_base.wrapping_add(trial as u64)),
                ..SamplingParams::default()
            };
            let id = engine.submit(prompt.to_vec(), params);
            let mut emitted = Vec::with_capacity(max_tokens);
            while emitted.len() < 2 {
                let deltas = engine.step_all().unwrap();
                for delta in deltas {
                    if delta.request_id == id {
                        emitted.extend_from_slice(&delta.token_ids);
                    }
                }
                assert!(
                    !(engine.scheduler().request(id).is_none()
                        && emitted.len() < 2),
                    "request finished after only {} tokens",
                    emitted.len()
                );
            }
            counts[emitted[1] as usize] += 1;
            engine.cancel_request(id);
        }
        (counts, engine)
    }

    #[test]
    fn engine_runner_top_p_1_50k_tvd_audit_block_and_tree() {
        const TRIALS: usize = 50_000;
        const TOL: f64 = 0.015;
        let prompt = [SELECTION_T0];
        let cases = [
            (
                "block_verify",
                SelectionBiasCase::top1_q0_at_or_above_thresh(),
                false,
            ),
            (
                "tree_verify",
                SelectionBiasCase::top1_q0_below_thresh_with_linear_fallback(),
                true,
            ),
        ];
        for (idx, (label, case, use_tree_verify)) in
            cases.into_iter().enumerate()
        {
            let spec = SpecConfig {
                enabled: true,
                max_draft_tokens: 2,
                use_context_copy: false,
                use_tree_verify,
                confidence_threshold: 0.0,
            };
            let seed_base = 0x7D0_0000u64
                .wrapping_add(idx as u64 * 0x100_000);
            let (counts, engine) = run_tvd_audit_trials(
                case,
                spec,
                TRIALS,
                &prompt,
                2,
                seed_base,
            );
            let total: usize = counts.iter().sum();
            assert_eq!(total, TRIALS, "{label}: emitted token count");
            let exact = |token: u32| -> f64 {
                match token {
                    SELECTION_A => 0.45,
                    SELECTION_B => 0.55,
                    _ => 0.0,
                }
            };
            let tvd = 0.5
                * counts
                    .iter()
                    .enumerate()
                    .map(|(token, &count)| {
                        (count as f64 / TRIALS as f64
                            - exact(token as u32))
                            .abs()
                    })
                    .sum::<f64>();
            assert!(
                tvd < TOL,
                "{label}: empirical TVD {tvd} >= {TOL}"
            );
            assert_eq!(
                counts[SELECTION_A as usize] + counts[SELECTION_B as usize],
                TRIALS,
                "{label}: emitted tokens outside target support"
            );
            let backend = engine.backend();
            if use_tree_verify {
                assert!(
                    backend.tree_forward_calls > 0,
                    "{label}: expected branching tree cycles"
                );
            } else {
                assert_eq!(
                    backend.tree_forward_calls, 0,
                    "{label}: tree forward must not run"
                );
                assert_eq!(
                    backend.linear_forward_calls, TRIALS,
                    "{label}: block verify forward count"
                );
            }
        }
    }

    #[test]
    fn selection_bias_tree_vs_block_50k_trials_matches_exact_marginal() {
        const TRIALS: usize = 50_000;
        const TOL: f64 = 0.01;
        const EXACT_A: f64 = 0.45;
        let prompt = [SELECTION_T0];
        let cases = [
            (
                "top1_q0_ge_thresh",
                SelectionBiasCase::top1_q0_at_or_above_thresh(),
                false,
            ),
            (
                "top1_q0_lt_thresh",
                SelectionBiasCase::top1_q0_below_thresh_with_linear_fallback(),
                true,
            ),
        ];
        let modes = [
            ("spec_disabled", false, false),
            ("block_verify", true, false),
            ("tree_dispatch", true, true),
        ];
        for (case_idx, (label, case, expect_tree_path)) in
            cases.into_iter().enumerate()
        {
            for (mode_idx, (mode_label, enabled, use_tree_verify)) in
                modes.into_iter().enumerate()
            {
                let spec = SpecConfig {
                    enabled,
                    max_draft_tokens: 2,
                    use_context_copy: false,
                    use_tree_verify,
                    confidence_threshold: 0.0,
                };
                let seed_base = 0x5EED_0000u64
                    .wrapping_add(
                        (case_idx * modes.len() + mode_idx) as u64
                            * 0x100_000,
                    );
                let (count_a, engine) = run_selection_bias_trials(
                    case.clone(),
                    spec,
                    TRIALS,
                    &prompt,
                    2,
                    seed_base,
                );
                let observed = count_a as f64 / TRIALS as f64;
                assert!(
                    (observed - EXACT_A).abs() < TOL,
                    "{label}/{mode_label}: observed A = {observed:.4} \
                     ({count_a}/{TRIALS}), expected {EXACT_A:.4} ± {TOL:.2}"
                );
                let backend = engine.backend();
                let stats = engine.spec().stats();
                if enabled {
                    assert_eq!(
                        stats.total_rounds, TRIALS as u64,
                        "{label}/{mode_label}: round count"
                    );
                    // The adaptive depth controller can rarely drop a single
                    // round to depth 1 after an 11-round zero-accept streak;
                    // keep the overwhelming majority at depth 2 so the
                    // multi-position coupling is exercised.
                    let depth_two_rounds = backend
                        .draft_caps
                        .iter()
                        .filter(|&&cap| cap == 2)
                        .count();
                    assert!(
                        depth_two_rounds + 100 >= TRIALS,
                        "{label}/{mode_label}: too few depth-2 rounds \
                         ({depth_two_rounds}/{TRIALS})"
                    );
                    assert!(
                        backend
                            .draft_caps
                            .iter()
                            .all(|&cap| cap == 1 || cap == 2),
                        "{label}/{mode_label}: unexpected draft cap {:?}",
                        backend.draft_caps.iter().min()
                    );
                    assert!(
                        stats.total_drafted >= 2 * (TRIALS as u64 - 100)
                            && stats.total_drafted <= 2 * TRIALS as u64,
                        "{label}/{mode_label}: unexpected total_drafted {}",
                        stats.total_drafted
                    );
                } else {
                    assert_eq!(stats.total_rounds, 0, "{label}/{mode_label}");
                    assert!(
                        backend.draft_caps.is_empty(),
                        "{label}/{mode_label}"
                    );
                }
                if enabled && use_tree_verify && expect_tree_path {
                    assert!(
                        backend.tree_forward_calls > 5_000,
                        "{label}/{mode_label}: expected branching tree cycles, \
                         got {}",
                        backend.tree_forward_calls
                    );
                    assert!(
                        backend.linear_forward_calls > 20_000,
                        "{label}/{mode_label}: expected linear-tree fallback \
                         cycles, got {}",
                        backend.linear_forward_calls
                    );
                    assert_eq!(
                        backend.tree_forward_calls
                            + backend.linear_forward_calls,
                        TRIALS,
                        "{label}/{mode_label}: every draw must take one of the \
                         token-by-token tree paths"
                    );
                } else {
                    assert_eq!(
                        backend.tree_forward_calls, 0,
                        "{label}/{mode_label}: tree forward must not run"
                    );
                    assert_eq!(
                        backend.linear_forward_calls, TRIALS,
                        "{label}/{mode_label}: linear forward count"
                    );
                }
            }
        }
    }

    #[test]
    fn stochastic_hybrid_copy_block_verify_is_lossless_50k_trials() {
        const TRIALS: usize = 50_000;
        const TOL: f64 = 0.01;
        const EXACT_A: f64 = 0.45;
        // S(10) + [T0,A,C,X] + S(10): history suffix match is 11 tokens
        // (below the 12-token fast-path threshold), while the hybrid tail
        // extended by drafts [A,C] matches 13 tokens and appends one one-hot
        // context-copy token. Extra length/token depends on the sampled drafts.
        let suffix = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19];
        let mut prompt = Vec::with_capacity(24);
        prompt.extend_from_slice(&suffix);
        prompt.extend_from_slice(&[
            SELECTION_T0,
            SELECTION_A,
            SELECTION_C,
            SELECTION_X,
        ]);
        prompt.extend_from_slice(&suffix);
        assert_eq!(prompt.len(), 24);
        let spec = SpecConfig {
            enabled: true,
            max_draft_tokens: 2,
            use_context_copy: true,
            use_tree_verify: false,
            confidence_threshold: 0.0,
        };
        let (count_a, engine) = run_selection_bias_trials(
            SelectionBiasCase::top1_q0_at_or_above_thresh(),
            spec,
            TRIALS,
            &prompt,
            5,
            0x5EED_C0DE_0000,
        );
        let observed = count_a as f64 / TRIALS as f64;
        assert!(
            (observed - EXACT_A).abs() < TOL,
            "hybrid_copy/block_verify: observed A = {observed:.4} \
             ({count_a}/{TRIALS}), expected {EXACT_A:.4} ± {TOL:.2}"
        );
        let backend = engine.backend();
        assert_eq!(
            backend.draft_caps.len(),
            TRIALS,
            "context-copy fast path must not bypass DSpark"
        );
        assert!(
            backend.rounds_with_extra > 25_000,
            "expected hybrid copy extension to fire on most rounds, got {}",
            backend.rounds_with_extra
        );
        assert_eq!(
            backend.max_linear_forward_len, 4,
            "expected anchor + 2 drafts + 1 hybrid token forward"
        );
    }

    #[test]
    fn wall_decode_metrics_include_draft_verify_rollback_and_exclude_first_token() {
        let t0 = std::time::Instant::now();
        let t1 = t0 + std::time::Duration::from_millis(1_100);
        // 101 completion tokens => 100 post-prefill decode tokens over 1.1s wall.
        let (decode_secs, tps) = super::compute_wall_decode_metrics(
            101,
            Some(t0),
            Some(t1),
            0.90,
            0.12,
            0.90,
            0.01,
        );
        assert!((decode_secs - 1.1).abs() < 1e-6);
        assert!((tps - (100.0 / 1.1)).abs() < 1e-4);

        // Component sum (verify + draft + rollback) acts as lower bound if clock jitter occurs.
        let t_same = t0 + std::time::Duration::from_millis(500);
        let (decode_secs2, tps2) = super::compute_wall_decode_metrics(
            51,
            Some(t0),
            Some(t_same),
            0.90,
            0.12,
            0.90,
            0.01,
        );
        assert!((decode_secs2 - 1.03).abs() < 1e-6);
        assert!((tps2 - (50.0 / 1.03)).abs() < 1e-4);

        // Single-token generation has zero inter-token decode duration.
        assert_eq!(
            super::compute_wall_decode_metrics(1, Some(t0), Some(t0), 0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0)
        );
    }

    #[test]
    fn engine_stats_decode_secs_includes_draft_verify_and_rollback() {
        let mut engine = InferenceEngine::with_config(
            BatchRecordingBackend::new(32),
            None,
            SchedulerConfig::default(),
            SpecConfig {
                enabled: true,
                max_draft_tokens: 2,
                use_context_copy: false,
                use_tree_verify: false,
                confidence_threshold: 0.0,
            },
        );
        let result = engine
            .generate_blocking(
                vec![1, 2, 3, 4],
                SamplingParams {
                    max_tokens: 12,
                    temperature: 0.0,
                    ..SamplingParams::default()
                },
                |_| {},
            )
            .expect("generate");
        assert_eq!(result.stats.completion_tokens, 12);
        let t = &result.stats.spec_telemetry;
        let component_sum = t.verify_secs + t.draft_secs + t.rollback_secs;
        assert!(
            result.stats.decode_secs >= component_sum,
            "decode_secs ({}) must include verify+draft+rollback ({})",
            result.stats.decode_secs,
            component_sum
        );
        assert!(result.stats.prefill_secs > 0.0);
        let expected_tps = (result.stats.completion_tokens - 1) as f64 / result.stats.decode_secs;
        assert!(
            (result.stats.generation_tps - expected_tps).abs() < 1e-6,
            "generation_tps ({}) should equal (N-1)/decode_secs ({})",
            result.stats.generation_tps,
            expected_tps
        );
    }
}
