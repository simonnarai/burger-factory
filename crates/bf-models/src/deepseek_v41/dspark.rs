//! DeepSeek-V4.1-Flash DSpark 3-layer block drafter (weights, cache, and forward).

use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use bf_metal::{Buffer, CommandQueue, ComputeEncoder, ComputePipeline, Device, ResidencySet};
use bf_weights::config::DeepSeekV41TextConfig;
use bf_weights::SafetensorsStore;

use super::kernels::{DSPARK_SPARSE_Q_K, DeepSeekKernels, compute_yarn_rope_table};
use super::layer::{
    DeepSeekLayerWeights, ExpertLoad, LayerExpertStorage, LayerScratch, dspark_prefix,
    encode_expert_down, encode_expert_down_grouped, encode_expert_gate_up,
    encode_expert_gate_up_grouped, encode_local_attn_offset, encode_rope_offset, fill_rope_table,
    module_tensor_name,
};
use super::mla_dsa::MlaDsaKernels;

/// 3-stage sliding-window DSpark context cache.
pub struct DSparkCache {
    pub offset: usize,
    pub window_size: usize,
    pub ctx_len: usize,
    pub kv_window: [Buffer; 3],
}

impl DSparkCache {
    pub fn new(device: &Device, cfg: &DeepSeekV41TextConfig) -> Result<Self> {
        let window = cfg.sliding_window.max(1);
        let bytes = window * cfg.head_dim * 2;
        let kv_window = [
            device.new_buffer(bytes)?,
            device.new_buffer(bytes)?,
            device.new_buffer(bytes)?,
        ];
        Ok(Self {
            offset: 0,
            window_size: window,
            ctx_len: 0,
            kv_window,
        })
    }

    pub fn reset(&mut self) {
        self.offset = 0;
        self.ctx_len = 0;
    }
}

/// DSpark drafter weights (loaded from `language_model.mtp.{0,1,2}.*`).
pub struct DSparkWeights {
    pub stages: usize,
    pub layers: Vec<DeepSeekLayerWeights>,
    pub main_proj_w: Buffer,
    pub main_proj_s: Buffer,
    pub main_norm: Buffer,
    pub final_norm: Buffer,
    pub markov_embed: Buffer,
    pub markov_head: Buffer,
    pub confidence_proj: Buffer,
    pub markov_rank: usize,
    /// Tiny GPU-resident scratch: `[anchor, draft0, draft1, ...]` (`u32`).
    pub gpu_draft_tokens: Buffer,
    /// Tiny GPU-resident scratch: per-draft confidence (`f32`).
    pub gpu_draft_confs: Buffer,
    /// Tiny GPU-resident scratch: sparse draft support token IDs
    /// (`[DSPARK_GPU_BATCH_CAPACITY * block, DSPARK_SPARSE_Q_K]` u32).
    pub gpu_draft_q_ids: Buffer,
    /// Tiny GPU-resident scratch: sparse draft support probabilities (`f32`).
    pub gpu_draft_q_probs: Buffer,
    /// Tiny GPU-resident scratch: sparse draft support length per step (`u32`).
    pub gpu_draft_q_len: Buffer,
    /// Tiny GPU-resident scratch: per-step stochastic sampling uniforms (`f32`).
    pub gpu_draft_uniforms: Buffer,
    /// Tiny partial scratch for fused Markov-head argmax (`f32`).
    pub markov_argmax_vals: Buffer,
    /// Tiny partial scratch for fused Markov-head argmax (`u32`).
    pub markov_argmax_idx: Buffer,
    /// Persistent RoPE tables for up to 16 pending context rows fused into a
    /// draft-proposal command buffer (`[16, qk_rope_head_dim / 2]` f32 each).
    pub gpu_ctx_cos: Buffer,
    pub gpu_ctx_sin: Buffer,
    /// Fused DSpark pre-head norm + 2-pass top-64 Markov sampling pipelines
    /// and scratch (compiled directly from `sampling.metal` so `kernels.rs`
    /// stays untouched). `None` on non-Metal platforms or compilation fallback.
    fused_sampling: Option<DSparkFusedSampling>,
    /// Reusable output rings for standalone `propose_hidden` /
    /// `markov_step_and_confidence` helpers. Two slots keep a previously
    /// returned buffer valid across the next call.
    proposal_hidden_pool: Mutex<DSparkBufferRing>,
    proposal_logits_pool: Mutex<DSparkBufferRing>,
    markov_bias_pool: Mutex<DSparkBufferRing>,
    markov_confidence_pool: Mutex<DSparkBufferRing>,
    markov_embeddings_pool: Mutex<DSparkBufferRing>,
}

/// Round-robin pool of growable reusable Metal buffers.
struct DSparkBufferRing {
    slots: Vec<Buffer>,
    next: usize,
}

impl DSparkBufferRing {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            next: 0,
        }
    }

    fn take(&mut self, device: &Device, min_bytes: usize) -> Result<Buffer> {
        const SLOTS: usize = 2;
        let needed = min_bytes.max(1);
        if self.slots.is_empty() {
            self.slots.reserve(SLOTS);
            for _ in 0..SLOTS {
                self.slots.push(device.new_buffer(needed)?);
            }
        } else if self.slots.iter().any(|slot| slot.len() < needed) {
            for slot in &mut self.slots {
                if slot.len() < needed {
                    *slot = device.new_buffer(needed)?;
                }
            }
        }
        let idx = self.next % self.slots.len();
        self.next = (idx + 1) % self.slots.len();
        Ok(self.slots[idx].clone())
    }
}

/// Result of parallel DSpark draft proposal.
pub struct ProposalHidden {
    pub logits: Buffer,
    pub hidden: Buffer,
    pub rows: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
}

/// Result of the Markov head + confidence head step.
pub struct MarkovConfidence {
    pub bias: Buffer,
    pub confidence: Buffer,
    pub embeddings: Buffer,
    pub rows: usize,
    pub vocab_size: usize,
    pub markov_rank: usize,
}

/// Sampling parameters for GPU stochastic DSpark draft proposal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DSparkSamplingConfig {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
}

/// Result of GPU stochastic DSpark draft proposal.
#[derive(Debug, Clone, Default)]
pub struct StochasticDraftResult {
    pub tokens: Vec<u32>,
    pub q_ids: Vec<Vec<u32>>,
    pub q_probs: Vec<Vec<f64>>,
    pub confidences: Vec<f32>,
}

/// Unified result of single-stream DSpark draft proposal (greedy or stochastic),
/// used by distributed parallel drafting where each rank drafts its own stream
/// independently in a single command buffer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SingleStreamDraftResult {
    pub tokens: Vec<u32>,
    pub confidences: Vec<f32>,
    /// Populated only for stochastic proposals; empty for greedy one-hot drafts.
    pub q_ids: Vec<Vec<u32>>,
    /// Populated only for stochastic proposals; empty for greedy one-hot drafts.
    pub q_probs: Vec<Vec<f64>>,
}

impl From<StochasticDraftResult> for SingleStreamDraftResult {
    fn from(res: StochasticDraftResult) -> Self {
        Self {
            tokens: res.tokens,
            confidences: res.confidences,
            q_ids: res.q_ids,
            q_probs: res.q_probs,
        }
    }
}

/// Requests covered by the pre-allocated GPU draft token/confidence buffers.
const DSPARK_GPU_BATCH_CAPACITY: usize = 8;
/// Concurrent requests fused into a single batched proposal command buffer.
const DSPARK_BATCH_FAST_MAX_REQS: usize = 4;
/// Maximum pending context rows that can be fused into one draft-proposal
/// command buffer (matches the 16-row verify/ragged-batch row cap).
const DSPARK_FUSED_CONTEXT_MAX_ROWS: usize = 16;

/// Embedded source for `metal/deepseek_v41/sampling.metal` (compiled directly
/// inside `DSparkWeights` so `kernels.rs` stays untouched).
#[cfg(any(target_os = "macos", test))]
const DSPARK_SAMPLING_METAL_SRC: &str =
    include_str!("../../../../metal/deepseek_v41/sampling.metal");

/// Must match `V41_DSPARK_*` constants in `metal/deepseek_v41/sampling.metal`.
const DSPARK_FUSED_TOP_CAP: usize = 64;
const DSPARK_FUSED_TILE_MAX_ROWS: usize = 1024;
const DSPARK_FUSED_MAX_TGS: usize = 256;
const DSPARK_FUSED_PREFERRED_TGS: usize = 160;
const DSPARK_FUSED_MAX_RANK: usize = 512;
#[cfg(any(target_os = "macos", test))]
const DSPARK_FUSED_HIST_BINS: usize = 512;
#[cfg(any(target_os = "macos", test))]
const DSPARK_FUSED_FALLBACK_STAGE: usize = 1024;

/// Parse the `BF_DSPARK_FUSED_MARKOV` env flag (default OFF — opt-in via
/// `BF_DSPARK_FUSED_MARKOV=1`, because the 160-TG 4-pass radix tile pass was
/// measured +2–3 ms/step slower on M5 Ultra than the legacy Markov pipeline).
fn parse_dspark_fused_markov_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
                || v.eq_ignore_ascii_case("on") =>
        {
            true
        }
        _ => false,
    }
}

/// Cached `BF_DSPARK_FUSED_MARKOV` kill-switch (default ON; set to `0` to A/B
/// against the legacy multi-kernel Markov sampling pipeline).
fn dspark_fused_markov_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_dspark_fused_markov_env(std::env::var("BF_DSPARK_FUSED_MARKOV").ok().as_deref())
    })
}

/// Tile threadgroup count for Pass 1 of fused DSpark Markov sampling.
///
/// Uses 160 TGs (exactly 2 full waves on M5 Ultra's 80 GPU cores) whenever
/// each tile holds `128..=1024` vocab rows (for `vocab = 129,280`, each TG
/// processes an exact 808-row tile). Falls back to `ceil(vocab / 1024)`.
fn dspark_fused_markov_num_tgs(vocab_size: usize) -> usize {
    if vocab_size == 0 {
        return 0;
    }
    if (DSPARK_FUSED_PREFERRED_TGS * 128..=DSPARK_FUSED_PREFERRED_TGS * DSPARK_FUSED_TILE_MAX_ROWS)
        .contains(&vocab_size)
    {
        DSPARK_FUSED_PREFERRED_TGS
    } else {
        vocab_size.div_ceil(DSPARK_FUSED_TILE_MAX_ROWS).max(1)
    }
}

/// Rows owned by each Pass-1 tile (guaranteed `<= 1024` for eligible vocabs).
fn dspark_fused_markov_tile_size(vocab_size: usize, num_tgs: usize) -> usize {
    if vocab_size == 0 || num_tgs == 0 {
        return 0;
    }
    vocab_size.div_ceil(num_tgs)
}

/// Per-tile candidate cap emitted by Pass 1 (`<= 64`).
fn dspark_fused_markov_k_tile(top_k: u32, vocab_size: usize) -> u32 {
    let cap = DSPARK_FUSED_TOP_CAP.min(vocab_size) as u32;
    if top_k > 0 && (top_k as usize) < vocab_size && (top_k as usize) <= DSPARK_FUSED_TOP_CAP {
        top_k
    } else {
        cap
    }
}

/// Whether the indirect top-512 fallback must be encoded after Pass 2.
///
/// When `vocab_size <= 64` or `1 <= top_k <= 64`, Pass 2 is mathematically
/// guaranteed to hold the exact filtered distribution in top-64, so zero
/// indirect fallback dispatches are encoded (2 launches + 1 barrier/step).
fn dspark_fused_markov_needs_fallback(top_k: u32, vocab_size: usize) -> bool {
    !(vocab_size <= DSPARK_FUSED_TOP_CAP
        || (top_k > 0 && (top_k as usize) <= DSPARK_FUSED_TOP_CAP))
}

/// Whether a stochastic draft step is eligible for the fused 2-pass kernel.
fn dspark_fused_markov_eligible(vocab_size: usize, rank: usize, temperature: f32) -> bool {
    if vocab_size == 0
        || vocab_size > DSPARK_FUSED_MAX_TGS * DSPARK_FUSED_TILE_MAX_ROWS
        || rank == 0
        || rank > DSPARK_FUSED_MAX_RANK
        || !temperature.is_finite()
        || !(temperature > 0.0)
    {
        return false;
    }
    let inv_temp = 1.0f32 / temperature;
    let num_tgs = dspark_fused_markov_num_tgs(vocab_size);
    let tile_size = dspark_fused_markov_tile_size(vocab_size, num_tgs);
    inv_temp.is_finite()
        && inv_temp > 0.0
        && num_tgs > 0
        && num_tgs <= DSPARK_FUSED_MAX_TGS
        && tile_size > 0
        && tile_size <= DSPARK_FUSED_TILE_MAX_ROWS
}

/// Byte sizes of the scratch buffers owned by [`DSparkFusedSampling`].
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DSparkFusedSamplingBufferBytes {
    tile_max: usize,
    tile_sum: usize,
    tile_cand_val: usize,
    tile_cand_id: usize,
    fb_meta: usize,
    indirect_stage1: usize,
    indirect_finalize: usize,
    fb_hist: usize,
    fb_fast_count: usize,
    fb_cand_val: usize,
    fb_cand_id: usize,
}

#[cfg(any(target_os = "macos", test))]
fn dspark_fused_sampling_buffer_bytes() -> DSparkFusedSamplingBufferBytes {
    let tile_stats = DSPARK_FUSED_MAX_TGS * 4;
    let tile_cands = DSPARK_FUSED_MAX_TGS * DSPARK_FUSED_TOP_CAP * 4;
    DSparkFusedSamplingBufferBytes {
        tile_max: tile_stats,
        tile_sum: tile_stats,
        tile_cand_val: tile_cands,
        tile_cand_id: tile_cands,
        fb_meta: 16,
        indirect_stage1: 16,
        indirect_finalize: 16,
        fb_hist: DSPARK_FUSED_HIST_BINS * 4,
        fb_fast_count: 16,
        fb_cand_val: DSPARK_FUSED_FALLBACK_STAGE * 4,
        fb_cand_id: DSPARK_FUSED_FALLBACK_STAGE * 4,
    }
}

fn set_u32(enc: &mut ComputeEncoder<'_>, index: u32, value: u32) {
    enc.set_bytes(index, &value.to_le_bytes());
}

fn set_f32(enc: &mut ComputeEncoder<'_>, index: u32, value: f32) {
    enc.set_bytes(index, &value.to_le_bytes());
}

/// Fused DSpark pre-head norm and 2-pass top-64 Markov sampling pipelines +
/// private scratch buffers (compiled from `metal/deepseek_v41/sampling.metal`).
struct DSparkFusedSampling {
    hc_pre_mix_and_norm_bf16: ComputePipeline,
    tile_topk64_f32: ComputePipeline,
    merge_sample_topk64_f32: ComputePipeline,
    fallback_stage1_f32: ComputePipeline,
    fallback_finalize_f32: ComputePipeline,
    tile_max: Buffer,
    tile_sum: Buffer,
    tile_cand_val: Buffer,
    tile_cand_id: Buffer,
    fb_meta: Buffer,
    indirect_stage1: Buffer,
    indirect_finalize: Buffer,
    fb_hist: Buffer,
    fb_fast_count: Buffer,
    fb_cand_val: Buffer,
    fb_cand_id: Buffer,
}

impl DSparkFusedSampling {
    #[cfg(target_os = "macos")]
    fn new(device: &Device) -> Result<Self> {
        let lib = device.compile_library(DSPARK_SAMPLING_METAL_SRC, true)?;
        let sz = dspark_fused_sampling_buffer_bytes();
        Ok(Self {
            hc_pre_mix_and_norm_bf16: lib.get_pipeline("dspark_hc_pre_mix_and_norm_bf16")?,
            tile_topk64_f32: lib.get_pipeline("dspark_markov_tile_topk64_f32")?,
            merge_sample_topk64_f32: lib.get_pipeline("dspark_markov_merge_sample_topk64_f32")?,
            fallback_stage1_f32: lib.get_pipeline("dspark_markov_fallback_stage1_f32")?,
            fallback_finalize_f32: lib.get_pipeline("dspark_markov_fallback_finalize_f32")?,
            tile_max: device.new_buffer(sz.tile_max)?,
            tile_sum: device.new_buffer(sz.tile_sum)?,
            tile_cand_val: device.new_buffer(sz.tile_cand_val)?,
            tile_cand_id: device.new_buffer(sz.tile_cand_id)?,
            fb_meta: device.new_buffer(sz.fb_meta)?,
            indirect_stage1: device.new_buffer(sz.indirect_stage1)?,
            indirect_finalize: device.new_buffer(sz.indirect_finalize)?,
            fb_hist: device.new_buffer(sz.fb_hist)?,
            fb_fast_count: device.new_buffer(sz.fb_fast_count)?,
            fb_cand_val: device.new_buffer(sz.fb_cand_val)?,
            fb_cand_id: device.new_buffer(sz.fb_cand_id)?,
        })
    }

    fn register_residency(&self, set: &ResidencySet) {
        set.add_buffer(&self.tile_max);
        set.add_buffer(&self.tile_sum);
        set.add_buffer(&self.tile_cand_val);
        set.add_buffer(&self.tile_cand_id);
        set.add_buffer(&self.fb_meta);
        set.add_buffer(&self.indirect_stage1);
        set.add_buffer(&self.indirect_finalize);
        set.add_buffer(&self.fb_hist);
        set.add_buffer(&self.fb_fast_count);
        set.add_buffer(&self.fb_cand_val);
        set.add_buffer(&self.fb_cand_id);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hc_pre_mix_and_norm_bf16(
        &self,
        enc: &mut ComputeEncoder<'_>,
        h: &Buffer,
        pre: &Buffer,
        norm_w: &Buffer,
        pre_out: &Buffer,
        norm_out: &Buffer,
        t: u32,
        d: u32,
        eps: f32,
    ) {
        if t == 0 || d == 0 {
            return;
        }
        enc.set_pipeline(&self.hc_pre_mix_and_norm_bf16);
        enc.set_buffer(0, h, 0);
        enc.set_buffer(1, pre, 0);
        enc.set_buffer(2, norm_w, 0);
        enc.set_buffer(3, pre_out, 0);
        enc.set_buffer(4, norm_out, 0);
        set_u32(enc, 5, t);
        set_u32(enc, 6, d);
        set_f32(enc, 7, eps);
        enc.dispatch_threadgroups((t as usize, 1, 1), (1024, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_markov_sample_step(
        &self,
        enc: &mut ComputeEncoder<'_>,
        token_buf: &Buffer,
        token_slot: u32,
        markov_embed: &Buffer,
        markov_head: &Buffer,
        base_logits: &Buffer,
        base_logits_offset: usize,
        out_logits_fallback: &Buffer,
        hidden: &Buffer,
        hidden_offset: usize,
        confidence_proj: &Buffer,
        out_confs: &Buffer,
        conf_offset: usize,
        hidden_size: u32,
        vocab_size: u32,
        rank: u32,
        out_token_slot: u32,
        out_q_ids: &Buffer,
        out_q_probs: &Buffer,
        out_q_len: &Buffer,
        out_q_row: u32,
        sampling: DSparkSamplingConfig,
        uniforms: &Buffer,
        uniform_idx: u32,
    ) {
        let vocab_usize = vocab_size as usize;
        let num_tgs = dspark_fused_markov_num_tgs(vocab_usize);
        let tile_size = dspark_fused_markov_tile_size(vocab_usize, num_tgs);
        let k_tile = dspark_fused_markov_k_tile(sampling.top_k, vocab_usize);
        let inv_temp = 1.0f32 / sampling.temperature;
        let topk_denom = u32::from(
            sampling.top_k > 0
                && sampling.top_k < vocab_size
                && sampling.top_k <= DSPARK_SPARSE_Q_K as u32,
        );

        // Pass 1: fused token lookup + confidence head (TG 0) + Markov dot +
        // base_logits add + online tile (max, sum_exp) + exact per-tile top-k_tile.
        enc.set_pipeline(&self.tile_topk64_f32);
        enc.set_buffer(0, token_buf, 0);
        enc.set_buffer(1, markov_embed, 0);
        enc.set_buffer(2, markov_head, 0);
        enc.set_buffer(3, base_logits, base_logits_offset);
        enc.set_buffer(4, hidden, hidden_offset);
        enc.set_buffer(5, confidence_proj, 0);
        enc.set_buffer(6, out_confs, conf_offset);
        enc.set_buffer(7, &self.tile_max, 0);
        enc.set_buffer(8, &self.tile_sum, 0);
        enc.set_buffer(9, &self.tile_cand_val, 0);
        enc.set_buffer(10, &self.tile_cand_id, 0);
        set_u32(enc, 11, vocab_size);
        set_u32(enc, 12, rank);
        set_u32(enc, 13, hidden_size);
        set_u32(enc, 14, token_slot);
        set_f32(enc, 15, inv_temp);
        set_u32(enc, 16, num_tgs as u32);
        set_u32(enc, 17, tile_size as u32);
        set_u32(enc, 18, k_tile);
        set_u32(enc, 19, topk_denom);
        enc.dispatch_threadgroups((num_tgs, 1, 1), (256, 1, 1));
        enc.memory_barrier_buffers();

        // Pass 2: exact global (max, sum_exp) + exact top-k_tile radix select +
        // sort + top_k / top_p / min_p / renorm / CDF sample.
        enc.set_pipeline(&self.merge_sample_topk64_f32);
        enc.set_buffer(0, &self.tile_max, 0);
        enc.set_buffer(1, &self.tile_sum, 0);
        enc.set_buffer(2, &self.tile_cand_val, 0);
        enc.set_buffer(3, &self.tile_cand_id, 0);
        enc.set_buffer(4, token_buf, 0);
        enc.set_buffer(5, out_q_ids, 0);
        enc.set_buffer(6, out_q_probs, 0);
        enc.set_buffer(7, out_q_len, 0);
        enc.set_buffer(8, &self.fb_meta, 0);
        enc.set_buffer(9, &self.indirect_stage1, 0);
        enc.set_buffer(10, &self.indirect_finalize, 0);
        enc.set_buffer(11, &self.fb_hist, 0);
        enc.set_buffer(12, &self.fb_fast_count, 0);
        enc.set_buffer(13, uniforms, 0);
        set_u32(enc, 14, vocab_size);
        set_u32(enc, 15, num_tgs as u32);
        set_u32(enc, 16, k_tile);
        set_u32(enc, 17, out_token_slot);
        set_u32(enc, 18, out_q_row);
        set_u32(enc, 19, sampling.top_k);
        set_f32(enc, 20, sampling.top_p);
        set_f32(enc, 21, sampling.min_p);
        set_u32(enc, 22, uniform_idx);
        enc.dispatch_threadgroups((1, 1, 1), (1024, 1, 1));

        // Rare exact top-512 indirect fallback (0 TGs on fast path; omitted
        // entirely when `vocab_size <= 64` or `1 <= top_k <= 64`).
        if dspark_fused_markov_needs_fallback(sampling.top_k, vocab_usize) {
            enc.memory_barrier_buffers();
            enc.set_pipeline(&self.fallback_stage1_f32);
            enc.set_buffer(0, token_buf, 0);
            enc.set_buffer(1, markov_embed, 0);
            enc.set_buffer(2, markov_head, 0);
            enc.set_buffer(3, base_logits, base_logits_offset);
            enc.set_buffer(4, out_logits_fallback, 0);
            enc.set_buffer(5, &self.fb_meta, 0);
            enc.set_buffer(6, &self.fb_hist, 0);
            enc.set_buffer(7, &self.fb_fast_count, 0);
            enc.set_buffer(8, &self.fb_cand_val, 0);
            enc.set_buffer(9, &self.fb_cand_id, 0);
            set_u32(enc, 10, vocab_size);
            set_u32(enc, 11, rank);
            set_u32(enc, 12, token_slot);
            set_f32(enc, 13, inv_temp);
            enc.dispatch_threadgroups_indirect(&self.indirect_stage1, 0, (256, 1, 1));
            enc.memory_barrier_buffers();

            enc.set_pipeline(&self.fallback_finalize_f32);
            enc.set_buffer(0, out_logits_fallback, 0);
            enc.set_buffer(1, &self.fb_meta, 0);
            enc.set_buffer(2, &self.fb_hist, 0);
            enc.set_buffer(3, &self.fb_fast_count, 0);
            enc.set_buffer(4, &self.fb_cand_val, 0);
            enc.set_buffer(5, &self.fb_cand_id, 0);
            enc.set_buffer(6, token_buf, 0);
            enc.set_buffer(7, out_q_ids, 0);
            enc.set_buffer(8, out_q_probs, 0);
            enc.set_buffer(9, out_q_len, 0);
            enc.set_buffer(10, uniforms, 0);
            set_u32(enc, 11, vocab_size);
            set_f32(enc, 12, inv_temp);
            set_u32(enc, 13, out_token_slot);
            set_u32(enc, 14, out_q_row);
            set_u32(enc, 15, sampling.top_k);
            set_f32(enc, 16, sampling.top_p);
            set_f32(enc, 17, sampling.min_p);
            set_u32(enc, 18, uniform_idx);
            enc.dispatch_threadgroups_indirect(&self.indirect_finalize, 0, (1024, 1, 1));
        }
    }
}

/// Byte size of one persistent fused-context RoPE table.
fn dspark_fused_context_rope_bytes(cfg: &DeepSeekV41TextConfig) -> usize {
    let row_bytes = (cfg.qk_rope_head_dim / 2).max(1) * 4;
    DSPARK_FUSED_CONTEXT_MAX_ROWS * row_bytes
}

/// Geometry of one DSpark context append into a sliding-window cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AppendContextGeometry {
    start: usize,
    old_ctx_len: usize,
    new_ctx_len: usize,
    new_offset: usize,
}

/// Validate and compute where `t` context rows append into `cache`.
fn dspark_append_context_geometry(
    cache_offset: usize,
    cache_ctx_len: usize,
    window: usize,
    t: usize,
    start_offset: Option<usize>,
) -> Result<AppendContextGeometry> {
    let start = match start_offset {
        Some(s) => {
            if cache_offset != 0 && cache_offset != s {
                bail!(
                    "DSpark context not contiguous: cache={cache_offset}, append={s}",
                );
            }
            s
        }
        None => cache_offset,
    };
    let total_rows = cache_ctx_len + t;
    Ok(AppendContextGeometry {
        start,
        old_ctx_len: cache_ctx_len,
        new_ctx_len: total_rows.min(window),
        new_offset: start + t,
    })
}

/// Fill an immutable (shared-handle) RoPE table buffer on the host.
///
/// GPU command buffers that read these buffers are only committed after this
/// host write, and callers synchronize before reusing them on the next step.
fn fill_rope_table_shared(
    cos_buf: &Buffer,
    sin_buf: &Buffer,
    positions: &[i64],
    cfg: &DeepSeekV41TextConfig,
) -> Result<()> {
    if positions.is_empty() {
        return Ok(());
    }
    let (cos, sin) = compute_yarn_rope_table(
        positions,
        cfg.qk_rope_head_dim,
        cfg.rope_theta,
        0,
        cfg.rope_scaling.factor,
        cfg.rope_scaling.beta_fast,
        cfg.rope_scaling.beta_slow,
    );
    let cos_bytes = bytemuck::cast_slice(&cos);
    let sin_bytes = bytemuck::cast_slice(&sin);
    if cos_bytes.len() > cos_buf.len() || sin_bytes.len() > sin_buf.len() {
        bail!("RoPE table exceeds scratch buffer capacity");
    }
    // SAFETY: no GPU command buffer reading these buffers is in flight during
    // host staging; the caller commits a new command buffer afterwards and
    // waits for completion before the next host overwrite.
    unsafe {
        std::ptr::copy_nonoverlapping(
            cos_bytes.as_ptr(),
            cos_buf.as_mut_ptr(),
            cos_bytes.len(),
        );
        std::ptr::copy_nonoverlapping(
            sin_bytes.as_ptr(),
            sin_buf.as_mut_ptr(),
            sin_bytes.len(),
        );
    }
    Ok(())
}

/// Byte sizes of the fixed GPU draft scratch buffers.
///
/// Each request keeps one anchor + `block` draft token slots and `block`
/// confidence slots, for up to [`DSPARK_GPU_BATCH_CAPACITY`] requests.
fn dspark_gpu_draft_buffer_bytes(block: usize) -> (usize, usize) {
    let tokens = (DSPARK_GPU_BATCH_CAPACITY * (block + 1))
        .saturating_mul(4)
        .max(64);
    let confs = (DSPARK_GPU_BATCH_CAPACITY * block)
        .saturating_mul(4)
        .max(64);
    (tokens, confs)
}

/// Byte sizes of the fixed GPU sparse-Q and sampling-uniform scratch buffers.
///
/// Each draft step of up to [`DSPARK_GPU_BATCH_CAPACITY`] requests owns one
/// top-512 `(id, prob)` support row, a support length slot, and a sampling
/// uniform slot, for up to `block` steps per request.
fn dspark_gpu_sparse_q_buffer_bytes(block: usize) -> (usize, usize, usize, usize) {
    let q_entries = DSPARK_GPU_BATCH_CAPACITY
        .saturating_mul(block)
        .saturating_mul(DSPARK_SPARSE_Q_K);
    let q_ids = q_entries.saturating_mul(4).max(64);
    let q_probs = q_entries.saturating_mul(4).max(64);
    let q_len = DSPARK_GPU_BATCH_CAPACITY
        .saturating_mul(block)
        .saturating_mul(4)
        .max(64);
    let uniforms = DSPARK_GPU_BATCH_CAPACITY
        .saturating_mul(block)
        .saturating_mul(4)
        .max(64);
    (q_ids, q_probs, q_len, uniforms)
}

/// Token slot for request `req_idx` inside `gpu_draft_tokens`.
///
/// Slot `0` holds the anchor and slots `1..=block` hold proposed drafts, so
/// each request owns `block + 1` contiguous slots.
fn dspark_batch_token_slot(req_idx: usize, block: usize, slot_in_req: usize) -> usize {
    req_idx * (block + 1) + slot_in_req
}

/// Confidence slot for draft position `pos` of request `req_idx`.
fn dspark_batch_conf_slot(req_idx: usize, block: usize, pos: usize) -> usize {
    req_idx * block + pos
}

/// Sparse-Q row / uniform slot for draft position `pos` of request `req_idx`.
///
/// The same index selects the `gpu_draft_q_ids` / `gpu_draft_q_probs` row,
/// the `gpu_draft_q_len` slot, and the `gpu_draft_uniforms` slot.
fn dspark_batch_q_row(req_idx: usize, block: usize, pos: usize) -> usize {
    req_idx * block + pos
}

/// First proposal row of request `req_idx` in the fused layer scratch layout.
fn dspark_batch_row_start(req_idx: usize, block: usize) -> usize {
    req_idx * block
}

/// Total transformer rows for `req_count` fused request blocks.
fn dspark_batch_layer_rows(req_count: usize, block: usize) -> usize {
    req_count * block
}

/// Number of proposal rows that feed the expensive final norm + LM head.
///
/// The DSpark transformer always evaluates full `block`-row proposal blocks
/// (block attention is non-causal), but only the first `requested` rows need
/// final-norm and vocabulary projections.
fn dspark_head_rows(requested: usize, total_rows: usize) -> usize {
    requested.min(total_rows)
}

impl DSparkWeights {
    pub fn load(
        device: &Device,
        store: &SafetensorsStore,
        cfg: &DeepSeekV41TextConfig,
    ) -> Result<Self> {
        let stages = cfg.num_nextn_predict_layers;
        if stages == 0 || stages > 3 {
            bail!("DSpark requires 1..=3 stages, got {stages}");
        }
        let mut layers = Vec::with_capacity(stages);
        for stage in 0..stages {
            let prefix = dspark_prefix(stage);
            let layer = DeepSeekLayerWeights::load_module(
                device,
                store,
                cfg,
                &prefix,
                stage,
                cfg.num_hidden_layers + stage,
                cfg.dspark_n_routed_experts,
                cfg.dspark_num_experts_per_tok,
                ExpertLoad::AllResident {
                    packed_scales: false,
                },
            )
            .with_context(|| format!("loading DSpark stage {stage}"))?;
            layers.push(layer);
        }

        let p0 = dspark_prefix(0);
        let load_req = |prefix: &str, suffix: &str| -> Result<Buffer> {
            let name = module_tensor_name(prefix, suffix);
            if !store.contains(&name) {
                return Err(anyhow!("missing tensor `{name}`"));
            }
            Ok(store
                .load_to_metal(device, &name)
                .with_context(|| format!("loading `{name}`"))?)
        };

        let main_proj_w = load_req(&p0, "main_proj.weight")?;
        let main_proj_s = load_req(&p0, "main_proj.scales")?;
        let main_norm = load_req(&p0, "main_norm.weight")?;

        let last = dspark_prefix(stages - 1);
        let final_norm = load_req(&last, "norm.weight")?;
        let markov_embed = load_req(&last, "markov_head.embed.weight")?;
        let markov_head = load_req(&last, "markov_head.head.weight")?;
        let confidence_proj = load_req(&last, "confidence_head.proj.weight")?;
        let block = cfg.dspark_block_size.max(1);
        let (gpu_draft_tokens_bytes, gpu_draft_confs_bytes) =
            dspark_gpu_draft_buffer_bytes(block);
        let gpu_draft_tokens = device.new_buffer(gpu_draft_tokens_bytes)?;
        let gpu_draft_confs = device.new_buffer(gpu_draft_confs_bytes)?;
        let (
            gpu_draft_q_ids_bytes,
            gpu_draft_q_probs_bytes,
            gpu_draft_q_len_bytes,
            gpu_draft_uniforms_bytes,
        ) = dspark_gpu_sparse_q_buffer_bytes(block);
        let gpu_draft_q_ids = device.new_buffer(gpu_draft_q_ids_bytes)?;
        let gpu_draft_q_probs = device.new_buffer(gpu_draft_q_probs_bytes)?;
        let gpu_draft_q_len = device.new_buffer(gpu_draft_q_len_bytes)?;
        let gpu_draft_uniforms = device.new_buffer(gpu_draft_uniforms_bytes)?;
        let n_partials = cfg.vocab_size.div_ceil(128).max(1);
        let markov_argmax_vals = device.new_buffer(n_partials * 4)?;
        let markov_argmax_idx = device.new_buffer(n_partials * 4)?;
        let ctx_rope_bytes = dspark_fused_context_rope_bytes(cfg);
        let gpu_ctx_cos = device.new_buffer(ctx_rope_bytes)?;
        let gpu_ctx_sin = device.new_buffer(ctx_rope_bytes)?;
        #[cfg(target_os = "macos")]
        let fused_sampling = match DSparkFusedSampling::new(device) {
            Ok(fs) => Some(fs),
            Err(err) => {
                eprintln!(
                    "warning: DSparkFusedSampling compile failed, falling back to legacy sampling: {err}"
                );
                None
            }
        };
        #[cfg(not(target_os = "macos"))]
        let fused_sampling = None;

        Ok(Self {
            stages,
            layers,
            main_proj_w,
            main_proj_s,
            main_norm,
            final_norm,
            markov_embed,
            markov_head,
            confidence_proj,
            markov_rank: cfg.dspark_markov_rank.max(1),
            gpu_draft_tokens,
            gpu_draft_confs,
            gpu_draft_q_ids,
            gpu_draft_q_probs,
            gpu_draft_q_len,
            gpu_draft_uniforms,
            markov_argmax_vals,
            markov_argmax_idx,
            gpu_ctx_cos,
            gpu_ctx_sin,
            fused_sampling,
            proposal_hidden_pool: Mutex::new(DSparkBufferRing::new()),
            proposal_logits_pool: Mutex::new(DSparkBufferRing::new()),
            markov_bias_pool: Mutex::new(DSparkBufferRing::new()),
            markov_confidence_pool: Mutex::new(DSparkBufferRing::new()),
            markov_embeddings_pool: Mutex::new(DSparkBufferRing::new()),
        })
    }

    /// Register all persistent Metal buffers owned by DSpark into `set`.
    pub fn register_residency(&self, set: &ResidencySet) {
        for layer in &self.layers {
            layer.register_residency(set);
        }
        set.add_buffer(&self.main_proj_w);
        set.add_buffer(&self.main_proj_s);
        set.add_buffer(&self.main_norm);
        set.add_buffer(&self.final_norm);
        set.add_buffer(&self.markov_embed);
        set.add_buffer(&self.markov_head);
        set.add_buffer(&self.confidence_proj);
        if let Some(fs) = self.fused_sampling.as_ref() {
            fs.register_residency(set);
        }
    }

    /// Project concatenated `[37,38,39]` target hidden states and append to all
    /// three stages' context KV caches.
    ///
    /// Standalone synchronous path used by prefill and snapshot flushes. The
    /// encoder body is shared with the fused draft-proposal command buffer via
    /// [`Self::encode_append_context_into`].
    #[allow(clippy::too_many_arguments)]
    pub fn append_context(
        &self,
        _device: &Device,
        queue: &CommandQueue,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        cache: &mut DSparkCache,
        main_hidden: &Buffer,
        t: usize,
        start_offset: Option<usize>,
        scratch: &mut LayerScratch,
    ) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        if t > scratch.max_rows {
            bail!("DSpark append_context rows {t} exceeds scratch max_rows {}", scratch.max_rows);
        }
        let geometry;
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            geometry = self.encode_append_context_into(
                &mut enc,
                cfg,
                kernels,
                mla_kernels,
                cache,
                main_hidden,
                t,
                start_offset,
                scratch,
            )?;
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;

        cache.offset = geometry.new_offset;
        cache.ctx_len = geometry.new_ctx_len;
        Ok(())
    }

    /// Maximum number of pending context rows that fit in the persistent
    /// fused-context RoPE tables.
    fn fused_context_rope_capacity_rows(&self, cfg: &DeepSeekV41TextConfig) -> usize {
        let row_bytes = (cfg.qk_rope_head_dim / 2).max(1) * 4;
        self.gpu_ctx_cos
            .len()
            .min(self.gpu_ctx_sin.len())
            .checked_div(row_bytes)
            .unwrap_or(0)
    }

    /// Encode the `append_context` stages into an existing compute encoder.
    ///
    /// Does not mutate `cache`; the caller commits and waits for the command
    /// buffer and then applies `new_offset` / `new_ctx_len` from the returned
    /// geometry. Uses the persistent `gpu_ctx_cos` / `gpu_ctx_sin` RoPE tables
    /// for up to 16 rows so a following proposal encoded into the same command
    /// buffer can freely reuse `scratch.cos_main` / `scratch.sin_main`.
    #[allow(clippy::too_many_arguments)]
    fn encode_append_context_into(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        cache: &DSparkCache,
        main_hidden: &Buffer,
        t: usize,
        start_offset: Option<usize>,
        scratch: &mut LayerScratch,
    ) -> Result<AppendContextGeometry> {
        let geometry = dspark_append_context_geometry(
            cache.offset,
            cache.ctx_len,
            cache.window_size,
            t,
            start_offset,
        )?;
        if t == 0 {
            return Ok(geometry);
        }
        if t > scratch.max_rows {
            bail!("DSpark append_context rows {t} exceeds scratch max_rows {}", scratch.max_rows);
        }
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let eps = cfg.rms_norm_eps;
        let window = cache.window_size;
        let old_ctx_len = geometry.old_ctx_len;
        let total_rows = old_ctx_len + t;
        let target_layers = cfg.dspark_target_layer_ids.len().max(1).max(3);
        let main_in = target_layers * d;

        let mut stack_positions = [0i64; 32];
        let mut heap_positions = Vec::new();
        let positions: &[i64] = if t <= stack_positions.len() {
            for (i, slot) in stack_positions[..t].iter_mut().enumerate() {
                *slot = geometry.start as i64 + i as i64;
            }
            &stack_positions[..t]
        } else {
            heap_positions.reserve(t);
            for i in 0..t as i64 {
                heap_positions.push(geometry.start as i64 + i);
            }
            &heap_positions
        };
        let capacity = self.fused_context_rope_capacity_rows(cfg);
        let (cos_buf, sin_buf) = if t <= capacity {
            fill_rope_table_shared(&self.gpu_ctx_cos, &self.gpu_ctx_sin, positions, cfg)?;
            (&self.gpu_ctx_cos, &self.gpu_ctx_sin)
        } else {
            fill_rope_table(
                &mut scratch.cos_main,
                &mut scratch.sin_main,
                positions,
                false,
                cfg,
            )?;
            (&scratch.cos_main, &scratch.sin_main)
        };

        let s = &*scratch;
        kernels.act_quant_fp8_gs32(
            enc,
            main_hidden,
            &s.dspark_main_q,
            t as u32,
            main_in as u32,
        );
        enc.memory_barrier_buffers();
        kernels.mxfp8_linear_bf16(
            enc,
            &s.dspark_main_q,
            &self.main_proj_w,
            &self.main_proj_s,
            &s.dspark_main_proj,
            t as u32,
            d as u32,
            main_in as u32,
        );
        enc.memory_barrier_buffers();
        if d % 32 == 0 && d <= 8192 {
            kernels.rmsnorm_act_quant_bf16(
                enc,
                &s.dspark_main_proj,
                &self.main_norm,
                &s.dspark_main_norm,
                &s.xq,
                t as u32,
                d as u32,
                eps,
            );
        } else {
            kernels.rmsnorm_bf16(
                enc,
                &s.dspark_main_proj,
                &self.main_norm,
                &s.dspark_main_norm,
                t as u32,
                d as u32,
                eps,
            );
            enc.memory_barrier_buffers();
            kernels.act_quant_fp8_gs32(
                enc,
                &s.dspark_main_norm,
                &s.xq,
                t as u32,
                d as u32,
            );
        }
        enc.memory_barrier_buffers();
        for (stage, layer) in self.layers.iter().enumerate() {
            if stage >= 3 {
                break;
            }
            kernels.mxfp8_linear_bf16(
                enc,
                &s.xq,
                &layer.attn.wkv_w,
                &layer.attn.wkv_s,
                &s.dspark_ctx_kv,
                t as u32,
                hd as u32,
                d as u32,
            );
            enc.memory_barrier_buffers();
            kernels.rmsnorm_bf16(
                enc,
                &s.dspark_ctx_kv,
                &layer.attn.kv_norm,
                &s.kv_norm,
                t as u32,
                hd as u32,
                eps,
            );
            enc.memory_barrier_buffers();
            encode_rope_offset(
                enc,
                &kernels.rope_bf16,
                &s.kv_norm,
                0,
                cos_buf,
                sin_buf,
                &s.kv_rope,
                0,
                t as u32,
                1,
                hd as u32,
                cfg.qk_rope_head_dim as u32,
                false,
            );
            enc.memory_barrier_buffers();
            kernels.act_quant_fp8_gs32(
                enc,
                &s.kv_rope,
                &s.kv_rope,
                t as u32,
                hd as u32,
            );
            enc.memory_barrier_buffers();

            let dst = &cache.kv_window[stage];
            if total_rows <= window {
                mla_kernels.copy_bf16(
                    enc,
                    &s.kv_rope,
                    0,
                    dst,
                    old_ctx_len * hd * 2,
                    t as u32 * hd as u32,
                );
            } else if t >= window {
                mla_kernels.copy_bf16(
                    enc,
                    &s.kv_rope,
                    (t - window) * hd * 2,
                    dst,
                    0,
                    window as u32 * hd as u32,
                );
            } else {
                let keep_old = window - t;
                let old_start = old_ctx_len.saturating_sub(keep_old);
                if keep_old > 0 {
                    mla_kernels.copy_bf16(
                        enc,
                        dst,
                        old_start * hd * 2,
                        &s.local_work,
                        0,
                        keep_old as u32 * hd as u32,
                    );
                    enc.memory_barrier_buffers();
                }
                mla_kernels.copy_bf16(
                    enc,
                    &s.kv_rope,
                    0,
                    &s.local_work,
                    keep_old * hd * 2,
                    t as u32 * hd as u32,
                );
                enc.memory_barrier_buffers();
                mla_kernels.copy_bf16(
                    enc,
                    &s.local_work,
                    0,
                    dst,
                    0,
                    window as u32 * hd as u32,
                );
                enc.memory_barrier_buffers();
            }
        }
        Ok(geometry)
    }

    /// Run the 3 DSpark blocks over `[anchor, noise, noise, noise, noise]` for
    /// `B = anchors.len()` rows and project base logits + hidden states.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_hidden(
        &self,
        device: &Device,
        queue: &CommandQueue,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        embed_weight: &Buffer,
        head_weight: &Buffer,
        cache: &DSparkCache,
        anchors: &[u32],
        scratch: &mut LayerScratch,
    ) -> Result<ProposalHidden> {
        let b_n = anchors.len();
        let block = cfg.dspark_block_size.max(1);
        if b_n == 0 {
            bail!("DSpark propose_hidden requires at least one anchor token");
        }
        let t = b_n * block;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let hidden_bytes = t
            .checked_mul(d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow!("hidden output size overflow"))?;
        let logits_bytes = t
            .checked_mul(vocab)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("logits output size overflow"))?;
        let hidden_out = self
            .proposal_hidden_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(device, hidden_bytes)?;
        let logits_out = self
            .proposal_logits_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(device, logits_bytes)?;
        let (rows, vocab_size, hidden_size) = self.run_propose_hidden(
            queue,
            cfg,
            kernels,
            mla_kernels,
            embed_weight,
            head_weight,
            cache,
            anchors,
            scratch,
            Some((&hidden_out, &logits_out)),
            t,
        )?;
        Ok(ProposalHidden {
            logits: logits_out,
            hidden: hidden_out,
            rows,
            vocab_size,
            hidden_size,
        })
    }

    /// Encode the DSpark proposal blocks into an existing compute encoder.
    ///
    /// Writes hidden states and logits into `external_outputs` when supplied
    /// or the pre-allocated scratch buffers.
    #[allow(clippy::too_many_arguments)]
    fn encode_propose_hidden_into(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        embed_weight: &Buffer,
        head_weight: &Buffer,
        cache: DSparkCacheView<'_>,
        anchors: &[u32],
        scratch: &mut LayerScratch,
        external_outputs: Option<(&Buffer, &Buffer)>,
        head_rows: usize,
    ) -> Result<(usize, usize, usize)> {
        let b_n = anchors.len();
        let block = cfg.dspark_block_size.max(1);
        if b_n == 0 {
            bail!("DSpark propose_hidden requires at least one anchor token");
        }
        let t = b_n * block;
        if t > scratch.max_rows {
            bail!(
                "DSpark proposal rows {t} (B={b_n}, block={block}) exceeds scratch max_rows {}",
                scratch.max_rows
            );
        }
        let head_rows = dspark_head_rows(head_rows, t);
        let d = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let vocab = cfg.vocab_size;

        {
            let token_data = bytemuck::cast_slice_mut::<u8, u32>(
                scratch.token_ids.as_bytes_mut(),
            );
            for (b, &anchor) in anchors.iter().enumerate() {
                let base = b * block;
                token_data[base] = anchor;
                for slot in &mut token_data[base + 1..base + block] {
                    *slot = cfg.dspark_noise_token_id;
                }
            }
        }
        scratch.fill_pre_identity(t);
        scratch.fill_routes(t, self.layers[0].topk);

        let mut stack_positions = [0i64; 32];
        let mut heap_positions = Vec::new();
        let positions: &[i64] = if t <= stack_positions.len() {
            let mut idx = 0usize;
            for _ in 0..b_n {
                for j in 0..block {
                    stack_positions[idx] = (cache.offset + j) as i64;
                    idx += 1;
                }
            }
            &stack_positions[..t]
        } else {
            heap_positions.reserve(t);
            for _ in 0..b_n {
                for j in 0..block {
                    heap_positions.push((cache.offset + j) as i64);
                }
            }
            &heap_positions
        };
        fill_rope_table(
            &mut scratch.cos_main,
            &mut scratch.sin_main,
            positions,
            false,
            cfg,
        )?;

        let (hidden_out, logits_out) = match external_outputs {
            Some((hidden, logits)) => (hidden, logits),
            None => (&scratch.dspark_prop_hidden, &scratch.dspark_prop_logits),
        };

        let s = &*scratch;
        if b_n == 1 {
            let single_source = [DSparkBlockSource {
                view: cache,
                row_start: 0,
            }];
            self.encode_dspark_stack_into(
                enc,
                cfg,
                kernels,
                mla_kernels,
                embed_weight,
                s,
                &single_source,
                block,
                t,
            )?;
        } else {
            let sources: Vec<DSparkBlockSource<'_>> = (0..b_n)
                .map(|b| DSparkBlockSource {
                    view: cache,
                    row_start: dspark_batch_row_start(b, block),
                })
                .collect();
            self.encode_dspark_stack_into(
                enc,
                cfg,
                kernels,
                mla_kernels,
                embed_weight,
                s,
                &sources,
                block,
                t,
            )?;
        }

        if head_rows > 0 {
            let can_fast_norm = cfg.hc_mult == 4 && d % 32 == 0 && d <= 8192;
            if can_fast_norm && let Some(fs) = self.fused_sampling.as_ref() {
                fs.encode_hc_pre_mix_and_norm_bf16(
                    enc,
                    &s.h,
                    &s.pre,
                    &self.final_norm,
                    hidden_out,
                    &s.dspark_main_norm,
                    head_rows as u32,
                    d as u32,
                    eps,
                );
                enc.memory_barrier_buffers();
            } else if can_fast_norm && (eps - 1e-20f32).abs() <= 1e-25f32 {
                mla_kernels.hc_pre_mix_bf16(
                    enc,
                    &s.h,
                    &s.pre,
                    hidden_out,
                    head_rows as u32,
                    d as u32,
                );
                kernels.hc_pre_norm_bf16(
                    enc,
                    &s.h,
                    &s.pre,
                    &self.final_norm,
                    &s.dspark_main_norm,
                    None,
                    head_rows as u32,
                    d as u32,
                    false,
                );
                enc.memory_barrier_buffers();
            } else {
                mla_kernels.hc_pre_mix_bf16(
                    enc,
                    &s.h,
                    &s.pre,
                    hidden_out,
                    head_rows as u32,
                    d as u32,
                );
                enc.memory_barrier_buffers();
                kernels.rmsnorm_bf16(
                    enc,
                    hidden_out,
                    &self.final_norm,
                    &s.dspark_main_norm,
                    head_rows as u32,
                    d as u32,
                    eps,
                );
                enc.memory_barrier_buffers();
            }
            kernels.head_bf16_fp32(
                enc,
                &s.dspark_main_norm,
                head_weight,
                logits_out,
                head_rows as u32,
                vocab as u32,
                d as u32,
            );
            // Callers emit a barrier before reading the logits rows in the
            // Markov loop (or in `run_propose_hidden`), so no trailing barrier
            // is needed here.
        }

        Ok((head_rows, vocab, d))
    }

    /// Run the DSpark proposal blocks, writing hidden states and logits into
    /// `external_outputs` when supplied or the pre-allocated scratch buffers.
    #[allow(clippy::too_many_arguments)]
    fn run_propose_hidden(
        &self,
        queue: &CommandQueue,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        embed_weight: &Buffer,
        head_weight: &Buffer,
        cache: &DSparkCache,
        anchors: &[u32],
        scratch: &mut LayerScratch,
        external_outputs: Option<(&Buffer, &Buffer)>,
        head_rows: usize,
    ) -> Result<(usize, usize, usize)> {
        let cb = queue.new_command_buffer()?;
        let dims;
        {
            let mut enc = cb.new_compute_encoder()?;
            dims = self.encode_propose_hidden_into(
                &mut enc,
                cfg,
                kernels,
                mla_kernels,
                embed_weight,
                head_weight,
                DSparkCacheView::from_cache(cache),
                anchors,
                scratch,
                external_outputs,
                head_rows,
            )?;
            enc.memory_barrier_buffers();
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
        Ok(dims)
    }

    /// Compute Markov-head rank-256 vocabulary bias and confidence-head sigmoid
    /// scores for `token_ids` / `hidden`.
    #[allow(clippy::too_many_arguments)]
    pub fn markov_step_and_confidence(
        &self,
        device: &Device,
        queue: &CommandQueue,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        token_ids: &[u32],
        hidden: &Buffer,
        scratch: &mut LayerScratch,
    ) -> Result<MarkovConfidence> {
        let t = token_ids.len();
        if t == 0 {
            bail!("markov_step_and_confidence requires at least one token");
        }
        if t > scratch.max_rows {
            bail!(
                "markov rows {t} exceed scratch max_rows {}",
                scratch.max_rows
            );
        }
        let rank = self.markov_rank;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        scratch.fill_tokens(token_ids);

        let bias_bytes = t
            .checked_mul(vocab)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow!("markov bias size overflow"))?;
        let emb_bytes = t
            .checked_mul(rank)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow!("markov embedding size overflow"))?;
        let bias = self
            .markov_bias_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(device, bias_bytes)?;
        let confidence = self
            .markov_confidence_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(device, t * 4)?;
        let embeddings = self
            .markov_embeddings_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(device, emb_bytes)?;

        let cb = queue.new_command_buffer()?;
        {
            let s = &*scratch;
            let mut enc = cb.new_compute_encoder()?;
            mla_kernels.embed_lookup_bf16(
                &mut enc,
                &s.token_ids,
                &self.markov_embed,
                &s.markov_embed,
                t as u32,
                rank as u32,
                1,
                vocab as u32,
            );
            enc.memory_barrier_buffers();
            mla_kernels.copy_bf16(
                &mut enc,
                &s.markov_embed,
                0,
                &embeddings,
                0,
                t as u32 * rank as u32,
            );
            enc.memory_barrier_buffers();
            kernels.head_bf16_fp32(
                &mut enc,
                &s.markov_embed,
                &self.markov_head,
                &bias,
                t as u32,
                vocab as u32,
                rank as u32,
            );
            enc.memory_barrier_buffers();
            mla_kernels.confidence_head_sigmoid_bf16(
                &mut enc,
                hidden,
                &s.markov_embed,
                &self.confidence_proj,
                &confidence,
                t as u32,
                d as u32,
                rank as u32,
            );
            enc.memory_barrier_buffers();
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;

        Ok(MarkovConfidence {
            bias,
            confidence,
            embeddings,
            rows: t,
            vocab_size: vocab,
            markov_rank: rank,
        })
    }

    /// Fused embedding lookup + all DSpark transformer stages over `t` rows.
    ///
    /// `sources` describes each proposal block's row offset in the flat
    /// scratch row layout and its per-request sliding-window cache.
    #[allow(clippy::too_many_arguments)]
    fn encode_dspark_stack_into(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        embed_weight: &Buffer,
        s: &LayerScratch,
        sources: &[DSparkBlockSource<'_>],
        block: usize,
        t: usize,
    ) -> Result<()> {
        let d = cfg.hidden_size as u32;
        let hc = cfg.hc_mult as u32;
        let vocab = cfg.vocab_size as u32;
        let rd = cfg.qk_rope_head_dim as u32;
        let eps = cfg.rms_norm_eps;

        mla_kernels.embed_lookup_bf16(
            enc,
            &s.token_ids,
            embed_weight,
            &s.h,
            t as u32,
            d,
            hc,
            vocab,
        );
        enc.memory_barrier_buffers();

        for (stage, layer) in self.layers.iter().enumerate() {
            if stage >= 3 {
                break;
            }
            if sources.len() == 1 {
                let src = &sources[0];
                let single_block = [DSparkAttnBlock {
                    row_start: src.row_start,
                    ctx_kv: &src.view.kv_window[stage],
                    ctx_len: src.view.ctx_len,
                }];
                encode_dspark_block(
                    enc,
                    layer,
                    cfg,
                    kernels,
                    mla_kernels,
                    s,
                    &single_block,
                    block,
                    t,
                    rd,
                    eps,
                )?;
            } else {
                let blocks: Vec<DSparkAttnBlock<'_>> = sources
                    .iter()
                    .map(|src| DSparkAttnBlock {
                        row_start: src.row_start,
                        ctx_kv: &src.view.kv_window[stage],
                        ctx_len: src.view.ctx_len,
                    })
                    .collect();
                encode_dspark_block(
                    enc,
                    layer,
                    cfg,
                    kernels,
                    mla_kernels,
                    s,
                    &blocks,
                    block,
                    t,
                    rd,
                    eps,
                )?;
            }
        }
        Ok(())
    }

    /// Shared fused proposal scaffold for batched requests: prepare proposal
    /// tokens/positions, run the three DSpark transformer stages over
    /// `B * block` rows, and stage all proposal hidden states into
    /// `scratch.dspark_main_proj`.
    #[allow(clippy::too_many_arguments)]
    fn encode_dspark_batch_proposal_into(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        embed_weight: &Buffer,
        caches: &[&DSparkCache],
        anchors: &[u32],
        scratch: &mut LayerScratch,
    ) -> Result<()> {
        let b_n = caches.len();
        let block = cfg.dspark_block_size.max(1);
        if b_n == 0 || anchors.len() != b_n {
            bail!(
                "DSpark batched proposal length mismatch: caches={b_n}, anchors={}",
                anchors.len()
            );
        }
        let layer_rows = dspark_batch_layer_rows(b_n, block);
        if layer_rows > scratch.max_rows {
            bail!(
                "DSpark batched proposal rows {layer_rows} (B={b_n}, block={block}) exceeds scratch max_rows {}",
                scratch.max_rows
            );
        }
        let d = cfg.hidden_size;
        let views: Vec<DSparkCacheView<'_>> = caches
            .iter()
            .map(|cache| DSparkCacheView::from_cache(cache))
            .collect();

        {
            let token_data = bytemuck::cast_slice_mut::<u8, u32>(
                scratch.token_ids.as_bytes_mut(),
            );
            for (b, &anchor) in anchors.iter().enumerate() {
                let base = b * block;
                token_data[base] = anchor;
                for slot in &mut token_data[base + 1..base + block] {
                    *slot = cfg.dspark_noise_token_id;
                }
            }
        }
        scratch.fill_pre_identity(layer_rows);
        scratch.fill_routes(layer_rows, self.layers[0].topk);

        let mut stack_positions = [0i64; 32];
        let mut heap_positions = Vec::new();
        let positions: &[i64] = if layer_rows <= stack_positions.len() {
            let mut idx = 0usize;
            for view in &views {
                for j in 0..block {
                    stack_positions[idx] = (view.offset + j) as i64;
                    idx += 1;
                }
            }
            &stack_positions[..layer_rows]
        } else {
            heap_positions.reserve(layer_rows);
            for view in &views {
                for j in 0..block {
                    heap_positions.push((view.offset + j) as i64);
                }
            }
            &heap_positions
        };
        fill_rope_table(
            &mut scratch.cos_main,
            &mut scratch.sin_main,
            positions,
            false,
            cfg,
        )?;

        let s = &*scratch;
        let sources: Vec<DSparkBlockSource<'_>> = views
            .iter()
            .enumerate()
            .map(|(b, view)| DSparkBlockSource {
                view: *view,
                row_start: dspark_batch_row_start(b, block),
            })
            .collect();
        self.encode_dspark_stack_into(
            enc,
            cfg,
            kernels,
            mla_kernels,
            embed_weight,
            s,
            &sources,
            block,
            layer_rows,
        )?;

        // Stage-3 HC pre-mix writes all `B * block` proposal hidden states
        // into `dspark_main_proj` (sized for `max_rows` rows and unused by the
        // proposal stack). Each request's first `steps[b]` rows are then
        // copied into `dspark_prop_hidden` for the shared final norm + LM head.
        mla_kernels.hc_pre_mix_bf16(
            enc,
            &s.h,
            &s.pre,
            &s.dspark_main_proj,
            layer_rows as u32,
            d as u32,
        );
        enc.memory_barrier_buffers();
        Ok(())
    }

    /// Final norm + LM head for one request's `steps_b` proposal rows.
    #[allow(clippy::too_many_arguments)]
    fn encode_dspark_batch_head_into(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        head_weight: &Buffer,
        s: &LayerScratch,
        req_row_start: usize,
        steps_b: usize,
    ) {
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let eps = cfg.rms_norm_eps;
        let row_bytes = d * 2;
        mla_kernels.copy_bf16(
            enc,
            &s.dspark_main_proj,
            req_row_start * row_bytes,
            &s.dspark_prop_hidden,
            0,
            (steps_b * d) as u32,
        );
        enc.memory_barrier_buffers();
        kernels.rmsnorm_bf16(
            enc,
            &s.dspark_prop_hidden,
            &self.final_norm,
            &s.dspark_main_norm,
            steps_b as u32,
            d as u32,
            eps,
        );
        enc.memory_barrier_buffers();
        kernels.head_bf16_fp32(
            enc,
            &s.dspark_main_norm,
            head_weight,
            &s.dspark_prop_logits,
            steps_b as u32,
            vocab as u32,
            d as u32,
        );
        // The per-request Markov loop below emits a barrier before reading
        // these logits rows, so no trailing barrier is needed here.
    }

    /// Encode batched proposal blocks for `2..=4` requests into one encoder.
    ///
    /// All dense projections and resident MoE layers run fused once over
    /// `B * block` rows. Per-request token/confidence outputs go to disjoint
    /// slots in [`Self::gpu_draft_tokens`] / [`Self::gpu_draft_confs`].
    #[allow(clippy::too_many_arguments)]
    fn encode_propose_hidden_batch_into(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        embed_weight: &Buffer,
        head_weight: &Buffer,
        caches: &[&DSparkCache],
        anchors: &[u32],
        steps: &[usize],
        scratch: &mut LayerScratch,
    ) -> Result<()> {
        let b_n = caches.len();
        let block = cfg.dspark_block_size.max(1);
        if b_n == 0 || anchors.len() != b_n || steps.len() != b_n {
            bail!(
                "DSpark batched proposal length mismatch: caches={b_n}, anchors={}, steps={}",
                anchors.len(),
                steps.len()
            );
        }
        self.encode_dspark_batch_proposal_into(
            enc,
            cfg,
            kernels,
            mla_kernels,
            embed_weight,
            caches,
            anchors,
            scratch,
        )?;

        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let row_bytes = d * 2;
        let rank = self.markov_rank;
        let s = &*scratch;
        for (b, &steps_b) in steps.iter().enumerate() {
            let steps_b = steps_b.min(block);
            if steps_b == 0 {
                continue;
            }
            let req_row_start = dspark_batch_row_start(b, block);
            let token_base = dspark_batch_token_slot(b, block, 0);
            let conf_base = dspark_batch_conf_slot(b, block, 0);
            self.encode_dspark_batch_head_into(
                enc,
                cfg,
                kernels,
                mla_kernels,
                head_weight,
                s,
                req_row_start,
                steps_b,
            );

            for pos in 0..steps_b {
                let token_slot = token_base + pos;
                let conf_slot = conf_base + pos;
                let hidden_offset = pos * row_bytes;
                mla_kernels.embed_lookup_from_slot_bf16(
                    enc,
                    &self.gpu_draft_tokens,
                    token_slot as u32,
                    &self.markov_embed,
                    &s.markov_embed,
                    rank as u32,
                    1,
                    vocab as u32,
                );
                enc.memory_barrier_buffers();
                mla_kernels.confidence_head_sigmoid_bf16_at_offsets(
                    enc,
                    &s.dspark_prop_hidden,
                    hidden_offset,
                    &s.markov_embed,
                    &self.confidence_proj,
                    &self.gpu_draft_confs,
                    conf_slot * 4,
                    1,
                    d as u32,
                    rank as u32,
                );
                kernels.markov_head_add_argmax_f32(
                    enc,
                    &s.markov_embed,
                    &self.markov_head,
                    &s.dspark_prop_logits,
                    pos * vocab * 4,
                    &self.markov_argmax_vals,
                    &self.markov_argmax_idx,
                    &self.gpu_draft_tokens,
                    (token_slot + 1) as u32,
                    vocab as u32,
                    rank as u32,
                );
                enc.memory_barrier_buffers();
            }
        }
        Ok(())
    }

    /// Encode one stochastic Markov sampling step (token embed lookup +
    /// confidence head + Markov head add + top-k/nucleus sampling).
    ///
    /// Uses the fused 2-pass online-softmax top-64 pipeline (with exact top-512
    /// indirect fallback when `vocab_size > 64` and `top_k == 0 || top_k > 64`)
    /// unless disabled via `BF_DSPARK_FUSED_MARKOV=0` or ineligible.
    #[allow(clippy::too_many_arguments)]
    fn encode_stochastic_markov_step(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        s: &LayerScratch,
        token_slot: usize,
        conf_slot: usize,
        q_row: usize,
        hidden_offset: usize,
        base_logits_offset: usize,
        sampling: DSparkSamplingConfig,
    ) {
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let rank = self.markov_rank;
        if dspark_fused_markov_enabled()
            && dspark_fused_markov_eligible(vocab, rank, sampling.temperature)
            && let Some(fs) = self.fused_sampling.as_ref()
        {
            fs.encode_markov_sample_step(
                enc,
                &self.gpu_draft_tokens,
                token_slot as u32,
                &self.markov_embed,
                &self.markov_head,
                &s.dspark_prop_logits,
                base_logits_offset,
                &s.markov_bias,
                &s.dspark_prop_hidden,
                hidden_offset,
                &self.confidence_proj,
                &self.gpu_draft_confs,
                conf_slot * 4,
                d as u32,
                vocab as u32,
                rank as u32,
                (token_slot + 1) as u32,
                &self.gpu_draft_q_ids,
                &self.gpu_draft_q_probs,
                &self.gpu_draft_q_len,
                q_row as u32,
                sampling,
                &self.gpu_draft_uniforms,
                q_row as u32,
            );
            enc.memory_barrier_buffers();
            return;
        }
        mla_kernels.embed_lookup_from_slot_bf16(
            enc,
            &self.gpu_draft_tokens,
            token_slot as u32,
            &self.markov_embed,
            &s.markov_embed,
            rank as u32,
            1,
            vocab as u32,
        );
        enc.memory_barrier_buffers();
        mla_kernels.confidence_head_sigmoid_bf16_at_offsets(
            enc,
            &s.dspark_prop_hidden,
            hidden_offset,
            &s.markov_embed,
            &self.confidence_proj,
            &self.gpu_draft_confs,
            conf_slot * 4,
            1,
            d as u32,
            rank as u32,
        );
        kernels.markov_head_add_and_sample_topk_nucleus_f32(
            enc,
            &s.markov_embed,
            &self.markov_head,
            &s.dspark_prop_logits,
            base_logits_offset,
            &s.markov_bias,
            vocab as u32,
            rank as u32,
            &self.gpu_draft_tokens,
            &self.gpu_draft_q_ids,
            &self.gpu_draft_q_probs,
            &self.gpu_draft_q_len,
            (token_slot + 1) as u32,
            q_row as u32,
            sampling.temperature,
            sampling.top_k,
            sampling.top_p,
            sampling.min_p,
            &self.gpu_draft_uniforms,
            q_row as u32,
        );
        enc.memory_barrier_buffers();
    }

    /// Encode batched stochastic proposal blocks for `2..=4` requests into one
    /// encoder.
    ///
    /// Shares the fused transformer stack and per-request final norm + LM head
    /// with [`Self::encode_propose_hidden_batch_into`], then runs GPU Markov
    /// head addition and top-512 nucleus sampling with disjoint sparse-Q rows
    /// and uniform slots per request/draft step.
    #[allow(clippy::too_many_arguments)]
    fn encode_propose_hidden_batch_stochastic_into(
        &self,
        enc: &mut ComputeEncoder<'_>,
        cfg: &DeepSeekV41TextConfig,
        kernels: &DeepSeekKernels,
        mla_kernels: &MlaDsaKernels,
        embed_weight: &Buffer,
        head_weight: &Buffer,
        caches: &[&DSparkCache],
        anchors: &[u32],
        steps: &[usize],
        samplings: &[DSparkSamplingConfig],
        scratch: &mut LayerScratch,
    ) -> Result<()> {
        let b_n = caches.len();
        let block = cfg.dspark_block_size.max(1);
        if b_n == 0
            || anchors.len() != b_n
            || steps.len() != b_n
            || samplings.len() != b_n
        {
            bail!(
                "DSpark batched stochastic proposal length mismatch: caches={b_n}, anchors={}, steps={}, samplings={}",
                anchors.len(),
                steps.len(),
                samplings.len()
            );
        }
        self.encode_dspark_batch_proposal_into(
            enc,
            cfg,
            kernels,
            mla_kernels,
            embed_weight,
            caches,
            anchors,
            scratch,
        )?;

        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let row_bytes = d * 2;
        let s = &*scratch;
        for (b, &steps_b) in steps.iter().enumerate() {
            let steps_b = steps_b.min(block);
            if steps_b == 0 {
                continue;
            }
            let req_row_start = dspark_batch_row_start(b, block);
            let token_base = dspark_batch_token_slot(b, block, 0);
            let conf_base = dspark_batch_conf_slot(b, block, 0);
            let q_row_base = dspark_batch_q_row(b, block, 0);
            self.encode_dspark_batch_head_into(
                enc,
                cfg,
                kernels,
                mla_kernels,
                head_weight,
                s,
                req_row_start,
                steps_b,
            );

            let sampling = samplings[b];
            for pos in 0..steps_b {
                self.encode_stochastic_markov_step(
                    enc,
                    cfg,
                    kernels,
                    mla_kernels,
                    s,
                    token_base + pos,
                    conf_base + pos,
                    q_row_base + pos,
                    pos * row_bytes,
                    pos * vocab * 4,
                    sampling,
                );
            }
        }
        Ok(())
    }

    /// Whether the scratch and GPU draft buffers can hold a fused batch.
    fn batch_scratch_fits(
        &self,
        cfg: &DeepSeekV41TextConfig,
        caches: &[&DSparkCache],
        steps: &[usize],
        scratch: &LayerScratch,
    ) -> bool {
        let block = cfg.dspark_block_size.max(1);
        let b_n = caches.len();
        if b_n == 0 || steps.len() != b_n || self.layers.is_empty() {
            return false;
        }
        let layer_rows = dspark_batch_layer_rows(b_n, block);
        let max_steps = steps.iter().copied().max().unwrap_or(0);
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let hd = cfg.head_dim;
        let rank = self.markov_rank;
        let max_ctx_len = caches.iter().map(|cache| cache.ctx_len).max().unwrap_or(0);
        if layer_rows > scratch.max_rows
            || max_steps == 0
            || max_steps > block
            || d == 0
            || vocab == 0
            || hd == 0
            || rank == 0
        {
            return false;
        }
        let max_kv_len = max_ctx_len.saturating_add(block);
        let hidden_bytes = layer_rows.saturating_mul(d).saturating_mul(2);
        let step_hidden_bytes = max_steps.saturating_mul(d).saturating_mul(2);
        let step_logits_bytes = max_steps.saturating_mul(vocab).saturating_mul(4);
        let kv_work_bytes = max_kv_len.saturating_mul(hd).saturating_mul(2);
        let token_bytes = b_n.saturating_mul(block + 1).saturating_mul(4);
        let conf_bytes = b_n.saturating_mul(block).saturating_mul(4);
        scratch.dspark_main_proj.len() >= hidden_bytes
            && scratch.dspark_prop_hidden.len() >= step_hidden_bytes
            && scratch.dspark_prop_logits.len() >= step_logits_bytes
            && scratch.dspark_main_norm.len() >= step_hidden_bytes
            && scratch.x.len() >= d.saturating_mul(2)
            && scratch.markov_embed.len() >= rank.saturating_mul(2)
            && scratch.dspark_kv_work.len() >= kv_work_bytes
            && self.gpu_draft_tokens.len() >= token_bytes
            && self.gpu_draft_confs.len() >= conf_bytes
    }

    /// Whether the sparse-Q / uniform scratch and Markov bias buffer can hold
    /// a fused stochastic batch.
    fn stochastic_batch_scratch_fits(
        &self,
        cfg: &DeepSeekV41TextConfig,
        caches: &[&DSparkCache],
        scratch: &LayerScratch,
    ) -> bool {
        let block = cfg.dspark_block_size.max(1);
        let q_rows = caches.len().saturating_mul(block);
        let q_ids_bytes = q_rows
            .saturating_mul(DSPARK_SPARSE_Q_K)
            .saturating_mul(4);
        let q_meta_bytes = q_rows.saturating_mul(4);
        let vocab_bytes = cfg.vocab_size.saturating_mul(4);
        scratch.markov_bias.len() >= vocab_bytes
            && self.gpu_draft_q_ids.len() >= q_ids_bytes
            && self.gpu_draft_q_probs.len() >= q_ids_bytes
            && self.gpu_draft_q_len.len() >= q_meta_bytes
            && self.gpu_draft_uniforms.len() >= q_meta_bytes
    }
}

/// Convenience wrapper exposing the DSpark drafter operations.
pub struct DSparkDrafter<'a> {
    pub weights: &'a DSparkWeights,
    pub cfg: &'a DeepSeekV41TextConfig,
    pub kernels: &'a DeepSeekKernels,
    pub mla_kernels: &'a MlaDsaKernels,
    pub embed_weight: &'a Buffer,
    pub head_weight: &'a Buffer,
}

impl<'a> DSparkDrafter<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn append_context(
        &self,
        device: &Device,
        queue: &CommandQueue,
        cache: &mut DSparkCache,
        main_hidden: &Buffer,
        t: usize,
        start_offset: Option<usize>,
        scratch: &mut LayerScratch,
    ) -> Result<()> {
        self.weights.append_context(
            device,
            queue,
            self.cfg,
            self.kernels,
            self.mla_kernels,
            cache,
            main_hidden,
            t,
            start_offset,
            scratch,
        )
    }

    pub fn propose_hidden(
        &self,
        device: &Device,
        queue: &CommandQueue,
        cache: &DSparkCache,
        anchors: &[u32],
        scratch: &mut LayerScratch,
    ) -> Result<ProposalHidden> {
        self.weights.propose_hidden(
            device,
            queue,
            self.cfg,
            self.kernels,
            self.mla_kernels,
            self.embed_weight,
            self.head_weight,
            cache,
            anchors,
            scratch,
        )
    }

    pub fn markov_step_and_confidence(
        &self,
        device: &Device,
        queue: &CommandQueue,
        token_ids: &[u32],
        hidden: &Buffer,
        scratch: &mut LayerScratch,
    ) -> Result<MarkovConfidence> {
        self.weights.markov_step_and_confidence(
            device,
            queue,
            self.cfg,
            self.kernels,
            self.mla_kernels,
            token_ids,
            hidden,
            scratch,
        )
    }

    fn write_draft_anchor(&self, anchor: u32) {
        let anchor_bytes = anchor.to_le_bytes();
        let dst = self.weights.gpu_draft_tokens.as_mut_ptr();
        // SAFETY: callers validated `gpu_draft_tokens` holds at least
        // `(num_steps + 1) * 4 >= 4` bytes and no GPU command buffer is in
        // flight between decode steps.
        unsafe {
            std::ptr::copy_nonoverlapping(
                anchor_bytes.as_ptr(),
                dst,
                anchor_bytes.len(),
            );
        }
    }

    /// Resolve the number of greedy draft steps that fit in `scratch`.
    fn plan_fast_draft_steps(
        &self,
        max_drafts: usize,
        scratch: &LayerScratch,
    ) -> Result<Option<usize>> {
        let cfg = self.cfg;
        let block = cfg.dspark_block_size.max(1);
        let max_drafts = max_drafts.min(block);
        if max_drafts == 0 {
            return Ok(None);
        }
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let row_bytes = d * 2;
        let positions = dspark_draft_positions(max_drafts, block, block);
        let vocab_bytes = vocab.saturating_mul(4);
        let num_steps = positions
            .iter()
            .take_while(|&&pos| {
                let hidden_ok = pos
                    .saturating_mul(row_bytes)
                    .saturating_add(row_bytes)
                    <= scratch.dspark_prop_hidden.len();
                let logits_ok = pos
                    .saturating_add(1)
                    .saturating_mul(vocab_bytes)
                    <= scratch.dspark_prop_logits.len();
                hidden_ok
                    && logits_ok
                    && vocab_bytes <= scratch.markov_bias.len()
            })
            .count();
        if num_steps == 0 || row_bytes == 0 || vocab_bytes == 0 {
            return Ok(None);
        }
        let need_token_bytes = (num_steps + 1) * 4;
        let need_conf_bytes = num_steps * 4;
        if self.weights.gpu_draft_tokens.len() < need_token_bytes
            || self.weights.gpu_draft_confs.len() < need_conf_bytes
        {
            bail!(
                "DSpark GPU draft scratch too small: need {} token / {} confidence bytes, have {} / {}",
                need_token_bytes,
                need_conf_bytes,
                self.weights.gpu_draft_tokens.len(),
                self.weights.gpu_draft_confs.len()
            );
        }
        Ok(Some(num_steps))
    }

    /// Resolve the number of stochastic draft steps that fit in `scratch`.
    fn plan_stochastic_draft_steps(
        &self,
        max_drafts: usize,
        uniforms_len: usize,
        scratch: &LayerScratch,
    ) -> Result<Option<usize>> {
        let cfg = self.cfg;
        let block = cfg.dspark_block_size.max(1);
        let num_steps = max_drafts.min(block).min(uniforms_len);
        if num_steps == 0 {
            return Ok(None);
        }
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let row_bytes = d * 2;
        let rank = self.weights.markov_rank;
        let vocab_bytes = vocab.saturating_mul(4);
        let hidden_bytes = num_steps.saturating_mul(row_bytes);
        let logits_bytes = num_steps.saturating_mul(vocab_bytes);
        let token_bytes = (num_steps + 1).saturating_mul(4);
        let conf_bytes = num_steps.saturating_mul(4);
        let q_ids_bytes = num_steps
            .saturating_mul(DSPARK_SPARSE_Q_K)
            .saturating_mul(4);
        let q_meta_bytes = num_steps.saturating_mul(4);
        let fits = d > 0
            && vocab > 0
            && rank > 0
            && block <= scratch.max_rows
            && scratch.dspark_prop_hidden.len() >= hidden_bytes
            && scratch.dspark_prop_logits.len() >= logits_bytes
            && scratch.dspark_main_norm.len() >= hidden_bytes
            && scratch.x.len() >= row_bytes
            && scratch.markov_embed.len() >= rank.saturating_mul(2)
            && scratch.markov_bias.len() >= vocab_bytes
            && self.weights.gpu_draft_tokens.len() >= token_bytes
            && self.weights.gpu_draft_confs.len() >= conf_bytes
            && self.weights.gpu_draft_q_ids.len() >= q_ids_bytes
            && self.weights.gpu_draft_q_probs.len() >= q_ids_bytes
            && self.weights.gpu_draft_q_len.len() >= q_meta_bytes
            && self.weights.gpu_draft_uniforms.len() >= q_meta_bytes;
        if !fits {
            bail!(
                "DSpark GPU stochastic draft scratch too small: steps={num_steps}, block={block}, max_rows={}, hidden={}/{} logits={}/{} markov_bias={}/{} token={}/{} conf={}/{} q_ids={}/{} q_probs={}/{} q_len={}/{} uniforms={}/{}",
                scratch.max_rows,
                hidden_bytes,
                scratch.dspark_prop_hidden.len(),
                logits_bytes,
                scratch.dspark_prop_logits.len(),
                vocab_bytes,
                scratch.markov_bias.len(),
                token_bytes,
                self.weights.gpu_draft_tokens.len(),
                conf_bytes,
                self.weights.gpu_draft_confs.len(),
                q_ids_bytes,
                self.weights.gpu_draft_q_ids.len(),
                q_ids_bytes,
                self.weights.gpu_draft_q_probs.len(),
                q_meta_bytes,
                self.weights.gpu_draft_q_len.len(),
                q_meta_bytes,
                self.weights.gpu_draft_uniforms.len(),
            );
        }
        Ok(Some(num_steps))
    }

    /// Validate a pending context fused ahead of a draft proposal.
    fn validate_fused_pending_context(
        &self,
        pending_hidden: Option<(&Buffer, usize, usize)>,
        scratch: &LayerScratch,
    ) -> Result<()> {
        if let Some((_hidden, t_rows, _start)) = pending_hidden
            && t_rows > 0
        {
            let capacity =
                self.weights.fused_context_rope_capacity_rows(self.cfg);
            if t_rows > capacity {
                bail!(
                    "DSpark fused pending context rows {t_rows} exceed persistent RoPE capacity {capacity}"
                );
            }
            if t_rows > scratch.max_rows {
                bail!(
                    "DSpark fused pending context rows {t_rows} exceed scratch max_rows {}",
                    scratch.max_rows
                );
            }
        }
        Ok(())
    }

    /// Encode the fused pending `append_context` + greedy proposal + Markov
    /// argmax steps into a single command buffer.
    #[allow(clippy::too_many_arguments)]
    fn run_greedy_draft_cb(
        &self,
        queue: &CommandQueue,
        cache: &DSparkCache,
        pending_hidden: Option<(&Buffer, usize, usize)>,
        anchor: u32,
        num_steps: usize,
        scratch: &mut LayerScratch,
    ) -> Result<Option<(usize, usize)>> {
        let cfg = self.cfg;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let row_bytes = d * 2;
        let rank = self.weights.markov_rank;
        self.validate_fused_pending_context(pending_hidden, scratch)?;
        self.write_draft_anchor(anchor);

        let mut new_cache_meta = None;
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            let (view_offset, view_ctx_len) =
                if let Some((hidden, t_rows, start)) = pending_hidden
                    && t_rows > 0
                {
                    let geometry = self.weights.encode_append_context_into(
                        &mut enc,
                        cfg,
                        self.kernels,
                        self.mla_kernels,
                        cache,
                        hidden,
                        t_rows,
                        Some(start),
                        scratch,
                    )?;
                    enc.memory_barrier_buffers();
                    new_cache_meta =
                        Some((geometry.new_offset, geometry.new_ctx_len));
                    (geometry.new_offset, geometry.new_ctx_len)
                } else {
                    (cache.offset, cache.ctx_len)
                };
            let view = DSparkCacheView {
                offset: view_offset,
                ctx_len: view_ctx_len,
                kv_window: &cache.kv_window,
            };
            self.weights.encode_propose_hidden_into(
                &mut enc,
                cfg,
                self.kernels,
                self.mla_kernels,
                self.embed_weight,
                self.head_weight,
                view,
                &[anchor],
                scratch,
                None,
                num_steps,
            )?;
            for pos in 0..num_steps {
                let hidden_offset = pos * row_bytes;
                self.mla_kernels.embed_lookup_from_slot_bf16(
                    &mut enc,
                    &self.weights.gpu_draft_tokens,
                    pos as u32,
                    &self.weights.markov_embed,
                    &scratch.markov_embed,
                    rank as u32,
                    1,
                    vocab as u32,
                );
                enc.memory_barrier_buffers();
                self.mla_kernels.confidence_head_sigmoid_bf16_at_offsets(
                    &mut enc,
                    &scratch.dspark_prop_hidden,
                    hidden_offset,
                    &scratch.markov_embed,
                    &self.weights.confidence_proj,
                    &self.weights.gpu_draft_confs,
                    pos * 4,
                    1,
                    d as u32,
                    rank as u32,
                );
                self.kernels.markov_head_add_argmax_f32(
                    &mut enc,
                    &scratch.markov_embed,
                    &self.weights.markov_head,
                    &scratch.dspark_prop_logits,
                    pos * vocab * 4,
                    &self.weights.markov_argmax_vals,
                    &self.weights.markov_argmax_idx,
                    &self.weights.gpu_draft_tokens,
                    (pos + 1) as u32,
                    vocab as u32,
                    rank as u32,
                );
                enc.memory_barrier_buffers();
            }
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
        Ok(new_cache_meta)
    }

    /// Encode the fused pending `append_context` + stochastic proposal +
    /// top-512 nucleus sampling steps into a single command buffer.
    #[allow(clippy::too_many_arguments)]
    fn run_stochastic_draft_cb(
        &self,
        queue: &CommandQueue,
        cache: &DSparkCache,
        pending_hidden: Option<(&Buffer, usize, usize)>,
        anchor: u32,
        num_steps: usize,
        sampling: DSparkSamplingConfig,
        uniforms: &[f32],
        scratch: &mut LayerScratch,
    ) -> Result<Option<(usize, usize)>> {
        let cfg = self.cfg;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let row_bytes = d * 2;
        self.validate_fused_pending_context(pending_hidden, scratch)?;
        self.write_draft_anchor(anchor);
        write_uniform_slots(
            &self.weights.gpu_draft_uniforms,
            0,
            &uniforms[..num_steps],
        );

        let mut new_cache_meta = None;
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            let (view_offset, view_ctx_len) =
                if let Some((hidden, t_rows, start)) = pending_hidden
                    && t_rows > 0
                {
                    let geometry = self.weights.encode_append_context_into(
                        &mut enc,
                        cfg,
                        self.kernels,
                        self.mla_kernels,
                        cache,
                        hidden,
                        t_rows,
                        Some(start),
                        scratch,
                    )?;
                    enc.memory_barrier_buffers();
                    new_cache_meta =
                        Some((geometry.new_offset, geometry.new_ctx_len));
                    (geometry.new_offset, geometry.new_ctx_len)
                } else {
                    (cache.offset, cache.ctx_len)
                };
            let view = DSparkCacheView {
                offset: view_offset,
                ctx_len: view_ctx_len,
                kv_window: &cache.kv_window,
            };
            self.weights.encode_propose_hidden_into(
                &mut enc,
                cfg,
                self.kernels,
                self.mla_kernels,
                self.embed_weight,
                self.head_weight,
                view,
                &[anchor],
                scratch,
                None,
                num_steps,
            )?;
            for pos in 0..num_steps {
                self.weights.encode_stochastic_markov_step(
                    &mut enc,
                    cfg,
                    self.kernels,
                    self.mla_kernels,
                    scratch,
                    pos,
                    pos,
                    pos,
                    pos * row_bytes,
                    pos * vocab * 4,
                    sampling,
                );
            }
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
        Ok(new_cache_meta)
    }

    /// Append a pending context without proposing drafts (scratch-capacity or
    /// zero-step fallback).
    fn append_pending_context_standalone(
        &self,
        queue: &CommandQueue,
        cache: &mut DSparkCache,
        pending_hidden: Option<(&Buffer, usize, usize)>,
        scratch: &mut LayerScratch,
    ) -> Result<()> {
        let Some((hidden, t_rows, start_offset)) = pending_hidden else {
            return Ok(());
        };
        if t_rows == 0 {
            return Ok(());
        }
        let geometry;
        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            geometry = self.weights.encode_append_context_into(
                &mut enc,
                self.cfg,
                self.kernels,
                self.mla_kernels,
                cache,
                hidden,
                t_rows,
                Some(start_offset),
                scratch,
            )?;
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;
        cache.offset = geometry.new_offset;
        cache.ctx_len = geometry.new_ctx_len;
        Ok(())
    }

    fn decode_greedy_draft_slots(&self, num_steps: usize) -> (Vec<u32>, Vec<f32>) {
        let token_bytes = self.weights.gpu_draft_tokens.as_bytes();
        let conf_bytes = self.weights.gpu_draft_confs.as_bytes();
        let mut draft_tokens = Vec::with_capacity(num_steps);
        let mut confidences = Vec::with_capacity(num_steps);
        for pos in 0..num_steps {
            let toff = (pos + 1) * 4;
            let token = u32::from_le_bytes([
                token_bytes[toff],
                token_bytes[toff + 1],
                token_bytes[toff + 2],
                token_bytes[toff + 3],
            ]);
            let coff = pos * 4;
            let confidence = f32::from_le_bytes([
                conf_bytes[coff],
                conf_bytes[coff + 1],
                conf_bytes[coff + 2],
                conf_bytes[coff + 3],
            ]);
            draft_tokens.push(token);
            confidences.push(confidence);
            if stop_after_draft(pos, confidence) {
                break;
            }
        }
        (draft_tokens, confidences)
    }

    fn decode_stochastic_draft_slots(
        &self,
        num_steps: usize,
    ) -> StochasticDraftResult {
        decode_stochastic_draft_result(
            num_steps,
            0,
            0,
            0,
            self.weights.gpu_draft_tokens.as_bytes(),
            self.weights.gpu_draft_confs.as_bytes(),
            self.weights.gpu_draft_q_ids.as_bytes(),
            self.weights.gpu_draft_q_probs.as_bytes(),
            self.weights.gpu_draft_q_len.as_bytes(),
        )
    }

    /// Zero-allocation fast DSpark draft proposal using pre-allocated scratch
    /// buffers for proposal hidden states, logits, Markov bias, and confidence.
    ///
    /// Greedy tokens are exact one-hot proposals and are returned through the
    /// single-command-buffer GPU argmax path for both `need_probs` values,
    /// with an empty `draft_probs` list so verification treats `q` as exact
    /// one-hot instead of a dense softmax that was never sampled from.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_tokens_fast(
        &self,
        queue: &CommandQueue,
        cache: &DSparkCache,
        anchor: u32,
        max_drafts: usize,
        need_probs: bool,
        scratch: &mut LayerScratch,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)> {
        let Some(num_steps) = self.plan_fast_draft_steps(max_drafts, scratch)?
        else {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        };
        self.run_greedy_draft_cb(
            queue,
            cache,
            None,
            anchor,
            num_steps,
            scratch,
        )?;
        let (draft_tokens, confidences) =
            self.decode_greedy_draft_slots(num_steps);
        Ok(greedy_draft_proposal_result(
            draft_tokens,
            confidences,
            need_probs,
        ))
    }

    /// Greedy draft proposal that fuses an optional pending context append into
    /// the same command buffer as the DSpark transformer + Markov argmax steps.
    ///
    /// `pending_hidden` is `(hidden_buffer, kept_rows, start_offset)`; only the
    /// first `kept_rows` rows are appended to `cache` before the proposal reads
    /// the cache, after which `cache.offset` / `cache.ctx_len` are updated.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_tokens_fast_with_pending_context(
        &self,
        queue: &CommandQueue,
        cache: &mut DSparkCache,
        pending_hidden: Option<(&Buffer, usize, usize)>,
        anchor: u32,
        max_drafts: usize,
        need_probs: bool,
        scratch: &mut LayerScratch,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)> {
        let Some(num_steps) = self.plan_fast_draft_steps(max_drafts, scratch)?
        else {
            self.append_pending_context_standalone(
                queue,
                cache,
                pending_hidden,
                scratch,
            )?;
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        };
        if let Some((offset, ctx_len)) = self.run_greedy_draft_cb(
            queue,
            cache,
            pending_hidden,
            anchor,
            num_steps,
            scratch,
        )? {
            cache.offset = offset;
            cache.ctx_len = ctx_len;
        }
        let (draft_tokens, confidences) =
            self.decode_greedy_draft_slots(num_steps);
        Ok(greedy_draft_proposal_result(
            draft_tokens,
            confidences,
            need_probs,
        ))
    }

    /// Single-command-buffer GPU stochastic DSpark draft proposal.
    ///
    /// Runs the DSpark transformer, per-step Markov head + confidence head,
    /// and exact top-512 nucleus sampling in one command buffer, returning the
    /// sampled draft tokens together with their sparse proposal supports and
    /// confidence scores.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_tokens_stochastic_fast(
        &self,
        queue: &CommandQueue,
        cache: &DSparkCache,
        anchor: u32,
        max_drafts: usize,
        sampling: DSparkSamplingConfig,
        uniforms: &[f32],
        scratch: &mut LayerScratch,
    ) -> Result<StochasticDraftResult> {
        let Some(num_steps) =
            self.plan_stochastic_draft_steps(max_drafts, uniforms.len(), scratch)?
        else {
            return Ok(StochasticDraftResult::default());
        };
        self.run_stochastic_draft_cb(
            queue,
            cache,
            None,
            anchor,
            num_steps,
            sampling,
            uniforms,
            scratch,
        )?;
        Ok(self.decode_stochastic_draft_slots(num_steps))
    }

    /// Stochastic draft proposal that fuses an optional pending context append
    /// into the same command buffer as the DSpark transformer + Markov
    /// stochastic sampling steps.
    ///
    /// `pending_hidden` is `(hidden_buffer, kept_rows, start_offset)`; only the
    /// first `kept_rows` rows are appended to `cache` before the proposal reads
    /// the cache, after which `cache.offset` / `cache.ctx_len` are updated.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_tokens_stochastic_with_pending_context(
        &self,
        queue: &CommandQueue,
        cache: &mut DSparkCache,
        pending_hidden: Option<(&Buffer, usize, usize)>,
        anchor: u32,
        max_drafts: usize,
        sampling: DSparkSamplingConfig,
        uniforms: &[f32],
        scratch: &mut LayerScratch,
    ) -> Result<StochasticDraftResult> {
        let Some(num_steps) =
            self.plan_stochastic_draft_steps(max_drafts, uniforms.len(), scratch)?
        else {
            self.append_pending_context_standalone(
                queue,
                cache,
                pending_hidden,
                scratch,
            )?;
            return Ok(StochasticDraftResult::default());
        };
        if let Some((offset, ctx_len)) = self.run_stochastic_draft_cb(
            queue,
            cache,
            pending_hidden,
            anchor,
            num_steps,
            sampling,
            uniforms,
            scratch,
        )? {
            cache.offset = offset;
            cache.ctx_len = ctx_len;
        }
        Ok(self.decode_stochastic_draft_slots(num_steps))
    }

    /// Unified single-stream DSpark draft proposal with optional fused pending
    /// context append, supporting both greedy (`sampling: None`) and stochastic
    /// (`sampling: Some((cfg, uniforms))`) modes in a single command buffer.
    ///
    /// Designed as the zero-overhead per-rank entrypoint for distributed
    /// parallel drafting (e.g. Stream 0 on Rank 0 and Stream 1 on Rank 1
    /// concurrently).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_single_stream(
        &self,
        queue: &CommandQueue,
        cache: &mut DSparkCache,
        pending_hidden: Option<(&Buffer, usize, usize)>,
        anchor: u32,
        max_drafts: usize,
        sampling: Option<(DSparkSamplingConfig, &[f32])>,
        scratch: &mut LayerScratch,
    ) -> Result<SingleStreamDraftResult> {
        match sampling {
            None => {
                let (tokens, _probs, confidences) = self
                    .propose_draft_tokens_fast_with_pending_context(
                        queue,
                        cache,
                        pending_hidden,
                        anchor,
                        max_drafts,
                        false,
                        scratch,
                    )?;
                Ok(SingleStreamDraftResult {
                    tokens,
                    confidences,
                    q_ids: Vec::new(),
                    q_probs: Vec::new(),
                })
            }
            Some((sampling_cfg, uniforms)) => {
                let res = self.propose_draft_tokens_stochastic_with_pending_context(
                    queue,
                    cache,
                    pending_hidden,
                    anchor,
                    max_drafts,
                    sampling_cfg,
                    uniforms,
                    scratch,
                )?;
                Ok(res.into())
            }
        }
    }

    /// Batched greedy DSpark draft proposal for concurrent decode requests.
    ///
    /// Validates that `caches`, `anchors`, and `max_drafts_per_req` have equal
    /// lengths. For `2..=4` requests with `!need_probs`, all three DSpark
    /// transformer stages run fused in one command buffer while each request
    /// keeps its own sliding-window cache and disjoint output slots. Other
    /// shapes (single request, probability requests, more than four requests,
    /// or zero-draft entries) fall back to
    /// [`Self::propose_draft_tokens_fast`] per request.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_tokens_batch_fast(
        &self,
        queue: &CommandQueue,
        caches: &[&DSparkCache],
        anchors: &[u32],
        max_drafts_per_req: &[usize],
        need_probs: bool,
        scratch: &mut LayerScratch,
    ) -> Result<Vec<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>> {
        let b_n = caches.len();
        if anchors.len() != b_n || max_drafts_per_req.len() != b_n {
            bail!(
                "DSpark batch draft length mismatch: caches={b_n}, anchors={}, max_drafts={}",
                anchors.len(),
                max_drafts_per_req.len()
            );
        }
        if b_n == 0 {
            return Ok(Vec::new());
        }
        let cfg = self.cfg;
        let block = cfg.dspark_block_size.max(1);
        let steps: Vec<usize> = max_drafts_per_req
            .iter()
            .map(|&max_drafts| max_drafts.min(block))
            .collect();
        if steps.iter().all(|&step| step == 0) {
            return Ok((0..b_n)
                .map(|_| (Vec::new(), Vec::new(), Vec::new()))
                .collect());
        }

        let use_fused = !need_probs
            && (2..=DSPARK_BATCH_FAST_MAX_REQS).contains(&b_n)
            && steps.iter().all(|&step| step > 0)
            && self.weights.batch_scratch_fits(cfg, caches, &steps, scratch);
        if !use_fused {
            let mut results = Vec::with_capacity(b_n);
            for b in 0..b_n {
                results.push(self.propose_draft_tokens_fast(
                    queue,
                    caches[b],
                    anchors[b],
                    max_drafts_per_req[b],
                    need_probs,
                    scratch,
                )?);
            }
            return Ok(results);
        }

        for (b, &anchor) in anchors.iter().enumerate() {
            let slot = dspark_batch_token_slot(b, block, 0);
            let anchor_bytes = anchor.to_le_bytes();
            let dst = self.weights.gpu_draft_tokens.as_mut_ptr();
            // SAFETY: `batch_scratch_fits` verified `gpu_draft_tokens` holds
            // `b_n * (block + 1)` slots and no GPU command buffer is in flight
            // between decode steps.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    anchor_bytes.as_ptr(),
                    dst.add(slot * 4),
                    anchor_bytes.len(),
                );
            }
        }

        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            self.weights.encode_propose_hidden_batch_into(
                &mut enc,
                cfg,
                self.kernels,
                self.mla_kernels,
                self.embed_weight,
                self.head_weight,
                caches,
                anchors,
                &steps,
                scratch,
            )?;
            enc.memory_barrier_buffers();
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;

        let token_bytes = self.weights.gpu_draft_tokens.as_bytes();
        let conf_bytes = self.weights.gpu_draft_confs.as_bytes();
        let mut results = Vec::with_capacity(b_n);
        for (b, &steps_b) in steps.iter().enumerate() {
            let mut draft_tokens = Vec::with_capacity(steps_b);
            let mut confidences = Vec::with_capacity(steps_b);
            let token_base = dspark_batch_token_slot(b, block, 0);
            let conf_base = dspark_batch_conf_slot(b, block, 0);
            for pos in 0..steps_b {
                let toff = (token_base + pos + 1) * 4;
                let token = u32::from_le_bytes([
                    token_bytes[toff],
                    token_bytes[toff + 1],
                    token_bytes[toff + 2],
                    token_bytes[toff + 3],
                ]);
                let coff = (conf_base + pos) * 4;
                let confidence = f32::from_le_bytes([
                    conf_bytes[coff],
                    conf_bytes[coff + 1],
                    conf_bytes[coff + 2],
                    conf_bytes[coff + 3],
                ]);
                draft_tokens.push(token);
                confidences.push(confidence);
                if stop_after_draft(pos, confidence) {
                    break;
                }
            }
            results.push((draft_tokens, Vec::new(), confidences));
        }
        Ok(results)
    }

    /// Batched single-command-buffer GPU stochastic DSpark draft proposal.
    ///
    /// Validates that all per-request slices have equal lengths. For `2..=4`
    /// requests with nonzero steps, all DSpark transformer stages and the
    /// per-request stochastic Markov loops run fused in one command buffer,
    /// writing disjoint sparse-Q rows and uniform slots per request. Other
    /// shapes fall back to [`Self::propose_draft_tokens_stochastic_fast`] per
    /// request.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_draft_tokens_stochastic_batch_fast(
        &self,
        queue: &CommandQueue,
        caches: &[&DSparkCache],
        anchors: &[u32],
        max_drafts_per_req: &[usize],
        samplings: &[DSparkSamplingConfig],
        uniforms_per_req: &[&[f32]],
        scratch: &mut LayerScratch,
    ) -> Result<Vec<StochasticDraftResult>> {
        let b_n = caches.len();
        if anchors.len() != b_n
            || max_drafts_per_req.len() != b_n
            || samplings.len() != b_n
            || uniforms_per_req.len() != b_n
        {
            bail!(
                "DSpark batch stochastic draft length mismatch: caches={b_n}, anchors={}, max_drafts={}, samplings={}, uniforms={}",
                anchors.len(),
                max_drafts_per_req.len(),
                samplings.len(),
                uniforms_per_req.len()
            );
        }
        if b_n == 0 {
            return Ok(Vec::new());
        }
        let cfg = self.cfg;
        let block = cfg.dspark_block_size.max(1);
        let steps: Vec<usize> = max_drafts_per_req
            .iter()
            .enumerate()
            .map(|(b, &max_drafts)| max_drafts.min(block).min(uniforms_per_req[b].len()))
            .collect();
        if steps.iter().all(|&step| step == 0) {
            return Ok((0..b_n)
                .map(|_| StochasticDraftResult::default())
                .collect());
        }

        let use_fused = (2..=DSPARK_BATCH_FAST_MAX_REQS).contains(&b_n)
            && steps.iter().all(|&step| step > 0)
            && self.weights.batch_scratch_fits(cfg, caches, &steps, scratch)
            && self
                .weights
                .stochastic_batch_scratch_fits(cfg, caches, scratch);
        if !use_fused {
            let mut results = Vec::with_capacity(b_n);
            for b in 0..b_n {
                results.push(self.propose_draft_tokens_stochastic_fast(
                    queue,
                    caches[b],
                    anchors[b],
                    max_drafts_per_req[b],
                    samplings[b],
                    uniforms_per_req[b],
                    scratch,
                )?);
            }
            return Ok(results);
        }

        for (b, &anchor) in anchors.iter().enumerate() {
            let slot = dspark_batch_token_slot(b, block, 0);
            let anchor_bytes = anchor.to_le_bytes();
            let dst = self.weights.gpu_draft_tokens.as_mut_ptr();
            // SAFETY: `batch_scratch_fits` verified `gpu_draft_tokens` holds
            // `b_n * (block + 1)` slots and no GPU command buffer is in flight
            // between decode steps.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    anchor_bytes.as_ptr(),
                    dst.add(slot * 4),
                    anchor_bytes.len(),
                );
            }
        }
        for (b, &steps_b) in steps.iter().enumerate() {
            let u_base = dspark_batch_q_row(b, block, 0);
            write_uniform_slots(
                &self.weights.gpu_draft_uniforms,
                u_base,
                &uniforms_per_req[b][..steps_b],
            );
        }

        let cb = queue.new_command_buffer()?;
        {
            let mut enc = cb.new_compute_encoder()?;
            self.weights.encode_propose_hidden_batch_stochastic_into(
                &mut enc,
                cfg,
                self.kernels,
                self.mla_kernels,
                self.embed_weight,
                self.head_weight,
                caches,
                anchors,
                &steps,
                samplings,
                scratch,
            )?;
            enc.memory_barrier_buffers();
            enc.end();
        }
        cb.commit();
        cb.wait_until_completed()?;

        let token_bytes = self.weights.gpu_draft_tokens.as_bytes();
        let conf_bytes = self.weights.gpu_draft_confs.as_bytes();
        let q_ids_bytes = self.weights.gpu_draft_q_ids.as_bytes();
        let q_probs_bytes = self.weights.gpu_draft_q_probs.as_bytes();
        let q_len_bytes = self.weights.gpu_draft_q_len.as_bytes();
        let mut results = Vec::with_capacity(b_n);
        for (b, &steps_b) in steps.iter().enumerate() {
            results.push(decode_stochastic_draft_result(
                steps_b,
                dspark_batch_token_slot(b, block, 0),
                dspark_batch_conf_slot(b, block, 0),
                dspark_batch_q_row(b, block, 0),
                token_bytes,
                conf_bytes,
                q_ids_bytes,
                q_probs_bytes,
                q_len_bytes,
            ));
        }
        Ok(results)
    }
}

/// Confidence threshold below which the Markov loop stops issuing further
/// draft steps (after retaining the token whose confidence collapsed).
const DRAFT_EARLY_STOP_CONFIDENCE: f32 = 0.15;

/// Row indices read by the Markov draft loop.
///
/// The first draft after the anchor reads proposal row 0 (both hidden state
/// and base logits), the second reads row 1, and so on, for at most `block`
/// drafts.
fn dspark_draft_positions(max_drafts: usize, block: usize, rows: usize) -> Vec<usize> {
    let cap = max_drafts.min(block).min(rows);
    (0..cap).collect()
}

/// Whether the Markov loop should stop after retaining draft `pos`.
///
/// The first draft (`pos == 0`) is always retained so `plan_dspark_depth` can
/// observe its confidence; later drafts stop once confidence drops below
/// [`DRAFT_EARLY_STOP_CONFIDENCE`].
fn stop_after_draft(pos: usize, confidence: f32) -> bool {
    pos >= 1 && confidence < DRAFT_EARLY_STOP_CONFIDENCE
}

/// Copy `uniforms` into `buffer` as little-endian `f32` starting at float slot
/// `slot_base`.
fn write_uniform_slots(buffer: &Buffer, slot_base: usize, uniforms: &[f32]) {
    let end_byte = slot_base
        .saturating_add(uniforms.len())
        .saturating_mul(4);
    assert!(
        end_byte <= buffer.len(),
        "uniform buffer too small: need {end_byte} bytes, have {}",
        buffer.len()
    );
    let dst = buffer.as_mut_ptr();
    for (i, &uniform) in uniforms.iter().enumerate() {
        let bytes = uniform.to_le_bytes();
        let offset = (slot_base + i) * 4;
        // SAFETY: `end_byte <= buffer.len()`, no GPU command buffer is in
        // flight between decode steps, and each iteration writes a disjoint
        // 4-byte slot.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(offset), 4);
        }
    }
}

fn read_u32_le(bytes: &[u8], byte_offset: usize) -> Option<u32> {
    let end = byte_offset.checked_add(4)?;
    let raw = bytes.get(byte_offset..end)?;
    Some(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

fn read_f32_le(bytes: &[u8], byte_offset: usize) -> Option<f32> {
    read_u32_le(bytes, byte_offset).map(f32::from_bits)
}

/// Decode one request's GPU stochastic draft readback from host-visible bytes.
///
/// Token slots follow [`dspark_batch_token_slot`] (`anchor` at base slot and
/// drafts at `base + pos + 1`), confidence slots follow
/// [`dspark_batch_conf_slot`], and sparse-Q rows follow [`dspark_batch_q_row`].
/// Applies [`stop_after_draft`] truncation and falls back to a one-hot
/// `[token] / [1.0]` support when the GPU reports `q_len == 0`.
#[allow(clippy::too_many_arguments)]
fn decode_stochastic_draft_result(
    steps: usize,
    token_slot_base: usize,
    conf_slot_base: usize,
    q_row_base: usize,
    token_bytes: &[u8],
    conf_bytes: &[u8],
    q_ids_bytes: &[u8],
    q_probs_bytes: &[u8],
    q_len_bytes: &[u8],
) -> StochasticDraftResult {
    let mut result = StochasticDraftResult::default();
    if steps == 0 {
        return result;
    }
    result.tokens.reserve(steps);
    result.q_ids.reserve(steps);
    result.q_probs.reserve(steps);
    result.confidences.reserve(steps);
    for pos in 0..steps {
        let token = read_u32_le(token_bytes, (token_slot_base + pos + 1) * 4).unwrap_or(0);
        let confidence = read_f32_le(conf_bytes, (conf_slot_base + pos) * 4).unwrap_or(0.0);
        let q_row = q_row_base + pos;
        let q_len = read_u32_le(q_len_bytes, q_row * 4)
            .unwrap_or(0)
            .min(DSPARK_SPARSE_Q_K as u32) as usize;
        let (ids, probs) = if q_len == 0 {
            (vec![token], vec![1.0f64])
        } else {
            let mut ids = Vec::with_capacity(q_len);
            let mut probs = Vec::with_capacity(q_len);
            let row_byte_base = q_row.saturating_mul(DSPARK_SPARSE_Q_K).saturating_mul(4);
            for i in 0..q_len {
                let offset = row_byte_base + i * 4;
                ids.push(read_u32_le(q_ids_bytes, offset).unwrap_or(0));
                probs.push(read_f32_le(q_probs_bytes, offset).unwrap_or(0.0) as f64);
            }
            (ids, probs)
        };
        result.tokens.push(token);
        result.q_ids.push(ids);
        result.q_probs.push(probs);
        result.confidences.push(confidence);
        if stop_after_draft(pos, confidence) {
            break;
        }
    }
    result
}

/// Assemble a greedy draft proposal result.
///
/// Greedy drafting deterministically selects `greedy_argmax` token IDs, so the
/// true proposal distribution is one-hot at each selected token. Returning an
/// empty `draft_probs` list for both `need_probs` values (including the legacy
/// `need_probs == true` fallback path) makes verification treat `q` as exact
/// one-hot instead of pairing a deterministic argmax token with a dense
/// softmax `q` that was never sampled from.
fn greedy_draft_proposal_result(
    draft_tokens: Vec<u32>,
    confidences: Vec<f32>,
    _need_probs: bool,
) -> (Vec<u32>, Vec<Vec<f32>>, Vec<f32>) {
    (draft_tokens, Vec::new(), confidences)
}

#[cfg(test)]
fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        let v = if raw.is_nan() {
            f32::NEG_INFINITY
        } else {
            raw
        };
        if i == 0 || v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

struct DSparkAttnBlock<'a> {
    row_start: usize,
    ctx_kv: &'a Buffer,
    ctx_len: usize,
}

/// Borrowed view of a DSpark cache with effective proposal metadata.
///
/// Allows a fused draft command buffer to run `append_context` first and then
/// encode the proposal against the post-append `offset` / `ctx_len` without
/// mutating the cache until the command buffer completes.
#[derive(Clone, Copy)]
struct DSparkCacheView<'a> {
    offset: usize,
    ctx_len: usize,
    kv_window: &'a [Buffer; 3],
}

impl<'a> DSparkCacheView<'a> {
    fn from_cache(cache: &'a DSparkCache) -> Self {
        Self {
            offset: cache.offset,
            ctx_len: cache.ctx_len,
            kv_window: &cache.kv_window,
        }
    }
}

struct DSparkBlockSource<'a> {
    view: DSparkCacheView<'a>,
    row_start: usize,
}

#[allow(clippy::too_many_arguments)]
fn encode_dspark_block(
    enc: &mut ComputeEncoder<'_>,
    w: &DeepSeekLayerWeights,
    cfg: &DeepSeekV41TextConfig,
    kernels: &DeepSeekKernels,
    mla: &MlaDsaKernels,
    s: &LayerScratch,
    blocks: &[DSparkAttnBlock<'_>],
    block: usize,
    t: usize,
    rd: u32,
    eps: f32,
) -> Result<()> {
    let d = cfg.hidden_size as u32;
    let hc = cfg.hc_mult as u32;
    let h_heads = cfg.num_attention_heads as u32;
    let hd = cfg.head_dim as u32;
    let q_rank = cfg.q_lora_rank as u32;
    let og = cfg.o_groups as u32;
    let o_rank = cfg.o_lora_rank as u32;
    let inter = cfg.moe_intermediate_size as u32;
    let topk = w.topk as u32;
    let num_experts = w.num_experts as u32;
    let eps = cfg.rms_norm_eps.max(eps);
    let t1 = t == 1;
    let t_nax = (2..=16).contains(&t);
    for blk in blocks {
        if blk.row_start.saturating_add(block) > t {
            bail!(
                "DSpark attention block rows {}..{} exceed proposal rows {t}",
                blk.row_start,
                blk.row_start.saturating_add(block)
            );
        }
    }

    // HC attn mix + attn pre-norm.
    if t1 {
        kernels.hc_mix_pre_norm_t1(
            enc,
            &s.h,
            &w.hc_attn.fn_w,
            &w.hc_attn.scale,
            &w.hc_attn.base,
            &s.pre,
            &w.attn_norm,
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
            &w.hc_attn.fn_w,
            &w.hc_attn.scale,
            &w.hc_attn.base,
            &s.pre,
            &w.attn_norm,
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
            &w.hc_attn.fn_w,
            &w.hc_attn.scale,
            &w.hc_attn.base,
            &s.hc_partials,
            &s.mix_pre,
            &s.mix_post,
            &s.mix_comb,
            t as u32,
            d,
            cfg.hc_eps,
        );
        enc.memory_barrier_buffers();
        kernels.hc_pre_norm_bf16(
            enc,
            &s.h,
            &s.pre,
            &w.attn_norm,
            &s.x,
            Some(&s.xq),
            t as u32,
            d,
            true,
        );
        enc.memory_barrier_buffers();
    }

    // Input projections (fused dual linear / NAX).
    if t1 {
        kernels.mxfp8_dual_linear_bf16(
            enc,
            &s.xq,
            &w.attn.wq_a_w,
            &w.attn.wq_a_s,
            &s.query_lora,
            &w.attn.wkv_w,
            &w.attn.wkv_s,
            &s.kv_input,
            q_rank,
            hd,
            d,
        );
    } else if !t_nax
        || !kernels.mxfp8_dual_linear_nax_bf16(
            enc,
            &s.xq,
            &w.attn.wq_a_w,
            &w.attn.wq_a_s,
            &s.query_lora,
            &w.attn.wkv_w,
            &w.attn.wkv_s,
            &s.kv_input,
            t as u32,
            q_rank,
            hd,
            d,
        )
    {
        kernels.mxfp8_linear_bf16(
            enc,
            &s.xq,
            &w.attn.wq_a_w,
            &w.attn.wq_a_s,
            &s.query_lora,
            t as u32,
            q_rank,
            d,
        );
        kernels.mxfp8_linear_bf16(
            enc,
            &s.xq,
            &w.attn.wkv_w,
            &w.attn.wkv_s,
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
    if t1_mid {
        kernels.attn_mid_norm_rope_aq_bf16(
            enc,
            &s.query_lora,
            &w.attn.q_norm,
            &s.qr,
            &s.qr_q,
            &s.kv_input,
            &w.attn.kv_norm,
            &s.kv_norm,
            &s.kv_rope,
            &s.cos_main,
            &s.sin_main,
            q_rank,
            hd,
            rd,
            eps,
        );
        enc.memory_barrier_buffers();
    } else if batch_mid {
        kernels.attn_mid_norm_rope_aq_batch_bf16(
            enc,
            &s.query_lora,
            &w.attn.q_norm,
            &s.qr,
            &s.qr_q,
            &s.kv_input,
            &w.attn.kv_norm,
            &s.kv_norm,
            &s.kv_rope,
            &s.cos_main,
            &s.sin_main,
            q_rank,
            hd,
            rd,
            eps,
            t as u32,
        );
        enc.memory_barrier_buffers();
    } else {
        kernels.rmsnorm_act_quant_bf16(
            enc,
            &s.query_lora,
            &w.attn.q_norm,
            &s.qr,
            &s.qr_q,
            t as u32,
            q_rank,
            eps,
        );
        kernels.rmsnorm_bf16(
            enc,
            &s.kv_input,
            &w.attn.kv_norm,
            &s.kv_norm,
            t as u32,
            hd,
            eps,
        );
        enc.memory_barrier_buffers();
        if hd % 32 == 0 {
            kernels.rope_act_quant_bf16(
                enc,
                &s.kv_norm,
                &s.cos_main,
                &s.sin_main,
                &s.kv_rope,
                t as u32,
                1,
                hd,
                rd,
                false,
            );
        } else {
            encode_rope_offset(
                enc,
                &kernels.rope_bf16,
                &s.kv_norm,
                0,
                &s.cos_main,
                &s.sin_main,
                &s.kv_rope,
                0,
                t as u32,
                1,
                hd,
                rd,
                false,
            );
            enc.memory_barrier_buffers();
            kernels.act_quant_fp8_gs32(enc, &s.kv_rope, &s.kv_rope, t as u32, hd);
        }
        enc.memory_barrier_buffers();
    }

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
    let fused_wqb = if t_nax
        && kernels.mxfp8_wqb_rope_nax_bf16(
            enc,
            &s.qr_q,
            &w.attn.wq_b_w,
            &w.attn.wq_b_s,
            &s.cos_main,
            &s.sin_main,
            &s.q_rope,
            t as u32,
            q_out,
            q_rank,
            hd,
            rd,
        )
    {
        true
    } else if t1_wqb {
        kernels.mxfp8_wqb_rope_bf16(
            enc,
            &s.qr_q,
            &w.attn.wq_b_w,
            &w.attn.wq_b_s,
            &s.q_proj,
            &s.cos_main,
            &s.sin_main,
            &s.q_rope,
            1,
            q_out,
            q_rank,
            hd,
            rd,
        );
        true
    } else {
        false
    };
    if !fused_wqb {
        kernels.mxfp8_linear_bf16(
            enc,
            &s.qr_q,
            &w.attn.wq_b_w,
            &w.attn.wq_b_s,
            &s.q_proj,
            t as u32,
            q_out,
            q_rank,
        );
        enc.memory_barrier_buffers();
        encode_rope_offset(
            enc,
            &kernels.rope_bf16,
            &s.q_proj,
            0,
            &s.cos_main,
            &s.sin_main,
            &s.q_rope,
            0,
            t as u32,
            h_heads,
            hd,
            rd,
            false,
        );
    }
    enc.memory_barrier_buffers();

    // Build each proposal block's context + draft KV in the shared KV work
    // buffer and run non-causal block attention. Blocks are processed
    // sequentially so the work buffer only needs `max(ctx_len) + block` rows
    // while dense projections above run fused over all `t` rows.
    let hd_usize = hd as usize;
    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    for blk in blocks {
        let kv_len = blk.ctx_len + block;
        let need_bytes = kv_len * hd_usize * 2;
        if s.dspark_kv_work.len() < need_bytes {
            bail!(
                "DSpark KV work buffer too small: need {need_bytes} bytes for ctx_len {} + block {block}, have {}",
                blk.ctx_len,
                s.dspark_kv_work.len()
            );
        }
        let new_kv_offset = blk.row_start * hd_usize * 2;
        if blk.ctx_len > 0 && new_kv_offset % 4 == 0 {
            kernels.assemble_local_kv_offset_bf16(
                enc,
                blk.ctx_kv,
                &s.kv_rope,
                new_kv_offset,
                &s.dspark_kv_work,
                blk.ctx_len as u32,
                block as u32,
                hd,
            );
        } else {
            if blk.ctx_len > 0 {
                mla.copy_bf16(
                    enc,
                    blk.ctx_kv,
                    0,
                    &s.dspark_kv_work,
                    0,
                    blk.ctx_len as u32 * hd,
                );
            }
            mla.copy_bf16(
                enc,
                &s.kv_rope,
                new_kv_offset,
                &s.dspark_kv_work,
                blk.ctx_len * hd_usize * 2,
                block as u32 * hd,
            );
        }
        enc.memory_barrier_buffers();
        let q_out_offset = blk.row_start * h_heads as usize * hd_usize * 2;
        if !(kernels.has_nax()
            && kernels.local_attn_sink_bf16_nax_h16_at(
                enc,
                &s.q_rope,
                q_out_offset,
                &s.dspark_kv_work,
                0,
                &w.attn.attn_sink,
                &s.attn_out,
                q_out_offset,
                block as u32,
                h_heads,
                hd,
                kv_len as u32,
                (kv_len + block) as u32,
                (kv_len as i32) - 1,
                scale,
            ))
        {
            encode_local_attn_offset(
                enc,
                &kernels.local_attn_sink_bf16,
                &s.q_rope,
                q_out_offset,
                &s.dspark_kv_work,
                0,
                &w.attn.attn_sink,
                &s.attn_out,
                q_out_offset,
                block as u32,
                h_heads,
                hd,
                kv_len as u32,
                (kv_len + block) as u32,
                (kv_len as i32) - 1,
                scale,
            );
        }
        enc.memory_barrier_buffers();
    }

    if hd % 32 == 0 && rd > 0 {
        kernels.rope_act_quant_bf16(
            enc,
            &s.attn_out,
            &s.cos_main,
            &s.sin_main,
            &s.attn_out_q,
            t as u32,
            h_heads,
            hd,
            rd,
            true,
        );
    } else {
        encode_rope_offset(
            enc,
            &kernels.rope_bf16,
            &s.attn_out,
            0,
            &s.cos_main,
            &s.sin_main,
            &s.attn_out_rope,
            0,
            t as u32,
            h_heads,
            hd,
            rd,
            true,
        );
        enc.memory_barrier_buffers();
        kernels.act_quant_fp8_gs32(
            enc,
            &s.attn_out_rope,
            &s.attn_out_q,
            t as u32,
            h_heads * hd,
        );
    }
    enc.memory_barrier_buffers();
    if t1 {
        kernels.mxfp8_woa_act_quant_bf16(
            enc,
            &s.attn_out_q,
            &w.attn.wo_a_w,
            &s.wo_a_out,
            &s.wo_a_out_q,
            og,
            o_rank,
            h_heads * hd / og,
        );
    } else if !t_nax
        || !kernels.wo_a_grouped_act_quant_nax_bf16(
            enc,
            &s.attn_out_q,
            &w.attn.wo_a_w,
            &s.wo_a_out,
            &s.wo_a_out_q,
            t as u32,
            og,
            o_rank,
            h_heads * hd / og,
        )
    {
        kernels.wo_a_grouped_bf16(
            enc,
            &s.attn_out_q,
            &w.attn.wo_a_w,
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
    if t1 {
        kernels.mxfp8_wob_hc_post_t1(
            enc,
            &s.wo_a_out_q,
            &w.attn.wo_b_w,
            &w.attn.wo_b_s,
            &s.attn_sub,
            &s.h,
            &s.mix_post,
            &s.mix_comb,
            &s.h,
            d,
            og * o_rank,
            d,
        );
    } else if !t_nax
        || !kernels.mxfp8_wob_hc_post_nax_bf16(
            enc,
            &s.wo_a_out_q,
            &w.attn.wo_b_w,
            &w.attn.wo_b_s,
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
        kernels.mxfp8_linear_bf16(
            enc,
            &s.wo_a_out_q,
            &w.attn.wo_b_w,
            &w.attn.wo_b_s,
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

    // FFN HC mix + FFN pre-norm.
    if t1 {
        kernels.hc_mix_pre_norm_t1(
            enc,
            &s.h,
            &w.hc_ffn.fn_w,
            &w.hc_ffn.scale,
            &w.hc_ffn.base,
            &s.mix_pre,
            &w.ffn_norm,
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
            &w.hc_ffn.fn_w,
            &w.hc_ffn.scale,
            &w.hc_ffn.base,
            &s.mix_pre,
            &w.ffn_norm,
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
            &w.hc_ffn.fn_w,
            &w.hc_ffn.scale,
            &w.hc_ffn.base,
            &s.hc_partials,
            &s.pre,
            &s.mix_post,
            &s.mix_comb,
            t as u32,
            d,
            cfg.hc_eps,
        );
        enc.memory_barrier_buffers();
        kernels.hc_pre_norm_bf16(
            enc,
            &s.h,
            &s.mix_pre,
            &w.ffn_norm,
            &s.x,
            Some(&s.xq),
            t as u32,
            d,
            true,
        );
        enc.memory_barrier_buffers();
    }
    if t1 {
        kernels.mxfp8_shared_gate_up_swiglu_ssp_t1(
            enc,
            &s.xq,
            &w.shared_experts.w1_w,
            &w.shared_experts.w1_s,
            &w.shared_experts.w3_w,
            &w.shared_experts.w3_s,
            &s.x,
            &w.gate.weight,
            &s.shared_gate_up,
            &s.gate_scores,
            inter,
            d,
            num_experts,
            cfg.swiglu_limit,
        );
        enc.memory_barrier_buffers();
        kernels.mxfp8_shared_w2_gate_topk_t1(
            enc,
            &s.shared_gate_up,
            &w.shared_experts.w2_w,
            &w.shared_experts.w2_s,
            &s.shared_out,
            &s.gate_scores,
            &w.gate.bias,
            &s.gate_idx,
            &s.gate_w,
            d,
            inter,
            num_experts,
            topk,
            cfg.routed_scaling_factor,
        );
        enc.memory_barrier_buffers();
    } else {
        kernels.gate_sqrtsoftplus_topk_fast(
            enc,
            &s.x,
            &w.gate.weight,
            &w.gate.bias,
            &s.gate_idx,
            &s.gate_w,
            &s.gate_scores,
            t as u32,
            d,
            num_experts,
            topk,
            cfg.routed_scaling_factor,
        );
        kernels.mxfp8_shared_gate_up_swiglu(
            enc,
            &s.xq,
            &w.shared_experts.w1_w,
            &w.shared_experts.w1_s,
            &w.shared_experts.w3_w,
            &w.shared_experts.w3_s,
            &s.shared_gate_up,
            t as u32,
            inter,
            d,
            cfg.swiglu_limit,
        );
        enc.memory_barrier_buffers();
        // Shared expert `w2` writes `s.shared_out`, which is disjoint from
        // routed expert buffers until `moe_combine_hc_post_bf16`. Schedule it
        // in parallel with `routed_experts` gate/up below to eliminate the
        // redundant barrier after `shared_out`.
    }

    let r = t as u32 * topk;
    match &w.experts {
        LayerExpertStorage::AllResident {
            w1_w,
            w1_s,
            w3_w,
            w3_s,
            w2_w,
            w2_s,
            packed_scales,
        } => {
            let grouped_r = t * w.topk;
            if t > 1 && grouped_r <= 192 && grouped_r <= s.max_group_capacity {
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
                kernels.mxfp8_linear_bf16(
                    enc,
                    &s.shared_gate_up,
                    &w.shared_experts.w2_w,
                    &w.shared_experts.w2_s,
                    &s.shared_out,
                    t as u32,
                    d,
                    inter,
                );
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
                if !t1 {
                    kernels.mxfp8_linear_bf16(
                        enc,
                        &s.shared_gate_up,
                        &w.shared_experts.w2_w,
                        &w.shared_experts.w2_s,
                        &s.shared_out,
                        t as u32,
                        d,
                        inter,
                    );
                }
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
            bail!("DSpark blocks expect resident experts")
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
    let _ = hc;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        DSPARK_BATCH_FAST_MAX_REQS, DSPARK_GPU_BATCH_CAPACITY, DSPARK_SPARSE_Q_K,
        DSPARK_FUSED_CONTEXT_MAX_ROWS,
        decode_stochastic_draft_result, dspark_batch_conf_slot, dspark_batch_layer_rows,
        dspark_batch_q_row, dspark_batch_row_start, dspark_batch_token_slot,
        dspark_append_context_geometry, dspark_draft_positions,
        dspark_fused_context_rope_bytes, dspark_gpu_draft_buffer_bytes,
        dspark_gpu_sparse_q_buffer_bytes, dspark_head_rows, greedy_argmax,
        greedy_draft_proposal_result, stop_after_draft,
    };
    use bf_weights::DeepSeekV41TextConfig;

    fn encode_u32_bytes(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn dspark_cache_metadata_defaults() {
        let cfg = DeepSeekV41TextConfig::default();
        assert_eq!(cfg.num_nextn_predict_layers, 3);
        assert_eq!(cfg.dspark_block_size, 5);
        assert_eq!(cfg.dspark_noise_token_id, 128_799);
        assert_eq!(cfg.dspark_markov_rank, 256);
        assert_eq!(cfg.dspark_n_routed_experts, 128);
        assert_eq!(cfg.dspark_num_experts_per_tok, 3);
    }

    #[test]
    fn dspark_fused_context_rope_buffers_hold_sixteen_rows() {
        let cfg = DeepSeekV41TextConfig::default();
        assert_eq!(cfg.qk_rope_head_dim, 64);
        assert_eq!(DSPARK_FUSED_CONTEXT_MAX_ROWS, 16);
        assert_eq!(
            dspark_fused_context_rope_bytes(&cfg),
            DSPARK_FUSED_CONTEXT_MAX_ROWS * (cfg.qk_rope_head_dim / 2) * 4
        );
        assert_eq!(dspark_fused_context_rope_bytes(&cfg), 2_048);

        let mut cfg32 = cfg.clone();
        cfg32.qk_rope_head_dim = 32;
        assert_eq!(dspark_fused_context_rope_bytes(&cfg32), 1_024);
    }

    #[test]
    fn dspark_append_context_geometry_keeps_offsets_contiguous() {
        let cfg = DeepSeekV41TextConfig::default();
        let window = cfg.sliding_window.max(1);
        let block = cfg.dspark_block_size.max(1);

        // Initial prefill append from offset 0.
        let g = dspark_append_context_geometry(0, 0, window, 5, None)
            .expect("first append");
        assert_eq!((g.start, g.new_offset, g.new_ctx_len), (0, 5, 5));
        let mut cache_offset = g.new_offset;
        let mut ctx_len = g.new_ctx_len;

        // Each verify batch starts where the flushed cache ends and the fused
        // append keeps exactly `kept_rows` (1 + accepted drafts) rows.
        for kept_rows in 1..=6usize {
            let verify_start = cache_offset;
            let g = dspark_append_context_geometry(
                cache_offset,
                ctx_len,
                window,
                kept_rows,
                Some(verify_start),
            )
            .expect("contiguous fused append");
            assert_eq!(g.start, verify_start);
            assert_eq!(g.new_offset, verify_start + kept_rows);
            assert_eq!(
                g.new_ctx_len,
                (ctx_len + kept_rows).min(window)
            );
            // Proposal draft positions begin immediately after appended rows.
            for j in 0..block {
                assert_eq!(g.new_offset + j, verify_start + kept_rows + j);
            }
            cache_offset = g.new_offset;
            ctx_len = g.new_ctx_len;
        }

        // Non-contiguous explicit offsets are rejected when cache is non-empty.
        let err = dspark_append_context_geometry(
            cache_offset,
            ctx_len,
            window,
            2,
            Some(0),
        )
        .expect_err("gap must be rejected");
        assert!(err.to_string().contains("not contiguous"));

        // A reset cache (offset 0) accepts an explicit start offset.
        let g = dspark_append_context_geometry(0, 0, window, 2, Some(10))
            .expect("reset cache accepts explicit start");
        assert_eq!(g.start, 10);
        assert_eq!(g.new_offset, 12);

        // Sliding window clamps ctx_len while offset keeps advancing.
        let g = dspark_append_context_geometry(window, window, window, 3, Some(window))
            .expect("window roll");
        assert_eq!(g.new_ctx_len, window);
        assert_eq!(g.new_offset, window + 3);

        // Zero rows leave the offset unchanged.
        let g = dspark_append_context_geometry(4, 4, window, 0, None)
            .expect("zero rows");
        assert_eq!(g.new_offset, 4);
        assert_eq!(g.new_ctx_len, 4);
    }

    #[test]
    fn legacy_need_probs_greedy_proposal_is_exact_one_hot() {
        // The legacy CPU fallback selected tokens deterministically via
        // `greedy_argmax`; pairing that token with a dense `softmax` proposal
        // as `q` would bias speculative verification.
        let logits = [0.25f32, 3.0, 1.5, 3.0];
        let token = greedy_argmax(&logits);
        assert_eq!(token, 1, "ties resolve to the lowest token id");

        for need_probs in [false, true] {
            let (tokens, draft_probs, confidences) =
                greedy_draft_proposal_result(vec![token], vec![0.75], need_probs);
            assert_eq!(tokens, vec![token]);
            assert_eq!(confidences, vec![0.75]);
            assert!(
                draft_probs.is_empty(),
                "need_probs={need_probs}: deterministic argmax proposal must return empty draft_probs (exact one-hot q), never a dense softmax"
            );
        }

        // A dense softmax over these logits would not be one-hot, confirming
        // the rejected pairing is genuinely biased for this input.
        let max_val = 3.0f32;
        let exps: Vec<f64> = logits
            .iter()
            .map(|&v| ((v - max_val) as f64).exp())
            .collect();
        let sum: f64 = exps.iter().sum();
        assert!(exps[1] / sum < 1.0);
    }

    #[test]
    fn dspark_draft_positions_align_row_zero_and_support_block_size_five() {
        let cfg = DeepSeekV41TextConfig::default();
        let block = cfg.dspark_block_size;
        assert_eq!(block, 5);
        // A full block yields all 5 drafts from proposal rows 0..5; row 0 is
        // the first draft after the anchor (never skipped).
        assert_eq!(dspark_draft_positions(5, block, block), vec![0, 1, 2, 3, 4]);
        assert_eq!(dspark_draft_positions(8, block, block), vec![0, 1, 2, 3, 4]);
        // Smaller requests still start at row 0 and respect available rows.
        assert_eq!(dspark_draft_positions(2, block, block), vec![0, 1]);
        assert_eq!(dspark_draft_positions(5, block, 3), vec![0, 1, 2]);
        assert!(dspark_draft_positions(5, block, 0).is_empty());

        // Hidden and logits row byte offsets align on the same row index.
        let d = 8usize;
        let vocab = 16usize;
        for (idx, pos) in dspark_draft_positions(5, block, block)
            .into_iter()
            .enumerate()
        {
            assert_eq!(pos, idx);
            assert_eq!(pos * d * 2, idx * d * 2);
            assert_eq!(pos * vocab * 4, idx * vocab * 4);
        }
    }

    #[test]
    fn dspark_fast_lm_head_slices_to_requested_rows_when_max_drafts_below_block() {
        let block = 5usize;
        for max_drafts in 0..=block + 2 {
            let clamped = max_drafts.min(block);
            let positions = dspark_draft_positions(max_drafts, block, block);
            assert_eq!(positions.len(), clamped);
            assert!(positions.iter().copied().eq(0..clamped));
            let head_rows = dspark_head_rows(clamped, block);
            assert_eq!(head_rows, clamped);
            assert!(head_rows <= block);
        }
        // A cold-essay request with max_drafts = 2 only runs 2 rows through
        // the final norm and 129,280-vocab LM head even though the transformer
        // evaluates the full non-causal 5-row proposal block.
        let max_drafts = 2usize;
        let head_rows = dspark_head_rows(max_drafts, block);
        assert_eq!(head_rows, 2);
        let d = 4096usize;
        let vocab = 129_280usize;
        assert_eq!(
            (0..head_rows)
                .map(|row| row * d * 2)
                .collect::<Vec<_>>(),
            vec![0, d * 2]
        );
        assert_eq!(
            (0..head_rows)
                .map(|row| row * vocab * 4)
                .collect::<Vec<_>>(),
            vec![0, vocab * 4]
        );
        assert!(head_rows * vocab * 4 < block * vocab * 4);
        // Requests larger than the block clamp to all proposal rows, while a
        // zero-row request runs no LM-head projections at all.
        assert_eq!(dspark_head_rows(8, block), block);
        assert_eq!(dspark_head_rows(0, block), 0);
    }

    #[test]
    fn dspark_gpu_draft_scratch_covers_eight_batched_requests() {
        let block = 5usize;
        let (token_bytes, conf_bytes) = dspark_gpu_draft_buffer_bytes(block);
        assert_eq!(token_bytes, DSPARK_GPU_BATCH_CAPACITY * (block + 1) * 4);
        assert_eq!(conf_bytes, DSPARK_GPU_BATCH_CAPACITY * block * 4);
        assert_eq!(token_bytes, 192);
        assert_eq!(conf_bytes, 160);
        assert!(DSPARK_GPU_BATCH_CAPACITY >= DSPARK_BATCH_FAST_MAX_REQS);

        for b_n in 1..=DSPARK_GPU_BATCH_CAPACITY {
            for req in 0..b_n {
                let anchor_slot = dspark_batch_token_slot(req, block, 0);
                let last_draft_slot = dspark_batch_token_slot(req, block, block);
                assert_eq!(anchor_slot, req * (block + 1));
                assert_eq!(last_draft_slot, anchor_slot + block);
                assert!((anchor_slot + 1) * 4 <= token_bytes);
                assert!((last_draft_slot + 1) * 4 <= token_bytes);
                let last_conf_slot = dspark_batch_conf_slot(req, block, block - 1);
                assert!((last_conf_slot + 1) * 4 <= conf_bytes);
            }
        }
        // Tiny blocks keep the original 64-byte minimum scratch allocation.
        assert_eq!(dspark_gpu_draft_buffer_bytes(1), (64, 64));
    }

    #[test]
    fn dspark_batch_layout_offsets_are_disjoint_and_bounded() {
        let block = 5usize;
        for b_n in 1..=DSPARK_GPU_BATCH_CAPACITY {
            let mut token_slots = Vec::new();
            let mut conf_slots = Vec::new();
            for req in 0..b_n {
                for slot in 0..=block {
                    token_slots.push(dspark_batch_token_slot(req, block, slot));
                }
                for pos in 0..block {
                    conf_slots.push(dspark_batch_conf_slot(req, block, pos));
                }
            }
            token_slots.sort_unstable();
            conf_slots.sort_unstable();
            assert!(token_slots.windows(2).all(|w| w[0] < w[1]));
            assert!(conf_slots.windows(2).all(|w| w[0] < w[1]));
        }

        let d = 4096usize;
        for b_n in 2..=DSPARK_BATCH_FAST_MAX_REQS {
            let layer_rows = dspark_batch_layer_rows(b_n, block);
            assert_eq!(layer_rows, b_n * block);
            let mut hidden_ranges = Vec::new();
            for req in 0..b_n {
                let row_start = dspark_batch_row_start(req, block);
                let start = row_start * d * 2;
                let end = start + block * d * 2;
                hidden_ranges.push((start, end));
            }
            for pair in hidden_ranges.windows(2) {
                assert_eq!(pair[0].1, pair[1].0);
            }
            assert_eq!(hidden_ranges.last().unwrap().1, layer_rows * d * 2);
            // Each request owns a full `block + 1` token stride and `block`
            // confidence stride, so adjacent requests never collide.
            for req in 0..b_n - 1 {
                let last_draft = dspark_batch_token_slot(req, block, block);
                let next_anchor = dspark_batch_token_slot(req + 1, block, 0);
                assert!(last_draft < next_anchor);
                let last_conf = dspark_batch_conf_slot(req, block, block - 1);
                let next_conf = dspark_batch_conf_slot(req + 1, block, 0);
                assert!(last_conf < next_conf);
            }
        }
    }

    #[test]
    fn dspark_confidence_early_stop_keeps_first_draft() {
        assert!(!stop_after_draft(0, 0.0));
        assert!(!stop_after_draft(0, 0.05));
        assert!(!stop_after_draft(1, 0.15));
        assert!(stop_after_draft(1, 0.1499));
        assert!(stop_after_draft(2, 0.05));
        assert!(!stop_after_draft(4, 0.9));
    }

    #[test]
    fn dspark_gpu_sparse_q_scratch_covers_eight_batched_requests() {
        let block = 5usize;
        let (q_ids_bytes, q_probs_bytes, q_len_bytes, uniform_bytes) =
            dspark_gpu_sparse_q_buffer_bytes(block);
        assert_eq!(
            q_ids_bytes,
            DSPARK_GPU_BATCH_CAPACITY * block * DSPARK_SPARSE_Q_K * 4
        );
        assert_eq!(q_probs_bytes, q_ids_bytes);
        assert_eq!(q_len_bytes, DSPARK_GPU_BATCH_CAPACITY * block * 4);
        assert_eq!(uniform_bytes, q_len_bytes);
        assert_eq!(q_ids_bytes, 81_920);
        assert_eq!(q_len_bytes, 160);
        assert!(DSPARK_GPU_BATCH_CAPACITY >= DSPARK_BATCH_FAST_MAX_REQS);

        // Tiny blocks keep the original 64-byte minimum scratch allocation.
        assert_eq!(
            dspark_gpu_sparse_q_buffer_bytes(1),
            (16_384, 16_384, 64, 64)
        );
        assert_eq!(dspark_gpu_sparse_q_buffer_bytes(0), (64, 64, 64, 64));
    }

    #[test]
    fn dspark_batch_q_row_slots_are_disjoint_and_bounded() {
        let block = 5usize;
        let (q_ids_bytes, q_probs_bytes, q_len_bytes, uniform_bytes) =
            dspark_gpu_sparse_q_buffer_bytes(block);
        assert_eq!(dspark_batch_q_row(0, block, 0), 0);
        assert_eq!(dspark_batch_q_row(3, block, 4), 19);
        for b_n in 1..=DSPARK_GPU_BATCH_CAPACITY {
            let mut rows = Vec::new();
            for req in 0..b_n {
                for pos in 0..block {
                    let row = dspark_batch_q_row(req, block, pos);
                    assert_eq!(row, req * block + pos);
                    assert_eq!(row, dspark_batch_conf_slot(req, block, pos));
                    assert!((row + 1) * 4 <= q_len_bytes);
                    assert!((row + 1) * 4 <= uniform_bytes);
                    assert!((row + 1) * DSPARK_SPARSE_Q_K * 4 <= q_ids_bytes);
                    assert!((row + 1) * DSPARK_SPARSE_Q_K * 4 <= q_probs_bytes);
                    rows.push(row);
                }
            }
            rows.sort_unstable();
            assert!(rows.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn stochastic_draft_readback_decodes_sparse_support() {
        let k = DSPARK_SPARSE_Q_K;
        let steps = 3usize;
        let tokens = [4242u32, 111, 222, 333];
        let confs = [0.9f32, 0.8f32, 0.7f32];
        let q_len = [2u32, 3u32, 1u32];
        let mut q_ids = vec![0u32; steps * k];
        q_ids[0] = 10;
        q_ids[1] = 11;
        q_ids[k] = 20;
        q_ids[k + 1] = 21;
        q_ids[k + 2] = 22;
        q_ids[2 * k] = 30;
        let mut q_probs = vec![0.0f32; steps * k];
        q_probs[0] = 0.6;
        q_probs[1] = 0.4;
        q_probs[k] = 0.5;
        q_probs[k + 1] = 0.3;
        q_probs[k + 2] = 0.2;
        q_probs[2 * k] = 1.0;

        let result = decode_stochastic_draft_result(
            steps,
            0,
            0,
            0,
            &encode_u32_bytes(&tokens),
            &encode_f32_bytes(&confs),
            &encode_u32_bytes(&q_ids),
            &encode_f32_bytes(&q_probs),
            &encode_u32_bytes(&q_len),
        );
        assert_eq!(result.tokens, vec![111, 222, 333]);
        assert_eq!(result.confidences, vec![0.9, 0.8, 0.7]);
        assert_eq!(
            result.q_ids,
            vec![vec![10, 11], vec![20, 21, 22], vec![30]]
        );
        assert_eq!(
            result.q_probs,
            vec![
                vec![0.6f32 as f64, 0.4f32 as f64],
                vec![0.5f32 as f64, 0.3f32 as f64, 0.2f32 as f64],
                vec![1.0f64],
            ]
        );
    }

    #[test]
    fn stochastic_draft_readback_applies_early_stop_and_zero_q_fallback() {
        let k = DSPARK_SPARSE_Q_K;
        let steps = 3usize;
        let tokens = [999u32, 7, 8, 9];
        // Position 0 is always retained even with zero confidence; position 1
        // below DRAFT_EARLY_STOP_CONFIDENCE truncates after being recorded.
        let confs = [0.0f32, 0.10f32, 0.99f32];
        let q_len = [0u32, 2u32, 1u32];
        let mut q_ids = vec![0xdead_beefu32; steps * k];
        let mut q_probs = vec![9.0f32; steps * k];
        q_ids[k] = 40;
        q_ids[k + 1] = 41;
        q_probs[k] = 0.75;
        q_probs[k + 1] = 0.25;

        let result = decode_stochastic_draft_result(
            steps,
            0,
            0,
            0,
            &encode_u32_bytes(&tokens),
            &encode_f32_bytes(&confs),
            &encode_u32_bytes(&q_ids),
            &encode_f32_bytes(&q_probs),
            &encode_u32_bytes(&q_len),
        );
        assert_eq!(result.tokens, vec![7, 8]);
        assert_eq!(result.confidences, vec![0.0, 0.10]);
        assert_eq!(result.q_ids, vec![vec![7], vec![40, 41]]);
        assert_eq!(
            result.q_probs,
            vec![vec![1.0], vec![0.75f32 as f64, 0.25f32 as f64]]
        );
    }

    #[test]
    fn stochastic_draft_readback_uses_batch_offsets_and_clamps_q_len() {
        let k = DSPARK_SPARSE_Q_K;
        let block = 2usize;
        let b_n = 2usize;
        let steps = 2usize;
        let mut tokens = vec![0u32; b_n * (block + 1)];
        tokens[dspark_batch_token_slot(0, block, 1)] = 10;
        tokens[dspark_batch_token_slot(0, block, 2)] = 11;
        tokens[dspark_batch_token_slot(1, block, 1)] = 20;
        tokens[dspark_batch_token_slot(1, block, 2)] = 21;
        let mut confs = vec![0.0f32; b_n * block];
        confs[dspark_batch_conf_slot(0, block, 0)] = 0.5;
        confs[dspark_batch_conf_slot(0, block, 1)] = 0.6;
        confs[dspark_batch_conf_slot(1, block, 0)] = 0.7;
        confs[dspark_batch_conf_slot(1, block, 1)] = 0.8;
        let mut q_len = vec![0u32; b_n * block];
        q_len[dspark_batch_q_row(0, block, 0)] = 1;
        q_len[dspark_batch_q_row(0, block, 1)] = 1;
        let clamped_row = dspark_batch_q_row(1, block, 0);
        q_len[clamped_row] = (k + 5) as u32;
        q_len[dspark_batch_q_row(1, block, 1)] = 1;
        let mut q_ids = vec![0u32; b_n * block * k];
        let mut q_probs = vec![0.0f32; b_n * block * k];
        for i in 0..k {
            q_ids[clamped_row * k + i] = 1000 + i as u32;
            q_probs[clamped_row * k + i] = 0.125;
        }
        let last_row = dspark_batch_q_row(1, block, 1);
        q_ids[last_row * k] = 77;
        q_probs[last_row * k] = 1.0;

        let result = decode_stochastic_draft_result(
            steps,
            dspark_batch_token_slot(1, block, 0),
            dspark_batch_conf_slot(1, block, 0),
            dspark_batch_q_row(1, block, 0),
            &encode_u32_bytes(&tokens),
            &encode_f32_bytes(&confs),
            &encode_u32_bytes(&q_ids),
            &encode_f32_bytes(&q_probs),
            &encode_u32_bytes(&q_len),
        );
        assert_eq!(result.tokens, vec![20, 21]);
        assert_eq!(result.confidences, vec![0.7, 0.8]);
        assert_eq!(result.q_ids[0].len(), k);
        assert_eq!(result.q_ids[0][0], 1000);
        assert_eq!(result.q_ids[0][k - 1], 1000 + k as u32 - 1);
        assert!(
            result.q_probs[0]
                .iter()
                .all(|&p| p == 0.125f32 as f64)
        );
        assert_eq!(result.q_ids[1], vec![77]);
        assert_eq!(result.q_probs[1], vec![1.0f64]);
    }

    #[cfg(target_os = "macos")]
    mod gpu {
        use super::super::greedy_argmax;
        use crate::deepseek_v41::MlaDsaKernels;
        use bf_metal::{CommandQueue, Device};

        fn encode_f32(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }

        fn run_argmax(
            device: &Device,
            queue: &CommandQueue,
            kernels: &MlaDsaKernels,
            base: &[f32],
            base_offset_floats: usize,
            bias: &[f32],
            out_slot: u32,
        ) -> u32 {
            let vocab = bias.len();
            assert_eq!(base.len() - base_offset_floats, vocab);
            let base_buf = device.new_buffer_with_bytes(&encode_f32(base)).unwrap();
            let bias_buf = device.new_buffer_with_bytes(&encode_f32(bias)).unwrap();
            let out_buf = device.new_buffer(64).unwrap();
            let cb = queue.new_command_buffer().unwrap();
            {
                let mut enc = cb.new_compute_encoder().unwrap();
                kernels.dspark_add_argmax_f32(
                    &mut enc,
                    &base_buf,
                    base_offset_floats * 4,
                    &bias_buf,
                    &out_buf,
                    out_slot,
                    vocab as u32,
                );
                enc.end();
            }
            cb.commit();
            cb.wait_until_completed().unwrap();
            let off = out_slot as usize * 4;
            let bytes = out_buf.as_bytes();
            u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ])
        }

        #[test]
        fn dspark_add_argmax_f32_matches_cpu_greedy() {
            let device = Device::system_default().expect("Metal device");
            let queue = device.new_command_queue().expect("command queue");
            let kernels = MlaDsaKernels::new(&device).expect("mla_dsa pipelines");

            // Ties resolve to the lowest token index.
            let base = [0.0, 1.0, 1.0, 1.0, -3.0];
            let bias = [0.0; 5];
            assert_eq!(run_argmax(&device, &queue, &kernels, &base, 0, &bias, 0), 1);

            // Negative logits and additive bias.
            let base = [-9.0, -2.0, -2.0, -5.0, -1.0];
            let bias = [0.0, 0.0, 0.0, 0.0, -1.0];
            let expected = greedy_argmax(
                &base
                    .iter()
                    .zip(bias.iter())
                    .map(|(a, b)| a + b)
                    .collect::<Vec<_>>(),
            );
            assert_eq!(expected, 1);
            assert_eq!(
                run_argmax(&device, &queue, &kernels, &base, 0, &bias, 0),
                expected
            );

            // NaNs map to -INFINITY; an all-NaN row selects index 0.
            let base = [f32::NAN, -4.0, 2.5, f32::NAN, 2.5];
            let bias = [0.0; 5];
            assert_eq!(run_argmax(&device, &queue, &kernels, &base, 0, &bias, 0), 2);
            let base = [f32::NAN, f32::NAN, f32::NAN];
            let bias = [0.0; 3];
            assert_eq!(run_argmax(&device, &queue, &kernels, &base, 0, &bias, 0), 0);

            // Non-zero base byte offset and non-zero output slot.
            let mut padded = vec![999.0, 999.0];
            padded.extend_from_slice(&[-1.0, 4.0, 3.0, 4.0]);
            let bias = [0.0; 4];
            assert_eq!(
                run_argmax(&device, &queue, &kernels, &padded, 2, &bias, 2),
                1
            );

            // Full DeepSeek-V4.1 vocabulary (129,280) with deterministic noise,
            // NaNs, and a tie at the top.
            let vocab = 129_280usize;
            let mut base = vec![0.0f32; vocab];
            let mut bias = vec![0.0f32; vocab];
            let mut x = 0x1234_5678u32;
            for i in 0..vocab {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = (x >> 8) as f32 / (1u32 << 24) as f32;
                base[i] = u * 4.0 - 2.0;
                bias[i] = -0.5;
            }
            base[1_000] = f32::NAN;
            bias[1_000] = 10.0;
            base[77_777] = 3.0;
            bias[77_777] = 2.0;
            base[100_000] = 4.5;
            bias[100_000] = 0.5;
            base[110_000] = 4.5;
            bias[110_000] = 0.5;
            let adjusted: Vec<f32> = base
                .iter()
                .zip(bias.iter())
                .map(|(a, b)| a + b)
                .collect();
            let expected = greedy_argmax(&adjusted);
            assert_eq!(expected, 77_777);
            assert_eq!(
                run_argmax(&device, &queue, &kernels, &base, 0, &bias, 0),
                expected
            );
        }
    }

    #[test]
    fn single_stream_draft_result_converts_from_stochastic() {
        let stoch = super::StochasticDraftResult {
            tokens: vec![42, 99],
            q_ids: vec![vec![42, 7], vec![99]],
            q_probs: vec![vec![0.8, 0.2], vec![1.0]],
            confidences: vec![0.91, 0.77],
        };
        let single: super::SingleStreamDraftResult = stoch.clone().into();
        assert_eq!(single.tokens, stoch.tokens);
        assert_eq!(single.confidences, stoch.confidences);
        assert_eq!(single.q_ids, stoch.q_ids);
        assert_eq!(single.q_probs, stoch.q_probs);

        let default_res = super::SingleStreamDraftResult::default();
        assert!(default_res.tokens.is_empty());
        assert!(default_res.confidences.is_empty());
        assert!(default_res.q_ids.is_empty());
        assert!(default_res.q_probs.is_empty());
    }

    #[test]
    fn dspark_fused_markov_env_kill_switch() {
        use super::parse_dspark_fused_markov_env;
        assert!(!parse_dspark_fused_markov_env(None));
        assert!(!parse_dspark_fused_markov_env(Some("")));
        assert!(parse_dspark_fused_markov_env(Some("1")));
        assert!(parse_dspark_fused_markov_env(Some("true")));
        assert!(parse_dspark_fused_markov_env(Some("on")));
        assert!(!parse_dspark_fused_markov_env(Some("0")));
        assert!(!parse_dspark_fused_markov_env(Some(" 0 ")));
        assert!(!parse_dspark_fused_markov_env(Some("false")));
        assert!(!parse_dspark_fused_markov_env(Some("FALSE")));
        assert!(!parse_dspark_fused_markov_env(Some("no")));
        assert!(!parse_dspark_fused_markov_env(Some("off")));
    }

    #[test]
    fn dspark_fused_markov_layout_and_buffer_invariants() {
        use super::{
            DSPARK_FUSED_FALLBACK_STAGE, DSPARK_FUSED_HIST_BINS, DSPARK_FUSED_MAX_TGS,
            DSPARK_FUSED_PREFERRED_TGS, DSPARK_FUSED_TILE_MAX_ROWS, DSPARK_FUSED_TOP_CAP,
            dspark_fused_markov_k_tile, dspark_fused_markov_needs_fallback,
            dspark_fused_markov_num_tgs, dspark_fused_markov_tile_size,
            dspark_fused_sampling_buffer_bytes,
        };

        // DeepSeek-V4.1 exact geometry: 160 TGs (2.0 waves on 80 GPU cores) x 808 rows.
        let v41 = 129_280usize;
        let num_tgs = dspark_fused_markov_num_tgs(v41);
        let tile_size = dspark_fused_markov_tile_size(v41, num_tgs);
        assert_eq!(num_tgs, DSPARK_FUSED_PREFERRED_TGS);
        assert_eq!(num_tgs, 160);
        assert_eq!(tile_size, 808);
        assert_eq!(num_tgs * tile_size, v41);
        assert!(tile_size <= DSPARK_FUSED_TILE_MAX_ROWS);

        for vocab in [1usize, 37, 64, 65, 1000, 1025, 20_480, 129_280, 200_000, 262_144] {
            let g = dspark_fused_markov_num_tgs(vocab);
            let ts = dspark_fused_markov_tile_size(vocab, g);
            assert!(g >= 1 && g <= DSPARK_FUSED_MAX_TGS, "vocab={vocab}, g={g}");
            assert!(
                ts >= 1 && ts <= DSPARK_FUSED_TILE_MAX_ROWS,
                "vocab={vocab}, ts={ts}"
            );
            assert!(g * ts >= vocab, "vocab={vocab}, g*ts={}", g * ts);
            for top_k in [0u32, 1, 16, 64, 65, 512] {
                let kt = dspark_fused_markov_k_tile(top_k, vocab);
                assert!(kt >= 1 && kt as usize <= DSPARK_FUSED_TOP_CAP);
                // Pass 2 caches up to 16 candidates/thread across 1024 threads.
                assert!(g * kt as usize <= 16 * 1024);
            }
        }
        assert_eq!(dspark_fused_markov_num_tgs(0), 0);
        assert_eq!(dspark_fused_markov_tile_size(0, 1), 0);

        assert_eq!(dspark_fused_markov_k_tile(0, 37), 37);
        assert_eq!(dspark_fused_markov_k_tile(0, v41), 64);
        assert_eq!(dspark_fused_markov_k_tile(32, v41), 32);
        assert_eq!(dspark_fused_markov_k_tile(64, v41), 64);
        assert_eq!(dspark_fused_markov_k_tile(65, v41), 64);
        assert_eq!(dspark_fused_markov_k_tile(v41 as u32, v41), 64);

        // Fallback omitted strictly when top-64 provably holds exact support.
        assert!(!dspark_fused_markov_needs_fallback(0, 64));
        assert!(!dspark_fused_markov_needs_fallback(512, 64));
        assert!(!dspark_fused_markov_needs_fallback(1, v41));
        assert!(!dspark_fused_markov_needs_fallback(64, v41));
        assert!(dspark_fused_markov_needs_fallback(0, v41));
        assert!(dspark_fused_markov_needs_fallback(65, v41));
        assert!(dspark_fused_markov_needs_fallback(512, v41));
        assert!(dspark_fused_markov_needs_fallback(v41 as u32, v41));

        let sz = dspark_fused_sampling_buffer_bytes();
        assert_eq!(sz.tile_max, DSPARK_FUSED_MAX_TGS * 4);
        assert_eq!(sz.tile_sum, DSPARK_FUSED_MAX_TGS * 4);
        assert_eq!(
            sz.tile_cand_val,
            DSPARK_FUSED_MAX_TGS * DSPARK_FUSED_TOP_CAP * 4
        );
        assert_eq!(sz.tile_cand_id, sz.tile_cand_val);
        assert_eq!(sz.fb_meta, 16);
        assert_eq!(sz.indirect_stage1, 16);
        assert_eq!(sz.indirect_finalize, 16);
        assert_eq!(sz.fb_hist, DSPARK_FUSED_HIST_BINS * 4);
        assert_eq!(sz.fb_fast_count, 16);
        assert_eq!(sz.fb_cand_val, DSPARK_FUSED_FALLBACK_STAGE * 4);
        assert_eq!(sz.fb_cand_id, DSPARK_FUSED_FALLBACK_STAGE * 4);
    }

    #[test]
    fn dspark_fused_markov_eligibility_guards() {
        use super::dspark_fused_markov_eligible;
        assert!(dspark_fused_markov_eligible(129_280, 256, 0.6));
        assert!(dspark_fused_markov_eligible(129_280, 512, 1.0));
        assert!(dspark_fused_markov_eligible(262_144, 1, 0.01));
        assert!(!dspark_fused_markov_eligible(0, 256, 1.0));
        assert!(!dspark_fused_markov_eligible(262_145, 256, 1.0));
        assert!(!dspark_fused_markov_eligible(129_280, 0, 1.0));
        assert!(!dspark_fused_markov_eligible(129_280, 513, 1.0));
        assert!(!dspark_fused_markov_eligible(129_280, 256, 0.0));
        assert!(!dspark_fused_markov_eligible(129_280, 256, -0.5));
        assert!(!dspark_fused_markov_eligible(129_280, 256, f32::NAN));
        assert!(!dspark_fused_markov_eligible(129_280, 256, f32::INFINITY));
        assert!(!dspark_fused_markov_eligible(129_280, 256, 1e-40));
    }

    #[test]
    fn dspark_fused_markov_two_pass_cpu_parity_and_fallback() {
        use super::{
            DSPARK_FUSED_TOP_CAP, dspark_fused_markov_k_tile, dspark_fused_markov_num_tgs,
            dspark_fused_markov_tile_size,
        };

        fn scale_logit(raw: f32, inv_temp: f32) -> f32 {
            if !raw.is_finite() {
                return f32::NEG_INFINITY;
            }
            let s = raw * inv_temp;
            if s.is_finite() { s } else { f32::NEG_INFINITY }
        }

        // Returns (fast_ok, sorted_ids, sorted_probs) mimicking Pass 1 + Pass 2.
        fn simulate_two_pass(
            logits: &[f32],
            temperature: f32,
            top_k: u32,
            top_p: f32,
            min_p: f32,
        ) -> (bool, Vec<u32>, Vec<f32>) {
            let vocab = logits.len();
            let inv_temp = 1.0f32 / temperature;
            let num_tgs = dspark_fused_markov_num_tgs(vocab).max(1);
            let tile_size = dspark_fused_markov_tile_size(vocab, num_tgs);
            let k_tile = dspark_fused_markov_k_tile(top_k, vocab) as usize;

            let mut tile_max = vec![f32::NEG_INFINITY; num_tgs];
            let mut tile_sum = vec![0.0f32; num_tgs];
            let mut cands: Vec<(f32, u32)> = Vec::new();
            for tg in 0..num_tgs {
                let start = tg * tile_size;
                let end = (start + tile_size).min(vocab);
                if start >= end {
                    continue;
                }
                let mut pairs: Vec<(f32, u32)> = (start..end)
                    .map(|v| (scale_logit(logits[v], inv_temp), v as u32))
                    .collect();
                let tm = pairs
                    .iter()
                    .map(|p| p.0)
                    .fold(f32::NEG_INFINITY, f32::max);
                tile_max[tg] = tm;
                if tm.is_finite() {
                    tile_sum[tg] = pairs
                        .iter()
                        .filter(|p| p.0 > f32::NEG_INFINITY)
                        .map(|p| (p.0 - tm).exp())
                        .sum();
                }
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                cands.extend(pairs.into_iter().take(k_tile));
            }
            let global_max = tile_max
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            if !global_max.is_finite() {
                return (true, vec![0], vec![1.0]);
            }
            let gsum: f32 = tile_max
                .iter()
                .zip(tile_sum.iter())
                .filter(|(tm, ts)| **ts > 0.0 && tm.is_finite())
                .map(|(tm, ts)| *ts * (*tm - global_max).exp())
                .sum();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            cands.truncate(k_tile.min(vocab));

            let mut probs: Vec<f32> = (0..DSPARK_FUSED_TOP_CAP)
                .map(|j| {
                    cands
                        .get(j)
                        .filter(|p| p.0 > f32::NEG_INFINITY)
                        .map(|p| (p.0 - global_max).exp())
                        .unwrap_or(0.0)
                })
                .collect();
            let topk_denom = top_k > 0 && (top_k as usize) < vocab && top_k <= 512;
            let denom_exact =
                top_k == 0 || (top_k as usize) >= vocab || (top_k as usize) <= DSPARK_FUSED_TOP_CAP;
            let denom = if topk_denom && (top_k as usize) <= DSPARK_FUSED_TOP_CAP {
                probs[..top_k as usize].iter().sum()
            } else {
                gsum
            };
            let denom_ok = denom_exact && denom > 0.0 && denom.is_finite();
            for p in &mut probs {
                *p = if denom_ok { *p / denom } else { 0.0 };
            }
            let raw_p0 = probs[0];
            let raw_p_last = probs[DSPARK_FUSED_TOP_CAP - 1];
            if top_k > 0 {
                for (j, p) in probs.iter_mut().enumerate() {
                    if j >= top_k as usize {
                        *p = 0.0;
                    }
                }
            }
            let mut cum_after_topp = 0.0f32;
            if top_p < 1.0 {
                let mut cum = 0.0f32;
                for (j, p) in probs.iter_mut().enumerate() {
                    if j > 0 && cum >= top_p {
                        *p = 0.0;
                    }
                    cum += *p;
                }
                cum_after_topp = cum;
            }
            if min_p > 0.0 && min_p.is_finite() {
                let cutoff = probs[0] * min_p;
                for p in &mut probs {
                    if *p < cutoff {
                        *p = 0.0;
                    }
                }
            }
            let cond_vocab = vocab <= DSPARK_FUSED_TOP_CAP;
            let cond_topk = top_k > 0 && (top_k as usize) <= DSPARK_FUSED_TOP_CAP;
            let cond_topp = denom_exact
                && top_p < 1.0
                && ((top_p <= 0.0 && raw_p0 > 0.0) || cum_after_topp >= top_p + 1e-5);
            let cond_minp = denom_exact
                && min_p > 0.0
                && min_p.is_finite()
                && raw_p_last < min_p * raw_p0 * (1.0 - 1e-5);
            let fast_ok = cond_vocab || cond_topk || (!denom_ok && denom_exact) || cond_topp || cond_minp;
            if !fast_ok {
                return (false, Vec::new(), Vec::new());
            }
            let sum: f32 = probs.iter().sum();
            let kept = probs.iter().rposition(|&p| p > 0.0).map(|i| i + 1).unwrap_or(0);
            if !(sum > 0.0) || !sum.is_finite() || kept == 0 {
                return (true, vec![cands[0].1], vec![1.0]);
            }
            let ids = cands[..kept].iter().map(|p| p.1).collect();
            let norm = probs[..kept].iter().map(|&p| p / sum).collect();
            (true, ids, norm)
        }

        // Full-vocab single-pass reference matching `sample_topk_nucleus_finalize_f32`.
        fn reference_full_vocab(
            logits: &[f32],
            temperature: f32,
            top_k: u32,
            top_p: f32,
            min_p: f32,
        ) -> (Vec<u32>, Vec<f32>) {
            let vocab = logits.len();
            let inv_temp = 1.0f32 / temperature;
            let mut pairs: Vec<(f32, u32)> = logits
                .iter()
                .enumerate()
                .map(|(v, &r)| (scale_logit(r, inv_temp), v as u32))
                .collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let gmax = pairs[0].0;
            if !gmax.is_finite() {
                return (vec![0], vec![1.0]);
            }
            let gsum: f32 = pairs
                .iter()
                .filter(|p| p.0 > f32::NEG_INFINITY)
                .map(|p| (p.0 - gmax).exp())
                .sum();
            let keep = vocab.min(512);
            let mut probs: Vec<f32> = pairs[..keep]
                .iter()
                .map(|p| if p.0 > f32::NEG_INFINITY { (p.0 - gmax).exp() } else { 0.0 })
                .collect();
            let denom = if top_k > 0 && (top_k as usize) < vocab && top_k <= 512 {
                probs[..top_k as usize].iter().sum()
            } else {
                gsum
            };
            for p in &mut probs {
                *p /= denom;
            }
            if top_k > 0 {
                for (j, p) in probs.iter_mut().enumerate() {
                    if j >= top_k as usize {
                        *p = 0.0;
                    }
                }
            }
            if top_p < 1.0 {
                let mut cum = 0.0f32;
                for (j, p) in probs.iter_mut().enumerate() {
                    if j > 0 && cum >= top_p {
                        *p = 0.0;
                    }
                    cum += *p;
                }
            }
            if min_p > 0.0 && min_p.is_finite() {
                let cutoff = probs[0] * min_p;
                for p in &mut probs {
                    if *p < cutoff {
                        *p = 0.0;
                    }
                }
            }
            let sum: f32 = probs.iter().sum();
            let kept = probs.iter().rposition(|&p| p > 0.0).map(|i| i + 1).unwrap();
            (
                pairs[..kept].iter().map(|p| p.1).collect(),
                probs[..kept].iter().map(|&p| p / sum).collect(),
            )
        }

        // Peaked logits with ties across tiles and a NaN entry.
        let mut peaked = vec![-12.0f32; 25_000];
        peaked[10] = 8.0;
        peaked[5_000] = 8.0;
        peaked[12_345] = f32::NAN;
        peaked[20_000] = 7.0;
        for i in 0..40 {
            peaked[3_000 + i] = 4.0 - i as f32 * 0.1;
        }

        for &(top_k, top_p, min_p) in &[
            (10u32, 1.0f32, 0.0f32),
            (64, 0.95, 0.0),
            (0, 0.90, 0.0),
            (0, 1.0, 0.05),
        ] {
            let (fast_ok, ids, probs) = simulate_two_pass(&peaked, 0.8, top_k, top_p, min_p);
            assert!(fast_ok, "expected fast path for top_k={top_k} top_p={top_p} min_p={min_p}");
            let (ref_ids, ref_probs) = reference_full_vocab(&peaked, 0.8, top_k, top_p, min_p);
            assert_eq!(ids, ref_ids);
            assert_eq!(ids[0], 10, "ties must resolve to the lowest token id");
            let max_diff = probs
                .iter()
                .zip(ref_probs.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-6, "max_diff={max_diff}");
        }

        // Wide flat distribution (100 equal tokens) triggers exact top-512 fallback.
        let mut flat = vec![-20.0f32; 25_000];
        for i in 0..100 {
            flat[i * 100] = 5.0;
        }
        assert!(!simulate_two_pass(&flat, 1.0, 0, 0.99, 0.0).0);
        assert!(!simulate_two_pass(&flat, 1.0, 128, 1.0, 0.0).0);
        // With top_k = 64, exact lowest-ID tie-breaking stays on the fast path.
        let (fast_ok, ids, probs) = simulate_two_pass(&flat, 1.0, 64, 1.0, 0.0);
        assert!(fast_ok);
        let (ref_ids, ref_probs) = reference_full_vocab(&flat, 1.0, 64, 1.0, 0.0);
        assert_eq!(ids, ref_ids);
        assert_eq!(probs.len(), 64);
        assert!(probs.iter().zip(ref_probs.iter()).all(|(a, b)| (a - b).abs() < 1e-6));

        // All-NaN row deterministically returns token 0 with probability 1.
        let all_nan = vec![f32::NAN; 512];
        let (fast_ok, ids, probs) = simulate_two_pass(&all_nan, 1.0, 0, 0.95, 0.0);
        assert!(fast_ok);
        assert_eq!(ids, vec![0]);
        assert_eq!(probs, vec![1.0]);
    }

    #[test]
    fn dspark_sampling_metal_source_exports_kernels_and_constants() {
        use super::{
            DSPARK_FUSED_MAX_TGS, DSPARK_FUSED_TILE_MAX_ROWS, DSPARK_FUSED_TOP_CAP,
            DSPARK_SAMPLING_METAL_SRC,
        };
        let src = DSPARK_SAMPLING_METAL_SRC;
        // All existing kernel entry points remain intact for `kernels.rs`.
        for legacy in [
            "kernel void markov_head_add_f32(",
            "kernel void markov_head_add_stage1_max_f32(",
            "kernel void sample_topk_nucleus_f32(",
            "kernel void extract_target_topk_nucleus_f32(",
            "kernel void v41_sampling_stage1_max_f32(",
            "kernel void v41_sampling_stage2_sum_hist_f32(",
            "kernel void v41_sampling_resolve_f32(",
            "kernel void v41_sampling_slow_fallback_f32(",
            "kernel void sample_topk_nucleus_finalize_f32(",
            "kernel void extract_target_topk_nucleus_finalize_f32(",
            "kernel void v41_softmax_row_norm_f32(",
            "kernel void v41_softmax_sample_residual_f32(",
        ] {
            assert!(src.contains(legacy), "missing legacy kernel: {legacy}");
        }
        // All new fused DSpark kernels exist.
        for fused in [
            "kernel void dspark_hc_pre_mix_and_norm_bf16(",
            "kernel void dspark_markov_tile_topk64_f32(",
            "kernel void dspark_markov_merge_sample_topk64_f32(",
            "kernel void dspark_markov_fallback_stage1_f32(",
            "kernel void dspark_markov_fallback_finalize_f32(",
        ] {
            assert!(src.contains(fused), "missing fused kernel: {fused}");
        }
        // Constants stay locked between Rust host layout and MSL.
        assert!(src.contains(&format!(
            "constant constexpr uint V41_DSPARK_TOP_CAP = {DSPARK_FUSED_TOP_CAP}u;"
        )));
        assert!(src.contains(&format!(
            "constant constexpr uint V41_DSPARK_TILE_MAX_ROWS = {DSPARK_FUSED_TILE_MAX_ROWS}u;"
        )));
        assert!(src.contains(&format!(
            "constant constexpr uint V41_DSPARK_MAX_TGS = {DSPARK_FUSED_MAX_TGS}u;"
        )));
    }
}
