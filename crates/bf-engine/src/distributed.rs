//! Distributed Rank 0 → Worker (`1..N`) control-plane RPC protocol and
//! lockstep worker execution loop for multi-node DeepSeek-V4.1 inference.
//!
//! # Architecture
//! - **Rank 0** runs the full [`crate::DeepSeekV41Runner`], [`crate::InferenceEngine`],
//!   HTTP server, scheduler, DSpark drafter, sampler, and prefix cache index.
//! - Before every state-mutating KV cache operation or collective-participating
//!   model forward pass, Rank 0 broadcasts a compact binary [`StepCommand`] over
//!   [`bf_rdma::CollectiveGroup::broadcast_vec`].
//! - **Ranks `1..N`** run [`run_distributed_worker_loop`], receiving each
//!   [`StepCommand`], maintaining mirrored per-sequence KV/Engram/verify state
//!   and mirrored prefix snapshots keyed by Rank 0's monotonic `seq_id` and
//!   `snapshot_id` (zero KV transfer across nodes), and participating in every
//!   collective inside `bf-models`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use bf_cache::ImageSpan;
use bf_metal::{Buffer, CommandQueue};
use bf_models::deepseek_v41::model::{
    PrefillCedMode, TreeVerifyInput, compute_engram_rows_for_chunk_with_image_mask,
    winning_path_is_contiguous_prefix,
};
use bf_models::deepseek_v41::{
    DSparkCache, DSparkDrafter, DSparkSamplingConfig, DeepSeekV41Model, DistributedContext,
    LayerKvCache, SingleStreamDraftResult, VisionImageInput,
};

use crate::prefix_kv::{DSparkCacheSnapshot, LayerKvSnapshot};
use crate::runner::{
    CapturedTreeDSparkHidden, DSparkVerifySnapshot, LayerVerifySnapshot, MAX_FUSED_VERIFY_ROWS,
    PendingDSparkContext, PendingDSparkRollbackDecision, append_dspark_context,
    dspark_main_hidden_cols, engram_history_tail_after_rollback, flush_pending_dspark_entry,
    pending_dspark_rollback_decision, rollback_layer_kv_caches, snapshot_dspark_cache,
    snapshot_layer_kv, splice_sliding_window_rollback,
};
use crate::{EngineError, Result};

// ---------------------------------------------------------------------------
// Wire tags & flags
// ---------------------------------------------------------------------------

const TAG_WARMUP_COMPUTE: u8 = 0;
const TAG_CREATE_SEQUENCE: u8 = 1;
const TAG_FREE_SEQUENCE: u8 = 2;
const TAG_ROLLBACK_SEQUENCE: u8 = 3;
const TAG_SAVE_PREFIX_SNAPSHOT: u8 = 4;
const TAG_RESTORE_PREFIX_SNAPSHOT: u8 = 5;
const TAG_EVICT_PREFIX_SNAPSHOTS: u8 = 6;
const TAG_CLEAR_PREFIX_SNAPSHOTS: u8 = 7;
const TAG_FORWARD_LINEAR: u8 = 8;
const TAG_FORWARD_TREE_VERIFY: u8 = 9;
const TAG_COMMIT_TREE_WINNING_PATH: u8 = 10;
const TAG_FORWARD_RAGGED_BATCH: u8 = 11;
const TAG_TOUCH_RESIDENCY: u8 = 12;
const TAG_RELEASE_PREFILL_STAGING: u8 = 13;
const TAG_SHUTDOWN: u8 = 14;
const TAG_PING: u8 = 15;
const TAG_DRAFT_PARALLEL: u8 = 16;

const FLAG_LAST_LOGIT_ONLY: u8 = 1 << 0;
const FLAG_CED_SHIFT: u8 = 1;
const FLAG_CED_MASK: u8 = 0b11 << FLAG_CED_SHIFT;
const FLAG_HAS_NEXT_TOKENS: u8 = 1 << 3;
const FLAG_HAS_IMAGES: u8 = 1 << 4;
const FLAG_CAPTURE_DSPARK: u8 = 1 << 5;

// ---------------------------------------------------------------------------
// StepCommand RPC types
// ---------------------------------------------------------------------------

/// One sequence entry in [`StepCommand::ForwardRaggedBatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaggedBatchItem {
    pub seq_id: u64,
    pub tokens: Vec<u32>,
    pub start_pos: usize,
    pub capture_dspark: bool,
}

/// Control-plane command broadcast from Rank 0 to Worker Ranks (`1..N`).
#[derive(Debug, Clone, PartialEq)]
pub enum StepCommand {
    /// Run a 1-token dummy forward pass to warm up Metal pipelines and residency.
    WarmupCompute,
    /// Allocate per-layer KV caches and Engram history for `seq_id`.
    CreateSequence {
        seq_id: u64,
        max_seq_len: usize,
    },
    /// Free KV caches and state for `seq_id`.
    FreeSequence {
        seq_id: u64,
    },
    /// Roll back `seq_id`'s KV caches, token history, and Engram history to `target_len`.
    RollbackSequence {
        seq_id: u64,
        target_len: usize,
    },
    /// Capture a local-shard prefix KV snapshot of `seq_id` under `snapshot_id`
    /// with zero cross-node KV transfer.
    SavePrefixSnapshot {
        seq_id: u64,
        snapshot_id: u64,
        tokens: Vec<u32>,
        image_spans: Vec<ImageSpan>,
        base_snapshot_id: Option<u64>,
        shared_prefix_tokens: usize,
    },
    /// Restore local-shard prefix KV snapshot `snapshot_id` into `seq_id`.
    RestorePrefixSnapshot {
        seq_id: u64,
        snapshot_id: u64,
        image_spans: Vec<ImageSpan>,
    },
    /// Evict cached prefix snapshots matching Rank 0's LRU evictions.
    EvictPrefixSnapshots {
        snapshot_ids: Vec<u64>,
    },
    /// Clear all cached prefix snapshots on workers.
    ClearPrefixSnapshots,
    /// Single-sequence linear / prefill / decode / CED / multimodal forward pass.
    ForwardLinear {
        seq_id: u64,
        tokens: Vec<u32>,
        start_pos: usize,
        last_logit_only: bool,
        capture_dspark: bool,
        ced_mode: PrefillCedMode,
        next_tokens: Option<Vec<u32>>,
        images: Vec<VisionImageInput>,
    },
    /// Non-mutating speculative tree verification forward pass.
    ForwardTreeVerify {
        seq_id: u64,
        tokens: Vec<u32>,
        parents: Vec<i32>,
        depths: Vec<u16>,
        tree_mask: Vec<u32>,
        start_pos: usize,
        capture_dspark: bool,
    },
    /// Commit the winning root-to-node path from the preceding tree verify.
    CommitTreeWinningPath {
        seq_id: u64,
        winning_path: Vec<usize>,
        winning_tokens: Vec<u32>,
        start_pos: usize,
    },
    /// Fused ragged batched forward across concurrent sequences (`1..=8`).
    ForwardRaggedBatch {
        items: Vec<RaggedBatchItem>,
    },
    /// Touch local GPU residency sets during idle keepalive.
    TouchResidency,
    /// Release transient prefill staging pools.
    ReleasePrefillStaging,
    /// Cleanly exit the distributed worker loop.
    Shutdown,
    /// Lightweight peer liveness probe acknowledged via `group.barrier()`.
    Ping {
        seq: u64,
    },
    /// Distributed parallel DSpark single-stream drafting: Rank 0 assigns one
    /// stream to Rank 1 while Rank 0 drafts its own stream concurrently, then
    /// Rank 1 returns its serialized [`SingleStreamDraftResult`] to Rank 0.
    DraftParallel {
        seq_id: u64,
        anchor_token: u32,
        draft_cap: usize,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        is_stochastic: bool,
        uniforms: Vec<f32>,
    },
}

// ---------------------------------------------------------------------------
// Compact little-endian binary codec
// ---------------------------------------------------------------------------

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    fn write_len(&mut self, len: usize) {
        let len_u32 = u32::try_from(len).expect("StepCommand slice length exceeds u32::MAX");
        self.write_u32(len_u32);
    }

    fn write_u32_slice(&mut self, slice: &[u32]) {
        self.write_len(slice.len());
        self.buf.reserve(slice.len() * 4);
        for &v in slice {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_u16_slice(&mut self, slice: &[u16]) {
        self.write_len(slice.len());
        self.buf.reserve(slice.len() * 2);
        for &v in slice {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_i32_slice(&mut self, slice: &[i32]) {
        self.write_len(slice.len());
        self.buf.reserve(slice.len() * 4);
        for &v in slice {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_u64_slice(&mut self, slice: &[u64]) {
        self.write_len(slice.len());
        self.buf.reserve(slice.len() * 8);
        for &v in slice {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_usize_slice(&mut self, slice: &[usize]) {
        self.write_len(slice.len());
        self.buf.reserve(slice.len() * 8);
        for &v in slice {
            self.buf.extend_from_slice(&(v as u64).to_le_bytes());
        }
    }

    fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_f32_slice(&mut self, slice: &[f32]) {
        self.write_len(slice.len());
        self.buf.reserve(slice.len() * 4);
        for &v in slice {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_f64_slice(&mut self, slice: &[f64]) {
        self.write_len(slice.len());
        self.buf.reserve(slice.len() * 8);
        for &v in slice {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_len(bytes.len());
        self.buf.extend_from_slice(bytes);
    }

    fn write_image_spans(&mut self, spans: &[ImageSpan]) {
        self.write_len(spans.len());
        self.buf.reserve(spans.len() * 24);
        for span in spans {
            self.write_usize(span.start_token);
            self.write_usize(span.end_token);
            self.write_u64(span.content_hash);
        }
    }

    fn write_vision_image(&mut self, img: &VisionImageInput) {
        self.write_u16_slice(&img.patches_bf16);
        self.write_usize(img.grid_h);
        self.write_usize(img.grid_w);
        self.write_usize(img.span_start);
        self.write_bytes(&img.types);
        self.write_u64(img.content_hash);
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            EngineError::Backend("StepCommand decode offset overflow".to_string())
        })?;
        if end > self.bytes.len() {
            return Err(EngineError::Backend(format!(
                "StepCommand truncated: need {n} bytes at offset {}, total {}",
                self.pos,
                self.bytes.len()
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_usize(&mut self) -> Result<usize> {
        let raw = self.read_u64()?;
        usize::try_from(raw).map_err(|_| {
            EngineError::Backend(format!("StepCommand usize overflow: {raw}"))
        })
    }

    fn read_len(&mut self) -> Result<usize> {
        Ok(self.read_u32()? as usize)
    }

    fn read_u32_vec(&mut self) -> Result<Vec<u32>> {
        let len = self.read_len()?;
        let raw = self.take(len.checked_mul(4).ok_or_else(|| {
            EngineError::Backend("StepCommand u32 vec byte length overflow".to_string())
        })?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_u16_vec(&mut self) -> Result<Vec<u16>> {
        let len = self.read_len()?;
        let raw = self.take(len.checked_mul(2).ok_or_else(|| {
            EngineError::Backend("StepCommand u16 vec byte length overflow".to_string())
        })?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(out)
    }

    fn read_i32_vec(&mut self) -> Result<Vec<i32>> {
        let len = self.read_len()?;
        let raw = self.take(len.checked_mul(4).ok_or_else(|| {
            EngineError::Backend("StepCommand i32 vec byte length overflow".to_string())
        })?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_u64_vec(&mut self) -> Result<Vec<u64>> {
        let len = self.read_len()?;
        let raw = self.take(len.checked_mul(8).ok_or_else(|| {
            EngineError::Backend("StepCommand u64 vec byte length overflow".to_string())
        })?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(8) {
            out.push(u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        Ok(out)
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self) -> Result<Vec<f32>> {
        let len = self.read_len()?;
        let raw = self.take(len.checked_mul(4).ok_or_else(|| {
            EngineError::Backend("StepCommand f32 vec byte length overflow".to_string())
        })?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_f64_vec(&mut self) -> Result<Vec<f64>> {
        let len = self.read_len()?;
        let raw = self.take(len.checked_mul(8).ok_or_else(|| {
            EngineError::Backend("StepCommand f64 vec byte length overflow".to_string())
        })?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(8) {
            out.push(f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        Ok(out)
    }

    fn read_usize_vec(&mut self) -> Result<Vec<usize>> {
        let len = self.read_len()?;
        let raw = self.take(len.checked_mul(8).ok_or_else(|| {
            EngineError::Backend("StepCommand usize vec byte length overflow".to_string())
        })?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(8) {
            let v = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            out.push(usize::try_from(v).map_err(|_| {
                EngineError::Backend(format!("StepCommand usize overflow: {v}"))
            })?);
        }
        Ok(out)
    }

    fn read_bytes(&mut self) -> Result<Vec<u8>> {
        let len = self.read_len()?;
        Ok(self.take(len)?.to_vec())
    }

    fn read_image_spans(&mut self) -> Result<Vec<ImageSpan>> {
        let len = self.read_len()?;
        let _ = len.checked_mul(24).ok_or_else(|| {
            EngineError::Backend("StepCommand image_spans length overflow".to_string())
        })?;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let start_token = self.read_usize()?;
            let end_token = self.read_usize()?;
            let content_hash = self.read_u64()?;
            out.push(ImageSpan::new(start_token, end_token, content_hash));
        }
        Ok(out)
    }

    fn read_vision_image(&mut self) -> Result<VisionImageInput> {
        let patches_bf16 = self.read_u16_vec()?;
        let grid_h = self.read_usize()?;
        let grid_w = self.read_usize()?;
        let span_start = self.read_usize()?;
        let types = self.read_bytes()?;
        let content_hash = self.read_u64()?;
        Ok(VisionImageInput {
            patches_bf16,
            grid_h,
            grid_w,
            span_start,
            types,
            content_hash,
        })
    }

    fn ensure_eof(&self) -> Result<()> {
        if self.pos != self.bytes.len() {
            return Err(EngineError::Backend(format!(
                "StepCommand has {} trailing unread byte(s)",
                self.bytes.len() - self.pos
            )));
        }
        Ok(())
    }
}

fn encode_ced_mode(mode: PrefillCedMode) -> u8 {
    match mode {
        PrefillCedMode::Off => 0,
        PrefillCedMode::SkipDecoder => 1,
        PrefillCedMode::TailOnly => 2,
    }
}

fn decode_ced_mode(bits: u8) -> Result<PrefillCedMode> {
    match bits {
        0 => Ok(PrefillCedMode::Off),
        1 => Ok(PrefillCedMode::SkipDecoder),
        2 => Ok(PrefillCedMode::TailOnly),
        other => Err(EngineError::Backend(format!(
            "invalid PrefillCedMode wire value: {other}"
        ))),
    }
}

impl StepCommand {
    /// Serialize this command into a compact little-endian binary frame.
    ///
    /// A single-token decode `ForwardLinear` encodes in 26 bytes; a 6-token
    /// speculative verification step encodes in 46 bytes.
    pub fn encode(&self) -> Vec<u8> {
        match self {
            StepCommand::WarmupCompute => vec![TAG_WARMUP_COMPUTE],
            StepCommand::CreateSequence {
                seq_id,
                max_seq_len,
            } => {
                let mut w = Writer::with_capacity(17);
                w.write_u8(TAG_CREATE_SEQUENCE);
                w.write_u64(*seq_id);
                w.write_usize(*max_seq_len);
                w.buf
            }
            StepCommand::FreeSequence { seq_id } => {
                let mut w = Writer::with_capacity(9);
                w.write_u8(TAG_FREE_SEQUENCE);
                w.write_u64(*seq_id);
                w.buf
            }
            StepCommand::RollbackSequence { seq_id, target_len } => {
                let mut w = Writer::with_capacity(17);
                w.write_u8(TAG_ROLLBACK_SEQUENCE);
                w.write_u64(*seq_id);
                w.write_usize(*target_len);
                w.buf
            }
            StepCommand::SavePrefixSnapshot {
                seq_id,
                snapshot_id,
                tokens,
                image_spans,
                base_snapshot_id,
                shared_prefix_tokens,
            } => {
                let mut w = Writer::with_capacity(42 + tokens.len() * 4 + image_spans.len() * 24);
                w.write_u8(TAG_SAVE_PREFIX_SNAPSHOT);
                w.write_u64(*seq_id);
                w.write_u64(*snapshot_id);
                match base_snapshot_id {
                    Some(base_id) => {
                        w.write_u8(1);
                        w.write_u64(*base_id);
                    }
                    None => w.write_u8(0),
                }
                w.write_usize(*shared_prefix_tokens);
                w.write_u32_slice(tokens);
                w.write_image_spans(image_spans);
                w.buf
            }
            StepCommand::RestorePrefixSnapshot {
                seq_id,
                snapshot_id,
                image_spans,
            } => {
                let mut w = Writer::with_capacity(21 + image_spans.len() * 24);
                w.write_u8(TAG_RESTORE_PREFIX_SNAPSHOT);
                w.write_u64(*seq_id);
                w.write_u64(*snapshot_id);
                w.write_image_spans(image_spans);
                w.buf
            }
            StepCommand::EvictPrefixSnapshots { snapshot_ids } => {
                let mut w = Writer::with_capacity(5 + snapshot_ids.len() * 8);
                w.write_u8(TAG_EVICT_PREFIX_SNAPSHOTS);
                w.write_u64_slice(snapshot_ids);
                w.buf
            }
            StepCommand::ClearPrefixSnapshots => vec![TAG_CLEAR_PREFIX_SNAPSHOTS],
            StepCommand::ForwardLinear {
                seq_id,
                tokens,
                start_pos,
                last_logit_only,
                capture_dspark,
                ced_mode,
                next_tokens,
                images,
            } => {
                let mut flags = encode_ced_mode(*ced_mode) << FLAG_CED_SHIFT;
                if *last_logit_only {
                    flags |= FLAG_LAST_LOGIT_ONLY;
                }
                if *capture_dspark {
                    flags |= FLAG_CAPTURE_DSPARK;
                }
                if next_tokens.is_some() {
                    flags |= FLAG_HAS_NEXT_TOKENS;
                }
                if !images.is_empty() {
                    flags |= FLAG_HAS_IMAGES;
                }
                let mut w = Writer::with_capacity(22 + tokens.len() * 4);
                w.write_u8(TAG_FORWARD_LINEAR);
                w.write_u64(*seq_id);
                w.write_usize(*start_pos);
                w.write_u8(flags);
                w.write_u32_slice(tokens);
                if let Some(next) = next_tokens {
                    w.write_u32_slice(next);
                }
                if !images.is_empty() {
                    w.write_len(images.len());
                    for img in images {
                        w.write_vision_image(img);
                    }
                }
                w.buf
            }
            StepCommand::ForwardTreeVerify {
                seq_id,
                tokens,
                parents,
                depths,
                tree_mask,
                start_pos,
                capture_dspark,
            } => {
                let n = tokens.len();
                let mut w = Writer::with_capacity(34 + n * 14);
                w.write_u8(TAG_FORWARD_TREE_VERIFY);
                w.write_u64(*seq_id);
                w.write_usize(*start_pos);
                w.write_u8(u8::from(*capture_dspark));
                w.write_u32_slice(tokens);
                w.write_i32_slice(parents);
                w.write_u16_slice(depths);
                w.write_u32_slice(tree_mask);
                w.buf
            }
            StepCommand::CommitTreeWinningPath {
                seq_id,
                winning_path,
                winning_tokens,
                start_pos,
            } => {
                let mut w = Writer::with_capacity(
                    25 + winning_path.len() * 8 + winning_tokens.len() * 4,
                );
                w.write_u8(TAG_COMMIT_TREE_WINNING_PATH);
                w.write_u64(*seq_id);
                w.write_usize(*start_pos);
                w.write_usize_slice(winning_path);
                w.write_u32_slice(winning_tokens);
                w.buf
            }
            StepCommand::ForwardRaggedBatch { items } => {
                let total_toks: usize = items.iter().map(|it| it.tokens.len()).sum();
                let mut w = Writer::with_capacity(5 + items.len() * 21 + total_toks * 4);
                w.write_u8(TAG_FORWARD_RAGGED_BATCH);
                w.write_len(items.len());
                for item in items {
                    w.write_u64(item.seq_id);
                    w.write_usize(item.start_pos);
                    w.write_u8(u8::from(item.capture_dspark));
                    w.write_u32_slice(&item.tokens);
                }
                w.buf
            }
            StepCommand::TouchResidency => vec![TAG_TOUCH_RESIDENCY],
            StepCommand::ReleasePrefillStaging => vec![TAG_RELEASE_PREFILL_STAGING],
            StepCommand::Shutdown => vec![TAG_SHUTDOWN],
            StepCommand::Ping { seq } => {
                let mut w = Writer::with_capacity(9);
                w.write_u8(TAG_PING);
                w.write_u64(*seq);
                w.buf
            }
            StepCommand::DraftParallel {
                seq_id,
                anchor_token,
                draft_cap,
                temperature,
                top_k,
                top_p,
                min_p,
                is_stochastic,
                uniforms,
            } => {
                let mut w = Writer::with_capacity(42 + uniforms.len() * 4);
                w.write_u8(TAG_DRAFT_PARALLEL);
                w.write_u64(*seq_id);
                w.write_u32(*anchor_token);
                w.write_usize(*draft_cap);
                w.write_f32(*temperature);
                w.write_u32(*top_k);
                w.write_f32(*top_p);
                w.write_f32(*min_p);
                w.write_u8(u8::from(*is_stochastic));
                w.write_f32_slice(uniforms);
                w.buf
            }
        }
    }

    /// Deserialize a [`StepCommand`] from a binary frame produced by [`Self::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader::new(bytes);
        let tag = r.read_u8()?;
        let cmd = match tag {
            TAG_WARMUP_COMPUTE => StepCommand::WarmupCompute,
            TAG_CREATE_SEQUENCE => {
                let seq_id = r.read_u64()?;
                let max_seq_len = r.read_usize()?;
                StepCommand::CreateSequence {
                    seq_id,
                    max_seq_len,
                }
            }
            TAG_FREE_SEQUENCE => {
                let seq_id = r.read_u64()?;
                StepCommand::FreeSequence { seq_id }
            }
            TAG_ROLLBACK_SEQUENCE => {
                let seq_id = r.read_u64()?;
                let target_len = r.read_usize()?;
                StepCommand::RollbackSequence { seq_id, target_len }
            }
            TAG_SAVE_PREFIX_SNAPSHOT => {
                let seq_id = r.read_u64()?;
                let snapshot_id = r.read_u64()?;
                let has_base = r.read_u8()?;
                let base_snapshot_id = match has_base {
                    0 => None,
                    1 => Some(r.read_u64()?),
                    other => {
                        return Err(EngineError::Backend(format!(
                            "invalid Option tag {other} in SavePrefixSnapshot"
                        )));
                    }
                };
                let shared_prefix_tokens = r.read_usize()?;
                let tokens = r.read_u32_vec()?;
                let image_spans = r.read_image_spans()?;
                StepCommand::SavePrefixSnapshot {
                    seq_id,
                    snapshot_id,
                    tokens,
                    image_spans,
                    base_snapshot_id,
                    shared_prefix_tokens,
                }
            }
            TAG_RESTORE_PREFIX_SNAPSHOT => {
                let seq_id = r.read_u64()?;
                let snapshot_id = r.read_u64()?;
                let image_spans = r.read_image_spans()?;
                StepCommand::RestorePrefixSnapshot {
                    seq_id,
                    snapshot_id,
                    image_spans,
                }
            }
            TAG_EVICT_PREFIX_SNAPSHOTS => {
                let snapshot_ids = r.read_u64_vec()?;
                StepCommand::EvictPrefixSnapshots { snapshot_ids }
            }
            TAG_CLEAR_PREFIX_SNAPSHOTS => StepCommand::ClearPrefixSnapshots,
            TAG_FORWARD_LINEAR => {
                let seq_id = r.read_u64()?;
                let start_pos = r.read_usize()?;
                let flags = r.read_u8()?;
                let last_logit_only = (flags & FLAG_LAST_LOGIT_ONLY) != 0;
                let capture_dspark = (flags & FLAG_CAPTURE_DSPARK) != 0;
                let ced_mode = decode_ced_mode((flags & FLAG_CED_MASK) >> FLAG_CED_SHIFT)?;
                let has_next_tokens = (flags & FLAG_HAS_NEXT_TOKENS) != 0;
                let has_images = (flags & FLAG_HAS_IMAGES) != 0;
                let tokens = r.read_u32_vec()?;
                let next_tokens = if has_next_tokens {
                    Some(r.read_u32_vec()?)
                } else {
                    None
                };
                let images = if has_images {
                    let count = r.read_len()?;
                    let mut out = Vec::with_capacity(count);
                    for _ in 0..count {
                        out.push(r.read_vision_image()?);
                    }
                    out
                } else {
                    Vec::new()
                };
                StepCommand::ForwardLinear {
                    seq_id,
                    tokens,
                    start_pos,
                    last_logit_only,
                    capture_dspark,
                    ced_mode,
                    next_tokens,
                    images,
                }
            }
            TAG_FORWARD_TREE_VERIFY => {
                let seq_id = r.read_u64()?;
                let start_pos = r.read_usize()?;
                let capture_dspark = match r.read_u8()? {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(EngineError::Backend(format!(
                            "invalid capture_dspark flag {other} in ForwardTreeVerify"
                        )));
                    }
                };
                let tokens = r.read_u32_vec()?;
                let parents = r.read_i32_vec()?;
                let depths = r.read_u16_vec()?;
                let tree_mask = r.read_u32_vec()?;
                StepCommand::ForwardTreeVerify {
                    seq_id,
                    tokens,
                    parents,
                    depths,
                    tree_mask,
                    start_pos,
                    capture_dspark,
                }
            }
            TAG_COMMIT_TREE_WINNING_PATH => {
                let seq_id = r.read_u64()?;
                let start_pos = r.read_usize()?;
                let winning_path = r.read_usize_vec()?;
                let winning_tokens = r.read_u32_vec()?;
                StepCommand::CommitTreeWinningPath {
                    seq_id,
                    winning_path,
                    winning_tokens,
                    start_pos,
                }
            }
            TAG_FORWARD_RAGGED_BATCH => {
                let count = r.read_len()?;
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    let seq_id = r.read_u64()?;
                    let start_pos = r.read_usize()?;
                    let capture_dspark = match r.read_u8()? {
                        0 => false,
                        1 => true,
                        other => {
                            return Err(EngineError::Backend(format!(
                                "invalid capture_dspark flag {other} in ForwardRaggedBatch"
                            )));
                        }
                    };
                    let tokens = r.read_u32_vec()?;
                    items.push(RaggedBatchItem {
                        seq_id,
                        tokens,
                        start_pos,
                        capture_dspark,
                    });
                }
                StepCommand::ForwardRaggedBatch { items }
            }
            TAG_TOUCH_RESIDENCY => StepCommand::TouchResidency,
            TAG_RELEASE_PREFILL_STAGING => StepCommand::ReleasePrefillStaging,
            TAG_SHUTDOWN => StepCommand::Shutdown,
            TAG_PING => {
                let seq = r.read_u64()?;
                StepCommand::Ping { seq }
            }
            TAG_DRAFT_PARALLEL => {
                let seq_id = r.read_u64()?;
                let anchor_token = r.read_u32()?;
                let draft_cap = r.read_usize()?;
                let temperature = r.read_f32()?;
                let top_k = r.read_u32()?;
                let top_p = r.read_f32()?;
                let min_p = r.read_f32()?;
                let is_stochastic = match r.read_u8()? {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(EngineError::Backend(format!(
                            "invalid is_stochastic flag {other} in DraftParallel"
                        )));
                    }
                };
                let uniforms = r.read_f32_vec()?;
                StepCommand::DraftParallel {
                    seq_id,
                    anchor_token,
                    draft_cap,
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    is_stochastic,
                    uniforms,
                }
            }
            other => {
                return Err(EngineError::Backend(format!(
                    "unknown StepCommand tag: {other}"
                )));
            }
        };
        r.ensure_eof()?;
        Ok(cmd)
    }
}

/// Broadcast a [`StepCommand`] from Rank 0 to all worker ranks.
pub fn broadcast_step_command(dist: &DistributedContext, cmd: &StepCommand) -> Result<()> {
    let payload = cmd.encode();
    let _ = dist.group.broadcast_vec(payload, 0)?;
    Ok(())
}

/// Receive the next [`StepCommand`] broadcast by Rank 0 on a worker rank.
pub fn recv_step_command(dist: &DistributedContext) -> Result<StepCommand> {
    let payload = dist.group.broadcast_vec(Vec::new(), 0)?;
    StepCommand::decode(&payload)
}

/// Serialize a [`SingleStreamDraftResult`] into a compact little-endian binary frame
/// (~76 B greedy, ~1-3 KiB stochastic) for Rank 1 -> Rank 0 return during parallel drafting.
pub fn encode_single_stream_draft_result(res: &SingleStreamDraftResult) -> Vec<u8> {
    let q_est: usize = res
        .q_ids
        .iter()
        .zip(res.q_probs.iter())
        .map(|(ids, probs)| 8 + ids.len() * 4 + probs.len() * 8)
        .sum();
    let mut w = Writer::with_capacity(
        12 + res.tokens.len() * 4 + res.confidences.len() * 4 + q_est,
    );
    w.write_u32_slice(&res.tokens);
    w.write_f32_slice(&res.confidences);
    let q_rows = res.q_ids.len().min(res.q_probs.len());
    w.write_len(q_rows);
    for i in 0..q_rows {
        w.write_u32_slice(&res.q_ids[i]);
        w.write_f64_slice(&res.q_probs[i]);
    }
    w.buf
}

/// Deserialize a [`SingleStreamDraftResult`] from a frame produced by
/// [`encode_single_stream_draft_result`].
pub fn decode_single_stream_draft_result(bytes: &[u8]) -> Result<SingleStreamDraftResult> {
    let mut r = Reader::new(bytes);
    let tokens = r.read_u32_vec()?;
    let confidences = r.read_f32_vec()?;
    let q_rows = r.read_len()?;
    let mut q_ids = Vec::with_capacity(q_rows);
    let mut q_probs = Vec::with_capacity(q_rows);
    for _ in 0..q_rows {
        q_ids.push(r.read_u32_vec()?);
        q_probs.push(r.read_f64_vec()?);
    }
    r.ensure_eof()?;
    Ok(SingleStreamDraftResult {
        tokens,
        confidences,
        q_ids,
        q_probs,
    })
}

/// Exchange Rank 1's serialized [`SingleStreamDraftResult`] back to Rank 0 over
/// `dist.group.gather_to_rank0_bytes` using a 4-byte length header followed by
/// the exact payload bytes.
///
/// - Rank 0 passes `None` and receives `Ok(Some(rank1_bytes))`.
/// - Rank 1 passes `Some(&encoded_bytes)` and receives `Ok(None)`.
/// - Any rank `> 1` passes `None` (treated as empty) and receives `Ok(None)`.
pub fn gather_draft_result_from_rank1(
    dist: &DistributedContext,
    rank1_payload: Option<&[u8]>,
) -> Result<Option<Vec<u8>>> {
    let world_size = dist.world_size();
    if world_size < 2 {
        return Ok(None);
    }
    if dist.rank() == 0 {
        let send_hdr = 0u32.to_le_bytes();
        let mut recv_hdr = vec![0u8; 4 * world_size];
        dist.group
            .gather_to_rank0_bytes(&send_hdr, Some(&mut recv_hdr))?;
        let rank1_len =
            u32::from_le_bytes([recv_hdr[4], recv_hdr[5], recv_hdr[6], recv_hdr[7]]) as usize;
        if rank1_len == 0 {
            return Ok(Some(Vec::new()));
        }
        let send_dummy = vec![0u8; rank1_len];
        let mut recv_buf = vec![0u8; rank1_len * world_size];
        dist.group
            .gather_to_rank0_bytes(&send_dummy, Some(&mut recv_buf))?;
        Ok(Some(recv_buf[rank1_len..2 * rank1_len].to_vec()))
    } else {
        let payload = if dist.rank() == 1 {
            rank1_payload.unwrap_or(&[])
        } else {
            &[]
        };
        let len_u32 = u32::try_from(payload.len()).map_err(|_| {
            EngineError::Backend("parallel draft result exceeds u32::MAX bytes".to_string())
        })?;
        let send_hdr = len_u32.to_le_bytes();
        dist.group.gather_to_rank0_bytes(&send_hdr, None)?;
        if !payload.is_empty() {
            dist.group.gather_to_rank0_bytes(payload, None)?;
        }
        Ok(None)
    }
}

/// Broadcast a lightweight [`StepCommand::Ping`] liveness probe from Rank 0
/// and wait for all peer ranks to acknowledge via `group.barrier()`.
///
/// If a peer has crashed or disconnected, the collective returns an error
/// immediately instead of silently hanging until the next inference step.
pub fn broadcast_ping(dist: &DistributedContext, seq: u64) -> Result<()> {
    broadcast_step_command(dist, &StepCommand::Ping { seq })?;
    dist.group.barrier()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Distributed worker loop (Ranks 1..N)
// ---------------------------------------------------------------------------

struct WorkerVerifySnapshot {
    start_pos: usize,
    verify_len: usize,
    layers: Vec<LayerVerifySnapshot>,
    dspark: Option<DSparkVerifySnapshot>,
}

struct WorkerSequenceState {
    kv_caches: Vec<LayerKvCache>,
    engram_history: Vec<i64>,
    token_history: Vec<u32>,
    image_spans: Vec<ImageSpan>,
    verify_snapshot: Option<WorkerVerifySnapshot>,
    dspark_cache: Option<DSparkCache>,
    pending_dspark: Option<PendingDSparkContext>,
    tree_verify_hidden: Option<CapturedTreeDSparkHidden>,
}

struct WorkerPrefixSnapshot {
    layers: Vec<LayerKvSnapshot>,
    engram_history: Vec<i64>,
    token_history: Vec<u32>,
    dspark_cache: Option<DSparkCacheSnapshot>,
}

fn flush_worker_pending_dspark(
    model: &mut DeepSeekV41Model,
    queue: &CommandQueue,
    seq: &mut WorkerSequenceState,
) -> Result<()> {
    let Some(pending) = seq.pending_dspark.take() else {
        return Ok(());
    };
    if pending.kept_rows == 0 {
        return Ok(());
    }
    let Some(cache) = seq.dspark_cache.as_mut() else {
        return Ok(());
    };
    let res = flush_pending_dspark_entry(model, queue, cache, &pending);
    if res.is_err() {
        seq.pending_dspark = Some(pending);
    }
    res
}

fn drain_queue(queue: &CommandQueue, tree_commit_in_flight: &mut bool) -> Result<()> {
    if *tree_commit_in_flight {
        let cb = queue.new_command_buffer()?;
        cb.commit();
        cb.wait_until_completed()?;
        *tree_commit_in_flight = false;
    }
    Ok(())
}

fn append_token_history(history: &mut Vec<u32>, start_pos: usize, tokens: &[u32]) {
    if start_pos == 0 {
        history.clear();
    }
    if history.len() > start_pos {
        history.truncate(start_pos);
    }
    if history.len() < start_pos {
        history.resize(start_pos, 0);
    }
    history.extend_from_slice(tokens);
}

fn record_image_spans(
    stored: &mut Vec<ImageSpan>,
    start_pos: usize,
    images: &[VisionImageInput],
) {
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

fn shutdown_requested(flag: Option<&AtomicBool>) -> bool {
    flag.is_some_and(|f| f.load(Ordering::Acquire))
}

/// Blocking worker loop for distributed Ranks `1..N`.
///
/// Receives [`StepCommand`] frames broadcast by Rank 0 over `dist.group`,
/// keeps per-sequence KV/Engram/verify caches and prefix snapshots in 100%
/// lockstep with Rank 0 (with zero KV transfer across nodes), and participates
/// in every model collective until [`StepCommand::Shutdown`] or peer disconnect.
pub fn run_distributed_worker_loop(
    model: DeepSeekV41Model,
    dist: DistributedContext,
    max_seq_len: usize,
    prefix_budget_bytes: usize,
) -> Result<()> {
    run_distributed_worker_loop_with_shutdown(model, dist, max_seq_len, prefix_budget_bytes, None)
}

/// Blocking worker loop for distributed Ranks `1..N` with an optional external
/// `shutdown_flag` (set by `SIGTERM`/`SIGINT` handlers) checked between commands.
///
/// Exits cleanly (`Ok(())`) on [`StepCommand::Shutdown`] or when `shutdown_flag`
/// is set. Returns `Err(...)` on unexpected coordinator transport errors so the
/// caller unwinds and releases Metal residency sets cleanly.
pub fn run_distributed_worker_loop_with_shutdown(
    mut model: DeepSeekV41Model,
    dist: DistributedContext,
    max_seq_len: usize,
    prefix_budget_bytes: usize,
    shutdown_flag: Option<&AtomicBool>,
) -> Result<()> {
    if dist.rank() == 0 {
        return Err(EngineError::InvalidRequest(
            "run_distributed_worker_loop must only be called on worker ranks (rank >= 1)"
                .to_string(),
        ));
    }
    let queue = model.device.new_command_queue()?;
    model.attach_residency_to_queue(&queue);

    let max_seq_cap = max_seq_len.max(1).min(model.max_seq_len.max(1));
    let mut sequences: HashMap<u64, WorkerSequenceState> = HashMap::new();
    let mut prefix_snapshots: HashMap<u64, WorkerPrefixSnapshot> = HashMap::new();
    let mut tree_commit_in_flight = false;
    let mut last_heartbeat = Instant::now();

    let engram_depth = model
        .config
        .text_config
        .engram_max_ngram_size
        .saturating_sub(1);
    let mirror_dspark = model.has_dspark_head();

    loop {
        if shutdown_requested(shutdown_flag) {
            eprintln!(
                "[bf-cluster] worker rank {} shutdown requested; draining GPU queue and releasing Metal residency",
                dist.rank()
            );
            tracing::info!(
                rank = dist.rank(),
                "shutdown signal received; worker loop exiting cleanly"
            );
            let _ = drain_queue(&queue, &mut tree_commit_in_flight);
            return Ok(());
        }

        let cmd = match recv_step_command(&dist) {
            Ok(cmd) => {
                if shutdown_requested(shutdown_flag) && !matches!(cmd, StepCommand::Shutdown) {
                    eprintln!(
                        "[bf-cluster] worker rank {} shutdown requested; draining GPU queue and releasing Metal residency",
                        dist.rank()
                    );
                    tracing::info!(
                        rank = dist.rank(),
                        "shutdown signal observed after recv_step_command; exiting cleanly"
                    );
                    let _ = drain_queue(&queue, &mut tree_commit_in_flight);
                    return Ok(());
                }
                cmd
            }
            Err(err) => {
                let _ = drain_queue(&queue, &mut tree_commit_in_flight);
                if shutdown_requested(shutdown_flag) {
                    tracing::info!(
                        rank = dist.rank(),
                        error = %err,
                        "shutdown requested while receiving command; worker loop exiting cleanly"
                    );
                    return Ok(());
                }
                eprintln!(
                    "[bf-cluster] worker rank {} lost coordinator peer ({err}); unwinding to release Metal residency",
                    dist.rank()
                );
                tracing::error!(
                    rank = dist.rank(),
                    error = %err,
                    "coordinator peer lost; unwinding worker loop"
                );
                return Err(err);
            }
        };

        match cmd {
            StepCommand::WarmupCompute => {
                drain_queue(&queue, &mut tree_commit_in_flight)?;
                model.attach_residency_to_queue(&queue);
                let cfg = model.config.text_config.clone();
                let max_seq = cfg.sliding_window.max(1).min(8).max(1);
                let mut caches = LayerKvCache::new_all(&model.device, &cfg, max_seq)?;
                let mut history = vec![-1i64; engram_depth];
                model.forward_tokens_with_engram_history(
                    &queue,
                    &[0u32],
                    &mut caches,
                    &mut history,
                    0,
                    false,
                )?;
            }
            StepCommand::CreateSequence {
                seq_id,
                max_seq_len: req_max_seq,
            } => {
                let clamped = req_max_seq.max(1).min(max_seq_cap);
                let kv_caches =
                    LayerKvCache::new_all(&model.device, &model.config.text_config, clamped)?;
                let dspark_cache = if mirror_dspark {
                    Some(DSparkCache::new(&model.device, &model.config.text_config)?)
                } else {
                    None
                };
                sequences.insert(
                    seq_id,
                    WorkerSequenceState {
                        kv_caches,
                        engram_history: vec![-1i64; engram_depth],
                        token_history: Vec::new(),
                        image_spans: Vec::new(),
                        verify_snapshot: None,
                        dspark_cache,
                        pending_dspark: None,
                        tree_verify_hidden: None,
                    },
                );
            }
            StepCommand::FreeSequence { seq_id } => {
                drain_queue(&queue, &mut tree_commit_in_flight)?;
                sequences.remove(&seq_id);
            }
            StepCommand::RollbackSequence { seq_id, target_len } => {
                drain_queue(&queue, &mut tree_commit_in_flight)?;
                if let Some(seq) = sequences.get_mut(&seq_id) {
                    seq.tree_verify_hidden = None;
                    let snapshot = seq.verify_snapshot.take();
                    let matching = snapshot
                        .as_ref()
                        .filter(|s| {
                            target_len >= s.start_pos
                                && target_len < s.start_pos + s.verify_len
                        });
                    let mut dspark_pending_handled = false;
                    if let Some(pending) = seq.pending_dspark.as_ref() {
                        match pending_dspark_rollback_decision(
                            pending.start_pos,
                            pending.total_rows,
                            target_len,
                        ) {
                            PendingDSparkRollbackDecision::Trim { kept_rows } => {
                                if let Some(pending) = seq.pending_dspark.as_mut() {
                                    pending.kept_rows = kept_rows;
                                }
                                dspark_pending_handled = true;
                            }
                            PendingDSparkRollbackDecision::DropPending
                            | PendingDSparkRollbackDecision::OutOfRange => {
                                seq.pending_dspark = None;
                            }
                        }
                    }
                    let matching_layers = matching
                        .map(|s| (s.start_pos, s.verify_len, s.layers.as_slice()));
                    rollback_layer_kv_caches(
                        &model.device,
                        &mut seq.kv_caches,
                        matching_layers,
                        target_len,
                    )?;
                    if !dspark_pending_handled {
                        if let Some(dspark) = seq.dspark_cache.as_mut() {
                            let mut spliced_ctx_len = None;
                            if let Some(snap) = matching
                                && let Some(dspark_snap) = snap.dspark.as_ref()
                                && target_len < snap.start_pos + dspark_snap.verify_len
                            {
                                let accepted = target_len.saturating_sub(snap.start_pos);
                                let row_bytes = model.config.text_config.head_dim * 2;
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
                            dspark.ctx_len = spliced_ctx_len
                                .unwrap_or_else(|| target_len.min(dspark.window_size));
                        }
                    }
                    if seq.token_history.len() > target_len {
                        seq.token_history.truncate(target_len);
                    }
                    let max_ngram = model.config.text_config.engram_max_ngram_size;
                    seq.engram_history = if let Some(hasher) = model.engram_hasher.as_ref() {
                        engram_history_tail_after_rollback(
                            hasher,
                            model.engram_token_map.as_deref(),
                            &seq.token_history,
                            engram_depth,
                            max_ngram,
                            &seq.image_spans,
                        )
                    } else {
                        vec![-1i64; engram_depth]
                    };
                }
            }
            StepCommand::SavePrefixSnapshot {
                seq_id,
                snapshot_id,
                tokens,
                image_spans,
                base_snapshot_id,
                shared_prefix_tokens,
            } => {
                drain_queue(&queue, &mut tree_commit_in_flight)?;
                if let Some(seq) = sequences.get_mut(&seq_id) {
                    if !image_spans.is_empty() {
                        seq.image_spans = image_spans;
                    }
                    if prefix_budget_bytes > 0 {
                        if mirror_dspark {
                            let _ = flush_worker_pending_dspark(&mut model, &queue, seq);
                        }
                        let base_layers = base_snapshot_id
                            .and_then(|id| prefix_snapshots.get(&id))
                            .filter(|base| base.layers.len() == seq.kv_caches.len());
                        let layers: Vec<LayerKvSnapshot> = match base_layers {
                            Some(base) if shared_prefix_tokens > 0 => seq
                                .kv_caches
                                .iter()
                                .zip(base.layers.iter())
                                .map(|(cache, base_layer)| {
                                    LayerKvSnapshot::capture_with_base(
                                        cache,
                                        Some(base_layer),
                                        shared_prefix_tokens,
                                    )
                                })
                                .collect(),
                            _ => seq
                                .kv_caches
                                .iter()
                                .map(LayerKvSnapshot::capture)
                                .collect(),
                        };
                        let token_history = if seq.token_history.is_empty() {
                            tokens
                        } else {
                            seq.token_history.clone()
                        };
                        let head_dim = model.config.text_config.head_dim;
                        let dspark_cache = seq
                            .dspark_cache
                            .as_ref()
                            .map(|cache| DSparkCacheSnapshot::capture(cache, head_dim));
                        prefix_snapshots.insert(
                            snapshot_id,
                            WorkerPrefixSnapshot {
                                layers,
                                engram_history: seq.engram_history.clone(),
                                token_history,
                                dspark_cache,
                            },
                        );
                    }
                }
            }
            StepCommand::RestorePrefixSnapshot {
                seq_id,
                snapshot_id,
                image_spans,
            } => {
                drain_queue(&queue, &mut tree_commit_in_flight)?;
                let Some(snapshot) = prefix_snapshots.get(&snapshot_id) else {
                    return Err(EngineError::Backend(format!(
                        "worker rank {} missing prefix snapshot_id {snapshot_id}",
                        dist.rank()
                    )));
                };
                let Some(seq) = sequences.get_mut(&seq_id) else {
                    return Err(EngineError::Backend(format!(
                        "worker rank {} missing seq_id {seq_id} for prefix restore",
                        dist.rank()
                    )));
                };
                if seq.kv_caches.len() != snapshot.layers.len() {
                    return Err(EngineError::Backend(format!(
                        "worker rank {} prefix snapshot layer count mismatch: {} vs {}",
                        dist.rank(),
                        seq.kv_caches.len(),
                        snapshot.layers.len()
                    )));
                }
                for (cache, layer_snap) in
                    seq.kv_caches.iter_mut().zip(snapshot.layers.iter())
                {
                    layer_snap.restore(&model.device, cache)?;
                }
                if let Some(cache) = seq.dspark_cache.as_mut() {
                    if let Some(dspark_snap) = snapshot.dspark_cache.as_ref() {
                        dspark_snap.restore(cache)?;
                    } else {
                        cache.reset();
                    }
                }
                seq.pending_dspark = None;
                seq.tree_verify_hidden = None;
                seq.engram_history = snapshot.engram_history.clone();
                seq.token_history = snapshot.token_history.clone();
                seq.image_spans = image_spans;
                seq.verify_snapshot = None;
            }
            StepCommand::EvictPrefixSnapshots { snapshot_ids } => {
                for id in snapshot_ids {
                    prefix_snapshots.remove(&id);
                }
            }
            StepCommand::ClearPrefixSnapshots => {
                prefix_snapshots.clear();
            }
            StepCommand::ForwardLinear {
                seq_id,
                tokens,
                start_pos,
                last_logit_only,
                capture_dspark,
                ced_mode,
                next_tokens,
                images,
            } => {
                drain_queue(&queue, &mut tree_commit_in_flight)?;
                let Some(seq) = sequences.get_mut(&seq_id) else {
                    return Err(EngineError::Backend(format!(
                        "worker rank {} missing seq_id {seq_id} for ForwardLinear",
                        dist.rank()
                    )));
                };
                seq.verify_snapshot = None;
                if !images.is_empty() {
                    record_image_spans(&mut seq.image_spans, start_pos, &images);
                }
                let window = model.config.text_config.sliding_window.max(1);
                let should_snapshot = ced_mode == PrefillCedMode::Off
                    && tokens.len() > 1
                    && start_pos > 0
                    && tokens.len() <= window;
                let layer_snapshots = if should_snapshot {
                    Some(snapshot_layer_kv(&seq.kv_caches, tokens.len()))
                } else {
                    None
                };
                let skip_decoder = ced_mode == PrefillCedMode::SkipDecoder;
                let want_capture = mirror_dspark
                    && capture_dspark
                    && !skip_decoder
                    && seq.dspark_cache.is_some();

                let output = if images.is_empty() {
                    if ced_mode != PrefillCedMode::Off || next_tokens.is_some() {
                        model.forward_tokens_prefill_ced_with_lookahead(
                            &queue,
                            &tokens,
                            next_tokens.as_deref(),
                            seq.kv_caches.as_mut_slice(),
                            &mut seq.engram_history,
                            start_pos,
                            want_capture,
                            ced_mode,
                        )?
                    } else if last_logit_only {
                        model.forward_tokens_with_engram_history_last_logit(
                            &queue,
                            &tokens,
                            seq.kv_caches.as_mut_slice(),
                            &mut seq.engram_history,
                            start_pos,
                            want_capture,
                        )?
                    } else {
                        model.forward_tokens_with_engram_history(
                            &queue,
                            &tokens,
                            seq.kv_caches.as_mut_slice(),
                            &mut seq.engram_history,
                            start_pos,
                            want_capture,
                        )?
                    }
                } else if ced_mode != PrefillCedMode::Off || next_tokens.is_some() {
                    model.forward_tokens_prefill_ced_with_images_and_lookahead(
                        &queue,
                        &tokens,
                        &images,
                        next_tokens.as_deref(),
                        seq.kv_caches.as_mut_slice(),
                        &mut seq.engram_history,
                        start_pos,
                        want_capture,
                        ced_mode,
                    )?
                } else if last_logit_only {
                    model.forward_tokens_with_images_last_logit(
                        &queue,
                        &tokens,
                        &images,
                        seq.kv_caches.as_mut_slice(),
                        &mut seq.engram_history,
                        start_pos,
                        want_capture,
                    )?
                } else {
                    model.forward_tokens_with_images(
                        &queue,
                        &tokens,
                        &images,
                        seq.kv_caches.as_mut_slice(),
                        &mut seq.engram_history,
                        start_pos,
                        want_capture,
                    )?
                };

                if mirror_dspark {
                    flush_worker_pending_dspark(&mut model, &queue, seq)?;
                }
                append_token_history(&mut seq.token_history, start_pos, &tokens);

                let mut dspark_snapshot = None;
                if want_capture
                    && let Some(hidden) = output.dspark_hidden.as_ref()
                    && let Some(dspark_cache) = seq.dspark_cache.as_mut()
                {
                    let rows = output.dspark_hidden_rows;
                    let cols = output.dspark_hidden_cols;
                    let main_cols = dspark_main_hidden_cols(&model.config.text_config);
                    if ced_mode != PrefillCedMode::Off || next_tokens.is_some() {
                        if rows > 0 && cols > 0 {
                            let hidden_start = start_pos + tokens.len().saturating_sub(rows);
                            if rows >= window {
                                dspark_cache.offset = 0;
                                dspark_cache.ctx_len = 0;
                            }
                            append_dspark_context(
                                &mut model,
                                &queue,
                                dspark_cache,
                                hidden,
                                rows,
                                cols,
                                hidden_start,
                            )?;
                        }
                    } else {
                        let use_pending = rows > 0
                            && rows <= MAX_FUSED_VERIFY_ROWS
                            && tokens.len() <= MAX_FUSED_VERIFY_ROWS
                            && cols == main_cols;
                        if use_pending {
                            seq.pending_dspark = Some(PendingDSparkContext {
                                hidden: hidden.clone(),
                                start_pos,
                                total_rows: rows,
                                kept_rows: rows,
                            });
                        } else if rows > 0 && cols > 0 {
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
                                &mut model,
                                &queue,
                                dspark_cache,
                                hidden,
                                rows,
                                cols,
                                start_pos,
                            )?;
                            dspark_snapshot = pre_dspark;
                        }
                    }
                }
                if let Some(layers) = layer_snapshots {
                    seq.verify_snapshot = Some(WorkerVerifySnapshot {
                        start_pos,
                        verify_len: tokens.len(),
                        layers,
                        dspark: dspark_snapshot,
                    });
                }
            }
            StepCommand::ForwardTreeVerify {
                seq_id,
                tokens,
                parents,
                depths,
                tree_mask,
                start_pos,
                capture_dspark,
            } => {
                let Some(seq) = sequences.get_mut(&seq_id) else {
                    return Err(EngineError::Backend(format!(
                        "worker rank {} missing seq_id {seq_id} for ForwardTreeVerify",
                        dist.rank()
                    )));
                };
                seq.verify_snapshot = None;
                seq.tree_verify_hidden = None;
                if mirror_dspark {
                    flush_worker_pending_dspark(&mut model, &queue, seq)?;
                }
                let input = TreeVerifyInput {
                    tokens: &tokens,
                    parents: &parents,
                    depths: &depths,
                    tree_mask: &tree_mask,
                };
                let want_capture = mirror_dspark && capture_dspark && seq.dspark_cache.is_some();
                let mut output = model.forward_tree_verify(
                    &queue,
                    &input,
                    &mut seq.kv_caches,
                    &seq.engram_history,
                    start_pos,
                    want_capture,
                    false,
                    None,
                )?;
                if want_capture && let Some(hidden) = output.dspark_hidden.take() {
                    seq.tree_verify_hidden = Some(CapturedTreeDSparkHidden {
                        hidden,
                        rows: output.dspark_hidden_rows,
                        cols: output.dspark_hidden_cols,
                    });
                }
            }
            StepCommand::CommitTreeWinningPath {
                seq_id,
                winning_path,
                winning_tokens,
                start_pos,
            } => {
                let Some(seq) = sequences.get_mut(&seq_id) else {
                    return Err(EngineError::Backend(format!(
                        "worker rank {} missing seq_id {seq_id} for CommitTreeWinningPath",
                        dist.rank()
                    )));
                };
                model.commit_tree_winning_path(&queue, &mut seq.kv_caches, &winning_path)?;
                tree_commit_in_flight = true;

                let max_ngram = model.config.text_config.engram_max_ngram_size;
                seq.engram_history = if let Some(hasher) = model.engram_hasher.as_ref() {
                    let (_, updated) = compute_engram_rows_for_chunk_with_image_mask(
                        hasher,
                        model.engram_token_map.as_deref(),
                        &winning_tokens,
                        &seq.engram_history,
                        start_pos,
                        max_ngram,
                        None,
                    );
                    updated
                } else {
                    vec![-1i64; engram_depth]
                };
                append_token_history(&mut seq.token_history, start_pos, &winning_tokens);
                seq.verify_snapshot = None;

                if mirror_dspark
                    && let Some(captured) = seq.tree_verify_hidden.take()
                    && captured.rows > 0
                    && captured.cols > 0
                    && seq.dspark_cache.is_some()
                {
                    let kept_rows = winning_path.len();
                    let main_cols = dspark_main_hidden_cols(&model.config.text_config);
                    let hidden = if winning_path_is_contiguous_prefix(&winning_path) {
                        captured.hidden
                    } else {
                        model.gather_dspark_winning_hidden(
                            &queue,
                            &captured.hidden,
                            &winning_path,
                            captured.cols,
                        )?
                    };
                    if captured.cols == main_cols {
                        seq.pending_dspark = Some(PendingDSparkContext {
                            hidden,
                            start_pos,
                            total_rows: kept_rows,
                            kept_rows,
                        });
                    } else if let Some(cache) = seq.dspark_cache.as_mut() {
                        append_dspark_context(
                            &mut model,
                            &queue,
                            cache,
                            &hidden,
                            kept_rows,
                            captured.cols,
                            start_pos,
                        )?;
                    }
                }
            }
            StepCommand::ForwardRaggedBatch { items } => {
                if items.is_empty() {
                    continue;
                }
                drain_queue(&queue, &mut tree_commit_in_flight)?;
                let window = model.config.text_config.sliding_window.max(1);
                let head_dim = model.config.text_config.head_dim;
                let target_count = model
                    .config
                    .text_config
                    .dspark_target_layer_ids
                    .len()
                    .max(1);
                let hidden_cols = target_count * model.config.text_config.hidden_size;
                let want_capture_flags: Vec<bool> = items
                    .iter()
                    .map(|it| mirror_dspark && it.capture_dspark)
                    .collect();
                let any_capture = want_capture_flags.iter().any(|&f| f);

                let mut capture_bufs: Vec<Vec<Buffer>> = Vec::new();
                if any_capture {
                    for item in &items {
                        let bytes = item
                            .tokens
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

                let mut states: Vec<WorkerSequenceState> = Vec::with_capacity(items.len());
                let mut layer_snaps: Vec<Option<Vec<LayerVerifySnapshot>>> =
                    Vec::with_capacity(items.len());
                let mut should_snaps: Vec<bool> = Vec::with_capacity(items.len());
                let mut removed_ids: Vec<u64> = Vec::with_capacity(items.len());

                for item in &items {
                    let Some(mut seq) = sequences.remove(&item.seq_id) else {
                        for (id, st) in removed_ids.into_iter().zip(states.into_iter()) {
                            sequences.insert(id, st);
                        }
                        return Err(EngineError::Backend(format!(
                            "worker rank {} missing seq_id {} for ForwardRaggedBatch",
                            dist.rank(),
                            item.seq_id
                        )));
                    };
                    seq.verify_snapshot = None;
                    let should_snap = item.tokens.len() > 1
                        && item.start_pos > 0
                        && item.tokens.len() <= window;
                    let snap = if should_snap {
                        Some(snapshot_layer_kv(&seq.kv_caches, item.tokens.len()))
                    } else {
                        None
                    };
                    should_snaps.push(should_snap);
                    layer_snaps.push(snap);
                    removed_ids.push(item.seq_id);
                    states.push(seq);
                }

                let token_slices: Vec<&[u32]> =
                    items.iter().map(|it| it.tokens.as_slice()).collect();
                let start_positions: Vec<usize> =
                    items.iter().map(|it| it.start_pos).collect();
                let forward_res = {
                    let mut kv_slices: Vec<&mut [LayerKvCache]> = Vec::with_capacity(states.len());
                    let mut hist_refs: Vec<&mut Vec<i64>> = Vec::with_capacity(states.len());
                    for st in &mut states {
                        kv_slices.push(st.kv_caches.as_mut_slice());
                        hist_refs.push(&mut st.engram_history);
                    }
                    let mut capture_slices: Vec<&mut [Buffer]> = capture_bufs
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    let capture_opt = if any_capture {
                        Some(capture_slices.as_mut_slice())
                    } else {
                        None
                    };
                    model.forward_ragged_batch(
                        &queue,
                        &token_slices,
                        &mut kv_slices,
                        &mut hist_refs,
                        &start_positions,
                        capture_opt,
                    )
                };

                let main_cols = dspark_main_hidden_cols(&model.config.text_config);
                let mut post_err: Option<EngineError> = None;
                for (req_idx, ((item, mut st), snap)) in items
                    .iter()
                    .zip(states.into_iter())
                    .zip(layer_snaps.into_iter())
                    .enumerate()
                {
                    if forward_res.is_ok() && post_err.is_none() {
                        if mirror_dspark {
                            if let Err(err) =
                                flush_worker_pending_dspark(&mut model, &queue, &mut st)
                            {
                                post_err = Some(err);
                            }
                        }
                        append_token_history(&mut st.token_history, item.start_pos, &item.tokens);
                        let mut dspark_snap = None;
                        if post_err.is_none()
                            && want_capture_flags[req_idx]
                            && let Some(dspark_cache) = st.dspark_cache.as_mut()
                        {
                            let n_rows = item.tokens.len();
                            let hidden_ok = n_rows > 0
                                && !capture_bufs[req_idx].is_empty()
                                && hidden_cols == main_cols;
                            if hidden_ok && n_rows <= MAX_FUSED_VERIFY_ROWS {
                                st.pending_dspark = Some(PendingDSparkContext {
                                    hidden: capture_bufs[req_idx][0].clone(),
                                    start_pos: item.start_pos,
                                    total_rows: n_rows,
                                    kept_rows: n_rows,
                                });
                            } else if hidden_ok {
                                let pre_snap = if should_snaps[req_idx] {
                                    Some(snapshot_dspark_cache(dspark_cache, head_dim, n_rows))
                                } else {
                                    None
                                };
                                match append_dspark_context(
                                    &mut model,
                                    &queue,
                                    dspark_cache,
                                    &capture_bufs[req_idx][0],
                                    n_rows,
                                    hidden_cols,
                                    item.start_pos,
                                ) {
                                    Ok(()) => dspark_snap = pre_snap,
                                    Err(err) => post_err = Some(err),
                                }
                            }
                        }
                        if let Some(layers) = snap {
                            st.verify_snapshot = Some(WorkerVerifySnapshot {
                                start_pos: item.start_pos,
                                verify_len: item.tokens.len(),
                                layers,
                                dspark: dspark_snap,
                            });
                        }
                    }
                    sequences.insert(item.seq_id, st);
                }
                forward_res?;
                if let Some(err) = post_err {
                    return Err(err);
                }
            }
            StepCommand::DraftParallel {
                seq_id,
                anchor_token,
                draft_cap,
                temperature,
                top_k,
                top_p,
                min_p,
                is_stochastic,
                uniforms,
            } => {
                drain_queue(&queue, &mut tree_commit_in_flight)?;
                let draft_result = if dist.rank() == 1 && mirror_dspark && draft_cap > 0 {
                    if let Some(seq) = sequences.get_mut(&seq_id)
                        && let Some(cache) = seq.dspark_cache.as_mut()
                    {
                        let pending = seq
                            .pending_dspark
                            .take()
                            .filter(|p| p.kept_rows > 0);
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
                        } = &mut model;
                        if let Some(weights) = dspark.as_ref() {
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
                                .map(|p| (&p.hidden, p.kept_rows, p.start_pos));
                            let sampling = if is_stochastic {
                                Some((
                                    DSparkSamplingConfig {
                                        temperature,
                                        top_k,
                                        top_p,
                                        min_p,
                                    },
                                    uniforms.as_slice(),
                                ))
                            } else {
                                None
                            };
                            drafter.propose_single_stream(
                                &queue,
                                cache,
                                pending_ref,
                                anchor_token,
                                draft_cap,
                                sampling,
                                scratch,
                            )?
                        } else {
                            SingleStreamDraftResult::default()
                        }
                    } else {
                        SingleStreamDraftResult::default()
                    }
                } else {
                    SingleStreamDraftResult::default()
                };
                let encoded = encode_single_stream_draft_result(&draft_result);
                let _ = gather_draft_result_from_rank1(&dist, Some(&encoded))?;
            }
            StepCommand::TouchResidency => {
                drain_queue(&queue, &mut tree_commit_in_flight)?;
                model.touch_residency(&queue)?;
            }
            StepCommand::ReleasePrefillStaging => {
                model.release_prefill_staging();
            }
            StepCommand::Shutdown => {
                let _ = drain_queue(&queue, &mut tree_commit_in_flight);
                tracing::info!(rank = dist.rank(), "received Shutdown; worker loop exiting");
                return Ok(());
            }
            StepCommand::Ping { seq } => {
                let since_last_ms = last_heartbeat.elapsed().as_millis();
                last_heartbeat = Instant::now();
                tracing::trace!(
                    rank = dist.rank(),
                    seq,
                    since_last_ms,
                    "received Ping heartbeat; acknowledging via barrier"
                );
                if let Err(err) = dist.group.barrier() {
                    let _ = drain_queue(&queue, &mut tree_commit_in_flight);
                    if shutdown_requested(shutdown_flag) {
                        tracing::info!(
                            rank = dist.rank(),
                            "shutdown requested during Ping barrier; worker loop exiting cleanly"
                        );
                        return Ok(());
                    }
                    eprintln!(
                        "[bf-cluster] worker rank {} lost coordinator peer during Ping(seq={seq}) barrier ({err}); unwinding to release Metal residency",
                        dist.rank()
                    );
                    tracing::error!(
                        rank = dist.rank(),
                        seq,
                        error = %err,
                        "coordinator peer lost during Ping barrier"
                    );
                    return Err(err.into());
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bf_cache::ImageSpan;
    use bf_models::deepseek_v41::model::PrefillCedMode;
    use bf_models::deepseek_v41::{
        DistributedContext, ShardConfig, SingleStreamDraftResult, VisionImageInput,
    };
    use bf_rdma::InProcessGroup;

    use super::{
        RaggedBatchItem, StepCommand, broadcast_ping, broadcast_step_command,
        decode_single_stream_draft_result, encode_single_stream_draft_result,
        gather_draft_result_from_rank1, recv_step_command,
    };

    fn all_sample_commands() -> Vec<StepCommand> {
        vec![
            StepCommand::WarmupCompute,
            StepCommand::CreateSequence {
                seq_id: 42,
                max_seq_len: 131_072,
            },
            StepCommand::FreeSequence { seq_id: 42 },
            StepCommand::RollbackSequence {
                seq_id: 7,
                target_len: 128,
            },
            StepCommand::SavePrefixSnapshot {
                seq_id: 1,
                snapshot_id: 99,
                tokens: vec![10, 20, 30, 40],
                image_spans: vec![ImageSpan::new(1, 3, 0xDEAD_BEEF_CAFE_BABE)],
                base_snapshot_id: Some(55),
                shared_prefix_tokens: 64,
            },
            StepCommand::SavePrefixSnapshot {
                seq_id: 2,
                snapshot_id: 100,
                tokens: vec![1, 2],
                image_spans: Vec::new(),
                base_snapshot_id: None,
                shared_prefix_tokens: 0,
            },
            StepCommand::RestorePrefixSnapshot {
                seq_id: 3,
                snapshot_id: 99,
                image_spans: vec![
                    ImageSpan::new(1, 3, 0xDEAD_BEEF_CAFE_BABE),
                    ImageSpan::new(10, 14, 0x1234_5678_9ABC_DEF0),
                ],
            },
            StepCommand::EvictPrefixSnapshots {
                snapshot_ids: vec![11, 22, 33],
            },
            StepCommand::ClearPrefixSnapshots,
            // Minimal single-token decode (hot path)
            StepCommand::ForwardLinear {
                seq_id: 5,
                tokens: vec![12345],
                start_pos: 4096,
                last_logit_only: false,
                capture_dspark: true,
                ced_mode: PrefillCedMode::Off,
                next_tokens: None,
                images: Vec::new(),
            },
            // CED SkipDecoder + lookahead
            StepCommand::ForwardLinear {
                seq_id: 6,
                tokens: vec![1, 2, 3, 4, 5, 6],
                start_pos: 0,
                last_logit_only: true,
                capture_dspark: false,
                ced_mode: PrefillCedMode::SkipDecoder,
                next_tokens: Some(vec![7, 8, 9]),
                images: Vec::new(),
            },
            // Multimodal TailOnly prefill
            StepCommand::ForwardLinear {
                seq_id: 8,
                tokens: vec![100, 101, 102, 103, 104],
                start_pos: 0,
                last_logit_only: true,
                capture_dspark: true,
                ced_mode: PrefillCedMode::TailOnly,
                next_tokens: None,
                images: vec![VisionImageInput {
                    patches_bf16: vec![0x3F80, 0xBF80, 0x4000, 0x0000],
                    grid_h: 2,
                    grid_w: 2,
                    span_start: 1,
                    types: vec![0, 1, 2, 3],
                    content_hash: 0x0102_0304_0506_0708,
                }],
            },
            StepCommand::ForwardTreeVerify {
                seq_id: 9,
                tokens: vec![14, 77, 99, 150, 212, 33],
                parents: vec![-1, 0, 0, 1, 1, 2],
                depths: vec![0, 1, 1, 2, 2, 2],
                tree_mask: vec![0b1, 0b11, 0b101, 0b1011, 0b10011, 0b100101],
                start_pos: 23,
                capture_dspark: true,
            },
            StepCommand::CommitTreeWinningPath {
                seq_id: 9,
                winning_path: vec![0, 2, 5],
                winning_tokens: vec![14, 99, 33],
                start_pos: 23,
            },
            StepCommand::ForwardRaggedBatch {
                items: vec![
                    RaggedBatchItem {
                        seq_id: 10,
                        tokens: vec![61],
                        start_pos: 8,
                        capture_dspark: false,
                    },
                    RaggedBatchItem {
                        seq_id: 11,
                        tokens: vec![104, 222, 17],
                        start_pos: 12,
                        capture_dspark: true,
                    },
                ],
            },
            StepCommand::TouchResidency,
            StepCommand::ReleasePrefillStaging,
            StepCommand::Shutdown,
            StepCommand::Ping {
                seq: 0x0123_4567_89AB_CDEF,
            },
            StepCommand::DraftParallel {
                seq_id: 12,
                anchor_token: 4242,
                draft_cap: 7,
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                is_stochastic: false,
                uniforms: Vec::new(),
            },
            StepCommand::DraftParallel {
                seq_id: 13,
                anchor_token: 9001,
                draft_cap: 4,
                temperature: 0.8,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                is_stochastic: true,
                uniforms: vec![0.125, 0.375, 0.625, 0.875],
            },
        ]
    }

    #[test]
    fn step_command_binary_roundtrip_all_variants() {
        for cmd in all_sample_commands() {
            let encoded = cmd.encode();
            let decoded = StepCommand::decode(&encoded).expect("decode should succeed");
            assert_eq!(decoded, cmd);
        }
    }

    #[test]
    fn step_command_decode_hot_path_is_compact() {
        let decode1 = StepCommand::ForwardLinear {
            seq_id: 1,
            tokens: vec![42],
            start_pos: 100,
            last_logit_only: false,
            capture_dspark: true,
            ced_mode: PrefillCedMode::Off,
            next_tokens: None,
            images: Vec::new(),
        };
        assert_eq!(decode1.encode().len(), 26);

        let verify6 = StepCommand::ForwardLinear {
            seq_id: 1,
            tokens: vec![1, 2, 3, 4, 5, 6],
            start_pos: 100,
            last_logit_only: false,
            capture_dspark: true,
            ced_mode: PrefillCedMode::Off,
            next_tokens: None,
            images: Vec::new(),
        };
        assert_eq!(verify6.encode().len(), 46);
    }

    #[test]
    fn step_command_decode_rejects_malformed_frames() {
        assert!(StepCommand::decode(&[]).is_err());
        assert!(StepCommand::decode(&[255]).is_err());
        // Truncated CreateSequence
        assert!(StepCommand::decode(&[1, 0, 0, 0]).is_err());
        // Trailing bytes on Shutdown
        assert!(StepCommand::decode(&[14, 0]).is_err());
        // Invalid CED mode bits (3) in ForwardLinear
        let mut bad_ced = StepCommand::ForwardLinear {
            seq_id: 1,
            tokens: vec![1],
            start_pos: 0,
            last_logit_only: false,
            capture_dspark: false,
            ced_mode: PrefillCedMode::Off,
            next_tokens: None,
            images: Vec::new(),
        }
        .encode();
        bad_ced[17] |= 0b11 << 1;
        assert!(StepCommand::decode(&bad_ced).is_err());
    }

    #[test]
    fn single_stream_draft_result_binary_roundtrip() {
        let greedy = SingleStreamDraftResult {
            tokens: vec![101, 202, 303, 404, 505],
            confidences: vec![0.95, 0.88, 0.72, 0.61, 0.50],
            q_ids: Vec::new(),
            q_probs: Vec::new(),
        };
        let enc_g = encode_single_stream_draft_result(&greedy);
        assert_eq!(enc_g.len(), 12 + 5 * 4 + 5 * 4);
        assert_eq!(
            decode_single_stream_draft_result(&enc_g).expect("decode greedy"),
            greedy
        );

        let stochastic = SingleStreamDraftResult {
            tokens: vec![77, 88],
            confidences: vec![0.8, 0.7],
            q_ids: vec![vec![77, 78, 79], vec![88, 89]],
            q_probs: vec![vec![0.6, 0.3, 0.1], vec![0.75, 0.25]],
        };
        let enc_s = encode_single_stream_draft_result(&stochastic);
        assert_eq!(
            decode_single_stream_draft_result(&enc_s).expect("decode stochastic"),
            stochastic
        );

        let empty = SingleStreamDraftResult::default();
        let enc_e = encode_single_stream_draft_result(&empty);
        assert_eq!(
            decode_single_stream_draft_result(&enc_e).expect("decode empty"),
            empty
        );

        // Truncated & trailing bytes rejected.
        assert!(decode_single_stream_draft_result(&enc_g[..enc_g.len() - 1]).is_err());
        let mut extra = enc_g;
        extra.push(0);
        assert!(decode_single_stream_draft_result(&extra).is_err());
    }

    #[test]
    fn draft_parallel_command_and_gather_over_inproc_group() {
        let (g0, g1) = InProcessGroup::pair();
        let c0 = DistributedContext::new(ShardConfig::new(0, 2, 4, 8).unwrap(), Arc::new(g0))
            .unwrap();
        let c1 = DistributedContext::new(ShardConfig::new(1, 2, 4, 8).unwrap(), Arc::new(g1))
            .unwrap();
        let cmd = StepCommand::DraftParallel {
            seq_id: 99,
            anchor_token: 1234,
            draft_cap: 3,
            temperature: 0.7,
            top_k: 50,
            top_p: 0.9,
            min_p: 0.02,
            is_stochastic: true,
            uniforms: vec![0.1, 0.5, 0.9],
        };
        let expected_res = SingleStreamDraftResult {
            tokens: vec![555, 666, 777],
            confidences: vec![0.91, 0.82, 0.73],
            q_ids: vec![vec![555, 556], vec![666], vec![777, 778, 779]],
            q_probs: vec![vec![0.7, 0.3], vec![1.0], vec![0.5, 0.3, 0.2]],
        };
        let expected_cmd = cmd.clone();
        let worker_res = expected_res.clone();

        let worker = std::thread::spawn(move || {
            let received = recv_step_command(&c1).expect("worker recv DraftParallel");
            assert_eq!(received, expected_cmd);
            let encoded = encode_single_stream_draft_result(&worker_res);
            let gathered = gather_draft_result_from_rank1(&c1, Some(&encoded))
                .expect("worker gather send");
            assert!(gathered.is_none());
        });

        broadcast_step_command(&c0, &cmd).expect("rank0 broadcast DraftParallel");
        let gathered_bytes = gather_draft_result_from_rank1(&c0, None)
            .expect("rank0 gather recv")
            .expect("rank0 receives Some(bytes)");
        let decoded = decode_single_stream_draft_result(&gathered_bytes)
            .expect("rank0 decode draft result");
        assert_eq!(decoded, expected_res);
        worker.join().expect("worker join");
    }

    #[test]
    fn step_command_broadcast_over_inproc_group() {
        let (g0, g1) = InProcessGroup::pair();
        let c0 = DistributedContext::new(ShardConfig::new(0, 2, 4, 8).unwrap(), Arc::new(g0))
            .unwrap();
        let c1 = DistributedContext::new(ShardConfig::new(1, 2, 4, 8).unwrap(), Arc::new(g1))
            .unwrap();
        let commands = all_sample_commands();
        let expected = commands.clone();

        let worker = std::thread::spawn(move || {
            let mut received = Vec::with_capacity(expected.len());
            for _ in 0..expected.len() {
                received.push(recv_step_command(&c1).expect("recv command"));
            }
            received
        });

        for cmd in &commands {
            broadcast_step_command(&c0, cmd).expect("broadcast command");
        }
        let received = worker.join().expect("worker join");
        assert_eq!(received, commands);
    }

    #[test]
    fn step_command_ping_roundtrip_and_wire_size() {
        for seq in [0u64, 1, 42, 0xDEAD_BEEF_CAFE_BABE, u64::MAX] {
            let cmd = StepCommand::Ping { seq };
            let encoded = cmd.encode();
            assert_eq!(encoded.len(), 9, "Ping wire frame must be 1 + 8 = 9 bytes");
            assert_eq!(encoded[0], super::TAG_PING);
            let decoded = StepCommand::decode(&encoded).expect("decode Ping should succeed");
            assert_eq!(decoded, cmd);
        }
        // Truncated Ping frame rejected.
        assert!(StepCommand::decode(&[super::TAG_PING, 1, 2, 3]).is_err());
        // Trailing bytes on Ping frame rejected.
        let mut with_trailing = StepCommand::Ping { seq: 7 }.encode();
        with_trailing.push(0xFF);
        assert!(StepCommand::decode(&with_trailing).is_err());
    }

    #[test]
    fn broadcast_ping_acknowledges_over_inproc_group() {
        let (g0, g1) = InProcessGroup::pair();
        let c0 = DistributedContext::new(ShardConfig::new(0, 2, 4, 8).unwrap(), Arc::new(g0))
            .unwrap();
        let c1 = DistributedContext::new(ShardConfig::new(1, 2, 4, 8).unwrap(), Arc::new(g1))
            .unwrap();

        let worker = std::thread::spawn(move || {
            for expected_seq in [17u64, 18u64] {
                let cmd = recv_step_command(&c1).expect("recv ping");
                assert_eq!(cmd, StepCommand::Ping { seq: expected_seq });
                c1.group.barrier().expect("ack ping barrier");
            }
        });

        broadcast_ping(&c0, 17).expect("first ping should succeed");
        broadcast_ping(&c0, 18).expect("second ping should succeed");
        worker.join().expect("worker join");
    }

    #[test]
    fn broadcast_ping_propagates_peer_disconnect_on_barrier() {
        struct BarrierFailingGroup;
        impl bf_rdma::CollectiveGroup for BarrierFailingGroup {
            fn rank(&self) -> usize { 0 }
            fn world_size(&self) -> usize { 2 }
            fn backend_name(&self) -> &'static str { "mock" }
            fn num_rails(&self) -> usize { 1 }
            fn barrier(&self) -> bf_rdma::Result<()> {
                Err(bf_rdma::RdmaError::Disconnected)
            }
            fn broadcast_bytes(&self, _buf: &mut [u8], _root: usize) -> bf_rdma::Result<()> {
                Ok(())
            }
            fn all_gather_bytes(&self, _send: &[u8], _recv: &mut [u8]) -> bf_rdma::Result<()> {
                Ok(())
            }
            fn gather_to_rank0_bytes(
                &self,
                _send: &[u8],
                _recv: Option<&mut [u8]>,
            ) -> bf_rdma::Result<()> {
                Ok(())
            }
            fn exchange_peer_bytes(
                &self,
                _peer: usize,
                _send: &[u8],
                _recv: &mut [u8],
            ) -> bf_rdma::Result<()> {
                Ok(())
            }
            fn all_reduce_sum_bf16(&self, _data: &mut [u16]) -> bf_rdma::Result<()> { Ok(()) }
            fn all_reduce_sum_f32(&self, _data: &mut [f32]) -> bf_rdma::Result<()> { Ok(()) }
            fn all_reduce_max_f32(&self, _data: &mut [f32]) -> bf_rdma::Result<()> { Ok(()) }
        }

        let ctx = DistributedContext::new(
            ShardConfig::new(0, 2, 4, 8).unwrap(),
            Arc::new(BarrierFailingGroup),
        )
        .unwrap();
        let err = broadcast_ping(&ctx, 1).expect_err("ping must fail when peer barrier fails");
        assert!(
            matches!(err, crate::EngineError::Rdma(bf_rdma::RdmaError::Disconnected)),
            "unexpected error: {err:?}"
        );
    }
}
