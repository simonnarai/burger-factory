//! `bf-engine` — inference runtime for Burger Factory.
//!
//! Modules:
//! - [`sampling`]: deterministic/stochastic token sampling.
//! - [`scheduler`]: continuous batching scheduler with prefix-cache pinning.
//! - [`spec_runner`]: speculative decoding controller (DSpark, context copy,
//!   Sun et al. block verification, and dynamic tree verification).
//! - [`prefix_kv`]: bounded-RAM LRU prefix-cache snapshots of KV, Engram, and
//!   DSpark state.
//! - [`runner`]: `ModelBackend` trait, Metal-backed `DeepSeekV41Runner`, and
//!   the continuous batching `InferenceEngine`.
//! - [`multimodal`]: image preprocessing/placeholder expansion and
//!   multimodal prompt preparation helpers.
//! - [`distributed`]: Rank 0 -> Rank 1..N `StepCommand` binary RPC codec and
//!   distributed worker loop for multi-node TP+EP inference.

pub mod distributed;
pub mod multimodal;
pub mod prefix_kv;
pub mod runner;
pub mod sampling;
pub mod scheduler;
pub mod spec_runner;

use thiserror::Error;

pub use distributed::{
    RaggedBatchItem, StepCommand, broadcast_step_command, recv_step_command,
    run_distributed_worker_loop,
};

pub use runner::{
    DeepSeekV41Runner, Engine, EngineTelemetrySink, GenerationDelta, GenerationResult,
    GenerationStats, InferenceEngine, ModelBackend, ModelRunner,
};
pub use multimodal::{
    DEFAULT_PREPARED_IMAGE_CACHE_MAX_BYTES, DEFAULT_PREPARED_IMAGE_CACHE_MAX_ENTRIES,
    PreparedImageCache, PreparedImageCacheStats, PreparedMultimodalPrompt,
    image_spans_for_prepared, prepare_multimodal_prompt,
    prepare_multimodal_prompt_cached, vision_image_inputs,
};
pub use bf_cache::ImageSpan;
pub use bf_models::deepseek_v41::VisionImageInput;
pub use prefix_kv::{
    DEFAULT_PREFIX_CACHE_MB, DSparkCacheSnapshot, KV_PAGE_COMP_ROWS, KvPage,
    LayerKvCaptureParts, LayerKvSnapshot, PREFIX_BLOCK_TOKENS, PagedKvBuffer,
    PrefixKvSnapshot, PrefixKvStats, PrefixKvStore, block_aligned_len,
    budget_mb_from_env_value, common_safe_prefix_len, comp_row_bytes, hash_tokens,
    image_spans_for_prefix, prefix_cache_budget_bytes_from_env,
};
pub use sampling::{Rng, SamplingParams, logits_to_probs, sample_greedy, sample_token};
pub use scheduler::{
    BatchPlan, ContinuousScheduler, DecodeSlice, FinishReason, PrefillSlice, RequestId,
    RequestState, ScheduledRequest, SchedulerConfig,
};
pub use spec_runner::{
    DraftProposal, DraftStep, SpecConfig, SpecController, SpecResult, SpecRoundResult,
    SpecStats, VerifyStep, build_linear_tree, build_linear_tree_with_probs,
};

/// Errors produced by `bf-engine`.
#[derive(Debug, Error)]
pub enum EngineError {
    /// A request id was not present in the scheduler or backend cache.
    #[error("request {0} not found")]
    RequestNotFound(RequestId),

    /// A request argument was invalid.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// Generation failed or a backend returned an error for a request.
    #[error("generation error: {0}")]
    Generation(String),

    /// A backend operation failed.
    #[error("backend error: {0}")]
    Backend(String),

    /// An underlying `anyhow` error.
    #[error(transparent)]
    Anyhow(#[from] anyhow::Error),

    /// A `bf-metal` error.
    #[error(transparent)]
    Metal(#[from] bf_metal::MetalError),

    /// A `bf-cache` error.
    #[error(transparent)]
    Cache(#[from] bf_cache::CacheError),

    /// A `bf-weights` error.
    #[error(transparent)]
    Weights(#[from] bf_weights::WeightsError),

    /// A `bf-offload` error.
    #[error(transparent)]
    Offload(#[from] bf_offload::OffloadError),

    /// A `bf-spec` error.
    #[error(transparent)]
    Spec(#[from] bf_spec::SpecError),

    /// A `bf-tokenizer` error.
    #[error(transparent)]
    Tokenizer(#[from] bf_tokenizer::TokenizerError),

    /// A `bf-rdma` collective/transport error.
    #[error(transparent)]
    Rdma(#[from] bf_rdma::RdmaError),

    /// A filesystem I/O error.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `bf-engine` operations.
pub type Result<T> = std::result::Result<T, EngineError>;
