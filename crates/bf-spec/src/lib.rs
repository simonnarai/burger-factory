//! `bf-spec` — speculative decoding algorithms for Burger Factory.
//!
//! Pure-host reference implementations:
//! - [`confidence`]: online `Calibrator`, latency-slope estimator, DSpark Algorithm 1
//!   depth planning, and EMA per-depth fallback.
//! - [`block_verify`]: exact Sun et al. (ICML 2024) block-level draft verification.
//! - [`tree_verify`]: dynamic draft-tree structure, greedy walk, and exact SpecInfer
//!   without-replacement stochastic residual verification.
//! - [`context_copy`]: rolling suffix-match verbatim context-copy proposer.
//! - [`batch_budget`]: ragged multi-request `confidence_head` row-budget planner.

pub mod batch_budget;
pub mod block_verify;
pub mod confidence;
pub mod context_copy;
pub mod tree_verify;

pub use batch_budget::{
    BATCH_BASE_MS, BATCH_CT3_SLOPE_MS, BATCH_CT3_STEP_MS, BATCH_SLOPE_MS, BatchCostModel,
    COPY_MAX_ROWS, MAX_BATCH, NORMAL_MAX_ROWS, RequestDraftCandidate, plan_ragged_depths,
};
pub use block_verify::{
    BlockVerifyDecision, BlockVerifyOutcome, SparseDraftQ, SparseTargetP, SupportTargetP,
    compute_prefix_ratios, compute_residual, decide_accept_len, exact_accept_distribution,
    normalized_draft_q_row, sample_sparse_categorical, stop_cond_prob, verify_block_exact,
    verify_block_exact_from_support, verify_block_exact_sparse,
};
pub use confidence::{
    BINS, Calibrator, DEFAULT_COST_SLOPE, DEFAULT_MISS_EMA_ALPHA,
    DEFAULT_MISS_SLOPE_CAP, DEFAULT_MISS_SLOPE_PER_EXPERT,
    DEFAULT_OFFLOAD_BASE_SLOPE, EMA_ALPHA, EMA_INITIAL, EmaDepthFallback, LIMIT,
    LatencySlopeEstimator, MissAwareDepthTracker, PRIOR, plan_depth,
};
pub use context_copy::{
    ContextCopyProposer, DEFAULT_MAX_COPY, DEFAULT_MIN_MATCH,
    DEFAULT_MISSES_BEFORE_QUIET, DEFAULT_NARROW_COPY, DEFAULT_QUIET_CYCLES,
    DEFAULT_SPEC_MIN_MATCH, DEFAULT_WIDE_MATCH, MAX_VERIFY_ROWS,
};
pub use tree_verify::{
    DraftTree, FreeSiblingTreeConfig, TreeSupportDecision, build_free_sibling_tree,
    build_free_sibling_tree_sampled, decide_tree_stochastic_from_support, verify_tree_greedy,
    verify_tree_stochastic, verify_tree_stochastic_sparse,
};

use thiserror::Error;

/// Errors produced by `bf-spec`.
#[derive(Debug, Error)]
pub enum SpecError {
    /// An argument or configuration value was invalid.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Two arrays or distributions had incompatible dimensions.
    #[error("dimension mismatch: {0}")]
    DimensionMismatch(String),

    /// A draft tree violated a structural invariant.
    #[error("invalid draft tree: {0}")]
    InvalidDraftTree(String),

    /// A probability distribution was malformed (non-finite or negative mass).
    #[error("invalid probability distribution: {0}")]
    InvalidDistribution(String),
}

/// Convenience result alias for `bf-spec` operations.
pub type Result<T> = std::result::Result<T, SpecError>;
