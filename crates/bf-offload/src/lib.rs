//! `bf-offload` — static-arena MoE expert slot management and Engram hot-row caching.
//!
//! This crate owns the pure-host offload bookkeeping used by DeepSeek V4.1 `oQ4e`:
//! - [`expert_pool`]: exact MXFP4 + packed 3-bit E8M0 scale layout math, UMA residency
//!   planning, deterministic CLOCK/LFU slot allocation with peer lending, persistent
//!   residency profiles, and `MTLIOCommandQueue`-driven layer expert pools.
//! - [`engram_cache`]: bit-exact DeepSeek V4.1 N-gram hashing (matching `engram.py`)
//!   and a 4-way set-associative CLOCK/LFU cache of 264-byte Engram rows.

pub mod engram_cache;
pub mod expert_pool;
pub mod prefill_staging;

pub use engram_cache::{
    CacheStats, EngramHasher, EngramPrefetchJob, EngramRowCache, ENGRAM_ROW_BYTES,
    ENGRAM_SCALE_BYTES, ENGRAM_WEIGHT_BYTES, ENGRAM_WAYS,
};
pub use expert_pool::{
    AdmissionResolvePlan, DEFAULT_LEND_MIN_SLOTS_PER_LAYER, DEFAULT_LIVE_REBALANCE_INTERVAL_SECS,
    DEFAULT_LIVE_REBALANCE_MAX_SHIFT, DEFAULT_LIVE_REBALANCE_MAX_TOTAL_MOVED,
    DEFAULT_LIVE_REBALANCE_MIN_MISSES, ExpertFileRanges, ExpertHotness, ExpertLayout,
    ExpertTensorNames, LayerExpertPool, LayerResidencyProfile, LiveRebalanceConfig,
    LiveRebalanceController, LiveRebalancePlan, MemoryBudget, MissSlot, PendingResidentMissLoad,
    ResidencyPlan, ResidencyProfile, ResizePoolOutcome, ResizeSlotPlan, ResolvePlan, SlotTable,
    compute_lend_shrink_capacities, compute_lend_shrink_capacities_concentrated,
    compute_restore_capacities, rebalance_layer_capacities,
};
pub use prefill_staging::{
    DEFAULT_DECODE_PROBATION_SLOTS, DEFAULT_PREFILL_BANK_SLOTS, ExpertFileRangesSource,
    PrefillStagingPool, StagingBank,
};

use std::path::PathBuf;
use thiserror::Error;

/// Errors produced by `bf-offload`.
#[derive(Debug, Error)]
pub enum OffloadError {
    /// A filesystem operation failed.
    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// An underlying `bf-weights` operation failed.
    #[error("weights error: {0}")]
    Weights(#[from] bf_weights::WeightsError),

    /// An underlying `bf-metal` operation failed.
    #[error("Metal error: {0}")]
    Metal(#[from] bf_metal::MetalError),

    /// A JSON profile file could not be decoded or encoded.
    #[error("invalid JSON in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    /// An argument or configuration was invalid.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// An `IoCommandQueue` load referenced a shard with no open `IoFileHandle`.
    #[error("missing I/O file handle for shard {0}")]
    MissingIoFile(PathBuf),

    /// A slot index exceeded the pool's maximum capacity.
    #[error("slot {slot} out of range for capacity {capacity}")]
    SlotOutOfRange { slot: usize, capacity: usize },

    /// A destination buffer could not hold a slot write.
    #[error(
        "buffer too small for slot write: need {needed} bytes at offset {offset}, have {available} bytes"
    )]
    BufferTooSmall {
        offset: usize,
        needed: usize,
        available: usize,
    },
}

/// Convenience result alias for `bf-offload` operations.
pub type Result<T> = std::result::Result<T, OffloadError>;
