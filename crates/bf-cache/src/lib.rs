//! `bf-cache` — Burger Factory prefix cache and vision feature cache.
//!
//! This crate provides:
//! - [`RadixPrefixTree`]: an in-RAM radix prefix tree keyed by deterministic
//!   64-bit content hashes, with vision image-span boundary protection, pinning,
//!   LRU leaf eviction, and SSD cold-tier descriptors.
//! - [`SsdBlockStore`]: atomic, checksummed on-disk storage for spilled prefix
//!   blocks with mtime-based budget pruning.
//! - [`VisionFeatureCache`]: a content-hashed per-image vision embedding cache
//!   with bounded in-RAM LRU and optional SSD write-through persistence.

pub mod radix;
pub mod ssd_tier;
pub mod vision_cache;

use thiserror::Error;

/// Errors produced by `bf-cache`.
#[derive(Debug, Error)]
pub enum CacheError {
    /// Filesystem I/O error.
    #[error("cache I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// A block token slice was empty or longer than the configured block size.
    #[error("invalid block token length: got {got}, expected 1..={max}")]
    InvalidBlockSize { got: usize, max: usize },

    /// The parent key passed to `insert_block` is not present in the tree.
    #[error("parent block {0} not found")]
    ParentNotFound(BlockKey),

    /// A vision feature or serialized feature payload was malformed.
    #[error("invalid vision feature: {0}")]
    InvalidVisionFeature(String),

    /// A destination Metal buffer was too small for a block payload.
    #[error(
        "buffer too small: need {needed} bytes at offset {offset}, buffer length is {len}"
    )]
    BufferTooSmall {
        offset: usize,
        needed: usize,
        len: usize,
    },
}

/// Convenience result alias for `bf-cache` operations.
pub type Result<T> = std::result::Result<T, CacheError>;

pub use radix::{
    BlockKey, CacheTier, EvictedBlock, ImageSpan, PrefixMatch, RadixNode, RadixPrefixTree,
    RadixStats, SlotId, image_hash_for_block,
};
pub use ssd_tier::SsdBlockStore;
pub use vision_cache::{FeatureDtype, VisionCacheStats, VisionFeature, VisionFeatureCache};

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Unique temporary directory that removes itself on drop.
    pub(crate) struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        pub(crate) fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "bf-cache-{label}-{pid}-{nanos}-{id}"
            ));
            std::fs::create_dir_all(&path).expect("create temporary test directory");
            Self { path }
        }

        pub(crate) fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}
