//! Weight loading, configuration parsing, and lossless scale packing for Burger Factory.
//!
//! This crate owns the pure-host pieces of weight handling:
//! - [`config`]: serde model for DeepSeek V4.1 `config.json`.
//! - [`safetensors`]: low-overhead sharded `.safetensors` reader with positioned
//!   I/O and exact file byte ranges for `MTLIOCommandQueue`.
//! - [`packed_scales`]: lossless 3-bit per-row E8M0 routed-expert scale packing.

#![recursion_limit = "256"]

pub mod config;
pub mod packed_scales;
pub mod safetensors;

pub use config::{
    DeepSeekV41Config, DeepSeekV41TextConfig, EngramTableSpec, OmlxDeepSeekMeta,
    QuantModuleSpec, RopeScalingConfig,
};
pub use packed_scales::{pack_e8m0_rows, packed_cols, unpack_e8m0_rows};
pub use safetensors::{
    DType, FileByteRange, MappedTensor, SafetensorsStore, TensorInfo,
};

use std::path::PathBuf;
use thiserror::Error;

/// Errors produced by `bf-weights`.
#[derive(Debug, Error)]
pub enum WeightsError {
    /// A filesystem operation failed.
    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// `config.json` was not valid JSON for the expected schema.
    #[error("invalid config JSON in {path}: {source}")]
    ConfigJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    /// `model.safetensors.index.json` was not valid JSON.
    #[error("invalid safetensors index in {path}: {source}")]
    IndexJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    /// A safetensors shard header was malformed or truncated.
    #[error("invalid safetensors header in {path}: {message}")]
    InvalidHeader { path: PathBuf, message: String },

    /// The checkpoint has neither an index file nor a single `model.safetensors`.
    #[error("no safetensors checkpoint found in {0}")]
    MissingCheckpoint(PathBuf),

    /// A safetensors header declared a dtype this crate does not understand.
    #[error("unsupported safetensors dtype `{dtype}` for tensor `{tensor}`")]
    UnsupportedDType { tensor: String, dtype: String },

    /// The requested tensor is not present in the checkpoint.
    #[error("tensor not found: {0}")]
    TensorNotFound(String),

    /// Two shards declared the same tensor name.
    #[error("duplicate tensor name: {0}")]
    DuplicateTensor(String),

    /// A tensor's shape and byte length disagree with its dtype.
    #[error("invalid tensor metadata for `{tensor}`: {message}")]
    InvalidTensorMeta { tensor: String, message: String },

    /// A byte slice range lies outside the tensor.
    #[error(
        "slice out of bounds for tensor `{tensor}`: offset {offset}, len {len}, tensor len {tensor_len}"
    )]
    SliceOutOfBounds {
        tensor: String,
        offset: usize,
        len: usize,
        tensor_len: usize,
    },

    /// A tensor has no outer dimension to slice along.
    #[error("tensor `{tensor}` has no outer dimension")]
    NoOuterDimension { tensor: String },

    /// An outer slice index is out of range for the tensor's first dimension.
    #[error(
        "outer index {index} out of bounds for tensor `{tensor}` with {outer_len} slices"
    )]
    OuterIndexOutOfBounds {
        tensor: String,
        index: usize,
        outer_len: usize,
    },

    /// Lossless 3-bit packing cannot represent a row whose E8M0 span exceeds 7.
    #[error("lossless 3-bit E8M0 scale packing requires per-row span <= 7, row {row} has span {span}")]
    ScaleSpanExceeded { row: usize, span: usize },

    /// Invalid dimensions or buffer length for packed E8M0 scales.
    #[error("invalid packed scale dimensions: {0}")]
    InvalidScaleShape(String),

    /// A packed/unpacked scale buffer length did not match its dimensions.
    #[error("packed scale buffer length mismatch: {0}")]
    ScaleBufferLength(String),

    /// A Metal allocation or operation failed.
    #[error("Metal error: {0}")]
    Metal(#[from] bf_metal::MetalError),
}

/// Convenience result alias for `bf-weights` operations.
pub type Result<T> = std::result::Result<T, WeightsError>;
