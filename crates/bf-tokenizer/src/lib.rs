//! Tokenizer, Engram vocabulary compression, DeepSeek V4.1 chat templating,
//! and streaming output parsing for Burger Factory.
//!
//! Modules:
//! - [`tokenizer`]: `BfTokenizer` wrapper around HuggingFace `tokenizers` and
//!   UTF-8 safe [`StreamingDetokenizer`].
//! - [`engram_map`]: DeepSeek V4.1 Engram compressed vocabulary builder.
//! - [`chat_template`]: DeepSeek V4.1 prompt formatter (thinking, effort, DSML tools).
//! - [`output_parser`]: Streaming state machine for `<think>...</think>` and DSML tool calls.

pub mod chat_template;
pub mod engram_map;
pub mod output_parser;
pub mod tokenizer;
pub mod vision;

pub use chat_template::{
    ASSISTANT_TOKEN, BOS_TOKEN, ChatMessage, ChatRole, EOS_TOKEN, FormattedToolCall,
    ReasoningEffort, THINK_END, THINK_START, TOOL_CALL_END, TOOL_CALL_START, TOOL_INVOKE_CLOSE,
    TOOL_INVOKE_OPEN_PREFIX, TOOL_PARAM_CLOSE, TOOL_PARAM_OPEN_PREFIX, ThinkingMode,
    ToolDefinition, USER_TOKEN, format_deepseek_v41_prompt, format_tool_calls_dsml,
    is_thought_prefilled,
};
pub use engram_map::{build_engram_token_map, normalize_engram_text};
pub use output_parser::{
    DeepSeekV41OutputParser, FinalizeResult, ParsedDelta, ParsedToolCall, ParserState,
};
pub use tokenizer::{BfTokenizer, StreamingDetokenizer};
pub use vision::{
    IMAGE_PLACEHOLDER, IMAGE_SANITIZE_REPLACEMENT, PreparedImage, VisionPreprocessConfig,
    data_uri_media_type, decode_and_prepare_image, decode_data_uri_or_base64,
    expand_image_tokens, llm_grid, num_image_tokens, plan_image_grid,
    sanitize_image_placeholders,
};

use std::path::PathBuf;
use thiserror::Error;

/// Errors produced by `bf-tokenizer`.
#[derive(Debug, Error)]
pub enum TokenizerError {
    /// A filesystem operation failed.
    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// A JSON configuration file could not be parsed.
    #[error("invalid JSON{}: {source}", path.as_ref().map(|p| format!(" in {}", p.display())).unwrap_or_default())]
    Json {
        path: Option<PathBuf>,
        #[source]
        source: serde_json::Error,
    },

    /// Underlying `tokenizers` crate returned an error.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Invalid tokenizer configuration or special token metadata.
    #[error("invalid tokenizer config: {0}")]
    InvalidConfig(String),

    /// Image decoding or vision preprocessing failed.
    #[error("vision preprocessing error: {0}")]
    Vision(String),
}

/// Convenience result alias for `bf-tokenizer` operations.
pub type Result<T> = std::result::Result<T, TokenizerError>;
