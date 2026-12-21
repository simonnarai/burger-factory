//! Shared request and response types for multimodal, audio STT, and model lifecycle APIs.

use serde::{Deserialize, Serialize};

/// Raw decoded image bytes collected from a multimodal API request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawImageInput {
    /// Declared media type (for example `image/png`), when known.
    #[serde(default)]
    pub media_type: Option<String>,
    /// Raw encoded image bytes (PNG/JPEG/WEBP/GIF).
    #[serde(default)]
    pub data: Vec<u8>,
}

impl RawImageInput {
    /// Construct a new raw image input record.
    pub fn new(media_type: Option<String>, data: Vec<u8>) -> Self {
        Self { media_type, data }
    }
}

/// Normalized multipart request passed to [`crate::InferenceBackend::transcribe_audio`].
#[derive(Debug, Clone, Default)]
pub struct AudioTranscriptionRequest {
    pub audio_bytes: Vec<u8>,
    pub filename: Option<String>,
    pub model: String,
    /// `"json"`, `"diarized_json"`, `"verbose_json"`, or `"text"`.
    pub response_format: String,
    pub word_timestamps: bool,
    pub prompt: Option<String>,
    pub language: Option<String>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
}

/// Word-level timestamp entry compatible with OpenAI, oMLX, and Transcriber responses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// Segment or speaker-turn entry compatible with OpenAI, oMLX, and Transcriber responses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<AudioWord>>,
}

/// Transcription result returned by [`crate::InferenceBackend::transcribe_audio`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioTranscriptionResult {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    #[serde(default)]
    pub segments: Vec<AudioSegment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<AudioWord>>,
}

/// oMLX-compatible model lifecycle response for `/load` and `/unload` endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelLifecycleResponse {
    pub status: String,
    pub model_id: String,
    pub message: String,
}
