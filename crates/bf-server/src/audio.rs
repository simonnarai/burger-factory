//! OpenAI / oMLX-compatible audio transcription endpoint (`POST /v1/audio/transcriptions`).

use axum::extract::{Multipart, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;

use crate::error::ApiError;
use crate::types::AudioTranscriptionRequest;
use crate::AppState;

/// Maximum request body size for `/v1/audio/transcriptions` (512 MiB).
pub const MAX_AUDIO_BODY_BYTES: usize = 512 * 1024 * 1024;

fn parse_bool_flag(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "true" | "1" | "yes" | "on"
    )
}

fn validate_response_format(raw: &str) -> Result<String, ApiError> {
    let normalized = raw.trim().to_ascii_lowercase();
    let fmt = if normalized.is_empty() {
        "json".to_string()
    } else {
        normalized
    };
    match fmt.as_str() {
        "json" | "diarized_json" | "verbose_json" | "text" => Ok(fmt),
        other => Err(ApiError::bad_request(format!(
            "unsupported response_format: {other} (expected json, diarized_json, verbose_json, or text)"
        ))),
    }
}

/// `POST /v1/audio/transcriptions`
///
/// Accepts `multipart/form-data` matching OpenAI / oMLX / Transcriber clients:
/// - `file` (required binary audio payload)
/// - `model` (optional when a single STT model is discovered)
/// - `response_format` (`"json"` default, `"diarized_json"`, `"verbose_json"`, `"text"`)
/// - `word_timestamps` (`"true"`/`"1"`/`"yes"`)
/// - `timestamp_granularities[]` (`"word"` enables `word_timestamps`)
/// - `prompt`, `language`, `max_tokens`, `temperature`
pub async fn transcriptions(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Response, ApiError> {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut model = String::new();
    let mut response_format = "json".to_string();
    let mut word_timestamps = false;
    let mut prompt: Option<String> = None;
    let mut language: Option<String> = None;
    let mut max_tokens: Option<usize> = None;
    let mut temperature: Option<f32> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|err| ApiError::bad_request(format!("invalid multipart payload: {err}")))?
    {
        let Some(name) = field.name().map(str::to_string) else {
            continue;
        };
        match name.as_str() {
            "file" => {
                if let Some(fname) = field.file_name() {
                    let trimmed = fname.trim();
                    if !trimmed.is_empty() {
                        filename = Some(trimmed.to_string());
                    }
                }
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|err| ApiError::bad_request(format!("failed reading audio file field: {err}")))?;
                audio_bytes = Some(bytes.to_vec());
            }
            "model" => {
                let text = field
                    .text()
                    .await
                    .map_err(|err| ApiError::bad_request(format!("invalid 'model' field: {err}")))?;
                model = text.trim().to_string();
            }
            "response_format" => {
                let text = field.text().await.map_err(|err| {
                    ApiError::bad_request(format!("invalid 'response_format' field: {err}"))
                })?;
                response_format = validate_response_format(&text)?;
            }
            "word_timestamps" => {
                let text = field.text().await.map_err(|err| {
                    ApiError::bad_request(format!("invalid 'word_timestamps' field: {err}"))
                })?;
                if parse_bool_flag(&text) {
                    word_timestamps = true;
                }
            }
            "timestamp_granularities[]" | "timestamp_granularities" => {
                let text = field.text().await.map_err(|err| {
                    ApiError::bad_request(format!(
                        "invalid 'timestamp_granularities' field: {err}"
                    ))
                })?;
                if text.trim().eq_ignore_ascii_case("word") {
                    word_timestamps = true;
                }
            }
            "prompt" => {
                let text = field.text().await.map_err(|err| {
                    ApiError::bad_request(format!("invalid 'prompt' field: {err}"))
                })?;
                if !text.is_empty() {
                    prompt = Some(text);
                }
            }
            "language" => {
                let text = field.text().await.map_err(|err| {
                    ApiError::bad_request(format!("invalid 'language' field: {err}"))
                })?;
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    language = Some(trimmed.to_string());
                }
            }
            "max_tokens" => {
                let text = field.text().await.map_err(|err| {
                    ApiError::bad_request(format!("invalid 'max_tokens' field: {err}"))
                })?;
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let parsed = trimmed.parse::<usize>().map_err(|_| {
                        ApiError::bad_request(format!("invalid 'max_tokens' integer: {trimmed}"))
                    })?;
                    if parsed == 0 {
                        return Err(ApiError::bad_request("'max_tokens' must be greater than 0"));
                    }
                    max_tokens = Some(parsed);
                }
            }
            "temperature" => {
                let text = field.text().await.map_err(|err| {
                    ApiError::bad_request(format!("invalid 'temperature' field: {err}"))
                })?;
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let parsed = trimmed.parse::<f32>().map_err(|_| {
                        ApiError::bad_request(format!("invalid 'temperature' float: {trimmed}"))
                    })?;
                    if !parsed.is_finite() || parsed < 0.0 {
                        return Err(ApiError::bad_request(
                            "'temperature' must be a finite non-negative number",
                        ));
                    }
                    temperature = Some(parsed);
                }
            }
            _ => {
                // Ignore unknown optional form fields for OpenAI client forward-compatibility.
            }
        }
    }

    let audio_bytes = audio_bytes
        .filter(|b| !b.is_empty())
        .ok_or_else(|| ApiError::bad_request("missing or empty 'file' field"))?;

    let is_text = response_format == "text";
    let req = AudioTranscriptionRequest {
        audio_bytes,
        filename,
        model,
        response_format,
        word_timestamps,
        prompt,
        language,
        max_tokens,
        temperature,
    };

    let result = state
        .backend
        .transcribe_audio(req)
        .await
        .map_err(ApiError::from_backend)?;

    if is_text {
        Ok((
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            result.text,
        )
            .into_response())
    } else {
        Ok(Json(result).into_response())
    }
}
