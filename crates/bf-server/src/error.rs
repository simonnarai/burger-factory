//! HTTP error responses formatted for OpenAI and Anthropic clients.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;

/// OpenAI-style error response envelope (with additive `detail` for FastAPI/oMLX clients).
#[derive(Debug, Clone, Serialize)]
pub struct OpenAiErrorEnvelope {
    pub error: OpenAiErrorBody,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// Anthropic-style error response envelope.
#[derive(Debug, Clone, Serialize)]
pub struct AnthropicErrorEnvelope {
    #[serde(rename = "type")]
    pub envelope_type: String,
    pub error: AnthropicErrorBody,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicErrorBody {
    #[serde(rename = "type")]
    pub error_type: String,
    pub message: String,
}

/// Unified HTTP API error returned by route handlers.
#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub error_type: String,
    pub message: String,
    pub code: Option<String>,
    pub anthropic_format: bool,
}

impl ApiError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error".to_string(),
            message: message.into(),
            code: Some("invalid_request".to_string()),
            anthropic_format: false,
        }
    }

    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            error_type: "authentication_error".to_string(),
            message: message.into(),
            code: Some("invalid_api_key".to_string()),
            anthropic_format: false,
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            error_type: "not_found_error".to_string(),
            message: message.into(),
            code: Some("not_found".to_string()),
            anthropic_format: false,
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            error_type: "server_error".to_string(),
            message: message.into(),
            code: Some("internal_error".to_string()),
            anthropic_format: false,
        }
    }

    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_IMPLEMENTED,
            error_type: "not_implemented_error".to_string(),
            message: message.into(),
            code: Some("not_implemented".to_string()),
            anthropic_format: false,
        }
    }

    pub fn from_backend(err: anyhow::Error) -> Self {
        let msg = err.to_string();
        let lower = msg.to_ascii_lowercase();
        if lower.contains("not supported") || lower.contains("not implemented") {
            Self::not_implemented(msg)
        } else if lower.contains("not found") || lower.contains("unknown model") {
            Self::not_found(msg)
        } else if lower.contains("model not loaded")
            || lower.contains("invalid")
            || lower.contains("bad request")
        {
            Self::bad_request(msg)
        } else {
            Self::internal(msg)
        }
    }

    pub fn into_anthropic(mut self) -> Self {
        self.anthropic_format = true;
        if self.error_type == "server_error" {
            self.error_type = "api_error".to_string();
        }
        self
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        if self.anthropic_format {
            let body = AnthropicErrorEnvelope {
                envelope_type: "error".to_string(),
                error: AnthropicErrorBody {
                    error_type: self.error_type,
                    message: self.message,
                },
            };
            (self.status, Json(body)).into_response()
        } else {
            let detail = self.message.clone();
            let body = OpenAiErrorEnvelope {
                error: OpenAiErrorBody {
                    message: self.message,
                    error_type: self.error_type,
                    code: self.code,
                },
                detail: Some(detail),
            };
            (self.status, Json(body)).into_response()
        }
    }
}
