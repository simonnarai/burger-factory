//! `bf-server` — Axum 0.8 OpenAI + Anthropic + oMLX-compatible HTTP & SSE server for Burger Factory.

pub mod anthropic;
pub mod audio;
pub mod auth;
pub mod backend;
pub mod error;
pub mod openai;
pub mod types;

use std::sync::Arc;

use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

pub use audio::MAX_AUDIO_BODY_BYTES;
pub use auth::AuthConfig;
pub use backend::mock::{MockBackend, MockResponse};
pub use backend::{
    ActiveModelsActivity, EnginePoolHealth, GeneratingRequestActivity, GenerationParams,
    InferenceBackend, ModelActivity, ModelInfo, ModelStatusEntry, PrefillingRequestActivity,
    ServerActivity, ServerHealth, ServerStatus, TokenEvent, TokenStream, WaitingRequestActivity,
};
pub use error::ApiError;
pub use types::{
    AudioSegment, AudioTranscriptionRequest, AudioTranscriptionResult, AudioWord,
    ModelLifecycleResponse, RawImageInput,
};

/// Configuration for [`serve`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub auth: AuthConfig,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8001,
            auth: AuthConfig::none(),
        }
    }
}

impl ServerConfig {
    /// Construct a default config (`127.0.0.1:8001`) loading auth via [`AuthConfig::from_omlx_default`].
    pub fn with_omlx_auth() -> Self {
        Self {
            auth: AuthConfig::from_omlx_default(),
            ..Self::default()
        }
    }
}

/// Shared Axum application state.
#[derive(Clone)]
pub struct AppState {
    pub backend: Arc<dyn InferenceBackend>,
    pub auth: AuthConfig,
}

async fn health_handler(State(state): State<AppState>) -> Result<Json<ServerHealth>, ApiError> {
    let health = state
        .backend
        .health()
        .await
        .map_err(ApiError::from_backend)?;
    Ok(Json(health))
}

async fn status_handler(State(state): State<AppState>) -> Result<Json<ServerStatus>, ApiError> {
    let status = state
        .backend
        .server_status()
        .await
        .map_err(ApiError::from_backend)?;
    Ok(Json(status))
}

async fn activity_handler(State(state): State<AppState>) -> Result<Json<ServerActivity>, ApiError> {
    let activity = state
        .backend
        .activity()
        .await
        .map_err(ApiError::from_backend)?;
    Ok(Json(activity))
}

/// Build the complete Axum router with OpenAI, Anthropic, oMLX admin/status, and tokenization routes.
pub fn build_router(state: AppState) -> Router {
    let auth_cfg = state.auth.clone();

    Router::new()
        // Health, status, and live activity telemetry
        .route("/health", get(health_handler))
        .route("/api/status", get(status_handler))
        .route("/admin/api/activity", get(activity_handler))
        // OpenAI / oMLX model management
        .route("/v1/models", get(openai::list_models))
        .route("/v1/models/status", get(openai::models_status))
        .route("/v1/models/{model_id}/load", post(openai::load_model))
        .route("/v1/models/{model_id}/unload", post(openai::unload_model))
        .route(
            "/admin/api/models/{model_id}/load",
            post(openai::load_model),
        )
        .route(
            "/admin/api/models/{model_id}/unload",
            post(openai::unload_model),
        )
        // OpenAI inference
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/completions", post(openai::completions))
        .route(
            "/v1/audio/transcriptions",
            post(audio::transcriptions)
                .layer(DefaultBodyLimit::max(audio::MAX_AUDIO_BODY_BYTES)),
        )
        // Anthropic Messages API
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        // Tokenization
        .route("/v1/tokenize", post(openai::tokenize))
        .route("/tokenize", post(openai::tokenize))
        .route("/v1/detokenize", post(openai::detokenize))
        .route("/detokenize", post(openai::detokenize))
        .with_state(state)
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(axum::middleware::from_fn_with_state(
            auth_cfg,
            auth::auth_middleware,
        ))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
}

/// Start serving HTTP/SSE requests on `config.host:config.port`.
pub async fn serve(config: ServerConfig, backend: Arc<dyn InferenceBackend>) -> Result<()> {
    let addr = format!("{}:{}", config.host, config.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind bf-server on {addr}"))?;

    tracing::info!(
        host = %config.host,
        port = config.port,
        auth_enabled = config.auth.api_key.is_some(),
        "Burger Factory bf-server listening"
    );

    let app = build_router(AppState {
        backend,
        auth: config.auth,
    });
    axum::serve(listener, app)
        .await
        .context("bf-server exited with error")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode, header};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    #[tokio::test]
    async fn large_json_request_body_is_not_rejected_with_413() {
        let app = build_router(AppState {
            backend: Arc::new(MockBackend::new()),
            auth: AuthConfig::none(),
        });
        let content = "x".repeat(3 * 1024 * 1024);
        let body = serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": content}],
            "stream": false
        })
        .to_string();
        assert!(body.len() > 2 * 1024 * 1024);

        let response = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_ne!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(response.status(), StatusCode::OK);
        let _ = response.into_body().collect().await.unwrap();
    }
}
