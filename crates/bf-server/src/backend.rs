//! Decoupled async [`InferenceBackend`] trait, request/event types, and [`mock::MockBackend`].

use std::pin::Pin;

use anyhow::Result;
use bf_tokenizer::{ReasoningEffort, ThinkingMode};
use crate::types::{
    AudioTranscriptionRequest, AudioTranscriptionResult, ModelLifecycleResponse, RawImageInput,
};
use futures::future::BoxFuture;
use futures::stream::Stream;
use serde::{Deserialize, Serialize};

/// Boxed asynchronous stream of [`TokenEvent`] items produced by a backend generation call.
pub type TokenStream = Pin<Box<dyn Stream<Item = TokenEvent> + Send>>;

/// Normalized generation parameters passed from HTTP handlers to [`InferenceBackend::generate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationParams {
    pub model: String,
    pub prompt: String,
    /// Decoded image inputs in exact prompt order.
    #[serde(default)]
    pub images: Vec<RawImageInput>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub stop: Vec<String>,
    pub seed: Option<u64>,
    pub stream: bool,
    pub thinking_mode: ThinkingMode,
    pub reasoning_effort: ReasoningEffort,
    pub thought_prefilled: bool,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            model: String::new(),
            prompt: String::new(),
            images: Vec::new(),
            max_tokens: 4096,
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            stop: Vec::new(),
            seed: None,
            stream: false,
            thinking_mode: ThinkingMode::Thinking,
            reasoning_effort: ReasoningEffort::High,
            thought_prefilled: true,
        }
    }
}

/// Events yielded by [`InferenceBackend::generate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TokenEvent {
    Delta {
        text: String,
        token_id: Option<u32>,
    },
    Finished {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        prompt_tps: f64,
        generation_tps: f64,
    },
    Error(String),
}

/// OpenAI-compatible model metadata entry returned by `/v1/models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

impl ModelInfo {
    pub fn new(id: impl Into<String>, created: u64, owned_by: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            object: "model".to_string(),
            created,
            owned_by: owned_by.into(),
        }
    }
}

/// Model residency and runtime status entry returned by `/v1/models/status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelStatusEntry {
    pub id: String,
    pub loaded: bool,
    pub model_path: Option<String>,
    pub memory_gb: f64,
    pub residency: Option<f64>,
    pub context_length: usize,
    pub active_requests: usize,
    /// Optional engine classification (`"vlm"` or `"audio_stt"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_type: Option<String>,
    /// True while weights are actively loading.
    #[serde(default)]
    pub is_loading: bool,
    /// Expert pool memory currently lent to a co-resident model (GiB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lent_gb: Option<f64>,
}

/// oMLX-compatible engine pool summary embedded in `/health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnginePoolHealth {
    pub loaded_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_ceiling: Option<u64>,
    pub current_model_memory: u64,
}

/// Server health summary returned by `GET /health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerHealth {
    pub status: String,
    pub engine: String,
    pub version: String,
    pub uptime_secs: u64,
    pub loaded_models: Vec<String>,
    pub active_requests: usize,
    #[serde(default)]
    pub models_loading: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ceiling_bytes: Option<u64>,
    #[serde(default)]
    pub model_memory_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_pool: Option<EnginePoolHealth>,
}

/// Detailed server status and session telemetry returned by `GET /api/status`.
///
/// Matches the oMLX `/api/status` contract (`loaded_models`, `model_memory_max`,
/// `model_memory_used`, `active_requests`, `models_loading`,
/// `avg_generation_tps`, `avg_prefill_tps`, `uptime_seconds`, `version`,
/// `default_model`) and includes Burger Factory native telemetry counters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerStatus {
    pub status: String,
    pub engine: String,
    pub version: String,
    pub uptime_seconds: u64,
    pub uptime_secs: u64,
    pub loaded_models: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    pub active_requests: usize,
    pub models_loading: usize,
    pub model_memory_used: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_memory_max: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_generation_tps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_prefill_tps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_generation_tps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_prefill_tps: Option<f64>,
    pub total_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_new_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_cache_hit_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_tok_per_cycle: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_accept_rate: Option<f64>,
    pub context_length: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residency: Option<f64>,
    pub lent_bytes: u64,
}

/// One active decoding request in `GET /admin/api/activity`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratingRequestActivity {
    pub request_id: String,
    pub generated_tokens: usize,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub max_tokens: usize,
    pub elapsed_secs: f64,
    pub speed: f64,
}

/// One active prefilling request in `GET /admin/api/activity`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefillingRequestActivity {
    pub request_id: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub processed_tokens: usize,
    pub total_tokens: usize,
    pub elapsed_secs: f64,
    pub speed: f64,
}

/// One queued/waiting request in `GET /admin/api/activity`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaitingRequestActivity {
    pub request_id: String,
    pub queue_position: usize,
}

/// Per-model live request breakdown in `GET /admin/api/activity`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelActivity {
    pub model_id: String,
    pub generating: Vec<GeneratingRequestActivity>,
    pub prefilling: Vec<PrefillingRequestActivity>,
    pub waiting: Vec<WaitingRequestActivity>,
}

/// Wrapper matching oMLX's `active_models.models` payload shape.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ActiveModelsActivity {
    pub models: Vec<ModelActivity>,
}

/// Real-time per-request activity feed returned by `GET /admin/api/activity`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ServerActivity {
    pub active_models: ActiveModelsActivity,
}

/// Async inference engine abstraction implemented by `bf-engine` (or [`mock::MockBackend`]).
pub trait InferenceBackend: Send + Sync + 'static {
    fn generate(&self, req: GenerationParams) -> BoxFuture<'_, Result<TokenStream>>;

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>>>;

    fn models_status(&self) -> BoxFuture<'_, Result<Vec<ModelStatusEntry>>>;

    fn load_model(&self, model_id: &str) -> BoxFuture<'_, Result<ModelStatusEntry>>;

    fn unload_model(&self, model_id: &str) -> BoxFuture<'_, Result<()>>;

    /// Lifecycle-aware load hook returning oMLX-compatible `{ status, model_id, message }`.
    /// Defaults to delegating to [`Self::load_model`].
    fn load_model_lifecycle(
        &self,
        model_id: &str,
    ) -> BoxFuture<'_, Result<ModelLifecycleResponse>> {
        let model_id = model_id.to_string();
        Box::pin(async move {
            let entry = self.load_model(&model_id).await?;
            Ok(ModelLifecycleResponse {
                status: "loaded".to_string(),
                model_id: entry.id,
                message: format!("Loaded {model_id}"),
            })
        })
    }

    /// Lifecycle-aware unload hook returning oMLX-compatible `{ status, model_id, message }`.
    /// Defaults to delegating to [`Self::unload_model`].
    fn unload_model_lifecycle(
        &self,
        model_id: &str,
    ) -> BoxFuture<'_, Result<ModelLifecycleResponse>> {
        let model_id = model_id.to_string();
        Box::pin(async move {
            self.unload_model(&model_id).await?;
            Ok(ModelLifecycleResponse {
                status: "ok".to_string(),
                model_id: model_id.clone(),
                message: format!("Unloaded {model_id}"),
            })
        })
    }

    /// Speech-to-text transcription hook for `POST /v1/audio/transcriptions`.
    /// Defaults to returning a "not supported" error (mapped to HTTP 501).
    fn transcribe_audio(
        &self,
        _req: AudioTranscriptionRequest,
    ) -> BoxFuture<'_, Result<AudioTranscriptionResult>> {
        Box::pin(async move {
            Err(anyhow::anyhow!(
                "audio transcription is not supported by this backend"
            ))
        })
    }

    fn health(&self) -> BoxFuture<'_, Result<ServerHealth>>;

    /// Detailed server status and session telemetry for `GET /api/status`.
    fn server_status(&self) -> BoxFuture<'_, Result<ServerStatus>> {
        Box::pin(async move {
            let health = self.health().await?;
            let entries = self.models_status().await.unwrap_or_default();
            let primary = entries
                .iter()
                .find(|e| health.loaded_models.first().is_some_and(|id| id == &e.id))
                .or_else(|| entries.first());
            let gib = (1u64 << 30) as f64;
            let lent_bytes = entries
                .iter()
                .filter_map(|e| e.lent_gb)
                .map(|gb| (gb.max(0.0) * gib).round() as u64)
                .fold(0u64, u64::saturating_add);
            Ok(ServerStatus {
                status: health.status,
                engine: health.engine,
                version: health.version,
                uptime_seconds: health.uptime_secs,
                uptime_secs: health.uptime_secs,
                default_model: primary.map(|e| e.id.clone()),
                loaded_models: health.loaded_models,
                active_requests: health.active_requests,
                models_loading: health.models_loading,
                model_memory_used: health.model_memory_bytes,
                model_memory_max: health.ceiling_bytes,
                avg_generation_tps: None,
                avg_prefill_tps: None,
                last_generation_tps: None,
                last_prefill_tps: None,
                total_requests: 0,
                total_prompt_tokens: 0,
                total_cached_tokens: 0,
                total_new_prompt_tokens: 0,
                total_completion_tokens: 0,
                prefix_cache_hit_rate: None,
                spec_tok_per_cycle: None,
                spec_accept_rate: None,
                context_length: primary.map(|e| e.context_length).unwrap_or(0),
                residency: primary.and_then(|e| e.residency),
                lent_bytes,
            })
        })
    }

    /// Real-time per-request activity feed for `GET /admin/api/activity`.
    fn activity(&self) -> BoxFuture<'_, Result<ServerActivity>> {
        Box::pin(async move { Ok(ServerActivity::default()) })
    }

    fn tokenize(
        &self,
        model_id: &str,
        text: &str,
        add_special_tokens: bool,
    ) -> BoxFuture<'_, Result<Vec<u32>>>;

    fn detokenize(&self, model_id: &str, tokens: &[u32]) -> BoxFuture<'_, Result<String>>;
}

/// Configurable in-memory mock backend for integration tests and CLI dry-runs.
pub mod mock {
    use std::collections::VecDeque;
    use std::sync::{Arc, RwLock};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use anyhow::{anyhow, Result};
    use bf_tokenizer::{
        format_tool_calls_dsml, FormattedToolCall, EOS_TOKEN, THINK_END, THINK_START,
    };
    use futures::future::BoxFuture;

    use super::{
        AudioTranscriptionRequest, AudioTranscriptionResult, EnginePoolHealth, GenerationParams,
        InferenceBackend, ModelInfo, ModelLifecycleResponse, ModelStatusEntry, ServerActivity,
        ServerHealth, TokenEvent, TokenStream,
    };

    const MOCK_BOS_TOKEN_ID: u32 = 100_000;

    /// Scripted generation output emitted by [`MockBackend`].
    #[derive(Debug, Clone)]
    pub struct MockResponse {
        pub chunks: Vec<String>,
        pub finish_reason: String,
        pub prompt_tokens: Option<usize>,
        pub cached_tokens: usize,
        pub prompt_tps: f64,
        pub generation_tps: f64,
        pub error: Option<String>,
    }

    impl Default for MockResponse {
        fn default() -> Self {
            Self::text("Hello from Burger Factory!")
        }
    }

    impl MockResponse {
        /// Plain text response without thinking or tool calls.
        pub fn text(text: impl Into<String>) -> Self {
            Self {
                chunks: vec![text.into()],
                finish_reason: "stop".to_string(),
                prompt_tokens: None,
                cached_tokens: 0,
                prompt_tps: 5200.0,
                generation_tps: 160.0,
                error: None,
            }
        }

        /// Thinking + answer response built exclusively from `bf_tokenizer` markers.
        pub fn thinking_and_text(
            thought: &str,
            answer: &str,
            thought_prefilled: bool,
        ) -> Self {
            let full = if thought_prefilled {
                format!("{thought}{THINK_END}{answer}")
            } else {
                format!("{THINK_START}{thought}{THINK_END}{answer}")
            };
            Self::text(full)
        }

        /// Thinking + optional prose + DSML tool calls built exclusively from `bf_tokenizer` helpers.
        pub fn thinking_text_and_tools(
            thought: &str,
            answer: &str,
            tool_calls: &[FormattedToolCall],
            thought_prefilled: bool,
        ) -> Self {
            let mut full = String::new();
            if !thought.is_empty() {
                if !thought_prefilled {
                    full.push_str(THINK_START);
                }
                full.push_str(thought);
                full.push_str(THINK_END);
            } else if thought_prefilled {
                full.push_str(THINK_END);
            }
            if !answer.is_empty() {
                full.push_str(answer);
            }
            if !tool_calls.is_empty() {
                full.push_str(&format_tool_calls_dsml(tool_calls));
            }
            full.push_str(EOS_TOKEN);
            Self::text(full)
        }

        /// Emit a `TokenEvent::Error` mid-stream.
        pub fn error(message: impl Into<String>) -> Self {
            Self {
                chunks: Vec::new(),
                finish_reason: "stop".to_string(),
                prompt_tokens: None,
                cached_tokens: 0,
                prompt_tps: 0.0,
                generation_tps: 0.0,
                error: Some(message.into()),
            }
        }

        /// Split the current response payload into UTF-8 chunks of at most `max_chars` chars each.
        pub fn with_chunk_size(mut self, max_chars: usize) -> Self {
            if max_chars == 0 {
                return self;
            }
            let joined: String = self.chunks.concat();
            let mut chunks = Vec::new();
            let mut current = String::new();
            let mut count = 0usize;
            for ch in joined.chars() {
                current.push(ch);
                count += 1;
                if count >= max_chars {
                    chunks.push(std::mem::take(&mut current));
                    count = 0;
                }
            }
            if !current.is_empty() {
                chunks.push(current);
            }
            self.chunks = chunks;
            self
        }

        pub fn with_finish_reason(mut self, reason: impl Into<String>) -> Self {
            self.finish_reason = reason.into();
            self
        }

        pub fn with_cached_tokens(mut self, cached_tokens: usize) -> Self {
            self.cached_tokens = cached_tokens;
            self
        }

        pub fn with_prompt_tokens(mut self, prompt_tokens: usize) -> Self {
            self.prompt_tokens = Some(prompt_tokens);
            self
        }
    }

    #[derive(Debug, Clone)]
    struct MockModelRecord {
        info: ModelInfo,
        status: ModelStatusEntry,
        loaded_memory_gb: f64,
        loaded_residency: Option<f64>,
    }

    #[derive(Debug)]
    struct MockState {
        models: Vec<MockModelRecord>,
        default_response: MockResponse,
        queued_responses: VecDeque<MockResponse>,
        recorded_requests: Vec<GenerationParams>,
        default_transcription: Option<AudioTranscriptionResult>,
        recorded_transcriptions: Vec<AudioTranscriptionRequest>,
        ceiling_bytes: Option<u64>,
        activity: ServerActivity,
    }

    /// Thread-safe mock implementation of [`InferenceBackend`].
    #[derive(Debug, Clone)]
    pub struct MockBackend {
        started_at: Instant,
        state: Arc<RwLock<MockState>>,
    }

    impl Default for MockBackend {
        fn default() -> Self {
            Self::new()
        }
    }

    impl MockBackend {
        /// Create a mock backend pre-populated with a default loaded `DeepSeek-V4.1-Flash` model.
        pub fn new() -> Self {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let default_model = MockModelRecord {
                info: ModelInfo::new("DeepSeek-V4.1-Flash", now, "burger_factory"),
                status: ModelStatusEntry {
                    id: "DeepSeek-V4.1-Flash".to_string(),
                    loaded: true,
                    model_path: Some("/models/DeepSeek-V4.1-Flash".to_string()),
                    memory_gb: 142.5,
                    residency: Some(0.86),
                    context_length: 131_072,
                    active_requests: 0,
                    engine_type: Some("vlm".to_string()),
                    is_loading: false,
                    lent_gb: None,
                },
                loaded_memory_gb: 142.5,
                loaded_residency: Some(0.86),
            };
            Self {
                started_at: Instant::now(),
                state: Arc::new(RwLock::new(MockState {
                    models: vec![default_model],
                    default_response: MockResponse::default(),
                    queued_responses: VecDeque::new(),
                    recorded_requests: Vec::new(),
                    default_transcription: None,
                    recorded_transcriptions: Vec::new(),
                    ceiling_bytes: Some(256u64 * (1u64 << 30)),
                    activity: ServerActivity::default(),
                })),
            }
        }

        /// Override the mock Metal working-set ceiling reported in `/health` and `/api/status`.
        pub fn set_ceiling_bytes(&self, bytes: Option<u64>) -> &Self {
            let mut st = self.state.write().expect("mock lock poisoned");
            st.ceiling_bytes = bytes;
            self
        }

        /// Override the live activity snapshot returned by `GET /admin/api/activity`.
        pub fn set_activity(&self, activity: ServerActivity) -> &Self {
            let mut st = self.state.write().expect("mock lock poisoned");
            st.activity = activity;
            self
        }

        /// Add an additional model to the registry.
        pub fn add_model(
            &self,
            id: impl Into<String>,
            loaded: bool,
            memory_gb: f64,
            residency: Option<f64>,
            context_length: usize,
        ) -> &Self {
            let id = id.into();
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let mut st = self.state.write().expect("mock lock poisoned");
            st.models.push(MockModelRecord {
                info: ModelInfo::new(id.clone(), now, "burger_factory"),
                status: ModelStatusEntry {
                    id: id.clone(),
                    loaded,
                    model_path: Some(format!("/models/{id}")),
                    memory_gb: if loaded { memory_gb } else { 0.0 },
                    residency: if loaded { residency } else { None },
                    context_length,
                    active_requests: 0,
                    engine_type: Some("vlm".to_string()),
                    is_loading: false,
                    lent_gb: None,
                },
                loaded_memory_gb: memory_gb,
                loaded_residency: residency,
            });
            self
        }

        /// Add a speech-to-text model entry (`engine_type = "audio_stt"`) to the mock registry.
        pub fn add_stt_model(
            &self,
            id: impl Into<String>,
            loaded: bool,
            memory_gb: f64,
        ) -> &Self {
            let id = id.into();
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let mut st = self.state.write().expect("mock lock poisoned");
            st.models.push(MockModelRecord {
                info: ModelInfo::new(id.clone(), now, "burger_factory"),
                status: ModelStatusEntry {
                    id: id.clone(),
                    loaded,
                    model_path: Some(format!("/models/{id}")),
                    memory_gb: if loaded { memory_gb } else { 0.0 },
                    residency: None,
                    context_length: 262_144,
                    active_requests: 0,
                    engine_type: Some("audio_stt".to_string()),
                    is_loading: false,
                    lent_gb: None,
                },
                loaded_memory_gb: memory_gb,
                loaded_residency: None,
            });
            self
        }

        /// Configure the result returned by [`InferenceBackend::transcribe_audio`].
        pub fn set_default_transcription(&self, result: AudioTranscriptionResult) -> &Self {
            let mut st = self.state.write().expect("mock lock poisoned");
            st.default_transcription = Some(result);
            self
        }

        /// Return all recorded [`AudioTranscriptionRequest`] calls received so far.
        pub fn recorded_transcriptions(&self) -> Vec<AudioTranscriptionRequest> {
            self.state
                .read()
                .expect("mock lock poisoned")
                .recorded_transcriptions
                .clone()
        }

        /// Replace the fallback response used when the response queue is empty.
        pub fn set_default_response(&self, response: MockResponse) -> &Self {
            let mut st = self.state.write().expect("mock lock poisoned");
            st.default_response = response;
            self
        }

        /// Enqueue a response that will be consumed by the next [`InferenceBackend::generate`] call.
        pub fn push_response(&self, response: MockResponse) -> &Self {
            let mut st = self.state.write().expect("mock lock poisoned");
            st.queued_responses.push_back(response);
            self
        }

        /// Return all recorded [`GenerationParams`] received so far.
        pub fn recorded_requests(&self) -> Vec<GenerationParams> {
            self.state
                .read()
                .expect("mock lock poisoned")
                .recorded_requests
                .clone()
        }

        /// Return the most recent [`GenerationParams`] received, if any.
        pub fn last_request(&self) -> Option<GenerationParams> {
            self.state
                .read()
                .expect("mock lock poisoned")
                .recorded_requests
                .last()
                .cloned()
        }
    }

    impl InferenceBackend for MockBackend {
        fn generate(&self, req: GenerationParams) -> BoxFuture<'_, Result<TokenStream>> {
            Box::pin(async move {
                let response = {
                    let mut st = self.state.write().expect("mock lock poisoned");
                    st.recorded_requests.push(req.clone());
                    st.queued_responses
                        .pop_front()
                        .unwrap_or_else(|| st.default_response.clone())
                };

                let prompt_tokens = response
                    .prompt_tokens
                    .unwrap_or_else(|| req.prompt.len().max(1));

                let stream = async_stream::stream! {
                    if let Some(err) = response.error {
                        yield TokenEvent::Error(err);
                        return;
                    }

                    let mut completion_tokens = 0usize;
                    for (idx, chunk) in response.chunks.into_iter().enumerate() {
                        completion_tokens += 1;
                        yield TokenEvent::Delta {
                            text: chunk,
                            token_id: Some(idx as u32 + 1),
                        };
                    }

                    yield TokenEvent::Finished {
                        finish_reason: response.finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens: response.cached_tokens,
                        prompt_tps: response.prompt_tps,
                        generation_tps: response.generation_tps,
                    };
                };

                Ok(Box::pin(stream) as TokenStream)
            })
        }

        fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>>> {
            Box::pin(async move {
                let st = self.state.read().expect("mock lock poisoned");
                Ok(st.models.iter().map(|m| m.info.clone()).collect())
            })
        }

        fn models_status(&self) -> BoxFuture<'_, Result<Vec<ModelStatusEntry>>> {
            Box::pin(async move {
                let st = self.state.read().expect("mock lock poisoned");
                Ok(st.models.iter().map(|m| m.status.clone()).collect())
            })
        }

        fn load_model(&self, model_id: &str) -> BoxFuture<'_, Result<ModelStatusEntry>> {
            let model_id = model_id.to_string();
            Box::pin(async move {
                let mut st = self.state.write().expect("mock lock poisoned");
                let record = st
                    .models
                    .iter_mut()
                    .find(|m| m.status.id == model_id)
                    .ok_or_else(|| anyhow!("model not found: {model_id}"))?;
                record.status.loaded = true;
                record.status.memory_gb = record.loaded_memory_gb;
                record.status.residency = record.loaded_residency;
                Ok(record.status.clone())
            })
        }

        fn unload_model(&self, model_id: &str) -> BoxFuture<'_, Result<()>> {
            let model_id = model_id.to_string();
            Box::pin(async move {
                let mut st = self.state.write().expect("mock lock poisoned");
                let record = st
                    .models
                    .iter_mut()
                    .find(|m| m.status.id == model_id)
                    .ok_or_else(|| anyhow!("model not found: {model_id}"))?;
                if !record.status.loaded {
                    return Err(anyhow!("Model not loaded: {model_id}"));
                }
                record.status.loaded = false;
                record.status.memory_gb = 0.0;
                record.status.residency = None;
                Ok(())
            })
        }

        fn load_model_lifecycle(
            &self,
            model_id: &str,
        ) -> BoxFuture<'_, Result<ModelLifecycleResponse>> {
            let model_id = model_id.to_string();
            Box::pin(async move {
                let mut st = self.state.write().expect("mock lock poisoned");
                let record = st
                    .models
                    .iter_mut()
                    .find(|m| m.status.id == model_id)
                    .ok_or_else(|| anyhow!("model not found: {model_id}"))?;
                let was_loaded = record.status.loaded;
                record.status.loaded = true;
                record.status.memory_gb = record.loaded_memory_gb;
                record.status.residency = record.loaded_residency;
                let message = if was_loaded {
                    format!("Already loaded: {model_id}")
                } else {
                    format!("Loaded {model_id}")
                };
                Ok(ModelLifecycleResponse {
                    status: "loaded".to_string(),
                    model_id,
                    message,
                })
            })
        }

        fn unload_model_lifecycle(
            &self,
            model_id: &str,
        ) -> BoxFuture<'_, Result<ModelLifecycleResponse>> {
            let model_id = model_id.to_string();
            Box::pin(async move {
                self.unload_model(&model_id).await?;
                Ok(ModelLifecycleResponse {
                    status: "ok".to_string(),
                    model_id: model_id.clone(),
                    message: format!("Unloaded {model_id}"),
                })
            })
        }

        fn transcribe_audio(
            &self,
            req: AudioTranscriptionRequest,
        ) -> BoxFuture<'_, Result<AudioTranscriptionResult>> {
            Box::pin(async move {
                let mut st = self.state.write().expect("mock lock poisoned");
                let has_stt_model = st
                    .models
                    .iter()
                    .any(|m| m.status.engine_type.as_deref() == Some("audio_stt"));
                if st.default_transcription.is_none() && !has_stt_model {
                    return Err(anyhow!(
                        "audio transcription is not supported by this backend"
                    ));
                }
                if !req.model.is_empty() {
                    let record = st
                        .models
                        .iter_mut()
                        .find(|m| m.status.id == req.model)
                        .ok_or_else(|| anyhow!("model not found: {}", req.model))?;
                    record.status.loaded = true;
                    record.status.memory_gb = record.loaded_memory_gb;
                }
                st.recorded_transcriptions.push(req.clone());
                let mut result = st.default_transcription.clone().unwrap_or_else(|| {
                    AudioTranscriptionResult {
                        text: "mock transcript".to_string(),
                        language: req.language.clone().or_else(|| Some("en".to_string())),
                        duration: Some(1.0),
                        segments: Vec::new(),
                        words: None,
                    }
                });
                if result.language.is_none() {
                    result.language = req.language;
                }
                Ok(result)
            })
        }

        fn health(&self) -> BoxFuture<'_, Result<ServerHealth>> {
            Box::pin(async move {
                let st = self.state.read().expect("mock lock poisoned");
                let loaded_models: Vec<String> = st
                    .models
                    .iter()
                    .filter(|m| m.status.loaded)
                    .map(|m| m.status.id.clone())
                    .collect();
                let active_requests = st.models.iter().map(|m| m.status.active_requests).sum();
                let models_loading = st.models.iter().filter(|m| m.status.is_loading).count();
                let gib = (1u64 << 30) as f64;
                let model_memory_bytes: u64 = st
                    .models
                    .iter()
                    .filter(|m| m.status.loaded)
                    .map(|m| (m.status.memory_gb.max(0.0) * gib).round() as u64)
                    .fold(0u64, u64::saturating_add);
                let engine_pool = Some(EnginePoolHealth {
                    loaded_count: loaded_models.len(),
                    final_ceiling: st.ceiling_bytes,
                    current_model_memory: model_memory_bytes,
                });
                Ok(ServerHealth {
                    status: "ok".to_string(),
                    engine: "burger_factory".to_string(),
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    uptime_secs: self.started_at.elapsed().as_secs(),
                    loaded_models,
                    active_requests,
                    models_loading,
                    ceiling_bytes: st.ceiling_bytes,
                    model_memory_bytes,
                    engine_pool,
                })
            })
        }

        fn activity(&self) -> BoxFuture<'_, Result<ServerActivity>> {
            Box::pin(async move {
                let st = self.state.read().expect("mock lock poisoned");
                Ok(st.activity.clone())
            })
        }

        fn tokenize(
            &self,
            _model_id: &str,
            text: &str,
            add_special_tokens: bool,
        ) -> BoxFuture<'_, Result<Vec<u32>>> {
            let text = text.to_string();
            Box::pin(async move {
                let mut tokens = Vec::with_capacity(text.len() + usize::from(add_special_tokens));
                if add_special_tokens {
                    tokens.push(MOCK_BOS_TOKEN_ID);
                }
                for byte in text.as_bytes() {
                    tokens.push(u32::from(*byte));
                }
                Ok(tokens)
            })
        }

        fn detokenize(&self, _model_id: &str, tokens: &[u32]) -> BoxFuture<'_, Result<String>> {
            let tokens = tokens.to_vec();
            Box::pin(async move {
                let bytes: Vec<u8> = tokens
                    .into_iter()
                    .filter(|&id| id != MOCK_BOS_TOKEN_ID && id <= u32::from(u8::MAX))
                    .map(|id| id as u8)
                    .collect();
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            })
        }
    }
}
