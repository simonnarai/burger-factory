//! OpenAI-compatible HTTP and SSE endpoints plus oMLX model-status/load/unload and tokenize APIs.

use std::convert::Infallible;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{Path, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use bf_tokenizer::{
    IMAGE_PLACEHOLDER, is_thought_prefilled, sanitize_image_placeholders, ChatMessage,
    ChatRole, DeepSeekV41OutputParser, FormattedToolCall, ReasoningEffort, ThinkingMode,
};
use bf_tokenizer::chat_template::{
    format_deepseek_v41_prompt_ordered, register_prompt_spans, OrderedJson,
    OrderedToolDefinition,
};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::backend::{GenerationParams, ModelInfo, ModelStatusEntry, TokenEvent};
use crate::error::ApiError;
use crate::types::RawImageInput;
use crate::AppState;

const DEFAULT_TOP_P: f32 = 1.0;
const DEFAULT_MAX_TOKENS: usize = 32_768;
const DEFAULT_THINKING_MAX_TOKENS: usize = 65_536;
const DEFAULT_THINKING_MAX_TOKENS_MAX_EFFORT: usize = 131_072;
const STRICT_THINKING_SAMPLING_ENV: &str = "BF_DEEPSEEK_STRICT_THINKING_SAMPLING";

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn new_id(prefix: &str) -> String {
    format!("{prefix}{}", Uuid::new_v4().simple())
}

// ---------------------------------------------------------------------------
// Request / Response Types — Chat Completions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<OpenAiMessage>,
    #[serde(default)]
    pub tools: Option<Vec<OpenAiTool>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    pub thinking: Option<OpenAiThinkingConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub drop_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

/// DeepSeek official top-level `thinking` request field (`{"type": "enabled"|"disabled"}`).
#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiThinkingConfig {
    #[serde(rename = "type")]
    pub thinking_type: String,
}

impl OpenAiThinkingConfig {
    /// Map DeepSeek's `thinking.type` value to a thinking-enabled toggle.
    fn enabled(&self) -> Option<bool> {
        match self.thinking_type.trim().to_ascii_lowercase().as_str() {
            "enabled" => Some(true),
            "disabled" => Some(false),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::Single(s) => vec![s],
            StopParam::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<OpenAiContent>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OpenAiContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

impl OpenAiContent {
    fn into_text_and_images(
        self,
        images: &mut Vec<RawImageInput>,
    ) -> Result<String, ApiError> {
        match self {
            OpenAiContent::Text(s) => Ok(sanitize_image_placeholders(&s)),
            OpenAiContent::Parts(parts) => {
                let mut out = String::new();
                for part in parts {
                    match part.part_type.as_str() {
                        "text" | "input_text" => {
                            if let Some(text) = part.text {
                                out.push_str(&sanitize_image_placeholders(&text));
                            }
                        }
                        "image_url" | "input_image" => {
                            let url = part.image_url_string().ok_or_else(|| {
                                ApiError::bad_request(
                                    "image content part is missing 'image_url'/'url'",
                                )
                            })?;
                            let image = decode_image_url_to_input(&url)?;
                            images.push(image);
                            out.push_str(IMAGE_PLACEHOLDER);
                        }
                        _ => {
                            if let Some(text) = part.text {
                                out.push_str(&sanitize_image_placeholders(&text));
                            }
                        }
                    }
                }
                Ok(out)
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OpenAiImageUrl {
    Url(String),
    Object {
        url: String,
        #[serde(default)]
        detail: Option<String>,
    },
}

impl OpenAiImageUrl {
    fn into_url(self) -> String {
        match self {
            OpenAiImageUrl::Url(url) => url,
            OpenAiImageUrl::Object { url, .. } => url,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiContentPart {
    #[serde(rename = "type")]
    pub part_type: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<OpenAiImageUrl>,
    #[serde(default)]
    pub url: Option<String>,
}

impl OpenAiContentPart {
    fn image_url_string(&self) -> Option<String> {
        self.image_url
            .clone()
            .map(OpenAiImageUrl::into_url)
            .or_else(|| self.url.clone())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiTool {
    #[serde(rename = "type", default = "default_function_type")]
    pub tool_type: String,
    pub function: OpenAiFunctionDef,
}

fn default_function_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpenAiFunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<OrderedJson>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: OpenAiFunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: UsageStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChoice {
    pub index: usize,
    pub message: ChatResponseMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatResponseMessage {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptTokensDetails,
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageStats>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunkChoice {
    pub index: usize,
    pub delta: ChatCompletionDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ChatCompletionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiToolCallDelta {
    pub index: usize,
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: &'static str,
    pub function: OpenAiFunctionCall,
}

// ---------------------------------------------------------------------------
// Request / Response Types — Legacy Completions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: CompletionPrompt,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub stop: Option<StopParam>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub echo: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum CompletionPrompt {
    Single(String),
    Multiple(Vec<String>),
}

impl CompletionPrompt {
    fn into_string(self) -> String {
        match self {
            CompletionPrompt::Single(s) => s,
            CompletionPrompt::Multiple(v) => v.join("\n"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: UsageStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionChoice {
    pub text: String,
    pub index: usize,
    pub logprobs: Option<Value>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageStats>,
}

// ---------------------------------------------------------------------------
// Request / Response Types — Models & Tokenization
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct ModelListResponse {
    pub object: &'static str,
    pub data: Vec<ModelInfo>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelsStatusResponse {
    pub models: Vec<ModelStatusEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelLoadResponse {
    pub status: String,
    pub model_id: String,
    pub message: String,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub entry: Option<ModelStatusEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelUnloadResponse {
    pub status: String,
    pub model_id: String,
    pub message: String,
    pub id: String,
    pub loaded: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizeRequest {
    pub model: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default = "default_true")]
    pub add_special_tokens: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenizeResponse {
    pub tokens: Vec<u32>,
    pub count: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DetokenizeRequest {
    pub model: String,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DetokenizeResponse {
    pub text: String,
}

// ---------------------------------------------------------------------------
// Conversion Helpers
// ---------------------------------------------------------------------------

fn parse_reasoning_effort(s: &str) -> Option<ReasoningEffort> {
    match s.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "disabled" => Some(ReasoningEffort::Off),
        "low" => Some(ReasoningEffort::Low),
        "medium" | "high" => Some(ReasoningEffort::High),
        "max" => Some(ReasoningEffort::Max),
        _ => None,
    }
}

fn parse_env_flag(value: Option<&str>) -> bool {
    matches!(
        value
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

fn strict_thinking_sampling_enabled() -> bool {
    parse_env_flag(std::env::var(STRICT_THINKING_SAMPLING_ENV).ok().as_deref())
}

/// Resolve effective `(temperature, top_p)` sampling parameters.
///
/// When strict DeepSeek thinking sampling is enabled and the request runs in
/// thinking mode, ignore client sampling overrides and pin `temperature = 1.0`
/// and `top_p = 1.0` to match the hosted DeepSeek thinking endpoint.
fn resolve_sampling_params(
    thinking_mode: ThinkingMode,
    temperature: Option<f32>,
    top_p: Option<f32>,
    strict_thinking_sampling: bool,
) -> (f32, f32) {
    if strict_thinking_sampling && thinking_mode == ThinkingMode::Thinking {
        (1.0, 1.0)
    } else {
        (temperature.unwrap_or(1.0), top_p.unwrap_or(DEFAULT_TOP_P))
    }
}

fn default_max_tokens_for(
    thinking_mode: ThinkingMode,
    reasoning_effort: ReasoningEffort,
) -> usize {
    match (thinking_mode, reasoning_effort) {
        (ThinkingMode::Thinking, ReasoningEffort::Max) => DEFAULT_THINKING_MAX_TOKENS_MAX_EFFORT,
        (ThinkingMode::Thinking, _) => DEFAULT_THINKING_MAX_TOKENS,
        (ThinkingMode::Chat, _) => DEFAULT_MAX_TOKENS,
    }
}

fn resolve_thinking_config(req: &ChatCompletionRequest) -> (ThinkingMode, ReasoningEffort, bool) {
    let kwargs = req.chat_template_kwargs.as_ref();
    let effort_str = req
        .reasoning_effort
        .as_deref()
        .or_else(|| kwargs.and_then(|k| k.reasoning_effort.as_deref()));
    let parsed_effort = effort_str.and_then(parse_reasoning_effort);
    let enable_thinking = kwargs
        .and_then(|k| k.enable_thinking)
        .or_else(|| req.thinking.as_ref().and_then(OpenAiThinkingConfig::enabled));
    let drop_thinking = kwargs.and_then(|k| k.drop_thinking).unwrap_or(true);

    let (mode, effort) = match enable_thinking {
        Some(false) => (ThinkingMode::Chat, ReasoningEffort::Off),
        Some(true) => (
            ThinkingMode::Thinking,
            parsed_effort.unwrap_or(ReasoningEffort::High),
        ),
        None => match parsed_effort {
            Some(ReasoningEffort::Off) => (ThinkingMode::Chat, ReasoningEffort::Off),
            Some(eff) => (ThinkingMode::Thinking, eff),
            None => (ThinkingMode::Thinking, ReasoningEffort::High),
        },
    };

    (mode, effort, drop_thinking)
}

fn decode_image_url_to_input(url: &str) -> Result<RawImageInput, ApiError> {
    let media_type = bf_tokenizer::vision::data_uri_media_type(url);
    let data = bf_tokenizer::vision::decode_data_uri_or_base64(url)
        .map_err(|err| ApiError::bad_request(format!("invalid image input: {err}")))?;
    Ok(RawImageInput { media_type, data })
}

/// Returns `true` when `content` (already containing `IMAGE_PLACEHOLDER`
/// markers) is a synthetic OpenAI `role: "user"` bridge message injected by
/// harnesses such as `pi-ai` / `dsh` immediately after a `role: "tool"` result
/// because OpenAI's `/v1/chat/completions` wire format disallows `image_url`
/// inside `role: "tool"`.
fn is_synthetic_tool_image_bridge(content: &str) -> bool {
    let stripped = content.replace(IMAGE_PLACEHOLDER, "");
    let trimmed = stripped.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("Attached image(s) from tool result:")
}

fn convert_messages(
    messages: Vec<OpenAiMessage>,
) -> Result<(Vec<ChatMessage>, Vec<RawImageInput>), ApiError> {
    if messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut images = Vec::new();
    for msg in messages {
        let role = match msg.role.to_ascii_lowercase().as_str() {
            "system" | "developer" => ChatRole::System,
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            "tool" | "function" => ChatRole::Tool,
            other => {
                return Err(ApiError::bad_request(format!(
                    "unsupported message role: {other}"
                )));
            }
        };
        let images_before = images.len();
        let content = match msg.content {
            Some(content) => content.into_text_and_images(&mut images)?,
            None => String::new(),
        };
        let added_images = images.len() > images_before;
        if role == ChatRole::User
            && added_images
            && is_synthetic_tool_image_bridge(&content)
            && out
                .last()
                .map(|prev| prev.role == ChatRole::Tool)
                .unwrap_or(false)
        {
            if let Some(prev) = out.last_mut() {
                if !prev.content.is_empty() && !content.is_empty() {
                    prev.content.push('\n');
                }
                prev.content.push_str(&content);
            }
            continue;
        }
        let tool_calls = msg
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .map(|tc| FormattedToolCall {
                id: Some(tc.id),
                name: tc.function.name,
                arguments: tc.function.arguments,
            })
            .collect();
        out.push(ChatMessage {
            role,
            content,
            reasoning_content: msg
                .reasoning_content
                .map(|text| sanitize_image_placeholders(&text)),
            tool_calls,
            tool_call_id: msg.tool_call_id,
            name: msg.name,
        });
    }
    Ok((out, images))
}

fn convert_tools(
    tools: Option<Vec<OpenAiTool>>,
    tool_choice: Option<&Value>,
) -> Vec<OrderedToolDefinition> {
    if matches!(tool_choice, Some(Value::String(s)) if s.eq_ignore_ascii_case("none")) {
        return Vec::new();
    }
    tools
        .unwrap_or_default()
        .into_iter()
        .filter(|t| t.tool_type.eq_ignore_ascii_case("function"))
        .map(|t| OrderedToolDefinition {
            name: t.function.name,
            description: t.function.description,
            parameters: t.function.parameters,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Route Handlers
// ---------------------------------------------------------------------------

/// `POST /v1/chat/completions`
pub async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let (thinking_mode, reasoning_effort, drop_thinking) = resolve_thinking_config(&req);
    let thought_prefilled = is_thought_prefilled(thinking_mode, reasoning_effort);

    let (chat_messages, images) = convert_messages(req.messages)?;
    let tool_defs = convert_tools(req.tools, req.tool_choice.as_ref());
    let spanned_prompt = format_deepseek_v41_prompt_ordered(
        &chat_messages,
        &tool_defs,
        thinking_mode,
        reasoning_effort,
        drop_thinking,
    );
    let prompt = spanned_prompt.text.clone();
    register_prompt_spans(&prompt, &spanned_prompt.special_spans);

    let stream_flag = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or_else(|| default_max_tokens_for(thinking_mode, reasoning_effort));
    let (temperature, top_p) = resolve_sampling_params(
        thinking_mode,
        req.temperature,
        req.top_p,
        strict_thinking_sampling_enabled(),
    );

    let params = GenerationParams {
        model: req.model.clone(),
        prompt,
        images,
        max_tokens,
        temperature,
        top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        stop: req.stop.map(StopParam::into_vec).unwrap_or_default(),
        seed: req.seed,
        stream: stream_flag,
        thinking_mode,
        reasoning_effort,
        thought_prefilled,
    };

    let mut token_stream = state
        .backend
        .generate(params)
        .await
        .map_err(ApiError::from_backend)?;

    let completion_id = new_id("chatcmpl-");
    let created = unix_timestamp_secs();
    let model = req.model;

    if !stream_flag {
        let mut parser = DeepSeekV41OutputParser::new();
        if thought_prefilled {
            parser.notify_prefilled_thought();
        }

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut raw_finish_reason = "stop".to_string();

        while let Some(event) = token_stream.next().await {
            match event {
                TokenEvent::Delta { text, .. } => {
                    let delta = parser.push_text(&text);
                    reasoning.push_str(&delta.reasoning_delta);
                    content.push_str(&delta.content_delta);
                }
                TokenEvent::Finished {
                    finish_reason,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    cached_tokens: cached,
                    ..
                } => {
                    raw_finish_reason = finish_reason;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    cached_tokens = cached;
                    parser.notify_finish_reason(&raw_finish_reason);
                }
                TokenEvent::Error(msg) => {
                    return Err(ApiError::internal(msg));
                }
            }
        }

        let fin = parser.finalize();
        reasoning.push_str(&fin.reasoning_delta);
        content.push_str(&fin.content_delta);

        let tool_calls: Vec<OpenAiToolCall> = fin
            .tool_calls
            .into_iter()
            .map(|tc| OpenAiToolCall {
                id: new_id("call_"),
                call_type: "function".to_string(),
                function: OpenAiFunctionCall {
                    name: tc.name,
                    arguments: tc.arguments,
                },
            })
            .collect();

        let finish_reason = fin.finish_reason.unwrap_or(raw_finish_reason);
        let msg_content = if !content.is_empty() {
            Some(content)
        } else if !tool_calls.is_empty() {
            None
        } else {
            Some(String::new())
        };

        let resp = ChatCompletionResponse {
            id: completion_id,
            object: "chat.completion",
            created,
            model,
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatResponseMessage {
                    role: "assistant",
                    content: msg_content,
                    reasoning_content: if reasoning.is_empty() {
                        None
                    } else {
                        Some(reasoning)
                    },
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                },
                finish_reason,
            }],
            usage: UsageStats {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                prompt_tokens_details: PromptTokensDetails { cached_tokens },
            },
        };

        return Ok(Json(resp).into_response());
    }

    // Streaming SSE response
    let sse_stream = async_stream::stream! {
        let mut parser = DeepSeekV41OutputParser::new();
        if thought_prefilled {
            parser.notify_prefilled_thought();
        }

        // Initial assistant role chunk.
        let role_chunk = ChatCompletionChunk {
            id: completion_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model.clone(),
            choices: vec![ChatCompletionChunkChoice {
                index: 0,
                delta: ChatCompletionDelta {
                    role: Some("assistant"),
                    ..Default::default()
                },
                finish_reason: None,
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&role_chunk) {
            yield Ok::<Event, Infallible>(Event::default().data(json));
        }

        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut raw_finish_reason = "stop".to_string();

        while let Some(event) = token_stream.next().await {
            match event {
                TokenEvent::Delta { text, .. } => {
                    let delta = parser.push_text(&text);
                    if !delta.reasoning_delta.is_empty() {
                        let chunk = ChatCompletionChunk {
                            id: completion_id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model.clone(),
                            choices: vec![ChatCompletionChunkChoice {
                                index: 0,
                                delta: ChatCompletionDelta {
                                    reasoning_content: Some(delta.reasoning_delta),
                                    ..Default::default()
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        if let Ok(json) = serde_json::to_string(&chunk) {
                            yield Ok(Event::default().data(json));
                        }
                    }
                    if !delta.content_delta.is_empty() {
                        let chunk = ChatCompletionChunk {
                            id: completion_id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model.clone(),
                            choices: vec![ChatCompletionChunkChoice {
                                index: 0,
                                delta: ChatCompletionDelta {
                                    content: Some(delta.content_delta),
                                    ..Default::default()
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        if let Ok(json) = serde_json::to_string(&chunk) {
                            yield Ok(Event::default().data(json));
                        }
                    }
                }
                TokenEvent::Finished {
                    finish_reason,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    cached_tokens: cached,
                    ..
                } => {
                    raw_finish_reason = finish_reason;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    cached_tokens = cached;
                    parser.notify_finish_reason(&raw_finish_reason);
                }
                TokenEvent::Error(msg) => {
                    let err_payload = serde_json::json!({
                        "error": {
                            "message": msg,
                            "type": "server_error",
                        }
                    });
                    if let Ok(json) = serde_json::to_string(&err_payload) {
                        yield Ok(Event::default().data(json));
                    }
                    yield Ok(Event::default().data("[DONE]"));
                    return;
                }
            }
        }

        let fin = parser.finalize();
        if !fin.reasoning_delta.is_empty() {
            let chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model.clone(),
                choices: vec![ChatCompletionChunkChoice {
                    index: 0,
                    delta: ChatCompletionDelta {
                        reasoning_content: Some(fin.reasoning_delta),
                        ..Default::default()
                    },
                    finish_reason: None,
                }],
                usage: None,
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                yield Ok(Event::default().data(json));
            }
        }
        if !fin.content_delta.is_empty() {
            let chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model.clone(),
                choices: vec![ChatCompletionChunkChoice {
                    index: 0,
                    delta: ChatCompletionDelta {
                        content: Some(fin.content_delta),
                        ..Default::default()
                    },
                    finish_reason: None,
                }],
                usage: None,
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                yield Ok(Event::default().data(json));
            }
        }

        for (index, tc) in fin.tool_calls.into_iter().enumerate() {
            let chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model.clone(),
                choices: vec![ChatCompletionChunkChoice {
                    index: 0,
                    delta: ChatCompletionDelta {
                        tool_calls: Some(vec![OpenAiToolCallDelta {
                            index,
                            id: new_id("call_"),
                            call_type: "function",
                            function: OpenAiFunctionCall {
                                name: tc.name,
                                arguments: tc.arguments,
                            },
                        }]),
                        ..Default::default()
                    },
                    finish_reason: None,
                }],
                usage: None,
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                yield Ok(Event::default().data(json));
            }
        }

        let final_finish_reason = fin.finish_reason.unwrap_or(raw_finish_reason);
        let final_chunk = ChatCompletionChunk {
            id: completion_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model.clone(),
            choices: vec![ChatCompletionChunkChoice {
                index: 0,
                delta: ChatCompletionDelta::default(),
                finish_reason: Some(final_finish_reason),
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&final_chunk) {
            yield Ok(Event::default().data(json));
        }

        if include_usage {
            let usage_chunk = ChatCompletionChunk {
                id: completion_id,
                object: "chat.completion.chunk",
                created,
                model,
                choices: Vec::new(),
                usage: Some(UsageStats {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    prompt_tokens_details: PromptTokensDetails { cached_tokens },
                }),
            };
            if let Ok(json) = serde_json::to_string(&usage_chunk) {
                yield Ok(Event::default().data(json));
            }
        }

        yield Ok(Event::default().data("[DONE]"));
    };

    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// `POST /v1/completions`
pub async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    let prompt_text = req.prompt.into_string();
    let echo = req.echo.unwrap_or(false);
    let stream_flag = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    let (temperature, top_p) = resolve_sampling_params(
        ThinkingMode::Chat,
        req.temperature,
        req.top_p,
        strict_thinking_sampling_enabled(),
    );
    let params = GenerationParams {
        model: req.model.clone(),
        prompt: prompt_text.clone(),
        images: Vec::new(),
        max_tokens: req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        temperature,
        top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        stop: req.stop.map(StopParam::into_vec).unwrap_or_default(),
        seed: req.seed,
        stream: stream_flag,
        thinking_mode: ThinkingMode::Chat,
        reasoning_effort: ReasoningEffort::Off,
        thought_prefilled: false,
    };

    let mut token_stream = state
        .backend
        .generate(params)
        .await
        .map_err(ApiError::from_backend)?;

    let completion_id = new_id("cmpl-");
    let created = unix_timestamp_secs();
    let model = req.model;

    if !stream_flag {
        let mut text = if echo { prompt_text } else { String::new() };
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut finish_reason = "stop".to_string();

        while let Some(event) = token_stream.next().await {
            match event {
                TokenEvent::Delta { text: piece, .. } => {
                    text.push_str(&piece);
                }
                TokenEvent::Finished {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    cached_tokens: cached,
                    ..
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    cached_tokens = cached;
                }
                TokenEvent::Error(msg) => {
                    return Err(ApiError::internal(msg));
                }
            }
        }

        let resp = CompletionResponse {
            id: completion_id,
            object: "text_completion",
            created,
            model,
            choices: vec![CompletionChoice {
                text,
                index: 0,
                logprobs: None,
                finish_reason: Some(finish_reason),
            }],
            usage: UsageStats {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                prompt_tokens_details: PromptTokensDetails { cached_tokens },
            },
        };
        return Ok(Json(resp).into_response());
    }

    let sse_stream = async_stream::stream! {
        if echo && !prompt_text.is_empty() {
            let chunk = CompletionChunk {
                id: completion_id.clone(),
                object: "text_completion",
                created,
                model: model.clone(),
                choices: vec![CompletionChoice {
                    text: prompt_text,
                    index: 0,
                    logprobs: None,
                    finish_reason: None,
                }],
                usage: None,
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                yield Ok::<Event, Infallible>(Event::default().data(json));
            }
        }

        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut finish_reason = "stop".to_string();

        while let Some(event) = token_stream.next().await {
            match event {
                TokenEvent::Delta { text: piece, .. } => {
                    if !piece.is_empty() {
                        let chunk = CompletionChunk {
                            id: completion_id.clone(),
                            object: "text_completion",
                            created,
                            model: model.clone(),
                            choices: vec![CompletionChoice {
                                text: piece,
                                index: 0,
                                logprobs: None,
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        if let Ok(json) = serde_json::to_string(&chunk) {
                            yield Ok(Event::default().data(json));
                        }
                    }
                }
                TokenEvent::Finished {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    cached_tokens: cached,
                    ..
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    cached_tokens = cached;
                }
                TokenEvent::Error(msg) => {
                    let err_payload = serde_json::json!({
                        "error": {
                            "message": msg,
                            "type": "server_error",
                        }
                    });
                    if let Ok(json) = serde_json::to_string(&err_payload) {
                        yield Ok(Event::default().data(json));
                    }
                    yield Ok(Event::default().data("[DONE]"));
                    return;
                }
            }
        }

        let final_chunk = CompletionChunk {
            id: completion_id.clone(),
            object: "text_completion",
            created,
            model: model.clone(),
            choices: vec![CompletionChoice {
                text: String::new(),
                index: 0,
                logprobs: None,
                finish_reason: Some(finish_reason),
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&final_chunk) {
            yield Ok(Event::default().data(json));
        }

        if include_usage {
            let usage_chunk = CompletionChunk {
                id: completion_id,
                object: "text_completion",
                created,
                model,
                choices: Vec::new(),
                usage: Some(UsageStats {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    prompt_tokens_details: PromptTokensDetails { cached_tokens },
                }),
            };
            if let Ok(json) = serde_json::to_string(&usage_chunk) {
                yield Ok(Event::default().data(json));
            }
        }

        yield Ok(Event::default().data("[DONE]"));
    };

    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// `GET /v1/models`
pub async fn list_models(State(state): State<AppState>) -> Result<Json<ModelListResponse>, ApiError> {
    let data = state
        .backend
        .list_models()
        .await
        .map_err(ApiError::from_backend)?;
    Ok(Json(ModelListResponse {
        object: "list",
        data,
    }))
}

/// `GET /v1/models/status`
pub async fn models_status(
    State(state): State<AppState>,
) -> Result<Json<ModelsStatusResponse>, ApiError> {
    let models = state
        .backend
        .models_status()
        .await
        .map_err(ApiError::from_backend)?;
    Ok(Json(ModelsStatusResponse { models }))
}

/// `POST /v1/models/{model_id}/load` and `POST /admin/api/models/{model_id}/load`
pub async fn load_model(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<ModelLoadResponse>, ApiError> {
    let lifecycle = state
        .backend
        .load_model_lifecycle(&model_id)
        .await
        .map_err(ApiError::from_backend)?;
    let entry = state
        .backend
        .models_status()
        .await
        .ok()
        .and_then(|models| models.into_iter().find(|m| m.id == lifecycle.model_id));
    Ok(Json(ModelLoadResponse {
        status: lifecycle.status,
        model_id: lifecycle.model_id,
        message: lifecycle.message,
        entry,
    }))
}

/// `POST /v1/models/{model_id}/unload` and `POST /admin/api/models/{model_id}/unload`
pub async fn unload_model(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Result<Json<ModelUnloadResponse>, ApiError> {
    let lifecycle = state
        .backend
        .unload_model_lifecycle(&model_id)
        .await
        .map_err(ApiError::from_backend)?;
    Ok(Json(ModelUnloadResponse {
        status: lifecycle.status,
        id: lifecycle.model_id.clone(),
        model_id: lifecycle.model_id,
        message: lifecycle.message,
        loaded: false,
    }))
}

/// `POST /v1/tokenize` and `POST /tokenize`
pub async fn tokenize(
    State(state): State<AppState>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Json<TokenizeResponse>, ApiError> {
    let input = req
        .text
        .or(req.prompt)
        .ok_or_else(|| ApiError::bad_request("either 'text' or 'prompt' is required"))?;
    let tokens = state
        .backend
        .tokenize(&req.model, &input, req.add_special_tokens)
        .await
        .map_err(ApiError::from_backend)?;
    let count = tokens.len();
    Ok(Json(TokenizeResponse { tokens, count }))
}

/// `POST /v1/detokenize` and `POST /detokenize`
pub async fn detokenize(
    State(state): State<AppState>,
    Json(req): Json<DetokenizeRequest>,
) -> Result<Json<DetokenizeResponse>, ApiError> {
    let text = state
        .backend
        .detokenize(&req.model, &req.tokens)
        .await
        .map_err(ApiError::from_backend)?;
    Ok(Json(DetokenizeResponse { text }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_router, AuthConfig, MockBackend};
    use axum::body::Body;
    use axum::http::{header, Method, Request, StatusCode};
    use base64::Engine as _;
    use http_body_util::BodyExt;
    use std::sync::Arc;
    use tower::ServiceExt;

    fn json_post(uri: &str, payload: &Value) -> Request<Body> {
        Request::builder()
            .method(Method::POST)
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap()
    }

    #[test]
    fn openai_convert_messages_interleaves_placeholders_and_sanitizes_text() {
        let img1 = b"\x89PNG-one".to_vec();
        let img2 = b"two-image-bytes".to_vec();
        let uri1 = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&img1)
        );
        let uri2 = format!(
            "data:image/jpeg;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&img2)
        );
        let messages: Vec<OpenAiMessage> = serde_json::from_value(serde_json::json!([
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": format!("first {IMAGE_PLACEHOLDER} ")},
                    {"type": "image_url", "image_url": {"url": uri1, "detail": "auto"}},
                    {"type": "text", "text": " middle "},
                    {"type": "input_image", "image_url": uri2},
                    {"type": "input_text", "text": " last"}
                ]
            }
        ]))
        .unwrap();

        let (chat, images) = convert_messages(messages).unwrap();
        assert_eq!(chat.len(), 1);
        assert_eq!(
            chat[0].content,
            format!(
                "first [image] {IMAGE_PLACEHOLDER} middle {IMAGE_PLACEHOLDER} last"
            )
        );
        assert_eq!(chat[0].content.matches(IMAGE_PLACEHOLDER).count(), 2);
        assert_eq!(
            images,
            vec![
                RawImageInput {
                    media_type: Some("image/png".to_string()),
                    data: img1,
                },
                RawImageInput {
                    media_type: Some("image/jpeg".to_string()),
                    data: img2,
                },
            ]
        );
    }

    #[tokio::test]
    async fn chat_completions_parses_openai_image_url_parts_into_images() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });

        let img1 = b"\x89PNG-one".to_vec();
        let img2 = b"two-image-bytes".to_vec();
        let uri1 = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&img1)
        );
        let uri2 = format!(
            "data:image/jpeg;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&img2)
        );
        let payload = serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": format!("first {IMAGE_PLACEHOLDER} ")},
                    {"type": "image_url", "image_url": {"url": uri1, "detail": "auto"}},
                    {"type": "text", "text": " middle "},
                    {"type": "input_image", "image_url": uri2},
                    {"type": "input_text", "text": " last"}
                ]
            }]
        });

        let res = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = res.into_body().collect().await.unwrap();

        let last = backend.last_request().unwrap();
        assert_eq!(
            last.images,
            vec![
                RawImageInput {
                    media_type: Some("image/png".to_string()),
                    data: img1,
                },
                RawImageInput {
                    media_type: Some("image/jpeg".to_string()),
                    data: img2,
                },
            ]
        );
        assert_eq!(last.prompt.matches(IMAGE_PLACEHOLDER).count(), 2);
        assert!(last.prompt.contains(&format!(
            "first [image] {IMAGE_PLACEHOLDER} middle {IMAGE_PLACEHOLDER} last"
        )));
    }
    async fn post_chat_params(
        app: &axum::Router,
        backend: &Arc<MockBackend>,
        payload: &Value,
    ) -> GenerationParams {
        let before = backend.recorded_requests().len();
        let res = app
            .clone()
            .oneshot(json_post("/v1/chat/completions", payload))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = res.into_body().collect().await.unwrap();
        let requests = backend.recorded_requests();
        assert_eq!(requests.len(), before + 1);
        requests.last().cloned().unwrap()
    }

    #[tokio::test]
    async fn openai_defaults_match_deepseek_api_and_honor_overrides() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });

        // Omitted sampling/generation params use DeepSeek V4.1 API defaults:
        // thinking enabled (default High effort), top_p = 1.0, 65_536 tokens.
        let last = post_chat_params(
            &app,
            &backend,
            &serde_json::json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            }),
        )
        .await;
        assert_eq!(last.max_tokens, 65_536);
        assert_eq!(last.top_p, 1.0);
        assert_eq!(last.temperature, 1.0);
        assert_eq!(last.thinking_mode, ThinkingMode::Thinking);
        assert_eq!(last.reasoning_effort, ReasoningEffort::High);

        // Explicit client overrides are honored (non-thinking chat).
        let last = post_chat_params(
            &app,
            &backend,
            &serde_json::json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": false},
                "max_tokens": 123,
                "temperature": 0.4,
                "top_p": 0.8,
                "stream": false
            }),
        )
        .await;
        assert_eq!(last.max_tokens, 123);
        assert!((last.temperature - 0.4).abs() < 1e-6);
        assert!((last.top_p - 0.8).abs() < 1e-6);

        // Legacy completions keep 32_768 max tokens and top_p = 1.0.
        let res = app
            .oneshot(json_post(
                "/v1/completions",
                &serde_json::json!({
                    "model": "DeepSeek-V4.1-Flash",
                    "prompt": "Hello",
                    "stream": false
                }),
            ))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = res.into_body().collect().await.unwrap();
        let last = backend.last_request().unwrap();
        assert_eq!(last.max_tokens, 32_768);
        assert_eq!(last.top_p, 1.0);
    }

    #[tokio::test]
    async fn openai_default_max_tokens_follow_thinking_mode_and_effort() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });
        let base = |extra: Value| {
            let mut payload = serde_json::json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            });
            let obj = payload.as_object_mut().unwrap();
            for (k, v) in extra.as_object().unwrap() {
                obj.insert(k.clone(), v.clone());
            }
            payload
        };

        // Thinking enabled with non-max effort (default High, explicit Low/High).
        for payload in [
            base(serde_json::json!({})),
            base(serde_json::json!({"reasoning_effort": "high"})),
            base(serde_json::json!({"reasoning_effort": "low"})),
            base(serde_json::json!({"thinking": {"type": "enabled"}})),
            base(serde_json::json!({"chat_template_kwargs": {"enable_thinking": true}})),
        ] {
            let last = post_chat_params(&app, &backend, &payload).await;
            assert_eq!(last.thinking_mode, ThinkingMode::Thinking);
            assert_eq!(last.max_tokens, 65_536);
        }

        // Thinking enabled with Max effort -> 131_072.
        for payload in [
            base(serde_json::json!({"reasoning_effort": "max"})),
            base(serde_json::json!({
                "thinking": {"type": "enabled"},
                "reasoning_effort": "max"
            })),
            base(serde_json::json!({
                "chat_template_kwargs": {"enable_thinking": true},
                "reasoning_effort": "max"
            })),
        ] {
            let last = post_chat_params(&app, &backend, &payload).await;
            assert_eq!(last.thinking_mode, ThinkingMode::Thinking);
            assert_eq!(last.reasoning_effort, ReasoningEffort::Max);
            assert_eq!(last.max_tokens, 131_072);
        }

        // Non-thinking chat -> 32_768.
        for payload in [
            base(serde_json::json!({"thinking": {"type": "disabled"}})),
            base(serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}})),
            base(serde_json::json!({"reasoning_effort": "off"})),
        ] {
            let last = post_chat_params(&app, &backend, &payload).await;
            assert_eq!(last.thinking_mode, ThinkingMode::Chat);
            assert_eq!(last.max_tokens, 32_768);
        }

        // Explicit limits are always honored, including in Max thinking mode;
        // max_completion_tokens takes precedence over max_tokens.
        let last = post_chat_params(
            &app,
            &backend,
            &base(serde_json::json!({
                "reasoning_effort": "max",
                "max_tokens": 111
            })),
        )
        .await;
        assert_eq!(last.max_tokens, 111);

        let last = post_chat_params(
            &app,
            &backend,
            &base(serde_json::json!({
                "reasoning_effort": "max",
                "max_completion_tokens": 222
            })),
        )
        .await;
        assert_eq!(last.max_tokens, 222);

        let last = post_chat_params(
            &app,
            &backend,
            &base(serde_json::json!({
                "reasoning_effort": "max",
                "max_tokens": 111,
                "max_completion_tokens": 222
            })),
        )
        .await;
        assert_eq!(last.max_tokens, 222);
    }

    #[tokio::test]
    async fn openai_parses_native_thinking_request_field_and_precedence() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });

        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled"}
        }))
        .unwrap();
        let thinking = req.thinking.as_ref().expect("thinking field parsed");
        assert_eq!(thinking.thinking_type, "enabled");
        assert_eq!(
            resolve_thinking_config(&req),
            (ThinkingMode::Thinking, ReasoningEffort::High, true)
        );

        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "disabled"}
        }))
        .unwrap();
        assert_eq!(
            resolve_thinking_config(&req),
            (ThinkingMode::Chat, ReasoningEffort::Off, true)
        );

        // reasoning_effort controls the effort when thinking is enabled.
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled"},
            "reasoning_effort": "max"
        }))
        .unwrap();
        assert_eq!(
            resolve_thinking_config(&req),
            (ThinkingMode::Thinking, ReasoningEffort::Max, true)
        );

        // Explicit disable wins over reasoning_effort.
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "disabled"},
            "reasoning_effort": "max"
        }))
        .unwrap();
        assert_eq!(
            resolve_thinking_config(&req),
            (ThinkingMode::Chat, ReasoningEffort::Off, true)
        );

        // chat_template_kwargs.enable_thinking takes precedence over thinking.
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": true},
            "thinking": {"type": "disabled"}
        }))
        .unwrap();
        assert_eq!(
            resolve_thinking_config(&req),
            (ThinkingMode::Thinking, ReasoningEffort::High, true)
        );

        // Route-level parsing of the native top-level field.
        let last = post_chat_params(
            &app,
            &backend,
            &serde_json::json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled"},
                "stream": false
            }),
        )
        .await;
        assert_eq!(last.thinking_mode, ThinkingMode::Thinking);
        assert_eq!(last.reasoning_effort, ReasoningEffort::High);
        assert!(last.thought_prefilled);

        let last = post_chat_params(
            &app,
            &backend,
            &serde_json::json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
                "stream": false
            }),
        )
        .await;
        assert_eq!(last.thinking_mode, ThinkingMode::Chat);
        assert_eq!(last.reasoning_effort, ReasoningEffort::Off);
        assert!(!last.thought_prefilled);
    }

    #[test]
    fn openai_default_top_p_is_one() {
        assert_eq!(DEFAULT_TOP_P, 1.0);
        assert_eq!(DEFAULT_MAX_TOKENS, 32_768);
        assert_eq!(DEFAULT_THINKING_MAX_TOKENS, 65_536);
        assert_eq!(DEFAULT_THINKING_MAX_TOKENS_MAX_EFFORT, 131_072);
        assert_eq!(
            STRICT_THINKING_SAMPLING_ENV,
            "BF_DEEPSEEK_STRICT_THINKING_SAMPLING"
        );
    }

    #[tokio::test]
    async fn openai_default_top_p_is_one_when_omitted_and_explicit_sampling_honored() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });

        // Omitted top_p defaults to 1.0 for thinking chat.
        let last = post_chat_params(
            &app,
            &backend,
            &serde_json::json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            }),
        )
        .await;
        assert_eq!(last.top_p, 1.0);
        assert_eq!(last.temperature, 1.0);

        // Explicit temperature/top_p are honored for non-thinking chat,
        // including temperature = 0 greedy decoding.
        let last = post_chat_params(
            &app,
            &backend,
            &serde_json::json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": false},
                "temperature": 0.0,
                "top_p": 0.9,
                "stream": false
            }),
        )
        .await;
        assert_eq!(last.temperature, 0.0);
        assert!((last.top_p - 0.9).abs() < 1e-6);

        // Explicit temperature/top_p are honored for thinking chat when strict
        // mode is off, and pinned to 1.0/1.0 when strict mode is on.
        let last = post_chat_params(
            &app,
            &backend,
            &serde_json::json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled"},
                "temperature": 0.3,
                "top_p": 0.6,
                "stream": false
            }),
        )
        .await;
        if strict_thinking_sampling_enabled() {
            assert_eq!(last.temperature, 1.0);
            assert_eq!(last.top_p, 1.0);
        } else {
            assert!((last.temperature - 0.3).abs() < 1e-6);
            assert!((last.top_p - 0.6).abs() < 1e-6);
        }

        // Legacy completions honor explicit temperature/top_p overrides.
        let res = app
            .oneshot(json_post(
                "/v1/completions",
                &serde_json::json!({
                    "model": "DeepSeek-V4.1-Flash",
                    "prompt": "Hello",
                    "temperature": 0.0,
                    "top_p": 0.5,
                    "stream": false
                }),
            ))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = res.into_body().collect().await.unwrap();
        let last = backend.last_request().unwrap();
        assert_eq!(last.temperature, 0.0);
        assert!((last.top_p - 0.5).abs() < 1e-6);
        assert_eq!(last.max_tokens, 32_768);
    }

    #[test]
    fn openai_strict_thinking_sampling_env_helper() {
        assert!(parse_env_flag(Some("1")));
        assert!(parse_env_flag(Some(" 1 ")));
        assert!(parse_env_flag(Some("true")));
        assert!(parse_env_flag(Some("TRUE")));
        assert!(parse_env_flag(Some("yes")));
        assert!(parse_env_flag(Some("on")));
        assert!(!parse_env_flag(Some("0")));
        assert!(!parse_env_flag(Some("false")));
        assert!(!parse_env_flag(Some("")));
        assert!(!parse_env_flag(None));

        // Strict thinking mode ignores client temperature/top_p and pins 1.0/1.0.
        assert_eq!(
            resolve_sampling_params(ThinkingMode::Thinking, Some(0.2), Some(0.7), true),
            (1.0, 1.0)
        );
        assert_eq!(
            resolve_sampling_params(ThinkingMode::Thinking, Some(0.0), Some(0.5), true),
            (1.0, 1.0)
        );
        assert_eq!(
            resolve_sampling_params(ThinkingMode::Thinking, None, None, true),
            (1.0, 1.0)
        );

        // Default (strict off) honors explicit overrides in thinking mode.
        assert_eq!(
            resolve_sampling_params(ThinkingMode::Thinking, Some(0.2), Some(0.7), false),
            (0.2, 0.7)
        );
        assert_eq!(
            resolve_sampling_params(ThinkingMode::Thinking, Some(0.0), None, false),
            (0.0, 1.0)
        );
        assert_eq!(
            resolve_sampling_params(ThinkingMode::Thinking, None, None, false),
            (1.0, 1.0)
        );

        // Non-thinking chat never pins sampling even when strict mode is on.
        assert_eq!(
            resolve_sampling_params(ThinkingMode::Chat, Some(0.0), Some(0.7), true),
            (0.0, 0.7)
        );
        assert_eq!(
            resolve_sampling_params(ThinkingMode::Chat, None, None, true),
            (1.0, 1.0)
        );
    }

    #[test]
    fn openai_default_max_tokens_helper() {
        assert_eq!(
            default_max_tokens_for(ThinkingMode::Thinking, ReasoningEffort::Max),
            131_072
        );
        for effort in [
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Off,
        ] {
            assert_eq!(
                default_max_tokens_for(ThinkingMode::Thinking, effort),
                65_536
            );
        }
        for effort in [
            ReasoningEffort::Off,
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Max,
        ] {
            assert_eq!(default_max_tokens_for(ThinkingMode::Chat, effort), 32_768);
        }
    }

    #[test]
    fn pi_ai_tool_image_bridge_folds_into_tool_and_preserves_thinking() {
        use base64::Engine as _;
        let img_b64 = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG\r\n\x1a\nFAKE");
        let uri = format!("data:image/png;base64,{img_b64}");

        let messages: Vec<OpenAiMessage> = serde_json::from_value(serde_json::json!([
            {"role": "user", "content": "Inspect the render"},
            {
                "role": "assistant",
                "reasoning_content": "I will call read_image first.",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_image", "arguments": "{\"path\":\"a.png\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Read image a.png (1920x1080)"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Attached image(s) from tool result:"},
                    {"type": "image_url", "image_url": {"url": uri}}
                ]
            }
        ]))
        .unwrap();

        let (chat, images) = convert_messages(messages).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(chat.len(), 3, "synthetic tool image bridge should fold into tool message");
        assert_eq!(chat[2].role, ChatRole::Tool);
        assert!(chat[2].content.contains("Read image a.png (1920x1080)"));
        assert!(chat[2].content.contains(IMAGE_PLACEHOLDER));

        let prompt = bf_tokenizer::format_deepseek_v41_prompt(
            &chat,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        );
        // Critical: drop_thinking=true MUST NOT strip earlier tool-loop thinking!
        assert!(
            prompt.contains("I will call read_image first."),
            "earlier tool-loop thinking must be preserved across tool-result image bridge"
        );
        assert_eq!(prompt.matches(IMAGE_PLACEHOLDER).count(), 1);
    }

    #[test]
    fn real_user_message_with_image_after_tool_is_not_folded() {
        use base64::Engine as _;
        let img_b64 = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG\r\n\x1a\nFAKE");
        let uri = format!("data:image/png;base64,{img_b64}");

        let messages: Vec<OpenAiMessage> = serde_json::from_value(serde_json::json!([
            {"role": "user", "content": "First task"},
            {
                "role": "assistant",
                "reasoning_content": "Old reasoning from previous turn.",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Now look at this new screenshot I took:"},
                    {"type": "image_url", "image_url": {"url": uri}}
                ]
            }
        ]))
        .unwrap();

        let (chat, images) = convert_messages(messages).unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(chat.len(), 4, "real user message with custom text must stay User");
        assert_eq!(chat[3].role, ChatRole::User);

        let prompt = bf_tokenizer::format_deepseek_v41_prompt(
            &chat,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        );
        assert!(
            !prompt.contains("Old reasoning from previous turn."),
            "real new user turn must still drop earlier thinking"
        );
    }
}
