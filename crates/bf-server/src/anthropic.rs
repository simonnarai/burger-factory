//! Anthropic Messages API compatible HTTP and SSE endpoints (`/v1/messages`, `/v1/messages/count_tokens`).

use std::convert::Infallible;

use axum::extract::State;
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
use serde_json::{json, Value};
use uuid::Uuid;

use crate::backend::{GenerationParams, TokenEvent};
use crate::error::ApiError;
use crate::types::RawImageInput;
use crate::AppState;

const DEFAULT_TOP_P: f32 = 1.0;
const STRICT_THINKING_SAMPLING_ENV: &str = "BF_DEEPSEEK_STRICT_THINKING_SAMPLING";

fn new_id(prefix: &str) -> String {
    format!("{prefix}{}", Uuid::new_v4().simple())
}

fn default_max_tokens() -> usize {
    32768
}

fn empty_json_object() -> OrderedJson {
    OrderedJson::Object(Vec::new())
}

// ---------------------------------------------------------------------------
// Request Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    #[serde(default)]
    pub system: Option<AnthropicSystem>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicCountTokensRequest {
    pub model: String,
    #[serde(default)]
    pub system: Option<AnthropicSystem>,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

impl AnthropicSystem {
    fn into_text(self) -> String {
        match self {
            AnthropicSystem::Text(s) => s,
            AnthropicSystem::Blocks(blocks) => blocks
                .into_iter()
                .map(|b| b.text)
                .collect::<Vec<_>>()
                .join("\n\n"),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicTextBlock {
    #[serde(rename = "type", default)]
    pub block_type: String,
    #[serde(default)]
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: AnthropicMessageContent,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicMessageContent {
    Text(String),
    Blocks(Vec<AnthropicInputBlock>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicInputBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        #[serde(default)]
        signature: Option<String>,
    },
    RedactedThinking {
        #[serde(default)]
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        #[serde(default = "empty_json_object")]
        input: OrderedJson,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<AnthropicToolResultContent>,
        #[serde(default)]
        is_error: Option<bool>,
    },
    Image {
        #[serde(default)]
        source: Value,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicToolResultBlock {
    #[serde(rename = "type", default)]
    pub block_type: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub source: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicToolResultBlock>),
}

impl AnthropicToolResultContent {
    fn into_text_and_images(
        self,
        images: &mut Vec<RawImageInput>,
    ) -> Result<String, ApiError> {
        match self {
            AnthropicToolResultContent::Text(s) => Ok(sanitize_image_placeholders(&s)),
            AnthropicToolResultContent::Blocks(blocks) => {
                let mut parts = Vec::with_capacity(blocks.len());
                for block in blocks {
                    match block.block_type.as_str() {
                        "text" => {
                            let text = block.text.unwrap_or_default();
                            parts.push(sanitize_image_placeholders(&text));
                        }
                        "image" => {
                            let source = block.source.as_ref().ok_or_else(|| {
                                ApiError::bad_request("image block is missing 'source'")
                                    .into_anthropic()
                            })?;
                            let image = decode_anthropic_image_source(source)?;
                            images.push(image);
                            parts.push(IMAGE_PLACEHOLDER.to_string());
                        }
                        other => parts.push(format!("[Unsupported {other}]")),
                    }
                }
                Ok(parts.join("\n\n"))
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub input_schema: OrderedJson,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    pub config_type: String,
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

// ---------------------------------------------------------------------------
// Response Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicMessageResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub response_type: &'static str,
    pub role: &'static str,
    pub model: String,
    pub content: Vec<AnthropicOutputBlock>,
    pub stop_reason: String,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicOutputBlock {
    Thinking {
        thinking: String,
    },
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct AnthropicUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub cache_read_input_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CountTokensResponse {
    pub input_tokens: usize,
}

// ---------------------------------------------------------------------------
// Mapping Helpers
// ---------------------------------------------------------------------------

fn resolve_thinking(config: Option<&AnthropicThinkingConfig>) -> (ThinkingMode, ReasoningEffort) {
    match config {
        Some(cfg) if cfg.config_type.eq_ignore_ascii_case("enabled")
            || cfg.config_type.eq_ignore_ascii_case("adaptive") =>
        {
            let effort = match cfg.budget_tokens {
                Some(b) if b <= 2048 => ReasoningEffort::Low,
                Some(b) if b >= 16_384 => ReasoningEffort::Max,
                _ => ReasoningEffort::High,
            };
            (ThinkingMode::Thinking, effort)
        }
        Some(_) | None => (ThinkingMode::Chat, ReasoningEffort::Off),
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

fn map_stop_reason(reason: &str) -> String {
    match reason {
        "tool_calls" | "tool_use" => "tool_use".to_string(),
        "length" | "max_tokens" => "max_tokens".to_string(),
        "stop_sequence" => "stop_sequence".to_string(),
        _ => "end_turn".to_string(),
    }
}

fn decode_anthropic_image_source(source: &Value) -> Result<RawImageInput, ApiError> {
    let obj = source.as_object().ok_or_else(|| {
        ApiError::bad_request("image source must be an object").into_anthropic()
    })?;
    let source_type = obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("base64");
    match source_type {
        "base64" => {
            let media_type = obj
                .get("media_type")
                .and_then(Value::as_str)
                .map(str::to_string);
            let data_str = obj.get("data").and_then(Value::as_str).ok_or_else(|| {
                ApiError::bad_request("base64 image source is missing 'data'").into_anthropic()
            })?;
            let data = bf_tokenizer::vision::decode_data_uri_or_base64(data_str).map_err(|err| {
                ApiError::bad_request(format!("invalid base64 image data: {err}"))
                    .into_anthropic()
            })?;
            Ok(RawImageInput { media_type, data })
        }
        "url" => {
            let url = obj.get("url").and_then(Value::as_str).ok_or_else(|| {
                ApiError::bad_request("URL image source is missing 'url'").into_anthropic()
            })?;
            let media_type = bf_tokenizer::vision::data_uri_media_type(url);
            let data = bf_tokenizer::vision::decode_data_uri_or_base64(url).map_err(|err| {
                ApiError::bad_request(format!("invalid image URL: {err}")).into_anthropic()
            })?;
            Ok(RawImageInput { media_type, data })
        }
        other => Err(
            ApiError::bad_request(format!("unsupported image source type: {other}"))
                .into_anthropic(),
        ),
    }
}

fn convert_anthropic_prompt(
    system: Option<AnthropicSystem>,
    messages: Vec<AnthropicMessage>,
    tools: Option<Vec<AnthropicTool>>,
    tool_choice: Option<&Value>,
    thinking: Option<&AnthropicThinkingConfig>,
) -> Result<
    (
        String,
        ThinkingMode,
        ReasoningEffort,
        bool,
        Vec<RawImageInput>,
    ),
    ApiError,
> {
    if messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty").into_anthropic());
    }

    let mut chat_messages = Vec::new();
    let mut images = Vec::new();
    if let Some(sys) = system {
        let sys_text = sanitize_image_placeholders(&sys.into_text());
        if !sys_text.is_empty() {
            chat_messages.push(ChatMessage::system(sys_text));
        }
    }

    for msg in messages {
        match msg.role.to_ascii_lowercase().as_str() {
            "user" => match msg.content {
                AnthropicMessageContent::Text(s) => {
                    chat_messages.push(ChatMessage::user(sanitize_image_placeholders(&s)));
                }
                AnthropicMessageContent::Blocks(blocks) => {
                    let mut user_text_parts = Vec::new();
                    for block in blocks {
                        match block {
                            AnthropicInputBlock::Text { text } => {
                                user_text_parts.push(sanitize_image_placeholders(&text));
                            }
                            AnthropicInputBlock::Image { source } => {
                                let image = decode_anthropic_image_source(&source)?;
                                images.push(image);
                                user_text_parts.push(IMAGE_PLACEHOLDER.to_string());
                            }
                            AnthropicInputBlock::ToolResult {
                                tool_use_id,
                                content,
                                ..
                            } => {
                                if !user_text_parts.is_empty() {
                                    chat_messages.push(ChatMessage::user(
                                        std::mem::take(&mut user_text_parts).join("\n"),
                                    ));
                                }
                                let result_text = match content {
                                    Some(c) => c.into_text_and_images(&mut images)?,
                                    None => String::new(),
                                };
                                chat_messages.push(ChatMessage::tool(
                                    result_text,
                                    Some(tool_use_id),
                                ));
                            }
                            AnthropicInputBlock::Thinking { .. }
                            | AnthropicInputBlock::RedactedThinking { .. }
                            | AnthropicInputBlock::ToolUse { .. } => {}
                        }
                    }
                    if !user_text_parts.is_empty() {
                        chat_messages.push(ChatMessage::user(user_text_parts.join("\n")));
                    }
                }
            },
            "assistant" => match msg.content {
                AnthropicMessageContent::Text(s) => {
                    chat_messages.push(ChatMessage::assistant(sanitize_image_placeholders(&s)));
                }
                AnthropicMessageContent::Blocks(blocks) => {
                    let mut text_parts = Vec::new();
                    let mut thinking_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for block in blocks {
                        match block {
                            AnthropicInputBlock::Text { text } => {
                                text_parts.push(sanitize_image_placeholders(&text));
                            }
                            AnthropicInputBlock::Thinking { thinking, .. } => {
                                thinking_parts.push(sanitize_image_placeholders(&thinking));
                            }
                            AnthropicInputBlock::Image { source } => {
                                let image = decode_anthropic_image_source(&source)?;
                                images.push(image);
                                text_parts.push(IMAGE_PLACEHOLDER.to_string());
                            }
                            AnthropicInputBlock::ToolUse { id, name, input } => {
                                let arguments = input.to_json_string();
                                tool_calls.push(FormattedToolCall {
                                    id: Some(id),
                                    name,
                                    arguments,
                                });
                            }
                            AnthropicInputBlock::RedactedThinking { .. }
                            | AnthropicInputBlock::ToolResult { .. } => {}
                        }
                    }
                    let mut out_msg = ChatMessage {
                        role: ChatRole::Assistant,
                        content: text_parts.join(""),
                        reasoning_content: if thinking_parts.is_empty() {
                            None
                        } else {
                            Some(thinking_parts.join("\n"))
                        },
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                    };
                    if out_msg.reasoning_content.as_deref() == Some("") {
                        out_msg.reasoning_content = None;
                    }
                    chat_messages.push(out_msg);
                }
            },
            "system" => match msg.content {
                AnthropicMessageContent::Text(s) => {
                    chat_messages.push(ChatMessage::system(sanitize_image_placeholders(&s)));
                }
                AnthropicMessageContent::Blocks(blocks) => {
                    let mut parts = Vec::new();
                    for block in blocks {
                        match block {
                            AnthropicInputBlock::Text { text } => {
                                parts.push(sanitize_image_placeholders(&text));
                            }
                            AnthropicInputBlock::Image { source } => {
                                let image = decode_anthropic_image_source(&source)?;
                                images.push(image);
                                parts.push(IMAGE_PLACEHOLDER.to_string());
                            }
                            AnthropicInputBlock::Thinking { .. }
                            | AnthropicInputBlock::RedactedThinking { .. }
                            | AnthropicInputBlock::ToolUse { .. }
                            | AnthropicInputBlock::ToolResult { .. } => {}
                        }
                    }
                    chat_messages.push(ChatMessage::system(parts.join("\n\n")));
                }
            },
            other => {
                return Err(
                    ApiError::bad_request(format!("unsupported message role: {other}"))
                        .into_anthropic(),
                );
            }
        }
    }

    let disable_tools = tool_choice
        .and_then(|v| v.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("none"));

    let tool_defs: Vec<OrderedToolDefinition> = if disable_tools {
        Vec::new()
    } else {
        tools
            .unwrap_or_default()
            .into_iter()
            .map(|t| {
                let parameters = if matches!(t.input_schema, OrderedJson::Null) {
                    OrderedJson::Object(vec![
                        (
                            "type".to_string(),
                            OrderedJson::String("object".to_string()),
                        ),
                        (
                            "properties".to_string(),
                            OrderedJson::Object(Vec::new()),
                        ),
                    ])
                } else {
                    t.input_schema
                };
                OrderedToolDefinition {
                name: t.name,
                    description: Some(t.description),
                    parameters: Some(parameters),
                }
            })
            .collect()
    };

    let (thinking_mode, reasoning_effort) = resolve_thinking(thinking);
    let thought_prefilled = is_thought_prefilled(thinking_mode, reasoning_effort);
    let spanned_prompt = format_deepseek_v41_prompt_ordered(
        &chat_messages,
        &tool_defs,
        thinking_mode,
        reasoning_effort,
        true,
    );
    let prompt = spanned_prompt.text.clone();
    register_prompt_spans(&prompt, &spanned_prompt.special_spans);

    Ok((
        prompt,
        thinking_mode,
        reasoning_effort,
        thought_prefilled,
        images,
    ))
}

fn sse_event(name: &str, payload: &Value) -> Event {
    let data = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    Event::default().event(name).data(data)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking(usize),
    Text(usize),
}

// ---------------------------------------------------------------------------
// Route Handlers
// ---------------------------------------------------------------------------

/// Anthropic Messages API `usage.input_tokens` counts only uncached input tokens;
/// total prompt tokens is `input_tokens + cache_creation_input_tokens + cache_read_input_tokens`.
fn anthropic_uncached_input_tokens(
    prompt_tokens: usize,
    cache_read_input_tokens: usize,
    cache_creation_input_tokens: usize,
) -> usize {
    prompt_tokens.saturating_sub(
        cache_read_input_tokens.saturating_add(cache_creation_input_tokens),
    )
}

/// `POST /v1/messages`
pub async fn messages(
    State(state): State<AppState>,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    let (prompt, thinking_mode, reasoning_effort, thought_prefilled, images) =
        convert_anthropic_prompt(
            req.system,
            req.messages,
            req.tools,
            req.tool_choice.as_ref(),
            req.thinking.as_ref(),
        )?;

    let stream_flag = req.stream.unwrap_or(false);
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
        max_tokens: req.max_tokens,
        temperature,
        top_p,
        top_k: req.top_k,
        min_p: None,
        stop: req.stop_sequences.unwrap_or_default(),
        seed: None,
        stream: stream_flag,
        thinking_mode,
        reasoning_effort,
        thought_prefilled,
    };

    let mut token_stream = state
        .backend
        .generate(params)
        .await
        .map_err(|e| ApiError::from_backend(e).into_anthropic())?;

    let msg_id = new_id("msg_");
    let model = req.model;

    if !stream_flag {
        let mut parser = DeepSeekV41OutputParser::new();
        if thought_prefilled {
            parser.notify_prefilled_thought();
        }

        let mut reasoning = String::new();
        let mut text = String::new();
        let mut input_tokens = 0usize;
        let mut output_tokens = 0usize;
        let mut cache_read_input_tokens = 0usize;
        let mut raw_finish_reason = "stop".to_string();

        while let Some(event) = token_stream.next().await {
            match event {
                TokenEvent::Delta { text: piece, .. } => {
                    let delta = parser.push_text(&piece);
                    reasoning.push_str(&delta.reasoning_delta);
                    text.push_str(&delta.content_delta);
                }
                TokenEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    ..
                } => {
                    raw_finish_reason = finish_reason;
                    input_tokens =
                        anthropic_uncached_input_tokens(prompt_tokens, cached_tokens, 0);
                    output_tokens = completion_tokens;
                    cache_read_input_tokens = cached_tokens;
                    parser.notify_finish_reason(&raw_finish_reason);
                }
                TokenEvent::Error(msg) => {
                    return Err(ApiError::internal(msg).into_anthropic());
                }
            }
        }

        let fin = parser.finalize();
        reasoning.push_str(&fin.reasoning_delta);
        text.push_str(&fin.content_delta);

        let mut content = Vec::new();
        if !reasoning.is_empty() {
            content.push(AnthropicOutputBlock::Thinking {
                thinking: reasoning,
            });
        }
        if !text.is_empty() {
            content.push(AnthropicOutputBlock::Text { text });
        }
        for tc in fin.tool_calls {
            let input: Value = serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
            content.push(AnthropicOutputBlock::ToolUse {
                id: new_id("toolu_"),
                name: tc.name,
                input,
            });
        }
        if content.is_empty() {
            content.push(AnthropicOutputBlock::Text {
                text: String::new(),
            });
        }

        let final_reason = fin.finish_reason.unwrap_or(raw_finish_reason);
        let resp = AnthropicMessageResponse {
            id: msg_id,
            response_type: "message",
            role: "assistant",
            model,
            content,
            stop_reason: map_stop_reason(&final_reason),
            stop_sequence: None,
            usage: AnthropicUsage {
                input_tokens,
                output_tokens,
                cache_read_input_tokens,
            },
        };
        return Ok(Json(resp).into_response());
    }

    // Streaming Anthropic SSE response
    let sse_stream = async_stream::stream! {
        let mut parser = DeepSeekV41OutputParser::new();
        if thought_prefilled {
            parser.notify_prefilled_thought();
        }

        let message_start = json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_input_tokens": 0
                }
            }
        });
        yield Ok::<Event, Infallible>(sse_event("message_start", &message_start));

        let mut active = ActiveBlock::None;
        let mut next_index = 0usize;
        let mut input_tokens = 0usize;
        let mut output_tokens = 0usize;
        let mut cache_read_input_tokens = 0usize;
        let mut raw_finish_reason = "stop".to_string();

        while let Some(event) = token_stream.next().await {
            match event {
                TokenEvent::Delta { text: piece, .. } => {
                    let delta = parser.push_text(&piece);

                    if !delta.reasoning_delta.is_empty() {
                        let idx = match active {
                            ActiveBlock::Thinking(i) => i,
                            ActiveBlock::Text(i) => {
                                yield Ok(sse_event(
                                    "content_block_stop",
                                    &json!({ "type": "content_block_stop", "index": i }),
                                ));
                                let new_idx = next_index;
                                next_index += 1;
                                yield Ok(sse_event(
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": new_idx,
                                        "content_block": { "type": "thinking", "thinking": "" }
                                    }),
                                ));
                                active = ActiveBlock::Thinking(new_idx);
                                new_idx
                            }
                            ActiveBlock::None => {
                                let new_idx = next_index;
                                next_index += 1;
                                yield Ok(sse_event(
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": new_idx,
                                        "content_block": { "type": "thinking", "thinking": "" }
                                    }),
                                ));
                                active = ActiveBlock::Thinking(new_idx);
                                new_idx
                            }
                        };
                        yield Ok(sse_event(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "thinking_delta",
                                    "thinking": delta.reasoning_delta
                                }
                            }),
                        ));
                    }

                    if !delta.content_delta.is_empty() {
                        let idx = match active {
                            ActiveBlock::Text(i) => i,
                            ActiveBlock::Thinking(i) => {
                                yield Ok(sse_event(
                                    "content_block_stop",
                                    &json!({ "type": "content_block_stop", "index": i }),
                                ));
                                let new_idx = next_index;
                                next_index += 1;
                                yield Ok(sse_event(
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": new_idx,
                                        "content_block": { "type": "text", "text": "" }
                                    }),
                                ));
                                active = ActiveBlock::Text(new_idx);
                                new_idx
                            }
                            ActiveBlock::None => {
                                let new_idx = next_index;
                                next_index += 1;
                                yield Ok(sse_event(
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": new_idx,
                                        "content_block": { "type": "text", "text": "" }
                                    }),
                                ));
                                active = ActiveBlock::Text(new_idx);
                                new_idx
                            }
                        };
                        yield Ok(sse_event(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "text_delta",
                                    "text": delta.content_delta
                                }
                            }),
                        ));
                    }
                }
                TokenEvent::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    ..
                } => {
                    raw_finish_reason = finish_reason;
                    input_tokens =
                        anthropic_uncached_input_tokens(prompt_tokens, cached_tokens, 0);
                    output_tokens = completion_tokens;
                    cache_read_input_tokens = cached_tokens;
                    parser.notify_finish_reason(&raw_finish_reason);
                }
                TokenEvent::Error(msg) => {
                    yield Ok(sse_event(
                        "error",
                        &json!({
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": msg
                            }
                        }),
                    ));
                    return;
                }
            }
        }

        let fin = parser.finalize();
        if !fin.reasoning_delta.is_empty() {
            let idx = match active {
                ActiveBlock::Thinking(i) => i,
                ActiveBlock::Text(i) => {
                    yield Ok(sse_event(
                        "content_block_stop",
                        &json!({ "type": "content_block_stop", "index": i }),
                    ));
                    let new_idx = next_index;
                    next_index += 1;
                    yield Ok(sse_event(
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": new_idx,
                            "content_block": { "type": "thinking", "thinking": "" }
                        }),
                    ));
                    active = ActiveBlock::Thinking(new_idx);
                    new_idx
                }
                ActiveBlock::None => {
                    let new_idx = next_index;
                    next_index += 1;
                    yield Ok(sse_event(
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": new_idx,
                            "content_block": { "type": "thinking", "thinking": "" }
                        }),
                    ));
                    active = ActiveBlock::Thinking(new_idx);
                    new_idx
                }
            };
            yield Ok(sse_event(
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "thinking_delta",
                        "thinking": fin.reasoning_delta
                    }
                }),
            ));
        }

        if !fin.content_delta.is_empty() {
            let idx = match active {
                ActiveBlock::Text(i) => i,
                ActiveBlock::Thinking(i) => {
                    yield Ok(sse_event(
                        "content_block_stop",
                        &json!({ "type": "content_block_stop", "index": i }),
                    ));
                    let new_idx = next_index;
                    next_index += 1;
                    yield Ok(sse_event(
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": new_idx,
                            "content_block": { "type": "text", "text": "" }
                        }),
                    ));
                    active = ActiveBlock::Text(new_idx);
                    new_idx
                }
                ActiveBlock::None => {
                    let new_idx = next_index;
                    next_index += 1;
                    yield Ok(sse_event(
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": new_idx,
                            "content_block": { "type": "text", "text": "" }
                        }),
                    ));
                    active = ActiveBlock::Text(new_idx);
                    new_idx
                }
            };
            yield Ok(sse_event(
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "text_delta",
                        "text": fin.content_delta
                    }
                }),
            ));
        }

        // Close any open text/thinking block before emitting tool_use blocks or message_delta.
        match active {
            ActiveBlock::Thinking(i) | ActiveBlock::Text(i) => {
                yield Ok(sse_event(
                    "content_block_stop",
                    &json!({ "type": "content_block_stop", "index": i }),
                ));
            }
            ActiveBlock::None => {}
        }

        for tc in fin.tool_calls {
            let idx = next_index;
            next_index += 1;
            let tool_id = new_id("toolu_");
            yield Ok(sse_event(
                "content_block_start",
                &json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": tool_id,
                        "name": tc.name,
                        "input": {}
                    }
                }),
            ));
            yield Ok(sse_event(
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": tc.arguments
                    }
                }),
            ));
            yield Ok(sse_event(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": idx }),
            ));
        }

        let final_reason = fin.finish_reason.unwrap_or(raw_finish_reason);
        yield Ok(sse_event(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": map_stop_reason(&final_reason),
                    "stop_sequence": Value::Null
                },
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cache_read_input_tokens": cache_read_input_tokens
                }
            }),
        ));

        yield Ok(sse_event(
            "message_stop",
            &json!({ "type": "message_stop" }),
        ));
    };

    Ok(Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// `POST /v1/messages/count_tokens`
pub async fn count_tokens(
    State(state): State<AppState>,
    Json(req): Json<AnthropicCountTokensRequest>,
) -> Result<Json<CountTokensResponse>, ApiError> {
    let (prompt, _, _, _, _) = convert_anthropic_prompt(
        req.system,
        req.messages,
        req.tools,
        req.tool_choice.as_ref(),
        req.thinking.as_ref(),
    )?;

    let tokens = state
        .backend
        .tokenize(&req.model, &prompt, false)
        .await
        .map_err(|e| ApiError::from_backend(e).into_anthropic())?;

    Ok(Json(CountTokensResponse {
        input_tokens: tokens.len(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_router, AuthConfig, MockBackend, MockResponse};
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

    #[tokio::test]
    async fn anthropic_messages_parses_image_base64_blocks_into_images() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });

        let img1 = b"\x89PNG-one".to_vec();
        let img2 = b"two-image-bytes".to_vec();
        let b64_1 = base64::engine::general_purpose::STANDARD.encode(&img1);
        let b64_2 = base64::engine::general_purpose::STANDARD.encode(&img2);
        let payload = serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": format!("first {IMAGE_PLACEHOLDER} ")},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": b64_1
                        }
                    },
                    {"type": "text", "text": " middle "},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": b64_2
                        }
                    },
                    {"type": "text", "text": " last"}
                ]
            }]
        });

        let res = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages")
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
        let first_idx = last.prompt.find("first [image]").unwrap();
        let first_img_idx = last.prompt.find(IMAGE_PLACEHOLDER).unwrap();
        let middle_idx = last.prompt.find("middle").unwrap();
        let second_img_idx = last.prompt[first_img_idx + 1..]
            .find(IMAGE_PLACEHOLDER)
            .map(|i| i + first_img_idx + 1)
            .unwrap();
        let last_idx = last.prompt.find("last").unwrap();
        assert!(first_idx < first_img_idx);
        assert!(first_img_idx < middle_idx);
        assert!(middle_idx < second_img_idx);
        assert!(second_img_idx < last_idx);
    }

    #[tokio::test]
    async fn anthropic_messages_rejects_invalid_image_base64() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend,
            auth: AuthConfig::none(),
        });
        let payload = serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "!!!not-base64!!!"
                        }
                    }
                ]
            }]
        });
        let res = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }
    #[tokio::test]
    async fn anthropic_defaults_match_deepseek_api_and_honor_overrides() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });

        let res = app
            .clone()
            .oneshot(json_post(
                "/v1/messages",
                &serde_json::json!({
                    "model": "DeepSeek-V4.1-Flash",
                    "messages": [{"role": "user", "content": "hi"}],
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
        assert_eq!(last.temperature, 1.0);
        assert_eq!(last.thinking_mode, ThinkingMode::Chat);
        assert_eq!(last.reasoning_effort, ReasoningEffort::Off);

        let res = app
            .oneshot(json_post(
                "/v1/messages",
                &serde_json::json!({
                    "model": "DeepSeek-V4.1-Flash",
                    "max_tokens": 321,
                    "temperature": 0.0,
                    "top_p": 0.7,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": false
                }),
            ))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = res.into_body().collect().await.unwrap();
        let last = backend.last_request().unwrap();
        assert_eq!(last.max_tokens, 321);
        assert_eq!(last.temperature, 0.0);
        assert!((last.top_p - 0.7).abs() < 1e-6);
    }

    #[tokio::test]
    async fn anthropic_default_top_p_is_one_for_thinking_requests() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });

        let res = app
            .oneshot(json_post(
                "/v1/messages",
                &serde_json::json!({
                    "model": "DeepSeek-V4.1-Flash",
                    "thinking": {"type": "enabled", "budget_tokens": 1024},
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": false
                }),
            ))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = res.into_body().collect().await.unwrap();
        let last = backend.last_request().unwrap();
        assert_eq!(last.top_p, 1.0);
        assert_eq!(last.temperature, 1.0);
        assert_eq!(last.thinking_mode, ThinkingMode::Thinking);
        assert_eq!(last.reasoning_effort, ReasoningEffort::Low);
        assert_eq!(last.max_tokens, 32_768);
    }

    #[test]
    fn anthropic_default_top_p_is_one() {
        assert_eq!(DEFAULT_TOP_P, 1.0);
        assert_eq!(
            STRICT_THINKING_SAMPLING_ENV,
            "BF_DEEPSEEK_STRICT_THINKING_SAMPLING"
        );
    }

    #[test]
    fn anthropic_strict_thinking_sampling_env_helper() {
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

    #[tokio::test]
    async fn anthropic_messages_preserves_inline_system_role_messages() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });
        let payload = serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "max_tokens": 64,
            "system": "Top system",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": [{"type": "text", "text": "Mid system"}]},
                {"role": "user", "content": "Again"}
            ]
        });
        let res = app
            .oneshot(json_post("/v1/messages", &payload))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = res.into_body().collect().await.unwrap();
        let last = backend.last_request().unwrap();
        assert!(last.prompt.contains(&format!(
            "{}Top system{}Hello{}Mid system{}Again",
            bf_tokenizer::chat_template::SYSTEM_TOKEN,
            bf_tokenizer::USER_TOKEN,
            bf_tokenizer::chat_template::SYSTEM_TOKEN,
            bf_tokenizer::USER_TOKEN
        )));
    }

    #[tokio::test]
    async fn anthropic_tool_result_images_are_extracted_and_placed_in_order() {
        let backend = Arc::new(MockBackend::new());
        let app = build_router(AppState {
            backend: backend.clone(),
            auth: AuthConfig::none(),
        });
        let img = b"\x89PNG-tool-result".to_vec();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&img);
        let payload = serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "Inspect image"},
                {
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_media",
                        "input": {"path": "/tmp/x.png"}
                    }]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            {"type": "text", "text": "caption"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": b64
                                }
                            }
                        ]
                    }]
                }
            ]
        });
        let res = app
            .oneshot(json_post("/v1/messages", &payload))
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let _ = res.into_body().collect().await.unwrap();
        let last = backend.last_request().unwrap();
        assert_eq!(
            last.images,
            vec![RawImageInput {
                media_type: Some("image/png".to_string()),
                data: img,
            }]
        );
        assert_eq!(last.prompt.matches(IMAGE_PLACEHOLDER).count(), 1);
        assert!(last.prompt.contains(&format!(
            "<tool_result>caption\n\n{IMAGE_PLACEHOLDER}</tool_result>"
        )));
        // Tool-call argument order is preserved through OrderedJson.
        assert!(last.prompt.contains(&format!(
            "<｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/x.png</｜DSML｜ parameter>"
        )));
    }

    #[test]
    fn anthropic_uncached_input_tokens_subtracts_cache_tokens_and_saturates() {
        assert_eq!(anthropic_uncached_input_tokens(2209, 0, 0), 2209);
        assert_eq!(anthropic_uncached_input_tokens(2209, 2208, 0), 1);
        assert_eq!(anthropic_uncached_input_tokens(2209, 1000, 500), 709);
        assert_eq!(anthropic_uncached_input_tokens(100, 150, 0), 0);
        assert_eq!(anthropic_uncached_input_tokens(100, 60, 60), 0);
    }

    #[tokio::test]
    async fn anthropic_messages_usage_excludes_cached_tokens_non_streaming_and_streaming() {
        let backend = Arc::new(MockBackend::new());
        // Call 1 (non-streaming, cache miss): 2209 total, 0 cached
        backend.push_response(
            MockResponse::text("OK")
                .with_prompt_tokens(2209)
                .with_cached_tokens(0),
        );
        // Call 2 (non-streaming, cache hit): 2209 total, 2208 cached
        backend.push_response(
            MockResponse::text("OK")
                .with_prompt_tokens(2209)
                .with_cached_tokens(2208),
        );
        // Call 3 (streaming, cache hit): 2209 total, 2208 cached
        backend.push_response(
            MockResponse::text("OK")
                .with_prompt_tokens(2209)
                .with_cached_tokens(2208),
        );

        let app = build_router(AppState {
            backend,
            auth: AuthConfig::none(),
        });

        let base_payload = serde_json::json!({
            "model": "DeepSeek-V4.1-Flash",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": false
        });

        // Non-streaming Call 1 (cache miss)
        let res1 = app
            .clone()
            .oneshot(json_post("/v1/messages", &base_payload))
            .await
            .unwrap();
        assert_eq!(res1.status(), StatusCode::OK);
        let bytes1 = res1.into_body().collect().await.unwrap().to_bytes();
        let body1: Value = serde_json::from_slice(&bytes1).unwrap();
        assert_eq!(body1["usage"]["input_tokens"], 2209);
        assert_eq!(body1["usage"]["cache_read_input_tokens"], 0);

        // Non-streaming Call 2 (cache hit)
        let res2 = app
            .clone()
            .oneshot(json_post("/v1/messages", &base_payload))
            .await
            .unwrap();
        assert_eq!(res2.status(), StatusCode::OK);
        let bytes2 = res2.into_body().collect().await.unwrap().to_bytes();
        let body2: Value = serde_json::from_slice(&bytes2).unwrap();
        assert_eq!(body2["usage"]["input_tokens"], 1);
        assert_eq!(body2["usage"]["cache_read_input_tokens"], 2208);
        assert_eq!(
            body2["usage"]["input_tokens"].as_u64().unwrap()
                + body2["usage"]["cache_read_input_tokens"].as_u64().unwrap(),
            2209
        );

        // Streaming Call 3 (cache hit)
        let mut stream_payload = base_payload;
        stream_payload["stream"] = serde_json::json!(true);
        let res3 = app
            .oneshot(json_post("/v1/messages", &stream_payload))
            .await
            .unwrap();
        assert_eq!(res3.status(), StatusCode::OK);
        let raw = String::from_utf8(
            res3.into_body().collect().await.unwrap().to_bytes().to_vec(),
        )
        .unwrap();
        let mut start_usage = None;
        let mut delta_usage = None;
        let mut cur_event: Option<String> = None;
        for line in raw.lines() {
            if let Some(ev) = line.strip_prefix("event:") {
                cur_event = Some(ev.trim().to_string());
            } else if let Some(data) = line.strip_prefix("data:") {
                let parsed: Value = serde_json::from_str(data.trim()).unwrap();
                match cur_event.as_deref() {
                    Some("message_start") => start_usage = Some(parsed["message"]["usage"].clone()),
                    Some("message_delta") => delta_usage = Some(parsed["usage"].clone()),
                    _ => {}
                }
            }
        }
        let start_u = start_usage.expect("message_start usage");
        assert_eq!(start_u["input_tokens"], 0);
        assert_eq!(start_u["cache_read_input_tokens"], 0);
        let delta_u = delta_usage.expect("message_delta usage");
        assert_eq!(delta_u["input_tokens"], 1);
        assert_eq!(delta_u["cache_read_input_tokens"], 2208);
    }

}
