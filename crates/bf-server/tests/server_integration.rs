//! End-to-end HTTP + SSE integration tests for `bf-server` using `tower::ServiceExt::oneshot`.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use bf_server::{
    build_router, AppState, AudioSegment, AudioTranscriptionResult, AudioWord, AuthConfig,
    MockBackend, MockResponse,
};
use bf_tokenizer::{
    format_tool_calls_dsml, FormattedToolCall, ReasoningEffort, ThinkingMode, EOS_TOKEN,
    THINK_END, THINK_START, TOOL_CALL_END, TOOL_CALL_START,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

async fn body_to_string(body: Body) -> String {
    let bytes = body.collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

async fn body_to_json(body: Body) -> Value {
    let text = body_to_string(body).await;
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("failed to parse JSON body: {e}\nbody:\n{text}"))
}

fn json_post(uri: &str, payload: &Value) -> Request<Body> {
    Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap()
}

#[derive(Debug, Clone)]
struct SseFrame {
    event: Option<String>,
    data: String,
}

fn parse_sse(raw: &str) -> Vec<SseFrame> {
    let normalized = raw.replace("\r\n", "\n");
    let mut frames = Vec::new();
    for block in normalized.split("\n\n") {
        let block = block.trim();
        if block.is_empty() {
            continue;
        }
        let mut event = None;
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                event = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start().to_string());
            }
        }
        if !data_lines.is_empty() || event.is_some() {
            frames.push(SseFrame {
                event,
                data: data_lines.join("\n"),
            });
        }
    }
    frames
}

#[tokio::test]
async fn auth_middleware_enforces_bearer_and_x_api_key_while_allowing_health() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(AppState {
        backend,
        auth: AuthConfig::new(Some("sk-bf-secret-key".to_string())),
    });

    // GET /health always bypasses auth
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let health = body_to_json(res.into_body()).await;
    assert_eq!(health["status"], "ok");
    assert_eq!(health["engine"], "burger_factory");
    assert_eq!(health["loaded_models"], json!(["DeepSeek-V4.1-Flash"]));

    // GET /v1/models without auth -> 401
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    let err = body_to_json(res.into_body()).await;
    assert_eq!(err["error"]["type"], "authentication_error");

    // GET /v1/models with wrong Bearer -> 401
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .header(header::AUTHORIZATION, "Bearer wrong-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

    // GET /v1/models with valid Bearer -> 200
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .header(header::AUTHORIZATION, "Bearer sk-bf-secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let list = body_to_json(res.into_body()).await;
    assert_eq!(list["object"], "list");
    assert_eq!(list["data"][0]["id"], "DeepSeek-V4.1-Flash");

    // POST /v1/chat/completions without auth -> 401
    let chat_req = json!({
        "model": "DeepSeek-V4.1-Flash",
        "messages": [{"role": "user", "content": "hi"}]
    });
    let res = app
        .clone()
        .oneshot(json_post("/v1/chat/completions", &chat_req))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

    // POST /v1/chat/completions with x-api-key -> 200
    let mut req = json_post("/v1/chat/completions", &chat_req);
    req.headers_mut()
        .insert("x-api-key", "sk-bf-secret-key".parse().unwrap());
    let res = app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // POST /v1/messages without auth -> 401 Anthropic error envelope
    let msg_req = json!({
        "model": "DeepSeek-V4.1-Flash",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let res = app
        .clone()
        .oneshot(json_post("/v1/messages", &msg_req))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    let err = body_to_json(res.into_body()).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["type"], "authentication_error");

    // POST /v1/messages with x-api-key -> 200
    let mut req = json_post("/v1/messages", &msg_req);
    req.headers_mut()
        .insert("x-api-key", "sk-bf-secret-key".parse().unwrap());
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
}

#[tokio::test]
async fn models_status_and_load_unload_routes_and_admin_aliases() {
    let backend = Arc::new(MockBackend::new());
    backend.add_model("Qwen4-35B-A3B", false, 38.0, Some(1.0), 65_536);
    let app = build_router(AppState {
        backend,
        auth: AuthConfig::none(),
    });

    // Initial status
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let status = body_to_json(res.into_body()).await;
    let models = status["models"].as_array().unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0]["id"], "DeepSeek-V4.1-Flash");
    assert_eq!(models[0]["loaded"], true);
    assert_eq!(models[1]["id"], "Qwen4-35B-A3B");
    assert_eq!(models[1]["loaded"], false);

    // Unload via /v1/models/{id}/unload
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/models/DeepSeek-V4.1-Flash/unload")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = body_to_json(res.into_body()).await;
    assert_eq!(body["loaded"], false);
    assert_eq!(body["status"], "ok");
    assert_eq!(body["model_id"], "DeepSeek-V4.1-Flash");
    assert!(body["message"].as_str().unwrap().starts_with("Unloaded "));

    // Unloading an already-unloaded model returns 400 (matching oMLX)
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/models/DeepSeek-V4.1-Flash/unload")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let err = body_to_json(res.into_body()).await;
    assert!(err["detail"].as_str().unwrap().to_lowercase().contains("not loaded"));

    // Verify unloaded in /v1/models/status and /api/status
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = body_to_json(res.into_body()).await;
    assert_eq!(status["models"][0]["loaded"], false);
    assert_eq!(status["models"][0]["memory_gb"], 0.0);

    // Reload via /v1/models/{id}/load
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/models/DeepSeek-V4.1-Flash/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = body_to_json(res.into_body()).await;
    assert_eq!(body["loaded"], true);
    assert_eq!(body["status"], "loaded");
    assert_eq!(body["model_id"], "DeepSeek-V4.1-Flash");
    assert_eq!(body["message"], "Loaded DeepSeek-V4.1-Flash");
    assert_eq!(body["residency"], 0.86);

    // Second load is idempotent and returns "Already loaded: {id}" for Transcriber
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/models/DeepSeek-V4.1-Flash/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = body_to_json(res.into_body()).await;
    assert_eq!(body["loaded"], true);
    assert_eq!(body["status"], "loaded");
    assert_eq!(body["message"], "Already loaded: DeepSeek-V4.1-Flash");

    // Load secondary model via /admin/api/models/{id}/load alias
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/admin/api/models/Qwen4-35B-A3B/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = body_to_json(res.into_body()).await;
    assert_eq!(body["id"], "Qwen4-35B-A3B");
    assert_eq!(body["loaded"], true);

    // Unload secondary model via /admin/api/models/{id}/unload alias
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/admin/api/models/Qwen4-35B-A3B/unload")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = body_to_json(res.into_body()).await;
    assert_eq!(body["loaded"], false);

    // Unknown model returns 404
    let res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/models/nonexistent-model/load")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn openai_chat_completions_non_streaming_thinking_and_tool_calls() {
    let backend = Arc::new(MockBackend::new());
    let calls = vec![
        FormattedToolCall {
            id: None,
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Perth","days":3}"#.to_string(),
        },
        FormattedToolCall {
            id: None,
            name: "get_time".to_string(),
            arguments: "{}".to_string(),
        },
    ];
    backend.push_response(
        MockResponse::thinking_text_and_tools(
            "Need weather and local time.",
            "Checking now.",
            &calls,
            true,
        )
        .with_chunk_size(4)
        .with_prompt_tokens(120)
        .with_cached_tokens(80),
    );

    let app = build_router(AppState {
        backend: backend.clone(),
        auth: AuthConfig::none(),
    });

    let payload = json!({
        "model": "DeepSeek-V4.1-Flash",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Weather in Perth "},
                    {"type": "text", "text": "and current time?"}
                ]
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get forecast",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"}
                        }
                    }
                }
            }
        ],
        "max_completion_tokens": 512,
        "temperature": 0.2,
        "reasoning_effort": "max",
        "chat_template_kwargs": {
            "enable_thinking": true,
            "drop_thinking": true
        },
        "stop": "STOP_HERE",
        "stream": false
    });

    let res = app
        .oneshot(json_post("/v1/chat/completions", &payload))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let body = body_to_json(res.into_body()).await;
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "DeepSeek-V4.1-Flash");
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");

    let msg = &body["choices"][0]["message"];
    assert_eq!(msg["role"], "assistant");
    assert_eq!(msg["reasoning_content"], "Need weather and local time.");
    assert_eq!(msg["content"], "Checking now.");

    let emitted_calls = msg["tool_calls"].as_array().unwrap();
    assert_eq!(emitted_calls.len(), 2);
    assert_eq!(emitted_calls[0]["type"], "function");
    assert!(emitted_calls[0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(emitted_calls[0]["function"]["name"], "get_weather");
    let args0: Value =
        serde_json::from_str(emitted_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args0, json!({"city": "Perth", "days": 3}));
    assert_eq!(emitted_calls[1]["function"]["name"], "get_time");
    assert_eq!(emitted_calls[1]["function"]["arguments"], "{}");

    assert_eq!(body["usage"]["prompt_tokens"], 120);
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 80);
    assert_eq!(
        body["usage"]["total_tokens"],
        body["usage"]["prompt_tokens"].as_u64().unwrap()
            + body["usage"]["completion_tokens"].as_u64().unwrap()
    );

    // Verify GenerationParams passed to backend
    let last = backend.last_request().unwrap();
    assert_eq!(last.max_tokens, 512);
    assert_eq!(last.thinking_mode, ThinkingMode::Thinking);
    assert_eq!(last.reasoning_effort, ReasoningEffort::Max);
    assert!(last.thought_prefilled);
    assert_eq!(last.stop, vec!["STOP_HERE".to_string()]);
    assert!(last.prompt.contains("Weather in Perth and current time?"));
    assert!(last.prompt.contains(
        "Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)"
    ));
    assert!(last.prompt.contains(TOOL_CALL_START));
    assert!(last.prompt.contains(TOOL_CALL_END));
    assert!(last.prompt.ends_with(THINK_START));
}

#[tokio::test]
async fn openai_chat_completions_streaming_sse_thinking_content_tools_and_done() {
    let backend = Arc::new(MockBackend::new());
    let calls = vec![FormattedToolCall {
        id: None,
        name: "run_sql".to_string(),
        arguments: r#"{"query":"SELECT 1","limit":5}"#.to_string(),
    }];
    let dsml = format_tool_calls_dsml(&calls);
    let raw_stream = format!("{THINK_START}Plan query.{THINK_END}Running now.{dsml}{EOS_TOKEN}");
    backend.push_response(
        MockResponse::text(raw_stream)
            .with_chunk_size(2)
            .with_prompt_tokens(64)
            .with_cached_tokens(32),
    );

    let app = build_router(AppState {
        backend,
        auth: AuthConfig::none(),
    });

    let payload = json!({
        "model": "DeepSeek-V4.1-Flash",
        "messages": [{"role": "user", "content": "Query DB"}],
        "chat_template_kwargs": {"enable_thinking": false},
        "stream": true,
        "stream_options": {"include_usage": true}
    });

    let res = app
        .oneshot(json_post("/v1/chat/completions", &payload))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let content_type = res
        .headers()
        .get(header::CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(content_type.contains("text/event-stream"));

    let raw = body_to_string(res.into_body()).await;
    let frames = parse_sse(&raw);
    assert!(!frames.is_empty());
    assert_eq!(frames.last().unwrap().data, "[DONE]");

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut finish_reason = None;
    let mut saw_role = false;
    let mut usage_seen = None;

    for frame in &frames[..frames.len() - 1] {
        let chunk: Value = serde_json::from_str(&frame.data).unwrap();
        assert_eq!(chunk["object"], "chat.completion.chunk");
        if let Some(u) = chunk.get("usage").filter(|v| !v.is_null()) {
            usage_seen = Some(u.clone());
        }
        if let Some(choice) = chunk["choices"].as_array().and_then(|c| c.first()) {
            let delta = &choice["delta"];
            if delta.get("role").and_then(Value::as_str) == Some("assistant") {
                saw_role = true;
            }
            if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                reasoning.push_str(r);
            }
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                content.push_str(c);
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                tool_calls.extend(tcs.iter().cloned());
            }
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                finish_reason = Some(fr.to_string());
            }
        }
    }

    assert!(saw_role);
    assert_eq!(reasoning, "Plan query.");
    assert_eq!(content, "Running now.");
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0]["index"], 0);
    assert_eq!(tool_calls[0]["function"]["name"], "run_sql");
    let args: Value =
        serde_json::from_str(tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"query": "SELECT 1", "limit": 5}));
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));

    let usage = usage_seen.expect("expected final usage chunk");
    assert_eq!(usage["prompt_tokens"], 64);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 32);
}

#[tokio::test]
async fn openai_completions_non_streaming_and_streaming() {
    let backend = Arc::new(MockBackend::new());
    backend.push_response(
        MockResponse::text(" world!")
            .with_prompt_tokens(10)
            .with_cached_tokens(4),
    );
    backend.push_response(
        MockResponse::text(" world!")
            .with_chunk_size(2)
            .with_prompt_tokens(10)
            .with_cached_tokens(4),
    );

    let app = build_router(AppState {
        backend,
        auth: AuthConfig::none(),
    });

    // Non-streaming with echo=true
    let res = app
        .clone()
        .oneshot(json_post(
            "/v1/completions",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "prompt": "Hello",
                "echo": true,
                "max_tokens": 32,
                "stream": false
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = body_to_json(res.into_body()).await;
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "Hello world!");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 10);

    // Streaming with include_usage
    let res = app
        .oneshot(json_post(
            "/v1/completions",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "prompt": "Hello",
                "max_tokens": 32,
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let frames = parse_sse(&body_to_string(res.into_body()).await);
    assert_eq!(frames.last().unwrap().data, "[DONE]");

    let mut assembled = String::new();
    let mut final_reason = None;
    let mut saw_usage = false;
    for frame in &frames[..frames.len() - 1] {
        let chunk: Value = serde_json::from_str(&frame.data).unwrap();
        assert_eq!(chunk["object"], "text_completion");
        if chunk.get("usage").is_some_and(|u| !u.is_null()) {
            saw_usage = true;
        }
        if let Some(choice) = chunk["choices"].as_array().and_then(|c| c.first()) {
            if let Some(t) = choice["text"].as_str() {
                assembled.push_str(t);
            }
            if let Some(fr) = choice["finish_reason"].as_str() {
                final_reason = Some(fr.to_string());
            }
        }
    }
    assert_eq!(assembled, " world!");
    assert_eq!(final_reason.as_deref(), Some("stop"));
    assert!(saw_usage);
}

#[tokio::test]
async fn anthropic_messages_non_streaming_thinking_text_and_tool_use() {
    let backend = Arc::new(MockBackend::new());
    let calls = vec![FormattedToolCall {
        id: None,
        name: "read_file".to_string(),
        arguments: r#"{"path":"/etc/hosts","limit":20}"#.to_string(),
    }];
    backend.push_response(
        MockResponse::thinking_text_and_tools(
            "Inspecting hosts file first.",
            "Let me read that file.",
            &calls,
            true,
        )
        .with_chunk_size(3)
        .with_prompt_tokens(200)
        .with_cached_tokens(150),
    );

    let app = build_router(AppState {
        backend: backend.clone(),
        auth: AuthConfig::none(),
    });

    let payload = json!({
        "model": "DeepSeek-V4.1-Flash",
        "max_tokens": 1024,
        "system": [
            {"type": "text", "text": "You are Claude Code."}
        ],
        "thinking": {
            "type": "enabled",
            "budget_tokens": 4096
        },
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file from disk",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        ],
        "messages": [
            {"role": "user", "content": "Check /etc/hosts"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Previous turn thought."},
                    {
                        "type": "tool_use",
                        "id": "toolu_prev_1",
                        "name": "read_file",
                        "input": {"path": "/etc/hostname"}
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_prev_1",
                        "content": "mac-studio"
                    },
                    {"type": "text", "text": "Now read /etc/hosts too."}
                ]
            }
        ],
        "stream": false
    });

    let res = app
        .oneshot(json_post("/v1/messages", &payload))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = body_to_json(res.into_body()).await;

    assert_eq!(body["type"], "message");
    assert_eq!(body["role"], "assistant");
    assert_eq!(body["model"], "DeepSeek-V4.1-Flash");
    assert_eq!(body["stop_reason"], "tool_use");
    assert_eq!(body["usage"]["input_tokens"], 50);
    assert_eq!(body["usage"]["cache_read_input_tokens"], 150);

    let blocks = body["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 3);
    assert_eq!(blocks[0]["type"], "thinking");
    assert_eq!(blocks[0]["thinking"], "Inspecting hosts file first.");
    assert_eq!(blocks[1]["type"], "text");
    assert_eq!(blocks[1]["text"], "Let me read that file.");
    assert_eq!(blocks[2]["type"], "tool_use");
    assert!(blocks[2]["id"].as_str().unwrap().starts_with("toolu_"));
    assert_eq!(blocks[2]["name"], "read_file");
    assert_eq!(
        blocks[2]["input"],
        json!({"path": "/etc/hosts", "limit": 20})
    );

    let last = backend.last_request().unwrap();
    assert!(last.thought_prefilled);
    assert_eq!(last.thinking_mode, ThinkingMode::Thinking);
    assert_eq!(last.reasoning_effort, ReasoningEffort::High);
    assert!(last.prompt.contains("You are Claude Code."));
    assert!(last.prompt.contains("mac-studio"));
    assert!(last.prompt.contains("Now read /etc/hosts too."));
    assert!(last.prompt.ends_with(THINK_START));
}

#[tokio::test]
async fn anthropic_messages_streaming_sse_event_sequence() {
    let backend = Arc::new(MockBackend::new());
    let calls = vec![FormattedToolCall {
        id: None,
        name: "bash".to_string(),
        arguments: r#"{"cmd":"uname -a"}"#.to_string(),
    }];
    backend.push_response(
        MockResponse::thinking_text_and_tools(
            "Let us check kernel version.",
            "Running uname.",
            &calls,
            true,
        )
        .with_chunk_size(3)
        .with_prompt_tokens(95)
        .with_cached_tokens(40),
    );

    let app = build_router(AppState {
        backend,
        auth: AuthConfig::none(),
    });

    let payload = json!({
        "model": "DeepSeek-V4.1-Flash",
        "max_tokens": 512,
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "messages": [{"role": "user", "content": "What OS is this?"}],
        "stream": true
    });

    let res = app
        .oneshot(json_post("/v1/messages", &payload))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let raw = body_to_string(res.into_body()).await;
    let frames = parse_sse(&raw);

    let event_names: Vec<&str> = frames
        .iter()
        .map(|f| f.event.as_deref().unwrap_or(""))
        .collect();
    assert_eq!(event_names.first().copied(), Some("message_start"));
    assert_eq!(event_names.last().copied(), Some("message_stop"));
    assert!(event_names.contains(&"content_block_start"));
    assert!(event_names.contains(&"content_block_delta"));
    assert!(event_names.contains(&"content_block_stop"));
    assert!(event_names.contains(&"message_delta"));

    // Verify exact ordering and block reconstruction across indices 0 (thinking), 1 (text), 2 (tool_use)
    let mut started_types: Vec<(usize, String)> = Vec::new();
    let mut stopped_indices: Vec<usize> = Vec::new();
    let mut thinking_text = String::new();
    let mut plain_text = String::new();
    let mut tool_json = String::new();
    let mut tool_name = None;
    let mut stop_reason = None;
    let mut input_tokens = 0usize;
    let mut cache_read = 0usize;

    for frame in &frames {
        let data: Value = serde_json::from_str(&frame.data).unwrap();
        match frame.event.as_deref() {
            Some("message_start") => {
                assert_eq!(data["message"]["usage"]["input_tokens"], 0);
                assert_eq!(data["message"]["usage"]["cache_read_input_tokens"], 0);
            }
            Some("content_block_start") => {
                let idx = data["index"].as_u64().unwrap() as usize;
                let ty = data["content_block"]["type"].as_str().unwrap().to_string();
                if ty == "tool_use" {
                    tool_name = data["content_block"]["name"].as_str().map(str::to_string);
                }
                started_types.push((idx, ty));
            }
            Some("content_block_delta") => match data["delta"]["type"].as_str() {
                Some("thinking_delta") => {
                    thinking_text.push_str(data["delta"]["thinking"].as_str().unwrap());
                }
                Some("text_delta") => {
                    plain_text.push_str(data["delta"]["text"].as_str().unwrap());
                }
                Some("input_json_delta") => {
                    tool_json.push_str(data["delta"]["partial_json"].as_str().unwrap());
                }
                other => panic!("unexpected delta type: {other:?}"),
            },
            Some("content_block_stop") => {
                stopped_indices.push(data["index"].as_u64().unwrap() as usize);
            }
            Some("message_delta") => {
                stop_reason = data["delta"]["stop_reason"].as_str().map(str::to_string);
                input_tokens = data["usage"]["input_tokens"].as_u64().unwrap() as usize;
                cache_read = data["usage"]["cache_read_input_tokens"].as_u64().unwrap() as usize;
            }
            _ => {}
        }
    }

    assert_eq!(
        started_types,
        vec![
            (0, "thinking".to_string()),
            (1, "text".to_string()),
            (2, "tool_use".to_string()),
        ]
    );
    assert_eq!(stopped_indices, vec![0, 1, 2]);
    assert_eq!(thinking_text, "Let us check kernel version.");
    assert_eq!(plain_text, "Running uname.");
    assert_eq!(tool_name.as_deref(), Some("bash"));
    assert_eq!(
        serde_json::from_str::<Value>(&tool_json).unwrap(),
        json!({"cmd": "uname -a"})
    );
    assert_eq!(stop_reason.as_deref(), Some("tool_use"));
    assert_eq!(input_tokens, 55);
    assert_eq!(cache_read, 40);
}

#[tokio::test]
async fn count_tokens_and_tokenize_detokenize_round_trip() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(AppState {
        backend,
        auth: AuthConfig::none(),
    });

    // POST /v1/messages/count_tokens
    let res = app
        .clone()
        .oneshot(json_post(
            "/v1/messages/count_tokens",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "system": "Be concise.",
                "messages": [{"role": "user", "content": "Count my tokens!"}]
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let count_body = body_to_json(res.into_body()).await;
    assert!(count_body["input_tokens"].as_u64().unwrap() > 10);

    // POST /v1/tokenize & /v1/detokenize round trip
    let sample = format!("Hello 世界! {THINK_START}ok{THINK_END}");
    let res = app
        .clone()
        .oneshot(json_post(
            "/v1/tokenize",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "text": sample,
                "add_special_tokens": true
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let tok_body = body_to_json(res.into_body()).await;
    let tokens = tok_body["tokens"].as_array().unwrap();
    assert_eq!(tok_body["count"].as_u64().unwrap() as usize, tokens.len());
    assert!(tokens.len() > sample.len());

    let res = app
        .clone()
        .oneshot(json_post(
            "/v1/detokenize",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "tokens": tokens
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let detok_body = body_to_json(res.into_body()).await;
    assert_eq!(detok_body["text"], sample);

    // Also verify /tokenize and /detokenize root aliases
    let res = app
        .clone()
        .oneshot(json_post(
            "/tokenize",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "prompt": "alias check",
                "add_special_tokens": false
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let alias_toks = body_to_json(res.into_body()).await;

    let res = app
        .oneshot(json_post(
            "/detokenize",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "tokens": alias_toks["tokens"]
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let alias_detok = body_to_json(res.into_body()).await;
    assert_eq!(alias_detok["text"], "alias check");
}

#[tokio::test]
async fn length_stop_reason_and_backend_error_handling() {
    let backend = Arc::new(MockBackend::new());
    // 1. Anthropic max_tokens truncation
    backend.push_response(
        MockResponse::text("Truncated answer")
            .with_finish_reason("length")
            .with_prompt_tokens(15),
    );
    // 2. OpenAI backend error (non-streaming -> 500)
    backend.push_response(MockResponse::error("engine overloaded"));
    // 3. Anthropic streaming backend error -> SSE event: error
    backend.push_response(MockResponse::error("kv cache exhausted"));

    let app = build_router(AppState {
        backend,
        auth: AuthConfig::none(),
    });

    // Anthropic max_tokens mapping
    let res = app
        .clone()
        .oneshot(json_post(
            "/v1/messages",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "max_tokens": 8,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "Write a novel"}]
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = body_to_json(res.into_body()).await;
    assert_eq!(body["stop_reason"], "max_tokens");
    assert_eq!(body["content"][0]["type"], "text");
    assert_eq!(body["content"][0]["text"], "Truncated answer");

    // OpenAI non-streaming error -> 500
    let res = app
        .clone()
        .oneshot(json_post(
            "/v1/chat/completions",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let err = body_to_json(res.into_body()).await;
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("engine overloaded"));

    // Anthropic streaming error -> event: error
    let res = app
        .oneshot(json_post(
            "/v1/messages",
            &json!({
                "model": "DeepSeek-V4.1-Flash",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            }),
        ))
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let frames = parse_sse(&body_to_string(res.into_body()).await);
    assert_eq!(frames.first().unwrap().event.as_deref(), Some("message_start"));
    let err_frame = frames.last().unwrap();
    assert_eq!(err_frame.event.as_deref(), Some("error"));
    let err_data: Value = serde_json::from_str(&err_frame.data).unwrap();
    assert_eq!(err_data["error"]["message"], "kv cache exhausted");
}

fn build_multipart_body(
    boundary: &str,
    fields: &[(&str, &str)],
    file: Option<(&str, &[u8])>,
) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    if let Some((filename, bytes)) = file {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

#[tokio::test]
async fn audio_transcriptions_formats_auth_models_status_and_large_body() {
    let stt_id = "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4";
    let backend = Arc::new(MockBackend::new());
    backend.add_stt_model(stt_id, false, 11.5);
    backend.set_default_transcription(AudioTranscriptionResult {
        text: "Hello world from Nemotron.".to_string(),
        language: Some("en".to_string()),
        duration: Some(3.25),
        segments: vec![AudioSegment {
            start: 0.0,
            end: 3.25,
            text: "Hello world from Nemotron.".to_string(),
            speaker: Some("0".to_string()),
            words: Some(vec![
                AudioWord {
                    word: "Hello".to_string(),
                    start: 0.0,
                    end: 0.5,
                    probability: Some(0.99),
                    speaker: Some("0".to_string()),
                },
                AudioWord {
                    word: "world".to_string(),
                    start: 0.6,
                    end: 1.0,
                    probability: Some(0.98),
                    speaker: Some("0".to_string()),
                },
            ]),
        }],
        words: Some(vec![
            AudioWord {
                word: "Hello".to_string(),
                start: 0.0,
                end: 0.5,
                probability: Some(0.99),
                speaker: Some("0".to_string()),
            },
            AudioWord {
                word: "world".to_string(),
                start: 0.6,
                end: 1.0,
                probability: Some(0.98),
                speaker: Some("0".to_string()),
            },
        ]),
    });

    let app = build_router(AppState {
        backend: backend.clone(),
        auth: AuthConfig::new(Some("sk-audio-test".to_string())),
    });
    let auth_header = "Bearer sk-audio-test";

    // /v1/models lists both DeepSeek and discovered STT model
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .header(header::AUTHORIZATION, auth_header)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let list = body_to_json(res.into_body()).await;
    let ids: Vec<&str> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["DeepSeek-V4.1-Flash", stt_id]);

    // /v1/models/status reports engine_type and initial unloaded state
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/v1/models/status")
                .header(header::AUTHORIZATION, auth_header)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let status = body_to_json(res.into_body()).await;
    assert_eq!(status["models"][0]["engine_type"], "vlm");
    assert_eq!(status["models"][1]["id"], stt_id);
    assert_eq!(status["models"][1]["engine_type"], "audio_stt");
    assert_eq!(status["models"][1]["loaded"], false);
    assert_eq!(status["models"][1]["is_loading"], false);

    // Missing auth on /v1/audio/transcriptions -> 401
    let boundary = "bf-test-boundary";
    let body = build_multipart_body(
        boundary,
        &[("model", stt_id), ("response_format", "json")],
        Some(("sample.wav", b"RIFFfakewav")),
    );
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body.clone()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

    // response_format = diarized_json with word_timestamps and prompt/language/max_tokens/temperature
    let diarized_body = build_multipart_body(
        boundary,
        &[
            ("model", stt_id),
            ("response_format", "diarized_json"),
            ("word_timestamps", "true"),
            ("prompt", "Vocabulary: Burger Factory"),
            ("language", "en"),
            ("max_tokens", "4096"),
            ("temperature", "0.2"),
        ],
        Some(("meeting.wav", b"RIFFfakewav")),
    );
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(header::AUTHORIZATION, auth_header)
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(diarized_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let parsed = body_to_json(res.into_body()).await;
    assert_eq!(parsed["text"], "Hello world from Nemotron.");
    assert_eq!(parsed["language"], "en");
    assert_eq!(parsed["duration"], 3.25);
    assert_eq!(parsed["segments"][0]["speaker"], "0");
    assert_eq!(parsed["segments"][0]["words"][0]["word"], "Hello");
    assert_eq!(parsed["words"][1]["word"], "world");

    // response_format = json with timestamp_granularities[] = word
    let json_body = build_multipart_body(
        boundary,
        &[
            ("model", stt_id),
            ("response_format", "json"),
            ("timestamp_granularities[]", "word"),
        ],
        Some(("clip.wav", b"RIFFfakewav")),
    );
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(header::AUTHORIZATION, auth_header)
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(json_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let parsed = body_to_json(res.into_body()).await;
    assert_eq!(parsed["text"], "Hello world from Nemotron.");

    // response_format = text returns text/plain
    let text_body = build_multipart_body(
        boundary,
        &[("model", stt_id), ("response_format", "text")],
        Some(("clip.wav", b"RIFFfakewav")),
    );
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(header::AUTHORIZATION, auth_header)
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(text_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert!(res
        .headers()
        .get(header::CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("text/plain"));
    assert_eq!(
        body_to_string(res.into_body()).await,
        "Hello world from Nemotron."
    );

    // Multipart upload > 2 MiB is not rejected with 413
    let big_audio = vec![0x42u8; 3 * 1024 * 1024];
    let big_body = build_multipart_body(
        boundary,
        &[("model", stt_id), ("response_format", "json")],
        Some(("long.wav", &big_audio)),
    );
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(header::AUTHORIZATION, auth_header)
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(big_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_ne!(res.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(res.status(), StatusCode::OK);

    // Verify parsed request fields recorded by backend
    let recorded = backend.recorded_transcriptions();
    assert_eq!(recorded.len(), 4);
    assert_eq!(recorded[0].filename.as_deref(), Some("meeting.wav"));
    assert_eq!(recorded[0].response_format, "diarized_json");
    assert!(recorded[0].word_timestamps);
    assert_eq!(
        recorded[0].prompt.as_deref(),
        Some("Vocabulary: Burger Factory")
    );
    assert_eq!(recorded[0].language.as_deref(), Some("en"));
    assert_eq!(recorded[0].max_tokens, Some(4096));
    assert_eq!(recorded[0].temperature, Some(0.2));
    assert!(recorded[1].word_timestamps);
    assert_eq!(recorded[3].audio_bytes.len(), 3 * 1024 * 1024);

    // Missing file field -> 400
    let missing_file = build_multipart_body(boundary, &[("model", stt_id)], None);
    let res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(header::AUTHORIZATION, auth_header)
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(missing_file))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn audio_transcriptions_returns_501_when_backend_has_no_stt_support() {
    let app = build_router(AppState {
        backend: Arc::new(MockBackend::new()),
        auth: AuthConfig::none(),
    });
    let boundary = "bf-no-stt";
    let body = build_multipart_body(
        boundary,
        &[("response_format", "json")],
        Some(("sample.wav", b"RIFFfake")),
    );
    let res = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/v1/audio/transcriptions")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_IMPLEMENTED);
}

#[tokio::test]
async fn telemetry_health_status_and_activity_endpoints() {
    let backend = Arc::new(MockBackend::new());
    backend.set_ceiling_bytes(Some(256_000_000_000));
    backend.set_activity(bf_server::ServerActivity {
        active_models: bf_server::ActiveModelsActivity {
            models: vec![bf_server::ModelActivity {
                model_id: "DeepSeek-V4.1-Flash".to_string(),
                generating: vec![bf_server::GeneratingRequestActivity {
                    request_id: "7".to_string(),
                    generated_tokens: 142,
                    prompt_tokens: 4096,
                    cached_tokens: 3840,
                    max_tokens: 2048,
                    elapsed_secs: 2.0,
                    speed: 70.5,
                }],
                prefilling: vec![bf_server::PrefillingRequestActivity {
                    request_id: "8".to_string(),
                    prompt_tokens: 16_384,
                    cached_tokens: 0,
                    processed_tokens: 8192,
                    total_tokens: 16_384,
                    elapsed_secs: 3.2,
                    speed: 2560.0,
                }],
                waiting: vec![bf_server::WaitingRequestActivity {
                    request_id: "9".to_string(),
                    queue_position: 1,
                }],
            }],
        },
    });
    let app = build_router(AppState {
        backend,
        auth: AuthConfig::new(Some("secret-key".to_string())),
    });

    // GET /health is unauthenticated and includes ceiling + engine_pool summary.
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let health = body_to_json(res.into_body()).await;
    assert_eq!(health["engine"], "burger_factory");
    assert_eq!(health["ceiling_bytes"], 256_000_000_000u64);
    assert_eq!(health["engine_pool"]["final_ceiling"], 256_000_000_000u64);
    assert_eq!(health["engine_pool"]["loaded_count"], 1);
    assert!(health["model_memory_bytes"].as_u64().unwrap() > 0);

    // GET /api/status and GET /admin/api/activity require auth when key is configured.
    for path in ["/api/status", "/admin/api/activity"] {
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri(path)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED, "path={path}");
    }

    // Authenticated GET /api/status returns oMLX-compatible + BF telemetry fields.
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/api/status")
                .header(header::AUTHORIZATION, "Bearer secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let status = body_to_json(res.into_body()).await;
    assert_eq!(status["engine"], "burger_factory");
    assert_eq!(status["model_memory_max"], 256_000_000_000u64);
    assert!(status["model_memory_used"].as_u64().unwrap() > 0);
    assert_eq!(status["models_loading"], 0);
    assert_eq!(status["default_model"], "DeepSeek-V4.1-Flash");
    assert_eq!(status["context_length"], 131_072);
    assert!(status["uptime_seconds"].is_u64());

    // Authenticated GET /admin/api/activity returns exact oMLX active_models.models schema.
    let res = app
        .oneshot(
            Request::builder()
                .method(Method::GET)
                .uri("/admin/api/activity")
                .header(header::AUTHORIZATION, "Bearer secret-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let activity = body_to_json(res.into_body()).await;
    let model = &activity["active_models"]["models"][0];
    assert_eq!(model["model_id"], "DeepSeek-V4.1-Flash");
    assert_eq!(model["generating"][0]["request_id"], "7");
    assert_eq!(model["generating"][0]["generated_tokens"], 142);
    assert_eq!(model["prefilling"][0]["request_id"], "8");
    assert_eq!(model["prefilling"][0]["speed"], 2560.0);
    assert_eq!(model["waiting"][0]["request_id"], "9");
    assert_eq!(model["waiting"][0]["queue_position"], 1);
}


