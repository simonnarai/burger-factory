//! DeepSeek V4.1 special markers, chat message types, and prompt formatter.
//!
//! The prompt layout mirrors the DeepSeek-V4.1 reference encoder (`encoding.py`)
//! byte-for-byte, including:
//! - `<｜System｜>` framing and numeric reasoning-effort prefixes,
//! - the exact `## Tools` instructions and DSML tag/delimiter layout,
//! - `<tool_result>` merging and ordering,
//! - `<think>` / `</think>` transitions and `drop_thinking` rules,
//! - control-token spans so user/tool text can be tokenized as ordinary text.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Mutex, OnceLock};

use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// Beginning-of-sentence marker (`<｜begin▁of▁sentence｜>`).
pub const BOS_TOKEN: &str = "<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>";
/// End-of-sentence marker (`<｜end▁of▁sentence｜>`).
pub const EOS_TOKEN: &str = "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>";
/// User role turn marker (`<｜User｜>`).
pub const USER_TOKEN: &str = "<\u{FF5C}User\u{FF5C}>";
/// Assistant role turn marker (`<｜Assistant｜>`).
pub const ASSISTANT_TOKEN: &str = "<\u{FF5C}Assistant\u{FF5C}>";
/// System role turn marker (`<｜System｜>`).
pub const SYSTEM_TOKEN: &str = "<\u{FF5C}System\u{FF5C}>";
/// Latest-reminder marker (`<｜latest_reminder｜>`).
pub const LATEST_REMINDER_TOKEN: &str = "<\u{FF5C}latest_reminder\u{FF5C}>";
/// Start of thinking/reasoning span (`<think>`).
pub const THINK_START: &str = "<think>";
/// End of thinking/reasoning span (`</think>`).
pub const THINK_END: &str = "</think>";
/// DSML namespace marker (`｜DSML｜`).
pub const DSML_TOKEN: &str = "\u{FF5C}DSML\u{FF5C}";
/// Start of DSML tool-call container (`<｜DSML｜ calls>`).
pub const TOOL_CALL_START: &str = "<\u{FF5C}DSML\u{FF5C} calls>";
/// End of DSML tool-call container (`</｜DSML｜ calls>`).
pub const TOOL_CALL_END: &str = "</\u{FF5C}DSML\u{FF5C} calls>";
/// Opening prefix of a DSML tool invocation tag (`<｜DSML｜ invoke `).
pub const TOOL_INVOKE_OPEN_PREFIX: &str = "<\u{FF5C}DSML\u{FF5C} invoke ";
/// Closing tag of a DSML tool invocation (`</｜DSML｜ invoke>`).
pub const TOOL_INVOKE_CLOSE: &str = "</\u{FF5C}DSML\u{FF5C} invoke>";
/// Opening prefix of a DSML tool parameter tag (`<｜DSML｜ parameter `).
pub const TOOL_PARAM_OPEN_PREFIX: &str = "<\u{FF5C}DSML\u{FF5C} parameter ";
/// Closing tag of a DSML tool parameter (`</｜DSML｜ parameter>`).
pub const TOOL_PARAM_CLOSE: &str = "</\u{FF5C}DSML\u{FF5C} parameter>";

const TOOL_RESULT_START: &str = "<tool_result>";
const TOOL_RESULT_END: &str = "</tool_result>";

const REASONING_EFFORT_TEMPLATE_PREFIX: &str =
    "Reasoning Effort: ";
const REASONING_EFFORT_TEMPLATE_SUFFIX: &str =
    " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

const GROUNDING_TOKENS: &[&str] = &[
    "<\u{FF5C}/polygon\u{FF5C}>",
    "<\u{FF5C}polygon\u{FF5C}>",
    "<\u{FF5C}/point\u{FF5C}>",
    "<\u{FF5C}point\u{FF5C}>",
    "<\u{FF5C}/box\u{FF5C}>",
    "<\u{FF5C}box\u{FF5C}>",
    "<\u{FF5C}/ref\u{FF5C}>",
    "<\u{FF5C}ref\u{FF5C}>",
];

const TOOLS_TEMPLATE: &str = "## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml_token}{tc_block_name}>\" block like the following:

<{dsml_token}{tc_block_name}>
<{dsml_token}{tool_call_tag_name} name=\"$TOOL_NAME\">
<{dsml_token}{tool_parameter_tag_name} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>
...
</{dsml_token}{tool_call_tag_name}>
<{dsml_token}{tool_call_tag_name} name=\"$TOOL_NAME2\">
...
</{dsml_token}{tool_call_tag_name}>
</{dsml_token}{tc_block_name}>

String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
";

/// Role of a message in a chat conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

/// A formatted tool invocation attached to a historical assistant message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedToolCall {
    pub id: Option<String>,
    pub name: String,
    /// JSON object string encoding the tool call arguments.
    pub arguments: String,
}

/// A single turn in a chat conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<FormattedToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    /// Construct a `system` message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    /// Construct a `user` message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    /// Construct an `assistant` message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    /// Construct a `tool` result message.
    pub fn tool(content: impl Into<String>, tool_call_id: Option<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id,
            name: None,
        }
    }

    /// Attach reasoning content to an assistant message.
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning_content = Some(reasoning.into());
        self
    }

    /// Attach tool calls to an assistant message.
    pub fn with_tool_calls(mut self, tool_calls: Vec<FormattedToolCall>) -> Self {
        self.tool_calls = tool_calls;
        self
    }

    /// Attach an optional function/sender name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }
}

/// Function/tool definition supplied to the model in the system prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: Value,
}

/// Whether the assistant generation prompt opens a thinking block or goes straight to chat output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingMode {
    Chat,
    #[default]
    Thinking,
}

/// Desired reasoning depth for DeepSeek V4.1 thinking mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Low,
    #[default]
    High,
    Max,
}

/// Returns `true` if `format_deepseek_v41_prompt` prefills an open `<think>` tag
/// at the end of the generation prompt (so the output parser should call
/// [`crate::DeepSeekV41OutputParser::notify_prefilled_thought`]).
pub fn is_thought_prefilled(mode: ThinkingMode, effort: ReasoningEffort) -> bool {
    mode == ThinkingMode::Thinking && effort != ReasoningEffort::Off
}

// ---------------------------------------------------------------------------
// Ordered JSON + Python-compatible json.dumps(ensure_ascii=False) formatting
// ---------------------------------------------------------------------------

/// JSON value that preserves object key insertion order, matching Python dicts.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum OrderedJson {
    #[default]
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<OrderedJson>),
    Object(Vec<(String, OrderedJson)>),
}

impl OrderedJson {
    /// Parse a JSON string preserving object key order.
    pub fn parse_str(input: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(input)
    }

    /// Serialize using Python `json.dumps(..., ensure_ascii=False)` defaults
    /// (item separator `", "`, key separator `": "`).
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_python_json(&mut out);
        out
    }

    /// Parse a JSON object and return its entries (or `None` if not an object).
    pub fn as_object(&self) -> Option<&[(String, OrderedJson)]> {
        match self {
            OrderedJson::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn write_python_json(&self, out: &mut String) {
        match self {
            OrderedJson::Null => out.push_str("null"),
            OrderedJson::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            OrderedJson::Number(n) => out.push_str(&n.to_string()),
            OrderedJson::String(s) => write_python_json_string(s, out),
            OrderedJson::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    item.write_python_json(out);
                }
                out.push(']');
            }
            OrderedJson::Object(entries) => {
                out.push('{');
                for (idx, (key, value)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    write_python_json_string(key, out);
                    out.push_str(": ");
                    value.write_python_json(out);
                }
                out.push('}');
            }
        }
    }
}

impl<'de> Deserialize<'de> for OrderedJson {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OrderedJsonVisitor;

        impl<'de> Visitor<'de> for OrderedJsonVisitor {
            type Value = OrderedJson;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any valid JSON value")
            }

            fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
                Ok(OrderedJson::Bool(value))
            }

            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
                Ok(OrderedJson::Number(serde_json::Number::from(value)))
            }

            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
                Ok(OrderedJson::Number(serde_json::Number::from(value)))
            }

            fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E> {
                Ok(serde_json::Number::from_f64(value)
                    .map(OrderedJson::Number)
                    .unwrap_or(OrderedJson::Null))
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
                Ok(OrderedJson::String(value.to_string()))
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
                Ok(OrderedJson::String(value))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(OrderedJson::Null)
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(OrderedJson::Null)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element::<OrderedJson>()? {
                    items.push(item);
                }
                Ok(OrderedJson::Array(items))
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut entries = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, OrderedJson>()? {
                    entries.push((key, value));
                }
                Ok(OrderedJson::Object(entries))
            }
        }

        deserializer.deserialize_any(OrderedJsonVisitor)
    }
}

fn write_python_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn schema_key_rank(key: &str) -> usize {
    const PRIORITY: &[&str] = &[
        "$schema",
        "type",
        "description",
        "title",
        "properties",
        "required",
        "additionalProperties",
        "default",
        "enum",
        "const",
        "items",
        "anyOf",
        "oneOf",
        "allOf",
        "not",
        "format",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "multipleOf",
        "$defs",
        "definitions",
        "examples",
        "deprecated",
        "readOnly",
        "writeOnly",
    ];
    PRIORITY
        .iter()
        .position(|candidate| *candidate == key)
        .unwrap_or(PRIORITY.len())
}

fn ordered_from_schema_value(value: &Value) -> OrderedJson {
    fn convert(value: &Value, name_map: bool) -> OrderedJson {
        match value {
            Value::Null => OrderedJson::Null,
            Value::Bool(b) => OrderedJson::Bool(*b),
            Value::String(s) => OrderedJson::String(s.clone()),
            Value::Number(n) => OrderedJson::Number(n.clone()),
            Value::Array(items) => {
                OrderedJson::Array(items.iter().map(|item| convert(item, false)).collect())
            }
            Value::Object(map) => {
                let mut entries: Vec<(String, OrderedJson)> = map
                    .iter()
                    .map(|(key, item)| {
                        let child_is_name_map = matches!(
                            key.as_str(),
                            "properties"
                                | "patternProperties"
                                | "definitions"
                                | "$defs"
                                | "dependencies"
                                | "dependentSchemas"
                        );
                        (key.clone(), convert(item, child_is_name_map))
                    })
                    .collect();
                if !name_map {
                    entries.sort_by_key(|(key, _)| schema_key_rank(key));
                }
                OrderedJson::Object(entries)
            }
        }
    }
    convert(value, false)
}

// ---------------------------------------------------------------------------
// Spanned prompts
// ---------------------------------------------------------------------------

/// Rendered prompt text plus byte ranges of template control tokens.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpannedPrompt {
    /// The exact rendered prompt text.
    pub text: String,
    /// `(start, end)` byte offsets of control-token spans inside [`Self::text`].
    pub special_spans: Vec<(usize, usize)>,
}

impl SpannedPrompt {
    /// Borrow the rendered prompt text.
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Consume the prompt and return the plain string.
    pub fn into_string(self) -> String {
        self.text
    }
}

impl std::ops::Deref for SpannedPrompt {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.text
    }
}

impl AsRef<str> for SpannedPrompt {
    fn as_ref(&self) -> &str {
        &self.text
    }
}

impl fmt::Display for SpannedPrompt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl From<SpannedPrompt> for String {
    fn from(prompt: SpannedPrompt) -> Self {
        prompt.text
    }
}

#[derive(Debug, Default)]
struct PromptBuilder {
    text: String,
    spans: Vec<(usize, usize)>,
}

impl PromptBuilder {
    fn new() -> Self {
        Self::default()
    }

    fn push_plain(&mut self, text: &str) {
        let mut rest = text;
        while let Some(pos) = rest.find(crate::vision::IMAGE_PLACEHOLDER) {
            if pos > 0 {
                self.text.push_str(&rest[..pos]);
            }
            self.push_special(crate::vision::IMAGE_PLACEHOLDER);
            rest = &rest[pos + crate::vision::IMAGE_PLACEHOLDER.len()..];
        }
        self.text.push_str(rest);
    }

    fn push_special(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let start = self.text.len();
        self.text.push_str(text);
        let end = self.text.len();
        self.spans.push((start, end));
    }

    fn push_spanned(&mut self, prompt: &SpannedPrompt) {
        let offset = self.text.len();
        self.text.push_str(&prompt.text);
        self.spans.extend(
            prompt
                .special_spans
                .iter()
                .map(|&(start, end)| (start + offset, end + offset)),
        );
    }

    fn push_assistant_content(&mut self, text: &str) {
        let mut cursor = 0usize;
        while cursor < text.len() {
            let rest = &text[cursor..];
            let next = GROUNDING_TOKENS
                .iter()
                .filter_map(|token| rest.find(token).map(|pos| (pos, *token)))
                .min_by_key(|(pos, token)| (*pos, usize::MAX - token.len()));
            match next {
                Some((pos, token)) => {
                    if pos > 0 {
                        self.push_plain(&rest[..pos]);
                    }
                    self.push_special(token);
                    cursor += pos + token.len();
                }
                None => {
                    self.push_plain(rest);
                    break;
                }
            }
        }
    }

    fn finish(self) -> SpannedPrompt {
        SpannedPrompt {
            text: self.text,
            special_spans: self.spans,
        }
    }
}

fn plain_prompt(text: &str) -> SpannedPrompt {
    let mut out = PromptBuilder::new();
    out.push_plain(text);
    out.finish()
}

fn join_spanned(parts: &[SpannedPrompt], separator: &str) -> SpannedPrompt {
    let mut out = PromptBuilder::new();
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            out.push_plain(separator);
        }
        out.push_spanned(part);
    }
    out.finish()
}

// ---------------------------------------------------------------------------
// Tool schemas
// ---------------------------------------------------------------------------

/// Tool function schema in JS-object order, matching OpenAI's `function` object.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderedToolDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<OrderedJson>,
}

impl OrderedToolDefinition {
    fn from_tool_definition(tool: &ToolDefinition) -> Self {
        Self {
            name: tool.name.clone(),
            description: Some(tool.description.clone()),
            parameters: Some(ordered_from_schema_value(&tool.parameters)),
        }
    }
}

fn render_tool_schema(tool: &OrderedToolDefinition) -> String {
    let mut out = String::from("{");
    let mut first = true;
    write_schema_field(&mut out, &mut first, "name", &OrderedJson::String(tool.name.clone()));
    if let Some(description) = &tool.description {
        write_schema_field(
            &mut out,
            &mut first,
            "description",
            &OrderedJson::String(description.clone()),
        );
    }
    if let Some(parameters) = &tool.parameters {
        write_schema_field(&mut out, &mut first, "parameters", parameters);
    }
    out.push('}');
    out
}

fn write_schema_field(
    out: &mut String,
    first: &mut bool,
    key: &str,
    value: &OrderedJson,
) {
    if !*first {
        out.push_str(", ");
    }
    *first = false;
    write_python_json_string(key, out);
    out.push_str(": ");
    value.write_python_json(out);
}

fn render_tools(tools: &[OrderedToolDefinition]) -> SpannedPrompt {
    let schemas = tools
        .iter()
        .map(render_tool_schema)
        .collect::<Vec<_>>()
        .join("\n");
    let mut out = PromptBuilder::new();
    let mut rest = TOOLS_TEMPLATE;
    while let Some(open) = rest.find('{') {
        out.push_plain(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find('}') else {
            out.push_plain(&rest[open..]);
            return out.finish();
        };
        let name = &after[..close];
        match name {
            "dsml_token" => out.push_special(DSML_TOKEN),
            "tc_block_name" => out.push_plain(" calls"),
            "tool_call_tag_name" => out.push_plain(" invoke"),
            "tool_parameter_tag_name" => out.push_plain(" parameter"),
            "thinking_start_token" => out.push_special(THINK_START),
            "thinking_end_token" => out.push_special(THINK_END),
            "tool_schemas" => out.push_plain(&schemas),
            other => {
                out.push_plain("{");
                out.push_plain(other);
                out.push_plain("}");
            }
        }
        rest = &after[close + 1..];
    }
    out.push_plain(rest);
    out.finish()
}

fn encode_arguments_to_dsml_prompt(arguments: &str) -> SpannedPrompt {
    let mut parsed = OrderedJson::parse_str(arguments).ok();
    for _ in 0..2 {
        match parsed {
            Some(OrderedJson::String(inner)) => {
                parsed = OrderedJson::parse_str(&inner).ok();
            }
            _ => break,
        }
    }
    let entries = match parsed {
        Some(OrderedJson::Object(entries)) => entries,
        _ => vec![("arguments".to_string(), OrderedJson::String(arguments.to_string()))],
    };

    let mut params = Vec::with_capacity(entries.len());
    for (key, value) in entries {
        let mut p = PromptBuilder::new();
        p.push_plain("<");
        p.push_special(DSML_TOKEN);
        p.push_plain(" parameter name=\"");
        p.push_assistant_content(&key);
        p.push_plain("\" string=\"");
        let (is_str, value_text) = match value {
            OrderedJson::String(s) => ("true", s),
            other => ("false", other.to_json_string()),
        };
        p.push_plain(is_str);
        p.push_plain("\">");
        p.push_assistant_content(&value_text);
        p.push_plain("</");
        p.push_special(DSML_TOKEN);
        p.push_plain(" parameter>");
        params.push(p.finish());
    }
    join_spanned(&params, "\n")
}

fn render_tool_call_prompt(name: &str, arguments: &str) -> SpannedPrompt {
    let mut p = PromptBuilder::new();
    p.push_plain("<");
    p.push_special(DSML_TOKEN);
    p.push_plain(" invoke name=\"");
    p.push_plain(name);
    p.push_plain("\">\n");
    p.push_spanned(&encode_arguments_to_dsml_prompt(arguments));
    p.push_plain("\n</");
    p.push_special(DSML_TOKEN);
    p.push_plain(" invoke>");
    p.finish()
}

fn render_tool_calls_block_prompt(calls: &[FormattedToolCall]) -> SpannedPrompt {
    let rendered = calls
        .iter()
        .map(|call| render_tool_call_prompt(&call.name, &call.arguments))
        .collect::<Vec<_>>();
    let joined = join_spanned(&rendered, "\n");
    let mut p = PromptBuilder::new();
    p.push_plain("<");
    p.push_special(DSML_TOKEN);
    p.push_plain(" calls>\n");
    p.push_spanned(&joined);
    p.push_plain("\n</");
    p.push_special(DSML_TOKEN);
    p.push_plain(" calls>");
    p.finish()
}

/// Render a list of tool calls into a DeepSeek V4.1 DSML block.
pub fn format_tool_calls_dsml(calls: &[FormattedToolCall]) -> String {
    render_tool_calls_block_prompt(calls).into_string()
}

// ---------------------------------------------------------------------------
// Message preprocessing and rendering
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InternalRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone)]
enum ContentBlock {
    Text(String),
    ToolResult { tool_use_id: String, content: String },
}

impl ContentBlock {
    fn is_text_like(&self) -> bool {
        matches!(self, ContentBlock::Text(_))
    }

    fn is_tool_result(&self) -> bool {
        matches!(self, ContentBlock::ToolResult { .. })
    }
}

#[derive(Debug, Clone)]
struct InternalToolCall {
    id: Option<String>,
    name: String,
    arguments: String,
}

impl InternalToolCall {
    fn from_formatted(call: &FormattedToolCall) -> Self {
        Self {
            id: call.id.clone(),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
        }
    }
}

#[derive(Debug, Clone)]
struct InternalMessage {
    role: InternalRole,
    content: String,
    content_blocks: Option<Vec<ContentBlock>>,
    reasoning_content: Option<String>,
    tool_calls: Vec<InternalToolCall>,
    tool_call_id: Option<String>,
    tools: Vec<OrderedToolDefinition>,
}

impl InternalMessage {
    fn from_chat(msg: &ChatMessage) -> Self {
        let role = match msg.role {
            ChatRole::System => InternalRole::System,
            ChatRole::User => InternalRole::User,
            ChatRole::Assistant => InternalRole::Assistant,
            ChatRole::Tool => InternalRole::Tool,
        };
        Self {
            role,
            content: msg.content.clone(),
            content_blocks: None,
            reasoning_content: msg.reasoning_content.clone(),
            tool_calls: msg
                .tool_calls
                .iter()
                .map(InternalToolCall::from_formatted)
                .collect(),
            tool_call_id: msg.tool_call_id.clone(),
            tools: Vec::new(),
        }
    }

    fn synthetic_system() -> Self {
        Self {
            role: InternalRole::System,
            content: String::new(),
            content_blocks: None,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tools: Vec::new(),
        }
    }
}

fn merge_tool_messages(messages: Vec<InternalMessage>) -> Vec<InternalMessage> {
    let mut merged: Vec<InternalMessage> = Vec::new();
    for msg in messages {
        match msg.role {
            InternalRole::Tool => {
                let block = ContentBlock::ToolResult {
                    tool_use_id: msg.tool_call_id.clone().unwrap_or_default(),
                    content: msg.content.clone(),
                };
                if let Some(last) = merged.last_mut() {
                    if last.role == InternalRole::User && last.content_blocks.is_some() {
                        if let Some(blocks) = last.content_blocks.as_mut() {
                            blocks.push(block);
                        }
                        continue;
                    }
                }
                merged.push(InternalMessage {
                    role: InternalRole::User,
                    content: String::new(),
                    content_blocks: Some(vec![block]),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tools: Vec::new(),
                });
            }
            InternalRole::User => {
                let blocks = vec![ContentBlock::Text(msg.content.clone())];
                if let Some(last) = merged.last_mut() {
                    if last.role == InternalRole::User && last.content_blocks.is_some() {
                        if let Some(existing) = last.content_blocks.as_mut() {
                            existing.extend(blocks);
                        }
                        continue;
                    }
                }
                let mut new_msg = msg;
                new_msg.content_blocks = Some(blocks);
                merged.push(new_msg);
            }
            _ => merged.push(msg),
        }
    }
    merged
}

fn sort_tool_results_by_call_order(messages: &mut [InternalMessage]) {
    let mut last_tool_call_order: HashMap<String, usize> = HashMap::new();
    for msg in messages.iter_mut() {
        match msg.role {
            InternalRole::Assistant if !msg.tool_calls.is_empty() => {
                last_tool_call_order.clear();
                for (idx, tc) in msg.tool_calls.iter().enumerate() {
                    if let Some(id) = tc.id.as_ref().filter(|id| !id.is_empty()) {
                        last_tool_call_order.insert(id.clone(), idx);
                    }
                }
            }
            InternalRole::User => {
                let Some(blocks) = msg.content_blocks.as_mut() else {
                    continue;
                };
                let tool_count = blocks.iter().filter(|b| b.is_tool_result()).count();
                if tool_count <= 1 || last_tool_call_order.is_empty() {
                    continue;
                }
                let mut tool_blocks: Vec<ContentBlock> = blocks
                    .iter()
                    .filter(|b| b.is_tool_result())
                    .cloned()
                    .collect();
                tool_blocks.sort_by_key(|block| match block {
                    ContentBlock::ToolResult { tool_use_id, .. } => {
                        *last_tool_call_order.get(tool_use_id).unwrap_or(&0)
                    }
                    ContentBlock::Text(_) => 0,
                });
                let mut sorted_iter = tool_blocks.into_iter();
                for block in blocks.iter_mut() {
                    if block.is_tool_result() {
                        if let Some(next) = sorted_iter.next() {
                            *block = next;
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn attach_tools(messages: &mut Vec<InternalMessage>, tools: &[OrderedToolDefinition]) {
    if tools.is_empty() {
        return;
    }
    if messages
        .first()
        .map(|msg| msg.role != InternalRole::System)
        .unwrap_or(true)
    {
        messages.insert(0, InternalMessage::synthetic_system());
    }
    if let Some(first) = messages.first_mut() {
        first.tools = tools.to_vec();
    }
}

fn find_last_user_index(messages: &[InternalMessage]) -> isize {
    for idx in (0..messages.len()).rev() {
        let role = messages[idx].role;
        if role == InternalRole::User || (role == InternalRole::System && idx > 0) {
            if let Some(blocks) = messages[idx].content_blocks.as_ref() {
                if !blocks.is_empty() && !blocks.iter().any(ContentBlock::is_text_like) {
                    continue;
                }
            }
            return idx as isize;
        }
    }
    -1
}

fn drop_thinking_messages(messages: &mut [InternalMessage]) {
    let last_user_idx = find_last_user_index(messages);
    for (idx, msg) in messages.iter_mut().enumerate() {
        let keep = matches!(
            msg.role,
            InternalRole::User | InternalRole::System | InternalRole::Tool
        ) || idx as isize >= last_user_idx;
        if !keep && msg.role == InternalRole::Assistant {
            msg.reasoning_content = None;
        }
    }
}

fn reasoning_effort_prompt(index: usize, thinking_active: bool, effort: ReasoningEffort) -> String {
    if !thinking_active || index != 0 {
        return String::new();
    }
    let budget = match effort {
        ReasoningEffort::Low => 50u8,
        ReasoningEffort::High => 75u8,
        ReasoningEffort::Max => 100u8,
        ReasoningEffort::Off => return String::new(),
    };
    format!(
        "{REASONING_EFFORT_TEMPLATE_PREFIX}{budget}{REASONING_EFFORT_TEMPLATE_SUFFIX}"
    )
}

fn render_message(
    index: usize,
    messages: &[InternalMessage],
    thinking_active: bool,
    last_user_idx: isize,
    drop_thinking: bool,
    reasoning_effort: ReasoningEffort,
) -> SpannedPrompt {
    let msg = &messages[index];
    let role = msg.role;

    let effort_prompt = reasoning_effort_prompt(index, thinking_active, reasoning_effort);
    let mut out = PromptBuilder::new();
    if index == 0 && (!effort_prompt.is_empty() || role == InternalRole::System) {
        out.push_special(SYSTEM_TOKEN);
    }
    out.push_plain(&effort_prompt);

    match role {
        InternalRole::System => {
            if index > 0 {
                out.push_special(SYSTEM_TOKEN);
            }
            out.push_plain(&msg.content);
            if !msg.tools.is_empty() {
                out.push_plain("\n\n");
                out.push_spanned(&render_tools(&msg.tools));
            }
        }
        InternalRole::User => {
            out.push_special(USER_TOKEN);
            if let Some(blocks) = msg.content_blocks.as_ref() {
                let parts: Vec<SpannedPrompt> = blocks
                    .iter()
                    .map(|block| match block {
                        ContentBlock::Text(text) => plain_prompt(text),
                        ContentBlock::ToolResult { content, .. } => {
                            let mut p = PromptBuilder::new();
                            p.push_plain(TOOL_RESULT_START);
                            p.push_plain(content);
                            p.push_plain(TOOL_RESULT_END);
                            p.finish()
                        }
                    })
                    .collect();
                out.push_spanned(&join_spanned(&parts, "\n\n"));
            } else {
                out.push_plain(&msg.content);
            }
        }
        InternalRole::Assistant => {
            let tool_calls_prompt = if msg.tool_calls.is_empty() {
                None
            } else {
                let calls: Vec<FormattedToolCall> = msg
                    .tool_calls
                    .iter()
                    .map(|tc| FormattedToolCall {
                        id: tc.id.clone(),
                        name: tc.name.clone(),
                        arguments: tc.arguments.clone(),
                    })
                    .collect();
                let mut p = PromptBuilder::new();
                p.push_plain("\n\n");
                p.push_spanned(&render_tool_calls_block_prompt(&calls));
                Some(p.finish())
            };

            let summary_content = msg.content.as_str();
            let rc = msg.reasoning_content.as_deref().unwrap_or("");
            let thinking_part = if thinking_active
                && (!drop_thinking || index as isize > last_user_idx)
            {
                let mut p = PromptBuilder::new();
                p.push_assistant_content(rc);
                p.push_special(THINK_END);
                p
            } else {
                PromptBuilder::new()
            };
            out.push_spanned(&thinking_part.finish());
            out.push_assistant_content(summary_content);
            if let Some(tool_calls_prompt) = tool_calls_prompt {
                out.push_spanned(&tool_calls_prompt);
            }
            out.push_special(EOS_TOKEN);
        }
        InternalRole::Tool => {
            // Tool messages are always merged into user content blocks beforehand.
            out.push_special(USER_TOKEN);
            let mut p = PromptBuilder::new();
            p.push_plain(TOOL_RESULT_START);
            p.push_plain(&msg.content);
            p.push_plain(TOOL_RESULT_END);
            out.push_spanned(&p.finish());
        }
    }

    if index + 1 < messages.len() && messages[index + 1].role != InternalRole::Assistant {
        return out.finish();
    }

    if role == InternalRole::User || (role == InternalRole::System && index > 0) {
        out.push_special(ASSISTANT_TOKEN);
        if !drop_thinking && thinking_active {
            out.push_special(THINK_START);
        } else if drop_thinking && thinking_active && index as isize >= last_user_idx {
            out.push_special(THINK_START);
        } else {
            out.push_special(THINK_END);
        }
    }

    out.finish()
}

fn format_prompt_with_ordered_tools(
    messages: &[ChatMessage],
    tools: &[OrderedToolDefinition],
    mode: ThinkingMode,
    effort: ReasoningEffort,
    drop_thinking: bool,
) -> SpannedPrompt {
    let thinking_active = mode == ThinkingMode::Thinking && effort != ReasoningEffort::Off;
    let mut internal: Vec<InternalMessage> = messages
        .iter()
        .map(InternalMessage::from_chat)
        .collect();
    internal = merge_tool_messages(internal);
    sort_tool_results_by_call_order(&mut internal);
    attach_tools(&mut internal, tools);

    let mut effective_drop_thinking = drop_thinking;
    if internal.iter().any(|msg| !msg.tools.is_empty()) {
        effective_drop_thinking = false;
    }
    if thinking_active && effective_drop_thinking {
        drop_thinking_messages(&mut internal);
    }

    let last_user_idx = find_last_user_index(&internal);
    let mut out = PromptBuilder::new();
    out.push_special(BOS_TOKEN);
    for idx in 0..internal.len() {
        out.push_spanned(&render_message(
            idx,
            &internal,
            thinking_active,
            last_user_idx,
            effective_drop_thinking,
            effort,
        ));
    }
    out.finish()
}

/// Format a DeepSeek V4.1 chat prompt using ordered tool function schemas,
/// returning both the exact prompt text and control-token spans.
pub fn format_deepseek_v41_prompt_ordered(
    messages: &[ChatMessage],
    tools: &[OrderedToolDefinition],
    mode: ThinkingMode,
    effort: ReasoningEffort,
    drop_thinking: bool,
) -> SpannedPrompt {
    let prompt = format_prompt_with_ordered_tools(messages, tools, mode, effort, drop_thinking);
    register_prompt_spans(&prompt.text, &prompt.special_spans);
    prompt
}

/// Format a DeepSeek V4.1 chat prompt and return both the exact text and
/// control-token spans (for literal-safe tokenization).
pub fn format_deepseek_v41_prompt_spanned(
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    mode: ThinkingMode,
    effort: ReasoningEffort,
    drop_thinking: bool,
) -> SpannedPrompt {
    let ordered: Vec<OrderedToolDefinition> = tools
        .iter()
        .map(OrderedToolDefinition::from_tool_definition)
        .collect();
    format_prompt_with_ordered_tools(messages, &ordered, mode, effort, drop_thinking)
}

/// Format a DeepSeek V4.1 chat prompt from messages, tools, thinking mode,
/// reasoning effort, and thinking-history policy.
///
/// Mirrors the DeepSeek-V4.1 reference encoder byte-for-byte:
/// - starts with [`BOS_TOKEN`] and emits `<｜System｜>` framing plus the
///   numeric reasoning-effort prefix in thinking mode,
/// - attaches tools to the first system message (inserting an empty system
///   message when needed), matching oMLX's chat-template wrapper,
/// - merges `tool` messages into user `<tool_result>` blocks and sorts results
///   by the preceding assistant's tool-call order,
/// - preserves mid-conversation system messages inline,
/// - keeps historical reasoning when tools are present or `drop_thinking` is
///   `false`, otherwise dropping reasoning before the last user turn,
/// - ends with `<｜Assistant｜><think>` in active thinking mode or
///   `<｜Assistant｜></think>` in chat mode.
pub fn format_deepseek_v41_prompt(
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
    mode: ThinkingMode,
    effort: ReasoningEffort,
    drop_thinking: bool,
) -> String {
    format_deepseek_v41_prompt_spanned(messages, tools, mode, effort, drop_thinking).text
}

// ---------------------------------------------------------------------------
// Control-token span registry (bridge between API handlers and server encode)
// ---------------------------------------------------------------------------

const MAX_REGISTERED_PROMPTS: usize = 64;

static PROMPT_SPANS: OnceLock<Mutex<Vec<(String, Vec<(usize, usize)>)>>> = OnceLock::new();

/// Remember the control-token spans for a newly rendered prompt so the serving
/// backend can encode user/tool content literally while keeping template
/// control tokens intact.
pub fn register_prompt_spans(prompt: &str, spans: &[(usize, usize)]) {
    if spans.is_empty() {
        return;
    }
    let mutex = PROMPT_SPANS.get_or_init(|| Mutex::new(Vec::new()));
    let Ok(mut entries) = mutex.lock() else {
        return;
    };
    if let Some(pos) = entries.iter().position(|(cached, _)| cached == prompt) {
        entries.remove(pos);
    }
    entries.insert(0, (prompt.to_string(), spans.to_vec()));
    if entries.len() > MAX_REGISTERED_PROMPTS {
        entries.truncate(MAX_REGISTERED_PROMPTS);
    }
}

/// Look up registered control-token spans for a rendered prompt.
pub fn lookup_prompt_spans(prompt: &str) -> Option<Vec<(usize, usize)>> {
    let mutex = PROMPT_SPANS.get_or_init(|| Mutex::new(Vec::new()));
    let entries = mutex.lock().ok()?;
    entries
        .iter()
        .find(|(cached, _)| cached == prompt)
        .map(|(_, spans)| spans.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOS: &str = BOS_TOKEN;
    const SYSTEM: &str = SYSTEM_TOKEN;
    const USER: &str = USER_TOKEN;
    const ASSISTANT: &str = ASSISTANT_TOKEN;

    #[test]
    fn exact_unicode_markers() {
        assert_eq!(BOS_TOKEN, "<｜begin▁of▁sentence｜>");
        assert_eq!(EOS_TOKEN, "<｜end▁of▁sentence｜>");
        assert_eq!(USER_TOKEN, "<｜User｜>");
        assert_eq!(ASSISTANT_TOKEN, "<｜Assistant｜>");
        assert_eq!(SYSTEM_TOKEN, "<｜System｜>");
        assert_eq!(THINK_START, "<think>");
        assert_eq!(THINK_END, "</think>");
        assert_eq!(DSML_TOKEN, "｜DSML｜");
        assert_eq!(TOOL_CALL_START, "<｜DSML｜ calls>");
        assert_eq!(TOOL_CALL_END, "</｜DSML｜ calls>");
        assert_eq!(TOOL_INVOKE_OPEN_PREFIX, "<｜DSML｜ invoke ");
        assert_eq!(TOOL_INVOKE_CLOSE, "</｜DSML｜ invoke>");
        assert_eq!(TOOL_PARAM_OPEN_PREFIX, "<｜DSML｜ parameter ");
        assert_eq!(TOOL_PARAM_CLOSE, "</｜DSML｜ parameter>");
    }

    #[test]
    fn python_json_formatting_and_order() {
        let ordered = OrderedJson::parse_str(
            r#"{"type":"object","description":"x","properties":{"b":{"type":"integer"},"a":{"type":"string"}},"required":["a","b"]}"#,
        )
        .unwrap();
        assert_eq!(
            ordered.to_json_string(),
            r#"{"type": "object", "description": "x", "properties": {"b": {"type": "integer"}, "a": {"type": "string"}}, "required": ["a", "b"]}"#
        );

        let from_value = ordered_from_schema_value(&serde_json::json!({
            "required": ["query"],
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "type": "object"
        }));
        assert_eq!(
            from_value.to_json_string(),
            r#"{"type": "object", "properties": {"limit": {"type": "integer"}, "query": {"type": "string"}}, "required": ["query"]}"#
        );
    }

    #[test]
    fn reasoning_effort_and_chat_modes() {
        let msgs = vec![
            ChatMessage::system("You are helpful."),
            ChatMessage::user("Hello!"),
        ];

        let chat_prompt = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Chat,
            ReasoningEffort::High,
            true,
        );
        assert_eq!(
            chat_prompt,
            format!("{BOS}{SYSTEM}You are helpful.{USER}Hello!{ASSISTANT}{THINK_END}",
                BOS = BOS_TOKEN, SYSTEM = SYSTEM_TOKEN, USER = USER_TOKEN,
                ASSISTANT = ASSISTANT_TOKEN, THINK_END = THINK_END)
        );
        assert!(!is_thought_prefilled(ThinkingMode::Chat, ReasoningEffort::High));

        let off_prompt = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::Off,
            true,
        );
        assert_eq!(off_prompt, chat_prompt);
        assert!(!is_thought_prefilled(ThinkingMode::Thinking, ReasoningEffort::Off));

        let high = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        );
        assert_eq!(
            high,
            format!(
                "{BOS}{SYSTEM}Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nYou are helpful.{USER}Hello!{ASSISTANT}{THINK_START}",
                BOS = BOS_TOKEN, SYSTEM = SYSTEM_TOKEN, USER = USER_TOKEN,
                ASSISTANT = ASSISTANT_TOKEN, THINK_START = THINK_START
            )
        );
        assert!(is_thought_prefilled(ThinkingMode::Thinking, ReasoningEffort::High));

        let low = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::Low,
            true,
        );
        assert!(low.contains("Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)\n\nYou are helpful."));

        let max = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::Max,
            true,
        );
        assert!(max.contains("Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)\n\nYou are helpful."));
    }

    #[test]
    fn thinking_without_system_emits_system_token_and_effort_prefix() {
        let msgs = vec![ChatMessage::user("Hi")];
        let prompt = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        );
        assert_eq!(
            prompt,
            format!(
                "{BOS}{SYSTEM}Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n{USER}Hi{ASSISTANT}{THINK_START}"
            )
        );
    }

    #[test]
    fn exact_tools_template_and_python_json_spacing() {
        let tools = vec![ToolDefinition {
            name: "search".to_string(),
            description: "Search docs".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }),
        }];
        // Ordered schema comes from the original JSON order when supplied by the
        // server; ToolDefinition enters through serde_json's map (sorted keys).
        let ordered_tools = vec![OrderedToolDefinition {
            name: "search".to_string(),
            description: Some("Search docs".to_string()),
            parameters: Some(
                OrderedJson::parse_str(
                    r#"{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}"#,
                )
                .unwrap(),
            ),
        }];
        let msgs = vec![ChatMessage::system("Be helpful."), ChatMessage::user("Find info")];
        let prompt = format_deepseek_v41_prompt_ordered(
            &msgs,
            &ordered_tools,
            ThinkingMode::Chat,
            ReasoningEffort::Off,
            true,
        )
        .into_string();

        let expected_tools = format!(
            "## Tools\n\n\
You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"{TOOL_CALL_START}\" block like the following:\n\n\
{TOOL_CALL_START}\n\
{TOOL_INVOKE_OPEN_PREFIX}name=\"$TOOL_NAME\">\n\
{TOOL_PARAM_OPEN_PREFIX}name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE{TOOL_PARAM_CLOSE}\n\
...\n\
{TOOL_INVOKE_CLOSE}\n\
{TOOL_INVOKE_OPEN_PREFIX}name=\"$TOOL_NAME2\">\n\
...\n\
{TOOL_INVOKE_CLOSE}\n\
{TOOL_CALL_END}\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by {THINK_START}), you MUST output your complete reasoning inside {THINK_START}...{THINK_END} BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after {THINK_END} with tool calls or final response.\n\n\
### Available Tool Schemas\n\n\
{{\"name\": \"search\", \"description\": \"Search docs\", \"parameters\": {{\"type\": \"object\", \"properties\": {{\"query\": {{\"type\": \"string\"}}}}, \"required\": [\"query\"]}}}}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
        );
        let expected = format!(
            "{BOS}{SYSTEM}Be helpful.\n\n{expected_tools}{USER}Find info{ASSISTANT}{THINK_END}"
        );
        assert_eq!(prompt, expected);

        // ToolDefinition path also renders tools without the OpenAI wrapper.
        let prompt2 = format_deepseek_v41_prompt(
            &msgs,
            &tools,
            ThinkingMode::Chat,
            ReasoningEffort::Off,
            true,
        );
        assert!(prompt2.contains(&format!("{SYSTEM}Be helpful.\n\n## Tools")));
        assert!(prompt2.contains("\"name\": \"search\""));
        assert!(!prompt2.contains("\"type\": \"function\""));
        assert!(prompt2.ends_with(&format!("{USER}Find info{ASSISTANT}{THINK_END}")));
    }

    #[test]
    fn tools_without_system_insert_empty_system_message() {
        let tools = vec![ToolDefinition {
            name: "ping".to_string(),
            description: "Ping".to_string(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        }];
        let msgs = vec![ChatMessage::user("Hi")];
        let prompt = format_deepseek_v41_prompt(
            &msgs,
            &tools,
            ThinkingMode::Chat,
            ReasoningEffort::Off,
            true,
        );
        assert!(prompt.starts_with(&format!("{BOS}{SYSTEM}\n\n## Tools\n")));
        assert!(prompt.ends_with(&format!("{USER}Hi{ASSISTANT}{THINK_END}")));
    }

    #[test]
    fn drop_thinking_rules_and_tool_loop_history() {
        let msgs = vec![
            ChatMessage::user("Turn 1"),
            ChatMessage::assistant("Answer 1").with_reasoning("Old thought"),
            ChatMessage::user("Turn 2"),
            ChatMessage::assistant("")
                .with_reasoning("Active tool thought")
                .with_tool_calls(vec![FormattedToolCall {
                    id: Some("call_1".to_string()),
                    name: "get_weather".to_string(),
                    arguments: r#"{"city":"Perth","days":3}"#.to_string(),
                }]),
            ChatMessage::tool(r#"{"temp_c":24}"#, Some("call_1".to_string())),
        ];

        let dropped = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        );
        assert!(!dropped.contains("Old thought"));
        // Historical default turn closes thinking explicitly.
        assert!(dropped.contains(&format!(
            "{USER}Turn 1{ASSISTANT}{THINK_END}Answer 1{EOS_TOKEN}{USER}Turn 2{ASSISTANT}{THINK_START}Active tool thought{THINK_END}"
        )));
        assert!(dropped.contains(TOOL_CALL_START));
        assert!(dropped.contains(&format!(
            "{TOOL_INVOKE_OPEN_PREFIX}name=\"get_weather\">\n\
{TOOL_PARAM_OPEN_PREFIX}name=\"city\" string=\"true\">Perth{TOOL_PARAM_CLOSE}\n\
{TOOL_PARAM_OPEN_PREFIX}name=\"days\" string=\"false\">3{TOOL_PARAM_CLOSE}\n\
{TOOL_INVOKE_CLOSE}"
        )));
        assert!(dropped.contains(&format!(
            "{EOS_TOKEN}{USER}{TOOL_RESULT_START}{{\"temp_c\":24}}{TOOL_RESULT_END}{ASSISTANT}{THINK_START}"
        )));
        assert!(!dropped.contains("function_results"));
        assert!(!dropped.contains("<\u{FF5C}DSML\u{FF5C} result>"));

        let kept = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            false,
        );
        assert!(kept.contains(&format!(
            "{USER}Turn 1{ASSISTANT}{THINK_START}Old thought{THINK_END}Answer 1{EOS_TOKEN}"
        )));
        assert!(kept.contains(&format!(
            "{USER}Turn 2{ASSISTANT}{THINK_START}Active tool thought{THINK_END}"
        )));
    }

    #[test]
    fn tools_present_keep_historical_thinking_even_when_drop_thinking_true() {
        let msgs = vec![
            ChatMessage::system("Sys"),
            ChatMessage::user("Turn 1"),
            ChatMessage::assistant("Answer 1").with_reasoning("Old thought"),
            ChatMessage::user("Turn 2"),
        ];
        let tools = vec![ToolDefinition {
            name: "ping".to_string(),
            description: "Ping".to_string(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
        }];
        let prompt = format_deepseek_v41_prompt(
            &msgs,
            &tools,
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        );
        assert!(prompt.contains(&format!(
            "{USER}Turn 1{ASSISTANT}{THINK_START}Old thought{THINK_END}Answer 1{EOS_TOKEN}"
        )));
        assert!(prompt.ends_with(&format!("{USER}Turn 2{ASSISTANT}{THINK_START}")));
    }

    #[test]
    fn consecutive_tool_results_merged_and_sorted_by_call_order() {
        let msgs = vec![
            ChatMessage::user("Check weather and time"),
            ChatMessage::assistant("").with_tool_calls(vec![
                FormattedToolCall {
                    id: Some("call_1".to_string()),
                    name: "get_weather".to_string(),
                    arguments: r#"{"city":"Perth"}"#.to_string(),
                },
                FormattedToolCall {
                    id: Some("call_2".to_string()),
                    name: "get_time".to_string(),
                    arguments: "{}".to_string(),
                },
            ]),
            ChatMessage::tool(r#"{"time":"12:00"}"#, Some("call_2".to_string())),
            ChatMessage::tool(r#"{"temp_c":24}"#, Some("call_1".to_string())),
        ];

        let prompt = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        );
        let expected_turn = format!(
            "{EOS_TOKEN}{USER}{TOOL_RESULT_START}{{\"temp_c\":24}}{TOOL_RESULT_END}\n\n{TOOL_RESULT_START}{{\"time\":\"12:00\"}}{TOOL_RESULT_END}{ASSISTANT}{THINK_START}"
        );
        assert!(prompt.ends_with(&expected_turn));
        // Empty-argument invocation uses the reference's blank line.
        assert!(prompt.contains(&format!(
            "{TOOL_INVOKE_OPEN_PREFIX}name=\"get_time\">\n\n{TOOL_INVOKE_CLOSE}"
        )));
    }

    #[test]
    fn mid_conversation_system_messages_render_inline() {
        let msgs = vec![
            ChatMessage::system("Top sys"),
            ChatMessage::user("Hi"),
            ChatMessage::system("Mid sys"),
            ChatMessage::assistant("Reply"),
            ChatMessage::user("Next"),
        ];
        let prompt = format_deepseek_v41_prompt(
            &msgs,
            &[],
            ThinkingMode::Chat,
            ReasoningEffort::Off,
            true,
        );
        assert_eq!(
            prompt,
            format!(
                "{BOS}{SYSTEM}Top sys{USER}Hi{SYSTEM}Mid sys{ASSISTANT}{THINK_END}Reply{EOS_TOKEN}{USER}Next{ASSISTANT}{THINK_END}"
            )
        );
    }

    #[test]
    fn exact_multiturn_tool_call_and_result_parity() {
        let msgs = vec![
            ChatMessage::system("You are a tool user."),
            ChatMessage::user("Weather in Perth?"),
            ChatMessage::assistant("Checking.")
                .with_reasoning("Need forecast.")
                .with_tool_calls(vec![FormattedToolCall {
                    id: Some("call_1".to_string()),
                    name: "get_weather".to_string(),
                    arguments: r#"{"city":"Perth","days":3,"opts":{"metric":true}}"#.to_string(),
                }]),
            ChatMessage::tool(r#"{"temp_c":24}"#, Some("call_1".to_string())),
        ];
        let tools = vec![ToolDefinition {
            name: "get_weather".to_string(),
            description: "Get forecast".to_string(),
            parameters: serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        }];
        let prompt = format_deepseek_v41_prompt(
            &msgs,
            &tools,
            ThinkingMode::Thinking,
            ReasoningEffort::Max,
            true,
        );
        let arguments = format!(
            "{TOOL_PARAM_OPEN_PREFIX}name=\"city\" string=\"true\">Perth{TOOL_PARAM_CLOSE}\n\
{TOOL_PARAM_OPEN_PREFIX}name=\"days\" string=\"false\">3{TOOL_PARAM_CLOSE}\n\
{TOOL_PARAM_OPEN_PREFIX}name=\"opts\" string=\"false\">{{\"metric\": true}}{TOOL_PARAM_CLOSE}"
        );
        let system = format!(
            "{SYSTEM}Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)\n\nYou are a tool user.\n\n## Tools\n\n"
        );
        assert!(prompt.starts_with(&format!("{BOS}{system}")));
        assert!(prompt.contains(&format!(
            "{USER}Weather in Perth?{ASSISTANT}{THINK_START}Need forecast.{THINK_END}Checking.\n\n{TOOL_CALL_START}\n{TOOL_INVOKE_OPEN_PREFIX}name=\"get_weather\">\n{arguments}\n{TOOL_INVOKE_CLOSE}\n{TOOL_CALL_END}{EOS_TOKEN}{USER}{TOOL_RESULT_START}{{\"temp_c\":24}}{TOOL_RESULT_END}{ASSISTANT}{THINK_START}"
        )));
    }

    // system_tools_thinking_high
const SYSTEM_TOOLS_THINKING_HIGH: &str = r#"<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

You are helpful.

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "search", "description": "Search docs", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "description": "Max hits"}}, "required": ["query"]}}
{"name": "get_weather", "description": "Get forecast", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>Find info<｜Assistant｜><think>"#;

// multiturn_tools_results
const MULTITURN_TOOLS_RESULTS: &str = r#"<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)

You are a tool user.

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{"name": "search", "description": "Search docs", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "description": "Max hits"}}, "required": ["query"]}}
{"name": "get_weather", "description": "Get forecast", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
<｜User｜>Weather in Perth?<｜Assistant｜><think>Need forecast.</think>Checking.

<｜DSML｜ calls>
<｜DSML｜ invoke name="get_weather">
<｜DSML｜ parameter name="city" string="true">Perth</｜DSML｜ parameter>
<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>
<｜DSML｜ parameter name="opts" string="false">{"metric": true}</｜DSML｜ parameter>
</｜DSML｜ invoke>
<｜DSML｜ invoke name="get_time">

</｜DSML｜ invoke>
</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>{"temp_c":24}</tool_result>

<tool_result>{"time":"12:00"}</tool_result><｜Assistant｜><think></think>It is 24C at 12:00.<｜end▁of▁sentence｜>"#;

// no_tools_drop_thinking
const NO_TOOLS_DROP_THINKING: &str = r#"<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

<｜User｜>Turn 1<｜Assistant｜></think>Answer 1<｜end▁of▁sentence｜><｜User｜>Turn 2<｜Assistant｜><think>Active tool thought</think>

<｜DSML｜ calls>
<｜DSML｜ invoke name="get_weather">
<｜DSML｜ parameter name="city" string="true">Perth</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>{"temp_c":24}</tool_result><｜Assistant｜><think>"#;

// mid_system_chat
const MID_SYSTEM_CHAT: &str = r#"<｜begin▁of▁sentence｜><｜System｜>Top sys<｜User｜>Hi<｜System｜>Mid sys<｜User｜>Next<｜Assistant｜></think>"#;



    #[test]
    fn matches_reference_encoder_byte_for_byte() {
        let search_tool = OrderedToolDefinition {
            name: "search".to_string(),
            description: Some("Search docs".to_string()),
            parameters: Some(
                OrderedJson::parse_str(
                    r#"{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer","description":"Max hits"}},"required":["query"]}"#,
                )
                .unwrap(),
            ),
        };
        let weather_tool = OrderedToolDefinition {
            name: "get_weather".to_string(),
            description: Some("Get forecast".to_string()),
            parameters: Some(
                OrderedJson::parse_str(
                    r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}"#,
                )
                .unwrap(),
            ),
        };
        let tools = vec![search_tool, weather_tool];

        let msgs = vec![
            ChatMessage::system("You are helpful."),
            ChatMessage::user("Find info"),
        ];
        let prompt = format_deepseek_v41_prompt_ordered(
            &msgs,
            &tools,
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        )
        .into_string();
        assert_eq!(prompt, SYSTEM_TOOLS_THINKING_HIGH);

        let multiturn = vec![
            ChatMessage::system("You are a tool user."),
            ChatMessage::user("Weather in Perth?"),
            ChatMessage::assistant("Checking.")
                .with_reasoning("Need forecast.")
                .with_tool_calls(vec![
                    FormattedToolCall {
                        id: Some("call_1".to_string()),
                        name: "get_weather".to_string(),
                        arguments: r#"{"city":"Perth","days":3,"opts":{"metric":true}}"#.to_string(),
                    },
                    FormattedToolCall {
                        id: Some("call_2".to_string()),
                        name: "get_time".to_string(),
                        arguments: "{}".to_string(),
                    },
                ]),
            ChatMessage::tool(r#"{"time":"12:00"}"#, Some("call_2".to_string())),
            ChatMessage::tool(r#"{"temp_c":24}"#, Some("call_1".to_string())),
            ChatMessage::assistant("It is 24C at 12:00."),
        ];
        let prompt = format_deepseek_v41_prompt_ordered(
            &multiturn,
            &tools,
            ThinkingMode::Thinking,
            ReasoningEffort::Max,
            true,
        )
        .into_string();
        assert_eq!(prompt, MULTITURN_TOOLS_RESULTS);

        let no_tools = vec![
            ChatMessage::user("Turn 1"),
            ChatMessage::assistant("Answer 1").with_reasoning("Old thought"),
            ChatMessage::user("Turn 2"),
            ChatMessage::assistant("")
                .with_reasoning("Active tool thought")
                .with_tool_calls(vec![FormattedToolCall {
                    id: Some("call_1".to_string()),
                    name: "get_weather".to_string(),
                    arguments: r#"{"city":"Perth"}"#.to_string(),
                }]),
            ChatMessage::tool(r#"{"temp_c":24}"#, Some("call_1".to_string())),
        ];
        let prompt = format_deepseek_v41_prompt(
            &no_tools,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        );
        assert_eq!(prompt, NO_TOOLS_DROP_THINKING);

        let mid = vec![
            ChatMessage::system("Top sys"),
            ChatMessage::user("Hi"),
            ChatMessage::system("Mid sys"),
            ChatMessage::user("Next"),
        ];
        let prompt = format_deepseek_v41_prompt(
            &mid,
            &[],
            ThinkingMode::Chat,
            ReasoningEffort::Off,
            true,
        );
        assert_eq!(prompt, MID_SYSTEM_CHAT);
    }

    #[test]
    fn user_message_image_placeholders_are_recorded_as_special_spans() {
        let img = crate::vision::IMAGE_PLACEHOLDER;
        let msgs = vec![ChatMessage::user(format!("Compare {img} and {img} please"))];
        let spanned = format_deepseek_v41_prompt_spanned(
            &msgs,
            &[],
            ThinkingMode::Thinking,
            ReasoningEffort::High,
            true,
        );
        let img_spans: Vec<&str> = spanned
            .special_spans
            .iter()
            .map(|&(s, e)| &spanned.text[s..e])
            .filter(|&tok| tok == img)
            .collect();
        assert_eq!(img_spans.len(), 2, "expected 2 IMAGE_PLACEHOLDER special spans");
    }

}
