//! Streaming output parser for DeepSeek V4.1 (`<think>...</think>` and DSML tool calls).

use crate::chat_template::{
    EOS_TOKEN, THINK_END, THINK_START, TOOL_CALL_END, TOOL_CALL_START, TOOL_INVOKE_CLOSE,
    TOOL_INVOKE_OPEN_PREFIX, TOOL_PARAM_CLOSE, TOOL_PARAM_OPEN_PREFIX,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// A validated tool invocation parsed from a DSML block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    /// Invoked function/tool name.
    pub name: String,
    /// Validated compact JSON object string representing tool arguments.
    pub arguments: String,
}

/// Incremental output returned by [`DeepSeekV41OutputParser::push_text`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedDelta {
    /// Newly emitted reasoning/thought text.
    pub reasoning_delta: String,
    /// Newly emitted assistant content text.
    pub content_delta: String,
    /// `true` once [`EOS_TOKEN`] has been observed.
    pub is_stop: bool,
}

/// Final flushed output returned by [`DeepSeekV41OutputParser::finalize`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FinalizeResult {
    /// Any trailing reasoning text flushed from the partial-marker buffer.
    pub reasoning_delta: String,
    /// Any trailing content text (including raw fallback for malformed DSML).
    pub content_delta: String,
    /// All validated tool calls extracted during the stream or finalization.
    pub tool_calls: Vec<ParsedToolCall>,
    /// Final finish reason (`"tool_calls"`, `"stop"`, `"length"`, etc.).
    pub finish_reason: Option<String>,
}

/// Current state of [`DeepSeekV41OutputParser`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParserState {
    Content,
    Reasoning,
    Tool,
}

/// Streaming state-machine parser for DeepSeek V4.1 model output.
///
/// Handles:
/// - `<think>...</think>` reasoning spans (both explicit and prefilled via
///   [`Self::notify_prefilled_thought`]).
/// - `<｜DSML｜ calls>...</｜DSML｜ calls>` tool invocations with `string="true"`
///   and JSON-typed `string="false"` parameters.
/// - Partial marker buffering across arbitrary 1-char streaming splits.
/// - EOS occurring immediately after the final `</｜DSML｜ invoke>` without an
///   outer `</｜DSML｜ calls>` when `finish_reason == "stop"` (or EOS observed).
/// - Clean raw-content fallback whenever DSML is malformed or truncated.
#[derive(Debug, Clone)]
pub struct DeepSeekV41OutputParser {
    state: ParserState,
    buffer: String,
    tool_buffer: String,
    parsed_tool_calls: Vec<ParsedToolCall>,
    finish_reason: Option<String>,
    stopped: bool,
}

impl Default for DeepSeekV41OutputParser {
    fn default() -> Self {
        Self::new()
    }
}

impl DeepSeekV41OutputParser {
    /// Create a new parser in default [`ParserState::Content`] state.
    pub fn new() -> Self {
        Self {
            state: ParserState::Content,
            buffer: String::new(),
            tool_buffer: String::new(),
            parsed_tool_calls: Vec::new(),
            finish_reason: None,
            stopped: false,
        }
    }

    /// Current parser state.
    pub fn state(&self) -> ParserState {
        self.state
    }

    /// Whether [`EOS_TOKEN`] has already been seen.
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Inform the parser that the prompt already ended with an open `<think>` tag,
    /// switching immediately to [`ParserState::Reasoning`].
    pub fn notify_prefilled_thought(&mut self) {
        self.state = ParserState::Reasoning;
    }

    /// Record the generation finish reason (e.g., `"stop"`, `"length"`).
    pub fn notify_finish_reason(&mut self, reason: &str) {
        self.finish_reason = Some(reason.to_string());
    }

    /// Reset all parser state back to default [`ParserState::Content`].
    pub fn reset(&mut self) {
        self.state = ParserState::Content;
        self.buffer.clear();
        self.tool_buffer.clear();
        self.parsed_tool_calls.clear();
        self.finish_reason = None;
        self.stopped = false;
    }

    /// Feed a newly decoded UTF-8 text chunk into the streaming parser.
    pub fn push_text(&mut self, piece: &str) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        if self.stopped {
            delta.is_stop = true;
            return delta;
        }
        if piece.is_empty() {
            return delta;
        }

        match self.state {
            ParserState::Tool => self.tool_buffer.push_str(piece),
            ParserState::Content | ParserState::Reasoning => self.buffer.push_str(piece),
        }

        self.process(&mut delta);
        delta
    }

    /// Flush buffered state at end of generation and return extracted tool calls
    /// and the resolved finish reason.
    pub fn finalize(&mut self) -> FinalizeResult {
        let mut res = FinalizeResult::default();

        match self.state {
            ParserState::Content => {
                if !self.buffer.is_empty() {
                    res.content_delta.push_str(&self.buffer);
                    self.buffer.clear();
                }
            }
            ParserState::Reasoning => {
                if !self.buffer.is_empty() {
                    res.reasoning_delta.push_str(&self.buffer);
                    self.buffer.clear();
                }
            }
            ParserState::Tool => {
                let raw = std::mem::take(&mut self.tool_buffer);
                if !raw.is_empty() {
                    let is_clean_stop = self.finish_reason.as_deref() == Some("stop")
                        || (self.stopped && self.finish_reason.is_none());
                    let inner = raw.strip_prefix(TOOL_CALL_START).unwrap_or(&raw);
                    let parsed = if is_clean_stop && inner.trim_end().ends_with(TOOL_INVOKE_CLOSE) {
                        parse_dsml_invokes(inner)
                    } else {
                        None
                    };
                    if let Some(calls) = parsed {
                        self.parsed_tool_calls.extend(calls);
                    } else {
                        res.content_delta.push_str(&raw);
                    }
                }
                self.state = ParserState::Content;
            }
        }

        res.tool_calls = std::mem::take(&mut self.parsed_tool_calls);
        res.finish_reason = if !res.tool_calls.is_empty() {
            match self.finish_reason.as_deref() {
                None | Some("stop") => Some("tool_calls".to_string()),
                Some(other) => Some(other.to_string()),
            }
        } else if let Some(ref reason) = self.finish_reason {
            Some(reason.clone())
        } else if self.stopped {
            Some("stop".to_string())
        } else {
            None
        };

        res
    }

    fn process(&mut self, delta: &mut ParsedDelta) {
        loop {
            if self.stopped {
                delta.is_stop = true;
                return;
            }

            match self.state {
                ParserState::Content => {
                    let markers = [THINK_START, TOOL_CALL_START, EOS_TOKEN];
                    if let Some((pos, marker)) = find_earliest_marker(&self.buffer, &markers) {
                        delta.content_delta.push_str(&self.buffer[..pos]);
                        let after = pos + marker.len();
                        let rest = self.buffer[after..].to_string();
                        self.buffer.clear();

                        if marker == EOS_TOKEN {
                            self.stopped = true;
                            delta.is_stop = true;
                            return;
                        } else if marker == THINK_START {
                            self.state = ParserState::Reasoning;
                            self.buffer = rest;
                        } else {
                            // TOOL_CALL_START
                            self.state = ParserState::Tool;
                            self.tool_buffer.clear();
                            self.tool_buffer.push_str(TOOL_CALL_START);
                            self.tool_buffer.push_str(&rest);
                        }
                    } else {
                        let hold = longest_partial_prefix_len(&self.buffer, &markers);
                        let emit_len = self.buffer.len() - hold;
                        if emit_len > 0 {
                            delta.content_delta.push_str(&self.buffer[..emit_len]);
                            self.buffer.drain(..emit_len);
                        }
                        return;
                    }
                }
                ParserState::Reasoning => {
                    let markers = [THINK_END, EOS_TOKEN];
                    if let Some((pos, marker)) = find_earliest_marker(&self.buffer, &markers) {
                        delta.reasoning_delta.push_str(&self.buffer[..pos]);
                        let after = pos + marker.len();
                        let rest = self.buffer[after..].to_string();
                        self.buffer.clear();

                        if marker == EOS_TOKEN {
                            self.stopped = true;
                            delta.is_stop = true;
                            return;
                        } else {
                            // THINK_END
                            self.state = ParserState::Content;
                            self.buffer = rest;
                        }
                    } else {
                        let hold = longest_partial_prefix_len(&self.buffer, &markers);
                        let emit_len = self.buffer.len() - hold;
                        if emit_len > 0 {
                            delta.reasoning_delta.push_str(&self.buffer[..emit_len]);
                            self.buffer.drain(..emit_len);
                        }
                        return;
                    }
                }
                ParserState::Tool => {
                    let markers = [TOOL_CALL_END, EOS_TOKEN];
                    if let Some((pos, marker)) = find_earliest_marker(&self.tool_buffer, &markers) {
                        if marker == EOS_TOKEN {
                            // Truncate at EOS and let finalize() decide whether a trailing
                            // invoke-closed block is valid given finish_reason.
                            self.tool_buffer.truncate(pos);
                            self.stopped = true;
                            delta.is_stop = true;
                            return;
                        }

                        // TOOL_CALL_END matched.
                        let block_end = pos + TOOL_CALL_END.len();
                        let raw_block = self.tool_buffer[..block_end].to_string();
                        let remainder = self.tool_buffer[block_end..].to_string();
                        self.tool_buffer.clear();

                        let inner = &raw_block[TOOL_CALL_START.len()..pos];
                        if let Some(calls) = parse_dsml_invokes(inner) {
                            self.parsed_tool_calls.extend(calls);
                        } else {
                            // Malformed DSML falls back verbatim to content.
                            delta.content_delta.push_str(&raw_block);
                        }

                        self.state = ParserState::Content;
                        self.buffer = remainder;
                    } else {
                        // Still accumulating inside DSML tool block.
                        return;
                    }
                }
            }
        }
    }
}

fn find_earliest_marker<'a>(text: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &marker in markers {
        if let Some(pos) = text.find(marker) {
            match best {
                Some((best_pos, _)) if pos >= best_pos => {}
                _ => best = Some((pos, marker)),
            }
        }
    }
    best
}

/// Returns the byte length of the longest suffix of `text` that is a non-empty
/// proper prefix of at least one marker in `markers`.
fn longest_partial_prefix_len(text: &str, markers: &[&str]) -> usize {
    let max_marker_len = markers.iter().map(|m| m.len()).max().unwrap_or(0);
    if text.is_empty() || max_marker_len <= 1 {
        return 0;
    }
    let mut start = text.len().saturating_sub(max_marker_len - 1);
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    for (rel_idx, _) in text[start..].char_indices() {
        let suffix = &text[start + rel_idx..];
        if markers.iter().any(|m| m.starts_with(suffix)) {
            return suffix.len();
        }
    }
    0
}

/// Parse the body inside `<｜DSML｜ calls>...</｜DSML｜ calls>` into one or more
/// validated [`ParsedToolCall`]s. Returns `None` on any malformed DSML.
fn parse_dsml_invokes(inner: &str) -> Option<Vec<ParsedToolCall>> {
    let mut cursor = inner;
    let mut calls = Vec::new();

    loop {
        cursor = cursor.trim_start();
        if cursor.is_empty() {
            break;
        }
        let after_prefix = cursor.strip_prefix(TOOL_INVOKE_OPEN_PREFIX)?;
        let (attrs_str, mut body) = split_open_tag_attrs(after_prefix)?;
        let attrs = parse_xml_attrs(attrs_str)?;
        let name = attrs
            .iter()
            .find(|(k, _)| k == "name")
            .map(|(_, v)| v.as_str())?;
        if name.is_empty() {
            return None;
        }

        let mut params = Map::new();
        loop {
            let trimmed = body.trim_start();
            if let Some(after_close) = trimmed.strip_prefix(TOOL_INVOKE_CLOSE) {
                cursor = after_close;
                break;
            }
            let after_param_prefix = trimmed.strip_prefix(TOOL_PARAM_OPEN_PREFIX)?;
            let (p_attrs_str, after_param_open) = split_open_tag_attrs(after_param_prefix)?;
            let p_attrs = parse_xml_attrs(p_attrs_str)?;
            let param_name = p_attrs
                .iter()
                .find(|(k, _)| k == "name")
                .map(|(_, v)| v.clone())?;
            if param_name.is_empty() {
                return None;
            }
            let is_string = match p_attrs
                .iter()
                .find(|(k, _)| k == "string")
                .map(|(_, v)| v.as_str())
            {
                Some("true") | None => true,
                Some("false") => false,
                Some(_) => return None,
            };

            let close_pos = after_param_open.find(TOOL_PARAM_CLOSE)?;
            let raw_val = &after_param_open[..close_pos];
            let json_val = if is_string {
                Value::String(raw_val.to_string())
            } else {
                serde_json::from_str::<Value>(raw_val.trim()).ok()?
            };
            params.insert(param_name, json_val);
            body = &after_param_open[close_pos + TOOL_PARAM_CLOSE.len()..];
        }

        let arguments = serde_json::to_string(&Value::Object(params)).ok()?;
        calls.push(ParsedToolCall {
            name: name.to_string(),
            arguments,
        });
    }

    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

/// Split the attribute list of an opening tag up to the first unquoted `>`.
fn split_open_tag_attrs(s: &str) -> Option<(&str, &str)> {
    let mut quote: Option<char> = None;
    for (idx, c) in s.char_indices() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '"' | '\'' => quote = Some(c),
                '>' => return Some((&s[..idx], &s[idx + 1..])),
                _ => {}
            },
        }
    }
    None
}

/// Parse space-separated `key="value"` (or `key='value'`) XML-style attributes.
fn parse_xml_attrs(mut s: &str) -> Option<Vec<(String, String)>> {
    let mut attrs = Vec::new();
    loop {
        s = s.trim_start();
        if s.is_empty() {
            break;
        }
        let eq_pos = s.find('=')?;
        let key = s[..eq_pos].trim();
        if key.is_empty() || key.chars().any(char::is_whitespace) {
            return None;
        }
        s = s[eq_pos + 1..].trim_start();
        let mut chars = s.chars();
        let quote = chars.next()?;
        if quote != '"' && quote != '\'' {
            return None;
        }
        let rest = chars.as_str();
        let end_quote = rest.find(quote)?;
        let raw_val = &rest[..end_quote];
        let val = unescape_attr(raw_val);
        attrs.push((key.to_string(), val));
        s = &rest[end_quote + quote.len_utf8()..];
        // Require whitespace separator or end-of-attributes after a closing quote.
        if !s.is_empty() && !s.starts_with(char::is_whitespace) {
            return None;
        }
    }
    Some(attrs)
}

fn unescape_attr(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::{FormattedToolCall, format_tool_calls_dsml};

    fn feed_char_by_char(
        parser: &mut DeepSeekV41OutputParser,
        text: &str,
    ) -> (String, String, bool) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut saw_stop = false;
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            let piece = ch.encode_utf8(&mut buf);
            let d = parser.push_text(piece);
            reasoning.push_str(&d.reasoning_delta);
            content.push_str(&d.content_delta);
            if d.is_stop {
                saw_stop = true;
            }
        }
        (reasoning, content, saw_stop)
    }

    #[test]
    fn explicit_think_content_and_eos_char_by_char() {
        let full = format!(
            "{THINK_START}Step 1: check <｜DSML｜ calls> mention inside think.{THINK_END}\
             Final answer: 42.{EOS_TOKEN}ignored tail"
        );
        let mut parser = DeepSeekV41OutputParser::new();
        assert_eq!(parser.state(), ParserState::Content);

        let (mut reasoning, mut content, saw_stop) = feed_char_by_char(&mut parser, &full);
        assert!(saw_stop);
        let fin = parser.finalize();
        reasoning.push_str(&fin.reasoning_delta);
        content.push_str(&fin.content_delta);

        assert_eq!(
            reasoning,
            "Step 1: check <｜DSML｜ calls> mention inside think."
        );
        assert_eq!(content, "Final answer: 42.");
        assert!(fin.tool_calls.is_empty());
        assert_eq!(fin.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn prefilled_thought_switches_to_reasoning() {
        let mut parser = DeepSeekV41OutputParser::new();
        parser.notify_prefilled_thought();
        assert_eq!(parser.state(), ParserState::Reasoning);

        let (mut r, mut c, stop) =
            feed_char_by_char(&mut parser, "Thinking... </thi not end </think>Done!");
        assert!(!stop);
        let fin = parser.finalize();
        r.push_str(&fin.reasoning_delta);
        c.push_str(&fin.content_delta);

        assert_eq!(r, "Thinking... </thi not end ");
        assert_eq!(c, "Done!");
    }

    #[test]
    fn partial_prefix_false_alarms_and_double_open_angle() {
        let mut parser = DeepSeekV41OutputParser::new();
        let (mut r, mut c, _) = feed_char_by_char(
            &mut parser,
            "a < b <<think>inner</think> <｜not_a_marker>",
        );
        let fin = parser.finalize();
        r.push_str(&fin.reasoning_delta);
        c.push_str(&fin.content_delta);

        assert_eq!(r, "inner");
        assert_eq!(c, "a < b < <｜not_a_marker>");
    }

    #[test]
    fn dsml_parallel_tool_calls_with_typed_params_and_whitespace() {
        let stream = format!(
            "Checking now.\n\
             {TOOL_CALL_START}\n\
             {TOOL_INVOKE_OPEN_PREFIX}name=\"get_weather\">\n\
             {TOOL_PARAM_OPEN_PREFIX}name=\"city\" string=\"true\">  Perth \nWA  {TOOL_PARAM_CLOSE}\n\
             {TOOL_PARAM_OPEN_PREFIX}string=\"false\" name=\"days\">3{TOOL_PARAM_CLOSE}\n\
             {TOOL_PARAM_OPEN_PREFIX}name=\"metric\" string=\"false\">true{TOOL_PARAM_CLOSE}\n\
             {TOOL_PARAM_OPEN_PREFIX}name=\"tags\" string=\"false\">[\"uv\", \"wind\"]{TOOL_PARAM_CLOSE}\n\
             {TOOL_PARAM_OPEN_PREFIX}name=\"meta\" string=\"false\">{{\"a\":1,\"b\":null}}{TOOL_PARAM_CLOSE}\n\
             {TOOL_INVOKE_CLOSE}\n\
             {TOOL_INVOKE_OPEN_PREFIX}name=\"get_time\">{TOOL_INVOKE_CLOSE}\n\
             {TOOL_CALL_END}{EOS_TOKEN}"
        );

        let mut parser = DeepSeekV41OutputParser::new();
        let (r, mut c, saw_stop) = feed_char_by_char(&mut parser, &stream);
        assert!(saw_stop);
        parser.notify_finish_reason("stop");
        let fin = parser.finalize();
        c.push_str(&fin.content_delta);

        assert!(r.is_empty());
        assert_eq!(c, "Checking now.\n");
        assert_eq!(fin.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(fin.tool_calls.len(), 2);

        assert_eq!(fin.tool_calls[0].name, "get_weather");
        let args0: Value = serde_json::from_str(&fin.tool_calls[0].arguments).unwrap();
        assert_eq!(
            args0,
            serde_json::json!({
                "city": "  Perth \nWA  ",
                "days": 3,
                "metric": true,
                "tags": ["uv", "wind"],
                "meta": {"a": 1, "b": null}
            })
        );

        assert_eq!(fin.tool_calls[1].name, "get_time");
        assert_eq!(fin.tool_calls[1].arguments, "{}");
    }

    #[test]
    fn eos_after_final_invoke_close_without_outer_calls_close() {
        let body = format!(
            "{TOOL_CALL_START}\n\
             {TOOL_INVOKE_OPEN_PREFIX}name=\"lookup\">\n\
             {TOOL_PARAM_OPEN_PREFIX}name=\"id\" string=\"false\">42{TOOL_PARAM_CLOSE}\n\
             {TOOL_INVOKE_CLOSE}"
        );

        // Case 1: notify_finish_reason("stop") without EOS_TOKEN in text.
        let mut p1 = DeepSeekV41OutputParser::new();
        feed_char_by_char(&mut p1, &body);
        p1.notify_finish_reason("stop");
        let f1 = p1.finalize();
        assert_eq!(f1.content_delta, "");
        assert_eq!(f1.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(f1.tool_calls.len(), 1);
        assert_eq!(f1.tool_calls[0].name, "lookup");
        assert_eq!(f1.tool_calls[0].arguments, r#"{"id":42}"#);

        // Case 2: EOS_TOKEN in text without explicit notify_finish_reason.
        let mut p2 = DeepSeekV41OutputParser::new();
        let (_, _, stop) = feed_char_by_char(&mut p2, &format!("{body}{EOS_TOKEN}"));
        assert!(stop);
        let f2 = p2.finalize();
        assert_eq!(f2.content_delta, "");
        assert_eq!(f2.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(f2.tool_calls.len(), 1);

        // Case 3: Truncated by max_tokens ("length") -> must fall back to raw content.
        let mut p3 = DeepSeekV41OutputParser::new();
        feed_char_by_char(&mut p3, &body);
        p3.notify_finish_reason("length");
        let f3 = p3.finalize();
        assert!(f3.tool_calls.is_empty());
        assert_eq!(f3.content_delta, body);
        assert_eq!(f3.finish_reason.as_deref(), Some("length"));
    }

    #[test]
    fn malformed_dsml_falls_back_to_raw_content() {
        // Invalid JSON with string="false"
        let bad_json = format!(
            "{TOOL_CALL_START}\
             {TOOL_INVOKE_OPEN_PREFIX}name=\"calc\">\
             {TOOL_PARAM_OPEN_PREFIX}name=\"expr\" string=\"false\">not_json{TOOL_PARAM_CLOSE}\
             {TOOL_INVOKE_CLOSE}\
             {TOOL_CALL_END}"
        );
        let mut p1 = DeepSeekV41OutputParser::new();
        let (_, mut c1, _) = feed_char_by_char(&mut p1, &bad_json);
        p1.notify_finish_reason("stop");
        let f1 = p1.finalize();
        c1.push_str(&f1.content_delta);
        assert!(f1.tool_calls.is_empty());
        assert_eq!(c1, bad_json);
        assert_eq!(f1.finish_reason.as_deref(), Some("stop"));

        // Empty calls block
        let empty_calls = format!("{TOOL_CALL_START}   {TOOL_CALL_END}");
        let mut p2 = DeepSeekV41OutputParser::new();
        let (_, mut c2, _) = feed_char_by_char(&mut p2, &empty_calls);
        let f2 = p2.finalize();
        c2.push_str(&f2.content_delta);
        assert!(f2.tool_calls.is_empty());
        assert_eq!(c2, empty_calls);

        // Unclosed invoke mid-parameter
        let truncated = format!(
            "{TOOL_CALL_START}{TOOL_INVOKE_OPEN_PREFIX}name=\"calc\">\
             {TOOL_PARAM_OPEN_PREFIX}name=\"x\" string=\"true\">abc"
        );
        let mut p3 = DeepSeekV41OutputParser::new();
        let (_, mut c3, _) = feed_char_by_char(&mut p3, &truncated);
        p3.notify_finish_reason("stop");
        let f3 = p3.finalize();
        c3.push_str(&f3.content_delta);
        assert!(f3.tool_calls.is_empty());
        assert_eq!(c3, truncated);
    }

    #[test]
    fn string_param_containing_literal_invoke_close_parses_cleanly() {
        let stream = format!(
            "{TOOL_CALL_START}\n\
             {TOOL_INVOKE_OPEN_PREFIX}name=\"write_doc\">\n\
             {TOOL_PARAM_OPEN_PREFIX}name=\"text\" string=\"true\">example: {TOOL_INVOKE_CLOSE}{TOOL_PARAM_CLOSE}\n\
             {TOOL_INVOKE_CLOSE}\n\
             {TOOL_CALL_END}"
        );
        let mut parser = DeepSeekV41OutputParser::new();
        feed_char_by_char(&mut parser, &stream);
        let fin = parser.finalize();
        assert_eq!(fin.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&fin.tool_calls[0].arguments).unwrap();
        assert_eq!(args["text"], format!("example: {TOOL_INVOKE_CLOSE}"));
    }

    #[test]
    fn chat_template_dsml_round_trip_with_output_parser() {
        let calls = vec![
            FormattedToolCall {
                id: Some("call_1".to_string()),
                name: "run_query".to_string(),
                arguments: r#"{"limit":10,"query":"select * from t where x > \"a\"","strict":true}"#
                    .to_string(),
            },
            FormattedToolCall {
                id: Some("call_2".to_string()),
                name: "ping".to_string(),
                arguments: "{}".to_string(),
            },
        ];
        let dsml = format_tool_calls_dsml(&calls);

        let mut parser = DeepSeekV41OutputParser::new();
        let (_, content, _) = feed_char_by_char(&mut parser, &dsml);
        parser.notify_finish_reason("stop");
        let fin = parser.finalize();

        assert!(content.is_empty());
        assert!(fin.content_delta.is_empty());
        assert_eq!(fin.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(fin.tool_calls.len(), 2);
        assert_eq!(fin.tool_calls[0].name, "run_query");
        assert_eq!(
            serde_json::from_str::<Value>(&fin.tool_calls[0].arguments).unwrap(),
            serde_json::from_str::<Value>(&calls[0].arguments).unwrap()
        );
        assert_eq!(fin.tool_calls[1].name, "ping");
        assert_eq!(fin.tool_calls[1].arguments, "{}");
        // Finalize is idempotent.
        let fin2 = parser.finalize();
        assert!(fin2.tool_calls.is_empty());
        assert!(fin2.content_delta.is_empty());
        assert!(fin2.reasoning_delta.is_empty());
    }

    #[test]
    fn truncated_partial_markers_flush_on_finalize() {
        let mut p_think = DeepSeekV41OutputParser::new();
        p_think.notify_prefilled_thought();
        let d = p_think.push_text("half thought</thi");
        assert_eq!(d.reasoning_delta, "half thought");
        p_think.notify_finish_reason("length");
        let fin = p_think.finalize();
        assert_eq!(fin.reasoning_delta, "</thi");
        assert_eq!(fin.finish_reason.as_deref(), Some("length"));

        let mut p_content = DeepSeekV41OutputParser::new();
        let d = p_content.push_text("hello <｜DSML");
        assert_eq!(d.content_delta, "hello ");
        let fin = p_content.finalize();
        assert_eq!(fin.content_delta, "<｜DSML");
        assert_eq!(fin.finish_reason, None);
    }

    #[test]
    fn end_to_end_streaming_detokenizer_into_output_parser() {
        use crate::tokenizer::tests::build_synthetic_bytelevel_tokenizer_json;
        use crate::BfTokenizer;

        // Only BOS/EOS/pad are special tokens; the fullwidth DSML markers and CJK text
        // are encoded as raw single-byte tokens, exercising multi-byte UTF-8 reassembly
        // AND partial marker buffering simultaneously.
        let bytes = build_synthetic_bytelevel_tokenizer_json(
            &[],
            &[],
            &[crate::BOS_TOKEN, crate::EOS_TOKEN, "<pad>"],
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let raw_output = format!(
            "思考中...{THINK_END}好的！\
             {TOOL_CALL_START}\
             {TOOL_INVOKE_OPEN_PREFIX}name=\"greet\">\
             {TOOL_PARAM_OPEN_PREFIX}name=\"msg\" string=\"true\">你好 🎉{TOOL_PARAM_CLOSE}\
             {TOOL_INVOKE_CLOSE}\
             {TOOL_CALL_END}{EOS_TOKEN}"
        );
        let ids = tok.encode(&raw_output, false).unwrap();

        let mut detok = tok.streaming_detokenizer();
        let mut parser = DeepSeekV41OutputParser::new();
        parser.notify_prefilled_thought();

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut saw_stop = false;

        for &id in &ids {
            let piece = detok.push_token(id).unwrap();
            let delta = parser.push_text(&piece);
            reasoning.push_str(&delta.reasoning_delta);
            content.push_str(&delta.content_delta);
            if delta.is_stop {
                saw_stop = true;
                break;
            }
        }
        let tail = detok.finalize().unwrap();
        if !tail.is_empty() {
            let delta = parser.push_text(&tail);
            reasoning.push_str(&delta.reasoning_delta);
            content.push_str(&delta.content_delta);
        }
        let fin = parser.finalize();
        reasoning.push_str(&fin.reasoning_delta);
        content.push_str(&fin.content_delta);

        assert!(saw_stop);
        assert_eq!(reasoning, "思考中...");
        assert_eq!(content, "好的！");
        assert_eq!(fin.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(fin.tool_calls.len(), 1);
        assert_eq!(fin.tool_calls[0].name, "greet");
        let args: Value = serde_json::from_str(&fin.tool_calls[0].arguments).unwrap();
        assert_eq!(args["msg"], "你好 🎉");
    }
}
