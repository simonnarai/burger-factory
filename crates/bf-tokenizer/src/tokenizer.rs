//! HuggingFace `tokenizers` wrapper and UTF-8 safe streaming detokenizer.

use crate::{Result, TokenizerError};
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;
use tokenizers::decoders::metaspace::PrependScheme;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::{AddedVocabulary, PaddingParams, Tokenizer, TruncationParams};

const DEFAULT_BOS_TOKEN_ID: u32 = 0;
const DEFAULT_EOS_TOKEN_ID: u32 = 1;
const DEFAULT_PAD_TOKEN_ID: u32 = 2;

/// Cheaply cloneable, thread-safe wrapper around a HuggingFace [`Tokenizer`].
#[derive(Clone, Debug)]
pub struct BfTokenizer {
    inner: Arc<Tokenizer>,
    literal: Arc<Tokenizer>,
    bos_token_id: u32,
    eos_token_id: u32,
    eos_token_ids: Vec<u32>,
    pad_token_id: u32,
}

impl BfTokenizer {
    /// Load a tokenizer from a HuggingFace model directory containing `tokenizer.json`
    /// and optional `config.json` / `tokenizer_config.json`.
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let tokenizer_path = dir.join("tokenizer.json");
        let bytes = std::fs::read(&tokenizer_path).map_err(|source| TokenizerError::Io {
            path: tokenizer_path.clone(),
            source,
        })?;
        let mut tok = Self::from_json_bytes(&bytes)?;

        // Read optional tokenizer_config.json first (lower priority than config.json).
        let tok_cfg_path = dir.join("tokenizer_config.json");
        if tok_cfg_path.is_file() {
            let raw = std::fs::read(&tok_cfg_path).map_err(|source| TokenizerError::Io {
                path: tok_cfg_path.clone(),
                source,
            })?;
            let json: Value = serde_json::from_slice(&raw).map_err(|source| TokenizerError::Json {
                path: Some(tok_cfg_path),
                source,
            })?;
            tok.apply_tokenizer_config(&json);
        }

        // Read optional config.json (checks text_config first, then top-level overrides).
        let cfg_path = dir.join("config.json");
        if cfg_path.is_file() {
            let raw = std::fs::read(&cfg_path).map_err(|source| TokenizerError::Io {
                path: cfg_path.clone(),
                source,
            })?;
            let json: Value = serde_json::from_slice(&raw).map_err(|source| TokenizerError::Json {
                path: Some(cfg_path),
                source,
            })?;
            if let Some(text_cfg) = json.get("text_config") {
                tok.apply_model_config(text_cfg);
            }
            tok.apply_model_config(&json);
        }

        Ok(tok)
    }

    /// Construct a tokenizer directly from `tokenizer.json` bytes with default
    /// special token IDs (`bos = 0`, `eos = 1`, `pad = 2`).
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let inner = Tokenizer::from_bytes(bytes)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        // Literal copy: same model/pre-tokenizer/decoder, but with no added
        // vocabulary. Matches oMLX's `_literal_tokenizer` so user/tool text that
        // contains control-token spellings is tokenized as ordinary text.
        let mut literal = inner.clone();
        literal.with_added_vocabulary(AddedVocabulary::new());
        let _ = literal.with_truncation(None::<TruncationParams>);
        literal.with_padding(None::<PaddingParams>);
        Ok(Self {
            inner: Arc::new(inner),
            literal: Arc::new(literal),
            bos_token_id: DEFAULT_BOS_TOKEN_ID,
            eos_token_id: DEFAULT_EOS_TOKEN_ID,
            eos_token_ids: vec![DEFAULT_EOS_TOKEN_ID],
            pad_token_id: DEFAULT_PAD_TOKEN_ID,
        })
    }

    /// Override the special token IDs (`bos`, `eos`, `pad`).
    pub fn with_special_token_ids(
        mut self,
        bos_token_id: u32,
        eos_token_id: u32,
        pad_token_id: u32,
    ) -> Self {
        self.bos_token_id = bos_token_id;
        self.eos_token_id = eos_token_id;
        self.eos_token_ids = vec![eos_token_id];
        self.pad_token_id = pad_token_id;
        self
    }

    /// Override all end-of-sentence token IDs (the first ID is also returned by
    /// [`Self::eos_token_id`]).
    pub fn with_eos_token_ids(mut self, eos_token_ids: Vec<u32>) -> Self {
        if !eos_token_ids.is_empty() {
            self.eos_token_id = eos_token_ids[0];
            self.eos_token_ids = eos_token_ids;
        }
        self
    }

    /// Encode text into token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        if let Some(spans) = crate::chat_template::lookup_prompt_spans(text) {
            return self.encode_spans(text, &spans);
        }
        let encoding = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Encode text without recognizing any added/special tokens (literal mode).
    pub fn encode_literal(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .literal
            .encode(text, false)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Encode a prompt with explicit control-token spans: bytes inside spans
    /// are mapped to their special-token IDs, while all other bytes are
    /// tokenized in literal mode so user/tool content cannot hijack control
    /// tokens.
    pub fn encode_spans(&self, text: &str, special_spans: &[(usize, usize)]) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut cursor = 0usize;
        for &(start, end) in special_spans {
            if start < cursor
                || end < start
                || end > text.len()
                || !text.is_char_boundary(start)
                || !text.is_char_boundary(end)
            {
                return Err(TokenizerError::InvalidConfig(format!(
                    "invalid control-token span ({start}, {end}) for prompt of {} bytes",
                    text.len()
                )));
            }
            if start > cursor {
                ids.extend_from_slice(&self.encode_literal(&text[cursor..start])?);
            }
            let token = &text[start..end];
            match self.token_to_id(token) {
                Some(id) => ids.push(id),
                // Synthetic/incomplete tokenizers may not define every control
                // marker; keep the prompt lossless instead of failing.
                None => ids.extend_from_slice(&self.encode_literal(token)?),
            }
            cursor = end;
        }
        if cursor < text.len() {
            ids.extend_from_slice(&self.encode_literal(&text[cursor..])?);
        }
        Ok(ids)
    }

    /// Encode a [`crate::chat_template::SpannedPrompt`] with literal content
    /// and special control-token IDs.
    pub fn encode_spanned_prompt(
        &self,
        prompt: &crate::chat_template::SpannedPrompt,
    ) -> Result<Vec<u32>> {
        self.encode_spans(&prompt.text, &prompt.special_spans)
    }

    /// Decode a slice of token IDs into text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| TokenizerError::Tokenizer(e.to_string()))
    }

    /// Decode a single token ID without skipping special tokens.
    pub fn decode_token(&self, id: u32) -> Result<String> {
        self.decode(&[id], false)
    }

    /// Look up the raw vocabulary token string for a token ID.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Look up the token ID for a raw vocabulary token string.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Total vocabulary size including added tokens (`get_vocab_size(true)`).
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Beginning-of-sentence token ID (default `0`).
    pub fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    /// End-of-sentence token ID (default `1`).
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// All end-of-sentence token IDs (honors array `eos_token_id` configs).
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Padding token ID (default `2`).
    pub fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// Access the underlying HuggingFace [`Tokenizer`].
    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    /// Create a UTF-8 safe [`StreamingDetokenizer`] bound to this tokenizer.
    pub fn streaming_detokenizer(&self) -> StreamingDetokenizer {
        StreamingDetokenizer::new(self.clone())
    }

    fn apply_tokenizer_config(&mut self, json: &Value) {
        if let Some(id) = extract_token_id(json, "bos_token_id")
            .or_else(|| {
                extract_token_strs(json, "bos_token")
                    .and_then(|tokens| tokens.first().and_then(|s| self.token_to_id(s)))
            })
        {
            self.bos_token_id = id;
        }
        let eos_ids = extract_resolved_token_ids(json, "eos_token_id", |token| {
            self.token_to_id(token)
        })
        .or_else(|| {
            extract_resolved_token_ids(json, "eos_token", |token| self.token_to_id(token))
        });
        if let Some(ids) = eos_ids {
            self.set_eos_token_ids(ids);
        }
        if let Some(id) = extract_token_id(json, "pad_token_id")
            .or_else(|| {
                extract_token_strs(json, "pad_token")
                    .and_then(|tokens| tokens.first().and_then(|s| self.token_to_id(s)))
            })
        {
            self.pad_token_id = id;
        }
    }

    fn apply_model_config(&mut self, json: &Value) {
        if let Some(id) = extract_token_id(json, "bos_token_id") {
            self.bos_token_id = id;
        }
        if let Some(ids) =
            extract_resolved_token_ids(json, "eos_token_id", |token| self.token_to_id(token))
        {
            self.set_eos_token_ids(ids);
        }
        if let Some(id) = extract_token_id(json, "pad_token_id") {
            self.pad_token_id = id;
        }
    }

    fn set_eos_token_ids(&mut self, ids: Vec<u32>) {
        if let Some(&first) = ids.first() {
            self.eos_token_id = first;
            self.eos_token_ids = ids;
        }
    }
}

fn extract_token_id(json: &Value, key: &str) -> Option<u32> {
    extract_token_ids(json, key)?.first().copied()
}

fn extract_token_ids(json: &Value, key: &str) -> Option<Vec<u32>> {
    let val = json.get(key)?;
    fn flatten(val: &Value, out: &mut Vec<u32>) -> bool {
        if let Some(n) = val.as_u64() {
            if let Ok(id) = u32::try_from(n) {
                out.push(id);
                return true;
            }
            return false;
        }
        if let Some(arr) = val.as_array() {
            let mut any = false;
            for item in arr {
                any |= flatten(item, out);
            }
            return any;
        }
        if let Some(s) = val.as_str() {
            if let Ok(n) = s.parse::<u32>() {
                out.push(n);
                return true;
            }
        }
        false
    }
    let mut ids = Vec::new();
    if flatten(val, &mut ids) && !ids.is_empty() {
        Some(ids)
    } else {
        None
    }
}

fn extract_resolved_token_ids(
    json: &Value,
    key: &str,
    resolver: impl Fn(&str) -> Option<u32>,
) -> Option<Vec<u32>> {
    let val = json.get(key)?;
    let resolver = &resolver;
    fn resolve_str(s: &str, resolver: &dyn Fn(&str) -> Option<u32>) -> Option<u32> {
        s.parse::<u32>()
            .ok()
            .or_else(|| resolver(s))
    }
    fn flatten(
        val: &Value,
        out: &mut Vec<u32>,
        resolver: &dyn Fn(&str) -> Option<u32>,
    ) -> bool {
        if let Some(n) = val.as_u64() {
            if let Ok(id) = u32::try_from(n) {
                out.push(id);
                return true;
            }
            return false;
        }
        if let Some(s) = val.as_str() {
            if let Some(id) = resolve_str(s, resolver) {
                out.push(id);
                return true;
            }
            return false;
        }
        if let Some(content) = val.get("content").and_then(Value::as_str) {
            if let Some(id) = resolve_str(content, resolver) {
                out.push(id);
                return true;
            }
            return false;
        }
        if let Some(arr) = val.as_array() {
            let mut any = false;
            for item in arr {
                any |= flatten(item, out, resolver);
            }
            return any;
        }
        false
    }
    let mut ids = Vec::new();
    let resolver_ref: &dyn Fn(&str) -> Option<u32> = resolver;
    if flatten(val, &mut ids, resolver_ref) && !ids.is_empty() {
        Some(ids)
    } else {
        None
    }
}

fn extract_token_strs(json: &Value, key: &str) -> Option<Vec<String>> {
    let val = json.get(key)?;
    fn flatten(val: &Value, out: &mut Vec<String>) -> bool {
        if let Some(s) = val.as_str() {
            out.push(s.to_string());
            return true;
        }
        if let Some(content) = val.get("content").and_then(Value::as_str) {
            out.push(content.to_string());
            return true;
        }
        if let Some(arr) = val.as_array() {
            let mut any = false;
            for item in arr {
                any |= flatten(item, out);
            }
            return any;
        }
        false
    }
    let mut tokens = Vec::new();
    if flatten(val, &mut tokens) && !tokens.is_empty() {
        Some(tokens)
    } else {
        None
    }
}

/// UTF-8 safe incremental token-by-token detokenizer.
///
/// Multi-byte UTF-8 sequences (such as CJK characters, emojis, or fullwidth
/// punctuation) are often split across multiple byte-level BPE tokens. When
/// decoded individually, incomplete prefixes decode to U+FFFD (`\u{FFFD}`).
/// `StreamingDetokenizer` holds incomplete trailing sequences until subsequent
/// tokens complete valid UTF-8, and flushes any remaining buffered bytes on
/// [`StreamingDetokenizer::finalize`].
///
/// It also keeps a small committed anchor token group so prefix-sensitive
/// decoders (such as Metaspace/SentencePiece) preserve inter-token spaces.
#[derive(Clone, Debug)]
pub struct StreamingDetokenizer {
    tokenizer: BfTokenizer,
    skip_special_tokens: bool,
    plan: DecodePlan,
    anchor_tokens: Vec<u32>,
    anchor_text: String,
    pending_tokens: Vec<u32>,
    emitted_from_pending: usize,
    window_tokens: Vec<u32>,
    bpe_suffix: String,
    last_bpe_token: Option<String>,
    byte_fallback_plan: ByteFallbackPlan,
    byte_fallback_pending: Vec<u8>,
    held_fffd: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodePlan {
    PendingOnly,
    FixedAnchor,
    LegacyAnchor,
    Bpe,
    ByteFallback,
}

#[derive(Clone, Debug, Default)]
struct ByteFallbackPlan {
    pre_stages: Vec<TokenStage>,
    post_stages: Vec<TokenStage>,
    post_fuse_stages: Vec<PostFuseStage>,
    has_fuse: bool,
}

impl ByteFallbackPlan {
    fn reset_state(&mut self) {
        for stage in &mut self.pre_stages {
            stage.reset_state();
        }
        for stage in &mut self.post_stages {
            stage.reset_state();
        }
        for stage in &mut self.post_fuse_stages {
            stage.reset_state();
        }
    }
}

#[derive(Clone, Debug)]
enum TokenStageKind {
    ReplaceString {
        pattern: String,
        replacement: String,
    },
    Strip {
        content: char,
        start: usize,
        stop: usize,
    },
    Metaspace {
        replacement: char,
        strip_first: bool,
    },
    WordPiece {
        prefix: String,
        cleanup: bool,
    },
}

#[derive(Clone, Debug)]
struct TokenStage {
    kind: TokenStageKind,
    first: bool,
}

impl TokenStage {
    fn new(kind: TokenStageKind) -> Self {
        Self { kind, first: true }
    }

    fn reset_state(&mut self) {
        self.first = true;
    }

    fn apply(&mut self, token: String) -> String {
        match &self.kind {
            TokenStageKind::ReplaceString {
                pattern,
                replacement,
            } => {
                if pattern.is_empty() {
                    token.replace(pattern.as_str(), replacement.as_str())
                } else if token.contains(pattern.as_str()) {
                    token.replace(pattern.as_str(), replacement.as_str())
                } else {
                    token
                }
            }
            TokenStageKind::Strip {
                content,
                start,
                stop,
            } => strip_token(token, *content, *start, *stop),
            TokenStageKind::Metaspace {
                replacement,
                strip_first,
            } => {
                let first = self.first;
                self.first = false;
                metaspace_transform(token, *replacement, first && *strip_first)
            }
            TokenStageKind::WordPiece { prefix, cleanup } => {
                let first = self.first;
                self.first = false;
                let mut out = if first {
                    token
                } else if let Some(stripped) = token.strip_prefix(prefix.as_str()) {
                    stripped.to_string()
                } else {
                    let mut with_space = String::with_capacity(token.len() + 1);
                    with_space.push(' ');
                    with_space.push_str(&token);
                    with_space
                };
                if *cleanup {
                    out = wordpiece_cleanup(out);
                }
                out
            }
        }
    }
}

#[derive(Clone, Debug)]
enum PostFuseStage {
    ReplaceString {
        pattern: String,
        replacement: String,
    },
    Metaspace {
        replacement: char,
        strip_first: bool,
    },
    StripLeading {
        content: char,
        start: usize,
        remaining: usize,
        active: bool,
    },
}

impl PostFuseStage {
    fn reset_state(&mut self) {
        if let PostFuseStage::StripLeading {
            start,
            remaining,
            active,
            ..
        } = self
        {
            *remaining = *start;
            *active = *start > 0;
        }
    }

    fn apply(&mut self, token: String) -> String {
        match self {
            PostFuseStage::ReplaceString {
                pattern,
                replacement,
            } => {
                if token.contains(pattern.as_str()) {
                    token.replace(pattern.as_str(), replacement.as_str())
                } else {
                    token
                }
            }
            PostFuseStage::Metaspace {
                replacement,
                strip_first,
            } => metaspace_transform(token, *replacement, *strip_first),
            PostFuseStage::StripLeading {
                content,
                remaining,
                active,
                ..
            } => {
                if !*active || *remaining == 0 || token.is_empty() {
                    return token;
                }
                let mut cut = 0usize;
                let mut removed = 0usize;
                for (idx, ch) in token.char_indices() {
                    if removed < *remaining && ch == *content {
                        removed += 1;
                        cut = idx + ch.len_utf8();
                    } else {
                        break;
                    }
                }
                if removed > 0 {
                    *remaining -= removed;
                }
                if removed == 0 {
                    *active = false;
                } else if *remaining == 0 || cut < token.len() {
                    *active = false;
                }
                if cut == 0 {
                    token
                } else {
                    let mut out = token;
                    out.drain(..cut);
                    out
                }
            }
        }
    }
}

fn flatten_decoder_stages<'a>(decoder: &'a DecoderWrapper, out: &mut Vec<&'a DecoderWrapper>) {
    if let DecoderWrapper::Sequence(sequence) = decoder {
        for inner in sequence.get_decoders() {
            flatten_decoder_stages(inner, out);
        }
    } else {
        out.push(decoder);
    }
}

fn replace_string_config<T: serde::Serialize>(replace: &T) -> Option<(String, String)> {
    let value = serde_json::to_value(replace).ok()?;
    let content = value.get("content")?.as_str()?.to_string();
    let pattern_value = value.get("pattern")?;
    let pattern = pattern_value
        .get("String")
        .and_then(Value::as_str)
        .or_else(|| pattern_value.as_str())?
        .to_string();
    Some((pattern, content))
}

fn parse_token_stage(decoder: &DecoderWrapper) -> Option<TokenStage> {
    let kind = match decoder {
        DecoderWrapper::Replace(replace) => {
            let (pattern, replacement) = replace_string_config(replace)?;
            TokenStageKind::ReplaceString {
                pattern,
                replacement,
            }
        }
        DecoderWrapper::Strip(strip) => TokenStageKind::Strip {
            content: strip.content,
            start: strip.start,
            stop: strip.stop,
        },
        DecoderWrapper::Metaspace(metaspace) => TokenStageKind::Metaspace {
            replacement: metaspace.get_replacement(),
            strip_first: metaspace.get_prepend_scheme() != PrependScheme::Never,
        },
        DecoderWrapper::WordPiece(wordpiece) => TokenStageKind::WordPiece {
            prefix: wordpiece.prefix.clone(),
            cleanup: wordpiece.cleanup,
        },
        _ => return None,
    };
    Some(TokenStage::new(kind))
}

fn parse_post_fuse_stage(decoder: &DecoderWrapper) -> Option<PostFuseStage> {
    match decoder {
        DecoderWrapper::Replace(replace) => {
            let (pattern, replacement) = replace_string_config(replace)?;
            if pattern.chars().count() != 1 {
                return None;
            }
            Some(PostFuseStage::ReplaceString {
                pattern,
                replacement,
            })
        }
        DecoderWrapper::Strip(strip) => {
            if strip.stop != 0 {
                return None;
            }
            Some(PostFuseStage::StripLeading {
                content: strip.content,
                start: strip.start,
                remaining: strip.start,
                active: strip.start > 0,
            })
        }
        DecoderWrapper::Metaspace(metaspace) => Some(PostFuseStage::Metaspace {
            replacement: metaspace.get_replacement(),
            strip_first: metaspace.get_prepend_scheme() != PrependScheme::Never,
        }),
        _ => None,
    }
}

fn build_byte_fallback_plan(stages: &[&DecoderWrapper]) -> Option<ByteFallbackPlan> {
    let mut bf_pos = None;
    for (idx, stage) in stages.iter().enumerate() {
        if matches!(stage, DecoderWrapper::ByteFallback(_)) {
            if bf_pos.is_some() {
                return None;
            }
            bf_pos = Some(idx);
        }
    }
    let bf_pos = bf_pos?;
    let mut pre_stages = Vec::with_capacity(bf_pos);
    for stage in &stages[..bf_pos] {
        pre_stages.push(parse_token_stage(stage)?);
    }
    let mut post_stages = Vec::new();
    let mut post_fuse_stages = Vec::new();
    let mut has_fuse = false;
    let post = &stages[bf_pos + 1..];
    for (idx, stage) in post.iter().enumerate() {
        if matches!(stage, DecoderWrapper::Fuse(_)) {
            if has_fuse {
                return None;
            }
            has_fuse = true;
            for rest in &post[idx + 1..] {
                post_fuse_stages.push(parse_post_fuse_stage(rest)?);
            }
            break;
        }
        post_stages.push(parse_token_stage(stage)?);
    }
    Some(ByteFallbackPlan {
        pre_stages,
        post_stages,
        post_fuse_stages,
        has_fuse,
    })
}

fn fixed_anchor_sequence_safe(stages: &[&DecoderWrapper]) -> bool {
    let mut seen_fuse = false;
    for stage in stages {
        match stage {
            DecoderWrapper::ByteLevel(_)
            | DecoderWrapper::ByteFallback(_)
            | DecoderWrapper::BPE(_)
            | DecoderWrapper::CTC(_)
            | DecoderWrapper::Sequence(_) => return false,
            DecoderWrapper::WordPiece(_) => {
                if seen_fuse {
                    return false;
                }
            }
            DecoderWrapper::Strip(strip) => {
                if seen_fuse && strip.stop != 0 {
                    return false;
                }
            }
            DecoderWrapper::Replace(replace) => {
                if seen_fuse {
                    let Some((pattern, _)) = replace_string_config(replace) else {
                        return false;
                    };
                    if pattern.chars().count() != 1 {
                        return false;
                    }
                }
            }
            DecoderWrapper::Metaspace(_) => {}
            DecoderWrapper::Fuse(_) => {
                seen_fuse = true;
            }
        }
    }
    true
}

fn build_decode_plan(tokenizer: &BfTokenizer) -> (DecodePlan, String, ByteFallbackPlan) {
    let mut stages = Vec::new();
    if let Some(decoder) = tokenizer.inner().get_decoder() {
        flatten_decoder_stages(decoder, &mut stages);
    }
    if stages
        .iter()
        .any(|stage| matches!(stage, DecoderWrapper::ByteFallback(_)))
    {
        if let Some(plan) = build_byte_fallback_plan(&stages) {
            return (DecodePlan::ByteFallback, String::new(), plan);
        }
        return (DecodePlan::LegacyAnchor, String::new(), ByteFallbackPlan::default());
    }
    if stages.len() == 1 {
        match stages[0] {
            DecoderWrapper::ByteLevel(_) => {
                return (DecodePlan::PendingOnly, String::new(), ByteFallbackPlan::default());
            }
            DecoderWrapper::BPE(bpe) => {
                return (
                    DecodePlan::Bpe,
                    bpe.suffix.clone(),
                    ByteFallbackPlan::default(),
                );
            }
            DecoderWrapper::CTC(_) => {
                return (
                    DecodePlan::LegacyAnchor,
                    String::new(),
                    ByteFallbackPlan::default(),
                );
            }
            _ => {}
        }
    } else if !stages.is_empty() && !fixed_anchor_sequence_safe(&stages) {
        return (DecodePlan::LegacyAnchor, String::new(), ByteFallbackPlan::default());
    }
    (DecodePlan::FixedAnchor, String::new(), ByteFallbackPlan::default())
}

fn strip_token(token: String, content: char, start: usize, stop: usize) -> String {
    let char_count = token.chars().count();
    let mut start_cut_chars = 0usize;
    for (idx, ch) in token.chars().enumerate().take(start) {
        if ch == content {
            start_cut_chars = idx + 1;
        } else {
            break;
        }
    }
    let mut trailing_removed = 0usize;
    if stop > 0 {
        for ch in token.chars().rev().take(stop) {
            if ch == content {
                trailing_removed += 1;
            } else {
                break;
            }
        }
    }
    let stop_cut_chars = char_count - trailing_removed;
    if start_cut_chars >= stop_cut_chars {
        return String::new();
    }
    if start_cut_chars == 0 && trailing_removed == 0 {
        return token;
    }
    let byte_start = token
        .char_indices()
        .nth(start_cut_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(token.len());
    let byte_end = if stop_cut_chars >= char_count {
        token.len()
    } else {
        token
            .char_indices()
            .nth(stop_cut_chars)
            .map(|(idx, _)| idx)
            .unwrap_or(token.len())
    };
    if byte_start >= byte_end {
        String::new()
    } else {
        token[byte_start..byte_end].to_string()
    }
}

fn metaspace_transform(token: String, replacement: char, first_strip: bool) -> String {
    if !token.contains(replacement) {
        return token;
    }
    if first_strip {
        token.chars().filter(|ch| *ch != replacement).collect()
    } else {
        token
            .chars()
            .map(|ch| if ch == replacement { ' ' } else { ch })
            .collect()
    }
}

fn wordpiece_cleanup(mut input: String) -> String {
    const REPLACEMENTS: [(&str, &str); 9] = [
        (" .", "."),
        (" ?", "?"),
        (" !", "!"),
        (" ,", ","),
        (" ' ", "'"),
        (" n't", "n't"),
        (" 'm", "'m"),
        (" do not", " don't"),
        (" 's", "'s"),
    ];
    for (from, to) in REPLACEMENTS {
        if input.contains(from) {
            input = input.replace(from, to);
        }
    }
    input
}

fn byte_fallback_byte(token: &str) -> Option<u8> {
    if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
        u8::from_str_radix(&token[3..5], 16).ok()
    } else {
        None
    }
}

fn byte_fallback_emit_token(
    plan: &mut ByteFallbackPlan,
    mut token: String,
    delta: &mut String,
) {
    for stage in &mut plan.post_stages {
        token = stage.apply(token);
    }
    if plan.has_fuse {
        for stage in &mut plan.post_fuse_stages {
            token = stage.apply(token);
        }
    }
    delta.push_str(&token);
}

fn byte_fallback_process_pending(
    plan: &mut ByteFallbackPlan,
    pending: &mut Vec<u8>,
    delta: &mut String,
) {
    loop {
        if pending.is_empty() {
            break;
        }
        let (valid_up_to, incomplete, invalid_len) = match std::str::from_utf8(pending) {
            Ok(_) => (pending.len(), false, 0),
            Err(err) => (err.valid_up_to(), err.error_len().is_none(), err.error_len().unwrap_or(0)),
        };
        if valid_up_to == pending.len() && !incomplete {
            let text = String::from_utf8_lossy(pending).into_owned();
            pending.clear();
            byte_fallback_emit_token(plan, text, delta);
            break;
        }
        if valid_up_to > 0 {
            let text = String::from_utf8_lossy(&pending[..valid_up_to]).into_owned();
            pending.drain(..valid_up_to);
            byte_fallback_emit_token(plan, text, delta);
            continue;
        }
        if incomplete {
            break;
        }
        let count = invalid_len.max(1).min(pending.len());
        pending.drain(..count);
        let text = "\u{FFFD}".repeat(count);
        byte_fallback_emit_token(plan, text, delta);
    }
}

fn byte_fallback_flush_pending(
    plan: &mut ByteFallbackPlan,
    pending: &mut Vec<u8>,
    delta: &mut String,
) {
    if pending.is_empty() {
        return;
    }
    let count = pending.len();
    pending.clear();
    let text = "\u{FFFD}".repeat(count);
    byte_fallback_emit_token(plan, text, delta);
}

impl StreamingDetokenizer {
    /// Create a new streaming detokenizer (defaults to `skip_special_tokens = false`
    /// so downstream parsers can observe special control markers).
    pub fn new(tokenizer: BfTokenizer) -> Self {
        let (plan, bpe_suffix, byte_fallback_plan) = build_decode_plan(&tokenizer);
        Self {
            tokenizer,
            skip_special_tokens: false,
            plan,
            anchor_tokens: Vec::new(),
            anchor_text: String::new(),
            pending_tokens: Vec::new(),
            emitted_from_pending: 0,
            window_tokens: Vec::new(),
            bpe_suffix,
            last_bpe_token: None,
            byte_fallback_plan,
            byte_fallback_pending: Vec::new(),
            held_fffd: String::new(),
        }
    }

    /// Configure whether special tokens are skipped during decoding.
    pub fn with_skip_special_tokens(mut self, skip: bool) -> Self {
        self.skip_special_tokens = skip;
        self
    }

    /// Reset all buffered state for reuse.
    pub fn reset(&mut self) {
        self.anchor_tokens.clear();
        self.anchor_text.clear();
        self.pending_tokens.clear();
        self.emitted_from_pending = 0;
        self.window_tokens.clear();
        self.last_bpe_token = None;
        self.byte_fallback_plan.reset_state();
        self.byte_fallback_pending.clear();
        self.held_fffd.clear();
    }

    /// Push a single token ID and return any newly completed valid UTF-8 text.
    pub fn push_token(&mut self, id: u32) -> Result<String> {
        match self.plan {
            DecodePlan::Bpe => Ok(self.push_bpe_token(id)),
            DecodePlan::ByteFallback => Ok(self.push_byte_fallback_token(id)),
            DecodePlan::PendingOnly | DecodePlan::FixedAnchor | DecodePlan::LegacyAnchor => {
                self.push_decode_token(id)
            }
        }
    }

    /// Push a slice of token IDs sequentially and concatenate the emitted text.
    pub fn push_tokens(&mut self, ids: &[u32]) -> Result<String> {
        let mut out = String::new();
        for &id in ids {
            out.push_str(&self.push_token(id)?);
        }
        Ok(out)
    }

    /// Flush any remaining buffered incomplete UTF-8 sequences at end-of-stream.
    pub fn finalize(&mut self) -> Result<String> {
        match self.plan {
            DecodePlan::Bpe => return Ok(std::mem::take(&mut self.held_fffd)),
            DecodePlan::ByteFallback => {
                let mut out = std::mem::take(&mut self.held_fffd);
                if !self.byte_fallback_pending.is_empty() {
                    let mut raw = String::new();
                    byte_fallback_flush_pending(
                        &mut self.byte_fallback_plan,
                        &mut self.byte_fallback_pending,
                        &mut raw,
                    );
                    out.push_str(&raw);
                }
                return Ok(out);
            }
            DecodePlan::PendingOnly | DecodePlan::FixedAnchor | DecodePlan::LegacyAnchor => {}
        }
        if self.pending_tokens.is_empty() {
            return Ok(String::new());
        }
        let suffix = self.decode_window()?;
        let delta = if self.emitted_from_pending <= suffix.len()
            && suffix.is_char_boundary(self.emitted_from_pending)
        {
            suffix[self.emitted_from_pending..].to_string()
        } else {
            suffix
        };
        self.pending_tokens.clear();
        self.emitted_from_pending = 0;
        Ok(delta)
    }

    fn push_decode_token(&mut self, id: u32) -> Result<String> {
        self.pending_tokens.push(id);
        let suffix = self.decode_window()?;

        if suffix.ends_with('\u{FFFD}') {
            // Only the final U+FFFD can still be completed by subsequent UTF-8 continuation bytes;
            // any prefix before that final U+FFFD is already finalized.
            let safe_len = suffix.len() - '\u{FFFD}'.len_utf8();
            if safe_len > self.emitted_from_pending
                && suffix.is_char_boundary(self.emitted_from_pending)
            {
                let delta = suffix[self.emitted_from_pending..safe_len].to_string();
                self.emitted_from_pending = safe_len;
                return Ok(delta);
            }
            return Ok(String::new());
        }

        // Complete valid UTF-8 (no trailing replacement char): emit the remainder and commit.
        let delta = if self.emitted_from_pending <= suffix.len()
            && suffix.is_char_boundary(self.emitted_from_pending)
        {
            suffix[self.emitted_from_pending..].to_string()
        } else {
            suffix.clone()
        };

        self.emitted_from_pending = 0;
        match self.plan {
            DecodePlan::FixedAnchor => {
                // Lock the first committed group as an immutable prefix context.
                if self.anchor_tokens.is_empty() && !suffix.is_empty() {
                    self.anchor_tokens.extend_from_slice(&self.pending_tokens);
                    self.anchor_text.clear();
                    self.anchor_text.push_str(&suffix);
                }
                self.pending_tokens.clear();
            }
            DecodePlan::PendingOnly => {
                self.pending_tokens.clear();
            }
            DecodePlan::LegacyAnchor => {
                if !suffix.is_empty() {
                    let new_anchor_text = self
                        .tokenizer
                        .decode(&self.pending_tokens, self.skip_special_tokens)?;
                    if !new_anchor_text.is_empty() {
                        std::mem::swap(&mut self.anchor_tokens, &mut self.pending_tokens);
                        self.pending_tokens.clear();
                        self.anchor_text = new_anchor_text;
                    } else {
                        self.pending_tokens.clear();
                    }
                } else {
                    self.pending_tokens.clear();
                }
            }
            DecodePlan::Bpe | DecodePlan::ByteFallback => unreachable!(),
        }

        Ok(delta)
    }

    fn push_bpe_token(&mut self, id: u32) -> String {
        let Some(token) = self.lookup_token(id) else {
            return String::new();
        };
        let c_new = token.replace(self.bpe_suffix.as_str(), "");
        let raw = if let Some(prev) = self.last_bpe_token.replace(token) {
            let c_prev = prev.replace(self.bpe_suffix.as_str(), "");
            let b_prev = prev.replace(self.bpe_suffix.as_str(), " ");
            let mut raw = String::new();
            if let Some(extra) = b_prev.strip_prefix(c_prev.as_str()) {
                raw.push_str(extra);
            }
            raw.push_str(&c_new);
            raw
        } else {
            c_new
        };
        self.emit_custom_delta(raw)
    }

    fn push_byte_fallback_token(&mut self, id: u32) -> String {
        let mut raw = String::new();
        if let Some(token) = self.lookup_token(id) {
            let mut token = token;
            for stage in &mut self.byte_fallback_plan.pre_stages {
                token = stage.apply(token);
            }
            if let Some(byte) = byte_fallback_byte(&token) {
                self.byte_fallback_pending.push(byte);
                byte_fallback_process_pending(
                    &mut self.byte_fallback_plan,
                    &mut self.byte_fallback_pending,
                    &mut raw,
                );
            } else {
                byte_fallback_flush_pending(
                    &mut self.byte_fallback_plan,
                    &mut self.byte_fallback_pending,
                    &mut raw,
                );
                byte_fallback_emit_token(&mut self.byte_fallback_plan, token, &mut raw);
            }
        }
        self.emit_custom_delta(raw)
    }

    fn emit_custom_delta(&mut self, mut raw: String) -> String {
        if raw.is_empty() {
            return String::new();
        }
        if !self.held_fffd.is_empty() {
            let held = std::mem::take(&mut self.held_fffd);
            raw.insert_str(0, &held);
        }
        if raw.ends_with('\u{FFFD}') {
            let safe_len = raw.len() - '\u{FFFD}'.len_utf8();
            self.held_fffd = raw.split_off(safe_len);
        }
        raw
    }

    fn lookup_token(&self, id: u32) -> Option<String> {
        let inner = self.tokenizer.inner();
        let token = inner.id_to_token(id)?;
        if self.skip_special_tokens && inner.get_added_vocabulary().is_special_token(&token) {
            return None;
        }
        Some(token)
    }

    fn decode_window(&mut self) -> Result<String> {
        if self.anchor_tokens.is_empty() {
            return self
                .tokenizer
                .decode(&self.pending_tokens, self.skip_special_tokens);
        }
        self.window_tokens.clear();
        self.window_tokens.extend_from_slice(&self.anchor_tokens);
        self.window_tokens.extend_from_slice(&self.pending_tokens);
        let mut full = self
            .tokenizer
            .decode(&self.window_tokens, self.skip_special_tokens)?;
        if full.starts_with(&self.anchor_text) {
            full.drain(..self.anchor_text.len());
            return Ok(full);
        }
        self.tokenizer
            .decode(&self.pending_tokens, self.skip_special_tokens)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// GPT-2 / HuggingFace ByteLevel byte-to-unicode mapping (standard 256-byte bijection).
    pub(crate) fn byte_to_bytelevel_char(b: u8) -> char {
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1..=0xAC)
            .chain(0xAE..=0xFF)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&x| x as u32).collect();
        let mut n = 0u32;
        for byte in 0u8..=255u8 {
            if !bs.contains(&byte) {
                bs.push(byte);
                cs.push(256 + n);
                n += 1;
            }
        }
        let idx = bs.iter().position(|&x| x == b).unwrap();
        char::from_u32(cs[idx]).unwrap()
    }

    pub(crate) fn bytes_to_bytelevel_str(bytes: &[u8]) -> String {
        bytes.iter().map(|&b| byte_to_bytelevel_char(b)).collect()
    }

    /// Build a synthetic ByteLevel BPE `tokenizer.json` containing all 256 single-byte
    /// tokens plus optional extra BPE vocab tokens and added special tokens.
    pub(crate) fn build_synthetic_bytelevel_tokenizer_json(
        extra_vocab: &[&str],
        merges: &[&str],
        special_tokens: &[&str],
    ) -> Vec<u8> {
        let mut vocab: BTreeMap<String, u32> = BTreeMap::new();
        let mut next_id = 0u32;

        // Place special tokens at IDs 0, 1, 2, ... so bos=0, eos=1, pad=2 align naturally.
        let mut added_tokens = Vec::new();
        for &tok in special_tokens {
            let id = next_id;
            next_id += 1;
            vocab.insert(tok.to_string(), id);
            added_tokens.push(serde_json::json!({
                "id": id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }

        // Add all 256 single-byte ByteLevel tokens so arbitrary UTF-8 encodes/decodes cleanly.
        for b in 0u8..=255u8 {
            let s = byte_to_bytelevel_char(b).to_string();
            if !vocab.contains_key(&s) {
                vocab.insert(s, next_id);
                next_id += 1;
            }
        }

        // Add extra multi-byte tokens (already in ByteLevel encoding).
        for &tok in extra_vocab {
            if !vocab.contains_key(tok) {
                vocab.insert(tok.to_string(), next_id);
                next_id += 1;
            }
        }

        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges
            }
        });
        serde_json::to_vec(&json).unwrap()
    }

    fn build_synthetic_tokenizer_with_decoder(
        tokens: &[&str],
        special_tokens: &[&str],
        decoder: Value,
    ) -> Vec<u8> {
        let mut vocab: BTreeMap<String, u32> = BTreeMap::new();
        let mut next_id = 0u32;
        let mut added_tokens = Vec::new();
        for &tok in special_tokens {
            let id = next_id;
            next_id += 1;
            vocab.insert(tok.to_string(), id);
            added_tokens.push(serde_json::json!({
                "id": id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
        for &tok in tokens {
            if !vocab.contains_key(tok) {
                vocab.insert(tok.to_string(), next_id);
                next_id += 1;
            }
        }
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": decoder,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        serde_json::to_vec(&json).unwrap()
    }

    fn naive_full_prefix_decode(tok: &BfTokenizer, ids: &[u32], skip_special: bool) -> String {
        let mut emitted = String::new();
        for end in 1..=ids.len() {
            let full = tok.decode(&ids[..end], skip_special).unwrap();
            let stable_len = if full.ends_with('\u{FFFD}') {
                full.len() - '\u{FFFD}'.len_utf8()
            } else {
                full.len()
            };
            let stable = &full[..stable_len];
            if stable.starts_with(&emitted) {
                emitted = stable.to_string();
            }
        }
        emitted
    }

    fn stream_all(
        tok: &BfTokenizer,
        ids: &[u32],
        skip_special: bool,
    ) -> (String, Vec<String>) {
        let mut detok = tok
            .streaming_detokenizer()
            .with_skip_special_tokens(skip_special);
        let mut out = String::new();
        let mut pieces = Vec::new();
        for &id in ids {
            let piece = detok.push_token(id).unwrap();
            if !piece.is_empty() {
                pieces.push(piece.clone());
            }
            out.push_str(&piece);
        }
        let tail = detok.finalize().unwrap();
        if !tail.is_empty() {
            pieces.push(tail.clone());
        }
        out.push_str(&tail);
        assert_eq!(detok.finalize().unwrap(), "");
        (out, pieces)
    }

    #[test]
    fn encode_decode_and_defaults() {
        let bytes = build_synthetic_bytelevel_tokenizer_json(
            &[],
            &[],
            &[
                crate::BOS_TOKEN,
                crate::EOS_TOKEN,
                "<pad>",
                crate::THINK_START,
                crate::THINK_END,
            ],
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        assert_eq!(tok.bos_token_id(), 0);
        assert_eq!(tok.eos_token_id(), 1);
        assert_eq!(tok.pad_token_id(), 2);
        assert_eq!(tok.vocab_size(), 256 + 5);
        assert_eq!(tok.id_to_token(0).as_deref(), Some(crate::BOS_TOKEN));
        assert_eq!(tok.decode_token(0).unwrap(), crate::BOS_TOKEN);

        let text = "Hello, 世界! 🎉";
        let ids = tok.encode(text, false).unwrap();
        let decoded = tok.decode(&ids, false).unwrap();
        assert_eq!(decoded, text);
    }

    #[test]
    fn from_model_dir_reads_config_and_tokenizer_config() {
        let dir = std::env::temp_dir().join(format!(
            "bf_tokenizer_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let tok_bytes = build_synthetic_bytelevel_tokenizer_json(
            &[],
            &[],
            &["<pad>", "<bos>", "<eos>"],
        );
        std::fs::write(dir.join("tokenizer.json"), tok_bytes).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"bos_token": "<bos>", "eos_token": {"content": "<eos>"}, "pad_token": "<pad>"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"text_config": {"bos_token_id": 1, "eos_token_id": [2, 99]}}"#,
        )
        .unwrap();

        let tok = BfTokenizer::from_model_dir(&dir).unwrap();
        assert_eq!(tok.bos_token_id(), 1);
        assert_eq!(tok.eos_token_id(), 2);
        assert_eq!(tok.eos_token_ids(), &[2, 99]);
        assert_eq!(tok.pad_token_id(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn from_model_dir_reads_eos_token_id_array_from_tokenizer_config() {
        let dir = std::env::temp_dir().join(format!(
            "bf_tokenizer_eos_array_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let tok_bytes = build_synthetic_bytelevel_tokenizer_json(
            &[],
            &[],
            &["<pad>", "<bos>", "<eos>"],
        );
        std::fs::write(dir.join("tokenizer.json"), tok_bytes).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"bos_token": "<bos>", "eos_token": {"content": "<eos>"}, "pad_token": "<pad>", "eos_token_id": [2, 99]}"#,
        )
        .unwrap();

        let tok = BfTokenizer::from_model_dir(&dir).unwrap();
        assert_eq!(tok.bos_token_id(), 1);
        assert_eq!(tok.eos_token_id(), 2);
        assert_eq!(tok.eos_token_ids(), &[2, 99]);
        assert_eq!(tok.pad_token_id(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn span_encoding_keeps_literal_control_tokens_as_plain_text() {
        let specials = [
            crate::BOS_TOKEN,
            crate::EOS_TOKEN,
            crate::USER_TOKEN,
            crate::ASSISTANT_TOKEN,
            crate::chat_template::SYSTEM_TOKEN,
            crate::THINK_START,
            crate::THINK_END,
            crate::chat_template::DSML_TOKEN,
        ];
        let bytes = build_synthetic_bytelevel_tokenizer_json(&[], &[], &specials);
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let user_id = tok.token_to_id(crate::USER_TOKEN).unwrap();
        let assistant_id = tok.token_to_id(crate::ASSISTANT_TOKEN).unwrap();
        let bos_id = tok.token_to_id(crate::BOS_TOKEN).unwrap();

        let literal = tok.encode_literal(crate::USER_TOKEN).unwrap();
        assert!(!literal.contains(&user_id));

        let msgs = vec![crate::ChatMessage::user(format!(
            "quoted {}{} and </think> markers",
            crate::USER_TOKEN,
            crate::ASSISTANT_TOKEN
        ))];
        let prompt = crate::chat_template::format_deepseek_v41_prompt_spanned(
            &msgs,
            &[],
            crate::ThinkingMode::Chat,
            crate::ReasoningEffort::Off,
            true,
        );
        let ids = tok.encode_spanned_prompt(&prompt).unwrap();
        assert_eq!(ids.first().copied(), Some(bos_id));
        assert_eq!(ids.iter().filter(|&&id| id == user_id).count(), 1);
        assert_eq!(ids.iter().filter(|&&id| id == assistant_id).count(), 1);
        assert_eq!(tok.decode(&ids, false).unwrap(), prompt.text);
    }

    #[test]
    fn streaming_detokenizer_holds_split_multibyte_utf8() {
        let bytes = build_synthetic_bytelevel_tokenizer_json(
            &[],
            &[],
            &[crate::BOS_TOKEN, crate::EOS_TOKEN, "<pad>"],
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();

        // Single-byte tokens mean 2-byte ('é'), 3-byte ('中'), and 4-byte ('🎉') chars
        // are split across 2, 3, and 4 individual tokens.
        let sample = "Hi é 中 🎉!";
        let ids = tok.encode(sample, false).unwrap();
        assert!(ids.len() > sample.chars().count());

        let mut detok = tok.streaming_detokenizer();
        let mut streamed = String::new();
        let mut emitted_pieces = Vec::new();
        for &id in &ids {
            let piece = detok.push_token(id).unwrap();
            assert!(
                !piece.contains('\u{FFFD}'),
                "should never emit U+FFFD for valid split UTF-8, got {piece:?}"
            );
            if !piece.is_empty() {
                emitted_pieces.push(piece.clone());
            }
            streamed.push_str(&piece);
        }
        let tail = detok.finalize().unwrap();
        streamed.push_str(&tail);

        assert_eq!(streamed, sample);
        assert!(emitted_pieces.contains(&"é".to_string()));
        assert!(emitted_pieces.contains(&"中".to_string()));
        assert!(emitted_pieces.contains(&"🎉".to_string()));
    }

    #[test]
    fn streaming_detokenizer_mixed_prefix_and_incomplete_tail_flush() {
        // Token containing "ok" + first byte of '中' (0xE4), followed by remaining bytes [0xB8, 0xAD].
        let tok_a = bytes_to_bytelevel_str(&[b'o', b'k', 0xE4]);
        let tok_b = bytes_to_bytelevel_str(&[0xB8, 0xAD, b'!']);
        let tok_bad = bytes_to_bytelevel_str(&[0xF0, 0x9F]); // dangling incomplete emoji

        let bytes = build_synthetic_bytelevel_tokenizer_json(
            &[&tok_a, &tok_b, &tok_bad],
            &[],
            &[crate::BOS_TOKEN, crate::EOS_TOKEN, "<pad>"],
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let id_a = tok.token_to_id(&tok_a).unwrap();
        let id_b = tok.token_to_id(&tok_b).unwrap();
        let id_bad = tok.token_to_id(&tok_bad).unwrap();

        let mut detok = tok.streaming_detokenizer();
        assert_eq!(detok.push_token(id_a).unwrap(), "ok");
        assert_eq!(detok.push_token(id_b).unwrap(), "中!");
        // Dangling incomplete bytes held until finalize.
        assert_eq!(detok.push_token(id_bad).unwrap(), "");
        assert_eq!(detok.finalize().unwrap(), "\u{FFFD}");
        // Second finalize is empty.
        assert_eq!(detok.finalize().unwrap(), "");
    }

    #[test]
    fn streaming_detokenizer_matches_naive_full_prefix_decode() {
        let bytes = build_synthetic_bytelevel_tokenizer_json(
            &[],
            &[],
            &[
                crate::BOS_TOKEN,
                crate::EOS_TOKEN,
                "<pad>",
                crate::THINK_START,
                crate::THINK_END,
            ],
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let burst = "Streaming detokenizer burst test: 你好, café, 🎉! ".repeat(4);
        let samples: [(&str, &str); 6] = [
            ("ascii", "The quick brown fox jumps over the lazy dog. 0123456789"),
            (
                "multibyte",
                "Café naïve résumé — 中文测试，你好世界！",
            ),
            ("emoji", "🎉🚀👨‍👩‍👧‍👦🧪❤️"),
            (
                "code_json",
                r#"{"key":"value","n":123,"nested":[true,false,null],"emoji":"🎉","cjk":"中文"}"#,
            ),
            (
                "code",
                "fn main() {\n    println!(\"héllo 世界 🎉\");\n}\n",
            ),
            ("burst", burst.as_str()),
        ];

        for (name, text) in samples {
            let ids = tok.encode(text, false).unwrap();
            let expected_full = tok.decode(&ids, false).unwrap();
            assert_eq!(expected_full, text, "sample {name}");

            let naive = naive_full_prefix_decode(&tok, &ids, false);
            let (streamed, pieces) = stream_all(&tok, &ids, false);
            assert_eq!(streamed, naive, "sample {name} vs naive full-prefix decode");
            assert_eq!(streamed, expected_full, "sample {name} vs full decode");
            assert!(
                pieces.iter().all(|piece| !piece.contains('\u{FFFD}')),
                "sample {name} emitted replacement char"
            );

            // Multi-token burst path must be byte-for-byte identical.
            let mut burst_detok = tok.streaming_detokenizer();
            let mut burst_out = burst_detok.push_tokens(&ids).unwrap();
            burst_out.push_str(&burst_detok.finalize().unwrap());
            assert_eq!(burst_out, expected_full, "sample {name} burst");

            // Reset must make the detokenizer reusable for a second identical stream.
            let mut reused = tok.streaming_detokenizer();
            for _ in 0..2 {
                reused.reset();
                let mut out = reused.push_tokens(&ids).unwrap();
                out.push_str(&reused.finalize().unwrap());
                assert_eq!(out, expected_full, "sample {name} after reset");
            }
        }
    }

    #[test]
    fn streaming_detokenizer_metaspace_matches_naive_prefix_and_skips_specials() {
        let tokens = ["▁Hello", "▁world", "▁中", "▁文", "▁!", "▁🎉"];
        let bytes = build_synthetic_tokenizer_with_decoder(
            &tokens,
            &[crate::BOS_TOKEN, crate::EOS_TOKEN, "<pad>"],
            serde_json::json!({
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "always",
                "split": true
            }),
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let ids: Vec<u32> = tokens
            .iter()
            .map(|tok_str| tok.token_to_id(tok_str).unwrap())
            .collect();
        let full = tok.decode(&ids, false).unwrap();
        assert_eq!(full, "Hello world 中 文 ! 🎉");

        let mut detok = tok.streaming_detokenizer();
        let mut out = String::new();
        let mut previous_full = String::new();
        for (idx, &id) in ids.iter().enumerate() {
            let piece = detok.push_token(id).unwrap();
            let prefix_full = tok.decode(&ids[..=idx], false).unwrap();
            assert!(
                prefix_full.starts_with(&previous_full),
                "prefix must be monotonic for metaspace sample"
            );
            assert_eq!(
                piece,
                prefix_full[previous_full.len()..],
                "metaspace piece {idx}"
            );
            out.push_str(&piece);
            previous_full = prefix_full;
        }
        assert_eq!(detok.finalize().unwrap(), "");
        assert_eq!(out, full);

        let bos = tok.token_to_id(crate::BOS_TOKEN).unwrap();
        let with_special = vec![ids[0], bos, ids[1], ids[2], bos, ids[3]];
        for skip in [false, true] {
            let expected = tok.decode(&with_special, skip).unwrap();
            let (streamed, _) = stream_all(&tok, &with_special, skip);
            assert_eq!(streamed, expected, "metaspace skip_special={skip}");
            assert_eq!(
                streamed,
                naive_full_prefix_decode(&tok, &with_special, skip),
                "metaspace skip_special={skip} naive"
            );
        }
    }

    #[test]
    fn streaming_detokenizer_bpe_matches_naive_prefix_and_skips_specials() {
        let tokens = ["Hello</w>", "world</w>", "café</w>", "!</w>"];
        let bytes = build_synthetic_tokenizer_with_decoder(
            &tokens,
            &[crate::BOS_TOKEN, crate::EOS_TOKEN, "<pad>"],
            serde_json::json!({
                "type": "BPEDecoder",
                "suffix": "</w>"
            }),
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let ids: Vec<u32> = tokens
            .iter()
            .map(|tok_str| tok.token_to_id(tok_str).unwrap())
            .collect();
        let full = tok.decode(&ids, false).unwrap();
        assert_eq!(full, "Hello world café !");

        let mut detok = tok.streaming_detokenizer();
        let mut out = String::new();
        let mut previous_full = String::new();
        for (idx, &id) in ids.iter().enumerate() {
            let piece = detok.push_token(id).unwrap();
            let prefix_full = tok.decode(&ids[..=idx], false).unwrap();
            assert!(prefix_full.starts_with(&previous_full));
            assert_eq!(
                piece,
                prefix_full[previous_full.len()..],
                "bpe piece {idx}"
            );
            out.push_str(&piece);
            previous_full = prefix_full;
        }
        assert_eq!(detok.finalize().unwrap(), "");
        assert_eq!(out, full);

        let bos = tok.token_to_id(crate::BOS_TOKEN).unwrap();
        let with_special = vec![ids[0], bos, ids[1], ids[2], bos, ids[3]];
        for skip in [false, true] {
            let expected = tok.decode(&with_special, skip).unwrap();
            let (streamed, _) = stream_all(&tok, &with_special, skip);
            assert_eq!(streamed, expected, "bpe skip_special={skip}");
            assert_eq!(
                streamed,
                naive_full_prefix_decode(&tok, &with_special, skip),
                "bpe skip_special={skip} naive"
            );
        }
    }

    #[test]
    fn streaming_detokenizer_sentencepiece_byte_fallback_matches_full_decode() {
        let tokens = [
            "▁Hello",
            "▁world",
            "<0xC3>",
            "<0xA9>",
            "<0xE4>",
            "<0xB8>",
            "<0xAD>",
            "<0xF0>",
            "<0x9F>",
            "<0x8E>",
            "<0x89>",
            "<0x21>",
        ];
        let bytes = build_synthetic_tokenizer_with_decoder(
            &tokens,
            &[crate::BOS_TOKEN, crate::EOS_TOKEN, "<pad>"],
            serde_json::json!({
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
                ]
            }),
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let id = |s: &str| tok.token_to_id(s).unwrap();
        let ids = vec![
            id("▁Hello"),
            id("<0xC3>"),
            id("<0xA9>"),
            id("<0xE4>"),
            id("<0xB8>"),
            id("<0xAD>"),
            id("▁world"),
            id("<0xF0>"),
            id("<0x9F>"),
            id("<0x8E>"),
            id("<0x89>"),
            id("<0x21>"),
        ];
        let full = tok.decode(&ids, false).unwrap();
        assert_eq!(full, "Helloé中 world🎉!");
        let (streamed, pieces) = stream_all(&tok, &ids, false);
        assert_eq!(streamed, full);
        assert!(pieces.iter().any(|piece| piece == "é"));
        assert!(pieces.iter().any(|piece| piece == "中"));
        assert!(pieces.iter().any(|piece| piece == "🎉"));
        assert!(!streamed.contains('\u{FFFD}'));

        // ByteFallback followed by Metaspace (without Fuse).
        let bytes = build_synthetic_tokenizer_with_decoder(
            &tokens,
            &[crate::BOS_TOKEN, crate::EOS_TOKEN, "<pad>"],
            serde_json::json!({
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {
                        "type": "Metaspace",
                        "replacement": "▁",
                        "prepend_scheme": "always",
                        "split": true
                    }
                ]
            }),
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let id = |s: &str| tok.token_to_id(s).unwrap();
        let ids = vec![
            id("▁Hello"),
            id("<0xE4>"),
            id("<0xB8>"),
            id("<0xAD>"),
            id("▁world"),
        ];
        let full = tok.decode(&ids, false).unwrap();
        assert_eq!(full, "Hello中 world");
        let (streamed, pieces) = stream_all(&tok, &ids, false);
        assert_eq!(streamed, full);
        assert!(pieces.iter().any(|piece| piece == "中"));
        assert!(!streamed.contains('\u{FFFD}'));
    }

    #[test]
    fn streaming_detokenizer_special_tokens_reset_and_dangling_byte_fallback() {
        let tokens = ["▁ok", "<0xF0>", "<0x9F>"];
        let bytes = build_synthetic_tokenizer_with_decoder(
            &tokens,
            &[crate::BOS_TOKEN, crate::EOS_TOKEN, "<pad>"],
            serde_json::json!({
                "type": "Sequence",
                "decoders": [
                    {"type": "ByteFallback"},
                    {
                        "type": "Metaspace",
                        "replacement": "▁",
                        "prepend_scheme": "always",
                        "split": true
                    }
                ]
            }),
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let id = |s: &str| tok.token_to_id(s).unwrap();
        let ids = vec![id("▁ok"), id("<0xF0>"), id("<0x9F>")];

        let mut detok = tok.streaming_detokenizer();
        assert_eq!(detok.push_token(ids[0]).unwrap(), "ok");
        assert_eq!(detok.push_token(ids[1]).unwrap(), "");
        assert_eq!(detok.push_token(ids[2]).unwrap(), "");
        assert_eq!(detok.finalize().unwrap(), "\u{FFFD}\u{FFFD}");
        assert_eq!(detok.finalize().unwrap(), "");

        detok.reset();
        assert_eq!(detok.push_token(ids[0]).unwrap(), "ok");
        assert_eq!(detok.push_token(ids[1]).unwrap(), "");
        assert_eq!(detok.push_token(ids[2]).unwrap(), "");
        assert_eq!(detok.finalize().unwrap(), "\u{FFFD}\u{FFFD}");
    }
}
