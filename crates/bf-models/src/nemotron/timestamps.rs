//! Embedded SentencePiece `ModelProto` parser and Unigram LM tokenizer,
//! exact CTC banded Viterbi word-timestamp alignment with Hungarian speaker
//! mapping, prompt resolution, and speaker-turn grouping.
//!
//! Pure Rust with zero external C/C++ dependencies.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail};
use bf_weights::SafetensorsStore;
use serde::{Deserialize, Serialize};

/// SentencePiece token type enum from `sentencepiece_model.proto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl PieceType {
    fn from_u64(v: u64) -> Self {
        match v {
            2 => PieceType::Unknown,
            3 => PieceType::Control,
            4 => PieceType::UserDefined,
            5 => PieceType::Unused,
            6 => PieceType::Byte,
            _ => PieceType::Normal,
        }
    }
}

/// One vocabulary piece parsed from `ModelProto.pieces`.
#[derive(Debug, Clone)]
struct SentencePieceEntry {
    piece: String,
    score: f32,
    piece_type: PieceType,
}

/// Pure-Rust SentencePiece Unigram LM tokenizer decoded directly from a
/// `ModelProto` byte buffer (e.g. `ctc_timestamp.tokenizer.model_proto`).
#[derive(Debug, Clone)]
pub struct SentencePieceTokenizer {
    pieces: Vec<SentencePieceEntry>,
    piece_to_id: HashMap<String, u32>,
    unk_id: u32,
    byte_pieces: [Option<u32>; 256],
    has_byte_fallback: bool,
    min_normal_score: f32,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    max_piece_bytes: usize,
    max_user_defined_bytes: usize,
}

impl SentencePieceTokenizer {
    /// Parse a raw SentencePiece `ModelProto` protobuf message.
    pub fn from_model_proto(proto: &[u8]) -> Result<Self> {
        let mut pieces = Vec::new();
        let mut add_dummy_prefix = true;
        let mut remove_extra_whitespaces = true;
        let mut escape_whitespaces = true;

        let mut pos = 0usize;
        while pos < proto.len() {
            let (tag, next) = read_varint(proto, pos).context("reading ModelProto tag")?;
            pos = next;
            let field_num = tag >> 3;
            let wire_type = tag & 7;
            match (field_num, wire_type) {
                (1, 2) => {
                    let (msg, end) =
                        read_len_delimited(proto, pos).context("reading ModelProto.pieces")?;
                    pos = end;
                    pieces.push(parse_sentence_piece(msg)?);
                }
                (3, 2) => {
                    let (msg, end) = read_len_delimited(proto, pos)
                        .context("reading ModelProto.normalizer_spec")?;
                    pos = end;
                    let (adp, rew, ew) = parse_normalizer_spec(msg)?;
                    if let Some(v) = adp {
                        add_dummy_prefix = v;
                    }
                    if let Some(v) = rew {
                        remove_extra_whitespaces = v;
                    }
                    if let Some(v) = ew {
                        escape_whitespaces = v;
                    }
                }
                _ => {
                    pos = skip_field(proto, pos, wire_type)
                        .with_context(|| format!("skipping ModelProto field {field_num}"))?;
                }
            }
        }

        if pieces.is_empty() {
            bail!("SentencePiece ModelProto contains no pieces");
        }

        let mut piece_to_id = HashMap::with_capacity(pieces.len());
        let mut unk_id = 0u32;
        let mut byte_pieces = [None; 256];
        let mut has_byte_fallback = false;
        let mut min_normal_score = 0.0f32;
        let mut saw_normal = false;
        let mut max_piece_bytes = 0usize;
        let mut max_user_defined_bytes = 0usize;

        for (i, entry) in pieces.iter().enumerate() {
            let id = u32::try_from(i).context("vocabulary size overflows u32")?;
            piece_to_id.entry(entry.piece.clone()).or_insert(id);
            match entry.piece_type {
                PieceType::Unknown => unk_id = id,
                PieceType::Byte => {
                    if let Some(b) = parse_byte_piece(&entry.piece) {
                        byte_pieces[b as usize] = Some(id);
                        has_byte_fallback = true;
                    }
                }
                PieceType::Normal => {
                    if !saw_normal || entry.score < min_normal_score {
                        min_normal_score = entry.score;
                        saw_normal = true;
                    }
                    max_piece_bytes = max_piece_bytes.max(entry.piece.len());
                }
                PieceType::UserDefined => {
                    max_user_defined_bytes = max_user_defined_bytes.max(entry.piece.len());
                }
                PieceType::Control | PieceType::Unused => {}
            }
        }

        Ok(Self {
            pieces,
            piece_to_id,
            unk_id,
            byte_pieces,
            has_byte_fallback,
            min_normal_score,
            add_dummy_prefix,
            remove_extra_whitespaces,
            escape_whitespaces,
            max_piece_bytes,
            max_user_defined_bytes,
        })
    }

    /// Normalize input text following SentencePiece's whitespace rules.
    fn normalize(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 4);
        if self.remove_extra_whitespaces {
            let mut prev_space = false;
            for ch in text.trim().chars() {
                if ch.is_whitespace() {
                    if !prev_space {
                        out.push(if self.escape_whitespaces { '▁' } else { ' ' });
                        prev_space = true;
                    }
                } else {
                    out.push(ch);
                    prev_space = false;
                }
            }
        } else {
            for ch in text.chars() {
                if ch == ' ' && self.escape_whitespaces {
                    out.push('▁');
                } else {
                    out.push(ch);
                }
            }
        }
        if self.add_dummy_prefix && !out.is_empty() {
            let prefix = if self.escape_whitespaces { '▁' } else { ' ' };
            if !out.starts_with(prefix) {
                out.insert(0, prefix);
            }
        }
        out
    }

    /// Number of pieces in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Look up the string for a token ID.
    pub fn id_to_piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(|e| e.piece.as_str())
    }

    /// Encode text using exact Unigram Viterbi dynamic programming with
    /// optional `USER_DEFINED` greedy matches and `<0xXX>` byte fallback.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let normalized = self.normalize(text);
        if normalized.is_empty() {
            return Vec::new();
        }
        let n = normalized.len();
        let bytes = normalized.as_bytes();
        let unk_score = self.min_normal_score - 10.0;

        #[derive(Clone)]
        struct BestStep {
            score: f64,
            prev: usize,
            token_ids: Vec<u32>,
            is_unk: bool,
        }

        let mut dp: Vec<Option<BestStep>> = vec![None; n + 1];
        dp[0] = Some(BestStep {
            score: 0.0,
            prev: 0,
            token_ids: Vec::new(),
            is_unk: false,
        });

        let mut pos = 0usize;
        while pos < n {
            if let Some(cur_score) = dp[pos].as_ref().map(|s| s.score) {
                let ch = normalized[pos..].chars().next().unwrap();
                let ch_len = ch.len_utf8();

                // Check longest USER_DEFINED piece at this position first.
                let mut matched_ud = false;
                if self.max_user_defined_bytes > 0 {
                    let max_end = (pos + self.max_user_defined_bytes).min(n);
                    let mut end = max_end;
                    while end > pos {
                        if normalized.is_char_boundary(end) {
                            let slice = &normalized[pos..end];
                            if let Some(&id) = self.piece_to_id.get(slice)
                                && self.pieces[id as usize].piece_type == PieceType::UserDefined
                            {
                                let cand_score = cur_score + 0.0;
                                if dp[end].as_ref().is_none_or(|b| cand_score > b.score) {
                                    dp[end] = Some(BestStep {
                                        score: cand_score,
                                        prev: pos,
                                        token_ids: vec![id],
                                        is_unk: false,
                                    });
                                }
                                matched_ud = true;
                                break;
                            }
                        }
                        end -= 1;
                    }
                }

                if !matched_ud {
                    let mut has_single_char = false;
                    let max_end = (pos + self.max_piece_bytes).min(n);
                    let mut end = pos + ch_len;
                    while end <= max_end {
                        if normalized.is_char_boundary(end) {
                            let slice = &normalized[pos..end];
                            if let Some(&id) = self.piece_to_id.get(slice) {
                                let entry = &self.pieces[id as usize];
                                if entry.piece_type == PieceType::Normal {
                                    if end == pos + ch_len {
                                        has_single_char = true;
                                    }
                                    let cand_score = cur_score + entry.score as f64;
                                    if dp[end].as_ref().is_none_or(|b| cand_score > b.score) {
                                        dp[end] = Some(BestStep {
                                            score: cand_score,
                                            prev: pos,
                                            token_ids: vec![id],
                                            is_unk: false,
                                        });
                                    }
                                }
                            }
                        }
                        end += 1;
                    }

                    if !has_single_char {
                        let ch_end = pos + ch_len;
                        let cand_score = cur_score + unk_score as f64;
                        if dp[ch_end].as_ref().is_none_or(|b| cand_score > b.score) {
                            let mut ids = Vec::new();
                            let mut used_bytes = false;
                            if self.has_byte_fallback {
                                let mut all_ok = true;
                                for &b in &bytes[pos..ch_end] {
                                    if let Some(bid) = self.byte_pieces[b as usize] {
                                        ids.push(bid);
                                    } else {
                                        all_ok = false;
                                        break;
                                    }
                                }
                                if all_ok {
                                    used_bytes = true;
                                } else {
                                    ids.clear();
                                }
                            }
                            if !used_bytes {
                                ids.push(self.unk_id);
                            }
                            dp[ch_end] = Some(BestStep {
                                score: cand_score,
                                prev: pos,
                                token_ids: ids,
                                is_unk: !used_bytes,
                            });
                        }
                    }
                }
            }

            let step = normalized[pos..].chars().next().unwrap().len_utf8();
            pos += step;
        }

        // Backtrack and merge consecutive UNKNOWN tokens (matching SentencePiece).
        let mut chunks: Vec<(Vec<u32>, bool)> = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let step = dp[cur]
                .as_ref()
                .expect("Viterbi DP always covers every UTF-8 boundary");
            chunks.push((step.token_ids.clone(), step.is_unk));
            cur = step.prev;
        }
        chunks.reverse();

        let mut out = Vec::new();
        let mut prev_unk = false;
        for (ids, is_unk) in chunks {
            if is_unk && prev_unk {
                continue;
            }
            out.extend(ids);
            prev_unk = is_unk;
        }
        out
    }

    /// Map a literal piece string to its vocabulary ID (or `unk_id`).
    pub fn piece_to_id(&self, piece: &str) -> u32 {
        self.piece_to_id.get(piece).copied().unwrap_or(self.unk_id)
    }

    /// Vocabulary ID of the UNKNOWN token.
    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }
}

/// Abstract tokenizer interface for CTC transcript alignment.
pub trait AlignmentTokenizer {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn piece_to_id(&self, piece: &str) -> u32;
    fn unk_id(&self) -> u32;
}

impl AlignmentTokenizer for SentencePieceTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        SentencePieceTokenizer::encode(self, text)
    }

    fn piece_to_id(&self, piece: &str) -> u32 {
        SentencePieceTokenizer::piece_to_id(self, piece)
    }

    fn unk_id(&self) -> u32 {
        SentencePieceTokenizer::unk_id(self)
    }
}

/// Load the embedded `ctc_timestamp.tokenizer.model_proto` tensor from a
/// checkpoint's safetensors shards, if present.
pub fn embedded_tokenizer_proto(model_dir: &Path) -> Result<Option<Vec<u8>>> {
    let store = SafetensorsStore::open_dir(model_dir)
        .with_context(|| format!("opening safetensors in `{}`", model_dir.display()))?;
    let key = "ctc_timestamp.tokenizer.model_proto";
    if !store.contains(key) {
        return Ok(None);
    }
    let bytes = store
        .read_tensor_bytes(key)
        .with_context(|| format!("reading `{key}`"))?;
    Ok(Some(bytes))
}

/// Load the alignment SentencePiece tokenizer from `<dir>/alignment_tokenizer/tokenizer.model`
/// or from the embedded `ctc_timestamp.tokenizer.model_proto` safetensors tensor.
pub fn load_alignment_tokenizer(model_dir: &Path) -> Result<Option<SentencePieceTokenizer>> {
    let file_path = model_dir.join("alignment_tokenizer").join("tokenizer.model");
    let proto = if file_path.is_file() {
        Some(
            std::fs::read(&file_path)
                .with_context(|| format!("reading `{}`", file_path.display()))?,
        )
    } else {
        embedded_tokenizer_proto(model_dir)?
    };
    match proto {
        Some(bytes) => Ok(Some(SentencePieceTokenizer::from_model_proto(&bytes)?)),
        None => Ok(None),
    }
}

fn parse_byte_piece(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn parse_sentence_piece(msg: &[u8]) -> Result<SentencePieceEntry> {
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut piece_type = PieceType::Normal;

    let mut pos = 0usize;
    while pos < msg.len() {
        let (tag, next) = read_varint(msg, pos).context("reading SentencePiece tag")?;
        pos = next;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match (field_num, wire_type) {
            (1, 2) => {
                let (bytes, end) = read_len_delimited(msg, pos)?;
                pos = end;
                piece = std::str::from_utf8(bytes)
                    .context("SentencePiece piece is not valid UTF-8")?
                    .to_string();
            }
            (2, 5) => {
                if msg.len() - pos < 4 {
                    bail!("truncated float in SentencePiece.score");
                }
                score = f32::from_le_bytes([msg[pos], msg[pos + 1], msg[pos + 2], msg[pos + 3]]);
                pos += 4;
            }
            (3, 0) => {
                let (v, end) = read_varint(msg, pos)?;
                pos = end;
                piece_type = PieceType::from_u64(v);
            }
            _ => {
                pos = skip_field(msg, pos, wire_type)?;
            }
        }
    }

    Ok(SentencePieceEntry {
        piece,
        score,
        piece_type,
    })
}

fn parse_normalizer_spec(msg: &[u8]) -> Result<(Option<bool>, Option<bool>, Option<bool>)> {
    let mut add_dummy_prefix = None;
    let mut remove_extra_whitespaces = None;
    let mut escape_whitespaces = None;
    let mut pos = 0usize;
    while pos < msg.len() {
        let (tag, next) = read_varint(msg, pos)?;
        pos = next;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match (field_num, wire_type) {
            (3, 0) => {
                let (v, end) = read_varint(msg, pos)?;
                pos = end;
                add_dummy_prefix = Some(v != 0);
            }
            (4, 0) => {
                let (v, end) = read_varint(msg, pos)?;
                pos = end;
                remove_extra_whitespaces = Some(v != 0);
            }
            (5, 0) => {
                let (v, end) = read_varint(msg, pos)?;
                pos = end;
                escape_whitespaces = Some(v != 0);
            }
            _ => {
                pos = skip_field(msg, pos, wire_type)?;
            }
        }
    }
    Ok((add_dummy_prefix, remove_extra_whitespaces, escape_whitespaces))
}

fn read_varint(buf: &[u8], mut pos: usize) -> Result<(u64, usize)> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if pos >= buf.len() {
            bail!("truncated protobuf varint");
        }
        let b = buf[pos];
        pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok((val, pos));
        }
        shift += 7;
        if shift >= 70 {
            bail!("protobuf varint overflow");
        }
    }
}

fn read_len_delimited(buf: &[u8], pos: usize) -> Result<(&[u8], usize)> {
    let (len, start) = read_varint(buf, pos)?;
    let len = usize::try_from(len).context("protobuf length overflows usize")?;
    if buf.len() - start < len {
        bail!("truncated protobuf length-delimited field");
    }
    Ok((&buf[start..start + len], start + len))
}

fn skip_field(buf: &[u8], pos: usize, wire_type: u64) -> Result<usize> {
    match wire_type {
        0 => Ok(read_varint(buf, pos)?.1),
        1 => {
            if buf.len() - pos < 8 {
                bail!("truncated 64-bit protobuf field");
            }
            Ok(pos + 8)
        }
        2 => Ok(read_len_delimited(buf, pos)?.1),
        5 => {
            if buf.len() - pos < 4 {
                bail!("truncated 32-bit protobuf field");
            }
            Ok(pos + 4)
        }
        other => bail!("unsupported protobuf wire type {other}"),
    }
}

// ---------------------------------------------------------------------------
// Tag scanning & script detection (zero external regex/unicode deps)
// ---------------------------------------------------------------------------

/// Parse a prefix `<spk:N>` (case-insensitive). Returns `(speaker_id, byte_len)`.
fn match_speaker_tag_at(s: &str, include_trailing_ws: bool) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    if bytes.len() < 7 || bytes[0] != b'<' {
        return None;
    }
    if !bytes[1..5].eq_ignore_ascii_case(b"spk:") {
        return None;
    }
    let mut i = 5usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 5 || i >= bytes.len() || bytes[i] != b'>' {
        return None;
    }
    let spk = s[5..i].parse::<usize>().ok()?;
    let mut end = i + 1;
    if include_trailing_ws {
        while end < s.len() {
            let ch = s[end..].chars().next()?;
            if ch.is_whitespace() {
                end += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    Some((spk, end))
}

/// Split `text` on `<spk:N>` (or `<spk:N>\s*` when `consume_ws` is true),
/// returning `(speaker_tag, segment_text)` pairs with exact Python semantics:
/// text before the first tag gets `None` if tags exist, or `Some(0)` if none.
fn split_speaker_tags(text: &str, consume_ws: bool) -> Vec<(Option<usize>, &str)> {
    let mut spans: Vec<(&str, usize)> = Vec::new();
    let mut tags: Vec<Option<usize>> = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;

    while i < text.len() {
        if text.as_bytes()[i] == b'<'
            && let Some((spk, len)) = match_speaker_tag_at(&text[i..], consume_ws)
        {
            spans.push((&text[seg_start..i], seg_start));
            tags.push(Some(spk));
            i += len;
            seg_start = i;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    spans.push((&text[seg_start..], seg_start));

    let first_tag = if tags.is_empty() { Some(0) } else { None };
    let mut result = Vec::with_capacity(spans.len());
    for (idx, (part, _)) in spans.into_iter().enumerate() {
        let tag = if idx == 0 { first_tag } else { tags[idx - 1] };
        result.push((tag, part));
    }
    result
}

/// Strip `<spk:N>\s*` tags (case-insensitive) from `text`.
fn strip_speaker_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < text.len() {
        if text.as_bytes()[i] == b'<'
            && let Some((_, len)) = match_speaker_tag_at(&text[i..], true)
        {
            i += len;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Full-match test for `(?i:<spk:\d+>)|<(?:ev|sty):[^<>]*>`.
fn is_kept_tag(word: &str) -> bool {
    if let Some((_, len)) = match_speaker_tag_at(word, false)
        && len == word.len()
    {
        return true;
    }
    let Some(inner) = word.strip_prefix('<').and_then(|s| s.strip_suffix('>')) else {
        return false;
    };
    let rest = if let Some(r) = inner.strip_prefix("ev:") {
        r
    } else if let Some(r) = inner.strip_prefix("sty:") {
        r
    } else {
        return false;
    };
    !rest.contains('<') && !rest.contains('>')
}

/// Compose Japanese kana + combining dakuten/handakuten (U+3099/U+309A) into
/// NFC precomposed codepoints when possible.
fn normalize_nfc_minimal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if (ch == '\u{3099}' || ch == '\u{309A}')
            && let Some(prev) = out.pop()
        {
            if let Some(comp) = compose_kana_mark(prev, ch) {
                out.push(comp);
            } else {
                out.push(prev);
                out.push(ch);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn compose_kana_mark(base: char, mark: char) -> Option<char> {
    let b = base as u32;
    let is_voiced = mark == '\u{3099}';
    // Hiragana & Katakana voiced pairs.
    let voiced_ranges: &[(u32, u32)] = &[
        (0x304B, 0x3061), // か..ち (step 2)
        (0x3064, 0x3068), // つ..と (step 2)
        (0x306F, 0x307B), // は..ほ (step 3)
        (0x30AB, 0x30C1), // カ..チ (step 2)
        (0x30C4, 0x30C8), // ツ..ト (step 2)
        (0x30CF, 0x30DB), // ハ..ホ (step 3)
    ];
    if is_voiced {
        for &(lo, hi) in voiced_ranges {
            if b >= lo && b <= hi {
                let step = if lo == 0x306F || lo == 0x30CF { 3 } else { 2 };
                if (b - lo).is_multiple_of(step) {
                    return char::from_u32(b + 1);
                }
            }
        }
        match base {
            'う' => Some('ゔ'),
            'ウ' => Some('ヴ'),
            'わ' => Some('\u{30F7}'),
            'ゐ' => Some('\u{30F8}'),
            'ゑ' => Some('\u{30F9}'),
            'を' => Some('\u{30FA}'),
            _ => None,
        }
    } else if (0x306F..=0x307B).contains(&b) && (b - 0x306F).is_multiple_of(3) {
        char::from_u32(b + 2)
    } else if (0x30CF..=0x30DB).contains(&b) && (b - 0x30CF).is_multiple_of(3) {
        char::from_u32(b + 2)
    } else {
        None
    }
}

fn detect_script_language(words: &[(String, Option<usize>)]) -> Option<&'static str> {
    let mut has_ko = false;
    let mut has_ja = false;
    let mut has_zh = false;
    let mut has_th = false;

    for (word, _) in words {
        if is_kept_tag(word) {
            continue;
        }
        for ch in word.chars() {
            let cp = ch as u32;
            if matches!(cp, 0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7AF | 0xD7B0..=0xD7FF) {
                has_ko = true;
            } else if matches!(cp, 0x3040..=0x309F | 0x30A0..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F) {
                has_ja = true;
            } else if matches!(cp, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x20000..=0x2EBEF | 0x2F800..=0x2FA1F | 0x30000..=0x323AF) {
                has_zh = true;
            } else if (0x0E00..=0x0E7F).contains(&cp) {
                has_th = true;
            }
        }
    }

    if has_ko {
        Some("ko")
    } else if has_ja {
        Some("ja")
    } else if has_zh {
        Some("zh")
    } else if has_th {
        Some("th")
    } else {
        None
    }
}

fn is_unicode_lmn(ch: char) -> bool {
    ch.is_alphanumeric() || matches!(ch as u32, 0x0300..=0x036F | 0x3099..=0x309A)
}

// ---------------------------------------------------------------------------
// Transcript tokenization & CTC alignment
// ---------------------------------------------------------------------------

/// One word (or CJK/JA character unit) with aligned timestamps and speaker tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub speaker: Option<usize>,
}

/// Speaker-tagged text segment returned when word timestamps are disabled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeakerSegment {
    pub text: String,
    pub speaker: Option<usize>,
}

/// Grouped speaker turn with start/end timestamps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerTurn {
    pub speaker: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Tokenized stream entries grouped per speaker tag, preserving transcript order.
pub type SpeakerStreams = Vec<(Option<usize>, Vec<(String, Vec<u32>)>)>;

/// Split a transcript by `<spk:N>` tags and tokenize each word (or character
/// for Chinese/Japanese) for CTC alignment.
pub fn tokenize_transcript(
    tokenizer: &dyn AlignmentTokenizer,
    text: &str,
    blank_id: u32,
    language: Option<&str>,
) -> Result<SpeakerStreams> {
    let cleaned = text.replace('—', " ");
    let parts = split_speaker_tags(&cleaned, false);
    let mut words: Vec<(String, Option<usize>)> = Vec::new();
    for (tag, part) in parts {
        for word in part.split_whitespace() {
            words.push((word.to_string(), tag));
        }
    }

    let lang = match language {
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "chinese" => Some("zh"),
            "japanese" => Some("ja"),
            "thai" => Some("th"),
            "zh" => Some("zh"),
            "ja" => Some("ja"),
            "th" => Some("th"),
            _ => Some(raw),
        },
        None => detect_script_language(&words),
    };
    if lang == Some("th") {
        bail!("Thai word timestamps require a word segmenter and are not supported");
    }

    let unk = tokenizer.unk_id();
    let boundary = tokenizer.piece_to_id("▁");
    let mut stream_indices: HashMap<Option<usize>, usize> = HashMap::new();
    let mut streams: SpeakerStreams = Vec::new();

    for (word, tag) in words {
        let units: Vec<(String, Vec<u32>)> =
            if matches!(lang, Some("zh" | "ja")) && !is_kept_tag(&word) {
                let mut u = Vec::new();
                for ch in normalize_nfc_minimal(&word).chars() {
                    if !is_unicode_lmn(ch) {
                        continue;
                    }
                    let ch_str = ch.to_string();
                    let tok = tokenizer.piece_to_id(&ch_str);
                    let ids = if tok == unk {
                        tokenizer
                            .encode(&format!(" {ch_str}"))
                            .into_iter()
                            .filter(|&id| id != boundary)
                            .collect()
                    } else {
                        vec![tok]
                    };
                    if ids.contains(&unk) {
                        bail!("Unrepresentable alignment character: {ch:?}");
                    }
                    u.push((ch_str, ids));
                }
                u
            } else {
                vec![(word.clone(), tokenizer.encode(&format!(" {word}")))]
            };

        for (_, ids) in &units {
            if ids.is_empty() || ids.iter().any(|&id| id >= blank_id) {
                bail!("Alignment tokenizer produced IDs outside the CTC vocabulary");
            }
        }
        if !units.is_empty() {
            let entry_idx = match stream_indices.get(&tag) {
                Some(&i) => i,
                None => {
                    let i = streams.len();
                    stream_indices.insert(tag, i);
                    streams.push((tag, Vec::new()));
                    i
                }
            };
            streams[entry_idx].1.extend(units);
        }
    }

    streams.retain(|(_, units)| !units.is_empty());
    Ok(streams)
}

/// NeMo's monotonic unique-trigram anchor band starts for long recordings.
pub fn band_starts(greedy: &[usize], target: &[usize], states: usize, width: usize) -> Vec<usize> {
    let frames = greedy.len();
    if frames == 0 {
        return Vec::new();
    }
    if width >= states || frames == 1 {
        return vec![0; frames];
    }

    // Deduplicate consecutive identical non-blank greedy predictions.
    let mut times = Vec::new();
    let mut dedup = Vec::new();
    for (i, &tok) in greedy.iter().enumerate() {
        if tok != 0 && (i == 0 || tok != greedy[i - 1]) {
            times.push(i);
            dedup.push(tok);
        }
    }

    let trigrams = |tokens: &[usize]| -> HashMap<(usize, usize, usize), Vec<usize>> {
        let mut map: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::new();
        if tokens.len() >= 3 {
            for i in 0..=tokens.len() - 3 {
                map.entry((tokens[i], tokens[i + 1], tokens[i + 2]))
                    .or_default()
                    .push(i);
            }
        }
        map
    };

    let left = trigrams(&dedup);
    let right = trigrams(target);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (key, lv) in &left {
        if lv.len() == 1
            && let Some(rv) = right.get(key)
            && rv.len() == 1
        {
            pairs.push((times[lv[0] + 1], 2 * (rv[0] + 1) + 1));
        }
    }
    pairs.sort_unstable();

    // Longest increasing subsequence on target state (bisect_left).
    let mut tails: Vec<usize> = Vec::new();
    let mut indices: Vec<usize> = Vec::new();
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(pairs.len());
    for (i, &(_, state)) in pairs.iter().enumerate() {
        let j = tails.partition_point(|&x| x < state);
        parents.push(if j > 0 { Some(indices[j - 1]) } else { None });
        if j == tails.len() {
            tails.push(state);
            indices.push(i);
        } else {
            tails[j] = state;
            indices[j] = i;
        }
    }

    let mut chosen = Vec::new();
    let mut cur = indices.last().copied();
    while let Some(i) = cur {
        chosen.push(pairs[i]);
        cur = parents[i];
    }
    chosen.reverse();

    let mut points = Vec::with_capacity(chosen.len() + 2);
    points.push((0usize, 0usize));
    for (t, s) in chosen {
        if t > 0 && t < frames - 1 {
            points.push((t, s));
        }
    }
    points.push((frames - 1, states - 1));

    let max_start = (states - width) as isize;
    let half_w = (width / 2) as isize;
    let mut starts = vec![0isize; frames];
    let mut seg = 0usize;
    for (t, slot) in starts.iter_mut().enumerate() {
        while seg + 1 < points.len() && t > points[seg + 1].0 {
            seg += 1;
        }
        let (t0, s0) = points[seg];
        let (t1, s1) = points[seg + 1];
        let center = if t1 == t0 {
            s0 as f64
        } else {
            s0 as f64 + (s1 as f64 - s0 as f64) * ((t - t0) as f64 / (t1 - t0) as f64)
        };
        let c_round = center.round_ties_even() as isize;
        *slot = (c_round - half_w).clamp(0, max_start);
    }

    // Forward cumulative-min clamp so consecutive starts increase by at most 2.
    let mut run_min = isize::MAX;
    for (t, s) in starts.iter_mut().enumerate() {
        let shifted = *s - 2 * t as isize;
        run_min = run_min.min(shifted);
        *s = run_min + 2 * t as isize;
    }

    // Reachability clamp so final state remains within the band.
    let last_t = (frames - 1) as isize;
    starts
        .into_iter()
        .enumerate()
        .map(|(t, s)| {
            let floor = max_start - 2 * (last_t - t as isize);
            s.max(floor).max(0) as usize
        })
        .collect()
}

/// CTC Viterbi alignment path in compact columns (`blank = 0`) with byte backpointers.
///
/// Short sequences (`< 1000` active frames) run exact Viterbi; long sequences
/// use [`band_starts`] anchor-guided banded search.
pub fn ctc_path(
    log_probs: &[f32],
    num_cols: usize,
    target: &[usize],
    probabilities: &[f32],
) -> Result<(Vec<usize>, Vec<usize>)> {
    if num_cols == 0 {
        bail!("CTC log_probs must have at least one column");
    }
    let total_frames = probabilities.len();
    assert_eq!(log_probs.len(), total_frames * num_cols);

    let frames: Vec<usize> = probabilities
        .iter()
        .enumerate()
        .filter_map(|(t, &p)| (p >= 0.01).then_some(t))
        .collect();
    let repeats = target.windows(2).filter(|w| w[0] == w[1]).count();
    if frames.len() < target.len() + repeats {
        bail!("Transcript cannot be CTC-aligned to the available speech frames");
    }
    if target.is_empty() {
        return Ok((frames.clone(), vec![0; frames.len()]));
    }

    let states = 2 * target.len() + 1;
    let mut labels = vec![0usize; states];
    for (i, &tok) in target.iter().enumerate() {
        labels[2 * i + 1] = tok;
    }
    let width = if frames.len() < 1000 {
        states
    } else {
        states.min(2 * ((0.1 * states as f64 + 100.0).ceil() as usize) + 1)
    };

    let greedy: Vec<usize> = frames
        .iter()
        .map(|&f| {
            let row = &log_probs[f * num_cols..(f + 1) * num_cols];
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx)
                .unwrap_or(0)
        })
        .collect();
    let starts = band_starts(&greedy, target, states, width);

    let prior: Vec<f32> = probabilities.iter().map(|&p| p.max(1e-6).ln()).collect();
    let mut previous = vec![f32::NEG_INFINITY; width];
    let f0 = frames[0];
    previous[0] = log_probs[f0 * num_cols + labels[0]];
    if width > 1 {
        previous[1] = log_probs[f0 * num_cols + labels[1]] + prior[f0];
    }

    let mut pointers = vec![0u8; frames.len() * width];
    let mut next_scores = vec![f32::NEG_INFINITY; width];
    let can_skip: Vec<bool> = (0..states)
        .map(|s| s >= 2 && labels[s] != 0 && labels[s] != labels[s - 2])
        .collect();

    for t in 1..frames.len() {
        let start = starts[t];
        let prev_start = starts[t - 1];
        let delta = start as isize - prev_start as isize;
        let frame = frames[t];
        let lp_row = &log_probs[frame * num_cols..(frame + 1) * num_cols];
        let p_log = prior[frame];
        let ptr_row = &mut pointers[t * width..(t + 1) * width];

        for j in 0..width {
            let s = start + j;
            let base = j as isize + delta;
            let mut best = if base >= 0 && (base as usize) < width {
                previous[base as usize]
            } else {
                f32::NEG_INFINITY
            };
            let mut ptr = 0u8;

            let one_idx = base - 1;
            if one_idx >= 0 && (one_idx as usize) < width {
                let v = previous[one_idx as usize];
                if v > best {
                    best = v;
                    ptr = 1;
                }
            }
            if can_skip[s] {
                let two_idx = base - 2;
                if two_idx >= 0 && (two_idx as usize) < width {
                    let v = previous[two_idx as usize];
                    if v > best {
                        best = v;
                        ptr = 2;
                    }
                }
            }

            let col = labels[s];
            next_scores[j] = best + lp_row[col] + if col != 0 { p_log } else { 0.0 };
            ptr_row[j] = ptr;
        }
        std::mem::swap(&mut previous, &mut next_scores);
    }

    let last_start = starts[frames.len() - 1];
    let s1 = states - 1;
    let s2 = states - 2;
    let score1 = if s1 >= last_start && s1 < last_start + width {
        previous[s1 - last_start]
    } else {
        f32::NEG_INFINITY
    };
    let score2 = if s2 >= last_start && s2 < last_start + width {
        previous[s2 - last_start]
    } else {
        f32::NEG_INFINITY
    };
    let (mut state, best_end) = if score2 > score1 {
        (s2, score2)
    } else {
        (s1, score1)
    };
    if !best_end.is_finite() {
        bail!("No finite CTC alignment path for the transcript");
    }

    let mut path = vec![0usize; frames.len()];
    for t in (0..frames.len()).rev() {
        path[t] = state;
        if t > 0 {
            let step = pointers[t * width + (state - starts[t])] as usize;
            state -= step;
        }
    }

    Ok((frames, path))
}

/// Exact Kuhn-Munkres (Hungarian) algorithm for minimum-cost assignment on any
/// rectangular `rows x cols` cost matrix (row-major).
///
/// Returns `min(rows, cols)` `(row, col)` pairs minimizing total cost.
pub fn hungarian_min_cost(cost: &[f64], rows: usize, cols: usize) -> Vec<(usize, usize)> {
    assert_eq!(cost.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return Vec::new();
    }

    // Standard algorithm assumes n_rows <= n_cols; transpose otherwise.
    let transposed = rows > cols;
    let (n, m) = if transposed { (cols, rows) } else { (rows, cols) };
    let get = |r: usize, c: usize| -> f64 {
        if transposed {
            cost[c * cols + r]
        } else {
            cost[r * cols + c]
        }
    };

    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=m {
                if !used[j] {
                    let cur = get(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut pairs = Vec::with_capacity(n);
    for (j, &row_1) in p.iter().enumerate().skip(1) {
        if row_1 > 0 {
            let r = row_1 - 1;
            let c = j - 1;
            pairs.push(if transposed { (c, r) } else { (r, c) });
        }
    }
    pairs.sort_unstable();
    pairs
}

/// Match transcript speaker tags to diarization speaker channels via TF-IDF
/// cosine similarity minus length penalty, solved with [`hungarian_min_cost`].
pub fn speaker_mapping(
    log_probs: &[f32],
    num_frames: usize,
    num_cols: usize,
    streams: &[(Option<usize>, Vec<(String, Vec<usize>)>)],
    probabilities: &[f32],
    num_speakers: usize,
) -> HashMap<Option<usize>, Option<usize>> {
    assert_eq!(log_probs.len(), num_frames * num_cols);
    assert_eq!(probabilities.len(), num_frames * num_speakers);

    let mut greedy = vec![0usize; num_frames];
    let mut onsets = vec![false; num_frames];
    for t in 0..num_frames {
        let row = &log_probs[t * num_cols..(t + 1) * num_cols];
        let g = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        greedy[t] = g;
        onsets[t] = g != 0 && (t == 0 || g != greedy[t - 1]);
    }

    let n_streams = streams.len();
    let mut counts = vec![0.0f64; n_streams * num_cols];
    let mut count_sums = vec![0.0f64; n_streams];
    for (r, (_, words)) in streams.iter().enumerate() {
        for (_, ids) in words {
            for &id in ids {
                counts[r * num_cols + id] += 1.0;
                count_sums[r] += 1.0;
            }
        }
    }

    let mut spoken = vec![0.0f64; num_speakers * num_cols];
    let mut spoken_sums = vec![0.0f64; num_speakers];
    for s in 0..num_speakers {
        for t in 0..num_frames {
            if onsets[t] && probabilities[t * num_speakers + s] >= 0.5 {
                let c = greedy[t];
                spoken[s * num_cols + c] += 1.0;
                spoken_sums[s] += 1.0;
            }
        }
    }

    let mut idf = vec![0.0f64; num_cols];
    for c in 0..num_cols {
        let df = (0..num_speakers)
            .filter(|&s| spoken[s * num_cols + c] > 0.0)
            .count();
        idf[c] = (num_speakers as f64 / (1.0 + df as f64)).ln_1p();
    }

    let mut a = vec![0.0f64; n_streams * num_cols];
    let mut a_norm = vec![0.0f64; n_streams];
    for r in 0..n_streams {
        let mut sq = 0.0f64;
        for c in 0..num_cols {
            let v = (counts[r * num_cols + c] * idf[c]).sqrt();
            a[r * num_cols + c] = v;
            sq += v * v;
        }
        a_norm[r] = sq.sqrt();
    }

    let mut b = vec![0.0f64; num_speakers * num_cols];
    let mut b_norm = vec![0.0f64; num_speakers];
    for s in 0..num_speakers {
        let mut sq = 0.0f64;
        for c in 0..num_cols {
            let v = (spoken[s * num_cols + c] * idf[c]).sqrt();
            b[s * num_cols + c] = v;
            sq += v * v;
        }
        b_norm[s] = sq.sqrt();
    }

    let mut neg_sim = vec![0.0f64; n_streams * num_speakers];
    for r in 0..n_streams {
        for s in 0..num_speakers {
            let mut dot = 0.0f64;
            for c in 0..num_cols {
                dot += a[r * num_cols + c] * b[s * num_cols + c];
            }
            let denom = (a_norm[r] * b_norm[s]).max(1e-8);
            let len_penalty = 0.1 * ((count_sums[r] + 1.0) / (spoken_sums[s] + 1.0)).ln().abs();
            let sim = dot / denom - len_penalty;
            neg_sim[r * num_speakers + s] = -sim;
        }
    }

    let mut mapping: HashMap<Option<usize>, Option<usize>> =
        streams.iter().map(|(tag, _)| (*tag, None)).collect();
    for (row, col) in hungarian_min_cost(&neg_sim, n_streams, num_speakers) {
        mapping.insert(streams[row].0, Some(col));
    }
    mapping
}

/// Prepare remapped compact speaker streams and the CTC vocabulary column list
/// `[blank_id, sorted unique token IDs]` so the GPU CTC head only projects the
/// transcript's active columns onto the host.
pub fn prepare_alignment_streams(
    text: &str,
    tokenizer: &dyn AlignmentTokenizer,
    blank_id: u32,
    language: Option<&str>,
    special_tokens: &[&str],
) -> Result<(Vec<(Option<usize>, Vec<(String, Vec<usize>)>)>, Vec<u32>)> {
    let mut cleaned = text.to_string();
    for &token in special_tokens {
        if !token.is_empty() && !is_kept_tag(token) {
            cleaned = cleaned.replace(token, " ");
        }
    }
    let raw_streams = tokenize_transcript(tokenizer, &cleaned, blank_id, language)?;
    if raw_streams.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut unique_ids = BTreeSet::new();
    for (_, words) in &raw_streams {
        for (_, ids) in words {
            for &id in ids {
                unique_ids.insert(id);
            }
        }
    }
    let mut columns = Vec::with_capacity(1 + unique_ids.len());
    columns.push(blank_id);
    columns.extend(unique_ids);

    let remap: HashMap<u32, usize> = columns
        .iter()
        .enumerate()
        .map(|(col, &tok)| (tok, col))
        .collect();
    let remapped = raw_streams
        .into_iter()
        .map(|(tag, words)| {
            let mapped_words = words
                .into_iter()
                .map(|(w, ids)| {
                    let mapped_ids = ids.into_iter().map(|id| remap[&id]).collect();
                    (w, mapped_ids)
                })
                .collect();
            (tag, mapped_words)
        })
        .collect();

    Ok((remapped, columns))
}

/// Align transcript words to compact CTC log-probabilities and diarization
/// speaker probabilities, matching `timestamps.py:align_words`.
#[allow(clippy::too_many_arguments)]
pub fn align_words(
    text: &str,
    tokenizer: &dyn AlignmentTokenizer,
    blank_id: u32,
    speaker_probabilities: &[f32],
    num_speaker_frames: usize,
    num_speakers: usize,
    duration: f64,
    subsampling_factor: usize,
    ctc_upsampling_factor: usize,
    language: Option<&str>,
    special_tokens: &[&str],
    speaker_frame_seconds: Option<f64>,
    compute_compact_log_probs: impl FnOnce(&[u32]) -> Result<(Vec<f32>, usize)>,
) -> Result<Vec<AlignedWord>> {
    let (streams, columns) =
        prepare_alignment_streams(text, tokenizer, blank_id, language, special_tokens)?;
    if streams.is_empty() {
        return Ok(Vec::new());
    }
    let (log_probs, num_frames) = compute_compact_log_probs(&columns)?;
    align_remapped_streams(
        &streams,
        &log_probs,
        num_frames,
        columns.len(),
        speaker_probabilities,
        num_speaker_frames,
        num_speakers,
        duration,
        subsampling_factor,
        ctc_upsampling_factor,
        speaker_frame_seconds,
    )
}

#[allow(clippy::too_many_arguments)]
fn align_remapped_streams(
    streams: &[(Option<usize>, Vec<(String, Vec<usize>)>)],
    log_probs: &[f32],
    num_frames: usize,
    num_cols: usize,
    speaker_probabilities: &[f32],
    num_speaker_frames: usize,
    num_speakers: usize,
    duration: f64,
    subsampling_factor: usize,
    ctc_upsampling_factor: usize,
    speaker_frame_seconds: Option<f64>,
) -> Result<Vec<AlignedWord>> {
    if num_frames == 0 || num_speaker_frames == 0 || num_speakers == 0 {
        bail!("Cannot align words with empty CTC or diarization frames");
    }
    let factor = subsampling_factor.max(1);
    if !num_speaker_frames.is_multiple_of(factor) {
        bail!(
            "speaker_probabilities frame count ({num_speaker_frames}) must be divisible by subsampling_factor ({factor})"
        );
    }
    assert_eq!(log_probs.len(), num_frames * num_cols);
    assert_eq!(speaker_probabilities.len(), num_speaker_frames * num_speakers);

    let step = duration / num_frames as f64;
    let pooled_len = num_speaker_frames / factor;
    let mut pooled = vec![0.0f32; pooled_len * num_speakers];
    let inv_factor = 1.0f32 / factor as f32;
    for p in 0..pooled_len {
        for s in 0..num_speakers {
            let mut sum = 0.0f32;
            for j in 0..factor {
                sum += speaker_probabilities[(p * factor + j) * num_speakers + s];
            }
            pooled[p * num_speakers + s] = sum * inv_factor;
        }
    }

    // Linearly interpolate pooled speaker probabilities to CTC frame resolution.
    let mut probabilities = vec![0.0f32; num_frames * num_speakers];
    for t in 0..num_frames {
        let pos = if num_frames <= 1 || pooled_len <= 1 {
            0.0
        } else {
            (t as f64) * ((pooled_len - 1) as f64) / ((num_frames - 1) as f64)
        };
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(pooled_len - 1);
        let frac = (pos - lo as f64) as f32;
        for s in 0..num_speakers {
            let a = pooled[lo * num_speakers + s];
            let b = pooled[hi * num_speakers + s];
            probabilities[t * num_speakers + s] = a + (b - a) * frac;
        }
    }

    let mapping = speaker_mapping(
        log_probs,
        num_frames,
        num_cols,
        streams,
        &probabilities,
        num_speakers,
    );

    let native_step = speaker_frame_seconds.unwrap_or(duration / num_speaker_frames as f64);
    let valid_frames = num_speaker_frames.min(((duration / native_step) as usize).max(1));
    let limit = 12.0 * (ctc_upsampling_factor.max(1) as f64) * step.min(0.08);
    let mut result = Vec::new();

    for (tag, words) in streams {
        let speaker = mapping
            .get(tag)
            .copied()
            .flatten()
            .with_context(|| format!("No diarization speaker matched transcript speaker {tag:?}"))?;
        let activity: Vec<f32> = (0..num_frames)
            .map(|t| probabilities[t * num_speakers + speaker])
            .collect();
        let target: Vec<usize> = words
            .iter()
            .flat_map(|(_, ids)| ids.iter().copied())
            .collect();
        let (frames, path) = ctc_path(log_probs, num_cols, &target, &activity)?;

        let mut timestamps = Vec::with_capacity(words.len());
        let mut index = 0usize;
        for (word, ids) in words {
            let first_state = 2 * index + 1;
            let first = path.partition_point(|&s| s < first_state);
            index += ids.len();
            let last_state = 2 * index - 1;
            let last = path.partition_point(|&s| s <= last_state).saturating_sub(1);
            let start = frames[first] as f64 * step;
            let end = ((frames[last] + 1) as f64 * step)
                .min(start + 1.0)
                .min(duration);
            timestamps.push(AlignedWord {
                text: word.clone(),
                start,
                end,
                speaker: *tag,
            });
        }

        // Build diarization activity segments for bounded boundary snapping.
        let mut segments: Vec<(f64, f64)> = Vec::new();
        let mut in_seg = false;
        let mut seg_start = 0.0f64;
        for f in 0..valid_frames {
            let active = speaker_probabilities[f * num_speakers + speaker] > 0.5;
            if active && !in_seg {
                seg_start = f as f64 * native_step;
                in_seg = true;
            } else if !active && in_seg {
                segments.push((seg_start, (f as f64 * native_step).min(duration)));
                in_seg = false;
            }
        }
        if in_seg {
            segments.push((seg_start, (valid_frames as f64 * native_step).min(duration)));
        }

        let segment_ids: Vec<Option<usize>> = timestamps
            .iter()
            .map(|w| {
                let idx = segments.partition_point(|s| s.0 <= w.start);
                if idx > 0 && w.start < segments[idx - 1].1 {
                    Some(idx - 1)
                } else {
                    None
                }
            })
            .collect();

        for i in 0..timestamps.len() {
            if let Some(seg) = segment_ids[i]
                && (i == 0 || segment_ids[i - 1] != Some(seg))
            {
                let gap = timestamps[i].start - segments[seg].0;
                if gap > 0.0 && gap <= limit {
                    timestamps[i].start = segments[seg].0;
                }
            }
        }
        for i in 0..timestamps.len() {
            let raw_end = if let Some(seg) = segment_ids[i]
                && (i + 1 == timestamps.len() || segment_ids[i + 1] != Some(seg))
            {
                segments[seg].1
            } else if i + 1 < timestamps.len() {
                timestamps[i + 1].start
            } else {
                timestamps[i].end
            };
            let w_start = timestamps[i].start;
            timestamps[i].end = raw_end.min(w_start + limit).min(duration).max(w_start);
        }

        result.extend(timestamps);
    }

    result.sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| a.end.total_cmp(&b.end)));
    Ok(result)
}

// ---------------------------------------------------------------------------
// Prompt resolution & speaker turn formatting
// ---------------------------------------------------------------------------

pub const ASR_PROMPT: &str = "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write numbers in their standard written form.";

pub const SPEAKER_PROMPT: &str = "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription.";

pub const RICH_PROMPT: &str = "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> and acoustic event tags on the transcription.";

/// Resolve a Nemotron-3.5-Transcribe user prompt containing `audio_tag` once.
pub fn resolve_prompt(
    task: &str,
    prompt: Option<&str>,
    language: Option<&str>,
    hotwords: Option<&[&str]>,
    audio_tag: &str,
) -> Result<String> {
    let mut text = if let Some(custom) = prompt.map(str::trim).filter(|s| !s.is_empty()) {
        custom.to_string()
    } else {
        match task.trim().to_ascii_lowercase().as_str() {
            "asr" | "transcribe" => ASR_PROMPT.to_string(),
            "saa" | "speaker" | "diarize" => SPEAKER_PROMPT.to_string(),
            "rich" => RICH_PROMPT.to_string(),
            "ast" | "translate" => {
                let target = language
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("English");
                format!(
                    "Translate this audio into {target} with punctuation and capitalization."
                )
            }
            other => bail!("Unsupported Nemotron Transcribe task: {other:?}"),
        }
    };

    if prompt.is_none()
        && !matches!(task.trim().to_ascii_lowercase().as_str(), "ast" | "translate")
        && let Some(lang) = language.map(str::trim).filter(|s| !s.is_empty())
    {
        text.push_str(&format!(" The spoken language is {lang}."));
    }

    if let Some(words) = hotwords {
        let filtered: Vec<&str> = words.iter().copied().map(str::trim).filter(|w| !w.is_empty()).collect();
        if !filtered.is_empty() {
            text.push_str(&format!(" Context vocabulary: {}.", filtered.join(", ")));
        }
    }

    let occurrences = text.matches(audio_tag).count();
    if occurrences == 0 {
        text.push('\n');
        text.push_str(audio_tag);
    } else if occurrences > 1 {
        bail!("Prompt must contain audio locator tag {audio_tag:?} at most once (found {occurrences})");
    }

    Ok(text)
}

/// Split a raw transcript into speaker-attributed text segments (used when
/// word-level CTC timestamps are not requested).
pub fn speaker_segments(text: &str) -> Vec<SpeakerSegment> {
    split_speaker_tags(text, true)
        .into_iter()
        .filter_map(|(speaker, part)| {
            let trimmed = part.trim();
            (!trimmed.is_empty()).then(|| SpeakerSegment {
                text: trimmed.to_string(),
                speaker,
            })
        })
        .collect()
}

/// Group Nemotron word timestamps into the transcript's speaker turns,
/// matching `_nemotron_turns` and `_speaker_turns` in `omlx/engine/stt.py`.
///
/// Returns `(plain_text_without_speaker_tags, turns)`.
pub fn group_nemotron_turns(text: &str, words: &[AlignedWord]) -> Result<(String, Vec<SpeakerTurn>)> {
    let normalized = normalize_nfc_minimal(text);
    let parts = split_speaker_tags(&normalized, true);

    let mut pending: HashMap<Option<usize>, Vec<&AlignedWord>> = HashMap::new();
    for word in words {
        pending.entry(word.speaker).or_default().push(word);
    }
    let mut used: HashMap<Option<usize>, usize> =
        pending.keys().map(|&k| (k, 0usize)).collect();

    let mut turns = Vec::new();
    for (tag, turn_text) in parts {
        let Some(queue) = pending.get(&tag) else {
            continue;
        };
        let mut pos = 0usize;
        let mut taken: Vec<&AlignedWord> = Vec::new();
        let u = used.entry(tag).or_insert(0);
        while *u < queue.len() {
            let word = queue[*u];
            let Some(rel) = turn_text[pos..].find(&word.text) else {
                break;
            };
            pos += rel + word.text.len();
            *u += 1;
            taken.push(word);
        }
        if let Some(speaker) = tag
            && !taken.is_empty()
        {
            let start = taken
                .iter()
                .map(|w| w.start)
                .fold(f64::INFINITY, f64::min);
            let end = taken
                .iter()
                .map(|w| w.end)
                .fold(f64::NEG_INFINITY, f64::max);
            turns.push(SpeakerTurn {
                speaker,
                start,
                end,
                text: turn_text.trim().to_string(),
            });
        }
    }

    if pending
        .iter()
        .any(|(tag, queue)| used.get(tag).copied().unwrap_or(0) < queue.len())
    {
        bail!("Nemotron word timestamps do not match the transcript");
    }

    let plain = strip_speaker_tags(text).trim().to_string();
    Ok((plain, turns))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(out: &mut Vec<u8>, mut val: u64) {
        loop {
            let mut b = (val & 0x7F) as u8;
            val >>= 7;
            if val != 0 {
                b |= 0x80;
            }
            out.push(b);
            if val == 0 {
                break;
            }
        }
    }

    fn build_model_proto(pieces: &[(&str, f32, u64)]) -> Vec<u8> {
        let mut proto = Vec::new();
        for &(piece, score, ptype) in pieces {
            let mut entry = Vec::new();
            // field 1: piece (string)
            push_varint(&mut entry, (1 << 3) | 2);
            push_varint(&mut entry, piece.len() as u64);
            entry.extend_from_slice(piece.as_bytes());
            // field 2: score (float32 LE)
            push_varint(&mut entry, (2 << 3) | 5);
            entry.extend_from_slice(&score.to_le_bytes());
            // field 3: type (varint)
            push_varint(&mut entry, (3 << 3) | 0);
            push_varint(&mut entry, ptype);

            push_varint(&mut proto, (1 << 3) | 2);
            push_varint(&mut proto, entry.len() as u64);
            proto.extend_from_slice(&entry);
        }
        proto
    }

    #[test]
    fn sentencepiece_proto_and_unigram_viterbi() {
        let proto = build_model_proto(&[
            ("<unk>", 0.0, 2),
            ("▁", -3.0, 1),
            ("▁hello", -1.0, 1),
            ("▁he", -2.5, 1),
            ("llo", -2.5, 1),
            ("▁world", -1.2, 1),
            ("<0x21>", -5.0, 6), // '!'
        ]);
        let tok = SentencePieceTokenizer::from_model_proto(&proto).unwrap();
        assert_eq!(tok.unk_id(), 0);
        assert_eq!(tok.vocab_size(), 7);
        assert_eq!(tok.piece_to_id("▁hello"), 2);
        // Should pick ▁hello (-1.0) over ▁he + llo (-5.0).
        assert_eq!(tok.encode("hello world"), vec![2, 5]);
        // Byte fallback for '!'.
        assert_eq!(tok.encode("hello!"), vec![2, 6]);
        // Extra whitespace collapses with single dummy prefix.
        assert_eq!(tok.encode("  hello   world "), vec![2, 5]);
    }

    #[test]
    fn ctc_path_and_full_word_alignment() {
        let proto = build_model_proto(&[
            ("<unk>", 0.0, 2),
            ("▁", -3.0, 1),
            ("▁hi", -1.0, 1),
            ("▁there", -1.0, 1),
            ("▁ok", -1.0, 1),
        ]);
        let tok = SentencePieceTokenizer::from_model_proto(&proto).unwrap();
        let blank_id = 5u32;

        // 10 frames, columns = [blank(0), ▁hi(1), ▁there(2), ▁ok(3)].
        let num_frames = 10usize;
        let num_cols = 4usize;
        let mut log_probs = vec![-10.0f32; num_frames * num_cols];
        for t in 0..num_frames {
            let best = match t {
                1 => 1, // ▁hi (speaker 0)
                3 => 2, // ▁there (speaker 0)
                7 => 3, // ▁ok (speaker 1)
                _ => 0,
            };
            log_probs[t * num_cols + best] = -0.05;
        }

        // Speaker 0 active on frames 0..5, speaker 1 active on frames 6..10.
        let mut spk_probs = vec![0.0f32; num_frames * 2];
        for t in 0..5 {
            spk_probs[t * 2] = 0.95;
        }
        for t in 6..10 {
            spk_probs[t * 2 + 1] = 0.95;
        }

        let transcript = "<spk:0> hi there <spk:1> ok";
        let words = align_words(
            transcript,
            &tok,
            blank_id,
            &spk_probs,
            num_frames,
            2,
            1.0,
            1,
            1,
            Some("en"),
            &[],
            Some(0.1),
            |cols| {
                assert_eq!(cols, &[5, 2, 3, 4]);
                Ok((log_probs.clone(), num_frames))
            },
        )
        .unwrap();

        assert_eq!(words.len(), 3);
        assert_eq!(words[0].text, "hi");
        assert_eq!(words[0].speaker, Some(0));
        assert_eq!(words[1].text, "there");
        assert_eq!(words[1].speaker, Some(0));
        assert_eq!(words[2].text, "ok");
        assert_eq!(words[2].speaker, Some(1));
        assert!(words[0].start < words[1].start);
        assert!(words[1].end <= words[2].start + 1e-6);

        let (plain, turns) = group_nemotron_turns(transcript, &words).unwrap();
        assert_eq!(plain, "hi there ok");
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].speaker, 0);
        assert_eq!(turns[0].text, "hi there");
        assert_eq!(turns[1].speaker, 1);
        assert_eq!(turns[1].text, "ok");
    }

    #[test]
    fn hungarian_square_and_asymmetric() {
        // 3x3 classic matrix (optimal cost = 1 + 2 + 3 = 6 or 1+3+3? check: (0,1)=1,(1,0)=2,(2,2)=2 => 5).
        let sq = vec![
            4.0, 1.0, 3.0,
            2.0, 0.0, 5.0,
            3.0, 2.0, 2.0,
        ];
        let assign_sq = hungarian_min_cost(&sq, 3, 3);
        let cost_sq: f64 = assign_sq.iter().map(|&(r, c)| sq[r * 3 + c]).sum();
        assert_eq!(assign_sq.len(), 3);
        assert!((cost_sq - 5.0).abs() < 1e-12);

        // 2x4 wide matrix: (0,2)=1, (1,0)=2 => 3.
        let wide = vec![
            9.0, 5.0, 1.0, 8.0,
            2.0, 7.0, 6.0, 4.0,
        ];
        let assign_w = hungarian_min_cost(&wide, 2, 4);
        let cost_w: f64 = assign_w.iter().map(|&(r, c)| wide[r * 4 + c]).sum();
        assert_eq!(assign_w, vec![(0, 2), (1, 0)]);
        assert!((cost_w - 3.0).abs() < 1e-12);

        // 4x2 tall matrix (transpose of wide).
        let tall = vec![
            9.0, 2.0,
            5.0, 7.0,
            1.0, 6.0,
            8.0, 4.0,
        ];
        let assign_t = hungarian_min_cost(&tall, 4, 2);
        let cost_t: f64 = assign_t.iter().map(|&(r, c)| tall[r * 2 + c]).sum();
        assert_eq!(assign_t, vec![(0, 1), (2, 0)]);
        assert!((cost_t - 3.0).abs() < 1e-12);
    }

    #[test]
    fn resolve_prompt_and_speaker_segments_and_mismatch_error() {
        let p_asr = resolve_prompt("asr", None, Some("English"), Some(&["CUDA", "NeMo"]), "<|audio|>").unwrap();
        assert!(p_asr.contains("English"));
        assert!(p_asr.contains("CUDA, NeMo"));
        assert_eq!(p_asr.matches("<|audio|>").count(), 1);

        let p_saa = resolve_prompt("saa", None, None, None, "<|audio|>").unwrap();
        assert!(p_saa.contains("<spk:0>"));
        assert_eq!(p_saa.matches("<|audio|>").count(), 1);

        let p_rich = resolve_prompt("rich", None, None, None, "<|audio|>").unwrap();
        assert_eq!(p_rich.matches("<|audio|>").count(), 1);

        let p_custom = resolve_prompt("asr", Some("Summarize <|audio|> concisely."), None, None, "<|audio|>").unwrap();
        assert_eq!(p_custom, "Summarize <|audio|> concisely.");
        assert!(resolve_prompt("asr", Some("<|audio|> <|audio|>"), None, None, "<|audio|>").is_err());

        let segs = speaker_segments("<spk:0> Hello there <spk:1> General Kenobi");
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].speaker, Some(0));
        assert_eq!(segs[0].text, "Hello there");
        assert_eq!(segs[1].speaker, Some(1));
        assert_eq!(segs[1].text, "General Kenobi");

        // Unmatched word must fail cleanly.
        let bad_words = vec![AlignedWord {
            text: "missing".to_string(),
            start: 0.0,
            end: 0.2,
            speaker: Some(0),
        }];
        assert!(group_nemotron_turns("<spk:0> present", &bad_words).is_err());
    }
}
