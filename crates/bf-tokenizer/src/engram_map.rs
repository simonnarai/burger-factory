//! Exact DeepSeek V4.1 Engram compressed token map builder matching `engram.py`.
//!
//! Normalizes every token in the tokenizer vocabulary through:
//! `NFKC -> NFD -> strip combining marks -> lowercase -> collapse [ \t\r\n]+ -> preserve exact " " else trim -> fallback to raw`.
//! Single-token decodes containing `\u{FFFD}` (e.g., partial UTF-8 byte tokens)
//! fall back to the raw vocabulary token string (`id_to_token`) so distinct byte
//! tokens do not collide.

use crate::{BfTokenizer, Result};
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// Normalize decoded token text for DeepSeek V4.1 Engram vocabulary compression.
///
/// Exact pipeline matching `engram.py`:
/// 1. Unicode NFKC normalization.
/// 2. Unicode NFD decomposition.
/// 3. Strip Unicode combining marks (`is_combining_mark`).
/// 4. Unicode lowercase.
/// 5. Collapse runs of `[ \t\r\n]+` to a single ASCII space `" "`.
/// 6. Preserve exact `" "` (sentinel rule); otherwise `.trim()`.
/// 7. If the result is empty, fall back to the raw input `text`.
pub fn normalize_engram_text(text: &str) -> String {
    let nfkc: String = text.nfkc().collect();
    let stripped: String = nfkc.nfd().filter(|&c| !is_combining_mark(c)).collect();
    let lowered = stripped.to_lowercase();

    let mut collapsed = String::with_capacity(lowered.len());
    let mut in_ascii_ws = false;
    for c in lowered.chars() {
        if matches!(c, ' ' | '\t' | '\r' | '\n') {
            if !in_ascii_ws {
                collapsed.push(' ');
                in_ascii_ws = true;
            }
        } else {
            collapsed.push(c);
            in_ascii_ws = false;
        }
    }

    let trimmed = if collapsed == " " {
        collapsed.as_str()
    } else {
        collapsed.trim()
    };

    if trimmed.is_empty() {
        text.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Build the DeepSeek V4.1 Engram compressed token lookup table.
///
/// Iterates `0..tok.vocab_size()`, decodes each single token with
/// `skip_special_tokens = false`, and maps it to a canonical key:
/// - If the decoded string contains `'\u{FFFD}'`, uses `tok.id_to_token(id)`.
/// - Otherwise uses [`normalize_engram_text`].
///
/// Sequential `i64` IDs (`0, 1, ...`) are assigned in first-seen order.
/// Returns `(lookup_table, compressed_vocab_size)`.
pub fn build_engram_token_map(tok: &BfTokenizer) -> Result<(Vec<i64>, usize)> {
    let vocab_size = tok.vocab_size();
    let mut key_to_id: HashMap<String, i64> = HashMap::with_capacity(vocab_size);
    let mut lookup: Vec<i64> = Vec::with_capacity(vocab_size);

    for raw_idx in 0..vocab_size {
        let id = raw_idx as u32;
        let decoded = tok.decode(&[id], false)?;
        let key = if decoded.contains('\u{FFFD}') {
            tok.id_to_token(id).unwrap_or(decoded)
        } else {
            normalize_engram_text(&decoded)
        };
        let next_id = key_to_id.len() as i64;
        let compressed_id = *key_to_id.entry(key).or_insert(next_id);
        lookup.push(compressed_id);
    }

    let compressed_vocab_size = key_to_id.len();
    Ok((lookup, compressed_vocab_size))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::tests::{build_synthetic_bytelevel_tokenizer_json, bytes_to_bytelevel_str};

    #[test]
    fn normalize_handles_nfkc_accents_case_whitespace_sentinel_and_empty_fallback() {
        // NFKC: fullwidth ASCII and ligatures
        assert_eq!(normalize_engram_text("ＡＢＣ"), "abc");
        assert_eq!(normalize_engram_text("ﬁle"), "file");

        // NFD + strip combining marks + lowercase
        assert_eq!(normalize_engram_text("Café"), "cafe");
        assert_eq!(normalize_engram_text("CAFE\u{0301}"), "cafe");
        assert_eq!(normalize_engram_text("naïve"), "naive");

        // Whitespace collapsing and trimming
        assert_eq!(normalize_engram_text("  Hello\t\r\n  World  "), "hello world");
        assert_eq!(normalize_engram_text(" hello"), "hello");

        // Sentinel rule: pure [ \t\r\n]+ (or NFKC NBSP -> space) collapses to exact " " and is preserved
        assert_eq!(normalize_engram_text(" "), " ");
        assert_eq!(normalize_engram_text("   \t\n\r "), " ");
        assert_eq!(normalize_engram_text("\u{00A0}"), " ");

        // Empty fallback: empty string or combining-mark-only string falls back to raw input
        assert_eq!(normalize_engram_text(""), "");
        assert_eq!(normalize_engram_text("\u{0301}"), "\u{0301}");
    }

    #[test]
    fn build_engram_token_map_merges_equivalents_and_preserves_byte_tokens() {
        let tok_hello_lower = bytes_to_bytelevel_str(b"hello");
        let tok_hello_space = bytes_to_bytelevel_str(b" Hello");
        let tok_hello_upper = bytes_to_bytelevel_str(b"HELLO\n");
        let tok_cafe_accent = bytes_to_bytelevel_str("Café".as_bytes());
        let tok_cafe_plain = bytes_to_bytelevel_str(b"cafe");
        let tok_spaces = bytes_to_bytelevel_str(b"   \t");

        let bytes = build_synthetic_bytelevel_tokenizer_json(
            &[
                &tok_hello_lower,
                &tok_hello_space,
                &tok_hello_upper,
                &tok_cafe_accent,
                &tok_cafe_plain,
                &tok_spaces,
            ],
            &[],
            &[crate::BOS_TOKEN, crate::EOS_TOKEN, "<pad>"],
        );
        let tok = BfTokenizer::from_json_bytes(&bytes).unwrap();
        let (map, compressed_size) = build_engram_token_map(&tok).unwrap();

        assert_eq!(map.len(), tok.vocab_size());
        assert!(compressed_size < tok.vocab_size());
        // First token (id 0) gets compressed id 0.
        assert_eq!(map[0], 0);
        // All compressed IDs lie in 0..compressed_size.
        assert!(map.iter().all(|&v| v >= 0 && (v as usize) < compressed_size));

        // Equivalent normalized words collide to the exact same compressed ID.
        let id_h1 = tok.token_to_id(&tok_hello_lower).unwrap() as usize;
        let id_h2 = tok.token_to_id(&tok_hello_space).unwrap() as usize;
        let id_h3 = tok.token_to_id(&tok_hello_upper).unwrap() as usize;
        assert_eq!(map[id_h1], map[id_h2]);
        assert_eq!(map[id_h1], map[id_h3]);

        let id_c1 = tok.token_to_id(&tok_cafe_accent).unwrap() as usize;
        let id_c2 = tok.token_to_id(&tok_cafe_plain).unwrap() as usize;
        assert_eq!(map[id_c1], map[id_c2]);
        assert_ne!(map[id_h1], map[id_c1]);

        // Pure whitespace tokens collapse to the single-space sentinel.
        let id_single_space = tok.token_to_id(&bytes_to_bytelevel_str(b" ")).unwrap() as usize;
        let id_multi_space = tok.token_to_id(&tok_spaces).unwrap() as usize;
        assert_eq!(map[id_single_space], map[id_multi_space]);

        // Single partial-UTF-8 byte tokens decode to U+FFFD individually, so they MUST
        // use id_to_token(id) and stay distinct from each other!
        let id_e4 = tok.token_to_id(&bytes_to_bytelevel_str(&[0xE4])).unwrap() as usize;
        let id_b8 = tok.token_to_id(&bytes_to_bytelevel_str(&[0xB8])).unwrap() as usize;
        let id_ad = tok.token_to_id(&bytes_to_bytelevel_str(&[0xAD])).unwrap() as usize;
        assert_ne!(map[id_e4], map[id_b8]);
        assert_ne!(map[id_b8], map[id_ad]);
        assert_ne!(map[id_e4], map[id_ad]);
    }
}
