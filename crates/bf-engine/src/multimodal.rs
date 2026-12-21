//! Prompt preparation for DeepSeek-V4.1 multimodal (image + text) requests.
//!
//! This module wires together the tokenizer's image preprocessing, placeholder
//! expansion, engine-side image spans, and model `VisionImageInput` payloads.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use bf_cache::ImageSpan;
use bf_models::deepseek_v41::VisionImageInput;
use bf_tokenizer::vision::{
    PreparedImage, VisionPreprocessConfig, decode_and_prepare_image,
    expand_image_tokens,
};
use bf_tokenizer::BfTokenizer;

/// Default maximum number of cached preprocessed images in [`PreparedImageCache`].
pub const DEFAULT_PREPARED_IMAGE_CACHE_MAX_ENTRIES: usize = 64;
/// Default maximum cached patch+type payload size in bytes (`128 MiB`).
pub const DEFAULT_PREPARED_IMAGE_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Canonical hashable key covering every field of [`VisionPreprocessConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VisionPreprocessConfigKey {
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
    min_pixels: usize,
    max_wh_ratio_bits: Option<u64>,
    image_token_id: u32,
}

impl VisionPreprocessConfigKey {
    fn from_config(config: &VisionPreprocessConfig) -> Self {
        let max_wh_ratio_bits = config.max_wh_ratio.map(|ratio| {
            if ratio == 0.0 {
                0.0f64.to_bits()
            } else {
                ratio.to_bits()
            }
        });
        Self {
            patch_size: config.patch_size,
            downsample_ratio: config.downsample_ratio,
            max_n_token: config.max_n_token,
            min_pixels: config.min_pixels,
            max_wh_ratio_bits,
            image_token_id: config.image_token_id,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PreparedImageCacheKey {
    raw_sha256: [u8; 32],
    raw_len: usize,
    config: VisionPreprocessConfigKey,
}

impl PreparedImageCacheKey {
    fn new(raw: &[u8], config: &VisionPreprocessConfig) -> Self {
        Self {
            raw_sha256: sha256(raw),
            raw_len: raw.len(),
            config: VisionPreprocessConfigKey::from_config(config),
        }
    }
}

/// Runtime statistics for [`PreparedImageCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PreparedImageCacheStats {
    /// Current number of cached images.
    pub entries: usize,
    /// Current cached patch + type payload bytes.
    pub bytes: usize,
    /// Configured maximum entry count.
    pub max_entries: usize,
    /// Configured maximum byte budget.
    pub max_bytes: usize,
    /// Total cache hits.
    pub hits: u64,
    /// Total cache misses (raw image decoded & preprocessed on CPU).
    pub misses: u64,
    /// Total LRU evictions due to `max_entries` or `max_bytes`.
    pub evictions: u64,
}

#[derive(Debug, Clone)]
struct PreparedImageCacheEntry {
    image: Arc<PreparedImage>,
    bytes: usize,
    last_seq: u64,
}

/// Bounded LRU cache from `(sha256(raw_bytes), raw_len, VisionPreprocessConfig)`
/// to preprocessed [`PreparedImage`] payloads.
///
/// Eliminates redundant PNG/JPEG decode, Pillow-compatible bicubic resize,
/// patch extraction, and BF16 conversion across sequential multi-turn prompts
/// that re-send earlier conversation images.
#[derive(Debug)]
pub struct PreparedImageCache {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    access_seq: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    entries: HashMap<PreparedImageCacheKey, PreparedImageCacheEntry>,
    lru: VecDeque<(PreparedImageCacheKey, u64)>,
}

impl Default for PreparedImageCache {
    fn default() -> Self {
        Self::new(
            DEFAULT_PREPARED_IMAGE_CACHE_MAX_ENTRIES,
            DEFAULT_PREPARED_IMAGE_CACHE_MAX_BYTES,
        )
    }
}

impl PreparedImageCache {
    /// Create a bounded LRU cache holding at most `max_entries` images and at
    /// most `max_bytes` of cached patch/type payload bytes.
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            access_seq: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            entries: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    /// Number of cached images currently retained.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache currently holds no images.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Current cached patch + type payload bytes.
    pub fn bytes(&self) -> usize {
        self.total_bytes
    }

    /// Snapshot current occupancy and hit/miss/eviction counters.
    pub fn stats(&self) -> PreparedImageCacheStats {
        PreparedImageCacheStats {
            entries: self.entries.len(),
            bytes: self.total_bytes,
            max_entries: self.max_entries,
            max_bytes: self.max_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    /// Drop all cached images while retaining configured bounds and counters.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.total_bytes = 0;
    }

    /// Look up `(raw, config)` in the LRU cache, decoding and preprocessing
    /// on CPU only on a cache miss.
    pub fn get_or_prepare(
        &mut self,
        raw: &[u8],
        config: &VisionPreprocessConfig,
    ) -> Result<Arc<PreparedImage>> {
        let key = PreparedImageCacheKey::new(raw, config);
        if let Some(entry) = self.entries.get_mut(&key) {
            self.access_seq = self.access_seq.wrapping_add(1);
            entry.last_seq = self.access_seq;
            let image = Arc::clone(&entry.image);
            self.lru.push_back((key, self.access_seq));
            self.hits = self.hits.saturating_add(1);
            self.maybe_compact_lru();
            return Ok(image);
        }

        let decoded = decode_and_prepare_image(raw, config)?;
        let entry_bytes = prepared_image_payload_bytes(&decoded);
        let image = Arc::new(decoded);
        self.misses = self.misses.saturating_add(1);

        if self.max_entries > 0 && entry_bytes <= self.max_bytes {
            self.evict_for(entry_bytes);
            self.access_seq = self.access_seq.wrapping_add(1);
            let seq = self.access_seq;
            self.entries.insert(
                key,
                PreparedImageCacheEntry {
                    image: Arc::clone(&image),
                    bytes: entry_bytes,
                    last_seq: seq,
                },
            );
            self.lru.push_back((key, seq));
            self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
            self.maybe_compact_lru();
        }
        Ok(image)
    }

    fn evict_for(&mut self, incoming_bytes: usize) {
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(incoming_bytes) > self.max_bytes
        {
            let Some((old_key, seq)) = self.lru.pop_front() else {
                break;
            };
            let is_live = self
                .entries
                .get(&old_key)
                .is_some_and(|entry| entry.last_seq == seq);
            if !is_live {
                continue;
            }
            if let Some(removed) = self.entries.remove(&old_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
                self.evictions = self.evictions.saturating_add(1);
            }
        }
    }

    fn maybe_compact_lru(&mut self) {
        if self.lru.len() <= self.entries.len().saturating_mul(4).saturating_add(64) {
            return;
        }
        let entries = &self.entries;
        self.lru.retain(|(key, seq)| {
            entries
                .get(key)
                .is_some_and(|entry| entry.last_seq == *seq)
        });
    }
}

fn prepared_image_payload_bytes(image: &PreparedImage) -> usize {
    image
        .patches_bf16
        .len()
        .saturating_mul(std::mem::size_of::<u16>())
        .saturating_add(image.types.len())
}

/// Zero-dependency FIPS 180-4 SHA-256 digest over `data`.
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];

    let compress = |state: &mut [u32; 8], block: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let off = i * 4;
            w[i] = u32::from_be_bytes([
                block[off],
                block[off + 1],
                block[off + 2],
                block[off + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(hh);
    };

    let chunks = data.chunks_exact(64);
    let rem = chunks.remainder();
    for chunk in chunks {
        let block: &[u8; 64] = chunk.try_into().expect("64-byte SHA-256 block");
        compress(&mut h, block);
    }

    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut h, &tail);
        tail = [0u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &tail);

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Prepared multimodal prompt: expanded token IDs plus per-image payloads and
/// their half-open token spans for prefix-cache keying.
#[derive(Debug, Clone)]
pub struct PreparedMultimodalPrompt {
    /// Prompt token IDs after expanding every image placeholder into the exact
    /// number of image tokens produced by the vision aligner.
    pub tokens: Vec<u32>,
    /// Per-image vision inputs in prompt order.
    pub images: Vec<VisionImageInput>,
    /// Half-open `[start, end)` image token spans in prompt order.
    pub image_spans: Vec<ImageSpan>,
}

/// Convert preprocessed images and their expanded token spans into model
/// [`VisionImageInput`] payloads.
pub fn vision_image_inputs(
    prepared: &[PreparedImage],
    spans: &[(usize, usize)],
) -> Result<Vec<VisionImageInput>> {
    if prepared.len() != spans.len() {
        bail!(
            "prepared image count {} does not match image span count {}",
            prepared.len(),
            spans.len()
        );
    }
    Ok(prepared
        .iter()
        .zip(spans.iter())
        .map(|(image, &(start, _len))| VisionImageInput {
            patches_bf16: image.patches_bf16.clone(),
            grid_h: image.grid_h,
            grid_w: image.grid_w,
            span_start: start,
            types: image.types.clone(),
            content_hash: image.content_hash,
        })
        .collect())
}

/// Derive prefix-cache [`ImageSpan`] entries from prepared images and their
/// expanded token spans.
pub fn image_spans_for_prepared(
    prepared: &[PreparedImage],
    spans: &[(usize, usize)],
) -> Result<Vec<ImageSpan>> {
    if prepared.len() != spans.len() {
        bail!(
            "prepared image count {} does not match image span count {}",
            prepared.len(),
            spans.len()
        );
    }
    Ok(prepared
        .iter()
        .zip(spans.iter())
        .map(|(image, &(start, len))| {
            ImageSpan::new(start, start.saturating_add(len), image.content_hash)
        })
        .collect())
}

/// Prepare raw encoded image bytes, tokenize `prompt`, expand image
/// placeholders, and build the image inputs/spans required by the engine.
///
/// The prompt must contain exactly one `image_token_id` placeholder per image;
/// pass an empty `raw_images` slice for the text-only path.
pub fn prepare_multimodal_prompt<I: AsRef<[u8]>>(
    tokenizer: &BfTokenizer,
    prompt: &str,
    raw_images: &[I],
    config: &VisionPreprocessConfig,
) -> Result<PreparedMultimodalPrompt> {
    let token_ids = tokenizer
        .encode(prompt, false)
        .context("failed to tokenize prompt")?;
    if raw_images.is_empty() {
        return Ok(PreparedMultimodalPrompt {
            tokens: token_ids,
            images: Vec::new(),
            image_spans: Vec::new(),
        });
    }

    let mut prepared = Vec::with_capacity(raw_images.len());
    for (idx, raw) in raw_images.iter().enumerate() {
        let image = decode_and_prepare_image(raw.as_ref(), config)
            .with_context(|| format!("failed to prepare image {idx}"))?;
        prepared.push(image);
    }
    let (tokens, spans) =
        expand_image_tokens(&token_ids, &prepared, config.image_token_id)
            .context("failed to expand image placeholders")?;
    let images = vision_image_inputs(&prepared, &spans)?;
    let image_spans = image_spans_for_prepared(&prepared, &spans)?;
    Ok(PreparedMultimodalPrompt {
        tokens,
        images,
        image_spans,
    })
}

/// Cached variant of [`prepare_multimodal_prompt`] backed by
/// [`PreparedImageCache`].
///
/// Produces bit-for-bit identical tokens, [`VisionImageInput`] payloads, and
/// [`ImageSpan`] records as [`prepare_multimodal_prompt`], while reusing
/// previously decoded & resized [`PreparedImage`] entries across sequential
/// turns that re-send earlier conversation images.
pub fn prepare_multimodal_prompt_cached<I: AsRef<[u8]>>(
    tokenizer: &BfTokenizer,
    prompt: &str,
    raw_images: &[I],
    config: &VisionPreprocessConfig,
    cache: &mut PreparedImageCache,
) -> Result<PreparedMultimodalPrompt> {
    let token_ids = tokenizer
        .encode(prompt, false)
        .context("failed to tokenize prompt")?;
    if raw_images.is_empty() {
        return Ok(PreparedMultimodalPrompt {
            tokens: token_ids,
            images: Vec::new(),
            image_spans: Vec::new(),
        });
    }

    let mut prepared: Vec<Arc<PreparedImage>> = Vec::with_capacity(raw_images.len());
    for (idx, raw) in raw_images.iter().enumerate() {
        let image = cache
            .get_or_prepare(raw.as_ref(), config)
            .with_context(|| format!("failed to prepare image {idx}"))?;
        prepared.push(image);
    }

    let placeholder_count = token_ids
        .iter()
        .filter(|&&id| id == config.image_token_id)
        .count();
    if placeholder_count != prepared.len() {
        bail!(
            "failed to expand image placeholders: image placeholder count {placeholder_count} does not match image count {}",
            prepared.len()
        );
    }

    let extra: usize = prepared
        .iter()
        .map(|img| img.types.len().saturating_sub(1))
        .sum();
    let mut tokens = Vec::with_capacity(token_ids.len().saturating_add(extra));
    let mut spans = Vec::with_capacity(prepared.len());
    let mut image_index = 0usize;
    for &token in &token_ids {
        if token != config.image_token_id {
            tokens.push(token);
            continue;
        }
        let len = prepared[image_index].types.len();
        image_index += 1;
        spans.push((tokens.len(), len));
        tokens.extend(std::iter::repeat_n(token, len));
    }

    let images = prepared
        .iter()
        .zip(spans.iter())
        .map(|(image, &(start, _len))| VisionImageInput {
            patches_bf16: image.patches_bf16.clone(),
            grid_h: image.grid_h,
            grid_w: image.grid_w,
            span_start: start,
            types: image.types.clone(),
            content_hash: image.content_hash,
        })
        .collect();
    let image_spans = prepared
        .iter()
        .zip(spans.iter())
        .map(|(image, &(start, len))| {
            ImageSpan::new(start, start.saturating_add(len), image.content_hash)
        })
        .collect();
    Ok(PreparedMultimodalPrompt {
        tokens,
        images,
        image_spans,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use bf_tokenizer::vision::{IMAGE_PLACEHOLDER, VisionPreprocessConfig};

    fn build_tokenizer() -> BfTokenizer {
        let mut vocab = std::collections::BTreeMap::new();
        let mut added_tokens = Vec::new();
        let mut next_id = 0u32;
        for tok in [
            "<\u{FF5C}begin\u{2581}of\u{2581}sentence\u{FF5C}>",
            "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>",
            "pad",
            IMAGE_PLACEHOLDER,
        ] {
            vocab.insert(tok.to_string(), next_id);
            added_tokens.push(serde_json::json!({
                "id": next_id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
            next_id += 1;
        }
        for b in 0u8..=255u8 {
            let ch = byte_to_bytelevel_char(b).to_string();
            if !vocab.contains_key(&ch) {
                vocab.insert(ch, next_id);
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
                "merges": []
            }
        });
        let bytes = serde_json::to_vec(&json).unwrap();
        BfTokenizer::from_json_bytes(&bytes)
            .unwrap()
            .with_special_token_ids(0, 1, 2)
    }

    fn byte_to_bytelevel_char(b: u8) -> char {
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

    // 2x2 opaque red PNG generated with Pillow.
    const RED_PNG_B64: &str =
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGP4z8AARAwQCgAf7gP9i18U1AAAAABJRU5ErkJggg==";

    #[test]
    fn prepares_prompt_tokens_images_and_spans() {
        let tokenizer = build_tokenizer();
        let cfg = VisionPreprocessConfig {
            image_token_id: 3,
            ..VisionPreprocessConfig::default()
        };
        let raw = base64::engine::general_purpose::STANDARD
            .decode(RED_PNG_B64)
            .unwrap();
        let prompt = format!("look {IMAGE_PLACEHOLDER} now");
        let unexpanded_len = tokenizer.encode(&prompt, false).unwrap().len();
        let prepared =
            prepare_multimodal_prompt(&tokenizer, &prompt, &[raw], &cfg)
                .unwrap();
        assert_eq!(prepared.images.len(), 1);
        assert_eq!(prepared.image_spans.len(), 1);
        let span = prepared.image_spans[0];
        let image = &prepared.images[0];
        assert_eq!(span.start_token, image.span_start);
        assert_eq!(span.end_token, image.span_start + image.types.len());
        assert_eq!(span.content_hash, image.content_hash);
        assert_eq!(
            prepared.tokens[span.start_token..span.end_token]
                .iter()
                .all(|&tok| tok == cfg.image_token_id),
            true
        );
        assert_eq!(
            prepared.tokens.len(),
            unexpanded_len - 1 + image.types.len()
        );
    }

    #[test]
    fn placeholder_count_mismatch_errors() {
        let tokenizer = build_tokenizer();
        let cfg = VisionPreprocessConfig {
            image_token_id: 3,
            ..VisionPreprocessConfig::default()
        };
        let raw = base64::engine::general_purpose::STANDARD
            .decode(RED_PNG_B64)
            .unwrap();
        let err =
            prepare_multimodal_prompt(&tokenizer, "no placeholder", &[raw], &cfg);
        assert!(err.is_err());
    }

    /// Build a minimal valid RGB PNG in pure Rust (uncompressed zlib stored
    /// block) so `bf-engine` unit tests need no dev-dependency on `image`.
    fn make_solid_png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
        fn crc32(bytes: &[u8]) -> u32 {
            let mut crc = 0xffff_ffffu32;
            for &b in bytes {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xedb8_8320 & mask);
                }
            }
            !crc
        }
        fn adler32(bytes: &[u8]) -> u32 {
            const MOD: u32 = 65_521;
            let (mut s1, mut s2) = (1u32, 0u32);
            for &b in bytes {
                s1 = (s1 + u32::from(b)) % MOD;
                s2 = (s2 + s1) % MOD;
            }
            (s2 << 16) | s1
        }
        fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let crc_start = out.len();
            out.extend_from_slice(tag);
            out.extend_from_slice(data);
            let crc = crc32(&out[crc_start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        }

        let mut raw_scanlines =
            Vec::with_capacity((height as usize) * (1 + (width as usize) * 3));
        for _ in 0..height {
            raw_scanlines.push(0u8); // filter type 0 (None)
            for _ in 0..width {
                raw_scanlines.extend_from_slice(&rgb);
            }
        }
        assert!(raw_scanlines.len() <= u16::MAX as usize);
        let len16 = raw_scanlines.len() as u16;
        let mut zlib = Vec::with_capacity(raw_scanlines.len() + 11);
        zlib.extend_from_slice(&[0x78, 0x01]); // zlib header (no compression)
        zlib.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        zlib.extend_from_slice(&len16.to_le_bytes());
        zlib.extend_from_slice(&(!len16).to_le_bytes());
        zlib.extend_from_slice(&raw_scanlines);
        zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit truecolor RGB

        let mut png = Vec::new();
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    fn assert_prompts_bit_identical(
        lhs: &PreparedMultimodalPrompt,
        rhs: &PreparedMultimodalPrompt,
    ) {
        assert_eq!(lhs.tokens, rhs.tokens);
        assert_eq!(lhs.image_spans, rhs.image_spans);
        assert_eq!(lhs.images.len(), rhs.images.len());
        for (a, b) in lhs.images.iter().zip(rhs.images.iter()) {
            assert_eq!(a.patches_bf16, b.patches_bf16);
            assert_eq!(a.grid_h, b.grid_h);
            assert_eq!(a.grid_w, b.grid_w);
            assert_eq!(a.span_start, b.span_start);
            assert_eq!(a.types, b.types);
            assert_eq!(a.content_hash, b.content_hash);
        }
    }

    #[test]
    fn sha256_matches_fips_180_4_test_vectors() {
        let hex = |digest: [u8; 32]| -> String {
            digest.iter().map(|b| format!("{b:02x}")).collect()
        };
        assert_eq!(
            hex(sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 56-byte boundary triggers the two-block padding path.
        assert_eq!(
            hex(sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn cached_prompt_is_bit_identical_to_uncached() {
        let tokenizer = build_tokenizer();
        let cfg = VisionPreprocessConfig {
            image_token_id: 3,
            max_n_token: 32,
            min_pixels: 42 * 42,
            ..VisionPreprocessConfig::default()
        };
        let img1 = make_solid_png(16, 12, [220, 40, 20]);
        let img2 = make_solid_png(12, 16, [20, 180, 240]);
        let prompt = format!("first {IMAGE_PLACEHOLDER} then {IMAGE_PLACEHOLDER} end");

        let uncached = prepare_multimodal_prompt(
            &tokenizer,
            &prompt,
            &[img1.as_slice(), img2.as_slice()],
            &cfg,
        )
        .unwrap();

        let mut cache = PreparedImageCache::default();
        let cached_miss = prepare_multimodal_prompt_cached(
            &tokenizer,
            &prompt,
            &[img1.as_slice(), img2.as_slice()],
            &cfg,
            &mut cache,
        )
        .unwrap();
        assert_prompts_bit_identical(&uncached, &cached_miss);
        assert_eq!(cache.stats().misses, 2);
        assert_eq!(cache.stats().hits, 0);

        let cached_hit = prepare_multimodal_prompt_cached(
            &tokenizer,
            &prompt,
            &[img1.as_slice(), img2.as_slice()],
            &cfg,
            &mut cache,
        )
        .unwrap();
        assert_prompts_bit_identical(&uncached, &cached_hit);
        assert_eq!(cache.stats().misses, 2);
        assert_eq!(cache.stats().hits, 2);
    }

    #[test]
    fn sequential_multiturn_hits_repeated_images_and_misses_only_new() {
        let tokenizer = build_tokenizer();
        let cfg = VisionPreprocessConfig {
            image_token_id: 3,
            max_n_token: 32,
            min_pixels: 42 * 42,
            ..VisionPreprocessConfig::default()
        };
        let img1 = make_solid_png(8, 8, [255, 0, 0]);
        let img2 = make_solid_png(8, 8, [0, 255, 0]);
        let img3 = make_solid_png(8, 8, [0, 0, 255]);
        let mut cache = PreparedImageCache::default();

        // Turn 1: [img1] -> 0 hits, 1 miss.
        let p1 = format!("t1 {IMAGE_PLACEHOLDER}");
        let r1 = prepare_multimodal_prompt_cached(
            &tokenizer,
            &p1,
            &[img1.as_slice()],
            &cfg,
            &mut cache,
        )
        .unwrap();
        assert_eq!(r1.images.len(), 1);
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 1);

        // Turn 2: [img1, img2] -> +1 hit (img1), +1 miss (img2).
        let p2 = format!("t1 {IMAGE_PLACEHOLDER} t2 {IMAGE_PLACEHOLDER}");
        let r2 = prepare_multimodal_prompt_cached(
            &tokenizer,
            &p2,
            &[img1.as_slice(), img2.as_slice()],
            &cfg,
            &mut cache,
        )
        .unwrap();
        assert_eq!(r2.images.len(), 2);
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 2);

        // Turn 3: [img1, img2, img3] -> +2 hits (img1, img2), +1 miss (img3).
        let p3 = format!(
            "t1 {IMAGE_PLACEHOLDER} t2 {IMAGE_PLACEHOLDER} t3 {IMAGE_PLACEHOLDER}"
        );
        let r3 = prepare_multimodal_prompt_cached(
            &tokenizer,
            &p3,
            &[img1.as_slice(), img2.as_slice(), img3.as_slice()],
            &cfg,
            &mut cache,
        )
        .unwrap();
        let uncached3 = prepare_multimodal_prompt(
            &tokenizer,
            &p3,
            &[img1.as_slice(), img2.as_slice(), img3.as_slice()],
            &cfg,
        )
        .unwrap();
        assert_prompts_bit_identical(&uncached3, &r3);
        assert_eq!(cache.stats().hits, 3);
        assert_eq!(cache.stats().misses, 3);
        assert_eq!(cache.len(), 3);
    }

    #[test]
    fn config_changes_invalidate_cache_key_without_collision() {
        let raw = make_solid_png(32, 16, [100, 150, 200]);
        let base = VisionPreprocessConfig {
            patch_size: 14,
            downsample_ratio: 3,
            max_n_token: 64,
            min_pixels: 42 * 42,
            max_wh_ratio: None,
            image_token_id: 3,
        };
        let variants = [
            VisionPreprocessConfig {
                max_n_token: 32,
                ..base.clone()
            },
            VisionPreprocessConfig {
                min_pixels: 84 * 84,
                ..base.clone()
            },
            VisionPreprocessConfig {
                image_token_id: 99,
                ..base.clone()
            },
            VisionPreprocessConfig {
                max_wh_ratio: Some(1.5),
                ..base.clone()
            },
            VisionPreprocessConfig {
                patch_size: 7,
                ..base.clone()
            },
            VisionPreprocessConfig {
                downsample_ratio: 2,
                ..base.clone()
            },
        ];

        let mut cache = PreparedImageCache::default();
        let base_prepared = cache.get_or_prepare(&raw, &base).unwrap();
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);

        for (i, cfg) in variants.iter().enumerate() {
            let got = cache.get_or_prepare(&raw, cfg).unwrap();
            let expected = decode_and_prepare_image(&raw, cfg).unwrap();
            assert_eq!(*got, expected, "variant {i} mismatch");
            assert_eq!(
                cache.stats().misses,
                (i + 2) as u64,
                "variant {i} must not collide with prior config keys"
            );
            assert_eq!(cache.stats().hits, 0);
        }

        // Re-requesting base hits without decoding again.
        let base_again = cache.get_or_prepare(&raw, &base).unwrap();
        assert_eq!(*base_again, *base_prepared);
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.len(), 1 + variants.len());
    }

    #[test]
    fn lru_eviction_enforces_max_entries_and_max_bytes() {
        let cfg = VisionPreprocessConfig {
            image_token_id: 3,
            max_n_token: 32,
            min_pixels: 42 * 42,
            ..VisionPreprocessConfig::default()
        };
        let img1 = make_solid_png(8, 8, [10, 20, 30]);
        let img2 = make_solid_png(8, 8, [40, 50, 60]);
        let img3 = make_solid_png(8, 8, [70, 80, 90]);

        // 1) max_entries = 2 with LRU touch promotion.
        let mut entry_cache = PreparedImageCache::new(2, 64 * 1024 * 1024);
        let p1 = entry_cache.get_or_prepare(&img1, &cfg).unwrap();
        let entry_bytes = prepared_image_payload_bytes(&p1);
        let _ = entry_cache.get_or_prepare(&img2, &cfg).unwrap();
        assert_eq!(entry_cache.len(), 2);
        // Touch img1 so img2 becomes the LRU victim.
        let _ = entry_cache.get_or_prepare(&img1, &cfg).unwrap();
        assert_eq!(entry_cache.stats().hits, 1);
        // Inserting img3 must evict img2, retaining img1 and img3.
        let _ = entry_cache.get_or_prepare(&img3, &cfg).unwrap();
        assert_eq!(entry_cache.len(), 2);
        assert_eq!(entry_cache.stats().evictions, 1);
        let _ = entry_cache.get_or_prepare(&img1, &cfg).unwrap();
        assert_eq!(entry_cache.stats().hits, 2);
        let _ = entry_cache.get_or_prepare(&img2, &cfg).unwrap();
        assert_eq!(entry_cache.stats().misses, 4);
        assert_eq!(entry_cache.len(), 2);

        // 2) max_bytes strictly caps total retained bytes to 1 entry.
        let mut byte_cache = PreparedImageCache::new(16, entry_bytes + entry_bytes / 2);
        let _ = byte_cache.get_or_prepare(&img1, &cfg).unwrap();
        assert_eq!(byte_cache.len(), 1);
        assert_eq!(byte_cache.bytes(), entry_bytes);
        let _ = byte_cache.get_or_prepare(&img2, &cfg).unwrap();
        assert_eq!(byte_cache.len(), 1);
        assert!(byte_cache.bytes() <= entry_bytes + entry_bytes / 2);
        assert_eq!(byte_cache.stats().evictions, 1);

        // 3) Oversized image (> max_bytes) succeeds without evicting smaller entries.
        let mut tiny_cache = PreparedImageCache::new(4, entry_bytes.saturating_sub(1));
        let _ = tiny_cache.get_or_prepare(&img1, &cfg).unwrap();
        assert_eq!(tiny_cache.len(), 0);
        assert_eq!(tiny_cache.bytes(), 0);
        assert_eq!(tiny_cache.stats().misses, 1);
    }
}
