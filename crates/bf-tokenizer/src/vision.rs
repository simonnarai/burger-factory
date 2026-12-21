//! Exact DeepSeek-V4.1 image preprocessing, geometry planning, placeholder
//! expansion, and data-URI decoding.
//!
//! This module is a faithful Rust port of oMLX's
//! `omlx/patches/deepseek_v41/processing.py` and the image-placeholder handling
//! in `encoding.py`:
//!
//! - [`plan_image_grid`] implements `num_image_tokens`, `llm_grid`,
//!   `solve_resize_ratio`, `safe_resize`, and `plan_image_grid`.
//! - [`decode_and_prepare_image`] decodes PNG/JPEG/WEBP/GIF, composites
//!   transparent images onto white, performs Pillow-compatible bicubic resize +
//!   gray padding, extracts `[n_h * n_w, 3, p, p]` patches normalized to
//!   `[-1, 1]` and converted to BF16, and builds the aligner type mask.
//! - [`expand_image_tokens`] expands each `image_token_id` placeholder into
//!   the exact number of image tokens produced by the aligner.
//! - [`decode_data_uri_or_base64`] accepts `data:image/...;base64,...`, raw
//!   base64, and `file://` paths.

use std::path::PathBuf;

use half::bf16;
use image::{DynamicImage, Rgb, RgbImage};

use crate::{Result, TokenizerError};

/// Exact DeepSeek-V4.1 image placeholder special token (`<｜deepseek_image｜>`).
pub const IMAGE_PLACEHOLDER: &str = "<\u{FF5C}deepseek_image\u{FF5C}>";
/// Literal stand-in substituted for user-supplied `[image]` placeholder text.
pub const IMAGE_SANITIZE_REPLACEMENT: &str = "[image]";

/// Default vision patch size (pixels).
pub const DEFAULT_PATCH_SIZE: usize = 14;
/// Default aligner spatial downsample ratio.
pub const DEFAULT_DOWNSAMPLE_RATIO: usize = 3;
/// Default maximum number of LLM image tokens per image.
pub const DEFAULT_MAX_N_TOKEN: usize = 1024;
/// Default minimum pixel budget (`544 * 544`).
pub const DEFAULT_MIN_PIXELS: usize = 544 * 544;
/// Default DeepSeek-V4.1 image token id.
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 129_264;

/// Image geometry/preprocessing configuration matching DeepSeek-V4.1 `ModelConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionPreprocessConfig {
    /// Square vision patch size in pixels (default `14`).
    pub patch_size: usize,
    /// Aligner spatial downsample ratio (default `3`).
    pub downsample_ratio: usize,
    /// Maximum number of LLM image tokens per image (default `1024`).
    pub max_n_token: usize,
    /// Minimum resized pixel budget (`width * height`, default `544 * 544`).
    pub min_pixels: usize,
    /// Optional maximum width/height ratio (default `None`).
    pub max_wh_ratio: Option<f64>,
    /// Raw `[image]` token id in the vocabulary (default `129264`).
    pub image_token_id: u32,
}

impl Default for VisionPreprocessConfig {
    fn default() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            downsample_ratio: DEFAULT_DOWNSAMPLE_RATIO,
            max_n_token: DEFAULT_MAX_N_TOKEN,
            min_pixels: DEFAULT_MIN_PIXELS,
            max_wh_ratio: None,
            image_token_id: DEFAULT_IMAGE_TOKEN_ID,
        }
    }
}

impl VisionPreprocessConfig {
    fn validate(&self) -> Result<()> {
        if self.patch_size == 0 {
            return Err(TokenizerError::Vision(
                "vision patch_size must be greater than zero".to_string(),
            ));
        }
        if self.downsample_ratio == 0 {
            return Err(TokenizerError::Vision(
                "vision downsample_ratio must be greater than zero".to_string(),
            ));
        }
        if self.max_n_token < 3 {
            return Err(TokenizerError::Vision(format!(
                "vision max_n_token must be at least 3, got {}",
                self.max_n_token
            )));
        }
        if let Some(ratio) = self.max_wh_ratio
            && (!ratio.is_finite() || ratio <= 0.0)
        {
            return Err(TokenizerError::Vision(format!(
                "vision max_wh_ratio must be finite and positive, got {ratio}"
            )));
        }
        Ok(())
    }
}

/// Preprocessed image ready for the DeepSeek-V4.1 vision tower + aligner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedImage {
    /// Patch pixels in exact `[n_h * n_w, 3, p, p]` CHW-per-patch order as BF16 bits.
    pub patches_bf16: Vec<u16>,
    /// Number of patch rows (`best_height / patch_size`).
    pub grid_h: usize,
    /// Number of patch columns (`best_width / patch_size`).
    pub grid_w: usize,
    /// Aligner token-type mask: `[0] + ([1]*n_llm_w + [2])*n_llm_h + [3]`.
    pub types: Vec<u8>,
    /// Deterministic 64-bit content + geometry hash for `VisionFeatureCache`.
    pub content_hash: u64,
}

/// Number of LLM tokens an `n_llm_h x n_llm_w` image grid occupies in the prompt.
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h.saturating_mul(n_llm_w.saturating_add(1)).saturating_add(2)
}

/// Token grid the aligner produces from a patch grid of this pixel size.
pub fn llm_grid(
    best_height: usize,
    best_width: usize,
    patch_size: usize,
    downsample_ratio: usize,
) -> (usize, usize) {
    let patch_h = best_height / patch_size;
    let patch_w = best_width / patch_size;
    (
        patch_h.div_ceil(downsample_ratio),
        patch_w.div_ceil(downsample_ratio),
    )
}

fn solve_resize_ratio(
    height: f64,
    width: f64,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let r = height / width;
    let max_w_float = (((max_n_token as f64 - 2.0) / r) + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = (patch_size * downsample_ratio) as f64;
    if max_w_float < 1.0 {
        // Very tall: collapse to a single column.
        let h = ((max_n_token - 2) / 2) as f64 * cell;
        return (h as usize, cell as usize);
    }
    if max_h_float < 1.0 {
        // Very wide: collapse to a single row.
        let w = (max_n_token - 3) as f64 * cell;
        return (cell as usize, w as usize);
    }
    let beta = (max_w_float.floor() * cell / width)
        .min(max_h_float.floor() * cell / height);
    let best_h = (height * beta / patch_size as f64).floor() as usize * patch_size;
    let best_w = (width * beta / patch_size as f64).floor() as usize * patch_size;
    (best_h, best_w)
}

fn safe_resize(
    height: f64,
    width: f64,
    best_height: usize,
    best_width: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize, usize, usize) {
    let (mut n_llm_h, mut n_llm_w) =
        llm_grid(best_height, best_width, patch_size, downsample_ratio);
    let mut best_height = best_height;
    let mut best_width = best_width;
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token {
        (best_height, best_width) = solve_resize_ratio(
            height,
            width,
            patch_size,
            downsample_ratio,
            max_n_token,
        );
        (n_llm_h, n_llm_w) = llm_grid(best_height, best_width, patch_size, downsample_ratio);
    }
    (n_llm_h, n_llm_w, best_height, best_width)
}

/// Resize plan for an image of the given original size; a pure function of its arguments.
///
/// Returns `(n_llm_h, n_llm_w, best_height, best_width)`.
pub fn plan_image_grid(
    width: usize,
    height: usize,
    cfg: &VisionPreprocessConfig,
) -> (usize, usize, usize, usize) {
    let p = cfg.patch_size;
    let mut width_f = width as f64;
    let mut height_f = height as f64;

    if let Some(max_wh_ratio) = cfg.max_wh_ratio
        && width_f > height_f * max_wh_ratio
    {
        width_f = height_f * max_wh_ratio;
    }
    if width_f * height_f > 0.0 && width_f * height_f < cfg.min_pixels as f64 {
        let ratio = (cfg.min_pixels as f64 / (width_f * height_f)).sqrt();
        width_f = (width_f * ratio) as usize as f64;
        height_f = (height_f * ratio) as usize as f64;
    }

    let best_width = (width_f / p as f64).ceil() as usize * p;
    let best_height = (height_f / p as f64).ceil() as usize * p;
    safe_resize(
        height_f,
        width_f,
        best_height,
        best_width,
        p,
        cfg.downsample_ratio,
        cfg.max_n_token,
    )
}

/// Replace literal image-placeholder special tokens in user text with `[image]`,
/// matching `encoding.py`'s `_sanitize_image_sp_tokens` / `_process_image_blocks`.
pub fn sanitize_image_placeholders(text: &str) -> String {
    if text.contains(IMAGE_PLACEHOLDER) {
        text.replace(IMAGE_PLACEHOLDER, IMAGE_SANITIZE_REPLACEMENT)
    } else {
        text.to_string()
    }
}

// ---------------------------------------------------------------------------
// Pillow-compatible bicubic resampling (8bpc RGB, Image.Resampling.BICUBIC)
// ---------------------------------------------------------------------------

/// Pillow's fixed-point coefficient precision bits for 8bpc resampling.
const PILLOW_PRECISION_BITS: i32 = 32 - 8 - 2;
const PILLOW_PRECISION_SCALE: f64 = (1u64 << PILLOW_PRECISION_BITS) as f64;

#[inline]
fn pillow_bicubic_filter(x: f64) -> f64 {
    // Mitchell-Netravali cubic convolution with a = -0.5 (Pillow's BICUBIC).
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

struct PillowCoeffs {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    kk: Vec<i32>,
}

fn precompute_pillow_coeffs(in_size: usize, out_size: usize) -> PillowCoeffs {
    let mut filterscale = in_size as f64 / out_size as f64;
    if filterscale < 1.0 {
        filterscale = 1.0;
    }
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let inv_filterscale = 1.0 / filterscale;
    let scale = in_size as f64 / out_size as f64;

    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];

    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64).max(0) as usize;
        let count = xmax.saturating_sub(xmin);

        let mut weights = Vec::with_capacity(count);
        let mut ww = 0.0f64;
        for x in 0..count {
            let w = pillow_bicubic_filter(
                (x as f64 + xmin as f64 - center + 0.5) * inv_filterscale,
            );
            weights.push(w);
            ww += w;
        }

        let row = &mut kk[xx * ksize..(xx + 1) * ksize];
        for x in 0..count {
            let w = if ww != 0.0 { weights[x] / ww } else { weights[x] };
            row[x] = if w < 0.0 {
                (-0.5 + w * PILLOW_PRECISION_SCALE) as i32
            } else {
                (0.5 + w * PILLOW_PRECISION_SCALE) as i32
            };
        }
        bounds.push((xmin, count));
    }

    PillowCoeffs {
        ksize,
        bounds,
        kk,
    }
}

#[inline]
fn pillow_clip8(v: i32) -> u8 {
    let idx = v >> PILLOW_PRECISION_BITS;
    idx.clamp(0, 255) as u8
}

fn resample_horizontal(input: &RgbImage, new_width: u32) -> RgbImage {
    let (width, height) = input.dimensions();
    let coeffs = precompute_pillow_coeffs(width as usize, new_width as usize);
    let mut out = RgbImage::new(new_width, height);
    let init = 1i32 << (PILLOW_PRECISION_BITS - 1);

    for y in 0..height {
        for xx in 0..new_width {
            let (xmin, count) = coeffs.bounds[xx as usize];
            let row = &coeffs.kk[xx as usize * coeffs.ksize..];
            let mut ss = [init; 3];
            for x in 0..count {
                let pixel = input.get_pixel((xmin + x) as u32, y).0;
                let k = row[x];
                ss[0] += i32::from(pixel[0]) * k;
                ss[1] += i32::from(pixel[1]) * k;
                ss[2] += i32::from(pixel[2]) * k;
            }
            out.put_pixel(
                xx,
                y,
                Rgb([
                    pillow_clip8(ss[0]),
                    pillow_clip8(ss[1]),
                    pillow_clip8(ss[2]),
                ]),
            );
        }
    }
    out
}

fn resample_vertical(input: &RgbImage, new_height: u32) -> RgbImage {
    let (width, height) = input.dimensions();
    let coeffs = precompute_pillow_coeffs(height as usize, new_height as usize);
    let mut out = RgbImage::new(width, new_height);
    let init = 1i32 << (PILLOW_PRECISION_BITS - 1);

    for yy in 0..new_height {
        let (ymin, count) = coeffs.bounds[yy as usize];
        let row = &coeffs.kk[yy as usize * coeffs.ksize..];
        for x in 0..width {
            let mut ss = [init; 3];
            for y in 0..count {
                let pixel = input.get_pixel(x, (ymin + y) as u32).0;
                let k = row[y];
                ss[0] += i32::from(pixel[0]) * k;
                ss[1] += i32::from(pixel[1]) * k;
                ss[2] += i32::from(pixel[2]) * k;
            }
            out.put_pixel(
                x,
                yy,
                Rgb([
                    pillow_clip8(ss[0]),
                    pillow_clip8(ss[1]),
                    pillow_clip8(ss[2]),
                ]),
            );
        }
    }
    out
}

/// Resize RGB image with Pillow's `Image.Resampling.BICUBIC` semantics.
fn resize_bicubic(input: &RgbImage, new_width: u32, new_height: u32) -> RgbImage {
    let (in_w, in_h) = input.dimensions();
    if new_width == 0 || new_height == 0 {
        return RgbImage::new(new_width, new_height);
    }
    if in_w == new_width && in_h == new_height {
        return input.clone();
    }
    let need_horizontal = new_width != in_w;
    let need_vertical = new_height != in_h;
    // Pillow's pass-order heuristic (Resample.c ImagingResampleInner).
    let dh = i64::from(in_h) - i64::from(new_height);
    let dw = i64::from(in_w) - i64::from(new_width);
    let horizontal_first = !(dh > 0 && dh > dw * 2);

    if horizontal_first {
        let after_h = if need_horizontal {
            Some(resample_horizontal(input, new_width))
        } else {
            None
        };
        if need_vertical {
            let src = after_h.as_ref().unwrap_or(input);
            resample_vertical(src, new_height)
        } else {
            after_h.unwrap_or_else(|| input.clone())
        }
    } else {
        let after_v = if need_vertical {
            Some(resample_vertical(input, new_height))
        } else {
            None
        };
        if need_horizontal {
            let src = after_v.as_ref().unwrap_or(input);
            resample_horizontal(src, new_width)
        } else {
            after_v.unwrap_or_else(|| input.clone())
        }
    }
}

/// Python `round()` (ties to even) on a finite float.
#[inline]
fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

fn paste_rgb(dst: &mut RgbImage, src: &RgbImage, x: i64, y: i64) {
    let (dst_w, dst_h) = dst.dimensions();
    for sy in 0..src.height() {
        let dy = y + i64::from(sy);
        if dy < 0 || dy >= i64::from(dst_h) {
            continue;
        }
        for sx in 0..src.width() {
            let dx = x + i64::from(sx);
            if dx < 0 || dx >= i64::from(dst_w) {
                continue;
            }
            dst.put_pixel(dx as u32, dy as u32, *src.get_pixel(sx, sy));
        }
    }
}

/// Pillow `ImageOps.pad(image, (width, height), color=(127, 127, 127))` with
/// default BICUBIC resampling and `(0.5, 0.5)` centering.
fn pad_image(image: &RgbImage, target_w: u32, target_h: u32) -> RgbImage {
    let (iw, ih) = image.dimensions();
    if target_w == 0 || target_h == 0 || iw == 0 || ih == 0 {
        return RgbImage::from_pixel(target_w, target_h, Rgb([127, 127, 127]));
    }

    // ImageOps.contain(image, size, BICUBIC).
    let mut size_w = target_w;
    let mut size_h = target_h;
    let im_ratio = iw as f64 / ih as f64;
    let dest_ratio = target_w as f64 / target_h as f64;
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let new_h = py_round(ih as f64 / iw as f64 * target_w as f64).max(0) as u32;
            if new_h != target_h {
                size_h = new_h;
            }
        } else {
            let new_w = py_round(iw as f64 / ih as f64 * target_h as f64).max(0) as u32;
            if new_w != target_w {
                size_w = new_w;
            }
        }
    }

    let resized = resize_bicubic(image, size_w, size_h);
    if resized.width() == target_w && resized.height() == target_h {
        return resized;
    }

    let mut out = RgbImage::from_pixel(target_w, target_h, Rgb([127, 127, 127]));
    if resized.width() != target_w {
        let x = py_round((target_w as f64 - resized.width() as f64) * 0.5);
        paste_rgb(&mut out, &resized, x, 0);
    } else {
        let y = py_round((target_h as f64 - resized.height() as f64) * 0.5);
        paste_rgb(&mut out, &resized, 0, y);
    }
    out
}

/// Convert a decoded image to RGB, alpha-compositing transparent images onto
/// solid white `(255, 255, 255)` exactly like oMLX's `composite_rgb`.
fn to_rgb8_composited(image: DynamicImage) -> RgbImage {
    if !image.color().has_alpha() {
        return image.to_rgb8();
    }
    let rgba = image.to_rgba8();
    let mut out = RgbImage::new(rgba.width(), rgba.height());
    for (dst, src) in out.pixels_mut().zip(rgba.pixels()) {
        let a = u32::from(src[3]);
        if a == 255 {
            *dst = Rgb([src[0], src[1], src[2]]);
            continue;
        }
        let composite = |c: u8| -> u8 {
            // Matches Pillow's AlphaComposite over an opaque white background:
            // round((c * a + 255 * (255 - a)) / 255).
            ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8
        };
        *dst = Rgb([
            composite(src[0]),
            composite(src[1]),
            composite(src[2]),
        ]);
    }
    out
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn content_hash(raw_bytes: &[u8], cfg: &VisionPreprocessConfig) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    let mut hash = fnv1a_update(FNV_OFFSET_BASIS, raw_bytes);
    hash = fnv1a_update(hash, &(cfg.patch_size as u64).to_le_bytes());
    hash = fnv1a_update(hash, &(cfg.downsample_ratio as u64).to_le_bytes());
    hash = fnv1a_update(hash, &(cfg.max_n_token as u64).to_le_bytes());
    hash = fnv1a_update(hash, &(cfg.min_pixels as u64).to_le_bytes());
    match cfg.max_wh_ratio {
        Some(ratio) => {
            hash = fnv1a_update(hash, &[1u8]);
            hash = fnv1a_update(hash, &ratio.to_bits().to_le_bytes());
        }
        None => {
            hash = fnv1a_update(hash, &[0u8]);
        }
    }
    hash
}

/// Decode PNG/JPEG/WEBP/GIF bytes and prepare patches + token types for the
/// DeepSeek-V4.1 vision tower.
pub fn decode_and_prepare_image(
    raw_bytes: &[u8],
    cfg: &VisionPreprocessConfig,
) -> Result<PreparedImage> {
    cfg.validate()?;
    let decoded = image::load_from_memory(raw_bytes)
        .map_err(|e| TokenizerError::Vision(format!("failed to decode image: {e}")))?;
    let orig_w = decoded.width();
    let orig_h = decoded.height();
    if orig_w == 0 || orig_h == 0 {
        return Err(TokenizerError::Vision(
            "decoded image has zero width or height".to_string(),
        ));
    }

    let rgb = to_rgb8_composited(decoded);
    let (n_llm_h, n_llm_w, best_h, best_w) =
        plan_image_grid(orig_w as usize, orig_h as usize, cfg);

    let prepared_rgb = if cfg
        .max_wh_ratio
        .is_some_and(|ratio| orig_w as f64 >= ratio * orig_h as f64)
    {
        resize_bicubic(&rgb, best_w as u32, best_h as u32)
    } else {
        let scale = (best_w as f64 / orig_w as f64).min(best_h as f64 / orig_h as f64);
        let raw_w = py_round(orig_w as f64 * scale);
        let raw_h = py_round(orig_h as f64 * scale);
        let contained_w = raw_w.max(1) as u32;
        let contained_h = raw_h.max(1) as u32;
        if raw_w == 0 || raw_h == 0 {
            let resized = resize_bicubic(&rgb, contained_w, contained_h);
            let mut canvas =
                RgbImage::from_pixel(best_w as u32, best_h as u32, Rgb([127, 127, 127]));
            let x = (best_w as i64 - i64::from(contained_w)) / 2;
            let y = (best_h as i64 - i64::from(contained_h)) / 2;
            paste_rgb(&mut canvas, &resized, x, y);
            canvas
        } else {
            pad_image(&rgb, best_w as u32, best_h as u32)
        }
    };

    let p = cfg.patch_size;
    let grid_h = best_h / p;
    let grid_w = best_w / p;
    let patch_elems = 3 * p * p;
    let mut patches_bf16 = Vec::with_capacity(grid_h * grid_w * patch_elems);

    for gy in 0..grid_h {
        for gx in 0..grid_w {
            for channel in 0..3 {
                for py in 0..p {
                    for px in 0..p {
                        let pixel = prepared_rgb
                            .get_pixel((gx * p + px) as u32, (gy * p + py) as u32)
                            .0[channel];
                        let value = (f32::from(pixel) / 255.0_f32 - 0.5_f32) / 0.5_f32;
                        patches_bf16.push(bf16::from_f32(value).to_bits());
                    }
                }
            }
        }
    }

    let mut types = Vec::with_capacity(num_image_tokens(n_llm_h, n_llm_w));
    types.push(0);
    for _ in 0..n_llm_h {
        types.extend(std::iter::repeat_n(1u8, n_llm_w));
        types.push(2);
    }
    types.push(3);

    Ok(PreparedImage {
        patches_bf16,
        grid_h,
        grid_w,
        types,
        content_hash: content_hash(raw_bytes, cfg),
    })
}

/// Decode a `data:image/...;base64,...` URI, raw base64 string, or local
/// `file://` path into raw image bytes.
pub fn decode_data_uri_or_base64(input: &str) -> Result<Vec<u8>> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(TokenizerError::Vision(
            "empty image input".to_string(),
        ));
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(TokenizerError::Vision(format!(
            "remote image URLs are not supported (expected data URI, base64, or file://): {}",
            trimmed.chars().take(120).collect::<String>()
        )));
    }
    if let Some(rest) = trimmed.strip_prefix("file://") {
        let path_str = if let Some(path) = rest.strip_prefix("localhost/") {
            format!("/{path}")
        } else {
            percent_decode(rest)?
        };
        let path = PathBuf::from(path_str);
        return std::fs::read(&path).map_err(|source| TokenizerError::Io { path, source });
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err(TokenizerError::Vision(
                "malformed data URI: missing ',' separator".to_string(),
            ));
        };
        let meta_lower = meta.to_ascii_lowercase();
        if !meta_lower.split(';').any(|part| part == "base64") {
            return Err(TokenizerError::Vision(
                "unsupported data URI encoding (expected ';base64')".to_string(),
            ));
        }
        return decode_base64_payload(payload);
    }
    // Also accept a plain local filesystem path for convenience.
    let plain_path = PathBuf::from(trimmed);
    if plain_path.is_file() {
        return std::fs::read(&plain_path).map_err(|source| TokenizerError::Io {
            path: plain_path,
            source,
        });
    }
    decode_base64_payload(trimmed)
}

/// Extract the media type from a `data:` URI (if present).
pub fn data_uri_media_type(input: &str) -> Option<String> {
    let rest = input.trim().strip_prefix("data:")?;
    let (meta, _) = rest.split_once(',')?;
    let media = meta.split(';').next().unwrap_or("").trim();
    if media.is_empty() || !media.contains('/') {
        None
    } else {
        Some(media.to_string())
    }
}

fn decode_base64_payload(payload: &str) -> Result<Vec<u8>> {
    use base64::Engine as _;
    use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};

    let cleaned: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if cleaned.is_empty() {
        return Err(TokenizerError::Vision(
            "empty base64 image payload".to_string(),
        ));
    }
    for engine in [&STANDARD, &STANDARD_NO_PAD, &URL_SAFE, &URL_SAFE_NO_PAD] {
        if let Ok(bytes) = engine.decode(cleaned.as_bytes()) {
            return Ok(bytes);
        }
    }
    Err(TokenizerError::Vision(
        "invalid base64 image payload".to_string(),
    ))
}

fn percent_decode(input: &str) -> Result<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(TokenizerError::Vision(
                    "malformed percent-encoding in file:// path".to_string(),
                ));
            }
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            let (Some(hi), Some(lo)) = (hi, lo) else {
                return Err(TokenizerError::Vision(
                    "malformed percent-encoding in file:// path".to_string(),
                ));
            };
            out.push((hi * 16 + lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| {
        TokenizerError::Vision("file:// path is not valid UTF-8".to_string())
    })
}

/// Expand each `image_token_id` in `token_ids` into `images[i].types.len()`
/// copies and return `(expanded_ids, spans)` where each span is
/// `(start_index, len)`.
pub fn expand_image_tokens(
    token_ids: &[u32],
    images: &[PreparedImage],
    image_token_id: u32,
) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
    let placeholder_count = token_ids
        .iter()
        .filter(|&&id| id == image_token_id)
        .count();
    if placeholder_count != images.len() {
        return Err(TokenizerError::Vision(format!(
            "image placeholder count {placeholder_count} does not match image count {}",
            images.len()
        )));
    }

    let extra: usize = images
        .iter()
        .map(|img| img.types.len().saturating_sub(1))
        .sum();
    let mut expanded = Vec::with_capacity(token_ids.len().saturating_add(extra));
    let mut spans = Vec::with_capacity(images.len());
    let mut image_index = 0usize;
    for &token in token_ids {
        if token != image_token_id {
            expanded.push(token);
            continue;
        }
        let image = &images[image_index];
        image_index += 1;
        let len = image.types.len();
        spans.push((expanded.len(), len));
        expanded.extend(std::iter::repeat_n(token, len));
    }
    Ok((expanded, spans))
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use std::io::Cursor;

    fn encode_png(image: &RgbImage) -> Vec<u8> {
        let mut bytes = Vec::new();
        DynamicImage::ImageRgb8(image.clone())
            .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
            .expect("encode PNG");
        bytes
    }

    fn encode_png_rgba(image: &image::RgbaImage) -> Vec<u8> {
        let mut bytes = Vec::new();
        DynamicImage::ImageRgba8(image.clone())
            .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
            .expect("encode RGBA PNG");
        bytes
    }

    #[test]
    fn plan_image_grid_matches_reference() {
        let cfg = VisionPreprocessConfig::default();
        let cases: &[(usize, usize, (usize, usize, usize, usize))] = &[
            (512, 512, (13, 13, 546, 546)),
            (1024, 1024, (25, 25, 1036, 1036)),
            (2000, 300, (8, 48, 308, 2002)),
            (300, 2000, (48, 8, 2002, 308)),
            (64, 64, (13, 13, 546, 546)),
            (4096, 3072, (27, 36, 1134, 1512)),
            (127, 127, (13, 13, 546, 546)),
            (100, 50, (10, 19, 392, 770)),
            (1, 1, (13, 13, 546, 546)),
            (20000, 10, (1, 580, 14, 24332)),
            (10, 20000, (511, 1, 21462, 42)),
            (1000, 1000, (24, 24, 1008, 1008)),
            (1920, 1080, (23, 41, 966, 1708)),
        ];
        for &(w, h, expected) in cases {
            let got = plan_image_grid(w, h, &cfg);
            assert_eq!(got, expected, "plan_image_grid({w}, {h})");
            assert!(
                num_image_tokens(got.0, got.1) <= cfg.max_n_token,
                "token budget exceeded for {w}x{h}"
            );
        }
    }

    #[test]
    fn decode_and_prepare_solid_image_normalizes_and_types() {
        let cfg = VisionPreprocessConfig::default();
        let img = RgbImage::from_pixel(32, 32, Rgb([255, 0, 0]));
        let png = encode_png(&img);
        let prepared = decode_and_prepare_image(&png, &cfg).expect("prepare");

        assert_eq!((prepared.grid_h, prepared.grid_w), (39, 39));
        assert_eq!(
            prepared.patches_bf16.len(),
            39 * 39 * 3 * 14 * 14
        );
        // types = [0] + ([1]*13 + [2])*13 + [3]
        assert_eq!(prepared.types.len(), 13 * (13 + 1) + 2);
        assert_eq!(prepared.types[0], 0);
        for row in 0..13 {
            let base = 1 + row * 14;
            assert!(prepared.types[base..base + 13].iter().all(|&t| t == 1));
            assert_eq!(prepared.types[base + 13], 2);
        }
        assert_eq!(*prepared.types.last().unwrap(), 3);

        // Every patch pixel is pure red: R = +1.0, G/B = -1.0 in BF16.
        for chunk in prepared.patches_bf16.chunks_exact(3 * 14 * 14) {
            let channel_len = 14 * 14;
            assert!(chunk[..channel_len].iter().all(|&b| b == bf16::from_f32(1.0).to_bits()));
            assert!(
                chunk[channel_len..2 * channel_len]
                    .iter()
                    .all(|&b| b == bf16::from_f32(-1.0).to_bits())
            );
            assert!(
                chunk[2 * channel_len..]
                    .iter()
                    .all(|&b| b == bf16::from_f32(-1.0).to_bits())
            );
        }
    }

    #[test]
    fn decode_and_prepare_gradient_patches_and_bf16_range() {
        let cfg = VisionPreprocessConfig::default();
        let mut img = RgbImage::new(48, 24);
        for (x, y, pixel) in img.enumerate_pixels_mut() {
            *pixel = Rgb([
                ((x * 5) % 256) as u8,
                ((y * 9) % 256) as u8,
                (((x + y) * 3) % 256) as u8,
            ]);
        }
        let png = encode_png(&img);
        let prepared = decode_and_prepare_image(&png, &cfg).expect("prepare");
        assert_eq!((prepared.grid_h, prepared.grid_w), (28, 55));
        assert_eq!(prepared.types.len(), 202);
        assert_eq!(prepared.patches_bf16.len(), 1540 * 3 * 14 * 14);
        for &bits in &prepared.patches_bf16 {
            let v = bf16::from_bits(bits).to_f32();
            assert!(v.is_finite());
            assert!((-1.0..=1.0).contains(&v), "bf16 value out of range: {v}");
        }
        // Exact PIL/oMLX reference checksum for this deterministic gradient
        // (Pillow 13.0.0 BICUBIC resize + ImageOps.pad + NumPy float32).
        let mut fnv = 0xcbf2_9ce4_8422_2325u64;
        for &bits in &prepared.patches_bf16 {
            fnv ^= u64::from(bits);
            fnv = fnv.wrapping_mul(0x0000_0100_0000_01b3);
        }
        assert_eq!(fnv, 0x74a8_a721_dd03_ca54, "patch bits differ from PIL reference");
    }

    #[test]
    fn transparent_png_composites_onto_white() {
        let cfg = VisionPreprocessConfig::default();
        // Fully transparent black -> white (1.0, 1.0, 1.0).
        let transparent = image::RgbaImage::from_pixel(16, 16, image::Rgba([0, 0, 0, 0]));
        let png = encode_png_rgba(&transparent);
        let prepared = decode_and_prepare_image(&png, &cfg).expect("prepare");
        let white = bf16::from_f32(1.0).to_bits();
        assert!(prepared.patches_bf16.iter().all(|&b| b == white));

        // Half-transparent red over white: round((255*128 + 255*127)/255) = 255,
        // green/blue: round(0 + 255*127 / 255) = 127.
        let semi = image::RgbaImage::from_pixel(16, 16, image::Rgba([255, 0, 0, 128]));
        let png = encode_png_rgba(&semi);
        let prepared = decode_and_prepare_image(&png, &cfg).expect("prepare");
        let expected_r = bf16::from_f32(((255.0f32) / 127.5) - 1.0).to_bits();
        let expected_g = bf16::from_f32((127.0f32 / 255.0 - 0.5) / 0.5).to_bits();
        let channel_len = 14 * 14;
        for chunk in prepared.patches_bf16.chunks_exact(3 * channel_len) {
            assert!(chunk[..channel_len].iter().all(|&b| b == expected_r));
            assert!(chunk[channel_len..2 * channel_len].iter().all(|&b| b == expected_g));
            assert!(chunk[2 * channel_len..].iter().all(|&b| b == expected_g));
        }
    }

    #[test]
    fn content_hash_is_deterministic_and_geometry_sensitive() {
        let cfg = VisionPreprocessConfig::default();
        let img = RgbImage::from_pixel(16, 16, Rgb([10, 20, 30]));
        let png = encode_png(&img);
        let a = decode_and_prepare_image(&png, &cfg).unwrap();
        let b = decode_and_prepare_image(&png, &cfg).unwrap();
        assert_eq!(a.content_hash, b.content_hash);
        assert_eq!(a, b);

        let mut other = RgbImage::from_pixel(16, 16, Rgb([10, 20, 31]));
        other.put_pixel(0, 0, Rgb([200, 100, 50]));
        let other_png = encode_png(&other);
        let c = decode_and_prepare_image(&other_png, &cfg).unwrap();
        assert_ne!(a.content_hash, c.content_hash);

        let mut cfg2 = cfg.clone();
        cfg2.patch_size = 16;
        let d = decode_and_prepare_image(&png, &cfg2).unwrap();
        assert_ne!(a.content_hash, d.content_hash);
    }

    #[test]
    fn expand_image_tokens_exact_spans() {
        let image_a = PreparedImage {
            patches_bf16: Vec::new(),
            grid_h: 1,
            grid_w: 1,
            types: vec![0, 1, 2, 3],
            content_hash: 1,
        };
        let image_b = PreparedImage {
            patches_bf16: Vec::new(),
            grid_h: 1,
            grid_w: 1,
            types: vec![0, 1, 1, 2, 2, 3],
            content_hash: 2,
        };
        let ids = [10, 129_264, 11, 129_264, 12];
        let (expanded, spans) =
            expand_image_tokens(&ids, &[image_a, image_b], 129_264).unwrap();
        assert_eq!(spans, vec![(1, 4), (6, 6)]);
        assert_eq!(
            expanded,
            vec![10, 129_264, 129_264, 129_264, 129_264, 11, 129_264, 129_264, 129_264, 129_264, 129_264, 129_264, 12]
        );

        let err = expand_image_tokens(&ids, &[PreparedImage {
            patches_bf16: Vec::new(),
            grid_h: 1,
            grid_w: 1,
            types: vec![0, 1, 2, 3],
            content_hash: 3,
        }], 129_264);
        assert!(err.is_err());
    }

    #[test]
    fn decode_data_uri_base64_and_file() {
        let img = RgbImage::from_pixel(2, 2, Rgb([1, 2, 3]));
        let png = encode_png(&img);

        let data_uri = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&png)
        );
        assert_eq!(decode_data_uri_or_base64(&data_uri).unwrap(), png);
        assert_eq!(
            data_uri_media_type(&data_uri).as_deref(),
            Some("image/png")
        );

        let raw_b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        assert_eq!(decode_data_uri_or_base64(&raw_b64).unwrap(), png);
        assert!(decode_data_uri_or_base64("https://example.com/a.png").is_err());
        assert!(decode_data_uri_or_base64("").is_err());

        let path = std::env::temp_dir().join(format!(
            "bf_vision_test_{}.png",
            std::process::id()
        ));
        std::fs::write(&path, &png).unwrap();
        let file_uri = format!("file://{}", path.display());
        assert_eq!(decode_data_uri_or_base64(&file_uri).unwrap(), png);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn sanitize_placeholders_matches_encoding_py() {
        let text = format!("see {IMAGE_PLACEHOLDER} and {IMAGE_PLACEHOLDER}");
        assert_eq!(sanitize_image_placeholders(&text), "see [image] and [image]");
        assert_eq!(sanitize_image_placeholders("plain [image] text"), "plain [image] text");
    }
}
