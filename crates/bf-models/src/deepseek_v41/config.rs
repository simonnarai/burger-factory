//! DeepSeek-V4.1 vision configuration and top-level config helpers.
//!
//! `DeepSeekV41VisionConfig` mirrors the top-level `vision_config` object in
//! `config.json`. `DeepSeekV41Config` in `bf-weights` owns the text config; the
//! helpers here parse the optional vision block alongside it without changing
//! the text config schema.

use std::path::Path;

use anyhow::{Context, Result};
use bf_tokenizer::VisionPreprocessConfig;
use serde::{Deserialize, Serialize};

/// Default `image_token_id` when the checkpoint does not specify one.
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 129_264;

/// Vision tower configuration (`config.json` -> `vision_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeepSeekV41VisionConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub rope_theta: f64,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    #[serde(default)]
    pub max_wh_ratio: Option<f64>,
}

fn default_model_type() -> String {
    "deepseek_v41_vision".to_string()
}

impl Default for DeepSeekV41VisionConfig {
    fn default() -> Self {
        Self {
            model_type: default_model_type(),
            num_hidden_layers: 32,
            hidden_size: 1024,
            num_attention_heads: 16,
            intermediate_size: 2816,
            patch_size: 14,
            rope_theta: 10_000.0,
            downsample_ratio: 3,
            max_image_tokens: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
        }
    }
}

impl DeepSeekV41VisionConfig {
    /// Vision head dimension (`hidden_size / num_attention_heads`).
    pub fn head_dim(&self) -> usize {
        if self.num_attention_heads == 0 {
            0
        } else {
            self.hidden_size / self.num_attention_heads
        }
    }

    /// Number of BF16 values in one flattened RGB patch
    /// (`3 * patch_size * patch_size`).
    pub fn patch_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    /// Aligned token grid `(out_h, out_w)` for a patch grid `(n_h, n_w)`.
    pub fn aligned_grid(&self, n_h: usize, n_w: usize) -> (usize, usize) {
        let ratio = self.downsample_ratio.max(1);
        (n_h.div_ceil(ratio), n_w.div_ceil(ratio))
    }

    /// Convert this checkpoint vision configuration into the exact image
    /// preprocessing geometry expected by the DeepSeek-V4.1 processor.
    pub fn preprocess_config(&self, image_token_id: u32) -> VisionPreprocessConfig {
        VisionPreprocessConfig {
            patch_size: self.patch_size,
            downsample_ratio: self.downsample_ratio,
            max_n_token: self.max_image_tokens,
            min_pixels: self.min_pixels,
            max_wh_ratio: self.max_wh_ratio,
            image_token_id,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct VisionTopLevelFields {
    #[serde(default)]
    vision_config: Option<DeepSeekV41VisionConfig>,
    #[serde(default)]
    image_token_id: Option<u32>,
}

/// Parse the top-level `vision_config` and `image_token_id` fields from
/// `<dir>/config.json`. Returns `(None, None)` when the file has neither.
pub fn parse_top_level_vision_fields(
    dir: &Path,
) -> Result<(Option<DeepSeekV41VisionConfig>, Option<u32>)> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path)
        .with_context(|| format!("reading `{}`", path.display()))?;
    let fields: VisionTopLevelFields = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing `{}`", path.display()))?;
    Ok((fields.vision_config, fields.image_token_id))
}

/// Load the optional `vision_config` from `<dir>/config.json`.
pub fn load_vision_config(dir: &Path) -> Result<Option<DeepSeekV41VisionConfig>> {
    Ok(parse_top_level_vision_fields(dir)?.0)
}

/// Load the effective `image_token_id`, defaulting to [`DEFAULT_IMAGE_TOKEN_ID`].
pub fn load_image_token_id(dir: &Path) -> Result<u32> {
    let (_, id) = parse_top_level_vision_fields(dir)?;
    Ok(id.unwrap_or(DEFAULT_IMAGE_TOKEN_ID))
}

/// Load the full image preprocessing configuration for a checkpoint, or
/// `None` when the checkpoint has no `vision_config`.
pub fn load_vision_preprocess_config(
    dir: &Path,
) -> Result<Option<VisionPreprocessConfig>> {
    let (vision, image_token_id) = parse_top_level_vision_fields(dir)?;
    Ok(vision.map(|cfg| {
        cfg.preprocess_config(image_token_id.unwrap_or(DEFAULT_IMAGE_TOKEN_ID))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_config_defaults_match_checkpoint_shape() {
        let cfg = DeepSeekV41VisionConfig::default();
        assert_eq!(cfg.num_hidden_layers, 32);
        assert_eq!(cfg.hidden_size, 1024);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.intermediate_size, 2816);
        assert_eq!(cfg.patch_size, 14);
        assert_eq!(cfg.rope_theta, 10_000.0);
        assert_eq!(cfg.downsample_ratio, 3);
        assert_eq!(cfg.max_image_tokens, 1024);
        assert_eq!(cfg.min_pixels, 295_936);
        assert_eq!(cfg.max_wh_ratio, None);
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.patch_dim(), 588);
        assert_eq!(cfg.aligned_grid(12, 12), (4, 4));
        assert_eq!(cfg.aligned_grid(10, 11), (4, 4));
    }

    #[test]
    fn parses_vision_block_and_image_token_id() {
        let json = serde_json::json!({
            "image_token_id": 129264,
            "vision_config": {
                "model_type": "deepseek_v41_vision",
                "num_hidden_layers": 32,
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "intermediate_size": 2816,
                "patch_size": 14,
                "rope_theta": 10000,
                "downsample_ratio": 3,
                "max_image_tokens": 1024,
                "min_pixels": 295936,
                "max_wh_ratio": null
            }
        });
        let cfg: DeepSeekV41VisionConfig =
            serde_json::from_value(json["vision_config"].clone()).unwrap();
        assert_eq!(cfg, DeepSeekV41VisionConfig::default());
        let fields: VisionTopLevelFields = serde_json::from_value(json).unwrap();
        assert_eq!(fields.image_token_id, Some(129_264));
        assert_eq!(fields.vision_config, Some(cfg));
    }
}
