//! Serde parser for DeepSeek V4.1 `config.json`.

use crate::{Result, WeightsError};
use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

fn default_group_size() -> usize {
    32
}

fn default_engram_mode() -> String {
    "mxfp8".to_string()
}

fn deserialize_opt_token_id<'de, D>(deserializer: D) -> std::result::Result<Option<u32>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    let Some(value) = value else {
        return Ok(None);
    };
    match value {
        serde_json::Value::Number(number) => number
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .map(Some)
            .ok_or_else(|| de::Error::custom("token id must be a non-negative u32")),
        serde_json::Value::Array(items) => {
            let Some(first) = items.into_iter().next() else {
                return Ok(None);
            };
            match first {
                serde_json::Value::Number(number) => number
                    .as_u64()
                    .and_then(|value| u32::try_from(value).ok())
                    .map(Some)
                    .ok_or_else(|| de::Error::custom("token id must be a non-negative u32")),
                _ => Err(de::Error::custom("token id array must contain integers")),
            }
        }
        _ => Err(de::Error::custom(
            "token id must be an integer, an array of integers, or null",
        )),
    }
}

/// Top-level DeepSeek V4.1 checkpoint configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeepSeekV41Config {
    #[serde(default, deserialize_with = "deserialize_opt_token_id")]
    pub bos_token_id: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_opt_token_id")]
    pub eos_token_id: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_opt_token_id")]
    pub pad_token_id: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_opt_token_id")]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub text_config: DeepSeekV41TextConfig,
    #[serde(default)]
    pub omlx_deepseek_v41: Option<OmlxDeepSeekMeta>,
}

impl Default for DeepSeekV41Config {
    fn default() -> Self {
        Self {
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
            image_token_id: None,
            text_config: DeepSeekV41TextConfig::default(),
            omlx_deepseek_v41: None,
        }
    }
}

impl DeepSeekV41Config {
    /// Read and parse `<dir>/config.json`.
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let bytes = fs::read(&path).map_err(|source| WeightsError::Io {
            path: path.clone(),
            source,
        })?;
        serde_json::from_slice(&bytes).map_err(|source| WeightsError::ConfigJson { path, source })
    }
}

/// YaRN RoPE scaling parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RopeScalingConfig {
    #[serde(alias = "type")]
    pub rope_type: String,
    pub factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub original_max_position_embeddings: usize,
    #[serde(default)]
    pub mscale: Option<f64>,
    #[serde(default)]
    pub mscale_all_dim: Option<f64>,
    #[serde(default)]
    pub attention_factor: Option<f64>,
}

impl Default for RopeScalingConfig {
    fn default() -> Self {
        Self {
            rope_type: "yarn".to_string(),
            factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original_max_position_embeddings: 65536,
            mscale: None,
            mscale_all_dim: None,
            attention_factor: None,
        }
    }
}

/// DeepSeek V4.1 language-model configuration (`config.json` -> `text_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeepSeekV41TextConfig {
    pub vocab_size: usize,
    #[serde(alias = "dim")]
    pub hidden_size: usize,
    #[serde(alias = "moe_inter_dim")]
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(alias = "rope_head_dim")]
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub rms_norm_eps: f32,
    pub swiglu_limit: f32,
    pub rope_theta: f64,
    pub rope_scaling: RopeScalingConfig,
    pub compress_rope_theta: f64,

    // MoE routing.
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    #[serde(alias = "n_activated_experts")]
    pub num_experts_per_tok: usize,
    pub scoring_func: String,
    pub topk_method: String,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,

    // Sparse / compressed MLA-DSA.
    pub sliding_window: usize,
    pub compress_ratios: Vec<i32>,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,

    // Hyper-connections.
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,

    // Engram (SSD-backed MXFP8).
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab_size: usize,

    // DSpark bundled MTP.
    pub num_nextn_predict_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,
}

impl Default for DeepSeekV41TextConfig {
    fn default() -> Self {
        Self {
            vocab_size: 129_280,
            hidden_size: 5120,
            moe_intermediate_size: 2304,
            num_hidden_layers: 40,
            num_attention_heads: 64,
            num_key_value_heads: 1,
            head_dim: 512,
            qk_rope_head_dim: 64,
            q_lora_rank: 1280,
            o_lora_rank: 1024,
            o_groups: 8,
            rms_norm_eps: 1e-20,
            swiglu_limit: 10.0,
            rope_theta: 10_000.0,
            rope_scaling: RopeScalingConfig::default(),
            compress_rope_theta: 160_000.0,
            n_routed_experts: 384,
            n_shared_experts: 1,
            num_experts_per_tok: 6,
            scoring_func: "sqrtsoftplus".to_string(),
            topk_method: "noaux_tc".to_string(),
            norm_topk_prob: true,
            routed_scaling_factor: 1.5,
            sliding_window: 128,
            compress_ratios: Vec::new(),
            kv_source_layer_ids: Vec::new(),
            index_source_layer_ids: Vec::new(),
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 512,
            candidate_source_layer_id: 20,
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            engram_layer_ids: Vec::new(),
            engram_num_embeddings: Vec::new(),
            engram_max_ngram_size: 4,
            engram_n_heads: 8,
            engram_head_dim: 256,
            engram_pad_token_id: 2,
            engram_compressed_vocab_size: 99_092,
            num_nextn_predict_layers: 3,
            dspark_block_size: 5,
            dspark_noise_token_id: 128_799,
            dspark_target_layer_ids: Vec::new(),
            dspark_markov_rank: 256,
            dspark_n_routed_experts: 128,
            dspark_num_experts_per_tok: 3,
        }
    }
}

/// oMLX-specific metadata stored under `omlx_deepseek_v41`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmlxDeepSeekMeta {
    pub quantized_modules: HashMap<String, QuantModuleSpec>,
    pub engram_tables: HashMap<String, EngramTableSpec>,
}

/// Per-module quantization descriptor from `omlx_deepseek_v41.quantized_modules`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantModuleSpec {
    pub bits: u8,
    pub mode: String,
    #[serde(default = "default_group_size")]
    pub group_size: usize,
}

/// SSD-backed Engram table descriptor from `omlx_deepseek_v41.engram_tables`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramTableSpec {
    pub weight_file: String,
    pub weight_key: String,
    pub scale_file: String,
    pub scale_key: String,
    #[serde(default = "default_group_size")]
    pub group_size: usize,
    #[serde(default = "default_engram_mode")]
    pub mode: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "bf_weights_cfg_{tag}_{}_{}",
                std::process::id(),
                NEXT_TMP.fetch_add(1, Ordering::SeqCst)
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn full_config_json() -> serde_json::Value {
        let compress_ratios: Vec<i32> = [0, 0]
            .into_iter()
            .chain(std::iter::repeat_n(2, 18))
            .chain(std::iter::repeat_n(1, 20))
            .chain([0, 0, 0])
            .collect();
        json!({
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "image_token_id": 128_815,
            "text_config": {
                "vocab_size": 129_280,
                "hidden_size": 5120,
                "moe_intermediate_size": 2304,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 1280,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "rms_norm_eps": 1e-20,
                "swiglu_limit": 10.0,
                "rope_theta": 10000.0,
                "rope_scaling": {
                    "type": "yarn",
                    "factor": 16.0,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0,
                    "original_max_position_embeddings": 65536
                },
                "compress_rope_theta": 160000.0,
                "n_routed_experts": 384,
                "n_shared_experts": 1,
                "num_experts_per_tok": 6,
                "scoring_func": "sqrtsoftplus",
                "topk_method": "noaux_tc",
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.5,
                "sliding_window": 128,
                "compress_ratios": compress_ratios,
                "kv_source_layer_ids": [2, 8, 14, 20],
                "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 512,
                "candidate_source_layer_id": 20,
                "candidate_topk_blocks": 2048,
                "candidate_block_size": 8,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6,
                "engram_layer_ids": [1, 14],
                "engram_num_embeddings": [384006168usize, 384016682usize],
                "engram_max_ngram_size": 4,
                "engram_n_heads": 8,
                "engram_head_dim": 256,
                "engram_pad_token_id": 2,
                "engram_compressed_vocab_size": 99092,
                "num_nextn_predict_layers": 3,
                "dspark_block_size": 5,
                "dspark_noise_token_id": 128799,
                "dspark_target_layer_ids": [37, 38, 39],
                "dspark_markov_rank": 256,
                "dspark_n_routed_experts": 128,
                "dspark_num_experts_per_tok": 3
            },
            "omlx_deepseek_v41": {
                "quantized_modules": {
                    "language_model.layers.0.attn.wq_a": {
                        "bits": 8,
                        "mode": "mxfp8",
                        "group_size": 32
                    },
                    "language_model.layers.0.ffn.experts.w1": {
                        "bits": 4,
                        "mode": "mxfp4"
                    }
                },
                "engram_tables": {
                    "language_model.layers.1.engram.embed": {
                        "weight_file": "engram-00001.safetensors",
                        "weight_key": "engram.weight",
                        "scale_file": "engram-00001.safetensors",
                        "scale_key": "engram.scale",
                        "group_size": 32,
                        "mode": "mxfp8"
                    }
                }
            }
        })
    }

    #[test]
    fn parses_full_config_and_meta() {
        let tmp = TempDir::new("full");
        fs::write(
            tmp.path.join("config.json"),
            serde_json::to_vec(&full_config_json()).unwrap(),
        )
        .unwrap();

        let cfg = DeepSeekV41Config::from_model_dir(&tmp.path).unwrap();
        assert_eq!(cfg.bos_token_id, Some(0));
        assert_eq!(cfg.eos_token_id, Some(1));
        assert_eq!(cfg.pad_token_id, Some(2));
        assert_eq!(cfg.image_token_id, Some(128_815));

        let text = &cfg.text_config;
        assert_eq!(text.vocab_size, 129_280);
        assert_eq!(text.hidden_size, 5120);
        assert_eq!(text.moe_intermediate_size, 2304);
        assert_eq!(text.num_hidden_layers, 40);
        assert_eq!(text.num_attention_heads, 64);
        assert_eq!(text.num_key_value_heads, 1);
        assert_eq!(text.head_dim, 512);
        assert_eq!(text.qk_rope_head_dim, 64);
        assert_eq!(text.q_lora_rank, 1280);
        assert_eq!(text.o_lora_rank, 1024);
        assert_eq!(text.o_groups, 8);
        assert_eq!(text.rms_norm_eps, 1e-20f32);
        assert_eq!(text.swiglu_limit, 10.0);
        assert_eq!(text.rope_theta, 10_000.0);
        assert_eq!(text.rope_scaling.rope_type, "yarn");
        assert_eq!(text.rope_scaling.factor, 16.0);
        assert_eq!(text.rope_scaling.beta_fast, 32.0);
        assert_eq!(text.rope_scaling.beta_slow, 1.0);
        assert_eq!(text.rope_scaling.original_max_position_embeddings, 65_536);
        assert_eq!(text.compress_rope_theta, 160_000.0);
        assert_eq!(text.n_routed_experts, 384);
        assert_eq!(text.n_shared_experts, 1);
        assert_eq!(text.num_experts_per_tok, 6);
        assert_eq!(text.scoring_func, "sqrtsoftplus");
        assert_eq!(text.topk_method, "noaux_tc");
        assert!(text.norm_topk_prob);
        assert_eq!(text.routed_scaling_factor, 1.5);
        assert_eq!(text.sliding_window, 128);
        assert_eq!(text.compress_ratios.len(), 43);
        assert_eq!(&text.compress_ratios[..3], &[0, 0, 2]);
        assert_eq!(&text.compress_ratios[20..23], &[1, 1, 1]);
        assert_eq!(text.kv_source_layer_ids, vec![2, 8, 14, 20]);
        assert_eq!(
            text.index_source_layer_ids,
            vec![2, 8, 14, 20, 24, 28, 32, 36]
        );
        assert_eq!(text.index_n_heads, 32);
        assert_eq!(text.index_head_dim, 128);
        assert_eq!(text.index_topk, 512);
        assert_eq!(text.candidate_source_layer_id, 20);
        assert_eq!(text.candidate_topk_blocks, 2048);
        assert_eq!(text.candidate_block_size, 8);
        assert_eq!(text.hc_mult, 4);
        assert_eq!(text.hc_sinkhorn_iters, 20);
        assert_eq!(text.hc_eps, 1e-6);
        assert_eq!(text.engram_layer_ids, vec![1, 14]);
        assert_eq!(
            text.engram_num_embeddings,
            vec![384_006_168, 384_016_682]
        );
        assert_eq!(text.engram_max_ngram_size, 4);
        assert_eq!(text.engram_n_heads, 8);
        assert_eq!(text.engram_head_dim, 256);
        assert_eq!(text.engram_pad_token_id, 2);
        assert_eq!(text.engram_compressed_vocab_size, 99_092);
        assert_eq!(text.num_nextn_predict_layers, 3);
        assert_eq!(text.dspark_block_size, 5);
        assert_eq!(text.dspark_noise_token_id, 128_799);
        assert_eq!(text.dspark_target_layer_ids, vec![37, 38, 39]);
        assert_eq!(text.dspark_markov_rank, 256);
        assert_eq!(text.dspark_n_routed_experts, 128);
        assert_eq!(text.dspark_num_experts_per_tok, 3);

        let meta = cfg.omlx_deepseek_v41.as_ref().unwrap();
        let wq_a = &meta.quantized_modules["language_model.layers.0.attn.wq_a"];
        assert_eq!(wq_a.bits, 8);
        assert_eq!(wq_a.mode, "mxfp8");
        assert_eq!(wq_a.group_size, 32);
        let w1 = &meta.quantized_modules["language_model.layers.0.ffn.experts.w1"];
        assert_eq!(w1.bits, 4);
        assert_eq!(w1.mode, "mxfp4");
        assert_eq!(w1.group_size, 32, "group_size defaults to 32");
        let engram = &meta.engram_tables["language_model.layers.1.engram.embed"];
        assert_eq!(engram.weight_file, "engram-00001.safetensors");
        assert_eq!(engram.weight_key, "engram.weight");
        assert_eq!(engram.scale_file, "engram-00001.safetensors");
        assert_eq!(engram.scale_key, "engram.scale");
        assert_eq!(engram.group_size, 32);
        assert_eq!(engram.mode, "mxfp8");
    }

    #[test]
    fn optional_fields_and_empty_meta_use_defaults() {
        let tmp = TempDir::new("partial");
        fs::write(
            tmp.path.join("config.json"),
            serde_json::to_vec(&json!({
                "eos_token_id": [1, 2],
                "text_config": {
                    "dim": 256,
                    "rope_head_dim": 32,
                    "n_activated_experts": 2
                },
                "omlx_deepseek_v41": {}
            }))
            .unwrap(),
        )
        .unwrap();

        let cfg = DeepSeekV41Config::from_model_dir(&tmp.path).unwrap();
        assert_eq!(cfg.bos_token_id, None);
        assert_eq!(cfg.eos_token_id, Some(1));
        assert_eq!(cfg.pad_token_id, None);
        assert_eq!(cfg.image_token_id, None);
        assert_eq!(cfg.text_config.hidden_size, 256);
        assert_eq!(cfg.text_config.qk_rope_head_dim, 32);
        assert_eq!(cfg.text_config.num_experts_per_tok, 2);
        assert_eq!(cfg.text_config.num_hidden_layers, 40);
        assert_eq!(cfg.text_config.rope_scaling.rope_type, "yarn");
        let meta = cfg.omlx_deepseek_v41.unwrap();
        assert!(meta.quantized_modules.is_empty());
        assert!(meta.engram_tables.is_empty());
    }

    #[test]
    fn missing_meta_is_none_and_bad_json_errors() {
        let tmp = TempDir::new("errors");
        fs::write(
            tmp.path.join("config.json"),
            br#"{"bos_token_id": 7, "text_config": {}}"#,
        )
        .unwrap();
        let cfg = DeepSeekV41Config::from_model_dir(&tmp.path).unwrap();
        assert_eq!(cfg.bos_token_id, Some(7));
        assert!(cfg.omlx_deepseek_v41.is_none());

        fs::write(tmp.path.join("config.json"), b"{not json").unwrap();
        let err = DeepSeekV41Config::from_model_dir(&tmp.path).unwrap_err();
        assert!(matches!(err, WeightsError::ConfigJson { .. }));

        let missing = tmp.path.join("missing");
        let err = DeepSeekV41Config::from_model_dir(&missing).unwrap_err();
        assert!(matches!(err, WeightsError::Io { .. }));
    }
}
