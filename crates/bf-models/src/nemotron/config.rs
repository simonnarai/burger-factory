//! Nemotron-3.5-Transcribe checkpoint configuration parser.
//!
//! Mirrors NVIDIA's consolidated `nemotron_transcribe` `config.json` layout
//! (inline `llm_config`, `pe_encoder_config`, `perception`, optional `mtp`,
//! optional `ctc_timestamps`, and optional ModelOpt `hf_quant_config.json`
//! sidecar), including NeMo's tagged non-finite float encoding such as
//! `{"__float__": "Infinity"}`.

use std::fmt;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Log-zero guard used by NeMo's log-mel preprocessor (`2^-24`).
pub const DEFAULT_LOG_ZERO_GUARD: f64 = 1.0 / ((1u32 << 24) as f64);

/// Hybrid layer block kinds in Nemotron-H backbones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockType {
    /// Mamba-2 / linear-attention mixer (`'M'`).
    Mamba,
    /// Full causal self-attention mixer (`'*'`).
    Attention,
    /// Mixture-of-Experts FFN (`'E'`).
    Moe,
    /// Dense ReLU² MLP (`'-'`).
    Mlp,
}

impl BlockType {
    /// Single-character hybrid override pattern code.
    pub fn as_char(self) -> char {
        match self {
            BlockType::Mamba => 'M',
            BlockType::Attention => '*',
            BlockType::Moe => 'E',
            BlockType::Mlp => '-',
        }
    }

    /// Parse a single-character hybrid override pattern code.
    pub fn from_char(c: char) -> Result<Self> {
        match c {
            'M' => Ok(BlockType::Mamba),
            '*' => Ok(BlockType::Attention),
            'E' => Ok(BlockType::Moe),
            '-' => Ok(BlockType::Mlp),
            other => bail!("unsupported Nemotron-H block code: {other:?}"),
        }
    }

    /// Map a HuggingFace/NeMo `layers_block_type` string to [`BlockType`].
    pub fn from_layer_name(name: &str) -> Result<Self> {
        match name {
            "mamba" | "linear_attention" => Ok(BlockType::Mamba),
            "attention" | "full_attention" => Ok(BlockType::Attention),
            "moe" => Ok(BlockType::Moe),
            "mlp" => Ok(BlockType::Mlp),
            other => bail!("unsupported Nemotron-H layer block type: {other:?}"),
        }
    }
}

impl fmt::Display for BlockType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_char())
    }
}

/// Parse a NeMo float value that may be numeric or `{"__float__": "Infinity"}`.
pub fn parse_nemo_float(value: &Value, field_name: &str) -> Result<f64> {
    match value {
        Value::Number(n) => n
            .as_f64()
            .with_context(|| format!("invalid numeric float for `{field_name}`: {n}")),
        Value::Object(map) if map.len() == 1 && map.contains_key("__float__") => {
            let s = map["__float__"].as_str().with_context(|| {
                format!("expected string in `{field_name}.__float__`, got {:?}", map["__float__"])
            })?;
            match s {
                "Infinity" | "+Infinity" | "inf" | "+inf" => Ok(f64::INFINITY),
                "-Infinity" | "-inf" => Ok(f64::NEG_INFINITY),
                "NaN" | "nan" => Ok(f64::NAN),
                other => other
                    .parse::<f64>()
                    .with_context(|| format!("invalid tagged float for `{field_name}`: {other:?}")),
            }
        }
        other => bail!("expected float or NeMo tagged float for `{field_name}`, got {other}"),
    }
}

/// Parse `time_step_limit`, defaulting to `(0.0, +inf)` when absent or null.
pub fn parse_time_step_limit(value: Option<&Value>) -> Result<(f64, f64)> {
    let Some(val) = value else {
        return Ok((0.0, f64::INFINITY));
    };
    if val.is_null() {
        return Ok((0.0, f64::INFINITY));
    }
    let arr = val
        .as_array()
        .with_context(|| format!("expected 2-element array for `time_step_limit`, got {val}"))?;
    if arr.len() != 2 {
        bail!("expected 2 elements in `time_step_limit`, got {}", arr.len());
    }
    let lo = parse_nemo_float(&arr[0], "time_step_limit[0]")?;
    let hi = parse_nemo_float(&arr[1], "time_step_limit[1]")?;
    Ok((lo, hi))
}

/// Language model backbone configuration (`config.json` -> `llm_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NemotronHConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub attention_bias: bool,
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub mamba_proj_bias: bool,
    pub ssm_state_size: usize,
    pub conv_kernel: usize,
    pub n_groups: usize,
    pub mlp_bias: bool,
    pub layer_norm_epsilon: f64,
    pub use_bias: bool,
    pub use_conv_bias: bool,
    pub hybrid_override_pattern: Vec<BlockType>,
    pub layers_block_type: Option<Vec<String>>,
    pub head_dim: Option<usize>,
    pub moe_intermediate_size: Option<usize>,
    pub moe_shared_expert_intermediate_size: Option<usize>,
    pub moe_latent_size: Option<usize>,
    pub n_group: Option<usize>,
    pub n_routed_experts: Option<usize>,
    pub n_shared_experts: Option<usize>,
    pub topk_group: Option<usize>,
    pub num_experts_per_tok: Option<usize>,
    pub norm_topk_prob: Option<bool>,
    pub routed_scaling_factor: Option<f64>,
    pub time_step_limit: (f64, f64),
    pub time_step_min: Option<f64>,
    pub time_step_max: Option<f64>,
    #[serde(default)]
    pub quantization_config: Option<Value>,
}

impl NemotronHConfig {
    /// Parse a [`NemotronHConfig`] from a JSON object, supporting both
    /// `hybrid_override_pattern` and `layers_block_type` plus NeMo tagged floats.
    pub fn from_value(value: &Value) -> Result<Self> {
        let obj = value
            .as_object()
            .context("expected JSON object for `llm_config`")?;

        let model_type = get_req_str(obj, "model_type", "llm_config")?;
        if model_type != "nemotron_h" {
            bail!("Only the Nemotron-H speech language backbone is supported (got {model_type:?})");
        }

        let layers_block_type = match obj.get("layers_block_type") {
            Some(v) if !v.is_null() => Some(
                v.as_array()
                    .context("`llm_config.layers_block_type` must be an array")?
                    .iter()
                    .map(|elem| {
                        elem.as_str()
                            .map(str::to_string)
                            .context("`llm_config.layers_block_type` entries must be strings")
                    })
                    .collect::<Result<Vec<_>>>()?,
            ),
            _ => None,
        };

        let hybrid_override_pattern = if let Some(pat) = obj.get("hybrid_override_pattern") {
            if pat.is_null() {
                parse_block_types_from_names(layers_block_type.as_deref())?
            } else if let Some(s) = pat.as_str() {
                s.chars()
                    .map(BlockType::from_char)
                    .collect::<Result<Vec<_>>>()?
            } else if let Some(arr) = pat.as_array() {
                arr.iter()
                    .map(|elem| {
                        let s = elem.as_str().context(
                            "`llm_config.hybrid_override_pattern` entries must be strings",
                        )?;
                        let mut chars = s.chars();
                        let c = chars.next().context("empty block code")?;
                        if chars.next().is_some() {
                            BlockType::from_layer_name(s)
                        } else {
                            BlockType::from_char(c)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                bail!("`llm_config.hybrid_override_pattern` must be an array or string");
            }
        } else {
            parse_block_types_from_names(layers_block_type.as_deref())?
        };

        let num_hidden_layers = if !hybrid_override_pattern.is_empty() {
            hybrid_override_pattern.len()
        } else {
            get_req_usize(obj, "num_hidden_layers", "llm_config")?
        };

        let time_step_limit = parse_time_step_limit(obj.get("time_step_limit"))?;
        let use_bias = get_opt_bool(obj, "use_bias").unwrap_or(false);

        Ok(Self {
            model_type,
            vocab_size: get_req_usize(obj, "vocab_size", "llm_config")?,
            hidden_size: get_req_usize(obj, "hidden_size", "llm_config")?,
            intermediate_size: get_opt_usize(obj, "intermediate_size").unwrap_or(0),
            num_hidden_layers,
            max_position_embeddings: get_opt_usize(obj, "max_position_embeddings").unwrap_or(0),
            num_attention_heads: get_req_usize(obj, "num_attention_heads", "llm_config")?,
            num_key_value_heads: get_req_usize(obj, "num_key_value_heads", "llm_config")?,
            attention_bias: get_opt_bool(obj, "attention_bias").unwrap_or(use_bias),
            mamba_num_heads: get_req_usize(obj, "mamba_num_heads", "llm_config")?,
            mamba_head_dim: get_req_usize(obj, "mamba_head_dim", "llm_config")?,
            mamba_proj_bias: get_opt_bool(obj, "mamba_proj_bias").unwrap_or(use_bias),
            ssm_state_size: get_req_usize(obj, "ssm_state_size", "llm_config")?,
            conv_kernel: get_req_usize(obj, "conv_kernel", "llm_config")?,
            n_groups: get_req_usize(obj, "n_groups", "llm_config")?,
            mlp_bias: get_opt_bool(obj, "mlp_bias").unwrap_or(use_bias),
            layer_norm_epsilon: get_opt_f64(obj, "layer_norm_epsilon")
                .or_else(|| get_opt_f64(obj, "rms_norm_eps"))
                .unwrap_or(1e-5),
            use_bias,
            use_conv_bias: get_opt_bool(obj, "use_conv_bias").unwrap_or(true),
            hybrid_override_pattern,
            layers_block_type,
            head_dim: get_opt_usize(obj, "head_dim"),
            moe_intermediate_size: get_opt_usize(obj, "moe_intermediate_size"),
            moe_shared_expert_intermediate_size: get_opt_usize(
                obj,
                "moe_shared_expert_intermediate_size",
            ),
            moe_latent_size: get_opt_usize(obj, "moe_latent_size"),
            n_group: get_opt_usize(obj, "n_group"),
            n_routed_experts: get_opt_usize(obj, "n_routed_experts"),
            n_shared_experts: get_opt_usize(obj, "n_shared_experts"),
            topk_group: get_opt_usize(obj, "topk_group"),
            num_experts_per_tok: get_opt_usize(obj, "num_experts_per_tok"),
            norm_topk_prob: get_opt_bool(obj, "norm_topk_prob"),
            routed_scaling_factor: get_opt_f64(obj, "routed_scaling_factor"),
            time_step_limit,
            time_step_min: get_opt_f64(obj, "time_step_min"),
            time_step_max: get_opt_f64(obj, "time_step_max"),
            quantization_config: obj
                .get("quantization_config")
                .filter(|v| !v.is_null())
                .cloned(),
        })
    }

    /// Attention head dimension (`head_dim` if set, else `hidden_size / num_attention_heads`).
    pub fn effective_head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    /// Mamba-2 inner width (`mamba_num_heads * mamba_head_dim`).
    pub fn mamba_intermediate_size(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    /// Mamba-2 depthwise conv1d channel width (`d_inner + 2 * n_groups * ssm_state_size`).
    pub fn mamba_conv_dim(&self) -> usize {
        self.mamba_intermediate_size() + 2 * self.n_groups * self.ssm_state_size
    }

    /// Mamba-2 `in_proj` output width (`d_inner + conv_dim + mamba_num_heads`).
    pub fn mamba_in_proj_size(&self) -> usize {
        self.mamba_intermediate_size() + self.mamba_conv_dim() + self.mamba_num_heads
    }
}

fn parse_block_types_from_names(names: Option<&[String]>) -> Result<Vec<BlockType>> {
    let Some(names) = names else {
        bail!("`llm_config` requires either `hybrid_override_pattern` or `layers_block_type`");
    };
    names
        .iter()
        .map(|s| BlockType::from_layer_name(s))
        .collect::<Result<Vec<_>>>()
}

/// Deterministic NeMo log-mel preprocessor configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MelConfig {
    pub sampling_rate: u32,
    pub feature_size: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub preemphasis: f32,
    pub pad_to: usize,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            sampling_rate: 16_000,
            feature_size: 128,
            n_fft: 512,
            hop_length: 160,
            win_length: 400,
            preemphasis: 0.97,
            pad_to: 0,
        }
    }
}

impl MelConfig {
    /// Parse and validate a NeMo `preprocessor` dictionary.
    pub fn from_preprocessor_value(value: &Value) -> Result<Self> {
        let obj = value
            .as_object()
            .context("expected JSON object for `preprocessor`")?;

        if let Some(window) = get_opt_str(obj, "window")
            && window != "hann"
        {
            bail!("Unsupported preprocessor window: {window:?}");
        }
        if let Some(frame_splicing) = get_opt_usize(obj, "frame_splicing")
            && frame_splicing != 1
        {
            bail!("Unsupported preprocessor frame_splicing: {frame_splicing}");
        }
        if let Some(exact_pad) = get_opt_bool(obj, "exact_pad")
            && exact_pad
        {
            bail!("Unsupported preprocessor exact_pad: {exact_pad}");
        }
        if let Some(mag_power) = get_opt_f64(obj, "mag_power")
            && mag_power != 2.0
        {
            bail!("Unsupported preprocessor mag_power: {mag_power}");
        }
        if let Some(guard_type) = get_opt_str(obj, "log_zero_guard_type")
            && guard_type != "add"
        {
            bail!("Unsupported preprocessor log_zero_guard_type: {guard_type:?}");
        }
        if let Some(guard_val) = get_opt_f64(obj, "log_zero_guard_value")
            && (guard_val - DEFAULT_LOG_ZERO_GUARD).abs() > 1e-12
        {
            bail!("Unsupported preprocessor log_zero_guard_value: {guard_val}");
        }
        if let Some(norm) = obj.get("normalize")
            && !norm.is_null()
            && norm.as_str() != Some("NA")
        {
            bail!("Nemotron Transcribe requires unnormalized log-mels (got normalize={norm})");
        }
        if !get_opt_bool(obj, "log").unwrap_or(true) {
            bail!("Nemotron Transcribe requires unnormalized log-mels (log=false)");
        }

        let sampling_rate = get_opt_usize(obj, "sample_rate").unwrap_or(16_000) as u32;
        let window_stride = get_opt_f64(obj, "window_stride").unwrap_or(0.01);
        let window_size = get_opt_f64(obj, "window_size").unwrap_or(0.025);
        let hop_length = (sampling_rate as f64 * window_stride) as usize;
        let win_length = (sampling_rate as f64 * window_size) as usize;
        if hop_length == 0 || win_length == 0 {
            bail!("preprocessor hop_length and win_length must be positive");
        }

        Ok(Self {
            sampling_rate,
            feature_size: get_opt_usize(obj, "features").unwrap_or(128),
            n_fft: get_opt_usize(obj, "n_fft").unwrap_or(512),
            hop_length,
            win_length,
            preemphasis: get_opt_f64(obj, "preemph").unwrap_or(0.97) as f32,
            pad_to: get_opt_usize(obj, "pad_to").unwrap_or(0),
        })
    }
}

/// Feature-stacking RoPE Transformer encoder configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TransformerEncoderConfig {
    pub feat_in: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub subsampling_factor: usize,
    pub ff_expansion: f64,
    pub qkv_bias: bool,
    pub qk_norm: bool,
    pub pre_block_norm: bool,
    pub xscaling: bool,
    pub rope_base: f64,
    pub rotary_fraction: f64,
}

impl Default for TransformerEncoderConfig {
    fn default() -> Self {
        Self {
            feat_in: 128,
            d_model: 512,
            n_layers: 31,
            n_heads: 8,
            subsampling_factor: 8,
            ff_expansion: 4.0,
            qkv_bias: false,
            qk_norm: false,
            pre_block_norm: true,
            xscaling: false,
            rope_base: 10_000.0,
            rotary_fraction: 1.0,
        }
    }
}

impl TransformerEncoderConfig {
    /// Parse and validate a NeMo encoder dictionary (`asr_encoder_cfg` or diarization `encoder`).
    pub fn from_encoder_value(value: &Value) -> Result<Self> {
        let obj = value
            .as_object()
            .context("expected JSON object for encoder config")?;

        if let Some(sub) = get_opt_str(obj, "subsampling")
            && sub != "feature_stacking"
        {
            bail!("Unsupported encoder subsampling: {sub:?}");
        }
        if let Some(model) = get_opt_str(obj, "self_attention_model")
            && model != "rope"
        {
            bail!("Unsupported encoder self_attention_model: {model:?}");
        }
        if let Some(mode) = get_opt_str(obj, "attn_mode")
            && mode != "full"
        {
            bail!("Unsupported encoder attn_mode: {mode:?}");
        }
        if let Some(feat_out) = obj.get("feat_out").and_then(Value::as_i64)
            && feat_out != -1
        {
            bail!("Unsupported encoder feat_out: {feat_out}");
        }

        let def = Self::default();
        let cfg = Self {
            feat_in: get_opt_usize(obj, "feat_in").unwrap_or(def.feat_in),
            d_model: get_opt_usize(obj, "d_model").unwrap_or(def.d_model),
            n_layers: get_opt_usize(obj, "n_layers").unwrap_or(def.n_layers),
            n_heads: get_opt_usize(obj, "n_heads").unwrap_or(def.n_heads),
            subsampling_factor: get_opt_usize(obj, "subsampling_factor")
                .unwrap_or(def.subsampling_factor),
            ff_expansion: get_opt_f64(obj, "ff_expansion").unwrap_or(def.ff_expansion),
            qkv_bias: get_opt_bool(obj, "qkv_bias").unwrap_or(def.qkv_bias),
            qk_norm: get_opt_bool(obj, "qk_norm").unwrap_or(def.qk_norm),
            pre_block_norm: get_opt_bool(obj, "pre_block_norm").unwrap_or(def.pre_block_norm),
            xscaling: get_opt_bool(obj, "xscaling").unwrap_or(def.xscaling),
            rope_base: get_opt_f64(obj, "rope_base").unwrap_or(def.rope_base),
            rotary_fraction: get_opt_f64(obj, "rotary_fraction").unwrap_or(def.rotary_fraction),
        };
        cfg.validate_dims()?;
        Ok(cfg)
    }

    /// Validate head and RoPE dimension invariants.
    pub fn validate_dims(&self) -> Result<()> {
        if self.n_heads == 0 || !self.d_model.is_multiple_of(self.n_heads) {
            bail!(
                "encoder d_model ({}) must be divisible by n_heads ({})",
                self.d_model,
                self.n_heads
            );
        }
        if !(0.0 < self.rotary_fraction && self.rotary_fraction <= 1.0) {
            bail!(
                "encoder rotary_fraction ({}) must be in (0, 1]",
                self.rotary_fraction
            );
        }
        let head_dim = self.d_model / self.n_heads;
        let rotary_dim = (head_dim as f64 * self.rotary_fraction) as usize;
        if rotary_dim < 2 || !rotary_dim.is_multiple_of(2) {
            bail!("rotary_fraction must select an even, positive head dimension (got {rotary_dim})");
        }
        if self.subsampling_factor == 0 {
            bail!("encoder subsampling_factor must be positive");
        }
        Ok(())
    }

    /// Attention head width (`d_model / n_heads`).
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Feed-forward intermediate width (`(d_model * ff_expansion) as usize`).
    pub fn ff_hidden_size(&self) -> usize {
        (self.d_model as f64 * self.ff_expansion) as usize
    }
}

/// Sortformer AOSC streaming speaker-cache module parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiarizationModulesConfig {
    pub num_speakers: usize,
    pub fc_d_model: usize,
    pub tf_d_model: usize,
    pub subsampling_factor: usize,
    pub chunk_len: usize,
    pub fifo_len: usize,
    pub spkcache_len: usize,
    pub spkcache_update_period: usize,
    pub chunk_left_context: usize,
    pub chunk_right_context: usize,
    pub spkcache_sil_frames_per_spk: usize,
    pub pred_score_threshold: f32,
    pub max_index: usize,
    pub scores_boost_latest: f32,
    pub sil_threshold: f32,
    pub strong_boost_rate: f32,
    pub weak_boost_rate: f32,
    pub min_pos_scores_rate: f32,
    pub use_aosc: bool,
    pub use_learnable_sil_emb: bool,
    pub use_activity_head: bool,
}

impl Default for DiarizationModulesConfig {
    fn default() -> Self {
        Self {
            num_speakers: 8,
            fc_d_model: 512,
            tf_d_model: 512,
            subsampling_factor: 8,
            chunk_len: 340,
            fifo_len: 40,
            spkcache_len: 264,
            spkcache_update_period: 300,
            chunk_left_context: 0,
            chunk_right_context: 40,
            spkcache_sil_frames_per_spk: 1,
            pred_score_threshold: 0.25,
            max_index: 99_999,
            scores_boost_latest: 0.05,
            sil_threshold: 0.2,
            strong_boost_rate: 0.75,
            weak_boost_rate: 1.5,
            min_pos_scores_rate: 0.5,
            use_aosc: true,
            use_learnable_sil_emb: true,
            use_activity_head: true,
        }
    }
}

/// Consolidated Sortformer diarization expert configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiarizationConfig {
    pub num_speakers: usize,
    pub encoder_config: TransformerEncoderConfig,
    pub modules_config: DiarizationModulesConfig,
    pub processor_config: MelConfig,
    pub output_subsampling_factor: usize,
}

impl DiarizationConfig {
    /// Validate invariants between encoder, speaker modules, and mel preprocessor.
    pub fn validate(&self) -> Result<()> {
        let enc = &self.encoder_config;
        let mod_cfg = &self.modules_config;
        enc.validate_dims()?;
        if enc.feat_in != self.processor_config.feature_size {
            bail!(
                "Encoder feat_in ({}) and preprocessor feature_size ({}) must match",
                enc.feat_in,
                self.processor_config.feature_size
            );
        }
        if enc.d_model != mod_cfg.fc_d_model || self.num_speakers != mod_cfg.num_speakers {
            bail!("Encoder and speaker head dimensions must match");
        }
        if enc.subsampling_factor != mod_cfg.subsampling_factor {
            bail!("Encoder and speaker head subsampling factors must match");
        }
        if mod_cfg.chunk_len == 0
            || mod_cfg.spkcache_update_period == 0
            || mod_cfg.spkcache_len == 0
        {
            bail!("chunk_len, spkcache_update_period, and spkcache_len must be positive");
        }
        if mod_cfg.chunk_left_context != 0 {
            bail!("Feature stacking requires chunk_left_context=0");
        }
        let min_cache = (1 + mod_cfg.spkcache_sil_frames_per_spk) * self.num_speakers;
        if mod_cfg.spkcache_len < min_cache {
            bail!(
                "Speaker cache ({}) is too small for {} speakers (minimum {})",
                mod_cfg.spkcache_len,
                self.num_speakers,
                min_cache
            );
        }
        if self.output_subsampling_factor == 0 {
            bail!("output_subsampling_factor must be positive");
        }
        if !(mod_cfg.chunk_len * enc.subsampling_factor).is_multiple_of(self.output_subsampling_factor)
        {
            bail!("Output stride must divide the chunk's feature frame count");
        }
        Ok(())
    }
}

/// Speaker probability fusion mode from `pe_encoder_config`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SpeakerFeatureMode {
    Continuous,
    Thresholded { threshold: f32 },
}

/// Parallel Expert Encoder configuration (`pe_encoder_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeEncoderConfig {
    pub asr_encoder_type: String,
    pub speaker_feature_config_version: u32,
    pub speaker_feature_mode: SpeakerFeatureMode,
    pub asr_normalize_type: String,
    pub diar_normalize_type: Option<String>,
    pub online_inference_length: usize,
    pub chunk_left_context: usize,
    pub chunk_right_context: usize,
    pub diar_fifo_len: usize,
    pub diar_spkcache_len: usize,
    pub diar_spkcache_update_period: usize,
    pub spk_kernel_scale: f32,
}

/// Multi-Token Prediction draft configuration (`config.json` -> `mtp`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpConfig {
    pub enabled: bool,
    pub use_repeated_layer: bool,
    pub hybrid_override_pattern: String,
}

/// CTC timestamp decoder head configuration (`ctc_timestamps.decoder_config`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CtcDecoderConfig {
    pub feat_in: usize,
    pub num_classes: usize,
    pub upsampling_factor: usize,
    pub upsampling_mode: String,
    pub use_transformer: bool,
    pub residual: bool,
    pub residual_scale: f32,
    pub transformer: TransformerEncoderConfig,
}

/// Optional native CTC timestamp head configuration (`config.json` -> `ctc_timestamps`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CtcTimestampsConfig {
    pub enabled: bool,
    pub decoder_config: Option<CtcDecoderConfig>,
    pub raw: Value,
}

impl CtcTimestampsConfig {
    /// Parse `ctc_timestamps` block if present and non-empty.
    pub fn from_value(value: &Value) -> Result<Option<Self>> {
        if value.is_null() {
            return Ok(None);
        }
        let obj = value
            .as_object()
            .context("expected JSON object for `ctc_timestamps`")?;
        if obj.is_empty() {
            return Ok(None);
        }
        let enabled = get_opt_bool(obj, "enabled").unwrap_or(true);
        let decoder_config = match obj.get("decoder_config") {
            Some(dec_val) if !dec_val.is_null() => {
                let dec_obj = dec_val
                    .as_object()
                    .context("expected JSON object for `ctc_timestamps.decoder_config`")?;
                let upsampling_factor = get_opt_usize(dec_obj, "upsampling_factor").unwrap_or(1);
                if upsampling_factor == 0 {
                    bail!("CTC upsampling_factor must be a positive integer");
                }
                let upsampling_mode = get_opt_str(dec_obj, "upsampling_mode")
                    .unwrap_or("conv_transpose")
                    .to_string();
                if upsampling_mode != "conv_transpose" {
                    bail!("Expected transposed-convolution CTC upsampling (got {upsampling_mode:?})");
                }
                if !get_opt_bool(dec_obj, "use_transformer").unwrap_or(true)
                    || !get_opt_bool(dec_obj, "residual").unwrap_or(true)
                {
                    bail!("Expected a residual Transformer CTC head");
                }
                let feat_in = get_req_usize(dec_obj, "feat_in", "ctc_timestamps.decoder_config")?;
                let num_classes =
                    get_req_usize(dec_obj, "num_classes", "ctc_timestamps.decoder_config")?;
                let residual_scale = get_opt_f64(dec_obj, "residual_scale").unwrap_or(0.1) as f32;
                let mut enc_val = dec_val.clone();
                if let Some(enc_obj) = enc_val.as_object_mut() {
                    enc_obj.insert("d_model".to_string(), Value::from(feat_in));
                    enc_obj.insert("feat_in".to_string(), Value::from(feat_in));
                    enc_obj.insert("subsampling_factor".to_string(), Value::from(1));
                }
                let transformer = TransformerEncoderConfig::from_encoder_value(&enc_val)?;
                Some(CtcDecoderConfig {
                    feat_in,
                    num_classes,
                    upsampling_factor,
                    upsampling_mode,
                    use_transformer: true,
                    residual: true,
                    residual_scale,
                    transformer,
                })
            }
            _ => None,
        };
        Ok(Some(Self {
            enabled,
            decoder_config,
            raw: value.clone(),
        }))
    }
}

/// Optional ModelOpt quantization metadata parsed from `hf_quant_config.json`
/// or inline `quantization_config`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizationInfo {
    pub quant_method: String,
    pub quant_algo: Option<String>,
    pub raw: Value,
}

impl QuantizationInfo {
    /// Parse a ModelOpt sidecar `hf_quant_config.json` file if it exists.
    pub fn from_sidecar_file(path: &Path) -> Result<Option<Self>> {
        if !path.is_file() {
            return Ok(None);
        }
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading `{}`", path.display()))?;
        let val: Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing `{}`", path.display()))?;
        let producer = val
            .get("producer")
            .and_then(Value::as_object)
            .and_then(|p| p.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let quant_method = if producer.eq_ignore_ascii_case("modelopt") {
            "modelopt".to_string()
        } else if let Some(m) = val.get("quant_method").and_then(Value::as_str) {
            m.to_string()
        } else {
            return Ok(None);
        };
        let quant_algo = val
            .get("quantization")
            .and_then(Value::as_object)
            .and_then(|q| q.get("quant_algo"))
            .and_then(Value::as_str)
            .or_else(|| val.get("quant_algo").and_then(Value::as_str))
            .map(str::to_string);
        Ok(Some(Self {
            quant_method,
            quant_algo,
            raw: val,
        }))
    }
}

/// Top-level Nemotron-3.5-Transcribe consolidated checkpoint configuration.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NemotronTranscribeConfig {
    pub model_type: String,
    pub llm_config: NemotronHConfig,
    pub asr_encoder: TransformerEncoderConfig,
    pub diarization: DiarizationConfig,
    pub mel: MelConfig,
    pub pe_encoder: PeEncoderConfig,
    pub mtp: Option<MtpConfig>,
    pub ctc_timestamps: Option<CtcTimestampsConfig>,
    pub prompt_format: String,
    pub audio_locator_tag: String,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
    pub perception_output_dim: usize,
    pub hf_quant_config: Option<QuantizationInfo>,
}

impl<'de> Deserialize<'de> for NemotronTranscribeConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        Self::from_value(&value).map_err(serde::de::Error::custom)
    }
}

impl NemotronTranscribeConfig {
    /// Parse and validate a [`NemotronTranscribeConfig`] from a `config.json` value.
    pub fn from_value(root: &Value) -> Result<Self> {
        let obj = root
            .as_object()
            .context("expected JSON object for Nemotron Transcribe config")?;

        let model_type = get_opt_str(obj, "model_type")
            .unwrap_or("nemotron_transcribe")
            .to_string();
        if !matches!(model_type.as_str(), "nemotron_transcribe" | "nemo_speechlm") {
            bail!(
                "expected model_type \"nemotron_transcribe\" or \"nemo_speechlm\", got {model_type:?}"
            );
        }

        let prompt_format = get_opt_str(obj, "prompt_format")
            .unwrap_or("nemotron3p5")
            .to_string();
        if prompt_format != "nemotron3p5" {
            bail!("Unsupported prompt format: {prompt_format:?}");
        }

        let audio_locator_tag = get_opt_str(obj, "audio_locator_tag")
            .unwrap_or("<|audio|>")
            .to_string();

        let eos_token_ids = match obj.get("eos_token_id") {
            None | Some(Value::Null) => vec![11],
            Some(Value::Number(n)) => {
                let id = n
                    .as_u64()
                    .context("`eos_token_id` must be a non-negative integer")?;
                vec![u32::try_from(id).context("`eos_token_id` overflows u32")?]
            }
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|v| {
                    let id = v
                        .as_u64()
                        .context("`eos_token_id` entries must be non-negative integers")?;
                    u32::try_from(id).context("`eos_token_id` entry overflows u32")
                })
                .collect::<Result<Vec<_>>>()?,
            Some(other) => bail!("invalid `eos_token_id`: {other}"),
        };
        let pad_token_id = get_opt_usize(obj, "pad_token_id").unwrap_or(0) as u32;

        let llm_val = obj
            .get("llm_config")
            .filter(|v| v.is_object())
            .context("Expected inline `llm_config`")?;
        let pe_val = obj
            .get("pe_encoder_config")
            .filter(|v| v.is_object())
            .context("Expected inline `pe_encoder_config`")?;
        let perception_val = obj
            .get("perception")
            .filter(|v| v.is_object())
            .context("Expected inline `perception`")?;

        let llm_config = NemotronHConfig::from_value(llm_val)?;

        // Validate perception contract.
        let perception_obj = perception_val
            .as_object()
            .context("`perception` must be an object")?;
        let adapter_target = perception_obj
            .get("modality_adapter")
            .and_then(Value::as_object)
            .and_then(|a| a.get("_target_"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if adapter_target.rsplit('.').next() != Some("IdentityConnector") {
            bail!(
                "Expected IdentityConnector with a linear output projection (got {adapter_target:?})"
            );
        }
        if get_opt_bool(perception_obj, "rote").unwrap_or(false) {
            bail!("Rotary time embeddings are not supported by this checkpoint");
        }
        let perception_output_dim = get_req_usize(perception_obj, "output_dim", "perception")?;
        if perception_output_dim != llm_config.hidden_size {
            bail!(
                "Perception output_dim ({perception_output_dim}) must match LLM hidden_size ({})",
                llm_config.hidden_size
            );
        }
        let mel_val = perception_obj
            .get("preprocessor")
            .context("missing `perception.preprocessor`")?;
        let mel = MelConfig::from_preprocessor_value(mel_val)?;

        // Validate PE encoder contract.
        let pe_obj = pe_val
            .as_object()
            .context("`pe_encoder_config` must be an object")?;
        let asr_encoder_type = get_opt_str(pe_obj, "asr_encoder_type")
            .unwrap_or("transformer")
            .to_string();
        if asr_encoder_type != "transformer" {
            bail!("Expected the feature-stacking Transformer speech encoder");
        }
        let speaker_feature_config_version =
            get_opt_usize(pe_obj, "speaker_feature_config_version").unwrap_or(0) as u32;
        if speaker_feature_config_version != 1 {
            bail!("Expected speaker_feature_config_version=1 (got {speaker_feature_config_version})");
        }
        let mode_str = get_opt_str(pe_obj, "speaker_feature_mode").unwrap_or("");
        let threshold_opt = get_opt_f64(pe_obj, "speaker_activity_threshold");
        let speaker_feature_mode = match (mode_str, threshold_opt) {
            ("thresholded", Some(t)) if (0.0..=1.0).contains(&t) => {
                SpeakerFeatureMode::Thresholded { threshold: t as f32 }
            }
            ("thresholded", _) => {
                bail!("Thresholded speaker features need a threshold in [0, 1]");
            }
            ("continuous", None) => SpeakerFeatureMode::Continuous,
            _ => bail!("Unsupported speaker feature contract"),
        };
        let asr_normalize_type = get_opt_str(pe_obj, "asr_normalize_type")
            .unwrap_or("per_feature")
            .to_string();
        if asr_normalize_type != "per_feature" {
            bail!("Expected per-feature ASR normalization (got {asr_normalize_type:?})");
        }
        let diar_normalize_type = get_opt_str(pe_obj, "diar_normalize_type").map(str::to_string);
        if let Some(ref norm) = diar_normalize_type
            && norm != "NA"
        {
            bail!("Expected unnormalized diarization features (got {norm:?})");
        }
        let online_inference_length =
            get_opt_usize(pe_obj, "online_inference_length").unwrap_or(500);
        if online_inference_length < 1 {
            bail!("online_inference_length must be positive");
        }
        let pe_encoder = PeEncoderConfig {
            asr_encoder_type,
            speaker_feature_config_version,
            speaker_feature_mode,
            asr_normalize_type,
            diar_normalize_type,
            online_inference_length,
            chunk_left_context: get_opt_usize(pe_obj, "chunk_left_context").unwrap_or(50),
            chunk_right_context: get_opt_usize(pe_obj, "chunk_right_context").unwrap_or(50),
            diar_fifo_len: get_opt_usize(pe_obj, "diar_fifo_len").unwrap_or(40),
            diar_spkcache_len: get_opt_usize(pe_obj, "diar_spkcache_len").unwrap_or(188),
            diar_spkcache_update_period: get_opt_usize(pe_obj, "diar_spkcache_update_period")
                .unwrap_or(300),
            spk_kernel_scale: get_opt_f64(pe_obj, "spk_kernel_scale").unwrap_or(1.0) as f32,
        };

        let asr_cfg_val = pe_obj
            .get("asr_encoder_cfg")
            .context("missing `pe_encoder_config.asr_encoder_cfg`")?;
        let asr_encoder = TransformerEncoderConfig::from_encoder_value(asr_cfg_val)?;

        // Parse and validate diarization expert.
        let diar_val = pe_obj
            .get("diarization_model_cfg")
            .context("missing `pe_encoder_config.diarization_model_cfg`")?;
        let diar_obj = diar_val
            .as_object()
            .context("`diarization_model_cfg` must be an object")?;
        if !get_opt_bool(diar_obj, "high_resolution").unwrap_or(false) {
            bail!("Expected a high-resolution single-encoder speaker model");
        }
        if let Some(tf_enc) = diar_obj.get("transformer_encoder") {
            let nonempty = match tf_enc {
                Value::Null => false,
                Value::Bool(b) => *b,
                Value::Object(m) => !m.is_empty(),
                Value::Array(a) => !a.is_empty(),
                _ => true,
            };
            if nonempty {
                bail!("Expected a high-resolution single-encoder speaker model (no transformer_encoder)");
            }
        }
        let diar_enc = TransformerEncoderConfig::from_encoder_value(
            diar_obj
                .get("encoder")
                .context("missing `diarization_model_cfg.encoder`")?,
        )?;
        if diar_enc.subsampling_factor != asr_encoder.subsampling_factor {
            bail!(
                "Speech ({}) and speaker ({}) encoders must use the same stride",
                asr_encoder.subsampling_factor,
                diar_enc.subsampling_factor
            );
        }
        let diar_mel = MelConfig::from_preprocessor_value(
            diar_obj
                .get("preprocessor")
                .context("missing `diarization_model_cfg.preprocessor`")?,
        )?;
        let mod_obj = diar_obj
            .get("sortformer_modules")
            .and_then(Value::as_object)
            .context("missing `diarization_model_cfg.sortformer_modules`")?;
        let num_speakers = get_opt_usize(mod_obj, "num_spks")
            .or_else(|| get_opt_usize(mod_obj, "num_speakers"))
            .unwrap_or(8);
        let mod_def = DiarizationModulesConfig::default();
        let modules_config = DiarizationModulesConfig {
            num_speakers,
            fc_d_model: get_opt_usize(mod_obj, "fc_d_model").unwrap_or(diar_enc.d_model),
            tf_d_model: get_opt_usize(mod_obj, "tf_d_model").unwrap_or(diar_enc.d_model),
            subsampling_factor: diar_enc.subsampling_factor,
            chunk_len: pe_encoder.online_inference_length,
            fifo_len: pe_encoder.diar_fifo_len,
            spkcache_len: pe_encoder.diar_spkcache_len,
            spkcache_update_period: pe_encoder.diar_spkcache_update_period,
            chunk_left_context: get_opt_usize(mod_obj, "chunk_left_context").unwrap_or(0),
            chunk_right_context: get_opt_usize(mod_obj, "chunk_right_context")
                .unwrap_or(mod_def.chunk_right_context),
            spkcache_sil_frames_per_spk: get_opt_usize(mod_obj, "spkcache_sil_frames_per_spk")
                .unwrap_or(mod_def.spkcache_sil_frames_per_spk),
            pred_score_threshold: get_opt_f64(mod_obj, "pred_score_threshold")
                .unwrap_or(mod_def.pred_score_threshold as f64) as f32,
            max_index: get_opt_usize(mod_obj, "max_index").unwrap_or(mod_def.max_index),
            scores_boost_latest: get_opt_f64(mod_obj, "scores_boost_latest")
                .unwrap_or(mod_def.scores_boost_latest as f64) as f32,
            sil_threshold: get_opt_f64(mod_obj, "sil_threshold")
                .unwrap_or(mod_def.sil_threshold as f64) as f32,
            strong_boost_rate: get_opt_f64(mod_obj, "strong_boost_rate")
                .unwrap_or(mod_def.strong_boost_rate as f64) as f32,
            weak_boost_rate: get_opt_f64(mod_obj, "weak_boost_rate")
                .unwrap_or(mod_def.weak_boost_rate as f64) as f32,
            min_pos_scores_rate: get_opt_f64(mod_obj, "min_pos_scores_rate")
                .unwrap_or(mod_def.min_pos_scores_rate as f64) as f32,
            use_aosc: true,
            use_learnable_sil_emb: get_opt_bool(mod_obj, "use_learnable_sil_emb").unwrap_or(true),
            use_activity_head: false,
        };
        let diarization = DiarizationConfig {
            num_speakers,
            output_subsampling_factor: diar_enc.subsampling_factor,
            encoder_config: diar_enc,
            modules_config,
            processor_config: diar_mel,
        };
        diarization.validate()?;

        // Optional MTP section.
        let mtp = match obj.get("mtp") {
            Some(mtp_val) if mtp_val.is_object() => {
                let mtp_obj = mtp_val.as_object().expect("checked is_object");
                if mtp_obj.is_empty() {
                    None
                } else {
                    let enabled = get_opt_bool(mtp_obj, "enabled").unwrap_or(false);
                    let use_repeated_layer =
                        get_opt_bool(mtp_obj, "use_repeated_layer").unwrap_or(true);
                    let hybrid_override_pattern = get_opt_str(mtp_obj, "hybrid_override_pattern")
                        .unwrap_or("*E")
                        .to_string();
                    if enabled {
                        if !use_repeated_layer {
                            bail!("Nemotron Transcribe requires a repeated MTP module");
                        }
                        if hybrid_override_pattern != "*E" {
                            bail!("Expected attention/MoE MTP layers (*E), got {hybrid_override_pattern:?}");
                        }
                    }
                    Some(MtpConfig {
                        enabled,
                        use_repeated_layer,
                        hybrid_override_pattern,
                    })
                }
            }
            _ => None,
        };

        // Optional CTC timestamps section.
        let ctc_timestamps = match obj.get("ctc_timestamps") {
            Some(ctc_val) => CtcTimestampsConfig::from_value(ctc_val)?,
            None => None,
        };

        // Inline quantization_config fallback if present.
        let hf_quant_config = obj
            .get("quantization_config")
            .or_else(|| llm_val.get("quantization_config"))
            .and_then(|q| {
                let method = q.get("quant_method").and_then(Value::as_str)?;
                Some(QuantizationInfo {
                    quant_method: method.to_string(),
                    quant_algo: q
                        .get("quant_algo")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    raw: q.clone(),
                })
            });

        Ok(Self {
            model_type,
            llm_config,
            asr_encoder,
            diarization,
            mel,
            pe_encoder,
            mtp,
            ctc_timestamps,
            prompt_format,
            audio_locator_tag,
            eos_token_ids,
            pad_token_id,
            perception_output_dim,
            hf_quant_config,
        })
    }

    /// Parse and validate from raw `config.json` bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let value: Value =
            serde_json::from_slice(bytes).context("parsing Nemotron Transcribe config.json")?;
        Self::from_value(&value)
    }

    /// Load `<dir>/config.json` and optional `<dir>/hf_quant_config.json`.
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let config_path = dir.join("config.json");
        let bytes = std::fs::read(&config_path)
            .with_context(|| format!("reading `{}`", config_path.display()))?;
        let mut cfg = Self::from_json_bytes(&bytes)
            .with_context(|| format!("parsing `{}`", config_path.display()))?;
        if cfg.hf_quant_config.is_none() {
            let sidecar_path = dir.join("hf_quant_config.json");
            cfg.hf_quant_config = QuantizationInfo::from_sidecar_file(&sidecar_path)?;
        }
        Ok(cfg)
    }
}

/// Fast model-discovery check for `<dir>/config.json` having
/// `"model_type": "nemotron_transcribe"` or `"nemo_speechlm"` (with `llm_config` + `pe_encoder_config`).
pub fn is_nemotron_transcribe_dir(dir: &Path) -> bool {
    #[derive(Deserialize)]
    struct Probe {
        model_type: Option<String>,
        llm_config: Option<Value>,
        pe_encoder_config: Option<Value>,
    }
    let path = dir.join("config.json");
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    let Ok(probe) = serde_json::from_slice::<Probe>(&bytes) else {
        return false;
    };
    match probe.model_type.as_deref() {
        Some("nemotron_transcribe") => true,
        Some("nemo_speechlm") => probe.llm_config.is_some() && probe.pe_encoder_config.is_some(),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// JSON extraction helpers
// ---------------------------------------------------------------------------

fn get_opt_str<'a>(obj: &'a serde_json::Map<String, Value>, key: &str) -> Option<&'a str> {
    obj.get(key).and_then(Value::as_str)
}

fn get_req_str(obj: &serde_json::Map<String, Value>, key: &str, ctx: &str) -> Result<String> {
    get_opt_str(obj, key)
        .map(str::to_string)
        .with_context(|| format!("missing string field `{ctx}.{key}`"))
}

fn get_opt_usize(obj: &serde_json::Map<String, Value>, key: &str) -> Option<usize> {
    obj.get(key).and_then(Value::as_u64).map(|v| v as usize)
}

fn get_req_usize(obj: &serde_json::Map<String, Value>, key: &str, ctx: &str) -> Result<usize> {
    get_opt_usize(obj, key).with_context(|| format!("missing unsigned integer `{ctx}.{key}`"))
}

fn get_opt_f64(obj: &serde_json::Map<String, Value>, key: &str) -> Option<f64> {
    obj.get(key).and_then(Value::as_f64)
}

fn get_opt_bool(obj: &serde_json::Map<String, Value>, key: &str) -> Option<bool> {
    obj.get(key).and_then(Value::as_bool)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_config_json() -> Value {
        serde_json::json!({
            "model_type": "nemotron_transcribe",
            "prompt_format": "nemotron3p5",
            "audio_locator_tag": "<|audio|>",
            "eos_token_id": 11,
            "pad_token_id": 0,
            "llm_config": {
                "model_type": "nemotron_h",
                "vocab_size": 131072,
                "hidden_size": 2688,
                "intermediate_size": 1856,
                "max_position_embeddings": 65536,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "mamba_num_heads": 64,
                "mamba_head_dim": 64,
                "ssm_state_size": 128,
                "conv_kernel": 4,
                "n_groups": 8,
                "layer_norm_epsilon": 1e-5,
                "use_bias": false,
                "use_conv_bias": true,
                "layers_block_type": ["mamba", "moe", "attention", "mlp"],
                "moe_intermediate_size": 1856,
                "moe_shared_expert_intermediate_size": 3712,
                "n_routed_experts": 128,
                "n_shared_experts": 1,
                "n_group": 1,
                "topk_group": 1,
                "num_experts_per_tok": 6,
                "norm_topk_prob": true,
                "routed_scaling_factor": 2.5,
                "time_step_limit": [0.0, {"__float__": "Infinity"}]
            },
            "perception": {
                "output_dim": 2688,
                "rote": false,
                "modality_adapter": {
                    "_target_": "nemo.collections.speechlm2.modules.IdentityConnector"
                },
                "preprocessor": {
                    "sample_rate": 16000,
                    "features": 128,
                    "n_fft": 512,
                    "window_stride": 0.01,
                    "window_size": 0.025,
                    "preemph": 0.97,
                    "window": "hann",
                    "normalize": "NA",
                    "log": true,
                    "log_zero_guard_type": "add",
                    "log_zero_guard_value": DEFAULT_LOG_ZERO_GUARD,
                    "mag_power": 2.0,
                    "frame_splicing": 1,
                    "exact_pad": false,
                    "pad_to": 0
                }
            },
            "pe_encoder_config": {
                "asr_encoder_type": "transformer",
                "speaker_feature_config_version": 1,
                "speaker_feature_mode": "continuous",
                "speaker_activity_threshold": null,
                "asr_normalize_type": "per_feature",
                "diar_normalize_type": "NA",
                "online_inference_length": 500,
                "chunk_left_context": 50,
                "chunk_right_context": 50,
                "diar_fifo_len": 40,
                "diar_spkcache_len": 188,
                "diar_spkcache_update_period": 300,
                "spk_kernel_scale": 1.0,
                "asr_encoder_cfg": {
                    "feat_in": 128,
                    "d_model": 512,
                    "n_layers": 24,
                    "n_heads": 8,
                    "subsampling": "feature_stacking",
                    "subsampling_factor": 8,
                    "self_attention_model": "rope",
                    "attn_mode": "full",
                    "feat_out": -1
                },
                "diarization_model_cfg": {
                    "high_resolution": true,
                    "encoder": {
                        "feat_in": 128,
                        "d_model": 512,
                        "n_layers": 31,
                        "n_heads": 8,
                        "subsampling": "feature_stacking",
                        "subsampling_factor": 8,
                        "self_attention_model": "rope",
                        "attn_mode": "full",
                        "feat_out": -1
                    },
                    "preprocessor": {
                        "sample_rate": 16000,
                        "features": 128,
                        "n_fft": 512,
                        "window_stride": 0.01,
                        "window_size": 0.025,
                        "preemph": 0.97,
                        "normalize": "NA",
                        "log": true
                    },
                    "sortformer_modules": {
                        "num_spks": 8,
                        "fc_d_model": 512,
                        "tf_d_model": 512,
                        "spkcache_sil_frames_per_spk": 1
                    }
                }
            },
            "mtp": {
                "enabled": true,
                "use_repeated_layer": true,
                "hybrid_override_pattern": "*E"
            },
            "ctc_timestamps": {
                "enabled": true,
                "decoder_config": {
                    "feat_in": 512,
                    "num_classes": 1024,
                    "upsampling_factor": 2,
                    "upsampling_mode": "conv_transpose",
                    "use_transformer": true,
                    "residual": true,
                    "residual_scale": 0.1,
                    "n_layers": 4,
                    "n_heads": 8
                }
            }
        })
    }

    #[test]
    fn parses_realistic_nemotron_transcribe_config() {
        let val = sample_config_json();
        let cfg: NemotronTranscribeConfig = serde_json::from_value(val).unwrap();
        assert_eq!(cfg.model_type, "nemotron_transcribe");
        assert_eq!(cfg.eos_token_ids, vec![11]);
        assert_eq!(cfg.pad_token_id, 0);
        assert_eq!(cfg.llm_config.hidden_size, 2688);
        assert_eq!(cfg.llm_config.num_hidden_layers, 4);
        assert_eq!(
            cfg.llm_config.hybrid_override_pattern,
            vec![
                BlockType::Mamba,
                BlockType::Moe,
                BlockType::Attention,
                BlockType::Mlp
            ]
        );
        assert_eq!(cfg.llm_config.time_step_limit.0, 0.0);
        assert!(cfg.llm_config.time_step_limit.1.is_infinite());
        assert!(cfg.llm_config.time_step_limit.1.is_sign_positive());
        assert_eq!(cfg.mel.hop_length, 160);
        assert_eq!(cfg.mel.win_length, 400);
        assert_eq!(cfg.asr_encoder.subsampling_factor, 8);
        assert_eq!(cfg.diarization.num_speakers, 8);
        assert_eq!(cfg.diarization.modules_config.chunk_len, 500);
        assert_eq!(cfg.diarization.modules_config.spkcache_len, 188);
        assert_eq!(cfg.diarization.output_subsampling_factor, 8);
        assert!(cfg.diarization.modules_config.use_aosc);
        assert!(!cfg.diarization.modules_config.use_activity_head);
        assert_eq!(cfg.pe_encoder.speaker_feature_mode, SpeakerFeatureMode::Continuous);
        let mtp = cfg.mtp.unwrap();
        assert!(mtp.enabled);
        assert_eq!(mtp.hybrid_override_pattern, "*E");
        let ctc = cfg.ctc_timestamps.unwrap();
        assert!(ctc.enabled);
        let dec = ctc.decoder_config.unwrap();
        assert_eq!(dec.upsampling_factor, 2);
        assert_eq!(dec.num_classes, 1024);
        assert_eq!(dec.transformer.d_model, 512);
        assert_eq!(dec.transformer.subsampling_factor, 1);
    }

    #[test]
    fn parses_negative_infinity_and_thresholded_mode() {
        let mut val = sample_config_json();
        val["llm_config"]["time_step_limit"] =
            serde_json::json!([{"__float__": "-Infinity"}, {"__float__": "Infinity"}]);
        val["pe_encoder_config"]["speaker_feature_mode"] = serde_json::json!("thresholded");
        val["pe_encoder_config"]["speaker_activity_threshold"] = serde_json::json!(0.5);
        val["eos_token_id"] = serde_json::json!([11, 12]);
        let cfg = NemotronTranscribeConfig::from_value(&val).unwrap();
        assert!(cfg.llm_config.time_step_limit.0.is_infinite());
        assert!(cfg.llm_config.time_step_limit.0.is_sign_negative());
        assert_eq!(
            cfg.pe_encoder.speaker_feature_mode,
            SpeakerFeatureMode::Thresholded { threshold: 0.5 }
        );
        assert_eq!(cfg.eos_token_ids, vec![11, 12]);
    }

    #[test]
    fn rejects_invalid_contracts() {
        let mut val = sample_config_json();
        val["perception"]["output_dim"] = serde_json::json!(1024);
        assert!(NemotronTranscribeConfig::from_value(&val).is_err());

        let mut val = sample_config_json();
        val["mtp"]["hybrid_override_pattern"] = serde_json::json!("MM");
        assert!(NemotronTranscribeConfig::from_value(&val).is_err());

        let mut val = sample_config_json();
        val["pe_encoder_config"]["diarization_model_cfg"]["encoder"]["subsampling_factor"] =
            serde_json::json!(4);
        assert!(NemotronTranscribeConfig::from_value(&val).is_err());
    }

    #[test]
    fn model_dir_detection_and_quant_sidecar() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bf_nemotron_cfg_test_{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&sample_config_json()).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("hf_quant_config.json"),
            serde_json::to_vec(&serde_json::json!({
                "producer": {"name": "modelopt"},
                "quantization": {"quant_algo": "NVFP4"}
            }))
            .unwrap(),
        )
        .unwrap();

        assert!(is_nemotron_transcribe_dir(&dir));
        let cfg = NemotronTranscribeConfig::from_model_dir(&dir).unwrap();
        let q = cfg.hf_quant_config.unwrap();
        assert_eq!(q.quant_method, "modelopt");
        assert_eq!(q.quant_algo.as_deref(), Some("NVFP4"));

        let _ = std::fs::remove_dir_all(&dir);
        assert!(!is_nemotron_transcribe_dir(&dir));
    }
}
