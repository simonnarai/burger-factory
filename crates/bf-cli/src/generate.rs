//! `bf generate` — DeepSeek-V4.1-Flash CLI generation with streaming output.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bf_engine::{
    DeepSeekV41Runner, GenerationStats, InferenceEngine, PreparedMultimodalPrompt,
    SamplingParams, SchedulerConfig, SpecConfig, prepare_multimodal_prompt,
};
use bf_metal::Device;
use bf_models::deepseek_v41::DeepSeekV41Model;
use bf_offload::ResidencyProfile;
use bf_tokenizer::{
    BfTokenizer, ChatMessage, ReasoningEffort, ThinkingMode, format_deepseek_v41_prompt,
    vision::{IMAGE_PLACEHOLDER, VisionPreprocessConfig},
};
use bf_weights::DeepSeekV41Config;
use clap::{Args, ValueEnum};
use serde_json::json;

use crate::GIB;
use crate::residency::{self, ResidencySelection};

/// Reasoning effort accepted by `--effort`.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EffortArg {
    Low,
    High,
    Max,
}

impl EffortArg {
    fn reasoning_effort(self) -> ReasoningEffort {
        match self {
            EffortArg::Low => ReasoningEffort::Low,
            EffortArg::High => ReasoningEffort::High,
            EffortArg::Max => ReasoningEffort::Max,
        }
    }
}

/// CLI arguments for `bf generate`.
#[derive(Args, Debug, Clone)]
pub(crate) struct GenerateArgs {
    /// Path to a DeepSeek-V4.1-Flash checkpoint directory.
    #[arg(long)]
    pub(crate) model: PathBuf,
    /// User prompt text (formatted through the V4.1 chat template unless `--raw`).
    #[arg(long, default_value = "")]
    pub(crate) prompt: String,
    /// Treat `--prompt` as raw pre-formatted text without the chat template.
    #[arg(long)]
    pub(crate) raw: bool,
    /// Optional system prompt.
    #[arg(long)]
    pub(crate) system: Option<String>,
    /// Maximum number of tokens to generate.
    #[arg(long, default_value_t = 128)]
    pub(crate) max_tokens: usize,
    /// Sampling temperature (0.0 = greedy).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) temperature: f32,
    /// Nucleus sampling probability mass.
    #[arg(long, default_value_t = 0.95)]
    pub(crate) top_p: f32,
    /// Optional deterministic sampling seed.
    #[arg(long)]
    pub(crate) seed: Option<u64>,
    /// Enable DeepSeek V4.1 thinking mode (off by default for quick generation).
    #[arg(long, conflicts_with = "no_thinking")]
    pub(crate) thinking: bool,
    /// Disable thinking mode explicitly.
    #[arg(long, conflicts_with = "thinking")]
    pub(crate) no_thinking: bool,
    /// Reasoning effort when thinking mode is enabled.
    #[arg(long, value_enum, default_value_t = EffortArg::High)]
    pub(crate) effort: EffortArg,
    /// Enable speculative decoding (default: auto when DSpark weights exist).
    #[arg(long, conflicts_with = "no_spec")]
    pub(crate) spec: bool,
    /// Disable speculative decoding for A/B benchmarking.
    #[arg(long, conflicts_with = "spec")]
    pub(crate) no_spec: bool,
    /// Expert residency fraction in 0.0..=1.0 (default: auto from UMA budget).
    #[arg(long)]
    pub(crate) residency: Option<f64>,
    /// Use lossless 3-bit packed E8M0 scales for offloaded experts.
    #[arg(
        long,
        default_value_t = true,
        action = clap::ArgAction::Set,
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub(crate) packed_scales: bool,
    /// Disable packed 3-bit scales explicitly.
    #[arg(long)]
    pub(crate) no_packed_scales: bool,
    /// Maximum sequence length budget (up to 1048576).
    #[arg(long, default_value_t = 8192)]
    pub(crate) max_seq_len: usize,
    /// Optional JSON dump of prompt/generated tokens, text, throughput, and residency.
    #[arg(long)]
    pub(crate) dump_tokens: Option<PathBuf>,
    /// Optional image input (file path, file:// URI, data URI, or base64).
    /// Repeatable for multi-image prompts.
    #[arg(
        long = "image",
        short = 'i',
        alias = "image-path",
        alias = "images",
        value_name = "PATH_OR_URI"
    )]
    pub(crate) images: Vec<String>,
}

/// Detect whether the checkpoint ships DSpark speculative-decoding weights.
pub(crate) fn dspark_weights_present(model_dir: &Path) -> bool {
    let cfg = match DeepSeekV41Config::from_model_dir(model_dir) {
        Ok(cfg) => cfg,
        Err(_) => return false,
    };
    if cfg.text_config.num_nextn_predict_layers == 0 {
        return false;
    }
    let index_path = model_dir.join("model.safetensors.index.json");
    if let Ok(bytes) = std::fs::read(&index_path) {
        if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            if let Some(map) = value.get("weight_map").and_then(|v| v.as_object()) {
                return map.contains_key("language_model.mtp.0.main_proj.weight")
                    || map.keys().any(|k| k.starts_with("language_model.mtp."));
            }
        }
    }
    bf_weights::SafetensorsStore::open_dir(model_dir)
        .map(|store| store.contains("language_model.mtp.0.main_proj.weight"))
        .unwrap_or(false)
}

/// Resolve `--spec` / `--no-spec` with DSpark-weight auto detection.
pub(crate) fn resolve_spec_enabled(
    spec: bool,
    no_spec: bool,
    model_dir: Option<&Path>,
) -> bool {
    if spec {
        true
    } else if no_spec {
        false
    } else {
        model_dir.map(dspark_weights_present).unwrap_or(false)
    }
}

fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name).map(|v| v == "1").unwrap_or(false)
}

/// Resolve the residency profile path: explicit `BF_RESIDENCY_PROFILE` override
/// if set, otherwise the per-model default under `~/.cache/burger_factory/`.
pub(crate) fn resolve_residency_profile_path(model_dir: &Path) -> Option<PathBuf> {
    if let Some(raw) = std::env::var_os("BF_RESIDENCY_PROFILE") {
        if !raw.is_empty() {
            return Some(PathBuf::from(raw));
        }
    }
    DeepSeekV41Model::default_residency_profile_path(model_dir)
}

/// Load a persisted residency profile (or warm the lowest expert ids when
/// `BF_WARM_EXPERTS` is not `"0"` in `serve`, or `"1"` in `generate`) right
/// after model load.
pub(crate) fn warm_experts_if_configured(
    model: &mut DeepSeekV41Model,
    model_dir: &Path,
    label: &str,
) {
    let Some(path) = resolve_residency_profile_path(model_dir) else {
        return;
    };
    let default_warm_enabled = if label == "serve" {
        std::env::var("BF_WARM_EXPERTS")
            .map(|v| v != "0")
            .unwrap_or(true)
    } else {
        env_flag_enabled("BF_WARM_EXPERTS")
    };
    if path.is_file() {
        match ResidencyProfile::load_from_path(&path) {
            Ok(profile) => {
                let started = Instant::now();
                match model.warm_experts_from_profile(&profile) {
                    Ok(warmed) => eprintln!(
                        "[{label}] warmed {warmed} experts from profile {} in {:.2} s",
                        path.display(),
                        started.elapsed().as_secs_f64()
                    ),
                    Err(err) => eprintln!(
                        "[{label}] warning: failed to warm experts from profile {}: {err}",
                        path.display()
                    ),
                }
            }
            Err(err) => eprintln!(
                "[{label}] warning: failed to load residency profile {}: {err}",
                path.display()
            ),
        }
    } else if default_warm_enabled {
        let started = Instant::now();
        match model.warm_default_experts(None) {
            Ok(warmed) => eprintln!(
                "[{label}] warmed {warmed} default experts in {:.2} s",
                started.elapsed().as_secs_f64()
            ),
            Err(err) => eprintln!(
                "[{label}] warning: failed to warm default experts: {err}"
            ),
        }
    }
}

/// Export and persist the current residency profile when offloaded experts are
/// resident. Returns the saved path when a profile was written.
pub(crate) fn save_residency_profile_if_used(
    model: &DeepSeekV41Model,
    model_id: &str,
    model_dir: &Path,
) -> Result<Option<PathBuf>> {
    let profile = model.export_residency_profile(model_id);
    if !profile
        .layers
        .iter()
        .any(|layer| !layer.hot_experts.is_empty())
    {
        return Ok(None);
    }
    let Some(path) = resolve_residency_profile_path(model_dir) else {
        return Ok(None);
    };
    profile.save_to_path(&path)?;
    Ok(Some(path))
}

fn validate_args(args: &GenerateArgs) -> Result<()> {
    if args.max_seq_len == 0 || args.max_seq_len > 1_048_576 {
        bail!(
            "--max-seq-len must be in 1..=1048576, got {}",
            args.max_seq_len
        );
    }
    if !args.temperature.is_finite() || args.temperature < 0.0 {
        bail!(
            "--temperature must be finite and >= 0.0, got {}",
            args.temperature
        );
    }
    if !args.top_p.is_finite() || !(0.0..=1.0).contains(&args.top_p) {
        bail!("--top-p must be in 0.0..=1.0, got {}", args.top_p);
    }
    if let Some(fraction) = args.residency {
        residency::validate_residency_fraction(fraction)?;
    }
    if args.images.iter().any(|image| image.trim().is_empty()) {
        bail!("--image must not be empty");
    }
    Ok(())
}

/// Read an image argument supplied on the CLI. Accepts a local file path,
/// `file://` URI, `data:` URI, or raw base64 payload.
pub(crate) fn load_image_bytes(spec: &str) -> Result<Vec<u8>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        bail!("image input must not be empty");
    }
    if !trimmed.starts_with("data:")
        && !trimmed.starts_with("file://")
        && !trimmed.starts_with("http://")
        && !trimmed.starts_with("https://")
    {
        let path = PathBuf::from(trimmed);
        if path.is_file() {
            return std::fs::read(&path)
                .with_context(|| format!("failed to read image {}", path.display()));
        }
    }
    bf_tokenizer::vision::decode_data_uri_or_base64(trimmed)
        .with_context(|| format!("failed to decode image input {}", preview_arg(trimmed)))
}

fn preview_arg(value: &str) -> String {
    value.chars().take(80).collect()
}

/// Ensure `text` contains exactly `image_count` image placeholders. When the
/// user supplied no placeholder at all, placeholders are prepended so the
/// model sees the images before the prompt text.
pub(crate) fn ensure_image_placeholders(text: &str, image_count: usize) -> Result<String> {
    if image_count == 0 {
        return Ok(text.to_string());
    }
    let special_count = text.matches(IMAGE_PLACEHOLDER).count();
    if special_count == image_count {
        return Ok(text.to_string());
    }
    if special_count == 0 {
        let literal_count = text.matches("[image]").count();
        if literal_count == image_count {
            return Ok(text.replace("[image]", IMAGE_PLACEHOLDER));
        }
        if literal_count == 0 {
            let mut out = String::new();
            for _ in 0..image_count {
                out.push_str(IMAGE_PLACEHOLDER);
            }
            out.push_str(text);
            return Ok(out);
        }
    }
    bail!(
        "prompt contains {special_count} image placeholder(s) but {} image(s) were provided",
        image_count
    )
}

fn build_prompt(args: &GenerateArgs) -> Result<String> {
    let prompt = ensure_image_placeholders(&args.prompt, args.images.len())?;
    if args.raw {
        return Ok(prompt);
    }
    let mut messages = Vec::with_capacity(2);
    if let Some(system) = args.system.as_ref().filter(|s| !s.is_empty()) {
        messages.push(ChatMessage::system(system.clone()));
    }
    messages.push(ChatMessage::user(prompt));
    let thinking = args.thinking && !args.no_thinking;
    let (mode, effort) = if thinking {
        (ThinkingMode::Thinking, args.effort.reasoning_effort())
    } else {
        (ThinkingMode::Chat, ReasoningEffort::Off)
    };
    Ok(format_deepseek_v41_prompt(&messages, &[], mode, effort, true))
}

fn print_load_summary(
    args: &GenerateArgs,
    selection: &ResidencySelection,
    load_secs: f64,
    spec_enabled: bool,
) {
    eprintln!("[generate] model loaded in {:.2} s", load_secs);
    eprintln!(
        "[generate] expert residency: {}/{} = {:.2}% (resident experts {}/{})",
        selection.slot_capacity(),
        selection.num_experts(),
        selection.fraction() * 100.0,
        selection.resident_experts(),
        selection.total_experts()
    );
    eprintln!(
        "[generate] estimated VRAM footprint: {:.2} GiB",
        selection.estimated_vram_bytes() as f64 / GIB
    );
    eprintln!(
        "[generate] max_seq_len={} spec={} packed_scales={} residency_mode={}",
        args.max_seq_len,
        if spec_enabled { "on" } else { "off" },
        selection.layout.use_packed_scales,
        if selection.auto { "auto" } else { "explicit" }
    );
}

fn print_benchmark_summary(stats: &GenerationStats, spec_enabled: bool) {
    eprintln!("--- benchmark ---");
    eprintln!("prompt_tokens: {}", stats.prompt_tokens);
    eprintln!(
        "prefill: {:.4} s ({:.2} tok/s)",
        stats.prefill_secs, stats.prompt_tps
    );
    eprintln!("completion_tokens: {}", stats.completion_tokens);
    eprintln!(
        "decode: {:.4} s ({:.2} tok/s)",
        stats.decode_secs, stats.generation_tps
    );
    if spec_enabled {
        let spec = &stats.spec_stats;
        eprintln!("spec_rounds: {}", spec.total_rounds);
        eprintln!("spec_drafted: {}", spec.total_drafted);
        eprintln!("spec_accepted: {}", spec.total_accepted);
        eprintln!(
            "spec_acceptance_rate: {:.2}%",
            spec.acceptance_rate() * 100.0
        );
        eprintln!(
            "spec_mean_accepted_per_round: {:.2}",
            spec.mean_accepted_per_round()
        );
        eprintln!("spec_context_copy_hits: {}", spec.context_copy_hits);
        eprintln!("spec_dspark_hits: {}", spec.dspark_hits);
    } else {
        eprintln!("spec: disabled");
    }
}

fn json_f64(x: f64) -> serde_json::Value {
    if x.is_finite() {
        serde_json::Number::from_f64(x)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null)
    } else {
        serde_json::Value::String(x.to_string())
    }
}

/// Execute `bf generate`.
pub(crate) fn run(args: GenerateArgs) -> Result<()> {
    validate_args(&args)?;
    let raw_images = args
        .images
        .iter()
        .map(|spec| load_image_bytes(spec))
        .collect::<Result<Vec<_>>>()?;
    let vision_preprocess: Option<VisionPreprocessConfig> = if raw_images.is_empty() {
        None
    } else {
        Some(
            bf_models::deepseek_v41::load_vision_preprocess_config(&args.model)
                .with_context(|| {
                    format!(
                        "failed to read vision_config from {}",
                        args.model.display()
                    )
                })?
                .ok_or_else(|| {
                    anyhow!(
                        "--image requires a vision-enabled checkpoint (missing vision_config in {}/config.json)",
                        args.model.display()
                    )
                })?,
        )
    };
    let device = Device::system_default().map_err(|e| anyhow!("bf-metal error: {e}"))?;
    let info = device.info();
    let cfg = DeepSeekV41Config::from_model_dir(&args.model).with_context(|| {
        format!(
            "failed to read config.json from {}",
            args.model.display()
        )
    })?;
    let tokenizer = BfTokenizer::from_model_dir(&args.model).with_context(|| {
        format!("failed to load tokenizer from {}", args.model.display())
    })?;
    let spec_enabled = resolve_spec_enabled(args.spec, args.no_spec, Some(&args.model));
    let packed_scales = args.packed_scales && !args.no_packed_scales;
    let selection = residency::choose_residency(
        &cfg.text_config,
        info.recommended_max_working_set_bytes,
        args.max_seq_len,
        args.residency,
        packed_scales,
    )?;

    eprintln!("[generate] loading {} ...", args.model.display());
    let load_started = Instant::now();
    let mut runner = DeepSeekV41Runner::load(&device, &args.model, &selection.plan)
        .with_context(|| {
            format!(
                "failed to load DeepSeek-V4.1 model from {}",
                args.model.display()
            )
        })?;
    warm_experts_if_configured(runner.model_mut(), &args.model, "generate");
    let load_secs = load_started.elapsed().as_secs_f64();
    print_load_summary(&args, &selection, load_secs, spec_enabled);

    let prompt_text = build_prompt(&args)?;
    let PreparedMultimodalPrompt {
        tokens: prompt_tokens,
        images: vision_images,
        image_spans,
    } = if let Some(vision_cfg) = vision_preprocess.as_ref() {
        prepare_multimodal_prompt(&tokenizer, &prompt_text, &raw_images, vision_cfg)
            .context("failed to prepare multimodal prompt")?
    } else {
        let tokens = tokenizer
            .encode(&prompt_text, false)
            .context("failed to tokenize prompt")?;
        PreparedMultimodalPrompt {
            tokens,
            images: Vec::new(),
            image_spans: Vec::new(),
        }
    };
    if prompt_tokens.is_empty() {
        bail!("prompt produced zero tokens");
    }
    if !vision_images.is_empty() {
        eprintln!(
            "[generate] prepared {} image(s), expanded prompt to {} tokens",
            vision_images.len(),
            prompt_tokens.len()
        );
    }
    if prompt_tokens.len() > args.max_seq_len {
        bail!(
            "prompt length {} exceeds --max-seq-len {}",
            prompt_tokens.len(),
            args.max_seq_len
        );
    }
    let max_tokens = args
        .max_tokens
        .min(args.max_seq_len.saturating_sub(prompt_tokens.len()));
    let params = SamplingParams {
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: None,
        min_p: None,
        repetition_penalty: 1.0,
        seed: args.seed,
        max_tokens,
        stop_token_ids: vec![tokenizer.eos_token_id()],
        stop_sequences: Vec::new(),
    };
    let spec_config = SpecConfig {
        enabled: spec_enabled,
        ..SpecConfig::default()
    };
    let mut engine = InferenceEngine::with_config(
        runner,
        Some(tokenizer.clone()),
        SchedulerConfig::default(),
        spec_config,
    );

    let mut stdout = io::stdout();
    let mut emit = |delta: bf_engine::GenerationDelta| {
        if !delta.text.is_empty() {
            let _ = stdout.write_all(delta.text.as_bytes());
            let _ = stdout.flush();
        }
    };
    let result = if vision_images.is_empty() {
        engine
            .generate_blocking(&prompt_tokens, params, &mut emit)
            .context("generation failed")?
    } else {
        engine
            .generate_blocking_with_images(
                &prompt_tokens,
                &vision_images,
                params,
                &mut emit,
            )
            .context("generation failed")?
    };
    if !result.text.ends_with('\n') {
        let _ = stdout.write_all(b"\n");
        let _ = stdout.flush();
    }

    let stats = result.stats.clone();
    print_benchmark_summary(&stats, spec_enabled);

    if let Some(path) = &args.dump_tokens {
        let image_spans_json: Vec<serde_json::Value> = image_spans
            .iter()
            .map(|span| {
                json!({
                    "start_token": span.start_token,
                    "end_token": span.end_token,
                    "content_hash": format!("{:016x}", span.content_hash),
                })
            })
            .collect();
        let report = json!({
            "prompt_tokens": prompt_tokens,
            "generated_tokens": result.token_ids,
            "text": result.text,
            "num_images": vision_images.len(),
            "image_spans": image_spans_json,
            "prompt_tps": json_f64(stats.prompt_tps),
            "generation_tps": json_f64(stats.generation_tps),
            "residency": json_f64(selection.fraction()),
        });
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create --dump-tokens parent directory {}",
                    parent.display()
                )
            })?;
        }
        let encoded =
            serde_json::to_string_pretty(&report).context("failed to serialize token dump")?;
        std::fs::write(path, encoded)
            .with_context(|| format!("failed to write --dump-tokens {}", path.display()))?;
    }

    let save_profile = std::env::var("BF_SAVE_PROFILE")
        .map(|v| v != "0")
        .unwrap_or(true);
    if save_profile {
        let model_id = args
            .model
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty())
            .unwrap_or("model");
        match save_residency_profile_if_used(engine.backend().model(), model_id, &args.model) {
            Ok(Some(path)) => {
                eprintln!("[generate] saved residency profile to {}", path.display())
            }
            Ok(None) => {}
            Err(err) => eprintln!("[generate] warning: failed to save residency profile: {err}"),
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    #[test]
    fn ensure_image_placeholders_handles_auto_literal_and_mismatch() {
        assert_eq!(ensure_image_placeholders("hello", 0).unwrap(), "hello");
        assert_eq!(
            ensure_image_placeholders("describe", 1).unwrap(),
            format!("{IMAGE_PLACEHOLDER}describe")
        );
        assert_eq!(
            ensure_image_placeholders("[image] describe", 1).unwrap(),
            format!("{IMAGE_PLACEHOLDER} describe")
        );
        let two = ensure_image_placeholders(
            &format!("a {IMAGE_PLACEHOLDER} b {IMAGE_PLACEHOLDER}"),
            2,
        )
        .unwrap();
        assert_eq!(two.matches(IMAGE_PLACEHOLDER).count(), 2);
        assert!(ensure_image_placeholders("[image] x", 2).is_err());
        assert!(ensure_image_placeholders(
            &format!("{IMAGE_PLACEHOLDER} x"),
            2
        )
        .is_err());
    }

    #[test]
    fn load_image_bytes_accepts_path_and_data_uri() {
        let path = std::env::temp_dir().join(format!(
            "bf_cli_image_test_{}.png",
            std::process::id()
        ));
        let bytes = b"\x89PNG-test-bytes".to_vec();
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(load_image_bytes(path.to_str().unwrap()).unwrap(), bytes);
        let _ = std::fs::remove_file(&path);

        let uri = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&bytes)
        );
        assert_eq!(load_image_bytes(&uri).unwrap(), bytes);
        assert!(load_image_bytes("   ").is_err());
    }

    #[test]
    fn cli_parses_repeated_image_args() {
        use crate::{Cli, Command};
        use clap::Parser;

        let cli = Cli::try_parse_from([
            "bf",
            "generate",
            "--model",
            "/models/DeepSeek-V4.1-Flash",
            "--prompt",
            "describe",
            "--image",
            "a.png",
            "-i",
            "b.png",
        ])
        .unwrap();
        match cli.command {
            Command::Generate(args) => {
                assert_eq!(args.images, vec!["a.png", "b.png"]);
            }
            _ => panic!("expected generate"),
        }
    }

    #[test]
    fn max_seq_len_validation_accepts_up_to_one_million() {
        use crate::{Cli, Command};
        use clap::Parser;

        for (len, ok) in [(1_048_576usize, true), (1_048_577, false), (0, false)] {
            let len_arg = len.to_string();
            let cli = Cli::try_parse_from([
                "bf",
                "generate",
                "--model",
                "/models/DeepSeek-V4.1-Flash",
                "--max-seq-len",
                len_arg.as_str(),
            ])
            .unwrap();
            match cli.command {
                Command::Generate(args) => {
                    assert_eq!(validate_args(&args).is_ok(), ok, "max_seq_len={len}");
                }
                _ => panic!("expected generate"),
            }
        }
    }
}
