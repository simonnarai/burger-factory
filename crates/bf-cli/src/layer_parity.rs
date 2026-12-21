//! `bf layer-parity` — compare a single DeepSeek-V4.1 layer forward against
//! MLX/oMLX reference dumps produced by `scripts/layer_parity_mlx.py`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use bf_metal::Device;
use bf_models::deepseek_v41::{
    DeepSeekKernels, DeepSeekLayerWeights, ExpertLoad, LayerForwardArgs, LayerKvCache,
    LayerScratch, MlaDsaKernels, SharedLayerState, compute_engram_rows_for_chunk,
};
use bf_offload::EngramHasher;
use bf_tokenizer::{BfTokenizer, build_engram_token_map};
use bf_weights::{DeepSeekV41Config, SafetensorsStore};
use clap::Args;
use half::bf16;
use serde_json::json;

/// CLI arguments for `bf layer-parity`.
#[derive(Args, Debug, Clone)]
pub(crate) struct LayerParityArgs {
    /// Path to a DeepSeek-V4.1-Flash checkpoint directory.
    #[arg(long)]
    pub(crate) model: PathBuf,
    /// Reference dump directory produced by `scripts/layer_parity_mlx.py`.
    #[arg(long = "ref-dir")]
    pub(crate) ref_dir: PathBuf,
    /// Layer index to compare.
    #[arg(long, default_value_t = 0)]
    pub(crate) layer: usize,
    /// Optional comma-separated token ids when `<ref-dir>/tokens.json` is absent.
    #[arg(long)]
    pub(crate) tokens: Option<String>,
    /// Minimum cosine similarity required for `h_out`.
    #[arg(long, default_value_t = 0.999)]
    pub(crate) min_cosine: f64,
    /// Maximum absolute error allowed for `pre_out`.
    #[arg(long, default_value_t = 1e-2)]
    pub(crate) tol_pre_max: f64,
    /// Optional directory to write actual `h_out.f32.bin` and `pre_out.f32.bin`.
    #[arg(long)]
    pub(crate) out_dir: Option<PathBuf>,
}

struct CompareMetrics {
    max_abs_diff: f64,
    rms_err: f64,
    cosine_sim: f64,
}

fn compare(actual: &[f32], expected: &[f32]) -> Result<CompareMetrics> {
    if actual.len() != expected.len() {
        bail!(
            "tensor length mismatch: actual has {} values, reference has {} values",
            actual.len(),
            expected.len()
        );
    }
    if actual.is_empty() {
        return Ok(CompareMetrics {
            max_abs_diff: 0.0,
            rms_err: 0.0,
            cosine_sim: 1.0,
        });
    }
    let n = actual.len() as f64;
    let mut max_abs_diff = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&a, &b) in actual.iter().zip(expected.iter()) {
        let a = a as f64;
        let b = b as f64;
        let diff = (a - b).abs();
        if diff.is_nan() || diff > max_abs_diff {
            max_abs_diff = diff;
        }
        let d = a - b;
        sum_sq += d * d;
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }
    let rms_err = (sum_sq / n).sqrt();
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cosine_sim = if norm_a == 0.0 && norm_b == 0.0 {
        1.0
    } else if denom == 0.0 {
        0.0
    } else {
        dot / denom
    };
    Ok(CompareMetrics {
        max_abs_diff,
        rms_err,
        cosine_sim,
    })
}

fn read_optional_f32_bin(path: &Path) -> Result<Option<Vec<f32>>> {
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read reference tensor {}", path.display()))?;
    if bytes.len() % 4 != 0 {
        bail!(
            "reference FP32 tensor {} has byte length {} not divisible by 4",
            path.display(),
            bytes.len()
        );
    }
    Ok(Some(
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    ))
}

fn write_f32_bin(path: &Path, values: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, bytes).with_context(|| format!("failed to write {}", path.display()))
}

fn bf16_buffer_f32(buf: &bf_metal::Buffer, count: usize) -> Vec<f32> {
    let bytes = buf.as_bytes();
    let n = count.min(bytes.len() / 2);
    bytes[..n * 2]
        .chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

fn f32_buffer_values(buf: &bf_metal::Buffer, count: usize) -> Vec<f32> {
    let bytes = buf.as_bytes();
    let n = count.min(bytes.len() / 4);
    bytes[..n * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn load_tokens(args: &LayerParityArgs) -> Result<Vec<u32>> {
    let tokens_path = args.ref_dir.join("tokens.json");
    if tokens_path.is_file() {
        let text = std::fs::read_to_string(&tokens_path)
            .with_context(|| format!("failed to read {}", tokens_path.display()))?;
        let tokens: Vec<u32> = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {}", tokens_path.display()))?;
        return Ok(tokens);
    }
    if let Some(csv) = args.tokens.as_deref() {
        let mut tokens = Vec::new();
        for part in csv.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let token = part
                .parse::<u32>()
                .with_context(|| format!("invalid token id `{part}`"))?;
            tokens.push(token);
        }
        if !tokens.is_empty() {
            return Ok(tokens);
        }
    }
    bail!(
        "no tokens found: expected {} or --tokens",
        tokens_path.display()
    )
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

fn metrics_json(m: &CompareMetrics) -> serde_json::Value {
    json!({
        "max_abs_diff": json_f64(m.max_abs_diff),
        "rms_err": json_f64(m.rms_err),
        "cosine_sim": json_f64(m.cosine_sim),
    })
}

/// Execute `bf layer-parity`.
pub(crate) fn run(args: LayerParityArgs) -> Result<()> {
    let device = Device::system_default().map_err(|e| anyhow!("bf-metal error: {e}"))?;
    let queue = device
        .new_command_queue()
        .map_err(|e| anyhow!("bf-metal error: {e}"))?;
    let cfg = DeepSeekV41Config::from_model_dir(&args.model).with_context(|| {
        format!(
            "failed to read config.json from {}",
            args.model.display()
        )
    })?;
    let tc = &cfg.text_config;
    let store = SafetensorsStore::open_dir(&args.model)
        .with_context(|| format!("failed to open checkpoint {}", args.model.display()))?;
    let kernels = DeepSeekKernels::new(&device).context("failed to build DeepSeek kernels")?;
    let mla = MlaDsaKernels::new(&device).context("failed to build MLA-DSA kernels")?;
    let embed = store
        .load_to_metal(&device, "language_model.embed.weight")
        .context("failed to load embedding weights")?;
    let mut layer = DeepSeekLayerWeights::load_layer(
        &device,
        &store,
        tc,
        args.layer,
        ExpertLoad::AllResident {
            packed_scales: false,
        },
    )
    .with_context(|| format!("failed to load layer {}", args.layer))?;

    let tokens = load_tokens(&args)?;
    let t = tokens.len();
    if t == 0 {
        bail!("token list must not be empty");
    }
    let d = tc.hidden_size;
    let hc = tc.hc_mult;
    let mut scratch =
        LayerScratch::new(&device, tc, t.max(16), 256).context("failed to allocate scratch")?;
    let mut shared = SharedLayerState::with_idx_buffer(&device, t.max(16), tc.index_topk.max(1))
        .context("failed to allocate shared layer state")?;
    let mut cache =
        LayerKvCache::new(&device, tc, args.layer, 256).context("failed to allocate KV cache")?;

    scratch.fill_tokens(&tokens);
    scratch.fill_pre_identity(t);

    let cb0 = queue
        .new_command_buffer()
        .map_err(|e| anyhow!("bf-metal error: {e}"))?;
    {
        let mut enc = cb0
            .new_compute_encoder()
            .map_err(|e| anyhow!("bf-metal error: {e}"))?;
        mla.embed_lookup_bf16(
            &mut enc,
            &scratch.token_ids,
            &embed,
            &scratch.h,
            t as u32,
            d as u32,
            hc as u32,
            tc.vocab_size as u32,
        );
        enc.memory_barrier_buffers();
        enc.end();
    }
    cb0.commit();
    cb0.wait_until_completed()
        .map_err(|e| anyhow!("bf-metal error: {e}"))?;

    let h_in_actual = bf16_buffer_f32(&scratch.h, t * hc * d);
    let h_in_ref = read_optional_f32_bin(&args.ref_dir.join("h_in.f32.bin"))?;

    let engram_rows: Option<Vec<u64>> = if let Some(table_idx) = layer.engram_table_index {
        let tok = BfTokenizer::from_model_dir(&args.model).context("failed to load tokenizer")?;
        let (token_map, _) =
            build_engram_token_map(&tok).context("failed to build Engram token map")?;
        let mapped_pad = token_map
            .get(cfg.pad_token_id.unwrap_or(2) as usize)
            .copied()
            .unwrap_or(0);
        let hasher = EngramHasher::deepseek_v41().with_pad_id(mapped_pad);
        let history = vec![-1i64; tc.engram_max_ngram_size.saturating_sub(1)];
        let (rows_by_layer, _) = compute_engram_rows_for_chunk(
            &hasher,
            Some(token_map.as_slice()),
            &tokens,
            &history,
            0,
            tc.engram_max_ngram_size,
        );
        rows_by_layer.get(table_idx).cloned()
    } else {
        None
    };

    let cb1 = queue
        .new_command_buffer()
        .map_err(|e| anyhow!("bf-metal error: {e}"))?;
    let committed = layer
        .forward(
            LayerForwardArgs {
                cfg: tc,
                kernels: &kernels,
                mla_kernels: &mla,
                scratch: &mut scratch,
                shared: &mut shared,
                cache: &mut cache,
                device: &device,
                start_pos: 0,
                t,
                engram_row_ids: engram_rows.as_deref(),
                capture_out: None,
                offload: None,
            },
            &cb1,
            &queue,
        )
        .with_context(|| format!("layer {} forward failed", args.layer))?;
    if !committed {
        cb1.commit();
        cb1.wait_until_completed()
            .map_err(|e| anyhow!("bf-metal error: {e}"))?;
    }

    let h_out_actual = bf16_buffer_f32(&scratch.h, t * hc * d);
    let pre_out_actual = f32_buffer_values(&scratch.pre, t * hc);

    let h_out_ref = read_optional_f32_bin(&args.ref_dir.join("h_out.f32.bin"))?
        .ok_or_else(|| anyhow!("missing reference {}", args.ref_dir.join("h_out.f32.bin").display()))?;
    let pre_out_ref = read_optional_f32_bin(&args.ref_dir.join("pre_out.f32.bin"))?
        .ok_or_else(|| anyhow!("missing reference {}", args.ref_dir.join("pre_out.f32.bin").display()))?;

    let h_metrics = compare(&h_out_actual, &h_out_ref)?;
    let pre_metrics = compare(&pre_out_actual, &pre_out_ref)?;
    let h_in_metrics = match h_in_ref.as_ref() {
        Some(reference) => Some(compare(&h_in_actual, reference)?),
        None => None,
    };

    if let Some(out_dir) = &args.out_dir {
        std::fs::create_dir_all(out_dir).with_context(|| {
            format!("failed to create --out-dir {}", out_dir.display())
        })?;
        write_f32_bin(&out_dir.join("h_out.f32.bin"), &h_out_actual)?;
        write_f32_bin(&out_dir.join("pre_out.f32.bin"), &pre_out_actual)?;
    }

    let passed =
        h_metrics.cosine_sim >= args.min_cosine && pre_metrics.max_abs_diff <= args.tol_pre_max;
    let report = json!({
        "passed": passed,
        "layer": args.layer,
        "tokens": tokens,
        "h_out": metrics_json(&h_metrics),
        "pre_out": metrics_json(&pre_metrics),
        "h_in": h_in_metrics.as_ref().map(metrics_json),
        "min_cosine": json_f64(args.min_cosine),
        "tol_pre_max": json_f64(args.tol_pre_max),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);

    if !passed {
        bail!(
            "layer {} parity failed: h_out cosine {:.6} (min {:.6}), pre_out max_abs_diff {:.6e} (tol {:.6e})",
            args.layer,
            h_metrics.cosine_sim,
            args.min_cosine,
            pre_metrics.max_abs_diff,
            args.tol_pre_max
        );
    }
    Ok(())
}
