//! `bf transcribe` — standalone native Metal Nemotron-3.5-Transcribe CLI runner.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use bf_metal::Device;
use bf_models::nemotron::{
    NemotronTranscribeRunner, TranscribeOptions, TranscribeOutput, TranscribeTask,
};
use clap::Args;

use crate::GIB;

/// CLI arguments for `bf transcribe`.
#[derive(Args, Debug, Clone)]
pub(crate) struct TranscribeArgs {
    /// Path to a Nemotron-3.5-Transcribe checkpoint directory.
    #[arg(long)]
    pub(crate) model: PathBuf,
    /// Path to an input audio file (WAV, MP3, M4A, FLAC, Opus, etc.).
    #[arg(long)]
    pub(crate) audio: PathBuf,
    /// Enable speaker-attributed diarization (`saa` task with `<spk:N>` turns).
    #[arg(long)]
    pub(crate) diarize: bool,
    /// Compute CTC word-level timestamps when the checkpoint supports them.
    #[arg(long)]
    pub(crate) word_timestamps: bool,
    /// Disable speculative MTP draft decoding.
    #[arg(long)]
    pub(crate) no_spec: bool,
    /// Maximum number of generated tokens.
    #[arg(long, default_value_t = 16_384)]
    pub(crate) max_tokens: usize,
    /// Optional vocabulary/context prompt passed as Nemotron `system_prompt`.
    #[arg(long)]
    pub(crate) prompt: Option<String>,
    /// Optional language hint (e.g. `en`, `zh`, `ja`).
    #[arg(long)]
    pub(crate) language: Option<String>,
    /// Emit structured JSON (`TranscribeOutput`) instead of plain text.
    #[arg(long)]
    pub(crate) json: bool,
    /// Optional output file path (defaults to stdout).
    #[arg(long)]
    pub(crate) output: Option<PathBuf>,
}

fn format_output(out: &TranscribeOutput, args: &TranscribeArgs) -> Result<String> {
    if args.json {
        return serde_json::to_string_pretty(out).context("failed to serialize transcription JSON");
    }
    if args.diarize && !out.segments.is_empty() {
        let mut lines = Vec::with_capacity(out.segments.len());
        for seg in &out.segments {
            let speaker = seg.speaker.as_deref().unwrap_or("?");
            lines.push(format!(
                "[{:.2}s - {:.2}s] <spk:{}> {}",
                seg.start,
                seg.end,
                speaker,
                seg.text.trim()
            ));
        }
        return Ok(lines.join("\n"));
    }
    Ok(out.text.clone())
}

pub(crate) fn run(args: TranscribeArgs) -> Result<()> {
    if args.max_tokens == 0 {
        anyhow::bail!("--max-tokens must be greater than 0");
    }

    let device = Arc::new(Device::system_default().map_err(|e| anyhow!("bf-metal error: {e}"))?);
    let load_started = Instant::now();
    let runner = NemotronTranscribeRunner::load(&args.model, device).with_context(|| {
        format!(
            "failed to load Nemotron-3.5-Transcribe from {}",
            args.model.display()
        )
    })?;
    let load_secs = load_started.elapsed().as_secs_f64();

    let audio_bytes = std::fs::read(&args.audio)
        .with_context(|| format!("failed to read audio file {}", args.audio.display()))?;
    let filename_hint = args.audio.file_name().and_then(|n| n.to_str());

    let opts = TranscribeOptions {
        task: if args.diarize {
            TranscribeTask::Saa
        } else {
            TranscribeTask::Asr
        },
        prompt: None,
        system_prompt: args.prompt.clone(),
        language: args.language.clone(),
        max_tokens: args.max_tokens,
        word_timestamps: args.word_timestamps,
        diarize: args.diarize,
        speculative: !args.no_spec,
        ..TranscribeOptions::default()
    };

    eprintln!(
        "[transcribe] loaded {} ({:.2} GiB) in {:.2} s | transcribing {} ({:.2} MiB, task={}, word_ts={}, spec={})",
        runner.model_id(),
        runner.memory_bytes() as f64 / GIB,
        load_secs,
        args.audio.display(),
        audio_bytes.len() as f64 / (1024.0 * 1024.0),
        opts.task.as_str(),
        opts.word_timestamps,
        opts.speculative,
    );

    let run_started = Instant::now();
    let out = runner
        .transcribe_audio_bytes(&audio_bytes, filename_hint, &opts)
        .context("transcription failed")?;
    let wall_secs = run_started.elapsed().as_secs_f64();
    let rtfx = if wall_secs > 0.0 {
        out.duration_secs / wall_secs
    } else {
        0.0
    };
    let decode_tps = if out.decode_ms > 0.0 {
        out.generation_tokens as f64 / (out.decode_ms / 1000.0)
    } else {
        0.0
    };
    eprintln!(
        "[transcribe] done audio={:.2}s wall={:.2}s RTFx={:.1}x | perception={:.0}ms prefill={:.0}ms decode={:.0}ms align={:.0}ms | tokens=({} prompt, {} gen, {:.1} tok/s, finish={})",
        out.duration_secs,
        wall_secs,
        rtfx,
        out.perception_ms,
        out.prefill_ms,
        out.decode_ms,
        out.align_ms,
        out.prompt_tokens,
        out.generation_tokens,
        decode_tps,
        out.finish_reason,
    );

    let formatted = format_output(&out, &args)?;
    if let Some(output_path) = args.output.as_ref() {
        std::fs::write(output_path, formatted.as_bytes())
            .with_context(|| format!("failed to write output to {}", output_path.display()))?;
        eprintln!("[transcribe] wrote {}", output_path.display());
    } else {
        println!("{formatted}");
    }
    Ok(())
}
