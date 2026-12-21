//! High-level Nemotron-3.5-Transcribe inference runner (audio -> perception -> Nemotron-H + MTP -> CTC alignment).

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use bf_metal::{CommandQueue, Device};
use bf_tokenizer::BfTokenizer;
use serde::{Deserialize, Serialize};

use super::audio;
use super::config::NemotronTranscribeConfig;
use super::kernels::NemotronKernels;
use super::model::NemotronHModel;
use super::perception::{CtcTimestampHead, Perception, ShardReader};
use super::timestamps::{
    AlignedWord, AlignmentTokenizer, SentencePieceTokenizer, align_words, group_nemotron_turns,
    resolve_prompt, speaker_segments,
};

/// Supported Nemotron-3.5-Transcribe task modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TranscribeTask {
    #[default]
    Asr,
    /// Speaker-attributed ASR (`<spk:0>`..`<spk:7>` turns).
    Saa,
    /// Rich transcription with `<ev:*>` and `<sty:*>` tags.
    Rich,
    Translate,
    Qa,
}

impl TranscribeTask {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Asr => "asr",
            Self::Saa => "saa",
            Self::Rich => "rich",
            Self::Translate => "translate",
            Self::Qa => "qa",
        }
    }
}

/// Parameters for a single Nemotron transcription request.
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    pub task: TranscribeTask,
    pub prompt: Option<String>,
    pub system_prompt: Option<String>,
    pub language: Option<String>,
    pub hotwords: Option<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: Option<f32>,
    pub word_timestamps: bool,
    pub diarize: bool,
    pub speculative: bool,
    pub num_draft_tokens: usize,
    pub prefill_step_size: usize,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            task: TranscribeTask::Asr,
            prompt: None,
            system_prompt: None,
            language: None,
            hotwords: None,
            max_tokens: 16384,
            temperature: 0.0,
            top_p: 1.0,
            repetition_penalty: None,
            word_timestamps: false,
            diarize: false,
            speculative: true,
            num_draft_tokens: 4,
            prefill_step_size: 512,
        }
    }
}

/// Word-level timestamp entry compatible with OpenAI / oMLX / Transcriber responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscribeWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// Segment / speaker turn entry compatible with OpenAI / oMLX / Transcriber responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscribeSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<TranscribeWord>>,
}

/// Complete output from `NemotronTranscribeRunner::transcribe_*`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscribeOutput {
    /// Clean transcript text (with `<spk:N>` tags stripped when diarized).
    pub text: String,
    /// Raw model output text before stripping speaker tags.
    pub raw_text: String,
    pub language: Option<String>,
    pub duration_secs: f64,
    pub segments: Vec<TranscribeSegment>,
    pub prompt_tokens: usize,
    pub generation_tokens: usize,
    pub finish_reason: String,
    pub perception_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub align_ms: f64,
}

enum LoadedAlignmentTokenizer {
    SentencePiece(SentencePieceTokenizer),
    HuggingFace(BfTokenizer),
}

impl AlignmentTokenizer for LoadedAlignmentTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::SentencePiece(sp) => sp.encode(text),
            Self::HuggingFace(hf) => hf.encode(text, false).unwrap_or_default(),
        }
    }

    fn piece_to_id(&self, piece: &str) -> u32 {
        match self {
            Self::SentencePiece(sp) => sp.piece_to_id(piece),
            Self::HuggingFace(hf) => hf.token_to_id(piece).unwrap_or_else(|| self.unk_id()),
        }
    }

    fn unk_id(&self) -> u32 {
        match self {
            Self::SentencePiece(sp) => sp.unk_id(),
            Self::HuggingFace(hf) => hf
                .token_to_id("<unk>")
                .or_else(|| hf.token_to_id("[UNK]"))
                .unwrap_or(0),
        }
    }
}

/// Loaded native Metal 4 Nemotron-3.5-Transcribe model and inference runner.
pub struct NemotronTranscribeRunner {
    model_id: String,
    cfg: NemotronTranscribeConfig,
    device: Arc<Device>,
    queue: Mutex<CommandQueue>,
    kernels: NemotronKernels,
    perception: Perception,
    llm: NemotronHModel,
    ctc_head: Option<CtcTimestampHead>,
    align_tokenizer: Option<LoadedAlignmentTokenizer>,
    tokenizer: BfTokenizer,
    audio_token_id: u32,
    special_tokens: Vec<String>,
    memory_bytes: u64,
}

impl NemotronTranscribeRunner {
    /// Load Nemotron-3.5-Transcribe weights (`perception`, `llm`, optional `mtp` & `ctc`) onto `device`.
    pub fn load(model_dir: &Path, device: Arc<Device>) -> Result<Self> {
        let cfg = NemotronTranscribeConfig::from_model_dir(model_dir)?;
        let kernels = NemotronKernels::new(&device)
            .context("compiling Nemotron Metal kernels")?;
        let queue = device
            .new_command_queue()
            .context("creating Metal command queue for Nemotron")?;
        let store = ShardReader::open_dir(model_dir)?;

        let perception = Perception::load(&store, &device, &cfg)
            .context("loading Nemotron perception tower")?;
        let llm = NemotronHModel::load(&store, &device, &cfg.llm_config, cfg.mtp.as_ref())
            .context("loading Nemotron-H language backbone")?;
        let ctc_head = CtcTimestampHead::load_if_present(&store, &device, &cfg)
            .context("loading optional Nemotron CTC timestamp head")?;

        let align_tokenizer = if ctc_head.is_some() {
            load_alignment_tokenizer_from_shards(model_dir, &store)?
        } else {
            None
        };

        let tokenizer = BfTokenizer::from_model_dir(model_dir)
            .context("loading Nemotron tokenizer.json")?;
        let audio_tag_ids = tokenizer
            .encode(&cfg.audio_locator_tag, false)
            .context("encoding audio locator tag")?;
        let audio_token_id = if audio_tag_ids.len() == 1 {
            audio_tag_ids[0]
        } else if let Some(id) = tokenizer.token_to_id(&cfg.audio_locator_tag) {
            id
        } else {
            bail!(
                "checkpoint tokenizer must contain {:?} as a single token (got {} tokens)",
                cfg.audio_locator_tag,
                audio_tag_ids.len()
            );
        };

        let special_tokens = collect_special_tokens(&tokenizer);
        let memory_bytes = perception.memory_bytes
            + llm.memory_bytes
            + ctc_head.as_ref().map_or(0, |c| c.memory_bytes);
        let model_id = model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("nemotron-transcribe")
            .to_string();

        tracing::info!(
            model_id = %model_id,
            memory_mib = memory_bytes / (1024 * 1024),
            has_mtp = llm.has_mtp(),
            has_ctc = ctc_head.is_some(),
            has_align_tokenizer = align_tokenizer.is_some(),
            "loaded Nemotron-3.5-Transcribe runner"
        );

        Ok(Self {
            model_id,
            cfg,
            device,
            queue: Mutex::new(queue),
            kernels,
            perception,
            llm,
            ctc_head,
            align_tokenizer,
            tokenizer,
            audio_token_id,
            special_tokens,
            memory_bytes,
        })
    }

    /// Decode encoded audio bytes (WAV, MP3, M4A, FLAC, Opus, etc.) and transcribe.
    pub fn transcribe_audio_bytes(
        &self,
        audio_bytes: &[u8],
        filename_hint: Option<&str>,
        opts: &TranscribeOptions,
    ) -> Result<TranscribeOutput> {
        let pcm = audio::decode_audio_to_mono_16k(
            audio_bytes,
            filename_hint,
            self.cfg.mel.sampling_rate,
        )?;
        self.transcribe_pcm_16k(&pcm, opts)
    }

    /// Transcribe mono 16 kHz float32 PCM samples directly.
    pub fn transcribe_pcm_16k(
        &self,
        audio_16k: &[f32],
        opts: &TranscribeOptions,
    ) -> Result<TranscribeOutput> {
        let effective_task = if opts.diarize && opts.task == TranscribeTask::Asr {
            TranscribeTask::Saa
        } else {
            opts.task
        };

        if opts.word_timestamps {
            if !matches!(
                effective_task,
                TranscribeTask::Asr | TranscribeTask::Saa | TranscribeTask::Rich
            ) {
                bail!("word timestamps require a transcription task (asr, saa, or rich)");
            }
            if self.ctc_head.is_none() || self.align_tokenizer.is_none() {
                bail!(
                    "word timestamps require CTC weights and an alignment tokenizer in the checkpoint"
                );
            }
        }

        let hotword_vec: Vec<&str> = opts
            .hotwords
            .as_deref()
            .map(|s| s.split(',').map(str::trim).filter(|w| !w.is_empty()).collect())
            .unwrap_or_default();
        let hotwords_opt = (!hotword_vec.is_empty()).then_some(hotword_vec.as_slice());

        let resolved_prompt = resolve_prompt(
            effective_task.as_str(),
            opts.prompt.as_deref(),
            opts.language.as_deref(),
            hotwords_opt,
            &self.cfg.audio_locator_tag,
        )?;

        let (prompt_ids, audio_pos) = build_prompt_token_ids(
            &self.tokenizer,
            opts.system_prompt.as_deref(),
            &resolved_prompt,
            self.audio_token_id,
        )?;

        let duration_secs = audio_16k.len() as f64 / self.cfg.mel.sampling_rate as f64;
        let queue = self
            .queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        // 1. Perception pass (log-mel + ASR + Sortformer AOSC + speaker fusion + proj).
        let t_perc = Instant::now();
        let perc = self.perception.forward(
            &self.kernels,
            &self.device,
            &queue,
            audio_16k,
            opts.word_timestamps,
        )?;
        let perception_ms = t_perc.elapsed().as_secs_f64() * 1000.0;

        // 2. Splice audio embeddings into prompt token embeddings.
        let expanded_ids = splice_audio_placeholders(
            &prompt_ids,
            audio_pos,
            perc.num_audio_tokens,
            self.cfg.pad_token_id,
        );
        let input_embeddings = self.llm.build_multimodal_embeddings(
            &self.kernels,
            &self.device,
            &queue,
            &expanded_ids,
            audio_pos,
            &perc.audio_embeds,
            perc.num_audio_tokens,
        )?;

        // 3. Nemotron-H prefill + decode (with optional greedy MTP speculative decoding).
        let gen_out = self.llm.generate(
            &self.kernels,
            &self.device,
            &queue,
            &expanded_ids,
            &input_embeddings,
            &self.cfg.eos_token_ids,
            opts.max_tokens,
            opts.temperature,
            opts.top_p,
            opts.repetition_penalty,
            opts.speculative,
            opts.num_draft_tokens,
            opts.prefill_step_size,
        )?;

        let raw_text = self
            .tokenizer
            .decode(&gen_out.tokens, false)
            .context("decoding generated token IDs")?
            .trim()
            .to_string();

        // 4. Optional CTC word-timestamp alignment + speaker turn grouping.
        let t_align = Instant::now();
        let aligned_words = if opts.word_timestamps && !raw_text.is_empty() {
            let ctc = self.ctc_head.as_ref().expect("validated above");
            let align_tok = self.align_tokenizer.as_ref().expect("validated above");
            let asr_states = perc
                .asr_states
                .as_ref()
                .context("missing ASR encoder states for CTC alignment")?;
            let spk_probs = perc
                .speaker_probs
                .as_deref()
                .context("missing speaker probabilities for CTC alignment")?;
            let special_refs: Vec<&str> = self.special_tokens.iter().map(String::as_str).collect();
            let speaker_frame_secs =
                self.cfg.mel.hop_length as f64 / self.cfg.mel.sampling_rate as f64;

            Some(align_words(
                &raw_text,
                align_tok,
                ctc.blank_id(),
                spk_probs,
                perc.num_audio_tokens * self.cfg.asr_encoder.subsampling_factor,
                self.cfg.diarization.num_speakers,
                duration_secs,
                self.cfg.asr_encoder.subsampling_factor,
                ctc.upsampling_factor(),
                opts.language.as_deref(),
                &special_refs,
                Some(speaker_frame_secs),
                |columns| {
                    ctc.compute_compact_log_probs(
                        &self.kernels,
                        &self.device,
                        &queue,
                        asr_states,
                        perc.num_audio_tokens,
                        &self.cfg.pe_encoder,
                        columns,
                    )
                },
            )?)
        } else {
            None
        };
        let align_ms = if opts.word_timestamps {
            t_align.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };

        let diarized = opts.diarize || effective_task == TranscribeTask::Saa;
        let (text, segments) = build_output_segments(
            &raw_text,
            duration_secs,
            diarized,
            aligned_words.as_deref(),
        )?;

        Ok(TranscribeOutput {
            text,
            raw_text,
            language: opts.language.clone(),
            duration_secs,
            segments,
            prompt_tokens: expanded_ids.len(),
            generation_tokens: gen_out.tokens.len(),
            finish_reason: gen_out.finish_reason,
            perception_ms,
            prefill_ms: gen_out.prefill_ms,
            decode_ms: gen_out.decode_ms,
            align_ms,
        })
    }

    /// Model directory ID (basename).
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Total allocated GPU/Metal weight memory in bytes.
    pub fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Maximum sequence length supported by the Nemotron-H backbone.
    pub fn max_context_length(&self) -> usize {
        self.llm.max_context_length()
    }
}

// ---------------------------------------------------------------------------
// Alignment tokenizer loading & pure formatting helpers
// ---------------------------------------------------------------------------

fn load_alignment_tokenizer_from_shards(
    model_dir: &Path,
    store: &ShardReader,
) -> Result<Option<LoadedAlignmentTokenizer>> {
    let align_dir = model_dir.join("alignment_tokenizer");
    let json_path = align_dir.join("tokenizer.json");
    if json_path.is_file() {
        let tok = BfTokenizer::from_model_dir(&align_dir)
            .with_context(|| format!("loading `{}`", json_path.display()))?;
        return Ok(Some(LoadedAlignmentTokenizer::HuggingFace(tok)));
    }
    let sp_path = align_dir.join("tokenizer.model");
    if sp_path.is_file() {
        let bytes = std::fs::read(&sp_path)
            .with_context(|| format!("reading `{}`", sp_path.display()))?;
        let sp = SentencePieceTokenizer::from_model_proto(&bytes)?;
        return Ok(Some(LoadedAlignmentTokenizer::SentencePiece(sp)));
    }
    let key = "ctc_timestamp.tokenizer.model_proto";
    if store.contains(key) {
        let bytes = store.read_bytes(key)?;
        let sp = SentencePieceTokenizer::from_model_proto(&bytes)?;
        return Ok(Some(LoadedAlignmentTokenizer::SentencePiece(sp)));
    }
    Ok(None)
}

fn collect_special_tokens(tokenizer: &BfTokenizer) -> Vec<String> {
    let mut out = Vec::new();
    for tok in tokenizer.inner().get_added_tokens_decoder().values() {
        if tok.special && !tok.content.is_empty() {
            out.push(tok.content.clone());
        }
    }
    out
}

/// Format the 3 Nemotron-3.5 chat turns independently (no BOS) and locate the
/// single `<|audio|>` token position.
pub(crate) fn build_prompt_token_ids(
    tokenizer: &BfTokenizer,
    system_prompt: Option<&str>,
    user_prompt: &str,
    audio_token_id: u32,
) -> Result<(Vec<u32>, usize)> {
    let turns = [
        format!("<|im_start|>system\n{}<|im_end|>\n", system_prompt.unwrap_or("")),
        format!("<|im_start|>user\n{user_prompt}<|im_end|>\n"),
        "<|im_start|>assistant\n<think></think>".to_string(),
    ];
    let mut ids = Vec::new();
    for turn in &turns {
        ids.extend(tokenizer.encode(turn, false)?);
    }
    let mut audio_pos = None;
    let mut count = 0usize;
    for (i, &id) in ids.iter().enumerate() {
        if id == audio_token_id {
            audio_pos = Some(i);
            count += 1;
        }
    }
    if count != 1 {
        bail!("expected exactly one audio token in formatted prompt (found {count})");
    }
    Ok((ids, audio_pos.expect("count == 1")))
}

/// Replace the single `<|audio|>` token at `audio_pos` with `num_audio_tokens`
/// copies of `pad_token_id`, keeping token/embedding lengths synchronized.
pub(crate) fn splice_audio_placeholders(
    prompt_ids: &[u32],
    audio_pos: usize,
    num_audio_tokens: usize,
    pad_token_id: u32,
) -> Vec<u32> {
    let mut expanded = Vec::with_capacity(prompt_ids.len() - 1 + num_audio_tokens);
    expanded.extend_from_slice(&prompt_ids[..audio_pos]);
    expanded.resize(audio_pos + num_audio_tokens, pad_token_id);
    expanded.extend_from_slice(&prompt_ids[audio_pos + 1..]);
    expanded
}

/// Assemble clean transcript text and OpenAI/oMLX-compatible segments from raw
/// decoder output and optional CTC aligned words.
///
/// Speaker labels match `omlx/engine/stt.py` (`"0"`, `"1"`, ...).
pub(crate) fn build_output_segments(
    raw_text: &str,
    duration_secs: f64,
    diarize_requested: bool,
    aligned_words: Option<&[AlignedWord]>,
) -> Result<(String, Vec<TranscribeSegment>)> {
    let raw_trimmed = raw_text.trim();
    if raw_trimmed.is_empty() {
        return Ok((String::new(), Vec::new()));
    }

    let has_spk_tags = has_speaker_tag(raw_trimmed);
    let is_diarized = diarize_requested || has_spk_tags;

    if let Some(words) = aligned_words {
        if words.is_empty() {
            let plain = if is_diarized {
                speaker_segments(raw_trimmed)
                    .into_iter()
                    .map(|s| s.text)
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                raw_trimmed.to_string()
            };
            return Ok((plain, Vec::new()));
        }

        let (plain, turns) = group_nemotron_turns(raw_trimmed, words)?;

        // Match each turn's words using the same per-speaker cursor order as group_nemotron_turns.
        let mut by_spk: HashMap<Option<usize>, Vec<&AlignedWord>> = HashMap::new();
        for w in words {
            by_spk.entry(w.speaker).or_default().push(w);
        }
        let mut used: HashMap<Option<usize>, usize> = by_spk.keys().map(|&k| (k, 0usize)).collect();

        let mut segments = Vec::with_capacity(turns.len());
        for turn in turns {
            let tag = Some(turn.speaker);
            let queue = by_spk.get(&tag).map(Vec::as_slice).unwrap_or(&[]);
            let cursor = used.entry(tag).or_insert(0);
            let mut pos = 0usize;
            let mut turn_words = Vec::new();
            while *cursor < queue.len() {
                let w = queue[*cursor];
                let Some(rel) = turn.text[pos..].find(&w.text) else {
                    break;
                };
                pos += rel + w.text.len();
                *cursor += 1;
                turn_words.push(TranscribeWord {
                    word: w.text.clone(),
                    start: w.start,
                    end: w.end,
                    probability: None,
                    speaker: is_diarized.then(|| turn.speaker.to_string()),
                });
            }
            segments.push(TranscribeSegment {
                start: turn.start,
                end: turn.end,
                text: turn.text,
                speaker: is_diarized.then(|| turn.speaker.to_string()),
                words: Some(turn_words),
            });
        }
        return Ok((plain, segments));
    }

    if is_diarized {
        let spk_segs = speaker_segments(raw_trimmed);
        let plain = spk_segs
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let single = spk_segs.len() == 1;
        let segments = spk_segs
            .into_iter()
            .map(|s| TranscribeSegment {
                start: 0.0,
                end: if single { duration_secs } else { 0.0 },
                text: s.text,
                speaker: s.speaker.map(|id| id.to_string()),
                words: None,
            })
            .collect();
        return Ok((plain, segments));
    }

    Ok((
        raw_trimmed.to_string(),
        vec![TranscribeSegment {
            start: 0.0,
            end: duration_secs,
            text: raw_trimmed.to_string(),
            speaker: None,
            words: None,
        }],
    ))
}

fn has_speaker_tag(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 7 <= bytes.len() {
        if bytes[i] == b'<' && bytes[i + 1..i + 5].eq_ignore_ascii_case(b"spk:") {
            let mut j = i + 5;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 5 && j < bytes.len() && bytes[j] == b'>' {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runner_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NemotronTranscribeRunner>();
    }

    #[test]
    fn splices_audio_placeholders_preserving_prefix_and_suffix() {
        let prompt = vec![10u32, 11, 99, 12, 13];
        let expanded = splice_audio_placeholders(&prompt, 2, 4, 0);
        assert_eq!(expanded, vec![10, 11, 0, 0, 0, 0, 12, 13]);

        let collapsed = splice_audio_placeholders(&prompt, 2, 1, 0);
        assert_eq!(collapsed, vec![10, 11, 0, 12, 13]);
    }

    #[test]
    fn build_output_segments_covers_asr_and_saa_modes() {
        // Plain ASR without word timestamps.
        let (text, segs) = build_output_segments("Hello world.", 2.5, false, None).unwrap();
        assert_eq!(text, "Hello world.");
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].speaker, None);
        assert_eq!(segs[0].end, 2.5);
        assert!(segs[0].words.is_none());

        // SAA without word timestamps.
        let raw_saa = "<spk:0> Hi there. <spk:1> General Kenobi.";
        let (text, segs) = build_output_segments(raw_saa, 4.0, true, None).unwrap();
        assert_eq!(text, "Hi there. General Kenobi.");
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].speaker.as_deref(), Some("0"));
        assert_eq!(segs[0].text, "Hi there.");
        assert_eq!(segs[1].speaker.as_deref(), Some("1"));
        assert_eq!(segs[1].text, "General Kenobi.");

        // ASR with word timestamps keeps speaker=None.
        let asr_words = vec![
            AlignedWord {
                text: "Hello".to_string(),
                start: 0.1,
                end: 0.4,
                speaker: Some(0),
            },
            AlignedWord {
                text: "world.".to_string(),
                start: 0.45,
                end: 0.9,
                speaker: Some(0),
            },
        ];
        let (text, segs) =
            build_output_segments("Hello world.", 1.2, false, Some(&asr_words)).unwrap();
        assert_eq!(text, "Hello world.");
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].speaker, None);
        let ws = segs[0].words.as_ref().unwrap();
        assert_eq!(ws.len(), 2);
        assert_eq!(ws[0].speaker, None);
        assert_eq!(ws[0].word, "Hello");

        // SAA with word timestamps attaches words and speaker IDs per turn.
        let saa_words = vec![
            AlignedWord {
                text: "Hi".to_string(),
                start: 0.0,
                end: 0.2,
                speaker: Some(0),
            },
            AlignedWord {
                text: "there.".to_string(),
                start: 0.2,
                end: 0.5,
                speaker: Some(0),
            },
            AlignedWord {
                text: "General".to_string(),
                start: 0.6,
                end: 1.0,
                speaker: Some(1),
            },
            AlignedWord {
                text: "Kenobi.".to_string(),
                start: 1.0,
                end: 1.4,
                speaker: Some(1),
            },
        ];
        let (text, segs) =
            build_output_segments(raw_saa, 2.0, true, Some(&saa_words)).unwrap();
        assert_eq!(text, "Hi there. General Kenobi.");
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].speaker.as_deref(), Some("0"));
        assert_eq!(segs[0].words.as_ref().unwrap().len(), 2);
        assert_eq!(segs[1].speaker.as_deref(), Some("1"));
        assert_eq!(segs[1].words.as_ref().unwrap()[0].word, "General");
        assert_eq!(segs[1].words.as_ref().unwrap()[0].speaker.as_deref(), Some("1"));
    }

    #[test]
    fn has_speaker_tag_detects_case_insensitive_tags() {
        assert!(has_speaker_tag("<spk:0> hello"));
        assert!(has_speaker_tag("prefix <SPK:12> suffix"));
        assert!(!has_speaker_tag("<ev:laughter> hello"));
        assert!(!has_speaker_tag("<spk:> empty"));
    }
}
