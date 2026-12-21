//! Native Metal 4 52-layer Nemotron-H hybrid Mamba-2 / GQA Attention / NVFP4 MoE + MTP head.

use std::collections::HashSet;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use bf_metal::{Buffer, CommandQueue, ComputeEncoder, Device};
use bf_weights::DType;

use super::config::{BlockType, MtpConfig, NemotronHConfig};
use super::kernels::NemotronKernels;
use super::perception::{
    LinearWeight, ShardReader, read_bf16_slice, read_u32_slice, submit_and_wait,
    write_u32_slice,
};

const DEFAULT_REPETITION_CONTEXT_SIZE: usize = 64;
const INITIAL_KV_HEADROOM: usize = 2048;

// ---------------------------------------------------------------------------
// Weight structures (kept packed NVFP4 / FP8 in GPU memory)
// ---------------------------------------------------------------------------

struct MambaWeights {
    in_proj: LinearWeight,
    out_proj: LinearWeight,
    conv1d_weight: Buffer,
    conv1d_bias: Option<Buffer>,
    a_log: Buffer,
    d_skip: Buffer,
    dt_bias: Buffer,
    norm_weight: Buffer,
}

struct AttentionWeights {
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    o_proj: LinearWeight,
}

struct MlpWeights {
    up_proj: LinearWeight,
    down_proj: LinearWeight,
}

enum StackedExperts {
    Nvfp4 {
        w_up: Buffer,
        s_up: Buffer,
        s2_up: Buffer,
        w_dn: Buffer,
        s_dn: Buffer,
        s2_dn: Buffer,
    },
    Fp8 {
        w_up: Buffer,
        s_up: Buffer,
        s_up_per_row: bool,
        bias_up: Option<Buffer>,
        w_dn: Buffer,
        s_dn: Buffer,
        s_dn_per_row: bool,
        bias_dn: Option<Buffer>,
    },
}

struct MoeWeights {
    gate_weight: Buffer,
    gate_bias: Buffer,
    experts: StackedExperts,
    shared_experts: Option<MlpWeights>,
    n_routed_experts: u32,
    moe_intermediate_size: u32,
    num_experts_per_tok: u32,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
}

enum LayerMixer {
    Mamba(MambaWeights),
    Attention(AttentionWeights),
    Moe(MoeWeights),
    Mlp(MlpWeights),
}

struct BackboneLayer {
    norm_weight: Buffer,
    mixer: LayerMixer,
}

struct MtpWeights {
    enorm_weight: Buffer,
    hnorm_weight: Buffer,
    eh_proj: LinearWeight,
    attn_layer: BackboneLayer,
    moe_layer: BackboneLayer,
    final_layernorm_weight: Buffer,
}

/// Complete loaded Nemotron-H language backbone with optional repeated `*E` MTP head.
pub struct NemotronHModel {
    pub cfg: NemotronHConfig,
    embeddings: Buffer,
    layers: Vec<BackboneLayer>,
    norm_f: Buffer,
    lm_head: Buffer,
    mtp: Option<MtpWeights>,
    pub memory_bytes: u64,
}

fn purge_mlp_weights(m: &MlpWeights) {
    m.up_proj.purge_gpu_buffers();
    m.down_proj.purge_gpu_buffers();
}

fn purge_backbone_layer(layer: &BackboneLayer) {
    layer.norm_weight.mark_purgeable_empty();
    match &layer.mixer {
        LayerMixer::Mamba(w) => {
            w.in_proj.purge_gpu_buffers();
            w.out_proj.purge_gpu_buffers();
            w.conv1d_weight.mark_purgeable_empty();
            if let Some(b) = &w.conv1d_bias {
                b.mark_purgeable_empty();
            }
            w.a_log.mark_purgeable_empty();
            w.d_skip.mark_purgeable_empty();
            w.dt_bias.mark_purgeable_empty();
            w.norm_weight.mark_purgeable_empty();
        }
        LayerMixer::Attention(w) => {
            w.q_proj.purge_gpu_buffers();
            w.k_proj.purge_gpu_buffers();
            w.v_proj.purge_gpu_buffers();
            w.o_proj.purge_gpu_buffers();
        }
        LayerMixer::Moe(w) => {
            w.gate_weight.mark_purgeable_empty();
            w.gate_bias.mark_purgeable_empty();
            match &w.experts {
                StackedExperts::Nvfp4 {
                    w_up,
                    s_up,
                    s2_up,
                    w_dn,
                    s_dn,
                    s2_dn,
                } => {
                    w_up.mark_purgeable_empty();
                    s_up.mark_purgeable_empty();
                    s2_up.mark_purgeable_empty();
                    w_dn.mark_purgeable_empty();
                    s_dn.mark_purgeable_empty();
                    s2_dn.mark_purgeable_empty();
                }
                StackedExperts::Fp8 {
                    w_up,
                    s_up,
                    bias_up,
                    w_dn,
                    s_dn,
                    bias_dn,
                    ..
                } => {
                    w_up.mark_purgeable_empty();
                    s_up.mark_purgeable_empty();
                    if let Some(b) = bias_up {
                        b.mark_purgeable_empty();
                    }
                    w_dn.mark_purgeable_empty();
                    s_dn.mark_purgeable_empty();
                    if let Some(b) = bias_dn {
                        b.mark_purgeable_empty();
                    }
                }
            }
            if let Some(s) = &w.shared_experts {
                purge_mlp_weights(s);
            }
        }
        LayerMixer::Mlp(w) => purge_mlp_weights(w),
    }
}

impl Drop for NemotronHModel {
    fn drop(&mut self) {
        self.embeddings.mark_purgeable_empty();
        self.norm_f.mark_purgeable_empty();
        self.lm_head.mark_purgeable_empty();
        for layer in &self.layers {
            purge_backbone_layer(layer);
        }
        if let Some(mtp) = &self.mtp {
            mtp.enorm_weight.mark_purgeable_empty();
            mtp.hnorm_weight.mark_purgeable_empty();
            mtp.eh_proj.purge_gpu_buffers();
            purge_backbone_layer(&mtp.attn_layer);
            purge_backbone_layer(&mtp.moe_layer);
            mtp.final_layernorm_weight.mark_purgeable_empty();
        }
    }
}

impl NemotronHModel {
    pub(crate) fn load(
        store: &ShardReader,
        device: &Device,
        cfg: &NemotronHConfig,
        mtp_cfg: Option<&MtpConfig>,
    ) -> Result<Self> {
        let mut gpu_bytes = 0u64;

        let backbone_prefix = if store.contains("backbone.embeddings.weight") {
            "backbone"
        } else if store.contains("llm.backbone.embeddings.weight") {
            "llm.backbone"
        } else {
            bail!("missing Nemotron-H embeddings weight (`backbone.embeddings.weight`)");
        };

        let (embeddings, eb) =
            store.load_bf16_buffer(device, &format!("{backbone_prefix}.embeddings.weight"))?;
        gpu_bytes += eb;

        let (norm_f, nb) =
            store.load_bf16_buffer(device, &format!("{backbone_prefix}.norm_f.weight"))?;
        gpu_bytes += nb;

        let lm_head_name = if store.contains("lm_head.weight") {
            Some("lm_head.weight")
        } else if store.contains("llm.lm_head.weight") {
            Some("llm.lm_head.weight")
        } else {
            None
        };
        let lm_head = if let Some(name) = lm_head_name {
            let (buf, lb) = store.load_bf16_buffer(device, name)?;
            gpu_bytes += lb;
            buf
        } else {
            // Tied embedding fallback (do not double-count memory).
            embeddings.clone()
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (i, &block_type) in cfg.hybrid_override_pattern.iter().enumerate() {
            let lp = format!("{backbone_prefix}.layers.{i}");
            let layer = load_backbone_layer(store, device, &lp, block_type, cfg, &mut gpu_bytes)
                .with_context(|| format!("loading Nemotron-H layer {i} ({block_type})"))?;
            layers.push(layer);
        }

        let mtp = if mtp_cfg.is_some_and(|m| m.enabled) {
            load_mtp_if_present(store, device, cfg, &mut gpu_bytes)?
        } else {
            None
        };

        Ok(Self {
            cfg: cfg.clone(),
            embeddings,
            layers,
            norm_f,
            lm_head,
            mtp,
            memory_bytes: gpu_bytes,
        })
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn max_context_length(&self) -> usize {
        if self.cfg.max_position_embeddings > 0 {
            self.cfg.max_position_embeddings
        } else {
            262_144
        }
    }

    /// Look up token embeddings `[ids.len(), hidden_size]` into a new BF16 GPU buffer.
    pub fn embed_tokens(
        &self,
        kernels: &NemotronKernels,
        device: &Device,
        queue: &CommandQueue,
        ids: &[u32],
    ) -> Result<Buffer> {
        let t = ids.len();
        let h = self.cfg.hidden_size;
        let out = device.new_buffer((t * h * 2).max(2))?;
        if t == 0 {
            return Ok(out);
        }
        let mut id_buf = device.new_buffer(t * 4)?;
        write_u32_slice(&mut id_buf, ids);
        submit_and_wait(queue, |enc| {
            kernels.embedding_lookup_bf16(
                enc,
                &self.embeddings,
                &id_buf,
                &out,
                t as u32,
                self.cfg.vocab_size as u32,
                h as u32,
            );
        })?;
        Ok(out)
    }

    /// Build the combined prompt embeddings buffer `[prefix, audio_embeds, suffix]`
    /// matching `nemotron_transcribe.py::_prepare_inputs`.
    pub fn build_multimodal_embeddings(
        &self,
        kernels: &NemotronKernels,
        device: &Device,
        queue: &CommandQueue,
        expanded_ids: &[u32],
        audio_pos: usize,
        audio_embeds: &Buffer,
        num_audio_tokens: usize,
    ) -> Result<Buffer> {
        let h = self.cfg.hidden_size;
        let row_bytes = h * 2;
        let mut emb_buf = self.embed_tokens(kernels, device, queue, expanded_ids)?;
        let dst_off = audio_pos * row_bytes;
        let copy_len = num_audio_tokens * row_bytes;
        if dst_off + copy_len > emb_buf.len() {
            bail!(
                "audio embeddings splice range {}..{} exceeds prompt embedding buffer {}",
                dst_off,
                dst_off + copy_len,
                emb_buf.len()
            );
        }
        emb_buf.as_bytes_mut()[dst_off..dst_off + copy_len]
            .copy_from_slice(&audio_embeds.as_bytes()[..copy_len]);
        Ok(emb_buf)
    }

    /// Run prefill + decode (with optional greedy MTP speculative decoding).
    /// All KV, Mamba, and scratch buffers are allocated per call and released
    /// when this method returns so idle memory equals weight memory only.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        kernels: &NemotronKernels,
        device: &Device,
        queue: &CommandQueue,
        expanded_ids: &[u32],
        input_embeddings: &Buffer,
        eos_token_ids: &[u32],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        repetition_penalty: Option<f32>,
        speculative: bool,
        num_draft_tokens: usize,
        prefill_step_size: usize,
    ) -> Result<GenerationResult> {
        if max_tokens == 0 {
            return Ok(GenerationResult {
                tokens: Vec::new(),
                finish_reason: "length".to_string(),
                prefill_ms: 0.0,
                decode_ms: 0.0,
            });
        }
        let prompt_len = expanded_ids.len();
        if prompt_len == 0 {
            bail!("cannot generate from empty prompt");
        }
        let step_size = prefill_step_size.max(1);
        let use_spec = speculative && temperature == 0.0 && self.mtp.is_some() && num_draft_tokens > 0;
        let draft_depth = num_draft_tokens.clamp(1, 8);
        let max_verify_t = if use_spec { draft_depth + 1 } else { 1 };
        let init_kv_seq = (prompt_len + max_tokens.min(INITIAL_KV_HEADROOM) + draft_depth + 16)
            .min(self.max_context_length().max(prompt_len + max_tokens + draft_depth + 16));

        let mut cache = InferenceCache::new(device, &self.cfg, init_kv_seq, use_spec, max_verify_t)?;
        let mut draft_kv = if use_spec {
            Some(KvCache::new(
                device,
                init_kv_seq,
                self.cfg.num_key_value_heads * self.cfg.effective_head_dim(),
            )?)
        } else {
            None
        };
        let mut scratch = BackboneScratch::new(
            device,
            &self.cfg,
            step_size.max(max_verify_t),
            max_verify_t,
            use_spec,
        )?;
        let mut history = expanded_ids.to_vec();
        let mut rng = SimpleRng::from_entropy();
        let h = self.cfg.hidden_size;
        let row_bytes = h * 2;
        let rep_penalty = repetition_penalty.filter(|&p| p > 0.0 && (p - 1.0).abs() > 1e-6);

        // -------------------------------------------------------------------
        // Chunked prefill
        // -------------------------------------------------------------------
        let t_prefill = Instant::now();
        let mut current = 0u32;
        let mut draft_last_hidden = if use_spec {
            Some(device.new_buffer(row_bytes)?)
        } else {
            None
        };

        let mut start = 0usize;
        while start < prompt_len {
            let end = (start + step_size).min(prompt_len);
            let chunk_t = end - start;
            let is_last = end == prompt_len;
            cache.ensure_kv_capacity(device, chunk_t)?;
            if let Some(ref mut dkv) = draft_kv {
                dkv.ensure_capacity(device, chunk_t)?;
            }

            scratch.x.as_bytes_mut()[..chunk_t * row_bytes].copy_from_slice(
                &input_embeddings.as_bytes()[start * row_bytes..end * row_bytes],
            );

            submit_and_wait(queue, |enc| {
                self.encode_backbone(kernels, enc, chunk_t as u32, &mut cache, &mut scratch, false);
            })?;

            if is_last {
                // Copy last hidden state for lm_head.
                scratch.last_hidden.as_bytes_mut()[..row_bytes].copy_from_slice(
                    &scratch.x.as_bytes()[(chunk_t - 1) * row_bytes..chunk_t * row_bytes],
                );
                current = self.predict_single_token(
                    kernels,
                    queue,
                    &scratch.last_hidden,
                    &mut scratch.logits,
                    &mut scratch.argmax_out,
                    &history,
                    temperature,
                    top_p,
                    rep_penalty,
                    &mut rng,
                )?;
            }

            if use_spec {
                let mtp = self.mtp.as_ref().expect("checked above");
                let dkv = draft_kv.as_mut().expect("checked above");
                // Shifted input embeddings: [start+1 .. end+1] (last slot replaced with emb(current)).
                if is_last {
                    if chunk_t > 1 {
                        let shift_bytes = (chunk_t - 1) * row_bytes;
                        scratch.tmp_h.as_bytes_mut()[..shift_bytes].copy_from_slice(
                            &input_embeddings.as_bytes()
                                [(start + 1) * row_bytes..prompt_len * row_bytes],
                        );
                    }
                    let cur_emb = self.embed_tokens(kernels, device, queue, &[current])?;
                    scratch.tmp_h.as_bytes_mut()[(chunk_t - 1) * row_bytes..chunk_t * row_bytes]
                        .copy_from_slice(&cur_emb.as_bytes()[..row_bytes]);
                } else {
                    scratch.tmp_h.as_bytes_mut()[..chunk_t * row_bytes].copy_from_slice(
                        &input_embeddings.as_bytes()
                            [(start + 1) * row_bytes..(end + 1) * row_bytes],
                    );
                }

                submit_and_wait(queue, |enc| {
                    self.encode_mtp(
                        kernels,
                        enc,
                        mtp,
                        &scratch.tmp_h,
                        &scratch.x,
                        chunk_t as u32,
                        dkv,
                        &scratch,
                    );
                })?;

                if is_last {
                    draft_last_hidden
                        .as_mut()
                        .expect("allocated")
                        .as_bytes_mut()[..row_bytes]
                        .copy_from_slice(
                            &scratch.mtp_h.as_ref().expect("allocated for MTP").as_bytes()
                                [(chunk_t - 1) * row_bytes..chunk_t * row_bytes],
                        );
                }
            }

            start = end;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        // -------------------------------------------------------------------
        // Decode loop (MTP speculative or single-token)
        // -------------------------------------------------------------------
        let t_decode = Instant::now();
        let mut generated = Vec::with_capacity(max_tokens.min(1024));
        let mut finish_reason = "length".to_string();

        if eos_token_ids.contains(&current) {
            return Ok(GenerationResult {
                tokens: generated,
                finish_reason: "stop".to_string(),
                prefill_ms,
                decode_ms: t_decode.elapsed().as_secs_f64() * 1000.0,
            });
        }
        generated.push(current);

        if use_spec {
            let mtp = self.mtp.as_ref().expect("checked");
            let dkv = draft_kv.as_mut().expect("checked");
            let draft_hid = draft_last_hidden.as_mut().expect("checked");
            let mut verify_hidden_copy = device.new_buffer(max_verify_t * row_bytes)?;

            while generated.len() < max_tokens && !eos_token_ids.contains(&current) {
                let count = draft_depth.min(max_tokens.saturating_sub(generated.len()).saturating_sub(1));
                let draft_offset = dkv.offset;
                let mut proposals = Vec::with_capacity(count);
                let mut draft_ctx = Vec::with_capacity(history.len() + count + 1);
                draft_ctx.extend_from_slice(&history);
                draft_ctx.push(current);

                for idx in 0..count {
                    let proposal = self.predict_single_token(
                        kernels,
                        queue,
                        draft_hid,
                        &mut scratch.logits,
                        &mut scratch.argmax_out,
                        &draft_ctx,
                        0.0,
                        1.0,
                        rep_penalty,
                        &mut rng,
                    )?;
                    proposals.push(proposal);
                    draft_ctx.push(proposal);
                    if eos_token_ids.contains(&proposal) || idx + 1 == count {
                        break;
                    }
                    dkv.ensure_capacity(device, 1)?;
                    write_u32_slice(&mut scratch.token_ids_buf, &[proposal]);
                    submit_and_wait(queue, |enc| {
                        kernels.embedding_lookup_bf16(
                            enc,
                            &self.embeddings,
                            &scratch.token_ids_buf,
                            &scratch.tmp_h,
                            1,
                            self.cfg.vocab_size as u32,
                            h as u32,
                        );
                        enc.memory_barrier_buffers();
                        self.encode_mtp(
                            kernels,
                            enc,
                            mtp,
                            &scratch.tmp_h,
                            draft_hid,
                            1,
                            dkv,
                            &scratch,
                        );
                    })?;
                    draft_hid.as_bytes_mut()[..row_bytes].copy_from_slice(
                        &scratch.mtp_h.as_ref().expect("allocated for MTP").as_bytes()[..row_bytes],
                    );
                }

                // Target verification of [current, *proposals].
                let verify_t = 1 + proposals.len();
                let mut verify_tokens = Vec::with_capacity(verify_t);
                verify_tokens.push(current);
                verify_tokens.extend_from_slice(&proposals);

                cache.ensure_kv_capacity(device, verify_t)?;
                cache.backup_mamba_states();
                write_u32_slice(&mut scratch.token_ids_buf, &verify_tokens);

                submit_and_wait(queue, |enc| {
                    kernels.embedding_lookup_bf16(
                        enc,
                        &self.embeddings,
                        &scratch.token_ids_buf,
                        &scratch.x,
                        verify_t as u32,
                        self.cfg.vocab_size as u32,
                        h as u32,
                    );
                    enc.memory_barrier_buffers();
                    self.encode_backbone(
                        kernels,
                        enc,
                        verify_t as u32,
                        &mut cache,
                        &mut scratch,
                        true,
                    );
                    kernels.bf16_linear_bf16(
                        enc,
                        &scratch.x,
                        &self.lm_head,
                        None,
                        &scratch.logits,
                        verify_t as u32,
                        self.cfg.vocab_size as u32,
                        h as u32,
                    );
                    if rep_penalty.is_none() {
                        enc.memory_barrier_buffers();
                        kernels.argmax_bf16(
                            enc,
                            &scratch.logits,
                            &scratch.argmax_out,
                            verify_t as u32,
                            self.cfg.vocab_size as u32,
                        );
                    }
                })?;

                verify_hidden_copy.as_bytes_mut()[..verify_t * row_bytes]
                    .copy_from_slice(&scratch.x.as_bytes()[..verify_t * row_bytes]);

                let predictions = if let Some(penalty) = rep_penalty {
                    let vocab = self.cfg.vocab_size;
                    let mut preds = Vec::with_capacity(verify_t);
                    for i in 0..verify_t {
                        let mut row = read_bf16_slice(&scratch.logits, i * vocab, vocab);
                        let ctx_end = history.len() + 1 + i;
                        let mut row_ctx = Vec::with_capacity(ctx_end);
                        row_ctx.extend_from_slice(&history);
                        row_ctx.push(current);
                        row_ctx.extend_from_slice(&proposals[..i]);
                        apply_repetition_penalty(&mut row, &row_ctx, penalty, DEFAULT_REPETITION_CONTEXT_SIZE);
                        preds.push(argmax_f32(&row));
                    }
                    preds
                } else {
                    read_u32_slice(&scratch.argmax_out, verify_t)
                };

                let mut accepted = 0usize;
                for (&proposal, &pred) in proposals.iter().zip(predictions.iter()) {
                    if proposal != pred {
                        break;
                    }
                    accepted += 1;
                }
                let rejected = proposals.len() - accepted;
                let keep = accepted + 1;

                if rejected > 0 {
                    self.rollback_verification(kernels, queue, &mut cache, &mut scratch, keep)?;
                    for kv in &mut cache.kv {
                        kv.trim(rejected);
                    }
                }

                let output = &predictions[..keep];
                history.push(current);
                history.extend_from_slice(&proposals[..accepted]);

                // Refresh draft cache with verified target hidden states.
                dkv.trim(dkv.offset.saturating_sub(draft_offset));
                dkv.ensure_capacity(device, keep)?;
                write_u32_slice(&mut scratch.token_ids_buf, output);
                submit_and_wait(queue, |enc| {
                    kernels.embedding_lookup_bf16(
                        enc,
                        &self.embeddings,
                        &scratch.token_ids_buf,
                        &scratch.tmp_h,
                        keep as u32,
                        self.cfg.vocab_size as u32,
                        h as u32,
                    );
                    enc.memory_barrier_buffers();
                    self.encode_mtp(
                        kernels,
                        enc,
                        mtp,
                        &scratch.tmp_h,
                        &verify_hidden_copy,
                        keep as u32,
                        dkv,
                        &scratch,
                    );
                })?;
                draft_hid.as_bytes_mut()[..row_bytes].copy_from_slice(
                    &scratch.mtp_h.as_ref().expect("allocated for MTP").as_bytes()
                        [(keep - 1) * row_bytes..keep * row_bytes],
                );

                for &tok in output {
                    current = tok;
                    if eos_token_ids.contains(&tok) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                    generated.push(tok);
                    if generated.len() >= max_tokens {
                        break;
                    }
                }
            }
        } else {
            while generated.len() < max_tokens && !eos_token_ids.contains(&current) {
                cache.ensure_kv_capacity(device, 1)?;
                write_u32_slice(&mut scratch.token_ids_buf, &[current]);
                submit_and_wait(queue, |enc| {
                    kernels.embedding_lookup_bf16(
                        enc,
                        &self.embeddings,
                        &scratch.token_ids_buf,
                        &scratch.x,
                        1,
                        self.cfg.vocab_size as u32,
                        h as u32,
                    );
                    enc.memory_barrier_buffers();
                    self.encode_backbone(kernels, enc, 1, &mut cache, &mut scratch, false);
                })?;
                history.push(current);
                current = self.predict_single_token(
                    kernels,
                    queue,
                    &scratch.x,
                    &mut scratch.logits,
                    &mut scratch.argmax_out,
                    &history,
                    temperature,
                    top_p,
                    rep_penalty,
                    &mut rng,
                )?;
                if eos_token_ids.contains(&current) {
                    finish_reason = "stop".to_string();
                    break;
                }
                generated.push(current);
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        Ok(GenerationResult {
            tokens: generated,
            finish_reason,
            prefill_ms,
            decode_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_single_token(
        &self,
        kernels: &NemotronKernels,
        queue: &CommandQueue,
        hidden: &Buffer,
        logits_buf: &mut Buffer,
        argmax_buf: &mut Buffer,
        history: &[u32],
        temperature: f32,
        top_p: f32,
        repetition_penalty: Option<f32>,
        rng: &mut SimpleRng,
    ) -> Result<u32> {
        let vocab = self.cfg.vocab_size as u32;
        let h = self.cfg.hidden_size as u32;
        let use_gpu_argmax = temperature <= 0.0 && repetition_penalty.is_none();
        submit_and_wait(queue, |enc| {
            kernels.bf16_linear_bf16(enc, hidden, &self.lm_head, None, logits_buf, 1, vocab, h);
            if use_gpu_argmax {
                enc.memory_barrier_buffers();
                kernels.argmax_bf16(enc, logits_buf, argmax_buf, 1, vocab);
            }
        })?;
        if use_gpu_argmax {
            return Ok(read_u32_slice(argmax_buf, 1)[0]);
        }
        let mut logits = read_bf16_slice(logits_buf, 0, self.cfg.vocab_size);
        if let Some(penalty) = repetition_penalty {
            apply_repetition_penalty(&mut logits, history, penalty, DEFAULT_REPETITION_CONTEXT_SIZE);
        }
        Ok(sample_logits(&logits, temperature, top_p, rng))
    }

    fn rollback_verification(
        &self,
        kernels: &NemotronKernels,
        queue: &CommandQueue,
        cache: &mut InferenceCache,
        scratch: &mut BackboneScratch,
        keep: usize,
    ) -> Result<()> {
        let m_heads = self.cfg.mamba_num_heads as u32;
        let m_hd = self.cfg.mamba_head_dim as u32;
        let n_groups = self.cfg.n_groups as u32;
        let ssm_ds = self.cfg.ssm_state_size as u32;
        let conv_dim = self.cfg.mamba_conv_dim() as u32;
        let state_len = self.cfg.conv_kernel.saturating_sub(1) as u32;
        let tmin = self.cfg.time_step_limit.0 as f32;
        let tmax = self.cfg.time_step_limit.1 as f32;

        submit_and_wait(queue, |enc| {
            let mut m_idx = 0usize;
            for layer in &self.layers {
                if let LayerMixer::Mamba(ref m) = layer.mixer {
                    let st = &cache.mamba[m_idx];
                    let hist = st.verify_conv_history.as_ref().expect("allocated for spec");
                    let conv_out = st.verify_conv_out.as_ref().expect("allocated for spec");
                    let in_proj_out = st.verify_in_proj_out.as_ref().expect("allocated for spec");
                    let backup = st.ssm_state_backup.as_ref().expect("allocated for spec");

                    kernels.mamba_conv_rollback_bf16(
                        enc,
                        hist,
                        &st.conv_state,
                        keep as u32,
                        state_len,
                        conv_dim,
                    );
                    kernels.mamba_ssm_scan_packed_f32(
                        enc,
                        conv_out,
                        in_proj_out,
                        &m.a_log,
                        &m.d_skip,
                        &m.dt_bias,
                        Some(backup),
                        &scratch.mamba_y,
                        &st.ssm_state,
                        keep as u32,
                        m_heads,
                        m_hd,
                        n_groups,
                        ssm_ds,
                        tmin,
                        tmax,
                    );
                    m_idx += 1;
                }
            }
        })
    }

    fn encode_backbone(
        &self,
        kernels: &NemotronKernels,
        enc: &mut ComputeEncoder<'_>,
        t: u32,
        cache: &mut InferenceCache,
        scratch: &mut BackboneScratch,
        record_verify: bool,
    ) {
        let h = self.cfg.hidden_size as u32;
        let eps = self.cfg.layer_norm_epsilon as f32;
        let mut m_idx = 0usize;
        let mut a_idx = 0usize;

        for layer in &self.layers {
            kernels.rmsnorm_bf16(enc, &scratch.x, &layer.norm_weight, &scratch.norm, t, h, eps);
            enc.memory_barrier_buffers();

            match &layer.mixer {
                LayerMixer::Mamba(m) => {
                    let st = &mut cache.mamba[m_idx];
                    m_idx += 1;
                    encode_mamba_mixer(
                        kernels,
                        enc,
                        &self.cfg,
                        m,
                        st,
                        &scratch.norm,
                        &scratch.mamba_in_proj,
                        &scratch.mamba_conv_out,
                        &scratch.mamba_y,
                        &scratch.tmp_h,
                        t,
                        eps,
                        record_verify,
                    );
                }
                LayerMixer::Attention(a) => {
                    let kv = &mut cache.kv[a_idx];
                    a_idx += 1;
                    encode_attention_mixer(
                        kernels,
                        enc,
                        &self.cfg,
                        a,
                        kv,
                        &scratch.norm,
                        &scratch.attn_q,
                        &scratch.attn_k,
                        &scratch.attn_v,
                        &scratch.attn_out,
                        &scratch.tmp_h,
                        t,
                    );
                }
                LayerMixer::Moe(moe) => {
                    encode_moe_mixer(
                        kernels,
                        enc,
                        moe,
                        &scratch.norm,
                        &scratch.moe_ids,
                        &scratch.moe_weights,
                        &scratch.moe_h,
                        &scratch.shared_h,
                        &scratch.shared_out,
                        &scratch.tmp_h,
                        t,
                        h,
                    );
                }
                LayerMixer::Mlp(mlp) => {
                    let mh = scratch.mlp_h.as_ref().expect("allocated for MLP layer");
                    mlp.up_proj.forward_bf16(kernels, enc, &scratch.norm, mh, t);
                    enc.memory_barrier_buffers();
                    kernels.relu2_bf16(enc, mh, mh, t * mlp.up_proj.out_dim());
                    enc.memory_barrier_buffers();
                    mlp.down_proj.forward_bf16(kernels, enc, mh, &scratch.tmp_h, t);
                    enc.memory_barrier_buffers();
                }
            }

            kernels.add_bf16(enc, &scratch.x, &scratch.tmp_h, &scratch.x, t * h);
            enc.memory_barrier_buffers();
        }

        kernels.rmsnorm_bf16(enc, &scratch.x, &self.norm_f, &scratch.x, t, h, eps);
        enc.memory_barrier_buffers();
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp(
        &self,
        kernels: &NemotronKernels,
        enc: &mut ComputeEncoder<'_>,
        mtp: &MtpWeights,
        embeddings: &Buffer,
        hidden: &Buffer,
        t: u32,
        draft_kv: &mut KvCache,
        scratch: &BackboneScratch,
    ) {
        let h = self.cfg.hidden_size as u32;
        let eps = self.cfg.layer_norm_epsilon as f32;
        let norm_e_buf = &scratch.norm;
        let concat_buf = scratch.mtp_concat.as_ref().expect("allocated for MTP");
        let norm_h_buf = scratch.mtp_norm_h.as_ref().expect("allocated for MTP");
        let mtp_h = scratch.mtp_h.as_ref().expect("allocated for MTP");

        kernels.rmsnorm_bf16(enc, embeddings, &mtp.enorm_weight, norm_e_buf, t, h, eps);
        kernels.rmsnorm_bf16(enc, hidden, &mtp.hnorm_weight, norm_h_buf, t, h, eps);
        enc.memory_barrier_buffers();

        kernels.concat_bf16(enc, norm_e_buf, norm_h_buf, concat_buf, t, h, h);
        enc.memory_barrier_buffers();

        mtp.eh_proj.forward_bf16(kernels, enc, concat_buf, mtp_h, t);
        enc.memory_barrier_buffers();

        // Layer 0: Attention
        kernels.rmsnorm_bf16(enc, mtp_h, &mtp.attn_layer.norm_weight, norm_e_buf, t, h, eps);
        enc.memory_barrier_buffers();
        if let LayerMixer::Attention(ref a) = mtp.attn_layer.mixer {
            encode_attention_mixer(
                kernels,
                enc,
                &self.cfg,
                a,
                draft_kv,
                norm_e_buf,
                &scratch.attn_q,
                &scratch.attn_k,
                &scratch.attn_v,
                &scratch.attn_out,
                &scratch.tmp_h,
                t,
            );
        }
        kernels.add_bf16(enc, mtp_h, &scratch.tmp_h, mtp_h, t * h);
        enc.memory_barrier_buffers();

        // Layer 1: MoE
        kernels.rmsnorm_bf16(enc, mtp_h, &mtp.moe_layer.norm_weight, norm_e_buf, t, h, eps);
        enc.memory_barrier_buffers();
        if let LayerMixer::Moe(ref moe) = mtp.moe_layer.mixer {
            encode_moe_mixer(
                kernels,
                enc,
                moe,
                norm_e_buf,
                &scratch.moe_ids,
                &scratch.moe_weights,
                &scratch.moe_h,
                &scratch.shared_h,
                &scratch.shared_out,
                &scratch.tmp_h,
                t,
                h,
            );
        }
        kernels.add_bf16(enc, mtp_h, &scratch.tmp_h, mtp_h, t * h);
        enc.memory_barrier_buffers();

        kernels.rmsnorm_bf16(enc, mtp_h, &mtp.final_layernorm_weight, mtp_h, t, h, eps);
        enc.memory_barrier_buffers();
    }
}

/// Result of [`NemotronHModel::generate`].
pub struct GenerationResult {
    pub tokens: Vec<u32>,
    pub finish_reason: String,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

// ---------------------------------------------------------------------------
// Per-layer dispatch helpers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn encode_mamba_mixer(
    kernels: &NemotronKernels,
    enc: &mut ComputeEncoder<'_>,
    cfg: &NemotronHConfig,
    m: &MambaWeights,
    st: &mut MambaState,
    norm_in: &Buffer,
    scratch_in_proj: &Buffer,
    scratch_conv_out: &Buffer,
    y_buf: &Buffer,
    out_buf: &Buffer,
    t: u32,
    eps: f32,
    record_verify: bool,
) {
    let m_heads = cfg.mamba_num_heads as u32;
    let m_hd = cfg.mamba_head_dim as u32;
    let d_inner = cfg.mamba_intermediate_size() as u32;
    let n_groups = cfg.n_groups as u32;
    let ssm_ds = cfg.ssm_state_size as u32;
    let conv_dim = cfg.mamba_conv_dim() as u32;
    let in_proj_dim = cfg.mamba_in_proj_size() as u32;
    let k_conv = cfg.conv_kernel as u32;
    let tmin = cfg.time_step_limit.0 as f32;
    let tmax = cfg.time_step_limit.1 as f32;

    let in_proj_buf = if record_verify {
        st.verify_in_proj_out.as_ref().expect("allocated for spec")
    } else {
        scratch_in_proj
    };
    let conv_out_buf = if record_verify {
        st.verify_conv_out.as_ref().expect("allocated for spec")
    } else {
        scratch_conv_out
    };
    let conv_hist = if record_verify {
        st.verify_conv_history.as_ref()
    } else {
        None
    };

    m.in_proj.forward_bf16(kernels, enc, norm_in, in_proj_buf, t);
    enc.memory_barrier_buffers();

    kernels.mamba_conv1d_silu_bf16(
        enc,
        in_proj_buf,
        &st.conv_state,
        &m.conv1d_weight,
        m.conv1d_bias.as_ref(),
        conv_out_buf,
        &st.conv_state,
        conv_hist,
        t,
        conv_dim,
        k_conv,
        in_proj_dim,
        d_inner,
    );
    enc.memory_barrier_buffers();

    kernels.mamba_ssm_scan_packed_f32(
        enc,
        conv_out_buf,
        in_proj_buf,
        &m.a_log,
        &m.d_skip,
        &m.dt_bias,
        Some(&st.ssm_state),
        y_buf,
        &st.ssm_state,
        t,
        m_heads,
        m_hd,
        n_groups,
        ssm_ds,
        tmin,
        tmax,
    );
    enc.memory_barrier_buffers();

    kernels.mamba_gated_rms_norm_bf16(
        enc,
        y_buf,
        in_proj_buf,
        &m.norm_weight,
        y_buf,
        t,
        d_inner,
        d_inner / n_groups,
        in_proj_dim,
        0,
        eps,
    );
    enc.memory_barrier_buffers();

    m.out_proj.forward_bf16(kernels, enc, y_buf, out_buf, t);
    enc.memory_barrier_buffers();
}

#[allow(clippy::too_many_arguments)]
fn encode_attention_mixer(
    kernels: &NemotronKernels,
    enc: &mut ComputeEncoder<'_>,
    cfg: &NemotronHConfig,
    a: &AttentionWeights,
    kv: &mut KvCache,
    norm_in: &Buffer,
    q_buf: &Buffer,
    k_buf: &Buffer,
    v_buf: &Buffer,
    attn_out: &Buffer,
    out_buf: &Buffer,
    t: u32,
) {
    let n_q = cfg.num_attention_heads as u32;
    let n_kv = cfg.num_key_value_heads as u32;
    let hd = cfg.effective_head_dim() as u32;

    a.q_proj.forward_bf16(kernels, enc, norm_in, q_buf, t);
    a.k_proj.forward_bf16(kernels, enc, norm_in, k_buf, t);
    a.v_proj.forward_bf16(kernels, enc, norm_in, v_buf, t);
    enc.memory_barrier_buffers();

    kernels.gqa_causal_attn_bf16(
        enc,
        q_buf,
        k_buf,
        v_buf,
        &kv.k_cache,
        &kv.v_cache,
        attn_out,
        t,
        n_q,
        n_kv,
        hd,
        kv.offset as u32,
        kv.max_seq as u32,
    );
    enc.memory_barrier_buffers();
    kv.offset += t as usize;

    a.o_proj.forward_bf16(kernels, enc, attn_out, out_buf, t);
    enc.memory_barrier_buffers();
}

#[allow(clippy::too_many_arguments)]
fn encode_moe_mixer(
    kernels: &NemotronKernels,
    enc: &mut ComputeEncoder<'_>,
    moe: &MoeWeights,
    norm_in: &Buffer,
    expert_ids: &Buffer,
    expert_weights: &Buffer,
    moe_h: &Buffer,
    shared_h: &Buffer,
    shared_out: &Buffer,
    out_buf: &Buffer,
    t: u32,
    h: u32,
) {
    kernels.moe_gate_f32(
        enc,
        norm_in,
        &moe.gate_weight,
        &moe.gate_bias,
        expert_ids,
        expert_weights,
        t,
        moe.n_routed_experts,
        h,
        moe.num_experts_per_tok,
        moe.routed_scaling_factor,
        moe.norm_topk_prob,
    );
    enc.memory_barrier_buffers();

    match &moe.experts {
        StackedExperts::Nvfp4 {
            w_up,
            s_up,
            s2_up,
            w_dn,
            s_dn,
            s2_dn,
        } => {
            kernels.nvfp4_moe_up_relu2_bf16(
                enc,
                norm_in,
                w_up,
                s_up,
                s2_up,
                expert_ids,
                moe_h,
                t,
                moe.n_routed_experts,
                moe.moe_intermediate_size,
                h,
                moe.num_experts_per_tok,
            );
            enc.memory_barrier_buffers();
            kernels.nvfp4_moe_down_combine_bf16(
                enc,
                moe_h,
                w_dn,
                s_dn,
                s2_dn,
                expert_ids,
                expert_weights,
                out_buf,
                t,
                moe.n_routed_experts,
                h,
                moe.moe_intermediate_size,
                moe.num_experts_per_tok,
            );
        }
        StackedExperts::Fp8 {
            w_up,
            s_up,
            s_up_per_row,
            bias_up,
            w_dn,
            s_dn,
            s_dn_per_row,
            bias_dn,
        } => {
            kernels.fp8_moe_up_relu2_bf16(
                enc,
                norm_in,
                w_up,
                s_up,
                *s_up_per_row,
                bias_up.as_ref(),
                expert_ids,
                moe_h,
                t,
                moe.n_routed_experts,
                moe.moe_intermediate_size,
                h,
                moe.num_experts_per_tok,
            );
            enc.memory_barrier_buffers();
            kernels.fp8_moe_down_combine_bf16(
                enc,
                moe_h,
                w_dn,
                s_dn,
                *s_dn_per_row,
                bias_dn.as_ref(),
                expert_ids,
                expert_weights,
                out_buf,
                t,
                moe.n_routed_experts,
                h,
                moe.moe_intermediate_size,
                moe.num_experts_per_tok,
            );
        }
    }
    enc.memory_barrier_buffers();

    if let Some(ref sh) = moe.shared_experts {
        sh.up_proj.forward_bf16(kernels, enc, norm_in, shared_h, t);
        enc.memory_barrier_buffers();
        kernels.relu2_bf16(enc, shared_h, shared_h, t * sh.up_proj.out_dim());
        enc.memory_barrier_buffers();
        sh.down_proj.forward_bf16(kernels, enc, shared_h, shared_out, t);
        enc.memory_barrier_buffers();
        kernels.add_bf16(enc, out_buf, shared_out, out_buf, t * h);
        enc.memory_barrier_buffers();
    }
}

// ---------------------------------------------------------------------------
// Weight loading helpers
// ---------------------------------------------------------------------------

fn load_backbone_layer(
    store: &ShardReader,
    device: &Device,
    prefix: &str,
    block_type: BlockType,
    cfg: &NemotronHConfig,
    gpu_bytes: &mut u64,
) -> Result<BackboneLayer> {
    let (norm_weight, nb) = store.load_bf16_buffer(device, &format!("{prefix}.norm.weight"))?;
    *gpu_bytes += nb;

    let mp = format!("{prefix}.mixer");
    let mixer = match block_type {
        BlockType::Mamba => {
            let in_proj = LinearWeight::load_auto(store, device, &format!("{mp}.in_proj"), gpu_bytes)?;
            let out_proj = LinearWeight::load_auto(store, device, &format!("{mp}.out_proj"), gpu_bytes)?;
            // conv1d.weight is [6144, 1, 4] contiguous == [6144, 4] — do not transpose.
            let (conv1d_weight, cw) =
                store.load_bf16_buffer(device, &format!("{mp}.conv1d.weight"))?;
            *gpu_bytes += cw;
            let cb_name = format!("{mp}.conv1d.bias");
            let conv1d_bias = if store.contains(&cb_name) {
                let (b, bb) = store.load_bf16_buffer(device, &cb_name)?;
                *gpu_bytes += bb;
                Some(b)
            } else {
                None
            };
            // Cast A_log, D, dt_bias to FP32 on load (matching NeMo Automodel precision contract).
            let (a_log, ab) = store.load_f32_buffer(device, &format!("{mp}.A_log"))?;
            let (d_skip, db) = store.load_f32_buffer(device, &format!("{mp}.D"))?;
            let (dt_bias, dtb) = store.load_f32_buffer(device, &format!("{mp}.dt_bias"))?;
            let (norm_w, nwb) = store.load_bf16_buffer(device, &format!("{mp}.norm.weight"))?;
            *gpu_bytes += ab + db + dtb + nwb;
            LayerMixer::Mamba(MambaWeights {
                in_proj,
                out_proj,
                conv1d_weight,
                conv1d_bias,
                a_log,
                d_skip,
                dt_bias,
                norm_weight: norm_w,
            })
        }
        BlockType::Attention => LayerMixer::Attention(AttentionWeights {
            q_proj: LinearWeight::load_auto(store, device, &format!("{mp}.q_proj"), gpu_bytes)?,
            k_proj: LinearWeight::load_auto(store, device, &format!("{mp}.k_proj"), gpu_bytes)?,
            v_proj: LinearWeight::load_auto(store, device, &format!("{mp}.v_proj"), gpu_bytes)?,
            o_proj: LinearWeight::load_auto(store, device, &format!("{mp}.o_proj"), gpu_bytes)?,
        }),
        BlockType::Moe => {
            if cfg.n_group.unwrap_or(1) > 1 {
                bail!(
                    "grouped MoE routing (n_group={}) is not supported by nemotron_moe_gate_f32",
                    cfg.n_group.unwrap_or(1)
                );
            }
            let n_experts = cfg
                .n_routed_experts
                .context("MoE layer missing `n_routed_experts`")?;
            let top_k = cfg
                .num_experts_per_tok
                .context("MoE layer missing `num_experts_per_tok`")?;
            let moe_inter = cfg
                .moe_intermediate_size
                .context("MoE layer missing `moe_intermediate_size`")?;
            let scaling = cfg.routed_scaling_factor.unwrap_or(1.0) as f32;
            let norm_topk = cfg.norm_topk_prob.unwrap_or(true);

            // Cast gate weight BF16 -> FP32 on load.
            let (gate_weight, gw) =
                store.load_f32_buffer(device, &format!("{mp}.gate.weight"))?;
            let (gate_bias, gb) =
                store.load_f32_buffer(device, &format!("{mp}.gate.e_score_correction_bias"))?;
            *gpu_bytes += gw + gb;

            let experts = load_stacked_experts(store, device, &mp, n_experts, gpu_bytes)?;
            let shared_experts = if store.contains(&format!("{mp}.shared_experts.up_proj.weight")) {
                Some(MlpWeights {
                    up_proj: LinearWeight::load_auto(
                        store,
                        device,
                        &format!("{mp}.shared_experts.up_proj"),
                        gpu_bytes,
                    )?,
                    down_proj: LinearWeight::load_auto(
                        store,
                        device,
                        &format!("{mp}.shared_experts.down_proj"),
                        gpu_bytes,
                    )?,
                })
            } else {
                None
            };

            LayerMixer::Moe(MoeWeights {
                gate_weight,
                gate_bias,
                experts,
                shared_experts,
                n_routed_experts: n_experts as u32,
                moe_intermediate_size: moe_inter as u32,
                num_experts_per_tok: top_k as u32,
                routed_scaling_factor: scaling,
                norm_topk_prob: norm_topk,
            })
        }
        BlockType::Mlp => LayerMixer::Mlp(MlpWeights {
            up_proj: LinearWeight::load_auto(store, device, &format!("{mp}.up_proj"), gpu_bytes)?,
            down_proj: LinearWeight::load_auto(store, device, &format!("{mp}.down_proj"), gpu_bytes)?,
        }),
    };

    Ok(BackboneLayer { norm_weight, mixer })
}

fn load_stacked_experts(
    store: &ShardReader,
    device: &Device,
    mixer_prefix: &str,
    n_experts: usize,
    gpu_bytes: &mut u64,
) -> Result<StackedExperts> {
    let up0_w = format!("{mixer_prefix}.experts.0.up_proj.weight");
    let up0_s2 = format!("{mixer_prefix}.experts.0.up_proj.weight_scale_2");
    if store.contains(&up0_s2) {
        let up_w_len = store.tensor_info(&up0_w)?.byte_len;
        let up_s_len = store
            .tensor_info(&format!("{mixer_prefix}.experts.0.up_proj.weight_scale"))?
            .byte_len;
        let dn_w_len = store
            .tensor_info(&format!("{mixer_prefix}.experts.0.down_proj.weight"))?
            .byte_len;
        let dn_s_len = store
            .tensor_info(&format!("{mixer_prefix}.experts.0.down_proj.weight_scale"))?
            .byte_len;

        let mut w_up = device.new_buffer(n_experts * up_w_len)?;
        let mut s_up = device.new_buffer(n_experts * up_s_len)?;
        let mut s2_up = device.new_buffer(n_experts * 4)?;
        let mut w_dn = device.new_buffer(n_experts * dn_w_len)?;
        let mut s_dn = device.new_buffer(n_experts * dn_s_len)?;
        let mut s2_dn = device.new_buffer(n_experts * 4)?;

        for e in 0..n_experts {
            let ep = format!("{mixer_prefix}.experts.{e}");
            store.read_into_slice(
                &format!("{ep}.up_proj.weight"),
                &mut w_up.as_bytes_mut()[e * up_w_len..(e + 1) * up_w_len],
            )?;
            store.read_into_slice(
                &format!("{ep}.up_proj.weight_scale"),
                &mut s_up.as_bytes_mut()[e * up_s_len..(e + 1) * up_s_len],
            )?;
            let su2 = store.read_scalar_f32(&format!("{ep}.up_proj.weight_scale_2"))?;
            s2_up.as_bytes_mut()[e * 4..(e + 1) * 4].copy_from_slice(&su2.to_le_bytes());

            store.read_into_slice(
                &format!("{ep}.down_proj.weight"),
                &mut w_dn.as_bytes_mut()[e * dn_w_len..(e + 1) * dn_w_len],
            )?;
            store.read_into_slice(
                &format!("{ep}.down_proj.weight_scale"),
                &mut s_dn.as_bytes_mut()[e * dn_s_len..(e + 1) * dn_s_len],
            )?;
            let sd2 = store.read_scalar_f32(&format!("{ep}.down_proj.weight_scale_2"))?;
            s2_dn.as_bytes_mut()[e * 4..(e + 1) * 4].copy_from_slice(&sd2.to_le_bytes());
        }

        *gpu_bytes += (n_experts * (up_w_len + up_s_len + dn_w_len + dn_s_len + 8)) as u64;
        return Ok(StackedExperts::Nvfp4 {
            w_up,
            s_up,
            s2_up,
            w_dn,
            s_dn,
            s2_dn,
        });
    }

    // FP8 stacked experts (e.g. model-mtp-fp8.safetensors layer 1).
    let up0_info = store.tensor_info(&up0_w)?;
    if up0_info.dtype != DType::F8E4M3 {
        bail!("expected NVFP4 or FP8 experts under `{mixer_prefix}`, got {}", up0_info.dtype);
    }
    let up_w_len = up0_info.byte_len;
    let dn_w_len = store
        .tensor_info(&format!("{mixer_prefix}.experts.0.down_proj.weight"))?
        .byte_len;
    let up_s_info = store.tensor_info(&format!("{mixer_prefix}.experts.0.up_proj.weight_scale"))?;
    let dn_s_info = store.tensor_info(&format!("{mixer_prefix}.experts.0.down_proj.weight_scale"))?;
    let up_s_per_row = up_s_info.numel() > 1;
    let dn_s_per_row = dn_s_info.numel() > 1;
    let up_s_elems = up_s_info.numel();
    let dn_s_elems = dn_s_info.numel();

    let has_up_bias = store.contains(&format!("{mixer_prefix}.experts.0.up_proj.bias"));
    let has_dn_bias = store.contains(&format!("{mixer_prefix}.experts.0.down_proj.bias"));
    let up_b_len = if has_up_bias {
        store
            .tensor_info(&format!("{mixer_prefix}.experts.0.up_proj.bias"))?
            .numel()
            * 2
    } else {
        0
    };
    let dn_b_len = if has_dn_bias {
        store
            .tensor_info(&format!("{mixer_prefix}.experts.0.down_proj.bias"))?
            .numel()
            * 2
    } else {
        0
    };

    let mut w_up = device.new_buffer(n_experts * up_w_len)?;
    let mut s_up = device.new_buffer(n_experts * up_s_elems * 4)?;
    let mut bias_up = if has_up_bias {
        Some(device.new_buffer(n_experts * up_b_len)?)
    } else {
        None
    };
    let mut w_dn = device.new_buffer(n_experts * dn_w_len)?;
    let mut s_dn = device.new_buffer(n_experts * dn_s_elems * 4)?;
    let mut bias_dn = if has_dn_bias {
        Some(device.new_buffer(n_experts * dn_b_len)?)
    } else {
        None
    };

    for e in 0..n_experts {
        let ep = format!("{mixer_prefix}.experts.{e}");
        store.read_into_slice(
            &format!("{ep}.up_proj.weight"),
            &mut w_up.as_bytes_mut()[e * up_w_len..(e + 1) * up_w_len],
        )?;
        let su = store.read_f32_vec(&format!("{ep}.up_proj.weight_scale"))?;
        let s_off = e * up_s_elems * 4;
        for (j, &v) in su.iter().enumerate() {
            s_up.as_bytes_mut()[s_off + j * 4..s_off + (j + 1) * 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        if let Some(ref mut bu) = bias_up {
            store.read_into_slice(
                &format!("{ep}.up_proj.bias"),
                &mut bu.as_bytes_mut()[e * up_b_len..(e + 1) * up_b_len],
            )?;
        }

        store.read_into_slice(
            &format!("{ep}.down_proj.weight"),
            &mut w_dn.as_bytes_mut()[e * dn_w_len..(e + 1) * dn_w_len],
        )?;
        let sd = store.read_f32_vec(&format!("{ep}.down_proj.weight_scale"))?;
        let d_off = e * dn_s_elems * 4;
        for (j, &v) in sd.iter().enumerate() {
            s_dn.as_bytes_mut()[d_off + j * 4..d_off + (j + 1) * 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        if let Some(ref mut bd) = bias_dn {
            store.read_into_slice(
                &format!("{ep}.down_proj.bias"),
                &mut bd.as_bytes_mut()[e * dn_b_len..(e + 1) * dn_b_len],
            )?;
        }
    }

    *gpu_bytes += (n_experts
        * (up_w_len + dn_w_len + (up_s_elems + dn_s_elems) * 4 + up_b_len + dn_b_len))
        as u64;
    Ok(StackedExperts::Fp8 {
        w_up,
        s_up,
        s_up_per_row: up_s_per_row,
        bias_up,
        w_dn,
        s_dn,
        s_dn_per_row: dn_s_per_row,
        bias_dn,
    })
}

fn load_mtp_if_present(
    store: &ShardReader,
    device: &Device,
    cfg: &NemotronHConfig,
    gpu_bytes: &mut u64,
) -> Result<Option<MtpWeights>> {
    let prefix = if store.contains("llm.mtp.layers.0.eh_proj.weight") {
        "llm.mtp"
    } else if store.contains("mtp.layers.0.eh_proj.weight") {
        "mtp"
    } else {
        return Ok(None);
    };

    let l0 = format!("{prefix}.layers.0");
    let l1 = format!("{prefix}.layers.1");
    let (enorm_weight, eb) = store.load_bf16_buffer(device, &format!("{l0}.enorm.weight"))?;
    let (hnorm_weight, hb) = store.load_bf16_buffer(device, &format!("{l0}.hnorm.weight"))?;
    let (final_layernorm_weight, fb) =
        store.load_bf16_buffer(device, &format!("{l1}.final_layernorm.weight"))?;
    *gpu_bytes += eb + hb + fb;

    let eh_proj = LinearWeight::load_auto(store, device, &format!("{l0}.eh_proj"), gpu_bytes)?;
    let attn_layer =
        load_backbone_layer(store, device, &l0, BlockType::Attention, cfg, gpu_bytes)
            .context("loading MTP layer 0 (attention)")?;
    let moe_layer = load_backbone_layer(store, device, &l1, BlockType::Moe, cfg, gpu_bytes)
        .context("loading MTP layer 1 (MoE)")?;

    Ok(Some(MtpWeights {
        enorm_weight,
        hnorm_weight,
        eh_proj,
        attn_layer,
        moe_layer,
        final_layernorm_weight,
    }))
}

// ---------------------------------------------------------------------------
// Transient KV, Mamba-2 state, and scratch buffers (dropped after each call)
// ---------------------------------------------------------------------------

struct KvCache {
    k_cache: Buffer,
    v_cache: Buffer,
    offset: usize,
    max_seq: usize,
    kv_dim: usize,
}

impl KvCache {
    fn new(device: &Device, max_seq: usize, kv_dim: usize) -> Result<Self> {
        let bytes = max_seq * kv_dim * 2;
        Ok(Self {
            k_cache: device.new_buffer(bytes)?,
            v_cache: device.new_buffer(bytes)?,
            offset: 0,
            max_seq,
            kv_dim,
        })
    }

    fn trim(&mut self, rejected: usize) {
        self.offset = self.offset.saturating_sub(rejected);
    }

    fn ensure_capacity(&mut self, device: &Device, additional: usize) -> Result<()> {
        let needed = self.offset + additional;
        if needed <= self.max_seq {
            return Ok(());
        }
        let next_max = (self.max_seq * 2).max(needed + 256);
        let new_bytes = next_max * self.kv_dim * 2;
        let used_bytes = self.offset * self.kv_dim * 2;
        let mut new_k = device.new_buffer(new_bytes)?;
        let mut new_v = device.new_buffer(new_bytes)?;
        if used_bytes > 0 {
            new_k.as_bytes_mut()[..used_bytes]
                .copy_from_slice(&self.k_cache.as_bytes()[..used_bytes]);
            new_v.as_bytes_mut()[..used_bytes]
                .copy_from_slice(&self.v_cache.as_bytes()[..used_bytes]);
        }
        self.k_cache = new_k;
        self.v_cache = new_v;
        self.max_seq = next_max;
        Ok(())
    }
}

struct MambaState {
    conv_state: Buffer,
    ssm_state: Buffer,
    ssm_state_backup: Option<Buffer>,
    verify_conv_history: Option<Buffer>,
    verify_conv_out: Option<Buffer>,
    verify_in_proj_out: Option<Buffer>,
}

struct InferenceCache {
    mamba: Vec<MambaState>,
    kv: Vec<KvCache>,
}

impl InferenceCache {
    fn new(
        device: &Device,
        cfg: &NemotronHConfig,
        init_kv_seq: usize,
        with_rollback: bool,
        max_verify_t: usize,
    ) -> Result<Self> {
        let conv_dim = cfg.mamba_conv_dim();
        let state_len = cfg.conv_kernel.saturating_sub(1);
        let conv_state_bytes = (state_len * conv_dim * 2).max(2);
        let ssm_bytes = cfg.mamba_num_heads * cfg.mamba_head_dim * cfg.ssm_state_size * 4;
        let kv_dim = cfg.num_key_value_heads * cfg.effective_head_dim();
        let in_proj_dim = cfg.mamba_in_proj_size();

        let mut mamba = Vec::new();
        let mut kv = Vec::new();
        for &bt in &cfg.hybrid_override_pattern {
            match bt {
                BlockType::Mamba => {
                    let mut conv_state = device.new_buffer(conv_state_bytes)?;
                    conv_state.as_bytes_mut().fill(0);
                    let mut ssm_state = device.new_buffer(ssm_bytes)?;
                    ssm_state.as_bytes_mut().fill(0);

                    let (ssm_state_backup, verify_conv_history, verify_conv_out, verify_in_proj_out) =
                        if with_rollback {
                            (
                                Some(device.new_buffer(ssm_bytes)?),
                                Some(device.new_buffer((state_len + max_verify_t) * conv_dim * 2)?),
                                Some(device.new_buffer(max_verify_t * conv_dim * 2)?),
                                Some(device.new_buffer(max_verify_t * in_proj_dim * 2)?),
                            )
                        } else {
                            (None, None, None, None)
                        };
                    mamba.push(MambaState {
                        conv_state,
                        ssm_state,
                        ssm_state_backup,
                        verify_conv_history,
                        verify_conv_out,
                        verify_in_proj_out,
                    });
                }
                BlockType::Attention => {
                    kv.push(KvCache::new(device, init_kv_seq, kv_dim)?);
                }
                BlockType::Moe | BlockType::Mlp => {}
            }
        }
        Ok(Self { mamba, kv })
    }

    fn ensure_kv_capacity(&mut self, device: &Device, additional: usize) -> Result<()> {
        for kv in &mut self.kv {
            kv.ensure_capacity(device, additional)?;
        }
        Ok(())
    }

    fn backup_mamba_states(&mut self) {
        for st in &mut self.mamba {
            if let Some(ref mut backup) = st.ssm_state_backup {
                let len = st.ssm_state.len();
                backup.as_bytes_mut()[..len].copy_from_slice(&st.ssm_state.as_bytes()[..len]);
            }
        }
    }
}

struct BackboneScratch {
    x: Buffer,
    norm: Buffer,
    tmp_h: Buffer,
    mamba_in_proj: Buffer,
    mamba_conv_out: Buffer,
    mamba_y: Buffer,
    attn_q: Buffer,
    attn_k: Buffer,
    attn_v: Buffer,
    attn_out: Buffer,
    moe_ids: Buffer,
    moe_weights: Buffer,
    moe_h: Buffer,
    shared_h: Buffer,
    shared_out: Buffer,
    mlp_h: Option<Buffer>,
    mtp_concat: Option<Buffer>,
    mtp_norm_h: Option<Buffer>,
    mtp_h: Option<Buffer>,
    logits: Buffer,
    last_hidden: Buffer,
    argmax_out: Buffer,
    token_ids_buf: Buffer,
}

impl BackboneScratch {
    fn new(
        device: &Device,
        cfg: &NemotronHConfig,
        max_t: usize,
        max_verify_t: usize,
        with_mtp: bool,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.effective_head_dim();
        let kv_dim = cfg.num_key_value_heads * cfg.effective_head_dim();
        let top_k = cfg.num_experts_per_tok.unwrap_or(1);
        let moe_inter = cfg.moe_intermediate_size.unwrap_or(1);
        let shared_inter = cfg.moe_shared_expert_intermediate_size.unwrap_or(1);
        let has_mlp = cfg.hybrid_override_pattern.contains(&BlockType::Mlp);

        Ok(Self {
            x: device.new_buffer(max_t * h * 2)?,
            norm: device.new_buffer(max_t * h * 2)?,
            tmp_h: device.new_buffer(max_t * h * 2)?,
            mamba_in_proj: device.new_buffer(max_t * cfg.mamba_in_proj_size() * 2)?,
            mamba_conv_out: device.new_buffer(max_t * cfg.mamba_conv_dim() * 2)?,
            mamba_y: device.new_buffer(max_t * cfg.mamba_intermediate_size() * 2)?,
            attn_q: device.new_buffer(max_t * q_dim * 2)?,
            attn_k: device.new_buffer(max_t * kv_dim * 2)?,
            attn_v: device.new_buffer(max_t * kv_dim * 2)?,
            attn_out: device.new_buffer(max_t * q_dim * 2)?,
            moe_ids: device.new_buffer(max_t * top_k * 4)?,
            moe_weights: device.new_buffer(max_t * top_k * 4)?,
            moe_h: device.new_buffer(max_t * top_k * moe_inter * 2)?,
            shared_h: device.new_buffer(max_t * shared_inter * 2)?,
            shared_out: device.new_buffer(max_t * h * 2)?,
            mlp_h: if has_mlp && cfg.intermediate_size > 0 {
                Some(device.new_buffer(max_t * cfg.intermediate_size * 2)?)
            } else {
                None
            },
            mtp_concat: if with_mtp {
                Some(device.new_buffer(max_t * 2 * h * 2)?)
            } else {
                None
            },
            mtp_norm_h: if with_mtp {
                Some(device.new_buffer(max_t * h * 2)?)
            } else {
                None
            },
            mtp_h: if with_mtp {
                Some(device.new_buffer(max_t * h * 2)?)
            } else {
                None
            },
            logits: device.new_buffer(max_verify_t * cfg.vocab_size * 2)?,
            last_hidden: device.new_buffer(h * 2)?,
            argmax_out: device.new_buffer(max_verify_t * 4)?,
            token_ids_buf: device.new_buffer(max_t * 4)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Repetition penalty & sampling helpers
// ---------------------------------------------------------------------------

/// Apply HuggingFace/MLX repetition penalty over the trailing `context_size` tokens.
pub(crate) fn apply_repetition_penalty(
    logits: &mut [f32],
    history: &[u32],
    penalty: f32,
    context_size: usize,
) {
    if history.is_empty() || penalty <= 0.0 || (penalty - 1.0).abs() < 1e-6 {
        return;
    }
    let start = history.len().saturating_sub(context_size);
    let mut seen = HashSet::with_capacity(history.len() - start);
    for &tok in &history[start..] {
        if seen.insert(tok) && (tok as usize) < logits.len() {
            let v = logits[tok as usize];
            logits[tok as usize] = if v < 0.0 { v * penalty } else { v / penalty };
        }
    }
}

/// Deterministic lowest-index-wins argmax.
pub(crate) fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

pub(crate) struct SimpleRng(u64);

impl SimpleRng {
    pub(crate) fn from_seed(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn from_entropy() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        Self::from_seed(nanos ^ 0xA076_1D64_78BD_642F)
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((r >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Sample a token ID using temperature + optional nucleus (`top_p`) filtering.
pub(crate) fn sample_logits(logits: &[f32], temperature: f32, top_p: f32, rng: &mut SimpleRng) -> u32 {
    if temperature <= 0.0 {
        return argmax_f32(logits);
    }
    let inv_t = 1.0 / temperature;
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, ((v - max_v) * inv_t).exp()))
        .collect();
    let total: f32 = probs.iter().map(|&(_, p)| p).sum();
    if !(total > 0.0 && total.is_finite()) {
        return argmax_f32(logits);
    }
    let inv_total = 1.0 / total;
    for p in &mut probs {
        p.1 *= inv_total;
    }

    let cutoff = if top_p > 0.0 && top_p < 1.0 {
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        keep.max(1)
    } else {
        probs.len()
    };

    let kept = &probs[..cutoff];
    let renorm: f32 = kept.iter().map(|&(_, p)| p).sum();
    let target = rng.next_f32() * renorm;
    let mut acc = 0.0f32;
    for &(idx, p) in kept {
        acc += p;
        if acc >= target {
            return idx as u32;
        }
    }
    kept.last().map_or(0, |&(idx, _)| idx as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_penalty_scales_positive_and_negative_logits() {
        let mut logits = vec![2.0f32, -2.0, 4.0, 1.0];
        let history = [0u32, 1, 0, 2]; // context_size=2 only sees [0, 2]
        apply_repetition_penalty(&mut logits, &history, 2.0, 2);
        assert!((logits[0] - 1.0).abs() < 1e-6);
        assert!((logits[1] - -2.0).abs() < 1e-6);
        assert!((logits[2] - 2.0).abs() < 1e-6);
        assert!((logits[3] - 1.0).abs() < 1e-6);

        // Full window penalizes negative logit by multiplying.
        let mut logits2 = vec![2.0f32, -2.0];
        apply_repetition_penalty(&mut logits2, &[1], 1.5, 64);
        assert!((logits2[0] - 2.0).abs() < 1e-6);
        assert!((logits2[1] - -3.0).abs() < 1e-6);
    }

    #[test]
    fn sampling_greedy_and_nucleus_top_p() {
        let logits = vec![0.1f32, 5.0, 4.9, -10.0];
        let mut rng = SimpleRng::from_seed(42);
        assert_eq!(sample_logits(&logits, 0.0, 1.0, &mut rng), 1);
        assert_eq!(argmax_f32(&[1.0, 3.0, 3.0, 2.0]), 1);

        // With tiny top_p, must always select dominant token 1.
        for _ in 0..16 {
            assert_eq!(sample_logits(&logits, 1.0, 0.01, &mut rng), 1);
        }
        // With temperature > 0 and top_p = 0.99, token 3 (-10 logit) should never appear.
        for _ in 0..32 {
            let tok = sample_logits(&logits, 0.7, 0.99, &mut rng);
            assert!(tok == 1 || tok == 2, "unexpected token {tok}");
        }
    }
}
