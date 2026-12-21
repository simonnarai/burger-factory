//! Apple Silicon Metal GPU numerical parity tests for exact CED decoder tail
//! prefill (`PrefillCedMode::TailOnly` vs `PrefillCedMode::Off`).
//!
//! Uses a synthetic 4-layer DeepSeek-V4.1 checkpoint (`n_layers = 4`, `mid = 2`,
//! `sliding_window = 4` -> exact `ced_tail = (4 - 2) * (4 - 1) + 1 = 7`) and
//! verifies that `PrefillCedMode::TailOnly` matches full `PrefillCedMode::Off`
//! on both the final prompt logits and 4 subsequent decode steps (proving the
//! stored decoder sliding-window KV caches match too) across:
//! 1. `chunk_size = 8` (`chunk_size >= ced_tail`), `total_t = 16` (uniform split)
//! 2. `chunk_size = 8` (`chunk_size >= ced_tail`), `total_t = 13` (adaptive final-chunk split)
//! 3. `chunk_size = 4` (`chunk_size < ced_tail`), `total_t = 16` (multi-chunk trailing full decoder)
//! 4. Prefix-cache continuation (`start_pos = 12`, `total_t = 4 <= ced_tail`)

#[cfg(target_os = "macos")]
mod gpu {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use bf_metal::Device;
    use bf_models::deepseek_v41::DeepSeekV41Model;
    use bf_models::deepseek_v41::layer::LayerKvCache;
    use bf_models::deepseek_v41::model::{
        PrefillCedMode, can_use_ced, ced_decoder_tail_tokens,
    };
    use bf_weights::config::DeepSeekV41Config;
    use half::bf16;

    static NEXT_TMP_ID: AtomicUsize = AtomicUsize::new(0);
    static GPU_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct TempCheckpoint {
        dir: PathBuf,
    }

    impl TempCheckpoint {
        fn new(tag: &str) -> Self {
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "bf_ced_tail_parity_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp checkpoint dir");
            Self { dir }
        }

        fn path(&self) -> &Path {
            &self.dir
        }
    }

    impl Drop for TempCheckpoint {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn with_env_override<R>(key: &str, val: Option<&str>, f: impl FnOnce() -> R) -> R {
        let old = std::env::var_os(key);
        match val {
            Some(v) => unsafe {
                std::env::set_var(key, v);
            },
            None => unsafe {
                std::env::remove_var(key);
            },
        }
        let res = f();
        match old {
            Some(v) => unsafe {
                std::env::set_var(key, v);
            },
            None => unsafe {
                std::env::remove_var(key);
            },
        }
        res
    }

    fn lcg_f32(count: usize, mut seed: u32, amp: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((seed >> 8) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * amp);
        }
        out
    }

    fn encode_bf16(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        out
    }

    fn encode_f32(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn write_bf16_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: &[usize],
        vals: &[f32],
    ) {
        tensors.push((
            name.to_string(),
            "BF16".to_string(),
            shape.to_vec(),
            encode_bf16(vals),
        ));
    }

    fn write_f32_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: &[usize],
        vals: &[f32],
    ) {
        tensors.push((
            name.to_string(),
            "F32".to_string(),
            shape.to_vec(),
            encode_f32(vals),
        ));
    }

    fn write_u8_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: &[usize],
        vals: &[u8],
    ) {
        tensors.push((
            name.to_string(),
            "U8".to_string(),
            shape.to_vec(),
            vals.to_vec(),
        ));
    }

    fn write_u32_bytes_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: &[usize],
        bytes: &[u8],
    ) {
        tensors.push((
            name.to_string(),
            "U32".to_string(),
            shape.to_vec(),
            bytes.to_vec(),
        ));
    }

    fn write_mxfp8_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        rows: usize,
        k: usize,
        seed: u32,
    ) {
        let table: [u8; 8] = [0x38, 0xB8, 0x30, 0xB0, 0x28, 0xA8, 0x34, 0xB4];
        let mut weight = Vec::with_capacity(rows * k);
        for i in 0..rows * k {
            weight.push(table[((i as u32 * 13 + seed * 7) % 8) as usize]);
        }
        write_u32_bytes_tensor(
            tensors,
            &format!("{prefix}.weight"),
            &[rows, k / 4],
            &weight,
        );
        let mut scales = Vec::with_capacity(rows * (k / 32));
        for i in 0..rows * (k / 32) {
            scales.push(123u8 + ((i as u32 + seed) % 3) as u8);
        }
        write_u8_tensor(
            tensors,
            &format!("{prefix}.scales"),
            &[rows, k / 32],
            &scales,
        );
    }

    fn write_mxfp4_tensor(
        tensors: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        experts: usize,
        rows: usize,
        k: usize,
        seed: u32,
    ) {
        let bytes_per_row = k / 2;
        let mut weight = Vec::with_capacity(experts * rows * bytes_per_row);
        for i in 0..experts * rows * bytes_per_row {
            let lo = ((i as u32 * 5 + seed) % 16) as u8;
            let hi = ((i as u32 * 9 + seed + 3) % 16) as u8;
            weight.push((hi << 4) | lo);
        }
        write_u32_bytes_tensor(
            tensors,
            &format!("{prefix}.weight"),
            &[experts, rows, k / 8],
            &weight,
        );
        let mut scales = Vec::with_capacity(experts * rows * (k / 32));
        for i in 0..experts * rows * (k / 32) {
            scales.push(122u8 + ((i as u32 + seed) % 3) as u8);
        }
        write_u8_tensor(
            tensors,
            &format!("{prefix}.scales"),
            &[experts, rows, k / 32],
            &scales,
        );
    }

    /// Build a synthetic 4-layer CED-eligible DeepSeek-V4.1 checkpoint with
    /// `sliding_window = 4` (`ced_tail = (4 - 2) * (4 - 1) + 1 = 7`).
    fn build_synthetic_ced_checkpoint(dir: &Path) -> DeepSeekV41Config {
        let mut cfg = DeepSeekV41Config::default();
        cfg.bos_token_id = Some(0);
        cfg.eos_token_id = Some(1);
        cfg.pad_token_id = Some(2);
        let tc = &mut cfg.text_config;
        tc.num_hidden_layers = 4;
        tc.hidden_size = 256;
        tc.num_attention_heads = 8;
        tc.num_key_value_heads = 1;
        tc.head_dim = 64;
        tc.qk_rope_head_dim = 32;
        tc.q_lora_rank = 128;
        tc.o_groups = 4;
        tc.o_lora_rank = 128;
        tc.n_routed_experts = 16;
        tc.num_experts_per_tok = 6;
        tc.moe_intermediate_size = 256;
        tc.n_shared_experts = 1;
        tc.hc_mult = 4;
        tc.vocab_size = 256;
        tc.kv_source_layer_ids = vec![0, 2];
        tc.index_source_layer_ids = vec![0, 2];
        tc.compress_ratios = vec![2, 2, 1, 1];
        tc.sliding_window = 4;
        tc.index_head_dim = 64;
        tc.index_n_heads = 4;
        tc.index_topk = 16;
        tc.rms_norm_eps = 1e-6;
        tc.candidate_source_layer_id = 2;
        tc.candidate_topk_blocks = 2048;
        tc.candidate_block_size = 8;
        tc.engram_layer_ids = Vec::new();
        tc.num_nextn_predict_layers = 0;
        // Strictly above `mid = 2` so `can_use_ced(&tc)` is true.
        tc.dspark_target_layer_ids = vec![3];
        tc.dspark_n_routed_experts = 16;
        tc.dspark_num_experts_per_tok = 3;

        let tc = cfg.text_config.clone();
        assert!(can_use_ced(&tc), "synthetic config must be CED-eligible");
        assert_eq!(ced_decoder_tail_tokens(&tc), 7);

        let mut json = serde_json::to_value(&cfg).unwrap();
        json["max_position_embeddings"] = serde_json::json!(256);
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&json).unwrap(),
        )
        .unwrap();

        let d = tc.hidden_size;
        let hc = tc.hc_mult;
        let hd = tc.head_dim;
        let q_rank = tc.q_lora_rank;
        let og = tc.o_groups;
        let o_rank = tc.o_lora_rank;
        let inter = tc.moe_intermediate_size;
        let idxh = tc.index_n_heads;
        let idxd = tc.index_head_dim;
        let e = tc.n_routed_experts;
        let vocab = tc.vocab_size;

        let mut tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        write_bf16_tensor(
            &mut tensors,
            "language_model.embed.weight",
            &[vocab, d],
            &lcg_f32(vocab * d, 101, 0.25),
        );
        write_bf16_tensor(
            &mut tensors,
            "language_model.norm.weight",
            &[d],
            &vec![1.0f32; d],
        );
        write_bf16_tensor(
            &mut tensors,
            "language_model.head.weight",
            &[vocab, d],
            &lcg_f32(vocab * d, 102, 0.35),
        );

        for layer in 0..tc.num_hidden_layers {
            let p = format!("language_model.layers.{layer}");
            let seed = 1000 + layer as u32 * 100;
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_attn_fn"),
                &[24, hc * d],
                &lcg_f32(24 * hc * d, seed + 1, 0.01),
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_attn_base"),
                &[24],
                &lcg_f32(24, seed + 21, 0.05),
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_attn_scale"),
                &[3],
                &vec![1.0f32; 3],
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_ffn_fn"),
                &[24, hc * d],
                &lcg_f32(24 * hc * d, seed + 2, 0.01),
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_ffn_base"),
                &[24],
                &lcg_f32(24, seed + 22, 0.05),
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.hc_ffn_scale"),
                &[3],
                &vec![1.0f32; 3],
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.attn_norm.weight"),
                &[d],
                &vec![1.0f32; d],
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.ffn_norm.weight"),
                &[d],
                &vec![1.0f32; d],
            );
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.attn.attn_sink"),
                &[tc.num_attention_heads],
                &lcg_f32(tc.num_attention_heads, seed + 23, 0.5),
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.attn.wq_a"),
                q_rank,
                d,
                seed + 3,
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.attn.q_norm.weight"),
                &[q_rank],
                &vec![1.0f32; q_rank],
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.attn.wq_b"),
                tc.num_attention_heads * hd,
                q_rank,
                seed + 4,
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.attn.wkv"),
                hd,
                d,
                seed + 5,
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.attn.kv_norm.weight"),
                &[hd],
                &vec![1.0f32; hd],
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.attn.wo_a.weight"),
                &[og * o_rank, tc.num_attention_heads * hd / og],
                &lcg_f32(
                    og * o_rank * (tc.num_attention_heads * hd / og),
                    seed + 6,
                    0.08,
                ),
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.attn.wo_b"),
                d,
                og * o_rank,
                seed + 7,
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.ffn.shared_experts.w1"),
                inter,
                d,
                seed + 8,
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.ffn.shared_experts.w3"),
                inter,
                d,
                seed + 9,
            );
            write_mxfp8_tensor(
                &mut tensors,
                &format!("{p}.ffn.shared_experts.w2"),
                d,
                inter,
                seed + 10,
            );
            write_bf16_tensor(
                &mut tensors,
                &format!("{p}.ffn.gate.weight"),
                &[e, d],
                &lcg_f32(e * d, seed + 11, 0.2),
            );
            let mut gate_bias = lcg_f32(e, seed + 24, 0.15);
            for (idx, b) in gate_bias.iter_mut().enumerate() {
                let perm = (idx * 5 + layer * 3) % e;
                *b += ((perm as f32) - (e as f32) * 0.5) * 0.35;
            }
            write_f32_tensor(
                &mut tensors,
                &format!("{p}.ffn.gate.bias"),
                &[e],
                &gate_bias,
            );
            write_mxfp4_tensor(
                &mut tensors,
                &format!("{p}.ffn.experts.w1"),
                e,
                inter,
                d,
                seed + 12,
            );
            write_mxfp4_tensor(
                &mut tensors,
                &format!("{p}.ffn.experts.w3"),
                e,
                inter,
                d,
                seed + 13,
            );
            write_mxfp4_tensor(
                &mut tensors,
                &format!("{p}.ffn.experts.w2"),
                e,
                d,
                inter,
                seed + 14,
            );
            if tc.kv_source_layer_ids.contains(&layer) {
                let ratio = tc.compress_ratios[layer];
                write_bf16_tensor(
                    &mut tensors,
                    &format!("{p}.attn.compressor.norm.weight"),
                    &[hd],
                    &vec![1.0f32; hd],
                );
                write_bf16_tensor(
                    &mut tensors,
                    &format!("{p}.attn.compressor.wkv.weight"),
                    &[hd, d],
                    &lcg_f32(hd * d, seed + 15, 0.08),
                );
                if ratio > 1 {
                    write_bf16_tensor(
                        &mut tensors,
                        &format!("{p}.attn.compressor.wgate.weight"),
                        &[hd, d],
                        &lcg_f32(hd * d, seed + 16, 0.08),
                    );
                }
            }
            if tc.index_source_layer_ids.contains(&layer) {
                write_mxfp8_tensor(
                    &mut tensors,
                    &format!("{p}.attn.indexer.wq_b"),
                    idxh * idxd,
                    q_rank,
                    seed + 17,
                );
                write_bf16_tensor(
                    &mut tensors,
                    &format!("{p}.attn.indexer.weights_proj.weight"),
                    &[idxh, d],
                    &lcg_f32(idxh * d, seed + 18, 0.08),
                );
                if tc.kv_source_layer_ids.contains(&layer) {
                    write_bf16_tensor(
                        &mut tensors,
                        &format!("{p}.attn.indexer.wk.weight"),
                        &[idxd, hd],
                        &lcg_f32(idxd * hd, seed + 19, 0.08),
                    );
                    write_bf16_tensor(
                        &mut tensors,
                        &format!("{p}.attn.indexer.k_norm.weight"),
                        &[idxd],
                        &vec![1.0f32; idxd],
                    );
                }
            }
        }

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(&bytes);
            let end = data.len();
            header.insert(
                name,
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let mut header_bytes =
            serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file = Vec::new();
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        cfg
    }

    fn argmax(row: &[f32]) -> usize {
        row.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx)
            .unwrap_or(0)
    }

    fn assert_logits_match(label: &str, reference: &[f32], candidate: &[f32]) {
        assert_eq!(reference.len(), candidate.len(), "{label}: length mismatch");
        let mut max_abs = 0.0f32;
        let mut dot = 0.0f64;
        let mut norm_a = 0.0f64;
        let mut norm_b = 0.0f64;
        for (&a, &b) in reference.iter().zip(candidate.iter()) {
            assert!(a.is_finite() && b.is_finite(), "{label}: non-finite logit");
            max_abs = max_abs.max((a - b).abs());
            dot += (a as f64) * (b as f64);
            norm_a += (a as f64) * (a as f64);
            norm_b += (b as f64) * (b as f64);
        }
        let cosine = dot / (norm_a.sqrt() * norm_b.sqrt()).max(1e-12);
        let ref_top = argmax(reference);
        let cand_top = argmax(candidate);
        assert_eq!(
            ref_top, cand_top,
            "{label}: argmax mismatch ref={ref_top} cand={cand_top} max_abs={max_abs:.6} cosine={cosine:.6}"
        );
        assert!(
            max_abs <= 2e-2 && cosine >= 0.9995,
            "{label}: parity failed max_abs={max_abs:.6} cosine={cosine:.6}"
        );
    }

    fn run_prefill_and_decode(
        model_dir: &Path,
        chunk_size: usize,
        prompt: &[u32],
        decode_tokens: &[u32],
        ced_mode: PrefillCedMode,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let chunk_str = chunk_size.to_string();
        with_env_override("BF_PREFILL_CHUNK_SIZE", Some(&chunk_str), || {
            with_env_override("BF_CED_PREFILL", None, || {
                with_env_override("BF_CED_TAIL_TOKENS", None, || {
                    let device = Device::system_default()
                        .expect("Apple Silicon Metal device required");
                    let queue = device.new_command_queue().expect("command queue");
                    let mut model = DeepSeekV41Model::load(&device, model_dir, None)
                        .expect("load model");
                    let cfg = model.text_config().clone();
                    let mut caches = LayerKvCache::new_all(&device, &cfg, 128)
                        .expect("kv caches");
                    let mut history = Vec::new();
                    let prefill_out = model
                        .forward_tokens_prefill_ced(
                            &queue,
                            prompt,
                            &mut caches,
                            &mut history,
                            0,
                            true,
                            ced_mode,
                        )
                        .expect("prefill");
                    let prefill_last = prefill_out.logits_row_f32(0);

                    let mut decode_logits = Vec::with_capacity(decode_tokens.len());
                    let mut pos = prompt.len();
                    for &tok in decode_tokens {
                        let out = model
                            .forward_tokens_with_engram_history(
                                &queue,
                                &[tok],
                                &mut caches,
                                &mut history,
                                pos,
                                false,
                            )
                            .expect("decode step");
                        decode_logits.push(out.logits_row_f32(0));
                        pos += 1;
                    }
                    (prefill_last, decode_logits)
                })
            })
        })
    }

    #[test]
    fn ced_tail_only_matches_full_prefill_and_decode_across_chunk_sizes() {
        let _guard = GPU_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ckpt = TempCheckpoint::new("exact_tail");
        build_synthetic_ced_checkpoint(ckpt.path());

        let decode_tokens = [42u32, 7, 19, 88];
        let prompt16: Vec<u32> = (0..16u32).map(|i| (i * 11 + 3) % 256).collect();
        let prompt13: Vec<u32> = (0..13u32).map(|i| (i * 13 + 5) % 256).collect();

        // 1. chunk_size = 8 (>= ced_tail = 7), total_t = 16 (uniform 8 + 8 -> TailOnly(7)).
        let (ref16_c8, ref16_dec_c8) = run_prefill_and_decode(
            ckpt.path(),
            8,
            &prompt16,
            &decode_tokens,
            PrefillCedMode::Off,
        );
        let (ced16_c8, ced16_dec_c8) = run_prefill_and_decode(
            ckpt.path(),
            8,
            &prompt16,
            &decode_tokens,
            PrefillCedMode::TailOnly,
        );
        assert_logits_match("T=16 chunk=8 prefill", &ref16_c8, &ced16_c8);
        for (step, (r, c)) in ref16_dec_c8.iter().zip(ced16_dec_c8.iter()).enumerate() {
            assert_logits_match(&format!("T=16 chunk=8 decode[{step}]"), r, c);
        }

        // 2. chunk_size = 8 (>= ced_tail = 7), total_t = 13 (adaptive 6 + 7 -> TailOnly(7)).
        let (ref13_c8, ref13_dec_c8) = run_prefill_and_decode(
            ckpt.path(),
            8,
            &prompt13,
            &decode_tokens,
            PrefillCedMode::Off,
        );
        let (ced13_c8, ced13_dec_c8) = run_prefill_and_decode(
            ckpt.path(),
            8,
            &prompt13,
            &decode_tokens,
            PrefillCedMode::TailOnly,
        );
        assert_logits_match("T=13 chunk=8 prefill", &ref13_c8, &ced13_c8);
        for (step, (r, c)) in ref13_dec_c8.iter().zip(ced13_dec_c8.iter()).enumerate() {
            assert_logits_match(&format!("T=13 chunk=8 decode[{step}]"), r, c);
        }

        // 3. chunk_size = 4 (< ced_tail = 7), total_t = 16 (SkipDecoder 0..8, Off 8..16).
        let (ref16_c4, ref16_dec_c4) = run_prefill_and_decode(
            ckpt.path(),
            4,
            &prompt16,
            &decode_tokens,
            PrefillCedMode::Off,
        );
        let (ced16_c4, ced16_dec_c4) = run_prefill_and_decode(
            ckpt.path(),
            4,
            &prompt16,
            &decode_tokens,
            PrefillCedMode::TailOnly,
        );
        assert_logits_match("T=16 chunk=4 prefill", &ref16_c4, &ced16_c4);
        for (step, (r, c)) in ref16_dec_c4.iter().zip(ced16_dec_c4.iter()).enumerate() {
            assert_logits_match(&format!("T=16 chunk=4 decode[{step}]"), r, c);
        }
    }

    #[test]
    fn ced_tail_only_preserves_prefix_cache_when_suffix_le_ced_tail() {
        let _guard = GPU_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ckpt = TempCheckpoint::new("prefix_continue");
        build_synthetic_ced_checkpoint(ckpt.path());

        let prompt: Vec<u32> = (0..16u32).map(|i| (i * 11 + 3) % 256).collect();
        let decode_tokens = [42u32, 7, 19, 88];
        let run_split = |suffix_mode: PrefillCedMode| -> (Vec<f32>, Vec<Vec<f32>>) {
            with_env_override("BF_PREFILL_CHUNK_SIZE", Some("8"), || {
                with_env_override("BF_CED_PREFILL", None, || {
                    with_env_override("BF_CED_TAIL_TOKENS", None, || {
                        let device = Device::system_default()
                            .expect("Apple Silicon Metal device required");
                        let queue = device.new_command_queue().expect("command queue");
                        let mut model = DeepSeekV41Model::load(&device, ckpt.path(), None)
                            .expect("load model");
                        let cfg = model.text_config().clone();
                        let mut caches = LayerKvCache::new_all(&device, &cfg, 128)
                            .expect("kv caches");
                        let mut history = Vec::new();
                        // Cached prefix [0..12]
                        model
                            .forward_tokens_prefill_ced(
                                &queue,
                                &prompt[..12],
                                &mut caches,
                                &mut history,
                                0,
                                false,
                                PrefillCedMode::Off,
                            )
                            .expect("prefix");
                        // Short suffix [12..16] (len 4 <= ced_tail = 7): must NOT
                        // clear cached decoder sliding windows!
                        let out = model
                            .forward_tokens_prefill_ced(
                                &queue,
                                &prompt[12..],
                                &mut caches,
                                &mut history,
                                12,
                                true,
                                suffix_mode,
                            )
                            .expect("suffix");
                        let last = out.logits_row_f32(0);
                        let mut dec = Vec::with_capacity(decode_tokens.len());
                        let mut pos = prompt.len();
                        for &tok in &decode_tokens {
                            let step_out = model
                                .forward_tokens_with_engram_history(
                                    &queue,
                                    &[tok],
                                    &mut caches,
                                    &mut history,
                                    pos,
                                    false,
                                )
                                .expect("decode");
                            dec.push(step_out.logits_row_f32(0));
                            pos += 1;
                        }
                        (last, dec)
                    })
                })
            })
        };

        let (ref_last, ref_dec) = run_split(PrefillCedMode::Off);
        let (ced_last, ced_dec) = run_split(PrefillCedMode::TailOnly);
        assert_logits_match("prefix-cache suffix prefill", &ref_last, &ced_last);
        for (step, (r, c)) in ref_dec.iter().zip(ced_dec.iter()).enumerate() {
            assert_logits_match(&format!("prefix-cache suffix decode[{step}]"), r, c);
        }
    }
}
