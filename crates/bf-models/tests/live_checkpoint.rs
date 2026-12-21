//! Live-checkpoint verification tests (ignored by default; run on macOS with
//! `BF_LIVE_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214-Uncensored-oQ4e-ngram-mtp`).

#[cfg(target_os = "macos")]
mod live {
    use std::path::PathBuf;
    use std::time::Instant;

    use bf_metal::Device;
    use bf_models::deepseek_v41::{DSparkWeights, DeepSeekLayerWeights, ExpertLoad};
    use bf_tokenizer::{BfTokenizer, build_engram_token_map};
    use bf_weights::{DeepSeekV41Config, SafetensorsStore};

    fn model_dir() -> PathBuf {
        std::env::var("BF_LIVE_MODEL_DIR")
            .map(PathBuf::from)
            .expect("set BF_LIVE_MODEL_DIR to a DeepSeek-V4.1 checkpoint directory")
    }

    #[test]
    #[ignore]
    fn live_engram_compressed_vocab_matches_99092() {
        let dir = model_dir();
        let cfg = DeepSeekV41Config::from_model_dir(&dir).expect("config.json");
        let t0 = Instant::now();
        let tok = BfTokenizer::from_model_dir(&dir).expect("tokenizer.json");
        let (map, compressed_size) = build_engram_token_map(&tok).expect("engram token map");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "BfTokenizer vocab={} compressed_vocab={} expected={} (built in {:.1} ms)",
            tok.vocab_size(),
            compressed_size,
            cfg.text_config.engram_compressed_vocab_size,
            ms
        );
        assert_eq!(map.len(), tok.vocab_size());
        assert_eq!(
            compressed_size, cfg.text_config.engram_compressed_vocab_size,
            "Engram compressed vocab mismatch!"
        );
    }

    #[test]
    #[ignore]
    fn live_checkpoint_tensor_loading_smoke() {
        let dir = model_dir();
        let device = Device::system_default().expect("Metal device");
        let t0 = Instant::now();
        let cfg = DeepSeekV41Config::from_model_dir(&dir).expect("config.json");
        let store = SafetensorsStore::open_dir(&dir).expect("open_dir");
        let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "SafetensorsStore opened {} tensors in {:.2} ms",
            store.tensor_names().count(),
            open_ms
        );

        // Verify top-level tensors exist
        for name in [
            "language_model.embed.weight",
            "language_model.norm.weight",
            "language_model.head.weight",
        ] {
            assert!(store.contains(name), "missing top-level tensor `{name}`");
        }

        // Verify Engram tensor names exist in the 83-shard index (101 GiB each -> never load_to_metal!)
        for &elayer in &[1usize, 14] {
            for suffix in [
                "engram.embed.weight",
                "engram.embed.scales",
                "engram.wkv.weight",
                "engram.wkv.scales",
                "engram.q_weight",
                "engram.k_weight",
            ] {
                let name = format!("language_model.layers.{elayer}.{suffix}");
                assert!(store.contains(&name), "missing Engram tensor `{name}`");
            }
        }

        // Load one representative layer of each architectural kind (drop immediately, < 4 GB):
        //   0  = local-only (ratio=0)
        //   1  = local-only + Engram table 0 (ratio=0, offloaded pread + EngramRowCache ~69 MB)
        //   2  = kv_source + index_source (ratio=2)
        //  14  = kv_source + index_source + Engram table 1 (ratio=2, offloaded pread + EngramRowCache ~69 MB)
        //  20  = midpoint kv_source + index_source (ratio=1)
        //  24  = non-kv_source + index_source (attn_ratio=1)
        for &layer_idx in &[0usize, 1, 2, 14, 20, 24] {
            let tl = Instant::now();
            let layer = DeepSeekLayerWeights::load_layer(
                &device,
                &store,
                &cfg.text_config,
                layer_idx,
                ExpertLoad::AllResident {
                    packed_scales: false,
                },
            )
            .unwrap_or_else(|e| panic!("failed to load layer {layer_idx}: {e:#}"));
            if let Some(engram) = layer.engram.as_ref() {
                let mut buf = vec![0u8; 3 * 264];
                engram
                    .fill_rows(&[0, 1, 42], &mut buf)
                    .unwrap_or_else(|e| panic!("engram fill_rows failed on layer {layer_idx}: {e:#}"));
                let mut buf2 = vec![0u8; 3 * 264];
                engram
                    .fill_rows(&[0, 1, 42], &mut buf2)
                    .unwrap_or_else(|e| panic!("engram cached fill_rows failed on layer {layer_idx}: {e:#}"));
                assert_eq!(buf, buf2, "cached engram rows must match cold pread bytes");
                if let Some(stats) = engram.cache_stats() {
                    assert_eq!(stats.misses, 3);
                    assert_eq!(stats.hits, 3);
                }
            } else {
                assert!(
                    layer_idx != 1 && layer_idx != 14,
                    "expected Engram weights on layer {layer_idx}"
                );
            }
            println!(
                "Loaded layer {:2} (ratio={}, attn_ratio={}, engram={}) in {:.1} ms",
                layer_idx,
                layer.ratio,
                layer.attn_ratio,
                layer.engram.is_some(),
                tl.elapsed().as_secs_f64() * 1000.0
            );
            drop(layer);
        }

        // Load DSpark 3-stage drafter (~small, 128 experts/stage)
        let td = Instant::now();
        let dspark = DSparkWeights::load(&device, &store, &cfg.text_config)
            .unwrap_or_else(|e| panic!("failed to load DSpark: {e:#}"));
        println!(
            "Loaded DSpark ({} stages) in {:.1} ms",
            dspark.stages,
            td.elapsed().as_secs_f64() * 1000.0
        );
        drop(dspark);
    }

    fn read_f32_bin(path: &std::path::Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn parity_metrics(actual: &[f32], expected: &[f32]) -> (f64, f64, f64) {
        assert_eq!(actual.len(), expected.len());
        let mut max_abs = 0.0f64;
        let mut sq_err = 0.0f64;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in actual.iter().zip(expected.iter()) {
            let a = a as f64;
            let b = b as f64;
            let diff = (a - b).abs();
            if diff > max_abs {
                max_abs = diff;
            }
            sq_err += diff * diff;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let rms = (sq_err / actual.len().max(1) as f64).sqrt();
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            0.0
        };
        (max_abs, rms, cos)
    }

    #[test]
    #[ignore]
    fn live_layer0_parity_against_omlx() {
        use bf_models::deepseek_v41::{
            DeepSeekKernels, LayerForwardArgs, LayerKvCache, LayerScratch, MlaDsaKernels,
            SharedLayerState,
        };
        use half::bf16;

        let dir = model_dir();
        let ref_dir = PathBuf::from(
            std::env::var("BF_LAYER0_REF_DIR").unwrap_or_else(|_| "/tmp/bf_layer0_ref".into()),
        );
        let tokens: Vec<u32> = serde_json::from_str(
            &std::fs::read_to_string(ref_dir.join("tokens.json")).expect("tokens.json"),
        )
        .expect("parse tokens.json");
        let ref_h_in = read_f32_bin(&ref_dir.join("h_in.f32.bin"));
        let ref_h_out = read_f32_bin(&ref_dir.join("h_out.f32.bin"));
        let ref_pre_out = read_f32_bin(&ref_dir.join("pre_out.f32.bin"));

        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue().expect("queue");
        let cfg = DeepSeekV41Config::from_model_dir(&dir).expect("config.json");
        let tc = &cfg.text_config;
        let store = SafetensorsStore::open_dir(&dir).expect("open_dir");
        let kernels = DeepSeekKernels::new(&device).expect("kernels");
        let mla = MlaDsaKernels::new(&device).expect("mla");
        let embed = store
            .load_to_metal(&device, "language_model.embed.weight")
            .expect("embed");
        let mut layer0 = DeepSeekLayerWeights::load_layer(
            &device,
            &store,
            tc,
            0,
            ExpertLoad::AllResident {
                packed_scales: false,
            },
        )
        .expect("layer 0");

        let t = tokens.len();
        let d = tc.hidden_size;
        let hc = tc.hc_mult;
        let mut scratch = LayerScratch::new(&device, tc, t.max(16), 256).expect("scratch");
        let mut shared = SharedLayerState::new();
        let mut cache = LayerKvCache::new(&device, tc, 0, 256).expect("cache");

        scratch.fill_tokens(&tokens);
        scratch.fill_pre_identity(t);

        // Embed lookup -> scratch.h
        let cb0 = queue.new_command_buffer().expect("cb0");
        {
            let mut enc = cb0.new_compute_encoder().expect("enc");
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
        cb0.wait_until_completed().expect("embed wait");

        // Verify embedding matches ref_h_in
        let h_in_actual: Vec<f32> = scratch.h.as_bytes()[..t * hc * d * 2]
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let (in_max, in_rms, in_cos) = parity_metrics(&h_in_actual, &ref_h_in);
        println!(
            "Layer-0 h_in  parity: max_abs={in_max:.6e} rms={in_rms:.6e} cos={in_cos:.12}"
        );
        assert!(in_max <= 1e-6, "embedding mismatch: {in_max}");

        // Forward Layer 0
        let cb1 = queue.new_command_buffer().expect("cb1");
        let committed = layer0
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
                    engram_row_ids: None,
                    capture_out: None,
                    offload: None,
                },
                &cb1,
                &queue,
            )
            .expect("layer0.forward");
        if !committed {
            cb1.commit();
            cb1.wait_until_completed().expect("layer0 wait");
        }

        let h_out_actual: Vec<f32> = scratch.h.as_bytes()[..t * hc * d * 2]
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let pre_out_actual: Vec<f32> = scratch.pre.as_bytes()[..t * hc * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let (h_max, h_rms, h_cos) = parity_metrics(&h_out_actual, &ref_h_out);
        let (p_max, p_rms, p_cos) = parity_metrics(&pre_out_actual, &ref_pre_out);
        let ref_ap = read_f32_bin(&ref_dir.join("ap.f32.bin"));
        let ref_attn_sub = read_f32_bin(&ref_dir.join("attn_sub.f32.bin"));
        let ap_actual: Vec<f32> = scratch.mix_pre.as_bytes()[..t * hc * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let attn_sub_actual: Vec<f32> = scratch.attn_sub.as_bytes()[..t * d * 2]
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let (ap_max, ap_rms, ap_cos) = parity_metrics(&ap_actual, &ref_ap);
        let (as_max, as_rms, as_cos) = parity_metrics(&attn_sub_actual, &ref_attn_sub);
        let bf16_vec = |buf: &bf_metal::Buffer, n: usize| -> Vec<f32> {
            buf.as_bytes()[..n * 2]
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()
        };
        let (qr_max, qr_rms, qr_cos) = parity_metrics(
            &bf16_vec(&scratch.qr, t * tc.q_lora_rank),
            &read_f32_bin(&ref_dir.join("qr.f32.bin")),
        );
        let (q_max, q_rms, q_cos) = parity_metrics(
            &bf16_vec(&scratch.q_rope, t * tc.num_attention_heads * tc.head_dim),
            &read_f32_bin(&ref_dir.join("q_rope.f32.bin")),
        );
        let (kv_max, kv_rms, kv_cos) = parity_metrics(
            &bf16_vec(&scratch.kv_rope, t * tc.head_dim),
            &read_f32_bin(&ref_dir.join("kv_rope.f32.bin")),
        );
        println!(
            "Layer-0 ap       parity: max_abs={ap_max:.6e} rms={ap_rms:.6e} cos={ap_cos:.10}"
        );
        println!(
            "Layer-0 qr       parity: max_abs={qr_max:.6e} rms={qr_rms:.6e} cos={qr_cos:.10}"
        );
        println!(
            "Layer-0 q_rope   parity: max_abs={q_max:.6e} rms={q_rms:.6e} cos={q_cos:.10}"
        );
        println!(
            "Layer-0 kv_rope  parity: max_abs={kv_max:.6e} rms={kv_rms:.6e} cos={kv_cos:.10}"
        );
        println!(
            "Layer-0 attn_sub parity: max_abs={as_max:.6e} rms={as_rms:.6e} cos={as_cos:.10}"
        );
        println!(
            "Layer-0 h_out    parity: max_abs={h_max:.6e} rms={h_rms:.6e} cos={h_cos:.10}"
        );
        println!(
            "Layer-0 pre      parity: max_abs={p_max:.6e} rms={p_rms:.6e} cos={p_cos:.10}"
        );
        assert!(
            h_cos >= 0.999,
            "Layer-0 h_out cosine too low: {h_cos} (rms={h_rms}, max={h_max})"
        );
        assert!(
            p_max <= 1e-2,
            "Layer-0 pre_out mismatch: max={p_max}, rms={p_rms}"
        );
    }

    #[test]
    #[ignore]
    fn live_layer_n_parity_against_omlx() {
        use bf_models::deepseek_v41::{
            DeepSeekKernels, LayerForwardArgs, LayerKvCache, LayerScratch, MlaDsaKernels,
            SharedLayerState, compute_engram_rows_for_chunk,
        };
        use bf_offload::EngramHasher;
        use half::bf16;

        let layer_idx: usize = std::env::var("BF_PARITY_LAYER")
            .unwrap_or_else(|_| "1".into())
            .parse()
            .expect("BF_PARITY_LAYER");
        let dir = model_dir();
        let ref_dir = PathBuf::from(
            std::env::var("BF_LAYER_REF_DIR")
                .unwrap_or_else(|_| format!("/tmp/bf_layer{layer_idx}_ref")),
        );
        let tokens: Vec<u32> = serde_json::from_str(
            &std::fs::read_to_string(ref_dir.join("tokens.json")).expect("tokens.json"),
        )
        .expect("parse tokens.json");
        let ref_h_out = read_f32_bin(&ref_dir.join("h_out.f32.bin"));
        let ref_pre_out = read_f32_bin(&ref_dir.join("pre_out.f32.bin"));

        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue().expect("queue");
        let cfg = DeepSeekV41Config::from_model_dir(&dir).expect("config.json");
        let tc = &cfg.text_config;
        let store = SafetensorsStore::open_dir(&dir).expect("open_dir");
        let kernels = DeepSeekKernels::new(&device).expect("kernels");
        let mla = MlaDsaKernels::new(&device).expect("mla");
        let embed = store
            .load_to_metal(&device, "language_model.embed.weight")
            .expect("embed");
        let mut layer = DeepSeekLayerWeights::load_layer(
            &device,
            &store,
            tc,
            layer_idx,
            ExpertLoad::AllResident {
                packed_scales: false,
            },
        )
        .unwrap_or_else(|e| panic!("load layer {layer_idx}: {e:#}"));

        let t = tokens.len();
        let d = tc.hidden_size;
        let hc = tc.hc_mult;
        let mut scratch = LayerScratch::new(&device, tc, t.max(16), 256).expect("scratch");
        let mut shared = SharedLayerState::with_idx_buffer(&device, t.max(16), tc.index_topk.max(1))
            .expect("shared");
        let mut cache = LayerKvCache::new(&device, tc, layer_idx, 256).expect("cache");

        scratch.fill_tokens(&tokens);
        scratch.fill_pre_identity(t);

        let cb0 = queue.new_command_buffer().expect("cb0");
        {
            let mut enc = cb0.new_compute_encoder().expect("enc");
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
        cb0.wait_until_completed().expect("embed wait");

        let engram_rows: Option<Vec<u64>> = if let Some(table_idx) = layer.engram_table_index {
            let tok = BfTokenizer::from_model_dir(&dir).expect("tokenizer");
            let (token_map, _) = build_engram_token_map(&tok).expect("engram_map");
            let mapped_pad = token_map
                .get(cfg.pad_token_id.unwrap_or(2) as usize)
                .copied()
                .unwrap_or(0);
            let hasher = EngramHasher::deepseek_v41().with_pad_id(mapped_pad);
            let mut hist = vec![-1i64; tc.engram_max_ngram_size.saturating_sub(1)];
            let (rows_by_layer, _) = compute_engram_rows_for_chunk(
                &hasher,
                Some(token_map.as_slice()),
                &tokens,
                &mut hist,
                0,
                tc.engram_max_ngram_size.saturating_sub(1),
            );
            Some(rows_by_layer[table_idx].clone())
        } else {
            None
        };

        let cb1 = queue.new_command_buffer().expect("cb1");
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
            .unwrap_or_else(|e| panic!("layer {layer_idx} forward: {e:#}"));
        if !committed {
            cb1.commit();
            cb1.wait_until_completed().expect("layer wait");
        }

        let h_out_actual: Vec<f32> = scratch.h.as_bytes()[..t * hc * d * 2]
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let pre_out_actual: Vec<f32> = scratch.pre.as_bytes()[..t * hc * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let (h_max, h_rms, h_cos) = parity_metrics(&h_out_actual, &ref_h_out);
        let (p_max, p_rms, p_cos) = parity_metrics(&pre_out_actual, &ref_pre_out);
        println!(
            "Layer-{layer_idx} h_out parity: max_abs={h_max:.6e} rms={h_rms:.6e} cos={h_cos:.10}"
        );
        println!(
            "Layer-{layer_idx} pre   parity: max_abs={p_max:.6e} rms={p_rms:.6e} cos={p_cos:.10}"
        );
        assert!(
            h_cos >= 0.999,
            "Layer-{layer_idx} h_out cosine too low: {h_cos} (rms={h_rms}, max={h_max})"
        );
        assert!(
            p_max <= 1e-2,
            "Layer-{layer_idx} pre_out mismatch: max={p_max}, rms={p_rms}"
        );
    }

    #[test]
    #[ignore]
    fn live_layer0_decode_profile() {
        use bf_models::deepseek_v41::{
            DeepSeekKernels, LayerForwardArgs, LayerKvCache, LayerScratch, MlaDsaKernels,
            SharedLayerState,
        };

        let dir = model_dir();
        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue().expect("queue");
        let cfg = DeepSeekV41Config::from_model_dir(&dir).expect("config.json");
        let tc = &cfg.text_config;
        let store = SafetensorsStore::open_dir(&dir).expect("open_dir");
        let kernels = DeepSeekKernels::new(&device).expect("kernels");
        let mla = MlaDsaKernels::new(&device).expect("mla");
        let head = store
            .load_to_metal(&device, "language_model.head.weight")
            .expect("head");
        let mut layer0 = DeepSeekLayerWeights::load_layer(
            &device,
            &store,
            tc,
            0,
            ExpertLoad::AllResident {
                packed_scales: true,
            },
        )
        .expect("layer 0");

        let rset = device.new_residency_set(64).expect("rset");
        rset.add_buffer(&head);
        layer0.register_residency(&rset);
        rset.commit();
        rset.request_residency();
        queue.add_residency_set(&rset);

        let d = tc.hidden_size as u32;
        let q_rank = tc.q_lora_rank as u32;
        let h_heads = tc.num_attention_heads as u32;
        let hd = tc.head_dim as u32;
        let og = tc.o_groups as u32;
        let o_rank = tc.o_lora_rank as u32;
        let inter = tc.moe_intermediate_size as u32;
        let num_experts = tc.n_routed_experts as u32;
        let topk = tc.num_experts_per_tok as u32;
        let eps = tc.rms_norm_eps;
        let vocab = tc.vocab_size as u32;

        let mut scratch = LayerScratch::new(&device, tc, 16, 256).expect("scratch");
        let mut shared = SharedLayerState::new();
        let mut cache = LayerKvCache::new(&device, tc, 0, 256).expect("cache");
        let logits_out = device.new_buffer(vocab as usize * 4).expect("logits");
        scratch.fill_tokens(&[1000]);
        scratch.fill_pre_identity(1);
        scratch.fill_routes(1, topk as usize);

        // Warmup full layer0
        for step in 0..5 {
            cache.offset = step;
            cache.local_len = step.min(128);
            let cb = queue.new_command_buffer().unwrap();
            let committed = layer0
                .forward(
                    LayerForwardArgs {
                        cfg: tc,
                        kernels: &kernels,
                        mla_kernels: &mla,
                        scratch: &mut scratch,
                        shared: &mut shared,
                        cache: &mut cache,
                        device: &device,
                        start_pos: step,
                        t: 1,
                        engram_row_ids: None,
                        capture_out: None,
                        offload: None,
                    },
                    &cb,
                    &queue,
                )
                .unwrap();
            if !committed {
                cb.commit();
                cb.wait_until_completed().unwrap();
            }
        }

        let iters = 20usize;
        fn measure<F: FnMut(&mut bf_metal::ComputeEncoder<'_>)>(
            queue: &bf_metal::CommandQueue,
            iters: usize,
            name: &str,
            mut f: F,
        ) -> f64 {
            let mut gpu_sum = 0.0f64;
            let t0 = Instant::now();
            for _ in 0..iters {
                let cb = queue.new_command_buffer().unwrap();
                {
                    let mut enc = cb.new_compute_encoder().unwrap();
                    f(&mut enc);
                    enc.end();
                }
                cb.commit();
                cb.wait_until_completed().unwrap();
                gpu_sum += cb.gpu_duration_secs();
            }
            let wall_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let gpu_us = gpu_sum * 1e6 / iters as f64;
            println!(
                "{name:26}: gpu={gpu_us:7.1} us | wall={wall_us:7.1} us | x40={:6.2} ms",
                gpu_us * 40.0 / 1000.0
            );
            gpu_us
        }

        let s = &scratch;
        let w = &layer0;
        let mut layer_us = 0.0f64;
        let _ = measure(&queue, iters, "hc_mix_sinkhorn", |enc| {
            kernels.hc_mix_sinkhorn(enc, &s.h, &w.hc_attn.fn_w, &w.hc_attn.scale, &w.hc_attn.base, &s.mix_pre, &s.mix_post, &s.mix_comb, 1, d, tc.hc_eps);
        });
        // Active fast path: HC mix runs twice per layer (attn mix + FFN mix).
        let hc_fast_us = measure(&queue, iters, "hc_mix_sinkhorn_fast", |enc| {
            kernels.hc_mix_sinkhorn_fast(enc, &s.h, &w.hc_attn.fn_w, &w.hc_attn.scale, &w.hc_attn.base, &s.hc_partials, &s.mix_pre, &s.mix_post, &s.mix_comb, 1, d, tc.hc_eps);
        });
        layer_us += 2.0 * hc_fast_us;
        layer_us += measure(&queue, iters, "hc_pre_norm_bf16", |enc| {
            kernels.hc_pre_norm_bf16(enc, &s.h, &s.pre, &w.attn_norm, &s.x, Some(&s.xq), 1, d, true);
        });
        layer_us += measure(&queue, iters, "mxfp8 wq_a (1280x5120)", |enc| {
            kernels.mxfp8_linear_bf16(enc, &s.xq, &w.attn.wq_a_w, &w.attn.wq_a_s, &s.query_lora, 1, q_rank, d);
        });
        layer_us += measure(&queue, iters, "mxfp8 wq_b (32768x1280)", |enc| {
            kernels.mxfp8_linear_bf16(enc, &s.qr_q, &w.attn.wq_b_w, &w.attn.wq_b_s, &s.q_proj, 1, h_heads * hd, q_rank);
        });
        layer_us += measure(&queue, iters, "local_attn_sink (len=128)", |enc| {
            kernels.local_attn_sink_bf16(enc, &s.q_rope, &s.local_work, &w.attn.attn_sink, &s.attn_out, 1, h_heads, hd, 128, 128, 127, 1.0 / (hd as f32).sqrt());
        });
        layer_us += measure(&queue, iters, "wo_a_grouped (8x1024x4096)", |enc| {
            kernels.wo_a_grouped_bf16(enc, &s.attn_out_q, &w.attn.wo_a_w, &s.wo_a_out, 1, og, o_rank, h_heads * hd / og);
        });
        layer_us += measure(&queue, iters, "mxfp8 wo_b (5120x8192)", |enc| {
            kernels.mxfp8_linear_bf16(enc, &s.wo_a_out_q, &w.attn.wo_b_w, &w.attn.wo_b_s, &s.attn_sub, 1, d, og * o_rank);
        });
        let _ = measure(&queue, iters, "gate_sqrtsoftplus_topk", |enc| {
            kernels.gate_sqrtsoftplus_topk(enc, &s.x, &w.gate.weight, &w.gate.bias, &s.gate_idx, &s.gate_w, 1, d, num_experts, topk, tc.routed_scaling_factor);
        });
        layer_us += measure(&queue, iters, "gate_sqrtsoftplus_topk_fast", |enc| {
            kernels.gate_sqrtsoftplus_topk_fast(enc, &s.x, &w.gate.weight, &w.gate.bias, &s.gate_idx, &s.gate_w, &s.gate_scores, 1, d, num_experts, topk, tc.routed_scaling_factor);
        });
        layer_us += measure(&queue, iters, "shared_gate_up (2048x5120)", |enc| {
            kernels.mxfp8_shared_gate_up_swiglu(enc, &s.xq, &w.shared_experts.w1_w, &w.shared_experts.w1_s, &w.shared_experts.w3_w, &w.shared_experts.w3_s, &s.shared_gate_up, 1, inter, d, tc.swiglu_limit);
        });
        layer_us += measure(&queue, iters, "shared_w2 (5120x2048)", |enc| {
            kernels.mxfp8_linear_bf16(enc, &s.shared_gate_up, &w.shared_experts.w2_w, &w.shared_experts.w2_s, &s.shared_out, 1, d, inter);
        });
        if let bf_models::deepseek_v41::LayerExpertStorage::AllResident {
            w1_w, w1_s, w3_w, w3_s, w2_w, w2_s, ..
        } = &w.experts {
            layer_us += measure(&queue, iters, "routed_gate_up_ps3 (R=6)", |enc| {
                kernels.mxfp4_expert_gate_up_swiglu_ps3(enc, &s.xq, w1_w, w1_s, w3_w, w3_s, &s.route_token_idx, &s.gate_idx, &s.gate_w, &s.routed_gate_up, 1, inter, d, num_experts, topk, tc.swiglu_limit);
            });
            layer_us += measure(&queue, iters, "routed_down_ps3 (R=6)", |enc| {
                kernels.mxfp4_expert_down_weighted_ps3(enc, &s.routed_gate_up, w2_w, w2_s, &s.gate_idx, &s.routed_down, d, inter, num_experts, topk);
            });
        }
        layer_us += measure(&queue, iters, "moe_combine_hc_post_bf16", |enc| {
            kernels.moe_combine_hc_post_bf16(enc, &s.routed_down, &s.shared_out, &s.h, &s.mix_post, &s.mix_comb, &s.h, 1, topk, d);
        });
        let head_us = measure(&queue, iters, "head_bf16_fp32 (129k x 5k)", |enc| {
            kernels.head_bf16_fp32(enc, &s.x, &head, &logits_out, 1, vocab, d);
        });
        let total_40_ms = layer_us * 40.0 / 1000.0;
        let tok_ms = total_40_ms + head_us / 1000.0;
        println!(
            "estimated 40-layer active fast-kernel sum: {total_40_ms:.2} ms ({layer_us:.1} us/layer); +head once = {tok_ms:.2} ms/tok (~{:.1} tok/s)",
            1000.0 / tok_ms
        );

        // Compare full Layer 0 + individual hot kernels at T=1, T=2, T=6!
        let logits_t6 = device.new_buffer(6 * vocab as usize * 4).expect("logits_t6");
        for &bt in &[1u32, 2u32, 6u32] {
            println!("--- T={bt} breakdown ---");
            scratch.fill_pre_identity(bt as usize);
            scratch.fill_routes(bt as usize, topk as usize);
            // Seed gate_idx with realistic ~50% duplicate experts across tokens.
            {
                let gdst = bytemuck::cast_slice_mut::<u8, u32>(scratch.gate_idx.as_bytes_mut());
                for tok in 0..bt as usize {
                    for k_i in 0..topk as usize {
                        gdst[tok * topk as usize + k_i] = ((k_i + (tok % 2) * 3) as u32) % num_experts;
                    }
                }
            }
            let s = &scratch;
            let _ = measure(&queue, 10, &format!("T={bt} mxfp8 wq_b"), |enc| {
                kernels.mxfp8_linear_bf16(enc, &s.qr_q, &w.attn.wq_b_w, &w.attn.wq_b_s, &s.q_proj, bt, h_heads * hd, q_rank);
            });
            let _ = measure(&queue, 10, &format!("T={bt} wo_a_grouped"), |enc| {
                kernels.wo_a_grouped_bf16(enc, &s.attn_out_q, &w.attn.wo_a_w, &s.wo_a_out, bt, og, o_rank, h_heads * hd / og);
            });
            let _ = measure(&queue, 10, &format!("T={bt} mxfp8 wo_b"), |enc| {
                kernels.mxfp8_linear_bf16(enc, &s.wo_a_out_q, &w.attn.wo_b_w, &w.attn.wo_b_s, &s.attn_sub, bt, d, og * o_rank);
            });
            let _ = measure(&queue, 10, &format!("T={bt} shared_gate_up"), |enc| {
                kernels.mxfp8_shared_gate_up_swiglu(enc, &s.xq, &w.shared_experts.w1_w, &w.shared_experts.w1_s, &w.shared_experts.w3_w, &w.shared_experts.w3_s, &s.shared_gate_up, bt, inter, d, tc.swiglu_limit);
            });
            let _ = measure(&queue, 10, &format!("T={bt} local_attn (128)"), |enc| {
                kernels.local_attn_sink_bf16(enc, &s.q_rope, &s.local_work, &w.attn.attn_sink, &s.attn_out, bt, h_heads, hd, 128, 128, 127, 1.0 / (hd as f32).sqrt());
            });
            if let bf_models::deepseek_v41::LayerExpertStorage::AllResident {
                w1_w, w1_s, w3_w, w3_s, w2_w, w2_s, ..
            } = &w.experts {
                let r_bt = bt * topk;
                if bt == 1 {
                    let _ = measure(&queue, 10, "T=1 routed_gu_ps3", |enc| {
                        kernels.mxfp4_expert_gate_up_swiglu_ps3(enc, &s.xq, w1_w, w1_s, w3_w, w3_s, &s.route_token_idx, &s.gate_idx, &s.gate_w, &s.routed_gate_up, bt, inter, d, num_experts, r_bt, tc.swiglu_limit);
                    });
                    let _ = measure(&queue, 10, "T=1 routed_dn_ps3", |enc| {
                        kernels.mxfp4_expert_down_weighted_ps3(enc, &s.routed_gate_up, w2_w, w2_s, &s.gate_idx, &s.routed_down, d, inter, num_experts, r_bt);
                    });
                } else {
                    let _ = measure(&queue, 10, &format!("T={bt} grouped_gu_ps3"), |enc| {
                        kernels.group_routes_by_expert(enc, &s.route_token_idx, &s.gate_idx, &s.grp_expert, &s.grp_count, &s.grp_tokens, &s.grp_routes, r_bt);
                        enc.memory_barrier_buffers();
                        kernels.mxfp4_expert_gate_up_swiglu_grouped_ps3(enc, &s.xq, w1_w, w1_s, w3_w, w3_s, &s.grp_expert, &s.grp_count, &s.grp_tokens, &s.grp_routes, &s.gate_w, &s.routed_gate_up, bt, inter, d, num_experts, r_bt, tc.swiglu_limit);
                    });
                    let _ = measure(&queue, 10, &format!("T={bt} grouped_dn_ps3"), |enc| {
                        kernels.mxfp4_expert_down_weighted_grouped_ps3(enc, &s.routed_gate_up, w2_w, w2_s, &s.grp_expert, &s.grp_count, &s.grp_routes, &s.routed_down, d, inter, num_experts, r_bt);
                    });
                }
            }
            let _ = measure(&queue, 10, &format!("T={bt} head_bf16_fp32"), |enc| {
                kernels.head_bf16_fp32(enc, &s.x, &head, &logits_t6, bt, vocab, d);
            });
            // Full resident Layer 0 encode!
            let _ = measure(&queue, 10, &format!("T={bt} FULL LAYER 0"), |enc| {
                cache.offset = 128;
                cache.local_len = 128;
                let mut args = LayerForwardArgs {
                    cfg: tc,
                    kernels: &kernels,
                    mla_kernels: &mla,
                    scratch: &mut scratch,
                    shared: &mut shared,
                    cache: &mut cache,
                    device: &device,
                    start_pos: 128,
                    t: bt as usize,
                    engram_row_ids: None,
                    capture_out: None,
                    offload: None,
                };
                w.encode_resident(enc, &mut args).unwrap();
            });
        }
        let _ = eps;
    }
}
