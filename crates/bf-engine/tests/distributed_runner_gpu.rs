//! Apple Silicon Metal GPU end-to-end integration tests for Wave 47:
//! Distributed 2-rank `DeepSeekV41Runner::load_sharded` (Rank 0) +
//! `run_distributed_worker_loop` (Rank 1) driven through `InferenceEngine`
//! over BOTH `InProcessGroup` and `TcpGroup` (localhost).
//!
//! Verifies for each transport:
//! 1. Multi-step greedy generation (`prefill` + 8 decode steps):
//!    100% IDENTICAL generated token IDs vs 1-rank `DeepSeekV41Runner`.
//! 2. Prefix KV cache save & restore on a second request sharing the prefix:
//!    asserts prefix cache hit (`cached_tokens > 0`) AND 100% IDENTICAL
//!    generated token IDs vs 1-rank (with zero KV transfer across ranks).
//! 3. Concurrent 2-request batch (`ragged batch`) generation:
//!    100% IDENTICAL generated token IDs for both requests vs 1-rank.
//! 4. Clean `Shutdown` when Rank 0 drops: worker thread joins cleanly with `Ok(())`.

#[cfg_attr(not(target_os = "macos"), allow(dead_code, unused_imports))]
mod gpu {
    use std::collections::HashMap;
    use std::net::TcpListener;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use bf_engine::{
        DeepSeekV41Runner, GenerationResult, InferenceEngine, RequestId, SamplingParams,
        SchedulerConfig, SpecConfig, run_distributed_worker_loop,
    };
    use bf_metal::Device;
    use bf_models::deepseek_v41::{DeepSeekV41Model, DistributedContext, ShardConfig};
    use bf_rdma::{ClusterConfig, CollectiveGroup, InProcessGroup, TcpGroup, TransportKind};
    use bf_weights::config::DeepSeekV41Config;
    use half::bf16;

    static NEXT_TMP_ID: AtomicUsize = AtomicUsize::new(0);

    struct TempCheckpoint {
        dir: PathBuf,
    }

    impl TempCheckpoint {
        fn new(tag: &str) -> Self {
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "bf_dist_runner_{tag}_{}_{id}",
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

    /// Build a synthetic 4-layer DeepSeek-V4.1 checkpoint matching the exact
    /// Wave 46/47 parity geometry.
    fn build_synthetic_checkpoint(dir: &Path) -> DeepSeekV41Config {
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
        tc.sliding_window = 16;
        tc.index_head_dim = 64;
        tc.index_n_heads = 4;
        tc.index_topk = 16;
        tc.rms_norm_eps = 1e-6;
        tc.candidate_source_layer_id = 2;
        tc.candidate_topk_blocks = 2048;
        tc.candidate_block_size = 8;
        tc.engram_layer_ids = Vec::new();
        tc.num_nextn_predict_layers = 0;
        tc.dspark_target_layer_ids = vec![1, 3];
        tc.dspark_n_routed_experts = 16;
        tc.dspark_num_experts_per_tok = 3;

        let tc = cfg.text_config.clone();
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

    fn greedy_params(max_tokens: usize) -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            repetition_penalty: 1.0,
            seed: Some(0),
            max_tokens,
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
        }
    }

    struct ScenarioResults {
        single_res: GenerationResult,
        prefix_hit_res: GenerationResult,
        batch_a: Vec<u32>,
        batch_b: Vec<u32>,
    }

    fn run_engine_scenarios(engine: &mut InferenceEngine<DeepSeekV41Runner>) -> ScenarioResults {
        // 1. Multi-step greedy generation: 16-token prefill + 8 decode steps.
        let prompt1: Vec<u32> = (0..16u32).map(|i| (i * 11 + 3) % 256).collect();
        let single_res = engine
            .generate_blocking(prompt1.clone(), greedy_params(8), |_| {})
            .expect("single request greedy generation");
        assert_eq!(single_res.token_ids.len(), 8);

        // 2. Second request sharing the exact 16-token prefix + 4 new suffix tokens.
        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&[77, 99, 150, 212]);
        let prefix_hit_res = engine
            .generate_blocking(prompt2, greedy_params(8), |_| {})
            .expect("prefix-cached greedy generation");
        assert_eq!(prefix_hit_res.token_ids.len(), 8);
        assert!(
            prefix_hit_res.stats.cached_tokens >= prompt1.len() - 1,
            "expected prefix cache hit >= {}, got {}",
            prompt1.len() - 1,
            prefix_hit_res.stats.cached_tokens
        );

        // 3. Concurrent 2-request batch (`ragged batch`) with distinct prompts.
        let prompt_a: Vec<u32> = (0..10u32).map(|i| (i * 7 + 5) % 256).collect();
        let prompt_b: Vec<u32> = (0..14u32).map(|i| (i * 13 + 9) % 256).collect();
        let id_a = engine.submit(prompt_a, greedy_params(8));
        let id_b = engine.submit(prompt_b, greedy_params(8));

        let mut collected: HashMap<RequestId, Vec<u32>> = HashMap::new();
        let mut finished = 0usize;
        while finished < 2 {
            let deltas = engine.step_all().expect("concurrent step_all");
            for d in deltas {
                collected
                    .entry(d.request_id)
                    .or_default()
                    .extend_from_slice(&d.token_ids);
                if d.finished.is_some() {
                    finished += 1;
                }
            }
        }
        let batch_a = collected.remove(&id_a).expect("batch A tokens");
        let batch_b = collected.remove(&id_b).expect("batch B tokens");
        assert_eq!(batch_a.len(), 8);
        assert_eq!(batch_b.len(), 8);

        ScenarioResults {
            single_res,
            prefix_hit_res,
            batch_a,
            batch_b,
        }
    }

    fn run_single_rank_reference(model_dir: &Path) -> ScenarioResults {
        let device = Device::system_default().expect("Apple Silicon Metal device required");
        let mut runner =
            DeepSeekV41Runner::load_sharded(&device, model_dir, None, None)
                .expect("load 1-rank runner");
        runner.set_prefix_cache_budget_bytes(64 * 1024 * 1024).unwrap();
        let mut engine = InferenceEngine::with_config(
            runner,
            None,
            SchedulerConfig {
                max_concurrent_requests: 4,
                ..SchedulerConfig::default()
            },
            SpecConfig {
                enabled: false,
                ..SpecConfig::default()
            },
        );
        run_engine_scenarios(&mut engine)
    }

    fn run_distributed_2rank(
        model_dir: &Path,
        cfg: &DeepSeekV41Config,
        g0: Arc<dyn CollectiveGroup>,
        g1: Arc<dyn CollectiveGroup>,
    ) -> ScenarioResults {
        let tc = &cfg.text_config;
        let shard0 =
            ShardConfig::new(0, 2, tc.num_hidden_layers, tc.n_routed_experts).unwrap();
        let shard1 =
            ShardConfig::new(1, 2, tc.num_hidden_layers, tc.n_routed_experts).unwrap();
        let dist0 = DistributedContext::new(shard0, g0).unwrap();
        let dist1 = DistributedContext::new(shard1, g1).unwrap();

        let worker_dir = model_dir.to_path_buf();
        let worker_handle = std::thread::spawn(move || {
            let device = Device::system_default().expect("Metal device on worker");
            let model = DeepSeekV41Model::load_sharded(
                &device,
                &worker_dir,
                None,
                Some(dist1.clone()),
            )
            .expect("load rank 1 worker model");
            run_distributed_worker_loop(model, dist1, 256, 64 * 1024 * 1024)
        });

        let results = {
            let device = Device::system_default().expect("Metal device on coordinator");
            let mut runner = DeepSeekV41Runner::load_sharded(
                &device,
                model_dir,
                None,
                Some(dist0),
            )
            .expect("load rank 0 coordinator runner");
            runner.set_prefix_cache_budget_bytes(64 * 1024 * 1024).unwrap();
            runner.warmup_compute().expect("distributed warmup_compute");
            let mut engine = InferenceEngine::with_config(
                runner,
                None,
                SchedulerConfig {
                    max_concurrent_requests: 4,
                    ..SchedulerConfig::default()
                },
                SpecConfig {
                    enabled: false,
                    ..SpecConfig::default()
                },
            );
            run_engine_scenarios(&mut engine)
            // Dropping `engine` drops `DeepSeekV41Runner`, which broadcasts `StepCommand::Shutdown`!
        };

        let worker_res = worker_handle.join().expect("worker thread panicked");
        worker_res.expect("worker loop should exit cleanly with Ok(()) on Shutdown");
        results
    }

    fn assert_scenarios_identical(
        label: &str,
        reference: &ScenarioResults,
        distributed: &ScenarioResults,
    ) {
        assert_eq!(
            distributed.single_res.token_ids, reference.single_res.token_ids,
            "{label}: single-request greedy tokens mismatch"
        );
        assert_eq!(
            distributed.prefix_hit_res.token_ids, reference.prefix_hit_res.token_ids,
            "{label}: prefix-cached greedy tokens mismatch"
        );
        assert_eq!(
            distributed.prefix_hit_res.stats.cached_tokens,
            reference.prefix_hit_res.stats.cached_tokens,
            "{label}: prefix-cached token count mismatch"
        );
        assert_eq!(
            distributed.batch_a, reference.batch_a,
            "{label}: ragged batch request A tokens mismatch"
        );
        assert_eq!(
            distributed.batch_b, reference.batch_b,
            "{label}: ragged batch request B tokens mismatch"
        );
    }

    #[cfg(target_os = "macos")]
    static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(target_os = "macos")]
    #[test]
    fn distributed_runner_2rank_inproc_matches_1rank_gpu() {
        let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ckpt = TempCheckpoint::new("inproc");
        let cfg = build_synthetic_checkpoint(ckpt.path());
        let reference = run_single_rank_reference(ckpt.path());

        let (g0, g1) = InProcessGroup::pair();
        let distributed =
            run_distributed_2rank(ckpt.path(), &cfg, Arc::new(g0), Arc::new(g1));
        assert_scenarios_identical("inproc", &reference, &distributed);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn distributed_runner_2rank_tcp_matches_1rank_gpu() {
        let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ckpt = TempCheckpoint::new("tcp");
        let cfg = build_synthetic_checkpoint(ckpt.path());
        let reference = run_single_rank_reference(ckpt.path());

        // Pick an ephemeral free localhost port.
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
            listener.local_addr().unwrap().port()
        };
        let addr = format!("127.0.0.1:{port}");
        let cfg0 = ClusterConfig {
            rank: 0,
            world_size: 2,
            coordinator_addr: addr.clone(),
            rdma_devices: Vec::new(),
            transport: TransportKind::Tcp,
            connect_timeout_secs: 15,
        };
        let cfg1 = ClusterConfig {
            rank: 1,
            world_size: 2,
            coordinator_addr: addr,
            rdma_devices: Vec::new(),
            transport: TransportKind::Tcp,
            connect_timeout_secs: 15,
        };

        let init1 = std::thread::spawn(move || TcpGroup::init(&cfg1).expect("tcp rank 1"));
        let g0 = TcpGroup::init(&cfg0).expect("tcp rank 0");
        let g1 = init1.join().expect("tcp rank 1 join");

        let distributed =
            run_distributed_2rank(ckpt.path(), &cfg, Arc::new(g0), Arc::new(g1));
        assert_scenarios_identical("tcp", &reference, &distributed);
    }
}
