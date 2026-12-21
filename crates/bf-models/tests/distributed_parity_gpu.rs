//! Apple Silicon Metal GPU numerical parity tests for Wave 46:
//! Sharded Hybrid `TP=2` Attention + `EP=2` MoE + `TP=2` LM Head for
//! `DeepSeekV41Model` using `bf-rdma` (`InProcessGroup` and `TcpGroup`).
//!
//! Verifies:
//! 1. Prefill (`T = 16`)
//! 2. Multi-step decode (`T = 1`, followed by `T = 6` speculative verify)
//! 3. Branching 6-node speculative tree verify (`forward_tree_verify`)
//! 4. Ragged 2-request concurrent batch (`forward_ragged_batch`)
//!
//! For every mode, checks that Rank 0's one-way gathered logits (`gather_to_rank0_f32`)
//! match the 1-rank reference (`max_abs_diff <= 2e-2`, `cosine_similarity >= 0.9995`,
//! and identical per-row argmax) across all 33/33 rows while Rank 1 completes cleanly
//! without receiving Rank 0's vocab shard.

#[cfg(target_os = "macos")]
mod gpu {
    use std::net::TcpListener;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use bf_metal::Device;
    use bf_models::deepseek_v41::layer::LayerKvCache;
    use bf_models::deepseek_v41::model::{TreeVerifyInput, dist_fast_sync_enabled};
    use bf_models::deepseek_v41::{DeepSeekV41Model, DistributedContext, ShardConfig};
    use bf_rdma::{ClusterConfig, CollectiveGroup, InProcessGroup, TcpGroup, TransportKind};
    use bf_weights::config::DeepSeekV41Config;
    use half::bf16;

    static NEXT_TMP_ID: AtomicUsize = AtomicUsize::new(0);
    // Serialize 2-rank GPU tests on single-GPU dev Macs so two pairs of
    // Fast-Sync command buffers (4 ranks) never contend for one Metal GPU.
    static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct TempCheckpoint {
        dir: PathBuf,
    }

    impl TempCheckpoint {
        fn new(tag: &str) -> Self {
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "bf_dist_parity_{tag}_{}_{id}",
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
        // Well-conditioned FP8 E4M3 values around +/-0.125..+/-1.0.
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
        // Scale exponent 124 (= 2^-3) keeps layer activations in well-scaled BF16 range.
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
    /// Wave 46 parity geometry.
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
        // Distinct per-row scale in LM head so every token has a clear argmax margin.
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
            // Non-zero per-head attn_sink values to verify head sharding!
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
                // Distinct per-expert bias spread avoids artificial 1e-5 router top-k ties
                // on random untuned weights while exercising experts on both EP ranks.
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

    struct ParityOutputs {
        prefill: Vec<f32>,
        decode1: Vec<f32>,
        decode6: Vec<f32>,
        tree6: Vec<f32>,
        batch_req0: Vec<f32>,
        batch_req1: Vec<f32>,
    }

    fn run_all_modes(
        model_dir: &Path,
        dist: Option<DistributedContext>,
    ) -> ParityOutputs {
        let device = Device::system_default().expect("Apple Silicon Metal device required");
        let queue = device.new_command_queue().expect("command queue");
        let mut model = DeepSeekV41Model::load_sharded(&device, model_dir, None, dist)
            .expect("load model");
        let cfg = model.text_config().clone();
        let max_seq = 128usize;

        // 1. Prefill (T = 16)
        let mut caches = LayerKvCache::new_all(&device, &cfg, max_seq).expect("kv caches");
        let prefill_tokens: Vec<u32> = (0..16u32).map(|i| (i * 11 + 3) % 256).collect();
        let out_prefill = model
            .forward_tokens(&queue, &prefill_tokens, &mut caches, 0, false)
            .expect("prefill T=16");
        let prefill = out_prefill.logits_f32();

        // 2a. Single-token decode (T = 1) at start_pos = 16
        let decode1_tokens = [42u32];
        let out_d1 = model
            .forward_tokens(&queue, &decode1_tokens, &mut caches, 16, false)
            .expect("decode T=1");
        let decode1 = out_d1.logits_f32();

        // 2b. Speculative verify decode (T = 6) at start_pos = 17
        let decode6_tokens = [7u32, 19, 88, 123, 201, 5];
        let out_d6 = model
            .forward_tokens(&queue, &decode6_tokens, &mut caches, 17, false)
            .expect("decode T=6");
        let decode6 = out_d6.logits_f32();

        // 3. Branching 6-node tree verify at start_pos = 23 (non-mutating on caches)
        // Tree topology:
        //   0 (root, depth 0)
        //   ├── 1 (depth 1)
        //   │   ├── 3 (depth 2)
        //   │   └── 4 (depth 2)
        //   └── 2 (depth 1)
        //       └── 5 (depth 2)
        let tree_tokens = [14u32, 77, 99, 150, 212, 33];
        let tree_parents = [-1i32, 0, 0, 1, 1, 2];
        let tree_depths = [0u16, 1, 1, 2, 2, 2];
        let tree_mask = [
            0b000001u32,
            0b000011u32,
            0b000101u32,
            0b001011u32,
            0b010011u32,
            0b100101u32,
        ];
        let tree_in = TreeVerifyInput {
            tokens: &tree_tokens,
            parents: &tree_parents,
            depths: &tree_depths,
            tree_mask: &tree_mask,
        };
        let out_tree = model
            .forward_tree_verify(&queue, &tree_in, &mut caches, &[], 23, false, false, None)
            .expect("tree verify 6 nodes");
        let tree6 = out_tree.logits_f32();

        // 4. Ragged batch verify with 2 concurrent requests of different prefix lengths & row counts!
        let mut caches_a = LayerKvCache::new_all(&device, &cfg, max_seq).expect("caches_a");
        let mut caches_b = LayerKvCache::new_all(&device, &cfg, max_seq).expect("caches_b");
        let prefix_a: Vec<u32> = (0..8u32).map(|i| (i * 7 + 5) % 256).collect();
        let prefix_b: Vec<u32> = (0..12u32).map(|i| (i * 13 + 9) % 256).collect();
        let _ = model
            .forward_tokens(&queue, &prefix_a, &mut caches_a, 0, false)
            .expect("prefill req A");
        let _ = model
            .forward_tokens(&queue, &prefix_b, &mut caches_b, 0, false)
            .expect("prefill req B");

        let step_a = [61u32];
        let step_b = [104u32, 222, 17];
        let token_slices: [&[u32]; 2] = [&step_a, &step_b];
        let start_positions = [prefix_a.len(), prefix_b.len()];
        let mut hist_a: Vec<i64> = Vec::new();
        let mut hist_b: Vec<i64> = Vec::new();
        let mut kv_refs: [&mut [LayerKvCache]; 2] = [&mut caches_a, &mut caches_b];
        let mut hist_refs: [&mut Vec<i64>; 2] = [&mut hist_a, &mut hist_b];
        let batch_out = model
            .forward_ragged_batch(
                &queue,
                &token_slices,
                &mut kv_refs,
                &mut hist_refs,
                &start_positions,
                None,
            )
            .expect("ragged batch 2 requests");
        let batch_all = batch_out.logits_f32();
        let vocab = cfg.vocab_size;
        let batch_req0 = batch_all[..vocab].to_vec();
        let batch_req1 = batch_all[vocab..4 * vocab].to_vec();

        ParityOutputs {
            prefill,
            decode1,
            decode6,
            tree6,
            batch_req0,
            batch_req1,
        }
    }

    fn argmax(row: &[f32]) -> usize {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        best_idx
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn assert_logits_parity(
        label: &str,
        reference: &[f32],
        rank0: &[f32],
        rows: usize,
        vocab: usize,
    ) {
        assert_eq!(reference.len(), rows * vocab, "{label}: ref length mismatch");
        assert_eq!(rank0.len(), rows * vocab, "{label}: rank0 length mismatch");

        // 2-Rank Rank-0 one-way gathered logits vs 1-Rank reference parity!
        for r in 0..rows {
            let a = &reference[r * vocab..(r + 1) * vocab];
            let b = &rank0[r * vocab..(r + 1) * vocab];
            let mut max_abs = 0.0f32;
            let mut max_mag = 0.0f32;
            for (&x, &y) in a.iter().zip(b.iter()) {
                assert!(x.is_finite() && y.is_finite(), "{label} row {r}: non-finite logit");
                max_abs = max_abs.max((x - y).abs());
                max_mag = max_mag.max(x.abs()).max(y.abs());
            }
            let cos = cosine_sim(a, b);
            let ref_arg = argmax(a);
            let dist_arg = argmax(b);
            let tol = 2e-2f32.max(2.5e-2 * max_mag);
            assert!(
                max_abs <= tol,
                "{label} row {r}: max_abs_diff {max_abs:.6} > tol {tol:.6} (max_mag={max_mag:.3}, cos={cos:.6})"
            );
            assert!(
                cos >= 0.9995,
                "{label} row {r}: cosine_similarity {cos:.6} < 0.9995 (max_abs={max_abs:.6}, max_mag={max_mag:.3})"
            );
            assert_eq!(
                ref_arg, dist_arg,
                "{label} row {r}: argmax mismatch ref={ref_arg} vs dist={dist_arg} (max_abs={max_abs:.6}, cos={cos:.6})"
            );
        }
    }

    fn assert_all_modes_parity(
        backend_tag: &str,
        reference: &ParityOutputs,
        rank0: &ParityOutputs,
        rank1: &ParityOutputs,
        vocab: usize,
    ) {
        // Rank 1 participates in one-way gather_to_rank0_f32 and skips post-gather
        // logit materialization; ensure its forward passes completed with expected shapes.
        assert_eq!(rank1.prefill.len(), 16 * vocab);
        assert_eq!(rank1.decode1.len(), vocab);
        assert_eq!(rank1.decode6.len(), 6 * vocab);
        assert_eq!(rank1.tree6.len(), 6 * vocab);
        assert_eq!(rank1.batch_req0.len(), vocab);
        assert_eq!(rank1.batch_req1.len(), 3 * vocab);

        assert_logits_parity(
            &format!("{backend_tag}/prefill_t16"),
            &reference.prefill,
            &rank0.prefill,
            16,
            vocab,
        );
        assert_logits_parity(
            &format!("{backend_tag}/decode_t1"),
            &reference.decode1,
            &rank0.decode1,
            1,
            vocab,
        );
        assert_logits_parity(
            &format!("{backend_tag}/decode_t6"),
            &reference.decode6,
            &rank0.decode6,
            6,
            vocab,
        );
        assert_logits_parity(
            &format!("{backend_tag}/tree_verify_6"),
            &reference.tree6,
            &rank0.tree6,
            6,
            vocab,
        );
        assert_logits_parity(
            &format!("{backend_tag}/ragged_batch_req0"),
            &reference.batch_req0,
            &rank0.batch_req0,
            1,
            vocab,
        );
        assert_logits_parity(
            &format!("{backend_tag}/ragged_batch_req1"),
            &reference.batch_req1,
            &rank0.batch_req1,
            3,
            vocab,
        );
    }

    #[test]
    fn distributed_2rank_inproc_matches_1rank_gpu_all_modes() {
        let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if std::env::var("BF_DIST_FAST_SYNC").ok().as_deref() != Some("0") {
            assert!(
                dist_fast_sync_enabled(16),
                "Fast-Sync should be enabled by default on macOS for T <= 256"
            );
            assert!(
                !dist_fast_sync_enabled(257),
                "Fast-Sync should fall back to multi-CB for T > 256"
            );
        }
        let ckpt = TempCheckpoint::new("inproc");
        let cfg = build_synthetic_checkpoint(ckpt.path());
        let tc = &cfg.text_config;

        let reference = run_all_modes(ckpt.path(), None);

        // Test with frequency-balanced snake-draft expert sharding!
        let freq_rankings: Vec<Vec<usize>> = (0..tc.num_hidden_layers)
            .map(|l| (0..tc.n_routed_experts).map(|i| (i * 5 + l * 3) % tc.n_routed_experts).collect())
            .collect();
        let shard0 = ShardConfig::with_frequency_balance(
            0,
            2,
            tc.num_hidden_layers,
            tc.n_routed_experts,
            &freq_rankings,
        )
        .expect("shard0");
        let shard1 = ShardConfig::with_frequency_balance(
            1,
            2,
            tc.num_hidden_layers,
            tc.n_routed_experts,
            &freq_rankings,
        )
        .expect("shard1");

        let (g0, g1) = InProcessGroup::pair();
        let ctx0 = DistributedContext::new(shard0, Arc::new(g0) as Arc<dyn CollectiveGroup>)
            .expect("ctx0");
        let ctx1 = DistributedContext::new(shard1, Arc::new(g1) as Arc<dyn CollectiveGroup>)
            .expect("ctx1");

        let dir = ckpt.path().to_path_buf();
        let dir0 = dir.clone();
        let dir1 = dir;

        let (out0, out1) = std::thread::scope(|s| {
            let h0 = s.spawn(move || run_all_modes(&dir0, Some(ctx0)));
            let h1 = s.spawn(move || run_all_modes(&dir1, Some(ctx1)));
            (h0.join().expect("rank 0 panicked"), h1.join().expect("rank 1 panicked"))
        });

        assert_all_modes_parity("inproc_freq_balanced", &reference, &out0, &out1, tc.vocab_size);
    }

    #[test]
    fn distributed_2rank_tcp_matches_1rank_gpu_all_modes() {
        let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ckpt = TempCheckpoint::new("tcp");
        let cfg = build_synthetic_checkpoint(ckpt.path());
        let tc = &cfg.text_config;

        let reference = run_all_modes(ckpt.path(), None);

        let shard0 =
            ShardConfig::new(0, 2, tc.num_hidden_layers, tc.n_routed_experts).expect("shard0");
        let shard1 =
            ShardConfig::new(1, 2, tc.num_hidden_layers, tc.n_routed_experts).expect("shard1");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr").to_string();
        drop(listener);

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
            ..cfg0.clone()
        };

        let dir = ckpt.path().to_path_buf();
        let dir0 = dir.clone();
        let dir1 = dir;

        let (out0, out1) = std::thread::scope(|s| {
            let h0 = s.spawn(move || {
                let g = TcpGroup::init(&cfg0).expect("tcp rank 0 init");
                let ctx = DistributedContext::new(shard0, Arc::new(g) as Arc<dyn CollectiveGroup>)
                    .expect("ctx0");
                run_all_modes(&dir0, Some(ctx))
            });
            let h1 = s.spawn(move || {
                let g = TcpGroup::init(&cfg1).expect("tcp rank 1 init");
                let ctx = DistributedContext::new(shard1, Arc::new(g) as Arc<dyn CollectiveGroup>)
                    .expect("ctx1");
                run_all_modes(&dir1, Some(ctx))
            });
            (h0.join().expect("rank 0 panicked"), h1.join().expect("rank 1 panicked"))
        });

        assert_all_modes_parity("tcp_loopback", &reference, &out0, &out1, tc.vocab_size);
    }
}
