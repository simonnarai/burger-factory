//! Pure-Rust end-to-end integration tests for `bf-engine` using a
//! deterministic mock backend (no GPU required).

use std::collections::{BTreeMap, HashMap};

use bf_engine::{
    EngineError, FinishReason, GenerationDelta, GenerationStats, InferenceEngine, ModelBackend,
    RequestId, SamplingParams, SchedulerConfig, SpecConfig, SpecStats,
};
use bf_tokenizer::BfTokenizer;

// ---------------------------------------------------------------------------
// Deterministic mock target model
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum MockMode {
    /// Hash-based deterministic autoregressive target over `vocab` tokens.
    Hash { vocab: u32 },
    /// Fixed absolute-position sequence (`sequence[prefix.len()]`), falling
    /// back to `eos` once exhausted.
    Fixed { sequence: Vec<u32>, eos: u32 },
    /// Periodic cycle target: `cycle[prefix.len() % cycle.len()]`.
    Periodic { cycle: Vec<u32> },
}

fn mock_next(mode: &MockMode, prefix: &[u32]) -> u32 {
    match mode {
        MockMode::Hash { vocab } => {
            let mut h = 0x9E37_79B9_7F4A_7C15u64;
            for (i, &t) in prefix.iter().enumerate() {
                h ^= (t as u64)
                    .wrapping_add(i as u64 * 17)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h = h.rotate_left(13).wrapping_mul(0x94D0_49BB_1331_11EB);
            }
            (h % (*vocab).max(1) as u64) as u32
        }
        MockMode::Fixed { sequence, eos } => sequence.get(prefix.len()).copied().unwrap_or(*eos),
        MockMode::Periodic { cycle } => {
            if cycle.is_empty() {
                0
            } else {
                cycle[prefix.len() % cycle.len()]
            }
        }
    }
}

struct MockBackend {
    mode: MockMode,
    vocab: usize,
    dspark: bool,
    dspark_error_at: Option<usize>,
    states: HashMap<RequestId, Vec<u32>>,
    create_calls: Vec<RequestId>,
    drop_calls: Vec<RequestId>,
    rollback_calls: Vec<(RequestId, usize)>,
}

impl MockBackend {
    fn new(mode: MockMode, vocab: usize) -> Self {
        Self {
            mode,
            vocab,
            dspark: false,
            dspark_error_at: None,
            states: HashMap::new(),
            create_calls: Vec::new(),
            drop_calls: Vec::new(),
            rollback_calls: Vec::new(),
        }
    }

    fn with_dspark(mut self, error_at: Option<usize>) -> Self {
        self.dspark = true;
        self.dspark_error_at = error_at;
        self
    }

}

impl ModelBackend for MockBackend {
    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn create_kv_cache(&mut self, request_id: RequestId, _max_seq_len: usize) -> Result<(), EngineError> {
        self.states.insert(request_id, Vec::new());
        self.create_calls.push(request_id);
        Ok(())
    }

    fn drop_kv_cache(&mut self, request_id: RequestId) {
        self.states.remove(&request_id);
        self.drop_calls.push(request_id);
    }

    fn rollback_kv_cache(&mut self, request_id: RequestId, new_len: usize) -> Result<(), EngineError> {
        let Some(state) = self.states.get_mut(&request_id) else {
            return Err(EngineError::RequestNotFound(request_id));
        };
        if new_len < state.len() {
            state.truncate(new_len);
        }
        self.rollback_calls.push((request_id, new_len));
        Ok(())
    }

    fn forward_logits(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        _capture_dspark: bool,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let MockBackend {
            mode,
            vocab,
            states,
            ..
        } = self;
        let Some(state) = states.get_mut(&request_id) else {
            return Err(EngineError::RequestNotFound(request_id));
        };
        if start_pos == 0 {
            state.clear();
        } else if state.len() > start_pos {
            state.truncate(start_pos);
        } else if state.len() < start_pos {
            return Err(EngineError::Generation(format!(
                "start_pos {start_pos} exceeds cached length {}",
                state.len()
            )));
        }
        let mut rows = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            state.push(tok);
            let prefix = state.clone();
            let next = mock_next(mode, &prefix) as usize;
            let mut row = vec![-4.0f32; (*vocab).max(1)];
            if next < row.len() {
                row[next] = 4.0;
            }
            rows.push(row);
        }
        Ok(rows)
    }

    fn propose_dspark(
        &mut self,
        request_id: RequestId,
        anchor: u32,
        max_draft: usize,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>, EngineError> {
        if !self.dspark {
            return Ok(None);
        }
        let Some(state) = self.states.get(&request_id) else {
            return Ok(None);
        };
        let mut history = state.clone();
        history.push(anchor);
        let mut tokens = Vec::with_capacity(max_draft);
        let mut probs = Vec::with_capacity(max_draft);
        let mut confidences = Vec::with_capacity(max_draft);
        for pos in 0..max_draft {
            let mut tok = mock_next(&self.mode, &history);
            if self.dspark_error_at == Some(pos) {
                tok = (tok + 1) % self.vocab.max(1) as u32;
            }
            let mut row = vec![0.0f32; self.vocab.max(1)];
            if (tok as usize) < row.len() {
                row[tok as usize] = 1.0;
            }
            tokens.push(tok);
            probs.push(row);
            confidences.push(0.95);
            history.push(tok);
        }
        Ok(Some((tokens, probs, confidences)))
    }
}

fn expected_hash_sequence(prompt: &[u32], vocab: u32, steps: usize) -> Vec<u32> {
    let mut history = prompt.to_vec();
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        let tok = mock_next(&MockMode::Hash { vocab }, &history);
        history.push(tok);
        out.push(tok);
    }
    out
}

// ---------------------------------------------------------------------------
// Synthetic byte-level tokenizer for stop-sequence / text tests
// ---------------------------------------------------------------------------

fn byte_to_bytelevel_char(b: u8) -> char {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&x| x as u32).collect();
    let mut n = 0u32;
    for byte in 0u8..=255u8 {
        if !bs.contains(&byte) {
            bs.push(byte);
            cs.push(256 + n);
            n += 1;
        }
    }
    let idx = bs.iter().position(|&x| x == b).unwrap();
    char::from_u32(cs[idx]).unwrap()
}

fn build_tokenizer() -> BfTokenizer {
    let specials = [bf_tokenizer::BOS_TOKEN, bf_tokenizer::EOS_TOKEN, "pad"];
    let mut vocab: BTreeMap<String, u32> = BTreeMap::new();
    let mut next_id = 0u32;
    let mut added_tokens = Vec::new();
    for &tok in &specials {
        let id = next_id;
        next_id += 1;
        vocab.insert(tok.to_string(), id);
        added_tokens.push(serde_json::json!({
            "id": id,
            "content": tok,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    for b in 0u8..=255u8 {
        let s = byte_to_bytelevel_char(b).to_string();
        if !vocab.contains_key(&s) {
            vocab.insert(s, next_id);
            next_id += 1;
        }
    }
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    });
    let bytes = serde_json::to_vec(&json).unwrap();
    BfTokenizer::from_json_bytes(&bytes).unwrap()
}

#[test]
fn generate_blocking_stops_on_stop_token() {
    let tok = build_tokenizer();
    let prompt = tok.encode("x", false).unwrap();
    let mut generated = tok.encode("hello", false).unwrap();
    let eos = tok.eos_token_id();
    generated.push(eos);
    generated.extend_from_slice(&tok.encode("never", false).unwrap());
    let mut sequence = vec![0u32; prompt.len()];
    sequence.extend_from_slice(&generated);

    let backend = MockBackend::new(
        MockMode::Fixed {
            sequence,
            eos,
        },
        tok.vocab_size(),
    );
    let mut engine = InferenceEngine::with_config(
        backend,
        Some(tok.clone()),
        SchedulerConfig::default(),
        SpecConfig {
            enabled: false,
            ..SpecConfig::default()
        },
    );
    let params = SamplingParams {
        max_tokens: 32,
        stop_token_ids: vec![eos],
        ..SamplingParams::default()
    };
    let mut deltas: Vec<GenerationDelta> = Vec::new();
    let result = engine
        .generate_blocking(&prompt, params, |delta| deltas.push(delta))
        .unwrap();

    assert_eq!(result.finish_reason, FinishReason::Stop);
    assert_eq!(result.text, "hello");
    assert_eq!(result.token_ids.last().copied(), Some(eos));
    assert_eq!(result.stats.completion_tokens, 6);
    assert!(result.stats.prompt_tokens == 1);
    let streamed: String = deltas.iter().map(|d| d.text.as_str()).collect();
    assert_eq!(streamed, "hello");
    let final_delta = deltas.last().unwrap();
    assert_eq!(final_delta.finished, Some(FinishReason::Stop));
    assert!(final_delta.stats.is_some());
    assert_eq!(engine.backend().drop_calls.len(), 1);
    assert_eq!(engine.backend().create_calls.len(), 1);
}

#[test]
fn generate_blocking_stops_on_stop_sequence_with_holdback() {
    let tok = build_tokenizer();
    let prompt = tok.encode("x", false).unwrap();
    let generated = tok.encode("helloSTOPworld", false).unwrap();
    let mut sequence = vec![0u32; prompt.len()];
    sequence.extend_from_slice(&generated);
    let eos = tok.eos_token_id();
    let backend = MockBackend::new(
        MockMode::Fixed {
            sequence,
            eos,
        },
        tok.vocab_size(),
    );
    let mut engine = InferenceEngine::with_config(
        backend,
        Some(tok.clone()),
        SchedulerConfig::default(),
        SpecConfig {
            enabled: false,
            ..SpecConfig::default()
        },
    );
    let params = SamplingParams {
        max_tokens: 32,
        stop_sequences: vec!["STOP".to_string()],
        ..SamplingParams::default()
    };
    let mut deltas: Vec<GenerationDelta> = Vec::new();
    let result = engine
        .generate_blocking(&prompt, params, |delta| deltas.push(delta))
        .unwrap();

    assert_eq!(result.finish_reason, FinishReason::Stop);
    assert_eq!(result.text, "hello");
    // The stop sequence token bytes were generated but excluded from text.
    assert_eq!(result.token_ids.len(), 9);
    let streamed: String = deltas.iter().map(|d| d.text.as_str()).collect();
    assert_eq!(streamed, "hello");
    assert!(deltas.iter().all(|d| !d.text.contains("STOP")));
}

#[test]
fn generate_blocking_respects_max_tokens_length() {
    let tok = build_tokenizer();
    let prompt = tok.encode("x", false).unwrap();
    let generated = tok.encode("abcdefghij", false).unwrap();
    let mut sequence = vec![0u32; prompt.len()];
    sequence.extend_from_slice(&generated);
    let eos = tok.eos_token_id();
    let backend = MockBackend::new(
        MockMode::Fixed {
            sequence,
            eos,
        },
        tok.vocab_size(),
    );
    let mut engine = InferenceEngine::with_config(
        backend,
        Some(tok.clone()),
        SchedulerConfig::default(),
        SpecConfig {
            enabled: false,
            ..SpecConfig::default()
        },
    );
    let params = SamplingParams {
        max_tokens: 5,
        ..SamplingParams::default()
    };
    let result = engine
        .generate_blocking(&prompt, params, |_| {})
        .unwrap();
    assert_eq!(result.finish_reason, FinishReason::Length);
    assert_eq!(result.token_ids.len(), 5);
    assert_eq!(result.text, "abcde");
    assert_eq!(result.stats.completion_tokens, 5);
}

#[test]
fn speculative_dspark_matches_nonspec_greedy_and_rolls_back() {
    let prompt = vec![3u32, 1, 4, 1, 5, 9, 2, 6];
    let vocab = 32usize;
    let expected = expected_hash_sequence(&prompt, vocab as u32, 36);

    // Non-speculative reference.
    let mut nonspec_engine = InferenceEngine::with_config(
        MockBackend::new(MockMode::Hash { vocab: vocab as u32 }, vocab),
        None,
        SchedulerConfig::default(),
        SpecConfig {
            enabled: false,
            ..SpecConfig::default()
        },
    );
    let nonspec = nonspec_engine
        .generate_blocking(
            &prompt,
            SamplingParams {
                max_tokens: 36,
                ..SamplingParams::default()
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(nonspec.token_ids, expected);
    assert_eq!(nonspec.finish_reason, FinishReason::Length);

    // Speculative DSpark with an injected rejection at draft position 2.
    let backend = MockBackend::new(MockMode::Hash { vocab: vocab as u32 }, vocab)
        .with_dspark(Some(2));
    let mut spec_engine = InferenceEngine::with_config(
        backend,
        None,
        SchedulerConfig {
            max_batch_rows: 16,
            ..SchedulerConfig::default()
        },
        SpecConfig {
            enabled: true,
            max_draft_tokens: 4,
            use_context_copy: true,
            use_tree_verify: false,
            confidence_threshold: 0.0,
        },
    );
    let spec = spec_engine
        .generate_blocking(
            &prompt,
            SamplingParams {
                max_tokens: 36,
                ..SamplingParams::default()
            },
            |_| {},
        )
        .unwrap();

    assert_eq!(spec.token_ids, expected);
    assert_eq!(spec.finish_reason, FinishReason::Length);
    assert!(!spec_engine.backend().rollback_calls.is_empty());
    let (_, rollback_len) = *spec_engine.backend().rollback_calls.last().unwrap();
    assert!(rollback_len > 0);
    assert!(spec.stats.spec_stats.total_rounds > 0);
    assert!(spec.stats.spec_stats.total_drafted > 0);
    assert!(spec.stats.spec_stats.total_accepted > 0);
    assert!(spec.stats.spec_stats.total_drafted > spec.stats.spec_stats.total_accepted);
    assert!(spec.stats.spec_stats.dspark_hits > 0);
    assert!(spec.stats.spec_stats.mean_accepted_per_round() > 0.0);
}

#[test]
fn speculative_context_copy_matches_expected_periodic_output() {
    let cycle: Vec<u32> = vec![2, 5, 7, 11, 13, 3, 9, 4];
    let prompt: Vec<u32> = (0..16).map(|i| cycle[i % cycle.len()]).collect();
    let mut expected = Vec::new();
    for i in 0..30 {
        expected.push(cycle[(16 + i) % cycle.len()]);
    }
    let backend = MockBackend::new(
        MockMode::Periodic {
            cycle: cycle.clone(),
        },
        16,
    );
    let mut engine = InferenceEngine::with_config(
        backend,
        None,
        SchedulerConfig {
            max_batch_rows: 16,
            ..SchedulerConfig::default()
        },
        SpecConfig {
            enabled: true,
            max_draft_tokens: 4,
            use_context_copy: true,
            use_tree_verify: true,
            confidence_threshold: 0.0,
        },
    );
    let result = engine
        .generate_blocking(
            &prompt,
            SamplingParams {
                max_tokens: 30,
                ..SamplingParams::default()
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(result.token_ids, expected);
    assert_eq!(result.finish_reason, FinishReason::Length);
    assert!(result.stats.spec_stats.context_copy_hits > 0);
    assert!(result.stats.spec_stats.mean_accepted_per_round() >= 3.0);
}

#[test]
fn step_all_runs_multiple_requests_concurrently() {
    let vocab = 32u32;
    let prompts = vec![
        vec![1u32, 2, 3],
        vec![4u32, 5, 6],
        vec![7u32, 8, 9],
    ];
    let backend = MockBackend::new(MockMode::Hash { vocab }, vocab as usize);
    let mut engine = InferenceEngine::with_config(
        backend,
        None,
        SchedulerConfig {
            max_concurrent_requests: 2,
            max_batch_rows: 16,
            prefill_chunk_size: 4,
            prefix_block_size: 4,
            max_ram_blocks: 64,
            kv_memory_budget_bytes: 0,
        },
        SpecConfig {
            enabled: false,
            ..SpecConfig::default()
        },
    );

    let ids: Vec<RequestId> = prompts
        .iter()
        .map(|prompt| {
            engine.enqueue(
                prompt,
                Vec::<bf_cache::ImageSpan>::new(),
                SamplingParams {
                    max_tokens: 6,
                    ..SamplingParams::default()
                },
            )
        })
        .collect();

    let mut per_request: HashMap<RequestId, Vec<u32>> = HashMap::new();
    let mut finished: HashMap<RequestId, FinishReason> = HashMap::new();
    let mut stats: HashMap<RequestId, GenerationStats> = HashMap::new();
    let mut max_parallel_deltas = 0usize;
    let mut ticks = 0usize;

    while engine.scheduler().num_requests() > 0 {
        ticks += 1;
        assert!(ticks < 100, "scheduler failed to drain");
        let deltas = engine.step_all().unwrap();
        let mut tick_ids = std::collections::HashSet::new();
        for delta in deltas {
            tick_ids.insert(delta.request_id);
            per_request
                .entry(delta.request_id)
                .or_default()
                .extend_from_slice(&delta.token_ids);
            if let Some(reason) = delta.finished {
                finished.insert(delta.request_id, reason);
            }
            if let Some(s) = delta.stats {
                stats.insert(delta.request_id, s);
            }
        }
        max_parallel_deltas = max_parallel_deltas.max(tick_ids.len());
    }

    assert!(max_parallel_deltas >= 2, "expected concurrent deltas per tick");
    assert_eq!(engine.scheduler().num_requests(), 0);
    assert_eq!(engine.backend().create_calls.len(), 3);
    assert_eq!(engine.backend().drop_calls.len(), 3);

    for (idx, (&id, prompt)) in ids.iter().zip(prompts.iter()).enumerate() {
        let expected = expected_hash_sequence(prompt, vocab, 6);
        assert_eq!(per_request.get(&id).unwrap(), &expected, "request {idx}");
        assert_eq!(finished.get(&id), Some(&FinishReason::Length));
        let s = stats.get(&id).unwrap();
        assert_eq!(s.prompt_tokens, prompt.len());
        assert_eq!(s.completion_tokens, 6);
        assert_eq!(s.spec_stats, SpecStats::default());
    }
}
