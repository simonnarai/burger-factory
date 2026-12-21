//! Multimodal engine wiring tests with a deterministic mock backend.

use std::collections::HashMap;

use bf_engine::{
    EngineError, InferenceEngine, ModelBackend, RequestId, SamplingParams,
    SchedulerConfig, SpecConfig, VisionImageInput,
};

#[derive(Debug, Clone)]
struct RecordedImageCall {
    tokens: Vec<u32>,
    span_starts: Vec<usize>,
    types_lens: Vec<usize>,
}

#[derive(Default)]
struct MockMultimodalBackend {
    states: HashMap<RequestId, Vec<u32>>,
    image_calls: Vec<RecordedImageCall>,
    saved_spans: Vec<Vec<bf_engine::ImageSpan>>,
    restored_spans: Vec<Vec<bf_engine::ImageSpan>>,
}

impl ModelBackend for MockMultimodalBackend {
    fn vocab_size(&self) -> usize {
        16
    }

    fn create_kv_cache(
        &mut self,
        request_id: RequestId,
        _max_seq_len: usize,
    ) -> Result<(), EngineError> {
        self.states.insert(request_id, Vec::new());
        Ok(())
    }

    fn drop_kv_cache(&mut self, request_id: RequestId) {
        self.states.remove(&request_id);
    }

    fn rollback_kv_cache(
        &mut self,
        request_id: RequestId,
        new_len: usize,
    ) -> Result<(), EngineError> {
        let state = self
            .states
            .get_mut(&request_id)
            .ok_or(EngineError::RequestNotFound(request_id))?;
        state.truncate(new_len);
        Ok(())
    }

    fn try_restore_prefix_with_images(
        &mut self,
        _request_id: RequestId,
        _prompt_tokens: &[u32],
        image_spans: &[bf_engine::ImageSpan],
    ) -> Result<usize, EngineError> {
        self.restored_spans.push(image_spans.to_vec());
        Ok(0)
    }

    fn save_prefix_snapshot_with_images(
        &mut self,
        _request_id: RequestId,
        _tokens: &[u32],
        image_spans: &[bf_engine::ImageSpan],
    ) {
        self.saved_spans.push(image_spans.to_vec());
    }

    fn forward_logits(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        start_pos: usize,
        _capture_dspark: bool,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        let state = self
            .states
            .get_mut(&request_id)
            .ok_or(EngineError::RequestNotFound(request_id))?;
        if start_pos == 0 {
            state.clear();
        } else {
            state.truncate(start_pos);
        }
        state.extend_from_slice(tokens);
        Ok(tokens.iter().map(|_| vec![4.0; 16]).collect())
    }

    fn forward_logits_with_images(
        &mut self,
        request_id: RequestId,
        tokens: &[u32],
        images: &[VisionImageInput],
        start_pos: usize,
        _capture_dspark: bool,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        self.image_calls.push(RecordedImageCall {
            tokens: tokens.to_vec(),
            span_starts: images.iter().map(|image| image.span_start).collect(),
            types_lens: images.iter().map(|image| image.types.len()).collect(),
        });
        self.forward_logits(request_id, tokens, start_pos, false)
    }

    fn propose_dspark(
        &mut self,
        _request_id: RequestId,
        _anchor: u32,
        _max_draft: usize,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<f32>)>, EngineError> {
        Ok(None)
    }
}

#[test]
fn multimodal_request_forwards_local_image_spans_and_prefix_spans() {
    let mut prompt = vec![3u32; 20];
    for token in &mut prompt[12..17] {
        *token = 9;
    }
    let image = VisionImageInput {
        patches_bf16: vec![0u16; 4],
        grid_h: 2,
        grid_w: 2,
        span_start: 12,
        types: vec![0, 1, 1, 2, 3],
        content_hash: 0x1234_5678_9ABC_DEF0,
    };
    let backend = MockMultimodalBackend::default();
    let mut engine = InferenceEngine::with_config(
        backend,
        None,
        SchedulerConfig {
            prefill_chunk_size: 4,
            ..SchedulerConfig::default()
        },
        SpecConfig {
            enabled: false,
            ..SpecConfig::default()
        },
    );
    let result = engine
        .generate_blocking_with_images(
            &prompt,
            &[image.clone()],
            SamplingParams {
                max_tokens: 1,
                ..SamplingParams::default()
            },
            |_| {},
        )
        .unwrap();
    assert_eq!(result.stats.prompt_tokens, 20);

    let calls = &engine.backend().image_calls;
    assert_eq!(calls.len(), 1, "image span should be forwarded once");
    assert_eq!(calls[0].tokens, vec![9u32; 5]);
    assert_eq!(calls[0].span_starts, vec![0]);
    assert_eq!(calls[0].types_lens, vec![5]);

    assert!(!engine.backend().restored_spans.is_empty());
    assert!(engine
        .backend()
        .restored_spans
        .iter()
        .all(|spans| spans.len() == 1 && spans[0].content_hash == image.content_hash));
    assert!(!engine.backend().saved_spans.is_empty());
    assert!(engine
        .backend()
        .saved_spans
        .iter()
        .any(|spans| spans.len() == 1 && spans[0].start_token == 12));
}
