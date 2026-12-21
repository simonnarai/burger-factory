//! Continuous batching scheduler and admission control.

use std::collections::{HashMap, VecDeque};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

use bf_cache::{BlockKey, ImageSpan, RadixPrefixTree};
use bf_models::deepseek_v41::VisionImageInput;
use bf_spec::{BatchCostModel, RequestDraftCandidate, plan_ragged_depths};

use crate::sampling::SamplingParams;

/// Stable request identifier assigned by the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub u64);

impl std::fmt::Display for RequestId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Lifecycle state of a scheduled request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestState {
    /// Waiting in the admission queue.
    Queued,
    /// Admitted and still prefilling `total` prompt tokens, with `processed`
    /// tokens already planned/processed.
    Prefilling { processed: usize, total: usize },
    /// Prompt fully processed; generating tokens.
    Decoding,
    /// Terminal state with a finish reason.
    Finished(FinishReason),
}

/// Why a request stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// Hit a stop token or stop sequence.
    Stop,
    /// Reached `SamplingParams::max_tokens`.
    Length,
    /// Explicitly cancelled.
    Cancelled,
    /// Backend/runtime failure.
    Error(String),
}

/// One in-flight request tracked by [`ContinuousScheduler`].
#[derive(Debug, Clone)]
pub struct ScheduledRequest {
    pub id: RequestId,
    pub prompt_tokens: Vec<u32>,
    pub image_spans: Vec<ImageSpan>,
    /// Prepared per-image inputs (patch payloads + token layout) in prompt order.
    pub images: Vec<VisionImageInput>,
    pub generated_tokens: Vec<u32>,
    pub params: SamplingParams,
    pub state: RequestState,
    pub matched_prefix_tokens: usize,
    pub pinned_blocks: Vec<BlockKey>,
    pub engram_history: Vec<i64>,
    pub created_at_ms: u64,
}

impl ScheduledRequest {
    /// Total sequence length (prompt + generated tokens).
    pub fn total_tokens(&self) -> usize {
        self.prompt_tokens.len() + self.generated_tokens.len()
    }

    /// Number of prompt tokens not yet processed by prefill.
    pub fn remaining_prefill(&self) -> usize {
        match self.state {
            RequestState::Prefilling { processed, total } => total.saturating_sub(processed),
            RequestState::Queued => self.prompt_tokens.len(),
            _ => 0,
        }
    }

    /// Whether the request reached a terminal state.
    pub fn is_finished(&self) -> bool {
        matches!(self.state, RequestState::Finished(_))
    }
}

/// Scheduler tuning knobs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Maximum number of admitted (non-queued) requests.
    pub max_concurrent_requests: usize,
    /// Maximum total verification rows per decode step (matches `bf_spec::MAX_BATCH`).
    pub max_batch_rows: usize,
    /// Maximum prompt tokens per chunked prefill slice.
    pub prefill_chunk_size: usize,
    /// Radix prefix-cache block granularity in tokens.
    pub prefix_block_size: usize,
    /// Maximum resident RAM blocks in the radix prefix tree.
    pub max_ram_blocks: usize,
    /// KV memory budget in bytes (advisory capacity planning hint).
    pub kv_memory_budget_bytes: usize,
}

/// Default solo-prefill superchunk size in tokens, matching
/// `DEFAULT_CED_SUPERCHUNK_MAX_TOKENS` in `bf-models`
/// (`10 x 4096-token CED chunks`).
pub const DEFAULT_PREFILL_SUPERCHUNK_SIZE: usize = 40_960;

/// Resolve `BF_CED_SUPERCHUNK_MAX_TOKENS` with the same default/clamp/round
/// rules as the model's adaptive CED superchunk planner.
fn parse_prefill_superchunk_size(raw: Option<&str>) -> usize {
    bf_models::deepseek_v41::model::parse_ced_superchunk_max_tokens(raw)
}

/// Field view exposing `SchedulerConfig::prefill_superchunk_size`.
///
/// Exposed through `Deref` instead of adding another direct struct field so
/// existing `SchedulerConfig { .. }` literals outside this crate remain
/// source-compatible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerSuperchunkConfig {
    /// Maximum prompt tokens per prefill slice when no request is decoding.
    pub prefill_superchunk_size: usize,
}

static DEFAULT_SUPERCHUNK_CONFIG: LazyLock<SchedulerSuperchunkConfig> =
    LazyLock::new(|| SchedulerSuperchunkConfig {
        prefill_superchunk_size: parse_prefill_superchunk_size(
            std::env::var(
                bf_models::deepseek_v41::model::CED_SUPERCHUNK_MAX_TOKENS_ENV,
            )
            .ok()
            .as_deref(),
        ),
    });

impl std::ops::Deref for SchedulerConfig {
    type Target = SchedulerSuperchunkConfig;

    fn deref(&self) -> &Self::Target {
        &DEFAULT_SUPERCHUNK_CONFIG
    }
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_concurrent_requests: 8,
            max_batch_rows: 32,
            prefill_chunk_size: 4096,
            prefix_block_size: 256,
            max_ram_blocks: 4096,
            kv_memory_budget_bytes: 64 * 1024 * 1024 * 1024,
        }
    }
}

/// One chunked-prefill work item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillSlice {
    pub request_id: RequestId,
    pub token_offset: usize,
    pub tokens_len: usize,
}

/// One decode work item with its allocated verify row budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeSlice {
    pub request_id: RequestId,
    pub row_budget: usize,
    pub use_spec: bool,
}

/// Work plan for one scheduler tick.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchPlan {
    pub prefill_steps: Vec<PrefillSlice>,
    pub decode_steps: Vec<DecodeSlice>,
}

impl BatchPlan {
    /// True when the plan contains no work.
    pub fn is_empty(&self) -> bool {
        self.prefill_steps.is_empty() && self.decode_steps.is_empty()
    }

    /// Total verification rows requested by decode slices.
    pub fn decode_rows(&self) -> usize {
        self.decode_steps.iter().map(|s| s.row_budget).sum()
    }
}

/// Continuous batching scheduler with radix prefix-cache pinning.
pub struct ContinuousScheduler {
    config: SchedulerConfig,
    prefix_tree: RadixPrefixTree,
    waiting: VecDeque<RequestId>,
    active: HashMap<RequestId, ScheduledRequest>,
    next_id: u64,
    cost_model: BatchCostModel,
    spec_enabled: bool,
    max_draft_depth: usize,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl ContinuousScheduler {
    /// Create a scheduler with the supplied configuration.
    pub fn new(config: SchedulerConfig) -> Self {
        let prefix_tree = RadixPrefixTree::new(
            config.prefix_block_size.max(1),
            config.max_ram_blocks.max(1),
        );
        let cost_model = BatchCostModel::default().with_max_rows(config.max_batch_rows.max(1));
        Self {
            config,
            prefix_tree,
            waiting: VecDeque::new(),
            active: HashMap::new(),
            next_id: 0,
            cost_model,
            spec_enabled: true,
            max_draft_depth: 4,
        }
    }

    /// Return the scheduler configuration.
    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// Enable or disable speculative row-budget allocation in decode plans.
    pub fn set_spec_enabled(&mut self, enabled: bool) {
        self.spec_enabled = enabled;
    }

    /// Whether speculative row budgets are enabled.
    pub fn spec_enabled(&self) -> bool {
        self.spec_enabled
    }

    /// Set the maximum draft depth used for decode row budgeting.
    pub fn set_max_draft_depth(&mut self, depth: usize) {
        self.max_draft_depth = depth;
    }

    /// Borrow the underlying radix prefix tree.
    pub fn prefix_tree(&self) -> &RadixPrefixTree {
        &self.prefix_tree
    }

    /// Mutably borrow the underlying radix prefix tree (for inserting blocks).
    pub fn prefix_tree_mut(&mut self) -> &mut RadixPrefixTree {
        &mut self.prefix_tree
    }

    /// Look up a tracked request by id.
    pub fn request(&self, id: RequestId) -> Option<&ScheduledRequest> {
        self.active.get(&id)
    }

    /// Mutably look up a tracked request by id.
    pub fn request_mut(&mut self, id: RequestId) -> Option<&mut ScheduledRequest> {
        self.active.get_mut(&id)
    }

    /// Number of tracked requests (queued, active, or decoding).
    pub fn num_requests(&self) -> usize {
        self.active.len()
    }

    /// Number of requests waiting for admission.
    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Borrow the waiting admission queue.
    pub fn waiting_queue(&self) -> &VecDeque<RequestId> {
        &self.waiting
    }

    /// Borrow the active request map (queued, prefilling, and decoding requests).
    pub fn active_requests(&self) -> &HashMap<RequestId, ScheduledRequest> {
        &self.active
    }

    /// Mutably borrow the active request map.
    pub fn active_requests_mut(&mut self) -> &mut HashMap<RequestId, ScheduledRequest> {
        &mut self.active
    }

    /// Number of admitted requests that are not queued or finished.
    pub fn num_running(&self) -> usize {
        self.active
            .values()
            .filter(|r| !matches!(r.state, RequestState::Queued | RequestState::Finished(_)))
            .count()
    }

    /// Snapshot of the waiting queue ids.
    pub fn waiting_ids(&self) -> Vec<RequestId> {
        self.waiting.iter().copied().collect()
    }

    /// Enqueue a new request, matching and pinning any reusable prefix blocks.
    pub fn enqueue(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        image_spans: impl AsRef<[ImageSpan]>,
        params: SamplingParams,
    ) -> RequestId {
        self.enqueue_with_images(
            prompt_tokens,
            Vec::<VisionImageInput>::new(),
            image_spans,
            params,
        )
    }

    /// Enqueue a multimodal request carrying prepared image payloads alongside
    /// its image token spans.
    pub fn enqueue_with_images(
        &mut self,
        prompt_tokens: impl AsRef<[u32]>,
        images: impl AsRef<[VisionImageInput]>,
        image_spans: impl AsRef<[ImageSpan]>,
        params: SamplingParams,
    ) -> RequestId {
        let id = RequestId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1);

        let prompt_tokens = prompt_tokens.as_ref().to_vec();
        let image_spans = image_spans.as_ref().to_vec();
        let images = images.as_ref().to_vec();
        let prefix = self.prefix_tree.match_prefix(&prompt_tokens, &image_spans);
        if !prefix.block_keys.is_empty() {
            self.prefix_tree.pin(&prefix.block_keys);
        }
        let request = ScheduledRequest {
            id,
            prompt_tokens,
            image_spans,
            images,
            generated_tokens: Vec::new(),
            params,
            state: RequestState::Queued,
            matched_prefix_tokens: prefix.matched_tokens,
            pinned_blocks: prefix.block_keys,
            engram_history: Vec::new(),
            created_at_ms: now_ms(),
        };
        self.active.insert(id, request);
        self.waiting.push_back(id);
        id
    }

    /// Admit queued requests while under `max_concurrent_requests`.
    fn admit_waiting(&mut self) {
        let max_concurrent = self.config.max_concurrent_requests;
        let mut running = self.num_running();
        while running < max_concurrent {
            let Some(id) = self.waiting.pop_front() else {
                break;
            };
            let Some(req) = self.active.get_mut(&id) else {
                continue;
            };
            if !matches!(req.state, RequestState::Queued) {
                continue;
            }
            let total = req.prompt_tokens.len();
            let processed = req.matched_prefix_tokens.min(total);
            req.state = if total == 0 || processed >= total {
                RequestState::Decoding
            } else {
                RequestState::Prefilling { processed, total }
            };
            running += 1;
        }
    }

    /// Produce the next scheduler tick plan.
    pub fn schedule_step(&mut self) -> BatchPlan {
        self.admit_waiting();

        let mut plan = BatchPlan::default();
        let mut ids: Vec<RequestId> = self.active.keys().copied().collect();
        ids.sort();

        let chunk_size = self.config.prefill_chunk_size.max(1);
        let has_active_decode = self
            .active
            .values()
            .any(|req| matches!(req.state, RequestState::Decoding));
        // When no decode stream needs low-latency chunk interleaving, let a
        // solo (or all-prefilling) batch feed a full CED superchunk into the
        // model in one call. Small configured chunks (used by tests and
        // constrained deployments) keep their configured size.
        let effective_prefill_chunk =
            if !has_active_decode && chunk_size >= 4096 {
                self.config.prefill_superchunk_size.max(chunk_size)
            } else {
                chunk_size
            };
        let mut decode_ids: Vec<RequestId> = Vec::new();

        for id in ids {
            let Some(req) = self.active.get_mut(&id) else {
                continue;
            };
            match req.state {
                RequestState::Prefilling { processed, total } => {
                    let remaining = total.saturating_sub(processed);
                    if remaining > 0 {
                        // Never split a vision image span across prefill
                        // slices: the model encodes/splices a complete image
                        // span in one forward call.
                        let mut end = processed
                            .saturating_add(remaining.min(effective_prefill_chunk));
                        loop {
                            let mut extended = end;
                            for span in &req.image_spans {
                                if span.start_token < extended && extended < span.end_token {
                                    extended = span.end_token;
                                }
                            }
                            if extended <= end {
                                break;
                            }
                            end = extended.min(total);
                        }
                        end = end.min(total);
                        let tokens_len = end.saturating_sub(processed);
                        plan.prefill_steps.push(PrefillSlice {
                            request_id: id,
                            token_offset: processed,
                            tokens_len,
                        });
                        let next_processed = processed + tokens_len;
                        req.state = if next_processed >= total {
                            RequestState::Decoding
                        } else {
                            RequestState::Prefilling {
                                processed: next_processed,
                                total,
                            }
                        };
                    } else {
                        req.state = RequestState::Decoding;
                    }
                }
                RequestState::Decoding => decode_ids.push(id),
                RequestState::Queued | RequestState::Finished(_) => {}
            }
        }

        // Allocate ragged verification row budgets for decoding requests.
        let max_rows = self.config.max_batch_rows;
        if max_rows > 0 && !decode_ids.is_empty() {
            decode_ids.truncate(max_rows);
            let max_depth = if self.spec_enabled {
                self.max_draft_depth
            } else {
                0
            };
            let candidates: Vec<RequestDraftCandidate> = decode_ids
                .iter()
                .map(|id| RequestDraftCandidate::new(id.0, Vec::new(), false, max_depth))
                .collect();
            let model = self.cost_model.with_max_rows(max_rows);
            let depths = plan_ragged_depths(&candidates, &model);
            for (id, depth) in decode_ids.into_iter().zip(depths.into_iter()) {
                let row_budget = depth.saturating_add(1).max(1).min(max_rows);
                plan.decode_steps.push(DecodeSlice {
                    request_id: id,
                    row_budget,
                    use_spec: depth > 0,
                });
            }
        }

        plan
    }

    /// Finish a request, unpinning all prefix blocks and freeing its slot.
    pub fn finish_request(
        &mut self,
        id: RequestId,
        reason: FinishReason,
    ) -> Option<ScheduledRequest> {
        let mut req = self.active.remove(&id)?;
        self.waiting.retain(|queued| *queued != id);
        if !req.pinned_blocks.is_empty() {
            self.prefix_tree.unpin(&req.pinned_blocks);
        }
        req.state = RequestState::Finished(reason);
        Some(req)
    }

    /// Cancel a request, unpinning its blocks and marking it cancelled.
    pub fn cancel_request(&mut self, id: RequestId) -> Option<ScheduledRequest> {
        self.finish_request(id, FinishReason::Cancelled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bf_cache::image_hash_for_block;

    fn prompt(start: u32, len: usize) -> Vec<u32> {
        (0..len).map(|i| start + i as u32).collect()
    }

    #[test]
    fn default_prefill_chunk_size_is_4096() {
        let config = SchedulerConfig::default();
        assert_eq!(config.prefill_chunk_size, 4096);
        assert_eq!(config.prefill_superchunk_size, 40_960);
        assert_eq!(
            config.prefill_superchunk_size,
            DEFAULT_PREFILL_SUPERCHUNK_SIZE
        );
        let mut sched = ContinuousScheduler::new(config);
        let id = sched.enqueue(prompt(0, 10_000), Vec::new(), SamplingParams::default());
        let p1 = sched.schedule_step();
        assert_eq!(
            p1.prefill_steps,
            vec![PrefillSlice {
                request_id: id,
                token_offset: 0,
                tokens_len: 10_000
            }]
        );
        assert_eq!(sched.request(id).unwrap().state, RequestState::Decoding);
        let p2 = sched.schedule_step();
        assert!(p2.prefill_steps.is_empty());
        assert_eq!(p2.decode_steps.len(), 1);
    }

    #[test]
    fn solo_prefill_uses_a_single_superchunk_slice_for_17731_tokens() {
        let mut sched = ContinuousScheduler::new(SchedulerConfig::default());
        let id = sched.enqueue(prompt(0, 17_731), Vec::new(), SamplingParams::default());

        let p1 = sched.schedule_step();
        assert_eq!(
            p1.prefill_steps,
            vec![PrefillSlice {
                request_id: id,
                token_offset: 0,
                tokens_len: 17_731
            }]
        );
        assert_eq!(sched.request(id).unwrap().state, RequestState::Decoding);
        assert!(p1.decode_steps.is_empty());

        let p2 = sched.schedule_step();
        assert!(p2.prefill_steps.is_empty());
        assert_eq!(p2.decode_steps.len(), 1);
        assert_eq!(p2.decode_steps[0].request_id, id);
    }

    #[test]
    fn solo_prefill_splits_50000_tokens_into_two_superchunk_slices() {
        let mut sched = ContinuousScheduler::new(SchedulerConfig::default());
        let id = sched.enqueue(prompt(0, 50_000), Vec::new(), SamplingParams::default());

        let p1 = sched.schedule_step();
        assert_eq!(
            p1.prefill_steps,
            vec![PrefillSlice {
                request_id: id,
                token_offset: 0,
                tokens_len: 40_960
            }]
        );
        assert_eq!(
            sched.request(id).unwrap().state,
            RequestState::Prefilling {
                processed: 40_960,
                total: 50_000
            }
        );
        assert!(p1.decode_steps.is_empty());

        let p2 = sched.schedule_step();
        assert_eq!(
            p2.prefill_steps,
            vec![PrefillSlice {
                request_id: id,
                token_offset: 40_960,
                tokens_len: 9_040
            }]
        );
        assert_eq!(sched.request(id).unwrap().state, RequestState::Decoding);
        assert!(p2.decode_steps.is_empty());

        let p3 = sched.schedule_step();
        assert!(p3.prefill_steps.is_empty());
        assert_eq!(p3.decode_steps.len(), 1);
        assert_eq!(p3.decode_steps[0].request_id, id);
    }

    #[test]
    fn solo_prefill_uses_one_superchunk_up_to_40960_tokens() {
        for total in [32_768usize, 40_960] {
            let mut sched = ContinuousScheduler::new(SchedulerConfig::default());
            let id = sched.enqueue(prompt(0, total), Vec::new(), SamplingParams::default());
            let plan = sched.schedule_step();
            assert_eq!(
                plan.prefill_steps,
                vec![PrefillSlice {
                    request_id: id,
                    token_offset: 0,
                    tokens_len: total,
                }],
                "total={total}"
            );
            assert_eq!(sched.request(id).unwrap().state, RequestState::Decoding);
        }
    }

    #[test]
    fn prefill_superchunk_resolver_matches_model_clamp_rules() {
        assert_eq!(parse_prefill_superchunk_size(None), 40_960);
        assert_eq!(parse_prefill_superchunk_size(Some("20480")), 20_480);
        assert_eq!(parse_prefill_superchunk_size(Some("32768")), 32_768);
        assert_eq!(parse_prefill_superchunk_size(Some("40960")), 40_960);
        assert_eq!(parse_prefill_superchunk_size(Some("65536")), 65_536);
        assert_eq!(parse_prefill_superchunk_size(Some("0")), 4_096);
        assert_eq!(parse_prefill_superchunk_size(Some("100000")), 65_536);
        assert_eq!(parse_prefill_superchunk_size(Some("bogus")), 40_960);
    }

    #[test]
    fn concurrent_prefill_while_another_request_decodes_stays_chunk_size() {
        let mut sched = ContinuousScheduler::new(SchedulerConfig::default());
        assert_eq!(sched.config().prefill_superchunk_size, 40_960);
        let decoder = sched.enqueue(prompt(0, 4), Vec::new(), SamplingParams::default());
        let p0 = sched.schedule_step();
        assert_eq!(p0.prefill_steps.len(), 1);
        assert_eq!(sched.request(decoder).unwrap().state, RequestState::Decoding);

        let prefill = sched.enqueue(prompt(100, 17_731), Vec::new(), SamplingParams::default());
        let expected_slices = [(0usize, 4096usize), (4096, 4096), (8192, 4096), (12_288, 4096), (16_384, 1_347)];
        for (tick, &(offset, len)) in expected_slices.iter().enumerate() {
            let plan = sched.schedule_step();
            assert_eq!(
                plan.prefill_steps,
                vec![PrefillSlice {
                    request_id: prefill,
                    token_offset: offset,
                    tokens_len: len
                }],
                "tick {tick}"
            );
            assert_eq!(plan.decode_steps.len(), 1);
            assert_eq!(plan.decode_steps[0].request_id, decoder);
        }
        assert_eq!(sched.request(prefill).unwrap().state, RequestState::Decoding);
    }

    #[test]
    fn small_prefill_chunk_size_is_not_expanded_to_superchunk() {
        let mut sched = ContinuousScheduler::new(SchedulerConfig {
            prefill_chunk_size: 4,
            ..SchedulerConfig::default()
        });
        let id = sched.enqueue(prompt(0, 10), Vec::new(), SamplingParams::default());
        let p1 = sched.schedule_step();
        assert_eq!(
            p1.prefill_steps,
            vec![PrefillSlice {
                request_id: id,
                token_offset: 0,
                tokens_len: 4
            }]
        );
    }

    #[test]
    fn admission_control_respects_max_concurrent() {
        let config = SchedulerConfig {
            max_concurrent_requests: 2,
            prefill_chunk_size: 8,
            ..SchedulerConfig::default()
        };
        let mut sched = ContinuousScheduler::new(config.clone());
        let a = sched.enqueue(prompt(0, 4), Vec::new(), SamplingParams::default());
        let b = sched.enqueue(prompt(10, 4), Vec::new(), SamplingParams::default());
        let c = sched.enqueue(prompt(20, 4), Vec::new(), SamplingParams::default());

        let plan = sched.schedule_step();
        assert_eq!(plan.prefill_steps.len(), 2);
        assert_eq!(sched.num_running(), 2);
        assert_eq!(sched.num_waiting(), 1);
        assert_eq!(sched.waiting_ids(), vec![c]);
        assert!(matches!(
            sched.request(a).unwrap().state,
            RequestState::Decoding
        ));
        assert!(matches!(
            sched.request(b).unwrap().state,
            RequestState::Decoding
        ));
        assert_eq!(sched.request(c).unwrap().state, RequestState::Queued);

        sched.finish_request(a, FinishReason::Stop);
        let plan2 = sched.schedule_step();
        assert_eq!(plan2.prefill_steps.len(), 1);
        assert_eq!(plan2.prefill_steps[0].request_id, c);
        assert_eq!(sched.num_running(), 2);
        assert_eq!(sched.num_waiting(), 0);
    }

    #[test]
    fn chunked_prefill_advances_across_ticks() {
        let config = SchedulerConfig {
            prefill_chunk_size: 4,
            ..SchedulerConfig::default()
        };
        let mut sched = ContinuousScheduler::new(config);
        let id = sched.enqueue(prompt(0, 10), Vec::new(), SamplingParams::default());
        let p1 = sched.schedule_step();
        assert_eq!(
            p1.prefill_steps,
            vec![PrefillSlice {
                request_id: id,
                token_offset: 0,
                tokens_len: 4
            }]
        );
        assert_eq!(
            sched.request(id).unwrap().state,
            RequestState::Prefilling {
                processed: 4,
                total: 10
            }
        );
        let p2 = sched.schedule_step();
        assert_eq!(p2.prefill_steps[0].token_offset, 4);
        assert_eq!(p2.prefill_steps[0].tokens_len, 4);
        let p3 = sched.schedule_step();
        assert_eq!(p3.prefill_steps[0].token_offset, 8);
        assert_eq!(p3.prefill_steps[0].tokens_len, 2);
        assert_eq!(sched.request(id).unwrap().state, RequestState::Decoding);
        let p4 = sched.schedule_step();
        assert!(p4.prefill_steps.is_empty());
        assert_eq!(p4.decode_steps.len(), 1);
        assert_eq!(p4.decode_steps[0].request_id, id);
    }

    #[test]
    fn chunked_prefill_never_splits_an_image_span() {
        let config = SchedulerConfig {
            prefill_chunk_size: 4,
            ..SchedulerConfig::default()
        };
        let mut sched = ContinuousScheduler::new(config);
        let text = prompt(0, 12);
        let image = ImageSpan::new(3, 8, 0xABCD);
        let id = sched.enqueue(text, vec![image], SamplingParams::default());
        let p1 = sched.schedule_step();
        assert_eq!(
            p1.prefill_steps,
            vec![PrefillSlice {
                request_id: id,
                token_offset: 0,
                tokens_len: 8
            }]
        );
        assert_eq!(
            sched.request(id).unwrap().state,
            RequestState::Prefilling {
                processed: 8,
                total: 12
            }
        );
        let p2 = sched.schedule_step();
        assert_eq!(p2.prefill_steps[0].token_offset, 8);
        assert_eq!(p2.prefill_steps[0].tokens_len, 4);
        assert_eq!(
            sched.request(id).unwrap().state,
            RequestState::Decoding
        );
    }

    #[test]
    fn prefix_cache_hit_pins_and_unpins_on_finish_and_cancel() {
        let config = SchedulerConfig {
            prefix_block_size: 4,
            max_ram_blocks: 16,
            ..SchedulerConfig::default()
        };
        let mut sched = ContinuousScheduler::new(config);
        let text = prompt(0, 12);
        let k0 = sched
            .prefix_tree_mut()
            .insert_block(None, &text[0..4], 0, 0)
            .unwrap();
        let k1 = sched
            .prefix_tree_mut()
            .insert_block(Some(k0), &text[4..8], 0, 1)
            .unwrap();
        let k2 = sched
            .prefix_tree_mut()
            .insert_block(Some(k1), &text[8..12], 0, 2)
            .unwrap();
        assert_eq!(sched.prefix_tree().stats().pinned_blocks, 0);

        let a = sched.enqueue(text.clone(), Vec::new(), SamplingParams::default());
        let req = sched.request(a).unwrap();
        assert_eq!(req.matched_prefix_tokens, 12);
        assert_eq!(req.pinned_blocks, vec![k0, k1, k2]);
        assert_eq!(sched.prefix_tree().stats().pinned_blocks, 3);
        // Pinned leaf cannot be evicted.
        assert!(sched.prefix_tree_mut().evict_lru_ram_leaves(3).is_empty());

        let b = sched.enqueue(text.clone(), Vec::new(), SamplingParams::default());
        assert_eq!(sched.prefix_tree().stats().pinned_blocks, 3);
        assert_eq!(sched.prefix_tree().get(k2).unwrap().pin_count, 2);

        sched.finish_request(a, FinishReason::Stop);
        assert_eq!(sched.prefix_tree().get(k2).unwrap().pin_count, 1);
        assert_eq!(sched.prefix_tree().stats().pinned_blocks, 3);

        sched.cancel_request(b);
        assert_eq!(sched.prefix_tree().get(k2).unwrap().pin_count, 0);
        assert_eq!(sched.prefix_tree().stats().pinned_blocks, 0);
        let evicted = sched.prefix_tree_mut().evict_lru_ram_leaves(1);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].key, k2);
    }

    #[test]
    fn image_span_boundary_preserved_on_enqueue_match() {
        let config = SchedulerConfig {
            prefix_block_size: 4,
            max_ram_blocks: 16,
            ..SchedulerConfig::default()
        };
        let mut sched = ContinuousScheduler::new(config);
        let text = prompt(0, 20);
        let image = ImageSpan::new(6, 14, 0xABCD);
        let spans = vec![image];
        let mut parent = None;
        for block in 0..5usize {
            let start = block * 4;
            let end = start + 4;
            let image_hash = image_hash_for_block(&spans, start, end);
            let key = sched
                .prefix_tree_mut()
                .insert_block(parent, &text[start..end], image_hash, block as u32)
                .unwrap();
            parent = Some(key);
        }

        // Prompt prefix ending at 12 would split the image [6, 14); the match must
        // back off to the nearest safe block boundary (4 tokens).
        let id = sched.enqueue(&text[..12], spans, SamplingParams::default());
        let req = sched.request(id).unwrap();
        assert_eq!(req.matched_prefix_tokens, 4);
        assert_eq!(req.pinned_blocks.len(), 1);
        assert!(!image.splits_at(req.matched_prefix_tokens));

        // Full prompt keeps all blocks.
        let full = sched.enqueue(text.clone(), vec![image], SamplingParams::default());
        assert_eq!(sched.request(full).unwrap().matched_prefix_tokens, 20);
    }

    #[test]
    fn ragged_batch_plan_respects_max_batch_rows() {
        let config = SchedulerConfig {
            max_concurrent_requests: 8,
            max_batch_rows: 5,
            prefill_chunk_size: 1,
            ..SchedulerConfig::default()
        };
        let mut sched = ContinuousScheduler::new(config.clone());
        let ids: Vec<RequestId> = (0..5)
            .map(|i| sched.enqueue(prompt(i * 10, 1), Vec::new(), SamplingParams::default()))
            .collect();
        // First tick prefills each single-token prompt and transitions to decoding.
        let p1 = sched.schedule_step();
        assert_eq!(p1.prefill_steps.len(), 5);
        assert!(p1.decode_steps.is_empty());
        let p2 = sched.schedule_step();
        assert_eq!(p2.prefill_steps.len(), 0);
        assert_eq!(p2.decode_steps.len(), 5);
        assert_eq!(p2.decode_rows(), 5);
        assert!(p2.decode_rows() <= config.max_batch_rows);
        for slice in &p2.decode_steps {
            assert!(slice.row_budget >= 1);
            assert!(ids.contains(&slice.request_id));
        }
        assert!(p2.decode_steps.iter().all(|s| !s.use_spec));

        // With a larger budget, a single request gets speculative rows.
        let big_config = SchedulerConfig {
            max_batch_rows: 32,
            prefill_chunk_size: 1,
            ..SchedulerConfig::default()
        };
        let mut big = ContinuousScheduler::new(big_config);
        let id = big.enqueue(prompt(0, 1), Vec::new(), SamplingParams::default());
        let _ = big.schedule_step();
        let plan = big.schedule_step();
        assert_eq!(plan.decode_steps.len(), 1);
        assert_eq!(plan.decode_steps[0].request_id, id);
        assert!(plan.decode_steps[0].row_budget > 1);
        assert!(plan.decode_steps[0].use_spec);
        assert!(plan.decode_rows() <= 32);
    }

    #[test]
    fn decode_requests_are_capped_to_max_batch_rows() {
        let config = SchedulerConfig {
            max_concurrent_requests: 8,
            max_batch_rows: 3,
            prefill_chunk_size: 1,
            ..SchedulerConfig::default()
        };
        let mut sched = ContinuousScheduler::new(config);
        for i in 0..6u32 {
            sched.enqueue(prompt(i * 10, 1), Vec::new(), SamplingParams::default());
        }
        let _ = sched.schedule_step();
        let plan = sched.schedule_step();
        assert_eq!(plan.decode_steps.len(), 3);
        assert_eq!(plan.decode_rows(), 3);
    }
}
