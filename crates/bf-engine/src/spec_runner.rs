//! Speculative decoding controller: context copy, DSpark depth planning,
//! Sun et al. block verification, and dynamic draft-tree verification.

use std::sync::OnceLock;

use bf_spec::{
    BlockVerifyDecision, Calibrator, ContextCopyProposer, DraftTree, EmaDepthFallback,
    LatencySlopeEstimator, SparseDraftQ, SparseTargetP, SupportTargetP,
    TreeSupportDecision, decide_tree_stochastic_from_support,
    verify_block_exact_from_support, verify_tree_greedy, verify_tree_stochastic,
};

use crate::sampling::{Rng, SamplingParams, logits_to_probs, sample_greedy};
use crate::Result;

/// Default tail-confidence threshold for hybrid DSpark + context-copy
/// extension. Overridable via `BF_HYBRID_COPY_CONF`.
pub const DEFAULT_HYBRID_COPY_CONF: f32 = 0.92;

/// Whether speculative-tree verification is enabled.
///
/// Reads `BF_SPEC_TREE` once and caches the result in a [`OnceLock`]. Tree
/// verification is ON by default and disabled only for `"0"`, `"false"`,
/// `"no"`, or `"off"` (case-insensitive).
pub fn spec_tree_enabled() -> bool {
    static SPEC_TREE_ENABLED: OnceLock<bool> = OnceLock::new();
    *SPEC_TREE_ENABLED.get_or_init(|| {
        spec_tree_enabled_from_value(std::env::var("BF_SPEC_TREE").ok().as_deref())
    })
}

fn spec_tree_enabled_from_value(raw: Option<&str>) -> bool {
    match raw {
        Some(value) => {
            let value = value.trim();
            !(value == "0"
                || value.eq_ignore_ascii_case("false")
                || value.eq_ignore_ascii_case("no")
                || value.eq_ignore_ascii_case("off"))
        }
        None => true,
    }
}

/// Per-position calibrated confidence floor used by DSpark depth planning.
pub(crate) const DSPARK_TOKEN_FLOOR: f64 = 0.08;
/// Cumulative confidence-survival floor used by DSpark depth planning.
pub(crate) const DSPARK_SURVIVE_FLOOR: f64 = 0.025;

/// Resolve the hybrid extension tail-confidence threshold from
/// `BF_HYBRID_COPY_CONF`, falling back to [`DEFAULT_HYBRID_COPY_CONF`].
pub fn hybrid_copy_tail_conf_threshold() -> f32 {
    hybrid_copy_tail_conf_threshold_or(DEFAULT_HYBRID_COPY_CONF)
}

fn hybrid_copy_tail_conf_threshold_or(fallback: f32) -> f32 {
    std::env::var("BF_HYBRID_COPY_CONF")
        .ok()
        .and_then(|raw| raw.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
        .unwrap_or(fallback)
}

/// Speculative decoding configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecConfig {
    /// Master switch for speculative execution.
    pub enabled: bool,
    /// Maximum number of draft tokens per verify round (default 5 for DSpark
    /// `block_size = 5`, i.e. anchor + 5 drafts).
    pub max_draft_tokens: usize,
    /// Enable the zero-cost verbatim context-copy fast path.
    pub use_context_copy: bool,
    /// Enable dynamic draft-tree verification for branched proposals.
    pub use_tree_verify: bool,
    /// Minimum calibrated confidence required to keep a draft position.
    pub confidence_threshold: f32,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_draft_tokens: 5,
            use_context_copy: true,
            use_tree_verify: true,
            confidence_threshold: 0.0,
        }
    }
}

/// Aggregate speculative execution counters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpecStats {
    pub total_rounds: u64,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub context_copy_hits: u64,
    pub dspark_hits: u64,
    /// Number of verify cycles that used a branching draft tree.
    pub tree_cycles: u64,
    /// Total free sibling nodes added across tree-verify cycles.
    pub tree_extra_nodes: u64,
    /// Tree cycles where a non-primary sibling branch won.
    pub tree_rescues: u64,
}

impl SpecStats {
    /// Mean number of accepted draft tokens per verify round.
    pub fn mean_accepted_per_round(&self) -> f64 {
        if self.total_rounds == 0 {
            0.0
        } else {
            self.total_accepted as f64 / self.total_rounds as f64
        }
    }

    /// Fraction of drafted tokens accepted (`0.0` when nothing was drafted).
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            self.total_accepted as f64 / self.total_drafted as f64
        }
    }
}

/// Model-agnostic draft proposal.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DraftProposal {
    /// Proposed draft token ids (excluding the committed anchor token).
    pub tokens: Vec<u32>,
    /// Optional per-position draft probability distributions (`[k][vocab]`).
    pub probs: Vec<Vec<f32>>,
    /// Optional per-position confidence-head scores in `[0, 1]`.
    pub confidences: Vec<f32>,
    /// Optional branched draft tree. Root node 0 is the anchor token.
    pub tree: Option<DraftTree>,
}

impl DraftProposal {
    /// Create a token-only proposal.
    pub fn new(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            ..Self::default()
        }
    }

    /// Attach per-position draft distributions.
    pub fn with_probs(mut self, probs: Vec<Vec<f32>>) -> Self {
        self.probs = probs;
        self
    }

    /// Attach per-position confidence scores.
    pub fn with_confidences(mut self, confidences: Vec<f32>) -> Self {
        self.confidences = confidences;
        self
    }

    /// Attach a branched draft tree.
    pub fn with_tree(mut self, tree: DraftTree) -> Self {
        self.tree = Some(tree);
        self
    }
}

/// Outcome of one speculative verification round.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecRoundResult {
    /// Draft tokens that were verified.
    pub draft_tokens: Vec<u32>,
    /// Leading draft tokens accepted by the target model.
    pub accepted_tokens: Vec<u32>,
    /// Replacement token after the rejected position, or the bonus token after
    /// all drafts were accepted.
    pub bonus_token: u32,
    /// Number of drafted tokens that must be rolled back (`drafted - accepted`).
    pub rollback: usize,
    /// Number of draft tokens checked in this round.
    pub drafted: usize,
    /// Number of draft tokens accepted in this round.
    pub accepted: usize,
    /// Whether the draft came from the context-copy fast path.
    pub used_context_copy: bool,
    /// Whether the draft came from DSpark.
    pub used_dspark: bool,
    /// Whether verification used tree verification.
    pub used_tree: bool,
}

impl SpecRoundResult {
    /// Tokens emitted by this round: accepted drafts followed by the bonus token.
    pub fn emitted_tokens(&self) -> Vec<u32> {
        let mut out = self.accepted_tokens.clone();
        out.push(self.bonus_token);
        out
    }

    /// Alias for [`SpecRoundResult::rollback`].
    pub fn rollback_tokens(&self) -> usize {
        self.rollback
    }
}

/// Alias kept for callers that refer to a speculative round result.
pub type SpecResult = SpecRoundResult;

/// Model-agnostic draft-step abstraction.
pub trait DraftStep {
    /// Propose up to `max_draft` tokens after the last token of `history`.
    fn propose(&mut self, history: &[u32], max_draft: usize) -> Result<DraftProposal>;
}

/// Model-agnostic target verification abstraction.
pub trait VerifyStep {
    /// Evaluate the target model on `history` followed by `draft_tokens`,
    /// returning `[draft_tokens.len() + 1][vocab]` FP32 logits.
    fn verify(&mut self, history: &[u32], draft_tokens: &[u32]) -> Result<Vec<Vec<f32>>>;

    /// Evaluate target logits for every node of a draft tree.
    ///
    /// The default implementation handles linear trees in one call and
    /// branched trees node-by-node through [`VerifyStep::verify`].
    fn verify_tree(&mut self, history: &[u32], tree: &DraftTree) -> Result<Vec<Vec<f32>>> {
        let n = tree.num_nodes();
        if n == 0 {
            return Ok(Vec::new());
        }
        let history_has_root = tree.tokens.first().copied() == history.last().copied();
        if tree.is_linear() {
            let mut chain_nodes = vec![0usize];
            let mut cur = 0usize;
            while let Some(&next) = tree.children.get(cur).and_then(|c| c.first()) {
                chain_nodes.push(next);
                cur = next;
            }
            let drafts: Vec<u32> = chain_nodes[1..]
                .iter()
                .map(|&node| tree.tokens[node])
                .collect();
            let logits = self.verify(history, &drafts)?;
            let mut out = vec![Vec::new(); n];
            for (row_idx, &node) in chain_nodes.iter().enumerate() {
                if let Some(row) = logits.get(row_idx) {
                    out[node] = row.clone();
                }
            }
            return Ok(out);
        }

        let mut out = Vec::with_capacity(n);
        for node in 0..n {
            let path = tree.ancestors(node);
            let start = if history_has_root && path.first() == Some(&0) {
                1
            } else {
                0
            };
            let drafts: Vec<u32> = path[start..]
                .iter()
                .map(|&idx| tree.tokens[idx])
                .collect();
            let logits = self.verify(history, &drafts)?;
            let row_idx = if history_has_root {
                path.len().saturating_sub(1)
            } else {
                path.len().saturating_sub(1)
            };
            let row = logits
                .get(row_idx)
                .or_else(|| logits.last())
                .cloned()
                .unwrap_or_default();
            out.push(row);
        }
        Ok(out)
    }
}

/// Build a linear [`DraftTree`] rooted at `anchor` with `drafts` as a chain.
pub fn build_linear_tree(anchor: u32, drafts: &[u32]) -> DraftTree {
    let mut tokens = Vec::with_capacity(drafts.len() + 1);
    tokens.push(anchor);
    tokens.extend_from_slice(drafts);
    let n = tokens.len();
    let parents = (0..n)
        .map(|i| if i == 0 { -1 } else { (i - 1) as i32 })
        .collect();
    let depths = (0..n).map(|i| i as u16).collect();
    let mut children = vec![Vec::new(); n];
    for i in 0..n.saturating_sub(1) {
        children[i].push(i + 1);
    }
    DraftTree::new(tokens, parents, depths, children)
}

/// Build a linear draft tree and attach branch proposal distributions when
/// full per-position draft distributions are available.
pub fn build_linear_tree_with_probs(
    anchor: u32,
    drafts: &[u32],
    draft_probs: Option<&[Vec<f32>]>,
) -> DraftTree {
    let mut tree = build_linear_tree(anchor, drafts);
    let n = tree.num_nodes();
    for i in 0..n.saturating_sub(1) {
        let child = i + 1;
        let child_token = tree.tokens[child];
        let branch = draft_probs
            .and_then(|rows| rows.get(i))
            .filter(|row| !row.is_empty())
            .map(|row| {
                let ids: Vec<u32> = (0..row.len() as u32).collect();
                let sum: f64 = row.iter().map(|&p| (p.max(0.0)) as f64).sum();
                let probs: Vec<f64> = if sum > 0.0 {
                    row.iter().map(|&p| (p.max(0.0)) as f64 / sum).collect()
                } else {
                    vec![1.0 / row.len() as f64; row.len()]
                };
                (ids, probs)
            })
            .unwrap_or_else(|| (vec![child_token], vec![1.0]));
        tree.branch_q[i] = Some(branch);
    }
    tree
}

/// Speculative execution controller shared by all requests in an engine.
pub struct SpecController {
    config: SpecConfig,
    stats: SpecStats,
    calibrator: Calibrator,
    latency: LatencySlopeEstimator,
    ema: EmaDepthFallback,
    context_copy: ContextCopyProposer,
    /// Adaptive acceptance-based draft depth (oMLX `AcceptanceDepthController`).
    dspark_cur_depth: usize,
}

impl SpecController {
    /// Create a controller with `config`.
    pub fn new(config: SpecConfig) -> Self {
        let max_depth = config.max_draft_tokens;
        Self {
            config,
            stats: SpecStats::default(),
            calibrator: Calibrator::new(),
            latency: LatencySlopeEstimator::new(),
            ema: EmaDepthFallback::new(max_depth),
            context_copy: ContextCopyProposer::new(),
            dspark_cur_depth: max_depth.max(1),
        }
    }

    /// Create a controller with default configuration.
    pub fn with_defaults() -> Self {
        Self::new(SpecConfig::default())
    }

    /// Borrow configuration.
    pub fn config(&self) -> &SpecConfig {
        &self.config
    }

    /// Borrow aggregate statistics.
    pub fn stats(&self) -> &SpecStats {
        &self.stats
    }

    /// Reset aggregate statistics.
    pub fn reset_stats(&mut self) {
        self.stats = SpecStats::default();
    }

    /// Borrow the online confidence calibrator.
    pub fn calibrator(&self) -> &Calibrator {
        &self.calibrator
    }

    /// Mutably borrow the online confidence calibrator.
    pub fn calibrator_mut(&mut self) -> &mut Calibrator {
        &mut self.calibrator
    }

    /// Borrow the online latency-slope estimator.
    pub fn latency(&self) -> &LatencySlopeEstimator {
        &self.latency
    }

    /// Mutably borrow the online latency-slope estimator.
    pub fn latency_mut(&mut self) -> &mut LatencySlopeEstimator {
        &mut self.latency
    }

    /// Borrow the per-depth EMA fallback planner.
    pub fn ema(&self) -> &EmaDepthFallback {
        &self.ema
    }

    /// Borrow the internal context-copy proposer.
    pub fn context_copy(&self) -> &ContextCopyProposer {
        &self.context_copy
    }

    /// Mutably borrow the internal context-copy proposer.
    pub fn context_copy_mut(&mut self) -> &mut ContextCopyProposer {
        &mut self.context_copy
    }

    /// Append tokens to the internal context-copy stream.
    pub fn ingest_context(&mut self, tokens: &[u32]) {
        self.context_copy.ingest(tokens);
    }

    /// Clear the internal context-copy stream.
    pub fn clear_context(&mut self) {
        self.context_copy.clear();
    }

    /// Propose a verbatim context copy from the internal rolling stream.
    pub fn propose_context_copy(&self, history: &[u32], max_len: usize) -> Vec<u32> {
        if !self.config.use_context_copy || self.config.max_draft_tokens == 0 {
            return Vec::new();
        }
        if max_len == 0 {
            return Vec::new();
        }
        self.context_copy.propose(history, max_len)
    }

    /// Rebuild the context-copy stream from `history` and propose a suffix match.
    ///
    /// Useful for multi-request engines that maintain per-request histories
    /// without sharing the controller's internal stream.
    pub fn propose_context_copy_fresh(
        &mut self,
        history: &[u32],
        max_len: usize,
    ) -> Vec<u32> {
        if !self.config.use_context_copy || self.config.max_draft_tokens == 0 {
            return Vec::new();
        }
        self.context_copy.clear();
        self.context_copy.ingest(history);
        self.propose_context_copy(history, max_len)
    }

    /// Propose a verbatim copy using an external proposer.
    pub fn propose_context_copy_with(
        &self,
        proposer: &ContextCopyProposer,
        history: &[u32],
        max_len: usize,
    ) -> Vec<u32> {
        if !self.config.use_context_copy || self.config.max_draft_tokens == 0 {
            return Vec::new();
        }
        if max_len == 0 {
            return Vec::new();
        }
        proposer.propose(history, max_len)
    }

    /// If DSpark filled its draft budget with high tail confidence (`>= threshold`),
    /// attempt to extend the draft with up to `max_extra` verbatim suffix-matched
    /// tokens from `context_copy` using `history` followed by `dspark_drafts`.
    pub fn extend_dspark_with_context_copy(
        &self,
        history: &[u32],
        dspark_drafts: &[u32],
        confidences: &[f32],
        max_extra: usize,
        tail_conf_threshold: f32,
    ) -> Vec<u32> {
        self.extend_dspark_with_context_copy_using(
            &self.context_copy,
            history,
            dspark_drafts,
            confidences,
            max_extra,
            tail_conf_threshold,
        )
    }

    /// Variant of [`SpecController::extend_dspark_with_context_copy`] that
    /// queries an external (per-request) context-copy proposer.
    pub fn extend_dspark_with_context_copy_using(
        &self,
        proposer: &ContextCopyProposer,
        history: &[u32],
        dspark_drafts: &[u32],
        confidences: &[f32],
        max_extra: usize,
        tail_conf_threshold: f32,
    ) -> Vec<u32> {
        if !self.config.use_context_copy
            || max_extra == 0
            || dspark_drafts.is_empty()
        {
            return Vec::new();
        }
        let threshold =
            hybrid_copy_tail_conf_threshold_or(tail_conf_threshold);
        let tail_conf = confidences.last().copied().unwrap_or(0.0);
        if !(tail_conf >= threshold) {
            return Vec::new();
        }
        let hist_tail = &history[history.len().saturating_sub(16)..];
        let mut tail = Vec::with_capacity(hist_tail.len() + dspark_drafts.len());
        tail.extend_from_slice(hist_tail);
        tail.extend_from_slice(dspark_drafts);
        proposer.propose(&tail, max_extra)
    }

    /// Plan the DSpark draft depth from raw confidence-head scores.
    ///
    /// Scores are first calibrated online, filtered by `confidence_threshold`,
    /// bounded by the adaptive acceptance depth and confidence-survival prefix,
    /// and then scored with DSpark Algorithm 1 using the current latency slope.
    pub fn plan_dspark_depth(&self, confidences: &[f32]) -> usize {
        let cap = self.config.max_draft_tokens;
        if !self.config.enabled || cap == 0 {
            return 0;
        }
        let calibrated: Vec<f64> = if confidences.is_empty() {
            self.ema.ema().iter().copied().take(cap).collect()
        } else {
            confidences
                .iter()
                .take(cap)
                .map(|&c| self.calibrator.probability(c as f64).clamp(0.0, 1.0))
                .collect()
        };
        if calibrated.is_empty() {
            return 0;
        }
        let threshold = self.config.confidence_threshold.max(0.0) as f64;
        let mut limit = calibrated.len();
        if threshold > 0.0 {
            for (i, &p) in calibrated.iter().enumerate() {
                if p < threshold {
                    limit = i;
                    break;
                }
            }
        }
        if limit == 0 {
            return 0;
        }
        // Genuinely low-confidence steps are still trimmed to zero: the
        // stochastic `temp=1.0` confidence head can dip, but below 0.20 the
        // expected accepted-token gain no longer pays for a verify row.
        if calibrated[0] < 0.20 {
            return 0;
        }
        let depth_cap = self.dspark_cur_depth.clamp(1, cap);
        let max_depth = limit.min(depth_cap);
        let mut prefix_cap = 0usize;
        let mut survive = 1.0f64;
        for (i, &p) in calibrated[..max_depth].iter().enumerate() {
            if p < DSPARK_TOKEN_FLOOR {
                break;
            }
            survive *= p;
            if survive < DSPARK_SURVIVE_FLOOR {
                break;
            }
            prefix_cap = i + 1;
        }
        let plan_cap = prefix_cap;
        if plan_cap == 0 {
            return 0;
        }
        // The confidence head is trained on greedy top-1 match and
        // underestimates stochastic block-verify acceptance. Keep a
        // confidence-tiered floor (bounded by the surviving prefix cap) so
        // healthy `d1 >= 0.50` steps never get prematurely truncated to 1-2.
        let min_depth = if calibrated[0] >= 0.72 {
            4.min(plan_cap)
        } else if calibrated[0] >= 0.50 {
            3.min(plan_cap)
        } else if calibrated[0] >= 0.20 {
            1.min(plan_cap)
        } else {
            0
        };
        bf_spec::plan_depth(
            &calibrated[..limit],
            plan_cap,
            self.latency.slope(),
            min_depth,
        )
    }

    /// Alias for [`SpecController::plan_dspark_depth`].
    pub fn plan_depth(&self, confidences: &[f32]) -> usize {
        self.plan_dspark_depth(confidences)
    }

    /// Observe one measured verify cycle for latency-slope tracking.
    pub fn record_latency(&mut self, rows: usize, elapsed_ms: f64) {
        // Cold NVMe misses can add hundreds of milliseconds to a single cycle;
        // ignore those outliers so they do not poison the verify-row slope.
        if rows <= 8 && elapsed_ms > 65.0 {
            return;
        }
        // Sub-millisecond cycles (mock backends or tiny synthetic tests) are
        // dominated by host scheduling jitter; feeding two near-equal row
        // counts with noisy microseconds produces a bogus latency slope and
        // can permanently suppress draft depth. Keep the warm prior instead.
        if elapsed_ms < 1.0 {
            return;
        }
        self.latency.observe_cycle(rows, elapsed_ms);
    }

    /// Update the acceptance-based draft depth after one DSpark verify round.
    ///
    /// DSpark's 3-layer drafter always computes all `block` rows, so a single
    /// stochastic rejection must not collapse the adaptive depth to 1. The
    /// per-depth EMA updates in `record_round` drive `dspark_cur_depth`:
    /// keep the full depth whenever the rolling first-position EMA is healthy
    /// (or any token was accepted), and only step down after sustained
    /// collapses below `0.25` / `0.15`.
    pub fn observe_dspark_round(&mut self, drafted: usize, accepted: usize) {
        let _ = drafted;
        let max_depth = self.config.max_draft_tokens.max(1);
        let ema0 = self.ema.ema().first().copied().unwrap_or(1.0);
        self.dspark_cur_depth = if accepted > 0 || ema0 >= 0.25 {
            max_depth
        } else if ema0 < 0.15 {
            1
        } else {
            2.min(max_depth)
        };
    }

    /// Recommended draft cap for the next DSpark proposal call.
    pub fn recommended_dspark_depth(&self, max_draft: usize) -> usize {
        self.dspark_cur_depth
            .min(max_draft)
            .max(if max_draft > 0 { 1 } else { 0 })
    }

    /// Feed observed draft acceptances into the confidence calibrator.
    pub fn record_calibration(&mut self, raw_confidences: &[f32], used: usize, accepted: usize) {
        if raw_confidences.is_empty() || used == 0 {
            return;
        }
        let raw: Vec<f64> = raw_confidences.iter().map(|&c| c as f64).collect();
        self.calibrator.feed(&raw, used, accepted);
    }

    /// Record a context-copy proposal hit.
    pub fn note_context_copy_hit(&mut self) {
        self.stats.context_copy_hits = self.stats.context_copy_hits.saturating_add(1);
    }

    /// Record a DSpark proposal hit.
    pub fn note_dspark_hit(&mut self) {
        self.stats.dspark_hits = self.stats.dspark_hits.saturating_add(1);
    }

    /// Record one branching tree-verify cycle.
    pub fn note_tree_cycle(&mut self, extra_nodes: u64, rescued: bool) {
        self.stats.tree_cycles = self.stats.tree_cycles.saturating_add(1);
        self.stats.tree_extra_nodes =
            self.stats.tree_extra_nodes.saturating_add(extra_nodes);
        if rescued {
            self.stats.tree_rescues = self.stats.tree_rescues.saturating_add(1);
        }
    }

    /// Verify a linear draft chain with exact greedy or Sun et al. stochastic
    /// block verification.
    pub fn verify_linear(
        &mut self,
        history: &[u32],
        draft_tokens: &[u32],
        draft_probs: Option<&[Vec<f32>]>,
        target_logits: &[Vec<f32>],
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> SpecRoundResult {
        self.verify_linear_full(
            history,
            draft_tokens,
            draft_probs,
            target_logits,
            params,
            rng,
            &[],
            false,
            false,
        )
    }

    /// Alias for [`SpecController::verify_linear`].
    pub fn block_verify_step(
        &mut self,
        history: &[u32],
        draft_tokens: &[u32],
        draft_probs: Option<&[Vec<f32>]>,
        target_logits: &[Vec<f32>],
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> SpecRoundResult {
        self.verify_linear(
            history,
            draft_tokens,
            draft_probs,
            target_logits,
            params,
            rng,
        )
    }

    /// Verify a linear draft chain and record full speculative metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_linear_full(
        &mut self,
        history: &[u32],
        draft_tokens: &[u32],
        draft_probs: Option<&[Vec<f32>]>,
        target_logits: &[Vec<f32>],
        params: &SamplingParams,
        rng: &mut Rng,
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) -> SpecRoundResult {
        let k = draft_tokens.len();
        let greedy = params.temperature <= 0.0 || !params.temperature.is_finite();
        let (accepted, bonus_token) = if greedy {
            verify_linear_greedy(history, draft_tokens, target_logits, params)
        } else {
            verify_linear_stochastic(
                history,
                draft_tokens,
                draft_probs,
                target_logits,
                params,
                rng,
            )
        };
        let accepted_tokens = draft_tokens[..accepted.min(k)].to_vec();
        let rollback = k.saturating_sub(accepted);
        let result = SpecRoundResult {
            draft_tokens: draft_tokens.to_vec(),
            accepted_tokens,
            bonus_token,
            rollback,
            drafted: k,
            accepted: accepted.min(k),
            used_context_copy: from_context_copy,
            used_dspark: from_dspark,
            used_tree: false,
        };
        self.record_round(
            k,
            result.accepted,
            confidences,
            from_context_copy,
            from_dspark,
        );
        result
    }

    /// Verify a linear draft chain using sparse target and draft
    /// distributions, and record full speculative metadata.
    ///
    /// `draft_q` may be `None` for all one-hot (verbatim context-copy)
    /// proposals, or per-position sparse rows mixing DSpark multi-token
    /// distributions with explicit one-hot copied positions.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_linear_sparse_full(
        &mut self,
        draft_tokens: &[u32],
        draft_q: Option<&SparseDraftQ>,
        target_p: &SparseTargetP,
        rng: &mut Rng,
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) -> SpecRoundResult {
        let k = draft_tokens.len();
        let mut uniforms = Vec::with_capacity(k);
        for _ in 0..k {
            uniforms.push(rng.next_f64());
        }
        let bonus_uniform = rng.next_f64();
        let outcome = bf_spec::verify_block_exact_sparse(
            draft_tokens,
            target_p,
            draft_q,
            &uniforms,
            bonus_uniform,
        );
        let accepted = outcome.accepted.min(k);
        let accepted_tokens = draft_tokens[..accepted].to_vec();
        let rollback = k.saturating_sub(accepted);
        let result = SpecRoundResult {
            draft_tokens: draft_tokens.to_vec(),
            accepted_tokens,
            bonus_token: outcome.bonus_token,
            rollback,
            drafted: k,
            accepted,
            used_context_copy: from_context_copy,
            used_dspark: from_dspark,
            used_tree: false,
        };
        self.record_round(
            k,
            result.accepted,
            confidences,
            from_context_copy,
            from_dspark,
        );
        result
    }

    /// Finish a linear verification round whose acceptance decision and bonus
    /// token were produced by a backend-side (GPU-assisted) exact verifier.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_linear_decided(
        &mut self,
        draft_tokens: &[u32],
        accepted: usize,
        bonus_token: u32,
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) -> SpecRoundResult {
        let k = draft_tokens.len();
        let accepted = accepted.min(k);
        let accepted_tokens = draft_tokens[..accepted].to_vec();
        let result = SpecRoundResult {
            draft_tokens: draft_tokens.to_vec(),
            accepted_tokens,
            bonus_token,
            rollback: k.saturating_sub(accepted),
            drafted: k,
            accepted,
            used_context_copy: from_context_copy,
            used_dspark: from_dspark,
            used_tree: false,
        };
        self.record_round(
            k,
            accepted,
            confidences,
            from_context_copy,
            from_dspark,
        );
        result
    }

    /// Verify a linear draft tree token-by-token with exact sparse residual
    /// verification.
    ///
    /// Unlike [`SpecController::verify_linear_sparse_full`], which runs
    /// Sun-2024 coupled block verification, this applies the SpecInfer
    /// sequential residual verifier directly on the tree nodes. For a linear
    /// tree its conditional output distribution at every depth is identical to
    /// the branching-tree verifier, so choosing between the two based on the
    /// tree shape cannot bias the target marginal distribution.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_linear_tree_sparse_full(
        &mut self,
        draft_tokens: &[u32],
        tree: &DraftTree,
        target_p: &SparseTargetP,
        rng: &mut Rng,
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) -> SpecRoundResult {
        let target_refs: Vec<Option<&SparseTargetP>> =
            vec![Some(target_p); tree.num_nodes()];
        let mut uniform = || rng.next_f64();
        let (path, bonus_token) = bf_spec::verify_tree_stochastic_sparse(
            tree,
            &target_refs,
            |_| Vec::new(),
            &mut uniform,
        );
        self.finish_linear_tree_result(
            draft_tokens,
            tree,
            &path,
            bonus_token,
            confidences,
            from_context_copy,
            from_dspark,
        )
    }

    /// Finish a linear-tree verification round whose winning path and bonus
    /// token were produced by a backend-side (GPU-assisted) exact tree
    /// verifier.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_linear_tree_decided(
        &mut self,
        draft_tokens: &[u32],
        tree: &DraftTree,
        path: &[usize],
        bonus_token: u32,
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) -> SpecRoundResult {
        self.finish_linear_tree_result(
            draft_tokens,
            tree,
            path,
            bonus_token,
            confidences,
            from_context_copy,
            from_dspark,
        )
    }

    /// Dense-logit counterpart of
    /// [`SpecController::verify_linear_tree_sparse_full`].
    #[allow(clippy::too_many_arguments)]
    pub fn verify_linear_tree_dense_full(
        &mut self,
        history: &[u32],
        draft_tokens: &[u32],
        tree: &DraftTree,
        target_logits: &[Vec<f32>],
        params: &SamplingParams,
        rng: &mut Rng,
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) -> SpecRoundResult {
        let n = tree.num_nodes();
        let mut target_probs: Vec<Vec<f64>> = Vec::with_capacity(n);
        for node in 0..n {
            let prefix = tree_node_prefix(history, tree, node);
            let row = target_logits.get(node).map(Vec::as_slice).unwrap_or(&[]);
            let probs = logits_to_probs(row, params, &prefix);
            target_probs.push(probs_to_f64(&probs));
        }
        let support = support_target_from_dense_tree(tree, &target_probs);
        let mut uniform = || rng.next_f64();
        let decision = decide_tree_stochastic_from_support(
            tree,
            &support,
            &mut uniform,
        );
        let bonus_token = sample_tree_decision_from_dense_rows(
            &decision,
            &target_probs,
            &mut uniform,
        );
        let path = decision.path;
        self.finish_linear_tree_result(
            draft_tokens,
            tree,
            &path,
            bonus_token,
            confidences,
            from_context_copy,
            from_dspark,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_linear_tree_result(
        &mut self,
        draft_tokens: &[u32],
        tree: &DraftTree,
        path: &[usize],
        bonus_token: u32,
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) -> SpecRoundResult {
        let accepted_tokens: Vec<u32> = path
            .iter()
            .skip(1)
            .filter_map(|&node| tree.tokens.get(node).copied())
            .collect();
        let k = draft_tokens.len();
        let accepted = accepted_tokens.len().min(k);
        let result = SpecRoundResult {
            draft_tokens: draft_tokens.to_vec(),
            accepted_tokens: accepted_tokens[..accepted].to_vec(),
            bonus_token,
            rollback: k.saturating_sub(accepted),
            drafted: k,
            accepted,
            used_context_copy: from_context_copy,
            used_dspark: from_dspark,
            used_tree: true,
        };
        self.record_round(
            k,
            accepted,
            confidences,
            from_context_copy,
            from_dspark,
        );
        result
    }

    /// Verify a branched draft tree with exact greedy or SpecInfer stochastic
    /// residual verification.
    pub fn verify_tree(
        &mut self,
        history: &[u32],
        tree: &DraftTree,
        target_logits: &[Vec<f32>],
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> SpecRoundResult {
        self.verify_tree_full(
            history,
            tree,
            target_logits,
            params,
            rng,
            &[],
            false,
            false,
        )
    }

    /// Alias for [`SpecController::verify_tree`].
    pub fn tree_verify_step(
        &mut self,
        history: &[u32],
        tree: &DraftTree,
        target_logits: &[Vec<f32>],
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> SpecRoundResult {
        self.verify_tree(history, tree, target_logits, params, rng)
    }

    /// Verify a branched draft tree and record full speculative metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_tree_full(
        &mut self,
        history: &[u32],
        tree: &DraftTree,
        target_logits: &[Vec<f32>],
        params: &SamplingParams,
        rng: &mut Rng,
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) -> SpecRoundResult {
        let n = tree.num_nodes();
        if n == 0 {
            let result = SpecRoundResult {
                draft_tokens: Vec::new(),
                accepted_tokens: Vec::new(),
                bonus_token: 0,
                rollback: 0,
                drafted: 0,
                accepted: 0,
                used_context_copy: from_context_copy,
                used_dspark: from_dspark,
                used_tree: true,
            };
            self.record_round(0, 0, confidences, from_context_copy, from_dspark);
            return result;
        }

        let greedy = params.temperature <= 0.0 || !params.temperature.is_finite();
        let (path, bonus_token) = if greedy {
            let mut argmax = Vec::with_capacity(n);
            for node in 0..n {
                let prefix = tree_node_prefix(history, tree, node);
                let row = target_logits.get(node).map(Vec::as_slice).unwrap_or(&[]);
                argmax.push(greedy_token(row, params, &prefix));
            }
            verify_tree_greedy(tree, &argmax)
        } else {
            let mut target_probs: Vec<Vec<f64>> = Vec::with_capacity(n);
            for node in 0..n {
                let prefix = tree_node_prefix(history, tree, node);
                let row = target_logits.get(node).map(Vec::as_slice).unwrap_or(&[]);
                let probs = logits_to_probs(row, params, &prefix);
                target_probs.push(probs_to_f64(&probs));
            }
            let tree_with_q = ensure_tree_branch_q(tree);
            let mut uniform = || rng.next_f64();
            verify_tree_stochastic(
                &tree_with_q,
                |u| target_probs.get(u).cloned().unwrap_or_default(),
                &mut uniform,
            )
        };

        let accepted_tokens: Vec<u32> = path
            .iter()
            .skip(1)
            .filter_map(|&node| tree.tokens.get(node).copied())
            .collect();
        let drafted = n.saturating_sub(1);
        let accepted = accepted_tokens.len();
        let rollback = drafted.saturating_sub(accepted);
        let result = SpecRoundResult {
            draft_tokens: tree.linear_drafts(),
            accepted_tokens,
            bonus_token,
            rollback,
            drafted,
            accepted,
            used_context_copy: from_context_copy,
            used_dspark: from_dspark,
            used_tree: true,
        };
        self.record_round(
            drafted,
            accepted,
            confidences,
            from_context_copy,
            from_dspark,
        );
        result
    }

    /// Record one speculative round's draft/accept counts and optional
    /// confidence observations into the aggregate statistics and depth EMA.
    pub fn record_round(
        &mut self,
        drafted: usize,
        accepted: usize,
        confidences: &[f32],
        from_context_copy: bool,
        from_dspark: bool,
    ) {
        self.stats.total_rounds = self.stats.total_rounds.saturating_add(1);
        self.stats.total_drafted = self.stats.total_drafted.saturating_add(drafted as u64);
        self.stats.total_accepted = self.stats.total_accepted.saturating_add(accepted as u64);
        if from_context_copy && drafted > 0 {
            self.stats.context_copy_hits = self.stats.context_copy_hits.saturating_add(1);
        }
        if from_dspark && drafted > 0 {
            self.stats.dspark_hits = self.stats.dspark_hits.saturating_add(1);
        }
        if !confidences.is_empty() && drafted > 0 {
            self.record_calibration(confidences, drafted, accepted);
        }
        let _ = self.ema.observe(drafted, accepted);
    }

    /// Run one complete model-agnostic speculative round.
    ///
    /// The context-copy fast path is attempted first when enabled; otherwise
    /// `draft_step` supplies drafts and DSpark depth planning trims them by
    /// calibrated confidence. Target verification then uses linear block
    /// verification or tree verification when a branched tree is supplied.
    pub fn run_round<D: DraftStep, V: VerifyStep>(
        &mut self,
        draft_step: &mut D,
        verify_step: &mut V,
        history: &[u32],
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<SpecRoundResult> {
        if !self.config.enabled {
            let logits = verify_step.verify(history, &[])?;
            let row = logits.first().map(Vec::as_slice).unwrap_or(&[]);
            let (bonus, _) = crate::sampling::sample_token(row, params, history, rng);
            return Ok(SpecRoundResult {
                draft_tokens: Vec::new(),
                accepted_tokens: Vec::new(),
                bonus_token: bonus,
                rollback: 0,
                drafted: 0,
                accepted: 0,
                used_context_copy: false,
                used_dspark: false,
                used_tree: false,
            });
        }

        let max_draft = self.config.max_draft_tokens;
        let mut from_context_copy = false;
        let mut from_dspark = false;

        let mut proposal = DraftProposal::default();
        if self.config.use_context_copy {
            let drafts = self.propose_context_copy(history, max_draft);
            if !drafts.is_empty() {
                from_context_copy = true;
                proposal = DraftProposal::new(drafts);
            }
        }
        if !from_context_copy {
            let drafted = draft_step.propose(history, max_draft)?;
            if !drafted.tokens.is_empty() {
                from_dspark = true;
                proposal = drafted;
            }
        }

        let mut tokens = proposal.tokens;
        let mut probs = proposal.probs;
        let mut confidences = proposal.confidences;
        let tree = proposal.tree;
        if tokens.is_empty()
            && let Some(tree_ref) = tree.as_ref()
        {
            tokens = tree_ref.linear_drafts();
        }

        let cap = max_draft.min(tokens.len());
        tokens.truncate(cap);
        probs.truncate(cap);
        if !confidences.is_empty() {
            let depth = self.plan_dspark_depth(&confidences).min(cap);
            tokens.truncate(depth);
            probs.truncate(depth);
            confidences.truncate(depth);
        }

        if let Some(tree) = tree
            && self.config.use_tree_verify
            && !tree.is_linear()
        {
            let target = verify_step.verify_tree(history, &tree)?;
            return Ok(self.verify_tree_full(
                history,
                &tree,
                &target,
                params,
                rng,
                &confidences,
                from_context_copy,
                from_dspark,
            ));
        }

        let draft_probs = if !probs.is_empty() && probs.len() >= tokens.len() {
            Some(probs.as_slice())
        } else {
            None
        };
        let target = verify_step.verify(history, &tokens)?;
        Ok(self.verify_linear_full(
            history,
            &tokens,
            draft_probs,
            &target,
            params,
            rng,
            &confidences,
            from_context_copy,
            from_dspark,
        ))
    }
}

pub(crate) fn probs_to_f64(probs: &[f32]) -> Vec<f64> {
    if probs.is_empty() {
        return Vec::new();
    }
    let sum: f64 = probs
        .iter()
        .map(|&p| if p.is_finite() && p > 0.0 { p as f64 } else { 0.0 })
        .sum();
    if sum <= 0.0 || !sum.is_finite() {
        return vec![1.0 / probs.len() as f64; probs.len()];
    }
    probs
        .iter()
        .map(|&p| {
            let p = if p.is_finite() && p > 0.0 {
                p as f64
            } else {
                0.0
            };
            p / sum
        })
        .collect()
}

fn greedy_token(row: &[f32], params: &SamplingParams, history: &[u32]) -> u32 {
    if row.is_empty() {
        return 0;
    }
    if params.temperature <= 0.0 || !params.temperature.is_finite() {
        let probs = logits_to_probs(row, params, history);
        let mut best = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &p) in probs.iter().enumerate() {
            if i == 0 || p > best_val {
                best_val = p;
                best = i;
            }
        }
        best as u32
    } else {
        sample_greedy(row)
    }
}

fn verify_linear_greedy(
    history: &[u32],
    draft_tokens: &[u32],
    target_logits: &[Vec<f32>],
    params: &SamplingParams,
) -> (usize, u32) {
    let k = draft_tokens.len();
    let mut prefix = history.to_vec();
    for i in 0..=k {
        let row = target_logits.get(i).map(Vec::as_slice).unwrap_or(&[]);
        let pred = greedy_token(row, params, &prefix);
        if i == k {
            return (k, pred);
        }
        if pred == draft_tokens[i] {
            prefix.push(draft_tokens[i]);
        } else {
            return (i, pred);
        }
    }
    (k, greedy_token(&[], params, &prefix))
}

fn verify_linear_stochastic(
    history: &[u32],
    draft_tokens: &[u32],
    draft_probs: Option<&[Vec<f32>]>,
    target_logits: &[Vec<f32>],
    params: &SamplingParams,
    rng: &mut Rng,
) -> (usize, u32) {
    let k = draft_tokens.len();
    let penalty_noop = !params.repetition_penalty.is_finite()
        || params.repetition_penalty <= 0.0
        || (params.repetition_penalty - 1.0).abs() <= f32::EPSILON;
    let mut prefix = if penalty_noop {
        Vec::new()
    } else {
        history.to_vec()
    };
    let mut target_rows: Vec<Vec<f64>> = Vec::with_capacity(k + 1);
    for i in 0..=k {
        let row = target_logits.get(i).map(Vec::as_slice).unwrap_or(&[]);
        let probs = logits_to_probs(row, params, &prefix);
        target_rows.push(probs_to_f64(&probs));
        if i < k && !penalty_noop {
            prefix.push(draft_tokens[i]);
        }
    }

    let q_rows: Option<Vec<Vec<f64>>> = draft_probs.map(|rows| {
        (0..k)
            .map(|i| {
                rows.get(i)
                    .map(|row| probs_to_f64(row))
                    .unwrap_or_default()
            })
            .collect()
    });
    let q_refs: Option<Vec<&[f64]>> = q_rows
        .as_ref()
        .map(|rows| rows.iter().map(Vec::as_slice).collect());
    let q_valid = q_refs
        .as_ref()
        .is_some_and(|rows| rows.len() == k && rows.iter().all(|row| !row.is_empty()));
    let q_arg = if q_valid {
        q_refs.as_deref()
    } else {
        None
    };
    // Reuse the already-computed dense target probabilities: evaluate only
    // the proposal support (plus drafted token) for the exact support-only
    // decision, then sample from the single winning row's already-computed
    // probabilities/residual without recomputing any softmax.
    let dense_q_rows: Option<&[Vec<f64>]> = if q_valid {
        q_rows.as_deref()
    } else {
        None
    };
    let sparse_q: Option<SparseDraftQ> = dense_q_rows.map(|rows| {
        let mut ids_rows = Vec::with_capacity(rows.len());
        let mut probs_rows = Vec::with_capacity(rows.len());
        for row in rows {
            let mut ids = Vec::new();
            let mut probs = Vec::new();
            for (tok, &p) in row.iter().enumerate() {
                if p.is_finite() && p > 0.0 {
                    ids.push(tok as u32);
                    probs.push(p);
                }
            }
            ids_rows.push(ids);
            probs_rows.push(probs);
        }
        SparseDraftQ::new(ids_rows, probs_rows)
    });
    let support = support_target_from_dense_rows(
        draft_tokens,
        &target_rows,
        sparse_q.as_ref(),
    );

    let mut uniforms = Vec::with_capacity(k);
    for _ in 0..k {
        uniforms.push(rng.next_f64());
    }
    let bonus_uniform = rng.next_f64();
    let decision = verify_block_exact_from_support(
        draft_tokens,
        sparse_q.as_ref(),
        &support,
        &uniforms,
    );
    let _ = q_arg;
    let bonus_token = sample_block_decision_from_dense_rows(
        draft_tokens,
        &target_rows,
        dense_q_rows,
        &decision,
        bonus_uniform,
    );
    (decision.accepted.min(k), bonus_token)
}

fn support_target_from_dense_rows(
    draft_tokens: &[u32],
    target_rows: &[Vec<f64>],
    draft_q: Option<&SparseDraftQ>,
) -> SupportTargetP {
    let k = draft_tokens.len();
    let mut ids_rows = Vec::with_capacity(k);
    let mut probs_rows = Vec::with_capacity(k);
    for j in 0..k {
        let mut ids: Vec<u32> = Vec::new();
        if let Some(q) = draft_q
            && let Some(q_ids) = q.ids.get(j)
        {
            ids.extend_from_slice(q_ids);
        }
        ids.push(draft_tokens[j]);
        ids.sort_unstable();
        ids.dedup();
        let p_row = target_rows.get(j).map(Vec::as_slice).unwrap_or(&[]);
        let probs: Vec<f64> = ids
            .iter()
            .map(|&id| p_row.get(id as usize).copied().unwrap_or(0.0))
            .collect();
        ids_rows.push(ids);
        probs_rows.push(probs);
    }
    SupportTargetP::new(ids_rows, probs_rows)
}

fn sample_dense_categorical(probs: &[f64], uniform: f64) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let sum: f64 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let mut best = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, &p) in probs.iter().enumerate() {
            if p > best_val {
                best_val = p;
                best = i;
            }
        }
        return best as u32;
    }
    let mut cdf = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p / sum;
        if uniform < cdf {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

fn sample_block_decision_from_dense_rows(
    draft_tokens: &[u32],
    target_rows: &[Vec<f64>],
    draft_q: Option<&[Vec<f64>]>,
    decision: &BlockVerifyDecision,
    uniform: f64,
) -> u32 {
    let k = draft_tokens.len();
    if decision.is_bonus {
        let row = target_rows
            .get(k)
            .or_else(|| target_rows.last())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        return sample_dense_categorical(row, uniform);
    }
    let row_idx = decision.sample_row;
    if decision.residual_mass > 0.0 {
        let p_row = target_rows
            .get(row_idx)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let q_row = draft_q.and_then(|rows| rows.get(row_idx).map(Vec::as_slice));
        let e = if decision.eta_at_row.is_finite() && decision.eta_at_row > 0.0 {
            decision.eta_at_row.min(1.0)
        } else {
            0.0
        };
        let mut weights = vec![0.0f64; p_row.len()];
        for v in 0..p_row.len() {
            let pv = if p_row[v].is_finite() && p_row[v] > 0.0 {
                p_row[v]
            } else {
                0.0
            };
            let qv = if let Some(q) = q_row {
                let raw = q.get(v).copied().unwrap_or(0.0);
                if raw.is_finite() && raw > 0.0 {
                    raw
                } else {
                    0.0
                }
            } else if v == draft_tokens[row_idx] as usize {
                1.0
            } else {
                0.0
            };
            let diff = e * pv - qv;
            if diff > 0.0 {
                weights[v] = diff;
            }
        }
        return sample_dense_categorical(&weights, uniform);
    }
    let p_row = target_rows
        .get(row_idx)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    sample_dense_categorical(p_row, uniform)
}

fn support_target_from_dense_tree(
    tree: &DraftTree,
    target_rows: &[Vec<f64>],
) -> SupportTargetP {
    let n = tree.num_nodes();
    let mut ids_rows = Vec::with_capacity(n);
    let mut probs_rows = Vec::with_capacity(n);
    for u in 0..n {
        let mut ids: Vec<u32> = Vec::new();
        let has_children = tree
            .children
            .get(u)
            .is_some_and(|children| !children.is_empty());
        if has_children
            && let Some((q_ids, _)) =
                tree.branch_q.get(u).and_then(|b| b.as_ref())
        {
            ids.extend_from_slice(q_ids);
            if let Some(children) = tree.children.get(u) {
                for &c in children {
                    if let Some(&tok) = tree.tokens.get(c) {
                        ids.push(tok);
                    }
                }
            }
        }
        ids.sort_unstable();
        ids.dedup();
        let p_row = target_rows.get(u).map(Vec::as_slice).unwrap_or(&[]);
        let probs: Vec<f64> = ids
            .iter()
            .map(|&id| p_row.get(id as usize).copied().unwrap_or(0.0))
            .collect();
        ids_rows.push(ids);
        probs_rows.push(probs);
    }
    SupportTargetP::new(ids_rows, probs_rows)
}

fn sample_dense_categorical_rng(
    probs: &[f64],
    rng_uniform: &mut impl FnMut() -> f64,
) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let sum: f64 = probs.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let mut best = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, &p) in probs.iter().enumerate() {
            if p > best_val {
                best_val = p;
                best = i;
            }
        }
        return best as u32;
    }
    let u = rng_uniform();
    let mut cdf = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p / sum;
        if u < cdf {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

fn sample_tree_decision_from_dense_rows(
    decision: &TreeSupportDecision,
    target_rows: &[Vec<f64>],
    rng_uniform: &mut impl FnMut() -> f64,
) -> u32 {
    let row = target_rows
        .get(decision.sample_row)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if decision.is_bonus || decision.q_row_to_subtract.is_empty() {
        return sample_dense_categorical_rng(row, rng_uniform);
    }
    let mut weights = vec![0.0f64; row.len()];
    for (v, slot) in weights.iter_mut().enumerate() {
        let p = if row[v].is_finite() && row[v] > 0.0 {
            row[v]
        } else {
            0.0
        };
        let q = match decision
            .q_row_to_subtract
            .binary_search_by_key(&(v as u32), |&(id, _)| id)
        {
            Ok(idx) => decision.q_row_to_subtract[idx].1,
            Err(_) => 0.0,
        };
        let w = decision.eta * p - q;
        if w > 0.0 {
            *slot = w;
        }
    }
    sample_dense_categorical_rng(&weights, rng_uniform)
}

fn tree_node_prefix(history: &[u32], tree: &DraftTree, node: usize) -> Vec<u32> {
    let path = tree.ancestors(node);
    let mut prefix = history.to_vec();
    let history_has_root = tree.tokens.first().copied() == history.last().copied();
    if history_has_root && path.first() == Some(&0) {
        prefix.pop();
    }
    for idx in path {
        if let Some(&tok) = tree.tokens.get(idx) {
            prefix.push(tok);
        }
    }
    prefix
}

fn ensure_tree_branch_q(tree: &DraftTree) -> DraftTree {
    let n = tree.num_nodes();
    let has_any = tree.branch_q.iter().take(n).any(|b| b.is_some());
    if has_any {
        return tree.clone();
    }
    let mut out = tree.clone();
    if out.branch_q.len() < n {
        out.branch_q.resize(n, None);
    }
    for u in 0..n {
        let children = &out.children[u];
        if children.is_empty() {
            out.branch_q[u] = None;
            continue;
        }
        let ids: Vec<u32> = children
            .iter()
            .filter_map(|&c| out.tokens.get(c).copied())
            .collect();
        if ids.is_empty() {
            out.branch_q[u] = None;
            continue;
        }
        let p = if ids.len() == 1 {
            1.0
        } else {
            1.0 / ids.len() as f64
        };
        out.branch_q[u] = Some((ids.clone(), vec![p; ids.len()]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::Rng;

    const VOCAB: u32 = 16;

    fn target_next(history: &[u32]) -> u32 {
        if history.is_empty() {
            return 1;
        }
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for (i, &t) in history.iter().enumerate() {
            h ^= (t as u64).wrapping_add(i as u64 * 17).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = h.rotate_left(13).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        (h % VOCAB as u64) as u32
    }

    fn target_logits(history: &[u32]) -> Vec<f32> {
        let next = target_next(history) as usize;
        let mut row = vec![-4.0f32; VOCAB as usize];
        row[next] = 4.0;
        row
    }

    fn run_nonspec(prompt: &[u32], steps: usize) -> Vec<u32> {
        let mut history = prompt.to_vec();
        let mut out = Vec::new();
        for _ in 0..steps {
            let row = target_logits(&history);
            let tok = sample_greedy(&row);
            history.push(tok);
            out.push(tok);
        }
        out
    }

    struct PartialDraft;
    impl DraftStep for PartialDraft {
        fn propose(&mut self, history: &[u32], max_draft: usize) -> Result<DraftProposal> {
            let mut h = history.to_vec();
            let mut tokens = Vec::new();
            for pos in 0..max_draft {
                let mut tok = target_next(&h);
                if pos == 2 {
                    tok = (tok + 3) % VOCAB;
                }
                tokens.push(tok);
                h.push(tok);
            }
            Ok(DraftProposal::new(tokens))
        }
    }

    struct TargetVerify;
    impl VerifyStep for TargetVerify {
        fn verify(&mut self, history: &[u32], draft_tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
            let mut h = history.to_vec();
            let mut rows = Vec::with_capacity(draft_tokens.len() + 1);
            rows.push(target_logits(&h));
            for &tok in draft_tokens {
                h.push(tok);
                rows.push(target_logits(&h));
            }
            Ok(rows)
        }
    }

    #[test]
    fn linear_spec_greedy_matches_nonspec_over_40_tokens() {
        let prompt = vec![3, 1, 4, 1, 5];
        let expected = run_nonspec(&prompt, 40);
        let mut ctrl = SpecController::with_defaults();
        let params = SamplingParams::default();
        let mut rng = Rng::new(1);
        let mut history = prompt.clone();
        let mut generated = Vec::new();
        let mut draft = PartialDraft;
        let mut verify = TargetVerify;
        while generated.len() < expected.len() {
            let res = ctrl
                .run_round(&mut draft, &mut verify, &history, &params, &mut rng)
                .unwrap();
            for tok in res.emitted_tokens() {
                if generated.len() >= expected.len() {
                    break;
                }
                history.push(tok);
                generated.push(tok);
            }
        }
        assert_eq!(generated, expected);
        assert!(ctrl.stats().total_rounds > 0);
        assert!(ctrl.stats().total_accepted > 0);
        assert!(ctrl.stats().dspark_hits > 0);
        assert!(ctrl.stats().acceptance_rate() > 0.0);
    }

    #[test]
    fn partial_rejection_reports_rollback_and_acceptance_stats() {
        let mut ctrl = SpecController::new(SpecConfig {
            confidence_threshold: 0.0,
            ..SpecConfig::default()
        });
        let history = vec![1, 2, 3, 4];
        let drafts = vec![target_next(&history), target_next(&[1, 2, 3, 4, 0])];
        let mut h = history.clone();
        let mut logits = vec![target_logits(&h)];
        for &t in &drafts {
            h.push(t);
            logits.push(target_logits(&h));
        }
        let params = SamplingParams::default();
        let mut rng = Rng::new(9);
        let res = ctrl.verify_linear(&history, &drafts, None, &logits, &params, &mut rng);
        assert!(res.accepted <= 2);
        assert_eq!(res.drafted, 2);
        assert_eq!(res.rollback, 2 - res.accepted);
        assert_eq!(res.accepted_tokens, drafts[..res.accepted].to_vec());
        assert_eq!(ctrl.stats().total_rounds, 1);
        assert_eq!(ctrl.stats().total_drafted, 2);
        assert_eq!(ctrl.stats().total_accepted, res.accepted as u64);
        assert!((ctrl.stats().mean_accepted_per_round() - res.accepted as f64).abs() < 1e-12);

        // A guaranteed mismatch at position 0 must reject everything.
        let bad = vec![(target_next(&history) + 1) % VOCAB];
        let mut logits_bad = vec![target_logits(&history)];
        let mut h_bad = history.clone();
        h_bad.push(bad[0]);
        logits_bad.push(target_logits(&h_bad));
        let res_bad = ctrl.verify_linear(&history, &bad, None, &logits_bad, &params, &mut rng);
        assert_eq!(res_bad.accepted, 0);
        assert_eq!(res_bad.rollback, 1);
        assert_eq!(res_bad.bonus_token, target_next(&history));
        assert_eq!(ctrl.stats().total_rounds, 2);
    }

    #[test]
    fn context_copy_fast_path_and_exact_greedy_match() {
        // Periodic target: token at position i is cycle[i % 8].
        let cycle = [2u32, 5, 7, 11, 13, 3, 9, 4];
        let target_for = |history: &[u32]| -> Vec<f32> {
            let next = cycle[history.len() % cycle.len()] as usize;
            let mut row = vec![-5.0f32; VOCAB as usize];
            row[next] = 5.0;
            row
        };
        let mut prompt = Vec::new();
        for i in 0..24 {
            prompt.push(cycle[i % cycle.len()]);
        }
        let mut expected = prompt.clone();
        let mut hist = prompt.clone();
        for _ in 0..40 {
            let tok = sample_greedy(&target_for(&hist));
            hist.push(tok);
            expected.push(tok);
        }

        let mut ctrl = SpecController::new(SpecConfig {
            max_draft_tokens: 4,
            use_context_copy: true,
            use_tree_verify: true,
            confidence_threshold: 0.0,
            enabled: true,
        });
        ctrl.ingest_context(&prompt);
        let params = SamplingParams::default();
        let mut rng = Rng::new(3);
        let mut history = prompt.clone();
        let mut generated = Vec::new();

        struct FailDraft;
        impl DraftStep for FailDraft {
            fn propose(&mut self, _history: &[u32], _max: usize) -> Result<DraftProposal> {
                Ok(DraftProposal::new(vec![0, 0, 0, 0]))
            }
        }
        struct CycleVerify;
        impl VerifyStep for CycleVerify {
            fn verify(&mut self, history: &[u32], drafts: &[u32]) -> Result<Vec<Vec<f32>>> {
                let cycle = [2u32, 5, 7, 11, 13, 3, 9, 4];
                let mut h = history.to_vec();
                let mut rows = Vec::with_capacity(drafts.len() + 1);
                let row_for = |hist: &[u32]| -> Vec<f32> {
                    let next = cycle[hist.len() % cycle.len()] as usize;
                    let mut row = vec![-5.0f32; VOCAB as usize];
                    row[next] = 5.0;
                    row
                };
                rows.push(row_for(&h));
                for &t in drafts {
                    h.push(t);
                    rows.push(row_for(&h));
                }
                Ok(rows)
            }
        }

        let mut draft = FailDraft;
        let mut verify = CycleVerify;
        while generated.len() < 40 {
            let res = ctrl
                .run_round(&mut draft, &mut verify, &history, &params, &mut rng)
                .unwrap();
            assert!(res.used_context_copy, "expected context copy hit: {res:?}");
            for tok in res.emitted_tokens() {
                if generated.len() >= 40 {
                    break;
                }
                history.push(tok);
                generated.push(tok);
                ctrl.ingest_context(&[tok]);
            }
        }
        assert_eq!(&history, &expected);
        assert!(ctrl.stats().context_copy_hits > 0);
        assert!(ctrl.stats().mean_accepted_per_round() >= 3.0);
    }

    #[test]
    fn tree_greedy_matches_nonspec_over_40_tokens() {
        let prompt = vec![7, 8, 9, 10];
        let expected = run_nonspec(&prompt, 40);
        let mut ctrl = SpecController::with_defaults();
        let params = SamplingParams::default();
        let mut rng = Rng::new(11);
        let mut history = prompt.clone();
        let mut generated = Vec::new();
        while generated.len() < expected.len() {
            let anchor = *history.last().unwrap();
            let true_next = target_next(&history);
            let wrong = (true_next + 1) % VOCAB;
            let next2 = target_next(&[history.as_slice(), &[true_next]].concat());
            // Root 0 (anchor) -> child 1 (correct) and child 2 (wrong);
            // child 1 -> child 3 (next correct token).
            let tree = DraftTree::new(
                vec![anchor, true_next, wrong, next2],
                vec![-1, 0, 0, 1],
                vec![0, 1, 1, 2],
                vec![vec![1, 2], vec![3], vec![], vec![]],
            );
            let mut logits = Vec::new();
            for node in 0..tree.num_nodes() {
                let path = tree.ancestors(node);
                let mut h = history.clone();
                h.pop(); // remove anchor; root node 0 is the anchor
                for idx in path {
                    h.push(tree.tokens[idx]);
                }
                logits.push(target_logits(&h));
            }
            let res = ctrl.verify_tree(&history, &tree, &logits, &params, &mut rng);
            assert!(res.used_tree);
            for tok in res.emitted_tokens() {
                if generated.len() >= expected.len() {
                    break;
                }
                history.push(tok);
                generated.push(tok);
            }
        }
        assert_eq!(generated, expected);
        assert!(ctrl.stats().total_accepted > 0);
    }

    #[test]
    fn tree_stochastic_verification_returns_target_support() {
        let anchor = 1u32;
        let history = vec![anchor];
        let child = target_next(&history);
        let tree = build_linear_tree_with_probs(anchor, &[child], None);
        let logits = vec![target_logits(&history), target_logits(&[anchor, child])];
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            seed: Some(5),
            ..SamplingParams::default()
        };
        let mut ctrl = SpecController::with_defaults();
        let mut rng = Rng::new(5);
        let res = ctrl.verify_tree(&history, &tree, &logits, &params, &mut rng);
        assert!(res.accepted <= 1);
        assert!(res.bonus_token < VOCAB);
    }

    #[test]
    fn confidence_planning_and_calibration_update_depth() {
        let mut ctrl = SpecController::new(SpecConfig {
            max_draft_tokens: 4,
            confidence_threshold: 0.0,
            ..SpecConfig::default()
        });
        let high = ctrl.plan_dspark_depth(&[0.97, 0.96, 0.95, 0.93]);
        assert_eq!(high, 4);
        let low = ctrl.plan_dspark_depth(&[0.05, 0.20, 0.20, 0.20]);
        assert_eq!(low, 0);
        // Genuinely low first-position confidence (< 0.20) is trimmed to zero.
        assert_eq!(ctrl.plan_dspark_depth(&[0.10, 0.20, 0.20, 0.20]), 0);
        // A confident first draft survives the floor and plans at least d=1.
        assert_eq!(ctrl.plan_dspark_depth(&[0.25, 0.10, 0.10, 0.10]), 1);

        let strict = SpecController::new(SpecConfig {
            max_draft_tokens: 4,
            confidence_threshold: 0.8,
            ..SpecConfig::default()
        });
        assert_eq!(strict.plan_dspark_depth(&[0.9, 0.5, 0.9, 0.9]), 1);
        assert_eq!(strict.plan_dspark_depth(&[0.5, 0.9, 0.9, 0.9]), 0);

        // Calibration should adapt downward after observed rejections.
        for _ in 0..20 {
            ctrl.record_calibration(&[0.8, 0.8, 0.8, 0.8], 4, 0);
        }
        let calibrated = ctrl.calibrator().probability(0.8);
        assert!(calibrated < 0.3, "calibrated={calibrated}");
        assert!(ctrl.plan_dspark_depth(&[0.8, 0.8, 0.8, 0.8]) <= high);
    }

    #[test]
    fn default_max_draft_tokens_matches_dspark_block_size_five() {
        assert_eq!(SpecConfig::default().max_draft_tokens, 5);
    }

    #[test]
    fn acceptance_depth_controller_tracks_and_recovers_depth() {
        let mut ctrl = SpecController::new(SpecConfig {
            max_draft_tokens: 5,
            confidence_threshold: 0.0,
            ..SpecConfig::default()
        });
        assert_eq!(ctrl.recommended_dspark_depth(5), 5);
        assert_eq!(ctrl.recommended_dspark_depth(3), 3);
        assert_eq!(ctrl.recommended_dspark_depth(0), 0);

        // A single rejection must not collapse depth to 1: the rolling EMA
        // stays healthy and DSpark keeps filling its 5-row block.
        ctrl.ema.observe(5, 0);
        ctrl.observe_dspark_round(5, 0);
        assert_eq!(ctrl.recommended_dspark_depth(5), 5);
        assert_eq!(ctrl.plan_dspark_depth(&[0.95, 0.95, 0.95, 0.95, 0.95]), 5);

        // Sustained rejections shrink the EMA below 0.25 -> depth 2.
        for _ in 0..6 {
            ctrl.ema.observe(5, 0);
        }
        ctrl.observe_dspark_round(5, 0);
        let ema0 = ctrl.ema().ema()[0];
        assert!((0.15..0.25).contains(&ema0), "ema0={ema0}");
        assert_eq!(ctrl.recommended_dspark_depth(5), 2);
        assert_eq!(ctrl.plan_dspark_depth(&[0.95, 0.95, 0.95, 0.95, 0.95]), 2);

        // A true EMA collapse below 0.15 steps down to depth 1.
        for _ in 0..3 {
            ctrl.ema.observe(5, 0);
        }
        ctrl.observe_dspark_round(5, 0);
        let ema0 = ctrl.ema().ema()[0];
        assert!(ema0 < 0.15, "ema0={ema0}");
        assert_eq!(ctrl.recommended_dspark_depth(5), 1);

        // Any acceptance recovers immediately back to full depth.
        ctrl.observe_dspark_round(5, 1);
        assert_eq!(ctrl.recommended_dspark_depth(5), 5);
        assert_eq!(ctrl.plan_dspark_depth(&[0.95, 0.95, 0.95, 0.95, 0.95]), 5);
    }

    #[test]
    fn plan_dspark_depth_evaluates_low_survival_tail() {
        let mut ctrl = SpecController::new(SpecConfig {
            max_draft_tokens: 5,
            confidence_threshold: 0.0,
            ..SpecConfig::default()
        });
        // p = 0.65 gives 0.65^5 = 0.116, which the old 0.15 survival cliff
        // cut off before Algorithm 1 could score d = 5.
        for _ in 0..200 {
            ctrl.latency_mut().observe_pair(1.0, 0.01);
        }
        assert_eq!(
            ctrl.plan_dspark_depth(&[0.65, 0.65, 0.65, 0.65, 0.65]),
            5
        );
    }

    #[test]
    fn cold_miss_latency_spike_does_not_disable_dspark_depth() {
        let mut ctrl = SpecController::new(SpecConfig {
            max_draft_tokens: 5,
            confidence_threshold: 0.0,
            ..SpecConfig::default()
        });
        ctrl.record_latency(1, 26.5);
        let slope_before = ctrl.latency().slope();
        let obs_before = ctrl.latency().observations();
        ctrl.record_latency(5, 300.0);
        // The 300 ms cold-miss outlier is ignored and leaves the estimator untouched.
        assert_eq!(ctrl.latency().observations(), obs_before);
        // 1-2 miss cycles in the 65-80 ms band are filtered as well.
        ctrl.record_latency(5, 70.0);
        assert_eq!(ctrl.latency().observations(), obs_before);
        assert!(
            (ctrl.latency().slope() - slope_before).abs() < 1e-12,
            "slope={}",
            ctrl.latency().slope()
        );
        let high = ctrl.plan_dspark_depth(&[0.95, 0.95, 0.95, 0.95, 0.95]);
        assert_eq!(high, 5, "warm high-confidence depth should stay full");
        let moderate = ctrl.plan_dspark_depth(&[0.30, 0.20, 0.20, 0.20, 0.20]);
        assert!(
            moderate >= 1,
            "confident first draft must never plan depth 0, got {moderate}"
        );
    }

    #[test]
    fn plan_dspark_depth_keeps_tail_on_live_t04_profile() {
        let ctrl = SpecController::new(SpecConfig {
            max_draft_tokens: 5,
            confidence_threshold: 0.0,
            ..SpecConfig::default()
        });
        assert!((ctrl.latency().slope() - 0.045).abs() < 1e-12);
        let depth = ctrl.plan_dspark_depth(&[0.74, 0.65, 0.58, 0.52, 0.48]);
        assert!(
            depth >= 4,
            "live T04-like profile must keep d2..d5 alive, got {depth}"
        );
        // At the lower marginal cost slope, the exact live T04 conditional
        // acceptance rates (d1..d5 = 73.9/76.0/84.2/89.2/89.5%) plan full d=5.
        assert_eq!(
            ctrl.plan_dspark_depth(&[0.74, 0.76, 0.84, 0.89, 0.89]),
            5
        );
    }

    #[test]
    fn plan_dspark_depth_trims_low_confidence_profile_to_zero() {
        let ctrl = SpecController::new(SpecConfig {
            max_draft_tokens: 5,
            confidence_threshold: 0.0,
            ..SpecConfig::default()
        });
        assert_eq!(ctrl.plan_dspark_depth(&[0.10; 5]), 0);
    }

    #[test]
    fn linear_tree_builder_and_stochastic_linear_verify() {
        let tree = build_linear_tree(5, &[6, 7, 8]);
        assert!(tree.is_linear());
        assert_eq!(tree.tokens, vec![5, 6, 7, 8]);
        assert_eq!(tree.ancestors(3), vec![0, 1, 2, 3]);
        let tree_q = build_linear_tree_with_probs(5, &[6, 7], None);
        assert!(tree_q.branch_q[0].is_some());
        assert!(tree_q.branch_q[2].is_none());

        let mut ctrl = SpecController::with_defaults();
        let history = vec![1, 2];
        let logits = vec![
            target_logits(&history),
            target_logits(&[1, 2, 3]),
        ];
        let params = SamplingParams {
            temperature: 1.0,
            seed: Some(4),
            ..SamplingParams::default()
        };
        let mut rng = Rng::new(4);
        let res = ctrl.verify_linear(&history, &[3], None, &logits, &params, &mut rng);
        assert!(res.accepted <= 1);
        assert!(res.bonus_token < VOCAB);
    }

    #[test]
    fn verify_linear_tree_sparse_full_matches_dense() {
        let params = sparse_test_params();
        let history = vec![3, 9, 1, 6, 12];
        let drafts = sparse_draft_tokens(&history, 4);
        let logits = sparse_target_logits(&history, &drafts);
        let target_p = sparse_target_from_logits(&history, &drafts, &logits, &params);
        let mut sparse_q = SparseDraftQ::default();
        let mut dense_q = Vec::with_capacity(drafts.len());
        for (pos, &draft) in drafts.iter().enumerate() {
            let (ids, probs) = dspark_q_row(draft, pos);
            sparse_q.ids.push(ids.clone());
            sparse_q.probs.push(probs.clone());
            dense_q.push(dense_from_sparse_q(&ids, &probs));
        }
        let anchor = *history.last().unwrap();
        let dense_tree =
            build_linear_tree_with_probs(anchor, &drafts, Some(&dense_q));
        let mut sparse_tree = build_linear_tree(anchor, &drafts);
        for (row, (ids, probs)) in sparse_q
            .ids
            .iter()
            .zip(sparse_q.probs.iter())
            .enumerate()
        {
            let total: f64 = probs.iter().sum();
            sparse_tree.branch_q[row] = Some((
                ids.clone(),
                probs.iter().map(|&p| p / total).collect(),
            ));
        }
        assert!(sparse_tree.is_linear());
        let confidences = vec![0.96, 0.92, 0.88, 0.84];
        let mut saw_partial = false;
        for seed in [1u64, 4, 7, 13, 29] {
            let mut sparse_ctrl = SpecController::new(sparse_test_config());
            let mut dense_ctrl = SpecController::new(sparse_test_config());
            let mut sparse_rng = Rng::new(seed);
            let mut dense_rng = Rng::new(seed);
            let sparse = sparse_ctrl.verify_linear_tree_sparse_full(
                &drafts,
                &sparse_tree,
                &target_p,
                &mut sparse_rng,
                &confidences,
                false,
                true,
            );
            let dense = dense_ctrl.verify_linear_tree_dense_full(
                &history,
                &drafts,
                &dense_tree,
                &logits,
                &params,
                &mut dense_rng,
                &confidences,
                false,
                true,
            );
            assert_eq!(sparse, dense, "seed={seed}");
            assert!(sparse.used_tree, "seed={seed}");
            assert_eq!(sparse_ctrl.stats(), dense_ctrl.stats(), "seed={seed}");
            saw_partial |= sparse.accepted < drafts.len();
        }
        assert!(saw_partial, "expected at least one partial acceptance");
    }

    #[test]
    fn hybrid_context_copy_extension_requires_high_tail_confidence() {
        let mut ctrl = SpecController::new(SpecConfig {
            max_draft_tokens: 5,
            use_context_copy: true,
            use_tree_verify: true,
            confidence_threshold: 0.0,
            enabled: true,
        });
        let stored = vec![
            90, 91, 10, 11, 12, 13, 14, 100, 101, 102, 103, 104, 200, 201,
            202, 7, 8,
        ];
        ctrl.ingest_context(&stored);
        let history = vec![20, 21, 10, 11, 12, 13, 14];
        let drafts = vec![100, 101, 102, 103, 104];

        let high = vec![0.97, 0.96, 0.95, 0.94, 0.95];
        let extended =
            ctrl.extend_dspark_with_context_copy(&history, &drafts, &high, 3, 0.92);
        assert_eq!(extended, vec![200, 201, 202]);

        let low = vec![0.97, 0.96, 0.95, 0.94, 0.50];
        assert!(
            ctrl.extend_dspark_with_context_copy(&history, &drafts, &low, 3, 0.92)
                .is_empty()
        );
        assert!(
            ctrl.extend_dspark_with_context_copy(&history, &drafts, &[], 3, 0.92)
                .is_empty()
        );
        assert!(
            ctrl.extend_dspark_with_context_copy(&history, &drafts, &high, 0, 0.92)
                .is_empty()
        );
        assert!(
            ctrl.extend_dspark_with_context_copy(&history, &[], &high, 3, 0.92)
                .is_empty()
        );

        let mut disabled = SpecController::new(SpecConfig {
            max_draft_tokens: 5,
            use_context_copy: false,
            ..SpecConfig::default()
        });
        disabled.ingest_context(&stored);
        assert!(
            disabled
                .extend_dspark_with_context_copy(&history, &drafts, &high, 3, 0.92)
                .is_empty()
        );
    }

    #[test]
    fn hybrid_context_copy_extension_preserves_greedy_parity() {
        let cycle = [2u32, 5, 7, 11, 13, 3, 9, 4, 6, 8, 10, 12, 14, 15, 1, 0];
        let row_for = |history: &[u32]| -> Vec<f32> {
            let next = cycle[history.len() % cycle.len()] as usize;
            let mut row = vec![-5.0f32; VOCAB as usize];
            row[next] = 5.0;
            row
        };
        let mut prompt = Vec::new();
        for i in 0..32 {
            prompt.push(cycle[i % cycle.len()]);
        }
        let mut ctrl = SpecController::new(SpecConfig {
            max_draft_tokens: 5,
            use_context_copy: true,
            use_tree_verify: true,
            confidence_threshold: 0.0,
            enabled: true,
        });
        ctrl.ingest_context(&prompt);

        let history = prompt[..24].to_vec();
        let dspark_drafts: Vec<u32> = (0..5)
            .map(|i| cycle[(history.len() + i) % cycle.len()])
            .collect();
        let confidences = vec![0.97, 0.96, 0.95, 0.94, 0.95];
        let extra = ctrl.extend_dspark_with_context_copy(
            &history,
            &dspark_drafts,
            &confidences,
            3,
            DEFAULT_HYBRID_COPY_CONF,
        );
        assert_eq!(
            extra,
            vec![
                cycle[(history.len() + 5) % cycle.len()],
                cycle[(history.len() + 6) % cycle.len()],
                cycle[(history.len() + 7) % cycle.len()],
            ]
        );
        let mut drafts = dspark_drafts;
        drafts.extend_from_slice(&extra);
        assert_eq!(drafts.len(), 8);

        let mut h = history.clone();
        let mut logits = vec![row_for(&h)];
        for &tok in &drafts {
            h.push(tok);
            logits.push(row_for(&h));
        }
        let params = SamplingParams::default();
        let mut rng = Rng::new(7);
        let res = ctrl.verify_linear_full(
            &history,
            &drafts,
            None,
            &logits,
            &params,
            &mut rng,
            &confidences,
            false,
            true,
        );
        assert_eq!(res.accepted, drafts.len());
        assert_eq!(res.rollback, 0);
        let mut expected = drafts.clone();
        expected.push(cycle[(history.len() + drafts.len()) % cycle.len()]);
        assert_eq!(res.emitted_tokens(), expected);
    }

    const SPARSE_SUPPORT: usize = 4;

    fn sparse_support(prefix: &[u32]) -> Vec<u32> {
        let mut h = 0xD1B5_4A32_D192_ED03u64;
        for (i, &tok) in prefix.iter().enumerate() {
            h ^= (tok as u64)
                .wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            h = h.rotate_left(23).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }
        let start = (h % VOCAB as u64) as u32;
        (0..SPARSE_SUPPORT as u32)
            .map(|j| (start + j * 3) % VOCAB)
            .collect()
    }

    fn sparse_target_logits(history: &[u32], draft_tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut prefix = history.to_vec();
        let mut rows = Vec::with_capacity(draft_tokens.len() + 1);
        for i in 0..=draft_tokens.len() {
            // Four equal-probability support tokens give exact 0.25 densities.
            let mut row = vec![f32::NEG_INFINITY; VOCAB as usize];
            for tok in sparse_support(&prefix) {
                row[tok as usize] = 0.0;
            }
            rows.push(row);
            if i < draft_tokens.len() {
                prefix.push(draft_tokens[i]);
            }
        }
        rows
    }

    fn sparse_target_from_logits(
        history: &[u32],
        draft_tokens: &[u32],
        logits: &[Vec<f32>],
        params: &SamplingParams,
    ) -> SparseTargetP {
        let mut prefix = history.to_vec();
        let mut ids_rows = Vec::with_capacity(draft_tokens.len() + 1);
        let mut probs_rows = Vec::with_capacity(draft_tokens.len() + 1);
        for i in 0..=draft_tokens.len() {
            let row = logits.get(i).map(Vec::as_slice).unwrap_or(&[]);
            let dense = probs_to_f64(&logits_to_probs(row, params, &prefix));
            let mut ids = Vec::new();
            let mut probs = Vec::new();
            for (id, p) in dense.into_iter().enumerate() {
                if p > 0.0 {
                    ids.push(id as u32);
                    probs.push(p);
                }
            }
            ids_rows.push(ids);
            probs_rows.push(probs);
            if i < draft_tokens.len() {
                prefix.push(draft_tokens[i]);
            }
        }
        SparseTargetP::new(ids_rows, probs_rows)
    }

    fn sparse_draft_tokens(history: &[u32], k: usize) -> Vec<u32> {
        let mut prefix = history.to_vec();
        let mut drafts = Vec::with_capacity(k);
        for i in 0..k {
            let support = sparse_support(&prefix);
            let tok = support[(i + 1) % support.len()];
            drafts.push(tok);
            prefix.push(tok);
        }
        drafts
    }

    fn dspark_q_row(draft: u32, pos: usize) -> (Vec<u32>, Vec<f64>) {
        let ids: Vec<u32> = std::iter::once(draft)
            .chain((0..3).map(|j| {
                let offset = 1 + ((pos + j * 5) % (VOCAB as usize - 1)) as u32;
                (draft + offset) % VOCAB
            }))
            .collect();
        (ids, vec![0.5, 0.25, 0.125, 0.125])
    }

    fn dense_from_sparse_q(ids: &[u32], probs: &[f64]) -> Vec<f32> {
        let mut row = vec![0.0f32; VOCAB as usize];
        for (&id, &p) in ids.iter().zip(probs) {
            row[id as usize] = p as f32;
        }
        row
    }

    fn sparse_test_params() -> SamplingParams {
        SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            seed: Some(42),
            ..SamplingParams::default()
        }
    }

    fn sparse_test_config() -> SpecConfig {
        SpecConfig {
            max_draft_tokens: 5,
            use_context_copy: true,
            use_tree_verify: true,
            confidence_threshold: 0.0,
            enabled: true,
        }
    }

    #[test]
    fn verify_linear_sparse_full_matches_dense_on_sparse_dspark() {
        let params = sparse_test_params();
        let history = vec![3, 9, 1, 6, 12];
        let drafts = sparse_draft_tokens(&history, 5);
        let logits = sparse_target_logits(&history, &drafts);
        let target_p = sparse_target_from_logits(&history, &drafts, &logits, &params);
        let mut sparse_q = SparseDraftQ::default();
        let mut dense_q = Vec::with_capacity(drafts.len());
        for (pos, &draft) in drafts.iter().enumerate() {
            let (ids, probs) = dspark_q_row(draft, pos);
            sparse_q.ids.push(ids.clone());
            sparse_q.probs.push(probs.clone());
            dense_q.push(dense_from_sparse_q(&ids, &probs));
        }
        let confidences = vec![0.96, 0.92, 0.88, 0.84, 0.80];
        let mut saw_partial = false;
        for seed in [1u64, 4, 7, 13, 29] {
            let mut dense_ctrl = SpecController::new(sparse_test_config());
            let mut sparse_ctrl = SpecController::new(sparse_test_config());
            let mut dense_rng = Rng::new(seed);
            let mut sparse_rng = Rng::new(seed);
            let dense = dense_ctrl.verify_linear_full(
                &history,
                &drafts,
                Some(&dense_q),
                &logits,
                &params,
                &mut dense_rng,
                &confidences,
                false,
                true,
            );
            let sparse = sparse_ctrl.verify_linear_sparse_full(
                &drafts,
                Some(&sparse_q),
                &target_p,
                &mut sparse_rng,
                &confidences,
                false,
                true,
            );
            assert_eq!(dense.accepted, sparse.accepted, "seed={seed}");
            assert_eq!(dense.bonus_token, sparse.bonus_token, "seed={seed}");
            assert_eq!(dense, sparse, "seed={seed}");
            assert_eq!(dense_ctrl.stats(), sparse_ctrl.stats(), "seed={seed}");
            assert_eq!(
                dense_ctrl.ema().ema(),
                sparse_ctrl.ema().ema(),
                "seed={seed}"
            );
            assert_eq!(
                dense_ctrl.calibrator().probability(0.96),
                sparse_ctrl.calibrator().probability(0.96),
                "seed={seed}"
            );
            saw_partial |= dense.accepted < drafts.len();
        }
        assert!(saw_partial, "expected at least one partial acceptance");
    }

    #[test]
    fn verify_linear_sparse_full_matches_dense_on_context_copy() {
        let params = sparse_test_params();
        let history = vec![4, 8, 15, 0, 2, 11];
        let drafts = sparse_draft_tokens(&history, 4);
        let logits = sparse_target_logits(&history, &drafts);
        let target_p = sparse_target_from_logits(&history, &drafts, &logits, &params);
        let confidences: Vec<f32> = Vec::new();
        let mut saw_partial = false;
        for seed in [2u64, 5, 9, 17, 31] {
            let mut dense_ctrl = SpecController::new(sparse_test_config());
            let mut sparse_ctrl = SpecController::new(sparse_test_config());
            let mut dense_rng = Rng::new(seed);
            let mut sparse_rng = Rng::new(seed);
            let dense = dense_ctrl.verify_linear_full(
                &history,
                &drafts,
                None,
                &logits,
                &params,
                &mut dense_rng,
                &confidences,
                true,
                false,
            );
            let sparse = sparse_ctrl.verify_linear_sparse_full(
                &drafts,
                None,
                &target_p,
                &mut sparse_rng,
                &confidences,
                true,
                false,
            );
            assert_eq!(dense.accepted, sparse.accepted, "seed={seed}");
            assert_eq!(dense.bonus_token, sparse.bonus_token, "seed={seed}");
            assert_eq!(dense, sparse, "seed={seed}");
            assert_eq!(dense_ctrl.stats(), sparse_ctrl.stats(), "seed={seed}");
            saw_partial |= dense.accepted < drafts.len();
        }
        assert!(saw_partial, "expected at least one partial acceptance");
    }

    #[test]
    fn verify_linear_sparse_full_hybrid_dspark_and_context_copy_matches_dense_stats() {
        let params = sparse_test_params();
        let history = vec![6, 3, 12, 1, 9, 4];
        let mut prefix = history.clone();
        let mut all_drafts = Vec::with_capacity(5);
        for i in 0..5 {
            let support = sparse_support(&prefix);
            let tok = support[(i + 1) % support.len()];
            all_drafts.push(tok);
            prefix.push(tok);
        }
        let dspark_drafts = all_drafts[..3].to_vec();
        let expected_extra = all_drafts[3..].to_vec();

        let mut stored = history.clone();
        stored.extend_from_slice(&all_drafts);
        let mut proposer = ContextCopyProposer::new();
        proposer.ingest(&stored);
        let confidences = vec![0.97, 0.96, 0.95, 0.94, 0.93];
        let extension_ctrl = SpecController::new(sparse_test_config());
        let extra = extension_ctrl.extend_dspark_with_context_copy_using(
            &proposer,
            &history,
            &dspark_drafts,
            &confidences,
            2,
            DEFAULT_HYBRID_COPY_CONF,
        );
        assert_eq!(extra, expected_extra);
        let mut drafts = dspark_drafts;
        drafts.extend_from_slice(&extra);
        assert_eq!(drafts, all_drafts);
        assert_eq!(drafts.len(), 5);

        let logits = sparse_target_logits(&history, &drafts);
        let target_p = sparse_target_from_logits(&history, &drafts, &logits, &params);
        let mut sparse_q = SparseDraftQ::default();
        let mut dense_q = Vec::with_capacity(drafts.len());
        for (pos, &tok) in drafts.iter().enumerate() {
            if pos < 3 {
                let (ids, probs) = dspark_q_row(tok, pos);
                sparse_q.ids.push(ids.clone());
                sparse_q.probs.push(probs.clone());
                dense_q.push(dense_from_sparse_q(&ids, &probs));
            } else {
                sparse_q.push_one_hot(tok);
                let mut row = vec![0.0f32; VOCAB as usize];
                row[tok as usize] = 1.0;
                dense_q.push(row);
            }
        }
        assert_eq!(sparse_q.len(), drafts.len());

        for seed in [3u64, 8, 17, 23, 41] {
            let mut dense_ctrl = SpecController::new(sparse_test_config());
            let mut sparse_ctrl = SpecController::new(sparse_test_config());
            let mut dense_rng = Rng::new(seed);
            let mut sparse_rng = Rng::new(seed);
            let dense = dense_ctrl.verify_linear_full(
                &history,
                &drafts,
                Some(&dense_q),
                &logits,
                &params,
                &mut dense_rng,
                &confidences,
                true,
                true,
            );
            let sparse = sparse_ctrl.verify_linear_sparse_full(
                &drafts,
                Some(&sparse_q),
                &target_p,
                &mut sparse_rng,
                &confidences,
                true,
                true,
            );
            assert_eq!(dense.accepted, sparse.accepted, "seed={seed}");
            assert_eq!(dense.bonus_token, sparse.bonus_token, "seed={seed}");
            assert_eq!(dense, sparse, "seed={seed}");
            let dense_stats = dense_ctrl.stats();
            let sparse_stats = sparse_ctrl.stats();
            assert_eq!(dense_stats.total_rounds, 1);
            assert_eq!(dense_stats.total_rounds, sparse_stats.total_rounds);
            assert_eq!(dense_stats.total_drafted, drafts.len() as u64);
            assert_eq!(dense_stats.total_drafted, sparse_stats.total_drafted);
            assert_eq!(dense_stats.total_accepted, dense.accepted as u64);
            assert_eq!(dense_stats.total_accepted, sparse_stats.total_accepted);
            assert_eq!(dense_stats.dspark_hits, 1);
            assert_eq!(dense_stats.dspark_hits, sparse_stats.dspark_hits);
            assert_eq!(dense_stats.context_copy_hits, 1);
            assert_eq!(dense_stats.context_copy_hits, sparse_stats.context_copy_hits);
            assert_eq!(dense_stats, sparse_stats, "seed={seed}");
            assert_eq!(
                dense_ctrl.ema().ema(),
                sparse_ctrl.ema().ema(),
                "seed={seed}"
            );
            assert_eq!(
                dense_ctrl.calibrator().probability(0.97),
                sparse_ctrl.calibrator().probability(0.97),
                "seed={seed}"
            );
        }
    }

    #[test]
    fn spec_tree_env_parser_defaults_on_and_accepts_kill_switches() {
        assert!(spec_tree_enabled_from_value(None));
        assert!(spec_tree_enabled_from_value(Some("")));
        assert!(spec_tree_enabled_from_value(Some("1")));
        assert!(spec_tree_enabled_from_value(Some("true")));
        for disabled in ["0", "false", "FALSE", "no", "No", "off", " off "] {
            assert!(
                !spec_tree_enabled_from_value(Some(disabled)),
                "expected {disabled:?} to disable tree verification"
            );
        }
    }
}
