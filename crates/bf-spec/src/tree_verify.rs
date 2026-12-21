//! Dynamic draft-tree verification: greedy walk and exact SpecInfer stochastic residual verification.
//!
//! Ported from `omlx_mods/mods/deepseek_v41/tree_dspark.py`.

use crate::block_verify::{SparseDraftQ, SparseTargetP, SupportTargetP};

/// A topological draft tree rooted at node `0` (the committed anchor token).
///
/// Invariants:
/// * `tokens.len() == parents.len() == depths.len() == children.len()`
/// * `parents[0] == -1`, `depths[0] == 0`
/// * For every `i > 0`, `0 <= parents[i] < i` and
///   `depths[i] == depths[parents[i]] + 1`
/// * Siblings of any node `u` have strictly distinct token ids.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DraftTree {
    /// Node token ids; node `0` is the anchor token.
    pub tokens: Vec<u32>,
    /// Parent node index per node; `parents[0] == -1`.
    pub parents: Vec<i32>,
    /// Depth from the root per node; `depths[0] == 0`.
    pub depths: Vec<u16>,
    /// Child node indices per node in verification order.
    pub children: Vec<Vec<usize>>,
    /// Per-node sparse candidate distribution for stochastic SpecInfer verification.
    pub branch_q: Vec<Option<(Vec<u32>, Vec<f64>)>>,
}

impl DraftTree {
    /// Construct a tree with no stochastic branch distributions attached.
    pub fn new(
        tokens: Vec<u32>,
        parents: Vec<i32>,
        depths: Vec<u16>,
        children: Vec<Vec<usize>>,
    ) -> Self {
        let n = tokens.len();
        Self {
            tokens,
            parents,
            depths,
            children,
            branch_q: vec![None; n],
        }
    }

    /// Number of nodes in the tree (including the root anchor).
    pub fn num_nodes(&self) -> usize {
        self.tokens.len()
    }

    /// Maximum node depth.
    pub fn max_depth(&self) -> u16 {
        self.depths.iter().copied().max().unwrap_or(0)
    }

    /// True when every node has at most one child (a plain chain).
    pub fn is_linear(&self) -> bool {
        self.children.iter().all(|ch| ch.len() <= 1)
    }

    /// Root-to-node inclusive index path `[0, ..., parent(node), node]`.
    pub fn ancestors(&self, node: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = node as i32;
        while cur >= 0 {
            let idx = cur as usize;
            path.push(idx);
            cur = self.parents.get(idx).copied().unwrap_or(-1);
        }
        path.reverse();
        path
    }

    /// All ancestor paths for every node in topological order.
    pub fn all_ancestors(&self) -> Vec<Vec<usize>> {
        (0..self.num_nodes()).map(|i| self.ancestors(i)).collect()
    }

    /// Per-node ancestor bitmasks.
    ///
    /// Returns one `u32` mask per node where bit `j` (`1u32 << j`) is set iff
    /// node `j` (`j < 32`) is an ancestor of (or equal to) node `i`. Trees
    /// deeper than 32 nodes assert in debug builds and truncate bits `>= 32`
    /// cleanly in release builds.
    pub fn ancestor_bitmasks(&self) -> Vec<u32> {
        let n = self.num_nodes();
        debug_assert!(
            n <= 32,
            "ancestor_bitmasks supports at most 32 nodes, got {n}"
        );
        let mut masks = vec![0u32; n];
        for (i, mask) in masks.iter_mut().enumerate() {
            for a in self.ancestors(i) {
                if a < 32 {
                    *mask |= 1u32 << a;
                }
            }
        }
        masks
    }

    /// Return the primary (first-child) linear chain excluding root `0`.
    pub fn linear_drafts(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let mut cur = 0usize;
        while let Some(&next) = self.children.get(cur).and_then(|ch| ch.first()) {
            out.push(self.tokens.get(next).copied().unwrap_or(0));
            cur = next;
        }
        out
    }

    /// Ancestor attention mask rows for tree attention.
    ///
    /// `rows[i][j]` is `true` iff node `j` is an ancestor of (or equal to) query
    /// node `i`, so each query attends only to its causal prefix and tree ancestors.
    pub fn attention_mask_rows(&self) -> Vec<Vec<bool>> {
        let n = self.num_nodes();
        let mut rows = vec![vec![false; n]; n];
        for (i, row) in rows.iter_mut().enumerate() {
            for a in self.ancestors(i) {
                if let Some(slot) = row.get_mut(a) {
                    *slot = true;
                }
            }
        }
        rows
    }

    /// Return the ordered source node indices to gather into the compacted KV cache.
    pub fn kv_compaction_plan(&self, winning_path: &[usize]) -> Vec<usize> {
        winning_path.to_vec()
    }
}

/// Configuration for [`build_free_sibling_tree`].
#[derive(Debug, Clone, PartialEq)]
pub struct FreeSiblingTreeConfig {
    /// Maximum total nodes in the tree, including the root anchor. Always
    /// capped at 16 by the builder.
    pub max_tree_nodes: usize,
    /// Add the 2nd-best token from `q[0]` as a sibling of `d1` when the
    /// already-picked primary token's probability in `q[0]` is below this.
    pub d1_branch_top1_thresh: f32,
    /// Add the 3rd-best token from `q[0]` as a second sibling of `d1` when the
    /// already-picked primary token's probability in `q[0]` is below this.
    pub d1_third_branch_top1_thresh: f32,
    /// Add the 2nd-best token from `q[1]` as a sibling of `d2` when the
    /// already-picked primary token's probability in `q[1]` is below this.
    pub d2_branch_top1_thresh: f32,
    /// Add the 3rd-best token from `q[1]` as a second sibling of `d2` when the
    /// already-picked primary token's probability in `q[1]` is below this.
    pub d2_third_branch_top1_thresh: f32,
    /// Add the 2nd-best token from `q[2]` as a sibling of `d3` when the
    /// already-picked primary token's probability in `q[2]` is below this.
    pub d3_branch_top1_thresh: f32,
    /// Minimum probability in `q` required before attaching a sibling.
    pub min_sibling_prob: f32,
    /// Minimum pre-draw expected bonus-token yield (`p_reach * E[q_draw]`)
    /// required before attaching a sibling.
    pub min_expected_sibling_yield: f32,
}

impl Default for FreeSiblingTreeConfig {
    fn default() -> Self {
        Self {
            max_tree_nodes: 10,
            d1_branch_top1_thresh: 0.78,
            d1_third_branch_top1_thresh: 0.48,
            d2_branch_top1_thresh: 0.68,
            d2_third_branch_top1_thresh: 0.40,
            d3_branch_top1_thresh: 0.60,
            min_sibling_prob: 0.08,
            min_expected_sibling_yield: 0.09,
        }
    }
}

/// Resolve the sparse draft distribution row for draft position `pos`.
///
/// Supports both per-position `SparseDraftQ` entries (typically one row each)
/// and a single whole-block `SparseDraftQ` packing one row per draft position.
fn draft_q_row<'a>(
    primary_q: &'a [SparseDraftQ],
    pos: usize,
) -> Option<(&'a [u32], &'a [f64])> {
    if primary_q.is_empty() {
        return None;
    }
    if primary_q.len() == 1 && primary_q[0].ids.len() != 1 {
        let q = &primary_q[0];
        let ids = q.ids.get(pos)?;
        let probs = q.probs.get(pos)?;
        return Some((ids.as_slice(), probs.as_slice()));
    }
    let q = primary_q.get(pos)?;
    let row = if q.ids.len() == 1 {
        0
    } else if pos < q.ids.len() {
        pos
    } else {
        0
    };
    let ids = q.ids.get(row)?;
    let probs = q.probs.get(row)?;
    Some((ids.as_slice(), probs.as_slice()))
}

/// Clean, sort, deduplicate, and normalize a sparse q row for sibling
/// threshold decisions.
fn normalized_draft_q(ids: &[u32], probs: &[f64]) -> Vec<(u32, f64)> {
    let n = ids.len().min(probs.len());
    let mut entries: Vec<(u32, f64)> = (0..n)
        .filter_map(|i| {
            let raw = probs[i];
            if raw.is_finite() && raw > 0.0 {
                Some((ids[i], raw))
            } else {
                None
            }
        })
        .collect();
    entries.sort_unstable_by_key(|&(id, _)| id);
    let mut merged: Vec<(u32, f64)> = Vec::with_capacity(entries.len());
    for (id, p) in entries {
        if let Some(last) = merged.last_mut() {
            if last.0 == id {
                last.1 += p;
                continue;
            }
        }
        merged.push((id, p));
    }
    let total: f64 = merged.iter().map(|&(_, p)| p).sum();
    if total > 0.0 && total.is_finite() {
        for (_, p) in merged.iter_mut() {
            *p /= total;
        }
    } else {
        merged.clear();
    }
    merged
}

fn normalized_q_at(primary_q: &[SparseDraftQ], pos: usize) -> Vec<(u32, f64)> {
    match draft_q_row(primary_q, pos) {
        Some((ids, probs)) => normalized_draft_q(ids, probs),
        None => Vec::new(),
    }
}

/// Probability of `primary` in a normalized `(id, prob)` row (zero when the
/// token is absent from the row's support).
fn primary_probability(row: &[(u32, f64)], primary: u32) -> f64 {
    row.iter()
        .find(|&&(id, _)| id == primary)
        .map_or(0.0, |&(_, p)| p)
}

/// Exact pre-draw expected probability of a without-replacement sibling draw
/// from `row \ excluded`.
///
/// Returns `(rem_sum, expected_sib_prob)` where `rem_sum` is the remaining
/// probability mass outside `excluded` and
/// `expected_sib_prob = rem_sum_sq / rem_sum` is the exact expectation
/// `E[p(X)]` for `X ~ row | not excluded` (`0.0` when `rem_sum <= 1e-30`).
/// Both quantities depend only on `row` and `excluded` (never on the token
/// drawn next), so gating sibling creation on them preserves exact
/// without-replacement SpecInfer losslessness (`TVD = 0`).
pub fn expected_remaining_sibling_prob(
    row: &[(u32, f64)],
    excluded: &[u32],
) -> (f64, f64) {
    let mut rem_sum = 0.0f64;
    let mut rem_sum_sq = 0.0f64;
    for &(id, p) in row {
        if p > 0.0 && !excluded.contains(&id) {
            rem_sum += p;
            rem_sum_sq += p * p;
        }
    }
    let expected_sib_prob = if rem_sum > 1e-30 {
        rem_sum_sq / rem_sum
    } else {
        0.0
    };
    (rem_sum, expected_sib_prob)
}

/// Alternate sibling candidates from one normalized q row: exclude the
/// primary token, drop probabilities below `min_prob`, sort descending by
/// probability with ties broken by lower token id.
fn sibling_candidates(
    row: &[(u32, f64)],
    primary: u32,
    min_prob: f32,
) -> Vec<(u32, f64)> {
    let mut out: Vec<(u32, f64)> = row
        .iter()
        .copied()
        .filter(|&(id, p)| id != primary && (p as f32) >= min_prob)
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

fn attach_sibling_leaf(
    tokens: &mut Vec<u32>,
    parents: &mut Vec<i32>,
    depths: &mut Vec<u16>,
    children: &mut Vec<Vec<usize>>,
    branch_q: &mut Vec<Option<(Vec<u32>, Vec<f64>)>>,
    parent: usize,
    depth: u16,
    tok: u32,
) {
    let node = tokens.len();
    tokens.push(tok);
    parents.push(parent as i32);
    depths.push(depth);
    children.push(Vec::new());
    children[parent].push(node);
    branch_q.push(None);
}

/// Build a topological [`DraftTree`] with a primary linear trunk plus
/// zero-draft-cost alternate sibling leaves distilled from the already-computed
/// `primary_q[0]`, `primary_q[1]`, and `primary_q[2]` rows.
///
/// No additional draft forward passes are required: sibling candidates come
/// exclusively from the primary proposal distributions. `primary_q` may hold
/// either one `SparseDraftQ` per draft position (the primary form) or a single
/// whole-block `SparseDraftQ` with one row per position. Missing or empty q
/// rows produce one-hot `branch_q` entries and no siblings at that node.
pub fn build_free_sibling_tree(
    anchor: u32,
    primary_drafts: &[u32],
    primary_q: &[SparseDraftQ],
    cfg: &FreeSiblingTreeConfig,
) -> DraftTree {
    let max_nodes = cfg.max_tree_nodes.min(16).max(1);
    let trunk_len = primary_drafts.len().min(max_nodes.saturating_sub(1));

    let mut tokens = Vec::with_capacity(max_nodes);
    let mut parents = Vec::with_capacity(max_nodes);
    let mut depths = Vec::with_capacity(max_nodes);
    let mut children: Vec<Vec<usize>> = Vec::with_capacity(max_nodes);
    let mut branch_q: Vec<Option<(Vec<u32>, Vec<f64>)>> = Vec::with_capacity(max_nodes);

    // Node 0: committed anchor root.
    tokens.push(anchor);
    parents.push(-1);
    depths.push(0);
    children.push(Vec::new());
    branch_q.push(None);

    // Primary linear trunk: nodes 1..=trunk_len.
    for i in 0..trunk_len {
        let node = i + 1;
        tokens.push(primary_drafts[i]);
        parents.push(i as i32);
        depths.push(node as u16);
        children.push(Vec::new());
        children[i].push(node);
        branch_q.push(None);
    }

    // Attach the proposal q distribution at every internal trunk node.
    for i in 0..trunk_len {
        branch_q[i] = match draft_q_row(primary_q, i) {
            Some((ids, probs)) if !ids.is_empty() && !probs.is_empty() => {
                let n = ids.len().min(probs.len());
                Some((ids[..n].to_vec(), probs[..n].to_vec()))
            }
            _ => Some((vec![primary_drafts[i]], vec![1.0])),
        };
    }

    let min_mass = (cfg.min_sibling_prob.max(0.0)) as f64;
    let min_ev = (cfg.min_expected_sibling_yield.max(0.0)) as f64;
    let norm_rows: Vec<Vec<(u32, f64)>> = (0..trunk_len)
        .map(|i| normalized_q_at(primary_q, i))
        .collect();
    let mut p_reach = [0.0f64; 3];
    p_reach[0] = 1.0;
    if trunk_len >= 1 {
        p_reach[1] = primary_probability(&norm_rows[0], primary_drafts[0]);
    }
    if trunk_len >= 2 {
        p_reach[2] = p_reach[1] * primary_probability(&norm_rows[1], primary_drafts[1]);
    }

    // Zero-draft-cost alternate sibling leaves at node 0 (siblings of d1).
    if trunk_len >= 1 {
        let row = &norm_rows[0];
        if row.len() >= 2 {
            let primary_prob = primary_probability(row, primary_drafts[0]) as f32;
            if primary_prob < cfg.d1_branch_top1_thresh
                || primary_prob < cfg.d1_third_branch_top1_thresh
            {
                let candidates = sibling_candidates(row, primary_drafts[0], cfg.min_sibling_prob);
                let mut excluded = vec![primary_drafts[0]];
                if primary_prob < cfg.d1_branch_top1_thresh && tokens.len() < max_nodes {
                    let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                    if rem_sum >= min_mass && p_reach[0] * exp_p >= min_ev {
                        if let Some(&(tok, _)) = candidates.first() {
                            attach_sibling_leaf(
                                &mut tokens,
                                &mut parents,
                                &mut depths,
                                &mut children,
                                &mut branch_q,
                                0,
                                1,
                                tok,
                            );
                            excluded.push(tok);
                        }
                    }
                }
                if primary_prob < cfg.d1_third_branch_top1_thresh && tokens.len() < max_nodes {
                    let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                    if rem_sum >= min_mass && p_reach[0] * exp_p >= min_ev {
                        if let Some(&(tok, _)) = candidates.get(1) {
                            attach_sibling_leaf(
                                &mut tokens,
                                &mut parents,
                                &mut depths,
                                &mut children,
                                &mut branch_q,
                                0,
                                1,
                                tok,
                            );
                        }
                    }
                }
            }
        }
    }

    // Zero-draft-cost alternate sibling leaves at node 1 (siblings of d2).
    if trunk_len >= 2 && tokens.len() > 1 {
        let row = &norm_rows[1];
        if row.len() >= 2 {
            let primary_prob = primary_probability(row, primary_drafts[1]) as f32;
            if primary_prob < cfg.d2_branch_top1_thresh
                || primary_prob < cfg.d2_third_branch_top1_thresh
            {
                let candidates = sibling_candidates(row, primary_drafts[1], cfg.min_sibling_prob);
                let mut excluded = vec![primary_drafts[1]];
                if primary_prob < cfg.d2_branch_top1_thresh && tokens.len() < max_nodes {
                    let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                    if rem_sum >= min_mass && p_reach[1] * exp_p >= min_ev {
                        if let Some(&(tok, _)) = candidates.first() {
                            attach_sibling_leaf(
                                &mut tokens,
                                &mut parents,
                                &mut depths,
                                &mut children,
                                &mut branch_q,
                                1,
                                2,
                                tok,
                            );
                            excluded.push(tok);
                        }
                    }
                }
                if primary_prob < cfg.d2_third_branch_top1_thresh && tokens.len() < max_nodes {
                    let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                    if rem_sum >= min_mass && p_reach[1] * exp_p >= min_ev {
                        if let Some(&(tok, _)) = candidates.get(1) {
                            attach_sibling_leaf(
                                &mut tokens,
                                &mut parents,
                                &mut depths,
                                &mut children,
                                &mut branch_q,
                                1,
                                2,
                                tok,
                            );
                        }
                    }
                }
            }
        }
    }

    // Zero-draft-cost alternate sibling leaf at node 2 (sibling of d3).
    if trunk_len >= 3 && tokens.len() > 2 {
        let row = &norm_rows[2];
        if row.len() >= 2 {
            let primary_prob = primary_probability(row, primary_drafts[2]) as f32;
            if primary_prob < cfg.d3_branch_top1_thresh && tokens.len() < max_nodes {
                let excluded = vec![primary_drafts[2]];
                let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                if rem_sum >= min_mass && p_reach[2] * exp_p >= min_ev {
                    let candidates =
                        sibling_candidates(row, primary_drafts[2], cfg.min_sibling_prob);
                    if let Some(&(tok, _)) = candidates.first() {
                        attach_sibling_leaf(
                            &mut tokens,
                            &mut parents,
                            &mut depths,
                            &mut children,
                            &mut branch_q,
                            2,
                            3,
                            tok,
                        );
                    }
                }
            }
        }
    }

    DraftTree {
        tokens,
        parents,
        depths,
        children,
        branch_q,
    }
}

/// Sample one token without replacement from a normalized `(id, prob)` row
/// excluding `excluded`. Returns `None` if remaining probability mass is below
/// `min_remaining_mass` (checked BEFORE drawing, so support is never distorted).
fn sample_sibling_without_replacement(
    row: &[(u32, f64)],
    excluded: &[u32],
    min_remaining_mass: f64,
    rng_uniform: &mut impl FnMut() -> f64,
) -> Option<u32> {
    let mut rem_sum = 0.0f64;
    let mut last_id = None;
    for &(id, p) in row {
        if p > 0.0 && !excluded.contains(&id) {
            rem_sum += p;
            last_id = Some(id);
        }
    }
    if rem_sum <= 1e-30 || rem_sum < min_remaining_mass {
        return None;
    }
    let u = rng_uniform();
    let mut cdf = 0.0f64;
    for &(id, p) in row {
        if p > 0.0 && !excluded.contains(&id) {
            cdf += p / rem_sum;
            if u < cdf {
                return Some(id);
            }
        }
    }
    last_id
}

/// Build a **100% mathematically lossless** SpecInfer without-replacement
/// free-sibling [`DraftTree`] from already-computed DSpark proposals.
///
/// Unlike deterministic top-k sibling picking (which biases SpecInfer
/// verification unless siblings use one-hot `q`), this samples every alternate
/// sibling **without replacement** from the exact remaining normalized `q_work`
/// (`q` with prior siblings zeroed). Decisions on *whether* to draw a sibling
/// depend only on the proposal row, prior excluded tokens, and upstream trunk
/// reach probability `p_reach` (never on the newly drawn sibling), so
/// `verify_tree_stochastic_sparse` reproduces the exact target distribution
/// `p` identically (`TVD = 0`) while maximizing sibling acceptance rate.
pub fn build_free_sibling_tree_sampled(
    anchor: u32,
    primary_drafts: &[u32],
    primary_q: &[SparseDraftQ],
    cfg: &FreeSiblingTreeConfig,
    rng_uniform: &mut impl FnMut() -> f64,
) -> DraftTree {
    let max_nodes = cfg.max_tree_nodes.min(16).max(1);
    let trunk_len = primary_drafts.len().min(max_nodes.saturating_sub(1));

    let mut tokens = Vec::with_capacity(max_nodes);
    let mut parents = Vec::with_capacity(max_nodes);
    let mut depths = Vec::with_capacity(max_nodes);
    let mut children: Vec<Vec<usize>> = Vec::with_capacity(max_nodes);
    let mut branch_q: Vec<Option<(Vec<u32>, Vec<f64>)>> = Vec::with_capacity(max_nodes);

    // Node 0: committed anchor root.
    tokens.push(anchor);
    parents.push(-1);
    depths.push(0);
    children.push(Vec::new());
    branch_q.push(None);

    // Primary linear trunk: nodes 1..=trunk_len.
    for i in 0..trunk_len {
        let node = i + 1;
        tokens.push(primary_drafts[i]);
        parents.push(i as i32);
        depths.push(node as u16);
        children.push(Vec::new());
        children[i].push(node);
        branch_q.push(None);
    }

    let norm_rows: Vec<Vec<(u32, f64)>> = (0..trunk_len)
        .map(|i| normalized_q_at(primary_q, i))
        .collect();

    // Attach the exact normalized proposal q distribution at every internal trunk node.
    for i in 0..trunk_len {
        let norm = &norm_rows[i];
        branch_q[i] = if !norm.is_empty() {
            let (ids, probs): (Vec<u32>, Vec<f64>) =
                norm.iter().copied().unzip();
            Some((ids, probs))
        } else {
            Some((vec![primary_drafts[i]], vec![1.0]))
        };
    }

    let min_mass = (cfg.min_sibling_prob.max(0.0)) as f64;
    let min_ev = (cfg.min_expected_sibling_yield.max(0.0)) as f64;

    // Exact upstream trunk reach probabilities p_reach(d) = prod_{j < d} p_primary[j].
    let mut p_reach = [0.0f64; 3];
    p_reach[0] = 1.0;
    if trunk_len >= 1 {
        p_reach[1] = primary_probability(&norm_rows[0], primary_drafts[0]);
    }
    if trunk_len >= 2 {
        p_reach[2] = p_reach[1] * primary_probability(&norm_rows[1], primary_drafts[1]);
    }

    // Sampled without-replacement alternate sibling leaves at node 0 (siblings of d1).
    if trunk_len >= 1 {
        let row = &norm_rows[0];
        if row.len() >= 2 {
            let primary_prob = primary_probability(row, primary_drafts[0]) as f32;
            let mut excluded = vec![primary_drafts[0]];
            if primary_prob < cfg.d1_branch_top1_thresh && tokens.len() < max_nodes {
                let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                if rem_sum >= min_mass && p_reach[0] * exp_p >= min_ev {
                    if let Some(tok) = sample_sibling_without_replacement(
                        row,
                        &excluded,
                        min_mass,
                        rng_uniform,
                    ) {
                        attach_sibling_leaf(
                            &mut tokens,
                            &mut parents,
                            &mut depths,
                            &mut children,
                            &mut branch_q,
                            0,
                            1,
                            tok,
                        );
                        excluded.push(tok);
                    }
                }
            }
            if primary_prob < cfg.d1_third_branch_top1_thresh && tokens.len() < max_nodes {
                let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                if rem_sum >= min_mass && p_reach[0] * exp_p >= min_ev {
                    if let Some(tok) = sample_sibling_without_replacement(
                        row,
                        &excluded,
                        min_mass,
                        rng_uniform,
                    ) {
                        attach_sibling_leaf(
                            &mut tokens,
                            &mut parents,
                            &mut depths,
                            &mut children,
                            &mut branch_q,
                            0,
                            1,
                            tok,
                        );
                    }
                }
            }
        }
    }

    // Sampled without-replacement alternate sibling leaves at node 1 (siblings of d2).
    if trunk_len >= 2 && tokens.len() > 1 {
        let row = &norm_rows[1];
        if row.len() >= 2 {
            let primary_prob = primary_probability(row, primary_drafts[1]) as f32;
            let mut excluded = vec![primary_drafts[1]];
            if primary_prob < cfg.d2_branch_top1_thresh && tokens.len() < max_nodes {
                let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                if rem_sum >= min_mass && p_reach[1] * exp_p >= min_ev {
                    if let Some(tok) = sample_sibling_without_replacement(
                        row,
                        &excluded,
                        min_mass,
                        rng_uniform,
                    ) {
                        attach_sibling_leaf(
                            &mut tokens,
                            &mut parents,
                            &mut depths,
                            &mut children,
                            &mut branch_q,
                            1,
                            2,
                            tok,
                        );
                        excluded.push(tok);
                    }
                }
            }
            if primary_prob < cfg.d2_third_branch_top1_thresh && tokens.len() < max_nodes {
                let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                if rem_sum >= min_mass && p_reach[1] * exp_p >= min_ev {
                    if let Some(tok) = sample_sibling_without_replacement(
                        row,
                        &excluded,
                        min_mass,
                        rng_uniform,
                    ) {
                        attach_sibling_leaf(
                            &mut tokens,
                            &mut parents,
                            &mut depths,
                            &mut children,
                            &mut branch_q,
                            1,
                            2,
                            tok,
                        );
                    }
                }
            }
        }
    }

    // Sampled without-replacement alternate sibling leaf at node 2 (sibling of d3).
    if trunk_len >= 3 && tokens.len() > 2 {
        let row = &norm_rows[2];
        if row.len() >= 2 {
            let primary_prob = primary_probability(row, primary_drafts[2]) as f32;
            if primary_prob < cfg.d3_branch_top1_thresh && tokens.len() < max_nodes {
                let excluded = vec![primary_drafts[2]];
                let (rem_sum, exp_p) = expected_remaining_sibling_prob(row, &excluded);
                if rem_sum >= min_mass && p_reach[2] * exp_p >= min_ev {
                    if let Some(tok) = sample_sibling_without_replacement(
                        row,
                        &excluded,
                        min_mass,
                        rng_uniform,
                    ) {
                        attach_sibling_leaf(
                            &mut tokens,
                            &mut parents,
                            &mut depths,
                            &mut children,
                            &mut branch_q,
                            2,
                            3,
                            tok,
                        );
                    }
                }
            }
        }
    }

    DraftTree {
        tokens,
        parents,
        depths,
        children,
        branch_q,
    }
}

/// Decide whether a draft step should use token-by-token tree verification or
/// Sun-2024 coupled block verification based **only** on `q[0]`.
///
/// This decision must be a deterministic property of the history (i.e. of the
/// proposal row `q[0]`) and must never depend on any sampled draft token. If it
/// depended on a sampled draft token, switching between the token-by-token tree
/// verifier and the coupled block verifier after observing that token would
/// break the exact marginal identity and bias sampling.
///
/// Returns `false` (coupled block verification) when `q[0]` has fewer than two
/// supported tokens, the tree budget allows at most the root node, or the top-1
/// probability in `q[0]` is at least `cfg.d1_branch_top1_thresh`.
pub fn should_use_tree_verify_for_q0(
    primary_q: &[SparseDraftQ],
    cfg: &FreeSiblingTreeConfig,
) -> bool {
    let q0 = normalized_q_at(primary_q, 0);
    if q0.len() < 2 || cfg.max_tree_nodes <= 1 {
        return false;
    }
    let top1_q0 = q0
        .iter()
        .map(|&(_, p)| p)
        .fold(0.0f64, f64::max) as f32;
    top1_q0 < cfg.d1_branch_top1_thresh
}

/// Exact greedy tree verification.
///
/// `target_argmax[u]` is the target model's argmax token after node `u`.
/// Returns `(winning_path, bonus_token)` where `winning_path` starts at `0`
/// (length `m + 1` for `m` accepted drafts) and `bonus_token` is the verified
/// next token emitted after `winning_path.last()`.
pub fn verify_tree_greedy(tree: &DraftTree, target_argmax: &[u32]) -> (Vec<usize>, u32) {
    let mut path = vec![0usize];
    let mut u = 0usize;
    loop {
        let pred = target_argmax.get(u).copied().unwrap_or(0);
        let mut matched = None;
        if let Some(children) = tree.children.get(u) {
            for &c in children {
                if tree.tokens.get(c).copied() == Some(pred) {
                    matched = Some(c);
                    break;
                }
            }
        }
        match matched {
            Some(c) => {
                path.push(c);
                u = c;
            }
            None => return (path, pred),
        }
    }
}

fn sample_categorical<F: FnMut() -> f64>(probs: &[f64], rng: &mut F) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let s: f64 = probs.iter().sum();
    if s <= 0.0 || !s.is_finite() {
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
    let u = rng();
    for (i, &p) in probs.iter().enumerate() {
        cdf += p / s;
        if u < cdf {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

/// Exact SpecInfer without-replacement sequential residual tree verification.
///
/// `target_probs_fn(u)` returns the exact target probability vector at node `u`.
/// `rng_uniform` supplies uniform draws in `[0, 1)` in the exact order used by
/// `tree_dspark.py`'s `verify_tree_stochastic_probs`.
///
/// Returns `(winning_path, bonus_token)`. The emitted token at every step along
/// the winning path follows the target distribution identically (lossless).
pub fn verify_tree_stochastic(
    tree: &DraftTree,
    target_probs_fn: impl Fn(usize) -> Vec<f64>,
    rng_uniform: &mut impl FnMut() -> f64,
) -> (Vec<usize>, u32) {
    let mut path = vec![0usize];
    let mut u = 0usize;
    loop {
        let mut p_rem = target_probs_fn(u);
        let p_sum: f64 = p_rem.iter().sum();
        if p_sum > 0.0 {
            for v in p_rem.iter_mut() {
                *v /= p_sum;
            }
        }

        let children = tree.children.get(u).map_or(&[][..], |ch| ch.as_slice());
        let branch = tree.branch_q.get(u).and_then(|b| b.as_ref());
        let (cand_ids, cand_q0) = match branch {
            Some((ids, probs)) if !children.is_empty() => (ids, probs),
            _ => {
                let bonus = sample_categorical(&p_rem, rng_uniform);
                return (path, bonus);
            }
        };

        let mut q_work = cand_q0.clone();
        let mut accepted_child: Option<usize> = None;

        for &c in children {
            let tok = tree.tokens.get(c).copied().unwrap_or(0) as usize;
            let q_total: f64 = q_work.iter().sum();
            if q_total <= 1e-30 {
                break;
            }
            let q_norm: Vec<f64> = q_work.iter().map(|v| v / q_total).collect();
            let matches_pos = cand_ids.iter().position(|&id| id as usize == tok);
            let q_tok = matches_pos.map_or(0.0, |pos| q_norm[pos]);
            let p_tok = p_rem.get(tok).copied().unwrap_or(0.0);
            if q_tok > 0.0 {
                let alpha = (p_tok / q_tok).min(1.0);
                if rng_uniform() < alpha {
                    accepted_child = Some(c);
                    break;
                }
            }

            for (idx, &cid) in cand_ids.iter().enumerate() {
                if let Some(slot) = p_rem.get_mut(cid as usize) {
                    *slot = (*slot - q_norm[idx]).max(0.0);
                }
            }
            let rem_sum: f64 = p_rem.iter().sum();
            if rem_sum <= 1e-30 {
                p_rem = target_probs_fn(u);
                let s: f64 = p_rem.iter().sum();
                let denom = if s > 1e-30 { s } else { 1e-30 };
                for v in p_rem.iter_mut() {
                    *v /= denom;
                }
            } else {
                for v in p_rem.iter_mut() {
                    *v /= rem_sum;
                }
            }
            if let Some(pos) = matches_pos {
                q_work[pos] = 0.0;
            }
        }

        if let Some(c) = accepted_child {
            path.push(c);
            u = c;
            continue;
        }

        let bonus = sample_categorical(&p_rem, rng_uniform);
        return (path, bonus);
    }
}

/// Resolve the sparse target support row for tree node `node`.
///
/// A `SparseTargetP` holding one row is used directly (the per-node layout).
/// If it packs multiple rows, row `node` is selected when available, falling
/// back to row `0`.
fn target_sparse_row(sp: &SparseTargetP, node: usize) -> (&[u32], &[f64]) {
    let row = if sp.len() == 1 {
        0
    } else if node < sp.len() {
        node
    } else {
        0
    };
    match (sp.ids.get(row), sp.probs.get(row)) {
        (Some(ids), Some(probs)) => (ids.as_slice(), probs.as_slice()),
        _ => (&[], &[]),
    }
}

/// Clean, sort by token id, and merge duplicate ids in a sparse target row
/// without normalizing. Keeping this raw form lets residual-exhaustion resets
/// reproduce the dense verifier's exact re-normalization.
fn cleaned_sparse_pairs(ids: &[u32], probs: &[f64]) -> Vec<(u32, f64)> {
    let n = ids.len().min(probs.len());
    let mut pairs: Vec<(u32, f64)> = (0..n)
        .map(|i| {
            let raw = probs[i];
            let p = if raw.is_finite() && raw > 0.0 {
                raw
            } else {
                0.0
            };
            (ids[i], p)
        })
        .collect();
    pairs.sort_unstable_by_key(|&(id, _)| id);
    let mut merged: Vec<(u32, f64)> = Vec::with_capacity(pairs.len());
    for (id, p) in pairs {
        if let Some(last) = merged.last_mut() {
            if last.0 == id {
                last.1 += p;
                continue;
            }
        }
        merged.push((id, p));
    }
    merged
}

fn sparse_pairs_lookup(pairs: &[(u32, f64)], token: u32) -> f64 {
    match pairs.binary_search_by_key(&token, |&(id, _)| id) {
        Ok(i) => pairs[i].1,
        Err(_) => 0.0,
    }
}

fn sample_sparse_pairs<F: FnMut() -> f64>(
    pairs: &[(u32, f64)],
    rng_uniform: &mut F,
) -> u32 {
    if pairs.is_empty() {
        return 0;
    }
    let sum: f64 = pairs.iter().map(|&(_, p)| p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        // Match the dense categorical fallback on an all-zero/non-finite row.
        return 0;
    }
    let u = rng_uniform();
    let mut cdf = 0.0;
    for &(id, p) in pairs {
        cdf += p / sum;
        if u < cdf {
            return id;
        }
    }
    pairs.last().map_or(0, |&(id, _)| id)
}

enum TreeStep {
    Accept(usize),
    Bonus(u32),
}

fn verify_node_sparse(
    tree: &DraftTree,
    u: usize,
    sp: &SparseTargetP,
    rng_uniform: &mut impl FnMut() -> f64,
) -> TreeStep {
    let (row_ids, row_probs) = target_sparse_row(sp, u);
    // Sparse p_rem: at most the sparse support size entries, never a dense
    // vocabulary allocation.
    let orig = cleaned_sparse_pairs(row_ids, row_probs);
    let orig_sum: f64 = orig.iter().map(|&(_, p)| p).sum();
    let mut p_rem = orig.clone();
    if orig_sum > 0.0 {
        for (_, p) in p_rem.iter_mut() {
            *p /= orig_sum;
        }
    }

    let children = tree.children.get(u).map_or(&[][..], |ch| ch.as_slice());
    let branch = tree.branch_q.get(u).and_then(|b| b.as_ref());
    let (cand_ids, cand_q0) = match branch {
        Some((ids, probs)) if !children.is_empty() => (ids, probs),
        _ => {
            let bonus = sample_sparse_pairs(&p_rem, rng_uniform);
            return TreeStep::Bonus(bonus);
        }
    };

    let mut q_work = cand_q0.clone();
    for &c in children {
        let tok = tree.tokens.get(c).copied().unwrap_or(0);
        let q_total: f64 = q_work.iter().sum();
        if q_total <= 1e-30 {
            break;
        }
        let q_norm: Vec<f64> = q_work.iter().map(|v| v / q_total).collect();
        let matches_pos = cand_ids.iter().position(|&id| id == tok);
        let q_tok = matches_pos
            .and_then(|pos| q_norm.get(pos).copied())
            .unwrap_or(0.0);
        let p_tok = sparse_pairs_lookup(&p_rem, tok);
        if q_tok > 0.0 {
            let alpha = (p_tok / q_tok).min(1.0);
            if rng_uniform() < alpha {
                return TreeStep::Accept(c);
            }
        }

        // Rejection: subtract the normalized remaining draft q from p_rem for
        // every candidate id, clamping at zero.
        for (idx, &cid) in cand_ids.iter().enumerate() {
            if let Some(&q_val) = q_norm.get(idx) {
                if let Ok(pos) = p_rem.binary_search_by_key(&cid, |&(id, _)| id) {
                    let slot = &mut p_rem[pos].1;
                    *slot = (*slot - q_val).max(0.0);
                }
            }
        }
        let rem_sum: f64 = p_rem.iter().map(|&(_, p)| p).sum();
        if rem_sum <= 1e-30 {
            // Reset to the raw target row re-normalized exactly as
            // `verify_tree_stochastic` does on residual exhaustion.
            let denom = if orig_sum > 1e-30 { orig_sum } else { 1e-30 };
            p_rem = orig.iter().map(|&(id, p)| (id, p / denom)).collect();
        } else {
            for (_, p) in p_rem.iter_mut() {
                *p /= rem_sum;
            }
        }
        if let Some(pos) = matches_pos {
            if let Some(slot) = q_work.get_mut(pos) {
                *slot = 0.0;
            }
        }
    }

    let bonus = sample_sparse_pairs(&p_rem, rng_uniform);
    TreeStep::Bonus(bonus)
}

fn verify_node_dense(
    tree: &DraftTree,
    u: usize,
    target_probs_fn: &mut impl FnMut(usize) -> Vec<f64>,
    rng_uniform: &mut impl FnMut() -> f64,
) -> TreeStep {
    let mut p_rem = target_probs_fn(u);
    let p_sum: f64 = p_rem.iter().sum();
    if p_sum > 0.0 {
        for v in p_rem.iter_mut() {
            *v /= p_sum;
        }
    }

    let children = tree.children.get(u).map_or(&[][..], |ch| ch.as_slice());
    let branch = tree.branch_q.get(u).and_then(|b| b.as_ref());
    let (cand_ids, cand_q0) = match branch {
        Some((ids, probs)) if !children.is_empty() => (ids, probs),
        _ => {
            let bonus = sample_categorical(&p_rem, rng_uniform);
            return TreeStep::Bonus(bonus);
        }
    };

    let mut q_work = cand_q0.clone();
    for &c in children {
        let tok = tree.tokens.get(c).copied().unwrap_or(0) as usize;
        let q_total: f64 = q_work.iter().sum();
        if q_total <= 1e-30 {
            break;
        }
        let q_norm: Vec<f64> = q_work.iter().map(|v| v / q_total).collect();
        let matches_pos = cand_ids.iter().position(|&id| id as usize == tok);
        let q_tok = matches_pos
            .and_then(|pos| q_norm.get(pos).copied())
            .unwrap_or(0.0);
        let p_tok = p_rem.get(tok).copied().unwrap_or(0.0);
        if q_tok > 0.0 {
            let alpha = (p_tok / q_tok).min(1.0);
            if rng_uniform() < alpha {
                return TreeStep::Accept(c);
            }
        }

        for (idx, &cid) in cand_ids.iter().enumerate() {
            if let (Some(slot), Some(&q_val)) = (p_rem.get_mut(cid as usize), q_norm.get(idx)) {
                *slot = (*slot - q_val).max(0.0);
            }
        }
        let rem_sum: f64 = p_rem.iter().sum();
        if rem_sum <= 1e-30 {
            p_rem = target_probs_fn(u);
            let s: f64 = p_rem.iter().sum();
            let denom = if s > 1e-30 { s } else { 1e-30 };
            for v in p_rem.iter_mut() {
                *v /= denom;
            }
        } else {
            for v in p_rem.iter_mut() {
                *v /= rem_sum;
            }
        }
        if let Some(pos) = matches_pos {
            if let Some(slot) = q_work.get_mut(pos) {
                *slot = 0.0;
            }
        }
    }

    let bonus = sample_categorical(&p_rem, rng_uniform);
    TreeStep::Bonus(bonus)
}

/// Exact sparse counterpart of [`verify_tree_stochastic`] with zero dense
/// vocabulary allocations on the fast path.
///
/// At each visited node `u`, `target_sparse.get(u).and_then(|x| *x)` supplies a
/// sparse target support used directly as the residual distribution `p_rem`.
/// When no sparse target is available for `u`, `dense_fallback(u)` supplies
/// the dense target distribution and the identical dense residual loop runs.
///
/// Returns `(winning_path, bonus_token)` and is losslessly identical to
/// [`verify_tree_stochastic`] under the same target distributions and uniform
/// draw sequence.
pub fn verify_tree_stochastic_sparse(
    tree: &DraftTree,
    target_sparse: &[Option<&SparseTargetP>],
    mut dense_fallback: impl FnMut(usize) -> Vec<f64>,
    rng_uniform: &mut impl FnMut() -> f64,
) -> (Vec<usize>, u32) {
    let mut path = vec![0usize];
    let mut u = 0usize;
    loop {
        let step = match target_sparse.get(u).and_then(|x| *x) {
            Some(sp) => verify_node_sparse(tree, u, sp, rng_uniform),
            None => verify_node_dense(tree, u, &mut dense_fallback, rng_uniform),
        };
        match step {
            TreeStep::Accept(c) => {
                path.push(c);
                u = c;
            }
            TreeStep::Bonus(bonus) => return (path, bonus),
        }
    }
}

/// Exact support-only speculative-tree verification decision.
///
/// Returned by [`decide_tree_stochastic_from_support`]. The caller samples the
/// single final token from row `sample_row` of the tree's target logits:
///
/// * `is_bonus == true`: draw directly from `p_{sample_row}`;
/// * `is_bonus == false`: draw from the residual distribution
///   `max(0, eta * p_{sample_row}(v) - Q(v))` where `Q` is the sparse
///   `(token, weight)` vector in `q_row_to_subtract` (and `eta == 1.0`).
#[derive(Debug, Clone, PartialEq)]
pub struct TreeSupportDecision {
    /// Winning root-to-node path (starts at node `0`).
    pub path: Vec<usize>,
    /// Tree node whose target logits row supplies the final token draw.
    pub sample_row: usize,
    /// True when the final token is a direct bonus draw from `p_sample_row`.
    pub is_bonus: bool,
    /// Sparse residual subtraction `Q(v)` (empty for a bonus draw).
    pub q_row_to_subtract: Vec<(u32, f64)>,
    /// Scalar multiplier `eta` in `max(0, eta * p - Q)` (always `1.0` here).
    pub eta: f64,
    /// Unnormalized residual mass `sum_v max(0, eta p(v) - Q(v))` (`1.0` for
    /// a bonus draw).
    pub residual_mass: f64,
}

fn tree_support_pairs(ids: &[u32], probs: &[f64]) -> Vec<(u32, f64)> {
    let n = ids.len().min(probs.len());
    if n == 0 {
        return Vec::new();
    }
    let mut pairs: Vec<(u32, f64)> = (0..n)
        .filter_map(|i| {
            let raw = probs[i];
            if raw.is_finite() && raw > 0.0 {
                Some((ids[i], raw))
            } else {
                None
            }
        })
        .collect();
    pairs.sort_unstable_by_key(|&(id, _)| id);
    let mut merged: Vec<(u32, f64)> = Vec::with_capacity(pairs.len());
    for (id, p) in pairs {
        if let Some(last) = merged.last_mut()
            && last.0 == id
        {
            last.1 += p;
            continue;
        }
        merged.push((id, p));
    }
    merged
}

fn tree_support_lookup(pairs: &[(u32, f64)], token: u32) -> f64 {
    match pairs.binary_search_by_key(&token, |&(id, _)| id) {
        Ok(i) => pairs[i].1,
        Err(_) => 0.0,
    }
}

fn tree_sparse_lookup(pairs: &[(u32, f64)], token: u32) -> f64 {
    pairs
        .iter()
        .find(|&&(id, _)| id == token)
        .map_or(0.0, |&(_, q)| q)
}

fn tree_sparse_add(pairs: &mut Vec<(u32, f64)>, token: u32, delta: f64) {
    if delta == 0.0 || !delta.is_finite() {
        return;
    }
    if let Some((_, q)) = pairs.iter_mut().find(|(id, _)| *id == token) {
        *q += delta;
    } else {
        pairs.push((token, delta));
    }
}

/// Exact support-only SpecInfer without-replacement tree verification
/// decision.
///
/// Walks the draft tree top-down using only `p_node(v)` evaluated on
/// `supp(q_node)` (plus child tokens needed by the walk), as provided by
/// [`SupportTargetP`] rows indexed by tree node id. Never materializes dense
/// target vectors.
///
/// The acceptance/rejection walk matches [`verify_tree_stochastic_sparse`] /
/// [`verify_tree_stochastic`] draw-for-draw and returns the exact accepted
/// path plus the single winning residual/bonus draw descriptor for the stop
/// node. The caller draws the final sampling uniform separately (the same
/// position where the dense/sparse verifiers sample their final token).
pub fn decide_tree_stochastic_from_support(
    tree: &DraftTree,
    target_support: &SupportTargetP,
    rng_uniform: &mut impl FnMut() -> f64,
) -> TreeSupportDecision {
    let mut path = vec![0usize];
    let mut u = 0usize;
    loop {
        let (row_ids, row_probs) = match (
            target_support.ids.get(u),
            target_support.probs.get(u),
        ) {
            (Some(ids), Some(probs)) => (ids.as_slice(), probs.as_slice()),
            _ => (&[][..], &[][..]),
        };
        let p_pairs = tree_support_pairs(row_ids, row_probs);
        let support_p_sum: f64 = p_pairs.iter().map(|&(_, p)| p).sum();
        let outside0 = (1.0 - support_p_sum).max(0.0);

        let children = tree.children.get(u).map_or(&[][..], |ch| ch.as_slice());
        let branch = tree.branch_q.get(u).and_then(|b| b.as_ref());
        let (cand_ids, cand_q0) = match branch {
            Some((ids, probs)) if !children.is_empty() => {
                (ids.as_slice(), probs.as_slice())
            }
            _ => {
                return TreeSupportDecision {
                    path,
                    sample_row: u,
                    is_bonus: true,
                    q_row_to_subtract: Vec::new(),
                    eta: 1.0,
                    residual_mass: 1.0,
                };
            }
        };

        let mut q_work: Vec<f64> = cand_q0.to_vec();
        // Residual representation: p_rem(v) = max(0, p_u(v) - Q(v)) / mass.
        let mut q_acc: Vec<(u32, f64)> = Vec::new();
        let mut mass = 1.0f64;
        let mut accepted_child: Option<usize> = None;

        for &c in children {
            let tok = tree.tokens.get(c).copied().unwrap_or(0);
            let q_total: f64 = q_work.iter().sum();
            if q_total <= 1e-30 {
                break;
            }
            let matches_pos = cand_ids.iter().position(|&id| id == tok);
            let q_tok = matches_pos
                .and_then(|pos| q_work.get(pos).copied())
                .map(|v| v / q_total)
                .unwrap_or(0.0);
            let p_tok = if mass > 0.0 {
                let p = tree_support_lookup(&p_pairs, tok);
                let q = tree_sparse_lookup(&q_acc, tok);
                ((p - q).max(0.0)) / mass
            } else {
                0.0
            };
            if q_tok > 0.0 {
                let alpha = (p_tok / q_tok).min(1.0);
                if rng_uniform() < alpha {
                    accepted_child = Some(c);
                    break;
                }
            }

            // Rejection: Q' = Q + mass * q_norm over the candidate support.
            for (idx, &cid) in cand_ids.iter().enumerate() {
                let qv = q_work.get(idx).copied().unwrap_or(0.0) / q_total;
                if qv > 0.0 {
                    tree_sparse_add(&mut q_acc, cid, mass * qv);
                }
            }
            let mut new_mass = outside0;
            for &(id, p) in &p_pairs {
                let q = tree_sparse_lookup(&q_acc, id);
                let diff = p - q;
                if diff > 0.0 {
                    new_mass += diff;
                }
            }
            let rem_sum = if mass > 0.0 { new_mass / mass } else { 0.0 };
            if rem_sum <= 1e-30 {
                // Residual exhaustion resets to the raw target row.
                q_acc.clear();
                mass = 1.0;
            } else {
                mass = new_mass;
            }
            if let Some(pos) = matches_pos
                && let Some(slot) = q_work.get_mut(pos)
            {
                *slot = 0.0;
            }
        }

        if let Some(c) = accepted_child {
            path.push(c);
            u = c;
            continue;
        }

        let mut q_row: Vec<(u32, f64)> = q_acc
            .into_iter()
            .filter(|&(_, q)| q.is_finite() && q > 0.0)
            .collect();
        q_row.sort_unstable_by_key(|&(id, _)| id);
        if q_row.is_empty() {
            return TreeSupportDecision {
                path,
                sample_row: u,
                is_bonus: true,
                q_row_to_subtract: Vec::new(),
                eta: 1.0,
                residual_mass: 1.0,
            };
        }
        return TreeSupportDecision {
            path,
            sample_row: u,
            is_bonus: false,
            q_row_to_subtract: q_row,
            eta: 1.0,
            residual_mass: mass,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tree() -> DraftTree {
        // Root 0 (tok=10)
        //   |-- 1 (tok=20)
        //   |    |-- 3 (tok=30)
        //   |    `-- 4 (tok=31)
        //   `-- 2 (tok=21)
        //        `-- 5 (tok=40)
        //             `-- 6 (tok=50)
        DraftTree::new(
            vec![10, 20, 21, 30, 31, 40, 50],
            vec![-1, 0, 0, 1, 1, 2, 5],
            vec![0, 1, 1, 2, 2, 2, 3],
            vec![
                vec![1, 2],
                vec![3, 4],
                vec![5],
                vec![],
                vec![],
                vec![6],
                vec![],
            ],
        )
    }

    #[test]
    fn tree_structure_helpers() {
        let tree = sample_tree();
        assert_eq!(tree.num_nodes(), 7);
        assert_eq!(tree.max_depth(), 3);
        assert!(!tree.is_linear());
        assert_eq!(tree.ancestors(0), vec![0]);
        assert_eq!(tree.ancestors(4), vec![0, 1, 4]);
        assert_eq!(tree.ancestors(6), vec![0, 2, 5, 6]);
        assert_eq!(tree.linear_drafts(), vec![20, 30]);

        let lin = DraftTree::new(
            vec![10, 20, 30],
            vec![-1, 0, 1],
            vec![0, 1, 2],
            vec![vec![1], vec![2], vec![]],
        );
        assert!(lin.is_linear());
        assert_eq!(lin.max_depth(), 2);
        assert_eq!(lin.linear_drafts(), vec![20, 30]);

        let rows = tree.attention_mask_rows();
        assert_eq!(rows.len(), 7);
        assert!(rows[0][0]);
        assert!(!rows[0][1]);
        assert!(rows[4][0] && rows[4][1] && rows[4][4]);
        assert!(!rows[4][2] && !rows[4][3]);
        assert_eq!(tree.kv_compaction_plan(&[0, 2, 5, 6]), vec![0, 2, 5, 6]);
    }

    #[test]
    fn greedy_tree_verify_selects_exact_matching_branch() {
        let tree = sample_tree();
        let argmax = [21, 30, 40, 77, 88, 50, 99];
        let (path, bonus) = verify_tree_greedy(&tree, &argmax);
        assert_eq!(path, vec![0, 2, 5, 6]);
        assert_eq!(bonus, 99);

        let argmax2 = [42, 30, 40, 77, 88, 50, 99];
        let (path2, bonus2) = verify_tree_greedy(&tree, &argmax2);
        assert_eq!(path2, vec![0]);
        assert_eq!(bonus2, 42);

        let argmax3 = [20, 31, 40, 77, 88, 50, 99];
        let (path3, bonus3) = verify_tree_greedy(&tree, &argmax3);
        assert_eq!(path3, vec![0, 1, 4]);
        assert_eq!(bonus3, 88);
    }

    fn sample_cat_test(probs: &[f64], rng: &mut impl FnMut() -> f64) -> usize {
        sample_categorical(probs, rng) as usize
    }

    #[test]
    fn exact_stochastic_tree_marginal_matches_target() {
        // V=4, branch width=2, exact enumeration over every ordered without-replacement
        // child draw, every root accept/reject cell, and every bonus interval.
        let p = [0.35, 0.28, 0.22, 0.15];
        let q = [0.12, 0.38, 0.30, 0.20];
        let cand_ids: Vec<u32> = (0..4).collect();
        let vocab = p.len();
        let mut marginal = vec![0.0; vocab];

        // Enumerate ordered child lists of length 2 drawn without replacement from q.
        for c0 in 0..vocab {
            if q[c0] <= 0.0 {
                continue;
            }
            let p_first = q[c0];
            let remaining_sum: f64 = (0..vocab).filter(|&v| v != c0).map(|v| q[v]).sum();
            if remaining_sum <= 1e-12 {
                continue;
            }
            for c1 in 0..vocab {
                if c1 == c0 || q[c1] <= 0.0 {
                    continue;
                }
                let tree_prob = p_first * (q[c1] / remaining_sum);
                let tree = DraftTree {
                    tokens: vec![99, c0 as u32, c1 as u32],
                    parents: vec![-1, 0, 0],
                    depths: vec![0, 1, 1],
                    children: vec![vec![1, 2], vec![], vec![]],
                    branch_q: vec![
                        Some((cand_ids.clone(), q.to_vec())),
                        None,
                        None,
                    ],
                };
                let target = |_u: usize| p.to_vec();

                // Recursively enumerate the sequential residual verification at root.
                #[allow(clippy::too_many_arguments)]
                fn walk(
                    tree: &DraftTree,
                    p: &[f64],
                    q: &[f64],
                    cand_ids: &[u32],
                    target: &dyn Fn(usize) -> Vec<f64>,
                    idx: usize,
                    p_rem: Vec<f64>,
                    q_work: Vec<f64>,
                    prob: f64,
                    tree_prob: f64,
                    rng_prefix: &mut Vec<f64>,
                    marginal: &mut [f64],
                ) {
                    let children = &tree.children[0];
                    if idx >= children.len() {
                        // All children rejected: bonus from p_rem.
                        let s: f64 = p_rem.iter().sum();
                        if s > 0.0 && s.is_finite() {
                            let mut prev = 0.0;
                            for (tok, &pv) in p_rem.iter().enumerate() {
                                let pr = pv / s;
                                if pr > 0.0 {
                                    let u = prev + pr * 0.5;
                                    prev += pr;
                                    let mut vals = rng_prefix.clone();
                                    vals.push(u);
                                    let mut pos = 0usize;
                                    let mut rng = || {
                                        let v = vals.get(pos).copied().unwrap_or(0.0);
                                        pos += 1;
                                        v
                                    };
                                    let (path, bonus) =
                                        verify_tree_stochastic(tree, target, &mut rng);
                                    assert_eq!(path, vec![0]);
                                    assert_eq!(bonus as usize, tok);
                                    marginal[tok] += tree_prob * prob * pr;
                                }
                            }
                        } else {
                            let mut best = 0usize;
                            let mut bv = f64::NEG_INFINITY;
                            for (tok, &pv) in p_rem.iter().enumerate() {
                                if pv > bv {
                                    bv = pv;
                                    best = tok;
                                }
                            }
                            let mut vals = rng_prefix.clone();
                            vals.push(0.5);
                            let mut pos = 0usize;
                            let mut rng = || {
                                let v = vals.get(pos).copied().unwrap_or(0.0);
                                pos += 1;
                                v
                            };
                            let (path, bonus) = verify_tree_stochastic(tree, target, &mut rng);
                            assert_eq!(path, vec![0]);
                            assert_eq!(bonus as usize, best);
                            marginal[best] += tree_prob * prob;
                        }
                        return;
                    }

                    let c = children[idx];
                    let tok = tree.tokens[c] as usize;
                    let q_total: f64 = q_work.iter().sum();
                    if q_total <= 1e-30 {
                        walk(
                            tree, p, q, cand_ids, target, children.len(), p_rem, q_work, prob,
                            tree_prob, rng_prefix, marginal,
                        );
                        return;
                    }
                    let q_norm: Vec<f64> = q_work.iter().map(|v| v / q_total).collect();
                    let matches_pos = cand_ids.iter().position(|&id| id as usize == tok);
                    let q_tok = matches_pos.map_or(0.0, |pos| q_norm[pos]);
                    let p_tok = p_rem.get(tok).copied().unwrap_or(0.0);

                    if q_tok > 0.0 {
                        let alpha = (p_tok / q_tok).min(1.0);
                        // Accept branch.
                        if alpha > 0.0 {
                            let mut vals = rng_prefix.clone();
                            vals.push(alpha * 0.5);
                            // Leaf bonus draw (value does not affect the first emitted token).
                            vals.push(0.0);
                            let mut pos = 0usize;
                            let mut rng = || {
                                let v = vals.get(pos).copied().unwrap_or(0.0);
                                pos += 1;
                                v
                            };
                            let (path, _bonus) = verify_tree_stochastic(tree, target, &mut rng);
                            assert_eq!(path.len(), 2);
                            assert_eq!(path[1], c);
                            marginal[tok] += tree_prob * prob * alpha;
                        }
                        // Reject branch.
                        if alpha < 1.0 {
                            let mut p_next = p_rem.clone();
                            for (j, &cid) in cand_ids.iter().enumerate() {
                                let slot = &mut p_next[cid as usize];
                                *slot = (*slot - q_norm[j]).max(0.0);
                            }
                            let rem_sum: f64 = p_next.iter().sum();
                            if rem_sum <= 1e-30 {
                                p_next = target(0);
                                let s: f64 = p_next.iter().sum();
                                let denom = if s > 1e-30 { s } else { 1e-30 };
                                for v in p_next.iter_mut() {
                                    *v /= denom;
                                }
                            } else {
                                for v in p_next.iter_mut() {
                                    *v /= rem_sum;
                                }
                            }
                            let mut q_next = q_work.clone();
                            if let Some(mp) = matches_pos {
                                q_next[mp] = 0.0;
                            }
                            rng_prefix.push((alpha + 1.0) * 0.5);
                            walk(
                                tree, p, q, cand_ids, target, idx + 1, p_next, q_next,
                                prob * (1.0 - alpha), tree_prob, rng_prefix, marginal,
                            );
                            rng_prefix.pop();
                        }
                    } else {
                        let mut p_next = p_rem.clone();
                        for (j, &cid) in cand_ids.iter().enumerate() {
                            let slot = &mut p_next[cid as usize];
                            *slot = (*slot - q_norm[j]).max(0.0);
                        }
                        let rem_sum: f64 = p_next.iter().sum();
                        if rem_sum <= 1e-30 {
                            p_next = target(0);
                            let s: f64 = p_next.iter().sum();
                            let denom = if s > 1e-30 { s } else { 1e-30 };
                            for v in p_next.iter_mut() {
                                *v /= denom;
                            }
                        } else {
                            for v in p_next.iter_mut() {
                                *v /= rem_sum;
                            }
                        }
                        let mut q_next = q_work.clone();
                        if let Some(mp) = matches_pos {
                            q_next[mp] = 0.0;
                        }
                        walk(
                            tree, p, q, cand_ids, target, idx + 1, p_next, q_next, prob,
                            tree_prob, rng_prefix, marginal,
                        );
                    }
                }

                walk(
                    &tree,
                    &p,
                    &q,
                    &cand_ids,
                    &target,
                    0,
                    p.to_vec(),
                    q.to_vec(),
                    1.0,
                    tree_prob,
                    &mut Vec::new(),
                    &mut marginal,
                );
            }
        }

        let total: f64 = marginal.iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "total={total}");
        let max_err = marginal
            .iter()
            .zip(p.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-12, "max_err={max_err} marginal={marginal:?}");
    }

    #[test]
    fn stochastic_tree_leaf_samples_exact_target() {
        // A linear tree with one child and a branch distribution where p > q:
        // accepting the child then sampling a leaf bonus must equal target.
        let p = [0.5, 0.3, 0.2];
        let q = [0.2, 0.4, 0.4];
        let cand_ids: Vec<u32> = (0..3).collect();
        let mut tree = DraftTree::new(
            vec![9, 1],
            vec![-1, 0],
            vec![0, 1],
            vec![vec![1], vec![]],
        );
        tree.branch_q = vec![Some((cand_ids, q.to_vec())), None];
        let target = |u: usize| -> Vec<f64> {
            if u == 0 {
                p.to_vec()
            } else {
                vec![0.1, 0.2, 0.7]
            }
        };
        // Force accept child 1 (alpha = p[1]/q[1] = 0.75), then bonus token 2 at leaf.
        let vals = vec![0.1, 0.9];
        let mut idx = 0usize;
        let mut rng = || {
            let v = vals.get(idx).copied().unwrap_or(0.0);
            idx += 1;
            v
        };
        let (path, bonus) = verify_tree_stochastic(&tree, target, &mut rng);
        assert_eq!(path, vec![0, 1]);
        assert_eq!(bonus, 2);
        // Reject child -> root residual: max(0, p-q) = [.3,0,0] -> bonus 0.
        let vals = vec![0.9];
        let mut idx = 0usize;
        let mut rng = || {
            let v = vals.get(idx).copied().unwrap_or(0.0);
            idx += 1;
            v
        };
        let (path, bonus) = verify_tree_stochastic(&tree, target, &mut rng);
        assert_eq!(path, vec![0]);
        assert_eq!(bonus, 0);
        assert_eq!(sample_cat_test(&[0.0, 1.0], &mut || 0.2), 1);
    }

    #[test]
    fn stochastic_tree_matches_python_reference_small_hand_case() {
        // Fixed tree children [A=0, B=1] with branch q over {A,B,C}, target p;
        // force decisions and compare to the documented sequential residual math.
        let p = [0.2, 0.3, 0.5];
        let q = [0.5, 0.3, 0.2];
        let cand_ids: Vec<u32> = vec![0, 1, 2];
        let tree = DraftTree {
            tokens: vec![99, 0, 1],
            parents: vec![-1, 0, 0],
            depths: vec![0, 1, 1],
            children: vec![vec![1, 2], vec![], vec![]],
            branch_q: vec![Some((cand_ids, q.to_vec())), None, None],
        };
        let target = |_u: usize| p.to_vec();
        // A rejected (u=.9 > .4), B rejected (q_norm B=.6, p_tok B=0 -> alpha 0),
        // bonus C from residual.
        let vals = vec![0.9, 0.5, 0.5];
        let mut idx = 0usize;
        let mut rng = || {
            let v = vals.get(idx).copied().unwrap_or(0.0);
            idx += 1;
            v
        };
        let (path, bonus) = verify_tree_stochastic(&tree, target, &mut rng);
        assert_eq!(path, vec![0]);
        assert_eq!(bonus, 2);

        // Accept A with u < 0.4.
        let vals = vec![0.1, 0.0];
        let mut idx = 0usize;
        let mut rng = || {
            let v = vals.get(idx).copied().unwrap_or(0.0);
            idx += 1;
            v
        };
        let (path, bonus) = verify_tree_stochastic(&tree, target, &mut rng);
        assert_eq!(path, vec![0, 1]);
        assert_eq!(bonus, 0);
    }

    #[test]
    fn stochastic_tree_uses_exact_residual_order() {
        // Sanity check that branch_q None / leaf falls back to direct target sampling.
        let tree = DraftTree::new(vec![7], vec![-1], vec![0], vec![vec![]]);
        let target = |_u: usize| vec![0.0, 0.25, 0.75];
        let vals = vec![0.1];
        let mut idx = 0usize;
        let mut rng = || {
            let v = vals.get(idx).copied().unwrap_or(0.0);
            idx += 1;
            v
        };
        let (path, bonus) = verify_tree_stochastic(&tree, target, &mut rng);
        assert_eq!(path, vec![0]);
        assert_eq!(bonus, 1);
    }

    fn assert_tree_invariants(tree: &DraftTree) {
        let n = tree.num_nodes();
        assert_eq!(tree.parents.len(), n);
        assert_eq!(tree.depths.len(), n);
        assert_eq!(tree.children.len(), n);
        assert_eq!(tree.branch_q.len(), n);
        if n == 0 {
            return;
        }
        assert_eq!(tree.parents[0], -1);
        assert_eq!(tree.depths[0], 0);
        for i in 1..n {
            let p = tree.parents[i];
            assert!(p >= 0 && (p as usize) < i, "bad parent {p} for node {i}");
            let p = p as usize;
            assert_eq!(
                tree.depths[i],
                tree.depths[p] + 1,
                "bad depth for node {i}"
            );
            assert_eq!(
                tree.children[p].iter().filter(|&&c| c == i).count(),
                1,
                "node {i} missing/multiple under parent {p}"
            );
        }
        for (u, ch) in tree.children.iter().enumerate() {
            for &c in ch {
                assert!(c < n);
                assert_eq!(tree.parents[c] as usize, u);
            }
            let mut toks: Vec<u32> = ch.iter().map(|&c| tree.tokens[c]).collect();
            let before = toks.len();
            toks.sort_unstable();
            toks.dedup();
            assert_eq!(toks.len(), before, "duplicate sibling tokens at node {u}");
        }
    }

    #[test]
    fn ancestor_bitmasks_linear_and_branching() {
        let tree = sample_tree();
        let masks = tree.ancestor_bitmasks();
        assert_eq!(masks, vec![1, 3, 5, 11, 19, 37, 101]);
        for (i, &mask) in masks.iter().enumerate() {
            let mut expected = 0u32;
            for a in tree.ancestors(i) {
                expected |= 1u32 << a;
            }
            assert_eq!(mask, expected);
        }

        let linear = DraftTree::new(
            vec![0, 1, 2, 3],
            vec![-1, 0, 1, 2],
            vec![0, 1, 2, 3],
            vec![vec![1], vec![2], vec![3], vec![]],
        );
        assert_eq!(linear.ancestor_bitmasks(), vec![1, 3, 7, 15]);

        // A 32-node chain uses every bit, including bit 31.
        let n = 32usize;
        let chain = DraftTree::new(
            (0..n as u32).collect(),
            (0..n)
                .map(|i| if i == 0 { -1 } else { (i - 1) as i32 })
                .collect(),
            (0..n as u16).collect(),
            (0..n)
                .map(|i| if i + 1 < n { vec![i + 1] } else { Vec::new() })
                .collect(),
        );
        let chain_masks = chain.ancestor_bitmasks();
        assert_eq!(chain_masks[30], (1u32 << 31) - 1);
        assert_eq!(chain_masks[31], u32::MAX);
    }

    #[test]
    fn free_sibling_builder_high_confidence_q_stays_linear() {
        let cfg = FreeSiblingTreeConfig::default();
        assert_eq!(cfg.max_tree_nodes, 10);
        assert_eq!(cfg.d1_branch_top1_thresh, 0.78);
        assert_eq!(cfg.d1_third_branch_top1_thresh, 0.48);
        assert_eq!(cfg.d2_branch_top1_thresh, 0.68);
        assert_eq!(cfg.d2_third_branch_top1_thresh, 0.40);
        assert_eq!(cfg.d3_branch_top1_thresh, 0.60);
        assert_eq!(cfg.min_sibling_prob, 0.08);
        assert_eq!(cfg.min_expected_sibling_yield, 0.09);

        let q = vec![
            SparseDraftQ::new(vec![vec![10, 11]], vec![vec![0.90, 0.10]]),
            SparseDraftQ::new(vec![vec![20, 21]], vec![vec![0.95, 0.05]]),
            SparseDraftQ::new(vec![vec![30, 31]], vec![vec![0.99, 0.01]]),
        ];
        let tree = build_free_sibling_tree(7, &[10, 20, 30], &q, &cfg);
        assert_tree_invariants(&tree);
        assert_eq!(tree.num_nodes(), 4);
        assert!(tree.is_linear());
        assert_eq!(tree.tokens, vec![7, 10, 20, 30]);
        assert_eq!(tree.parents, vec![-1, 0, 1, 2]);
        assert_eq!(tree.depths, vec![0, 1, 2, 3]);
        assert_eq!(tree.children, vec![vec![1], vec![2], vec![3], vec![]]);
        assert_eq!(tree.branch_q[0], Some((vec![10, 11], vec![0.90, 0.10])));
        assert_eq!(tree.branch_q[1], Some((vec![20, 21], vec![0.95, 0.05])));
        assert_eq!(tree.branch_q[2], Some((vec![30, 31], vec![0.99, 0.01])));
        assert_eq!(tree.branch_q[3], None);

        // Top-1 exactly at the threshold does not add a sibling.
        let q_boundary = vec![
            SparseDraftQ::new(vec![vec![10, 11]], vec![vec![0.78, 0.22]]),
            SparseDraftQ::new(vec![vec![20, 21]], vec![vec![0.68, 0.32]]),
        ];
        let boundary = build_free_sibling_tree(7, &[10, 20], &q_boundary, &cfg);
        assert_tree_invariants(&boundary);
        assert!(boundary.is_linear());
        assert_eq!(boundary.num_nodes(), 3);
    }

    #[test]
    fn free_sibling_builder_uncertain_q_attaches_siblings() {
        let cfg = FreeSiblingTreeConfig::default();
        let q = vec![
            SparseDraftQ::new(
                vec![vec![10, 11, 12, 13]],
                vec![vec![0.40, 0.30, 0.20, 0.10]],
            ),
            SparseDraftQ::new(vec![vec![20, 21, 22]], vec![vec![0.60, 0.30, 0.10]]),
            SparseDraftQ::new(vec![vec![30, 31]], vec![vec![0.90, 0.10]]),
        ];
        let tree = build_free_sibling_tree(7, &[10, 20, 30], &q, &cfg);
        assert_tree_invariants(&tree);
        assert_eq!(tree.num_nodes(), 7);
        assert_eq!(tree.tokens, vec![7, 10, 20, 30, 11, 12, 21]);
        assert_eq!(tree.parents, vec![-1, 0, 1, 2, 0, 0, 1]);
        assert_eq!(tree.depths, vec![0, 1, 2, 3, 1, 1, 2]);
        assert_eq!(tree.children[0], vec![1, 4, 5]);
        assert_eq!(tree.children[1], vec![2, 6]);
        assert_eq!(tree.children[2], vec![3]);
        assert_eq!(
            tree.branch_q[0],
            Some((vec![10, 11, 12, 13], vec![0.40, 0.30, 0.20, 0.10]))
        );
        assert_eq!(
            tree.branch_q[1],
            Some((vec![20, 21, 22], vec![0.60, 0.30, 0.10]))
        );
        assert_eq!(
            tree.branch_q[2],
            Some((vec![30, 31], vec![0.90, 0.10]))
        );
        assert_eq!(tree.branch_q[3], None);
        assert_eq!(tree.branch_q[4], None);
        assert_eq!(tree.branch_q[5], None);
        assert_eq!(tree.branch_q[6], None);
        // Primary trunk is always nodes 1..=3.
        assert_eq!(
            &tree.tokens[1..=3],
            &[10, 20, 30],
            "primary trunk must remain contiguous"
        );
    }

    #[test]
    fn free_sibling_builder_greedy_empty_q_one_hot() {
        let cfg = FreeSiblingTreeConfig::default();

        let tree_empty_slice = build_free_sibling_tree(7, &[10, 20], &[], &cfg);
        assert_tree_invariants(&tree_empty_slice);
        assert_eq!(tree_empty_slice.num_nodes(), 3);
        assert!(tree_empty_slice.is_linear());
        assert_eq!(tree_empty_slice.tokens, vec![7, 10, 20]);
        assert_eq!(
            tree_empty_slice.branch_q,
            vec![
                Some((vec![10], vec![1.0])),
                Some((vec![20], vec![1.0])),
                None,
            ]
        );

        let default_rows = vec![SparseDraftQ::default(), SparseDraftQ::default()];
        let tree_default_rows = build_free_sibling_tree(7, &[10, 20], &default_rows, &cfg);
        assert_tree_invariants(&tree_default_rows);
        assert_eq!(tree_default_rows.num_nodes(), 3);
        assert_eq!(tree_default_rows.tokens, vec![7, 10, 20]);
        assert_eq!(
            tree_default_rows.branch_q,
            vec![
                Some((vec![10], vec![1.0])),
                Some((vec![20], vec![1.0])),
                None,
            ]
        );

        let single_empty = vec![SparseDraftQ::default()];
        let tree_single_empty = build_free_sibling_tree(7, &[10, 20], &single_empty, &cfg);
        assert_tree_invariants(&tree_single_empty);
        assert_eq!(tree_single_empty.num_nodes(), 3);
        assert_eq!(
            tree_single_empty.branch_q,
            vec![
                Some((vec![10], vec![1.0])),
                Some((vec![20], vec![1.0])),
                None,
            ]
        );
    }

    #[test]
    fn free_sibling_builder_respects_max_tree_nodes_cap() {
        let q = vec![
            SparseDraftQ::new(
                vec![vec![10, 11, 12, 13]],
                vec![vec![0.50, 0.30, 0.15, 0.05]],
            ),
            SparseDraftQ::new(vec![vec![20, 21, 22]], vec![vec![0.60, 0.30, 0.10]]),
            SparseDraftQ::new(vec![vec![30, 31]], vec![vec![0.90, 0.10]]),
        ];

        let cfg4 = FreeSiblingTreeConfig {
            max_tree_nodes: 4,
            ..Default::default()
        };
        let t4 = build_free_sibling_tree(7, &[10, 20, 30], &q, &cfg4);
        assert_tree_invariants(&t4);
        assert_eq!(t4.num_nodes(), 4);
        assert!(t4.is_linear());
        assert_eq!(t4.tokens, vec![7, 10, 20, 30]);

        let cfg5 = FreeSiblingTreeConfig {
            max_tree_nodes: 5,
            ..Default::default()
        };
        let t5 = build_free_sibling_tree(7, &[10, 20, 30], &q, &cfg5);
        assert_tree_invariants(&t5);
        assert_eq!(t5.num_nodes(), 5);
        assert_eq!(t5.tokens, vec![7, 10, 20, 30, 11]);
        assert_eq!(t5.children[0], vec![1, 4]);

        let cfg3 = FreeSiblingTreeConfig {
            max_tree_nodes: 3,
            ..Default::default()
        };
        let t3 = build_free_sibling_tree(7, &[10, 20, 30], &q, &cfg3);
        assert_tree_invariants(&t3);
        assert_eq!(t3.tokens, vec![7, 10, 20]);
        assert_eq!(t3.parents, vec![-1, 0, 1]);
        assert_eq!(t3.depths, vec![0, 1, 2]);
        assert_eq!(t3.branch_q[2], None);

        // Builder caps at 16 total nodes even when configured larger.
        let drafts: Vec<u32> = (100..120).collect();
        let empty_q: Vec<SparseDraftQ> = Vec::new();
        let cfg_big = FreeSiblingTreeConfig {
            max_tree_nodes: 64,
            ..Default::default()
        };
        let tbig = build_free_sibling_tree(7, &drafts, &empty_q, &cfg_big);
        assert_tree_invariants(&tbig);
        assert_eq!(tbig.num_nodes(), 16);
        assert_eq!(tbig.tokens[1..], drafts[..15]);
        assert_eq!(
            tbig.branch_q[14],
            Some((vec![drafts[14]], vec![1.0]))
        );
        assert_eq!(tbig.branch_q[15], None);
    }

    #[test]
    fn free_sibling_builder_filters_min_prob_and_dedups_candidates() {
        let cfg = FreeSiblingTreeConfig::default();
        // Duplicate candidate id 11 is merged; both remaining candidates qualify.
        let q = vec![
            SparseDraftQ::new(
                vec![vec![10, 11, 11, 12]],
                vec![vec![0.40, 0.25, 0.15, 0.20]],
            ),
            SparseDraftQ::new(vec![vec![20, 21]], vec![vec![0.90, 0.10]]),
        ];
        let tree = build_free_sibling_tree(7, &[10, 20], &q, &cfg);
        assert_tree_invariants(&tree);
        assert_eq!(tree.tokens, vec![7, 10, 20, 11, 12]);
        assert_eq!(tree.parents, vec![-1, 0, 1, 0, 0]);
        assert_eq!(tree.depths, vec![0, 1, 2, 1, 1]);
        assert_eq!(tree.children[0], vec![1, 3, 4]);
        assert_eq!(tree.children[1], vec![2]);
        assert_eq!(
            tree.branch_q[0],
            Some((vec![10, 11, 11, 12], vec![0.40, 0.25, 0.15, 0.20]))
        );

        // Candidates below min_sibling_prob are filtered even when the third-
        // branch threshold is satisfied.
        let q_min = vec![SparseDraftQ::new(
            vec![vec![10, 11, 12]],
            vec![vec![0.40, 0.57, 0.03]],
        )];
        let tree_min = build_free_sibling_tree(7, &[10], &q_min, &cfg);
        assert_tree_invariants(&tree_min);
        assert_eq!(tree_min.tokens, vec![7, 10, 11]);
        assert_eq!(tree_min.children[0], vec![1, 2]);
    }

    #[test]
    fn free_sibling_builder_accepts_whole_block_q_layout() {
        let q = vec![SparseDraftQ::new(
            vec![vec![10, 11, 12], vec![20, 21, 22], vec![30, 31]],
            vec![
                vec![0.40, 0.35, 0.25],
                vec![0.60, 0.30, 0.10],
                vec![0.90, 0.10],
            ],
        )];
        let tree = build_free_sibling_tree(
            7,
            &[10, 20, 30],
            &q,
            &FreeSiblingTreeConfig::default(),
        );
        assert_tree_invariants(&tree);
        assert_eq!(tree.tokens, vec![7, 10, 20, 30, 11, 12, 21]);
        assert_eq!(tree.parents, vec![-1, 0, 1, 2, 0, 0, 1]);
        assert_eq!(tree.depths, vec![0, 1, 2, 3, 1, 1, 2]);
        assert_eq!(tree.children[0], vec![1, 4, 5]);
        assert_eq!(tree.children[1], vec![2, 6]);
        assert_eq!(
            tree.branch_q[1],
            Some((vec![20, 21, 22], vec![0.60, 0.30, 0.10]))
        );
        assert_eq!(
            tree.branch_q[2],
            Some((vec![30, 31], vec![0.90, 0.10]))
        );
    }

    fn sparse_node_from_dense(row: &[f64]) -> SparseTargetP {
        let mut ids = Vec::new();
        let mut probs = Vec::new();
        for (tok, &p) in row.iter().enumerate() {
            if p > 0.0 {
                ids.push(tok as u32);
                probs.push(p);
            }
        }
        SparseTargetP::new(vec![ids], vec![probs])
    }

    fn assert_sparse_parity(
        tree: &DraftTree,
        dense_targets: &[Vec<f64>],
        sparse_enabled: &[bool],
        uniforms: &[f64],
    ) -> (Vec<usize>, u32) {
        let sparse_rows: Vec<SparseTargetP> = dense_targets
            .iter()
            .map(|row| sparse_node_from_dense(row))
            .collect();

        let mut dense_idx = 0usize;
        let mut dense_rng = || {
            let v = uniforms.get(dense_idx).copied().unwrap_or(0.0);
            dense_idx += 1;
            v
        };
        let dense_out = verify_tree_stochastic(
            tree,
            |u| dense_targets.get(u).cloned().unwrap_or_default(),
            &mut dense_rng,
        );
        let dense_draws = dense_idx;

        let sparse_refs: Vec<Option<&SparseTargetP>> = sparse_rows
            .iter()
            .enumerate()
            .map(|(i, sp)| {
                if sparse_enabled.get(i).copied().unwrap_or(true) {
                    Some(sp)
                } else {
                    None
                }
            })
            .collect();
        let mut sparse_idx = 0usize;
        let mut sparse_rng = || {
            let v = uniforms.get(sparse_idx).copied().unwrap_or(0.0);
            sparse_idx += 1;
            v
        };
        let sparse_out = verify_tree_stochastic_sparse(
            tree,
            &sparse_refs,
            |u| dense_targets.get(u).cloned().unwrap_or_default(),
            &mut sparse_rng,
        );
        let sparse_draws = sparse_idx;

        assert_eq!(
            sparse_out, dense_out,
            "sparse/dense mismatch with uniforms {uniforms:?}"
        );
        assert_eq!(sparse_draws, dense_draws, "RNG draw count mismatch");
        sparse_out
    }

    #[test]
    fn sparse_verifier_matches_dense_on_linear_tree() {
        let tree = DraftTree {
            tokens: vec![9, 0, 1, 2],
            parents: vec![-1, 0, 1, 2],
            depths: vec![0, 1, 2, 3],
            children: vec![vec![1], vec![2], vec![3], vec![]],
            branch_q: vec![
                Some((vec![0, 1, 2, 3], vec![0.25, 0.25, 0.25, 0.25])),
                Some((vec![0, 1, 2, 3], vec![0.20, 0.50, 0.20, 0.10])),
                Some((vec![0, 1, 2, 3], vec![0.10, 0.10, 0.60, 0.20])),
                None,
            ],
        };
        let targets = vec![
            vec![0.10, 0.20, 0.30, 0.40],
            vec![0.40, 0.10, 0.30, 0.20],
            vec![0.25, 0.25, 0.25, 0.25],
            vec![0.15, 0.35, 0.25, 0.25],
        ];

        // Root rejection -> residual bonus.
        let out = assert_sparse_parity(&tree, &targets, &[true; 4], &[0.9, 0.5]);
        assert_eq!(out, (vec![0], 3));

        // Root accept, node 1 reject -> residual bonus.
        let out = assert_sparse_parity(&tree, &targets, &[true; 4], &[0.1, 0.9, 0.1]);
        assert_eq!(out, (vec![0, 1], 0));

        // Full-depth acceptance through all drafts, then leaf bonus.
        let out = assert_sparse_parity(&tree, &targets, &[true; 4], &[0.1, 0.1, 0.1, 0.5]);
        assert_eq!(out, (vec![0, 1, 2, 3], 2));

        // Accept root and node 1, reject node 2 -> residual bonus.
        let out = assert_sparse_parity(&tree, &targets, &[true; 4], &[0.1, 0.1, 0.9, 0.5]);
        assert_eq!(out, (vec![0, 1, 2], 1));

        // Leaf target row unavailable in sparse form -> dense fallback parity.
        let out = assert_sparse_parity(&tree, &targets, &[true, true, true, false], &[0.1, 0.1, 0.1, 0.5]);
        assert_eq!(out, (vec![0, 1, 2, 3], 2));
    }

    #[test]
    fn sparse_verifier_residual_exhaustion_reset_matches_dense() {
        let tree = DraftTree {
            tokens: vec![9, 5],
            parents: vec![-1, 0],
            depths: vec![0, 1],
            children: vec![vec![1], vec![]],
            branch_q: vec![Some((vec![0, 1], vec![0.4, 0.6])), None],
        };
        let targets = vec![
            vec![0.4, 0.6, 0.0, 0.0, 0.0, 0.0],
            vec![0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        ];
        // Child token 5 is absent from q, so the first rejection subtracts the
        // whole q support from a matching p and exhausts the residual; the
        // verifier must reset to the original normalized target distribution.
        let out = assert_sparse_parity(&tree, &targets, &[true, true], &[0.5]);
        assert_eq!(out, (vec![0], 1));
    }

    #[test]
    fn sparse_verifier_matches_dense_on_two_branch_tree() {
        let tree = DraftTree {
            tokens: vec![9, 0, 1],
            parents: vec![-1, 0, 0],
            depths: vec![0, 1, 1],
            children: vec![vec![1, 2], vec![], vec![]],
            branch_q: vec![
                Some((vec![0, 1, 2, 3], vec![0.30, 0.25, 0.25, 0.20])),
                None,
                None,
            ],
        };
        let targets = vec![
            vec![0.05, 0.45, 0.30, 0.20],
            vec![0.20, 0.20, 0.30, 0.30],
            vec![0.10, 0.20, 0.30, 0.40],
        ];

        // Reject primary node 1, rescue sibling node 2, then leaf bonus.
        let out = assert_sparse_parity(&tree, &targets, &[true, true, true], &[0.5, 0.5, 0.05]);
        assert_eq!(out, (vec![0, 2], 0));

        // Accept primary directly, then leaf bonus.
        assert_sparse_parity(&tree, &targets, &[true, true, true], &[0.1, 0.1]);

        // Reject both children -> residual bonus.
        let targets_reject = vec![
            vec![0.0, 0.0, 0.5, 0.5],
            vec![0.20, 0.20, 0.30, 0.30],
            vec![0.10, 0.20, 0.30, 0.40],
        ];
        let out = assert_sparse_parity(
            &tree,
            &targets_reject,
            &[true, true, false],
            &[0.5, 0.5, 0.5],
        );
        assert_eq!(out.0, vec![0]);
    }

    #[test]
    fn sparse_verifier_matches_dense_on_three_branch_tree() {
        let tree = DraftTree {
            tokens: vec![9, 0, 1, 2],
            parents: vec![-1, 0, 0, 0],
            depths: vec![0, 1, 1, 1],
            children: vec![vec![1, 2, 3], vec![], vec![], vec![]],
            branch_q: vec![
                Some((vec![0, 1, 2, 3], vec![0.25, 0.20, 0.15, 0.40])),
                None,
                None,
                None,
            ],
        };
        let targets = vec![
            vec![0.05, 0.15, 0.50, 0.30],
            vec![0.20, 0.20, 0.30, 0.30],
            vec![0.10, 0.20, 0.30, 0.40],
            vec![0.25, 0.25, 0.25, 0.25],
        ];

        // Reject children 1 and 2, rescue third sibling node 3, then leaf bonus.
        let out = assert_sparse_parity(&tree, &targets, &[true; 4], &[0.5, 0.5, 0.5, 0.1]);
        assert_eq!(out, (vec![0, 3], 0));

        // Dense fallback at the accepted leaf.
        let out = assert_sparse_parity(
            &tree,
            &targets,
            &[true, true, true, false],
            &[0.5, 0.5, 0.5, 0.1],
        );
        assert_eq!(out, (vec![0, 3], 0));

        // Reject all three children -> residual bonus.
        let targets_reject = vec![
            vec![0.0, 0.0, 0.0, 1.0],
            vec![0.25; 4],
            vec![0.25; 4],
            vec![0.25; 4],
        ];
        let out = assert_sparse_parity(
            &tree,
            &targets_reject,
            &[true; 4],
            &[0.5, 0.5, 0.5, 0.5],
        );
        assert_eq!(out, (vec![0], 3));
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    fn sample_ordered_without_replacement(
        rng: &mut SplitMix64,
        ids: &[u32],
        probs: &[f64],
        count: usize,
    ) -> Vec<u32> {
        let mut remaining: Vec<(u32, f64)> =
            ids.iter().copied().zip(probs.iter().copied()).collect();
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let total: f64 = remaining.iter().map(|&(_, p)| p).sum();
            let target = rng.next_f64() * total;
            let mut cdf = 0.0;
            let mut chosen = remaining.len() - 1;
            for (i, &(_, p)) in remaining.iter().enumerate() {
                cdf += p;
                if target < cdf {
                    chosen = i;
                    break;
                }
            }
            out.push(remaining.remove(chosen).0);
        }
        out
    }

    #[test]
    fn sparse_verifier_monte_carlo_lossless_d1_and_d2() {
        const TRIALS: usize = 50_000;
        const TOL: f64 = 0.008;
        let mut rng = SplitMix64(0xD1A2_5EED_33A5_0001);
        let vocab_ids: Vec<u32> = (0..5).collect();

        // Position d1: primary + 3 sibling branches sampled without replacement
        // from q0, checked against target p0 != q0.
        let p0 = [0.30, 0.25, 0.20, 0.15, 0.10];
        let q0 = [0.10, 0.15, 0.20, 0.25, 0.30];
        let sp0 = SparseTargetP::new(vec![vocab_ids.clone()], vec![p0.to_vec()]);
        let target_refs_d1: Vec<Option<&SparseTargetP>> = vec![Some(&sp0); 5];
        let mut tree_d1 = DraftTree {
            tokens: vec![99, 0, 0, 0, 0],
            parents: vec![-1, 0, 0, 0, 0],
            depths: vec![0, 1, 1, 1, 1],
            children: vec![vec![1, 2, 3, 4], vec![], vec![], vec![], vec![]],
            branch_q: vec![Some((vocab_ids.clone(), q0.to_vec())), None, None, None, None],
        };
        let mut counts_d1 = vec![0usize; 5];
        for _ in 0..TRIALS {
            let children = sample_ordered_without_replacement(&mut rng, &vocab_ids, &q0, 4);
            for (slot, &tok) in children.iter().enumerate() {
                tree_d1.tokens[slot + 1] = tok;
            }
            let (path, bonus) = {
                let mut rng_uniform = || rng.next_f64();
                verify_tree_stochastic_sparse(
                    &tree_d1,
                    &target_refs_d1,
                    |_| Vec::<f64>::new(),
                    &mut rng_uniform,
                )
            };
            let emitted = if path.len() >= 2 {
                tree_d1.tokens[path[1]]
            } else {
                bonus
            };
            counts_d1[emitted as usize] += 1;
        }
        let max_err_d1 = counts_d1
            .iter()
            .zip(p0.iter())
            .map(|(&c, &p)| (c as f64 / TRIALS as f64 - p).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err_d1 < TOL,
            "d1 Monte Carlo L-inf error {max_err_d1} >= {TOL}; counts={counts_d1:?}"
        );

        // Position d2: root accepts d1 with alpha=1 (target first row equals
        // q_first), then node 1 has primary d2 + 2 sibling branches sampled
        // without replacement from q1, checked against target p1 != q1.
        let q_first = [0.2, 0.2, 0.2, 0.2, 0.2];
        let p_first = q_first;
        let p1 = [0.10, 0.20, 0.30, 0.25, 0.15];
        let q1 = [0.30, 0.25, 0.20, 0.15, 0.10];
        let sp_first = SparseTargetP::new(vec![vocab_ids.clone()], vec![p_first.to_vec()]);
        let sp1 = SparseTargetP::new(vec![vocab_ids.clone()], vec![p1.to_vec()]);
        let target_refs_d2: Vec<Option<&SparseTargetP>> = vec![
            Some(&sp_first),
            Some(&sp1),
            Some(&sp1),
            Some(&sp1),
            Some(&sp1),
        ];
        let mut tree_d2 = DraftTree {
            tokens: vec![99, 0, 0, 0, 0],
            parents: vec![-1, 0, 1, 1, 1],
            depths: vec![0, 1, 2, 2, 2],
            children: vec![vec![1], vec![2, 3, 4], vec![], vec![], vec![]],
            branch_q: vec![
                Some((vocab_ids.clone(), q_first.to_vec())),
                Some((vocab_ids.clone(), q1.to_vec())),
                None,
                None,
                None,
            ],
        };
        let mut counts_d2 = vec![0usize; 5];
        for _ in 0..TRIALS {
            let d1 = sample_ordered_without_replacement(&mut rng, &vocab_ids, &q_first, 1)[0];
            let d2_children =
                sample_ordered_without_replacement(&mut rng, &vocab_ids, &q1, 3);
            tree_d2.tokens[1] = d1;
            for (slot, &tok) in d2_children.iter().enumerate() {
                tree_d2.tokens[slot + 2] = tok;
            }
            let (path, bonus) = {
                let mut rng_uniform = || rng.next_f64();
                verify_tree_stochastic_sparse(
                    &tree_d2,
                    &target_refs_d2,
                    |_| Vec::<f64>::new(),
                    &mut rng_uniform,
                )
            };
            assert_eq!(path.get(1).copied(), Some(1), "root must accept d1");
            let second = if path.len() >= 3 {
                tree_d2.tokens[path[2]]
            } else {
                bonus
            };
            counts_d2[second as usize] += 1;
        }
        let max_err_d2 = counts_d2
            .iter()
            .zip(p1.iter())
            .map(|(&c, &p)| (c as f64 / TRIALS as f64 - p).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err_d2 < TOL,
            "d2 Monte Carlo L-inf error {max_err_d2} >= {TOL}; counts={counts_d2:?}"
        );
    }

    #[test]
    fn build_free_sibling_tree_sampled_end_to_end_monte_carlo_is_lossless() {
        const TRIALS: usize = 50_000;
        const TOL: f64 = 0.008;
        let mut rng = SplitMix64(0x5eed_1055_1e55);
        let vocab_ids = vec![0u32, 1, 2, 3, 4];
        // Mismatched p vs q where primary_prob triggers 1-2 extra siblings depending on d1 draw.
        let q0 = [0.42, 0.28, 0.16, 0.10, 0.04];
        let p0 = [0.18, 0.35, 0.22, 0.15, 0.10];
        let sp0 = SparseTargetP::new(vec![vocab_ids.clone()], vec![p0.to_vec()]);
        let q_draft = SparseDraftQ::new(vec![vocab_ids.clone()], vec![q0.to_vec()]);
        let cfg = FreeSiblingTreeConfig::default();

        let mut counts = vec![0usize; 5];
        let mut rescue_count = 0usize;
        for _ in 0..TRIALS {
            let d1 = sample_ordered_without_replacement(&mut rng, &vocab_ids, &q0, 1)[0];
            let tree = {
                let mut u = || rng.next_f64();
                build_free_sibling_tree_sampled(99, &[d1], &[q_draft.clone()], &cfg, &mut u)
            };
            let target_refs: Vec<Option<&SparseTargetP>> = vec![Some(&sp0); tree.num_nodes()];
            let (path, bonus) = {
                let mut u = || rng.next_f64();
                verify_tree_stochastic_sparse(
                    &tree,
                    &target_refs,
                    |_| Vec::<f64>::new(),
                    &mut u,
                )
            };
            if path.len() >= 2 && path[1] != 1 {
                rescue_count += 1;
            }
            let emitted = if path.len() >= 2 {
                tree.tokens[path[1]]
            } else {
                bonus
            };
            counts[emitted as usize] += 1;
        }
        assert!(rescue_count > 5_000, "expected frequent sibling rescues, got {rescue_count}");
        let max_err = counts
            .iter()
            .zip(p0.iter())
            .map(|(&c, &p)| (c as f64 / TRIALS as f64 - p).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < TOL,
            "end-to-end build_free_sibling_tree_sampled L-inf error {max_err} >= {TOL}; counts={counts:?}"
        );
    }

    #[test]
    fn expected_remaining_sibling_prob_matches_exact_expectation() {
        let row = vec![(10, 0.40), (11, 0.30), (12, 0.20), (13, 0.10)];
        let (rem_sum, exp_p) = expected_remaining_sibling_prob(&row, &[10]);
        assert!((rem_sum - 0.60).abs() < 1e-12);
        let expected = (0.09 + 0.04 + 0.01) / 0.60;
        assert!((exp_p - expected).abs() < 1e-12);

        let (rem_sum_all, exp_all) =
            expected_remaining_sibling_prob(&row, &[10, 11, 12, 13]);
        assert_eq!(rem_sum_all, 0.0);
        assert_eq!(exp_all, 0.0);
    }

    #[test]
    fn free_sibling_sampled_sharp_splits_d1_d2_d3_with_five_token_trunk() {
        let cfg = FreeSiblingTreeConfig::default();
        let drafts = [10u32, 20, 30, 40, 50];
        let q = vec![
            SparseDraftQ::new(vec![vec![10, 11]], vec![vec![0.60, 0.40]]),
            SparseDraftQ::new(vec![vec![20, 21]], vec![vec![0.55, 0.45]]),
            SparseDraftQ::new(vec![vec![30, 31]], vec![vec![0.55, 0.45]]),
            SparseDraftQ::new(vec![vec![40, 41]], vec![vec![0.95, 0.05]]),
            SparseDraftQ::new(vec![vec![50, 51]], vec![vec![0.95, 0.05]]),
        ];
        let mut rng = SplitMix64(0x5A17_5A17);
        for _ in 0..8 {
            let tree = {
                let mut u = || rng.next_f64();
                build_free_sibling_tree_sampled(7, &drafts, &q, &cfg, &mut u)
            };
            assert_tree_invariants(&tree);
            assert_eq!(tree.num_nodes(), 9);
            assert!(tree.num_nodes() <= 10);
            assert_eq!(tree.tokens[1..=5], [10, 20, 30, 40, 50]);
            assert_eq!(tree.children[0].len(), 2);
            assert_eq!(tree.children[1].len(), 2);
            assert_eq!(tree.children[2].len(), 2);
            let d1_sib = tree.children[0][1];
            let d2_sib = tree.children[1][1];
            let d3_sib = tree.children[2][1];
            assert_eq!((tree.tokens[d1_sib], tree.depths[d1_sib]), (11, 1));
            assert_eq!((tree.tokens[d2_sib], tree.depths[d2_sib]), (21, 2));
            assert_eq!((tree.tokens[d3_sib], tree.depths[d3_sib]), (31, 3));
        }

        let det = build_free_sibling_tree(7, &drafts, &q, &cfg);
        assert_tree_invariants(&det);
        assert_eq!(det.num_nodes(), 9);
        assert!(det.num_nodes() <= 10);
        assert_eq!(det.children[0].len(), 2);
        assert_eq!(det.children[1].len(), 2);
        assert_eq!(det.children[2].len(), 2);
    }

    #[test]
    fn should_use_tree_verify_for_q0_depends_only_on_q0() {
        let cfg = FreeSiblingTreeConfig::default();
        let q_low = SparseDraftQ::new(
            vec![vec![10, 11, 12]],
            vec![vec![0.50, 0.30, 0.20]],
        );
        assert!(should_use_tree_verify_for_q0(
            std::slice::from_ref(&q_low),
            &cfg
        ));

        // Multiple per-position rows: only row 0 matters.
        let q_pos1 = SparseDraftQ::new(vec![vec![20]], vec![vec![1.0]]);
        assert!(should_use_tree_verify_for_q0(
            &[q_low.clone(), q_pos1],
            &cfg
        ));

        // Whole-block row packing: only row 0 matters.
        let q_block = SparseDraftQ::new(
            vec![vec![10, 11, 12], vec![20]],
            vec![vec![0.50, 0.30, 0.20], vec![1.0]],
        );
        assert!(should_use_tree_verify_for_q0(&[q_block], &cfg));

        // top1(q0) >= thresh selects coupled block verification.
        let q_high = SparseDraftQ::new(
            vec![vec![10, 11]],
            vec![vec![0.80, 0.20]],
        );
        assert!(!should_use_tree_verify_for_q0(&[q_high], &cfg));

        // Single-support q0 never branches, even with low probability.
        let q_one = SparseDraftQ::new(vec![vec![10]], vec![vec![1.0]]);
        assert!(!should_use_tree_verify_for_q0(&[q_one], &cfg));

        // Tree budget allowing only the root node forces block verification.
        let tiny = FreeSiblingTreeConfig {
            max_tree_nodes: 1,
            ..cfg.clone()
        };
        assert!(!should_use_tree_verify_for_q0(
            std::slice::from_ref(&q_low),
            &tiny
        ));

        // Threshold comparison is strict `<`.
        let threshold = cfg.d1_branch_top1_thresh as f64;
        let q_exact = SparseDraftQ::new(
            vec![vec![10, 11]],
            vec![vec![threshold, 1.0 - threshold]],
        );
        assert!(!should_use_tree_verify_for_q0(&[q_exact], &cfg));
        let q_below = SparseDraftQ::new(
            vec![vec![10, 11]],
            vec![vec![threshold - 0.001, 0.001 + 1.0 - threshold]],
        );
        assert!(should_use_tree_verify_for_q0(&[q_below], &cfg));
    }

    #[test]
    fn free_sibling_sampled_flat_high_entropy_tail_skips_verify_slot() {
        let cfg = FreeSiblingTreeConfig::default();
        let mut ids = vec![10u32];
        let mut probs = vec![0.40f64];
        for i in 0..60u32 {
            ids.push(100 + i);
            probs.push(0.01);
        }
        let q = vec![SparseDraftQ::new(vec![ids], vec![probs])];

        let mut rng = SplitMix64(0xF1A7_7A11);
        let tree = {
            let mut u = || rng.next_f64();
            build_free_sibling_tree_sampled(7, &[10], &q, &cfg, &mut u)
        };
        assert_tree_invariants(&tree);
        assert!(tree.is_linear(), "flat high-entropy tail must not waste a verify slot");
        assert_eq!(tree.num_nodes(), 2);

        let det = build_free_sibling_tree(7, &[10], &q, &cfg);
        assert_tree_invariants(&det);
        assert!(det.is_linear());
        assert_eq!(det.num_nodes(), 2);

        let cfg_low = FreeSiblingTreeConfig {
            d1_third_branch_top1_thresh: 0.30,
            min_sibling_prob: 0.005,
            min_expected_sibling_yield: 0.005,
            ..cfg
        };
        let tree_low = {
            let mut u = || rng.next_f64();
            build_free_sibling_tree_sampled(7, &[10], &q, &cfg_low, &mut u)
        };
        assert_tree_invariants(&tree_low);
        assert_eq!(tree_low.num_nodes(), 3);
        let det_low = build_free_sibling_tree(7, &[10], &q, &cfg_low);
        assert_tree_invariants(&det_low);
        assert_eq!(det_low.num_nodes(), 3);
    }

    #[test]
    fn build_free_sibling_tree_sampled_multidepth_d1_d2_d3_is_lossless() {
        const TRIALS: usize = 200_000;
        const TOL: f64 = 0.005;
        let mut rng = SplitMix64(0xD1D2_D3A5_5EED_0040);
        let vocab_ids: Vec<u32> = (0..5).collect();
        let q_prob0 = 0.55f64;
        let p0 = [0.62, 0.22, 0.07, 0.05, 0.04];
        let p1 = [0.60, 0.24, 0.07, 0.05, 0.04];
        let p2 = [0.58, 0.26, 0.07, 0.05, 0.04];
        let p3 = [0.20, 0.20, 0.20, 0.20, 0.20];
        let sp0 = SparseTargetP::new(vec![vocab_ids.clone()], vec![p0.to_vec()]);
        let sp1 = SparseTargetP::new(vec![vocab_ids.clone()], vec![p1.to_vec()]);
        let sp2 = SparseTargetP::new(vec![vocab_ids.clone()], vec![p2.to_vec()]);
        let sp3 = SparseTargetP::new(vec![vocab_ids.clone()], vec![p3.to_vec()]);
        let q_rows = vec![
            SparseDraftQ::new(vec![vec![0, 1]], vec![vec![q_prob0, 1.0 - q_prob0]]),
            SparseDraftQ::new(vec![vec![0, 1]], vec![vec![q_prob0, 1.0 - q_prob0]]),
            SparseDraftQ::new(vec![vec![0, 1]], vec![vec![q_prob0, 1.0 - q_prob0]]),
        ];
        let cfg = FreeSiblingTreeConfig::default();
        let mut counts1 = [0usize; 5];
        let mut counts2 = [0usize; 5];
        let mut counts3 = [0usize; 5];
        let mut n2 = 0usize;
        let mut n3 = 0usize;
        let mut all_depths_branched = 0usize;
        let mut d1_rescues = 0usize;
        let mut d2_rescues = 0usize;
        let mut d3_rescues = 0usize;
        let mut target_refs: Vec<Option<&SparseTargetP>> = Vec::with_capacity(10);
        let mut invariants_checked = false;

        for _ in 0..TRIALS {
            let d1 = if rng.next_f64() < q_prob0 { 0u32 } else { 1u32 };
            let d2 = if rng.next_f64() < q_prob0 { 0u32 } else { 1u32 };
            let d3 = if rng.next_f64() < q_prob0 { 0u32 } else { 1u32 };
            let drafts = [d1, d2, d3];
            let tree = {
                let mut u = || rng.next_f64();
                build_free_sibling_tree_sampled(99, &drafts, &q_rows, &cfg, &mut u)
            };
            if !invariants_checked {
                assert_tree_invariants(&tree);
                invariants_checked = true;
            }
            assert!(tree.num_nodes() <= 10);
            let d1_sib = tree.children[0].len() >= 2;
            let d2_sib = tree.children.get(1).is_some_and(|ch| ch.len() >= 2);
            let d3_sib = tree.children.get(2).is_some_and(|ch| ch.len() >= 2);
            if d1_sib && d2_sib && d3_sib {
                all_depths_branched += 1;
            }
            target_refs.clear();
            for &depth in &tree.depths {
                let sp = match depth {
                    0 => &sp0,
                    1 => &sp1,
                    2 => &sp2,
                    _ => &sp3,
                };
                target_refs.push(Some(sp));
            }
            let (path, bonus) = {
                let mut u = || rng.next_f64();
                verify_tree_stochastic_sparse(
                    &tree,
                    &target_refs,
                    |_| Vec::<f64>::new(),
                    &mut u,
                )
            };
            let t1 = if path.len() >= 2 {
                tree.tokens[path[1]]
            } else {
                bonus
            };
            counts1[t1 as usize] += 1;
            if path.len() >= 2 {
                if path[1] != 1 {
                    d1_rescues += 1;
                }
                let t2 = if path.len() >= 3 {
                    tree.tokens[path[2]]
                } else {
                    bonus
                };
                counts2[t2 as usize] += 1;
                n2 += 1;
            }
            if path.len() >= 3 {
                if path[2] != 2 {
                    d2_rescues += 1;
                }
                let t3 = if path.len() >= 4 {
                    tree.tokens[path[3]]
                } else {
                    bonus
                };
                counts3[t3 as usize] += 1;
                n3 += 1;
            }
            if path.len() >= 4 && path[3] != 3 {
                d3_rescues += 1;
            }
        }

        assert_eq!(
            all_depths_branched, TRIALS,
            "d1/d2/d3 must all branch in every trial"
        );
        assert!(n2 > TRIALS / 2, "too few depth-2 trials: {n2}");
        assert!(n3 > TRIALS / 2, "too few depth-3 trials: {n3}");
        assert!(d1_rescues > 1_000, "expected d1 sibling rescues, got {d1_rescues}");
        assert!(d2_rescues > 1_000, "expected d2 sibling rescues, got {d2_rescues}");
        assert!(d3_rescues > 100, "expected d3 sibling rescues, got {d3_rescues}");

        let err1 = counts1
            .iter()
            .zip(p0.iter())
            .map(|(&c, &p)| (c as f64 / TRIALS as f64 - p).abs())
            .fold(0.0_f64, f64::max);
        let err2 = counts2
            .iter()
            .zip(p1.iter())
            .map(|(&c, &p)| (c as f64 / n2 as f64 - p).abs())
            .fold(0.0_f64, f64::max);
        let err3 = counts3
            .iter()
            .zip(p2.iter())
            .map(|(&c, &p)| (c as f64 / n3 as f64 - p).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            err1 < TOL,
            "d1 multi-depth Monte Carlo L-inf error {err1} >= {TOL}; counts={counts1:?}"
        );
        assert!(
            err2 < TOL,
            "d2 multi-depth Monte Carlo L-inf error {err2} >= {TOL}; n2={n2} counts={counts2:?}"
        );
        assert!(
            err3 < TOL,
            "d3 multi-depth Monte Carlo L-inf error {err3} >= {TOL}; n3={n3} counts={counts3:?}"
        );
    }

    fn support_target_from_dense(
        tree: &DraftTree,
        dense_targets: &[Vec<f64>],
        include_full_vocab: bool,
    ) -> SupportTargetP {
        let n = tree.num_nodes();
        let mut ids_rows = Vec::with_capacity(n);
        let mut probs_rows = Vec::with_capacity(n);
        for u in 0..n {
            let dense = dense_targets.get(u).map(Vec::as_slice).unwrap_or(&[]);
            let mut ids: Vec<u32> = Vec::new();
            if include_full_vocab {
                ids.extend(0..dense.len() as u32);
            } else if let Some((q_ids, _)) = tree.branch_q.get(u).and_then(|b| b.as_ref())
                && !tree.children.get(u).map_or(true, Vec::is_empty)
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
            let probs: Vec<f64> = ids
                .iter()
                .map(|&id| dense.get(id as usize).copied().unwrap_or(0.0))
                .collect();
            ids_rows.push(ids);
            probs_rows.push(probs);
        }
        SupportTargetP::new(ids_rows, probs_rows)
    }

    fn sample_tree_support_decision(
        decision: &TreeSupportDecision,
        dense_targets: &[Vec<f64>],
        rng_uniform: &mut impl FnMut() -> f64,
    ) -> u32 {
        let row = dense_targets
            .get(decision.sample_row)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if decision.is_bonus || decision.q_row_to_subtract.is_empty() {
            return sample_categorical(row, rng_uniform);
        }
        let mut weights = vec![0.0f64; row.len()];
        for (v, slot) in weights.iter_mut().enumerate() {
            let p = if row[v].is_finite() && row[v] > 0.0 {
                row[v]
            } else {
                0.0
            };
            let q = decision
                .q_row_to_subtract
                .iter()
                .find(|&&(id, _)| id as usize == v)
                .map_or(0.0, |&(_, q)| q);
            let w = decision.eta * p - q;
            if w > 0.0 {
                *slot = w;
            }
        }
        sample_categorical(&weights, rng_uniform)
    }

    fn assert_support_tree_parity(
        tree: &DraftTree,
        dense_targets: &[Vec<f64>],
        include_full_vocab: bool,
        uniforms: &[f64],
    ) -> (Vec<usize>, u32) {
        let mut dense_idx = 0usize;
        let mut dense_rng = || {
            let v = uniforms.get(dense_idx).copied().unwrap_or(0.0);
            dense_idx += 1;
            v
        };
        let dense_out = verify_tree_stochastic(
            tree,
            |u| dense_targets.get(u).cloned().unwrap_or_default(),
            &mut dense_rng,
        );

        let support =
            support_target_from_dense(tree, dense_targets, include_full_vocab);
        let mut support_idx = 0usize;
        let mut support_rng = || {
            let v = uniforms.get(support_idx).copied().unwrap_or(0.0);
            support_idx += 1;
            v
        };
        let decision = decide_tree_stochastic_from_support(
            tree,
            &support,
            &mut support_rng,
        );
        let sampled =
            sample_tree_support_decision(&decision, dense_targets, &mut support_rng);
        assert_eq!(
            (decision.path.clone(), sampled),
            dense_out,
            "support/dense tree mismatch with uniforms {uniforms:?}"
        );
        assert_eq!(
            support_idx, dense_idx,
            "support RNG draw count mismatch"
        );
        dense_out
    }

    #[test]
    fn support_tree_matches_dense_random_and_edge_cases() {
        let linear = DraftTree {
            tokens: vec![9, 0, 1, 2],
            parents: vec![-1, 0, 1, 2],
            depths: vec![0, 1, 2, 3],
            children: vec![vec![1], vec![2], vec![3], vec![]],
            branch_q: vec![
                Some((vec![0, 1, 2, 3], vec![0.25, 0.25, 0.25, 0.25])),
                Some((vec![0, 1, 2, 3], vec![0.20, 0.50, 0.20, 0.10])),
                Some((vec![0, 1, 2, 3], vec![0.10, 0.10, 0.60, 0.20])),
                None,
            ],
        };
        let linear_targets = vec![
            vec![0.10, 0.20, 0.30, 0.40],
            vec![0.40, 0.10, 0.30, 0.20],
            vec![0.25, 0.25, 0.25, 0.25],
            vec![0.15, 0.35, 0.25, 0.25],
        ];
        for full in [false, true] {
            for uniforms in [
                vec![0.9, 0.5],
                vec![0.1, 0.9, 0.1],
                vec![0.1, 0.1, 0.1, 0.5],
                vec![0.1, 0.1, 0.9, 0.5],
            ] {
                let _ = assert_support_tree_parity(
                    &linear,
                    &linear_targets,
                    full,
                    &uniforms,
                );
            }
        }

        // Two-branch rescue and all-children-rejected residual paths.
        let two_branch = DraftTree {
            tokens: vec![9, 0, 1],
            parents: vec![-1, 0, 0],
            depths: vec![0, 1, 1],
            children: vec![vec![1, 2], vec![], vec![]],
            branch_q: vec![
                Some((vec![0, 1, 2, 3], vec![0.30, 0.25, 0.25, 0.20])),
                None,
                None,
            ],
        };
        let two_targets = vec![
            vec![0.05, 0.45, 0.30, 0.20],
            vec![0.20, 0.20, 0.30, 0.30],
            vec![0.10, 0.20, 0.30, 0.40],
        ];
        for full in [false, true] {
            for uniforms in [
                vec![0.5, 0.5, 0.05],
                vec![0.1, 0.1],
                vec![0.5, 0.5, 0.5],
            ] {
                let _ = assert_support_tree_parity(
                    &two_branch,
                    &two_targets,
                    full,
                    &uniforms,
                );
            }
        }

        // Residual exhaustion reset when the child token is absent from q.
        let reset_tree = DraftTree {
            tokens: vec![9, 5],
            parents: vec![-1, 0],
            depths: vec![0, 1],
            children: vec![vec![1], vec![]],
            branch_q: vec![Some((vec![0, 1], vec![0.4, 0.6])), None],
        };
        let reset_targets = vec![
            vec![0.4, 0.6, 0.0, 0.0, 0.0, 0.0],
            vec![0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
        ];
        for full in [false, true] {
            let out = assert_support_tree_parity(
                &reset_tree,
                &reset_targets,
                full,
                &[0.5],
            );
            assert_eq!(out, (vec![0], 1));
        }

        // Three-way sibling rejection with residual bonus.
        let three_branch = DraftTree {
            tokens: vec![9, 0, 1, 2],
            parents: vec![-1, 0, 0, 0],
            depths: vec![0, 1, 1, 1],
            children: vec![vec![1, 2, 3], vec![], vec![], vec![]],
            branch_q: vec![
                Some((vec![0, 1, 2, 3], vec![0.25, 0.20, 0.15, 0.40])),
                None,
                None,
                None,
            ],
        };
        let three_targets = vec![
            vec![0.05, 0.15, 0.50, 0.30],
            vec![0.20, 0.20, 0.30, 0.30],
            vec![0.10, 0.20, 0.30, 0.40],
            vec![0.25, 0.25, 0.25, 0.25],
        ];
        for full in [false, true] {
            for uniforms in [
                vec![0.5, 0.5, 0.5, 0.1],
                vec![0.5, 0.5, 0.5, 0.5],
            ] {
                let _ = assert_support_tree_parity(
                    &three_branch,
                    &three_targets,
                    full,
                    &uniforms,
                );
            }
        }

        // Degenerate one-hot branch q and zero-residual reset.
        let one_hot_tree = DraftTree {
            tokens: vec![9, 0, 1],
            parents: vec![-1, 0, 0],
            depths: vec![0, 1, 1],
            children: vec![vec![1, 2], vec![], vec![]],
            branch_q: vec![
                Some((vec![0, 1], vec![0.4, 0.6])),
                None,
                None,
            ],
        };
        let one_hot_targets = vec![
            vec![0.4, 0.6],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
        ];
        for full in [false, true] {
            let _ = assert_support_tree_parity(
                &one_hot_tree,
                &one_hot_targets,
                full,
                &[0.5, 0.5, 0.5],
            );
        }
    }

    #[test]
    fn support_tree_50k_trials_matches_dense_with_zero_tvd() {
        const TRIALS: usize = 50_000;
        let mut tree = DraftTree {
            tokens: vec![9, 0, 1, 2],
            parents: vec![-1, 0, 0, 0],
            depths: vec![0, 1, 1, 1],
            children: vec![vec![1, 2, 3], vec![], vec![], vec![]],
            branch_q: vec![
                Some((vec![0, 1, 2, 3], vec![0.25, 0.20, 0.15, 0.40])),
                None,
                None,
                None,
            ],
        };
        let dense_targets = vec![
            vec![0.40, 0.30, 0.20, 0.10],
            vec![0.10, 0.50, 0.20, 0.20],
            vec![0.10, 0.50, 0.20, 0.20],
            vec![0.10, 0.50, 0.20, 0.20],
        ];
        let support = support_target_from_dense(&tree, &dense_targets, true);
        let mut counts = vec![0usize; 4];
        let mut mismatches = 0usize;
        let mut rng = SplitMix64(0x77EE_0000);
        let q_ids = [0u32, 1, 2, 3];
        let q_probs = [0.25f64, 0.20, 0.15, 0.40];
        for trial in 0..TRIALS {
            let children = sample_ordered_without_replacement(
                &mut rng,
                &q_ids,
                &q_probs,
                3,
            );
            for (slot, &tok) in children.iter().enumerate() {
                tree.tokens[slot + 1] = tok;
            }
            let uniforms: Vec<f64> = (0..8).map(|_| rng.next_f64()).collect();
            let mut dense_idx = 0usize;
            let mut dense_rng = || {
                let v = uniforms.get(dense_idx).copied().unwrap_or(0.0);
                dense_idx += 1;
                v
            };
            let dense_out = verify_tree_stochastic(
                &tree,
                |u| dense_targets.get(u).cloned().unwrap_or_default(),
                &mut dense_rng,
            );
            let mut support_idx = 0usize;
            let mut support_rng = || {
                let v = uniforms.get(support_idx).copied().unwrap_or(0.0);
                support_idx += 1;
                v
            };
            let decision = decide_tree_stochastic_from_support(
                &tree,
                &support,
                &mut support_rng,
            );
            let sampled = sample_tree_support_decision(
                &decision,
                &dense_targets,
                &mut support_rng,
            );
            if (decision.path.clone(), sampled) != dense_out
                || support_idx != dense_idx
            {
                mismatches += 1;
            }
            let first = if decision.path.len() >= 2 {
                tree.tokens[decision.path[1]]
            } else {
                sampled
            };
            counts[first as usize] += 1;
            let _ = trial;
        }
        assert_eq!(mismatches, 0, "support tree path must match dense exactly");
        let n = TRIALS as f64;
        let tvd = 0.5
            * counts
                .iter()
                .zip(dense_targets[0].iter())
                .map(|(&c, &p)| (c as f64 / n - p).abs())
                .sum::<f64>();
        assert!(tvd < 0.02, "empirical tree TVD {tvd} too large");
    }
}
