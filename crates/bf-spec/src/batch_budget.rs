//! Ragged multi-request `confidence_head` row-budget planner.
//!
//! Ported from `omlx_mods/mods/deepseek_v41/batch_verify.py`'s
//! `plan_ragged_depths` and measured M5 Ultra batch cost curve.

/// Normal-batch row budget (stays inside the fast 2-tile MMA regime).
pub const NORMAL_MAX_ROWS: usize = 16;
/// Row budget when at least one request has a wide context copy.
pub const COPY_MAX_ROWS: usize = 24;
/// Maximum total verify rows in one shared forward.
pub const MAX_BATCH: usize = 32;

/// Measured batch cost curve constants on M5 Ultra `oQ2.5h`.
pub const BATCH_BASE_MS: f64 = 28.0;
/// Marginal ms per row inside the 2-tile MMA regime (`rows <= 16`).
pub const BATCH_SLOPE_MS: f64 = 1.6;
/// Flat step crossing into 3-tile MMA (`rows >= 17`).
pub const BATCH_CT3_STEP_MS: f64 = 15.0;
/// Marginal ms per row inside the 3-tile MMA regime.
pub const BATCH_CT3_SLOPE_MS: f64 = 0.5;

/// Batch cycle latency cost model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchCostModel {
    /// Fixed per-cycle latency in milliseconds.
    pub base_ms: f64,
    /// Marginal milliseconds per verify row for `rows <= 16`.
    pub slope_ms: f64,
    /// Flat latency step when crossing 16 rows.
    pub ct3_step_ms: f64,
    /// Marginal milliseconds per row above 16.
    pub ct3_slope_ms: f64,
    /// Additional offload/miss penalty per row in milliseconds.
    pub extra_row_ms: f64,
    /// Optional explicit total row-budget override.
    pub max_rows: Option<usize>,
    /// Normal-batch row cap.
    pub normal_max_rows: usize,
    /// Wide-copy row cap.
    pub copy_max_rows: usize,
    /// Maximum shared verify rows.
    pub max_batch: usize,
}

impl Default for BatchCostModel {
    fn default() -> Self {
        Self {
            base_ms: BATCH_BASE_MS,
            slope_ms: BATCH_SLOPE_MS,
            ct3_step_ms: BATCH_CT3_STEP_MS,
            ct3_slope_ms: BATCH_CT3_SLOPE_MS,
            extra_row_ms: 0.0,
            max_rows: None,
            normal_max_rows: NORMAL_MAX_ROWS,
            copy_max_rows: COPY_MAX_ROWS,
            max_batch: MAX_BATCH,
        }
    }
}

impl BatchCostModel {
    /// Create the default M5 Ultra cost model.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a copy with an additional per-row latency penalty.
    pub fn with_extra_row_ms(mut self, extra_row_ms: f64) -> Self {
        self.extra_row_ms = extra_row_ms.max(0.0);
        self
    }

    /// Return a copy with an explicit total row-budget override.
    pub fn with_max_rows(mut self, max_rows: usize) -> Self {
        self.max_rows = Some(max_rows);
        self
    }

    /// Predicted cycle latency in milliseconds for `rows` verify rows.
    pub fn cost_ms(&self, rows: usize) -> f64 {
        let extra = self.extra_row_ms.max(0.0);
        let slope = self.slope_ms + extra;
        if rows <= 16 {
            self.base_ms + slope * rows as f64
        } else {
            let base16 = self.base_ms + slope * 16.0;
            base16
                + self.ct3_step_ms
                + (self.ct3_slope_ms + extra) * (rows - 17) as f64
        }
    }

    /// Alias for [`BatchCostModel::cost_ms`].
    pub fn cycle_ms(&self, rows: usize) -> f64 {
        self.cost_ms(rows)
    }

    /// Total row budget for a cohort of candidates.
    pub fn row_budget(&self, candidates: &[RequestDraftCandidate]) -> usize {
        if let Some(rows) = self.max_rows {
            return rows;
        }
        let has_copy = candidates.iter().any(|c| c.is_copy);
        let cap = if has_copy {
            self.copy_max_rows
        } else {
            self.normal_max_rows
        };
        cap.min(self.max_batch)
    }
}

/// One request's draft proposal input to the ragged row-budget planner.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestDraftCandidate {
    /// Stable request identifier.
    pub req_id: u64,
    /// Calibrated per-position acceptance probabilities from `confidence_head`.
    pub probs: Vec<f64>,
    /// Whether this request carries a wide verbatim context-copy proposal.
    pub is_copy: bool,
    /// Maximum draft depth available for this request.
    pub max_depth: usize,
}

impl RequestDraftCandidate {
    /// Construct a candidate with explicit fields.
    pub fn new(
        req_id: u64,
        probs: Vec<f64>,
        is_copy: bool,
        max_depth: usize,
    ) -> Self {
        Self {
            req_id,
            probs,
            is_copy,
            max_depth,
        }
    }
}

fn build_gains(candidate: &RequestDraftCandidate) -> Vec<f64> {
    let avail = candidate.max_depth;
    if avail == 0 {
        return Vec::new();
    }
    if candidate.is_copy {
        let mut gains = Vec::with_capacity(avail);
        let mut reach = 1.0;
        for _ in 0..avail {
            reach *= 0.98;
            gains.push(reach);
        }
        gains
    } else if !candidate.probs.is_empty() {
        let mut gains = Vec::new();
        let mut reach = 1.0;
        for &p in candidate.probs.iter().take(avail) {
            reach *= p.clamp(0.0, 1.0);
            gains.push(reach);
        }
        gains
    } else {
        // No confidence probabilities yet: conservative fallback curve.
        let mut gains = Vec::with_capacity(avail);
        let mut reach = 1.0;
        for _ in 0..avail {
            reach *= 0.78;
            gains.push(reach);
        }
        gains
    }
}

/// Choose per-request draft depths maximizing total expected tokens / cycle ms.
///
/// Each request always contributes one anchor row, so `sum(d_r + 1) <= row_budget`.
/// The allocator fills the fast `<= 16`-row regime greedily by marginal gain, then
/// crosses the 3-tile MMA cliff only when doing so (including the flat step)
/// strictly increases whole-batch tokens/ms (for example a wide verbatim copy).
/// It never clips all requests down to `min(depths)`.
pub fn plan_ragged_depths(
    candidates: &[RequestDraftCandidate],
    cost_model: &BatchCostModel,
) -> Vec<usize> {
    let b_n = candidates.len();
    if b_n == 0 {
        return Vec::new();
    }
    let max_rows = cost_model.row_budget(candidates);
    let gains: Vec<Vec<f64>> = candidates.iter().map(build_gains).collect();

    let mut depths = vec![0usize; b_n];
    let mut total_rows = b_n;
    let mut total_expected = b_n as f64;

    let fast_cap = max_rows.min(NORMAL_MAX_ROWS);
    while total_rows < fast_cap {
        let mut best_r: Option<usize> = None;
        let mut best_gain = -1.0_f64;
        for r in 0..b_n {
            let d = depths[r];
            if d < gains[r].len() {
                let g = gains[r][d];
                if g > best_gain {
                    best_gain = g;
                    best_r = Some(r);
                }
            }
        }
        let Some(best_r) = best_r else {
            break;
        };
        let cur_tps =
            total_expected / cost_model.cost_ms(total_rows).max(1e-9);
        let new_tps = (total_expected + best_gain)
            / cost_model.cost_ms(total_rows + 1).max(1e-9);
        if new_tps <= cur_tps {
            break;
        }
        depths[best_r] += 1;
        total_rows += 1;
        total_expected += best_gain;
    }

    if total_rows < max_rows && candidates.iter().any(|c| c.is_copy) {
        let base_tps = total_expected / cost_model.cost_ms(total_rows).max(1e-9);
        let mut cand_depths = depths.clone();
        let mut cand_rows = total_rows;
        let mut cand_exp = total_expected;
        let mut best_depths = depths.clone();
        let mut best_tps = base_tps;
        while cand_rows < max_rows {
            let mut best_r: Option<usize> = None;
            let mut best_gain = -1.0_f64;
            for r in 0..b_n {
                let d = cand_depths[r];
                if d < gains[r].len() {
                    let g = gains[r][d];
                    if g > best_gain {
                        best_gain = g;
                        best_r = Some(r);
                    }
                }
            }
            let Some(best_r) = best_r else {
                break;
            };
            cand_depths[best_r] += 1;
            cand_rows += 1;
            cand_exp += best_gain;
            let tps = cand_exp / cost_model.cost_ms(cand_rows).max(1e-9);
            if tps > best_tps {
                best_tps = tps;
                best_depths = cand_depths.clone();
            }
        }
        depths = best_depths;
    }

    depths
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(
        req_id: u64,
        probs: &[f64],
        is_copy: bool,
        max_depth: usize,
    ) -> RequestDraftCandidate {
        RequestDraftCandidate {
            req_id,
            probs: probs.to_vec(),
            is_copy,
            max_depth,
        }
    }

    #[test]
    fn cost_model_matches_reference_curve() {
        let m = BatchCostModel::default();
        assert!((m.cost_ms(0) - 28.0).abs() < 1e-12);
        assert!((m.cost_ms(16) - (28.0 + 1.6 * 16.0)).abs() < 1e-12);
        assert!((m.cost_ms(17) - (28.0 + 1.6 * 16.0 + 15.0)).abs() < 1e-12);
        assert!((m.cost_ms(24) - (28.0 + 1.6 * 16.0 + 15.0 + 0.5 * 7.0)).abs() < 1e-12);
        let extra = m.with_extra_row_ms(8.0);
        assert!(extra.cost_ms(17) > m.cost_ms(17));
        assert!(extra.cost_ms(24) > m.cost_ms(24));
    }

    #[test]
    fn mixed_rewrite_and_prose_keeps_wide_copy_in_fast_budget() {
        let candidates = vec![
            cand(0, &[], true, 15),
            cand(1, &[0.35, 0.15, 0.10, 0.08, 0.05], false, 5),
        ];
        let depths = plan_ragged_depths(&candidates, &BatchCostModel::default());
        assert!(depths[0] >= 13, "depths={depths:?}");
        assert!(depths[1] <= 1, "depths={depths:?}");
        assert!(depths.iter().map(|d| d + 1).sum::<usize>() <= 16);
    }

    #[test]
    fn four_confident_code_requests_stay_in_fast_sweet_spot() {
        let probs = [0.95, 0.92, 0.88, 0.85, 0.80];
        let candidates: Vec<_> = (0..4)
            .map(|r| cand(r, &probs, false, 5))
            .collect();
        let model = BatchCostModel::default().with_max_rows(16);
        let depths = plan_ragged_depths(&candidates, &model);
        assert_eq!(depths, vec![3, 3, 3, 3]);
        assert_eq!(depths.iter().map(|d| d + 1).sum::<usize>(), 16);
    }

    #[test]
    fn two_wide_copies_expand_into_24_row_budget() {
        let candidates = vec![cand(0, &[], true, 15), cand(1, &[], true, 15)];
        let model = BatchCostModel::default().with_max_rows(24);
        let depths = plan_ragged_depths(&candidates, &model);
        assert_eq!(depths.iter().map(|d| d + 1).sum::<usize>(), 24);
        assert!(depths.iter().all(|&d| d >= 11), "depths={depths:?}");
    }

    #[test]
    fn respects_max_rows_budget_under_pressure() {
        let candidates: Vec<_> = (0..3).map(|r| cand(r, &[], true, 15)).collect();
        let model = BatchCostModel::default().with_max_rows(24);
        let depths = plan_ragged_depths(&candidates, &model);
        assert_eq!(depths.iter().map(|d| d + 1).sum::<usize>(), 24);
        assert!(depths.iter().all(|&d| d >= 7), "depths={depths:?}");
    }

    #[test]
    fn uncertain_request_drops_to_zero_without_hurting_confident_peer() {
        let candidates = vec![
            cand(0, &[0.96, 0.95, 0.94, 0.92, 0.90], false, 5),
            cand(1, &[0.02, 0.01, 0.01, 0.01, 0.01], false, 5),
        ];
        let model = BatchCostModel::default().with_max_rows(32);
        let depths = plan_ragged_depths(&candidates, &model);
        assert_eq!(depths, vec![5, 0]);
    }

    #[test]
    fn extra_row_penalty_trims_uncertain_tail() {
        let probs = [0.95, 0.90, 0.55, 0.40, 0.30];
        let candidates = vec![cand(0, &probs, false, 5), cand(1, &probs, false, 5)];
        let base = BatchCostModel::default();
        let slow = BatchCostModel::default().with_extra_row_ms(8.0);
        let d_base = plan_ragged_depths(&candidates, &base);
        let d_slow = plan_ragged_depths(&candidates, &slow);
        assert!(d_slow.iter().sum::<usize>() < d_base.iter().sum::<usize>());
    }

    #[test]
    fn empty_batch_returns_empty_depths() {
        assert!(plan_ragged_depths(&[], &BatchCostModel::default()).is_empty());
        let zero = vec![cand(7, &[0.9], false, 0)];
        assert_eq!(
            plan_ragged_depths(&zero, &BatchCostModel::default()),
            vec![0]
        );
    }
}
