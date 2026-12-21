//! Online confidence calibration, latency-slope tracking, and DSpark verify-depth planning.
//!
//! This module is a pure-Rust port of the statistical logic in
//! `omlx_mods/mods/deepseek_v41/depth.py`.

/// Number of calibration bins used by [`Calibrator`].
pub const BINS: usize = 12;
/// Pseudo-count weight of the raw confidence-head sigmoid prior.
pub const PRIOR: f64 = 6.0;
/// Count threshold above which calibration counts are halved so old content fades.
pub const LIMIT: f64 = 400.0;
/// Default marginal verify-row cost fraction (measured `~0.03-0.05` of base
/// cycle time on Apple M5 Ultra with NAX Metal 4, where the 40-layer
/// memory-bandwidth floor dominates extra rows for `T <= 8`).
pub const DEFAULT_COST_SLOPE: f64 = 0.045;
/// Lower clamp for the measured marginal verify-row cost slope.
pub const MIN_MEASURED_SLOPE: f64 = 0.015;
/// Upper clamp for the measured marginal verify-row cost slope.
///
/// Raw two-row-count fits can be poisoned by transient NVMe expert misses
/// (`65 ms` at `rows=6` vs `40 ms` at `rows=2` implies `~0.2+`), which would
/// otherwise starve high-acceptance `d2..d5` drafts for thousands of cycles.
pub const MAX_MEASURED_SLOPE: f64 = 0.09;
/// Default EMA smoothing factor for per-depth acceptance fallback.
pub const EMA_ALPHA: f64 = 0.15;
/// Initial per-depth EMA acceptance probability.
pub const EMA_INITIAL: f64 = 0.75;
/// Default base verify-row cost slope when SSD-offloaded experts are active.
pub const DEFAULT_OFFLOAD_BASE_SLOPE: f64 = 0.035;
/// Default additive verify-row slope per exponentially-averaged missed expert.
pub const DEFAULT_MISS_SLOPE_PER_EXPERT: f64 = 0.0015;
/// Maximum additive verify-row slope penalty from cold expert misses.
pub const DEFAULT_MISS_SLOPE_CAP: f64 = 0.035;
/// Default EMA smoothing factor for per-cycle cold expert misses.
pub const DEFAULT_MISS_EMA_ALPHA: f64 = 0.15;

/// Online binned calibration of confidence-head scores to observed acceptance.
///
/// Starts at the head's raw sigmoid value with weight [`PRIOR`] and blends toward
/// the observed hit rate per bin, halving counts above [`LIMIT`] so old content fades.
#[derive(Debug, Clone)]
pub struct Calibrator {
    /// Observed accepted counts per bin.
    pub hits: [f64; BINS],
    /// Observed trial counts per bin.
    pub trials: [f64; BINS],
    /// Sum of claimed raw confidence values per bin.
    pub claimed: [f64; BINS],
}

impl Default for Calibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl Calibrator {
    /// Create a fresh calibrator with zero counts.
    pub fn new() -> Self {
        Self {
            hits: [0.0; BINS],
            trials: [0.0; BINS],
            claimed: [0.0; BINS],
        }
    }

    /// Map a raw confidence value in `[0, 1]` to its bin index.
    pub fn bin(&self, value: f64) -> usize {
        let scaled = value * BINS as f64;
        let index = if scaled.is_finite() {
            scaled.trunc() as i64
        } else if scaled.is_nan() {
            0
        } else if scaled > 0.0 {
            BINS as i64
        } else {
            0
        };
        index.clamp(0, BINS as i64 - 1) as usize
    }

    /// Return the calibrated acceptance probability for a raw confidence value.
    pub fn probability(&self, value: f64) -> f64 {
        let index = self.bin(value);
        (PRIOR * value + self.hits[index]) / (PRIOR + self.trials[index])
    }

    /// Record one verified block: `used` drafts checked, `accepted` held.
    ///
    /// Stops at the first rejection, and halves a bin's counts whenever its trial
    /// count crosses [`LIMIT`].
    pub fn feed(&mut self, raw: &[f64], used: usize, accepted: usize) {
        let checked = used.min(raw.len());
        for (position, &value) in raw.iter().take(checked).enumerate() {
            let index = self.bin(value);
            let hit = position < accepted;
            self.trials[index] += 1.0;
            self.claimed[index] += value;
            if hit {
                self.hits[index] += 1.0;
            }
            if self.trials[index] > LIMIT {
                self.trials[index] *= 0.5;
                self.hits[index] *= 0.5;
                self.claimed[index] *= 0.5;
            }
            if !hit {
                break;
            }
        }
    }

    /// Compact diagnostic table (`claimed>observed/trials`) for populated bins.
    pub fn table(&self) -> String {
        let mut parts = Vec::new();
        for i in 0..BINS {
            if self.trials[i] >= 1.0 {
                parts.push(format!(
                    "{:.2}>{:.2}/{:.0}",
                    self.claimed[i] / self.trials[i],
                    self.hits[i] / self.trials[i],
                    self.trials[i]
                ));
            }
        }
        parts.join(" ")
    }
}

/// Online EWMA tracker of `(base_ms, marginal_row_ms)` latency components.
///
/// The relative planning slope is `marginal_row_ms / base_ms`. Fresh estimators
/// start at [`DEFAULT_COST_SLOPE`].
#[derive(Debug, Clone)]
pub struct LatencySlopeEstimator {
    /// EWMA estimate of fixed per-cycle latency in milliseconds.
    pub base_ms: f64,
    /// EWMA estimate of marginal latency per verify row in milliseconds.
    pub marginal_row_ms: f64,
    /// EWMA smoothing factor in `(0, 1]`.
    pub alpha: f64,
    observations: u64,
    last_rows: usize,
    last_elapsed_ms: f64,
}

impl Default for LatencySlopeEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl LatencySlopeEstimator {
    /// Create an estimator whose initial slope equals [`DEFAULT_COST_SLOPE`].
    pub fn new() -> Self {
        Self {
            base_ms: 1.0,
            marginal_row_ms: DEFAULT_COST_SLOPE,
            alpha: 0.1,
            observations: 0,
            last_rows: 0,
            last_elapsed_ms: 0.0,
        }
    }

    /// Create an estimator with an explicit EWMA smoothing factor.
    pub fn with_alpha(alpha: f64) -> Self {
        let mut est = Self::new();
        est.alpha = alpha.clamp(1e-6, 1.0);
        est
    }

    /// Create an estimator seeded with explicit latency components.
    pub fn with_prior(base_ms: f64, marginal_row_ms: f64) -> Self {
        let mut est = Self::new();
        if base_ms.is_finite() && base_ms > 0.0 {
            est.base_ms = base_ms;
        }
        if marginal_row_ms.is_finite() && marginal_row_ms >= 0.0 {
            est.marginal_row_ms = marginal_row_ms;
        }
        est
    }

    /// Observe one measured cycle with `rows` verify rows taking `elapsed_ms`.
    pub fn observe(&mut self, rows: usize, elapsed_ms: f64) {
        self.observe_cycle(rows, elapsed_ms);
    }

    /// Alias for [`LatencySlopeEstimator::observe_cycle`].
    pub fn update(&mut self, rows: usize, elapsed_ms: f64) {
        self.observe_cycle(rows, elapsed_ms);
    }

    /// Observe one measured cycle with `rows` verify rows taking `elapsed_ms`.
    pub fn observe_cycle(&mut self, rows: usize, elapsed_ms: f64) {
        if !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let alpha = self.alpha;
        if self.observations == 0 {
            // First sample: keep the prior relative slope and fit the scale.
            let prior_slope = self.slope();
            let denom = 1.0 + prior_slope * rows as f64;
            let base = elapsed_ms / denom.max(1e-6);
            self.base_ms = base.max(1e-6);
            self.marginal_row_ms = (self.base_ms * prior_slope).max(0.0);
        } else if rows != self.last_rows && rows > 0 && self.last_rows > 0 {
            // Two distinct row counts identify both the intercept and marginal slope.
            let dr = rows as f64 - self.last_rows as f64;
            let marginal_obs = ((elapsed_ms - self.last_elapsed_ms) / dr).max(0.0);
            let base_obs = (elapsed_ms - marginal_obs * rows as f64).max(1e-6);
            self.base_ms = (1.0 - alpha) * self.base_ms + alpha * base_obs;
            self.marginal_row_ms =
                (1.0 - alpha) * self.marginal_row_ms + alpha * marginal_obs;
        } else {
            // Same row count: update the total scale while preserving the current slope.
            let rows_f = rows.max(1) as f64;
            let cur_total = self.base_ms + self.marginal_row_ms * rows_f;
            if cur_total > 1e-9 {
                let scale = elapsed_ms / cur_total;
                self.base_ms *= (1.0 - alpha) + alpha * scale;
                self.marginal_row_ms *= (1.0 - alpha) + alpha * scale;
            }
        }
        self.last_rows = rows;
        self.last_elapsed_ms = elapsed_ms;
        self.observations = self.observations.saturating_add(1);
    }

    /// Observe an already-decomposed `(base_ms, marginal_row_ms)` measurement pair.
    pub fn observe_pair(&mut self, base_ms: f64, marginal_row_ms: f64) {
        if !base_ms.is_finite() || base_ms <= 0.0 || !marginal_row_ms.is_finite() {
            return;
        }
        let alpha = self.alpha;
        self.base_ms = (1.0 - alpha) * self.base_ms + alpha * base_ms;
        self.marginal_row_ms =
            ((1.0 - alpha) * self.marginal_row_ms + alpha * marginal_row_ms.max(0.0)).max(0.0);
        self.observations = self.observations.saturating_add(1);
    }

    /// Return the current relative marginal row-cost slope.
    pub fn slope(&self) -> f64 {
        if self.base_ms.is_finite() && self.base_ms > 1e-9 && self.marginal_row_ms.is_finite() {
            (self.marginal_row_ms / self.base_ms)
                .clamp(MIN_MEASURED_SLOPE, MAX_MEASURED_SLOPE)
        } else {
            DEFAULT_COST_SLOPE
        }
    }

    /// Return the current base latency estimate in milliseconds.
    pub fn base_ms(&self) -> f64 {
        self.base_ms
    }

    /// Return the current marginal per-row latency estimate in milliseconds.
    pub fn marginal_row_ms(&self) -> f64 {
        self.marginal_row_ms
    }

    /// Number of observations consumed so far.
    pub fn observations(&self) -> u64 {
        self.observations
    }
}

/// Miss-aware verify-depth slope tracker for SSD-offloaded expert MoE.
///
/// Mirrors the offload miss cost adjustment in oMLX `offload_fast.py`: an EMA
/// of per-cycle cold expert misses adds a capped penalty to the measured
/// verify-row latency slope. Hot workloads with zero misses leave the measured
/// slope untouched (so full `d4`/`d5` drafting still runs), while cold/mixed
/// topics smoothly raise the slope to trim low-confidence tail drafts whose
/// rejected tokens would otherwise trigger wasted SSD/UBC expert misses.
#[derive(Debug, Clone)]
pub struct MissAwareDepthTracker {
    base_slope: f64,
    slope_per_expert: f64,
    slope_cap: f64,
    alpha: f64,
    ema_misses: f64,
}

impl Default for MissAwareDepthTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl MissAwareDepthTracker {
    /// Create a tracker with the default offload slope parameters.
    pub fn new() -> Self {
        Self::with_params(
            DEFAULT_OFFLOAD_BASE_SLOPE,
            DEFAULT_MISS_SLOPE_PER_EXPERT,
            DEFAULT_MISS_SLOPE_CAP,
            DEFAULT_MISS_EMA_ALPHA,
        )
    }

    /// Create a tracker with explicit parameters.
    ///
    /// Non-finite or negative slopes fall back to their defaults; `alpha` is
    /// clamped to `[1e-6, 1.0]` like the other online estimators.
    pub fn with_params(
        base_slope: f64,
        slope_per_expert: f64,
        slope_cap: f64,
        alpha: f64,
    ) -> Self {
        let base_slope = if base_slope.is_finite() && base_slope >= 0.0 {
            base_slope
        } else {
            DEFAULT_OFFLOAD_BASE_SLOPE
        };
        let slope_per_expert =
            if slope_per_expert.is_finite() && slope_per_expert >= 0.0 {
                slope_per_expert
            } else {
                DEFAULT_MISS_SLOPE_PER_EXPERT
            };
        let slope_cap = if slope_cap.is_finite() && slope_cap >= 0.0 {
            slope_cap
        } else {
            DEFAULT_MISS_SLOPE_CAP
        };
        let alpha = if alpha.is_finite() {
            alpha.clamp(1e-6, 1.0)
        } else {
            DEFAULT_MISS_EMA_ALPHA
        };
        Self {
            base_slope,
            slope_per_expert,
            slope_cap,
            alpha,
            ema_misses: 0.0,
        }
    }

    /// Create a tracker honoring optional `BF_OFFLOAD_BASE_SLOPE`,
    /// `BF_MISS_SLOPE_PER_EXPERT`, and `BF_MISS_SLOPE_CAP` overrides.
    pub fn from_env() -> Self {
        fn env_f64(name: &str) -> Option<f64> {
            let raw = std::env::var(name).ok()?;
            let value = raw.trim().parse::<f64>().ok()?;
            (value.is_finite() && value >= 0.0).then_some(value)
        }
        Self::with_params(
            env_f64("BF_OFFLOAD_BASE_SLOPE")
                .unwrap_or(DEFAULT_OFFLOAD_BASE_SLOPE),
            env_f64("BF_MISS_SLOPE_PER_EXPERT")
                .unwrap_or(DEFAULT_MISS_SLOPE_PER_EXPERT),
            env_f64("BF_MISS_SLOPE_CAP").unwrap_or(DEFAULT_MISS_SLOPE_CAP),
            DEFAULT_MISS_EMA_ALPHA,
        )
    }

    /// Fold one cycle's cold expert miss count into the EMA.
    pub fn observe_misses(&mut self, miss_experts: u64) {
        let sample = miss_experts as f64;
        self.ema_misses =
            (1.0 - self.alpha) * self.ema_misses + self.alpha * sample;
    }

    /// Current exponentially-averaged per-cycle cold expert misses.
    pub fn ema_misses(&self) -> f64 {
        self.ema_misses
    }

    /// Return `measured_slope` lifted by the offload base floor and the capped
    /// EMA cold-miss penalty.
    pub fn adjusted_slope(&self, measured_slope: f64) -> f64 {
        measured_slope.max(self.base_slope)
            + (self.ema_misses * self.slope_per_expert).min(self.slope_cap)
    }

    /// Reset the cold-miss EMA back to zero.
    pub fn reset(&mut self) {
        self.ema_misses = 0.0;
    }
}

/// Exact DSpark Algorithm 1 depth planning.
///
/// Returns `argmax_{d in min_depth..=min(cap, probs.len())}`
/// `(1 + sum_{j=1..d} prod_{i=0..j-1} p_i) / (1 + slope * d)`.
pub fn plan_depth(probs: &[f64], cap: usize, slope: f64, min_depth: usize) -> usize {
    let hi = cap.min(probs.len());
    let lo = min_depth.min(hi);
    let mut best = lo;
    let mut best_score = -1.0_f64;
    let mut expected = 1.0_f64;
    let mut survive = 1.0_f64;
    for d in 0..=hi {
        if d > 0 {
            let raw = probs[d - 1];
            let p = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            survive *= p;
            expected += survive;
        }
        if d >= lo {
            let score = expected / (1.0 + slope * d as f64).max(1e-6);
            if score > best_score {
                best = d;
                best_score = score;
            }
        }
    }
    best
}

/// Per-depth EMA acceptance fallback used when no `confidence_head` is available.
///
/// Mirrors `depth.py`'s `observe` fallback: tracks an EMA of conditional
/// acceptance per position, plans expected tokens/ms with a minimum depth of 1,
/// and probes one deeper after a full-accept cycle.
#[derive(Debug, Clone)]
pub struct EmaDepthFallback {
    max_depth: usize,
    slope: f64,
    min_depth: usize,
    ema: Vec<f64>,
    alpha: f64,
}

impl Default for EmaDepthFallback {
    fn default() -> Self {
        Self::new(0)
    }
}

impl EmaDepthFallback {
    /// Create a fallback controller for blocks of at most `max_depth` drafts.
    pub fn new(max_depth: usize) -> Self {
        Self {
            max_depth,
            slope: DEFAULT_COST_SLOPE,
            min_depth: 1,
            ema: vec![EMA_INITIAL; max_depth],
            alpha: EMA_ALPHA,
        }
    }

    /// Create a fallback controller with explicit slope and minimum depth.
    pub fn with_config(max_depth: usize, slope: f64, min_depth: usize) -> Self {
        let mut this = Self::new(max_depth);
        this.slope = slope;
        this.min_depth = min_depth;
        this
    }

    /// Override the marginal verify-row cost slope.
    pub fn with_slope(mut self, slope: f64) -> Self {
        self.slope = slope;
        self
    }

    /// Override the EMA smoothing factor.
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha.clamp(1e-6, 1.0);
        self
    }

    /// Maximum configured depth.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Current per-depth EMA acceptance estimates.
    pub fn ema(&self) -> &[f64] {
        &self.ema
    }

    /// Reset all EMA estimates to their initial value.
    pub fn reset(&mut self) {
        self.ema.fill(EMA_INITIAL);
    }

    /// Update the EMA after a verify cycle and return the next draft depth.
    pub fn observe(&mut self, used: usize, accepted: usize) -> usize {
        let max_depth = self.max_depth;
        if max_depth == 0 {
            return 0;
        }
        let used = used.min(max_depth);
        let accepted = accepted.min(used);
        if self.min_depth >= max_depth {
            return max_depth;
        }
        if self.ema.len() != max_depth {
            self.ema = vec![EMA_INITIAL; max_depth];
        }
        for pos in 0..used {
            let hit = if pos < accepted { 1.0 } else { 0.0 };
            self.ema[pos] = (1.0 - self.alpha) * self.ema[pos] + self.alpha * hit;
            if pos >= accepted {
                break;
            }
        }
        let mut chosen = plan_depth(
            &self.ema,
            max_depth,
            self.slope,
            self.min_depth.max(1),
        );
        if used > 0 && accepted == used && chosen < max_depth {
            chosen = chosen.max(used + 1).min(max_depth);
        }
        chosen
    }

    /// Alias for [`EmaDepthFallback::observe`].
    pub fn observe_cycle(&mut self, used: usize, accepted: usize) -> usize {
        self.observe(used, accepted)
    }

    /// Alias for [`EmaDepthFallback::observe`].
    pub fn next_depth(&mut self, used: usize, accepted: usize) -> usize {
        self.observe(used, accepted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_depth_matches_reference_cases() {
        assert_eq!(
            plan_depth(&[0.97, 0.96, 0.95, 0.93, 0.90], 5, 0.155, 0),
            5
        );
        assert_eq!(
            plan_depth(&[0.82, 0.72, 0.65, 0.55, 0.45], 5, 0.155, 0),
            3
        );
        assert_eq!(
            plan_depth(&[0.55, 0.45, 0.35, 0.30, 0.25], 5, 0.155, 0),
            2
        );
        assert_eq!(
            plan_depth(&[0.10, 0.20, 0.20, 0.20, 0.20], 5, 0.155, 0),
            0
        );
        assert_eq!(plan_depth(&[0.1, 0.1], 5, 0.155, 2), 2);
        assert_eq!(plan_depth(&[], 5, 0.155, 3), 0);
    }

    #[test]
    fn calibrator_starts_at_face_value_and_learns() {
        let mut cal = Calibrator::new();
        assert!((cal.probability(0.8) - 0.8).abs() < 1e-6);
        assert!((cal.probability(0.3) - 0.3).abs() < 1e-6);
        for _ in 0..20 {
            cal.feed(&[0.8, 0.8], 2, 0);
        }
        assert!(cal.probability(0.8) < 0.30);
    }

    #[test]
    fn calibrator_stops_at_first_rejection_and_fades() {
        let mut cal = Calibrator::new();
        for _ in 0..100 {
            cal.feed(&[0.95, 0.95, 0.05], 3, 1);
        }
        let high = cal.bin(0.95);
        let low = cal.bin(0.05);
        assert_eq!(cal.trials[high], 200.0);
        assert_eq!(cal.hits[high], 100.0);
        assert_eq!(cal.trials[low], 0.0);
        assert!((cal.probability(0.95) - (6.0 * 0.95 + 100.0) / 206.0).abs() < 1e-12);

        for _ in 0..2000 {
            cal.feed(&[0.95], 1, 1);
        }
        assert!(cal.trials[high] <= LIMIT);
        assert!(cal.probability(0.95) > 0.9);
        assert!(cal.table().contains('>'));
    }

    #[test]
    fn latency_slope_estimator_defaults_and_tracks() {
        let mut est = LatencySlopeEstimator::new();
        assert!((est.slope() - DEFAULT_COST_SLOPE).abs() < 1e-12);
        // Higher-row observations that grow faster than the prior slope raise the estimate.
        for _ in 0..20 {
            est.observe_cycle(1, 26.5 + 8.0);
            est.observe_cycle(16, 26.5 + 8.0 * 16.0);
        }
        assert!(est.slope() > DEFAULT_COST_SLOPE);
        assert!(est.slope() <= MAX_MEASURED_SLOPE + 1e-12);
        assert!(est.base_ms() > 0.0);
        assert!(est.marginal_row_ms() > 0.0);

        let mut pair = LatencySlopeEstimator::new();
        for _ in 0..50 {
            pair.observe_pair(26.5, 1.5);
        }
        assert!((pair.slope() - 1.5 / 26.5).abs() < 0.02);
    }

    #[test]
    fn latency_slope_estimator_clamps_miss_jitter_slope() {
        let mut est = LatencySlopeEstimator::new();
        // Alternating 2-row/6-row cycles with a 2-miss step (`40 ms` -> `65 ms`)
        // imply a raw slope of ~0.2; the clamp must keep it at MAX_MEASURED_SLOPE.
        for _ in 0..50 {
            est.observe_cycle(2, 40.0);
            est.observe_cycle(6, 65.0);
        }
        assert!(
            (est.slope() - MAX_MEASURED_SLOPE).abs() < 1e-9,
            "slope={}",
            est.slope()
        );

        // A flat/negative marginal fit is floored instead of collapsing to zero.
        let mut flat = LatencySlopeEstimator::new();
        for _ in 0..50 {
            flat.observe_pair(50.0, 0.0);
        }
        assert!(
            (flat.slope() - MIN_MEASURED_SLOPE).abs() < 1e-9,
            "slope={}",
            flat.slope()
        );
    }

    #[test]
    fn latency_slope_estimator_first_sample_preserves_prior_slope() {
        let mut est = LatencySlopeEstimator::new();
        est.observe_cycle(4, 0.01052);
        assert!(
            (est.slope() - DEFAULT_COST_SLOPE).abs() < 1e-9,
            "slope={}",
            est.slope()
        );
        assert!(est.base_ms() > 0.0);
        assert!(est.marginal_row_ms() > 0.0);
    }

    #[test]
    fn ema_fallback_shrinks_and_probes_back_up() {
        let mut ctrl = EmaDepthFallback::new(5);
        for _ in 0..25 {
            let _ = ctrl.observe(3, 0);
        }
        let d = ctrl.observe(3, 0);
        assert!(d <= 2, "depth should shrink on persistent rejection, got {d}");
        let mut d = d;
        for _ in 0..15 {
            d = ctrl.observe(d, d);
        }
        assert_eq!(d, 5);
        let mut full = EmaDepthFallback::with_config(5, DEFAULT_COST_SLOPE, 5);
        assert_eq!(full.observe(5, 0), 5);
    }

    #[test]
    fn miss_tracker_zero_misses_keep_measured_or_base_slope() {
        let tracker = MissAwareDepthTracker::new();
        assert_eq!(tracker.ema_misses(), 0.0);
        assert!(
            (tracker.adjusted_slope(DEFAULT_COST_SLOPE) - DEFAULT_COST_SLOPE)
                .abs()
                < 1e-12
        );
        assert!((tracker.adjusted_slope(0.08) - 0.08).abs() < 1e-12);
        // The offload base slope floors a lower measured slope.
        assert!(
            (tracker.adjusted_slope(0.02) - DEFAULT_OFFLOAD_BASE_SLOPE).abs()
                < 1e-12
        );

        let mut custom =
            MissAwareDepthTracker::with_params(0.12, 0.01, 0.08, 0.2);
        custom.reset();
        assert!((custom.adjusted_slope(0.2) - 0.2).abs() < 1e-12);
        assert!((custom.adjusted_slope(0.05) - 0.12).abs() < 1e-12);
    }

    #[test]
    fn miss_tracker_cold_bursts_cap_slope_and_trim_marginal_tails() {
        let probs = [0.95, 0.90, 0.55, 0.40, 0.35];
        let high = [0.97, 0.96, 0.95, 0.93, 0.90];
        let measured = DEFAULT_COST_SLOPE;
        let mut tracker = MissAwareDepthTracker::new();

        let base_slope = tracker.adjusted_slope(measured);
        let base_depth = plan_depth(&probs, 5, base_slope, 0);
        assert_eq!(base_depth, 4);
        assert_eq!(plan_depth(&high, 5, base_slope, 0), 5);

        // One mild cold step lifts the slope smoothly without hitting the cap.
        tracker.observe_misses(10);
        let mild = tracker.adjusted_slope(measured);
        assert!(mild > base_slope);
        assert!(mild < base_slope + DEFAULT_MISS_SLOPE_CAP - 1e-12);

        // Sustained cold-miss bursts saturate the capped additive penalty.
        for _ in 0..40 {
            tracker.observe_misses(80);
        }
        let capped = tracker.adjusted_slope(measured);
        assert!(
            (capped - (measured + DEFAULT_MISS_SLOPE_CAP)).abs() < 1e-9,
            "capped={capped}"
        );
        let trimmed = plan_depth(&probs, 5, capped, 0);
        assert!(
            trimmed < base_depth,
            "marginal tail should trim: base={base_depth} trimmed={trimmed}"
        );
        // High-confidence tokens retain full depth despite the miss penalty.
        assert_eq!(plan_depth(&high, 5, capped, 0), 5);

        let mut custom =
            MissAwareDepthTracker::with_params(0.105, 0.01, 0.05, 1.0);
        custom.observe_misses(100);
        assert!((custom.adjusted_slope(0.155) - 0.205).abs() < 1e-12);
    }

    #[test]
    fn miss_tracker_recovery_decays_ema_back_to_hot() {
        let mut tracker = MissAwareDepthTracker::new();
        for _ in 0..40 {
            tracker.observe_misses(120);
        }
        let boosted = tracker.adjusted_slope(DEFAULT_COST_SLOPE);
        assert!(boosted > DEFAULT_COST_SLOPE + 0.5 * DEFAULT_MISS_SLOPE_CAP);

        // Returning to a hot working set decays misses geometrically.
        for _ in 0..100 {
            tracker.observe_misses(0);
        }
        assert!(
            tracker.ema_misses() < 1e-3,
            "ema={}",
            tracker.ema_misses()
        );
        let recovered = tracker.adjusted_slope(DEFAULT_COST_SLOPE);
        assert!((recovered - DEFAULT_COST_SLOPE).abs() < 1e-6);
        tracker.reset();
        assert_eq!(tracker.ema_misses(), 0.0);
    }

    #[test]
    fn default_offload_slope_keeps_confident_draft_depth_high() {
        let mut tracker = MissAwareDepthTracker::new();
        // Moderate cold-miss workload: drive the EMA toward 12 misses/cycle.
        for _ in 0..64 {
            tracker.observe_misses(12);
        }
        assert!(
            tracker.ema_misses() > 11.9,
            "ema={}",
            tracker.ema_misses()
        );
        let slope = tracker.adjusted_slope(DEFAULT_COST_SLOPE);
        assert!(
            (slope
                - (DEFAULT_COST_SLOPE
                    + 12.0 * DEFAULT_MISS_SLOPE_PER_EXPERT))
                .abs()
                < 1e-3,
            "slope={slope}"
        );
        let probs = [0.74; 5];
        let depth = plan_depth(&probs, 5, slope, 0);
        assert!(
            depth >= 4,
            "expected d>=4 at p=0.74 with default offload slope, got {depth}"
        );
    }

    #[test]
    fn live_wave27_t04_acceptance_rates_plan_full_depth() {
        assert_eq!(DEFAULT_COST_SLOPE, 0.045);
        assert_eq!(DEFAULT_OFFLOAD_BASE_SLOPE, 0.035);
        assert_eq!(DEFAULT_MISS_SLOPE_PER_EXPERT, 0.0015);
        assert_eq!(DEFAULT_MISS_SLOPE_CAP, 0.035);

        // Exact live Wave 27 T04 conditional acceptance rates:
        // d1=73.9%, d2=76.0%, d3=84.2%, d4=89.2%, d5=89.5%.
        let probs = [0.74, 0.76, 0.84, 0.89, 0.89];
        let mut tracker = MissAwareDepthTracker::new();

        let hot = tracker.adjusted_slope(DEFAULT_COST_SLOPE);
        assert_eq!(plan_depth(&probs, 5, hot, 0), 5);

        // Moderate cold-miss rate (12/cycle) still keeps full depth.
        for _ in 0..64 {
            tracker.observe_misses(12);
        }
        let moderate = tracker.adjusted_slope(DEFAULT_COST_SLOPE);
        assert_eq!(plan_depth(&probs, 5, moderate, 0), 5);

        // Even a saturated cold-miss penalty leaves 74-89% acceptance at d=5.
        for _ in 0..64 {
            tracker.observe_misses(80);
        }
        let cold = tracker.adjusted_slope(DEFAULT_COST_SLOPE);
        assert!(
            (cold - (DEFAULT_COST_SLOPE + DEFAULT_MISS_SLOPE_CAP)).abs() < 1e-9,
            "cold slope={cold}"
        );
        assert_eq!(plan_depth(&probs, 5, cold, 0), 5);
    }
}
