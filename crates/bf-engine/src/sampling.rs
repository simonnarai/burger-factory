//! Deterministic and stochastic token sampling.
//!
//! The sampler is intentionally dependency-free: it uses a small Xoshiro256**
//! generator seeded through SplitMix64 so seeded runs are reproducible across
//! platforms and hosts.

/// Token sampling configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    /// Sampling temperature. `<= 0.0` selects greedy argmax decoding.
    pub temperature: f32,
    /// Nucleus sampling probability mass in `(0, 1]`.
    pub top_p: f32,
    /// Optional top-k candidate cap (`Some(0)` disables the cap).
    pub top_k: Option<usize>,
    /// Optional minimum probability relative to the most likely token.
    pub min_p: Option<f32>,
    /// Repetition penalty applied to tokens already in the history.
    pub repetition_penalty: f32,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Maximum number of tokens to generate.
    pub max_tokens: usize,
    /// Token ids that terminate generation.
    pub stop_token_ids: Vec<u32>,
    /// Text sequences that terminate generation.
    pub stop_sequences: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            repetition_penalty: 1.0,
            seed: None,
            max_tokens: 256,
            stop_token_ids: Vec::new(),
            stop_sequences: Vec::new(),
        }
    }
}

impl SamplingParams {
    /// Construct greedy decoding parameters with `max_tokens`.
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            ..Self::default()
        }
    }

    /// Return a copy configured for stochastic sampling.
    pub fn stochastic(mut self, temperature: f32, top_p: f32, seed: u64) -> Self {
        self.temperature = temperature;
        self.top_p = top_p;
        self.seed = Some(seed);
        self
    }
}

/// True when `params` is pure untruncated softmax sampling: finite positive
/// temperature, no top-p/top-k/min-p truncation, and no repetition penalty.
///
/// Under these settings the target distribution is exactly
/// `softmax(logits / temperature)` over the full vocabulary, which the
/// GPU-assisted support-only verification fast path handles losslessly.
pub fn is_untruncated_softmax(params: &SamplingParams) -> bool {
    params.temperature > 0.0
        && params.temperature.is_finite()
        && params.top_p >= 1.0
        && params.top_k.unwrap_or(0) == 0
        && params.min_p.map_or(true, |min_p| min_p <= 0.0)
        && params.repetition_penalty == 1.0
}

/// Lightweight deterministic Xoshiro256** PRNG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: [u64; 4],
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    /// Create a generator from a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
        ];
        if state == [0; 4] {
            state[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self { state }
    }

    /// Alias for [`Rng::new`].
    pub fn from_seed(seed: u64) -> Self {
        Self::new(seed)
    }

    /// Next uniformly distributed 64-bit integer.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Next uniform `f64` in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        // Top 53 bits give an exact uniformly spaced double in [0, 1).
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Next uniform `f32` in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Next uniformly distributed 32-bit integer.
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

impl Default for Rng {
    fn default() -> Self {
        Self::new(0)
    }
}

/// Fast greedy argmax that avoids allocating a vocabulary-sized vector.
///
/// NaNs are treated as `-inf`; ties resolve to the lowest token id.
pub fn sample_greedy(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        let v = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        if i == 0 || v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

fn apply_repetition_penalty(logits: &mut [f32], history: &[u32], penalty: f32) {
    if !penalty.is_finite() || penalty <= 0.0 || (penalty - 1.0).abs() <= f32::EPSILON {
        return;
    }
    let mut seen = std::collections::HashSet::new();
    for &tok in history {
        if !seen.insert(tok) {
            continue;
        }
        let idx = tok as usize;
        let Some(score) = logits.get_mut(idx) else {
            continue;
        };
        if !score.is_finite() {
            continue;
        }
        if *score > 0.0 {
            *score /= penalty;
        } else {
            *score *= penalty;
        }
    }
}

fn softmax_from_adjusted(adjusted: &[f32]) -> Vec<f32> {
    let n = adjusted.len();
    if n == 0 {
        return Vec::new();
    }
    let mut max_val = f32::NEG_INFINITY;
    for &raw in adjusted {
        let v = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        // All entries are -inf / NaN: fall back to one-hot token 0.
        let mut out = vec![0.0f32; n];
        out[0] = 1.0;
        return out;
    }
    let mut probs = vec![0.0f32; n];
    let mut sum = 0.0f64;
    for (i, &raw) in adjusted.iter().enumerate() {
        let v = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        if v == f32::NEG_INFINITY {
            continue;
        }
        let e = ((v - max_val) as f64).exp();
        probs[i] = e as f32;
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let mut out = vec![0.0f32; n];
        let tok = sample_greedy(adjusted) as usize;
        if tok < n {
            out[tok] = 1.0;
        }
        return out;
    }
    for p in &mut probs {
        *p = (*p as f64 / sum) as f32;
    }
    probs
}

/// Compute the exact normalized target distribution after applying
/// temperature, repetition penalty, top-k, top-p, and min-p.
///
/// For `temperature <= 0.0` the returned distribution is one-hot at the greedy
/// argmax (after repetition penalty).
pub fn logits_to_probs(logits: &[f32], params: &SamplingParams, history: &[u32]) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }

    let mut adjusted = logits.to_vec();
    apply_repetition_penalty(&mut adjusted, history, params.repetition_penalty);

    if params.temperature <= 0.0 || !params.temperature.is_finite() {
        let tok = sample_greedy(&adjusted) as usize;
        let mut probs = vec![0.0f32; n];
        if tok < n {
            probs[tok] = 1.0;
        }
        return probs;
    }

    let inv_temp = 1.0 / params.temperature;
    for v in &mut adjusted {
        if v.is_finite() {
            *v *= inv_temp;
        } else if v.is_nan() {
            *v = f32::NEG_INFINITY;
        }
    }

    // Top-k filtering: retain the k highest logits (ties by lower token id).
    if let Some(k) = params.top_k {
        if k > 0 && k < n {
            let mut order: Vec<usize> = (0..n).collect();
            let cmp = |&a: &usize, &b: &usize| {
                let av = if adjusted[a].is_nan() {
                    f32::NEG_INFINITY
                } else {
                    adjusted[a]
                };
                let bv = if adjusted[b].is_nan() {
                    f32::NEG_INFINITY
                } else {
                    adjusted[b]
                };
                bv.partial_cmp(&av)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            };
            // Partition in O(n) instead of sorting all n indices: the same
            // total order (including lower-id tie-breaking) leaves exactly
            // the top-k entries in `order[..k]`.
            order.select_nth_unstable_by(k, cmp);
            for &idx in &order[k..] {
                adjusted[idx] = f32::NEG_INFINITY;
            }
        }
    }

    let mut probs = softmax_from_adjusted(&adjusted);

    // Top-p (nucleus) filtering.
    if params.top_p < 1.0 {
        let threshold = params.top_p.max(0.0) as f64;
        let mut candidates: Vec<usize> = Vec::new();
        let kept = if n > 2048 && threshold < 1.0 {
            // Fast exact two-tier filter: 99.5%+ of vocab entries are tiny,
            // so if the tokens at >= 1e-4 already reach the threshold, no
            // smaller-probability token can ever enter the nucleus.
            let mut hi_sum = 0.0f64;
            for i in 0..n {
                if probs[i] >= 1e-4 {
                    candidates.push(i);
                    hi_sum += probs[i] as f64;
                }
            }
            let mut kept = if !candidates.is_empty() && hi_sum >= threshold {
                let (kept, sufficient) = top_p_filter(&probs, &mut candidates, threshold);
                sufficient.then_some(kept)
            } else {
                None
            };

            if kept.is_none() {
                candidates.clear();
                let mut mid_sum = 0.0f64;
                for i in 0..n {
                    if probs[i] >= 1e-6 {
                        candidates.push(i);
                        mid_sum += probs[i] as f64;
                    }
                }
                if !candidates.is_empty() && mid_sum >= threshold {
                    let (candidate_kept, sufficient) =
                        top_p_filter(&probs, &mut candidates, threshold);
                    if sufficient {
                        kept = Some(candidate_kept);
                    }
                }
            }

            if let Some(kept) = kept {
                kept
            } else {
                candidates.clear();
                for i in 0..n {
                    if probs[i] > 0.0 {
                        candidates.push(i);
                    }
                }
                let (kept, _) = top_p_filter(&probs, &mut candidates, threshold);
                kept
            }
        } else {
            for i in 0..n {
                if probs[i] > 0.0 {
                    candidates.push(i);
                }
            }
            let (kept, _) = top_p_filter(&probs, &mut candidates, threshold);
            kept
        };

        probs.fill(0.0);
        for (idx, p) in kept {
            probs[idx] = p;
        }
    }

    // Min-p filtering relative to the maximum remaining probability.
    if let Some(min_p) = params.min_p {
        if min_p.is_finite() && min_p > 0.0 {
            let max_prob = probs.iter().copied().fold(0.0f32, f32::max);
            let cutoff = max_prob * min_p;
            for p in &mut probs {
                if *p < cutoff {
                    *p = 0.0;
                }
            }
        }
    }

    // Renormalize; fall back to greedy if filtering removed all mass.
    let sum: f64 = probs.iter().map(|&p| p as f64).sum();
    if sum > 0.0 && sum.is_finite() {
        for p in &mut probs {
            *p = (*p as f64 / sum) as f32;
        }
    } else {
        let tok = sample_greedy(&adjusted) as usize;
        probs.fill(0.0);
        if tok < n {
            probs[tok] = 1.0;
        }
    }
    probs
}

/// Sort the candidate set with the exact nucleus ordering, apply the top-p
/// keep loop, and report whether the selected candidates were sufficient to
/// reach `threshold` (or break early). When `sufficient` is false, the caller
/// must retry with a superset of candidates.
fn top_p_filter(
    probs: &[f32],
    candidates: &mut Vec<usize>,
    threshold: f64,
) -> (Vec<(usize, f32)>, bool) {
    candidates.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let mut kept: Vec<(usize, f32)> = Vec::new();
    let mut cumulative = 0.0f64;
    for &idx in candidates.iter() {
        if kept.is_empty() || cumulative < threshold {
            kept.push((idx, probs[idx]));
            cumulative += probs[idx] as f64;
        } else {
            return (kept, true);
        }
    }
    let sufficient = kept.is_empty() || cumulative >= threshold;
    (kept, sufficient)
}

fn sample_from_probs(probs: &[f32], rng: &mut Rng) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let sum: f64 = probs.iter().map(|&p| p as f64).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return sample_greedy(probs);
    }
    let target = rng.next_f64() * sum;
    let mut cdf = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        let p = p as f64;
        if p <= 0.0 {
            continue;
        }
        cdf += p;
        if target < cdf {
            return i as u32;
        }
    }
    // Fallback to the last non-zero token (guards against rounding at 1.0).
    for (i, &p) in probs.iter().enumerate().rev() {
        if p > 0.0 {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

/// Sample a token directly from a sparse `(ids, probs)` distribution without
/// allocating a vocabulary-sized dense vector.
///
/// Entries with non-positive probabilities are ignored. If the inputs are
/// empty or the probabilities do not have a positive finite sum, this falls
/// back to the highest-probability entry (ties resolved by lowest token id).
pub fn sample_from_sparse_probs(ids: &[u32], probs: &[f32], rng: &mut Rng) -> u32 {
    let len = ids.len().min(probs.len());
    if len == 0 {
        return 0;
    }
    let ids = &ids[..len];
    let probs = &probs[..len];
    let sum: f64 = probs.iter().map(|&p| p as f64).sum();
    if sum <= 0.0 || !sum.is_finite() {
        let mut best_idx = 0usize;
        let mut best_prob = f32::NEG_INFINITY;
        for (i, &raw) in probs.iter().enumerate() {
            let p = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
            if i == 0 || p > best_prob || (p == best_prob && ids[i] < ids[best_idx]) {
                best_prob = p;
                best_idx = i;
            }
        }
        return ids[best_idx];
    }
    let target = rng.next_f64() * sum;
    let mut cdf = 0.0f64;
    for (&id, &raw_p) in ids.iter().zip(probs.iter()) {
        let p = raw_p as f64;
        if p <= 0.0 {
            continue;
        }
        cdf += p;
        if target < cdf {
            return id;
        }
    }
    // Fallback to the last non-zero token (guards against rounding at 1.0).
    for (&id, &p) in ids.iter().zip(probs.iter()).rev() {
        if p > 0.0 {
            return id;
        }
    }
    ids[len - 1]
}

/// Sample a token from `logits` and return `(sampled_token, normalized_probs)`.
///
/// When `temperature <= 0.0`, the token is the greedy argmax (after repetition
/// penalty) and `normalized_probs` is one-hot.
pub fn sample_token(
    logits: &[f32],
    params: &SamplingParams,
    history: &[u32],
    rng: &mut Rng,
) -> (u32, Vec<f32>) {
    if logits.is_empty() {
        return (0, Vec::new());
    }
    if params.temperature <= 0.0 || !params.temperature.is_finite() {
        // Fast greedy path when no repetition penalty needs to be applied.
        let penalty_is_one = !params.repetition_penalty.is_finite()
            || params.repetition_penalty <= 0.0
            || (params.repetition_penalty - 1.0).abs() <= f32::EPSILON;
        let token = if penalty_is_one || history.is_empty() {
            sample_greedy(logits)
        } else {
            let mut adjusted = logits.to_vec();
            apply_repetition_penalty(&mut adjusted, history, params.repetition_penalty);
            sample_greedy(&adjusted)
        };
        let mut probs = vec![0.0f32; logits.len()];
        if (token as usize) < probs.len() {
            probs[token as usize] = 1.0;
        }
        return (token, probs);
    }

    let probs = logits_to_probs(logits, params, history);
    let token = sample_from_probs(&probs, rng);
    (token, probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_argmax_handles_ties_and_nan() {
        assert_eq!(sample_greedy(&[1.0, 3.0, 2.0]), 1);
        assert_eq!(sample_greedy(&[2.0, 2.0, 1.0]), 0);
        assert_eq!(sample_greedy(&[f32::NAN, 0.5, 0.25]), 1);
        assert_eq!(sample_greedy(&[]), 0);
    }

    #[test]
    fn temperature_zero_matches_greedy_one_hot() {
        let logits = [0.1, 4.0, -1.0, 2.0];
        let params = SamplingParams::default();
        let probs = logits_to_probs(&logits, &params, &[]);
        assert_eq!(probs, vec![0.0, 1.0, 0.0, 0.0]);
        let mut rng = Rng::new(7);
        let (tok, probs) = sample_token(&logits, &params, &[], &mut rng);
        assert_eq!(tok, 1);
        assert_eq!(probs[1], 1.0);
    }

    #[test]
    fn untruncated_softmax_detection_matches_conditions() {
        let base = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            repetition_penalty: 1.0,
            ..SamplingParams::default()
        };
        assert!(is_untruncated_softmax(&base));
        assert!(is_untruncated_softmax(&SamplingParams {
            top_p: 1.5,
            top_k: Some(0),
            min_p: Some(0.0),
            ..base.clone()
        }));
        for params in [
            SamplingParams { temperature: 0.0, ..base.clone() },
            SamplingParams { temperature: f32::INFINITY, ..base.clone() },
            SamplingParams { top_p: 0.95, ..base.clone() },
            SamplingParams { top_k: Some(64), ..base.clone() },
            SamplingParams { min_p: Some(0.05), ..base.clone() },
            SamplingParams { repetition_penalty: 1.1, ..base.clone() },
        ] {
            assert!(!is_untruncated_softmax(&params), "{params:?}");
        }
    }

    #[test]
    fn seeded_sampling_is_deterministic() {
        let logits = [0.2, 0.4, 0.1, 0.9, 0.3];
        let params = SamplingParams {
            temperature: 0.9,
            top_p: 0.9,
            seed: Some(12345),
            ..SamplingParams::default()
        };
        let mut rng_a = Rng::new(params.seed.unwrap());
        let mut rng_b = Rng::new(params.seed.unwrap());
        let mut seq_a = Vec::new();
        let mut seq_b = Vec::new();
        for _ in 0..20 {
            seq_a.push(sample_token(&logits, &params, &[], &mut rng_a).0);
            seq_b.push(sample_token(&logits, &params, &[], &mut rng_b).0);
        }
        assert_eq!(seq_a, seq_b);
        assert!(seq_a.iter().any(|&t| t != 0));
    }

    #[test]
    fn top_k_restricts_support() {
        let logits = [1.0, 5.0, 4.0, 3.0, 2.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: Some(2),
            ..SamplingParams::default()
        };
        let probs = logits_to_probs(&logits, &params, &[]);
        assert_eq!(probs[0], 0.0);
        assert_eq!(probs[3], 0.0);
        assert_eq!(probs[4], 0.0);
        assert!(probs[1] > 0.0 && probs[2] > 0.0);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn top_p_keeps_smallest_nucleus() {
        // Probabilities with temperature=1: roughly [0.5, 0.3, 0.15, 0.05].
        let logits = [0.0f32, (0.6f32).ln(), (0.3f32).ln(), (0.1f32).ln()];
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.75,
            ..SamplingParams::default()
        };
        let probs = logits_to_probs(&logits, &params, &[]);
        assert!(probs[0] > 0.0);
        assert!(probs[1] > 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[3], 0.0);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn min_p_drops_low_probability_tail() {
        let logits = [3.0f32, 2.0, 0.0, -1.0];
        let params = SamplingParams {
            temperature: 1.0,
            min_p: Some(0.2),
            ..SamplingParams::default()
        };
        let probs = logits_to_probs(&logits, &params, &[]);
        let max_p = probs.iter().copied().fold(0.0f32, f32::max);
        assert!(probs[0] >= max_p * 0.2);
        assert_eq!(probs[3], 0.0);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn repetition_penalty_changes_argmax_and_probabilities() {
        let logits = [2.0f32, 1.5, 0.5];
        assert_eq!(sample_greedy(&logits), 0);
        let penalized = SamplingParams {
            repetition_penalty: 4.0,
            ..SamplingParams::default()
        };
        let probs = logits_to_probs(&logits, &penalized, &[0]);
        // Token 0 becomes 2.0 / 4.0 = 0.5, token 1 remains 1.5 -> token 1 wins.
        assert_eq!(probs, vec![0.0, 1.0, 0.0]);
        // Repeated history entries apply the penalty once per unique token.
        assert_eq!(logits_to_probs(&logits, &penalized, &[0, 0, 0]), probs);
        let (tok, _) = sample_token(&logits, &penalized, &[0], &mut Rng::new(1));
        assert_eq!(tok, 1);
    }

    #[test]
    fn rng_streams_are_reproducible_and_bounded() {
        let mut a = Rng::new(0xDEAD_BEEF);
        let mut b = Rng::new(0xDEAD_BEEF);
        for _ in 0..32 {
            let va = a.next_u64();
            assert_eq!(va, b.next_u64());
            let f = a.next_f64();
            let fb = b.next_f64();
            assert_eq!(f, fb);
            assert!((0.0..1.0).contains(&f));
            let g = a.next_f32();
            let gb = b.next_f32();
            assert_eq!(g, gb);
            assert!((0.0..1.0).contains(&g));
        }
        assert_ne!(Rng::new(1).next_u64(), Rng::new(2).next_u64());
    }

    const LARGE_VOCAB: usize = 131_072;

    fn deterministic_logits(v: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        (0..v)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
            .collect()
    }

    /// Naive full-sort reference matching the original sampler implementation.
    fn reference_logits_to_probs(
        logits: &[f32],
        params: &SamplingParams,
        history: &[u32],
    ) -> Vec<f32> {
        let n = logits.len();
        if n == 0 {
            return Vec::new();
        }
        let mut adjusted = logits.to_vec();
        apply_repetition_penalty(&mut adjusted, history, params.repetition_penalty);
        if params.temperature <= 0.0 || !params.temperature.is_finite() {
            let tok = sample_greedy(&adjusted) as usize;
            let mut probs = vec![0.0f32; n];
            if tok < n {
                probs[tok] = 1.0;
            }
            return probs;
        }
        let inv_temp = 1.0 / params.temperature;
        for v in &mut adjusted {
            if v.is_finite() {
                *v *= inv_temp;
            } else if v.is_nan() {
                *v = f32::NEG_INFINITY;
            }
        }
        if let Some(k) = params.top_k {
            if k > 0 && k < n {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| {
                    let av = if adjusted[a].is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        adjusted[a]
                    };
                    let bv = if adjusted[b].is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        adjusted[b]
                    };
                    bv.partial_cmp(&av)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.cmp(&b))
                });
                for &idx in &order[k..] {
                    adjusted[idx] = f32::NEG_INFINITY;
                }
            }
        }
        let mut probs = softmax_from_adjusted(&adjusted);
        if params.top_p < 1.0 {
            let threshold = params.top_p.max(0.0) as f64;
            let mut order: Vec<usize> = (0..n).filter(|&i| probs[i] > 0.0).collect();
            order.sort_by(|&a, &b| {
                probs[b]
                    .partial_cmp(&probs[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            let mut keep = vec![false; n];
            let mut cumulative = 0.0f64;
            let mut kept = 0usize;
            for &idx in &order {
                if kept == 0 || cumulative < threshold {
                    keep[idx] = true;
                    kept += 1;
                    cumulative += probs[idx] as f64;
                } else {
                    break;
                }
            }
            for (i, slot) in probs.iter_mut().enumerate() {
                if !keep[i] {
                    *slot = 0.0;
                }
            }
        }
        if let Some(min_p) = params.min_p {
            if min_p.is_finite() && min_p > 0.0 {
                let max_prob = probs.iter().copied().fold(0.0f32, f32::max);
                let cutoff = max_prob * min_p;
                for p in &mut probs {
                    if *p < cutoff {
                        *p = 0.0;
                    }
                }
            }
        }
        let sum: f64 = probs.iter().map(|&p| p as f64).sum();
        if sum > 0.0 && sum.is_finite() {
            for p in &mut probs {
                *p = (*p as f64 / sum) as f32;
            }
        } else {
            let tok = sample_greedy(&adjusted) as usize;
            probs.fill(0.0);
            if tok < n {
                probs[tok] = 1.0;
            }
        }
        probs
    }

    fn assert_probs_match(label: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let mut max_diff = 0.0f32;
        for (i, (&a, &b)) in got.iter().zip(want.iter()).enumerate() {
            assert!(!a.is_nan(), "{label}: NaN at token {i}");
            assert!(!b.is_nan(), "{label}: reference NaN at token {i}");
            let diff = (a - b).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            assert_eq!(
                a == 0.0,
                b == 0.0,
                "{label}: support mismatch at token {i}: got {a}, want {b}"
            );
        }
        assert!(
            max_diff < 1e-7,
            "{label}: max absolute difference {max_diff} >= 1e-7"
        );
    }

    fn check_case_against_reference(
        label: &str,
        logits: &[f32],
        params: &SamplingParams,
        history: &[u32],
        seeds: &[u64],
        draws: usize,
    ) {
        let got = logits_to_probs(logits, params, history);
        let want = reference_logits_to_probs(logits, params, history);
        assert_probs_match(label, &got, &want);

        for &seed in seeds {
            let mut got_rng = Rng::new(seed);
            let mut want_rng = Rng::new(seed);
            for draw in 0..draws {
                let (got_tok, got_probs) = sample_token(logits, params, history, &mut got_rng);
                let want_tok = sample_from_probs(&want, &mut want_rng);
                assert_eq!(
                    got_tok, want_tok,
                    "{label}: sample_token draw {draw} (seed {seed}) mismatch"
                );
                assert_probs_match(
                    &format!("{label} draw {draw} seed {seed}"),
                    &got_probs,
                    &want,
                );
            }
        }
    }

    #[test]
    fn large_vocab_fast_sampling_matches_full_sort_reference() {
        let v = LARGE_VOCAB;

        // Peaked distribution: top few tokens hold almost all mass.
        let mut peaked = vec![-30.0f32; v];
        peaked[0] = 9.0;
        peaked[7] = 8.0;
        peaked[12_345] = 7.5;
        peaked[65_535] = 7.0;
        peaked[131_071] = 6.0;
        check_case_against_reference(
            "peaked",
            &peaked,
            &SamplingParams {
                temperature: 0.8,
                top_p: 0.9,
                ..SamplingParams::default()
            },
            &[],
            &[1, 2],
            4,
        );
        check_case_against_reference(
            "peaked_top_p_zero",
            &peaked,
            &SamplingParams {
                temperature: 0.8,
                top_p: 0.0,
                ..SamplingParams::default()
            },
            &[],
            &[3],
            2,
        );

        // Medium-entropy grouped distribution: hi tier alone is below the
        // threshold, so the mid tier (1e-6) must be used.
        let mut medium = vec![-25.0f32; v];
        for slot in medium.iter_mut().take(64) {
            *slot = 0.0;
        }
        for slot in medium.iter_mut().skip(64).take(4096) {
            *slot = -5.0;
        }
        check_case_against_reference(
            "medium_entropy_mid_tier",
            &medium,
            &SamplingParams {
                temperature: 1.0,
                top_p: 0.95,
                ..SamplingParams::default()
            },
            &[],
            &[4, 5],
            3,
        );
        check_case_against_reference(
            "medium_entropy_hi_tier",
            &medium,
            &SamplingParams {
                temperature: 1.0,
                top_p: 0.6,
                ..SamplingParams::default()
            },
            &[],
            &[6],
            2,
        );

        // Medium-entropy random logits.
        let random_medium = deterministic_logits(v, 0xA11CE, 4.0);
        check_case_against_reference(
            "medium_entropy_random",
            &random_medium,
            &SamplingParams {
                temperature: 0.9,
                top_p: 0.9,
                ..SamplingParams::default()
            },
            &[],
            &[7],
            2,
        );

        // Flat uniform distribution.
        let flat = vec![0.0f32; v];
        check_case_against_reference(
            "flat_uniform",
            &flat,
            &SamplingParams {
                temperature: 1.0,
                top_p: 0.9,
                ..SamplingParams::default()
            },
            &[],
            &[8],
            1,
        );

        // Dense tie group whose individual probability sits at ~1e-4, right
        // on the fast-path boundary; ties must still resolve by lower id.
        let mut ties = vec![-40.0f32; v];
        ties[0] = 0.0;
        let tie_weight = 1e-4f32 / (1.0f32 - 4096.0f32 * 1e-4f32);
        let tie_logit = tie_weight.ln();
        for slot in ties.iter_mut().skip(1).take(4096) {
            *slot = tie_logit;
        }
        for (idx, top_p) in [0.5f32, 0.8, 0.95].into_iter().enumerate() {
            check_case_against_reference(
                &format!("ties_1e-4_top_p_{idx}"),
                &ties,
                &SamplingParams {
                    temperature: 1.0,
                    top_p,
                    ..SamplingParams::default()
                },
                &[],
                &[9],
                2,
            );
        }
        check_case_against_reference(
            "ties_1e-4_top_k",
            &ties,
            &SamplingParams {
                temperature: 1.0,
                top_p: 0.9,
                top_k: Some(2049),
                ..SamplingParams::default()
            },
            &[],
            &[10],
            2,
        );

        // Combined top_k + top_p + min_p.
        let combo_logits = deterministic_logits(v, 0xC0FFEE, 5.0);
        check_case_against_reference(
            "top_k_top_p_min_p",
            &combo_logits,
            &SamplingParams {
                temperature: 0.65,
                top_p: 0.9,
                top_k: Some(512),
                min_p: Some(0.01),
                ..SamplingParams::default()
            },
            &[],
            &[11, 12],
            2,
        );

        // NaNs and -inf logits.
        let mut nans = deterministic_logits(v, 0xDEAD_BEEF, 4.0);
        for i in (0..v).step_by(7) {
            nans[i] = f32::NAN;
        }
        for i in (3..v).step_by(11) {
            nans[i] = f32::NEG_INFINITY;
        }
        nans[1234] = 12.0;
        check_case_against_reference(
            "nans",
            &nans,
            &SamplingParams {
                temperature: 0.9,
                top_p: 0.85,
                top_k: Some(256),
                ..SamplingParams::default()
            },
            &[],
            &[13],
            3,
        );

        // Repetition penalty with duplicates and out-of-range history tokens.
        let rep_logits = deterministic_logits(v, 0xBEEF, 3.0);
        let rep_history = [0u32, 7, 7, 12_345, 12_345, 65_535, 999_999];
        check_case_against_reference(
            "repetition_penalty",
            &rep_logits,
            &SamplingParams {
                temperature: 0.75,
                top_p: 0.9,
                top_k: Some(1024),
                min_p: Some(0.005),
                repetition_penalty: 1.35,
                ..SamplingParams::default()
            },
            &rep_history,
            &[14],
            3,
        );
        check_case_against_reference(
            "greedy_repetition_penalty",
            &peaked,
            &SamplingParams {
                temperature: 0.0,
                repetition_penalty: 1.5,
                ..SamplingParams::default()
            },
            &[0, 7, 7],
            &[15],
            2,
        );
    }

    #[test]
    fn sample_from_sparse_probs_matches_dense_distribution() {
        let ids = [2u32, 5, 9, 17];
        let sparse_probs = [0.05f32, 0.15, 0.3, 0.5];
        let mut dense_probs = vec![0.0f32; 18];
        for (&id, &p) in ids.iter().zip(sparse_probs.iter()) {
            dense_probs[id as usize] = p;
        }
        for seed in 0..16u64 {
            let mut sparse_rng = Rng::new(seed);
            let mut dense_rng = Rng::new(seed);
            for _ in 0..64 {
                let sparse_tok = sample_from_sparse_probs(&ids, &sparse_probs, &mut sparse_rng);
                let dense_tok = sample_from_probs(&dense_probs, &mut dense_rng);
                assert_eq!(sparse_tok, dense_tok);
                assert!(ids.contains(&sparse_tok));
            }
        }

        // Unsorted ids are also supported and only return listed token ids.
        let unsorted_ids = [9u32, 2, 17, 5];
        let mut rng = Rng::new(0x5EED);
        for _ in 0..128 {
            let tok = sample_from_sparse_probs(&unsorted_ids, &sparse_probs, &mut rng);
            assert!(unsorted_ids.contains(&tok));
        }
    }

    #[test]
    fn sample_from_sparse_probs_empty_inputs() {
        let mut rng = Rng::new(1);
        assert_eq!(sample_from_sparse_probs(&[], &[], &mut rng), 0);
        assert_eq!(sample_from_sparse_probs(&[4], &[], &mut rng), 0);
        assert_eq!(sample_from_sparse_probs(&[], &[0.5], &mut rng), 0);
    }

    #[test]
    fn sample_from_sparse_probs_rounding_at_one_returns_last_token() {
        let ids = [11u32, 22, 33, 44];
        let probs = [0.2f32, 0.3, 0.5, 0.0];
        let sum: f64 = probs.iter().map(|&p| p as f64).sum();
        assert!((sum - 1.0).abs() < 1e-6);

        // Find a seed whose first uniform draw is extremely close to 1.0.
        let mut seed = 0u64;
        let draw = loop {
            let mut candidate = Rng::new(seed);
            let f = candidate.next_f64();
            if f > 0.999 {
                break f;
            }
            seed += 1;
        };
        assert!(draw < 1.0 && draw > 0.999);

        let mut rng = Rng::new(seed);
        let tok = sample_from_sparse_probs(&ids, &probs, &mut rng);
        assert_eq!(tok, 33);
    }

    #[test]
    fn sample_from_sparse_probs_zero_sum_falls_back_to_highest_probability() {
        let mut rng = Rng::new(42);
        assert_eq!(
            sample_from_sparse_probs(&[9, 4, 7], &[0.0, 0.0, 0.0], &mut rng),
            4
        );
        assert_eq!(
            sample_from_sparse_probs(&[9, 4, 7], &[-0.5, -0.1, -0.2], &mut rng),
            4
        );
        assert_eq!(
            sample_from_sparse_probs(
                &[9, 4, 7],
                &[f32::NAN, f32::NAN, f32::NAN],
                &mut rng
            ),
            4
        );
        // A single positive entry is always selected.
        for _ in 0..16 {
            assert_eq!(
                sample_from_sparse_probs(&[9, 4, 7], &[0.0, 1.0, 0.0], &mut rng),
                4
            );
        }
    }
}
