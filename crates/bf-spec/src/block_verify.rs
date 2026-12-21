//! Exact Sun et al. (ICML 2024) block-level draft verification.
//!
//! This is a pure-fp64 Rust port of `omlx_mods/mods/deepseek_v41/block_verify.py`.
//! Given `k` drafted tokens with target distributions `p_0..p_k` and (optionally)
//! sparse/dense draft distributions `q_0..q_{k-1}`, the backward block residual
//! test accepts a prefix length and draws a replacement/bonus token while
//! preserving the exact target distribution.

use crate::SpecError;

/// Top-k / top-p sparse draft distribution per block position.
///
/// `ids[i][j]` is token id `j` at block position `i`, and `probs[i][j]` is its
/// normalized proposal probability. `None` in APIs that take `Option` means a
/// one-hot proposal.
///
/// A one-hot context-copy position `j` may also be represented per-row in two
/// equivalent ways:
/// - explicitly as `ids[j] = vec![draft_tokens[j]]`, `probs[j] = vec![1.0]`; or
/// - implicitly with empty rows `ids[j] = Vec::new()`, `probs[j] = Vec::new()`,
///   which means one-hot at `draft_tokens[j]`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SparseDraftQ {
    /// Candidate token ids for each block position.
    pub ids: Vec<Vec<u32>>,
    /// Candidate probabilities matching [`SparseDraftQ::ids`].
    pub probs: Vec<Vec<f64>>,
}

impl SparseDraftQ {
    /// Construct a sparse draft distribution from per-position ids and probabilities.
    pub fn new(ids: Vec<Vec<u32>>, probs: Vec<Vec<f64>>) -> Self {
        Self { ids, probs }
    }

    /// Number of block positions.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether there are no block positions.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Construct one explicit one-hot row (`ids = [token]`, `probs = [1.0]`)
    /// for every drafted token.
    pub fn one_hot(draft_tokens: &[u32]) -> Self {
        let mut out = Self::default();
        for &token in draft_tokens {
            out.push_one_hot(token);
        }
        out
    }

    /// Append one explicit one-hot row (`ids = [token]`, `probs = [1.0]`).
    pub fn push_one_hot(&mut self, token: u32) {
        self.ids.push(vec![token]);
        self.probs.push(vec![1.0]);
    }

    /// Validate that ids and probs have matching shapes and finite non-negative masses.
    pub fn validate(&self) -> Result<(), SpecError> {
        if self.ids.len() != self.probs.len() {
            return Err(SpecError::DimensionMismatch(format!(
                "SparseDraftQ ids rows {} != probs rows {}",
                self.ids.len(),
                self.probs.len()
            )));
        }
        for (i, (ids, probs)) in self.ids.iter().zip(self.probs.iter()).enumerate() {
            if ids.len() != probs.len() {
                return Err(SpecError::DimensionMismatch(format!(
                    "SparseDraftQ row {i}: ids {} != probs {}",
                    ids.len(),
                    probs.len()
                )));
            }
            if probs.iter().any(|p| !p.is_finite() || *p < 0.0) {
                return Err(SpecError::InvalidDistribution(format!(
                    "SparseDraftQ row {i} contains invalid probability"
                )));
            }
        }
        Ok(())
    }
}

/// Sparse target distribution per verify row `0..=k`.
///
/// `ids[i]` and `probs[i]` hold the sparse support of target row `p_i`; row `k`
/// is the bonus distribution after all `k` draft tokens are accepted. Rows are
/// normalized internally over their support, so unnormalized non-negative
/// weights are also accepted.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SparseTargetP {
    /// Candidate token ids for each verify row `0..=k`.
    pub ids: Vec<Vec<u32>>,
    /// Candidate probabilities matching [`SparseTargetP::ids`].
    pub probs: Vec<Vec<f64>>,
}

impl SparseTargetP {
    /// Construct a sparse target distribution from per-row ids and probabilities.
    pub fn new(ids: Vec<Vec<u32>>, probs: Vec<Vec<f64>>) -> Self {
        Self { ids, probs }
    }

    /// Number of verify rows.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether there are no verify rows.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Validate that ids and probs have matching shapes and finite non-negative masses.
    pub fn validate(&self) -> Result<(), SpecError> {
        if self.ids.len() != self.probs.len() {
            return Err(SpecError::DimensionMismatch(format!(
                "SparseTargetP ids rows {} != probs rows {}",
                self.ids.len(),
                self.probs.len()
            )));
        }
        for (i, (ids, probs)) in self.ids.iter().zip(self.probs.iter()).enumerate() {
            if ids.len() != probs.len() {
                return Err(SpecError::DimensionMismatch(format!(
                    "SparseTargetP row {i}: ids {} != probs {}",
                    ids.len(),
                    probs.len()
                )));
            }
            if probs.iter().any(|p| !p.is_finite() || *p < 0.0) {
                return Err(SpecError::InvalidDistribution(format!(
                    "SparseTargetP row {i} contains invalid probability"
                )));
            }
        }
        Ok(())
    }
}

/// Sparse target probabilities evaluated only on each row's proposal support.
///
/// For block verification row `j` (`0..k`) holds `p_j(v)` for
/// `v in supp(q_j) ∪ {draft_tokens[j]}` (additional tokens are allowed and
/// ignored). Values are full-vocabulary target probabilities with
/// `sum_v p_j(v) = 1`; the stored partial support therefore does not need to
/// sum to one. Duplicate ids are merged by summing.
///
/// For tree verification rows are indexed by tree node id and hold the target
/// probabilities `p_node(v)` on `supp(q_node)` (plus any child tokens needed
/// by the sequential residual walk).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SupportTargetP {
    /// Token ids whose target probability is provided per row.
    pub ids: Vec<Vec<u32>>,
    /// Target probabilities matching [`SupportTargetP::ids`].
    pub probs: Vec<Vec<f64>>,
}

impl SupportTargetP {
    /// Construct support target rows from per-row ids and probabilities.
    pub fn new(ids: Vec<Vec<u32>>, probs: Vec<Vec<f64>>) -> Self {
        Self { ids, probs }
    }

    /// Number of rows.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Validate that ids and probs have matching shapes and finite
    /// non-negative probabilities. Partial support rows need not sum to one.
    pub fn validate(&self) -> Result<(), SpecError> {
        if self.ids.len() != self.probs.len() {
            return Err(SpecError::DimensionMismatch(format!(
                "SupportTargetP ids rows {} != probs rows {}",
                self.ids.len(),
                self.probs.len()
            )));
        }
        for (i, (ids, probs)) in self.ids.iter().zip(self.probs.iter()).enumerate() {
            if ids.len() != probs.len() {
                return Err(SpecError::DimensionMismatch(format!(
                    "SupportTargetP row {i}: ids {} != probs {}",
                    ids.len(),
                    probs.len()
                )));
            }
            if probs.iter().any(|p| !p.is_finite() || *p < 0.0) {
                return Err(SpecError::InvalidDistribution(format!(
                    "SupportTargetP row {i} contains invalid probability"
                )));
            }
        }
        Ok(())
    }
}

/// Outcome of verifying one drafted block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockVerifyOutcome {
    /// Number of leading draft tokens accepted.
    pub accepted: usize,
    /// Replacement token at the rejected position, or the bonus token after all drafts.
    pub bonus_token: u32,
}

/// Exact block-verification decision without sampling the final token.
///
/// Produced by [`verify_block_exact_from_support`]. The caller samples one
/// token from row `sample_row`: directly from the target distribution `p_k`
/// when `is_bonus` is true, or from the residual distribution
/// `max(0, eta_at_row * p_j - q_j)` at row `sample_row = accepted` otherwise
/// (falling back to `p_j` itself when `residual_mass == 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockVerifyDecision {
    /// Number of leading draft tokens accepted (`0..=k`).
    pub accepted: usize,
    /// Target row used for the replacement/bonus draw (`accepted`, or `k` for
    /// a bonus draw).
    pub sample_row: usize,
    /// True when all `k` draft tokens were accepted (bonus draw from `p_k`).
    pub is_bonus: bool,
    /// Prefix likelihood ratio `eta_accepted` (or `1.0` for a bonus draw).
    pub eta_at_row: f64,
    /// Unnormalized residual mass `t_accepted` (or `1.0` for a bonus draw).
    pub residual_mass: f64,
}

/// Compute prefix likelihood ratios `eta[0..=k]` in fp64 for `k` drafted tokens.
///
/// `eta_0 = 1`, `eta_{i+1} = min(1, eta_i * p_i / q_i)`. Pass `q_draft = None`
/// for one-hot proposals (`q_i(x_i) = 1`).
pub fn compute_prefix_ratios(p_draft: &[f64], q_draft: Option<&[f64]>) -> Vec<f64> {
    let k = p_draft.len();
    if let Some(q) = q_draft {
        assert_eq!(
            q.len(),
            k,
            "compute_prefix_ratios: p_draft and q_draft length mismatch"
        );
    }
    let mut eta = vec![0.0; k + 1];
    eta[0] = 1.0;
    for i in 0..k {
        let pi = p_draft[i];
        let qi = q_draft.map_or(1.0, |q| q[i]);
        if !pi.is_finite() || pi <= 0.0 || !qi.is_finite() || qi <= 0.0 {
            eta[i + 1] = 0.0;
        } else {
            let nxt = eta[i] * (pi / qi);
            eta[i + 1] = if nxt.is_finite() && nxt > 0.0 {
                nxt.min(1.0)
            } else {
                0.0
            };
        }
    }
    eta
}

/// Compute `(res_row, t_mass, s_mass)` at one block position in fp64.
///
/// `res_row[v] = max(0, eta_j * p_row[v] - q_row[v])`,
/// `t_mass = sum_v res_row[v]`, `s_mass = sum_v max(0, q_row[v] - eta_j * p_row[v])`.
/// When `q_row` is `None`, `q` is the one-hot distribution at `draft_id`.
pub fn compute_residual(
    eta_j: f64,
    p_row: &[f64],
    q_row: Option<&[f64]>,
    draft_id: usize,
) -> (Vec<f64>, f64, f64) {
    let e = if eta_j.is_finite() && eta_j > 0.0 {
        eta_j.min(1.0)
    } else {
        0.0
    };
    let v_len = p_row.len();
    let mut res = vec![0.0; v_len];
    let mut t_mass = 0.0;
    let mut s_mass = 0.0;
    for v in 0..v_len {
        let p_raw = p_row[v];
        let pv = if p_raw.is_finite() && p_raw > 0.0 {
            p_raw
        } else {
            0.0
        };
        let qv = if let Some(q) = q_row {
            let q_raw = q.get(v).copied().unwrap_or(0.0);
            if q_raw.is_finite() && q_raw > 0.0 {
                q_raw
            } else {
                0.0
            }
        } else if v == draft_id {
            1.0
        } else {
            0.0
        };
        let diff = e * pv - qv;
        if diff > 0.0 {
            res[v] = diff;
            t_mass += diff;
        } else {
            s_mass += -diff;
        }
    }
    (res, t_mass, s_mass)
}

/// Conditional stop probability `gamma_j = min(1, t_mass / s_mass)`.
pub fn stop_cond_prob(t_mass: f64, s_mass: f64) -> f64 {
    if !t_mass.is_finite() || !s_mass.is_finite() || t_mass <= 0.0 || s_mass <= 0.0 {
        0.0
    } else {
        (t_mass / s_mass).min(1.0)
    }
}

/// Exact acceptance-length probabilities `P(M = j)` for `j = 0..=k`.
pub fn exact_accept_distribution(
    eta: &[f64],
    t_mass: &[f64],
    s_mass: &[f64],
) -> Vec<f64> {
    let k = t_mass.len();
    if k == 0 {
        return vec![1.0];
    }
    let mut probs = vec![0.0; k + 1];
    let alpha_k = eta
        .get(k)
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| v.min(1.0));
    probs[k] = alpha_k;
    let mut rem = 1.0 - alpha_k;
    for j in (1..k).rev() {
        let gj = stop_cond_prob(t_mass[j], s_mass[j]);
        probs[j] = rem * gj;
        rem *= 1.0 - gj;
    }
    probs[0] = rem;
    probs
}

/// Backward block acceptance decision given `k` uniform draws in `[0, 1)`.
///
/// `uniforms[j - 1]` tests prefix length `j` (`j = 1..=k`), matching the
/// vectorized backward rule in `block_verify.py`.
pub fn decide_accept_len(
    eta: &[f64],
    t_mass: &[f64],
    s_mass: &[f64],
    uniforms: &[f64],
) -> usize {
    let k = t_mass.len();
    if k == 0 {
        return 0;
    }
    let alpha_k = eta
        .get(k)
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| v.min(1.0));
    let u_k = uniforms.get(k - 1).copied().unwrap_or(1.0);
    if u_k < alpha_k {
        return k;
    }
    for j in (1..k).rev() {
        let gj = stop_cond_prob(t_mass[j], s_mass[j]);
        let u = uniforms.get(j - 1).copied().unwrap_or(1.0);
        if u < gj {
            return j;
        }
    }
    0
}

fn sample_categorical(probs: &[f64], uniform: f64) -> u32 {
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

/// Draw one token id from a sparse categorical distribution.
///
/// Returns `0` when either support slice is empty. If the probability sum is
/// non-positive or non-finite, falls back deterministically to the id with the
/// largest probability (ties broken by first occurrence in the support order).
pub fn sample_sparse_categorical(ids: &[u32], probs: &[f64], uniform: f64) -> u32 {
    let n = ids.len().min(probs.len());
    if n == 0 {
        return 0;
    }
    let sum: f64 = probs[..n].iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let mut best = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for i in 0..n {
            let p = probs[i];
            if p > best_val {
                best_val = p;
                best = i;
            }
        }
        return ids[best];
    }
    let mut cdf = 0.0;
    for i in 0..n {
        cdf += probs[i] / sum;
        if uniform < cdf {
            return ids[i];
        }
    }
    ids[n - 1]
}

#[derive(Debug, Clone, Default)]
struct NormalizedRow {
    /// Combined support ids, sorted ascending and deduplicated.
    ids: Vec<u32>,
    /// Probabilities matching `ids`; sums to ~1 when `mass == 1.0`.
    probs: Vec<f64>,
    /// `1.0` when the row had positive finite mass, `0.0` otherwise.
    mass: f64,
}

impl NormalizedRow {
    fn from_sparse(ids: &[u32], probs: &[f64]) -> Self {
        let n = ids.len().min(probs.len());
        if n == 0 {
            return Self::default();
        }
        let mut pairs: Vec<(u32, f64)> = ids[..n]
            .iter()
            .copied()
            .zip(probs[..n].iter().copied().map(|raw| {
                if raw.is_finite() && raw > 0.0 {
                    raw
                } else {
                    0.0
                }
            }))
            .collect();
        let total: f64 = pairs.iter().map(|(_, p)| *p).sum();
        pairs.sort_unstable_by_key(|(id, _)| *id);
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
        let valid = total.is_finite() && total > 0.0;
        let mass = if valid { 1.0 } else { 0.0 };
        let mut out_ids = Vec::with_capacity(merged.len());
        let mut out_probs = Vec::with_capacity(merged.len());
        for (id, p) in merged {
            out_ids.push(id);
            out_probs.push(if valid { p / total } else { 0.0 });
        }
        Self {
            ids: out_ids,
            probs: out_probs,
            mass,
        }
    }

    fn from_target_row(target_p: &SparseTargetP, idx: usize) -> Self {
        match (target_p.ids.get(idx), target_p.probs.get(idx)) {
            (Some(ids), Some(probs)) => Self::from_sparse(ids, probs),
            _ => Self::default(),
        }
    }

    fn prob(&self, token: u32) -> f64 {
        match self.ids.binary_search(&token) {
            Ok(i) => self.probs[i],
            Err(_) => 0.0,
        }
    }
}

#[derive(Debug, Clone)]
enum QRow {
    /// One-hot at the given token (`draft_tokens[j]` for `None`/empty rows).
    OneHot(u32),
    /// Normalized sparse row.
    Sparse(NormalizedRow),
}

impl QRow {
    fn from_draft(draft_q: Option<&SparseDraftQ>, row: usize, draft_token: u32) -> Self {
        let q = match draft_q {
            Some(q) => q,
            None => return Self::OneHot(draft_token),
        };
        let ids = match q.ids.get(row) {
            Some(ids) => ids,
            None => return Self::OneHot(draft_token),
        };
        if ids.is_empty() {
            return Self::OneHot(draft_token);
        }
        let probs = q.probs.get(row).map(Vec::as_slice).unwrap_or(&[]);
        Self::Sparse(NormalizedRow::from_sparse(ids, probs))
    }

    fn prob(&self, token: u32) -> f64 {
        match self {
            Self::OneHot(tok) => {
                if *tok == token {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Sparse(row) => row.prob(token),
        }
    }

    fn mass(&self) -> f64 {
        match self {
            Self::OneHot(_) => 1.0,
            Self::Sparse(row) => row.mass,
        }
    }
}

fn normalize_p_rows(target_p: &SparseTargetP, k: usize) -> Vec<NormalizedRow> {
    (0..=k)
        .map(|i| NormalizedRow::from_target_row(target_p, i))
        .collect()
}

fn normalize_q_rows(
    draft_tokens: &[u32],
    draft_q: Option<&SparseDraftQ>,
    k: usize,
) -> Vec<QRow> {
    (0..k)
        .map(|j| QRow::from_draft(draft_q, j, draft_tokens[j]))
        .collect()
}

struct SparseResidual {
    ids: Vec<u32>,
    probs: Vec<f64>,
    t_mass: f64,
    s_mass: f64,
}

fn sparse_residual_row(eta_j: f64, p_row: &NormalizedRow, q_row: &QRow) -> SparseResidual {
    let e = if eta_j.is_finite() && eta_j > 0.0 {
        eta_j.min(1.0)
    } else {
        0.0
    };
    let mut ids = Vec::new();
    let mut probs = Vec::new();
    let mut t_mass = 0.0;
    for (idx, &v) in p_row.ids.iter().enumerate() {
        let pv = p_row.probs[idx];
        let qv = q_row.prob(v);
        let diff = e * pv - qv;
        if diff > 0.0 {
            ids.push(v);
            probs.push(diff);
            t_mass += diff;
        }
    }
    let q_mass = q_row.mass();
    let s_mass = if p_row.mass == 0.0 {
        q_mass.max(0.0)
    } else if q_mass == 0.0 {
        (t_mass - e * p_row.mass).max(0.0)
    } else {
        // sum_v (eta_j p_j(v) - q_j(v)) = eta_j - 1 = t_mass - s_mass for
        // normalized p and q rows, so s_mass follows without visiting q \ p.
        (t_mass + (q_mass - e * p_row.mass)).max(0.0)
    };
    SparseResidual {
        ids,
        probs,
        t_mass,
        s_mass,
    }
}

/// Verify one drafted block using exact Sun et al. block-level verification.
///
/// `draft_tokens` has length `k`. `target_probs` must contain `k + 1` rows
/// `p_0..p_k` (the last row is the bonus distribution after all drafts).
/// `draft_q` is either `None` for one-hot proposals or `k` rows `q_0..q_{k-1}`.
/// `uniforms` holds the `k` backward-decision draws in `[0, 1)` and
/// `bonus_uniform` drives the single replacement/bonus categorical draw.
pub fn verify_block_exact(
    draft_tokens: &[u32],
    target_probs: &[&[f64]],
    draft_q: Option<&[&[f64]]>,
    uniforms: &[f64],
    bonus_uniform: f64,
) -> BlockVerifyOutcome {
    let k = draft_tokens.len();
    if k == 0 {
        let bonus_row = target_probs.first().copied().unwrap_or(&[]);
        return BlockVerifyOutcome {
            accepted: 0,
            bonus_token: sample_categorical(bonus_row, bonus_uniform),
        };
    }

    let p_at: Vec<f64> = (0..k)
        .map(|i| {
            target_probs
                .get(i)
                .and_then(|row| row.get(draft_tokens[i] as usize))
                .copied()
                .unwrap_or(0.0)
        })
        .collect();
    let q_at: Option<Vec<f64>> = draft_q.map(|rows| {
        (0..k)
            .map(|i| {
                rows.get(i)
                    .and_then(|row| row.get(draft_tokens[i] as usize))
                    .copied()
                    .unwrap_or(0.0)
            })
            .collect()
    });
    let eta = compute_prefix_ratios(&p_at, q_at.as_deref());

    let mut res_rows: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut t_mass = Vec::with_capacity(k);
    let mut s_mass = Vec::with_capacity(k);
    for j in 0..k {
        let p_row = target_probs.get(j).copied().unwrap_or(&[]);
        let q_row = draft_q.and_then(|rows| rows.get(j).copied());
        let (res, t, s) = compute_residual(eta[j], p_row, q_row, draft_tokens[j] as usize);
        res_rows.push(res);
        t_mass.push(t);
        s_mass.push(s);
    }

    let accepted = decide_accept_len(&eta, &t_mass, &s_mass, uniforms);
    if accepted >= k {
        let bonus_row = target_probs
            .get(k)
            .copied()
            .or_else(|| target_probs.last().copied())
            .unwrap_or(&[]);
        BlockVerifyOutcome {
            accepted: k,
            bonus_token: sample_categorical(bonus_row, bonus_uniform),
        }
    } else {
        let row = if t_mass[accepted] > 0.0 {
            res_rows[accepted].as_slice()
        } else {
            target_probs.get(accepted).copied().unwrap_or(&[])
        };
        BlockVerifyOutcome {
            accepted,
            bonus_token: sample_categorical(row, bonus_uniform),
        }
    }
}

/// Exact sparse counterpart of [`verify_block_exact`] with zero dense
/// vocabulary allocations.
///
/// `target_p` holds the sparse supports of rows `p_0..=p_k` (`k + 1` rows;
/// row `k` is the bonus distribution). `draft_q` is either `None` (all rows
/// one-hot at the drafted token), or sparse rows `q_0..=q_{k-1}` where an
/// empty row (`ids[j]` empty) means one-hot at `draft_tokens[j]` and an
/// explicit row `([draft_tokens[j]], [1.0])` is handled identically.
///
/// Mathematically this produces the same outcome as [`verify_block_exact`],
/// but only iterates over the sparse target support at each position.
pub fn verify_block_exact_sparse(
    draft_tokens: &[u32],
    target_p: &SparseTargetP,
    draft_q: Option<&SparseDraftQ>,
    uniforms: &[f64],
    bonus_uniform: f64,
) -> BlockVerifyOutcome {
    let k = draft_tokens.len();
    if k == 0 {
        let bonus_row = NormalizedRow::from_target_row(target_p, 0);
        return BlockVerifyOutcome {
            accepted: 0,
            bonus_token: sample_sparse_categorical(
                &bonus_row.ids,
                &bonus_row.probs,
                bonus_uniform,
            ),
        };
    }

    let p_rows = normalize_p_rows(target_p, k);
    let q_rows = normalize_q_rows(draft_tokens, draft_q, k);

    let p_at: Vec<f64> = (0..k)
        .map(|i| p_rows[i].prob(draft_tokens[i]))
        .collect();
    let q_at: Vec<f64> = (0..k)
        .map(|i| q_rows[i].prob(draft_tokens[i]))
        .collect();
    let eta = compute_prefix_ratios(
        &p_at,
        if draft_q.is_some() {
            Some(q_at.as_slice())
        } else {
            None
        },
    );

    let mut residuals = Vec::with_capacity(k);
    let mut t_mass = Vec::with_capacity(k);
    let mut s_mass = Vec::with_capacity(k);
    for j in 0..k {
        let residual = sparse_residual_row(eta[j], &p_rows[j], &q_rows[j]);
        t_mass.push(residual.t_mass);
        s_mass.push(residual.s_mass);
        residuals.push(residual);
    }

    let accepted = decide_accept_len(&eta, &t_mass, &s_mass, uniforms);
    if accepted >= k {
        let n_rows = target_p.ids.len();
        let bonus_row = if n_rows > k {
            Some(&p_rows[k])
        } else if n_rows > 0 {
            p_rows.get(n_rows - 1)
        } else {
            None
        };
        let bonus_token = match bonus_row {
            Some(row) => sample_sparse_categorical(&row.ids, &row.probs, bonus_uniform),
            None => 0,
        };
        BlockVerifyOutcome {
            accepted: k,
            bonus_token,
        }
    } else {
        let residual = &residuals[accepted];
        let bonus_token = if residual.t_mass > 0.0 {
            sample_sparse_categorical(&residual.ids, &residual.probs, bonus_uniform)
        } else {
            let row = &p_rows[accepted];
            sample_sparse_categorical(&row.ids, &row.probs, bonus_uniform)
        };
        BlockVerifyOutcome {
            accepted,
            bonus_token,
        }
    }
}

/// Clean, merge duplicate ids, and sort one partial support row without
/// renormalizing it (the row's probabilities are full-vocabulary values).
fn support_row_pairs(ids: &[u32], probs: &[f64]) -> Vec<(u32, f64)> {
    let n = ids.len().min(probs.len());
    if n == 0 {
        return Vec::new();
    }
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
        .filter(|&(_, p)| p > 0.0)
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

fn support_pairs_lookup(pairs: &[(u32, f64)], token: u32) -> f64 {
    match pairs.binary_search_by_key(&token, |&(id, _)| id) {
        Ok(i) => pairs[i].1,
        Err(_) => 0.0,
    }
}

/// Return the normalized sparse support of draft row `row` as `(ids, probs)`.
///
/// `None`, missing rows, and empty rows denote the one-hot proposal at
/// `draft_token`. Non-empty rows are cleaned, duplicate ids merged, sorted by
/// token id, and normalized over their support exactly like
/// [`verify_block_exact_sparse`]. Invalid all-zero rows keep their ids with
/// zero probabilities.
pub fn normalized_draft_q_row(
    draft_q: Option<&SparseDraftQ>,
    row: usize,
    draft_token: u32,
) -> (Vec<u32>, Vec<f64>) {
    match QRow::from_draft(draft_q, row, draft_token) {
        QRow::OneHot(tok) => (vec![tok], vec![1.0]),
        QRow::Sparse(row) => (row.ids, row.probs),
    }
}

/// Exact support-only block verification decision in FP64.
///
/// This is the support-only counterpart of [`verify_block_exact`] and
/// [`verify_block_exact_sparse`]: it uses the exact Sun et al. (ICML 2024)
/// coupled backward acceptance rule but only needs each target row `p_j(v)`
/// on `supp(q_j) ∪ {draft_tokens[j]}` (provided by [`SupportTargetP`]).
///
/// Since `sum_v p_j(v) = 1` and `sum_v q_j(v) = 1`, and `q_j(v) = 0` outside
/// `supp(q_j)`:
///
/// * `eta_0 = 1`, `eta_{j+1} = eta_j * p_j(x_j) / q_j(x_j)` (same zero/tiny
///   guards as [`compute_prefix_ratios`]),
/// * `C_j = sum_{v in supp(q_j)} min(eta_j p_j(v), q_j(v))`,
/// * `t_j = max(0, eta_j - C_j)`,
/// * `s_j = max(0, 1 - C_j)` (equivalently `max(0, sum_{supp(q_j)} q_j(v) - C_j)`
///   for degenerate all-zero draft rows).
///
/// `uniforms` holds the `k` backward-decision draws; sampling the replacement
/// or bonus token is left to the caller (see [`BlockVerifyDecision`]).
pub fn verify_block_exact_from_support(
    draft_tokens: &[u32],
    draft_q: Option<&SparseDraftQ>,
    target_support: &SupportTargetP,
    uniforms: &[f64],
) -> BlockVerifyDecision {
    let k = draft_tokens.len();
    if k == 0 {
        return BlockVerifyDecision {
            accepted: 0,
            sample_row: 0,
            is_bonus: true,
            eta_at_row: 1.0,
            residual_mass: 1.0,
        };
    }

    let q_rows = normalize_q_rows(draft_tokens, draft_q, k);
    let p_rows: Vec<Vec<(u32, f64)>> = (0..k)
        .map(|j| match (target_support.ids.get(j), target_support.probs.get(j)) {
            (Some(ids), Some(probs)) => support_row_pairs(ids, probs),
            _ => Vec::new(),
        })
        .collect();
    let p_at: Vec<f64> = (0..k)
        .map(|i| support_pairs_lookup(&p_rows[i], draft_tokens[i]))
        .collect();
    let q_at: Vec<f64> = (0..k)
        .map(|i| q_rows[i].prob(draft_tokens[i]))
        .collect();
    let eta = compute_prefix_ratios(
        &p_at,
        if draft_q.is_some() {
            Some(q_at.as_slice())
        } else {
            None
        },
    );

    let mut t_mass = Vec::with_capacity(k);
    let mut s_mass = Vec::with_capacity(k);
    for j in 0..k {
        let e = if eta[j].is_finite() && eta[j] > 0.0 {
            eta[j].min(1.0)
        } else {
            0.0
        };
        let (c, q_total) = match &q_rows[j] {
            QRow::OneHot(tok) => {
                let ep = e * support_pairs_lookup(&p_rows[j], *tok);
                (ep.min(1.0), 1.0)
            }
            QRow::Sparse(row) => {
                let mut c = 0.0;
                let mut q_total = 0.0;
                for (idx, &v) in row.ids.iter().enumerate() {
                    let qv = row.probs[idx];
                    q_total += qv;
                    if qv > 0.0 {
                        let ep = e * support_pairs_lookup(&p_rows[j], v);
                        c += ep.min(qv);
                    }
                }
                (c, q_total)
            }
        };
        // Exact identities for normalized p and q:
        //   t_j = eta_j - sum_{supp(q_j)} min(eta_j p_j, q_j)
        //   s_j = 1 - C_j
        // Using q_total keeps degenerate all-zero draft rows exact too.
        let t = (e - c).max(0.0);
        let s = (q_total - c).max(0.0);
        t_mass.push(t);
        s_mass.push(s);
    }

    let accepted = decide_accept_len(&eta, &t_mass, &s_mass, uniforms).min(k);
    if accepted >= k {
        BlockVerifyDecision {
            accepted: k,
            sample_row: k,
            is_bonus: true,
            eta_at_row: 1.0,
            residual_mass: 1.0,
        }
    } else {
        BlockVerifyDecision {
            accepted,
            sample_row: accepted,
            is_bonus: false,
            eta_at_row: eta[accepted],
            residual_mass: t_mass[accepted],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn make_dist(vocab: usize, seed: u64, zero_slot: Option<usize>) -> Vec<f64> {
        let mut x = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0xBF58_476D_1CE4_E5B9);
        let mut weights = Vec::with_capacity(vocab);
        for v in 0..vocab {
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            if zero_slot == Some(v) {
                weights.push(0.0);
            } else {
                let u = (x & 0xFFFF) as f64 / 65536.0;
                weights.push(0.05 + u * u * 3.0);
            }
        }
        let s: f64 = weights.iter().sum();
        weights.into_iter().map(|w| w / s).collect()
    }

    fn for_each_u32_tuple(vocab: usize, len: usize, mut f: impl FnMut(&[u32])) {
        fn rec(
            vocab: usize,
            len: usize,
            cur: &mut Vec<u32>,
            f: &mut impl FnMut(&[u32]),
        ) {
            if cur.len() == len {
                f(cur);
                return;
            }
            for v in 0..vocab as u32 {
                cur.push(v);
                rec(vocab, len, cur, f);
                cur.pop();
            }
        }
        rec(vocab, len, &mut Vec::with_capacity(len), &mut f);
    }

    fn exact_enumerate<PF, QF>(
        vocab: usize,
        k: usize,
        p_fn: PF,
        q_fn: QF,
        one_hot: bool,
    ) -> (f64, f64, f64)
    where
        PF: Fn(&[u32]) -> Vec<f64>,
        QF: Fn(&[u32]) -> Vec<f64>,
    {
        let mut p_target: BTreeMap<Vec<u32>, f64> = BTreeMap::new();
        for_each_u32_tuple(vocab, k + 1, |traj| {
            let mut prob = 1.0;
            for i in 0..=k {
                prob *= p_fn(&traj[..i])[traj[i] as usize];
            }
            p_target.insert(traj.to_vec(), prob);
        });
        let mut p_block: BTreeMap<Vec<u32>, f64> =
            p_target.keys().map(|key| (key.clone(), 0.0)).collect();
        let mut e_block = 0.0;
        let mut e_token = 0.0;

        for_each_u32_tuple(vocab, k, |drafts| {
            let p_rows: Vec<Vec<f64>> = (0..=k).map(|i| p_fn(&drafts[..i])).collect();
            let q_rows: Vec<Vec<f64>> = (0..k).map(|i| q_fn(&drafts[..i])).collect();
            let mut q_joint = 1.0;
            for i in 0..k {
                q_joint *= q_rows[i][drafts[i] as usize];
            }
            if q_joint <= 0.0 {
                return;
            }

            let mut tok_alive = 1.0;
            for i in 0..k {
                let pi = p_rows[i][drafts[i] as usize];
                let qi = if one_hot {
                    1.0
                } else {
                    q_rows[i][drafts[i] as usize]
                };
                tok_alive *= if qi > 0.0 { (pi / qi).min(1.0) } else { 0.0 };
                e_token += q_joint * tok_alive;
            }

            let p_draft: Vec<f64> = (0..k).map(|i| p_rows[i][drafts[i] as usize]).collect();
            let q_draft: Option<Vec<f64>> = if one_hot {
                None
            } else {
                Some((0..k).map(|i| q_rows[i][drafts[i] as usize]).collect())
            };
            let eta = compute_prefix_ratios(&p_draft, q_draft.as_deref());
            let mut res_rows = Vec::with_capacity(k);
            let mut t_mass = Vec::with_capacity(k);
            let mut s_mass = Vec::with_capacity(k);
            for j in 0..k {
                let q_row = if one_hot {
                    None
                } else {
                    Some(q_rows[j].as_slice())
                };
                let (res, t, s) = compute_residual(
                    eta[j],
                    &p_rows[j],
                    q_row,
                    drafts[j] as usize,
                );
                res_rows.push(res);
                t_mass.push(t);
                s_mass.push(s);
            }
            let acc_probs = exact_accept_distribution(&eta, &t_mass, &s_mass);
            for j in 0..=k {
                e_block += q_joint * j as f64 * acc_probs[j];
            }

            // Exercise the actual verifier over every non-zero uniform decision cell
            // and every non-zero replacement/bonus categorical interval.
            let target_refs: Vec<&[f64]> = p_rows.iter().map(|row| row.as_slice()).collect();
            let q_refs: Vec<&[f64]> = q_rows.iter().map(|row| row.as_slice()).collect();
            let draft_q_arg = if one_hot {
                None
            } else {
                Some(q_refs.as_slice())
            };
            let mut thresholds = vec![0.0; k];
            for j in 1..=k {
                thresholds[j - 1] = if j == k {
                    eta[k].clamp(0.0, 1.0)
                } else {
                    stop_cond_prob(t_mass[j], s_mass[j])
                };
            }
            for pattern in 0..(1usize << k) {
                let mut uniforms = vec![0.0; k];
                let mut pattern_prob = 1.0;
                let mut expected_m = 0usize;
                let mut possible = true;
                for j in 1..=k {
                    let hit = (pattern >> (j - 1)) & 1 == 1;
                    let th = thresholds[j - 1];
                    if hit {
                        if th <= 0.0 {
                            possible = false;
                            break;
                        }
                        uniforms[j - 1] = th * 0.5;
                        pattern_prob *= th;
                        expected_m = j;
                    } else {
                        if th >= 1.0 {
                            possible = false;
                            break;
                        }
                        uniforms[j - 1] = (th + 1.0) * 0.5;
                        pattern_prob *= 1.0 - th;
                    }
                }
                if !possible || pattern_prob <= 0.0 {
                    continue;
                }
                let (dist_row, dist_owned): (&[f64], Option<Vec<f64>>) = if expected_m == k {
                    (p_rows[k].as_slice(), None)
                } else if t_mass[expected_m] > 0.0 {
                    (
                        &[],
                        Some(
                            res_rows[expected_m]
                                .iter()
                                .map(|v| v / t_mass[expected_m])
                                .collect(),
                        ),
                    )
                } else {
                    (p_rows[expected_m].as_slice(), None)
                };
                let dist: &[f64] = if expected_m == k {
                    dist_row
                } else if let Some(ref owned) = dist_owned {
                    owned.as_slice()
                } else {
                    dist_row
                };
                let sum: f64 = dist.iter().sum();
                let (mut prev, tokens_to_try): (f64, Vec<(usize, f64)>) = if sum > 0.0
                    && sum.is_finite()
                {
                    let mut acc = 0.0;
                    let mut list = Vec::new();
                    for (tok, &p) in dist.iter().enumerate() {
                        let pr = p / sum;
                        if pr > 0.0 {
                            list.push((tok, pr));
                        }
                        acc += pr;
                    }
                    let _ = acc;
                    (0.0, list)
                } else {
                    let mut best = 0usize;
                    let mut best_val = f64::NEG_INFINITY;
                    for (tok, &p) in dist.iter().enumerate() {
                        if p > best_val {
                            best_val = p;
                            best = tok;
                        }
                    }
                    (0.0, vec![(best, 1.0)])
                };
                for (tok, pr) in tokens_to_try {
                    let bonus_uniform = prev + pr * 0.5;
                    prev += pr;
                    let outcome = verify_block_exact(
                        drafts,
                        &target_refs,
                        draft_q_arg,
                        &uniforms,
                        bonus_uniform,
                    );
                    assert_eq!(
                        outcome.accepted, expected_m,
                        "decision mismatch for drafts={drafts:?} pattern={pattern}"
                    );
                    assert_eq!(outcome.bonus_token as usize, tok);
                    let base = q_joint * pattern_prob * pr;
                    if expected_m == k {
                        let mut full = drafts.to_vec();
                        full.push(tok as u32);
                        *p_block.get_mut(&full).unwrap() += base;
                    } else {
                        let mut prefix = drafts[..expected_m].to_vec();
                        prefix.push(tok as u32);
                        let rem_len = k - expected_m;
                        for_each_u32_tuple(vocab, rem_len, |suffix| {
                            let mut full = prefix.clone();
                            full.extend_from_slice(suffix);
                            let mut tail_p = 1.0;
                            for step in 0..rem_len {
                                let idx = expected_m + 1 + step;
                                tail_p *= p_fn(&full[..idx])[full[idx] as usize];
                            }
                            *p_block.get_mut(&full).unwrap() += base * tail_p;
                        });
                    }
                }
            }
        });

        let max_err = p_target
            .iter()
            .map(|(traj, target)| (p_block[traj] - target).abs())
            .fold(0.0_f64, f64::max);
        (max_err, e_block, e_token)
    }

    #[test]
    fn exact_distribution_general_stochastic() {
        let p_fn = |prefix: &[u32]| -> Vec<f64> {
            let mut h = 17u64;
            for &tok in prefix {
                h = h.wrapping_mul(31).wrapping_add(tok as u64 + 3);
            }
            make_dist(4, h, None)
        };
        let q_fn = |prefix: &[u32]| -> Vec<f64> {
            let mut h = 97u64;
            for &tok in prefix {
                h = h.wrapping_mul(37).wrapping_add(tok as u64 + 5);
            }
            make_dist(4, h, None)
        };
        let (max_err, e_block, e_token) = exact_enumerate(4, 3, p_fn, q_fn, false);
        assert!(max_err < 1e-12, "max_err={max_err}");
        assert!(e_block > e_token);
    }

    #[test]
    fn exact_distribution_with_zero_support_entries() {
        let p_fn = |prefix: &[u32]| -> Vec<f64> {
            let mut h = 101u64;
            for (i, &t) in prefix.iter().enumerate() {
                h = h.wrapping_add((i as u64 + 1) * (t as u64 + 2));
            }
            make_dist(4, h, Some((h % 4) as usize))
        };
        let q_fn = |prefix: &[u32]| -> Vec<f64> {
            let mut h = 211u64;
            for (i, &t) in prefix.iter().enumerate() {
                h = h.wrapping_add((i as u64 + 1) * (t as u64 + 5));
            }
            make_dist(4, h, Some(((h + 1) % 4) as usize))
        };
        let (max_err, e_block, e_token) = exact_enumerate(4, 3, p_fn, q_fn, false);
        assert!(max_err < 1e-12, "max_err={max_err}");
        assert!(e_block + 1e-12 >= e_token);
    }

    #[test]
    fn exact_distribution_one_hot_copy_proposals() {
        let p_fn = |prefix: &[u32]| -> Vec<f64> {
            let mut h = 53u64;
            for (i, &t) in prefix.iter().enumerate() {
                h = h.wrapping_add((i as u64 + 2) * (t as u64 + 1));
            }
            make_dist(4, h, None)
        };
        let q_fn = |prefix: &[u32]| -> Vec<f64> {
            let sum: u64 = prefix.iter().map(|&t| t as u64).sum();
            let choice = ((prefix.len() as u64 + sum) % 4) as usize;
            let mut out = vec![0.0; 4];
            out[choice] = 1.0;
            out
        };
        let (max_err, e_block, e_token) = exact_enumerate(4, 3, p_fn, q_fn, true);
        assert!(max_err < 1e-12, "max_err={max_err}");
        assert!((e_block - e_token).abs() < 1e-12);
    }

    #[test]
    fn sparse_s_mass_identity() {
        let p_full = [0.6, 0.4, 0.0, 0.0, 0.0];
        let q_full = [0.2, 0.1, 0.3, 0.25, 0.15];
        for eta_j in [1.0, 0.85, 0.35, 0.0] {
            let (_, t_full, s_full) = compute_residual(eta_j, &p_full, Some(&q_full), 0);
            let t_sup: f64 = [0usize, 1]
                .iter()
                .map(|&v| (eta_j * p_full[v] - q_full[v]).max(0.0))
                .sum();
            let s_from_identity = (t_sup + q_full.iter().sum::<f64>() - eta_j).max(0.0);
            assert!((t_sup - t_full).abs() < 1e-14);
            assert!((s_from_identity - s_full).abs() < 1e-14);
        }
    }

    #[test]
    fn decide_accept_len_reference_cases() {
        let eta = compute_prefix_ratios(&[0.3], Some(&[0.6]));
        let (_, tm, sm) = compute_residual(1.0, &[0.3, 0.7], Some(&[0.6, 0.4]), 0);
        assert_eq!(decide_accept_len(&eta, &[tm], &[sm], &[0.49]), 1);
        assert_eq!(decide_accept_len(&eta, &[tm], &[sm], &[0.51]), 0);

        let eta = [1.0, 0.8, 0.6, 0.5];
        let t_mass = [0.2, 0.3, 0.2];
        let s_mass = [0.2, 0.5, 0.6];
        assert_eq!(
            decide_accept_len(&eta, &t_mass, &s_mass, &[0.1, 0.1, 0.4]),
            3
        );
        assert_eq!(
            decide_accept_len(&eta, &t_mass, &s_mass, &[0.1, 0.2, 0.6]),
            2
        );
        assert_eq!(
            decide_accept_len(&eta, &t_mass, &s_mass, &[0.5, 0.5, 0.6]),
            1
        );
        assert_eq!(
            decide_accept_len(&eta, &t_mass, &s_mass, &[0.7, 0.5, 0.6]),
            0
        );
    }

    #[test]
    fn zero_draft_edge_case() {
        assert_eq!(compute_prefix_ratios(&[], None), vec![1.0]);
        assert_eq!(exact_accept_distribution(&[1.0], &[], &[]), vec![1.0]);
        assert_eq!(decide_accept_len(&[1.0], &[], &[], &[]), 0);
        assert!(stop_cond_prob(0.0, 0.0).is_finite());
        assert_eq!(stop_cond_prob(0.0, 0.0), 0.0);
        let target = [0.25, 0.75];
        let outcome = verify_block_exact(&[], &[&target], None, &[], 0.5);
        assert_eq!(outcome.accepted, 0);
        assert_eq!(outcome.bonus_token, 1);
    }

    #[test]
    fn sparse_draft_q_validation() {
        let q = SparseDraftQ::new(vec![vec![1, 2]], vec![vec![0.4, 0.6]]);
        assert!(q.validate().is_ok());
        assert_eq!(q.len(), 1);
        assert!(!q.is_empty());
        let bad = SparseDraftQ::new(vec![vec![1, 2]], vec![vec![0.4]]);
        assert!(bad.validate().is_err());
    }

    enum QBuild {
        EmptyOneHot { proposed: u32 },
        ExplicitOneHot { proposed: u32 },
        OneHotAt(u32),
        Sparse(Vec<u32>, Vec<f64>),
    }

    fn dense_from_sparse(ids: &[u32], probs: &[f64], vocab: usize) -> Vec<f64> {
        let mut row = vec![0.0; vocab];
        let n = ids.len().min(probs.len());
        let cleaned: Vec<(usize, f64)> = ids[..n]
            .iter()
            .zip(probs[..n].iter())
            .map(|(&id, &raw)| {
                (
                    id as usize,
                    if raw.is_finite() && raw > 0.0 {
                        raw
                    } else {
                        0.0
                    },
                )
            })
            .collect();
        let total: f64 = cleaned.iter().map(|(_, p)| *p).sum();
        if total.is_finite() && total > 0.0 {
            for (id, p) in cleaned {
                if id < vocab {
                    row[id] += p / total;
                }
            }
        }
        row
    }

    fn dense_one_hot(token: u32, vocab: usize) -> Vec<f64> {
        let mut row = vec![0.0; vocab];
        row[token as usize] = 1.0;
        row
    }

    /// Exhaustively enumerate all draft trajectories, all non-zero acceptance
    /// decision patterns, and all non-zero replacement/bonus token intervals,
    /// asserting dense/sparse equivalence and reconstructing the target
    /// trajectory distribution.
    fn compare_sparse_dense_exhaustive<PF, QF>(
        vocab: usize,
        k: usize,
        p_sparse_fn: PF,
        q_builder: QF,
        q_none: bool,
    ) -> (f64, f64)
    where
        PF: Fn(&[u32]) -> (Vec<u32>, Vec<f64>),
        QF: Fn(&[u32], usize) -> QBuild,
    {
        let mut p_target: BTreeMap<Vec<u32>, f64> = BTreeMap::new();
        for_each_u32_tuple(vocab, k + 1, |traj| {
            let mut prob = 1.0;
            for i in 0..=k {
                let (ids, weights) = p_sparse_fn(&traj[..i]);
                let row = dense_from_sparse(&ids, &weights, vocab);
                prob *= row[traj[i] as usize];
            }
            p_target.insert(traj.to_vec(), prob);
        });
        let mut p_block: BTreeMap<Vec<u32>, f64> =
            p_target.keys().map(|key| (key.clone(), 0.0)).collect();
        let mut max_err = 0.0_f64;

        for_each_u32_tuple(vocab, k, |drafts| {
            let p_sparse_rows: Vec<(Vec<u32>, Vec<f64>)> =
                (0..=k).map(|i| p_sparse_fn(&drafts[..i])).collect();
            let p_dense_rows: Vec<Vec<f64>> = p_sparse_rows
                .iter()
                .map(|(ids, weights)| dense_from_sparse(ids, weights, vocab))
                .collect();
            let target_sparse = SparseTargetP::new(
                p_sparse_rows.iter().map(|(ids, _)| ids.clone()).collect(),
                p_sparse_rows
                    .iter()
                    .map(|(_, weights)| weights.clone())
                    .collect(),
            );
            assert!(target_sparse.validate().is_ok());
            let target_refs: Vec<&[f64]> =
                p_dense_rows.iter().map(|row| row.as_slice()).collect();

            let mut q_sparse_ids: Vec<Vec<u32>> = Vec::with_capacity(k);
            let mut q_sparse_probs: Vec<Vec<f64>> = Vec::with_capacity(k);
            let mut q_dense_rows: Vec<Vec<f64>> = Vec::with_capacity(k);
            let mut q_joint = 1.0;
            if q_none {
                for j in 0..k {
                    match q_builder(drafts, j) {
                        QBuild::OneHotAt(tok) => {
                            q_dense_rows.push(dense_one_hot(tok, vocab));
                            q_joint *= if drafts[j] == tok { 1.0 } else { 0.0 };
                        }
                        _ => {
                            q_dense_rows.push(dense_one_hot(drafts[j], vocab));
                        }
                    }
                }
            } else {
                for j in 0..k {
                    match q_builder(drafts, j) {
                        QBuild::EmptyOneHot { proposed } => {
                            q_sparse_ids.push(Vec::new());
                            q_sparse_probs.push(Vec::new());
                            q_dense_rows.push(dense_one_hot(drafts[j], vocab));
                            q_joint *= if drafts[j] == proposed { 1.0 } else { 0.0 };
                        }
                        QBuild::ExplicitOneHot { proposed } => {
                            q_sparse_ids.push(vec![drafts[j]]);
                            q_sparse_probs.push(vec![1.0]);
                            q_dense_rows.push(dense_one_hot(drafts[j], vocab));
                            q_joint *= if drafts[j] == proposed { 1.0 } else { 0.0 };
                        }
                        QBuild::OneHotAt(tok) => {
                            q_sparse_ids.push(vec![tok]);
                            q_sparse_probs.push(vec![1.0]);
                            q_dense_rows.push(dense_one_hot(tok, vocab));
                            q_joint *= if drafts[j] == tok { 1.0 } else { 0.0 };
                        }
                        QBuild::Sparse(ids, weights) => {
                            let row = dense_from_sparse(&ids, &weights, vocab);
                            q_joint *= row[drafts[j] as usize];
                            q_dense_rows.push(row);
                            q_sparse_ids.push(ids);
                            q_sparse_probs.push(weights);
                        }
                    }
                }
            }
            let sparse_q = if q_none {
                None
            } else {
                let sq = SparseDraftQ::new(q_sparse_ids, q_sparse_probs);
                assert!(sq.validate().is_ok());
                Some(sq)
            };
            let draft_q_refs: Vec<&[f64]> =
                q_dense_rows.iter().map(|row| row.as_slice()).collect();
            let dense_draft_q_arg: Option<&[&[f64]]> = if q_none {
                None
            } else {
                Some(draft_q_refs.as_slice())
            };

            let p_draft: Vec<f64> = (0..k)
                .map(|i| p_dense_rows[i][drafts[i] as usize])
                .collect();
            let q_draft: Option<Vec<f64>> = if q_none {
                None
            } else {
                Some(
                    (0..k)
                        .map(|i| q_dense_rows[i][drafts[i] as usize])
                        .collect(),
                )
            };
            let eta = compute_prefix_ratios(&p_draft, q_draft.as_deref());

            let p_norm_rows: Vec<NormalizedRow> = p_sparse_rows
                .iter()
                .map(|(ids, weights)| NormalizedRow::from_sparse(ids, weights))
                .collect();
            let q_norm_rows = normalize_q_rows(drafts, sparse_q.as_ref(), k);
            let p_at_sparse: Vec<f64> = (0..k)
                .map(|i| p_norm_rows[i].prob(drafts[i]))
                .collect();
            let q_at_sparse: Vec<f64> = (0..k)
                .map(|i| q_norm_rows[i].prob(drafts[i]))
                .collect();
            let eta_sparse = compute_prefix_ratios(
                &p_at_sparse,
                if sparse_q.is_some() {
                    Some(q_at_sparse.as_slice())
                } else {
                    None
                },
            );

            let mut res_rows: Vec<Vec<f64>> = Vec::with_capacity(k);
            let mut t_mass: Vec<f64> = Vec::with_capacity(k);
            let mut s_mass: Vec<f64> = Vec::with_capacity(k);
            for j in 0..k {
                max_err = max_err.max((eta[j] - eta_sparse[j]).abs());
                let q_row = if q_none {
                    None
                } else {
                    Some(q_dense_rows[j].as_slice())
                };
                let (res, t, s) =
                    compute_residual(eta[j], &p_dense_rows[j], q_row, drafts[j] as usize);
                let sparse_res = sparse_residual_row(eta[j], &p_norm_rows[j], &q_norm_rows[j]);
                max_err = max_err
                    .max((t - sparse_res.t_mass).abs())
                    .max((s - sparse_res.s_mass).abs());
                for (idx, &v) in sparse_res.ids.iter().enumerate() {
                    let dense_val = res.get(v as usize).copied().unwrap_or(0.0);
                    max_err = max_err.max((dense_val - sparse_res.probs[idx]).abs());
                }
                for (v, &val) in res.iter().enumerate() {
                    if val > 0.0 && sparse_res.ids.binary_search(&(v as u32)).is_err() {
                        max_err = max_err.max(val);
                    }
                }
                res_rows.push(res);
                t_mass.push(t);
                s_mass.push(s);
            }

            let mut thresholds = vec![0.0; k];
            for j in 1..=k {
                thresholds[j - 1] = if j == k {
                    eta[k].clamp(0.0, 1.0)
                } else {
                    stop_cond_prob(t_mass[j], s_mass[j])
                };
            }
            for pattern in 0..(1usize << k) {
                let mut uniforms = vec![0.0; k];
                let mut pattern_prob = 1.0;
                let mut expected_m = 0usize;
                let mut possible = true;
                for j in 1..=k {
                    let hit = (pattern >> (j - 1)) & 1 == 1;
                    let th = thresholds[j - 1];
                    // Avoid sampling inside fp-noise-sized intervals next to
                    // the 0/1 decision boundaries; their total probability is
                    // far below the 1e-12 tolerance.
                    const BOUNDARY_EPS: f64 = 1e-13;
                    if hit {
                        if th <= BOUNDARY_EPS {
                            possible = false;
                            break;
                        }
                        uniforms[j - 1] = th * 0.5;
                        pattern_prob *= th;
                        expected_m = j;
                    } else {
                        if th >= 1.0 - BOUNDARY_EPS {
                            possible = false;
                            break;
                        }
                        uniforms[j - 1] = (th + 1.0) * 0.5;
                        pattern_prob *= 1.0 - th;
                    }
                }
                if !possible || pattern_prob <= 0.0 {
                    continue;
                }
                let res_owned = if expected_m < k && t_mass[expected_m] > 0.0 {
                    Some(
                        res_rows[expected_m]
                            .iter()
                            .map(|v| v / t_mass[expected_m])
                            .collect::<Vec<f64>>(),
                    )
                } else {
                    None
                };
                let dist: &[f64] = if expected_m == k {
                    p_dense_rows[k].as_slice()
                } else if let Some(ref owned) = res_owned {
                    owned.as_slice()
                } else {
                    p_dense_rows[expected_m].as_slice()
                };
                let sum: f64 = dist.iter().sum();
                let tokens_to_try: Vec<(usize, f64)> = if sum > 0.0 && sum.is_finite() {
                    let mut list = Vec::new();
                    for (tok, &p) in dist.iter().enumerate() {
                        let pr = p / sum;
                        if pr > 0.0 {
                            list.push((tok, pr));
                        }
                    }
                    list
                } else {
                    let mut best = 0usize;
                    let mut best_val = f64::NEG_INFINITY;
                    for (tok, &p) in dist.iter().enumerate() {
                        if p > best_val {
                            best_val = p;
                            best = tok;
                        }
                    }
                    vec![(best, 1.0)]
                };
                let mut prev = 0.0;
                for (tok, pr) in tokens_to_try {
                    let bonus_uniform = prev + pr * 0.5;
                    prev += pr;
                    let dense_outcome = verify_block_exact(
                        drafts,
                        &target_refs,
                        dense_draft_q_arg,
                        &uniforms,
                        bonus_uniform,
                    );
                    let sparse_outcome = verify_block_exact_sparse(
                        drafts,
                        &target_sparse,
                        sparse_q.as_ref(),
                        &uniforms,
                        bonus_uniform,
                    );
                    assert_eq!(
                        sparse_outcome, dense_outcome,
                        "sparse/dense mismatch drafts={drafts:?} pattern={pattern}"
                    );
                    assert_eq!(
                        sparse_outcome.accepted, expected_m,
                        "decision mismatch drafts={drafts:?} pattern={pattern}"
                    );
                    assert_eq!(sparse_outcome.bonus_token as usize, tok);
                    if q_joint > 0.0 {
                        let base = q_joint * pattern_prob * pr;
                        if expected_m == k {
                            let mut full = drafts.to_vec();
                            full.push(tok as u32);
                            *p_block.get_mut(&full).unwrap() += base;
                        } else {
                            let mut prefix = drafts[..expected_m].to_vec();
                            prefix.push(tok as u32);
                            let rem_len = k - expected_m;
                            for_each_u32_tuple(vocab, rem_len, |suffix| {
                                let mut full = prefix.clone();
                                full.extend_from_slice(suffix);
                                let mut tail_p = 1.0;
                                for step in 0..rem_len {
                                    let idx = expected_m + 1 + step;
                                    let (ids, weights) = p_sparse_fn(&full[..idx]);
                                    let row = dense_from_sparse(&ids, &weights, vocab);
                                    tail_p *= row[full[idx] as usize];
                                }
                                *p_block.get_mut(&full).unwrap() += base * tail_p;
                            });
                        }
                    }
                }
            }
        });

        let dist_err = p_target
            .iter()
            .map(|(traj, target)| (p_block[traj] - target).abs())
            .fold(0.0_f64, f64::max);
        (max_err, dist_err)
    }

    #[test]
    fn sparse_matches_dense_overlapping_and_disjoint_supports() {
        let vocab = 4usize;
        let k = 3usize;

        let p_overlap = |prefix: &[u32]| -> (Vec<u32>, Vec<f64>) {
            let mut h = 13u64;
            for &t in prefix {
                h = h.wrapping_mul(37).wrapping_add(t as u64 + 1);
            }
            let ids = if h % 2 == 0 {
                vec![0, 1, 2]
            } else {
                vec![0, 1, 2, 3]
            };
            let weights = ids
                .iter()
                .enumerate()
                .map(|(i, &id)| 1.0 + (((h >> (i * 3)) & 7) as f64) + id as f64 * 0.25)
                .collect();
            (ids, weights)
        };
        let q_overlap = |drafts: &[u32], j: usize| -> QBuild {
            let mut h = 71u64;
            for &t in &drafts[..j] {
                h = h.wrapping_mul(29).wrapping_add(t as u64 + 3);
            }
            h = h.wrapping_add((j as u64 + 1) * 17);
            let ids = vec![1, 2, 3];
            let weights = ids
                .iter()
                .enumerate()
                .map(|(i, _)| 0.5 + (((h >> (i * 4)) & 15) as f64) * 0.125)
                .collect();
            QBuild::Sparse(ids, weights)
        };
        let (mass_err, dist_err) =
            compare_sparse_dense_exhaustive(vocab, k, p_overlap, q_overlap, false);
        assert!(mass_err < 1e-12, "overlap mass_err={mass_err}");
        assert!(dist_err < 1e-12, "overlap dist_err={dist_err}");

        let p_disjoint = |prefix: &[u32]| -> (Vec<u32>, Vec<f64>) {
            let mut h = 53u64;
            for &t in prefix {
                h = h.wrapping_mul(41).wrapping_add(t as u64 + 2);
            }
            let ids = vec![0, 1];
            let weights = vec![
                1.0 + ((h & 7) as f64) * 0.2,
                1.0 + (((h >> 4) & 7) as f64) * 0.2,
            ];
            (ids, weights)
        };
        let q_disjoint = |drafts: &[u32], j: usize| -> QBuild {
            let mut h = 97u64;
            for &t in &drafts[..j] {
                h = h.wrapping_mul(43).wrapping_add(t as u64 + 4);
            }
            h = h.wrapping_add(((j as u64) + 1) * 11);
            let ids = vec![2, 3];
            let weights = vec![
                1.0 + ((h & 7) as f64) * 0.3,
                1.0 + (((h >> 4) & 7) as f64) * 0.3,
            ];
            QBuild::Sparse(ids, weights)
        };
        let (mass_err, dist_err) =
            compare_sparse_dense_exhaustive(vocab, k, p_disjoint, q_disjoint, false);
        assert!(mass_err < 1e-12, "disjoint mass_err={mass_err}");
        assert!(dist_err < 1e-12, "disjoint dist_err={dist_err}");
    }

    #[test]
    fn sparse_matches_dense_one_hot_draft_q_none() {
        let vocab = 4usize;
        let k = 3usize;
        let p_fn = |prefix: &[u32]| -> (Vec<u32>, Vec<f64>) {
            let mut h = 19u64;
            for (i, &t) in prefix.iter().enumerate() {
                h = h.wrapping_add((i as u64 + 1) * (t as u64 + 3));
            }
            let ids = match h % 3 {
                0 => vec![0, 1, 2],
                1 => vec![1, 2, 3],
                _ => vec![0, 2, 3],
            };
            let weights = ids
                .iter()
                .enumerate()
                .map(|(i, &id)| {
                    1.0 + (((h >> (i * 4 + id as usize)) & 7) as f64) * 0.375
                })
                .collect();
            (ids, weights)
        };
        let (mass_err, dist_err) = compare_sparse_dense_exhaustive(
            vocab,
            k,
            p_fn,
            |drafts, j| {
                let prefix = &drafts[..j];
                let mut choice = j;
                for &t in prefix {
                    choice += t as usize + 1;
                }
                QBuild::OneHotAt((choice % vocab) as u32)
            },
            true,
        );
        assert!(mass_err < 1e-12, "one-hot mass_err={mass_err}");
        assert!(dist_err < 1e-12, "one-hot dist_err={dist_err}");
    }

    #[test]
    fn sparse_matches_dense_mixed_context_copy_q() {
        let vocab = 4usize;
        let k = 4usize;
        let p_fn = |prefix: &[u32]| -> (Vec<u32>, Vec<f64>) {
            let mut h = 131u64;
            for &t in prefix {
                h = h.wrapping_mul(33).wrapping_add(t as u64 + 7);
            }
            let ids = if h % 2 == 0 {
                vec![0, 1, 2, 3]
            } else {
                vec![0, 1, 2]
            };
            let weights = ids
                .iter()
                .enumerate()
                .map(|(i, &id)| {
                    1.0 + (((h >> (i * 4)) & 7) as f64) * 0.5 + id as f64 * 0.125
                })
                .collect();
            (ids, weights)
        };
        let q_fn = |drafts: &[u32], j: usize| -> QBuild {
            let prefix = &drafts[..j];
            match j {
                0 | 1 => {
                    let mut h = 211u64;
                    for &t in prefix {
                        h = h.wrapping_mul(31).wrapping_add(t as u64 + 5);
                    }
                    h = h.wrapping_add((j as u64 + 1) * 13);
                    let ids = if j == 0 {
                        vec![0, 1, 2]
                    } else {
                        vec![1, 2, 3]
                    };
                    let weights = ids
                        .iter()
                        .enumerate()
                        .map(|(i, _)| 0.75 + (((h >> (i * 4)) & 15) as f64) * 0.125)
                        .collect();
                    QBuild::Sparse(ids, weights)
                }
                _ => {
                    let mut proposed = j as u32;
                    for &t in prefix {
                        proposed = proposed.wrapping_add(t).wrapping_add(1);
                    }
                    let proposed = proposed % vocab as u32;
                    if j == 2 {
                        QBuild::ExplicitOneHot { proposed }
                    } else {
                        QBuild::EmptyOneHot { proposed }
                    }
                }
            }
        };
        let (mass_err, dist_err) =
            compare_sparse_dense_exhaustive(vocab, k, p_fn, q_fn, false);
        assert!(mass_err < 1e-12, "mixed mass_err={mass_err}");
        assert!(dist_err < 1e-12, "mixed dist_err={dist_err}");
    }

    #[test]
    fn sparse_explicit_one_hot_at_other_token_matches_dense() {
        let vocab = 3usize;
        let k = 1usize;
        let p_fn = |_prefix: &[u32]| -> (Vec<u32>, Vec<f64>) {
            (vec![0, 1, 2], vec![0.2, 0.5, 0.3])
        };
        let q_fn = |_drafts: &[u32], _j: usize| -> QBuild { QBuild::OneHotAt(2) };
        let (mass_err, dist_err) =
            compare_sparse_dense_exhaustive(vocab, k, p_fn, q_fn, false);
        assert!(mass_err < 1e-12, "one-hot-at mass_err={mass_err}");
        assert!(dist_err < 1e-12, "one-hot-at dist_err={dist_err}");
    }

    #[test]
    fn sparse_zero_residual_and_degenerate_cases() {
        let vocab = 3usize;
        let k = 2usize;
        let shared = |prefix: &[u32]| -> (Vec<u32>, Vec<f64>) {
            let mut h = 59u64;
            for &t in prefix {
                h = h.wrapping_mul(39).wrapping_add(t as u64 + 9);
            }
            let ids = if h % 2 == 0 {
                vec![0, 1, 2]
            } else {
                vec![0, 2]
            };
            let weights = ids
                .iter()
                .enumerate()
                .map(|(i, _)| 1.0 + (((h >> (i * 4)) & 7) as f64) * 0.25)
                .collect();
            (ids, weights)
        };
        let q_shared = |drafts: &[u32], j: usize| -> QBuild {
            let (ids, weights) = shared(&drafts[..j]);
            QBuild::Sparse(ids, weights)
        };
        let (mass_err, dist_err) =
            compare_sparse_dense_exhaustive(vocab, k, shared, q_shared, false);
        assert!(mass_err < 1e-12, "zero-residual mass_err={mass_err}");
        assert!(dist_err < 1e-12, "zero-residual dist_err={dist_err}");

        // Empty target rows with one-hot (None / empty sparse row) draft q.
        let empty_target = SparseTargetP::new(
            vec![Vec::new(), Vec::new(), Vec::new()],
            vec![Vec::new(), Vec::new(), Vec::new()],
        );
        let empty_row: &[f64] = &[];
        let dense_empty_rows = [empty_row, empty_row, empty_row];
        let drafts = [0u32, 1];
        let sparse_empty_q = SparseDraftQ::new(
            vec![Vec::new(), Vec::new()],
            vec![Vec::new(), Vec::new()],
        );
        for &u in &[0.0, 0.25, 0.5, 0.9, 0.999] {
            for &b in &[0.0, 0.5, 0.999] {
                let dense = verify_block_exact(&drafts, &dense_empty_rows, None, &[u, u], b);
                let sparse_none =
                    verify_block_exact_sparse(&drafts, &empty_target, None, &[u, u], b);
                let sparse_empty = verify_block_exact_sparse(
                    &drafts,
                    &empty_target,
                    Some(&sparse_empty_q),
                    &[u, u],
                    b,
                );
                assert_eq!(dense, sparse_none);
                assert_eq!(dense, sparse_empty);
            }
        }

        // All-zero probability mass rows and truly empty rows.
        let zero_target = SparseTargetP::new(
            vec![vec![0], vec![1]],
            vec![vec![0.0], vec![1.0]],
        );
        let dense_zero_row0 = [0.0_f64, 0.0, 0.0];
        let dense_zero_row1 = [0.0_f64, 1.0, 0.0];
        let dense_zero_rows = [&dense_zero_row0[..], &dense_zero_row1[..]];
        let empty_target_k1 = SparseTargetP::new(
            vec![Vec::new(), vec![1]],
            vec![Vec::new(), vec![1.0]],
        );
        let single_draft = [0u32];
        for &u in &[0.0, 0.5, 0.999] {
            for &b in &[0.0, 0.25, 0.6, 0.999] {
                let dense = verify_block_exact(&single_draft, &dense_zero_rows, None, &[u], b);
                let sparse =
                    verify_block_exact_sparse(&single_draft, &zero_target, None, &[u], b);
                let sparse_empty =
                    verify_block_exact_sparse(&single_draft, &empty_target_k1, None, &[u], b);
                assert_eq!(dense, sparse);
                assert_eq!(dense, sparse_empty);
                assert_eq!(sparse.accepted, 0);
            }
        }

        // k = 0 bonus-only draw.
        let bonus_ids = vec![0u32, 2, 3];
        let bonus_weights = vec![1.0_f64, 3.0, 2.0];
        let dense_bonus = dense_from_sparse(&bonus_ids, &bonus_weights, 5);
        let sparse_bonus_target = SparseTargetP::new(vec![bonus_ids], vec![bonus_weights]);
        for &b in &[0.0, 0.05, 0.3, 0.7, 0.99] {
            let dense = verify_block_exact(&[], &[dense_bonus.as_slice()], None, &[], b);
            let sparse = verify_block_exact_sparse(&[], &sparse_bonus_target, None, &[], b);
            assert_eq!(dense.accepted, 0);
            assert_eq!(dense, sparse);
        }

        // Duplicate support ids are combined safely.
        let dup_target =
            SparseTargetP::new(vec![vec![1, 1, 2]], vec![vec![0.25, 0.25, 0.5]]);
        let dense_dup = dense_from_sparse(&[1, 1, 2], &[0.25, 0.25, 0.5], 4);
        for &b in &[0.0, 0.2, 0.4, 0.7, 0.99] {
            let dense = verify_block_exact(&[], &[dense_dup.as_slice()], None, &[], b);
            let sparse = verify_block_exact_sparse(&[], &dup_target, None, &[], b);
            assert_eq!(dense, sparse);
        }

        assert_eq!(sample_sparse_categorical(&[], &[], 0.5), 0);
        assert_eq!(sample_sparse_categorical(&[7], &[0.0], 0.5), 7);
        assert_eq!(
            sample_sparse_categorical(&[4, 2, 9], &[0.0, 0.0, 0.0], 0.5),
            4
        );
        assert_eq!(
            sample_sparse_categorical(&[4, 2, 9], &[1.0, 1.0, 1.0], 0.0),
            4
        );
        assert_eq!(
            sample_sparse_categorical(&[4, 2, 9], &[1.0, 1.0, 1.0], 0.999),
            9
        );
    }

    #[test]
    fn sparse_draft_q_one_hot_helpers_and_target_validation() {
        let q = SparseDraftQ::one_hot(&[3, 5, 7]);
        assert_eq!(q.len(), 3);
        assert_eq!(q.ids, vec![vec![3], vec![5], vec![7]]);
        assert_eq!(q.probs, vec![vec![1.0], vec![1.0], vec![1.0]]);
        assert!(q.validate().is_ok());

        let mut q2 = SparseDraftQ::default();
        for tok in [3, 5, 7] {
            q2.push_one_hot(tok);
        }
        assert_eq!(q, q2);

        let mixed = SparseDraftQ::new(
            vec![vec![1, 2], vec![], vec![3]],
            vec![vec![0.4, 0.6], vec![], vec![1.0]],
        );
        assert!(mixed.validate().is_ok());

        let p = SparseTargetP::new(
            vec![vec![1, 2], vec![3]],
            vec![vec![0.2, 0.8], vec![1.0]],
        );
        assert!(p.validate().is_ok());
        assert_eq!(p.len(), 2);
        assert!(!p.is_empty());
        assert!(
            SparseTargetP::new(vec![vec![1, 2]], vec![vec![0.5]])
                .validate()
                .is_err()
        );
        assert!(
            SparseTargetP::new(vec![vec![1]], vec![vec![0.5], vec![0.5]])
                .validate()
                .is_err()
        );
        assert!(
            SparseTargetP::new(vec![vec![1]], vec![vec![-0.1]])
                .validate()
                .is_err()
        );
        assert!(
            SparseTargetP::new(vec![vec![1]], vec![vec![f64::NAN]])
                .validate()
                .is_err()
        );
    }

    struct SupportTestRng(u64);

    impl SupportTestRng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }

    fn dense_q_rows(
        draft_tokens: &[u32],
        draft_q: Option<&SparseDraftQ>,
        vocab: usize,
    ) -> Option<Vec<Vec<f64>>> {
        let q = draft_q?;
        let k = draft_tokens.len();
        let mut rows = Vec::with_capacity(k);
        for j in 0..k {
            let (ids, probs) = normalized_draft_q_row(Some(q), j, draft_tokens[j]);
            let mut row = vec![0.0f64; vocab];
            for (id, p) in ids.into_iter().zip(probs.into_iter()) {
                if (id as usize) < vocab {
                    row[id as usize] += p;
                }
            }
            rows.push(row);
        }
        Some(rows)
    }

    fn support_from_dense_target(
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
                && let (Some(q_ids), Some(q_probs)) =
                    (q.ids.get(j), q.probs.get(j))
                && !q_ids.is_empty()
            {
                let _ = q_probs;
                ids.extend_from_slice(q_ids);
            }
            ids.push(draft_tokens[j]);
            ids.sort_unstable();
            ids.dedup();
            let row = target_rows.get(j).map(Vec::as_slice).unwrap_or(&[]);
            let probs: Vec<f64> = ids
                .iter()
                .map(|&id| row.get(id as usize).copied().unwrap_or(0.0))
                .collect();
            ids_rows.push(ids);
            probs_rows.push(probs);
        }
        SupportTargetP::new(ids_rows, probs_rows)
    }

    fn reference_support_decision(
        draft_tokens: &[u32],
        target_probs: &[&[f64]],
        draft_q: Option<&[&[f64]]>,
        uniforms: &[f64],
    ) -> BlockVerifyDecision {
        let k = draft_tokens.len();
        if k == 0 {
            return BlockVerifyDecision {
                accepted: 0,
                sample_row: 0,
                is_bonus: true,
                eta_at_row: 1.0,
                residual_mass: 1.0,
            };
        }
        let p_at: Vec<f64> = (0..k)
            .map(|i| {
                target_probs
                    .get(i)
                    .and_then(|row| row.get(draft_tokens[i] as usize))
                    .copied()
                    .unwrap_or(0.0)
            })
            .collect();
        let q_at: Option<Vec<f64>> = draft_q.map(|rows| {
            (0..k)
                .map(|i| {
                    rows.get(i)
                        .and_then(|row| row.get(draft_tokens[i] as usize))
                        .copied()
                        .unwrap_or(0.0)
                })
                .collect()
        });
        let eta = compute_prefix_ratios(&p_at, q_at.as_deref());
        let mut t_mass = Vec::with_capacity(k);
        let mut s_mass = Vec::with_capacity(k);
        for j in 0..k {
            let p_row = target_probs.get(j).copied().unwrap_or(&[]);
            let q_row = draft_q.and_then(|rows| rows.get(j).copied());
            let (_, t, s) =
                compute_residual(eta[j], p_row, q_row, draft_tokens[j] as usize);
            t_mass.push(t);
            s_mass.push(s);
        }
        let accepted = decide_accept_len(&eta, &t_mass, &s_mass, uniforms).min(k);
        if accepted >= k {
            BlockVerifyDecision {
                accepted: k,
                sample_row: k,
                is_bonus: true,
                eta_at_row: 1.0,
                residual_mass: 1.0,
            }
        } else {
            BlockVerifyDecision {
                accepted,
                sample_row: accepted,
                is_bonus: false,
                eta_at_row: eta[accepted],
                residual_mass: t_mass[accepted],
            }
        }
    }

    fn sample_decision_dense(
        draft_tokens: &[u32],
        target_probs: &[&[f64]],
        draft_q: Option<&[&[f64]]>,
        decision: &BlockVerifyDecision,
        uniform: f64,
    ) -> u32 {
        let k = draft_tokens.len();
        if decision.is_bonus {
            let row = target_probs
                .get(k)
                .copied()
                .or_else(|| target_probs.last().copied())
                .unwrap_or(&[]);
            return sample_categorical(row, uniform);
        }
        let row_idx = decision.sample_row;
        if decision.residual_mass > 0.0 {
            let p_row = target_probs.get(row_idx).copied().unwrap_or(&[]);
            let q_row = draft_q.and_then(|rows| rows.get(row_idx).copied());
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
            return sample_categorical(&weights, uniform);
        }
        let p_row = target_probs.get(row_idx).copied().unwrap_or(&[]);
        sample_categorical(p_row, uniform)
    }

    fn random_dist(rng: &mut SupportTestRng, vocab: usize) -> Vec<f64> {
        let mut w = Vec::with_capacity(vocab);
        for _ in 0..vocab {
            let u = rng.next_f64();
            w.push(0.05 + u * u * 3.0);
        }
        let sum: f64 = w.iter().sum();
        w.into_iter().map(|x| x / sum).collect()
    }

    fn random_sparse_q(
        rng: &mut SupportTestRng,
        draft_tokens: &[u32],
        vocab: usize,
    ) -> SparseDraftQ {
        let k = draft_tokens.len();
        let mut q = SparseDraftQ::default();
        for j in 0..k {
            match j % 3 {
                0 => {
                    // DSpark-like multi-token row (sometimes without draft).
                    let n = 2 + (rng.next_u64() as usize % 3);
                    let mut ids = Vec::with_capacity(n);
                    for _ in 0..n {
                        ids.push((rng.next_u64() as u32) % vocab as u32);
                    }
                    ids.sort_unstable();
                    ids.dedup();
                    if ids.is_empty() {
                        ids.push(draft_tokens[j]);
                    }
                    let probs: Vec<f64> =
                        ids.iter().map(|_| 0.1 + rng.next_f64()).collect();
                    q.ids.push(ids);
                    q.probs.push(probs);
                }
                1 => {
                    // One-hot at the drafted token.
                    q.push_one_hot(draft_tokens[j]);
                }
                _ => {
                    // Empty row means one-hot at the drafted token.
                    q.ids.push(Vec::new());
                    q.probs.push(Vec::new());
                }
            }
        }
        q
    }

    fn assert_support_matches_dense_case(
        label: &str,
        draft_tokens: &[u32],
        target_rows: &[Vec<f64>],
        draft_q: Option<&SparseDraftQ>,
        uniforms: &[f64],
        bonus_uniform: f64,
    ) {
        let vocab = target_rows.first().map(Vec::len).unwrap_or(0);
        let dense_q = dense_q_rows(draft_tokens, draft_q, vocab);
        let target_refs: Vec<&[f64]> =
            target_rows.iter().map(Vec::as_slice).collect();
        let q_refs: Option<Vec<&[f64]>> = dense_q
            .as_ref()
            .map(|rows| rows.iter().map(Vec::as_slice).collect());
        let q_arg = q_refs.as_deref();
        let support =
            support_from_dense_target(draft_tokens, target_rows, draft_q);
        let decision = verify_block_exact_from_support(
            draft_tokens,
            draft_q,
            &support,
            uniforms,
        );
        let expected_decision =
            reference_support_decision(draft_tokens, &target_refs, q_arg, uniforms);
        assert_eq!(
            decision.accepted, expected_decision.accepted,
            "{label}: accepted mismatch"
        );
        assert_eq!(
            decision.sample_row, expected_decision.sample_row,
            "{label}: sample_row mismatch"
        );
        assert_eq!(
            decision.is_bonus, expected_decision.is_bonus,
            "{label}: is_bonus mismatch"
        );
        assert!(
            (decision.eta_at_row - expected_decision.eta_at_row).abs() < 1e-12,
            "{label}: eta mismatch {} vs {}",
            decision.eta_at_row,
            expected_decision.eta_at_row
        );
        assert!(
            (decision.residual_mass - expected_decision.residual_mass).abs()
                < 1e-12,
            "{label}: residual_mass mismatch {} vs {}",
            decision.residual_mass,
            expected_decision.residual_mass
        );
        let outcome = verify_block_exact(
            draft_tokens,
            &target_refs,
            q_arg,
            uniforms,
            bonus_uniform,
        );
        let sampled = sample_decision_dense(
            draft_tokens,
            &target_refs,
            q_arg,
            &decision,
            bonus_uniform,
        );
        assert_eq!(decision.accepted, outcome.accepted, "{label}: outcome accepted");
        assert_eq!(sampled, outcome.bonus_token, "{label}: sampled token");
    }

    #[test]
    fn support_block_matches_dense_random_one_hot_hybrid_and_edges() {
        let mut rng = SupportTestRng::new(0xB10C_5EED);
        let vocab = 7usize;
        let k = 3usize;
        for trial in 0..300 {
            let draft_tokens: Vec<u32> = (0..k)
                .map(|_| (rng.next_u64() as u32) % vocab as u32)
                .collect();
            let target_rows: Vec<Vec<f64>> =
                (0..=k).map(|_| random_dist(&mut rng, vocab)).collect();
            let draft_q = if trial % 5 == 0 {
                None
            } else {
                Some(random_sparse_q(&mut rng, &draft_tokens, vocab))
            };
            let uniforms: Vec<f64> =
                (0..k).map(|_| rng.next_f64()).collect();
            let bonus_uniform = rng.next_f64();
            assert_support_matches_dense_case(
                &format!("random trial {trial}"),
                &draft_tokens,
                &target_rows,
                draft_q.as_ref(),
                &uniforms,
                bonus_uniform,
            );
        }

        // Hybrid copy + DSpark rows: sparse rows mixed with empty/one-hot rows.
        let draft_tokens = [1u32, 4, 2];
        let target_rows = vec![
            vec![0.10, 0.25, 0.15, 0.05, 0.30, 0.10, 0.05],
            vec![0.05, 0.10, 0.40, 0.05, 0.20, 0.10, 0.10],
            vec![0.20, 0.15, 0.10, 0.10, 0.25, 0.10, 0.10],
            vec![0.30, 0.10, 0.10, 0.20, 0.10, 0.10, 0.10],
        ];
        let draft_q = SparseDraftQ::new(
            vec![vec![1, 4, 0], vec![], vec![2, 5]],
            vec![vec![0.5, 0.3, 0.2], vec![], vec![0.25, 0.75]],
        );
        for trial in 0..32 {
            let uniforms = [
                rng.next_f64(),
                rng.next_f64(),
                rng.next_f64(),
            ];
            let bonus_uniform = rng.next_f64();
            let _ = trial;
            assert_support_matches_dense_case(
                "hybrid copy+dspark",
                &draft_tokens,
                &target_rows,
                Some(&draft_q),
                &uniforms,
                bonus_uniform,
            );
        }

        // Degenerate edge cases.
        let one_hot_target = |tok: u32, vocab: usize| -> Vec<f64> {
            let mut row = vec![0.0; vocab];
            row[tok as usize] = 1.0;
            row
        };
        let p_rows = vec![
            vec![0.0, 0.4, 0.6], // p(draft=0) == 0
            vec![0.5, 0.0, 0.5],
            vec![0.0, 0.0, 1.0], // all mass outside q support
        ];
        let q_none = None;
        let q_zero_draft = SparseDraftQ::new(
            vec![vec![1, 2], vec![0, 2]],
            vec![vec![0.5, 0.5], vec![0.4, 0.6]],
        );
        let q_all_zero = SparseDraftQ::new(
            vec![vec![0, 1], vec![2]],
            vec![vec![0.0, 0.0], vec![0.0]],
        );
        let q_one_hot_other = SparseDraftQ::new(
            vec![vec![2], vec![0]],
            vec![vec![1.0], vec![1.0]],
        );
        let q_identical = SparseDraftQ::new(
            vec![vec![0, 1, 2], vec![0, 1, 2]],
            vec![vec![0.4, 0.3, 0.3], vec![0.4, 0.3, 0.3]],
        );
        for (label, draft, target, q) in [
            ("p_at_zero_none", vec![0u32, 1], p_rows.clone(), q_none),
            (
                "p_at_zero_sparse",
                vec![0u32, 1],
                p_rows.clone(),
                Some(&q_zero_draft),
            ),
            (
                "q_all_zero",
                vec![0u32, 2],
                p_rows.clone(),
                Some(&q_all_zero),
            ),
            (
                "q_one_hot_other",
                vec![0u32, 2],
                p_rows.clone(),
                Some(&q_one_hot_other),
            ),
            (
                "p_equals_q_zero_residual",
                vec![0u32, 1],
                vec![
                    vec![0.4, 0.3, 0.3],
                    vec![0.4, 0.3, 0.3],
                    vec![0.2, 0.4, 0.4],
                ],
                Some(&q_identical),
            ),
            (
                "mass_outside_q_support",
                vec![0u32, 1],
                vec![
                    vec![0.0, 0.0, 1.0],
                    vec![0.0, 0.0, 1.0],
                    vec![1.0, 0.0, 0.0],
                ],
                Some(&q_zero_draft),
            ),
        ] {
            let k = draft.len();
            for trial in 0..16 {
                let uniforms: Vec<f64> =
                    (0..k).map(|_| rng.next_f64()).collect();
                let bonus_uniform = rng.next_f64();
                let _ = trial;
                assert_support_matches_dense_case(
                    label,
                    &draft,
                    &target,
                    q,
                    &uniforms,
                    bonus_uniform,
                );
            }
        }

        // k = 0 bonus-only decision.
        let support = SupportTargetP::new(Vec::new(), Vec::new());
        let decision =
            verify_block_exact_from_support(&[], None, &support, &[]);
        assert_eq!(decision.accepted, 0);
        assert_eq!(decision.sample_row, 0);
        assert!(decision.is_bonus);
        assert_eq!(decision.eta_at_row, 1.0);
        assert_eq!(decision.residual_mass, 1.0);

        // Bonus path when all drafts are accepted.
        let target = vec![
            one_hot_target(0, 3),
            one_hot_target(1, 3),
            one_hot_target(2, 3),
        ];
        let drafts = [0u32, 1];
        let q = SparseDraftQ::new(
            vec![vec![0], vec![1]],
            vec![vec![1.0], vec![1.0]],
        );
        let support = support_from_dense_target(&drafts, &target, Some(&q));
        let decision = verify_block_exact_from_support(
            &drafts,
            Some(&q),
            &support,
            &[0.0, 0.0],
        );
        assert_eq!(decision.accepted, 2);
        assert_eq!(decision.sample_row, 2);
        assert!(decision.is_bonus);
    }

    #[test]
    fn support_block_50k_trials_matches_dense_with_zero_tvd() {
        const TRIALS: usize = 50_000;
        let vocab = 4usize;
        let target_rows = vec![
            vec![0.40, 0.30, 0.20, 0.10],
            vec![0.10, 0.50, 0.20, 0.20],
            vec![0.25, 0.25, 0.25, 0.25],
        ];
        let draft_q = SparseDraftQ::new(
            vec![vec![0, 1], vec![1, 2]],
            vec![vec![0.60, 0.40], vec![0.30, 0.70]],
        );
        // Draft tokens are sampled from the proposal q each trial; the
        // support target rows only need the full q support (the drafted
        // token is always in q's support here).
        let support_ids = vec![vec![0u32, 1], vec![1u32, 2]];
        let support_probs: Vec<Vec<f64>> = support_ids
            .iter()
            .enumerate()
            .map(|(j, ids)| {
                ids.iter()
                    .map(|&id| target_rows[j][id as usize])
                    .collect()
            })
            .collect();
        let support = SupportTargetP::new(support_ids, support_probs);
        let target_refs: Vec<&[f64]> =
            target_rows.iter().map(Vec::as_slice).collect();
        let mut counts = vec![0usize; vocab];
        let mut mismatches = 0usize;
        for trial in 0..TRIALS {
            let mut rng =
                SupportTestRng::new(0x50_0000u64.wrapping_add(trial as u64));
            let mut sample_q = |ids: &[u32], probs: &[f64]| -> u32 {
                let u = rng.next_f64();
                let mut cdf = 0.0;
                for (&id, &p) in ids.iter().zip(probs.iter()) {
                    cdf += p;
                    if u < cdf {
                        return id;
                    }
                }
                *ids.last().unwrap()
            };
            let draft_tokens = [
                sample_q(&[0, 1], &[0.60, 0.40]),
                sample_q(&[1, 2], &[0.30, 0.70]),
            ];
            let dense_q =
                dense_q_rows(&draft_tokens, Some(&draft_q), vocab).unwrap();
            let q_refs: Vec<&[f64]> =
                dense_q.iter().map(Vec::as_slice).collect();
            let uniforms = [rng.next_f64(), rng.next_f64()];
            let bonus_uniform = rng.next_f64();
            let decision = verify_block_exact_from_support(
                &draft_tokens,
                Some(&draft_q),
                &support,
                &uniforms,
            );
            let sampled = sample_decision_dense(
                &draft_tokens,
                &target_refs,
                Some(q_refs.as_slice()),
                &decision,
                bonus_uniform,
            );
            let outcome = verify_block_exact(
                &draft_tokens,
                &target_refs,
                Some(q_refs.as_slice()),
                &uniforms,
                bonus_uniform,
            );
            if decision.accepted != outcome.accepted
                || sampled != outcome.bonus_token
            {
                mismatches += 1;
            }
            let first = if decision.accepted >= 1 {
                draft_tokens[0]
            } else {
                sampled
            };
            counts[first as usize] += 1;
        }
        assert_eq!(mismatches, 0, "support path must match dense path exactly");
        let n = TRIALS as f64;
        let tvd = 0.5
            * counts
                .iter()
                .zip(target_rows[0].iter())
                .map(|(&c, &p)| (c as f64 / n - p).abs())
                .sum::<f64>();
        assert!(tvd < 0.02, "empirical TVD {tvd} too large");
    }
}
