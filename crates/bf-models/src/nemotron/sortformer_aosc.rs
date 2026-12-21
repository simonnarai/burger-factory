//! Pure-Rust Sortformer Arrival-Order Speaker Cache (AOSC) compression and
//! streaming state update matching `Sortformer._compress_spkcache_aosc` and
//! `nemotron_diarization.Model.streaming_step`.

use super::config::DiarizationModulesConfig;

/// Streaming speaker cache and FIFO buffers at encoder resolution (80 ms/frame).
#[derive(Debug, Clone)]
pub struct StreamingDiarState {
    /// Cached encoder embeddings, row-major `[spkcache_frames, emb_dim]`.
    pub spkcache: Vec<f32>,
    /// Cached speaker probabilities, row-major `[spkcache_frames, num_speakers]`.
    pub spkcache_preds: Vec<f32>,
    pub spkcache_frames: usize,
    /// Recent FIFO encoder embeddings, row-major `[fifo_frames, emb_dim]`.
    pub fifo: Vec<f32>,
    /// Recent FIFO speaker probabilities, row-major `[fifo_frames, num_speakers]`.
    pub fifo_preds: Vec<f32>,
    pub fifo_frames: usize,
    pub emb_dim: usize,
    pub num_speakers: usize,
    /// Whether `spkcache` has been compressed by AOSC at least once.
    pub spkcache_compressed: bool,
    /// Total native (pre-subsampling) frames emitted so far.
    pub frames_processed: usize,
}

impl StreamingDiarState {
    /// Create an empty streaming state for the given embedding and speaker counts.
    pub fn new(emb_dim: usize, num_speakers: usize) -> Self {
        Self {
            spkcache: Vec::new(),
            spkcache_preds: Vec::new(),
            spkcache_frames: 0,
            fifo: Vec::new(),
            fifo_preds: Vec::new(),
            fifo_frames: 0,
            emb_dim,
            num_speakers,
            spkcache_compressed: false,
            frames_processed: 0,
        }
    }
}

/// Per-frame, per-speaker log-likelihood ratio scores used by AOSC.
///
/// High when speaker `k` is confidently active alone (non-overlapped).
fn get_log_pred_scores(preds: &[f32], n_frames: usize, n_spk: usize, threshold: f32) -> Vec<f32> {
    let mut scores = vec![0.0f32; n_frames * n_spk];
    let log_half = 0.5_f32.ln();
    for t in 0..n_frames {
        let row = &preds[t * n_spk..(t + 1) * n_spk];
        let mut log_1_probs = vec![0.0f32; n_spk];
        let mut log_1_sum = 0.0f32;
        for j in 0..n_spk {
            let lq = (1.0 - row[j]).max(threshold).ln();
            log_1_probs[j] = lq;
            log_1_sum += lq;
        }
        let dst = &mut scores[t * n_spk..(t + 1) * n_spk];
        for k in 0..n_spk {
            let lp = row[k].max(threshold).ln();
            dst[k] = lp - log_1_probs[k] + log_1_sum - log_half;
        }
    }
    scores
}

/// Disable non-speech frames (`pred <= 0.5`) and, when a speaker already has
/// enough positive non-overlapped scores, disable overlapped frames (`score <= 0`).
fn disable_low_scores(
    preds: &[f32],
    scores: &mut [f32],
    n_frames: usize,
    n_spk: usize,
    min_pos_scores_per_spk: usize,
) {
    for k in 0..n_spk {
        let mut pos_count = 0usize;
        for t in 0..n_frames {
            let idx = t * n_spk + k;
            if preds[idx] > 0.5 {
                if scores[idx] > 0.0 {
                    pos_count += 1;
                }
            } else {
                scores[idx] = f32::NEG_INFINITY;
            }
        }
        if pos_count >= min_pos_scores_per_spk {
            for t in 0..n_frames {
                let idx = t * n_spk + k;
                if preds[idx] > 0.5 && !(scores[idx] > 0.0) {
                    scores[idx] = f32::NEG_INFINITY;
                }
            }
        }
    }
}

/// Boost the top-`k` finite scores per speaker to preserve minority speakers.
fn boost_topk_scores(
    scores: &mut [f32],
    n_frames: usize,
    n_spk: usize,
    n_boost_per_spk: usize,
    scale_factor: f32,
) {
    if n_boost_per_spk == 0 || n_frames == 0 {
        return;
    }
    let k = n_boost_per_spk.min(n_frames);
    let boost_val = -scale_factor * 0.5_f32.ln();
    let mut order: Vec<usize> = (0..n_frames).collect();

    for spk in 0..n_spk {
        order.sort_by(|&a, &b| {
            let sa = scores[a * n_spk + spk];
            let sb = scores[b * n_spk + spk];
            sb.total_cmp(&sa).then_with(|| a.cmp(&b))
        });
        for &t in &order[..k] {
            let idx = t * n_spk + spk;
            if scores[idx] > f32::NEG_INFINITY {
                scores[idx] += boost_val;
            }
        }
    }
}

/// Compress speaker cache embeddings `[n_frames, emb_dim]` and predictions
/// `[n_frames, cfg.num_speakers]` down to at most `cfg.spkcache_len` frames
/// using Sortformer's Arrival-Order Speaker Cache (AOSC) algorithm.
///
/// Returns `(new_spkcache, new_spkcache_preds, out_frames)`.
pub fn compress_spkcache_aosc(
    spkcache: &[f32],
    spkcache_preds: &[f32],
    n_frames: usize,
    emb_dim: usize,
    sil_emb: &[f32],
    cfg: &DiarizationModulesConfig,
) -> (Vec<f32>, Vec<f32>, usize) {
    let n_spk = cfg.num_speakers;
    assert_eq!(spkcache.len(), n_frames * emb_dim);
    assert_eq!(spkcache_preds.len(), n_frames * n_spk);
    assert_eq!(sil_emb.len(), emb_dim);

    let spkcache_len = cfg.spkcache_len;
    let sil_per_spk = cfg.spkcache_sil_frames_per_spk;
    let spkcache_len_per_spk = (spkcache_len / n_spk.max(1)).saturating_sub(sil_per_spk);
    let strong_boost = (spkcache_len_per_spk as f32 * cfg.strong_boost_rate).floor() as usize;
    let weak_boost = (spkcache_len_per_spk as f32 * cfg.weak_boost_rate).floor() as usize;
    let min_pos = (spkcache_len_per_spk as f32 * cfg.min_pos_scores_rate).floor() as usize;

    // 1. Log-likelihood ratio scores.
    let mut scores = get_log_pred_scores(spkcache_preds, n_frames, n_spk, cfg.pred_score_threshold);
    // 2. Disable non-speech and (when enough clean frames exist) overlapped frames.
    disable_low_scores(spkcache_preds, &mut scores, n_frames, n_spk, min_pos);
    // 3. Boost newly added frames beyond spkcache_len.
    if cfg.scores_boost_latest > 0.0 && n_frames > spkcache_len {
        for t in spkcache_len..n_frames {
            for k in 0..n_spk {
                scores[t * n_spk + k] += cfg.scores_boost_latest;
            }
        }
    }
    // 4. Strong boost, then 5. weak boost.
    boost_topk_scores(&mut scores, n_frames, n_spk, strong_boost, 2.0);
    boost_topk_scores(&mut scores, n_frames, n_spk, weak_boost, 1.0);

    // 6. Flatten speaker-major (n_spk, n_frames + sil_per_spk) with +inf silence pads.
    let n_frames_padded = n_frames + sil_per_spk;
    let total_flat = n_spk * n_frames_padded;
    let mut flat_scores = vec![f32::INFINITY; total_flat];
    for spk in 0..n_spk {
        let base = spk * n_frames_padded;
        for t in 0..n_frames {
            flat_scores[base + t] = scores[t * n_spk + spk];
        }
    }

    // 7. Select global top-k, mark -inf as sentinel, then sort ascending to preserve arrival order.
    let k = spkcache_len.min(total_flat);
    let mut order: Vec<usize> = (0..total_flat).collect();
    order.sort_by(|&a, &b| flat_scores[b].total_cmp(&flat_scores[a]).then_with(|| a.cmp(&b)));
    let sentinel = cfg.max_index.max(total_flat);
    let mut selected: Vec<usize> = order[..k]
        .iter()
        .map(|&idx| {
            if flat_scores[idx] > f32::NEG_INFINITY {
                idx
            } else {
                sentinel
            }
        })
        .collect();
    selected.sort_unstable();

    // 8. Gather embeddings and predictions; disabled or silence-pad slots use sil_emb / zeros.
    let mut out_embs = vec![0.0f32; k * emb_dim];
    let mut out_preds = vec![0.0f32; k * n_spk];
    for (out_idx, &sel) in selected.iter().enumerate() {
        let is_disabled = sel == sentinel || (sel % n_frames_padded) >= n_frames;
        let dst_emb = &mut out_embs[out_idx * emb_dim..(out_idx + 1) * emb_dim];
        if is_disabled {
            dst_emb.copy_from_slice(sil_emb);
            // out_preds row stays zero.
        } else {
            let frame_idx = sel % n_frames_padded;
            dst_emb.copy_from_slice(&spkcache[frame_idx * emb_dim..(frame_idx + 1) * emb_dim]);
            out_preds[out_idx * n_spk..(out_idx + 1) * n_spk]
                .copy_from_slice(&spkcache_preds[frame_idx * n_spk..(frame_idx + 1) * n_spk]);
        }
    }

    (out_embs, out_preds, k)
}

/// Update [`StreamingDiarState`] after one encoder chunk step, matching
/// `nemotron_diarization.Model.streaming_step` (lines 403-438).
///
/// - `chunk_embs_central`: pre-encoded central chunk embeddings `[n_enc_frames, emb_dim]`.
/// - `low_preds`: mean-pooled speaker probabilities `[low_frames, num_speakers]` over
///   `[spkcache, fifo, chunk_with_context]`.
/// - `left_enc_frames`: number of leading left-context encoder frames before the central chunk.
/// - `n_enc_frames`: number of central encoder frames (`ceil(central_frames / subsampling_factor)`).
/// - `central_frames`: number of native (pre-subsampling) frames emitted by this step.
#[allow(clippy::too_many_arguments)]
pub fn sortformer_streaming_update_state(
    state: &mut StreamingDiarState,
    chunk_embs_central: &[f32],
    low_preds: &[f32],
    left_enc_frames: usize,
    n_enc_frames: usize,
    central_frames: usize,
    learnable_sil_emb: &[f32],
    cfg: &DiarizationModulesConfig,
) {
    let emb_dim = state.emb_dim;
    let n_spk = state.num_speakers;
    assert_eq!(chunk_embs_central.len(), n_enc_frames * emb_dim);
    assert_eq!(learnable_sil_emb.len(), emb_dim);

    let cache_len = state.spkcache_frames;
    let fifo_len = state.fifo_frames;
    let start = cache_len + fifo_len + left_enc_frames;
    assert!(
        low_preds.len() >= (start + n_enc_frames) * n_spk,
        "low_preds too short for spkcache+fifo+left+central"
    );

    // Append central chunk embeddings into FIFO.
    state.fifo.extend_from_slice(chunk_embs_central);
    state.fifo_frames += n_enc_frames;

    // Refresh FIFO predictions from re-attended encoder outputs + central chunk predictions.
    let mut new_fifo_preds = Vec::with_capacity((fifo_len + n_enc_frames) * n_spk);
    new_fifo_preds.extend_from_slice(&low_preds[cache_len * n_spk..(cache_len + fifo_len) * n_spk]);
    new_fifo_preds.extend_from_slice(&low_preds[start * n_spk..(start + n_enc_frames) * n_spk]);
    state.fifo_preds = new_fifo_preds;

    // Spill oldest FIFO frames into speaker cache once FIFO exceeds fifo_len.
    if state.fifo_frames > cfg.fifo_len {
        let overflow = state.fifo_frames - cfg.fifo_len;
        let pop = state
            .fifo_frames
            .min(cfg.spkcache_update_period.max(overflow));

        state
            .spkcache
            .extend_from_slice(&state.fifo[..pop * emb_dim]);

        let mut next_cache_preds = Vec::with_capacity((cache_len + pop) * n_spk);
        if state.spkcache_compressed {
            next_cache_preds.extend_from_slice(&state.spkcache_preds);
        } else {
            next_cache_preds.extend_from_slice(&low_preds[..cache_len * n_spk]);
        }
        next_cache_preds.extend_from_slice(&state.fifo_preds[..pop * n_spk]);
        state.spkcache_preds = next_cache_preds;
        state.spkcache_frames += pop;

        state.fifo.drain(..pop * emb_dim);
        state.fifo_preds.drain(..pop * n_spk);
        state.fifo_frames -= pop;

        if state.spkcache_frames > cfg.spkcache_len {
            let (comp_embs, comp_preds, out_frames) = compress_spkcache_aosc(
                &state.spkcache,
                &state.spkcache_preds,
                state.spkcache_frames,
                emb_dim,
                learnable_sil_emb,
                cfg,
            );
            state.spkcache = comp_embs;
            state.spkcache_preds = comp_preds;
            state.spkcache_frames = out_frames;
            state.spkcache_compressed = true;
        }
    }

    state.frames_processed += central_frames;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(spkcache_len: usize, num_speakers: usize, sil_per_spk: usize) -> DiarizationModulesConfig {
        DiarizationModulesConfig {
            num_speakers,
            fc_d_model: 4,
            tf_d_model: 4,
            subsampling_factor: 8,
            chunk_len: 10,
            fifo_len: 4,
            spkcache_len,
            spkcache_update_period: 6,
            chunk_left_context: 0,
            chunk_right_context: 2,
            spkcache_sil_frames_per_spk: sil_per_spk,
            pred_score_threshold: 0.25,
            max_index: 99_999,
            scores_boost_latest: 0.05,
            sil_threshold: 0.2,
            strong_boost_rate: 0.75,
            weak_boost_rate: 1.5,
            min_pos_scores_rate: 0.5,
            use_aosc: true,
            use_learnable_sil_emb: true,
            use_activity_head: false,
        }
    }

    #[test]
    fn aosc_preserves_dimensions_silence_pads_and_minority_speaker() {
        let cfg = test_cfg(20, 4, 1);
        let n_frames = 36;
        let emb_dim = 4;
        let n_spk = cfg.num_speakers;
        let sil_emb = [-9.0f32, -8.0, -7.0, -6.0];

        let mut embs = vec![0.0f32; n_frames * emb_dim];
        let mut preds = vec![0.05f32; n_frames * n_spk];

        for t in 0..n_frames {
            embs[t * emb_dim] = t as f32;
            if t < 24 {
                // Dominant speaker 0
                preds[t * n_spk] = 0.95;
            } else if t < 28 {
                // Minority speaker 1 (only 4 frames!)
                preds[t * n_spk + 1] = 0.92;
            } else if t < 32 {
                // Speaker 2
                preds[t * n_spk + 2] = 0.90;
            } else {
                // Overlapped speaker 0 + 3
                preds[t * n_spk] = 0.85;
                preds[t * n_spk + 3] = 0.85;
            }
        }

        let (out_embs, out_preds, out_frames) =
            compress_spkcache_aosc(&embs, &preds, n_frames, emb_dim, &sil_emb, &cfg);
        assert_eq!(out_frames, 20);
        assert_eq!(out_embs.len(), 20 * emb_dim);
        assert_eq!(out_preds.len(), 20 * n_spk);

        // Expect 1 silence-pad frame per speaker (4 total) filled with sil_emb and zero preds.
        let sil_slots = (0..out_frames)
            .filter(|&i| out_embs[i * emb_dim..(i + 1) * emb_dim] == sil_emb)
            .count();
        assert_eq!(sil_slots, 4, "expected 4 silence-pad slots");
        for i in 0..out_frames {
            if out_embs[i * emb_dim..(i + 1) * emb_dim] == sil_emb {
                assert!(out_preds[i * n_spk..(i + 1) * n_spk].iter().all(|&p| p == 0.0));
            }
        }

        // Minority speaker 1 must be retained due to strong/weak boosting.
        let has_spk1 = (0..out_frames).any(|i| out_preds[i * n_spk + 1] > 0.5);
        assert!(has_spk1, "minority speaker 1 should be retained by AOSC boosting");

        // All active slots for each speaker must remain in ascending arrival order.
        let spk0_times: Vec<f32> = (0..out_frames)
            .filter(|&i| out_embs[i * emb_dim] >= 0.0 && out_preds[i * n_spk] > 0.5 && out_preds[i * n_spk + 3] < 0.5)
            .map(|i| out_embs[i * emb_dim])
            .collect();
        for w in spk0_times.windows(2) {
            assert!(w[0] <= w[1], "arrival order violated: {:?}", spk0_times);
        }
    }

    #[test]
    fn aosc_boosts_latest_frames_on_ties() {
        let mut cfg = test_cfg(6, 2, 0);
        cfg.scores_boost_latest = 0.5;
        let n_frames = 10;
        let emb_dim = 4;
        let n_spk = 2;
        let sil_emb = [0.0f32; 4];

        let mut embs = vec![0.0f32; n_frames * emb_dim];
        let mut preds = vec![0.01f32; n_frames * n_spk];
        // Identical probability for speaker 0 across all 10 frames.
        for t in 0..n_frames {
            embs[t * emb_dim] = t as f32;
            preds[t * n_spk] = 0.9;
        }
        let (out_embs, _, out_frames) =
            compress_spkcache_aosc(&embs, &preds, n_frames, emb_dim, &sil_emb, &cfg);
        assert_eq!(out_frames, 6);
        let kept: Vec<usize> = (0..out_frames).map(|i| out_embs[i * emb_dim] as usize).collect();
        // Frames 6..10 (> spkcache_len=6) all receive +0.5 latest boost.
        for latest in 6..10 {
            assert!(kept.contains(&latest), "expected latest frame {latest} in {kept:?}");
        }
    }

    #[test]
    fn streaming_update_spills_fifo_and_compresses_cache() {
        let cfg = test_cfg(8, 2, 1);
        let emb_dim = 4;
        let sil_emb = [1.0f32; 4];
        let mut state = StreamingDiarState::new(emb_dim, 2);

        // Step 1: 6 frames -> exceeds fifo_len=4, pops 6 -> cache=6, fifo=0.
        let chunk1: Vec<f32> = (0..6 * emb_dim).map(|i| i as f32).collect();
        let mut low1 = vec![0.1f32; 6 * 2];
        for t in 0..6 {
            low1[t * 2] = 0.9;
        }
        sortformer_streaming_update_state(&mut state, &chunk1, &low1, 0, 6, 48, &sil_emb, &cfg);
        assert_eq!(state.spkcache_frames, 6);
        assert_eq!(state.fifo_frames, 0);
        assert!(!state.spkcache_compressed);
        assert_eq!(state.frames_processed, 48);

        // Step 2: 6 more frames -> cache grows to 12 > spkcache_len=8 -> compressed to 8.
        let chunk2: Vec<f32> = (0..6 * emb_dim).map(|i| (100 + i) as f32).collect();
        let mut low2 = vec![0.1f32; (6 + 6) * 2];
        for t in 0..12 {
            low2[t * 2 + (t % 2)] = 0.9;
        }
        sortformer_streaming_update_state(&mut state, &chunk2, &low2, 0, 6, 48, &sil_emb, &cfg);
        assert_eq!(state.spkcache_frames, 8);
        assert_eq!(state.fifo_frames, 0);
        assert!(state.spkcache_compressed);
        assert_eq!(state.frames_processed, 96);
    }
}
