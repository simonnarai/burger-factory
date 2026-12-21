//! Rolling suffix-match context-copy proposer.
//!
//! Maintains the prompt + generated token stream and proposes verbatim
//! continuations from the most recent (longest-suffix) earlier occurrence.

use std::collections::HashMap;

/// Default minimum suffix match length.
pub const DEFAULT_MIN_MATCH: usize = 4;
/// Default maximum number of copied draft tokens.
pub const DEFAULT_MAX_COPY: usize = 15;
/// Minimum suffix match length used by the speculative-decoding proposer.
pub const DEFAULT_SPEC_MIN_MATCH: usize = 12;
/// Narrow copy width used on ordinary verbatim matches during spec decode.
pub const DEFAULT_NARROW_COPY: usize = 7;
/// Match length that unlocks a wide copy during spec decode.
pub const DEFAULT_WIDE_MATCH: usize = 32;
/// Consecutive zero-accept copy rounds that trigger a quiet cooldown.
pub const DEFAULT_MISSES_BEFORE_QUIET: usize = 4;
/// Non-copy cycles to stay quiet after repeated zero-accept copy rounds.
pub const DEFAULT_QUIET_CYCLES: usize = 8;
/// Maximum verify rows unlocked by a wide context copy (`max_copy + 1`).
pub const MAX_VERIFY_ROWS: usize = DEFAULT_MAX_COPY + 1;

/// Number of most-recent end positions retained per 4-gram after compaction.
const FOUR_GRAM_KEEP: usize = 64;
/// Compaction threshold: when a 4-gram posting list reaches this length, drop
/// all but the most recent [`FOUR_GRAM_KEEP`] positions. Compacting lazily at
/// 128 keeps `ingest()` amortized O(1).
const FOUR_GRAM_COMPACT_AT: usize = 128;

/// Rolling suffix-match table over prompt and generated tokens.
#[derive(Debug, Clone)]
pub struct ContextCopyProposer {
    /// Minimum suffix length required to propose a copy.
    pub min_match: usize,
    /// Maximum number of tokens returned by [`ContextCopyProposer::propose`].
    pub max_copy: usize,
    tokens: Vec<u32>,
    /// Index of 4-gram end positions `q` (tokens `[q - 4..q]`): bounded posting
    /// lists over the 4-grams of the ingested stream.
    four_gram_index: HashMap<[u32; 4], Vec<usize>>,
    /// Consecutive copy rounds that drafted tokens but accepted none.
    consecutive_zero_accepts: usize,
    /// Remaining non-copy cycles during which adaptive copies stay quiet.
    quiet_remaining: usize,
    /// Whether the last non-zero-accept copy round was a full accept.
    last_copy_full_accept: bool,
}

impl Default for ContextCopyProposer {
    fn default() -> Self {
        Self::new()
    }
}

impl ContextCopyProposer {
    /// Create a proposer with the default `min_match = 4`, `max_copy = 15`.
    pub fn new() -> Self {
        Self {
            min_match: DEFAULT_MIN_MATCH,
            max_copy: DEFAULT_MAX_COPY,
            tokens: Vec::new(),
            four_gram_index: HashMap::new(),
            consecutive_zero_accepts: 0,
            quiet_remaining: 0,
            last_copy_full_accept: false,
        }
    }

    /// Create a proposer tuned for speculative decoding: longer minimum match
    /// (`12`) to avoid prose-phrase hijacks, with adaptive 7/15-token copies
    /// and a quiet cooldown after repeated zero-accept rounds.
    pub fn for_spec_decode() -> Self {
        Self {
            min_match: DEFAULT_SPEC_MIN_MATCH,
            max_copy: DEFAULT_MAX_COPY,
            tokens: Vec::new(),
            four_gram_index: HashMap::new(),
            consecutive_zero_accepts: 0,
            quiet_remaining: 0,
            last_copy_full_accept: false,
        }
    }

    /// Create a proposer with explicit limits.
    pub fn with_config(min_match: usize, max_copy: usize) -> Self {
        Self {
            min_match: min_match.max(1),
            max_copy,
            tokens: Vec::new(),
            four_gram_index: HashMap::new(),
            consecutive_zero_accepts: 0,
            quiet_remaining: 0,
            last_copy_full_accept: false,
        }
    }

    /// Alias for [`ContextCopyProposer::with_config`].
    pub fn with_limits(min_match: usize, max_copy: usize) -> Self {
        Self::with_config(min_match, max_copy)
    }

    /// Number of verify rows unlocked by this proposer (`max_copy + 1`).
    pub fn max_verify_rows(&self) -> usize {
        self.max_copy + 1
    }

    /// Number of tokens currently ingested.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether nothing has been ingested yet.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Clear the rolling token history.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.four_gram_index.clear();
        self.consecutive_zero_accepts = 0;
        self.quiet_remaining = 0;
        self.last_copy_full_accept = false;
    }

    /// Record the outcome of a copy-drafted verify round.
    ///
    /// Consecutive zero-accept rounds trigger a quiet cooldown; any non-zero
    /// accept round resets the miss streak and records whether the copy was a
    /// full accept (which unlocks wide copies on the next match).
    pub fn observe_copy_round(&mut self, drafted: usize, accepted: usize) {
        if drafted > 0 && accepted == 0 {
            self.consecutive_zero_accepts =
                self.consecutive_zero_accepts.saturating_add(1);
            if self.consecutive_zero_accepts >= DEFAULT_MISSES_BEFORE_QUIET {
                self.quiet_remaining = DEFAULT_QUIET_CYCLES;
                self.consecutive_zero_accepts = 0;
                self.last_copy_full_accept = false;
            }
        } else if drafted > 0 {
            self.consecutive_zero_accepts = 0;
            self.last_copy_full_accept = accepted >= drafted;
        }
    }

    /// Advance one non-copy cycle, expiring the quiet cooldown.
    pub fn tick_non_copy_cycle(&mut self) {
        if self.quiet_remaining > 0 {
            self.quiet_remaining -= 1;
        }
    }

    /// Whether the proposer is in its post-miss quiet cooldown.
    pub fn is_quiet(&self) -> bool {
        self.quiet_remaining > 0
    }

    /// Append prompt or generated tokens to the rolling suffix-match history.
    pub fn ingest(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let old_len = self.tokens.len();
        self.tokens.extend_from_slice(tokens);
        let new_len = self.tokens.len();
        let start_q = (old_len + 1).max(4);
        for q in start_q..=new_len {
            let key = [
                self.tokens[q - 4],
                self.tokens[q - 3],
                self.tokens[q - 2],
                self.tokens[q - 1],
            ];
            let entry = self.four_gram_index.entry(key).or_default();
            entry.push(q);
            if entry.len() >= FOUR_GRAM_COMPACT_AT {
                let excess = entry.len() - FOUR_GRAM_KEEP;
                entry.drain(..excess);
            }
        }
    }

    /// Propose up to `min(max_len, max_copy)` continuation tokens matching the
    /// longest suffix of `history` that occurred earlier in the ingested stream.
    ///
    /// The match must be at least `min_match` tokens long and must have at least
    /// one following token in the ingested stream (the tail of the stream itself
    /// is not treated as a match with an empty continuation).
    pub fn propose(&self, history: &[u32], max_len: usize) -> Vec<u32> {
        if max_len == 0 || self.max_copy == 0 {
            return Vec::new();
        }
        let take_cap = max_len.min(self.max_copy);
        if take_cap == 0 {
            return Vec::new();
        }

        let Some((_best_len, best_end)) = self.find_best_match(history) else {
            return Vec::new();
        };
        let take = take_cap.min(self.tokens.len() - best_end);
        self.tokens[best_end..best_end + take].to_vec()
    }

    /// Propose an adaptive copy: quiet during cooldown, narrowly (`narrow_max`)
    /// on ordinary matches, and widely (`wide_max`) on long verbatim matches or
    /// after a full-accept copy round.
    pub fn propose_adaptive(
        &self,
        history: &[u32],
        narrow_max: usize,
        wide_max: usize,
    ) -> Vec<u32> {
        if self.quiet_remaining > 0 || self.max_copy == 0 {
            return Vec::new();
        }
        let Some((best_len, best_end)) = self.find_best_match(history) else {
            return Vec::new();
        };
        let target_max =
            if best_len >= DEFAULT_WIDE_MATCH || self.last_copy_full_accept {
                wide_max.min(self.max_copy)
            } else {
                narrow_max.min(self.max_copy)
            };
        let take = target_max.min(self.tokens.len() - best_end);
        if take == 0 {
            return Vec::new();
        }
        self.tokens[best_end..best_end + take].to_vec()
    }

    /// Find the longest suffix of `history` matching an earlier occurrence in
    /// the ingested stream that has at least one continuation token.
    fn find_best_match(&self, history: &[u32]) -> Option<(usize, usize)> {
        if self.min_match == 0
            || history.len() < self.min_match
            || self.tokens.len() <= self.min_match
        {
            return None;
        }
        let (best_len, best_end) = if self.min_match >= 4 && history.len() >= 4 {
            self.best_match_indexed(history)
        } else {
            self.best_match_linear(history)
        };
        if best_len < self.min_match {
            None
        } else {
            Some((best_len, best_end))
        }
    }

    /// Exact linear-scan fallback matching the original implementation.
    fn best_match_linear(&self, history: &[u32]) -> (usize, usize) {
        // For each possible match end `q` in the stored stream (excluding the very
        // end, so at least one continuation token exists), compute the longest
        // suffix of `history` matching `stored[q-l..q]`. Prefer the longest match,
        // breaking ties by the most recent occurrence.
        let mut best_len = 0usize;
        let mut best_end = 0usize;
        let hist_len = history.len();
        for q in 1..self.tokens.len() {
            let mut l = 0usize;
            let max_l = hist_len.min(q);
            while l < max_l
                && history[hist_len - 1 - l] == self.tokens[q - 1 - l]
            {
                l += 1;
            }
            if l >= self.min_match && (l > best_len || (l == best_len && q > best_end)) {
                best_len = l;
                best_end = q;
            }
        }
        (best_len, best_end)
    }

    /// Indexed candidate lookup using the trailing 4-gram of `history`.
    fn best_match_indexed(&self, history: &[u32]) -> (usize, usize) {
        let hist_len = history.len();
        debug_assert!(hist_len >= 4);
        let key = [
            history[hist_len - 4],
            history[hist_len - 3],
            history[hist_len - 2],
            history[hist_len - 1],
        ];
        let mut best_len = 0usize;
        let mut best_end = 0usize;
        if let Some(candidates) = self.four_gram_index.get(&key) {
            let stored_len = self.tokens.len();
            for &q in candidates {
                // A candidate must have at least one continuation token.
                if q >= stored_len {
                    continue;
                }
                // The trailing 4-gram already matched, so start extension at 4.
                let mut l = 4usize;
                let max_l = hist_len.min(q);
                while l < max_l
                    && history[hist_len - 1 - l] == self.tokens[q - 1 - l]
                {
                    l += 1;
                }
                if l > best_len || (l == best_len && q > best_end) {
                    best_len = l;
                    best_end = q;
                }
            }
        }
        (best_len, best_end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_unlock_sixteen_verify_rows() {
        let proposer = ContextCopyProposer::new();
        assert_eq!(proposer.min_match, 4);
        assert_eq!(proposer.max_copy, 15);
        assert_eq!(proposer.max_verify_rows(), 16);
        assert_eq!(MAX_VERIFY_ROWS, 16);
    }

    #[test]
    fn verbatim_rewrite_matches_fifteen_tokens() {
        // Prompt contains a verbatim rewrite source followed by a 20-token continuation.
        let prefix = vec![10, 11, 12, 13, 14, 15];
        let mut continuation: Vec<u32> = (100..120).collect();
        continuation.extend_from_slice(&[200, 201, 202]);
        let mut prompt = vec![1, 2, 3, 4, 5];
        prompt.extend_from_slice(&prefix);
        prompt.extend_from_slice(&continuation);
        prompt.extend_from_slice(&[6, 7, 8, 9]);

        let mut proposer = ContextCopyProposer::new();
        proposer.ingest(&prompt);

        // History ends with the source prefix -> copies exactly 15 tokens by default.
        let history = vec![9, 9, 9, 10, 11, 12, 13, 14, 15];
        let drafts = proposer.propose(&history, 15);
        assert_eq!(drafts.len(), 15);
        assert_eq!(drafts, continuation[..15].to_vec());

        // Larger max_len is still clamped to max_copy=15.
        let drafts_long = proposer.propose(&history, 64);
        assert_eq!(drafts_long.len(), 15);
        assert_eq!(drafts_long, drafts);

        // Smaller max_len is respected.
        let drafts_short = proposer.propose(&history, 7);
        assert_eq!(drafts_short, continuation[..7].to_vec());
    }

    #[test]
    fn respects_min_match_and_empty_cases() {
        let mut proposer = ContextCopyProposer::new();
        assert!(proposer.is_empty());
        assert!(proposer.propose(&[1, 2, 3, 4], 15).is_empty());

        proposer.ingest(&[1, 2, 3, 4, 5, 6, 7, 8]);
        // Suffix length 3 < min_match=4.
        assert!(proposer.propose(&[6, 7, 8], 15).is_empty());
        // max_len 0.
        assert!(proposer.propose(&[1, 2, 3, 4], 0).is_empty());
        // Match at the very end has no continuation; no earlier occurrence.
        assert!(proposer.propose(&[5, 6, 7, 8], 15).is_empty());
        // Match with continuation works.
        assert_eq!(proposer.propose(&[3, 4, 5, 6], 15), vec![7, 8]);
    }

    #[test]
    fn rolling_ingest_extends_table_and_prefers_longest_match() {
        let mut proposer = ContextCopyProposer::new();
        // Short match "a b c d" -> e f, then a longer later match "x a b c d" -> g h i.
        proposer.ingest(&[1, 2, 3, 4, 5, 6]);
        proposer.ingest(&[9, 1, 2, 3, 4, 7, 8, 10]);
        let history = vec![1, 2, 3, 4];
        // Longest match is 4 in both, latest occurrence wins -> 7,8,10.
        assert_eq!(proposer.propose(&history, 15), vec![7, 8, 10]);
        // Extending history to "9,1,2,3,4" picks the longer 5-token match -> 7,8,10.
        assert_eq!(proposer.propose(&[9, 1, 2, 3, 4], 15), vec![7, 8, 10]);
        // Custom limits.
        let custom = ContextCopyProposer::with_config(2, 3);
        assert_eq!(custom.min_match, 2);
        assert_eq!(custom.max_copy, 3);
        assert_eq!(custom.max_verify_rows(), 4);
    }

    #[test]
    fn generated_tokens_can_be_ingested_for_later_proposals() {
        let mut proposer = ContextCopyProposer::new();
        let prompt = vec![50, 51, 52, 53, 54, 55, 56, 57, 58, 59];
        proposer.ingest(&prompt);
        // Generated stream repeats the beginning with new continuation.
        proposer.ingest(&[50, 51, 52, 53, 70, 71, 72]);
        let history = vec![50, 51, 52, 53];
        // Latest occurrence (generated) has continuation 70..72, and is preferred
        // over the older prompt occurrence (continuation 54..).
        assert_eq!(proposer.propose(&history, 15), vec![70, 71, 72]);
    }

    fn brute_force_propose(
        proposer: &ContextCopyProposer,
        history: &[u32],
        max_len: usize,
    ) -> Vec<u32> {
        if max_len == 0
            || proposer.max_copy == 0
            || proposer.min_match == 0
            || history.len() < proposer.min_match
            || proposer.tokens.len() <= proposer.min_match
        {
            return Vec::new();
        }
        let take_cap = max_len.min(proposer.max_copy);
        if take_cap == 0 {
            return Vec::new();
        }
        let mut best_len = 0usize;
        let mut best_end = 0usize;
        let hist_len = history.len();
        for q in 1..proposer.tokens.len() {
            let mut l = 0usize;
            let max_l = hist_len.min(q);
            while l < max_l && history[hist_len - 1 - l] == proposer.tokens[q - 1 - l] {
                l += 1;
            }
            if l >= proposer.min_match
                && (l > best_len || (l == best_len && q > best_end))
            {
                best_len = l;
                best_end = q;
            }
        }
        if best_len < proposer.min_match {
            return Vec::new();
        }
        let take = take_cap.min(proposer.tokens.len() - best_end);
        proposer.tokens[best_end..best_end + take].to_vec()
    }

    #[test]
    fn indexed_matches_brute_force_multi_match_and_tie_cases() {
        let mut proposer = ContextCopyProposer::new();
        proposer.ingest(&[1, 2, 3, 4, 5, 1, 2, 3, 4, 6, 1, 2, 3, 4]);
        for history in [
            vec![1, 2, 3, 4],
            vec![1, 2, 3, 4, 5],
            vec![2, 3, 4, 6],
            vec![9, 1, 2, 3, 4],
            vec![5, 1, 2, 3, 4],
            vec![3, 4],
        ] {
            for max_len in [0usize, 1, 3, 15, 64] {
                let indexed = proposer.propose(&history, max_len);
                let brute = brute_force_propose(&proposer, &history, max_len);
                assert_eq!(
                    indexed, brute,
                    "history={history:?} max_len={max_len}"
                );
            }
        }
        // Equal match length at two eligible positions: latest occurrence wins,
        // and the trailing end-of-stream occurrence (no continuation) is skipped.
        assert_eq!(proposer.propose(&[1, 2, 3, 4], 15), vec![6, 1, 2, 3, 4]);

        let mut end_proposer = ContextCopyProposer::new();
        end_proposer.ingest(&[1, 2, 3, 4, 9, 1, 2, 3, 4]);
        let history = [1u32, 2, 3, 4];
        assert_eq!(
            end_proposer.propose(&history, 15),
            brute_force_propose(&end_proposer, &history, 15)
        );
        assert_eq!(end_proposer.propose(&history, 15)[0], 9);

        // An older occurrence with a longer backward extension beats a newer
        // occurrence with a shorter extension.
        let mut longer_proposer = ContextCopyProposer::new();
        longer_proposer.ingest(&[7, 1, 2, 3, 4, 8, 1, 2, 3, 4, 9]);
        let long_history = [7u32, 1, 2, 3, 4];
        assert_eq!(longer_proposer.propose(&long_history, 15), vec![8, 1, 2, 3, 4, 9]);
        assert_eq!(
            longer_proposer.propose(&long_history, 15),
            brute_force_propose(&longer_proposer, &long_history, 15)
        );
    }

    #[test]
    fn indexed_matches_brute_force_on_repeated_and_random_streams() {
        // Repeated 4-gram appears 200 times, exercising lazy posting compaction.
        let pattern = [1u32, 2, 3, 4, 5];
        let stream: Vec<u32> = pattern.iter().copied().cycle().take(5 * 200).collect();
        let mut repeated = ContextCopyProposer::new();
        repeated.ingest(&stream);
        for hist_len in [4usize, 5, 8, 20] {
            let history = stream[stream.len() - hist_len..].to_vec();
            let indexed = repeated.propose(&history, 15);
            let brute = brute_force_propose(&repeated, &history, 15);
            assert_eq!(indexed, brute, "repeated hist_len={hist_len}");
        }
        let max_posting = repeated
            .four_gram_index
            .values()
            .map(|v| v.len())
            .max()
            .unwrap_or(0);
        assert!(max_posting > FOUR_GRAM_KEEP, "max_posting={max_posting}");
        assert!(
            max_posting < FOUR_GRAM_COMPACT_AT,
            "max_posting={max_posting}"
        );

        // Pseudorandom small-alphabet stream with frequent repeated 4-grams.
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u32 = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u32
        };
        let random_stream: Vec<u32> = (0..400).map(|_| next_u32() % 4).collect();
        let mut proposer = ContextCopyProposer::new();
        proposer.ingest(&random_stream);
        for start in (0..random_stream.len()).step_by(17) {
            for len in [1usize, 2, 3, 4, 5, 7, 11] {
                if start + len > random_stream.len() {
                    continue;
                }
                let history = &random_stream[start..start + len];
                for max_len in [0usize, 1, 4, 15, 40] {
                    assert_eq!(
                        proposer.propose(history, max_len),
                        brute_force_propose(&proposer, history, max_len),
                        "start={start} len={len} max_len={max_len}"
                    );
                }
            }
        }
        for _ in 0..100 {
            let len = (next_u32() % 10) as usize;
            let history: Vec<u32> = (0..len).map(|_| next_u32() % 4).collect();
            for max_len in [0usize, 3, 15] {
                assert_eq!(
                    proposer.propose(&history, max_len),
                    brute_force_propose(&proposer, &history, max_len),
                    "random history={history:?} max_len={max_len}"
                );
            }
        }
    }

    #[test]
    fn min_match_below_four_matches_brute_force_linear_scan() {
        let stream = vec![
            5, 1, 2, 3, 6, 1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3, 9,
        ];
        for (min_match, max_copy) in [(1usize, 4usize), (2, 5), (3, 6)] {
            let mut proposer = ContextCopyProposer::with_config(min_match, max_copy);
            proposer.ingest(&stream);
            for start in 0..stream.len() {
                for len in 0..=5 {
                    if start + len > stream.len() {
                        continue;
                    }
                    let history = &stream[start..start + len];
                    for max_len in [0usize, 2, 5, 15] {
                        assert_eq!(
                            proposer.propose(history, max_len),
                            brute_force_propose(&proposer, history, max_len),
                            "min_match={min_match} start={start} len={len} max_len={max_len}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn clear_resets_history_and_index() {
        let mut proposer = ContextCopyProposer::new();
        proposer.ingest(&[1, 2, 3, 4, 5]);
        assert_eq!(proposer.propose(&[1, 2, 3, 4], 15), vec![5]);
        proposer.clear();
        assert!(proposer.is_empty());
        assert_eq!(proposer.len(), 0);
        assert!(proposer.propose(&[1, 2, 3, 4], 15).is_empty());
        proposer.ingest(&[9, 9, 9, 9, 7]);
        assert_eq!(proposer.propose(&[9, 9, 9, 9], 15), vec![7]);
        assert_eq!(
            proposer.propose(&[9, 9, 9, 9], 15),
            brute_force_propose(&proposer, &[9, 9, 9, 9], 15)
        );
    }

    #[test]
    fn indexed_propose_is_well_under_one_millisecond_on_200k_tokens() {
        use std::time::{Duration, Instant};

        let n = 200_000usize;
        let stream: Vec<u32> = (0..n)
            .map(|i| ((i as u64).wrapping_mul(31).wrapping_add(7) % 1024) as u32)
            .collect();
        let mut proposer = ContextCopyProposer::new();
        proposer.ingest(&stream);
        let history = stream[n - 16..].to_vec();

        let mut best = Duration::MAX;
        let mut last = Vec::new();
        for _ in 0..20 {
            let start = Instant::now();
            let out = proposer.propose(&history, 15);
            let elapsed = start.elapsed();
            assert!(!out.is_empty());
            if elapsed < best {
                best = elapsed;
            }
            last = out;
        }
        assert_eq!(last, stream[n - 1024..n - 1024 + 15].to_vec());
        assert!(
            best < Duration::from_millis(1),
            "propose took {best:?} on 200k-token stream"
        );
    }

    #[test]
    fn spec_decode_proposer_ignores_short_prose_matches() {
        let short_phrase = [11u32, 12, 13, 14];
        let medium_phrase = [21u32, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];
        let mut stream = Vec::new();
        stream.extend_from_slice(&short_phrase);
        stream.extend_from_slice(&[100, 101, 102]);
        stream.extend_from_slice(&medium_phrase);
        stream.extend_from_slice(&[103, 104, 105]);
        stream.extend_from_slice(&short_phrase);
        stream.extend_from_slice(&medium_phrase);
        stream.extend_from_slice(&[200, 201, 202]);

        let mut proposer = ContextCopyProposer::for_spec_decode();
        assert_eq!(proposer.min_match, DEFAULT_SPEC_MIN_MATCH);
        assert_eq!(proposer.max_copy, DEFAULT_MAX_COPY);
        proposer.ingest(&stream);
        assert!(
            proposer
                .propose_adaptive(&short_phrase, DEFAULT_NARROW_COPY, DEFAULT_MAX_COPY)
                .is_empty()
        );
        assert!(
            proposer
                .propose_adaptive(&medium_phrase, DEFAULT_NARROW_COPY, DEFAULT_MAX_COPY)
                .is_empty()
        );

        // The legacy proposer still matches the 4-token phrase.
        let mut legacy = ContextCopyProposer::new();
        legacy.ingest(&stream);
        assert!(!legacy.propose(&short_phrase, 15).is_empty());
    }

    #[test]
    fn spec_decode_proposer_adapts_copy_width() {
        let prefix12: Vec<u32> = (10..22).collect();
        let continuation: Vec<u32> = (100..125).collect();
        let mut stream = Vec::new();
        stream.extend_from_slice(&prefix12);
        stream.extend_from_slice(&continuation);
        stream.extend_from_slice(&[900, 901, 902]);

        let mut proposer = ContextCopyProposer::for_spec_decode();
        proposer.ingest(&stream);
        let narrow =
            proposer.propose_adaptive(&prefix12, DEFAULT_NARROW_COPY, DEFAULT_MAX_COPY);
        assert_eq!(narrow, continuation[..DEFAULT_NARROW_COPY].to_vec());

        // A full-accept copy unlocks the wide width for the next match.
        proposer.observe_copy_round(DEFAULT_NARROW_COPY, DEFAULT_NARROW_COPY);
        let wide =
            proposer.propose_adaptive(&prefix12, DEFAULT_NARROW_COPY, DEFAULT_MAX_COPY);
        assert_eq!(wide, continuation[..DEFAULT_MAX_COPY].to_vec());

        // A long (>= DEFAULT_WIDE_MATCH) verbatim match is wide immediately.
        let prefix32: Vec<u32> = (200..232).collect();
        let cont32: Vec<u32> = (400..425).collect();
        let mut long_stream = Vec::new();
        long_stream.extend_from_slice(&prefix32);
        long_stream.extend_from_slice(&cont32);
        long_stream.extend_from_slice(&[950, 951, 952]);
        let mut long_proposer = ContextCopyProposer::for_spec_decode();
        long_proposer.ingest(&long_stream);
        let wide32 =
            long_proposer.propose_adaptive(&prefix32, DEFAULT_NARROW_COPY, DEFAULT_MAX_COPY);
        assert_eq!(wide32, cont32[..DEFAULT_MAX_COPY].to_vec());
    }

    #[test]
    fn four_zero_accept_copy_rounds_trigger_and_expire_quiet_cooldown() {
        let prefix: Vec<u32> = (10..22).collect();
        let continuation: Vec<u32> = (100..125).collect();
        let mut stream = Vec::new();
        stream.extend_from_slice(&prefix);
        stream.extend_from_slice(&continuation);
        stream.extend_from_slice(&[900, 901, 902]);

        let mut proposer = ContextCopyProposer::for_spec_decode();
        proposer.ingest(&stream);
        assert_eq!(
            proposer.propose_adaptive(&prefix, DEFAULT_NARROW_COPY, DEFAULT_MAX_COPY),
            continuation[..DEFAULT_NARROW_COPY].to_vec()
        );

        for miss in 1..DEFAULT_MISSES_BEFORE_QUIET {
            proposer.observe_copy_round(DEFAULT_NARROW_COPY, 0);
            assert!(!proposer.is_quiet(), "quiet too early at miss {miss}");
            assert!(
                !proposer
                    .propose_adaptive(
                        &prefix,
                        DEFAULT_NARROW_COPY,
                        DEFAULT_MAX_COPY
                    )
                    .is_empty()
            );
        }
        assert_eq!(
            proposer.consecutive_zero_accepts,
            DEFAULT_MISSES_BEFORE_QUIET - 1
        );
        proposer.observe_copy_round(DEFAULT_NARROW_COPY, 0);
        assert!(proposer.is_quiet());
        assert_eq!(proposer.consecutive_zero_accepts, 0);
        assert_eq!(proposer.quiet_remaining, DEFAULT_QUIET_CYCLES);

        for _ in 0..DEFAULT_QUIET_CYCLES {
            assert!(
                proposer
                    .propose_adaptive(
                        &prefix,
                        DEFAULT_NARROW_COPY,
                        DEFAULT_MAX_COPY
                    )
                    .is_empty()
            );
            proposer.tick_non_copy_cycle();
        }
        assert!(!proposer.is_quiet());
        assert_eq!(proposer.quiet_remaining, 0);
        proposer.tick_non_copy_cycle();
        assert_eq!(proposer.quiet_remaining, 0);
        assert_eq!(
            proposer.propose_adaptive(&prefix, DEFAULT_NARROW_COPY, DEFAULT_MAX_COPY),
            continuation[..DEFAULT_NARROW_COPY].to_vec()
        );
    }

    #[test]
    fn clear_resets_spec_decode_cooldown_and_full_accept_state() {
        let mut proposer = ContextCopyProposer::for_spec_decode();
        for _ in 0..DEFAULT_MISSES_BEFORE_QUIET {
            proposer.observe_copy_round(DEFAULT_NARROW_COPY, 0);
        }
        assert!(proposer.is_quiet());
        proposer.observe_copy_round(DEFAULT_NARROW_COPY, DEFAULT_NARROW_COPY);
        assert!(proposer.last_copy_full_accept);
        proposer.clear();
        assert!(!proposer.is_quiet());
        assert_eq!(proposer.quiet_remaining, 0);
        assert_eq!(proposer.consecutive_zero_accepts, 0);
        assert!(!proposer.last_copy_full_accept);
    }
}
