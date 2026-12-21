//! Sharding configuration and distributed collective context for
//! Hybrid `TP=W` Attention + `EP=W` MoE + `TP=W` LM Head execution of
//! `DeepSeekV41Model`.
//!
//! When `world_size == 1`, [`ShardConfig::is_distributed`] is `false` and the
//! model takes the exact unmodified single-node code paths with zero overhead.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use bf_offload::ResidencyProfile;
use bf_rdma::CollectiveGroup;
use bf_weights::DeepSeekV41TextConfig;

/// Static sharding layout for one rank in a distributed DeepSeek-V4.1 cluster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardConfig {
    pub rank: usize,
    pub world_size: usize,
    /// Per-layer owner rank (`0..world_size`) for each routed expert `0..n_routed_experts`.
    pub expert_owners: Vec<Vec<u8>>,
}

/// Runtime distributed execution context pairing a [`ShardConfig`] with a
/// synchronous [`CollectiveGroup`] (`RdmaGroup`, `TcpGroup`, or `InProcessGroup`).
#[derive(Clone)]
pub struct DistributedContext {
    pub shard: ShardConfig,
    pub group: Arc<dyn CollectiveGroup>,
}

impl std::fmt::Debug for DistributedContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DistributedContext")
            .field("rank", &self.shard.rank)
            .field("world_size", &self.shard.world_size)
            .field("backend", &self.group.backend_name())
            .field("num_rails", &self.group.num_rails())
            .finish()
    }
}

impl DistributedContext {
    /// Construct a validated [`DistributedContext`], ensuring `shard` and `group`
    /// agree on `rank` and `world_size`.
    pub fn new(shard: ShardConfig, group: Arc<dyn CollectiveGroup>) -> Result<Self> {
        if shard.world_size == 0 {
            bail!("invalid shard config: world_size must be >= 1");
        }
        if shard.rank >= shard.world_size {
            bail!(
                "invalid shard config: rank {} out of range for world_size {}",
                shard.rank,
                shard.world_size
            );
        }
        if shard.rank != group.rank() || shard.world_size != group.world_size() {
            bail!(
                "ShardConfig (rank={}, world_size={}) does not match CollectiveGroup (rank={}, world_size={})",
                shard.rank,
                shard.world_size,
                group.rank(),
                group.world_size(),
            );
        }
        Ok(Self { shard, group })
    }

    pub fn rank(&self) -> usize {
        self.shard.rank
    }

    pub fn world_size(&self) -> usize {
        self.shard.world_size
    }

    pub fn is_distributed(&self) -> bool {
        self.shard.is_distributed()
    }
}

/// Quantization group alignment required for TP width-slicing of `shared_experts`
/// (MXFP8/MXFP4 64-element group boundary).
pub const SHARED_EXPERT_TP_ALIGN: usize = 64;

impl ShardConfig {
    /// Single-rank (non-distributed) shard configuration (`rank = 0, world_size = 1`).
    pub fn single() -> Self {
        Self {
            rank: 0,
            world_size: 1,
            expert_owners: Vec::new(),
        }
    }

    /// Deterministic interleaved expert assignment (`expert % world_size`).
    pub fn new(
        rank: usize,
        world_size: usize,
        num_layers: usize,
        num_experts: usize,
    ) -> Result<Self> {
        validate_rank_world(rank, world_size)?;
        let mut expert_owners = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let owners: Vec<u8> = (0..num_experts)
                .map(|e| (e % world_size) as u8)
                .collect();
            expert_owners.push(owners);
        }
        Ok(Self {
            rank,
            world_size,
            expert_owners,
        })
    }

    /// Frequency-balanced expert assignment using snake-draft ordering over
    /// `freq_rankings[layer]` (highest frequency first):
    ///
    /// For `world_size == 2`: `pos 0 -> rank 0`, `pos 1 -> rank 1`,
    /// `pos 2 -> rank 1`, `pos 3 -> rank 0`, `pos 4 -> rank 0`, ...
    ///
    /// Any experts omitted from `freq_rankings[layer]` (or layers beyond
    /// `freq_rankings.len()`) are appended in ascending expert ID order so every
    /// expert `0..num_experts` is assigned to exactly one rank.
    pub fn with_frequency_balance(
        rank: usize,
        world_size: usize,
        num_layers: usize,
        num_experts: usize,
        freq_rankings: &[Vec<usize>],
    ) -> Result<Self> {
        validate_rank_world(rank, world_size)?;
        let mut expert_owners = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let mut seen = vec![false; num_experts];
            let mut ordered = Vec::with_capacity(num_experts);
            if let Some(ranking) = freq_rankings.get(layer) {
                for &e in ranking {
                    if e < num_experts && !seen[e] {
                        seen[e] = true;
                        ordered.push(e);
                    }
                }
            }
            for (e, was_seen) in seen.iter().enumerate() {
                if !*was_seen {
                    ordered.push(e);
                }
            }
            let mut owners = vec![0u8; num_experts];
            for (pos, &e) in ordered.iter().enumerate() {
                let round = pos / world_size;
                let offset = pos % world_size;
                let owner = if round % 2 == 0 {
                    offset
                } else {
                    world_size - 1 - offset
                };
                owners[e] = owner as u8;
            }
            expert_owners.push(owners);
        }
        Ok(Self {
            rank,
            world_size,
            expert_owners,
        })
    }

    /// Build a frequency-balanced [`ShardConfig`] from a loaded [`ResidencyProfile`].
    pub fn from_residency_profile(
        rank: usize,
        world_size: usize,
        num_layers: usize,
        num_experts: usize,
        profile: &ResidencyProfile,
    ) -> Result<Self> {
        let mut rankings: Vec<Vec<usize>> = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let hot = profile
                .hot_experts(layer)
                .into_iter()
                .map(|id| id as usize)
                .collect();
            rankings.push(hot);
        }
        Self::with_frequency_balance(rank, world_size, num_layers, num_experts, &rankings)
    }

    /// Load a `.residency.json` profile file and construct a frequency-balanced
    /// [`ShardConfig`] from its per-layer expert hit rankings.
    pub fn from_residency_file(
        rank: usize,
        world_size: usize,
        num_layers: usize,
        num_experts: usize,
        path: &Path,
    ) -> Result<Self> {
        let profile = ResidencyProfile::load_from_path(path)
            .with_context(|| format!("loading residency profile `{}`", path.display()))?;
        Self::from_residency_profile(rank, world_size, num_layers, num_experts, &profile)
    }

    /// Validate that `self` is structurally compatible with `cfg` for sharded
    /// `TP` attention, `EP` MoE, and `TP` LM head execution.
    pub fn validate_for_config(&self, cfg: &DeepSeekV41TextConfig) -> Result<()> {
        validate_rank_world(self.rank, self.world_size)?;
        if !self.is_distributed() {
            return Ok(());
        }
        let w = self.world_size;
        if cfg.num_attention_heads == 0 || cfg.num_attention_heads % w != 0 {
            bail!(
                "invalid TP shard: num_attention_heads ({}) must be > 0 and divisible by world_size ({w})",
                cfg.num_attention_heads
            );
        }
        if cfg.o_groups == 0 || cfg.o_groups % w != 0 {
            bail!(
                "invalid TP shard: o_groups ({}) must be > 0 and divisible by world_size ({w})",
                cfg.o_groups
            );
        }
        if cfg.o_lora_rank == 0 || cfg.o_lora_rank % w != 0 {
            bail!(
                "invalid TP shard: o_lora_rank ({}) must be > 0 and divisible by world_size ({w})",
                cfg.o_lora_rank
            );
        }
        let shard_lora_rank = cfg.o_lora_rank / w;
        if shard_lora_rank % 32 != 0 {
            bail!(
                "invalid TP shard: o_lora_rank / world_size ({shard_lora_rank}) must be a multiple of 32 for bit-exact FP8 group-32 quantization"
            );
        }
        let local_wob_cols = (cfg.o_groups / w) * cfg.o_lora_rank;
        if local_wob_cols == 0 || local_wob_cols % 32 != 0 {
            bail!(
                "invalid TP shard: local wo_b columns ({local_wob_cols}) must be > 0 and a multiple of 32"
            );
        }
        if cfg.vocab_size == 0 || cfg.vocab_size % w != 0 {
            bail!(
                "invalid TP shard: vocab_size ({}) must be > 0 and divisible by world_size ({w})",
                cfg.vocab_size
            );
        }
        if self.expert_owners.len() != cfg.num_hidden_layers {
            bail!(
                "invalid EP shard: expert_owners has {} layers, expected {}",
                self.expert_owners.len(),
                cfg.num_hidden_layers
            );
        }
        for (layer_idx, owners) in self.expert_owners.iter().enumerate() {
            if owners.len() != cfg.n_routed_experts {
                bail!(
                    "invalid EP shard: layer {layer_idx} has {} expert owners, expected {}",
                    owners.len(),
                    cfg.n_routed_experts
                );
            }
            for (e, &owner) in owners.iter().enumerate() {
                if (owner as usize) >= w {
                    bail!(
                        "invalid EP shard: layer {layer_idx} expert {e} owner rank {owner} >= world_size {w}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Returns `true` when running across multiple ranks (`world_size > 1`).
    pub fn is_distributed(&self) -> bool {
        self.world_size > 1
    }

    /// Contiguous range of attention heads owned by this rank.
    pub fn local_heads(&self, total_heads: usize) -> Range<usize> {
        shard_range(self.rank, self.world_size, total_heads)
    }

    /// Contiguous range of `wo_a` output groups owned by this rank.
    pub fn local_o_groups(&self, total_groups: usize) -> Range<usize> {
        shard_range(self.rank, self.world_size, total_groups)
    }

    /// Contiguous range of `wo_b` input columns owned by this rank.
    pub fn local_o_lora_cols(&self, total_cols: usize) -> Range<usize> {
        shard_range(self.rank, self.world_size, total_cols)
    }

    /// Contiguous range of `lm_head` vocabulary rows owned by this rank.
    pub fn local_vocab_rows(&self, vocab: usize) -> Range<usize> {
        shard_range(self.rank, self.world_size, vocab)
    }

    /// Returns `true` if this rank owns routed `expert` in `layer`.
    pub fn owns_expert(&self, layer: usize, expert: usize) -> bool {
        if !self.is_distributed() {
            return true;
        }
        self.expert_owners
            .get(layer)
            .and_then(|v| v.get(expert))
            .copied()
            .map(|owner| owner as usize == self.rank)
            .unwrap_or(false)
    }

    /// Returns the sorted global expert IDs owned by this rank for `layer`.
    pub fn local_experts_for_layer(&self, layer: usize) -> Vec<usize> {
        let Some(owners) = self.expert_owners.get(layer) else {
            return Vec::new();
        };
        owners
            .iter()
            .enumerate()
            .filter_map(|(e, &owner)| {
                if !self.is_distributed() || owner as usize == self.rank {
                    Some(e)
                } else {
                    None
                }
            })
            .collect()
    }

    /// Maps a global expert ID to its packed local resident slot index
    /// `0..local_experts_for_layer(layer).len()`, or `None` if owned by a peer.
    pub fn global_to_local_expert_slot(&self, layer: usize, global_e: usize) -> Option<usize> {
        if !self.is_distributed() {
            return Some(global_e);
        }
        let owners = self.expert_owners.get(layer)?;
        if *owners.get(global_e)? as usize != self.rank {
            return None;
        }
        let mut slot = 0usize;
        for &owner in &owners[..global_e] {
            if owner as usize == self.rank {
                slot += 1;
            }
        }
        Some(slot)
    }

    /// Builds a dense `[num_experts]` GPU lookup table mapping each global expert
    /// ID to its local slot (`0..local_count`), or `u32::MAX` for peer-owned experts.
    pub fn global_to_local_slot_table(&self, layer: usize, num_experts: usize) -> Vec<u32> {
        if !self.is_distributed() {
            return (0..num_experts as u32).collect();
        }
        let mut table = vec![u32::MAX; num_experts];
        let mut next_slot = 0u32;
        if let Some(owners) = self.expert_owners.get(layer) {
            for (e, &owner) in owners.iter().enumerate().take(num_experts) {
                if owner as usize == self.rank {
                    table[e] = next_slot;
                    next_slot += 1;
                }
            }
        }
        table
    }

    /// Alternating-rank ownership of `shared_experts` across layers (`layer % world_size == rank`).
    pub fn owns_shared_expert(&self, layer: usize) -> bool {
        layer % self.world_size == self.rank
    }

    /// Returns `true` when TP width-slicing of `shared_experts` is enabled for
    /// `full_inter` given an explicit `BF_SHARED_EXPERT_TP` env value.
    pub fn shared_expert_tp_enabled_with_env(
        &self,
        full_inter: usize,
        env_val: Option<&str>,
    ) -> bool {
        if !self.is_distributed() || full_inter == 0 {
            return false;
        }
        if env_val.map(str::trim) == Some("0") {
            return false;
        }
        let Some(stride) = self.world_size.checked_mul(SHARED_EXPERT_TP_ALIGN) else {
            return false;
        };
        stride > 0 && full_inter % stride == 0
    }

    /// Returns `true` when TP width-slicing of `shared_experts` is enabled:
    /// `world_size > 1`, `full_inter` is non-zero and divisible by
    /// `world_size * 64` (MXFP8/MXFP4 group boundary), and
    /// `BF_SHARED_EXPERT_TP != "0"`.
    pub fn shared_expert_tp_enabled(&self, full_inter: usize) -> bool {
        let env_val = std::env::var("BF_SHARED_EXPERT_TP").ok();
        self.shared_expert_tp_enabled_with_env(full_inter, env_val.as_deref())
    }

    /// Intermediate-dimension slice `(start, end)` of `shared_experts` owned by
    /// this rank given an explicit `BF_SHARED_EXPERT_TP` env value.
    ///
    /// When TP width-slicing is enabled, splits `full_inter` evenly across
    /// `world_size` aligned to [`SHARED_EXPERT_TP_ALIGN`] (64) — e.g. for
    /// `world_size == 2, full_inter == 2304`, Rank 0 gets `(0, 1152)` and
    /// Rank 1 gets `(1152, 2304)`. If `full_inter` is not cleanly divisible by
    /// `world_size * 64` (or TP is disabled via env), falls back to
    /// `(0, full_inter)` on Rank 0 / single-rank and `(0, 0)` on worker ranks.
    pub fn shared_expert_inter_range_with_env(
        &self,
        full_inter: usize,
        env_val: Option<&str>,
    ) -> (usize, usize) {
        if !self.is_distributed() {
            return (0, full_inter);
        }
        if self.shared_expert_tp_enabled_with_env(full_inter, env_val) {
            let per_rank = full_inter / self.world_size;
            let start = self.rank * per_rank;
            (start, start + per_rank)
        } else if self.rank == 0 {
            (0, full_inter)
        } else {
            (0, 0)
        }
    }

    /// Intermediate-dimension slice `(start, end)` of `shared_experts` owned by
    /// this rank.
    pub fn shared_expert_inter_range(&self, full_inter: usize) -> (usize, usize) {
        let env_val = std::env::var("BF_SHARED_EXPERT_TP").ok();
        self.shared_expert_inter_range_with_env(full_inter, env_val.as_deref())
    }

    /// Layer-aware intermediate-dimension slice `(start, end)` of
    /// `shared_experts`: uses the TP width-slice on all ranks when
    /// [`Self::shared_expert_tp_enabled`] is true, and otherwise falls back to
    /// alternating-layer ownership via [`Self::owns_shared_expert`].
    pub fn shared_expert_inter_range_for_layer(
        &self,
        layer: usize,
        full_inter: usize,
    ) -> (usize, usize) {
        if self.shared_expert_tp_enabled(full_inter) {
            let per_rank = full_inter / self.world_size;
            let start = self.rank * per_rank;
            (start, start + per_rank)
        } else if self.owns_shared_expert(layer) {
            (0, full_inter)
        } else {
            (0, 0)
        }
    }
}

fn validate_rank_world(rank: usize, world_size: usize) -> Result<()> {
    if world_size == 0 {
        bail!("invalid shard config: world_size must be >= 1");
    }
    if world_size > (u8::MAX as usize) + 1 {
        bail!("invalid shard config: world_size {world_size} exceeds maximum 256");
    }
    if rank >= world_size {
        bail!("invalid shard config: rank {rank} out of range for world_size {world_size}");
    }
    Ok(())
}

fn shard_range(rank: usize, world_size: usize, total: usize) -> Range<usize> {
    debug_assert!(world_size >= 1 && rank < world_size);
    debug_assert!(total % world_size == 0);
    let per_rank = total / world_size;
    let start = rank * per_rank;
    start..(start + per_rank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bf_offload::{ExpertHotness, LayerResidencyProfile};

    fn test_cfg() -> DeepSeekV41TextConfig {
        DeepSeekV41TextConfig {
            vocab_size: 129_280,
            hidden_size: 5120,
            moe_intermediate_size: 2304,
            num_hidden_layers: 40,
            num_attention_heads: 64,
            o_groups: 8,
            o_lora_rank: 1024,
            n_routed_experts: 384,
            ..DeepSeekV41TextConfig::default()
        }
    }

    #[test]
    fn shard_config_validates_divisibility_and_partitions_all_experts_disjointly() {
        let cfg = test_cfg();

        // Single-rank config is always valid.
        let single = ShardConfig::single();
        assert!(!single.is_distributed());
        single.validate_for_config(&cfg).unwrap();
        assert_eq!(single.local_heads(64), 0..64);
        assert_eq!(single.local_o_groups(8), 0..8);
        assert_eq!(single.local_vocab_rows(129_280), 0..129_280);

        // Invalid rank/world_size rejected.
        assert!(ShardConfig::new(0, 0, 4, 16).is_err());
        assert!(ShardConfig::new(2, 2, 4, 16).is_err());

        // Valid 2-rank sharding for DeepSeek-V4.1-Flash geometry.
        let r0 = ShardConfig::new(0, 2, cfg.num_hidden_layers, cfg.n_routed_experts).unwrap();
        let r1 = ShardConfig::new(1, 2, cfg.num_hidden_layers, cfg.n_routed_experts).unwrap();
        r0.validate_for_config(&cfg).unwrap();
        r1.validate_for_config(&cfg).unwrap();

        assert!(r0.is_distributed());
        assert_eq!(r0.local_heads(64), 0..32);
        assert_eq!(r1.local_heads(64), 32..64);
        assert_eq!(r0.local_o_groups(8), 0..4);
        assert_eq!(r1.local_o_groups(8), 4..8);
        assert_eq!(r0.local_o_lora_cols(1024), 0..512);
        assert_eq!(r1.local_o_lora_cols(1024), 512..1024);
        assert_eq!(r0.local_vocab_rows(129_280), 0..64_640);
        assert_eq!(r1.local_vocab_rows(129_280), 64_640..129_280);

        // Every expert in every layer is owned by exactly one rank, and local
        // slot tables form exact bijections.
        for layer in 0..cfg.num_hidden_layers {
            let e0 = r0.local_experts_for_layer(layer);
            let e1 = r1.local_experts_for_layer(layer);
            assert_eq!(e0.len(), 192);
            assert_eq!(e1.len(), 192);
            let t0 = r0.global_to_local_slot_table(layer, cfg.n_routed_experts);
            let t1 = r1.global_to_local_slot_table(layer, cfg.n_routed_experts);
            for e in 0..cfg.n_routed_experts {
                let owns0 = r0.owns_expert(layer, e);
                let owns1 = r1.owns_expert(layer, e);
                assert_ne!(owns0, owns1, "layer {layer} expert {e} must have unique owner");
                if owns0 {
                    let slot = r0.global_to_local_expert_slot(layer, e).unwrap();
                    assert_eq!(e0[slot], e);
                    assert_eq!(t0[e], slot as u32);
                    assert_eq!(r1.global_to_local_expert_slot(layer, e), None);
                    assert_eq!(t1[e], u32::MAX);
                } else {
                    let slot = r1.global_to_local_expert_slot(layer, e).unwrap();
                    assert_eq!(e1[slot], e);
                    assert_eq!(t1[e], slot as u32);
                    assert_eq!(r0.global_to_local_expert_slot(layer, e), None);
                    assert_eq!(t0[e], u32::MAX);
                }
            }
        }

        // Divisibility / FP8 group-32 validation checks.
        let mut bad_heads = cfg.clone();
        bad_heads.num_attention_heads = 63;
        assert!(r0.validate_for_config(&bad_heads).is_err());

        let mut bad_groups = cfg.clone();
        bad_groups.o_groups = 7;
        assert!(r0.validate_for_config(&bad_groups).is_err());

        let mut bad_lora = cfg.clone();
        bad_lora.o_lora_rank = 96; // 96 / 2 = 48, not a multiple of 32!
        assert!(r0.validate_for_config(&bad_lora).is_err());

        let mut bad_vocab = cfg.clone();
        bad_vocab.vocab_size = 129_281;
        assert!(r0.validate_for_config(&bad_vocab).is_err());
    }

    #[test]
    fn frequency_balanced_expert_assignment_splits_hot_experts_evenly() {
        // 2 layers, 8 experts, ranked hottest-first.
        let rankings = vec![
            vec![7, 3, 5, 1, 6, 2, 4, 0],
            vec![0, 1, 2, 3], // partial ranking; remaining experts 4..8 appended
        ];
        let r0 = ShardConfig::with_frequency_balance(0, 2, 2, 8, &rankings).unwrap();
        let r1 = ShardConfig::with_frequency_balance(1, 2, 2, 8, &rankings).unwrap();

        // Layer 0 snake draft:
        // pos 0 (e=7) -> 0
        // pos 1 (e=3) -> 1
        // pos 2 (e=5) -> 1
        // pos 3 (e=1) -> 0
        // pos 4 (e=6) -> 0
        // pos 5 (e=2) -> 1
        // pos 6 (e=4) -> 1
        // pos 7 (e=0) -> 0
        assert!(r0.owns_expert(0, 7));
        assert!(r1.owns_expert(0, 3));
        assert!(r1.owns_expert(0, 5));
        assert!(r0.owns_expert(0, 1));
        assert!(r0.owns_expert(0, 6));
        assert!(r1.owns_expert(0, 2));
        assert!(r1.owns_expert(0, 4));
        assert!(r0.owns_expert(0, 0));

        // Top-4 hottest experts split 2/2 with balanced sum of ranks (0+3 == 1+2).
        let top4_on_r0 = rankings[0][..4]
            .iter()
            .filter(|&&e| r0.owns_expert(0, e))
            .count();
        let top4_on_r1 = rankings[0][..4]
            .iter()
            .filter(|&&e| r1.owns_expert(0, e))
            .count();
        assert_eq!(top4_on_r0, 2);
        assert_eq!(top4_on_r1, 2);

        // Layer 1 partial ranking still partitions all 8 experts 4/4 disjointly.
        assert_eq!(r0.local_experts_for_layer(1).len(), 4);
        assert_eq!(r1.local_experts_for_layer(1).len(), 4);
        for e in 0..8 {
            assert_ne!(r0.owns_expert(1, e), r1.owns_expert(1, e));
        }

        // Verify ResidencyProfile integration produces the same snake-draft split.
        let profile = ResidencyProfile {
            version: 1,
            model_id: "test".to_string(),
            layers: vec![LayerResidencyProfile {
                layer: 0,
                hot_experts: vec![
                    ExpertHotness { expert_id: 7, hits: 1000 },
                    ExpertHotness { expert_id: 3, hits: 900 },
                    ExpertHotness { expert_id: 5, hits: 800 },
                    ExpertHotness { expert_id: 1, hits: 700 },
                ],
            }],
            layer_capacities: Vec::new(),
        };
        let p0 = ShardConfig::from_residency_profile(0, 2, 1, 8, &profile).unwrap();
        let p1 = ShardConfig::from_residency_profile(1, 2, 1, 8, &profile).unwrap();
        assert!(p0.owns_expert(0, 7));
        assert!(p1.owns_expert(0, 3));
        assert!(p1.owns_expert(0, 5));
        assert!(p0.owns_expert(0, 1));
    }

    #[test]
    fn shared_expert_ownership_alternates_across_layers() {
        let r0 = ShardConfig::new(0, 2, 8, 16).unwrap();
        let r1 = ShardConfig::new(1, 2, 8, 16).unwrap();
        for layer in 0..8 {
            assert_eq!(r0.owns_shared_expert(layer), layer % 2 == 0);
            assert_eq!(r1.owns_shared_expert(layer), layer % 2 == 1);
            assert_ne!(r0.owns_shared_expert(layer), r1.owns_shared_expert(layer));
        }
        // Single-rank owns every layer's shared expert.
        let single = ShardConfig::single();
        for layer in 0..8 {
            assert!(single.owns_shared_expert(layer));
        }
    }

    #[test]
    fn shared_expert_tp_slices_evenly_and_falls_back_when_unaligned() {
        // world_size == 1: never TP-enabled, owns full intermediate width.
        let single = ShardConfig::single();
        assert!(!single.shared_expert_tp_enabled_with_env(2304, None));
        assert_eq!(single.shared_expert_inter_range_with_env(2304, None), (0, 2304));
        assert_eq!(single.shared_expert_inter_range_with_env(0, None), (0, 0));

        // world_size == 2, full_inter == 2304 (2304 % (2 * 64) == 0 -> 1152 each).
        let r0 = ShardConfig::new(0, 2, 8, 16).unwrap();
        let r1 = ShardConfig::new(1, 2, 8, 16).unwrap();
        assert!(r0.shared_expert_tp_enabled_with_env(2304, None));
        assert!(r1.shared_expert_tp_enabled_with_env(2304, None));
        assert_eq!(r0.shared_expert_inter_range_with_env(2304, None), (0, 1152));
        assert_eq!(r1.shared_expert_inter_range_with_env(2304, None), (1152, 2304));

        // Kill-switch BF_SHARED_EXPERT_TP=0 disables width slicing cleanly.
        assert!(!r0.shared_expert_tp_enabled_with_env(2304, Some("0")));
        assert!(!r1.shared_expert_tp_enabled_with_env(2304, Some(" 0 ")));
        assert_eq!(r0.shared_expert_inter_range_with_env(2304, Some("0")), (0, 2304));
        assert_eq!(r1.shared_expert_inter_range_with_env(2304, Some("0")), (0, 0));
        assert!(r0.shared_expert_tp_enabled_with_env(2304, Some("1")));

        // world_size == 4, full_inter == 2304 (2304 % (4 * 64) == 0 -> 576 each).
        let ranks4: Vec<ShardConfig> = (0..4)
            .map(|r| ShardConfig::new(r, 4, 4, 16).unwrap())
            .collect();
        for (r, sc) in ranks4.iter().enumerate() {
            assert!(sc.shared_expert_tp_enabled_with_env(2304, None));
            assert_eq!(
                sc.shared_expert_inter_range_with_env(2304, None),
                (r * 576, (r + 1) * 576)
            );
        }

        // Unaligned full_inter (not divisible by world_size * 64) falls back.
        for bad_inter in [0usize, 64, 192, 1000, 2303] {
            assert!(!r0.shared_expert_tp_enabled_with_env(bad_inter, None));
            assert!(!r1.shared_expert_tp_enabled_with_env(bad_inter, None));
            assert_eq!(r0.shared_expert_inter_range_with_env(bad_inter, None), (0, bad_inter));
            assert_eq!(r1.shared_expert_inter_range_with_env(bad_inter, None), (0, 0));
        }

        // Layer-aware helper alternates when unaligned and slices when aligned.
        assert_eq!(r0.shared_expert_inter_range_for_layer(0, 192), (0, 192));
        assert_eq!(r1.shared_expert_inter_range_for_layer(0, 192), (0, 0));
        assert_eq!(r0.shared_expert_inter_range_for_layer(1, 192), (0, 0));
        assert_eq!(r1.shared_expert_inter_range_for_layer(1, 192), (0, 192));
    }
}
