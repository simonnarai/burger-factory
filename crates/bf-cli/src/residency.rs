//! UMA residency planning helpers shared by `bf generate` and `bf serve`.

use anyhow::{Result, anyhow, bail};
use bf_offload::{ExpertLayout, MemoryBudget, ResidencyPlan};
use bf_weights::DeepSeekV41TextConfig;

pub(crate) const GIB_U64: u64 = 1024 * 1024 * 1024;
const MAX_SEQ_LEN_FOR_KV_HEADROOM: usize = 1_048_576;
const KV_HEADROOM_BASE_SEQ: u64 = 131_072;
/// Default CED encoder tilt for auto residency: `0` (balanced `315/315` across
/// encoder and decoder halves so decoder layers `L20..39` are not starved during
/// decode or CED tail prefill; override with `BF_CED_SLOT_TILT=N`).
const DEFAULT_CED_SLOT_TILT: usize = 0;
/// Pinned BF16 VRAM for the loaded DeepSeek-V4.1 Vision Tower + Aligner
/// (`vision.*`, `aligner.*`, `image_{start,newline,end}`, `gate.bias_vl`):
/// 970,567,680 bytes, rounded up to ~0.904 GiB.
pub(crate) const VISION_TOWER_PINNED_BYTES: u64 = 971_000_000;

/// Validate a user-supplied `--residency` fraction.
pub(crate) fn validate_residency_fraction(fraction: f64) -> Result<()> {
    if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
        bail!("--residency must be a finite fraction in 0.0..=1.0, got {fraction}");
    }
    Ok(())
}

fn expert_layout(cfg: &DeepSeekV41TextConfig, packed_scales: bool) -> Result<ExpertLayout> {
    ExpertLayout::new(
        cfg.n_routed_experts,
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        packed_scales,
    )
    .map_err(|e| anyhow!("invalid DeepSeek-V4.1 expert layout: {e}"))
}

/// Calibrated estimate of pinned non-expert weights (embed/head, per-layer
/// attention/shared-expert/norm/compressor/indexer/engram-wkv weights, and
/// bundled DSpark drafter stages, plus the loaded Vision Tower + Aligner)
/// matching the live DeepSeek-V4.1-Flash checkpoint (~18.55 GiB total).
pub(crate) fn estimate_pinned_non_expert_bytes(cfg: &DeepSeekV41TextConfig) -> u64 {
    let embed_head = 2u64
        .saturating_mul(cfg.vocab_size as u64)
        .saturating_mul(cfg.hidden_size as u64)
        .saturating_mul(2);
    // Calibrated ~211 MB/layer for attention, shared experts, HC, norms,
    // compressor/indexer/engram-wkv.
    let per_layer = (cfg.hidden_size as u64).saturating_mul(42_240);
    let base = embed_head.saturating_add((cfg.num_hidden_layers as u64).saturating_mul(per_layer));
    let dspark = if cfg.num_nextn_predict_layers > 0 && cfg.dspark_n_routed_experts > 0 {
        let raw_layout = ExpertLayout {
            num_experts: cfg.dspark_n_routed_experts,
            dim: cfg.hidden_size,
            inter_dim: cfg.moe_intermediate_size,
            use_packed_scales: false,
        };
        let per_stage_experts = (cfg.dspark_n_routed_experts as u64)
            .saturating_mul(raw_layout.bytes_per_expert() as u64);
        let per_stage_dense = (cfg.hidden_size as u64).saturating_mul(28_000);
        (cfg.num_nextn_predict_layers as u64)
            .saturating_mul(per_stage_experts.saturating_add(per_stage_dense))
    } else {
        0
    };
    base.saturating_add(dspark)
        .saturating_add(VISION_TOWER_PINNED_BYTES)
}

/// Build the UMA memory budget used for automatic expert residency planning.
///
/// Default memory budget for auto residency from a device's recommended working
/// set size.
///
/// Reserves headroom below `recommendedMaxWorkingSetSize` for the KV/prefix
/// cache, scratch arenas, vision encoder workspace, and macOS IOGPU
/// wired-memory overhead (5.0 GiB calibrated OS safety margin + 3.0 GiB
/// scratch -> ~320/384 at 8K, ~317/384 at 131K, ~315/384 at 524K, and
/// ~312/384 at 1M; ~231-235 GiB estimated on 256 GB Mac Studio, leaving
/// >= 8.6 GiB below `recommendedMaxWorkingSetSize` and >= 21 GiB below
/// 256 GiB physical RAM for estimated VRAM, with ~8 GiB actual wired overhead
/// accounted for by the calibrated margin) so fully-warmed expert pools stay
/// safe now that `F_NOCACHE` + incremental GPU residency keep unified file
/// cache flat.
pub(crate) fn auto_memory_budget(
    working_set_bytes: u64,
    cfg: &DeepSeekV41TextConfig,
    max_seq_len: usize,
) -> MemoryBudget {
    let seq = max_seq_len.min(MAX_SEQ_LEN_FOR_KV_HEADROOM) as u64;
    let pinned_non_expert_bytes = estimate_pinned_non_expert_bytes(cfg);
    // DeepSeek-V4.1 MLA-DSA KV is ~0.40 GiB per 131K context; reserve 0.5 GiB
    // base + up to 2.0 GiB for multi-request KV + in-RAM prefix blocks through
    // 131K, then grow linearly to 6.0 GiB at 1M (4.0 GiB at 524K) for two
    // concurrent long-context agents + prefix cache. Add 3.0 GiB scratch
    // (4096-row prefill LayerScratch ~2.7 GiB with idx_scores capped at
    // 256 MiB) & 5.0 GiB calibrated OS margin (actual wired overhead on
    // 256 GB M5 Ultra is ~8 GiB over estimated_vram_bytes, keeping peak wired
    // memory ~4 GiB below recommendedMaxWorkingSetSize and ~17 GiB below
    // 256 GiB physical RAM at 524K context).
    let kv_prefix_cache_bytes = if seq <= KV_HEADROOM_BASE_SEQ {
        (GIB_U64 / 2)
            .saturating_add(seq.saturating_mul(2 * GIB_U64) / KV_HEADROOM_BASE_SEQ)
    } else {
        let base = (GIB_U64 / 2).saturating_add(2 * GIB_U64);
        let span = (MAX_SEQ_LEN_FOR_KV_HEADROOM as u64) - KV_HEADROOM_BASE_SEQ;
        let extra_seq = seq - KV_HEADROOM_BASE_SEQ;
        base.saturating_add(
            extra_seq.saturating_mul((7 * GIB_U64) / 2) / span,
        )
    };
    let scratch_arena_bytes = 3 * GIB_U64;
    let os_safety_margin_bytes = 5 * GIB_U64;
    MemoryBudget {
        total_bytes: working_set_bytes,
        pinned_non_expert_bytes,
        kv_prefix_cache_bytes,
        scratch_arena_bytes,
        os_safety_margin_bytes,
    }
}

/// Result of residency planning for a model load.
#[derive(Debug, Clone)]
pub(crate) struct ResidencySelection {
    pub(crate) plan: ResidencyPlan,
    pub(crate) layout: ExpertLayout,
    pub(crate) auto: bool,
    pinned_non_expert_bytes: u64,
}

impl ResidencySelection {
    /// Per-layer slot capacity divided by total experts (e.g. `328 / 384`).
    pub(crate) fn fraction(&self) -> f64 {
        self.plan.residency_fraction
    }

    /// Uniform per-layer expert slot capacity.
    pub(crate) fn slot_capacity(&self) -> usize {
        self.plan.slot_capacity
    }

    /// Number of routed experts per layer.
    pub(crate) fn num_experts(&self) -> usize {
        self.plan.num_experts
    }

    /// Total resident expert slots across all layers.
    pub(crate) fn resident_experts(&self) -> usize {
        self.plan.resident_experts
    }

    /// Total expert slots across all layers.
    pub(crate) fn total_experts(&self) -> usize {
        self.plan.total_experts
    }

    /// Estimated total VRAM footprint (expert slots + pinned non-expert weights).
    pub(crate) fn estimated_vram_bytes(&self) -> u64 {
        self.plan
            .total_slot_bytes
            .saturating_add(self.pinned_non_expert_bytes)
    }
}

/// Choose a residency plan from either an explicit fraction or the device's
/// recommended working set size.
pub(crate) fn choose_residency(
    cfg: &DeepSeekV41TextConfig,
    working_set_bytes: u64,
    max_seq_len: usize,
    explicit_fraction: Option<f64>,
    packed_scales: bool,
) -> Result<ResidencySelection> {
    let num_layers = cfg.num_hidden_layers;
    let layout = expert_layout(cfg, packed_scales)?;
    let pinned_non_expert_bytes = estimate_pinned_non_expert_bytes(cfg);

    if let Some(fraction) = explicit_fraction {
        validate_residency_fraction(fraction)?;
        let num_experts = cfg.n_routed_experts;
        let desired_slots = if fraction <= 0.0 || num_experts == 0 {
            0
        } else {
            ((fraction * num_experts as f64).ceil() as usize).min(num_experts)
        };
        let available_expert_bytes = (desired_slots as u64)
            .saturating_mul(num_layers as u64)
            .saturating_mul(layout.bytes_per_expert() as u64);
        let plan = ResidencyPlan::from_available_expert_bytes(
            num_layers,
            &layout,
            available_expert_bytes,
        );
        Ok(ResidencySelection {
            plan,
            layout,
            auto: false,
            pinned_non_expert_bytes,
        })
    } else {
        let budget = auto_memory_budget(working_set_bytes, cfg, max_seq_len);
        let mut plan = ResidencyPlan::compute(num_layers, &layout, &budget);
        let ced_mid = num_layers / 2;
        if num_layers >= 4
            && num_layers % 2 == 0
            && cfg.kv_source_layer_ids.iter().all(|&layer| layer <= ced_mid)
        {
            let tilt_slots = std::env::var("BF_CED_SLOT_TILT")
                .ok()
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap_or(DEFAULT_CED_SLOT_TILT);
            if tilt_slots > 0 {
                plan = plan.with_ced_encoder_tilt(ced_mid, tilt_slots);
            }
        }
        Ok(ResidencySelection {
            plan,
            layout,
            auto: true,
            pinned_non_expert_bytes: budget.pinned_non_expert_bytes,
        })
    }
}

/// Project learned per-layer `layer_capacities` from a persisted residency
/// profile onto `plan`'s exact auto-budget slot total (zero net RAM).
///
/// Returns `false` without modifying `plan` when the profile has no matching
/// capacities, when an explicit `BF_CED_SLOT_TILT` takes precedence, or when
/// `BF_IGNORE_PROFILE_CAPACITIES=1` disables the feature.
pub(crate) fn apply_profile_capacities(
    plan: &mut ResidencyPlan,
    profile: &bf_offload::ResidencyProfile,
) -> bool {
    if plan.num_layers == 0 || profile.layer_capacities.len() != plan.num_layers {
        return false;
    }
    if std::env::var_os("BF_CED_SLOT_TILT").is_some() {
        return false;
    }
    if std::env::var("BF_IGNORE_PROFILE_CAPACITIES").ok().as_deref() == Some("1") {
        return false;
    }

    let target_total = plan.resident_experts;
    let max_cap = plan.num_experts;
    let min_cap = (plan.num_experts / 2).min(plan.slot_capacity);
    let requested = &profile.layer_capacities;
    let mut caps: Vec<usize> = requested
        .iter()
        .map(|&cap| cap.clamp(min_cap, max_cap))
        .collect();
    let mut total: usize = caps.iter().sum();

    if total < target_total {
        // Favor higher-requested layers first; ties break by lower layer index.
        let mut order: Vec<usize> = (0..plan.num_layers).collect();
        order.sort_by(|&a, &b| {
            requested[b]
                .cmp(&requested[a])
                .then(a.cmp(&b))
        });
        while total < target_total {
            let mut progressed = false;
            for &layer in &order {
                if total == target_total {
                    break;
                }
                if caps[layer] < max_cap {
                    caps[layer] += 1;
                    total += 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    } else if total > target_total {
        // Trim from lowest-requested layers first; ties break by lower layer index.
        let mut order: Vec<usize> = (0..plan.num_layers).collect();
        order.sort_by(|&a, &b| {
            requested[a]
                .cmp(&requested[b])
                .then(a.cmp(&b))
        });
        while total > target_total {
            let mut progressed = false;
            for &layer in &order {
                if total == target_total {
                    break;
                }
                if caps[layer] > min_cap {
                    caps[layer] -= 1;
                    total -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    debug_assert_eq!(caps.iter().sum::<usize>(), target_total);
    if total != target_total || caps.iter().sum::<usize>() != target_total {
        return false;
    }

    plan.layer_capacities = caps;
    plan.resident_experts = target_total;
    plan.total_slot_bytes =
        (target_total as u64).saturating_mul(plan.bytes_per_expert as u64);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn auto_residency_plan_for_256gb_uma_meets_oq4e_target() {
        let cfg = DeepSeekV41TextConfig::default();
        // Actual Metal `recommendedMaxWorkingSetSize` on the 256 GB M5 Ultra
        // Mac Studio (95% of 256 GiB physical RAM = 261,133,172,736 bytes).
        let working_set = 261_133_172_736u64;
        let physical_ram = 256 * GIB;
        let selection = choose_residency(&cfg, working_set, 8192, None, true).unwrap();
        assert!(selection.auto);
        assert!(selection.layout.use_packed_scales);
        assert_eq!(selection.num_experts(), 384);
        let slots = selection.slot_capacity();
        assert!(
            (319..=321).contains(&slots),
            "expected 319..=321 slots (~83.1-83.6%), got {slots}/384 ({:.4})",
            selection.fraction()
        );
        let budget = auto_memory_budget(working_set, &cfg, 8192);
        assert_eq!(budget.os_safety_margin_bytes, 5 * GIB);
        assert_eq!(budget.scratch_arena_bytes, 3 * GIB);
        assert_eq!(
            budget.kv_prefix_cache_bytes,
            GIB / 2 + 8192 * 2 * GIB / 131_072
        );
        assert!(
            selection.estimated_vram_bytes() + 6_500_000_000 <= working_set,
            "estimated VRAM ({:.2} GiB) must leave >= 6.5 GiB below recommendedMaxWorkingSetSize ({:.2} GiB)",
            selection.estimated_vram_bytes() as f64 / GIB as f64,
            working_set as f64 / GIB as f64
        );
        let headroom = physical_ram.saturating_sub(selection.estimated_vram_bytes());
        assert!(
            headroom >= 17 * GIB,
            "expected >= 17 GiB below physical RAM, got {:.2} GiB",
            headroom as f64 / GIB as f64
        );
        assert_eq!(
            selection.plan.bytes_per_expert,
            selection.layout.bytes_per_expert()
        );

        // Even with maximum-context KV headroom the target stays safely below working_set.
        let max_ctx = choose_residency(&cfg, working_set, 131_072, None, true).unwrap();
        let max_slots = max_ctx.slot_capacity();
        assert!(
            (316..=318).contains(&max_slots),
            "expected 316..=318 slots at 131072 ctx, got {max_slots}/384 ({:.4})",
            max_ctx.fraction()
        );
        assert!(max_ctx.estimated_vram_bytes() + 6_500_000_000 <= working_set);
        let max_headroom = physical_ram.saturating_sub(max_ctx.estimated_vram_bytes());
        assert!(max_headroom >= 17 * GIB);
    }

    #[test]
    fn pinned_estimate_accounts_for_loaded_vision_tower() {
        let cfg = DeepSeekV41TextConfig::default();
        assert_eq!(VISION_TOWER_PINNED_BYTES, 971_000_000);
        let pinned = estimate_pinned_non_expert_bytes(&cfg);
        assert!(pinned >= VISION_TOWER_PINNED_BYTES);
        let budget = auto_memory_budget(261_133_172_736, &cfg, 8192);
        assert!(budget.pinned_non_expert_bytes >= VISION_TOWER_PINNED_BYTES);
        assert_eq!(budget.scratch_arena_bytes, 3 * GIB);
        assert_eq!(budget.os_safety_margin_bytes, 5 * GIB);
    }

    #[test]
    fn auto_residency_keeps_conservative_margins_on_64_128gb_macs() {
        let cfg = DeepSeekV41TextConfig::default();
        for ws_gib in [64u64, 96, 128] {
            let ws = ws_gib * GIB;
            assert!(ws < 160 * GIB);
            let budget = auto_memory_budget(ws, &cfg, 8192);
            assert_eq!(budget.os_safety_margin_bytes, 5 * GIB);
            assert_eq!(budget.scratch_arena_bytes, 3 * GIB);
            let reserved = budget.os_safety_margin_bytes
                + budget.scratch_arena_bytes
                + budget.kv_prefix_cache_bytes;
            assert!(
                reserved >= 8_500_000_000,
                "expected >= 8.5 GiB of OS/scratch/KV reservation below working set, got {:.2} GiB",
                reserved as f64 / GIB as f64
            );
            let selection = choose_residency(&cfg, ws, 8192, None, true).unwrap();
            assert!(selection.estimated_vram_bytes() <= ws);
            let headroom = ws.saturating_sub(selection.estimated_vram_bytes());
            assert!(
                headroom >= reserved,
                "working_set={ws_gib} GiB: headroom ({:.2} GiB) must leave >= {:.2} GiB below working set",
                headroom as f64 / GIB as f64,
                reserved as f64 / GIB as f64
            );
            assert!(selection.slot_capacity() > 0);
            assert!(selection.slot_capacity() < 384);
        }
    }

    #[test]
    fn auto_residency_plan_supports_500k_and_1m_contexts() {
        let cfg = DeepSeekV41TextConfig::default();
        let working_set = 261_133_172_736u64;
        let physical_ram = 256 * GIB;

        for (seq, expected_kv_gib, min_slots) in [
            (131_072usize, 2.5f64, 317usize),
            (524_288, 4.0, 315),
            (1_048_576, 6.0, 312),
        ] {
            let budget = auto_memory_budget(working_set, &cfg, seq);
            let kv_gib = budget.kv_prefix_cache_bytes as f64 / GIB as f64;
            assert!(
                (kv_gib - expected_kv_gib).abs() < 1e-6,
                "seq={seq}: expected {expected_kv_gib} GiB KV/prefix headroom, got {kv_gib}"
            );
            assert_eq!(budget.scratch_arena_bytes, 3 * GIB);
            assert_eq!(budget.os_safety_margin_bytes, 5 * GIB);

            let selection = choose_residency(&cfg, working_set, seq, None, true).unwrap();
            assert!(selection.auto);
            assert_eq!(selection.num_experts(), 384);
            let slots = selection.slot_capacity();
            assert!(
                slots >= min_slots,
                "seq={seq}: expected >= {min_slots}/384 slots, got {slots}/384 ({:.4})",
                selection.fraction()
            );
            assert!(
                selection.estimated_vram_bytes() + 6_500_000_000 <= working_set,
                "seq={seq}: estimated VRAM ({:.2} GiB) must leave >= 6.5 GiB below working set",
                selection.estimated_vram_bytes() as f64 / GIB as f64
            );
            assert!(
                selection.estimated_vram_bytes()
                    + budget.kv_prefix_cache_bytes
                    + budget.scratch_arena_bytes
                    + budget.os_safety_margin_bytes
                    <= working_set,
                "seq={seq}: residency plan + reservations must stay inside working set"
            );
            let headroom = physical_ram.saturating_sub(selection.estimated_vram_bytes());
            assert!(
                headroom >= 17 * GIB,
                "seq={seq}: expected >= 17 GiB below physical RAM, got {:.2} GiB",
                headroom as f64 / GIB as f64
            );

            if seq == 524_288 {
                assert_eq!(slots, 315, "expected 315/384 average at 524K");
                assert_eq!(
                    selection.plan.capacity_for_layer(0),
                    315,
                    "expected balanced L0..19 = 315/384 at 524K"
                );
                assert_eq!(
                    selection.plan.capacity_for_layer(cfg.num_hidden_layers / 2),
                    315,
                    "expected balanced L20..39 = 315/384 at 524K"
                );
            }
        }
    }

    #[test]
    fn explicit_residency_fraction_uses_packed_scales() {
        let cfg = DeepSeekV41TextConfig::default();
        let selection = choose_residency(&cfg, 243 * GIB, 8192, Some(0.85), true).unwrap();
        assert!(!selection.auto);
        assert!(selection.layout.use_packed_scales);
        assert!(selection.fraction() >= 0.85);
        assert!(selection.fraction() < 0.86);
        assert!(selection.plan.slot_capacity >= 327);

        let raw = choose_residency(&cfg, 243 * GIB, 8192, Some(0.85), false).unwrap();
        assert!(!raw.layout.use_packed_scales);
        assert!(raw.plan.bytes_per_expert > selection.plan.bytes_per_expert);
    }

    #[test]
    fn residency_fraction_validation_rejects_out_of_range() {
        assert!(validate_residency_fraction(0.0).is_ok());
        assert!(validate_residency_fraction(0.85).is_ok());
        assert!(validate_residency_fraction(1.0).is_ok());
        assert!(validate_residency_fraction(-0.01).is_err());
        assert!(validate_residency_fraction(1.01).is_err());
        assert!(validate_residency_fraction(f64::NAN).is_err());
    }

    #[test]
    fn auto_residency_applies_ced_encoder_tilt_with_exact_slot_total() {
        let cfg = DeepSeekV41TextConfig::default();
        let working_set = 261_133_172_736u64;
        let selection = choose_residency(&cfg, working_set, 8192, None, true).unwrap();
        let plan = &selection.plan;
        let num_layers = cfg.num_hidden_layers;
        let ced_mid = num_layers / 2;
        assert_eq!(plan.layer_capacities.len(), num_layers);
        let total: usize = plan.layer_capacities.iter().sum();
        assert_eq!(
            total,
            plan.slot_capacity * num_layers,
            "encoder tilt must preserve exact total slot count"
        );
        assert_eq!(plan.resident_experts, total);
        assert_eq!(
            plan.total_slot_bytes,
            (total as u64) * plan.bytes_per_expert as u64
        );

        // Default auto plan is balanced across encoder and decoder halves (tilt = 0)
        // so decoder layers are not starved during decode or CED tail prefill.
        assert_eq!(DEFAULT_CED_SLOT_TILT, 0);
        for layer in 0..num_layers {
            assert_eq!(
                plan.capacity_for_layer(layer),
                plan.slot_capacity,
                "L{layer} must start balanced at slot_capacity when default tilt is 0"
            );
        }

        // Explicit encoder tilt still preserves exact total slot count and bounds.
        let tilted = plan.clone().with_ced_encoder_tilt(ced_mid, 12);
        let tilted_total: usize = tilted.layer_capacities.iter().sum();
        assert_eq!(tilted_total, total);
        let min_floor = (tilted.num_experts / 2).min(tilted.slot_capacity);
        assert_eq!(tilted.capacity_for_layer(0) - tilted.slot_capacity, 12);
        assert_eq!(tilted.slot_capacity - tilted.capacity_for_layer(ced_mid), 12);
        for layer in 0..ced_mid {
            let cap = tilted.capacity_for_layer(layer);
            assert!(cap > tilted.slot_capacity && cap <= tilted.num_experts);
        }
        for layer in ced_mid..num_layers {
            let cap = tilted.capacity_for_layer(layer);
            assert!(cap < tilted.slot_capacity && cap >= min_floor);
        }

        // Explicit-fraction plans stay uniform.
        let explicit = choose_residency(&cfg, working_set, 8192, Some(0.85), true).unwrap();
        assert!(
            explicit
                .plan
                .layer_capacities
                .iter()
                .all(|&cap| cap == explicit.plan.slot_capacity)
        );
    }

    #[test]
    fn apply_profile_capacities_verbatim_preserves_total_slot_bytes() {
        let cfg = DeepSeekV41TextConfig::default();
        let selection =
            choose_residency(&cfg, 261_133_172_736u64, 8192, None, true).unwrap();
        let mut plan = selection.plan.clone();
        let num_layers = plan.num_layers;
        let base = plan.slot_capacity;
        let caps: Vec<usize> = (0..num_layers)
            .map(|layer| if layer >= num_layers / 2 { base - 24 } else { base + 24 })
            .collect();
        let mut profile = bf_offload::ResidencyProfile::new("test-model");
        profile.layer_capacities = caps.clone();
        let before_bytes = plan.total_slot_bytes;
        let before_resident = plan.resident_experts;

        assert!(apply_profile_capacities(&mut plan, &profile));
        assert_eq!(plan.layer_capacities, caps);
        assert_eq!(plan.resident_experts, before_resident);
        assert_eq!(plan.total_slot_bytes, before_bytes);
        assert_eq!(
            plan.layer_capacities.iter().sum::<usize>(),
            before_resident
        );
    }

    #[test]
    fn apply_profile_capacities_projects_different_budget_with_exact_sum() {
        let cfg = DeepSeekV41TextConfig::default();
        let working_set = 261_133_172_736u64;
        let low = choose_residency(&cfg, working_set, 8192, None, true).unwrap();
        let high = choose_residency(&cfg, working_set, 524_288, None, true).unwrap();
        assert_ne!(low.plan.resident_experts, high.plan.resident_experts);

        for (mut plan, source) in [
            (low.plan.clone(), &high.plan),
            (high.plan.clone(), &low.plan),
        ] {
            let target_total = plan.resident_experts;
            let num_layers = plan.num_layers;
            let num_experts = plan.num_experts;
            let min_cap = (num_experts / 2).min(plan.slot_capacity);
            let max_cap = num_experts;
            let mut profile = bf_offload::ResidencyProfile::new("test-model");
            // Include out-of-range values to exercise clamping on both ends.
            profile.layer_capacities = source
                .layer_capacities
                .iter()
                .enumerate()
                .map(|(layer, &cap)| {
                    if layer == 0 {
                        0
                    } else if layer == num_layers - 1 {
                        num_experts + 100
                    } else {
                        cap
                    }
                })
                .collect();

            assert!(apply_profile_capacities(&mut plan, &profile));
            assert_eq!(plan.layer_capacities.len(), num_layers);
            assert_eq!(plan.layer_capacities.iter().sum::<usize>(), target_total);
            assert_eq!(plan.resident_experts, target_total);
            assert_eq!(
                plan.total_slot_bytes,
                (target_total as u64) * plan.bytes_per_expert as u64
            );
            assert!(
                plan.layer_capacities
                    .iter()
                    .all(|&cap| (min_cap..=max_cap).contains(&cap)),
                "projected capacities must stay within [{min_cap}, {max_cap}]"
            );
        }
    }

    #[test]
    fn apply_profile_capacities_rejects_empty_or_mismatched_layers() {
        let cfg = DeepSeekV41TextConfig::default();
        let selection =
            choose_residency(&cfg, 261_133_172_736u64, 8192, None, true).unwrap();
        let original = selection.plan.clone();

        let mut plan = original.clone();
        let empty = bf_offload::ResidencyProfile::new("test-model");
        assert!(!apply_profile_capacities(&mut plan, &empty));
        assert_eq!(plan, original);

        let mut mismatched = bf_offload::ResidencyProfile::new("test-model");
        mismatched.layer_capacities = vec![384; original.num_layers - 1];
        assert!(!apply_profile_capacities(&mut plan, &mismatched));
        assert_eq!(plan, original);
    }
}
