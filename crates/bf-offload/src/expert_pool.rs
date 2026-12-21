//! Static-arena MoE expert slot pool for SSD-offloaded checkpoints.
//!
//! Provides exact MXFP4 + packed 3-bit E8M0 byte-size calculators, UMA residency
//! planning, a pure-Rust deterministic CLOCK/LFU slot allocator with dynamic peer
//! lending, persistent residency profiles, and a Metal buffer pool that streams
//! expert weights through `MTLIOCommandQueue` while packing raw E8M0 scales on the
//! host.

use crate::{OffloadError, Result};
use bf_metal::{Buffer, Device, IoCommandQueue, IoFileHandle, IoLoadOp, SharedEvent};
use bf_weights::{FileByteRange, SafetensorsStore};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// Default number of persistent worker threads used for parallel expert `pread`s.
const DEFAULT_EXPERT_IO_WORKERS: usize = 24;
/// Upper clamp for the configurable expert I/O worker count.
const EXPERT_IO_WORKERS_MAX: usize = 64;
/// Environment variable overriding the expert I/O worker count.
const EXPERT_IO_WORKERS_ENV: &str = "BF_EXPERT_IO_WORKERS";
/// Maximum miss count per decode layer for which raw expert weight reads are
/// sub-chunked into `<= DECODE_IO_MAX_CHUNK_BYTES` jobs to saturate all 24
/// NVMe worker threads.
const DECODE_IO_SPLIT_MAX_MISSES: usize = 6;
/// Maximum number of experts fetched per wave during bulk warming.
const WARM_CHUNK_EXPERTS: usize = 64;
/// Maximum raw weight bytes per I/O job when splitting a small decode-miss
/// batch across the persistent worker pool. 2 MiB is a multiple of the 16 KiB
/// `F_NOCACHE` direct-DMA alignment granularity.
pub(crate) const DECODE_IO_MAX_CHUNK_BYTES: usize = 2 * 1024 * 1024;
/// Alignment granularity preserved across split raw weight chunks.
pub(crate) const DECODE_IO_ALIGN_BYTES: usize = 16 * 1024;
const _: () = assert!(DECODE_IO_MAX_CHUNK_BYTES % DECODE_IO_ALIGN_BYTES == 0);
/// Exponential-decay LFU half-life, measured in layer forward updates.
const EVICTION_HALF_LIFE: f64 = 64.0;
/// Per-update exponential decay rate for expert use counts.
const DECAY_RATE: f64 = std::f64::consts::LN_2 / EVICTION_HALF_LIFE;

fn resolve_expert_io_workers(raw: Option<&str>) -> usize {
    match raw.and_then(|value| value.trim().parse::<usize>().ok()) {
        Some(workers) => workers.clamp(1, EXPERT_IO_WORKERS_MAX),
        None => DEFAULT_EXPERT_IO_WORKERS,
    }
}

fn expert_io_workers() -> usize {
    let raw = std::env::var(EXPERT_IO_WORKERS_ENV).ok();
    resolve_expert_io_workers(raw.as_deref())
}

thread_local! {
    /// Reusable per-worker scratch buffer for raw E8M0 scale rows.
    static SCALE_SCRATCH: RefCell<Vec<u8>> = RefCell::new(Vec::new());
}

// ---------------------------------------------------------------------------
// Layout math
// ---------------------------------------------------------------------------

/// Dimensions for one layer's routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertLayout {
    pub num_experts: usize,
    /// Hidden size (`dim`, e.g. 5120).
    pub dim: usize,
    /// MoE intermediate size (`inter_dim`, e.g. 2304).
    pub inter_dim: usize,
    /// Whether routed-expert E8M0 scales are stored losslessly packed at 3 bits.
    pub use_packed_scales: bool,
}

impl ExpertLayout {
    /// Construct and validate an expert layout.
    pub fn new(
        num_experts: usize,
        dim: usize,
        inter_dim: usize,
        use_packed_scales: bool,
    ) -> Result<Self> {
        let layout = Self {
            num_experts,
            dim,
            inter_dim,
            use_packed_scales,
        };
        layout.validate()?;
        Ok(layout)
    }

    /// Validate divisibility and index-range requirements.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 || self.inter_dim == 0 {
            return Err(OffloadError::InvalidArgument(format!(
                "expert layout dim and inter_dim must be non-zero, got dim={} inter_dim={}",
                self.dim, self.inter_dim
            )));
        }
        if self.dim % 32 != 0 || self.inter_dim % 32 != 0 {
            return Err(OffloadError::InvalidArgument(format!(
                "MXFP4 group size 32 requires dim and inter_dim multiples of 32, got dim={} inter_dim={}",
                self.dim, self.inter_dim
            )));
        }
        if self.use_packed_scales {
            if (self.dim / 32) % 8 != 0 || (self.inter_dim / 32) % 8 != 0 {
                return Err(OffloadError::InvalidArgument(format!(
                    "3-bit packed scales require (cols/32) % 8 == 0, got dim/32={} inter_dim/32={}",
                    self.dim / 32,
                    self.inter_dim / 32
                )));
            }
        }
        if self.num_experts > u16::MAX as usize + 1 {
            return Err(OffloadError::InvalidArgument(format!(
                "num_experts {} exceeds u16 expert id space",
                self.num_experts
            )));
        }
        Ok(())
    }

    /// Raw (unpacked) E8M0 scale bytes for an `[rows, cols]` MXFP4 projection.
    pub fn raw_scale_bytes(rows: usize, cols: usize) -> usize {
        rows * (cols / 32)
    }

    /// Lossless 3-bit packed E8M0 scale bytes for an `[rows, cols]` projection.
    pub fn packed_scale_bytes(rows: usize, cols: usize) -> usize {
        let groups = cols / 32;
        rows * (1 + 3 * groups / 8)
    }

    /// MXFP4 bytes for `w1` (`[inter_dim, dim]`, U32 `[inter_dim, dim/8]`).
    pub fn w1_weight_bytes(&self) -> usize {
        self.inter_dim * (self.dim / 8) * 4
    }

    /// MXFP4 bytes for `w3` (`[inter_dim, dim]`, U32 `[inter_dim, dim/8]`).
    pub fn w3_weight_bytes(&self) -> usize {
        self.w1_weight_bytes()
    }

    /// MXFP4 bytes for `w2` (`[dim, inter_dim]`, U32 `[dim, inter_dim/8]`).
    pub fn w2_weight_bytes(&self) -> usize {
        self.dim * (self.inter_dim / 8) * 4
    }

    /// Raw E8M0 scale bytes for `w1`.
    pub fn w1_scale_raw_bytes(&self) -> usize {
        Self::raw_scale_bytes(self.inter_dim, self.dim)
    }

    /// Raw E8M0 scale bytes for `w3`.
    pub fn w3_scale_raw_bytes(&self) -> usize {
        self.w1_scale_raw_bytes()
    }

    /// Raw E8M0 scale bytes for `w2`.
    pub fn w2_scale_raw_bytes(&self) -> usize {
        Self::raw_scale_bytes(self.dim, self.inter_dim)
    }

    /// Stored E8M0 scale bytes for `w1` (packed or raw).
    pub fn w1_scale_bytes(&self) -> usize {
        if self.use_packed_scales {
            Self::packed_scale_bytes(self.inter_dim, self.dim)
        } else {
            self.w1_scale_raw_bytes()
        }
    }

    /// Stored E8M0 scale bytes for `w3` (packed or raw).
    pub fn w3_scale_bytes(&self) -> usize {
        self.w1_scale_bytes()
    }

    /// Stored E8M0 scale bytes for `w2` (packed or raw).
    pub fn w2_scale_bytes(&self) -> usize {
        if self.use_packed_scales {
            Self::packed_scale_bytes(self.dim, self.inter_dim)
        } else {
            self.w2_scale_raw_bytes()
        }
    }

    /// Total bytes for one expert: all three weights and all three scale tensors.
    pub fn bytes_per_expert(&self) -> usize {
        self.w1_weight_bytes()
            + self.w3_weight_bytes()
            + self.w2_weight_bytes()
            + self.w1_scale_bytes()
            + self.w3_scale_bytes()
            + self.w2_scale_bytes()
    }
}

// ---------------------------------------------------------------------------
// UMA residency planning
// ---------------------------------------------------------------------------

/// Breakdown of the UMA budget subtracted before sizing expert slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    pub total_bytes: u64,
    pub pinned_non_expert_bytes: u64,
    pub kv_prefix_cache_bytes: u64,
    pub scratch_arena_bytes: u64,
    pub os_safety_margin_bytes: u64,
}

impl MemoryBudget {
    /// Bytes left for routed-expert slots after all pinned reservations.
    pub fn available_expert_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(
            self.pinned_non_expert_bytes
                .saturating_add(self.kv_prefix_cache_bytes)
                .saturating_add(self.scratch_arena_bytes)
                .saturating_add(self.os_safety_margin_bytes),
        )
    }
}

/// Per-layer slot capacity plan derived from a UMA memory budget.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidencyPlan {
    pub num_layers: usize,
    pub num_experts: usize,
    pub bytes_per_expert: usize,
    pub available_expert_bytes: u64,
    /// Uniform slot capacity per layer, clamped to `num_experts`.
    pub slot_capacity: usize,
    /// Per-layer capacities (uniform today, retained for heterogeneous plans).
    pub layer_capacities: Vec<usize>,
    pub total_slot_bytes: u64,
    pub resident_experts: usize,
    pub total_experts: usize,
    pub residency_fraction: f64,
}

impl ResidencyPlan {
    /// Compute a plan from a full UMA memory budget.
    pub fn compute(num_layers: usize, layout: &ExpertLayout, budget: &MemoryBudget) -> Self {
        Self::from_available_expert_bytes(
            num_layers,
            layout,
            budget.available_expert_bytes(),
        )
    }

    /// Compute a plan from bytes already reserved for routed experts.
    pub fn from_available_expert_bytes(
        num_layers: usize,
        layout: &ExpertLayout,
        available_expert_bytes: u64,
    ) -> Self {
        let bytes_per_expert = layout.bytes_per_expert();
        let slot_capacity = if num_layers == 0 || bytes_per_expert == 0 {
            0
        } else {
            let per_layer_budget = available_expert_bytes / num_layers as u64;
            let cap = (per_layer_budget / bytes_per_expert as u64) as usize;
            cap.min(layout.num_experts)
        };
        let layer_capacities = vec![slot_capacity; num_layers];
        let resident_experts = slot_capacity.saturating_mul(num_layers);
        let total_experts = layout.num_experts.saturating_mul(num_layers);
        let residency_fraction = if total_experts == 0 {
            0.0
        } else {
            resident_experts as f64 / total_experts as f64
        };
        let total_slot_bytes =
            (resident_experts as u64).saturating_mul(bytes_per_expert as u64);
        Self {
            num_layers,
            num_experts: layout.num_experts,
            bytes_per_expert,
            available_expert_bytes,
            slot_capacity,
            layer_capacities,
            total_slot_bytes,
            resident_experts,
            total_experts,
            residency_fraction,
        }
    }

    /// Slot capacity for `layer_idx`, falling back to the uniform baseline when
    /// the per-layer vector is absent or shorter than the layer count.
    pub fn capacity_for_layer(&self, layer_idx: usize) -> usize {
        self.layer_capacities
            .get(layer_idx)
            .copied()
            .unwrap_or(self.slot_capacity)
    }

    /// Return a zero-net-RAM copy of this plan that tilts expert slots from the
    /// decoder half (`ced_mid..num_layers`) toward the CED encoder half
    /// (`0..ced_mid`).
    ///
    /// Each encoder layer gains up to `tilt_slots` slots while each decoder
    /// layer donates up to `tilt_slots`, with every capacity clamped to
    /// `[min_floor, num_experts]` where
    /// `min_floor = (num_experts / 2).min(slot_capacity)`. The exact total
    /// number of resident slots (`sum(layer_capacities)`) is preserved, so
    /// `total_slot_bytes` and the mean `slot_capacity` baseline are unchanged.
    pub fn with_ced_encoder_tilt(mut self, ced_mid: usize, tilt_slots: usize) -> Self {
        if self.num_layers < 4
            || ced_mid == 0
            || ced_mid >= self.num_layers
            || self.slot_capacity >= self.num_experts
            || tilt_slots == 0
        {
            return self;
        }

        let min_floor = (self.num_experts / 2).min(self.slot_capacity);
        let mut caps = if self.layer_capacities.len() == self.num_layers {
            self.layer_capacities.clone()
        } else {
            vec![self.slot_capacity; self.num_layers]
        };
        let total: usize = caps.iter().sum();
        let decoder_count = self.num_layers - ced_mid;

        let mut encoder_budget: Vec<usize> = (0..ced_mid)
            .map(|i| tilt_slots.min(self.num_experts.saturating_sub(caps[i])))
            .collect();
        let mut donor_budget: Vec<usize> = (ced_mid..self.num_layers)
            .map(|i| tilt_slots.min(caps[i].saturating_sub(min_floor)))
            .collect();

        // Transfer one slot at a time round-robin over encoders and donors so
        // every layer moves as evenly as possible while honoring the per-layer
        // tilt and clamp bounds.
        let mut donor_cursor = 0usize;
        loop {
            let mut progressed = false;
            for (encoder, budget) in encoder_budget.iter_mut().enumerate() {
                if *budget == 0 {
                    continue;
                }
                let donor = (0..decoder_count)
                    .map(|step| (donor_cursor + step) % decoder_count)
                    .find(|&d| donor_budget[d] > 0);
                let Some(d) = donor else {
                    break;
                };
                caps[encoder] += 1;
                caps[ced_mid + d] -= 1;
                *budget -= 1;
                donor_budget[d] -= 1;
                donor_cursor = (d + 1) % decoder_count;
                progressed = true;
            }
            if !progressed {
                break;
            }
        }

        debug_assert_eq!(caps.iter().sum::<usize>(), total);
        self.layer_capacities = caps;
        self.resident_experts = total;
        self.total_slot_bytes = (total as u64).saturating_mul(self.bytes_per_expert as u64);
        self.residency_fraction = if self.total_experts == 0 {
            0.0
        } else {
            total as f64 / self.total_experts as f64
        };
        self
    }
}

/// Rebalance per-layer expert slot capacities across layers using observed
/// layer miss counts, preserving the exact total slot count (zero net RAM).
///
/// Up to `max_shift_per_cycle` slots move from the lowest-miss donor layers
/// (`cap > floor`) to the highest-miss receiver layers (`cap < num_experts`).
/// Ties break deterministically by lower layer index. No slots move when the
/// highest-miss receiver does not out-miss the lowest-miss donor.
///
/// Uses a balanced floor `min_floor.max((num_experts / 2).min(avg_cap))`
/// symmetrically across all layers (no encoder-half floor bias) so
/// `residency.json` rebalances purely by observed miss demand without
/// starving decoder layers.
pub fn rebalance_layer_capacities(
    current_caps: &[usize],
    layer_misses: &[u64],
    num_experts: usize,
    min_floor: usize,
    max_shift_per_cycle: usize,
) -> Vec<usize> {
    rebalance_layer_capacities_bounded(
        current_caps,
        layer_misses,
        num_experts,
        min_floor,
        max_shift_per_cycle,
        max_shift_per_cycle,
    )
}

/// Core zero-net-RAM capacity rebalancer enforcing both a per-layer shift cap
/// (`max_shift_per_layer`) and a total cross-layer shift cap
/// (`max_total_moved`).
fn rebalance_layer_capacities_bounded(
    current_caps: &[usize],
    layer_misses: &[u64],
    num_experts: usize,
    min_floor: usize,
    max_shift_per_layer: usize,
    max_total_moved: usize,
) -> Vec<usize> {
    let mut caps = current_caps.to_vec();
    if caps.is_empty() || max_shift_per_layer == 0 || max_total_moved == 0 {
        return caps;
    }
    let misses = |layer: usize| layer_misses.get(layer).copied().unwrap_or(0);
    let num_layers = caps.len();
    let total_slots: usize = caps.iter().sum();
    let avg_cap = total_slots / num_layers;
    let donor_floor = min_floor.max((num_experts / 2).min(avg_cap));

    for _ in 0..max_total_moved {
        let mut receiver: Option<(usize, u64)> = None;
        for (layer, &cap) in caps.iter().enumerate() {
            if cap >= num_experts
                || cap >= current_caps[layer].saturating_add(max_shift_per_layer)
            {
                continue;
            }
            let miss = misses(layer);
            let better = match receiver {
                None => true,
                Some((best_layer, best_miss)) => {
                    miss > best_miss || (miss == best_miss && layer < best_layer)
                }
            };
            if better {
                receiver = Some((layer, miss));
            }
        }
        let Some((receiver_layer, receiver_miss)) = receiver else {
            break;
        };

        let mut donor: Option<(usize, u64)> = None;
        for (layer, &cap) in caps.iter().enumerate() {
            if layer == receiver_layer
                || cap <= donor_floor
                || cap <= current_caps[layer].saturating_sub(max_shift_per_layer)
            {
                continue;
            }
            let miss = misses(layer);
            let better = match donor {
                None => true,
                Some((best_layer, best_miss)) => {
                    miss < best_miss || (miss == best_miss && layer < best_layer)
                }
            };
            if better {
                donor = Some((layer, miss));
            }
        }
        let Some((donor_layer, donor_miss)) = donor else {
            break;
        };
        if receiver_miss <= donor_miss {
            break;
        }
        caps[receiver_layer] += 1;
        caps[donor_layer] -= 1;
    }
    caps
}

/// Default interval between live online expert residency rebalances.
pub const DEFAULT_LIVE_REBALANCE_INTERVAL_SECS: u64 = 60;
/// Default maximum slots a single layer may gain or donate per rebalance cycle.
pub const DEFAULT_LIVE_REBALANCE_MAX_SHIFT: usize = 16;
/// Default maximum total slots shifted across all layers per rebalance cycle.
pub const DEFAULT_LIVE_REBALANCE_MAX_TOTAL_MOVED: usize = 96;
/// Default minimum total decode misses in the window before rebalancing.
pub const DEFAULT_LIVE_REBALANCE_MIN_MISSES: u64 = 128;

/// Default minimum resident expert slots retained per layer when lending
/// expert RAM to a co-resident model. Well above `top_k = 8` and speculative
/// verify unions so the model remains usable while memory is lent.
pub const DEFAULT_LEND_MIN_SLOTS_PER_LAYER: usize = 32;

/// Compute balanced post-shrink per-layer capacities to free at least
/// `bytes_to_free` bytes of expert RAM while respecting `min_floor_per_layer`.
///
/// Computes `slots_to_free = ceil(bytes_to_free / bytes_per_expert)` and trims
/// slots from the highest-capacity layers downward (water-filling) so layers
/// stay balanced and no layer drops below `min_floor_per_layer.min(cap)`.
pub fn compute_lend_shrink_capacities(
    current_caps: &[usize],
    bytes_to_free: u64,
    bytes_per_expert: usize,
    min_floor_per_layer: usize,
) -> Vec<usize> {
    let mut caps = current_caps.to_vec();
    if caps.is_empty() || bytes_to_free == 0 || bytes_per_expert == 0 {
        return caps;
    }
    let slots_to_free = bytes_to_free.div_ceil(bytes_per_expert as u64);
    let floors: Vec<usize> = caps.iter().map(|&c| min_floor_per_layer.min(c)).collect();
    let total_slack: u128 = caps
        .iter()
        .zip(floors.iter())
        .map(|(&c, &f)| c.saturating_sub(f) as u128)
        .sum();
    if (slots_to_free as u128) >= total_slack {
        return floors;
    }

    let mut remaining = slots_to_free;
    let mut eligible = Vec::with_capacity(caps.len());
    while remaining > 0 {
        let mut max_cap = 0usize;
        for (&cap, &floor) in caps.iter().zip(floors.iter()) {
            if cap > floor && cap > max_cap {
                max_cap = cap;
            }
        }
        if max_cap == 0 {
            break;
        }
        eligible.clear();
        let mut next_level = min_floor_per_layer;
        for (idx, (&cap, &floor)) in caps.iter().zip(floors.iter()).enumerate() {
            if cap == max_cap && cap > floor {
                eligible.push(idx);
            } else if cap < max_cap && cap > next_level {
                next_level = cap;
            }
        }
        if eligible.is_empty() {
            break;
        }
        let band_drop = max_cap - next_level;
        let count = eligible.len() as u64;
        let band_total = count.saturating_mul(band_drop as u64);
        if remaining >= band_total {
            for &idx in &eligible {
                caps[idx] -= band_drop;
            }
            remaining -= band_total;
        } else {
            let per_layer = (remaining / count) as usize;
            let extra = (remaining % count) as usize;
            for (rank, &idx) in eligible.iter().enumerate() {
                caps[idx] -= per_layer + usize::from(rank < extra);
            }
            remaining = 0;
        }
    }
    caps
}

/// Concentrated few-layer lending planner: trims the minimum number of layers
/// (scanning from the highest-index layers downward) down to
/// `min_floor_per_layer` until `ceil(bytes_to_free / bytes_per_expert)` slots
/// are freed.
///
/// Compared to uniform trimming across all 40 layers (which reallocates and
/// copies ~186 GiB on lend and ~212 GiB on restore just to lend 26 GiB),
/// concentrated lending touches only ~6 layers (~5 GiB alloc on lend, ~32 GiB
/// on restore) — ~11x less memory churn and ~10x faster while leaving 34/40
/// layers completely untouched at full residency.
pub fn compute_lend_shrink_capacities_concentrated(
    current_caps: &[usize],
    bytes_to_free: u64,
    bytes_per_expert: usize,
    min_floor_per_layer: usize,
) -> Vec<usize> {
    let mut caps = current_caps.to_vec();
    if caps.is_empty() || bytes_to_free == 0 || bytes_per_expert == 0 {
        return caps;
    }
    let mut remaining = bytes_to_free.div_ceil(bytes_per_expert as u64);
    for cap in caps.iter_mut().rev() {
        if remaining == 0 {
            break;
        }
        let floor = min_floor_per_layer.min(*cap);
        let slack = cap.saturating_sub(floor) as u64;
        if slack == 0 {
            continue;
        }
        let take = remaining.min(slack) as usize;
        *cap -= take;
        remaining -= take as u64;
    }
    caps
}

/// Incremental restore planner reversing
/// [`compute_lend_shrink_capacities_concentrated`]: grows shrunk layers from
/// the lowest shrunk index upward until `ceil(bytes_to_restore / bytes_per_expert)`
/// slots are restored, without exceeding `full_caps[i]`.
///
/// When `bytes_to_restore == u64::MAX`, returns `full_caps.to_vec()`.
pub fn compute_restore_capacities(
    current_caps: &[usize],
    full_caps: &[usize],
    bytes_to_restore: u64,
    bytes_per_expert: usize,
) -> Vec<usize> {
    if bytes_to_restore == u64::MAX {
        return full_caps.to_vec();
    }
    let mut caps = current_caps.to_vec();
    if caps.is_empty() || bytes_to_restore == 0 || bytes_per_expert == 0 {
        return caps;
    }
    let mut remaining = bytes_to_restore.div_ceil(bytes_per_expert as u64);
    for (i, cap) in caps.iter_mut().enumerate() {
        if remaining == 0 {
            break;
        }
        let Some(&full) = full_caps.get(i) else {
            continue;
        };
        let deficit = full.saturating_sub(*cap) as u64;
        if deficit == 0 {
            continue;
        }
        let give = remaining.min(deficit) as usize;
        *cap += give;
        remaining -= give as u64;
    }
    caps
}

/// Configuration for [`LiveRebalanceController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveRebalanceConfig {
    /// Master enable switch (`BF_LIVE_REBALANCE=1` opts in; default OFF on
    /// monolithic expert pools so transient resize allocations cannot trigger
    /// macOS VM compressor thrashing near 100% UMA utilization — learned
    /// per-layer capacities are still persisted to `residency.json` on exit).
    pub enabled: bool,
    /// Minimum elapsed time between rebalance cycles (`BF_LIVE_REBALANCE_INTERVAL_SECS`, default 60s).
    pub interval: Duration,
    /// Maximum slots any single layer may gain or donate per cycle (`BF_LIVE_REBALANCE_MAX_SHIFT`, default 16).
    pub max_shift: usize,
    /// Maximum total slots shifted across all layers per cycle (`BF_LIVE_REBALANCE_MAX_TOTAL_MOVED`, default 96).
    pub max_total_moved: usize,
    /// Minimum total misses in the measurement window before rebalancing (`BF_LIVE_REBALANCE_MIN_MISSES`, default 128).
    pub min_misses: u64,
}

impl Default for LiveRebalanceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            interval: Duration::from_secs(DEFAULT_LIVE_REBALANCE_INTERVAL_SECS),
            max_shift: DEFAULT_LIVE_REBALANCE_MAX_SHIFT,
            max_total_moved: DEFAULT_LIVE_REBALANCE_MAX_TOTAL_MOVED,
            min_misses: DEFAULT_LIVE_REBALANCE_MIN_MISSES,
        }
    }
}

fn parse_live_rebalance_enabled(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v.eq_ignore_ascii_case("1")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
            || v.eq_ignore_ascii_case("on")
    })
}

impl LiveRebalanceConfig {
    /// Load live rebalance configuration from environment variables, falling
    /// back to defaults for unset or unparseable values.
    pub fn from_env() -> Self {
        Self::from_env_lookup(|key| std::env::var(key).ok())
    }

    fn from_env_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let defaults = Self::default();
        let enabled = parse_live_rebalance_enabled(get("BF_LIVE_REBALANCE").as_deref());
        let interval_secs = get("BF_LIVE_REBALANCE_INTERVAL_SECS")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_LIVE_REBALANCE_INTERVAL_SECS);
        let max_shift = get("BF_LIVE_REBALANCE_MAX_SHIFT")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(defaults.max_shift);
        let max_total_moved = get("BF_LIVE_REBALANCE_MAX_TOTAL_MOVED")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(defaults.max_total_moved);
        let min_misses = get("BF_LIVE_REBALANCE_MIN_MISSES")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(defaults.min_misses);
        Self {
            enabled,
            interval: Duration::from_secs(interval_secs),
            max_shift,
            max_total_moved,
            min_misses,
        }
    }
}

/// Donor-first zero-net-RAM live rebalance execution plan produced by
/// [`LiveRebalanceController::plan_rebalance`].
///
/// Callers MUST resize all [`Self::donors`] BEFORE resizing any
/// [`Self::recipients`] so donor Metal buffers are shrunk and released before
/// recipient buffers allocate additional unified memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveRebalancePlan {
    /// Donor layers to shrink first: `(layer_idx, new_capacity)`.
    pub donors: Vec<(usize, usize)>,
    /// Recipient layers to grow second: `(layer_idx, new_capacity)`.
    pub recipients: Vec<(usize, usize)>,
    /// Complete post-rebalance per-layer capacity vector.
    pub next_capacities: Vec<usize>,
    /// Total slots shifted (`sum(donor shrinks) == sum(recipient grows)`).
    pub total_moved: usize,
    /// Total decode misses observed during the window that triggered this plan.
    pub window_misses: u64,
}

/// Periodic zero-net-RAM online expert residency rebalancer.
///
/// Tracks the previous rebalance timestamp and cumulative per-layer miss
/// baseline so each rebalance window measures only recent misses since the
/// last rebalance, allowing capacities to adapt rapidly across domain shifts.
#[derive(Debug, Clone)]
pub struct LiveRebalanceController {
    config: LiveRebalanceConfig,
    last_rebalance: Instant,
    prev_layer_misses: Vec<u64>,
}

impl LiveRebalanceController {
    /// Construct a controller with the given configuration starting at `Instant::now()`.
    pub fn new(config: LiveRebalanceConfig) -> Self {
        Self::new_at(config, Instant::now())
    }

    /// Construct a controller configured from environment variables.
    pub fn from_env() -> Self {
        Self::new(LiveRebalanceConfig::from_env())
    }

    /// Construct a controller anchored at an explicit timestamp `now` (useful
    /// for deterministic unit tests without sleeping).
    pub fn new_at(config: LiveRebalanceConfig, now: Instant) -> Self {
        Self {
            config,
            last_rebalance: now,
            prev_layer_misses: Vec::new(),
        }
    }

    pub fn config(&self) -> &LiveRebalanceConfig {
        &self.config
    }

    pub fn last_rebalance(&self) -> Instant {
        self.last_rebalance
    }

    pub fn prev_layer_misses(&self) -> &[u64] {
        &self.prev_layer_misses
    }

    /// Evaluate whether a live rebalance should run now and, if so, return a
    /// donor-first zero-net-RAM [`LiveRebalancePlan`].
    pub fn plan_rebalance(
        &mut self,
        current_caps: &[usize],
        cumulative_layer_misses: &[u64],
        total_experts: usize,
        min_cap: usize,
    ) -> Option<LiveRebalancePlan> {
        self.plan_rebalance_at(
            Instant::now(),
            current_caps,
            cumulative_layer_misses,
            total_experts,
            min_cap,
        )
    }

    /// Deterministic variant of [`Self::plan_rebalance`] using caller-supplied
    /// monotonic timestamp `now`.
    pub fn plan_rebalance_at(
        &mut self,
        now: Instant,
        current_caps: &[usize],
        cumulative_layer_misses: &[u64],
        total_experts: usize,
        min_cap: usize,
    ) -> Option<LiveRebalancePlan> {
        if !self.config.enabled {
            return None;
        }
        let num_layers = current_caps.len();
        if num_layers < 2
            || total_experts == 0
            || self.config.max_shift == 0
            || self.config.max_total_moved == 0
        {
            return None;
        }
        // Automatically a no-op when every layer is already 100% resident
        // (e.g. 2x M5 Ultra where all 384/384 experts fit in UMA).
        if !current_caps.iter().any(|&cap| cap < total_experts) {
            return None;
        }
        if now.saturating_duration_since(self.last_rebalance) < self.config.interval {
            return None;
        }

        let mut window_misses = Vec::with_capacity(num_layers);
        let mut window_misses_sum = 0u64;
        for layer in 0..num_layers {
            let cum = cumulative_layer_misses.get(layer).copied().unwrap_or(0);
            let prev = self.prev_layer_misses.get(layer).copied().unwrap_or(0);
            let delta = cum.saturating_sub(prev);
            window_misses.push(delta);
            window_misses_sum = window_misses_sum.saturating_add(delta);
        }
        if window_misses_sum < self.config.min_misses {
            return None;
        }

        let next_capacities = rebalance_layer_capacities_bounded(
            current_caps,
            &window_misses,
            total_experts,
            min_cap,
            self.config.max_shift,
            self.config.max_total_moved,
        );

        let mut donors = Vec::new();
        let mut recipients = Vec::new();
        let mut donated_total = 0usize;
        let mut received_total = 0usize;
        for (layer, (&old_cap, &new_cap)) in current_caps
            .iter()
            .zip(next_capacities.iter())
            .enumerate()
        {
            if new_cap < old_cap {
                donors.push((layer, new_cap));
                donated_total += old_cap - new_cap;
            } else if new_cap > old_cap {
                recipients.push((layer, new_cap));
                received_total += new_cap - old_cap;
            }
        }
        debug_assert_eq!(donated_total, received_total);
        debug_assert_eq!(
            next_capacities.iter().sum::<usize>(),
            current_caps.iter().sum::<usize>()
        );
        if donors.is_empty() || recipients.is_empty() {
            return None;
        }

        self.last_rebalance = now;
        self.prev_layer_misses = (0..num_layers)
            .map(|layer| cumulative_layer_misses.get(layer).copied().unwrap_or(0))
            .collect();

        Some(LiveRebalancePlan {
            donors,
            recipients,
            next_capacities,
            total_moved: donated_total,
            window_misses: window_misses_sum,
        })
    }
}

// ---------------------------------------------------------------------------
// Deterministic slot table
// ---------------------------------------------------------------------------

/// One miss planned by [`SlotTable::resolve_or_plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissSlot {
    pub expert_id: u16,
    pub target_slot: u16,
    pub evicted_expert: Option<u16>,
}

/// Resolution of a batch of routed expert ids against the slot table.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolvePlan {
    /// `(expert_id, slot_idx)` pairs already resident in the table.
    pub hits: Vec<(u16, u16)>,
    /// Experts that must be fetched into `target_slot`, possibly evicting an
    /// expert not needed by this same batch.
    pub misses: Vec<MissSlot>,
}

/// Admission-filtered resolution of a decode batch against the slot table.
///
/// `hits` are resident experts protected from eviction, `admitted_misses` are
/// non-resident experts assigned a resident slot (possibly evicting a cold or
/// previously-probation-seen victim), and `probation_misses` are 1st-hit cold
/// misses routed to the shared TinyLFU probation bank with ZERO resident
/// eviction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdmissionResolvePlan {
    /// Resident experts requested by this batch (never evicted by this plan).
    pub hits: Vec<u16>,
    /// Non-resident experts admitted into resident slots.
    pub admitted_misses: Vec<MissSlot>,
    /// Non-resident experts routed to the decode probation bank.
    pub probation_misses: Vec<u16>,
    /// Non-resident experts that could not be admitted or routed to the
    /// probation bank because every resident slot is a protected hit and the
    /// `max_probation` cap is already full. Callers must surface an explicit
    /// error instead of overflowing the fixed-size probation bank.
    pub overflow_misses: Vec<u16>,
}

/// Plan describing how slots and experts move during [`SlotTable::resize_capacity`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResizeSlotPlan {
    pub old_capacity: usize,
    pub new_capacity: usize,
    /// Surviving resident experts and their slot remapping:
    /// `(old_slot, new_slot, expert_id)`.
    pub kept_slot_moves: Vec<(u16, u16, u16)>,
    /// Resident experts evicted when shrinking below the current resident count.
    pub evicted_experts: Vec<u16>,
    /// Non-resident/probation experts promoted into newly added slots when
    /// growing: `(new_slot, expert_id)`.
    pub promoted_experts: Vec<(u16, u16)>,
}

/// Opaque snapshot of a [`SlotTable`]'s full allocation and metadata state.
///
/// Used to make miss resolution transactional: snapshot the table before
/// planning misses, and roll back to the snapshot if the subsequent I/O or
/// scale loading fails so an unfetched expert is never left marked resident.
#[derive(Debug, Clone)]
pub struct SlotTableSnapshot {
    table: SlotTable,
}

/// Pure-Rust deterministic insertion-protected exponential-decay LFU slot
/// allocator.
///
/// Slot indices are stable while resident. `resolve_or_plan` never evicts an
/// expert that is also requested by the same batch (provided the batch's unique
/// expert count fits in `active_capacity` and enough unpinned slots exist).
/// Victim selection ranks eligible slots by lowest exponentially-decayed use
/// count (`EVICTION_HALF_LIFE` layer updates), breaking ties by oldest
/// `last_used` and then slot index. Newly fetched speculative experts have a
/// decayed count of one, so they cannot immediately cannibalize older hot
/// residents while stale hotness naturally ages out.
#[derive(Debug, Clone)]
pub struct SlotTable {
    /// `expert_id -> Option<slot_idx>`.
    pub expert_to_slot: Vec<Option<u16>>,
    /// `slot_idx -> Option<expert_id>`.
    pub slot_to_expert: Vec<Option<u16>>,
    /// Per-slot pin flag (pinned slots are preferred against eviction).
    pub pinned: Vec<bool>,
    /// Per-slot decaying access count (frequency estimate / profile ranking).
    pub hits: Vec<u32>,
    /// Per-slot monotonic access timestamp for LRU ordering.
    pub last_used: Vec<u64>,
    /// Number of currently usable slots (`<= max_capacity`).
    pub active_capacity: usize,
    /// Maximum number of slots owned by this table.
    pub max_capacity: usize,
    /// CLOCK hand retained for deterministic fallback ordering.
    pub clock_cursor: usize,
    /// Per-slot CLOCK reference bit.
    pub referenced: Vec<bool>,
    /// Monotonic layer-update clock driving exponential-decay LFU.
    pub update_clock: u64,
    /// Per-expert exponential-decay use counter `(count, last_clock)`.
    pub decayed_uses: Vec<(f64, u64)>,
    /// Per-expert last layer-update clock at which a probation miss was seen.
    last_miss_clock: Vec<Option<u64>>,
    /// Monotonic touch counter driving deterministic `last_used` ordering.
    touch_seq: u64,
    num_experts: usize,
}

impl SlotTable {
    /// Create a table for `num_experts` expert ids with at most `max_capacity`
    /// resident slots. `active_capacity` starts at `max_capacity`.
    pub fn new(num_experts: usize, max_capacity: usize) -> Self {
        let max_capacity = max_capacity.min(num_experts);
        Self {
            expert_to_slot: vec![None; num_experts],
            slot_to_expert: vec![None; max_capacity],
            pinned: vec![false; max_capacity],
            hits: vec![0; max_capacity],
            last_used: vec![0; max_capacity],
            active_capacity: max_capacity,
            max_capacity,
            clock_cursor: 0,
            referenced: vec![false; max_capacity],
            update_clock: 0,
            decayed_uses: vec![(0.0, 0); num_experts],
            last_miss_clock: vec![None; num_experts],
            touch_seq: 0,
            num_experts,
        }
    }

    /// Advance the monotonic per-access timestamp used for deterministic LRU
    /// tie-breaking.
    fn bump_touch(&mut self) {
        self.touch_seq = self.touch_seq.wrapping_add(1);
    }

    /// Record one use of `expert` at layer-update clock `now`, exponentially
    /// decaying its previous count over the elapsed clock delta.
    fn record_expert_use(&mut self, expert: usize, now: u64) {
        if let Some(entry) = self.decayed_uses.get_mut(expert) {
            let (count, then) = *entry;
            let dt = now.saturating_sub(then) as f64;
            let decayed = if count > 0.0 {
                count * (-DECAY_RATE * dt).exp()
            } else {
                0.0
            };
            *entry = (decayed + 1.0, now);
        }
    }

    /// Current exponentially-decayed frequency ordering key for `expert`.
    ///
    /// `ln(count * exp(-DECAY_RATE * (now - then)))` equals
    /// `ln(count) + DECAY_RATE * then - DECAY_RATE * now`; the final term is
    /// identical for every candidate at a fixed `now`, so
    /// `ln(count) + DECAY_RATE * then` preserves the exact current ordering in
    /// O(1) without touching non-accessed experts.
    pub fn expert_hotness(&self, expert: usize) -> f64 {
        let Some(&(count, then)) = self.decayed_uses.get(expert) else {
            return f64::NEG_INFINITY;
        };
        if count <= 0.0 {
            return f64::NEG_INFINITY;
        }
        count.ln() + DECAY_RATE * (then as f64)
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn max_capacity(&self) -> usize {
        self.max_capacity
    }

    pub fn active_capacity(&self) -> usize {
        self.active_capacity
    }

    /// Capture a full snapshot of this slot table for transactional rollback.
    pub fn snapshot(&self) -> SlotTableSnapshot {
        SlotTableSnapshot {
            table: self.clone(),
        }
    }

    /// Restore this slot table to the state captured in `snapshot`.
    pub fn rollback_to(&mut self, snapshot: &SlotTableSnapshot) {
        self.clone_from(&snapshot.table);
    }

    /// Current slot for `expert_id`, if resident.
    pub fn slot_for(&self, expert_id: u16) -> Option<u16> {
        self.expert_to_slot
            .get(expert_id as usize)
            .copied()
            .flatten()
            .filter(|&slot| (slot as usize) < self.active_capacity)
    }

    /// Current resident expert in `slot_idx`, if any.
    pub fn expert_in_slot(&self, slot_idx: u16) -> Option<u16> {
        if (slot_idx as usize) < self.active_capacity {
            self.slot_to_expert.get(slot_idx as usize).copied().flatten()
        } else {
            None
        }
    }

    /// Number of currently resident experts.
    pub fn resident_count(&self) -> usize {
        self.slot_to_expert[..self.active_capacity]
            .iter()
            .filter(|slot| slot.is_some())
            .count()
    }

    /// Whether all `num_experts` are resident in the active capacity, allowing
    /// callers to fast-path fully-resident layers with zero miss checks.
    pub fn is_fully_resident(&self) -> bool {
        self.active_capacity >= self.num_experts
            && self.resident_count() == self.num_experts
    }

    /// Whether the active capacity currently has at least one free slot.
    pub fn has_free_slot(&self) -> bool {
        self.slot_to_expert[..self.active_capacity]
            .iter()
            .any(|slot| slot.is_none())
    }

    /// Current exponentially-decayed use score for `expert_id` at
    /// `update_clock`.
    pub fn eviction_score(&self, expert_id: u16) -> f64 {
        let Some(&(count, then)) = self.decayed_uses.get(expert_id as usize) else {
            return 0.0;
        };
        if count <= 0.0 {
            return 0.0;
        }
        let dt = self.update_clock.saturating_sub(then) as f64;
        count * (-DECAY_RATE * dt).exp()
    }

    /// Record a probation miss for `expert_id` at the current layer-update
    /// clock so a subsequent 2nd hit within `2 * EVICTION_HALF_LIFE` updates
    /// can be admitted without evicting proven hot residents.
    pub fn record_probation_miss(&mut self, expert_id: u16) {
        if let Some(entry) = self.last_miss_clock.get_mut(expert_id as usize) {
            *entry = Some(self.update_clock);
        }
    }

    /// Whether `expert_id` has been seen (as a probation miss) within the last
    /// `2 * EVICTION_HALF_LIFE` layer updates.
    pub fn seen_recently(&self, expert_id: u16) -> bool {
        let Some(Some(seen)) = self.last_miss_clock.get(expert_id as usize) else {
            return false;
        };
        let window = (2.0 * EVICTION_HALF_LIFE) as u64;
        self.update_clock.saturating_sub(*seen) <= window
    }

    /// TinyLFU 2-hit admission decision for admitting `expert_id` over
    /// `victim_id`.
    ///
    /// Admits when there is a free slot, when `expert_id` was seen within the
    /// last `2 * EVICTION_HALF_LIFE` updates (2nd hit), or when the victim's
    /// decayed use score is below the cold threshold (`< 1.0`).
    pub fn should_admit_to_resident(&self, expert_id: u16, victim_id: u16) -> bool {
        if self.has_free_slot() {
            return true;
        }
        if self.seen_recently(expert_id) {
            return true;
        }
        self.eviction_score(victim_id) < 1.0
    }

    /// Pin the slot holding `expert_id`. Returns `false` if not resident.
    pub fn pin_expert(&mut self, expert_id: u16) -> bool {
        if let Some(slot) = self.slot_for(expert_id) {
            self.pinned[slot as usize] = true;
            true
        } else {
            false
        }
    }

    /// Unpin the slot holding `expert_id`. Returns `false` if not resident.
    pub fn unpin_expert(&mut self, expert_id: u16) -> bool {
        if let Some(slot) = self.slot_for(expert_id) {
            self.pinned[slot as usize] = false;
            true
        } else {
            false
        }
    }

    /// Refresh recency/frequency for already-resident experts without
    /// allocating or evicting anything. Used after speculative rollbacks to
    /// keep the experts of layers that hit resident.
    pub fn touch_resident(&mut self, expert_ids: &[u16]) -> usize {
        if expert_ids.is_empty() {
            return 0;
        }
        self.update_clock = self.update_clock.wrapping_add(1);
        let now = self.update_clock;
        let mut touched = 0usize;
        let mut seen = HashSet::with_capacity(expert_ids.len());
        for &id in expert_ids {
            if !seen.insert(id) {
                continue;
            }
            if let Some(slot) = self.slot_for(id) {
                let s = slot as usize;
                self.bump_touch();
                self.referenced[s] = true;
                self.hits[s] = self.hits[s].saturating_add(1);
                self.last_used[s] = self.touch_seq;
                self.record_expert_use(id as usize, now);
                touched += 1;
            }
        }
        touched
    }

    /// Record prefill-routed uses of non-resident (`cold`) experts without
    /// mutating residency, slots, pins, or resident LRU/touch metadata.
    ///
    /// Advances the decay clock once per call and increments each routed cold
    /// expert's `decayed_uses` count once per occurrence (resident ids and
    /// out-of-range ids are ignored), so experts heavily routed during the
    /// current prompt immediately rank higher in `expert_hotness` /
    /// `eviction_score` for decode admission and residency rebalancing.
    pub fn record_cold_uses(&mut self, expert_ids: &[u16]) -> usize {
        if expert_ids.is_empty() {
            return 0;
        }
        self.update_clock = self.update_clock.wrapping_add(1);
        let now = self.update_clock;
        let mut recorded = 0usize;
        for &id in expert_ids {
            let idx = id as usize;
            if idx >= self.num_experts || self.slot_for(id).is_some() {
                continue;
            }
            self.record_expert_use(idx, now);
            recorded += 1;
        }
        recorded
    }
}

const STACK_EXPERT_BITSET_WORDS: usize = 8;
const STACK_EXPERT_BITSET_MAX: usize = STACK_EXPERT_BITSET_WORDS * 64;

/// Zero-allocation stack bitset for tracking protected/seen expert ids on
/// models with `<= 512` experts, falling back to `HashSet<u16>` for larger
/// expert tables or out-of-range ids (`>= 512`).
enum ProtectedExperts {
    Bitset([u64; STACK_EXPERT_BITSET_WORDS]),
    Set(HashSet<u16>),
}

impl ProtectedExperts {
    #[inline]
    fn new(num_experts: usize, hint_cap: usize) -> Self {
        if num_experts <= STACK_EXPERT_BITSET_MAX {
            Self::Bitset([0u64; STACK_EXPERT_BITSET_WORDS])
        } else {
            Self::Set(HashSet::with_capacity(hint_cap))
        }
    }

    #[inline]
    fn insert(&mut self, id: u16) -> bool {
        match self {
            Self::Bitset(bits) => {
                let idx = id as usize;
                if idx >= STACK_EXPERT_BITSET_MAX {
                    let mut set = HashSet::with_capacity(
                        bits.iter().map(|w| w.count_ones() as usize).sum::<usize>() + 1,
                    );
                    for (word_idx, &word) in bits.iter().enumerate() {
                        let mut rem = word;
                        while rem != 0 {
                            let bit = rem.trailing_zeros() as usize;
                            set.insert(((word_idx << 6) | bit) as u16);
                            rem &= rem - 1;
                        }
                    }
                    let inserted = set.insert(id);
                    *self = Self::Set(set);
                    return inserted;
                }
                let word = idx >> 6;
                let mask = 1u64 << (idx & 63);
                if (bits[word] & mask) != 0 {
                    false
                } else {
                    bits[word] |= mask;
                    true
                }
            }
            Self::Set(set) => set.insert(id),
        }
    }

    #[inline]
    fn contains(&self, id: u16) -> bool {
        match self {
            Self::Bitset(bits) => {
                let idx = id as usize;
                if idx >= STACK_EXPERT_BITSET_MAX {
                    return false;
                }
                (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
            }
            Self::Set(set) => set.contains(&id),
        }
    }
}

impl SlotTable {
    /// Resolve a batch of expert ids, updating the table with hits and planned
    /// miss installations.
    pub fn resolve_or_plan(&mut self, expert_ids: &[u16]) -> ResolvePlan {
        let mut plan = ResolvePlan::default();
        if expert_ids.is_empty() {
            return plan;
        }
        self.update_clock = self.update_clock.wrapping_add(1);
        let now = self.update_clock;

        let mut protected = ProtectedExperts::new(self.num_experts, expert_ids.len());
        let mut miss_ids = Vec::new();
        for &id in expert_ids {
            if !protected.insert(id) {
                continue;
            }
            if let Some(slot) = self.slot_for(id) {
                plan.hits.push((id, slot));
                let s = slot as usize;
                self.bump_touch();
                self.referenced[s] = true;
                self.hits[s] = self.hits[s].saturating_add(1);
                self.last_used[s] = self.touch_seq;
                self.record_expert_use(id as usize, now);
            } else {
                miss_ids.push(id);
            }
        }

        for id in miss_ids {
            self.record_probation_miss(id);
            let Some((slot, evicted_expert)) = self.allocate_slot_for_miss(&protected) else {
                plan.misses.push(MissSlot {
                    expert_id: id,
                    target_slot: 0,
                    evicted_expert: None,
                });
                continue;
            };
            if let Some(old) = self.slot_to_expert[slot] {
                if let Some(entry) = self.expert_to_slot.get_mut(old as usize) {
                    *entry = None;
                }
            }
            self.slot_to_expert[slot] = Some(id);
            if let Some(entry) = self.expert_to_slot.get_mut(id as usize) {
                *entry = Some(slot as u16);
            }
            self.bump_touch();
            self.pinned[slot] = false;
            self.referenced[slot] = true;
            self.hits[slot] = 1;
            self.last_used[slot] = self.touch_seq;
            self.record_expert_use(id as usize, now);
            plan.misses.push(MissSlot {
                expert_id: id,
                target_slot: slot as u16,
                evicted_expert,
            });
        }
        plan
    }

    /// Resolve a decode batch with TinyLFU admission filtering and an optional
    /// shared probation bank cap.
    ///
    /// Every requested expert that is already resident is protected from
    /// eviction and has its LFU score touched. Missing experts are admitted
    /// immediately into free slots, otherwise compared against the lowest-score
    /// non-protected victim:
    /// - if probation still has capacity and TinyLFU rejects admission
    ///   (unseen 1st hit against a hot victim), the expert is routed to
    ///   `probation_misses` with ZERO eviction and its probation hit is
    ///   recorded for 2nd-hit promotion;
    /// - otherwise the victim is evicted and the expert is admitted into its
    ///   slot (`admitted_misses`).
    ///
    /// `hits` are guaranteed strictly disjoint from every `admitted_misses`
    /// target slot.
    pub fn resolve_with_admission(
        &mut self,
        needed: &[u16],
        max_probation: usize,
    ) -> AdmissionResolvePlan {
        let mut plan = AdmissionResolvePlan::default();
        if needed.is_empty() {
            return plan;
        }
        self.update_clock = self.update_clock.wrapping_add(1);
        let now = self.update_clock;

        let mut protected = ProtectedExperts::new(self.num_experts, needed.len());
        let mut miss_ids = Vec::new();
        for &id in needed {
            if !protected.insert(id) {
                continue;
            }
            if let Some(slot) = self.slot_for(id) {
                plan.hits.push(id);
                let s = slot as usize;
                self.bump_touch();
                self.referenced[s] = true;
                self.hits[s] = self.hits[s].saturating_add(1);
                self.last_used[s] = self.touch_seq;
                self.record_expert_use(id as usize, now);
            } else {
                miss_ids.push(id);
            }
        }

        for id in miss_ids {
            if let Some(slot) = self.find_free_slot() {
                self.install_admitted_expert(id, slot, now);
                plan.admitted_misses.push(MissSlot {
                    expert_id: id,
                    target_slot: slot as u16,
                    evicted_expert: None,
                });
                continue;
            }

            let Some(victim_slot) = self
                .find_victim(&protected, false)
                .or_else(|| self.find_victim(&protected, true))
            else {
                // Every resident slot is protected by this batch (or pinned
                // protected experts): never evict a hit. Keep the expert on
                // probation only while the bank has capacity; surface an
                // explicit overflow otherwise instead of exceeding the
                // fixed-size bank.
                if plan.probation_misses.len() < max_probation {
                    plan.probation_misses.push(id);
                    self.record_probation_miss(id);
                } else {
                    plan.overflow_misses.push(id);
                    self.record_probation_miss(id);
                }
                continue;
            };
            let victim_expert = self.slot_to_expert[victim_slot]
                .expect("find_victim only returns occupied slots");

            if plan.probation_misses.len() < max_probation
                && !self.should_admit_to_resident(id, victim_expert)
            {
                plan.probation_misses.push(id);
                self.record_probation_miss(id);
                continue;
            }

            if let Some(old_slot) = self.expert_to_slot.get_mut(victim_expert as usize) {
                *old_slot = None;
            }
            let cap = self.active_capacity.max(1);
            self.clock_cursor = (victim_slot + 1) % cap;
            self.referenced[victim_slot] = false;
            self.install_admitted_expert(id, victim_slot, now);
            plan.admitted_misses.push(MissSlot {
                expert_id: id,
                target_slot: victim_slot as u16,
                evicted_expert: Some(victim_expert),
            });
        }

        #[cfg(debug_assertions)]
        {
            let mut hit_slots = ProtectedExperts::new(self.active_capacity, plan.hits.len());
            for &expert in &plan.hits {
                if let Some(slot) = self.slot_for(expert) {
                    hit_slots.insert(slot);
                }
            }
            for miss in &plan.admitted_misses {
                debug_assert!(
                    !hit_slots.contains(miss.target_slot),
                    "admitted miss target slot {} overlaps a protected hit slot",
                    miss.target_slot
                );
            }
        }
        plan
    }

    fn find_free_slot(&self) -> Option<usize> {
        (0..self.active_capacity).find(|&slot| self.slot_to_expert[slot].is_none())
    }

    fn install_admitted_expert(
        &mut self,
        expert_id: u16,
        slot: usize,
        now: u64,
    ) {
        self.slot_to_expert[slot] = Some(expert_id);
        if let Some(entry) = self.expert_to_slot.get_mut(expert_id as usize) {
            *entry = Some(slot as u16);
        }
        self.bump_touch();
        self.pinned[slot] = false;
        self.referenced[slot] = true;
        self.hits[slot] = 1;
        self.last_used[slot] = self.touch_seq;
        self.record_expert_use(expert_id as usize, now);
    }

    fn allocate_slot_for_miss(
        &mut self,
        protected: &ProtectedExperts,
    ) -> Option<(usize, Option<u16>)> {
        let cap = self.active_capacity;
        if cap == 0 {
            return None;
        }
        if let Some(slot) = (0..cap).find(|&s| self.slot_to_expert[s].is_none()) {
            return Some((slot, None));
        }
        let slot = self
            .pick_victim(protected, false)
            .or_else(|| self.pick_victim(protected, true))
            .or_else(|| {
                // Batch larger than capacity (or every slot protected/pinned):
                // fall back to a deterministic cursor slot.
                let slot = self.clock_cursor % cap;
                self.clock_cursor = (slot + 1) % cap;
                Some(slot)
            })?;
        let evicted = self.slot_to_expert[slot];
        if let Some(old) = evicted {
            if let Some(entry) = self.expert_to_slot.get_mut(old as usize) {
                *entry = None;
            }
            self.slot_to_expert[slot] = None;
            self.pinned[slot] = false;
        }
        Some((slot, evicted))
    }

    fn find_victim(&self, protected: &ProtectedExperts, allow_pinned: bool) -> Option<usize> {
        let cap = self.active_capacity;
        if cap == 0 {
            return None;
        }
        let mut best: Option<(f64, u64, usize)> = None;
        for slot in 0..cap {
            let Some(expert) = self.slot_to_expert[slot] else {
                continue;
            };
            if protected.contains(expert) {
                continue;
            }
            if self.pinned[slot] && !allow_pinned {
                continue;
            }
            let hotness = self.expert_hotness(expert as usize);
            let last_used = self.last_used[slot];
            let better = match best {
                None => true,
                Some((best_hotness, best_last_used, best_slot)) => {
                    if (hotness - best_hotness).abs() < 1e-12 {
                        last_used < best_last_used
                            || (last_used == best_last_used && slot < best_slot)
                    } else {
                        hotness < best_hotness
                    }
                }
            };
            if better {
                best = Some((hotness, last_used, slot));
            }
        }
        best.map(|(_, _, slot)| slot)
    }

    fn pick_victim(&mut self, protected: &ProtectedExperts, allow_pinned: bool) -> Option<usize> {
        let chosen = self.find_victim(protected, allow_pinned)?;
        let cap = self.active_capacity.max(1);
        self.referenced[chosen] = false;
        self.clock_cursor = (chosen + 1) % cap;
        Some(chosen)
    }

    /// Shrink `active_capacity` by up to `count` slots, evicting the high-end
    /// slots `[new_capacity .. old_capacity)`. Returns the number actually lent.
    pub fn lend_slots(&mut self, count: usize) -> usize {
        if count == 0 || self.active_capacity == 0 {
            return 0;
        }
        let lent = count.min(self.active_capacity);
        let old_cap = self.active_capacity;
        let new_cap = old_cap - lent;
        for slot in new_cap..old_cap {
            if let Some(expert) = self.slot_to_expert[slot].take() {
                if let Some(entry) = self.expert_to_slot.get_mut(expert as usize) {
                    *entry = None;
                }
            }
            self.pinned[slot] = false;
            self.referenced[slot] = false;
            self.hits[slot] = 0;
            self.last_used[slot] = 0;
        }
        self.active_capacity = new_cap;
        if self.active_capacity == 0 {
            self.clock_cursor = 0;
        } else {
            self.clock_cursor %= self.active_capacity;
        }
        lent
    }

    /// Restore up to `count` previously lent slots. Returns the number restored.
    pub fn restore_slots(&mut self, count: usize) -> usize {
        let restored = count.min(self.max_capacity.saturating_sub(self.active_capacity));
        self.active_capacity += restored;
        restored
    }

    /// Pure, deterministic slot-table capacity resize for live online rebalancing.
    ///
    /// - **Shrink (`new_capacity < old_capacity`):** Evicts the lowest-`eviction_score`
    ///   resident experts (preferring unpinned slots first, breaking ties by oldest
    ///   `last_used` and lowest slot index) so the surviving residents fit in
    ///   `0..new_capacity`, compacts survivors into contiguous slots starting at `0`,
    ///   and returns their `(old_slot, new_slot, expert_id)` moves alongside
    ///   `evicted_experts`.
    /// - **Grow (`new_capacity > old_capacity`):** Preserves existing resident slots
    ///   `0..old_capacity` 1:1 with zero reindexing, and promotes up to
    ///   `(new_capacity - old_capacity)` highest-scoring non-resident/probation
    ///   experts (ranked by cold `eviction_score` plus decayed probation miss
    ///   recency) into `old_capacity..new_capacity`.
    /// - **Unchanged (`new_capacity == old_capacity`):** No-op plan.
    pub fn resize_capacity(&mut self, new_capacity: usize) -> ResizeSlotPlan {
        self.resize_capacity_with_options(new_capacity, true)
    }

    /// Variant of [`Self::resize_capacity`] controlling whether growing
    /// eagerly promotes cold/probation experts into newly added slots.
    ///
    /// When `new_capacity > old_capacity && !promote_on_grow`, existing slots
    /// `0..old_capacity` are preserved 1:1, the per-slot metadata vectors are
    /// resized to `new_capacity` with `None`/`false`/`0`, and
    /// `promoted_experts` is returned empty so new slots refill lazily on
    /// demand with zero SSD reads.
    pub fn resize_capacity_with_options(
        &mut self,
        new_capacity: usize,
        promote_on_grow: bool,
    ) -> ResizeSlotPlan {
        let new_capacity = new_capacity.min(self.num_experts);
        let old_capacity = self.max_capacity;

        if new_capacity == old_capacity {
            return ResizeSlotPlan {
                old_capacity,
                new_capacity,
                kept_slot_moves: Vec::new(),
                evicted_experts: Vec::new(),
                promoted_experts: Vec::new(),
            };
        }

        if new_capacity < old_capacity {
            let mut resident: Vec<(usize, u16)> = Vec::new();
            for slot in 0..self.active_capacity {
                if let Some(expert_id) = self.slot_to_expert[slot] {
                    resident.push((slot, expert_id));
                }
            }

            let to_evict = resident.len().saturating_sub(new_capacity);
            let mut evicted_experts = Vec::with_capacity(to_evict);
            if to_evict > 0 {
                // Sort most-evictable first: unpinned before pinned, lowest
                // eviction_score, oldest last_used, lowest slot index.
                resident.sort_by(|&(slot_a, exp_a), &(slot_b, exp_b)| {
                    self.pinned[slot_a]
                        .cmp(&self.pinned[slot_b])
                        .then_with(|| {
                            self.eviction_score(exp_a)
                                .total_cmp(&self.eviction_score(exp_b))
                        })
                        .then_with(|| self.last_used[slot_a].cmp(&self.last_used[slot_b]))
                        .then_with(|| slot_a.cmp(&slot_b))
                });
                for &(slot, expert_id) in &resident[..to_evict] {
                    let _ = slot;
                    if let Some(entry) = self.expert_to_slot.get_mut(expert_id as usize) {
                        *entry = None;
                    }
                    evicted_experts.push(expert_id);
                }
                resident.drain(..to_evict);
            }

            // Compact survivors in deterministic ascending old-slot order into
            // contiguous slots `0..resident.len()`.
            resident.sort_by_key(|&(old_slot, _)| old_slot);

            let mut new_slot_to_expert = vec![None; new_capacity];
            let mut new_pinned = vec![false; new_capacity];
            let mut new_hits = vec![0u32; new_capacity];
            let mut new_last_used = vec![0u64; new_capacity];
            let mut new_referenced = vec![false; new_capacity];
            let mut kept_slot_moves = Vec::with_capacity(resident.len());

            for (new_slot, (old_slot, expert_id)) in resident.into_iter().enumerate() {
                new_slot_to_expert[new_slot] = Some(expert_id);
                new_pinned[new_slot] = self.pinned[old_slot];
                new_hits[new_slot] = self.hits[old_slot];
                new_last_used[new_slot] = self.last_used[old_slot];
                new_referenced[new_slot] = self.referenced[old_slot];
                if let Some(entry) = self.expert_to_slot.get_mut(expert_id as usize) {
                    *entry = Some(new_slot as u16);
                }
                kept_slot_moves.push((old_slot as u16, new_slot as u16, expert_id));
            }

            self.slot_to_expert = new_slot_to_expert;
            self.pinned = new_pinned;
            self.hits = new_hits;
            self.last_used = new_last_used;
            self.referenced = new_referenced;
            self.max_capacity = new_capacity;
            self.active_capacity = new_capacity;
            self.clock_cursor = if new_capacity == 0 {
                0
            } else {
                self.clock_cursor % new_capacity
            };

            return ResizeSlotPlan {
                old_capacity,
                new_capacity,
                kept_slot_moves,
                evicted_experts,
                promoted_experts: Vec::new(),
            };
        }

        // Grow (`new_capacity > old_capacity`): preserve existing resident
        // slots 0..old_capacity 1:1 with zero reindexing.
        let mut kept_slot_moves = Vec::new();
        for slot in 0..self.active_capacity {
            if let Some(expert_id) = self.slot_to_expert[slot] {
                kept_slot_moves.push((slot as u16, slot as u16, expert_id));
            }
        }

        self.slot_to_expert.resize(new_capacity, None);
        self.pinned.resize(new_capacity, false);
        self.hits.resize(new_capacity, 0);
        self.last_used.resize(new_capacity, 0);
        self.referenced.resize(new_capacity, false);
        self.max_capacity = new_capacity;
        self.active_capacity = new_capacity;

        if !promote_on_grow {
            return ResizeSlotPlan {
                old_capacity,
                new_capacity,
                kept_slot_moves,
                evicted_experts: Vec::new(),
                promoted_experts: Vec::new(),
            };
        }

        // Rank non-resident experts with positive cold use or probation miss
        // evidence and promote up to `new_capacity - old_capacity` of them into
        // `old_capacity..new_capacity`.
        let added = new_capacity - old_capacity;
        let now = self.update_clock;
        let mut candidates: Vec<(f64, Option<u64>, u16)> = Vec::new();
        for expert in 0..self.num_experts {
            if self.expert_to_slot[expert].is_some() {
                continue;
            }
            let expert_id = expert as u16;
            let cold_score = self.eviction_score(expert_id);
            let miss_clock = self.last_miss_clock[expert];
            if cold_score <= 0.0 && miss_clock.is_none() {
                continue;
            }
            let probation_bonus = miss_clock.map_or(0.0, |seen| {
                let dt = now.saturating_sub(seen) as f64;
                (-DECAY_RATE * dt).exp()
            });
            candidates.push((cold_score + probation_bonus, miss_clock, expert_id));
        }

        // Highest promotion score first, then most recent probation miss, then
        // lowest expert id for strict determinism.
        candidates.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let promote_count = candidates.len().min(added);
        let mut promoted_experts = Vec::with_capacity(promote_count);
        for (offset, &(_, _, expert_id)) in candidates.iter().take(promote_count).enumerate() {
            let new_slot = old_capacity + offset;
            self.slot_to_expert[new_slot] = Some(expert_id);
            self.expert_to_slot[expert_id as usize] = Some(new_slot as u16);
            self.bump_touch();
            self.pinned[new_slot] = false;
            self.referenced[new_slot] = true;
            self.hits[new_slot] = 1;
            self.last_used[new_slot] = self.touch_seq;
            if self.decayed_uses[expert_id as usize].0 <= 0.0 {
                self.record_expert_use(expert_id as usize, now);
            }
            promoted_experts.push((new_slot as u16, expert_id));
        }

        ResizeSlotPlan {
            old_capacity,
            new_capacity,
            kept_slot_moves,
            evicted_experts: Vec::new(),
            promoted_experts,
        }
    }
}

// ---------------------------------------------------------------------------
// Persistent residency profiles
// ---------------------------------------------------------------------------

/// One expert's hit count in a persisted layer residency profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertHotness {
    pub expert_id: u16,
    pub hits: u64,
}

/// Persisted hot-expert ranking for one layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerResidencyProfile {
    pub layer: usize,
    pub hot_experts: Vec<ExpertHotness>,
}

/// Persistent hot expert rankings across layers, saved as JSON under
/// `~/.cache/burger_factory/profiles/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyProfile {
    pub version: u32,
    pub model_id: String,
    pub layers: Vec<LayerResidencyProfile>,
    /// Optional zero-net-RAM rebalanced per-layer slot capacities learned from
    /// decode miss counts. Omitted when empty so legacy JSON stays unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_capacities: Vec<usize>,
}

impl Default for ResidencyProfile {
    fn default() -> Self {
        Self::new("")
    }
}

impl ResidencyProfile {
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            version: 1,
            model_id: model_id.into(),
            layers: Vec::new(),
            layer_capacities: Vec::new(),
        }
    }

    /// Capture the current resident experts of `table` as the ranking for
    /// `layer` (descending exponential-decay LFU hotness, then ascending
    /// expert id).
    pub fn record_layer(&mut self, layer: usize, table: &SlotTable) {
        let mut hot: Vec<(f64, ExpertHotness)> = Vec::new();
        for slot in 0..table.active_capacity {
            if let Some(expert_id) = table.slot_to_expert[slot] {
                let hotness = table.expert_hotness(expert_id as usize);
                hot.push((
                    hotness,
                    ExpertHotness {
                        expert_id,
                        hits: table.hits[slot] as u64,
                    },
                ));
            }
        }
        hot.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then(a.1.expert_id.cmp(&b.1.expert_id))
        });
        let hot: Vec<ExpertHotness> = hot.into_iter().map(|(_, entry)| entry).collect();
        let entry = LayerResidencyProfile {
            layer,
            hot_experts: hot,
        };
        if let Some(existing) = self.layers.iter_mut().find(|l| l.layer == layer) {
            *existing = entry;
        } else {
            self.layers.push(entry);
            self.layers.sort_by_key(|l| l.layer);
        }
    }

    /// Hot expert ids for `layer` in ranked order.
    pub fn hot_experts(&self, layer: usize) -> Vec<u16> {
        self.layers
            .iter()
            .find(|l| l.layer == layer)
            .map(|l| l.hot_experts.iter().map(|h| h.expert_id).collect())
            .unwrap_or_default()
    }

    /// Warm-start `table` with the ranked hot experts for `layer`, truncated to
    /// the table's active capacity.
    pub fn warm_start_table(&self, layer: usize, table: &mut SlotTable) -> ResolvePlan {
        let ids = self.hot_experts(layer);
        let take = ids.len().min(table.active_capacity);
        table.resolve_or_plan(&ids[..take])
    }

    /// Path of the profile file for `model_id` under
    /// `~/.cache/burger_factory/profiles/`.
    pub fn profile_path(model_id: &str) -> PathBuf {
        profiles_dir().join(format!("{}.json", sanitize_model_id(model_id)))
    }

    /// Save to the standard profile path for `self.model_id`.
    pub fn save(&self) -> Result<PathBuf> {
        let path = Self::profile_path(&self.model_id);
        self.save_to_path(&path)?;
        Ok(path)
    }

    /// Load the profile for `model_id` from the standard profile path.
    pub fn load(model_id: &str) -> Result<Self> {
        let path = Self::profile_path(model_id);
        Self::load_from_path(&path)
    }

    /// Serialize `self` as pretty JSON to `path`, creating parent directories.
    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|source| OffloadError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let bytes = serde_json::to_vec_pretty(self).map_err(|source| OffloadError::Json {
            path: path.to_path_buf(),
            source,
        })?;
        fs::write(path, bytes).map_err(|source| OffloadError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Load and parse a profile JSON file.
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|source| OffloadError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        serde_json::from_slice(&bytes).map_err(|source| OffloadError::Json {
            path: path.to_path_buf(),
            source,
        })
    }
}

fn profiles_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("burger_factory")
                .join("profiles");
        }
    }
    PathBuf::from(".cache")
        .join("burger_factory")
        .join("profiles")
}

fn sanitize_model_id(model_id: &str) -> String {
    let mut out = String::with_capacity(model_id.len());
    for ch in model_id.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("default");
    }
    out
}

// ---------------------------------------------------------------------------
// Metal layer pool
// ---------------------------------------------------------------------------

/// Tensor names for one layer's routed experts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertTensorNames {
    pub w1_weight: String,
    pub w1_scale: String,
    pub w3_weight: String,
    pub w3_scale: String,
    pub w2_weight: String,
    pub w2_scale: String,
}

impl ExpertTensorNames {
    /// Build names for a layer prefix such as `language_model.layers.0`.
    pub fn for_layer_prefix(prefix: &str) -> Self {
        Self {
            w1_weight: format!("{prefix}.ffn.experts.w1.weight"),
            w1_scale: format!("{prefix}.ffn.experts.w1.scales"),
            w3_weight: format!("{prefix}.ffn.experts.w3.weight"),
            w3_scale: format!("{prefix}.ffn.experts.w3.scales"),
            w2_weight: format!("{prefix}.ffn.experts.w2.weight"),
            w2_scale: format!("{prefix}.ffn.experts.w2.scales"),
        }
    }

    /// Build names for a DeepSeek V4.1 language-model layer index.
    pub fn for_layer(layer: usize) -> Self {
        Self::for_layer_prefix(&format!("language_model.layers.{layer}"))
    }
}

/// Exact file byte ranges for all six tensors of one expert.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertFileRanges {
    pub w1_weight: FileByteRange,
    pub w1_scale: FileByteRange,
    pub w3_weight: FileByteRange,
    pub w3_scale: FileByteRange,
    pub w2_weight: FileByteRange,
    pub w2_scale: FileByteRange,
}

// ---------------------------------------------------------------------------
// Persistent parallel F_NOCACHE pread worker pool
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum IoJobKind {
    /// Direct `pread` of a weight slab into its disjoint slot buffer slice.
    Raw,
    /// `pread` raw E8M0 scales into thread-local scratch, then pack/copy into
    /// the destination slot slice.
    Scale {
        rows: usize,
        orig_cols: usize,
        packed: bool,
    },
}

struct IoJob {
    file: Arc<File>,
    file_offset: u64,
    /// Raw address of the destination slot slice. Valid for the duration of
    /// the completion barrier in [`run_io_jobs`].
    dst_addr: usize,
    dst_len: usize,
    /// Raw source byte length (differs from `dst_len` for packed scales).
    raw_len: usize,
    kind: IoJobKind,
    path: PathBuf,
}

fn run_io_job(job: &IoJob) -> Result<()> {
    // SAFETY: `dst_addr` points into a live Metal slot buffer (or test-owned
    // allocation) for a byte range that is disjoint from every other job in
    // the batch: each `MissSlot` writes a distinct `target_slot`, and the six
    // buffer targets are distinct `MTLBuffer`s. `run_io_jobs` waits on the
    // completion barrier before returning, so the borrowed buffers outlive
    // every worker write and no two workers touch overlapping memory.
    let dst = unsafe { std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, job.dst_len) };
    match job.kind {
        IoJobKind::Raw => job
            .file
            .read_exact_at(dst, job.file_offset)
            .map_err(|source| OffloadError::Io {
                path: job.path.clone(),
                source,
            }),
        IoJobKind::Scale {
            rows,
            orig_cols,
            packed,
        } => SCALE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            if scratch.len() < job.raw_len {
                scratch.resize(job.raw_len, 0);
            }
            job.file
                .read_exact_at(&mut scratch[..job.raw_len], job.file_offset)
                .map_err(|source| OffloadError::Io {
                    path: job.path.clone(),
                    source,
                })?;
            if packed {
                let written =
                    pack_e8m0_rows_into(&scratch[..job.raw_len], rows, orig_cols, dst)?;
                if written != job.dst_len {
                    return Err(OffloadError::InvalidArgument(format!(
                        "prepared scale length {written} does not match expected {}",
                        job.dst_len
                    )));
                }
            } else {
                if job.raw_len != job.dst_len {
                    return Err(OffloadError::InvalidArgument(format!(
                        "prepared scale length {} does not match expected {}",
                        job.raw_len, job.dst_len
                    )));
                }
                dst.copy_from_slice(&scratch[..job.raw_len]);
            }
            Ok(())
        }),
    }
}

struct IoBatch {
    jobs: Vec<IoJob>,
    next: AtomicUsize,
    remaining: AtomicUsize,
    wait_lock: Mutex<()>,
    done_cv: Condvar,
    error: Mutex<Option<OffloadError>>,
}

impl IoBatch {
    fn new(jobs: Vec<IoJob>) -> Self {
        let remaining = AtomicUsize::new(jobs.len());
        Self {
            jobs,
            next: AtomicUsize::new(0),
            remaining,
            wait_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            error: Mutex::new(None),
        }
    }

    fn execute_next(&self) {
        self.execute_next_chunk(usize::MAX);
    }

    fn execute_next_chunk(&self, max_jobs: usize) {
        for _ in 0..max_jobs {
            let idx = self.next.fetch_add(1, Ordering::Relaxed);
            if idx >= self.jobs.len() {
                break;
            }
            if let Err(err) = run_io_job(&self.jobs[idx]) {
                let mut slot = self.error.lock().unwrap_or_else(|e| e.into_inner());
                if slot.is_none() {
                    *slot = Some(err);
                }
            }
            if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
                self.done_cv.notify_all();
            }
        }
    }

    fn is_exhausted(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.jobs.len()
    }

    fn wait(&self) -> Result<()> {
        let mut guard = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.remaining.load(Ordering::Acquire) != 0 {
            guard = self.done_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        drop(guard);
        let mut error = self.error.lock().unwrap_or_else(|e| e.into_inner());
        match error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

struct IoPoolState {
    queue: VecDeque<Arc<IoBatch>>,
    shutdown: bool,
}

struct IoPoolShared {
    state: Mutex<IoPoolState>,
    work_cv: Condvar,
}

struct ExpertIoPool {
    shared: Arc<IoPoolShared>,
    _workers: Vec<thread::JoinHandle<()>>,
}

/// Number of I/O jobs a persistent worker executes before re-entering the
/// shared batch queue, so concurrent batches share the pool fairly instead of
/// one worker draining a whole batch while another batch waits.
const IO_WORKER_CHUNK_JOBS: usize = 1;

fn spawn_io_worker(id: usize, shared: Arc<IoPoolShared>) -> thread::JoinHandle<()> {
    thread::Builder::new()
        .name(format!("bf-expert-io-{id}"))
        .spawn(move || {
            loop {
                let batch = {
                    let mut state = shared
                        .state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    loop {
                        if state.shutdown {
                            return;
                        }
                        let mut active_batch = None;
                        while let Some(batch) = state.queue.pop_front() {
                            if batch.is_exhausted() {
                                continue;
                            }
                            let active = Arc::clone(&batch);
                            // Rotate active batches to the back so concurrent
                            // batches share the worker pool fairly.
                            state.queue.push_back(batch);
                            active_batch = Some(active);
                            break;
                        }
                        if let Some(batch) = active_batch {
                            break batch;
                        }
                        state = shared
                            .work_cv
                            .wait(state)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                };
                batch.execute_next_chunk(IO_WORKER_CHUNK_JOBS);
            }
        })
        .expect("spawn expert I/O worker")
}

fn expert_io_pool() -> &'static ExpertIoPool {
    static POOL: OnceLock<ExpertIoPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let shared = Arc::new(IoPoolShared {
            state: Mutex::new(IoPoolState {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            work_cv: Condvar::new(),
        });
        let workers = (0..expert_io_workers())
            .map(|id| spawn_io_worker(id, Arc::clone(&shared)))
            .collect();
        ExpertIoPool {
            shared,
            _workers: workers,
        }
    })
}

/// Enqueue `jobs` as a new batch on the persistent multi-batch worker pool and
/// return immediately without spawning any thread.
fn submit_io_jobs_async(jobs: Vec<IoJob>) -> Option<Arc<IoBatch>> {
    if jobs.is_empty() {
        return None;
    }
    let pool = expert_io_pool();
    let batch = Arc::new(IoBatch::new(jobs));
    {
        let mut state = pool
            .shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.queue.push_back(Arc::clone(&batch));
        pool.shared.work_cv.notify_all();
    }
    Some(batch)
}

/// Dispatch `jobs` to the persistent worker pool and block on the completion
/// barrier. Multiple concurrent batches share the pool through the short-held
/// queue lock. The calling thread also participates in draining the batch.
fn run_io_jobs(jobs: Vec<IoJob>) -> Result<()> {
    let Some(batch) = submit_io_jobs_async(jobs) else {
        return Ok(());
    };
    batch.execute_next();
    batch.wait()
}

#[derive(Clone, Copy)]
struct BufferRegion {
    addr: usize,
    len: usize,
}

impl BufferRegion {
    fn from_buffer(buffer: &Buffer) -> Self {
        Self {
            addr: buffer.as_mut_ptr() as usize,
            len: buffer.len(),
        }
    }

    fn slot_addr(self, slot: usize, slot_bytes: usize) -> Result<(usize, usize)> {
        let start = slot.checked_mul(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("expert slot offset overflow".to_string())
        })?;
        let end = start.checked_add(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("expert slot end overflow".to_string())
        })?;
        if end > self.len {
            return Err(OffloadError::BufferTooSmall {
                offset: start,
                needed: slot_bytes,
                available: self.len.saturating_sub(start),
            });
        }
        let addr = self.addr.checked_add(start).ok_or_else(|| {
            OffloadError::InvalidArgument("expert slot address overflow".to_string())
        })?;
        Ok((addr, slot_bytes))
    }
}

/// Validate a batch of misses before parallel dispatch: expert ids and target
/// slots must be in range and every miss must write a distinct `target_slot`.
fn validate_miss_batch(
    misses: &[MissSlot],
    num_experts: usize,
    max_cap: usize,
) -> Result<()> {
    const STACK_SEEN_CAP: usize = 512;
    let mut stack_seen = [false; STACK_SEEN_CAP];
    let mut heap_seen = Vec::new();
    let seen_slots: &mut [bool] = if max_cap < STACK_SEEN_CAP {
        &mut stack_seen[..max_cap]
    } else {
        heap_seen.resize(max_cap, false);
        &mut heap_seen
    };
    for miss in misses {
        let expert = miss.expert_id as usize;
        if expert >= num_experts {
            return Err(OffloadError::InvalidArgument(format!(
                "expert id {} out of range ({} experts)",
                expert, num_experts
            )));
        }
        let slot = miss.target_slot as usize;
        if slot >= max_cap {
            return Err(OffloadError::SlotOutOfRange {
                slot,
                capacity: max_cap,
            });
        }
        if seen_slots[slot] {
            return Err(OffloadError::InvalidArgument(format!(
                "duplicate target_slot {slot} in parallel expert fetch batch"
            )));
        }
        seen_slots[slot] = true;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_io_job(
    jobs: &mut Vec<IoJob>,
    files: &mut HashMap<PathBuf, Arc<File>>,
    range: &FileByteRange,
    raw_len: usize,
    kind: IoJobKind,
    dst_addr: usize,
    dst_len: usize,
    decode_cached: bool,
    split_raw: bool,
) -> Result<()> {
    if range.byte_len != raw_len {
        return Err(OffloadError::InvalidArgument(format!(
            "tensor range {} has {} bytes, expected {raw_len}",
            range.path.display(),
            range.byte_len
        )));
    }
    let file = if decode_cached {
        cached_decode_file(files, &range.path)?
    } else {
        cached_scale_file(files, &range.path)?
    };
    if split_raw
        && matches!(kind, IoJobKind::Raw)
        && raw_len > DECODE_IO_MAX_CHUNK_BYTES
        && dst_len == raw_len
    {
        // Split into disjoint <= 2 MiB sub-ranges. Every chunk boundary is a
        // multiple of 2 MiB (and therefore 16 KiB), so an aligned base
        // offset/destination keeps every sub-read aligned for F_NOCACHE
        // direct DMA while arbitrary unaligned bases remain bit-exact.
        let mut off = 0usize;
        while off < raw_len {
            let chunk_len = (raw_len - off).min(DECODE_IO_MAX_CHUNK_BYTES);
            let chunk_file_offset = range
                .file_offset
                .checked_add(off as u64)
                .ok_or_else(|| {
                    OffloadError::InvalidArgument(format!(
                        "raw I/O chunk file offset overflow for {}",
                        range.path.display()
                    ))
                })?;
            let chunk_dst_addr = dst_addr.checked_add(off).ok_or_else(|| {
                OffloadError::InvalidArgument(format!(
                    "raw I/O chunk destination address overflow for {}",
                    range.path.display()
                ))
            })?;
            jobs.push(IoJob {
                file: Arc::clone(&file),
                file_offset: chunk_file_offset,
                dst_addr: chunk_dst_addr,
                dst_len: chunk_len,
                raw_len: chunk_len,
                kind,
                path: range.path.clone(),
            });
            off += chunk_len;
        }
        return Ok(());
    }
    jobs.push(IoJob {
        file,
        file_offset: range.file_offset,
        dst_addr,
        dst_len,
        raw_len,
        kind,
        path: range.path.clone(),
    });
    Ok(())
}

/// Handle to an in-flight background decode-cached miss load on a
/// [`LayerExpertPool`]'s persistent 24-worker `pread` pool (overrideable via
/// `BF_EXPERT_IO_WORKERS`).
///
/// The load writes only into the `target_slot` sub-ranges of `misses`, which
/// are guaranteed disjoint from any protected `hits` slots, so the GPU may
/// concurrently execute hit experts while NVMe/UBC services the misses.
/// The batch is enqueued directly on the persistent multi-batch worker pool
/// with zero thread spawns. Dropping the handle waits for the background load
/// to finish before returning.
pub struct PendingResidentMissLoad {
    batch: Option<Arc<IoBatch>>,
}

impl PendingResidentMissLoad {
    /// Help drain the background batch, wait for completion, and propagate any
    /// I/O error.
    pub fn finish(mut self) -> Result<()> {
        let Some(batch) = self.batch.take() else {
            return Ok(());
        };
        batch.execute_next();
        batch.wait()
    }
}

impl Drop for PendingResidentMissLoad {
    fn drop(&mut self) {
        if let Some(batch) = self.batch.take() {
            // Wait for every in-flight worker to finish before the caller's
            // slot buffers can be dropped or reused.
            let _ = batch.wait();
        }
    }
}

/// Outcome of resizing a [`LayerExpertPool`]'s resident Metal slot buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizePoolOutcome {
    pub old_capacity: usize,
    pub new_capacity: usize,
    pub kept: usize,
    pub evicted: usize,
    pub promoted: usize,
}

#[derive(Clone, Copy)]
struct SlotBufferRegions {
    w1_w: BufferRegion,
    w1_s: BufferRegion,
    w3_w: BufferRegion,
    w3_s: BufferRegion,
    w2_w: BufferRegion,
    w2_s: BufferRegion,
}

/// Maximum per-matrix existing buffer size eligible for CPU-staged grow (drop
/// all 6 old buffers before allocating any new buffer so old and new Metal
/// allocations never coexist).
const GROW_STAGING_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Placeholder buffer size temporarily installed while old buffers are dropped
/// before allocating grown replacements.
const GROW_DUMMY_BUFFER_BYTES: usize = 64;

fn stage_kept_slots(
    src: &[u8],
    moves: &[(u16, u16, u16)],
    slot_bytes: usize,
) -> Result<Vec<u8>> {
    if slot_bytes == 0 || moves.is_empty() {
        return Ok(Vec::new());
    }
    let total = moves.len().checked_mul(slot_bytes).ok_or_else(|| {
        OffloadError::InvalidArgument("staged kept slot size overflow".to_string())
    })?;
    let mut staged = Vec::with_capacity(total);
    for &(old_slot, _, _) in moves {
        let src_start = (old_slot as usize).checked_mul(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("source slot offset overflow".to_string())
        })?;
        let src_end = src_start.checked_add(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("source slot end overflow".to_string())
        })?;
        if src_end > src.len() {
            return Err(OffloadError::BufferTooSmall {
                offset: src_start,
                needed: slot_bytes,
                available: src.len().saturating_sub(src_start),
            });
        }
        staged.extend_from_slice(&src[src_start..src_end]);
    }
    Ok(staged)
}

fn restore_staged_slots(
    staged: &[u8],
    dst: &mut [u8],
    moves: &[(u16, u16, u16)],
    slot_bytes: usize,
) -> Result<()> {
    if slot_bytes == 0 || moves.is_empty() {
        return Ok(());
    }
    for (idx, &(_, new_slot, _)) in moves.iter().enumerate() {
        let src_start = idx * slot_bytes;
        let src_end = src_start + slot_bytes;
        let dst_start = (new_slot as usize).checked_mul(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("destination slot offset overflow".to_string())
        })?;
        let dst_end = dst_start.checked_add(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("destination slot end overflow".to_string())
        })?;
        if dst_end > dst.len() {
            return Err(OffloadError::BufferTooSmall {
                offset: dst_start,
                needed: slot_bytes,
                available: dst.len().saturating_sub(dst_start),
            });
        }
        dst[dst_start..dst_end].copy_from_slice(&staged[src_start..src_end]);
    }
    Ok(())
}

fn copy_kept_slots(
    src: &[u8],
    dst: &mut [u8],
    moves: &[(u16, u16, u16)],
    slot_bytes: usize,
) -> Result<()> {
    if slot_bytes == 0 {
        return Ok(());
    }
    for &(old_slot, new_slot, _) in moves {
        let src_start = (old_slot as usize).checked_mul(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("source slot offset overflow".to_string())
        })?;
        let src_end = src_start.checked_add(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("source slot end overflow".to_string())
        })?;
        if src_end > src.len() {
            return Err(OffloadError::BufferTooSmall {
                offset: src_start,
                needed: slot_bytes,
                available: src.len().saturating_sub(src_start),
            });
        }
        let dst_start = (new_slot as usize).checked_mul(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("destination slot offset overflow".to_string())
        })?;
        let dst_end = dst_start.checked_add(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("destination slot end overflow".to_string())
        })?;
        if dst_end > dst.len() {
            return Err(OffloadError::BufferTooSmall {
                offset: dst_start,
                needed: slot_bytes,
                available: dst.len().saturating_sub(dst_start),
            });
        }
        dst[dst_start..dst_end].copy_from_slice(&src[src_start..src_end]);
    }
    Ok(())
}

fn validate_copy_slots_bounds(
    src_len: usize,
    dst_len: usize,
    moves: &[(u16, u16, u16)],
    slot_bytes: usize,
) -> Result<()> {
    if slot_bytes == 0 {
        return Ok(());
    }
    for &(old_slot, new_slot, _) in moves {
        let src_start = (old_slot as usize).checked_mul(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("source slot offset overflow".to_string())
        })?;
        let src_end = src_start.checked_add(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("source slot end overflow".to_string())
        })?;
        if src_end > src_len {
            return Err(OffloadError::BufferTooSmall {
                offset: src_start,
                needed: slot_bytes,
                available: src_len.saturating_sub(src_start),
            });
        }
        let dst_start = (new_slot as usize).checked_mul(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("destination slot offset overflow".to_string())
        })?;
        let dst_end = dst_start.checked_add(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("destination slot end overflow".to_string())
        })?;
        if dst_end > dst_len {
            return Err(OffloadError::BufferTooSmall {
                offset: dst_start,
                needed: slot_bytes,
                available: dst_len.saturating_sub(dst_start),
            });
        }
    }
    Ok(())
}

/// One layer's static expert slot pool: six pre-allocated Metal buffers plus
/// per-expert safetensors byte ranges.
pub struct LayerExpertPool {
    layout: ExpertLayout,
    table: SlotTable,
    names: ExpertTensorNames,
    ranges: Vec<ExpertFileRanges>,
    w1_w: Buffer,
    w1_s: Buffer,
    w3_w: Buffer,
    w3_s: Buffer,
    w2_w: Buffer,
    w2_s: Buffer,
    scale_files: HashMap<PathBuf, Arc<File>>,
    decode_files: HashMap<PathBuf, Arc<File>>,
    scale_scratch: Vec<u8>,
    io_event: Option<SharedEvent>,
    io_event_value: u64,
}

impl LayerExpertPool {
    /// Create a pool for `layer_prefix` (e.g. `language_model.layers.0`).
    pub fn new(
        device: &Device,
        store: &SafetensorsStore,
        layer_prefix: &str,
        layout: ExpertLayout,
        table: SlotTable,
    ) -> Result<Self> {
        Self::new_with_names(
            device,
            store,
            ExpertTensorNames::for_layer_prefix(layer_prefix),
            layout,
            table,
        )
    }

    /// Convenience constructor for DeepSeek V4.1 `language_model.layers.{layer}`.
    pub fn for_layer(
        device: &Device,
        store: &SafetensorsStore,
        layer: usize,
        layout: ExpertLayout,
        table: SlotTable,
    ) -> Result<Self> {
        Self::new_with_names(
            device,
            store,
            ExpertTensorNames::for_layer(layer),
            layout,
            table,
        )
    }

    /// Create a pool with explicit tensor names.
    pub fn new_with_names(
        device: &Device,
        store: &SafetensorsStore,
        names: ExpertTensorNames,
        layout: ExpertLayout,
        table: SlotTable,
    ) -> Result<Self> {
        layout.validate()?;
        if table.num_experts() != layout.num_experts {
            return Err(OffloadError::InvalidArgument(format!(
                "slot table has {} experts but layout has {}",
                table.num_experts(),
                layout.num_experts
            )));
        }

        let max_cap = table.max_capacity();
        let w1_w_len = checked_len(max_cap, layout.w1_weight_bytes(), "w1_w")?;
        let w1_s_len = checked_len(max_cap, layout.w1_scale_bytes(), "w1_s")?;
        let w3_w_len = checked_len(max_cap, layout.w3_weight_bytes(), "w3_w")?;
        let w3_s_len = checked_len(max_cap, layout.w3_scale_bytes(), "w3_s")?;
        let w2_w_len = checked_len(max_cap, layout.w2_weight_bytes(), "w2_w")?;
        let w2_s_len = checked_len(max_cap, layout.w2_scale_bytes(), "w2_s")?;

        let w1_w = device.new_buffer(w1_w_len)?;
        let w1_s = device.new_buffer(w1_s_len)?;
        let w3_w = device.new_buffer(w3_w_len)?;
        let w3_s = device.new_buffer(w3_s_len)?;
        let w2_w = device.new_buffer(w2_w_len)?;
        let w2_s = device.new_buffer(w2_s_len)?;

        let mut ranges = Vec::with_capacity(layout.num_experts);
        for expert in 0..layout.num_experts {
            let w1_weight = store.slice_file_range(&names.w1_weight, expert)?;
            let w1_scale = store.slice_file_range(&names.w1_scale, expert)?;
            let w3_weight = store.slice_file_range(&names.w3_weight, expert)?;
            let w3_scale = store.slice_file_range(&names.w3_scale, expert)?;
            let w2_weight = store.slice_file_range(&names.w2_weight, expert)?;
            let w2_scale = store.slice_file_range(&names.w2_scale, expert)?;

            expect_len("w1.weight", &w1_weight, layout.w1_weight_bytes())?;
            expect_len("w1.scales", &w1_scale, layout.w1_scale_raw_bytes())?;
            expect_len("w3.weight", &w3_weight, layout.w3_weight_bytes())?;
            expect_len("w3.scales", &w3_scale, layout.w3_scale_raw_bytes())?;
            expect_len("w2.weight", &w2_weight, layout.w2_weight_bytes())?;
            expect_len("w2.scales", &w2_scale, layout.w2_scale_raw_bytes())?;

            ranges.push(ExpertFileRanges {
                w1_weight,
                w1_scale,
                w3_weight,
                w3_scale,
                w2_weight,
                w2_scale,
            });
        }

        let io_event = device.new_shared_event()?;
        Ok(Self {
            layout,
            table,
            names,
            ranges,
            w1_w,
            w1_s,
            w3_w,
            w3_s,
            w2_w,
            w2_s,
            scale_files: HashMap::new(),
            decode_files: HashMap::new(),
            scale_scratch: Vec::new(),
            io_event: Some(io_event),
            io_event_value: 0,
        })
    }

    pub fn layout(&self) -> &ExpertLayout {
        &self.layout
    }

    pub fn table(&self) -> &SlotTable {
        &self.table
    }

    pub fn table_mut(&mut self) -> &mut SlotTable {
        &mut self.table
    }

    /// Snapshot the slot table before planning misses so a failed I/O or
    /// scale load can be rolled back atomically.
    pub fn snapshot_slot_table(&self) -> SlotTableSnapshot {
        self.table.snapshot()
    }

    /// Restore the slot table captured by [`Self::snapshot_slot_table`].
    pub fn rollback_slot_allocations(&mut self, snapshot: &SlotTableSnapshot) {
        self.table.rollback_to(snapshot);
    }

    pub fn names(&self) -> &ExpertTensorNames {
        &self.names
    }

    pub fn ranges(&self) -> &[ExpertFileRanges] {
        &self.ranges
    }

    /// All expert ids `0..num_experts` that are not currently resident in the
    /// slot table, in ascending order.
    pub fn non_resident_experts(&self) -> Vec<u16> {
        (0..self.layout.num_experts)
            .map(|e| e as u16)
            .filter(|&e| self.slot_for(e).is_none())
            .collect()
    }

    /// Resolve a batch against the wrapped slot table.
    pub fn resolve_or_plan(&mut self, expert_ids: &[u16]) -> ResolvePlan {
        self.table.resolve_or_plan(expert_ids)
    }

    /// Admission-filtered decode resolution against the wrapped slot table.
    pub fn resolve_with_admission(
        &mut self,
        needed: &[u16],
        max_probation: usize,
    ) -> AdmissionResolvePlan {
        self.table.resolve_with_admission(needed, max_probation)
    }

    /// Refresh recency/frequency for resident experts without allocation.
    pub fn touch_resident(&mut self, expert_ids: &[u16]) -> usize {
        self.table.touch_resident(expert_ids)
    }

    /// Update LFU/use counts for resident experts touched by a zero-eviction
    /// staged prefill pass without allocating or evicting any slot.
    pub fn record_resident_hits(&mut self, hits: &[u16]) {
        let _ = self.table.touch_resident(hits);
    }

    /// Feed prefill-routed expert ids back into slot-table hotness metadata.
    ///
    /// Resident experts have their recency/frequency refreshed through
    /// `touch_resident`; non-resident cold experts get their `decayed_uses`
    /// hotness incremented once per route occurrence through
    /// `SlotTable::record_cold_uses` **without** changing residency, slot
    /// assignments, or pins. This lets experts heavily routed by the current
    /// prompt rank higher for decode admission and residency rebalancing.
    pub fn record_prefill_routed_experts(&mut self, routed_experts: &[u32]) {
        if routed_experts.is_empty() {
            return;
        }
        let num_experts = self.layout.num_experts;
        let mut resident_hits = Vec::new();
        let mut cold_uses = Vec::new();
        for &raw in routed_experts {
            let Ok(id) = u16::try_from(raw) else {
                continue;
            };
            if (id as usize) >= num_experts {
                continue;
            }
            if self.table.slot_for(id).is_some() {
                resident_hits.push(id);
            } else {
                cold_uses.push(id);
            }
        }
        if !resident_hits.is_empty() {
            let _ = self.table.touch_resident(&resident_hits);
        }
        if !cold_uses.is_empty() {
            let _ = self.table.record_cold_uses(&cold_uses);
        }
    }

    /// Zero-allocation read-only all-hit lookup for a decode route batch.
    ///
    /// On success, writes each routed expert's resident slot into `out_slots`
    /// and returns `true` without cloning a `SlotTableSnapshot` and without
    /// touching residency, pins, hit counters, or hotness metadata. Returns
    /// `false` and leaves `out_slots` untouched if `out_slots` is too short or
    /// any routed expert is out of range or non-resident.
    pub fn try_map_all_resident_hits(&mut self, experts: &[u32], out_slots: &mut [u32]) -> bool {
        if out_slots.len() < experts.len() {
            return false;
        }
        for &raw in experts {
            let Ok(id) = u16::try_from(raw) else {
                return false;
            };
            if self.table.slot_for(id).is_none() {
                return false;
            }
        }
        for (dst, &raw) in out_slots.iter_mut().zip(experts.iter()) {
            let id = raw as u16;
            let slot = self
                .table
                .slot_for(id)
                .expect("validated resident expert must still be resident");
            *dst = slot as u32;
        }
        true
    }

    /// Current slot for `expert_id`, if resident.
    pub fn slot_for(&self, expert_id: u16) -> Option<u16> {
        self.table.slot_for(expert_id)
    }

    /// Whether every routed expert of this layer is currently resident.
    pub fn is_fully_resident(&self) -> bool {
        self.table.is_fully_resident()
    }

    pub fn w1_w(&self) -> &Buffer {
        &self.w1_w
    }
    pub fn w1_s(&self) -> &Buffer {
        &self.w1_s
    }
    pub fn w3_w(&self) -> &Buffer {
        &self.w3_w
    }
    pub fn w3_s(&self) -> &Buffer {
        &self.w3_s
    }
    pub fn w2_w(&self) -> &Buffer {
        &self.w2_w
    }
    pub fn w2_s(&self) -> &Buffer {
        &self.w2_s
    }

    pub fn w1_w_buffer(&self) -> &Buffer {
        &self.w1_w
    }
    pub fn w1_s_buffer(&self) -> &Buffer {
        &self.w1_s
    }
    pub fn w3_w_buffer(&self) -> &Buffer {
        &self.w3_w
    }
    pub fn w3_s_buffer(&self) -> &Buffer {
        &self.w3_s
    }
    pub fn w2_w_buffer(&self) -> &Buffer {
        &self.w2_w
    }
    pub fn w2_s_buffer(&self) -> &Buffer {
        &self.w2_s
    }

    /// Open every shard referenced by this layer as `MTLIOFileHandle`s.
    pub fn open_shard_files(&self, device: &Device) -> Result<HashMap<PathBuf, IoFileHandle>> {
        let mut seen = HashSet::new();
        let mut paths = Vec::new();
        for ranges in &self.ranges {
            for range in [
                &ranges.w1_weight,
                &ranges.w1_scale,
                &ranges.w3_weight,
                &ranges.w3_scale,
                &ranges.w2_weight,
                &ranges.w2_scale,
            ] {
                if seen.insert(range.path.clone()) {
                    paths.push(range.path.clone());
                }
            }
        }
        let mut handles = HashMap::with_capacity(paths.len());
        for path in paths {
            let handle = device.open_io_file(&path)?;
            handles.insert(path, handle);
        }
        Ok(handles)
    }

    /// Pre-warm `expert_ids` into this layer's pool, returning how many experts
    /// had to be fetched from the checkpoint.
    ///
    /// Runs all weight and E8M0 scale loads in parallel across the persistent
    /// `F_NOCACHE` `pread` worker pool in bounded waves so bulk warming of
    /// ~200+ GiB of experts bypasses the macOS unified file page cache, keeps
    /// memory flat, and never triggers Jetsam OOM.
    pub fn warm_experts(
        &mut self,
        _store: &SafetensorsStore,
        _io_queue: &IoCommandQueue,
        _io_files: &HashMap<PathBuf, IoFileHandle>,
        expert_ids: &[u16],
    ) -> Result<usize> {
        let snapshot = self.snapshot_slot_table();
        let plan = self.resolve_or_plan(expert_ids);
        let fetched = plan.misses.len();
        for chunk in plan.misses.chunks(WARM_CHUNK_EXPERTS) {
            if let Err(err) = self.load_misses_nocache(chunk) {
                self.rollback_slot_allocations(&snapshot);
                return Err(err);
            }
        }
        Ok(fetched)
    }

    /// Resize this layer's resident expert slot buffers to `new_capacity`
    /// (clamped to `layout.num_experts`), replacing one matrix buffer at a
    /// time in `[w1_w, w1_s, w3_w, w3_s, w2_w, w2_s]` order.
    ///
    /// For each matrix, allocates a single replacement buffer, copies surviving
    /// slots from `old_slot` to `new_slot`, swaps it into `self`, invokes
    /// `on_replace(&old_buf, &new_buf)` (e.g. so the caller can incrementally
    /// update an `MTLResidencySet`), and drops `old_buf` before allocating the
    /// next matrix. Any newly promoted experts are loaded directly from SSD
    /// via the parallel `F_NOCACHE` `pread` pool once the resized buffers are
    /// in place.
    pub fn resize_capacity(
        &mut self,
        device: &Device,
        new_capacity: usize,
    ) -> Result<ResizePoolOutcome> {
        self.resize_capacity_with_hook(device, new_capacity, |_, _| {})
    }

    /// Matrix-by-matrix variant of [`Self::resize_capacity`] invoking
    /// `on_replace(&old_buf, &new_buf)` immediately after each individual
    /// buffer swap and immediately before `old_buf` is dropped.
    pub fn resize_capacity_with_hook<H>(
        &mut self,
        device: &Device,
        new_capacity: usize,
        on_replace: H,
    ) -> Result<ResizePoolOutcome>
    where
        H: FnMut(&Buffer, &Buffer),
    {
        self.resize_capacity_with_alloc_and_hook(
            new_capacity,
            |len| Ok(device.new_buffer(len)?),
            on_replace,
        )
    }

    #[cfg(test)]
    fn resize_capacity_with_alloc<F>(
        &mut self,
        new_capacity: usize,
        alloc: F,
    ) -> Result<ResizePoolOutcome>
    where
        F: FnMut(usize) -> Result<Buffer>,
    {
        self.resize_capacity_with_alloc_and_hook(new_capacity, alloc, |_, _| {})
    }

    fn resize_capacity_with_alloc_and_hook<F, H>(
        &mut self,
        new_capacity: usize,
        mut alloc: F,
        mut on_replace: H,
    ) -> Result<ResizePoolOutcome>
    where
        F: FnMut(usize) -> Result<Buffer>,
        H: FnMut(&Buffer, &Buffer),
    {
        let target_capacity = new_capacity.min(self.layout.num_experts);
        let old_capacity = self.table.max_capacity();
        if target_capacity == old_capacity {
            return Ok(ResizePoolOutcome {
                old_capacity,
                new_capacity: target_capacity,
                kept: self.table.resident_count(),
                evicted: 0,
                promoted: 0,
            });
        }

        let w1_w_bytes = self.layout.w1_weight_bytes();
        let w1_s_bytes = self.layout.w1_scale_bytes();
        let w3_w_bytes = self.layout.w3_weight_bytes();
        let w3_s_bytes = self.layout.w3_scale_bytes();
        let w2_w_bytes = self.layout.w2_weight_bytes();
        let w2_s_bytes = self.layout.w2_scale_bytes();

        let w1_w_len = checked_len(target_capacity, w1_w_bytes, "w1_w")?;
        let w1_s_len = checked_len(target_capacity, w1_s_bytes, "w1_s")?;
        let w3_w_len = checked_len(target_capacity, w3_w_bytes, "w3_w")?;
        let w3_s_len = checked_len(target_capacity, w3_s_bytes, "w3_s")?;
        let w2_w_len = checked_len(target_capacity, w2_w_bytes, "w2_w")?;
        let w2_s_len = checked_len(target_capacity, w2_s_bytes, "w2_s")?;

        let growing = target_capacity > old_capacity;
        let snapshot = self.table.snapshot();
        let plan = self.table.resize_capacity(target_capacity);

        // Pre-validate all copy ranges before allocating or replacing any buffer.
        let bounds_res = (|| -> Result<()> {
            validate_copy_slots_bounds(
                self.w1_w.len(),
                w1_w_len,
                &plan.kept_slot_moves,
                w1_w_bytes,
            )?;
            validate_copy_slots_bounds(
                self.w1_s.len(),
                w1_s_len,
                &plan.kept_slot_moves,
                w1_s_bytes,
            )?;
            validate_copy_slots_bounds(
                self.w3_w.len(),
                w3_w_len,
                &plan.kept_slot_moves,
                w3_w_bytes,
            )?;
            validate_copy_slots_bounds(
                self.w3_s.len(),
                w3_s_len,
                &plan.kept_slot_moves,
                w3_s_bytes,
            )?;
            validate_copy_slots_bounds(
                self.w2_w.len(),
                w2_w_len,
                &plan.kept_slot_moves,
                w2_w_bytes,
            )?;
            validate_copy_slots_bounds(
                self.w2_s.len(),
                w2_s_len,
                &plan.kept_slot_moves,
                w2_s_bytes,
            )?;
            Ok(())
        })();
        if let Err(err) = bounds_res {
            self.table.rollback_to(&snapshot);
            return Err(err);
        }

        // Validate promoted experts and pre-open required shards before swapping
        // any buffer so missing shards fail with zero allocations or swaps.
        let misses: Vec<MissSlot> = plan
            .promoted_experts
            .iter()
            .map(|&(target_slot, expert_id)| MissSlot {
                expert_id,
                target_slot,
                evicted_expert: None,
            })
            .collect();
        if !misses.is_empty() {
            let preopen_res = (|| -> Result<()> {
                validate_miss_batch(&misses, self.ranges.len(), target_capacity)?;
                let w1_raw = self.layout.w1_scale_raw_bytes();
                let w2_raw = self.layout.w2_scale_raw_bytes();
                for miss in &misses {
                    let r = &self.ranges[miss.expert_id as usize];
                    for (range, expected_len) in [
                        (&r.w1_weight, w1_w_bytes),
                        (&r.w3_weight, w3_w_bytes),
                        (&r.w2_weight, w2_w_bytes),
                        (&r.w1_scale, w1_raw),
                        (&r.w3_scale, w1_raw),
                        (&r.w2_scale, w2_raw),
                    ] {
                        if range.byte_len != expected_len {
                            return Err(OffloadError::InvalidArgument(format!(
                                "tensor range {} has {} bytes, expected {expected_len}",
                                range.path.display(),
                                range.byte_len
                            )));
                        }
                        let _ = cached_scale_file(&mut self.scale_files, &range.path)?;
                    }
                }
                Ok(())
            })();
            if let Err(err) = preopen_res {
                self.table.rollback_to(&snapshot);
                return Err(err);
            }
        }

        // Resize one matrix at a time in [w1_w, w1_s, w3_w, w3_s, w2_w, w2_s]
        // order, dropping each old buffer before allocating the next matrix so
        // peak transient RAM is bounded to a single matrix of one layer.
        let swap_res: std::result::Result<(), (usize, &'static str, OffloadError)> = (|| {
            let matrices = [
                ("w1_w", &mut self.w1_w, w1_w_bytes, w1_w_len),
                ("w1_s", &mut self.w1_s, w1_s_bytes, w1_s_len),
                ("w3_w", &mut self.w3_w, w3_w_bytes, w3_w_len),
                ("w3_s", &mut self.w3_s, w3_s_bytes, w3_s_len),
                ("w2_w", &mut self.w2_w, w2_w_bytes, w2_w_len),
                ("w2_s", &mut self.w2_s, w2_s_bytes, w2_s_len),
            ];
            for (idx, (name, slot_buf, slot_bytes, new_len)) in matrices.into_iter().enumerate() {
                let mut new_buf = alloc(new_len).map_err(|err| (idx, name, err))?;
                if new_buf.len() < new_len {
                    return Err((
                        idx,
                        name,
                        OffloadError::BufferTooSmall {
                            offset: 0,
                            needed: new_len,
                            available: new_buf.len(),
                        },
                    ));
                }
                copy_kept_slots(
                    slot_buf.as_bytes(),
                    new_buf.as_bytes_mut(),
                    &plan.kept_slot_moves,
                    slot_bytes,
                )
                .map_err(|err| (idx, name, err))?;
                let old_buf = std::mem::replace(slot_buf, new_buf);
                on_replace(&old_buf, slot_buf);
                drop(old_buf);
            }
            Ok(())
        })();
        if let Err((idx, name, err)) = swap_res {
            if growing || idx == 0 {
                // On grow, slots 0..old_capacity were preserved 1:1 with zero
                // reindexing, so rolling back the slot table keeps all
                // previously resident experts intact across all 6 buffers.
                self.table.rollback_to(&snapshot);
            } else {
                eprintln!(
                    "[offload] partial shrink failure on {name} after replacing {idx}/6 buffers: {err}"
                );
            }
            return Err(err);
        }

        if !misses.is_empty() {
            let regions = SlotBufferRegions {
                w1_w: BufferRegion::from_buffer(&self.w1_w),
                w1_s: BufferRegion::from_buffer(&self.w1_s),
                w3_w: BufferRegion::from_buffer(&self.w3_w),
                w3_s: BufferRegion::from_buffer(&self.w3_s),
                w2_w: BufferRegion::from_buffer(&self.w2_w),
                w2_s: BufferRegion::from_buffer(&self.w2_s),
            };
            for chunk in misses.chunks(WARM_CHUNK_EXPERTS) {
                let jobs = match self.build_miss_io_jobs_for_regions(
                    chunk,
                    target_capacity,
                    regions,
                    false,
                ) {
                    Ok(jobs) => jobs,
                    Err(err) => {
                        self.table.rollback_to(&snapshot);
                        return Err(err);
                    }
                };
                if let Err(err) = run_io_jobs(jobs) {
                    self.table.rollback_to(&snapshot);
                    return Err(err);
                }
            }
        }

        Ok(ResizePoolOutcome {
            old_capacity: plan.old_capacity,
            new_capacity: plan.new_capacity,
            kept: plan.kept_slot_moves.len(),
            evicted: plan.evicted_experts.len(),
            promoted: plan.promoted_experts.len(),
        })
    }

    /// Zero-churn lazy variant of [`Self::resize_capacity`] designed for memory
    /// lending and restore on near-full UMA systems.
    ///
    /// - Uses `promote_on_grow = false` so growing performs **zero** SSD reads
    ///   and leaves newly added slots `old_cap..new_cap` empty/untouched.
    /// - **Small grow (`old_len <= 512 MiB` for all 6 matrices):** stages only
    ///   kept slots into temporary CPU `Vec<u8>`s, invokes `on_remove` once
    ///   with all 6 old buffers (allowing one residency-set `commit()` before
    ///   `mark_purgeable_empty()`), swaps in tiny 64-byte dummy buffers and
    ///   drops all 6 old buffers *before* allocating any replacement buffer,
    ///   copies kept slots back into `0..old_cap` (leaving empty tail pages
    ///   untouched), installs all 6 new buffers, and invokes `on_add` once.
    /// - **Shrink:** swaps all 6 matrices one at a time, invokes `on_remove`
    ///   once with all 6 old buffers, drops them, and invokes `on_add` once
    ///   with all 6 new buffers (with full rollback if any allocation fails).
    /// - **Large grow (any matrix `> 512 MiB`):** resizes matrix-by-matrix to
    ///   bound peak transient UMA to a single matrix, calling `on_remove`,
    ///   dropping `old_buf`, and calling `on_add` per matrix.
    pub fn resize_capacity_lazy_with_hooks<R, A>(
        &mut self,
        device: &Device,
        new_capacity: usize,
        on_remove: R,
        on_add: A,
    ) -> Result<ResizePoolOutcome>
    where
        R: FnMut(&[&Buffer]),
        A: FnMut(&[&Buffer]),
    {
        self.resize_capacity_lazy_with_alloc_and_hooks_with_threshold(
            new_capacity,
            GROW_STAGING_MAX_BYTES,
            |len| Ok(device.new_buffer(len)?),
            on_remove,
            on_add,
        )
    }

    fn resize_capacity_lazy_with_alloc_and_hooks_with_threshold<F, R, A>(
        &mut self,
        new_capacity: usize,
        staging_max_bytes: usize,
        mut alloc: F,
        mut on_remove: R,
        mut on_add: A,
    ) -> Result<ResizePoolOutcome>
    where
        F: FnMut(usize) -> Result<Buffer>,
        R: FnMut(&[&Buffer]),
        A: FnMut(&[&Buffer]),
    {
        let target_capacity = new_capacity.min(self.layout.num_experts);
        let old_capacity = self.table.max_capacity();
        if target_capacity == old_capacity {
            return Ok(ResizePoolOutcome {
                old_capacity,
                new_capacity: target_capacity,
                kept: self.table.resident_count(),
                evicted: 0,
                promoted: 0,
            });
        }

        let slot_bytes = [
            self.layout.w1_weight_bytes(),
            self.layout.w1_scale_bytes(),
            self.layout.w3_weight_bytes(),
            self.layout.w3_scale_bytes(),
            self.layout.w2_weight_bytes(),
            self.layout.w2_scale_bytes(),
        ];
        let names = ["w1_w", "w1_s", "w3_w", "w3_s", "w2_w", "w2_s"];
        let new_lens = [
            checked_len(target_capacity, slot_bytes[0], names[0])?,
            checked_len(target_capacity, slot_bytes[1], names[1])?,
            checked_len(target_capacity, slot_bytes[2], names[2])?,
            checked_len(target_capacity, slot_bytes[3], names[3])?,
            checked_len(target_capacity, slot_bytes[4], names[4])?,
            checked_len(target_capacity, slot_bytes[5], names[5])?,
        ];
        let old_lens = [
            self.w1_w.len(),
            self.w1_s.len(),
            self.w3_w.len(),
            self.w3_s.len(),
            self.w2_w.len(),
            self.w2_s.len(),
        ];

        let growing = target_capacity > old_capacity;
        let snapshot = self.table.snapshot();
        let plan = self.table.resize_capacity_with_options(target_capacity, false);

        for i in 0..6 {
            if let Err(err) = validate_copy_slots_bounds(
                old_lens[i],
                new_lens[i],
                &plan.kept_slot_moves,
                slot_bytes[i],
            ) {
                self.table.rollback_to(&snapshot);
                return Err(err);
            }
        }

        if growing && old_lens.iter().all(|&len| len <= staging_max_bytes) {
            let staged_res = (|| -> Result<Vec<Vec<u8>>> {
                let srcs = [
                    self.w1_w.as_bytes(),
                    self.w1_s.as_bytes(),
                    self.w3_w.as_bytes(),
                    self.w3_s.as_bytes(),
                    self.w2_w.as_bytes(),
                    self.w2_s.as_bytes(),
                ];
                let mut staged = Vec::with_capacity(6);
                for i in 0..6 {
                    staged.push(stage_kept_slots(
                        srcs[i],
                        &plan.kept_slot_moves,
                        slot_bytes[i],
                    )?);
                }
                Ok(staged)
            })();
            let staged = match staged_res {
                Ok(staged) => staged,
                Err(err) => {
                    self.table.rollback_to(&snapshot);
                    return Err(err);
                }
            };

            let mut dummies = Vec::with_capacity(6);
            for _ in 0..6 {
                match alloc(GROW_DUMMY_BUFFER_BYTES) {
                    Ok(buf) => dummies.push(buf),
                    Err(err) => {
                        self.table.rollback_to(&snapshot);
                        return Err(err);
                    }
                }
            }

            on_remove(&[
                &self.w1_w,
                &self.w1_s,
                &self.w3_w,
                &self.w3_s,
                &self.w2_w,
                &self.w2_s,
            ]);

            let mut dummy_iter = dummies.into_iter();
            let old_w1_w = std::mem::replace(&mut self.w1_w, dummy_iter.next().unwrap());
            let old_w1_s = std::mem::replace(&mut self.w1_s, dummy_iter.next().unwrap());
            let old_w3_w = std::mem::replace(&mut self.w3_w, dummy_iter.next().unwrap());
            let old_w3_s = std::mem::replace(&mut self.w3_s, dummy_iter.next().unwrap());
            let old_w2_w = std::mem::replace(&mut self.w2_w, dummy_iter.next().unwrap());
            let old_w2_s = std::mem::replace(&mut self.w2_s, dummy_iter.next().unwrap());
            drop((old_w1_w, old_w1_s, old_w3_w, old_w3_s, old_w2_w, old_w2_s));

            let new_bufs_res = (|| -> Result<Vec<Buffer>> {
                let mut new_bufs = Vec::with_capacity(6);
                for i in 0..6 {
                    let mut new_buf = alloc(new_lens[i])?;
                    if new_buf.len() < new_lens[i] {
                        return Err(OffloadError::BufferTooSmall {
                            offset: 0,
                            needed: new_lens[i],
                            available: new_buf.len(),
                        });
                    }
                    restore_staged_slots(
                        &staged[i],
                        new_buf.as_bytes_mut(),
                        &plan.kept_slot_moves,
                        slot_bytes[i],
                    )?;
                    new_bufs.push(new_buf);
                }
                Ok(new_bufs)
            })();

            let new_bufs = match new_bufs_res {
                Ok(new_bufs) => {
                    drop(staged);
                    new_bufs
                }
                Err(err) => {
                    // Best-effort restore of the previous buffers from staged CPU bytes
                    // so a failed grow never leaves 64-byte dummy buffers mapped.
                    let restore_res = (|| -> Result<Vec<Buffer>> {
                        let mut restored = Vec::with_capacity(6);
                        for i in 0..6 {
                            let mut buf = alloc(old_lens[i])?;
                            if buf.len() < old_lens[i] {
                                return Err(OffloadError::BufferTooSmall {
                                    offset: 0,
                                    needed: old_lens[i],
                                    available: buf.len(),
                                });
                            }
                            let moves_identity: Vec<(u16, u16, u16)> = plan
                                .kept_slot_moves
                                .iter()
                                .map(|&(old_slot, _, exp)| (old_slot, old_slot, exp))
                                .collect();
                            restore_staged_slots(
                                &staged[i],
                                buf.as_bytes_mut(),
                                &moves_identity,
                                slot_bytes[i],
                            )?;
                            restored.push(buf);
                        }
                        Ok(restored)
                    })();
                    if let Ok(restored) = restore_res {
                        let mut it = restored.into_iter();
                        self.w1_w = it.next().unwrap();
                        self.w1_s = it.next().unwrap();
                        self.w3_w = it.next().unwrap();
                        self.w3_s = it.next().unwrap();
                        self.w2_w = it.next().unwrap();
                        self.w2_s = it.next().unwrap();
                        self.table.rollback_to(&snapshot);
                        on_add(&[
                            &self.w1_w,
                            &self.w1_s,
                            &self.w3_w,
                            &self.w3_s,
                            &self.w2_w,
                            &self.w2_s,
                        ]);
                    } else {
                        let _ = self.table.resize_capacity_with_options(0, false);
                    }
                    return Err(err);
                }
            };

            let mut it = new_bufs.into_iter();
            self.w1_w = it.next().unwrap();
            self.w1_s = it.next().unwrap();
            self.w3_w = it.next().unwrap();
            self.w3_s = it.next().unwrap();
            self.w2_w = it.next().unwrap();
            self.w2_s = it.next().unwrap();
            on_add(&[
                &self.w1_w,
                &self.w1_s,
                &self.w3_w,
                &self.w3_s,
                &self.w2_w,
                &self.w2_s,
            ]);
        } else if !growing {
            let mut old_bufs = Vec::with_capacity(6);
            let swap_res: std::result::Result<(), (usize, &'static str, OffloadError)> = (|| {
                let matrices = [
                    (names[0], &mut self.w1_w, slot_bytes[0], new_lens[0]),
                    (names[1], &mut self.w1_s, slot_bytes[1], new_lens[1]),
                    (names[2], &mut self.w3_w, slot_bytes[2], new_lens[2]),
                    (names[3], &mut self.w3_s, slot_bytes[3], new_lens[3]),
                    (names[4], &mut self.w2_w, slot_bytes[4], new_lens[4]),
                    (names[5], &mut self.w2_s, slot_bytes[5], new_lens[5]),
                ];
                for (idx, (name, slot_buf, slot_len, new_len)) in matrices.into_iter().enumerate() {
                    let mut new_buf = alloc(new_len).map_err(|err| (idx, name, err))?;
                    if new_buf.len() < new_len {
                        return Err((
                            idx,
                            name,
                            OffloadError::BufferTooSmall {
                                offset: 0,
                                needed: new_len,
                                available: new_buf.len(),
                            },
                        ));
                    }
                    copy_kept_slots(
                        slot_buf.as_bytes(),
                        new_buf.as_bytes_mut(),
                        &plan.kept_slot_moves,
                        slot_len,
                    )
                    .map_err(|err| (idx, name, err))?;
                    old_bufs.push(std::mem::replace(slot_buf, new_buf));
                }
                Ok(())
            })();
            if let Err((idx, name, err)) = swap_res {
                let fields = [
                    &mut self.w1_w,
                    &mut self.w1_s,
                    &mut self.w3_w,
                    &mut self.w3_s,
                    &mut self.w2_w,
                    &mut self.w2_s,
                ];
                for (field, old_buf) in fields.into_iter().zip(old_bufs.into_iter()) {
                    *field = old_buf;
                }
                self.table.rollback_to(&snapshot);
                eprintln!(
                    "[offload] lazy shrink failed on {name} after staging {idx}/6 buffers (rolled back): {err}"
                );
                return Err(err);
            }
            {
                let old_refs: Vec<&Buffer> = old_bufs.iter().collect();
                on_remove(&old_refs);
            }
            drop(old_bufs);
            on_add(&[
                &self.w1_w,
                &self.w1_s,
                &self.w3_w,
                &self.w3_s,
                &self.w2_w,
                &self.w2_s,
            ]);
        } else {
            let swap_res: std::result::Result<(), OffloadError> = (|| {
                let matrices = [
                    (&mut self.w1_w, slot_bytes[0], new_lens[0]),
                    (&mut self.w1_s, slot_bytes[1], new_lens[1]),
                    (&mut self.w3_w, slot_bytes[2], new_lens[2]),
                    (&mut self.w3_s, slot_bytes[3], new_lens[3]),
                    (&mut self.w2_w, slot_bytes[4], new_lens[4]),
                    (&mut self.w2_s, slot_bytes[5], new_lens[5]),
                ];
                for (slot_buf, slot_len, new_len) in matrices {
                    let mut new_buf = alloc(new_len)?;
                    if new_buf.len() < new_len {
                        return Err(OffloadError::BufferTooSmall {
                            offset: 0,
                            needed: new_len,
                            available: new_buf.len(),
                        });
                    }
                    copy_kept_slots(
                        slot_buf.as_bytes(),
                        new_buf.as_bytes_mut(),
                        &plan.kept_slot_moves,
                        slot_len,
                    )?;
                    let old_buf = std::mem::replace(slot_buf, new_buf);
                    on_remove(&[&old_buf]);
                    drop(old_buf);
                    on_add(&[slot_buf]);
                }
                Ok(())
            })();
            if let Err(err) = swap_res {
                // On grow, slots 0..old_capacity were preserved 1:1 with zero
                // reindexing, so rolling back the slot table keeps all
                // previously resident experts intact across all 6 buffers.
                self.table.rollback_to(&snapshot);
                return Err(err);
            }
        }

        Ok(ResizePoolOutcome {
            old_capacity: plan.old_capacity,
            new_capacity: plan.new_capacity,
            kept: plan.kept_slot_moves.len(),
            evicted: plan.evicted_experts.len(),
            promoted: 0,
        })
    }

    /// Validate `misses` and build the full weight + scale `pread` job list,
    /// pre-opening and caching every required `F_NOCACHE` file on the calling
    /// thread before any worker is dispatched.
    fn build_miss_io_jobs(
        &mut self,
        misses: &[MissSlot],
        decode_cached: bool,
    ) -> Result<Vec<IoJob>> {
        let max_cap = self.table.max_capacity();
        let regions = SlotBufferRegions {
            w1_w: BufferRegion::from_buffer(&self.w1_w),
            w1_s: BufferRegion::from_buffer(&self.w1_s),
            w3_w: BufferRegion::from_buffer(&self.w3_w),
            w3_s: BufferRegion::from_buffer(&self.w3_s),
            w2_w: BufferRegion::from_buffer(&self.w2_w),
            w2_s: BufferRegion::from_buffer(&self.w2_s),
        };
        self.build_miss_io_jobs_for_regions(misses, max_cap, regions, decode_cached)
    }

    fn build_miss_io_jobs_for_regions(
        &mut self,
        misses: &[MissSlot],
        max_cap: usize,
        regions: SlotBufferRegions,
        decode_cached: bool,
    ) -> Result<Vec<IoJob>> {
        validate_miss_batch(misses, self.ranges.len(), max_cap)?;
        let layout = self.layout;
        let packed = layout.use_packed_scales;
        let w1w_bytes = layout.w1_weight_bytes();
        let w3w_bytes = layout.w3_weight_bytes();
        let w2w_bytes = layout.w2_weight_bytes();
        let w1s_bytes = layout.w1_scale_bytes();
        let w3s_bytes = layout.w3_scale_bytes();
        let w2s_bytes = layout.w2_scale_bytes();
        let w1_rows = layout.inter_dim;
        let w1_cols = layout.dim / 32;
        let w2_rows = layout.dim;
        let w2_cols = layout.inter_dim / 32;
        let w1_raw = w1_rows.checked_mul(w1_cols).ok_or_else(|| {
            OffloadError::InvalidArgument(format!(
                "raw scale length overflow for {w1_rows} rows x {w1_cols} cols"
            ))
        })?;
        let w2_raw = w2_rows.checked_mul(w2_cols).ok_or_else(|| {
            OffloadError::InvalidArgument(format!(
                "raw scale length overflow for {w2_rows} rows x {w2_cols} cols"
            ))
        })?;
        let w1_w_region = regions.w1_w;
        let w3_w_region = regions.w3_w;
        let w2_w_region = regions.w2_w;
        let w1_s_region = regions.w1_s;
        let w3_s_region = regions.w3_s;
        let w2_s_region = regions.w2_s;
        let Self {
            ranges,
            scale_files,
            decode_files,
            ..
        } = self;
        let files = if decode_cached {
            decode_files
        } else {
            scale_files
        };
        let mut jobs = Vec::with_capacity(misses.len() * 6);
        let split_raw = misses.len() <= DECODE_IO_SPLIT_MAX_MISSES;
        for miss in misses {
            let expert = miss.expert_id as usize;
            let slot = miss.target_slot as usize;
            let r = &ranges[expert];
            let (addr, len) = w1_w_region.slot_addr(slot, w1w_bytes)?;
            push_io_job(
                &mut jobs,
                files,
                &r.w1_weight,
                w1w_bytes,
                IoJobKind::Raw,
                addr,
                len,
                decode_cached,
                split_raw,
            )?;
            let (addr, len) = w3_w_region.slot_addr(slot, w3w_bytes)?;
            push_io_job(
                &mut jobs,
                files,
                &r.w3_weight,
                w3w_bytes,
                IoJobKind::Raw,
                addr,
                len,
                decode_cached,
                split_raw,
            )?;
            let (addr, len) = w2_w_region.slot_addr(slot, w2w_bytes)?;
            push_io_job(
                &mut jobs,
                files,
                &r.w2_weight,
                w2w_bytes,
                IoJobKind::Raw,
                addr,
                len,
                decode_cached,
                split_raw,
            )?;
            let scale_kind = |rows, orig_cols| IoJobKind::Scale {
                rows,
                orig_cols,
                packed,
            };
            let (addr, len) = w1_s_region.slot_addr(slot, w1s_bytes)?;
            push_io_job(
                &mut jobs,
                files,
                &r.w1_scale,
                w1_raw,
                scale_kind(w1_rows, w1_cols),
                addr,
                len,
                decode_cached,
                split_raw,
            )?;
            let (addr, len) = w3_s_region.slot_addr(slot, w3s_bytes)?;
            push_io_job(
                &mut jobs,
                files,
                &r.w3_scale,
                w1_raw,
                scale_kind(w1_rows, w1_cols),
                addr,
                len,
                decode_cached,
                split_raw,
            )?;
            let (addr, len) = w2_s_region.slot_addr(slot, w2s_bytes)?;
            push_io_job(
                &mut jobs,
                files,
                &r.w2_scale,
                w2_raw,
                scale_kind(w2_rows, w2_cols),
                addr,
                len,
                decode_cached,
                split_raw,
            )?;
        }
        Ok(jobs)
    }

    /// Load missed experts' weights and scales through the parallel
    /// `F_NOCACHE` `pread` pool.
    fn load_misses_nocache(&mut self, misses: &[MissSlot]) -> Result<()> {
        let jobs = self.build_miss_io_jobs(misses, false)?;
        run_io_jobs(jobs)
    }

    /// Load missed experts' weights and scales through the parallel
    /// `F_RDAHEAD=0` decode-cached `pread` pool (unless `BF_DECODE_NOCACHE=1`).
    fn load_misses_decode_cached(&mut self, misses: &[MissSlot]) -> Result<()> {
        let decode_cached = !decode_nocache_enabled();
        let jobs = self.build_miss_io_jobs(misses, decode_cached)?;
        run_io_jobs(jobs)
    }

    /// Submit the exact same decode-cached (`F_RDAHEAD=0`) parallel `pread` +
    /// 3-bit scale-packing jobs into this pool's resident Metal buffers on the
    /// persistent 24-worker pool (overrideable via `BF_EXPERT_IO_WORKERS`) and
    /// return immediately.
    ///
    /// Setting `BF_DECODE_NOCACHE=1` (or `true`) switches the handles to
    /// `F_NOCACHE=1 + F_RDAHEAD=0` direct DMA; batches of up to 6 misses also
    /// split each large raw weight read into `<= 2 MiB` aligned sub-jobs.
    ///
    /// The returned handle must be joined with [`PendingResidentMissLoad::finish`]
    /// (or dropped) before reading the miss slots on the GPU. Slots belonging
    /// to `hits` from the same [`AdmissionResolvePlan`] are protected and can
    /// be read concurrently by the GPU while these reads are in flight.
    pub fn start_fetch_misses_decode_async(
        &mut self,
        _store: &SafetensorsStore,
        misses: &[MissSlot],
    ) -> Result<PendingResidentMissLoad> {
        if misses.is_empty() {
            return Ok(PendingResidentMissLoad { batch: None });
        }
        let decode_cached = !decode_nocache_enabled();
        let jobs = self.build_miss_io_jobs(misses, decode_cached)?;
        Ok(PendingResidentMissLoad {
            batch: submit_io_jobs_async(jobs),
        })
    }

    /// Stream missed experts' MXFP4 weights into the slot buffers and load/pack
    /// their E8M0 scales.
    ///
    /// When `signal` is `None` (the synchronous runtime cold-miss path), all
    /// `6 * misses.len()` weight and scale `pread`s execute concurrently
    /// through the persistent `F_NOCACHE` worker pool directly into disjoint
    /// Metal slot buffer slices.
    ///
    /// When `signal` is `Some`, all missed experts' `w1`, `w3`, and `w2`
    /// weight loads are validated and submitted together in a single
    /// `MTLIOCommandBuffer` with an internal barrier, and
    /// `load_buffers_batch_async` signals `(event, value)` once after every
    /// load in the batch completes while host scale preads and 3-bit packing
    /// overlap with NVMe DMA.
    pub fn fetch_misses_io(
        &mut self,
        _store: &SafetensorsStore,
        io_queue: &IoCommandQueue,
        io_files: &HashMap<PathBuf, IoFileHandle>,
        misses: &[MissSlot],
        signal: Option<(&SharedEvent, u64)>,
    ) -> Result<()> {
        if misses.is_empty() {
            return Ok(());
        }
        if signal.is_none() {
            return if decode_nocache_enabled() {
                self.load_misses_nocache(misses)
            } else {
                self.load_misses_decode_cached(misses)
            };
        }
        let max_cap = self.table.max_capacity();
        validate_miss_batch(misses, self.ranges.len(), max_cap)?;
        let w1w_bytes = self.layout.w1_weight_bytes();
        let w3w_bytes = self.layout.w3_weight_bytes();
        let w2w_bytes = self.layout.w2_weight_bytes();

        let internal_signal = if signal.is_none() {
            let value = self.io_event_value.wrapping_add(1).max(1);
            self.io_event_value = value;
            Some(value)
        } else {
            None
        };

        // Phase 1+2: Validate all misses, collect all weight load ops into one
        // atomic batch, and submit it asynchronously.
        let wait_value = {
            let mut ops = Vec::with_capacity(misses.len() * 3);
            for miss in misses {
                let expert = miss.expert_id as usize;
                if expert >= self.ranges.len() {
                    return Err(OffloadError::InvalidArgument(format!(
                        "expert id {} out of range ({} experts)",
                        expert,
                        self.ranges.len()
                    )));
                }
                let slot = miss.target_slot as usize;
                if slot >= max_cap {
                    return Err(OffloadError::SlotOutOfRange {
                        slot,
                        capacity: max_cap,
                    });
                }

                let ranges = &self.ranges[expert];

                let w1_file = io_files
                    .get(&ranges.w1_weight.path)
                    .ok_or_else(|| OffloadError::MissingIoFile(ranges.w1_weight.path.clone()))?;
                let w3_file = io_files
                    .get(&ranges.w3_weight.path)
                    .ok_or_else(|| OffloadError::MissingIoFile(ranges.w3_weight.path.clone()))?;
                let w2_file = io_files
                    .get(&ranges.w2_weight.path)
                    .ok_or_else(|| OffloadError::MissingIoFile(ranges.w2_weight.path.clone()))?;

                let w1_off = to_usize(ranges.w1_weight.file_offset, "w1 weight offset")?;
                let w3_off = to_usize(ranges.w3_weight.file_offset, "w3 weight offset")?;
                let w2_off = to_usize(ranges.w2_weight.file_offset, "w2 weight offset")?;

                ops.push(IoLoadOp {
                    file: w1_file,
                    file_offset: w1_off,
                    dst: &self.w1_w,
                    dst_offset: slot * w1w_bytes,
                    len: w1w_bytes,
                });
                ops.push(IoLoadOp {
                    file: w3_file,
                    file_offset: w3_off,
                    dst: &self.w3_w,
                    dst_offset: slot * w3w_bytes,
                    len: w3w_bytes,
                });
                ops.push(IoLoadOp {
                    file: w2_file,
                    file_offset: w2_off,
                    dst: &self.w2_w,
                    dst_offset: slot * w2w_bytes,
                    len: w2w_bytes,
                });
            }

            if let Some((event, value)) = signal {
                io_queue.load_buffers_batch_async(&ops, Some((event, value)))?;
                None
            } else {
                let value = internal_signal.unwrap_or(1);
                let event = self.io_event.as_ref().ok_or_else(|| {
                    OffloadError::InvalidArgument(
                        "expert pool has no internal I/O shared event".to_string(),
                    )
                })?;
                io_queue.load_buffers_batch_async(&ops, Some((event, value)))?;
                Some(value)
            }
        };

        // Phase 3: Read and pack/copy E8M0 scales on the host while the weight
        // DMA batch is in flight. Cached shard file handles and the reusable
        // scratch buffer avoid per-miss opens and heap allocations.
        self.load_miss_scales(misses)?;

        // Phase 4: If we submitted internally, wait for the event before
        // returning so weights are resident before GPU command submission.
        if let Some(value) = wait_value {
            let mut spins = 0u32;
            while self
                .io_event
                .as_ref()
                .is_some_and(|event| event.signaled_value() < value)
            {
                if spins < 1024u32 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        }
        Ok(())
    }

    fn load_miss_scales(&mut self, misses: &[MissSlot]) -> Result<()> {
        let Self {
            layout,
            ranges,
            scale_files,
            scale_scratch,
            w1_s,
            w3_s,
            w2_s,
            ..
        } = self;
        let packed = layout.use_packed_scales;
        let w1s_bytes = layout.w1_scale_bytes();
        let w3s_bytes = layout.w3_scale_bytes();
        let w2s_bytes = layout.w2_scale_bytes();
        let w1_rows = layout.inter_dim;
        let w1_cols = layout.dim / 32;
        let w2_rows = layout.dim;
        let w2_cols = layout.inter_dim / 32;

        for miss in misses {
            let expert = miss.expert_id as usize;
            let slot = miss.target_slot as usize;
            let r = &ranges[expert];
            load_scale_slot(
                &r.w1_scale,
                w1_rows,
                w1_cols,
                packed,
                w1s_bytes,
                scale_files,
                scale_scratch,
                w1_s,
                slot * w1s_bytes,
            )?;
            load_scale_slot(
                &r.w3_scale,
                w1_rows,
                w1_cols,
                packed,
                w3s_bytes,
                scale_files,
                scale_scratch,
                w3_s,
                slot * w3s_bytes,
            )?;
            load_scale_slot(
                &r.w2_scale,
                w2_rows,
                w2_cols,
                packed,
                w2s_bytes,
                scale_files,
                scale_scratch,
                w2_s,
                slot * w2s_bytes,
            )?;
        }
        Ok(())
    }
}

fn checked_len(slots: usize, per_slot: usize, what: &str) -> Result<usize> {
    slots
        .checked_mul(per_slot)
        .ok_or_else(|| OffloadError::InvalidArgument(format!("buffer length overflow for {what}")))
}

fn expect_len(what: &str, range: &FileByteRange, expected: usize) -> Result<()> {
    if range.byte_len != expected {
        return Err(OffloadError::InvalidArgument(format!(
            "tensor {what} slice has {} bytes, expected {expected}",
            range.byte_len
        )));
    }
    Ok(())
}

fn to_usize(value: u64, what: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| OffloadError::InvalidArgument(format!("{what} {value} does not fit in usize")))
}

fn cached_scale_file(
    files: &mut HashMap<PathBuf, Arc<File>>,
    path: &Path,
) -> Result<Arc<File>> {
    if let Some(file) = files.get(path) {
        return Ok(Arc::clone(file));
    }
    let file = open_shard_nocache(path)?;
    files.insert(path.to_path_buf(), Arc::clone(&file));
    Ok(file)
}

fn cached_decode_file(
    files: &mut HashMap<PathBuf, Arc<File>>,
    path: &Path,
) -> Result<Arc<File>> {
    if let Some(file) = files.get(path) {
        return Ok(Arc::clone(file));
    }
    let file = open_shard_decode_cached(path)?;
    files.insert(path.to_path_buf(), Arc::clone(&file));
    Ok(file)
}

/// Parse `BF_DECODE_NOCACHE`-style values. Only `1` and `true` (trimmed,
/// case-insensitive) enable `F_NOCACHE=1` decode-miss reads; default off.
pub fn resolve_decode_nocache(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|value| {
        value.eq_ignore_ascii_case("1") || value.eq_ignore_ascii_case("true")
    })
}

/// Whether runtime decode misses should bypass the macOS unified buffer cache
/// (`F_NOCACHE=1`) instead of using UBC page-cached handles. Disabled by
/// default; set `BF_DECODE_NOCACHE=1` (or `true`) to enable.
pub fn decode_nocache_enabled() -> bool {
    resolve_decode_nocache(std::env::var("BF_DECODE_NOCACHE").ok().as_deref())
}

#[cfg(test)]
pub(crate) static DECODE_NOCACHE_ENV_LOCK: Mutex<()> = Mutex::new(());

/// Run `f` with `BF_DECODE_NOCACHE` temporarily set to `value` (or removed when
/// `None`), serialized across crate tests and restored even on panic.
#[cfg(test)]
pub(crate) fn with_decode_nocache_env<T>(value: Option<&str>, f: impl FnOnce() -> T) -> T {
    let _guard = DECODE_NOCACHE_ENV_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let previous = std::env::var_os("BF_DECODE_NOCACHE");
    match value {
        // SAFETY: tests serialize environment mutation with the lock above.
        Some(v) => unsafe { std::env::set_var("BF_DECODE_NOCACHE", v) },
        None => unsafe { std::env::remove_var("BF_DECODE_NOCACHE") },
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    match previous {
        // SAFETY: tests serialize environment mutation with the lock above.
        Some(v) => unsafe { std::env::set_var("BF_DECODE_NOCACHE", v) },
        None => unsafe { std::env::remove_var("BF_DECODE_NOCACHE") },
    }
    match result {
        Ok(value) => value,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Open a checkpoint shard with `F_NOCACHE=1 + F_RDAHEAD=0` on macOS so bulk
/// warming streams straight from NVMe without polluting the unified buffer
/// cache.
pub fn open_shard_nocache(path: &Path) -> Result<Arc<File>> {
    let file = File::open(path).map_err(|source| OffloadError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    bf_weights::safetensors::set_file_nocache(&file);
    Ok(Arc::new(file))
}

/// Open a checkpoint shard for runtime decode misses with `F_RDAHEAD=0` only,
/// keeping macOS's unified buffer cache (UBC L2) active so repeated decode
/// misses hit RAM at ~0.3–0.5 ms instead of NVMe. Setting
/// `BF_DECODE_NOCACHE=1` restores `F_NOCACHE=1` behavior.
pub fn open_shard_decode_cached(path: &Path) -> Result<Arc<File>> {
    let file = File::open(path).map_err(|source| OffloadError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    set_file_decode_cached(&file, decode_nocache_enabled());
    Ok(Arc::new(file))
}

#[cfg(target_os = "macos")]
fn set_file_decode_cached(file: &File, nocache: bool) {
    use std::os::raw::c_int;
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_RDAHEAD: i32 = 45;
    const F_NOCACHE: i32 = 48;
    let fd = file.as_raw_fd();
    let _ = unsafe { fcntl(fd, F_RDAHEAD, 0 as c_int) };
    if nocache {
        let _ = unsafe { fcntl(fd, F_NOCACHE, 1 as c_int) };
    }
}

#[cfg(not(target_os = "macos"))]
fn set_file_decode_cached(_file: &File, _nocache: bool) {}

#[allow(clippy::too_many_arguments)]
fn load_scale_slot(
    range: &FileByteRange,
    rows: usize,
    orig_cols: usize,
    packed: bool,
    expected_len: usize,
    files: &mut HashMap<PathBuf, Arc<File>>,
    scratch: &mut Vec<u8>,
    dst: &mut Buffer,
    slot_offset: usize,
) -> Result<()> {
    let raw_len = rows.checked_mul(orig_cols).ok_or_else(|| {
        OffloadError::InvalidArgument(format!(
            "raw scale length overflow for {rows} rows x {orig_cols} cols"
        ))
    })?;
    if range.byte_len != raw_len {
        return Err(OffloadError::InvalidArgument(format!(
            "scale range {} has {} bytes, expected {raw_len}",
            range.path.display(),
            range.byte_len
        )));
    }
    if scratch.len() < raw_len {
        scratch.resize(raw_len, 0);
    }
    let file = cached_scale_file(files, &range.path)?;
    file.read_exact_at(&mut scratch[..raw_len], range.file_offset)
        .map_err(|source| OffloadError::Io {
            path: range.path.clone(),
            source,
        })?;

    let end = slot_offset.checked_add(expected_len).ok_or_else(|| {
        OffloadError::BufferTooSmall {
            offset: slot_offset,
            needed: expected_len,
            available: dst.len().saturating_sub(slot_offset),
        }
    })?;
    let bytes = dst.as_bytes_mut();
    if end > bytes.len() {
        return Err(OffloadError::BufferTooSmall {
            offset: slot_offset,
            needed: expected_len,
            available: bytes.len().saturating_sub(slot_offset),
        });
    }
    let target = &mut bytes[slot_offset..end];
    if packed {
        let written = pack_e8m0_rows_into(&scratch[..raw_len], rows, orig_cols, target)?;
        if written != expected_len {
            return Err(OffloadError::InvalidArgument(format!(
                "prepared scale length {written} does not match expected {expected_len}"
            )));
        }
    } else {
        if raw_len != expected_len {
            return Err(OffloadError::InvalidArgument(format!(
                "prepared scale length {raw_len} does not match expected {expected_len}"
            )));
        }
        target.copy_from_slice(&scratch[..raw_len]);
    }
    Ok(())
}

fn pack_e8m0_rows_into(
    raw: &[u8],
    rows: usize,
    orig_cols: usize,
    dst: &mut [u8],
) -> std::result::Result<usize, bf_weights::WeightsError> {
    use bf_weights::WeightsError;
    let pcols = bf_weights::packed_scales::packed_cols(orig_cols)?;
    let expected = rows.checked_mul(orig_cols).ok_or_else(|| {
        WeightsError::ScaleBufferLength(format!(
            "rows * orig_cols overflow: {rows} * {orig_cols}"
        ))
    })?;
    if raw.len() != expected {
        return Err(WeightsError::ScaleBufferLength(format!(
            "expected {expected} bytes ({rows} rows x {orig_cols} cols), got {}",
            raw.len()
        )));
    }
    if rows == 0 {
        return Ok(0);
    }
    let out_len = rows.checked_mul(pcols).ok_or_else(|| {
        WeightsError::ScaleBufferLength(format!(
            "rows * packed_cols overflow: {rows} * {pcols}"
        ))
    })?;
    if dst.len() < out_len {
        return Err(WeightsError::ScaleBufferLength(format!(
            "packed scale buffer too small: need {out_len}, have {}",
            dst.len()
        )));
    }
    let blocks = orig_cols / 8;
    for row in 0..rows {
        let src = &raw[row * orig_cols..(row + 1) * orig_cols];
        let mut min = u8::MAX;
        let mut max = u8::MIN;
        for &value in src {
            min = min.min(value);
            max = max.max(value);
        }
        let span = (max - min) as usize;
        if span > 7 {
            return Err(WeightsError::ScaleSpanExceeded { row, span });
        }
        let dst_row = &mut dst[row * pcols..(row + 1) * pcols];
        dst_row[0] = min;
        for block in 0..blocks {
            let base = block * 8;
            let o0 = src[base] - min;
            let o1 = src[base + 1] - min;
            let o2 = src[base + 2] - min;
            let o3 = src[base + 3] - min;
            let o4 = src[base + 4] - min;
            let o5 = src[base + 5] - min;
            let o6 = src[base + 6] - min;
            let o7 = src[base + 7] - min;

            let b0 = o0 | (o1 << 3) | ((o2 & 3) << 6);
            let b1 = (o2 >> 2) | (o3 << 1) | (o4 << 4) | ((o5 & 1) << 7);
            let b2 = (o5 >> 1) | (o6 << 2) | (o7 << 5);

            let dst_base = 1 + block * 3;
            dst_row[dst_base] = b0;
            dst_row[dst_base + 1] = b1;
            dst_row[dst_base + 2] = b2;
        }
    }
    Ok(out_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

    fn temp_profile_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_profile_{tag}_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir.join("profile.json")
    }

    fn deepseek_layout(use_packed_scales: bool) -> ExpertLayout {
        ExpertLayout {
            num_experts: 384,
            dim: 5120,
            inter_dim: 2304,
            use_packed_scales,
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn empty_safetensors_store(dir: &Path) -> SafetensorsStore {
        let shard_path = dir.join("model.safetensors");
        let header = b"{}";
        let mut bytes = Vec::with_capacity(8 + header.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        fs::write(&shard_path, bytes).unwrap();
        SafetensorsStore::open_dir(dir).unwrap()
    }

    struct AlignedTestBuf {
        ptr: *mut u8,
        len: usize,
        align: usize,
    }

    impl AlignedTestBuf {
        fn new(len: usize, align: usize) -> Self {
            let layout = std::alloc::Layout::from_size_align(len.max(1), align).unwrap();
            // SAFETY: valid non-zero layout; null is checked below.
            let ptr = unsafe { std::alloc::alloc(layout) };
            assert!(!ptr.is_null(), "aligned test allocation failed");
            // SAFETY: `ptr` is valid for `len.max(1)` bytes.
            unsafe { std::ptr::write_bytes(ptr, 0, len.max(1)) };
            Self { ptr, len, align }
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: `ptr` is valid for `len` bytes and exclusively borrowed.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }

        fn addr(&self) -> usize {
            self.ptr as usize
        }
    }

    impl Drop for AlignedTestBuf {
        fn drop(&mut self) {
            let layout =
                std::alloc::Layout::from_size_align(self.len.max(1), self.align).unwrap();
            // SAFETY: `ptr` was allocated with this layout.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }

    #[test]
    fn resolve_decode_nocache_parses_env_values() {
        assert!(!resolve_decode_nocache(None));
        assert!(!resolve_decode_nocache(Some("")));
        assert!(!resolve_decode_nocache(Some("0")));
        assert!(!resolve_decode_nocache(Some("false")));
        assert!(!resolve_decode_nocache(Some("no")));
        assert!(resolve_decode_nocache(Some("1")));
        assert!(resolve_decode_nocache(Some(" true ")));
        assert!(resolve_decode_nocache(Some("TRUE")));
    }

    #[test]
    fn decode_nocache_enabled_tracks_env_var() {
        with_decode_nocache_env(None, || assert!(!decode_nocache_enabled()));
        with_decode_nocache_env(Some("0"), || assert!(!decode_nocache_enabled()));
        with_decode_nocache_env(Some("1"), || assert!(decode_nocache_enabled()));
        with_decode_nocache_env(Some("true"), || assert!(decode_nocache_enabled()));
    }

    #[test]
    fn subchunked_raw_io_jobs_cover_exact_range_and_bytes() {
        use std::io::Write;

        let dir_path = temp_profile_path("subchunk_raw");
        let dir = dir_path.parent().unwrap().to_path_buf();
        let file_path = dir.join("weights.bin");
        let raw_len = 2 * DECODE_IO_MAX_CHUNK_BYTES + DECODE_IO_ALIGN_BYTES;
        let pad = DECODE_IO_ALIGN_BYTES;
        let total = pad + raw_len + 64;
        let file_bytes: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(31) + (i >> 8).wrapping_mul(17) + 7) & 0xFF) as u8)
            .collect();
        let mut file = File::create(&file_path).unwrap();
        file.write_all(&file_bytes).unwrap();
        file.flush().unwrap();
        drop(file);

        let expected_chunks = raw_len.div_ceil(DECODE_IO_MAX_CHUNK_BYTES);
        assert_eq!(expected_chunks, 3);
        let mut dst = AlignedTestBuf::new(raw_len + 128, DECODE_IO_ALIGN_BYTES);

        for decode_cached in [true, false] {
            for (file_offset, dst_off) in [
                (0u64, 0usize),
                (133u64, 0usize),
                (0u64, 17usize),
                (pad as u64 + 29, 31usize),
            ] {
                let range = FileByteRange {
                    path: file_path.clone(),
                    file_offset,
                    byte_len: raw_len,
                };
                dst.as_mut_slice().fill(0xA5);
                let dst_addr = dst.addr() + dst_off;
                let mut files = HashMap::new();
                let mut jobs = Vec::new();
                push_io_job(
                    &mut jobs,
                    &mut files,
                    &range,
                    raw_len,
                    IoJobKind::Raw,
                    dst_addr,
                    raw_len,
                    decode_cached,
                    true,
                )
                .unwrap();
                assert_eq!(files.len(), 1);
                assert_eq!(jobs.len(), expected_chunks);

                let mut covered = 0usize;
                for job in &jobs {
                    assert!(matches!(job.kind, IoJobKind::Raw));
                    assert!(job.raw_len <= DECODE_IO_MAX_CHUNK_BYTES);
                    assert_eq!(job.raw_len, job.dst_len);
                    assert_eq!(job.raw_len % DECODE_IO_ALIGN_BYTES, 0);
                    assert_eq!(job.file_offset, file_offset + covered as u64);
                    assert_eq!(job.dst_addr, dst_addr + covered);
                    covered += job.raw_len;
                }
                assert_eq!(covered, raw_len);

                run_io_jobs(jobs).unwrap();
                let dst_bytes = dst.as_mut_slice();
                let src_start = file_offset as usize;
                assert_eq!(
                    &dst_bytes[dst_off..dst_off + raw_len],
                    &file_bytes[src_start..src_start + raw_len]
                );
                assert!(dst_bytes[..dst_off].iter().all(|&b| b == 0xA5));
                assert!(dst_bytes[dst_off + raw_len..].iter().all(|&b| b == 0xA5));
            }
        }

        // With splitting disabled, a large raw read stays a single job.
        let mut files = HashMap::new();
        let mut jobs = Vec::new();
        let range = FileByteRange {
            path: file_path.clone(),
            file_offset: 0,
            byte_len: raw_len,
        };
        push_io_job(
            &mut jobs,
            &mut files,
            &range,
            raw_len,
            IoJobKind::Raw,
            dst.addr(),
            raw_len,
            false,
            false,
        )
        .unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].raw_len, raw_len);
        assert_eq!(jobs[0].dst_addr, dst.addr());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn start_fetch_misses_decode_async_honors_decode_nocache_env_and_splits_raw() {
        use std::io::Write;

        let dir_path = temp_profile_path("decode_nocache_routing");
        let dir = dir_path.parent().unwrap().to_path_buf();
        let layout = ExpertLayout {
            num_experts: 1,
            dim: 4096,
            inter_dim: 1280,
            use_packed_scales: false,
        };
        let store = empty_safetensors_store(&dir);
        let w1w_len = layout.w1_weight_bytes();
        let w2w_len = layout.w2_weight_bytes();
        let w1s_len = layout.w1_scale_raw_bytes();
        let w2s_len = layout.w2_scale_raw_bytes();
        assert!(w1w_len > DECODE_IO_MAX_CHUNK_BYTES);
        assert_eq!(w1w_len % DECODE_IO_ALIGN_BYTES, 0);
        assert_eq!(w2w_len, w1w_len);

        let make_bytes = |seed: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| {
                    ((seed.wrapping_mul(131) + i.wrapping_mul(17) + (i >> 8) + 3) & 0xFF)
                        as u8
                })
                .collect()
        };
        let pad = 133usize;
        let w1_w = make_bytes(1, w1w_len);
        let w1_s = make_bytes(2, w1s_len);
        let w3_w = make_bytes(3, w1w_len);
        let w3_s = make_bytes(4, w1s_len);
        let w2_w = make_bytes(5, w2w_len);
        let w2_s = make_bytes(6, w2s_len);
        let file_path = dir.join("expert0.bin");
        let mut file_bytes = vec![0xCCu8; pad];
        let mut push_tensor = |bytes: &[u8]| -> FileByteRange {
            let file_offset = file_bytes.len() as u64;
            file_bytes.extend_from_slice(bytes);
            FileByteRange {
                path: file_path.clone(),
                file_offset,
                byte_len: bytes.len(),
            }
        };
        let ranges = vec![ExpertFileRanges {
            w1_weight: push_tensor(&w1_w),
            w1_scale: push_tensor(&w1_s),
            w3_weight: push_tensor(&w3_w),
            w3_scale: push_tensor(&w3_s),
            w2_weight: push_tensor(&w2_w),
            w2_scale: push_tensor(&w2_s),
        }];
        assert_ne!(ranges[0].w1_weight.file_offset % DECODE_IO_ALIGN_BYTES as u64, 0);
        let mut file = File::create(&file_path).unwrap();
        file.write_all(&file_bytes).unwrap();
        file.flush().unwrap();
        drop(file);

        let mut pool = host_pool_for_test(layout, SlotTable::new(1, 1), ranges);
        let misses = [MissSlot {
            expert_id: 0,
            target_slot: 0,
            evicted_expert: None,
        }];
        let expected_w_chunks = w1w_len.div_ceil(DECODE_IO_MAX_CHUNK_BYTES);
        assert_eq!(expected_w_chunks, 2);
        let jobs = pool.build_miss_io_jobs(&misses, true).unwrap();
        let raw_jobs: Vec<&IoJob> = jobs
            .iter()
            .filter(|job| matches!(job.kind, IoJobKind::Raw))
            .collect();
        assert_eq!(raw_jobs.len(), 3 * expected_w_chunks);
        let weight_buffers = [
            (pool.w1_w().as_bytes().as_ptr() as usize, w1w_len),
            (pool.w3_w().as_bytes().as_ptr() as usize, w1w_len),
            (pool.w2_w().as_bytes().as_ptr() as usize, w2w_len),
        ];
        for (base, len) in weight_buffers {
            let mut chunks: Vec<&IoJob> = raw_jobs
                .iter()
                .copied()
                .filter(|job| job.dst_addr >= base && job.dst_addr < base + len)
                .collect();
            chunks.sort_by_key(|job| job.dst_addr);
            let mut covered = 0usize;
            for job in chunks {
                assert_eq!(job.dst_addr, base + covered);
                assert!(job.raw_len <= DECODE_IO_MAX_CHUNK_BYTES);
                assert_eq!(job.dst_len, job.raw_len);
                covered += job.raw_len;
            }
            assert_eq!(covered, len);
        }

        for (env, expect_decode_cached) in [
            (None, true),
            (Some("0"), true),
            (Some("1"), false),
            (Some("true"), false),
        ] {
            with_decode_nocache_env(env, || {
                pool.decode_files.clear();
                pool.scale_files.clear();
                let pending = pool
                    .start_fetch_misses_decode_async(&store, &misses)
                    .unwrap();
                pending.finish().unwrap();
                if expect_decode_cached {
                    assert!(!pool.decode_files.is_empty(), "env={env:?}");
                    assert!(pool.scale_files.is_empty(), "env={env:?}");
                } else {
                    assert!(!pool.scale_files.is_empty(), "env={env:?}");
                    assert!(pool.decode_files.is_empty(), "env={env:?}");
                }
                assert_eq!(pool.w1_w().as_bytes(), w1_w.as_slice());
                assert_eq!(pool.w3_w().as_bytes(), w3_w.as_slice());
                assert_eq!(pool.w2_w().as_bytes(), w2_w.as_slice());
                assert_eq!(pool.w1_s().as_bytes(), w1_s.as_slice());
                assert_eq!(pool.w3_s().as_bytes(), w3_s.as_slice());
                assert_eq!(pool.w2_s().as_bytes(), w2_s.as_slice());
            });
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn expert_layout_matches_mxfp4_and_packed_scale_formulas() {
        let packed = deepseek_layout(true);
        let raw = deepseek_layout(false);

        assert_eq!(packed.w1_weight_bytes(), 5_898_240);
        assert_eq!(packed.w3_weight_bytes(), 5_898_240);
        assert_eq!(packed.w2_weight_bytes(), 5_898_240);
        assert_eq!(packed.w1_weight_bytes(), 2304 * 640 * 4);
        assert_eq!(packed.w2_weight_bytes(), 5120 * 288 * 4);

        assert_eq!(packed.w1_scale_bytes(), 2304 * (1 + 3 * 160 / 8));
        assert_eq!(packed.w1_scale_bytes(), 2304 * 61);
        assert_eq!(packed.w3_scale_bytes(), 2304 * 61);
        assert_eq!(packed.w2_scale_bytes(), 5120 * (1 + 3 * 72 / 8));
        assert_eq!(packed.w2_scale_bytes(), 5120 * 28);

        assert_eq!(raw.w1_scale_bytes(), 2304 * 160);
        assert_eq!(raw.w3_scale_bytes(), 2304 * 160);
        assert_eq!(raw.w2_scale_bytes(), 5120 * 72);

        // Exact per-expert savings documented by packed_scales.py.
        let saved = raw.bytes_per_expert() - packed.bytes_per_expert();
        assert_eq!(saved, 681_472);
        assert_eq!(packed.bytes_per_expert(), 18_119_168);
        assert_eq!(
            packed.bytes_per_expert(),
            3 * 5_898_240 + 140_544 + 140_544 + 143_360
        );
        assert_eq!(packed.w1_scale_bytes() + packed.w3_scale_bytes() + packed.w2_scale_bytes(), 424_448);
    }

    #[test]
    fn residency_plan_reaches_target_um_ratio_and_clamps() {
        let layout = deepseek_layout(true);
        // 256 GiB UMA minus realistic reservations.
        let gib = 1u64 << 30;
        let budget = MemoryBudget {
            total_bytes: 256 * gib,
            pinned_non_expert_bytes: 12 * gib,
            kv_prefix_cache_bytes: 12 * gib,
            scratch_arena_bytes: 4 * gib,
            os_safety_margin_bytes: 8 * gib,
        };
        let plan = ResidencyPlan::compute(40, &layout, &budget);
        assert_eq!(plan.layer_capacities.len(), 40);
        assert!(plan.slot_capacity >= 322, "slot_capacity={}", plan.slot_capacity);
        assert!(plan.slot_capacity <= layout.num_experts);
        assert!(plan.residency_fraction >= 322.0 / 384.0);
        assert_eq!(plan.resident_experts, plan.slot_capacity * 40);
        assert_eq!(plan.total_experts, 384 * 40);
        assert!(plan.total_slot_bytes <= plan.available_expert_bytes);

        // Huge budget clamps to num_experts.
        let huge = ResidencyPlan::from_available_expert_bytes(40, &layout, u64::MAX / 2);
        assert_eq!(huge.slot_capacity, layout.num_experts);
        assert_eq!(huge.residency_fraction, 1.0);

        // Tiny budget floors to zero.
        let tiny = ResidencyPlan::from_available_expert_bytes(40, &layout, 1234);
        assert_eq!(tiny.slot_capacity, 0);
        assert_eq!(tiny.resident_experts, 0);
    }

    #[test]
    fn ced_encoder_tilt_preserves_exact_slot_total_and_clamps() {
        let layout = deepseek_layout(true);
        let bpe = layout.bytes_per_expert() as u64;
        let plan = ResidencyPlan::from_available_expert_bytes(40, &layout, 308 * 40 * bpe);
        assert_eq!(plan.slot_capacity, 308);
        assert!(plan.layer_capacities.iter().all(|&cap| cap == 308));

        let tilted = plan.clone().with_ced_encoder_tilt(20, 28);
        assert_eq!(tilted.slot_capacity, 308, "mean baseline must stay uniform");
        assert_eq!(tilted.layer_capacities.len(), 40);
        for layer in 0..20 {
            assert_eq!(tilted.capacity_for_layer(layer), 336);
        }
        for layer in 20..40 {
            assert_eq!(tilted.capacity_for_layer(layer), 280);
        }
        assert_eq!(tilted.capacity_for_layer(40), 308, "fallback to baseline");
        assert_eq!(
            tilted.layer_capacities.iter().sum::<usize>(),
            plan.layer_capacities.iter().sum::<usize>()
        );
        assert_eq!(tilted.resident_experts, 12_320);
        assert_eq!(tilted.total_slot_bytes, plan.total_slot_bytes);
        assert_eq!(tilted.residency_fraction, plan.residency_fraction);

        // Near-full encoder capacities clamp at num_experts while keeping the
        // exact total by reducing donor transfers to what encoders can absorb.
        let high = ResidencyPlan::from_available_expert_bytes(4, &layout, 370 * 4 * bpe);
        assert_eq!(high.slot_capacity, 370);
        let tilted_high = high.clone().with_ced_encoder_tilt(2, 28);
        assert_eq!(
            tilted_high.layer_capacities,
            vec![384, 384, 356, 356]
        );
        assert_eq!(
            tilted_high.layer_capacities.iter().sum::<usize>(),
            high.layer_capacities.iter().sum::<usize>()
        );
        for &cap in &tilted_high.layer_capacities {
            assert!((192..=384).contains(&cap), "cap {cap} out of clamp range");
        }

        // Donors clamp at min_floor = min(num_experts / 2, slot_capacity).
        let low = ResidencyPlan::from_available_expert_bytes(4, &layout, 200 * 4 * bpe);
        let tilted_low = low.clone().with_ced_encoder_tilt(2, 28);
        assert_eq!(tilted_low.layer_capacities, vec![208, 208, 192, 192]);
        assert_eq!(
            tilted_low.layer_capacities.iter().sum::<usize>(),
            low.layer_capacities.iter().sum::<usize>()
        );

        // Conditions that disable the tilt leave the plan unchanged.
        let three = ResidencyPlan::from_available_expert_bytes(3, &layout, 308 * 3 * bpe);
        assert_eq!(
            three.clone().with_ced_encoder_tilt(1, 28).layer_capacities,
            three.layer_capacities
        );
        assert_eq!(
            plan.clone().with_ced_encoder_tilt(0, 28).layer_capacities,
            plan.layer_capacities
        );
        assert_eq!(
            plan.clone().with_ced_encoder_tilt(20, 0).layer_capacities,
            plan.layer_capacities
        );
        assert_eq!(
            plan.clone().with_ced_encoder_tilt(40, 28).layer_capacities,
            plan.layer_capacities
        );
        let full = ResidencyPlan::from_available_expert_bytes(4, &layout, 384 * 4 * bpe);
        assert_eq!(full.slot_capacity, 384);
        assert_eq!(
            full.clone().with_ced_encoder_tilt(2, 28).layer_capacities,
            full.layer_capacities
        );
    }

    #[test]
    fn rebalance_layer_capacities_preserves_total_promotes_and_bounds_shift() {
        let base = vec![308usize; 40];
        let mut misses = vec![0u64; 40];
        misses[5] = 1_000;
        let next = rebalance_layer_capacities(&base, &misses, 384, 192, 16);
        assert_eq!(next.len(), 40);
        assert_eq!(
            next.iter().sum::<usize>(),
            base.iter().sum::<usize>(),
            "zero-net-RAM total invariant"
        );
        assert_eq!(next[5], 324);
        let moved: usize = base
            .iter()
            .zip(&next)
            .map(|(a, b)| a.abs_diff(*b))
            .sum::<usize>()
            / 2;
        assert_eq!(moved, 16);
        assert!(moved <= 16);
        for (layer, &cap) in next.iter().enumerate() {
            assert!(cap <= 384);
            assert!(cap >= 192);
            if layer != 5 {
                assert!(cap <= base[layer]);
            }
        }
        assert_eq!(
            rebalance_layer_capacities(&base, &misses, 384, 192, 16),
            next,
            "rebalance must be deterministic"
        );

        // Repeated cycles promote the hottest layer all the way to 384/384
        // without changing the total slot count.
        let mut caps = base.clone();
        let mut hot = vec![0u64; 40];
        hot[7] = 1_000;
        for _ in 0..100 {
            if caps[7] == 384 {
                break;
            }
            let next = rebalance_layer_capacities(&caps, &hot, 384, 192, 16);
            assert_eq!(next.iter().sum::<usize>(), caps.iter().sum::<usize>());
            let moved: usize = caps
                .iter()
                .zip(&next)
                .map(|(a, b)| a.abs_diff(*b))
                .sum::<usize>()
                / 2;
            assert!(moved <= 16);
            for &cap in &next {
                assert!((192..=384).contains(&cap));
            }
            caps = next;
        }
        assert_eq!(caps[7], 384);
        let mut full = SlotTable::new(384, caps[7]);
        assert!(!full.is_fully_resident());
        let all: Vec<u16> = (0..384).map(|e| e as u16).collect();
        full.resolve_or_plan(&all);
        assert!(full.is_fully_resident());

        // Donors stop at min_floor even when the receiver still wants slots.
        let floor_caps = vec![10usize, 10, 10];
        let floor_next = rebalance_layer_capacities(&floor_caps, &[0, 0, 100], 16, 8, 100);
        assert_eq!(floor_next, vec![8, 8, 14]);
        assert_eq!(floor_next.iter().sum::<usize>(), 30);

        assert_eq!(
            rebalance_layer_capacities(&[], &[], 384, 192, 16),
            Vec::<usize>::new()
        );
        assert_eq!(
            rebalance_layer_capacities(&base, &misses, 384, 192, 0),
            base
        );
        assert_eq!(
            rebalance_layer_capacities(&base, &vec![0u64; 40], 384, 192, 16),
            base
        );
    }

    #[test]
    fn rebalance_layer_capacities_uses_balanced_floor_without_encoder_bias() {
        // Production-like 40-layer plan averaging 315 slots/layer: encoder and
        // decoder halves share the exact same balanced floor (`num_experts / 2 = 192`)
        // with no artificial encoder_floor=307 bias starving decoder layers.
        let base = vec![315usize; 40];
        let mut misses = vec![0u64; 40];
        misses[30] = 5_000;
        let mut caps = base.clone();
        let mut promoted = false;
        for _ in 0..100 {
            let next = rebalance_layer_capacities(&caps, &misses, 384, 192, 16);
            assert_eq!(next.iter().sum::<usize>(), base.iter().sum::<usize>());
            let moved: usize = caps
                .iter()
                .zip(&next)
                .map(|(a, b)| a.abs_diff(*b))
                .sum::<usize>()
                / 2;
            assert!(moved <= 16);
            for &cap in &next {
                assert!((192..=384).contains(&cap));
            }
            caps = next;
            if caps[30] == 384 {
                promoted = true;
                break;
            }
        }
        assert!(promoted);
        assert_eq!(caps[30], 384);

        // When encoder layers sit at 307 with zero misses and decoder layer 31
        // is hot, encoder layers may donate below 307 down to the balanced 192
        // floor symmetrically alongside decoder layers.
        let mut mixed = vec![307usize; 20];
        mixed.extend(std::iter::repeat_n(323usize, 20));
        let mut mixed_misses = vec![0u64; 40];
        mixed_misses[31] = 5_000;
        for layer in 20..40 {
            if layer != 31 {
                mixed_misses[layer] = 100;
            }
        }
        let mut caps = mixed.clone();
        for _ in 0..100 {
            let next = rebalance_layer_capacities(&caps, &mixed_misses, 384, 192, 16);
            assert_eq!(next.iter().sum::<usize>(), mixed.iter().sum::<usize>());
            for &cap in &next {
                assert!((192..=384).contains(&cap));
            }
            caps = next;
            if caps[31] == 384 {
                break;
            }
        }
        assert_eq!(caps[31], 384);
        assert!(
            caps[..20].iter().any(|&cap| cap < 307),
            "encoder layers must donate below 307 when they have fewer misses"
        );
        assert!(
            caps[20..].iter().all(|&cap| cap >= 323),
            "higher-miss decoder layers must not be starved below 323: {:?}",
            &caps[20..]
        );

        // Symmetric check: even if caller passes a lower min_floor, layers do
        // not drain below (num_experts / 2).min(avg_cap).
        let floor_caps = vec![200usize; 4];
        let floor_misses = [0u64, 0, 0, 500];
        let floor_next = rebalance_layer_capacities(&floor_caps, &floor_misses, 384, 100, 100);
        assert_eq!(floor_next, vec![192, 192, 192, 224]);
        assert_eq!(floor_next.iter().sum::<usize>(), 800);
    }

    #[test]
    fn resolve_expert_io_workers_defaults_to_24_and_clamps() {
        assert_eq!(DEFAULT_EXPERT_IO_WORKERS, 24);
        assert_eq!(resolve_expert_io_workers(None), 24);
        assert_eq!(resolve_expert_io_workers(Some("")), 24);
        assert_eq!(resolve_expert_io_workers(Some("bad")), 24);
        assert_eq!(resolve_expert_io_workers(Some("0")), 1);
        assert_eq!(resolve_expert_io_workers(Some("12")), 12);
        assert_eq!(resolve_expert_io_workers(Some(" 32 ")), 32);
        assert_eq!(resolve_expert_io_workers(Some("999")), EXPERT_IO_WORKERS_MAX);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn build_miss_io_jobs_subchunks_up_to_six_misses() {
        let dir_path = temp_profile_path("subchunk_6_misses");
        let dir = dir_path.parent().unwrap().to_path_buf();
        let layout = ExpertLayout {
            num_experts: 8,
            dim: 4096,
            inter_dim: 1280,
            use_packed_scales: false,
        };
        let w1w_len = layout.w1_weight_bytes();
        let w1s_len = layout.w1_scale_raw_bytes();
        let w2w_len = layout.w2_weight_bytes();
        let w2s_len = layout.w2_scale_raw_bytes();
        let expected_w_chunks = w1w_len.div_ceil(DECODE_IO_MAX_CHUNK_BYTES);
        assert_eq!(expected_w_chunks, 2);
        let file_path = dir.join("dummy.bin");
        fs::write(&file_path, []).unwrap();
        let make_range = |len: usize| FileByteRange {
            path: file_path.clone(),
            file_offset: 0,
            byte_len: len,
        };
        let ranges: Vec<ExpertFileRanges> = (0..8)
            .map(|_| ExpertFileRanges {
                w1_weight: make_range(w1w_len),
                w1_scale: make_range(w1s_len),
                w3_weight: make_range(w1w_len),
                w3_scale: make_range(w1s_len),
                w2_weight: make_range(w2w_len),
                w2_scale: make_range(w2s_len),
            })
            .collect();
        let mut pool = host_pool_for_test(layout, SlotTable::new(8, 8), ranges);

        // 6 misses must still split raw reads into <= 2 MiB chunks.
        let misses6: Vec<MissSlot> = (0..6)
            .map(|i| MissSlot {
                expert_id: i,
                target_slot: i,
                evicted_expert: None,
            })
            .collect();
        let jobs6 = pool.build_miss_io_jobs(&misses6, true).unwrap();
        assert_eq!(
            jobs6.iter().filter(|j| matches!(j.kind, IoJobKind::Raw)).count(),
            6 * 3 * expected_w_chunks
        );
        assert_eq!(jobs6.len(), 6 * (3 * expected_w_chunks + 3));

        // 7 misses stay unsplit (6 jobs/expert).
        let misses7: Vec<MissSlot> = (0..7)
            .map(|i| MissSlot {
                expert_id: i,
                target_slot: i,
                evicted_expert: None,
            })
            .collect();
        let jobs7 = pool.build_miss_io_jobs(&misses7, true).unwrap();
        assert_eq!(
            jobs7.iter().filter(|j| matches!(j.kind, IoJobKind::Raw)).count(),
            7 * 3
        );
        assert_eq!(jobs7.len(), 7 * 6);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_with_admission_bitset_matches_fallback_and_handles_oob() {
        // <= 512 experts uses the zero-alloc stack bitset path.
        let mut bitset_tbl = SlotTable::new(384, 4);
        let init = [1u16, 63, 64, 383];
        bitset_tbl.resolve_or_plan(&init);
        for _ in 0..8 {
            bitset_tbl.resolve_with_admission(&init, 4);
        }
        // Duplicate hits + cold miss + out-of-range id (>= 512 promotes cleanly).
        let plan = bitset_tbl.resolve_with_admission(&[1, 63, 1, 200, 64, 383, 600], 4);
        assert_eq!(plan.hits, vec![1, 63, 64, 383]);
        assert!(plan.admitted_misses.is_empty());
        assert_eq!(plan.probation_misses, vec![200, 600]);

        // > 512 experts uses the HashSet fallback path directly.
        let mut large_tbl = SlotTable::new(600, 4);
        let init_large = [1u16, 63, 512, 599];
        large_tbl.resolve_or_plan(&init_large);
        for _ in 0..8 {
            large_tbl.resolve_with_admission(&init_large, 4);
        }
        let large_plan =
            large_tbl.resolve_with_admission(&[1, 512, 1, 200, 599, 63, 550], 4);
        assert_eq!(large_plan.hits, vec![1, 512, 599, 63]);
        assert!(large_plan.admitted_misses.is_empty());
        assert_eq!(large_plan.probation_misses, vec![200, 550]);
    }

    #[test]
    fn slot_table_is_fully_resident_requires_all_experts_active() {
        let mut table = SlotTable::new(4, 4);
        assert!(!table.is_fully_resident());
        table.resolve_or_plan(&[0, 1, 2]);
        assert!(!table.is_fully_resident());
        table.resolve_or_plan(&[3]);
        assert!(table.is_fully_resident());
        assert_eq!(table.lend_slots(1), 1);
        assert!(!table.is_fully_resident());

        let mut partial = SlotTable::new(4, 3);
        partial.resolve_or_plan(&[0, 1, 2, 3]);
        assert_eq!(partial.resident_count(), 3);
        assert!(!partial.is_fully_resident());
    }

    #[test]
    fn tiny_lfu_admission_requires_second_hit_or_cold_victim() {
        let mut table = SlotTable::new(16, 2);
        assert!(table.has_free_slot());
        assert!(table.should_admit_to_resident(9, 0));

        table.resolve_or_plan(&[0, 1]);
        assert!(!table.has_free_slot());
        for _ in 0..10 {
            let plan = table.resolve_or_plan(&[0]);
            assert_eq!(plan.hits.len(), 1);
        }
        assert!(table.eviction_score(0) > 1.0);
        assert!(table.eviction_score(1) < 1.0);

        // An unseen candidate cannot displace a proven hot victim.
        assert!(!table.should_admit_to_resident(5, 0));
        // A recorded probation miss promotes the candidate on its 2nd hit.
        table.record_probation_miss(5);
        assert!(table.seen_recently(5));
        assert!(table.should_admit_to_resident(5, 0));
        // A cold victim can be displaced even by an unseen candidate.
        assert!(table.should_admit_to_resident(6, 1));

        // Probation state expires after 2 * EVICTION_HALF_LIFE updates.
        for _ in 0..10 {
            let _ = table.resolve_or_plan(&[0]);
        }
        table.update_clock = table.update_clock.saturating_add(150);
        assert!(!table.seen_recently(5));
        assert!(table.eviction_score(0) > 1.0);
        assert!(!table.should_admit_to_resident(5, 0));

        // Out-of-range probation ids are ignored, and resolve_or_plan misses
        // record probation state automatically.
        table.record_probation_miss(u16::MAX);
        let plan = table.resolve_or_plan(&[7]);
        assert_eq!(plan.misses.len(), 1);
        assert!(table.seen_recently(7));
    }

    #[test]
    fn admission_probation_prevents_eviction_and_second_hit_promotes() {
        let mut table = SlotTable::new(16, 2);
        let hot = [0u16, 1u16];
        let initial = table.resolve_or_plan(&hot);
        assert_eq!(initial.misses.len(), 2);
        for _ in 0..20 {
            let plan = table.resolve_or_plan(&hot);
            assert!(plan.misses.is_empty());
            assert_eq!(plan.hits.len(), 2);
        }
        assert!(table.eviction_score(0) > 1.0);
        assert!(table.eviction_score(1) > 1.0);
        let slots_before = [table.slot_for(0), table.slot_for(1)];

        // 1st-hit cold miss against hot victims goes to the probation bank
        // with ZERO resident eviction.
        let plan = table.resolve_with_admission(&[5], 4);
        assert!(plan.hits.is_empty());
        assert!(plan.admitted_misses.is_empty());
        assert_eq!(plan.probation_misses, vec![5]);
        assert_eq!(table.slot_for(0), slots_before[0]);
        assert_eq!(table.slot_for(1), slots_before[1]);
        assert!(table.slot_for(5).is_none());

        // 2nd hit within 2 * EVICTION_HALF_LIFE updates promotes to resident.
        let promoted = table.resolve_with_admission(&[5], 4);
        assert!(promoted.probation_misses.is_empty());
        assert_eq!(promoted.hits, Vec::<u16>::new());
        assert_eq!(promoted.admitted_misses.len(), 1);
        let miss = promoted.admitted_misses[0];
        assert_eq!(miss.expert_id, 5);
        assert!(miss.evicted_expert.is_some());
        assert_eq!(table.slot_for(5), Some(miss.target_slot));
        assert_eq!(table.resident_count(), 2);
    }

    #[test]
    fn admission_hit_and_miss_slots_are_disjoint_and_probation_overflow_admits() {
        let mut table = SlotTable::new(16, 3);
        let hot = [0u16, 1u16, 2u16];
        table.resolve_or_plan(&hot);
        for _ in 0..20 {
            let plan = table.resolve_or_plan(&hot);
            assert!(plan.misses.is_empty());
        }
        let slot0 = table.slot_for(0).unwrap();

        // max_probation=1: expert 5 stays on probation, 6 and 7 overflow
        // cleanly into admitted_misses evicting non-protected hot residents.
        let plan = table.resolve_with_admission(&[0, 5, 6, 7], 1);
        assert_eq!(plan.hits, vec![0]);
        assert_eq!(plan.probation_misses, vec![5]);
        assert_eq!(plan.admitted_misses.len(), 2);
        assert_eq!(table.slot_for(0), Some(slot0));
        assert_eq!(table.slot_for(5), None);
        for miss in &plan.admitted_misses {
            assert_ne!(miss.target_slot, slot0);
            assert_eq!(table.slot_for(miss.expert_id), Some(miss.target_slot));
            assert!(miss.evicted_expert.is_some());
            assert_ne!(miss.evicted_expert, Some(0));
        }
        assert_ne!(
            plan.admitted_misses[0].target_slot,
            plan.admitted_misses[1].target_slot
        );

        // A mixed batch protects all resident hits: hit slots are disjoint
        // from every admitted target slot even when max_probation is zero.
        let mut mixed = SlotTable::new(16, 4);
        let hot4 = [10u16, 11, 12, 13];
        mixed.resolve_or_plan(&hot4);
        for _ in 0..20 {
            assert!(mixed.resolve_or_plan(&hot4).misses.is_empty());
        }
        let slot_a = mixed.slot_for(10).unwrap();
        let slot_b = mixed.slot_for(11).unwrap();
        let plan = mixed.resolve_with_admission(&[10, 11, 8, 9], 0);
        assert_eq!(plan.hits, vec![10, 11]);
        assert!(plan.probation_misses.is_empty());
        assert_eq!(plan.admitted_misses.len(), 2);
        let hit_slots = [slot_a, slot_b];
        for miss in &plan.admitted_misses {
            assert!(!hit_slots.contains(&miss.target_slot));
            assert_eq!(mixed.slot_for(miss.expert_id), Some(miss.target_slot));
        }
        assert_eq!(mixed.slot_for(10), Some(slot_a));
        assert_eq!(mixed.slot_for(11), Some(slot_b));
    }

    #[test]
    fn admission_free_slots_admit_without_victims() {
        let mut table = SlotTable::new(8, 4);
        let plan = table.resolve_with_admission(&[2, 3, 2], 2);
        assert!(plan.hits.is_empty());
        assert!(plan.probation_misses.is_empty());
        assert!(plan.overflow_misses.is_empty());
        assert_eq!(plan.admitted_misses.len(), 2);
        assert!(plan.admitted_misses.iter().all(|m| m.evicted_expert.is_none()));
        assert_eq!(table.slot_for(2), Some(plan.admitted_misses[0].target_slot));
        assert_eq!(table.slot_for(3), Some(plan.admitted_misses[1].target_slot));
    }

    #[test]
    fn admission_no_victim_branch_respects_probation_cap() {
        let mut table = SlotTable::new(16, 3);
        table.resolve_or_plan(&[0, 1, 2]);
        for _ in 0..20 {
            assert!(table.resolve_or_plan(&[0, 1, 2]).misses.is_empty());
        }
        let slots = [table.slot_for(0), table.slot_for(1), table.slot_for(2)];

        // All resident slots are protected hits, so the two extra misses stay
        // on probation up to max_probation=2 and the third is surfaced as an
        // explicit overflow instead of exceeding the bank.
        let plan = table.resolve_with_admission(&[0, 1, 2, 5, 6, 7], 2);
        assert_eq!(plan.hits, vec![0, 1, 2]);
        assert!(plan.admitted_misses.is_empty());
        assert_eq!(plan.probation_misses, vec![5, 6]);
        assert_eq!(plan.overflow_misses, vec![7]);
        assert_eq!(
            [table.slot_for(0), table.slot_for(1), table.slot_for(2)],
            slots
        );
        assert!(table.slot_for(5).is_none());
        assert!(table.slot_for(6).is_none());
        assert!(table.slot_for(7).is_none());

        // A zero cap admits nothing to probation and reports every no-victim
        // miss as overflow.
        let plan = table.resolve_with_admission(&[0, 1, 2, 8], 0);
        assert!(plan.probation_misses.is_empty());
        assert_eq!(plan.overflow_misses, vec![8]);
    }

    #[test]
    fn slot_table_snapshot_rolls_back_allocations_and_metadata() {
        let mut table = SlotTable::new(8, 2);
        assert_eq!(table.resolve_or_plan(&[0, 1]).misses.len(), 2);
        for _ in 0..4 {
            assert!(table.resolve_or_plan(&[0, 1]).misses.is_empty());
        }
        let slot0 = table.slot_for(0);
        let slot1 = table.slot_for(1);
        let clock = table.update_clock;
        let snapshot = table.snapshot();

        let plan = table.resolve_or_plan(&[2]);
        assert_eq!(plan.misses.len(), 1);
        let miss = plan.misses[0];
        let evicted = miss.evicted_expert.expect("full table must evict");
        assert_eq!(table.slot_for(2), Some(miss.target_slot));
        assert!(table.slot_for(evicted).is_none());

        table.rollback_to(&snapshot);
        assert_eq!(table.slot_for(2), None);
        assert_eq!(table.slot_for(evicted), Some(miss.target_slot));
        assert_eq!(table.slot_for(0), slot0);
        assert_eq!(table.slot_for(1), slot1);
        assert_eq!(table.resident_count(), 2);
        assert_eq!(table.update_clock, clock);
    }

    #[cfg(not(target_os = "macos"))]
    fn host_buffer(len: usize) -> Buffer {
        assert_eq!(
            std::mem::size_of::<Buffer>(),
            std::mem::size_of::<Vec<u8>>(),
            "non-macOS bf-metal Buffer is expected to wrap a single Vec<u8>"
        );
        let bytes = vec![0u8; len];
        // SAFETY: on non-macOS targets `bf_metal::Buffer` is a single `Vec<u8>`
        // field, so the representation matches `Vec<u8>` exactly.
        unsafe { std::mem::transmute::<Vec<u8>, Buffer>(bytes) }
    }

    #[cfg(not(target_os = "macos"))]
    fn host_pool_for_test(
        layout: ExpertLayout,
        table: SlotTable,
        ranges: Vec<ExpertFileRanges>,
    ) -> LayerExpertPool {
        let max_cap = table.max_capacity();
        LayerExpertPool {
            layout,
            table,
            names: ExpertTensorNames::for_layer(0),
            ranges,
            w1_w: host_buffer(max_cap * layout.w1_weight_bytes()),
            w1_s: host_buffer(max_cap * layout.w1_scale_bytes()),
            w3_w: host_buffer(max_cap * layout.w3_weight_bytes()),
            w3_s: host_buffer(max_cap * layout.w3_scale_bytes()),
            w2_w: host_buffer(max_cap * layout.w2_weight_bytes()),
            w2_s: host_buffer(max_cap * layout.w2_scale_bytes()),
            scale_files: HashMap::new(),
            decode_files: HashMap::new(),
            scale_scratch: Vec::new(),
            io_event: None,
            io_event_value: 0,
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn failed_fetch_rollback_restores_evicted_slot_state() {
        let profile = temp_profile_path("rollback_fetch");
        let dir = profile.parent().unwrap().to_path_buf();
        let missing = dir.join("missing_expert_shard.bin");
        let layout = ExpertLayout {
            num_experts: 4,
            dim: 128,
            inter_dim: 128,
            use_packed_scales: false,
        };
        let range = |len: usize| bf_weights::FileByteRange {
            path: missing.clone(),
            file_offset: 0,
            byte_len: len,
        };
        let ranges = (0..layout.num_experts)
            .map(|_| ExpertFileRanges {
                w1_weight: range(layout.w1_weight_bytes()),
                w1_scale: range(layout.w1_scale_raw_bytes()),
                w3_weight: range(layout.w3_weight_bytes()),
                w3_scale: range(layout.w3_scale_raw_bytes()),
                w2_weight: range(layout.w2_weight_bytes()),
                w2_scale: range(layout.w2_scale_raw_bytes()),
            })
            .collect();
        let mut pool = host_pool_for_test(layout, SlotTable::new(4, 2), ranges);
        assert_eq!(pool.resolve_or_plan(&[0, 1]).misses.len(), 2);
        let slot0 = pool.slot_for(0);
        let slot1 = pool.slot_for(1);
        let snapshot = pool.snapshot_slot_table();

        let plan = pool.resolve_or_plan(&[2]);
        assert_eq!(plan.misses.len(), 1);
        let miss = plan.misses[0];
        let evicted = miss.evicted_expert.expect("full table must evict");
        assert_eq!(pool.slot_for(2), Some(miss.target_slot));
        assert!(pool.slot_for(evicted).is_none());

        // Simulate a failed miss fetch (missing shard opens fail inside
        // build_miss_io_jobs before any bytes are written).
        let err = pool
            .load_misses_decode_cached(&plan.misses)
            .expect_err("missing shard must fail the fetch");
        assert!(matches!(err, OffloadError::Io { .. }), "unexpected error: {err:?}");

        pool.rollback_slot_allocations(&snapshot);
        assert_eq!(pool.slot_for(2), None);
        assert_eq!(pool.slot_for(evicted), Some(miss.target_slot));
        assert_eq!(pool.slot_for(0), slot0);
        assert_eq!(pool.slot_for(1), slot1);
        assert_eq!(pool.table().resident_count(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn slot_table_hit_miss_and_batch_protection() {
        let mut table = SlotTable::new(16, 4);
        let plan = table.resolve_or_plan(&[1, 2, 3]);
        assert!(plan.hits.is_empty());
        assert_eq!(plan.misses.len(), 3);
        for miss in &plan.misses {
            assert!(miss.evicted_expert.is_none());
            assert_eq!(table.slot_for(miss.expert_id), Some(miss.target_slot));
        }

        let plan = table.resolve_or_plan(&[2, 3]);
        assert_eq!(plan.misses.len(), 0);
        assert_eq!(plan.hits.len(), 2);
        assert!(plan.hits.contains(&(2, table.slot_for(2).unwrap())));
        // Insertion starts at hits = 1, and one cache hit increments it.
        assert_eq!(table.hits[table.slot_for(2).unwrap() as usize], 2);

        // Fill the fourth slot with expert 4.
        let plan = table.resolve_or_plan(&[4]);
        assert_eq!(plan.misses.len(), 1);
        assert!(plan.misses[0].evicted_expert.is_none());
        assert_eq!(table.resident_count(), 4);

        // Batch [1, 9]: miss 9 must not evict expert 1, which is also needed.
        let slot1 = table.slot_for(1).unwrap();
        let plan = table.resolve_or_plan(&[1, 9]);
        assert_eq!(plan.hits, vec![(1, slot1)]);
        assert_eq!(plan.misses.len(), 1);
        assert_ne!(plan.misses[0].evicted_expert, Some(1));
        assert_eq!(table.slot_for(1), Some(slot1));
        assert_eq!(table.slot_for(9), Some(plan.misses[0].target_slot));

        // Duplicate ids within a batch are deduplicated.
        let plan = table.resolve_or_plan(&[12, 12, 12]);
        assert_eq!(plan.misses.len(), 1);
        assert!(plan.hits.is_empty());
        let plan = table.resolve_or_plan(&[12, 12]);
        assert_eq!(plan.hits.len(), 1);
        assert!(plan.misses.is_empty());
    }

    #[test]
    fn slot_table_pin_and_clock_lfu_eviction() {
        let mut table = SlotTable::new(16, 4);
        let plan = table.resolve_or_plan(&[0, 1, 2, 3]);
        assert_eq!(plan.misses.len(), 4);
        let slot1 = table.slot_for(1).unwrap();
        assert!(table.pin_expert(1));
        // Touch expert 2 repeatedly.
        for _ in 0..5 {
            let plan = table.resolve_or_plan(&[2]);
            assert_eq!(plan.hits.len(), 1);
        }
        let plan = table.resolve_or_plan(&[10]);
        assert_eq!(plan.misses.len(), 1);
        let evicted = plan.misses[0].evicted_expert.expect("eviction");
        assert_ne!(evicted, 1, "pinned expert must not be evicted");
        assert_ne!(evicted, 2, "hot clock/LFU expert should survive cold expert");
        assert_eq!(table.slot_for(1), Some(slot1));
        assert!(table.unpin_expert(1));
    }

    #[test]
    fn scan_bursts_do_not_evict_hot_experts() {
        // 85% residency: 7 hot experts plus 5 cold slots that can absorb scans.
        let mut table = SlotTable::new(64, 12);
        let hot: Vec<u16> = (0..7).collect();
        let cold: Vec<u16> = (100..105).collect();
        let mut initial = hot.clone();
        initial.extend_from_slice(&cold);
        let plan = table.resolve_or_plan(&initial);
        assert_eq!(plan.misses.len(), 12);
        for _ in 0..20 {
            let plan = table.resolve_or_plan(&hot);
            assert!(plan.misses.is_empty());
            assert_eq!(plan.hits.len(), hot.len());
        }
        // Stream one-hit scan experts through the cache. None of the hot
        // experts may be evicted by a single-use entry.
        for id in 20u16..60 {
            let plan = table.resolve_or_plan(&[id]);
            assert_eq!(plan.misses.len(), 1);
            // Touch the scan entry once so it is a true one-hit expert.
            let plan = table.resolve_or_plan(&[id]);
            assert_eq!(plan.hits.len(), 1);
            for &h in &hot {
                assert!(
                    table.slot_for(h).is_some(),
                    "hot expert {h} evicted by scan entry {id}"
                    );
            }
        }
        for &h in &hot {
            assert!(table.slot_for(h).is_some());
        }
    }

    #[test]
    fn workload_shift_adapts_after_hit_decay() {
        let mut table = SlotTable::new(32, 2);
        assert_eq!(table.resolve_or_plan(&[0, 1]).misses.len(), 2);
        // Expert 0 is hot under the old workload.
        for _ in 0..8 {
            assert_eq!(table.resolve_or_plan(&[0]).hits.len(), 1);
        }
        assert_eq!(table.hits[table.slot_for(0).unwrap() as usize], 9);

        // Shift to a stream of new experts. Hit decay must eventually age
        // expert 0 out instead of pinning it forever.
        let mut evicted_at = None;
        for step in 0..20_000usize {
            let id = 2 + (step % 14) as u16;
            let _ = table.resolve_or_plan(&[id]);
            if table.slot_for(0).is_none() {
                evicted_at = Some(step);
                break;
            }
        }
        let evicted_at = evicted_at.expect("old hot expert must age out after decay");
        assert!(
            evicted_at >= EVICTION_HALF_LIFE as usize,
            "expert 0 evicted too early at step {evicted_at}"
        );
        assert!(table.resident_count() > 0);
    }

    #[test]
    fn insertion_protected_clock_beats_or_matches_lru_on_interleaved_workload() {
        const NUM_EXPERTS: usize = 384;
        const CAPACITY: usize = 327;

        // Deterministic zipf-like sampler over each prompt's working set.
        fn sample_zipf(state: &mut u64, n: usize) -> usize {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*state >> 11) as f64) / ((1u64 << 53) as f64);
            // Power-law CDF inverse: exponent 1.05, heavily skewed to low ranks.
            let rank = ((1.0 + u * ((n as f64).powf(0.05) - 1.0)).powf(20.0) - 1.0)
                .round() as usize;
            rank.min(n - 1)
        }

        // Build a deterministic sequence of per-token batches: 3 sequential
        // prompts with ~280-expert zipfian working sets plus 1-hit speculative
        // noise, then 2x concurrent interleaving of prompts 1 and 2.
        let prompt_sets: [Vec<u16>; 3] = [
            (0..280u16).collect(),
            (80..360u16).collect(),
            (40..320u16).collect(),
        ];
        let mut batches: Vec<Vec<u16>> = Vec::new();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut noise_id = 360u16;
        let push_batch = |prompt: usize, batches: &mut Vec<Vec<u16>>, state: &mut u64, noise_id: &mut u16| {
            let set = &prompt_sets[prompt];
            let mut batch = Vec::with_capacity(7);
            while batch.len() < 6 {
                let e = set[sample_zipf(state, set.len())];
                if !batch.contains(&e) {
                    batch.push(e);
                }
            }
            // One-hit speculative/scan noise (never from this prompt's set).
            if (*state >> 3) % 3 == 0 {
                let mut n = *noise_id % NUM_EXPERTS as u16;
                while set.contains(&n) {
                    n = (n + 1) % NUM_EXPERTS as u16;
                }
                batch.push(n);
                *noise_id = (*noise_id).wrapping_add(1);
            }
            batches.push(batch);
        };
        for prompt in 0..3 {
            for _ in 0..900 {
                push_batch(prompt, &mut batches, &mut state, &mut noise_id);
            }
        }
        for step in 0..1400 {
            push_batch(1 + (step & 1), &mut batches, &mut state, &mut noise_id);
        }

        // Reference: pure LRU with the same capacity and exact same batches.
        let mut lru_order: Vec<u16> = Vec::with_capacity(CAPACITY);
        let mut lru_misses = 0usize;
        for batch in &batches {
            let mut seen = HashSet::new();
            for &id in batch {
                if !seen.insert(id) {
                    continue;
                }
                if let Some(pos) = lru_order.iter().position(|&x| x == id) {
                    lru_order.remove(pos);
                    lru_order.push(id);
                } else {
                    lru_misses += 1;
                    if lru_order.len() == CAPACITY {
                        lru_order.remove(0);
                    }
                    lru_order.push(id);
                }
            }
        }

        let mut table = SlotTable::new(NUM_EXPERTS, CAPACITY);
        let mut clock_misses = 0usize;
        let mut final_freq = vec![0u64; NUM_EXPERTS];
        let final_start = batches.len().saturating_sub(1400);
        for (step, batch) in batches.iter().enumerate() {
            let plan = table.resolve_or_plan(batch);
            clock_misses += plan.misses.len();
            if step >= final_start {
                for &id in batch {
                    final_freq[id as usize] += 1;
                }
            }
        }

        assert!(
            clock_misses <= lru_misses,
            "CLOCK cannibalized misses: clock={clock_misses} lru={lru_misses}"
        );

        // The hottest experts of the final concurrent phase must still be
        // resident (1-hit noise and cold working-set entries are evicted first).
        let mut ranked: Vec<usize> = (0..NUM_EXPERTS).collect();
        ranked.sort_by(|&a, &b| final_freq[b].cmp(&final_freq[a]).then(a.cmp(&b)));
        let resident_hot = ranked
            .iter()
            .take(8)
            .filter(|&&e| table.slot_for(e as u16).is_some())
            .count();
        assert_eq!(
            resident_hot, 8,
            "expected top-8 final-phase experts resident, got {resident_hot}/8 (clock misses={clock_misses}, lru={lru_misses})"
        );
    }

    #[test]
    fn slot_table_lend_and_restore_slots() {
        let mut table = SlotTable::new(8, 4);
        let plan = table.resolve_or_plan(&[0, 1, 2, 3]);
        assert_eq!(plan.misses.len(), 4);
        let before_slots: Vec<u16> = (0..4).map(|e| table.slot_for(e).unwrap()).collect();
        assert_eq!(before_slots, vec![0, 1, 2, 3]);

        assert_eq!(table.lend_slots(2), 2);
        assert_eq!(table.active_capacity, 2);
        assert_eq!(table.slot_for(0), Some(0));
        assert_eq!(table.slot_for(1), Some(1));
        assert_eq!(table.slot_for(2), None);
        assert_eq!(table.slot_for(3), None);
        assert!(table.slot_to_expert[2].is_none());
        assert!(table.slot_to_expert[3].is_none());

        // Lending more than active clamps.
        assert_eq!(table.lend_slots(10), 2);
        assert_eq!(table.active_capacity, 0);
        assert_eq!(table.slot_for(0), None);
        assert_eq!(table.lend_slots(1), 0);

        // Restore is clamped to max_capacity.
        assert_eq!(table.restore_slots(3), 3);
        assert_eq!(table.active_capacity, 3);
        assert_eq!(table.restore_slots(99), 1);
        assert_eq!(table.active_capacity, 4);
        assert_eq!(table.restore_slots(1), 0);

        // Restored slots are free and reusable.
        let plan = table.resolve_or_plan(&[5, 6]);
        assert_eq!(plan.misses.len(), 2);
        assert!(plan.misses.iter().all(|m| m.evicted_expert.is_none()));
        assert_eq!(table.resident_count(), 2);
    }

    #[test]
    fn residency_profile_json_roundtrip_and_warm_start() {
        let mut table = SlotTable::new(16, 4);
        table.resolve_or_plan(&[1, 2, 3, 4]);
        for _ in 0..3 {
            table.resolve_or_plan(&[3]);
        }
        for _ in 0..2 {
            table.resolve_or_plan(&[2]);
        }

        let mut profile = ResidencyProfile::new("DeepSeek-V4.1-Flash-oQ4e");
        profile.record_layer(7, &table);
        assert_eq!(profile.hot_experts(7)[0], 3);
        assert_eq!(profile.hot_experts(7)[1], 2);

        let path = temp_profile_path("roundtrip");
        profile.save_to_path(&path).unwrap();
        let loaded = ResidencyProfile::load_from_path(&path).unwrap();
        assert_eq!(loaded, profile);
        assert_eq!(loaded.version, 1);
        assert_eq!(loaded.model_id, "DeepSeek-V4.1-Flash-oQ4e");
        assert!(loaded.layer_capacities.is_empty());

        let mut with_caps = profile.clone();
        with_caps.layer_capacities = vec![384, 360, 356, 340];
        let caps_path = temp_profile_path("roundtrip_caps");
        with_caps.save_to_path(&caps_path).unwrap();
        let loaded_caps = ResidencyProfile::load_from_path(&caps_path).unwrap();
        assert_eq!(loaded_caps.layer_capacities, vec![384, 360, 356, 340]);
        let legacy: ResidencyProfile =
            serde_json::from_str(r#"{"version":1,"model_id":"legacy","layers":[]}"#).unwrap();
        assert!(legacy.layer_capacities.is_empty());
        let _ = fs::remove_dir_all(caps_path.parent().unwrap());

        let mut warm = SlotTable::new(16, 4);
        let plan = loaded.warm_start_table(7, &mut warm);
        assert_eq!(plan.misses.len(), 4);
        assert_eq!(warm.slot_for(3), Some(0));
        assert_eq!(warm.slot_for(2), Some(1));

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn residency_profile_standard_path_is_under_cache_dir() {
        let path = ResidencyProfile::profile_path("org/DeepSeek V4.1");
        assert!(path.ends_with("org_DeepSeek_V4.1.json"));
        let parent = path.parent().unwrap();
        assert!(parent.ends_with("profiles"));
        assert!(parent.parent().unwrap().ends_with("burger_factory"));
        assert!(parent.parent().unwrap().parent().unwrap().ends_with(".cache"));
    }

    #[test]
    fn tensor_names_match_deepseek_layout() {
        let names = ExpertTensorNames::for_layer(14);
        assert_eq!(
            names.w1_weight,
            "language_model.layers.14.ffn.experts.w1.weight"
        );
        assert_eq!(
            names.w1_scale,
            "language_model.layers.14.ffn.experts.w1.scales"
        );
        assert_eq!(
            names.w2_weight,
            "language_model.layers.14.ffn.experts.w2.weight"
        );
        assert_eq!(
            names.w2_scale,
            "language_model.layers.14.ffn.experts.w2.scales"
        );
    }

    #[test]
    fn pack_e8m0_rows_into_matches_reference() {
        let rows = 37usize;
        let cols = 72usize;
        let mut raw = vec![0u8; rows * cols];
        let mut state = 7u32;
        for row in 0..rows {
            let base = 100u8 + (row % 5) as u8;
            for col in 0..cols {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                raw[row * cols + col] = base + ((state >> 24) % 8) as u8;
            }
        }
        let want = bf_weights::pack_e8m0_rows(&raw, rows, cols).unwrap();
        let mut dst = vec![0u8; want.len()];
        let written = pack_e8m0_rows_into(&raw, rows, cols, &mut dst).unwrap();
        assert_eq!(written, want.len());
        assert_eq!(dst, want);
    }

    #[test]
    fn parallel_io_jobs_copy_weights_and_pack_scales_bit_exact() {
        use std::io::Write;

        let path = temp_profile_path("parallel_io");
        let dir = path.parent().unwrap().to_path_buf();
        let file_path = dir.join("expert.bin");
        let n = 48usize;
        let weight_len = 128usize;
        let rows = 6usize;
        let cols = 8usize;
        let raw_len = rows * cols;
        let packed_len = bf_weights::pack_e8m0_rows(&vec![0u8; raw_len], rows, cols)
            .unwrap()
            .len();
        let stride = weight_len + raw_len;

        let mut file_bytes = Vec::new();
        let mut weight_expected = Vec::with_capacity(n);
        let mut packed_expected = Vec::with_capacity(n);
        for i in 0..n {
            let weight: Vec<u8> = (0..weight_len)
                .map(|j| ((i * 31 + j * 7 + 3) & 0xFF) as u8)
                .collect();
            let mut raw = vec![0u8; raw_len];
            for row in 0..rows {
                let base = 80u8 + ((i + row) % 40) as u8;
                for col in 0..cols {
                    raw[row * cols + col] = base + ((i + row + col) % 8) as u8;
                }
            }
            packed_expected.push(bf_weights::pack_e8m0_rows(&raw, rows, cols).unwrap());
            file_bytes.extend_from_slice(&weight);
            file_bytes.extend_from_slice(&raw);
            weight_expected.push(weight);
        }
        let mut file = File::create(&file_path).unwrap();
        file.write_all(&file_bytes).unwrap();
        file.flush().unwrap();
        let file = Arc::new(File::open(&file_path).unwrap());
        bf_weights::safetensors::set_file_nocache(&file);

        for round in 0..2 {
            let mut weights = vec![0u8; n * weight_len];
            let mut scales = vec![0u8; n * packed_len];
            let weights_base = weights.as_mut_ptr() as usize;
            let scales_base = scales.as_mut_ptr() as usize;
            let mut jobs = Vec::with_capacity(n * 2);
            for i in 0..n {
                jobs.push(IoJob {
                    file: Arc::clone(&file),
                    file_offset: (i * stride) as u64,
                    dst_addr: weights_base + i * weight_len,
                    dst_len: weight_len,
                    raw_len: weight_len,
                    kind: IoJobKind::Raw,
                    path: file_path.clone(),
                });
                jobs.push(IoJob {
                    file: Arc::clone(&file),
                    file_offset: (i * stride + weight_len) as u64,
                    dst_addr: scales_base + i * packed_len,
                    dst_len: packed_len,
                    raw_len,
                    kind: IoJobKind::Scale {
                        rows,
                        orig_cols: cols,
                        packed: true,
                    },
                    path: file_path.clone(),
                });
            }
            run_io_jobs(jobs).unwrap_or_else(|e| panic!("round {round} failed: {e}"));
            for i in 0..n {
                assert_eq!(
                    &weights[i * weight_len..(i + 1) * weight_len],
                    weight_expected[i].as_slice()
                );
                assert_eq!(
                    &scales[i * packed_len..(i + 1) * packed_len],
                    packed_expected[i].as_slice()
                );
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_io_batches_overlap_without_deadlock() {
        use std::io::Write;
        use std::sync::Barrier;

        let path = temp_profile_path("concurrent_io_pool");
        let dir = path.parent().unwrap().to_path_buf();
        let file_path = dir.join("expert.bin");
        let num_jobs = 64usize;
        let block_len = 4096usize;
        let block_byte = |offset: usize| ((offset.wrapping_mul(31) + 7) & 0xFF) as u8;
        let file_bytes: Vec<u8> = (0..num_jobs * block_len).map(block_byte).collect();
        let mut file = File::create(&file_path).unwrap();
        file.write_all(&file_bytes).unwrap();
        file.flush().unwrap();
        let file = Arc::new(File::open(&file_path).unwrap());
        bf_weights::safetensors::set_file_nocache(&file);

        let build_jobs =
            |file: &Arc<File>, dsts: &[usize], offset_base: usize| -> Vec<IoJob> {
                (0..num_jobs)
                    .map(|i| IoJob {
                        file: Arc::clone(file),
                        file_offset: ((i + offset_base) % num_jobs * block_len) as u64,
                        dst_addr: dsts[i],
                        dst_len: block_len,
                        raw_len: block_len,
                        kind: IoJobKind::Raw,
                        path: file_path.clone(),
                    })
                    .collect()
            };

        // Two batches submitted back-to-back without the caller helping via
        // `execute_next`: the multi-batch queue must feed both from the worker
        // pool concurrently instead of overwriting or serializing one behind
        // the other.
        let mut bufs_a: Vec<Vec<u8>> = (0..num_jobs).map(|_| vec![0u8; block_len]).collect();
        let mut bufs_b: Vec<Vec<u8>> = (0..num_jobs).map(|_| vec![0u8; block_len]).collect();
        let dsts_a: Vec<usize> = bufs_a.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
        let dsts_b: Vec<usize> = bufs_b.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
        let batch_a =
            submit_io_jobs_async(build_jobs(&file, &dsts_a, 0)).expect("batch a non-empty");
        let batch_b =
            submit_io_jobs_async(build_jobs(&file, &dsts_b, 17)).expect("batch b non-empty");
        batch_a.wait().unwrap();
        batch_b.wait().unwrap();
        for i in 0..num_jobs {
            let src_a = (i % num_jobs) * block_len;
            let src_b = ((i + 17) % num_jobs) * block_len;
            assert_eq!(bufs_a[i].as_slice(), &file_bytes[src_a..src_a + block_len]);
            assert_eq!(bufs_b[i].as_slice(), &file_bytes[src_b..src_b + block_len]);
        }
        assert!(submit_io_jobs_async(Vec::new()).is_none());

        // Two caller threads entering `run_io_jobs` simultaneously must both
        // make progress on the shared pool without deadlocking.
        let barrier = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for offset_base in [0usize, 23] {
            let file = Arc::clone(&file);
            let barrier = Arc::clone(&barrier);
            let file_path = file_path.clone();
            let block_byte = block_byte;
            handles.push(thread::spawn(move || {
                let mut bufs: Vec<Vec<u8>> =
                    (0..num_jobs).map(|_| vec![0u8; block_len]).collect();
                let dsts: Vec<usize> =
                    bufs.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
                let jobs: Vec<IoJob> = (0..num_jobs)
                    .map(|i| IoJob {
                        file: Arc::clone(&file),
                        file_offset: ((i + offset_base) % num_jobs * block_len) as u64,
                        dst_addr: dsts[i],
                        dst_len: block_len,
                        raw_len: block_len,
                        kind: IoJobKind::Raw,
                        path: file_path.clone(),
                    })
                    .collect();
                barrier.wait();
                run_io_jobs(jobs).unwrap();
                for i in 0..num_jobs {
                    let src = ((i + offset_base) % num_jobs) * block_len;
                    let expected: Vec<u8> = (src..src + block_len).map(block_byte).collect();
                    assert_eq!(bufs[i], expected);
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        // Dropping a `PendingResidentMissLoad` waits for its queued batch so
        // caller-owned buffers are never written after drop.
        let mut bufs_drop: Vec<Vec<u8>> =
            (0..num_jobs).map(|_| vec![0u8; block_len]).collect();
        let dsts_drop: Vec<usize> = bufs_drop
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();
        let pending = PendingResidentMissLoad {
            batch: submit_io_jobs_async(build_jobs(&file, &dsts_drop, 5)),
        };
        drop(pending);
        for i in 0..num_jobs {
            let src = ((i + 5) % num_jobs) * block_len;
            assert_eq!(
                bufs_drop[i].as_slice(),
                &file_bytes[src..src + block_len]
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_fetch_rejects_duplicate_target_slots() {
        let duplicate = [
            MissSlot {
                expert_id: 0,
                target_slot: 2,
                evicted_expert: None,
            },
            MissSlot {
                expert_id: 1,
                target_slot: 2,
                evicted_expert: None,
            },
        ];
        match validate_miss_batch(&duplicate, 4, 4).unwrap_err() {
            OffloadError::InvalidArgument(message) => {
                assert!(message.contains("duplicate target_slot 2"), "{message}");
            }
            other => panic!("expected InvalidArgument, got {other:?}"),
        }

        let unique = [
            MissSlot {
                expert_id: 0,
                target_slot: 0,
                evicted_expert: None,
            },
            MissSlot {
                expert_id: 1,
                target_slot: 1,
                evicted_expert: None,
            },
        ];
        validate_miss_batch(&unique, 4, 4).unwrap();

        let out_of_range = [MissSlot {
            expert_id: 4,
            target_slot: 0,
            evicted_expert: None,
        }];
        assert!(matches!(
            validate_miss_batch(&out_of_range, 4, 4),
            Err(OffloadError::InvalidArgument(_))
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn parallel_warm_and_fetch_match_safetensors_bytes() {
        use std::io::Write;

        let path = temp_profile_path("parallel_pool");
        let dir = path.parent().unwrap().to_path_buf();
        let num_experts = 4usize;
        let dim = 256usize;
        let inter_dim = 256usize;
        let layout = ExpertLayout {
            num_experts,
            dim,
            inter_dim,
            use_packed_scales: true,
        };
        let names = ExpertTensorNames::for_layer_prefix("language_model.layers.0");
        let weight_len = layout.w1_weight_bytes();
        let w2_weight_len = layout.w2_weight_bytes();
        let w1_rows = inter_dim;
        let w1_cols = dim / 32;
        let w2_rows = dim;
        let w2_cols = inter_dim / 32;
        let w1_scale_raw = w1_rows * w1_cols;
        let w2_scale_raw = w2_rows * w2_cols;
        let w1_scale_packed = layout.w1_scale_bytes();
        let w2_scale_packed = layout.w2_scale_bytes();

        let make_weight = |seed: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((seed.wrapping_mul(131) + i.wrapping_mul(17) + 7) & 0xFF) as u8)
                .collect()
        };
        let make_scale_raw = |seed: usize, rows: usize, cols: usize| -> Vec<u8> {
            let mut raw = vec![0u8; rows * cols];
            for row in 0..rows {
                let base = 40u8 + ((seed + row) % 40) as u8;
                for col in 0..cols {
                    raw[row * cols + col] = base + ((seed + row + col) % 8) as u8;
                }
            }
            raw
        };

        let mut w1_w = Vec::new();
        let mut w3_w = Vec::new();
        let mut w2_w = Vec::new();
        let mut w1_s = Vec::new();
        let mut w3_s = Vec::new();
        let mut w2_s = Vec::new();
        for expert in 0..num_experts {
            w1_w.push(make_weight(expert * 6 + 1, weight_len));
            w3_w.push(make_weight(expert * 6 + 2, weight_len));
            w2_w.push(make_weight(expert * 6 + 3, w2_weight_len));
            w1_s.push(make_scale_raw(expert * 6 + 4, w1_rows, w1_cols));
            w3_s.push(make_scale_raw(expert * 6 + 5, w1_rows, w1_cols));
            w2_s.push(make_scale_raw(expert * 6 + 6, w2_rows, w2_cols));
        }

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add_tensor =
            |name: &str, dtype: &str, shape: Vec<usize>, per_expert: &[Vec<u8>]| {
                let start = data.len();
                for bytes in per_expert {
                    data.extend_from_slice(bytes);
                }
                let end = data.len();
                header.insert(
                    name.to_string(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            };
        add_tensor(
            &names.w1_weight,
            "U32",
            vec![num_experts, inter_dim, dim / 8],
            &w1_w,
        );
        add_tensor(
            &names.w3_weight,
            "U32",
            vec![num_experts, inter_dim, dim / 8],
            &w3_w,
        );
        add_tensor(
            &names.w2_weight,
            "U32",
            vec![num_experts, dim, inter_dim / 8],
            &w2_w,
        );
        add_tensor(
            &names.w1_scale,
            "U8",
            vec![num_experts, inter_dim, dim / 32],
            &w1_s,
        );
        add_tensor(
            &names.w3_scale,
            "U8",
            vec![num_experts, inter_dim, dim / 32],
            &w3_s,
        );
        add_tensor(
            &names.w2_scale,
            "U8",
            vec![num_experts, dim, inter_dim / 32],
            &w2_s,
        );

        let mut header_bytes =
            serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let shard_path = dir.join("model.safetensors");
        let mut shard = File::create(&shard_path).unwrap();
        shard
            .write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        shard.write_all(&header_bytes).unwrap();
        shard.write_all(&data).unwrap();
        shard.flush().unwrap();

        let store = SafetensorsStore::open_dir(&dir).unwrap();
        let device = Device::system_default().expect("Metal device");
        let io_queue = device.new_io_command_queue().unwrap();
        let io_files = HashMap::new();

        let expected_w1_s: Vec<Vec<u8>> = w1_s
            .iter()
            .map(|raw| bf_weights::pack_e8m0_rows(raw, w1_rows, w1_cols).unwrap())
            .collect();
        let expected_w3_s: Vec<Vec<u8>> = w3_s
            .iter()
            .map(|raw| bf_weights::pack_e8m0_rows(raw, w1_rows, w1_cols).unwrap())
            .collect();
        let expected_w2_s: Vec<Vec<u8>> = w2_s
            .iter()
            .map(|raw| bf_weights::pack_e8m0_rows(raw, w2_rows, w2_cols).unwrap())
            .collect();

        let check_expert = |pool: &LayerExpertPool, expert: usize, slot: usize| {
            let w1 = pool.w1_w().as_bytes();
            let w3 = pool.w3_w().as_bytes();
            let w2 = pool.w2_w().as_bytes();
            let s1 = pool.w1_s().as_bytes();
            let s3 = pool.w3_s().as_bytes();
            let s2 = pool.w2_s().as_bytes();
            assert_eq!(
                &w1[slot * weight_len..(slot + 1) * weight_len],
                w1_w[expert].as_slice()
            );
            assert_eq!(
                &w3[slot * weight_len..(slot + 1) * weight_len],
                w3_w[expert].as_slice()
            );
            assert_eq!(
                &w2[slot * w2_weight_len..(slot + 1) * w2_weight_len],
                w2_w[expert].as_slice()
            );
            assert_eq!(
                &s1[slot * w1_scale_packed..(slot + 1) * w1_scale_packed],
                expected_w1_s[expert].as_slice()
            );
            assert_eq!(
                &s3[slot * w1_scale_packed..(slot + 1) * w1_scale_packed],
                expected_w3_s[expert].as_slice()
            );
            assert_eq!(
                &s2[slot * w2_scale_packed..(slot + 1) * w2_scale_packed],
                expected_w2_s[expert].as_slice()
            );
            assert_eq!(w1_scale_raw, w1_rows * w1_cols);
            assert_eq!(w2_scale_raw, w2_rows * w2_cols);
        };

        let table = SlotTable::new(num_experts, num_experts);
        let mut pool = LayerExpertPool::new(
            &device,
            &store,
            "language_model.layers.0",
            layout,
            table,
        )
        .unwrap();
        assert_eq!(
            pool.warm_experts(&store, &io_queue, &io_files, &[0, 1, 2, 3])
                .unwrap(),
            4
        );
        for expert in 0..num_experts {
            let slot = pool.slot_for(expert as u16).unwrap() as usize;
            check_expert(&pool, expert, slot);
        }

        let table = SlotTable::new(num_experts, 2);
        let mut pool = LayerExpertPool::new(
            &device,
            &store,
            "language_model.layers.0",
            layout,
            table,
        )
        .unwrap();
        let plan = pool.resolve_or_plan(&[2, 3]);
        assert_eq!(plan.misses.len(), 2);
        pool.fetch_misses_io(&store, &io_queue, &io_files, &plan.misses, None)
            .unwrap();
        for miss in &plan.misses {
            check_expert(&pool, miss.expert_id as usize, miss.target_slot as usize);
        }

        let duplicate = [
            MissSlot {
                expert_id: 0,
                target_slot: 0,
                evicted_expert: None,
            },
            MissSlot {
                expert_id: 1,
                target_slot: 0,
                evicted_expert: None,
            },
        ];
        let err = pool
            .fetch_misses_io(&store, &io_queue, &io_files, &duplicate, None)
            .unwrap_err();
        assert!(matches!(err, OffloadError::InvalidArgument(_)));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_miss_batch_stack_and_heap_paths_reject_duplicates_and_ranges() {
        let miss = |expert_id: u16, target_slot: u16| MissSlot {
            expert_id,
            target_slot,
            evicted_expert: None,
        };

        // DeepSeek-sized 384-expert tables take the zero-allocation stack path.
        validate_miss_batch(&[miss(0, 0), miss(383, 383)], 384, 384).unwrap();
        assert!(matches!(
            validate_miss_batch(&[miss(0, 1), miss(1, 1)], 384, 384),
            Err(OffloadError::InvalidArgument(_))
        ));
        assert!(matches!(
            validate_miss_batch(&[miss(384, 0)], 384, 384),
            Err(OffloadError::InvalidArgument(_))
        ));
        assert!(matches!(
            validate_miss_batch(&[miss(0, 384)], 384, 384),
            Err(OffloadError::SlotOutOfRange { .. })
        ));

        // Boundary below 512 still uses the stack array.
        validate_miss_batch(&[miss(0, 510)], 600, 511).unwrap();
        assert!(matches!(
            validate_miss_batch(&[miss(0, 510), miss(1, 510)], 600, 511),
            Err(OffloadError::InvalidArgument(_))
        ));

        // Capacities >= 512 fall back to the heap Vec path.
        validate_miss_batch(&[miss(0, 512), miss(599, 1023)], 600, 1024).unwrap();
        assert!(matches!(
            validate_miss_batch(&[miss(0, 512), miss(1, 512)], 600, 1024),
            Err(OffloadError::InvalidArgument(_))
        ));
        assert!(matches!(
            validate_miss_batch(&[miss(0, 1024)], 600, 1024),
            Err(OffloadError::SlotOutOfRange { .. })
        ));
        validate_miss_batch(&[], 0, 0).unwrap();
    }

    #[test]
    fn slot_table_record_cold_uses_updates_hotness_without_touching_residency() {
        let mut table = SlotTable::new(16, 2);
        table.resolve_or_plan(&[0, 1]);
        for _ in 0..3 {
            assert!(table.resolve_or_plan(&[0]).misses.is_empty());
        }
        let slots_before = [table.slot_for(0), table.slot_for(1)];
        let hits_before = table.hits.clone();
        let last_used_before = table.last_used.clone();
        let resident_decay_before = [table.decayed_uses[0], table.decayed_uses[1]];
        let clock_before = table.update_clock;

        let recorded = table.record_cold_uses(&[5, 5, 5, 1, 6, u16::MAX, 0]);
        assert_eq!(recorded, 4, "only valid non-resident uses are recorded");
        assert_eq!(table.update_clock, clock_before + 1);
        assert_eq!(table.slot_for(0), slots_before[0]);
        assert_eq!(table.slot_for(1), slots_before[1]);
        assert!(table.slot_for(5).is_none());
        assert!(table.slot_for(6).is_none());
        assert_eq!(table.resident_count(), 2);
        assert_eq!(table.hits, hits_before);
        assert_eq!(table.last_used, last_used_before);
        assert_eq!(table.decayed_uses[0], resident_decay_before[0]);
        assert_eq!(table.decayed_uses[1], resident_decay_before[1]);
        assert!(table.decayed_uses[5].0 > table.decayed_uses[6].0);
        assert!(table.decayed_uses[6].0 > 0.0);
        assert!(table.eviction_score(5) > table.eviction_score(6));
        assert!(table.eviction_score(6) > 0.0);
        assert!(table.expert_hotness(5) > table.expert_hotness(6));
        assert_eq!(table.expert_hotness(7), f64::NEG_INFINITY);

        // An empty slice is a no-op and does not advance the decay clock.
        assert_eq!(table.record_cold_uses(&[]), 0);
        assert_eq!(table.update_clock, clock_before + 1);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn layer_pool_prefill_hotness_feedback_and_all_hit_slot_mapping() {
        let layout = ExpertLayout {
            num_experts: 8,
            dim: 256,
            inter_dim: 256,
            use_packed_scales: false,
        };
        let mut pool = host_pool_for_test(layout, SlotTable::new(8, 4), Vec::new());
        assert_eq!(pool.resolve_or_plan(&[1, 4, 7]).misses.len(), 3);
        let slots_before = [
            pool.slot_for(1),
            pool.slot_for(4),
            pool.slot_for(7),
        ];
        let hits_before = pool.table().hits.clone();
        let last_used_before = pool.table().last_used.clone();
        let clock_before = pool.table().update_clock;

        pool.record_prefill_routed_experts(&[
            1, 4, 2, 2, 2, 5, 8, u32::MAX, 1, 7,
        ]);

        assert_eq!(pool.slot_for(1), slots_before[0]);
        assert_eq!(pool.slot_for(4), slots_before[1]);
        assert_eq!(pool.slot_for(7), slots_before[2]);
        assert!(pool.slot_for(2).is_none());
        assert!(pool.slot_for(5).is_none());
        assert_eq!(pool.table().resident_count(), 3);
        assert!(pool.table().update_clock > clock_before);

        // Resident hits are touched once per unique id; cold routes accumulate
        // full per-occurrence hotness without changing residency.
        for expert in [1u16, 4, 7] {
            let slot = pool.slot_for(expert).unwrap() as usize;
            assert_eq!(pool.table().hits[slot], hits_before[slot] + 1);
            assert!(pool.table().last_used[slot] > last_used_before[slot]);
        }
        assert_eq!(pool.table().decayed_uses[2].0, 3.0);
        assert_eq!(pool.table().decayed_uses[5].0, 1.0);
        assert!(pool.table().eviction_score(2) > pool.table().eviction_score(5));
        assert!(pool.table().eviction_score(5) > 0.0);

        // Zero-allocation all-hit mapping writes route-ordered slots and is
        // strictly read-only on slot-table metadata.
        let before_hits = pool.table().hits.clone();
        let before_last_used = pool.table().last_used.clone();
        let before_decay = pool.table().decayed_uses.clone();
        let before_clock = pool.table().update_clock;
        let mut out = [u32::MAX; 4];
        assert!(pool.try_map_all_resident_hits(&[1, 4, 1, 7], &mut out));
        assert_eq!(
            out,
            [
                pool.slot_for(1).unwrap() as u32,
                pool.slot_for(4).unwrap() as u32,
                pool.slot_for(1).unwrap() as u32,
                pool.slot_for(7).unwrap() as u32,
            ]
        );
        let mut out_again = [u32::MAX; 4];
        assert!(pool.try_map_all_resident_hits(&[7, 1, 4, 1], &mut out_again));
        assert_eq!(
            out_again,
            [
                pool.slot_for(7).unwrap() as u32,
                pool.slot_for(1).unwrap() as u32,
                pool.slot_for(4).unwrap() as u32,
                pool.slot_for(1).unwrap() as u32,
            ]
        );
        assert_eq!(pool.table().hits, before_hits);
        assert_eq!(pool.table().last_used, before_last_used);
        assert_eq!(pool.table().decayed_uses, before_decay);
        assert_eq!(pool.table().update_clock, before_clock);

        // Misses, short outputs, invalid/out-of-range ids, and short buffers
        // return false without modifying out_slots or residency.
        let mut sentinel = [99u32; 3];
        assert!(!pool.try_map_all_resident_hits(&[1, 2, 4], &mut sentinel));
        assert_eq!(sentinel, [99u32; 3]);
        let mut short = [99u32; 2];
        assert!(!pool.try_map_all_resident_hits(&[1, 4, 7], &mut short));
        assert_eq!(short, [99u32; 2]);
        let mut invalid = [99u32; 2];
        assert!(!pool.try_map_all_resident_hits(&[1, 8], &mut invalid));
        assert_eq!(invalid, [99u32; 2]);
        assert!(!pool.try_map_all_resident_hits(&[u32::MAX], &mut invalid[..1]));
        assert_eq!(invalid, [99u32; 2]);
        assert!(pool.try_map_all_resident_hits(&[], &mut []));
        assert_eq!(pool.slot_for(1), slots_before[0]);
        assert_eq!(pool.slot_for(4), slots_before[1]);
        assert_eq!(pool.slot_for(7), slots_before[2]);
        assert!(pool.slot_for(2).is_none());
    }

    fn assert_slot_table_invariants(table: &SlotTable) {
        let cap = table.max_capacity();
        assert_eq!(table.active_capacity(), cap);
        assert_eq!(table.slot_to_expert.len(), cap);
        assert_eq!(table.pinned.len(), cap);
        assert_eq!(table.hits.len(), cap);
        assert_eq!(table.last_used.len(), cap);
        assert_eq!(table.referenced.len(), cap);
        if cap == 0 {
            assert_eq!(table.clock_cursor, 0);
        } else {
            assert!(table.clock_cursor < cap);
        }

        let mut seen_experts = HashSet::new();
        for (slot, &entry) in table.slot_to_expert.iter().enumerate() {
            if let Some(expert) = entry {
                assert!((expert as usize) < table.num_experts());
                assert!(seen_experts.insert(expert), "duplicate expert {expert}");
                assert_eq!(table.expert_to_slot[expert as usize], Some(slot as u16));
                assert_eq!(table.slot_for(expert), Some(slot as u16));
            }
        }
        for (expert, &slot_opt) in table.expert_to_slot.iter().enumerate() {
            if let Some(slot) = slot_opt {
                assert!((slot as usize) < cap);
                assert_eq!(table.slot_to_expert[slot as usize], Some(expert as u16));
            }
        }
    }

    #[test]
    fn slot_table_resize_capacity_shrink_evicts_lowest_score_and_compacts() {
        let mut table = SlotTable::new(16, 6);
        table.resolve_or_plan(&[0, 1, 2, 3, 4, 5]);
        // Make experts 1, 3, 5 hot; pin expert 4 even though it is cold; leave 0 and 2 cold.
        for _ in 0..8 {
            table.resolve_or_plan(&[1, 5]);
        }
        for _ in 0..4 {
            table.resolve_or_plan(&[3]);
        }
        assert!(table.pin_expert(4));

        // No-op resize returns empty plan and preserves everything.
        let noop = table.resize_capacity(6);
        assert_eq!(noop.old_capacity, 6);
        assert_eq!(noop.new_capacity, 6);
        assert!(noop.kept_slot_moves.is_empty());
        assert!(noop.evicted_experts.is_empty());
        assert!(noop.promoted_experts.is_empty());
        assert_slot_table_invariants(&table);

        // Shrink 6 -> 4: lowest-score unpinned experts 0 and 2 must be evicted,
        // while hot (1, 3, 5) and pinned (4) survive compacted into 0..4.
        let plan = table.resize_capacity(4);
        assert_eq!(plan.old_capacity, 6);
        assert_eq!(plan.new_capacity, 4);
        assert!(plan.promoted_experts.is_empty());
        assert_eq!(plan.evicted_experts.len(), 2);
        assert!(plan.evicted_experts.contains(&0));
        assert!(plan.evicted_experts.contains(&2));
        assert_eq!(plan.kept_slot_moves.len(), 4);
        assert_eq!(table.max_capacity(), 4);
        assert_eq!(table.resident_count(), 4);
        assert_slot_table_invariants(&table);

        // Survivors are compacted contiguously in ascending old-slot order:
        // old slots 1->0 (exp 1), 3->1 (exp 3), 4->2 (exp 4, pinned), 5->3 (exp 5).
        assert_eq!(
            plan.kept_slot_moves,
            vec![(1, 0, 1), (3, 1, 3), (4, 2, 4), (5, 3, 5)]
        );
        assert_eq!(table.slot_for(0), None);
        assert_eq!(table.slot_for(2), None);
        assert_eq!(table.slot_for(1), Some(0));
        assert_eq!(table.slot_for(3), Some(1));
        assert_eq!(table.slot_for(4), Some(2));
        assert_eq!(table.slot_for(5), Some(3));
        assert!(table.pinned[2], "pin metadata must follow compacted expert 4");
        assert!(!table.pinned[0]);

        // Shrink all the way to 0 evicts every remaining resident cleanly.
        let zero = table.resize_capacity(0);
        assert_eq!(zero.old_capacity, 4);
        assert_eq!(zero.new_capacity, 0);
        assert!(zero.kept_slot_moves.is_empty());
        assert_eq!(zero.evicted_experts.len(), 4);
        assert_eq!(table.resident_count(), 0);
        assert_slot_table_invariants(&table);
    }

    #[test]
    fn slot_table_resize_capacity_grow_preserves_slots_and_promotes_hottest_cold_and_probation() {
        let mut table = SlotTable::new(12, 3);
        table.resolve_or_plan(&[2, 5, 8]);
        let before_slots = [
            table.slot_for(2).unwrap(),
            table.slot_for(5).unwrap(),
            table.slot_for(8).unwrap(),
        ];

        // Accumulate cold uses and probation misses for non-resident experts:
        // expert 9 has 5 cold uses (hottest), expert 4 has 2 cold uses,
        // expert 11 has a recent probation miss (score ~1.0).
        table.record_cold_uses(&[9, 9, 9, 9, 9, 4, 4]);
        table.record_probation_miss(11);

        // Grow 3 -> 5: promotes top 2 non-resident experts (9 and 4) into slots 3 and 4,
        // preserving slots 0..3 with zero reindexing.
        let plan = table.resize_capacity(5);
        assert_eq!(plan.old_capacity, 3);
        assert_eq!(plan.new_capacity, 5);
        assert!(plan.evicted_experts.is_empty());
        assert_eq!(
            plan.kept_slot_moves,
            vec![
                (before_slots[0], before_slots[0], 2),
                (before_slots[1], before_slots[1], 5),
                (before_slots[2], before_slots[2], 8),
            ]
        );
        assert_eq!(plan.promoted_experts, vec![(3, 9), (4, 4)]);
        assert_eq!(table.slot_for(2), Some(before_slots[0]));
        assert_eq!(table.slot_for(5), Some(before_slots[1]));
        assert_eq!(table.slot_for(8), Some(before_slots[2]));
        assert_eq!(table.slot_for(9), Some(3));
        assert_eq!(table.slot_for(4), Some(4));
        assert_eq!(table.slot_for(11), None);
        assert_slot_table_invariants(&table);

        // Grow 5 -> 8: only expert 11 still has probation evidence; it promotes
        // into slot 5 and slots 6..8 stay free for zero-eviction admission.
        let plan2 = table.resize_capacity(8);
        assert_eq!(plan2.old_capacity, 5);
        assert_eq!(plan2.new_capacity, 8);
        assert_eq!(plan2.promoted_experts, vec![(5, 11)]);
        assert_eq!(table.slot_for(11), Some(5));
        assert!(table.eviction_score(11) >= 1.0 - 1e-9);
        assert_eq!(table.slot_to_expert[6], None);
        assert_eq!(table.slot_to_expert[7], None);
        assert_slot_table_invariants(&table);

        // Growing past num_experts clamps cleanly to num_experts.
        let clamped = table.resize_capacity(99);
        assert_eq!(clamped.old_capacity, 8);
        assert_eq!(clamped.new_capacity, 12);
        assert_eq!(table.max_capacity(), 12);
        assert_slot_table_invariants(&table);
    }

    static LIVE_REBALANCE_ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_live_rebalance_env<T>(vars: &[(&str, Option<&str>)], f: impl FnOnce() -> T) -> T {
        let _guard = LIVE_REBALANCE_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let previous: Vec<(&str, Option<std::ffi::OsString>)> = vars
            .iter()
            .map(|&(k, _)| (k, std::env::var_os(k)))
            .collect();
        for &(k, v) in vars {
            match v {
                // SAFETY: tests serialize environment mutation with LIVE_REBALANCE_ENV_LOCK.
                Some(val) => unsafe { std::env::set_var(k, val) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        for (k, prev) in previous {
            match prev {
                // SAFETY: tests serialize environment mutation with LIVE_REBALANCE_ENV_LOCK.
                Some(val) => unsafe { std::env::set_var(k, val) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        match result {
            Ok(val) => val,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    #[test]
    fn live_rebalance_config_env_defaults_and_kill_switch() {
        let keys = [
            ("BF_LIVE_REBALANCE", None),
            ("BF_LIVE_REBALANCE_INTERVAL_SECS", None),
            ("BF_LIVE_REBALANCE_MAX_SHIFT", None),
            ("BF_LIVE_REBALANCE_MAX_TOTAL_MOVED", None),
            ("BF_LIVE_REBALANCE_MIN_MISSES", None),
        ];
        with_live_rebalance_env(&keys, || {
            let cfg = LiveRebalanceConfig::from_env();
            assert!(!cfg.enabled);
            assert_eq!(cfg.interval, Duration::from_secs(60));
            assert_eq!(cfg.max_shift, 16);
            assert_eq!(cfg.max_total_moved, 96);
            assert_eq!(cfg.min_misses, 128);
        });

        let custom = [
            ("BF_LIVE_REBALANCE", Some("1")),
            ("BF_LIVE_REBALANCE_INTERVAL_SECS", Some("45")),
            ("BF_LIVE_REBALANCE_MAX_SHIFT", Some("8")),
            ("BF_LIVE_REBALANCE_MAX_TOTAL_MOVED", Some("48")),
            ("BF_LIVE_REBALANCE_MIN_MISSES", Some("256")),
        ];
        with_live_rebalance_env(&custom, || {
            let cfg = LiveRebalanceConfig::from_env();
            assert!(cfg.enabled);
            assert_eq!(cfg.interval, Duration::from_secs(45));
            assert_eq!(cfg.max_shift, 8);
            assert_eq!(cfg.max_total_moved, 48);
            assert_eq!(cfg.min_misses, 256);
        });
    }

    #[test]
    fn live_rebalance_controller_invariants_donor_first_caps_and_domain_shift() {
        let t0 = Instant::now();
        let cfg = LiveRebalanceConfig::default();
        let mut ctrl = LiveRebalanceController::new_at(cfg, t0);
        let mut caps = vec![320usize; 40];
        let total_slots: usize = caps.iter().sum();

        // 1) Interval gating: before 60s returns None even with huge misses.
        let mut misses = vec![0u64; 40];
        for i in 20..30 {
            misses[i] = 500;
        }
        assert!(
            ctrl.plan_rebalance_at(t0 + Duration::from_secs(59), &caps, &misses, 384, 192)
                .is_none()
        );

        // 2) Min-misses gating: after 60s with fewer than 128 misses returns None.
        let mut small_misses = vec![0u64; 40];
        small_misses[25] = 127;
        assert!(
            ctrl.plan_rebalance_at(t0 + Duration::from_secs(60), &caps, &small_misses, 384, 192)
                .is_none()
        );

        // 3) 10 hot layers (layers 20..30) trigger rebalancing capped at max_total_moved=96
        //    and max_shift=16 per layer, with strict zero-net-RAM and donor-first split.
        let t1 = t0 + Duration::from_secs(60);
        let plan = ctrl
            .plan_rebalance_at(t1, &caps, &misses, 384, 192)
            .expect("rebalance plan expected");
        assert_eq!(plan.total_moved, 96);
        assert_eq!(plan.window_misses, 5_000);
        assert_eq!(plan.next_capacities.iter().sum::<usize>(), total_slots);

        let mut donor_delta = 0usize;
        let mut donor_layers = HashSet::new();
        for &(layer, new_cap) in &plan.donors {
            assert!(new_cap < caps[layer], "donor {layer} must shrink");
            let delta = caps[layer] - new_cap;
            assert!(delta <= cfg.max_shift, "donor {layer} exceeded max_shift");
            assert!(new_cap >= 192);
            donor_delta += delta;
            assert!(donor_layers.insert(layer));
        }
        let mut recipient_delta = 0usize;
        for &(layer, new_cap) in &plan.recipients {
            assert!(new_cap > caps[layer], "recipient {layer} must grow");
            let delta = new_cap - caps[layer];
            assert!(delta <= cfg.max_shift, "recipient {layer} exceeded max_shift");
            assert!(new_cap <= 384);
            assert!(
                !donor_layers.contains(&layer),
                "donor and recipient sets must be disjoint"
            );
            recipient_delta += delta;
        }
        assert_eq!(donor_delta, recipient_delta);
        assert_eq!(donor_delta, plan.total_moved);
        assert_eq!(ctrl.last_rebalance(), t1);

        // Apply plan donor-first and verify running capacity never exceeds total_slots!
        let mut live_caps = caps.clone();
        for &(layer, new_cap) in &plan.donors {
            live_caps[layer] = new_cap;
            assert!(
                live_caps.iter().sum::<usize>() <= total_slots,
                "donor-first execution must never exceed total RAM budget"
            );
        }
        for &(layer, new_cap) in &plan.recipients {
            live_caps[layer] = new_cap;
            assert!(
                live_caps.iter().sum::<usize>() <= total_slots,
                "recipient growth must stay within freed donor budget"
            );
        }
        assert_eq!(live_caps, plan.next_capacities);
        caps = live_caps;

        // 4) Domain shift in window 2: layers 20..30 now have ZERO new misses,
        //    while layer 35 spikes by +400 misses. Window delta tracking must
        //    allow formerly hot layers (now quiet) to donate to layer 35.
        misses[35] += 400;
        let t2 = t1 + Duration::from_secs(60);
        let plan2 = ctrl
            .plan_rebalance_at(t2, &caps, &misses, 384, 192)
            .expect("second cycle rebalance expected");
        assert_eq!(plan2.window_misses, 400);
        assert_eq!(plan2.next_capacities.iter().sum::<usize>(), total_slots);
        assert_eq!(plan2.recipients, vec![(35, caps[35] + 16)]);
        assert_eq!(plan2.total_moved, 16);

        // 5) 100% resident (2x M5U case): always a no-op even when interval & misses pass.
        let full_caps = vec![384usize; 40];
        let mut full_ctrl = LiveRebalanceController::new_at(cfg, t0);
        assert!(
            full_ctrl
                .plan_rebalance_at(t0 + Duration::from_secs(120), &full_caps, &misses, 384, 192)
                .is_none()
        );

        // 6) Kill-switch (`enabled = false`): always a no-op.
        let disabled_cfg = LiveRebalanceConfig {
            enabled: false,
            ..cfg
        };
        let mut disabled_ctrl = LiveRebalanceController::new_at(disabled_cfg, t0);
        assert!(
            disabled_ctrl
                .plan_rebalance_at(t0 + Duration::from_secs(120), &caps, &misses, 384, 192)
                .is_none()
        );

        // 7) Uniform misses across all layers: no slots should move, returns None
        //    without advancing last_rebalance.
        let uniform_misses = vec![100u64; 40];
        let mut uniform_ctrl = LiveRebalanceController::new_at(cfg, t0);
        assert!(
            uniform_ctrl
                .plan_rebalance_at(
                    t0 + Duration::from_secs(120),
                    &vec![320usize; 40],
                    &uniform_misses,
                    384,
                    192,
                )
                .is_none()
        );
        assert_eq!(uniform_ctrl.last_rebalance(), t0);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn layer_expert_pool_resize_capacity_shrink_and_grow_roundtrip_with_safetensors() {
        use std::io::Write;

        for use_packed_scales in [true, false] {
            let tag = if use_packed_scales {
                "resize_packed"
            } else {
                "resize_raw"
            };
            let path = temp_profile_path(tag);
            let dir = path.parent().unwrap().to_path_buf();
            let num_experts = 8usize;
            let dim = 256usize;
            let inter_dim = 256usize;
            let layout = ExpertLayout::new(num_experts, dim, inter_dim, use_packed_scales).unwrap();
            let names = ExpertTensorNames::for_layer(0);

            let w1_w_len = layout.w1_weight_bytes();
            let w3_w_len = layout.w3_weight_bytes();
            let w2_w_len = layout.w2_weight_bytes();
            let w1_rows = inter_dim;
            let w1_cols = dim / 32;
            let w2_rows = dim;
            let w2_cols = inter_dim / 32;
            let w1_s_len = layout.w1_scale_bytes();
            let w3_s_len = layout.w3_scale_bytes();
            let w2_s_len = layout.w2_scale_bytes();

            let make_weight = |seed: usize, len: usize| -> Vec<u8> {
                (0..len)
                    .map(|i| ((seed.wrapping_mul(97) + i.wrapping_mul(13) + 5) & 0xFF) as u8)
                    .collect()
            };
            let make_scale_raw = |seed: usize, rows: usize, cols: usize| -> Vec<u8> {
                let mut raw = vec![0u8; rows * cols];
                for row in 0..rows {
                    let base = 40u8 + ((seed + row) % 40) as u8;
                    for col in 0..cols {
                        raw[row * cols + col] = base + ((seed + row + col) % 8) as u8;
                    }
                }
                raw
            };

            let mut w1_w_all = Vec::with_capacity(num_experts);
            let mut w3_w_all = Vec::with_capacity(num_experts);
            let mut w2_w_all = Vec::with_capacity(num_experts);
            let mut w1_s_raw_all = Vec::with_capacity(num_experts);
            let mut w3_s_raw_all = Vec::with_capacity(num_experts);
            let mut w2_s_raw_all = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                w1_w_all.push(make_weight(e * 6 + 1, w1_w_len));
                w3_w_all.push(make_weight(e * 6 + 2, w3_w_len));
                w2_w_all.push(make_weight(e * 6 + 3, w2_w_len));
                w1_s_raw_all.push(make_scale_raw(e * 6 + 4, w1_rows, w1_cols));
                w3_s_raw_all.push(make_scale_raw(e * 6 + 5, w1_rows, w1_cols));
                w2_s_raw_all.push(make_scale_raw(e * 6 + 6, w2_rows, w2_cols));
            }

            // Write a real safetensors shard so SafetensorsStore computes exact file byte ranges.
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            let mut add_tensor =
                |name: &str, dtype: &str, shape: Vec<usize>, per_expert: &[Vec<u8>]| {
                    let start = data.len();
                    for bytes in per_expert {
                        data.extend_from_slice(bytes);
                    }
                    let end = data.len();
                    header.insert(
                        name.to_string(),
                        serde_json::json!({
                            "dtype": dtype,
                            "shape": shape,
                            "data_offsets": [start, end],
                        }),
                    );
                };
            add_tensor(
                &names.w1_weight,
                "U32",
                vec![num_experts, inter_dim, dim / 8],
                &w1_w_all,
            );
            add_tensor(
                &names.w3_weight,
                "U32",
                vec![num_experts, inter_dim, dim / 8],
                &w3_w_all,
            );
            add_tensor(
                &names.w2_weight,
                "U32",
                vec![num_experts, dim, inter_dim / 8],
                &w2_w_all,
            );
            add_tensor(
                &names.w1_scale,
                "U8",
                vec![num_experts, inter_dim, dim / 32],
                &w1_s_raw_all,
            );
            add_tensor(
                &names.w3_scale,
                "U8",
                vec![num_experts, inter_dim, dim / 32],
                &w3_s_raw_all,
            );
            add_tensor(
                &names.w2_scale,
                "U8",
                vec![num_experts, dim, inter_dim / 32],
                &w2_s_raw_all,
            );

            let mut header_bytes =
                serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
            while header_bytes.len() % 8 != 0 {
                header_bytes.push(b' ');
            }
            let shard_path = dir.join("model.safetensors");
            let mut shard = File::create(&shard_path).unwrap();
            shard
                .write_all(&(header_bytes.len() as u64).to_le_bytes())
                .unwrap();
            shard.write_all(&header_bytes).unwrap();
            shard.write_all(&data).unwrap();
            shard.flush().unwrap();

            let store = SafetensorsStore::open_dir(&dir).unwrap();
            let mut ranges = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                ranges.push(ExpertFileRanges {
                    w1_weight: store.slice_file_range(&names.w1_weight, e).unwrap(),
                    w1_scale: store.slice_file_range(&names.w1_scale, e).unwrap(),
                    w3_weight: store.slice_file_range(&names.w3_weight, e).unwrap(),
                    w3_scale: store.slice_file_range(&names.w3_scale, e).unwrap(),
                    w2_weight: store.slice_file_range(&names.w2_weight, e).unwrap(),
                    w2_scale: store.slice_file_range(&names.w2_scale, e).unwrap(),
                });
            }

            let expected_s = |raw: &[u8], rows: usize, cols: usize| -> Vec<u8> {
                if use_packed_scales {
                    bf_weights::pack_e8m0_rows(raw, rows, cols).unwrap()
                } else {
                    raw.to_vec()
                }
            };
            let check_expert_bytes = |pool: &LayerExpertPool, expert: usize| {
                let slot = pool
                    .slot_for(expert as u16)
                    .unwrap_or_else(|| panic!("expert {expert} should be resident"))
                    as usize;
                assert_eq!(
                    &pool.w1_w().as_bytes()[slot * w1_w_len..(slot + 1) * w1_w_len],
                    w1_w_all[expert].as_slice()
                );
                assert_eq!(
                    &pool.w3_w().as_bytes()[slot * w3_w_len..(slot + 1) * w3_w_len],
                    w3_w_all[expert].as_slice()
                );
                assert_eq!(
                    &pool.w2_w().as_bytes()[slot * w2_w_len..(slot + 1) * w2_w_len],
                    w2_w_all[expert].as_slice()
                );
                assert_eq!(
                    &pool.w1_s().as_bytes()[slot * w1_s_len..(slot + 1) * w1_s_len],
                    expected_s(&w1_s_raw_all[expert], w1_rows, w1_cols).as_slice()
                );
                assert_eq!(
                    &pool.w3_s().as_bytes()[slot * w3_s_len..(slot + 1) * w3_s_len],
                    expected_s(&w3_s_raw_all[expert], w1_rows, w1_cols).as_slice()
                );
                assert_eq!(
                    &pool.w2_s().as_bytes()[slot * w2_s_len..(slot + 1) * w2_s_len],
                    expected_s(&w2_s_raw_all[expert], w2_rows, w2_cols).as_slice()
                );
            };

            // Warm initial 4 resident slots with experts [0, 1, 2, 3].
            let mut pool = host_pool_for_test(layout, SlotTable::new(num_experts, 4), ranges);
            let plan = pool.resolve_or_plan(&[0, 1, 2, 3]);
            pool.load_misses_nocache(&plan.misses).unwrap();
            for e in 0..4 {
                check_expert_bytes(&pool, e);
            }
            // Heat experts 1 and 3 so 0 and 2 are evicted on shrink.
            for _ in 0..6 {
                pool.touch_resident(&[1, 3]);
            }

            // No-op resize.
            let noop = pool
                .resize_capacity_with_alloc(4, |len| Ok(host_buffer(len)))
                .unwrap();
            assert_eq!(
                noop,
                ResizePoolOutcome {
                    old_capacity: 4,
                    new_capacity: 4,
                    kept: 4,
                    evicted: 0,
                    promoted: 0,
                }
            );

            // Shrink 4 -> 2: experts 0 and 2 evicted, experts 1 and 3 compacted to slots 0 and 1
            // with bit-exact weights and scales preserved.
            let shrink = pool
                .resize_capacity_with_alloc(2, |len| Ok(host_buffer(len)))
                .unwrap();
            assert_eq!(
                shrink,
                ResizePoolOutcome {
                    old_capacity: 4,
                    new_capacity: 2,
                    kept: 2,
                    evicted: 2,
                    promoted: 0,
                }
            );
            assert_eq!(pool.w1_w().len(), 2 * w1_w_len);
            assert_eq!(pool.w1_s().len(), 2 * w1_s_len);
            assert_eq!(pool.w3_w().len(), 2 * w3_w_len);
            assert_eq!(pool.w3_s().len(), 2 * w3_s_len);
            assert_eq!(pool.w2_w().len(), 2 * w2_w_len);
            assert_eq!(pool.w2_s().len(), 2 * w2_s_len);
            assert_eq!(pool.slot_for(0), None);
            assert_eq!(pool.slot_for(2), None);
            assert_eq!(pool.slot_for(1), Some(0));
            assert_eq!(pool.slot_for(3), Some(1));
            check_expert_bytes(&pool, 1);
            check_expert_bytes(&pool, 3);

            // Feed cold/probation evidence so experts 5 (4 cold uses) and 7 (probation miss + 2 cold uses)
            // rank highest for promotion on grow.
            pool.table_mut().record_cold_uses(&[5, 5, 5, 5, 7, 7, 4]);
            pool.table_mut().record_probation_miss(7);

            // Grow 2 -> 4: experts 1 and 3 stay in slots 0 and 1 (zero reindexing),
            // and experts 5 and 7 are promoted from SSD into slots 2 and 3 bit-exact!
            let grow = pool
                .resize_capacity_with_alloc(4, |len| Ok(host_buffer(len)))
                .unwrap();
            assert_eq!(
                grow,
                ResizePoolOutcome {
                    old_capacity: 2,
                    new_capacity: 4,
                    kept: 2,
                    evicted: 0,
                    promoted: 2,
                }
            );
            assert_eq!(pool.w1_w().len(), 4 * w1_w_len);
            assert_eq!(pool.w1_s().len(), 4 * w1_s_len);
            assert_eq!(pool.slot_for(1), Some(0));
            assert_eq!(pool.slot_for(3), Some(1));
            assert_eq!(pool.slot_for(5), Some(2));
            assert_eq!(pool.slot_for(7), Some(3));
            for e in [1, 3, 5, 7] {
                check_expert_bytes(&pool, e);
            }

            // Failed allocation or I/O during grow leaves the pool and slot table intact.
            pool.table_mut().record_cold_uses(&[6, 6, 6]);
            let alloc_err = pool
                .resize_capacity_with_alloc(6, |_| {
                    Err(OffloadError::Metal(bf_metal::MetalError::BufferAllocationFailed(
                        "simulated OOM".to_string(),
                    )))
                })
                .unwrap_err();
            assert!(matches!(alloc_err, OffloadError::Metal(_)));
            assert_eq!(pool.table().max_capacity(), 4);
            assert_eq!(pool.slot_for(6), None);
            for e in [1, 3, 5, 7] {
                check_expert_bytes(&pool, e);
            }

            // Failed SSD promotion I/O (removed shard + cleared cached file handles)
            // rolls back the slot table and keeps existing buffers untouched.
            pool.scale_files.clear();
            pool.decode_files.clear();
            let _ = fs::remove_file(&shard_path);
            let io_err = pool
                .resize_capacity_with_alloc(6, |len| Ok(host_buffer(len)))
                .unwrap_err();
            assert!(matches!(io_err, OffloadError::Io { .. }));
            assert_eq!(pool.table().max_capacity(), 4);
            assert_eq!(pool.slot_for(6), None);
            for e in [1, 3, 5, 7] {
                check_expert_bytes(&pool, e);
            }

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn compute_lend_shrink_capacities_rounding_waterfill_and_floors() {
        assert_eq!(DEFAULT_LEND_MIN_SLOTS_PER_LAYER, 32);

        // Empty, zero bytes, and zero bytes_per_expert are no-ops.
        assert_eq!(compute_lend_shrink_capacities(&[], 10_000, 1000, 32), Vec::<usize>::new());
        assert_eq!(compute_lend_shrink_capacities(&[315, 315], 0, 1000, 32), vec![315, 315]);
        assert_eq!(compute_lend_shrink_capacities(&[315, 315], 10_000, 0, 32), vec![315, 315]);

        // Exact ceil(bytes_to_free / bytes_per_expert) rounding.
        assert_eq!(compute_lend_shrink_capacities(&[100, 100], 1, 1000, 0), vec![99, 100]);
        assert_eq!(compute_lend_shrink_capacities(&[100, 100], 1000, 1000, 0), vec![99, 100]);
        assert_eq!(compute_lend_shrink_capacities(&[100, 100], 1001, 1000, 0), vec![99, 99]);
        assert_eq!(compute_lend_shrink_capacities(&[100, 100], 2000, 1000, 0), vec![99, 99]);
        assert_eq!(compute_lend_shrink_capacities(&[100, 100], 2001, 1000, 0), vec![98, 99]);

        // Uniform layers stay balanced within 1 slot.
        let uniform = compute_lend_shrink_capacities(&[315, 315, 315, 315], 10 * 100, 100, 32);
        assert_eq!(uniform, vec![312, 312, 313, 313]);
        assert_eq!(uniform.iter().sum::<usize>(), 4 * 315 - 10);

        // Uneven layers trim highest capacities downward first (water-filling).
        let uneven = compute_lend_shrink_capacities(&[350, 340, 330, 300], 25 * 100, 100, 32);
        assert_eq!(uneven, vec![332, 333, 330, 300]);
        assert_eq!(uneven.iter().sum::<usize>(), 350 + 340 + 330 + 300 - 25);

        // Layers already below floor stay unchanged; other layers clamp at floor.
        let floored = compute_lend_shrink_capacities(&[40, 35, 20, 32], 100 * 100, 100, 32);
        assert_eq!(floored, vec![32, 32, 20, 32]);

        // Over-budget and huge byte requests clamp cleanly without overflow.
        let clamped_max = compute_lend_shrink_capacities(
            &[350, 340, 20, 300],
            u64::MAX,
            1,
            DEFAULT_LEND_MIN_SLOTS_PER_LAYER,
        );
        assert_eq!(clamped_max, vec![32, 32, 20, 32]);

        // Zero floor allows trimming all the way to 0.
        assert_eq!(
            compute_lend_shrink_capacities(&[10, 10], 50_000, 1000, 0),
            vec![0, 0]
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn layer_expert_pool_resize_with_hook_is_matrix_by_matrix_and_bit_exact() {
        use std::io::Write;

        let path = temp_profile_path("resize_hook_incremental");
        let dir = path.parent().unwrap().to_path_buf();
        let num_experts = 8usize;
        // Asymmetric dim/inter_dim so w1_s_len (1792) != w2_s_len (2048).
        let dim = 512usize;
        let inter_dim = 256usize;
        let use_packed_scales = true;
        let layout = ExpertLayout::new(num_experts, dim, inter_dim, use_packed_scales).unwrap();
        let names = ExpertTensorNames::for_layer(0);

        let mat_slot_lens = [
            layout.w1_weight_bytes(),
            layout.w1_scale_bytes(),
            layout.w3_weight_bytes(),
            layout.w3_scale_bytes(),
            layout.w2_weight_bytes(),
            layout.w2_scale_bytes(),
        ];
        assert_ne!(mat_slot_lens[1], mat_slot_lens[5]);

        let make_weight = |seed: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((seed.wrapping_mul(73) + i.wrapping_mul(19) + 11) & 0xFF) as u8)
                .collect()
        };
        let make_scale_raw = |seed: usize, rows: usize, cols: usize| -> Vec<u8> {
            let mut raw = vec![0u8; rows * cols];
            for row in 0..rows {
                let base = 40u8 + ((seed + row) % 40) as u8;
                for col in 0..cols {
                    raw[row * cols + col] = base + ((seed + row + col) % 8) as u8;
                }
            }
            raw
        };

        let w1_rows = inter_dim;
        let w1_cols = dim / 32;
        let w2_rows = dim;
        let w2_cols = inter_dim / 32;
        let mut w1_w_all = Vec::with_capacity(num_experts);
        let mut w3_w_all = Vec::with_capacity(num_experts);
        let mut w2_w_all = Vec::with_capacity(num_experts);
        let mut w1_s_raw_all = Vec::with_capacity(num_experts);
        let mut w3_s_raw_all = Vec::with_capacity(num_experts);
        let mut w2_s_raw_all = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            w1_w_all.push(make_weight(e * 6 + 1, mat_slot_lens[0]));
            w3_w_all.push(make_weight(e * 6 + 2, mat_slot_lens[2]));
            w2_w_all.push(make_weight(e * 6 + 3, mat_slot_lens[4]));
            w1_s_raw_all.push(make_scale_raw(e * 6 + 4, w1_rows, w1_cols));
            w3_s_raw_all.push(make_scale_raw(e * 6 + 5, w1_rows, w1_cols));
            w2_s_raw_all.push(make_scale_raw(e * 6 + 6, w2_rows, w2_cols));
        }

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add_tensor =
            |name: &str, dtype: &str, shape: Vec<usize>, per_expert: &[Vec<u8>]| {
                let start = data.len();
                for bytes in per_expert {
                    data.extend_from_slice(bytes);
                }
                let end = data.len();
                header.insert(
                    name.to_string(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            };
        add_tensor(&names.w1_weight, "U32", vec![num_experts, inter_dim, dim / 8], &w1_w_all);
        add_tensor(&names.w3_weight, "U32", vec![num_experts, inter_dim, dim / 8], &w3_w_all);
        add_tensor(&names.w2_weight, "U32", vec![num_experts, dim, inter_dim / 8], &w2_w_all);
        add_tensor(&names.w1_scale, "U8", vec![num_experts, inter_dim, dim / 32], &w1_s_raw_all);
        add_tensor(&names.w3_scale, "U8", vec![num_experts, inter_dim, dim / 32], &w3_s_raw_all);
        add_tensor(&names.w2_scale, "U8", vec![num_experts, dim, inter_dim / 32], &w2_s_raw_all);

        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let shard_path = dir.join("model.safetensors");
        let mut shard = File::create(&shard_path).unwrap();
        shard.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        shard.write_all(&header_bytes).unwrap();
        shard.write_all(&data).unwrap();
        shard.flush().unwrap();

        let store = SafetensorsStore::open_dir(&dir).unwrap();
        let ranges: Vec<ExpertFileRanges> = (0..num_experts)
            .map(|e| ExpertFileRanges {
                w1_weight: store.slice_file_range(&names.w1_weight, e).unwrap(),
                w1_scale: store.slice_file_range(&names.w1_scale, e).unwrap(),
                w3_weight: store.slice_file_range(&names.w3_weight, e).unwrap(),
                w3_scale: store.slice_file_range(&names.w3_scale, e).unwrap(),
                w2_weight: store.slice_file_range(&names.w2_weight, e).unwrap(),
                w2_scale: store.slice_file_range(&names.w2_scale, e).unwrap(),
            })
            .collect();

        let packed_s = |raw: &[u8], rows: usize, cols: usize| -> Vec<u8> {
            bf_weights::pack_e8m0_rows(raw, rows, cols).unwrap()
        };
        let check_expert_bytes = |pool: &LayerExpertPool, expert: usize| {
            let slot = pool.slot_for(expert as u16).expect("expert must be resident") as usize;
            let [w1w, w1s, w3w, w3s, w2w, w2s] = mat_slot_lens;
            assert_eq!(&pool.w1_w().as_bytes()[slot * w1w..(slot + 1) * w1w], w1_w_all[expert].as_slice());
            assert_eq!(&pool.w3_w().as_bytes()[slot * w3w..(slot + 1) * w3w], w3_w_all[expert].as_slice());
            assert_eq!(&pool.w2_w().as_bytes()[slot * w2w..(slot + 1) * w2w], w2_w_all[expert].as_slice());
            assert_eq!(
                &pool.w1_s().as_bytes()[slot * w1s..(slot + 1) * w1s],
                packed_s(&w1_s_raw_all[expert], w1_rows, w1_cols).as_slice()
            );
            assert_eq!(
                &pool.w3_s().as_bytes()[slot * w3s..(slot + 1) * w3s],
                packed_s(&w3_s_raw_all[expert], w1_rows, w1_cols).as_slice()
            );
            assert_eq!(
                &pool.w2_s().as_bytes()[slot * w2s..(slot + 1) * w2s],
                packed_s(&w2_s_raw_all[expert], w2_rows, w2_cols).as_slice()
            );
        };
        let buffer_ptrs = |pool: &LayerExpertPool| -> [usize; 6] {
            [
                pool.w1_w().as_bytes().as_ptr() as usize,
                pool.w1_s().as_bytes().as_ptr() as usize,
                pool.w3_w().as_bytes().as_ptr() as usize,
                pool.w3_s().as_bytes().as_ptr() as usize,
                pool.w2_w().as_bytes().as_ptr() as usize,
                pool.w2_s().as_bytes().as_ptr() as usize,
            ]
        };

        let mut pool = host_pool_for_test(layout, SlotTable::new(num_experts, 4), ranges);
        let warm_plan = pool.resolve_or_plan(&[0, 1, 2, 3]);
        pool.load_misses_nocache(&warm_plan.misses).unwrap();
        for _ in 0..6 {
            pool.touch_resident(&[1, 3]);
        }

        // Helper verifying strictly alternating alloc/replace ordering and
        // peak simultaneous bytes <= max(old_total, new_total) + 1 matrix
        // (at the smaller capacity), >3x lower transient spike than allocating
        // all 6 matrices up front.
        let run_checked_resize = |pool: &mut LayerExpertPool,
                                  new_cap: usize,
                                  old_cap: usize|
         -> (ResizePoolOutcome, usize, usize) {
            let old_ptrs = buffer_ptrs(pool);
            let old_total: usize = mat_slot_lens.iter().map(|&l| l * old_cap).sum();
            let new_total: usize = mat_slot_lens.iter().map(|&l| l * new_cap).sum();
            let max_single_matrix = mat_slot_lens
                .iter()
                .map(|&l| l * old_cap.min(new_cap))
                .max()
                .unwrap();
            let peak_bound = old_total.max(new_total) + max_single_matrix;

            let events: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
            let mut replacements: Vec<(usize, usize, usize)> = Vec::new();
            let mut live_bytes = old_total;
            let pending_drop = std::cell::Cell::new(0usize);
            let mut peak_bytes = live_bytes;

            let outcome = pool
                .resize_capacity_with_alloc_and_hook(
                    new_cap,
                    |len| {
                        // Previous matrix's old buffer has already been dropped
                        // before this allocation runs.
                        live_bytes -= pending_drop.replace(0);
                        live_bytes += len;
                        peak_bytes = peak_bytes.max(live_bytes);
                        events.borrow_mut().push("alloc");
                        Ok(host_buffer(len))
                    },
                    |old_buf, new_buf| {
                        events.borrow_mut().push("replace");
                        replacements.push((
                            old_buf.as_bytes().as_ptr() as usize,
                            old_buf.len(),
                            new_buf.len(),
                        ));
                        pending_drop.set(old_buf.len());
                    },
                )
                .unwrap();
            live_bytes -= pending_drop.get();
            assert_eq!(live_bytes, new_total);
            assert_eq!(
                events.into_inner(),
                vec![
                    "alloc", "replace", "alloc", "replace", "alloc", "replace",
                    "alloc", "replace", "alloc", "replace", "alloc", "replace",
                ]
            );
            assert_eq!(replacements.len(), 6);
            for (i, &(old_ptr, old_len, new_len)) in replacements.iter().enumerate() {
                assert_eq!(old_ptr, old_ptrs[i], "matrix {i} replaced out of order");
                assert_eq!(old_len, old_cap * mat_slot_lens[i]);
                assert_eq!(new_len, new_cap * mat_slot_lens[i]);
            }
            assert!(
                peak_bytes <= peak_bound,
                "peak {peak_bytes} exceeded max(old_total, new_total) + max_matrix ({peak_bound})"
            );
            assert!(peak_bytes < old_total + new_total);
            (outcome, peak_bytes, peak_bound)
        };

        // 1. Shrink 4 -> 2: kept experts [1, 3] remain bit-exact.
        let (shrink, shrink_peak, shrink_bound) = run_checked_resize(&mut pool, 2, 4);
        assert_eq!(
            shrink,
            ResizePoolOutcome {
                old_capacity: 4,
                new_capacity: 2,
                kept: 2,
                evicted: 2,
                promoted: 0,
            }
        );
        assert_eq!(shrink_peak, shrink_bound);
        check_expert_bytes(&pool, 1);
        check_expert_bytes(&pool, 3);

        // 2. Restore (grow) 2 -> 4: experts [0, 2] promoted back bit-exact alongside [1, 3].
        pool.table_mut().record_cold_uses(&[0, 0, 0, 2, 2]);
        let (grow, grow_peak, grow_bound) = run_checked_resize(&mut pool, 4, 2);
        assert_eq!(
            grow,
            ResizePoolOutcome {
                old_capacity: 2,
                new_capacity: 4,
                kept: 2,
                evicted: 0,
                promoted: 2,
            }
        );
        assert!(grow_peak <= grow_bound);
        for e in [0, 1, 2, 3] {
            check_expert_bytes(&pool, e);
        }

        // 3. Mid-way grow failure (matrix index 3 / w3_s) rolls back slot table
        // while keeping all previously resident experts intact.
        pool.table_mut().record_cold_uses(&[6, 6, 6]);
        let mut alloc_calls = 0usize;
        let mut hook_calls = 0usize;
        let err = pool
            .resize_capacity_with_alloc_and_hook(
                6,
                |len| {
                    alloc_calls += 1;
                    if alloc_calls == 4 {
                        return Err(OffloadError::Metal(
                            bf_metal::MetalError::BufferAllocationFailed(
                                "simulated mid-resize OOM".to_string(),
                            ),
                        ));
                    }
                    Ok(host_buffer(len))
                },
                |_, _| {
                    hook_calls += 1;
                },
            )
            .unwrap_err();
        assert!(matches!(err, OffloadError::Metal(_)));
        assert_eq!(alloc_calls, 4);
        assert_eq!(hook_calls, 3);
        assert_eq!(pool.table().max_capacity(), 4);
        assert_eq!(pool.slot_for(6), None);
        for e in [0, 1, 2, 3] {
            check_expert_bytes(&pool, e);
        }

        // 4. Missing shard failure pre-validates before any allocation or swap.
        pool.scale_files.clear();
        pool.decode_files.clear();
        let _ = fs::remove_file(&shard_path);
        let mut prefail_allocs = 0usize;
        let mut prefail_hooks = 0usize;
        let io_err = pool
            .resize_capacity_with_alloc_and_hook(
                6,
                |len| {
                    prefail_allocs += 1;
                    Ok(host_buffer(len))
                },
                |_, _| {
                    prefail_hooks += 1;
                },
            )
            .unwrap_err();
        assert!(matches!(io_err, OffloadError::Io { .. }));
        assert_eq!(prefail_allocs, 0);
        assert_eq!(prefail_hooks, 0);
        assert_eq!(pool.table().max_capacity(), 4);
        for e in [0, 1, 2, 3] {
            check_expert_bytes(&pool, e);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_lend_shrink_capacities_concentrated_touches_minimal_layers() {
        let layout = deepseek_layout(true);
        let bpe = layout.bytes_per_expert();
        let gib = 1024u64 * 1024 * 1024;
        let target_bytes = 26 * gib;
        let current = vec![315usize; 40];
        let floor = 48usize;

        let shrunk =
            compute_lend_shrink_capacities_concentrated(&current, target_bytes, bpe, floor);
        let touched = current
            .iter()
            .zip(shrunk.iter())
            .filter(|&(&before, &after)| after < before)
            .count();
        let untouched = current
            .iter()
            .zip(shrunk.iter())
            .filter(|&(&before, &after)| after == before)
            .count();
        assert_eq!(touched, 6);
        assert_eq!(untouched, 34);
        assert!(shrunk[..34].iter().all(|&c| c == 315));
        assert!(shrunk[34..].iter().all(|&c| c >= floor && c < 315));
        assert!(shrunk[35..].iter().all(|&c| c == floor));

        let freed_slots: usize = current
            .iter()
            .zip(shrunk.iter())
            .map(|(&before, &after)| before - after)
            .sum();
        let expected_slots = target_bytes.div_ceil(bpe as u64) as usize;
        assert_eq!(freed_slots, expected_slots);
        let freed_bytes = (freed_slots as u64) * (bpe as u64);
        assert!(freed_bytes >= target_bytes);
        assert!(freed_bytes < target_bytes + bpe as u64);
    }

    #[test]
    fn compute_restore_capacities_partial_and_full() {
        let layout = deepseek_layout(true);
        let bpe = layout.bytes_per_expert();
        let gib = 1024u64 * 1024 * 1024;
        let full = vec![315usize; 40];

        // Empty, zero bytes, and zero bytes_per_expert are no-ops.
        assert_eq!(
            compute_restore_capacities(&[], &[], 10_000, bpe),
            Vec::<usize>::new()
        );
        let shrunk =
            compute_lend_shrink_capacities_concentrated(&full, 26 * gib, bpe, 48);
        assert_eq!(compute_restore_capacities(&shrunk, &full, 0, bpe), shrunk);
        assert_eq!(
            compute_restore_capacities(&shrunk, &full, 10_000, 0),
            shrunk
        );

        // Full restore via u64::MAX returns full_caps verbatim.
        assert_eq!(
            compute_restore_capacities(&shrunk, &full, u64::MAX, bpe),
            full
        );

        // First guest exits and releases 13 GiB: lowest shrunk layers (34..)
        // grow upward first, leaving higher shrunk layers untouched until needed.
        let half1 = compute_restore_capacities(&shrunk, &full, 13 * gib, bpe);
        let expected_half_slots = (13 * gib).div_ceil(bpe as u64) as usize;
        let restored_half1: usize = half1
            .iter()
            .zip(shrunk.iter())
            .map(|(&after, &before)| after - before)
            .sum();
        assert_eq!(restored_half1, expected_half_slots);
        assert_eq!(&half1[..34], &full[..34]);
        assert_eq!(half1[34], 315);
        assert!(half1[37] < 315);
        assert_eq!(half1[38], 48);
        assert_eq!(half1[39], 48);
        assert!(half1.iter().zip(full.iter()).all(|(&c, &f)| c <= f));

        // Second guest exits and releases the remaining 13 GiB: all layers return
        // to full capacity without exceeding full_caps.
        let half2 = compute_restore_capacities(&half1, &full, 13 * gib, bpe);
        assert_eq!(half2, full);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn resize_capacity_lazy_grow_leaves_new_slots_empty_and_preserves_kept_bits() {
        use std::io::Write;

        let path = temp_profile_path("resize_lazy_grow");
        let dir = path.parent().unwrap().to_path_buf();
        let num_experts = 8usize;
        let dim = 512usize;
        let inter_dim = 256usize;
        let use_packed_scales = true;
        let layout = ExpertLayout::new(num_experts, dim, inter_dim, use_packed_scales).unwrap();
        let names = ExpertTensorNames::for_layer(0);

        let mat_slot_lens = [
            layout.w1_weight_bytes(),
            layout.w1_scale_bytes(),
            layout.w3_weight_bytes(),
            layout.w3_scale_bytes(),
            layout.w2_weight_bytes(),
            layout.w2_scale_bytes(),
        ];

        let make_weight = |seed: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((seed.wrapping_mul(61) + i.wrapping_mul(29) + 7) & 0xFF) as u8)
                .collect()
        };
        let make_scale_raw = |seed: usize, rows: usize, cols: usize| -> Vec<u8> {
            let mut raw = vec![0u8; rows * cols];
            for row in 0..rows {
                let base = 32u8 + ((seed + row) % 48) as u8;
                for col in 0..cols {
                    raw[row * cols + col] = base + ((seed + row + col) % 8) as u8;
                }
            }
            raw
        };

        let w1_rows = inter_dim;
        let w1_cols = dim / 32;
        let w2_rows = dim;
        let w2_cols = inter_dim / 32;
        let mut w1_w_all = Vec::with_capacity(num_experts);
        let mut w3_w_all = Vec::with_capacity(num_experts);
        let mut w2_w_all = Vec::with_capacity(num_experts);
        let mut w1_s_raw_all = Vec::with_capacity(num_experts);
        let mut w3_s_raw_all = Vec::with_capacity(num_experts);
        let mut w2_s_raw_all = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            w1_w_all.push(make_weight(e * 6 + 1, mat_slot_lens[0]));
            w3_w_all.push(make_weight(e * 6 + 2, mat_slot_lens[2]));
            w2_w_all.push(make_weight(e * 6 + 3, mat_slot_lens[4]));
            w1_s_raw_all.push(make_scale_raw(e * 6 + 4, w1_rows, w1_cols));
            w3_s_raw_all.push(make_scale_raw(e * 6 + 5, w1_rows, w1_cols));
            w2_s_raw_all.push(make_scale_raw(e * 6 + 6, w2_rows, w2_cols));
        }

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut add_tensor =
            |name: &str, dtype: &str, shape: Vec<usize>, per_expert: &[Vec<u8>]| {
                let start = data.len();
                for bytes in per_expert {
                    data.extend_from_slice(bytes);
                }
                let end = data.len();
                header.insert(
                    name.to_string(),
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            };
        add_tensor(&names.w1_weight, "U32", vec![num_experts, inter_dim, dim / 8], &w1_w_all);
        add_tensor(&names.w3_weight, "U32", vec![num_experts, inter_dim, dim / 8], &w3_w_all);
        add_tensor(&names.w2_weight, "U32", vec![num_experts, dim, inter_dim / 8], &w2_w_all);
        add_tensor(&names.w1_scale, "U8", vec![num_experts, inter_dim, dim / 32], &w1_s_raw_all);
        add_tensor(&names.w3_scale, "U8", vec![num_experts, inter_dim, dim / 32], &w3_s_raw_all);
        add_tensor(&names.w2_scale, "U8", vec![num_experts, dim, inter_dim / 32], &w2_s_raw_all);

        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let shard_path = dir.join("model.safetensors");
        let mut shard = File::create(&shard_path).unwrap();
        shard.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        shard.write_all(&header_bytes).unwrap();
        shard.write_all(&data).unwrap();
        shard.flush().unwrap();

        let store = SafetensorsStore::open_dir(&dir).unwrap();
        let ranges: Vec<ExpertFileRanges> = (0..num_experts)
            .map(|e| ExpertFileRanges {
                w1_weight: store.slice_file_range(&names.w1_weight, e).unwrap(),
                w1_scale: store.slice_file_range(&names.w1_scale, e).unwrap(),
                w3_weight: store.slice_file_range(&names.w3_weight, e).unwrap(),
                w3_scale: store.slice_file_range(&names.w3_scale, e).unwrap(),
                w2_weight: store.slice_file_range(&names.w2_weight, e).unwrap(),
                w2_scale: store.slice_file_range(&names.w2_scale, e).unwrap(),
            })
            .collect();

        let packed_s = |raw: &[u8], rows: usize, cols: usize| -> Vec<u8> {
            bf_weights::pack_e8m0_rows(raw, rows, cols).unwrap()
        };
        let check_expert_bytes = |pool: &LayerExpertPool, expert: usize| {
            let slot = pool.slot_for(expert as u16).expect("expert must be resident") as usize;
            let [w1w, w1s, w3w, w3s, w2w, w2s] = mat_slot_lens;
            assert_eq!(&pool.w1_w().as_bytes()[slot * w1w..(slot + 1) * w1w], w1_w_all[expert].as_slice());
            assert_eq!(&pool.w3_w().as_bytes()[slot * w3w..(slot + 1) * w3w], w3_w_all[expert].as_slice());
            assert_eq!(&pool.w2_w().as_bytes()[slot * w2w..(slot + 1) * w2w], w2_w_all[expert].as_slice());
            assert_eq!(
                &pool.w1_s().as_bytes()[slot * w1s..(slot + 1) * w1s],
                packed_s(&w1_s_raw_all[expert], w1_rows, w1_cols).as_slice()
            );
            assert_eq!(
                &pool.w3_s().as_bytes()[slot * w3s..(slot + 1) * w3s],
                packed_s(&w3_s_raw_all[expert], w1_rows, w1_cols).as_slice()
            );
            assert_eq!(
                &pool.w2_s().as_bytes()[slot * w2s..(slot + 1) * w2s],
                packed_s(&w2_s_raw_all[expert], w2_rows, w2_cols).as_slice()
            );
        };

        let mut pool = host_pool_for_test(layout, SlotTable::new(num_experts, 4), ranges);
        let warm_plan = pool.resolve_or_plan(&[0, 1, 2, 3]);
        pool.load_misses_nocache(&warm_plan.misses).unwrap();
        for _ in 0..6 {
            pool.touch_resident(&[1, 3]);
        }

        // 1. Lazy shrink 4 -> 2 batches on_remove and on_add once each across all 6 matrices.
        let shrink_events = std::cell::RefCell::new(Vec::<String>::new());
        let shrink = pool
            .resize_capacity_lazy_with_alloc_and_hooks_with_threshold(
                2,
                GROW_STAGING_MAX_BYTES,
                |len| Ok(host_buffer(len)),
                |old_bufs| shrink_events.borrow_mut().push(format!("remove:{}", old_bufs.len())),
                |new_bufs| shrink_events.borrow_mut().push(format!("add:{}", new_bufs.len())),
            )
            .unwrap();
        assert_eq!(
            shrink,
            ResizePoolOutcome {
                old_capacity: 4,
                new_capacity: 2,
                kept: 2,
                evicted: 2,
                promoted: 0,
            }
        );
        assert_eq!(shrink_events.into_inner(), vec!["remove:6", "add:6"]);
        assert_eq!(pool.slot_for(1), Some(0));
        assert_eq!(pool.slot_for(3), Some(1));
        check_expert_bytes(&pool, 1);
        check_expert_bytes(&pool, 3);

        // Record strong cold/probation demand to prove lazy grow does NOT promote them.
        pool.table_mut().record_cold_uses(&[5, 5, 5, 5, 7, 7, 4]);
        pool.table_mut().record_probation_miss(7);

        // 2. Small lazy grow 2 -> 6: removes/drops all 6 old buffers BEFORE allocating
        // any new_len buffer, promotes 0 experts, preserves kept bits, leaves slots 2..6 None.
        let grow_events = std::cell::RefCell::new(Vec::<String>::new());
        let grow = pool
            .resize_capacity_lazy_with_alloc_and_hooks_with_threshold(
                6,
                GROW_STAGING_MAX_BYTES,
                |len| {
                    let kind = if len == GROW_DUMMY_BUFFER_BYTES { "dummy" } else { "new" };
                    grow_events.borrow_mut().push(format!("alloc:{kind}"));
                    Ok(host_buffer(len))
                },
                |old_bufs| grow_events.borrow_mut().push(format!("remove:{}", old_bufs.len())),
                |new_bufs| grow_events.borrow_mut().push(format!("add:{}", new_bufs.len())),
            )
            .unwrap();
        assert_eq!(
            grow,
            ResizePoolOutcome {
                old_capacity: 2,
                new_capacity: 6,
                kept: 2,
                evicted: 0,
                promoted: 0,
            }
        );
        assert_eq!(
            grow_events.into_inner(),
            vec![
                "alloc:dummy", "alloc:dummy", "alloc:dummy",
                "alloc:dummy", "alloc:dummy", "alloc:dummy",
                "remove:6",
                "alloc:new", "alloc:new", "alloc:new",
                "alloc:new", "alloc:new", "alloc:new",
                "add:6",
            ]
        );
        assert_eq!(pool.slot_for(1), Some(0));
        assert_eq!(pool.slot_for(3), Some(1));
        for slot in 2..6 {
            assert_eq!(pool.table().expert_in_slot(slot), None);
        }
        assert_eq!(pool.slot_for(5), None);
        assert_eq!(pool.slot_for(7), None);
        assert_eq!(pool.slot_for(4), None);
        check_expert_bytes(&pool, 1);
        check_expert_bytes(&pool, 3);
        // Untouched tail pages remain zero.
        let [w1w, w1s, w3w, w3s, w2w, w2s] = mat_slot_lens;
        assert!(pool.w1_w().as_bytes()[2 * w1w..].iter().all(|&b| b == 0));
        assert!(pool.w1_s().as_bytes()[2 * w1s..].iter().all(|&b| b == 0));
        assert!(pool.w3_w().as_bytes()[2 * w3w..].iter().all(|&b| b == 0));
        assert!(pool.w3_s().as_bytes()[2 * w3s..].iter().all(|&b| b == 0));
        assert!(pool.w2_w().as_bytes()[2 * w2w..].iter().all(|&b| b == 0));
        assert!(pool.w2_s().as_bytes()[2 * w2s..].iter().all(|&b| b == 0));

        // 3. Subsequent resolve_or_plan cleanly fills the empty slots 2..6 with zero evictions.
        let refill = pool.resolve_or_plan(&[5, 7, 4, 6]);
        assert!(refill.hits.is_empty());
        assert_eq!(refill.misses.len(), 4);
        for (i, miss) in refill.misses.iter().enumerate() {
            assert_eq!(miss.target_slot, (2 + i) as u16);
            assert_eq!(miss.evicted_expert, None);
        }
        pool.load_misses_nocache(&refill.misses).unwrap();
        for e in [1, 3, 5, 7, 4, 6] {
            check_expert_bytes(&pool, e);
        }

        // 4. Failed small grow rolls back cleanly to previous buffers & slot table.
        let mut fail_new_count = 0usize;
        let rollback_adds = std::cell::Cell::new(0usize);
        let grow_err = pool
            .resize_capacity_lazy_with_alloc_and_hooks_with_threshold(
                8,
                GROW_STAGING_MAX_BYTES,
                |len| {
                    if len != GROW_DUMMY_BUFFER_BYTES {
                        fail_new_count += 1;
                        if fail_new_count == 3 {
                            return Err(OffloadError::Metal(
                                bf_metal::MetalError::BufferAllocationFailed(
                                    "simulated OOM".to_string(),
                                ),
                            ));
                        }
                    }
                    Ok(host_buffer(len))
                },
                |_| {},
                |new_bufs| {
                    assert_eq!(new_bufs.len(), 6);
                    rollback_adds.set(rollback_adds.get() + 1);
                },
            )
            .unwrap_err();
        assert!(matches!(grow_err, OffloadError::Metal(_)));
        assert_eq!(rollback_adds.get(), 1);
        assert_eq!(pool.table().max_capacity(), 6);
        for e in [1, 3, 5, 7, 4, 6] {
            check_expert_bytes(&pool, e);
        }

        // 5. Failed shrink rolls back with zero residency-set hook calls.
        let mut shrink_allocs = 0usize;
        let shrink_hook_calls = std::cell::Cell::new(0usize);
        let shrink_err = pool
            .resize_capacity_lazy_with_alloc_and_hooks_with_threshold(
                4,
                GROW_STAGING_MAX_BYTES,
                |len| {
                    shrink_allocs += 1;
                    if shrink_allocs == 4 {
                        return Err(OffloadError::Metal(
                            bf_metal::MetalError::BufferAllocationFailed(
                                "simulated shrink OOM".to_string(),
                            ),
                        ));
                    }
                    Ok(host_buffer(len))
                },
                |_| shrink_hook_calls.set(shrink_hook_calls.get() + 1),
                |_| shrink_hook_calls.set(shrink_hook_calls.get() + 1),
            )
            .unwrap_err();
        assert!(matches!(shrink_err, OffloadError::Metal(_)));
        assert_eq!(shrink_hook_calls.get(), 0);
        assert_eq!(pool.table().max_capacity(), 6);
        for e in [1, 3, 5, 7, 4, 6] {
            check_expert_bytes(&pool, e);
        }

        // 6. Large grow fallback (threshold = 0) proceeds matrix-by-matrix lazily.
        let large_removes = std::cell::Cell::new(0usize);
        let large_adds = std::cell::Cell::new(0usize);
        let large_grow = pool
            .resize_capacity_lazy_with_alloc_and_hooks_with_threshold(
                8,
                0,
                |len| Ok(host_buffer(len)),
                |old_bufs| {
                    assert_eq!(old_bufs.len(), 1);
                    large_removes.set(large_removes.get() + 1);
                },
                |new_bufs| {
                    assert_eq!(new_bufs.len(), 1);
                    large_adds.set(large_adds.get() + 1);
                },
            )
            .unwrap();
        assert_eq!(
            large_grow,
            ResizePoolOutcome {
                old_capacity: 6,
                new_capacity: 8,
                kept: 6,
                evicted: 0,
                promoted: 0,
            }
        );
        assert_eq!(large_removes.get(), 6);
        assert_eq!(large_adds.get(), 6);
        assert_eq!(pool.table().expert_in_slot(6), None);
        assert_eq!(pool.table().expert_in_slot(7), None);
        for e in [1, 3, 5, 7, 4, 6] {
            check_expert_bytes(&pool, e);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
