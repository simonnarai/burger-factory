//! `bf rdma-bench` — distributed RDMA/TCP collective probe, bit-exact integrity
//! verification, and latency/bandwidth microbenchmark.

use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bf_rdma::{ClusterConfig, CollectiveGroup, RdmaDeviceInfo};
use clap::Args;
use half::bf16;
use serde::Serialize;

use crate::worker::{TransportArg, parse_rdma_devices};

/// Default benchmark payload sizes in bytes:
/// - `10240`:    T=1 BF16 hidden state (`5120 * 2 B` = 10 KB)
/// - `20480`:    T=1 FP32 hidden state (`5120 * 4 B` = 20 KB)
/// - `122880`:   T=6 FP32 spec-verify hidden state (`6 * 5120 * 4 B` = 120 KB)
/// - `4194304`:  4 MiB prefill chunk
/// - `41943040`: 40 MiB prefill superchunk
pub(crate) const DEFAULT_BENCH_SIZES: &str = "10240,20480,122880,4194304,41943040";
const DEFAULT_BARRIER_ITERS: usize = 100;
const DEEPSEEK_V41_ALLREDUCES_PER_STEP: usize = 80;
const DEEPSEEK_V41_T1_FP32_BYTES: usize = 20_480;
const DEEPSEEK_V41_T6_FP32_BYTES: usize = 122_880;

/// CLI arguments for `bf rdma-bench`.
#[derive(Args, Debug, Clone)]
pub(crate) struct RdmaBenchArgs {
    /// Probe local RDMA availability, devices, and `rdma_ctl status` without
    /// connecting to any peer.
    #[arg(long)]
    pub(crate) probe_only: bool,
    /// Node rank within the cluster (`0..world_size`).
    #[arg(long, default_value_t = 0)]
    pub(crate) rank: usize,
    /// Total number of ranks participating in the benchmark.
    #[arg(long, default_value_t = 2)]
    pub(crate) world_size: usize,
    /// Coordinator TCP address (HOST:PORT); optional with `--probe-only`,
    /// required otherwise.
    #[arg(long)]
    pub(crate) coordinator_addr: Option<String>,
    /// Optional comma-separated RDMA devices (e.g. `rdma_en2,rdma_en3`).
    #[arg(long)]
    pub(crate) rdma_devices: Option<String>,
    /// Distributed collective transport (`auto`, `rdma`, or `tcp`).
    #[arg(long, value_enum, default_value_t = TransportArg::Auto)]
    pub(crate) transport: TransportArg,
    /// Comma-separated payload sizes in bytes (must be positive multiples of 4).
    #[arg(long, default_value = DEFAULT_BENCH_SIZES)]
    pub(crate) sizes: String,
    /// Number of timed iterations per collective and payload size.
    #[arg(long, default_value_t = 50)]
    pub(crate) iters: usize,
    /// Number of warmup iterations before timing each collective.
    #[arg(long, default_value_t = 10)]
    pub(crate) warmup: usize,
    /// Emit machine-readable JSON output on stdout.
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct LocalProbe {
    pub(crate) os: String,
    pub(crate) rdma_available: bool,
    pub(crate) rdma_ctl_status: Option<String>,
    pub(crate) devices: Vec<RdmaDeviceInfo>,
}

#[derive(Debug, Clone)]
pub(crate) struct BenchConfig {
    pub(crate) sizes: Vec<usize>,
    pub(crate) iters: usize,
    pub(crate) warmup: usize,
    pub(crate) barrier_iters: usize,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct LatencyStats {
    pub(crate) iters: usize,
    pub(crate) p50_us: f64,
    pub(crate) p99_us: f64,
    pub(crate) min_us: f64,
    pub(crate) max_us: f64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct CollectiveBenchRow {
    pub(crate) op: String,
    pub(crate) bytes: usize,
    pub(crate) p50_us: f64,
    pub(crate) p99_us: f64,
    pub(crate) algbw_gb_s: f64,
    pub(crate) busbw_gb_s: f64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct DeepSeekV41Projection {
    pub(crate) allreduces_per_step: usize,
    pub(crate) t1_bytes: usize,
    pub(crate) t1_p50_us: Option<f64>,
    pub(crate) t1_step_overhead_ms: Option<f64>,
    pub(crate) t6_bytes: usize,
    pub(crate) t6_p50_us: Option<f64>,
    pub(crate) t6_step_overhead_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct IntegritySummary {
    pub(crate) passed: bool,
    pub(crate) checked_ops: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct BenchReport {
    pub(crate) rank: usize,
    pub(crate) world_size: usize,
    pub(crate) backend: String,
    pub(crate) num_rails: usize,
    pub(crate) probe: LocalProbe,
    pub(crate) integrity: IntegritySummary,
    pub(crate) barrier: LatencyStats,
    pub(crate) results: Vec<CollectiveBenchRow>,
    pub(crate) deepseek_v41_projection: DeepSeekV41Projection,
}

/// Parse comma-separated payload byte sizes (positive multiples of 4 so FP32,
/// BF16, and raw byte collectives operate on exact byte counts).
pub(crate) fn parse_sizes(raw: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: usize = trimmed
            .parse()
            .with_context(|| format!("invalid byte size '{trimmed}' in --sizes"))?;
        if val == 0 {
            bail!("--sizes entries must be > 0 (got 0)");
        }
        if val % 4 != 0 {
            bail!(
                "--sizes entries must be multiples of 4 bytes for FP32/BF16 alignment (got {val})"
            );
        }
        out.push(val);
    }
    if out.is_empty() {
        bail!("--sizes must specify at least one byte size");
    }
    Ok(out)
}

/// Linearly interpolated percentile over `samples` (`p` in `0.0..=100.0`).
pub(crate) fn percentile(samples: &[f64], p: f64) -> f64 {
    if samples.is_empty() {
        return f64::NAN;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 100.0);
    let idx = (clamped / 100.0) * (n - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

/// Algorithm bandwidth (`GB/s`, SI `1e9` bytes/s): `bytes / secs / 1e9`.
pub(crate) fn algbw_gb_s(bytes: usize, secs: f64) -> f64 {
    if secs <= 0.0 || !secs.is_finite() {
        return 0.0;
    }
    (bytes as f64) / secs / 1e9
}

/// Effective AllReduce bus bandwidth (`GB/s`, SI `1e9` bytes/s), matching
/// standard NCCL/RCCL reporting: `2 * (world_size - 1) / world_size * bytes / secs / 1e9`.
pub(crate) fn all_reduce_busbw_gb_s(bytes: usize, world_size: usize, secs: f64) -> f64 {
    if world_size <= 1 || secs <= 0.0 || !secs.is_finite() {
        return 0.0;
    }
    let factor = 2.0 * (world_size - 1) as f64 / world_size as f64;
    algbw_gb_s(bytes, secs) * factor
}

/// Effective AllGather bus bandwidth (`GB/s`, SI `1e9` bytes/s) for a per-rank
/// send payload of `send_bytes` (total gathered output = `send_bytes * world_size`):
/// `((world_size - 1) * send_bytes) / secs / 1e9`.
/// Note: for `world_size == 2`, this equals `send_bytes / secs / 1e9`, identical
/// to `all_reduce_busbw_gb_s`.
pub(crate) fn all_gather_busbw_gb_s(send_bytes: usize, world_size: usize, secs: f64) -> f64 {
    if world_size <= 1 || secs <= 0.0 || !secs.is_finite() {
        return 0.0;
    }
    let total_bytes = send_bytes as f64 * world_size as f64;
    let factor = (world_size - 1) as f64 / world_size as f64;
    (total_bytes / secs / 1e9) * factor
}

fn query_rdma_ctl_status() -> Option<String> {
    let out = Command::new("rdma_ctl").arg("status").output().ok()?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let combined = match (stdout.is_empty(), stderr.is_empty()) {
        (false, true) => stdout,
        (true, false) => stderr,
        (false, false) => format!("{stdout} ({stderr})"),
        (true, true) => {
            if out.status.success() {
                "ok".to_string()
            } else {
                format!("exit {}", out.status.code().unwrap_or(-1))
            }
        }
    };
    Some(combined)
}

pub(crate) fn collect_local_probe() -> LocalProbe {
    LocalProbe {
        os: std::env::consts::OS.to_string(),
        rdma_available: bf_rdma::rdma_available(),
        rdma_ctl_status: query_rdma_ctl_status(),
        devices: bf_rdma::list_rdma_devices(),
    }
}

fn validate_args(args: &RdmaBenchArgs) -> Result<Vec<usize>> {
    if args.probe_only {
        return Ok(Vec::new());
    }
    if args.world_size == 0 {
        bail!("--world-size must be >= 1 (got 0)");
    }
    if args.rank >= args.world_size {
        bail!(
            "--rank {} must be < --world-size {}",
            args.rank,
            args.world_size
        );
    }
    if args
        .coordinator_addr
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
    {
        bail!("--coordinator-addr <HOST:PORT> is required unless --probe-only is set");
    }
    if args.iters == 0 {
        bail!("--iters must be >= 1 (got 0)");
    }
    parse_sizes(&args.sizes)
}

fn summarize_us(samples_us: &[f64]) -> LatencyStats {
    let min_us = samples_us
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_us = samples_us
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    LatencyStats {
        iters: samples_us.len(),
        p50_us: percentile(samples_us, 50.0),
        p99_us: percentile(samples_us, 99.0),
        min_us,
        max_us,
    }
}

fn fmt_bytes_label(bytes: usize) -> String {
    if bytes >= 1024 * 1024 && bytes % (1024 * 1024) == 0 {
        format!("{} MiB", bytes / (1024 * 1024))
    } else if bytes >= 1024 && bytes % 1024 == 0 {
        format!("{} KiB", bytes / 1024)
    } else {
        format!("{bytes} B")
    }
}

/// Deterministic non-trivial FP32 test pattern with opposing signs across ranks
/// and exact-cancellation + asymmetric lanes.
fn pattern_f32(rank: usize, idx: usize) -> f32 {
    let sign = if (rank + idx) % 2 == 0 { 1.0f32 } else { -1.0f32 };
    if idx % 17 == 0 {
        // Exact opposing-sign pair for world_size == 2 (tests zero cancellation).
        let mag = ((idx % 97) as f32 + 1.0) * 0.125;
        return if rank % 2 == 0 { mag } else { -mag };
    }
    let rank_scale = (rank as f32 + 1.0) * 0.375;
    let lane = ((idx % 251) as f32 - 125.0) * 0.03125;
    sign * (rank_scale + lane)
}

/// Deterministic non-trivial BF16 test pattern (stored as raw `u16` bits) with
/// opposing signs across ranks.
fn pattern_bf16_bits(rank: usize, idx: usize) -> u16 {
    let v = pattern_f32(rank, idx);
    bf16::from_f32(v).to_bits()
}

/// Deterministic per-rank byte pattern for `all_gather_bytes`.
fn pattern_gather_byte(rank: usize, idx: usize) -> u8 {
    let mixed = idx
        .wrapping_mul(131)
        .wrapping_add(rank.wrapping_mul(53))
        .wrapping_add(17)
        ^ (idx >> 5);
    (mixed & 0xff) as u8
}

/// Deterministic payload for `broadcast_vec`.
fn pattern_broadcast_bytes(root: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let v = i
                .wrapping_mul(173)
                .wrapping_add(root.wrapping_mul(41))
                .wrapping_add(0x5a)
                ^ (i >> 4);
            (v & 0xff) as u8
        })
        .collect()
}

/// Bit-exact integrity verification across all ranks for `all_reduce_sum_f32`,
/// `all_reduce_sum_bf16`, `all_gather_bytes`, and `broadcast_vec`.
///
/// Uses sizes spanning both single-rail (< 4 KiB) and multi-rail striped
/// (>= 4 KiB) paths so dual-cable TB5 striping is validated before timing.
pub(crate) fn verify_collectives(group: &Arc<dyn CollectiveGroup>) -> Result<IntegritySummary> {
    let rank = group.rank();
    let ws = group.world_size();

    // 1. all_reduce_sum_f32 (4096 elems = 16 KiB, exercises multi-rail striping)
    {
        const ELEMS: usize = 4096;
        let mut data: Vec<f32> = (0..ELEMS).map(|i| pattern_f32(rank, i)).collect();
        group
            .all_reduce_sum_f32(&mut data)
            .map_err(|e| anyhow!("integrity check failed in all_reduce_sum_f32: {e}"))?;
        for (i, &actual) in data.iter().enumerate() {
            let mut expected = pattern_f32(0, i);
            for r in 1..ws {
                expected += pattern_f32(r, i);
            }
            if actual.to_bits() != expected.to_bits() {
                bail!(
                    "all_reduce_sum_f32 bit-exact mismatch on rank {rank} at index {i}: \
                     got {actual} (0x{:08x}), expected {expected} (0x{:08x})",
                    actual.to_bits(),
                    expected.to_bits()
                );
            }
        }
    }

    // 2. all_reduce_sum_bf16 (4096 elems = 8 KiB, exercises multi-rail striping)
    {
        const ELEMS: usize = 4096;
        let mut data: Vec<u16> = (0..ELEMS).map(|i| pattern_bf16_bits(rank, i)).collect();
        group
            .all_reduce_sum_bf16(&mut data)
            .map_err(|e| anyhow!("integrity check failed in all_reduce_sum_bf16: {e}"))?;
        for (i, &actual_bits) in data.iter().enumerate() {
            let mut acc = bf16::from_bits(pattern_bf16_bits(0, i)).to_f32();
            for r in 1..ws {
                acc += bf16::from_bits(pattern_bf16_bits(r, i)).to_f32();
            }
            let expected_bits = bf16::from_f32(acc).to_bits();
            if actual_bits != expected_bits {
                bail!(
                    "all_reduce_sum_bf16 bit-exact mismatch on rank {rank} at index {i}: \
                     got 0x{actual_bits:04x} ({}), expected 0x{expected_bits:04x} ({})",
                    bf16::from_bits(actual_bits).to_f32(),
                    bf16::from_bits(expected_bits).to_f32()
                );
            }
        }
    }

    // 3. all_gather_bytes (both small single-rail 257 B and striped 8192 B)
    for &chunk in &[257usize, 8192usize] {
        let send: Vec<u8> = (0..chunk).map(|i| pattern_gather_byte(rank, i)).collect();
        let mut recv = vec![0u8; chunk * ws];
        group
            .all_gather_bytes(&send, &mut recv)
            .map_err(|e| anyhow!("integrity check failed in all_gather_bytes({chunk} B): {e}"))?;
        for r in 0..ws {
            let slot = &recv[r * chunk..(r + 1) * chunk];
            for (i, &actual) in slot.iter().enumerate() {
                let expected = pattern_gather_byte(r, i);
                if actual != expected {
                    bail!(
                        "all_gather_bytes({chunk} B) mismatch on rank {rank} for source rank {r} \
                         at offset {i}: got 0x{actual:02x}, expected 0x{expected:02x}"
                    );
                }
            }
        }
    }

    // 4. broadcast_vec (from rank 0, plus reverse direction from last rank when ws > 1)
    let mut roots = vec![0usize];
    if ws > 1 {
        roots.push(ws - 1);
    }
    for root in roots {
        const LEN: usize = 6149; // odd size > STRIPE_THRESHOLD_BYTES
        let expected = pattern_broadcast_bytes(root, LEN);
        let send = if rank == root {
            expected.clone()
        } else {
            Vec::new()
        };
        let received = group
            .broadcast_vec(send, root)
            .map_err(|e| anyhow!("integrity check failed in broadcast_vec(root={root}): {e}"))?;
        if received != expected {
            let first_diff = received
                .iter()
                .zip(expected.iter())
                .position(|(a, b)| a != b);
            bail!(
                "broadcast_vec(root={root}) mismatch on rank {rank}: len {} vs {}, first_diff={first_diff:?}",
                received.len(),
                expected.len()
            );
        }
    }

    group
        .barrier()
        .map_err(|e| anyhow!("post-integrity barrier failed: {e}"))?;

    Ok(IntegritySummary {
        passed: true,
        checked_ops: vec![
            "all_reduce_sum_f32".to_string(),
            "all_reduce_sum_bf16".to_string(),
            "all_gather_bytes".to_string(),
            "broadcast_vec".to_string(),
        ],
    })
}

/// Run bit-exact verification followed by barrier and sized collective timings.
pub(crate) fn run_benchmark_with_group(
    group: &Arc<dyn CollectiveGroup>,
    cfg: &BenchConfig,
    probe: LocalProbe,
) -> Result<BenchReport> {
    let rank = group.rank();
    let ws = group.world_size();

    group
        .barrier()
        .map_err(|e| anyhow!("initial barrier failed: {e}"))?;

    let integrity = verify_collectives(group)?;

    // Barrier latency benchmark
    for _ in 0..cfg.warmup {
        group
            .barrier()
            .map_err(|e| anyhow!("barrier warmup failed: {e}"))?;
    }
    let mut barrier_us = Vec::with_capacity(cfg.barrier_iters);
    for _ in 0..cfg.barrier_iters {
        let t0 = Instant::now();
        group
            .barrier()
            .map_err(|e| anyhow!("barrier timing iter failed: {e}"))?;
        barrier_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let barrier = summarize_us(&barrier_us);

    let mut results = Vec::with_capacity(cfg.sizes.len() * 3);

    for &bytes in &cfg.sizes {
        // 1. all_reduce_sum_f32
        {
            let elems = bytes / 4;
            let mut buf = vec![0.0f32; elems];
            group
                .barrier()
                .map_err(|e| anyhow!("pre-f32 barrier failed: {e}"))?;
            for _ in 0..cfg.warmup {
                group
                    .all_reduce_sum_f32(&mut buf)
                    .map_err(|e| anyhow!("all_reduce_sum_f32 warmup failed: {e}"))?;
            }
            let mut samples_us = Vec::with_capacity(cfg.iters);
            for _ in 0..cfg.iters {
                let t0 = Instant::now();
                group
                    .all_reduce_sum_f32(&mut buf)
                    .map_err(|e| anyhow!("all_reduce_sum_f32 iter failed: {e}"))?;
                samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            let stats = summarize_us(&samples_us);
            let p50_s = stats.p50_us * 1e-6;
            results.push(CollectiveBenchRow {
                op: "all_reduce_sum_f32".to_string(),
                bytes,
                p50_us: stats.p50_us,
                p99_us: stats.p99_us,
                algbw_gb_s: algbw_gb_s(bytes, p50_s),
                busbw_gb_s: all_reduce_busbw_gb_s(bytes, ws, p50_s),
            });
        }

        // 2. all_reduce_sum_bf16
        {
            let elems = bytes / 2;
            let mut buf = vec![0u16; elems];
            group
                .barrier()
                .map_err(|e| anyhow!("pre-bf16 barrier failed: {e}"))?;
            for _ in 0..cfg.warmup {
                group
                    .all_reduce_sum_bf16(&mut buf)
                    .map_err(|e| anyhow!("all_reduce_sum_bf16 warmup failed: {e}"))?;
            }
            let mut samples_us = Vec::with_capacity(cfg.iters);
            for _ in 0..cfg.iters {
                let t0 = Instant::now();
                group
                    .all_reduce_sum_bf16(&mut buf)
                    .map_err(|e| anyhow!("all_reduce_sum_bf16 iter failed: {e}"))?;
                samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            let stats = summarize_us(&samples_us);
            let p50_s = stats.p50_us * 1e-6;
            results.push(CollectiveBenchRow {
                op: "all_reduce_sum_bf16".to_string(),
                bytes,
                p50_us: stats.p50_us,
                p99_us: stats.p99_us,
                algbw_gb_s: algbw_gb_s(bytes, p50_s),
                busbw_gb_s: all_reduce_busbw_gb_s(bytes, ws, p50_s),
            });
        }

        // 3. all_gather_bytes
        {
            let send: Vec<u8> = (0..bytes)
                .map(|i| ((i.wrapping_mul(31).wrapping_add(rank)) & 0xff) as u8)
                .collect();
            let mut recv = vec![0u8; bytes * ws];
            group
                .barrier()
                .map_err(|e| anyhow!("pre-allgather barrier failed: {e}"))?;
            for _ in 0..cfg.warmup {
                group
                    .all_gather_bytes(&send, &mut recv)
                    .map_err(|e| anyhow!("all_gather_bytes warmup failed: {e}"))?;
            }
            let mut samples_us = Vec::with_capacity(cfg.iters);
            for _ in 0..cfg.iters {
                let t0 = Instant::now();
                group
                    .all_gather_bytes(&send, &mut recv)
                    .map_err(|e| anyhow!("all_gather_bytes iter failed: {e}"))?;
                samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            let stats = summarize_us(&samples_us);
            let p50_s = stats.p50_us * 1e-6;
            results.push(CollectiveBenchRow {
                op: "all_gather_bytes".to_string(),
                bytes,
                p50_us: stats.p50_us,
                p99_us: stats.p99_us,
                algbw_gb_s: algbw_gb_s(bytes * ws, p50_s),
                busbw_gb_s: all_gather_busbw_gb_s(bytes, ws, p50_s),
            });
        }
    }

    group
        .barrier()
        .map_err(|e| anyhow!("final barrier failed: {e}"))?;

    let t1_p50_us = results
        .iter()
        .find(|r| r.op == "all_reduce_sum_f32" && r.bytes == DEEPSEEK_V41_T1_FP32_BYTES)
        .map(|r| r.p50_us);
    let t6_p50_us = results
        .iter()
        .find(|r| r.op == "all_reduce_sum_f32" && r.bytes == DEEPSEEK_V41_T6_FP32_BYTES)
        .map(|r| r.p50_us);

    let projection = DeepSeekV41Projection {
        allreduces_per_step: DEEPSEEK_V41_ALLREDUCES_PER_STEP,
        t1_bytes: DEEPSEEK_V41_T1_FP32_BYTES,
        t1_p50_us,
        t1_step_overhead_ms: t1_p50_us
            .map(|us| (DEEPSEEK_V41_ALLREDUCES_PER_STEP as f64) * us / 1000.0),
        t6_bytes: DEEPSEEK_V41_T6_FP32_BYTES,
        t6_p50_us,
        t6_step_overhead_ms: t6_p50_us
            .map(|us| (DEEPSEEK_V41_ALLREDUCES_PER_STEP as f64) * us / 1000.0),
    };

    Ok(BenchReport {
        rank,
        world_size: ws,
        backend: group.backend_name().to_string(),
        num_rails: group.num_rails(),
        probe,
        integrity,
        barrier,
        results,
        deepseek_v41_projection: projection,
    })
}

fn print_probe_human(probe: &LocalProbe) {
    println!("=== Burger Factory RDMA Probe ===");
    println!("OS:              {}", probe.os);
    println!("rdma_available:  {}", probe.rdma_available);
    println!(
        "rdma_ctl status: {}",
        probe
            .rdma_ctl_status
            .as_deref()
            .unwrap_or("unavailable (not installed on this host)")
    );
    if probe.devices.is_empty() {
        println!("RDMA devices:    (none detected)");
        if probe.os == "macos" && !probe.rdma_available {
            println!(
                "Hint: on macOS 26/27, boot into Recovery -> Terminal and run `rdma_ctl enable`, \
                 then reboot and connect Thunderbolt 5 cable(s)."
            );
        }
    } else {
        println!("RDMA devices ({}):", probe.devices.len());
        println!(
            "  {:<14} {:<8} {:<10} {:<7} {}",
            "Device", "Link", "MTU", "GIDIdx", "GID"
        );
        for dev in &probe.devices {
            println!(
                "  {:<14} {:<8} {:<10} {:<7} {}",
                dev.name,
                if dev.link_active { "ACTIVE" } else { "DOWN" },
                dev.active_mtu,
                dev.gid_index,
                dev.gid_hex
            );
        }
    }
}

fn print_report_human(report: &BenchReport, iters: usize, warmup: usize) {
    println!();
    println!("=== Burger Factory RDMA Collective Benchmark ===");
    println!(
        "Cluster:    rank {}/{} | backend={} | rails={} | iters={} (warmup={})",
        report.rank, report.world_size, report.backend, report.num_rails, iters, warmup
    );
    println!(
        "Integrity:  PASS ({})",
        report.integrity.checked_ops.join(", ")
    );
    println!(
        "Barrier:    p50 = {:.2} us | p99 = {:.2} us (min={:.2} us, max={:.2} us, {} iters)",
        report.barrier.p50_us,
        report.barrier.p99_us,
        report.barrier.min_us,
        report.barrier.max_us,
        report.barrier.iters
    );
    println!();
    println!(
        "| {:<20} | {:>10} | {:>10} | {:>10} | {:>10} | {:>12} | {:>12} |",
        "Collective", "Bytes", "Label", "p50 (us)", "p99 (us)", "AlgBW (GB/s)", "BusBW (GB/s)"
    );
    println!(
        "|-{:-<20}-|-{:->10}-|-{:->10}-|-{:->10}-|-{:->10}-|-{:->12}-|-{:->12}-|",
        "", "", "", "", "", "", ""
    );
    for row in &report.results {
        println!(
            "| {:<20} | {:>10} | {:>10} | {:>10.2} | {:>10.2} | {:>12.3} | {:>12.3} |",
            row.op,
            row.bytes,
            fmt_bytes_label(row.bytes),
            row.p50_us,
            row.p99_us,
            row.algbw_gb_s,
            row.busbw_gb_s
        );
    }

    let proj = &report.deepseek_v41_projection;
    println!();
    println!("=== Projected DeepSeek-V4.1-Flash 2x M5 Ultra AllReduce Overhead ===");
    println!(
        "Model sync points: {} FP32 AllReduces / step (40 layers x [Attn + MoE])",
        proj.allreduces_per_step
    );
    match (proj.t1_p50_us, proj.t1_step_overhead_ms) {
        (Some(p50), Some(ms)) => {
            println!(
                "  T=1 decode (20 KiB FP32):      {} x {:.2} us = {:.3} ms/step",
                proj.allreduces_per_step, p50, ms
            );
        }
        _ => {
            println!(
                "  T=1 decode (20 KiB FP32):      n/a (include {} in --sizes)",
                proj.t1_bytes
            );
        }
    }
    match (proj.t6_p50_us, proj.t6_step_overhead_ms) {
        (Some(p50), Some(ms)) => {
            println!(
                "  T=6 spec verify (120 KiB FP32): {} x {:.2} us = {:.3} ms/step",
                proj.allreduces_per_step, p50, ms
            );
        }
        _ => {
            println!(
                "  T=6 spec verify (120 KiB FP32): n/a (include {} in --sizes)",
                proj.t6_bytes
            );
        }
    }
}

pub(crate) fn run(args: RdmaBenchArgs) -> Result<()> {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let probe = collect_local_probe();

    if args.probe_only {
        if args.json {
            let payload = serde_json::json!({
                "mode": "probe",
                "probe": probe,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            print_probe_human(&probe);
        }
        return Ok(());
    }

    let sizes = validate_args(&args)?;
    let coordinator_addr = args
        .coordinator_addr
        .as_deref()
        .map(str::trim)
        .expect("validated non-empty coordinator_addr")
        .to_string();
    let rdma_devices = parse_rdma_devices(args.rdma_devices.as_deref());

    if !args.json {
        if args.rank == 0 {
            print_probe_human(&probe);
            println!(
                "Connecting rank {}/{} via {} (requested transport={:?}, devices={:?}) ...",
                args.rank, args.world_size, coordinator_addr, args.transport, rdma_devices
            );
        } else {
            eprintln!(
                "[rdma-bench] rank {}/{} connecting to {} (rdma_available={}, devices={}, transport={:?}) ...",
                args.rank,
                args.world_size,
                coordinator_addr,
                probe.rdma_available,
                probe.devices.len(),
                args.transport
            );
        }
    } else {
        eprintln!(
            "[rdma-bench] rank {}/{} connecting to {} (transport={:?}) ...",
            args.rank, args.world_size, coordinator_addr, args.transport
        );
    }

    let cluster_cfg = ClusterConfig {
        rank: args.rank,
        world_size: args.world_size,
        coordinator_addr,
        rdma_devices,
        transport: args.transport.into(),
        connect_timeout_secs: 60,
    };

    let group = bf_rdma::init_group(&cluster_cfg)
        .map_err(|e| anyhow!("failed to initialize collective group: {e}"))?;

    let bench_cfg = BenchConfig {
        sizes,
        iters: args.iters,
        warmup: args.warmup,
        barrier_iters: DEFAULT_BARRIER_ITERS,
    };

    let report = run_benchmark_with_group(&group, &bench_cfg, probe)?;

    if args.rank == 0 {
        if args.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print_report_human(&report, args.iters, args.warmup);
        }
    } else if !args.json {
        eprintln!(
            "[rdma-bench] rank {}/{} completed on {} ({} rail(s)): integrity PASS, barrier p50={:.2} us",
            report.rank,
            report.world_size,
            report.backend,
            report.num_rails,
            report.barrier.p50_us
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bf_rdma::InProcessGroup;

    #[test]
    fn parse_sizes_validates_alignment_and_defaults() {
        let defaults = parse_sizes(DEFAULT_BENCH_SIZES).unwrap();
        assert_eq!(defaults, vec![10_240, 20_480, 122_880, 4_194_304, 41_943_040]);

        assert_eq!(parse_sizes(" 1024 , 4096 , ").unwrap(), vec![1024, 4096]);
        assert!(parse_sizes("").is_err());
        assert!(parse_sizes("0").is_err());
        assert!(parse_sizes("10").is_err());
        assert!(parse_sizes("abc").is_err());
    }

    #[test]
    fn percentile_computes_p50_and_p99_accurately() {
        let samples: Vec<f64> = (1..=100).map(|v| v as f64).collect();
        let p50 = percentile(&samples, 50.0);
        let p99 = percentile(&samples, 99.0);
        assert!((p50 - 50.5).abs() < 1e-9, "p50={p50}");
        assert!((p99 - 99.01).abs() < 1e-9, "p99={p99}");
        assert!(p50 <= p99);

        let odd = vec![30.0, 10.0, 20.0];
        assert!((percentile(&odd, 50.0) - 20.0).abs() < 1e-9);
        assert!((percentile(&[42.0], 99.0) - 42.0).abs() < 1e-9);
    }

    #[test]
    fn busbw_math_matches_nccl_formula() {
        // 10 GB in 1.0 s -> algbw = 10 GB/s
        let bytes = 10_000_000_000usize;
        assert!((algbw_gb_s(bytes, 1.0) - 10.0).abs() < 1e-9);

        // world_size = 2: 2 * (2 - 1) / 2 = 1.0 -> busbw == algbw
        assert!((all_reduce_busbw_gb_s(bytes, 2, 1.0) - 10.0).abs() < 1e-9);
        assert!((all_gather_busbw_gb_s(bytes, 2, 1.0) - 10.0).abs() < 1e-9);

        // world_size = 4: 2 * 3 / 4 = 1.5 -> busbw == 15.0 GB/s
        assert!((all_reduce_busbw_gb_s(bytes, 4, 1.0) - 15.0).abs() < 1e-9);
        // all_gather with world_size = 4: (4 - 1) * bytes / 1s = 30.0 GB/s
        assert!((all_gather_busbw_gb_s(bytes, 4, 1.0) - 30.0).abs() < 1e-9);

        // world_size = 1 -> 0 network bus bandwidth
        assert_eq!(all_reduce_busbw_gb_s(bytes, 1, 1.0), 0.0);
        assert_eq!(all_gather_busbw_gb_s(bytes, 1, 1.0), 0.0);
    }

    #[test]
    fn inprocess_pair_runs_full_integrity_and_benchmark_pipeline() {
        let (g0, g1) = InProcessGroup::pair();
        let g0: Arc<dyn CollectiveGroup> = Arc::new(g0);
        let g1: Arc<dyn CollectiveGroup> = Arc::new(g1);

        let cfg = BenchConfig {
            sizes: vec![10_240, 20_480, 122_880],
            iters: 5,
            warmup: 2,
            barrier_iters: 10,
        };
        let cfg1 = cfg.clone();

        let probe0 = collect_local_probe();
        let probe1 = probe0.clone();

        let t1 = std::thread::spawn(move || run_benchmark_with_group(&g1, &cfg1, probe1));
        let r0 = run_benchmark_with_group(&g0, &cfg, probe0).unwrap();
        let r1 = t1.join().unwrap().unwrap();

        assert_eq!(r0.rank, 0);
        assert_eq!(r1.rank, 1);
        assert_eq!(r0.world_size, 2);
        assert_eq!(r0.backend, "inproc");
        assert!(r0.integrity.passed);
        assert!(r1.integrity.passed);
        assert_eq!(r0.integrity.checked_ops.len(), 4);
        assert_eq!(r0.barrier.iters, 10);
        assert!(r0.barrier.p50_us >= 0.0 && r0.barrier.p50_us <= r0.barrier.p99_us);

        // 3 sizes x 3 ops = 9 benchmark rows
        assert_eq!(r0.results.len(), 9);
        for row in &r0.results {
            assert!(row.p50_us >= 0.0);
            assert!(row.p99_us >= row.p50_us);
            assert!(row.busbw_gb_s >= 0.0);
        }

        // Projection populated for both T=1 (20480 B) and T=6 (122880 B)
        let proj = &r0.deepseek_v41_projection;
        assert_eq!(proj.allreduces_per_step, 80);
        assert!(proj.t1_step_overhead_ms.is_some());
        assert!(proj.t6_step_overhead_ms.is_some());

        // JSON serialization succeeds cleanly
        let json = serde_json::to_string(&r0).unwrap();
        assert!(json.contains("\"all_reduce_sum_f32\""));
        assert!(json.contains("\"deepseek_v41_projection\""));
    }
}
