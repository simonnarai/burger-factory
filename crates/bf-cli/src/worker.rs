//! `bf worker` — distributed worker node (`rank >= 1`) for multi-node
//! DeepSeek-V4.1 TP+EP inference over TB5 RDMA or TCP, plus shared cluster
//! configuration helpers used by both `bf serve` and `bf worker`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bf_engine::distributed::run_distributed_worker_loop_with_shutdown;
use bf_engine::{DEFAULT_PREFIX_CACHE_MB, prefix_cache_budget_bytes_from_env};
use bf_metal::Device;
use bf_models::deepseek_v41::{
    DeepSeekV41Model, DistributedContext, ShardConfig, can_use_ced, dist_fast_sync_enabled,
    should_enable_bos_sink_guard,
};
use bf_rdma::{
    AgreedClusterCapabilities, CLUSTER_CAP_PROTOCOL_VERSION, ClusterCapabilities, ClusterConfig,
    CollectiveGroup, TransportKind, negotiate_cluster_capabilities,
};
use bf_weights::{DeepSeekV41Config, DeepSeekV41TextConfig};
use clap::{Args, ValueEnum};

use crate::shutdown::{ShutdownHandle, install_shutdown_handlers_from_env};

const LONG_CONTEXT_PREFIX_CACHE_MIN_SEQ_LEN: usize = 262_144;
const LONG_CONTEXT_PREFIX_CACHE_MB: usize = 2048;
/// Approximate bytes per cached Engram table row (`256 B` BF16/FP8 payload + `8 B` scale).
const ENGRAM_ROW_BYTES: usize = 264;

/// Transport backend selector accepted by `--transport`.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum TransportArg {
    /// Auto-detect native RDMA and fall back to TCP when unavailable.
    #[default]
    Auto,
    /// Require native TB5 RDMA (`librdma.dylib`).
    Rdma,
    /// Use persistent full-duplex `TCP_NODELAY` sockets.
    Tcp,
}

impl From<TransportArg> for TransportKind {
    fn from(arg: TransportArg) -> Self {
        match arg {
            TransportArg::Auto => TransportKind::Auto,
            TransportArg::Rdma => TransportKind::Rdma,
            TransportArg::Tcp => TransportKind::Tcp,
        }
    }
}

/// Parse a comma-separated `--rdma-devices` option (e.g. `"rdma_en2,rdma_en3"`).
pub(crate) fn parse_rdma_devices(raw: Option<&str>) -> Vec<String> {
    match raw {
        Some(list) => list
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect(),
        None => Vec::new(),
    }
}

/// Discover an optional `.residency.json` file for `model_dir` to drive
/// frequency-balanced snake-draft EP expert placement.
pub(crate) fn find_residency_profile_path(model_dir: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(name) = model_dir.file_name().and_then(|n| n.to_str()) {
        if !name.is_empty() {
            candidates.push(model_dir.join(format!("{name}.residency.json")));
            if let Some(parent) = model_dir.parent() {
                candidates.push(parent.join(format!("{name}.residency.json")));
            }
        }
    }
    candidates.push(model_dir.join("residency.json"));
    if let Some(default_path) = DeepSeekV41Model::default_residency_profile_path(model_dir) {
        candidates.push(default_path);
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Build local [`ClusterCapabilities`] from the active collective group, model
/// configuration, and checkpoint directory.
pub(crate) fn local_cluster_capabilities(
    group: &dyn CollectiveGroup,
    cfg: &DeepSeekV41TextConfig,
    model_dir: &Path,
) -> Result<ClusterCapabilities> {
    let transport_kind = ClusterCapabilities::transport_tag_from_backend(group.backend_name())
        .map_err(|e| anyhow!("invalid cluster transport backend: {e}"))?;
    Ok(ClusterCapabilities {
        protocol_version: CLUSTER_CAP_PROTOCOL_VERSION,
        world_size: u32::try_from(group.world_size())
            .map_err(|_| anyhow!("world_size {} exceeds u32", group.world_size()))?,
        transport_kind,
        fast_sync: dist_fast_sync_enabled(1),
        ced_prefill: can_use_ced(cfg),
        bos_sink_guard: should_enable_bos_sink_guard(model_dir, cfg),
        num_layers: u32::try_from(cfg.num_hidden_layers)
            .map_err(|_| anyhow!("num_layers {} exceeds u32", cfg.num_hidden_layers))?,
        hidden_size: u32::try_from(cfg.hidden_size)
            .map_err(|_| anyhow!("hidden_size {} exceeds u32", cfg.hidden_size))?,
        vocab_size: u32::try_from(cfg.vocab_size)
            .map_err(|_| anyhow!("vocab_size {} exceeds u32", cfg.vocab_size))?,
    })
}

/// Exchange and validate [`ClusterCapabilities`] across all ranks on startup.
///
/// Hard-fails with an actionable error if `protocol_version`, `world_size`,
/// `transport_kind`, or model dimensions disagree. When an optional feature
/// toggle (`fast_sync`, `ced_prefill`, `bos_sink_guard`) is downgraded by the
/// cross-rank intersection vote, logs a clear `[bf-cluster] WARNING`.
pub(crate) fn negotiate_startup_capabilities(
    group: &Arc<dyn CollectiveGroup>,
    cfg: &DeepSeekV41TextConfig,
    model_dir: &Path,
) -> Result<AgreedClusterCapabilities> {
    let local_caps = local_cluster_capabilities(group.as_ref(), cfg, model_dir)?;
    negotiate_startup_capabilities_with_local(group.as_ref(), &local_caps)
}

pub(crate) fn negotiate_startup_capabilities_with_local(
    group: &dyn CollectiveGroup,
    local_caps: &ClusterCapabilities,
) -> Result<AgreedClusterCapabilities> {
    let agreed = negotiate_cluster_capabilities(group, local_caps).map_err(|e| {
        anyhow!(
            "cluster startup capability handshake failed on rank {}: {e}. \
             Ensure all nodes run matching Burger Factory versions, --world-size, --transport, and model checkpoints.",
            group.rank()
        )
    })?;

    if agreed.any_downgraded() {
        let mut downgraded = Vec::new();
        if agreed.fast_sync_downgraded {
            downgraded.push("fast_sync=false (check BF_DIST_FAST_SYNC across nodes)");
        }
        if agreed.ced_prefill_downgraded {
            downgraded.push("ced_prefill=false");
        }
        if agreed.bos_sink_guard_downgraded {
            downgraded.push(
                "bos_sink_guard=false (check BF_BOS_SINK_GUARD / checkpoint path across nodes)",
            );
        }
        eprintln!(
            "[bf-cluster] WARNING: capability downgraded by cluster vote on rank {}/{}: {}",
            group.rank(),
            group.world_size(),
            downgraded.join(", ")
        );
    }

    Ok(agreed)
}

/// Apply the cluster-agreed capability flags to a loaded [`DeepSeekV41Model`]
/// so all ranks execute the exact same collective and routing schedule.
pub(crate) fn apply_agreed_cluster_capabilities(
    model: &mut DeepSeekV41Model,
    agreed: &AgreedClusterCapabilities,
) {
    if !agreed.agreed.fast_sync && model.dist_fast_sync_enabled() {
        model.set_dist_fast_sync_override(false);
    }
    if !agreed.agreed.ced_prefill && model.ced_prefill_enabled() {
        model.set_ced_prefill_enabled(false);
    }
    if !agreed.agreed.bos_sink_guard && model.bos_sink_guard_enabled() {
        model.disable_bos_sink_guard();
    }
}

/// Build and synchronize [`ShardConfig`] across all ranks.
///
/// Rank 0 resolves frequency-balanced snake-draft expert placement from a
/// `.residency.json` profile if one exists (falling back to deterministic
/// interleaved placement) and broadcasts the authoritative `expert_owners`
/// matrix to Ranks `1..N` over `group`, guaranteeing 100% agreement even when
/// the profile file is only present on Rank 0.
pub(crate) fn sync_shard_config(
    group: &Arc<dyn CollectiveGroup>,
    cfg: &DeepSeekV41TextConfig,
    model_dir: &Path,
) -> Result<(ShardConfig, Option<PathBuf>)> {
    let rank = group.rank();
    let world_size = group.world_size();
    let num_layers = cfg.num_hidden_layers;
    let num_experts = cfg.n_routed_experts;
    let total_entries = num_layers
        .checked_mul(num_experts)
        .ok_or_else(|| anyhow!("expert_owners matrix size overflow"))?;

    if rank == 0 {
        let mut used_profile = None;
        let shard = if let Some(path) = find_residency_profile_path(model_dir) {
            match ShardConfig::from_residency_file(rank, world_size, num_layers, num_experts, &path)
            {
                Ok(s) => {
                    used_profile = Some(path);
                    s
                }
                Err(err) => {
                    eprintln!(
                        "[distributed] warning: failed to load residency profile {}: {err}; \
                         falling back to interleaved expert sharding",
                        path.display()
                    );
                    ShardConfig::new(rank, world_size, num_layers, num_experts)?
                }
            }
        } else {
            ShardConfig::new(rank, world_size, num_layers, num_experts)?
        };
        shard.validate_for_config(cfg)?;

        let mut flat = Vec::with_capacity(total_entries);
        for owners in &shard.expert_owners {
            flat.extend_from_slice(owners);
        }
        let _ = group
            .broadcast_vec(flat, 0)
            .map_err(|e| anyhow!("failed to broadcast expert_owners from rank 0: {e}"))?;
        Ok((shard, used_profile))
    } else {
        let flat = group
            .broadcast_vec(Vec::new(), 0)
            .map_err(|e| anyhow!("failed to receive expert_owners on rank {rank}: {e}"))?;
        if flat.len() != total_entries {
            bail!(
                "received expert_owners length {} != expected {} ({num_layers} layers x {num_experts} experts)",
                flat.len(),
                total_entries
            );
        }
        let mut expert_owners = Vec::with_capacity(num_layers);
        for chunk in flat.chunks_exact(num_experts) {
            expert_owners.push(chunk.to_vec());
        }
        let shard = ShardConfig {
            rank,
            world_size,
            expert_owners,
        };
        shard.validate_for_config(cfg)?;
        Ok((shard, None))
    }
}

/// CLI arguments for `bf worker`.
#[derive(Args, Debug, Clone)]
pub(crate) struct WorkerArgs {
    /// Path to a DeepSeek-V4.1-Flash checkpoint directory.
    #[arg(long)]
    pub(crate) model: PathBuf,
    /// Worker rank within the cluster (must be >= 1 and < --world-size).
    #[arg(long)]
    pub(crate) rank: usize,
    /// Total number of ranks in the cluster.
    #[arg(long, default_value_t = 2)]
    pub(crate) world_size: usize,
    /// Coordinator TCP address (HOST:PORT) listened on by Rank 0 `bf serve`.
    #[arg(long)]
    pub(crate) coordinator_addr: String,
    /// Optional comma-separated RDMA devices (e.g. `rdma_en2,rdma_en3`).
    #[arg(long)]
    pub(crate) rdma_devices: Option<String>,
    /// Distributed collective transport (`auto`, `rdma`, or `tcp`).
    #[arg(long, value_enum, default_value_t = TransportArg::Auto)]
    pub(crate) transport: TransportArg,
    /// Maximum sequence length budget (must match `bf serve`, up to 1048576).
    #[arg(long, default_value_t = 32768)]
    pub(crate) max_seq_len: usize,
    /// Optional total Engram row-cache budget in MiB (sets `BF_ENGRAM_CACHE_ROWS`
    /// if not already configured in the environment).
    #[arg(long)]
    pub(crate) engram_cache_mb: Option<usize>,
}

fn validate_worker_args(args: &WorkerArgs) -> Result<()> {
    if args.world_size < 2 {
        bail!(
            "--world-size must be >= 2 for `bf worker` (got {})",
            args.world_size
        );
    }
    if args.rank == 0 {
        bail!("--rank must be >= 1 for `bf worker` (rank 0 runs `bf serve`)");
    }
    if args.rank >= args.world_size {
        bail!(
            "--rank {} must be < --world-size {}",
            args.rank,
            args.world_size
        );
    }
    if args.coordinator_addr.trim().is_empty() {
        bail!("--coordinator-addr <HOST:PORT> must not be empty");
    }
    if args.max_seq_len == 0 || args.max_seq_len > 1_048_576 {
        bail!(
            "--max-seq-len must be in 1..=1048576, got {}",
            args.max_seq_len
        );
    }
    Ok(())
}

fn resolve_worker_prefix_budget_bytes(max_seq_len: usize) -> usize {
    if std::env::var_os("BF_PREFIX_CACHE_MB").is_some() {
        prefix_cache_budget_bytes_from_env()
    } else if max_seq_len >= LONG_CONTEXT_PREFIX_CACHE_MIN_SEQ_LEN {
        LONG_CONTEXT_PREFIX_CACHE_MB.saturating_mul(1024 * 1024)
    } else {
        DEFAULT_PREFIX_CACHE_MB.saturating_mul(1024 * 1024)
    }
}

pub(crate) fn run(args: WorkerArgs) -> Result<()> {
    validate_worker_args(&args)?;
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let shutdown = install_shutdown_handlers_from_env();
    let result = run_inner(args, &shutdown);
    // All Metal residency sets (`DeepSeekV41Model`) and RDMA resources
    // (`DistributedContext`) have been dropped upon returning from `run_inner`.
    shutdown.disarm_alarm();
    result
}

fn run_inner(args: WorkerArgs, shutdown: &ShutdownHandle) -> Result<()> {
    let config = DeepSeekV41Config::from_model_dir(&args.model).with_context(|| {
        format!(
            "failed to read config.json from {}",
            args.model.display()
        )
    })?;

    if let Some(mb) = args.engram_cache_mb {
        if std::env::var_os("BF_ENGRAM_CACHE_ROWS").is_none() {
            let num_engram_tables = config.text_config.engram_layer_ids.len().max(1);
            let rows_per_table = mb
                .saturating_mul(1024 * 1024)
                / (ENGRAM_ROW_BYTES.saturating_mul(num_engram_tables));
            // SAFETY: called once during single-threaded worker startup before
            // model loading or spawning any worker threads.
            unsafe {
                std::env::set_var("BF_ENGRAM_CACHE_ROWS", rows_per_table.to_string());
            }
        }
    }

    let cluster_cfg = ClusterConfig {
        rank: args.rank,
        world_size: args.world_size,
        coordinator_addr: args.coordinator_addr.clone(),
        rdma_devices: parse_rdma_devices(args.rdma_devices.as_deref()),
        transport: args.transport.into(),
        connect_timeout_secs: 60,
    };

    if shutdown.is_requested() {
        eprintln!(
            "[worker] shutdown requested before cluster init; exiting cleanly"
        );
        return Ok(());
    }

    eprintln!(
        "[worker] rank {}/{} connecting to coordinator {} (transport={:?}) ...",
        args.rank, args.world_size, args.coordinator_addr, args.transport
    );
    let group = bf_rdma::init_group(&cluster_cfg)
        .map_err(|e| anyhow!("failed to initialize distributed group: {e}"))?;
    let agreed_caps = negotiate_startup_capabilities(&group, &config.text_config, &args.model)?;
    let (shard, _) = sync_shard_config(&group, &config.text_config, &args.model)?;
    let local_experts = shard.local_experts_for_layer(0).len();
    let total_experts = config.text_config.n_routed_experts;
    let dist_ctx = DistributedContext::new(shard, group)?;

    if shutdown.is_requested() {
        eprintln!(
            "[worker] shutdown requested before model load; releasing distributed group cleanly"
        );
        return Ok(());
    }

    let device = Device::system_default().map_err(|e| anyhow!("bf-metal error: {e}"))?;
    eprintln!(
        "[worker] loading sharded weights from {} ({local_experts}/{total_experts} local experts/layer, 100% resident) ...",
        args.model.display()
    );
    let load_started = Instant::now();
    let mut model = DeepSeekV41Model::load_sharded(
        &device,
        &args.model,
        None,
        Some(dist_ctx.clone()),
    )
    .with_context(|| {
        format!(
            "failed to load sharded DeepSeek-V4.1 model from {}",
            args.model.display()
        )
    })?;
    apply_agreed_cluster_capabilities(&mut model, &agreed_caps);
    let load_secs = load_started.elapsed().as_secs_f64();
    let prefix_budget_bytes = resolve_worker_prefix_budget_bytes(args.max_seq_len);

    if shutdown.is_requested() {
        eprintln!(
            "[worker] shutdown requested after model load; releasing Metal residency cleanly"
        );
        return Ok(());
    }

    eprintln!(
        "bf worker rank {}/{} ready on {} ({} rail(s)), {}/{} local experts resident (loaded in {:.2} s, prefix_cache={:.0} MiB, shutdown_timeout={}s)",
        dist_ctx.rank(),
        dist_ctx.world_size(),
        dist_ctx.group.backend_name(),
        dist_ctx.group.num_rails(),
        local_experts,
        total_experts,
        load_secs,
        prefix_budget_bytes as f64 / (1024.0 * 1024.0),
        shutdown.alarm_secs(),
    );

    run_distributed_worker_loop_with_shutdown(
        model,
        dist_ctx,
        args.max_seq_len,
        prefix_budget_bytes,
        Some(shutdown.flag()),
    )
    .map_err(|e| {
        eprintln!("[bf-cluster] worker rank {} exiting with error: {e}", args.rank);
        anyhow!("distributed worker error: {e}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bf_offload::{ExpertHotness, LayerResidencyProfile, ResidencyProfile};
    use bf_rdma::InProcessGroup;

    #[test]
    fn worker_arg_validation_enforces_rank_and_world_size() {
        let base = WorkerArgs {
            model: PathBuf::from("/models/DeepSeek-V4.1-Flash"),
            rank: 1,
            world_size: 2,
            coordinator_addr: "127.0.0.1:29500".to_string(),
            rdma_devices: None,
            transport: TransportArg::Auto,
            max_seq_len: 32768,
            engram_cache_mb: None,
        };
        assert!(validate_worker_args(&base).is_ok());

        let mut bad_rank0 = base.clone();
        bad_rank0.rank = 0;
        assert!(validate_worker_args(&bad_rank0).is_err());

        let mut bad_rank_oob = base.clone();
        bad_rank_oob.rank = 2;
        assert!(validate_worker_args(&bad_rank_oob).is_err());

        let mut bad_world = base.clone();
        bad_world.world_size = 1;
        assert!(validate_worker_args(&bad_world).is_err());

        let mut bad_addr = base.clone();
        bad_addr.coordinator_addr = "   ".to_string();
        assert!(validate_worker_args(&bad_addr).is_err());
    }

    #[test]
    fn parse_rdma_devices_handles_commas_and_whitespace() {
        assert!(parse_rdma_devices(None).is_empty());
        assert!(parse_rdma_devices(Some("")).is_empty());
        assert_eq!(
            parse_rdma_devices(Some("rdma_en2, rdma_en3 ,")),
            vec!["rdma_en2".to_string(), "rdma_en3".to_string()]
        );
    }

    #[test]
    fn sync_shard_config_propagates_rank0_residency_profile_to_rank1() {
        let dir0 = std::env::temp_dir().join(format!(
            "bf_sync_shard_r0_{}",
            std::process::id()
        ));
        let dir1 = std::env::temp_dir().join(format!(
            "bf_sync_shard_r1_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir0);
        let _ = std::fs::remove_dir_all(&dir1);
        std::fs::create_dir_all(&dir0).unwrap();
        std::fs::create_dir_all(&dir1).unwrap();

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
        profile.save_to_path(&dir0.join("residency.json")).unwrap();

        let cfg = DeepSeekV41TextConfig {
            vocab_size: 256,
            hidden_size: 256,
            moe_intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 8,
            o_groups: 4,
            o_lora_rank: 128,
            n_routed_experts: 8,
            ..DeepSeekV41TextConfig::default()
        };

        let (g0, g1) = InProcessGroup::pair();
        let g0: Arc<dyn CollectiveGroup> = Arc::new(g0);
        let g1: Arc<dyn CollectiveGroup> = Arc::new(g1);
        let cfg1 = cfg.clone();
        let dir1_clone = dir1.clone();
        let t1 = std::thread::spawn(move || sync_shard_config(&g1, &cfg1, &dir1_clone));
        let (s0, prof0) = sync_shard_config(&g0, &cfg, &dir0).unwrap();
        let (s1, prof1) = t1.join().unwrap().unwrap();

        assert!(prof0.is_some());
        assert!(prof1.is_none());
        // Rank 1 received Rank 0's exact snake-draft expert_owners matrix!
        assert_eq!(s0.expert_owners, s1.expert_owners);
        assert!(s0.owns_expert(0, 7));
        assert!(s1.owns_expert(0, 3));
        assert!(s1.owns_expert(0, 5));
        assert!(s0.owns_expert(0, 1));

        let _ = std::fs::remove_dir_all(&dir0);
        let _ = std::fs::remove_dir_all(&dir1);
    }

    #[test]
    fn negotiate_startup_capabilities_agrees_downgrades_and_rejects_mismatches() {
        let cfg = DeepSeekV41TextConfig {
            vocab_size: 129_280,
            hidden_size: 4096,
            moe_intermediate_size: 2048,
            num_hidden_layers: 40,
            num_attention_heads: 32,
            o_groups: 4,
            o_lora_rank: 128,
            n_routed_experts: 384,
            ..DeepSeekV41TextConfig::default()
        };

        // 1. Exact match via `negotiate_startup_capabilities`
        let (g0, g1) = InProcessGroup::pair();
        let g0: Arc<dyn CollectiveGroup> = Arc::new(g0);
        let g1: Arc<dyn CollectiveGroup> = Arc::new(g1);
        let dir = PathBuf::from("/models/DeepSeek-V4.1-Flash-1214");
        let cfg1 = cfg.clone();
        let dir1 = dir.clone();
        let t1 = std::thread::spawn(move || negotiate_startup_capabilities(&g1, &cfg1, &dir1));
        let a0 = negotiate_startup_capabilities(&g0, &cfg, &dir).unwrap();
        let a1 = t1.join().unwrap().unwrap();
        assert_eq!(a0, a1);
        assert!(!a0.any_downgraded());
        assert_eq!(a0.agreed.world_size, 2);
        assert_eq!(a0.agreed.num_layers, 40);
        assert_eq!(a0.agreed.hidden_size, 4096);
        assert_eq!(a0.agreed.vocab_size, 129_280);

        // 2. Downgrade vote: rank 0 has fast_sync + bos_sink_guard on, rank 1 has both off
        let (g0, g1) = InProcessGroup::pair();
        let cap0 = ClusterCapabilities {
            protocol_version: CLUSTER_CAP_PROTOCOL_VERSION,
            world_size: 2,
            transport_kind: bf_rdma::TRANSPORT_TAG_INPROC,
            fast_sync: true,
            ced_prefill: true,
            bos_sink_guard: true,
            num_layers: 40,
            hidden_size: 4096,
            vocab_size: 129_280,
        };
        let cap1 = ClusterCapabilities {
            fast_sync: false,
            bos_sink_guard: false,
            ..cap0
        };
        let t1 = std::thread::spawn(move || negotiate_startup_capabilities_with_local(&g1, &cap1));
        let d0 = negotiate_startup_capabilities_with_local(&g0, &cap0).unwrap();
        let d1 = t1.join().unwrap().unwrap();
        assert_eq!(d0, d1);
        assert!(d0.any_downgraded());
        assert!(d0.fast_sync_downgraded);
        assert!(!d0.ced_prefill_downgraded);
        assert!(d0.bos_sink_guard_downgraded);
        assert!(!d0.agreed.fast_sync);
        assert!(d0.agreed.ced_prefill);
        assert!(!d0.agreed.bos_sink_guard);

        // 3. Hard-fail on mismatched model dimensions
        let (g0, g1) = InProcessGroup::pair();
        let bad_cap1 = ClusterCapabilities {
            num_layers: 61,
            ..cap0
        };
        let t1 =
            std::thread::spawn(move || negotiate_startup_capabilities_with_local(&g1, &bad_cap1));
        let err0 = negotiate_startup_capabilities_with_local(&g0, &cap0).unwrap_err();
        let err1 = t1.join().unwrap().unwrap_err();
        assert!(err0.to_string().contains("num_layers"));
        assert!(err1.to_string().contains("num_layers"));
    }
}
