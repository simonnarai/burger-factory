//! `bf serve` — OpenAI/Anthropic/oMLX-compatible HTTP server backed by the
//! DeepSeek-V4.1 inference engine.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use bf_engine::{
    DEFAULT_PREFIX_CACHE_MB, DeepSeekV41Runner, FinishReason, GenerationStats,
    InferenceEngine, PreparedImageCache, RequestId, SamplingParams,
    SchedulerConfig, SpecConfig, prepare_multimodal_prompt_cached,
};
use bf_metal::Device;
use bf_models::deepseek_v41::{DeepSeekV41Model, DistributedContext};
use bf_models::nemotron::{TranscribeOptions, TranscribeOutput, TranscribeTask};
use bf_offload::ResidencyProfile;
use bf_rdma::ClusterConfig;
use bf_server::{
    AppState, AudioSegment, AudioTranscriptionRequest, AudioTranscriptionResult, AudioWord,
    AuthConfig, EnginePoolHealth, GenerationParams, InferenceBackend, MockBackend, ModelInfo,
    ModelLifecycleResponse, ModelStatusEntry, ServerActivity, ServerHealth, ServerStatus,
    TokenEvent, TokenStream, build_router,
};
use bf_tokenizer::BfTokenizer;
use bf_tokenizer::chat_template::lookup_prompt_spans;
use bf_tokenizer::vision::VisionPreprocessConfig;
use bf_weights::DeepSeekV41Config;
use clap::Args;
use futures::future::BoxFuture;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::GIB;
use crate::coresident::{CoresidentManager, discover_guest_models};
use crate::generate::{
    resolve_spec_enabled, save_residency_profile_if_used, warm_experts_if_configured,
};
use crate::residency;
use crate::shutdown::{ShutdownHandle, install_shutdown_handlers_from_env};
use crate::telemetry::LiveTelemetry;
use crate::worker::{
    TransportArg, apply_agreed_cluster_capabilities, negotiate_startup_capabilities,
    parse_rdma_devices, sync_shard_config,
};

/// CLI arguments for `bf serve`.
#[derive(Args, Debug, Clone)]
pub(crate) struct ServeArgs {
    /// Path to a DeepSeek-V4.1-Flash checkpoint directory.
    #[arg(long)]
    pub(crate) model: Option<PathBuf>,
    /// Public model id (default: basename of `--model`).
    #[arg(long)]
    pub(crate) model_id: Option<String>,
    /// Bind host.
    #[arg(long, default_value = "127.0.0.1")]
    pub(crate) host: String,
    /// Bind port (default 8001, side-by-side with oMLX on 8000).
    #[arg(long, default_value_t = 8001)]
    pub(crate) port: u16,
    /// Explicit API key (default: oMLX key discovery).
    #[arg(long)]
    pub(crate) api_key: Option<String>,
    /// Disable API key authentication.
    #[arg(long)]
    pub(crate) no_auth: bool,
    /// Expert residency fraction in 0.0..=1.0 (default: auto from UMA budget).
    #[arg(long)]
    pub(crate) residency: Option<f64>,
    /// Maximum sequence length budget (up to 1048576).
    #[arg(long, default_value_t = 32768)]
    pub(crate) max_seq_len: usize,
    /// Enable speculative decoding (default: auto when DSpark weights exist).
    #[arg(long, conflicts_with = "no_spec")]
    pub(crate) spec: bool,
    /// Disable speculative decoding.
    #[arg(long, conflicts_with = "spec")]
    pub(crate) no_spec: bool,
    /// Serve the mock backend for zero-VRAM HTTP/SSE testing.
    #[arg(long)]
    pub(crate) mock: bool,
    /// Node rank in a distributed cluster (must be 0 for `bf serve`).
    #[arg(long, default_value_t = 0)]
    pub(crate) rank: usize,
    /// Total number of nodes in the cluster (`1` = single-node, `> 1` = distributed TP+EP).
    #[arg(long, default_value_t = 1)]
    pub(crate) world_size: usize,
    /// Coordinator TCP bind address (HOST:PORT); required when `--world-size > 1`.
    #[arg(long)]
    pub(crate) coordinator_addr: Option<String>,
    /// Optional comma-separated RDMA devices (e.g. `rdma_en2,rdma_en3`).
    #[arg(long)]
    pub(crate) rdma_devices: Option<String>,
    /// Distributed collective transport (`auto`, `rdma`, or `tcp`).
    #[arg(long, value_enum, default_value_t = TransportArg::Auto)]
    pub(crate) transport: TransportArg,
    /// Directory scanned for co-resident guest models (e.g. Nemotron STT checkpoints).
    /// Defaults to the parent directory of `--model`.
    #[arg(long)]
    pub(crate) models_dir: Option<PathBuf>,
    /// Optional GiB override of primary-model offloaded expert memory to lend
    /// per co-resident guest model (default: dynamic per-model sizing from
    /// safetensors size; env: `BF_GUEST_LEND_GB`, legacy fallback:
    /// `BF_NEMOTRON_LEND_GB`).
    #[arg(long, alias = "nemotron-lend-gb")]
    pub(crate) guest_lend_gb: Option<f64>,
}

/// Configuration for constructing an [`EngineBackend`].
#[derive(Debug, Clone)]
pub(crate) struct EngineBackendConfig {
    pub(crate) model_dir: PathBuf,
    pub(crate) model_id: String,
    pub(crate) models_dir: Option<PathBuf>,
    pub(crate) guest_lend_override_bytes: Option<u64>,
    pub(crate) residency: Option<f64>,
    pub(crate) max_seq_len: usize,
    pub(crate) spec_enabled: bool,
    pub(crate) residency_keepalive: ResidencyKeepaliveConfig,
    pub(crate) cluster: Option<ClusterConfig>,
}

fn validate_serve_args(args: &ServeArgs) -> Result<()> {
    if args.max_seq_len == 0 || args.max_seq_len > 1_048_576 {
        bail!(
            "--max-seq-len must be in 1..=1048576, got {}",
            args.max_seq_len
        );
    }
    if let Some(fraction) = args.residency {
        residency::validate_residency_fraction(fraction)?;
    }
    if let Some(lend_gb) = args.guest_lend_gb {
        if !lend_gb.is_finite() || lend_gb < 0.0 {
            bail!("--guest-lend-gb must be finite and >= 0.0, got {lend_gb}");
        }
    }
    if args.world_size == 0 {
        bail!("--world-size must be >= 1, got 0");
    }
    if args.world_size == 1 {
        if args.rank != 0 {
            bail!("--rank must be 0 when --world-size is 1 (got {})", args.rank);
        }
    } else {
        if args.rank != 0 {
            bail!(
                "bf serve runs as rank 0 coordinator (got --rank {}); \
                 start worker ranks with `bf worker --rank {} --world-size {} --coordinator-addr <HOST:PORT>`",
                args.rank,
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
            bail!("--coordinator-addr <HOST:PORT> is required when --world-size > 1");
        }
        if args.mock {
            bail!("--mock cannot be combined with --world-size > 1");
        }
    }
    if !args.mock && args.model.is_none() {
        bail!("--model <DIR> is required unless --mock is set");
    }
    Ok(())
}

const LONG_CONTEXT_PREFIX_CACHE_MIN_SEQ_LEN: usize = 262_144;
const LONG_CONTEXT_PREFIX_CACHE_MB: usize = 2048;
const DEFAULT_RESIDENCY_KEEPALIVE_MS: u64 = 1_500;
const MIN_RESIDENCY_KEEPALIVE_MS: u64 = 250;
const MAX_RESIDENCY_KEEPALIVE_MS: u64 = 30_000;
const DEFAULT_RESIDENCY_KEEPALIVE_IDLE_SECS: u64 = 600;
const DEFAULT_PEER_HEARTBEAT_SECS: u64 = 30;
const PEER_HEARTBEAT_ENV: &str = "BF_PEER_HEARTBEAT_SECS";
const GUEST_LEND_GB_ENV: &str = "BF_GUEST_LEND_GB";
const LEGACY_NEMOTRON_LEND_GB_ENV: &str = "BF_NEMOTRON_LEND_GB";

/// Parse an optional per-guest expert lending override in bytes from CLI flag,
/// `BF_GUEST_LEND_GB`, or legacy fallback `BF_NEMOTRON_LEND_GB`.
/// Returns `Ok(None)` when unset so dynamic per-model sizing is used.
fn resolve_guest_lend_bytes_from(
    cli: Option<f64>,
    env_raw: Option<&str>,
    legacy_env_raw: Option<&str>,
) -> Result<Option<u64>> {
    let val = if let Some(v) = cli {
        v
    } else if let Some(raw) = env_raw.map(str::trim).filter(|s| !s.is_empty()) {
        raw.parse::<f64>()
            .with_context(|| format!("invalid {GUEST_LEND_GB_ENV} value: {raw:?}"))?
    } else if let Some(raw) = legacy_env_raw.map(str::trim).filter(|s| !s.is_empty()) {
        raw.parse::<f64>()
            .with_context(|| format!("invalid {LEGACY_NEMOTRON_LEND_GB_ENV} value: {raw:?}"))?
    } else {
        return Ok(None);
    };
    if !val.is_finite() || val < 0.0 {
        bail!("{GUEST_LEND_GB_ENV} / --guest-lend-gb must be finite and >= 0.0, got {val}");
    }
    Ok(Some((val * GIB).round() as u64))
}

fn resolve_guest_lend_bytes(cli: Option<f64>) -> Result<Option<u64>> {
    let env_raw = std::env::var(GUEST_LEND_GB_ENV).ok();
    let legacy_raw = std::env::var(LEGACY_NEMOTRON_LEND_GB_ENV).ok();
    resolve_guest_lend_bytes_from(cli, env_raw.as_deref(), legacy_raw.as_deref())
}

fn resolve_models_dir(args: &ServeArgs) -> Option<PathBuf> {
    if let Some(dir) = args.models_dir.as_ref() {
        return Some(dir.clone());
    }
    args.model
        .as_ref()
        .and_then(|p| p.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
}

/// Parse `BF_PEER_HEARTBEAT_SECS` (`30` default, `0` disables idle peer pings).
fn parse_peer_heartbeat_secs(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_PEER_HEARTBEAT_SECS)
}

/// Resolve the distributed idle peer heartbeat interval from `BF_PEER_HEARTBEAT_SECS`.
fn resolve_peer_heartbeat_secs() -> u64 {
    let raw = std::env::var(PEER_HEARTBEAT_ENV).ok();
    parse_peer_heartbeat_secs(raw.as_deref())
}

/// Idle GPU residency keepalive settings for `bf serve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidencyKeepaliveConfig {
    /// Interval between keepalive touches in milliseconds (`0` disables).
    pub(crate) interval_ms: u64,
    /// Stop touching after this many seconds without real activity (`0` keeps
    /// the residency set alive indefinitely while the server runs).
    pub(crate) idle_timeout_secs: u64,
}

/// Resolve residency keepalive settings from the environment.
///
/// - `BF_RESIDENCY_KEEPALIVE_MS`: default `1500` ms; `0` disables keepalive;
///   nonzero values are clamped to `[250, 30_000]`.
/// - `BF_RESIDENCY_KEEPALIVE_IDLE_SECS`: default `600` s; `0` keeps the
///   residency set alive indefinitely while the server runs.
fn resolve_residency_keepalive_config() -> ResidencyKeepaliveConfig {
    let interval_ms = std::env::var("BF_RESIDENCY_KEEPALIVE_MS").ok();
    let idle_timeout_secs = std::env::var("BF_RESIDENCY_KEEPALIVE_IDLE_SECS").ok();
    resolve_residency_keepalive_config_from(
        interval_ms.as_deref(),
        idle_timeout_secs.as_deref(),
    )
}

fn resolve_residency_keepalive_config_from(
    interval_ms_env: Option<&str>,
    idle_timeout_secs_env: Option<&str>,
) -> ResidencyKeepaliveConfig {
    let interval_ms = match interval_ms_env
        .and_then(|raw| raw.trim().parse::<u64>().ok())
    {
        Some(0) => 0,
        Some(ms) => ms.clamp(MIN_RESIDENCY_KEEPALIVE_MS, MAX_RESIDENCY_KEEPALIVE_MS),
        None => DEFAULT_RESIDENCY_KEEPALIVE_MS,
    };
    let idle_timeout_secs = idle_timeout_secs_env
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_RESIDENCY_KEEPALIVE_IDLE_SECS);
    ResidencyKeepaliveConfig {
        interval_ms,
        idle_timeout_secs,
    }
}

/// Resolve the default prefix-cache budget in MiB for `max_seq_len`.
///
/// An explicit `BF_PREFIX_CACHE_MB` environment override always wins. When it
/// is unset, contexts of 256K tokens or more default to 2 GiB so two concurrent
/// 500K-1M agents fit without thrashing.
fn default_prefix_cache_mb(max_seq_len: usize, env_override: bool) -> usize {
    if !env_override && max_seq_len >= LONG_CONTEXT_PREFIX_CACHE_MIN_SEQ_LEN {
        LONG_CONTEXT_PREFIX_CACHE_MB
    } else {
        DEFAULT_PREFIX_CACHE_MB
    }
}

fn default_model_id(model_dir: &Path) -> String {
    model_dir
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("model")
        .to_string()
}

fn resolve_model_id(args: &ServeArgs) -> String {
    if let Some(id) = args
        .model_id
        .as_ref()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        return id.to_string();
    }
    if let Some(dir) = args.model.as_ref() {
        return default_model_id(dir);
    }
    "DeepSeek-V4.1-Flash".to_string()
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_matches(['[', ']']);
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Run `bf serve` with a fresh multi-threaded Tokio runtime.
pub(crate) fn run_blocking(args: ServeArgs) -> Result<()> {
    validate_serve_args(&args)?;
    let shutdown = install_shutdown_handlers_from_env();
    let result = {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .context("failed to build Tokio runtime")?;
        runtime.block_on(run(args, shutdown.clone()))
    };
    // Disarm the SIGALRM hard-exit watchdog only after the Tokio runtime,
    // axum router, `EngineBackend`, `DeepSeekV41Runner`, Metal residency sets,
    // and RDMA group have all been dropped cleanly.
    shutdown.disarm_alarm();
    result
}

async fn run(args: ServeArgs, shutdown: ShutdownHandle) -> Result<()> {
    validate_serve_args(&args)?;
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let auth = if args.no_auth {
        AuthConfig::none()
    } else if let Some(key) = args.api_key.clone() {
        AuthConfig::new(Some(key))
    } else {
        AuthConfig::from_omlx_default()
    };
    let model_id = resolve_model_id(&args);
    let keepalive_config = resolve_residency_keepalive_config();
    let peer_heartbeat_secs = resolve_peer_heartbeat_secs();

    let mut engine_backend: Option<EngineBackend> = None;
    let backend: Arc<dyn InferenceBackend> = if args.mock {
        let mock = MockBackend::new();
        if model_id != "DeepSeek-V4.1-Flash" {
            mock.add_model(
                model_id.clone(),
                true,
                142.5,
                Some(0.86),
                args.max_seq_len,
            );
        }
        Arc::new(mock)
    } else {
        let model_dir = args
            .model
            .clone()
            .ok_or_else(|| anyhow!("--model <DIR> is required unless --mock is set"))?;
        let spec_enabled = resolve_spec_enabled(args.spec, args.no_spec, Some(&model_dir));
        let cluster = if args.world_size > 1 {
            Some(ClusterConfig {
                rank: args.rank,
                world_size: args.world_size,
                coordinator_addr: args
                    .coordinator_addr
                    .clone()
                    .unwrap_or_default(),
                rdma_devices: parse_rdma_devices(args.rdma_devices.as_deref()),
                transport: args.transport.into(),
                connect_timeout_secs: 60,
            })
        } else {
            None
        };
        let models_dir = resolve_models_dir(&args);
        let guest_lend_override_bytes = resolve_guest_lend_bytes(args.guest_lend_gb)?;
        let config = EngineBackendConfig {
            model_dir,
            model_id: model_id.clone(),
            models_dir,
            guest_lend_override_bytes,
            residency: args.residency,
            max_seq_len: args.max_seq_len,
            spec_enabled,
            residency_keepalive: keepalive_config,
            cluster,
        };
        let loaded = EngineBackend::load(config, shutdown.clone()).await?;
        engine_backend = Some(loaded.clone());
        Arc::new(loaded)
    };

    if shutdown.is_requested() {
        eprintln!("[serve] shutdown signal received during startup; releasing GPU residency cleanly");
        drop(backend);
        drop(engine_backend);
        return Ok(());
    }

    let keepalive_task = if !args.mock && keepalive_config.interval_ms > 0 {
        engine_backend.as_ref().map(|backend| {
            spawn_residency_keepalive(
                backend.command_sender(),
                keepalive_config.interval_ms,
            )
        })
    } else {
        None
    };

    let peer_heartbeat_task = if !args.mock && args.world_size > 1 && peer_heartbeat_secs > 0 {
        engine_backend.as_ref().map(|backend| {
            spawn_peer_heartbeat(
                backend.command_sender(),
                backend.idle_lock(),
                backend.active_requests_counter(),
                peer_heartbeat_secs,
                shutdown.clone(),
            )
        })
    } else {
        None
    };

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("failed to bind bf-server on {addr}"))?;

    if auth.api_key.is_none() && !is_loopback_host(&args.host) {
        tracing::warn!(
            host = %args.host,
            port = args.port,
            "bf-server bound to non-loopback address without API key authentication"
        );
        eprintln!(
            "[serve] WARNING: listening on {}:{} without API key authentication! Pass --api-key, set BF_API_KEY, or bind to 127.0.0.1.",
            args.host, args.port
        );
    }

    tracing::info!(
        host = %args.host,
        port = args.port,
        auth_enabled = auth.api_key.is_some(),
        "Burger Factory bf-server listening"
    );
    eprintln!(
        "[serve] Burger Factory listening on http://{}:{} (mock={}, auth={}, model={}, shutdown_timeout={}s{})",
        args.host,
        args.port,
        args.mock,
        auth.api_key.is_some(),
        model_id,
        shutdown.alarm_secs(),
        if args.world_size > 1 {
            format!(", peer_heartbeat={}s", peer_heartbeat_secs)
        } else {
            String::new()
        },
    );

    let app = build_router(AppState { backend, auth });
    let shutdown_for_server = shutdown.clone();
    let engine_for_shutdown = engine_backend.clone();
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_for_server.notified().await;
            eprintln!(
                "[serve] shutdown signal received; draining connections and releasing Metal residency"
            );
            if let Some(backend) = engine_for_shutdown.as_ref() {
                let _ = tokio::time::timeout(
                    Duration::from_secs(2),
                    save_backend_profile(Some(backend)),
                )
                .await;
                backend.cancel_all();
            }
        })
        .await
        .context("bf-server exited with error");

    if let Some(handle) = keepalive_task {
        handle.abort();
        let _ = handle.await;
    }
    if let Some(handle) = peer_heartbeat_task {
        handle.abort();
        let _ = handle.await;
    }
    if !shutdown.is_requested() {
        save_backend_profile(engine_backend.as_ref()).await;
    }
    // Explicitly drop `engine_backend` after axum has dropped `AppState` so
    // `EngineInner::drop` synchronously joins `bf-engine-worker`, broadcasts
    // `StepCommand::Shutdown`, drops Metal residency sets, and releases `RdmaGroup`.
    drop(engine_backend);
    result
}

/// Spawn the lightweight idle residency keepalive task. It ticks every
/// `interval_ms` and sends [`EngineCommand::Keepalive`] to the engine worker,
/// exiting cleanly once the worker receiver closes.
fn spawn_residency_keepalive(
    tx: mpsc::UnboundedSender<EngineCommand>,
    interval_ms: u64,
) -> tokio::task::JoinHandle<()> {
    let interval = Duration::from_millis(interval_ms.max(1));
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // The first `interval` tick completes immediately; skip it because
        // startup already touched the residency set right after warmup.
        ticker.tick().await;
        loop {
            ticker.tick().await;
            if tx.send(EngineCommand::Keepalive).is_err() {
                break;
            }
        }
    })
}

/// Spawn the low-frequency distributed idle peer liveness task (`world_size > 1`).
///
/// Only sends [`EngineCommand::PeerHeartbeat`] when `active_requests == 0` and
/// `idle_lock.try_lock()` succeeds, so it NEVER blocks or contends with an
/// active prefill/decode step.
fn spawn_peer_heartbeat(
    tx: mpsc::UnboundedSender<EngineCommand>,
    idle_lock: Arc<Mutex<()>>,
    active_requests: Arc<AtomicUsize>,
    interval_secs: u64,
    shutdown: ShutdownHandle,
) -> tokio::task::JoinHandle<()> {
    let interval = Duration::from_secs(interval_secs.max(1));
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Skip immediate startup tick.
        ticker.tick().await;
        let mut seq: u64 = 0;
        loop {
            tokio::select! {
                _ = shutdown.notified() => break,
                _ = ticker.tick() => {}
            }
            if shutdown.is_requested() {
                break;
            }
            if active_requests.load(Ordering::SeqCst) > 0 {
                continue;
            }
            let Ok(guard) = idle_lock.try_lock() else {
                // Runner is currently executing a step or load/unload; skip
                // this tick without blocking or contending.
                continue;
            };
            drop(guard);
            seq = seq.wrapping_add(1);
            if tx.send(EngineCommand::PeerHeartbeat { seq }).is_err() {
                break;
            }
        }
    })
}

async fn save_backend_profile(backend: Option<&EngineBackend>) {
    if !profile_save_enabled() {
        return;
    }
    let Some(backend) = backend else {
        return;
    };
    match backend.save_profile().await {
        Ok(Some(path)) => {
            eprintln!("[serve] saved residency profile to {}", path.display());
        }
        Ok(None) => {}
        Err(err) => {
            eprintln!("[serve] warning: failed to save residency profile: {err}");
        }
    }
}

fn profile_save_enabled() -> bool {
    std::env::var("BF_SAVE_PROFILE")
        .map(|v| v != "0")
        .unwrap_or(true)
}

// ---------------------------------------------------------------------------
// EngineBackend — dedicated single-threaded Metal engine worker
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct EngineStatus {
    model_id: String,
    model_path: String,
    created: u64,
    loaded: bool,
    base_memory_gb: f64,
    memory_gb: f64,
    base_residency: Option<f64>,
    residency: Option<f64>,
    context_length: usize,
    is_loading: bool,
    lent_gb: Option<f64>,
    ceiling_bytes: Option<u64>,
}

impl EngineStatus {
    fn to_entry(&self, active_requests: usize) -> ModelStatusEntry {
        ModelStatusEntry {
            id: self.model_id.clone(),
            loaded: self.loaded,
            model_path: Some(self.model_path.clone()),
            memory_gb: self.memory_gb,
            residency: self.residency,
            context_length: self.context_length,
            active_requests,
            engine_type: Some("vlm".to_string()),
            is_loading: self.is_loading,
            lent_gb: self.lent_gb,
        }
    }
}

enum EngineCommand {
    Generate {
        params: GenerationParams,
        tx: mpsc::UnboundedSender<TokenEvent>,
    },
    Load {
        model_id: String,
        respond: oneshot::Sender<Result<ModelLifecycleResponse>>,
    },
    Unload {
        model_id: String,
        respond: oneshot::Sender<Result<ModelLifecycleResponse>>,
    },
    LendExpertMemory {
        target_bytes: u64,
        respond: oneshot::Sender<Result<u64>>,
    },
    RestoreExpertMemory {
        bytes: u64,
        respond: oneshot::Sender<Result<u64>>,
    },
    SaveProfile {
        respond: oneshot::Sender<Result<Option<PathBuf>>>,
    },
    Keepalive,
    PeerHeartbeat {
        seq: u64,
    },
    CancelAll,
    Shutdown,
}

fn convert_transcribe_output(
    out: TranscribeOutput,
    include_top_level_words: bool,
) -> AudioTranscriptionResult {
    let mut all_words = Vec::new();
    let segments = out
        .segments
        .into_iter()
        .map(|seg| {
            let words = seg.words.map(|ws| {
                let converted: Vec<AudioWord> = ws
                    .into_iter()
                    .map(|w| AudioWord {
                        word: w.word,
                        start: w.start,
                        end: w.end,
                        probability: w.probability,
                        speaker: w.speaker,
                    })
                    .collect();
                if include_top_level_words {
                    all_words.extend(converted.iter().cloned());
                }
                converted
            });
            AudioSegment {
                start: seg.start,
                end: seg.end,
                text: seg.text,
                speaker: seg.speaker,
                words,
            }
        })
        .collect();
    let words = if include_top_level_words && !all_words.is_empty() {
        Some(all_words)
    } else {
        None
    };
    AudioTranscriptionResult {
        text: out.text,
        language: out.language,
        duration: Some(out.duration_secs),
        segments,
        words,
    }
}

struct EngineInner {
    tx: mpsc::UnboundedSender<EngineCommand>,
    status: Arc<RwLock<EngineStatus>>,
    tokenizer: Arc<Mutex<Option<BfTokenizer>>>,
    active_requests: Arc<AtomicUsize>,
    idle_lock: Arc<Mutex<()>>,
    guests: Arc<CoresidentManager>,
    telemetry: Arc<LiveTelemetry>,
    started_at: Instant,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        let _ = self.tx.send(EngineCommand::Shutdown);
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

struct ActiveRequestGuard {
    counter: Arc<AtomicUsize>,
}

impl ActiveRequestGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self { counter }
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

struct ActiveStream {
    tx: mpsc::UnboundedSender<TokenEvent>,
    _guard: ActiveRequestGuard,
}

/// Concrete `bf-engine` adapter implementing [`bf_server::InferenceBackend`].
#[derive(Clone)]
pub(crate) struct EngineBackend {
    inner: Arc<EngineInner>,
}

impl EngineBackend {
    /// Spawn the dedicated engine worker thread and load the model once.
    pub(crate) async fn load(
        config: EngineBackendConfig,
        shutdown: ShutdownHandle,
    ) -> Result<Self> {
        let discovered_guests = config
            .models_dir
            .as_deref()
            .map(|dir| discover_guest_models(dir, config.guest_lend_override_bytes))
            .unwrap_or_default();
        let guests = Arc::new(CoresidentManager::new(discovered_guests));
        let descriptors = guests.list_descriptors();
        if !descriptors.is_empty() {
            let summary: Vec<String> = descriptors
                .iter()
                .map(|d| {
                    format!(
                        "{} (engine={}, weights={:.2} GiB, lend={:.2} GiB)",
                        d.id,
                        d.engine_type,
                        d.disk_weight_bytes as f64 / GIB,
                        d.estimated_lend_bytes as f64 / GIB,
                    )
                })
                .collect();
            eprintln!(
                "[serve] discovered {} co-resident guest model(s) in {}: {}",
                descriptors.len(),
                config
                    .models_dir
                    .as_deref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                summary.join(", "),
            );
        }

        let initial_ceiling_bytes = Device::system_default()
            .ok()
            .map(|dev| dev.info().recommended_max_working_set_bytes);
        let status = Arc::new(RwLock::new(EngineStatus {
            model_id: config.model_id.clone(),
            model_path: config.model_dir.display().to_string(),
            created: now_unix_secs(),
            loaded: false,
            base_memory_gb: 0.0,
            memory_gb: 0.0,
            base_residency: None,
            residency: None,
            context_length: config.max_seq_len,
            is_loading: false,
            lent_gb: None,
            ceiling_bytes: initial_ceiling_bytes,
        }));
        let tokenizer = Arc::new(Mutex::new(None));
        let active_requests = Arc::new(AtomicUsize::new(0));
        let idle_lock = Arc::new(Mutex::new(()));
        let telemetry = Arc::new(LiveTelemetry::new());
        let (tx, rx) = mpsc::unbounded_channel();

        let worker_status = status.clone();
        let worker_tokenizer = tokenizer.clone();
        let worker_active = active_requests.clone();
        let worker_idle_lock = idle_lock.clone();
        let worker_telemetry = telemetry.clone();
        let worker_config = config.clone();
        let handle = std::thread::Builder::new()
            .name("bf-engine-worker".to_string())
            .spawn(move || {
                let state = WorkerState::new(
                    worker_config,
                    worker_status,
                    worker_tokenizer,
                    worker_active,
                    worker_idle_lock,
                    worker_telemetry,
                    shutdown,
                );
                run_worker_loop(state, rx);
            })
            .context("failed to spawn engine worker thread")?;

        let backend = Self {
            inner: Arc::new(EngineInner {
                tx,
                status,
                tokenizer,
                active_requests,
                idle_lock,
                guests,
                telemetry,
                started_at: Instant::now(),
                worker: Mutex::new(Some(handle)),
            }),
        };
        let model_id = config.model_id.clone();
        let _ = backend.load_primary_inner(&model_id).await?;
        Ok(backend)
    }

    async fn load_primary_inner(&self, model_id: &str) -> Result<ModelLifecycleResponse> {
        let (respond, response) = oneshot::channel();
        self.inner
            .tx
            .send(EngineCommand::Load {
                model_id: model_id.to_string(),
                respond,
            })
            .map_err(|_| anyhow!("engine worker stopped"))?;
        response
            .await
            .map_err(|_| anyhow!("engine worker dropped load response"))?
    }

    async fn unload_primary_inner(&self, model_id: &str) -> Result<ModelLifecycleResponse> {
        let (respond, response) = oneshot::channel();
        self.inner
            .tx
            .send(EngineCommand::Unload {
                model_id: model_id.to_string(),
                respond,
            })
            .map_err(|_| anyhow!("engine worker stopped"))?;
        response
            .await
            .map_err(|_| anyhow!("engine worker dropped unload response"))?
    }

    async fn lend_expert_memory(&self, target_bytes: u64) -> Result<u64> {
        let (respond, response) = oneshot::channel();
        self.inner
            .tx
            .send(EngineCommand::LendExpertMemory {
                target_bytes,
                respond,
            })
            .map_err(|_| anyhow!("engine worker stopped"))?;
        response
            .await
            .map_err(|_| anyhow!("engine worker dropped lend response"))?
    }

    async fn restore_expert_memory(&self, bytes: u64) -> Result<u64> {
        let (respond, response) = oneshot::channel();
        self.inner
            .tx
            .send(EngineCommand::RestoreExpertMemory { bytes, respond })
            .map_err(|_| anyhow!("engine worker stopped"))?;
        response
            .await
            .map_err(|_| anyhow!("engine worker dropped restore response"))?
    }

    fn is_primary_model(&self, model_id: &str) -> bool {
        self.inner
            .status
            .read()
            .map(|s| s.model_id == model_id)
            .unwrap_or(false)
    }

    fn resolve_stt_model_id(&self, requested: &str) -> Result<String> {
        let trimmed = requested.trim();
        if !trimmed.is_empty() {
            if self.is_primary_model(trimmed) {
                bail!("invalid request: '{trimmed}' is not an audio STT model");
            }
            if let Some(desc) = self.inner.guests.descriptor(trimmed) {
                if desc.engine_type == "audio_stt" {
                    return Ok(trimmed.to_string());
                }
                bail!(
                    "invalid request: '{trimmed}' (engine_type={}) is not an audio STT model",
                    desc.engine_type
                );
            }
            bail!("model not found: {trimmed}");
        }
        self.inner.guests.find_default_stt_id().ok_or_else(|| {
            anyhow!(
                "invalid request: 'model' is required when zero or multiple STT models are discovered"
            )
        })
    }

    async fn load_guest_model(&self, model_id: &str) -> Result<ModelLifecycleResponse> {
        self.inner
            .guests
            .load_guest(
                model_id,
                |target_bytes| self.lend_expert_memory(target_bytes),
                |bytes| self.restore_expert_memory(bytes),
            )
            .await
    }

    async fn unload_guest_model(&self, model_id: &str) -> Result<ModelLifecycleResponse> {
        self.inner
            .guests
            .unload_guest(model_id, |bytes| self.restore_expert_memory(bytes))
            .await
    }

    async fn save_profile(&self) -> Result<Option<PathBuf>> {
        let (respond, response) = oneshot::channel();
        self.inner
            .tx
            .send(EngineCommand::SaveProfile { respond })
            .map_err(|_| anyhow!("engine worker stopped"))?;
        response
            .await
            .map_err(|_| anyhow!("engine worker dropped save-profile response"))?
    }

    fn model_info(&self) -> Result<ModelInfo> {
        let status = self
            .inner
            .status
            .read()
            .map_err(|_| anyhow!("engine status lock poisoned"))?;
        Ok(ModelInfo::new(
            status.model_id.clone(),
            status.created,
            "burger_factory",
        ))
    }

    fn command_sender(&self) -> mpsc::UnboundedSender<EngineCommand> {
        self.inner.tx.clone()
    }

    fn idle_lock(&self) -> Arc<Mutex<()>> {
        self.inner.idle_lock.clone()
    }

    fn active_requests_counter(&self) -> Arc<AtomicUsize> {
        self.inner.active_requests.clone()
    }

    fn cancel_all(&self) {
        let _ = self.inner.tx.send(EngineCommand::CancelAll);
    }
}

impl InferenceBackend for EngineBackend {
    fn generate(&self, req: GenerationParams) -> BoxFuture<'_, Result<TokenStream>> {
        let command_tx = self.inner.tx.clone();
        Box::pin(async move {
            let (tx, rx) = mpsc::unbounded_channel();
            command_tx
                .send(EngineCommand::Generate { params: req, tx })
                .map_err(|_| anyhow!("engine worker stopped"))?;
            let stream = UnboundedReceiverStream::new(rx);
            Ok(Box::pin(stream) as TokenStream)
        })
    }

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<ModelInfo>>> {
        Box::pin(async move {
            let mut models = vec![self.model_info()?];
            let created = self.inner.guests.created();
            for desc in self.inner.guests.list_descriptors() {
                models.push(ModelInfo::new(desc.id, created, "burger_factory"));
            }
            Ok(models)
        })
    }

    fn models_status(&self) -> BoxFuture<'_, Result<Vec<ModelStatusEntry>>> {
        Box::pin(async move {
            let active = self.inner.active_requests.load(Ordering::SeqCst);
            let mut entries = {
                let status = self
                    .inner
                    .status
                    .read()
                    .map_err(|_| anyhow!("engine status lock poisoned"))?;
                vec![status.to_entry(active)]
            };
            entries.extend(self.inner.guests.status_entries());
            Ok(entries)
        })
    }

    fn load_model(&self, model_id: &str) -> BoxFuture<'_, Result<ModelStatusEntry>> {
        let model_id = model_id.to_string();
        Box::pin(async move {
            let lifecycle = self.load_model_lifecycle(&model_id).await?;
            let entries = self.models_status().await?;
            entries
                .into_iter()
                .find(|entry| entry.id == lifecycle.model_id)
                .ok_or_else(|| anyhow!("model not found: {model_id}"))
        })
    }

    fn unload_model(&self, model_id: &str) -> BoxFuture<'_, Result<()>> {
        let model_id = model_id.to_string();
        Box::pin(async move {
            let _ = self.unload_model_lifecycle(&model_id).await?;
            Ok(())
        })
    }

    fn load_model_lifecycle(
        &self,
        model_id: &str,
    ) -> BoxFuture<'_, Result<ModelLifecycleResponse>> {
        let model_id = model_id.to_string();
        Box::pin(async move {
            if self.inner.guests.contains(&model_id) {
                self.load_guest_model(&model_id).await
            } else if self.is_primary_model(&model_id) {
                self.load_primary_inner(&model_id).await
            } else {
                Err(anyhow!("model not found: {model_id}"))
            }
        })
    }

    fn unload_model_lifecycle(
        &self,
        model_id: &str,
    ) -> BoxFuture<'_, Result<ModelLifecycleResponse>> {
        let model_id = model_id.to_string();
        Box::pin(async move {
            if self.inner.guests.contains(&model_id) {
                self.unload_guest_model(&model_id).await
            } else if self.is_primary_model(&model_id) {
                self.unload_primary_inner(&model_id).await
            } else {
                Err(anyhow!("model not found: {model_id}"))
            }
        })
    }

    fn transcribe_audio(
        &self,
        req: AudioTranscriptionRequest,
    ) -> BoxFuture<'_, Result<AudioTranscriptionResult>> {
        Box::pin(async move {
            let model_id = self.resolve_stt_model_id(&req.model)?;
            let (model, use_guard, active_guard) = self
                .inner
                .guests
                .acquire_or_load_guest(
                    &model_id,
                    |target_bytes| self.lend_expert_memory(target_bytes),
                    |bytes| self.restore_expert_memory(bytes),
                )
                .await?;
            if model.as_nemotron_stt().is_none() {
                bail!(
                    "invalid request: '{}' (engine_type={}) is not a Nemotron STT model",
                    model.model_id(),
                    model.engine_type()
                );
            }

            let diarize = req.response_format == "diarized_json";
            let include_top_level_words = req.word_timestamps;
            let opts = TranscribeOptions {
                task: if diarize {
                    TranscribeTask::Saa
                } else {
                    TranscribeTask::Asr
                },
                // Pass OpenAI `prompt` as NeMo `hotwords` (appended as
                // `Contextual vocabulary: ...` in the user turn) so proper-name
                // biasing preserves `<spk:N>` speaker tags during diarization.
                prompt: None,
                system_prompt: None,
                hotwords: req.prompt,
                language: req.language,
                max_tokens: req.max_tokens.unwrap_or(16_384),
                temperature: req.temperature.unwrap_or(0.0),
                word_timestamps: req.word_timestamps,
                diarize,
                ..TranscribeOptions::default()
            };
            let audio_bytes = req.audio_bytes;
            let filename = req.filename;

            let output = tokio::task::spawn_blocking(move || {
                let _hold_use = use_guard;
                let _hold_active = active_guard;
                let runner = model.as_nemotron_stt().ok_or_else(|| {
                    anyhow!("model '{model_id}' is not a Nemotron STT model")
                })?;
                runner.transcribe_audio_bytes(&audio_bytes, filename.as_deref(), &opts)
            })
            .await
            .map_err(|err| anyhow!("transcription task panicked: {err}"))??;

            Ok(convert_transcribe_output(output, include_top_level_words))
        })
    }

    fn health(&self) -> BoxFuture<'_, Result<ServerHealth>> {
        Box::pin(async move {
            let (mut loaded_models, primary_loading, primary_mem_bytes, ceiling_bytes) = {
                let status = self
                    .inner
                    .status
                    .read()
                    .map_err(|_| anyhow!("engine status lock poisoned"))?;
                let loaded = if status.loaded {
                    vec![status.model_id.clone()]
                } else {
                    Vec::new()
                };
                let mem_bytes = if status.loaded {
                    (status.memory_gb.max(0.0) * GIB).round() as u64
                } else {
                    0
                };
                (loaded, usize::from(status.is_loading), mem_bytes, status.ceiling_bytes)
            };
            loaded_models.extend(self.inner.guests.loaded_model_ids());
            let active_requests = self
                .inner
                .active_requests
                .load(Ordering::SeqCst)
                .saturating_add(self.inner.guests.active_requests());
            let models_loading =
                primary_loading.saturating_add(self.inner.guests.loading_count());
            let model_memory_bytes =
                primary_mem_bytes.saturating_add(self.inner.guests.loaded_memory_bytes());
            let engine_pool = Some(EnginePoolHealth {
                loaded_count: loaded_models.len(),
                final_ceiling: ceiling_bytes,
                current_model_memory: model_memory_bytes,
            });
            Ok(ServerHealth {
                status: "ok".to_string(),
                engine: "burger_factory".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                uptime_secs: self.inner.started_at.elapsed().as_secs(),
                loaded_models,
                active_requests,
                models_loading,
                ceiling_bytes,
                model_memory_bytes,
                engine_pool,
            })
        })
    }

    fn server_status(&self) -> BoxFuture<'_, Result<ServerStatus>> {
        Box::pin(async move {
            let (
                mut loaded_models,
                default_model,
                primary_loading,
                primary_mem_bytes,
                ceiling_bytes,
                context_length,
                residency,
                lent_bytes,
            ) = {
                let status = self
                    .inner
                    .status
                    .read()
                    .map_err(|_| anyhow!("engine status lock poisoned"))?;
                let loaded = if status.loaded {
                    vec![status.model_id.clone()]
                } else {
                    Vec::new()
                };
                let mem_bytes = if status.loaded {
                    (status.memory_gb.max(0.0) * GIB).round() as u64
                } else {
                    0
                };
                let lent_bytes = status
                    .lent_gb
                    .map(|gb| (gb.max(0.0) * GIB).round() as u64)
                    .unwrap_or(0);
                (
                    loaded,
                    Some(status.model_id.clone()),
                    usize::from(status.is_loading),
                    mem_bytes,
                    status.ceiling_bytes,
                    status.context_length,
                    status.residency,
                    lent_bytes,
                )
            };
            loaded_models.extend(self.inner.guests.loaded_model_ids());
            let active_requests = self
                .inner
                .active_requests
                .load(Ordering::SeqCst)
                .saturating_add(self.inner.guests.active_requests());
            let models_loading =
                primary_loading.saturating_add(self.inner.guests.loading_count());
            let model_memory_used =
                primary_mem_bytes.saturating_add(self.inner.guests.loaded_memory_bytes());
            let uptime = self.inner.started_at.elapsed().as_secs();
            let summary = self.inner.telemetry.session_summary();
            Ok(ServerStatus {
                status: "ok".to_string(),
                engine: "burger_factory".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                uptime_seconds: uptime,
                uptime_secs: uptime,
                loaded_models,
                default_model,
                active_requests,
                models_loading,
                model_memory_used,
                model_memory_max: ceiling_bytes,
                avg_generation_tps: summary.avg_generation_tps,
                avg_prefill_tps: summary.avg_prefill_tps,
                last_generation_tps: summary.last_generation_tps,
                last_prefill_tps: summary.last_prefill_tps,
                total_requests: summary.total_requests,
                total_prompt_tokens: summary.total_prompt_tokens,
                total_cached_tokens: summary.total_cached_tokens,
                total_new_prompt_tokens: summary.total_new_prompt_tokens,
                total_completion_tokens: summary.total_completion_tokens,
                prefix_cache_hit_rate: summary.prefix_cache_hit_rate,
                spec_tok_per_cycle: summary.spec_tok_per_cycle,
                spec_accept_rate: summary.spec_accept_rate,
                context_length,
                residency,
                lent_bytes,
            })
        })
    }

    fn activity(&self) -> BoxFuture<'_, Result<ServerActivity>> {
        Box::pin(async move {
            let (primary_id, primary_loaded) = {
                let status = self
                    .inner
                    .status
                    .read()
                    .map_err(|_| anyhow!("engine status lock poisoned"))?;
                (status.model_id.clone(), status.loaded)
            };
            let guest_ids = self.inner.guests.loaded_model_ids();
            Ok(self
                .inner
                .telemetry
                .activity_snapshot(&primary_id, primary_loaded, &guest_ids))
        })
    }

    fn tokenize(
        &self,
        model_id: &str,
        text: &str,
        add_special_tokens: bool,
    ) -> BoxFuture<'_, Result<Vec<u32>>> {
        let model_id = model_id.to_string();
        let text = text.to_string();
        Box::pin(async move {
            {
                let status = self
                    .inner
                    .status
                    .read()
                    .map_err(|_| anyhow!("engine status lock poisoned"))?;
                if !model_id.is_empty() && model_id != status.model_id {
                    bail!("model not found: {model_id}");
                }
            }
            let tokenizer = self
                .inner
                .tokenizer
                .lock()
                .map_err(|_| anyhow!("engine tokenizer lock poisoned"))?
                .clone();
            let Some(tokenizer) = tokenizer else {
                bail!("tokenizer not loaded");
            };
            tokenizer
                .encode(&text, add_special_tokens)
                .map_err(|e| anyhow!("tokenize error: {e}"))
        })
    }

    fn detokenize(&self, model_id: &str, tokens: &[u32]) -> BoxFuture<'_, Result<String>> {
        let model_id = model_id.to_string();
        let tokens = tokens.to_vec();
        Box::pin(async move {
            {
                let status = self
                    .inner
                    .status
                    .read()
                    .map_err(|_| anyhow!("engine status lock poisoned"))?;
                if !model_id.is_empty() && model_id != status.model_id {
                    bail!("model not found: {model_id}");
                }
            }
            let tokenizer = self
                .inner
                .tokenizer
                .lock()
                .map_err(|_| anyhow!("engine tokenizer lock poisoned"))?
                .clone();
            let Some(tokenizer) = tokenizer else {
                bail!("tokenizer not loaded");
            };
            tokenizer
                .decode(&tokens, false)
                .map_err(|e| anyhow!("detokenize error: {e}"))
        })
    }
}

struct WorkerState {
    model_dir: PathBuf,
    model_id: String,
    residency: Option<f64>,
    max_seq_len: usize,
    spec_enabled: bool,
    cluster: Option<ClusterConfig>,
    status: Arc<RwLock<EngineStatus>>,
    shared_tokenizer: Arc<Mutex<Option<BfTokenizer>>>,
    active_requests: Arc<AtomicUsize>,
    idle_lock: Arc<Mutex<()>>,
    telemetry: Arc<LiveTelemetry>,
    shutdown: ShutdownHandle,
    engine: Option<InferenceEngine<DeepSeekV41Runner>>,
    tokenizer: Option<BfTokenizer>,
    vision_preprocess: Option<VisionPreprocessConfig>,
    prepared_image_cache: PreparedImageCache,
    total_model_experts: usize,
    keepalive: ResidencyKeepaliveConfig,
    last_activity: Instant,
    last_keepalive: Instant,
}

impl WorkerState {
    fn new(
        config: EngineBackendConfig,
        status: Arc<RwLock<EngineStatus>>,
        shared_tokenizer: Arc<Mutex<Option<BfTokenizer>>>,
        active_requests: Arc<AtomicUsize>,
        idle_lock: Arc<Mutex<()>>,
        telemetry: Arc<LiveTelemetry>,
        shutdown: ShutdownHandle,
    ) -> Self {
        Self {
            model_dir: config.model_dir,
            model_id: config.model_id,
            residency: config.residency,
            max_seq_len: config.max_seq_len,
            spec_enabled: config.spec_enabled,
            cluster: config.cluster,
            status,
            shared_tokenizer,
            active_requests,
            idle_lock,
            telemetry,
            shutdown,
            engine: None,
            tokenizer: None,
            vision_preprocess: None,
            prepared_image_cache: PreparedImageCache::default(),
            total_model_experts: 0,
            keepalive: config.residency_keepalive,
            last_activity: Instant::now(),
            last_keepalive: Instant::now(),
        }
    }

    fn load(&mut self) -> Result<ModelLifecycleResponse> {
        if self.engine.is_some() {
            return Ok(ModelLifecycleResponse {
                status: "loaded".to_string(),
                model_id: self.model_id.clone(),
                message: format!("Already loaded: {}", self.model_id),
            });
        }
        if let Ok(mut status) = self.status.write() {
            status.is_loading = true;
        }
        struct LoadingReset<'a>(&'a RwLock<EngineStatus>);
        impl Drop for LoadingReset<'_> {
            fn drop(&mut self) {
                if let Ok(mut status) = self.0.write() {
                    status.is_loading = false;
                }
            }
        }
        let _loading_reset = LoadingReset(&self.status);

        let config = DeepSeekV41Config::from_model_dir(&self.model_dir).with_context(|| {
            format!(
                "failed to read config.json from {}",
                self.model_dir.display()
            )
        })?;
        let device = Device::system_default().map_err(|e| anyhow!("bf-metal error: {e}"))?;
        let info = device.info();
        let tokenizer = BfTokenizer::from_model_dir(&self.model_dir).with_context(|| {
            format!("failed to load tokenizer from {}", self.model_dir.display())
        })?;
        let vision_preprocess =
            bf_models::deepseek_v41::load_vision_preprocess_config(&self.model_dir)
                .with_context(|| {
                    format!(
                        "failed to read vision_config from {}",
                        self.model_dir.display()
                    )
                })?;
        let warm_experts = std::env::var("BF_WARM_EXPERTS")
            .map(|v| v != "0")
            .unwrap_or(true);
        let load_started = Instant::now();
        let (mut runner, memory_gb, residency_fraction, load_banner) =
            if let Some(cluster_cfg) = self.cluster.as_ref() {
                eprintln!(
                    "[serve] initializing distributed cluster rank {}/{} on {} (transport={:?}) ...",
                    cluster_cfg.rank,
                    cluster_cfg.world_size,
                    cluster_cfg.coordinator_addr,
                    cluster_cfg.transport
                );
                let group = bf_rdma::init_group(cluster_cfg)
                    .map_err(|e| anyhow!("failed to initialize distributed group: {e}"))?;
                let agreed_caps =
                    negotiate_startup_capabilities(&group, &config.text_config, &self.model_dir)?;
                let (shard, used_profile) =
                    sync_shard_config(&group, &config.text_config, &self.model_dir)?;
                let local_experts = shard.local_experts_for_layer(0).len();
                let total_experts = config.text_config.n_routed_experts;
                let backend_name = group.backend_name();
                let num_rails = group.num_rails();
                let world_size = group.world_size();
                if let Some(path) = used_profile.as_ref() {
                    eprintln!(
                        "[serve] using frequency-balanced snake-draft EP sharding from {}",
                        path.display()
                    );
                }
                let dist_ctx = DistributedContext::new(shard, group)?;
                eprintln!("[serve] loading sharded {} ...", self.model_dir.display());
                // All locally-owned experts stay 100% resident in UMA (no expert offloading).
                let mut runner = DeepSeekV41Runner::load_sharded(
                    &device,
                    &self.model_dir,
                    None,
                    Some(dist_ctx),
                )
                .with_context(|| {
                    format!(
                        "failed to load distributed DeepSeek-V4.1 model from {}",
                        self.model_dir.display()
                    )
                })?;
                apply_agreed_cluster_capabilities(runner.model_mut(), &agreed_caps);
                let local_vocab = runner.model().local_vocab;
                let vocab = config.text_config.vocab_size;
                let est_expert_bytes = bf_offload::ExpertLayout::new(
                    local_experts,
                    config.text_config.hidden_size,
                    config.text_config.moe_intermediate_size,
                    false,
                )
                .map(|l| {
                    (l.bytes_per_expert() as u64)
                        .saturating_mul(local_experts as u64)
                        .saturating_mul(config.text_config.num_hidden_layers as u64)
                })
                .unwrap_or(0);
                let est_bytes = residency::estimate_pinned_non_expert_bytes(&config.text_config)
                    .saturating_add(est_expert_bytes);
                let mem_gb = est_bytes as f64 / GIB;
                let banner = format!(
                    "distributed rank 0/{world_size} | transport={backend_name} ({num_rails} rail(s)) | local_experts={local_experts}/{total_experts}/layer (100% resident) | local_vocab={local_vocab}/{vocab} | est. VRAM {mem_gb:.2} GiB"
                );
                (runner, mem_gb, 1.0f64, banner)
            } else {
                let mut selection = residency::choose_residency(
                    &config.text_config,
                    info.recommended_max_working_set_bytes,
                    self.max_seq_len,
                    self.residency,
                    true,
                )?;
                if self.residency.is_none() && warm_experts {
                    if let Some(path) =
                        DeepSeekV41Model::default_residency_profile_path(&self.model_dir)
                    {
                        if path.is_file() {
                            match ResidencyProfile::load_from_path(&path) {
                                Ok(profile) => {
                                    if residency::apply_profile_capacities(
                                        &mut selection.plan,
                                        &profile,
                                    ) {
                                        let min_cap = (selection.plan.num_experts / 2)
                                            .min(selection.plan.slot_capacity);
                                        let max_cap = selection.plan.num_experts;
                                        let total = selection.plan.resident_experts;
                                        eprintln!(
                                            "[serve] applied learned per-layer capacities from {} (min={}, max={}, total={})",
                                            path.display(),
                                            min_cap,
                                            max_cap,
                                            total
                                        );
                                    }
                                }
                                Err(err) => eprintln!(
                                    "[serve] warning: failed to load residency profile {}: {err}",
                                    path.display()
                                ),
                            }
                        }
                    }
                }

                eprintln!("[serve] loading {} ...", self.model_dir.display());
                let runner =
                    DeepSeekV41Runner::load(&device, &self.model_dir, &selection.plan)
                        .with_context(|| {
                            format!(
                                "failed to load DeepSeek-V4.1 model from {}",
                                self.model_dir.display()
                            )
                        })?;
                let mem_gb = selection.estimated_vram_bytes() as f64 / GIB;
                let banner = format!(
                    "residency {}/{} = {:.2}% ({}) | est. VRAM {:.2} GiB",
                    selection.slot_capacity(),
                    selection.num_experts(),
                    selection.fraction() * 100.0,
                    if selection.auto { "auto" } else { "explicit" },
                    mem_gb,
                );
                (runner, mem_gb, selection.fraction(), banner)
            };

        let prefix_cache_mb = default_prefix_cache_mb(
            self.max_seq_len,
            std::env::var_os("BF_PREFIX_CACHE_MB").is_some(),
        );
        if prefix_cache_mb != DEFAULT_PREFIX_CACHE_MB {
            runner.set_prefix_cache_budget_bytes(
                prefix_cache_mb.saturating_mul(1024 * 1024),
            )?;
        }
        if warm_experts {
            if self.cluster.is_none() {
                warm_experts_if_configured(
                    runner.model_mut(),
                    &self.model_dir,
                    "serve",
                );
            }
            let warmup_started = Instant::now();
            match runner.warmup_compute() {
                Ok(()) => eprintln!(
                    "[serve] warmup compute completed in {:.2} s",
                    warmup_started.elapsed().as_secs_f64()
                ),
                Err(err) => eprintln!(
                    "[serve] warning: warmup compute failed: {err}"
                ),
            }
        }
        let load_secs = load_started.elapsed().as_secs_f64();
        let prefix_cache_mb =
            runner.prefix_store().max_bytes() as f64 / (1024.0 * 1024.0);
        let prefix_cache_disabled = runner.prefix_store().is_disabled();
        let spec_config = SpecConfig {
            enabled: self.spec_enabled,
            ..SpecConfig::default()
        };
        let mut engine = InferenceEngine::with_config(
            runner,
            Some(tokenizer.clone()),
            SchedulerConfig::default(),
            spec_config,
        );
        let sink: Arc<dyn bf_engine::EngineTelemetrySink> =
            Arc::clone(&self.telemetry) as Arc<dyn bf_engine::EngineTelemetrySink>;
        engine.set_telemetry_sink(Some(sink));
        if let Err(err) = engine.touch_residency() {
            eprintln!("[serve] warning: startup residency touch failed: {err}");
        }
        eprintln!(
            "[serve] model loaded in {:.2} s | {} | spec={} | prefix_cache={:.0} MiB{}",
            load_secs,
            load_banner,
            self.spec_enabled,
            prefix_cache_mb,
            if prefix_cache_disabled { " (disabled)" } else { "" }
        );

        if let Ok(mut guard) = self.shared_tokenizer.lock() {
            *guard = Some(tokenizer.clone());
        }
        {
            let mut status = self
                .status
                .write()
                .map_err(|_| anyhow!("engine status lock poisoned"))?;
            status.loaded = true;
            status.base_memory_gb = memory_gb;
            status.memory_gb = memory_gb;
            status.base_residency = Some(residency_fraction);
            status.residency = Some(residency_fraction);
            status.lent_gb = None;
            status.is_loading = false;
            status.context_length = self.max_seq_len;
            status.ceiling_bytes = Some(info.recommended_max_working_set_bytes);
        }
        self.total_model_experts = config
            .text_config
            .n_routed_experts
            .saturating_mul(config.text_config.num_hidden_layers);
        self.tokenizer = Some(tokenizer);
        self.vision_preprocess = vision_preprocess;
        self.engine = Some(engine);
        // Start the keepalive idle clock right after load/warmup so a long
        // model load does not immediately count as idle time.
        self.last_activity = Instant::now();
        self.last_keepalive = Instant::now();

        Ok(ModelLifecycleResponse {
            status: "loaded".to_string(),
            model_id: self.model_id.clone(),
            message: format!("Loaded {}", self.model_id),
        })
    }

    fn sync_status_after_memory_change(&mut self) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let model = engine.backend().model();
        let lent_bytes = model.lent_expert_bytes();
        let current_slots: usize = model.current_layer_capacities().into_iter().sum();
        if let Ok(mut status) = self.status.write() {
            status.lent_gb = (lent_bytes > 0).then_some(lent_bytes as f64 / GIB);
            status.memory_gb = (status.base_memory_gb - lent_bytes as f64 / GIB).max(0.0);
            if lent_bytes == 0 {
                status.residency = status.base_residency;
            } else if self.cluster.is_none() && self.total_model_experts > 0 {
                status.residency = Some(current_slots as f64 / self.total_model_experts as f64);
            }
        }
    }

    fn unload(&mut self) {
        // Drop the InferenceEngine (and thus DeepSeekV41Runner/Metal buffers)
        // to actually release GPU memory.
        self.engine = None;
        self.telemetry.clear_in_flight();
        self.tokenizer = None;
        self.vision_preprocess = None;
        self.prepared_image_cache.clear();
        self.total_model_experts = 0;
        if let Ok(mut guard) = self.shared_tokenizer.lock() {
            *guard = None;
        }
        if let Ok(mut status) = self.status.write() {
            status.loaded = false;
            status.base_memory_gb = 0.0;
            status.memory_gb = 0.0;
            status.base_residency = None;
            status.residency = None;
            status.lent_gb = None;
            status.is_loading = false;
            status.context_length = self.max_seq_len;
        }
    }

    fn save_profile(&self) -> Result<Option<PathBuf>> {
        if !profile_save_enabled() {
            return Ok(None);
        }
        let Some(engine) = self.engine.as_ref() else {
            return Ok(None);
        };
        save_residency_profile_if_used(
            engine.backend().model(),
            &self.model_id,
            &self.model_dir,
        )
    }

    fn handle_keepalive(&mut self, active_empty: bool) {
        if !active_empty || self.keepalive.interval_ms == 0 {
            return;
        }
        let Some(engine) = self.engine.as_mut() else {
            return;
        };
        let now = Instant::now();
        if self.keepalive.idle_timeout_secs > 0
            && self.last_activity.elapsed().as_secs()
                >= self.keepalive.idle_timeout_secs
        {
            return;
        }
        let interval = Duration::from_millis(self.keepalive.interval_ms);
        if now.saturating_duration_since(self.last_keepalive) >= interval {
            if let Err(err) = engine.touch_residency() {
                if matches!(err, bf_engine::EngineError::Rdma(_)) {
                    eprintln!(
                        "[bf-cluster] peer rank lost during residency keepalive: {err}; triggering graceful shutdown to unwire Metal memory"
                    );
                    tracing::error!(
                        error = %err,
                        "[bf-cluster] peer rank lost during residency keepalive"
                    );
                    engine.backend().mark_peer_lost();
                    self.shutdown.trigger();
                } else {
                    eprintln!("[serve] warning: residency keepalive touch failed: {err}");
                }
            }
            self.last_keepalive = Instant::now();
        }
    }

    fn handle_peer_heartbeat(&mut self, seq: u64, active_empty: bool) {
        if !active_empty {
            return;
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        if !engine.backend().is_distributed() {
            return;
        }
        if let Err(err) = engine.backend().broadcast_ping(seq) {
            eprintln!(
                "[bf-cluster] peer rank lost (heartbeat ping seq={seq} failed: {err}); triggering graceful shutdown to unwire Metal memory"
            );
            tracing::error!(seq, error = %err, "[bf-cluster] peer rank lost");
            self.shutdown.trigger();
        } else {
            tracing::trace!(seq, "[bf-cluster] peer heartbeat ping acknowledged");
        }
    }

    fn start_generate(
        &mut self,
        req: GenerationParams,
        tx: mpsc::UnboundedSender<TokenEvent>,
    ) -> Option<(RequestId, ActiveStream)> {
        let guard = ActiveRequestGuard::new(self.active_requests.clone());
        if self.engine.is_none() {
            let _ = tx.send(TokenEvent::Error("model is not loaded".to_string()));
            return None;
        }
        if !req.model.is_empty() && req.model != self.model_id {
            let _ = tx.send(TokenEvent::Error(format!("unknown model: {}", req.model)));
            return None;
        }
        let Some(tokenizer) = self.tokenizer.clone() else {
            let _ = tx.send(TokenEvent::Error("tokenizer not loaded".to_string()));
            return None;
        };
        let (prompt_tokens, vision_images, image_spans) = if req.images.is_empty() {
            let encoded = match lookup_prompt_spans(&req.prompt) {
                Some(spans) => tokenizer.encode_spans(&req.prompt, &spans),
                None => tokenizer.encode(&req.prompt, false),
            };
            let tokens = match encoded {
                Ok(tokens) => tokens,
                Err(err) => {
                    let _ = tx.send(TokenEvent::Error(format!("tokenize error: {err}")));
                    return None;
                }
            };
            (tokens, Vec::new(), Vec::new())
        } else {
            let Some(vision_cfg) = self.vision_preprocess.as_ref() else {
                let _ = tx.send(TokenEvent::Error(
                    "model does not support image inputs (missing vision_config)".to_string(),
                ));
                return None;
            };
            let raw_images: Vec<&[u8]> = req
                .images
                .iter()
                .map(|image| image.data.as_slice())
                .collect();
            let prepared = match prepare_multimodal_prompt_cached(
                &tokenizer,
                &req.prompt,
                &raw_images,
                vision_cfg,
                &mut self.prepared_image_cache,
            ) {
                Ok(prepared) => prepared,
                Err(err) => {
                    let _ = tx.send(TokenEvent::Error(format!(
                        "multimodal preprocessing error: {err:#}"
                    )));
                    return None;
                }
            };
            (prepared.tokens, prepared.images, prepared.image_spans)
        };
        if prompt_tokens.len() > self.max_seq_len {
            let _ = tx.send(TokenEvent::Error(format!(
                "prompt length {} exceeds max_seq_len {}",
                prompt_tokens.len(),
                self.max_seq_len
            )));
            return None;
        }
        let max_tokens = req
            .max_tokens
            .min(self.max_seq_len.saturating_sub(prompt_tokens.len()));
        let params = SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repetition_penalty: 1.0,
            seed: req.seed,
            max_tokens,
            stop_token_ids: tokenizer.eos_token_ids().to_vec(),
            stop_sequences: req.stop.clone(),
        };

        let Some(engine) = self.engine.as_mut() else {
            let _ = tx.send(TokenEvent::Error("model is not loaded".to_string()));
            return None;
        };
        let id = if vision_images.is_empty() {
            engine.submit(prompt_tokens, params)
        } else {
            engine.enqueue_with_images(prompt_tokens, vision_images, image_spans, params)
        };
        Some((
            id,
            ActiveStream {
                tx,
                _guard: guard,
            },
        ))
    }

    /// Handle one queued command. Returns `true` on shutdown.
    fn handle_command(
        &mut self,
        command: EngineCommand,
        active: &mut HashMap<RequestId, ActiveStream>,
    ) -> bool {
        match command {
            EngineCommand::Generate { params, tx } => {
                self.last_activity = Instant::now();
                if let Some((id, stream)) = self.start_generate(params, tx) {
                    active.insert(id, stream);
                }
                false
            }
            EngineCommand::Load { model_id, respond } => {
                self.last_activity = Instant::now();
                let result = if model_id != self.model_id {
                    Err(anyhow!("model not found: {model_id}"))
                } else if !active.is_empty() && self.engine.is_none() {
                    Err(anyhow!(
                        "engine busy: {} active request(s)",
                        active.len()
                    ))
                } else {
                    let idle_lock = Arc::clone(&self.idle_lock);
                    let _busy = idle_lock.lock();
                    self.load()
                };
                let _ = respond.send(result);
                false
            }
            EngineCommand::Unload { model_id, respond } => {
                self.last_activity = Instant::now();
                let result = if model_id != self.model_id {
                    Err(anyhow!("model not found: {model_id}"))
                } else if self.engine.is_none() {
                    Err(anyhow!("Model not loaded: {model_id}"))
                } else if !active.is_empty() {
                    Err(anyhow!(
                        "engine busy: {} active request(s)",
                        active.len()
                    ))
                } else {
                    let idle_lock = Arc::clone(&self.idle_lock);
                    let _busy = idle_lock.lock();
                    self.unload();
                    Ok(ModelLifecycleResponse {
                        status: "ok".to_string(),
                        model_id,
                        message: format!("Unloaded {}", self.model_id),
                    })
                };
                let _ = respond.send(result);
                false
            }
            EngineCommand::LendExpertMemory {
                target_bytes,
                respond,
            } => {
                self.last_activity = Instant::now();
                let result = {
                    let idle_lock = Arc::clone(&self.idle_lock);
                    let _busy = idle_lock.lock();
                    match self.engine.as_mut() {
                        Some(engine) => {
                            let res = engine
                                .backend_mut()
                                .model_mut()
                                .lend_expert_memory(target_bytes);
                            self.sync_status_after_memory_change();
                            res
                        }
                        None => Ok(0),
                    }
                };
                let _ = respond.send(result);
                false
            }
            EngineCommand::RestoreExpertMemory { bytes, respond } => {
                self.last_activity = Instant::now();
                let result = {
                    let idle_lock = Arc::clone(&self.idle_lock);
                    let _busy = idle_lock.lock();
                    match self.engine.as_mut() {
                        Some(engine) => {
                            let res = engine
                                .backend_mut()
                                .model_mut()
                                .restore_expert_memory(bytes);
                            self.sync_status_after_memory_change();
                            res
                        }
                        None => Ok(0),
                    }
                };
                let _ = respond.send(result);
                false
            }
            EngineCommand::SaveProfile { respond } => {
                self.last_activity = Instant::now();
                let result = self.save_profile();
                let _ = respond.send(result);
                false
            }
            EngineCommand::Keepalive => {
                self.handle_keepalive(active.is_empty());
                false
            }
            EngineCommand::PeerHeartbeat { seq } => {
                self.handle_peer_heartbeat(seq, active.is_empty());
                false
            }
            EngineCommand::CancelAll => {
                let ids: Vec<RequestId> = active.keys().copied().collect();
                for id in ids {
                    cancel_and_log_aborted(self.engine.as_mut(), id);
                    active.remove(&id);
                }
                false
            }
            EngineCommand::Shutdown => true,
        }
    }
}

/// Continuous-batching worker loop: drains commands, tracks active HTTP
/// streams, cancels disconnected clients, and drives `step_all()` once per
/// tick so concurrent requests advance together.
fn run_worker_loop(
    mut state: WorkerState,
    mut rx: mpsc::UnboundedReceiver<EngineCommand>,
) {
    let mut active: HashMap<RequestId, ActiveStream> = HashMap::new();
    loop {
        if active.is_empty() {
            let Some(command) = rx.blocking_recv() else {
                break;
            };
            if state.handle_command(command, &mut active) {
                break;
            }
            continue;
        }

        while let Ok(command) = rx.try_recv() {
            if state.handle_command(command, &mut active) {
                return;
            }
        }
        if active.is_empty() {
            continue;
        }

        let disconnected: Vec<RequestId> = active
            .iter()
            .filter(|(_, stream)| stream.tx.is_closed())
            .map(|(&id, _)| id)
            .collect();
        for id in disconnected {
            cancel_and_log_aborted(state.engine.as_mut(), id);
            active.remove(&id);
        }
        if active.is_empty() {
            continue;
        }

        if state.engine.is_some() {
            state.last_activity = Instant::now();
        }
        let step_result = {
            let _busy = state.idle_lock.lock();
            match state.engine.as_mut() {
                Some(engine) => Some(engine.step_all()),
                None => None,
            }
        };
        let deltas = match step_result {
            Some(Ok(deltas)) => deltas,
            Some(Err(err)) => {
                let message = err.to_string();
                eprintln!("[serve] engine step error: {message}");
                let ids: Vec<RequestId> = active.keys().copied().collect();
                for &id in &ids {
                    cancel_and_log_aborted(state.engine.as_mut(), id);
                }
                for id in ids {
                    if let Some(stream) = active.remove(&id) {
                        let _ = stream.tx.send(TokenEvent::Error(message.clone()));
                    }
                }
                continue;
            }
            None => {
                for (_, stream) in active.drain() {
                    let _ = stream
                        .tx
                        .send(TokenEvent::Error("model is not loaded".to_string()));
                }
                continue;
            }
        };

        for delta in deltas {
            let id = delta.request_id;
            let is_finished = delta.finished.is_some();
            if let Some(stream) = active.get_mut(&id) {
                if !delta.text.is_empty() {
                    let _ = stream.tx.send(TokenEvent::Delta {
                        text: delta.text,
                        token_id: delta.token_ids.last().copied(),
                    });
                }
                if let Some(reason) = delta.finished {
                    match reason {
                        FinishReason::Error(message) => {
                            eprintln!("[serve] request error (id={id:?}): {message}");
                            let _ = stream.tx.send(TokenEvent::Error(message));
                        }
                        reason => {
                            let stats = delta.stats.unwrap_or_default();
                            if stats.cached_tokens > 0 {
                                let pct = if stats.prompt_tokens > 0 {
                                    stats.cached_tokens as f64 * 100.0
                                        / stats.prompt_tokens as f64
                                } else {
                                    0.0
                                };
                                eprintln!(
                                    "[serve] prefix cache hit: cached={} prompt={} ({:.1}%)",
                                    stats.cached_tokens,
                                    stats.prompt_tokens,
                                    pct
                                );
                            }
                            if let Some(summary) =
                                serve_completion_summary(&stats)
                            {
                                eprintln!("{summary}");
                            }
                            let _ = stream.tx.send(TokenEvent::Finished {
                                finish_reason: finish_reason_str(&reason).to_string(),
                                prompt_tokens: stats.prompt_tokens,
                                completion_tokens: stats.completion_tokens,
                                cached_tokens: stats.cached_tokens,
                                prompt_tps: stats.prompt_tps,
                                generation_tps: stats.generation_tps,
                            });
                        }
                    }
                }
            }
            if is_finished {
                active.remove(&id);
            }
        }
    }
}

/// Cancel an active streaming request and log its telemetry when it had
/// already generated at least one token or speculative cycle.
fn cancel_and_log_aborted(
    engine: Option<&mut InferenceEngine<DeepSeekV41Runner>>,
    id: RequestId,
) {
    let Some(engine) = engine else {
        return;
    };
    let Some(stats) = engine.cancel_request_with_stats(id) else {
        return;
    };
    if let Some(summary) =
        serve_completion_summary_with_tag(&stats, "done (aborted)")
    {
        eprintln!("{summary}");
    }
}

fn finish_reason_str(reason: &FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancelled => "cancelled",
        FinishReason::Error(_) => "error",
    }
}

/// Format one concise per-request speculative telemetry summary line.
fn serve_completion_summary(stats: &GenerationStats) -> Option<String> {
    serve_completion_summary_with_tag(stats, "done")
}

/// Format one concise per-request telemetry summary line with a status tag
/// (`done` for completed requests, `done (aborted)` for cancelled streams).
fn serve_completion_summary_with_tag(
    stats: &GenerationStats,
    tag: &str,
) -> Option<String> {
    if stats.completion_tokens == 0 && stats.spec_telemetry.spec_steps == 0 {
        return None;
    }
    let t = &stats.spec_telemetry;
    let cycles = t.spec_steps;
    let tok_per_cycle = if cycles > 0 {
        stats.completion_tokens as f64 / cycles as f64
    } else {
        0.0
    };
    let accept_pct = if t.drafted > 0 {
        t.accepted as f64 * 100.0 / t.drafted as f64
    } else {
        0.0
    };
    let sparse_total = t
        .sparse_exact_steps
        .saturating_add(t.dense_fallback_steps);
    let tree_avg_extra = if t.tree_cycles > 0 {
        t.tree_extra_nodes as f64 / t.tree_cycles as f64
    } else {
        0.0
    };
    Some(format!(
        "[serve] {tag} tokens={} cycles={} tok/cycle={:.2} accept={}/{} ({:.1}%) depth=[d1={}/{},d2={}/{},d3={}/{},d4={}/{},d5={}/{}] copy={}/{} ({} cyc) tree={}/{} tree_extra_nodes={} tree_avg_extra={:.2} sparse={}/{} timing=[draft={:.1}ms verify={:.1}ms rollback={:.1}ms]",
        stats.completion_tokens,
        cycles,
        tok_per_cycle,
        t.accepted,
        t.drafted,
        accept_pct,
        t.depth_accepted[0],
        t.depth_drafted[0],
        t.depth_accepted[1],
        t.depth_drafted[1],
        t.depth_accepted[2],
        t.depth_drafted[2],
        t.depth_accepted[3],
        t.depth_drafted[3],
        t.depth_accepted[4],
        t.depth_drafted[4],
        t.copy_accepted,
        t.copy_drafted,
        t.copy_cycles,
        t.tree_rescues,
        t.tree_cycles,
        t.tree_extra_nodes,
        tree_avg_extra,
        t.sparse_exact_steps,
        sparse_total,
        t.draft_secs * 1000.0,
        t.verify_secs * 1000.0,
        t.rollback_secs * 1000.0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    #[test]
    fn peer_heartbeat_secs_parsing_defaults_disable_and_overrides() {
        assert_eq!(parse_peer_heartbeat_secs(None), DEFAULT_PEER_HEARTBEAT_SECS);
        assert_eq!(parse_peer_heartbeat_secs(Some("")), DEFAULT_PEER_HEARTBEAT_SECS);
        assert_eq!(parse_peer_heartbeat_secs(Some("bad")), DEFAULT_PEER_HEARTBEAT_SECS);
        assert_eq!(parse_peer_heartbeat_secs(Some("0")), 0);
        assert_eq!(parse_peer_heartbeat_secs(Some("15")), 15);
        assert_eq!(parse_peer_heartbeat_secs(Some(" 45 ")), 45);
    }

    #[tokio::test]
    async fn mock_backend_router_smoke_check() {
        let app = build_router(AppState {
            backend: Arc::new(MockBackend::new()),
            auth: AuthConfig::none(),
        });

        let health = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);

        let status = app
            .oneshot(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/models/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(status.status(), StatusCode::OK);
        let bytes = status.into_body().collect().await.unwrap().to_bytes();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["models"][0]["loaded"], true);
    }

    #[test]
    fn prefix_cache_default_scales_for_long_context_without_env_override() {
        assert_eq!(default_prefix_cache_mb(32_768, false), 1024);
        assert_eq!(default_prefix_cache_mb(131_072, false), 1024);
        assert_eq!(default_prefix_cache_mb(262_143, false), 1024);
        assert_eq!(default_prefix_cache_mb(262_144, false), 2048);
        assert_eq!(default_prefix_cache_mb(524_288, false), 2048);
        assert_eq!(default_prefix_cache_mb(1_048_576, false), 2048);
        // Explicit environment override always wins.
        assert_eq!(
            default_prefix_cache_mb(524_288, true),
            DEFAULT_PREFIX_CACHE_MB
        );
    }

    #[test]
    fn residency_keepalive_config_defaults_disable_clamp_and_custom() {
        assert_eq!(
            resolve_residency_keepalive_config_from(None, None),
            ResidencyKeepaliveConfig {
                interval_ms: DEFAULT_RESIDENCY_KEEPALIVE_MS,
                idle_timeout_secs: DEFAULT_RESIDENCY_KEEPALIVE_IDLE_SECS,
            }
        );
        // `0` disables keepalive; idle timeout `0` means keep alive forever.
        assert_eq!(
            resolve_residency_keepalive_config_from(Some("0"), Some("0")),
            ResidencyKeepaliveConfig {
                interval_ms: 0,
                idle_timeout_secs: 0,
            }
        );
        // Nonzero intervals clamp to [250, 30_000] ms.
        assert_eq!(
            resolve_residency_keepalive_config_from(Some("1"), Some("15")),
            ResidencyKeepaliveConfig {
                interval_ms: MIN_RESIDENCY_KEEPALIVE_MS,
                idle_timeout_secs: 15,
            }
        );
        assert_eq!(
            resolve_residency_keepalive_config_from(Some("60000"), Some("30")),
            ResidencyKeepaliveConfig {
                interval_ms: MAX_RESIDENCY_KEEPALIVE_MS,
                idle_timeout_secs: 30,
            }
        );
        assert_eq!(
            resolve_residency_keepalive_config_from(Some("250"), None),
            ResidencyKeepaliveConfig {
                interval_ms: 250,
                idle_timeout_secs: DEFAULT_RESIDENCY_KEEPALIVE_IDLE_SECS,
            }
        );
        assert_eq!(
            resolve_residency_keepalive_config_from(Some("30000"), None),
            ResidencyKeepaliveConfig {
                interval_ms: 30_000,
                idle_timeout_secs: DEFAULT_RESIDENCY_KEEPALIVE_IDLE_SECS,
            }
        );
        // Custom values inside the valid range are preserved verbatim.
        assert_eq!(
            resolve_residency_keepalive_config_from(Some("2750"), Some("45")),
            ResidencyKeepaliveConfig {
                interval_ms: 2750,
                idle_timeout_secs: 45,
            }
        );
        // Unparseable / empty overrides fall back to defaults.
        assert_eq!(
            resolve_residency_keepalive_config_from(Some("nope"), Some("")),
            ResidencyKeepaliveConfig {
                interval_ms: DEFAULT_RESIDENCY_KEEPALIVE_MS,
                idle_timeout_secs: DEFAULT_RESIDENCY_KEEPALIVE_IDLE_SECS,
            }
        );
    }

    #[test]
    fn resolve_residency_keepalive_config_reads_env_overrides() {
        let old_ms = std::env::var_os("BF_RESIDENCY_KEEPALIVE_MS");
        let old_idle = std::env::var_os("BF_RESIDENCY_KEEPALIVE_IDLE_SECS");
        // SAFETY: only this test mutates these two env vars in the bf-cli
        // test binary and restores them before returning.
        unsafe {
            std::env::set_var("BF_RESIDENCY_KEEPALIVE_MS", "2000");
            std::env::set_var("BF_RESIDENCY_KEEPALIVE_IDLE_SECS", "120");
        }
        assert_eq!(
            resolve_residency_keepalive_config(),
            ResidencyKeepaliveConfig {
                interval_ms: 2000,
                idle_timeout_secs: 120,
            }
        );
        unsafe {
            std::env::set_var("BF_RESIDENCY_KEEPALIVE_MS", "0");
            std::env::set_var("BF_RESIDENCY_KEEPALIVE_IDLE_SECS", "0");
        }
        assert_eq!(
            resolve_residency_keepalive_config(),
            ResidencyKeepaliveConfig {
                interval_ms: 0,
                idle_timeout_secs: 0,
            }
        );
        match old_ms {
            Some(v) => unsafe {
                std::env::set_var("BF_RESIDENCY_KEEPALIVE_MS", v);
            },
            None => unsafe {
                std::env::remove_var("BF_RESIDENCY_KEEPALIVE_MS");
            },
        }
        match old_idle {
            Some(v) => unsafe {
                std::env::set_var("BF_RESIDENCY_KEEPALIVE_IDLE_SECS", v);
            },
            None => unsafe {
                std::env::remove_var("BF_RESIDENCY_KEEPALIVE_IDLE_SECS");
            },
        }
    }

    fn serve_args_with_max_seq_len(max_seq_len: usize) -> ServeArgs {
        ServeArgs {
            model: Some(PathBuf::from("/models/DeepSeek-V4.1-Flash")),
            model_id: None,
            host: "127.0.0.1".to_string(),
            port: 8001,
            api_key: None,
            no_auth: true,
            residency: None,
            max_seq_len,
            spec: false,
            no_spec: false,
            mock: true,
            rank: 0,
            world_size: 1,
            coordinator_addr: None,
            rdma_devices: None,
            transport: TransportArg::Auto,
            models_dir: None,
            guest_lend_gb: None,
        }
    }

    #[test]
    fn distributed_serve_args_validation() {
        let mut args = serve_args_with_max_seq_len(32_768);
        args.mock = false;
        args.world_size = 2;
        args.coordinator_addr = Some("0.0.0.0:29500".to_string());
        assert!(validate_serve_args(&args).is_ok());

        // Worker rank rejected on `bf serve`.
        let mut bad_rank = args.clone();
        bad_rank.rank = 1;
        let err = validate_serve_args(&bad_rank).unwrap_err().to_string();
        assert!(err.contains("bf worker"), "unexpected error: {err}");

        // Missing coordinator-addr rejected when world_size > 1.
        let mut missing_addr = args.clone();
        missing_addr.coordinator_addr = None;
        assert!(validate_serve_args(&missing_addr).is_err());

        // Mock rejected when world_size > 1.
        let mut mock_dist = args.clone();
        mock_dist.mock = true;
        assert!(validate_serve_args(&mock_dist).is_err());

        // world_size == 0 rejected.
        let mut zero_world = args.clone();
        zero_world.world_size = 0;
        assert!(validate_serve_args(&zero_world).is_err());
    }

    #[test]
    fn max_seq_len_validation_accepts_up_to_one_million() {
        assert!(validate_serve_args(&serve_args_with_max_seq_len(1_048_576)).is_ok());
        assert!(validate_serve_args(&serve_args_with_max_seq_len(1_048_577)).is_err());
        assert!(validate_serve_args(&serve_args_with_max_seq_len(0)).is_err());
    }

    #[test]
    fn serve_completion_summary_formats_per_request_telemetry() {
        let mut stats = GenerationStats::default();
        assert!(serve_completion_summary(&stats).is_none());
        stats.completion_tokens = 100;
        stats.spec_telemetry.spec_steps = 20;
        stats.spec_telemetry.drafted = 100;
        stats.spec_telemetry.accepted = 75;
        stats.spec_telemetry.depth_drafted[0] = 20;
        stats.spec_telemetry.depth_accepted[0] = 15;
        stats.spec_telemetry.depth_drafted[1] = 15;
        stats.spec_telemetry.depth_accepted[1] = 10;
        stats.spec_telemetry.copy_cycles = 2;
        stats.spec_telemetry.copy_drafted = 14;
        stats.spec_telemetry.copy_accepted = 12;
        stats.spec_telemetry.sparse_exact_steps = 18;
        stats.spec_telemetry.dense_fallback_steps = 2;
        stats.spec_telemetry.tree_cycles = 5;
        stats.spec_telemetry.tree_extra_nodes = 7;
        stats.spec_telemetry.tree_rescues = 2;
        stats.spec_telemetry.draft_secs = 0.125;
        stats.spec_telemetry.verify_secs = 0.5;
        stats.spec_telemetry.rollback_secs = 0.025;
        let line = serve_completion_summary(&stats).expect("summary line");
        assert_eq!(
            line,
            "[serve] done tokens=100 cycles=20 tok/cycle=5.00 accept=75/100 (75.0%) depth=[d1=15/20,d2=10/15,d3=0/0,d4=0/0,d5=0/0] copy=12/14 (2 cyc) tree=2/5 tree_extra_nodes=7 tree_avg_extra=1.40 sparse=18/20 timing=[draft=125.0ms verify=500.0ms rollback=25.0ms]"
        );
    }

    #[test]
    fn serve_completion_summary_formats_aborted_request_telemetry() {
        let mut stats = GenerationStats::default();
        assert!(
            serve_completion_summary_with_tag(&stats, "done (aborted)").is_none()
        );
        stats.completion_tokens = 42;
        stats.spec_telemetry.spec_steps = 7;
        stats.spec_telemetry.drafted = 14;
        stats.spec_telemetry.accepted = 11;
        stats.spec_telemetry.sparse_exact_steps = 6;
        stats.spec_telemetry.dense_fallback_steps = 1;
        stats.spec_telemetry.draft_secs = 0.25;
        stats.spec_telemetry.verify_secs = 0.75;
        stats.spec_telemetry.rollback_secs = 0.5;
        let line = serve_completion_summary_with_tag(&stats, "done (aborted)")
            .expect("aborted summary line");
        assert_eq!(
            line,
            "[serve] done (aborted) tokens=42 cycles=7 tok/cycle=6.00 accept=11/14 (78.6%) depth=[d1=0/0,d2=0/0,d3=0/0,d4=0/0,d5=0/0] copy=0/0 (0 cyc) tree=0/0 tree_extra_nodes=0 tree_avg_extra=0.00 sparse=6/7 timing=[draft=250.0ms verify=750.0ms rollback=500.0ms]"
        );
        assert_eq!(
            serve_completion_summary(&stats).unwrap(),
            "[serve] done tokens=42 cycles=7 tok/cycle=6.00 accept=11/14 (78.6%) depth=[d1=0/0,d2=0/0,d3=0/0,d4=0/0,d5=0/0] copy=0/0 (0 cyc) tree=0/0 tree_extra_nodes=0 tree_avg_extra=0.00 sparse=6/7 timing=[draft=250.0ms verify=750.0ms rollback=500.0ms]"
        );

        // A request cancelled after at least one speculative cycle is logged
        // even if its generated token count is unavailable.
        let mut cycle_only = GenerationStats::default();
        cycle_only.spec_telemetry.spec_steps = 1;
        assert!(serve_completion_summary(&cycle_only).is_some());
    }

    #[test]
    fn guest_lend_gb_resolution_alias_and_validation() {
        use clap::Parser;

        assert_eq!(resolve_guest_lend_bytes_from(None, None, None).unwrap(), None);
        assert_eq!(
            resolve_guest_lend_bytes_from(None, Some(""), Some("   ")).unwrap(),
            None
        );
        // Primary env var beats legacy fallback; CLI beats both.
        assert_eq!(
            resolve_guest_lend_bytes_from(None, Some("16.0"), Some("24.0")).unwrap(),
            Some((16.0 * GIB).round() as u64)
        );
        assert_eq!(
            resolve_guest_lend_bytes_from(None, None, Some(" 24.0 ")).unwrap(),
            Some((24.0 * GIB).round() as u64)
        );
        assert_eq!(
            resolve_guest_lend_bytes_from(Some(12.5), Some("16.0"), Some("24.0")).unwrap(),
            Some((12.5 * GIB).round() as u64)
        );
        assert_eq!(
            resolve_guest_lend_bytes_from(Some(0.0), None, None).unwrap(),
            Some(0)
        );
        assert!(resolve_guest_lend_bytes_from(Some(-1.0), None, None).is_err());
        assert!(resolve_guest_lend_bytes_from(Some(f64::NAN), None, None).is_err());
        assert!(resolve_guest_lend_bytes_from(None, Some("bad"), None).is_err());
        assert!(resolve_guest_lend_bytes_from(None, None, Some("bad")).is_err());

        // Verify both `--guest-lend-gb` and backwards-compatible `--nemotron-lend-gb` parse.
        let cli_new = crate::Cli::try_parse_from(["bf", "serve", "--mock", "--guest-lend-gb", "18"])
            .unwrap();
        match cli_new.command {
            crate::Command::Serve(a) => assert_eq!(a.guest_lend_gb, Some(18.0)),
            _ => panic!("expected serve"),
        }
        let cli_legacy =
            crate::Cli::try_parse_from(["bf", "serve", "--mock", "--nemotron-lend-gb", "26"])
                .unwrap();
        match cli_legacy.command {
            crate::Command::Serve(a) => assert_eq!(a.guest_lend_gb, Some(26.0)),
            _ => panic!("expected serve"),
        }

        let mut args = serve_args_with_max_seq_len(32_768);
        assert_eq!(resolve_models_dir(&args), Some(PathBuf::from("/models")));
        args.models_dir = Some(PathBuf::from("/custom/models"));
        assert_eq!(resolve_models_dir(&args), Some(PathBuf::from("/custom/models")));
        args.guest_lend_gb = Some(-0.5);
        assert!(validate_serve_args(&args).is_err());
    }

    #[test]
    fn convert_transcribe_output_preserves_segments_and_flattens_words() {
        use bf_models::nemotron::{TranscribeSegment, TranscribeWord};
        let out = TranscribeOutput {
            text: "Hi there".to_string(),
            raw_text: "<spk:0> Hi there".to_string(),
            language: Some("en".to_string()),
            duration_secs: 1.5,
            segments: vec![TranscribeSegment {
                start: 0.0,
                end: 1.5,
                text: "Hi there".to_string(),
                speaker: Some("0".to_string()),
                words: Some(vec![
                    TranscribeWord {
                        word: "Hi".to_string(),
                        start: 0.0,
                        end: 0.4,
                        probability: Some(0.95),
                        speaker: Some("0".to_string()),
                    },
                    TranscribeWord {
                        word: "there".to_string(),
                        start: 0.5,
                        end: 1.5,
                        probability: None,
                        speaker: Some("0".to_string()),
                    },
                ]),
            }],
            prompt_tokens: 10,
            generation_tokens: 5,
            finish_reason: "stop".to_string(),
            perception_ms: 1.0,
            prefill_ms: 2.0,
            decode_ms: 3.0,
            align_ms: 4.0,
        };
        let with_words = convert_transcribe_output(out.clone(), true);
        assert_eq!(with_words.text, "Hi there");
        assert_eq!(with_words.duration, Some(1.5));
        assert_eq!(with_words.words.as_ref().unwrap().len(), 2);
        let without_words = convert_transcribe_output(out, false);
        assert!(without_words.words.is_none());
        assert_eq!(without_words.segments[0].words.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn loopback_host_detection_flags_public_binds() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("::"));
        assert!(!is_loopback_host("192.168.1.10"));
    }
}
