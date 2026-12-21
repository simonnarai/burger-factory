//! `bf-rdma`: High-performance distributed collectives with three interchangeable backends:
//!
//! 1. [`RdmaGroup`] — Native macOS 26/27 Thunderbolt 5 RDMA over `/usr/lib/librdma.dylib`
//!    (`dlopen`-loaded at runtime) with multi-rail striping across `1..N` TB5 cables.
//! 2. [`TcpGroup`] — Full-duplex `TCP_NODELAY` transport over LAN or direct Thunderbolt IP.
//! 3. [`InProcessGroup`] — Zero-network in-process multi-thread collective group for
//!    deterministic `cargo test` numerical parity checks.

pub mod ffi;
pub mod inproc;
pub mod lease;
pub mod rdma;
pub mod reduce;
pub mod tcp;

use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub use inproc::InProcessGroup;
pub use lease::{LeaseMetadata, RdmaCommunicatorLease};
pub use rdma::{
    PipelineFrame, RDMA_FRAME_MAX_BYTES, RDMA_PIPELINE_DEPTH, RailSlice, RdmaGroup,
    STRIPE_THRESHOLD_BYTES, WrDirection,
};
pub use reduce::{all_reduce_max_sum_exp, sum_inplace_f32};
pub use tcp::TcpGroup;

/// Errors returned by collective and transport operations.
#[derive(Debug, thiserror::Error)]
pub enum RdmaError {
    #[error("RDMA transport unavailable on this host")]
    Unavailable,
    #[error("RDMA communicator already in use on this host (lock: {}, owner: {owner})", path.display())]
    CommunicatorBusy { owner: String, path: PathBuf },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("RDMA verbs error: {0}")]
    Verbs(String),
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("peer disconnected")]
    Disconnected,
    #[error("operation timed out")]
    Timeout,
}

pub type Result<T> = std::result::Result<T, RdmaError>;

/// Transport selection policy for [`init_group`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TransportKind {
    /// Use RDMA when active devices are available, otherwise fall back to TCP.
    #[default]
    Auto,
    /// Require native RDMA; return `Err(RdmaError::Unavailable)` if unavailable.
    Rdma,
    /// Use persistent full-duplex `TCP_NODELAY` sockets.
    Tcp,
    /// Use in-process shared-memory collectives (single-rank via `init_group`,
    /// or multi-rank via [`InProcessGroup::pair`] / [`InProcessGroup::world`]).
    InProcess,
}

/// Configuration for initializing a distributed [`CollectiveGroup`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterConfig {
    pub rank: usize,
    pub world_size: usize,
    /// Coordinator TCP address (e.g. `"192.168.100.1:29500"`).
    /// Rank 0 binds and listens on this address; ranks `1..N` connect with exponential retry.
    pub coordinator_addr: String,
    /// Optional explicit RDMA device list (e.g. `["rdma_en2", "rdma_en3"]`).
    /// Empty means auto-discover all active RDMA devices on macOS.
    pub rdma_devices: Vec<String>,
    pub transport: TransportKind,
    pub connect_timeout_secs: u64,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            rank: 0,
            world_size: 1,
            coordinator_addr: "127.0.0.1:29500".to_string(),
            rdma_devices: Vec::new(),
            transport: TransportKind::Auto,
            connect_timeout_secs: 30,
        }
    }
}

/// Metadata describing a discovered RDMA device on the local host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RdmaDeviceInfo {
    pub name: String,
    pub active_mtu: u32,
    pub link_active: bool,
    pub gid_index: i32,
    pub gid_hex: String,
}

/// Returns `true` if `/usr/lib/librdma.dylib` is available and at least one RDMA port is active.
/// Safe to call on both macOS (even when `rdma_ctl` is disabled) and Linux.
pub fn rdma_available() -> bool {
    ffi::rdma_available()
}

/// Lists discovered RDMA devices on the local host.
/// Safe to call on both macOS and Linux (returns an empty `Vec` when unavailable).
pub fn list_rdma_devices() -> Vec<RdmaDeviceInfo> {
    ffi::list_rdma_devices()
}

/// Unified synchronous collective communication interface implemented by
/// [`RdmaGroup`], [`TcpGroup`], and [`InProcessGroup`].
pub trait CollectiveGroup: Send + Sync {
    /// Zero-based rank of this process/thread within the group.
    fn rank(&self) -> usize;

    /// Total number of ranks in the group.
    fn world_size(&self) -> usize;

    /// Short backend identifier: `"rdma"`, `"tcp"`, or `"inproc"`.
    fn backend_name(&self) -> &'static str;

    /// Number of parallel transport rails (e.g. `2` for dual-cable TB5 RDMA, `1` for TCP/inproc).
    fn num_rails(&self) -> usize;

    /// Global synchronization barrier across all ranks.
    fn barrier(&self) -> Result<()>;

    /// Broadcasts `buf` from `root` to all ranks. All ranks must pass slices of equal length.
    fn broadcast_bytes(&self, buf: &mut [u8], root: usize) -> Result<()>;

    /// Gathers `send` from every rank into `recv` ordered by rank (`0..world_size`).
    /// Requires `recv.len() == send.len() * world_size()`.
    fn all_gather_bytes(&self, send: &[u8], recv: &mut [u8]) -> Result<()>;

    /// One-way gather from all ranks to rank 0 ONLY.
    ///
    /// - Rank 0 MUST pass `Some(recv)` with `recv.len() == send.len() * world_size()`.
    ///   Rank 0 copies its own `send` into slot 0 and receives slots `1..world_size`
    ///   from peers, sending **zero bytes** back to worker ranks.
    /// - Non-zero ranks pass `None` (or an ignored slice, which is never mutated) and
    ///   send `send` to rank 0 only.
    fn gather_to_rank0_bytes(&self, send: &[u8], recv_rank0: Option<&mut [u8]>) -> Result<()>;

    /// One-way FP32 gather from all ranks to rank 0 ONLY (cuts LM-head vocab gather
    /// traffic in half compared to `all_gather_bytes`).
    ///
    /// Rank 0 passes `Some(recv)` of length `send.len() * world_size()`; non-zero ranks
    /// pass `None` (never mutated).
    fn gather_to_rank0_f32(&self, send: &[f32], recv_rank0: Option<&mut [f32]>) -> Result<()> {
        let send_bytes: &[u8] = bytemuck::cast_slice(send);
        let recv_bytes: Option<&mut [u8]> = recv_rank0.map(bytemuck::cast_slice_mut);
        self.gather_to_rank0_bytes(send_bytes, recv_bytes)
    }

    /// Full-duplex simultaneous send+recv with `peer`. Requires `send.len() == recv.len()`.
    fn exchange_peer_bytes(&self, peer: usize, send: &[u8], recv: &mut [u8]) -> Result<()>;

    /// Deterministic FP32-accumulated BF16 elementwise sum AllReduce over raw `half::bf16` bits.
    /// Produces bit-identical output across all ranks.
    fn all_reduce_sum_bf16(&self, data: &mut [u16]) -> Result<()>;

    /// Deterministic rank-ordered FP32 elementwise sum AllReduce.
    /// Produces bit-identical output across all ranks.
    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()>;

    /// Deterministic rank-ordered FP32 elementwise maximum AllReduce.
    /// Produces bit-identical output across all ranks.
    fn all_reduce_max_f32(&self, data: &mut [f32]) -> Result<()>;

    /// Convenience helper: broadcasts a `u32` slice from `root` to all ranks (little-endian).
    fn broadcast_u32_slice(&self, data: &mut [u32], root: usize) -> Result<()> {
        if cfg!(target_endian = "little") {
            self.broadcast_bytes(bytemuck::cast_slice_mut(data), root)
        } else {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for &v in data.iter() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.broadcast_bytes(&mut bytes, root)?;
            for (dst, chunk) in data.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(())
        }
    }

    /// Length-prefixed variable-size byte vector broadcast from `root` to all ranks.
    /// Ideal for control commands (e.g. serialized `StepCommand`).
    fn broadcast_vec(&self, data: Vec<u8>, root: usize) -> Result<Vec<u8>> {
        if root >= self.world_size() {
            return Err(RdmaError::Protocol(format!(
                "broadcast root {} out of range (world_size={})",
                root,
                self.world_size()
            )));
        }
        let mut len_buf = if self.rank() == root {
            (data.len() as u64).to_le_bytes()
        } else {
            [0u8; 8]
        };
        self.broadcast_bytes(&mut len_buf, root)?;
        let len = u64::from_le_bytes(len_buf) as usize;
        let mut out = if self.rank() == root {
            data
        } else {
            vec![0u8; len]
        };
        if out.len() != len {
            return Err(RdmaError::ShapeMismatch(format!(
                "broadcast_vec length mismatch: expected {len}, got {}",
                out.len()
            )));
        }
        if len > 0 {
            self.broadcast_bytes(&mut out, root)?;
        }
        Ok(out)
    }

    /// Alias for [`Self::broadcast_vec`] for broadcasting length-prefixed serialized structs.
    fn broadcast_struct_bytes(&self, data: Vec<u8>, root: usize) -> Result<Vec<u8>> {
        self.broadcast_vec(data, root)
    }
}

/// Initializes a [`CollectiveGroup`] according to `cfg`.
pub fn init_group(cfg: &ClusterConfig) -> Result<Arc<dyn CollectiveGroup>> {
    if cfg.world_size == 0 {
        return Err(RdmaError::Protocol("world_size must be >= 1".to_string()));
    }
    if cfg.rank >= cfg.world_size {
        return Err(RdmaError::Protocol(format!(
            "rank {} out of range for world_size {}",
            cfg.rank, cfg.world_size
        )));
    }

    match cfg.transport {
        TransportKind::InProcess => {
            if cfg.world_size == 1 {
                let mut groups = InProcessGroup::world(1);
                Ok(Arc::new(groups.pop().expect("single rank")))
            } else {
                Err(RdmaError::Protocol(
                    "InProcess transport with world_size > 1 must be created via \
                     InProcessGroup::pair() or InProcessGroup::world(n)"
                        .to_string(),
                ))
            }
        }
        TransportKind::Tcp => Ok(Arc::new(TcpGroup::init(cfg)?)),
        TransportKind::Rdma => Ok(Arc::new(RdmaGroup::init(cfg)?)),
        TransportKind::Auto => {
            if rdma::has_usable_rdma_devices(&cfg.rdma_devices) {
                match RdmaGroup::init(cfg) {
                    Ok(g) => Ok(Arc::new(g)),
                    Err(RdmaError::Unavailable) => {
                        tracing::warn!(
                            "RDMA unavailable during auto-init; falling back to TCP transport"
                        );
                        Ok(Arc::new(TcpGroup::init(cfg)?))
                    }
                    Err(e) => Err(e),
                }
            } else {
                tracing::debug!("No active RDMA devices detected; selecting TCP transport");
                Ok(Arc::new(TcpGroup::init(cfg)?))
            }
        }
    }
}

/// Wire protocol version for [`ClusterCapabilities`] startup negotiation.
pub const CLUSTER_CAP_PROTOCOL_VERSION: u32 = 1;

/// Fixed little-endian serialized byte size of [`ClusterCapabilities`].
pub const CLUSTER_CAP_WIRE_BYTES: usize = 32;

/// Transport tag for [`ClusterCapabilities::transport_kind`] (`inproc`).
pub const TRANSPORT_TAG_INPROC: u8 = 0;
/// Transport tag for [`ClusterCapabilities::transport_kind`] (`tcp`).
pub const TRANSPORT_TAG_TCP: u8 = 1;
/// Transport tag for [`ClusterCapabilities::transport_kind`] (`rdma`).
pub const TRANSPORT_TAG_RDMA: u8 = 2;

/// Fixed-size cluster startup capability descriptor exchanged across all ranks via
/// [`negotiate_cluster_capabilities`] so ranks can never silently diverge on collective
/// schedules or model shapes and deadlock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterCapabilities {
    pub protocol_version: u32,
    pub world_size: u32,
    /// `0 = inproc`, `1 = tcp`, `2 = rdma`.
    pub transport_kind: u8,
    pub fast_sync: bool,
    pub ced_prefill: bool,
    pub bos_sink_guard: bool,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
}

impl ClusterCapabilities {
    /// Converts a [`CollectiveGroup::backend_name`] (`"inproc"`, `"tcp"`, `"rdma"`)
    /// into its wire `transport_kind` tag.
    pub fn transport_tag_from_backend(backend_name: &str) -> Result<u8> {
        match backend_name {
            "inproc" => Ok(TRANSPORT_TAG_INPROC),
            "tcp" => Ok(TRANSPORT_TAG_TCP),
            "rdma" => Ok(TRANSPORT_TAG_RDMA),
            other => Err(RdmaError::Protocol(format!(
                "unknown collective backend name '{other}' for ClusterCapabilities"
            ))),
        }
    }

    /// Human-readable transport name for a `transport_kind` wire tag.
    pub fn transport_tag_name(tag: u8) -> &'static str {
        match tag {
            TRANSPORT_TAG_INPROC => "inproc",
            TRANSPORT_TAG_TCP => "tcp",
            TRANSPORT_TAG_RDMA => "rdma",
            _ => "unknown",
        }
    }

    /// Encodes this capability struct into a fixed 32-byte little-endian wire payload.
    pub fn to_le_bytes(&self) -> [u8; CLUSTER_CAP_WIRE_BYTES] {
        let mut out = [0u8; CLUSTER_CAP_WIRE_BYTES];
        out[0..4].copy_from_slice(&self.protocol_version.to_le_bytes());
        out[4..8].copy_from_slice(&self.world_size.to_le_bytes());
        out[8] = self.transport_kind;
        out[9] = u8::from(self.fast_sync);
        out[10] = u8::from(self.ced_prefill);
        out[11] = u8::from(self.bos_sink_guard);
        out[12..16].copy_from_slice(&self.num_layers.to_le_bytes());
        out[16..20].copy_from_slice(&self.hidden_size.to_le_bytes());
        out[20..24].copy_from_slice(&self.vocab_size.to_le_bytes());
        // Bytes 24..32 reserved (zero-initialized).
        out
    }

    /// Decodes a fixed 32-byte little-endian wire payload into [`ClusterCapabilities`].
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != CLUSTER_CAP_WIRE_BYTES {
            return Err(RdmaError::ShapeMismatch(format!(
                "ClusterCapabilities wire payload must be {CLUSTER_CAP_WIRE_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        let decode_bool = |b: u8, field: &str| -> Result<bool> {
            match b {
                0 => Ok(false),
                1 => Ok(true),
                other => Err(RdmaError::Protocol(format!(
                    "invalid boolean byte {other} for ClusterCapabilities.{field}"
                ))),
            }
        };
        Ok(Self {
            protocol_version: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            world_size: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            transport_kind: bytes[8],
            fast_sync: decode_bool(bytes[9], "fast_sync")?,
            ced_prefill: decode_bool(bytes[10], "ced_prefill")?,
            bos_sink_guard: decode_bool(bytes[11], "bos_sink_guard")?,
            num_layers: u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            hidden_size: u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            vocab_size: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
        })
    }
}

/// Result of [`negotiate_cluster_capabilities`] after validating hard invariants across
/// all ranks and applying an intersection (logical AND) vote to feature toggles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgreedClusterCapabilities {
    /// Agreed capability snapshot, guaranteed identical across every rank.
    pub agreed: ClusterCapabilities,
    /// `true` if ranks disagreed on `fast_sync` and the cluster downgraded it to `false`.
    pub fast_sync_downgraded: bool,
    /// `true` if ranks disagreed on `ced_prefill` and the cluster downgraded it to `false`.
    pub ced_prefill_downgraded: bool,
    /// `true` if ranks disagreed on `bos_sink_guard` and the cluster downgraded it to `false`.
    pub bos_sink_guard_downgraded: bool,
}

impl AgreedClusterCapabilities {
    /// Returns `true` if any optional feature toggle was downgraded by the cross-rank vote.
    pub fn any_downgraded(&self) -> bool {
        self.fast_sync_downgraded || self.ced_prefill_downgraded || self.bos_sink_guard_downgraded
    }
}

/// Exchanges [`ClusterCapabilities`] across all ranks using `group.all_gather_bytes`
/// (ported from oMLX `_agree_across_ranks` #3521):
///
/// - **Hard-fails** with a descriptive [`RdmaError::Protocol`] if any rank disagrees on
///   `protocol_version`, `world_size`, `transport_kind`, `num_layers`, `hidden_size`, or
///   `vocab_size` (or if `world_size` does not match `group.world_size()`).
/// - **Intersection vote (AND across all ranks)** for feature toggles (`fast_sync`,
///   `ced_prefill`, `bos_sink_guard`), returning the agreed flags together with per-flag
///   downgrade indicators so callers can log a clear warning.
pub fn negotiate_cluster_capabilities(
    group: &dyn CollectiveGroup,
    local: &ClusterCapabilities,
) -> Result<AgreedClusterCapabilities> {
    let ws = group.world_size();
    let local_bytes = local.to_le_bytes();
    let mut gathered = vec![0u8; CLUSTER_CAP_WIRE_BYTES * ws];
    group.all_gather_bytes(&local_bytes, &mut gathered)?;

    let mut all_caps = Vec::with_capacity(ws);
    for r in 0..ws {
        let start = r * CLUSTER_CAP_WIRE_BYTES;
        let cap = ClusterCapabilities::from_le_bytes(&gathered[start..start + CLUSTER_CAP_WIRE_BYTES])?;
        all_caps.push(cap);
    }

    let r0 = all_caps[0];
    if r0.world_size as usize != ws {
        return Err(RdmaError::Protocol(format!(
            "cluster capability mismatch on 'world_size': rank 0 advertised {}, collective group has {ws}",
            r0.world_size
        )));
    }
    if r0.protocol_version != CLUSTER_CAP_PROTOCOL_VERSION {
        return Err(RdmaError::Protocol(format!(
            "unsupported cluster capability protocol_version {}: expected {CLUSTER_CAP_PROTOCOL_VERSION}",
            r0.protocol_version
        )));
    }

    for (r, cap) in all_caps.iter().enumerate().skip(1) {
        if cap.protocol_version != r0.protocol_version {
            return Err(RdmaError::Protocol(format!(
                "cluster capability mismatch on 'protocol_version': rank 0 has {}, rank {r} has {}",
                r0.protocol_version, cap.protocol_version
            )));
        }
        if cap.world_size != r0.world_size {
            return Err(RdmaError::Protocol(format!(
                "cluster capability mismatch on 'world_size': rank 0 has {}, rank {r} has {}",
                r0.world_size, cap.world_size
            )));
        }
        if cap.transport_kind != r0.transport_kind {
            return Err(RdmaError::Protocol(format!(
                "cluster capability mismatch on 'transport_kind': rank 0 has {} ({}), rank {r} has {} ({})",
                r0.transport_kind,
                ClusterCapabilities::transport_tag_name(r0.transport_kind),
                cap.transport_kind,
                ClusterCapabilities::transport_tag_name(cap.transport_kind),
            )));
        }
        if cap.num_layers != r0.num_layers {
            return Err(RdmaError::Protocol(format!(
                "cluster capability mismatch on 'num_layers': rank 0 has {}, rank {r} has {}",
                r0.num_layers, cap.num_layers
            )));
        }
        if cap.hidden_size != r0.hidden_size {
            return Err(RdmaError::Protocol(format!(
                "cluster capability mismatch on 'hidden_size': rank 0 has {}, rank {r} has {}",
                r0.hidden_size, cap.hidden_size
            )));
        }
        if cap.vocab_size != r0.vocab_size {
            return Err(RdmaError::Protocol(format!(
                "cluster capability mismatch on 'vocab_size': rank 0 has {}, rank {r} has {}",
                r0.vocab_size, cap.vocab_size
            )));
        }
    }

    let fast_sync = all_caps.iter().all(|c| c.fast_sync);
    let ced_prefill = all_caps.iter().all(|c| c.ced_prefill);
    let bos_sink_guard = all_caps.iter().all(|c| c.bos_sink_guard);

    let fast_sync_downgraded = !fast_sync && all_caps.iter().any(|c| c.fast_sync);
    let ced_prefill_downgraded = !ced_prefill && all_caps.iter().any(|c| c.ced_prefill);
    let bos_sink_guard_downgraded = !bos_sink_guard && all_caps.iter().any(|c| c.bos_sink_guard);

    Ok(AgreedClusterCapabilities {
        agreed: ClusterCapabilities {
            protocol_version: r0.protocol_version,
            world_size: r0.world_size,
            transport_kind: r0.transport_kind,
            fast_sync,
            ced_prefill,
            bos_sink_guard,
            num_layers: r0.num_layers,
            hidden_size: r0.hidden_size,
            vocab_size: r0.vocab_size,
        },
        fast_sync_downgraded,
        ced_prefill_downgraded,
        bos_sink_guard_downgraded,
    })
}
