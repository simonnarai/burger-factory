//! Single-RDMA-communicator-per-host kernel lease (`RdmaCommunicatorLease`).
//!
//! macOS Thunderbolt RDMA (`librdma.dylib`) suffers lost CQ completions when two
//! processes open RDMA communicators on the same Mac concurrently. This module
//! enforces a process-scoped exclusive `flock(LOCK_EX | LOCK_NB)` kernel lease
//! on `~/.bf/rdma-communicator.lock` (matching oMLX's `jaccl_lease.py` safety
//! contract) so a second RDMA process fails fast with owner diagnostics instead
//! of deadlocking or corrupting completions.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::{RdmaError, Result};

/// Environment variable overriding the default lease lockfile path (`~/.bf/rdma-communicator.lock`).
pub const LEASE_PATH_ENV: &str = "BF_RDMA_LEASE_PATH";

/// Environment variable disabling the per-host RDMA communicator lease when set to `1`/`true`/`yes`.
/// Intended only for controlled multi-rank same-host tests.
pub const DISABLE_LEASE_ENV: &str = "BF_RDMA_DISABLE_LEASE";

/// Diagnostic payload written into the lockfile while a process holds the RDMA lease.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseMetadata {
    pub pid: u32,
    pub role: String,
    pub acquired_at_unix: u64,
}

impl LeaseMetadata {
    fn format_owner(&self) -> String {
        format!(
            "pid={} role={} acquired_at_unix={}",
            self.pid, self.role, self.acquired_at_unix
        )
    }
}

/// Returns `true` when `BF_RDMA_DISABLE_LEASE` is set to a truthy value (`1`, `true`, `yes`).
pub fn is_lease_disabled() -> bool {
    match std::env::var(DISABLE_LEASE_ENV) {
        Ok(val) => matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        ),
        Err(_) => false,
    }
}

/// Resolves the lockfile path from `BF_RDMA_LEASE_PATH` or defaults to `~/.bf/rdma-communicator.lock`.
pub fn default_lease_path() -> PathBuf {
    if let Ok(custom) = std::env::var(LEASE_PATH_ENV) {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join(".bf")
                .join("rdma-communicator.lock");
        }
    }
    std::env::temp_dir().join("bf-rdma-communicator.lock")
}

/// Exclusive POSIX `flock`-backed lease guaranteeing at most one active RDMA communicator
/// per host. Automatically unlocks (`LOCK_UN`) and closes the file descriptor on [`Drop`].
pub struct RdmaCommunicatorLease {
    file: File,
    path: PathBuf,
    metadata: LeaseMetadata,
}

impl RdmaCommunicatorLease {
    /// Acquires the host RDMA communicator lease using the default (or `BF_RDMA_LEASE_PATH`)
    /// lockfile, unless bypassed via `BF_RDMA_DISABLE_LEASE=1`.
    pub fn acquire(role: impl Into<String>) -> Result<Option<Self>> {
        if is_lease_disabled() {
            tracing::warn!(
                "{DISABLE_LEASE_ENV} is set; bypassing single-RDMA-communicator-per-host lease"
            );
            return Ok(None);
        }
        let path = default_lease_path();
        Self::acquire_at(path, role).map(Some)
    }

    /// Acquires an exclusive non-blocking `flock` lease at an explicit `path`.
    ///
    /// Does not consult `BF_RDMA_DISABLE_LEASE`, making it deterministic for unit tests
    /// and explicit lockfile management.
    pub fn acquire_at(path: impl AsRef<Path>, role: impl Into<String>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        // Open WITHOUT truncating so that if another process holds the lock, we can
        // still read its owner diagnostics JSON cleanly.
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;

        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor owned by `file`.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            let raw = err.raw_os_error();
            if err.kind() == std::io::ErrorKind::WouldBlock
                || raw == Some(libc::EWOULDBLOCK)
                || raw == Some(libc::EAGAIN)
            {
                let owner = read_owner_diagnostics(&mut file);
                return Err(RdmaError::CommunicatorBusy { owner, path });
            }
            return Err(RdmaError::Io(err));
        }

        let acquired_at_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let metadata = LeaseMetadata {
            pid: std::process::id(),
            role: role.into(),
            acquired_at_unix,
        };
        let payload = serde_json::to_vec_pretty(&metadata)
            .map_err(|e| RdmaError::Protocol(format!("failed to serialize lease metadata: {e}")))?;

        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&payload)?;
        file.write_all(b"\n")?;
        file.sync_data()?;

        Ok(Self {
            file,
            path,
            metadata,
        })
    }

    /// Lockfile path backing this lease.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Diagnostics metadata written to the lockfile when this lease was acquired.
    pub fn metadata(&self) -> &LeaseMetadata {
        &self.metadata
    }
}

impl Drop for RdmaCommunicatorLease {
    fn drop(&mut self) {
        // SAFETY: `self.file.as_raw_fd()` is a valid open file descriptor until `self.file` drops.
        let _ = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
    }
}

fn read_owner_diagnostics(file: &mut File) -> String {
    if file.seek(SeekFrom::Start(0)).is_err() {
        return "unknown (failed to seek lockfile)".to_string();
    }
    let mut raw = String::new();
    if file.read_to_string(&mut raw).is_err() {
        return "unknown (failed to read lockfile)".to_string();
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "unknown (lock held, diagnostics empty)".to_string();
    }
    if let Ok(meta) = serde_json::from_str::<LeaseMetadata>(trimmed) {
        return meta.format_owner();
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_lock_path(name: &str) -> PathBuf {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir()
            .join(format!("bf-rdma-lease-test-{}-{n}", std::process::id()))
            .join(format!("{name}.lock"))
    }

    #[test]
    fn lease_mutual_exclusion_and_drop_release() {
        let path = unique_lock_path("mutex");

        let lease1 = RdmaCommunicatorLease::acquire_at(&path, "rank0-serve")
            .expect("first acquire must succeed");
        assert_eq!(lease1.path(), path.as_path());
        assert_eq!(lease1.metadata().pid, std::process::id());
        assert_eq!(lease1.metadata().role, "rank0-serve");
        assert!(lease1.metadata().acquired_at_unix > 0);

        // Lockfile on disk must contain valid LeaseMetadata JSON.
        let on_disk = std::fs::read_to_string(&path).expect("read lockfile");
        let parsed: LeaseMetadata =
            serde_json::from_str(&on_disk).expect("lockfile JSON must deserialize");
        assert_eq!(parsed, *lease1.metadata());

        // Second concurrent acquire on a separate open file description must fail with CommunicatorBusy.
        let err = RdmaCommunicatorLease::acquire_at(&path, "rank1-worker")
            .err()
            .expect("second acquire while held must fail");
        match err {
            RdmaError::CommunicatorBusy { owner, path: p } => {
                assert_eq!(p, path);
                let expected_pid = format!("pid={}", std::process::id());
                assert!(
                    owner.contains(&expected_pid),
                    "owner diagnostics should include PID ({expected_pid}), got: {owner}"
                );
                assert!(
                    owner.contains("role=rank0-serve"),
                    "owner diagnostics should include role, got: {owner}"
                );
            }
            other => panic!("expected CommunicatorBusy, got: {other:?}"),
        }

        // Dropping lease1 releases flock(LOCK_UN) and closes the fd so re-acquire succeeds.
        drop(lease1);

        let lease2 = RdmaCommunicatorLease::acquire_at(&path, "rank1-worker")
            .expect("re-acquire after drop must succeed");
        assert_eq!(lease2.metadata().role, "rank1-worker");
        drop(lease2);

        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}
