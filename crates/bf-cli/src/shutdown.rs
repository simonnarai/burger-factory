//! Graceful process shutdown on `SIGTERM`/`SIGINT` with a `SIGALRM` hard-exit
//! escape hatch to guarantee Apple Silicon Metal residency sets unwind cleanly
//! without hanging forever on a wedged GPU queue or dead RDMA rail.
//!
//! # Lifecycle
//! 1. Call [`install_shutdown_handlers`] (or [`install_shutdown_handlers_from_env`])
//!    at startup of `bf serve` or `bf worker`.
//! 2. On the **first** `SIGTERM` or `SIGINT`:
//!    - Atomically sets the process shutdown flag.
//!    - Arms `libc::alarm(alarm_secs)` with a strictly async-signal-safe
//!      `SIGALRM` handler that writes a diagnostic to stderr and calls
//!      `libc::_exit(128 + sig)`.
//!    - Writes one byte to a non-blocking self-pipe so the async
//!      [`tokio::sync::Notify`] wakes without invoking any non-async-signal-safe
//!      code inside the signal handler.
//! 3. On a **second** `SIGTERM` or `SIGINT` while shutdown is already underway:
//!    - Immediately writes a diagnostic to stderr and calls `libc::_exit(128 + sig)`.
//! 4. After all `Drop`s have released the model, Metal residency sets, and RDMA
//!    group, call [`ShutdownHandle::disarm_alarm`] / [`disarm_alarm`] right
//!    before returning from `main`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};

use tokio::sync::Notify;

/// Default `SIGALRM` hard-exit timeout in seconds while releasing Metal memory.
pub(crate) const DEFAULT_SHUTDOWN_TIMEOUT_SECS: u32 = 10;

/// Environment variable overriding the `SIGALRM` shutdown timeout in seconds.
/// Setting `BF_SHUTDOWN_TIMEOUT_SECS=0` disables the hard-exit alarm.
pub(crate) const SHUTDOWN_TIMEOUT_ENV: &str = "BF_SHUTDOWN_TIMEOUT_SECS";

#[cfg(unix)]
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
static ALARM_SECS: AtomicU32 = AtomicU32::new(DEFAULT_SHUTDOWN_TIMEOUT_SECS);
#[cfg(unix)]
static WAKE_PIPE_WRITE_FD: AtomicI32 = AtomicI32::new(-1);

/// Result of applying a termination signal to a shutdown flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SignalAction {
    /// First signal: start graceful unwind and arm `SIGALRM` for `alarm_secs`.
    InitiateGraceful { alarm_secs: u32 },
    /// Second signal while already shutting down: immediately hard-exit.
    HardExit,
}

/// Pure atomic state transition executed by the termination signal handler.
///
/// Strictly async-signal-safe (single atomic `swap`).
#[inline]
pub(crate) fn transition_signal_flag(flag: &AtomicBool, alarm_secs: u32) -> SignalAction {
    if flag.swap(true, Ordering::SeqCst) {
        SignalAction::HardExit
    } else {
        SignalAction::InitiateGraceful { alarm_secs }
    }
}

/// Parse `BF_SHUTDOWN_TIMEOUT_SECS` from an optional raw string.
///
/// - Missing, empty, or invalid values fall back to [`DEFAULT_SHUTDOWN_TIMEOUT_SECS`] (`10`).
/// - `"0"` disables the `SIGALRM` hard-exit escape hatch.
pub(crate) fn parse_shutdown_timeout_secs(raw: Option<&str>) -> u32 {
    raw.and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_SHUTDOWN_TIMEOUT_SECS)
}

/// Resolve the shutdown hard-exit timeout from `BF_SHUTDOWN_TIMEOUT_SECS`.
pub(crate) fn resolve_shutdown_timeout_secs() -> u32 {
    let raw = std::env::var(SHUTDOWN_TIMEOUT_ENV).ok();
    parse_shutdown_timeout_secs(raw.as_deref())
}

/// Disarm any pending `SIGALRM` hard-exit timer.
///
/// Call right before normal `main` return after `Drop` has released Metal
/// residency sets and RDMA resources.
pub(crate) fn disarm_alarm() {
    #[cfg(unix)]
    {
        // SAFETY: `libc::alarm(0)` cancels any pending SIGALRM timer for this process.
        unsafe {
            libc::alarm(0);
        }
    }
}

#[cfg(unix)]
extern "C" fn handle_termination_signal(sig: libc::c_int) {
    // Strictly async-signal-safe: only atomics, libc::write, libc::alarm, libc::_exit.
    let alarm_secs = ALARM_SECS.load(Ordering::Relaxed);
    match transition_signal_flag(&SHUTDOWN_REQUESTED, alarm_secs) {
        SignalAction::HardExit => {
            const MSG: &[u8] = b"[bf] second shutdown signal received; hard-exiting\n";
            // SAFETY: `libc::write` and `libc::_exit` are POSIX async-signal-safe.
            unsafe {
                let _ = libc::write(libc::STDERR_FILENO, MSG.as_ptr().cast(), MSG.len());
                libc::_exit(128 + sig);
            }
        }
        SignalAction::InitiateGraceful { alarm_secs } => {
            if alarm_secs > 0 {
                // SAFETY: `libc::alarm` is POSIX async-signal-safe.
                unsafe {
                    libc::alarm(alarm_secs);
                }
            }
            let wake_fd = WAKE_PIPE_WRITE_FD.load(Ordering::Acquire);
            if wake_fd >= 0 {
                let byte: u8 = 1;
                // SAFETY: `libc::write` to a non-blocking pipe fd is POSIX async-signal-safe.
                unsafe {
                    let _ = libc::write(wake_fd, (&byte as *const u8).cast(), 1);
                }
            }
        }
    }
}

#[cfg(unix)]
extern "C" fn handle_sigalrm(sig: libc::c_int) {
    // Strictly async-signal-safe: only libc::write and libc::_exit.
    const MSG: &[u8] = b"[bf] shutdown timed out releasing Metal memory; hard-exiting\n";
    // SAFETY: `libc::write` and `libc::_exit` are POSIX async-signal-safe.
    unsafe {
        let _ = libc::write(libc::STDERR_FILENO, MSG.as_ptr().cast(), MSG.len());
        libc::_exit(128 + sig);
    }
}

#[cfg(unix)]
fn install_signal_action(sig: libc::c_int, handler: extern "C" fn(libc::c_int)) {
    // SAFETY: `sigaction` struct is zero-initialized, `sa_mask` is cleared with
    // `sigemptyset`, and `handler` is a valid `extern "C" fn(c_int)` pointer.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handler as *const () as libc::sighandler_t;
        libc::sigemptyset(&mut sa.sa_mask);
        // Do not set SA_RESTART so blocking syscalls observe EINTR on shutdown.
        sa.sa_flags = 0;
        let _ = libc::sigaction(sig, &sa, std::ptr::null_mut());
    }
}

#[cfg(unix)]
fn create_wake_pipe() -> Option<(libc::c_int, libc::c_int)> {
    let mut fds = [0 as libc::c_int; 2];
    // SAFETY: `fds` is a valid 2-element buffer for `libc::pipe`.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return None;
    }
    let read_fd = fds[0];
    let write_fd = fds[1];
    // SAFETY: Setting FD_CLOEXEC / O_NONBLOCK on freshly created pipe descriptors.
    unsafe {
        let _ = libc::fcntl(read_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        let _ = libc::fcntl(write_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        let flags = libc::fcntl(write_fd, libc::F_GETFL);
        if flags >= 0 {
            let _ = libc::fcntl(write_fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
    }
    Some((read_fd, write_fd))
}

struct ShutdownState {
    requested: AtomicBool,
    use_global_signal: bool,
    alarm_secs: u32,
    notify: Notify,
    #[cfg(unix)]
    pipe_write_fd: AtomicI32,
}

#[cfg(unix)]
impl Drop for ShutdownState {
    fn drop(&mut self) {
        if self.use_global_signal {
            let fd = self.pipe_write_fd.swap(-1, Ordering::AcqRel);
            if fd >= 0 {
                let _ = WAKE_PIPE_WRITE_FD.compare_exchange(
                    fd,
                    -1,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
                // SAFETY: `fd` was owned by this `ShutdownState` and detached
                // from `WAKE_PIPE_WRITE_FD`; closing it causes the watcher thread
                // to observe EOF and exit cleanly.
                unsafe {
                    libc::close(fd);
                }
            }
        }
    }
}

/// Handle to graceful shutdown state and the `SIGALRM` hard-exit escape hatch.
#[derive(Clone)]
pub(crate) struct ShutdownHandle {
    state: Arc<ShutdownState>,
}

impl ShutdownHandle {
    #[cfg(test)]
    fn new_local(alarm_secs: u32) -> Self {
        Self {
            state: Arc::new(ShutdownState {
                requested: AtomicBool::new(false),
                use_global_signal: false,
                alarm_secs,
                notify: Notify::new(),
                #[cfg(unix)]
                pipe_write_fd: AtomicI32::new(-1),
            }),
        }
    }

    /// Configured `SIGALRM` hard-exit timeout in seconds (`0` = disabled).
    pub(crate) fn alarm_secs(&self) -> u32 {
        self.state.alarm_secs
    }

    /// Returns `true` once shutdown has been requested by signal or programmatically.
    pub(crate) fn is_requested(&self) -> bool {
        if self.state.requested.load(Ordering::Acquire) {
            return true;
        }
        #[cfg(unix)]
        if self.state.use_global_signal && SHUTDOWN_REQUESTED.load(Ordering::Acquire) {
            return true;
        }
        false
    }

    /// Borrow the underlying `AtomicBool` checked by synchronous worker loops.
    pub(crate) fn flag(&self) -> &AtomicBool {
        #[cfg(unix)]
        if self.state.use_global_signal {
            return &SHUTDOWN_REQUESTED;
        }
        &self.state.requested
    }

    /// Programmatically trigger graceful shutdown (e.g. when a peer rank is lost),
    /// arming the `SIGALRM` escape hatch on the first transition and waking all
    /// async waiters.
    pub(crate) fn trigger(&self) {
        let _ = self.state.requested.swap(true, Ordering::SeqCst);
        #[cfg(unix)]
        if self.state.use_global_signal {
            if let SignalAction::InitiateGraceful { alarm_secs } =
                transition_signal_flag(&SHUTDOWN_REQUESTED, self.state.alarm_secs)
            {
                if alarm_secs > 0 {
                    // SAFETY: `libc::alarm` arms the SIGALRM watchdog timer.
                    unsafe {
                        libc::alarm(alarm_secs);
                    }
                }
            }
        }
        self.state.notify.notify_waiters();
    }

    /// Asynchronously wait until shutdown is requested.
    pub(crate) async fn notified(&self) {
        loop {
            let notified = self.state.notify.notified();
            tokio::pin!(notified);
            // Register the waiter before checking the atomic flag to prevent
            // lost wakeups if `trigger()` or a signal fires concurrently.
            notified.as_mut().enable();
            if self.is_requested() {
                return;
            }
            notified.await;
        }
    }

    /// Disarm any pending `SIGALRM` hard-exit timer once cleanup is complete.
    pub(crate) fn disarm_alarm(&self) {
        if self.state.use_global_signal {
            disarm_alarm();
        }
    }
}

/// Install process-wide `SIGTERM`, `SIGINT`, and `SIGALRM` handlers with a
/// hard-exit watchdog timeout of `alarm_secs` seconds (`0` disables the alarm).
pub(crate) fn install_shutdown_handlers(alarm_secs: u32) -> ShutdownHandle {
    #[cfg(unix)]
    {
        SHUTDOWN_REQUESTED.store(false, Ordering::SeqCst);
        ALARM_SECS.store(alarm_secs, Ordering::SeqCst);
        disarm_alarm();

        let wake_pipe = create_wake_pipe();
        let write_fd = wake_pipe.map(|(_, w)| w).unwrap_or(-1);
        let prev_fd = WAKE_PIPE_WRITE_FD.swap(write_fd, Ordering::AcqRel);
        if prev_fd >= 0 {
            // SAFETY: Replacing a prior wake pipe descriptor on reinstall.
            unsafe {
                libc::close(prev_fd);
            }
        }

        install_signal_action(libc::SIGALRM, handle_sigalrm);
        install_signal_action(libc::SIGTERM, handle_termination_signal);
        install_signal_action(libc::SIGINT, handle_termination_signal);

        let state = Arc::new(ShutdownState {
            requested: AtomicBool::new(false),
            use_global_signal: true,
            alarm_secs,
            notify: Notify::new(),
            pipe_write_fd: AtomicI32::new(write_fd),
        });

        if let Some((read_fd, _)) = wake_pipe {
            let watcher_state = Arc::clone(&state);
            let _ = std::thread::Builder::new()
                .name("bf-signal-watcher".to_string())
                .spawn(move || {
                    let mut buf = [0u8; 32];
                    loop {
                        // SAFETY: Blocking read on owned pipe read descriptor.
                        let n = unsafe { libc::read(read_fd, buf.as_mut_ptr().cast(), buf.len()) };
                        if n > 0 {
                            watcher_state.requested.store(true, Ordering::SeqCst);
                            watcher_state.notify.notify_waiters();
                        } else if n == 0 {
                            break;
                        } else {
                            let err = std::io::Error::last_os_error();
                            if err.raw_os_error() == Some(libc::EINTR) {
                                continue;
                            }
                            break;
                        }
                    }
                    // SAFETY: Watcher thread exclusively owns `read_fd`.
                    unsafe {
                        libc::close(read_fd);
                    }
                });
        }

        ShutdownHandle { state }
    }

    #[cfg(not(unix))]
    {
        let state = Arc::new(ShutdownState {
            requested: AtomicBool::new(false),
            use_global_signal: false,
            alarm_secs,
            notify: Notify::new(),
        });
        ShutdownHandle { state }
    }
}

/// Install shutdown handlers using `BF_SHUTDOWN_TIMEOUT_SECS` (default `10`s).
pub(crate) fn install_shutdown_handlers_from_env() -> ShutdownHandle {
    install_shutdown_handlers(resolve_shutdown_timeout_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_shutdown_timeout_secs_handles_default_valid_zero_and_invalid() {
        assert_eq!(parse_shutdown_timeout_secs(None), DEFAULT_SHUTDOWN_TIMEOUT_SECS);
        assert_eq!(parse_shutdown_timeout_secs(Some("")), DEFAULT_SHUTDOWN_TIMEOUT_SECS);
        assert_eq!(parse_shutdown_timeout_secs(Some("   ")), DEFAULT_SHUTDOWN_TIMEOUT_SECS);
        assert_eq!(parse_shutdown_timeout_secs(Some("abc")), DEFAULT_SHUTDOWN_TIMEOUT_SECS);
        assert_eq!(parse_shutdown_timeout_secs(Some("-5")), DEFAULT_SHUTDOWN_TIMEOUT_SECS);
        assert_eq!(
            parse_shutdown_timeout_secs(Some("99999999999999999999")),
            DEFAULT_SHUTDOWN_TIMEOUT_SECS
        );
        assert_eq!(parse_shutdown_timeout_secs(Some("0")), 0);
        assert_eq!(parse_shutdown_timeout_secs(Some("1")), 1);
        assert_eq!(parse_shutdown_timeout_secs(Some(" 25 ")), 25);
    }

    #[test]
    fn resolve_shutdown_timeout_secs_reads_env_override() {
        let old = std::env::var_os(SHUTDOWN_TIMEOUT_ENV);
        // SAFETY: Test-only env mutation restored before exit.
        unsafe {
            std::env::set_var(SHUTDOWN_TIMEOUT_ENV, "17");
        }
        assert_eq!(resolve_shutdown_timeout_secs(), 17);
        unsafe {
            std::env::set_var(SHUTDOWN_TIMEOUT_ENV, "0");
        }
        assert_eq!(resolve_shutdown_timeout_secs(), 0);
        match old {
            Some(v) => unsafe {
                std::env::set_var(SHUTDOWN_TIMEOUT_ENV, v);
            },
            None => unsafe {
                std::env::remove_var(SHUTDOWN_TIMEOUT_ENV);
            },
        }
    }

    #[test]
    fn signal_flag_transitions_graceful_then_hard_exit() {
        let flag = AtomicBool::new(false);
        assert!(!flag.load(Ordering::Acquire));

        assert_eq!(
            transition_signal_flag(&flag, 10),
            SignalAction::InitiateGraceful { alarm_secs: 10 }
        );
        assert!(flag.load(Ordering::Acquire));

        // Second signal while already shutting down must hard-exit.
        assert_eq!(transition_signal_flag(&flag, 10), SignalAction::HardExit);
        assert!(flag.load(Ordering::Acquire));

        // Third signal stays hard-exit.
        assert_eq!(transition_signal_flag(&flag, 10), SignalAction::HardExit);
    }

    #[tokio::test]
    async fn shutdown_handle_flag_and_async_notify_transitions() {
        let handle = ShutdownHandle::new_local(12);
        assert_eq!(handle.alarm_secs(), 12);
        assert!(!handle.is_requested());
        assert!(!handle.flag().load(Ordering::Acquire));

        let waiter_handle = handle.clone();
        let waiter = tokio::spawn(async move {
            waiter_handle.notified().await;
            waiter_handle.is_requested()
        });

        tokio::task::yield_now().await;
        handle.trigger();
        assert!(handle.is_requested());
        assert!(handle.flag().load(Ordering::Acquire));
        assert!(waiter.await.expect("waiter task should finish"));

        // Subsequent `notified()` resolves immediately without blocking.
        handle.notified().await;
        handle.disarm_alarm();
        disarm_alarm();
    }
}
