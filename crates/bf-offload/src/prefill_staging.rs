//! Transient 2-bank zero-eviction prefill staging pool.
//!
//! During long-context prefill, a large fraction of routed experts for a layer
//! are cold. Streaming them through the persistent decode [`crate::expert_pool`]
//! slot table would evict hot resident decode experts. [`PrefillStagingPool`]
//! instead owns two transient Metal buffer banks that hold one layer's
//! non-resident experts at a time, streamed directly from NVMe with parallel
//! `F_NOCACHE + F_RDAHEAD=0` `pread`s on a persistent worker pool.
//! Encoder-half layers (`L0..19`) / small cached deltas can opt into
//! unified-buffer-cache handles (`F_RDAHEAD=0` without `F_NOCACHE=1`) via
//! [`PrefillStagingPool::start_bank_load_with_cache_mode`] /
//! [`prefill_layer_uses_ubc`], while decoder sweeps keep using the `F_NOCACHE`
//! path so they do not pollute UBC.
//!
//! The pool supports double-buffered cross-layer prefetch: [`PrefillStagingPool::start_bank_load`]
//! returns immediately after resolving shard ranges and queueing the I/O jobs,
//! while the caller continues GPU work on resident experts / the other bank.
//! [`PrefillStagingPool::finish_bank_load`] joins the in-flight job and returns
//! the exact `expert_id -> bank_slot` map.
//!
//! All unaligned `F_NOCACHE` reads on macOS bounce through a reusable
//! 4096-byte-page-aligned thread-local buffer so APFS/NVMe always takes the
//! direct-DMA fast path instead of silently falling back to unaligned RMW.

use crate::expert_pool::{
    DECODE_IO_MAX_CHUNK_BYTES, ExpertFileRanges, ExpertLayout, ExpertTensorNames,
    decode_nocache_enabled,
};
use crate::{OffloadError, Result};
use bf_metal::{Buffer, Device};
use bf_weights::SafetensorsStore;
use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

/// Default number of experts per transient prefill bank (2 banks * 96 experts
/// * ~6.4 MiB = ~1.23 GiB transient during prefill, 0 GiB when dropped).
pub const DEFAULT_PREFILL_BANK_SLOTS: usize = 96;

/// Default number of slots in the shared decode TinyLFU probation bank
/// (12 experts * ~17.26 MiB = ~207 MiB total, shared across all layers).
pub const DEFAULT_DECODE_PROBATION_SLOTS: usize = 12;

/// Number of persistent worker threads used for parallel prefill staging reads.
const STAGING_IO_WORKERS: usize = 16;
/// Number of encoder-half layers (`L0..19`) that default to UBC-cached staging
/// handles.
pub const PREFILL_ENCODER_LAYERS: usize = 20;
/// Environment variable overriding whether encoder-half prefill staging uses
/// UBC-cached handles. Enabled by default; set to `0`/`false`/`off` to force
/// the raw `F_NOCACHE` path.
pub const PREFILL_ENCODER_UBC_ENV: &str = "BF_PREFILL_ENCODER_UBC";
/// Maximum prompt token count considered a small incremental prefill turn
/// eligible for UBC-cached (`F_RDAHEAD=0`, `F_NOCACHE=0`) staging handles.
pub const PREFILL_SMALL_UBC_MAX_TOKENS: usize = 1024;
/// Environment variable kill-switch for small incremental prefill UBC staging
/// (`0`/`false`/`off`/`no` disables; enabled by default for `tokens <= 1024`).
pub const PREFILL_SMALL_UBC_ENV: &str = "BF_PREFILL_SMALL_UBC";
/// Page size for aligned `F_NOCACHE` bounce reads.
const PAGE_BYTES: usize = 4096;
/// Size of the reusable thread-local bounce buffer (must be a multiple of
/// [`PAGE_BYTES`]). Larger reads are streamed in chunks of this size.
const BOUNCE_CHUNK_BYTES: usize = 4 * 1024 * 1024;

thread_local! {
    /// Reusable page-aligned scratch for raw E8M0 scale rows.
    static SCALE_SCRATCH: RefCell<AlignedBuf> = RefCell::new(AlignedBuf::new(0));
    /// Reusable page-aligned bounce buffer for unaligned `F_NOCACHE` reads.
static BOUNCE_BUF: RefCell<AlignedBuf> = RefCell::new(AlignedBuf::new(0));
}

/// Parse `BF_PREFILL_ENCODER_UBC`-style values, defaulting to disabled
/// (`F_NOCACHE`). On a ~231+ GiB wired 256 GiB UMA system only ~7 GiB of
/// file-backed UBC remains, so streaming ~20+ GiB of cold encoder experts
/// through UBC thrashes page reclamation and evicts hot decode experts.
pub fn resolve_prefill_encoder_ubc(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(value)
            if value.eq_ignore_ascii_case("1")
                || value.eq_ignore_ascii_case("true")
                || value.eq_ignore_ascii_case("yes")
                || value.eq_ignore_ascii_case("on") =>
        {
            true
        }
        // Default-off: use direct F_NOCACHE DMA unless explicitly opted in.
        _ => false,
    }
}

/// Whether encoder-half prefill staging should use UBC-cached shard handles.
///
/// Defaults to disabled (`F_NOCACHE`); set `BF_PREFILL_ENCODER_UBC=1` (or
/// `true`/`yes`/`on`) to opt into UBC-cached encoder handles.
pub fn prefill_encoder_ubc_enabled() -> bool {
    let raw = std::env::var(PREFILL_ENCODER_UBC_ENV).ok();
    resolve_prefill_encoder_ubc(raw.as_deref())
}

/// Whether `layer_idx` should default to UBC-cached prefill staging handles
/// (`L0..19` encoder-half layers) under the current environment setting.
pub fn prefill_layer_uses_ubc(layer_idx: usize) -> bool {
    layer_idx < PREFILL_ENCODER_LAYERS && prefill_encoder_ubc_enabled()
}

/// Parse `BF_PREFILL_SMALL_UBC`-style values. Defaults to enabled (`true`);
/// only `0`/`false`/`off`/`no` (trimmed, case-insensitive) disable UBC caching
/// for small incremental prefill turns.
pub fn resolve_prefill_small_ubc(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|value| value.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Whether small incremental prefill turns (`tokens <= 1024`) should stage
/// through UBC-cached shard handles (`F_RDAHEAD=0`, `F_NOCACHE=0`).
///
/// Defaults to enabled; set `BF_PREFILL_SMALL_UBC=0` (or `false`/`off`/`no`)
/// to force `F_NOCACHE=1`.
pub fn prefill_small_ubc_enabled() -> bool {
    let raw = std::env::var(PREFILL_SMALL_UBC_ENV).ok();
    resolve_prefill_small_ubc(raw.as_deref())
}

/// Whether a prefill turn of `tokens` tokens should use UBC-cached staging
/// handles (`true` for `tokens <= PREFILL_SMALL_UBC_MAX_TOKENS` unless
/// `BF_PREFILL_SMALL_UBC=0`; `false` for large cold prefills `> 1024` so they
/// never pollute UBC).
pub fn use_ubc_for_small_prefill(tokens: usize) -> bool {
    tokens <= PREFILL_SMALL_UBC_MAX_TOKENS && prefill_small_ubc_enabled()
}

/// Source of per-expert file byte ranges for [`StagingBank::start_load`] and
/// [`PrefillStagingPool::start_bank_load`].
///
/// Implemented for a per-layer `[ExpertFileRanges]` slice (indexed by expert
/// id, matching [`crate::expert_pool::LayerExpertPool::ranges`]) as well as a
/// single [`ExpertFileRanges`] for a one-expert load.
pub trait ExpertFileRangesSource {
    /// Ranges for `expert`, if available.
    fn expert_ranges(&self, expert: u16) -> Option<&ExpertFileRanges>;
}

impl ExpertFileRangesSource for ExpertFileRanges {
    fn expert_ranges(&self, _expert: u16) -> Option<&ExpertFileRanges> {
        Some(self)
    }
}

impl ExpertFileRangesSource for [ExpertFileRanges] {
    fn expert_ranges(&self, expert: u16) -> Option<&ExpertFileRanges> {
        self.get(expert as usize)
    }
}

impl ExpertFileRangesSource for Vec<ExpertFileRanges> {
    fn expert_ranges(&self, expert: u16) -> Option<&ExpertFileRanges> {
        self.get(expert as usize)
    }
}

// ---------------------------------------------------------------------------
// Page-aligned bounce reads
// ---------------------------------------------------------------------------

/// A reusable page-aligned host allocation.
struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

impl AlignedBuf {
    const ALIGN: usize = PAGE_BYTES;

    fn new(cap: usize) -> Self {
        if cap == 0 {
            return Self {
                ptr: std::ptr::null_mut(),
                cap: 0,
            };
        }
        let cap = cap
            .checked_add(Self::ALIGN - 1)
            .map(|v| v & !(Self::ALIGN - 1))
            .unwrap_or(cap);
        let layout = Layout::from_size_align(cap, Self::ALIGN)
            .expect("valid page-aligned layout");
        // SAFETY: layout has non-zero size and a valid alignment.
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        Self { ptr, cap }
    }

    fn ensure(&mut self, needed: usize) {
        if needed <= self.cap {
            return;
        }
        let new_cap = needed
            .checked_add(Self::ALIGN - 1)
            .map(|v| v & !(Self::ALIGN - 1))
            .unwrap_or(needed);
        let layout = Layout::from_size_align(new_cap, Self::ALIGN)
            .expect("valid page-aligned layout");
        // SAFETY: layout has non-zero size and a valid alignment.
        let new_ptr = unsafe { alloc(layout) };
        if new_ptr.is_null() {
            handle_alloc_error(layout);
        }
        if !self.ptr.is_null() {
            let old_layout = Layout::from_size_align(self.cap, Self::ALIGN)
                .expect("valid page-aligned layout");
            // SAFETY: `self.ptr` was allocated with `old_layout`.
            unsafe { dealloc(self.ptr, old_layout) };
        }
        self.ptr = new_ptr;
        self.cap = new_cap;
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        if len == 0 {
            return &mut [];
        }
        self.ensure(len);
        // SAFETY: `self.ptr` is valid for `self.cap >= len` bytes and is
        // exclusively borrowed through `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let layout =
                Layout::from_size_align(self.cap, Self::ALIGN).expect("valid page-aligned layout");
            // SAFETY: `self.ptr` was allocated with this layout.
            unsafe { dealloc(self.ptr, layout) };
        }
    }
}

/// Read exactly `dst.len()` bytes at `offset` from `file`.
///
/// On macOS with `F_NOCACHE` set, APFS/NVMe only takes the fast direct-DMA
/// path when the file offset, destination address, and length are all page
/// aligned. If any of those is unaligned, stream the covering page-aligned
/// ranges through the reusable thread-local bounce buffer and copy out the
/// requested slice.
fn pread_aligned(file: &File, offset: u64, dst: &mut [u8], path: &Path) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let len = dst.len();
    let file_end = offset.checked_add(len as u64).ok_or_else(|| {
        OffloadError::InvalidArgument(format!(
            "file offset overflow reading {len} bytes at {offset} from {}",
            path.display()
        ))
    })?;
    if offset % PAGE_BYTES as u64 == 0
        && (dst.as_ptr() as usize) % PAGE_BYTES == 0
        && len % PAGE_BYTES == 0
    {
        return file
            .read_exact_at(dst, offset)
            .map_err(|source| OffloadError::Io {
                path: path.to_path_buf(),
                source,
            });
    }

    let aligned_start = offset & !(PAGE_BYTES as u64 - 1);
    let aligned_end = file_end
        .checked_add(PAGE_BYTES as u64 - 1)
        .ok_or_else(|| {
            OffloadError::InvalidArgument(format!(
                "aligned file offset overflow reading {len} bytes at {offset} from {}",
                path.display()
            ))
        })?
        & !(PAGE_BYTES as u64 - 1);
    let mut cur = aligned_start;
    while cur < aligned_end {
        let remaining = (aligned_end - cur) as usize;
        let chunk_len = remaining.min(BOUNCE_CHUNK_BYTES);
        BOUNCE_BUF.with(|cell| -> Result<()> {
            let mut buf = cell.borrow_mut();
            let slice = buf.as_mut_slice(chunk_len);
            let mut filled = 0usize;
            while filled < chunk_len {
                let n = file
                    .read_at(&mut slice[filled..], cur + filled as u64)
                    .map_err(|source| OffloadError::Io {
                        path: path.to_path_buf(),
                        source,
                    })?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
            let read_start = cur.max(offset);
            let read_end = (cur + chunk_len as u64).min(file_end);
            if read_end > read_start {
                let src_off = (read_start - cur) as usize;
                let n = (read_end - read_start) as usize;
                if filled < src_off + n {
                    return Err(OffloadError::Io {
                        path: path.to_path_buf(),
                        source: std::io::Error::new(
                            std::io::ErrorKind::UnexpectedEof,
                            format!(
                                "short read at offset {read_start} for {n} bytes while reading {}",
                                path.display()
                            ),
                        ),
                    });
                }
                let dst_off = (read_start - offset) as usize;
                dst[dst_off..dst_off + n].copy_from_slice(&slice[src_off..src_off + n]);
            }
            Ok(())
        })?;
        cur += chunk_len as u64;
    }
    Ok(())
}

/// Read `dst.len()` bytes at `offset` from a UBC-cached (`F_RDAHEAD=0`
/// without `F_NOCACHE=1`) shard handle directly into `dst`.
///
/// Buffered kernel reads accept arbitrary file offsets, destination addresses,
/// and lengths, so this path never allocates or copies through the page-aligned
/// bounce buffer. In particular, an aligned expert offset/length is copied
/// straight into the target Metal buffer slice.
fn pread_ubc_cached(file: &File, offset: u64, dst: &mut [u8], path: &Path) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    offset.checked_add(dst.len() as u64).ok_or_else(|| {
        OffloadError::InvalidArgument(format!(
            "file offset overflow reading {} bytes at {offset} from {}",
            dst.len(),
            path.display()
        ))
    })?;
    file.read_exact_at(dst, offset)
        .map_err(|source| OffloadError::Io {
            path: path.to_path_buf(),
            source,
        })
}

/// Dispatch a staging read to the zero-bounce UBC cached path or the
/// page-aligned `F_NOCACHE` path.
fn pread_with_cache_mode(
    file: &File,
    offset: u64,
    dst: &mut [u8],
    path: &Path,
    use_ubc_cache: bool,
) -> Result<()> {
    if use_ubc_cache {
        pread_ubc_cached(file, offset, dst, path)
    } else {
        pread_aligned(file, offset, dst, path)
    }
}

// ---------------------------------------------------------------------------
// Background I/O job pool
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum StagingIoKind {
    /// Direct `pread` of a weight slab into its disjoint bank slot slice.
    Raw,
    /// `pread` raw E8M0 scales into page-aligned scratch, then pack/copy into
    /// the destination bank slot slice.
    Scale {
        rows: usize,
        orig_cols: usize,
        packed: bool,
    },
}

struct StagingIoJob {
    file: Arc<File>,
    file_offset: u64,
    /// Raw address of the destination bank slot slice. Valid for the duration
    /// of the batch's completion barrier (`LoadProgress::wait`).
    dst_addr: usize,
    dst_len: usize,
    /// Raw source byte length (differs from `dst_len` for packed scales).
    raw_len: usize,
    kind: StagingIoKind,
    path: PathBuf,
    progress: Arc<LoadProgress>,
    /// Whether this job reads through a UBC-cached shard handle (`F_RDAHEAD=0`
    /// only, bypassing the alignment bounce buffer).
    use_ubc_cache: bool,
}

struct LoadProgress {
    remaining: AtomicUsize,
    wait_lock: Mutex<()>,
    done_cv: Condvar,
    error: Mutex<Option<OffloadError>>,
}

impl LoadProgress {
    fn new(remaining: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(remaining),
            wait_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            error: Mutex::new(None),
        }
    }

    fn complete(&self, result: Result<()>) {
        if let Err(err) = result {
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

fn run_staging_io_job(job: &StagingIoJob) -> Result<()> {
    // SAFETY: `dst_addr` points into a live Metal staging bank (or test-owned
    // allocation) for a byte range disjoint from every other job in the batch:
    // each expert writes a distinct bank slot and the six tensor buffers are
    // distinct `MTLBuffer`s. The bank joins the `LoadProgress` barrier before
    // exposing the buffers or dropping them.
    let dst = unsafe { std::slice::from_raw_parts_mut(job.dst_addr as *mut u8, job.dst_len) };
    match job.kind {
        StagingIoKind::Raw => pread_with_cache_mode(
            &job.file,
            job.file_offset,
            dst,
            &job.path,
            job.use_ubc_cache,
        ),
        StagingIoKind::Scale {
            rows,
            orig_cols,
            packed,
        } => SCALE_SCRATCH.with(|cell| -> Result<()> {
            let mut scratch = cell.borrow_mut();
            let raw = scratch.as_mut_slice(job.raw_len);
            pread_with_cache_mode(
                &job.file,
                job.file_offset,
                raw,
                &job.path,
                job.use_ubc_cache,
            )?;
            if packed {
                let written = pack_e8m0_rows_into(raw, rows, orig_cols, dst)?;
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
                dst.copy_from_slice(raw);
            }
            Ok(())
        }),
    }
}

struct StagingIoPoolState {
    queue: VecDeque<StagingIoJob>,
}

struct StagingIoPoolShared {
    state: Mutex<StagingIoPoolState>,
    work_cv: Condvar,
}

struct StagingIoPool {
    shared: Arc<StagingIoPoolShared>,
    _workers: Vec<thread::JoinHandle<()>>,
}

fn spawn_staging_io_worker(id: usize, shared: Arc<StagingIoPoolShared>) -> thread::JoinHandle<()> {
    thread::Builder::new()
        .name(format!("bf-prefill-io-{id}"))
        .spawn(move || loop {
            let job = {
                let mut state = shared
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(job) = state.queue.pop_front() {
                        break job;
                    }
                    state = shared
                        .work_cv
                        .wait(state)
                        .unwrap_or_else(|e| e.into_inner());
                }
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_staging_io_job(&job)
            }))
            .unwrap_or_else(|_| {
                Err(OffloadError::InvalidArgument(
                    "prefill staging I/O worker panicked".to_string(),
                ))
            });
            job.progress.complete(result);
        })
        .expect("spawn prefill staging I/O worker")
}

fn staging_io_pool() -> &'static StagingIoPool {
    static POOL: OnceLock<StagingIoPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let shared = Arc::new(StagingIoPoolShared {
            state: Mutex::new(StagingIoPoolState {
                queue: VecDeque::new(),
            }),
            work_cv: Condvar::new(),
        });
        let workers = (0..STAGING_IO_WORKERS)
            .map(|id| spawn_staging_io_worker(id, Arc::clone(&shared)))
            .collect();
        StagingIoPool {
            shared,
            _workers: workers,
        }
    })
}

fn submit_staging_jobs(jobs: Vec<StagingIoJob>) {
    if jobs.is_empty() {
        return;
    }
    let pool = staging_io_pool();
    let mut state = pool.shared.state.lock().unwrap_or_else(|e| e.into_inner());
    state.queue.extend(jobs);
    pool.shared.work_cv.notify_all();
}

// ---------------------------------------------------------------------------
// Buffer regions and job construction
// ---------------------------------------------------------------------------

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
            OffloadError::InvalidArgument("prefill staging slot offset overflow".to_string())
        })?;
        let end = start.checked_add(slot_bytes).ok_or_else(|| {
            OffloadError::InvalidArgument("prefill staging slot end overflow".to_string())
        })?;
        if end > self.len {
            return Err(OffloadError::BufferTooSmall {
                offset: start,
                needed: slot_bytes,
                available: self.len.saturating_sub(start),
            });
        }
        let addr = self.addr.checked_add(start).ok_or_else(|| {
            OffloadError::InvalidArgument("prefill staging slot address overflow".to_string())
        })?;
        Ok((addr, slot_bytes))
    }
}

#[derive(Clone, Copy)]
struct BankRegions {
    w1_w: BufferRegion,
    w1_s: BufferRegion,
    w3_w: BufferRegion,
    w3_s: BufferRegion,
    w2_w: BufferRegion,
    w2_s: BufferRegion,
}

impl BankRegions {
    fn from_bank(bank: &StagingBank) -> Self {
        Self {
            w1_w: BufferRegion::from_buffer(&bank.w1_w),
            w1_s: BufferRegion::from_buffer(&bank.w1_s),
            w3_w: BufferRegion::from_buffer(&bank.w3_w),
            w3_s: BufferRegion::from_buffer(&bank.w3_s),
            w2_w: BufferRegion::from_buffer(&bank.w2_w),
            w2_s: BufferRegion::from_buffer(&bank.w2_s),
        }
    }
}

fn checked_len(slots: usize, per_slot: usize, what: &str) -> Result<usize> {
    slots
        .checked_mul(per_slot)
        .ok_or_else(|| OffloadError::InvalidArgument(format!("buffer length overflow for {what}")))
}

fn expect_range_len(what: &str, range: &bf_weights::FileByteRange, expected: usize) -> Result<()> {
    if range.byte_len != expected {
        return Err(OffloadError::InvalidArgument(format!(
            "tensor {what} slice {} has {} bytes, expected {expected}",
            range.path.display(),
            range.byte_len
        )));
    }
    Ok(())
}

fn cached_nocache_file(
    files: &mut HashMap<PathBuf, Arc<File>>,
    path: &Path,
) -> Result<Arc<File>> {
    if let Some(file) = files.get(path) {
        return Ok(Arc::clone(file));
    }
    let file = File::open(path).map_err(|source| OffloadError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    bf_weights::safetensors::set_file_nocache(&file);
    let file = Arc::new(file);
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
    let file = crate::expert_pool::open_shard_decode_cached(path)?;
    files.insert(path.to_path_buf(), Arc::clone(&file));
    Ok(file)
}

#[allow(clippy::too_many_arguments)]
fn push_staging_job(
    jobs: &mut Vec<StagingIoJob>,
    files: &mut HashMap<PathBuf, Arc<File>>,
    range: &bf_weights::FileByteRange,
    raw_len: usize,
    kind: StagingIoKind,
    dst_addr: usize,
    dst_len: usize,
    use_ubc_cache: bool,
    progress: &Arc<LoadProgress>,
    split_raw: bool,
) -> Result<()> {
    if range.byte_len != raw_len {
        return Err(OffloadError::InvalidArgument(format!(
            "tensor range {} has {} bytes, expected {raw_len}",
            range.path.display(),
            range.byte_len
        )));
    }
    let file = if use_ubc_cache {
        cached_decode_file(files, &range.path)?
    } else {
        cached_nocache_file(files, &range.path)?
    };
    if split_raw
        && matches!(kind, StagingIoKind::Raw)
        && raw_len > DECODE_IO_MAX_CHUNK_BYTES
        && dst_len == raw_len
    {
        // Split into disjoint <= 2 MiB sub-ranges. Every chunk boundary is a
        // multiple of 2 MiB (and therefore 16 KiB), so aligned base ranges stay
        // aligned for F_NOCACHE direct DMA while unaligned bases are handled
        // bit-exactly by `pread_aligned`'s bounce path.
        let mut off = 0usize;
        while off < raw_len {
            let chunk_len = (raw_len - off).min(DECODE_IO_MAX_CHUNK_BYTES);
            let chunk_file_offset = range
                .file_offset
                .checked_add(off as u64)
                .ok_or_else(|| {
                    OffloadError::InvalidArgument(format!(
                        "staging raw chunk file offset overflow for {}",
                        range.path.display()
                    ))
                })?;
            let chunk_dst_addr = dst_addr.checked_add(off).ok_or_else(|| {
                OffloadError::InvalidArgument(format!(
                    "staging raw chunk destination address overflow for {}",
                    range.path.display()
                ))
            })?;
            jobs.push(StagingIoJob {
                file: Arc::clone(&file),
                file_offset: chunk_file_offset,
                dst_addr: chunk_dst_addr,
                dst_len: chunk_len,
                raw_len: chunk_len,
                kind,
                path: range.path.clone(),
                progress: Arc::clone(progress),
                use_ubc_cache,
            });
            off += chunk_len;
        }
        return Ok(());
    }
    jobs.push(StagingIoJob {
        file,
        file_offset: range.file_offset,
        dst_addr,
        dst_len,
        raw_len,
        kind,
        path: range.path.clone(),
        progress: Arc::clone(progress),
        use_ubc_cache,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_staging_jobs<R: ExpertFileRangesSource + ?Sized>(
    layout: ExpertLayout,
    bank_slots: usize,
    regions: &BankRegions,
    layer_idx: Option<usize>,
    experts: &[u16],
    ranges: &R,
    store: &SafetensorsStore,
    files: &mut HashMap<PathBuf, Arc<File>>,
    use_ubc_cache: bool,
) -> Result<(
    Arc<LoadProgress>,
    Vec<StagingIoJob>,
    HashMap<u16, usize>,
)> {
    if experts.len() > bank_slots {
        return Err(OffloadError::InvalidArgument(format!(
            "cannot stage {} experts in a {bank_slots}-slot bank",
            experts.len()
        )));
    }
    let mut unique = Vec::with_capacity(experts.len());
    let mut seen = HashSet::with_capacity(experts.len());
    for &expert in experts {
        if expert as usize >= layout.num_experts {
            return Err(OffloadError::InvalidArgument(format!(
                "expert id {expert} out of range ({} experts)",
                layout.num_experts
            )));
        }
        if seen.insert(expert) {
            unique.push(expert);
        }
    }

    let packed = layout.use_packed_scales;
    let w1w_bytes = layout.w1_weight_bytes();
    let w3w_bytes = layout.w3_weight_bytes();
    let w2w_bytes = layout.w2_weight_bytes();
    let w1s_bytes = layout.w1_scale_bytes();
    let w3s_bytes = layout.w3_scale_bytes();
    let w2s_bytes = layout.w2_scale_bytes();
    let w1_raw = layout.w1_scale_raw_bytes();
    let w3_raw = layout.w3_scale_raw_bytes();
    let w2_raw = layout.w2_scale_raw_bytes();
    let w1_rows = layout.inter_dim;
    let w1_cols = layout.dim / 32;
    let w2_rows = layout.dim;
    let w2_cols = layout.inter_dim / 32;
    let split_raw = unique.len() <= 2;
    let raw_job_count = |len: usize| -> usize {
        if split_raw && len > DECODE_IO_MAX_CHUNK_BYTES {
            len.div_ceil(DECODE_IO_MAX_CHUNK_BYTES)
        } else {
            1
        }
    };
    let jobs_per_expert = raw_job_count(w1w_bytes)
        .checked_add(raw_job_count(w3w_bytes))
        .and_then(|n| n.checked_add(raw_job_count(w2w_bytes)))
        .and_then(|n| n.checked_add(3))
        .ok_or_else(|| {
            OffloadError::InvalidArgument("prefill staging job count overflow".to_string())
        })?;
    let job_count = unique.len().checked_mul(jobs_per_expert).ok_or_else(|| {
        OffloadError::InvalidArgument("prefill staging job count overflow".to_string())
    })?;
    let progress = Arc::new(LoadProgress::new(job_count));
    let mut jobs = Vec::with_capacity(job_count);
    let mut expert_to_slot = HashMap::with_capacity(unique.len());

    for (slot, &expert) in unique.iter().enumerate() {
        expert_to_slot.insert(expert, slot);
        let owned;
        let r = match ranges.expert_ranges(expert) {
            Some(r) => r,
            None => {
                let Some(layer_idx) = layer_idx else {
                    return Err(OffloadError::InvalidArgument(format!(
                        "missing expert ranges for expert {expert} in decode-cached staging load"
                    )));
                };
                let names = ExpertTensorNames::for_layer(layer_idx);
                let idx = expert as usize;
                owned = ExpertFileRanges {
                    w1_weight: store.slice_file_range(&names.w1_weight, idx)?,
                    w1_scale: store.slice_file_range(&names.w1_scale, idx)?,
                    w3_weight: store.slice_file_range(&names.w3_weight, idx)?,
                    w3_scale: store.slice_file_range(&names.w3_scale, idx)?,
                    w2_weight: store.slice_file_range(&names.w2_weight, idx)?,
                    w2_scale: store.slice_file_range(&names.w2_scale, idx)?,
                };
                &owned
            }
        };
        expect_range_len("w1.weight", &r.w1_weight, w1w_bytes)?;
        expect_range_len("w1.scales", &r.w1_scale, w1_raw)?;
        expect_range_len("w3.weight", &r.w3_weight, w3w_bytes)?;
        expect_range_len("w3.scales", &r.w3_scale, w3_raw)?;
        expect_range_len("w2.weight", &r.w2_weight, w2w_bytes)?;
        expect_range_len("w2.scales", &r.w2_scale, w2_raw)?;

        let (addr, len) = regions.w1_w.slot_addr(slot, w1w_bytes)?;
        push_staging_job(
            &mut jobs,
            files,
            &r.w1_weight,
            w1w_bytes,
            StagingIoKind::Raw,
            addr,
            len,
            use_ubc_cache,
            &progress,
            split_raw,
        )?;
        let (addr, len) = regions.w3_w.slot_addr(slot, w3w_bytes)?;
        push_staging_job(
            &mut jobs,
            files,
            &r.w3_weight,
            w3w_bytes,
            StagingIoKind::Raw,
            addr,
            len,
            use_ubc_cache,
            &progress,
            split_raw,
        )?;
        let (addr, len) = regions.w2_w.slot_addr(slot, w2w_bytes)?;
        push_staging_job(
            &mut jobs,
            files,
            &r.w2_weight,
            w2w_bytes,
            StagingIoKind::Raw,
            addr,
            len,
            use_ubc_cache,
            &progress,
            split_raw,
        )?;
        let scale_kind = |rows, orig_cols| StagingIoKind::Scale {
            rows,
            orig_cols,
            packed,
        };
        let (addr, len) = regions.w1_s.slot_addr(slot, w1s_bytes)?;
        push_staging_job(
            &mut jobs,
            files,
            &r.w1_scale,
            w1_raw,
            scale_kind(w1_rows, w1_cols),
            addr,
            len,
            use_ubc_cache,
            &progress,
            split_raw,
        )?;
        let (addr, len) = regions.w3_s.slot_addr(slot, w3s_bytes)?;
        push_staging_job(
            &mut jobs,
            files,
            &r.w3_scale,
            w3_raw,
            scale_kind(w1_rows, w1_cols),
            addr,
            len,
            use_ubc_cache,
            &progress,
            split_raw,
        )?;
        let (addr, len) = regions.w2_s.slot_addr(slot, w2s_bytes)?;
        push_staging_job(
            &mut jobs,
            files,
            &r.w2_scale,
            w2_raw,
            scale_kind(w2_rows, w2_cols),
            addr,
            len,
            use_ubc_cache,
            &progress,
            split_raw,
        )?;
    }

    Ok((progress, jobs, expert_to_slot))
}

// ---------------------------------------------------------------------------
// StagingBank
// ---------------------------------------------------------------------------

struct PendingBankLoad {
    progress: Arc<LoadProgress>,
    expert_to_slot: HashMap<u16, usize>,
}

/// One transient bank of Metal buffers sized for `bank_slots` experts matching
/// an [`ExpertLayout`].
pub struct StagingBank {
    layout: ExpertLayout,
    bank_slots: usize,
    w1_w: Buffer,
    w1_s: Buffer,
    w3_w: Buffer,
    w3_s: Buffer,
    w2_w: Buffer,
    w2_s: Buffer,
    pending: Option<PendingBankLoad>,
    files: HashMap<PathBuf, Arc<File>>,
    decode_files: HashMap<PathBuf, Arc<File>>,
}

impl StagingBank {
    /// Allocate a bank of six Metal buffers sized for `bank_slots` experts.
    pub fn new(device: &Device, layout: ExpertLayout, bank_slots: usize) -> Result<Self> {
        layout.validate()?;
        if bank_slots == 0 {
            return Err(OffloadError::InvalidArgument(
                "prefill staging bank_slots must be non-zero".to_string(),
            ));
        }
        let w1_w = device.new_buffer(checked_len(bank_slots, layout.w1_weight_bytes(), "w1_w")?)?;
        let w1_s = device.new_buffer(checked_len(bank_slots, layout.w1_scale_bytes(), "w1_s")?)?;
        let w3_w = device.new_buffer(checked_len(bank_slots, layout.w3_weight_bytes(), "w3_w")?)?;
        let w3_s = device.new_buffer(checked_len(bank_slots, layout.w3_scale_bytes(), "w3_s")?)?;
        let w2_w = device.new_buffer(checked_len(bank_slots, layout.w2_weight_bytes(), "w2_w")?)?;
        let w2_s = device.new_buffer(checked_len(bank_slots, layout.w2_scale_bytes(), "w2_s")?)?;
        Ok(Self::from_buffers(
            layout, bank_slots, w1_w, w1_s, w3_w, w3_s, w2_w, w2_s,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn from_buffers(
        layout: ExpertLayout,
        bank_slots: usize,
        w1_w: Buffer,
        w1_s: Buffer,
        w3_w: Buffer,
        w3_s: Buffer,
        w2_w: Buffer,
        w2_s: Buffer,
    ) -> Self {
        Self {
            layout,
            bank_slots,
            w1_w,
            w1_s,
            w3_w,
            w3_s,
            w2_w,
            w2_s,
            pending: None,
            files: HashMap::new(),
            decode_files: HashMap::new(),
        }
    }

    pub fn layout(&self) -> ExpertLayout {
        self.layout
    }

    pub fn bank_slots(&self) -> usize {
        self.bank_slots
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

    /// Whether a background load is currently in flight or finished but not yet
    /// collected by [`Self::finish_load`].
    pub fn is_loading(&self) -> bool {
        self.pending.is_some()
    }

    /// Resolve `experts`' byte ranges and submit a non-blocking background load
    /// into this bank.
    ///
    /// `ranges` supplies per-expert ranges (a per-layer slice or a single
    /// [`ExpertFileRanges`]); any missing entry is resolved from `store` using
    /// the standard `language_model.layers.{layer_idx}` tensor names.
    pub fn start_load<R: ExpertFileRangesSource + ?Sized>(
        &mut self,
        layer_idx: usize,
        experts: &[u16],
        ranges: &R,
        store: &SafetensorsStore,
    ) -> Result<()> {
        self.start_load_with_cache_mode(layer_idx, experts, ranges, store, false)
    }

    /// Resolve `experts`' byte ranges and submit a non-blocking background load
    /// into this bank, choosing UBC-cached handles (`F_RDAHEAD=0`, `F_NOCACHE=0`)
    /// when `use_ubc_cache` is `true` and raw `F_NOCACHE=1 + F_RDAHEAD=0`
    /// handles when `false`.
    pub fn start_load_with_cache_mode<R: ExpertFileRangesSource + ?Sized>(
        &mut self,
        layer_idx: usize,
        experts: &[u16],
        ranges: &R,
        store: &SafetensorsStore,
        use_ubc_cache: bool,
    ) -> Result<()> {
        let layout = self.layout;
        let bank_slots = self.bank_slots;
        let regions = BankRegions::from_bank(self);
        let Self {
            pending,
            files,
            decode_files,
            ..
        } = self;
        let selected_files = if use_ubc_cache { decode_files } else { files };
        start_bank_load_impl(
            layout,
            bank_slots,
            regions,
            pending,
            selected_files,
            Some(layer_idx),
            experts,
            ranges,
            store,
            use_ubc_cache,
        )
    }

    /// Resolve `experts`' byte ranges and submit a non-blocking background load
    /// into this bank, enabling UBC-cached handles (`F_RDAHEAD=0`, `F_NOCACHE=0`)
    /// for small incremental prefill turns (`prefill_tokens <= 1024`, unless
    /// `BF_PREFILL_SMALL_UBC=0`) and keeping `F_NOCACHE=1` for large cold
    /// prefills (`prefill_tokens > 1024`).
    pub fn start_load_for_prefill_tokens<R: ExpertFileRangesSource + ?Sized>(
        &mut self,
        layer_idx: usize,
        experts: &[u16],
        ranges: &R,
        store: &SafetensorsStore,
        prefill_tokens: usize,
    ) -> Result<()> {
        let use_ubc_cache = use_ubc_for_small_prefill(prefill_tokens);
        self.start_load_with_cache_mode(layer_idx, experts, ranges, store, use_ubc_cache)
    }

    /// Resolve `experts`' byte ranges and submit a non-blocking decode-cached
    /// background load into this bank.
    ///
    /// Unlike [`Self::start_load`] (used by prefill staging and opened with
    /// `F_NOCACHE=1 + F_RDAHEAD=0`), this path opens and caches shard handles
    /// with `F_RDAHEAD=0` only (unless `BF_DECODE_NOCACHE=1`) so repeat cold
    /// decode misses hit the macOS unified buffer cache in RAM instead of NVMe.
    pub fn start_load_decode_cached<R: ExpertFileRangesSource + ?Sized>(
        &mut self,
        experts: &[u16],
        ranges: &R,
        store: &SafetensorsStore,
    ) -> Result<()> {
        let layout = self.layout;
        let bank_slots = self.bank_slots;
        let regions = BankRegions::from_bank(self);
        let decode_cached = !decode_nocache_enabled();
        let Self {
            pending,
            files,
            decode_files,
            ..
        } = self;
        let selected_files = if decode_cached { decode_files } else { files };
        start_bank_load_impl(
            layout,
            bank_slots,
            regions,
            pending,
            selected_files,
            None,
            experts,
            ranges,
            store,
            decode_cached,
        )
    }

    fn start_load_with_files<R: ExpertFileRangesSource + ?Sized>(
        &mut self,
        layer_idx: usize,
        experts: &[u16],
        ranges: &R,
        store: &SafetensorsStore,
        files: &mut HashMap<PathBuf, Arc<File>>,
        use_ubc_cache: bool,
    ) -> Result<()> {
        let layout = self.layout;
        let bank_slots = self.bank_slots;
        let regions = BankRegions::from_bank(self);
        let Self { pending, .. } = self;
        start_bank_load_impl(
            layout, bank_slots, regions, pending, files, Some(layer_idx), experts, ranges, store,
            use_ubc_cache,
        )
    }

    /// Join any in-flight background load and return the exact
    /// `expert_id -> bank_slot` mapping.
    pub fn finish_load(&mut self) -> Result<HashMap<u16, usize>> {
        let Some(pending) = self.pending.take() else {
            return Err(OffloadError::InvalidArgument(
                "staging bank has no in-flight load".to_string(),
            ));
        };
        pending.progress.wait()?;
        Ok(pending.expert_to_slot)
    }

    /// Join any in-flight background worker before the bank is reused or
    /// dropped so its buffers are never written after drop or while read by the
    /// GPU.
    pub fn cancel_or_drain(&mut self) {
        if let Some(pending) = self.pending.take() {
            let _ = pending.progress.wait();
        }
    }

    #[cfg(all(test, not(target_os = "macos")))]
    fn new_host_for_test(layout: ExpertLayout, bank_slots: usize) -> Result<Self> {
        layout.validate()?;
        if bank_slots == 0 {
            return Err(OffloadError::InvalidArgument(
                "prefill staging bank_slots must be non-zero".to_string(),
            ));
        }
        let w1_w = host_buffer(checked_len(bank_slots, layout.w1_weight_bytes(), "w1_w")?);
        let w1_s = host_buffer(checked_len(bank_slots, layout.w1_scale_bytes(), "w1_s")?);
        let w3_w = host_buffer(checked_len(bank_slots, layout.w3_weight_bytes(), "w3_w")?);
        let w3_s = host_buffer(checked_len(bank_slots, layout.w3_scale_bytes(), "w3_s")?);
        let w2_w = host_buffer(checked_len(bank_slots, layout.w2_weight_bytes(), "w2_w")?);
        let w2_s = host_buffer(checked_len(bank_slots, layout.w2_scale_bytes(), "w2_s")?);
        Ok(Self::from_buffers(
            layout, bank_slots, w1_w, w1_s, w3_w, w3_s, w2_w, w2_s,
        ))
    }
}

impl Drop for StagingBank {
    fn drop(&mut self) {
        self.cancel_or_drain();
    }
}

#[allow(clippy::too_many_arguments)]
fn start_bank_load_impl<R: ExpertFileRangesSource + ?Sized>(
    layout: ExpertLayout,
    bank_slots: usize,
    regions: BankRegions,
    pending: &mut Option<PendingBankLoad>,
    files: &mut HashMap<PathBuf, Arc<File>>,
    layer_idx: Option<usize>,
    experts: &[u16],
    ranges: &R,
    store: &SafetensorsStore,
    decode_cached: bool,
) -> Result<()> {
    if let Some(prev) = pending.take() {
        prev.progress.wait()?;
    }
    let (progress, jobs, expert_to_slot) = build_staging_jobs(
        layout,
        bank_slots,
        &regions,
        layer_idx,
        experts,
        ranges,
        store,
        files,
        decode_cached,
    )?;
    *pending = Some(PendingBankLoad {
        progress,
        expert_to_slot,
    });
    submit_staging_jobs(jobs);
    Ok(())
}

// ---------------------------------------------------------------------------
// PrefillStagingPool
// ---------------------------------------------------------------------------

/// A transient 2-bank prefill staging pool with zero eviction of hot resident
/// decode experts.
pub struct PrefillStagingPool {
    banks: [StagingBank; 2],
    files: HashMap<PathBuf, Arc<File>>,
    ubc_files: HashMap<PathBuf, Arc<File>>,
    prefetched_layer: [Option<(usize, Vec<u16>)>; 2],
}

impl PrefillStagingPool {
    /// Allocate two transient banks of `bank_slots` experts each.
    pub fn new(device: &Device, layout: ExpertLayout, bank_slots: usize) -> Result<Self> {
        let bank0 = StagingBank::new(device, layout, bank_slots)?;
        let bank1 = StagingBank::new(device, layout, bank_slots)?;
        Ok(Self {
            banks: [bank0, bank1],
            files: HashMap::new(),
            ubc_files: HashMap::new(),
            prefetched_layer: [None, None],
        })
    }

    pub fn bank_slots(&self) -> usize {
        self.banks[0].bank_slots()
    }

    pub fn layout(&self) -> ExpertLayout {
        self.banks[0].layout()
    }

    pub fn bank(&self, bank_idx: usize) -> &StagingBank {
        &self.banks[bank_idx]
    }

    /// Start loading `experts` of `layer_idx` into `bank_idx` without blocking.
    ///
    /// Resolves all shard paths and byte ranges on the calling thread, then
    /// queues the I/O jobs on the persistent background worker pool.
    ///
    /// Encoder-half layers (`L0..19`) default to UBC-cached handles
    /// (`F_RDAHEAD=0` only) unless `BF_PREFILL_ENCODER_UBC=0`; decoder layers
    /// (`L20..39`) keep the `F_NOCACHE + F_RDAHEAD=0` handles so decoder sweeps
    /// do not pollute the unified buffer cache. Use
    /// [`Self::start_bank_load_with_cache_mode`] to override the mode
    /// explicitly (e.g. for small cached deltas).
    pub fn start_bank_load<R: ExpertFileRangesSource + ?Sized>(
        &mut self,
        bank_idx: usize,
        layer_idx: usize,
        experts: &[u16],
        ranges: &R,
        store: &SafetensorsStore,
    ) -> Result<()> {
        let use_ubc_cache = prefill_layer_uses_ubc(layer_idx);
        self.start_bank_load_with_cache_mode(
            bank_idx,
            layer_idx,
            experts,
            ranges,
            store,
            use_ubc_cache,
        )
    }

    /// Start loading `experts` of `layer_idx` into `bank_idx` without blocking,
    /// enabling UBC-cached handles (`F_RDAHEAD=0`, `F_NOCACHE=0`) for encoder
    /// opt-in (`BF_PREFILL_ENCODER_UBC=1`) or small incremental turns
    /// (`prefill_tokens <= 1024`, unless `BF_PREFILL_SMALL_UBC=0`). Large cold
    /// prefills (`prefill_tokens > 1024`) keep `F_NOCACHE=1` on non-encoder
    /// layers so they never pollute UBC.
    pub fn start_bank_load_for_prefill_tokens<R: ExpertFileRangesSource + ?Sized>(
        &mut self,
        bank_idx: usize,
        layer_idx: usize,
        experts: &[u16],
        ranges: &R,
        store: &SafetensorsStore,
        prefill_tokens: usize,
    ) -> Result<()> {
        let use_ubc_cache =
            prefill_layer_uses_ubc(layer_idx) || use_ubc_for_small_prefill(prefill_tokens);
        self.start_bank_load_with_cache_mode(
            bank_idx,
            layer_idx,
            experts,
            ranges,
            store,
            use_ubc_cache,
        )
    }

    /// Start loading `experts` of `layer_idx` into `bank_idx` without blocking,
    /// selecting the shard handle cache mode explicitly.
    ///
    /// When `use_ubc_cache` is `true`, shard handles are opened with
    /// `F_RDAHEAD=0` only (matching the decode-cached path) and reads copy
    /// directly into the target Metal buffer with zero bounce allocation, so
    /// repeat encoder-half prefills / small cached deltas hit macOS UBC in RAM.
    /// When `false`, handles use `F_NOCACHE=1 + F_RDAHEAD=0` with page-aligned
    /// bounce reads so bulk decoder sweeps do not pollute UBC.
    pub fn start_bank_load_with_cache_mode<R: ExpertFileRangesSource + ?Sized>(
        &mut self,
        bank_idx: usize,
        layer_idx: usize,
        experts: &[u16],
        ranges: &R,
        store: &SafetensorsStore,
        use_ubc_cache: bool,
    ) -> Result<()> {
        if bank_idx >= 2 {
            return Err(OffloadError::InvalidArgument(format!(
                "staging bank index {bank_idx} out of range (2 banks)"
            )));
        }
        if experts.len() > self.bank_slots() {
            return Err(OffloadError::InvalidArgument(format!(
                "cannot stage {} experts in a {}-slot bank",
                experts.len(),
                self.bank_slots()
            )));
        }
        let Self {
            banks,
            files,
            ubc_files,
            prefetched_layer,
        } = self;
        let selected_files = if use_ubc_cache {
            &mut *ubc_files
        } else {
            &mut *files
        };
        match banks[bank_idx].start_load_with_files(
            layer_idx,
            experts,
            ranges,
            store,
            selected_files,
            use_ubc_cache,
        ) {
            Ok(()) => {
                prefetched_layer[bank_idx] = Some((layer_idx, experts.to_vec()));
                Ok(())
            }
            Err(err) => {
                prefetched_layer[bank_idx] = None;
                Err(err)
            }
        }
    }

    /// Join the background load for `bank_idx` and return the bank plus the
    /// exact `expert_id -> bank_slot` map for the loaded experts.
    pub fn finish_bank_load(
        &mut self,
        bank_idx: usize,
    ) -> Result<(&StagingBank, HashMap<u16, usize>)> {
        if bank_idx >= 2 {
            return Err(OffloadError::InvalidArgument(format!(
                "staging bank index {bank_idx} out of range (2 banks)"
            )));
        }
        let result = self.banks[bank_idx].finish_load();
        // A finished bank's staged layer metadata is consumed whether the
        // load succeeded or failed; retaining it on success would let a later
        // chunk in the same model call spuriously re-match the completed bank.
        self.prefetched_layer[bank_idx] = None;
        result.map(|map| (&self.banks[bank_idx], map))
    }

    /// Which bank already holds or is currently loading `layer_idx`'s staged
    /// experts, along with the expert id slice it was asked to stage.
    pub fn find_prefetched_bank(&self, layer_idx: usize) -> Option<(usize, &[u16])> {
        for (idx, entry) in self.prefetched_layer.iter().enumerate() {
            if self.banks[idx].pending.is_some()
                && let Some((layer, experts)) = entry
                && *layer == layer_idx
            {
                return Some((idx, experts.as_slice()));
            }
        }
        None
    }

    /// Convenience wrapper returning only the bank index for `layer_idx`.
    pub fn find_prefetched(&self, layer_idx: usize) -> Option<usize> {
        self.find_prefetched_bank(layer_idx).map(|(idx, _)| idx)
    }

    /// Join all in-flight background loads on both banks and clear staged-layer
    /// metadata.
    pub fn drain_all(&mut self) {
        for bank in &mut self.banks {
            bank.cancel_or_drain();
        }
        self.prefetched_layer = [None, None];
    }

    #[cfg(all(test, not(target_os = "macos")))]
    fn new_host_for_test(layout: ExpertLayout, bank_slots: usize) -> Result<Self> {
        let bank0 = StagingBank::new_host_for_test(layout, bank_slots)?;
        let bank1 = StagingBank::new_host_for_test(layout, bank_slots)?;
        Ok(Self {
            banks: [bank0, bank1],
            files: HashMap::new(),
            ubc_files: HashMap::new(),
            prefetched_layer: [None, None],
        })
    }
}

#[cfg(all(test, not(target_os = "macos")))]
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
    use std::fs;
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;

    static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_prefill_{tag}_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct SyntheticData {
        w1_w: Vec<Vec<u8>>,
        w3_w: Vec<Vec<u8>>,
        w2_w: Vec<Vec<u8>>,
        w1_s: Vec<Vec<u8>>,
        w3_s: Vec<Vec<u8>>,
        w2_s: Vec<Vec<u8>>,
    }

    fn write_synthetic_safetensors(
        dir: &Path,
        layout: ExpertLayout,
    ) -> (SafetensorsStore, SyntheticData, Vec<ExpertFileRanges>) {
        let num_experts = layout.num_experts;
        let names = ExpertTensorNames::for_layer(0);
        let weight_len = layout.w1_weight_bytes();
        let w2_weight_len = layout.w2_weight_bytes();
        let w1_rows = layout.inter_dim;
        let w1_cols = layout.dim / 32;
        let w2_rows = layout.dim;
        let w2_cols = layout.inter_dim / 32;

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
        let mut add_tensor = |name: &str, dtype: &str, shape: Vec<usize>, per_expert: &[Vec<u8>]| {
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
            vec![num_experts, layout.inter_dim, layout.dim / 8],
            &w1_w,
        );
        add_tensor(
            &names.w1_scale,
            "U8",
            vec![num_experts, layout.inter_dim, layout.dim / 32],
            &w1_s,
        );
        add_tensor(
            &names.w3_weight,
            "U32",
            vec![num_experts, layout.inter_dim, layout.dim / 8],
            &w3_w,
        );
        add_tensor(
            &names.w3_scale,
            "U8",
            vec![num_experts, layout.inter_dim, layout.dim / 32],
            &w3_s,
        );
        add_tensor(
            &names.w2_weight,
            "U32",
            vec![num_experts, layout.dim, layout.inter_dim / 8],
            &w2_w,
        );
        add_tensor(
            &names.w2_scale,
            "U8",
            vec![num_experts, layout.dim, layout.inter_dim / 32],
            &w2_s,
        );

        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        // Force the tensor payload to start at a deliberately unaligned file
        // offset so the bounce-read path is exercised.
        while (8 + header_bytes.len()) % PAGE_BYTES != 133 {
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

        let store = SafetensorsStore::open_dir(dir).unwrap();
        let mut ranges = Vec::with_capacity(num_experts);
        for expert in 0..num_experts {
            ranges.push(ExpertFileRanges {
                w1_weight: store.slice_file_range(&names.w1_weight, expert).unwrap(),
                w1_scale: store.slice_file_range(&names.w1_scale, expert).unwrap(),
                w3_weight: store.slice_file_range(&names.w3_weight, expert).unwrap(),
                w3_scale: store.slice_file_range(&names.w3_scale, expert).unwrap(),
                w2_weight: store.slice_file_range(&names.w2_weight, expert).unwrap(),
                w2_scale: store.slice_file_range(&names.w2_scale, expert).unwrap(),
            });
        }
        assert_ne!(
            ranges[0].w1_weight.file_offset % PAGE_BYTES as u64,
            0,
            "test fixture must exercise unaligned file offsets"
        );
        (
            store,
            SyntheticData {
                w1_w,
                w3_w,
                w2_w,
                w1_s,
                w3_s,
                w2_s,
            },
            ranges,
        )
    }

    fn check_bank_expert(
        bank: &StagingBank,
        layout: ExpertLayout,
        data: &SyntheticData,
        expert: usize,
        slot: usize,
    ) {
        let w1w_len = layout.w1_weight_bytes();
        let w3w_len = layout.w3_weight_bytes();
        let w2w_len = layout.w2_weight_bytes();
        let w1_rows = layout.inter_dim;
        let w1_cols = layout.dim / 32;
        let w2_rows = layout.dim;
        let w2_cols = layout.inter_dim / 32;
        let expected_scale = |raw: &[u8], rows: usize, cols: usize| -> Vec<u8> {
            if layout.use_packed_scales {
                bf_weights::pack_e8m0_rows(raw, rows, cols).unwrap()
            } else {
                raw.to_vec()
            }
        };
        let w1s = expected_scale(&data.w1_s[expert], w1_rows, w1_cols);
        let w3s = expected_scale(&data.w3_s[expert], w1_rows, w1_cols);
        let w2s = expected_scale(&data.w2_s[expert], w2_rows, w2_cols);
        assert_eq!(w1s.len(), layout.w1_scale_bytes());
        assert_eq!(w3s.len(), layout.w3_scale_bytes());
        assert_eq!(w2s.len(), layout.w2_scale_bytes());

        let w1 = bank.w1_w().as_bytes();
        let w3 = bank.w3_w().as_bytes();
        let w2 = bank.w2_w().as_bytes();
        let s1 = bank.w1_s().as_bytes();
        let s3 = bank.w3_s().as_bytes();
        let s2 = bank.w2_s().as_bytes();
        assert_eq!(
            &w1[slot * w1w_len..(slot + 1) * w1w_len],
            data.w1_w[expert].as_slice()
        );
        assert_eq!(
            &w3[slot * w3w_len..(slot + 1) * w3w_len],
            data.w3_w[expert].as_slice()
        );
        assert_eq!(
            &w2[slot * w2w_len..(slot + 1) * w2w_len],
            data.w2_w[expert].as_slice()
        );
        let w1s_len = layout.w1_scale_bytes();
        let w3s_len = layout.w3_scale_bytes();
        let w2s_len = layout.w2_scale_bytes();
        assert_eq!(
            &s1[slot * w1s_len..(slot + 1) * w1s_len],
            w1s.as_slice()
        );
        assert_eq!(
            &s3[slot * w3s_len..(slot + 1) * w3s_len],
            w3s.as_slice()
        );
        assert_eq!(
            &s2[slot * w2s_len..(slot + 1) * w2s_len],
            w2s.as_slice()
        );
    }

    fn empty_safetensors_store(dir: &Path) -> SafetensorsStore {
        let shard_path = dir.join("model.safetensors");
        let header = b"{}";
        let mut bytes = Vec::with_capacity(8 + header.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        fs::write(&shard_path, bytes).unwrap();
        SafetensorsStore::open_dir(dir).unwrap()
    }

    fn test_bank_for_layout(layout: ExpertLayout, bank_slots: usize) -> StagingBank {
        #[cfg(target_os = "macos")]
        {
            let device = Device::system_default().expect("Metal device");
            StagingBank::new(&device, layout, bank_slots).unwrap()
        }
        #[cfg(not(target_os = "macos"))]
        {
            StagingBank::new_host_for_test(layout, bank_slots).unwrap()
        }
    }

    #[test]
    fn start_load_decode_cached_honors_decode_nocache_env() {
        use crate::expert_pool::with_decode_nocache_env;

        let dir = temp_dir("decode_nocache_routing");
        let layout = ExpertLayout {
            num_experts: 8,
            dim: 256,
            inter_dim: 256,
            use_packed_scales: false,
        };
        let (store, data, ranges) = write_synthetic_safetensors(&dir, layout);
        let mut bank = test_bank_for_layout(layout, 4);
        for (env, expect_decode_cached) in [
            (None, true),
            (Some("0"), true),
            (Some("1"), false),
            (Some("true"), false),
        ] {
            with_decode_nocache_env(env, || {
                bank.files.clear();
                bank.decode_files.clear();
                bank.start_load_decode_cached(&[0u16, 3], &ranges, &store)
                    .unwrap();
                let map = bank.finish_load().unwrap();
                assert_eq!(map.len(), 2);
                for (slot, expert) in [0usize, 3].into_iter().enumerate() {
                    assert_eq!(map.get(&(expert as u16)), Some(&slot));
                    check_bank_expert(&bank, layout, &data, expert, slot);
                }
                if expect_decode_cached {
                    assert!(!bank.decode_files.is_empty(), "env={env:?}");
                    assert!(bank.files.is_empty(), "env={env:?}");
                } else {
                    assert!(!bank.files.is_empty(), "env={env:?}");
                    assert!(bank.decode_files.is_empty(), "env={env:?}");
                }
            });
        }
        drop(bank);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn subchunked_staging_raw_jobs_cover_exact_range_and_bytes() {
        use crate::expert_pool::DECODE_IO_ALIGN_BYTES;

        let dir = temp_dir("subchunk_staging_raw");
        let file_path = dir.join("weights.bin");
        let raw_len = 2 * DECODE_IO_MAX_CHUNK_BYTES + DECODE_IO_ALIGN_BYTES;
        let pad = DECODE_IO_ALIGN_BYTES;
        let total = pad + raw_len + 64;
        let file_bytes: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(37) + (i >> 8).wrapping_mul(13) + 9) & 0xFF) as u8)
            .collect();
        let mut file = File::create(&file_path).unwrap();
        file.write_all(&file_bytes).unwrap();
        file.flush().unwrap();
        drop(file);

        let expected_chunks = raw_len.div_ceil(DECODE_IO_MAX_CHUNK_BYTES);
        assert_eq!(expected_chunks, 3);
        let mut aligned = AlignedBuf::new(raw_len + 128);
        assert_eq!(
            aligned.as_mut_slice(raw_len + 128).as_ptr() as usize % PAGE_BYTES,
            0
        );

        for use_ubc_cache in [true, false] {
            for (file_offset, dst_off) in [
                (0u64, 0usize),
                (133u64, 0usize),
                (0u64, 17usize),
                (pad as u64 + 29, 31usize),
            ] {
                let range = bf_weights::FileByteRange {
                    path: file_path.clone(),
                    file_offset,
                    byte_len: raw_len,
                };
                let dst_slice = aligned.as_mut_slice(raw_len + 128);
                dst_slice.fill(0xA5);
                let dst_addr = dst_slice.as_ptr() as usize + dst_off;
                let mut files = HashMap::new();
                let mut jobs = Vec::new();
                let progress = Arc::new(LoadProgress::new(1));
                push_staging_job(
                    &mut jobs,
                    &mut files,
                    &range,
                    raw_len,
                    StagingIoKind::Raw,
                    dst_addr,
                    raw_len,
                    use_ubc_cache,
                    &progress,
                    true,
                )
                .unwrap();
                assert_eq!(files.len(), 1);
                assert_eq!(jobs.len(), expected_chunks);
                let mut covered = 0usize;
                for job in &jobs {
                    assert!(matches!(job.kind, StagingIoKind::Raw));
                    assert!(job.raw_len <= DECODE_IO_MAX_CHUNK_BYTES);
                    assert_eq!(job.raw_len, job.dst_len);
                    assert_eq!(job.raw_len % DECODE_IO_ALIGN_BYTES, 0);
                    assert_eq!(job.file_offset, file_offset + covered as u64);
                    assert_eq!(job.dst_addr, dst_addr + covered);
                    assert_eq!(job.use_ubc_cache, use_ubc_cache);
                    covered += job.raw_len;
                }
                assert_eq!(covered, raw_len);
                for job in &jobs {
                    run_staging_io_job(job).unwrap();
                }
                let dst_slice = aligned.as_mut_slice(raw_len + 128);
                let src_start = file_offset as usize;
                assert_eq!(
                    &dst_slice[dst_off..dst_off + raw_len],
                    &file_bytes[src_start..src_start + raw_len]
                );
                assert!(dst_slice[..dst_off].iter().all(|&b| b == 0xA5));
                assert!(dst_slice[dst_off + raw_len..].iter().all(|&b| b == 0xA5));
            }
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn build_staging_jobs_subchunks_small_batches_and_loads_bit_exact() {
        use crate::expert_pool::DECODE_IO_ALIGN_BYTES;

        let layout = ExpertLayout {
            num_experts: 3,
            dim: 4096,
            inter_dim: 1280,
            use_packed_scales: false,
        };
        let bank_slots = 3;
        let w1w_len = layout.w1_weight_bytes();
        let w2w_len = layout.w2_weight_bytes();
        let w1s_len = layout.w1_scale_raw_bytes();
        let w2s_len = layout.w2_scale_raw_bytes();
        assert!(w1w_len > DECODE_IO_MAX_CHUNK_BYTES);
        assert_eq!(w1w_len % DECODE_IO_ALIGN_BYTES, 0);
        let make_bytes = |seed: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| {
                    ((seed.wrapping_mul(101) + i.wrapping_mul(19) + (i >> 8)) & 0xFF) as u8
                })
                .collect()
        };

        for pad in [0usize, 133usize] {
            let dir = temp_dir(&format!("subchunk_build_{pad}"));
            let store = empty_safetensors_store(&dir);
            let file_path = dir.join("expert.bin");
            let w1_w = make_bytes(1 + pad, w1w_len);
            let w1_s = make_bytes(2 + pad, w1s_len);
            let w3_w = make_bytes(3 + pad, w1w_len);
            let w3_s = make_bytes(4 + pad, w1s_len);
            let w2_w = make_bytes(5 + pad, w2w_len);
            let w2_s = make_bytes(6 + pad, w2s_len);
            let mut file_bytes = vec![0xCCu8; pad];
            let mut push_tensor = |bytes: &[u8]| -> bf_weights::FileByteRange {
                let file_offset = file_bytes.len() as u64;
                file_bytes.extend_from_slice(bytes);
                bf_weights::FileByteRange {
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
            let mut file = File::create(&file_path).unwrap();
            file.write_all(&file_bytes).unwrap();
            file.flush().unwrap();
            drop(file);
            let expected = SyntheticData {
                w1_w: vec![w1_w],
                w3_w: vec![w3_w],
                w2_w: vec![w2_w],
                w1_s: vec![w1_s],
                w3_s: vec![w3_s],
                w2_s: vec![w2_s],
            };

            for use_ubc_cache in [true, false] {
                let bank = test_bank_for_layout(layout, bank_slots);
                let regions = BankRegions::from_bank(&bank);
                let mut files = HashMap::new();
                let (progress, jobs, map) = build_staging_jobs(
                    layout,
                    bank_slots,
                    &regions,
                    None,
                    &[0u16],
                    &ranges,
                    &store,
                    &mut files,
                    use_ubc_cache,
                )
                .unwrap();
                assert_eq!(map.get(&0), Some(&0));
                let expected_w_chunks = w1w_len.div_ceil(DECODE_IO_MAX_CHUNK_BYTES);
                assert_eq!(expected_w_chunks, 2);
                assert_eq!(
                    jobs.iter()
                        .filter(|job| matches!(job.kind, StagingIoKind::Raw))
                        .count(),
                    3 * expected_w_chunks
                );
                assert_eq!(jobs.len(), 3 * expected_w_chunks + 3);
                let weight_buffers = [
                    (bank.w1_w().as_bytes().as_ptr() as usize, w1w_len),
                    (bank.w3_w().as_bytes().as_ptr() as usize, w1w_len),
                    (bank.w2_w().as_bytes().as_ptr() as usize, w2w_len),
                ];
                for (base, len) in weight_buffers {
                    let mut chunks: Vec<&StagingIoJob> = jobs
                        .iter()
                        .filter(|job| {
                            matches!(job.kind, StagingIoKind::Raw)
                                && job.dst_addr >= base
                                && job.dst_addr < base + len
                        })
                        .collect();
                    chunks.sort_by_key(|job| job.dst_addr);
                    let mut covered = 0usize;
                    for job in chunks {
                        assert_eq!(job.dst_addr, base + covered);
                        assert!(job.raw_len <= DECODE_IO_MAX_CHUNK_BYTES);
                        covered += job.raw_len;
                    }
                    assert_eq!(covered, len);
                }
                submit_staging_jobs(jobs);
                progress.wait().unwrap();
                check_bank_expert(&bank, layout, &expected, 0, 0);
            }

            // Three experts in one batch keep the unsplit 6 jobs per expert.
            let bank = test_bank_for_layout(layout, bank_slots);
            let regions = BankRegions::from_bank(&bank);
            let mut files = HashMap::new();
            let ranges3 = vec![ranges[0].clone(), ranges[0].clone(), ranges[0].clone()];
            let (_progress, jobs, map) = build_staging_jobs(
                layout,
                bank_slots,
                &regions,
                None,
                &[0u16, 1, 2],
                &ranges3,
                &store,
                &mut files,
                false,
            )
            .unwrap();
            assert_eq!(map.len(), 3);
            assert_eq!(jobs.len(), 3 * 6);
            assert_eq!(
                jobs.iter()
                    .filter(|job| matches!(job.kind, StagingIoKind::Raw))
                    .count(),
                9
            );
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn prefill_staging_pool_loads_both_banks_unpacked_and_packed() {
        for use_packed_scales in [false, true] {
            let dir = temp_dir(if use_packed_scales { "packed" } else { "raw" });
            let layout = ExpertLayout {
                num_experts: 8,
                dim: 256,
                inter_dim: 256,
                use_packed_scales,
            };
            let (store, data, ranges) = write_synthetic_safetensors(&dir, layout);
            #[cfg(target_os = "macos")]
            let pool_result = {
                let device = Device::system_default().expect("Metal device");
                PrefillStagingPool::new(&device, layout, 4)
            };
            #[cfg(not(target_os = "macos"))]
            let pool_result = PrefillStagingPool::new_host_for_test(layout, 4);
            let mut pool = pool_result.unwrap();
            assert_eq!(pool.bank_slots(), 4);
            assert_eq!(pool.layout(), layout);

            let bank0_experts = [0u16, 2, 4, 6];
            let bank1_experts = [1u16, 3, 5, 7];
            pool.start_bank_load(0, 10, &bank0_experts, &ranges, &store)
                .unwrap();
            assert_eq!(
                pool.find_prefetched_bank(10),
                Some((0, &bank0_experts[..]))
            );
            assert_eq!(pool.find_prefetched(10), Some(0));

            // Second bank starts while the first is still in flight.
            pool.start_bank_load(1, 11, &bank1_experts, &ranges[..], &store)
                .unwrap();
            assert_eq!(
                pool.find_prefetched_bank(11),
                Some((1, &bank1_experts[..]))
            );
            assert_eq!(
                pool.find_prefetched_bank(10),
                Some((0, &bank0_experts[..]))
            );

            {
                let (bank0, map0) = pool.finish_bank_load(0).unwrap();
                assert_eq!(map0.len(), bank0_experts.len());
                for (slot, &expert) in bank0_experts.iter().enumerate() {
                    assert_eq!(map0.get(&expert), Some(&slot));
                    check_bank_expert(bank0, layout, &data, expert as usize, slot);
                }
            }
            {
                let (bank1, map1) = pool.finish_bank_load(1).unwrap();
                assert_eq!(map1.len(), bank1_experts.len());
                for (slot, &expert) in bank1_experts.iter().enumerate() {
                    assert_eq!(map1.get(&expert), Some(&slot));
                    check_bank_expert(bank1, layout, &data, expert as usize, slot);
                }
            }

            // Single ExpertFileRanges source loads one expert.
            let single = ranges[3].clone();
            pool.start_bank_load(0, 12, &[3u16], &single, &store)
                .unwrap();
            {
                let (bank0, map) = pool.finish_bank_load(0).unwrap();
                assert_eq!(map.get(&3), Some(&0));
                check_bank_expert(bank0, layout, &data, 3, 0);
            }

            // Decode-cached bank load uses the shared decode file cache and
            // works with the same per-layer range slice.
            let mut probation = test_bank_for_layout(layout, 4);
            probation
                .start_load_decode_cached(&[0u16, 3, 5, 7], &ranges, &store)
                .unwrap();
            let prob_map = probation.finish_load().unwrap();
            assert_eq!(prob_map.len(), 4);
            for (slot, expert) in [0usize, 3, 5, 7].into_iter().enumerate() {
                assert_eq!(prob_map.get(&(expert as u16)), Some(&slot));
                check_bank_expert(&probation, layout, &data, expert, slot);
            }
            // A repeat load reuses the cached decode shard handles.
            probation
                .start_load_decode_cached(&[3u16], &ranges, &store)
                .unwrap();
            let repeat_map = probation.finish_load().unwrap();
            assert_eq!(repeat_map.get(&3), Some(&0));
            check_bank_expert(&probation, layout, &data, 3, 0);

            // drain_all joins an in-flight load and clears staged metadata.
            pool.start_bank_load(0, 13, &[0u16, 1, 2, 3], &ranges, &store)
                .unwrap();
            pool.drain_all();
            assert_eq!(pool.find_prefetched_bank(13), None);

            // Dropping the pool while both banks have in-flight loads must join
            // workers before freeing the Metal/host buffers.
            pool.start_bank_load(0, 14, &bank0_experts, &ranges, &store)
                .unwrap();
            pool.start_bank_load(1, 15, &bank1_experts, &ranges, &store)
                .unwrap();
            drop(pool);

            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn finish_bank_load_clears_prefetched_layer_on_success() {
        let dir = temp_dir("finish_clears_prefetched");
        let layout = ExpertLayout {
            num_experts: 8,
            dim: 256,
            inter_dim: 256,
            use_packed_scales: false,
        };
        let (store, _data, ranges) = write_synthetic_safetensors(&dir, layout);
        #[cfg(target_os = "macos")]
        let pool_result = {
            let device = Device::system_default().expect("Metal device");
            PrefillStagingPool::new(&device, layout, 4)
        };
        #[cfg(not(target_os = "macos"))]
        let pool_result = PrefillStagingPool::new_host_for_test(layout, 4);
        let mut pool = pool_result.unwrap();

        pool.start_bank_load(0, 7, &[0u16, 1], &ranges, &store)
            .unwrap();
        assert!(pool.find_prefetched_bank(7).is_some());
        let map = {
            let (_bank, map) = pool.finish_bank_load(0).unwrap();
            map
        };
        assert_eq!(map.len(), 2);
        assert_eq!(pool.find_prefetched_bank(7), None);
        assert_eq!(pool.find_prefetched(7), None);

        // A fresh load into the same bank is matchable again while pending.
        pool.start_bank_load(0, 7, &[2u16], &ranges, &store)
            .unwrap();
        assert_eq!(
            pool.find_prefetched_bank(7),
            Some((0, &[2u16][..]))
        );
        pool.drain_all();
        assert_eq!(pool.find_prefetched_bank(7), None);
        drop(pool);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn aligned_pread_handles_unaligned_offsets_large_chunks_and_eof() {
        let dir = temp_dir("aligned_pread");
        let path = dir.join("blob.bin");
        let total = BOUNCE_CHUNK_BYTES + 12_345;
        let file_bytes: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(31) + 7) & 0xFF) as u8)
            .collect();
        let mut file = File::create(&path).unwrap();
        file.write_all(&file_bytes).unwrap();
        file.flush().unwrap();
        let file = File::open(&path).unwrap();

        // Unaligned offset and destination into a plain Vec.
        let mut small = vec![0u8; 5000];
        pread_aligned(&file, 13, &mut small, &path).unwrap();
        assert_eq!(small.as_slice(), &file_bytes[13..13 + 5000]);

        // Aligned offset/destination/length takes the direct path.
        let mut aligned_buf = AlignedBuf::new(3 * PAGE_BYTES);
        let aligned = aligned_buf.as_mut_slice(3 * PAGE_BYTES);
        pread_aligned(&file, 2 * PAGE_BYTES as u64, aligned, &path).unwrap();
        assert_eq!(
            aligned,
            &file_bytes[2 * PAGE_BYTES..5 * PAGE_BYTES]
        );

        // Large unaligned read crossing the bounce chunk boundary.
        let start = 17usize;
        let len = BOUNCE_CHUNK_BYTES + 4321;
        let mut large = vec![0u8; len];
        pread_aligned(&file, start as u64, &mut large, &path).unwrap();
        assert_eq!(large.as_slice(), &file_bytes[start..start + len]);

        // Unaligned read whose aligned page range extends past EOF.
        let tail_start = total - 1000;
        let mut tail = vec![0u8; 1000];
        pread_aligned(&file, tail_start as u64, &mut tail, &path).unwrap();
        assert_eq!(tail.as_slice(), &file_bytes[tail_start..]);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn encoder_ubc_cache_default_and_env_parsing() {
        assert!(!resolve_prefill_encoder_ubc(None));
        assert!(!resolve_prefill_encoder_ubc(Some("")));
        assert!(!resolve_prefill_encoder_ubc(Some("unexpected")));
        assert!(resolve_prefill_encoder_ubc(Some("1")));
        assert!(resolve_prefill_encoder_ubc(Some("true")));
        assert!(resolve_prefill_encoder_ubc(Some("ON")));
        assert!(resolve_prefill_encoder_ubc(Some("yes")));
        assert!(!resolve_prefill_encoder_ubc(Some("0")));
        assert!(!resolve_prefill_encoder_ubc(Some(" false ")));
        assert!(!resolve_prefill_encoder_ubc(Some("off")));
        assert!(!resolve_prefill_encoder_ubc(Some("No")));

        let enabled = prefill_encoder_ubc_enabled();
        assert_eq!(prefill_layer_uses_ubc(0), enabled);
        assert_eq!(
            prefill_layer_uses_ubc(PREFILL_ENCODER_LAYERS - 1),
            enabled
        );
        assert!(!prefill_layer_uses_ubc(PREFILL_ENCODER_LAYERS));
        assert!(!prefill_layer_uses_ubc(39));
    }

    #[test]
    fn start_bank_load_with_cache_mode_selects_ubc_and_nocache_handles() {
        let dir = temp_dir("cache_mode");
        let layout = ExpertLayout {
            num_experts: 8,
            dim: 256,
            inter_dim: 256,
            use_packed_scales: true,
        };
        let (store, data, ranges) = write_synthetic_safetensors(&dir, layout);
        #[cfg(target_os = "macos")]
        let pool_result = {
            let device = Device::system_default().expect("Metal device");
            PrefillStagingPool::new(&device, layout, 4)
        };
        #[cfg(not(target_os = "macos"))]
        let pool_result = PrefillStagingPool::new_host_for_test(layout, 4);
        let mut pool = pool_result.unwrap();

        // Explicit UBC-cached load populates only the UBC handle map and
        // stages bit-exact expert bytes.
        pool.start_bank_load_with_cache_mode(0, 3, &[0u16, 2, 5, 7], &ranges, &store, true)
            .unwrap();
        assert!(!pool.ubc_files.is_empty());
        assert!(pool.files.is_empty());
        let ubc_handle = Arc::clone(pool.ubc_files.values().next().unwrap());
        {
            let (bank, map) = pool.finish_bank_load(0).unwrap();
            for (slot, &expert) in [0u16, 2, 5, 7].iter().enumerate() {
                assert_eq!(map.get(&expert), Some(&slot));
                check_bank_expert(bank, layout, &data, expert as usize, slot);
            }
        }
        // A repeat UBC-cached load reuses the same cached shard handle.
        pool.start_bank_load_with_cache_mode(0, 4, &[1u16], &ranges, &store, true)
            .unwrap();
        assert!(Arc::ptr_eq(
            pool.ubc_files.values().next().unwrap(),
            &ubc_handle
        ));
        {
            let (bank, map) = pool.finish_bank_load(0).unwrap();
            assert_eq!(map.get(&1), Some(&0));
            check_bank_expert(bank, layout, &data, 1, 0);
        }

        // Explicit raw F_NOCACHE load populates the nocache handle map only.
        pool.start_bank_load_with_cache_mode(1, 21, &[3u16, 4, 6], &ranges, &store, false)
            .unwrap();
        assert!(!pool.files.is_empty());
        assert_eq!(pool.ubc_files.len(), 1);
        let nocache_handle = Arc::clone(pool.files.values().next().unwrap());
        assert!(!Arc::ptr_eq(&nocache_handle, &ubc_handle));
        {
            let (bank, map) = pool.finish_bank_load(1).unwrap();
            for (slot, &expert) in [3u16, 4, 6].iter().enumerate() {
                assert_eq!(map.get(&expert), Some(&slot));
                check_bank_expert(bank, layout, &data, expert as usize, slot);
            }
        }
        pool.start_bank_load_with_cache_mode(1, 22, &[1u16], &ranges, &store, false)
            .unwrap();
        assert!(Arc::ptr_eq(
            pool.files.values().next().unwrap(),
            &nocache_handle
        ));
        pool.drain_all();
        drop(pool);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cached_pread_reads_directly_without_bounce_for_aligned_and_unaligned_ranges() {
        let dir = temp_dir("cached_pread");
        let path = dir.join("blob.bin");
        let total = 3 * PAGE_BYTES;
        let file_bytes: Vec<u8> = (0..total)
            .map(|i| ((i.wrapping_mul(29) + 11) & 0xFF) as u8)
            .collect();
        let mut file = File::create(&path).unwrap();
        file.write_all(&file_bytes).unwrap();
        file.flush().unwrap();
        let file = File::open(&path).unwrap();

        // Aligned offset/length copied straight into an unaligned destination
        // slice (simulating a Metal bank slot slice) via the UBC-cached path.
        let mut storage = vec![0u8; 2 * PAGE_BYTES + 64];
        let dst = &mut storage[13..13 + PAGE_BYTES];
        pread_with_cache_mode(&file, PAGE_BYTES as u64, dst, &path, true).unwrap();
        assert_eq!(dst, &file_bytes[PAGE_BYTES..2 * PAGE_BYTES]);

        // Unaligned cached reads also copy directly without a bounce buffer.
        let dst2 = &mut storage[7..7 + 1234];
        pread_with_cache_mode(&file, 19, dst2, &path, true).unwrap();
        assert_eq!(dst2, &file_bytes[19..19 + 1234]);

        // Raw F_NOCACHE path falls back to bounce for an unaligned destination
        // and still matches bit-for-bit.
        let dst3 = &mut storage[31..31 + PAGE_BYTES];
        pread_with_cache_mode(&file, 2 * PAGE_BYTES as u64, dst3, &path, false).unwrap();
        assert_eq!(dst3, &file_bytes[2 * PAGE_BYTES..3 * PAGE_BYTES]);

        // EOF short-read errors propagate identically on the cached path.
        let mut short = vec![0u8; 32];
        let err = pread_with_cache_mode(&file, total as u64 - 8, &mut short, &path, true)
            .unwrap_err();
        assert!(matches!(err, OffloadError::Io { .. }));

        fs::remove_dir_all(&dir).unwrap();
    }

    static PREFILL_SMALL_UBC_ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_prefill_small_ubc_env<T>(value: Option<&str>, f: impl FnOnce() -> T) -> T {
        let _guard = PREFILL_SMALL_UBC_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let previous = std::env::var_os(PREFILL_SMALL_UBC_ENV);
        match value {
            // SAFETY: serialized by `PREFILL_SMALL_UBC_ENV_LOCK`.
            Some(v) => unsafe { std::env::set_var(PREFILL_SMALL_UBC_ENV, v) },
            None => unsafe { std::env::remove_var(PREFILL_SMALL_UBC_ENV) },
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        match previous {
            // SAFETY: serialized by `PREFILL_SMALL_UBC_ENV_LOCK`.
            Some(v) => unsafe { std::env::set_var(PREFILL_SMALL_UBC_ENV, v) },
            None => unsafe { std::env::remove_var(PREFILL_SMALL_UBC_ENV) },
        }
        match result {
            Ok(value) => value,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    #[test]
    fn small_prefill_ubc_selector_and_kill_switch() {
        assert!(resolve_prefill_small_ubc(None));
        assert!(resolve_prefill_small_ubc(Some("")));
        assert!(resolve_prefill_small_ubc(Some("1")));
        assert!(resolve_prefill_small_ubc(Some("true")));
        assert!(resolve_prefill_small_ubc(Some("on")));
        assert!(!resolve_prefill_small_ubc(Some("0")));
        assert!(!resolve_prefill_small_ubc(Some(" 0 ")));
        assert!(!resolve_prefill_small_ubc(Some("false")));
        assert!(!resolve_prefill_small_ubc(Some("OFF")));
        assert!(!resolve_prefill_small_ubc(Some("no")));

        with_prefill_small_ubc_env(None, || {
            assert!(use_ubc_for_small_prefill(0));
            assert!(use_ubc_for_small_prefill(1));
            assert!(use_ubc_for_small_prefill(512));
            assert!(use_ubc_for_small_prefill(PREFILL_SMALL_UBC_MAX_TOKENS));
            assert!(!use_ubc_for_small_prefill(PREFILL_SMALL_UBC_MAX_TOKENS + 1));
            assert!(!use_ubc_for_small_prefill(4096));
        });

        for kill in ["0", "false", "off", "no"] {
            with_prefill_small_ubc_env(Some(kill), || {
                assert!(!use_ubc_for_small_prefill(1), "kill={kill}");
                assert!(
                    !use_ubc_for_small_prefill(PREFILL_SMALL_UBC_MAX_TOKENS),
                    "kill={kill}"
                );
                assert!(
                    !use_ubc_for_small_prefill(PREFILL_SMALL_UBC_MAX_TOKENS + 1),
                    "kill={kill}"
                );
            });
        }
    }

    #[test]
    fn start_load_for_prefill_tokens_routes_small_turns_to_ubc_and_large_to_nocache() {
        let dir = temp_dir("small_prefill_ubc");
        let layout = ExpertLayout {
            num_experts: 8,
            dim: 256,
            inter_dim: 256,
            use_packed_scales: true,
        };
        let (store, data, ranges) = write_synthetic_safetensors(&dir, layout);

        with_prefill_small_ubc_env(None, || {
            let mut bank = test_bank_for_layout(layout, 4);
            bank.start_load_for_prefill_tokens(25, &[0u16, 2], &ranges, &store, 512)
                .unwrap();
            assert!(!bank.decode_files.is_empty());
            assert!(bank.files.is_empty());
            let map = bank.finish_load().unwrap();
            for (slot, &expert) in [0u16, 2].iter().enumerate() {
                assert_eq!(map.get(&expert), Some(&slot));
                check_bank_expert(&bank, layout, &data, expert as usize, slot);
            }

            // Boundary: exactly 1024 tokens still uses UBC handle.
            bank.decode_files.clear();
            bank.files.clear();
            bank.start_load_for_prefill_tokens(25, &[3u16], &ranges, &store, 1024)
                .unwrap();
            assert!(!bank.decode_files.is_empty());
            assert!(bank.files.is_empty());
            let map = bank.finish_load().unwrap();
            assert_eq!(map.get(&3), Some(&0));
            check_bank_expert(&bank, layout, &data, 3, 0);

            // Large cold prefill (> 1024 tokens) bypasses UBC via F_NOCACHE.
            bank.decode_files.clear();
            bank.files.clear();
            bank.start_load_for_prefill_tokens(25, &[4u16, 5], &ranges, &store, 1025)
                .unwrap();
            assert!(bank.decode_files.is_empty());
            assert!(!bank.files.is_empty());
            let map = bank.finish_load().unwrap();
            for (slot, &expert) in [4u16, 5].iter().enumerate() {
                assert_eq!(map.get(&expert), Some(&slot));
                check_bank_expert(&bank, layout, &data, expert as usize, slot);
            }

            // Pool-level helper routes decoder-layer small turns through ubc_files.
            #[cfg(target_os = "macos")]
            let pool_result = {
                let device = Device::system_default().expect("Metal device");
                PrefillStagingPool::new(&device, layout, 4)
            };
            #[cfg(not(target_os = "macos"))]
            let pool_result = PrefillStagingPool::new_host_for_test(layout, 4);
            let mut pool = pool_result.unwrap();
            pool.start_bank_load_for_prefill_tokens(0, 25, &[1u16, 6], &ranges, &store, 256)
                .unwrap();
            assert!(!pool.ubc_files.is_empty());
            assert!(pool.files.is_empty());
            {
                let (bank0, map) = pool.finish_bank_load(0).unwrap();
                for (slot, &expert) in [1u16, 6].iter().enumerate() {
                    assert_eq!(map.get(&expert), Some(&slot));
                    check_bank_expert(bank0, layout, &data, expert as usize, slot);
                }
            }
            pool.start_bank_load_for_prefill_tokens(1, 25, &[7u16], &ranges, &store, 2048)
                .unwrap();
            assert!(!pool.files.is_empty());
            assert_eq!(pool.ubc_files.len(), 1);
            pool.drain_all();
        });

        // Kill-switch BF_PREFILL_SMALL_UBC=0 forces F_NOCACHE even for small turns.
        with_prefill_small_ubc_env(Some("0"), || {
            let mut bank = test_bank_for_layout(layout, 4);
            bank.start_load_for_prefill_tokens(25, &[0u16, 1], &ranges, &store, 128)
                .unwrap();
            assert!(bank.decode_files.is_empty());
            assert!(!bank.files.is_empty());
            let map = bank.finish_load().unwrap();
            for (slot, &expert) in [0u16, 1].iter().enumerate() {
                assert_eq!(map.get(&expert), Some(&slot));
                check_bank_expert(&bank, layout, &data, expert as usize, slot);
            }
        });

        fs::remove_dir_all(&dir).unwrap();
    }
}
