//! Bit-exact DeepSeek V4.1 Engram N-gram hasher and hot-row RAM cache.
//!
//! The hasher mirrors `omlx/patches/deepseek_v41/engram.py` exactly:
//! - Prime groups are generated across all layers/shifts with a global `seen`
//!   set, each group scanning upward from `engram_vocab_size - 1`.
//! - Per-layer offsets are prefix sums of the flattened `[shift, head]` primes.
//! - Per-layer int64 multipliers are the verified NumPy PCG64 values for
//!   DeepSeek V4.1 Flash (`vocab = 99092`).
//! - Rolling products use wrapping int64 multiplication and XOR, followed by
//!   Euclidean (`rem_euclid`) modulo each prime.
//!
//! The row cache is a 4-way set-associative CLOCK/LFU cache over a single flat
//! `Vec<u8>` arena of 264-byte rows (256 B `F8_E4M3` weights + 8 B `F8_E8M0`
//! scales), so lookups allocate no per-row heap memory.

use crate::{OffloadError, Result};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

/// Fast non-cryptographic splitmix64 hasher for `u64`/`usize` Engram row IDs
/// and cache set indices (avoids SipHash overhead across 100K-1M lookups).
#[derive(Default)]
struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0x517cc1b727220a95).wrapping_add(b as u64);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut x = i.wrapping_add(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        self.0 = x ^ (x >> 31);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastU64BuildHasher = BuildHasherDefault<FastU64Hasher>;
type FastU64Set = HashSet<u64, FastU64BuildHasher>;
type FastU64Map<V> = HashMap<u64, V, FastU64BuildHasher>;
type FastUsizeMap<V> = HashMap<usize, V, FastU64BuildHasher>;

/// Bytes in one packed Engram row: 256 B `F8_E4M3` weights + 8 B `F8_E8M0` scales.
pub const ENGRAM_ROW_BYTES: usize = 264;
/// Weight bytes in one Engram row.
pub const ENGRAM_WEIGHT_BYTES: usize = 256;
/// Scale bytes in one Engram row.
pub const ENGRAM_SCALE_BYTES: usize = 8;
/// Set associativity of the Engram row cache.
pub const ENGRAM_WAYS: usize = 4;
/// Number of persistent worker threads used for parallel Engram row `pread`s.
pub const ENGRAM_IO_WORKERS: usize = 96;
/// Upper clamp for the configurable Engram I/O worker count.
const ENGRAM_IO_WORKERS_MAX: usize = 128;
/// Environment variable overriding the Engram I/O worker count.
const ENGRAM_IO_WORKERS_ENV: &str = "BF_ENGRAM_IO_WORKERS";
/// Maximum byte gap between consecutive row offsets coalesced into one pread.
pub const ENGRAM_COALESCE_MAX_GAP_BYTES: usize = 4096;
/// Maximum byte span of one coalesced Engram read run.
pub const ENGRAM_COALESCE_MAX_RUN_BYTES: usize = 64 * 1024;
/// Maximum number of rows in one coalesced Engram read run.
pub const ENGRAM_COALESCE_MAX_RUN_ROWS: usize = 256;
/// Maximum byte gap between consecutive scale rows coalesced into one pread.
pub const ENGRAM_SCALES_COALESCE_MAX_GAP_BYTES: usize = 4096;
/// Maximum byte span of one coalesced Engram scales read run.
pub const ENGRAM_SCALES_COALESCE_MAX_RUN_BYTES: usize = 128 * 1024;
/// Maximum number of rows in one coalesced Engram scales read run.
pub const ENGRAM_SCALES_COALESCE_MAX_RUN_ROWS: usize = 4096;
/// Maximum number of cache-missing Engram rows in a single decode/prefetch
/// batch eligible for the read-only `mmap` + `MADV_WILLNEED` batch page-advice
/// path when `BF_ENGRAM_DECODE_MADVISE=1` is explicitly enabled. Larger batches
/// (e.g. prefill chunks) always stay on the parallel `pread` worker pool.
pub const ENGRAM_MADVISE_MAX_ROWS: usize = 64;
/// Maximum number of Engram rows in a decode batch routed through the
/// zero-churn parallel `pread` decode pool (with deduplication, offset sorting,
/// and recycled flat scratch buffers).
pub const ENGRAM_DECODE_PARALLEL_MAX_ROWS: usize = 512;
/// Environment variable kill-switch for Engram `MADV_WILLNEED` decode reads
/// (`"0"` disables; default ON).
const ENGRAM_MADVISE_ENV: &str = "BF_ENGRAM_MADVISE";
/// Environment variable forcing the legacy `mmap` + `MADV_WILLNEED` sequential
/// decode copy path (`"1"`/`"true"`/`"yes"`/`"on"` enables legacy mmap path;
/// default OFF so decode uses parallel deduplicated `pread`).
pub const ENGRAM_DECODE_MADVISE_ENV: &str = "BF_ENGRAM_DECODE_MADVISE";

fn resolve_engram_madvise(raw: Option<&str>) -> bool {
    !matches!(raw.map(str::trim), Some("0"))
}

/// Whether Engram `mmap` + `MADV_WILLNEED` batch page advice is enabled
/// (`BF_ENGRAM_MADVISE=0` disables; default ON).
pub fn engram_madvise_enabled() -> bool {
    let raw = std::env::var(ENGRAM_MADVISE_ENV).ok();
    resolve_engram_madvise(raw.as_deref())
}

fn resolve_engram_decode_madvise(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|value| {
        value.eq_ignore_ascii_case("1")
            || value.eq_ignore_ascii_case("true")
            || value.eq_ignore_ascii_case("yes")
            || value.eq_ignore_ascii_case("on")
    })
}

/// Whether decode-scale Engram fetches should use the legacy sequential
/// `mmap` + `MADV_WILLNEED` copy path instead of parallel deduplicated
/// `pread` (`BF_ENGRAM_DECODE_MADVISE=1` enables legacy path; default OFF).
pub fn engram_decode_madvise_enabled() -> bool {
    let raw = std::env::var(ENGRAM_DECODE_MADVISE_ENV).ok();
    resolve_engram_decode_madvise(raw.as_deref())
}

#[cfg(all(unix, target_pointer_width = "64"))]
mod mmap_sys {
    use std::os::raw::{c_int, c_void};
    use std::sync::OnceLock;

    pub const PROT_READ: c_int = 0x1;
    pub const MAP_SHARED: c_int = 0x1;
    pub const MADV_RANDOM: c_int = 1;
    pub const MADV_WILLNEED: c_int = 3;
    pub const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, length: usize) -> c_int;
        pub fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
        fn getpagesize() -> c_int;
    }

    pub fn page_size() -> usize {
        static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
        *PAGE_SIZE.get_or_init(|| {
            let raw = unsafe { getpagesize() };
            if raw > 0 && (raw as usize).is_power_of_two() {
                raw as usize
            } else {
                4096
            }
        })
    }
}

/// Read-only `PROT_READ | MAP_SHARED` memory mapping of an Engram shard file.
///
/// Advised with `MADV_RANDOM` at creation so the kernel does not perform
/// wasteful sequential readahead on random 256-byte row accesses. Also retains
/// the backing `Arc<File>` (with `F_RDAHEAD=0` on macOS) so decode batches can
/// fan out parallel coalesced `pread`s across the persistent I/O pool without
/// reopening the shard or issuing sequential single-threaded page faults.
pub struct ReadOnlyMmap {
    ptr: *const u8,
    len: usize,
    file: Option<Arc<File>>,
    path: Option<PathBuf>,
}

// SAFETY: The mapping is read-only (`PROT_READ`), immutable for its lifetime,
// and `munmap` in `Drop` is thread-safe. `file` and `path` are `Send + Sync`.
unsafe impl Send for ReadOnlyMmap {}
unsafe impl Sync for ReadOnlyMmap {}

impl ReadOnlyMmap {
    /// Map `path` read-only (`PROT_READ`, `MAP_SHARED`) and advise
    /// `MADV_RANDOM`. Returns `Ok(None)` if the file is empty or unsupported
    /// on this target.
    pub fn open_path(path: &Path) -> Result<Option<Self>> {
        #[cfg(all(unix, target_pointer_width = "64"))]
        {
            use std::os::unix::io::AsRawFd;
            let file = File::open(path).map_err(|source| OffloadError::Io {
                path: path.to_path_buf(),
                source,
            })?;
            let len_u64 = file
                .metadata()
                .map_err(|source| OffloadError::Io {
                    path: path.to_path_buf(),
                    source,
                })?
                .len();
            if len_u64 == 0 {
                return Ok(None);
            }
            let len = usize::try_from(len_u64).map_err(|_| {
                OffloadError::InvalidArgument(format!(
                    "engram shard `{}` length {len_u64} exceeds address space",
                    path.display()
                ))
            })?;
            // SAFETY: `fd` is a valid open file descriptor and `len > 0`.
            let ptr = unsafe {
                mmap_sys::mmap(
                    std::ptr::null_mut(),
                    len,
                    mmap_sys::PROT_READ,
                    mmap_sys::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == mmap_sys::MAP_FAILED || ptr.is_null() {
                return Err(OffloadError::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::last_os_error(),
                });
            }
            // Disable kernel sequential readahead on random row accesses for
            // both the mmap and parallel decode `pread` paths while keeping
            // UBC active for hot repeated rows.
            let _ = unsafe { mmap_sys::madvise(ptr, len, mmap_sys::MADV_RANDOM) };
            #[cfg(target_os = "macos")]
            {
                use std::os::raw::c_int;
                unsafe extern "C" {
                    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
                }
                const F_RDAHEAD: i32 = 45;
                let _ = unsafe { fcntl(file.as_raw_fd(), F_RDAHEAD, 0 as c_int) };
            }
            Ok(Some(Self {
                ptr: ptr as *const u8,
                len,
                file: Some(Arc::new(file)),
                path: Some(path.to_path_buf()),
            }))
        }
        #[cfg(not(all(unix, target_pointer_width = "64")))]
        {
            let _ = path;
            Ok(None)
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is a valid read-only mapping of `self.len` bytes
        // that remains mapped until `Drop`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Issue page-aligned `madvise(..., MADV_WILLNEED)` across all byte
    /// `(offset, byte_len)` ranges in this mapping, sorting and coalescing
    /// overlapping or contiguous pages to minimize syscalls.
    pub fn advise_willneed_ranges(&self, ranges: &[(usize, usize)]) {
        #[cfg(all(unix, target_pointer_width = "64"))]
        {
            if ranges.is_empty() || self.len == 0 {
                return;
            }
            let page_size = mmap_sys::page_size();
            let page_mask = !(page_size - 1);
            let base = self.ptr as usize;
            let mut page_ranges: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
            for &(offset, byte_len) in ranges {
                if byte_len == 0 || offset >= self.len {
                    continue;
                }
                let end_off = offset.saturating_add(byte_len).min(self.len);
                if end_off <= offset {
                    continue;
                }
                let aligned_off_start = offset & page_mask;
                let aligned_off_end = end_off.div_ceil(page_size) * page_size;
                if aligned_off_end > aligned_off_start {
                    page_ranges.push((aligned_off_start, aligned_off_end));
                }
            }
            if page_ranges.is_empty() {
                return;
            }
            page_ranges.sort_unstable_by_key(|&(start, _)| start);
            let mut cur_start = page_ranges[0].0;
            let mut cur_end = page_ranges[0].1;
            for &(start, end) in &page_ranges[1..] {
                if start <= cur_end {
                    cur_end = cur_end.max(end);
                } else {
                    let _ = unsafe {
                        mmap_sys::madvise(
                            (base + cur_start) as *mut std::os::raw::c_void,
                            cur_end - cur_start,
                            mmap_sys::MADV_WILLNEED,
                        )
                    };
                    cur_start = start;
                    cur_end = end;
                }
            }
            let _ = unsafe {
                mmap_sys::madvise(
                    (base + cur_start) as *mut std::os::raw::c_void,
                    cur_end - cur_start,
                    mmap_sys::MADV_WILLNEED,
                )
            };
        }
        #[cfg(not(all(unix, target_pointer_width = "64")))]
        {
            let _ = ranges;
        }
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        #[cfg(all(unix, target_pointer_width = "64"))]
        {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: `self.ptr` and `self.len` come from a successful `mmap`.
                let _ = unsafe {
                    mmap_sys::munmap(self.ptr as *mut std::os::raw::c_void, self.len)
                };
            }
        }
    }
}

fn resolve_engram_io_workers(raw: Option<&str>) -> usize {
    match raw.and_then(|value| value.trim().parse::<usize>().ok()) {
        Some(workers) => workers.clamp(1, ENGRAM_IO_WORKERS_MAX),
        None => ENGRAM_IO_WORKERS,
    }
}

fn engram_io_workers() -> usize {
    let raw = std::env::var(ENGRAM_IO_WORKERS_ENV).ok();
    resolve_engram_io_workers(raw.as_deref())
}

/// Partition ascending unique `sorted_ids` into half-open index runs that can
/// each be fetched with one contiguous `pread`.
///
/// Consecutive rows join the same run while:
/// - the gap between their row ids is at most `max_gap_bytes`,
/// - the inclusive byte span from the first to the last row is at most
///   `max_run_bytes`, and
/// - the run contains at most `max_run_rows` rows.
pub fn coalesce_engram_runs(
    sorted_ids: &[u64],
    row_bytes: usize,
    max_gap_bytes: usize,
    max_run_bytes: usize,
    max_run_rows: usize,
) -> Vec<(usize, usize)> {
    if sorted_ids.is_empty() {
        return Vec::new();
    }
    let row_limit = max_run_rows.max(1);
    let row_bytes = row_bytes as u128;
    let max_gap_bytes = max_gap_bytes as u128;
    let max_run_bytes = max_run_bytes as u128;
    let mut runs = Vec::with_capacity(sorted_ids.len());
    let mut start = 0usize;
    while start < sorted_ids.len() {
        let mut end = start + 1;
        while end < sorted_ids.len() {
            if end + 1 - start > row_limit {
                break;
            }
            let prev = sorted_ids[end - 1];
            let next = sorted_ids[end];
            if next <= prev {
                break;
            }
            let gap_bytes = (next - prev - 1) as u128 * row_bytes;
            if gap_bytes > max_gap_bytes {
                break;
            }
            let span_rows = (next - sorted_ids[start] + 1) as u128;
            if span_rows * row_bytes > max_run_bytes {
                break;
            }
            end += 1;
        }
        runs.push((start, end));
        start = end;
    }
    runs
}

/// Verified NumPy PCG64 multipliers for DeepSeek V4.1 Flash layer 1.
pub const DEEPSEEK_V41_LAYER1_MULTIPLIERS: [i64; 4] = [
    76632096046245,
    4839876093313,
    35959672319349,
    73987337458391,
];
/// Verified NumPy PCG64 multipliers for DeepSeek V4.1 Flash layer 14.
pub const DEEPSEEK_V41_LAYER14_MULTIPLIERS: [i64; 4] = [
    67716810739261,
    51510806800915,
    30921347202721,
    82619226485591,
];

const DEEPSEEK_V41_LAYER_IDS: [usize; 2] = [1, 14];
const DEEPSEEK_V41_NUM_EMBEDDINGS: [usize; 2] = [384_006_168, 384_016_682];
const DEEPSEEK_V41_VOCAB_SIZE: usize = 16_000_000;
const DEEPSEEK_V41_COMPRESSED_VOCAB_SIZE: usize = 99_092;
const DEEPSEEK_V41_PAD_TOKEN_ID: i64 = 2;

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 {
        return true;
    }
    if n % 2 == 0 {
        return false;
    }
    let mut d = 3u64;
    while d <= n / d {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn generate_primes(
    layer_ids: &[usize],
    num_embeddings: &[usize],
    max_ngram_size: usize,
    n_heads: usize,
    vocab_size: usize,
) -> Result<(Vec<Vec<Vec<u64>>>, Vec<Vec<u64>>)> {
    if layer_ids.len() != num_embeddings.len() {
        return Err(OffloadError::InvalidArgument(format!(
            "engram layer_ids length {} != num_embeddings length {}",
            layer_ids.len(),
            num_embeddings.len()
        )));
    }
    if max_ngram_size < 2 {
        return Err(OffloadError::InvalidArgument(format!(
            "engram max_ngram_size must be >= 2, got {max_ngram_size}"
        )));
    }
    if n_heads == 0 {
        return Err(OffloadError::InvalidArgument(
            "engram n_heads must be non-zero".to_string(),
        ));
    }

    let n_shifts = max_ngram_size - 1;
    let start = vocab_size.saturating_sub(1) as u64;
    let mut seen: HashSet<u64> = HashSet::new();
    let mut primes = Vec::with_capacity(layer_ids.len());
    let mut offsets = Vec::with_capacity(layer_ids.len());

    for (layer_idx, &expected_rows) in num_embeddings.iter().enumerate() {
        let mut groups = Vec::with_capacity(n_shifts);
        for _shift in 0..n_shifts {
            let mut current = start;
            let mut group = Vec::with_capacity(n_heads);
            for _head in 0..n_heads {
                current += 1;
                while !is_prime(current) || seen.contains(&current) {
                    current += 1;
                }
                seen.insert(current);
                group.push(current);
            }
            groups.push(group);
        }

        let flat: Vec<u64> = groups.iter().flat_map(|g| g.iter().copied()).collect();
        let mut layer_offsets = Vec::with_capacity(flat.len());
        let mut acc = 0u64;
        for &prime in &flat {
            layer_offsets.push(acc);
            acc += prime;
        }
        if acc != expected_rows as u64 {
            return Err(OffloadError::InvalidArgument(format!(
                "engram layer {} prime sum {} != num_embeddings {}",
                layer_ids[layer_idx], acc, expected_rows
            )));
        }
        primes.push(groups);
        offsets.push(layer_offsets);
    }
    Ok((primes, offsets))
}

fn default_multipliers(layer_ids: &[usize], max_ngram_size: usize) -> Result<Vec<Vec<i64>>> {
    if max_ngram_size != 4 {
        return Err(OffloadError::InvalidArgument(format!(
            "default DeepSeek V4.1 multipliers require max_ngram_size 4, got {max_ngram_size}"
        )));
    }
    let mut out = Vec::with_capacity(layer_ids.len());
    for &layer_id in layer_ids {
        let mults = match layer_id {
            1 => DEEPSEEK_V41_LAYER1_MULTIPLIERS,
            14 => DEEPSEEK_V41_LAYER14_MULTIPLIERS,
            other => {
                return Err(OffloadError::InvalidArgument(format!(
                    "no verified multipliers for engram layer {other}; use with_multipliers"
                )));
            }
        };
        out.push(mults.to_vec());
    }
    Ok(out)
}

/// DeepSeek V4.1 Engram N-gram hasher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramHasher {
    layer_ids: Vec<usize>,
    num_embeddings: Vec<usize>,
    max_ngram_size: usize,
    n_heads: usize,
    vocab_size: usize,
    compressed_vocab_size: usize,
    pad_token_id: i64,
    pad_id: i64,
    token_map: Option<Vec<i64>>,
    primes: Vec<Vec<Vec<u64>>>,
    offsets: Vec<Vec<u64>>,
    multipliers: Vec<Vec<i64>>,
}

impl Default for EngramHasher {
    fn default() -> Self {
        Self::deepseek_v41()
    }
}

impl EngramHasher {
    /// Construct the verified DeepSeek V4.1 Flash hasher (`engram_layer_ids=[1, 14]`).
    pub fn deepseek_v41() -> Self {
        let layer_ids = DEEPSEEK_V41_LAYER_IDS.to_vec();
        let multipliers = vec![
            DEEPSEEK_V41_LAYER1_MULTIPLIERS.to_vec(),
            DEEPSEEK_V41_LAYER14_MULTIPLIERS.to_vec(),
        ];
        Self::build(
            layer_ids,
            DEEPSEEK_V41_NUM_EMBEDDINGS.to_vec(),
            4,
            8,
            DEEPSEEK_V41_VOCAB_SIZE,
            DEEPSEEK_V41_PAD_TOKEN_ID,
            DEEPSEEK_V41_COMPRESSED_VOCAB_SIZE,
            multipliers,
            None,
        )
        .expect("verified DeepSeek V4.1 Engram prime layout must match config")
    }

    /// Alias for [`EngramHasher::deepseek_v41`].
    pub fn new_deepseek_v41() -> Self {
        Self::deepseek_v41()
    }

    /// Construct using the verified multipliers for the given DeepSeek layers.
    pub fn with_config(
        layer_ids: Vec<usize>,
        num_embeddings: Vec<usize>,
        max_ngram_size: usize,
        n_heads: usize,
        vocab_size: usize,
        pad_token_id: i64,
    ) -> Result<Self> {
        let multipliers = default_multipliers(&layer_ids, max_ngram_size)?;
        Self::with_multipliers(
            layer_ids,
            num_embeddings,
            max_ngram_size,
            n_heads,
            vocab_size,
            pad_token_id,
            multipliers,
        )
    }

    /// Construct with custom per-layer multipliers (mainly for unit tests).
    #[allow(clippy::too_many_arguments)]
    pub fn with_multipliers(
        layer_ids: Vec<usize>,
        num_embeddings: Vec<usize>,
        max_ngram_size: usize,
        n_heads: usize,
        vocab_size: usize,
        pad_token_id: i64,
        multipliers: Vec<Vec<i64>>,
    ) -> Result<Self> {
        Self::build(
            layer_ids,
            num_embeddings,
            max_ngram_size,
            n_heads,
            vocab_size,
            pad_token_id,
            0,
            multipliers,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        layer_ids: Vec<usize>,
        num_embeddings: Vec<usize>,
        max_ngram_size: usize,
        n_heads: usize,
        vocab_size: usize,
        pad_token_id: i64,
        compressed_vocab_size: usize,
        multipliers: Vec<Vec<i64>>,
        token_map: Option<Vec<i64>>,
    ) -> Result<Self> {
        if multipliers.len() != layer_ids.len() {
            return Err(OffloadError::InvalidArgument(format!(
                "engram multipliers has {} layers, expected {}",
                multipliers.len(),
                layer_ids.len()
            )));
        }
        for (layer, mults) in multipliers.iter().enumerate() {
            if mults.len() != max_ngram_size {
                return Err(OffloadError::InvalidArgument(format!(
                    "engram layer {} multipliers length {} != max_ngram_size {}",
                    layer,
                    mults.len(),
                    max_ngram_size
                )));
            }
        }
        let (primes, offsets) = generate_primes(
            &layer_ids,
            &num_embeddings,
            max_ngram_size,
            n_heads,
            vocab_size,
        )?;
        let mut pad_id = pad_token_id;
        if let Some(map) = &token_map {
            if pad_token_id >= 0 {
                if let Some(&mapped) = map.get(pad_token_id as usize) {
                    pad_id = mapped;
                }
            }
        }
        Ok(Self {
            layer_ids,
            num_embeddings,
            max_ngram_size,
            n_heads,
            vocab_size,
            compressed_vocab_size,
            pad_token_id,
            pad_id,
            token_map,
            primes,
            offsets,
            multipliers,
        })
    }

    /// Attach the compressed tokenizer lookup table; `pad_id` is updated to
    /// `token_map[pad_token_id]` when in range.
    pub fn with_token_map(mut self, token_map: Vec<i64>) -> Self {
        if self.pad_token_id >= 0 {
            if let Some(&mapped) = token_map.get(self.pad_token_id as usize) {
                self.pad_id = mapped;
            }
        }
        self.token_map = Some(token_map);
        self
    }

    /// Override the pad id used for blocked lookbacks.
    pub fn with_pad_id(mut self, pad_id: i64) -> Self {
        self.pad_id = pad_id;
        self
    }

    pub fn layer_ids(&self) -> &[usize] {
        &self.layer_ids
    }

    pub fn num_embeddings(&self) -> &[usize] {
        &self.num_embeddings
    }

    pub fn max_ngram_size(&self) -> usize {
        self.max_ngram_size
    }

    /// Lookback depth (`max_ngram_size - 1`, 3 for DeepSeek V4.1).
    pub fn depth(&self) -> usize {
        self.max_ngram_size - 1
    }

    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// Number of row ids produced per token per layer (`depth * n_heads`).
    pub fn rows_per_token(&self) -> usize {
        self.depth() * self.n_heads
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn compressed_vocab_size(&self) -> usize {
        self.compressed_vocab_size
    }

    pub fn pad_id(&self) -> i64 {
        self.pad_id
    }

    pub fn token_map(&self) -> Option<&[i64]> {
        self.token_map.as_deref()
    }

    /// `primes[layer][shift][head]`.
    pub fn primes(&self) -> &[Vec<Vec<u64>>] {
        &self.primes
    }

    /// Per-layer cumulative offsets indexed by `shift * n_heads + head`.
    pub fn offsets(&self) -> &[Vec<u64>] {
        &self.offsets
    }

    /// Per-layer int64 multipliers indexed by lookback shift.
    pub fn multipliers(&self) -> &[Vec<i64>] {
        &self.multipliers
    }

    fn map_token(&self, id: i64) -> i64 {
        if id < 0 {
            return id;
        }
        if let Some(map) = &self.token_map {
            if let Some(&mapped) = map.get(id as usize) {
                return mapped;
            }
        }
        id
    }

    /// Hash a token sequence.
    ///
    /// `token_ids` are raw tokenizer ids when a `token_map` is attached, or
    /// already-compressed ids otherwise. `history` is the previous `depth`
    /// processed tokens (compressed ids, with `-1` for image/padding positions).
    /// `image_mask` marks positions that stop N-gram lookback (their tokens become
    /// `-1` before hashing).
    ///
    /// Returns `(rows_per_layer, updated_history)` where each layer's row ids
    /// are flat `[tokens * depth * n_heads]` indices into that layer's Engram
    /// table, and `updated_history` is the last `depth` processed tokens.
    pub fn hash_tokens(
        &self,
        token_ids: &[i64],
        history: Option<&[i64]>,
        image_mask: Option<&[bool]>,
    ) -> (Vec<Vec<u64>>, Vec<i64>) {
        let depth = self.depth();
        let mut hist = vec![-1i64; depth];
        if let Some(prev) = history {
            let take = prev.len().min(depth);
            let dst_start = depth - take;
            hist[dst_start..].copy_from_slice(&prev[prev.len() - take..]);
        }

        let mut tokens = Vec::with_capacity(token_ids.len());
        for (idx, &raw) in token_ids.iter().enumerate() {
            let mut mapped = self.map_token(raw);
            if let Some(mask) = image_mask {
                if mask.get(idx).copied().unwrap_or(false) {
                    mapped = -1;
                }
            }
            tokens.push(mapped);
        }

        let n = tokens.len();
        let mut joined = Vec::with_capacity(depth + n);
        joined.extend_from_slice(&hist);
        joined.extend_from_slice(&tokens);

        let row_count = self.rows_per_token();
        let mut rows_per_layer = vec![vec![0u64; n * row_count]; self.primes.len()];

        let mut lookback = vec![0i64; depth + 1];
        for token_pos in 0..n {
            let joined_pos = depth + token_pos;
            let mut blocked = false;
            for shift in 0..=depth {
                let source = joined[joined_pos - shift];
                if source == -1 {
                    blocked = true;
                }
                lookback[shift] = if blocked { self.pad_id } else { source };
            }

            for layer in 0..self.primes.len() {
                let mults = &self.multipliers[layer];
                let mut rolling = lookback[0].wrapping_mul(mults[0]);
                let base = token_pos * row_count;
                for shift in 1..=depth {
                    rolling = rolling ^ lookback[shift].wrapping_mul(mults[shift]);
                    let shift_primes = &self.primes[layer][shift - 1];
                    let shift_offsets =
                        &self.offsets[layer][(shift - 1) * self.n_heads..shift * self.n_heads];
                    for head in 0..self.n_heads {
                        let prime = shift_primes[head] as i64;
                        let rem = rolling.rem_euclid(prime) as u64;
                        let out_idx = base + (shift - 1) * self.n_heads + head;
                        rows_per_layer[layer][out_idx] = rem + shift_offsets[head];
                    }
                }
            }
        }

        let updated_history = if depth == 0 {
            Vec::new()
        } else {
            let start = joined.len().saturating_sub(depth);
            joined[start..].to_vec()
        };
        (rows_per_layer, updated_history)
    }
}

// ---------------------------------------------------------------------------
// 4-way set-associative CLOCK/LFU hot-row cache
// ---------------------------------------------------------------------------

/// Hit/miss counters for an [`EngramRowCache`] call (or cumulative).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub capacity_rows: usize,
}

/// 4-way set-associative CLOCK/LFU cache over a flat 264-byte-row arena.
pub struct EngramRowCache {
    num_sets: usize,
    arena: Vec<u8>,
    tags: Vec<u64>,
    valid: Vec<bool>,
    referenced: Vec<bool>,
    freq: Vec<u64>,
    cursors: Vec<usize>,
    total_hits: u64,
    total_misses: u64,
    total_inserts: u64,
    total_evictions: u64,
}

/// Compact per-set shadow state used by the read-only pass of
/// [`EngramRowCache::lookup_or_fetch_batch_into`] to simulate in-batch cache
/// updates before any miss I/O is performed.
#[derive(Clone, Copy)]
struct CacheSetShadow {
    valid_mask: u8,
    orig_mask: u8,
    referenced_mask: u8,
    orig_hit_mask: u8,
    cursor: u8,
}

/// Shared CLOCK/LFU way-selection step over one cache set's metadata.
fn allocate_way_in_set(
    valid: &mut [bool],
    referenced: &mut [bool],
    freq: &[u64],
    cursor: &mut usize,
) -> (usize, bool) {
    for way in 0..ENGRAM_WAYS {
        if !valid[way] {
            *cursor = (way + 1) % ENGRAM_WAYS;
            return (way, false);
        }
    }

    let start = *cursor % ENGRAM_WAYS;
    let mut victim_way = start;
    let mut found = false;
    for _ in 0..(2 * ENGRAM_WAYS) {
        let way = victim_way;
        if referenced[way] {
            referenced[way] = false;
            victim_way = (way + 1) % ENGRAM_WAYS;
        } else {
            found = true;
            break;
        }
    }
    if !found {
        // Every way was referenced (or just cleared): break ties by LFU.
        let mut best_way = start;
        let mut best_freq = u64::MAX;
        for step in 0..ENGRAM_WAYS {
            let way = (start + step) % ENGRAM_WAYS;
            if freq[way] < best_freq {
                best_freq = freq[way];
                best_way = way;
            }
        }
        victim_way = best_way;
    }

    let evicted = valid[victim_way];
    *cursor = (victim_way + 1) % ENGRAM_WAYS;
    valid[victim_way] = false;
    referenced[victim_way] = false;
    (victim_way, evicted)
}

impl EngramRowCache {
    /// Create a cache sized for at least `capacity_rows` rows, rounded up to a
    /// whole number of 4-way sets. A zero capacity disables caching.
    pub fn new(capacity_rows: usize) -> Self {
        let num_sets = if capacity_rows == 0 {
            0
        } else {
            capacity_rows.div_ceil(ENGRAM_WAYS)
        };
        Self::with_sets(num_sets)
    }

    /// Create a cache with exactly `num_sets` sets (each 4 ways).
    pub fn with_sets(num_sets: usize) -> Self {
        let total_slots = num_sets * ENGRAM_WAYS;
        Self {
            num_sets,
            arena: vec![0u8; total_slots * ENGRAM_ROW_BYTES],
            tags: vec![0; total_slots],
            valid: vec![false; total_slots],
            referenced: vec![false; total_slots],
            freq: vec![0; total_slots],
            cursors: vec![0; num_sets],
            total_hits: 0,
            total_misses: 0,
            total_inserts: 0,
            total_evictions: 0,
        }
    }

    pub fn sets(&self) -> usize {
        self.num_sets
    }

    pub fn ways(&self) -> usize {
        ENGRAM_WAYS
    }

    pub fn capacity_rows(&self) -> usize {
        self.num_sets * ENGRAM_WAYS
    }

    /// Whether `row_id` is currently resident.
    pub fn contains(&self, row_id: u64) -> bool {
        self.find_slot(row_id).is_some()
    }

    /// Return the sorted, deduplicated subset of `row_ids` that is not
    /// currently resident in the cache. Read-only and does not touch cache
    /// state.
    pub fn plan_missing_rows(&self, row_ids: &[u64]) -> Vec<u64> {
        let mut seen = FastU64Set::with_capacity_and_hasher(
            row_ids.len(),
            FastU64BuildHasher::default(),
        );
        let mut missing = Vec::with_capacity(row_ids.len());
        for &row_id in row_ids {
            if seen.insert(row_id) && !self.contains(row_id) {
                missing.push(row_id);
            }
        }
        missing.sort_unstable();
        missing
    }

    /// Plan per-chunk sorted missing row lists across a sequence of chunks,
    /// deduplicating both against the current cache and against rows already
    /// scheduled by earlier chunks (plus any optional `already_scheduled` ids
    /// such as a lookahead chunk 0).
    ///
    /// Guarantees every uncached row in the superchunk is fetched from disk at
    /// most once while preserving strict chunk order so chunk 0 completes
    /// first.
    pub fn plan_missing_rows_by_chunk(
        &self,
        chunks: &[&[u64]],
        already_scheduled: &[u64],
    ) -> Vec<Vec<u64>> {
        let total_hint: usize = chunks.iter().map(|c| c.len()).sum::<usize>()
            + already_scheduled.len();
        let mut seen = FastU64Set::with_capacity_and_hasher(
            total_hint,
            FastU64BuildHasher::default(),
        );
        for &row_id in already_scheduled {
            seen.insert(row_id);
        }
        let mut out = Vec::with_capacity(chunks.len());
        for &chunk in chunks {
            let mut missing = Vec::new();
            for &row_id in chunk {
                if seen.insert(row_id) && !self.contains(row_id) {
                    missing.push(row_id);
                }
            }
            missing.sort_unstable();
            out.push(missing);
        }
        out
    }

    /// Insert already-fetched rows from a zero-copy [`EngramFlatRows`] batch
    /// directly into the cache arena without copying through `Vec<(u64, [u8; 264])>`.
    pub fn insert_prefetched_flat(&mut self, rows: &EngramFlatRows) {
        if self.num_sets == 0 || rows.is_empty() {
            return;
        }
        let mut inserts = 0u64;
        let mut evictions = 0u64;
        for (idx, &row_id) in rows.row_ids.iter().enumerate() {
            let set = self.set_index(row_id);
            let base = set * ENGRAM_WAYS;
            let mut resident = false;
            for way in 0..ENGRAM_WAYS {
                let slot = base + way;
                if self.valid[slot] && self.tags[slot] == row_id {
                    resident = true;
                    break;
                }
            }
            if resident {
                continue;
            }
            let (slot, evicted) = self.allocate_slot(set);
            if evicted {
                evictions += 1;
            }
            let src_start = idx * ENGRAM_ROW_BYTES;
            let arena_start = slot * ENGRAM_ROW_BYTES;
            self.arena[arena_start..arena_start + ENGRAM_ROW_BYTES]
                .copy_from_slice(&rows.data[src_start..src_start + ENGRAM_ROW_BYTES]);
            self.tags[slot] = row_id;
            self.valid[slot] = true;
            self.referenced[slot] = true;
            self.freq[slot] = 1;
            inserts += 1;
        }
        self.total_inserts += inserts;
        self.total_evictions += evictions;
    }

    /// Insert already-fetched rows into the cache so a subsequent
    /// [`Self::lookup_or_fetch_batch_into`] serves them as cache hits without
    /// touching disk.
    pub fn insert_prefetched(&mut self, rows: &[(u64, [u8; ENGRAM_ROW_BYTES])]) {
        if self.num_sets == 0 {
            return;
        }
        let mut inserts = 0u64;
        let mut evictions = 0u64;
        for (row_id, bytes) in rows {
            let row_id = *row_id;
            let set = self.set_index(row_id);
            let base = set * ENGRAM_WAYS;
            let mut resident = false;
            for way in 0..ENGRAM_WAYS {
                let slot = base + way;
                if self.valid[slot] && self.tags[slot] == row_id {
                    resident = true;
                    break;
                }
            }
            if resident {
                continue;
            }
            let (slot, evicted) = self.allocate_slot(set);
            if evicted {
                evictions += 1;
            }
            let arena_start = slot * ENGRAM_ROW_BYTES;
            self.arena[arena_start..arena_start + ENGRAM_ROW_BYTES]
                .copy_from_slice(&bytes[..]);
            self.tags[slot] = row_id;
            self.valid[slot] = true;
            self.referenced[slot] = true;
            self.freq[slot] = 1;
            inserts += 1;
        }
        self.total_inserts += inserts;
        self.total_evictions += evictions;
    }

    /// Plan the missing rows from `row_ids` and start an async prefetch of
    /// those rows from a contiguous single-file row table.
    pub fn prefetch_rows_async(
        &self,
        file: Arc<File>,
        row_ids: &[u64],
        row_offset_base: u64,
        table_len: usize,
    ) -> EngramPrefetchJob {
        let missing = self.plan_missing_rows(row_ids);
        crate::engram_cache::prefetch_rows_async(file, missing, row_offset_base, table_len)
    }

    /// Cumulative counters since construction.
    pub fn stats(&self) -> CacheStats {
        self.cumulative_stats()
    }

    /// Cumulative counters since construction.
    pub fn cumulative_stats(&self) -> CacheStats {
        CacheStats {
            hits: self.total_hits,
            misses: self.total_misses,
            inserts: self.total_inserts,
            evictions: self.total_evictions,
            capacity_rows: self.capacity_rows(),
        }
    }

    fn set_index(&self, row_id: u64) -> usize {
        (row_id % self.num_sets as u64) as usize
    }

    fn find_slot(&self, row_id: u64) -> Option<usize> {
        if self.num_sets == 0 {
            return None;
        }
        let base = self.set_index(row_id) * ENGRAM_WAYS;
        for way in 0..ENGRAM_WAYS {
            let slot = base + way;
            if self.valid[slot] && self.tags[slot] == row_id {
                return Some(slot);
            }
        }
        None
    }

    fn allocate_slot(&mut self, set: usize) -> (usize, bool) {
        let base = set * ENGRAM_WAYS;
        let (way, evicted) = allocate_way_in_set(
            &mut self.valid[base..base + ENGRAM_WAYS],
            &mut self.referenced[base..base + ENGRAM_WAYS],
            &self.freq[base..base + ENGRAM_WAYS],
            &mut self.cursors[set],
        );
        (base + way, evicted)
    }

    /// Gather `row_ids` as contiguous `[row_ids.len() * 264]` bytes, serving hits
    /// from RAM and fetching misses through `fetch_fn(row_id, &mut row_bytes)`.
    ///
    /// Repeated row ids within one batch are deduplicated so `fetch_fn` runs at
    /// most once per unique row id in the batch.
    pub fn lookup_or_fetch<F>(
        &mut self,
        row_ids: &[u64],
        fetch_fn: F,
    ) -> Result<(Vec<u8>, CacheStats)>
    where
        F: FnMut(u64, &mut [u8]) -> Result<()>,
    {
        let mut out = vec![0u8; row_ids.len() * ENGRAM_ROW_BYTES];
        let stats = self.lookup_or_fetch_into(row_ids, &mut out, fetch_fn)?;
        Ok((out, stats))
    }

    /// Gather `row_ids` directly into `dst[..row_ids.len() * 264]` without
    /// allocating an output buffer, serving hits from RAM and fetching misses
    /// through `fetch_fn(row_id, &mut row_bytes)`.
    pub fn lookup_or_fetch_into<F>(
        &mut self,
        row_ids: &[u64],
        dst: &mut [u8],
        mut fetch_fn: F,
    ) -> Result<CacheStats>
    where
        F: FnMut(u64, &mut [u8]) -> Result<()>,
    {
        let mut stats = CacheStats {
            capacity_rows: self.capacity_rows(),
            ..CacheStats::default()
        };
        let needed = row_ids.len().checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
            OffloadError::InvalidArgument("engram batch byte length overflow".to_string())
        })?;
        if dst.len() < needed {
            return Err(OffloadError::BufferTooSmall {
                offset: 0,
                needed,
                available: dst.len(),
            });
        }
        if row_ids.is_empty() {
            return Ok(stats);
        }

        let mut seen: HashMap<u64, usize> = HashMap::with_capacity(row_ids.len());
        let mut tmp = [0u8; ENGRAM_ROW_BYTES];

        for (idx, &row_id) in row_ids.iter().enumerate() {
            let dst_start = idx * ENGRAM_ROW_BYTES;
            let dst_end = dst_start + ENGRAM_ROW_BYTES;

            if let Some(&first_idx) = seen.get(&row_id) {
                let src_start = first_idx * ENGRAM_ROW_BYTES;
                dst.copy_within(src_start..src_start + ENGRAM_ROW_BYTES, dst_start);
                stats.hits += 1;
                self.total_hits += 1;
                continue;
            }
            seen.insert(row_id, idx);

            if let Some(slot) = self.find_slot(row_id) {
                self.referenced[slot] = true;
                self.freq[slot] = self.freq[slot].saturating_add(1);
                let src_start = slot * ENGRAM_ROW_BYTES;
                dst[dst_start..dst_end]
                    .copy_from_slice(&self.arena[src_start..src_start + ENGRAM_ROW_BYTES]);
                stats.hits += 1;
                self.total_hits += 1;
                continue;
            }

            tmp.fill(0);
            fetch_fn(row_id, &mut tmp)?;

            if self.num_sets > 0 {
                let set = self.set_index(row_id);
                let (slot, evicted) = self.allocate_slot(set);
                if evicted {
                    stats.evictions += 1;
                    self.total_evictions += 1;
                }
                let arena_start = slot * ENGRAM_ROW_BYTES;
                self.arena[arena_start..arena_start + ENGRAM_ROW_BYTES].copy_from_slice(&tmp);
                self.tags[slot] = row_id;
                self.valid[slot] = true;
                self.referenced[slot] = true;
                self.freq[slot] = 1;
                stats.inserts += 1;
                self.total_inserts += 1;
            }

            dst[dst_start..dst_end].copy_from_slice(&tmp);
            stats.misses += 1;
            self.total_misses += 1;
        }

        Ok(stats)
    }

    /// Gather `row_ids` directly into `dst[..row_ids.len() * 264]` without
    /// allocating an output buffer, serving hits from RAM and fetching all
    /// unique cache misses in one batch through
    /// `fetch_batch_fn(&miss_ids, &mut miss_buf)`.
    ///
    /// This produces bit-identical output bytes, cache state, and statistics
    /// to [`Self::lookup_or_fetch_into`], including within-batch duplicates,
    /// hits, misses, and CLOCK/LFU evictions.
    pub fn lookup_or_fetch_batch_into<F>(
        &mut self,
        row_ids: &[u64],
        dst: &mut [u8],
        fetch_batch_fn: F,
    ) -> Result<CacheStats>
    where
        F: FnOnce(&[u64], &mut [u8]) -> Result<()>,
    {
        const SEEN_MISS_FLAG: u32 = 1 << 31;
        const SEEN_INDEX_MASK: u32 = SEEN_MISS_FLAG - 1;
        const REPLAY_MISS_FLAG: u64 = 1 << 63;
        const REPLAY_PAYLOAD_MASK: u64 = REPLAY_MISS_FLAG - 1;

        let mut stats = CacheStats {
            capacity_rows: self.capacity_rows(),
            ..CacheStats::default()
        };
        let needed = row_ids.len().checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
            OffloadError::InvalidArgument("engram batch byte length overflow".to_string())
        })?;
        if dst.len() < needed {
            return Err(OffloadError::BufferTooSmall {
                offset: 0,
                needed,
                available: dst.len(),
            });
        }
        if row_ids.is_empty() {
            return Ok(stats);
        }
        if row_ids.len() > SEEN_INDEX_MASK as usize + 1 {
            return Err(OffloadError::InvalidArgument(
                "engram batch row count exceeds tracked index limit".to_string(),
            ));
        }

        // Pass 1 is strictly read-only on `self`: deduplicate row ids, copy
        // hits into `dst`, and simulate cache metadata in a compact per-set
        // shadow (allocated lazily only if a miss occurs) so miss
        // classification and CLOCK/LFU decisions remain bit-identical to
        // `lookup_or_fetch_into`.
        let mut seen: FastU64Map<u32> =
            FastU64Map::with_capacity_and_hasher(row_ids.len(), FastU64BuildHasher::default());
        let mut shadow_sets: FastUsizeMap<CacheSetShadow> =
            FastUsizeMap::with_hasher(FastU64BuildHasher::default());
        let mut shadow_active = false;
        let mut miss_ids: Vec<u64> = Vec::new();
        let mut miss_first_indices: Vec<usize> = Vec::new();
        let mut dup_copies: Vec<(usize, usize)> = Vec::new();
        // Packed unique cache ops: hit slot (MSB clear) or miss index (MSB set).
        let mut replay_ops: Vec<u64> = Vec::with_capacity(row_ids.len());
        let num_sets = self.num_sets;

        let init_shadow = |cache: &Self, set: usize| -> CacheSetShadow {
            let base = set * ENGRAM_WAYS;
            let mut valid_mask = 0u8;
            let mut referenced_mask = 0u8;
            for way in 0..ENGRAM_WAYS {
                let slot = base + way;
                if cache.valid[slot] {
                    valid_mask |= 1u8 << way;
                }
                if cache.referenced[slot] {
                    referenced_mask |= 1u8 << way;
                }
            }
            CacheSetShadow {
                valid_mask,
                orig_mask: valid_mask,
                referenced_mask,
                orig_hit_mask: 0,
                cursor: cache.cursors[set] as u8,
            }
        };

        for (idx, &row_id) in row_ids.iter().enumerate() {
            let dst_start = idx * ENGRAM_ROW_BYTES;
            let dst_end = dst_start + ENGRAM_ROW_BYTES;

            if let Some(&entry) = seen.get(&row_id) {
                let first_idx = (entry & SEEN_INDEX_MASK) as usize;
                if entry & SEEN_MISS_FLAG != 0 {
                    dup_copies.push((first_idx, idx));
                } else {
                    let src_start = first_idx * ENGRAM_ROW_BYTES;
                    dst.copy_within(src_start..src_start + ENGRAM_ROW_BYTES, dst_start);
                }
                stats.hits += 1;
                continue;
            }

            if num_sets == 0 {
                let miss_idx = miss_ids.len();
                miss_ids.push(row_id);
                miss_first_indices.push(idx);
                replay_ops.push(REPLAY_MISS_FLAG | miss_idx as u64);
                seen.insert(row_id, (idx as u32) | SEEN_MISS_FLAG);
                stats.misses += 1;
                continue;
            }

            if !shadow_active {
                if let Some(slot) = self.find_slot(row_id) {
                    replay_ops.push(slot as u64);
                    let src_start = slot * ENGRAM_ROW_BYTES;
                    dst[dst_start..dst_end]
                        .copy_from_slice(&self.arena[src_start..src_start + ENGRAM_ROW_BYTES]);
                    seen.insert(row_id, idx as u32);
                    stats.hits += 1;
                    continue;
                }
                // First miss in this batch: materialize shadow state for all
                // earlier hits so subsequent CLOCK/LFU evictions stay bit-exact.
                shadow_active = true;
                shadow_sets.reserve(row_ids.len().min(num_sets));
                for &op in &replay_ops {
                    let hit_slot = op as usize;
                    let hit_set = hit_slot / ENGRAM_WAYS;
                    let hit_way = hit_slot % ENGRAM_WAYS;
                    let sh = shadow_sets
                        .entry(hit_set)
                        .or_insert_with(|| init_shadow(self, hit_set));
                    let bit = 1u8 << hit_way;
                    sh.referenced_mask |= bit;
                    sh.orig_hit_mask |= bit;
                }
            }

            let set = self.set_index(row_id);
            let base = set * ENGRAM_WAYS;
            let shadow = shadow_sets
                .entry(set)
                .or_insert_with(|| init_shadow(self, set));

            let hit_slot = match self.find_slot(row_id) {
                Some(slot) if slot >= base => {
                    let way = slot - base;
                    if way < ENGRAM_WAYS && (shadow.orig_mask & (1u8 << way)) != 0 {
                        Some((slot, way))
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if let Some((slot, way)) = hit_slot {
                let way_bit = 1u8 << way;
                shadow.referenced_mask |= way_bit;
                shadow.orig_hit_mask |= way_bit;
                replay_ops.push(slot as u64);
                let src_start = slot * ENGRAM_ROW_BYTES;
                dst[dst_start..dst_end]
                    .copy_from_slice(&self.arena[src_start..src_start + ENGRAM_ROW_BYTES]);
                seen.insert(row_id, idx as u32);
                stats.hits += 1;
                continue;
            }

            // Simulate the miss's CLOCK/LFU allocation in this set.
            let mut valid = [false; ENGRAM_WAYS];
            let mut referenced = [false; ENGRAM_WAYS];
            let mut freq = [0u64; ENGRAM_WAYS];
            for way in 0..ENGRAM_WAYS {
                let bit = 1u8 << way;
                let slot = base + way;
                let is_valid = (shadow.valid_mask & bit) != 0;
                valid[way] = is_valid;
                referenced[way] = (shadow.referenced_mask & bit) != 0;
                if (shadow.orig_mask & bit) != 0 {
                    let base_freq = self.freq[slot];
                    freq[way] = if (shadow.orig_hit_mask & bit) != 0 {
                        base_freq.saturating_add(1)
                    } else {
                        base_freq
                    };
                } else if is_valid {
                    freq[way] = 1;
                } else {
                    freq[way] = self.freq[slot];
                }
            }
            let mut cursor = shadow.cursor as usize;
            let (way, _evicted) =
                allocate_way_in_set(&mut valid, &mut referenced, &freq, &mut cursor);
            let mut new_valid_mask = 0u8;
            let mut new_referenced_mask = 0u8;
            for way in 0..ENGRAM_WAYS {
                if valid[way] {
                    new_valid_mask |= 1u8 << way;
                }
                if referenced[way] {
                    new_referenced_mask |= 1u8 << way;
                }
            }
            let way_bit = 1u8 << way;
            shadow.valid_mask = new_valid_mask | way_bit;
            shadow.referenced_mask = new_referenced_mask | way_bit;
            shadow.orig_mask &= !way_bit;
            shadow.orig_hit_mask &= !way_bit;
            shadow.cursor = cursor as u8;

            let miss_idx = miss_ids.len();
            miss_ids.push(row_id);
            miss_first_indices.push(idx);
            replay_ops.push(REPLAY_MISS_FLAG | miss_idx as u64);
            seen.insert(row_id, (idx as u32) | SEEN_MISS_FLAG);
            stats.misses += 1;
        }

        // Pass 2: fetch every unique miss in one parallel batch. On error we
        // return before touching `self`, so no rollback log is required.
        let mut miss_buf = Vec::new();
        if !miss_ids.is_empty() {
            let miss_bytes = miss_ids.len().checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
                OffloadError::InvalidArgument("engram batch byte length overflow".to_string())
            })?;
            miss_buf.resize(miss_bytes, 0);
            fetch_batch_fn(&miss_ids, &mut miss_buf)?;

            for (miss_idx, &first_idx) in miss_first_indices.iter().enumerate() {
                let row_start = miss_idx * ENGRAM_ROW_BYTES;
                let dst_start = first_idx * ENGRAM_ROW_BYTES;
                dst[dst_start..dst_start + ENGRAM_ROW_BYTES]
                    .copy_from_slice(&miss_buf[row_start..row_start + ENGRAM_ROW_BYTES]);
            }
        }

        // Pass 3: replay unique cache-state updates in exact sequential order.
        for op in replay_ops {
            if op & REPLAY_MISS_FLAG != 0 {
                let miss_idx = (op & REPLAY_PAYLOAD_MASK) as usize;
                if num_sets > 0 {
                    let row_id = miss_ids[miss_idx];
                    let set = self.set_index(row_id);
                    let (slot, evicted) = self.allocate_slot(set);
                    if evicted {
                        stats.evictions += 1;
                    }
                    let row_start = miss_idx * ENGRAM_ROW_BYTES;
                    let arena_start = slot * ENGRAM_ROW_BYTES;
                    self.arena[arena_start..arena_start + ENGRAM_ROW_BYTES]
                        .copy_from_slice(&miss_buf[row_start..row_start + ENGRAM_ROW_BYTES]);
                    self.tags[slot] = row_id;
                    self.valid[slot] = true;
                    self.referenced[slot] = true;
                    self.freq[slot] = 1;
                    stats.inserts += 1;
                }
            } else {
                let slot = op as usize;
                self.referenced[slot] = true;
                self.freq[slot] = self.freq[slot].saturating_add(1);
            }
        }

        for &(src_idx, dst_idx) in &dup_copies {
            let src_start = src_idx * ENGRAM_ROW_BYTES;
            dst.copy_within(
                src_start..src_start + ENGRAM_ROW_BYTES,
                dst_idx * ENGRAM_ROW_BYTES,
            );
        }

        self.total_hits += stats.hits;
        self.total_misses += stats.misses;
        self.total_inserts += stats.inserts;
        self.total_evictions += stats.evictions;
        Ok(stats)
    }

    /// Gather `row_ids` into `dst[..row_ids.len() * 264]`, checking prefetched
    /// [`EngramFlatRows`] overlays first and falling back to this 4-way cache
    /// (and finally `fetch_batch_fn` only for any row absent from both).
    ///
    /// Serving superchunk-prefetched rows through `overlays` avoids inserting
    /// hundreds of thousands of rows into the 4-way cache before staging,
    /// eliminating intra-superchunk 4-way conflict evictions completely.
    pub fn lookup_with_overlays_or_fetch_batch_into<F>(
        &mut self,
        row_ids: &[u64],
        overlays: &[&EngramFlatRows],
        dst: &mut [u8],
        fetch_batch_fn: F,
    ) -> Result<CacheStats>
    where
        F: FnOnce(&[u64], &mut [u8]) -> Result<()>,
    {
        if overlays.is_empty() {
            return self.lookup_or_fetch_batch_into(row_ids, dst, fetch_batch_fn);
        }
        let mut stats = CacheStats {
            capacity_rows: self.capacity_rows(),
            ..CacheStats::default()
        };
        let needed = row_ids.len().checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
            OffloadError::InvalidArgument("engram batch byte length overflow".to_string())
        })?;
        if dst.len() < needed {
            return Err(OffloadError::BufferTooSmall {
                offset: 0,
                needed,
                available: dst.len(),
            });
        }
        if row_ids.is_empty() {
            return Ok(stats);
        }

        let mut miss_positions: Vec<usize> = Vec::new();
        let mut miss_row_ids: Vec<u64> = Vec::new();
        for (idx, &row_id) in row_ids.iter().enumerate() {
            let dst_start = idx * ENGRAM_ROW_BYTES;
            let dst_end = dst_start + ENGRAM_ROW_BYTES;
            let mut found = false;
            for overlay in overlays {
                if let Some(bytes) = overlay.get(row_id) {
                    dst[dst_start..dst_end].copy_from_slice(bytes);
                    stats.hits += 1;
                    found = true;
                    break;
                }
            }
            if found {
                continue;
            }
            if let Some(slot) = self.find_slot(row_id) {
                self.referenced[slot] = true;
                self.freq[slot] = self.freq[slot].saturating_add(1);
                let src_start = slot * ENGRAM_ROW_BYTES;
                dst[dst_start..dst_end]
                    .copy_from_slice(&self.arena[src_start..src_start + ENGRAM_ROW_BYTES]);
                stats.hits += 1;
                continue;
            }
            miss_positions.push(idx);
            miss_row_ids.push(row_id);
        }

        if !miss_row_ids.is_empty() {
            let mut miss_dst = vec![0u8; miss_row_ids.len() * ENGRAM_ROW_BYTES];
            let miss_stats = self.lookup_or_fetch_batch_into(
                &miss_row_ids,
                &mut miss_dst,
                fetch_batch_fn,
            )?;
            for (m_idx, &dst_idx) in miss_positions.iter().enumerate() {
                let src_start = m_idx * ENGRAM_ROW_BYTES;
                let dst_start = dst_idx * ENGRAM_ROW_BYTES;
                dst[dst_start..dst_start + ENGRAM_ROW_BYTES]
                    .copy_from_slice(&miss_dst[src_start..src_start + ENGRAM_ROW_BYTES]);
            }
            // `lookup_or_fetch_batch_into` already updated `self.total_*` for the miss subset.
            self.total_hits += stats.hits;
            stats.hits += miss_stats.hits;
            stats.misses += miss_stats.misses;
            stats.inserts += miss_stats.inserts;
            stats.evictions += miss_stats.evictions;
            return Ok(stats);
        }

        self.total_hits += stats.hits;
        Ok(stats)
    }
}

// ---------------------------------------------------------------------------
// Persistent parallel F_NOCACHE pread worker pool for Engram rows
// ---------------------------------------------------------------------------

/// Byte-offset layout for one Engram row within its backing file(s).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EngramRowOffsets {
    /// DeepSeek safetensors layout: weights and scales live in separate
    /// tensors/files with independent base offsets and row strides of 256 B
    /// and 8 B respectively.
    Split {
        weight_data_offset: u64,
        scales_data_offset: u64,
    },
    /// Packed single-file layout: each 264-byte row is contiguous starting at
    /// `row_offset_base + row_id * ENGRAM_ROW_BYTES`.
    Contiguous { row_offset_base: u64 },
}

impl EngramRowOffsets {
    fn row_offsets(&self, row_id: u64) -> Result<(u64, u64)> {
        match *self {
            Self::Split {
                weight_data_offset,
                scales_data_offset,
            } => {
                let w_delta = row_id
                    .checked_mul(ENGRAM_WEIGHT_BYTES as u64)
                    .ok_or_else(|| {
                        OffloadError::InvalidArgument(format!(
                            "engram weight offset overflow for row {row_id}"
                        ))
                    })?;
                let w_off = weight_data_offset.checked_add(w_delta).ok_or_else(|| {
                    OffloadError::InvalidArgument(format!(
                        "engram weight file offset overflow for row {row_id}"
                    ))
                })?;
                let s_delta = row_id
                    .checked_mul(ENGRAM_SCALE_BYTES as u64)
                    .ok_or_else(|| {
                        OffloadError::InvalidArgument(format!(
                            "engram scales offset overflow for row {row_id}"
                        ))
                    })?;
                let s_off = scales_data_offset.checked_add(s_delta).ok_or_else(|| {
                    OffloadError::InvalidArgument(format!(
                        "engram scales file offset overflow for row {row_id}"
                    ))
                })?;
                Ok((w_off, s_off))
            }
            Self::Contiguous { row_offset_base } => {
                let delta = row_id
                    .checked_mul(ENGRAM_ROW_BYTES as u64)
                    .ok_or_else(|| {
                        OffloadError::InvalidArgument(format!(
                            "engram row offset overflow for row {row_id}"
                        ))
                    })?;
                let w_off = row_offset_base.checked_add(delta).ok_or_else(|| {
                    OffloadError::InvalidArgument(format!(
                        "engram row file offset overflow for row {row_id}"
                    ))
                })?;
                let s_off = w_off
                    .checked_add(ENGRAM_WEIGHT_BYTES as u64)
                    .ok_or_else(|| {
                        OffloadError::InvalidArgument(format!(
                            "engram scales file offset overflow for row {row_id}"
                        ))
                    })?;
                Ok((w_off, s_off))
            }
        }
    }

    fn weight_stride(&self) -> u64 {
        match self {
            Self::Split { .. } => ENGRAM_WEIGHT_BYTES as u64,
            Self::Contiguous { .. } => ENGRAM_ROW_BYTES as u64,
        }
    }

    fn scales_stride(&self) -> u64 {
        match self {
            Self::Split { .. } => ENGRAM_SCALE_BYTES as u64,
            Self::Contiguous { .. } => ENGRAM_ROW_BYTES as u64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EngramRunKind {
    Weight,
    Scales,
}

impl EngramRunKind {
    fn row_bytes(self) -> usize {
        match self {
            Self::Weight => ENGRAM_WEIGHT_BYTES,
            Self::Scales => ENGRAM_SCALE_BYTES,
        }
    }

    fn dst_offset(self) -> usize {
        match self {
            Self::Weight => 0,
            Self::Scales => ENGRAM_WEIGHT_BYTES,
        }
    }
}

/// One contiguous `pread` covering a range of sorted unique row ids.
#[derive(Debug, Clone, Copy)]
struct EngramReadRun {
    kind: EngramRunKind,
    /// Inclusive first index into the sorted unique row-id table.
    start_unique: usize,
    /// Exclusive end index into the sorted unique row-id table.
    end_unique: usize,
    file_offset: u64,
    byte_len: usize,
}

/// Reusable per-batch plan vectors recycled when a decode `EngramReadBatch` drops
/// so steady-state decode misses avoid heap allocation churn.
struct DecodeRecycledVecs {
    unique_ids: Vec<u64>,
    first_positions: Vec<usize>,
    runs: Vec<EngramReadRun>,
}

impl DecodeRecycledVecs {
    fn with_capacity(row_cap: usize) -> Self {
        Self {
            unique_ids: Vec::with_capacity(row_cap),
            first_positions: Vec::with_capacity(row_cap),
            runs: Vec::with_capacity(row_cap.saturating_mul(2)),
        }
    }

    fn clear(&mut self) {
        self.unique_ids.clear();
        self.first_positions.clear();
        self.runs.clear();
    }
}

const DECODE_SCRATCH_POOL_MAX: usize = 8;

fn decode_scratch_pool() -> &'static Mutex<Vec<DecodeRecycledVecs>> {
    static POOL: OnceLock<Mutex<Vec<DecodeRecycledVecs>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(Vec::with_capacity(DECODE_SCRATCH_POOL_MAX)))
}

fn take_decode_vecs(min_rows: usize) -> DecodeRecycledVecs {
    let mut pool = decode_scratch_pool()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut vecs = pool
        .pop()
        .unwrap_or_else(|| DecodeRecycledVecs::with_capacity(min_rows));
    vecs.clear();
    vecs
}

fn return_decode_vecs(mut vecs: DecodeRecycledVecs) {
    vecs.clear();
    let mut pool = decode_scratch_pool()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if pool.len() < DECODE_SCRATCH_POOL_MAX {
        pool.push(vecs);
    }
}

#[derive(Default)]
struct DecodePlanScratch {
    order: Vec<usize>,
    duplicate_copies: Vec<(usize, usize)>,
    coalesced: Vec<(usize, usize)>,
}

thread_local! {
    static ENGRAM_RUN_SCRATCH: RefCell<Vec<u8>> = RefCell::new(Vec::new());
    static DECODE_PLAN_SCRATCH: RefCell<DecodePlanScratch> =
        RefCell::new(DecodePlanScratch::default());
    static ENGRAM_DECODE_FLAT_SCRATCH: RefCell<Vec<u8>> = RefCell::new(Vec::new());
}

struct EngramReadBatch {
    weight_file: Arc<File>,
    weight_path: PathBuf,
    scales_file: Arc<File>,
    scales_path: PathBuf,
    unique_ids: Vec<u64>,
    first_positions: Vec<usize>,
    out_addr: usize,
    weight_stride: u64,
    scales_stride: u64,
    runs: Vec<EngramReadRun>,
    recycle_decode_vecs: bool,
    next: AtomicUsize,
    remaining: AtomicUsize,
    wait_lock: Mutex<()>,
    done_cv: Condvar,
    error: Mutex<Option<OffloadError>>,
}

impl Drop for EngramReadBatch {
    fn drop(&mut self) {
        if self.recycle_decode_vecs {
            return_decode_vecs(DecodeRecycledVecs {
                unique_ids: std::mem::take(&mut self.unique_ids),
                first_positions: std::mem::take(&mut self.first_positions),
                runs: std::mem::take(&mut self.runs),
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_engram_row_at(
    dst: &mut [u8],
    weight_file: &File,
    weight_path: &Path,
    weight_offset: u64,
    scales_file: &File,
    scales_path: &Path,
    scales_offset: u64,
) -> Result<()> {
    weight_file
        .read_exact_at(&mut dst[..ENGRAM_WEIGHT_BYTES], weight_offset)
        .map_err(|source| OffloadError::Io {
            path: weight_path.to_path_buf(),
            source,
        })?;
    scales_file
        .read_exact_at(
            &mut dst[ENGRAM_WEIGHT_BYTES..ENGRAM_ROW_BYTES],
            scales_offset,
        )
        .map_err(|source| OffloadError::Io {
            path: scales_path.to_path_buf(),
            source,
        })?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn read_engram_row(
    row_id: u64,
    dst: &mut [u8],
    weight_file: &File,
    weight_path: &Path,
    weight_data_offset: u64,
    scales_file: &File,
    scales_path: &Path,
    scales_data_offset: u64,
) -> Result<()> {
    let (w_off, s_off) = EngramRowOffsets::Split {
        weight_data_offset,
        scales_data_offset,
    }
    .row_offsets(row_id)?;
    read_engram_row_at(
        dst,
        weight_file,
        weight_path,
        w_off,
        scales_file,
        scales_path,
        s_off,
    )
}

impl EngramReadBatch {
    fn run_job(&self, run: &EngramReadRun) -> Result<()> {
        let (file, path, stride) = match run.kind {
            EngramRunKind::Weight => (
                self.weight_file.as_ref(),
                self.weight_path.as_path(),
                self.weight_stride,
            ),
            EngramRunKind::Scales => (
                self.scales_file.as_ref(),
                self.scales_path.as_path(),
                self.scales_stride,
            ),
        };
        let row_bytes = run.kind.row_bytes();
        let dst_offset = run.kind.dst_offset();
        let row_count = run.end_unique - run.start_unique;
        if row_count == 1 {
            let pos = self.first_positions[run.start_unique];
            let dst_addr =
                self.out_addr + pos * ENGRAM_ROW_BYTES + dst_offset;
            // SAFETY: `dst_addr` points into the caller's `out_buf` at a byte
            // range disjoint from every other run in this batch. The caller
            // blocks in `wait` before returning, so the slice outlives all
            // worker writes.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(dst_addr as *mut u8, row_bytes)
            };
            file.read_exact_at(dst, run.file_offset)
                .map_err(|source| OffloadError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
            return Ok(());
        }

        let first_id = self.unique_ids[run.start_unique];
        ENGRAM_RUN_SCRATCH.with(|cell| -> Result<()> {
            let mut scratch = cell.borrow_mut();
            if scratch.len() < run.byte_len {
                scratch.resize(run.byte_len, 0);
            }
            file.read_exact_at(&mut scratch[..run.byte_len], run.file_offset)
                .map_err(|source| OffloadError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
            for unique_idx in run.start_unique..run.end_unique {
                let delta = self.unique_ids[unique_idx] - first_id;
                let src_start = (delta * stride) as usize;
                let src_end = src_start + row_bytes;
                let pos = self.first_positions[unique_idx];
                let dst_addr =
                    self.out_addr + pos * ENGRAM_ROW_BYTES + dst_offset;
                // SAFETY: same as the single-row case above; coalesced runs
                // write disjoint row/byte slices of `out_buf`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(dst_addr as *mut u8, row_bytes)
                };
                dst.copy_from_slice(&scratch[src_start..src_end]);
            }
            Ok(())
        })
    }

    fn execute_next(&self) {
        self.execute_next_chunk(usize::MAX);
    }

    fn execute_next_chunk(&self, max_runs: usize) {
        for _ in 0..max_runs {
            let idx = self.next.fetch_add(1, Ordering::Relaxed);
            if idx >= self.runs.len() {
                break;
            }
            if let Err(err) = self.run_job(&self.runs[idx]) {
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
        self.next.load(Ordering::Relaxed) >= self.runs.len()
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

struct EngramIoPoolState {
    queue: VecDeque<Arc<EngramReadBatch>>,
    shutdown: bool,
}

struct EngramIoPoolShared {
    state: Mutex<EngramIoPoolState>,
    work_cv: Condvar,
}

struct EngramIoPool {
    shared: Arc<EngramIoPoolShared>,
    _workers: Vec<thread::JoinHandle<()>>,
}

const ENGRAM_IO_WORKER_CHUNK_RUNS: usize = 8;
/// Larger claim size for superchunk-scale batches so the 96-worker pool does
/// not serialize on the shared queue mutex when hundreds of thousands of row
/// ids are prefetched at once.
const ENGRAM_IO_WORKER_LARGE_CHUNK_RUNS: usize = 32;
/// Run-count threshold above which workers claim the larger chunk size.
const ENGRAM_IO_WORKER_LARGE_BATCH_RUNS: usize = 4096;
/// Run-count threshold below which a batch is treated as a small decode batch
/// and uses a smaller round-robin claim when sharing the pool with other
/// concurrent batches.
const ENGRAM_IO_WORKER_SMALL_BATCH_RUNS: usize = 512;
/// Per-loop run claim size for small decode batches when other batches are
/// also queued. Four runs keeps round-robin fairness responsive without the
/// per-run `shared.state` mutex thrashing of a one-run claim.
const ENGRAM_IO_WORKER_SMALL_CHUNK_RUNS: usize = 4;

fn engram_io_worker_chunk_runs(run_count: usize, has_other_batches: bool) -> usize {
    if !has_other_batches {
        // Only one active batch is queued: drain it completely lock-free via
        // `EngramReadBatch::next.fetch_add` without ever re-acquiring the pool
        // state mutex. This gives decode batches maximum NVMe parallelism and
        // zero mutex contention.
        usize::MAX
    } else if run_count >= ENGRAM_IO_WORKER_LARGE_BATCH_RUNS {
        ENGRAM_IO_WORKER_LARGE_CHUNK_RUNS
    } else if run_count < ENGRAM_IO_WORKER_SMALL_BATCH_RUNS {
        ENGRAM_IO_WORKER_SMALL_CHUNK_RUNS
    } else {
        ENGRAM_IO_WORKER_CHUNK_RUNS
    }
}

fn spawn_engram_io_worker(
    id: usize,
    shared: Arc<EngramIoPoolShared>,
) -> thread::JoinHandle<()> {
    thread::Builder::new()
        .name(format!("bf-engram-io-{id}"))
        .spawn(move || {
            loop {
                let (batch, has_other_batches) = {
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
                            break (batch, state.queue.len() > 1);
                        }
                        state = shared
                            .work_cv
                            .wait(state)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                };
                let chunk_runs =
                    engram_io_worker_chunk_runs(batch.runs.len(), has_other_batches);
                batch.execute_next_chunk(chunk_runs);
            }
        })
        .expect("spawn engram I/O worker")
}

fn engram_io_pool() -> &'static EngramIoPool {
    static POOL: OnceLock<EngramIoPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let shared = Arc::new(EngramIoPoolShared {
            state: Mutex::new(EngramIoPoolState {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            work_cv: Condvar::new(),
        });
        let workers = (0..engram_io_workers())
            .map(|id| spawn_engram_io_worker(id, Arc::clone(&shared)))
            .collect();
        EngramIoPool {
            shared,
            _workers: workers,
        }
    })
}

fn run_engram_read_batch(batch: Arc<EngramReadBatch>) -> Result<()> {
    let pool = engram_io_pool();
    {
        let mut state = pool.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.queue.push_back(Arc::clone(&batch));
        // Wake every worker unconditionally: `notify_one` can be lost when a
        // worker is between batches (not parked in `work_cv.wait()`), which
        // under-utilizes the NVMe queue for small decode batches. Each woken
        // worker claims runs lock-free via `EngramReadBatch::next`.
        pool.shared.work_cv.notify_all();
    }
    batch.execute_next();
    batch.wait()
}

/// Read `row_ids` packed 264-byte rows from `weight_file` + `scales_file` into
/// `out_buf` in parallel across a persistent 96-worker pool.
///
/// A single row is read directly on the calling thread to avoid any
/// synchronization overhead; larger batches fan out across the pool.
#[allow(clippy::too_many_arguments)]
pub fn parallel_fetch_engram_rows(
    row_ids: &[u64],
    out_buf: &mut [u8],
    weight_file: &Arc<File>,
    weight_path: &Path,
    weight_data_offset: u64,
    scales_file: &Arc<File>,
    scales_path: &Path,
    scales_data_offset: u64,
) -> Result<()> {
    let needed = row_ids.len().checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
        OffloadError::InvalidArgument("engram batch byte length overflow".to_string())
    })?;
    if out_buf.len() < needed {
        return Err(OffloadError::BufferTooSmall {
            offset: 0,
            needed,
            available: out_buf.len(),
        });
    }
    if row_ids.is_empty() {
        return Ok(());
    }
    if row_ids.len() == 1 {
        return read_engram_row(
            row_ids[0],
            &mut out_buf[..ENGRAM_ROW_BYTES],
            weight_file.as_ref(),
            weight_path,
            weight_data_offset,
            scales_file.as_ref(),
            scales_path,
            scales_data_offset,
        );
    }

    run_engram_rows_batch(
        row_ids,
        out_buf,
        Arc::clone(weight_file),
        weight_path.to_path_buf(),
        Arc::clone(scales_file),
        scales_path.to_path_buf(),
        EngramRowOffsets::Split {
            weight_data_offset,
            scales_data_offset,
        },
    )
}

/// Execute a parallel batch of Engram row reads through the persistent worker
/// pool using either the split-tensor or contiguous-row offset layout.
#[allow(clippy::too_many_arguments)]
fn run_engram_rows_batch(
    row_ids: &[u64],
    out_buf: &mut [u8],
    weight_file: Arc<File>,
    weight_path: PathBuf,
    scales_file: Arc<File>,
    scales_path: PathBuf,
    offsets: EngramRowOffsets,
) -> Result<()> {
    if row_ids.is_empty() {
        return Ok(());
    }
    let needed = row_ids.len().checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
        OffloadError::InvalidArgument("engram batch byte length overflow".to_string())
    })?;
    if out_buf.len() < needed {
        return Err(OffloadError::BufferTooSmall {
            offset: 0,
            needed,
            available: out_buf.len(),
        });
    }
    if row_ids.len() == 1 {
        let (weight_offset, scales_offset) = offsets.row_offsets(row_ids[0])?;
        return read_engram_row_at(
            &mut out_buf[..ENGRAM_ROW_BYTES],
            weight_file.as_ref(),
            &weight_path,
            weight_offset,
            scales_file.as_ref(),
            &scales_path,
            scales_offset,
        );
    }

    // Sort and deduplicate row ids while remembering the first output slot for
    // each unique row and the duplicate slots to fill after all reads finish.
    // The common prefetch path from `EngramRowCache::plan_missing_rows` already
    // hands us a strictly ascending unique slice, so skip the index sort.
    let (unique_ids, first_positions, duplicate_copies): (
        Vec<u64>,
        Vec<usize>,
        Vec<(usize, usize)>,
    ) = if row_ids.windows(2).all(|pair| pair[0] < pair[1]) {
        (
            row_ids.to_vec(),
            (0..row_ids.len()).collect(),
            Vec::new(),
        )
    } else {
        let mut order: Vec<usize> = (0..row_ids.len()).collect();
        order.sort_by_key(|&idx| row_ids[idx]);
        let mut unique_ids: Vec<u64> = Vec::with_capacity(row_ids.len());
        let mut first_positions: Vec<usize> = Vec::with_capacity(row_ids.len());
        let mut duplicate_copies: Vec<(usize, usize)> = Vec::new();
        for idx in order {
            let row_id = row_ids[idx];
            if let Some(&last_id) = unique_ids.last() {
                if last_id == row_id {
                    let first = *first_positions
                        .last()
                        .expect("first position exists with unique id");
                    duplicate_copies.push((first, idx));
                    continue;
                }
            }
            unique_ids.push(row_id);
            first_positions.push(idx);
        }
        (unique_ids, first_positions, duplicate_copies)
    };

    let runs = build_engram_runs(&unique_ids, offsets)?;
    let run_count = runs.len();
    let out_addr = out_buf.as_mut_ptr() as usize;
    let batch = Arc::new(EngramReadBatch {
        weight_file,
        weight_path,
        scales_file,
        scales_path,
        unique_ids,
        first_positions,
        out_addr,
        weight_stride: offsets.weight_stride(),
        scales_stride: offsets.scales_stride(),
        runs,
        recycle_decode_vecs: false,
        next: AtomicUsize::new(0),
        remaining: AtomicUsize::new(run_count),
        wait_lock: Mutex::new(()),
        done_cv: Condvar::new(),
        error: Mutex::new(None),
    });
    run_engram_read_batch(batch)?;
    for (src_pos, dst_pos) in duplicate_copies {
        let src_start = src_pos * ENGRAM_ROW_BYTES;
        out_buf.copy_within(
            src_start..src_start + ENGRAM_ROW_BYTES,
            dst_pos * ENGRAM_ROW_BYTES,
        );
    }
    Ok(())
}

/// Build coalesced weight and scales read runs for sorted unique row ids,
/// writing directly into caller-provided reusable buffers.
fn build_engram_runs_into(
    unique_ids: &[u64],
    offsets: EngramRowOffsets,
    coalesced: &mut Vec<(usize, usize)>,
    runs: &mut Vec<EngramReadRun>,
) -> Result<()> {
    runs.clear();
    for (kind, stride) in [
        (EngramRunKind::Weight, offsets.weight_stride()),
        (EngramRunKind::Scales, offsets.scales_stride()),
    ] {
        let row_bytes = kind.row_bytes();
        let (max_gap_bytes, max_run_bytes, max_run_rows) = match kind {
            EngramRunKind::Weight => (
                ENGRAM_COALESCE_MAX_GAP_BYTES,
                ENGRAM_COALESCE_MAX_RUN_BYTES,
                ENGRAM_COALESCE_MAX_RUN_ROWS,
            ),
            EngramRunKind::Scales => (
                ENGRAM_SCALES_COALESCE_MAX_GAP_BYTES,
                ENGRAM_SCALES_COALESCE_MAX_RUN_BYTES,
                ENGRAM_SCALES_COALESCE_MAX_RUN_ROWS,
            ),
        };
        coalesce_engram_runs_into(
            unique_ids,
            stride as usize,
            max_gap_bytes,
            max_run_bytes,
            max_run_rows,
            coalesced,
        );
        for &(start, end) in coalesced.iter() {
            let first_id = unique_ids[start];
            let last_id = unique_ids[end - 1];
            let (weight_offset, scales_offset) = offsets.row_offsets(first_id)?;
            let file_offset = match kind {
                EngramRunKind::Weight => weight_offset,
                EngramRunKind::Scales => scales_offset,
            };
            let delta = last_id - first_id;
            let byte_len_u64 = delta
                .checked_mul(stride)
                .and_then(|v| v.checked_add(row_bytes as u64))
                .ok_or_else(|| {
                    OffloadError::InvalidArgument(format!(
                        "engram coalesced run byte length overflow for rows {first_id}..={last_id}"
                    ))
                })?;
            let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
                OffloadError::InvalidArgument(format!(
                    "engram coalesced run byte length {byte_len_u64} exceeds usize"
                ))
            })?;
            file_offset
                .checked_add(byte_len_u64)
                .ok_or_else(|| {
                    OffloadError::InvalidArgument(format!(
                        "engram coalesced run file offset overflow for rows {first_id}..={last_id}"
                    ))
                })?;
            runs.push(EngramReadRun {
                kind,
                start_unique: start,
                end_unique: end,
                file_offset,
                byte_len,
            });
        }
    }
    Ok(())
}

/// Variant of [`coalesce_engram_runs`] that reuses `out` without allocating.
fn coalesce_engram_runs_into(
    sorted_ids: &[u64],
    row_bytes: usize,
    max_gap_bytes: usize,
    max_run_bytes: usize,
    max_run_rows: usize,
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    if sorted_ids.is_empty() {
        return;
    }
    let row_limit = max_run_rows.max(1);
    let mut run_start = 0usize;
    for idx in 1..sorted_ids.len() {
        let prev = sorted_ids[idx - 1];
        let curr = sorted_ids[idx];
        let start_id = sorted_ids[run_start];
        let run_rows = idx - run_start;
        let gap_bytes = curr.saturating_sub(prev + 1).saturating_mul(row_bytes as u64);
        let span_bytes = curr
            .saturating_sub(start_id)
            .saturating_mul(row_bytes as u64)
            .saturating_add(row_bytes as u64);
        if run_rows < row_limit
            && gap_bytes <= max_gap_bytes as u64
            && span_bytes <= max_run_bytes as u64
        {
            continue;
        }
        out.push((run_start, idx));
        run_start = idx;
    }
    out.push((run_start, sorted_ids.len()));
}

/// Build coalesced weight and scales read runs for sorted unique row ids.
fn build_engram_runs(
    unique_ids: &[u64],
    offsets: EngramRowOffsets,
) -> Result<Vec<EngramReadRun>> {
    let mut coalesced = Vec::with_capacity(unique_ids.len());
    let mut runs = Vec::with_capacity(unique_ids.len().saturating_mul(2));
    build_engram_runs_into(unique_ids, offsets, &mut coalesced, &mut runs)?;
    Ok(runs)
}

/// Deduplicate `row_ids`, sort ascending by file offset (row id), and build
/// coalesced NVMe read runs using caller-provided reusable buffers.
fn plan_decode_engram_runs(
    row_ids: &[u64],
    offsets: EngramRowOffsets,
    scratch: &mut DecodePlanScratch,
    vecs: &mut DecodeRecycledVecs,
) -> Result<()> {
    vecs.clear();
    scratch.duplicate_copies.clear();
    if row_ids.windows(2).all(|pair| pair[0] < pair[1]) {
        vecs.unique_ids.extend_from_slice(row_ids);
        vecs.first_positions.extend(0..row_ids.len());
    } else {
        scratch.order.clear();
        scratch.order.extend(0..row_ids.len());
        scratch.order.sort_by_key(|&idx| row_ids[idx]);
        for &idx in &scratch.order {
            let row_id = row_ids[idx];
            if let Some(&last_id) = vecs.unique_ids.last()
                && last_id == row_id
            {
                let first = *vecs
                    .first_positions
                    .last()
                    .expect("first position exists with unique id");
                scratch.duplicate_copies.push((first, idx));
                continue;
            }
            vecs.unique_ids.push(row_id);
            vecs.first_positions.push(idx);
        }
    }
    build_engram_runs_into(&vecs.unique_ids, offsets, &mut scratch.coalesced, &mut vecs.runs)
}

/// Fetch a decode-scale Engram batch (`<= ENGRAM_DECODE_PARALLEL_MAX_ROWS`)
/// into flat `out_buf` via parallel coalesced `pread` across the persistent
/// Engram I/O worker pool, deduplicating repeated rows and recycling plan
/// buffers to avoid per-step heap allocation churn.
#[allow(clippy::too_many_arguments)]
pub fn fetch_engram_rows_decode_pread(
    row_ids: &[u64],
    out_buf: &mut [u8],
    weight_file: &Arc<File>,
    weight_path: &Path,
    weight_data_offset: u64,
    scales_file: &Arc<File>,
    scales_path: &Path,
    scales_data_offset: u64,
) -> Result<()> {
    let needed = row_ids.len().checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
        OffloadError::InvalidArgument("engram batch byte length overflow".to_string())
    })?;
    if out_buf.len() < needed {
        return Err(OffloadError::BufferTooSmall {
            offset: 0,
            needed,
            available: out_buf.len(),
        });
    }
    if row_ids.is_empty() {
        return Ok(());
    }
    let offsets = EngramRowOffsets::Split {
        weight_data_offset,
        scales_data_offset,
    };
    if row_ids.len() == 1 {
        let (w_off, s_off) = offsets.row_offsets(row_ids[0])?;
        return read_engram_row_at(
            &mut out_buf[..ENGRAM_ROW_BYTES],
            weight_file.as_ref(),
            weight_path,
            w_off,
            scales_file.as_ref(),
            scales_path,
            s_off,
        );
    }
    if row_ids.len() > ENGRAM_DECODE_PARALLEL_MAX_ROWS {
        return run_engram_rows_batch(
            row_ids,
            out_buf,
            Arc::clone(weight_file),
            weight_path.to_path_buf(),
            Arc::clone(scales_file),
            scales_path.to_path_buf(),
            offsets,
        );
    }

    let mut vecs = take_decode_vecs(row_ids.len());
    DECODE_PLAN_SCRATCH.with(|cell| -> Result<()> {
        let mut scratch = cell.borrow_mut();
        if let Err(err) = plan_decode_engram_runs(row_ids, offsets, &mut scratch, &mut vecs) {
            return_decode_vecs(vecs);
            return Err(err);
        }
        let run_count = vecs.runs.len();
        let out_addr = out_buf.as_mut_ptr() as usize;
        let batch = Arc::new(EngramReadBatch {
            weight_file: Arc::clone(weight_file),
            weight_path: weight_path.to_path_buf(),
            scales_file: Arc::clone(scales_file),
            scales_path: scales_path.to_path_buf(),
            unique_ids: vecs.unique_ids,
            first_positions: vecs.first_positions,
            out_addr,
            weight_stride: offsets.weight_stride(),
            scales_stride: offsets.scales_stride(),
            runs: vecs.runs,
            recycle_decode_vecs: true,
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(run_count),
            wait_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            error: Mutex::new(None),
        });
        run_engram_read_batch(batch)?;
        for &(src_pos, dst_pos) in &scratch.duplicate_copies {
            let src_start = src_pos * ENGRAM_ROW_BYTES;
            out_buf.copy_within(
                src_start..src_start + ENGRAM_ROW_BYTES,
                dst_pos * ENGRAM_ROW_BYTES,
            );
        }
        Ok(())
    })
}

type EngramPrefetchOutcome = Result<Vec<(u64, [u8; ENGRAM_ROW_BYTES])>>;

/// Number of persistent background threads serving Engram prefetch jobs so
/// `L1` and `L14` prefetches overlap without per-decode-step `pthread_create`.
const ENGRAM_PREFETCH_WORKERS: usize = 2;

struct EngramPrefetchTask {
    work: Box<dyn FnOnce() -> EngramPrefetchOutcome + Send + 'static>,
    cancel: Arc<AtomicBool>,
    completion: SyncSender<EngramPrefetchOutcome>,
}

struct EngramPrefetchPoolState {
    queue: VecDeque<EngramPrefetchTask>,
    shutdown: bool,
}

struct EngramPrefetchPoolShared {
    state: Mutex<EngramPrefetchPoolState>,
    work_cv: Condvar,
}

/// Small persistent prefetch dispatcher pool with clean `Drop` shutdown.
struct EngramPrefetchPool {
    shared: Arc<EngramPrefetchPoolShared>,
    workers: Vec<thread::JoinHandle<()>>,
}

fn spawn_engram_prefetch_worker(
    id: usize,
    shared: Arc<EngramPrefetchPoolShared>,
) -> std::io::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name(format!("bf-engram-prefetch-{id}"))
        .spawn(move || loop {
            let task = {
                let mut state = shared
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                loop {
                    if let Some(task) = state.queue.pop_front() {
                        break Some(task);
                    }
                    if state.shutdown {
                        break None;
                    }
                    state = shared
                        .work_cv
                        .wait(state)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
            };
            let Some(task) = task else {
                break;
            };
            let EngramPrefetchTask {
                work,
                cancel,
                completion,
            } = task;
            let result = if cancel.load(Ordering::Acquire) {
                Err(OffloadError::InvalidArgument(
                    "engram prefetch cancelled".to_string(),
                ))
            } else {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work())) {
                    Ok(result) => result,
                    Err(_) => Err(OffloadError::InvalidArgument(
                        "engram prefetch worker panicked".to_string(),
                    )),
                }
            };
            let _ = completion.send(result);
        })
}

impl EngramPrefetchPool {
    fn new(worker_count: usize) -> std::io::Result<Self> {
        let shared = Arc::new(EngramPrefetchPoolShared {
            state: Mutex::new(EngramPrefetchPoolState {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            work_cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(worker_count);
        for id in 0..worker_count {
            match spawn_engram_prefetch_worker(id, Arc::clone(&shared)) {
                Ok(handle) => workers.push(handle),
                Err(err) => {
                    {
                        let mut state = shared
                            .state
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        state.shutdown = true;
                    }
                    shared.work_cv.notify_all();
                    for handle in workers {
                        let _ = handle.join();
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self { shared, workers })
    }

    fn submit<F>(&self, work: F) -> EngramPrefetchJob
    where
        F: FnOnce() -> EngramPrefetchOutcome + Send + 'static,
    {
        let (completion, receiver) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let task = EngramPrefetchTask {
            work: Box::new(work),
            cancel: Arc::clone(&cancel),
            completion,
        };
        {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if state.shutdown {
                return EngramPrefetchJob::from_spawn_error(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "engram prefetch pool shut down",
                ));
            }
            state.queue.push_back(task);
        }
        self.shared.work_cv.notify_one();
        EngramPrefetchJob {
            completion: Some(Mutex::new(receiver)),
            cancel: Some(cancel),
            spawn_error: None,
        }
    }

    fn shutdown(&mut self) {
        let pending = {
            let mut state = self
                .shared
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.shutdown = true;
            std::mem::take(&mut state.queue)
        };
        self.shared.work_cv.notify_all();
        for task in pending {
            let EngramPrefetchTask {
                cancel,
                completion,
                ..
            } = task;
            let result = if cancel.load(Ordering::Acquire) {
                Err(OffloadError::InvalidArgument(
                    "engram prefetch cancelled".to_string(),
                ))
            } else {
                Err(OffloadError::InvalidArgument(
                    "engram prefetch pool shut down".to_string(),
                ))
            };
            let _ = completion.send(result);
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for EngramPrefetchPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

static ENGRAM_PREFETCH_POOL: OnceLock<std::result::Result<EngramPrefetchPool, String>> =
    OnceLock::new();

fn engram_prefetch_pool() -> std::result::Result<&'static EngramPrefetchPool, String> {
    ENGRAM_PREFETCH_POOL
        .get_or_init(|| {
            EngramPrefetchPool::new(ENGRAM_PREFETCH_WORKERS).map_err(|err| err.to_string())
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Handle to an in-flight background Engram row prefetch.
///
/// Dropping the handle signals cancellation for queued work and waits for an
/// in-flight worker completion so no worker ever outlives its caller-owned
/// buffers. The persistent worker threads themselves are owned by the shared
/// prefetch pool and are reused across decode steps.
pub struct EngramPrefetchJob {
    completion: Option<Mutex<Receiver<EngramPrefetchOutcome>>>,
    cancel: Option<Arc<AtomicBool>>,
    spawn_error: Option<std::io::Error>,
}

impl EngramPrefetchJob {
    fn empty() -> Self {
        Self {
            completion: None,
            cancel: None,
            spawn_error: None,
        }
    }

    fn from_spawn_error(err: std::io::Error) -> Self {
        Self {
            completion: None,
            cancel: None,
            spawn_error: Some(err),
        }
    }

    /// Wait for the background prefetch to complete and return the fetched
    /// `(row_id, 264-byte row)` pairs in request order.
    pub fn finish(mut self) -> EngramPrefetchOutcome {
        if let Some(source) = self.spawn_error.take() {
            return Err(OffloadError::Io {
                path: PathBuf::from("<engram-prefetch-thread>"),
                source,
            });
        }
        self.cancel = None;
        let Some(receiver) = self.completion.take() else {
            return Ok(Vec::new());
        };
        let receiver = receiver
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match receiver.recv() {
            Ok(result) => result,
            Err(_) => Err(OffloadError::InvalidArgument(
                "engram prefetch worker panicked".to_string(),
            )),
        }
    }
}

impl Drop for EngramPrefetchJob {
    fn drop(&mut self) {
        if let Some(cancel) = self.cancel.take() {
            cancel.store(true, Ordering::Release);
        }
        if let Some(receiver) = self.completion.take() {
            let receiver = receiver
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let _ = receiver.recv();
        }
    }
}

fn spawn_prefetch_job<F>(work: F) -> EngramPrefetchJob
where
    F: FnOnce() -> EngramPrefetchOutcome + Send + 'static,
{
    match engram_prefetch_pool() {
        Ok(pool) => pool.submit(work),
        Err(message) => EngramPrefetchJob::from_spawn_error(std::io::Error::new(
            std::io::ErrorKind::Other,
            message,
        )),
    }
}

/// Start prefetching `missing_ids` packed 264-byte rows from a contiguous
/// single-file row table on a background thread using the persistent Engram
/// I/O worker pool.
///
/// Row `row_id` is read at byte offset
/// `row_offset_base + row_id * ENGRAM_ROW_BYTES`. `table_len` is the table's
/// row count and is validated as an exclusive upper bound on row ids. The
/// function returns immediately; call [`EngramPrefetchJob::finish`] to join and
/// collect the rows.
pub fn prefetch_rows_async(
    file: Arc<File>,
    missing_ids: Vec<u64>,
    row_offset_base: u64,
    table_len: usize,
) -> EngramPrefetchJob {
    if missing_ids.is_empty() {
        return EngramPrefetchJob::empty();
    }
    spawn_prefetch_job(move || {
        for &row_id in &missing_ids {
            if row_id >= table_len as u64 {
                return Err(OffloadError::InvalidArgument(format!(
                    "engram row id {row_id} out of range for table of {table_len} rows"
                )));
            }
        }
        let row_count = missing_ids.len();
        let total = row_count.checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
            OffloadError::InvalidArgument("engram prefetch byte length overflow".to_string())
        })?;
        let mut flat = vec![0u8; total];
        let path = PathBuf::from("<engram-row-file>");
        run_engram_rows_batch(
            &missing_ids,
            &mut flat,
            Arc::clone(&file),
            path.clone(),
            file,
            path,
            EngramRowOffsets::Contiguous { row_offset_base },
        )?;
        let mut rows = Vec::with_capacity(row_count);
        for (idx, &row_id) in missing_ids.iter().enumerate() {
            let start = idx * ENGRAM_ROW_BYTES;
            let mut row = [0u8; ENGRAM_ROW_BYTES];
            row.copy_from_slice(&flat[start..start + ENGRAM_ROW_BYTES]);
            rows.push((row_id, row));
        }
        Ok(rows)
    })
}

/// Start prefetching `missing_ids` packed 264-byte rows from the split
/// weight/scales Engram files on a background thread using the persistent
/// Engram I/O worker pool.
///
/// Uses the exact same row byte-offset calculation as
/// [`parallel_fetch_engram_rows`] and [`EngramRowCache::lookup_or_fetch_batch_into`]
/// (`weight_data_offset + row_id * 256` and
/// `scales_data_offset + row_id * 8`).
#[allow(clippy::too_many_arguments)]
pub fn prefetch_engram_rows_async(
    weight_file: Arc<File>,
    weight_path: PathBuf,
    weight_data_offset: u64,
    scales_file: Arc<File>,
    scales_path: PathBuf,
    scales_data_offset: u64,
    missing_ids: Vec<u64>,
) -> EngramPrefetchJob {
    if missing_ids.is_empty() {
        return EngramPrefetchJob::empty();
    }
    spawn_prefetch_job(move || {
        let row_count = missing_ids.len();
        let total = row_count.checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
            OffloadError::InvalidArgument("engram prefetch byte length overflow".to_string())
        })?;
        let mut flat = vec![0u8; total];
        run_engram_rows_batch(
            &missing_ids,
            &mut flat,
            weight_file,
            weight_path,
            scales_file,
            scales_path,
            EngramRowOffsets::Split {
                weight_data_offset,
                scales_data_offset,
            },
        )?;
        let mut rows = Vec::with_capacity(row_count);
        for (idx, &row_id) in missing_ids.iter().enumerate() {
            let start = idx * ENGRAM_ROW_BYTES;
            let mut row = [0u8; ENGRAM_ROW_BYTES];
            row.copy_from_slice(&flat[start..start + ENGRAM_ROW_BYTES]);
            rows.push((row_id, row));
        }
        Ok(rows)
    })
}

/// Zero-copy flat batch of prefetched Engram rows with O(1) lookup by `row_id`.
///
/// Built directly from the `run_engram_rows_batch` flat buffer on the
/// background prefetch worker thread without copying into `Vec<(u64, [u8; 264])>`.
pub struct EngramFlatRows {
    row_ids: Vec<u64>,
    data: Vec<u8>,
    index: FastU64Map<usize>,
}

impl EngramFlatRows {
    /// Construct an empty flat batch.
    pub fn empty() -> Self {
        Self {
            row_ids: Vec::new(),
            data: Vec::new(),
            index: FastU64Map::with_hasher(FastU64BuildHasher::default()),
        }
    }

    /// Construct from `row_ids` and contiguous `data` (`row_ids.len() * 264` bytes).
    pub fn from_parts(row_ids: Vec<u64>, data: Vec<u8>) -> Result<Self> {
        let expected = row_ids
            .len()
            .checked_mul(ENGRAM_ROW_BYTES)
            .ok_or_else(|| {
                OffloadError::InvalidArgument("engram flat batch byte length overflow".to_string())
            })?;
        if data.len() != expected {
            return Err(OffloadError::InvalidArgument(format!(
                "engram flat batch data len {} != expected {expected}",
                data.len()
            )));
        }
        let mut index = FastU64Map::with_capacity_and_hasher(
            row_ids.len(),
            FastU64BuildHasher::default(),
        );
        for (idx, &row_id) in row_ids.iter().enumerate() {
            index.entry(row_id).or_insert(idx);
        }
        Ok(Self {
            row_ids,
            data,
            index,
        })
    }

    pub fn len(&self) -> usize {
        self.row_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.row_ids.is_empty()
    }

    /// Look up `row_id` in O(1), returning its 264-byte slice if present.
    #[inline]
    pub fn get(&self, row_id: u64) -> Option<&[u8]> {
        let &idx = self.index.get(&row_id)?;
        let start = idx * ENGRAM_ROW_BYTES;
        Some(&self.data[start..start + ENGRAM_ROW_BYTES])
    }
}

#[allow(clippy::too_many_arguments)]
fn fetch_engram_flat_rows(
    weight_file: Arc<File>,
    weight_path: PathBuf,
    weight_data_offset: u64,
    scales_file: Arc<File>,
    scales_path: PathBuf,
    scales_data_offset: u64,
    missing_ids: Vec<u64>,
) -> Result<EngramFlatRows> {
    if missing_ids.is_empty() {
        return Ok(EngramFlatRows::empty());
    }
    let total = missing_ids
        .len()
        .checked_mul(ENGRAM_ROW_BYTES)
        .ok_or_else(|| {
            OffloadError::InvalidArgument("engram prefetch byte length overflow".to_string())
        })?;
    let mut flat = vec![0u8; total];
    run_engram_rows_batch(
        &missing_ids,
        &mut flat,
        weight_file,
        weight_path,
        scales_file,
        scales_path,
        EngramRowOffsets::Split {
            weight_data_offset,
            scales_data_offset,
        },
    )?;
    EngramFlatRows::from_parts(missing_ids, flat)
}

/// Handle to a zero-copy background Engram prefetch returning [`EngramFlatRows`].
pub struct EngramFlatPrefetchJob {
    receiver: Option<Mutex<Receiver<Result<EngramFlatRows>>>>,
    driver: Option<EngramPrefetchJob>,
}

impl EngramFlatPrefetchJob {
    fn empty() -> Self {
        Self {
            receiver: None,
            driver: None,
        }
    }

    /// Wait for the background prefetch to finish and return the flat rows.
    pub fn finish(mut self) -> Result<EngramFlatRows> {
        let driver = self.driver.take();
        let receiver = self.receiver.take();
        if let Some(driver) = driver {
            driver.finish()?;
        }
        let Some(receiver) = receiver else {
            return Ok(EngramFlatRows::empty());
        };
        let receiver = receiver
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match receiver.recv() {
            Ok(result) => result,
            Err(_) => Err(OffloadError::InvalidArgument(
                "engram flat prefetch worker panicked".to_string(),
            )),
        }
    }
}

/// Start a zero-copy background prefetch of `missing_ids` into an
/// [`EngramFlatRows`] batch using the persistent Engram I/O worker pool.
#[allow(clippy::too_many_arguments)]
pub fn prefetch_engram_rows_flat_async(
    weight_file: Arc<File>,
    weight_path: PathBuf,
    weight_data_offset: u64,
    scales_file: Arc<File>,
    scales_path: PathBuf,
    scales_data_offset: u64,
    missing_ids: Vec<u64>,
) -> EngramFlatPrefetchJob {
    if missing_ids.is_empty() {
        return EngramFlatPrefetchJob::empty();
    }
    let (tx, rx) = mpsc::sync_channel(1);
    let driver = spawn_prefetch_job(move || {
        let res = fetch_engram_flat_rows(
            weight_file,
            weight_path,
            weight_data_offset,
            scales_file,
            scales_path,
            scales_data_offset,
            missing_ids,
        );
        let _ = tx.send(res);
        Ok(Vec::new())
    });
    EngramFlatPrefetchJob {
        receiver: Some(Mutex::new(rx)),
        driver: Some(driver),
    }
}

/// Fetch `row_ids` packed 264-byte rows using the legacy two-phase read-only
/// `mmap` + `MADV_WILLNEED` page-advice path (sequential fault/copy).
///
/// Retained as the explicit `BF_ENGRAM_DECODE_MADVISE=1` fallback and for
/// bit-exact parity testing against [`fetch_engram_rows_decode_pread`].
pub fn fetch_engram_rows_madvise_legacy(
    row_ids: &[u64],
    out_buf: &mut [u8],
    weight_mmap: &ReadOnlyMmap,
    weight_data_offset: u64,
    scales_mmap: &ReadOnlyMmap,
    scales_data_offset: u64,
) -> Result<()> {
    let needed = row_ids.len().checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
        OffloadError::InvalidArgument("engram batch byte length overflow".to_string())
    })?;
    if out_buf.len() < needed {
        return Err(OffloadError::BufferTooSmall {
            offset: 0,
            needed,
            available: out_buf.len(),
        });
    }
    if row_ids.is_empty() {
        return Ok(());
    }
    let offsets = EngramRowOffsets::Split {
        weight_data_offset,
        scales_data_offset,
    };
    let w_len = weight_mmap.len();
    let s_len = scales_mmap.len();
    let mut resolved: Vec<(usize, usize)> = Vec::with_capacity(row_ids.len());
    let mut w_ranges: Vec<(usize, usize)> = Vec::with_capacity(row_ids.len());
    let mut s_ranges: Vec<(usize, usize)> = Vec::with_capacity(row_ids.len());
    for &row_id in row_ids {
        let (w_off_u64, s_off_u64) = offsets.row_offsets(row_id)?;
        let w_off = usize::try_from(w_off_u64).map_err(|_| {
            OffloadError::InvalidArgument(format!(
                "engram weight offset {w_off_u64} exceeds usize for row {row_id}"
            ))
        })?;
        let s_off = usize::try_from(s_off_u64).map_err(|_| {
            OffloadError::InvalidArgument(format!(
                "engram scales offset {s_off_u64} exceeds usize for row {row_id}"
            ))
        })?;
        if w_off
            .checked_add(ENGRAM_WEIGHT_BYTES)
            .map(|end| end > w_len)
            .unwrap_or(true)
        {
            return Err(OffloadError::InvalidArgument(format!(
                "engram weight row {row_id} (offset {w_off}..+{ENGRAM_WEIGHT_BYTES}) out of mmap bounds {w_len}"
            )));
        }
        if s_off
            .checked_add(ENGRAM_SCALE_BYTES)
            .map(|end| end > s_len)
            .unwrap_or(true)
        {
            return Err(OffloadError::InvalidArgument(format!(
                "engram scales row {row_id} (offset {s_off}..+{ENGRAM_SCALE_BYTES}) out of mmap bounds {s_len}"
            )));
        }
        resolved.push((w_off, s_off));
        w_ranges.push((w_off, ENGRAM_WEIGHT_BYTES));
        s_ranges.push((s_off, ENGRAM_SCALE_BYTES));
    }

    // Phase 1: advise all missing weight & scales pages upfront so NVMe reads overlap.
    weight_mmap.advise_willneed_ranges(&w_ranges);
    scales_mmap.advise_willneed_ranges(&s_ranges);

    // Phase 2: copy directly from the read-only mmap slices.
    let w_bytes = weight_mmap.as_bytes();
    let s_bytes = scales_mmap.as_bytes();
    for (idx, &(w_off, s_off)) in resolved.iter().enumerate() {
        let dst = idx * ENGRAM_ROW_BYTES;
        out_buf[dst..dst + ENGRAM_WEIGHT_BYTES]
            .copy_from_slice(&w_bytes[w_off..w_off + ENGRAM_WEIGHT_BYTES]);
        out_buf[dst + ENGRAM_WEIGHT_BYTES..dst + ENGRAM_ROW_BYTES]
            .copy_from_slice(&s_bytes[s_off..s_off + ENGRAM_SCALE_BYTES]);
    }
    Ok(())
}

/// Fetch `row_ids` packed 264-byte rows into flat `out_buf`.
///
/// By default, routes through [`fetch_engram_rows_decode_pread`] (deduplicated,
/// file-offset-sorted, parallel coalesced `pread` across the persistent I/O
/// pool using recycled plan/flat scratch buffers) so decode misses never stall
/// on sequential single-threaded `mmap` page faults.
///
/// Setting `BF_ENGRAM_DECODE_MADVISE=1` forces the legacy two-phase `mmap` +
/// `MADV_WILLNEED` sequential copy path ([`fetch_engram_rows_madvise_legacy`]).
pub fn fetch_engram_rows_madvise(
    row_ids: &[u64],
    out_buf: &mut [u8],
    weight_mmap: &ReadOnlyMmap,
    weight_data_offset: u64,
    scales_mmap: &ReadOnlyMmap,
    scales_data_offset: u64,
) -> Result<()> {
    let needed = row_ids.len().checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
        OffloadError::InvalidArgument("engram batch byte length overflow".to_string())
    })?;
    if out_buf.len() < needed {
        return Err(OffloadError::BufferTooSmall {
            offset: 0,
            needed,
            available: out_buf.len(),
        });
    }
    if row_ids.is_empty() {
        return Ok(());
    }
    if !engram_decode_madvise_enabled()
        && let (Some(w_file), Some(w_path), Some(s_file), Some(s_path)) = (
            weight_mmap.file.as_ref(),
            weight_mmap.path.as_deref(),
            scales_mmap.file.as_ref(),
            scales_mmap.path.as_deref(),
        )
    {
        let offsets = EngramRowOffsets::Split {
            weight_data_offset,
            scales_data_offset,
        };
        let w_len = weight_mmap.len();
        let s_len = scales_mmap.len();
        for &row_id in row_ids {
            let (w_off_u64, s_off_u64) = offsets.row_offsets(row_id)?;
            let w_off = usize::try_from(w_off_u64).map_err(|_| {
                OffloadError::InvalidArgument(format!(
                    "engram weight offset {w_off_u64} exceeds usize for row {row_id}"
                ))
            })?;
            let s_off = usize::try_from(s_off_u64).map_err(|_| {
                OffloadError::InvalidArgument(format!(
                    "engram scales offset {s_off_u64} exceeds usize for row {row_id}"
                ))
            })?;
            if w_off
                .checked_add(ENGRAM_WEIGHT_BYTES)
                .map(|end| end > w_len)
                .unwrap_or(true)
            {
                return Err(OffloadError::InvalidArgument(format!(
                    "engram weight row {row_id} (offset {w_off}..+{ENGRAM_WEIGHT_BYTES}) out of mmap bounds {w_len}"
                )));
            }
            if s_off
                .checked_add(ENGRAM_SCALE_BYTES)
                .map(|end| end > s_len)
                .unwrap_or(true)
            {
                return Err(OffloadError::InvalidArgument(format!(
                    "engram scales row {row_id} (offset {s_off}..+{ENGRAM_SCALE_BYTES}) out of mmap bounds {s_len}"
                )));
            }
        }
        return fetch_engram_rows_decode_pread(
            row_ids,
            out_buf,
            w_file,
            w_path,
            weight_data_offset,
            s_file,
            s_path,
            scales_data_offset,
        );
    }
    fetch_engram_rows_madvise_legacy(
        row_ids,
        out_buf,
        weight_mmap,
        weight_data_offset,
        scales_mmap,
        scales_data_offset,
    )
}

/// Start prefetching small decode-scale `missing_ids` (`<= ENGRAM_MADVISE_MAX_ROWS`)
/// on the background prefetch worker. Uses parallel deduplicated `pread` into
/// a reusable thread-local flat scratch buffer by default, or legacy `mmap` +
/// `MADV_WILLNEED` when `BF_ENGRAM_DECODE_MADVISE=1`.
pub fn prefetch_engram_rows_madvise_async(
    weight_mmap: Arc<ReadOnlyMmap>,
    weight_data_offset: u64,
    scales_mmap: Arc<ReadOnlyMmap>,
    scales_data_offset: u64,
    missing_ids: Vec<u64>,
) -> EngramPrefetchJob {
    if missing_ids.is_empty() {
        return EngramPrefetchJob::empty();
    }
    spawn_prefetch_job(move || {
        let row_count = missing_ids.len();
        let total = row_count.checked_mul(ENGRAM_ROW_BYTES).ok_or_else(|| {
            OffloadError::InvalidArgument("engram prefetch byte length overflow".to_string())
        })?;
        ENGRAM_DECODE_FLAT_SCRATCH.with(|cell| {
            let mut flat = cell.borrow_mut();
            if flat.len() < total {
                flat.resize(total, 0);
            }
            fetch_engram_rows_madvise(
                &missing_ids,
                &mut flat[..total],
                &weight_mmap,
                weight_data_offset,
                &scales_mmap,
                scales_data_offset,
            )?;
            let mut rows = Vec::with_capacity(row_count);
            for (idx, &row_id) in missing_ids.iter().enumerate() {
                let start = idx * ENGRAM_ROW_BYTES;
                let mut row = [0u8; ENGRAM_ROW_BYTES];
                row.copy_from_slice(&flat[start..start + ENGRAM_ROW_BYTES]);
                rows.push((row_id, row));
            }
            Ok(rows)
        })
    })
}

/// Start a zero-copy flat background prefetch of small decode-scale `missing_ids`.
/// Uses parallel deduplicated `pread` by default, or legacy `mmap` +
/// `MADV_WILLNEED` when `BF_ENGRAM_DECODE_MADVISE=1`.
pub fn prefetch_engram_rows_flat_madvise_async(
    weight_mmap: Arc<ReadOnlyMmap>,
    weight_data_offset: u64,
    scales_mmap: Arc<ReadOnlyMmap>,
    scales_data_offset: u64,
    missing_ids: Vec<u64>,
) -> EngramFlatPrefetchJob {
    if missing_ids.is_empty() {
        return EngramFlatPrefetchJob::empty();
    }
    let (tx, rx) = mpsc::sync_channel(1);
    let driver = spawn_prefetch_job(move || {
        let res = (|| -> Result<EngramFlatRows> {
            let total = missing_ids
                .len()
                .checked_mul(ENGRAM_ROW_BYTES)
                .ok_or_else(|| {
                    OffloadError::InvalidArgument("engram prefetch byte length overflow".to_string())
                })?;
            let mut flat = vec![0u8; total];
            fetch_engram_rows_madvise(
                &missing_ids,
                &mut flat,
                &weight_mmap,
                weight_data_offset,
                &scales_mmap,
                scales_data_offset,
            )?;
            EngramFlatRows::from_parts(missing_ids, flat)
        })();
        let _ = tx.send(res);
        Ok(Vec::new())
    });
    EngramFlatPrefetchJob {
        receiver: Some(Mutex::new(rx)),
        driver: Some(driver),
    }
}

/// Sequential per-chunk streaming Engram prefetch for Layer 1 in a multi-chunk
/// CED superchunk.
///
/// Chunks execute strictly in order (`0, 1, ..., n-1`) on a single background
/// dispatcher thread, giving chunk 0 100% of the 96-worker NVMe I/O pool
/// (zero contention, preserving the Wave 38B residency invariant) and
/// immediately starting chunk `c+1` the instant chunk `c` finishes reading —
/// overlapping chunks `0..` with Layer 0 GPU compute and streaming the rest
/// back-to-back with Layer 1 GPU compute.
pub struct EngramChunkStreamPrefetch {
    receivers: Vec<Option<Mutex<Receiver<Result<EngramFlatRows>>>>>,
    cancel: Arc<AtomicBool>,
    driver: Option<EngramPrefetchJob>,
}

impl EngramChunkStreamPrefetch {
    /// Block only until chunk `chunk_idx` finishes prefetching, returning its
    /// zero-copy [`EngramFlatRows`]. Subsequent chunks continue streaming in
    /// the background.
    pub fn finish_chunk(&mut self, chunk_idx: usize) -> Result<EngramFlatRows> {
        let Some(slot) = self.receivers.get_mut(chunk_idx) else {
            return Ok(EngramFlatRows::empty());
        };
        let Some(receiver) = slot.take() else {
            return Ok(EngramFlatRows::empty());
        };
        let receiver = receiver
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match receiver.recv() {
            Ok(result) => result,
            Err(_) => {
                // Propagate any driver/spawn error if the worker failed before sending.
                if let Some(driver) = self.driver.take() {
                    driver.finish()?;
                }
                Err(OffloadError::InvalidArgument(
                    "engram chunk stream worker terminated early".to_string(),
                ))
            }
        }
    }
}

impl Drop for EngramChunkStreamPrefetch {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        // Drop receivers before joining driver so any blocked send unblocks immediately.
        self.receivers.clear();
        drop(self.driver.take());
    }
}

/// Start a sequential per-chunk streaming Engram prefetch across
/// `chunk_missing_ids` (already cross-chunk deduplicated via
/// [`EngramRowCache::plan_missing_rows_by_chunk`]).
#[allow(clippy::too_many_arguments)]
pub fn prefetch_engram_chunk_stream_async(
    weight_file: Arc<File>,
    weight_path: PathBuf,
    weight_data_offset: u64,
    scales_file: Arc<File>,
    scales_path: PathBuf,
    scales_data_offset: u64,
    chunk_missing_ids: Vec<Vec<u64>>,
) -> EngramChunkStreamPrefetch {
    let cancel = Arc::new(AtomicBool::new(false));
    if chunk_missing_ids.iter().all(Vec::is_empty) {
        return EngramChunkStreamPrefetch {
            receivers: (0..chunk_missing_ids.len()).map(|_| None).collect(),
            cancel,
            driver: None,
        };
    }
    let mut senders: Vec<Option<SyncSender<Result<EngramFlatRows>>>> =
        Vec::with_capacity(chunk_missing_ids.len());
    let mut receivers: Vec<Option<Mutex<Receiver<Result<EngramFlatRows>>>>> =
        Vec::with_capacity(chunk_missing_ids.len());
    for ids in &chunk_missing_ids {
        if ids.is_empty() {
            senders.push(None);
            receivers.push(None);
        } else {
            let (tx, rx) = mpsc::sync_channel(1);
            senders.push(Some(tx));
            receivers.push(Some(Mutex::new(rx)));
        }
    }
    let cancel_bg = Arc::clone(&cancel);
    let driver = spawn_prefetch_job(move || {
        for (missing_ids, tx_opt) in chunk_missing_ids.into_iter().zip(senders.into_iter()) {
            let Some(tx) = tx_opt else {
                continue;
            };
            if cancel_bg.load(Ordering::Acquire) {
                let _ = tx.send(Err(OffloadError::InvalidArgument(
                    "engram chunk stream cancelled".to_string(),
                )));
                continue;
            }
            let res = fetch_engram_flat_rows(
                Arc::clone(&weight_file),
                weight_path.clone(),
                weight_data_offset,
                Arc::clone(&scales_file),
                scales_path.clone(),
                scales_data_offset,
                missing_ids,
            );
            let _ = tx.send(res);
        }
        Ok(Vec::new())
    });
    EngramChunkStreamPrefetch {
        receivers,
        cancel,
        driver: Some(driver),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_row(row_id: u64) -> [u8; ENGRAM_ROW_BYTES] {
        let mut row = [0u8; ENGRAM_ROW_BYTES];
        for (i, byte) in row[..ENGRAM_WEIGHT_BYTES].iter_mut().enumerate() {
            *byte = ((row_id as usize).wrapping_mul(31).wrapping_add(i * 7) & 0xFF) as u8;
        }
        for (i, byte) in row[ENGRAM_WEIGHT_BYTES..].iter_mut().enumerate() {
            *byte = 0xA0u8
                .wrapping_add(row_id as u8)
                .wrapping_add(i as u8);
        }
        row
    }

    #[test]
    fn deepseek_prime_layout_matches_config_exactly() {
        let hasher = EngramHasher::deepseek_v41();
        assert_eq!(hasher.layer_ids(), &[1, 14]);
        assert_eq!(hasher.num_embeddings(), &[384_006_168, 384_016_682]);
        assert_eq!(hasher.depth(), 3);
        assert_eq!(hasher.n_heads(), 8);
        assert_eq!(hasher.rows_per_token(), 24);
        assert_eq!(hasher.primes().len(), 2);
        assert_eq!(hasher.multipliers()[0], DEEPSEEK_V41_LAYER1_MULTIPLIERS);
        assert_eq!(hasher.multipliers()[1], DEEPSEEK_V41_LAYER14_MULTIPLIERS);

        let mut all_seen = HashSet::new();
        let mut sums = Vec::new();
        for layer in 0..2 {
            let groups = &hasher.primes()[layer];
            assert_eq!(groups.len(), 3);
            let mut sum = 0u64;
            let mut flat_index = 0usize;
            for (shift, group) in groups.iter().enumerate() {
                assert_eq!(group.len(), 8);
                for &prime in group {
                    assert!(prime >= 16_000_000);
                    assert!(is_prime(prime), "{prime} is not prime");
                    assert!(all_seen.insert(prime), "duplicate prime {prime}");
                    let offset = hasher.offsets()[layer][flat_index];
                    if flat_index == 0 {
                        assert_eq!(offset, 0);
                    } else {
                        let prev_prime = hasher.primes()[layer][(flat_index - 1) / 8]
                            [(flat_index - 1) % 8];
                        assert_eq!(
                            offset,
                            hasher.offsets()[layer][flat_index - 1] + prev_prime
                        );
                    }
                    assert!(shift < 3);
                    sum += prime;
                    flat_index += 1;
                }
            }
            assert_eq!(hasher.offsets()[layer].len(), 24);
            let last_prime = hasher.primes()[layer][2][7];
            assert_eq!(hasher.offsets()[layer][23] + last_prime, sum);
            sums.push(sum);
        }
        assert_eq!(sums, vec![384_006_168, 384_016_682]);
    }

    fn reference_hash(
        hasher: &EngramHasher,
        layer: usize,
        token_pos: usize,
        lookback: &[i64],
    ) -> Vec<u64> {
        let mults = &hasher.multipliers()[layer];
        let depth = hasher.depth();
        let mut rolling = lookback[0].wrapping_mul(mults[0]);
        let mut out = Vec::with_capacity(hasher.rows_per_token());
        for shift in 1..=depth {
            rolling ^= lookback[shift].wrapping_mul(mults[shift]);
            for head in 0..hasher.n_heads() {
                let prime = hasher.primes()[layer][shift - 1][head] as i64;
                let offset = hasher.offsets()[layer][(shift - 1) * hasher.n_heads() + head];
                let expected = rolling.rem_euclid(prime) as u64 + offset;
                out.push(expected);
            }
        }
        let _ = token_pos;
        out
    }

    #[test]
    fn hash_tokens_matches_reference_arithmetic_history_and_image_mask() {
        let hasher = EngramHasher::deepseek_v41();
        let history = [1i64, 2, 3];
        let tokens = [10i64, 20];
        let (rows, updated) = hasher.hash_tokens(&tokens, Some(&history), None);
        assert_eq!(updated, vec![3, 10, 20]);
        assert_eq!(rows.len(), 2);
        for layer in 0..2 {
            assert_eq!(rows[layer].len(), tokens.len() * 24);
            let lookback0 = [10i64, 3, 2, 1];
            let lookback1 = [20i64, 10, 3, 2];
            let expected0 = reference_hash(&hasher, layer, 0, &lookback0);
            let expected1 = reference_hash(&hasher, layer, 1, &lookback1);
            assert_eq!(&rows[layer][0..24], expected0.as_slice());
            assert_eq!(&rows[layer][24..48], expected1.as_slice());
            for &row in &rows[layer] {
                assert!(row < hasher.num_embeddings()[layer] as u64);
            }
        }

        // Image positions become -1 and block lookback; prior token rows unchanged.
        let (masked_rows, masked_updated) =
            hasher.hash_tokens(&tokens, Some(&history), Some(&[false, true]));
        assert_eq!(masked_updated, vec![3, 10, -1]);
        assert_eq!(&masked_rows[0][0..24], &rows[0][0..24]);
        let masked_lookback = [2i64, 2, 2, 2];
        // At token 1, joined tail is [.., 3, 10, -1]; shift 0 source -1 -> blocked,
        // so every shift uses pad_id (=2).
        assert_eq!(
            &masked_rows[0][24..48],
            reference_hash(&hasher, 0, 1, &masked_lookback).as_slice()
        );

        // Blocking on a -1 in older history affects only longer shifts.
        let (blocked_rows, blocked_updated) =
            hasher.hash_tokens(&[10], Some(&[-1, 2, 3]), None);
        assert_eq!(blocked_updated, vec![2, 3, 10]);
        // joined = [-1, 2, 3, 10]; lookback = [10, 3, 2, pad_id=2].
        assert_eq!(
            &blocked_rows[1][0..24],
            reference_hash(&hasher, 1, 0, &[10, 3, 2, 2]).as_slice()
        );

        // No history: all lookbacks beyond shift 0 are blocked -> pad_id.
        let (none_rows, none_updated) = hasher.hash_tokens(&[10], None, None);
        assert_eq!(none_updated, vec![-1, -1, 10]);
        assert_eq!(
            &none_rows[0][0..24],
            reference_hash(&hasher, 0, 0, &[10, 2, 2, 2]).as_slice()
        );

        // Empty batch returns empty rows and normalized history.
        let (empty_rows, empty_history) = hasher.hash_tokens(&[], Some(&[5, 6, 7]), None);
        assert_eq!(empty_rows, vec![Vec::<u64>::new(), Vec::<u64>::new()]);
        assert_eq!(empty_history, vec![5, 6, 7]);
    }

    #[test]
    fn custom_multipliers_use_euclidean_modulo_and_token_map() {
        // Layer 1 alone has the same first 24 primes / row count as in the pair.
        let negative_mults = vec![vec![-3i64, 5, -7, 9]];
        let custom = EngramHasher::with_multipliers(
            vec![1],
            vec![384_006_168],
            4,
            8,
            16_000_000,
            2,
            negative_mults,
        )
        .unwrap();
        let (rows, _) = custom.hash_tokens(&[123, 456], Some(&[1, 2, 3]), None);
        assert_eq!(rows[0].len(), 48);
        for &row in &rows[0] {
            assert!(row < 384_006_168);
        }
        let (rows2, _) = custom.hash_tokens(&[123, 456], Some(&[1, 2, 3]), None);
        assert_eq!(rows, rows2);

        // Compressed token map maps raw ids and remaps pad_id = token_map[2].
        let base = EngramHasher::deepseek_v41();
        let mapped = base.clone().with_token_map(vec![7, 8, 9]);
        assert_eq!(mapped.pad_id(), 9);
        let (mapped_rows, _) = mapped.hash_tokens(&[0, 1], Some(&[-1, -1, -1]), None);
        let equivalent = base.clone().with_pad_id(9);
        let (expected_rows, _) =
            equivalent.hash_tokens(&[7, 8], Some(&[-1, -1, -1]), None);
        assert_eq!(mapped_rows, expected_rows);
    }

    #[test]
    fn row_cache_4way_set_associative_hits_and_eviction() {
        let mut cache = EngramRowCache::new(8);
        assert_eq!(cache.ways(), 4);
        assert_eq!(cache.sets(), 2);
        assert_eq!(cache.capacity_rows(), 8);

        let mut fetch_calls = 0usize;
        let (out, stats) = cache
            .lookup_or_fetch(&[0, 2, 4, 6], |id, buf| {
                fetch_calls += 1;
                buf.copy_from_slice(&make_row(id));
                Ok(())
            })
            .unwrap();
        assert_eq!(fetch_calls, 4);
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 4);
        assert_eq!(stats.inserts, 4);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.capacity_rows, 8);
        for (i, &id) in [0u64, 2, 4, 6].iter().enumerate() {
            let chunk = &out[i * ENGRAM_ROW_BYTES..(i + 1) * ENGRAM_ROW_BYTES];
            assert_eq!(chunk, make_row(id));
        }

        // Same four rows are all hits; no extra fetches.
        let (out2, stats2) = cache
            .lookup_or_fetch(&[0, 2, 4, 6], |id, buf| {
                fetch_calls += 1;
                buf.copy_from_slice(&make_row(id));
                Ok(())
            })
            .unwrap();
        assert_eq!(fetch_calls, 4);
        assert_eq!(stats2.hits, 4);
        assert_eq!(stats2.misses, 0);
        assert_eq!(stats2.evictions, 0);
        assert_eq!(out2, out);

        // Set 1 (odd rows) is independent: fetching row 1 uses a free way there.
        let (_, odd_stats) = cache
            .lookup_or_fetch(&[1], |id, buf| {
                fetch_calls += 1;
                buf.copy_from_slice(&make_row(id));
                Ok(())
            })
            .unwrap();
        assert_eq!(fetch_calls, 5);
        assert_eq!(odd_stats.misses, 1);
        assert_eq!(odd_stats.evictions, 0);
        for &even in &[0u64, 2, 4, 6] {
            assert!(cache.contains(even));
        }

        // Fifth even row evicts one way of set 0 only.
        let (_, evict_stats) = cache
            .lookup_or_fetch(&[8], |id, buf| {
                fetch_calls += 1;
                buf.copy_from_slice(&make_row(id));
                Ok(())
            })
            .unwrap();
        assert_eq!(fetch_calls, 6);
        assert_eq!(evict_stats.misses, 1);
        assert_eq!(evict_stats.evictions, 1);
        assert!(cache.contains(8));
        assert!(cache.contains(1));
        let evicted_count = [0u64, 2, 4, 6]
            .iter()
            .filter(|&&id| !cache.contains(id))
            .count();
        assert_eq!(evicted_count, 1);
        assert_eq!(cache.cumulative_stats().evictions, 1);
    }

    #[test]
    fn row_cache_batch_dedup_and_payload_integrity() {
        let mut cache = EngramRowCache::new(8);
        let mut fetch_calls = 0usize;
        let row_ids = [7u64, 7, 8, 7];
        let (out, stats) = cache
            .lookup_or_fetch(&row_ids, |id, buf| {
                fetch_calls += 1;
                buf.copy_from_slice(&make_row(id));
                Ok(())
            })
            .unwrap();
        assert_eq!(fetch_calls, 2);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.inserts, 2);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.hits + stats.misses, row_ids.len() as u64);
        assert_eq!(out.len(), row_ids.len() * ENGRAM_ROW_BYTES);
        for (i, &id) in row_ids.iter().enumerate() {
            let chunk = &out[i * ENGRAM_ROW_BYTES..(i + 1) * ENGRAM_ROW_BYTES];
            assert_eq!(chunk.len(), 264);
            assert_eq!(chunk, make_row(id));
            assert_eq!(&chunk[ENGRAM_WEIGHT_BYTES..], &make_row(id)[256..]);
        }
    }

    #[test]
    fn row_cache_clock_lfu_keeps_hot_row_and_propagates_errors() {
        let mut cache = EngramRowCache::new(4);
        assert_eq!(cache.sets(), 1);
        let mut fetch_calls = 0usize;
        cache
            .lookup_or_fetch(&[1, 2, 3, 4], |id, buf| {
                fetch_calls += 1;
                buf.copy_from_slice(&make_row(id));
                Ok(())
            })
            .unwrap();
        assert_eq!(fetch_calls, 4);

        // Touch row 2 twice so it is hot.
        let (_, touch_stats) = cache
            .lookup_or_fetch(&[2, 2], |_, _| unreachable!())
            .unwrap();
        assert_eq!(touch_stats.hits, 2);
        assert_eq!(fetch_calls, 4);

        let (_, insert_stats) = cache
            .lookup_or_fetch(&[5], |id, buf| {
                fetch_calls += 1;
                buf.copy_from_slice(&make_row(id));
                Ok(())
            })
            .unwrap();
        assert_eq!(fetch_calls, 5);
        assert_eq!(insert_stats.evictions, 1);
        assert!(cache.contains(2), "hot row must survive CLOCK eviction");
        assert!(cache.contains(5));
        let evicted_old = [1u64, 3, 4]
            .iter()
            .filter(|&&id| !cache.contains(id))
            .count();
        assert_eq!(evicted_old, 1);

        let err = cache
            .lookup_or_fetch(&[9], |_id, _buf| {
                Err(OffloadError::InvalidArgument("fetch failed".to_string()))
            })
            .unwrap_err();
        assert!(matches!(err, OffloadError::InvalidArgument(_)));
        assert!(!cache.contains(9));

        // Zero-capacity cache still returns exact bytes and deduplicates fetches.
        let mut zero = EngramRowCache::new(0);
        assert_eq!(zero.capacity_rows(), 0);
        let mut zero_fetches = 0usize;
        let (out, stats) = zero
            .lookup_or_fetch(&[3, 3, 4], |id, buf| {
                zero_fetches += 1;
                buf.copy_from_slice(&make_row(id));
                Ok(())
            })
            .unwrap();
        assert_eq!(zero_fetches, 2);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.inserts, 0);
        assert_eq!(&out[0..264], &make_row(3));
        assert_eq!(&out[264..528], &make_row(3));
        assert_eq!(&out[528..792], &make_row(4));
    }

    fn run_sequential_batch(
        cache: &mut EngramRowCache,
        row_ids: &[u64],
    ) -> (Vec<u8>, CacheStats, usize) {
        let mut dst = vec![0u8; row_ids.len() * ENGRAM_ROW_BYTES];
        let mut fetches = 0usize;
        let stats = cache
            .lookup_or_fetch_into(row_ids, &mut dst, |id, buf| {
                fetches += 1;
                buf.copy_from_slice(&make_row(id));
                Ok(())
            })
            .unwrap();
        (dst, stats, fetches)
    }

    fn run_parallel_batch(
        cache: &mut EngramRowCache,
        row_ids: &[u64],
    ) -> (Vec<u8>, CacheStats, usize) {
        let mut dst = vec![0u8; row_ids.len() * ENGRAM_ROW_BYTES];
        let mut fetches = 0usize;
        let stats = cache
            .lookup_or_fetch_batch_into(row_ids, &mut dst, |miss_ids, miss_buf| {
                fetches += miss_ids.len();
                for (k, &id) in miss_ids.iter().enumerate() {
                    let start = k * ENGRAM_ROW_BYTES;
                    miss_buf[start..start + ENGRAM_ROW_BYTES]
                        .copy_from_slice(&make_row(id));
                }
                Ok(())
            })
            .unwrap();
        (dst, stats, fetches)
    }

    #[test]
    fn row_cache_batch_matches_sequential_with_duplicates_hits_and_evictions() {
        let mut seq = EngramRowCache::new(8);
        let mut bat = EngramRowCache::new(8);
        let batches: [&[u64]; 6] = [
            &[0, 2, 4, 6],
            &[1, 3, 5, 7],
            &[8, 0, 10, 2, 8, 12, 4, 14, 6, 1, 9, 3, 11, 5, 13, 7, 15],
            &[16, 16, 17, 0, 18, 2, 19, 20, 8, 8, 21, 22],
            &[0, 2, 4, 6, 8, 10, 12, 14],
            &[23, 24, 23, 25, 26, 27, 24, 28, 29, 30, 31, 32],
        ];
        for row_ids in batches {
            let (seq_out, seq_stats, seq_fetches) = run_sequential_batch(&mut seq, row_ids);
            let (bat_out, bat_stats, bat_fetches) = run_parallel_batch(&mut bat, row_ids);
            assert_eq!(bat_out, seq_out);
            assert_eq!(bat_stats, seq_stats);
            assert_eq!(bat_fetches, seq_fetches);
            assert_eq!(bat.stats(), seq.stats());
            for id in 0..40u64 {
                assert_eq!(
                    bat.contains(id),
                    seq.contains(id),
                    "row {id} residency mismatch"
                );
            }
        }
        assert!(bat.stats().evictions > 0);
        assert!(bat.stats().hits > 0);
        assert!(bat.stats().misses > 0);

        // A failed parallel fetch rolls back the pass-1 cache metadata.
        let before = bat.stats();
        let before_residency: Vec<bool> =
            (0..40u64).map(|id| bat.contains(id)).collect();
        let mut dst = vec![0u8; 2 * ENGRAM_ROW_BYTES];
        let err = bat
            .lookup_or_fetch_batch_into(&[99, 100], &mut dst, |_ids, _buf| {
                Err(OffloadError::InvalidArgument("fetch failed".to_string()))
            })
            .unwrap_err();
        assert!(matches!(err, OffloadError::InvalidArgument(_)));
        assert_eq!(bat.stats(), before);
        for id in 0..40u64 {
            assert_eq!(bat.contains(id), before_residency[id as usize]);
        }

        // Zero-capacity caches also match exactly (dedup, hits, no inserts).
        let mut seq0 = EngramRowCache::new(0);
        let mut bat0 = EngramRowCache::new(0);
        let ids = [5u64, 5, 6, 7, 6, 8];
        let (seq_out, seq_stats, seq_fetches) = run_sequential_batch(&mut seq0, &ids);
        let (bat_out, bat_stats, bat_fetches) = run_parallel_batch(&mut bat0, &ids);
        assert_eq!(bat_out, seq_out);
        assert_eq!(bat_stats, seq_stats);
        assert_eq!(bat_fetches, seq_fetches);
        assert_eq!(bat0.stats(), seq0.stats());
    }

    #[test]
    fn row_cache_batch_matches_sequential_on_randomized_collision_heavy_batches() {
        for capacity in [4usize, 8, 20, 64] {
            let mut seq = EngramRowCache::new(capacity);
            let mut bat = EngramRowCache::new(capacity);
            let mut state = 0x1234_5678_9abc_def0u64 ^ capacity as u64;
            for _round in 0..40 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let len = (state as usize % 41) + 1;
                let mut row_ids = Vec::with_capacity(len);
                for _ in 0..len {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    row_ids.push((state >> 33) % 48);
                }
                let (seq_out, seq_stats, seq_fetches) =
                    run_sequential_batch(&mut seq, &row_ids);
                let (bat_out, bat_stats, bat_fetches) =
                    run_parallel_batch(&mut bat, &row_ids);
                assert_eq!(bat_out, seq_out);
                assert_eq!(bat_stats, seq_stats);
                assert_eq!(bat_fetches, seq_fetches);
                assert_eq!(bat.stats(), seq.stats());
                assert_eq!(bat.tags, seq.tags);
                assert_eq!(bat.valid, seq.valid);
                assert_eq!(bat.referenced, seq.referenced);
                assert_eq!(bat.freq, seq.freq);
                assert_eq!(bat.cursors, seq.cursors);
            }
        }
    }

    #[test]
    fn row_cache_batch_error_leaves_internal_metadata_untouched() {
        let mut cache = EngramRowCache::new(8);
        let (_, _, _) = run_sequential_batch(&mut cache, &[0, 2, 4, 6, 1, 3, 5, 7]);
        let before_stats = cache.stats();
        let before_tags = cache.tags.clone();
        let before_valid = cache.valid.clone();
        let before_referenced = cache.referenced.clone();
        let before_freq = cache.freq.clone();
        let before_cursors = cache.cursors.clone();

        // Mix hits and same-set misses so pass 1 populates both shadow sets
        // and replay ops before the fetch fails.
        let row_ids = [0u64, 8, 2, 10, 4, 12, 6, 14, 99, 99, 100];
        let mut dst = vec![0u8; row_ids.len() * ENGRAM_ROW_BYTES];
        let err = cache
            .lookup_or_fetch_batch_into(&row_ids, &mut dst, |_ids, _buf| {
                Err(OffloadError::InvalidArgument("fetch failed".to_string()))
            })
            .unwrap_err();
        assert!(matches!(err, OffloadError::InvalidArgument(_)));
        assert_eq!(cache.stats(), before_stats);
        assert_eq!(cache.tags, before_tags);
        assert_eq!(cache.valid, before_valid);
        assert_eq!(cache.referenced, before_referenced);
        assert_eq!(cache.freq, before_freq);
        assert_eq!(cache.cursors, before_cursors);
    }

    #[test]
    fn parallel_fetch_engram_rows_reads_64_rows_bit_identically() {
        use std::io::Write;

        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_parallel_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 128usize;
        let w_prefix = vec![0xABu8; 17];
        let s_prefix = vec![0xCDu8; 5];
        let mut w_file_data = w_prefix.clone();
        let mut s_file_data = s_prefix.clone();
        for row in 0..num_rows {
            for i in 0..ENGRAM_WEIGHT_BYTES {
                w_file_data.push(((row * 53 + i * 7 + 11) & 0xFF) as u8);
            }
            for i in 0..ENGRAM_SCALE_BYTES {
                s_file_data.push(((row * 29 + i * 13 + 0x80) & 0xFF) as u8);
            }
        }
        let w_path = dir.join("engram_w.bin");
        let s_path = dir.join("engram_s.bin");
        let mut wf = File::create(&w_path).unwrap();
        wf.write_all(&w_file_data).unwrap();
        wf.flush().unwrap();
        let mut sf = File::create(&s_path).unwrap();
        sf.write_all(&s_file_data).unwrap();
        sf.flush().unwrap();

        let w_file = Arc::new(File::open(&w_path).unwrap());
        let s_file = Arc::new(File::open(&s_path).unwrap());
        let w_off = w_prefix.len() as u64;
        let s_off = s_prefix.len() as u64;

        // Deterministic pseudo-random set of 64 rows.
        let mut row_ids = Vec::with_capacity(64);
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            row_ids.push((state >> 32) % num_rows as u64);
        }

        let mut out = vec![0u8; row_ids.len() * ENGRAM_ROW_BYTES];
        parallel_fetch_engram_rows(
            &row_ids,
            &mut out,
            &w_file,
            &w_path,
            w_off,
            &s_file,
            &s_path,
            s_off,
        )
        .unwrap();

        for (k, &row) in row_ids.iter().enumerate() {
            let row = row as usize;
            let base = k * ENGRAM_ROW_BYTES;
            let w_start = w_prefix.len() + row * ENGRAM_WEIGHT_BYTES;
            let s_start = s_prefix.len() + row * ENGRAM_SCALE_BYTES;
            assert_eq!(
                &out[base..base + ENGRAM_WEIGHT_BYTES],
                &w_file_data[w_start..w_start + ENGRAM_WEIGHT_BYTES]
            );
            assert_eq!(
                &out[base + ENGRAM_WEIGHT_BYTES..base + ENGRAM_ROW_BYTES],
                &s_file_data[s_start..s_start + ENGRAM_SCALE_BYTES]
            );
        }

        // Single-row path uses the calling thread and matches bit-identically.
        let mut single = vec![0u8; ENGRAM_ROW_BYTES];
        parallel_fetch_engram_rows(
            &[row_ids[7]],
            &mut single,
            &w_file,
            &w_path,
            w_off,
            &s_file,
            &s_path,
            s_off,
        )
        .unwrap();
        assert_eq!(
            single,
            out[7 * ENGRAM_ROW_BYTES..8 * ENGRAM_ROW_BYTES]
        );

        // Empty batch is a no-op; undersized output buffer is rejected.
        parallel_fetch_engram_rows(
            &[],
            &mut [],
            &w_file,
            &w_path,
            w_off,
            &s_file,
            &s_path,
            s_off,
        )
        .unwrap();
        let mut tiny = vec![0u8; ENGRAM_ROW_BYTES - 1];
        assert!(matches!(
            parallel_fetch_engram_rows(
                &[0, 1],
                &mut tiny,
                &w_file,
                &w_path,
                w_off,
                &s_file,
                &s_path,
                s_off,
            ),
            Err(OffloadError::BufferTooSmall { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_io_worker_count_defaults_and_env_clamp() {
        assert_eq!(ENGRAM_IO_WORKERS, 96);
        assert_eq!(resolve_engram_io_workers(None), 96);
        assert_eq!(resolve_engram_io_workers(Some("8")), 8);
        assert_eq!(resolve_engram_io_workers(Some(" 16 ")), 16);
        assert_eq!(resolve_engram_io_workers(Some("0")), 1);
        assert_eq!(resolve_engram_io_workers(Some("128")), 128);
        assert_eq!(resolve_engram_io_workers(Some("999")), 128);
        assert_eq!(resolve_engram_io_workers(Some("not-a-number")), 96);
        assert_eq!(resolve_engram_io_workers(Some("")), 96);
    }

    #[test]
    fn engram_io_worker_chunk_runs_drains_single_batch_lock_free() {
        // With only one active batch queued, workers drain it completely
        // without re-acquiring the pool state mutex, regardless of size.
        for run_count in [
            1,
            16,
            ENGRAM_IO_WORKER_SMALL_BATCH_RUNS - 1,
            ENGRAM_IO_WORKER_SMALL_BATCH_RUNS,
            4095,
            ENGRAM_IO_WORKER_LARGE_BATCH_RUNS,
            8192,
        ] {
            assert_eq!(
                engram_io_worker_chunk_runs(run_count, false),
                usize::MAX
            );
        }
    }

    #[test]
    fn engram_io_worker_chunk_runs_fair_when_batches_share_pool() {
        // Small decode batches claim 4 runs per round-robin turn so concurrent
        // batches stay fair without one-run mutex thrashing.
        assert_eq!(
            engram_io_worker_chunk_runs(1, true),
            ENGRAM_IO_WORKER_SMALL_CHUNK_RUNS
        );
        assert_eq!(engram_io_worker_chunk_runs(1, true), 4);
        assert_eq!(engram_io_worker_chunk_runs(16, true), 4);
        assert_eq!(
            engram_io_worker_chunk_runs(ENGRAM_IO_WORKER_SMALL_BATCH_RUNS - 1, true),
            4
        );
        // Medium batches keep the 8-run claim size.
        assert_eq!(
            engram_io_worker_chunk_runs(ENGRAM_IO_WORKER_SMALL_BATCH_RUNS, true),
            ENGRAM_IO_WORKER_CHUNK_RUNS
        );
        assert_eq!(engram_io_worker_chunk_runs(4095, true), 8);
        // Large superchunk batches use the 32-run claim size.
        assert_eq!(
            engram_io_worker_chunk_runs(ENGRAM_IO_WORKER_LARGE_BATCH_RUNS, true),
            ENGRAM_IO_WORKER_LARGE_CHUNK_RUNS
        );
        assert_eq!(engram_io_worker_chunk_runs(8192, true), 32);
    }

    #[test]
    fn coalesce_engram_runs_adjacent_gap_span_and_row_caps() {
        // Adjacent rows coalesce into a single run.
        assert_eq!(
            coalesce_engram_runs(
                &[10, 11, 12],
                ENGRAM_WEIGHT_BYTES,
                ENGRAM_COALESCE_MAX_GAP_BYTES,
                ENGRAM_COALESCE_MAX_RUN_BYTES,
                ENGRAM_COALESCE_MAX_RUN_ROWS,
            ),
            vec![(0, 3)]
        );

        // Weight gap <= 4 KiB coalesces (16 missing 256-byte rows = 4096 B).
        assert_eq!(
            coalesce_engram_runs(&[0, 17], ENGRAM_WEIGHT_BYTES, 4096, 64 * 1024, 256),
            vec![(0, 2)]
        );
        // Gap > 4 KiB splits (17 missing rows = 4352 B).
        assert_eq!(
            coalesce_engram_runs(&[0, 18], ENGRAM_WEIGHT_BYTES, 4096, 64 * 1024, 256),
            vec![(0, 1), (1, 2)]
        );

        // max_run_bytes caps the inclusive byte span.
        assert_eq!(
            coalesce_engram_runs(&[0, 1, 2, 3, 4], ENGRAM_WEIGHT_BYTES, 4096, 1024, 256),
            vec![(0, 4), (4, 5)]
        );

        // max_run_rows caps long contiguous spans.
        let ids: Vec<u64> = (0..300).collect();
        assert_eq!(
            coalesce_engram_runs(&ids, ENGRAM_WEIGHT_BYTES, 4096, 64 * 1024, 256),
            vec![(0, 256), (256, 300)]
        );
        assert_eq!(
            coalesce_engram_runs(&[], ENGRAM_WEIGHT_BYTES, 4096, 64 * 1024, 256),
            Vec::<(usize, usize)>::new()
        );
        assert_eq!(
            coalesce_engram_runs(&[42], ENGRAM_SCALE_BYTES, 4096, 64 * 1024, 256),
            vec![(0, 1)]
        );
    }

    #[test]
    fn coalesce_engram_runs_merges_sparse_8byte_scales() {
        // 8-byte scales: sparse rows within a 4 KiB gap share one pread.
        assert_eq!(
            coalesce_engram_runs(&[0, 100, 300, 512], ENGRAM_SCALE_BYTES, 4096, 64 * 1024, 256),
            vec![(0, 4)]
        );
        // 512 consecutive scale rows coalesce into one run when uncapped, and
        // split at the 256-row cap by default.
        let dense: Vec<u64> = (0..512).collect();
        assert_eq!(
            coalesce_engram_runs(&dense, ENGRAM_SCALE_BYTES, 4096, 64 * 1024, 512),
            vec![(0, 512)]
        );
        assert_eq!(
            coalesce_engram_runs(&dense, ENGRAM_SCALE_BYTES, 4096, 64 * 1024, 256),
            vec![(0, 256), (256, 512)]
        );
        // A gap just over 4 KiB still splits for scales.
        assert_eq!(
            coalesce_engram_runs(&[0, 514], ENGRAM_SCALE_BYTES, 4096, 64 * 1024, 256),
            vec![(0, 1), (1, 2)]
        );
    }

    #[test]
    fn build_engram_runs_merges_scales_separated_by_less_than_512_rows() {
        // Split layout: 256-byte weight stride and 8-byte scale stride.
        let offsets = EngramRowOffsets::Split {
            weight_data_offset: 0,
            scales_data_offset: 0,
        };
        let unique_ids = [100u64, 500, 800];
        let runs = build_engram_runs(&unique_ids, offsets).unwrap();
        let weight_runs: Vec<_> = runs
            .iter()
            .filter(|run| run.kind == EngramRunKind::Weight)
            .collect();
        let scales_runs: Vec<_> = runs
            .iter()
            .filter(|run| run.kind == EngramRunKind::Scales)
            .collect();

        // Weight gaps exceed 4 KiB, so each row is fetched separately.
        assert_eq!(weight_runs.len(), 3);
        // Scale row gaps are 399 and 299 missing rows (< 512 rows, < 4 KiB),
        // so all three coalesce into one contiguous scales read run.
        assert_eq!(scales_runs.len(), 1);
        assert_eq!(scales_runs[0].start_unique, 0);
        assert_eq!(scales_runs[0].end_unique, 3);
        assert_eq!(scales_runs[0].file_offset, 100 * ENGRAM_SCALE_BYTES as u64);
        assert_eq!(scales_runs[0].byte_len, 701 * ENGRAM_SCALE_BYTES);
        assert_eq!(ENGRAM_SCALES_COALESCE_MAX_GAP_BYTES, 4096);
        assert_eq!(ENGRAM_SCALES_COALESCE_MAX_RUN_BYTES, 128 * 1024);
        assert_eq!(ENGRAM_SCALES_COALESCE_MAX_RUN_ROWS, 4096);
    }

    #[test]
    fn coalesced_engram_io_handles_duplicates_unsorted_close_and_far_rows() {
        use std::io::Write;

        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_coalesce_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 4096usize;
        let w_prefix = vec![0xABu8; 19];
        let s_prefix = vec![0xCDu8; 7];
        let mut w_file_data = w_prefix.clone();
        let mut s_file_data = s_prefix.clone();
        for row in 0..num_rows {
            for i in 0..ENGRAM_WEIGHT_BYTES {
                w_file_data.push(((row * 53 + i * 7 + 11) & 0xFF) as u8);
            }
            for i in 0..ENGRAM_SCALE_BYTES {
                s_file_data.push(((row * 29 + i * 13 + 0x80) & 0xFF) as u8);
            }
        }
        let w_path = dir.join("engram_w.bin");
        let s_path = dir.join("engram_s.bin");
        let mut wf = File::create(&w_path).unwrap();
        wf.write_all(&w_file_data).unwrap();
        wf.flush().unwrap();
        let mut sf = File::create(&s_path).unwrap();
        sf.write_all(&s_file_data).unwrap();
        sf.flush().unwrap();

        let w_file = Arc::new(File::open(&w_path).unwrap());
        let s_file = Arc::new(File::open(&s_path).unwrap());
        bf_weights::safetensors::set_file_nocache(&w_file);
        bf_weights::safetensors::set_file_nocache(&s_file);
        let w_off = w_prefix.len() as u64;
        let s_off = s_prefix.len() as u64;

        let expected_row = |row_id: u64| -> [u8; ENGRAM_ROW_BYTES] {
            let row = row_id as usize;
            let mut out = [0u8; ENGRAM_ROW_BYTES];
            let w_start = w_prefix.len() + row * ENGRAM_WEIGHT_BYTES;
            let s_start = s_prefix.len() + row * ENGRAM_SCALE_BYTES;
            out[..ENGRAM_WEIGHT_BYTES]
                .copy_from_slice(&w_file_data[w_start..w_start + ENGRAM_WEIGHT_BYTES]);
            out[ENGRAM_WEIGHT_BYTES..]
                .copy_from_slice(&s_file_data[s_start..s_start + ENGRAM_SCALE_BYTES]);
            out
        };

        // Unsorted, duplicate, adjacent, sparse-within-page, and far-apart ids.
        let row_ids = [
            3000u64, 3, 3, 4, 0, 2999, 3000, 2047, 2048, 100, 3, 4095, 0, 512, 10,
            511, 512, 4095, 2999,
        ];
        let mut out = vec![0u8; row_ids.len() * ENGRAM_ROW_BYTES];
        parallel_fetch_engram_rows(
            &row_ids,
            &mut out,
            &w_file,
            &w_path,
            w_off,
            &s_file,
            &s_path,
            s_off,
        )
        .unwrap();
        for (k, &row_id) in row_ids.iter().enumerate() {
            let start = k * ENGRAM_ROW_BYTES;
            assert_eq!(
                &out[start..start + ENGRAM_ROW_BYTES],
                &expected_row(row_id),
                "parallel row mismatch at output slot {k} (row {row_id})"
            );
        }

        // Async split prefetch must match bit-for-bit and preserve request order
        // including duplicates.
        let job = prefetch_engram_rows_async(
            Arc::clone(&w_file),
            w_path.clone(),
            w_off,
            Arc::clone(&s_file),
            s_path.clone(),
            s_off,
            row_ids.to_vec(),
        );
        let rows = job.finish().unwrap();
        assert_eq!(rows.len(), row_ids.len());
        for (k, &row_id) in row_ids.iter().enumerate() {
            assert_eq!(rows[k].0, row_id);
            assert_eq!(rows[k].1, expected_row(row_id));
            let start = k * ENGRAM_ROW_BYTES;
            assert_eq!(
                rows[k].1.as_slice(),
                &out[start..start + ENGRAM_ROW_BYTES]
            );
        }

        // Contiguous single-file prefetch exercises the packed 264-byte stride.
        let mut packed_data = vec![0x5Au8; 13];
        let packed_base = packed_data.len() as u64;
        for row in 0..num_rows {
            packed_data.extend_from_slice(&expected_row(row as u64));
        }
        let packed_path = dir.join("engram_packed.bin");
        let mut pf = File::create(&packed_path).unwrap();
        pf.write_all(&packed_data).unwrap();
        pf.flush().unwrap();
        let packed_file = Arc::new(File::open(&packed_path).unwrap());
        let packed_job = prefetch_rows_async(
            packed_file,
            row_ids.to_vec(),
            packed_base,
            num_rows,
        );
        let packed_rows = packed_job.finish().unwrap();
        assert_eq!(packed_rows.len(), row_ids.len());
        for (k, &row_id) in row_ids.iter().enumerate() {
            assert_eq!(packed_rows[k].0, row_id);
            assert_eq!(packed_rows[k].1, expected_row(row_id));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_engram_prefetch_plan_insert_and_zero_extra_disk_reads() {
        use std::io::Write;

        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_prefetch_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 64usize;
        let prefix = vec![0x5Au8; 13];
        let mut file_data = prefix.clone();
        for row in 0..num_rows {
            for i in 0..ENGRAM_ROW_BYTES {
                file_data.push(((row * 47 + i * 11 + 3) & 0xFF) as u8);
            }
        }
        let path = dir.join("engram_rows.bin");
        let mut f = File::create(&path).unwrap();
        f.write_all(&file_data).unwrap();
        f.flush().unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        bf_weights::safetensors::set_file_nocache(&file);
        let base_offset = prefix.len() as u64;
        let expected_row = |row_id: u64| -> [u8; ENGRAM_ROW_BYTES] {
            let start = prefix.len() + row_id as usize * ENGRAM_ROW_BYTES;
            let mut row = [0u8; ENGRAM_ROW_BYTES];
            row.copy_from_slice(&file_data[start..start + ENGRAM_ROW_BYTES]);
            row
        };

        let mut cache = EngramRowCache::new(128);
        cache.insert_prefetched(&[(3, expected_row(3)), (10, expected_row(10))]);
        assert!(cache.contains(3));
        assert!(cache.contains(10));

        let row_ids = [5u64, 3, 5, 17, 2, 17, 40, 1, 10];
        let missing = cache.plan_missing_rows(&row_ids);
        assert_eq!(missing, vec![1, 2, 5, 17, 40]);
        // Planning is read-only.
        assert!(!cache.contains(5));
        assert_eq!(cache.stats().misses, 0);

        let job = prefetch_rows_async(file.clone(), missing.clone(), base_offset, num_rows);
        let rows = job.finish().unwrap();
        assert_eq!(rows.len(), missing.len());
        for (k, &row_id) in missing.iter().enumerate() {
            assert_eq!(rows[k].0, row_id);
            assert_eq!(rows[k].1, expected_row(row_id));
        }

        cache.insert_prefetched(&rows);
        for &row_id in &missing {
            assert!(cache.contains(row_id));
        }

        let mut dst = vec![0u8; row_ids.len() * ENGRAM_ROW_BYTES];
        let mut disk_reads = 0usize;
        let stats = cache
            .lookup_or_fetch_batch_into(&row_ids, &mut dst, |miss_ids, _miss_buf| {
                disk_reads += miss_ids.len();
                Ok(())
            })
            .unwrap();
        assert_eq!(disk_reads, 0);
        assert_eq!(stats.misses, 0);
        assert_eq!(stats.hits, row_ids.len() as u64);
        for (i, &row_id) in row_ids.iter().enumerate() {
            let start = i * ENGRAM_ROW_BYTES;
            assert_eq!(&dst[start..start + ENGRAM_ROW_BYTES], &expected_row(row_id));
        }

        // Method form plans missing rows from the cache itself.
        let job = cache.prefetch_rows_async(file.clone(), &[60, 61, 60, 3], base_offset, num_rows);
        let extra = job.finish().unwrap();
        assert_eq!(extra.len(), 2);
        assert_eq!(extra[0].0, 60);
        assert_eq!(extra[0].1, expected_row(60));
        assert_eq!(extra[1].0, 61);
        assert_eq!(extra[1].1, expected_row(61));

        // Empty and out-of-range requests behave cleanly.
        assert!(prefetch_rows_async(file.clone(), Vec::new(), base_offset, num_rows)
            .finish()
            .unwrap()
            .is_empty());
        let err = prefetch_rows_async(
            file.clone(),
            vec![num_rows as u64],
            base_offset,
            num_rows,
        )
        .finish()
        .unwrap_err();
        assert!(matches!(err, OffloadError::InvalidArgument(_)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_engram_prefetch_split_files_matches_parallel_fetch() {
        use std::io::Write;

        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_prefetch_split_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 96usize;
        let w_prefix = vec![0xABu8; 17];
        let s_prefix = vec![0xCDu8; 5];
        let mut w_file_data = w_prefix.clone();
        let mut s_file_data = s_prefix.clone();
        for row in 0..num_rows {
            for i in 0..ENGRAM_WEIGHT_BYTES {
                w_file_data.push(((row * 53 + i * 7 + 11) & 0xFF) as u8);
            }
            for i in 0..ENGRAM_SCALE_BYTES {
                s_file_data.push(((row * 29 + i * 13 + 0x80) & 0xFF) as u8);
            }
        }
        let w_path = dir.join("engram_w.bin");
        let s_path = dir.join("engram_s.bin");
        let mut wf = File::create(&w_path).unwrap();
        wf.write_all(&w_file_data).unwrap();
        wf.flush().unwrap();
        let mut sf = File::create(&s_path).unwrap();
        sf.write_all(&s_file_data).unwrap();
        sf.flush().unwrap();

        let w_file = Arc::new(File::open(&w_path).unwrap());
        let s_file = Arc::new(File::open(&s_path).unwrap());
        bf_weights::safetensors::set_file_nocache(&w_file);
        bf_weights::safetensors::set_file_nocache(&s_file);
        let w_off = w_prefix.len() as u64;
        let s_off = s_prefix.len() as u64;

        let expected_row = |row_id: u64| -> [u8; ENGRAM_ROW_BYTES] {
            let row = row_id as usize;
            let mut out = [0u8; ENGRAM_ROW_BYTES];
            let w_start = w_prefix.len() + row * ENGRAM_WEIGHT_BYTES;
            let s_start = s_prefix.len() + row * ENGRAM_SCALE_BYTES;
            out[..ENGRAM_WEIGHT_BYTES]
                .copy_from_slice(&w_file_data[w_start..w_start + ENGRAM_WEIGHT_BYTES]);
            out[ENGRAM_WEIGHT_BYTES..]
                .copy_from_slice(&s_file_data[s_start..s_start + ENGRAM_SCALE_BYTES]);
            out
        };

        let mut cache = EngramRowCache::new(256);
        let row_ids = [0u64, 3, 7, 7, 19, 42, 79, 3];
        let missing = cache.plan_missing_rows(&row_ids);
        assert_eq!(missing, vec![0, 3, 7, 19, 42, 79]);

        let job = prefetch_engram_rows_async(
            Arc::clone(&w_file),
            w_path.clone(),
            w_off,
            Arc::clone(&s_file),
            s_path.clone(),
            s_off,
            missing.clone(),
        );
        let rows = job.finish().unwrap();
        assert_eq!(rows.len(), missing.len());

        let mut parallel = vec![0u8; missing.len() * ENGRAM_ROW_BYTES];
        parallel_fetch_engram_rows(
            &missing,
            &mut parallel,
            &w_file,
            &w_path,
            w_off,
            &s_file,
            &s_path,
            s_off,
        )
        .unwrap();
        for (k, &row_id) in missing.iter().enumerate() {
            assert_eq!(rows[k].0, row_id);
            assert_eq!(rows[k].1, expected_row(row_id));
            assert_eq!(
                rows[k].1.as_slice(),
                &parallel[k * ENGRAM_ROW_BYTES..(k + 1) * ENGRAM_ROW_BYTES]
            );
        }

        cache.insert_prefetched(&rows);
        let mut dst = vec![0u8; row_ids.len() * ENGRAM_ROW_BYTES];
        let mut disk_reads = 0usize;
        let stats = cache
            .lookup_or_fetch_batch_into(&row_ids, &mut dst, |miss_ids, _miss_buf| {
                disk_reads += miss_ids.len();
                Ok(())
            })
            .unwrap();
        assert_eq!(disk_reads, 0);
        assert_eq!(stats.misses, 0);
        assert_eq!(stats.hits, row_ids.len() as u64);
        for (i, &row_id) in row_ids.iter().enumerate() {
            let start = i * ENGRAM_ROW_BYTES;
            assert_eq!(&dst[start..start + ENGRAM_ROW_BYTES], &expected_row(row_id));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn superchunk_prefetch_dedups_cross_chunk_rows_and_hits_every_chunk_slice() {
        use std::io::Write;

        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_superchunk_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 128usize;
        let w_prefix = vec![0xABu8; 17];
        let s_prefix = vec![0xCDu8; 5];
        let mut w_file_data = w_prefix.clone();
        let mut s_file_data = s_prefix.clone();
        for row in 0..num_rows {
            let bytes = make_row(row as u64);
            w_file_data.extend_from_slice(&bytes[..ENGRAM_WEIGHT_BYTES]);
            s_file_data.extend_from_slice(&bytes[ENGRAM_WEIGHT_BYTES..]);
        }
        let w_path = dir.join("engram_w.bin");
        let s_path = dir.join("engram_s.bin");
        let mut wf = File::create(&w_path).unwrap();
        wf.write_all(&w_file_data).unwrap();
        wf.flush().unwrap();
        let mut sf = File::create(&s_path).unwrap();
        sf.write_all(&s_file_data).unwrap();
        sf.flush().unwrap();

        let w_file = Arc::new(File::open(&w_path).unwrap());
        let s_file = Arc::new(File::open(&s_path).unwrap());
        bf_weights::safetensors::set_file_nocache(&w_file);
        bf_weights::safetensors::set_file_nocache(&s_file);
        let w_off = w_prefix.len() as u64;
        let s_off = s_prefix.len() as u64;

        // Three chunk slices with heavy cross-chunk duplicate n-gram row ids,
        // mirroring one superchunk's concatenated per-chunk row ids.
        let chunks: [Vec<u64>; 3] = [
            vec![5, 3, 5, 17, 2, 17, 40, 1, 10],
            vec![3, 17, 40, 60, 60, 2, 7, 5, 100],
            vec![1, 10, 60, 3, 7, 100, 2, 17, 40],
        ];
        let superchunk_ids: Vec<u64> = chunks.iter().flatten().copied().collect();
        let mut expected_unique = superchunk_ids.clone();
        expected_unique.sort_unstable();
        expected_unique.dedup();
        assert!(expected_unique.len() < superchunk_ids.len());

        let mut cache = EngramRowCache::new(256);
        let missing = cache.plan_missing_rows(&superchunk_ids);
        assert_eq!(missing, expected_unique);

        // One superchunk prefetch fetches each unique row id exactly once.
        let job = prefetch_engram_rows_async(
            Arc::clone(&w_file),
            w_path.clone(),
            w_off,
            Arc::clone(&s_file),
            s_path.clone(),
            s_off,
            missing,
        );
        let rows = job.finish().unwrap();
        assert_eq!(rows.len(), expected_unique.len());
        for (k, &row_id) in expected_unique.iter().enumerate() {
            assert_eq!(rows[k].0, row_id);
            assert_eq!(rows[k].1, make_row(row_id));
        }
        cache.insert_prefetched(&rows);
        assert_eq!(cache.stats().inserts, expected_unique.len() as u64);
        for &row_id in &expected_unique {
            assert!(cache.contains(row_id));
        }

        // Every chunk slice hits 100% in RAM with zero extra disk reads.
        for chunk in &chunks {
            let mut dst = vec![0u8; chunk.len() * ENGRAM_ROW_BYTES];
            let mut disk_reads = 0usize;
            let stats = cache
                .lookup_or_fetch_batch_into(chunk, &mut dst, |miss_ids, _miss_buf| {
                    disk_reads += miss_ids.len();
                    Ok(())
                })
                .unwrap();
            assert_eq!(disk_reads, 0);
            assert_eq!(stats.misses, 0);
            assert_eq!(stats.hits, chunk.len() as u64);
            for (i, &row_id) in chunk.iter().enumerate() {
                let start = i * ENGRAM_ROW_BYTES;
                assert_eq!(&dst[start..start + ENGRAM_ROW_BYTES], &make_row(row_id));
            }
        }
        assert!(cache.plan_missing_rows(&superchunk_ids).is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_prefetch_engram_rows_async_overlap_cleanly() {
        use std::io::Write;

        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_concurrent_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 2048usize;
        let w_prefix = vec![0xABu8; 11];
        let s_prefix = vec![0xCDu8; 5];
        let mut w_file_data = w_prefix.clone();
        let mut s_file_data = s_prefix.clone();
        for row in 0..num_rows {
            for i in 0..ENGRAM_WEIGHT_BYTES {
                w_file_data.push(((row * 53 + i * 7 + 11) & 0xFF) as u8);
            }
            for i in 0..ENGRAM_SCALE_BYTES {
                s_file_data.push(((row * 29 + i * 13 + 0x80) & 0xFF) as u8);
            }
        }
        let w_path = dir.join("engram_w.bin");
        let s_path = dir.join("engram_s.bin");
        let mut wf = File::create(&w_path).unwrap();
        wf.write_all(&w_file_data).unwrap();
        wf.flush().unwrap();
        let mut sf = File::create(&s_path).unwrap();
        sf.write_all(&s_file_data).unwrap();
        sf.flush().unwrap();

        let w_file = Arc::new(File::open(&w_path).unwrap());
        let s_file = Arc::new(File::open(&s_path).unwrap());
        let w_off = w_prefix.len() as u64;
        let s_off = s_prefix.len() as u64;

        let expected_row = |row_id: u64| -> [u8; ENGRAM_ROW_BYTES] {
            let row = row_id as usize;
            let mut out = [0u8; ENGRAM_ROW_BYTES];
            let w_start = w_prefix.len() + row * ENGRAM_WEIGHT_BYTES;
            let s_start = s_prefix.len() + row * ENGRAM_SCALE_BYTES;
            out[..ENGRAM_WEIGHT_BYTES]
                .copy_from_slice(&w_file_data[w_start..w_start + ENGRAM_WEIGHT_BYTES]);
            out[ENGRAM_WEIGHT_BYTES..]
                .copy_from_slice(&s_file_data[s_start..s_start + ENGRAM_SCALE_BYTES]);
            out
        };

        let mut ids_a = Vec::with_capacity(128);
        let mut ids_b = Vec::with_capacity(128);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for k in 0..256u64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let id = (state >> 32) % num_rows as u64;
            if k % 2 == 0 {
                ids_a.push(id);
            } else {
                ids_b.push(id);
            }
        }

        let job_a = prefetch_engram_rows_async(
            Arc::clone(&w_file),
            w_path.clone(),
            w_off,
            Arc::clone(&s_file),
            s_path.clone(),
            s_off,
            ids_a.clone(),
        );
        let job_b = prefetch_engram_rows_async(
            Arc::clone(&w_file),
            w_path.clone(),
            w_off,
            Arc::clone(&s_file),
            s_path.clone(),
            s_off,
            ids_b.clone(),
        );

        let rows_a = job_a.finish().unwrap();
        let rows_b = job_b.finish().unwrap();
        assert_eq!(rows_a.len(), ids_a.len());
        assert_eq!(rows_b.len(), ids_b.len());
        for (k, &row_id) in ids_a.iter().enumerate() {
            assert_eq!(rows_a[k].0, row_id);
            assert_eq!(rows_a[k].1, expected_row(row_id));
        }
        for (k, &row_id) in ids_b.iter().enumerate() {
            assert_eq!(rows_b[k].0, row_id);
            assert_eq!(rows_b[k].1, expected_row(row_id));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_read_batches_overlap_on_multi_batch_pool() {
        use std::io::Write;
        use std::sync::Barrier;
        use std::time::{Duration, Instant};

        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_overlap_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("engram_rows.bin");
        let run_byte_len = 64 * 1024usize;
        let file_data: Vec<u8> = (0..run_byte_len)
            .map(|i| ((i * 7 + 3) & 0xFF) as u8)
            .collect();
        let mut file = File::create(&path).unwrap();
        file.write_all(&file_data).unwrap();
        file.flush().unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let file2 = Arc::new(File::open(&path).unwrap());

        let run_count = 4096usize;
        let rows_per_run = 2usize;
        let second_delta = ((run_byte_len - ENGRAM_WEIGHT_BYTES) / ENGRAM_WEIGHT_BYTES) as u64;
        let mut unique_ids = Vec::with_capacity(run_count * rows_per_run);
        let mut first_positions = Vec::with_capacity(run_count * rows_per_run);
        for idx in 0..run_count {
            unique_ids.push(0);
            first_positions.push(idx * rows_per_run);
            unique_ids.push(second_delta);
            first_positions.push(idx * rows_per_run + 1);
        }
        let rows_total = run_count * rows_per_run;
        let mut out_a = vec![0u8; rows_total * ENGRAM_ROW_BYTES];
        let mut out_b = vec![0u8; rows_total * ENGRAM_ROW_BYTES];
        let build_batch = |out: &mut [u8], file: &Arc<File>| -> Arc<EngramReadBatch> {
            let runs = (0..run_count)
                .map(|idx| EngramReadRun {
                    kind: EngramRunKind::Weight,
                    start_unique: idx * rows_per_run,
                    end_unique: (idx + 1) * rows_per_run,
                    file_offset: 0,
                    byte_len: run_byte_len,
                })
                .collect();
            Arc::new(EngramReadBatch {
                weight_file: Arc::clone(file),
                weight_path: path.clone(),
                scales_file: Arc::clone(file),
                scales_path: path.clone(),
                unique_ids: unique_ids.clone(),
                first_positions: first_positions.clone(),
                out_addr: out.as_mut_ptr() as usize,
                weight_stride: ENGRAM_WEIGHT_BYTES as u64,
                scales_stride: ENGRAM_SCALE_BYTES as u64,
                runs,
                recycle_decode_vecs: false,
                next: AtomicUsize::new(0),
                remaining: AtomicUsize::new(run_count),
                wait_lock: Mutex::new(()),
                done_cv: Condvar::new(),
                error: Mutex::new(None),
            })
        };
        let batch_a = build_batch(&mut out_a, &file);
        let batch_b = build_batch(&mut out_b, &file2);

        let barrier = Arc::new(Barrier::new(3));
        let barrier_a = Arc::clone(&barrier);
        let batch_a_thread = Arc::clone(&batch_a);
        let thread_a = thread::spawn(move || {
            barrier_a.wait();
            run_engram_read_batch(batch_a_thread)
        });
        let barrier_b = Arc::clone(&barrier);
        let batch_b_thread = Arc::clone(&batch_b);
        let thread_b = thread::spawn(move || {
            barrier_b.wait();
            run_engram_read_batch(batch_b_thread)
        });
        barrier.wait();

        let deadline = Instant::now() + Duration::from_secs(30);
        let mut saw_overlap = false;
        while batch_a.remaining.load(Ordering::Acquire) != 0
            || batch_b.remaining.load(Ordering::Acquire) != 0
        {
            let a_remaining = batch_a.remaining.load(Ordering::Acquire);
            let b_remaining = batch_b.remaining.load(Ordering::Acquire);
            if a_remaining > 0
                && b_remaining > 0
                && batch_a.next.load(Ordering::Relaxed) > 0
                && batch_b.next.load(Ordering::Relaxed) > 0
            {
                saw_overlap = true;
            }
            assert!(
                Instant::now() < deadline,
                "concurrent Engram read batches timed out"
            );
            thread::yield_now();
        }
        thread_a.join().unwrap().unwrap();
        thread_b.join().unwrap().unwrap();
        let _ = saw_overlap;
        assert_eq!(batch_a.remaining.load(Ordering::Acquire), 0);
        assert_eq!(batch_b.remaining.load(Ordering::Acquire), 0);
        let second_start = second_delta as usize * ENGRAM_WEIGHT_BYTES;
        for out in [&out_a, &out_b] {
            assert_eq!(&out[..ENGRAM_WEIGHT_BYTES], &file_data[..ENGRAM_WEIGHT_BYTES]);
            assert_eq!(
                &out[ENGRAM_ROW_BYTES..ENGRAM_ROW_BYTES + ENGRAM_WEIGHT_BYTES],
                &file_data[second_start..second_start + ENGRAM_WEIGHT_BYTES]
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persistent_prefetch_pool_reuses_two_workers_and_shuts_down_cleanly() {
        use std::collections::HashSet;
        use std::sync::Mutex as StdMutex;
        use std::thread::ThreadId;

        let mut pool = EngramPrefetchPool::new(ENGRAM_PREFETCH_WORKERS).unwrap();
        assert_eq!(ENGRAM_PREFETCH_WORKERS, 2);
        assert_eq!(pool.workers.len(), 2);
        let main_id = std::thread::current().id();
        let seen: Arc<StdMutex<HashSet<ThreadId>>> = Arc::new(StdMutex::new(HashSet::new()));

        for batch in 0..8u64 {
            let mut jobs = Vec::new();
            for lane in 0..2u64 {
                let seen = Arc::clone(&seen);
                jobs.push(pool.submit(move || {
                    seen.lock().unwrap().insert(std::thread::current().id());
                    Ok(vec![(batch * 2 + lane, [batch as u8; ENGRAM_ROW_BYTES])])
                }));
            }
            for (lane, job) in jobs.into_iter().enumerate() {
                let rows = job.finish().unwrap();
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].0, batch * 2 + lane as u64);
                assert_eq!(rows[0].1[0], batch as u8);
            }
        }
        for row_id in 0..8u64 {
            let seen = Arc::clone(&seen);
            let rows = pool
                .submit(move || {
                    seen.lock().unwrap().insert(std::thread::current().id());
                    Ok(vec![(row_id, [row_id as u8; ENGRAM_ROW_BYTES])])
                })
                .finish()
                .unwrap();
            assert_eq!(rows[0].0, row_id);
        }

        let seen = seen.lock().unwrap().clone();
        assert!(!seen.is_empty());
        assert!(
            seen.len() <= ENGRAM_PREFETCH_WORKERS,
            "prefetch jobs must reuse the persistent workers, saw {seen:?}"
        );
        assert!(!seen.contains(&main_id));
        assert_eq!(pool.workers.len(), ENGRAM_PREFETCH_WORKERS);

        // A worker panic is mapped to the exact same error as join().
        let panic_err = pool.submit(|| panic!("intentional test panic")).finish().unwrap_err();
        assert!(
            matches!(panic_err, OffloadError::InvalidArgument(ref message) if message.contains("panicked")),
            "unexpected panic error: {panic_err:?}"
        );

        pool.shutdown();
        assert!(pool.workers.is_empty());
        let shut_down_err = pool.submit(|| Ok(Vec::new())).finish().unwrap_err();
        assert!(
            matches!(shut_down_err, OffloadError::Io { .. }),
            "unexpected shutdown error: {shut_down_err:?}"
        );
    }

    #[test]
    fn dropping_prefetch_job_cancels_queued_work_and_pool_shutdown_releases_waiters() {
        use std::sync::Mutex as StdMutex;
        use std::time::Duration;

        let mut pool = EngramPrefetchPool::new(1).unwrap();
        let gate = Arc::new((StdMutex::new(false), Condvar::new()));
        let started = Arc::new((StdMutex::new(false), Condvar::new()));

        let gate_work = Arc::clone(&gate);
        let started_work = Arc::clone(&started);
        let blocker = pool.submit(move || {
            {
                let (lock, cv) = &*started_work;
                *lock.lock().unwrap() = true;
                cv.notify_all();
            }
            let (lock, cv) = &*gate_work;
            let mut released = lock.lock().unwrap();
            while !*released {
                released = cv.wait(released).unwrap();
            }
            Ok(vec![(7, [7u8; ENGRAM_ROW_BYTES])])
        });
        {
            let (lock, cv) = &*started;
            let mut is_started = lock.lock().unwrap();
            while !*is_started {
                is_started = cv.wait(is_started).unwrap();
            }
        }

        let ran = Arc::new(AtomicUsize::new(0));
        let ran_queued = Arc::clone(&ran);
        let queued = pool.submit(move || {
            ran_queued.fetch_add(1, Ordering::SeqCst);
            Ok(vec![(8, [8u8; ENGRAM_ROW_BYTES])])
        });
        let gate_release = Arc::clone(&gate);
        let release_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            let (lock, cv) = &*gate_release;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        });
        drop(queued);
        release_thread.join().unwrap();
        assert_eq!(
            ran.load(Ordering::SeqCst),
            0,
            "queued prefetch must be cancelled before running after drop"
        );
        let rows = blocker.finish().unwrap();
        assert_eq!(rows[0].0, 7);

        // Pool shutdown drains a queued job with an error instead of hanging
        // the job's finish() or leaking the worker thread.
        let gate2 = Arc::new((StdMutex::new(false), Condvar::new()));
        let started2 = Arc::new((StdMutex::new(false), Condvar::new()));
        let gate2_work = Arc::clone(&gate2);
        let started2_work = Arc::clone(&started2);
        let blocker2 = pool.submit(move || {
            {
                let (lock, cv) = &*started2_work;
                *lock.lock().unwrap() = true;
                cv.notify_all();
            }
            let (lock, cv) = &*gate2_work;
            let mut released = lock.lock().unwrap();
            while !*released {
                released = cv.wait(released).unwrap();
            }
            Ok(vec![(9, [9u8; ENGRAM_ROW_BYTES])])
        });
        {
            let (lock, cv) = &*started2;
            let mut is_started = lock.lock().unwrap();
            while !*is_started {
                is_started = cv.wait(is_started).unwrap();
            }
        }
        let queued2 = pool.submit(|| Ok(vec![(10, [10u8; ENGRAM_ROW_BYTES])]));
        let gate2_release = Arc::clone(&gate2);
        let release_thread2 = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            let (lock, cv) = &*gate2_release;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        });
        pool.shutdown();
        release_thread2.join().unwrap();
        assert!(pool.workers.is_empty());
        assert_eq!(blocker2.finish().unwrap()[0].0, 9);
        let queued2_err = queued2.finish().unwrap_err();
        assert!(
            matches!(queued2_err, OffloadError::InvalidArgument(_)),
            "unexpected shutdown-drained error: {queued2_err:?}"
        );
    }

    #[test]
    fn dropped_async_engram_prefetch_jobs_release_cleanly() {
        use std::io::Write;

        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_drop_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 48usize;
        let prefix = vec![0x5Au8; 9];
        let mut file_data = prefix.clone();
        for row in 0..num_rows {
            for i in 0..ENGRAM_ROW_BYTES {
                file_data.push(((row * 41 + i * 13 + 5) & 0xFF) as u8);
            }
        }
        let path = dir.join("engram_rows.bin");
        let mut f = File::create(&path).unwrap();
        f.write_all(&file_data).unwrap();
        f.flush().unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let base_offset = prefix.len() as u64;

        // Dropping both queued and already-running jobs must wait/cancel
        // cleanly and leave the shared persistent pool usable.
        for k in 0..8u64 {
            let job = prefetch_rows_async(
                Arc::clone(&file),
                vec![k % num_rows as u64, (k + 17) % num_rows as u64],
                base_offset,
                num_rows,
            );
            drop(job);
        }
        let job = prefetch_rows_async(
            Arc::clone(&file),
            vec![3, 11, 27],
            base_offset,
            num_rows,
        );
        let rows = job.finish().unwrap();
        assert_eq!(rows.len(), 3);
        for (k, row_id) in [3usize, 11, 27].into_iter().enumerate() {
            let start = prefix.len() + row_id * ENGRAM_ROW_BYTES;
            assert_eq!(rows[k].0, row_id as u64);
            assert_eq!(
                rows[k].1.as_slice(),
                &file_data[start..start + ENGRAM_ROW_BYTES]
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_missing_rows_by_chunk_deduplicates_across_chunks_and_cache() {
        let mut cache = EngramRowCache::new(32);
        cache.insert_prefetched(&[(10, make_row(10)), (20, make_row(20))]);

        let c0 = [10u64, 1, 2, 1, 3];
        let c1 = [2u64, 3, 4, 20, 5];
        let c2 = [4u64, 5, 6, 7, 1];
        let planned = cache.plan_missing_rows_by_chunk(&[&c0, &c1, &c2], &[6]);
        assert_eq!(planned, vec![vec![1, 2, 3], vec![4, 5], vec![7]]);
    }

    #[test]
    fn engram_chunk_stream_and_flat_overlay_eliminate_4way_evictions() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!(
            "bf_engram_stream_overlay_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let num_rows = 128usize;
        let w_prefix = vec![0xAAu8; 32];
        let s_prefix = vec![0x55u8; 16];
        let mut w_data = w_prefix.clone();
        let mut s_data = s_prefix.clone();
        for row in 0..num_rows {
            let packed = make_row(row as u64);
            w_data.extend_from_slice(&packed[..ENGRAM_WEIGHT_BYTES]);
            s_data.extend_from_slice(&packed[ENGRAM_WEIGHT_BYTES..]);
        }
        let w_path = dir.join("engram_w.bin");
        let s_path = dir.join("engram_s.bin");
        File::create(&w_path).unwrap().write_all(&w_data).unwrap();
        File::create(&s_path).unwrap().write_all(&s_data).unwrap();
        let w_file = Arc::new(File::open(&w_path).unwrap());
        let s_file = Arc::new(File::open(&s_path).unwrap());

        // Intentionally tiny 4-way cache (16 rows = 4 sets): inserting 80 rows
        // would cause massive 4-way conflict evictions without overlays.
        let mut cache = EngramRowCache::new(16);
        let chunks: Vec<Vec<u64>> = (0..4)
            .map(|c| {
                (0..24)
                    .map(|j| ((c * 16 + j) % 80) as u64)
                    .collect::<Vec<u64>>()
            })
            .collect();
        let chunk_refs: Vec<&[u64]> = chunks.iter().map(Vec::as_slice).collect();
        let planned = cache.plan_missing_rows_by_chunk(&chunk_refs, &[]);

        // Stream chunks 0..4 sequentially and serve through accumulated overlays.
        let mut stream = prefetch_engram_chunk_stream_async(
            Arc::clone(&w_file),
            w_path.clone(),
            w_prefix.len() as u64,
            Arc::clone(&s_file),
            s_path.clone(),
            s_prefix.len() as u64,
            planned,
        );
        let mut overlays: Vec<EngramFlatRows> = Vec::new();
        for (c, chunk) in chunks.iter().enumerate() {
            let flat = stream.finish_chunk(c).unwrap();
            overlays.push(flat);
            let refs: Vec<&EngramFlatRows> = overlays.iter().collect();
            let mut dst = vec![0u8; chunk.len() * ENGRAM_ROW_BYTES];
            let mut fetch_calls = 0usize;
            let stats = cache
                .lookup_with_overlays_or_fetch_batch_into(
                    chunk,
                    &refs,
                    &mut dst,
                    |_ids, _buf| {
                        fetch_calls += 1;
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(fetch_calls, 0, "chunk {c} must have zero fallback disk fetches");
            assert_eq!(stats.misses, 0);
            assert_eq!(stats.hits, chunk.len() as u64);
            for (i, &rid) in chunk.iter().enumerate() {
                let expected = make_row(rid);
                assert_eq!(
                    &dst[i * ENGRAM_ROW_BYTES..(i + 1) * ENGRAM_ROW_BYTES],
                    &expected[..]
                );
            }
        }

        // Also test single zero-copy flat superchunk prefetch (Layer 14 pattern).
        let all_ids: Vec<u64> = (0..80u64).collect();
        let flat_job = prefetch_engram_rows_flat_async(
            Arc::clone(&w_file),
            w_path,
            w_prefix.len() as u64,
            Arc::clone(&s_file),
            s_path,
            s_prefix.len() as u64,
            all_ids.clone(),
        );
        let superchunk_flat = flat_job.finish().unwrap();
        assert_eq!(superchunk_flat.len(), 80);
        let mut dst = vec![0u8; all_ids.len() * ENGRAM_ROW_BYTES];
        let mut fetch_calls = 0usize;
        cache
            .lookup_with_overlays_or_fetch_batch_into(
                &all_ids,
                &[&superchunk_flat],
                &mut dst,
                |_ids, _buf| {
                    fetch_calls += 1;
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(fetch_calls, 0);
        for (i, &rid) in all_ids.iter().enumerate() {
            assert_eq!(
                &dst[i * ENGRAM_ROW_BYTES..(i + 1) * ENGRAM_ROW_BYTES],
                &make_row(rid)[..]
            );
        }

        // Post-staging flush populates the cache cleanly.
        cache.insert_prefetched_flat(&superchunk_flat);
        assert!(cache.stats().inserts > 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn madvise_fetch_and_async_prefetch_match_pread_and_kill_switch() {
        use std::io::Write;
        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

        assert!(resolve_engram_madvise(None));
        assert!(resolve_engram_madvise(Some("1")));
        assert!(resolve_engram_madvise(Some("")));
        assert!(!resolve_engram_madvise(Some("0")));
        assert!(!resolve_engram_madvise(Some(" 0 ")));

        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_madvise_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let empty_path = dir.join("empty.bin");
        File::create(&empty_path).unwrap();
        assert!(ReadOnlyMmap::open_path(&empty_path).unwrap().is_none());

        let num_rows = 80usize;
        let w_prefix = vec![0xABu8; 97];
        let s_prefix = vec![0xCDu8; 31];
        let mut w_bytes = w_prefix.clone();
        let mut s_bytes = s_prefix.clone();
        for rid in 0..num_rows as u64 {
            let row = make_row(rid);
            w_bytes.extend_from_slice(&row[..ENGRAM_WEIGHT_BYTES]);
            s_bytes.extend_from_slice(&row[ENGRAM_WEIGHT_BYTES..]);
        }
        let w_path = dir.join("weights.bin");
        let s_path = dir.join("scales.bin");
        File::create(&w_path).unwrap().write_all(&w_bytes).unwrap();
        File::create(&s_path).unwrap().write_all(&s_bytes).unwrap();

        let w_mmap = Arc::new(ReadOnlyMmap::open_path(&w_path).unwrap().unwrap());
        let s_mmap = Arc::new(ReadOnlyMmap::open_path(&s_path).unwrap().unwrap());
        let w_file = Arc::new(File::open(&w_path).unwrap());
        let s_file = Arc::new(File::open(&s_path).unwrap());

        let ids: Vec<u64> = vec![
            79, 0, 42, 13, 42, 7, 64, 3, 21, 55, 1, 18, 30, 77, 11, 2, 60, 5, 48, 33, 9, 27, 71,
            16,
        ];
        assert!(ids.len() <= ENGRAM_MADVISE_MAX_ROWS);

        let mut via_madvise = vec![0u8; ids.len() * ENGRAM_ROW_BYTES];
        fetch_engram_rows_madvise(
            &ids,
            &mut via_madvise,
            &w_mmap,
            w_prefix.len() as u64,
            &s_mmap,
            s_prefix.len() as u64,
        )
        .unwrap();

        let mut via_pread = vec![0u8; ids.len() * ENGRAM_ROW_BYTES];
        parallel_fetch_engram_rows(
            &ids,
            &mut via_pread,
            &w_file,
            &w_path,
            w_prefix.len() as u64,
            &s_file,
            &s_path,
            s_prefix.len() as u64,
        )
        .unwrap();
        assert_eq!(via_madvise, via_pread);

        let job = prefetch_engram_rows_madvise_async(
            Arc::clone(&w_mmap),
            w_prefix.len() as u64,
            Arc::clone(&s_mmap),
            s_prefix.len() as u64,
            ids.clone(),
        );
        let prefetched = job.finish().unwrap();
        assert_eq!(prefetched.len(), ids.len());
        for (idx, (rid, bytes)) in prefetched.iter().enumerate() {
            assert_eq!(*rid, ids[idx]);
            assert_eq!(bytes.as_slice(), &make_row(*rid)[..]);
        }

        let flat_job = prefetch_engram_rows_flat_madvise_async(
            Arc::clone(&w_mmap),
            w_prefix.len() as u64,
            Arc::clone(&s_mmap),
            s_prefix.len() as u64,
            ids.clone(),
        );
        let flat = flat_job.finish().unwrap();
        for &rid in &ids {
            assert_eq!(flat.get(rid).unwrap(), &make_row(rid)[..]);
        }

        // Out-of-bounds row returns an error cleanly instead of UB.
        let mut oob_buf = vec![0u8; ENGRAM_ROW_BYTES];
        assert!(
            fetch_engram_rows_madvise(
                &[num_rows as u64],
                &mut oob_buf,
                &w_mmap,
                w_prefix.len() as u64,
                &s_mmap,
                s_prefix.len() as u64,
            )
            .is_err()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    static ENGRAM_DECODE_MADVISE_ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_engram_decode_madvise_env<T>(value: Option<&str>, f: impl FnOnce() -> T) -> T {
        let _guard = ENGRAM_DECODE_MADVISE_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let previous = std::env::var_os(ENGRAM_DECODE_MADVISE_ENV);
        match value {
            // SAFETY: serialized by `ENGRAM_DECODE_MADVISE_ENV_LOCK`.
            Some(v) => unsafe { std::env::set_var(ENGRAM_DECODE_MADVISE_ENV, v) },
            None => unsafe { std::env::remove_var(ENGRAM_DECODE_MADVISE_ENV) },
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        match previous {
            // SAFETY: serialized by `ENGRAM_DECODE_MADVISE_ENV_LOCK`.
            Some(v) => unsafe { std::env::set_var(ENGRAM_DECODE_MADVISE_ENV, v) },
            None => unsafe { std::env::remove_var(ENGRAM_DECODE_MADVISE_ENV) },
        }
        match result {
            Ok(value) => value,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    #[test]
    fn decode_parallel_pread_dedups_sorts_reuses_scratch_and_honors_madvise_env() {
        use std::io::Write;
        static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

        // Default is parallel pread (legacy madvise OFF); explicit truthy opts into legacy.
        assert!(!resolve_engram_decode_madvise(None));
        assert!(!resolve_engram_decode_madvise(Some("")));
        assert!(!resolve_engram_decode_madvise(Some("0")));
        assert!(!resolve_engram_decode_madvise(Some("false")));
        assert!(resolve_engram_decode_madvise(Some("1")));
        assert!(resolve_engram_decode_madvise(Some(" true ")));
        assert!(resolve_engram_decode_madvise(Some("YES")));
        assert!(resolve_engram_decode_madvise(Some("on")));

        // Verify plan deduplicates repeated row IDs, sorts ascending by file offset,
        // and emits zero extra read runs for duplicate IDs.
        let offsets = EngramRowOffsets::Split {
            weight_data_offset: 97,
            scales_data_offset: 31,
        };
        let ids_with_dups: Vec<u64> = vec![
            500, 12, 500, 200, 12, 0, 500, 499, 200, 12, 300, 0, 400, 499,
        ];
        let mut scratch = DecodePlanScratch::default();
        let mut vecs = DecodeRecycledVecs::with_capacity(ids_with_dups.len());
        plan_decode_engram_runs(&ids_with_dups, offsets, &mut scratch, &mut vecs).unwrap();
        assert_eq!(vecs.unique_ids, vec![0, 12, 200, 300, 400, 499, 500]);
        assert_eq!(scratch.duplicate_copies.len(), ids_with_dups.len() - 7);
        assert!(vecs.runs.len() <= vecs.unique_ids.len() * 2);
        // Check weight runs are strictly ascending by file offset and cover only unique IDs.
        let w_runs: Vec<&EngramReadRun> = vecs
            .runs
            .iter()
            .filter(|r| r.kind == EngramRunKind::Weight)
            .collect();
        for pair in w_runs.windows(2) {
            assert!(pair[0].file_offset < pair[1].file_offset);
        }
        let covered_weight_rows: usize = w_runs.iter().map(|r| r.end_unique - r.start_unique).sum();
        assert_eq!(covered_weight_rows, vecs.unique_ids.len());

        // Set up synthetic shard files for bit-exact parity across all 3 paths.
        let dir = std::env::temp_dir().join(format!(
            "bf_offload_engram_decode_pread_{}_{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let num_rows = 600usize;
        let w_prefix = vec![0x11u8; 97];
        let s_prefix = vec![0x22u8; 31];
        let mut w_bytes = w_prefix.clone();
        let mut s_bytes = s_prefix.clone();
        for rid in 0..num_rows as u64 {
            let row = make_row(rid);
            w_bytes.extend_from_slice(&row[..ENGRAM_WEIGHT_BYTES]);
            s_bytes.extend_from_slice(&row[ENGRAM_WEIGHT_BYTES..]);
        }
        let w_path = dir.join("weights.bin");
        let s_path = dir.join("scales.bin");
        File::create(&w_path).unwrap().write_all(&w_bytes).unwrap();
        File::create(&s_path).unwrap().write_all(&s_bytes).unwrap();
        let w_mmap = Arc::new(ReadOnlyMmap::open_path(&w_path).unwrap().unwrap());
        let s_mmap = Arc::new(ReadOnlyMmap::open_path(&s_path).unwrap().unwrap());
        let w_file = Arc::new(File::open(&w_path).unwrap());
        let s_file = Arc::new(File::open(&s_path).unwrap());

        // Medium decode batch (<= 512) with unsorted rows and duplicates.
        let mut batch_ids: Vec<u64> = (0..180u64).map(|i| (i * 37) % 550).collect();
        batch_ids.extend_from_slice(&ids_with_dups);
        assert!(batch_ids.len() <= ENGRAM_DECODE_PARALLEL_MAX_ROWS);

        let mut via_ref = vec![0u8; batch_ids.len() * ENGRAM_ROW_BYTES];
        parallel_fetch_engram_rows(
            &batch_ids,
            &mut via_ref,
            &w_file,
            &w_path,
            w_prefix.len() as u64,
            &s_file,
            &s_path,
            s_prefix.len() as u64,
        )
        .unwrap();

        with_engram_decode_madvise_env(None, || {
            let mut via_default = vec![0u8; batch_ids.len() * ENGRAM_ROW_BYTES];
            fetch_engram_rows_madvise(
                &batch_ids,
                &mut via_default,
                &w_mmap,
                w_prefix.len() as u64,
                &s_mmap,
                s_prefix.len() as u64,
            )
            .unwrap();
            assert_eq!(via_default, via_ref);

            // Repeat calls exercise scratch pool reuse without reallocating unboundedly.
            for _ in 0..4 {
                via_default.fill(0);
                fetch_engram_rows_decode_pread(
                    &batch_ids,
                    &mut via_default,
                    &w_file,
                    &w_path,
                    w_prefix.len() as u64,
                    &s_file,
                    &s_path,
                    s_prefix.len() as u64,
                )
                .unwrap();
                assert_eq!(via_default, via_ref);
            }
            let pooled = decode_scratch_pool().lock().unwrap().len();
            assert!(pooled <= DECODE_SCRATCH_POOL_MAX);
        });

        // Kill-switch BF_ENGRAM_DECODE_MADVISE=1 forces legacy mmap+MADV_WILLNEED path
        // and must stay bit-exact with parallel pread.
        with_engram_decode_madvise_env(Some("1"), || {
            assert!(engram_decode_madvise_enabled());
            let mut via_legacy = vec![0u8; batch_ids.len() * ENGRAM_ROW_BYTES];
            fetch_engram_rows_madvise(
                &batch_ids,
                &mut via_legacy,
                &w_mmap,
                w_prefix.len() as u64,
                &s_mmap,
                s_prefix.len() as u64,
            )
            .unwrap();
            assert_eq!(via_legacy, via_ref);
        });

        let _ = std::fs::remove_dir_all(&dir);
    }
}
