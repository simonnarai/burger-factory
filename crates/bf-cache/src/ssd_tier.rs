//! SSD cold tier for prefix blocks.
//!
//! Every spilled block is stored as `<root>/<hex_key>.bfkv` with a compact
//! validated header:
//!
//! ```text
//! offset  size  field
//! 0       4     magic = b"BFKV"
//! 4       4     version = 1 (u32 LE)
//! 8       8     key (u64 LE)
//! 16      8     payload_len (u64 LE)
//! 24      8     checksum = CRC32(payload) as u64 LE
//! 32      ...   payload bytes
//! ```
//!
//! Writes go to a uniquely named temporary file in the same directory, are
//! flushed with `sync_all`, and are then atomically renamed into place so a
//! crash can never leave a half-written `.bfkv` file at the final path.

use crate::radix::BlockKey;
use crate::{CacheError, Result};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

const MAGIC: [u8; 4] = *b"BFKV";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 32;
const FILE_EXTENSION: &str = "bfkv";

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// CRC32 (IEEE 802.3, reflected polynomial `0xEDB88320`).
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn encode_header(key: BlockKey, payload_len: usize, checksum: u32) -> [u8; HEADER_LEN] {
    let mut header = [0u8; HEADER_LEN];
    header[0..4].copy_from_slice(&MAGIC);
    header[4..8].copy_from_slice(&VERSION.to_le_bytes());
    header[8..16].copy_from_slice(&key.0.to_le_bytes());
    header[16..24].copy_from_slice(&(payload_len as u64).to_le_bytes());
    header[24..32].copy_from_slice(&u64::from(checksum).to_le_bytes());
    header
}

fn decode_payload<'a>(expected_key: BlockKey, bytes: &'a [u8]) -> Option<&'a [u8]> {
    if bytes.len() < HEADER_LEN {
        return None;
    }
    if bytes[0..4] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != VERSION {
        return None;
    }
    let key = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    if key != expected_key.0 {
        return None;
    }
    let payload_len = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
    let checksum = u64::from_le_bytes(bytes[24..32].try_into().ok()?);
    let payload = &bytes[HEADER_LEN..];
    if payload_len != payload.len() as u64 {
        return None;
    }
    if checksum != u64::from(crc32(payload)) {
        return None;
    }
    Some(payload)
}

/// Manages cold prefix blocks on disk under a root directory.
#[derive(Debug, Clone)]
pub struct SsdBlockStore {
    root: PathBuf,
}

impl SsdBlockStore {
    /// Open (creating if necessary) an SSD block store rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    /// Alias for [`SsdBlockStore::new`].
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        Self::new(root)
    }

    /// Default cold-tier root: `~/.cache/burger_factory/kv_cache/`.
    pub fn default_root() -> PathBuf {
        match std::env::var_os("HOME") {
            Some(home) => PathBuf::from(home)
                .join(".cache")
                .join("burger_factory")
                .join("kv_cache"),
            None => PathBuf::from(".cache").join("burger_factory").join("kv_cache"),
        }
    }

    /// Open the default store rooted under `~/.cache/burger_factory/kv_cache/`.
    pub fn new_default() -> Result<Self> {
        Self::new(Self::default_root())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Final path of a block: `<root>/<hex_key>.bfkv`.
    pub fn path_for(&self, key: BlockKey) -> PathBuf {
        self.root.join(format!("{}.{}", key.to_hex(), FILE_EXTENSION))
    }

    /// Atomically write a block, returning its final path.
    pub fn write_block(&self, key: BlockKey, payload: &[u8]) -> Result<PathBuf> {
        fs::create_dir_all(&self.root)?;
        let final_path = self.path_for(key);
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path = self.root.join(format!(
            ".{}.{}.{}.tmp",
            key.to_hex(),
            std::process::id(),
            counter
        ));
        let header = encode_header(key, payload.len(), crc32(payload));

        let write_result = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp_path)?;
            file.write_all(&header)?;
            file.write_all(payload)?;
            file.sync_all()?;
            Ok(())
        })();

        if let Err(error) = write_result {
            let _ = fs::remove_file(&temp_path);
            return Err(error.into());
        }

        if let Err(error) = fs::rename(&temp_path, &final_path) {
            let _ = fs::remove_file(&temp_path);
            return Err(error.into());
        }

        // Best-effort directory fsync so the rename is durable.
        if let Ok(dir) = File::open(&self.root) {
            let _ = dir.sync_all();
        }

        Ok(final_path)
    }

    /// Read and validate a block.
    ///
    /// Returns `Ok(None)` when the file does not exist. A corrupt file (bad
    /// header, key/length mismatch, or checksum mismatch) is deleted and also
    /// reported as `Ok(None)`.
    pub fn read_block(&self, key: BlockKey) -> Result<Option<Vec<u8>>> {
        let path = self.path_for(key);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        match decode_payload(key, &bytes) {
            Some(payload) => Ok(Some(payload.to_vec())),
            None => {
                let _ = fs::remove_file(&path);
                Ok(None)
            }
        }
    }

    /// Read a block directly into a Metal buffer at `dst_offset`.
    ///
    /// Returns `Ok(false)` when the block is absent or corrupt (and removed).
    pub fn read_block_into_metal(
        &self,
        key: BlockKey,
        dst: &mut bf_metal::Buffer,
        dst_offset: usize,
    ) -> Result<bool> {
        let Some(payload) = self.read_block(key)? else {
            return Ok(false);
        };
        let Some(end) = dst_offset.checked_add(payload.len()) else {
            return Err(CacheError::BufferTooSmall {
                offset: dst_offset,
                needed: payload.len(),
                len: dst.len(),
            });
        };
        if end > dst.len() {
            return Err(CacheError::BufferTooSmall {
                offset: dst_offset,
                needed: payload.len(),
                len: dst.len(),
            });
        }
        dst.as_bytes_mut()[dst_offset..end].copy_from_slice(&payload);
        Ok(true)
    }

    /// Delete a block file. Missing files are treated as success.
    pub fn delete_block(&self, key: BlockKey) -> Result<()> {
        let path = self.path_for(key);
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    /// Total size in bytes of all `.bfkv` files in the store.
    pub fn total_bytes(&self) -> Result<u64> {
        let mut total = 0u64;
        for (_, size, _) in self.collect_files()? {
            total = total.saturating_add(size);
        }
        Ok(total)
    }

    fn collect_files(&self) -> Result<Vec<(SystemTime, u64, PathBuf)>> {
        let entries = match fs::read_dir(&self.root) {
            Ok(entries) => entries,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error.into()),
        };
        let mut files = Vec::new();
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some(FILE_EXTENSION) {
                continue;
            }
            let metadata = match entry.metadata() {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            if !metadata.is_file() {
                continue;
            }
            let modified = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            files.push((modified, metadata.len(), path));
        }
        Ok(files)
    }

    /// Evict oldest files (by mtime) until total bytes are at or below
    /// `max_bytes`. Returns the number of deleted files.
    pub fn prune_to_budget(&self, max_bytes: u64) -> Result<usize> {
        let mut files = self.collect_files()?;
        let mut total: u64 = files.iter().map(|(_, size, _)| *size).sum();
        if total <= max_bytes {
            return Ok(0);
        }
        // Oldest first; path tie-break keeps ordering deterministic on
        // filesystems with coarse mtime resolution.
        files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
        let mut deleted = 0usize;
        for (_, size, path) in files {
            if total <= max_bytes {
                break;
            }
            match fs::remove_file(&path) {
                Ok(()) => {
                    total = total.saturating_sub(size);
                    deleted += 1;
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    total = total.saturating_sub(size);
                }
                Err(error) => return Err(error.into()),
            }
        }
        Ok(deleted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDir;
    use std::fs::FileTimes;
    use std::time::Duration;

    fn set_mtime(path: &Path, seconds: u64) {
        let time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000 + seconds);
        let file = OpenOptions::new().write(true).open(path).unwrap();
        file.set_times(FileTimes::new().set_modified(time)).unwrap();
    }

    #[test]
    fn atomic_write_read_and_delete() {
        let dir = TempDir::new("ssd-basic");
        let store = SsdBlockStore::new(dir.path().join("kv")).unwrap();
        let key = BlockKey(0x0123_4567_89ab_cdef);
        let payload = b"hello prefix block payload";

        assert_eq!(store.read_block(key).unwrap(), None);

        let path = store.write_block(key, payload).unwrap();
        assert_eq!(path, store.path_for(key));
        assert_eq!(path.file_name().unwrap().to_str().unwrap(), "0123456789abcdef.bfkv");
        assert!(path.exists());

        // Only the final file remains (no temporary files left behind).
        let names: Vec<_> = fs::read_dir(store.root())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names.len(), 1);
        assert_eq!(names[0].to_str().unwrap(), "0123456789abcdef.bfkv");

        let raw = fs::read(&path).unwrap();
        assert_eq!(&raw[0..4], b"BFKV");
        assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(raw[8..16].try_into().unwrap()), key.0);
        assert_eq!(
            u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            payload.len() as u64
        );
        assert_eq!(
            u64::from_le_bytes(raw[24..32].try_into().unwrap()),
            u64::from(crc32(payload))
        );

        assert_eq!(store.read_block(key).unwrap().as_deref(), Some(payload.as_slice()));
        assert_eq!(store.total_bytes().unwrap(), raw.len() as u64);

        // Overwrite is atomic and replaces contents.
        let payload2 = b"replacement";
        store.write_block(key, payload2).unwrap();
        assert_eq!(
            store.read_block(key).unwrap().as_deref(),
            Some(payload2.as_slice())
        );
        assert_eq!(fs::read_dir(store.root()).unwrap().count(), 1);

        store.delete_block(key).unwrap();
        assert!(!path.exists());
        assert_eq!(store.read_block(key).unwrap(), None);
        // Deleting again is idempotent.
        store.delete_block(key).unwrap();
    }

    #[test]
    fn corrupt_files_are_detected_and_deleted() {
        let dir = TempDir::new("ssd-corrupt");
        let store = SsdBlockStore::new(dir.path()).unwrap();
        let key = BlockKey(7);
        let payload = b"corruption test payload";

        // Checksum mismatch: flip the final payload byte.
        let path = store.write_block(key, payload).unwrap();
        let mut raw = fs::read(&path).unwrap();
        *raw.last_mut().unwrap() ^= 0xFF;
        fs::write(&path, &raw).unwrap();
        assert_eq!(store.read_block(key).unwrap(), None);
        assert!(!path.exists());

        // Bad magic.
        let path = store.write_block(key, payload).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw[0] = b'X';
        fs::write(&path, &raw).unwrap();
        assert_eq!(store.read_block(key).unwrap(), None);
        assert!(!path.exists());

        // Wrong version.
        let path = store.write_block(key, payload).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw[4..8].copy_from_slice(&2u32.to_le_bytes());
        fs::write(&path, &raw).unwrap();
        assert_eq!(store.read_block(key).unwrap(), None);
        assert!(!path.exists());

        // Header key mismatch.
        let path = store.write_block(key, payload).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw[8..16].copy_from_slice(&999u64.to_le_bytes());
        fs::write(&path, &raw).unwrap();
        assert_eq!(store.read_block(key).unwrap(), None);
        assert!(!path.exists());

        // Truncated file.
        let path = store.write_block(key, payload).unwrap();
        let raw = fs::read(&path).unwrap();
        fs::write(&path, &raw[..raw.len() - 3]).unwrap();
        assert_eq!(store.read_block(key).unwrap(), None);
        assert!(!path.exists());

        // Too short to hold a header.
        let path = store.write_block(key, payload).unwrap();
        fs::write(&path, &[0u8; 5]).unwrap();
        assert_eq!(store.read_block(key).unwrap(), None);
        assert!(!path.exists());
    }

    #[test]
    fn prune_to_budget_evicts_oldest_by_mtime() {
        let dir = TempDir::new("ssd-prune");
        let store = SsdBlockStore::new(dir.path().join("kv")).unwrap();
        let keys = [BlockKey(1), BlockKey(2), BlockKey(3)];
        let payloads = [vec![0x11u8; 100], vec![0x22u8; 100], vec![0x33u8; 100]];

        let mut paths = Vec::new();
        let mut sizes = Vec::new();
        for (index, (&key, payload)) in keys.iter().zip(payloads.iter()).enumerate() {
            let path = store.write_block(key, payload).unwrap();
            set_mtime(&path, index as u64 * 10);
            sizes.push(fs::metadata(&path).unwrap().len());
            paths.push(path);
        }

        let total: u64 = sizes.iter().sum();
        assert_eq!(store.total_bytes().unwrap(), total);

        // Budget exactly fits the two newest files.
        let budget = sizes[1] + sizes[2];
        assert_eq!(store.prune_to_budget(budget).unwrap(), 1);
        assert!(!paths[0].exists());
        assert!(paths[1].exists());
        assert!(paths[2].exists());
        assert_eq!(store.total_bytes().unwrap(), budget);

        // Already under budget: nothing deleted.
        assert_eq!(store.prune_to_budget(budget + 1).unwrap(), 0);
        assert_eq!(store.prune_to_budget(u64::MAX).unwrap(), 0);

        // Zero budget removes everything, oldest first.
        assert_eq!(store.prune_to_budget(0).unwrap(), 2);
        assert!(!paths[1].exists());
        assert!(!paths[2].exists());
        assert_eq!(store.total_bytes().unwrap(), 0);
    }

    #[test]
    fn default_root_is_under_burger_factory_cache() {
        let root = SsdBlockStore::default_root();
        assert!(root.ends_with(Path::new(".cache/burger_factory/kv_cache")));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn read_block_into_metal_buffer() {
        let dir = TempDir::new("ssd-metal");
        let store = SsdBlockStore::new(dir.path()).unwrap();
        let key = BlockKey(55);
        let payload = vec![0x5Au8; 64];
        store.write_block(key, &payload).unwrap();

        let device = bf_metal::Device::system_default().unwrap();
        let mut buffer = device.new_buffer(128).unwrap();
        assert!(
            store
                .read_block_into_metal(key, &mut buffer, 16)
                .unwrap()
        );
        assert_eq!(&buffer.as_bytes()[16..80], payload.as_slice());
        assert!(buffer.as_bytes()[..16].iter().all(|&b| b == 0));
        assert!(!store.read_block_into_metal(BlockKey(99), &mut buffer, 0).unwrap());
    }
}
