//! Content-hashed vision feature cache.
//!
//! Repeated multi-turn VLM screenshots reuse the same image bytes; caching the
//! vision tower's output embeddings keyed by a 64-bit image content hash lets
//! the engine skip re-encoding entirely. The cache keeps a bounded in-RAM LRU
//! and, when configured, writes every feature through to an [`SsdBlockStore`]
//! so features survive RAM eviction and process restarts.

use crate::radix::BlockKey;
use crate::ssd_tier::{SsdBlockStore, crc32};
use crate::{CacheError, Result};
use std::collections::HashMap;
use std::path::PathBuf;

const FEATURE_MAGIC: [u8; 4] = *b"BFVF";
const FEATURE_VERSION: u32 = 1;
const FEATURE_HEADER_LEN: usize = 60;

/// Element representation of a stored vision embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeatureDtype {
    Bf16,
    Fp32,
}

impl FeatureDtype {
    pub const fn bytes_per_element(self) -> usize {
        match self {
            FeatureDtype::Bf16 => 2,
            FeatureDtype::Fp32 => 4,
        }
    }

    fn to_tag(self) -> u32 {
        match self {
            FeatureDtype::Bf16 => 0,
            FeatureDtype::Fp32 => 1,
        }
    }

    fn from_tag(tag: u32) -> Option<Self> {
        match tag {
            0 => Some(FeatureDtype::Bf16),
            1 => Some(FeatureDtype::Fp32),
            _ => None,
        }
    }
}

/// Serialized vision tower output for one image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionFeature {
    /// Vision grid height in patches/tokens.
    pub grid_h: usize,
    /// Vision grid width in patches/tokens.
    pub grid_w: usize,
    /// Number of vision embedding tokens after any merger.
    pub num_tokens: usize,
    /// Embedding hidden dimension per token.
    pub dim: usize,
    /// Element type of `data`.
    pub dtype: FeatureDtype,
    /// Raw little-endian embedding bytes (BF16 or FP32 depending on `dtype`).
    pub data: Vec<u8>,
}

impl VisionFeature {
    /// Construct a feature from raw embedding bytes, validating the length.
    pub fn new(
        grid_h: usize,
        grid_w: usize,
        num_tokens: usize,
        dim: usize,
        dtype: FeatureDtype,
        data: Vec<u8>,
    ) -> Result<Self> {
        let feature = Self {
            grid_h,
            grid_w,
            num_tokens,
            dim,
            dtype,
            data,
        };
        feature.validate()?;
        Ok(feature)
    }

    /// Construct a BF16 feature from raw little-endian BF16 bytes.
    pub fn bf16(
        grid_h: usize,
        grid_w: usize,
        num_tokens: usize,
        dim: usize,
        data: Vec<u8>,
    ) -> Result<Self> {
        Self::new(grid_h, grid_w, num_tokens, dim, FeatureDtype::Bf16, data)
    }

    /// Construct an FP32 feature from raw little-endian FP32 bytes.
    pub fn fp32(
        grid_h: usize,
        grid_w: usize,
        num_tokens: usize,
        dim: usize,
        data: Vec<u8>,
    ) -> Result<Self> {
        Self::new(grid_h, grid_w, num_tokens, dim, FeatureDtype::Fp32, data)
    }

    /// Construct an FP32 feature from float values, serializing little-endian.
    pub fn from_f32(
        grid_h: usize,
        grid_w: usize,
        num_tokens: usize,
        dim: usize,
        values: &[f32],
    ) -> Result<Self> {
        let expected = num_tokens
            .checked_mul(dim)
            .ok_or_else(|| CacheError::InvalidVisionFeature("token*dim overflow".to_string()))?;
        if values.len() != expected {
            return Err(CacheError::InvalidVisionFeature(format!(
                "expected {expected} FP32 values, got {}",
                values.len()
            )));
        }
        let mut data = Vec::with_capacity(values.len() * 4);
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        Self::fp32(grid_h, grid_w, num_tokens, dim, data)
    }

    /// Construct a BF16 feature from raw `u16` bit patterns.
    pub fn from_bf16_bits(
        grid_h: usize,
        grid_w: usize,
        num_tokens: usize,
        dim: usize,
        bits: &[u16],
    ) -> Result<Self> {
        let expected = num_tokens
            .checked_mul(dim)
            .ok_or_else(|| CacheError::InvalidVisionFeature("token*dim overflow".to_string()))?;
        if bits.len() != expected {
            return Err(CacheError::InvalidVisionFeature(format!(
                "expected {expected} BF16 values, got {}",
                bits.len()
            )));
        }
        let mut data = Vec::with_capacity(bits.len() * 2);
        for &bits in bits {
            data.extend_from_slice(&bits.to_le_bytes());
        }
        Self::bf16(grid_h, grid_w, num_tokens, dim, data)
    }

    pub fn num_elements(&self) -> usize {
        self.num_tokens.saturating_mul(self.dim)
    }

    pub fn bytes_per_element(&self) -> usize {
        self.dtype.bytes_per_element()
    }

    /// Validate that the data length matches `num_tokens * dim * dtype size`.
    pub fn validate(&self) -> Result<()> {
        let expected = self
            .num_tokens
            .checked_mul(self.dim)
            .and_then(|elements| elements.checked_mul(self.dtype.bytes_per_element()))
            .ok_or_else(|| {
                CacheError::InvalidVisionFeature("feature data length overflow".to_string())
            })?;
        if self.data.len() != expected {
            return Err(CacheError::InvalidVisionFeature(format!(
                "expected {expected} data bytes, got {}",
                self.data.len()
            )));
        }
        Ok(())
    }

    /// Serialize this feature (header + embedding bytes).
    pub fn serialize(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut out = Vec::with_capacity(FEATURE_HEADER_LEN + self.data.len());
        out.extend_from_slice(&FEATURE_MAGIC);
        out.extend_from_slice(&FEATURE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.dtype.to_tag().to_le_bytes());
        out.extend_from_slice(&(self.grid_h as u64).to_le_bytes());
        out.extend_from_slice(&(self.grid_w as u64).to_le_bytes());
        out.extend_from_slice(&(self.num_tokens as u64).to_le_bytes());
        out.extend_from_slice(&(self.dim as u64).to_le_bytes());
        out.extend_from_slice(&(self.data.len() as u64).to_le_bytes());
        out.extend_from_slice(&u64::from(crc32(&self.data)).to_le_bytes());
        out.extend_from_slice(&self.data);
        Ok(out)
    }

    /// Deserialize and validate a feature produced by [`VisionFeature::serialize`].
    pub fn deserialize(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < FEATURE_HEADER_LEN {
            return Err(CacheError::InvalidVisionFeature(
                "truncated vision feature header".to_string(),
            ));
        }
        if bytes[0..4] != FEATURE_MAGIC {
            return Err(CacheError::InvalidVisionFeature(
                "bad vision feature magic".to_string(),
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != FEATURE_VERSION {
            return Err(CacheError::InvalidVisionFeature(format!(
                "unsupported vision feature version {version}"
            )));
        }
        let dtype_tag = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let dtype = FeatureDtype::from_tag(dtype_tag).ok_or_else(|| {
            CacheError::InvalidVisionFeature(format!("unknown vision dtype tag {dtype_tag}"))
        })?;
        let read_u64 = |range: std::ops::Range<usize>| -> u64 {
            u64::from_le_bytes(bytes[range].try_into().unwrap())
        };
        let grid_h = usize::try_from(read_u64(12..20))
            .map_err(|_| CacheError::InvalidVisionFeature("grid_h overflow".to_string()))?;
        let grid_w = usize::try_from(read_u64(20..28))
            .map_err(|_| CacheError::InvalidVisionFeature("grid_w overflow".to_string()))?;
        let num_tokens = usize::try_from(read_u64(28..36))
            .map_err(|_| CacheError::InvalidVisionFeature("num_tokens overflow".to_string()))?;
        let dim = usize::try_from(read_u64(36..44))
            .map_err(|_| CacheError::InvalidVisionFeature("dim overflow".to_string()))?;
        let data_len = usize::try_from(read_u64(44..52))
            .map_err(|_| CacheError::InvalidVisionFeature("data_len overflow".to_string()))?;
        let checksum = read_u64(52..60);
        let data = &bytes[FEATURE_HEADER_LEN..];
        if data_len != data.len() {
            return Err(CacheError::InvalidVisionFeature(format!(
                "vision feature data length mismatch: header {data_len}, actual {}",
                data.len()
            )));
        }
        if checksum != u64::from(crc32(data)) {
            return Err(CacheError::InvalidVisionFeature(
                "vision feature checksum mismatch".to_string(),
            ));
        }
        Self::new(grid_h, grid_w, num_tokens, dim, dtype, data.to_vec())
    }
}

/// Aggregate vision cache counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VisionCacheStats {
    pub ram_entries: usize,
    pub ram_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub ssd_hits: u64,
    pub evictions: u64,
}

struct VisionCacheEntry {
    feature: VisionFeature,
    last_access: u64,
}

/// Bounded in-RAM LRU feature cache with optional write-through SSD persistence.
pub struct VisionFeatureCache {
    max_entries: usize,
    entries: HashMap<u64, VisionCacheEntry>,
    tick: u64,
    hits: u64,
    misses: u64,
    ssd_hits: u64,
    evictions: u64,
    ssd: Option<SsdBlockStore>,
}

impl VisionFeatureCache {
    /// Create an in-RAM-only cache holding at most `max_entries` features.
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: HashMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            ssd_hits: 0,
            evictions: 0,
            ssd: None,
        }
    }

    /// Create a cache backed by an existing SSD block store.
    pub fn with_ssd(max_entries: usize, store: SsdBlockStore) -> Self {
        let mut cache = Self::new(max_entries);
        cache.ssd = Some(store);
        cache
    }

    /// Create a cache whose SSD persistence root is created on demand.
    pub fn with_ssd_root(max_entries: usize, root: impl Into<PathBuf>) -> Result<Self> {
        Ok(Self::with_ssd(max_entries, SsdBlockStore::new(root)?))
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, image_hash: u64) -> bool {
        self.entries.contains_key(&image_hash)
    }

    pub fn ssd_store(&self) -> Option<&SsdBlockStore> {
        self.ssd.as_ref()
    }

    /// Look up a feature by image content hash, loading from SSD on a RAM miss.
    pub fn get(&mut self, image_hash: u64) -> Option<&VisionFeature> {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        if let Some(entry) = self.entries.get_mut(&image_hash) {
            entry.last_access = tick;
            self.hits = self.hits.saturating_add(1);
            return self.entries.get(&image_hash).map(|entry| &entry.feature);
        }

        let mut corrupt_ssd = false;
        let loaded = match &self.ssd {
            Some(store) => match store.read_block(BlockKey(image_hash)) {
                Ok(Some(bytes)) => match VisionFeature::deserialize(&bytes) {
                    Ok(feature) => Some(feature),
                    Err(_) => {
                        corrupt_ssd = true;
                        None
                    }
                },
                Ok(None) => None,
                Err(_) => None,
            },
            None => None,
        };
        if corrupt_ssd && let Some(store) = &self.ssd {
            let _ = store.delete_block(BlockKey(image_hash));
        }

        if let Some(feature) = loaded {
            self.ssd_hits = self.ssd_hits.saturating_add(1);
            self.hits = self.hits.saturating_add(1);
            self.insert_ram(image_hash, feature);
            return self.entries.get(&image_hash).map(|entry| &entry.feature);
        }

        self.misses = self.misses.saturating_add(1);
        None
    }

    /// Convenience wrapper returning an owned clone of a cached feature.
    pub fn get_cloned(&mut self, image_hash: u64) -> Option<VisionFeature> {
        self.get(image_hash).cloned()
    }

    /// Insert a feature, writing through to SSD when configured.
    pub fn insert(&mut self, image_hash: u64, feature: VisionFeature) -> Result<()> {
        feature.validate()?;
        if let Some(store) = &self.ssd {
            let bytes = feature.serialize()?;
            store.write_block(BlockKey(image_hash), &bytes)?;
        }
        self.insert_ram(image_hash, feature);
        Ok(())
    }

    /// Alias for [`VisionFeatureCache::insert`].
    pub fn put(&mut self, image_hash: u64, feature: VisionFeature) -> Result<()> {
        self.insert(image_hash, feature)
    }

    /// Remove a feature from RAM and SSD.
    pub fn remove(&mut self, image_hash: u64) -> Result<Option<VisionFeature>> {
        let removed = self.entries.remove(&image_hash).map(|entry| entry.feature);
        if let Some(store) = &self.ssd {
            store.delete_block(BlockKey(image_hash))?;
        }
        Ok(removed)
    }

    fn insert_ram(&mut self, image_hash: u64, feature: VisionFeature) {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        if let Some(entry) = self.entries.get_mut(&image_hash) {
            entry.feature = feature;
            entry.last_access = tick;
            return;
        }
        if self.max_entries == 0 {
            return;
        }
        while self.entries.len() >= self.max_entries {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(hash, entry)| (entry.last_access, **hash))
                .map(|entry| *entry.0);
            let Some(victim) = victim else {
                break;
            };
            self.entries.remove(&victim);
            self.evictions = self.evictions.saturating_add(1);
        }
        self.entries.insert(
            image_hash,
            VisionCacheEntry {
                feature,
                last_access: tick,
            },
        );
    }

    pub fn stats(&self) -> VisionCacheStats {
        VisionCacheStats {
            ram_entries: self.entries.len(),
            ram_bytes: self
                .entries
                .values()
                .map(|entry| entry.feature.data.len())
                .sum(),
            hits: self.hits,
            misses: self.misses,
            ssd_hits: self.ssd_hits,
            evictions: self.evictions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDir;
    use std::fs;

    fn sample_fp32(seed: u8) -> VisionFeature {
        let grid_h = 2;
        let grid_w = 2;
        let num_tokens = 2;
        let dim = 4;
        let data: Vec<u8> = (0..(num_tokens * dim * 4))
            .map(|index| seed.wrapping_add(index as u8))
            .collect();
        VisionFeature::fp32(grid_h, grid_w, num_tokens, dim, data).unwrap()
    }

    fn sample_bf16(seed: u8) -> VisionFeature {
        let num_tokens = 3;
        let dim = 2;
        let data: Vec<u8> = (0..(num_tokens * dim * 2))
            .map(|index| seed.wrapping_add(index as u8))
            .collect();
        VisionFeature::bf16(4, 3, num_tokens, dim, data).unwrap()
    }

    #[test]
    fn feature_construction_and_serialization_roundtrip() {
        let fp = VisionFeature::from_f32(1, 2, 2, 3, &[1.0, -2.0, 3.5, 0.0, 4.25, -0.5]).unwrap();
        assert_eq!(fp.dtype, FeatureDtype::Fp32);
        assert_eq!(fp.num_elements(), 6);
        assert_eq!(fp.bytes_per_element(), 4);
        assert_eq!(fp.data.len(), 24);
        let bytes = fp.serialize().unwrap();
        assert_eq!(&bytes[0..4], b"BFVF");
        let decoded = VisionFeature::deserialize(&bytes).unwrap();
        assert_eq!(decoded, fp);

        let bf = VisionFeature::from_bf16_bits(2, 3, 2, 2, &[0x3f80, 0xbf80, 0x0000, 0x4000]).unwrap();
        assert_eq!(bf.dtype, FeatureDtype::Bf16);
        assert_eq!(bf.data.len(), 8);
        assert_eq!(&bf.data[0..2], &0x3f80u16.to_le_bytes());
        let bytes = bf.serialize().unwrap();
        let decoded = VisionFeature::deserialize(&bytes).unwrap();
        assert_eq!(decoded, bf);

        // Length validation.
        assert!(matches!(
            VisionFeature::fp32(2, 2, 2, 4, vec![0u8; 3]),
            Err(CacheError::InvalidVisionFeature(_))
        ));
        assert!(matches!(
            VisionFeature::from_f32(1, 1, 2, 2, &[1.0, 2.0]),
            Err(CacheError::InvalidVisionFeature(_))
        ));
        assert!(matches!(
            VisionFeature::from_bf16_bits(1, 1, 2, 2, &[1, 2]),
            Err(CacheError::InvalidVisionFeature(_))
        ));

        // Corrupt serialized payloads.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'Z';
        assert!(VisionFeature::deserialize(&bad_magic).is_err());

        let mut bad_version = bytes.clone();
        bad_version[4..8].copy_from_slice(&9u32.to_le_bytes());
        assert!(VisionFeature::deserialize(&bad_version).is_err());

        let mut bad_dtype = bytes.clone();
        bad_dtype[8..12].copy_from_slice(&7u32.to_le_bytes());
        assert!(VisionFeature::deserialize(&bad_dtype).is_err());

        let mut bad_checksum = bytes.clone();
        *bad_checksum.last_mut().unwrap() ^= 0xFF;
        assert!(VisionFeature::deserialize(&bad_checksum).is_err());

        let mut bad_len = bytes.clone();
        bad_len[44..52].copy_from_slice(&999u64.to_le_bytes());
        assert!(VisionFeature::deserialize(&bad_len).is_err());

        assert!(VisionFeature::deserialize(&bytes[..10]).is_err());
    }

    #[test]
    fn ram_hit_miss_and_lru_eviction() {
        let mut cache = VisionFeatureCache::new(2);
        assert!(cache.get(1).is_none());
        assert_eq!(cache.stats().misses, 1);

        let f1 = sample_fp32(1);
        let f2 = sample_fp32(2);
        let f3 = sample_fp32(3);
        cache.insert(1, f1.clone()).unwrap();
        cache.insert(2, f2.clone()).unwrap();
        assert_eq!(cache.len(), 2);

        // Hit on 1 makes 2 the least-recently-used entry.
        assert_eq!(cache.get(1), Some(&f1));
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().ram_entries, 2);
        assert_eq!(cache.stats().ram_bytes, f1.data.len() + f2.data.len());

        cache.insert(3, f3.clone()).unwrap();
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.contains(1));
        assert!(!cache.contains(2));
        assert!(cache.contains(3));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get_cloned(3), Some(f3));
        assert!(cache.get(2).is_none());
        assert_eq!(cache.stats().misses, 2);

        // Updating an existing key must not evict another entry.
        let f1_new = sample_fp32(9);
        cache.put(1, f1_new.clone()).unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get_cloned(1), Some(f1_new));
        assert_eq!(cache.stats().evictions, 1);

        // Zero-capacity cache never stores RAM entries.
        let mut zero = VisionFeatureCache::new(0);
        zero.insert(5, f1.clone()).unwrap();
        assert!(zero.is_empty());
        assert!(zero.get(5).is_none());
        assert_eq!(zero.stats().misses, 1);
    }

    #[test]
    fn ssd_persistence_roundtrip_and_restart() {
        let dir = TempDir::new("vision-ssd");
        let root = dir.path().join("vision");
        let store = SsdBlockStore::new(&root).unwrap();
        let mut cache = VisionFeatureCache::with_ssd(1, store.clone());

        let fa = sample_fp32(0x10);
        let fb = sample_bf16(0x20);
        cache.insert(100, fa.clone()).unwrap();
        cache.insert(200, fb.clone()).unwrap();

        // RAM capacity is 1: inserting 200 evicted 100 from RAM, but both were
        // written through to SSD.
        assert!(!cache.contains(100));
        assert!(cache.contains(200));
        assert_eq!(cache.stats().evictions, 1);
        assert!(store.path_for(BlockKey(100)).exists());
        assert!(store.path_for(BlockKey(200)).exists());

        // Loading 100 from SSD brings it back into RAM and evicts 200.
        let got = cache.get(100).unwrap();
        assert_eq!(got, &fa);
        assert_eq!(got.grid_h, 2);
        assert_eq!(got.grid_w, 2);
        assert_eq!(got.num_tokens, 2);
        assert_eq!(got.dtype, FeatureDtype::Fp32);
        assert!(cache.contains(100));
        assert!(!cache.contains(200));
        let stats = cache.stats();
        assert_eq!(stats.ssd_hits, 1);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.evictions, 2);

        // Simulate a process restart with a fresh cache over the same store.
        let mut restarted = VisionFeatureCache::with_ssd(4, SsdBlockStore::new(&root).unwrap());
        let fb2 = restarted.get(200).unwrap();
        assert_eq!(fb2, &fb);
        assert_eq!(fb2.grid_h, 4);
        assert_eq!(fb2.grid_w, 3);
        assert_eq!(fb2.num_tokens, 3);
        assert_eq!(fb2.dtype, FeatureDtype::Bf16);
        let fa2 = restarted.get(100).unwrap();
        assert_eq!(fa2, &fa);
        let stats = restarted.stats();
        assert_eq!(stats.ram_entries, 2);
        assert_eq!(stats.ssd_hits, 2);
        assert_eq!(stats.hits, 2);

        // Missing image is a miss.
        assert!(restarted.get(999).is_none());
        assert_eq!(restarted.stats().misses, 1);

        // Corrupt SSD payload is rejected and the file is deleted.
        let path_200 = store.path_for(BlockKey(200));
        let mut raw = fs::read(&path_200).unwrap();
        *raw.last_mut().unwrap() ^= 0xFF;
        fs::write(&path_200, &raw).unwrap();
        let mut third = VisionFeatureCache::with_ssd(4, SsdBlockStore::new(&root).unwrap());
        assert!(third.get(200).is_none());
        assert!(!path_200.exists());
        assert_eq!(third.stats().misses, 1);
        assert_eq!(third.stats().ssd_hits, 0);

        // Removing a feature deletes its SSD copy too.
        third.insert(300, fa.clone()).unwrap();
        assert_eq!(third.remove(300).unwrap(), Some(fa));
        assert!(!store.path_for(BlockKey(300)).exists());
        assert!(third.remove(300).unwrap().is_none());
    }

    #[test]
    fn with_ssd_root_creates_store() {
        let dir = TempDir::new("vision-root");
        let root = dir.path().join("nested").join("features");
        let mut cache = VisionFeatureCache::with_ssd_root(2, &root).unwrap();
        let feature = sample_fp32(7);
        cache.insert(42, feature.clone()).unwrap();
        assert!(cache.ssd_store().is_some());
        assert_eq!(cache.get_cloned(42), Some(feature));
        assert!(root.exists());
    }
}
