//! In-RAM radix prefix tree with SSD cold-tier descriptors.
//!
//! Prefix blocks are keyed by a deterministic 64-bit content hash of
//! `(parent_hash, block_tokens, optional_image_span_hash)`. Because the hash is
//! stable across process restarts, spilled SSD blocks remain addressable after
//! a restart.
//!
//! The tree tracks a fixed-size block granularity (for example 256 tokens per
//! block). Nodes hold either a RAM slot or an SSD path, a pin count that
//! protects in-flight request prefixes from eviction, and a monotonic access
//! tick used for LRU leaf eviction.

use crate::{CacheError, Result};
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;

/// Identifier of a RAM KV block slot.
pub type SlotId = u32;

/// Deterministic 64-bit content hash identifying one prefix block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockKey(pub u64);

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn fnv_mix_u64(hash: u64, value: u64) -> u64 {
    fnv_mix_bytes(hash, &value.to_le_bytes())
}

fn splitmix_finalize(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl BlockKey {
    /// Hash a block from its parent hash, token slice, and optional image-span
    /// content hash.
    ///
    /// `parent_hash` is `0` for a root-level block. The image span hash is
    /// explicitly tagged as present/absent so `None` and `Some(0)` are distinct.
    pub fn hash(parent_hash: u64, block_tokens: &[u32], image_span_hash: Option<u64>) -> Self {
        let mut h = FNV_OFFSET;
        h = fnv_mix_u64(h, parent_hash);
        match image_span_hash {
            Some(image_hash) => {
                h = fnv_mix_bytes(h, &[1]);
                h = fnv_mix_u64(h, image_hash);
            }
            None => {
                h = fnv_mix_bytes(h, &[0]);
            }
        }
        h = fnv_mix_u64(h, block_tokens.len() as u64);
        for &token in block_tokens {
            h = fnv_mix_u64(h, u64::from(token));
        }
        Self(splitmix_finalize(h))
    }

    /// Alias for [`BlockKey::hash`].
    pub fn new(parent_hash: u64, block_tokens: &[u32], image_span_hash: Option<u64>) -> Self {
        Self::hash(parent_hash, block_tokens, image_span_hash)
    }

    /// Convenience wrapper around [`BlockKey::hash`] taking an optional parent
    /// key. An `image_hash` of `0` is treated as "no image span".
    pub fn compute(parent: Option<BlockKey>, tokens: &[u32], image_hash: u64) -> Self {
        let parent_hash = parent.map_or(0, |key| key.0);
        let image_span_hash = if image_hash == 0 {
            None
        } else {
            Some(image_hash)
        };
        Self::hash(parent_hash, tokens, image_span_hash)
    }

    pub const fn as_u64(self) -> u64 {
        self.0
    }

    pub fn to_hex(self) -> String {
        format!("{:016x}", self.0)
    }
}

impl fmt::Display for BlockKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// Token-index range covered by one vision image inside a prompt.
///
/// The token interval is half-open: `[start_token, end_token)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpan {
    pub start_token: usize,
    pub end_token: usize,
    pub content_hash: u64,
}

impl ImageSpan {
    pub fn new(start_token: usize, end_token: usize, content_hash: u64) -> Self {
        Self {
            start_token,
            end_token,
            content_hash,
        }
    }

    pub fn len(&self) -> usize {
        self.end_token.saturating_sub(self.start_token)
    }

    pub fn is_empty(&self) -> bool {
        self.end_token <= self.start_token
    }

    /// Whether this image span overlaps the half-open token range `[start, end)`.
    pub fn overlaps(&self, start: usize, end: usize) -> bool {
        self.start_token < end && start < self.end_token
    }

    /// Whether `boundary` lies strictly inside this image span, i.e. a cached
    /// prefix ending at `boundary` would split the image.
    pub fn splits_at(&self, boundary: usize) -> bool {
        self.start_token < boundary && boundary < self.end_token
    }
}

/// Derive the image-span hash for one block covering `[block_start, block_end)`.
///
/// A block with no overlapping image spans hashes as `0` (no image). A block
/// overlapping exactly one image span uses that span's `content_hash` directly
/// so callers can pass `span.content_hash` to
/// [`RadixPrefixTree::insert_block`]. Multiple overlapping spans are combined
/// deterministically.
pub fn image_hash_for_block(image_spans: &[ImageSpan], block_start: usize, block_end: usize) -> u64 {
    let mut acc = 0u64;
    let mut count = 0u32;
    for span in image_spans {
        if span.overlaps(block_start, block_end) {
            let rotation = (u32::from(count.wrapping_mul(17))) % 64;
            acc ^= span.content_hash.rotate_left(rotation);
            count = count.wrapping_add(1);
        }
    }
    acc
}

/// Storage tier of a cached prefix block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheTier {
    /// Resident in RAM, stored in the given KV slab slot.
    Ram(SlotId),
    /// Spilled to the SSD cold tier at the given path.
    Ssd(PathBuf),
}

impl CacheTier {
    pub fn is_ram(&self) -> bool {
        matches!(self, CacheTier::Ram(_))
    }

    pub fn is_ssd(&self) -> bool {
        matches!(self, CacheTier::Ssd(_))
    }
}

/// One node in the prefix tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadixNode {
    pub key: BlockKey,
    pub parent: Option<BlockKey>,
    pub children: Vec<BlockKey>,
    pub tier: CacheTier,
    pub pin_count: usize,
    pub last_access: u64,
    pub token_len: usize,
}

/// Result of matching the longest cached prefix of a prompt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixMatch {
    pub matched_tokens: usize,
    pub ram_slots: Vec<u32>,
    pub ssd_hits: Vec<(BlockKey, PathBuf)>,
    pub block_keys: Vec<BlockKey>,
}

impl PrefixMatch {
    pub fn is_empty(&self) -> bool {
        self.block_keys.is_empty()
    }

    pub fn num_blocks(&self) -> usize {
        self.block_keys.len()
    }
}

/// A RAM block removed by [`RadixPrefixTree::evict_lru_ram_leaves`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictedBlock {
    pub key: BlockKey,
    pub slot: SlotId,
    pub parent: Option<BlockKey>,
    pub token_len: usize,
}

/// Aggregate cache counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RadixStats {
    pub ram_blocks: usize,
    pub ssd_blocks: usize,
    pub pinned_blocks: usize,
    pub hits: u64,
    pub misses: u64,
}

/// Fixed-block-granularity radix prefix tree with pinning and LRU eviction.
pub struct RadixPrefixTree {
    block_size: usize,
    max_ram_blocks: usize,
    nodes: HashMap<BlockKey, RadixNode>,
    /// Nodes evicted from RAM but not yet marked SSD-backed (or discarded).
    /// Keeping their metadata lets `mark_ssd_backed` re-attach a spilled leaf
    /// to its original parent chain.
    detached: HashMap<BlockKey, RadixNode>,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl RadixPrefixTree {
    /// Create a new tree. `block_size` must be greater than zero.
    pub fn new(block_size: usize, max_ram_blocks: usize) -> Self {
        assert!(block_size > 0, "block_size must be greater than zero");
        Self {
            block_size,
            max_ram_blocks,
            nodes: HashMap::new(),
            detached: HashMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn max_ram_blocks(&self) -> usize {
        self.max_ram_blocks
    }

    pub fn get(&self, key: BlockKey) -> Option<&RadixNode> {
        self.nodes.get(&key)
    }

    pub fn contains(&self, key: BlockKey) -> bool {
        self.nodes.contains_key(&key)
    }

    /// Number of nodes currently resident in RAM (regardless of capacity).
    pub fn ram_block_count(&self) -> usize {
        self.nodes
            .values()
            .filter(|node| matches!(node.tier, CacheTier::Ram(_)))
            .count()
    }

    /// Insert (or re-insert) one block under `parent` and make it RAM-resident.
    ///
    /// `tokens` must contain between `1` and `block_size` tokens. The key is
    /// computed from `(parent, tokens, image_hash)` using the same deterministic
    /// hash as [`BlockKey::compute`].
    pub fn insert_block(
        &mut self,
        parent: Option<BlockKey>,
        tokens: &[u32],
        image_hash: u64,
        slot: u32,
    ) -> Result<BlockKey> {
        if tokens.is_empty() || tokens.len() > self.block_size {
            return Err(CacheError::InvalidBlockSize {
                got: tokens.len(),
                max: self.block_size,
            });
        }
        if let Some(parent_key) = parent
            && !self.nodes.contains_key(&parent_key)
        {
            return Err(CacheError::ParentNotFound(parent_key));
        }

        let key = BlockKey::compute(parent, tokens, image_hash);
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;

        // Drop any stale detached record for the same key; this insertion
        // supersedes it with a live RAM node.
        self.detached.remove(&key);

        if let Some(node) = self.nodes.get_mut(&key) {
            node.tier = CacheTier::Ram(slot);
            node.token_len = tokens.len();
            node.last_access = tick;
            return Ok(key);
        }

        if let Some(parent_key) = parent
            && let Some(parent_node) = self.nodes.get_mut(&parent_key)
            && !parent_node.children.contains(&key)
        {
            parent_node.children.push(key);
        }

        self.nodes.insert(
            key,
            RadixNode {
                key,
                parent,
                children: Vec::new(),
                tier: CacheTier::Ram(slot),
                pin_count: 0,
                last_access: tick,
                token_len: tokens.len(),
            },
        );
        Ok(key)
    }

    /// Walk the longest matching block-aligned prefix and return its tier
    /// locations.
    ///
    /// The final `matched_tokens` boundary is protected against splitting any
    /// [`ImageSpan`]: if it falls strictly inside an image span, the match
    /// backs off to the start of that span and then to the nearest preceding
    /// block boundary. Consequently `matched_tokens` is always the sum of the
    /// returned block lengths.
    pub fn match_prefix(&mut self, tokens: &[u32], image_spans: &[ImageSpan]) -> PrefixMatch {
        let mut chain: Vec<(BlockKey, usize)> = Vec::new();
        let mut offset = 0usize;
        let mut parent: Option<BlockKey> = None;

        loop {
            if offset >= tokens.len() {
                break;
            }

            let child_keys: Vec<BlockKey> = match parent {
                Some(parent_key) => self
                    .nodes
                    .get(&parent_key)
                    .map(|node| node.children.clone())
                    .unwrap_or_default(),
                None => self
                    .nodes
                    .values()
                    .filter(|node| node.parent.is_none())
                    .map(|node| node.key)
                    .collect(),
            };

            let mut found: Option<(BlockKey, usize)> = None;
            for child_key in child_keys {
                let Some(node) = self.nodes.get(&child_key) else {
                    continue;
                };
                let len = node.token_len;
                if len == 0 || offset.saturating_add(len) > tokens.len() {
                    continue;
                }
                let end = offset + len;
                let image_hash = image_hash_for_block(image_spans, offset, end);
                let token_slice = &tokens[offset..end];
                // Prefer the image hash implied by the supplied spans. Also
                // accept a text-only (hash 0) key so callers that insert image
                // blocks without tagging them still get prefix matches and
                // span-boundary protection.
                let matches = BlockKey::compute(parent, token_slice, image_hash) == child_key
                    || (image_hash != 0
                        && BlockKey::compute(parent, token_slice, 0) == child_key);
                if matches {
                    found = Some((child_key, len));
                    break;
                }
            }

            let Some((child_key, len)) = found else {
                break;
            };
            chain.push((child_key, len));
            offset += len;
            parent = Some(child_key);
        }

        // Never let the cached/uncached boundary split a vision image span.
        let mut boundary = offset;
        loop {
            let mut backed_off: Option<usize> = None;
            for span in image_spans {
                if span.splits_at(boundary) {
                    backed_off = Some(match backed_off {
                        Some(current) => current.min(span.start_token),
                        None => span.start_token,
                    });
                }
            }
            match backed_off {
                Some(next) if next < boundary => boundary = next,
                _ => break,
            }
        }

        // Truncate the chain so its token total fits the protected boundary.
        let mut keep = 0usize;
        let mut matched_tokens = 0usize;
        for &(_, len) in &chain {
            if matched_tokens.saturating_add(len) > boundary {
                break;
            }
            matched_tokens += len;
            keep += 1;
        }
        chain.truncate(keep);

        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;

        let mut result = PrefixMatch {
            matched_tokens,
            ram_slots: Vec::with_capacity(chain.len()),
            ssd_hits: Vec::new(),
            block_keys: Vec::with_capacity(chain.len()),
        };

        for (key, _) in chain {
            let Some(node) = self.nodes.get_mut(&key) else {
                continue;
            };
            node.last_access = tick;
            match &node.tier {
                CacheTier::Ram(slot) => result.ram_slots.push(*slot),
                CacheTier::Ssd(path) => result.ssd_hits.push((key, path.clone())),
            }
            result.block_keys.push(key);
        }

        if result.matched_tokens > 0 {
            self.hits = self.hits.saturating_add(1);
        } else {
            self.misses = self.misses.saturating_add(1);
        }

        result
    }

    /// Pin the given blocks so LRU eviction cannot remove them.
    pub fn pin(&mut self, keys: &[BlockKey]) {
        for &key in keys {
            if let Some(node) = self.nodes.get_mut(&key) {
                node.pin_count = node.pin_count.saturating_add(1);
            }
        }
    }

    /// Release one pin on each given block. Saturates at zero.
    pub fn unpin(&mut self, keys: &[BlockKey]) {
        for &key in keys {
            if let Some(node) = self.nodes.get_mut(&key) {
                node.pin_count = node.pin_count.saturating_sub(1);
            }
        }
    }

    /// Evict up to `count` unpinned RAM leaf blocks in LRU order.
    ///
    /// Leaves are removed child-first. Pinned blocks and internal nodes with
    /// live children are never evicted. Evicted metadata is retained so a
    /// subsequent [`RadixPrefixTree::mark_ssd_backed`] call can re-attach the
    /// block on the SSD tier.
    pub fn evict_lru_ram_leaves(&mut self, count: usize) -> Vec<EvictedBlock> {
        let mut evicted = Vec::new();
        while evicted.len() < count {
            let mut candidate: Option<(u64, BlockKey)> = None;
            for (&key, node) in &self.nodes {
                if node.pin_count != 0 || !node.children.is_empty() {
                    continue;
                }
                if !matches!(node.tier, CacheTier::Ram(_)) {
                    continue;
                }
                let rank = (node.last_access, key);
                if candidate.is_none_or(|current| rank < current) {
                    candidate = Some(rank);
                }
            }
            let Some((_, key)) = candidate else {
                break;
            };

            let Some(node) = self.nodes.remove(&key) else {
                break;
            };
            if let Some(parent_key) = node.parent {
                if let Some(parent) = self.nodes.get_mut(&parent_key) {
                    parent.children.retain(|child| *child != key);
                } else if let Some(parent) = self.detached.get_mut(&parent_key) {
                    parent.children.retain(|child| *child != key);
                }
            }

            let CacheTier::Ram(slot) = node.tier else {
                continue;
            };
            let parent = node.parent;
            let token_len = node.token_len;
            self.detached.insert(key, node);
            evicted.push(EvictedBlock {
                key,
                slot,
                parent,
                token_len,
            });
        }
        evicted
    }

    /// Mark an existing node (or a previously evicted block) as SSD-backed.
    pub fn mark_ssd_backed(&mut self, key: BlockKey, path: PathBuf) {
        if let Some(node) = self.nodes.get_mut(&key) {
            node.tier = CacheTier::Ssd(path);
            return;
        }
        if let Some(mut node) = self.detached.remove(&key) {
            node.tier = CacheTier::Ssd(path);
            self.reattach(node);
        }
    }

    /// Promote an SSD-backed block (or a detached block) back into a RAM slot.
    pub fn promote_to_ram(&mut self, key: BlockKey, slot: u32) {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        if let Some(node) = self.nodes.get_mut(&key) {
            node.tier = CacheTier::Ram(slot);
            node.last_access = tick;
            return;
        }
        if let Some(mut node) = self.detached.remove(&key) {
            node.tier = CacheTier::Ram(slot);
            node.last_access = tick;
            self.reattach(node);
        }
    }

    fn reattach(&mut self, node: RadixNode) {
        let key = node.key;
        let attached = match node.parent {
            None => true,
            Some(parent_key) => {
                if let Some(parent) = self.nodes.get_mut(&parent_key) {
                    if !parent.children.contains(&key) {
                        parent.children.push(key);
                    }
                    true
                } else if let Some(parent) = self.detached.get_mut(&parent_key) {
                    if !parent.children.contains(&key) {
                        parent.children.push(key);
                    }
                    true
                } else {
                    false
                }
            }
        };
        if attached {
            self.nodes.insert(key, node);
        } else {
            self.detached.insert(key, node);
        }
    }

    /// Snapshot of cache counters.
    pub fn stats(&self) -> RadixStats {
        let mut stats = RadixStats {
            ram_blocks: 0,
            ssd_blocks: 0,
            pinned_blocks: 0,
            hits: self.hits,
            misses: self.misses,
        };
        for node in self.nodes.values() {
            match node.tier {
                CacheTier::Ram(_) => stats.ram_blocks += 1,
                CacheTier::Ssd(_) => stats.ssd_blocks += 1,
            }
            if node.pin_count > 0 {
                stats.pinned_blocks += 1;
            }
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(start: u32, count: usize) -> Vec<u32> {
        (0..count).map(|i| start + i as u32).collect()
    }

    #[test]
    fn block_key_is_deterministic_and_sensitive() {
        let a = BlockKey::hash(0, &[1, 2, 3], None);
        let b = BlockKey::hash(0, &[1, 2, 3], None);
        assert_eq!(a, b);
        assert_eq!(a, BlockKey::compute(None, &[1, 2, 3], 0));

        let different_parent = BlockKey::hash(7, &[1, 2, 3], None);
        let different_tokens = BlockKey::hash(0, &[1, 2, 4], None);
        let with_image = BlockKey::hash(0, &[1, 2, 3], Some(99));
        let with_zero_image = BlockKey::hash(0, &[1, 2, 3], Some(0));
        assert_ne!(a, different_parent);
        assert_ne!(a, different_tokens);
        assert_ne!(a, with_image);
        assert_ne!(a, with_zero_image);
        assert_ne!(with_image, with_zero_image);
        assert_eq!(a.to_hex().len(), 16);
        assert_eq!(format!("{a}"), a.to_hex());
        assert_eq!(a.as_u64(), a.0);
    }

    #[test]
    fn longest_prefix_match_and_block_alignment() {
        let mut tree = RadixPrefixTree::new(4, 8);
        let prompt = tokens(0, 12);

        let k0 = tree.insert_block(None, &prompt[0..4], 0, 10).unwrap();
        let k1 = tree.insert_block(Some(k0), &prompt[4..8], 0, 11).unwrap();
        let k2 = tree.insert_block(Some(k1), &prompt[8..12], 0, 12).unwrap();

        let full = tree.match_prefix(&prompt, &[]);
        assert_eq!(full.matched_tokens, 12);
        assert_eq!(full.ram_slots, vec![10, 11, 12]);
        assert_eq!(full.block_keys, vec![k0, k1, k2]);
        assert!(full.ssd_hits.is_empty());
        assert!(!full.is_empty());
        assert_eq!(full.num_blocks(), 3);

        // A 10-token prompt matches only two full blocks (8 tokens).
        let partial = tree.match_prefix(&prompt[..10], &[]);
        assert_eq!(partial.matched_tokens, 8);
        assert_eq!(partial.ram_slots, vec![10, 11]);
        assert_eq!(partial.block_keys, vec![k0, k1]);

        // Divergence inside block 1 yields only block 0.
        let mut divergent = prompt.clone();
        divergent[5] = 999;
        let short = tree.match_prefix(&divergent, &[]);
        assert_eq!(short.matched_tokens, 4);
        assert_eq!(short.ram_slots, vec![10]);

        // Completely different prompt misses.
        let miss = tree.match_prefix(&tokens(100, 8), &[]);
        assert_eq!(miss.matched_tokens, 0);
        assert!(miss.is_empty());

        let stats = tree.stats();
        assert_eq!(stats.ram_blocks, 3);
        assert_eq!(stats.hits, 3);
        assert_eq!(stats.misses, 1);
    }

    #[test]
    fn insert_rejects_invalid_blocks_and_missing_parents() {
        let mut tree = RadixPrefixTree::new(4, 4);
        assert!(matches!(
            tree.insert_block(None, &[], 0, 0),
            Err(CacheError::InvalidBlockSize { got: 0, max: 4 })
        ));
        assert!(matches!(
            tree.insert_block(None, &[1, 2, 3, 4, 5], 0, 0),
            Err(CacheError::InvalidBlockSize { got: 5, max: 4 })
        ));
        let missing = BlockKey(42);
        assert!(matches!(
            tree.insert_block(Some(missing), &[1, 2, 3, 4], 0, 0),
            Err(CacheError::ParentNotFound(k)) if k == missing
        ));
        assert_eq!(tree.stats().ram_blocks, 0);
    }

    #[test]
    fn image_span_boundary_protection() {
        let mut tree = RadixPrefixTree::new(4, 16);
        let prompt = tokens(0, 20);
        let image = ImageSpan::new(6, 14, 0xABCD);

        let k0 = tree.insert_block(None, &prompt[0..4], 0, 0).unwrap();
        let img_hash_1 = image_hash_for_block(&[image], 4, 8);
        let img_hash_2 = image_hash_for_block(&[image], 8, 12);
        let img_hash_3 = image_hash_for_block(&[image], 12, 16);
        assert_eq!(img_hash_1, image.content_hash);
        assert_eq!(img_hash_2, image.content_hash);
        assert_eq!(img_hash_3, image.content_hash);
        let k1 = tree
            .insert_block(Some(k0), &prompt[4..8], img_hash_1, 1)
            .unwrap();
        let k2 = tree
            .insert_block(Some(k1), &prompt[8..12], img_hash_2, 2)
            .unwrap();
        let k3 = tree
            .insert_block(Some(k2), &prompt[12..16], img_hash_3, 3)
            .unwrap();
        let k4 = tree.insert_block(Some(k3), &prompt[16..20], 0, 4).unwrap();
        let _ = k4;

        // Full prompt: boundary 20 is past the image span, so all blocks match.
        let full = tree.match_prefix(&prompt, &[image]);
        assert_eq!(full.matched_tokens, 20);
        assert_eq!(full.ram_slots, vec![0, 1, 2, 3, 4]);

        // Boundary 8 falls strictly inside [6, 14): back off to 6, then align
        // down to the preceding block boundary (4 tokens).
        let split = tree.match_prefix(&prompt[..8], &[image]);
        assert_eq!(split.matched_tokens, 4);
        assert_eq!(split.ram_slots, vec![0]);
        assert!(!image.splits_at(split.matched_tokens));

        // Boundary 12 also falls inside the span.
        let split2 = tree.match_prefix(&prompt[..12], &[image]);
        assert_eq!(split2.matched_tokens, 4);

        // Boundary 16 is at the end of the span, which is safe (whole image
        // lies in the cached prefix).
        let safe = tree.match_prefix(&prompt[..16], &[image]);
        assert_eq!(safe.matched_tokens, 16);
        assert_eq!(safe.ram_slots, vec![0, 1, 2, 3]);

        // An image starting at block boundary 4 and ending at 8 does not split
        // block-aligned boundaries at all.
        let aligned = ImageSpan::new(4, 8, 0x1234);
        let aligned_match = tree.match_prefix(&prompt[..8], &[aligned]);
        // Keys were inserted with the 0xABCD hash for blocks 1 and 2, so only
        // block 0 matches under the different image hash.
        assert_eq!(aligned_match.matched_tokens, 4);
        assert_eq!(aligned_match.ram_slots, vec![0]);
    }

    #[test]
    fn pin_unpin_prevents_eviction_of_active_blocks() {
        let mut tree = RadixPrefixTree::new(4, 4);
        let prompt = tokens(0, 12);
        let k0 = tree.insert_block(None, &prompt[0..4], 0, 0).unwrap();
        let k1 = tree.insert_block(Some(k0), &prompt[4..8], 0, 1).unwrap();
        let k2 = tree.insert_block(Some(k1), &prompt[8..12], 0, 2).unwrap();

        let matched = tree.match_prefix(&prompt, &[]);
        assert_eq!(matched.block_keys, vec![k0, k1, k2]);
        tree.pin(&matched.block_keys);
        assert_eq!(tree.stats().pinned_blocks, 3);

        // Only leaf k2 is even eligible, and it is pinned.
        assert!(tree.evict_lru_ram_leaves(3).is_empty());
        assert_eq!(tree.stats().ram_blocks, 3);

        // Unpin only the leaf; k2 can be evicted, pinned ancestors remain.
        tree.unpin(&[k2]);
        let evicted = tree.evict_lru_ram_leaves(1);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].key, k2);
        assert_eq!(evicted[0].slot, 2);
        assert_eq!(evicted[0].parent, Some(k1));
        assert_eq!(evicted[0].token_len, 4);
        assert!(!tree.contains(k2));
        assert!(tree.contains(k0));
        assert!(tree.contains(k1));
        assert_eq!(tree.stats().ram_blocks, 2);

        // k1 is now a leaf but still pinned, so nothing else can be evicted.
        assert!(tree.evict_lru_ram_leaves(5).is_empty());

        // Extra unpins saturate at zero.
        tree.unpin(&[k0]);
        tree.unpin(&[k0]);
        assert_eq!(tree.get(k0).unwrap().pin_count, 0);
        assert_eq!(tree.get(k1).unwrap().pin_count, 1);
    }

    #[test]
    fn leaf_first_lru_eviction() {
        let mut tree = RadixPrefixTree::new(4, 8);
        let prompt = tokens(0, 12);
        let ka = tree.insert_block(None, &prompt[0..4], 0, 0).unwrap();
        let ka1 = tree.insert_block(Some(ka), &prompt[4..8], 0, 1).unwrap();
        let kb = tree.insert_block(None, &prompt[8..12], 0, 2).unwrap();

        // ka is older than its child ka1; internal nodes must not be evicted
        // while their children are live. Leaves are ka1 (older) and kb (newer).
        let first = tree.evict_lru_ram_leaves(1);
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].key, ka1);
        assert_eq!(first[0].slot, 1);
        assert!(tree.contains(ka));
        assert!(tree.contains(kb));

        // Now ka is a leaf and older than kb, so it is evicted next.
        let second = tree.evict_lru_ram_leaves(1);
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].key, ka);
        assert_eq!(second[0].slot, 0);
        assert!(tree.contains(kb));

        // Access kb so its last_access is fresh, then insert a new root block
        // and confirm LRU order among leaves.
        let kc = tree.insert_block(None, &tokens(100, 4), 0, 3).unwrap();
        let _ = tree.match_prefix(&prompt[8..12], &[]);
        let third = tree.evict_lru_ram_leaves(2);
        assert_eq!(third.len(), 2);
        assert_eq!(third[0].key, kc);
        assert_eq!(third[1].key, kb);
        assert_eq!(tree.stats().ram_blocks, 0);
    }

    #[test]
    fn ssd_downgrade_and_ram_promotion() {
        let mut tree = RadixPrefixTree::new(4, 4);
        let prompt = tokens(0, 8);
        let k0 = tree.insert_block(None, &prompt[0..4], 0, 0).unwrap();
        let k1 = tree.insert_block(Some(k0), &prompt[4..8], 0, 1).unwrap();
        let path = PathBuf::from("/tmp/bf-cache-test/k1.bfkv");

        tree.mark_ssd_backed(k1, path.clone());
        let stats = tree.stats();
        assert_eq!(stats.ram_blocks, 1);
        assert_eq!(stats.ssd_blocks, 1);

        let matched = tree.match_prefix(&prompt, &[]);
        assert_eq!(matched.matched_tokens, 8);
        assert_eq!(matched.ram_slots, vec![0]);
        assert_eq!(matched.ssd_hits, vec![(k1, path)]);
        assert_eq!(matched.block_keys, vec![k0, k1]);

        tree.promote_to_ram(k1, 7);
        let stats = tree.stats();
        assert_eq!(stats.ram_blocks, 2);
        assert_eq!(stats.ssd_blocks, 0);
        let matched = tree.match_prefix(&prompt, &[]);
        assert_eq!(matched.ram_slots, vec![0, 7]);
        assert!(matched.ssd_hits.is_empty());
    }

    #[test]
    fn evicted_block_can_be_reattached_as_ssd_backed() {
        let mut tree = RadixPrefixTree::new(4, 4);
        let prompt = tokens(0, 8);
        let k0 = tree.insert_block(None, &prompt[0..4], 0, 0).unwrap();
        let k1 = tree.insert_block(Some(k0), &prompt[4..8], 0, 1).unwrap();

        let evicted = tree.evict_lru_ram_leaves(1);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].key, k1);
        assert_eq!(tree.stats().ram_blocks, 1);

        let path = PathBuf::from("/tmp/bf-cache-test/spilled.bfkv");
        tree.mark_ssd_backed(evicted[0].key, path.clone());
        let stats = tree.stats();
        assert_eq!(stats.ram_blocks, 1);
        assert_eq!(stats.ssd_blocks, 1);

        let matched = tree.match_prefix(&prompt, &[]);
        assert_eq!(matched.matched_tokens, 8);
        assert_eq!(matched.ram_slots, vec![0]);
        assert_eq!(matched.ssd_hits, vec![(k1, path)]);
    }

    #[test]
    fn image_hash_combines_multiple_spans() {
        let spans = [
            ImageSpan::new(0, 4, 11),
            ImageSpan::new(4, 8, 22),
        ];
        assert_eq!(image_hash_for_block(&spans, 0, 4), 11);
        assert_eq!(image_hash_for_block(&spans, 4, 8), 22);
        assert_eq!(image_hash_for_block(&spans, 0, 8), 11 ^ 22u64.rotate_left(17));
        assert_eq!(image_hash_for_block(&spans, 8, 12), 0);
        assert_eq!(spans[0].len(), 4);
        assert!(!spans[0].is_empty());
        assert!(spans[0].splits_at(2));
        assert!(!spans[0].splits_at(4));
    }
}
