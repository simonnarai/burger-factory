//! Native macOS 26/27 Thunderbolt 5 RDMA collective backend (`RdmaGroup`) with
//! multi-rail striping across `1..N` TB5 cables and TCP rendezvous side-channel.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::ffi::{RdmaConn, RdmaDest, RdmaMr, wc_status_name};
use crate::lease::RdmaCommunicatorLease;
use crate::reduce;
use crate::tcp::RendezvousSession;
use crate::{ClusterConfig, CollectiveGroup, RdmaDeviceInfo, RdmaError, Result};

/// Transfers smaller than 4 KiB use rail 0 only to avoid multi-rail splitting overhead.
/// All transfers >= 4 KiB (including 60 KiB decode AllReduces) stripe across every active rail.
pub const STRIPE_THRESHOLD_BYTES: usize = 4096;

/// Default maximum bytes transferred per pipelined RDMA frame slot (4 MiB).
pub const RDMA_FRAME_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Default number of pipelined in-flight frame slots per RDMA rail (`4 * 4 MiB = 16 MiB` MR).
pub const RDMA_PIPELINE_DEPTH: usize = 4;

/// Upper bound on runtime-configurable pipeline depth (`BF_RDMA_PIPELINE_DEPTH`).
pub const RDMA_MAX_PIPELINE_DEPTH: usize = 8;

/// Upper bound on runtime-configurable frame size (`BF_RDMA_MAX_FRAME_BYTES`, 16 MiB).
const RDMA_FRAME_MAX_CAP_BYTES: usize = 16 * 1024 * 1024;
const PAGE_ALIGN_BYTES: usize = 4096;
const STRIPE_ALIGN_BYTES: usize = 64;
const MAX_RDMA_RAILS: usize = 64;
const CQ_DEPTH: i32 = 128;
const MAX_WR: i32 = 64;
const BARRIER_MAGIC: u8 = 0xA5;

const fn default_frame_max_bytes() -> usize {
    RDMA_FRAME_MAX_BYTES
}

const fn default_pipeline_depth() -> usize {
    RDMA_PIPELINE_DEPTH
}

/// Direction tag encoded into 64-bit RDMA work request IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WrDirection {
    Recv = 0,
    Send = 1,
}

/// Encodes `(seq, dir, slot)` into a 64-bit IB verbs `wr_id`:
/// - bits `[0..8)`: ring-buffer `slot` index (`0..255`)
/// - bit `8`: direction (`0 = Recv`, `1 = Send`)
/// - bits `[9..64)`: monotonic sequence number `seq` (prevents stale completion aliasing)
#[inline]
pub const fn encode_wr_id(seq: u64, dir: WrDirection, slot: usize) -> u64 {
    ((seq & 0x007f_ffff_ffff_ffff) << 9) | ((dir as u64) << 8) | ((slot as u64) & 0xff)
}

/// Decodes a `wr_id` created by [`encode_wr_id`] back into `(seq, dir, slot)`.
#[inline]
pub const fn decode_wr_id(wr_id: u64) -> (u64, WrDirection, usize) {
    let slot = (wr_id & 0xff) as usize;
    let dir = if ((wr_id >> 8) & 1) == 0 {
        WrDirection::Recv
    } else {
        WrDirection::Send
    };
    let seq = wr_id >> 9;
    (seq, dir, slot)
}

/// Normalizes a requested frame size to a page-aligned byte count in `[4 KiB, 16 MiB]`.
/// A value of `0` selects the default [`RDMA_FRAME_MAX_BYTES`] (`4 MiB`).
pub const fn normalize_frame_max_bytes(requested: usize) -> usize {
    if requested == 0 {
        return RDMA_FRAME_MAX_BYTES;
    }
    let clamped = if requested < PAGE_ALIGN_BYTES {
        PAGE_ALIGN_BYTES
    } else if requested > RDMA_FRAME_MAX_CAP_BYTES {
        RDMA_FRAME_MAX_CAP_BYTES
    } else {
        requested
    };
    let aligned = clamped.div_ceil(PAGE_ALIGN_BYTES) * PAGE_ALIGN_BYTES;
    if aligned > RDMA_FRAME_MAX_CAP_BYTES {
        RDMA_FRAME_MAX_CAP_BYTES
    } else {
        aligned
    }
}

/// Reads `BF_RDMA_MAX_FRAME_BYTES` from the environment, falling back to [`RDMA_FRAME_MAX_BYTES`].
pub fn configured_frame_max_bytes() -> usize {
    match std::env::var("BF_RDMA_MAX_FRAME_BYTES") {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(v) if v > 0 => normalize_frame_max_bytes(v),
            _ => RDMA_FRAME_MAX_BYTES,
        },
        Err(_) => RDMA_FRAME_MAX_BYTES,
    }
}

/// Normalizes a requested pipeline depth into `[1, RDMA_MAX_PIPELINE_DEPTH]`.
/// A value of `0` selects the default [`RDMA_PIPELINE_DEPTH`] (`4`).
pub const fn normalize_pipeline_depth(requested: usize) -> usize {
    if requested == 0 {
        return RDMA_PIPELINE_DEPTH;
    }
    if requested > RDMA_MAX_PIPELINE_DEPTH {
        RDMA_MAX_PIPELINE_DEPTH
    } else {
        requested
    }
}

/// Reads `BF_RDMA_PIPELINE_DEPTH` from the environment, falling back to [`RDMA_PIPELINE_DEPTH`].
pub fn configured_pipeline_depth() -> usize {
    match std::env::var("BF_RDMA_PIPELINE_DEPTH") {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(v) if v > 0 => normalize_pipeline_depth(v),
            _ => RDMA_PIPELINE_DEPTH,
        },
        Err(_) => RDMA_PIPELINE_DEPTH,
    }
}

/// A single frame scheduled into a multi-slot pipelined RDMA ring buffer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineFrame {
    /// Zero-based index of this frame within the transfer (`0..total_frames`).
    pub frame_idx: usize,
    /// Ring-buffer slot index (`frame_idx % pipeline_depth`).
    pub slot_idx: usize,
    /// Byte offset into the caller's send/recv payload buffer.
    pub payload_offset: usize,
    /// Byte length of this frame (`1..=frame_max_bytes`).
    pub len: usize,
    /// Base byte offset of this slot inside the registered MR (`slot_idx * slot_stride`).
    pub mr_slot_offset: usize,
}

/// Returns the number of pipelined frames required to transfer `total_len` bytes.
#[inline]
pub const fn pipeline_frame_count(total_len: usize, frame_max_bytes: usize) -> usize {
    if total_len == 0 || frame_max_bytes == 0 {
        return 0;
    }
    total_len.div_ceil(frame_max_bytes)
}

/// Computes the [`PipelineFrame`] descriptor for `frame_idx` in O(1) without heap allocation.
#[inline]
pub const fn pipeline_frame_at(
    total_len: usize,
    frame_max_bytes: usize,
    slot_stride: usize,
    pipeline_depth: usize,
    frame_idx: usize,
) -> Option<PipelineFrame> {
    if total_len == 0
        || frame_max_bytes == 0
        || pipeline_depth == 0
        || slot_stride < frame_max_bytes
    {
        return None;
    }
    let total_frames = total_len.div_ceil(frame_max_bytes);
    if frame_idx >= total_frames {
        return None;
    }
    let payload_offset = frame_idx * frame_max_bytes;
    let remaining = total_len - payload_offset;
    let len = if remaining < frame_max_bytes {
        remaining
    } else {
        frame_max_bytes
    };
    let slot_idx = frame_idx % pipeline_depth;
    let mr_slot_offset = slot_idx * slot_stride;
    Some(PipelineFrame {
        frame_idx,
        slot_idx,
        payload_offset,
        len,
        mr_slot_offset,
    })
}

/// Computes the complete pipelined multi-slot schedule for `0..total_len`.
pub fn plan_pipeline_frames(
    total_len: usize,
    frame_max_bytes: usize,
    slot_stride: usize,
    pipeline_depth: usize,
) -> Vec<PipelineFrame> {
    if total_len == 0
        || frame_max_bytes == 0
        || pipeline_depth == 0
        || slot_stride < frame_max_bytes
    {
        return Vec::new();
    }
    let count = pipeline_frame_count(total_len, frame_max_bytes);
    let mut out = Vec::with_capacity(count);
    for frame_idx in 0..count {
        if let Some(frame) = pipeline_frame_at(
            total_len,
            frame_max_bytes,
            slot_stride,
            pipeline_depth,
            frame_idx,
        ) {
            out.push(frame);
        }
    }
    out
}

/// A contiguous slice of a frame assigned to a single RDMA rail.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RailSlice {
    pub rail_idx: usize,
    pub offset: usize,
    pub len: usize,
}

/// Splits a total byte transfer `0..total_len` into pipelined `(offset, len)` frames
/// of at most `frame_max` bytes each.
pub fn plan_frames(total_len: usize, frame_max: usize) -> Vec<(usize, usize)> {
    if total_len == 0 || frame_max == 0 {
        return Vec::new();
    }
    let mut frames = Vec::with_capacity(total_len.div_ceil(frame_max));
    let mut off = 0usize;
    while off < total_len {
        let len = (total_len - off).min(frame_max);
        frames.push((off, len));
        off += len;
    }
    frames
}

/// Writes the multi-rail striping plan for `frame_len` bytes across `num_rails` into `out`
/// without heap allocation, returning the number of slices written.
pub fn plan_rail_stripes_into(frame_len: usize, num_rails: usize, out: &mut [RailSlice]) -> usize {
    if frame_len == 0 || num_rails == 0 {
        return 0;
    }
    if num_rails == 1 || frame_len < STRIPE_THRESHOLD_BYTES {
        assert!(!out.is_empty(), "plan_rail_stripes_into output too small");
        out[0] = RailSlice {
            rail_idx: 0,
            offset: 0,
            len: frame_len,
        };
        return 1;
    }

    let blocks = frame_len / STRIPE_ALIGN_BYTES;
    let tail = frame_len % STRIPE_ALIGN_BYTES;

    if blocks >= num_rails {
        assert!(out.len() >= num_rails, "plan_rail_stripes_into output too small");
        let base_blocks = blocks / num_rails;
        let extra_blocks = blocks % num_rails;
        let mut offset = 0usize;
        for rail_idx in 0..num_rails {
            let rail_blocks = base_blocks + usize::from(rail_idx < extra_blocks);
            let mut len = rail_blocks * STRIPE_ALIGN_BYTES;
            if rail_idx + 1 == num_rails {
                len += tail;
            }
            out[rail_idx] = RailSlice {
                rail_idx,
                offset,
                len,
            };
            offset += len;
        }
        debug_assert_eq!(offset, frame_len);
        return num_rails;
    }

    // Fallback when num_rails > frame_len / 64: evenly split at byte granularity.
    let active = num_rails.min(frame_len);
    assert!(out.len() >= active, "plan_rail_stripes_into output too small");
    let base = frame_len / active;
    let extra = frame_len % active;
    let mut offset = 0usize;
    for rail_idx in 0..active {
        let len = base + usize::from(rail_idx < extra);
        out[rail_idx] = RailSlice {
            rail_idx,
            offset,
            len,
        };
        offset += len;
    }
    debug_assert_eq!(offset, frame_len);
    active
}

/// Computes the multi-rail striping plan for a frame of `frame_len` bytes across `num_rails`.
///
/// Guarantees:
/// - Every byte in `0..frame_len` is covered exactly once with no gaps or overlaps.
/// - For `frame_len < STRIPE_THRESHOLD_BYTES` or `num_rails <= 1`, a single slice on rail 0 is returned.
/// - For `frame_len >= STRIPE_THRESHOLD_BYTES` and `num_rails >= 2`, interior chunk boundaries
///   are 64-byte cache-line aligned whenever `frame_len >= num_rails * 64`.
pub fn plan_rail_stripes(frame_len: usize, num_rails: usize) -> Vec<RailSlice> {
    if frame_len == 0 || num_rails == 0 {
        return Vec::new();
    }
    let cap = if num_rails == 1 || frame_len < STRIPE_THRESHOLD_BYTES {
        1
    } else {
        num_rails.min(frame_len)
    };
    let mut out = vec![RailSlice::default(); cap];
    let n = plan_rail_stripes_into(frame_len, num_rails, &mut out);
    out.truncate(n);
    out
}

/// Returns `true` if RDMA is available and at least one usable active device matches `requested`.
pub fn has_usable_rdma_devices(requested: &[String]) -> bool {
    if !crate::rdma_available() {
        return false;
    }
    select_rdma_devices(requested).is_ok()
}

/// Selects the ordered list of active RDMA devices to open for this host.
pub fn select_rdma_devices(requested: &[String]) -> Result<Vec<RdmaDeviceInfo>> {
    let discovered = crate::list_rdma_devices();
    if requested.is_empty() {
        let mut active: Vec<RdmaDeviceInfo> =
            discovered.into_iter().filter(|d| d.link_active).collect();
        active.sort_by(|a, b| a.name.cmp(&b.name));
        if active.is_empty() {
            return Err(RdmaError::Unavailable);
        }
        return Ok(active);
    }

    let mut selected = Vec::with_capacity(requested.len());
    for req_name in requested {
        let dev = discovered
            .iter()
            .find(|d| d.name == *req_name)
            .ok_or_else(|| {
                RdmaError::Verbs(format!(
                    "requested RDMA device '{req_name}' not found on host"
                ))
            })?;
        if !dev.link_active {
            return Err(RdmaError::Verbs(format!(
                "requested RDMA device '{req_name}' link is not active"
            )));
        }
        selected.push(dev.clone());
    }
    Ok(selected)
}

/// Page-aligned (`4096`-byte) pinned host buffer suitable for RDMA MR registration.
struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `AlignedBuffer` owns its heap allocation exclusively and is accessed only under Mutex.
unsafe impl Send for AlignedBuffer {}

impl AlignedBuffer {
    fn new(min_bytes: usize) -> Result<Self> {
        let len = min_bytes
            .max(PAGE_ALIGN_BYTES)
            .div_ceil(PAGE_ALIGN_BYTES)
            * PAGE_ALIGN_BYTES;
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `PAGE_ALIGN_BYTES` is a power-of-two multiple of `sizeof(void*)`.
        let rc = unsafe { libc::posix_memalign(&mut raw, PAGE_ALIGN_BYTES, len) };
        if rc != 0 || raw.is_null() {
            return Err(RdmaError::Io(std::io::Error::from_raw_os_error(rc)));
        }
        // SAFETY: `raw` points to `len` writable bytes freshly allocated by `posix_memalign`.
        unsafe {
            std::ptr::write_bytes(raw.cast::<u8>(), 0, len);
        }
        let ptr = NonNull::new(raw.cast::<u8>()).expect("posix_memalign returned non-null");
        Ok(Self { ptr, len })
    }

    fn len(&self) -> usize {
        self.len
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `[ptr, ptr + len)` is exclusively owned and initialized.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `[ptr, ptr + len)` is exclusively owned and initialized.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `posix_memalign` and is freed once.
        unsafe {
            libc::free(self.ptr.as_ptr().cast::<c_void>());
        }
    }
}

/// One RDMA rail (a single Thunderbolt 5 cable / `rdma_enX` device) connected to a specific peer.
///
/// Field declaration order is significant for IB verbs teardown safety:
/// `send_mr` and `recv_mr` MUST be dropped (deregistered) BEFORE `conn` (which destroys the PD).
struct RdmaRail {
    dev_name: String,
    send_mr: RdmaMr,
    recv_mr: RdmaMr,
    conn: RdmaConn,
}

#[derive(Clone, Copy, Default)]
struct PipelineSlotState {
    active: bool,
    seq: u64,
    frame: PipelineFrame,
    recv_pending_mask: u64,
    send_pending_mask: u64,
    recv_copied: bool,
}

/// Multi-rail pipelined RDMA channel to one remote peer.
///
/// Field declaration order is significant for IB verbs memory safety:
/// `rails` (containing `RdmaMr` handles) MUST be dropped BEFORE `send_buf` and `recv_buf`
/// are freed!
struct RdmaPeer {
    rails: Vec<RdmaRail>,
    send_buf: AlignedBuffer,
    recv_buf: AlignedBuffer,
    frame_max_bytes: usize,
    slot_stride: usize,
    pipeline_depth: usize,
    next_seq: u64,
}

impl RdmaPeer {
    #[inline]
    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = (self.next_seq.wrapping_add(1)) & 0x007f_ffff_ffff_ffff;
        if self.next_seq == 0 {
            self.next_seq = 1;
        }
        seq
    }

    fn post_frame_recvs(
        &self,
        frame: PipelineFrame,
        seq: u64,
        stripes: &[RailSlice],
    ) -> Result<u64> {
        let wr_id = encode_wr_id(seq, WrDirection::Recv, frame.slot_idx);
        let mut mask = 0u64;
        for stripe in stripes {
            let rail = &self.rails[stripe.rail_idx];
            rail.conn.post_recv_slot(
                &rail.recv_mr,
                frame.slot_idx,
                self.slot_stride,
                stripe.offset,
                stripe.len as u32,
                wr_id,
            )?;
            mask |= 1u64 << stripe.rail_idx;
        }
        Ok(mask)
    }

    fn post_frame_sends(
        &mut self,
        frame: PipelineFrame,
        seq: u64,
        send_payload: &[u8],
        stripes: &[RailSlice],
    ) -> Result<u64> {
        let src = &send_payload[frame.payload_offset..frame.payload_offset + frame.len];
        self.send_buf.as_mut_slice()[frame.mr_slot_offset..frame.mr_slot_offset + frame.len]
            .copy_from_slice(src);

        let wr_id = encode_wr_id(seq, WrDirection::Send, frame.slot_idx);
        let mut mask = 0u64;
        for stripe in stripes {
            let rail = &self.rails[stripe.rail_idx];
            rail.conn.post_send_slot(
                &rail.send_mr,
                frame.slot_idx,
                self.slot_stride,
                stripe.offset,
                stripe.len as u32,
                wr_id,
            )?;
            mask |= 1u64 << stripe.rail_idx;
        }
        Ok(mask)
    }

    /// Sliding-window multi-slot pipelined RDMA transfer supporting full-duplex exchange,
    /// send-only, and recv-only modes with up to `pipeline_depth` frames in flight per rail
    /// and zero per-call heap allocations.
    fn run_pipelined(
        &mut self,
        send: Option<&[u8]>,
        mut recv: Option<&mut [u8]>,
        timeout: Duration,
    ) -> Result<()> {
        let total_len = match (&send, &recv) {
            (Some(s), Some(r)) => {
                debug_assert_eq!(s.len(), r.len());
                s.len()
            }
            (Some(s), None) => s.len(),
            (None, Some(r)) => r.len(),
            (None, None) => return Ok(()),
        };
        if total_len == 0 {
            return Ok(());
        }

        let max_buf_frame = self
            .send_buf
            .len()
            .min(self.recv_buf.len())
            .checked_div(self.pipeline_depth)
            .unwrap_or(0);
        let frame_cap = self
            .frame_max_bytes
            .min(self.slot_stride)
            .min(max_buf_frame);
        let total_frames = pipeline_frame_count(total_len, frame_cap);
        let window = self
            .pipeline_depth
            .min(total_frames)
            .min(RDMA_MAX_PIPELINE_DEPTH);
        let num_rails = self.rails.len();

        let mut slots = [PipelineSlotState::default(); RDMA_MAX_PIPELINE_DEPTH];
        let mut stripes_buf = [RailSlice::default(); MAX_RDMA_RAILS];

        // Phase 1a: Post ALL initial receives across the entire pipeline window FIRST so the
        // peer's sends land immediately with zero RNR NAKs.
        if recv.is_some() {
            for f in 0..window {
                let frame = pipeline_frame_at(total_len, frame_cap, self.slot_stride, window, f)
                    .expect("initial recv frame in range");
                let seq = self.alloc_seq();
                let n_stripes = plan_rail_stripes_into(frame.len, num_rails, &mut stripes_buf);
                let recv_mask = self.post_frame_recvs(frame, seq, &stripes_buf[..n_stripes])?;
                slots[frame.slot_idx] = PipelineSlotState {
                    active: true,
                    seq,
                    frame,
                    recv_pending_mask: recv_mask,
                    send_pending_mask: 0,
                    recv_copied: false,
                };
            }
        }

        // Phase 1b: Copy and post initial sends frame-by-frame so slot 0 DMA overlaps with
        // CPU memcpy for slots 1..window.
        if let Some(send_slice) = send {
            for f in 0..window {
                let (frame, seq) = if recv.is_some() {
                    let st = slots[f];
                    (st.frame, st.seq)
                } else {
                    let frame =
                        pipeline_frame_at(total_len, frame_cap, self.slot_stride, window, f)
                            .expect("initial send frame in range");
                    let seq = self.alloc_seq();
                    slots[frame.slot_idx] = PipelineSlotState {
                        active: true,
                        seq,
                        frame,
                        recv_pending_mask: 0,
                        send_pending_mask: 0,
                        recv_copied: true,
                    };
                    (frame, seq)
                };
                let n_stripes = plan_rail_stripes_into(frame.len, num_rails, &mut stripes_buf);
                let send_mask =
                    self.post_frame_sends(frame, seq, send_slice, &stripes_buf[..n_stripes])?;
                slots[frame.slot_idx].send_pending_mask = send_mask;
            }
        }

        // Phase 2: Sliding-window CQ polling, immediate receive copy, and strict FIFO slot refill.
        let mut retire_idx = 0usize;
        let mut next_idx = window;
        let mut wr_ids = [0u64; 32];
        let mut statuses = [0i32; 32];
        let deadline = Instant::now() + timeout;
        let mut spin_iters: u32 = 0;

        while retire_idx < total_frames {
            let mut active_rail_mask = 0u64;
            for st in &slots[..window] {
                if st.active {
                    active_rail_mask |= st.recv_pending_mask | st.send_pending_mask;
                }
            }

            let mut progressed = false;
            let mut poll_mask = active_rail_mask;
            while poll_mask != 0 {
                let rail_idx = poll_mask.trailing_zeros() as usize;
                poll_mask &= poll_mask - 1;

                let rail = &self.rails[rail_idx];
                let n = rail.conn.poll_cq(&mut wr_ids, &mut statuses)?;
                if n > 0 {
                    progressed = true;
                }
                let rail_bit = 1u64 << rail_idx;

                for i in 0..n {
                    let st_code = statuses[i];
                    let wid = wr_ids[i];
                    if st_code != 0 {
                        return Err(RdmaError::Verbs(format!(
                            "RDMA completion error on rail '{}' (wr_id={wid}): {} (code={st_code})",
                            rail.dev_name,
                            wc_status_name(st_code),
                        )));
                    }

                    let (seq, dir, slot_idx) = decode_wr_id(wid);
                    if slot_idx >= window || !slots[slot_idx].active || slots[slot_idx].seq != seq {
                        return Err(RdmaError::Protocol(format!(
                            "unexpected RDMA completion wr_id={wid} (seq={seq}, dir={dir:?}, slot={slot_idx}) on rail '{}'",
                            rail.dev_name
                        )));
                    }

                    match dir {
                        WrDirection::Recv => {
                            if (slots[slot_idx].recv_pending_mask & rail_bit) == 0 {
                                return Err(RdmaError::Protocol(format!(
                                    "duplicate RDMA recv completion wr_id={wid} on rail '{}'",
                                    rail.dev_name
                                )));
                            }
                            slots[slot_idx].recv_pending_mask &= !rail_bit;
                            if slots[slot_idx].recv_pending_mask == 0
                                && !slots[slot_idx].recv_copied
                            {
                                if let Some(recv_slice) = recv.as_deref_mut() {
                                    let f = slots[slot_idx].frame;
                                    recv_slice[f.payload_offset..f.payload_offset + f.len]
                                        .copy_from_slice(
                                            &self.recv_buf.as_slice()
                                                [f.mr_slot_offset..f.mr_slot_offset + f.len],
                                        );
                                }
                                slots[slot_idx].recv_copied = true;
                            }
                        }
                        WrDirection::Send => {
                            if (slots[slot_idx].send_pending_mask & rail_bit) == 0 {
                                return Err(RdmaError::Protocol(format!(
                                    "duplicate RDMA send completion wr_id={wid} on rail '{}'",
                                    rail.dev_name
                                )));
                            }
                            slots[slot_idx].send_pending_mask &= !rail_bit;
                        }
                    }
                }
            }

            // Retire completed head frames in strict FIFO order and immediately refill freed slots.
            while retire_idx < next_idx {
                let head_slot = retire_idx % window;
                if slots[head_slot].recv_pending_mask != 0
                    || slots[head_slot].send_pending_mask != 0
                {
                    break;
                }
                slots[head_slot].active = false;
                retire_idx += 1;

                if next_idx < total_frames {
                    let new_frame = pipeline_frame_at(
                        total_len,
                        frame_cap,
                        self.slot_stride,
                        window,
                        next_idx,
                    )
                    .expect("refill frame in range");
                    debug_assert_eq!(new_frame.slot_idx, head_slot);

                    let new_seq = self.alloc_seq();
                    let n_stripes =
                        plan_rail_stripes_into(new_frame.len, num_rails, &mut stripes_buf);

                    let recv_mask = if recv.is_some() {
                        self.post_frame_recvs(new_frame, new_seq, &stripes_buf[..n_stripes])?
                    } else {
                        0
                    };
                    let send_mask = if let Some(send_slice) = send {
                        self.post_frame_sends(
                            new_frame,
                            new_seq,
                            send_slice,
                            &stripes_buf[..n_stripes],
                        )?
                    } else {
                        0
                    };

                    slots[head_slot] = PipelineSlotState {
                        active: true,
                        seq: new_seq,
                        frame: new_frame,
                        recv_pending_mask: recv_mask,
                        send_pending_mask: send_mask,
                        recv_copied: recv.is_none(),
                    };
                    next_idx += 1;
                    progressed = true;
                }
            }

            if !progressed {
                spin_iters = spin_iters.wrapping_add(1);
                if (spin_iters & 0x3ff) == 0 && Instant::now() >= deadline {
                    return Err(RdmaError::Timeout);
                }
                std::hint::spin_loop();
            }
        }

        Ok(())
    }

    fn exchange_bytes(&mut self, send: &[u8], recv: &mut [u8], timeout: Duration) -> Result<()> {
        self.run_pipelined(Some(send), Some(recv), timeout)
    }

    fn send_bytes(&mut self, send: &[u8], timeout: Duration) -> Result<()> {
        self.run_pipelined(Some(send), None, timeout)
    }

    fn recv_bytes(&mut self, recv: &mut [u8], timeout: Duration) -> Result<()> {
        self.run_pipelined(None, Some(recv), timeout)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RdmaRendezvousPayload {
    rank: usize,
    world_size: usize,
    devices: Vec<String>,
    /// Map from `peer_rank -> Vec<RdmaDest>` (one `RdmaDest` per rail in `devices` order).
    dests_by_peer: HashMap<usize, Vec<RdmaDest>>,
    #[serde(default = "default_frame_max_bytes")]
    frame_max_bytes: usize,
    #[serde(default = "default_pipeline_depth")]
    pipeline_depth: usize,
}

/// Multi-rail Thunderbolt 5 RDMA collective group.
///
/// Field declaration order is significant: `peers` (holding active RDMA QPs/MRs/contexts)
/// MUST be dropped BEFORE `_lease` so the host kernel lease is released only after RDMA
/// teardown completes.
pub struct RdmaGroup {
    rank: usize,
    world_size: usize,
    num_rails: usize,
    op_timeout: Duration,
    /// Persistent reusable FP32 scratch buffer for `all_reduce_sum_f32` / `all_reduce_max_f32`
    /// (grows monotonically; zero heap allocations on steady-state decode and prefill).
    scratch_f32: Mutex<Vec<f32>>,
    /// Persistent reusable BF16 (`u16`) scratch buffer for `all_reduce_sum_bf16`.
    scratch_u16: Mutex<Vec<u16>>,
    /// Persistent reusable byte scratch buffer for multi-rank ring `all_gather_bytes`.
    scratch_bytes: Mutex<Vec<u8>>,
    peers: HashMap<usize, Mutex<RdmaPeer>>,
    _lease: Option<RdmaCommunicatorLease>,
}

impl RdmaGroup {
    /// Initializes an `RdmaGroup`:
    /// 1. Probes local active RDMA devices (failing fast with `Err(RdmaError::Unavailable)` if none).
    /// 2. Acquires the single-RDMA-communicator-per-host `flock` lease (unless `BF_RDMA_DISABLE_LEASE=1`).
    /// 3. Allocates page-aligned multi-slot pinned scratch buffers (`pipeline_depth * frame_max_bytes`,
    ///    default `4 * 4 MiB = 16 MiB` per direction) and registers them on every rail's PD.
    /// 4. Exchanges per-rail `RdmaDest` descriptors over the TCP rendezvous side-channel.
    /// 5. Transitions all QPs `INIT -> RTR -> RTS` and runs a TCP sync barrier before closing
    ///    the rendezvous socket so every peer is guaranteed in `RTS`.
    pub fn init(cfg: &ClusterConfig) -> Result<Self> {
        if cfg.world_size == 0 || cfg.rank >= cfg.world_size {
            return Err(RdmaError::Protocol(format!(
                "invalid rank {} / world_size {}",
                cfg.rank, cfg.world_size
            )));
        }

        if !crate::rdma_available() {
            return Err(RdmaError::Unavailable);
        }

        let devices = select_rdma_devices(&cfg.rdma_devices)?;
        let num_rails = devices.len();
        if num_rails > MAX_RDMA_RAILS {
            return Err(RdmaError::Protocol(format!(
                "too many RDMA rails ({num_rails} > max {MAX_RDMA_RAILS})"
            )));
        }
        let op_timeout = Duration::from_secs(cfg.connect_timeout_secs.max(5));
        let local_frame_max = configured_frame_max_bytes();
        let local_pipeline_depth = configured_pipeline_depth();
        let slot_stride = local_frame_max;
        let ring_buf_bytes = slot_stride
            .checked_mul(local_pipeline_depth)
            .ok_or_else(|| RdmaError::Protocol("RDMA ring buffer size overflow".to_string()))?;

        let lease = RdmaCommunicatorLease::acquire(format!(
            "bf-rdma-rank{}-of-{}",
            cfg.rank, cfg.world_size
        ))?;

        if cfg.world_size == 1 {
            return Ok(Self {
                rank: 0,
                world_size: 1,
                num_rails,
                op_timeout,
                scratch_f32: Mutex::new(Vec::new()),
                scratch_u16: Mutex::new(Vec::new()),
                scratch_bytes: Mutex::new(Vec::new()),
                peers: HashMap::new(),
                _lease: lease,
            });
        }

        let mut peers_raw: HashMap<usize, RdmaPeer> = HashMap::with_capacity(cfg.world_size - 1);
        let mut dests_by_peer: HashMap<usize, Vec<RdmaDest>> =
            HashMap::with_capacity(cfg.world_size - 1);

        for peer in 0..cfg.world_size {
            if peer == cfg.rank {
                continue;
            }
            let mut send_buf = AlignedBuffer::new(ring_buf_bytes)?;
            let mut recv_buf = AlignedBuffer::new(ring_buf_bytes)?;
            let mut rails = Vec::with_capacity(num_rails);
            let mut local_dests = Vec::with_capacity(num_rails);

            for dev in &devices {
                let conn = RdmaConn::open(&dev.name, CQ_DEPTH, MAX_WR)?;
                tracing::debug!(
                    dev = %dev.name,
                    peer,
                    max_inline_data = conn.max_inline_data(),
                    slot_stride,
                    pipeline_depth = local_pipeline_depth,
                    "opened pipelined RDMA rail"
                );
                // SAFETY: `send_buf` and `recv_buf` are owned inside `RdmaPeer` and declared
                // AFTER `rails`, guaranteeing MRs are deregistered before buffers are freed.
                let send_mr = unsafe { conn.reg_mr(send_buf.as_mut_ptr(), send_buf.len())? };
                let recv_mr = unsafe { conn.reg_mr(recv_buf.as_mut_ptr(), recv_buf.len())? };
                local_dests.push(conn.local_dest()?);
                rails.push(RdmaRail {
                    dev_name: dev.name.clone(),
                    send_mr,
                    recv_mr,
                    conn,
                });
            }

            dests_by_peer.insert(peer, local_dests);
            peers_raw.insert(
                peer,
                RdmaPeer {
                    rails,
                    send_buf,
                    recv_buf,
                    frame_max_bytes: local_frame_max,
                    slot_stride,
                    pipeline_depth: local_pipeline_depth,
                    next_seq: 1,
                },
            );
        }

        let local_payload = RdmaRendezvousPayload {
            rank: cfg.rank,
            world_size: cfg.world_size,
            devices: devices.iter().map(|d| d.name.clone()).collect(),
            dests_by_peer,
            frame_max_bytes: local_frame_max,
            pipeline_depth: local_pipeline_depth,
        };

        let (all_payloads, session) = RendezvousSession::exchange(cfg, &local_payload)?;

        let negotiated_frame_max = all_payloads
            .iter()
            .map(|p| normalize_frame_max_bytes(p.frame_max_bytes))
            .min()
            .unwrap_or(local_frame_max)
            .min(local_frame_max);
        let negotiated_pipeline_depth = all_payloads
            .iter()
            .map(|p| normalize_pipeline_depth(p.pipeline_depth))
            .min()
            .unwrap_or(local_pipeline_depth)
            .min(local_pipeline_depth);

        for (peer, rdma_peer) in &mut peers_raw {
            let remote = &all_payloads[*peer];
            if remote.world_size != cfg.world_size {
                return Err(RdmaError::Protocol(format!(
                    "RDMA rendezvous world_size mismatch for rank {peer}"
                )));
            }
            let remote_dests = remote.dests_by_peer.get(&cfg.rank).ok_or_else(|| {
                RdmaError::Protocol(format!(
                    "rank {peer} missing RDMA dest descriptors for rank {}",
                    cfg.rank
                ))
            })?;
            if remote_dests.len() != num_rails {
                return Err(RdmaError::Protocol(format!(
                    "RDMA rail count mismatch: rank {} has {num_rails} rails ({:?}), \
                     rank {peer} has {} rails ({:?})",
                    cfg.rank,
                    local_payload.devices,
                    remote_dests.len(),
                    remote.devices
                )));
            }

            rdma_peer.frame_max_bytes = negotiated_frame_max;
            rdma_peer.pipeline_depth = negotiated_pipeline_depth;
            for (rail, remote_dest) in rdma_peer.rails.iter_mut().zip(remote_dests.iter()) {
                rail.conn.connect(remote_dest)?;
            }
        }

        // Synchronize over TCP so ALL ranks have transitioned all QPs to RTS before RDMA begins.
        session.barrier_and_close()?;

        let peers = peers_raw
            .into_iter()
            .map(|(k, v)| (k, Mutex::new(v)))
            .collect();

        let group = Self {
            rank: cfg.rank,
            world_size: cfg.world_size,
            num_rails,
            op_timeout,
            scratch_f32: Mutex::new(Vec::new()),
            scratch_u16: Mutex::new(Vec::new()),
            scratch_bytes: Mutex::new(Vec::new()),
            peers,
            _lease: lease,
        };

        // Verify live RDMA fabric end-to-end with an initial RDMA barrier.
        group.barrier()?;
        Ok(group)
    }

    fn peer_mutex(&self, peer: usize) -> Result<&Mutex<RdmaPeer>> {
        self.peers.get(&peer).ok_or_else(|| {
            RdmaError::Protocol(format!(
                "no RDMA peer state for rank {peer} (self={}, world_size={})",
                self.rank, self.world_size
            ))
        })
    }
}

impl CollectiveGroup for RdmaGroup {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn backend_name(&self) -> &'static str {
        "rdma"
    }

    fn num_rails(&self) -> usize {
        self.num_rails
    }

    fn barrier(&self) -> Result<()> {
        if self.world_size <= 1 {
            return Ok(());
        }
        if self.world_size == 2 {
            let send = [BARRIER_MAGIC];
            let mut recv = [0u8; 1];
            self.exchange_peer_bytes(1 - self.rank, &send, &mut recv)?;
            if recv[0] != BARRIER_MAGIC {
                return Err(RdmaError::Protocol("corrupt RDMA barrier token".to_string()));
            }
            return Ok(());
        }

        let send = [BARRIER_MAGIC];
        if self.world_size <= 64 {
            let mut stack_recv = [0u8; 64];
            let recv = &mut stack_recv[..self.world_size];
            self.all_gather_bytes(&send, recv)?;
            if recv.iter().any(|&b| b != BARRIER_MAGIC) {
                return Err(RdmaError::Protocol("corrupt RDMA barrier token".to_string()));
            }
        } else {
            let mut recv = vec![0u8; self.world_size];
            self.all_gather_bytes(&send, &mut recv)?;
            if recv.iter().any(|&b| b != BARRIER_MAGIC) {
                return Err(RdmaError::Protocol("corrupt RDMA barrier token".to_string()));
            }
        }
        Ok(())
    }

    fn broadcast_bytes(&self, buf: &mut [u8], root: usize) -> Result<()> {
        if root >= self.world_size {
            return Err(RdmaError::Protocol(format!(
                "broadcast root {root} out of range (world_size={})",
                self.world_size
            )));
        }
        if self.world_size <= 1 || buf.is_empty() {
            return Ok(());
        }

        if self.rank == root {
            std::thread::scope(|s| -> Result<()> {
                let mut handles = Vec::with_capacity(self.world_size - 1);
                for peer in 0..self.world_size {
                    if peer == root {
                        continue;
                    }
                    let peer_mu = self.peer_mutex(peer)?;
                    let slice: &[u8] = buf;
                    let timeout = self.op_timeout;
                    handles.push(s.spawn(move || {
                        let mut guard = peer_mu.lock().expect("rdma peer lock poisoned");
                        guard.send_bytes(slice, timeout)
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| {
                        RdmaError::Protocol("rdma broadcast thread panicked".to_string())
                    })??;
                }
                Ok(())
            })
        } else {
            let peer_mu = self.peer_mutex(root)?;
            let mut guard = peer_mu.lock().expect("rdma peer lock poisoned");
            guard.recv_bytes(buf, self.op_timeout)
        }
    }

    fn all_gather_bytes(&self, send: &[u8], recv: &mut [u8]) -> Result<()> {
        let ws = self.world_size;
        let chunk = send.len();
        let expected = chunk.checked_mul(ws).ok_or_else(|| {
            RdmaError::ShapeMismatch("all_gather_bytes output size overflow".to_string())
        })?;
        if recv.len() != expected {
            return Err(RdmaError::ShapeMismatch(format!(
                "all_gather_bytes recv.len()={} != send.len()*world_size={expected}",
                recv.len()
            )));
        }
        if chunk == 0 {
            return Ok(());
        }
        recv[self.rank * chunk..(self.rank + 1) * chunk].copy_from_slice(send);
        if ws == 1 {
            return Ok(());
        }
        if ws == 2 {
            let peer = 1 - self.rank;
            return self.exchange_peer_bytes(
                peer,
                send,
                &mut recv[peer * chunk..(peer + 1) * chunk],
            );
        }

        // Ring all-gather for N > 2 ranks (next_rank != prev_rank so locks never collide).
        let next_rank = (self.rank + 1) % ws;
        let prev_rank = (self.rank + ws - 1) % ws;
        let next_mu = self.peer_mutex(next_rank)?;
        let prev_mu = self.peer_mutex(prev_rank)?;
        let timeout = self.op_timeout;
        let mut scratch_guard = self
            .scratch_bytes
            .lock()
            .expect("rdma byte scratch lock poisoned");
        if scratch_guard.len() < chunk {
            scratch_guard.resize(chunk, 0);
        }
        let send_tmp = &mut scratch_guard[..chunk];

        for step in 0..(ws - 1) {
            let send_slot = (self.rank + ws - step) % ws;
            let recv_slot = (self.rank + ws - step - 1) % ws;
            send_tmp.copy_from_slice(&recv[send_slot * chunk..(send_slot + 1) * chunk]);
            let recv_slice = &mut recv[recv_slot * chunk..(recv_slot + 1) * chunk];

            std::thread::scope(|s| -> Result<()> {
                let send_ref: &[u8] = send_tmp;
                let h = s.spawn(move || {
                    let mut guard = next_mu.lock().expect("rdma next peer lock poisoned");
                    guard.send_bytes(send_ref, timeout)
                });
                let r_res = {
                    let mut guard = prev_mu.lock().expect("rdma prev peer lock poisoned");
                    guard.recv_bytes(recv_slice, timeout)
                };
                let w_res = h.join().map_err(|_| {
                    RdmaError::Protocol("rdma ring all_gather thread panicked".to_string())
                })?;
                w_res?;
                r_res?;
                Ok(())
            })?;
        }
        Ok(())
    }

    fn gather_to_rank0_bytes(&self, send: &[u8], recv_rank0: Option<&mut [u8]>) -> Result<()> {
        let ws = self.world_size;
        let chunk = send.len();
        if self.rank == 0 {
            let expected = chunk.checked_mul(ws).ok_or_else(|| {
                RdmaError::ShapeMismatch("gather_to_rank0_bytes output size overflow".to_string())
            })?;
            let recv = recv_rank0.ok_or_else(|| {
                RdmaError::ShapeMismatch(
                    "gather_to_rank0_bytes rank 0 requires Some(recv)".to_string(),
                )
            })?;
            if recv.len() != expected {
                return Err(RdmaError::ShapeMismatch(format!(
                    "gather_to_rank0_bytes recv.len()={} != send.len()*world_size={expected}",
                    recv.len()
                )));
            }
            if chunk == 0 {
                return Ok(());
            }
            recv[0..chunk].copy_from_slice(send);
            if ws == 1 {
                return Ok(());
            }
            if ws == 2 {
                let peer_mu = self.peer_mutex(1)?;
                let mut guard = peer_mu.lock().expect("rdma peer lock poisoned");
                return guard.recv_bytes(&mut recv[chunk..2 * chunk], self.op_timeout);
            }
            // Receive concurrently from peers 1..ws using multi-rail striped RDMA recv (zero bytes sent back).
            let timeout = self.op_timeout;
            std::thread::scope(|s| -> Result<()> {
                let mut handles = Vec::with_capacity(ws - 1);
                for (idx, slot) in recv[chunk..].chunks_exact_mut(chunk).enumerate() {
                    let peer = idx + 1;
                    let peer_mu = self.peer_mutex(peer)?;
                    handles.push(s.spawn(move || {
                        let mut guard = peer_mu.lock().expect("rdma peer lock poisoned");
                        guard.recv_bytes(slot, timeout)
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| {
                        RdmaError::Protocol("rdma gather_to_rank0 thread panicked".to_string())
                    })??;
                }
                Ok(())
            })
        } else {
            let _ = recv_rank0;
            if chunk == 0 || ws == 1 {
                return Ok(());
            }
            let peer_mu = self.peer_mutex(0)?;
            let mut guard = peer_mu.lock().expect("rdma peer lock poisoned");
            guard.send_bytes(send, self.op_timeout)
        }
    }

    fn exchange_peer_bytes(&self, peer: usize, send: &[u8], recv: &mut [u8]) -> Result<()> {
        if peer >= self.world_size {
            return Err(RdmaError::Protocol(format!(
                "exchange_peer_bytes peer {peer} out of range (world_size={})",
                self.world_size
            )));
        }
        if send.len() != recv.len() {
            return Err(RdmaError::ShapeMismatch(format!(
                "exchange_peer_bytes send.len()={} != recv.len()={}",
                send.len(),
                recv.len()
            )));
        }
        if peer == self.rank {
            recv.copy_from_slice(send);
            return Ok(());
        }
        if send.is_empty() {
            return Ok(());
        }
        let peer_mu = self.peer_mutex(peer)?;
        let mut guard = peer_mu.lock().expect("rdma peer lock poisoned");
        guard.exchange_bytes(send, recv, self.op_timeout)
    }

    fn all_reduce_sum_bf16(&self, data: &mut [u16]) -> Result<()> {
        if self.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        let mut scratch = self
            .scratch_u16
            .lock()
            .expect("rdma u16 scratch lock poisoned");
        if self.world_size == 2 {
            let peer = 1 - self.rank;
            if scratch.len() < data.len() {
                scratch.resize(data.len(), 0);
            }
            let remote = &mut scratch[..data.len()];
            self.exchange_peer_bytes(
                peer,
                bytemuck::cast_slice(data),
                bytemuck::cast_slice_mut(remote),
            )?;
            reduce::reduce_sum_bf16_in_place_pair(data, remote, self.rank == 0);
            return Ok(());
        }

        let n = data.len();
        let total = n.checked_mul(self.world_size).ok_or_else(|| {
            RdmaError::ShapeMismatch("all_reduce_sum_bf16 buffer size overflow".to_string())
        })?;
        if scratch.len() < total {
            scratch.resize(total, 0);
        }
        let gathered = &mut scratch[..total];
        self.all_gather_bytes(
            bytemuck::cast_slice(data),
            bytemuck::cast_slice_mut(gathered),
        )?;
        let slices: Vec<&[u16]> = (0..self.world_size)
            .map(|r| &gathered[r * n..(r + 1) * n])
            .collect();
        reduce::reduce_sum_bf16_ordered(&slices, data);
        Ok(())
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        if self.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        let mut scratch = self
            .scratch_f32
            .lock()
            .expect("rdma f32 scratch lock poisoned");
        if self.world_size == 2 {
            let peer = 1 - self.rank;
            if scratch.len() < data.len() {
                scratch.resize(data.len(), 0.0);
            }
            let remote = &mut scratch[..data.len()];
            self.exchange_peer_bytes(
                peer,
                bytemuck::cast_slice(data),
                bytemuck::cast_slice_mut(remote),
            )?;
            reduce::reduce_sum_f32_in_place_pair(data, remote, self.rank == 0);
            return Ok(());
        }

        let n = data.len();
        let total = n.checked_mul(self.world_size).ok_or_else(|| {
            RdmaError::ShapeMismatch("all_reduce_sum_f32 buffer size overflow".to_string())
        })?;
        if scratch.len() < total {
            scratch.resize(total, 0.0);
        }
        let gathered = &mut scratch[..total];
        self.all_gather_bytes(
            bytemuck::cast_slice(data),
            bytemuck::cast_slice_mut(gathered),
        )?;
        data.copy_from_slice(&gathered[..n]);
        for r in 1..self.world_size {
            reduce::sum_inplace_f32(data, &gathered[r * n..(r + 1) * n]);
        }
        Ok(())
    }

    fn all_reduce_max_f32(&self, data: &mut [f32]) -> Result<()> {
        if self.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        let mut scratch = self
            .scratch_f32
            .lock()
            .expect("rdma f32 scratch lock poisoned");
        if self.world_size == 2 {
            let peer = 1 - self.rank;
            if scratch.len() < data.len() {
                scratch.resize(data.len(), 0.0);
            }
            let remote = &mut scratch[..data.len()];
            self.exchange_peer_bytes(
                peer,
                bytemuck::cast_slice(data),
                bytemuck::cast_slice_mut(remote),
            )?;
            reduce::reduce_max_f32_in_place_pair(data, remote, self.rank == 0);
            return Ok(());
        }

        let n = data.len();
        let total = n.checked_mul(self.world_size).ok_or_else(|| {
            RdmaError::ShapeMismatch("all_reduce_max_f32 buffer size overflow".to_string())
        })?;
        if scratch.len() < total {
            scratch.resize(total, 0.0);
        }
        let gathered = &mut scratch[..total];
        self.all_gather_bytes(
            bytemuck::cast_slice(data),
            bytemuck::cast_slice_mut(gathered),
        )?;
        data.copy_from_slice(&gathered[..n]);
        for r in 1..self.world_size {
            reduce::reduce_max_f32_in_place_pair(data, &gathered[r * n..(r + 1) * n], true);
        }
        Ok(())
    }
}
