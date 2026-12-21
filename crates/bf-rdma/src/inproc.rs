//! Zero-network in-process multi-thread collective group (`InProcessGroup`).
//!
//! Designed for deterministic 2-rank / N-rank numerical parity testing in `cargo test`.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};

use crate::reduce;
use crate::{CollectiveGroup, RdmaError, Result};

enum SlotData {
    Empty,
    Bytes(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

struct CollectiveState {
    generation: u64,
    ready_gen: u64,
    arrived: usize,
    departed: usize,
    slots: Vec<Arc<SlotData>>,
}

struct P2pState {
    /// Directed edge mailbox `(from_rank, to_rank) -> payload`.
    mailboxes: HashMap<(usize, usize), Vec<u8>>,
}

struct InProcShared {
    world_size: usize,
    collective_mu: Mutex<CollectiveState>,
    collective_cv: Condvar,
    p2p_mu: Mutex<P2pState>,
    p2p_cv: Condvar,
}

/// Shared-memory in-process implementation of [`CollectiveGroup`].
#[derive(Clone)]
pub struct InProcessGroup {
    rank: usize,
    shared: Arc<InProcShared>,
}

impl InProcessGroup {
    /// Creates a 2-rank in-process collective group, returning `(rank0, rank1)`.
    pub fn pair() -> (Self, Self) {
        let mut world = Self::world(2);
        let rank1 = world.pop().expect("rank 1");
        let rank0 = world.pop().expect("rank 0");
        (rank0, rank1)
    }

    /// Creates an `N`-rank in-process collective group (`world_size >= 1`).
    pub fn world(world_size: usize) -> Vec<Self> {
        assert!(world_size >= 1, "world_size must be >= 1");
        let empty = Arc::new(SlotData::Empty);
        let shared = Arc::new(InProcShared {
            world_size,
            collective_mu: Mutex::new(CollectiveState {
                generation: 1,
                ready_gen: 0,
                arrived: 0,
                departed: 0,
                slots: vec![empty; world_size],
            }),
            collective_cv: Condvar::new(),
            p2p_mu: Mutex::new(P2pState {
                mailboxes: HashMap::new(),
            }),
            p2p_cv: Condvar::new(),
        });

        (0..world_size)
            .map(|rank| Self {
                rank,
                shared: Arc::clone(&shared),
            })
            .collect()
    }

    /// Two-phase generation-counted barrier that publishes `payload` from this rank
    /// and returns an immutable snapshot of all ranks' payloads.
    fn sync_publish(&self, payload: SlotData) -> Vec<Arc<SlotData>> {
        let mut st = self
            .shared
            .collective_mu
            .lock()
            .expect("inproc collective lock poisoned");
        let my_gen = st.generation;

        st.slots[self.rank] = Arc::new(payload);
        st.arrived += 1;

        if st.arrived == self.shared.world_size {
            st.ready_gen = my_gen;
            self.shared.collective_cv.notify_all();
        } else {
            while st.ready_gen < my_gen {
                st = self
                    .shared
                    .collective_cv
                    .wait(st)
                    .expect("inproc collective wait poisoned");
            }
        }

        let snapshot = st.slots.clone();
        st.departed += 1;

        if st.departed == self.shared.world_size {
            let empty = Arc::new(SlotData::Empty);
            for slot in &mut st.slots {
                *slot = Arc::clone(&empty);
            }
            st.arrived = 0;
            st.departed = 0;
            st.generation += 1;
            self.shared.collective_cv.notify_all();
        } else {
            while st.generation == my_gen {
                st = self
                    .shared
                    .collective_cv
                    .wait(st)
                    .expect("inproc collective leave wait poisoned");
            }
        }

        snapshot
    }
}

impl CollectiveGroup for InProcessGroup {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.shared.world_size
    }

    fn backend_name(&self) -> &'static str {
        "inproc"
    }

    fn num_rails(&self) -> usize {
        1
    }

    fn barrier(&self) -> Result<()> {
        if self.shared.world_size <= 1 {
            return Ok(());
        }
        let _ = self.sync_publish(SlotData::Empty);
        Ok(())
    }

    fn broadcast_bytes(&self, buf: &mut [u8], root: usize) -> Result<()> {
        if root >= self.shared.world_size {
            return Err(RdmaError::Protocol(format!(
                "broadcast root {root} out of range (world_size={})",
                self.shared.world_size
            )));
        }
        if self.shared.world_size <= 1 {
            return Ok(());
        }

        let payload = if self.rank == root {
            SlotData::Bytes(buf.to_vec())
        } else {
            SlotData::Empty
        };
        let snapshot = self.sync_publish(payload);

        match snapshot[root].as_ref() {
            SlotData::Bytes(src) => {
                if src.len() != buf.len() {
                    return Err(RdmaError::ShapeMismatch(format!(
                        "broadcast_bytes length mismatch: root sent {} bytes, rank {} expected {}",
                        src.len(),
                        self.rank,
                        buf.len()
                    )));
                }
                if self.rank != root {
                    buf.copy_from_slice(src);
                }
                Ok(())
            }
            _ => Err(RdmaError::Protocol(
                "broadcast_bytes protocol mismatch across ranks".to_string(),
            )),
        }
    }

    fn all_gather_bytes(&self, send: &[u8], recv: &mut [u8]) -> Result<()> {
        let ws = self.shared.world_size;
        let expected = send.len().checked_mul(ws).ok_or_else(|| {
            RdmaError::ShapeMismatch("all_gather_bytes output size overflow".to_string())
        })?;
        if recv.len() != expected {
            return Err(RdmaError::ShapeMismatch(format!(
                "all_gather_bytes recv.len()={} != send.len()*world_size={expected}",
                recv.len()
            )));
        }
        if ws == 1 {
            recv.copy_from_slice(send);
            return Ok(());
        }

        let snapshot = self.sync_publish(SlotData::Bytes(send.to_vec()));
        let chunk = send.len();
        for (r, slot) in snapshot.iter().enumerate() {
            match slot.as_ref() {
                SlotData::Bytes(src) => {
                    if src.len() != chunk {
                        return Err(RdmaError::ShapeMismatch(format!(
                            "all_gather_bytes rank {r} sent {} bytes, expected {chunk}",
                            src.len()
                        )));
                    }
                    recv[r * chunk..(r + 1) * chunk].copy_from_slice(src);
                }
                _ => {
                    return Err(RdmaError::Protocol(
                        "all_gather_bytes protocol mismatch across ranks".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn gather_to_rank0_bytes(&self, send: &[u8], recv_rank0: Option<&mut [u8]>) -> Result<()> {
        let ws = self.shared.world_size;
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
            // Rank 0 publishes Empty (zero bytes sent back to workers) and receives slots 1..ws.
            let snapshot = self.sync_publish(SlotData::Empty);
            for (r, slot) in snapshot.iter().enumerate().skip(1) {
                match slot.as_ref() {
                    SlotData::Bytes(src) => {
                        if src.len() != chunk {
                            return Err(RdmaError::ShapeMismatch(format!(
                                "gather_to_rank0_bytes rank {r} sent {} bytes, expected {chunk}",
                                src.len()
                            )));
                        }
                        recv[r * chunk..(r + 1) * chunk].copy_from_slice(src);
                    }
                    _ => {
                        return Err(RdmaError::Protocol(
                            "gather_to_rank0_bytes protocol mismatch across ranks".to_string(),
                        ));
                    }
                }
            }
            Ok(())
        } else {
            let _ = recv_rank0;
            if chunk == 0 || ws == 1 {
                return Ok(());
            }
            let _ = self.sync_publish(SlotData::Bytes(send.to_vec()));
            Ok(())
        }
    }

    fn exchange_peer_bytes(&self, peer: usize, send: &[u8], recv: &mut [u8]) -> Result<()> {
        if peer >= self.shared.world_size {
            return Err(RdmaError::Protocol(format!(
                "exchange_peer_bytes peer {peer} out of range (world_size={})",
                self.shared.world_size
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

        let incoming = {
            let mut st = self
                .shared
                .p2p_mu
                .lock()
                .expect("inproc p2p lock poisoned");
            while st.mailboxes.contains_key(&(self.rank, peer)) {
                st = self
                    .shared
                    .p2p_cv
                    .wait(st)
                    .expect("inproc p2p wait poisoned");
            }
            st.mailboxes.insert((self.rank, peer), send.to_vec());
            self.shared.p2p_cv.notify_all();

            loop {
                if let Some(bytes) = st.mailboxes.remove(&(peer, self.rank)) {
                    self.shared.p2p_cv.notify_all();
                    break bytes;
                }
                st = self
                    .shared
                    .p2p_cv
                    .wait(st)
                    .expect("inproc p2p wait poisoned");
            }
        };

        if incoming.len() != recv.len() {
            return Err(RdmaError::ShapeMismatch(format!(
                "exchange_peer_bytes peer {peer} sent {} bytes, expected {}",
                incoming.len(),
                recv.len()
            )));
        }
        recv.copy_from_slice(&incoming);
        Ok(())
    }

    fn all_reduce_sum_bf16(&self, data: &mut [u16]) -> Result<()> {
        if self.shared.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        let snapshot = self.sync_publish(SlotData::U16(data.to_vec()));
        let mut slices = Vec::with_capacity(self.shared.world_size);
        for (r, slot) in snapshot.iter().enumerate() {
            match slot.as_ref() {
                SlotData::U16(v) => {
                    if v.len() != data.len() {
                        return Err(RdmaError::ShapeMismatch(format!(
                            "all_reduce_sum_bf16 rank {r} len {} != {}",
                            v.len(),
                            data.len()
                        )));
                    }
                    slices.push(v.as_slice());
                }
                _ => {
                    return Err(RdmaError::Protocol(
                        "all_reduce_sum_bf16 protocol mismatch across ranks".to_string(),
                    ));
                }
            }
        }
        reduce::reduce_sum_bf16_ordered(&slices, data);
        Ok(())
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        if self.shared.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        let snapshot = self.sync_publish(SlotData::F32(data.to_vec()));
        let mut slices = Vec::with_capacity(self.shared.world_size);
        for (r, slot) in snapshot.iter().enumerate() {
            match slot.as_ref() {
                SlotData::F32(v) => {
                    if v.len() != data.len() {
                        return Err(RdmaError::ShapeMismatch(format!(
                            "all_reduce_sum_f32 rank {r} len {} != {}",
                            v.len(),
                            data.len()
                        )));
                    }
                    slices.push(v.as_slice());
                }
                _ => {
                    return Err(RdmaError::Protocol(
                        "all_reduce_sum_f32 protocol mismatch across ranks".to_string(),
                    ));
                }
            }
        }
        reduce::reduce_sum_f32_ordered(&slices, data);
        Ok(())
    }

    fn all_reduce_max_f32(&self, data: &mut [f32]) -> Result<()> {
        if self.shared.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        let snapshot = self.sync_publish(SlotData::F32(data.to_vec()));
        let mut slices = Vec::with_capacity(self.shared.world_size);
        for (r, slot) in snapshot.iter().enumerate() {
            match slot.as_ref() {
                SlotData::F32(v) => {
                    if v.len() != data.len() {
                        return Err(RdmaError::ShapeMismatch(format!(
                            "all_reduce_max_f32 rank {r} len {} != {}",
                            v.len(),
                            data.len()
                        )));
                    }
                    slices.push(v.as_slice());
                }
                _ => {
                    return Err(RdmaError::Protocol(
                        "all_reduce_max_f32 protocol mismatch across ranks".to_string(),
                    ));
                }
            }
        }
        reduce::reduce_max_f32_ordered(&slices, data);
        Ok(())
    }
}
