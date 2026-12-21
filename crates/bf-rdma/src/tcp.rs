//! High-throughput persistent full-duplex `TCP_NODELAY` collective backend (`TcpGroup`)
//! plus shared TCP rendezvous utilities used by both `TcpGroup` and `RdmaGroup`.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::reduce;
use crate::{ClusterConfig, CollectiveGroup, RdmaError, Result};

const MAX_RENDEZVOUS_FRAME_BYTES: usize = 16 * 1024 * 1024;
const BARRIER_MAGIC: u8 = 0xA5;

fn map_io_err(err: std::io::Error) -> RdmaError {
    match err.kind() {
        ErrorKind::UnexpectedEof | ErrorKind::ConnectionReset | ErrorKind::BrokenPipe => {
            RdmaError::Disconnected
        }
        ErrorKind::TimedOut | ErrorKind::WouldBlock => RdmaError::Timeout,
        _ => RdmaError::Io(err),
    }
}

fn write_exact(stream: &mut TcpStream, data: &[u8]) -> Result<()> {
    stream.write_all(data).map_err(map_io_err)
}

fn read_exact(stream: &mut TcpStream, buf: &mut [u8]) -> Result<()> {
    stream.read_exact(buf).map_err(map_io_err)
}

fn write_json_frame<T: Serialize>(stream: &mut TcpStream, msg: &T) -> Result<()> {
    let bytes = serde_json::to_vec(msg)
        .map_err(|e| RdmaError::Protocol(format!("failed to serialize rendezvous frame: {e}")))?;
    if bytes.len() > MAX_RENDEZVOUS_FRAME_BYTES {
        return Err(RdmaError::Protocol(format!(
            "rendezvous frame too large ({} bytes)",
            bytes.len()
        )));
    }
    let len = (bytes.len() as u32).to_le_bytes();
    write_exact(stream, &len)?;
    write_exact(stream, &bytes)?;
    Ok(())
}

fn read_json_frame<T: DeserializeOwned>(stream: &mut TcpStream) -> Result<T> {
    let mut len_buf = [0u8; 4];
    read_exact(stream, &mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_RENDEZVOUS_FRAME_BYTES {
        return Err(RdmaError::Protocol(format!(
            "incoming rendezvous frame too large ({len} bytes)"
        )));
    }
    let mut buf = vec![0u8; len];
    read_exact(stream, &mut buf)?;
    serde_json::from_slice(&buf)
        .map_err(|e| RdmaError::Protocol(format!("failed to deserialize rendezvous frame: {e}")))
}

fn connect_with_retry(addr: &str, deadline: Instant) -> Result<TcpStream> {
    let mut backoff = Duration::from_millis(10);
    loop {
        match TcpStream::connect(addr) {
            Ok(stream) => {
                stream.set_nodelay(true)?;
                return Ok(stream);
            }
            Err(err) => {
                if Instant::now() >= deadline {
                    tracing::warn!("TCP connect to {addr} timed out: {err}");
                    return Err(RdmaError::Timeout);
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                std::thread::sleep(backoff.min(remaining));
                backoff = (backoff * 2).min(Duration::from_millis(250));
            }
        }
    }
}

fn accept_with_deadline(listener: &TcpListener, deadline: Instant) -> Result<(TcpStream, SocketAddr)> {
    loop {
        match listener.accept() {
            Ok((stream, addr)) => {
                stream.set_nonblocking(false)?;
                stream.set_nodelay(true)?;
                return Ok((stream, addr));
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err(RdmaError::Timeout);
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                std::thread::sleep(Duration::from_millis(5).min(remaining));
            }
            Err(err) => return Err(RdmaError::Io(err)),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Envelope<T> {
    rank: usize,
    world_size: usize,
    payload: T,
}

/// Active TCP rendezvous session shared by [`RdmaGroup`] (for exchanging QP descriptors
/// and performing the post-RTS barrier) and [`TcpGroup`] bootstrap.
pub(crate) struct RendezvousSession {
    rank: usize,
    /// On Rank 0: open connections to ranks `1..world_size`.
    /// On Rank `1..world_size`: single open connection to Rank 0.
    streams: Vec<TcpStream>,
}

impl RendezvousSession {
    /// Performs an all-gather of `local_payload` across all ranks over `cfg.coordinator_addr`
    /// and keeps the rendezvous sockets open so the caller can execute [`Self::barrier_and_close`].
    pub(crate) fn exchange<T>(cfg: &ClusterConfig, local_payload: &T) -> Result<(Vec<T>, Self)>
    where
        T: Serialize + DeserializeOwned + Clone,
    {
        let timeout = Duration::from_secs(cfg.connect_timeout_secs.max(1));
        let deadline = Instant::now() + timeout;

        if cfg.world_size == 1 {
            return Ok((
                vec![local_payload.clone()],
                Self {
                    rank: 0,
                    streams: Vec::new(),
                },
            ));
        }

        if cfg.rank == 0 {
            let listener = TcpListener::bind(&cfg.coordinator_addr)?;
            listener.set_nonblocking(true)?;

            let mut gathered: Vec<Option<T>> = vec![None; cfg.world_size];
            gathered[0] = Some(local_payload.clone());

            let mut peer_streams: Vec<(usize, TcpStream)> = Vec::with_capacity(cfg.world_size - 1);
            for _ in 1..cfg.world_size {
                let (mut stream, _addr) = accept_with_deadline(&listener, deadline)?;
                let rem = deadline
                    .saturating_duration_since(Instant::now())
                    .max(Duration::from_millis(100));
                stream.set_read_timeout(Some(rem))?;
                stream.set_write_timeout(Some(rem))?;

                let env: Envelope<T> = read_json_frame(&mut stream)?;
                if env.world_size != cfg.world_size {
                    return Err(RdmaError::Protocol(format!(
                        "rendezvous world_size mismatch: rank {} reported {}, coordinator has {}",
                        env.rank, env.world_size, cfg.world_size
                    )));
                }
                if env.rank == 0 || env.rank >= cfg.world_size {
                    return Err(RdmaError::Protocol(format!(
                        "invalid rank {} in rendezvous (world_size={})",
                        env.rank, cfg.world_size
                    )));
                }
                if gathered[env.rank].is_some() {
                    return Err(RdmaError::Protocol(format!(
                        "duplicate rank {} connected during rendezvous",
                        env.rank
                    )));
                }
                gathered[env.rank] = Some(env.payload);
                peer_streams.push((env.rank, stream));
            }

            let all: Vec<T> = gathered
                .into_iter()
                .map(|opt| opt.expect("all ranks populated"))
                .collect();

            peer_streams.sort_by_key(|(r, _)| *r);
            let mut streams = Vec::with_capacity(peer_streams.len());
            for (_, mut stream) in peer_streams {
                write_json_frame(&mut stream, &all)?;
                streams.push(stream);
            }

            Ok((all, Self { rank: 0, streams }))
        } else {
            let mut stream = connect_with_retry(&cfg.coordinator_addr, deadline)?;
            let rem = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(100));
            stream.set_read_timeout(Some(rem))?;
            stream.set_write_timeout(Some(rem))?;

            let env = Envelope {
                rank: cfg.rank,
                world_size: cfg.world_size,
                payload: local_payload,
            };
            write_json_frame(&mut stream, &env)?;
            let all: Vec<T> = read_json_frame(&mut stream)?;
            if all.len() != cfg.world_size {
                return Err(RdmaError::Protocol(format!(
                    "rendezvous returned {} entries, expected {}",
                    all.len(),
                    cfg.world_size
                )));
            }

            Ok((
                all,
                Self {
                    rank: cfg.rank,
                    streams: vec![stream],
                },
            ))
        }
    }

    /// Executes a 1-byte TCP barrier across all ranks on the still-open rendezvous sockets,
    /// then drops the sockets cleanly.
    pub(crate) fn barrier_and_close(mut self) -> Result<()> {
        if self.streams.is_empty() {
            return Ok(());
        }
        if self.rank == 0 {
            for s in &mut self.streams {
                let mut byte = [0u8; 1];
                read_exact(s, &mut byte)?;
                if byte[0] != BARRIER_MAGIC {
                    return Err(RdmaError::Protocol(
                        "corrupt rendezvous barrier token from peer".to_string(),
                    ));
                }
            }
            for s in &mut self.streams {
                write_exact(s, &[BARRIER_MAGIC])?;
            }
        } else {
            let s = &mut self.streams[0];
            write_exact(s, &[BARRIER_MAGIC])?;
            let mut byte = [0u8; 1];
            read_exact(s, &mut byte)?;
            if byte[0] != BARRIER_MAGIC {
                return Err(RdmaError::Protocol(
                    "corrupt rendezvous barrier token from coordinator".to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct TcpHello {
    rank: usize,
    world_size: usize,
    listen_port: u16,
}

#[derive(Debug, Serialize, Deserialize)]
struct TcpWelcome {
    peer_addrs: Vec<String>,
}

struct PeerConn {
    writer: Mutex<TcpStream>,
    reader: Mutex<TcpStream>,
}

impl PeerConn {
    fn from_stream(stream: TcpStream) -> Result<Self> {
        stream.set_nodelay(true)?;
        stream.set_read_timeout(None)?;
        stream.set_write_timeout(None)?;
        let reader = stream.try_clone()?;
        Ok(Self {
            writer: Mutex::new(stream),
            reader: Mutex::new(reader),
        })
    }

    fn send_all(&self, data: &[u8]) -> Result<()> {
        let mut w = self.writer.lock().expect("tcp writer lock poisoned");
        write_exact(&mut w, data)
    }

    fn recv_all(&self, buf: &mut [u8]) -> Result<()> {
        let mut r = self.reader.lock().expect("tcp reader lock poisoned");
        read_exact(&mut r, buf)
    }

    /// Full-duplex simultaneous send+recv using two threads so large payloads
    /// (> OS socket buffer size) can NEVER deadlock.
    fn exchange(&self, send: &[u8], recv: &mut [u8]) -> Result<()> {
        std::thread::scope(|s| -> Result<()> {
            let writer_handle = s.spawn(|| self.send_all(send));
            let read_res = self.recv_all(recv);
            let write_res = writer_handle
                .join()
                .map_err(|_| RdmaError::Protocol("tcp writer thread panicked".to_string()))?;
            write_res?;
            read_res?;
            Ok(())
        })
    }
}

/// Persistent full-duplex `TCP_NODELAY` collective group.
pub struct TcpGroup {
    rank: usize,
    world_size: usize,
    peers: HashMap<usize, PeerConn>,
}

impl TcpGroup {
    /// Initializes a `TcpGroup` by running TCP rendezvous over `cfg.coordinator_addr`
    /// and establishing persistent full-duplex `TCP_NODELAY` connections to all peers.
    pub fn init(cfg: &ClusterConfig) -> Result<Self> {
        if cfg.world_size == 0 || cfg.rank >= cfg.world_size {
            return Err(RdmaError::Protocol(format!(
                "invalid rank {} / world_size {}",
                cfg.rank, cfg.world_size
            )));
        }

        if cfg.world_size == 1 {
            return Ok(Self {
                rank: 0,
                world_size: 1,
                peers: HashMap::new(),
            });
        }

        let timeout = Duration::from_secs(cfg.connect_timeout_secs.max(1));
        let deadline = Instant::now() + timeout;
        let mut peers: HashMap<usize, PeerConn> = HashMap::with_capacity(cfg.world_size - 1);

        if cfg.rank == 0 {
            let listener = TcpListener::bind(&cfg.coordinator_addr)?;
            listener.set_nonblocking(true)?;

            let mut peer_addrs = vec![String::new(); cfg.world_size];
            peer_addrs[0] = cfg.coordinator_addr.clone();
            let mut rank_streams: Vec<(usize, TcpStream)> = Vec::with_capacity(cfg.world_size - 1);

            for _ in 1..cfg.world_size {
                let (mut stream, remote_addr) = accept_with_deadline(&listener, deadline)?;
                let rem = deadline
                    .saturating_duration_since(Instant::now())
                    .max(Duration::from_millis(100));
                stream.set_read_timeout(Some(rem))?;
                stream.set_write_timeout(Some(rem))?;

                let hello: TcpHello = read_json_frame(&mut stream)?;
                if hello.world_size != cfg.world_size {
                    return Err(RdmaError::Protocol(format!(
                        "tcp hello world_size mismatch: rank {} reported {}, coordinator has {}",
                        hello.rank, hello.world_size, cfg.world_size
                    )));
                }
                if hello.rank == 0 || hello.rank >= cfg.world_size {
                    return Err(RdmaError::Protocol(format!(
                        "invalid peer rank {} in tcp handshake",
                        hello.rank
                    )));
                }
                if !peer_addrs[hello.rank].is_empty() {
                    return Err(RdmaError::Protocol(format!(
                        "duplicate rank {} in tcp handshake",
                        hello.rank
                    )));
                }
                let advertised = SocketAddr::new(remote_addr.ip(), hello.listen_port);
                peer_addrs[hello.rank] = advertised.to_string();
                rank_streams.push((hello.rank, stream));
            }

            let welcome = TcpWelcome { peer_addrs };
            for (peer_rank, mut stream) in rank_streams {
                write_json_frame(&mut stream, &welcome)?;
                peers.insert(peer_rank, PeerConn::from_stream(stream)?);
            }
        } else {
            // For world_size > 2, open a local listener so lower-ranked non-zero peers can connect.
            let mut peer_listener: Option<TcpListener> = None;
            let listen_port = if cfg.world_size > 2 {
                let bind_ip: IpAddr = cfg
                    .coordinator_addr
                    .parse::<SocketAddr>()
                    .map(|sa| {
                        if sa.ip().is_loopback() {
                            sa.ip()
                        } else {
                            IpAddr::from([0, 0, 0, 0])
                        }
                    })
                    .unwrap_or_else(|_| IpAddr::from([0, 0, 0, 0]));
                let l = TcpListener::bind(SocketAddr::new(bind_ip, 0))?;
                let port = l.local_addr()?.port();
                l.set_nonblocking(true)?;
                peer_listener = Some(l);
                port
            } else {
                0
            };

            let mut coord = connect_with_retry(&cfg.coordinator_addr, deadline)?;
            let rem = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(100));
            coord.set_read_timeout(Some(rem))?;
            coord.set_write_timeout(Some(rem))?;

            let hello = TcpHello {
                rank: cfg.rank,
                world_size: cfg.world_size,
                listen_port,
            };
            write_json_frame(&mut coord, &hello)?;
            let welcome: TcpWelcome = read_json_frame(&mut coord)?;
            if welcome.peer_addrs.len() != cfg.world_size {
                return Err(RdmaError::Protocol(format!(
                    "tcp welcome had {} peer addresses, expected {}",
                    welcome.peer_addrs.len(),
                    cfg.world_size
                )));
            }

            peers.insert(0, PeerConn::from_stream(coord)?);

            // Establish full mesh for non-zero pairs (a < b):
            // Rank `a` connects to Rank `b`; Rank `b` accepts from `1..b`.
            if cfg.world_size > 2 {
                let listener = peer_listener.expect("listener created for world_size > 2");
                let num_accepts = cfg.rank - 1;
                let connect_targets: Vec<(usize, String)> = ((cfg.rank + 1)..cfg.world_size)
                    .map(|target| (target, welcome.peer_addrs[target].clone()))
                    .collect();

                let my_rank = cfg.rank;
                let (accepted, connected) = std::thread::scope(
                    |s| -> Result<(Vec<(usize, TcpStream)>, Vec<(usize, TcpStream)>)> {
                        let accept_handle = s.spawn(|| -> Result<Vec<(usize, TcpStream)>> {
                            let mut out = Vec::with_capacity(num_accepts);
                            for _ in 0..num_accepts {
                                let (mut stream, _) = accept_with_deadline(&listener, deadline)?;
                                let rem = deadline
                                    .saturating_duration_since(Instant::now())
                                    .max(Duration::from_millis(100));
                                stream.set_read_timeout(Some(rem))?;
                                let mut rank_buf = [0u8; 8];
                                read_exact(&mut stream, &mut rank_buf)?;
                                let peer_rank = u64::from_le_bytes(rank_buf) as usize;
                                out.push((peer_rank, stream));
                            }
                            Ok(out)
                        });

                        let mut out_conn = Vec::with_capacity(connect_targets.len());
                        for (target_rank, target_addr) in connect_targets {
                            let mut stream = connect_with_retry(&target_addr, deadline)?;
                            write_exact(&mut stream, &(my_rank as u64).to_le_bytes())?;
                            out_conn.push((target_rank, stream));
                        }

                        let acc = accept_handle.join().map_err(|_| {
                            RdmaError::Protocol("tcp mesh accept thread panicked".to_string())
                        })??;
                        Ok((acc, out_conn))
                    },
                )?;

                for (peer_rank, stream) in accepted {
                    peers.insert(peer_rank, PeerConn::from_stream(stream)?);
                }
                for (peer_rank, stream) in connected {
                    peers.insert(peer_rank, PeerConn::from_stream(stream)?);
                }
            }
        }

        let group = Self {
            rank: cfg.rank,
            world_size: cfg.world_size,
            peers,
        };
        group.barrier()?;
        Ok(group)
    }

    fn peer_conn(&self, peer: usize) -> Result<&PeerConn> {
        self.peers.get(&peer).ok_or_else(|| {
            RdmaError::Protocol(format!(
                "no TCP connection for peer {peer} (rank={}, world_size={})",
                self.rank, self.world_size
            ))
        })
    }
}

impl CollectiveGroup for TcpGroup {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn backend_name(&self) -> &'static str {
        "tcp"
    }

    fn num_rails(&self) -> usize {
        1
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
                return Err(RdmaError::Protocol("corrupt barrier token".to_string()));
            }
            return Ok(());
        }

        let send = [BARRIER_MAGIC];
        let mut recv = vec![0u8; self.world_size];
        self.all_gather_bytes(&send, &mut recv)?;
        if recv.iter().any(|&b| b != BARRIER_MAGIC) {
            return Err(RdmaError::Protocol("corrupt barrier token".to_string()));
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
                    let conn = self.peer_conn(peer)?;
                    let slice: &[u8] = buf;
                    handles.push(s.spawn(move || conn.send_all(slice)));
                }
                for h in handles {
                    h.join().map_err(|_| {
                        RdmaError::Protocol("tcp broadcast thread panicked".to_string())
                    })??;
                }
                Ok(())
            })
        } else {
            self.peer_conn(root)?.recv_all(buf)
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

        // Bandwidth-optimal deadlock-free ring all-gather for N > 2 ranks.
        let next_rank = (self.rank + 1) % ws;
        let prev_rank = (self.rank + ws - 1) % ws;
        let next_conn = self.peer_conn(next_rank)?;
        let prev_conn = self.peer_conn(prev_rank)?;
        let mut send_tmp = vec![0u8; chunk];

        for step in 0..(ws - 1) {
            let send_slot = (self.rank + ws - step) % ws;
            let recv_slot = (self.rank + ws - step - 1) % ws;
            send_tmp.copy_from_slice(&recv[send_slot * chunk..(send_slot + 1) * chunk]);
            let recv_slice = &mut recv[recv_slot * chunk..(recv_slot + 1) * chunk];

            std::thread::scope(|s| -> Result<()> {
                let send_ref: &[u8] = &send_tmp;
                let h = s.spawn(move || next_conn.send_all(send_ref));
                let r_res = prev_conn.recv_all(recv_slice);
                let w_res = h.join().map_err(|_| {
                    RdmaError::Protocol("tcp ring all_gather thread panicked".to_string())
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
                return self.peer_conn(1)?.recv_all(&mut recv[chunk..2 * chunk]);
            }
            // Receive concurrently from peers 1..ws into slots 1..ws (zero bytes sent back).
            std::thread::scope(|s| -> Result<()> {
                let mut handles = Vec::with_capacity(ws - 1);
                for (idx, slot) in recv[chunk..].chunks_exact_mut(chunk).enumerate() {
                    let peer = idx + 1;
                    let conn = self.peer_conn(peer)?;
                    handles.push(s.spawn(move || conn.recv_all(slot)));
                }
                for h in handles {
                    h.join().map_err(|_| {
                        RdmaError::Protocol("tcp gather_to_rank0 thread panicked".to_string())
                    })??;
                }
                Ok(())
            })
        } else {
            let _ = recv_rank0;
            if chunk == 0 || ws == 1 {
                return Ok(());
            }
            self.peer_conn(0)?.send_all(send)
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
        self.peer_conn(peer)?.exchange(send, recv)
    }

    fn all_reduce_sum_bf16(&self, data: &mut [u16]) -> Result<()> {
        if self.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        if self.world_size == 2 {
            let peer = 1 - self.rank;
            let mut remote = vec![0u16; data.len()];
            self.exchange_peer_bytes(
                peer,
                bytemuck::cast_slice(data),
                bytemuck::cast_slice_mut(&mut remote),
            )?;
            reduce::reduce_sum_bf16_in_place_pair(data, &remote, self.rank == 0);
            return Ok(());
        }

        let n = data.len();
        let mut gathered = vec![0u16; n * self.world_size];
        self.all_gather_bytes(
            bytemuck::cast_slice(data),
            bytemuck::cast_slice_mut(&mut gathered),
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
        if self.world_size == 2 {
            let peer = 1 - self.rank;
            let mut remote = vec![0.0f32; data.len()];
            self.exchange_peer_bytes(
                peer,
                bytemuck::cast_slice(data),
                bytemuck::cast_slice_mut(&mut remote),
            )?;
            reduce::reduce_sum_f32_in_place_pair(data, &remote, self.rank == 0);
            return Ok(());
        }

        let n = data.len();
        let mut gathered = vec![0.0f32; n * self.world_size];
        self.all_gather_bytes(
            bytemuck::cast_slice(data),
            bytemuck::cast_slice_mut(&mut gathered),
        )?;
        let slices: Vec<&[f32]> = (0..self.world_size)
            .map(|r| &gathered[r * n..(r + 1) * n])
            .collect();
        reduce::reduce_sum_f32_ordered(&slices, data);
        Ok(())
    }

    fn all_reduce_max_f32(&self, data: &mut [f32]) -> Result<()> {
        if self.world_size <= 1 || data.is_empty() {
            return Ok(());
        }
        if self.world_size == 2 {
            let peer = 1 - self.rank;
            let mut remote = vec![0.0f32; data.len()];
            self.exchange_peer_bytes(
                peer,
                bytemuck::cast_slice(data),
                bytemuck::cast_slice_mut(&mut remote),
            )?;
            reduce::reduce_max_f32_in_place_pair(data, &remote, self.rank == 0);
            return Ok(());
        }

        let n = data.len();
        let mut gathered = vec![0.0f32; n * self.world_size];
        self.all_gather_bytes(
            bytemuck::cast_slice(data),
            bytemuck::cast_slice_mut(&mut gathered),
        )?;
        let slices: Vec<&[f32]> = (0..self.world_size)
            .map(|r| &gathered[r * n..(r + 1) * n])
            .collect();
        reduce::reduce_max_f32_ordered(&slices, data);
        Ok(())
    }
}
