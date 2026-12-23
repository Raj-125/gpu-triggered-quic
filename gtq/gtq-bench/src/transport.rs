//! Protocol halves of the RR engine (see `rr.rs`): UDP and QUIC.
//!
//! A [`Transport`] owns the connected UDP socket and the protocol state. The
//! engine owns the GPU, the ring, the send slots and timing. The transport
//! only (a) writes the single datagram carrying request `seq` into a slot
//! (untimed), (b) recognises the matching response (timed, non-blocking) and
//! (c) stops the peer.
//!
//! QUIC policy (identical in every mode): the request packet is built with
//! whatever ACK/control frames quiche has pending (piggybacking; or, with
//! `quic_flush_first`, those go out first in separate datagrams). Any other
//! datagram (handshake, leftovers, retransmissions) is sent by the driver
//! thread with `send(2)` during `prepare` (untimed) or when a loss timer fires. Each request datagram is produced by quiche exactly once
//! (one fresh packet number) and triggered exactly once by the GPU or relay;
//! it is never replayed. A packet the GPU declines to send (checksum
//! mismatch) is simply lost from quiche's point of view and retransmitted by
//! quiche's own loss recovery in a new packet.
use std::{
    fmt,
    io::{self, BufRead, BufReader, ErrorKind},
    net::{SocketAddr, UdpSocket},
    os::fd::{AsRawFd, RawFd},
    path::Path,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

use gtq_recv::{quic_config, QuicCounters, MAX_DATAGRAM};
use gtq_wire::{Kind, RecvStats, Status, STOP_SEQ};

use crate::rr::{Peer, Proto, RrConfig};

pub trait Transport {
    fn fd(&self) -> RawFd;
    /// Untimed: write the one datagram carrying request `seq` into `slot`;
    /// return its length.
    fn prepare(&mut self, seq: u64, slot: &mut [u8]) -> io::Result<usize>;
    /// Timed, non-blocking: `Some(status_ok)` once the response to `seq` arrived.
    fn poll_response(&mut self, seq: u64) -> io::Result<Option<bool>>;
    /// Responses that did not match the outstanding request.
    fn stale_responses(&self) -> u64;
    /// Stop the peer and collect its statistics.
    fn finish(self: Box<Self>) -> io::Result<PeerReport>;
}

pub struct PeerReport {
    pub receiver: Option<RecvStats>,
    pub quic: Option<QuicReport>,
}

/// QUIC transport statistics of one run (losses/retransmissions are allowed
/// by the protocol but reported).
#[derive(Debug, Clone, Default)]
pub struct QuicReport {
    pub client: QuicCounters,
    pub server: Option<QuicCounters>,
    /// Datagrams the driver sent on the CPU path (ACKs, control, retransmits).
    pub cpu_datagrams: u64,
    /// ... of which were produced right after a request packet (leftovers).
    pub after_request: u64,
    /// Request datagrams whose quiche pacing time lay in the future.
    pub pacing_ahead: u64,
    /// Loss/idle timers fired while a request was outstanding.
    pub timer_fires: u64,
}

impl fmt::Display for QuicReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "QUIC: client sent {} recv {} lost {} retrans {}",
            self.client.sent, self.client.recv, self.client.lost, self.client.retrans
        )?;
        if let Some(s) = &self.server {
            write!(f, " | server sent {} recv {} lost {} retrans {}", s.sent, s.recv, s.lost, s.retrans)?;
        }
        write!(
            f,
            " | CPU-path datagrams {} ({} right after a request), pacing-ahead {}, timer fires {}",
            self.cpu_datagrams, self.after_request, self.pacing_ahead, self.timer_fires
        )
    }
}

// peer

/// What an in-process receiver thread returns.
type PeerResult = io::Result<(RecvStats, Option<QuicCounters>)>;

/// What the receiver must do (derived from an RR or stream configuration).
pub(crate) struct RecvSpec<'a> {
    pub peer: &'a Peer,
    pub proto: Proto,
    pub len: usize,
    pub certs: &'a Path,
    /// Reply after every K datagrams (1 = request/response; K > 1 = stream ACKs).
    pub ack_every: u32,
    /// Datagrams per receive syscall (1 = recvfrom, > 1 = recvmmsg).
    pub recv_batch: u32,
    /// UDP GRO receive (coalesced datagrams, split by segment size).
    pub gro: bool,
}

/// The receiver: a spawned `gtq-recv` process, an in-process thread, or an
/// external address.
pub(crate) struct Receiver {
    pub(crate) addr: SocketAddr,
    child: Option<(Child, BufReader<std::process::ChildStdout>)>,
    thread: Option<std::thread::JoinHandle<PeerResult>>,
}

impl Receiver {
    fn start(cfg: &RrConfig) -> io::Result<Self> {
        Receiver::start_spec(&RecvSpec {
            peer: &cfg.peer,
            proto: cfg.proto,
            len: cfg.payload as usize,
            certs: &cfg.certs,
            ack_every: 1,
            recv_batch: 1,
            gro: false,
        })
    }

    pub(crate) fn start_spec(spec: &RecvSpec) -> io::Result<Self> {
        let len = spec.len;
        let ack_every = spec.ack_every;
        let recv_batch = spec.recv_batch;
        let gro = spec.gro;
        match spec.peer {
            Peer::Addr(a) => Ok(Receiver { addr: *a, child: None, thread: None }),
            Peer::InProcess => {
                let sock = UdpSocket::bind("127.0.0.1:0")?;
                let addr = sock.local_addr()?;
                let (proto, certs) = (spec.proto, spec.certs.to_path_buf());
                let h = std::thread::spawn(move || match proto {
                    Proto::Udp => gtq_wire::serve_udp(&sock, len, false).map(|s| (s, None)),
                    Proto::Gen => {
                        let o = gtq_wire::ServeOpts { kind: Kind::Gen, len, spin: false, ack_every, recv_batch, gro };
                        gtq_wire::serve_udp_with(&sock, &o).map(|s| (s, None))
                    }
                    Proto::Quic => gtq_recv::serve_quic(&sock, &certs, len, false).map(|(s, q)| (s, Some(q))),
                });
                Ok(Receiver { addr, child: None, thread: Some(h) })
            }
            Peer::Spawn { exe, cpu, spin } => {
                let mut cmd = Command::new(exe);
                match spec.proto {
                    Proto::Gen => cmd.args([
                        "udp",
                        "--kind",
                        "gen",
                        "--ack-every",
                        &ack_every.to_string(),
                        "--recv-batch",
                        &recv_batch.to_string(),
                    ]),
                    p => cmd.arg(p.name()),
                };
                if gro {
                    cmd.arg("--gro");
                }
                cmd.args(["--len", &len.to_string()]);
                if spec.proto == Proto::Quic {
                    cmd.arg("--certs").arg(spec.certs);
                }
                if let Some(c) = cpu {
                    cmd.args(["--cpu", &c.to_string()]);
                }
                if *spin {
                    cmd.arg("--spin");
                }
                let mut child = cmd.stdout(Stdio::piped()).spawn()?;
                let mut out = BufReader::new(child.stdout.take().unwrap());
                let mut line = String::new();
                out.read_line(&mut line)?;
                let addr = line
                    .trim()
                    .strip_prefix("LISTEN ")
                    .and_then(|a| a.parse().ok())
                    .ok_or_else(|| io::Error::other(format!("bad receiver banner: {line:?}")))?;
                Ok(Receiver { addr, child: Some((child, out)), thread: None })
            }
        }
    }

    /// Wait for the peer to finish (after the STOP request) and collect stats.
    pub(crate) fn collect(mut self) -> io::Result<(Option<RecvStats>, Option<QuicCounters>)> {
        if let Some(h) = self.thread.take() {
            let (s, q) = h.join().map_err(|_| io::Error::other("receiver thread panicked"))??;
            return Ok((Some(s), q));
        }
        if let Some((mut child, mut out)) = self.child.take() {
            let (mut stats, mut q) = (None, None);
            for line in (&mut out).lines() {
                let line = line?;
                if let Some(s) = RecvStats::parse(&line) {
                    stats = Some(s);
                } else if let Some(c) = QuicCounters::parse(&line) {
                    q = Some(c);
                }
            }
            child.wait()?;
            return Ok((stats, q));
        }
        Ok((None, None))
    }
}

impl Drop for Receiver {
    /// A spawned receiver still running here means the run failed before
    /// STOP: kill it rather than leave a spinning orphan behind.
    fn drop(&mut self) {
        if let Some((child, _)) = self.child.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub(crate) fn stop_request() -> [u8; 16] {
    let mut stop = [0u8; 16];
    stop[..8].copy_from_slice(&STOP_SEQ.to_le_bytes());
    stop
}

// udp

pub struct UdpTransport {
    sock: UdpSocket,
    recv: Receiver,
    len: usize,
    /// GPU-generated payloads (M5): the CPU never writes the datagram.
    gen: bool,
    stale: u64,
    rbuf: [u8; 64],
}

impl UdpTransport {
    pub fn start(cfg: &RrConfig) -> io::Result<Self> {
        let recv = Receiver::start(cfg)?;
        let sock = UdpSocket::bind("127.0.0.1:0")?;
        sock.connect(recv.addr)?;
        sock.set_nonblocking(true)?;
        Ok(UdpTransport { sock, recv, len: cfg.payload as usize, gen: cfg.proto == Proto::Gen, stale: 0, rbuf: [0; 64] })
    }
}

impl Transport for UdpTransport {
    fn fd(&self) -> RawFd {
        self.sock.as_raw_fd()
    }
    fn prepare(&mut self, seq: u64, slot: &mut [u8]) -> io::Result<usize> {
        if !self.gen {
            gtq_wire::fill_request(&mut slot[..self.len], seq);
        } // gen: the GPU writes the payload; the slot still holds poison
        Ok(self.len)
    }
    fn poll_response(&mut self, seq: u64) -> io::Result<Option<bool>> {
        match self.sock.recv(&mut self.rbuf) {
            Ok(n) => match gtq_wire::decode_response(&self.rbuf[..n]) {
                Some((rs, st, _)) if rs == seq => Ok(Some(Status::from_u32(st) == Some(Status::Ok))),
                _ => {
                    self.stale += 1;
                    Ok(None)
                }
            },
            Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(e),
        }
    }
    fn stale_responses(&self) -> u64 {
        self.stale
    }
    fn finish(self: Box<Self>) -> io::Result<PeerReport> {
        self.sock.send(&stop_request())?;
        let (receiver, _) = self.recv.collect()?;
        Ok(PeerReport { receiver, quic: None })
    }
}

// quic

pub struct QuicTransport {
    sock: UdpSocket,
    recv: Receiver,
    conn: quiche::Connection,
    local: SocketAddr,
    peer: SocketAddr,
    len: usize,
    buf: Vec<u8>,
    out: Vec<u8>,
    resp: Vec<u8>,
    stale: u64,
    next_sid: u64,
    flush_first: bool,
    report: QuicReport,
}

fn qerr(e: quiche::Error) -> io::Error {
    io::Error::other(format!("quiche: {e}"))
}

fn stream_of(seq: u64) -> u64 {
    seq * 4 // client-initiated bidirectional streams
}

impl QuicTransport {
    /// Spawn the peer, connect and complete the handshake (untimed).
    pub fn start(cfg: &RrConfig, total: u64) -> io::Result<Self> {
        let recv = Receiver::start(cfg)?;
        let sock = UdpSocket::bind("127.0.0.1:0")?;
        sock.connect(recv.addr)?;
        sock.set_nonblocking(true)?;
        let (local, peer) = (sock.local_addr()?, recv.addr);
        let mut qcfg = quic_config(false, Path::new(""), total + 16).map_err(qerr)?;
        let scid = quiche::ConnectionId::from_ref(&[0xc1; quiche::MAX_CONN_ID_LEN]);
        let conn = quiche::connect(Some("localhost"), &scid, local, peer, &mut qcfg).map_err(qerr)?;
        let mut t = QuicTransport {
            sock,
            recv,
            conn,
            local,
            peer,
            len: cfg.payload as usize,
            buf: vec![0; 65536],
            out: vec![0; MAX_DATAGRAM],
            resp: Vec::with_capacity(32),
            stale: 0,
            next_sid: 0,
            flush_first: cfg.quic_flush_first,
            report: QuicReport::default(),
        };
        let t0 = Instant::now();
        while !t.conn.is_established() {
            t.flush_cpu()?;
            t.drain_input()?;
            t.fire_timer();
            if t0.elapsed() > Duration::from_secs(5) {
                return Err(io::Error::other("QUIC handshake timed out"));
            }
        }
        t.flush_cpu()?;
        t.report.cpu_datagrams = 0; // count only post-handshake datagrams
        Ok(t)
    }

    /// Send everything quiche wants to send right now on the CPU path.
    fn flush_cpu(&mut self) -> io::Result<()> {
        loop {
            match self.conn.send(&mut self.out) {
                Ok((n, _)) => {
                    self.sock.send(&self.out[..n])?;
                    self.report.cpu_datagrams += 1;
                }
                Err(quiche::Error::Done) => return Ok(()),
                Err(e) => return Err(qerr(e)),
            }
        }
    }

    /// Feed all datagrams waiting on the socket into quiche.
    fn drain_input(&mut self) -> io::Result<()> {
        loop {
            match self.sock.recv(&mut self.buf) {
                Ok(n) => match self.conn.recv(&mut self.buf[..n], quiche::RecvInfo { from: self.peer, to: self.local }) {
                    Ok(_) | Err(quiche::Error::Done) => {}
                    Err(e) => return Err(qerr(e)),
                },
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(()),
                Err(e) => return Err(e),
            }
        }
    }

    fn fire_timer(&mut self) -> bool {
        if self.conn.timeout().is_some_and(|t| t.is_zero()) {
            self.conn.on_timeout();
            return true;
        }
        false
    }
}

impl Transport for QuicTransport {
    fn fd(&self) -> RawFd {
        self.sock.as_raw_fd()
    }

    fn prepare(&mut self, seq: u64, slot: &mut [u8]) -> io::Result<usize> {
        self.drain_input()?;
        self.fire_timer();
        if self.flush_first {
            self.flush_cpu()?; // pending ACKs/control in their own datagrams
        }

        let mut req = vec![0u8; self.len];
        gtq_wire::fill_request(&mut req, seq);
        let w = self.conn.stream_send(stream_of(seq), &req, true).map_err(qerr)?;
        self.next_sid = stream_of(seq) + 4;
        if w != self.len {
            return Err(io::Error::other(format!("stream_send accepted {w}/{} bytes", self.len)));
        }
        // Exactly one protected datagram (one fresh packet number) for this
        // request, written straight into the pinned send slot.
        let (n, info) = self.conn.send(&mut slot[..MAX_DATAGRAM]).map_err(qerr)?;
        if info.at > Instant::now() + Duration::from_micros(2) {
            self.report.pacing_ahead += 1;
        }
        // Nothing may stay queued behind the request (it could hold part of
        // the request): anything left goes out now on the CPU path.
        let before = self.report.cpu_datagrams;
        self.flush_cpu()?;
        self.report.after_request += self.report.cpu_datagrams - before;
        self.resp.clear();
        Ok(n)
    }

    fn poll_response(&mut self, seq: u64) -> io::Result<Option<bool>> {
        self.drain_input()?;
        if self.fire_timer() {
            // Loss recovery: quiche decides what to retransmit; CPU path.
            self.report.timer_fires += 1;
            self.flush_cpu()?;
        }
        let sid = stream_of(seq);
        let mut tmp = [0u8; 64];
        while let Ok((n, fin)) = self.conn.stream_recv(sid, &mut tmp) {
            self.resp.extend_from_slice(&tmp[..n]);
            if fin {
                return Ok(Some(match gtq_wire::decode_response(&self.resp) {
                    Some((rs, st, _)) if rs == seq => Status::from_u32(st) == Some(Status::Ok),
                    _ => {
                        self.stale += 1;
                        false
                    }
                }));
            }
        }
        Ok(None)
    }

    fn stale_responses(&self) -> u64 {
        self.stale
    }

    fn finish(mut self: Box<Self>) -> io::Result<PeerReport> {
        // STOP request on its own stream, over the CPU path.
        let stop_sid = self.next_sid;
        self.conn.stream_send(stop_sid, &stop_request(), true).map_err(qerr)?;
        let t0 = Instant::now();
        while !self.conn.is_closed() && t0.elapsed() < Duration::from_secs(3) {
            self.flush_cpu()?;
            self.drain_input()?;
            self.fire_timer();
        }
        self.report.client = QuicCounters::of(&self.conn);
        let QuicTransport { recv, report, .. } = *self;
        let (receiver, server) = recv.collect()?;
        Ok(PeerReport { receiver, quic: Some(QuicReport { server, ..report }) })
    }
}
