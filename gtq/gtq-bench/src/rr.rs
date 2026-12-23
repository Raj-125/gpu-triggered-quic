//! Request/response engine with three submission modes (paper baselines),
//! shared by the UDP and QUIC benchmarks. Per request:
//!
//! 1. untimed: the [`Transport`] writes the request datagram into a pinned
//!    send slot (UDP: the raw 256-byte request; QUIC: one protected 1-RTT
//!    packet produced by quiche); the driver publishes (len, checksum);
//! 2. **t0**, doorbell; the persistent GPU kernel checksums the datagram
//!    (the data-dependent decision: send only if it matches);
//! 3. the send is submitted by
//!    * `cpu-send`:   GPU `ready` flag -> relay thread -> `send(2)`
//!    * `cpu-uring`:  GPU `ready` flag -> relay thread -> SQE (SQPOLL ring)
//!    * `gpu-direct`: the GPU writes the SQE itself (SQPOLL ring, no relay);
//! 4. the receiver process validates and answers; **t1** when the transport
//!    sees the matching response.
//!
//! Fairness policy (identical in all modes): every CPU-side waiter busy-polls
//! (driver, relay); the driver also reaps CQEs (uring modes) and services GPU
//! wakeup requests (gpu-direct) while waiting. One request is outstanding.
use std::{
    fmt,
    net::SocketAddr,
    os::fd::RawFd,
    path::PathBuf,
    sync::atomic::{AtomicBool, AtomicU32, Ordering::*},
    time::{Duration, Instant},
};

use gtq_cuda::{abi, Ctrl, Pinned, PinnedBuf, RrChan, RrParams, SqDev};
use gtq_uring::{Config, CpuSq, Ring, Sqe};
use gtq_wire::{RecvStats, POISON};

use crate::{
    sqdev::map_sq_to_gpu,
    sys,
    transport::{QuicReport, QuicTransport, Transport, UdpTransport},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    CpuSend,
    CpuUring,
    GpuDirect,
    /// Conventional GPU application path (M5, gen only): per message, kernel
    /// launch + D2H memcpy + synchronize + `send(2)`. No persistent kernel.
    LaunchCopy,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::CpuSend, Mode::CpuUring, Mode::GpuDirect];
    /// Modes available for GPU-generated payloads.
    pub const ALL_GEN: [Mode; 4] = [Mode::LaunchCopy, Mode::CpuSend, Mode::CpuUring, Mode::GpuDirect];
    pub fn name(self) -> &'static str {
        match self {
            Mode::CpuSend => "cpu-send",
            Mode::CpuUring => "cpu-uring",
            Mode::GpuDirect => "gpu-direct",
            Mode::LaunchCopy => "launch-copy",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        Mode::ALL_GEN.into_iter().find(|m| m.name() == s)
    }
    pub(crate) fn abi(self) -> u32 {
        match self {
            Mode::CpuSend => abi::MODE_CPU_SEND,
            Mode::CpuUring => abi::MODE_CPU_URING,
            Mode::GpuDirect => abi::MODE_GPU_DIRECT,
            Mode::LaunchCopy => abi::MODE_LAUNCH_COPY,
        }
    }
    pub(crate) fn uses_ring(self) -> bool {
        matches!(self, Mode::CpuUring | Mode::GpuDirect)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Proto {
    /// CPU-prepared UDP request (M3).
    Udp,
    /// CPU-prepared QUIC packet, GPU-triggered (M4).
    Quic,
    /// GPU-generated UDP payload: the GPU's output is the packet (M5).
    Gen,
}

impl Proto {
    pub fn name(self) -> &'static str {
        match self {
            Proto::Udp => "udp",
            Proto::Quic => "quic",
            Proto::Gen => "gen",
        }
    }
}

/// Critical-path base variant of the GPU kernel (M3.5 ablation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Base {
    /// M3 as measured: gpu-direct uses two system barriers before the tail,
    /// relay modes a release `ready` store, doorbell poll reads 2 words.
    Legacy,
    /// One barrier (release tail store); 1-word doorbell poll.
    Fence1,
    /// gpu-direct pre-stages + fences the next SQE and triggers with a relaxed
    /// tail store; relay modes use a relaxed `ready` flag; 1-word poll.
    Full,
}

/// Base variant plus optional modifiers, written `full+warm+sendmsg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Opt {
    pub base: Base,
    /// gpu-direct: the CPU driver (busy-polling anyway) watches NEED_WAKEUP,
    /// removing the GPU's post-publish fence + flags PCIe read.
    pub cpuwake: bool,
    /// gpu-direct: while preparing a request (untimed), the driver reads the
    /// GPU's pre-staged SQE line into the CPU caches.
    pub warm: bool,
    /// all modes: 4 staggered doorbell loads in flight on the GPU.
    pub stagger: bool,
    /// gpu-direct: SENDMSG through a per-slot msghdr whose iovec length the
    /// CPU writes with the packet, so pre-staging works for variable lengths.
    pub sendmsg: bool,
    /// gen: 16-byte vector payload stores instead of 8-byte.
    pub v16: bool,
    /// gen: every lane fences, then a relaxed publish (instead of __syncwarp +
    /// one release by lane 0).
    pub lanefence: bool,
    /// gen negative control N4: relaxed publish with no barrier after the
    /// payload writes. Must not be used for measurements.
    pub relaxedgen: bool,
    /// gen-stream: slot gate on one cached in-order completion count.
    pub cgate: bool,
    /// gen-stream: contiguous payloads, one send per batch segmented by UDP GSO.
    pub gso: bool,
    /// RR: one 16-byte {doorbell, len, sum32} descriptor (one poll load, no
    /// second PCIe round trip for the descriptor).
    pub packed: bool,
    /// RR: the packed descriptor lives in VRAM, written by the CPU through
    /// BAR1 (implies `packed`); the GPU polls its own memory.
    pub bar1: bool,
    /// RR (CPU-prepared packets): also copy each packet into VRAM through BAR1
    /// so the GPU's checksum reads locally (implies `bar1`).
    pub mirror: bool,
    /// uring modes: the socket is a registered file (IOSQE_FIXED_FILE).
    pub fixed: bool,
    /// gen: weak (coalescable) payload stores; still ordered by the release.
    pub weakst: bool,
    /// gen-stream: block-parallel generation, one warp per message of a batch.
    pub blockgen: bool,
}

impl Opt {
    pub const fn base(base: Base) -> Self {
        Opt {
            base,
            cpuwake: false,
            warm: false,
            stagger: false,
            sendmsg: false,
            v16: false,
            lanefence: false,
            relaxedgen: false,
            cgate: false,
            gso: false,
            packed: false,
            bar1: false,
            mirror: false,
            fixed: false,
            weakst: false,
            blockgen: false,
        }
    }
    pub const LEGACY: Opt = Opt::base(Base::Legacy);
    pub const FENCE1: Opt = Opt::base(Base::Fence1);
    pub const FULL: Opt = Opt::base(Base::Full);
    pub const ALL: [Opt; 3] = [Opt::LEGACY, Opt::FENCE1, Opt::FULL];
    /// Everything that measurably helps (M3.5): pre-staging + relaxed flags +
    /// SQE cache warming. `cpuwake` had no effect and `stagger` hurt.
    pub const BEST: Opt = Opt { warm: true, ..Opt::base(Base::Full) };

    pub fn name(self) -> String {
        let mut n = match self.base {
            Base::Legacy => "legacy",
            Base::Fence1 => "fence1",
            Base::Full => "full",
        }
        .to_string();
        for (on, m) in [
            (self.cpuwake, "+cpuwake"),
            (self.warm, "+warm"),
            (self.stagger, "+stagger"),
            (self.sendmsg, "+sendmsg"),
            (self.v16, "+v16"),
            (self.lanefence, "+lanefence"),
            (self.relaxedgen, "+relaxedgen"),
            (self.cgate, "+cgate"),
            (self.gso, "+gso"),
            (self.packed, "+packed"),
            (self.bar1, "+bar1"),
            (self.mirror, "+mirror"),
            (self.fixed, "+fixed"),
            (self.weakst, "+weakst"),
            (self.blockgen, "+blockgen"),
        ] {
            if on {
                n.push_str(m);
            }
        }
        n
    }
    pub fn parse(s: &str) -> Option<Self> {
        let mut parts = s.split('+');
        let mut o = match parts.next()? {
            "best" => Opt::BEST,
            "legacy" => Opt::LEGACY,
            "fence1" => Opt::FENCE1,
            "full" => Opt::FULL,
            _ => return None,
        };
        for m in parts {
            match m {
                "cpuwake" => o.cpuwake = true,
                "warm" => o.warm = true,
                "stagger" => o.stagger = true,
                "sendmsg" => o.sendmsg = true,
                "v16" => o.v16 = true,
                "lanefence" => o.lanefence = true,
                "relaxedgen" => o.relaxedgen = true,
                "cgate" => o.cgate = true,
                "gso" => o.gso = true,
                "packed" => o.packed = true,
                "bar1" => {
                    o.packed = true;
                    o.bar1 = true;
                }
                "fixed" => o.fixed = true,
                "weakst" => o.weakst = true,
                "blockgen" => o.blockgen = true,
                "mirror" => {
                    o.packed = true;
                    o.bar1 = true;
                    o.mirror = true;
                }
                _ => return None,
            }
        }
        Some(o)
    }
    pub(crate) fn bits(self) -> u32 {
        let mut b = match self.base {
            Base::Legacy => abi::RR_OPT_LEGACY_FENCE | abi::RR_OPT_POLL2,
            Base::Fence1 => 0,
            Base::Full => abi::RR_OPT_PRESTAGE | abi::RR_OPT_RELAXED_READY,
        };
        for (on, bit) in [
            (self.cpuwake, abi::RR_OPT_CPU_WAKECHECK),
            (self.stagger, abi::RR_OPT_STAGGER),
            (self.sendmsg, abi::RR_OPT_SENDMSG),
            (self.v16, abi::RR_OPT_GEN_V16),
            (self.lanefence, abi::RR_OPT_GEN_LANEFENCE),
            (self.relaxedgen, abi::RR_OPT_GEN_RELAXED),
            (self.cgate, abi::RR_OPT_GEN_CGATE),
            (self.gso, abi::RR_OPT_GEN_GSO),
            (self.packed, abi::RR_OPT_PACKED),
            (self.mirror, abi::RR_OPT_MIRROR),
            (self.fixed, abi::RR_OPT_FIXED_FILE),
            (self.weakst, abi::RR_OPT_GEN_WEAK),
        ] {
            if on {
                b |= bit;
            }
        }
        b
    }
}

/// Where the receiver runs.
#[derive(Debug, Clone)]
pub enum Peer {
    /// Spawn `gtq-recv udp|quic` as a separate process (benchmarks).
    Spawn { exe: PathBuf, cpu: Option<usize>, spin: bool },
    /// Run the receiver loop in a thread of this process (tests only).
    InProcess,
    /// An already running receiver (no receiver statistics).
    Addr(SocketAddr),
}

#[derive(Debug, Clone)]
pub struct RrConfig {
    pub proto: Proto,
    pub mode: Mode,
    pub opt: Opt,
    pub requests: u32,
    pub warmup: u32,
    pub payload: u32,
    pub nslots: u32,
    pub slot_size: u32,
    pub sq_entries: u32,
    pub sq_idle_ms: u32,
    pub compute_ns: u64,
    pub timeout: Duration,
    pub cpu_main: Option<usize>,
    pub cpu_relay: Option<usize>,
    pub cpu_sq: Option<u32>,
    pub peer: Peer,
    /// QUIC: directory with cert.pem / key.pem for the server.
    pub certs: PathBuf,
    /// QUIC: flush pending ACK/control datagrams before building the request
    /// packet (one extra CPU-path datagram per request) instead of letting
    /// quiche piggyback them on the request packet (default).
    pub quic_flush_first: bool,
    /// Fault injection (QUIC only): every Nth request is published with a
    /// wrong expected checksum, so the GPU's data-dependent check declines to
    /// send that packet. quiche must recover by retransmitting the data in a
    /// *new* packet (the declined ciphertext is never sent). 0 = off.
    pub decline_every: u64,
}

impl Default for RrConfig {
    fn default() -> Self {
        RrConfig {
            proto: Proto::Udp,
            mode: Mode::GpuDirect,
            opt: Opt::BEST,
            requests: 100_000,
            warmup: 5_000,
            payload: 256,
            nslots: 8,
            slot_size: 2048,
            sq_entries: 8,
            sq_idle_ms: 20,
            compute_ns: 0,
            timeout: Duration::from_secs(1),
            cpu_main: None,
            cpu_relay: None,
            cpu_sq: None,
            peer: Peer::InProcess,
            certs: PathBuf::from("certs"),
            quic_flush_first: false,
            decline_every: 0,
        }
    }
}

/// Correctness counters; all must be zero for a valid run.
#[derive(Debug, Default, Clone)]
pub struct Errors {
    pub timeouts: u64,
    pub bad_status: u64,
    pub stale_responses: u64,
    pub cqe_errors: u64,
    pub cqe_out_of_order: u64,
    pub cqe_missing: u64,
    pub relay_send_errors: u64,
    pub gpu_sum_mismatch: u64,
    pub gpu_count_mismatch: u64,
    pub gpu_error: u32,
    pub receiver_unclean: bool,
    /// QUIC: the transport refused to produce exactly one request datagram.
    pub prepare_errors: u64,
}

impl Errors {
    /// GPU declines that were *not* injected on purpose.
    fn unexpected_declines(actual: u64, injected: u64) -> u64 {
        actual.abs_diff(injected)
    }
}

impl Errors {
    pub fn total(&self) -> u64 {
        self.timeouts
            + self.bad_status
            + self.stale_responses
            + self.cqe_errors
            + self.cqe_out_of_order
            + self.cqe_missing
            + self.relay_send_errors
            + self.gpu_sum_mismatch
            + self.gpu_count_mismatch
            + self.gpu_error as u64
            + self.receiver_unclean as u64
            + self.prepare_errors
    }
}

#[derive(Debug, Clone)]
pub struct RrReport {
    pub proto: Proto,
    pub mode: Mode,
    pub opt: Opt,
    pub prestage_hits: u64,
    pub prestage_misses: u64,
    pub requests: u32,
    /// Sorted request/response latencies of the timed phase (ns).
    pub lat_ns: Vec<u64>,
    pub wall_s: f64,
    pub cpu_main_ns: u64,
    pub cpu_relay_ns: u64,
    pub cpu_proc_user_us: i64,
    pub cpu_proc_sys_us: i64,
    pub sqpoll_work_us: Option<i64>,
    pub sqpoll_total_us: Option<i64>,
    pub wakeups: u64,
    pub sq_full_retries: u64,
    /// Request datagram sizes seen (min, max).
    pub dgram_len: (usize, usize),
    pub receiver: Option<RecvStats>,
    pub quic: Option<QuicReport>,
    /// Requests the GPU declined to send on purpose (fault injection).
    pub declined: u64,
    pub errors: Errors,
}

impl RrReport {
    pub fn pct(&self, p: f64) -> f64 {
        let i = ((self.lat_ns.len() as f64 * p).ceil() as usize).clamp(1, self.lat_ns.len()) - 1;
        self.lat_ns[i] as f64 / 1e3
    }
    pub fn mean_us(&self) -> f64 {
        self.lat_ns.iter().sum::<u64>() as f64 / self.lat_ns.len() as f64 / 1e3
    }
    pub fn rate(&self) -> f64 {
        self.requests as f64 / self.wall_s
    }
    pub fn ok(&self) -> bool {
        self.errors.total() == 0 && !self.lat_ns.is_empty() && self.lat_ns.len() == self.requests as usize
    }

    pub const CSV_HEADER: &'static str = "proto,mode,opt,requests,p50_us,p90_us,p99_us,p999_us,mean_us,max_us,rr_per_s,\
cpu_main_us_per_req,cpu_relay_us_per_req,proc_cpu_us_per_req,sqpoll_work_us_per_req,sqpoll_total_us_per_req,\
recv_cpu_us_per_req,wakeups,sq_full_retries,prestage_hits,prestage_misses,dgram_min,dgram_max,\
quic_lost,quic_retrans,quic_cpu_dgrams_per_req,errors";

    pub fn csv_row(&self) -> String {
        let n = self.requests as f64;
        let opt = |v: Option<i64>| v.map_or(String::from(""), |v| format!("{:.3}", v as f64 / n));
        let q = self.quic.as_ref();
        format!(
            "{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.0},{:.3},{:.3},{:.3},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            self.proto.name(),
            self.mode.name(),
            self.opt.name(),
            self.requests,
            self.pct(0.5),
            self.pct(0.9),
            self.pct(0.99),
            self.pct(0.999),
            self.mean_us(),
            *self.lat_ns.last().unwrap_or(&0) as f64 / 1e3,
            self.rate(),
            self.cpu_main_ns as f64 / 1e3 / n,
            self.cpu_relay_ns as f64 / 1e3 / n,
            (self.cpu_proc_user_us + self.cpu_proc_sys_us) as f64 / n,
            opt(self.sqpoll_work_us),
            opt(self.sqpoll_total_us),
            opt(self.receiver.as_ref().map(|r| r.cpu_user_us + r.cpu_sys_us)),
            self.wakeups,
            self.sq_full_retries,
            self.prestage_hits,
            self.prestage_misses,
            self.dgram_len.0,
            self.dgram_len.1,
            q.map_or(String::new(), |q| (q.client.lost + q.server.as_ref().map_or(0, |s| s.lost)).to_string()),
            q.map_or(String::new(), |q| (q.client.retrans + q.server.as_ref().map_or(0, |s| s.retrans)).to_string()),
            q.map_or(String::new(), |q| format!("{:.3}", q.cpu_datagrams as f64 / n)),
            self.errors.total()
        )
    }
}

impl fmt::Display for RrReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mark = if self.ok() { "\x1b[32m✔\x1b[0m" } else { "\x1b[31m✘\x1b[0m" };
        let n = self.requests as f64;
        writeln!(
            f,
            "== {} {} [opt={}] : {} RR, request datagram {}..{} B ==",
            self.proto.name(),
            self.mode.name(),
            self.opt.name(),
            self.requests,
            self.dgram_len.0,
            self.dgram_len.1
        )?;
        writeln!(f, "  {mark} correctness: {} errors {:?}", self.errors.total(), self.errors)?;
        writeln!(
            f,
            "    latency µs: p50 {:.2}  p90 {:.2}  p99 {:.2}  p99.9 {:.2}  mean {:.2}  max {:.1}",
            self.pct(0.5),
            self.pct(0.9),
            self.pct(0.99),
            self.pct(0.999),
            self.mean_us(),
            *self.lat_ns.last().unwrap_or(&0) as f64 / 1e3
        )?;
        writeln!(f, "    rate: {:.0} RR/s (sequential, one outstanding)", self.rate())?;
        writeln!(
            f,
            "    CPU µs/req: driver {:.2}, relay {:.2}, whole sender process {:.2}{}{}",
            self.cpu_main_ns as f64 / 1e3 / n,
            self.cpu_relay_ns as f64 / 1e3 / n,
            (self.cpu_proc_user_us + self.cpu_proc_sys_us) as f64 / n,
            self.sqpoll_work_us.map_or(String::new(), |w| format!(", SQPOLL work {:.2}", w as f64 / n)),
            self.receiver
                .as_ref()
                .map_or(String::new(), |r| format!(", receiver {:.2}", (r.cpu_user_us + r.cpu_sys_us) as f64 / n))
        )?;
        writeln!(
            f,
            "    SQ wakeups {}, SQ-full retries {}, pre-staged SQE hits/misses {}/{}",
            self.wakeups, self.sq_full_retries, self.prestage_hits, self.prestage_misses
        )?;
        if let Some(q) = &self.quic {
            writeln!(f, "    {q}")?;
        }
        if self.declined > 0 {
            writeln!(f, "    GPU declined {} request packets (injected); recovered by quiche retransmission", self.declined)?;
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct RelayOut {
    send_errors: u64,
    cpu_ns: u64,
    wakeups: u64,
    sq_full: u64,
}

/// `struct msghdr` + its single `iovec`, one per send slot (SENDMSG staging).
#[repr(C)]
struct MsgSlot {
    hdr: libc::msghdr,
    iov: libc::iovec,
}

/// Per-slot bookkeeping of the driver.
struct Slots {
    done: Vec<u64>, // (seq+1) of the last completed send
    len: Vec<usize>,
    /// Requests the GPU declined to send: they produce no SQE and no CQE.
    declined: std::collections::BTreeSet<u64>,
}

impl Slots {
    /// Skip declined requests in the expected CQE sequence.
    fn skip_declined(&mut self, next_cqe: &mut u64) {
        while self.declined.remove(next_cqe) {
            *next_cqe += 1;
        }
    }
}

pub fn run_rr(cfg: &RrConfig) -> Result<RrReport, Box<dyn std::error::Error>> {
    let total = cfg.warmup as u64 + cfg.requests as u64;
    if cfg.mode == Mode::LaunchCopy && cfg.proto != Proto::Gen {
        return Err("launch-copy exists only for GPU-generated payloads (gen)".into());
    }
    let t: Box<dyn Transport> = match cfg.proto {
        Proto::Udp | Proto::Gen => Box::new(UdpTransport::start(cfg)?),
        Proto::Quic => Box::new(QuicTransport::start(cfg, total)?),
    };
    if cfg.mode == Mode::LaunchCopy {
        return run_launch_copy(cfg, t);
    }
    run_engine(cfg, t)
}

fn run_engine(cfg: &RrConfig, mut t: Box<dyn Transport>) -> Result<RrReport, Box<dyn std::error::Error>> {
    assert!(cfg.payload >= 16 && cfg.payload <= cfg.slot_size && cfg.slot_size.is_multiple_of(8));
    let total = cfg.warmup as u64 + cfg.requests as u64;
    let (nslots, slot_size) = (cfg.nslots as u64, cfg.slot_size as usize);
    let fd: RawFd = t.fd();
    let direct = cfg.mode == Mode::GpuDirect;
    let gen = cfg.proto == Proto::Gen;

    // ring (uring modes): sq goes to the gpu or to the relay thread
    let ring_parts = if cfg.mode.uses_ring() {
        Some(Ring::setup(&Config {
            sq_entries: cfg.sq_entries,
            sq_thread_idle_ms: cfg.sq_idle_ms,
            sq_thread_cpu: cfg.cpu_sq,
            ..Default::default()
        })?)
    } else {
        None
    };
    let mut cpu_sq: Option<CpuSq> = None;
    let mut gpu_map = None;
    let mut cq = None;
    let mut ring_handle = None;
    if let Some((ring, sq, c)) = ring_parts {
        if cfg.opt.fixed {
            ring.register_files(&[fd])?;
        }
        if direct {
            let gsq = sq.into_gpu();
            gpu_map = Some((map_sq_to_gpu(&ring, &gsq)?, gsq));
        } else {
            cpu_sq = Some(sq.into_cpu());
        }
        cq = Some(c);
        ring_handle = Some(ring);
    }
    let sq_dev = gpu_map
        .as_ref()
        .map_or(SqDev { khead: 0, ktail: 0, kflags: 0, sqes: 0, mask: 0, entries: 0 }, |((_, d), _)| *d);
    let waker = ring_handle.as_ref().map(|r| r.waker());

    // pinned shared memory
    let ctrl: Pinned<Ctrl> = unsafe { Pinned::zeroed()? };
    let chan: Pinned<RrChan> = unsafe { Pinned::zeroed()? };
    let buf = PinnedBuf::new(cfg.nslots as usize * slot_size)?;
    unsafe { std::ptr::write_bytes(buf.host_ptr(), POISON, buf.len()) };
    let slot_ptr = |seq: u64| unsafe { buf.host_ptr().add((seq % nslots) as usize * slot_size) };

    // per-slot msghdr/iovec for sendmsg staging (kernel reads them; the
    // CPU writes iov_len with the packet, before the doorbell)
    let sendmsg = direct && cfg.opt.sendmsg;
    let mut msgs: Box<[MsgSlot]> = (0..cfg.nslots as u64)
        .map(|_| unsafe { std::mem::zeroed::<MsgSlot>() })
        .collect();
    for (i, m) in msgs.iter_mut().enumerate() {
        m.iov.iov_base = slot_ptr(i as u64).cast();
        m.hdr.msg_iov = &mut m.iov;
        m.hdr.msg_iovlen = 1;
    }

    // packed descriptor (pinned host memory, or vram through bar1) and
    // optional VRAM mirror of the send slots (CPU-prepared packets only)
    let desc_host_buf = (cfg.opt.packed && !cfg.opt.bar1).then(|| PinnedBuf::new(64)).transpose()?;
    let desc_bar1 = cfg.opt.bar1.then(|| gtq_cuda::Bar1Buf::new(1 << 16)).transpose()?;
    let mirror = (cfg.opt.mirror && !gen)
        .then(|| gtq_cuda::Bar1Buf::new(cfg.nslots as usize * slot_size))
        .transpose()?;
    let (desc_cpu, desc_dev): (*mut abi::RrDesc, u64) = match (&desc_host_buf, &desc_bar1) {
        (Some(b), _) => (b.host_ptr().cast(), b.dev_ptr() as u64),
        (_, Some(b)) => (b.host_ptr().cast(), b.dev_ptr() as u64),
        _ => (std::ptr::null_mut(), 0),
    };
    let bar1 = desc_bar1.is_some();
    // Publish a descriptor: len/sum32 first, then the doorbell (BAR1: drain the
    // write-combining buffer between them and after, so neither lingers).
    let desc_publish = |doorbell: u64, len: u32, sum: u64| unsafe {
        let d = &*desc_cpu;
        if bar1 {
            gtq_cuda::sfence(); // packet (host) and mirror stores before the descriptor
        }
        d.len_sum.store(len as u64 | (abi::fold32(sum) as u64) << 32, Relaxed);
        if bar1 {
            gtq_cuda::sfence();
        }
        d.doorbell.store(doorbell, Release);
        if bar1 {
            gtq_cuda::sfence();
        }
    };

    // persistent gpu kernel
    let params = RrParams {
        mode: cfg.mode.abi(),
        nslots: cfg.nslots,
        slot_size: cfg.slot_size,
        fd,
        opts: cfg.opt.bits() | if gen { abi::RR_OPT_GEN } else { 0 },
        // UDP requests have a fixed length; QUIC lengths are learned per request.
        stage_len: if cfg.proto == Proto::Quic { 1 } else { cfg.payload },
        compute_ns: cfg.compute_ns,
        buf_dev: buf.dev_ptr() as u64,
        buf_host: buf.host_ptr() as u64,
        msg_host: msgs.as_ptr() as u64,
        msg_stride: std::mem::size_of::<MsgSlot>() as u32,
        _pad2: 0,
        desc_dev,
        mirror_dev: mirror.as_ref().map_or(0, |m| m.dev_ptr() as u64),
    };
    gtq_cuda::launch_rr(&sq_dev, &ctrl, &chan, &params)?;

    // phase: 0 = warmup, 1 = timed, 2 = finished
    let phase = AtomicU32::new(0);
    let relay_stop = AtomicBool::new(false);
    let mut errors = Errors::default();
    let mut lat_ns = Vec::with_capacity(cfg.requests as usize);
    let mut wakeups = 0u64;
    let (mut cpu_main_ns, mut wall_s) = (0u64, 0f64);
    let (mut pu0, mut ps0, mut pu1, mut ps1) = (0, 0, 0, 0);
    let (mut sp0, mut sp1) = (None, None);
    let mut dgram_len = (usize::MAX, 0usize);
    assert!(cfg.decline_every == 0 || cfg.proto == Proto::Quic, "declines need a retransmitting protocol");
    let mut injected = 0u64;

    let relay_result = std::thread::scope(|s| -> Result<RelayOut, Box<dyn std::error::Error + Send + Sync>> {
        // relay thread (cpu-send / cpu-uring)
        let relay = (!direct).then(|| {
            let mut cpu_sq = cpu_sq.take();
            let (chan, phase, relay_stop) = (&chan, &phase, &relay_stop);
            let mode = cfg.mode;
            let cpu = cfg.cpu_relay;
            let fixed = cfg.opt.fixed;
            let buf_host = buf.host_ptr() as usize;
            s.spawn(move || {
                if let Some(c) = cpu {
                    let _ = sys::pin_current_thread(c);
                }
                let (mut send_errors, mut sq_full, mut t_cpu0, mut t_cpu) = (0u64, 0u64, 0u64, 0u64);
                let mut seen_phase = 0;
                let mut next = 1u64;
                loop {
                    let r = chan.ready.load(Acquire);
                    if r < next {
                        let ph = phase.load(Relaxed);
                        if ph != seen_phase {
                            if ph == 1 {
                                t_cpu0 = sys::thread_cpu_ns();
                            } else if ph == 2 {
                                t_cpu = sys::thread_cpu_ns() - t_cpu0;
                            }
                            seen_phase = ph;
                        }
                        if relay_stop.load(Relaxed) {
                            break;
                        }
                        std::hint::spin_loop();
                        continue;
                    }
                    next = r + 1;
                    let seq = r - 1;
                    let n = chan.req_len.load(Relaxed);
                    let p = (buf_host + (seq % nslots) as usize * slot_size) as *mut u8;
                    match mode {
                        Mode::CpuSend => {
                            let rc = unsafe { libc::send(fd, p.cast(), n as usize, 0) };
                            if rc != n as isize {
                                send_errors += 1;
                            }
                            // send(2) has copied the data: poison now (lifetime check).
                            unsafe { std::ptr::write_bytes(p, POISON, n as usize) };
                        }
                        Mode::CpuUring => {
                            let sq = cpu_sq.as_mut().unwrap();
                            let sqe = if fixed { Sqe::send_fixed(0, p, n, seq) } else { Sqe::send(fd, p, n, seq) };
                            while sq.submit(&sqe).is_err() {
                                sq_full += 1;
                                std::hint::spin_loop();
                            }
                        }
                        Mode::GpuDirect | Mode::LaunchCopy => unreachable!(),
                    }
                }
                RelayOut { send_errors, cpu_ns: t_cpu, wakeups: cpu_sq.map_or(0, |s| s.wakeups), sq_full }
            })
        });

        // driver (this thread)
        if let Some(c) = cfg.cpu_main {
            sys::pin_current_thread(c)?;
        }
        let mut slots = Slots {
            done: vec![0; cfg.nslots as usize],
            len: vec![0; cfg.nslots as usize],
            declined: Default::default(),
        };
        let mut declines_seen = 0u64;
        let gsq = gpu_map.as_ref().map(|(_, g)| g);
        let cpuwake = direct && cfg.opt.cpuwake;
        let warm = direct && cfg.opt.warm && cfg.opt.base == Base::Full;
        let mut next_cqe = 0u64;
        let mut t_main0 = 0u64;
        let mut wall0 = Instant::now();

        let has_cq = cq.is_some();
        // CQ (uring modes) + GPU wakeup requests (gpu-direct)
        let mut service = |slots: &mut Slots, errors: &mut Errors, wakeups: &mut u64, next_cqe: &mut u64| {
            if let (true, Some(w), Some(g), Some(r)) = (cpuwake, waker.as_ref(), gsq, ring_handle.as_ref()) {
                // CPU-side wakeup watch (replaces the GPU's post-publish check).
                if r.sq_flags() & gtq_uring::IORING_SQ_NEED_WAKEUP != 0 && g.pending() > 0 {
                    let _ = w.wake(Duration::from_micros(200));
                    *wakeups += 1;
                }
            }
            if let (true, Some(w)) = (direct, waker.as_ref()) {
                let req = ctrl.wake_req.load(Acquire);
                if req != ctrl.wake_served.load(Relaxed) {
                    let _ = w.wake(Duration::from_micros(200));
                    *wakeups += 1;
                    ctrl.wake_served.store(req, Release);
                }
            }
            if let Some(cq) = cq.as_mut() {
                cq.reap(|c| {
                    slots.skip_declined(next_cqe);
                    if c.user_data != *next_cqe {
                        errors.cqe_out_of_order += 1;
                    }
                    *next_cqe = c.user_data + 1;
                    let i = (c.user_data % nslots) as usize;
                    if c.res != slots.len[i] as i32 {
                        errors.cqe_errors += 1;
                    }
                    // lifetime check: the kernel is done with this buffer
                    unsafe { std::ptr::write_bytes(slot_ptr(c.user_data), POISON, slots.len[i]) };
                    slots.done[i] = c.user_data + 1;
                });
            }
        };

        for seq in 0..total {
            if seq == cfg.warmup as u64 {
                phase.store(1, Relaxed);
                t_main0 = sys::thread_cpu_ns();
                (pu0, ps0) = sys::process_cpu_us();
                sp0 = ring_handle.as_ref().and_then(|r| r.sqpoll_stats().ok());
                wall0 = Instant::now();
            }
            let i = (seq % nslots) as usize;

            // reuse the buffer once the send completes
            if cfg.mode.uses_ring() {
                let need = (seq + 1).saturating_sub(nslots);
                let t0 = Instant::now();
                while slots.done[i] < need {
                    service(&mut slots, &mut errors, &mut wakeups, &mut next_cqe);
                    if t0.elapsed() > cfg.timeout {
                        errors.cqe_missing += 1;
                        break;
                    }
                }
            }

            // prepare the request datagram (excluded from the timed interval)
            if let (true, Some(g)) = (warm, gsq) {
                // Pull the GPU's pre-staged SQE line into the CPU caches (read only).
                std::hint::black_box(unsafe { std::ptr::read_volatile(g.sqe_addr(seq as u32) as *const u64) });
            }
            let slot = unsafe { std::slice::from_raw_parts_mut(slot_ptr(seq), slot_size) };
            let n = match t.prepare(seq, slot) {
                Ok(n) => n,
                Err(e) => {
                    eprintln!("prepare seq={seq}: {e}");
                    errors.prepare_errors += 1;
                    break;
                }
            };
            slots.len[i] = n;
            dgram_len = (dgram_len.0.min(n), dgram_len.1.max(n));
            if sendmsg {
                unsafe { std::ptr::write_volatile(&mut msgs[i].iov.iov_len, n) };
            }
            chan.req_len.store(n as u32, Relaxed);
            // gen: the GPU writes the payload, so there is nothing to checksum.
            let mut sum = if gen { 0 } else { gtq_wire::checksum(&slot[..n]) };
            if cfg.decline_every > 0 && seq % cfg.decline_every == cfg.decline_every - 1 {
                sum ^= 1; // GPU will decline: this packet number is never sent
                injected += 1;
            }
            chan.req_sum.store(sum, Relaxed);
            if let Some(m) = &mirror {
                // VRAM copy for the GPU's local checksum (write-combined, posted)
                unsafe { std::ptr::copy_nonoverlapping(slot.as_ptr(), m.host_ptr().add(i * slot_size), n) };
            }
            if !desc_cpu.is_null() {
                // len/sum32 now (untimed); the doorbell word is written at t0
                unsafe {
                    if bar1 {
                        gtq_cuda::sfence();
                    }
                    (*desc_cpu).len_sum.store(n as u64 | (abi::fold32(sum) as u64) << 32, Relaxed);
                    if bar1 {
                        gtq_cuda::sfence();
                    }
                }
            }

            // timed interval
            let t0 = Instant::now();
            if desc_cpu.is_null() {
                chan.doorbell.store(seq + 1, Release);
            } else {
                unsafe { (*desc_cpu).doorbell.store(seq + 1, Release) };
                if bar1 {
                    gtq_cuda::sfence(); // push the doorbell out of the WC buffer now
                }
            }
            let got = loop {
                service(&mut slots, &mut errors, &mut wakeups, &mut next_cqe);
                match t.poll_response(seq)? {
                    Some(ok) => {
                        if !ok {
                            errors.bad_status += 1;
                        }
                        break true;
                    }
                    None if t0.elapsed() > cfg.timeout => break false,
                    None => {}
                }
            };
            let dt = t0.elapsed().as_nanos() as u64;
            if !got {
                errors.timeouts += 1;
                break; // state is no longer trustworthy
            }
            if seq >= cfg.warmup as u64 {
                lat_ns.push(dt);
            }
            // One request outstanding: if the GPU's decline counter moved, it
            // was this request. Its packet was never submitted, so its slot is
            // free and no CQE will come.
            let d = chan.sum_mismatch.load(Acquire);
            if d != declines_seen {
                declines_seen = d;
                slots.done[i] = seq + 1;
                slots.declined.insert(seq);
            }
        }
        wall_s = wall0.elapsed().as_secs_f64();
        cpu_main_ns = sys::thread_cpu_ns() - t_main0;
        (pu1, ps1) = sys::process_cpu_us();
        sp1 = ring_handle.as_ref().and_then(|r| r.sqpoll_stats().ok());
        phase.store(2, Relaxed);

        // drain remaining CQEs (uring modes): every send must have exactly one
        if has_cq {
            let t0 = Instant::now();
            let sent = chan.done.load(Acquire).min(total);
            loop {
                slots.skip_declined(&mut next_cqe);
                if next_cqe >= sent || t0.elapsed() > cfg.timeout {
                    break;
                }
                service(&mut slots, &mut errors, &mut wakeups, &mut next_cqe);
            }
            errors.cqe_missing += sent.saturating_sub(next_cqe);
        }
        std::thread::sleep(Duration::from_millis(5)); // let relay observe phase 2
        relay_stop.store(true, Relaxed);
        Ok(match relay {
            Some(h) => h.join().map_err(|_| "relay panicked")?,
            None => RelayOut::default(),
        })
    });

    // stop gpu, collect
    chan.stop.store(1, Release); // legacy 2-word poll
    chan.doorbell.store(abi::DOORBELL_STOP, Release);
    if !desc_cpu.is_null() {
        desc_publish(abi::DOORBELL_STOP, 0, 0);
    }
    gtq_cuda::sync()?;
    let relay = relay_result.map_err(|e| e.to_string())?;
    errors.relay_send_errors = relay.send_errors;
    let declined = chan.sum_mismatch.load(Acquire);
    errors.gpu_sum_mismatch = Errors::unexpected_declines(declined, injected);
    let done = chan.done.load(Acquire);
    let clean_run = errors.timeouts == 0 && errors.prepare_errors == 0;
    let expected = if clean_run { total } else { done };
    errors.gpu_count_mismatch = (done != expected || chan.requests.load(Acquire) != expected) as u64;
    errors.gpu_error = ctrl.gpu_error.load(Acquire);
    errors.stale_responses = t.stale_responses();
    let peer = t.finish()?;
    if let Some(r) = &peer.receiver {
        errors.receiver_unclean = !(r.clean() && r.rx == expected);
    }
    drop(gpu_map);
    drop(msgs);
    lat_ns.sort_unstable();

    Ok(RrReport {
        proto: cfg.proto,
        mode: cfg.mode,
        opt: cfg.opt,
        prestage_hits: chan.prestage_hits.load(Acquire),
        prestage_misses: chan.prestage_misses.load(Acquire),
        requests: lat_ns.len() as u32,
        lat_ns,
        wall_s,
        cpu_main_ns,
        cpu_relay_ns: relay.cpu_ns,
        cpu_proc_user_us: pu1 - pu0,
        cpu_proc_sys_us: ps1 - ps0,
        sqpoll_work_us: sp0.zip(sp1).and_then(|(a, b)| Some(b.work_time_us? - a.work_time_us?)),
        sqpoll_total_us: sp0.zip(sp1).and_then(|(a, b)| Some(b.total_time_us? - a.total_time_us?)),
        wakeups: wakeups + relay.wakeups,
        sq_full_retries: relay.sq_full,
        dgram_len: if dgram_len.0 == usize::MAX { (0, 0) } else { dgram_len },
        receiver: peer.receiver,
        quic: peer.quic,
        declined,
        errors,
    })
}

/// Conventional GPU-application path (M5 `launch-copy`): per message, launch a
/// kernel that generates the payload into device memory, `cudaMemcpyAsync` it
/// into a pinned host buffer, synchronize, then `send(2)`. No persistent kernel
/// and no shared-memory signalling. The timed interval matches the engine's:
/// from just before the launch until the receiver's verdict arrives. CUDA's
/// default scheduling spins in `cudaStreamSynchronize`, which matches the
/// busy-poll policy of the other modes.
fn run_launch_copy(cfg: &RrConfig, mut t: Box<dyn Transport>) -> Result<RrReport, Box<dyn std::error::Error>> {
    let total = cfg.warmup as u64 + cfg.requests as u64;
    let fd = t.fd();
    let dev = gtq_cuda::DevBuf::new(cfg.slot_size as usize)?;
    let host = PinnedBuf::new(cfg.slot_size as usize)?;
    unsafe { std::ptr::write_bytes(host.host_ptr(), POISON, host.len()) };
    if let Some(c) = cfg.cpu_main {
        sys::pin_current_thread(c)?;
    }
    let mut errors = Errors::default();
    let mut lat_ns = Vec::with_capacity(cfg.requests as usize);
    let (mut t_main0, mut wall0) = (0u64, Instant::now());
    let (mut pu0, mut ps0) = (0, 0);
    let mut dgram_len = (usize::MAX, 0usize);

    for seq in 0..total {
        if seq == cfg.warmup as u64 {
            t_main0 = sys::thread_cpu_ns();
            (pu0, ps0) = sys::process_cpu_us();
            wall0 = Instant::now();
        }
        let slot = unsafe { std::slice::from_raw_parts_mut(host.host_ptr(), host.len()) };
        let n = t.prepare(seq, slot)?; // gen: length only, payload untouched
        dgram_len = (dgram_len.0.min(n), dgram_len.1.max(n));

        let t0 = Instant::now();
        gtq_cuda::gen_launch_copy(host.host_ptr(), &dev, seq, n as u32, cfg.compute_ns)?;
        let rc = unsafe { libc::send(fd, host.host_ptr().cast(), n, 0) };
        if rc != n as isize {
            errors.relay_send_errors += 1;
        }
        unsafe { std::ptr::write_bytes(host.host_ptr(), POISON, n) }; // lifetime check
        let got = loop {
            match t.poll_response(seq)? {
                Some(ok) => {
                    if !ok {
                        errors.bad_status += 1;
                    }
                    break true;
                }
                None if t0.elapsed() > cfg.timeout => break false,
                None => {}
            }
        };
        let dt = t0.elapsed().as_nanos() as u64;
        if !got {
            errors.timeouts += 1;
            break;
        }
        if seq >= cfg.warmup as u64 {
            lat_ns.push(dt);
        }
    }
    let wall_s = wall0.elapsed().as_secs_f64();
    let cpu_main_ns = sys::thread_cpu_ns() - t_main0;
    let (pu1, ps1) = sys::process_cpu_us();
    errors.stale_responses = t.stale_responses();
    let expected = if errors.timeouts == 0 { total } else { lat_ns.len() as u64 + cfg.warmup as u64 };
    let peer = t.finish()?;
    if let Some(r) = &peer.receiver {
        errors.receiver_unclean = !(r.clean() && r.rx == expected);
    }
    lat_ns.sort_unstable();
    Ok(RrReport {
        proto: cfg.proto,
        mode: cfg.mode,
        opt: cfg.opt,
        prestage_hits: 0,
        prestage_misses: 0,
        requests: lat_ns.len() as u32,
        lat_ns,
        wall_s,
        cpu_main_ns,
        cpu_relay_ns: 0,
        cpu_proc_user_us: pu1 - pu0,
        cpu_proc_sys_us: ps1 - ps0,
        sqpoll_work_us: None,
        sqpoll_total_us: None,
        wakeups: 0,
        sq_full_retries: 0,
        dgram_len: if dgram_len.0 == usize::MAX { (0, 0) } else { dgram_len },
        receiver: peer.receiver,
        quic: None,
        declined: 0,
        errors,
    })
}
