//! GPU-generated UDP stream (M5, TA feedback): the persistent GPU kernel emits
//! messages at its own pace, and its output is the UDP payload. There is no
//! per-message CPU doorbell; the CPU never prepares or copies a payload.
//!
//! * GPU (`gtq_stream_kernel`): per event, optionally filtered by a
//!   data-dependent predicate (`emit_pct`): wait for the buffer slot and the
//!   receiver window, generate the payload, then push an SQE (`gpu-direct`)
//!   or advance `ready` (relay modes), publishing once per `batch` messages.
//! * Driver thread (all modes): reaps CQEs (completing slots), forwards the
//!   receiver's cumulative ACKs into the GPU's flow window, services wakeups.
//! * Relay thread (`cpu-send` / `cpu-uring`): sends every published message.
//! * `launch-copy`: the conventional path, one kernel launch + D2H copy +
//!   `send(2)` per message, with the same window.
//!
//! Correctness is end to end: the receiver verifies every byte of every
//! message, its order and its count; each send has exactly one CQE, in order.
use std::{
    fmt,
    io::ErrorKind,
    net::UdpSocket,
    os::fd::AsRawFd,
    path::Path,
    sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*},
    time::{Duration, Instant},
};

use gtq_cuda::{abi, Ctrl, Pinned, PinnedBuf, RrChan, SqDev, StreamParams};
use gtq_uring::{Config, CpuSq, Ring, Sqe};
use gtq_wire::{RecvStats, POISON, STOP_SEQ};

use crate::{
    rr::{Mode, Opt, Peer, Proto},
    sqdev::map_sq_to_gpu,
    sys,
    transport::{stop_request, RecvSpec, Receiver},
};

#[derive(Debug, Clone)]
pub struct StreamConfig {
    pub mode: Mode,
    /// Uses the gen modifiers (`+v16`, `+lanefence`, `+relaxedgen`).
    pub opt: Opt,
    /// Events in the timed phase (messages = events × emit_pct%).
    pub events: u64,
    pub warmup_events: u64,
    pub payload: u32,
    pub nslots: u32,
    pub slot_size: u32,
    pub sq_entries: u32,
    pub sq_idle_ms: u32,
    /// Max messages in flight beyond the receiver's cumulative ACK.
    pub window: u32,
    /// The receiver ACKs every K messages.
    pub ack_every: u32,
    /// Messages per tail/ready publish.
    pub batch: u32,
    /// Data-dependent emission: % of events that produce a message.
    pub emit_pct: u32,
    pub compute_ns: u64,
    pub timeout: Duration,
    pub cpu_main: Option<usize>,
    pub cpu_relay: Option<usize>,
    pub cpu_sq: Option<u32>,
    pub peer: Peer,
    /// Receiver: datagrams per receive syscall (1 = recvfrom, >1 = recvmmsg).
    pub recv_batch: u32,
    /// Receiver: UDP GRO (coalesced receive; each datagram still verified).
    pub recv_gro: bool,
    /// Sender SO_SNDBUF in bytes (None = system default). Small values force
    /// send back-pressure, which makes io_uring complete sends out of order.
    pub sndbuf: Option<u32>,
}

impl Default for StreamConfig {
    fn default() -> Self {
        StreamConfig {
            mode: Mode::GpuDirect,
            opt: Opt::BEST,
            events: 1_000_000,
            warmup_events: 20_000,
            payload: 256,
            nslots: 64,
            slot_size: 2048,
            sq_entries: 64,
            sq_idle_ms: 20,
            window: 256,
            ack_every: 16,
            batch: 1,
            emit_pct: 100,
            compute_ns: 0,
            timeout: Duration::from_secs(2),
            cpu_main: None,
            cpu_relay: None,
            cpu_sq: None,
            peer: Peer::InProcess,
            recv_batch: 1,
            recv_gro: false,
            sndbuf: None,
        }
    }
}

/// Messages produced by `events` events under the emission predicate
/// (must match the kernel: `splitmix64(e ^ 0xE5E5E5E5) % 100 < emit_pct`).
pub fn expected_messages(events: u64, emit_pct: u32) -> u64 {
    if emit_pct >= 100 {
        return events;
    }
    (0..events).filter(|&e| gtq_wire::splitmix64(e ^ 0xE5E5_E5E5) % 100 < emit_pct as u64).count() as u64
}

#[derive(Debug, Default, Clone)]
pub struct StreamErrors {
    pub stalled: u64,
    pub send_errors: u64,
    pub cqe_errors: u64,
    /// A CQE for messages that already completed, or overlapping the
    /// completed prefix (duplicate/stale): a real bookkeeping error.
    pub cqe_out_of_order: u64,
    pub gpu_error: u32,
    pub gpu_count_mismatch: u64,
    pub receiver_unclean: bool,
}

impl StreamErrors {
    pub fn total(&self) -> u64 {
        self.stalled
            + self.send_errors
            + self.cqe_errors
            + self.cqe_out_of_order
            + self.gpu_error as u64
            + self.gpu_count_mismatch
            + self.receiver_unclean as u64
    }
}

#[derive(Debug, Clone)]
pub struct StreamReport {
    pub mode: Mode,
    pub opt: Opt,
    pub batch: u32,
    pub emit_pct: u32,
    pub payload: u32,
    pub events: u64,
    pub messages: u64,
    pub wall_s: f64,
    pub cpu_main_ns: u64,
    pub cpu_relay_ns: u64,
    pub cpu_proc_us: i64,
    pub sqpoll_work_us: Option<i64>,
    pub publishes: u64,
    pub window_waits: u64,
    /// CQEs that arrived ahead of the in-order completion prefix (handled)
    pub cqe_reordered: u64,
    /// GPU re-reads (PCIe round trips) of the completion count / receiver ACK count
    pub done_reloads: u64,
    pub rx_reloads: u64,
    /// GPU-side time of the timed launch (ns): total, waiting for completions, publishing
    pub gpu_total_ns: u64,
    pub gpu_gate_ns: u64,
    pub gpu_commit_ns: u64,
    pub wakeups: u64,
    pub receiver: Option<RecvStats>,
    pub errors: StreamErrors,
}

impl StreamReport {
    pub fn rate(&self) -> f64 {
        self.messages as f64 / self.wall_s
    }
    pub fn ok(&self) -> bool {
        self.errors.total() == 0 && self.messages > 0
    }
    pub const CSV_HEADER: &'static str = "mode,opt,batch,emit_pct,payload,events,messages,msgs_per_s,\
cpu_main_us_per_msg,cpu_relay_us_per_msg,proc_cpu_us_per_msg,sqpoll_work_us_per_msg,recv_cpu_us_per_msg,\
publishes,window_waits,wakeups,errors";
    pub fn csv_row(&self) -> String {
        let n = self.messages as f64;
        format!(
            "{},{},{},{},{},{},{},{:.0},{:.3},{:.3},{:.3},{},{},{},{},{},{}",
            self.mode.name(),
            self.opt.name(),
            self.batch,
            self.emit_pct,
            self.payload,
            self.events,
            self.messages,
            self.rate(),
            self.cpu_main_ns as f64 / 1e3 / n,
            self.cpu_relay_ns as f64 / 1e3 / n,
            self.cpu_proc_us as f64 / n,
            self.sqpoll_work_us.map_or(String::new(), |w| format!("{:.3}", w as f64 / n)),
            self.receiver.as_ref().map_or(String::new(), |r| format!("{:.3}", (r.cpu_user_us + r.cpu_sys_us) as f64 / n)),
            self.publishes,
            self.window_waits,
            self.wakeups,
            self.errors.total()
        )
    }
}

impl fmt::Display for StreamReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mark = if self.ok() { "\x1b[32m✔\x1b[0m" } else { "\x1b[31m✘\x1b[0m" };
        let n = self.messages as f64;
        writeln!(
            f,
            "== gen-stream {} [opt={} batch={} emit={}% payload={} B] : {} events -> {} messages ==",
            self.mode.name(),
            self.opt.name(),
            self.batch,
            self.emit_pct,
            self.payload,
            self.events,
            self.messages
        )?;
        writeln!(f, "  {mark} correctness: {} errors {:?}", self.errors.total(), self.errors)?;
        writeln!(f, "    throughput: {:.0} messages/s ({:.2} µs/message)", self.rate(), 1e6 / self.rate())?;
        writeln!(
            f,
            "    CPU µs/msg: driver {:.3}, relay {:.3}, whole sender process {:.3}{}{}",
            self.cpu_main_ns as f64 / 1e3 / n,
            self.cpu_relay_ns as f64 / 1e3 / n,
            self.cpu_proc_us as f64 / n,
            self.sqpoll_work_us.map_or(String::new(), |w| format!(", SQPOLL work {:.3}", w as f64 / n)),
            self.receiver
                .as_ref()
                .map_or(String::new(), |r| format!(", receiver {:.3}", (r.cpu_user_us + r.cpu_sys_us) as f64 / n))
        )?;
        writeln!(
            f,
            "    publishes {} ({:.2} msgs/publish), window waits {}, SQ wakeups {}, GPU re-reads: completed {} rx {}, reordered CQEs {}",
            self.publishes,
            if self.publishes > 0 { n / self.publishes as f64 } else { 0.0 },
            self.window_waits,
            self.wakeups,
            self.done_reloads,
            self.rx_reloads,
            self.cqe_reordered
        )?;
        if self.gpu_total_ns > 0 {
            let t = self.gpu_total_ns as f64;
            writeln!(
                f,
                "    GPU time: {:.3} µs/msg total, {:.0}% waiting for completions, {:.0}% publishing (barrier+SQE)",
                t / 1e3 / n,
                100.0 * self.gpu_gate_ns as f64 / t,
                100.0 * self.gpu_commit_ns as f64 / t
            )?;
        }
        Ok(())
    }
}

/// Shared, thread-safe view of the send slots.
#[derive(Clone, Copy)]
struct Slots {
    base: usize,
    nslots: u64,
    size: usize,
}

impl Slots {
    fn ptr(self, seq: u64) -> *mut u8 {
        (self.base + (seq % self.nslots) as usize * self.size) as *mut u8
    }
}

pub fn run_stream(cfg: &StreamConfig) -> Result<StreamReport, Box<dyn std::error::Error>> {
    // Per-slot completion words exist for 64 slots; with +cgate the GPU gates
    // on one in-order counter, so the ring can be much deeper (more batches in
    // flight, no pipeline bubble).
    assert!(
        cfg.nslots as usize <= abi::NSLOTS_MAX || (cfg.opt.cgate && cfg.nslots <= 4096),
        "nslots <= {} (or <= 4096 with +cgate)",
        abi::NSLOTS_MAX
    );
    let per_slot_done = cfg.nslots as usize <= abi::NSLOTS_MAX;
    assert!(cfg.batch >= 1 && cfg.batch < cfg.nslots && cfg.batch <= cfg.sq_entries);
    assert!(cfg.payload >= 16 && cfg.payload <= cfg.slot_size && cfg.slot_size.is_multiple_of(16));
    let len = cfg.payload as usize;
    let gso = cfg.opt.gso && cfg.mode != Mode::LaunchCopy;
    if gso {
        assert!(cfg.opt.cgate, "+gso requires +cgate (completions advance by whole runs)");
        assert!(cfg.batch <= 64 && cfg.batch as usize * len <= 65000, "GSO run too large");
        // contiguous payloads: each must start aligned for the GPU's stores
        let align = if cfg.opt.v16 { 16 } else { 8 };
        assert!(len.is_multiple_of(align), "GSO payload stride must keep {align}-byte alignment");
    }
    // The flow window bounds the bytes in flight to the receiver; beyond its
    // socket buffer (4 MiB rmem, roughly half usable for payload) the kernel
    // drops datagrams and the run is unclean (seen with window 8192 x 1 KiB).
    const RX_BUDGET: u64 = 2 << 20;
    if cfg.window as u64 * cfg.payload as u64 > RX_BUDGET {
        return Err(format!(
            "window {} x payload {} B exceeds the receiver buffer budget ({} KiB): lower --window",
            cfg.window,
            cfg.payload,
            RX_BUDGET >> 10
        )
        .into());
    }
    if cfg.opt.blockgen && cfg.mode != Mode::LaunchCopy {
        assert!(cfg.emit_pct >= 100, "+blockgen needs emit_pct = 100");
        assert!(cfg.batch <= 32 && cfg.nslots.is_multiple_of(cfg.batch), "+blockgen: batch <= 32, nslots % batch == 0");
        assert!(cfg.warmup_events.is_multiple_of(cfg.batch as u64), "+blockgen: warmup_events % batch == 0");
        assert!(cfg.opt.cgate, "+blockgen gates on the in-order completion count (+cgate)");
    }
    // GSO: payloads back to back (stride = payload) so a run is one buffer.
    let stride = if gso { cfg.payload } else { cfg.slot_size };
    let warm_msgs = expected_messages(cfg.warmup_events, cfg.emit_pct);
    let timed_msgs = expected_messages(cfg.events, cfg.emit_pct);
    let total_msgs = warm_msgs + timed_msgs;

    // receiver + socket
    let recv = Receiver::start_spec(&RecvSpec {
        peer: &cfg.peer,
        proto: Proto::Gen,
        len,
        certs: Path::new(""),
        ack_every: cfg.ack_every,
        recv_batch: cfg.recv_batch,
        gro: cfg.recv_gro,
    })?;
    let sock = UdpSocket::bind("127.0.0.1:0")?;
    sock.connect(recv.addr)?;
    sock.set_nonblocking(true)?;
    let fd = sock.as_raw_fd();
    if let Some(b) = cfg.sndbuf {
        let v = b as libc::c_int;
        unsafe { libc::setsockopt(fd, libc::SOL_SOCKET, libc::SO_SNDBUF, (&v as *const libc::c_int).cast(), 4) };
    }
    if gso {
        let seg = cfg.payload as libc::c_int;
        let rc = unsafe {
            libc::setsockopt(fd, libc::SOL_UDP, libc::UDP_SEGMENT, (&seg as *const libc::c_int).cast(), 4)
        };
        if rc != 0 {
            return Err(format!("UDP_SEGMENT: {}", std::io::Error::last_os_error()).into());
        }
    }

    // ring
    let direct = cfg.mode == Mode::GpuDirect;
    let ring_parts = if cfg.mode.uses_ring() {
        Some(Ring::setup(&Config {
            sq_entries: cfg.sq_entries,
            cq_entries: Some((2 * cfg.sq_entries.max(cfg.nslots)).min(32768)),
            sq_thread_idle_ms: cfg.sq_idle_ms,
            sq_thread_cpu: cfg.cpu_sq,
        })?)
    } else {
        None
    };
    let (mut cpu_sq, mut gpu_map, mut cq, mut ring) = (None::<CpuSq>, None, None, None);
    if let Some((r, sq, c)) = ring_parts {
        if cfg.opt.fixed {
            r.register_files(&[fd])?;
        }
        if direct {
            let gsq = sq.into_gpu();
            gpu_map = Some((map_sq_to_gpu(&r, &gsq)?, gsq));
        } else {
            cpu_sq = Some(sq.into_cpu());
        }
        cq = Some(c);
        ring = Some(r);
    }
    let sq_dev = gpu_map
        .as_ref()
        .map_or(SqDev { khead: 0, ktail: 0, kflags: 0, sqes: 0, mask: 0, entries: 0 }, |((_, d), _)| *d);
    let waker = ring.as_ref().map(|r| r.waker());

    // shared memory
    let ctrl: Pinned<Ctrl> = unsafe { Pinned::zeroed()? };
    let chan: Pinned<RrChan> = unsafe { Pinned::zeroed()? };
    let buf = PinnedBuf::new(cfg.nslots as usize * stride as usize)?;
    unsafe { std::ptr::write_bytes(buf.host_ptr(), POISON, buf.len()) };
    let slots = Slots { base: buf.host_ptr() as usize, nslots: cfg.nslots as u64, size: stride as usize };
    let dev_buf = (cfg.mode == Mode::LaunchCopy).then(|| gtq_cuda::DevBuf::new(cfg.slot_size as usize)).transpose()?;

    let params = |events: u64, seq_base: u64| StreamParams {
        mode: cfg.mode.abi(),
        nslots: cfg.nslots,
        slot_size: stride,
        fd,
        opts: cfg.opt.bits()
            & (abi::RR_OPT_GEN_V16
                | abi::RR_OPT_GEN_LANEFENCE
                | abi::RR_OPT_GEN_RELAXED
                | abi::RR_OPT_GEN_CGATE
                | abi::RR_OPT_CPU_WAKECHECK
                | abi::RR_OPT_FIXED_FILE
                | abi::RR_OPT_GEN_WEAK
                | if gso { abi::RR_OPT_GEN_GSO } else { 0 }),
        payload_len: cfg.payload,
        window: cfg.window,
        emit_pct: cfg.emit_pct,
        batch: cfg.batch,
        _pad: 0,
        events,
        seq_base,
        compute_ns: cfg.compute_ns,
        timeout_ns: cfg.timeout.as_nanos() as u64,
        buf_dev: buf.dev_ptr() as u64,
        buf_host: buf.host_ptr() as u64,
    };

    let phase = AtomicU32::new(0); // 1 = timed, 2 = done
    let relay_stop = AtomicBool::new(false);
    let relay_sent = AtomicU64::new(0); // messages sent by the relay (all phases)
    let mut errors = StreamErrors::default();
    let mut wakeups = 0u64;
    let (mut cpu_main_ns, mut wall_s, mut cpu_proc_us) = (0u64, 0f64, 0i64);
    let mut sqpoll_work_us = None;
    let (mut publishes, mut window_waits, mut done_reloads, mut rx_reloads) = (0u64, 0u64, 0u64, 0u64);
    let mut gpu_t = (0u64, 0u64, 0u64);
    let mut cqe_reordered = 0u64;

    let relay_out = std::thread::scope(|s| -> Result<(u64, u64), Box<dyn std::error::Error + Send + Sync>> {
        // relay thread: sends published messages in order
        let relay = matches!(cfg.mode, Mode::CpuSend | Mode::CpuUring).then(|| {
            let mut cpu_sq = cpu_sq.take();
            let (chan, ctrl, phase, relay_stop, relay_sent) = (&chan, &ctrl, &phase, &relay_stop, &relay_sent);
            let (mode, cpu) = (cfg.mode, cfg.cpu_relay);
            let run_max = if gso { cfg.batch as u64 } else { 1 };
            let fixed = cfg.opt.fixed;
            s.spawn(move || {
                if let Some(c) = cpu {
                    let _ = sys::pin_current_thread(c);
                }
                let (mut next, mut send_errors) = (0u64, 0u64);
                let (mut seen, mut t0, mut t_cpu) = (0u32, 0u64, 0u64);
                loop {
                    let ready = chan.ready.load(Acquire);
                    if next >= ready {
                        let ph = phase.load(Relaxed);
                        if ph != seen {
                            if ph == 1 {
                                t0 = sys::thread_cpu_ns();
                            } else if ph == 2 {
                                t_cpu = sys::thread_cpu_ns() - t0;
                            }
                            seen = ph;
                        }
                        if relay_stop.load(Relaxed) {
                            break;
                        }
                        std::hint::spin_loop();
                        continue;
                    }
                    while next < ready {
                        // GSO: one send per contiguous run (never across the ring end)
                        let count = (ready - next).min(run_max).min(slots.nslots - next % slots.nslots);
                        let (p, bytes) = (slots.ptr(next), count as usize * len);
                        match mode {
                            Mode::CpuSend => {
                                if unsafe { libc::send(fd, p.cast(), bytes, 0) } != bytes as isize {
                                    send_errors += 1;
                                }
                                unsafe { std::ptr::write_bytes(p, POISON, bytes) }; // lifetime check
                                if per_slot_done {
                                    for s in next..next + count {
                                        ctrl.slot_done[(s % slots.nslots) as usize].store(s + 1, Release);
                                    }
                                }
                                ctrl.completed.store(next + count, Release);
                            }
                            Mode::CpuUring => {
                                let sq = cpu_sq.as_mut().unwrap();
                                let ud = if gso { next | (count << abi::GSO_COUNT_SHIFT) } else { next };
                                let sqe = if fixed {
                                    Sqe::send_fixed(0, p, bytes as u32, ud)
                                } else {
                                    Sqe::send(fd, p, bytes as u32, ud)
                                };
                                while sq.submit(&sqe).is_err() {
                                    std::hint::spin_loop();
                                }
                            }
                            _ => unreachable!(),
                        }
                        next += count;
                    }
                    relay_sent.store(next, Release);
                }
                (send_errors, t_cpu)
            })
        });

        // driver (this thread)
        if let Some(c) = cfg.cpu_main {
            sys::pin_current_thread(c)?;
        }
        // In-order completion prefix. io_uring may post CQEs out of order (a
        // send that hit a full socket buffer is retried later while the next
        // one completes at once), so runs completing ahead of the prefix wait
        // here; `completed` (what the GPU gates its buffer reuse on) only
        // advances over contiguous finished runs.
        let mut next_cqe = 0u64;
        let mut ahead: std::collections::BTreeMap<u64, u64> = Default::default();
        let debug_cqe = std::env::var_os("GTQ_DEBUG_CQE").is_some(); // print anomalous CQEs
        let mut rbuf = [0u8; 64];
        let mut rx = 0u64; // receiver's cumulative count

        // One phase: run until `end` messages are sent and completed locally.
        let mut run_phase = |events: u64, seq_base: u64, end: u64, errors: &mut StreamErrors| -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            if cfg.mode != Mode::LaunchCopy {
                let p = params(events, seq_base);
                if cfg.opt.blockgen {
                    gtq_cuda::launch_stream_block(&sq_dev, &ctrl, &chan, &p)
                } else {
                    gtq_cuda::launch_stream(&sq_dev, &ctrl, &chan, &p)
                }
                .map_err(|e| e.to_string())?;
            }
            let mut lc_next = seq_base; // launch-copy: next message
            let mut lc_event = 0u64;
            let mut last_progress = Instant::now();
            loop {
                let mut progressed = false;
                // receiver ACKs -> flow window
                loop {
                    match sock.recv(&mut rbuf) {
                        Ok(n) => {
                            if let Some((_, _, rt)) = gtq_wire::decode_response(&rbuf[..n]) {
                                if rt as u64 > rx {
                                    rx = rt as u64;
                                    ctrl.rx_count.store(rt, Release);
                                    progressed = true;
                                }
                            }
                        }
                        Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                        Err(e) => return Err(e.into()),
                    }
                }
                // CQEs -> slot completions
                if let Some(cq) = cq.as_mut() {
                    let n = cq.reap(|c| {
                        // user_data = first seq | count << 48 (count 0 means 1)
                        let first = c.user_data & ((1u64 << abi::GSO_COUNT_SHIFT) - 1);
                        let count = (c.user_data >> abi::GSO_COUNT_SHIFT).max(1);
                        if debug_cqe && (first != next_cqe || c.res != (count as usize * len) as i32) {
                            eprintln!("CQE first={first} count={count} res={} next={next_cqe} ahead={:?}", c.res, ahead.keys().take(4).collect::<Vec<_>>());
                        }
                        if first < next_cqe || ahead.contains_key(&first) {
                            errors.cqe_out_of_order += 1; // duplicate or stale
                        } else if first > next_cqe {
                            cqe_reordered += 1;
                            ahead.insert(first, count);
                        } else {
                            next_cqe = first + count;
                            while let Some(c) = ahead.remove(&next_cqe) {
                                next_cqe += c;
                            }
                        }
                        if c.res != (count as usize * len) as i32 {
                            errors.cqe_errors += 1;
                        }
                        // lifetime check: the kernel is done with the whole run
                        unsafe { std::ptr::write_bytes(slots.ptr(first), POISON, count as usize * len) };
                        if per_slot_done {
                            for s in first..first + count {
                                ctrl.slot_done[(s % slots.nslots) as usize].store(s + 1, Release);
                            }
                        }
                    });
                    if n > 0 {
                        ctrl.completed.store(next_cqe, Release); // contiguous prefix only
                    }
                    progressed |= n > 0;
                }
                // cpuwake: the driver (spinning anyway) watches NEED_WAKEUP
                if let (true, Some(w), Some((_, g)), Some(r)) = (direct && cfg.opt.cpuwake, waker.as_ref(), gpu_map.as_ref(), ring.as_ref()) {
                    if r.sq_flags() & gtq_uring::IORING_SQ_NEED_WAKEUP != 0 && g.pending() > 0 {
                        let _ = w.wake(Duration::from_micros(200));
                        wakeups += 1;
                    }
                }
                // GPU wakeup requests (gpu-direct)
                if let (true, Some(w)) = (direct, waker.as_ref()) {
                    let req = ctrl.wake_req.load(Acquire);
                    if req != ctrl.wake_served.load(Relaxed) {
                        let _ = w.wake(Duration::from_micros(200));
                        wakeups += 1;
                        ctrl.wake_served.store(req, Release);
                    }
                }
                // launch-copy: the CPU drives the GPU message by message
                if cfg.mode == Mode::LaunchCopy {
                    while lc_next < end && rx + cfg.window as u64 > lc_next {
                        let e = lc_event;
                        lc_event += 1;
                        if cfg.emit_pct < 100 && gtq_wire::splitmix64(e ^ 0xE5E5_E5E5) % 100 >= cfg.emit_pct as u64 {
                            continue;
                        }
                        let p = slots.ptr(lc_next);
                        gtq_cuda::gen_launch_copy(p, dev_buf.as_ref().unwrap(), lc_next, len as u32, cfg.compute_ns)
                            .map_err(|e| e.to_string())?;
                        if unsafe { libc::send(fd, p.cast(), len, 0) } != len as isize {
                            errors.send_errors += 1;
                        }
                        unsafe { std::ptr::write_bytes(p, POISON, len) };
                        lc_next += 1;
                        progressed = true;
                    }
                }
                let sent = match cfg.mode {
                    Mode::GpuDirect | Mode::CpuUring => next_cqe,
                    Mode::CpuSend => relay_sent.load(Acquire),
                    Mode::LaunchCopy => lc_next,
                };
                let gpu_done = cfg.mode == Mode::LaunchCopy || chan.done.load(Acquire) == end;
                if gpu_done && sent >= end {
                    return Ok(());
                }
                if progressed {
                    last_progress = Instant::now();
                } else if last_progress.elapsed() > cfg.timeout {
                    errors.stalled += 1;
                    return Ok(());
                }
            }
        };

        run_phase(cfg.warmup_events, 0, warm_msgs, &mut errors)?;
        if cfg.mode != Mode::LaunchCopy {
            gtq_cuda::sync().map_err(|e| e.to_string())?;
        }
        // timed phase
        phase.store(1, Relaxed);
        let t_main0 = sys::thread_cpu_ns();
        let (pu0, ps0) = sys::process_cpu_us();
        let sp0 = ring.as_ref().and_then(|r| r.sqpoll_stats().ok());
        let t0 = Instant::now();
        if errors.stalled == 0 {
            run_phase(cfg.events, warm_msgs, total_msgs, &mut errors)?;
        }
        // end-to-end: the receiver has processed everything when it answers STOP
        sock.send(&stop_request())?;
        let t_stop = Instant::now();
        loop {
            match sock.recv(&mut rbuf) {
                Ok(n) if gtq_wire::decode_response(&rbuf[..n]).is_some_and(|(s, _, _)| s == STOP_SEQ) => break,
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if t_stop.elapsed() > cfg.timeout {
                        errors.stalled += 1;
                        break;
                    }
                }
                Err(e) => return Err(e.into()),
            }
        }
        wall_s = t0.elapsed().as_secs_f64();
        cpu_main_ns = sys::thread_cpu_ns() - t_main0;
        let (pu1, ps1) = sys::process_cpu_us();
        cpu_proc_us = (pu1 - pu0) + (ps1 - ps0);
        let sp1 = ring.as_ref().and_then(|r| r.sqpoll_stats().ok());
        sqpoll_work_us = sp0.zip(sp1).and_then(|(a, b)| Some(b.work_time_us? - a.work_time_us?));
        phase.store(2, Relaxed);
        std::thread::sleep(Duration::from_millis(5));
        relay_stop.store(true, Relaxed);
        Ok(match relay {
            Some(h) => h.join().map_err(|_| "relay panicked")?,
            None => (0, 0),
        })
    });

    if cfg.mode != Mode::LaunchCopy {
        gtq_cuda::sync()?;
        publishes = chan.publishes.load(Acquire);
        window_waits = chan.window_waits.load(Acquire);
        done_reloads = chan.prestage_hits.load(Acquire);
        rx_reloads = chan.prestage_misses.load(Acquire);
        gpu_t = (
            ctrl.rx_wait_spins.load(Acquire),
            ctrl.slot_wait_spins.load(Acquire),
            ctrl.head_reloads.load(Acquire),
        );
        errors.gpu_count_mismatch = (errors.stalled == 0 && chan.done.load(Acquire) != total_msgs) as u64;
    }
    let (relay_send_errors, cpu_relay_ns) = relay_out.map_err(|e| e.to_string())?;
    errors.send_errors += relay_send_errors;
    errors.gpu_error = ctrl.gpu_error.load(Acquire);
    let (receiver, _) = recv.collect()?;
    if let Some(r) = &receiver {
        errors.receiver_unclean = !(r.clean() && r.rx == total_msgs);
    }
    drop(gpu_map);
    Ok(StreamReport {
        mode: cfg.mode,
        opt: cfg.opt,
        batch: cfg.batch,
        emit_pct: cfg.emit_pct,
        payload: cfg.payload,
        events: cfg.events,
        messages: timed_msgs,
        wall_s,
        cpu_main_ns,
        cpu_relay_ns,
        cpu_proc_us,
        sqpoll_work_us,
        publishes,
        window_waits,
        done_reloads,
        rx_reloads,
        cqe_reordered,
        gpu_total_ns: gpu_t.0,
        gpu_gate_ns: gpu_t.1,
        gpu_commit_ns: gpu_t.2,
        wakeups,
        receiver,
        errors,
    })
}
