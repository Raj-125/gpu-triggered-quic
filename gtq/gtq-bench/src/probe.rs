//! Rust port of the M1 decision-gate probe (T1-T5): a single GPU thread
//! authors SQEs in the live SQPOLL ring; the CPU only reaps CQEs and, when
//! the GPU asks, issues `IORING_ENTER_SQ_WAKEUP`.
use std::{
    fmt,
    net::UdpSocket,
    os::fd::AsRawFd,
    sync::atomic::{AtomicBool, AtomicU64, Ordering::*},
    time::{Duration, Instant},
};

use gtq_cuda::{abi, Ctrl, Pinned, PinnedBuf, ProbeParams};
use gtq_uring::{Config, Ring, WakeOutcome};

use crate::sqdev::map_sq_to_gpu;

const POISON: u8 = 0xDD;

#[derive(Debug, Clone)]
pub struct ProbeConfig {
    pub sq_entries: u32,
    pub nslots: u32,
    pub payload: u32,
    pub rx_window: u32,
    pub idle_ms: u32,
    pub gpu_timeout: Duration,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        ProbeConfig {
            sq_entries: 8,
            nslots: 8,
            payload: 256,
            rx_window: 64,
            idle_ms: 20,
            gpu_timeout: Duration::from_secs(3),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Test {
    T1Nop,
    T2Send,
    T3Stress(u32),
    T4Idle,
    T5Backpressure,
    /// Sends to a closed port: error CQEs must be delivered and slots recycled.
    T6FailedSend,
    /// CQ overflow while the reaper is paused: every CQE still arrives exactly once.
    T7CqOverflow,
    /// Negative control: SQE written but tail never published -> must be detected.
    N1NoTail,
    /// Negative control (informational): no fences, relaxed tail store.
    N2NoFence(u32),
    /// Burst of sends into a sleeping poller: slot gate must hold under pressure.
    T8SlotGateBurst,
    /// Negative control: T8 without the slot gate -> must be detected.
    N3NoSlotGate,
}

impl Test {
    /// Negative controls corrupt ring/receiver state; run each in its own probe.
    pub fn needs_fresh_probe(self) -> bool {
        matches!(self, Test::N1NoTail | Test::N2NoFence(_) | Test::N3NoSlotGate)
    }
}

#[derive(Clone, Copy, Default)]
struct Opts {
    gap_ns: u64,
    defer_ns: u64,
    faults: u32,
    fd: Option<i32>,
    no_rx_window: bool,
    no_sync: bool,
}

#[derive(Debug)]
pub struct TestResult {
    pub title: String,
    pub pass: bool,
    pub lines: Vec<String>,
}

#[derive(Debug)]
pub struct ProbeOutcome {
    pub setup: Vec<String>,
    pub results: Vec<TestResult>,
    pub wake_syscalls: u64,
    pub wake_flag_stuck: u64,
    pub sqpoll_work_us: Option<i64>,
    pub gpu_error: u32,
    /// Outcome of a negative control (pass = the injected fault was detected).
    pub negative: bool,
}

impl ProbeOutcome {
    pub fn all_pass(&self) -> bool {
        // In a negative control a GPU error is an *observed* consequence of the
        // injected fault (reported in the test lines), not a harness failure.
        !self.results.is_empty() && self.results.iter().all(|r| r.pass) && (self.negative || self.gpu_error == abi::E_OK)
    }
}

fn mark(ok: bool) -> &'static str {
    if ok { "\x1b[32m✔\x1b[0m" } else { "\x1b[31m✘\x1b[0m" }
}

impl fmt::Display for ProbeOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "== Setup ==")?;
        for l in &self.setup {
            writeln!(f, "  {l}")?;
        }
        for r in &self.results {
            writeln!(f, "\n== {} ==", r.title)?;
            for (i, l) in r.lines.iter().enumerate() {
                if i == 0 { writeln!(f, "  {} {l}", mark(r.pass))? } else { writeln!(f, "    {l}")? }
            }
        }
        if self.gpu_error != abi::E_OK {
            writeln!(f, "  {} GPU error {}: {}", mark(false), self.gpu_error, abi::gpu_error_name(self.gpu_error))?;
        }
        writeln!(f, "\n== Summary ==")?;
        let verdict = match (self.negative, self.all_pass()) {
            (false, true) => "GPU-authored io_uring submission from Rust host: WORKS",
            (false, false) => "GPU-authored io_uring submission from Rust host: FAILED (see above)",
            (true, true) => "negative control behaved as expected",
            (true, false) => "negative control NOT as expected (see above)",
        };
        writeln!(f, "  {} {verdict}", mark(self.all_pass()))?;
        writeln!(
            f,
            "    CPU submit-side syscalls: {} (SQ_WAKEUP only, {} with flag still set after grace); CPU SQ tail writes: 0 (Sq consumed by into_gpu)",
            self.wake_syscalls, self.wake_flag_stuck
        )?;
        if let Some(us) = self.sqpoll_work_us {
            writeln!(f, "    SQPOLL thread work time (fdinfo SqWorkTime): {us} µs")?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct CpuStats {
    cqe_send: AtomicU64,
    cqe_nop: AtomicU64,
    cqe_err: AtomicU64,
    cqe_refused: AtomicU64,
    cq_flushes: AtomicU64,
    pause_reap: AtomicBool,
    wakeups: AtomicU64,
    wake_stuck: AtomicU64,
    rx: AtomicU64,
    rx_missing: AtomicU64,
    rx_reorder: AtomicU64,
    rx_corrupt: AtomicU64,
    rx_poison: AtomicU64,
    stop: AtomicBool,
}

fn wait_for(timeout: Duration, mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + timeout;
    while !f() {
        if Instant::now() > end {
            return false;
        }
        std::thread::yield_now();
    }
    true
}

pub fn run_probe(cfg: &ProbeConfig, tests: &[Test]) -> Result<ProbeOutcome, Box<dyn std::error::Error>> {
    assert!(cfg.nslots as usize <= abi::NSLOTS_MAX);
    let mut setup = Vec::new();

    // ring on our own memory, sq handed to the gpu
    let (ring, sq, cq) =
        Ring::setup(&Config { sq_entries: cfg.sq_entries, sq_thread_idle_ms: cfg.idle_ms, ..Default::default() })?;
    let info = ring.info();
    let sp = ring.sqpoll_stats()?;
    setup.push(format!(
        "{} io_uring_setup(SQPOLL|NO_MMAP|NO_SQARRAY) raw syscall: flags 0x{:x}, SQ {} / CQ {}, sq_thread_idle {} ms",
        mark(true),
        info.flags,
        info.sq_entries,
        info.cq_entries,
        info.sq_thread_idle_ms
    ));
    setup.push(format!("{} SQPOLL thread tid {} on CPU {}", mark(sp.thread_tid > 0), sp.thread_tid, sp.thread_cpu));
    let waker = ring.waker();
    let gsq = sq.into_gpu();

    let dev = gtq_cuda::device_info()?;
    setup.push(format!(
        "GPU: {} (sm_{}{}), pageableMemoryAccess={}",
        dev.name, dev.sm.0, dev.sm.1, dev.pageable_memory_access as u8
    ));
    let (reg, sq_dev) = map_sq_to_gpu(&ring, &gsq)?;
    setup.push(format!(
        "{} cudaHostRegister(live ring region, {} B) -> device base 0x{:x}",
        mark(true),
        ring.region().1,
        reg.dev_base()
    ));

    // control block, send buffers, sockets
    let ctrl: Pinned<Ctrl> = unsafe { Pinned::zeroed()? };
    let buf = PinnedBuf::new((cfg.nslots * cfg.payload) as usize)?;
    unsafe { std::ptr::write_bytes(buf.host_ptr(), POISON, buf.len()) };
    let rx = UdpSocket::bind("127.0.0.1:0")?;
    let tx = UdpSocket::bind("127.0.0.1:0")?;
    tx.connect(rx.local_addr()?)?;
    rx.set_read_timeout(Some(Duration::from_millis(100)))?;

    let st = CpuStats::default();
    let mut cq = cq;
    let payload = cfg.payload as usize;
    let nslots = cfg.nslots as u64;

    let results = std::thread::scope(|s| -> Result<Vec<TestResult>, Box<dyn std::error::Error>> {
        // reaper + wakeup helper (never touches the sq)
        s.spawn(|| {
            while !st.stop.load(Relaxed) {
                let req = ctrl.wake_req.load(Acquire);
                if req != ctrl.wake_served.load(Relaxed) {
                    match waker.wake(Duration::from_micros(200)) {
                        Ok(WakeOutcome::Woken) => {}
                        Ok(WakeOutcome::FlagStillSet) => _ = st.wake_stuck.fetch_add(1, Relaxed),
                        Err(e) => eprintln!("SQ_WAKEUP failed: {e}"),
                    }
                    st.wakeups.fetch_add(1, Relaxed);
                    ctrl.wake_served.store(req, Release);
                }
                if st.pause_reap.load(Relaxed) {
                    std::hint::spin_loop();
                    continue;
                }
                match cq.flush_overflow() {
                    Ok(true) => _ = st.cq_flushes.fetch_add(1, Relaxed),
                    Ok(false) => {}
                    Err(e) => eprintln!("CQ overflow flush failed: {e}"),
                }
                let n = cq.reap(|c| {
                    if c.user_data & abi::NOP_TAG != 0 {
                        (if c.res == 0 { &st.cqe_nop } else { &st.cqe_err }).fetch_add(1, Relaxed);
                        return;
                    }
                    let seq = c.user_data;
                    if c.res == payload as i32 {
                        st.cqe_send.fetch_add(1, Relaxed);
                    } else if c.res == -libc::ECONNREFUSED {
                        st.cqe_refused.fetch_add(1, Relaxed);
                    } else {
                        st.cqe_err.fetch_add(1, Relaxed);
                        eprintln!("send seq={seq} res={}", c.res);
                    }
                    // Buffer-lifetime check: poison the slot once the kernel is done with it.
                    let slot = (seq % nslots) as usize;
                    unsafe { std::ptr::write_bytes(buf.host_ptr().add(slot * payload), POISON, payload) };
                    ctrl.slot_done[slot].store(seq + 1, Release);
                });
                if n == 0 {
                    std::hint::spin_loop();
                }
            }
        });

        // udp receiver
        s.spawn(|| {
            let mut b = [0u8; 2048];
            let mut next = 0u64;
            while !st.stop.load(Relaxed) {
                let Ok(n) = rx.recv(&mut b) else { continue };
                let seq = u64::from_le_bytes(b[..8].try_into().unwrap());
                let poison = n >= 16 && b[..16].iter().all(|&x| x == POISON);
                let ok = n == payload && (8..payload).all(|k| b[k] == (seq.wrapping_mul(31) as usize + k) as u8);
                if poison {
                    st.rx_poison.fetch_add(1, Relaxed);
                } else if !ok {
                    st.rx_corrupt.fetch_add(1, Relaxed);
                }
                if poison || !ok {
                    // seq field not trustworthy; don't let it skew ordering stats
                } else if seq == next {
                    next += 1;
                } else if seq > next {
                    st.rx_missing.fetch_add(seq - next, Relaxed);
                    next = seq + 1;
                } else {
                    st.rx_reorder.fetch_add(1, Relaxed);
                }
                let r = st.rx.fetch_add(1, Relaxed) + 1;
                ctrl.rx_count.store(r as u32, Release);
            }
        });

        // tests (main thread drives the gpu)
        let seq = std::cell::Cell::new(0u64);
        let launch_with = |op: u32, count: u32, o: Opts| -> Result<(), gtq_cuda::CudaError> {
            let p = ProbeParams {
                op,
                nslots: cfg.nslots,
                count,
                payload_len: cfg.payload,
                fd: o.fd.unwrap_or(tx.as_raw_fd()),
                rx_window: if o.no_rx_window { 0 } else { cfg.rx_window },
                faults: o.faults,
                _pad: 0,
                seq_base: seq.get(),
                gap_ns: o.gap_ns,
                defer_wake_ns: o.defer_ns,
                timeout_ns: cfg.gpu_timeout.as_nanos() as u64,
                buf_dev: buf.dev_ptr() as u64,
                buf_host: buf.host_ptr() as u64,
            };
            gtq_cuda::launch_probe(&sq_dev, &ctrl, &p)?;
            if !o.no_sync {
                gtq_cuda::sync()?;
            }
            if op == abi::OP_SEND {
                seq.set(seq.get() + count as u64);
            }
            Ok(())
        };
        let launch = |op: u32, count: u32, gap_ns: u64, defer_ns: u64| {
            launch_with(op, count, Opts { gap_ns, defer_ns, ..Default::default() })
        };
        let ld = |a: &AtomicU64| a.load(Relaxed);
        let gpu_ok = || ctrl.gpu_error.load(Acquire) == abi::E_OK;
        let clean_rx = || ld(&st.rx_missing) + ld(&st.rx_reorder) + ld(&st.rx_corrupt) + ld(&st.rx_poison) == 0;
        let settle = |target: u64, t: Duration| {
            wait_for(t, || ld(&st.cqe_send) + ld(&st.cqe_err) >= target && ld(&st.rx) >= target)
        };

        let mut out = Vec::new();
        for &t in tests {
            let r = match t {
                Test::T1Nop => {
                    let n0 = ld(&st.cqe_nop);
                    launch(abi::OP_NOP, 1, 0, 0)?;
                    let pass = wait_for(Duration::from_secs(3), || ld(&st.cqe_nop) > n0) && gpu_ok();
                    TestResult {
                        title: "T1: GPU-authored NOP".into(),
                        pass,
                        lines: vec![
                            "NOP written by GPU, consumed by SQPOLL, CQE res=0".into(),
                            format!("wakeup syscalls so far {}", ld(&st.wakeups)),
                        ],
                    }
                }
                Test::T2Send => {
                    let (s0, r0) = (ld(&st.cqe_send), ld(&st.rx));
                    launch(abi::OP_SEND, 1, 0, 0)?;
                    let pass = settle(seq.get(), Duration::from_secs(3))
                        && ld(&st.cqe_send) - s0 == 1
                        && ld(&st.rx) - r0 == 1
                        && clean_rx()
                        && gpu_ok();
                    TestResult {
                        title: "T2: one GPU-authored UDP send".into(),
                        pass,
                        lines: vec![
                            format!("SEND {} B -> {}, CQE res={}, receiver payload intact", cfg.payload, rx.local_addr()?, cfg.payload),
                        ],
                    }
                }
                Test::T3Stress(n) => {
                    let (s0, r0, reload0, e0) = (ld(&st.cqe_send), ld(&st.rx), ld(&ctrl.head_reloads), ld(&st.cqe_err));
                    let (full0, slot0) = (ld(&ctrl.sq_full_spins), ld(&ctrl.slot_wait_spins));
                    let t0 = Instant::now();
                    launch(abi::OP_SEND, n, 0, 0)?;
                    let settled = settle(seq.get(), Duration::from_secs(10));
                    let secs = t0.elapsed().as_secs_f64();
                    let (ds, dr) = (ld(&st.cqe_send) - s0, ld(&st.rx) - r0);
                    let pass = settled && ds == n as u64 && dr == n as u64 && ld(&st.cqe_err) == e0 && clean_rx() && gpu_ok();
                    TestResult {
                        title: format!("T3: {n} GPU-authored sends through a {}-entry SQ, {} buffer slots", info.sq_entries, cfg.nslots),
                        pass,
                        lines: vec![
                            "all sends completed and received in order, no corruption/poison".into(),
                            format!(
                                "{ds} CQEs, {dr} datagrams, missing {}, reordered {}, corrupt {}, poison {}, cqe errors {}",
                                ld(&st.rx_missing), ld(&st.rx_reorder), ld(&st.rx_corrupt), ld(&st.rx_poison), ld(&st.cqe_err)
                            ),
                            format!(
                                "SQ wraparounds {}, khead PCIe reloads {} ({:.2}/send), SQ-full spins {}, slot-wait spins {}",
                                n / info.sq_entries,
                                ld(&ctrl.head_reloads) - reload0,
                                (ld(&ctrl.head_reloads) - reload0) as f64 / n as f64,
                                ld(&ctrl.sq_full_spins) - full0,
                                ld(&ctrl.slot_wait_spins) - slot0
                            ),
                            format!("{:.0} sends/s end-to-end (one GPU thread, flow-controlled; not a perf number)", n as f64 / secs),
                        ],
                    }
                }
                Test::T4Idle => {
                    let mut lines = vec![];
                    let mut pass = true;
                    for (gap_ms, n) in [(3 * cfg.idle_ms, 10u32), (cfg.idle_ms / 10, 10u32)] {
                        let (w0, s0) = (ld(&st.wakeups), ld(&st.cqe_send));
                        launch(abi::OP_SEND, n, gap_ms as u64 * 1_000_000, 0)?;
                        let ok = settle(seq.get(), Duration::from_secs(3)) && ld(&st.cqe_send) - s0 == n as u64 && clean_rx() && gpu_ok();
                        let w = ld(&st.wakeups) - w0;
                        // Gap > idle: exactly one wakeup per send. Gap < idle: none.
                        let expect = if gap_ms > cfg.idle_ms { n as u64 } else { 0 };
                        pass &= ok && w == expect;
                        lines.push(format!("{n} sends, {gap_ms} ms gaps -> {w} wakeup syscalls (expected {expect})"));
                    }
                    lines.insert(0, "sleeping poller woken exactly once per send; awake poller never".into());
                    TestResult { title: format!("T4: idle gaps vs sq_thread_idle = {} ms", cfg.idle_ms), pass, lines }
                }
                Test::T5Backpressure => {
                    std::thread::sleep(Duration::from_millis(3 * cfg.idle_ms as u64));
                    let n = 64u32;
                    let (full0, nop0, w0) = (ld(&ctrl.sq_full_spins), ld(&st.cqe_nop), ld(&st.wakeups));
                    ctrl.max_sq_inflight.store(0, Relaxed);
                    launch(abi::OP_NOP, n, 0, 5_000_000)?;
                    let done = wait_for(Duration::from_secs(3), || ld(&st.cqe_nop) - nop0 >= n as u64);
                    let full = ld(&ctrl.sq_full_spins) - full0;
                    let w = ld(&st.wakeups) - w0;
                    let pass = done && ld(&st.cqe_nop) - nop0 == n as u64 && ld(&st.cqe_err) == 0 && full > 0 && gpu_ok();
                    TestResult {
                        title: "T5: SQ-full backpressure (burst into a sleeping poller)".into(),
                        pass,
                        lines: vec![
                            "SQ filled, GPU waited on khead, all NOPs completed exactly once".into(),
                            format!(
                                "{n} NOPs, max SQ in flight {}/{}, SQ-full spins {full}, wakeup syscalls {w} (M1: 2-5)",
                                ctrl.max_sq_inflight.load(Relaxed),
                                info.sq_entries
                            ),
                        ],
                    }
                }
                Test::T6FailedSend => {
                    // A port nobody listens on: after the first datagram the
                    // ICMP port-unreachable makes later sends fail.
                    let dead_addr = UdpSocket::bind("127.0.0.1:0")?.local_addr()?;
                    let bad = UdpSocket::bind("127.0.0.1:0")?;
                    bad.connect(dead_addr)?;
                    let n = 3 * cfg.nslots;
                    let tot = || ld(&st.cqe_send) + ld(&st.cqe_err) + ld(&st.cqe_refused);
                    let (t0, ref0) = (tot(), ld(&st.cqe_refused));
                    launch_with(
                        abi::OP_SEND,
                        n,
                        Opts { fd: Some(bad.as_raw_fd()), no_rx_window: true, gap_ns: 200_000, ..Default::default() },
                    )?;
                    let done = wait_for(Duration::from_secs(3), || tot() - t0 >= n as u64);
                    let refused = ld(&st.cqe_refused) - ref0;
                    let pass = done && tot() - t0 == n as u64 && refused >= 1 && gpu_ok();
                    TestResult {
                        title: format!("T6: {n} GPU-authored sends to a closed port ({dead_addr})"),
                        pass,
                        lines: vec![
                            "every SQE got a CQE; ECONNREFUSED surfaced as res<0; slots still recycled".into(),
                            format!(
                                "{} CQEs: {refused} x -ECONNREFUSED, {} x success (UDP reports the ICMP error on the next send, then clears it)",
                                tot() - t0,
                                tot() - t0 - refused
                            ),
                        ],
                    }
                }
                Test::T7CqOverflow => {
                    let n = 4 * info.cq_entries;
                    let (nop0, fl0, pub0) = (ld(&st.cqe_nop), ld(&st.cq_flushes), ctrl.published.load(Acquire));
                    st.pause_reap.store(true, Relaxed);
                    launch_with(abi::OP_NOP, n, Opts { no_sync: true, ..Default::default() })?;
                    std::thread::sleep(Duration::from_millis(50));
                    let overflow_seen = ring.sq_flags() & gtq_uring::IORING_SQ_CQ_OVERFLOW != 0;
                    let consumed_while_full = ctrl.published.load(Acquire) - pub0;
                    st.pause_reap.store(false, Relaxed);
                    gtq_cuda::sync()?;
                    let done = wait_for(Duration::from_secs(3), || ld(&st.cqe_nop) - nop0 >= n as u64);
                    std::thread::sleep(Duration::from_millis(20)); // no late duplicates
                    let got = ld(&st.cqe_nop) - nop0;
                    let pass = done && got == n as u64 && overflow_seen && ld(&st.cq_flushes) > fl0 && gpu_ok();
                    TestResult {
                        title: format!("T7: CQ overflow ({n} NOPs into a {}-entry CQ, reaper paused)", info.cq_entries),
                        pass,
                        lines: vec![
                            "kernel kept overflowed CQEs (NODROP); flushed via GETEVENTS; each reaped exactly once".into(),
                            format!(
                                "overflow flag seen: {overflow_seen}; GPU published {consumed_while_full}/{n} SQEs while reaping was paused; {got}/{n} CQEs; {} flush syscalls",
                                ld(&st.cq_flushes) - fl0
                            ),
                        ],
                    }
                }
                Test::N1NoTail => {
                    let n0 = ld(&st.cqe_nop);
                    launch_with(abi::OP_NOP, 1, Opts { faults: abi::FAULT_NO_TAIL, ..Default::default() })?;
                    std::thread::sleep(Duration::from_millis(200));
                    let got = ld(&st.cqe_nop) - n0;
                    TestResult {
                        title: "N1 (negative control): SQE written, tail never published".into(),
                        pass: got == 0,
                        lines: vec![
                            "fault detected: kernel never consumed the unpublished SQE".into(),
                            format!("{got} CQEs after 200 ms (expected 0)"),
                        ],
                    }
                }
                Test::T8SlotGateBurst | Test::N3NoSlotGate => {
                    // Poller asleep + wakeups held back 5 ms: the GPU fills all
                    // slots and the SQ, so the next payload targets a slot whose
                    // send has not even been consumed yet.
                    let negative = t == Test::N3NoSlotGate;
                    std::thread::sleep(Duration::from_millis(3 * cfg.idle_ms as u64));
                    let n = 8 * cfg.nslots;
                    let (s0, r0, slot0) = (ld(&st.cqe_send), ld(&st.rx), ld(&ctrl.slot_wait_spins));
                    let faults = if negative { abi::FAULT_NO_SLOT_GATE } else { 0 };
                    launch_with(abi::OP_SEND, n, Opts { defer_ns: 5_000_000, faults, ..Default::default() })?;
                    let settled = settle(seq.get(), Duration::from_secs(3));
                    let anomalies = [&st.rx_missing, &st.rx_reorder, &st.rx_corrupt, &st.rx_poison].map(ld);
                    let bad = anomalies.iter().sum::<u64>();
                    let detail = format!(
                        "{n} sends, {} CQEs, {} datagrams: missing {}, reordered/dup {}, corrupt {}, poison {}; slot-wait spins {}",
                        ld(&st.cqe_send) - s0,
                        ld(&st.rx) - r0,
                        anomalies[0],
                        anomalies[1],
                        anomalies[2],
                        anomalies[3],
                        ld(&ctrl.slot_wait_spins) - slot0
                    );
                    if negative {
                        TestResult {
                            title: "N3 (negative control): buffers reused before their CQE (sleeping-poller burst)".into(),
                            pass: bad > 0,
                            lines: vec![
                                if bad > 0 { "fault detected by receiver/poison checks".into() } else { "fault NOT detected (checks too weak)".into() },
                                detail,
                            ],
                        }
                    } else {
                        TestResult {
                            title: "T8: slot gate under pressure (send burst into a sleeping poller)".into(),
                            pass: settled && bad == 0 && ld(&st.cqe_send) - s0 == n as u64 && gpu_ok(),
                            lines: vec!["GPU waited for CQEs before reusing buffers; all payloads intact".into(), detail],
                        }
                    }
                }
                Test::N2NoFence(n) => {
                    let fault = abi::FAULT_NO_FENCE;
                    launch_with(abi::OP_SEND, n, Opts { faults: fault, ..Default::default() })?;
                    settle(seq.get(), Duration::from_secs(5));
                    let anomalies = [&st.rx_missing, &st.rx_reorder, &st.rx_corrupt, &st.rx_poison].map(ld);
                    let gerr = ctrl.gpu_error.load(Acquire);
                    let detected = anomalies.iter().sum::<u64>() > 0 || ld(&st.cqe_err) > 0 || gerr != abi::E_OK;
                    let detail = format!(
                        "{n} sends: missing {}, reordered/dup {}, corrupt {}, poison {}, cqe errors {}, GPU stall: {}",
                        anomalies[0],
                        anomalies[1],
                        anomalies[2],
                        anomalies[3],
                        ld(&st.cqe_err),
                        if gerr == abi::E_OK { "no".to_string() } else { abi::gpu_error_name(gerr).to_string() }
                    );
                    TestResult {
                        title: "N2 (negative control, informational): no fences, relaxed tail store".into(),
                        pass: true,
                        lines: vec![
                            if detected { "ordering violation OBSERVED".into() } else { "no violation observed this run (fences still required by the CUDA memory model)".into() },
                            detail,
                        ],
                    }
                }
            };
            out.push(r);
            if !gpu_ok() {
                break;
            }
        }
        st.stop.store(true, Relaxed);
        Ok(out)
    })?;

    let sp = ring.sqpoll_stats().ok();
    let outcome = ProbeOutcome {
        setup,
        results,
        wake_syscalls: st.wakeups.load(Relaxed),
        wake_flag_stuck: st.wake_stuck.load(Relaxed),
        sqpoll_work_us: sp.and_then(|s| s.work_time_us),
        gpu_error: ctrl.gpu_error.load(Acquire),
        negative: tests.iter().any(|t| t.needs_fresh_probe()),
    };
    drop(reg); // unregister before the ring memory can be unmapped
    drop(gsq);
    Ok(outcome)
}
