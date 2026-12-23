//! Minimal raw `io_uring` for GPU-authored submission.
//!
//! The ring lives in memory *we* allocate (`IORING_SETUP_NO_MMAP`), so the
//! same pages can be registered with CUDA. Setup returns three handles:
//!
//! * [`Sq`]: the unique owner of the submission queue. It is consumed either
//!   by [`Sq::into_cpu`] (CPU submits) or by [`Sq::into_gpu`] (GPU submits).
//!   After `into_gpu` no CPU code can write the SQ tail, which enforces the
//!   "single SQ owner" invariant at the type level. (The `io-uring` crate is not
//!   used because its submit path always writes the tail.)
//! * [`Cq`]: the unique CQ consumer (manual reaping, optional blocking wait).
//! * [`Waker`]: cloneable `IORING_ENTER_SQ_WAKEUP` helper.
use std::{
    io,
    os::fd::RawFd,
    sync::{
        atomic::{fence, AtomicU32, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

// uapi constants (include/uapi/linux/io_uring.h)
pub const IORING_SETUP_SQPOLL: u32 = 1 << 1;
pub const IORING_SETUP_SQ_AFF: u32 = 1 << 2;
pub const IORING_SETUP_CQSIZE: u32 = 1 << 3;
pub const IORING_SETUP_NO_MMAP: u32 = 1 << 14;
pub const IORING_SETUP_NO_SQARRAY: u32 = 1 << 16;
pub const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
pub const IORING_ENTER_SQ_WAKEUP: u32 = 1 << 1;
pub const IORING_SQ_NEED_WAKEUP: u32 = 1 << 0;
pub const IORING_SQ_CQ_OVERFLOW: u32 = 1 << 1;
pub const IORING_OP_NOP: u8 = 0;
pub const IORING_OP_SEND: u8 = 26;
pub const IOSQE_FIXED_FILE: u8 = 1 << 0;
const IORING_REGISTER_FILES: u32 = 2;

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
struct SqOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
struct CqOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
struct Params {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: SqOffsets,
    cq_off: CqOffsets,
}

/// `struct io_uring_sqe` (64 bytes).
#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
pub struct Sqe {
    pub opcode: u8,
    pub flags: u8,
    pub ioprio: u16,
    pub fd: i32,
    pub off: u64,
    pub addr: u64,
    pub len: u32,
    pub op_flags: u32,
    pub user_data: u64,
    pub buf_index: u16,
    pub personality: u16,
    pub splice_fd_in: i32,
    pub addr3: u64,
    pub pad: u64,
}

impl Sqe {
    pub fn nop(user_data: u64) -> Self {
        Sqe { opcode: IORING_OP_NOP, fd: -1, user_data, ..Default::default() }
    }
    /// `send(fd, buf, len, 0)`. `buf` must stay valid until the CQE.
    pub fn send(fd: RawFd, buf: *const u8, len: u32, user_data: u64) -> Self {
        Sqe { opcode: IORING_OP_SEND, fd, addr: buf as u64, len, user_data, ..Default::default() }
    }
    /// Same, through registered file index `idx` (see `Ring::register_files`).
    pub fn send_fixed(idx: i32, buf: *const u8, len: u32, user_data: u64) -> Self {
        Sqe { flags: IOSQE_FIXED_FILE, ..Sqe::send(idx, buf, len, user_data) }
    }
}

/// `struct io_uring_cqe` (16 bytes).
#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
pub struct Cqe {
    pub user_data: u64,
    pub res: i32,
    pub flags: u32,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub sq_entries: u32,
    /// Defaults to 2 * sq_entries (kernel default).
    pub cq_entries: Option<u32>,
    pub sq_thread_idle_ms: u32,
    pub sq_thread_cpu: Option<u32>,
}

impl Default for Config {
    fn default() -> Self {
        Config { sq_entries: 8, cq_entries: None, sq_thread_idle_ms: 20, sq_thread_cpu: None }
    }
}

const PAGE: usize = 4096;
fn round_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

struct Inner {
    fd: RawFd,
    region: *mut u8,
    region_len: usize,
}
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        // Close first (kernel keeps its own page pins until teardown), then unmap.
        unsafe {
            libc::close(self.fd);
            libc::munmap(self.region.cast(), self.region_len);
        }
    }
}

/// Shared ring handle (cheap to clone). Keeps fd + memory alive.
#[derive(Clone)]
pub struct Ring {
    inner: Arc<Inner>,
    info: RingInfo,
}

#[derive(Debug, Clone, Copy)]
pub struct RingInfo {
    pub flags: u32,
    pub features: u32,
    pub sq_entries: u32,
    pub cq_entries: u32,
    pub sq_thread_idle_ms: u32,
    /// Byte offsets of SQ/CQ ring fields and arrays inside the region.
    pub sqes_off: usize,
    pub rings_off: usize,
    /// Offset of the SQ flags word (NEED_WAKEUP) inside the region.
    pub sq_flags_off: usize,
}

impl Ring {
    pub fn setup(cfg: &Config) -> io::Result<(Ring, Sq, Cq)> {
        let sq_n = cfg.sq_entries.next_power_of_two() as usize;
        let cq_n = cfg.cq_entries.unwrap_or(2 * sq_n as u32).next_power_of_two() as usize;
        // Layout: [SQEs][rings: io_rings header + CQEs]; both page aligned.
        let sqes_len = round_up(sq_n * std::mem::size_of::<Sqe>(), PAGE);
        let rings_len = round_up(1024 + cq_n * std::mem::size_of::<Cqe>(), PAGE);
        let region_len = sqes_len + rings_len;
        let region = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                region_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                -1,
                0,
            )
        };
        if region == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let region = region as *mut u8;

        let mut p = Params {
            flags: IORING_SETUP_SQPOLL | IORING_SETUP_NO_MMAP | IORING_SETUP_NO_SQARRAY,
            sq_thread_idle: cfg.sq_thread_idle_ms,
            ..Default::default()
        };
        if cfg.cq_entries.is_some() {
            p.flags |= IORING_SETUP_CQSIZE;
            p.cq_entries = cq_n as u32;
        }
        if let Some(cpu) = cfg.sq_thread_cpu {
            p.flags |= IORING_SETUP_SQ_AFF;
            p.sq_thread_cpu = cpu;
        }
        p.sq_off.user_addr = region as u64;
        p.cq_off.user_addr = unsafe { region.add(sqes_len) } as u64;

        let fd = unsafe { libc::syscall(libc::SYS_io_uring_setup, sq_n as u32, &mut p as *mut Params) };
        if fd < 0 {
            let e = io::Error::last_os_error();
            unsafe { libc::munmap(region.cast(), region_len) };
            return Err(e);
        }
        let inner = Arc::new(Inner { fd: fd as RawFd, region, region_len });

        // Sanity: everything the kernel will touch lies inside our region.
        let cq_end = p.cq_off.cqes as usize + p.cq_entries as usize * std::mem::size_of::<Cqe>();
        if cq_end > rings_len || (p.sq_entries as usize) > sq_n {
            return Err(io::Error::other(format!(
                "kernel ring layout ({cq_end} B) exceeds allocated rings area ({rings_len} B)"
            )));
        }

        let info = RingInfo {
            flags: p.flags,
            features: p.features,
            sq_entries: p.sq_entries,
            cq_entries: p.cq_entries,
            sq_thread_idle_ms: cfg.sq_thread_idle_ms,
            sqes_off: 0,
            rings_off: sqes_len,
            sq_flags_off: sqes_len + p.sq_off.flags as usize,
        };
        let rings = unsafe { region.add(sqes_len) };
        let at = |off: u32| unsafe { rings.add(off as usize) };
        let mask = |off: u32| unsafe { *(at(off) as *const u32) };

        let sq = Sq {
            ring: Ring { inner: inner.clone(), info },
            khead: at(p.sq_off.head).cast(),
            ktail: at(p.sq_off.tail).cast(),
            kflags: at(p.sq_off.flags).cast(),
            sqes: region.cast(),
            mask: mask(p.sq_off.ring_mask),
            entries: p.sq_entries,
        };
        let cq = Cq {
            ring: Ring { inner: inner.clone(), info },
            khead: at(p.cq_off.head).cast(),
            ktail: at(p.cq_off.tail).cast(),
            koverflow: at(p.cq_off.overflow).cast(),
            cqes: at(p.cq_off.cqes).cast(),
            mask: mask(p.cq_off.ring_mask),
            sq_kflags: at(p.sq_off.flags).cast(),
        };
        Ok((Ring { inner, info }, sq, cq))
    }

    pub fn fd(&self) -> RawFd {
        self.inner.fd
    }
    pub fn info(&self) -> RingInfo {
        self.info
    }
    /// The caller-owned memory backing SQEs and rings (register this with CUDA).
    pub fn region(&self) -> (*mut u8, usize) {
        (self.inner.region, self.inner.region_len)
    }

    /// SQPOLL accounting from `/proc/self/fdinfo/<fd>` (kernel >= 6.12 for times).
    pub fn sqpoll_stats(&self) -> io::Result<SqPollStats> {
        let s = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", self.inner.fd))?;
        let get = |k: &str| {
            s.lines()
                .find_map(|l| l.strip_prefix(k)?.strip_prefix(':').map(|v| v.trim().parse::<i64>().ok()))
                .flatten()
        };
        Ok(SqPollStats {
            thread_tid: get("SqThread").unwrap_or(-1),
            thread_cpu: get("SqThreadCpu").unwrap_or(-1),
            total_time_us: get("SqTotalTime"),
            work_time_us: get("SqWorkTime"),
        })
    }

    /// Current SQ ring flags (`IORING_SQ_NEED_WAKEUP`, `IORING_SQ_CQ_OVERFLOW`).
    pub fn sq_flags(&self) -> u32 {
        sq_flags(unsafe { self.inner.region.add(self.info.sq_flags_off) } as *const u32)
    }

    /// Register `fds` as fixed files (index i = fds[i]). SQEs then pass the
    /// index with `IOSQE_FIXED_FILE`, which spares the kernel a per-request
    /// file lookup and refcount get/put.
    pub fn register_files(&self, fds: &[RawFd]) -> io::Result<()> {
        let r = unsafe {
            libc::syscall(libc::SYS_io_uring_register, self.inner.fd, IORING_REGISTER_FILES, fds.as_ptr(), fds.len() as u32)
        };
        if r < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    pub fn waker(&self) -> Waker {
        let kflags = unsafe { self.inner.region.add(self.info.sq_flags_off) } as *const u32;
        Waker { ring: self.clone(), kflags }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SqPollStats {
    pub thread_tid: i64,
    pub thread_cpu: i64,
    /// Total time the SQPOLL thread existed/ran (µs), if the kernel reports it.
    pub total_time_us: Option<i64>,
    /// Time it spent doing submission work (µs), if the kernel reports it.
    pub work_time_us: Option<i64>,
}

fn sq_flags(p: *const u32) -> u32 {
    unsafe { (*(p as *const AtomicU32)).load(Ordering::Acquire) }
}

fn enter(fd: RawFd, to_submit: u32, min_complete: u32, flags: u32) -> io::Result<i64> {
    let r = unsafe {
        libc::syscall(libc::SYS_io_uring_enter, fd, to_submit, min_complete, flags, std::ptr::null::<u8>(), 0usize)
    };
    if r < 0 { Err(io::Error::last_os_error()) } else { Ok(r) }
}

/// `IORING_ENTER_SQ_WAKEUP` helper.
#[derive(Clone)]
pub struct Waker {
    ring: Ring,
    kflags: *const u32,
}
unsafe impl Send for Waker {}
unsafe impl Sync for Waker {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WakeOutcome {
    /// Poller cleared NEED_WAKEUP within the grace period.
    Woken,
    /// Flag still set after the grace period (request may be re-issued).
    FlagStillSet,
}

impl Waker {
    pub fn need_wakeup(&self) -> bool {
        sq_flags(self.kflags) & IORING_SQ_NEED_WAKEUP != 0
    }

    /// Wake the SQPOLL thread, then wait (bounded) until it has cleared
    /// `NEED_WAKEUP`. Waiting here prevents a remote producer that is
    /// watching the flag from requesting a second, redundant wakeup.
    pub fn wake(&self, grace: Duration) -> io::Result<WakeOutcome> {
        enter(self.ring.inner.fd, 0, 0, IORING_ENTER_SQ_WAKEUP)?;
        let end = Instant::now() + grace;
        while self.need_wakeup() {
            if Instant::now() >= end {
                return Ok(WakeOutcome::FlagStillSet);
            }
            std::hint::spin_loop();
        }
        Ok(WakeOutcome::Woken)
    }
}

/// Unique owner of the submission queue.
pub struct Sq {
    ring: Ring,
    khead: *const u32,
    ktail: *mut u32,
    kflags: *const u32,
    sqes: *mut Sqe,
    mask: u32,
    entries: u32,
}
unsafe impl Send for Sq {}

/// Host addresses of the SQ, for translation into device addresses.
#[derive(Debug, Clone, Copy)]
pub struct SqLayout {
    pub khead: *const u8,
    pub ktail: *const u8,
    pub kflags: *const u8,
    pub sqes: *const u8,
    pub mask: u32,
    pub entries: u32,
}

/// Proof that the SQ has been handed to the GPU. Holds no CPU write path.
pub struct GpuSq {
    pub layout: SqLayout,
    pub ring: Ring,
}

impl GpuSq {
    /// SQEs published but not yet consumed by the kernel (read-only view).
    pub fn pending(&self) -> u32 {
        let t = unsafe { (*(self.layout.ktail as *const AtomicU32)).load(Ordering::Acquire) };
        let h = unsafe { (*(self.layout.khead as *const AtomicU32)).load(Ordering::Acquire) };
        t.wrapping_sub(h)
    }
    /// Host address of SQ entry `idx & mask` (read-only use, e.g. cache warming).
    pub fn sqe_addr(&self, idx: u32) -> *const u8 {
        unsafe { self.layout.sqes.add((idx & self.layout.mask) as usize * std::mem::size_of::<Sqe>()) }
    }
}

impl Sq {
    /// Hand the SQ to the GPU: returns only addresses; the CPU tail writer is gone.
    pub fn into_gpu(self) -> GpuSq {
        GpuSq {
            layout: SqLayout {
                khead: self.khead.cast(),
                ktail: self.ktail.cast(),
                kflags: self.kflags.cast(),
                sqes: self.sqes.cast(),
                mask: self.mask,
                entries: self.entries,
            },
            ring: self.ring,
        }
    }
    pub fn into_cpu(self) -> CpuSq {
        let tail = unsafe { (*(self.ktail as *const AtomicU32)).load(Ordering::Relaxed) };
        let head = unsafe { (*(self.khead as *const AtomicU32)).load(Ordering::Acquire) };
        CpuSq { sq: self, tail, cached_head: head, wakeups: 0 }
    }
}

/// CPU-side SQ producer (used by the `cpu-uring` baseline).
pub struct CpuSq {
    sq: Sq,
    tail: u32,
    cached_head: u32,
    pub wakeups: u64,
}

#[derive(Debug)]
pub struct SqFull;

impl CpuSq {
    /// Write and publish one SQE; wakes the poller if it sleeps.
    pub fn submit(&mut self, sqe: &Sqe) -> Result<(), SqFull> {
        let s = &self.sq;
        if self.tail.wrapping_sub(self.cached_head) >= s.entries {
            self.cached_head = unsafe { (*(s.khead as *const AtomicU32)).load(Ordering::Acquire) };
            if self.tail.wrapping_sub(self.cached_head) >= s.entries {
                return Err(SqFull);
            }
        }
        unsafe { s.sqes.add((self.tail & s.mask) as usize).write_volatile(*sqe) };
        self.tail = self.tail.wrapping_add(1);
        unsafe { (*(s.ktail as *const AtomicU32)).store(self.tail, Ordering::Release) };
        fence(Ordering::SeqCst); // tail store before flags load
        if sq_flags(s.kflags) & IORING_SQ_NEED_WAKEUP != 0 {
            let _ = enter(s.ring.inner.fd, 0, 0, IORING_ENTER_SQ_WAKEUP);
            self.wakeups += 1;
        }
        Ok(())
    }
}

/// Unique CQ consumer.
pub struct Cq {
    ring: Ring,
    khead: *mut u32,
    ktail: *const u32,
    koverflow: *const u32,
    cqes: *const Cqe,
    mask: u32,
    sq_kflags: *const u32,
}
unsafe impl Send for Cq {}

impl Cq {
    /// Consume all available CQEs without any syscall. Returns how many.
    pub fn reap(&mut self, mut f: impl FnMut(Cqe)) -> usize {
        let head = unsafe { *self.khead };
        let tail = unsafe { (*(self.ktail as *const AtomicU32)).load(Ordering::Acquire) };
        let mut h = head;
        while h != tail {
            f(unsafe { self.cqes.add((h & self.mask) as usize).read_volatile() });
            h = h.wrapping_add(1);
        }
        if h != head {
            unsafe { (*(self.khead as *const AtomicU32)).store(h, Ordering::Release) };
        }
        h.wrapping_sub(head) as usize
    }

    /// Block in the kernel until at least `min` CQEs are available.
    pub fn wait(&self, min: u32) -> io::Result<()> {
        enter(self.ring.inner.fd, 0, min, IORING_ENTER_GETEVENTS).map(|_| ())
    }

    /// If the kernel is holding overflowed CQEs (CQ was full, `IORING_FEAT_NODROP`),
    /// move them into the CQ ring. Reading ring memory alone never sees them.
    /// Returns whether a flush syscall was made.
    pub fn flush_overflow(&self) -> io::Result<bool> {
        if sq_flags(self.sq_kflags) & IORING_SQ_CQ_OVERFLOW == 0 {
            return Ok(false);
        }
        enter(self.ring.inner.fd, 0, 0, IORING_ENTER_GETEVENTS)?;
        Ok(true)
    }

    /// CQEs dropped because the CQ was full, plus whether the kernel is holding
    /// overflowed CQEs internally.
    pub fn overflow(&self) -> (u32, bool) {
        let n = unsafe { (*(self.koverflow as *const AtomicU32)).load(Ordering::Acquire) };
        (n, sq_flags(self.sq_kflags) & IORING_SQ_CQ_OVERFLOW != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::UdpSocket;
    use std::os::fd::AsRawFd;

    fn reap_one(cq: &mut Cq) -> Cqe {
        let mut got = None;
        let end = Instant::now() + Duration::from_secs(2);
        while got.is_none() {
            cq.reap(|c| got = Some(c));
            assert!(Instant::now() < end, "no CQE");
        }
        got.unwrap()
    }

    #[test]
    fn sizes() {
        assert_eq!(std::mem::size_of::<Sqe>(), 64);
        assert_eq!(std::mem::size_of::<Cqe>(), 16);
        assert_eq!(std::mem::size_of::<Params>(), 120);
    }

    #[test]
    fn setup_reports_sqpoll_thread() {
        let (ring, _sq, _cq) = Ring::setup(&Config::default()).unwrap();
        let i = ring.info();
        assert_eq!(i.sq_entries, 8);
        assert_eq!(i.cq_entries, 16);
        assert!(i.flags & IORING_SETUP_NO_MMAP != 0);
        let st = ring.sqpoll_stats().unwrap();
        assert!(st.thread_tid > 0, "no SqThread in fdinfo: {st:?}");
    }

    #[test]
    fn cpu_nop_and_udp_send_through_sqpoll() {
        let (_ring, sq, mut cq) = Ring::setup(&Config { sq_thread_idle_ms: 1000, ..Default::default() }).unwrap();
        let mut sq = sq.into_cpu();
        sq.submit(&Sqe::nop(7)).unwrap();
        let c = reap_one(&mut cq);
        assert_eq!((c.user_data, c.res), (7, 0));

        let rx = UdpSocket::bind("127.0.0.1:0").unwrap();
        let tx = UdpSocket::bind("127.0.0.1:0").unwrap();
        tx.connect(rx.local_addr().unwrap()).unwrap();
        let msg = *b"hello from a CPU-authored SQE....";
        sq.submit(&Sqe::send(tx.as_raw_fd(), msg.as_ptr(), msg.len() as u32, 9)).unwrap();
        let c = reap_one(&mut cq);
        assert_eq!((c.user_data, c.res), (9, msg.len() as i32));
        let mut b = [0u8; 64];
        let n = rx.recv(&mut b).unwrap();
        assert_eq!(&b[..n], &msg);
    }

    #[test]
    fn sq_fills_while_poller_sleeps_and_drains_after_wake() {
        // Let the poller fall asleep, publish a full SQ through the raw
        // (GPU-style) layout without waking it, then wake it explicitly.
        let (ring, sq, _cq) = Ring::setup(&Config { sq_thread_idle_ms: 1, ..Default::default() }).unwrap();
        let waker = ring.waker();
        std::thread::sleep(Duration::from_millis(20));
        assert!(waker.need_wakeup());
        let g = sq.into_gpu();
        let tail = unsafe { &*(g.layout.ktail as *const AtomicU32) };
        let head = unsafe { &*(g.layout.khead as *const AtomicU32) };
        for i in 0..g.layout.entries {
            unsafe { (g.layout.sqes as *mut Sqe).add((i & g.layout.mask) as usize).write(Sqe::nop(i as u64)) };
            tail.store(i + 1, Ordering::Release);
        }
        assert_eq!(tail.load(Ordering::Relaxed) - head.load(Ordering::Acquire), g.layout.entries);
        assert_eq!(waker.wake(Duration::from_millis(50)).unwrap(), WakeOutcome::Woken);
        let end = Instant::now() + Duration::from_secs(2);
        while head.load(Ordering::Acquire) != g.layout.entries {
            assert!(Instant::now() < end, "poller did not drain after wakeup");
        }
    }
}
