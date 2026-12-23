//! Rust mirror of `kernels/gtq_abi.h`. Atomics have the same layout as the
//! plain integers on the C side, so the CPU side can use proper orderings.
use std::sync::atomic::{AtomicU32, AtomicU64};

pub const NSLOTS_MAX: usize = 64;
pub const OP_NOP: u32 = 0;
pub const OP_SEND: u32 = 26;
pub const NOP_TAG: u64 = 1 << 63;

pub const FAULT_NO_TAIL: u32 = 1;
pub const FAULT_NO_FENCE: u32 = 2;
pub const FAULT_NO_SLOT_GATE: u32 = 4;

pub const MODE_CPU_SEND: u32 = 0;
pub const MODE_CPU_URING: u32 = 1;
pub const MODE_GPU_DIRECT: u32 = 2;
pub const MODE_LAUNCH_COPY: u32 = 3;

pub const RR_OPT_PRESTAGE: u32 = 1;
pub const RR_OPT_RELAXED_READY: u32 = 2;
pub const RR_OPT_LEGACY_FENCE: u32 = 4;
pub const RR_OPT_POLL2: u32 = 8;
pub const RR_OPT_CPU_WAKECHECK: u32 = 16;
pub const RR_OPT_STAGGER: u32 = 32;
pub const RR_OPT_SENDMSG: u32 = 64;
pub const DOORBELL_STOP: u64 = u64::MAX;
pub const RR_OPT_GEN: u32 = 128;
pub const RR_OPT_GEN_V16: u32 = 256;
pub const RR_OPT_GEN_LANEFENCE: u32 = 512;
pub const RR_OPT_GEN_RELAXED: u32 = 1024;
pub const RR_OPT_GEN_CGATE: u32 = 2048;
pub const RR_OPT_GEN_GSO: u32 = 4096;
pub const GSO_COUNT_SHIFT: u32 = 48;
pub const RR_OPT_PACKED: u32 = 8192;
pub const RR_OPT_MIRROR: u32 = 16384;
pub const RR_OPT_FIXED_FILE: u32 = 32768;
pub const RR_OPT_GEN_WEAK: u32 = 65536;

/// PACKED doorbell descriptor (16 bytes, 16-byte aligned).
#[repr(C, align(16))]
pub struct RrDesc {
    pub doorbell: AtomicU64,
    /// low 32 bits: len, high 32 bits: folded checksum
    pub len_sum: AtomicU64,
}

/// gtq checksum folded to 32 bits (what the PACKED descriptor carries).
pub fn fold32(sum: u64) -> u32 {
    (sum ^ (sum >> 32)) as u32
}

pub const E_OK: u32 = 0;
pub const E_SQ_FULL_TIMEOUT: u32 = 1;
pub const E_SLOT_TIMEOUT: u32 = 2;
pub const E_RX_TIMEOUT: u32 = 3;

pub fn gpu_error_name(e: u32) -> &'static str {
    match e {
        E_OK => "ok",
        E_SQ_FULL_TIMEOUT => "timeout waiting for SQ space (SQPOLL not consuming?)",
        E_SLOT_TIMEOUT => "timeout waiting for a send buffer slot (CQE not reaped?)",
        E_RX_TIMEOUT => "timeout waiting for receiver window",
        _ => "unknown",
    }
}

/// Device addresses of the live SQ.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SqDev {
    pub khead: u64,
    pub ktail: u64,
    pub kflags: u64,
    pub sqes: u64,
    pub mask: u32,
    pub entries: u32,
}

/// Control block shared by CPU and GPU (pinned, mapped host memory).
#[repr(C)]
pub struct Ctrl {
    // GPU -> CPU
    pub wake_req: AtomicU32,
    pub published: AtomicU32,
    pub gpu_error: AtomicU32,
    pub max_sq_inflight: AtomicU32,
    pub sq_full_spins: AtomicU64,
    pub slot_wait_spins: AtomicU64,
    pub rx_wait_spins: AtomicU64,
    pub head_reloads: AtomicU64,
    _pad0: [u8; 16],
    // CPU -> GPU
    pub wake_served: AtomicU32,
    _pad_ws: u32,
    /// stream: messages completed in order (CQE reaped / relay sent)
    pub completed: AtomicU64,
    _pad1: [u8; 48],
    pub rx_count: AtomicU32,
    _pad2: [u8; 60],
    pub slot_done: [AtomicU64; NSLOTS_MAX],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeParams {
    pub op: u32,
    pub nslots: u32,
    pub count: u32,
    pub payload_len: u32,
    pub fd: i32,
    pub rx_window: u32,
    pub faults: u32,
    pub _pad: u32,
    pub seq_base: u64,
    pub gap_ns: u64,
    pub defer_wake_ns: u64,
    pub timeout_ns: u64,
    pub buf_dev: u64,
    pub buf_host: u64,
}

/// Doorbell channel between the RR driver thread and the persistent kernel.
#[repr(C)]
pub struct RrChan {
    // CPU -> GPU
    pub doorbell: AtomicU64,
    pub req_len: AtomicU32,
    pub stop: AtomicU32,
    pub req_sum: AtomicU64,
    _pad0: [u8; 40],
    // GPU -> CPU
    pub ready: AtomicU64,
    pub done: AtomicU64,
    pub sum_mismatch: AtomicU64,
    pub requests: AtomicU64,
    pub prestage_hits: AtomicU64,
    pub prestage_misses: AtomicU64,
    /// stream: number of tail/ready releases (one per batch)
    pub publishes: AtomicU64,
    /// stream: times the GPU waited on the receiver window
    pub window_waits: AtomicU64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RrParams {
    pub mode: u32,
    pub nslots: u32,
    pub slot_size: u32,
    pub fd: i32,
    pub opts: u32,
    pub stage_len: u32,
    pub compute_ns: u64,
    pub buf_dev: u64,
    pub buf_host: u64,
    pub msg_host: u64,
    pub msg_stride: u32,
    pub _pad2: u32,
    pub desc_dev: u64,
    pub mirror_dev: u64,
}

/// Parameters of the persistent GPU-generated stream kernel (M5).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamParams {
    pub mode: u32,
    pub nslots: u32,
    pub slot_size: u32,
    pub fd: i32,
    pub opts: u32,
    pub payload_len: u32,
    pub window: u32,
    pub emit_pct: u32,
    pub batch: u32,
    pub _pad: u32,
    pub events: u64,
    pub seq_base: u64,
    pub compute_ns: u64,
    pub timeout_ns: u64,
    pub buf_dev: u64,
    pub buf_host: u64,
}

extern "C" {
    pub fn gtq_device_info(
        name: *mut libc::c_char,
        name_len: usize,
        major: *mut i32,
        minor: *mut i32,
        pageable: *mut i32,
    ) -> i32;
    pub fn gtq_host_register(ptr: *mut libc::c_void, len: usize, dev: *mut *mut libc::c_void) -> i32;
    pub fn gtq_host_unregister(ptr: *mut libc::c_void) -> i32;
    pub fn gtq_host_alloc(len: usize, host: *mut *mut libc::c_void, dev: *mut *mut libc::c_void) -> i32;
    pub fn gtq_host_free(host: *mut libc::c_void) -> i32;
    pub fn gtq_launch_probe(q: *const SqDev, ctrl_dev: *mut Ctrl, p: *const ProbeParams) -> i32;
    pub fn gtq_launch_rr(q: *const SqDev, ctrl_dev: *mut Ctrl, chan_dev: *mut RrChan, p: *const RrParams) -> i32;
    pub fn gtq_launch_stream(q: *const SqDev, ctrl_dev: *mut Ctrl, chan_dev: *mut RrChan, p: *const StreamParams) -> i32;
    pub fn gtq_launch_stream_block(
        q: *const SqDev,
        ctrl_dev: *mut Ctrl,
        chan_dev: *mut RrChan,
        p: *const StreamParams,
    ) -> i32;
    pub fn gtq_gen_launch_copy(host_dst: *mut libc::c_void, dev_buf: *mut libc::c_void, seq: u64, len: u32, compute_ns: u64) -> i32;
    pub fn gtq_dev_alloc(len: usize, dev: *mut *mut libc::c_void) -> i32;
    pub fn gtq_dev_free(dev: *mut libc::c_void) -> i32;
    pub fn gtq_bar1_alloc(
        len: usize,
        host: *mut *mut libc::c_void,
        dev: *mut *mut libc::c_void,
        handle: *mut *mut libc::c_void,
    ) -> i32;
    pub fn gtq_bar1_free(handle: *mut libc::c_void) -> i32;
    pub fn gtq_sync() -> i32;
    pub fn gtq_error_string(err: i32) -> *const libc::c_char;
    pub fn gtq_abi_layout(out: *mut usize, n: usize) -> usize;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn abi_matches_c_header() {
        let mut c = [0usize; 32];
        let n = unsafe { gtq_abi_layout(c.as_mut_ptr(), c.len()) };
        let rust = [
            64, // sizeof(gtq_sqe)
            32, // offsetof(gtq_sqe, user_data)
            size_of::<SqDev>(),
            size_of::<Ctrl>(),
            offset_of!(Ctrl, wake_served),
            offset_of!(Ctrl, rx_count),
            offset_of!(Ctrl, slot_done),
            size_of::<ProbeParams>(),
            offset_of!(ProbeParams, seq_base),
            offset_of!(ProbeParams, buf_host),
            offset_of!(ProbeParams, faults),
            size_of::<RrChan>(),
            offset_of!(RrChan, req_sum),
            offset_of!(RrChan, ready),
            offset_of!(RrChan, requests),
            size_of::<RrParams>(),
            offset_of!(RrParams, buf_host),
            offset_of!(RrChan, prestage_misses),
            offset_of!(RrParams, compute_ns),
            offset_of!(RrParams, msg_host),
            size_of::<RrParams>(),
            offset_of!(RrChan, window_waits),
            size_of::<StreamParams>(),
            offset_of!(StreamParams, events),
            offset_of!(StreamParams, buf_host),
            offset_of!(Ctrl, completed),
            size_of::<RrParams>(),
            offset_of!(RrParams, desc_dev),
            size_of::<RrDesc>(),
        ];
        assert_eq!(&c[..n], &rust[..], "gtq_abi.h and abi.rs disagree");
    }
}
