//! Thin, safe-ish wrappers around the CUDA side of gtq.
//!
//! * [`HostRegistration`] makes an existing host region (the io_uring ring)
//!   GPU-accessible and unregisters it on drop.
//! * [`Pinned`] / [`PinnedBuf`] allocate pinned, mapped host memory with both
//!   a host and a device view (control block, send buffers).
//! * [`launch_probe`] runs the single-thread GPU SQE producer.
pub mod abi;

use std::{ffi::CStr, fmt, marker::PhantomData, ptr::NonNull};

pub use abi::{Ctrl, ProbeParams, RrChan, RrParams, SqDev, StreamParams};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaError(pub i32);

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = unsafe { CStr::from_ptr(abi::gtq_error_string(self.0)) };
        write!(f, "CUDA error {}: {}", self.0, s.to_string_lossy())
    }
}
impl std::error::Error for CudaError {}

fn ck(e: i32) -> Result<(), CudaError> {
    if e == 0 { Ok(()) } else { Err(CudaError(e)) }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub sm: (i32, i32),
    pub pageable_memory_access: bool,
}

pub fn device_info() -> Result<DeviceInfo, CudaError> {
    let mut name = [0 as libc::c_char; 256];
    let (mut ma, mut mi, mut pg) = (0, 0, 0);
    ck(unsafe { abi::gtq_device_info(name.as_mut_ptr(), name.len(), &mut ma, &mut mi, &mut pg) })?;
    let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
    Ok(DeviceInfo { name, sm: (ma, mi), pageable_memory_access: pg != 0 })
}

/// `cudaHostRegister(Mapped)` of an existing region. `K` is kept alive for as
/// long as the registration (e.g. a clone of the ring owning the memory), so
/// the memory is unregistered before it can be unmapped.
pub struct HostRegistration<K> {
    host: *mut u8,
    dev: *mut u8,
    len: usize,
    _keep: K,
}

impl<K> HostRegistration<K> {
    /// # Safety
    /// `host..host+len` must stay mapped while `keep` is alive.
    pub unsafe fn new(host: *mut u8, len: usize, keep: K) -> Result<Self, CudaError> {
        let mut dev = std::ptr::null_mut();
        ck(abi::gtq_host_register(host.cast(), len, &mut dev))?;
        Ok(Self { host, dev: dev.cast(), len, _keep: keep })
    }

    /// Device address for a host address inside the registered region.
    pub fn dev_addr(&self, host: *const u8) -> u64 {
        let off = (host as usize).checked_sub(self.host as usize).expect("below region");
        assert!(off < self.len, "address outside registered region");
        self.dev as u64 + off as u64
    }

    pub fn dev_base(&self) -> u64 {
        self.dev as u64
    }
}

impl<K> Drop for HostRegistration<K> {
    fn drop(&mut self) {
        unsafe { abi::gtq_host_unregister(self.host.cast()) };
    }
}

/// Pinned, mapped, zero-initialised host allocation holding one `T`.
pub struct Pinned<T> {
    host: NonNull<T>,
    dev: *mut T,
    _t: PhantomData<T>,
}

unsafe impl<T: Sync> Send for Pinned<T> {}
unsafe impl<T: Sync> Sync for Pinned<T> {}

impl<T> Pinned<T> {
    /// # Safety
    /// All-zero bytes must be a valid `T` (true for the atomics-only ABI structs).
    pub unsafe fn zeroed() -> Result<Self, CudaError> {
        let (mut h, mut d) = (std::ptr::null_mut(), std::ptr::null_mut());
        ck(abi::gtq_host_alloc(std::mem::size_of::<T>(), &mut h, &mut d))?;
        Ok(Self { host: NonNull::new(h.cast()).unwrap(), dev: d.cast(), _t: PhantomData })
    }

    pub fn dev_ptr(&self) -> *mut T {
        self.dev
    }
}

impl<T> std::ops::Deref for Pinned<T> {
    type Target = T;
    fn deref(&self) -> &T {
        unsafe { self.host.as_ref() }
    }
}

impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        unsafe { abi::gtq_host_free(self.host.as_ptr().cast()) };
    }
}

/// Pinned, mapped byte buffer that both the kernel (host VA) and the GPU
/// (device pointer) access. Contents are shared mutable memory: accessors are
/// raw and callers follow the slot-ownership protocol.
pub struct PinnedBuf {
    host: *mut u8,
    dev: *mut u8,
    len: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn new(len: usize) -> Result<Self, CudaError> {
        let (mut h, mut d) = (std::ptr::null_mut(), std::ptr::null_mut());
        ck(unsafe { abi::gtq_host_alloc(len, &mut h, &mut d) })?;
        Ok(Self { host: h.cast(), dev: d.cast(), len })
    }
    pub fn host_ptr(&self) -> *mut u8 {
        self.host
    }
    pub fn dev_ptr(&self) -> *mut u8 {
        self.dev
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        unsafe { abi::gtq_host_free(self.host.cast()) };
    }
}

/// Launch the probe producer on this thread's CUDA stream (asynchronous).
pub fn launch_probe(q: &SqDev, ctrl: &Pinned<Ctrl>, p: &ProbeParams) -> Result<(), CudaError> {
    ck(unsafe { abi::gtq_launch_probe(q, ctrl.dev_ptr(), p) })
}

/// Launch the persistent RR kernel (asynchronous; returns while it runs).
/// Stop it with `chan.stop = 1`, then [`sync`]. `q` may be zeroed for the
/// relay modes, which never touch the SQ from the GPU.
pub fn launch_rr(q: &SqDev, ctrl: &Pinned<Ctrl>, chan: &Pinned<RrChan>, p: &RrParams) -> Result<(), CudaError> {
    ck(unsafe { abi::gtq_launch_rr(q, ctrl.dev_ptr(), chan.dev_ptr(), p) })
}

/// Launch the persistent GPU-generated stream kernel (asynchronous; it ends
/// on its own after `p.events` events). `q` may be zeroed for relay modes.
pub fn launch_stream(q: &SqDev, ctrl: &Pinned<Ctrl>, chan: &Pinned<RrChan>, p: &StreamParams) -> Result<(), CudaError> {
    ck(unsafe { abi::gtq_launch_stream(q, ctrl.dev_ptr(), chan.dev_ptr(), p) })
}

/// Launch the block-parallel stream kernel (one warp per message of a batch).
pub fn launch_stream_block(q: &SqDev, ctrl: &Pinned<Ctrl>, chan: &Pinned<RrChan>, p: &StreamParams) -> Result<(), CudaError> {
    ck(unsafe { abi::gtq_launch_stream_block(q, ctrl.dev_ptr(), chan.dev_ptr(), p) })
}

/// Device memory (cudaMalloc), freed on drop.
pub struct DevBuf {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for DevBuf {}

impl DevBuf {
    pub fn new(len: usize) -> Result<Self, CudaError> {
        let mut p = std::ptr::null_mut();
        ck(unsafe { abi::gtq_dev_alloc(len, &mut p) })?;
        Ok(DevBuf { ptr: p.cast(), len })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe { abi::gtq_dev_free(self.ptr.cast()) };
    }
}

/// VRAM that the CPU writes through BAR1 (resizable BAR), allocated with
/// Vulkan and imported into CUDA; no kernel module required. CPU access is
/// write-combined: writes are posted (fast), reads are very slow, so use it
/// only for CPU->GPU data and fence with `sfence` before dependent signals.
pub struct Bar1Buf {
    host: *mut u8,
    dev: *mut u8,
    len: usize,
    handle: *mut libc::c_void,
}

unsafe impl Send for Bar1Buf {}
unsafe impl Sync for Bar1Buf {}

impl Bar1Buf {
    pub fn new(len: usize) -> Result<Self, String> {
        let len = len.max(1 << 16).next_multiple_of(1 << 16);
        let (mut h, mut d, mut hd) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        let rc = unsafe { abi::gtq_bar1_alloc(len, &mut h, &mut d, &mut hd) };
        match rc {
            0 => Ok(Bar1Buf { host: h.cast(), dev: d.cast(), len, handle: hd }),
            -5 => Err("no DEVICE_LOCAL|HOST_VISIBLE Vulkan memory type (resizable BAR disabled?)".into()),
            e if e < 0 => Err(format!("Vulkan BAR1 allocation failed at step {}", -e)),
            e => Err(CudaError(e).to_string()),
        }
    }
    pub fn host_ptr(&self) -> *mut u8 {
        self.host
    }
    pub fn dev_ptr(&self) -> *mut u8 {
        self.dev
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Bar1Buf {
    fn drop(&mut self) {
        unsafe { abi::gtq_bar1_free(self.handle) };
    }
}

/// Store fence: drains write-combining buffers (BAR1) and orders them.
pub fn sfence() {
    unsafe { std::arch::x86_64::_mm_sfence() };
}

/// Conventional path (launch-copy baseline): launch a kernel that generates
/// message `seq` into device memory, copy it to `host_dst`, synchronize.
pub fn gen_launch_copy(host_dst: *mut u8, dev: &DevBuf, seq: u64, len: u32, compute_ns: u64) -> Result<(), CudaError> {
    assert!(len as usize <= dev.len);
    ck(unsafe { abi::gtq_gen_launch_copy(host_dst.cast(), dev.ptr.cast(), seq, len, compute_ns) })
}

/// Wait for all work on this thread's CUDA stream.
pub fn sync() -> Result<(), CudaError> {
    ck(unsafe { abi::gtq_sync() })
}
