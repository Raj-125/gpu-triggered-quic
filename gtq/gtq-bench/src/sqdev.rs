//! Glue between gtq-uring (host ring) and gtq-cuda (device view).
use gtq_cuda::{CudaError, HostRegistration, SqDev};
use gtq_uring::{GpuSq, Ring};

/// Register the live ring region with CUDA and translate the GPU-owned SQ
/// into device addresses. The registration keeps a ring clone alive so the
/// memory is unregistered before it is unmapped.
pub fn map_sq_to_gpu(ring: &Ring, gsq: &GpuSq) -> Result<(HostRegistration<Ring>, SqDev), CudaError> {
    let (ptr, len) = ring.region();
    let reg = unsafe { HostRegistration::new(ptr, len, ring.clone())? };
    let l = &gsq.layout;
    let dev = SqDev {
        khead: reg.dev_addr(l.khead),
        ktail: reg.dev_addr(l.ktail),
        kflags: reg.dev_addr(l.kflags),
        sqes: reg.dev_addr(l.sqes),
        mask: l.mask,
        entries: l.entries,
    };
    Ok((reg, dev))
}
