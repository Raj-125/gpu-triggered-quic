// Device-side io_uring SQ producer: the GPU writes complete SQEs into the live
// ring and publishes the tail. Single producer thread per ring.
//
// Invariants enforced here:
//   Queue    -- SQE (and any payload) is visible system-wide before the tail.
//   SQ space -- never more than `entries` unconsumed SQEs (tail - khead).
//   Wakeup   -- if SQPOLL sleeps, ask the CPU helper (one request at a time).
#pragma once
#include "gtq_abi.h"
#include <cuda/atomic>

using gtq_sys_u32 = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;
using gtq_sys_u64 = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>;

__device__ inline uint64_t gtq_now_ns()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ inline uint32_t gtq_ld_acq(uint32_t *p) { return gtq_sys_u32(*p).load(cuda::memory_order_acquire); }
__device__ inline uint64_t gtq_ld_acq(uint64_t *p) { return gtq_sys_u64(*p).load(cuda::memory_order_acquire); }
__device__ inline void gtq_st_rel(uint32_t *p, uint32_t v) { gtq_sys_u32(*p).store(v, cuda::memory_order_release); }

// Slot of message `seq`. 64-bit `%` by a runtime value is an emulated,
// out-of-line call costing hundreds of cycles on the GPU (M6 finding); runs
// stay below 2^32 messages, so the 32-bit remainder is exact (the CPU uses u64).
__device__ inline uint32_t gtq_slot(uint64_t seq, uint32_t nslots) { return (uint32_t)seq % nslots; }

__device__ inline void gtq_fail(gtq_ctrl *c, uint32_t code)
{
    if (gtq_ld_acq(&c->gpu_error) == GTQ_E_OK)
        gtq_st_rel(&c->gpu_error, code);
}

__device__ inline void gtq_st_rlx(uint32_t *p, uint32_t v) { gtq_sys_u32(*p).store(v, cuda::memory_order_relaxed); }
__device__ inline void gtq_st_rlx(uint64_t *p, uint64_t v) { gtq_sys_u64(*p).store(v, cuda::memory_order_relaxed); }

// Publish-path costs (measured, probes/m3x_pingpong.cu): every system-scope
// barrier (MEMBAR.SYS: __threadfence_system or a release store) costs ~0.9 us
// as seen by a polling CPU, regardless of how many writes are outstanding;
// the SQE stores themselves are nearly free. So the critical path is designed
// around barrier count:
//   publish()        : SQE stores + ONE release store of the tail.
//   stage()+publish_staged(): SQE written and fenced *ahead of time* (off the
//                      critical path); the trigger is a relaxed tail store,
//                      ordered after the SQE by that earlier fence.
// Statistics live in registers and are only *stored* to host memory, never
// read back (each read of host memory is a PCIe round trip).
struct GtqSqProducer {
    uint32_t *khead, *ktail, *kflags;
    gtq_sqe *sqes;
    uint32_t mask, entries;
    uint32_t tail;        // producer-local copy (GPU is the only tail writer)
    uint32_t cached_head; // last khead seen; re-read only when the SQ looks full
    uint32_t faults;      // GTQ_FAULT_* (negative controls only; 0 in production)
    bool legacy_fence;    // reproduce M3's redundant fence (ablation only)
    bool gpu_wakecheck = true; // false: a CPU thread watches NEED_WAKEUP instead
    // register-resident statistics (mirrored to gtq_ctrl with plain stores)
    uint32_t n_published, max_inflight;
    uint64_t n_head_reloads, n_sq_full_spins;

    GtqSqProducer() = default;
    __device__ explicit GtqSqProducer(const gtq_sq_dev &q, gtq_ctrl *c, uint32_t faults_ = 0, bool legacy = false)
        : khead((uint32_t *)q.khead), ktail((uint32_t *)q.ktail), kflags((uint32_t *)q.kflags),
          sqes((gtq_sqe *)q.sqes), mask(q.mask), entries(q.entries), faults(faults_), legacy_fence(legacy)
    {
        tail = gtq_sys_u32(*ktail).load(cuda::memory_order_relaxed);
        cached_head = gtq_ld_acq(khead);
        // One-time reads so counters stay cumulative across launches.
        n_published = gtq_ld_acq(&c->published);
        max_inflight = gtq_ld_acq(&c->max_sq_inflight);
        n_head_reloads = gtq_ld_acq(&c->head_reloads);
        n_sq_full_spins = gtq_ld_acq(&c->sq_full_spins);
    }

    // Ask the CPU to wake SQPOLL if it sleeps and no request is outstanding.
    // Must follow a system fence after the last tail store. Requests are
    // suppressed until globaltimer >= wake_after (0 = always allowed; tests use
    // it to force the SQ to fill).
    __device__ void maybe_request_wakeup(gtq_ctrl *c, uint64_t wake_after)
    {
        if ((wake_after && gtq_now_ns() < wake_after) || !(gtq_ld_acq(kflags) & GTQ_SQ_NEED_WAKEUP))
            return;
        uint32_t req = gtq_sys_u32(c->wake_req).load(cuda::memory_order_relaxed);
        if (gtq_ld_acq(&c->wake_served) == req)
            gtq_st_rel(&c->wake_req, req + 1);
    }

    // Wait until one SQ slot is free. Returns false on timeout.
    __device__ bool reserve(gtq_ctrl *c, uint64_t wake_after, uint64_t deadline)
    {
        if (tail - cached_head < entries)
            return true;
        gtq_st_rlx(&c->head_reloads, ++n_head_reloads);
        while (tail - (cached_head = gtq_ld_acq(khead)) >= entries) {
            gtq_st_rlx(&c->sq_full_spins, ++n_sq_full_spins);
            __threadfence_system();
            maybe_request_wakeup(c, wake_after); // a sleeping poller never frees space
            if (gtq_now_ns() > deadline)
                return false;
        }
        return true;
    }

    // Write the SQE into the free slot at `tail` (not yet visible to the kernel).
    __device__ void write_sqe(const gtq_sqe &sqe)
    {
        const uint64_t *src = (const uint64_t *)&sqe;
        volatile uint64_t *dst = (volatile uint64_t *)&sqes[tail & mask];
        for (int k = 0; k < 8; k++)
            dst[k] = src[k];
    }

    // Write the SQE into the reserved slot and publish it. Call reserve() first.
    __device__ void publish(const gtq_sqe &sqe, gtq_ctrl *c, uint64_t wake_after)
    {
        write_sqe(sqe);
        ++tail;
        if (faults & GTQ_FAULT_NO_TAIL) {
            // Negative control: SQE written, never published.
        } else if (faults & GTQ_FAULT_NO_FENCE) {
            // Negative control: no ordering between SQE/payload and tail.
            gtq_st_rlx(ktail, tail);
        } else {
            if (legacy_fence)
                __threadfence_system(); // M3 behaviour: redundant with the release below
            gtq_st_rel(ktail, tail);    // Queue invariant: SQE + payload before tail
        }
        after_publish(c, wake_after);
    }

    // Batching: write an SQE at `tail` without publishing it (reserve() first);
    // commit() later publishes all pushed SQEs with one tail store.
    __device__ void push(const gtq_sqe &sqe)
    {
        write_sqe(sqe);
        ++tail;
    }

    __device__ bool has_space() const { return tail - cached_head < entries; }

    // Publish everything pushed so far (`count` SQEs) with one tail store:
    // release (orders SQEs and any payload written before it) unless the
    // NO_FENCE fault (negative control) or `release == false` (caller fenced).
    __device__ void commit(gtq_ctrl *c, uint32_t count, bool release)
    {
        if (!count)
            return;
        if (release && !(faults & GTQ_FAULT_NO_FENCE))
            gtq_st_rel(ktail, tail);
        else
            gtq_st_rlx(ktail, tail);
        after_publish(c, 0, count);
    }

    // Pre-stage the next SQE (reserve() first): write it at `tail` and fence,
    // so a later publish_staged() needs no barrier on its critical path.
    __device__ void stage(const gtq_sqe &sqe)
    {
        write_sqe(sqe);
        __threadfence_system();
    }

    // Publish the pre-staged SQE: a relaxed tail store. The fence in stage()
    // orders the SQE before it. Data the kernel reads through the SQE (the
    // send buffer) must already be visible: here it is CPU-written before the
    // doorbell that this thread acquired (x86-TSO producer; the end-to-end
    // poison/content checks verify it on every request).
    // With `release`, the tail store is a release instead: needed when data
    // the kernel reads (a GPU-generated payload) was written after stage().
    __device__ void publish_staged(gtq_ctrl *c, uint64_t wake_after, bool release = false)
    {
        ++tail;
        if (release && !(faults & GTQ_FAULT_NO_FENCE))
            gtq_st_rel(ktail, tail);
        else
            gtq_st_rlx(ktail, tail);
        after_publish(c, wake_after);
    }

    // Off the critical path: wakeup check and statistics.
    __device__ void after_publish(gtq_ctrl *c, uint64_t wake_after, uint32_t count = 1)
    {
        if (gpu_wakecheck) {
            if (!(faults & GTQ_FAULT_NO_FENCE))
                __threadfence_system(); // tail store before flags load (pairs with kernel smp_mb)
            maybe_request_wakeup(c, wake_after);
        }
        uint32_t infl = tail - cached_head; // upper bound, no extra PCIe read
        if (infl > max_inflight)
            gtq_st_rlx(&c->max_sq_inflight, max_inflight = infl);
        gtq_st_rlx(&c->published, n_published += count);
    }
};
