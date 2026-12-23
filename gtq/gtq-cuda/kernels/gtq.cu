// CUDA side of gtq: host-memory helpers + the probe producer kernel.
// All launches use cudaStreamPerThread so independent host threads (and
// cargo tests) do not serialize on the legacy default stream.
#include "gtq_abi.h"
#include "gtq_sq.cuh"
#include <cuda_runtime.h>
#include <string.h>
#include <vector>
#include <vulkan/vulkan.h>

// kernels

// Probe producer (M1 tests T1-T5): `count` NOPs or SENDs from one GPU thread.
// SEND payload is written by the GPU into a CQE-gated buffer slot.
__global__ void gtq_probe_kernel(gtq_sq_dev qd, gtq_ctrl *c, gtq_probe_params p)
{
    GtqSqProducer q(qd, c, p.faults);
    const uint64_t wake_after = p.defer_wake_ns ? gtq_now_ns() + p.defer_wake_ns : 0;
    uint32_t cached_rx = gtq_ld_acq(&c->rx_count);

    for (uint32_t i = 0; i < p.count; i++) {
        if (p.gap_ns) {
            uint64_t until = gtq_now_ns() + p.gap_ns;
            while (gtq_now_ns() < until)
                __nanosleep(10000);
        }
        const uint64_t seq = p.seq_base + i;
        const uint32_t slot = gtq_slot(seq, p.nslots);
        const uint64_t deadline = gtq_now_ns() + p.timeout_ns;
        gtq_sqe s = {};

        if (p.op == GTQ_OP_SEND) {
            // Ownership: slot reusable only after its previous send's CQE was reaped.
            if (seq >= p.nslots && !(p.faults & GTQ_FAULT_NO_SLOT_GATE))
                while (gtq_ld_acq(&c->slot_done[slot]) < seq - p.nslots + 1) {
                    c->slot_wait_spins++;
                    // Liveness: the CQE we wait for needs a running poller.
                    __threadfence_system();
                    q.maybe_request_wakeup(c, wake_after);
                    if (gtq_now_ns() > deadline) { gtq_fail(c, GTQ_E_SLOT_TIMEOUT); return; }
                }
            // Receiver flow control (keeps UDP rcvbuf drops out of correctness checks).
            if (p.rx_window)
                while (cached_rx + p.rx_window <= seq) {
                    cached_rx = gtq_ld_acq(&c->rx_count);
                    if (cached_rx + p.rx_window > seq) break;
                    c->rx_wait_spins++;
                    if (gtq_now_ns() > deadline) { gtq_fail(c, GTQ_E_RX_TIMEOUT); return; }
                }
            uint8_t *b = (uint8_t *)p.buf_dev + (uint64_t)slot * p.payload_len;
            for (int k = 0; k < 8; k++) b[k] = (uint8_t)(seq >> (8 * k));
            for (uint32_t k = 8; k < p.payload_len; k++) b[k] = (uint8_t)(seq * 31 + k);

            s.opcode = GTQ_OP_SEND;
            s.fd = p.fd;
            s.addr = p.buf_host + (uint64_t)slot * p.payload_len; // kernel uses the host VA
            s.len = p.payload_len;
            s.user_data = seq;
        } else {
            s.opcode = GTQ_OP_NOP;
            s.fd = -1;
            s.user_data = GTQ_NOP_TAG | i;
        }

        if (!q.reserve(c, wake_after, deadline)) { gtq_fail(c, GTQ_E_SQ_FULL_TIMEOUT); return; }
        q.publish(s, c, wake_after);
    }
}

// gtq checksum: sum_i w_i * (2i+1) over little-endian u64 words (zero-padded
// tail). Must match gtq_wire::checksum. Read by a whole warp so the PCIe reads
// of the (host-resident) packet overlap; __ldcv bypasses GPU caches so a
// reused slot is never served stale.
__device__ uint64_t gtq_warp_checksum(const uint8_t *b, uint32_t len)
{
    const uint32_t lane = threadIdx.x & 31, nwords = (len + 7) / 8;
    uint64_t s = 0;
    for (uint32_t i = lane; i < nwords; i += 32) {
        uint64_t w = 0;
        if (i * 8 + 8 <= len) {
            w = __ldcv((const unsigned long long *)(b + i * 8));
        } else {
            for (uint32_t k = 0; i * 8 + k < len; k++)
                w |= (uint64_t)__ldcv(b + i * 8 + k) << (8 * k);
        }
        s += w * (2ull * i + 1);
    }
    for (int o = 16; o; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// gpu-generated payloads (m5)

// SplitMix64 finalizer; must match gtq_wire::splitmix64.
__device__ inline uint64_t gtq_splitmix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Word k of message seq; must match gtq_wire::gen_word.
__device__ inline uint64_t gtq_gen_word(uint64_t seq, uint64_t k)
{
    return k == 0 ? seq : gtq_splitmix64(seq * GTQ_GEN_K + k);
}

// The whole warp computes message `seq` and writes its `len` bytes to `dst`
// (pinned host memory for the send slots, or device memory for launch-copy).
// Strong (volatile) stores, coalesced across lanes. Ordering with respect to
// the publish is the caller's job (one release after __syncwarp()).
__device__ void gtq_warp_gen(uint8_t *dst, uint64_t seq, uint32_t len, bool v16, bool weak = false)
{
    const uint32_t lane = threadIdx.x & 31, nfull = len / 8;
    if (weak) {
        // Plain stores: the memory system may merge them into full-line
        // writes. Ordering comes from the caller's __syncwarp + release.
        for (uint32_t i = lane; i < nfull; i += 32)
            ((uint64_t *)dst)[i] = gtq_gen_word(seq, i);
    } else if (v16) {
        const uint32_t npairs = nfull / 2;
        for (uint32_t i = lane; i < npairs; i += 32) {
            const uint64_t a = gtq_gen_word(seq, 2 * i), b = gtq_gen_word(seq, 2 * i + 1);
            asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" ::"l"(dst + 16 * i), "l"(a), "l"(b) : "memory");
        }
        if ((nfull & 1) && lane == 0)
            ((volatile uint64_t *)dst)[nfull - 1] = gtq_gen_word(seq, nfull - 1);
    } else {
        for (uint32_t i = lane; i < nfull; i += 32)
            ((volatile uint64_t *)dst)[i] = gtq_gen_word(seq, i);
    }
    if (lane == 0 && (len & 7)) {
        const uint64_t w = gtq_gen_word(seq, nfull);
        for (uint32_t k = 0; k < (len & 7); k++)
            ((volatile uint8_t *)dst)[nfull * 8 + k] = (uint8_t)(w >> (8 * k));
    }
}

__device__ inline void gtq_spin_ns(uint64_t ns)
{
    if (ns) {
        const uint64_t until = gtq_now_ns() + ns;
        while (gtq_now_ns() < until) {}
    }
}

// Persistent request/response kernel, one warp. Per request:
//   1. lane 0 waits for the doorbell (CPU released request seq),
//   2. the warp checksums the CPU-prepared packet and compares it with the
//      expected value (the data-dependent decision: send only if it matches),
//   3. optional simulated compute,
//   4. lane 0 submits: gpu-direct publishes the SEND SQE itself; the relay
//      modes raise `ready` for a CPU thread.
// With GTQ_RR_OPT_PRESTAGE, gpu-direct writes + fences the SQE for request
// seq+1 right after handling seq (off the critical path), so the trigger is a
// single relaxed tail store. A mismatching length/seq falls back to publish().
__device__ inline gtq_sqe gtq_send_sqe(const gtq_rr_params &p, uint64_t seq, uint32_t len)
{
    gtq_sqe s = {};
    s.fd = p.fd;
    s.user_data = seq;
    if (p.opts & GTQ_RR_OPT_FIXED_FILE) {
        s.fd = 0; // registered file index
        s.flags = GTQ_IOSQE_FIXED_FILE;
    }
    if (p.opts & GTQ_RR_OPT_SENDMSG) {
        // Length lives in the slot's iovec, written by the CPU with the packet.
        s.opcode = GTQ_OP_SENDMSG;
        s.addr = p.msg_host + (uint64_t)gtq_slot(seq, p.nslots) * p.msg_stride;
        s.len = 1;
    } else {
        s.opcode = GTQ_OP_SEND;
        s.addr = p.buf_host + (uint64_t)gtq_slot(seq, p.nslots) * p.slot_size; // kernel uses the host VA
        s.len = len;
    }
    return s;
}

// Doorbell polling with 4 relaxed loads in flight, issued ~RTT/4 apart. A
// serial poll detects a doorbell after RTT/2 (expected wait for the next
// issue) + RTT; keeping 4 staggered loads in flight cuts the wait to ~RTT/8.
// Each load is re-issued as soon as its value is consumed, which keeps them
// staggered. The loads are relaxed (an acquire load would serialize them);
// subsequent packet reads are __ldcv (refetched from host memory) and issued
// only after this value is consumed, and every request's checksum verifies
// that no stale packet data was read.
__device__ uint64_t gtq_poll_staggered(uint64_t *db, uint64_t next)
{
    volatile uint64_t *v = db;
    auto gap = [] {
        long long t = clock64();
        while (clock64() - t < 400) {}
    };
    uint64_t r0 = *v; gap();
    uint64_t r1 = *v; gap();
    uint64_t r2 = *v; gap();
    uint64_t r3 = *v;
    for (;;) {
        if (r0 >= next) return r0;
        r0 = *v;
        if (r1 >= next) return r1;
        r1 = *v;
        if (r2 >= next) return r2;
        r2 = *v;
        if (r3 >= next) return r3;
        r3 = *v;
    }
}

__global__ void gtq_rr_kernel(gtq_sq_dev qd, gtq_ctrl *c, gtq_rr_chan *ch, gtq_rr_params p)
{
    const uint32_t lane = threadIdx.x & 31;
    const bool direct = p.mode == GTQ_MODE_GPU_DIRECT;
    const bool sendmsg = p.opts & GTQ_RR_OPT_SENDMSG;
    const bool prestage = direct && (p.opts & GTQ_RR_OPT_PRESTAGE) && (p.stage_len || sendmsg);
    const bool poll2 = p.opts & GTQ_RR_OPT_POLL2;
    const bool packed = (p.opts & GTQ_RR_OPT_PACKED) && p.desc_dev;
    const bool mirror = (p.opts & GTQ_RR_OPT_MIRROR) && p.mirror_dev;
    // M5: the GPU generates the payload. One release must then order the
    // payload before the publish (tail or ready); lanefence fences in every
    // lane instead, and GEN_RELAXED (negative control N4) has no barrier.
    const bool gen = p.opts & GTQ_RR_OPT_GEN;
    const bool v16 = p.opts & GTQ_RR_OPT_GEN_V16;
    const bool lanefence = p.opts & GTQ_RR_OPT_GEN_LANEFENCE;
    const bool gen_relaxed = p.opts & GTQ_RR_OPT_GEN_RELAXED;
    const bool gen_release = gen && !lanefence && !gen_relaxed;
    const auto ready_order = gen ? (gen_release ? cuda::memory_order_release : cuda::memory_order_relaxed)
                                 : (p.opts & GTQ_RR_OPT_RELAXED_READY) ? cuda::memory_order_relaxed
                                                                       : cuda::memory_order_release;

    GtqSqProducer q;
    uint64_t staged_seq = ~0ull, n_req = 0, n_mis = 0, hits = 0, misses = 0;
    uint32_t staged_len = 0;
    if (direct && lane == 0) {
        q = GtqSqProducer(qd, c, gen_relaxed ? GTQ_FAULT_NO_FENCE : 0, p.opts & GTQ_RR_OPT_LEGACY_FENCE);
        q.gpu_wakecheck = !(p.opts & GTQ_RR_OPT_CPU_WAKECHECK);
        if (prestage) {
            q.reserve(c, 0, ~0ull);
            q.stage(gtq_send_sqe(p, 0, p.stage_len));
            staged_seq = 0;
            staged_len = p.stage_len;
        }
    }
    uint64_t next = 1;

    for (;;) {
        uint64_t db = 0;
        uint32_t dlen = 0, dsum32 = 0;
        if (lane == 0) {
            if (packed) {
                // One 16-byte load returns doorbell + descriptor (no second
                // round trip). The desc lives in pinned host memory or, with
                // BAR1, in this GPU's own memory (local polling).
                unsigned long long a, b;
                do {
                    asm volatile("ld.volatile.global.v2.u64 {%0,%1}, [%2];" : "=l"(a), "=l"(b) : "l"(p.desc_dev) : "memory");
                } while (a < next);
                db = a;
                dlen = (uint32_t)b;
                dsum32 = (uint32_t)(b >> 32);
            } else if (poll2) {
                for (;;) {
                    db = gtq_ld_acq(&ch->doorbell);
                    if (db >= next) break;
                    if (gtq_ld_acq(&ch->stop)) { db = GTQ_DOORBELL_STOP; break; }
                }
            } else if (p.opts & GTQ_RR_OPT_STAGGER) {
                db = gtq_poll_staggered(&ch->doorbell, next);
            } else {
                do db = gtq_ld_acq(&ch->doorbell); while (db < next); // one PCIe read per poll
            }
        }
        db = __shfl_sync(0xffffffffu, db, 0);
        if (db == GTQ_DOORBELL_STOP) return;
        __syncwarp(); // order lane 0's acquire of the doorbell before all lanes' packet reads
        next = db + 1;

        const uint64_t seq = db - 1;
        const uint32_t slot = gtq_slot(seq, p.nslots);
        uint32_t len;
        uint64_t want;
        if (packed) {
            len = __shfl_sync(0xffffffffu, dlen, 0);
            want = __shfl_sync(0xffffffffu, dsum32, 0);
        } else {
            len = __ldcv(&ch->req_len);
            want = __ldcv((const unsigned long long *)&ch->req_sum);
        }
        uint8_t *pkt = (uint8_t *)p.buf_dev + (uint64_t)slot * p.slot_size;
        // MIRROR: checksum the VRAM copy (local reads); the kernel sends the host copy.
        const uint8_t *src = mirror ? (const uint8_t *)p.mirror_dev + (uint64_t)slot * p.slot_size : pkt;
        uint64_t sum = want;
        if (gen) {
            // Compute, then the warp writes the result as the UDP payload.
            if (lane == 0)
                gtq_spin_ns(p.compute_ns);
            __syncwarp();
            gtq_warp_gen(pkt, seq, len, v16, p.opts & GTQ_RR_OPT_GEN_WEAK);
            if (lanefence)
                __threadfence_system();
            __syncwarp(); // all lanes' payload stores ordered before lane 0's publish
        } else {
            sum = gtq_warp_checksum(src, len);
            if (packed)
                sum = (uint32_t)(sum ^ (sum >> 32)); // compare the folded checksum
        }

        if (lane == 0) {
            if (!gen)
                gtq_spin_ns(p.compute_ns);
            // critical path: trigger the send
            if (sum != want) {
                gtq_st_rlx(&ch->sum_mismatch, ++n_mis); // decision: do not send
            } else if (direct) {
                if (prestage && staged_seq == seq && (sendmsg || staged_len == len)) {
                    q.publish_staged(c, 0, gen_release);
                    hits++;
                } else {
                    // One outstanding request: the SQ always has room unless SQPOLL
                    // stalls; wait (with wakeup requests) rather than drop.
                    q.reserve(c, 0, ~0ull);
                    q.publish(gtq_send_sqe(p, seq, len), c, 0);
                    misses += prestage;
                }
                staged_seq = ~0ull;
            } else {
                gtq_sys_u64(ch->ready).store(db, ready_order);
            }
            // off the critical path
            gtq_st_rlx(&ch->requests, ++n_req);
            gtq_st_rlx(&ch->done, db);
            if (prestage) {
                gtq_st_rlx(&ch->prestage_hits, hits);
                gtq_st_rlx(&ch->prestage_misses, misses);
                q.reserve(c, 0, ~0ull);
                q.stage(gtq_send_sqe(p, seq + 1, len)); // assume the next request has the same length
                staged_seq = seq + 1;
                staged_len = len;
            }
        }
        __syncwarp();
    }
}

// Persistent GPU-generated stream (M5), one warp. The GPU emits messages at
// its own pace with no per-message CPU doorbell. Per event:
//   1. data-dependent emission: only events passing a predicate produce a
//      message (emit_pct),
//   2. lane 0 waits for the buffer slot (its previous send completed) and for
//      the receiver window; before ever waiting it publishes what it holds,
//   3. the warp generates the payload into the slot,
//   4. gpu-direct pushes a SEND SQE; every `batch` messages one release store
//      publishes the tail (relay modes: the `ready` count).
__device__ inline gtq_sqe gtq_stream_sqe(const gtq_stream_params &p, uint64_t seq, uint32_t slot)
{
    gtq_sqe s = {};
    s.opcode = GTQ_OP_SEND;
    s.fd = p.fd;
    if (p.opts & GTQ_RR_OPT_FIXED_FILE) {
        s.fd = 0;
        s.flags = GTQ_IOSQE_FIXED_FILE;
    }
    s.addr = p.buf_host + (uint64_t)slot * p.slot_size;
    s.len = p.payload_len;
    s.user_data = seq;
    return s;
}

__global__ void gtq_stream_kernel(gtq_sq_dev qd, gtq_ctrl *c, gtq_rr_chan *ch, gtq_stream_params p)
{
    const uint32_t lane = threadIdx.x & 31;
    const bool direct = p.mode == GTQ_MODE_GPU_DIRECT;
    const bool v16 = p.opts & GTQ_RR_OPT_GEN_V16;
    const bool lanefence = p.opts & GTQ_RR_OPT_GEN_LANEFENCE;
    const bool relaxed = p.opts & GTQ_RR_OPT_GEN_RELAXED;
    const bool release = !lanefence && !relaxed;
    const bool weak = p.opts & GTQ_RR_OPT_GEN_WEAK;
    const bool cgate = p.opts & GTQ_RR_OPT_GEN_CGATE;
    const bool gso = p.opts & GTQ_RR_OPT_GEN_GSO; // slot_size == payload_len (contiguous)
    const uint32_t batch = p.batch ? p.batch : 1;

    GtqSqProducer q;
    if (direct && lane == 0) {
        q = GtqSqProducer(qd, c, relaxed ? GTQ_FAULT_NO_FENCE : 0);
        q.gpu_wakecheck = !(p.opts & GTQ_RR_OPT_CPU_WAKECHECK); // a CPU thread may watch NEED_WAKEUP
    }
    uint64_t m = p.seq_base; // next message seq (identical in all lanes)
    uint32_t mslot = gtq_slot(m, p.nslots); // == m % nslots, advanced incrementally (no division)
    uint32_t first_slot = mslot;            // slot of the first pending message
    uint64_t cached_done = 0; // cgate: last observed in-order completion count
    uint32_t pending = 0, cached_rx = 0;
    uint64_t publishes = 0, waits = 0, events = 0, done_reloads = 0, rx_reloads = 0;
    uint64_t gate_ns = 0, commit_ns = 0; // GPU-side time accounting (lane 0)
    const uint64_t t_start = gtq_now_ns();

    auto commit = [&] { // lane 0: publish messages [m - pending, m)
        if (!pending)
            return;
        const uint64_t tc = gtq_now_ns();
        if (direct && gso) {
            // One SEND for the whole contiguous run; the kernel segments it
            // into `pending` datagrams (UDP_SEGMENT set on the socket).
            const uint64_t first = m - pending;
            gtq_sqe s = gtq_stream_sqe(p, first, first_slot);
            s.len = pending * p.payload_len;
            s.user_data = first | ((uint64_t)pending << GTQ_GSO_COUNT_SHIFT);
            if (!q.has_space())
                q.reserve(c, 0, gtq_now_ns() + p.timeout_ns);
            q.push(s);
            q.commit(c, 1, !relaxed);
        } else if (direct)
            // SQEs are written after any per-lane fence (+lanefence), so the
            // tail store itself must be a release (only N4 omits it).
            q.commit(c, pending, !relaxed);
        else
            gtq_sys_u64(ch->ready).store(m, release ? cuda::memory_order_release : cuda::memory_order_relaxed);
        publishes++;
        pending = 0;
        first_slot = mslot;
        commit_ns += gtq_now_ns() - tc;
    };

    for (uint64_t e = 0; e < p.events; e++) {
        if (p.emit_pct < 100 && (uint32_t)(gtq_splitmix64(e ^ 0xE5E5E5E5ull) % 100) >= p.emit_pct)
            continue; // data-dependent: this event produces no message
        events++;
        const uint32_t slot = mslot;
        uint32_t abort = 0;
        if (lane == 0) {
            // %globaltimer is read only once the GPU actually has to wait.
            uint64_t deadline = ~0ull;
            auto expired = [&] {
                const uint64_t t = gtq_now_ns();
                if (deadline == ~0ull)
                    deadline = t + p.timeout_ns;
                return t > deadline;
            };
            // Ownership: the slot's previous message (m - nslots) must have
            // completed. cgate: completions are in order, so one cached count
            // answers this for every slot; re-read only once it looks stale.
            if (cgate && m >= p.nslots && cached_done + p.nslots <= m) {
                cached_done = gtq_ld_acq(&c->completed);
                done_reloads++;
                if (cached_done + p.nslots <= m) {
                    commit();
                    const uint64_t tg = gtq_now_ns();
                    while ((cached_done = gtq_ld_acq(&c->completed)) + p.nslots <= m) {
                        if (direct) {
                            __threadfence_system();
                            q.maybe_request_wakeup(c, 0);
                        }
                        if (expired()) { gtq_fail(c, GTQ_E_SLOT_TIMEOUT); abort = 1; break; }
                    }
                    gate_ns += gtq_now_ns() - tg;
                }
            } else if (!cgate && m >= p.nslots && gtq_ld_acq(&c->slot_done[slot]) < m - p.nslots + 1) {
                commit(); // never wait while holding unpublished messages
                while (gtq_ld_acq(&c->slot_done[slot]) < m - p.nslots + 1) {
                    if (direct) {
                        __threadfence_system();
                        q.maybe_request_wakeup(c, 0); // liveness: the CQE needs a running poller
                    }
                    if (expired()) { gtq_fail(c, GTQ_E_SLOT_TIMEOUT); abort = 1; break; }
                }
            }
            // Flow control: at most `window` messages beyond the receiver's ACK.
            if (!abort && (uint64_t)cached_rx + p.window <= m) {
                cached_rx = gtq_ld_acq(&c->rx_count);
                rx_reloads++;
                if ((uint64_t)cached_rx + p.window <= m) {
                    commit();
                    waits++;
                    while ((uint64_t)(cached_rx = gtq_ld_acq(&c->rx_count)) + p.window <= m)
                        if (expired()) { gtq_fail(c, GTQ_E_RX_TIMEOUT); abort = 1; break; }
                }
            }
            if (!abort && direct && !gso && !q.has_space()) {
                commit(); // unpublished SQEs can never be consumed
                if (!q.reserve(c, 0, gtq_now_ns() + p.timeout_ns)) { gtq_fail(c, GTQ_E_SQ_FULL_TIMEOUT); abort = 1; }
            }
            if (!abort)
                gtq_spin_ns(p.compute_ns);
        }
        if (__shfl_sync(0xffffffffu, abort, 0))
            break;
        __syncwarp();
        gtq_warp_gen((uint8_t *)p.buf_dev + (uint64_t)slot * p.slot_size, m, p.payload_len, v16, weak);
        if (lanefence)
            __threadfence_system();
        __syncwarp(); // payload stores of all lanes ordered before lane 0's publish
        if (lane == 0) {
            if (direct && !gso)
                q.push(gtq_stream_sqe(p, m, slot));
            pending++;
        }
        m++;
        mslot = (mslot + 1 == p.nslots) ? 0 : mslot + 1;
        // GSO runs must be contiguous: also publish at the end of the ring.
        if (lane == 0 && (pending >= batch || (gso && mslot == 0)))
            commit();
    }
    if (lane == 0) {
        commit();
        gtq_st_rlx(&ch->publishes, publishes);
        gtq_st_rlx(&ch->window_waits, waits);
        // stream: prestage_* counters are unused; report PCIe re-reads instead
        gtq_st_rlx(&ch->prestage_hits, done_reloads);
        gtq_st_rlx(&ch->prestage_misses, rx_reloads);
        // GPU time accounting (probe stat fields are unused by the stream)
        gtq_st_rlx(&c->rx_wait_spins, gtq_now_ns() - t_start); // total kernel loop ns
        gtq_st_rlx(&c->slot_wait_spins, gate_ns);               // waiting for completions
        gtq_st_rlx(&c->head_reloads, commit_ns);                // publishing (barrier + SQE)
        gtq_st_rlx(&ch->requests, events);
        gtq_sys_u64(ch->done).store(m, cuda::memory_order_release);
    }
}

// Block-parallel GPU-generated stream (M6). Per batch of B = blockDim/32
// messages: thread 0 gates the whole batch (buffer ring + receiver window),
// then warp w generates message m+w in parallel, every warp fences its own
// stores (system scope), __syncthreads, and thread 0 publishes the batch with
// one SQE (GSO) / B SQEs, or advances `ready`. The batch never crosses the
// ring end because nslots % B == 0 and batches start at multiples of B.
__global__ void __launch_bounds__(1024, 1) gtq_stream_block_kernel(gtq_sq_dev qd, gtq_ctrl *c, gtq_rr_chan *ch, gtq_stream_params p)
{
    const uint32_t warp = threadIdx.x >> 5, B = blockDim.x >> 5;
    const bool t0 = threadIdx.x == 0;
    const bool direct = p.mode == GTQ_MODE_GPU_DIRECT;
    const bool gso = p.opts & GTQ_RR_OPT_GEN_GSO;
    const bool relaxed = p.opts & GTQ_RR_OPT_GEN_RELAXED; // negative control: no fences
    const bool v16 = p.opts & GTQ_RR_OPT_GEN_V16;
    const bool weak = p.opts & GTQ_RR_OPT_GEN_WEAK;
    __shared__ uint32_t s_abort;

    GtqSqProducer q;
    if (direct && t0) {
        q = GtqSqProducer(qd, c, relaxed ? GTQ_FAULT_NO_FENCE : 0);
        q.gpu_wakecheck = !(p.opts & GTQ_RR_OPT_CPU_WAKECHECK);
    }
    uint64_t m = p.seq_base;
    uint32_t mslot = gtq_slot(m, p.nslots);
    uint64_t cached_done = 0, publishes = 0, waits = 0, done_reloads = 0, rx_reloads = 0, gate_ns = 0, commit_ns = 0;
    uint32_t cached_rx = 0;
    const uint64_t t_start = gtq_now_ns();

    for (uint64_t e = 0; e < p.events; e += B) {
        const uint32_t cnt = (uint32_t)min((uint64_t)B, p.events - e);
        const uint64_t last = m + cnt - 1; // last message of this batch
        if (t0) {
            uint32_t abort = 0;
            uint64_t deadline = ~0ull;
            auto expired = [&] {
                const uint64_t t = gtq_now_ns();
                if (deadline == ~0ull) deadline = t + p.timeout_ns;
                return t > deadline;
            };
            // Ownership for the whole batch: message last - nslots completed.
            if (last >= p.nslots && cached_done + p.nslots <= last) {
                cached_done = gtq_ld_acq(&c->completed);
                done_reloads++;
                const uint64_t tg = gtq_now_ns();
                while (cached_done + p.nslots <= last) {
                    if (direct) {
                        __threadfence_system();
                        q.maybe_request_wakeup(c, 0);
                    }
                    if (expired()) { gtq_fail(c, GTQ_E_SLOT_TIMEOUT); abort = 1; break; }
                    cached_done = gtq_ld_acq(&c->completed);
                }
                gate_ns += gtq_now_ns() - tg;
            }
            if (!abort && (uint64_t)cached_rx + p.window <= last) {
                cached_rx = gtq_ld_acq(&c->rx_count);
                rx_reloads++;
                if ((uint64_t)cached_rx + p.window <= last) {
                    waits++;
                    while ((uint64_t)(cached_rx = gtq_ld_acq(&c->rx_count)) + p.window <= last)
                        if (expired()) { gtq_fail(c, GTQ_E_RX_TIMEOUT); abort = 1; break; }
                }
            }
            if (!abort && direct && !q.has_space() && !q.reserve(c, 0, gtq_now_ns() + p.timeout_ns)) {
                gtq_fail(c, GTQ_E_SQ_FULL_TIMEOUT);
                abort = 1;
            }
            if (!abort)
                gtq_spin_ns(p.compute_ns);
            s_abort = abort;
        }
        __syncthreads();
        if (s_abort)
            break;
        uint64_t tc = 0;
        if (warp < cnt) // cnt >= 1, so warp 0 (thread 0) always generates
            gtq_warp_gen((uint8_t *)p.buf_dev + (uint64_t)(mslot + warp) * p.slot_size, m + warp, p.payload_len, v16, weak);
        if (t0 && direct && gso) {
            // Write the batch's SQE *before* thread 0's system fence below, so
            // that fence also orders the SQE ahead of the relaxed tail store.
            // (Writing it after the fence let SQPOLL see the new tail with the
            // previous lap's SQE still in the slot: a stale resend, caught by
            // the CQE identity check.)
            tc = gtq_now_ns();
            gtq_sqe s = gtq_stream_sqe(p, m, mslot);
            s.len = cnt * p.payload_len;
            s.user_data = m | ((uint64_t)cnt << GTQ_GSO_COUNT_SHIFT);
            q.push(s); // space was reserved by the gate above
        }
        if (warp < cnt && !relaxed)
            __threadfence_system(); // each warp orders its own payload (and thread 0 its SQE) stores
        __syncthreads(); // every message of the batch is written and fenced
        if (t0) {
            if (!(direct && gso))
                tc = gtq_now_ns();
            if (direct && gso) {
                q.commit(c, 1, false); // payloads and SQE already fenced
            } else if (direct) {
                for (uint32_t i = 0; i < cnt; i++) {
                    if (!q.has_space())
                        q.reserve(c, 0, gtq_now_ns() + p.timeout_ns);
                    q.push(gtq_stream_sqe(p, m + i, mslot + i));
                }
                q.commit(c, cnt, !relaxed); // these SQEs were written after the fence
            } else {
                gtq_sys_u64(ch->ready).store(m + cnt, cuda::memory_order_relaxed);
            }
            publishes++;
            commit_ns += gtq_now_ns() - tc;
        }
        m += cnt;
        mslot += cnt;
        if (mslot >= p.nslots)
            mslot -= p.nslots;
    }
    if (t0) {
        gtq_st_rlx(&ch->publishes, publishes);
        gtq_st_rlx(&ch->window_waits, waits);
        gtq_st_rlx(&ch->requests, m - p.seq_base);
        gtq_st_rlx(&ch->prestage_hits, done_reloads);
        gtq_st_rlx(&ch->prestage_misses, rx_reloads);
        gtq_st_rlx(&c->rx_wait_spins, gtq_now_ns() - t_start);
        gtq_st_rlx(&c->slot_wait_spins, gate_ns);
        gtq_st_rlx(&c->head_reloads, commit_ns);
        gtq_sys_u64(ch->done).store(m, cuda::memory_order_release);
    }
}

// launch-copy baseline: one warp generates message `seq` into device memory.
__global__ void gtq_gen_once_kernel(uint8_t *dev_buf, uint64_t seq, uint32_t len, uint64_t compute_ns)
{
    if (threadIdx.x == 0)
        gtq_spin_ns(compute_ns);
    __syncwarp();
    gtq_warp_gen(dev_buf, seq, len, true);
}

// c abi exports

extern "C" int gtq_device_info(char *name, size_t name_len, int *major, int *minor, int *pageable)
{
    cudaDeviceProp dp;
    cudaError_t e = cudaGetDeviceProperties(&dp, 0);
    if (e) return e;
    strncpy(name, dp.name, name_len - 1);
    name[name_len - 1] = 0;
    *major = dp.major;
    *minor = dp.minor;
    return cudaDeviceGetAttribute(pageable, cudaDevAttrPageableMemoryAccess, 0);
}

extern "C" int gtq_host_register(void *ptr, size_t len, void **dev)
{
    cudaError_t e = cudaHostRegister(ptr, len, cudaHostRegisterMapped);
    if (e) return e;
    return cudaHostGetDevicePointer(dev, ptr, 0);
}

extern "C" int gtq_host_unregister(void *ptr) { return cudaHostUnregister(ptr); }

extern "C" int gtq_host_alloc(size_t len, void **host, void **dev)
{
    cudaError_t e = cudaHostAlloc(host, len, cudaHostAllocMapped);
    if (e) return e;
    memset(*host, 0, len);
    return cudaHostGetDevicePointer(dev, *host, 0);
}

extern "C" int gtq_host_free(void *host) { return cudaFreeHost(host); }

extern "C" int gtq_launch_probe(const gtq_sq_dev *q, gtq_ctrl *ctrl_dev, const gtq_probe_params *p)
{
    gtq_probe_kernel<<<1, 1, 0, cudaStreamPerThread>>>(*q, ctrl_dev, *p);
    return cudaGetLastError();
}

extern "C" int gtq_launch_rr(const gtq_sq_dev *q, gtq_ctrl *ctrl_dev, gtq_rr_chan *chan_dev, const gtq_rr_params *p)
{
    gtq_rr_kernel<<<1, 32, 0, cudaStreamPerThread>>>(*q, ctrl_dev, chan_dev, *p);
    return cudaGetLastError();
}

extern "C" int gtq_launch_stream(const gtq_sq_dev *q, gtq_ctrl *ctrl_dev, gtq_rr_chan *chan_dev, const gtq_stream_params *p)
{
    gtq_stream_kernel<<<1, 32, 0, cudaStreamPerThread>>>(*q, ctrl_dev, chan_dev, *p);
    return cudaGetLastError();
}

extern "C" int gtq_launch_stream_block(const gtq_sq_dev *q, gtq_ctrl *ctrl_dev, gtq_rr_chan *chan_dev, const gtq_stream_params *p)
{
    const uint32_t b = p->batch ? p->batch : 1;
    if (b > 32 || p->nslots % b || p->seq_base % b || p->emit_pct < 100)
        return (int)cudaErrorInvalidValue;
    gtq_stream_block_kernel<<<1, 32 * b, 0, cudaStreamPerThread>>>(*q, ctrl_dev, chan_dev, *p);
    return cudaGetLastError();
}

extern "C" int gtq_gen_launch_copy(void *host_dst, void *dev_buf, uint64_t seq, uint32_t len, uint64_t compute_ns)
{
    gtq_gen_once_kernel<<<1, 32, 0, cudaStreamPerThread>>>((uint8_t *)dev_buf, seq, len, compute_ns);
    cudaError_t e = cudaMemcpyAsync(host_dst, dev_buf, len, cudaMemcpyDeviceToHost, cudaStreamPerThread);
    if (e) return e;
    return cudaStreamSynchronize(cudaStreamPerThread);
}

extern "C" int gtq_dev_alloc(size_t len, void **dev) { return cudaMalloc(dev, len); }

// bar1 vram via vulkan interop
struct GtqBar1 {
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    cudaExternalMemory_t ext = nullptr;
    void *devptr = nullptr;
};

extern "C" int gtq_bar1_free(void *handle)
{
    GtqBar1 *b = (GtqBar1 *)handle;
    if (!b) return 0;
    if (b->devptr) cudaFree(b->devptr);
    if (b->ext) cudaDestroyExternalMemory(b->ext);
    if (b->mem) {
        vkUnmapMemory(b->dev, b->mem);
        vkFreeMemory(b->dev, b->mem, nullptr);
    }
    if (b->dev) vkDestroyDevice(b->dev, nullptr);
    if (b->inst) vkDestroyInstance(b->inst, nullptr);
    delete b;
    return 0;
}

extern "C" int gtq_bar1_alloc(size_t len, void **host, void **dev, void **handle)
{
    GtqBar1 *b = new GtqBar1;
    auto fail = [&](int code) { gtq_bar1_free(b); return code; };
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &b->inst) != VK_SUCCESS) return fail(-1);

    // The Vulkan device with the same UUID as CUDA device 0.
    cudaDeviceProp cp;
    if (cudaGetDeviceProperties(&cp, 0)) return fail(-2);
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(b->inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(b->inst, &n, pds.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto d : pds) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &id;
        vkGetPhysicalDeviceProperties2(d, &p2);
        if (!memcmp(id.deviceUUID, cp.uuid.bytes, VK_UUID_SIZE)) pd = d;
    }
    if (!pd) return fail(-3);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueCount = 1;
    q.pQueuePriorities = &prio;
    const char *exts[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &q;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = exts;
    if (vkCreateDevice(pd, &dci, nullptr, &b->dev) != VK_SUCCESS) return fail(-4);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    int type = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mp.memoryTypes[i].propertyFlags & want) == want) { type = (int)i; break; }
    if (type < 0) return fail(-5); // resizable BAR not available

    VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &exp;
    mai.allocationSize = len;
    mai.memoryTypeIndex = (uint32_t)type;
    if (vkAllocateMemory(b->dev, &mai, nullptr, &b->mem) != VK_SUCCESS) return fail(-6);
    if (vkMapMemory(b->dev, b->mem, 0, len, 0, host) != VK_SUCCESS) return fail(-7);

    auto getfd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(b->dev, "vkGetMemoryFdKHR");
    VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gfi.memory = b->mem;
    gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    if (!getfd || getfd(b->dev, &gfi, &fd) != VK_SUCCESS) return fail(-8);

    cudaExternalMemoryHandleDesc hd{};
    hd.type = cudaExternalMemoryHandleTypeOpaqueFd;
    hd.handle.fd = fd; // owned by CUDA after a successful import
    hd.size = len;
    cudaError_t e = cudaImportExternalMemory(&b->ext, &hd);
    if (e) return fail(e);
    cudaExternalMemoryBufferDesc bd{};
    bd.size = len;
    e = cudaExternalMemoryGetMappedBuffer(&b->devptr, b->ext, &bd);
    if (e) return fail(e);
    *dev = b->devptr;
    *handle = b;
    return 0;
}

extern "C" int gtq_dev_free(void *dev) { return cudaFree(dev); }

extern "C" int gtq_sync(void) { return cudaStreamSynchronize(cudaStreamPerThread); }

extern "C" const char *gtq_error_string(int err) { return cudaGetErrorString((cudaError_t)err); }

extern "C" size_t gtq_abi_layout(size_t *out, size_t n)
{
    const size_t v[] = {
        sizeof(gtq_sqe),           offsetof(gtq_sqe, user_data),   sizeof(gtq_sq_dev),
        sizeof(gtq_ctrl),          offsetof(gtq_ctrl, wake_served), offsetof(gtq_ctrl, rx_count),
        offsetof(gtq_ctrl, slot_done), sizeof(gtq_probe_params),   offsetof(gtq_probe_params, seq_base),
        offsetof(gtq_probe_params, buf_host), offsetof(gtq_probe_params, faults),
        sizeof(gtq_rr_chan),       offsetof(gtq_rr_chan, req_sum), offsetof(gtq_rr_chan, ready),
        offsetof(gtq_rr_chan, requests), sizeof(gtq_rr_params),  offsetof(gtq_rr_params, buf_host),
        offsetof(gtq_rr_chan, prestage_misses), offsetof(gtq_rr_params, compute_ns),
        offsetof(gtq_rr_params, msg_host),      sizeof(gtq_rr_params),
        offsetof(gtq_rr_chan, window_waits),    sizeof(gtq_stream_params),
        offsetof(gtq_stream_params, events),    offsetof(gtq_stream_params, buf_host),
        offsetof(gtq_ctrl, completed),       sizeof(gtq_rr_params),
        offsetof(gtq_rr_params, desc_dev),   sizeof(gtq_rr_desc),
    };
    size_t m = sizeof v / sizeof v[0];
    for (size_t i = 0; i < m && i < n; i++) out[i] = v[i];
    return m;
}
