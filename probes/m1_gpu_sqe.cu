// M1 decision gate: can a CUDA kernel author SQEs in the *live* io_uring SQ
// (SQPOLL | NO_MMAP, ring memory registered with CUDA) and have the kernel's
// SQPOLL thread execute them -- with no user-space submission on the CPU?
//
//   T1  GPU-authored NOP
//   T2  one GPU-authored UDP send, verified by a receiver
//   T3  stress: many sends through a tiny ring (wraparound, SQ-full
//       backpressure, CQE-gated buffer reuse with poison check)
//   T4  idle: gaps longer / shorter than sq_thread_idle (NEED_WAKEUP path)
//   T5  forced SQ-full backpressure (burst into a sleeping poller)
//
// liburing is used ONLY for ring setup/teardown. The CPU never writes the SQ
// tail: no io_uring_submit()/io_uring_get_sqe(). The CPU reads the CQ by hand
// and calls io_uring_enter(SQ_WAKEUP) only when the GPU asks for it.
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <dirent.h>
#include <liburing.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

// config
static constexpr unsigned SQ_ENTRIES = 8;   // tiny on purpose: forces wraparound
static constexpr unsigned NSLOTS = 8;       // send buffers (<= CQ entries)
static constexpr unsigned PAYLOAD = 256;
static constexpr unsigned RX_WINDOW = 64;   // max datagrams in flight to receiver
static constexpr unsigned SQ_IDLE_MS = 20;  // SQPOLL sleeps after this much idle
static constexpr unsigned long long GPU_TIMEOUT_NS = 3'000'000'000ull;
static constexpr unsigned long long NOP_TAG = 1ull << 63;
static constexpr unsigned char POISON = 0xDD;

#define CK(x)                                                                    \
    do {                                                                         \
        cudaError_t e_ = (x);                                                    \
        if (e_ != cudaSuccess) {                                                 \
            printf("  \e[31m✘\e[0m %s: %s\n", #x, cudaGetErrorString(e_));      \
            exit(2);                                                             \
        }                                                                        \
    } while (0)
static const char *mark(bool ok) { return ok ? "\e[32m✔\e[0m" : "\e[31m✘\e[0m"; }

// shared host/gpu state
// GPU error codes (first failure wins).
enum : unsigned { E_OK = 0, E_SQ_FULL_TIMEOUT = 1, E_SLOT_TIMEOUT = 2, E_RX_TIMEOUT = 3 };

struct alignas(64) Ctrl {
    // GPU -> CPU
    unsigned wake_req;        // incremented by GPU when it saw IORING_SQ_NEED_WAKEUP
    unsigned published;       // number of SQEs published (total)
    unsigned gpu_error;
    unsigned max_sq_inflight; // max (tail - khead) observed right after publish
    unsigned long long sq_full_spins, slot_wait_spins, rx_wait_spins;
    // CPU -> GPU
    alignas(64) unsigned wake_served; // CPU echoes wake_req after io_uring_enter
    alignas(64) unsigned rx_count;    // datagrams received so far
    alignas(64) unsigned long long slot_done[NSLOTS]; // (seq+1) of last completed send in slot
};

// Device-side view of the SQ (all pointers are device pointers into the
// registered ring region).
struct DevSQ {
    unsigned *khead, *ktail, *kflags, *array; // array == nullptr with NO_SQARRAY
    io_uring_sqe *sqes;
    unsigned mask, entries;
};

struct Params {
    int op;                      // IORING_OP_NOP or IORING_OP_SEND
    int fd;
    unsigned count;
    unsigned long long seq_base; // first sequence number for SENDs
    unsigned long long gap_ns;   // GPU-side pause before each submission
    unsigned char *buf_dev;      // NSLOTS * PAYLOAD, device view
    unsigned long long buf_host; // same memory, host VA (what the kernel needs)
    unsigned long long defer_wake_ns; // T5: suppress wakeup requests this long
};

// gpu side
using sys_u32 = cuda::atomic_ref<unsigned, cuda::thread_scope_system>;
using sys_u64 = cuda::atomic_ref<unsigned long long, cuda::thread_scope_system>;

__device__ unsigned long long gtime()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Ask the CPU helper to wake the SQPOLL thread if it is asleep and no request
// is already pending. Caller must have fenced after the tail store.
__device__ void maybe_request_wakeup(const DevSQ &q, Ctrl *c, bool allowed = true)
{
    if (allowed && sys_u32(*q.kflags).load(cuda::memory_order_acquire) & IORING_SQ_NEED_WAKEUP) {
        unsigned req = sys_u32(c->wake_req).load(cuda::memory_order_relaxed);
        if (sys_u32(c->wake_served).load(cuda::memory_order_acquire) == req)
            sys_u32(c->wake_req).store(req + 1, cuda::memory_order_release);
    }
}

__device__ void fail(Ctrl *c, unsigned code)
{
    sys_u32 e(c->gpu_error);
    if (e.load(cuda::memory_order_relaxed) == E_OK)
        e.store(code, cuda::memory_order_release);
}

// Single-thread GPU producer: writes complete SQEs into the live ring.
__global__ void producer(DevSQ q, Ctrl *c, Params p)
{
    // GPU is the only writer of the SQ tail, so a plain read is its own value.
    unsigned tail = sys_u32(*q.ktail).load(cuda::memory_order_relaxed);
    unsigned long long start = gtime();

    for (unsigned i = 0; i < p.count; i++) {
        if (p.gap_ns) {
            unsigned long long until = gtime() + p.gap_ns;
            while (gtime() < until)
                __nanosleep(10000);
        }

        unsigned long long seq = p.seq_base + i;
        unsigned slot = (unsigned)(seq % NSLOTS);
        unsigned long long t0 = gtime();

        if (p.op == IORING_OP_SEND) {
            // Ownership: buffer slot is reusable only after the CQE of its
            // previous send was reaped by the CPU.
            if (seq >= NSLOTS)
                while (sys_u64(c->slot_done[slot]).load(cuda::memory_order_acquire) < seq - NSLOTS + 1) {
                    c->slot_wait_spins++;
                    if (gtime() - t0 > GPU_TIMEOUT_NS) { fail(c, E_SLOT_TIMEOUT); return; }
                }
            // Flow control towards the UDP receiver (avoid rcvbuf drops
            // making the correctness check ambiguous).
            while (sys_u32(c->rx_count).load(cuda::memory_order_acquire) + RX_WINDOW <= seq) {
                c->rx_wait_spins++;
                if (gtime() - t0 > GPU_TIMEOUT_NS) { fail(c, E_RX_TIMEOUT); return; }
            }
            // "Data-dependent" payload: seq + pattern derived from seq.
            unsigned char *b = p.buf_dev + slot * PAYLOAD;
            for (int k = 0; k < 8; k++) b[k] = (unsigned char)(seq >> (8 * k));
            for (unsigned k = 8; k < PAYLOAD; k++) b[k] = (unsigned char)(seq * 31 + k);
        }

        // SQ space: never overwrite an SQE the kernel has not consumed yet.
        while (tail - sys_u32(*q.khead).load(cuda::memory_order_acquire) >= q.entries) {
            c->sq_full_spins++;
            __threadfence_system();
            // a sleeping poller never frees space
            maybe_request_wakeup(q, c, gtime() - start >= p.defer_wake_ns);
            if (gtime() - t0 > GPU_TIMEOUT_NS) { fail(c, E_SQ_FULL_TIMEOUT); return; }
        }

        // Build the full 64-byte SQE in registers, then store it.
        union { io_uring_sqe s; unsigned long long w[8]; } u;
        for (int k = 0; k < 8; k++) u.w[k] = 0;
        u.s.opcode = (unsigned char)p.op;
        if (p.op == IORING_OP_SEND) {
            u.s.fd = p.fd;
            u.s.addr = p.buf_host + slot * PAYLOAD; // kernel dereferences host VA
            u.s.len = PAYLOAD;
            u.s.user_data = seq;
        } else {
            u.s.fd = -1;
            u.s.user_data = NOP_TAG | i;
        }
        unsigned idx = tail & q.mask;
        volatile unsigned long long *dst = (volatile unsigned long long *)&q.sqes[idx];
        for (int k = 0; k < 8; k++) dst[k] = u.w[k];
        if (q.array) ((volatile unsigned *)q.array)[idx] = idx;

        // Queue invariant: payload + SQE visible system-wide before the tail.
        __threadfence_system();
        sys_u32(*q.ktail).store(++tail, cuda::memory_order_release);
        // Full fence between tail store and flags load (pairs with the
        // kernel's smp_mb() before it re-checks the tail and goes to sleep).
        __threadfence_system();
        maybe_request_wakeup(q, c, gtime() - start >= p.defer_wake_ns);

        unsigned infl = tail - sys_u32(*q.khead).load(cuda::memory_order_relaxed);
        if (infl > c->max_sq_inflight) c->max_sq_inflight = infl;
        sys_u32(c->published).store(c->published + 1, cuda::memory_order_release);
    }
}

// cpu side
static unsigned ld_acq(const unsigned *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static void st_rel(unsigned *p, unsigned v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

struct CpuStats {
    std::atomic<unsigned long long> cqe_send{0}, cqe_nop{0}, cqe_err{0}, wakeups{0};
    std::atomic<unsigned long long> rx{0}, rx_missing{0}, rx_reorder{0}, rx_corrupt{0}, rx_poison{0};
    std::atomic<bool> stop{false};
};

// Reaps the CQ by hand (never touches the SQ) and services wakeup requests.
static void reaper(io_uring *ring, Ctrl *c, unsigned char *buf_host, CpuStats *st)
{
    io_uring_cq &cq = ring->cq;
    while (!st->stop.load(std::memory_order_relaxed)) {
        // Wakeup helper: the only syscall the CPU makes on the submit side.
        unsigned req = ld_acq(&c->wake_req);
        if (req != c->wake_served) {
            io_uring_enter(ring->ring_fd, 0, 0, IORING_ENTER_SQ_WAKEUP, nullptr);
            st->wakeups++;
            st_rel(&c->wake_served, req);
        }
        unsigned head = *cq.khead;
        unsigned tail = ld_acq(cq.ktail);
        if (head == tail) {
            __builtin_ia32_pause();
            continue;
        }
        for (; head != tail; head++) {
            io_uring_cqe *e = &cq.cqes[head & cq.ring_mask];
            if (e->user_data & NOP_TAG) {
                (e->res == 0 ? st->cqe_nop : st->cqe_err)++;
                continue;
            }
            unsigned long long seq = e->user_data;
            if (e->res != (int)PAYLOAD) {
                st->cqe_err++;
                fprintf(stderr, "  send seq=%llu res=%d (%s)\n", seq, e->res,
                        e->res < 0 ? strerror(-e->res) : "short");
            } else {
                st->cqe_send++;
            }
            // Buffer-lifetime check: poison the slot once the kernel says it
            // is done. If the kernel still read it later, the receiver would
            // see poison.
            memset(buf_host + (seq % NSLOTS) * PAYLOAD, POISON, PAYLOAD);
            __atomic_store_n(&c->slot_done[seq % NSLOTS], seq + 1, __ATOMIC_RELEASE);
        }
        __atomic_store_n(cq.khead, head, __ATOMIC_RELEASE);
    }
}

static void receiver(int rx, Ctrl *c, CpuStats *st)
{
    unsigned char b[2048];
    unsigned long long next = 0;
    while (!st->stop.load(std::memory_order_relaxed)) {
        ssize_t n = recv(rx, b, sizeof b, 0);
        if (n < 0)
            continue; // SO_RCVTIMEO tick
        unsigned long long seq = 0;
        for (int k = 0; k < 8; k++) seq |= (unsigned long long)b[k] << (8 * k);
        bool ok = n == (ssize_t)PAYLOAD, poison = n >= 16;
        for (unsigned k = 8; ok && k < PAYLOAD; k++) ok = b[k] == (unsigned char)(seq * 31 + k);
        for (unsigned k = 0; poison && k < 16; k++) poison = b[k] == POISON;
        if (poison) st->rx_poison++;
        else if (!ok) st->rx_corrupt++;
        if (seq == next) next++;
        else if (seq > next) { st->rx_missing += seq - next; next = seq + 1; }
        else st->rx_reorder++;
        st->rx++;
        st_rel(&c->rx_count, (unsigned)st->rx.load());
    }
}

static bool find_sqpoll_thread(char *out, size_t n)
{
    DIR *d = opendir("/proc/self/task");
    for (dirent *e; d && (e = readdir(d));) {
        char path[300], comm[32] = {0};
        snprintf(path, sizeof path, "/proc/self/task/%s/comm", e->d_name);
        if (FILE *f = fopen(path, "r")) {
            if (fgets(comm, sizeof comm, f) && !strncmp(comm, "iou-sqp", 7)) {
                comm[strcspn(comm, "\n")] = 0;
                snprintf(out, n, "%s (tid %s)", comm, e->d_name);
                fclose(f);
                closedir(d);
                return true;
            }
            fclose(f);
        }
    }
    if (d) closedir(d);
    return false;
}

// Wait (bounded) until a predicate holds; returns whether it did.
template <class F> static bool wait_for(F f, int ms = 3000)
{
    auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (!f())
        if (std::chrono::steady_clock::now() > end) return false;
        else std::this_thread::yield();
    return true;
}

int main(int argc, char **argv)
{
    unsigned stress_n = argc > 1 ? (unsigned)atoi(argv[1]) : 20000;

    // ring on caller-allocated memory
    size_t ring_len = 1 << 16;
    void *mem = mmap(nullptr, ring_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    io_uring ring;
    io_uring_params prm = {};
    prm.flags = IORING_SETUP_SQPOLL | IORING_SETUP_NO_MMAP;
    prm.sq_thread_idle = SQ_IDLE_MS;
    int r = io_uring_queue_init_mem(SQ_ENTRIES, &ring, &prm, mem, ring_len);
    printf("== Setup ==\n");
    printf("  %s io_uring_setup(SQPOLL|NO_MMAP) on %p: %s (ring flags 0x%x, %s)\n", mark(r >= 0), mem,
           r < 0 ? strerror(-r) : "OK", ring.flags, ring.sq.array ? "SQ array" : "NO_SQARRAY");
    if (r < 0) return 1;
    printf("    SQ entries %u, CQ entries %u, sq_thread_idle %u ms\n", ring.sq.ring_entries,
           ring.cq.ring_entries, SQ_IDLE_MS);
    char thr[300];
    bool have_thr = find_sqpoll_thread(thr, sizeof thr);
    printf("  %s SQPOLL thread: %s\n", mark(have_thr), have_thr ? thr : "not found");

    // make the live ring visible to the gpu
    cudaDeviceProp dp;
    CK(cudaGetDeviceProperties(&dp, 0));
    printf("  GPU: %s (sm_%d%d)\n", dp.name, dp.major, dp.minor);
    cudaError_t reg = cudaHostRegister(mem, ring_len, cudaHostRegisterMapped);
    printf("  %s cudaHostRegister(live ring region): %s\n", mark(reg == cudaSuccess), cudaGetErrorString(reg));
    if (reg != cudaSuccess) return 1;
    char *dmem;
    CK(cudaHostGetDevicePointer((void **)&dmem, mem, 0));
    auto in_region = [&](void *p) { return (char *)p >= (char *)mem && (char *)p < (char *)mem + ring_len; };
    auto dv = [&](void *p) { return p ? (void *)(dmem + ((char *)p - (char *)mem)) : nullptr; };
    bool all_in = in_region(ring.sq.khead) && in_region(ring.sq.ktail) && in_region(ring.sq.kflags) &&
                  in_region(ring.sq.sqes) && (!ring.sq.array || in_region(ring.sq.array));
    printf("  %s SQ head/tail/flags/sqes all inside registered region (device base %p)\n", mark(all_in), dmem);
    if (!all_in) return 1;
    DevSQ q = {(unsigned *)dv(ring.sq.khead), (unsigned *)dv(ring.sq.ktail), (unsigned *)dv(ring.sq.kflags),
               (unsigned *)dv(ring.sq.array), (io_uring_sqe *)dv(ring.sq.sqes), ring.sq.ring_mask,
               ring.sq.ring_entries};

    // control block + send buffers (pinned, mapped)
    Ctrl *c;
    unsigned char *buf;
    CK(cudaHostAlloc((void **)&c, sizeof(Ctrl), cudaHostAllocMapped));
    CK(cudaHostAlloc((void **)&buf, NSLOTS * PAYLOAD, cudaHostAllocMapped));
    memset(c, 0, sizeof *c);
    memset(buf, POISON, NSLOTS * PAYLOAD);
    Ctrl *dc;
    unsigned char *dbuf;
    CK(cudaHostGetDevicePointer((void **)&dc, c, 0));
    CK(cudaHostGetDevicePointer((void **)&dbuf, buf, 0));

    // sockets: connected udp over loopback
    int rx = socket(AF_INET, SOCK_DGRAM, 0), tx = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in a = {};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t alen = sizeof a;
    bind(rx, (sockaddr *)&a, sizeof a);
    getsockname(rx, (sockaddr *)&a, &alen);
    connect(tx, (sockaddr *)&a, sizeof a);
    timeval tv = {0, 100000};
    setsockopt(rx, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);

    CpuStats st;
    std::thread t_reap(reaper, &ring, c, buf, &st), t_rx(receiver, rx, c, &st);

    unsigned long long seq = 0;
    auto launch = [&](int op, unsigned count, unsigned long long gap_ns, unsigned long long defer_ns = 0) {
        Params p = {op, tx, count, seq, gap_ns, dbuf, (unsigned long long)buf, defer_ns};
        producer<<<1, 1>>>(q, dc, p);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        if (op == IORING_OP_SEND) seq += count;
    };
    auto gpu_err = [&] { return __atomic_load_n(&c->gpu_error, __ATOMIC_ACQUIRE); };
    auto sends_settled = [&] { return st.cqe_send + st.cqe_err >= seq && st.rx >= seq; };
    bool all_ok = true;
    auto report = [&](const char *name, bool ok) {
        all_ok &= ok;
        printf("  %s %s\n", mark(ok), name);
    };

    // t1: gpu-authored nop
    printf("\n== T1: GPU-authored NOP ==\n");
    launch(IORING_OP_NOP, 1, 0);
    bool t1 = wait_for([&] { return st.cqe_nop + st.cqe_err >= 1; }) && st.cqe_nop == 1 && !gpu_err();
    report("NOP written by GPU, consumed by SQPOLL, CQE res=0", t1);
    printf("    SQ tail now %u (published by GPU), wakeup requests so far %u\n", ld_acq(ring.sq.ktail),
           c->wake_req);

    // t2: one gpu-authored udp send
    printf("\n== T2: one GPU-authored UDP send ==\n");
    launch(IORING_OP_SEND, 1, 0);
    bool t2 = wait_for(sends_settled) && st.cqe_send == 1 && st.rx == 1 && !st.rx_corrupt && !st.rx_poison &&
              !gpu_err();
    report("SEND 256 B -> 127.0.0.1, CQE res=256, receiver payload intact", t2);
    printf("    receiver port %d, cqe_send=%llu rx=%llu\n", ntohs(a.sin_port), st.cqe_send.load(), st.rx.load());

    // t3: stress through an 8-entry ring
    printf("\n== T3: %u GPU-authored sends through a %u-entry SQ, %u buffer slots ==\n", stress_n,
           ring.sq.ring_entries, NSLOTS);
    unsigned long long base_send = st.cqe_send, base_rx = st.rx;
    auto t0 = std::chrono::steady_clock::now();
    launch(IORING_OP_SEND, stress_n, 0);
    bool settled = wait_for(sends_settled, 10000);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool t3 = settled && st.cqe_send - base_send == stress_n && st.rx - base_rx == stress_n && !st.cqe_err &&
              !st.rx_missing && !st.rx_reorder && !st.rx_corrupt && !st.rx_poison && !gpu_err();
    report("all sends completed and received in order, no corruption/poison", t3);
    printf("    %llu CQEs, %llu datagrams, missing %llu, reordered %llu, corrupt %llu, poison %llu, cqe errors %llu\n",
           st.cqe_send - base_send, st.rx - base_rx, st.rx_missing.load(), st.rx_reorder.load(),
           st.rx_corrupt.load(), st.rx_poison.load(), st.cqe_err.load());
    printf("    SQ wraparounds %u, max SQ in flight %u/%u, SQ-full spins %llu, slot-wait spins %llu, rx-window spins %llu\n",
           stress_n / ring.sq.ring_entries, c->max_sq_inflight, ring.sq.ring_entries, c->sq_full_spins,
           c->slot_wait_spins, c->rx_wait_spins);
    printf("    %.0f sends/s end-to-end (one GPU thread, flow-controlled), wakeups so far %llu\n",
           stress_n / secs, st.wakeups.load());

    // t4: idle behaviour of sqpoll
    printf("\n== T4: idle gaps vs sq_thread_idle = %u ms ==\n", SQ_IDLE_MS);
    for (auto [gap_ms, n] : {std::pair{60u, 10u}, std::pair{2u, 10u}}) {
        unsigned long long w0 = st.wakeups, s0 = st.cqe_send;
        launch(IORING_OP_SEND, n, gap_ms * 1000000ull);
        bool ok = wait_for(sends_settled) && st.cqe_send - s0 == n && !gpu_err() && !st.rx_missing;
        unsigned long long w = st.wakeups - w0;
        report(gap_ms > SQ_IDLE_MS ? "gap > idle: every send delivered via GPU wakeup request"
                                   : "gap < idle: sends delivered, poller stays awake",
               ok);
        printf("    %u sends, %u ms gaps -> %llu CPU wakeup syscalls\n", n, gap_ms, w);
    }

    // t5: force sq-full backpressure. let the poller fall asleep, then
    // burst NOPs while holding back the wakeup request for 5 ms: the GPU must
    // fill the SQ and spin on khead instead of overwriting unconsumed SQEs.
    printf("\n== T5: SQ-full backpressure (burst into a sleeping poller) ==\n");
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(3 * SQ_IDLE_MS));
        unsigned n = 64;
        unsigned long long full0 = c->sq_full_spins, nop0 = st.cqe_nop, w0 = st.wakeups;
        c->max_sq_inflight = 0;
        launch(IORING_OP_NOP, n, 0, 5'000'000ull);
        bool ok = wait_for([&] { return st.cqe_nop - nop0 >= n; }) && st.cqe_nop - nop0 == n && !st.cqe_err &&
                  !gpu_err() && c->sq_full_spins > full0 && c->max_sq_inflight == ring.sq.ring_entries;
        report("SQ filled, GPU waited on khead, all NOPs completed exactly once", ok);
        printf("    %u NOPs, max SQ in flight %u/%u, SQ-full spins %llu, wakeups %llu\n", n, c->max_sq_inflight,
               ring.sq.ring_entries, c->sq_full_spins - full0, st.wakeups - w0);
    }

    st.stop = true;
    t_reap.join();
    t_rx.join();
    if (gpu_err()) printf("  \e[31m✘\e[0m GPU error code %u\n", gpu_err());

    printf("\n== Summary ==\n  %s GPU-authored io_uring submission on %s: %s\n", mark(all_ok), dp.name,
           all_ok ? "WORKS (T1-T5 pass)" : "FAILED (see above)");
    printf("    CPU submit-side syscalls: %llu (SQ_WAKEUP only); CPU SQ tail writes: 0\n", st.wakeups.load());

    CK(cudaHostUnregister(mem));
    io_uring_queue_exit(&ring);
    munmap(mem, ring_len);
    return all_ok ? 0 : 1;
}
