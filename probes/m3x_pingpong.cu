// M3.5 bottleneck microbenchmark: what does each GPU-side step on the
// gpu-direct critical path cost, as seen by a polling CPU thread (the role
// SQPOLL plays)?
//
// CPU main thread: t0; ping = i; spin until it observes "published" == i; t1.
// GPU (1 thread): poll ping; run variant V; publish.
// Relay variants add a CPU relay thread between GPU flag and the observed word,
// emulating cpu-uring's path (GPU flag -> CPU relay -> SQE + tail in CPU cache).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

#define CK(x)                                                                  \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); }  \
    } while (0)

using u32 = unsigned;
using u64 = unsigned long long;
using sys32 = cuda::atomic_ref<u32, cuda::thread_scope_system>;

struct alignas(64) Line { u32 v; char pad[60]; };
struct Shared {
    Line ping;     // CPU -> GPU
    Line stop;     // CPU -> GPU
    Line pong;     // GPU -> observer (the "SQ tail")
    Line ready;    // GPU -> relay (relay variants)
    alignas(64) u64 sqe[8];  // the 64-byte SQE
    alignas(64) u64 sqe2[8]; // pre-staged variant target
};

enum Variant {
    V_RELAXED,       // pong: relaxed store only (lower bound, unordered)
    V_RELEASE,       // pong: release store only
    V_CUR,           // 8x8B SQE + __threadfence_system + release (current gpu-direct)
    V_SQE_REL,       // 8x8B SQE + release (drop redundant explicit fence)
    V_SQE16_REL,     // 4x16B vector SQE + release
    V_LEN_REL,       // pre-staged SQE: only 4B len store + release
    V_PRESTAGED_REL, // pre-staged SQE, nothing written on the critical path: release
    V_FENCE_RELAXED, // fence (nothing outstanding) + relaxed
    V_RELAY,         // GPU release ready -> CPU relay writes SQE + tail (cpu-uring path)
    V_POLL2_CUR,     // V_CUR but GPU poll loop also reads a stop flag (current kernel)
    V_PRESTAGED_RELAXED, // SQE pre-staged + fenced last iteration; relaxed tail store
    V_RELAY_RELAXED,     // GPU relaxed ready -> CPU relay (optimized cpu-uring path)
    // As SQPOLL does: after seeing the tail, the observer reads the SQE line.
    V_PRESTAGED_RD,      // pre-staged GPU-written SQE (line cold in CPU caches)
    V_PRESTAGED_WARM_RD, // same, CPU read the staged line before the ping (warm)
    V_RELAY_RD,          // relay: SQE written by the CPU relay (cache-to-cache)
    V_COUNT
};
static const char *names[] = {
    "relaxed pong (unordered lower bound)",
    "release pong",
    "8x8B SQE + threadfence + release   [current gpu-direct]",
    "8x8B SQE + release (1 barrier)",
    "4x16B SQE + release",
    "pre-staged SQE: 4B len + release",
    "pre-staged SQE: release only",
    "threadfence (idle) + relaxed",
    "GPU ready -> CPU relay -> SQE+tail [cpu-uring path]",
    "current + 2-load doorbell poll    [current kernel]",
    "pre-staged+fenced SQE, relaxed tail [optimized direct]",
    "GPU relaxed ready -> CPU relay     [optimized relay]",
    "  + observer reads SQE: pre-staged (GPU-written, cold)",
    "  + observer reads SQE: pre-staged, CPU-warmed",
    "  + observer reads SQE: relay (CPU-written)",
};

__device__ inline u32 ld_acq(u32 *p) { return sys32(*p).load(cuda::memory_order_acquire); }

__global__ void gpu(Shared *s, int variant, u32 n)
{
    volatile u64 *sqe = s->sqe;
    for (u32 i = 1; i <= n; i++) {
        if (variant == V_POLL2_CUR) {
            while (ld_acq(&s->ping.v) < i)
                if (ld_acq(&s->stop.v)) return;
        } else {
            while (ld_acq(&s->ping.v) < i) {}
        }
        switch (variant) {
        case V_RELAXED: sys32(s->pong.v).store(i, cuda::memory_order_relaxed); break;
        case V_RELEASE: sys32(s->pong.v).store(i, cuda::memory_order_release); break;
        case V_CUR:
        case V_POLL2_CUR:
            for (int k = 0; k < 8; k++) sqe[k] = i + k;
            __threadfence_system();
            sys32(s->pong.v).store(i, cuda::memory_order_release);
            break;
        case V_SQE_REL:
            for (int k = 0; k < 8; k++) sqe[k] = i + k;
            sys32(s->pong.v).store(i, cuda::memory_order_release);
            break;
        case V_SQE16_REL: {
            ulonglong2 *d = (ulonglong2 *)s->sqe;
            for (int k = 0; k < 4; k++) {
                ulonglong2 v = make_ulonglong2(i + 2 * k, i + 2 * k + 1);
                asm volatile("st.volatile.global.v2.u64 [%0], {%1,%2};" ::"l"(d + k), "l"(v.x), "l"(v.y) : "memory");
            }
            sys32(s->pong.v).store(i, cuda::memory_order_release);
            break;
        }
        case V_LEN_REL:
            ((volatile u32 *)s->sqe2)[6] = i; // len field
            sys32(s->pong.v).store(i, cuda::memory_order_release);
            break;
        case V_PRESTAGED_REL: sys32(s->pong.v).store(i, cuda::memory_order_release); break;
        case V_FENCE_RELAXED:
            __threadfence_system();
            sys32(s->pong.v).store(i, cuda::memory_order_relaxed);
            break;
        case V_RELAY: sys32(s->ready.v).store(i, cuda::memory_order_release); break;
        case V_RELAY_RELAXED: sys32(s->ready.v).store(i, cuda::memory_order_relaxed); break;
        case V_PRESTAGED_RELAXED:
        case V_PRESTAGED_RD:
        case V_PRESTAGED_WARM_RD: sys32(s->pong.v).store(i, cuda::memory_order_relaxed); break;
        case V_RELAY_RD: sys32(s->ready.v).store(i, cuda::memory_order_relaxed); break;
        }
        // Off the critical path in V_PRESTAGED/V_LEN: pre-stage the next SQE
        // (and fence it) after publishing, as a real implementation would.
        if (variant == V_PRESTAGED_REL || variant == V_LEN_REL || variant == V_PRESTAGED_RELAXED ||
            variant == V_PRESTAGED_RD || variant == V_PRESTAGED_WARM_RD) {
            volatile u64 *q = s->sqe2;
            for (int k = 0; k < 8; k++) if (k != 3) q[k] = i + k;
            __threadfence_system();
        }
    }
}

static void pin(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

int main(int argc, char **argv)
{
    u32 n = argc > 1 ? atoi(argv[1]) : 50000;
    Shared *h, *d;
    CK(cudaHostAlloc((void **)&h, sizeof(Shared), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void **)&d, h, 0));
    pin(2);
    printf("CPU-observed latency from ping to publish, %u iterations each (pinned cores 2/3)\n", n);
    printf("%-58s %8s %8s %8s\n", "variant", "p50 ns", "p90 ns", "p99 ns");

    for (int v = 0; v < V_COUNT; v++) {
        memset(h, 0, sizeof *h);
        std::atomic<u32> relay_tail{0};
        std::atomic<bool> relay_stop{false};
        u64 relay_sqe[8];
        std::thread relay;
        if (v == V_RELAY || v == V_RELAY_RELAXED || v == V_RELAY_RD)
            relay = std::thread([&] {
                pin(3);
                u32 next = 1;
                while (!relay_stop.load(std::memory_order_relaxed)) {
                    u32 r = __atomic_load_n(&h->ready.v, __ATOMIC_ACQUIRE);
                    if (r < next) continue;
                    for (int k = 0; k < 8; k++) relay_sqe[k] = r + k; // SQE in CPU memory
                    relay_tail.store(r, std::memory_order_release);   // tail
                    next = r + 1;
                }
            });
        gpu<<<1, 1>>>(d, v, n);
        CK(cudaGetLastError());
        std::vector<u64> lat;
        lat.reserve(n);
        for (u32 i = 1; i <= n; i++) {
            volatile u64 *staged = h->sqe2;
            if (v == V_PRESTAGED_WARM_RD) (void)staged[0]; // warm the staged SQE line (read only)
            auto t0 = std::chrono::steady_clock::now();
            __atomic_store_n(&h->ping.v, i, __ATOMIC_RELEASE);
            if (v == V_RELAY || v == V_RELAY_RELAXED || v == V_RELAY_RD)
                while (relay_tail.load(std::memory_order_acquire) < i) {}
            else
                while (__atomic_load_n(&h->pong.v, __ATOMIC_ACQUIRE) < i) {}
            u64 sink = 0;
            if (v == V_PRESTAGED_RD || v == V_PRESTAGED_WARM_RD)
                for (int k = 0; k < 8; k++) sink += staged[k];
            else if (v == V_RELAY_RD)
                for (int k = 0; k < 8; k++) sink += ((volatile u64 *)relay_sqe)[k];
            asm volatile("" ::"r"(sink));
            auto t1 = std::chrono::steady_clock::now();
            lat.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            // Spread requests like the RR loop does (~10 us apart) so GPU-side
            // tail work of request i cannot overlap request i+1.
            auto until = t1 + std::chrono::microseconds(8);
            while (std::chrono::steady_clock::now() < until) {}
        }
        __atomic_store_n(&h->stop.v, 1, __ATOMIC_RELEASE);
        CK(cudaDeviceSynchronize());
        relay_stop = true;
        if (relay.joinable()) relay.join();
        std::sort(lat.begin() + n / 10, lat.end()); // drop first 10% as warmup
        auto pct = [&](double p) { size_t m = n - n / 10; return lat[n / 10 + (size_t)(p * (m - 1))]; };
        (void)relay_sqe;
        printf("%-58s %8llu %8llu %8llu\n", names[v], pct(0.5), pct(0.9), pct(0.99));
    }
    return 0;
}
