// M6 probe: what bounds the GPU-generated stream at ~0.7 us/message?
// Times (on the GPU, %globaltimer) N iterations of the stream kernel's
// per-message body, adding one ingredient at a time.
#include <cstdio>
#include <cuda/atomic>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

__device__ inline unsigned long long now() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ inline unsigned long long mix(unsigned long long z)
{
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

enum { NO_STORE, WEAK, STRONG, WEAK_SYNCWARP, WEAK_SYNC_SHFL, WEAK_ONE_SLOT, DEVMEM_WEAK, WEAK_BATCH_FENCE, NV };
static const char *nm[] = {"compute only (no store)", "weak 8B stores to pinned host (sysmem)", "strong (volatile) stores to sysmem",
                           "weak sysmem + __syncwarp", "weak sysmem + __syncwarp + __shfl_sync", "weak sysmem, same slot every time",
                           "weak stores to device memory", "weak sysmem + fence.sys every 32 msgs"};

__global__ void loop(unsigned long long *dst, unsigned nslots, unsigned n, int v, unsigned long long *out)
{
    const unsigned lane = threadIdx.x;
    unsigned long long sink = 0;
    unsigned long long t0 = now();
    for (unsigned m = 0; m < n; m++) {
        unsigned slot = (v == WEAK_ONE_SLOT) ? 0 : m % nslots;
        unsigned long long *d = dst + (unsigned long long)slot * 32; // 256 B per message
        unsigned long long w = lane == 0 ? m : mix(m * 0x9E3779B97F4A7C15ull + lane);
        switch (v) {
        case NO_STORE: sink += w; break;
        case STRONG: ((volatile unsigned long long *)d)[lane] = w; break;
        default: d[lane] = w; break;
        }
        if (v == WEAK_SYNCWARP || v == WEAK_SYNC_SHFL || v == WEAK_BATCH_FENCE) __syncwarp();
        if (v == WEAK_SYNC_SHFL) sink += __shfl_sync(0xffffffffu, (unsigned)w, 0);
        if (v == WEAK_BATCH_FENCE && (m & 31) == 31) __threadfence_system();
    }
    unsigned long long t1 = now();
    if (lane == 0) { out[0] = t1 - t0; out[1] = sink; }
}

int main()
{
    const unsigned n = 2000000, nslots = 1024;
    unsigned long long *host, *hostd, *dev, *out;
    CK(cudaHostAlloc((void **)&host, nslots * 256, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void **)&hostd, host, 0));
    CK(cudaMalloc((void **)&dev, nslots * 256));
    CK(cudaHostAlloc((void **)&out, 64, cudaHostAllocMapped));
    printf("one warp, %u messages of 256 B, ring of %u slots\n%-46s %10s\n", n, nslots, "variant", "ns/msg");
    for (int v = 0; v < NV; v++) {
        loop<<<1, 32>>>(v == DEVMEM_WEAK ? dev : hostd, nslots, n, v, out);
        CK(cudaDeviceSynchronize());
        printf("%-46s %10.1f\n", nm[v], (double)out[0] / n);
    }
    return 0;
}
