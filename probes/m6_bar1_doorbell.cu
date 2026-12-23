// M6 probe: CPU->GPU doorbell in VRAM via resizable BAR (no kernel module).
//
// Today the persistent kernel polls a doorbell in pinned *host* memory: every
// poll is a PCIe read round trip. With resizable BAR, Vulkan exposes VRAM as
// DEVICE_LOCAL|HOST_VISIBLE memory: the CPU writes it through BAR1 (a posted,
// write-combined PCIe write) and the GPU polls its *own* memory. The memory is
// exported from Vulkan as an opaque fd and imported into CUDA.
//
// Ping-pong: CPU writes ping=i (host or BAR1), GPU waits for it and writes
// pong=i to pinned host memory, CPU spins on pong. CPU-clock RTT.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <pthread.h>
#include <vector>
#include <vulkan/vulkan.h>

#define CK(x)                                                                         \
    do {                                                                              \
        cudaError_t e_ = (x);                                                         \
        if (e_) { printf("CUDA %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); }    \
    } while (0)
#define VK(x)                                                       \
    do {                                                            \
        VkResult r_ = (x);                                          \
        if (r_ != VK_SUCCESS) { printf("Vulkan %s: %d\n", #x, r_); exit(1); } \
    } while (0)

using u32 = unsigned;
using sys32 = cuda::atomic_ref<u32, cuda::thread_scope_system>;

// Allocate `size` bytes of VRAM that the CPU can map (BAR1) and CUDA can use.
struct Bar1 {
    VkInstance inst;
    VkDevice dev;
    VkDeviceMemory mem;
    void *host;
    void *devptr;
    cudaExternalMemory_t ext;
};

static Bar1 bar1_alloc(size_t size)
{
    Bar1 b{};
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VK(vkCreateInstance(&ici, nullptr, &b.inst));

    // Pick the Vulkan device with the same UUID as CUDA device 0.
    cudaDeviceProp cp;
    CK(cudaGetDeviceProperties(&cp, 0));
    u32 n = 0;
    vkEnumeratePhysicalDevices(b.inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(b.inst, &n, pds.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto d : pds) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &id;
        vkGetPhysicalDeviceProperties2(d, &p2);
        if (!memcmp(id.deviceUUID, cp.uuid.bytes, VK_UUID_SIZE)) pd = d;
    }
    if (!pd) { printf("no Vulkan device matches CUDA device 0\n"); exit(1); }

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
    VK(vkCreateDevice(pd, &dci, nullptr, &b.dev));

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    int type = -1;
    for (u32 i = 0; i < mp.memoryTypeCount; i++)
        if ((mp.memoryTypes[i].propertyFlags & want) == want) { type = (int)i; break; }
    if (type < 0) { printf("no DEVICE_LOCAL|HOST_VISIBLE memory type (resizable BAR off?)\n"); exit(1); }

    VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = &exp;
    mai.allocationSize = size;
    mai.memoryTypeIndex = (u32)type;
    VK(vkAllocateMemory(b.dev, &mai, nullptr, &b.mem));
    VK(vkMapMemory(b.dev, b.mem, 0, size, 0, &b.host));

    auto getfd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(b.dev, "vkGetMemoryFdKHR");
    VkMemoryGetFdInfoKHR gfi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    gfi.memory = b.mem;
    gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    VK(getfd(b.dev, &gfi, &fd));

    cudaExternalMemoryHandleDesc hd{};
    hd.type = cudaExternalMemoryHandleTypeOpaqueFd;
    hd.handle.fd = fd; // CUDA owns the fd after a successful import
    hd.size = size;
    CK(cudaImportExternalMemory(&b.ext, &hd));
    cudaExternalMemoryBufferDesc bd{};
    bd.offset = 0;
    bd.size = size;
    CK(cudaExternalMemoryGetMappedBuffer(&b.devptr, b.ext, &bd));
    printf("  Vulkan memoryType %d (DEVICE_LOCAL|HOST_VISIBLE): CPU %p (BAR1) <-> CUDA %p\n", type, b.host, b.devptr);
    return b;
}

// GPU side: wait for ping >= i, then write pong = i (relaxed or release).
__global__ void pong_kernel(volatile u32 *ping, u32 *pong, u32 n, int release)
{
    for (u32 i = 1; i <= n; i++) {
        while (*ping < i) {} // volatile: re-read every iteration (L1 bypass)
        if (release)
            sys32(*pong).store(i, cuda::memory_order_release);
        else
            sys32(*pong).store(i, cuda::memory_order_relaxed);
    }
}

static void pin(int cpu)
{
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

struct Res { unsigned long long p50, p90, p99; };

static Res run(volatile u32 *ping_cpu, volatile u32 *ping_gpu, u32 *pong_host, u32 *pong_dev, bool bar1, int release, u32 n)
{
    *ping_cpu = 0;
    if (bar1) _mm_sfence();
    *(volatile u32 *)pong_host = 0;
    pong_kernel<<<1, 1>>>(ping_gpu, pong_dev, n, release);
    CK(cudaGetLastError());
    std::vector<unsigned long long> lat;
    lat.reserve(n);
    for (u32 i = 1; i <= n; i++) {
        auto t0 = std::chrono::steady_clock::now();
        *ping_cpu = i;
        if (bar1) _mm_sfence(); // flush the write-combining buffer now
        while (__atomic_load_n(pong_host, __ATOMIC_ACQUIRE) < i) {}
        auto t1 = std::chrono::steady_clock::now();
        lat.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        auto until = t1 + std::chrono::microseconds(8);
        while (std::chrono::steady_clock::now() < until) {}
    }
    CK(cudaDeviceSynchronize());
    std::sort(lat.begin() + n / 10, lat.end());
    auto pct = [&](double p) { size_t m = n - n / 10; return lat[n / 10 + (size_t)(p * (m - 1))]; };
    return {pct(0.5), pct(0.9), pct(0.99)};
}

int main(int argc, char **argv)
{
    u32 n = argc > 1 ? atoi(argv[1]) : 50000;
    pin(2);
    Bar1 b = bar1_alloc(1 << 16);
    u32 *host, *hostdev;
    CK(cudaHostAlloc((void **)&host, 4096, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void **)&hostdev, host, 0));
    u32 *ping_h = host, *ping_hd = hostdev;             // doorbell in pinned host memory
    u32 *pong_h = host + 16, *pong_d = hostdev + 16;    // pong always in pinned host memory
    volatile u32 *ping_b = (volatile u32 *)b.host;      // doorbell in VRAM, CPU view (BAR1)
    volatile u32 *ping_bd = (volatile u32 *)b.devptr;   // same, GPU view

    printf("CPU-observed doorbell->GPU->pong RTT, %u iterations (pinned core 2)\n", n);
    printf("%-58s %8s %8s %8s\n", "variant", "p50 ns", "p90 ns", "p99 ns");
    for (int rep = 0; rep < 2; rep++) {
        Res a = run(ping_h, ping_hd, pong_h, pong_d, false, 0, n);
        printf("%-58s %8llu %8llu %8llu\n", "A host doorbell (GPU polls over PCIe), relaxed pong", a.p50, a.p90, a.p99);
        Res bb = run(ping_b, ping_bd, pong_h, pong_d, true, 0, n);
        printf("%-58s %8llu %8llu %8llu\n", "B VRAM doorbell via BAR1 (GPU polls local), relaxed pong", bb.p50, bb.p90, bb.p99);
        Res c = run(ping_h, ping_hd, pong_h, pong_d, false, 1, n);
        printf("%-58s %8llu %8llu %8llu\n", "A' host doorbell, release pong", c.p50, c.p90, c.p99);
        Res d = run(ping_b, ping_bd, pong_h, pong_d, true, 1, n);
        printf("%-58s %8llu %8llu %8llu\n", "B' VRAM doorbell via BAR1, release pong", d.p50, d.p90, d.p99);
    }
    return 0;
}
