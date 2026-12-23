// Shared host/GPU ABI. Mirrored by gtq-cuda/src/abi.rs; sizes and offsets are
// checked by `cargo test -p gtq-cuda` (gtq_abi_layout()).
#pragma once
#include <stddef.h>
#include <stdint.h>

#define GTQ_NSLOTS_MAX 64
#define GTQ_OP_NOP 0u   /* IORING_OP_NOP  */
#define GTQ_OP_SEND 26u /* IORING_OP_SEND */
#define GTQ_OP_SENDMSG 9u /* IORING_OP_SENDMSG */
#define GTQ_SQ_NEED_WAKEUP 1u
#define GTQ_NOP_TAG (1ull << 63)

/* Fault injection for negative controls (probe only; production passes 0). */
#define GTQ_FAULT_NO_TAIL 1u      /* write SQEs but never publish the tail          */
#define GTQ_FAULT_NO_FENCE 2u     /* drop system fences, relaxed (unordered) tail    */
#define GTQ_FAULT_NO_SLOT_GATE 4u /* reuse send buffers without waiting for the CQE  */

/* RR submission modes (paper baselines 1-3). */
#define GTQ_MODE_CPU_SEND 0u   /* GPU ready flag -> CPU relay send()                */
#define GTQ_MODE_CPU_URING 1u  /* GPU ready flag -> CPU relay writes SQE (SQPOLL)   */
#define GTQ_MODE_GPU_DIRECT 2u /* GPU writes the SQE itself (SQPOLL)                */
#define GTQ_MODE_LAUNCH_COPY 3u /* conventional (M5): per message, kernel launch +
                                   D2H memcpy + send(); no persistent kernel       */

/* RR kernel options (M3.5 ablation; see gtq_sq.cuh for the cost model). */
#define GTQ_RR_OPT_PRESTAGE 1u      /* gpu-direct: pre-stage + fence next SQE; relaxed tail trigger */
#define GTQ_RR_OPT_RELAXED_READY 2u /* relay modes: relaxed ready flag (GPU orders no data for it) */
#define GTQ_RR_OPT_LEGACY_FENCE 4u  /* gpu-direct: M3's redundant fence before the release tail     */
#define GTQ_RR_OPT_POLL2 8u         /* M3's doorbell poll: also read `stop` every iteration          */
#define GTQ_RR_OPT_CPU_WAKECHECK 16u /* gpu-direct: CPU driver (spinning anyway) handles NEED_WAKEUP;
                                       GPU skips its post-publish fence + kflags PCIe read      */
#define GTQ_RR_OPT_STAGGER 32u      /* all modes: 4 staggered doorbell loads in flight          */
#define GTQ_RR_OPT_SENDMSG 64u      /* gpu-direct: SENDMSG via per-slot msghdr; the CPU writes the
                                       iovec length with the packet, so pre-staging never misses */
#define GTQ_DOORBELL_STOP (~0ull)   /* doorbell value that stops the persistent kernel             */

/* GPU-generated payloads (M5): the GPU computes the message and writes it as
 * the UDP payload; one system-scope release orders it before the publish. */
#define GTQ_RR_OPT_GEN 128u           /* generate the payload instead of checksum-verifying it */
#define GTQ_RR_OPT_GEN_V16 256u       /* 16-byte vector payload stores (default: 8-byte)       */
#define GTQ_RR_OPT_GEN_LANEFENCE 512u /* every lane fences, then a relaxed publish             */
#define GTQ_RR_OPT_GEN_RELAXED 1024u  /* negative control N4: relaxed publish, no barrier      */
#define GTQ_RR_OPT_GEN_CGATE 2048u   /* stream: slot gate on one cached in-order `completed` count
                                         instead of reading slot_done[slot] every message      */
#define GTQ_RR_OPT_GEN_GSO 4096u    /* stream: payloads laid out contiguously (stride = payload);
                                         one SEND per batch, segmented by UDP GSO (UDP_SEGMENT);
                                         user_data = first_seq | count << 48                  */
#define GTQ_GSO_COUNT_SHIFT 48

/* M6 critical-path options (research-driven):
 * PACKED: the CPU publishes {doorbell, len, sum32} as one 16-byte descriptor,
 *   so a single poll load returns everything (M5 read the descriptor with
 *   separate PCIe loads after detecting the doorbell: a second round trip).
 * MIRROR: CPU-prepared packets are also written into GPU memory (through
 *   BAR1), so the data-dependent checksum reads locally instead of over PCIe. */
#define GTQ_RR_OPT_PACKED 8192u
#define GTQ_RR_OPT_MIRROR 16384u
#define GTQ_RR_OPT_FIXED_FILE 32768u /* SQEs use registered file index 0 + IOSQE_FIXED_FILE */
#define GTQ_IOSQE_FIXED_FILE 1u
#define GTQ_RR_OPT_GEN_WEAK 65536u /* gen: weak (plain) payload stores, coalescable; the release
                                       publish still orders them (PTX release is cumulative)    */
#define GTQ_GEN_K 0x9E3779B97F4A7C15ull /* word[k] = splitmix64(seq * GTQ_GEN_K + k), k >= 1  */

/* GPU error codes (first failure wins). */
enum { GTQ_E_OK = 0, GTQ_E_SQ_FULL_TIMEOUT = 1, GTQ_E_SLOT_TIMEOUT = 2, GTQ_E_RX_TIMEOUT = 3 };

/* struct io_uring_sqe, flattened (64 bytes). */
typedef struct {
    uint8_t opcode, flags;
    uint16_t ioprio;
    int32_t fd;
    uint64_t off, addr;
    uint32_t len, op_flags;
    uint64_t user_data;
    uint16_t buf_index, personality;
    int32_t splice_fd_in;
    uint64_t addr3, pad;
} gtq_sqe;

/* Device addresses of the live SQ (inside the CUDA-registered ring region). */
typedef struct {
    uint64_t khead, ktail, kflags, sqes;
    uint32_t mask, entries;
} gtq_sq_dev;

/* Control block in pinned, mapped host memory. One cache line per direction. */
typedef struct {
    /* GPU -> CPU */
    uint32_t wake_req, published, gpu_error, max_sq_inflight;
    uint64_t sq_full_spins, slot_wait_spins, rx_wait_spins, head_reloads;
    uint8_t _pad0[16];
    /* CPU -> GPU */
    uint32_t wake_served;
    uint32_t _pad_ws;
    uint64_t completed; /* stream: messages completed in order (CQE / relay send) */
    uint8_t _pad1[48];
    uint32_t rx_count;
    uint8_t _pad2[60];
    uint64_t slot_done[GTQ_NSLOTS_MAX]; /* (seq+1) of last reaped send per slot */
} gtq_ctrl;

/* Parameters of the test producer kernel (M1/M2 probe). */
typedef struct {
    uint32_t op, nslots, count, payload_len;
    int32_t fd;
    uint32_t rx_window; /* 0 = no receiver flow control */
    uint32_t faults;    /* GTQ_FAULT_* */
    uint32_t _pad;
    uint64_t seq_base, gap_ns, defer_wake_ns, timeout_ns;
    uint64_t buf_dev, buf_host; /* same pinned buffer: device view / host VA */
} gtq_probe_params;

/* RR channel: CPU releases one prepared request at a time (doorbell); the
 * persistent kernel verifies its checksum, then submits (gpu-direct) or flags
 * a CPU relay (cpu-send / cpu-uring). One cache line per direction. */
typedef struct {
    /* CPU -> GPU: descriptor first, doorbell (seq+1) published last. */
    uint64_t doorbell;
    uint32_t req_len, stop;
    uint64_t req_sum; /* expected gtq checksum of the slot's req_len bytes */
    uint8_t _pad0[40];
    /* GPU -> CPU */
    uint64_t ready;   /* seq+1 whose send the CPU relay must perform */
    uint64_t done;    /* seq+1 of last request the GPU finished       */
    uint64_t sum_mismatch, requests;
    uint64_t prestage_hits, prestage_misses;
    uint64_t publishes;    /* stream: tail/ready releases (batching efficiency) */
    uint64_t window_waits; /* stream: times the GPU waited on the receiver window */
} gtq_rr_chan;

typedef struct {
    uint32_t mode, nslots, slot_size;
    int32_t fd;          /* connected UDP socket (gpu-direct) */
    uint32_t opts;       /* GTQ_RR_OPT_* */
    uint32_t stage_len;  /* expected request length for pre-staging (0 = none) */
    uint64_t compute_ns; /* extra simulated GPU work per request */
    uint64_t buf_dev, buf_host;
    uint64_t msg_host;   /* GTQ_RR_OPT_SENDMSG: per-slot struct msghdr array (host VA) */
    uint32_t msg_stride; /* bytes between consecutive slots' msghdr */
    uint32_t _pad2;
    uint64_t desc_dev;   /* PACKED: gtq_rr_desc (pinned host memory or BAR1 VRAM), device view */
    uint64_t mirror_dev; /* MIRROR: nslots * slot_size copy of the packets in VRAM, device view */
} gtq_rr_params;

/* PACKED doorbell descriptor (16 bytes, 16-byte aligned). The CPU writes
 * len/sum32 first, then the doorbell (seq+1, or GTQ_DOORBELL_STOP). */
typedef struct {
    uint64_t doorbell;
    uint32_t len;
    uint32_t sum32; /* gtq checksum folded: (uint32_t)(sum ^ (sum >> 32)) */
} gtq_rr_desc;

/* Persistent GPU-generated stream (M5): the GPU emits messages at its own
 * pace; buffer slots are gated by gtq_ctrl.slot_done, the flow window by
 * gtq_ctrl.rx_count (the receiver's cumulative ACK, relayed by the driver). */
typedef struct {
    uint32_t mode, nslots, slot_size;
    int32_t fd;
    uint32_t opts;        /* GTQ_RR_OPT_GEN_* */
    uint32_t payload_len;
    uint32_t window;      /* max messages beyond the receiver's cumulative ACK */
    uint32_t emit_pct;    /* data-dependent emission: % of events producing a message */
    uint32_t batch;       /* messages per publish (>= 1) */
    uint32_t _pad;
    uint64_t events;      /* events to process in this launch */
    uint64_t seq_base;    /* seq of the first message of this launch */
    uint64_t compute_ns;  /* simulated GPU work per message */
    uint64_t timeout_ns;  /* per-wait timeout (slot / window / SQ) */
    uint64_t buf_dev, buf_host;
} gtq_stream_params;

#ifdef __cplusplus
extern "C" {
#endif
/* Error-returning wrappers: 0 = success, else a cudaError_t value. */
int gtq_device_info(char *name, size_t name_len, int *major, int *minor, int *pageable);
int gtq_host_register(void *ptr, size_t len, void **dev);
int gtq_host_unregister(void *ptr);
int gtq_host_alloc(size_t len, void **host, void **dev);
int gtq_host_free(void *host);
int gtq_launch_probe(const gtq_sq_dev *q, gtq_ctrl *ctrl_dev, const gtq_probe_params *p);
/* Persistent RR kernel (one warp). Returns immediately; stop via chan->stop. */
int gtq_launch_rr(const gtq_sq_dev *q, gtq_ctrl *ctrl_dev, gtq_rr_chan *chan_dev, const gtq_rr_params *p);
/* Persistent GPU-generated stream; returns immediately (completes on its own). */
int gtq_launch_stream(const gtq_sq_dev *q, gtq_ctrl *ctrl_dev, gtq_rr_chan *chan_dev, const gtq_stream_params *p);
/* Block-parallel variant (M6): one warp per message of a batch (batch warps,
 * batch <= 32); every warp fences its own payload, __syncthreads, thread 0
 * publishes the batch. Requires emit_pct == 100, nslots % batch == 0 and a
 * seq_base that is a multiple of batch. */
int gtq_launch_stream_block(const gtq_sq_dev *q, gtq_ctrl *ctrl_dev, gtq_rr_chan *chan_dev, const gtq_stream_params *p);
/* launch-copy baseline: launch a one-warp kernel generating message `seq` into
 * device memory, cudaMemcpyAsync it to `host_dst`, and synchronize. */
int gtq_gen_launch_copy(void *host_dst, void *dev_buf, uint64_t seq, uint32_t len, uint64_t compute_ns);
int gtq_dev_alloc(size_t len, void **dev);
/* VRAM the CPU can write through BAR1 (resizable BAR), allocated with Vulkan
 * (DEVICE_LOCAL|HOST_VISIBLE, exported as an opaque fd) and imported into
 * CUDA. No kernel module needed. Returns 0, or a negative Vulkan/setup error,
 * or a positive cudaError_t. */
int gtq_bar1_alloc(size_t len, void **host, void **dev, void **handle);
int gtq_bar1_free(void *handle);
int gtq_dev_free(void *dev);
int gtq_sync(void);
const char *gtq_error_string(int err);
/* sizeof/offsetof table for the Rust mirror test. */
size_t gtq_abi_layout(size_t *out, size_t n);
#ifdef __cplusplus
}
#endif
