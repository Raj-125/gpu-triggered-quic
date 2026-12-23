# gpu-uring

Experiments in GPU-triggered networking with CUDA and Linux `io_uring`. A persistent GPU kernel writes send requests directly into a live SQPOLL ring; the CPU handles completions and wakeups.

The benchmarks compare direct GPU submission with CPU relay paths and, for GPU-generated payloads, a kernel-launch-and-copy baseline. They cover UDP request/response, QUIC with CPU-prepared packets, and generated UDP streams. Receivers check payload contents, ordering, and counts.

## Build and run

Requires Linux with `io_uring` SQPOLL, `NO_MMAP`, and `NO_SQARRAY` support, an NVIDIA GPU and driver, CUDA, Rust, a C++ compiler, CMake, libclang, and Vulkan headers and libraries. QUIC tests also use OpenSSL to generate temporary certificates.

```sh
cd gtq
cargo build --release --locked
cargo test --release --locked
./target/release/gtq-bench udp --mode all --requests 10000 --reps 3
```

The CUDA build defaults to `/opt/cuda`, `sm_89`, and `/usr/bin/g++`. Override these with `CUDA_PATH`, `GTQ_CUDA_ARCH`, and `NVCC_CCBIN` as needed. Runtime tests need access to the GPU, loopback sockets, and `io_uring`.

## Layout

- `gtq/`: Rust workspace, CUDA kernels, receiver, benchmark driver, and tests.
- `probes/`: standalone CUDA experiments for queue submission, synchronization, and memory access.
- `scripts/`: benchmark sweeps; CPU pinning uses cores 2–5, so adjust for your machine.
- `results/`: saved latency and throughput CSVs, probe logs, and run notes.
