//! End-to-end UDP request/response in all three modes (in-process receiver).
use gtq_bench::rr::{run_rr, Mode, Peer, RrConfig};

fn rr(mode: Mode) {
    let cfg = RrConfig { mode, requests: 3000, warmup: 200, peer: Peer::InProcess, ..Default::default() };
    let r = run_rr(&cfg).unwrap();
    assert!(r.ok(), "{r}");
    assert_eq!(r.receiver.as_ref().unwrap().rx, 3200);
}

#[test]
fn rr_cpu_send() {
    rr(Mode::CpuSend);
}

#[test]
fn rr_cpu_uring() {
    rr(Mode::CpuUring);
}

#[test]
fn rr_gpu_direct() {
    rr(Mode::GpuDirect);
}

#[test]
fn rr_gpu_direct_with_simulated_compute() {
    let cfg = RrConfig {
        mode: Mode::GpuDirect,
        requests: 500,
        warmup: 50,
        compute_ns: 20_000,
        peer: Peer::InProcess,
        ..Default::default()
    };
    let r = run_rr(&cfg).unwrap();
    assert!(r.ok(), "{r}");
    assert!(r.pct(0.5) >= 20.0, "compute_ns not reflected in latency: {r}");
}
