//! Requires an NVIDIA GPU + io_uring SQPOLL. Each test uses its own ring and
//! its own CUDA stream (cudaStreamPerThread), so they may run in parallel.
use gtq_bench::probe::{run_probe, ProbeConfig, Test};

fn run(tests: &[Test]) {
    let o = run_probe(&ProbeConfig::default(), tests).unwrap();
    assert!(o.all_pass(), "{o}");
}

#[test]
fn gpu_probe_t1_t2_t3() {
    run(&[Test::T1Nop, Test::T2Send, Test::T3Stress(5000)]);
}

#[test]
fn gpu_probe_backpressure_slot_gate_overflow_failed_send() {
    // T6 last: its sends never reach the receiver.
    run(&[Test::T5Backpressure, Test::T8SlotGateBurst, Test::T7CqOverflow, Test::T6FailedSend]);
}

#[test]
fn negative_control_unpublished_tail_is_detected() {
    run(&[Test::N1NoTail]);
}

#[test]
fn negative_control_missing_slot_gate_is_detected() {
    run(&[Test::N3NoSlotGate]);
}
