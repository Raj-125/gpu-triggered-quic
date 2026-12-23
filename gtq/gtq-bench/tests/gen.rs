//! M5: GPU-generated UDP payloads (the GPU's output is the packet). The
//! receiver recomputes and checks every byte of every message.
use gtq_bench::{
    rr::{run_rr, Mode, Opt, Peer, Proto, RrConfig},
    stream::{expected_messages, run_stream, StreamConfig},
};

fn rr(mode: Mode, opt: Opt) {
    let c = RrConfig { proto: Proto::Gen, mode, opt, requests: 2000, warmup: 200, peer: Peer::InProcess, ..Default::default() };
    let r = run_rr(&c).unwrap();
    assert!(r.ok(), "{r}");
    let rx = r.receiver.as_ref().unwrap();
    assert_eq!((rx.rx, rx.ok), (2200, 2200), "{r}");
}

#[test]
fn gen_rr_launch_copy() {
    rr(Mode::LaunchCopy, Opt::BEST);
}

#[test]
fn gen_rr_cpu_send() {
    rr(Mode::CpuSend, Opt::BEST);
}

#[test]
fn gen_rr_cpu_uring() {
    rr(Mode::CpuUring, Opt::BEST);
}

#[test]
fn gen_rr_gpu_direct() {
    rr(Mode::GpuDirect, Opt::BEST);
}

#[test]
fn gen_rr_gpu_direct_variants() {
    // payload store width and barrier placement must not change correctness
    rr(Mode::GpuDirect, Opt::parse("best+v16").unwrap());
    rr(Mode::GpuDirect, Opt::parse("best+lanefence").unwrap());
    rr(Mode::CpuSend, Opt::parse("best+v16+lanefence").unwrap());
}

#[test]
fn gen_rr_odd_payload_lengths() {
    // partial last word, odd number of 8-byte words, near-MTU payload
    for payload in [16u32, 100, 264, 1400] {
        let c = RrConfig {
            proto: Proto::Gen,
            mode: Mode::GpuDirect,
            opt: Opt::parse("best+v16").unwrap(),
            payload,
            requests: 300,
            warmup: 0,
            peer: Peer::InProcess,
            ..Default::default()
        };
        let r = run_rr(&c).unwrap();
        assert!(r.ok(), "payload {payload}: {r}");
    }
}

fn stream(mode: Mode, f: impl FnOnce(&mut StreamConfig)) {
    let mut c = StreamConfig { mode, events: 20_000, warmup_events: 1_000, peer: Peer::InProcess, ..Default::default() };
    f(&mut c);
    let r = run_stream(&c).unwrap();
    assert!(r.ok(), "{r}");
    let want = expected_messages(c.warmup_events, c.emit_pct) + expected_messages(c.events, c.emit_pct);
    let rx = r.receiver.as_ref().unwrap();
    assert_eq!((rx.rx, rx.ok), (want, want), "{r}");
}

#[test]
fn gen_stream_all_modes() {
    for m in Mode::ALL_GEN {
        stream(m, |_| {});
    }
}

#[test]
fn gen_stream_data_dependent_emission() {
    // only ~30% of events produce a message; GPU and receiver must agree
    stream(Mode::GpuDirect, |c| c.emit_pct = 30);
    stream(Mode::CpuSend, |c| c.emit_pct = 30);
}

#[test]
fn gen_stream_optimizations_preserve_correctness() {
    // cgate + cpuwake + batching + 16-byte stores + recvmmsg receiver, all modes
    for m in Mode::ALL_GEN {
        stream(m, |c| {
            c.opt = Opt::parse("best+cgate+cpuwake+v16").unwrap();
            c.batch = 8;
            c.recv_batch = 32;
        });
    }
    // batching with a small ring/window: commit-before-wait must avoid deadlock
    stream(Mode::GpuDirect, |c| {
        c.opt = Opt::parse("best+cgate+cpuwake").unwrap();
        c.batch = 3;
        c.nslots = 4;
        c.window = 8;
        c.ack_every = 2;
        c.sq_entries = 4;
    });
}

#[test]
fn gen_stream_small_window_and_slots() {
    // forces slot-gate and flow-window waits on the GPU
    stream(Mode::GpuDirect, |c| {
        c.nslots = 4;
        c.window = 8;
        c.ack_every = 2;
        c.sq_entries = 8;
    });
}
