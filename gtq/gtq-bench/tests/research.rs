//! M6 research optimizations must not change correctness: packed doorbell
//! descriptor, BAR1 (VRAM via Vulkan/CUDA interop), VRAM packet mirror,
//! registered files, UDP GRO receive, weak payload stores, block-parallel
//! generation. Every message is still verified end to end by the receiver.
use gtq_bench::{
    rr::{run_rr, Mode, Opt, Peer, Proto, RrConfig},
    stream::{expected_messages, run_stream, StreamConfig},
};
use std::{path::PathBuf, process::Command, sync::OnceLock};

fn certs() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gtq-certs-research");
        std::fs::create_dir_all(&d).unwrap();
        if !d.join("cert.pem").exists() {
            assert!(Command::new("openssl")
                .args(["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes"])
                .arg("-keyout")
                .arg(d.join("key.pem"))
                .arg("-out")
                .arg(d.join("cert.pem"))
                .args(["-days", "3650", "-subj", "/CN=localhost"])
                .output()
                .unwrap()
                .status
                .success());
        }
        d
    })
    .clone()
}

fn rr(proto: Proto, mode: Mode, opt: &str) {
    let c = RrConfig {
        proto,
        mode,
        opt: Opt::parse(opt).unwrap(),
        requests: 1500,
        warmup: 100,
        peer: Peer::InProcess,
        certs: certs(),
        ..Default::default()
    };
    let r = run_rr(&c).unwrap();
    assert!(r.ok(), "{proto:?} {opt}: {r}");
    assert_eq!(r.receiver.as_ref().unwrap().rx, 1600, "{r}");
}

#[test]
fn rr_packed_and_bar1_descriptor_all_modes() {
    for m in Mode::ALL {
        rr(Proto::Udp, m, "best+packed");
        rr(Proto::Udp, m, "best+bar1+fixed");
    }
}

#[test]
fn rr_vram_mirror_udp_and_quic() {
    for m in Mode::ALL {
        rr(Proto::Udp, m, "best+mirror+fixed");
    }
    rr(Proto::Quic, Mode::GpuDirect, "best+mirror+fixed");
    rr(Proto::Quic, Mode::CpuUring, "best+mirror+fixed");
}

#[test]
fn rr_gen_bar1_weak_stores() {
    for m in Mode::ALL {
        rr(Proto::Gen, m, "best+bar1+fixed+weakst");
    }
}

fn stream(mode: Mode, f: impl FnOnce(&mut StreamConfig)) {
    let mut c = StreamConfig { mode, events: 40_000, warmup_events: 3_200, peer: Peer::InProcess, ..Default::default() };
    f(&mut c);
    let r = run_stream(&c).unwrap();
    assert!(r.ok(), "{r}");
    let want = expected_messages(c.warmup_events, c.emit_pct) + expected_messages(c.events, c.emit_pct);
    let rx = r.receiver.as_ref().unwrap();
    assert_eq!((rx.rx, rx.ok), (want, want), "{r}");
}

#[test]
fn stream_gro_fixed_weak_deep_ring() {
    for m in [Mode::CpuSend, Mode::CpuUring, Mode::GpuDirect] {
        stream(m, |c| {
            c.opt = Opt::parse("best+cgate+cpuwake+gso+fixed+weakst").unwrap();
            c.batch = 32;
            c.nslots = 1024;
            c.sq_entries = 128;
            c.window = 4096;
            c.recv_gro = true;
        });
    }
}

#[test]
fn stream_block_parallel_generation() {
    for m in [Mode::CpuSend, Mode::CpuUring, Mode::GpuDirect] {
        stream(m, |c| {
            c.opt = Opt::parse("best+cgate+cpuwake+gso+fixed+weakst+blockgen").unwrap();
            c.batch = 32;
            c.nslots = 1024;
            c.sq_entries = 128;
            c.window = 4096;
            c.recv_gro = true;
            c.events = 40_013; // partial final batch
        });
    }
    // without GSO (one SQE per message, pushed by thread 0) and a small ring
    stream(Mode::GpuDirect, |c| {
        c.opt = Opt::parse("best+cgate+cpuwake+fixed+blockgen").unwrap();
        c.batch = 8;
        c.nslots = 64;
        c.sq_entries = 64;
        c.window = 256;
    });
}

/// Stress regression (run explicitly: `cargo test --release --test research -- --ignored`).
/// The block kernel once wrote its GSO SQE after the fences and published the
/// tail relaxed, so SQPOLL could read the previous lap's SQE (stale resend,
/// a missing run, then a stall). The race is probabilistic: with the bug
/// reintroduced, 4 of 8 runs of 2M messages (1400 B, 32-message runs, 64 KiB
/// send buffer, unpinned) failed, so 4 runs detect it with ~94% probability.
/// A quick run proves nothing either way; this is why it is not a default test.
#[test]
#[ignore]
fn stress_block_sqe_ordered_before_tail() {
    for _ in 0..4 {
        stream(Mode::GpuDirect, |c| {
            c.opt = Opt::parse("best+cgate+cpuwake+gso+fixed+weakst+blockgen").unwrap();
            c.batch = 32;
            c.payload = 1400;
            c.nslots = 1024;
            c.sq_entries = 128;
            c.window = 1024;
            c.recv_gro = true;
            c.sndbuf = Some(65536);
            c.events = 2_000_000;
        });
    }
}
