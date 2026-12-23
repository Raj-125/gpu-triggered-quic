//! End-to-end QUIC request/response (in-process quiche server) in all modes,
//! plus the "declined packet is recovered, never replayed" property.
use gtq_bench::rr::{run_rr, Mode, Opt, Peer, Proto, RrConfig};
use std::{path::PathBuf, process::Command, sync::OnceLock};

fn certs() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("gtq-certs");
        std::fs::create_dir_all(&d).unwrap();
        if !d.join("cert.pem").exists() {
            let ok = Command::new("openssl")
                .args(["req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes"])
                .arg("-keyout")
                .arg(d.join("key.pem"))
                .arg("-out")
                .arg(d.join("cert.pem"))
                .args(["-days", "3650", "-subj", "/CN=localhost"])
                .output()
                .expect("openssl")
                .status
                .success();
            assert!(ok, "openssl failed");
        }
        d
    })
    .clone()
}

fn cfg(mode: Mode) -> RrConfig {
    RrConfig {
        proto: Proto::Quic,
        mode,
        requests: 2000,
        warmup: 200,
        peer: Peer::InProcess,
        certs: certs(),
        ..Default::default()
    }
}

fn check(c: RrConfig) -> gtq_bench::rr::RrReport {
    let r = run_rr(&c).unwrap();
    assert!(r.ok(), "{r}");
    assert_eq!(r.receiver.as_ref().unwrap().rx, (c.requests + c.warmup) as u64, "{r}");
    r
}

#[test]
fn quic_cpu_send() {
    check(cfg(Mode::CpuSend));
}

#[test]
fn quic_cpu_uring() {
    check(cfg(Mode::CpuUring));
}

#[test]
fn quic_gpu_direct_prestaged_send() {
    let r = check(cfg(Mode::GpuDirect));
    assert!(r.prestage_hits > 0, "{r}");
}

#[test]
fn quic_gpu_direct_sendmsg_never_misses() {
    let r = check(RrConfig { opt: Opt::parse("best+sendmsg").unwrap(), ..cfg(Mode::GpuDirect) });
    assert_eq!(r.prestage_misses, 0, "{r}");
}

#[test]
fn quic_declined_packets_are_recovered_not_replayed() {
    // Every 50th request packet is declined by the GPU's checksum check. The
    // run must still complete with every response correct: quiche detects the
    // loss and retransmits the stream data in a new packet on the CPU path.
    let c = RrConfig { requests: 1000, warmup: 0, decline_every: 50, ..cfg(Mode::GpuDirect) };
    let r = check(c);
    assert_eq!(r.declined, 20, "{r}");
    let q = r.quic.as_ref().unwrap();
    assert!(q.client.lost >= r.declined && q.client.retrans >= r.declined, "{r}");
}
