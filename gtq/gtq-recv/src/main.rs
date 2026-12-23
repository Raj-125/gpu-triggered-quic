//! gtq-recv: request/response peer for the benchmarks (separate process, no GPU).
//!
//!   gtq-recv udp  [--bind 127.0.0.1:0] [--len 256] [--spin] [--cpu N]
//!                 [--kind pattern|gen] [--ack-every K] [--recv-batch N] [--gro]   (gen = GPU payloads, M5)
//!   gtq-recv quic --certs DIR [--bind 127.0.0.1:0] [--len 256] [--spin] [--cpu N]
//!
//! Prints `LISTEN <addr>` once bound, serves until a STOP request, then prints
//! one `STATS k=v ...` line (gtq_wire::RecvStats) and, for QUIC, a `QSTATS` line.
use std::{io::Write, net::UdpSocket, path::PathBuf, process::ExitCode};

fn pin(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        if libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) != 0 {
            eprintln!("gtq-recv: sched_setaffinity({cpu}) failed: {}", std::io::Error::last_os_error());
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let proto = args.first().map(String::as_str);
    if !matches!(proto, Some("udp") | Some("quic")) {
        eprintln!("usage: gtq-recv udp|quic [--certs DIR] [--bind ADDR] [--len N] [--spin] [--cpu N] [--kind pattern|gen] [--ack-every K]");
        return ExitCode::from(2);
    }
    let (mut bind, mut len, mut spin, mut cpu) = ("127.0.0.1:0".to_string(), 256usize, false, None);
    let mut certs: Option<PathBuf> = None;
    let (mut kind, mut ack_every, mut recv_batch, mut gro) = (gtq_wire::Kind::Pattern, 1u32, 1u32, false);
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--bind" => bind = it.next().cloned().unwrap_or(bind),
            "--len" => len = it.next().and_then(|v| v.parse().ok()).unwrap_or(len),
            "--cpu" => cpu = it.next().and_then(|v| v.parse().ok()),
            "--certs" => certs = it.next().map(PathBuf::from),
            "--kind" => match it.next().and_then(|v| gtq_wire::Kind::parse(v)) {
                Some(k) => kind = k,
                None => {
                    eprintln!("gtq-recv: --kind pattern|gen");
                    return ExitCode::from(2);
                }
            },
            "--ack-every" => ack_every = it.next().and_then(|v| v.parse().ok()).unwrap_or(1),
            "--recv-batch" => recv_batch = it.next().and_then(|v| v.parse().ok()).unwrap_or(1),
            "--spin" => spin = true,
            "--gro" => gro = true,
            _ => {
                eprintln!("gtq-recv: unknown argument {a}");
                return ExitCode::from(2);
            }
        }
    }
    if let Some(c) = cpu {
        pin(c);
    }
    let sock = UdpSocket::bind(&bind).expect("bind");
    println!("LISTEN {}", sock.local_addr().unwrap());
    std::io::stdout().flush().unwrap();
    let res = if proto == Some("udp") {
        gtq_wire::serve_udp_with(&sock, &gtq_wire::ServeOpts { kind, len, spin, ack_every, recv_batch, gro })
            .map(|st| println!("{st}"))
    } else {
        let Some(certs) = certs else {
            eprintln!("gtq-recv quic: --certs DIR is required (cert.pem, key.pem)");
            return ExitCode::from(2);
        };
        gtq_recv::serve_quic(&sock, &certs, len, spin).map(|(st, q)| {
            println!("{st}");
            println!("{}", q.line());
        })
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gtq-recv: {e}");
            ExitCode::FAILURE
        }
    }
}
