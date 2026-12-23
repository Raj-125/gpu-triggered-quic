//! gtq-bench: sender-side harness.
//!
//!   gtq-bench probe [--sends N] [--reps R] [--tests t1,...,t8,n1,n2,n3]
//!   gtq-bench quic  (same options as udp, plus [--certs DIR])
//!   gtq-bench gen   (same options as udp; GPU-generated payloads, adds mode launch-copy)
//!   gtq-bench gen-stream [--mode M|all] [--opt O,..] [--events N] [--warmup-events N] [--reps R]
//!                   [--payload B,..] [--batch K,..] [--window W] [--ack-every K] [--emit-pct P]
//!                   [--nslots N] [--sq-entries N] [--compute-ns NS] [--recv-batch N] [pinning/peer/csv as udp]
//!   gtq-bench udp   [--mode cpu-send|cpu-uring|gpu-direct|launch-copy|all|A,B] [--opt legacy|fence1|full[+cpuwake][+warm][+stagger]|best|all|A,B,..] [--requests N] [--warmup W]
//!                   [--reps R] [--payload B] [--compute-ns NS] [--sq-idle-ms MS] [--sq-entries N] [--nslots N]
//!                   [--cpu-main C] [--cpu-relay C] [--cpu-sq C] [--cpu-recv C] [--recv-spin]
//!                   [--peer ADDR | --recv-exe PATH] [--csv FILE] [--raw-dir DIR]
use gtq_bench::{
    probe::{run_probe, ProbeConfig, Test},
    rr::{run_rr, Mode, Opt, Peer, Proto, RrConfig, RrReport},
    stream::{run_stream, StreamConfig, StreamReport},
};
use std::{collections::HashMap, io::Write, process::ExitCode};

fn usage() -> ExitCode {
    eprintln!(
        "usage:\n  gtq-bench probe [--sends N] [--reps R] [--tests t1,...,t8,n1,n2,n3]\n  \
         gtq-bench udp [--mode cpu-send|cpu-uring|gpu-direct|launch-copy|all|A,B] [--opt legacy|fence1|full[+cpuwake][+warm][+stagger]|best|all|A,B,..] [--requests N] [--warmup W] [--reps R]\n                \
         [--payload B] [--compute-ns NS] [--sq-idle-ms MS] [--cpu-main C] [--cpu-relay C] [--cpu-sq C]\n                \
         [--cpu-recv C] [--recv-spin] [--peer ADDR | --recv-exe PATH] [--csv FILE] [--raw-dir DIR]"
    );
    ExitCode::from(2)
}

/// `--key value` pairs plus bare `--flag`s.
fn parse_opts(args: &[String], flags: &[&str]) -> Option<HashMap<String, String>> {
    let mut m = HashMap::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let k = a.strip_prefix("--")?;
        if flags.contains(&k) {
            m.insert(k.to_string(), String::new());
        } else {
            m.insert(k.to_string(), it.next()?.clone());
        }
    }
    Some(m)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("probe") => probe_cmd(&args[1..]),
        Some("udp") => rr_cmd(Proto::Udp, &args[1..]),
        Some("quic") => rr_cmd(Proto::Quic, &args[1..]),
        Some("gen") => rr_cmd(Proto::Gen, &args[1..]),
        Some("gen-stream") => stream_cmd(&args[1..]),
        _ => usage(),
    }
}

fn probe_cmd(args: &[String]) -> ExitCode {
    let Some(o) = parse_opts(args, &[]) else { return usage() };
    let sends: u32 = o.get("sends").and_then(|v| v.parse().ok()).unwrap_or(100_000);
    let reps: u32 = o.get("reps").and_then(|v| v.parse().ok()).unwrap_or(1);
    let sel = o.get("tests").cloned().unwrap_or("t1,t2,t3,t4,t5,t8,t7,t6,n1,n2,n3".into());
    let tests: Vec<Test> = sel
        .split(',')
        .filter_map(|t| match t.trim() {
            "t1" => Some(Test::T1Nop),
            "t2" => Some(Test::T2Send),
            "t3" => Some(Test::T3Stress(sends)),
            "t4" => Some(Test::T4Idle),
            "t5" => Some(Test::T5Backpressure),
            "t6" => Some(Test::T6FailedSend),
            "t7" => Some(Test::T7CqOverflow),
            "t8" => Some(Test::T8SlotGateBurst),
            "n1" => Some(Test::N1NoTail),
            "n2" => Some(Test::N2NoFence(sends)),
            "n3" => Some(Test::N3NoSlotGate),
            _ => None,
        })
        .collect();

    let mut passed = 0;
    for i in 1..=reps {
        if reps > 1 {
            println!("#### run {i}/{reps}");
        }
        // Positive tests share one probe; each negative control gets a fresh one.
        let (neg, pos): (Vec<Test>, Vec<Test>) = tests.iter().partition(|t| t.needs_fresh_probe());
        let mut groups: Vec<Vec<Test>> = vec![pos];
        groups.extend(neg.into_iter().map(|t| vec![t]));
        let mut ok = true;
        for g in groups.into_iter().filter(|g| !g.is_empty()) {
            match run_probe(&ProbeConfig::default(), &g) {
                Ok(o) => {
                    print!("{o}");
                    ok &= o.all_pass();
                }
                Err(e) => {
                    println!("  \x1b[31m✘\x1b[0m probe setup failed: {e}");
                    ok = false;
                }
            }
        }
        passed += ok as u32;
        if reps > 1 {
            println!();
        }
    }
    if reps > 1 {
        println!("== {passed}/{reps} runs passed ==");
    }
    if passed == reps { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn rr_cmd(proto: Proto, args: &[String]) -> ExitCode {
    let Some(o) = parse_opts(args, &["recv-spin", "quic-flush-first"]) else { return usage() };
    let num = |k: &str| o.get(k).and_then(|v| v.parse::<u64>().ok());
    let modes: Vec<Mode> = match o.get("mode").map(String::as_str).unwrap_or("all") {
        "all" if proto == Proto::Gen => Mode::ALL_GEN.to_vec(),
        "all" => Mode::ALL.to_vec(),
        m => match m.split(',').map(Mode::parse).collect::<Option<Vec<_>>>() {
            Some(v) => v,
            None => return usage(),
        },
    };
    let opts: Vec<Opt> = match o.get("opt").map(String::as_str).unwrap_or("best") {
        "all" => Opt::ALL.to_vec(),
        v => match v.split(',').map(Opt::parse).collect::<Option<Vec<_>>>() {
            Some(x) => x,
            None => return usage(),
        },
    };
    let peer = if let Some(a) = o.get("peer") {
        match a.parse() {
            Ok(a) => Peer::Addr(a),
            Err(_) => return usage(),
        }
    } else {
        let exe = o.get("recv-exe").map(Into::into).unwrap_or_else(|| {
            std::env::current_exe().unwrap().parent().unwrap().join("gtq-recv")
        });
        Peer::Spawn { exe, cpu: num("cpu-recv").map(|v| v as usize), spin: o.contains_key("recv-spin") }
    };
    let d = RrConfig::default();
    let base = RrConfig {
        proto,
        certs: o.get("certs").map_or(d.certs.clone(), Into::into),
        quic_flush_first: o.contains_key("quic-flush-first"),
        decline_every: num("decline-every").unwrap_or(0),
        requests: num("requests").map_or(d.requests, |v| v as u32),
        warmup: num("warmup").map_or(d.warmup, |v| v as u32),
        payload: num("payload").map_or(d.payload, |v| v as u32),
        compute_ns: num("compute-ns").unwrap_or(0),
        sq_idle_ms: num("sq-idle-ms").map_or(d.sq_idle_ms, |v| v as u32),
        sq_entries: num("sq-entries").map_or(d.sq_entries, |v| v as u32),
        nslots: num("nslots").map_or(d.nslots, |v| v as u32),
        cpu_main: num("cpu-main").map(|v| v as usize),
        cpu_relay: num("cpu-relay").map(|v| v as usize),
        cpu_sq: num("cpu-sq").map(|v| v as u32),
        peer,
        ..d
    };
    let reps = num("reps").unwrap_or(1) as usize;

    let mut csv = o.get("csv").map(|path| {
        let new = !std::path::Path::new(path).exists();
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).expect("open csv");
        if new {
            writeln!(f, "rep,{},compute_ns,sq_idle_ms", RrReport::CSV_HEADER).unwrap();
        }
        f
    });
    let mut all_ok = true;
    for rep in 0..reps {
        // Rotate mode order every repetition (controls for drift/thermal effects).
        let mut order: Vec<(Mode, Opt)> = opts.iter().flat_map(|&op| modes.iter().map(move |&m| (m, op))).collect();
        let k = rep % order.len();
        order.rotate_left(k);
        for (mode, opt) in order {
            let cfg = RrConfig { mode, opt, ..base.clone() };
            match run_rr(&cfg) {
                Ok(r) => {
                    print!("[rep {rep}] {r}");
                    all_ok &= r.ok();
                    if let Some(f) = csv.as_mut() {
                        writeln!(f, "{rep},{},{},{}", r.csv_row(), cfg.compute_ns, cfg.sq_idle_ms).unwrap();
                    }
                    if let Some(dir) = o.get("raw-dir") {
                        std::fs::create_dir_all(dir).unwrap();
                        let path = format!("{dir}/{}_{}_{}_rep{rep}.txt", proto.name(), mode.name(), opt.name());
                        let body: String = r.lat_ns.iter().map(|v| format!("{v}\n")).collect();
                        std::fs::write(path, body).unwrap();
                    }
                }
                Err(e) => {
                    println!("[rep {rep}] \x1b[31m✘\x1b[0m {}: run failed: {e}", mode.name());
                    all_ok = false;
                }
            }
        }
    }
    if all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn stream_cmd(args: &[String]) -> ExitCode {
    let Some(o) = parse_opts(args, &["recv-spin", "recv-gro"]) else { return usage() };
    let num = |k: &str| o.get(k).and_then(|v| v.parse::<u64>().ok());
    let list = |k: &str, d: u64| -> Option<Vec<u64>> {
        o.get(k).map_or(Some(vec![d]), |v| v.split(',').map(|x| x.parse().ok()).collect())
    };
    let modes: Vec<Mode> = match o.get("mode").map(String::as_str).unwrap_or("all") {
        "all" => Mode::ALL_GEN.to_vec(),
        m => match m.split(',').map(Mode::parse).collect::<Option<Vec<_>>>() {
            Some(v) => v,
            None => return usage(),
        },
    };
    let Some(opts) = o.get("opt").map_or(Some(vec![Opt::BEST]), |v| v.split(',').map(Opt::parse).collect::<Option<Vec<_>>>()) else {
        return usage();
    };
    let d = StreamConfig::default();
    let (Some(batches), Some(payloads)) = (list("batch", d.batch as u64), list("payload", d.payload as u64)) else {
        return usage();
    };
    let peer = if let Some(a) = o.get("peer") {
        match a.parse() {
            Ok(a) => Peer::Addr(a),
            Err(_) => return usage(),
        }
    } else {
        let exe = o.get("recv-exe").map(Into::into).unwrap_or_else(|| {
            std::env::current_exe().unwrap().parent().unwrap().join("gtq-recv")
        });
        Peer::Spawn { exe, cpu: num("cpu-recv").map(|v| v as usize), spin: o.contains_key("recv-spin") }
    };
    let base = StreamConfig {
        events: num("events").unwrap_or(d.events),
        warmup_events: num("warmup-events").unwrap_or(d.warmup_events),
        nslots: num("nslots").map_or(d.nslots, |v| v as u32),
        sq_entries: num("sq-entries").map_or(d.sq_entries, |v| v as u32),
        sq_idle_ms: num("sq-idle-ms").map_or(d.sq_idle_ms, |v| v as u32),
        window: num("window").map_or(d.window, |v| v as u32),
        ack_every: num("ack-every").map_or(d.ack_every, |v| v as u32),
        emit_pct: num("emit-pct").map_or(d.emit_pct, |v| v as u32),
        compute_ns: num("compute-ns").unwrap_or(0),
        cpu_main: num("cpu-main").map(|v| v as usize),
        cpu_relay: num("cpu-relay").map(|v| v as usize),
        cpu_sq: num("cpu-sq").map(|v| v as u32),
        recv_batch: num("recv-batch").map_or(d.recv_batch, |v| v as u32),
        recv_gro: o.contains_key("recv-gro"),
        sndbuf: num("sndbuf").map(|v| v as u32),
        peer,
        ..d
    };
    let reps = num("reps").unwrap_or(1) as usize;
    let mut csv = o.get("csv").map(|path| {
        let new = !std::path::Path::new(path).exists();
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).expect("open csv");
        if new {
            writeln!(f, "rep,{},window,nslots,recv_batch,recv_gro", StreamReport::CSV_HEADER).unwrap();
        }
        f
    });
    let mut configs = vec![];
    for &opt in &opts {
        for &b in &batches {
            for &p in &payloads {
                for &mode in &modes {
                    // batching only applies to the persistent-kernel modes
                    if mode == Mode::LaunchCopy && b != batches[0] {
                        continue;
                    }
                    configs.push(StreamConfig { mode, opt, batch: b as u32, payload: p as u32, ..base.clone() });
                }
            }
        }
    }
    let mut all_ok = true;
    for rep in 0..reps {
        let mut order = configs.clone();
        let k = rep % order.len();
        order.rotate_left(k); // rotate run order every repetition
        for cfg in order {
            match run_stream(&cfg) {
                Ok(r) => {
                    print!("[rep {rep}] {r}");
                    all_ok &= r.ok();
                    if let Some(f) = csv.as_mut() {
                        writeln!(f, "{rep},{},{},{},{},{}", r.csv_row(), cfg.window, cfg.nslots, cfg.recv_batch, cfg.recv_gro as u8)
                            .unwrap();
                    }
                }
                Err(e) => {
                    println!("[rep {rep}] \x1b[31m✘\x1b[0m gen-stream {}: run failed: {e}", cfg.mode.name());
                    all_ok = false;
                }
            }
        }
    }
    if all_ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
