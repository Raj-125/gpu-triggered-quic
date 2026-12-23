//! Receiver side of the QUIC request/response benchmark, plus the quiche
//! configuration shared by client and server (identical settings in every mode).
//!
//! One client-initiated bidirectional stream per request: the client sends the
//! 256-byte gtq_wire request with FIN; the server validates it exactly like the
//! UDP receiver and answers on the same stream with the 16-byte response + FIN.
//! A request with seq = STOP_SEQ ends the run.
use gtq_wire::{check_request, encode_response, request_seq, RecvStats, Status, STOP_SEQ};
use std::{
    collections::HashMap,
    io::ErrorKind,
    net::UdpSocket,
    path::Path,
    time::{Duration, Instant},
};

pub const MAX_DATAGRAM: usize = 1350;
pub const ALPN: &[u8] = b"gtq-rr";

/// quiche configuration shared by client and server.
pub fn quic_config(server: bool, certs: &Path, max_streams: u64) -> Result<quiche::Config, quiche::Error> {
    let mut c = quiche::Config::new(quiche::PROTOCOL_VERSION)?;
    if server {
        c.load_cert_chain_from_pem_file(certs.join("cert.pem").to_str().unwrap())?;
        c.load_priv_key_from_pem_file(certs.join("key.pem").to_str().unwrap())?;
    } else {
        c.verify_peer(false); // self-signed test certificate
    }
    c.set_application_protos(&[ALPN])?;
    c.set_max_idle_timeout(30_000);
    c.set_max_recv_udp_payload_size(MAX_DATAGRAM);
    c.set_max_send_udp_payload_size(MAX_DATAGRAM);
    c.set_initial_max_data(10_000_000);
    c.set_initial_max_stream_data_bidi_local(1_000_000);
    c.set_initial_max_stream_data_bidi_remote(1_000_000);
    c.set_initial_max_streams_bidi(max_streams);
    c.set_disable_active_migration(true);
    Ok(c)
}

/// Transport-level counters of one side of the connection.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct QuicCounters {
    pub sent: u64,
    pub recv: u64,
    pub lost: u64,
    pub retrans: u64,
}

impl QuicCounters {
    pub fn of(conn: &quiche::Connection) -> Self {
        let s = conn.stats();
        QuicCounters { sent: s.sent as u64, recv: s.recv as u64, lost: s.lost as u64, retrans: s.retrans as u64 }
    }
    pub fn line(&self) -> String {
        format!("QSTATS sent={} recv={} lost={} retrans={}", self.sent, self.recv, self.lost, self.retrans)
    }
    pub fn parse(line: &str) -> Option<Self> {
        let mut c = QuicCounters::default();
        for kv in line.strip_prefix("QSTATS ")?.split_whitespace() {
            let (k, v) = kv.split_once('=')?;
            let v: u64 = v.parse().ok()?;
            match k {
                "sent" => c.sent = v,
                "recv" => c.recv = v,
                "lost" => c.lost = v,
                "retrans" => c.retrans = v,
                _ => {}
            }
        }
        Some(c)
    }
}

fn process_cpu_us() -> (i64, i64) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let us = |t: libc::timeval| t.tv_sec * 1_000_000 + t.tv_usec;
    (us(ru.ru_utime), us(ru.ru_stime))
}

fn flush(conn: &mut quiche::Connection, sock: &UdpSocket, out: &mut [u8]) -> std::io::Result<()> {
    loop {
        match conn.send(out) {
            Ok((n, info)) => {
                sock.send_to(&out[..n], info.to)?;
            }
            Err(quiche::Error::Done) => return Ok(()),
            Err(e) => return Err(std::io::Error::other(format!("quiche send: {e}"))),
        }
    }
}

/// Serve one QUIC connection until a STOP request; returns application stats
/// (same semantics as gtq_wire::serve_udp) and the server's transport counters.
pub fn serve_quic(
    sock: &UdpSocket,
    certs: &Path,
    len: usize,
    spin: bool,
) -> std::io::Result<(RecvStats, QuicCounters)> {
    let err = |e: quiche::Error| std::io::Error::other(format!("quiche: {e}"));
    let local = sock.local_addr()?;
    let mut cfg = quic_config(true, certs, 1 << 40).map_err(err)?;
    let mut buf = vec![0u8; 65536];
    let mut out = vec![0u8; MAX_DATAGRAM];

    // Accept on the first Initial.
    sock.set_nonblocking(false)?;
    sock.set_read_timeout(None)?;
    let (mut conn, peer) = loop {
        let (n, from) = sock.recv_from(&mut buf)?;
        let Ok(hdr) = quiche::Header::from_slice(&mut buf[..n], quiche::MAX_CONN_ID_LEN) else { continue };
        if hdr.ty != quiche::Type::Initial {
            continue;
        }
        let scid = quiche::ConnectionId::from_ref(&[0x5e; quiche::MAX_CONN_ID_LEN]);
        let mut c = quiche::accept(&scid, None, local, from, &mut cfg).map_err(err)?;
        c.recv(&mut buf[..n], quiche::RecvInfo { from, to: local }).map_err(err)?;
        break (c, from);
    };
    flush(&mut conn, sock, &mut out)?;
    sock.set_nonblocking(spin)?;

    let (u0, s0) = process_cpu_us();
    let mut st = RecvStats::default();
    let mut next: Option<u64> = None;
    let mut partial: HashMap<u64, Vec<u8>> = HashMap::new();
    let mut stopping = false;
    let mut stop_deadline = None;

    while !conn.is_closed() {
        // Wait for input (or the connection timer).
        if !spin {
            // Never block longer than 100 ms: conn.timeout() can be the 30 s
            // idle timer, which would stall the STOP/close deadline below.
            let t = conn
                .timeout()
                .unwrap_or(Duration::from_millis(100))
                .clamp(Duration::from_micros(1), Duration::from_millis(100));
            sock.set_read_timeout(Some(t))?;
        }
        match sock.recv_from(&mut buf) {
            Ok((n, from)) => {
                if let Err(e) = conn.recv(&mut buf[..n], quiche::RecvInfo { from, to: local }) {
                    if e != quiche::Error::Done {
                        return Err(err(e));
                    }
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
            Err(e) => return Err(e),
        }
        if conn.timeout().is_some_and(|t| t.is_zero()) {
            conn.on_timeout();
        }

        for sid in conn.readable() {
            let acc = partial.entry(sid).or_default();
            let mut tmp = [0u8; 2048];
            let mut fin = false;
            while let Ok((n, f)) = conn.stream_recv(sid, &mut tmp) {
                acc.extend_from_slice(&tmp[..n]);
                fin |= f;
                if f {
                    break;
                }
            }
            if !fin {
                continue;
            }
            let req = partial.remove(&sid).unwrap_or_default();
            if request_seq(&req) == Some(STOP_SEQ) {
                conn.stream_send(sid, &encode_response(STOP_SEQ, Status::Ok, st.rx as u32), true).map_err(err)?;
                stopping = true;
                stop_deadline = Some(Instant::now() + Duration::from_millis(200));
                continue;
            }
            st.rx += 1;
            let (seq, status) = check_request(&req, len);
            match status {
                Status::Ok => st.ok += 1,
                Status::BadLen => st.bad_len += 1,
                Status::Corrupt => st.corrupt += 1,
                Status::Poison => st.poison += 1,
            }
            if let (Some(s), Status::Ok) = (seq, status) {
                match next {
                    Some(nx) if s < nx => st.reorder += 1,
                    Some(nx) if s > nx => st.missing += s - nx,
                    _ => {}
                }
                next = Some(next.map_or(s + 1, |nx| nx.max(s + 1)));
            }
            conn.stream_send(sid, &encode_response(seq.unwrap_or(0), status, st.rx as u32), true).map_err(err)?;
        }
        flush(&mut conn, sock, &mut out)?;

        // After STOP: let the reply be acknowledged, then close.
        if stopping && stop_deadline.is_some_and(|d| Instant::now() > d) {
            let _ = conn.close(true, 0, b"done");
            flush(&mut conn, sock, &mut out)?;
            break;
        }
    }
    let _ = peer;
    let (u1, s1) = process_cpu_us();
    st.cpu_user_us = u1 - u0;
    st.cpu_sys_us = s1 - s0;
    Ok((st, QuicCounters::of(&conn)))
}
