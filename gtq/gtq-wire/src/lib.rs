//! Wire format for the UDP request/response benchmark.
//!
//! Request (`len` bytes, CPU-prepared): `seq: u64 LE` then the pattern byte
//! `(seq * 31 + k) as u8` at every offset `k >= 8`.
//! Response (16 bytes): `seq: u64 LE`, `status: u32 LE`, `rx_total: u32 LE`.
//! Control: a request whose seq is [`STOP_SEQ`] makes the receiver reply and exit.
//!
//! GPU-generated messages (M5, [`Kind::Gen`]): the GPU computes the whole
//! payload, `word[0] = seq` and `word[k] = splitmix64(seq * GEN_K + k)` for
//! k >= 1 (little-endian u64 words, last word truncated). The receiver
//! recomputes and checks every byte; the CPU on the sender never touches it.

pub const RESP_LEN: usize = 16;
pub const STOP_SEQ: u64 = u64::MAX;
/// Byte the sender writes over a send buffer once its CQE says the kernel is
/// done with it. A receiver seeing it proves a buffer-lifetime violation.
pub const POISON: u8 = 0xDD;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Status {
    Ok = 0,
    BadLen = 1,
    Corrupt = 2,
    Poison = 3,
}

impl Status {
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Status::Ok,
            1 => Status::BadLen,
            2 => Status::Corrupt,
            3 => Status::Poison,
            _ => return None,
        })
    }
}

/// What the receiver expects in each datagram.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// CPU-prepared request: seq + byte pattern (M3/M4).
    Pattern,
    /// GPU-generated payload (M5).
    Gen,
    /// Diagnostic only: check length + sequence order, skip byte verification.
    Seq,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Pattern => "pattern",
            Kind::Gen => "gen",
            Kind::Seq => "seq",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        [Kind::Pattern, Kind::Gen, Kind::Seq].into_iter().find(|k| k.name() == s)
    }
}

pub const GEN_K: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64 finalizer. Must match `gtq_splitmix64` in gtq.cu.
pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Word `k` of the GPU-generated message `seq`. Must match `gtq_gen_word`.
pub fn gen_word(seq: u64, k: u64) -> u64 {
    if k == 0 { seq } else { splitmix64(seq.wrapping_mul(GEN_K).wrapping_add(k)) }
}

/// Reference implementation of the GPU generator (tests, CPU baselines).
pub fn fill_gen(buf: &mut [u8], seq: u64) {
    for (k, ch) in buf.chunks_mut(8).enumerate() {
        let w = gen_word(seq, k as u64).to_le_bytes();
        ch.copy_from_slice(&w[..ch.len()]);
    }
}

/// Validate a GPU-generated message of expected length `len`.
pub fn check_gen(buf: &[u8], len: usize) -> (Option<u64>, Status) {
    let seq = request_seq(buf);
    if buf.len() >= 16 && buf[..16].iter().all(|&b| b == POISON) {
        return (seq, Status::Poison);
    }
    let Some(s) = seq else { return (None, Status::BadLen) };
    if buf.len() != len {
        return (seq, Status::BadLen);
    }
    let ok = buf.chunks(8).enumerate().all(|(k, ch)| ch == &gen_word(s, k as u64).to_le_bytes()[..ch.len()]);
    (seq, if ok { Status::Ok } else { Status::Corrupt })
}

pub fn check(kind: Kind, buf: &[u8], len: usize) -> (Option<u64>, Status) {
    match kind {
        Kind::Pattern => check_request(buf, len),
        Kind::Gen => check_gen(buf, len),
        Kind::Seq => (request_seq(buf), if buf.len() == len { Status::Ok } else { Status::BadLen }),
    }
}

/// Fill `buf` with the request for `seq`.
pub fn fill_request(buf: &mut [u8], seq: u64) {
    buf[..8].copy_from_slice(&seq.to_le_bytes());
    for (k, b) in buf.iter_mut().enumerate().skip(8) {
        *b = (seq.wrapping_mul(31) as usize).wrapping_add(k) as u8;
    }
}

pub fn request_seq(buf: &[u8]) -> Option<u64> {
    Some(u64::from_le_bytes(buf.get(..8)?.try_into().ok()?))
}

/// Validate a received request of expected length `len`.
pub fn check_request(buf: &[u8], len: usize) -> (Option<u64>, Status) {
    let seq = request_seq(buf);
    if buf.len() >= 16 && buf[..16].iter().all(|&b| b == POISON) {
        return (seq, Status::Poison);
    }
    let Some(s) = seq else { return (None, Status::BadLen) };
    if buf.len() != len {
        return (seq, Status::BadLen);
    }
    let ok = buf.iter().enumerate().skip(8).all(|(k, &b)| b == (s.wrapping_mul(31) as usize).wrapping_add(k) as u8);
    (seq, if ok { Status::Ok } else { Status::Corrupt })
}

pub fn encode_response(seq: u64, status: Status, rx_total: u32) -> [u8; RESP_LEN] {
    let mut r = [0u8; RESP_LEN];
    r[..8].copy_from_slice(&seq.to_le_bytes());
    r[8..12].copy_from_slice(&(status as u32).to_le_bytes());
    r[12..16].copy_from_slice(&rx_total.to_le_bytes());
    r
}

pub fn decode_response(b: &[u8]) -> Option<(u64, u32, u32)> {
    if b.len() != RESP_LEN {
        return None;
    }
    Some((
        u64::from_le_bytes(b[..8].try_into().unwrap()),
        u32::from_le_bytes(b[8..12].try_into().unwrap()),
        u32::from_le_bytes(b[12..16].try_into().unwrap()),
    ))
}

/// gtq checksum: `sum_i w_i * (2i + 1)` (wrapping) over little-endian u64
/// words, last word zero-padded. Must match `gtq_warp_checksum` in gtq.cu.
pub fn checksum(b: &[u8]) -> u64 {
    b.chunks(8).enumerate().fold(0u64, |s, (i, ch)| {
        let mut w = [0u8; 8];
        w[..ch.len()].copy_from_slice(ch);
        s.wrapping_add(u64::from_le_bytes(w).wrapping_mul(2 * i as u64 + 1))
    })
}

/// Receiver-side counters; `Display` gives the one-line `STATS k=v ...` form
/// that gtq-bench parses back with [`RecvStats::parse`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RecvStats {
    pub rx: u64,
    pub ok: u64,
    pub bad_len: u64,
    pub corrupt: u64,
    pub poison: u64,
    pub reorder: u64,
    pub missing: u64,
    pub cpu_user_us: i64,
    pub cpu_sys_us: i64,
}

impl std::fmt::Display for RecvStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "STATS rx={} ok={} bad_len={} corrupt={} poison={} reorder={} missing={} cpu_user_us={} cpu_sys_us={}",
            self.rx, self.ok, self.bad_len, self.corrupt, self.poison, self.reorder, self.missing, self.cpu_user_us, self.cpu_sys_us
        )
    }
}

impl RecvStats {
    pub fn parse(line: &str) -> Option<Self> {
        let mut s = RecvStats::default();
        for kv in line.strip_prefix("STATS ")?.split_whitespace() {
            let (k, v) = kv.split_once('=')?;
            let v: i64 = v.parse().ok()?;
            match k {
                "rx" => s.rx = v as u64,
                "ok" => s.ok = v as u64,
                "bad_len" => s.bad_len = v as u64,
                "corrupt" => s.corrupt = v as u64,
                "poison" => s.poison = v as u64,
                "reorder" => s.reorder = v as u64,
                "missing" => s.missing = v as u64,
                "cpu_user_us" => s.cpu_user_us = v,
                "cpu_sys_us" => s.cpu_sys_us = v,
                _ => {}
            }
        }
        Some(s)
    }

    pub fn clean(&self) -> bool {
        self.rx == self.ok && self.bad_len + self.corrupt + self.poison + self.reorder + self.missing == 0
    }
}

fn set_rcvbuf(sock: &std::net::UdpSocket, bytes: i32) {
    use std::os::fd::AsRawFd;
    unsafe {
        libc::setsockopt(
            sock.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            (&bytes as *const i32).cast(),
            std::mem::size_of::<i32>() as libc::socklen_t,
        );
    }
}

fn process_cpu_us() -> (i64, i64) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let us = |t: libc::timeval| t.tv_sec * 1_000_000 + t.tv_usec;
    (us(ru.ru_utime), us(ru.ru_stime))
}

/// Reference receiver loop for CPU-prepared requests, one reply per request.
pub fn serve_udp(sock: &std::net::UdpSocket, len: usize, spin: bool) -> std::io::Result<RecvStats> {
    serve_udp_with(sock, &ServeOpts { kind: Kind::Pattern, len, spin, ack_every: 1, recv_batch: 1, gro: false })
}

/// Receiver configuration.
#[derive(Debug, Clone, Copy)]
pub struct ServeOpts {
    pub kind: Kind,
    pub len: usize,
    /// Busy-poll a non-blocking socket instead of blocking.
    pub spin: bool,
    /// Reply after every K datagrams (1 = request/response, K > 1 = stream ACKs).
    pub ack_every: u32,
    /// Datagrams per receive syscall via `recvmmsg` (1 = `recvfrom`).
    pub recv_batch: u32,
    /// UDP GRO: the kernel hands over up to 64 coalesced datagrams per
    /// `recvmsg`, with the segment size in a cmsg; each is still verified.
    pub gro: bool,
}

/// Per-datagram receiver state (validation, ordering, ACK cadence).
struct Rx {
    kind: Kind,
    len: usize,
    ack_every: u64,
    st: RecvStats,
    next: Option<u64>,
    bad_since_ack: bool,
}

impl Rx {
    /// Handle one datagram; returns the reply to send (if any) and whether it
    /// was the STOP request.
    fn on_datagram(&mut self, pkt: &[u8]) -> (Option<[u8; RESP_LEN]>, bool) {
        if request_seq(pkt) == Some(STOP_SEQ) {
            return (Some(encode_response(STOP_SEQ, Status::Ok, self.st.rx as u32)), true);
        }
        let st = &mut self.st;
        st.rx += 1;
        let (seq, status) = check(self.kind, pkt, self.len);
        match status {
            Status::Ok => st.ok += 1,
            Status::BadLen => st.bad_len += 1,
            Status::Corrupt => st.corrupt += 1,
            Status::Poison => st.poison += 1,
        }
        self.bad_since_ack |= status != Status::Ok;
        if let (Some(s), Status::Ok) = (seq, status) {
            match self.next {
                Some(nx) if s < nx => st.reorder += 1,
                Some(nx) if s > nx => st.missing += s - nx,
                _ => {}
            }
            self.next = Some(self.next.map_or(s + 1, |nx| nx.max(s + 1)));
        }
        if st.rx.is_multiple_of(self.ack_every) {
            let status = if self.bad_since_ack { Status::Corrupt } else { status };
            self.bad_since_ack = false;
            return (Some(encode_response(seq.unwrap_or(0), status, st.rx as u32)), false);
        }
        (None, false)
    }
}

/// Reference receiver loop (gtq-recv process and in-process tests).
/// Validates each datagram as `kind`. It replies (seq, status, rx_total) after
/// every `ack_every` datagrams: 1 for request/response, K > 1 for a stream,
/// where the reply is a cumulative ACK driving the sender's flow window.
/// `recv_batch` > 1 receives with `recvmmsg` (up to that many datagrams per
/// syscall) after the first datagram. It returns on a STOP request.
pub fn serve_udp_with(sock: &std::net::UdpSocket, o: &ServeOpts) -> std::io::Result<RecvStats> {
    use std::os::fd::AsRawFd;
    let ServeOpts { kind, len, spin, ack_every, recv_batch, gro } = *o;
    if gro {
        return serve_udp_gro(sock, o);
    }
    sock.set_nonblocking(spin)?;
    if ack_every > 1 {
        set_rcvbuf(sock, 4 << 20); // best effort; capped by net.core.rmem_max
    }
    let (u0, s0) = process_cpu_us();
    let mut rx = Rx { kind, len, ack_every: ack_every.max(1) as u64, st: RecvStats::default(), next: None, bad_since_ack: false };
    let mut buf = vec![0u8; 65536];
    let mut peer = None;
    let batch = recv_batch.max(1) as usize;

    // recvmmsg buffers (only used when batch > 1)
    let mut bufs = vec![vec![0u8; 2048]; if batch > 1 { batch } else { 0 }];
    let mut iovs: Vec<libc::iovec> =
        bufs.iter_mut().map(|b| libc::iovec { iov_base: b.as_mut_ptr().cast(), iov_len: b.len() }).collect();
    let mut hdrs: Vec<libc::mmsghdr> = iovs
        .iter_mut()
        .map(|iov| {
            let mut h: libc::mmsghdr = unsafe { std::mem::zeroed() };
            h.msg_hdr.msg_iov = iov;
            h.msg_hdr.msg_iovlen = 1;
            h
        })
        .collect();

    'outer: loop {
        let Some(from) = peer.filter(|_| batch > 1) else {
            let (n, from) = match sock.recv_from(&mut buf) {
                Ok(x) => x,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::hint::spin_loop();
                    continue;
                }
                Err(e) => return Err(e),
            };
            peer = Some(from);
            let (reply, stop) = rx.on_datagram(&buf[..n]);
            if let Some(r) = reply {
                sock.send_to(&r, from)?;
            }
            if stop {
                break;
            }
            continue;
        };
        {
            // All datagrams come from the one sender; reply to it.
            let flags = if spin { 0 } else { libc::MSG_WAITFORONE };
            let n = unsafe {
                libc::recvmmsg(sock.as_raw_fd(), hdrs.as_mut_ptr(), batch as u32, flags, std::ptr::null_mut())
            };
            if n < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::Interrupted {
                    std::hint::spin_loop();
                    continue;
                }
                return Err(e);
            }
            for i in 0..n as usize {
                let l = hdrs[i].msg_len as usize;
                let (reply, stop) = rx.on_datagram(&bufs[i][..l]);
                if let Some(r) = reply {
                    sock.send_to(&r, from)?;
                }
                if stop {
                    break 'outer;
                }
            }
        }
    }
    let (u1, s1) = process_cpu_us();
    rx.st.cpu_user_us = u1 - u0;
    rx.st.cpu_sys_us = s1 - s0;
    Ok(rx.st)
}

/// GRO receive loop (see `ServeOpts::gro`).
fn serve_udp_gro(sock: &std::net::UdpSocket, o: &ServeOpts) -> std::io::Result<RecvStats> {
    use std::os::fd::AsRawFd;
    sock.set_nonblocking(o.spin)?;
    set_rcvbuf(sock, 4 << 20);
    let one: libc::c_int = 1;
    let rc = unsafe {
        libc::setsockopt(sock.as_raw_fd(), libc::SOL_UDP, libc::UDP_GRO, (&one as *const libc::c_int).cast(), 4)
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let (u0, s0) = process_cpu_us();
    let mut rx = Rx { kind: o.kind, len: o.len, ack_every: o.ack_every.max(1) as u64, st: RecvStats::default(), next: None, bad_since_ack: false };
    let mut buf = vec![0u8; 1 << 16];
    let mut cbuf = [0u8; 128];
    let fd = sock.as_raw_fd();
    'outer: loop {
        let mut name: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        let mut iov = libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: buf.len() };
        let mut mh: libc::msghdr = unsafe { std::mem::zeroed() };
        mh.msg_name = (&mut name as *mut libc::sockaddr_in).cast();
        mh.msg_namelen = std::mem::size_of::<libc::sockaddr_in>() as u32;
        mh.msg_iov = &mut iov;
        mh.msg_iovlen = 1;
        mh.msg_control = cbuf.as_mut_ptr().cast();
        mh.msg_controllen = cbuf.len();
        let n = unsafe { libc::recvmsg(fd, &mut mh, 0) };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted) {
                std::hint::spin_loop();
                continue;
            }
            return Err(e);
        }
        let n = n as usize;
        // Segment size of a coalesced (GRO) packet; absent = one datagram.
        let mut seg = n;
        unsafe {
            let mut c = libc::CMSG_FIRSTHDR(&mh);
            while !c.is_null() {
                if (*c).cmsg_level == libc::SOL_UDP && (*c).cmsg_type == libc::UDP_GRO {
                    seg = std::ptr::read_unaligned(libc::CMSG_DATA(c) as *const libc::c_int) as usize;
                }
                c = libc::CMSG_NXTHDR(&mh, c);
            }
        }
        let from = std::net::SocketAddr::from((
            std::net::Ipv4Addr::from(u32::from_be(name.sin_addr.s_addr)),
            u16::from_be(name.sin_port),
        ));
        let mut last = None;
        for d in buf[..n].chunks(seg.max(1)) {
            let (reply, stop) = rx.on_datagram(d);
            if stop {
                sock.send_to(&reply.unwrap(), from)?;
                break 'outer;
            }
            last = reply.or(last); // cumulative ACK: the latest one suffices
        }
        if let Some(r) = last {
            sock.send_to(&r, from)?;
        }
    }
    let (u1, s1) = process_cpu_us();
    rx.st.cpu_user_us = u1 - u0;
    rx.st.cpu_sys_us = s1 - s0;
    Ok(rx.st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_roundtrip_and_corruption() {
        let mut b = vec![0u8; 256];
        fill_request(&mut b, 42);
        assert_eq!(check_request(&b, 256), (Some(42), Status::Ok));
        b[100] ^= 1;
        assert_eq!(check_request(&b, 256).1, Status::Corrupt);
        b.fill(POISON);
        assert_eq!(check_request(&b, 256).1, Status::Poison);
        assert_eq!(check_request(&b[..4], 256).1, Status::BadLen);
    }

    #[test]
    fn checksum_is_positional_and_pads_tail() {
        assert_eq!(checksum(&[1, 0, 0, 0, 0, 0, 0, 0, 1]), 1 + 3);
        assert_ne!(checksum(&[1, 2]), checksum(&[2, 1]));
    }

    #[test]
    fn gen_roundtrip_and_detection() {
        for len in [16usize, 64, 250, 256, 1400] {
            let mut b = vec![0u8; len];
            fill_gen(&mut b, 77);
            assert_eq!(check_gen(&b, len), (Some(77), Status::Ok), "len {len}");
            b[len - 1] ^= 0x80;
            assert_eq!(check_gen(&b, len).1, Status::Corrupt);
        }
        // known value pins the generator (the GPU must produce the same)
        assert_eq!(gen_word(0, 1), splitmix64(1));
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
    }

    #[test]
    fn stats_line_roundtrip() {
        let s = RecvStats { rx: 5, ok: 4, corrupt: 1, cpu_user_us: 30, ..Default::default() };
        assert_eq!(RecvStats::parse(&s.to_string()), Some(s));
    }

    #[test]
    fn response_roundtrip() {
        let r = encode_response(7, Status::Corrupt, 9);
        assert_eq!(decode_response(&r), Some((7, 2, 9)));
    }
}
