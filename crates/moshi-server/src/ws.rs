//! Minimal RFC 6455 WebSocket (server side), hand-rolled to keep the
//! server std-only: handshake accept key (SHA-1 + base64), frame
//! decode (masked client frames, fragmentation, ping/close), frame
//! encode. Not a general WS library — exactly what one duplex audio
//! session needs.

use std::io::{self, Read, Write};

pub const OP_CONT: u8 = 0x0;
pub const OP_TEXT: u8 = 0x1;
pub const OP_BINARY: u8 = 0x2;
pub const OP_CLOSE: u8 = 0x8;
pub const OP_PING: u8 = 0x9;
pub const OP_PONG: u8 = 0xa;

const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
/// Refuse absurd frames (one audio frame is 3840 B PCM16).
pub const MAX_PAYLOAD: usize = 1 << 20;

pub fn accept_key(client_key: &str) -> String {
    let mut h = Sha1::new();
    h.update(client_key.trim().as_bytes());
    h.update(GUID.as_bytes());
    base64_encode(&h.finalize())
}

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub opcode: u8,
    pub payload: Vec<u8>,
}

/// Read one complete message, reassembling fragments. Control frames
/// are returned as-is (caller answers ping/close).
pub fn read_frame(r: &mut impl Read) -> io::Result<Option<Frame>> {
    let mut assembled: Vec<u8> = Vec::new();
    let mut msg_opcode: Option<u8> = None;
    loop {
        let mut hdr = [0u8; 2];
        match r.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let fin = hdr[0] & 0x80 != 0;
        let opcode = hdr[0] & 0x0f;
        let masked = hdr[1] & 0x80 != 0;
        let mut len = (hdr[1] & 0x7f) as u64;
        if len == 126 {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            len = u16::from_be_bytes(b) as u64;
        } else if len == 127 {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            len = u64::from_be_bytes(b);
        }
        if len as usize > MAX_PAYLOAD {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ws frame too large",
            ));
        }
        let mut mask = [0u8; 4];
        if masked {
            r.read_exact(&mut mask)?;
        }
        let mut payload = vec![0u8; len as usize];
        r.read_exact(&mut payload)?;
        if masked {
            for (i, b) in payload.iter_mut().enumerate() {
                *b ^= mask[i % 4];
            }
        }
        if opcode >= 0x8 {
            return Ok(Some(Frame { opcode, payload }));
        }
        if opcode != OP_CONT {
            msg_opcode = Some(opcode);
        }
        assembled.extend_from_slice(&payload);
        if assembled.len() > MAX_PAYLOAD {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ws message too large",
            ));
        }
        if fin {
            return Ok(Some(Frame {
                opcode: msg_opcode.unwrap_or(OP_BINARY),
                payload: assembled,
            }));
        }
    }
}

pub fn write_frame(w: &mut impl Write, opcode: u8, payload: &[u8]) -> io::Result<()> {
    // Header + payload in ONE write: a separate tiny header write
    // interacts with Nagle/delayed-ACK and WS proxy buffering
    // (RunPod/Cloudflare downstream delivered audio in ~1 s
    // bursts and some clients stalled mid-session, 2026-12-23;
    // server metrics showed frames_out ~98.8% throughout).
    let len = payload.len();
    let mut buf = Vec::with_capacity(len + 10);
    buf.push(0x80 | opcode);
    if len < 126 {
        buf.push(len as u8);
    } else if len <= 0xffff {
        buf.push(126);
        buf.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        buf.push(127);
        buf.extend_from_slice(&(len as u64).to_be_bytes());
    }
    buf.extend_from_slice(payload);
    w.write_all(&buf)?;
    w.flush()
}

// --- SHA-1 (FIPS 180-1), handshake only ---------------------------
struct Sha1 {
    h: [u32; 5],
    buf: Vec<u8>,
    total: u64,
}
impl Sha1 {
    fn new() -> Self {
        Self {
            h: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0],
            buf: Vec::new(),
            total: 0,
        }
    }
    fn update(&mut self, data: &[u8]) {
        self.total += data.len() as u64;
        self.buf.extend_from_slice(data);
        while self.buf.len() >= 64 {
            let block: Vec<u8> = self.buf.drain(..64).collect();
            self.compress(&block);
        }
    }
    fn compress(&mut self, block: &[u8]) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) =
            (self.h[0], self.h[1], self.h[2], self.h[3], self.h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5a827999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6),
            };
            let tmp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = tmp;
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
    }
    fn finalize(mut self) -> [u8; 20] {
        let bitlen = self.total * 8;
        self.update(&[0x80]);
        while self.buf.len() != 56 {
            // update() drains full blocks; loop until padding aligns.
            let before = self.total;
            self.update(&[0]);
            if self.total == before {
                break;
            }
            if self.buf.len() == 56 {
                break;
            }
        }
        // Append length without counting it in total semantics:
        self.buf.extend_from_slice(&bitlen.to_be_bytes());
        while self.buf.len() >= 64 {
            let block: Vec<u8> = self.buf.drain(..64).collect();
            self.compress(&block);
        }
        let mut out = [0u8; 20];
        for (i, h) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&h.to_be_bytes());
        }
        out
    }
}

pub fn base64_encode(data: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        out.push(T[(b[0] >> 2) as usize] as char);
        out.push(T[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 {
            T[(((b[1] & 0xf) << 2) | (b[2] >> 6)) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[(b[2] & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn rfc6455_accept_key_vector() {
        // RFC 6455 §1.3 example.
        assert_eq!(
            accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn masked_frame_roundtrip_and_fragmentation() {
        // Client masked text "Hi" + fragmented binary.
        let mut wire = vec![0x81, 0x82, 1, 2, 3, 4, b'H' ^ 1, b'i' ^ 2];
        wire.extend_from_slice(&[0x02, 0x83, 9, 9, 9, 9, 1 ^ 9, 2 ^ 9, 3 ^ 9]);
        wire.extend_from_slice(&[0x80, 0x81, 9, 9, 9, 9, 4 ^ 9]);
        let mut cur = Cursor::new(wire);
        let f = read_frame(&mut cur).unwrap().unwrap();
        assert_eq!(
            (f.opcode, f.payload.as_slice()),
            (OP_TEXT, b"Hi".as_slice())
        );
        let f = read_frame(&mut cur).unwrap().unwrap();
        assert_eq!(f.payload, vec![1, 2, 3, 4]);
        assert!(read_frame(&mut cur).unwrap().is_none());
    }

    #[test]
    fn write_frame_is_one_write() {
        // Regression (2026-12-23 stall): header and payload must
        // leave in a single write, not a tiny header segment
        // followed by the payload.
        struct CountWrites {
            writes: usize,
            buf: Vec<u8>,
        }
        impl Write for CountWrites {
            fn write(&mut self, b: &[u8]) -> io::Result<usize> {
                self.writes += 1;
                self.buf.extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut w = CountWrites {
            writes: 0,
            buf: Vec::new(),
        };
        write_frame(&mut w, OP_BINARY, &[7u8; 3840]).unwrap();
        assert_eq!(w.writes, 1);
        assert_eq!(w.buf.len(), 3844);
    }

    #[test]
    fn write_then_read_unmasked() {
        let mut buf = Vec::new();
        write_frame(&mut buf, OP_BINARY, &[7u8; 300]).unwrap();
        let f = read_frame(&mut Cursor::new(buf)).unwrap().unwrap();
        assert_eq!(f.payload.len(), 300);
    }
}
