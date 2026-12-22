//! End-to-end smoke: spawn server (tiny synthetic engine, temp model
//! dir), health/ready, WS handshake + frames, busy rejection, drain.
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

fn http(port: u16, req: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut buf = String::new();
    let _ = s.read_to_string(&mut buf);
    buf
}

#[test]
fn server_smoke_tiny() {
    let port = 18998u16;
    let dir = std::env::temp_dir().join("moshi-server-smoke-models");
    std::fs::create_dir_all(&dir).unwrap();
    std::env::set_var("AUTH_TOKEN", "test-token");
    let cfg = moshi_server::Config {
        port,
        model_dir: dir.clone(),
        max_session_secs: 30,
        auth_token: "test-token".into(),
        backend: moshi_server::Backend::Cpu,
        kv_window: None,
        kv_storage: "f16".into(),
        seed: 7,
        weights: moshi_server::WeightsKind::Q8,
        shard_dir: dir.join("shards"),
        shard_verify_sha256: true,
        pipeline: true,
        mimi_gpu: false,
        style_dir: None,
        expressive_weights: false,
        text_temp: None,
        audio_temp: None,
        text_topk: None,
        audio_topk: None,
    };
    std::thread::spawn(move || {
        let _ = moshi_server::serve(cfg);
    });
    // Wait for readiness.
    let mut ready = String::new();
    for _ in 0..100 {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let _ = s.write_all(b"GET /readyz HTTP/1.1\r\nHost: x\r\n\r\n");
            let _ = s.read_to_string(&mut ready);
            if ready.contains("200") {
                break;
            }
            ready.clear();
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(ready.contains("200"), "readyz: {ready}");
    assert!(http(port, "GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n").contains("200"));
    // Unauthed WS rejected.
    let r = http(
        port,
        "GET /api/chat HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
    );
    assert!(r.contains("401"), "{r}");
    // Authed WS: handshake, hello, send 3 PCM frames, get replies.
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(b"GET /api/chat?token=test-token HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n").unwrap();
    let mut reader = std::io::BufReader::new(s.try_clone().unwrap());
    use std::io::BufRead;
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("101"), "{line}");
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        if line.trim().is_empty() {
            break;
        }
    }
    // Hello text frame.
    let hello = moshi_server::ws::read_frame(&mut reader).unwrap().unwrap();
    assert_eq!(hello.opcode, moshi_server::ws::OP_TEXT);
    let hello = String::from_utf8(hello.payload).unwrap();
    assert!(hello.contains("tiny-synthetic-not-speech"), "{hello}");
    // Second concurrent session rejected busy.
    let r = http(
        port,
        "GET /api/chat?token=test-token HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
    );
    assert!(r.contains("409"), "{r}");
    for _ in 0..3 {
        // Masked client binary frame, 1920 PCM16 zeros.
        let payload = vec![0u8; 3840];
        let mut wire = vec![0x82u8, 0x80 | 127];
        wire.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        wire.extend_from_slice(&[1, 2, 3, 4]);
        wire.extend(
            payload
                .iter()
                .enumerate()
                .map(|(i, b)| b ^ [1u8, 2, 3, 4][i % 4]),
        );
        s.write_all(&wire).unwrap();
        // Reply may be preceded by a text event; read until binary.
        loop {
            let f = moshi_server::ws::read_frame(&mut reader).unwrap().unwrap();
            if f.opcode == moshi_server::ws::OP_BINARY {
                assert_eq!(f.payload.len(), 3840);
                break;
            }
        }
    }
    // Drain via admin (loopback), then close.
    let r = http(
        port,
        "POST /admin/drain HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n",
    );
    assert!(r.contains("200"), "{r}");
    let m = http(port, "GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(m.contains("moshi_frames_in_total 3"), "{m}");
    drop(s);
}

fn masked_frame(opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mut wire = vec![0x80 | opcode];
    if payload.len() < 126 {
        wire.push(0x80 | payload.len() as u8);
    } else {
        wire.push(0x80 | 126);
        wire.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    }
    wire.extend_from_slice(&[1, 2, 3, 4]);
    wire.extend(
        payload
            .iter()
            .enumerate()
            .map(|(i, b)| b ^ [1u8, 2, 3, 4][i % 4]),
    );
    wire
}

fn ws_connect(port: u16, path: &str) -> (TcpStream, std::io::BufReader<TcpStream>) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(
        format!(
            "GET {path} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        .as_bytes(),
    )
    .unwrap();
    let mut reader = std::io::BufReader::new(s.try_clone().unwrap());
    use std::io::BufRead;
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains("101"), "{line}");
    loop {
        line.clear();
        reader.read_line(&mut line).unwrap();
        if line.trim().is_empty() {
            break;
        }
    }
    (s, reader)
}

fn read_text_event(reader: &mut std::io::BufReader<TcpStream>) -> String {
    loop {
        let f = moshi_server::ws::read_frame(reader).unwrap().unwrap();
        if f.opcode == moshi_server::ws::OP_TEXT {
            return String::from_utf8(f.payload).unwrap();
        }
    }
}

/// Style API end-to-end on the tiny synthetic engine (plumbing
/// only, labelled): styled session hello reports pinned prefix,
/// audio flows, mid-session switch acks with repin, bad switch
/// errors without ending the session, invalid style query is 400.
#[test]
fn server_style_session_tiny() {
    let port = 18999u16;
    let dir = std::env::temp_dir().join("moshi-server-style-models");
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = moshi_server::Config {
        port,
        model_dir: dir,
        max_session_secs: 30,
        auth_token: "test-token".into(),
        backend: moshi_server::Backend::Cpu,
        kv_window: None,
        kv_storage: "f16".into(),
        seed: 7,
        weights: moshi_server::WeightsKind::Q8,
        shard_dir: std::env::temp_dir().join("moshi-server-style-shards"),
        shard_verify_sha256: true,
        pipeline: true,
        mimi_gpu: false,
        style_dir: None,
        expressive_weights: false,
        text_temp: None,
        audio_temp: None,
        text_topk: None,
        audio_topk: None,
    };
    std::thread::spawn(move || {
        let _ = moshi_server::serve(cfg);
    });
    let mut ready = String::new();
    for _ in 0..100 {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let _ = s.write_all(b"GET /readyz HTTP/1.1\r\nHost: x\r\n\r\n");
            let _ = s.read_to_string(&mut ready);
            if ready.contains("200") {
                break;
            }
            ready.clear();
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(ready.contains("200"), "readyz: {ready}");

    // Invalid style / language rejected before upgrade.
    for path in [
        "/api/chat?token=test-token&style=nope",
        "/api/chat?token=test-token&style=cheerful&language=es",
        "/api/chat?token=test-token&intensity=2",
    ] {
        let r = http(
            port,
            &format!(
                "GET {path} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
            ),
        );
        assert!(r.contains("400"), "{path}: {r}");
    }

    let (mut s, mut reader) = ws_connect(
        port,
        "/api/chat?token=test-token&style=cheerful&intensity=2&language=en",
    );
    let hello = read_text_event(&mut reader);
    assert!(hello.contains("\"style\":\"cheerful\""), "{hello}");
    assert!(hello.contains("\"intensity\":2"), "{hello}");
    assert!(hello.contains("\"pinned_frames\":"), "{hello}");
    assert!(!hello.contains("\"pinned_frames\":0"), "{hello}");
    assert!(hello.contains("synthetic-tiny"), "{hello}");
    assert!(hello.contains("plumbing only"), "{hello}");
    // Top-level gate for clients (test page pickers): stock/tiny
    // weights must never read as expressive, styled or not.
    assert!(hello.contains("\"expressive_weights\":false"), "{hello}");
    assert!(hello.contains("\"conditioning\":"), "{hello}");

    // Audio flows after prefill.
    s.write_all(&masked_frame(0x2, &vec![0u8; 3840])).unwrap();
    loop {
        let f = moshi_server::ws::read_frame(&mut reader).unwrap().unwrap();
        if f.opcode == moshi_server::ws::OP_BINARY {
            assert_eq!(f.payload.len(), 3840);
            break;
        }
    }

    // Mid-session switch: ack with same pinned length, repinned.
    s.write_all(&masked_frame(
        0x1,
        br#"{"type":"style_switch","style":"empathetic","intensity":3,"language":"en"}"#,
    ))
    .unwrap();
    let ack = read_text_event(&mut reader);
    assert!(ack.contains("\"type\":\"style_switch_ack\""), "{ack}");
    assert!(ack.contains("\"style\":\"empathetic\""), "{ack}");
    assert!(ack.contains("\"intensity\":3"), "{ack}");

    // Bad switch: style_error, session continues.
    s.write_all(&masked_frame(
        0x1,
        br#"{"type":"style_switch","style":"nope"}"#,
    ))
    .unwrap();
    let err = read_text_event(&mut reader);
    assert!(err.contains("\"type\":\"style_error\""), "{err}");
    s.write_all(&masked_frame(0x2, &vec![0u8; 3840])).unwrap();
    loop {
        let f = moshi_server::ws::read_frame(&mut reader).unwrap().unwrap();
        if f.opcode == moshi_server::ws::OP_BINARY {
            break;
        }
    }

    let m = http(port, "GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n");
    assert!(m.contains("moshi_style_sessions_total 1"), "{m}");
    assert!(m.contains("moshi_style_switches_total 1"), "{m}");
    // 3 bad queries + 1 bad switch.
    assert!(m.contains("moshi_style_errors_total 4"), "{m}");
    drop(s);
}
