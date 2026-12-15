#!/usr/bin/env python3
"""Sustained paced e2e client for moshi-server.

Sends PCM frames paced at 80 ms, records per-frame send time and
audio-frame receive time (audio frame i answers input frame i),
and reports latency percentiles for frames >= --measure-from
(default 3000 = full KV ring), drop count, and output period.
Prefill to the ring is just the first --measure-from paced frames
(3000 frames = 240 s); drop policy means unpaced burst prefill
would be dropped server-side and never advance position.
"""
import argparse, base64, json, os, socket, struct, sys, threading, time

def ws_frame(op, payload):
    mask = os.urandom(4); n = len(payload)
    hdr = bytes([0x80 | op])
    if n < 126: hdr += bytes([0x80 | n])
    elif n < 65536: hdr += bytes([0x80 | 126]) + struct.pack('>H', n)
    else: hdr += bytes([0x80 | 127]) + struct.pack('>Q', n)
    return hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))

def pct(sorted_vals, q):
    if not sorted_vals: return None
    i = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[i]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8998)
    ap.add_argument('--token', default='verify')
    ap.add_argument('--frames', type=int, default=3500)
    ap.add_argument('--measure-from', type=int, default=3000)
    ap.add_argument('--pace-ms', type=float, default=80.0)
    args = ap.parse_args()

    s = socket.create_connection((args.host, args.port), timeout=15)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall((f"GET /api/chat?token={args.token} HTTP/1.1\r\nHost: x\r\n"
               f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    buf = b''
    while b'\r\n\r\n' not in buf:
        chunk = s.recv(4096)
        if not chunk: raise SystemExit('handshake closed')
        buf += chunk
    head, rest = buf.split(b'\r\n\r\n', 1)
    print('handshake:', head.split(b'\r\n')[0].decode(), flush=True)

    send_t = [None] * args.frames
    recv_t = []          # audio frame receive times, in order
    text_events = 0
    hello = None
    done = threading.Event()

    def receiver():
        nonlocal text_events, hello
        data = rest
        s.settimeout(30)
        try:
            while not done.is_set():
                while len(data) >= 2:
                    op = data[0] & 0x0f; ln = data[1] & 0x7f; off = 2
                    if ln == 126:
                        if len(data) < 4: break
                        ln = struct.unpack('>H', data[2:4])[0]; off = 4
                    elif ln == 127:
                        if len(data) < 10: break
                        ln = struct.unpack('>Q', data[2:10])[0]; off = 10
                    if len(data) < off + ln: break
                    payload = data[off:off + ln]; data = data[off + ln:]
                    if op == 2:
                        recv_t.append(time.monotonic())
                    elif op == 1:
                        text_events += 1
                        try:
                            ev = json.loads(payload)
                            if ev.get('type') == 'session': hello = ev
                        except Exception: pass
                    elif op == 8:
                        return
                chunk = s.recv(65536)
                if not chunk: return
                data += chunk
        except (socket.timeout, ConnectionError, OSError):
            return

    rx = threading.Thread(target=receiver, daemon=True)
    rx.start()

    # Deterministic non-silent input: 220 Hz sine, PCM16.
    import math
    pcm = b''.join(struct.pack('<h', int(8000 * math.sin(2 * math.pi * 220 * i / 24000)))
                   for i in range(1920))
    frame = ws_frame(2, pcm)
    pace = args.pace_ms / 1000.0
    t_start = time.monotonic() + 0.5
    for i in range(args.frames):
        target = t_start + i * pace
        delay = target - time.monotonic()
        if delay > 0: time.sleep(delay)
        send_t[i] = time.monotonic()
        s.sendall(frame)
        if i % 500 == 0:
            print(f"sent {i} recv {len(recv_t)}", flush=True)
    # Drain: wait for remaining audio (up to 10 s).
    deadline = time.monotonic() + 10
    while len(recv_t) < args.frames and time.monotonic() < deadline:
        time.sleep(0.05)
    done.set()
    try: s.close()
    except OSError: pass

    n_recv = len(recv_t)
    lat_all = [(recv_t[i] - send_t[i]) * 1000 for i in range(min(n_recv, args.frames))]
    lat = sorted(lat_all[args.measure_from:])
    periods = sorted((recv_t[i] - recv_t[i - 1]) * 1000
                     for i in range(max(1, args.measure_from), n_recv))
    out = {
        'hello': hello,
        'sent': args.frames,
        'audio_recv': n_recv,
        'dropped_or_missing': args.frames - n_recv,
        'text_events': text_events,
        'measure_from': args.measure_from,
        'latency_ms': {
            'n': len(lat),
            'p50': pct(lat, 0.50), 'p95': pct(lat, 0.95),
            'max': lat[-1] if lat else None,
            'mean': sum(lat) / len(lat) if lat else None,
        },
        'output_period_ms': {
            'p50': pct(periods, 0.50), 'p95': pct(periods, 0.95),
            'max': periods[-1] if periods else None,
        },
        'latency_first500_ms_p95': pct(sorted(lat_all[:500]), 0.95),
    }
    print('E2E_RESULT ' + json.dumps(out))
    return 0

if __name__ == '__main__':
    sys.exit(main())
