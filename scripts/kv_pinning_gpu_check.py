#!/usr/bin/env python3
"""CUDA KV-pinning GPU check: >240 s styled session past ring wrap.

HANDOFF SCRIPT — ready to run on the expressive deploy pod, NOT run
in the prep track (no GPU spend there). Stdlib only.

What it proves (machine-checked):
  * hello reports expressive_weights=true and a pinned prefix
    (pinned_frames > 0) for the styled session;
  * paced frames (80 ms) keep flowing past the 3001-frame ring wrap
    (>240 s of dialogue): received/sent counts, drops, per-frame
    latency p50/p95 in the wrap window;
  * a mid-session style_switch AFTER wrap acks with the SAME
    pinned_frames (repin), and audio/text keep flowing after it.

What it does NOT prove: that the voice still sounds like the style
after wrap / after switch. That is the listening gate — the script
saves output.wav + monologue text + window RMS so a human (or ASR /
style classifier) can judge pre-wrap vs post-wrap vs post-switch
segments. Style persistence is reported as "judge from wav", never
auto-claimed.

Usage (on/against the deploy pod):
  scripts/kv_pinning_gpu_check.py \
      --url wss://<pod>-8998.proxy.runpod.net/api/chat \
      --token <from pod.json> \
      --style cheerful --intensity 2 \
      --switch-style empathetic --switch-intensity 3 \
      --seconds 330 --switch-at 275 \
      --input-wav prompts.wav       # 24 kHz mono PCM16, looped
      --out-dir kv-check-out

Without --input-wav it sends silence: plumbing/timing still check
out, but the model may stay silent and the persistence probe is
weak (labelled in the report). Prefer a looped wav of spoken
prompts with pauses.

TLS: wss:// via ssl with default verification. ws:// for localhost.
Exit code 0 = all machine checks pass; 2 = a check failed (report
still written); 1 = could not run.
"""
import argparse, base64, json, math, os, socket, ssl, struct, sys
import threading, time, wave
from urllib.parse import urlparse, urlencode

FRAME_SAMPLES = 1920
FRAME_BYTES = FRAME_SAMPLES * 2
RING_FRAMES = 3001  # attended cap; live history wraps past this


def ws_frame(op, payload):
    mask = os.urandom(4)
    n = len(payload)
    hdr = bytes([0x80 | op])
    if n < 126:
        hdr += bytes([0x80 | n])
    elif n < 65536:
        hdr += bytes([0x80 | 126]) + struct.pack(">H", n)
    else:
        hdr += bytes([0x80 | 127]) + struct.pack(">Q", n)
    return hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def pct(sorted_vals, q):
    if not sorted_vals:
        return None
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def rms_pcm16(data):
    if not data:
        return 0.0
    n = len(data) // 2
    vals = struct.unpack(f"<{n}h", data[: n * 2])
    return math.sqrt(sum(v * v for v in vals) / n) / 32768.0


def load_input_frames(path):
    if not path:
        return [b"\x00" * FRAME_BYTES]
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 24000, f"input wav must be 24 kHz, got {w.getframerate()}"
        assert w.getnchannels() == 1, "input wav must be mono"
        assert w.getsampwidth() == 2, "input wav must be PCM16"
        raw = w.readframes(w.getnframes())
    frames = [raw[i:i + FRAME_BYTES] for i in range(0, len(raw) - FRAME_BYTES + 1, FRAME_BYTES)]
    if not frames:
        raise SystemExit("input wav shorter than one 80 ms frame")
    return frames


class Session:
    def __init__(self, url, token, style, intensity):
        u = urlparse(url)
        self.secure = u.scheme in ("wss", "https")
        host = u.hostname
        port = u.port or (443 if self.secure else 80)
        path = u.path or "/api/chat"
        q = {"token": token, "style": style, "intensity": intensity, "language": "en"}
        raw = socket.create_connection((host, port), timeout=20)
        self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host) if self.secure else raw
        key = base64.b64encode(os.urandom(16)).decode()
        req = (f"GET {path}?{urlencode(q)} HTTP/1.1\r\nHost: {host}\r\n"
               f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        self.sock.sendall(req.encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise SystemExit("handshake closed")
            buf += chunk
        head, self.rest = buf.split(b"\r\n\r\n", 1)
        status = head.split(b"\r\n")[0].decode(errors="replace")
        if "101" not in status:
            raise SystemExit(f"handshake failed: {status}")
        self.hello = None
        self.ack = None
        self.errors = []
        self.recv_t = []        # monotonic time per audio frame, in order
        self.audio = bytearray()
        self.text = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._recv, daemon=True)

    def _recv(self):
        data = self.rest
        self.sock.settimeout(30)
        try:
            while not self.done.is_set():
                while len(data) >= 2:
                    op = data[0] & 0x0F
                    ln = data[1] & 0x7F
                    off = 2
                    if ln == 126:
                        if len(data) < 4: break
                        ln = struct.unpack(">H", data[2:4])[0]; off = 4
                    elif ln == 127:
                        if len(data) < 10: break
                        ln = struct.unpack(">Q", data[2:10])[0]; off = 10
                    if len(data) < off + ln: break
                    payload = data[off:off + ln]
                    data = data[off + ln:]
                    if op == 2:
                        self.recv_t.append(time.monotonic())
                        self.audio += payload
                    elif op == 1:
                        try:
                            ev = json.loads(payload)
                        except Exception:
                            continue
                        if ev.get("type") == "session":
                            self.hello = ev
                        elif ev.get("type") == "style_switch_ack":
                            self.ack = ev
                        elif ev.get("type") == "style_error":
                            self.errors.append(ev)
                        elif ev.get("text"):
                            self.text.append(ev["text"])
                    elif op == 8:
                        return
                chunk = self.sock.recv(65536)
                if not chunk:
                    return
                data += chunk
        except Exception as e:  # timeout / reset: report via counts
            self.errors.append({"type": "recv_error", "error": str(e)})

    def send_audio(self, frame):
        self.sock.sendall(ws_frame(0x2, frame))

    def send_switch(self, style, intensity):
        msg = json.dumps({"type": "style_switch", "style": style,
                          "intensity": intensity, "language": "en"}).encode()
        self.sock.sendall(ws_frame(0x1, msg))

    def close(self):
        self.done.set()
        try:
            self.sock.sendall(ws_frame(0x8, b""))
            self.sock.close()
        except Exception:
            pass


def window_rms(audio, start_s, end_s):
    a = int(start_s * 24000) * 2
    b = int(end_s * 24000) * 2
    return round(rms_pcm16(bytes(audio[a:b])), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", help="wss://<pod>-8998.proxy.runpod.net/api/chat")
    ap.add_argument("--token")
    ap.add_argument("--style", default="cheerful")
    ap.add_argument("--intensity", type=int, default=2)
    ap.add_argument("--switch-style", default="empathetic")
    ap.add_argument("--switch-intensity", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=330.0,
                    help="dialogue seconds to pace (must exceed 240 s ring + switch tail)")
    ap.add_argument("--switch-at", type=float, default=275.0,
                    help="second (dialogue time) to send style_switch; must be >240 (post-wrap)")
    ap.add_argument("--input-wav", help="24 kHz mono PCM16 prompts, looped; default silence (weak probe)")
    ap.add_argument("--out-dir", default="kv-check-out")
    ap.add_argument("--self-test", action="store_true", help="offline codec/math checks, no network")
    a = ap.parse_args()

    if not a.self_test and not (a.url and a.token):
        ap.error('--url and --token are required (unless --self-test)')
    if a.self_test:
        assert ws_frame(0x2, b"\x00" * FRAME_BYTES)[1] & 0x7F == 126
        assert pct([1, 2, 3, 4], 0.5) == 3
        assert rms_pcm16(b"\x00\x00" * 100) == 0.0
        assert window_rms(bytearray(FRAME_BYTES * 25), 0, 1) == 0.0
        print("self-test ok")
        return 0
    if a.seconds <= 250 or a.switch_at <= 240 or a.switch_at >= a.seconds - 20:
        raise SystemExit("need --seconds > switch-at+20 and --switch-at > 240 (post-wrap)")

    frames_in = load_input_frames(a.input_wav)
    total = int(a.seconds / 0.08)
    switch_frame = int(a.switch_at / 0.08)
    sess = Session(a.url, a.token, a.style, a.intensity)
    sess.thread.start()
    # Style prefill runs before hello; wait for it before pacing.
    t_wait = time.monotonic()
    while sess.hello is None and time.monotonic() - t_wait < 120:
        time.sleep(0.1)
    if sess.hello is None:
        raise SystemExit(f"no hello within 120 s (errors: {sess.errors})")
    hello = sess.hello
    print("hello:", json.dumps({k: hello.get(k) for k in
          ("engine", "weights", "expressive_weights", "conditioning")}),
          "style:", json.dumps(hello.get("style")), flush=True)

    send_t = []
    t0 = time.monotonic()
    for i in range(total):
        if i == switch_frame:
            sess.send_switch(a.switch_style, a.switch_intensity)
            print(f"[{i * 0.08:.0f}s] style_switch -> {a.switch_style} I{a.switch_intensity}", flush=True)
        target = t0 + i * 0.08
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        sess.send_audio(frames_in[i % len(frames_in)])
        send_t.append(time.monotonic())
        if i % 625 == 0 and i:
            print(f"[{i * 0.08:.0f}s] sent {i} recv {len(sess.recv_t)}", flush=True)
    time.sleep(3)  # drain tail
    sess.close()
    sess.thread.join(timeout=5)

    recv = sess.recv_t
    lat = sorted((recv[i] - send_t[i]) * 1000 for i in range(min(len(recv), len(send_t))))
    wrap_lat = sorted((recv[i] - send_t[i]) * 1000
                      for i in range(RING_FRAMES, min(len(recv), len(send_t))))
    style = hello.get("style") or {}
    pinned = style.get("pinned_frames") or 0
    checks = {
        "hello_expressive_weights": hello.get("expressive_weights") is True,
        "hello_pinned_frames_gt_0": pinned > 0,
        "frames_past_ring_wrap": len(recv) > RING_FRAMES,
        "recv_at_least_98pct_sent": len(recv) >= 0.98 * total,
        "switch_ack_received": sess.ack is not None,
        "switch_ack_same_pinned": bool(sess.ack) and sess.ack.get("pinned_frames") == pinned,
        "no_style_errors": not [e for e in sess.errors if e.get("type") == "style_error"],
        "audio_after_switch": len(sess.audio) > int((a.switch_at + 10) * 24000) * 2,
    }
    report = {
        "hello": hello, "ack": sess.ack, "errors": sess.errors,
        "sent_frames": total, "recv_frames": len(recv),
        "latency_ms_p50": pct(lat, 0.50), "latency_ms_p95": pct(lat, 0.95),
        "wrap_window_latency_ms_p50": pct(wrap_lat, 0.50),
        "wrap_window_latency_ms_p95": pct(wrap_lat, 0.95),
        "input": a.input_wav or "silence (weak persistence probe)",
        "output_rms_windows": {
            "pre_wrap_200_235s": window_rms(sess.audio, 200, 235),
            "post_wrap_245_270s": window_rms(sess.audio, 245, 270),
            "post_switch": window_rms(sess.audio, a.switch_at + 15, a.seconds - 5),
        },
        "monologue_chars": sum(len(t) for t in sess.text),
        "checks": checks,
        "style_persistence": "NOT auto-judged: listen to output.wav pre/post wrap + post-switch",
        "pass": all(checks.values()),
    }
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    with wave.open(os.path.join(a.out_dir, "output.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes(bytes(sess.audio))
    with open(os.path.join(a.out_dir, "monologue.txt"), "w") as f:
        f.write("".join(sess.text))
    print(json.dumps({k: report[k] for k in
          ("sent_frames", "recv_frames", "latency_ms_p50", "latency_ms_p95",
           "wrap_window_latency_ms_p95", "output_rms_windows", "checks", "pass")}, indent=1))
    print(f"wrote {a.out_dir}/report.json output.wav monologue.txt")
    return 0 if report["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
