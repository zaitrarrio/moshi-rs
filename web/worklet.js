// AudioWorklet processors: capture (mic -> 24 kHz frames) and playback
// (frames -> speakers), each with a direct MessageChannel port to the
// inference worker so audio never transits the main thread (sts-web lesson).
//
// Frame contract: 24 kHz mono, 1920 samples = 80 ms, 12.5 frames/s.
// The AudioContext runs at the device rate (usually 48 kHz); capture
// downsamples by pair-averaging (48k->24k) or linear interpolation for
// other rates, playback upsamples the same way in reverse.

const FRAME = 1920; // samples at 24 kHz
const RATE = 24000;

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.port.onmessage = (e) => {
      if (e.data.type === 'port') this.out = e.data.port; // -> worker
    };
    this.buf = new Float32Array(FRAME);
    this.fill = 0;
    this.phase = 0; // fractional read position for non-48k rates
    this.prev = 0;
  }
  push(sample) {
    this.buf[this.fill++] = sample;
    if (this.fill === FRAME) {
      if (this.out) this.out.postMessage(this.buf.slice(), []);
      this.fill = 0;
    }
  }
  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch) return true;
    if (sampleRate === 48000) {
      // Pair-average: cheap anti-aliasing for exact 2:1.
      for (let i = 0; i + 1 < ch.length; i += 2) this.push((ch[i] + ch[i + 1]) * 0.5);
    } else {
      const step = sampleRate / RATE;
      for (let i = 0; i < ch.length; i++) {
        this.phase += 1;
        while (this.phase >= step) {
          this.phase -= step;
          this.push((this.prev + ch[i]) * 0.5);
        }
        this.prev = ch[i];
      }
    }
    return true;
  }
}

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // 4 s ring at 24 kHz; silence on underrun, drop-oldest on overrun.
    this.ring = new Float32Array(RATE * 4);
    this.read = 0;
    this.write = 0;
    this.queued = 0;
    this.phase = 0;
    this.current = 0;
    this.next = 0;
    this.port.onmessage = (e) => {
      if (e.data.type === 'port') {
        e.data.port.onmessage = (m) => this.enqueue(m.data);
      } else if (e.data.type === 'flush') {
        this.read = this.write = this.queued = 0;
      }
    };
  }
  enqueue(frame) {
    for (let i = 0; i < frame.length; i++) {
      this.ring[this.write] = frame[i];
      this.write = (this.write + 1) % this.ring.length;
      if (this.queued < this.ring.length) this.queued++;
      else this.read = (this.read + 1) % this.ring.length; // drop oldest
    }
  }
  nextSample() {
    if (this.queued === 0) return 0;
    const s = this.ring[this.read];
    this.read = (this.read + 1) % this.ring.length;
    this.queued--;
    return s;
  }
  process(_inputs, outputs) {
    const ch = outputs[0][0];
    const step = RATE / sampleRate; // 0.5 at 48 kHz
    for (let i = 0; i < ch.length; i++) {
      this.phase += step;
      while (this.phase >= 1) {
        this.phase -= 1;
        this.current = this.next;
        this.next = this.nextSample();
      }
      ch[i] = this.current + (this.next - this.current) * this.phase;
    }
    // Mono to every output channel.
    for (let c = 1; c < outputs[0].length; c++) outputs[0][c].set(ch);
    return true;
  }
}

registerProcessor('moshi-capture', CaptureProcessor);
registerProcessor('moshi-playback', PlaybackProcessor);
