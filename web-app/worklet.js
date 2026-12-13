// moshi-rs app audio worklets: capture (mic -> 24 kHz 80 ms frames)
// and playback (24 kHz frames -> context rate, ring buffer).
// Audio stays on-device; frames go to the page's own worker only.
const FRAME = 1920;
const RATE = 24000;

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(FRAME);
    this.fill = 0;
    this.phase = 0;
    this.prev = 0;
    this.seq = 0;
  }
  push(sample) {
    this.buf[this.fill++] = sample;
    if (this.fill === FRAME) {
      const frame = this.buf;
      this.buf = new Float32Array(FRAME);
      this.fill = 0;
      let sum = 0, peak = 0;
      for (const x of frame) { sum += x * x; peak = Math.max(peak, Math.abs(x)); }
      this.port.postMessage(
        { type: 'frame', seq: this.seq++, pcm: frame, rms: Math.sqrt(sum / FRAME), peak, t: currentTime },
        [frame.buffer]);
    }
  }
  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch) return true;
    if (sampleRate === 48000) {
      for (let i = 0; i + 1 < ch.length; i += 2) this.push((ch[i] + ch[i + 1]) * 0.5);
    } else if (sampleRate === RATE) {
      for (const x of ch) this.push(x);
    } else {
      const step = sampleRate / RATE;
      for (let i = 0; i < ch.length; i++) {
        this.phase += 1;
        while (this.phase >= step) { this.phase -= step; this.push((this.prev + ch[i]) * 0.5); }
        this.prev = ch[i];
      }
    }
    return true;
  }
}
registerProcessor('moshi-capture', CaptureProcessor);

class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];        // Float32Array frames at 24 kHz
    this.current = null;
    this.pos = 0;           // fractional read position in current
    this.underruns = 0;
    this.played = 0;
    this.rmsAcc = 0; this.rmsN = 0;
    this.port.onmessage = (e) => {
      if (e.data.type === 'frame') {
        if (this.queue.length > 24) this.queue.shift(); // stale audio is worthless
        this.queue.push(e.data.pcm);
      } else if (e.data.type === 'flush') {
        this.queue.length = 0; this.current = null; this.pos = 0;
      }
    };
  }
  process(_inputs, outputs) {
    const out = outputs[0][0];
    const step = RATE / sampleRate;
    for (let i = 0; i < out.length; i++) {
      if (!this.current) {
        this.current = this.queue.shift() || null;
        this.pos = 0;
        if (this.current) this.played++;
        else this.underruns++;
      }
      if (this.current) {
        const idx = Math.floor(this.pos);
        const frac = this.pos - idx;
        const a = this.current[idx] || 0;
        const b = this.current[idx + 1] || 0;
        out[i] = a + (b - a) * frac;
        this.pos += step;
        if (this.pos >= FRAME) this.current = null;
      } else {
        out[i] = 0;
      }
      this.rmsAcc += out[i] * out[i];
      if (++this.rmsN >= 2400) { // ~50 ms at 48 kHz
        this.port.postMessage({ type: 'level', rms: Math.sqrt(this.rmsAcc / this.rmsN),
          queued: this.queue.length, underruns: this.underruns, played: this.played });
        this.rmsAcc = 0; this.rmsN = 0;
      }
    }
    return true;
  }
}
registerProcessor('moshi-playback', PlaybackProcessor);
