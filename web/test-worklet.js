// Capture worklet for the test page: mic -> 24 kHz mono -> 80 ms frames
// (1920 samples). Posts per-frame level + timing stats to the main thread.
// Audio samples themselves are NOT posted — only RMS/peak numbers — so
// nothing but levels ever leaves the audio thread, and nothing leaves
// the device at all.
const FRAME = 1920;
const RATE = 24000;

class TestCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.fill = 0;
    this.sumSq = 0;
    this.peak = 0;
    this.frameIndex = 0;
    this.phase = 0;
    this.prev = 0;
  }
  push(sample) {
    this.sumSq += sample * sample;
    const a = Math.abs(sample);
    if (a > this.peak) this.peak = a;
    if (++this.fill === FRAME) {
      this.port.postMessage({
        type: 'frame',
        index: this.frameIndex++,
        rms: Math.sqrt(this.sumSq / FRAME),
        peak: this.peak,
        // currentTime is the AudioContext clock (seconds).
        t: currentTime,
      });
      this.fill = 0;
      this.sumSq = 0;
      this.peak = 0;
    }
  }
  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch) return true;
    if (sampleRate === 48000) {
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

registerProcessor('moshi-test-capture', TestCaptureProcessor);
