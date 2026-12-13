// Demo shell wiring: mic (echo cancellation ON — full-duplex means the
// model hears the speakers; sts-web shipped AEC off and echoed) ->
// capture worklet -> [MessageChannel] -> inference worker ->
// [MessageChannel] -> playback worklet -> speakers.

const $ = (id) => document.getElementById(id);
let ctx, stream, worker, running = false;

worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'status') {
    $('backend').textContent = m.mode;
    $('model-status').textContent = m.engineStatus.status;
    $('weights').textContent = m.engineStatus.real_weights_loaded
      ? 'real weights loaded' : 'real 7B weights NOT loaded (tiny synthetic only)';
    if (m.config) $('config').textContent =
      `moshika target: temporal d=${m.config.moshika.temporal.d_model} ` +
      `L=${m.config.moshika.temporal.num_layers}, depth d=${m.config.moshika.depth.d_model} ` +
      `L=${m.config.moshika.depth.num_layers} · running tiny: d=${m.config.tiny.temporal.d_model}`;
  } else if (m.type === 'stats') {
    $('frames').textContent = m.frames;
    $('frame-ms').textContent =
      `avg ${m.frameMsAvg.toFixed(2)} ms · max ${m.frameMsMax.toFixed(2)} ms (budget 80 ms)`;
    $('meter').style.width = `${Math.min(100, (m.frameMsAvg / 80) * 100)}%`;
    $('text-token').textContent = m.lastTextToken ?? '—';
  }
};

async function start() {
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false, channelCount: 1 },
  });
  ctx = new AudioContext({ sampleRate: 48000, latencyHint: 'interactive' });
  await ctx.audioWorklet.addModule(new URL('./worklet.js', import.meta.url));
  const capture = new AudioWorkletNode(ctx, 'moshi-capture');
  const playback = new AudioWorkletNode(ctx, 'moshi-playback');
  ctx.createMediaStreamSource(stream).connect(capture);
  playback.connect(ctx.destination);
  // Direct worklet<->worker ports; main thread hands them over and leaves.
  const cap = new MessageChannel();
  capture.port.postMessage({ type: 'port', port: cap.port2 }, [cap.port2]);
  worker.postMessage({ type: 'capture-port', port: cap.port1 }, [cap.port1]);
  const play = new MessageChannel();
  playback.port.postMessage({ type: 'port', port: play.port2 }, [play.port2]);
  worker.postMessage({ type: 'playback-port', port: play.port1 }, [play.port1]);
  worker.postMessage({ type: 'reset-stats' });
  running = true;
  $('toggle').textContent = 'Stop';
  $('state').textContent = `running · context ${ctx.sampleRate} Hz -> 24 kHz frames · AEC on · headphones recommended`;
}

async function stop() {
  stream?.getTracks().forEach((t) => t.stop());
  await ctx?.close();
  running = false;
  $('toggle').textContent = 'Start microphone';
  $('state').textContent = 'stopped';
}

$('toggle').onclick = () => (running ? stop() : start()).catch((e) => {
  $('state').textContent = `error: ${e.message} (mic needs https or localhost)`;
});
