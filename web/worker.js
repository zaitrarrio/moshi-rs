// Inference worker: owns the engine, receives 80 ms mic frames directly
// from the capture worklet over a MessageChannel port, posts reply frames
// directly to the playback worklet over another. Main thread only gets
// status/stats — audio never transits it.
//
// Engine: the moshi-wasm pkg (wasm-pack output in ./pkg/) when present.
// That engine is the TINY SYNTHETIC config — real 7B weights are not
// loaded in v0.1 and status() says so. If ./pkg/ is missing (demo served
// without building wasm), falls back to clearly-labelled silence so the
// plumbing can still be exercised; the status panel shows which is live.

const FRAME = 1920;
let engine = null; // { push_frame, last_text_token, status } from wasm
let mode = 'starting';
let playbackPort = null;
let frames = 0;
let msTotal = 0;
let msMax = 0;

async function initEngine() {
  try {
    const pkg = await import('./pkg/moshi_wasm.js');
    await pkg.default();
    engine = new pkg.MoshiEngine();
    mode = 'wasm-tiny-synthetic';
    postMessage({ type: 'status', mode, engineStatus: JSON.parse(engine.status()),
                  config: JSON.parse(engine.config_info()) });
  } catch (e) {
    mode = 'js-silence-fallback';
    postMessage({ type: 'status', mode,
      engineStatus: { model: 'none', real_weights_loaded: false,
        status: `moshi-wasm pkg not found (${e.message}); JS silence fallback — build with wasm-pack, see web/README.md` } });
  }
}

function onMicFrame(frame) {
  const t0 = performance.now();
  let out;
  if (engine) {
    out = engine.push_frame(frame);
  } else {
    out = new Float32Array(FRAME); // labelled silence fallback
  }
  const ms = performance.now() - t0;
  frames++;
  msTotal += ms;
  msMax = Math.max(msMax, ms);
  playbackPort?.postMessage(out, [out.buffer]);
  if (frames % 6 === 0) { // ~2 stats/s to main thread
    postMessage({ type: 'stats', frames, frameMsAvg: msTotal / frames, frameMsMax: msMax,
                  lastTextToken: engine ? engine.last_text_token() : null });
  }
}

onmessage = (e) => {
  const { type, port } = e.data;
  if (type === 'capture-port') port.onmessage = (m) => onMicFrame(m.data);
  else if (type === 'playback-port') playbackPort = port;
  else if (type === 'reset-stats') { frames = 0; msTotal = 0; msMax = 0; }
};

initEngine();
