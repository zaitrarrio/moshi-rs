// moshi-rs app worker: owns the WASM engine (real Mimi codec when
// loaded + tiny synthetic brain). One frame in -> one frame out,
// with encode/engine/decode timing split measured here.
import init, { MoshiApp } from './pkg/moshi_wasm.js';

let app = null;
const ready = (async () => {
  await init();
  app = new MoshiApp();
  postMessage({ type: 'ready', status: JSON.parse(app.status()) });
})();

onmessage = async (e) => {
  const msg = e.data;
  await ready;
  try {
    if (msg.type === 'load-mimi') {
      const t0 = performance.now();
      const bytes = new Uint8Array(msg.bytes);
      if (bytes.length !== 384644900) {
        throw new Error(`checkpoint bytes ${bytes.length}, expected 384644900`);
      }
      app.load_mimi(bytes);
      postMessage({ type: 'mimi-loaded', ms: performance.now() - t0,
        status: JSON.parse(app.status()) });
    } else if (msg.type === 'load-tokenizer') {
      const t0 = performance.now();
      const bytes = new Uint8Array(msg.bytes);
      const vocab = app.load_tokenizer(bytes);
      postMessage({ type: 'tokenizer-loaded', ms: performance.now() - t0, vocab,
        status: JSON.parse(app.status()) });
    } else if (msg.type === 'sampling') {
      app.set_sampling(msg.temperature, msg.topK);
    } else if (msg.type === 'reset') {
      app.reset();
      postMessage({ type: 'reset-done', status: JSON.parse(app.status()) });
    } else if (msg.type === 'frame') {
      const pcm = new Float32Array(msg.pcm);
      let t = performance.now();
      const userTokens = app.encode_frame(pcm);
      const encMs = performance.now() - t;
      let ownTokens = userTokens, textToken = null, textPiece = null, engMs = 0;
      if (msg.mode === 'tiny') {
        t = performance.now();
        ownTokens = app.tiny_step(userTokens);
        engMs = performance.now() - t;
        textToken = app.last_text_token();
        // Detokenized piece when the tokenizer is loaded, else null
        // and the UI falls back to token ids. Tiny-engine tokens are
        // synthetic, so pieces are gibberish until the 7B runs.
        textPiece = app.tokenizer_loaded() ? app.last_text_piece() : null;
      }
      t = performance.now();
      const out = app.decode_frame(ownTokens);
      const decMs = performance.now() - t;
      let sum = 0;
      for (const x of out) sum += x * x;
      postMessage({
        type: 'frame-result', seq: msg.seq, mode: msg.mode,
        pcm: out.buffer, userTokens: [...userTokens], ownTokens: [...ownTokens],
        textToken, textPiece, encMs, engMs, decMs,
        totalMs: encMs + engMs + decMs,
        outRms: Math.sqrt(sum / out.length),
        codec: app.codec_name(),
      }, [out.buffer]);
    }
  } catch (err) {
    postMessage({ type: 'error', message: String(err?.message || err), for: msg.type });
  }
};
