// moshi-rs conversation app: mic -> worker (Mimi + tiny brain) -> speaker,
// plus a capability-gated Moshi 7B mode. Backpressure: at most 2 frames
// queued; older frames are dropped and counted, lag is shown. Codec CPU
// cost exceeds the 80 ms budget on most hardware today — the UI says so
// instead of hiding it.
//
// 7B topology: worker.js (loopback/tiny) only does encode->tiny/loopback
// ->decode atomically and exposes no encode-only/decode-only/detokenize
// message, so the 7B path runs in a second, inline module worker spawned
// from this file. That worker owns its own MoshiApp (Mimi encode/decode,
// second codec instance — desktop-class memory is already assumed) and
// the Track 1 Moshi7B GPU engine:
//   moshi7b_capability() -> Promise<string> JSON
//     {supported, reason, maxBufferSize, maxStorageBufferBindingSize, adapter}
//   class Moshi7B { constructor; async init(manifestJson);
//     async add_shard(index, Uint8Array); ready();
//     async step(Uint32Array[8]) -> Uint32Array [text, audio0..7];
//     last_step_ms(); resident_bytes(); reset() }
// Everything is defensive: a WASM build without those exports, an
// unpublished shard manifest (404), or an unsupported adapter leaves 7B
// disabled with the exact reason. No fake enable, ever.
import {
  MIMI, mimiCached, fetchMimi, clearWeights, storageInfo,
  tokenizerCached, fetchTokenizer, MOSHI_Q4K, moshiShardsCachedCount,
  fetchMoshiShards, fetchShardManifest, fetchInitManifestJson,
  parseCapability, sevenBGate, formatBytes, createDetokenizer,
} from './weights.js';

const $ = (id) => document.getElementById(id);
const stateEl = $('state'), talkBtn = $('talk');

let mode = 'loopback';
let worker = null, workerReady = false, mimiLoaded = false;
let audioCtx = null, micStream = null, captureNode = null, playNode = null;
let running = false, startedAt = 0, timerInt = null;
let inFlight = false;
const queue = [];           // captured frames awaiting worker
let captured = 0, processed = 0, dropped = 0, underruns = 0;
let micRms = 0, outRms = 0, bargeFrames = 0, bargeMarks = new Set();
const waveHist = new Array(160).fill(0);
const trace = [];           // {enc, eng, dec, barge}
let transcriptStarted = false;
let tokenizerLoaded = false;
// --- 7B state ---
let capability = null;            // parseCapability() result, null = checking
let manifestState = 'checking';   // checking | published | unpublished | error
let shardManifest = null;         // parseShardManifest() result when published
let manifestReason = '';
let shardsState = 'not-downloaded'; // not-downloaded | downloading | loaded | error
let shardsCached = 0;
let sevenBWorker = null;
let sevenBWaiters = new Map();    // type -> {resolve, reject}
let residentBytes = null;
let detokenizer = null;           // JS mirror, for 7B inner monologue
const PHONE_COPY = 'desktop Chrome/Edge with discrete/Apple-Silicon GPU target; phone likely cannot hold ~6.1GB GPU resident';

function setState(text, cls = '') {
  stateEl.textContent = text;
  stateEl.className = cls;
}

// ---------- worker ----------
function startWorker() {
  worker = new Worker('worker.js', { type: 'module' });
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'ready') {
      workerReady = true;
      talkBtn.disabled = false;
      setState('ready — pick a mode and talk');
      $('st-codec').textContent = m.status.codec;
      refreshMimiStatus();
      refreshTokenizerStatus();
      refreshMoshiStatus();
      refresh7B();
    } else if (m.type === 'mimi-loaded') {
      mimiLoaded = true;
      $('st-codec').textContent = m.status.codec;
      $('mimi-status').textContent = `loaded in ${(m.ms / 1000).toFixed(1)} s — real codec active`;
      $('mimi-btn').textContent = 'Loaded ✓';
      $('mimi-btn').disabled = true;
      $('mimi-progress').hidden = true;
      if (!running) setState('real Mimi codec ready');
      refresh7B();
    } else if (m.type === 'tokenizer-loaded') {
      tokenizerLoaded = true;
      $('tokenizer-status').textContent =
        `loaded (${m.vocab} pieces) — transcript shows detokenized pieces ` +
        '(synthetic tiny tokens, so gibberish until the 7B runs)';
      $('tokenizer-btn').textContent = 'Loaded ✓';
      $('tokenizer-btn').disabled = true;
      $('transcript-note').textContent =
        '— detokenized with the real SentencePiece vocab; tokens are synthetic (tiny brain), so text is gibberish';
    } else if (m.type === 'frame-result') {
      inFlight = false;
      processed++;
      onFrameResult(m);
      pump();
    } else if (m.type === 'error') {
      inFlight = false;
      setState(`error (${m.for}): ${m.message}`);
      $('mimi-progress').hidden = true;
      if (m.for === 'load-tokenizer') {
        $('tokenizer-btn').disabled = false;
        $('tokenizer-btn').textContent = 'Retry download & load';
        $('tokenizer-status').textContent = `tokenizer load failed: ${m.message}`;
      }
      if (m.for === 'load-mimi') {
        $('mimi-btn').disabled = false;
        $('mimi-btn').textContent = 'Retry download & load';
        $('mimi-status').textContent = 'download verified but WASM load failed';
        $('mimi-error').textContent = `last error [wasm load-mimi]: ${m.message}`;
      }
      pump();
    }
  };
  worker.onerror = (e) => setState(`worker error: ${e.message || 'failed to load WASM'}`);
}

function pump() {
  if (inFlight || !running || queue.length === 0) return;
  const frame = queue.shift();
  inFlight = true;
  if (mode === '7b') {
    if (!sevenBWorker) { inFlight = false; setState('7B worker not running — download shards first'); return; }
    sevenBWorker.postMessage({ type: 'frame-7b', seq: frame.seq, pcm: frame.pcm.buffer }, [frame.pcm.buffer]);
  } else {
    worker.postMessage({ type: 'frame', seq: frame.seq, mode, pcm: frame.pcm.buffer }, [frame.pcm.buffer]);
  }
}

function onFrameResult(m) {
  // playback
  if (playNode) playNode.port.postMessage({ type: 'frame', pcm: new Float32Array(m.pcm) });
  outRms = m.outRms;
  // barge-in: user speaking while output is audible
  const barge = micRms > 0.04 && m.outRms > 0.02;
  trace.push({ enc: m.encMs, eng: m.engMs, dec: m.decMs, barge });
  if (trace.length > 90) trace.shift();
  drawTrace();
  $('st-frames').textContent = processed;
  $('st-dropped').textContent = dropped;
  const lagMs = Math.max(0, (captured - processed - queue.length) * 80);
  $('st-lag').textContent = `${lagMs} ms behind${m.totalMs > 80 ? ` · frame ${(m.totalMs - 80).toFixed(0)} ms over 80 ms budget` : ''}`;
  $('st-last').textContent = `${m.totalMs.toFixed(0)} ms (enc ${m.encMs.toFixed(0)} · eng ${m.engMs.toFixed(0)} · dec ${m.decMs.toFixed(0)})`;
  if (m.stepMs != null) {
    $('st-step').textContent = `${m.stepMs.toFixed(1)} ms / 80 ms${m.stepMs > 80 ? ' (over — dropping stale)' : ''}`;
  }
  if (m.residentBytes != null) {
    residentBytes = m.residentBytes;
    $('st-resident').textContent = `${(residentBytes / 1e9).toFixed(2)} GB`;
  }
  $('tokens').innerHTML =
    `user tokens: [${m.userTokens.join(', ')}]<br>own tokens: [${m.ownTokens.join(', ')}]`;
  if (m.textToken != null) {
    const t = $('transcript');
    if (!transcriptStarted) { t.innerHTML = ''; transcriptStarted = true; }
    // 7B: prefer a WASM detokenize export if Track 1 adds one (worker
    // fills textPiece), else the JS detokenizer mirror over the same
    // SentencePiece model. Tiny mode keeps its existing worker piece.
    const piece = m.textPiece != null ? m.textPiece
      : (detokenizer ? detokenizer.push(m.textToken) : null);
    if (piece != null) {
      // Detokenized text flow (pieces carry their own leading space).
      if (piece) t.appendChild(document.createTextNode(piece));
      while (t.textContent.length > 2000 && t.firstChild) t.firstChild.remove();
    } else {
      const span = document.createElement('span');
      span.className = 'tok';
      span.textContent = `t${m.textToken}`;
      t.appendChild(span);
      while (t.children.length > 120) t.firstChild.remove();
    }
    t.scrollTop = t.scrollHeight;
  }
  if (running) {
    if (barge) { bargeFrames++; setState('barge-in — you cut in', 'barge'); }
    else if (micRms > 0.02) setState('listening', 'live');
    else if (m.outRms > 0.02) setState(
      mode === 'loopback' ? 'playing back (codec)'
        : mode === '7b' ? 'speaking (7B)' : 'speaking (synthetic)', 'live');
    else setState('live — silence', 'live');
  }
}

// ---------- audio ----------
async function startAudio() {
  audioCtx = new AudioContext();
  await audioCtx.audioWorklet.addModule('worklet.js');
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
  });
  const src = audioCtx.createMediaStreamSource(micStream);
  captureNode = new AudioWorkletNode(audioCtx, 'moshi-capture');
  playNode = new AudioWorkletNode(audioCtx, 'moshi-playback');
  captureNode.port.onmessage = (e) => {
    if (e.data.type !== 'frame' || !running) return;
    captured++;
    micRms = e.data.rms;
    $('micbar').style.width = `${Math.min(100, micRms * 220)}%`;
    waveHist.push(Math.min(1, e.data.peak));
    waveHist.shift();
    drawWave();
    queue.push({ seq: e.data.seq, pcm: e.data.pcm });
    while (queue.length > 2) { queue.shift(); dropped++; } // backpressure: drop oldest
    pump();
  };
  playNode.port.onmessage = (e) => {
    if (e.data.type !== 'level') return;
    underruns = e.data.underruns;
    $('st-under').textContent = underruns;
    $('outbar').style.width = `${Math.min(100, e.data.rms * 220)}%`;
  };
  src.connect(captureNode);
  playNode.connect(audioCtx.destination);
  await audioCtx.resume();
}

async function stopAudio() {
  running = false;
  queue.length = 0;
  if (playNode) playNode.port.postMessage({ type: 'flush' });
  micStream?.getTracks().forEach((t) => t.stop());
  await audioCtx?.close().catch(() => {});
  audioCtx = micStream = captureNode = playNode = null;
  $('micbar').style.width = '0%';
  $('outbar').style.width = '0%';
}

talkBtn.addEventListener('click', async () => {
  if (!workerReady) return;
  if (running) {
    await stopAudio();
    clearInterval(timerInt);
    talkBtn.textContent = 'Talk';
    talkBtn.classList.remove('on');
    setState('stopped');
    worker.postMessage({ type: 'reset' });
    sevenBWorker?.postMessage({ type: 'reset-7b' });
    detokenizer?.reset();
    return;
  }
  if (mode === '7b' && !sevenBGate({ capability, manifestState, mimiLoaded, shardsState }).canEnableMode) {
    setState(`7B not ready: ${sevenBGate({ capability, manifestState, mimiLoaded, shardsState }).reasons.join('; ')}`);
    return;
  }
  try {
    setState('starting microphone…');
    captured = processed = dropped = 0;
    detokenizer?.reset();
    if (mode === '7b') sevenBWorker?.postMessage({ type: 'reset-7b' });
    trace.length = 0; drawTrace();
    await startAudio();
    running = true;
    startedAt = Date.now();
    timerInt = setInterval(() => {
      const s = Math.floor((Date.now() - startedAt) / 1000);
      $('timer').textContent = `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
    }, 500);
    talkBtn.textContent = 'Stop';
    talkBtn.classList.add('on');
    setState(mode === '7b' ? 'live — Moshi 7B (device verification pending)'
      : mimiLoaded ? 'live — real codec' : 'live — stub codec (download Mimi for real)', 'live');
  } catch (err) {
    setState(`microphone failed: ${err.message || err}`);
    await stopAudio();
  }
});

// ---------- modes / settings ----------
for (const m of ['loopback', 'tiny', '7b']) {
  $(`mode-${m}`).addEventListener('click', () => {
    if (m === '7b' && !sevenBGate({ capability, manifestState, mimiLoaded, shardsState }).canEnableMode) return;
    mode = m;
    for (const x of ['loopback', 'tiny', '7b']) {
      $(`mode-${x}`).setAttribute('aria-pressed', x === m);
    }
    if (m === '7b') {
      $('transcript-note').textContent =
        '— real inner monologue, detokenized with the SentencePiece vocab (device verification pending)';
    }
    if (!running) setState(m === 'loopback'
      ? 'codec loopback — hear yourself through Mimi'
      : m === '7b' ? 'Moshi 7B ready — tap Talk (frame time vs 80 ms shown live; device verification pending)'
      : 'tiny duplex — synthetic brain, real codec if loaded');
  });
}
function sendSampling() {
  const temp = parseFloat($('temp').value);
  const topk = parseInt($('topk').value, 10);
  $('temp-out').textContent = temp.toFixed(2);
  $('topk-out').textContent = topk === 0 ? 'off' : topk;
  worker?.postMessage({ type: 'sampling', temperature: temp, topK: topk });
}
$('temp').addEventListener('input', sendSampling);
$('topk').addEventListener('input', sendSampling);

// ---------- weights ----------
async function refreshMimiStatus() {
  const info = await storageInfo().catch(() => null);
  if (info) {
    const mb = (n) => (n / 1048576).toFixed(0);
    $('storage-info').textContent =
      `browser storage: ${mb(info.usage)} MB used / ${mb(info.quota)} MB quota${info.persisted ? ' · persistent' : ''}`;
  }
  if (mimiLoaded) return;
  const cached = await mimiCached().catch(() => false);
  $('mimi-status').textContent = cached
    ? 'in browser cache — tap to load (no download)'
    : 'not downloaded — 384.6 MB on tap (same-origin proxy)';
  $('mimi-btn').textContent = cached ? 'Load from cache' : 'Download & load';
}
$('mimi-btn').addEventListener('click', async () => {
  const btn = $('mimi-btn'), prog = $('mimi-progress');
  btn.disabled = true;
  btn.textContent = 'Downloading…';
  prog.hidden = false; prog.value = 0;
  $('mimi-error').textContent = '';
  let lastLabel = 'starting…';
  try {
    const buf = await fetchMimi((frac, label) => {
      prog.value = frac;
      lastLabel = label;
      $('mimi-status').textContent = label;
    });
    $('mimi-status').textContent = `${lastLabel} — loading into WASM…`;
    worker.postMessage({ type: 'load-mimi', bytes: buf }, [buf]);
  } catch (err) {
    $('mimi-status').textContent = 'download failed — tap retry';
    $('mimi-error').textContent =
      `last error [${err.stage || 'download'}]: ${err.name || 'Error'}: ${err.message || err}`;
    btn.disabled = false;
    btn.textContent = 'Retry download & load';
    prog.hidden = true;
  }
});
async function refreshTokenizerStatus() {
  if (tokenizerLoaded) return;
  const cached = await tokenizerCached().catch(() => false);
  $('tokenizer-status').textContent = cached
    ? 'in browser cache — tap to load (no download)'
    : 'not downloaded — 0.55 MB on tap (same-origin proxy)';
  $('tokenizer-btn').textContent = cached ? 'Load from cache' : 'Download & load';
}
$('tokenizer-btn').addEventListener('click', async () => {
  const btn = $('tokenizer-btn');
  btn.disabled = true;
  btn.textContent = 'Downloading…';
  try {
    const buf = await fetchTokenizer((frac, label) => {
      $('tokenizer-status').textContent = label;
    });
    // Keep a 0.55 MB copy for the JS detokenizer mirror (7B monologue);
    // the original buffer is transferred to the tiny/loopback worker.
    try { detokenizer = createDetokenizer(new Uint8Array(buf.slice(0))); } catch { detokenizer = null; }
    $('tokenizer-status').textContent = 'verified — loading into WASM…';
    worker.postMessage({ type: 'load-tokenizer', bytes: buf }, [buf]);
  } catch (err) {
    $('tokenizer-status').textContent =
      `download failed [${err.stage || 'download'}]: ${err.message || err} — tap retry`;
    btn.disabled = false;
    btn.textContent = 'Retry download & load';
  }
});
async function refreshMoshiStatus() {
  const manifest = shardManifest || MOSHI_Q4K;
  shardsCached = await moshiShardsCachedCount(manifest).catch(() => 0);
  refresh7B();
}

/// Single place that renders the 7B gate: capability verdict, shard
/// state, mode button, download button, blockers. 7B enables only
/// when capability supported + Mimi loaded + shards loaded into GPU.
function refresh7B() {
  const gate = sevenBGate({ capability, manifestState, mimiLoaded, shardsState });
  const manifest = shardManifest || MOSHI_Q4K;
  const total = formatBytes(manifest.totalBytes);
  // Capability panel
  if (!capability) {
    $('cap-status').textContent = 'checking adapter + limits…';
    $('st-adapter').textContent = 'checking…';
  } else if (capability.supported) {
    const lim = (n) => (n ? formatBytes(n) : '—');
    $('cap-status').textContent =
      `supported — adapter ${capability.adapter || '(unnamed)'} · maxBufferSize ${lim(capability.maxBufferSize)} · ` +
      `maxStorageBufferBindingSize ${lim(capability.maxStorageBufferBindingSize)} · ${capability.reason}`;
    $('st-adapter').textContent = capability.adapter || '(unnamed)';
  } else {
    $('cap-status').textContent = `unsupported — ${capability.reason}. ${PHONE_COPY}.`;
    $('st-adapter').textContent = capability.adapter || '—';
  }
  // Shard status
  $('moshi-plan').textContent =
    `${total} · ${manifest.shards.length} shards · embeddings/heads Q8_0, matrices Q4_K` +
    (manifestState === 'published' ? ` · manifest ${shardManifest.source}` : ' · exact plan, unpublished');
  $('st-shards').textContent =
    shardsState === 'loaded' ? `${manifest.shards.length}/${manifest.shards.length} in GPU`
      : shardsState === 'downloading' ? 'downloading…'
      : `${shardsCached}/${manifest.shards.length} cached`;
  if (shardsState !== 'downloading') {
    $('moshi-status').textContent =
      shardsState === 'loaded'
        ? `all ${manifest.shards.length} shards verified + loaded into GPU` +
          (residentBytes != null ? ` · resident ${(residentBytes / 1e9).toFixed(2)} GB` : '') +
          ' — select Moshi 7B mode and Talk'
        : manifestState === 'published'
          ? `${manifest.shards.length} shards · ${total} · ${shardsCached} cached — ` +
            (gate.canDownload ? 'tap to download (warning first)' : 'download gated, see reasons below')
          : manifestState === 'error'
            ? manifestReason
            : manifestState === 'unpublished'
              ? `${manifest.shards.length} shards · ${total} exact plan — shards not published yet, download disabled`
              : 'checking shard manifest…';
  }
  // Mode button
  const btn7b = $('mode-7b'), tag = $('mode-7b-tag'), desc = $('mode-7b-desc');
  btn7b.disabled = !gate.canEnableMode;
  if (gate.canEnableMode) {
    tag.textContent = 'Real 7B · unverified device';
    tag.className = 'tag real';
    desc.textContent = 'Real conversation on WebGPU. Device verification pending — watch step ms vs the 80 ms budget.';
  } else {
    tag.textContent = !capability ? 'Checking…' : capability.supported ? 'Gated' : 'Unsupported here';
    tag.className = 'tag blocked';
    desc.textContent = `Real conversation. Disabled — ${gate.reasons[0] || 'not ready'}. ${PHONE_COPY}.`;
    if (mode === '7b' && !running) {
      mode = 'loopback';
      $('mode-loopback').setAttribute('aria-pressed', 'true');
      $('mode-7b').setAttribute('aria-pressed', 'false');
    }
  }
  // Download button
  const btn = $('moshi-btn');
  btn.disabled = !gate.canDownload;
  btn.textContent = shardsState === 'loaded' ? 'Loaded in GPU ✓'
    : shardsState === 'downloading' ? 'Downloading…'
    : shardsState === 'error' ? `Retry download (${total})`
    : gate.canDownload ? `Download & load (${total})`
    : 'Blocked';
  btn.title = gate.canDownload
    ? `Tap-only ${total} download, SHA-256 verified per shard, streamed into GPU`
    : gate.reasons.join('; ');
  // Blockers: live gate reasons first, then standing blockers.
  const items = [...gate.reasons, ...MOSHI_Q4K.blockers];
  $('moshi-blockers').innerHTML = items
    .map((b) => `<li>${b.replaceAll('&', '&amp;').replaceAll('<', '&lt;')}</li>`).join('');
  // Per-shard list (published manifest only)
  if (shardManifest) {
    $('moshi-shard-list').innerHTML = shardManifest.shards
      .map((sh, i) => `<li id="shard-${i}">${sh.name} · ${formatBytes(sh.size)} · sha256 ${sh.sha256.slice(0, 12)}…${shardsState === 'loaded' ? ' · in GPU ✓' : ''}</li>`)
      .join('');
  }
}

/// Capability gate on load: ask the Track 1 WASM export. A build
/// without it (or a WASM load failure) is unsupported with that
/// exact reason — the rest of the app keeps working.
async function checkCapability() {
  try {
    const wasm = await import('./pkg/moshi_wasm.js');
    await wasm.default();
    if (typeof wasm.moshi7b_capability !== 'function' || typeof wasm.Moshi7B !== 'function') {
      capability = parseCapability({
        supported: false,
        reason: 'this WASM build has no moshi7b_capability/Moshi7B exports yet (Track 1 build not deployed)',
      });
    } else {
      capability = parseCapability(await wasm.moshi7b_capability());
    }
  } catch (err) {
    capability = parseCapability({
      supported: false,
      reason: `capability check failed to run (${err.message || err})`,
    });
  }
  refresh7B();
}

/// Manifest check on load: summary JSON only, never shard bytes.
/// 404 = unpublished state, shown as such.
async function checkShardManifest() {
  const result = await fetchShardManifest().catch((err) => ({
    state: 'error', reason: `shard manifest check failed (${err.message || err})`,
  }));
  manifestState = result.state;
  shardManifest = result.manifest || null;
  manifestReason = result.reason || '';
  await refreshMoshiStatus();
}

// --- inline 7B worker (see header comment for why) ---
function spawn7BWorker() {
  const pkgUrl = new URL('./pkg/moshi_wasm.js', location.href).href;
  const src = `
import init, * as wasm from ${JSON.stringify(pkgUrl)};
let app = null, brain = null;
let sampled = []; // delay alignment: frame f = [semantic@f, acoustic@f+2] (acoustic_delay=2)
const resident = () => { try { return brain && brain.resident_bytes(); } catch { return null; } };
onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init-7b') {
      await init();
      if (typeof wasm.Moshi7B !== 'function') throw new Error('WASM build has no Moshi7B export');
      app = new wasm.MoshiApp();
      brain = new wasm.Moshi7B();
      await brain.init(msg.manifestJson);
      postMessage({ type: '7b-initialised', residentBytes: resident() });
    } else if (msg.type === 'add-shard') {
      await brain.add_shard(msg.index, new Uint8Array(msg.bytes));
      postMessage({ type: 'shard-added', index: msg.index, ready: brain.ready(), residentBytes: resident() });
    } else if (msg.type === 'load-mimi-7b') {
      app.load_mimi(new Uint8Array(msg.bytes));
      postMessage({ type: 'mimi-7b-loaded' });
    } else if (msg.type === 'load-tokenizer-7b') {
      const vocab = app.load_tokenizer(new Uint8Array(msg.bytes));
      postMessage({ type: 'tokenizer-7b-loaded', vocab });
    } else if (msg.type === 'reset-7b') {
      sampled = []; try { brain && brain.reset(); } catch {}
      try { app && app.reset(); } catch {}
    } else if (msg.type === 'frame-7b') {
      const pcm = new Float32Array(msg.pcm);
      let t = performance.now();
      const userTokens = app.encode_frame(pcm);
      const encMs = performance.now() - t;
      t = performance.now();
      const out = await brain.step(Uint32Array.from(userTokens));
      const wallMs = performance.now() - t;
      let stepMs = wallMs;
      try { const v = brain.last_step_ms(); if (Number.isFinite(v) && v > 0) stepMs = v; } catch {}
      if (!out || out.length !== 9) {
        throw new Error('Moshi7B.step returned ' + (out ? out.length : 'null') + ' tokens, expected 9 [text, audio0..7]');
      }
      const textToken = out[0];
      sampled.push(Uint32Array.from(out.slice(1)));
      // Emittable frame: semantic from step f, acoustics from f+2;
      // first two steps emit silence while the delay line fills.
      let ownTokens = null;
      if (sampled.length >= 3) {
        const f = sampled.shift();
        ownTokens = Uint32Array.from([f[0], ...sampled[1].slice(1)]);
        if (ownTokens.some((x) => x >= 2048)) ownTokens = null; // audio pad
      }
      let textPiece = null;
      if (typeof app.detokenize_text_token === 'function') {
        try { textPiece = app.detokenize_text_token(textToken); } catch { textPiece = null; }
      }
      t = performance.now();
      const decoded = ownTokens ? app.decode_frame(ownTokens) : new Float32Array(1920);
      const decMs = performance.now() - t;
      let sum = 0;
      for (const x of decoded) sum += x * x;
      postMessage({
        type: 'frame-result', seq: msg.seq, mode: '7b',
        pcm: decoded.buffer, userTokens: [...userTokens], ownTokens: ownTokens ? [...ownTokens] : [],
        textToken, textPiece, encMs, engMs: stepMs, decMs, stepMs,
        totalMs: encMs + stepMs + decMs,
        outRms: Math.sqrt(sum / decoded.length),
        residentBytes: resident(),
      }, [decoded.buffer]);
    }
  } catch (err) {
    postMessage({ type: 'error', for: msg.type, message: String((err && err.message) || err) });
  }
};
`;
  const w = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })), { type: 'module' });
  w.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'frame-result') {
      inFlight = false;
      processed++;
      onFrameResult(m);
      pump();
      return;
    }
    if (m.type === 'error') {
      const waiter = sevenBWaiters.get(m.for);
      if (waiter) { sevenBWaiters.delete(m.for); waiter.reject(new Error(m.message)); return; }
      inFlight = false;
      setState(`7B error (${m.for}): ${m.message}`);
      pump();
      return;
    }
    const waiter = sevenBWaiters.get(m.type);
    if (waiter) { sevenBWaiters.delete(m.type); waiter.resolve(m); }
  };
  w.onerror = (e) => {
    const err = new Error(e.message || '7B worker failed to load WASM');
    for (const waiter of sevenBWaiters.values()) waiter.reject(err);
    sevenBWaiters.clear();
    if (shardsState !== 'downloading') setState(`7B worker error: ${err.message}`);
  };
  return w;
}

function sevenBCall(msg, replyType, transfer = []) {
  return new Promise((resolve, reject) => {
    // Success replies carry replyType; errors carry for=<request type>.
    const done = (fn) => (v) => {
      sevenBWaiters.delete(replyType);
      sevenBWaiters.delete(msg.type);
      fn(v);
    };
    sevenBWaiters.set(replyType, { resolve: done(resolve), reject: done(reject) });
    sevenBWaiters.set(msg.type, { resolve: done(resolve), reject: done(reject) });
    sevenBWorker.postMessage(msg, transfer);
  });
}

/// Tap-only shard download + GPU load. Streams shard-by-shard:
/// fetchMoshiShards verifies one shard, hands its Uint8Array here,
/// we transfer it to the 7B worker for add_shard, and the JS bytes
/// are released before the next shard — never all shards in heap.
$('moshi-btn').addEventListener('click', async () => {
  const gate = sevenBGate({ capability, manifestState, mimiLoaded, shardsState });
  if (!gate.canDownload || !shardManifest) return;
  const total = formatBytes(shardManifest.totalBytes);
  const ok = confirm(
    `Download Moshi 7B Q4_K shards: ${total} in ${shardManifest.shards.length} shards?

` +
    '• Tap-only, SHA-256 verified per shard against the pinned manifest\n' +
    '• Streamed shard-by-shard into GPU (~6.1 GB GPU resident expected)\n' +
    '• Cache API persistence is best-effort — quota/eviction may force re-download\n' +
    '• Mimi + tokenizer are re-read from cache for the 7B worker (re-downloaded if evicted)\n' +
    '• Device verification pending: frame time vs 80 ms is unmeasured on real GPU\n' +
    `• ${PHONE_COPY}\n\n` +
    'Use unmetered Wi-Fi. Continue?');
  if (!ok) return;
  shardsState = 'downloading';
  $('moshi-error').textContent = '';
  const prog = $('moshi-progress');
  prog.hidden = false; prog.value = 0;
  refresh7B();
  try {
    sevenBWorker?.terminate();
    sevenBWorker = spawn7BWorker();
    const manifestJson = await fetchInitManifestJson(shardManifest);
    $('moshi-status').textContent = 'initialising Moshi7B (WebGPU)…';
    await sevenBCall({ type: 'init-7b', manifestJson }, '7b-initialised');
    let lastReady = false;
    const result = await fetchMoshiShards((frac, label, detail) => {
      prog.value = frac;
      $('moshi-status').textContent = label;
      if (detail) {
        const li = $(`shard-${detail.shardIndex}`);
        if (li) li.textContent =
          `${shardManifest.shards[detail.shardIndex].name} · ${formatBytes(shardManifest.shards[detail.shardIndex].size)} · ` +
          `${Math.round(detail.shardFrac * 100)}%`;
      }
    }, {
      manifest: shardManifest,
      onShard: async (index, bytes) => {
        const m = await sevenBCall(
          { type: 'add-shard', index, bytes: bytes.buffer }, 'shard-added', [bytes.buffer]);
        lastReady = m.ready === true;
        if (m.residentBytes != null) {
          residentBytes = m.residentBytes;
          $('st-resident').textContent = `${(residentBytes / 1e9).toFixed(2)} GB`;
        }
        const li = $(`shard-${index}`);
        if (li) li.textContent += ' · in GPU ✓';
      },
    });
    if (!lastReady) {
      throw new Error('all shards uploaded but Moshi7B.ready() is still false — refusing to enable 7B mode');
    }
    // Mimi (+ tokenizer) for the 7B worker, from cache where possible.
    $('moshi-status').textContent = 'shards in GPU — loading Mimi into 7B worker (from cache)…';
    const mimiBuf = await fetchMimi((frac, label) => {
      $('moshi-status').textContent = `7B worker Mimi: ${label}`;
    });
    await sevenBCall({ type: 'load-mimi-7b', bytes: mimiBuf }, 'mimi-7b-loaded', [mimiBuf]);
    try {
      const tokBuf = await fetchTokenizer(() => {});
      if (!detokenizer) {
        try { detokenizer = createDetokenizer(new Uint8Array(tokBuf.slice(0))); } catch { /* ids fallback */ }
      }
      const forWorker = tokBuf.slice(0);
      await sevenBCall(
        { type: 'load-tokenizer-7b', bytes: forWorker }, 'tokenizer-7b-loaded', [forWorker])
        .catch(() => {}); // JS detokenizer mirror covers monologue text
      if (!tokenizerLoaded) worker.postMessage({ type: 'load-tokenizer', bytes: tokBuf }, [tokBuf]);
    } catch (err) {
      $('moshi-error').textContent =
        `warning: tokenizer unavailable for 7B monologue (${err.message || err}) — transcript will show token ids`;
    }
    shardsState = 'loaded';
    prog.hidden = true;
    const notes = [...(result.warnings || []), ...(result.cacheErrors || [])];
    if (notes.length) {
      $('moshi-error').textContent = `cache warnings (download verified + loaded anyway):\n${notes.join('\n')}`;
    }
    setState('Moshi 7B loaded — select 7B mode and Talk (device verification pending)');
  } catch (err) {
    shardsState = 'error';
    prog.hidden = true;
    $('moshi-error').textContent =
      `7B download/load failed [${err.stage || '7b'}]: ${err.message || err}\n` +
      'Cached verified shards are reused on retry; partial shards re-download.';
    // Partial GPU upload is not resumable in Moshi7B — drop the worker
    // so a retry starts from a clean engine.
    sevenBWorker?.terminate();
    sevenBWorker = null;
    residentBytes = null;
    $('st-resident').textContent = '—';
  }
  await refreshMoshiStatus();
});

$('clear-cache').addEventListener('click', async () => {
  await clearWeights();
  if (!mimiLoaded) refreshMimiStatus();
  if (!tokenizerLoaded) refreshTokenizerStatus();
  refreshMoshiStatus();
  if (shardsState === 'loaded') {
    $('moshi-error').textContent = 'cache cleared — 7B stays loaded this session, shards re-download next visit';
  }
  $('mimi-status').textContent = mimiLoaded
    ? 'cache cleared (codec stays loaded this session)'
    : 'cache cleared — not downloaded';
});

// ---------- drawing ----------
function drawWave() {
  const c = $('wave'), ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#5eead4';
  const bw = W / waveHist.length;
  waveHist.forEach((v, i) => {
    const h = Math.max(2, v * (H - 8));
    ctx.fillRect(i * bw, (H - h) / 2, Math.max(1, bw - 1), h);
  });
}
function drawTrace() {
  const c = $('trace'), ctx = c.getContext('2d');
  const W = c.width, H = c.height, maxMs = 320;
  ctx.clearRect(0, 0, W, H);
  const y80 = H - (80 / maxMs) * H;
  ctx.strokeStyle = '#f87171'; ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(0, y80); ctx.lineTo(W, y80); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#f87171'; ctx.font = '11px sans-serif';
  ctx.fillText('80 ms budget', 6, y80 - 4);
  const bw = W / 90;
  trace.forEach((f, i) => {
    let y = H;
    for (const [ms, color] of [[f.enc, '#5eead4'], [f.eng, '#818cf8'], [f.dec, '#fbbf24']]) {
      const h = Math.min(H, (ms / maxMs) * H);
      ctx.fillStyle = color;
      ctx.fillRect(i * bw, y - h, Math.max(1, bw - 1), h);
      y -= h;
    }
    if (f.barge) { ctx.fillStyle = '#f87171'; ctx.fillRect(i * bw, 0, Math.max(1, bw - 1), 5); }
  });
}
drawWave(); drawTrace();
startWorker();
refresh7B();
checkCapability();
checkShardManifest();
