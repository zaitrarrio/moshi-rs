// moshi-rs conversation app: mic -> worker (Mimi + tiny brain) -> speaker.
// Backpressure: at most 2 frames queued for the worker; older frames are
// dropped and counted, lag is shown. Codec CPU cost exceeds the 80 ms
// budget on most hardware today — the UI says so instead of hiding it.
import {
  MIMI, mimiCached, fetchMimi, clearWeights, storageInfo,
  tokenizerCached, fetchTokenizer, MOSHI_Q4K, moshiShardsCachedCount,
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
    } else if (m.type === 'mimi-loaded') {
      mimiLoaded = true;
      $('st-codec').textContent = m.status.codec;
      $('mimi-status').textContent = `loaded in ${(m.ms / 1000).toFixed(1)} s — real codec active`;
      $('mimi-btn').textContent = 'Loaded ✓';
      $('mimi-btn').disabled = true;
      $('mimi-progress').hidden = true;
      if (!running) setState('real Mimi codec ready');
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
  worker.postMessage({ type: 'frame', seq: frame.seq, mode, pcm: frame.pcm.buffer }, [frame.pcm.buffer]);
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
  $('st-lag').textContent = `${Math.max(0, (captured - processed - queue.length) * 80)} ms behind`;
  $('st-last').textContent = `${m.totalMs.toFixed(0)} ms (enc ${m.encMs.toFixed(0)} · eng ${m.engMs.toFixed(0)} · dec ${m.decMs.toFixed(0)})`;
  $('tokens').innerHTML =
    `user tokens: [${m.userTokens.join(', ')}]<br>own tokens: [${m.ownTokens.join(', ')}]`;
  if (m.textToken != null) {
    const t = $('transcript');
    if (!transcriptStarted) { t.innerHTML = ''; transcriptStarted = true; }
    if (m.textPiece != null) {
      // Detokenized text flow (pieces carry their own leading space).
      if (m.textPiece) t.appendChild(document.createTextNode(m.textPiece));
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
    else if (m.outRms > 0.02) setState(mode === 'loopback' ? 'playing back (codec)' : 'speaking (synthetic)', 'live');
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
    return;
  }
  try {
    setState('starting microphone…');
    captured = processed = dropped = 0;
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
    setState(mimiLoaded ? 'live — real codec' : 'live — stub codec (download Mimi for real)', 'live');
  } catch (err) {
    setState(`microphone failed: ${err.message || err}`);
    await stopAudio();
  }
});

// ---------- modes / settings ----------
for (const m of ['loopback', 'tiny']) {
  $(`mode-${m}`).addEventListener('click', () => {
    mode = m;
    $('mode-loopback').setAttribute('aria-pressed', m === 'loopback');
    $('mode-tiny').setAttribute('aria-pressed', m === 'tiny');
    if (!running) setState(m === 'loopback'
      ? 'codec loopback — hear yourself through Mimi'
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
  const gb = (MOSHI_Q4K.totalBytes / 1e9).toFixed(3);
  const cached = await moshiShardsCachedCount().catch(() => 0);
  $('moshi-status').textContent = MOSHI_Q4K.published
    ? `${MOSHI_Q4K.shards.length} shards · ${gb} GB · ${cached} cached — download scaffold ready, 7B start still blocked (see below)`
    : `${MOSHI_Q4K.shards.length} shards · ${gb} GB exact plan — shards not published yet, download disabled`;
  $('moshi-blockers').innerHTML = MOSHI_Q4K.blockers
    .map((b) => `<li>${b}</li>`).join('');
}
$('clear-cache').addEventListener('click', async () => {
  await clearWeights();
  if (!mimiLoaded) refreshMimiStatus();
  if (!tokenizerLoaded) refreshTokenizerStatus();
  refreshMoshiStatus();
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
