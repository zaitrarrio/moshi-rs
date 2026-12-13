// moshi-rs web test page logic. No framework, no CDN.
// Sections: environment, WebGPU Q8_0 dequant-matvec (kernel extracted
// verbatim from crates/moshi-backend-wgpu/src/shaders.rs into kernels.js),
// WASM tiny-engine steps, microphone 80 ms frame timing, copyable report.
//
// Honesty: real 7B weights do not run in the browser yet. The GPU bench
// measures this device's bandwidth on our real kernel shape; the WASM
// engine is the tiny synthetic config; audio never leaves the device.

import { DEQUANT_MATVEC_Q8_0_WGSL } from './kernels.js';

const $ = (id) => document.getElementById(id);
const report = {
  page: 'moshi-rs web test',
  version: '0.2',
  at: new Date().toISOString(),
  url: location.href,
};
let adapter = null;
let device = null;

function setChip(id, state, label) {
  const el = $(id);
  el.className = 'chip ' + state;
  el.textContent = label || state;
}
function renderTable(id, rows) {
  $(id).innerHTML = rows
    .map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`)
    .join('');
}
function updateReport() {
  $('report-pre').textContent = JSON.stringify(report, null, 2);
}
const fmtBytes = (n) =>
  n == null ? '—' : n >= 2 ** 30 ? (n / 2 ** 30).toFixed(2) + ' GiB'
  : n >= 2 ** 20 ? (n / 2 ** 20).toFixed(1) + ' MiB'
  : n.toLocaleString() + ' B';
const pct = (sorted, p) =>
  sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length))] : NaN;

// ---------------------------------------------------------------- env
async function runEnv() {
  setChip('chip-env', 'run', 'running');
  const env = {
    userAgent: navigator.userAgent,
    crossOriginIsolated: window.crossOriginIsolated ?? null,
    hardwareConcurrency: navigator.hardwareConcurrency ?? null,
    deviceMemoryGB: navigator.deviceMemory ?? null,
    secureContext: window.isSecureContext,
    webgpu: !!navigator.gpu,
  };
  report.environment = env;
  if (!navigator.gpu) {
    renderTable('env-table', [
      ['WebGPU', 'NOT available in this browser'],
      ['crossOriginIsolated', String(env.crossOriginIsolated)],
      ['hardwareConcurrency', String(env.hardwareConcurrency)],
      ['user agent', `<span class="mono">${env.userAgent}</span>`],
    ]);
    setChip('chip-env', 'fail', 'no webgpu');
    updateReport();
    return env;
  }
  try {
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  } catch (e) {
    env.adapterError = String(e);
  }
  if (!adapter) {
    renderTable('env-table', [['WebGPU adapter', 'requestAdapter returned null']]);
    setChip('chip-env', 'fail', 'no adapter');
    updateReport();
    return env;
  }
  const info = adapter.info || {};
  env.adapter = {
    vendor: info.vendor || null,
    architecture: info.architecture || null,
    device: info.device || null,
    description: info.description || null,
  };
  env.features = [...adapter.features].sort();
  const L = adapter.limits;
  env.limits = {
    maxBufferSize: L.maxBufferSize,
    maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
    maxComputeWorkgroupSizeX: L.maxComputeWorkgroupSizeX,
    maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupsPerDimension: L.maxComputeWorkgroupsPerDimension,
  };
  renderTable('env-table', [
    ['adapter', [info.vendor, info.architecture, info.device, info.description]
      .filter(Boolean).join(' · ') || '(info not exposed)'],
    ['shader-f16', adapter.features.has('shader-f16') ? 'yes' : 'no (our kernels do not require it)'],
    ['subgroups', adapter.features.has('subgroups') ? 'yes' : 'no'],
    ['timestamp-query', adapter.features.has('timestamp-query') ? 'yes' : 'no'],
    ['maxBufferSize', fmtBytes(L.maxBufferSize)],
    ['maxStorageBufferBindingSize', fmtBytes(L.maxStorageBufferBindingSize)],
    ['maxComputeWorkgroupSizeX', String(L.maxComputeWorkgroupSizeX)],
    ['maxComputeWorkgroupsPerDimension', String(L.maxComputeWorkgroupsPerDimension)],
    ['crossOriginIsolated', String(env.crossOriginIsolated)],
    ['hardwareConcurrency', String(env.hardwareConcurrency)],
    ['deviceMemory', env.deviceMemoryGB ? env.deviceMemoryGB + ' GB (approx)' : 'not exposed'],
    ['secure context', String(env.secureContext)],
    ['user agent', `<span class="mono">${env.userAgent}</span>`],
  ]);
  setChip('chip-env', 'pass', 'pass');
  updateReport();
  return env;
}

async function getDevice() {
  if (device) return device;
  if (!adapter) await runEnv();
  if (!adapter) throw new Error('no WebGPU adapter');
  device = await adapter.requestDevice();
  device.lost.then((info) => { report.gpuDeviceLost = info.message; updateReport(); });
  return device;
}

// ------------------------------------------------- Q8_0 helpers (JS)
function f32ToF16Bits(v) {
  const buf = new DataView(new ArrayBuffer(4));
  buf.setFloat32(0, v);
  const x = buf.getUint32(0);
  const sign = (x >> 16) & 0x8000;
  let exp = ((x >> 23) & 0xff) - 112;
  let mant = x & 0x7fffff;
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp;
    let half = mant >> shift;
    if ((mant >> (shift - 1)) & 1 && (half & 1 || (mant & ((1 << (shift - 1)) - 1)))) half++;
    return sign | half;
  }
  let half = sign | (exp << 10) | (mant >> 13);
  if (mant & 0x1000 && (half & 1 || (mant & 0xfff))) half++;
  return half;
}
function f16BitsToF32(bits) {
  const sign = (bits >> 15) ? -1 : 1;
  const exp = (bits >> 10) & 0x1f;
  const mant = bits & 0x3ff;
  if (exp === 0) return sign * mant * 5.9604645e-8;
  if (exp === 31) return sign * Infinity;
  return sign * (1 + mant / 1024) * 2 ** (exp - 15);
}
// Deterministic PRNG so runs are comparable across devices.
function lcg(seed) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
}
// Quantize row-major f32 matrix to ggml Q8_0: per 32 weights,
// f16 scale + 32 x i8. Returns {bytes: Uint8Array, dequant: Float32Array}.
function quantizeQ8(w, outDim, inDim) {
  const blocks = inDim / 32;
  const rowBytes = blocks * 34;
  const bytes = new Uint8Array(outDim * rowBytes);
  const dequant = new Float32Array(outDim * inDim);
  const dv = new DataView(bytes.buffer);
  for (let r = 0; r < outDim; r++) {
    for (let b = 0; b < blocks; b++) {
      let amax = 0;
      for (let l = 0; l < 32; l++) amax = Math.max(amax, Math.abs(w[r * inDim + b * 32 + l]));
      const scale = amax / 127 || 1;
      const scaleBits = f32ToF16Bits(scale);
      const scaleBack = f16BitsToF32(scaleBits);
      const off = r * rowBytes + b * 34;
      dv.setUint16(off, scaleBits, true);
      for (let l = 0; l < 32; l++) {
        const v = w[r * inDim + b * 32 + l];
        let q = Math.round(v / scaleBack);
        q = Math.max(-127, Math.min(127, q));
        bytes[off + 2 + l] = q & 0xff;
        dequant[r * inDim + b * 32 + l] = scaleBack * q;
      }
    }
  }
  return { bytes, dequant, rowBytes };
}

// ------------------------------------------------------------ GPU test
async function makeMatvecPipeline(dev) {
  const module = dev.createShaderModule({ code: DEQUANT_MATVEC_Q8_0_WGSL });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) throw new Error('WGSL compile: ' + errors.map((m) => m.message).join('; '));
  return dev.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'dequant_matvec_q8_0' },
  });
}
function storageBuffer(dev, data, extra = 0) {
  const buf = dev.createBuffer({
    size: Math.max(4, Math.ceil(data.byteLength / 4) * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extra,
  });
  dev.queue.writeBuffer(buf, 0, data);
  return buf;
}
async function runMatvec(dev, pipeline, weightsBytes, x, outDim, inDim, rowBytes, iters) {
  const wBuf = storageBuffer(dev, weightsBytes);
  const xBuf = storageBuffer(dev, x);
  const yBuf = dev.createBuffer({
    size: outDim * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const params = new Uint32Array([outDim, inDim, rowBytes, 0, 0, 0, 0, 0]);
  const pBuf = dev.createBuffer({
    size: params.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  dev.queue.writeBuffer(pBuf, 0, params);
  const bind = dev.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: wBuf } },
      { binding: 1, resource: { buffer: xBuf } },
      { binding: 2, resource: { buffer: yBuf } },
      { binding: 3, resource: { buffer: pBuf } },
    ],
  });
  const dispatch = (encoder) => {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(outDim);
    pass.end();
  };
  // Warmup.
  for (let i = 0; i < 3; i++) {
    const enc = dev.createCommandEncoder();
    dispatch(enc);
    dev.queue.submit([enc.finish()]);
  }
  await dev.queue.onSubmittedWorkDone();
  // Per-dispatch timing (submit + wait each) — includes submission overhead,
  // which is what a frame loop actually pays.
  const times = [];
  for (let i = 0; i < iters; i++) {
    const enc = dev.createCommandEncoder();
    dispatch(enc);
    const t0 = performance.now();
    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();
    times.push(performance.now() - t0);
  }
  // Batched throughput (many dispatches, one submit) — raw bandwidth ceiling.
  const batch = 20;
  const enc = dev.createCommandEncoder();
  for (let i = 0; i < batch; i++) dispatch(enc);
  const t0 = performance.now();
  dev.queue.submit([enc.finish()]);
  await dev.queue.onSubmittedWorkDone();
  const batchMsPer = (performance.now() - t0) / batch;
  // Read back y for verification.
  const read = dev.createBuffer({
    size: outDim * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const enc2 = dev.createCommandEncoder();
  enc2.copyBufferToBuffer(yBuf, 0, read, 0, outDim * 4);
  dev.queue.submit([enc2.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const y = new Float32Array(read.getMappedRange().slice(0));
  read.unmap();
  for (const b of [wBuf, xBuf, yBuf, pBuf, read]) b.destroy();
  times.sort((a, b) => a - b);
  return { y, p50: pct(times, 50), p95: pct(times, 95), min: times[0], batchMsPer };
}

async function runGpu() {
  setChip('chip-gpu', 'run', 'running');
  $('run-gpu').disabled = true;
  const gpu = { kernel: 'DEQUANT_MATVEC_Q8_0_WGSL from crates/moshi-backend-wgpu/src/shaders.rs' };
  report.gpu = gpu;
  try {
    const dev = await getDevice();
    const pipeline = await makeMatvecPipeline(dev);
    gpu.wgslCompiled = true;

    // Correctness: small case vs JS dequant reference.
    {
      const outDim = 64, inDim = 512;
      const rand = lcg(0xC0FFEE);
      const w = Float32Array.from({ length: outDim * inDim }, () => rand() * 0.5);
      const x = Float32Array.from({ length: inDim }, () => rand());
      const { bytes, dequant, rowBytes } = quantizeQ8(w, outDim, inDim);
      const { y } = await runMatvec(dev, pipeline, bytes, x, outDim, inDim, rowBytes, 1);
      let maxRel = 0;
      for (let r = 0; r < outDim; r++) {
        let ref = 0;
        for (let k = 0; k < inDim; k++) ref += dequant[r * inDim + k] * x[k];
        maxRel = Math.max(maxRel, Math.abs(y[r] - ref) / Math.max(1, Math.abs(ref)));
      }
      gpu.correctness = { shape: `${outDim}x${inDim}`, maxRelErr: maxRel, pass: maxRel < 1e-3 };
    }

    // Benchmarks at Moshi shapes.
    gpu.benchmarks = [];
    const shapes = [
      { name: 'attention proj 4096x4096', outDim: 4096, inDim: 4096, iters: 30 },
      { name: 'ff gate 11264x4096', outDim: 11264, inDim: 4096, iters: 20 },
    ];
    for (const s of shapes) {
      const rowBytes = (s.inDim / 32) * 34;
      const weightBytes = s.outDim * rowBytes;
      if (weightBytes > dev.limits.maxStorageBufferBindingSize) {
        gpu.benchmarks.push({ ...s, skipped: `weights ${fmtBytes(weightBytes)} exceed maxStorageBufferBindingSize ${fmtBytes(dev.limits.maxStorageBufferBindingSize)}` });
        continue;
      }
      const rand = lcg(1234);
      // Fill packed bytes directly: bench cares about bandwidth, values are
      // arbitrary Q8_0 blocks (scale bytes overwritten with a sane f16).
      const bytes = new Uint8Array(weightBytes);
      for (let i = 0; i < bytes.length; i += 4096) {
        const chunk = Math.min(4096, bytes.length - i);
        for (let j = 0; j < chunk; j++) bytes[i + j] = (rand() * 128 + 128) & 0xff;
      }
      const dv = new DataView(bytes.buffer);
      const scaleBits = f32ToF16Bits(0.01);
      for (let r = 0; r < s.outDim; r++)
        for (let b = 0; b < s.inDim / 32; b++)
          dv.setUint16(r * rowBytes + b * 34, scaleBits, true);
      const x = Float32Array.from({ length: s.inDim }, () => rand() * 0.1);
      const r = await runMatvec(dev, pipeline, bytes, x, s.outDim, s.inDim, rowBytes, s.iters);
      gpu.benchmarks.push({
        name: s.name, outDim: s.outDim, inDim: s.inDim,
        weightMB: +(weightBytes / 1e6).toFixed(1),
        msPerDispatchP50: +r.p50.toFixed(3),
        msPerDispatchP95: +r.p95.toFixed(3),
        batchedMsPerDispatch: +r.batchMsPer.toFixed(3),
        effectiveGBs: +(weightBytes / 1e9 / (r.p50 / 1000)).toFixed(1),
        batchedGBs: +(weightBytes / 1e9 / (r.batchMsPer / 1000)).toFixed(1),
      });
    }
    const best = Math.max(...gpu.benchmarks.filter((b) => b.batchedGBs).map((b) => b.batchedGBs), 0);
    gpu.bestBatchedGBs = best;
    gpu.frameBudget = {
      note: 'streaming all weights once per 80ms frame',
      q8NeedsGBs: 102, q4kNeedsGBs: 55,
      verdict: best >= 102 ? 'Q8 bandwidth plausible'
        : best >= 55 ? 'Q4_K bandwidth plausible, Q8 not'
        : 'below Q4_K streaming needs on this device',
    };
    const rows = [
      ['WGSL compile', 'ok (kernel verbatim from moshi-backend-wgpu)'],
      ['correctness 64x512', `max rel err ${gpu.correctness.maxRelErr.toExponential(2)} — ${gpu.correctness.pass ? 'PASS' : 'FAIL'}`],
    ];
    for (const b of gpu.benchmarks) {
      rows.push([b.name, b.skipped || `${b.weightMB} MB · p50 ${b.msPerDispatchP50} ms · p95 ${b.msPerDispatchP95} ms · ${b.effectiveGBs} GB/s (batched ${b.batchedGBs} GB/s)`]);
    }
    rows.push(['frame budget', `${gpu.frameBudget.verdict} (best batched ${best} GB/s vs ~102 Q8 / ~55 Q4_K needed)`]);
    renderTable('gpu-table', rows);
    setChip('chip-gpu',
      !gpu.correctness.pass ? 'fail' : best >= 55 ? 'pass' : 'warn',
      !gpu.correctness.pass ? 'fail' : best >= 102 ? 'pass · q8' : best >= 55 ? 'pass · q4k' : 'warn · slow');
  } catch (e) {
    gpu.error = String(e && e.message || e);
    renderTable('gpu-table', [['error', gpu.error]]);
    setChip('chip-gpu', 'fail', 'fail');
  } finally {
    $('run-gpu').disabled = false;
    updateReport();
  }
}

// ----------------------------------------------------------- WASM test
async function runWasm() {
  setChip('chip-wasm', 'run', 'running');
  $('run-wasm').disabled = true;
  const wasm = {};
  report.wasm = wasm;
  try {
    const t0 = performance.now();
    const pkg = await import('./pkg/moshi_wasm.js');
    await pkg.default();
    wasm.loadMs = +(performance.now() - t0).toFixed(1);
    const engine = new pkg.MoshiEngine();
    wasm.status = JSON.parse(engine.status());
    wasm.config = JSON.parse(engine.config_info());
    const frame = new Float32Array(1920);
    for (let i = 0; i < frame.length; i++) frame[i] = 0.2 * Math.sin((2 * Math.PI * 220 * i) / 24000);
    const times = [];
    let lastOut = null;
    for (let i = 0; i < 200; i++) {
      const s = performance.now();
      lastOut = engine.push_frame(frame);
      times.push(performance.now() - s);
    }
    times.sort((a, b) => a - b);
    wasm.steps = 200;
    wasm.stepMsP50 = +pct(times, 50).toFixed(3);
    wasm.stepMsP95 = +pct(times, 95).toFixed(3);
    wasm.stepMsMax = +times[times.length - 1].toFixed(3);
    wasm.framesProcessed = Number(engine.frames_processed());
    wasm.lastTextToken = engine.last_text_token();
    wasm.lastAudioTokens = [...engine.last_audio_tokens()];
    wasm.outputFrameSamples = lastOut.length;
    wasm.outputFinite = [...lastOut].every(Number.isFinite);
    renderTable('wasm-table', [
      ['module load', `${wasm.loadMs} ms`],
      ['model', `${wasm.status.model} · real weights loaded: ${wasm.status.real_weights_loaded}`],
      ['status', wasm.status.status],
      ['steps', `${wasm.steps} frames (80 ms each)`],
      ['step time', `p50 ${wasm.stepMsP50} ms · p95 ${wasm.stepMsP95} ms · max ${wasm.stepMsMax} ms (budget 80 ms)`],
      ['inner-monologue token', String(wasm.lastTextToken)],
      ['audio tokens', wasm.lastAudioTokens.join(', ')],
      ['output', `${wasm.outputFrameSamples} samples, finite: ${wasm.outputFinite}`],
    ]);
    setChip('chip-wasm', wasm.outputFinite && wasm.stepMsP95 < 80 ? 'pass' : 'warn',
      wasm.outputFinite ? 'pass' : 'warn');
  } catch (e) {
    wasm.error = String(e && e.message || e);
    renderTable('wasm-table', [['error', wasm.error + ' — wasm pkg missing or failed to load']]);
    setChip('chip-wasm', 'fail', 'fail');
  } finally {
    $('run-wasm').disabled = false;
    updateReport();
  }
}

// ---------------------------------------------------------- audio test
let audio = null;
async function toggleAudio() {
  if (audio) {
    audio.stream.getTracks().forEach((t) => t.stop());
    await audio.ctx.close();
    const a = report.audio;
    if (a && a.intervalsMs.length > 2) {
      const sorted = [...a.intervalsMs].sort((x, y) => x - y);
      a.frameIntervalP50Ms = +pct(sorted, 50).toFixed(1);
      a.frameIntervalP95Ms = +pct(sorted, 95).toFixed(1);
      a.droppedEstimate = a.intervalsMs.filter((ms) => ms > 120).length;
      renderAudio(a, 'stopped');
      setChip('chip-audio', a.droppedEstimate === 0 && a.frameIntervalP95Ms < 100 ? 'pass' : 'warn',
        a.droppedEstimate === 0 ? 'pass' : 'warn');
    }
    audio = null;
    $('audio-toggle').textContent = 'Start microphone';
    $('mic-meter').style.width = '0';
    updateReport();
    return;
  }
  setChip('chip-audio', 'run', 'starting');
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false, channelCount: 1 },
    });
    const track = stream.getAudioTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};
    const ctx = new AudioContext({ latencyHint: 'interactive' });
    await ctx.audioWorklet.addModule(new URL('./test-worklet.js', import.meta.url));
    const node = new AudioWorkletNode(ctx, 'moshi-test-capture');
    ctx.createMediaStreamSource(stream).connect(node);
    const a = {
      contextSampleRate: ctx.sampleRate,
      baseLatencyMs: ctx.baseLatency ? +(ctx.baseLatency * 1000).toFixed(1) : null,
      outputLatencyMs: ctx.outputLatency ? +(ctx.outputLatency * 1000).toFixed(1) : null,
      echoCancellation: settings.echoCancellation ?? null,
      noiseSuppression: settings.noiseSuppression ?? null,
      frames: 0, intervalsMs: [], lastT: null, peakRms: 0,
      note: 'audio samples never leave the device; only level stats reach this page',
    };
    report.audio = a;
    node.port.onmessage = (e) => {
      const m = e.data;
      if (m.type !== 'frame') return;
      a.frames++;
      a.peakRms = Math.max(a.peakRms, m.rms);
      if (a.lastT != null) a.intervalsMs.push((m.t - a.lastT) * 1000);
      a.lastT = m.t;
      $('mic-meter').style.width = Math.min(100, m.rms * 300) + '%';
      if (a.frames % 6 === 0) renderAudio(a, 'running — speak now');
    };
    audio = { stream, ctx, node };
    $('audio-toggle').textContent = 'Stop microphone';
    setChip('chip-audio', 'run', 'listening');
    renderAudio(a, 'running — speak now');
  } catch (e) {
    report.audio = { error: String(e && e.message || e) };
    renderTable('audio-table', [['error', report.audio.error + ' (mic needs HTTPS or localhost + permission)']]);
    setChip('chip-audio', 'fail', 'fail');
  }
  updateReport();
}
function renderAudio(a, state) {
  const sorted = [...a.intervalsMs].sort((x, y) => x - y);
  renderTable('audio-table', [
    ['state', state],
    ['context rate', `${a.contextSampleRate} Hz → 24 kHz frames`],
    ['echo cancellation', String(a.echoCancellation)],
    ['base / output latency', `${a.baseLatencyMs ?? '—'} ms / ${a.outputLatencyMs ?? '—'} ms`],
    ['frames received', String(a.frames)],
    ['frame interval', sorted.length
      ? `p50 ${pct(sorted, 50).toFixed(1)} ms · p95 ${pct(sorted, 95).toFixed(1)} ms (target 80 ms)`
      : '—'],
    ['gaps > 120 ms (dropped est.)', String(a.intervalsMs.filter((ms) => ms > 120).length)],
    ['peak RMS', a.peakRms.toFixed(3)],
  ]);
}

// -------------------------------------------------------------- wiring
$('run-gpu').onclick = runGpu;
$('run-wasm').onclick = runWasm;
$('audio-toggle').onclick = toggleAudio;
$('run-all').onclick = async () => {
  $('run-all').disabled = true;
  await runEnv();
  await runGpu();
  await runWasm();
  $('run-all').disabled = false;
};
$('copy-report').onclick = async () => {
  const text = JSON.stringify(report, null, 2);
  try {
    await navigator.clipboard.writeText(text);
    $('copy-state').textContent = 'copied ✓';
  } catch {
    $('copy-state').textContent = 'clipboard blocked — select the report text manually';
  }
  setTimeout(() => ($('copy-state').textContent = ''), 3000);
};

runEnv().then(updateReport);
updateReport();
