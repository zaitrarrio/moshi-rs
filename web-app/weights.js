// Weights manager: explicit-tap downloads only, size + SHA-256
// verification, best-effort Cache API persistence. Nothing downloads
// automatically.
//
// Memory discipline (iPhone tabs die otherwise): the checkpoint is
// streamed in 32 MiB Range chunks into ONE preallocated Uint8Array.
// No chunks array, no assembly copy, no slice copy for the cache.
// Cache persistence is best-effort — a QuotaExceededError on put()
// must never fail a download that already verified.
//
// Source: same-origin proxy (/weights/mimi.safetensors, see
// cf-worker.js). Safari on iPhone fails the direct cross-origin
// Hugging Face fetch ("TypeError: Load failed" on chunk 0 — the
// redirect chain to the signed CDN URL with a Range header under
// COEP). Direct HF is kept only as a last-resort plain-GET fallback.
//
// Also here: the SentencePiece tokenizer (small, real, downloadable
// today), the Moshi 7B Q4_K shard plan, published-manifest parsing,
// the WebGPU capability gate logic, a JS mirror of the Rust
// SentencePiece detokenizer (the WASM AppCore only detokenizes
// tiny-engine tokens; there is no detokenize(token) export yet),
// and the shard downloader. The built-in shard plan numbers are
// exact (computed from the verified 523-tensor manifest;
// `moshi-cli q4k-plan`, docs/Q4K-SHARDS.md) but carry no hashes:
// real downloads run only against a published manifest
// (moshi-shards.json summary, shard bytes at /weights/moshi/<name>,
// full manifest at /weights/moshi/manifest.json) whose per-shard
// SHA-256 values are pinned. If no manifest is served, the UI
// shows the unpublished state and download stays disabled.
export const MIMI = {
  id: 'mimi',
  name: 'Mimi codec checkpoint',
  file: 'tokenizer-e351c8d8-checkpoint125.safetensors',
  url: '/weights/mimi.safetensors',
  hfUrl: 'https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/tokenizer-e351c8d8-checkpoint125.safetensors',
  size: 384644900,
  sha256: '09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50',
  cache: 'moshi-rs-weights-v1',
};

const CHUNK = 32 * 1024 * 1024;
const STALL_MS = 30000;   // no bytes for this long -> abort + retry chunk
const MAX_TRIES = 4;

const hasCaches = () => typeof caches !== 'undefined';

export async function mimiCached() {
  if (!hasCaches()) return false;
  const cache = await caches.open(MIMI.cache);
  // hfUrl key: entries stored by the pre-proxy build.
  return !!((await cache.match(MIMI.url)) || (await cache.match(MIMI.hfUrl)));
}

export async function storageInfo() {
  try {
    const s = globalThis.navigator?.storage;
    if (!s?.estimate) return null;
    const { usage = 0, quota = 0 } = await s.estimate();
    const persisted = s.persisted ? await s.persisted().catch(() => false) : false;
    return { usage, quota, persisted };
  } catch { return null; }
}

export async function sha256Hex(buf) {
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

function stageError(stage, err) {
  const e = new Error(`${stage}: ${err?.name ? err.name + ': ' : ''}${err?.message || err}`);
  e.stage = stage;
  e.cause = err;
  return e;
}

/// Fetch bytes [start, end] into out at offset start. Retries the chunk
/// on network failure/stall. Returns bytes written.
async function fetchChunk(out, start, end, onBytes, url = MIMI.url, source = 'same-origin proxy', fetchImpl = fetch) {
  let lastErr;
  for (let attempt = 1; attempt <= MAX_TRIES; attempt++) {
    const ctl = new AbortController();
    let stallTimer = null;
    const armStall = () => {
      clearTimeout(stallTimer);
      stallTimer = setTimeout(() => ctl.abort(new Error(`stalled: no bytes for ${STALL_MS / 1000}s`)), STALL_MS);
    };
    try {
      armStall();
      const res = await fetchImpl(url, {
        headers: { Range: `bytes=${start}-${end}` },
        signal: ctl.signal,
      });
      if (res.status !== 206 && !(res.status === 200 && start === 0)) {
        throw new Error(`HTTP ${res.status} for range ${start}-${end}`);
      }
      const want = end - start + 1;
      if (!res.body?.getReader) {
        // Older Safari: no readable stream. Buffer the chunk whole.
        const buf = new Uint8Array(await res.arrayBuffer());
        if (buf.length < want) throw new Error(`short chunk: ${buf.length} < ${want}`);
        out.set(buf.subarray(0, want), start);
        onBytes(want);
        return want;
      }
      const reader = res.body.getReader();
      let got = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        armStall();
        const take = Math.min(value.length, want - got);
        out.set(value.subarray(0, take), start + got);
        got += take;
        onBytes(take);
        if (got >= want) { reader.cancel().catch(() => {}); break; }
      }
      if (got < want) throw new Error(`short chunk: ${got} < ${want} bytes`);
      return got;
    } catch (err) {
      lastErr = err;
      if (attempt < MAX_TRIES) {
        onBytes(0, `chunk ${start}-${end} attempt ${attempt} failed (${err.message || err}) — retrying…`);
        await new Promise((r) => setTimeout(r, 1000 * attempt));
      }
    } finally {
      clearTimeout(stallTimer);
    }
  }
  throw stageError(`download chunk ${start}-${end} [${source}]`, lastErr);
}

/// Last-resort fallback: plain streaming GET (no Range) straight from
/// Hugging Face into the same preallocated buffer. No resume — a
/// failure here is terminal for this attempt.
async function fetchPlainHF(out, onBytes) {
  const ctl = new AbortController();
  let stallTimer = null;
  const armStall = () => {
    clearTimeout(stallTimer);
    stallTimer = setTimeout(
      () => ctl.abort(new Error(`stalled: no bytes for ${STALL_MS / 1000}s`)), STALL_MS);
  };
  try {
    armStall();
    const res = await fetch(MIMI.hfUrl, { signal: ctl.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    if (!res.body?.getReader) {
      const buf = new Uint8Array(await res.arrayBuffer());
      if (buf.length !== MIMI.size) throw new Error(`size ${buf.length} != ${MIMI.size}`);
      out.set(buf);
      onBytes(buf.length);
      return;
    }
    const reader = res.body.getReader();
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      armStall();
      const take = Math.min(value.length, MIMI.size - got);
      out.set(value.subarray(0, take), got);
      got += take;
      onBytes(take);
      if (got >= MIMI.size) { reader.cancel().catch(() => {}); break; }
    }
    if (got < MIMI.size) throw new Error(`short download: ${got} < ${MIMI.size} bytes`);
  } catch (err) {
    throw stageError('download [HF direct fallback]', err);
  } finally {
    clearTimeout(stallTimer);
  }
}

/// Download (or read from cache) the Mimi checkpoint.
/// onProgress(frac, label). Returns ArrayBuffer verified by size +
/// SHA-256. Cache write failure is reported in the label, never fatal.
export async function fetchMimi(onProgress) {
  const mb = (n) => (n / 1048576).toFixed(0);
  let cache = null;
  if (hasCaches()) {
    try { cache = await caches.open(MIMI.cache); } catch { cache = null; }
  }
  if (cache) {
    try {
      const hit = (await cache.match(MIMI.url)) || (await cache.match(MIMI.hfUrl));
      if (hit) {
        onProgress(0.05, 'reading from cache…');
        const buf = await hit.arrayBuffer();
        if (buf.byteLength === MIMI.size) {
          onProgress(0.9, 'verifying cached SHA-256…');
          if (await sha256Hex(buf) === MIMI.sha256) {
            onProgress(1, 'verified (from cache)');
            return buf;
          }
        }
        await cache.delete(MIMI.url).catch(() => {}); // corrupt entry, refetch
        await cache.delete(MIMI.hfUrl).catch(() => {});
        onProgress(0, 'cached copy invalid — downloading fresh…');
      }
    } catch (err) {
      onProgress(0, `cache read failed (${err.message || err}) — downloading…`);
    }
  }

  // Best-effort: ask for persistent storage + check quota headroom so
  // we can skip a doomed 385 MB cache.put instead of dying on it.
  let cacheWorthTrying = !!cache;
  try {
    const s = globalThis.navigator?.storage;
    if (s?.persist) await s.persist().catch(() => false);
    const info = await storageInfo();
    if (info && info.quota > 0 && info.quota - info.usage < MIMI.size * 1.1) {
      cacheWorthTrying = false;
      onProgress(0, `storage quota ${mb(info.quota)} MB too small to cache — download will load without caching`);
    }
  } catch { /* best-effort only */ }

  const out = new Uint8Array(MIMI.size);
  let received = 0;
  const onBytes = (n, note) => {
    received += n;
    onProgress(received / MIMI.size * 0.9,
      note || `downloading ${mb(received)} / ${mb(MIMI.size)} MB`);
  };
  try {
    for (let start = 0; start < MIMI.size; start += CHUNK) {
      const end = Math.min(start + CHUNK, MIMI.size) - 1;
      const before = received;
      await fetchChunk(out, start, end, onBytes);
      received = before + (end - start + 1); // exact, despite retry double-count
      onProgress(received / MIMI.size * 0.9,
        `downloading ${mb(received)} / ${mb(MIMI.size)} MB (same-origin proxy)`);
    }
  } catch (proxyErr) {
    // Same-origin proxy failed after chunk retries. Last resort:
    // plain streaming GET direct from Hugging Face, same buffer.
    received = 0;
    onProgress(0, `same-origin proxy failed (${proxyErr.message || proxyErr}) — ` +
      'falling back to direct Hugging Face download…');
    try {
      await fetchPlainHF(out, (n) => {
        received += n;
        onProgress(received / MIMI.size * 0.9,
          `downloading ${mb(received)} / ${mb(MIMI.size)} MB (HF direct fallback)`);
      });
    } catch (hfErr) {
      const e = new Error(
        `same-origin proxy: ${proxyErr.message || proxyErr} | ` +
        `HF direct fallback: ${hfErr.message || hfErr}`);
      e.stage = 'download [proxy + HF fallback]';
      throw e;
    }
  }

  onProgress(0.95, 'verifying SHA-256…');
  let hash;
  try {
    hash = await sha256Hex(out.buffer);
  } catch (err) {
    throw stageError('SHA-256 verify', err);
  }
  if (hash !== MIMI.sha256) {
    throw new Error(`SHA-256 mismatch: got ${hash}, expected ${MIMI.sha256}`);
  }

  if (cache && cacheWorthTrying) {
    onProgress(0.98, 'verified — caching for next time…');
    try {
      await cache.put(MIMI.url, new Response(out, {
        headers: { 'Content-Type': 'application/octet-stream' },
      }));
      onProgress(1, 'verified + cached');
    } catch (err) {
      // Quota on iOS is the expected case. The bytes are verified and
      // in memory — load proceeds; only persistence is lost.
      onProgress(1, `verified — caching failed (${err.name || 'Error'}: ${err.message || err}); loading anyway, will re-download next visit`);
    }
  } else {
    onProgress(1, 'verified');
  }
  return out.buffer;
}

export async function clearWeights() {
  if (hasCaches()) await caches.delete(MIMI.cache);
}

// ------------------------------------------------------------- tokenizer

export const TOKENIZER = {
  id: 'tokenizer',
  name: 'SentencePiece tokenizer (inner-monologue text)',
  file: 'tokenizer_spm_32k_3.model',
  url: '/weights/tokenizer.model',
  hfUrl: 'https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/tokenizer_spm_32k_3.model',
  size: 552778,
  sha256: '78d4336533ddc26f9acf7250d7fb83492152196c6ea4212c841df76933f18d2d',
  cache: MIMI.cache,
};

export async function tokenizerCached() {
  if (!hasCaches()) return false;
  const cache = await caches.open(TOKENIZER.cache);
  return !!(await cache.match(TOKENIZER.url));
}

/// Download (or read from cache) the tokenizer model, SHA-256
/// verified. Same explicit-tap / best-effort-cache rules as Mimi,
/// just 0.55 MB instead of 385 MB.
export async function fetchTokenizer(onProgress = () => {}) {
  let cache = null;
  if (hasCaches()) {
    try { cache = await caches.open(TOKENIZER.cache); } catch { cache = null; }
  }
  if (cache) {
    const hit = await cache.match(TOKENIZER.url).catch(() => null);
    if (hit) {
      const buf = await hit.arrayBuffer();
      if (buf.byteLength === TOKENIZER.size && await sha256Hex(buf) === TOKENIZER.sha256) {
        onProgress(1, 'tokenizer verified (from cache)');
        return buf;
      }
      await cache.delete(TOKENIZER.url).catch(() => {});
    }
  }
  const out = new Uint8Array(TOKENIZER.size);
  await fetchChunk(out, 0, TOKENIZER.size - 1,
    (n) => onProgress(n / TOKENIZER.size * 0.9, 'downloading tokenizer…'),
    TOKENIZER.url, 'same-origin proxy');
  onProgress(0.95, 'verifying tokenizer SHA-256…');
  const hash = await sha256Hex(out.buffer);
  if (hash !== TOKENIZER.sha256) {
    throw new Error(`tokenizer SHA-256 mismatch: got ${hash}, expected ${TOKENIZER.sha256}`);
  }
  if (cache) {
    try {
      await cache.put(TOKENIZER.url, new Response(out, {
        headers: { 'Content-Type': 'application/octet-stream' },
      }));
    } catch { /* best-effort */ }
  }
  onProgress(1, 'tokenizer verified');
  return out.buffer;
}

// ------------------------------------------------------- Moshi 7B shards

/// Exact Q4_K shard plan (moshi-cli q4k-plan; docs/Q4K-SHARDS.md).
/// Policy: embeddings/heads Q8_0 verbatim, norms F32, matrices Q4_K.
/// sha256 values are null until `moshi-cli convert-q4k` has run on
/// the real Q8 checkpoint and the shards are published — pin them
/// from that conversion's manifest.json here (and set published).
export const MOSHI_Q4K = {
  id: 'moshi-7b-q4k',
  name: 'Moshi 7B Q4_K shards',
  published: true,
  maxShardBytes: 512 * 1024 * 1024,
  totalBytes: 4555981568,
  cache: MIMI.cache,
  shards: [
    { file: 'moshi-q4k-000.bin', size: 513237248, tensors: 30, sha256: '45c89472cb36e341c48a692ad0a2a58f2b1eb115208970cc4860b40174ea20ac' },
    { file: 'moshi-q4k-001.bin', size: 500318208, tensors: 27, sha256: '169629db70b536045b4e04fb23e0ae83072a0d4b11843a52bf2bb43331aa7aa9' },
    { file: 'moshi-q4k-002.bin', size: 514457600, tensors: 25, sha256: '883a3e86f7e27834c16f28388afb331355ab32a269c557d3521dc04f18d5c773' },
    { file: 'moshi-q4k-003.bin', size: 526286848, tensors: 29, sha256: '1b373da860c304ece63c4ad9f27309304794d114b039b7e2d58fada1c16fa4fb' },
    { file: 'moshi-q4k-004.bin', size: 514457600, tensors: 25, sha256: '4ecd4998a13eb8683b605d1f44b92c6d08360ed399d264b39dc1202ed8c210cc' },
    { file: 'moshi-q4k-005.bin', size: 526286848, tensors: 29, sha256: '215226b882e926dc5bca9aa25eb0c78e0f94bec5cee4147bd4df9fd539f14d8a' },
    { file: 'moshi-q4k-006.bin', size: 514457600, tensors: 25, sha256: '25cab6dd147ee4498be4f54019cd2180a9ab3ab658f32eb1f30fbf46075e0486' },
    { file: 'moshi-q4k-007.bin', size: 512147456, tensors: 21, sha256: 'c3142612d52773d096adc97c001213003e38e7ca47b1dc18190fe1a6d24423ce' },
    { file: 'moshi-q4k-008.bin', size: 434332160, tensors: 312, sha256: '70b5e5ab2de9e8724f3ad2c0433d09c903b8d80cb2b9ff55927cd8c7c686238d' },
  ].map((s) => ({ ...s, url: `/weights/moshi/${s.file}` })),
  blockers: [
    'device verification pending: the 7B WebGPU path has not run on a real GPU yet — frame time vs the 80 ms budget is unmeasured until then',
    'desktop Chrome/Edge with discrete/Apple-Silicon GPU target; phone likely cannot hold ~6.1GB GPU resident',
    'shard provenance: shards must come from moshi-cli convert-q4k on the real Q8 checkpoint with SHA-256 pinned in the published manifest; unpublished or unpinned shards never download',
    'Mimi codec is CPU f32 and above the 80 ms frame budget on most hardware; stale frames are dropped and lag is shown',
    'browser storage: 4.556 GB shards + 385 MB Mimi may exceed Cache API quota or be evicted (esp. iOS) — caching is best-effort and failures are surfaced',
    'temperature/top-k are not wired to the 7B sampler (the Moshi7B WASM contract exposes no sampling setter yet)',
  ],
};

/// Sequential shard download: one shard in JS memory at a time,
/// chunked Range fetch (per-chunk retry; whole verified shards are
/// reused from the Cache API on a later attempt, so resume is
/// shard-granular best-effort — a partially downloaded shard is
/// not persisted), SHA-256 verified per shard against the pinned
/// manifest, best-effort Cache API persistence (quota/eviction
/// failures are collected in result.cacheErrors and reported via
/// progress, never silently swallowed, but do not fail a verified
/// download). Each verified shard is handed to
/// onShard(index, Uint8Array) — the Moshi7B.add_shard hook — and
/// the JS bytes are released before the next shard; all shards are
/// never held in heap together. Refuses to start while any shard
/// sha256 is unpinned. onProgress(frac, label, detail) where
/// detail = {shardIndex, shardFrac, totalFrac, doneBytes,
/// totalBytes}. Dependencies injectable for Node tests.
/// Returns {shards, totalBytes, verified, cacheErrors, warnings}.
export async function fetchMoshiShards(onProgress = () => {}, {
  manifest = MOSHI_Q4K,
  fetchImpl = fetch,
  cacheStorage = hasCaches() ? caches : null,
  onShard = null,
} = {}) {
  const unpinned = manifest.shards.filter((s) => !/^[0-9a-f]{64}$/.test(s.sha256 || ''));
  if (unpinned.length > 0) {
    const e = new Error(
      `Moshi Q4_K shards are not published yet (${unpinned.length}/${manifest.shards.length} ` +
      'shard SHA-256 values unpinned) — run moshi-cli convert-q4k on the Q8 checkpoint, ' +
      'publish the shards, and pin the manifest hashes before downloading');
    e.stage = 'moshi shards not published';
    throw e;
  }
  let cache = null;
  if (cacheStorage) {
    try { cache = await cacheStorage.open(manifest.cache); } catch { cache = null; }
  }
  const total = manifest.shards.reduce((n, s) => n + s.size, 0);
  let doneBytes = 0;
  const cacheErrors = [];
  const warnings = [];
  const detail = (i, received) => ({
    shardIndex: i,
    shardFrac: manifest.shards[i]?.size ? Math.min(1, received / manifest.shards[i].size) : 1,
    totalFrac: total ? Math.min(1, (doneBytes + Math.min(received, manifest.shards[i]?.size || 0)) / total) : 1,
    doneBytes: doneBytes + Math.min(received, manifest.shards[i]?.size || 0),
    totalBytes: total,
  });
  const report = (label, i = manifest.shards.length - 1, received = manifest.shards[i]?.size || 0) => {
    const d = detail(i, received);
    onProgress(d.totalFrac, label, d);
  };
  if (cache) {
    const warn = cacheQuotaWarning(await storageInfo().catch(() => null), total);
    if (warn) { warnings.push(warn); report(warn, 0, 0); }
  }

  for (let i = 0; i < manifest.shards.length; i++) {
    const shard = manifest.shards[i];
    const label = `shard ${i + 1}/${manifest.shards.length} ${shard.file || shard.name}`;
    shard.url = shard.url || `/weights/moshi/${shard.name || shard.file}`;
    let buf = null;
    if (cache) {
      const hit = await cache.match(shard.url).catch(() => null);
      if (hit) {
        const cached = await hit.arrayBuffer();
        if (cached.byteLength === shard.size && await sha256Hex(cached) === shard.sha256) {
          buf = cached;
          report(`${label}: verified (from cache)`, i, shard.size);
        } else {
          await cache.delete(shard.url).catch(() => {});
          report(`${label}: cached copy invalid — downloading fresh…`, i, 0);
        }
      }
    }
    if (!buf) {
      const out = new Uint8Array(shard.size);
      let received = 0;
      for (let start = 0; start < shard.size; start += CHUNK) {
        const end = Math.min(start + CHUNK, shard.size) - 1;
        const before = received;
        await fetchChunk(out, start, end, (n, note) => {
          received += n;
          const d = detail(i, received);
          onProgress(d.totalFrac,
            note || `${label}: downloading ${(Math.min(received, shard.size) / 1048576).toFixed(0)} / ${(shard.size / 1048576).toFixed(0)} MB ` +
              `(total ${(d.doneBytes / 1e9).toFixed(2)} / ${(total / 1e9).toFixed(2)} GB)`, d);
        }, shard.url, 'same-origin proxy', fetchImpl);
        received = before + (end - start + 1);
      }
      report(`${label}: verifying SHA-256…`, i, shard.size);
      const hash = await sha256Hex(out.buffer);
      if (hash !== shard.sha256) {
        const e = new Error(`${label} SHA-256 mismatch: got ${hash}, expected ${shard.sha256}`);
        e.stage = 'moshi shard verify';
        throw e;
      }
      buf = out.buffer;
      if (cache) {
        try {
          await cache.put(shard.url, new Response(new Uint8Array(buf), {
            headers: { 'Content-Type': 'application/octet-stream' },
          }));
        } catch (err) {
          const msg = `${label}: verified — Cache API put failed (${err.name || 'Error'}: ${err.message || err}); ` +
            'continuing without persistence for this shard (quota/eviction — it will re-download next visit)';
          cacheErrors.push(msg);
          report(msg, i, shard.size);
        }
      }
    }
    doneBytes += shard.size;
    report(`${label}: verified — uploading to GPU…`, i, shard.size);
    if (onShard) await onShard(i, new Uint8Array(buf));
    buf = null; // release JS bytes before the next shard: one shard resident
  }
  onProgress(1, `all ${manifest.shards.length} shards verified (${(total / 1e9).toFixed(2)} GB)` +
    (cacheErrors.length ? ` — ${cacheErrors.length} shard(s) could not be cached (see warnings)` : ''),
    detail(manifest.shards.length - 1, manifest.shards.at(-1)?.size || 0));
  return { shards: manifest.shards.length, totalBytes: total, verified: true, cacheErrors, warnings };
}

/// How many planned shards are already in the Cache API (presence
/// only; fetchMoshiShards re-verifies hashes before use).
export async function moshiShardsCachedCount(manifest = MOSHI_Q4K) {
  if (!hasCaches()) return 0;
  const cache = await caches.open(manifest.cache || MOSHI_Q4K.cache);
  let n = 0;
  for (const shard of manifest.shards) {
    shard.url = shard.url || `/weights/moshi/${shard.name || shard.file}`;
    if (await cache.match(shard.url).catch(() => null)) n++;
  }
  return n;
}

// ------------------------------------------- 7B manifest / gate (pure)

export function formatBytes(n) {
  if (!Number.isFinite(n) || n < 0) return '—';
  if (n >= 1e9) return `${(n / 1e9).toFixed(3)} GB`;
  if (n >= 1048576) return `${(n / 1048576).toFixed(0)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${n} B`;
}

/// Pure progress math for the shard panel (clamped, NaN-safe).
export function shardProgress({ completedBytes = 0, currentReceived = 0, currentSize = 0, totalBytes = 0 } = {}) {
  const done = Math.max(0, completedBytes) + Math.min(Math.max(0, currentReceived), Math.max(0, currentSize));
  return {
    doneBytes: totalBytes > 0 ? Math.min(done, totalBytes) : done,
    totalFrac: totalBytes > 0 ? Math.min(1, done / totalBytes) : 0,
    shardFrac: currentSize > 0 ? Math.min(1, Math.max(0, currentReceived) / currentSize) : 0,
  };
}

/// Parse + validate a published shard manifest summary
/// ({shards:[{name,size,sha256}], total, ...}; `file` accepted as
/// an alias for `name`, `totalBytes` for `total`). Throws with a
/// specific reason on anything malformed — a broken manifest must
/// never start a multi-GB download. Shard names must be bare
/// basenames: bytes are fetched same-origin at
/// /weights/moshi/<name>, so path traversal is rejected outright.
export function parseShardManifest(input, { source = 'manifest' } = {}) {
  const obj = typeof input === 'string' ? JSON.parse(input) : input;
  if (!obj || typeof obj !== 'object' || !Array.isArray(obj.shards) || obj.shards.length === 0) {
    throw new Error(`${source}: no non-empty "shards" array`);
  }
  const seen = new Set();
  const shards = obj.shards.map((s, i) => {
    const name = s?.name || s?.file;
    if (typeof name !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name) || name.includes('..')) {
      throw new Error(`${source}: shard ${i} has unsafe/missing name ${JSON.stringify(name)}`);
    }
    if (seen.has(name)) throw new Error(`${source}: duplicate shard name ${name}`);
    seen.add(name);
    if (!Number.isSafeInteger(s.size) || s.size <= 0) {
      throw new Error(`${source}: shard ${name} has invalid size ${JSON.stringify(s.size)}`);
    }
    const sha256 = typeof s.sha256 === 'string' ? s.sha256.toLowerCase() : '';
    if (!/^[0-9a-f]{64}$/.test(sha256)) {
      throw new Error(`${source}: shard ${name} SHA-256 is not pinned (got ${JSON.stringify(s.sha256)})`);
    }
    return {
      name, file: name, url: `/weights/moshi/${name}`,
      size: s.size, sha256,
      tensors: Number.isSafeInteger(s.tensors) ? s.tensors : null,
    };
  });
  const totalBytes = shards.reduce((n, s) => n + s.size, 0);
  const declared = obj.total ?? obj.totalBytes ?? obj.total_bytes;
  if (declared != null && declared !== totalBytes) {
    throw new Error(`${source}: declared total ${declared} != sum of shard sizes ${totalBytes}`);
  }
  return {
    published: true, source, shards, totalBytes, total: totalBytes,
    cache: MOSHI_Q4K.cache, raw: obj,
  };
}

/// Fetch the published shard manifest, defensively. Tries the
/// summary (moshi-shards.json, same directory as the app) then the
/// full manifest (/weights/moshi/manifest.json). 404 on both is
/// the expected unpublished state, not an error. A served but
/// malformed manifest is an error state (published-but-broken).
/// Never downloads shard bytes.
export async function fetchShardManifest({
  fetchImpl = fetch,
  urls = ['moshi-shards.json', '/weights/moshi/manifest.json'],
} = {}) {
  const notes = [];
  for (const url of urls) {
    let res;
    try {
      res = await fetchImpl(url, { headers: { Accept: 'application/json' } });
    } catch (err) {
      notes.push(`${url}: ${err.message || err}`);
      continue;
    }
    if (res.status === 404) { notes.push(`${url}: 404`); continue; }
    if (!res.ok) { notes.push(`${url}: HTTP ${res.status}`); continue; }
    try {
      const manifest = parseShardManifest(await res.text(), { source: url });
      return { state: 'published', manifest, notes };
    } catch (err) {
      return { state: 'error', reason: `published manifest is invalid — ${err.message || err}`, notes };
    }
  }
  const only404 = notes.every((n) => n.endsWith(': 404'));
  return only404
    ? { state: 'unpublished', reason: 'shards not published yet (moshi-shards.json and /weights/moshi/manifest.json both 404)', notes }
    : { state: 'error', reason: `could not fetch shard manifest (${notes.join('; ')})`, notes };
}

/// JSON text to hand Moshi7B.init(manifestJson): prefer the full
/// converter manifest at /weights/moshi/manifest.json; fall back
/// to the summary JSON if only that is served.
export async function fetchInitManifestJson(manifest, { fetchImpl = fetch } = {}) {
  try {
    const res = await fetchImpl('/weights/moshi/manifest.json', { headers: { Accept: 'application/json' } });
    if (res.ok) return await res.text();
  } catch { /* fall through to summary */ }
  return JSON.stringify(manifest.raw ?? manifest);
}

/// Normalize moshi7b_capability() output (JSON string per the
/// Track 1 contract; object tolerated). Anything unparseable is
/// unsupported with the parse failure as the reason — never fake
/// an enable.
export function parseCapability(input) {
  let obj = input;
  if (typeof input === 'string') {
    try { obj = JSON.parse(input); } catch (err) {
      return { supported: false, reason: `capability check returned unparseable JSON (${err.message})`,
        maxBufferSize: null, maxStorageBufferBindingSize: null, adapter: null };
    }
  }
  if (!obj || typeof obj !== 'object') {
    return { supported: false, reason: 'capability check returned no result',
      maxBufferSize: null, maxStorageBufferBindingSize: null, adapter: null };
  }
  const num = (v) => (Number.isFinite(v) && v > 0 ? v : null);
  return {
    supported: obj.supported === true,
    reason: typeof obj.reason === 'string' && obj.reason ? obj.reason
      : (obj.supported === true ? 'WebGPU adapter and limits OK' : 'WebGPU unsupported (no reason given)'),
    maxBufferSize: num(obj.maxBufferSize),
    maxStorageBufferBindingSize: num(obj.maxStorageBufferBindingSize),
    adapter: typeof obj.adapter === 'string' && obj.adapter ? obj.adapter : null,
  };
}

/// The 7B gate, pure: mode enables only when capability is
/// supported AND Mimi is loaded AND shards are downloaded into
/// Moshi7B (shardsState 'loaded'). Download additionally requires
/// a published manifest and Mimi first (so the 4.556 GB tap never
/// silently pulls the codec too). reasons[] explains every
/// missing piece in UI order.
export function sevenBGate({ capability, manifestState, mimiLoaded, shardsState } = {}) {
  const cap = capability || { supported: false, reason: 'capability check has not run yet' };
  const reasons = [];
  if (!cap.supported) reasons.push(`WebGPU: ${cap.reason}`);
  if (manifestState === 'unpublished') reasons.push('shards not published yet — no pinned manifest is served');
  else if (manifestState === 'error') reasons.push('shard manifest could not be loaded/validated');
  else if (manifestState !== 'published') reasons.push('shard manifest not checked yet');
  if (!mimiLoaded) reasons.push('Mimi codec not loaded — download & load it first');
  if (shardsState === 'downloading') reasons.push('shards downloading / uploading to GPU…');
  else if (shardsState === 'error') reasons.push('shard download/load failed — see error below, tap to retry (cached shards are reused)');
  else if (shardsState !== 'loaded') reasons.push('shards not downloaded yet');
  const canDownload = cap.supported && manifestState === 'published' && !!mimiLoaded
    && shardsState !== 'downloading' && shardsState !== 'loaded';
  const canEnableMode = cap.supported && !!mimiLoaded && shardsState === 'loaded';
  return { canDownload, canEnableMode, reasons: canEnableMode ? [] : reasons };
}

/// Warning when Cache API quota cannot hold the shards; caching
/// is best-effort, so this warns, never blocks.
export function cacheQuotaWarning(info, totalBytes) {
  if (!info || !(info.quota > 0) || !(totalBytes > 0)) return null;
  const free = info.quota - (info.usage || 0);
  if (free >= totalBytes * 1.05) return null;
  return `browser storage quota ${formatBytes(info.quota)} (${formatBytes(Math.max(0, free))} free) ` +
    `cannot cache ${formatBytes(totalBytes)} of shards — download can still load into GPU, ` +
    'but shards may not persist / may be evicted and re-download next visit';
}

// --------------------------------- SentencePiece detokenizer (JS mirror)
//
// Mirrors crates/moshi-core/src/detokenizer.rs semantics exactly:
// NORMAL pieces with U+2581 -> space, CONTROL/UNUSED and the
// model-level pad id (== vocab size, 32000) render empty, BYTE
// pieces (<0xXX>) accumulate and UTF-8-decode as a run with an
// incomplete tail held across pushes, UNKNOWN / beyond-vocab
// render U+FFFD. Needed because the WASM AppCore only
// detokenizes tiny-engine tokens (last_text_piece); if Track 1
// adds a detokenize(token) export the app prefers it and this is
// the fallback. Decode only, no encoder.

function spmReader(bytes) {
  let pos = 0;
  const varint = () => {
    let result = 0n, shift = 0n;
    for (;;) {
      if (pos >= bytes.length) throw new Error('truncated SentencePiece protobuf');
      const b = bytes[pos++];
      result |= BigInt(b & 0x7f) << shift;
      if (!(b & 0x80)) return result;
      shift += 7n;
      if (shift > 70n) throw new Error('oversized varint in SentencePiece protobuf');
    }
  };
  const take = (n) => {
    if (pos + n > bytes.length) throw new Error('truncated SentencePiece protobuf');
    const out = bytes.subarray(pos, pos + n);
    pos += n;
    return out;
  };
  return {
    get done() { return pos >= bytes.length; },
    next() {
      const tag = varint();
      const field = Number(tag >> 3n), wire = Number(tag & 7n);
      if (wire === 0) return [field, varint()];
      if (wire === 1) return [field, take(8)];
      if (wire === 5) return [field, take(4)];
      if (wire === 2) return [field, take(Number(varint()))];
      throw new Error(`invalid protobuf wire type ${wire} in SentencePiece model`);
    },
  };
}

export function parseSentencePiecePieces(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const dec = new TextDecoder('utf-8', { fatal: true });
  const pieces = [];
  const r = spmReader(u8);
  while (!r.done) {
    const [field, value] = r.next();
    if (field !== 1 || !(value instanceof Uint8Array)) continue; // pieces only
    let text = '', ty = 1;
    const sub = spmReader(value);
    while (!sub.done) {
      const [f, v] = sub.next();
      if (f === 1 && v instanceof Uint8Array) text = dec.decode(v);
      else if (f === 3 && typeof v === 'bigint') ty = Number(v);
    }
    pieces.push({ text, ty });
  }
  if (pieces.length === 0) throw new Error('no pieces in SentencePiece model (not a tokenizer.model?)');
  return pieces;
}

export function createDetokenizer(bytes) {
  const pieces = parseSentencePiecePieces(bytes);
  let pending = [];
  const flush = () => {
    if (!pending.length) return '';
    const out = new TextDecoder('utf-8').decode(new Uint8Array(pending));
    pending = [];
    return out;
  };
  const drainValidUtf8 = () => {
    // Rust parity: emit valid prefix, hold an incomplete multi-byte
    // tail, flush lossy immediately if definitively invalid.
    let valid = 0;
    for (let n = pending.length; n > 0; n--) {
      try {
        new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(pending.slice(0, n)));
        valid = n;
        break;
      } catch { /* try shorter prefix */ }
    }
    const tail = pending.slice(valid);
    const lead = tail[0];
    const need = lead >= 0xf0 && lead <= 0xf4 ? 4 : lead >= 0xe0 && lead <= 0xef ? 3 : lead >= 0xc2 && lead <= 0xdf ? 2 : 0;
    const incomplete = need > tail.length
      && tail.slice(1).every((b) => (b & 0xc0) === 0x80);
    if (tail.length && !incomplete) return flush();
    const out = new TextDecoder('utf-8').decode(new Uint8Array(pending.slice(0, valid)));
    pending = tail;
    return out;
  };
  return {
    vocabSize: pieces.length,
    reset() { pending = []; },
    flush,
    push(id) {
      if (id === pieces.length) return ''; // Moshi text pad (32000)
      const piece = pieces[id];
      if (!piece) return '\ufffd';
      if (piece.ty === 3 || piece.ty === 5) return ''; // CONTROL / UNUSED
      if (piece.ty === 2) return flush() + '\ufffd'; // UNKNOWN
      if (piece.ty === 6) { // BYTE
        const m = /^<0x([0-9A-Fa-f]{2})>$/.exec(piece.text);
        if (!m) return flush() + '\ufffd';
        pending.push(parseInt(m[1], 16));
        return drainValidUtf8();
      }
      return flush() + piece.text.replaceAll('\u2581', ' ');
    },
  };
}
