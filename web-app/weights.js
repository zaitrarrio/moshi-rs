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
// today) and the Moshi 7B Q4_K shard plan + download scaffold. The
// shard plan numbers are exact (computed from the verified
// 523-tensor manifest; `moshi-cli q4k-plan`, docs/Q4K-SHARDS.md),
// but the shards themselves are NOT published yet: every sha256 is
// null and fetchMoshiShards refuses to start until they are pinned
// from a real conversion manifest. 7B start stays disabled in the
// UI regardless — see MOSHI_Q4K.blockers.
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
  published: false,
  maxShardBytes: 512 * 1024 * 1024,
  totalBytes: 4555981568,
  cache: MIMI.cache,
  shards: [
    { file: 'moshi-q4k-000.bin', size: 513237248, tensors: 30, sha256: null },
    { file: 'moshi-q4k-001.bin', size: 500318208, tensors: 27, sha256: null },
    { file: 'moshi-q4k-002.bin', size: 514457600, tensors: 25, sha256: null },
    { file: 'moshi-q4k-003.bin', size: 526286848, tensors: 29, sha256: null },
    { file: 'moshi-q4k-004.bin', size: 514457600, tensors: 25, sha256: null },
    { file: 'moshi-q4k-005.bin', size: 526286848, tensors: 29, sha256: null },
    { file: 'moshi-q4k-006.bin', size: 514457600, tensors: 25, sha256: null },
    { file: 'moshi-q4k-007.bin', size: 512147456, tensors: 21, sha256: null },
    { file: 'moshi-q4k-008.bin', size: 434332160, tensors: 312, sha256: null },
  ].map((s) => ({ ...s, url: `/weights/moshi/${s.file}` })),
  blockers: [
    'shards not published: convert-q4k has not run on the real Q8 checkpoint, no shard host, sha256 unpinned',
    'mixed-quant GPU forward not wired: embeddings/heads are Q8_0, matrices Q4_K, norms F32 — embed-sum kernel is f32-only today',
    'GPU forward never run on hardware (no adapter in the build VM); frame time vs the 80 ms budget unmeasured',
    'GPU-side temperature/top-k sampling not implemented (argmax only)',
    'Mimi codec is CPU f32 and above the 80 ms frame budget on most hardware',
    'browser storage: 4.56 GB shards + 385 MB Mimi exceeds many Cache API quotas (esp. iOS)',
  ],
};

/// Sequential shard download scaffold: one shard in memory at a
/// time, chunked Range fetch into a preallocated buffer, SHA-256
/// verified per shard, best-effort Cache API persistence, each
/// verified shard handed to onShard(index, arrayBuffer) (the future
/// GPU-upload hook) and then released. Refuses to start while any
/// shard sha256 is unpinned, so it can never pull 4.56 GB of
/// unverifiable bytes. Dependencies injectable for Node tests.
/// Returns {shards, totalBytes, verified: true}.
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
  const report = (label) => onProgress(total ? doneBytes / total : 1, label);

  for (let i = 0; i < manifest.shards.length; i++) {
    const shard = manifest.shards[i];
    const label = `shard ${i + 1}/${manifest.shards.length} ${shard.file}`;
    let buf = null;
    if (cache) {
      const hit = await cache.match(shard.url).catch(() => null);
      if (hit) {
        const cached = await hit.arrayBuffer();
        if (cached.byteLength === shard.size && await sha256Hex(cached) === shard.sha256) {
          buf = cached;
          report(`${label}: verified (from cache)`);
        } else {
          await cache.delete(shard.url).catch(() => {});
          report(`${label}: cached copy invalid — downloading fresh…`);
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
          onProgress((doneBytes + Math.min(received, shard.size)) / total,
            note || `${label}: downloading ${(received / 1048576).toFixed(0)} / ${(shard.size / 1048576).toFixed(0)} MB`);
        }, shard.url, 'same-origin proxy', fetchImpl);
        received = before + (end - start + 1);
      }
      report(`${label}: verifying SHA-256…`);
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
          report(`${label}: verified — caching failed (${err.name || 'Error'}); continuing without persistence`);
        }
      }
    }
    doneBytes += shard.size;
    report(`${label}: verified`);
    if (onShard) await onShard(i, buf);
    buf = null; // release before the next shard: one shard resident
  }
  onProgress(1, `all ${manifest.shards.length} shards verified (${(total / 1e9).toFixed(2)} GB)`);
  return { shards: manifest.shards.length, totalBytes: total, verified: true };
}

/// How many planned shards are already in the Cache API (presence
/// only; fetchMoshiShards re-verifies hashes before use).
export async function moshiShardsCachedCount() {
  if (!hasCaches()) return 0;
  const cache = await caches.open(MOSHI_Q4K.cache);
  let n = 0;
  for (const shard of MOSHI_Q4K.shards) {
    if (await cache.match(shard.url).catch(() => null)) n++;
  }
  return n;
}
