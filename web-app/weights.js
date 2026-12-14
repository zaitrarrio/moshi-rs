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

async function sha256Hex(buf) {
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
async function fetchChunk(out, start, end, onBytes, url = MIMI.url, source = 'same-origin proxy') {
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
      const res = await fetch(url, {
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
