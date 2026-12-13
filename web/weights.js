// Weight shard loader design (not exercised by the v0.1 demo: no real
// weights are fetched). When the 7B checkpoint lands in the browser it
// arrives as shards of <512 MB each — sts-web's lesson was that only one
// raw shard should be resident in WASM memory at a time, processed
// incrementally, with the rest in the Cache API.
//
// Manifest shape (produced by the packaging step, pinned to a revision so
// a cache entry can never silently serve a different model):
//   { model: "moshika-q8", revision: "<commit>",
//     shards: [{ url, bytes, sha256 }] }   // sha256 hex, may be null in dev
//
// Cache name embeds model+revision: a new revision is a new cache, the
// old one is deleted on success. Integrity: SHA-256 via crypto.subtle
// when the manifest carries it; a null hash logs a loud warning and is
// only acceptable for local dev shards.

export const MAX_SHARD_BYTES = 512 * 1024 * 1024;

export function cacheName(manifest) {
  return `moshi-weights-${manifest.model}-${manifest.revision}`;
}

/**
 * Fetch (or read from Cache API) every shard sequentially, reporting
 * progress, and hand each shard's bytes to `onShard(index, arrayBuffer)`
 * before fetching the next — the caller copies tensors out and drops the
 * buffer, so peak raw-shard memory stays at one shard.
 */
export async function loadShards(manifest, { onProgress, onShard } = {}) {
  for (const s of manifest.shards) {
    if (s.bytes > MAX_SHARD_BYTES) {
      throw new Error(`shard ${s.url} is ${s.bytes} bytes; cap is ${MAX_SHARD_BYTES}`);
    }
  }
  const total = manifest.shards.reduce((a, s) => a + s.bytes, 0);
  let loaded = 0;
  const cache = typeof caches !== 'undefined' ? await caches.open(cacheName(manifest)) : null;
  if (!cache) console.warn('[weights] Cache API unavailable (needs secure context); refetching every load');

  for (let i = 0; i < manifest.shards.length; i++) {
    const shard = manifest.shards[i];
    let response = cache ? await cache.match(shard.url) : null;
    const cached = !!response;
    if (!response) {
      response = await fetch(shard.url);
      if (!response.ok) throw new Error(`fetch ${shard.url}: HTTP ${response.status}`);
      if (cache) {
        // Clone before consuming; a quota failure must not fail the load.
        try { await cache.put(shard.url, response.clone()); }
        catch (e) { console.warn('[weights] cache put failed (quota?):', e); }
      }
    }
    const buf = await response.arrayBuffer();
    if (buf.byteLength !== shard.bytes) {
      throw new Error(`shard ${shard.url}: got ${buf.byteLength} bytes, manifest says ${shard.bytes}`);
    }
    await verifyIntegrity(shard, buf);
    loaded += buf.byteLength;
    onProgress?.({ shard: i, shards: manifest.shards.length, loaded, total, cached });
    await onShard?.(i, buf); // caller must not retain buf past this call
  }
  return { total };
}

async function verifyIntegrity(shard, buf) {
  if (!shard.sha256) {
    console.warn(`[weights] NO integrity hash for ${shard.url} — dev manifest only, do not ship`);
    return;
  }
  const digest = await crypto.subtle.digest('SHA-256', buf);
  const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
  if (hex !== shard.sha256.toLowerCase()) {
    throw new Error(`shard ${shard.url}: SHA-256 mismatch (got ${hex})`);
  }
}

/** Delete every moshi weight cache except `keep` (a cacheName). */
export async function pruneOldCaches(keep) {
  if (typeof caches === 'undefined') return;
  for (const name of await caches.keys()) {
    if (name.startsWith('moshi-weights-') && name !== keep) await caches.delete(name);
  }
}
