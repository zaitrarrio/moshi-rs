// Weights manager: explicit-tap downloads only, Cache API persistence,
// size + SHA-256 verification. Nothing downloads automatically.
export const MIMI = {
  id: 'mimi',
  name: 'Mimi codec checkpoint',
  file: 'tokenizer-e351c8d8-checkpoint125.safetensors',
  url: 'https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/tokenizer-e351c8d8-checkpoint125.safetensors',
  size: 384644900,
  sha256: '09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50',
  cache: 'moshi-rs-weights-v1',
};

export async function mimiCached() {
  if (!('caches' in window)) return false;
  const cache = await caches.open(MIMI.cache);
  return !!(await cache.match(MIMI.url));
}

async function sha256Hex(buf) {
  const digest = await crypto.subtle.digest('SHA-256', buf);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/// Download (or read from cache) the Mimi checkpoint. onProgress(frac, label).
/// Returns ArrayBuffer verified by size + SHA-256.
export async function fetchMimi(onProgress) {
  const cache = 'caches' in window ? await caches.open(MIMI.cache) : null;
  if (cache) {
    const hit = await cache.match(MIMI.url);
    if (hit) {
      onProgress(0.9, 'reading from cache…');
      const buf = await hit.arrayBuffer();
      if (buf.byteLength === MIMI.size) return buf;
      await cache.delete(MIMI.url); // corrupt entry, refetch
    }
  }
  const res = await fetch(MIMI.url);
  if (!res.ok) throw new Error(`download failed: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received / MIMI.size * 0.9,
      `downloading ${(received / 1048576).toFixed(0)} / ${(MIMI.size / 1048576).toFixed(0)} MB`);
  }
  const buf = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  if (buf.byteLength !== MIMI.size) {
    throw new Error(`size mismatch: got ${buf.byteLength}, expected ${MIMI.size}`);
  }
  onProgress(0.95, 'verifying SHA-256…');
  const hash = await sha256Hex(buf.buffer);
  if (hash !== MIMI.sha256) throw new Error(`SHA-256 mismatch: ${hash}`);
  if (cache) {
    await cache.put(MIMI.url, new Response(buf.buffer.slice(0), {
      headers: { 'Content-Type': 'application/octet-stream' },
    }));
  }
  onProgress(1, 'verified');
  return buf.buffer;
}

export async function clearWeights() {
  if ('caches' in window) await caches.delete(MIMI.cache);
}
