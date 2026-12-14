// Cloudflare Worker entry for moshi-rs-app.
//
// Why this exists: Safari on iPhone fails the browser-direct fetch of
// the Mimi checkpoint from Hugging Face ("TypeError: Load failed" on
// chunk 0) — the cross-origin redirect chain (huggingface.co -> signed
// us.aws.cdn.hf.co URL) with a Range header under COEP require-corp
// is more than it will do. So the checkpoint is proxied same-origin:
//   GET|HEAD /weights/mimi.safetensors
// fetches the HF resolve URL server-side, follows the redirect, and
// streams the body back with Range passthrough. Everything else is
// static assets (see wrangler.toml run_worker_first).
//
// Note: worker.js in this dir is the *Web* Worker (WASM engine);
// this file is the Cloudflare Worker. Do not confuse them.
//
// Routes (all same-origin, Range passthrough, GET|HEAD only):
//   /weights/mimi.safetensors   -> HF Mimi checkpoint (real, live)
//   /weights/tokenizer.model    -> HF SentencePiece tokenizer (real)
//   /weights/moshi/<shard>      -> Moshi 7B Q4_K shards from the
//     moshi-rs-weights R2 bucket (binding MOSHI_WEIGHTS, keys under
//     moshi/moshika-q4k/). Shard names are whitelisted against the
//     exact plan in weights.js plus manifest.json — this is never
//     an open proxy. Pinned sizes/SHA-256: moshi-shards.json.

import { MOSHI_Q4K, TOKENIZER } from './weights.js';

export const MIMI_UPSTREAM =
  'https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/' +
  'tokenizer-e351c8d8-checkpoint125.safetensors';
export const MIMI_SIZE = 384644900;
export const WEIGHTS_PATH = '/weights/mimi.safetensors';
export const TOKENIZER_PATH = '/weights/tokenizer.model';
export const TOKENIZER_UPSTREAM = TOKENIZER.hfUrl;
export const TOKENIZER_SIZE = TOKENIZER.size;
export const MOSHI_SHARD_PREFIX = '/weights/moshi/';
/// R2 bucket `moshi-rs-weights` (binding MOSHI_WEIGHTS in
/// wrangler.toml), keys under `moshi/moshika-q4k/`. Shards exceed
/// both wrangler's 300 MiB put limit and the Cloudflare API's
/// request-body limit (413 at 320 MiB, verified 2026-12-14), and no
/// S3 credentials are available, so each shard is stored as
/// 256 MiB part objects `<file>.part0`, `<file>.part1`, ... and
/// this Worker stitches Range reads across parts. manifest.json is
/// a single small object. Part layout is pinned in
/// moshi-shards.json.
export const MOSHI_R2_KEY_PREFIX = 'moshi/moshika-q4k/';
export const MOSHI_PART_SIZE = 256 * 1024 * 1024;

/// Part objects covering bytes [start, end] of a shard:
/// [{key, offset, length}] with offset relative to the part.
export function moshiPartsFor(file, start, end) {
  const parts = [];
  let pos = start;
  while (pos <= end) {
    const idx = Math.floor(pos / MOSHI_PART_SIZE);
    const partStart = idx * MOSHI_PART_SIZE;
    const take = Math.min(end, partStart + MOSHI_PART_SIZE - 1) - pos + 1;
    parts.push({
      key: `${MOSHI_R2_KEY_PREFIX}${file}.part${idx}`,
      offset: pos - partStart,
      length: take,
    });
    pos += take;
  }
  return parts;
}

/// Concatenate R2 part slices into one stream, fetching each part
/// only when the previous one is drained.
function stitchParts(bucket, parts) {
  let i = 0;
  let reader = null;
  return new ReadableStream({
    async pull(controller) {
      for (;;) {
        if (!reader) {
          if (i >= parts.length) { controller.close(); return; }
          const part = parts[i++];
          const object = await bucket.get(part.key, {
            range: { offset: part.offset, length: part.length },
          });
          if (!object) {
            controller.error(new Error(`missing R2 part ${part.key}`));
            return;
          }
          reader = object.body.getReader();
        }
        const { done, value } = await reader.read();
        if (done) { reader = null; continue; }
        controller.enqueue(value);
        return;
      }
    },
    cancel() { return reader?.cancel().catch(() => {}); },
  });
}

const ISOLATION_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
};

function withIsolation(headers) {
  for (const [k, v] of Object.entries(ISOLATION_HEADERS)) headers.set(k, v);
  return headers;
}

/// Parse "bytes=start-end" (end optional). Returns {start,end} with
/// end clamped to size-1, or null if unparseable/unsatisfiable.
export function parseRange(header, size = MIMI_SIZE) {
  const m = /^bytes=(\d+)-(\d*)$/.exec((header || '').trim());
  if (!m) return null;
  const start = Number(m[1]);
  const end = m[2] === '' ? size - 1 : Math.min(Number(m[2]), size - 1);
  if (start > end || start >= size) return null;
  return { start, end };
}

/// Stream only bytes [start, end] out of a full-body stream. Used if
/// upstream ignores our Range header and returns 200 — the client
/// chunker requires a true 206 slice.
export function sliceStream(body, start, end) {
  let pos = 0;
  const ts = new TransformStream({
    transform(chunk, ctl) {
      const chunkStart = pos;
      pos += chunk.length;
      const from = Math.max(start, chunkStart);
      const to = Math.min(end + 1, pos);
      if (to > from) ctl.enqueue(chunk.subarray(from - chunkStart, to - chunkStart));
      if (pos > end) ctl.terminate();
    },
  });
  return body.pipeThrough(ts);
}

/// Shared same-origin weights proxy. `size` may be null (manifest),
/// in which case Range is forwarded unvalidated and upstream's
/// Content-Range/Content-Length are relayed. fetchImpl injectable
/// for Node unit tests.
export async function handleProxy(request, {
  upstream, size, path, fetchImpl = fetch, ctx = null, edgeCacheFullGet = false,
}) {
  const rangeHeader = request.headers.get('Range');
  const range = rangeHeader && size != null ? parseRange(rangeHeader, size) : null;
  if (rangeHeader && size != null && !range) {
    return new Response('range not satisfiable', {
      status: 416,
      headers: withIsolation(new Headers({
        'Content-Range': `bytes */${size}`,
        'Accept-Ranges': 'bytes',
      })),
    });
  }

  // Edge-cache full GETs (no Range) in the Cache API, best-effort.
  // Ranged requests rely on cf cache options on the upstream fetch.
  const cacheKey = new Request(new URL(path, request.url).href);
  const edgeCache = edgeCacheFullGet && typeof caches !== 'undefined' ? caches.default : null;
  if (edgeCache && request.method === 'GET' && !range) {
    const hit = await edgeCache.match(cacheKey).catch(() => null);
    if (hit) {
      const headers = withIsolation(new Headers(hit.headers));
      headers.set('X-Weights-Source', 'edge-cache');
      return new Response(hit.body, { status: 200, headers });
    }
  }

  const upstreamHeaders = new Headers();
  if (range) upstreamHeaders.set('Range', `bytes=${range.start}-${range.end}`);
  else if (rangeHeader && size == null) upstreamHeaders.set('Range', rangeHeader);
  let upstreamRes;
  try {
    upstreamRes = await fetchImpl(upstream, {
      method: request.method === 'HEAD' ? 'HEAD' : 'GET',
      headers: upstreamHeaders,
      redirect: 'follow',
      // Cache the upstream object at the edge so repeat downloads do
      // not re-pull Hugging Face. Harmless if ignored (Node tests).
      cf: { cacheEverything: true, cacheTtl: 86400 },
    });
  } catch (err) {
    return new Response(`upstream fetch failed: ${err.message || err}`, {
      status: 502,
      headers: withIsolation(new Headers({ 'Content-Type': 'text/plain' })),
    });
  }
  if (!upstreamRes.ok && upstreamRes.status !== 206) {
    return new Response(`upstream HTTP ${upstreamRes.status}`, {
      status: 502,
      headers: withIsolation(new Headers({ 'Content-Type': 'text/plain' })),
    });
  }

  const headers = withIsolation(new Headers({
    'Content-Type': 'application/octet-stream',
    'Accept-Ranges': 'bytes',
    'Cache-Control': 'public, max-age=3600',
    'X-Weights-Source': 'huggingface-proxy',
  }));

  if (request.method === 'HEAD') {
    const len = size ?? upstreamRes.headers.get('Content-Length');
    if (len != null) headers.set('Content-Length', String(len));
    return new Response(null, { status: 200, headers });
  }

  if (range) {
    headers.set('Content-Range', `bytes ${range.start}-${range.end}/${size}`);
    headers.set('Content-Length', String(range.end - range.start + 1));
    if (upstreamRes.status === 206) {
      // Trust but verify the slice bounds upstream claims.
      const claimed = upstreamRes.headers.get('Content-Range');
      if (claimed) headers.set('Content-Range', claimed);
      return new Response(upstreamRes.body, { status: 206, headers });
    }
    // Upstream ignored Range and sent the whole file: slice it here.
    return new Response(sliceStream(upstreamRes.body, range.start, range.end),
      { status: 206, headers });
  }

  if (rangeHeader && size == null && upstreamRes.status === 206) {
    for (const h of ['Content-Range', 'Content-Length']) {
      const v = upstreamRes.headers.get(h);
      if (v) headers.set(h, v);
    }
    return new Response(upstreamRes.body, { status: 206, headers });
  }

  headers.set('Content-Length',
    upstreamRes.headers.get('Content-Length') || String(size ?? ''));
  if (!headers.get('Content-Length')) headers.delete('Content-Length');
  const response = new Response(upstreamRes.body, { status: 200, headers });
  if (edgeCache && ctx?.waitUntil) {
    // Best-effort: a 385 MB object may exceed cache limits; failure
    // must not affect the response already streaming to the client.
    ctx.waitUntil(edgeCache.put(cacheKey, response.clone()).catch(() => {}));
  }
  return response;
}

/// GET|HEAD /weights/mimi.safetensors (existing live route).
export function handleWeights(request, fetchImpl = fetch, ctx = null) {
  return handleProxy(request, {
    upstream: MIMI_UPSTREAM, size: MIMI_SIZE, path: WEIGHTS_PATH,
    fetchImpl, ctx, edgeCacheFullGet: true,
  });
}

/// GET|HEAD /weights/tokenizer.model.
export function handleTokenizer(request, fetchImpl = fetch, ctx = null) {
  return handleProxy(request, {
    upstream: TOKENIZER_UPSTREAM, size: TOKENIZER_SIZE, path: TOKENIZER_PATH,
    fetchImpl, ctx, edgeCacheFullGet: true,
  });
}

/// Whitelisted Moshi shard names: the exact planned files plus the
/// conversion manifest. Anything else is a 404, never proxied.
export function moshiShardFor(pathname) {
  if (!pathname.startsWith(MOSHI_SHARD_PREFIX)) return null;
  const name = pathname.slice(MOSHI_SHARD_PREFIX.length);
  if (name === 'manifest.json') return { file: name, size: null };
  return MOSHI_Q4K.shards.find((s) => s.file === name) || null;
}

/// GET|HEAD /weights/moshi/<shard> served from R2 (`bucket` is the
/// MOSHI_WEIGHTS binding; injectable for Node unit tests). 404 for
/// non-whitelisted names, 503 if the binding is missing, 416 for
/// unsatisfiable ranges, 206 with Content-Range for ranged reads.
export async function handleMoshiShard(request, bucket) {
  const url = new URL(request.url);
  const shard = moshiShardFor(url.pathname);
  if (!shard) {
    return new Response('unknown shard', {
      status: 404,
      headers: withIsolation(new Headers({ 'Content-Type': 'text/plain' })),
    });
  }
  if (!bucket) {
    return new Response('MOSHI_WEIGHTS R2 binding not configured', {
      status: 503,
      headers: withIsolation(new Headers({ 'Content-Type': 'text/plain' })),
    });
  }
  const key = MOSHI_R2_KEY_PREFIX + shard.file;
  const isManifest = shard.file === 'manifest.json';

  // Manifest size is not pinned in weights.js; learn it from R2.
  let size = shard.size;
  if (size == null) {
    const head = await bucket.head(key).catch(() => null);
    if (!head) {
      return new Response('shard not found in R2', {
        status: 404,
        headers: withIsolation(new Headers({ 'Content-Type': 'text/plain' })),
      });
    }
    size = head.size;
  }

  const rangeHeader = request.headers.get('Range');
  const range = rangeHeader ? parseRange(rangeHeader, size) : null;
  if (rangeHeader && !range) {
    return new Response('range not satisfiable', {
      status: 416,
      headers: withIsolation(new Headers({
        'Content-Range': `bytes */${size}`,
        'Accept-Ranges': 'bytes',
      })),
    });
  }

  const headers = withIsolation(new Headers({
    'Content-Type': isManifest ? 'application/json' : 'application/octet-stream',
    'Accept-Ranges': 'bytes',
    'Cache-Control': 'public, max-age=86400, immutable',
    'X-Weights-Source': 'r2',
  }));

  if (request.method === 'HEAD') {
    headers.set('Content-Length', String(size));
    return new Response(null, { status: 200, headers });
  }

  const start = range ? range.start : 0;
  const end = range ? range.end : size - 1;
  let body;
  if (isManifest) {
    let object;
    try {
      object = await bucket.get(key, {
        range: { offset: start, length: end - start + 1 },
      });
    } catch (err) {
      return new Response(`R2 get failed: ${err.message || err}`, {
        status: 502,
        headers: withIsolation(new Headers({ 'Content-Type': 'text/plain' })),
      });
    }
    if (!object) {
      return new Response('shard not found in R2', {
        status: 404,
        headers: withIsolation(new Headers({ 'Content-Type': 'text/plain' })),
      });
    }
    if (object.httpEtag) headers.set('ETag', object.httpEtag);
    body = object.body;
  } else {
    body = stitchParts(bucket, moshiPartsFor(shard.file, start, end));
  }

  if (range) {
    headers.set('Content-Range', `bytes ${range.start}-${range.end}/${size}`);
    headers.set('Content-Length', String(range.end - range.start + 1));
    return new Response(body, { status: 206, headers });
  }
  headers.set('Content-Length', String(size));
  return new Response(body, { status: 200, headers });
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const isWeights = url.pathname === WEIGHTS_PATH
      || url.pathname === TOKENIZER_PATH
      || url.pathname.startsWith(MOSHI_SHARD_PREFIX);
    if (isWeights) {
      if (request.method !== 'GET' && request.method !== 'HEAD') {
        return new Response('method not allowed', { status: 405 });
      }
      if (url.pathname === WEIGHTS_PATH) return handleWeights(request, fetch, ctx);
      if (url.pathname === TOKENIZER_PATH) return handleTokenizer(request, fetch, ctx);
      return handleMoshiShard(request, env.MOSHI_WEIGHTS);
    }
    // Static assets. With run_worker_first limited to /weights/* this
    // is only a fallback, but keep isolation headers correct anyway.
    const res = await env.ASSETS.fetch(request);
    const headers = withIsolation(new Headers(res.headers));
    return new Response(res.body, { status: res.status, headers });
  },
};
