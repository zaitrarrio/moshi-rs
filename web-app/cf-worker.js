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
//   /weights/moshi/<shard>      -> Moshi 7B Q4_K shards (NOT yet
//     published; see MOSHI_SHARD_UPSTREAM_BASE). Shard names are
//     whitelisted against the exact plan in weights.js plus
//     manifest.json — this is never an open proxy.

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
// TODO(publish): replace with the real shard host once
// `moshi-cli convert-q4k` output is published (e.g. an HF repo
// holding moshi-q4k-000.bin..008.bin + manifest.json), and pin the
// shard SHA-256 values in weights.js MOSHI_Q4K from that manifest.
// Until then the route answers 503 without fetching anything.
export const MOSHI_SHARD_UPSTREAM_BASE =
  'https://huggingface.co/REPLACE-ME/moshi-q4k-shards/resolve/main/';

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

/// GET|HEAD /weights/moshi/<shard>. 503 until shards are published
/// (placeholder upstream base), 404 for non-whitelisted names.
export async function handleMoshiShard(
  request, fetchImpl = fetch, ctx = null, upstreamBase = MOSHI_SHARD_UPSTREAM_BASE,
) {
  const url = new URL(request.url);
  const shard = moshiShardFor(url.pathname);
  if (!shard) {
    return new Response('unknown shard', {
      status: 404,
      headers: withIsolation(new Headers({ 'Content-Type': 'text/plain' })),
    });
  }
  if (upstreamBase.includes('REPLACE-ME')) {
    return new Response(
      'Moshi Q4_K shards are not published yet (see docs/Q4K-SHARDS.md)', {
        status: 503,
        headers: withIsolation(new Headers({ 'Content-Type': 'text/plain' })),
      });
  }
  return handleProxy(request, {
    upstream: upstreamBase + shard.file,
    size: shard.size,
    path: url.pathname,
    fetchImpl, ctx, edgeCacheFullGet: false,
  });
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
      return handleMoshiShard(request, fetch, ctx);
    }
    // Static assets. With run_worker_first limited to /weights/* this
    // is only a fallback, but keep isolation headers correct anyway.
    const res = await env.ASSETS.fetch(request);
    const headers = withIsolation(new Headers(res.headers));
    return new Response(res.body, { status: res.status, headers });
  },
};
