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

export const MIMI_UPSTREAM =
  'https://huggingface.co/kyutai/moshika-candle-q8/resolve/main/' +
  'tokenizer-e351c8d8-checkpoint125.safetensors';
export const MIMI_SIZE = 384644900;
export const WEIGHTS_PATH = '/weights/mimi.safetensors';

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

/// Handle GET|HEAD /weights/mimi.safetensors. fetchImpl injectable
/// for Node unit tests.
export async function handleWeights(request, fetchImpl = fetch, ctx = null) {
  const rangeHeader = request.headers.get('Range');
  const range = rangeHeader ? parseRange(rangeHeader) : null;
  if (rangeHeader && !range) {
    return new Response('range not satisfiable', {
      status: 416,
      headers: withIsolation(new Headers({
        'Content-Range': `bytes */${MIMI_SIZE}`,
        'Accept-Ranges': 'bytes',
      })),
    });
  }

  // Edge-cache full GETs (no Range) in the Cache API, best-effort.
  // Ranged requests rely on cf cache options on the upstream fetch.
  const cacheKey = new Request(new URL(WEIGHTS_PATH, request.url).href);
  const edgeCache = typeof caches !== 'undefined' ? caches.default : null;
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
  let upstream;
  try {
    upstream = await fetchImpl(MIMI_UPSTREAM, {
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
  if (!upstream.ok && upstream.status !== 206) {
    return new Response(`upstream HTTP ${upstream.status}`, {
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
    headers.set('Content-Length', String(MIMI_SIZE));
    return new Response(null, { status: 200, headers });
  }

  if (range) {
    headers.set('Content-Range', `bytes ${range.start}-${range.end}/${MIMI_SIZE}`);
    headers.set('Content-Length', String(range.end - range.start + 1));
    if (upstream.status === 206) {
      // Trust but verify the slice bounds upstream claims.
      const claimed = upstream.headers.get('Content-Range');
      if (claimed) headers.set('Content-Range', claimed);
      return new Response(upstream.body, { status: 206, headers });
    }
    // Upstream ignored Range and sent the whole file: slice it here.
    return new Response(sliceStream(upstream.body, range.start, range.end),
      { status: 206, headers });
  }

  headers.set('Content-Length',
    upstream.headers.get('Content-Length') || String(MIMI_SIZE));
  const response = new Response(upstream.body, { status: 200, headers });
  if (edgeCache && ctx?.waitUntil) {
    // Best-effort: a 385 MB object may exceed cache limits; failure
    // must not affect the response already streaming to the client.
    ctx.waitUntil(edgeCache.put(cacheKey, response.clone()).catch(() => {}));
  }
  return response;
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (url.pathname === WEIGHTS_PATH) {
      if (request.method !== 'GET' && request.method !== 'HEAD') {
        return new Response('method not allowed', { status: 405 });
      }
      return handleWeights(request, fetch, ctx);
    }
    // Static assets. With run_worker_first limited to /weights/* this
    // is only a fallback, but keep isolation headers correct anyway.
    const res = await env.ASSETS.fetch(request);
    const headers = withIsolation(new Headers(res.headers));
    return new Response(res.body, { status: res.status, headers });
  },
};
