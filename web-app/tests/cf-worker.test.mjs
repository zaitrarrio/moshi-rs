// Node unit tests for cf-worker.js route logic with mocked fetch.
// Run: node --test "tests/*.test.mjs"  (from web-app/)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  parseRange, handleWeights, handleTokenizer, handleMoshiShard, moshiShardFor,
  MIMI_SIZE, TOKENIZER_SIZE, MOSHI_R2_KEY_PREFIX, MOSHI_PART_SIZE,
  moshiPartsFor,
} from '../cf-worker.js';
import { MOSHI_Q4K } from '../weights.js';

const req = (path, headers = {}, method = 'GET') =>
  new Request(`https://app.example${path}`, { method, headers });

test('parseRange clamps and rejects', () => {
  assert.deepEqual(parseRange('bytes=0-99', 1000), { start: 0, end: 99 });
  assert.deepEqual(parseRange('bytes=900-', 1000), { start: 900, end: 999 });
  assert.deepEqual(parseRange('bytes=0-99999', 1000), { start: 0, end: 999 });
  assert.equal(parseRange('bytes=1000-', 1000), null);
  assert.equal(parseRange('bytes=50-40', 1000), null);
  assert.equal(parseRange('items=0-1', 1000), null);
  assert.equal(parseRange('', 1000), null);
});

test('moshi shard whitelist is exact', () => {
  for (const shard of MOSHI_Q4K.shards) {
    assert.equal(moshiShardFor(`/weights/moshi/${shard.file}`)?.size, shard.size);
  }
  assert.deepEqual(moshiShardFor('/weights/moshi/manifest.json'),
    { file: 'manifest.json', size: null });
  for (const bad of [
    '/weights/moshi/moshi-q4k-009.bin', // beyond the 9-shard plan
    '/weights/moshi/../mimi.safetensors',
    '/weights/moshi/%2e%2e%2fsecret',
    '/weights/moshi/model.q8.gguf',
    '/weights/moshi/',
    '/weights/other.bin',
  ]) {
    assert.equal(moshiShardFor(bad), null, bad);
  }
});

/// Minimal R2 bucket mock: objects map key -> Uint8Array, or a
/// number for a virtual part whose byte at absolute shard offset p
/// is p % 251 (lets tests cross the 256 MiB part boundary without
/// allocating it). Bodies are real ReadableStreams like R2's.
function mockBucket(objects) {
  const calls = [];
  const streamOf = (bytes) => new ReadableStream({
    start(controller) { controller.enqueue(bytes); controller.close(); },
  });
  return {
    calls,
    async head(key) {
      calls.push(['head', key]);
      const body = objects[key];
      if (body == null) return null;
      return { size: typeof body === 'number' ? body : body.length, httpEtag: '"etag"' };
    },
    async get(key, opts) {
      calls.push(['get', key, opts]);
      const body = objects[key];
      if (body == null) return null;
      const { offset = 0, length } = opts?.range || {};
      let slice;
      if (typeof body === 'number') {
        const partIdx = Number(/\.part(\d+)$/.exec(key)?.[1] || 0);
        const base = partIdx * MOSHI_PART_SIZE + offset;
        slice = new Uint8Array(length).map((_, i) => (base + i) % 251);
      } else {
        slice = length == null
          ? body.subarray(offset)
          : body.subarray(offset, offset + length);
      }
      return { body: streamOf(slice), httpEtag: '"etag"' };
    },
  };
}

test('missing R2 binding answers 503', async () => {
  const res = await handleMoshiShard(
    req('/weights/moshi/moshi-q4k-000.bin'), undefined,
  );
  assert.equal(res.status, 503);
  assert.match(await res.text(), /MOSHI_WEIGHTS/);
});

test('unknown shard is 404, never read from R2', async () => {
  const bucket = mockBucket({});
  const res = await handleMoshiShard(req('/weights/moshi/evil.bin'), bucket);
  assert.equal(res.status, 404);
  assert.deepEqual(bucket.calls, []);
});

test('moshiPartsFor splits ranges at 256 MiB part boundaries', () => {
  const p = MOSHI_PART_SIZE;
  assert.deepEqual(moshiPartsFor('f.bin', 0, 9), [
    { key: `${MOSHI_R2_KEY_PREFIX}f.bin.part0`, offset: 0, length: 10 },
  ]);
  assert.deepEqual(moshiPartsFor('f.bin', p - 2, p + 1), [
    { key: `${MOSHI_R2_KEY_PREFIX}f.bin.part0`, offset: p - 2, length: 2 },
    { key: `${MOSHI_R2_KEY_PREFIX}f.bin.part1`, offset: 0, length: 2 },
  ]);
  // Every planned shard is exactly 2 parts; last part is the tail.
  for (const shard of MOSHI_Q4K.shards) {
    const parts = moshiPartsFor(shard.file, 0, shard.size - 1);
    assert.equal(parts.length, 2, shard.file);
    assert.equal(parts[0].length, p);
    assert.equal(parts[1].length, shard.size - p);
    assert.ok(parts[1].length > 0 && parts[1].length <= p);
  }
});

test('shard range read maps onto an R2 part range get', async () => {
  const shard = MOSHI_Q4K.shards[8];
  const bucket = mockBucket({
    [`${MOSHI_R2_KEY_PREFIX}${shard.file}.part0`]: new Uint8Array([1, 2, 3, 4, 5]),
  });
  const res = await handleMoshiShard(
    req(`/weights/moshi/${shard.file}`, { Range: 'bytes=1-3' }), bucket,
  );
  assert.deepEqual(bucket.calls, [[
    'get', `${MOSHI_R2_KEY_PREFIX}${shard.file}.part0`,
    { range: { offset: 1, length: 3 } },
  ]]);
  assert.equal(res.status, 206);
  assert.equal(res.headers.get('Content-Range'), `bytes 1-3/${shard.size}`);
  assert.equal(res.headers.get('Content-Length'), '3');
  assert.equal(res.headers.get('Accept-Ranges'), 'bytes');
  assert.equal(res.headers.get('Cross-Origin-Embedder-Policy'), 'require-corp');
  assert.equal(res.headers.get('Cross-Origin-Resource-Policy'), 'same-origin');
  assert.deepEqual([...new Uint8Array(await res.arrayBuffer())], [2, 3, 4]);
});

test('range crossing a part boundary is stitched in order', async () => {
  const shard = MOSHI_Q4K.shards[0];
  const p = MOSHI_PART_SIZE;
  const bucket = mockBucket({
    [`${MOSHI_R2_KEY_PREFIX}${shard.file}.part0`]: p,
    [`${MOSHI_R2_KEY_PREFIX}${shard.file}.part1`]: shard.size - p,
  });
  const res = await handleMoshiShard(
    req(`/weights/moshi/${shard.file}`, { Range: `bytes=${p - 2}-${p + 1}` }),
    bucket,
  );
  assert.equal(res.status, 206);
  assert.equal(res.headers.get('Content-Range'), `bytes ${p - 2}-${p + 1}/${shard.size}`);
  assert.deepEqual(
    [...new Uint8Array(await res.arrayBuffer())],
    [(p - 2) % 251, (p - 1) % 251, p % 251, (p + 1) % 251],
  );
  assert.equal(bucket.calls.length, 2);
});

test('shard full GET and HEAD report the pinned plan size', async () => {
  const shard = MOSHI_Q4K.shards[0];
  const bucket = mockBucket({
    [`${MOSHI_R2_KEY_PREFIX}${shard.file}.part0`]: MOSHI_PART_SIZE,
    [`${MOSHI_R2_KEY_PREFIX}${shard.file}.part1`]: shard.size - MOSHI_PART_SIZE,
  });
  const get = await handleMoshiShard(req(`/weights/moshi/${shard.file}`), bucket);
  assert.equal(get.status, 200);
  assert.equal(get.headers.get('Content-Length'), String(shard.size));
  const head = await handleMoshiShard(
    req(`/weights/moshi/${shard.file}`, {}, 'HEAD'), bucket,
  );
  assert.equal(head.status, 200);
  assert.equal(head.headers.get('Content-Length'), String(shard.size));
  assert.equal(await head.text(), '');
});

test('manifest size comes from R2 head, JSON content type', async () => {
  const body = new TextEncoder().encode('{"tensors":523}');
  const bucket = mockBucket({ [`${MOSHI_R2_KEY_PREFIX}manifest.json`]: body });
  const res = await handleMoshiShard(
    req('/weights/moshi/manifest.json', { Range: 'bytes=0-3' }), bucket,
  );
  assert.equal(res.status, 206);
  assert.equal(res.headers.get('Content-Type'), 'application/json');
  assert.equal(res.headers.get('Content-Range'), `bytes 0-3/${body.length}`);
  assert.equal(await res.text(), '{"te');
});

test('shard range beyond plan size is 416 without an R2 get', async () => {
  const shard = MOSHI_Q4K.shards[0];
  const bucket = mockBucket({});
  const res = await handleMoshiShard(
    req(`/weights/moshi/${shard.file}`, { Range: `bytes=${shard.size}-` }),
    bucket,
  );
  assert.equal(res.status, 416);
  assert.equal(res.headers.get('Content-Range'), `bytes */${shard.size}`);
  assert.deepEqual(bucket.calls, []);
});

test('missing R2 part errors the stitched stream', async () => {
  const res = await handleMoshiShard(
    req('/weights/moshi/moshi-q4k-000.bin', { Range: 'bytes=0-3' }),
    mockBucket({}),
  );
  await assert.rejects(res.arrayBuffer(), /missing R2 part/);
});

test('missing manifest object is 404', async () => {
  const res = await handleMoshiShard(
    req('/weights/moshi/manifest.json'), mockBucket({}),
  );
  assert.equal(res.status, 404);
});

test('upstream ignoring Range gets sliced to a true 206', async () => {
  const body = new Uint8Array(1000).map((_, i) => i % 251);
  // Mimi route with a full-body 200 upstream: slice bytes 10..19.
  // (Uses the real MIMI_SIZE for range validation; body is short,
  // sliceStream still yields the requested window of what arrived.)
  const res = await handleWeights(
    req('/weights/mimi.safetensors', { Range: 'bytes=10-19' }),
    async () => new Response(body, { status: 200 }),
  );
  assert.equal(res.status, 206);
  assert.equal(res.headers.get('Content-Range'), `bytes 10-19/${MIMI_SIZE}`);
  assert.deepEqual([...new Uint8Array(await res.arrayBuffer())],
    [...body.subarray(10, 20)]);
});

test('tokenizer HEAD reports exact size without a body', async () => {
  let seenMethod = null;
  const res = await handleTokenizer(
    req('/weights/tokenizer.model', {}, 'HEAD'),
    async (url, init) => {
      seenMethod = init.method;
      assert.match(url, /tokenizer_spm_32k_3\.model$/);
      return new Response(null, { status: 200 });
    },
  );
  assert.equal(seenMethod, 'HEAD');
  assert.equal(res.status, 200);
  assert.equal(res.headers.get('Content-Length'), String(TOKENIZER_SIZE));
});

test('upstream failure is a 502, not a hang or a 200', async () => {
  const res = await handleTokenizer(
    req('/weights/tokenizer.model'),
    async () => { throw new Error('boom'); },
  );
  assert.equal(res.status, 502);
  assert.match(await res.text(), /upstream fetch failed/);
});
