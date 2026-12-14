// Node unit tests for cf-worker.js route logic with mocked fetch.
// Run: node --test "tests/*.test.mjs"  (from web-app/)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  parseRange, handleWeights, handleTokenizer, handleMoshiShard, moshiShardFor,
  MIMI_SIZE, TOKENIZER_SIZE,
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

test('unpublished shards answer 503 without fetching', async () => {
  let fetched = false;
  const res = await handleMoshiShard(
    req('/weights/moshi/moshi-q4k-000.bin'),
    async () => { fetched = true; throw new Error('must not fetch'); },
  );
  assert.equal(res.status, 503);
  assert.equal(fetched, false);
  assert.match(await res.text(), /not published/);
});

test('unknown shard is 404, never proxied', async () => {
  let fetched = false;
  const res = await handleMoshiShard(
    req('/weights/moshi/evil.bin'),
    async () => { fetched = true; },
    null,
    'https://hf.example/repo/resolve/main/',
  );
  assert.equal(res.status, 404);
  assert.equal(fetched, false);
});

test('shard range passthrough with published upstream base', async () => {
  const shard = MOSHI_Q4K.shards[8];
  let seenUrl = null, seenRange = null;
  const fetchImpl = async (url, init) => {
    seenUrl = url;
    seenRange = init.headers.get('Range');
    return new Response(new Uint8Array([1, 2, 3, 4]), {
      status: 206,
      headers: { 'Content-Range': `bytes 0-3/${shard.size}` },
    });
  };
  const res = await handleMoshiShard(
    req(`/weights/moshi/${shard.file}`, { Range: 'bytes=0-3' }),
    fetchImpl, null, 'https://hf.example/repo/resolve/main/',
  );
  assert.equal(seenUrl, `https://hf.example/repo/resolve/main/${shard.file}`);
  assert.equal(seenRange, 'bytes=0-3');
  assert.equal(res.status, 206);
  assert.equal(res.headers.get('Content-Range'), `bytes 0-3/${shard.size}`);
  assert.equal(res.headers.get('Content-Length'), '4');
  assert.equal(res.headers.get('Cross-Origin-Embedder-Policy'), 'require-corp');
  assert.deepEqual([...new Uint8Array(await res.arrayBuffer())], [1, 2, 3, 4]);
});

test('shard range beyond plan size is 416', async () => {
  const shard = MOSHI_Q4K.shards[0];
  const res = await handleMoshiShard(
    req(`/weights/moshi/${shard.file}`, { Range: `bytes=${shard.size}-` }),
    async () => { throw new Error('must not fetch'); },
    null, 'https://hf.example/repo/resolve/main/',
  );
  assert.equal(res.status, 416);
  assert.equal(res.headers.get('Content-Range'), `bytes */${shard.size}`);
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
