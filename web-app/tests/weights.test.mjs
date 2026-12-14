// Node unit tests for the Moshi shard download scaffold and plan
// constants in weights.js, with mocked fetch/cache.
// Run: node --test "tests/*.test.mjs"  (from web-app/)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MOSHI_Q4K, TOKENIZER, fetchMoshiShards, sha256Hex } from '../weights.js';

test('shard plan constants are exact and self-consistent', () => {
  // Mirrors moshi-cli q4k-plan / moshi-core shard::moshika_q4k_plan.
  assert.equal(MOSHI_Q4K.shards.length, 9);
  assert.equal(MOSHI_Q4K.totalBytes, 4555981568);
  assert.equal(
    MOSHI_Q4K.shards.reduce((n, s) => n + s.size, 0), MOSHI_Q4K.totalBytes);
  assert.equal(MOSHI_Q4K.shards.reduce((n, s) => n + s.tensors, 0), 523);
  for (const [i, shard] of MOSHI_Q4K.shards.entries()) {
    assert.equal(shard.file, `moshi-q4k-00${i}.bin`);
    assert.equal(shard.url, `/weights/moshi/${shard.file}`);
    assert.ok(shard.size <= MOSHI_Q4K.maxShardBytes, shard.file);
    assert.equal(shard.sha256, null); // unpublished: hashes unpinned
  }
  assert.equal(MOSHI_Q4K.published, false);
  assert.ok(MOSHI_Q4K.blockers.length >= 4);
  assert.equal(TOKENIZER.size, 552778);
  assert.match(TOKENIZER.sha256, /^[0-9a-f]{64}$/);
});

test('fetchMoshiShards refuses while hashes are unpinned', async () => {
  let fetched = false;
  await assert.rejects(
    fetchMoshiShards(() => {}, {
      fetchImpl: async () => { fetched = true; },
      cacheStorage: null,
    }),
    /not published yet \(9\/9 shard SHA-256 values unpinned\)/,
  );
  assert.equal(fetched, false);
});

async function fakeManifest() {
  // Two small "shards" with real hashes, exercising the same code
  // path the 4.56 GB plan will use once published.
  const bodies = [new Uint8Array([1, 2, 3, 4, 5]), new Uint8Array([9, 8, 7])];
  const shards = [];
  for (const [i, body] of bodies.entries()) {
    shards.push({
      file: `moshi-q4k-00${i}.bin`,
      url: `/weights/moshi/moshi-q4k-00${i}.bin`,
      size: body.length,
      tensors: 1,
      sha256: await sha256Hex(body.buffer),
    });
  }
  return { manifest: { cache: 'test-cache', shards }, bodies };
}

function rangeFetch(bodies, calls) {
  return async (url, init) => {
    calls.push(url);
    const i = Number(/00(\d)\.bin/.exec(url)[1]);
    const m = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
    const [start, end] = [Number(m[1]), Number(m[2])];
    return new Response(bodies[i].subarray(start, end + 1), { status: 206 });
  };
}

test('sequential download verifies, caches, hands off, then reuses cache', async () => {
  const { manifest, bodies } = await fakeManifest();
  const store = new Map();
  const cacheStorage = {
    open: async () => ({
      match: async (url) => store.get(url)?.clone() || null,
      put: async (url, res) => { store.set(url, res); },
      delete: async (url) => store.delete(url),
    }),
  };
  const calls = [];
  const handedOff = [];
  const progress = [];
  const result = await fetchMoshiShards(
    (frac, label) => progress.push([frac, label]),
    {
      manifest,
      fetchImpl: rangeFetch(bodies, calls),
      cacheStorage,
      onShard: async (i, buf) => handedOff.push([i, [...new Uint8Array(buf)]]),
    },
  );
  assert.deepEqual(result, { shards: 2, totalBytes: 8, verified: true });
  assert.deepEqual(handedOff, [[0, [1, 2, 3, 4, 5]], [1, [9, 8, 7]]]);
  assert.equal(calls.length, 2); // one Range request per small shard
  assert.equal(store.size, 2); // both cached best-effort
  assert.equal(progress.at(-1)[0], 1);

  // Second run: cache hits, zero network.
  const calls2 = [];
  const result2 = await fetchMoshiShards(() => {}, {
    manifest,
    fetchImpl: rangeFetch(bodies, calls2),
    cacheStorage,
  });
  assert.equal(result2.verified, true);
  assert.equal(calls2.length, 0);
});

test('hash mismatch fails loudly and does not hand off the shard', async () => {
  const { manifest, bodies } = await fakeManifest();
  manifest.shards[1].sha256 = '0'.repeat(64);
  const handedOff = [];
  await assert.rejects(
    fetchMoshiShards(() => {}, {
      manifest,
      fetchImpl: rangeFetch(bodies, []),
      cacheStorage: null,
      onShard: async (i) => handedOff.push(i),
    }),
    /shard 2\/2 .* SHA-256 mismatch/,
  );
  assert.deepEqual(handedOff, [0]); // first shard was fine, second withheld
});
