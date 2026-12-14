// Node unit tests for the Moshi shard download scaffold and plan
// constants in weights.js, with mocked fetch/cache.
// Run: node --test "tests/*.test.mjs"  (from web-app/)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  MOSHI_Q4K, TOKENIZER, fetchMoshiShards, sha256Hex,
  parseShardManifest, fetchShardManifest, fetchInitManifestJson,
  parseCapability, sevenBGate, shardProgress, formatBytes,
  cacheQuotaWarning, createDetokenizer, parseSentencePiecePieces,
} from '../weights.js';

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
    // published: hashes pinned (checked below)
  }
  assert.equal(MOSHI_Q4K.published, true);
  assert.ok(MOSHI_Q4K.shards.every((x) => /^[0-9a-f]{64}$/.test(x.sha256)));
  assert.ok(MOSHI_Q4K.blockers.length >= 4);
  assert.equal(TOKENIZER.size, 552778);
  assert.match(TOKENIZER.sha256, /^[0-9a-f]{64}$/);
});

test('fetchMoshiShards refuses while hashes are unpinned', async () => {
  let fetched = false;
  await assert.rejects(
    fetchMoshiShards(() => {}, {
      manifest: { ...MOSHI_Q4K, published: false,
        shards: MOSHI_Q4K.shards.map((x) => ({ ...x, sha256: null })) },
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
      onShard: async (i, bytes) => {
        assert.ok(bytes instanceof Uint8Array, 'onShard receives Uint8Array for add_shard');
        handedOff.push([i, [...bytes]]);
      },
    },
  );
  assert.deepEqual(result, { shards: 2, totalBytes: 8, verified: true, cacheErrors: [], warnings: [] });
  assert.deepEqual(handedOff, [[0, [1, 2, 3, 4, 5]], [1, [9, 8, 7]]]);
  assert.ok(handedOff.every(([, b]) => Array.isArray(b))); // Uint8Array spread in onShard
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

// ------------------------------------------------- published manifest

const H = 'a'.repeat(64);
test('parseShardManifest normalizes name/size/sha256/total', () => {
  const m = parseShardManifest({
    shards: [
      { name: 'moshi-q4k-000.bin', size: 100, sha256: H.toUpperCase() },
      { file: 'moshi-q4k-001.bin', size: 50, sha256: 'b'.repeat(64), tensors: 3 },
    ],
    total: 150,
  }, { source: 'moshi-shards.json' });
  assert.equal(m.published, true);
  assert.equal(m.totalBytes, 150);
  assert.equal(m.shards[0].url, '/weights/moshi/moshi-q4k-000.bin');
  assert.equal(m.shards[0].sha256, H); // lowercased
  assert.equal(m.shards[1].name, 'moshi-q4k-001.bin');
});

test('parseShardManifest rejects unpinned/unsafe/mismatched manifests', () => {
  assert.throws(() => parseShardManifest({ shards: [] }), /no non-empty/);
  assert.throws(() => parseShardManifest({ shards: [{ name: 'x.bin', size: 1, sha256: null }] }), /not pinned/);
  assert.throws(() => parseShardManifest({ shards: [{ name: '../x.bin', size: 1, sha256: H }] }), /unsafe/);
  assert.throws(() => parseShardManifest({ shards: [{ name: 'a/b.bin', size: 1, sha256: H }] }), /unsafe/);
  assert.throws(() => parseShardManifest({ shards: [{ name: 'x.bin', size: 0, sha256: H }] }), /invalid size/);
  assert.throws(() => parseShardManifest({
    shards: [{ name: 'x.bin', size: 1, sha256: H }, { name: 'x.bin', size: 1, sha256: H }],
  }), /duplicate/);
  assert.throws(() => parseShardManifest({
    shards: [{ name: 'x.bin', size: 10, sha256: H }], total: 999,
  }), /declared total 999 != sum/);
});

test('fetchShardManifest: 404 everywhere is unpublished, not error', async () => {
  const r = await fetchShardManifest({ fetchImpl: async () => new Response('no', { status: 404 }) });
  assert.equal(r.state, 'unpublished');
  assert.match(r.reason, /not published yet/);
});

test('fetchShardManifest: summary wins; malformed published manifest is error', async () => {
  const good = JSON.stringify({ shards: [{ name: 's.bin', size: 4, sha256: H }], total: 4 });
  const r = await fetchShardManifest({
    fetchImpl: async (url) => url === 'moshi-shards.json'
      ? new Response(good, { status: 200 }) : new Response('no', { status: 404 }),
  });
  assert.equal(r.state, 'published');
  assert.equal(r.manifest.source, 'moshi-shards.json');
  const bad = await fetchShardManifest({
    fetchImpl: async () => new Response('{"shards":[{"name":"s.bin","size":4,"sha256":null}]}', { status: 200 }),
  });
  assert.equal(bad.state, 'error');
  assert.match(bad.reason, /published manifest is invalid/);
  const down = await fetchShardManifest({
    fetchImpl: async () => { throw new Error('offline'); },
  });
  assert.equal(down.state, 'error');
});

test('fetchInitManifestJson prefers full manifest, falls back to summary', async () => {
  const m = parseShardManifest({ shards: [{ name: 's.bin', size: 4, sha256: H }], total: 4 });
  const full = await fetchInitManifestJson(m, {
    fetchImpl: async () => new Response('{"full":true}', { status: 200 }),
  });
  assert.equal(full, '{"full":true}');
  const summary = await fetchInitManifestJson(m, {
    fetchImpl: async () => new Response('no', { status: 404 }),
  });
  assert.equal(JSON.parse(summary).total, 4);
});

// ------------------------------------------------------- capability/gate

test('parseCapability: contract JSON, garbage, missing fields', () => {
  const ok = parseCapability(JSON.stringify({
    supported: true, reason: 'ok', maxBufferSize: 2 ** 31,
    maxStorageBufferBindingSize: 2 ** 30, adapter: 'Apple M3',
  }));
  assert.deepEqual(ok, {
    supported: true, reason: 'ok', maxBufferSize: 2 ** 31,
    maxStorageBufferBindingSize: 2 ** 30, adapter: 'Apple M3',
  });
  assert.equal(parseCapability('not json').supported, false);
  assert.match(parseCapability('not json').reason, /unparseable/);
  assert.equal(parseCapability(null).supported, false);
  const no = parseCapability({ supported: false, reason: 'maxStorageBufferBindingSize too small' });
  assert.equal(no.supported, false);
  assert.equal(no.reason, 'maxStorageBufferBindingSize too small');
  assert.equal(no.adapter, null);
});

test('sevenBGate: enable only when capability + Mimi + shards loaded', () => {
  const cap = { supported: true, reason: 'ok' };
  const base = { capability: cap, manifestState: 'published', mimiLoaded: true, shardsState: 'loaded' };
  assert.deepEqual(sevenBGate(base), { canDownload: false, canEnableMode: true, reasons: [] });
  // Each missing piece independently blocks enable, with a reason.
  for (const patch of [
    { capability: { supported: false, reason: 'no WebGPU' } },
    { capability: null },
    { manifestState: 'unpublished', shardsState: 'not-downloaded' },
    { mimiLoaded: false },
    { shardsState: 'not-downloaded' },
    { shardsState: 'downloading' },
    { shardsState: 'error' },
  ]) {
    const g = sevenBGate({ ...base, ...patch });
    assert.equal(g.canEnableMode, false, JSON.stringify(patch));
    assert.ok(g.reasons.length > 0, JSON.stringify(patch));
  }
  // Download gate: capability + published + Mimi, not already loaded.
  assert.equal(sevenBGate({ ...base, shardsState: 'not-downloaded' }).canDownload, true);
  assert.equal(sevenBGate({ ...base, shardsState: 'error' }).canDownload, true); // retry
  assert.equal(sevenBGate({ ...base, shardsState: 'downloading' }).canDownload, false);
  assert.equal(sevenBGate({ ...base, shardsState: 'not-downloaded', mimiLoaded: false }).canDownload, false);
  assert.equal(sevenBGate({
    ...base, shardsState: 'not-downloaded',
    capability: { supported: false, reason: 'no WebGPU' },
  }).canDownload, false);
  assert.match(sevenBGate({ ...base, capability: { supported: false, reason: 'no WebGPU' } }).reasons[0],
    /WebGPU: no WebGPU/);
});

// ------------------------------------------------------------ progress

test('shardProgress clamps and formatBytes/cacheQuotaWarning behave', () => {
  assert.deepEqual(
    shardProgress({ completedBytes: 100, currentReceived: 25, currentSize: 50, totalBytes: 200 }),
    { doneBytes: 125, totalFrac: 0.625, shardFrac: 0.5 });
  assert.equal(shardProgress({ completedBytes: 999, currentReceived: 999, currentSize: 50, totalBytes: 200 }).totalFrac, 1);
  assert.equal(shardProgress({}).totalFrac, 0);
  assert.equal(formatBytes(4555981568), '4.556 GB');
  assert.equal(formatBytes(384644900), '367 MB');
  assert.equal(cacheQuotaWarning({ usage: 0, quota: 10e9 }, 4.556e9), null);
  assert.match(cacheQuotaWarning({ usage: 0, quota: 1e9 }, 4.556e9), /cannot cache 4\.556 GB/);
  assert.equal(cacheQuotaWarning(null, 4.556e9), null);
});

test('cache put failure is surfaced in result, download still verifies', async () => {
  const { manifest, bodies } = await fakeManifest();
  const cacheStorage = {
    open: async () => ({
      match: async () => null,
      put: async () => { const e = new Error('quota'); e.name = 'QuotaExceededError'; throw e; },
      delete: async () => true,
    }),
  };
  const labels = [];
  const result = await fetchMoshiShards((f, l) => labels.push(l), {
    manifest, fetchImpl: rangeFetch(bodies, []), cacheStorage,
  });
  assert.equal(result.verified, true);
  assert.equal(result.cacheErrors.length, 2);
  assert.match(result.cacheErrors[0], /QuotaExceededError/);
  assert.ok(labels.some((l) => /Cache API put failed/.test(l)));
});

// ---------------------------------------------------------- detokenizer

function spmModel(pieces) {
  // Minimal SentencePiece ModelProto, mirroring the Rust fixture builder.
  const varint = (out, v) => {
    let x = v;
    for (;;) { const b = x & 0x7f; x >>= 7; if (!x) { out.push(b); return; } out.push(b | 0x80); }
  };
  const lenField = (out, field, payload) => {
    varint(out, (field << 3) | 2); varint(out, payload.length); out.push(...payload);
  };
  const enc = new TextEncoder();
  const out = [];
  for (const [text, ty] of pieces) {
    const piece = [];
    lenField(piece, 1, [...enc.encode(text)]);
    varint(piece, (2 << 3) | 5); piece.push(0, 0, 0, 0); // score f32
    if (ty !== 1) varint(piece, 3 << 3), varint(piece, ty);
    lenField(out, 1, piece);
  }
  return new Uint8Array(out);
}

test('JS detokenizer mirrors Rust semantics', () => {
  const bytes = spmModel([
    ['<unk>', 2], ['<s>', 3], ['</s>', 3], ['<pad>', 3],
    ['<0xC3>', 6], ['<0xA9>', 6], ['<0xFF>', 6],
    ['\u2581hello', 1], ['\u2581world', 1], ['!', 1],
  ]);
  assert.equal(parseSentencePiecePieces(bytes).length, 10);
  const d = createDetokenizer(bytes);
  assert.equal(d.vocabSize, 10);
  assert.equal(d.push(1), '');          // CONTROL
  assert.equal(d.push(10), '');         // model pad == vocab size
  assert.equal(d.push(7), ' hello');    // U+2581 -> space, kept streaming
  assert.equal(d.push(8), ' world');
  assert.equal(d.push(9), '!');
  assert.equal(d.push(0), '\ufffd');    // UNKNOWN
  assert.equal(d.push(999), '\ufffd');  // beyond vocab
  // Byte fallback: é = C3 A9 split across pieces reassembles.
  assert.equal(d.push(4), '');          // incomplete tail held
  assert.equal(d.push(5), 'é');
  assert.equal(d.push(6), '\ufffd');    // definitively invalid, lossy now
  d.reset();
  assert.equal(d.push(4), '');
  assert.equal(d.flush(), '\ufffd');    // held tail flushes lossy
  assert.throws(() => createDetokenizer(new Uint8Array([0])), /wire type|truncated|no pieces/);
});
