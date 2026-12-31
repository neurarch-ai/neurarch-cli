/** @vitest-environment node */
import { describe, expect, it } from 'vitest';
import {
  HeaderFetchError,
  fetchFileHeader,
  fetchHubSafetensorsHeaders,
  listWeightFiles,
  numel,
  summarizeHeader,
} from './safetensorsHub';

/** Bytes of a safetensors file: 8-byte LE header length, header JSON, then (fake) data. */
function safetensorsBytes(header: Record<string, unknown>, dataBytes = 64): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.byteLength + dataBytes);
  new DataView(out.buffer).setUint32(0, json.byteLength, true);
  out.set(json, 8);
  return out;
}

type Route = { status: number; bytes?: Uint8Array; json?: unknown; ignoreRange?: boolean };

/** A fake Hub that honours Range like the real one (206 + the requested slice) unless told to ignore it. */
function fakeFetch(routes: Record<string, Route>, log: string[] = []): typeof fetch {
  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const range = (init?.headers as Record<string, string> | undefined)?.Range;
    log.push(`${range ?? 'GET'} ${url}`);
    const r = routes[url];
    if (!r) return new Response(null, { status: 404 });
    if (r.json !== undefined) return new Response(JSON.stringify(r.json), { status: r.status });
    if (!r.bytes) return new Response(null, { status: r.status });
    if (range && !r.ignoreRange) {
      const [a, b] = range.replace('bytes=', '').split('-').map(Number);
      const slice = r.bytes.subarray(a, b + 1);
      return new Response(slice as unknown as BodyInit, { status: 206, headers: { 'content-length': String(slice.byteLength) } });
    }
    return new Response(r.bytes as unknown as BodyInit, { status: 200, headers: { 'content-length': String(r.bytes.byteLength) } });
  }) as typeof fetch;
}

const T = (shape: number[], dtype = 'BF16') => ({ dtype, shape, data_offsets: [0, 0] });
const base = 'https://huggingface.co/org/model/resolve/main/';

describe('fetchFileHeader', () => {
  it('reads a header with two Range requests and never the data', async () => {
    const bytes = safetensorsBytes({ __metadata__: { format: 'pt' }, 'a.weight': T([2, 3]) }, 10_000);
    const log: string[] = [];
    const f = fakeFetch({ [`${base}model.safetensors`]: { status: 206, bytes } }, log);
    const h = await fetchFileHeader(`${base}model.safetensors`, { fetchImpl: f });
    expect(h.tensors).toEqual({ 'a.weight': T([2, 3]) });
    expect(h.metadata).toEqual({ format: 'pt' });
    expect(log).toHaveLength(2);
    expect(log[0]).toMatch(/^bytes=0-7 /);
    const n = new TextEncoder().encode(JSON.stringify({ __metadata__: { format: 'pt' }, 'a.weight': T([2, 3]) })).byteLength;
    expect(log[1]).toMatch(new RegExp(`^bytes=8-${8 + n - 1} `));
  });

  it('reads a small file whole when the server ignores Range, and refuses a large one', async () => {
    const small = safetensorsBytes({ 'a.weight': T([4]) }, 16);
    const f = fakeFetch({
      [`${base}small.safetensors`]: { status: 200, bytes: small, ignoreRange: true },
    });
    const h = await fetchFileHeader(`${base}small.safetensors`, { fetchImpl: f });
    expect(h.tensors['a.weight']).toEqual(T([4]));

    const big = safetensorsBytes({ 'a.weight': T([4]) }, 9 * 1024 * 1024);
    const g = fakeFetch({ [`${base}big.safetensors`]: { status: 200, bytes: big, ignoreRange: true } });
    await expect(fetchFileHeader(`${base}big.safetensors`, { fetchImpl: g })).rejects.toMatchObject({ kind: 'range-unsupported' });
  });

  it('types the failures a scan has to count', async () => {
    const f = fakeFetch({
      [`${base}gated.safetensors`]: { status: 401 },
      [`${base}junk.safetensors`]: { status: 206, bytes: new Uint8Array([9, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x6e, 0x6f, 0x70, 0x65, 0, 0, 0, 0]) },
    });
    await expect(fetchFileHeader(`${base}gated.safetensors`, { fetchImpl: f })).rejects.toMatchObject({ kind: 'unauthorized' });
    await expect(fetchFileHeader(`${base}missing.safetensors`, { fetchImpl: f })).rejects.toMatchObject({ kind: 'no-safetensors' });
    await expect(fetchFileHeader(`${base}junk.safetensors`, { fetchImpl: f })).rejects.toBeInstanceOf(HeaderFetchError);
  });
});

describe('listWeightFiles and the merged read', () => {
  it('merges every shard named by the index, in order, and keeps per-file metadata', async () => {
    const s1 = safetensorsBytes({ __metadata__: { format: 'pt' }, 'model.layers.0.w.weight': T([2, 2]) });
    const s2 = safetensorsBytes({ 'model.layers.1.w.weight': T([2, 2]), 'lm_head.weight': T([10, 2]) });
    const log: string[] = [];
    const f = fakeFetch({
      [`${base}model.safetensors.index.json`]: { status: 200, json: { weight_map: { 'model.layers.1.w.weight': 'model-00002-of-00002.safetensors', 'model.layers.0.w.weight': 'model-00001-of-00002.safetensors', 'lm_head.weight': 'model-00002-of-00002.safetensors' } } },
      [`${base}model-00001-of-00002.safetensors`]: { status: 206, bytes: s1 },
      [`${base}model-00002-of-00002.safetensors`]: { status: 206, bytes: s2 },
    }, log);
    const h = await fetchHubSafetensorsHeaders('org/model', { fetchImpl: f });
    expect(h.files).toEqual(['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors']);
    expect(Object.keys(h.tensors).sort()).toEqual(['lm_head.weight', 'model.layers.0.w.weight', 'model.layers.1.w.weight']);
    expect(h.metadata).toEqual({ 'model-00001-of-00002.safetensors': { format: 'pt' } });
    expect(log.filter((l) => l.startsWith('GET')).length).toBe(1);
    const s = summarizeHeader(h.tensors);
    expect(s).toEqual({ tensorCount: 3, paramCount: 4 + 4 + 20, dtypes: { BF16: 3 } });
  });

  it('falls back to the single file, then to the API file list, and says when there is nothing', async () => {
    const single = safetensorsBytes({ 'w.weight': T([3]) });
    const f = fakeFetch({ [`${base}model.safetensors`]: { status: 206, bytes: single } });
    expect(await listWeightFiles('org/model', { fetchImpl: f })).toEqual(['model.safetensors']);

    const g = fakeFetch({
      'https://huggingface.co/api/models/org/model': { status: 200, json: { siblings: [{ rfilename: 'adapter_model.safetensors' }, { rfilename: 'sub/x.safetensors' }, { rfilename: 'README.md' }] } },
    });
    expect(await listWeightFiles('org/model', { fetchImpl: g })).toEqual(['adapter_model.safetensors']);

    const none = fakeFetch({ 'https://huggingface.co/api/models/org/model': { status: 200, json: { siblings: [{ rfilename: 'pytorch_model.bin' }] } } });
    await expect(listWeightFiles('org/model', { fetchImpl: none })).rejects.toMatchObject({ kind: 'no-safetensors' });
  });

  it('numel treats a scalar as one element', () => {
    expect(numel([])).toBe(1);
    expect(numel([3, 4])).toBe(12);
  });
});
