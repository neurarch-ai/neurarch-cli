/**
 * Read what a Hub checkpoint actually contains, from its safetensors header
 * alone.
 *
 * Every other number we show about a Hugging Face model is derived from
 * `config.json`, which is the model's CLAIM. The safetensors header is the
 * FILE: every tensor's name, dtype and shape, sitting in the first few hundred
 * kilobytes of each weight file. Two HTTP Range requests per file fetch it
 * (8 bytes for the header length, then the header) and nothing else is
 * downloaded; a 70B checkpoint costs about as much as its config.json.
 *
 * Works in the browser (Hub answers CORS with Range) and under Node (the
 * neurarch-mcp bundle and the model-scan scripts), with the caller supplying
 * the auth headers. Errors are typed so a caller can count them by reason
 * rather than guess.
 */

export interface TensorMeta {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

/** Tensor name -> meta, merged across shards, `__metadata__` removed. */
export type TensorHeader = Record<string, TensorMeta>;

export interface HubHeaders {
  /** Weight files read, in the order read. */
  files: string[];
  tensors: TensorHeader;
  /** The `__metadata__` blocks, keyed by file. */
  metadata: Record<string, Record<string, string>>;
}

export type HeaderFetchKind = 'no-safetensors' | 'unauthorized' | 'range-unsupported' | 'network' | 'parse';

export class HeaderFetchError extends Error {
  constructor(public kind: HeaderFetchKind, message: string) {
    super(message);
    this.name = 'HeaderFetchError';
  }
}

export interface FetchHeadersOptions {
  headers?: Record<string, string>;
  fetchImpl?: typeof fetch;
  revision?: string;
  /** Refuse to read more shards than this (a 405-shard checkpoint is still 405 tiny requests, but say so). */
  maxShards?: number;
  concurrency?: number;
}

/** A single-file checkpoint we will read whole if the server ignores Range. */
const SMALL_FILE_BYTES = 8 * 1024 * 1024;
/** Same cap as safetensorsImporter: a header past this is not a header. */
const MAX_HEADER_BYTES = 100 * 1024 * 1024;

const INDEX_FILE = 'model.safetensors.index.json';
const SINGLE_FILE = 'model.safetensors';

export function resolveUrl(modelId: string, file: string, revision = 'main'): string {
  return `https://huggingface.co/${modelId}/resolve/${encodeURIComponent(revision)}/${file}`;
}

export function numel(shape: number[]): number {
  return shape.reduce((n, d) => n * d, 1);
}

export interface HeaderSummary {
  tensorCount: number;
  paramCount: number;
  dtypes: Record<string, number>;
}

export function summarizeHeader(tensors: TensorHeader): HeaderSummary {
  const dtypes: Record<string, number> = {};
  let paramCount = 0;
  let tensorCount = 0;
  for (const meta of Object.values(tensors)) {
    if (!meta || !Array.isArray(meta.shape)) continue;
    tensorCount++;
    paramCount += numel(meta.shape);
    dtypes[meta.dtype] = (dtypes[meta.dtype] ?? 0) + 1;
  }
  return { tensorCount, paramCount, dtypes };
}

/** Parse a raw safetensors header JSON into tensors + metadata. */
export function splitHeader(raw: Record<string, unknown>): { tensors: TensorHeader; metadata: Record<string, string> } {
  const tensors: TensorHeader = {};
  let metadata: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw)) {
    if (k === '__metadata__') { metadata = (v as Record<string, string>) ?? {}; continue; }
    const m = v as TensorMeta;
    if (m && Array.isArray(m.shape) && typeof m.dtype === 'string') tensors[k] = m;
  }
  return { tensors, metadata };
}

function readHeaderLength(bytes: Uint8Array): number {
  const view = new DataView(bytes.buffer, bytes.byteOffset, 8);
  const lo = view.getUint32(0, true);
  const hi = view.getUint32(4, true);
  if (hi > 0 || lo > MAX_HEADER_BYTES) throw new HeaderFetchError('parse', `safetensors header length ${hi ? 'overflows' : lo} is not a header`);
  return lo;
}

async function fetchRange(
  url: string,
  range: string,
  opts: FetchHeadersOptions,
): Promise<{ status: number; bytes: Uint8Array | null; contentLength: number | null; body: Response }> {
  const f = opts.fetchImpl ?? fetch;
  let r: Response;
  // 429 and 5xx are the Hub's CDN asking for patience, not a fact about the
  // file: back off (honouring Retry-After) a few times before calling it a
  // network failure. Everything else is returned to the caller as-is.
  for (let attempt = 0; ; attempt++) {
    try {
      r = await f(url, { headers: { ...(opts.headers ?? {}), Range: `bytes=${range}` } });
    } catch (e) {
      if (attempt >= RETRIES) throw new HeaderFetchError('network', `${url}: ${(e as Error).message}`);
      await sleep(500 * 2 ** attempt);
      continue;
    }
    if ((r.status === 429 || r.status >= 500) && attempt < RETRIES) {
      const ra = Number(r.headers.get('retry-after'));
      try { await r.body?.cancel(); } catch { /* nothing to cancel */ }
      await sleep(Number.isFinite(ra) && ra > 0 ? ra * 1000 : 500 * 2 ** attempt);
      continue;
    }
    break;
  }
  const contentLength = Number(r.headers.get('content-length'));
  return { status: r.status, bytes: null, contentLength: Number.isFinite(contentLength) ? contentLength : null, body: r };
}

const RETRIES = 5;
const sleep = (ms: number) => new Promise((res) => setTimeout(res, ms));

/** One file's header, via two Range requests (or one whole read of a small file). */
export async function fetchFileHeader(url: string, opts: FetchHeadersOptions = {}): Promise<{ tensors: TensorHeader; metadata: Record<string, string> }> {
  const head = await fetchRange(url, '0-7', opts);
  if (head.status === 401 || head.status === 403) throw new HeaderFetchError('unauthorized', `${url}: ${head.status}`);
  if (head.status === 404) throw new HeaderFetchError('no-safetensors', `${url}: 404`);
  if (head.status !== 206 && head.status !== 200) throw new HeaderFetchError('network', `${url}: ${head.status}`);

  let raw: Record<string, unknown>;
  if (head.status === 200) {
    // The server ignored Range. A small file we read whole; a large one we refuse
    // rather than silently downloading weights.
    if (head.contentLength != null && head.contentLength > SMALL_FILE_BYTES) {
      try { await head.body.body?.cancel(); } catch { /* nothing to cancel */ }
      throw new HeaderFetchError('range-unsupported', `${url}: server ignored Range on a ${head.contentLength}-byte file`);
    }
    const all = new Uint8Array(await head.body.arrayBuffer());
    if (all.byteLength < 8) throw new HeaderFetchError('parse', `${url}: shorter than a header length`);
    const n = readHeaderLength(all);
    if (all.byteLength < 8 + n) throw new HeaderFetchError('parse', `${url}: truncated header`);
    raw = parseJson(all.subarray(8, 8 + n), url);
  } else {
    const first = new Uint8Array(await head.body.arrayBuffer());
    if (first.byteLength < 8) throw new HeaderFetchError('parse', `${url}: shorter than a header length`);
    const n = readHeaderLength(first);
    const rest = await fetchRange(url, `8-${8 + n - 1}`, opts);
    if (rest.status !== 206 && rest.status !== 200) throw new HeaderFetchError('network', `${url}: ${rest.status} on header body`);
    const bytes = new Uint8Array(await rest.body.arrayBuffer());
    raw = parseJson(bytes.byteLength > n ? bytes.subarray(0, n) : bytes, url);
  }
  return splitHeader(raw);
}

function parseJson(bytes: Uint8Array, url: string): Record<string, unknown> {
  try {
    return JSON.parse(new TextDecoder().decode(bytes));
  } catch (e) {
    throw new HeaderFetchError('parse', `${url}: header is not JSON (${(e as Error).message})`);
  }
}

/** Which weight files a repo has: the sharded index, the single file, or root-level *.safetensors from the API. */
export async function listWeightFiles(modelId: string, opts: FetchHeadersOptions = {}): Promise<string[]> {
  const f = opts.fetchImpl ?? fetch;
  const headers = opts.headers ?? {};
  const rev = opts.revision ?? 'main';
  let idx: Response;
  try {
    idx = await f(resolveUrl(modelId, INDEX_FILE, rev), { headers });
  } catch (e) {
    throw new HeaderFetchError('network', `${modelId}: ${(e as Error).message}`);
  }
  if (idx.status === 401 || idx.status === 403) throw new HeaderFetchError('unauthorized', `${modelId}: ${idx.status} on ${INDEX_FILE}`);
  if (idx.ok) {
    const j = (await idx.json()) as { weight_map?: Record<string, string> };
    const files = [...new Set(Object.values(j.weight_map ?? {}))].sort();
    if (files.length) return files;
  }
  // No index: try the single file's existence cheaply, then fall back to the API's file list.
  const single = await fetchRange(resolveUrl(modelId, SINGLE_FILE, rev), '0-7', opts);
  try { await single.body.body?.cancel(); } catch { /* nothing to cancel */ }
  if (single.status === 200 || single.status === 206) return [SINGLE_FILE];
  if (single.status === 401 || single.status === 403) throw new HeaderFetchError('unauthorized', `${modelId}: ${single.status} on ${SINGLE_FILE}`);
  let info: Response;
  try {
    info = await f(`https://huggingface.co/api/models/${modelId}`, { headers });
  } catch (e) {
    throw new HeaderFetchError('network', `${modelId}: ${(e as Error).message}`);
  }
  if (!info.ok) throw new HeaderFetchError(info.status === 401 || info.status === 403 ? 'unauthorized' : 'network', `${modelId}: ${info.status} on api/models`);
  const j = (await info.json()) as { siblings?: { rfilename: string }[] };
  const files = (j.siblings ?? [])
    .map((s) => s.rfilename)
    .filter((n) => n.endsWith('.safetensors') && !n.includes('/'))
    .sort();
  if (!files.length) throw new HeaderFetchError('no-safetensors', `${modelId}: no root-level .safetensors file`);
  return files;
}

/** Every weight file's header, merged. Nothing but headers is read. */
export async function fetchHubSafetensorsHeaders(modelId: string, opts: FetchHeadersOptions = {}): Promise<HubHeaders> {
  const files = await listWeightFiles(modelId, opts);
  const max = opts.maxShards ?? 512;
  if (files.length > max) throw new HeaderFetchError('parse', `${modelId}: ${files.length} shards, above the ${max} cap`);
  const rev = opts.revision ?? 'main';
  const tensors: TensorHeader = {};
  const metadata: Record<string, Record<string, string>> = {};
  const limit = Math.max(1, opts.concurrency ?? 4);
  let next = 0;
  const results: { tensors: TensorHeader; metadata: Record<string, string> }[] = new Array(files.length);
  await Promise.all(Array.from({ length: Math.min(limit, files.length) }, async () => {
    while (next < files.length) {
      const i = next++;
      results[i] = await fetchFileHeader(resolveUrl(modelId, files[i], rev), opts);
    }
  }));
  results.forEach((r, i) => {
    Object.assign(tensors, r.tensors);
    if (Object.keys(r.metadata).length) metadata[files[i]] = r.metadata;
  });
  return { files, tensors, metadata };
}
