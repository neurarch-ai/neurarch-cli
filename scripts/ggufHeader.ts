/**
 * ggufHeader: read a GGUF file's header (metadata and tensor table) without
 * downloading the weights, so `serve-check` sizes a llama.cpp launch from what
 * the file says instead of guessing the quant type from its name.
 *
 * A zero-dependency port of the header parse in `@huggingface/gguf`
 * (huggingface.js, packages/gguf, MIT, Copyright Hugging Face): little-endian
 * GGUF v2/v3, 64-bit counts and string lengths, typed key/value pairs and
 * arrays, then the tensor infos (name, dims, ggml type, offset). Like that
 * package it reads the file with HTTP range requests, starting with a few MB
 * and doubling until the header parses (tokenizer arrays make a header tens of
 * MB on large-vocabulary models). Long arrays (the tokenizer) are counted, not
 * kept.
 *
 * Tensor bytes use ggml's block sizes (ggml/src/ggml-common.h,
 * ggml-org/llama.cpp@547208dca, MIT): bytes = elements / block_size x type_size.
 */
import fs from 'node:fs';
import type { GgufSummary } from '../src/utils/serveConfigCheck';

/** ggml_type -> { name, block_size, type_size } (ggml.h enum, ggml-common.h static_asserts). */
export const GGML_TYPES: Record<number, { name: string; block: number; size: number }> = {
  0: { name: 'F32', block: 1, size: 4 }, 1: { name: 'F16', block: 1, size: 2 }, 2: { name: 'Q4_0', block: 32, size: 18 },
  3: { name: 'Q4_1', block: 32, size: 20 }, 6: { name: 'Q5_0', block: 32, size: 22 }, 7: { name: 'Q5_1', block: 32, size: 24 },
  8: { name: 'Q8_0', block: 32, size: 34 }, 9: { name: 'Q8_1', block: 32, size: 36 }, 10: { name: 'Q2_K', block: 256, size: 84 },
  11: { name: 'Q3_K', block: 256, size: 110 }, 12: { name: 'Q4_K', block: 256, size: 144 }, 13: { name: 'Q5_K', block: 256, size: 176 },
  14: { name: 'Q6_K', block: 256, size: 210 }, 15: { name: 'Q8_K', block: 256, size: 292 }, 16: { name: 'IQ2_XXS', block: 256, size: 66 },
  17: { name: 'IQ2_XS', block: 256, size: 74 }, 18: { name: 'IQ3_XXS', block: 256, size: 98 }, 19: { name: 'IQ1_S', block: 256, size: 50 },
  20: { name: 'IQ4_NL', block: 32, size: 18 }, 21: { name: 'IQ3_S', block: 256, size: 110 }, 22: { name: 'IQ2_S', block: 256, size: 82 },
  23: { name: 'IQ4_XS', block: 256, size: 136 }, 24: { name: 'I8', block: 1, size: 1 }, 25: { name: 'I16', block: 1, size: 2 },
  26: { name: 'I32', block: 1, size: 4 }, 27: { name: 'I64', block: 1, size: 8 }, 28: { name: 'F64', block: 1, size: 8 },
  29: { name: 'IQ1_M', block: 256, size: 56 }, 30: { name: 'BF16', block: 1, size: 2 }, 34: { name: 'TQ1_0', block: 256, size: 54 },
  35: { name: 'TQ2_0', block: 256, size: 66 }, 39: { name: 'MXFP4', block: 32, size: 17 }, 40: { name: 'NVFP4', block: 64, size: 36 },
  41: { name: 'Q1_0', block: 128, size: 18 }, 42: { name: 'Q2_0', block: 64, size: 18 },
};

/** llama_ftype (include/llama.h): general.file_type. */
export const LLAMA_FTYPES: Record<number, string> = {
  0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 7: 'Q8_0', 8: 'Q5_0', 9: 'Q5_1', 10: 'Q2_K', 11: 'Q3_K_S', 12: 'Q3_K_M', 13: 'Q3_K_L',
  14: 'Q4_K_S', 15: 'Q4_K_M', 16: 'Q5_K_S', 17: 'Q5_K_M', 18: 'Q6_K', 19: 'IQ2_XXS', 20: 'IQ2_XS', 21: 'Q2_K_S', 22: 'IQ3_XS',
  23: 'IQ3_XXS', 24: 'IQ1_S', 25: 'IQ4_NL', 26: 'IQ3_S', 27: 'IQ3_M', 28: 'IQ2_S', 29: 'IQ2_M', 30: 'IQ4_XS', 31: 'IQ1_M', 32: 'BF16',
  36: 'TQ1_0', 37: 'TQ2_0', 38: 'MXFP4_MOE', 39: 'NVFP4', 40: 'Q1_0', 41: 'Q2_0',
};

export interface GgufTensor { name: string; shape: number[]; type: number; offset: number }
export interface GgufHeader { version: number; kv: Record<string, unknown>; tensors: GgufTensor[]; headerBytes: number }

class NeedMore extends Error {}
const LONG_ARRAY = 256;

/** Parse a GGUF header from the start of a file. Throws NeedMore when the buffer ends early. */
export function parseGgufHeader(buf: Uint8Array): GgufHeader {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let o = 0;
  const need = (n: number) => { if (o + n > buf.byteLength) throw new NeedMore(); };
  const u8 = () => { need(1); return dv.getUint8(o++); };
  const u32 = () => { need(4); const v = dv.getUint32(o, true); o += 4; return v; };
  const u64 = () => { need(8); const v = Number(dv.getBigUint64(o, true)); o += 8; return v; };
  const str = () => { const n = u64(); need(n); const s = new TextDecoder().decode(buf.subarray(o, o + n)); o += n; return s; };
  const magic = new TextDecoder().decode(buf.subarray(0, 4));
  if (buf.byteLength >= 4 && magic !== 'GGUF') throw new Error(`not a GGUF file (magic "${magic}")`);
  o = 4;
  const version = u32();
  if (version < 2 || version > 3) throw new Error(`unsupported GGUF version ${version}`);
  const tensorCount = u64();
  const kvCount = u64();
  const value = (t: number): unknown => {
    switch (t) {
      case 0: return u8();
      case 1: { need(1); return dv.getInt8(o++); }
      case 2: { need(2); const v = dv.getUint16(o, true); o += 2; return v; }
      case 3: { need(2); const v = dv.getInt16(o, true); o += 2; return v; }
      case 4: return u32();
      case 5: { need(4); const v = dv.getInt32(o, true); o += 4; return v; }
      case 6: { need(4); const v = dv.getFloat32(o, true); o += 4; return v; }
      case 7: return u8() !== 0;
      case 8: return str();
      case 9: {
        const et = u32();
        const n = u64();
        if (n > LONG_ARRAY) { for (let i = 0; i < n; i++) value(et); return { arrayOf: et, length: n }; }
        const a: unknown[] = [];
        for (let i = 0; i < n; i++) a.push(value(et));
        return a;
      }
      case 10: return u64();
      case 11: { need(8); const v = Number(dv.getBigInt64(o, true)); o += 8; return v; }
      case 12: { need(8); const v = dv.getFloat64(o, true); o += 8; return v; }
      default: throw new Error(`unknown GGUF value type ${t}`);
    }
  };
  const kv: Record<string, unknown> = {};
  for (let i = 0; i < kvCount; i++) { const k = str(); kv[k] = value(u32()); }
  const tensors: GgufTensor[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = str();
    const nd = u32();
    const shape: number[] = [];
    for (let d = 0; d < nd; d++) shape.push(u64());
    const type = u32();
    const offset = u64();
    tensors.push({ name, shape, type, offset });
  }
  return { version, kv, tensors, headerBytes: o };
}

export function tensorBytes(t: GgufTensor): number | null {
  const g = GGML_TYPES[t.type];
  if (!g) return null;
  const n = t.shape.reduce((a, b) => a * b, 1);
  return (n / g.block) * g.size;
}

/** Read a header from a local path or a URL, growing the read until it parses. */
export async function readGgufHeader(src: string, fetchImpl: typeof fetch = fetch, token?: string, maxBytes = 256 * 1024 * 1024): Promise<GgufHeader> {
  let size = 4 * 1024 * 1024;
  const local = !/^https?:\/\//.test(src);
  for (;;) {
    let buf: Uint8Array;
    if (local) {
      const fd = fs.openSync(src, 'r');
      try { const b = Buffer.alloc(size); const n = fs.readSync(fd, b, 0, size, 0); buf = new Uint8Array(b.buffer, b.byteOffset, n); } finally { fs.closeSync(fd); }
    } else {
      const res = await fetchImpl(src, { headers: { Range: `bytes=0-${size - 1}`, ...(token ? { Authorization: `Bearer ${token}` } : {}) } });
      if (!res.ok && res.status !== 206) throw new Error(`HTTP ${res.status} reading ${src}`);
      buf = new Uint8Array(await res.arrayBuffer());
    }
    try { return parseGgufHeader(buf); } catch (e) {
      if (!(e instanceof NeedMore)) throw e;
      if (buf.byteLength < size) throw new Error('the file ends inside its header');
      if (size >= maxBytes) throw new Error(`header larger than ${maxBytes} bytes`);
      size *= 2;
    }
  }
}

/** Fold one or more shards' headers into what serve-check reads. */
export function summarizeGguf(headers: GgufHeader[], source: string): GgufSummary {
  const kv = headers[0].kv;
  const arch = String(kv['general.architecture'] ?? '');
  const a = (k: string) => kv[`${arch}.${k}`];
  const n = (v: unknown) => (typeof v === 'number' ? v : null);
  const byType = new Map<number, number>();
  let total = 0, count = 0;
  for (const h of headers) for (const t of h.tensors) {
    const b = tensorBytes(t);
    if (b == null) continue;
    total += b; count++;
    byType.set(t.type, (byType.get(t.type) ?? 0) + b);
  }
  const dominant = [...byType.entries()].sort((x, y) => y[1] - x[1])[0]?.[0];
  const ft = n(kv['general.file_type']);
  const hkv = a('attention.head_count_kv');
  return {
    source,
    arch,
    fileType: ft != null ? (LLAMA_FTYPES[ft] ?? `file_type ${ft}`) : null,
    tensorBytes: total,
    tensorCount: count,
    dominantType: dominant != null ? GGML_TYPES[dominant].name : null,
    blockCount: n(a('block_count')),
    contextLength: n(a('context_length')),
    headCount: n(a('attention.head_count')),
    headCountKv: Array.isArray(hkv) ? (hkv as number[]) : n(hkv),
    keyLength: n(a('attention.key_length')),
    valueLength: n(a('attention.value_length')),
    embeddingLength: n(a('embedding_length')),
    slidingWindow: n(a('attention.sliding_window')),
    kvLoraRank: n(a('attention.kv_lora_rank')),
    ropeDim: n(a('rope.dimension_count')),
  };
}

/**
 * The GGUF file(s) a llama.cpp launch loads: `-m <path>` (a local file), or
 * `-hf <repo>[:<quant>]` / `-hff <file>` on the Hub, where the quant tag picks
 * the file and every shard of a split file is read.
 */
export async function ggufFromLaunch(
  a: { model?: string; ggufFile?: string; hfRepo?: string },
  fetchImpl: typeof fetch = fetch,
  token?: string,
): Promise<GgufSummary | { error: string } | null> {
  try {
    if (a.model && /\.gguf$/i.test(a.model) && fs.existsSync(a.model)) return summarizeGguf([await readGgufHeader(a.model)], a.model);
    const ref = a.hfRepo ?? (a.model && /^[\w.-]+\/[\w.-]+(:[\w.-]+)?$/.test(a.model) && !/\.gguf$/i.test(a.model) && !fs.existsSync(a.model) ? a.model : null);
    if (!ref && a.model && /\.gguf$/i.test(a.model)) return { error: `${a.model} is not a readable local file` };
    if (!ref) return null;
    const [repo, tag] = ref.split(':');
    const res = await fetchImpl(`https://huggingface.co/api/models/${repo}/tree/main?recursive=1`, { headers: token ? { Authorization: `Bearer ${token}` } : {} });
    if (!res.ok) return { error: `the Hub listing for ${repo} answered ${res.status}` };
    const files = ((await res.json()) as Array<{ path: string; type: string }>).filter(f => f.type === 'file' && /\.gguf$/i.test(f.path) && !/mmproj/i.test(f.path)).map(f => f.path);
    const wanted = a.ggufFile && !a.ggufFile.includes(':') && /\.gguf$/i.test(a.ggufFile) ? a.ggufFile : null;
    const q = (tag ?? 'Q4_K_M').toUpperCase().replace(/-/g, '_');
    const pick = wanted ? files.filter(f => f.endsWith(wanted)) : files.filter(f => new RegExp(`(^|[^A-Z0-9])${q}([^A-Z0-9]|$)`).test(f.toUpperCase().replace(/-/g, '_')));
    if (!pick.length) return { error: `no ${wanted ?? q} .gguf in ${repo} (${files.length} GGUF files listed)` };
    const split = /-(\d{5})-of-(\d{5})\.gguf$/i.exec(pick[0]);
    const shards = split ? pick.filter(f => f.replace(/-\d{5}-of-\d{5}\.gguf$/i, '') === pick[0].replace(/-\d{5}-of-\d{5}\.gguf$/i, '')).sort() : [pick.sort((x, y) => x.length - y.length)[0]];
    const headers: GgufHeader[] = [];
    for (const s of shards) headers.push(await readGgufHeader(`https://huggingface.co/${repo}/resolve/main/${s}`, fetchImpl, token));
    return summarizeGguf(headers, `huggingface.co/${repo}/${shards.length > 1 ? `${shards[0]} (+${shards.length - 1} shards)` : shards[0]}`);
  } catch (e) {
    return { error: (e as Error).message };
  }
}
