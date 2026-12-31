/**
 * `neurarch weights-diff <a> <b>`: what differs between two local checkpoints,
 * from the bytes, on this machine. Tensor fingerprints use the same 16-hex
 * sha256 as scripts/tensor-index, so the verdict is `weightLineage` unchanged.
 * What this adds is the shape of each edit, which a hash cannot give: how many
 * rows and columns moved, how large the change is against the tensor, and how
 * much of it one rank-1 component explains. That needs both tensors' values,
 * so it runs where the weights are.
 *
 * Nothing here says what an edit does to behaviour.
 */
import { createHash } from 'node:crypto';
import { closeSync, openSync, readdirSync, readSync, statSync } from 'node:fs';
import { basename, join } from 'node:path';
import { alignNames, lineageSentence, weightLineage, type TensorIndexRow, type WeightLineage } from './tensorIndex';

interface TensorLoc { file: string; offset: number; bytes: number; dtype: string; shape: number[] }
export type TensorMap = Map<string, TensorLoc>;

const CHUNK = 8 << 20;
/** Past this many elements a changed tensor gets a hash verdict only: the delta is held as float32. */
const MAX_SHAPE_ELEMENTS = 1 << 28;
const POWER_ITERATIONS = 40;

function readAt(fd: number, offset: number, length: number): Buffer {
  const b = Buffer.allocUnsafe(length);
  let got = 0;
  while (got < length) {
    const n = readSync(fd, b, got, length - got, offset + got);
    if (n === 0) throw new Error('file ended inside a tensor');
    got += n;
  }
  return b;
}

/** The tensors of one .safetensors file or of every .safetensors file in a directory. */
export function readSafetensors(path: string): TensorMap {
  const files = statSync(path).isDirectory()
    ? readdirSync(path).filter((f) => f.endsWith('.safetensors')).sort().map((f) => join(path, f))
    : [path];
  if (!files.length) throw new Error(`no .safetensors file in ${path}`);
  const out: TensorMap = new Map();
  for (const file of files) {
    const fd = openSync(file, 'r');
    try {
      const size = statSync(file).size;
      const headerLen = Number(readAt(fd, 0, 8).readBigUInt64LE(0));
      if (headerLen <= 0 || 8 + headerLen > size) throw new Error(`${basename(file)} is not a safetensors file`);
      const header = JSON.parse(readAt(fd, 8, headerLen).toString('utf8')) as Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>;
      for (const [name, t] of Object.entries(header)) {
        if (name === '__metadata__') continue;
        out.set(name, { file, offset: 8 + headerLen + t.data_offsets[0], bytes: t.data_offsets[1] - t.data_offsets[0], dtype: t.dtype, shape: t.shape });
      }
    } finally { closeSync(fd); }
  }
  return out;
}

function hashTensor(t: TensorLoc): string {
  const fd = openSync(t.file, 'r');
  try {
    const h = createHash('sha256');
    for (let at = 0; at < t.bytes; at += CHUNK) h.update(readAt(fd, t.offset + at, Math.min(CHUNK, t.bytes - at)));
    return h.digest('hex').slice(0, 16);
  } finally { closeSync(fd); }
}

/** A tensor index row for a local checkpoint: one pass over the bytes, nothing written. */
export function fingerprintLocal(label: string, tensors: TensorMap, at: string): TensorIndexRow {
  const t: TensorIndexRow['t'] = {};
  for (const name of [...tensors.keys()].sort()) {
    const x = tensors.get(name)!;
    t[name] = [hashTensor(x), x.shape.reduce((p, n) => p * n, 1), x.dtype];
  }
  return { repo: label, sha: 'local', at, t };
}

/**
 * One digest for a whole checkpoint: independent of shard layout and tensor
 * order, so a re-shard of the same values keeps it and any edited byte changes it.
 */
export function weightsDigest(row: TensorIndexRow): string {
  const h = createHash('sha256');
  for (const name of Object.keys(row.t).sort()) {
    const [hash, , dtype] = row.t[name];
    h.update(`${name}\0${dtype ?? ''}\0${hash}\n`);
  }
  return h.digest('hex');
}

function decoder(dtype: string): ((b: Buffer, i: number) => number) | null {
  const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
  if (dtype === 'BF16') return (b, i) => { u32[0] = b.readUInt16LE(i * 2) << 16; return f32[0]; };
  if (dtype === 'F32') return (b, i) => b.readFloatLE(i * 4);
  if (dtype === 'F16') return (b, i) => {
    const h = b.readUInt16LE(i * 2), s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    if (e === 0) return s * m * 2 ** -24;
    if (e === 31) return m ? NaN : s * Infinity;
    return s * (1 + m / 1024) * 2 ** (e - 15);
  };
  return null;
}

export interface EditShape {
  rows: number; cols: number;
  changedElements: number; changedRows: number; changedCols: number;
  /** ||b - a|| / ||a||. */
  relativeChange: number;
  /** Share of the delta's squared norm in its top singular component: 1 means exactly rank 1. */
  topComponentShare: number;
}

/** The shape of `b - a` for one 2-D tensor. Pure. The power iteration starts from a fixed vector, so a report repeats. */
export function editShape(a: ArrayLike<number>, b: ArrayLike<number>, rows: number, cols: number): EditShape {
  const d = new Float32Array(rows * cols);
  const rowHit = new Uint8Array(rows), colHit = new Uint8Array(cols);
  let changed = 0, base2 = 0, delta2 = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = r * cols + c, x = b[i] - a[i];
      base2 += a[i] * a[i];
      if (x !== 0) { d[i] = x; changed++; rowHit[r] = 1; colHit[c] = 1; delta2 += x * x; }
    }
  }
  let v = new Float64Array(cols);
  for (let c = 0; c < cols; c++) v[c] = 1 + ((c * 2654435761) % 1000) / 1000;
  let sigma2 = 0;
  for (let it = 0; it < POWER_ITERATIONS && delta2 > 0; it++) {
    const u = new Float64Array(rows);
    for (let r = 0; r < rows; r++) { let s = 0; for (let c = 0; c < cols; c++) s += d[r * cols + c] * v[c]; u[r] = s; }
    const w = new Float64Array(cols);
    for (let r = 0; r < rows; r++) { const ur = u[r]; if (ur !== 0) for (let c = 0; c < cols; c++) w[c] += d[r * cols + c] * ur; }
    let n = 0;
    for (let c = 0; c < cols; c++) n += w[c] * w[c];
    n = Math.sqrt(n);
    if (n === 0) break;
    sigma2 = n; // ||D^T D v|| with ||v|| = 1 converges to the top eigenvalue, sigma^2
    for (let c = 0; c < cols; c++) w[c] /= n;
    v = w;
  }
  return {
    rows, cols, changedElements: changed,
    changedRows: rowHit.reduce((s, x) => s + x, 0), changedCols: colHit.reduce((s, x) => s + x, 0),
    relativeChange: base2 > 0 ? Math.sqrt(delta2 / base2) : 0,
    topComponentShare: delta2 > 0 ? Math.min(1, sigma2 / delta2) : 0,
  };
}

function readValues(t: TensorLoc): Float32Array | null {
  const dec = decoder(t.dtype);
  if (!dec) return null;
  const n = t.shape.reduce((p, x) => p * x, 1);
  const fd = openSync(t.file, 'r');
  try {
    const raw = readAt(fd, t.offset, t.bytes), out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = dec(raw, i);
    return out;
  } finally { closeSync(fd); }
}

export interface ChangedTensor {
  name: string; dtype: string; shape: number[];
  edit: EditShape | null;
  /** Why `edit` is null. */
  unread: string | null;
}

export interface WeightsDiff {
  a: { label: string; digest: string; tensors: number };
  b: { label: string; digest: string; tensors: number };
  lineage: WeightLineage;
  sentence: string;
  changed: ChangedTensor[];
  /** Changed tensors past --max-tensors: counted, not read. */
  notShaped: number;
  /** Elements that actually moved, over all elements in `b`. Null unless every changed tensor was read. */
  changedElementsExact: { elements: number; of: number } | null;
  basis: string;
}

export const WEIGHTS_DIFF_BASIS = 'Read from the bytes of both checkpoints on this machine. It says which values differ and how the difference is shaped, and nothing about what the difference does to behaviour.';

export function weightsDiff(pathA: string, pathB: string, opts: { maxTensors?: number; at?: string } = {}): WeightsDiff {
  const at = opts.at ?? new Date().toISOString();
  const maxTensors = opts.maxTensors ?? 32;
  const ta = readSafetensors(pathA), tb = readSafetensors(pathB);
  const ra = fingerprintLocal(pathA, ta, at), rb = fingerprintLocal(pathB, tb, at);
  const lineage = weightLineage(ra, rb);
  const al = alignNames(Object.keys(ra.t), Object.keys(rb.t));
  const names = al.common.filter((k) => ra.t[al.base.get(k)!][0] !== rb.t[al.derivative.get(k)!][0]).sort();
  const changed: ChangedTensor[] = names.slice(0, maxTensors).map((k) => {
    const x = ta.get(al.base.get(k)!)!, y = tb.get(al.derivative.get(k)!)!;
    const row: ChangedTensor = { name: al.derivative.get(k)!, dtype: y.dtype, shape: y.shape, edit: null, unread: null };
    if (x.dtype !== y.dtype) row.unread = `stored as ${x.dtype} and ${y.dtype}`;
    else if (x.shape.join() !== y.shape.join()) row.unread = `shape ${x.shape.join('x')} against ${y.shape.join('x')}`;
    else if (y.shape.length !== 2) row.unread = `${y.shape.length}-D`;
    else if (y.shape[0] * y.shape[1] > MAX_SHAPE_ELEMENTS) row.unread = 'too large to hold as float32 here';
    else {
      const va = readValues(x), vb = readValues(y);
      if (!va || !vb) row.unread = `${y.dtype} is not decoded`;
      else row.edit = editShape(va, vb, y.shape[0], y.shape[1]);
    }
    return row;
  });
  return {
    a: { label: pathA, digest: weightsDigest(ra), tensors: ta.size },
    b: { label: pathB, digest: weightsDigest(rb), tensors: tb.size },
    lineage, sentence: lineageSentence(pathA, lineage), changed, notShaped: names.length - changed.length,
    changedElementsExact: names.length && changed.length === names.length && changed.every((c) => c.edit)
      ? { elements: changed.reduce((n, c) => n + c.edit!.changedElements, 0), of: Object.values(rb.t).reduce((n, t) => n + t[1], 0) }
      : null,
    basis: WEIGHTS_DIFF_BASIS,
  };
}

const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;

export function renderWeightsDiffText(r: WeightsDiff): string {
  const lines = [r.sentence, ''];
  for (const c of r.changed) {
    if (!c.edit) { lines.push(`  ${c.name}: changed, shape not read (${c.unread})`); continue; }
    const e = c.edit;
    lines.push(`  ${c.name} [${e.rows}x${e.cols}]: ${e.changedCols} of ${e.cols} columns, ${e.changedRows} of ${e.rows} rows, ${e.changedElements.toLocaleString('en-US')} elements; change is ${pct(e.relativeChange)} of the tensor's norm, ${pct(e.topComponentShare, 3)} of it in one rank-1 component`);
  }
  if (r.changedElementsExact) {
    const x = r.changedElementsExact;
    lines.push(`  ${x.elements.toLocaleString('en-US')} of ${x.of.toLocaleString('en-US')} elements moved (${pct(x.elements / x.of, 3)}).`);
  }
  if (r.notShaped) lines.push(`  ${r.notShaped} more changed tensor${r.notShaped === 1 ? '' : 's'} counted but not read (--max-tensors).`);
  if (r.changed.length || r.notShaped) lines.push('');
  lines.push(`a  ${r.a.digest}`, `b  ${r.b.digest}`, '', r.basis, '');
  return lines.join('\n');
}
