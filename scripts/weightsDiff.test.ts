import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { mkdtempSync, rmSync, writeFileSync, mkdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { editShape, readSafetensors, renderWeightsDiffText, weightsDiff } from './weightsDiff';

function f32(rows: number, cols: number, at: (r: number, c: number) => number): Buffer {
  const b = Buffer.alloc(rows * cols * 4);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) b.writeFloatLE(at(r, c), (r * cols + c) * 4);
  return b;
}
function write(path: string, tensors: Record<string, { rows: number; cols: number; data: Buffer }>) {
  const header: Record<string, unknown> = { __metadata__: { format: 'pt' } };
  let off = 0;
  for (const [k, t] of Object.entries(tensors)) {
    header[k] = { dtype: 'F32', shape: [t.rows, t.cols], data_offsets: [off, off + t.data.length] };
    off += t.data.length;
  }
  const json = Buffer.from(JSON.stringify(header));
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(json.length));
  writeFileSync(path, Buffer.concat([len, json, ...Object.values(tensors).map((t) => t.data)]));
}

const R = 48, C = 96;
const w = (r: number, c: number) => Math.sin(r * 12.9 + c * 78.2);
// The published edit's form: a rank-1 update confined to some columns of one matrix.
const rankOne = (r: number, c: number) => (c < 8 ? 0.25 * Math.cos(r) * (1 + c / 8) : 0);

describe('editShape', () => {
  it('reads a rank-1 edit confined to 8 columns', () => {
    const a = Array.from({ length: R * C }, (_, i) => w(Math.floor(i / C), i % C));
    const b = a.map((x, i) => x + rankOne(Math.floor(i / C), i % C));
    const e = editShape(a, b, R, C);
    expect(e.changedCols).toBe(8);
    expect(e.changedRows).toBe(R);
    expect(e.topComponentShare).toBeGreaterThan(0.9999);
  });
  it('does not call a diffuse change rank 1', () => {
    const a = new Array(R * C).fill(0).map((_, i) => w(Math.floor(i / C), i % C));
    const b = a.map((x, i) => x + 0.1 * Math.sin(i * i * 0.37));
    const e = editShape(a, b, R, C);
    expect(e.changedCols).toBe(C);
    expect(e.topComponentShare).toBeLessThan(0.3);
  });
  it('reports nothing for identical tensors', () => {
    const a = [1, 2, 3, 4];
    expect(editShape(a, a, 2, 2)).toMatchObject({ changedElements: 0, relativeChange: 0, topComponentShare: 0 });
  });
});

describe('weightsDiff on files', () => {
  let dir: string;
  beforeAll(() => {
    dir = mkdtempSync(join(tmpdir(), 'wd-'));
    const other = { rows: 4, cols: 4, data: f32(4, 4, (r, c) => r + c) };
    write(join(dir, 'a.safetensors'), { 'model.layers.0.w.weight': { rows: R, cols: C, data: f32(R, C, w) }, 'model.layers.1.w.weight': other });
    write(join(dir, 'b.safetensors'), { 'model.layers.0.w.weight': { rows: R, cols: C, data: f32(R, C, (r, c) => w(r, c) + rankOne(r, c)) }, 'model.layers.1.w.weight': other });
    mkdirSync(join(dir, 'sharded'));
    write(join(dir, 'sharded', '1.safetensors'), { 'model.layers.0.w.weight': { rows: R, cols: C, data: f32(R, C, w) } });
    write(join(dir, 'sharded', '2.safetensors'), { 'model.layers.1.w.weight': other });
  });
  afterAll(() => rmSync(dir, { recursive: true, force: true }));

  it('names the changed tensor and its shape, and says it does not read behaviour', () => {
    const r = weightsDiff(join(dir, 'a.safetensors'), join(dir, 'b.safetensors'));
    expect(r.lineage.changed).toBe(1);
    expect(r.changed[0].name).toBe('model.layers.0.w.weight');
    expect(r.changed[0].edit!.changedCols).toBe(8);
    expect(r.a.digest).not.toBe(r.b.digest);
    const text = renderWeightsDiffText(r);
    expect(text).toMatch(/8 of 96 columns/);
    expect(r.changedElementsExact).toEqual({ elements: 8 * R, of: R * C + 16 });
    expect(text).toMatch(/nothing about what the difference does to behaviour/);
  });
  it('keeps the digest across a re-shard of the same values', () => {
    const r = weightsDiff(join(dir, 'a.safetensors'), join(dir, 'sharded'));
    expect(r.lineage.verdict).toBe('identical');
    expect(r.a.digest).toBe(r.b.digest);
  });
  it('counts tensors past the limit rather than dropping them', () => {
    const r = weightsDiff(join(dir, 'a.safetensors'), join(dir, 'b.safetensors'), { maxTensors: 0 });
    expect(r.notShaped).toBe(1);
    expect(renderWeightsDiffText(r)).toMatch(/1 more changed tensor counted/);
  });
  it('refuses a file that is not safetensors', () => {
    const p = join(dir, 'x.safetensors');
    writeFileSync(p, Buffer.alloc(32, 0xff));
    expect(() => readSafetensors(p)).toThrow();
  });
});
