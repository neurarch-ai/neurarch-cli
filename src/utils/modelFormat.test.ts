import { describe, it, expect } from 'vitest';
import type { ModelArchitecture, MLComponent } from '../types';
import {
  wrapModelFile,
  parseModelFile,
  diffArchitectures,
  MODEL_FORMAT_VERSION,
} from './modelFormat';

function comp(name: string, type = 'linear', params: Record<string, unknown> = {}): MLComponent {
  return {
    id: `id-${name}`,
    type: type as MLComponent['type'],
    name,
    position: { x: 0, y: 0 },
    params,
    inputs: [],
    outputs: [],
  };
}

function model(components: MLComponent[], connections: ModelArchitecture['connections'] = []): ModelArchitecture {
  return { id: 'm1', name: 'test', components, connections };
}

describe('modelFormat: file envelope', () => {
  it('wraps into a versioned envelope and round-trips', () => {
    const m = model([comp('fc1'), comp('relu1', 'relu')]);
    const json = wrapModelFile(m);
    const parsed = JSON.parse(json);
    expect(parsed.formatVersion).toBe(MODEL_FORMAT_VERSION);
    expect(parsed.generator).toBe('neurarch');
    expect(parsed.$schema).toContain('neurarch.com');
    // parseModelFile unwraps back to the bare model
    expect(parseModelFile(json).components).toHaveLength(2);
    expect(parseModelFile(json).name).toBe('test');
  });

  it('parseModelFile accepts a legacy bare model (back-compat)', () => {
    const m = model([comp('fc1')]);
    const bareJson = JSON.stringify(m); // pre-v1 format: no envelope
    const parsed = parseModelFile(bareJson);
    expect(parsed.components).toHaveLength(1);
    expect(parsed.id).toBe('m1');
  });
});

describe('modelFormat: wrapped graphs', () => {
  it('unwraps a graph saved under a graph or model key with its own metadata', () => {
    const g = { id: 'g', name: 'g', components: [{ id: 'a', name: 'a', type: 'linear', params: {} }], connections: [] };
    expect(parseModelFile(JSON.stringify({ source: { tracer: 'x' }, graph: g })).components).toHaveLength(1);
    expect(parseModelFile(JSON.stringify({ note: 'y', model: g })).components).toHaveLength(1);
  });

  it('leaves a plain graph alone', () => {
    const g = { id: 'g', name: 'g', components: [], connections: [] };
    expect(parseModelFile(JSON.stringify(g))).toEqual(g);
  });
});

describe('modelFormat: diffArchitectures', () => {
  it('reports identical for the same graph', () => {
    const m = model([comp('fc1'), comp('relu1', 'relu')]);
    const d = diffArchitectures(m, structuredClone(m));
    expect(d.identical).toBe(true);
  });

  it('detects added and removed layers', () => {
    const prev = model([comp('fc1')]);
    const next = model([comp('fc1'), comp('fc2')]);
    const fwd = diffArchitectures(prev, next);
    expect(fwd.layersAdded).toEqual(['fc2']);
    expect(fwd.layersRemoved).toEqual([]);
    const back = diffArchitectures(next, prev);
    expect(back.layersRemoved).toEqual(['fc2']);
    expect(back.identical).toBe(false);
  });

  it('detects type and param changes on a same-named layer', () => {
    const prev = model([comp('block', 'linear', { features: 64 })]);
    const next = model([comp('block', 'conv2d', { features: 128 })]);
    const d = diffArchitectures(prev, next);
    expect(d.layersChanged).toHaveLength(1);
    expect(d.layersChanged[0].typeChanged).toEqual({ from: 'linear', to: 'conv2d' });
    expect(d.layersChanged[0].paramsChanged).toContain('features');
  });

  it('detects connection changes by from/to name', () => {
    const a = comp('a');
    const b = comp('b');
    const conn = { id: 'e1', from: a.id, to: b.id, fromPort: 'right' as const, toPort: 'left' as const };
    const prev = model([a, b], []);
    const next = model([a, b], [conn]);
    const d = diffArchitectures(prev, next);
    expect(d.connectionsAdded).toEqual(['a -> b']);
    expect(d.identical).toBe(false);
  });

  it('does not silently drop a duplicate-named layer on removal', () => {
    // Two layers share the name "Linear" (manual addComponent never uniquifies).
    // Occurrence-indexed keying must still report the removal of one of them
    // rather than collapsing both into one map entry.
    const l1 = { ...comp('Linear'), id: 'id-lin-1' };
    const l2 = { ...comp('Linear'), id: 'id-lin-2' };
    const prev = model([l1, l2]);
    const next = model([l1]);
    const d = diffArchitectures(prev, next);
    expect(d.layersRemoved).toEqual(['Linear']);
    expect(d.layersAdded).toEqual([]);
    expect(d.identical).toBe(false);
  });
});
