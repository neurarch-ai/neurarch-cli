import { describe, it, expect } from 'vitest';
import { rebuildNodeIO, nodeIOConsistent, inputsOf, outputsOf } from './graphIO';
import type { MLComponent, ComponentConnection } from '@/types';

const comp = (id: string): MLComponent => ({
  id, type: 'linear' as any, name: id, position: { x: 0, y: 0 },
  params: {}, inputs: [], outputs: [],
});
const edge = (from: string, to: string): ComponentConnection => ({
  id: `${from}->${to}`, from, to, fromPort: 'bottom', toPort: 'top',
});

describe('graphIO', () => {
  it('rebuilds inputs/outputs from connections', () => {
    const comps = [comp('a'), comp('b'), comp('c')];
    const conns = [edge('a', 'b'), edge('b', 'c')];
    rebuildNodeIO(comps, conns);
    expect(comps[0]).toMatchObject({ inputs: [], outputs: ['b'] });
    expect(comps[1]).toMatchObject({ inputs: ['a'], outputs: ['c'] });
    expect(comps[2]).toMatchObject({ inputs: ['b'], outputs: [] });
  });

  it('handles fan-in / fan-out', () => {
    const comps = [comp('x'), comp('y'), comp('merge')];
    const conns = [edge('x', 'merge'), edge('y', 'merge')];
    rebuildNodeIO(comps, conns);
    expect(comps[2].inputs.sort()).toEqual(['x', 'y']);
  });

  it('overwrites stale IO arrays', () => {
    const comps = [comp('a'), comp('b')];
    comps[0].outputs = ['ghost'];
    comps[1].inputs = ['ghost'];
    rebuildNodeIO(comps, [edge('a', 'b')]);
    expect(comps[0].outputs).toEqual(['b']);
    expect(comps[1].inputs).toEqual(['a']);
  });

  it('inputsOf / outputsOf derive neighbours from connections', () => {
    const conns = [edge('a', 'b'), edge('b', 'c'), edge('x', 'b')];
    expect(inputsOf(conns, 'b').sort()).toEqual(['a', 'x']);
    expect(outputsOf(conns, 'b')).toEqual(['c']);
    expect(inputsOf(conns, 'a')).toEqual([]);
    expect(outputsOf(conns, 'c')).toEqual([]);
  });

  it('nodeIOConsistent detects sync and drift', () => {
    const comps = [comp('a'), comp('b')];
    const conns = [edge('a', 'b')];
    rebuildNodeIO(comps, conns);
    expect(nodeIOConsistent(comps, conns)).toBe(true);
    comps[0].outputs = []; // introduce drift
    expect(nodeIOConsistent(comps, conns)).toBe(false);
  });
});
