import { describe, it, expect } from 'vitest';
import { blockRegistry, createBlock } from './blockLibrary';

// blockLibrary has (historically) two sources of truth: the `blockRegistry`
// metadata array (which carries a hand-typed `layerCount`) and the
// `buildBlockUnit` switch that actually wires the layers. This suite makes the
// switch the single source of truth and pins the metadata to it, so the two can
// no longer drift silently in CI.

describe('blockLibrary: registry ⇄ factory parity', () => {
  it('every registered block builds without throwing and is non-empty', () => {
    const failures: string[] = [];
    for (const def of blockRegistry) {
      try {
        const inst = createBlock(def.id, 't');
        if (inst.components.length === 0) failures.push(`${def.id}: built 0 components`);
      } catch (e) {
        failures.push(`${def.id}: threw ${(e as Error).message}`);
      }
    }
    expect(failures, failures.join('\n')).toEqual([]);
  });

  it('layerCount matches the actual built component count (no drift)', () => {
    const mismatches: string[] = [];
    for (const def of blockRegistry) {
      const built = createBlock(def.id, 't').components.length;
      if (def.layerCount !== built) {
        mismatches.push(`${def.id}: layerCount=${def.layerCount} but factory builds ${built}`);
      }
    }
    expect(mismatches, `layerCount drifted from buildBlockUnit:\n${mismatches.join('\n')}`).toEqual([]);
  });

  it('has no duplicate block ids', () => {
    const ids = blockRegistry.map(b => b.id);
    const dupes = ids.filter((id, i) => ids.indexOf(id) !== i);
    expect(dupes, `duplicate ids: ${dupes.join(', ')}`).toEqual([]);
  });

  it('every block wires its layers into a connected unit (no stray nodes)', () => {
    const stray: string[] = [];
    for (const def of blockRegistry) {
      const inst = createBlock(def.id, 't');
      if (inst.components.length < 2) continue; // single-node blocks need no edges
      const touched = new Set<string>();
      for (const c of inst.connections) { touched.add(c.from); touched.add(c.to); }
      const loose = inst.components.filter(c => !touched.has(c.id)).map(c => c.id);
      if (loose.length) stray.push(`${def.id}: unconnected ${loose.join(', ')}`);
    }
    expect(stray, stray.join('\n')).toEqual([]);
  });

  it('repeatable blocks grow with the repeat factor', () => {
    for (const def of blockRegistry.filter(b => b.repeatable)) {
      const one = createBlock(def.id, 't', 1).components.length;
      const three = createBlock(def.id, 't', 3).components.length;
      expect(three, `${def.id} did not scale with repeat`).toBeGreaterThan(one);
    }
  });

  // Full structural snapshot of every block (prefix stripped so it is stable).
  // This locks the exact topology buildBlockUnit produces, so any accidental
  // change to a block's wiring — or a future switch->data migration — is caught.
  it('produces a stable structural snapshot for every block', () => {
    const strip = (id: string) => id.replace(/^t-/, '');
    const structure = Object.fromEntries(
      [...blockRegistry]
        .sort((a, b) => a.id.localeCompare(b.id))
        .map(def => {
          const inst = createBlock(def.id, 't');
          return [def.id, {
            comps: inst.components.map(c => ({
              id: strip(c.id), type: c.type, name: c.name, scope: c.scope, params: c.params,
            })),
            conns: inst.connections.map(cn => ({ from: strip(cn.from), to: strip(cn.to) })),
          }];
        }),
    );
    expect(structure).toMatchSnapshot();
  });
});
