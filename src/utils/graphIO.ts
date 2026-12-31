// Connectivity has one source of truth: the model's `connections[]` list. Each
// component ALSO carries denormalized `inputs`/`outputs` id arrays for fast local
// lookups (many readers walk them instead of scanning all edges). Those arrays
// are derived, never authored: they must always equal what `connections` imply.
//
// This module centralizes that derivation. Previously the same filter-based
// rebuild was copy-pasted across the store and loaders (and ran O(V*E)); here it
// lives once and runs O(V+E).

import type { MLComponent, ComponentConnection } from '@/types';

/**
 * Rebuild every component's inputs/outputs from the connection list (the single
 * source of truth). Mutates the components in place and returns them.
 */
export function rebuildNodeIO(
  components: MLComponent[],
  connections: ComponentConnection[],
): MLComponent[] {
  const incoming = new Map<string, string[]>();
  const outgoing = new Map<string, string[]>();
  for (const conn of connections) {
    let outs = outgoing.get(conn.from);
    if (!outs) outgoing.set(conn.from, (outs = []));
    outs.push(conn.to);
    let ins = incoming.get(conn.to);
    if (!ins) incoming.set(conn.to, (ins = []));
    ins.push(conn.from);
  }
  for (const comp of components) {
    comp.inputs = incoming.get(comp.id) ?? [];
    comp.outputs = outgoing.get(comp.id) ?? [];
  }
  return components;
}

/**
 * Derived connectivity accessors — the forward path for reading a node's
 * neighbours. Today the denormalized `component.inputs`/`.outputs` arrays still
 * exist (they are part of the shared graph-core schema and read in ~two dozen
 * places), so removing them is a coordinated cross-repo change. New code should
 * prefer these, which compute from `connections` (the source of truth) and never
 * go stale, so the eventual field removal has a ready on-ramp.
 */
export function inputsOf(connections: ComponentConnection[], id: string): string[] {
  return connections.filter(c => c.to === id).map(c => c.from);
}
export function outputsOf(connections: ComponentConnection[], id: string): string[] {
  return connections.filter(c => c.from === id).map(c => c.to);
}

const sameSet = (a: string[] = [], b: string[] = []): boolean =>
  a.length === b.length && a.every(x => b.includes(x));

/**
 * True if every component's inputs/outputs already match what `connections`
 * imply. Used by tests/guards to prove the two representations are in sync.
 */
export function nodeIOConsistent(
  components: MLComponent[],
  connections: ComponentConnection[],
): boolean {
  const expected = new Map(components.map(c => [c.id, { inputs: c.inputs ?? [], outputs: c.outputs ?? [] }]));
  const derived = rebuildNodeIO(
    components.map(c => ({ ...c, inputs: [], outputs: [] })),
    connections,
  );
  return derived.every(c => {
    const e = expected.get(c.id)!;
    return sameSet(c.inputs, e.inputs) && sameSet(c.outputs, e.outputs);
  });
}
