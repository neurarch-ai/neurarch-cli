/**
 * modelFormat.ts — the `.neurarch` file format.
 *
 * Part of the "structural graph as system of record" thesis: if a team's
 * architecture spec is going to live in git (diffed in PRs, reviewed, owned),
 * the on-disk format needs (a) a version stamp so we can evolve it without
 * breaking old files, and (b) STABLE, diff-friendly serialization so a one-layer
 * change is a one-hunk diff, not a whole-file churn.
 *
 * Deliberately NO timestamp inside the file: an embedded export time would make
 * every re-export a spurious diff. The download filename carries the timestamp
 * instead (see modelStore.exportModel).
 *
 * Back-compat: parseModelFile() accepts BOTH the new envelope and a bare
 * ModelArchitecture (the pre-v1 format), so old saved files keep loading.
 */

import type { ModelArchitecture, MLComponent } from '../types';

export const MODEL_FORMAT_VERSION = 1;

export interface NeurarchModelFile {
  $schema?: string;
  formatVersion: number;
  generator: 'neurarch';
  model: ModelArchitecture;
}

/** Serialize a model into the versioned, diff-friendly envelope (pretty JSON). */
export function wrapModelFile(model: ModelArchitecture): string {
  const file: NeurarchModelFile = {
    $schema: 'https://neurarch.com/schema/model.v1.json',
    formatVersion: MODEL_FORMAT_VERSION,
    generator: 'neurarch',
    model,
  };
  return JSON.stringify(file, null, 2);
}

/** Type guard: is this parsed JSON the versioned envelope (vs a bare model)? */
function isModelFile(obj: unknown): obj is NeurarchModelFile {
  return (
    typeof obj === 'object' &&
    obj !== null &&
    'formatVersion' in obj &&
    'model' in obj &&
    typeof (obj as { model: unknown }).model === 'object'
  );
}

/**
 * Parse a `.neurarch` / legacy `.json` model file into a bare ModelArchitecture.
 * Accepts the versioned envelope or a bare model. Throws on invalid JSON; the
 * caller is expected to run validateModelArchitecture() on the result.
 */
export function parseModelFile(json: string): ModelArchitecture {
  const parsed: unknown = JSON.parse(json);
  if (isModelFile(parsed)) {
    // Future format-version migrations branch here on parsed.formatVersion.
    return parsed.model;
  }
  // A graph some tool wrapped with its own metadata, e.g. a traced fixture
  // saved as { source, graph }: unwrap the one field that holds a graph.
  if (parsed && typeof parsed === 'object' && !Array.isArray((parsed as { components?: unknown }).components)) {
    for (const key of ['graph', 'model'] as const) {
      const inner = (parsed as Record<string, unknown>)[key];
      if (inner && typeof inner === 'object' && Array.isArray((inner as { components?: unknown }).components)) {
        return inner as ModelArchitecture;
      }
    }
  }
  return parsed as ModelArchitecture;
}

// ── Structural diff (for PR review / "what changed") ─────────────────────────

export interface ModelDiff {
  layersAdded: string[];        // component names present in `next` but not `prev`
  layersRemoved: string[];      // present in `prev` but not `next`
  layersChanged: Array<{        // same name, different type or params
    name: string;
    typeChanged?: { from: string; to: string };
    paramsChanged?: string[];   // param keys whose values differ
  }>;
  connectionsAdded: string[];   // "from -> to" pairs new in `next`
  connectionsRemoved: string[];
  /** True when nothing structural differs (positions/cosmetics ignored). */
  identical: boolean;
}

function paramDiffKeys(a: Record<string, unknown>, b: Record<string, unknown>): string[] {
  const keys = new Set([...Object.keys(a ?? {}), ...Object.keys(b ?? {})]);
  const changed: string[] = [];
  for (const k of keys) {
    if (JSON.stringify(a?.[k]) !== JSON.stringify(b?.[k])) changed.push(k);
  }
  return changed.sort();
}

/**
 * Compare two architectures structurally, keyed by component NAME (the stable,
 * human-meaningful identity — same convention as codeMerge's identity match).
 * Ignores positions and other cosmetic fields so a drag doesn't read as a change.
 */
export function diffArchitectures(prev: ModelArchitecture, next: ModelArchitecture): ModelDiff {
  // Components are keyed by NAME, but names are NOT guaranteed unique (manual
  // addComponent never uniquifies). A plain name->component Map would let a
  // second "Linear" overwrite the first, silently hiding an add/remove. So we
  // disambiguate duplicates with an occurrence index (in array order) using a
  // NUL separator that can't appear in a real name, and strip it back off for
  // display. Pairing across prev/next is order-based for duplicates, which is
  // exact for the common append-only edit and at worst over-reports a reorder.
  const SEP = '\u0000'; // NUL: never appears in a real layer name
  const displayName = (key: string) => key.split(SEP)[0];
  const byName = (m: ModelArchitecture) => {
    const map = new Map<string, MLComponent>();
    const seen = new Map<string, number>();
    for (const c of m.components) {
      const n = seen.get(c.name) ?? 0;
      seen.set(c.name, n + 1);
      map.set(n === 0 ? c.name : `${c.name}${SEP}${n}`, c);
    }
    return map;
  };
  const prevMap = byName(prev);
  const nextMap = byName(next);

  const layersAdded: string[] = [];
  const layersRemoved: string[] = [];
  const layersChanged: ModelDiff['layersChanged'] = [];

  for (const [key, nc] of nextMap) {
    const pc = prevMap.get(key);
    if (!pc) {
      layersAdded.push(displayName(key));
      continue;
    }
    const typeChanged = pc.type !== nc.type ? { from: pc.type, to: nc.type } : undefined;
    const paramsChanged = paramDiffKeys(pc.params, nc.params);
    if (typeChanged || paramsChanged.length > 0) {
      layersChanged.push({
        name: displayName(key),
        ...(typeChanged ? { typeChanged } : {}),
        ...(paramsChanged.length > 0 ? { paramsChanged } : {}),
      });
    }
  }
  for (const key of prevMap.keys()) {
    if (!nextMap.has(key)) layersRemoved.push(displayName(key));
  }

  // Connections keyed by "fromName -> toName" so they survive id reassignment.
  const edgeKeys = (m: ModelArchitecture): Set<string> => {
    const idToName = new Map(m.components.map((c) => [c.id, c.name]));
    const set = new Set<string>();
    for (const e of m.connections) {
      const f = idToName.get(e.from) ?? e.from;
      const t = idToName.get(e.to) ?? e.to;
      set.add(`${f} -> ${t}`);
    }
    return set;
  };
  const prevEdges = edgeKeys(prev);
  const nextEdges = edgeKeys(next);
  const connectionsAdded = [...nextEdges].filter((e) => !prevEdges.has(e)).sort();
  const connectionsRemoved = [...prevEdges].filter((e) => !nextEdges.has(e)).sort();

  const identical =
    layersAdded.length === 0 &&
    layersRemoved.length === 0 &&
    layersChanged.length === 0 &&
    connectionsAdded.length === 0 &&
    connectionsRemoved.length === 0;

  return {
    layersAdded: layersAdded.sort(),
    layersRemoved: layersRemoved.sort(),
    layersChanged,
    connectionsAdded,
    connectionsRemoved,
    identical,
  };
}
