/**
 * Group a safetensors header into blocks, so the file can be compared with
 * the claim block by block instead of as one flat list of names.
 *
 * `model.layers.3.self_attn.q_proj.weight` is block 3 under scope
 * `model.layers`, group `self_attn.q_proj`. Everything that carries no block
 * index (embeddings, final norm, heads, adapters) is the appendix. The block
 * count is what `config.json`'s `num_hidden_layers` claims to be, read from
 * the file instead; the per-block group sets are what a family reference
 * schema is built from and diffed against.
 *
 * `DEFAULT_BLOCK_PREFIXES` is the app's copy of `kind2.blockPrefixes` in
 * `scripts/model-scan/PROTOCOL.md`; `sampleRules.test.ts` fails if they drift.
 */
import type { TensorHeader, TensorMeta } from './safetensorsHub';
import { numel } from './safetensorsHub';

export const DEFAULT_BLOCK_PREFIXES: readonly string[] = [
  'layers', 'layer', 'h', 'blocks', 'block',
  'encoder.layer', 'decoder.layers', 'encoder.layers', 'decoder.block', 'encoder.block',
];

/** Trailing parameter names stripped to get from a tensor to its module. */
const PARAM_SUFFIX = /\.(weight|bias|scale|g_idx|qweight|qzeros|scales|inv_freq|running_mean|running_var|num_batches_tracked)$/;

export interface TensorGroup {
  /** Module path inside the block (or the whole path, for the appendix). */
  group: string;
  tensors: string[];
  shapes: number[][];
  paramCount: number;
}

export interface BlockScope {
  /** e.g. `model.layers`, `transformer.h`, `encoder.layer` (any leading path plus the prefix). */
  scope: string;
  /** block index -> group name -> group */
  blocks: Map<number, Map<string, TensorGroup>>;
}

export interface TensorInventory {
  scopes: BlockScope[];
  appendix: Map<string, TensorGroup>;
  tensorCount: number;
  paramCount: number;
}

export interface SplitName {
  scope: string | null;
  block: number | null;
  group: string;
}

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** Where a tensor sits: which scope and block, and its module path inside. */
export function splitTensorName(name: string, prefixes: readonly string[] = DEFAULT_BLOCK_PREFIXES): SplitName {
  const module = name.replace(PARAM_SUFFIX, '');
  let best: { at: number; scope: string; block: number; rest: string } | null = null;
  for (const p of prefixes) {
    const re = new RegExp(`(?:^|\\.)(${escapeRe(p)})\\.(\\d+)(?:\\.(.+))?$`);
    const m = module.match(re);
    if (!m || m.index == null) continue;
    const at = m.index + (module[m.index] === '.' ? 1 : 0);
    // Longest prefix wins at the same position (`encoder.layer` over `layer`); earliest otherwise.
    if (!best || at < best.at || (at === best.at && p.length > best.scope.length - at)) {
      best = { at, scope: module.slice(0, at) + m[1], block: Number(m[2]), rest: m[3] ?? '' };
    }
  }
  if (!best) return { scope: null, block: null, group: module };
  return { scope: best.scope, block: best.block, group: normaliseInnerIndices(best.rest) || '(block)' };
}

/**
 * Inner numeric path segments become `#`: `blocks.2.attention.self.key` and
 * `blocks.3.attention.self.key` are one group, and so are `mlp.experts.0.w1`
 * and `mlp.experts.7.w1`. Swin stages, CLAP towers and every MoE would
 * otherwise read as one new group per inner index, which is not a finding but
 * a naming convention.
 */
export function normaliseInnerIndices(rest: string): string {
  return rest.replace(/(^|\.)\d+(?=\.|$)/g, '$1#');
}

/** The rank a group's weight has: the largest over its tensors, so a bias never out-votes its weight. */
export function groupRank(g: Pick<TensorGroup, 'shapes'>): number {
  return g.shapes.reduce((r, s) => Math.max(r, s.length), 0);
}

function addTo(map: Map<string, TensorGroup>, group: string, name: string, meta: TensorMeta) {
  const g = map.get(group) ?? { group, tensors: [], shapes: [], paramCount: 0 };
  g.tensors.push(name);
  g.shapes.push(meta.shape);
  g.paramCount += numel(meta.shape);
  map.set(group, g);
}

export function buildTensorInventory(tensors: TensorHeader, prefixes: readonly string[] = DEFAULT_BLOCK_PREFIXES): TensorInventory {
  const scopes = new Map<string, BlockScope>();
  const appendix = new Map<string, TensorGroup>();
  let tensorCount = 0;
  let paramCount = 0;
  for (const name of Object.keys(tensors).sort()) {
    const meta = tensors[name];
    tensorCount++;
    paramCount += numel(meta.shape);
    const s = splitTensorName(name, prefixes);
    if (s.scope == null || s.block == null) { addTo(appendix, s.group, name, meta); continue; }
    const sc = scopes.get(s.scope) ?? { scope: s.scope, blocks: new Map() };
    const blk = sc.blocks.get(s.block) ?? new Map<string, TensorGroup>();
    addTo(blk, s.group, name, meta);
    sc.blocks.set(s.block, blk);
    scopes.set(s.scope, sc);
  }
  return { scopes: [...scopes.values()], appendix, tensorCount, paramCount };
}

export interface InventoryFacts {
  /** Distinct blocks across all scopes; null when the names carry no block index. */
  blockCount: number | null;
  scopes: string[];
  tensorCount: number;
  paramCount: number;
  /** Groups present in some blocks of a scope and absent in others: the kind-2 "partial layer" signal, raw. */
  inconsistentGroups: { scope: string; group: string; presentIn: number; of: number }[];
}

export function inventoryFacts(inv: TensorInventory): InventoryFacts {
  const inconsistent: InventoryFacts['inconsistentGroups'] = [];
  let blockCount = 0;
  for (const sc of inv.scopes) {
    const of = sc.blocks.size;
    blockCount += of;
    const presence = new Map<string, number>();
    for (const blk of sc.blocks.values()) for (const g of blk.keys()) presence.set(g, (presence.get(g) ?? 0) + 1);
    for (const [group, presentIn] of presence) if (presentIn !== of) inconsistent.push({ scope: sc.scope, group, presentIn, of });
  }
  inconsistent.sort((a, b) => a.scope.localeCompare(b.scope) || a.group.localeCompare(b.group));
  return {
    blockCount: inv.scopes.length ? blockCount : null,
    scopes: inv.scopes.map((s) => s.scope),
    tensorCount: inv.tensorCount,
    paramCount: inv.paramCount,
    inconsistentGroups: inconsistent,
  };
}

/** The set of group names that appear in every block of a scope: the family's per-block schema, as this file states it. */
export function blockSchema(scope: BlockScope): string[] {
  const of = scope.blocks.size;
  if (!of) return [];
  const presence = new Map<string, number>();
  for (const blk of scope.blocks.values()) for (const g of blk.keys()) presence.set(g, (presence.get(g) ?? 0) + 1);
  return [...presence].filter(([, n]) => n === of).map(([g]) => g).sort();
}
