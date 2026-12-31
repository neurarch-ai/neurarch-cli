/**
 * shapeInference — propagates tensor shapes through a model graph and flags
 * structural bugs the agent's text reply can't catch.
 *
 * The single source of truth for per-layer transforms is
 * `componentRegistry[type].computeOutputShape`. This module adds:
 *
 *  1. Topological propagation across the whole DAG.
 *  2. Constraint checks that computeOutputShape doesn't enforce
 *     (head_dim divisibility, GQA head/kv ratio, merge-op parent equality,
 *      explicit linear inFeatures mismatch).
 *  3. A `previewShapeIssues(model, actions)` entry point that diffs the
 *     sandbox-after-actions issue set against baseline, so the guardrail
 *     gate only reports NEW issues the agent would introduce.
 */
import type { AgentAction } from './agentClient';
import type {
  ComponentConnection,
  ComponentType,
  MLComponent,
  ModelArchitecture,
  TensorShape,
} from '@/types';
import { componentRegistry } from '@/components/MLComponents/componentRegistry';
import { planDimScale, applyDimScalePlan } from './dimScaling';
import { normalizeComponentType, uniqueNameIn } from './executorResolve';

export type ShapeIssueKind =
  | 'no-input-shape'
  | 'head-dim-divisibility'
  | 'gqa-head-divisibility'
  | 'merge-shape-mismatch'
  | 'matmul-shape-mismatch'
  | 'cross-attention-kv-mismatch'
  | 'linear-in-mismatch'
  | 'norm-width-mismatch'
  | 'attention-in-mismatch'
  | 'invalid-output-shape'
  | 'compute-error'
  | 'unknown-layer-type'
  | 'graph-cycle';

export interface ShapeIssue {
  componentId: string;
  componentName: string;
  componentType: ComponentType;
  kind: ShapeIssueKind;
  message: string;
  expected?: number[] | number;
  actual?: number[] | number;
}

export interface PropagationResult {
  shapes: Map<string, { in: TensorShape | null; out: TensorShape | null }>;
  issues: ShapeIssue[];
}

// ─── Layer-class tables ──────────────────────────────────────────────────────

const ELEMENTWISE_MERGE = new Set<ComponentType>(['add', 'multiply', 'mean']);
const CONCAT_MERGE = new Set<ComponentType>(['concatenate']);
// Multi-input, non-merge layers: they combine two distinct parents (a @ b) with
// a shape contract that neither elementwise nor concat rules capture.
const MATMUL_LAYERS = new Set<ComponentType>(['matmul']);
// Layers that fuse two streams which must share a feature (last-dim) width, e.g.
// cross-attention's query and key/value must have the same embedding dim.
const EMBED_MATCH_LAYERS = new Set<ComponentType>(['crossAttention']);

const HEAD_DIM_LAYERS = new Set<ComponentType>([
  'multiHeadAttention',
  'selfAttention',
  'crossAttention',
  'attention',
  'causalAttention',
  'localAttention',
  'linearAttention',
  'groupedQueryAttention',
  // Further attention variants that carry the same embedDim(/dModel) % numHeads
  // contract (verified they expose both params in the registry).
  'crossModalAttention',
  'coAttention',
  'windowAttention',
  'differentialAttention',
  'nativeSparseAttention',
  'deformableAttention',
  'dividedSpaceTimeAttention',
  'gatedLinearAttention',
  // Block-level types carry the same embedDim/numHeads contract as their
  // inner attention; a non-divisible pair crashes identically at runtime.
  'transformerBlock',
  'conformerBlock',
  'ditBlock',
  'mla',
]);

// ─── Pure helpers ────────────────────────────────────────────────────────────

function isFiniteDim(n: unknown): boolean {
  return typeof n === 'number' && Number.isFinite(n);
}

function shapeIsInvalid(s: TensorShape | null): boolean {
  if (!s || s.length === 0) return false;
  return s.some(d => !isFiniteDim(d) || d <= 0);
}

function shapesEqual(a: TensorShape, b: TensorShape): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function topoSort(model: ModelArchitecture): string[] {
  const indeg = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const c of model.components) {
    indeg.set(c.id, 0);
    adj.set(c.id, []);
  }
  for (const conn of model.connections) {
    if (!indeg.has(conn.from) || !indeg.has(conn.to)) continue;
    adj.get(conn.from)!.push(conn.to);
    indeg.set(conn.to, (indeg.get(conn.to) ?? 0) + 1);
  }
  const queue: string[] = [];
  for (const [id, d] of indeg) if (d === 0) queue.push(id);
  const order: string[] = [];
  while (queue.length) {
    const id = queue.shift()!;
    order.push(id);
    for (const nb of adj.get(id) ?? []) {
      const d = (indeg.get(nb) ?? 0) - 1;
      indeg.set(nb, d);
      if (d === 0) queue.push(nb);
    }
  }
  return order;
}

// ─── Constraint checks ───────────────────────────────────────────────────────

function checkAttentionDivisibility(c: MLComponent): ShapeIssue | null {
  const p = c.params ?? {};
  const embed = (p.embedDim ?? p.hiddenDim ?? p.dModel) as number | undefined;
  const heads = p.numHeads as number | undefined;
  if (typeof embed !== 'number' || typeof heads !== 'number') return null;
  if (heads <= 0) return null;
  if (embed % heads !== 0) {
    return {
      componentId: c.id,
      componentName: c.name,
      componentType: c.type,
      kind: 'head-dim-divisibility',
      message: `${c.type} '${c.name}': embed dim (${embed}) must be divisible by numHeads (${heads}); head_dim would be ${(embed / heads).toFixed(2)}`,
      expected: 0,
      actual: embed % heads,
    };
  }
  if (c.type === 'groupedQueryAttention') {
    const kvHeads = p.numKVHeads as number | undefined;
    if (typeof kvHeads === 'number' && kvHeads > 0 && heads % kvHeads !== 0) {
      return {
        componentId: c.id,
        componentName: c.name,
        componentType: c.type,
        kind: 'gqa-head-divisibility',
        message: `groupedQueryAttention '${c.name}': numHeads (${heads}) must be divisible by numKVHeads (${kvHeads})`,
        expected: 0,
        actual: heads % kvHeads,
      };
    }
  }
  return null;
}

/** Attention layers do not project their input: nn.MultiheadAttention (and
 *  every variant modeled here) requires the incoming last dim to equal
 *  embedDim. A disagreement is a guaranteed runtime crash, but stays
 *  warn-level (not a blocker) because exotic wrappers can legally re-project. */
function checkAttentionInDim(c: MLComponent, inShape: TensorShape): ShapeIssue | null {
  const p = c.params ?? {};
  const embed = (p.embedDim ?? p.hiddenDim ?? p.dModel) as number | undefined;
  if (typeof embed !== 'number' || inShape.length === 0) return null;
  const lastDim = inShape[inShape.length - 1];
  if (!isFiniteDim(lastDim) || lastDim === embed) return null;
  return {
    componentId: c.id,
    componentName: c.name,
    componentType: c.type,
    kind: 'attention-in-mismatch',
    message: `${c.type} '${c.name}': embedDim=${embed} but upstream last dim is ${lastDim}; attention expects them equal (project the input or fix embedDim)`,
    expected: embed,
    actual: lastDim,
  };
}

function checkLinearInFeatures(c: MLComponent, inShape: TensorShape | null): ShapeIssue | null {
  if (c.type !== 'linear') return null;
  const inFeatures = (c.params ?? {}).inFeatures as number | undefined;
  if (typeof inFeatures !== 'number' || !inShape || inShape.length === 0) return null;
  const lastDim = inShape[inShape.length - 1];
  if (lastDim !== inFeatures) {
    return {
      componentId: c.id,
      componentName: c.name,
      componentType: c.type,
      kind: 'linear-in-mismatch',
      message: `linear '${c.name}': inFeatures=${inFeatures} but upstream last dim is ${lastDim}`,
      expected: inFeatures,
      actual: lastDim,
    };
  }
  return null;
}

/**
 * A norm whose declared width is not the width it receives. PyTorch builds
 * `nn.LayerNorm(512)` / `nn.RMSNorm(512)` / `nn.BatchNorm2d(512)` from the
 * param and then fails on the first forward when the input is 768 wide, and
 * `pythonExporter` emits the param as written. Measured 2026-12-01 on the
 * Arch-Bench grounding set (seed 123): 8 of 8 norm-width corruptions failed a
 * real forward and meta-device execution, and this propagator passed all 8.
 *
 * LayerNorm / RMSNorm normalise the trailing dims, so that comparison is exact.
 * The channel axis of a batch/instance/group norm depends on whether the shape
 * carries a leading batch dim, which this codebase does not pin, so those only
 * fire when the declared count matches NO axis that could be the channel one
 * (first, second, or last): a miss there is a miss under every convention.
 * Non-numeric params (a variable name the .py parser could not resolve) are
 * skipped, because the check would be against a guess.
 */
const TRAILING_NORMS = new Set<ComponentType>(['layerNorm', 'rmsNorm']);
const CHANNEL_NORMS: Partial<Record<ComponentType, string>> = {
  batchNorm: 'numFeatures',
  instanceNorm: 'numFeatures',
  groupNorm: 'numChannels',
};

export function isNormWidthLayer(type: ComponentType): boolean {
  return TRAILING_NORMS.has(type) || type in CHANNEL_NORMS;
}

function checkNormWidth(c: MLComponent, inShape: TensorShape | null): ShapeIssue | null {
  if (!inShape || inShape.length === 0 || shapeIsInvalid(inShape)) return null;
  const p = c.params ?? {};
  const base = { componentId: c.id, componentName: c.name, componentType: c.type, kind: 'norm-width-mismatch' as const };
  if (TRAILING_NORMS.has(c.type)) {
    const raw = p.normalizedShape ?? (c.type === 'rmsNorm' ? p.dim : undefined);
    const declared = Array.isArray(raw) ? raw : [raw];
    if (declared.length === 0 || !declared.every(v => typeof v === 'number' && Number.isFinite(v))) return null;
    const trailing = inShape.slice(-declared.length);
    if (trailing.length === declared.length && trailing.every((d, i) => d === declared[i])) return null;
    // A channels-first LayerNorm (ConvNeXt's, over [C,H,W]) normalises the
    // channel axis, and the graph has no field that says so. A width equal to
    // that axis on an image-shaped input is that convention, not a defect.
    if (declared.length === 1 && inShape.length >= 3) {
      const channel = inShape.length === 4 ? inShape[1] : inShape[0];
      if (declared[0] === channel) return null;
    }
    const want = declared.length === 1 ? String(declared[0]) : `[${declared.join(',')}]`;
    const got = declared.length === 1 ? String(inShape[inShape.length - 1]) : `[${trailing.join(',')}]`;
    return {
      ...base,
      message: `${c.type} '${c.name}': normalizedShape=${want} but upstream ${declared.length === 1 ? 'last dim is' : 'trailing dims are'} ${got}; PyTorch fails on the first forward`,
      expected: declared.length === 1 ? (declared[0] as number) : (declared as number[]),
      actual: declared.length === 1 ? inShape[inShape.length - 1] : trailing,
    };
  }
  const key = CHANNEL_NORMS[c.type];
  if (!key) return null;
  const n = p[key];
  if (typeof n !== 'number' || !Number.isFinite(n)) return null;
  const candidates = new Set([inShape[0], inShape[1], inShape[inShape.length - 1]].filter(d => d !== undefined));
  if (candidates.has(n)) return null;
  const channel = inShape.length === 4 ? inShape[1] : inShape[0];
  return {
    ...base,
    message: `${c.type} '${c.name}': ${key}=${n} but the input [${inShape.join(',')}] has no axis of that size; PyTorch fails on the first forward`,
    expected: n,
    actual: channel,
  };
}

function checkMergeShapes(c: MLComponent, parentShapes: TensorShape[]): ShapeIssue | null {
  if (parentShapes.length < 2) return null;
  if (ELEMENTWISE_MERGE.has(c.type)) {
    const first = parentShapes[0];
    for (let i = 1; i < parentShapes.length; i++) {
      if (!shapesEqual(first, parentShapes[i])) {
        return {
          componentId: c.id,
          componentName: c.name,
          componentType: c.type,
          kind: 'merge-shape-mismatch',
          message: `${c.type} '${c.name}': elementwise inputs must match, got [${first.join(',')}] vs [${parentShapes[i].join(',')}]`,
          expected: first,
          actual: parentShapes[i],
        };
      }
    }
    return null;
  }
  if (CONCAT_MERGE.has(c.type)) {
    const p = c.params ?? {};
    const rank = parentShapes[0].length;
    const dimRaw = (p.dim as number | undefined) ?? -1;
    const dim = dimRaw < 0 ? rank + dimRaw : dimRaw;
    for (let i = 1; i < parentShapes.length; i++) {
      const a = parentShapes[0];
      const b = parentShapes[i];
      if (a.length !== b.length) {
        return {
          componentId: c.id,
          componentName: c.name,
          componentType: c.type,
          kind: 'merge-shape-mismatch',
          message: `concat '${c.name}': inputs must have same rank, got rank ${a.length} vs ${b.length}`,
        };
      }
      for (let k = 0; k < a.length; k++) {
        if (k === dim) continue;
        if (a[k] !== b[k]) {
          return {
            componentId: c.id,
            componentName: c.name,
            componentType: c.type,
            kind: 'merge-shape-mismatch',
            message: `concat '${c.name}' on dim ${dim}: non-concat dim ${k} differs, ${a[k]} vs ${b[k]}`,
            expected: a,
            actual: b,
          };
        }
      }
    }
    return null;
  }
  return null;
}

// Multi-input matmul: for `a @ b`, the inner dimensions must agree, i.e. the last
// axis of the first operand equals the second-to-last axis of the second. This is
// the multi-input contract a single-parent shape walk can't see (previously the
// second parent's shape was consumed by computeOutputShape but never validated).
function checkMatmulShapes(c: MLComponent, parentShapes: TensorShape[]): ShapeIssue | null {
  if (!MATMUL_LAYERS.has(c.type)) return null;
  if (parentShapes.length < 2) return null;
  const a = parentShapes[0];
  const b = parentShapes[1];
  if (a.length < 2 || b.length < 2) return null;
  const inner = a[a.length - 1];
  const other = b[b.length - 2];
  if (inner !== other) {
    return {
      componentId: c.id,
      componentName: c.name,
      componentType: c.type,
      kind: 'matmul-shape-mismatch',
      message: `matmul '${c.name}': inner dims must match: first operand's last dim ${inner} vs second operand's dim ${other} ([${a.join(',')}] @ [${b.join(',')}])`,
      expected: a,
      actual: b,
    };
  }
  return null;
}

/**
 * Two-stream fusion (cross-attention): the query and the key/value inputs must
 * share the same feature width (last dim), or the attention projection can't
 * line up. Order-independent, so it works regardless of which parent resolves
 * first. Only runs when both streams have a resolved shape.
 */
function checkEmbedMatchShapes(c: MLComponent, parentShapes: TensorShape[]): ShapeIssue | null {
  if (!EMBED_MATCH_LAYERS.has(c.type)) return null;
  if (parentShapes.length < 2) return null;
  const widths = parentShapes.map(s => s[s.length - 1]);
  const first = widths[0];
  const mismatch = widths.find(w => w !== first);
  if (mismatch !== undefined) {
    return {
      componentId: c.id,
      componentName: c.name,
      componentType: c.type,
      kind: 'cross-attention-kv-mismatch',
      message: `${c.type} '${c.name}': query and key/value streams must share feature width, got ${widths.join(' vs ')}`,
      expected: parentShapes[0],
      actual: parentShapes[1],
    };
  }
  return null;
}

// ─── Main propagation ────────────────────────────────────────────────────────

export function propagateShapes(model: ModelArchitecture): PropagationResult {
  const order = topoSort(model);
  const shapes = new Map<string, { in: TensorShape | null; out: TensorShape | null }>();
  const issues: ShapeIssue[] = [];
  const compById = new Map(model.components.map(c => [c.id, c]));

  // Kahn's sort never emits a node on a cycle or downstream of one, and the
  // loop below only visits what it emitted, so a cyclic graph used to come back
  // with no issue at all and read as "ready to train". Random single-edge edits
  // found it (arch-bench results/fuzz, 2026-12-02): an nn.Module cannot order
  // layers that feed each other. Report it once, on the first unordered layer.
  if (order.length < model.components.length) {
    const ordered = new Set(order);
    const stuck = model.components.filter(c => !ordered.has(c.id));
    const first = stuck[0];
    const names = stuck.slice(0, 6).map(c => `'${c.name}'`).join(', ');
    issues.push({
      componentId: first.id,
      componentName: first.name,
      componentType: first.type,
      kind: 'graph-cycle',
      message: `The connections form a cycle: ${stuck.length} layer(s) (${names}${stuck.length > 6 ? ', ...' : ''}) are on it or after it, so a forward pass has no order to run them in.`,
    });
  }

  const parents = new Map<string, string[]>();
  for (const c of model.components) parents.set(c.id, []);
  for (const conn of model.connections) parents.get(conn.to)?.push(conn.from);

  for (const id of order) {
    const c = compById.get(id);
    if (!c) continue;
    const parentIds = parents.get(id) ?? [];
    const parentOuts = parentIds
      .map(p => shapes.get(p)?.out ?? null)
      .filter((s): s is TensorShape => s !== null);

    if (HEAD_DIM_LAYERS.has(c.type)) {
      const att = checkAttentionDivisibility(c);
      if (att) issues.push(att);
    }

    const merge = checkMergeShapes(c, parentOuts);
    if (merge) issues.push(merge);

    const mm = checkMatmulShapes(c, parentOuts);
    if (mm) issues.push(mm);

    const emb = checkEmbedMatchShapes(c, parentOuts);
    if (emb) issues.push(emb);

    let inShape: TensorShape | null = null;
    if (c.type === 'input') {
      const s = (c.params ?? {}).shape;
      if (Array.isArray(s) && s.length > 0 && s.every(isFiniteDim)) {
        inShape = s as TensorShape;
      } else {
        issues.push({
          componentId: c.id,
          componentName: c.name,
          componentType: c.type,
          kind: 'no-input-shape',
          message: `input '${c.name}': params.shape is not set; downstream shapes cannot be inferred`,
        });
      }
    } else if (parentOuts.length >= 1) {
      inShape = parentOuts[0];
    }

    if (c.type === 'linear' && inShape) {
      const lin = checkLinearInFeatures(c, inShape);
      if (lin) issues.push(lin);
    }

    if (isNormWidthLayer(c.type) && inShape) {
      const nw = checkNormWidth(c, inShape);
      if (nw) issues.push(nw);
    }

    if (HEAD_DIM_LAYERS.has(c.type) && inShape) {
      const dim = checkAttentionInDim(c, inShape);
      if (dim) issues.push(dim);
    }

    let outShape: TensorShape | null = null;
    if (inShape) {
      try {
        const def = componentRegistry[c.type];
        if (def) {
          outShape = def.computeOutputShape(
            inShape,
            c.params ?? {},
            parentOuts.length > 1 ? parentOuts : undefined,
          );
        } else {
          // A type the registry does not know is worse than a bad shape: the
          // propagation stops here, which used to make everything DOWNSTREAM
          // unverifiable-and-therefore-fine, while the trainer codegen drops
          // the layer entirely. A grounded run trained such a design to
          // below-random accuracy with a clean static bill of health.
          //
          // The comment here used to end "both apply paths normalize case and
          // underscore variants before this point, so reaching here means the
          // type is genuinely unknown". That is true of the canvas store and
          // the headless applier and false of the third caller: a graph POSTed
          // straight to /api/v1/check goes through neither, and an agent
          // writing `maxPool2d` (which is what PyTorch's class is called) got
          // "not a known layer type" and no way forward. That caller is the
          // machine surface, which is the one this product is actually for.
          //
          // The block stays: the type as submitted really would be dropped by
          // codegen, and saying otherwise would hand back a clean bill for a
          // graph that trains to noise. What changes is that a resolvable
          // alias is named, so the fix is one word instead of a search.
          const alias = normalizeComponentType(c.type);
          const resolvable = alias !== c.type && alias in componentRegistry;
          issues.push({
            componentId: c.id,
            componentName: c.name,
            componentType: c.type,
            kind: 'unknown-layer-type',
            message: resolvable
              ? `'${c.name}': "${c.type}" is not a known layer type. Did you mean "${alias}"? `
                + 'As submitted, nothing downstream of it can be verified and the trainer would drop it.'
              : `'${c.name}': "${c.type}" is not a known layer type; nothing downstream of it can be verified and the trainer would drop it`,
          });
        }
      } catch (err) {
        issues.push({
          componentId: c.id,
          componentName: c.name,
          componentType: c.type,
          kind: 'compute-error',
          message: `${c.type} '${c.name}': computeOutputShape threw ${err instanceof Error ? err.message : String(err)}`,
        });
      }
    } else if (c.type === 'input') {
      // Input with explicit shape param already handled above; otherwise leave null.
      const s = (c.params ?? {}).shape;
      if (Array.isArray(s) && s.length > 0 && s.every(isFiniteDim)) {
        outShape = s as TensorShape;
      }
    }

    // Only flag invalid-output-shape when the INPUT was valid but the layer
    // produced garbage. If inShape was already broken, the upstream layer
    // already got blamed — don't propagate the same finding downstream.
    if (
      outShape &&
      shapeIsInvalid(outShape) &&
      inShape &&
      !shapeIsInvalid(inShape)
    ) {
      issues.push({
        componentId: c.id,
        componentName: c.name,
        componentType: c.type,
        kind: 'invalid-output-shape',
        message: `${c.type} '${c.name}': computed output shape [${outShape.join(',')}] contains a non-positive or non-finite dim`,
        actual: outShape,
      });
    }

    shapes.set(id, { in: inShape, out: outShape });
  }

  return { shapes, issues };
}

/**
 * Run shape propagation and write the inferred input/output shapes onto each
 * component. Importers (HF / paper / code) only set the Input node's shape and
 * rely on this to fill the rest; without it every body node renders "? → ?" on
 * the canvas. Nodes whose shape can't be inferred (a broken chain, or a layer
 * whose computeOutputShape bails) keep their existing value — honest "?" beats
 * a fabricated shape.
 */
export function annotateModelShapes<T extends ModelArchitecture>(model: T): T {
  const { shapes } = propagateShapes(model);
  return {
    ...model,
    components: model.components.map(c => {
      const s = shapes.get(c.id);
      if (!s) return c;
      return {
        ...c,
        ...(s.in  ? { inputShape:  s.in  as number[] } : {}),
        ...(s.out ? { outputShape: s.out as number[] } : {}),
      };
    }),
  };
}

// ─── Sandbox apply ───────────────────────────────────────────────────────────

function cloneModel(model: ModelArchitecture): ModelArchitecture {
  return {
    ...model,
    components: model.components.map(c => ({
      ...c,
      params: { ...c.params },
      inputs: [...(c.inputs ?? [])],
      outputs: [...(c.outputs ?? [])],
    })),
    connections: model.connections.map(cn => ({ ...cn })),
  };
}

function newConn(id: string, from: string, to: string): ComponentConnection {
  return { id, from, to, fromPort: 'right', toPort: 'left' };
}

/**
 * Clone `model` and apply `actions` to the clone, returning the new graph
 * without ever touching the live store. Mirrors the EXECUTOR's semantics
 * (modelStore.applyAgentActions): case-insensitive last-wins name lookup,
 * uniqueName collision renaming, fuzzy componentType normalization, registry
 * default-param merge, single-edge splice on `afterName`, and
 * predecessor→successor healing on deletes, so the simulated topology is the
 * one the apply will actually produce. Keep in lock-step with the executor.
 */
export function applyActionsToSandbox(model: ModelArchitecture, actions: AgentAction[]): ModelArchitecture {
  const m = cloneModel(model);

  const buildNameMap = () => {
    const map = new Map<string, MLComponent>();
    for (const c of m.components) map.set(c.name.toLowerCase(), c);
    return map;
  };
  let nameMap = buildNameMap();
  const byName = (name: string) => nameMap.get(name.toLowerCase());
  const uniqueName = (base: string) => uniqueNameIn(base, new Set(nameMap.keys()));

  // Executor-parity delete: remove the victims and reconnect each victim's
  // (non-victim) predecessors to its (non-victim) successors, sequentially
  // per victim like the store reducer does.
  const deleteWithHealing = (victims: MLComponent[]) => {
    const victimIds = new Set(victims.map(v => v.id));
    for (const comp of victims) {
      const predIds = m.connections.filter(cn => cn.to === comp.id && !victimIds.has(cn.from)).map(cn => cn.from);
      const succIds = m.connections.filter(cn => cn.from === comp.id && !victimIds.has(cn.to)).map(cn => cn.to);
      m.connections = m.connections.filter(cn => cn.from !== comp.id && cn.to !== comp.id);
      for (const predId of predIds) {
        for (const succId of succIds) {
          const exists = m.connections.some(cn => cn.from === predId && cn.to === succId);
          if (!exists) m.connections.push(newConn(`__sb_heal_${predId}_${succId}`, predId, succId));
        }
      }
    }
    m.components = m.components.filter(c => !victimIds.has(c.id));
    nameMap = buildNameMap();
  };

  for (const a of actions) {
    switch (a.type) {
      case 'add_component': {
        const resolvedType = normalizeComponentType(a.componentType) as ComponentType;
        const def = componentRegistry[resolvedType];
        if (!def) break; // executor errors on unknown types, nothing lands
        const id = `__sb_${a.name}_${m.components.length}`;
        m.components.push({
          id,
          type: resolvedType,
          name: uniqueName(a.name ?? def.name),
          position: { x: 0, y: 0 },
          params: { ...def.defaultParams, ...((a.params ?? {}) as Record<string, any>) },
          inputs: [],
          outputs: [],
        });
        if (a.afterName) {
          const anchor = byName(a.afterName);
          if (anchor) {
            // Executor splices into the anchor's FIRST outgoing edge only:
            // anchor → new → old successor. Other fan-out edges stay put.
            const outConn = m.connections.find(cn => cn.from === anchor.id);
            if (outConn) {
              m.connections = m.connections.filter(cn => cn.id !== outConn.id);
              m.connections.push(newConn(`__sb_${id}_out`, id, outConn.to));
            }
            m.connections.push(newConn(`__sb_${id}_in`, anchor.id, id));
          }
        }
        nameMap = buildNameMap();
        break;
      }
      case 'add_connection': {
        const from = byName(a.fromName);
        const to = byName(a.toName);
        if (from && to) {
          m.connections.push(newConn(`__sb_c_${from.id}_${to.id}`, from.id, to.id));
        }
        break;
      }
      case 'delete_connection': {
        const from = byName(a.fromName);
        const to = byName(a.toName);
        if (from && to) {
          m.connections = m.connections.filter(cn => !(cn.from === from.id && cn.to === to.id));
        }
        break;
      }
      case 'delete_component': {
        const c = byName(a.name);
        if (c) deleteWithHealing([c]);
        break;
      }
      case 'delete_components_matching': {
        try {
          const re = new RegExp(a.namePattern);
          const victims = m.components.filter(c => re.test(c.name));
          if (victims.length > 0) deleteWithHealing(victims);
        } catch {
          // Invalid regex from the agent — ignore in sandbox.
        }
        break;
      }
      case 'update_params': {
        const c = byName(a.name);
        if (c) c.params = { ...c.params, ...(a.params as Record<string, any>) };
        break;
      }
      case 'scale_params': {
        let re: RegExp | null = null;
        if (a.namePattern) {
          try { re = new RegExp(a.namePattern); } catch { break; } // executor errors → nothing lands
        }
        // Executor clamps at minValue ?? 1; a sandbox that lets a dim
        // collapse to 0 would forecast breaks the apply can't produce.
        const minVal = typeof a.minValue === 'number' ? a.minValue : 1;
        for (const c of m.components) {
          if (re && !re.test(c.name)) continue;
          const cur = (c.params ?? {})[a.paramKey];
          if (typeof cur === 'number' && Number.isFinite(cur)) {
            (c.params as Record<string, any>)[a.paramKey] = Math.max(minVal, Math.round(cur * a.factor));
          }
        }
        break;
      }
      case 'scale_dimensions': {
        // Shared planner with the store reducer — the guardrail must preview
        // the exact coherent result the apply will produce.
        const plan = planDimScale(m, { factor: a.factor, namePattern: a.namePattern });
        applyDimScalePlan(m.components, plan);
        break;
      }
      case 'replace_model': {
        const specs = Array.isArray(a.components) ? a.components : [];
        const components: MLComponent[] = [];
        for (let i = 0; i < specs.length; i++) {
          const spec = specs[i];
          if (!spec || typeof spec !== 'object' || !spec.componentType || !spec.name) continue;
          const resolvedType = normalizeComponentType(spec.componentType) as ComponentType;
          const def = componentRegistry[resolvedType];
          if (!def) continue; // executor skips unknown specs
          components.push({
            id: `__sb_rm_${i}`,
            type: resolvedType,
            name: spec.name,
            position: { x: 0, y: 0 },
            params: { ...def.defaultParams, ...((spec.params ?? {}) as Record<string, any>) },
            inputs: [],
            outputs: [],
          });
        }
        m.components = components;
        const rawConns = Array.isArray(a.connections) ? a.connections : [];
        m.connections = rawConns
          .map((cn, i) => {
            if (!cn) return null;
            // Executor supports both {from,to} and {fromName,toName}.
            const f = cn.from ?? (cn as any).fromName;
            const t = cn.to ?? (cn as any).toName;
            const from = m.components.find(c => c.name === f);
            const to = m.components.find(c => c.name === t);
            return from && to ? newConn(`__sb_rm_c_${i}`, from.id, to.id) : null;
          })
          .filter((x): x is ComponentConnection => x !== null);
        nameMap = buildNameMap();
        break;
      }
      case 'clear_canvas': {
        m.components = [];
        m.connections = [];
        nameMap = buildNameMap();
        break;
      }
      default:
        // Other actions (rename, set_notes, canvas-level, safe actions)
        // don't affect shape propagation.
        break;
    }
  }

  return m;
}

/**
 * Returns shape issues introduced by `actions`, NOT pre-existing ones in
 * `model`. Keyed by `${kind}:${componentName}` so renaming/replays don't
 * double-count and the user only sees what their next action will break.
 */
export function previewShapeIssues(
  model: ModelArchitecture,
  actions: AgentAction[],
): ShapeIssue[] {
  const baseline = propagateShapes(model).issues;
  const sandbox = applyActionsToSandbox(model, actions);
  const after = propagateShapes(sandbox).issues;

  const baselineKeys = new Set(baseline.map(b => `${b.kind}:${b.componentName}`));
  return after.filter(a => !baselineKeys.has(`${a.kind}:${a.componentName}`));
}

const shapeIssueKey = (i: ShapeIssue) => `${i.kind}:${i.componentName}`;

export interface AppliedShapeVerification {
  /** New shape issues the sandbox forecast the actions would introduce. */
  predicted: ShapeIssue[];
  /** New shape issues actually present after the real apply, vs `modelBefore`. */
  actual: ShapeIssue[];
  /** Present after apply but NOT predicted: the preview under-warned. */
  unexpected: ShapeIssue[];
  /** Predicted but absent after apply: the preview over-warned. */
  averted: ShapeIssue[];
  /** True when the real result did not match the sandbox forecast. */
  diverged: boolean;
}

/**
 * Act/Verify gate: a guardrail preview runs on a *sandbox* copy of the graph,
 * but the real apply mutates the store through a different code path. A write
 * succeeding does not prove the graph matches what the preview forecast. This
 * re-reads the real post-apply graph and diffs the shape issues it actually has
 * against the ones the sandbox predicted, so a preview that said "clean" while
 * the applied model is broken (or vice-versa) surfaces instead of passing
 * silently. Pure, deterministic, sub-millisecond; no LLM call.
 *
 * `unexpected` is the dangerous set (preview under-warned); `averted` is benign
 * (preview over-warned, real apply was cleaner than forecast).
 */
export function verifyAppliedShapes(
  modelBefore: ModelArchitecture,
  actions: AgentAction[],
  modelAfter: ModelArchitecture,
): AppliedShapeVerification {
  const predicted = previewShapeIssues(modelBefore, actions);

  const baselineKeys = new Set(propagateShapes(modelBefore).issues.map(shapeIssueKey));
  const actual = propagateShapes(modelAfter).issues.filter(a => !baselineKeys.has(shapeIssueKey(a)));

  const predictedKeys = new Set(predicted.map(shapeIssueKey));
  const actualKeys = new Set(actual.map(shapeIssueKey));

  const unexpected = actual.filter(a => !predictedKeys.has(shapeIssueKey(a)));
  const averted = predicted.filter(p => !actualKeys.has(shapeIssueKey(p)));

  return {
    predicted,
    actual,
    unexpected,
    averted,
    diverged: unexpected.length > 0 || averted.length > 0,
  };
}

/**
 * Shape kinds that are only as good as the edge that carried the shape in.
 *
 * A propagated shape is a claim about what flows into a layer. Downstream of an
 * edge the importer inferred (`ComponentConnection.inferred`, set only by the
 * .py reader when nothing in forward() connected two statements), that claim is
 * about a chain nobody wrote, so the mismatch it reports is a mismatch between
 * two layers that never met. The real-repo study's 8 `invalid-output-shape`
 * warnings were all this.
 *
 * The rest of the shape kinds stay on everywhere, because they are local facts
 * about one layer's own parameters: `embedDim % numHeads` is wrong whatever
 * feeds it, and a type the registry does not know is unverifiable regardless.
 */
export const FLOW_DEPENDENT_SHAPE_KINDS = new Set<string>([
  'invalid-output-shape',
  'merge-shape-mismatch',
  'attention-in-mismatch',
  'compute-error',
  'linear-in-mismatch',
  'norm-width-mismatch',
]);

/** Component names at or downstream of an inferred edge. Empty for a drawn graph. */
export function downstreamOfInferredEdges(model: ModelArchitecture): Set<string> {
  const roots = model.connections.filter(c => c.inferred).map(c => c.to);
  if (roots.length === 0) return new Set();
  const next = new Map<string, string[]>();
  for (const c of model.connections) next.set(c.from, [...(next.get(c.from) ?? []), c.to]);
  const seen = new Set<string>(roots);
  const queue = [...roots];
  while (queue.length) {
    for (const to of next.get(queue.shift()!) ?? []) {
      if (!seen.has(to)) { seen.add(to); queue.push(to); }
    }
  }
  const names = new Set<string>();
  for (const c of model.components) if (seen.has(c.id) && c.name) names.add(c.name);
  return names;
}


