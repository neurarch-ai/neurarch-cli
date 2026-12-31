/**
 * Derived-formula dimension scaling.
 *
 * Borrowed from the Cryptol AES spec (examples/AES.cry), where a single knob
 * `type Nk = AES128` drives every derived quantity (`Nr = 6 + Nk`, key length,
 * key schedule) through fixed formulas, and the author notes "no other code
 * below needs to change" when switching variants.
 *
 * The neural-net analogue: resizing a transformer is *one* logical decision
 * ("make it 1.5x wider") but plain `scale_params` forces the agent to enumerate
 * each affected key (embedDim, ffDim, intermediateSize, embeddingDim, ...) AND
 * leaves numHeads untouched, which routinely breaks `embedDim % numHeads == 0`
 * and the GQA `numHeads % numKVHeads == 0` invariant. The result is a model the
 * shape gate then blocks.
 *
 * `planDimScale` instead treats width as the single knob and *derives* the rest:
 *   - head_dim is held constant  → numHeads tracks the new width, divisibility
 *     is preserved by construction (newWidth snapped to a multiple of head_dim).
 *   - the FFN multiple (ffDim / width) is held constant.
 *   - the GQA group size (numHeads / numKVHeads) is held constant, with numKVHeads
 *     snapped to a divisor of the new numHeads.
 *
 * It is a pure planner: it returns the param updates to apply, so the same
 * logic feeds both the store reducer (real apply) and the shape-inference
 * sandbox (guardrail preview) without drift.
 *
 * Scope: it scales the transformer *width* family only. It deliberately does
 * NOT touch `linear`/`conv` projection dims or classifier `outFeatures` — those
 * carry task semantics (num_classes, vocab projections) that must not be scaled
 * blindly. Use `scale_params` for those.
 */
import type { ModelArchitecture, MLComponent } from '@/types';

/** Param keys that hold the model width, in priority order (first present wins). */
const WIDTH_KEYS = ['embedDim', 'hiddenDim', 'dModel', 'embeddingDim'] as const;
/** Param keys whose value tracks width by a fixed ratio (the FFN inner dim). */
const FFN_KEYS = ['ffDim', 'ffnDim', 'intermediateSize'] as const;
const HEAD_KEY = 'numHeads';
const KV_KEY = 'numKVHeads';

export interface DimScaleUpdate {
  /** Component name (matches the store's name-keyed lookups). */
  name: string;
  /** Param patch to merge onto the component. */
  params: Record<string, number>;
}

export interface DimScalePlan {
  updates: DimScaleUpdate[];
  /** Human-readable summary lines (what changed and why), for previews/logs. */
  notes: string[];
}

export interface DimScaleOptions {
  /** Width multiplier. e.g. 1.5 = 50% wider, 0.5 = half width. Must be finite > 0. */
  factor: number;
  /** Optional JS regex (source string) matched against component name. */
  namePattern?: string;
}

function num(v: unknown): number | undefined {
  return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

/** First present width key on a component, with its value. */
function readWidth(params: Record<string, any>): { key: string; value: number } | null {
  for (const k of WIDTH_KEYS) {
    const v = num(params[k]);
    if (v !== undefined && v > 0) return { key: k, value: v };
  }
  return null;
}

/**
 * Largest divisor of `n` closest to `target` (ties → smaller divisor). Used to
 * keep numKVHeads a clean divisor of the new numHeads so GQA stays valid.
 */
function nearestDivisor(n: number, target: number): number {
  let best = 1;
  let bestDist = Infinity;
  for (let d = 1; d <= n; d++) {
    if (n % d !== 0) continue;
    const dist = Math.abs(d - target);
    if (dist < bestDist) {
      bestDist = dist;
      best = d;
    }
  }
  return best;
}

/**
 * Compute the coherent set of param updates for scaling the model width by
 * `factor`. Pure: never mutates the model. Components that carry no width key
 * (the bulk of conv/linear/norm layers) are left untouched.
 */
export function planDimScale(model: ModelArchitecture, opts: DimScaleOptions): DimScalePlan {
  const { factor } = opts;
  if (!Number.isFinite(factor) || factor <= 0) {
    return { updates: [], notes: [`scale_dimensions: ignored invalid factor ${factor}`] };
  }

  let re: RegExp | null = null;
  if (opts.namePattern) {
    try {
      re = new RegExp(opts.namePattern);
    } catch {
      return { updates: [], notes: [`scale_dimensions: invalid regex "${opts.namePattern}"`] };
    }
  }

  const updates: DimScaleUpdate[] = [];
  const notes: string[] = [];

  for (const c of model.components) {
    if (re && !re.test(c.name)) continue;
    const params = (c.params ?? {}) as Record<string, any>;
    const width = readWidth(params);
    if (!width) continue;

    const patch: Record<string, number> = {};
    const heads = num(params[HEAD_KEY]);
    let newWidth: number;
    let newHeads: number | undefined;

    // Hold head_dim constant when width divides cleanly into heads, so the
    // result is divisible by construction (this is the invariant Cryptol's
    // derived `Nr`/key-schedule formulas give you for free).
    if (heads !== undefined && heads > 0 && width.value % heads === 0) {
      const headDim = width.value / heads;
      newWidth = Math.max(headDim, Math.round((width.value * factor) / headDim) * headDim);
      newHeads = newWidth / headDim;
    } else {
      // No heads, or already non-divisible (a pre-existing issue we don't make
      // worse) — scale the raw width and leave heads alone.
      newWidth = Math.max(1, Math.round(width.value * factor));
      newHeads = heads;
    }

    if (newWidth !== width.value) patch[width.key] = newWidth;
    if (newHeads !== undefined && heads !== undefined && newHeads !== heads) {
      patch[HEAD_KEY] = newHeads;
    }

    // GQA: hold the group size (numHeads / numKVHeads) constant, snapping
    // numKVHeads to a divisor of the new numHeads.
    const kv = num(params[KV_KEY]);
    if (kv !== undefined && kv > 0 && newHeads !== undefined && newHeads > 0) {
      const target =
        heads !== undefined && heads > 0 && heads % kv === 0
          ? newHeads / (heads / kv) // preserve group size
          : (kv * newHeads) / (heads ?? newHeads); // fall back to proportional
      const newKV = nearestDivisor(newHeads, target);
      if (newKV !== kv) patch[KV_KEY] = newKV;
    }

    // FFN inner dims track width at a constant ratio.
    for (const fk of FFN_KEYS) {
      const ff = num(params[fk]);
      if (ff === undefined || ff <= 0) continue;
      const ratio = ff / width.value;
      const newFf = Math.max(1, Math.round(newWidth * ratio));
      if (newFf !== ff) patch[fk] = newFf;
    }

    if (Object.keys(patch).length > 0) {
      updates.push({ name: c.name, params: patch });
    }
  }

  if (updates.length === 0) {
    notes.push(`scale_dimensions: no width-bearing components matched (factor ${factor})`);
  } else {
    notes.push(
      `scale_dimensions: scaled ${updates.length} component(s) by ${factor}x ` +
        `(head_dim and FFN/GQA ratios preserved)`,
    );
  }
  return { updates, notes };
}

/**
 * Apply a plan's updates in place to a component array (used by the sandbox).
 * Returns the number of components touched.
 */
export function applyDimScalePlan(components: MLComponent[], plan: DimScalePlan): number {
  let touched = 0;
  for (const u of plan.updates) {
    const c = components.find(x => x.name === u.name);
    if (!c) continue;
    c.params = { ...c.params, ...u.params };
    touched++;
  }
  return touched;
}
