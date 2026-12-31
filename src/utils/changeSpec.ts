/**
 * changeSpec.ts: the second object in the record.
 *
 * The structural fingerprint (`lib/archFingerprint.ts`) is param-blind on
 * purpose: two entries under one fingerprint are one shape at two widths, and
 * that is what makes "what did this structure do last time" answerable. It
 * also means the fingerprint cannot carry what a fine-tuning organisation
 * actually changes: which adapter goes on which layers, at what rank, at what
 * precision, for which serving target, under which house constraints. Those
 * changes lived only in the exporters (TRL / torchtune / Unsloth, the
 * quantization preview, the serving planner), so they were generated and
 * never recorded, diffed, or gated.
 *
 * A change spec is **an approved intent**, not a second IR. It names the base
 * (by fingerprint), what is allowed to move, and the constraints the move must
 * satisfy. `changeSpecId` is its stable id, joined to plans and ledger rows
 * beside the fingerprint, never folded into it. Deliberately absent from v1:
 * LoRA or quantization graph nodes, serving graphs, multi-adapter composition,
 * training hyper-parameters (lr, epochs). Those stay in the exporters.
 *
 * The gate here does only what existing arithmetic can do: a base that does
 * not run, a training footprint that does not fit the named card, quantized
 * weights plus KV that do not fit the serving card, a quote over the budget.
 * It never says whether an adapter will train well.
 */
import type { ModelArchitecture } from '@/types';
import { kvBytesPerTokenForModel, recurrentStateBytesForModel } from './costEstimator';
import { computeQuantPreview, type Precision } from './quantizationPreview';
import { planServing } from './servingPlanner';
import { GPU_HARDWARE, gpuById, type GpuHardware } from './hardwareSpecs';
import { checkLoraTargets, type LoraMatch } from './editChecks';
import type { LoraTargets } from './modelPlan';

export type Peft = 'lora' | 'qlora' | 'dora';
export const PEFT_KINDS: readonly Peft[] = ['lora', 'qlora', 'dora'];
export const QUANT_PRECISIONS: readonly Precision[] = ['fp32', 'fp16', 'int8', 'int4'];

export interface ChangeSpec {
  /** Where the base came from, as the caller names it ("hf:Qwen/Qwen3-0.6B", a path). Free text, clipped. */
  base: string | null;
  /**
   * The adapter that is allowed to be trained. Null means full fine-tune or no
   * training. `targets` is PEFT's `target_modules` as a list ("all-linear" is
   * the preset); `pattern` is set instead when the caller sent PEFT's other
   * form, one string read as a regular expression over full module names.
   */
  adapter: { peft: Peft; rank: number; targets: string[]; pattern?: string } | null;
  /** Weight precision the artifact is allowed to be served or stored at. */
  quant: { precision: Precision } | null;
  /** The serving target the artifact must fit, when there is one. */
  serving: { gpu: string; promptTokens: number; genTokens: number; batchSize: number } | null;
  /** House constraints on this change. Same vocabulary as PlanPolicy where it overlaps. */
  constraints: {
    must_fit?: string;
    max_memory_gb?: number;
    max_cost_usd?: number;
    /** False means "this change may not be dispatched to a GPU at all". */
    allow_gpu?: boolean;
  };
}

export interface ChangeFinding {
  title: string;
  detail?: string;
  stage: 'change';
  /** Stable rule id, when the finding comes from a catalogued check (see editChecks.ts). */
  rule?: string;
}

export interface ChangeReport {
  /** Stable hash of (base fingerprint + spec), for joins. Never the structural fingerprint. */
  specId: string;
  baseFingerprint: string;
  spec: ChangeSpec;
  /** What the gate read the spec against. Every number here is arithmetic on the graph. */
  estimates: {
    /** Parameters that would receive gradients under the adapter (all of them without one). */
    trainableParams: number;
    /** Training peak under the adapter (or the full fine-tune), GB, before the 1.15x headroom. Null when nothing to size. */
    trainMemGb: number | null;
    /** Weight bytes at the quant precision (fp16 when no quant line). */
    weightBytes: number | null;
    /** Whether weights plus the batch's KV fit the serving card. Null without a serving line. */
    servingFits: boolean | null;
    /** The workload trainMemGb was sized at: the plan's batch and tokens per sample (null for a non-token model). */
    batchSize: number;
    seqLen: number | null;
  };
  gate: { ok: boolean; blockers: ChangeFinding[]; warnings: ChangeFinding[] };
  /**
   * The adapter's target_modules matched against the graph the way PEFT
   * matches them. Null without an adapter, without targets, or when the caller
   * passed no module inventory to match against.
   */
  adapterMatch: LoraMatch | null;
  /** Lines of the spec that could not be read. They are warnings, never silent. */
  problems: string[];
}

/** Tiny deterministic string hash (FNV-1a, 32-bit) -> 8-char hex. Same primitive the fingerprint uses. */
function fnv1a(str: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

const MAX_BASE_LEN = 200;
const MAX_TARGETS = 32;

/**
 * Read a spec object leniently, the way `readPolicy` reads a policy: unknown
 * keys are ignored, unreadable values are reported in `problems` and dropped.
 * Null when the input is not an object at all.
 */
export function readChangeSpec(input: unknown): { spec: ChangeSpec; problems: string[] } | null {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return null;
  const raw = input as Record<string, unknown>;
  const problems: string[] = [];
  const spec: ChangeSpec = { base: null, adapter: null, quant: null, serving: null, constraints: {} };

  if (raw.base != null) {
    if (typeof raw.base === 'string') spec.base = raw.base.slice(0, MAX_BASE_LEN);
    else problems.push('base: expected a string');
  }

  if (raw.adapter != null) {
    const a = raw.adapter as Record<string, unknown>;
    if (typeof a !== 'object' || Array.isArray(a)) problems.push('adapter: expected an object');
    else {
      const peft = typeof a.peft === 'string' ? a.peft.toLowerCase() : 'lora';
      const rankRaw = a.rank == null ? 16 : typeof a.rank === 'string' ? Number(a.rank) : a.rank;
      // PEFT takes target_modules as a list or as one string. The string is a
      // regular expression, except for the preset "all-linear".
      const pattern = typeof a.targets === 'string' && a.targets.length > 0 && a.targets.toLowerCase() !== 'all-linear'
        ? a.targets.slice(0, MAX_BASE_LEN) : undefined;
      const targets = Array.isArray(a.targets)
        ? a.targets.filter((t): t is string => typeof t === 'string' && t.length > 0).slice(0, MAX_TARGETS)
        : typeof a.targets === 'string' && a.targets.toLowerCase() === 'all-linear' ? ['all-linear'] : [];
      if (!(PEFT_KINDS as readonly string[]).includes(peft)) problems.push(`adapter.peft: expected one of ${PEFT_KINDS.join(', ')}, got ${JSON.stringify(a.peft)}`);
      else if (typeof rankRaw !== 'number' || !Number.isInteger(rankRaw) || rankRaw <= 0) problems.push(`adapter.rank: expected a positive integer, got ${JSON.stringify(a.rank)}`);
      else {
        if (a.targets != null && !Array.isArray(a.targets) && typeof a.targets !== 'string') problems.push('adapter.targets: expected a list of module names or one pattern');
        spec.adapter = { peft: peft as Peft, rank: rankRaw, targets, ...(pattern ? { pattern } : {}) };
      }
    }
  }

  if (raw.quant != null) {
    const q = raw.quant as Record<string, unknown>;
    const precision = typeof q === 'object' && q && !Array.isArray(q) ? q.precision : typeof q === 'string' ? q : undefined;
    const p = typeof precision === 'string' ? precision.toLowerCase() : precision;
    if (typeof p === 'string' && (QUANT_PRECISIONS as readonly string[]).includes(p)) spec.quant = { precision: p as Precision };
    else problems.push(`quant.precision: expected one of ${QUANT_PRECISIONS.join(', ')}, got ${JSON.stringify(precision)}`);
  }

  if (raw.serving != null) {
    const s = raw.serving as Record<string, unknown>;
    if (typeof s !== 'object' || Array.isArray(s)) problems.push('serving: expected an object');
    else if (typeof s.gpu !== 'string' || !s.gpu) problems.push('serving.gpu: expected a GPU id like a100-40g');
    else {
      const int = (k: string, dflt: number): number => {
        const v = s[k];
        if (v == null) return dflt;
        const n = typeof v === 'string' ? Number(v) : v;
        if (typeof n !== 'number' || !Number.isFinite(n) || n <= 0) { problems.push(`serving.${k}: expected a positive number, got ${JSON.stringify(v)}`); return dflt; }
        return Math.round(n);
      };
      spec.serving = { gpu: s.gpu, promptTokens: int('promptTokens', 1024), genTokens: int('genTokens', 256), batchSize: int('batchSize', 8) };
    }
  }

  if (raw.constraints != null) {
    const c = raw.constraints as Record<string, unknown>;
    if (typeof c !== 'object' || Array.isArray(c)) problems.push('constraints: expected an object');
    else {
      if (c.must_fit != null) {
        if (typeof c.must_fit === 'string') spec.constraints.must_fit = c.must_fit;
        else problems.push('constraints.must_fit: expected a GPU name like A100-40GB');
      }
      for (const k of ['max_memory_gb', 'max_cost_usd'] as const) {
        const v = c[k];
        if (v == null) continue;
        const n = typeof v === 'string' ? Number(v) : v;
        if (typeof n !== 'number' || !Number.isFinite(n) || n < 0) problems.push(`constraints.${k}: expected a number, got ${JSON.stringify(v)}`);
        else spec.constraints[k] = n;
      }
      if (c.allow_gpu != null) {
        if (typeof c.allow_gpu === 'boolean') spec.constraints.allow_gpu = c.allow_gpu;
        else problems.push('constraints.allow_gpu: expected true or false');
      }
    }
  }

  return { spec, problems };
}

/** Canonical JSON: keys sorted at every level, so two spellings of one intent share an id. */
function canonical(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(canonical).join(',')}]`;
  if (v && typeof v === 'object') {
    const o = v as Record<string, unknown>;
    return `{${Object.keys(o).sort().filter(k => o[k] !== undefined).map(k => `${JSON.stringify(k)}:${canonical(o[k])}`).join(',')}}`;
  }
  return JSON.stringify(v);
}

/** The spec's stable id. Includes the base fingerprint, so the same intent on two structures is two ids. */
export function changeSpecId(spec: ChangeSpec, baseFingerprint: string): string {
  return fnv1a(`${baseFingerprint}#${canonical(spec)}`);
}

/**
 * Resolve a GPU name the way a person writes one: a hardwareSpecs id
 * ("a100-40g"), a label prefix ("A100 (40GB)"), or the plan's own aliases
 * ("A100-40GB", "T4", "H100"). Null when nothing matches.
 */
export function resolveGpu(name: string): GpuHardware | null {
  const n = name.trim().toLowerCase();
  if (!n) return null;
  const direct = gpuById(n);
  if (direct) return direct;
  const squash = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '');
  const key = squash(n);
  // "a10040gb" -> a100-40g, "t4" -> t4, "h100" -> the SXM card, "a100" -> 40GB (the plan's alias).
  const byLabel = GPU_HARDWARE.find(g => squash(g.label).startsWith(key) || squash(g.id) === key);
  if (byLabel) return byLabel;
  if (/^a100(40)?(gb)?$/.test(key)) return gpuById('a100-40g') ?? null;
  if (/^a10080(gb)?$/.test(key)) return gpuById('a100-80g') ?? null;
  if (/^h100/.test(key)) return gpuById('h100-sxm') ?? null;
  return GPU_HARDWARE.find(g => squash(g.id).startsWith(key)) ?? null;
}

export interface ChangeContext {
  baseFingerprint: string;
  /** Whether the base forward-passes; null when the read was incomplete. */
  baseLegal: boolean | null;
  /**
   * The training peak for an adapter line, or for a full fine-tune when given
   * null. The caller passes `modelPlan.ts::trainingPeakFor` bound to its plan,
   * so the change record, `rightsize` and the panel size one job one way.
   * (Injected rather than imported because modelPlan imports this module.)
   */
  trainingPeak: (adapter: ChangeSpec['adapter']) => { trainableParams: number; peakGb: number } | null;
  params: number;
  /** The plan's quote for the run it priced; the gate quotes it back against max_cost_usd. */
  estCostUsd: number | null;
  batchSize: number;
  /** Tokens per sample the training peak was sized at; null for a model with no token input. */
  seqLen?: number | null;
  /**
   * The graph's LoRA module inventory (`loraTargetsFor` in modelPlan.ts),
   * passed in rather than imported so this file and the plan do not import
   * each other. Without it the adapter's targets are not matched.
   */
  lora?: LoraTargets;
}

/** "at batch 32, 2048 tokens": the workload a training peak is only true at. */
export function workloadPhrase(batchSize: number, seqLen: number | null | undefined): string {
  return `at batch ${batchSize}${seqLen != null ? `, ${seqLen} tokens` : ''}`;
}

/** Same headroom as every other card check (`modelPlan.ts::FIT_HEADROOM`); a test pins them equal. */
export const CHANGE_HEADROOM = 1.15;
const HEADROOM = CHANGE_HEADROOM;

/**
 * Read the spec against the graph. Pure: every number is arithmetic over the
 * graph and the spec, and nothing here says whether the result will train well.
 */
export function evaluateChangeSpec(model: ModelArchitecture, spec: ChangeSpec, problems: string[], ctx: ChangeContext): ChangeReport {
  const blockers: ChangeFinding[] = [];
  const warnings: ChangeFinding[] = [];
  for (const p of problems) warnings.push({ title: `change: unreadable line (${p})`, stage: 'change' });

  // ── Training peak under the adapter ─────────────────────────────────────
  let trainableParams = ctx.params;
  let trainMemGb: number | null = null;
  if (ctx.params > 0) {
    const peak = ctx.trainingPeak(spec.adapter);
    if (peak) {
      trainableParams = peak.trainableParams;
      trainMemGb = peak.peakGb;
    }
  }

  // ── Weight bytes at the artifact precision ──────────────────────────────
  const precision: Precision = spec.quant?.precision ?? 'fp16';
  const weightBytes = ctx.params > 0 ? computeQuantPreview(model).totalBytes[precision] : null;

  // ── Adapter targets, matched the way PEFT matches them ─────────────────
  // A target list that reaches nothing, part of the stack, or a module PEFT
  // cannot wrap is accepted without a word by the library in the cases that
  // matter (peft#3533, peft#3129), so it is said here before anything trains.
  let adapterMatch: LoraMatch | null = null;
  if (spec.adapter && ctx.lora && (spec.adapter.pattern || spec.adapter.targets.length)) {
    adapterMatch = checkLoraTargets(model, spec.adapter.pattern ?? spec.adapter.targets, ctx.lora);
    for (const f of adapterMatch.findings) {
      (f.severity === 'block' ? blockers : warnings).push({ title: `change: ${f.title}`, detail: f.detail, stage: 'change', rule: f.rule });
    }
  }

  // ── The base itself ─────────────────────────────────────────────────────
  if (ctx.baseLegal === false) {
    blockers.push({ title: 'change: the base does not run, so nothing built on it can be approved', stage: 'change' });
  }

  // ── Constraints ─────────────────────────────────────────────────────────
  const c = spec.constraints;
  if (c.allow_gpu === false) {
    blockers.push({ title: 'change: GPU dispatch is not allowed for this change (allow_gpu: false)', detail: 'allow_gpu: false', stage: 'change' });
  }
  if (c.must_fit != null) {
    const gpu = resolveGpu(c.must_fit);
    if (!gpu) warnings.push({ title: `change: unknown GPU in must_fit (${c.must_fit})`, detail: `Known: ${GPU_HARDWARE.map(g => g.id).join(', ')}.`, stage: 'change' });
    else if (trainMemGb != null && trainMemGb * HEADROOM > gpu.memoryGB) {
      blockers.push({
        title: `change: must_fit ${gpu.label} violated (needs ${(trainMemGb * HEADROOM).toFixed(1)} GB to train${spec.adapter ? ` with ${spec.adapter.peft} r=${spec.adapter.rank}` : ''} ${workloadPhrase(ctx.batchSize, ctx.seqLen)})`,
        detail: `must_fit: ${c.must_fit}`,
        stage: 'change',
      });
    }
  }
  if (c.max_memory_gb != null && trainMemGb != null && trainMemGb * HEADROOM > c.max_memory_gb) {
    warnings.push({ title: `change: max_memory_gb ${c.max_memory_gb} exceeded (${(trainMemGb * HEADROOM).toFixed(1)} GB)`, detail: `max_memory_gb: ${c.max_memory_gb}`, stage: 'change' });
  }
  if (c.max_cost_usd != null && ctx.estCostUsd != null && ctx.estCostUsd > c.max_cost_usd) {
    warnings.push({
      title: `change: max_cost_usd ${c.max_cost_usd} exceeded by the plan's quote ($${ctx.estCostUsd.toFixed(2)})`,
      detail: spec.adapter ? 'The quote is the plan\'s full-run estimate; an adapter run is usually cheaper. Stated so the budget line is not silently skipped.' : `max_cost_usd: ${c.max_cost_usd}`,
      stage: 'change',
    });
  }

  // ── Serving target ──────────────────────────────────────────────────────
  let servingFits: boolean | null = null;
  if (spec.serving && weightBytes != null) {
    const gpu = resolveGpu(spec.serving.gpu);
    if (!gpu) warnings.push({ title: `change: unknown serving GPU (${spec.serving.gpu})`, detail: `Known: ${GPU_HARDWARE.map(g => g.id).join(', ')}.`, stage: 'change' });
    else {
      const kvBytesPerToken = kvBytesPerTokenForModel(model, 2, spec.serving.promptTokens + spec.serving.genTokens);
      const sp = planServing({
        gpu,
        weightBytes,
        kvBytesPerToken,
        stateBytesPerRequest: recurrentStateBytesForModel(model, 2),
        flopsPerToken: 2 * ctx.params,
        promptTokens: spec.serving.promptTokens,
        genTokens: spec.serving.genTokens,
        batchSize: spec.serving.batchSize,
      });
      servingFits = sp.fits;
      if (!sp.fits) {
        blockers.push({
          title: `change: serving target ${gpu.label} does not fit (${precision} weights ${(weightBytes / 1e9).toFixed(1)} GB plus KV for batch ${spec.serving.batchSize} at ${spec.serving.promptTokens + spec.serving.genTokens} tokens)`,
          detail: `serving: ${spec.serving.gpu}`,
          stage: 'change',
        });
      }
    }
  }

  return {
    specId: changeSpecId(spec, ctx.baseFingerprint),
    baseFingerprint: ctx.baseFingerprint,
    spec,
    estimates: { trainableParams, trainMemGb, weightBytes, servingFits, batchSize: ctx.batchSize, seqLen: ctx.seqLen ?? null },
    gate: { ok: blockers.length === 0, blockers, warnings },
    adapterMatch,
    problems,
  };
}

/** One line a person can read: "LoRA r=16 on q_proj,v_proj · int8 · serve a100-40g 1280 tok × 8". */
export function describeChangeSpec(spec: ChangeSpec): string {
  const bits: string[] = [];
  if (spec.adapter) bits.push(`${spec.adapter.peft.toUpperCase()} r=${spec.adapter.rank}${spec.adapter.pattern ? ` on /${spec.adapter.pattern}/` : spec.adapter.targets.length ? ` on ${spec.adapter.targets.join(',')}` : ''}`);
  else bits.push('full weights');
  if (spec.quant) bits.push(spec.quant.precision);
  if (spec.serving) bits.push(`serve ${spec.serving.gpu} ${spec.serving.promptTokens + spec.serving.genTokens} tok × ${spec.serving.batchSize}`);
  const c = spec.constraints;
  const cons: string[] = [];
  if (c.must_fit) cons.push(`fit ${c.must_fit}`);
  if (c.max_memory_gb != null) cons.push(`≤ ${c.max_memory_gb} GB`);
  if (c.max_cost_usd != null) cons.push(`≤ $${c.max_cost_usd}`);
  if (c.allow_gpu === false) cons.push('no GPU');
  if (cons.length) bits.push(cons.join(', '));
  return bits.join(' · ');
}
