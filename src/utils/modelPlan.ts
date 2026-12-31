/**
 * modelPlan — `terraform plan` for a model graph.
 *
 * One object that answers, for a design nobody has run yet: what is it, will it
 * run, what will it cost, and (when a base graph is given) what changed and how
 * far the change reaches. Every number is derived by the same functions the app
 * runs: `buildPreflightReport` for legality and cost, `propagateShapes` for the
 * contract, `diffArchitectures` for the change set, `analyzeImpact` for the
 * blast radius, and the corpus fingerprint from `lib/archFingerprint`.
 *
 * What it deliberately does not do: rank two legal designs. Two frontier models
 * reading exported code decide that at 73 to 80% on our held-out set and this
 * score abstains (scripts/rl-benchmark/CALIBRATION.md). A plan says "will run,
 * costs this, changed that", and stops.
 *
 * Pure: no I/O, no storage reads. `buildPreflightReport` is called without a
 * session plan, so cost assumes the same defaults the app assumes for a fresh
 * canvas (A10G, 10 epochs, batch 32, 50,000 samples), and says so in
 * `cost.assumptions`. Consumers: `/api/v1/plan`, the neurarch-diff PR comment,
 * the `neurarch-trace --plan` CLI, and the /p/<id> share page.
 */
import type { MLComponent, ModelArchitecture, TensorShape } from '@/types';
import { withTiedHead } from './tiedHead';
import { buildPreflightReport, PREFLIGHT_GPUS, type PreflightFinding, type TrainPlan } from './preflightReport';
import { propagateShapes } from './shapeInference';
import { diffArchitectures } from './modelFormat';
import { analyzeImpact } from './modelImpact';
import { architectureHashFromJson } from '../../lib/archFingerprint';
import { describeChangeSpec, evaluateChangeSpec, readChangeSpec, CHANGE_HEADROOM, workloadPhrase, type ChangeReport } from './changeSpec';
import { estimateLayerParams } from './paramEstimator';
import { checkConfigEdit, checkGraphEdit, renderEditFindingsMarkdown, type EditFinding } from './editChecks';
export { checkConfigEdit, checkGraphEdit, checkLoraTargets, looksLikeHFConfig, renderEditFindingsMarkdown, EDIT_RULE_IDS, EDIT_RULE_SEEN_IN, type EditFinding, type LoraMatch } from './editChecks';
// Re-exported so the plan bundle (`lib/modelPlan.bundle.mjs`) carries it and
// `/api/v1/check` can answer a ComfyUI workflow without a second bundle.
export { checkComfyWorkflow, type ComfyCheck, type ComfyFinding } from './comfyWorkflow';

export interface PlanFinding {
  title: string;
  detail?: string;
  fix?: string;
  stage?: string;
  /** Stable rule id, on findings from a catalogued check (the edit checks, the adapter match). */
  rule?: string;
}

export interface PlanDiff {
  base: { name: string; layers: number; params: number };
  added: number;
  removed: number;
  changed: number;
  paramsDelta: number;
  paramsDeltaPct: number | null;
  memoryDeltaGb: number | null;
  costDeltaUsd: number | null;
  /** Downstream layers reachable from the added or changed nodes. */
  blastRadius: number;
  lines: string[];
  legalityChanged: 'became_illegal' | 'became_legal' | null;
}

/**
 * An organisation's rules for its own models, read from `.neurarch.yml` by the
 * bot and passed through `POST /api/v1/plan`. Violations become findings with
 * `stage: 'policy'`: blockers where the rule is a hard line (size, fit, types,
 * depth), warnings where it is a budget (memory, cost). Sizes accept "200M",
 * "1.5B", "512K" or a plain number.
 */
export interface PlanPolicy {
  max_params?: number | string;
  max_memory_gb?: number;
  must_fit?: string;
  forbid_types?: string[];
  require_types?: string[];
  max_layers?: number;
  max_cost_usd?: number;
}

/**
 * One prior outcome of THIS structure in the caller's own ledger, looked up by
 * `GET /api/v1/history` and passed in here. Exact fingerprint only: the line
 * this renders says "this structure", and a row from a graph with merely the
 * same layer types would make that sentence false.
 */
export interface PlanHistoryRow {
  at: string;
  metric: 'valAcc' | 'valLoss';
  value: number;
  epochs?: number | null;
  wallSec?: number | null;
  estCostUsd?: number | null;
  source?: string | null;
}

export interface ModelPlan {
  version: 1;
  summary: string;
  model: {
    name: string;
    layers: number;
    params: number;
    inputShape: number[] | null;
    outputShape: number[] | null;
    fingerprint: string;
  };
  run: {
    /**
     * True when the graph forward-passes, false when it does not, and NULL when
     * the caller told us the graph it handed over is incomplete. Null is not a
     * softer false: it means no verdict was reached, and the findings below are
     * what an incomplete read happened to see. See `incompleteRead`.
     */
    legal: boolean | null;
    blockers: PlanFinding[];
    warnings: PlanFinding[];
    /** Why the verdict was withheld, when it was. */
    withheld?: string;
  };
  cost: {
    estCostUsd: number | null;
    estTrainSec: number | null;
    /**
     * What the run this plan refuses was quoted at, present ONLY when
     * `run.legal === false`, null otherwise.
     *
     * It exists because the blocked branch of the summary used to drop the
     * money entirely: a plan would say "will not run (1 blocker: shape problem)"
     * while the estimate for that exact run sat one field away, unmentioned. The
     * whole reason to read a plan before dispatch is the number attached to not
     * dispatching, and it was the one thing a blocked plan would not tell you.
     *
     * This is NOT a prevented run and must never be summed into that metric.
     * `src/utils/preventedSpend.ts` counts a run as prevented only when someone
     * asked for it and we refused to dispatch it; a plan is not an ask. Adding
     * plans to that total would inflate it by every graph anybody ever pasted,
     * which is exactly the failure mode that file was written to prevent.
     */
    refusedRunUsd: number | null;
    /** The GPU the estimate was priced on. */
    fitsGpu: string | null;
    gpuFits: { T4: boolean | null; A100_40: boolean | null; H100_80: boolean | null };
    /** Training peak at the plan's batch, GB: weights + optimizer state + activations (when shapes propagated). */
    peakGb: number;
    /**
     * The conservative peak: `peakGb` x `upperBound.multiplier` (at least 1 GB).
     * Held out by architecture, the measured peak was at or under it on
     * `upperBound.coverage` of the calibration runs of 1 GB or more.
     */
    peakGbUpper: number;
    upperBound: { multiplier: number; coverage: number; runs: number; multiplier90: number };
    /**
     * Three-way per card: `fits` (the upper bound fits with headroom),
     * `borderline` (the point estimate is inside the card, the upper bound with
     * headroom is not: measure once), `does_not_fit` (the point estimate is past
     * the card). `gpuFits` stays the point-estimate boolean.
     */
    gpuVerdict: { T4: FitVerdict | null; A100_40: FitVerdict | null; H100_80: FitVerdict | null };
    /** The smallest listed card the upper bound fits with headroom (verdict `fits`). */
    smallestSafeGpu: string | null;
    /** The largest batch whose upper bound fits each card with headroom; null as for `maxBatch`. */
    maxBatchSafe: { T4: number | null; A100_40: number | null; H100_80: number | null };
    /** How many copies of the conservative peak fit each listed card and the smallest MIG slice; memory only. Null when nothing to size. */
    shareable: Shareable | null;
    /** The activation term alone, GB; null when no shape propagated. */
    activationGb: number | null;
    /** The smallest listed card the peak fits with headroom; null when nothing fits or nothing to size. */
    smallestFitGpu: string | null;
    /**
     * The largest integer batch whose training peak fits each card with the
     * same 1.15x headroom, from the same arithmetic as `peakGb` run backwards.
     * Null when activations are unknown or the weights alone do not fit: zero
     * is not a batch anybody can train at.
     */
    maxBatch: { T4: number | null; A100_40: number | null; H100_80: number | null };
    /**
     * Where to cut the graph across two cards of the smallest listed size that
     * one card of cannot hold and two can. Null when the smallest card already
     * holds it, or when no pair of listed cards does. See `deviceMapFor`.
     */
    twoCardSplit: TwoCardSplit | null;
    /** The attention kernel the peak was sized for; see `BuildPlanOptions.attention`. */
    attention: AttentionImpl;
    /**
     * GB of attention score matrices eager attention would store at the plan's
     * batch. Inside `peakGb` only when `attention` is `eager`; otherwise it is
     * what switching to eager would add. Null when no shape propagated.
     */
    attentionScoresGb: number | null;
    /** Tokens per sample the peak and price were sized at; null for a graph that does not read token ids. */
    seqLen: number | null;
    assumptions: string;
  };
  diff: PlanDiff | null;
  /** Present when a policy was passed; `violations` counts blockers and warnings it added. */
  policy: { applied: boolean; violations: number } | null;
  /** Prior outcomes of this structure in the caller's ledger; null when none were passed. */
  history: { rows: PlanHistoryRow[] } | null;
  /**
   * The change spec this plan was read against, when the caller sent one: the
   * adapter, precision, serving target and constraints a fine-tuning
   * organisation actually changes, gated by the same arithmetic as the rest of
   * the plan. Its `specId` is the join key beside the fingerprint, never inside
   * it. See `changeSpec.ts`. Null when no spec was passed; a spec that could
   * not be read at all becomes a warning finding rather than a silent null.
   */
  change: ChangeReport | null;
  /**
   * Which modules a LoRA could target and what it would add, per module and for
   * two PEFT presets. Not rendered on the PR comment or the text plan (those are
   * memory first); the CLI prints it behind `--lora-targets`. Null when the graph
   * could not be read.
   */
  lora: LoraTargets | null;
  /**
   * Edits that load, run, and are wrong (see `editChecks.ts`): a vocabulary
   * resize that missed a token-indexed tensor, a tie that came undone, config
   * keys that had to move together and did not. Read from the two graphs when
   * a base is given and from the two `config.json` objects when both are.
   * Every finding here is also in `run.blockers` / `run.warnings` with
   * `stage: 'edit'` and its rule id. Null when there was nothing to compare.
   */
  edit: { checked: Array<'graph' | 'config'>; findings: EditFinding[] } | null;
}

export interface BuildPlanOptions {
  /** A graph to diff against. Read with the same tolerance as the model. */
  base?: unknown;
  /** The organisation's rules; see PlanPolicy. */
  policy?: unknown;
  /** Prior outcomes the caller already looked up for this structure. */
  history?: PlanHistoryRow[];
  /**
   * Set when the caller knows the graph it is handing over is INCOMPLETE: a
   * static read that could not interpret some layers, or one whose input shape
   * was guessed rather than declared.
   *
   * A verdict about an incomplete graph is not a weak verdict, it is a wrong
   * one, and it is wrong in the direction that costs the most trust. The hosted
   * GitHub App proved this on its first real delivery (2026-09-04,
   * model-ci-example#2): the static read could not open two `nn.Sequential`
   * blocks, guessed the input shape, and posted "will not run (1 blocker: Shape
   * problem: linear)" on a pull request whose model the traced Action had just
   * confirmed runs fine. Two bots on one pull request, one of them crying wolf.
   *
   * With this set, the plan reports the numbers it can derive and says it
   * cannot decide whether the graph runs, listing what it saw as unverified.
   * The same precedent exists in neurarch-mcp, which holds back dimension rules
   * on layers whose dimension is still source text.
   */
  incompleteRead?: { reason: string };
  /**
   * How much data the run will see, when the caller knows.
   *
   * Without it every plan is priced over 50,000 assumed samples, which is a
   * teaching set: the same graph that costs $0.04 on that assumption costs four
   * figures on the workload it is actually going to be trained on, and the
   * whole point of reading a plan before dispatch is the number attached to not
   * dispatching. `source` is the words the number was read from, and it is
   * printed in `cost.assumptions` so a reader can disagree with it.
   */
  workload?: { samples: number; source: string };
  /**
   * The run being priced: which card, how many epochs, what batch size.
   *
   * Same reason as `workload`. The default is A10G at 10 epochs and batch 32,
   * which is a reasonable guess and is stated in `cost.assumptions`; a caller
   * who knows the answer should not have to read a price for a card they do
   * not have.
   */
  run?: TrainPlan;
  /** A change spec (see `changeSpec.ts`), read leniently like `policy`. */
  spec?: unknown;
  /**
   * The Hugging Face `config.json` of the changed model and of its base. When
   * both are objects the plan compares them for keys that should have moved
   * together (`checkConfigEdit`). Either alone does nothing: a config is only
   * wrong here relative to the one it was edited from.
   */
  config?: unknown;
  baseConfig?: unknown;
  /**
   * Which attention kernel the run uses. Default `sdpa`: PyTorch's
   * scaled_dot_product_attention is what Hugging Face picks when nobody sets
   * `attn_implementation`, and like `flash` it keeps no batch x heads x L x L
   * score matrix for backward. Only `eager` stores it, so only `eager` adds the
   * attention-score term to the peak. One option, read by every caller (the PR
   * comment, the CLI, `/api/v1/plan`, `/p/` pages and `npx neurarch rightsize`),
   * so two of them cannot disagree about the same model by default.
   */
  attention?: AttentionImpl;
  /**
   * The sequence length a token model is sized at. Absent, the graph is sized
   * as declared. `'default'` sizes it at `DEFAULT_SEQ_LEN` tokens, or at the
   * graph's own length when that is shorter; a number sizes it at exactly that.
   * Vision and other non-token graphs are never touched. See `withSeqLen`: one
   * function for every caller that sizes a training run (the CLI,
   * `/api/v1/plan`, and so the MCP `plan` tool, and `npx neurarch rightsize`).
   */
  seqLen?: number | 'default';
}

// ── Sequence length ──────────────────────────────────────────────────────────

/**
 * Tokens a token model is sized at when nobody said. A Hugging Face config's
 * `max_position_embeddings` is the longest context the model accepts, not a
 * training length: Qwen3-0.6B declares 40,960, and sizing its training peak at
 * that put ~191 GB on a model people fine-tune at 2048 on one card.
 */
export const DEFAULT_SEQ_LEN = 2048;

/** The input component and its shape when the graph reads token ids (a <=2-D input feeding an embedding), else null. */
function tokenInput(model: ModelArchitecture): { inp: MLComponent; shape: number[] } | null {
  const inp = model.components.find(c => c.type === 'input');
  const shape = (inp?.params as { shape?: unknown } | undefined)?.shape;
  const hasEmbedding = model.components.some(c => /embed/i.test(c.type));
  if (!inp || !Array.isArray(shape) || shape.length < 1 || shape.length > 2 || !hasEmbedding) return null;
  return { inp, shape: shape as number[] };
}

/** The sequence length a token graph declares, or null for anything that does not read token ids. */
export function tokenSeqLenOf(model: ModelArchitecture): number | null {
  const t = tokenInput(model);
  if (!t) return null;
  const L = Number(t.shape[t.shape.length - 1]);
  return Number.isInteger(L) && L > 0 ? L : null;
}

/**
 * `seq_len` from a request body or a flag: undefined / "" to the default
 * (undefined), a positive integer (or its string) to that number, anything else
 * to null so a boundary can refuse it.
 */
export function readSeqLen(v: unknown): number | undefined | null {
  if (v == null || v === '') return undefined;
  const n = typeof v === 'string' ? Number(v.trim()) : typeof v === 'number' ? v : NaN;
  return Number.isInteger(n) && n > 0 ? n : null;
}

/**
 * Overwrite the sequence axis of a token model's input. Vision inputs are left
 * alone. `seqLen` null means the default: `DEFAULT_SEQ_LEN`, or the graph's own
 * length when shorter. Returns the length the graph is now sized at, or null
 * when it is not a token graph.
 */
export function withSeqLen(model: ModelArchitecture, seqLen: number | null): { model: ModelArchitecture; seqLen: number | null } {
  const t = tokenInput(model);
  if (!t) return { model, seqLen: null };
  const current = Number(t.shape[t.shape.length - 1]);
  const L = seqLen ?? Math.min(current, DEFAULT_SEQ_LEN);
  if (L === current) return { model, seqLen: L };
  const next = [...t.shape.slice(0, -1), L];
  const components = model.components.map((c): MLComponent => (c === t.inp ? { ...c, params: { ...c.params, shape: next }, inputShape: next } as MLComponent : c));
  return { model: { ...model, components }, seqLen: L };
}

/** How attention ran: see `BuildPlanOptions.attention`. */
export type AttentionImpl = 'sdpa' | 'flash' | 'eager';
export const DEFAULT_ATTENTION: AttentionImpl = 'sdpa';

/**
 * `"sdpa"`, `"flash"`, `"eager"` (any case; `flash_attention_2` and
 * `flash_attention_3`, Hugging Face's spellings, read as flash) to the option,
 * `undefined` / `""` to the default, and anything else to null so a boundary can
 * refuse it rather than silently size a kernel nobody asked for.
 */
export function readAttention(v: unknown): AttentionImpl | null {
  if (v == null || v === '') return DEFAULT_ATTENTION;
  if (typeof v !== 'string') return null;
  const s = v.trim().toLowerCase();
  if (s === '') return DEFAULT_ATTENTION;
  if (s === 'sdpa' || s === 'eager' || s === 'flash') return s;
  if (/^flash[_-]?attention(_?[23])?$/.test(s)) return 'flash';
  return null;
}

// ── Policy ───────────────────────────────────────────────────────────────────

/** "200M" -> 200e6, "1.5B" -> 1.5e9, "512K" -> 512e3, 42 -> 42. Null when unreadable. */
export function parseHumanSize(v: unknown): number | null {
  if (typeof v === 'number') return Number.isFinite(v) && v >= 0 ? v : null;
  if (typeof v !== 'string') return null;
  const m = v.trim().replace(/,/g, '').match(/^(\d+(?:\.\d+)?)\s*([kmbt]?)$/i);
  if (!m) return null;
  const mult: Record<string, number> = { '': 1, k: 1e3, m: 1e6, b: 1e9, t: 1e12 };
  return Number(m[1]) * mult[m[2].toLowerCase()];
}

const GPU_ALIASES: Array<[RegExp, keyof ModelPlan['cost']['gpuFits'], string]> = [
  [/^t4/i, 'T4', 'T4 16GB'],
  [/^a100[-_ ]?40/i, 'A100_40', 'A100 40GB'],
  [/^a100$/i, 'A100_40', 'A100 40GB'],
  [/^h100/i, 'H100_80', 'H100 80GB'],
];

/** Read a policy object leniently: unknown keys are ignored, unreadable values are reported. */
export function readPolicy(input: unknown): { policy: PlanPolicy; problems: string[] } | null {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return null;
  const raw = input as Record<string, unknown>;
  const policy: PlanPolicy = {};
  const problems: string[] = [];
  const num = (k: string): number | undefined => {
    const v = raw[k];
    if (v == null) return undefined;
    const n = typeof v === 'string' ? Number(v) : v;
    if (typeof n !== 'number' || !Number.isFinite(n) || n < 0) { problems.push(`${k}: expected a number, got ${JSON.stringify(v)}`); return undefined; }
    return n;
  };
  const list = (k: string): string[] | undefined => {
    const v = raw[k];
    if (v == null) return undefined;
    if (!Array.isArray(v) || !v.every(x => typeof x === 'string')) { problems.push(`${k}: expected a list of layer types`); return undefined; }
    return v as string[];
  };
  if (raw.max_params != null) {
    const n = parseHumanSize(raw.max_params);
    if (n == null) problems.push(`max_params: expected a size like 200M, got ${JSON.stringify(raw.max_params)}`);
    else policy.max_params = raw.max_params as number | string;
  }
  if (raw.must_fit != null) {
    if (typeof raw.must_fit !== 'string') problems.push('must_fit: expected a GPU name like A100-40GB');
    else policy.must_fit = raw.must_fit;
  }
  const mm = num('max_memory_gb'); if (mm != null) policy.max_memory_gb = mm;
  const ml = num('max_layers'); if (ml != null) policy.max_layers = ml;
  const mc = num('max_cost_usd'); if (mc != null) policy.max_cost_usd = mc;
  const ft = list('forbid_types'); if (ft) policy.forbid_types = ft;
  const rt = list('require_types'); if (rt) policy.require_types = rt;
  return { policy, problems };
}

function policyFindings(
  policy: PlanPolicy, problems: string[], model: ModelArchitecture, f: Facts, gpuFits: ModelPlan['cost']['gpuFits'],
): { blockers: PlanFinding[]; warnings: PlanFinding[] } {
  const blockers: PlanFinding[] = [];
  const warnings: PlanFinding[] = [];
  for (const p of problems) warnings.push({ title: `policy: unreadable line (${p})`, stage: 'policy' });

  const maxParams = policy.max_params != null ? parseHumanSize(policy.max_params) : null;
  if (maxParams != null && f.params > maxParams) {
    blockers.push({
      // The limit is quoted as the org wrote it ("200M"), not reformatted, so
      // the title and the `.neurarch.yml` line read as the same sentence.
      title: `policy: max_params ${policy.max_params} exceeded (${fmtParamCount(f.params)})`,
      detail: `max_params: ${policy.max_params}`,
      fix: `Reduce the model by ${fmtParamCount(f.params - maxParams)} parameters or raise max_params.`,
      stage: 'policy',
    });
  }
  if (policy.must_fit) {
    const alias = GPU_ALIASES.find(([re]) => re.test(policy.must_fit!.trim()));
    if (!alias) {
      warnings.push({ title: `policy: unknown GPU in must_fit (${policy.must_fit})`, detail: 'Known: T4, A100-40GB, H100-80GB.', stage: 'policy' });
    } else if (gpuFits[alias[1]] === false) {
      blockers.push({
        title: `policy: must_fit ${alias[2]} violated (needs ${(f.footprintGb * 1.3).toFixed(1)} GB)`,
        detail: `must_fit: ${policy.must_fit}`,
        stage: 'policy',
      });
    }
  }
  const types = new Set(model.components.map(c => c.type as string));
  for (const t of policy.forbid_types ?? []) {
    if (types.has(t)) blockers.push({ title: `policy: forbidden layer type ${t} present`, detail: `forbid_types: [${(policy.forbid_types ?? []).join(', ')}]`, stage: 'policy' });
  }
  for (const t of policy.require_types ?? []) {
    if (!types.has(t)) blockers.push({ title: `policy: required layer type ${t} missing`, detail: `require_types: [${(policy.require_types ?? []).join(', ')}]`, stage: 'policy' });
  }
  if (policy.max_layers != null && f.layers > policy.max_layers) {
    blockers.push({ title: `policy: max_layers ${policy.max_layers} exceeded (${f.layers})`, detail: `max_layers: ${policy.max_layers}`, stage: 'policy' });
  }
  if (policy.max_memory_gb != null && f.params > 0 && f.footprintGb * 1.3 > policy.max_memory_gb) {
    warnings.push({ title: `policy: max_memory_gb ${policy.max_memory_gb} exceeded (${(f.footprintGb * 1.3).toFixed(1)} GB)`, detail: `max_memory_gb: ${policy.max_memory_gb}`, stage: 'policy' });
  }
  if (policy.max_cost_usd != null && f.estCostUsd != null && f.estCostUsd > policy.max_cost_usd) {
    warnings.push({ title: `policy: max_cost_usd ${policy.max_cost_usd} exceeded (${fmtUsd(f.estCostUsd)})`, detail: `max_cost_usd: ${policy.max_cost_usd}`, stage: 'policy' });
  }
  return { blockers, warnings };
}

// ── Formatting helpers ───────────────────────────────────────────────────────

export function fmtParamCount(n: number): string {
  if (!Number.isFinite(n)) return '?';
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

function fmtUsd(v: number | null): string {
  if (v == null) return 'n/a';
  if (v < 0.01) return '<$0.01';
  return v < 1 ? `$${v.toFixed(2)}` : `$${v.toFixed(1)}`;
}

function fmtSignedUsd(v: number): string {
  const sign = v < 0 ? '-' : '+';
  const abs = Math.abs(v);
  return `${sign}${abs < 0.01 ? '<$0.01' : abs < 1 ? `$${abs.toFixed(2)}` : `$${abs.toFixed(1)}`}`;
}

function fmtDuration(sec: number | null): string {
  if (sec == null || sec <= 0) return 'n/a';
  const h = sec / 3600;
  return h >= 1 ? `${h.toFixed(1)}h` : `${Math.max(1, Math.ceil(sec / 60))}m`;
}

function fmtShape(s: number[] | null): string {
  return s && s.length ? `[${s.join(',')}]` : '?';
}

function fmtSigned(n: number, unit = ''): string {
  return `${n >= 0 ? '+' : '-'}${fmtParamCount(Math.abs(n))}${unit}`;
}

function shapeOf(s: TensorShape | null | undefined): number[] | null {
  return Array.isArray(s) && s.length > 0 && s.every(x => typeof x === 'number') ? [...(s as number[])] : null;
}

function findingOf(f: PreflightFinding): PlanFinding {
  const out: PlanFinding = { title: f.title, stage: 'preflight' };
  if (f.detail) out.detail = f.detail;
  if (f.fix) out.fix = f.fix;
  return out;
}

// ── Core ─────────────────────────────────────────────────────────────────────

interface Facts {
  name: string;
  layers: number;
  params: number;
  footprintGb: number;
  estCostUsd: number | null;
  estTrainSec: number | null;
  /** Rows the price is for, and the words they were read from (null when assumed). */
  samples: number;
  samplesSource: string | null;
  epochs: number;
  batchSize: number;
  fitsGpu: string | null;
  /** The smallest listed card whose memory the training peak fits, or null. */
  smallestFitGpu: string | null;
  /** Activation memory at `batchSize`, from the propagated per-layer output shapes; null when no shape propagated. */
  activationGb: number | null;
  /** The attention kernel the peak was sized for. */
  attention: AttentionImpl;
  /** Eager attention's stored score matrices at `batchSize`, GB; inside activationGb only under eager. */
  attentionGb: number;
  /** Training peak: weights + optimizer state + activations. Equals footprintGb when activations are unknown. */
  peakGb: number;
  /** Summed per-layer output elements for one sample; null when no shape propagated. */
  activationElems: number | null;
  blockers: PlanFinding[];
  warnings: PlanFinding[];
  inputShape: number[] | null;
  outputShape: number[] | null;
  /** Tokens per sample, for a graph that reads token ids; null otherwise. */
  seqLen: number | null;
}

/**
 * Training peak memory, six measured terms.
 *
 * First fit (2026-10-16): Karpathy's GPT, 28 runs, one factor on the summed
 * layer outputs. Second fit (2026-10-17, scripts/memory-calibration): three
 * factors (AdamW state, layer outputs, stored attention scores) on 141 runs on
 * an A10G and an H100. That fit held in sample (median error 8% held out by
 * architecture) and failed on 52 later runs on a 24 GB L4 at the edge of the
 * card: a median miss of 42% on the 16 that fit, and 36 of 90 did-not-fit
 * card checks called "fits". Four causes, each a thing the graph can name:
 *
 *  - Score matrices were counted on layers that never stored them. GQA and MLA
 *    export through `F.scaled_dot_product_attention`, which keeps no score
 *    matrix; the fit now counts scores only where the run stored them.
 *  - A layer's output is not all it saves. A feed-forward block keeps its
 *    hidden activation (4x the width), an attention block its q, k, v and
 *    context, a transformer block both. Every weight matrix in a layer
 *    produces one intermediate per token, of its output width, and backward
 *    keeps it: `internal` counts tokens x (layer parameters / input width),
 *    less the layer's own output, which is already counted.
 *  - The largest single tensor is held twice at the peak: its gradient (and,
 *    for logits and softmax, an fp32 copy) exists next to everything saved.
 *    Small models at batches in the thousands ran out of memory on exactly
 *    this: the fp32 logits of GPT-2 and HSTU, the fp32 softmax of BERT.
 *  - Recurrent cells keep their gate pre-activations for every step
 *    (steps x hidden x gates x layers x directions), not only the last output.
 *
 *   peak = OPTIMIZER_K  x 16 B x params
 *        + OUTPUT_K     x bf16 size of every layer's output
 *        + ATTENTION_K  x bf16 size of every stored attention score matrix
 *        + INTERNAL_K   x bf16 size of every layer's weight-matrix intermediates
 *        + RECURRENT_K  x bf16 size of recurrent gate states
 *        + TRANSIENT_K  x bf16 size of the largest single tensor
 *
 * Fitted 2026-10-17 on relative error, runs above 1 GB weighted full, with
 * every out-of-memory run as an inequality (prediction x 1.15 must exceed the
 * card it ran out of memory on; a violation is penalised). See
 * scripts/memory-calibration/README.md for the held-out numbers, both by
 * architecture and by GPU regime (fitted without the L4 runs, tested on them).
 *
 * Scores are stored only under eager attention, so `buildPlan` adds the score
 * term only when `attention: 'eager'` is passed, except for layers that cannot
 * run a fused kernel at all (HSTU's pointwise attention has no softmax, so no
 * SDPA path): those store their scores under any setting.
 */
export const OPTIMIZER_K = 1.2;
export const OUTPUT_K = 0.88;
export const ATTENTION_K = 3.64;
export const INTERNAL_K = 1.34;
export const RECURRENT_K = 5.2;
export const TRANSIENT_K = 2.02;
/** Kept for callers that imported the single factor; the output term's factor now. */
export const ACTIVATION_K = OUTPUT_K;
/**
 * What the assumption sentence quotes about the fit, from
 * `/memory-calibration.html`. `memory-calibration-page.test.ts` rebuilds the
 * page and fails if any of these drifts from it.
 */
export const MEMORY_CALIBRATION = {
  /** Measured runs the factors were fitted on (out-of-memory runs included). */
  fittedRuns: 178,
  architectures: 41,
  /** Held out one architecture at a time: median error on runs of 1 GB or more, percent. */
  heldOutMedianPct: 7,
  /** Held out: did-not-fit card checks flagged, of how many. */
  flagged: 113,
  noFit: 131,
  /** Runs measured after the factors were fixed, never in any fit, and the median miss on the ones that fit, percent. */
  afterFitRuns: 25,
  afterFitMedianPct: 14,
  /**
   * The upper multiplier U: held out one architecture at a time, measured peak
   * / predicted peak over the fitted runs of 1 GB or more, at the 90th and
   * 95th percentile (nearest rank), rounded up to two decimals. Predicted x U
   * is at or above the measured peak on that share of held-out runs.
   */
  upperK90: 1.17,
  upperK95: 1.43,
  /** Held-out runs (1 GB or more, measured peak) the multipliers were read from. */
  upperRuns: 91,
} as const;

/** The multiplier `peakGbUpper` ships with, and the held-out share it covers. */
export const UPPER_K = MEMORY_CALIBRATION.upperK95;
export const UPPER_COVERAGE = 0.95;
/**
 * The bound is read on runs of 1 GB or more; under that allocator overhead
 * dominates and the ratio says nothing (up to 10x on a 50 MB run). So the
 * upper bound of any job with parameters is at least this, which every
 * measured sub-1 GB run sits under by construction.
 */
export const UPPER_FLOOR_GB = 1;

/** The conservative training peak: the point estimate x UPPER_K, never under UPPER_FLOOR_GB. 0 when there is nothing to size. */
export function upperPeakGb(peakGb: number): number {
  if (!(peakGb > 0)) return 0;
  return Math.max(peakGb * UPPER_K, UPPER_FLOOR_GB);
}

/**
 * Three answers to "does it fit this card", not two:
 *
 *  - `fits`: the upper bound, with 1.15x headroom, fits.
 *  - `borderline`: the upper bound does not, but the point estimate is inside
 *    the card: either it fits with headroom and the bound does not, or it sits
 *    in the last 15% of the card, inside the headroom. Measure once before
 *    reserving: the 25 runs measured after the fit put 12 out-of-memory runs
 *    at 24 GB in this band, each called "fits" by the point estimate.
 *  - `does_not_fit`: the point estimate alone is past the card.
 *
 * Null when there is nothing to size. The boolean `gpuFits` is unchanged
 * (point estimate x 1.15) for callers that read it.
 */
export type FitVerdict = 'fits' | 'borderline' | 'does_not_fit';
export function fitVerdict(peakGb: number, params: number, gb: number): FitVerdict | null {
  if (params <= 0) return null;
  if (upperPeakGb(peakGb) * FIT_HEADROOM <= gb) return 'fits';
  return peakGb <= gb ? 'borderline' : 'does_not_fit';
}

/**
 * MIG profiles by memory, smallest slice first within a memory size. From the
 * NVIDIA Multi-Instance GPU User Guide, "Supported MIG Profiles" (A100-SXM4-40GB,
 * A100-SXM4-80GB, H100-SXM5-80GB). The `+me` media-extension variants carry the
 * same memory as their base and are left out.
 */
export const MIG_PROFILES: Record<'A100_40' | 'A100_80' | 'H100_80', Array<{ name: string; gb: number }>> = {
  A100_40: [{ name: '1g.5gb', gb: 5 }, { name: '1g.10gb', gb: 10 }, { name: '2g.10gb', gb: 10 }, { name: '3g.20gb', gb: 20 }, { name: '4g.20gb', gb: 20 }, { name: '7g.40gb', gb: 40 }],
  A100_80: [{ name: '1g.10gb', gb: 10 }, { name: '1g.20gb', gb: 20 }, { name: '2g.20gb', gb: 20 }, { name: '3g.40gb', gb: 40 }, { name: '4g.40gb', gb: 40 }, { name: '7g.80gb', gb: 80 }],
  H100_80: [{ name: '1g.10gb', gb: 10 }, { name: '1g.20gb', gb: 20 }, { name: '2g.20gb', gb: 20 }, { name: '3g.40gb', gb: 40 }, { name: '4g.40gb', gb: 40 }, { name: '7g.80gb', gb: 80 }],
};
export const MIG_SOURCE = 'NVIDIA Multi-Instance GPU User Guide, Supported MIG Profiles';
export const SHAREABLE_NOTE = 'Memory only: copies of the conservative peak (upper bound x 1.15 headroom each) that fit the card\'s memory. Compute, memory bandwidth and the per-process CUDA context are not considered.';

export interface Shareable {
  /** GB one copy is packed at: `peakGbUpper` x 1.15. */
  perCopyGb: number;
  cards: Array<{ gpu: string; gb: number; copies: number }>;
  /** The smallest MIG profile whose memory holds one copy; null when none does. */
  mig: { A100_40: string | null; A100_80: string | null; H100_80: string | null };
  migSource: string;
  memoryOnly: true;
  note: string;
}

export function shareableFor(peakGbUpper: number): Shareable | null {
  if (!(peakGbUpper > 0)) return null;
  const per = peakGbUpper * FIT_HEADROOM;
  const mig = (k: keyof typeof MIG_PROFILES) => MIG_PROFILES[k].find(p => per <= p.gb)?.name ?? null;
  return {
    perCopyGb: per,
    cards: PREFLIGHT_GPUS.map(g => ({ gpu: g.name, gb: g.gb, copies: Math.floor(g.gb / per) })),
    mig: { A100_40: mig('A100_40'), A100_80: mig('A100_80'), H100_80: mig('H100_80') },
    migSource: MIG_SOURCE,
    memoryOnly: true,
    note: SHAREABLE_NOTE,
  };
}
const ACTIVATION_BYTES_PER_ELEMENT = 2;

type ShapeMap = Map<string, { in?: number[] | null; out?: number[] | null } | undefined>;

/** Attention layer types whose score matrix a non-flash implementation stores. */
const ATTENTION_TYPES = /attention|transformerEncoder|transformerDecoder|^mla$|ditBlock|swin/i;
/** Layers with no fused kernel: their score matrix is stored whatever the attention setting. */
const ALWAYS_STORES_SCORES = /^hstuBlock$/;
/**
 * Layers whose parameters are not matrices applied per token, so parameters /
 * width says nothing about what they save: lookups (embeddings, learned
 * positions), convolutions (their saved input is the previous layer's output)
 * and an EMA copy (no gradient).
 */
const NOT_PER_TOKEN = /embed|positional|conv|^ema/i;
const RECURRENT_GATES: Record<string, number> = { lstm: 4, gru: 3, rnn: 1 };

/** Per-sample attention-score elements (heads x L x L, times stacked layers) of one layer, or 0. */
function layerAttentionElems(c: MLComponent, shapes: ShapeMap): number {
  if (!ATTENTION_TYPES.test(c.type) && !ALWAYS_STORES_SCORES.test(c.type)) return 0;
  const sh = shapes.get(c.id);
  const i = (sh?.in ?? sh?.out) as number[] | null | undefined;
  if (!i || i.length < 1) return 0;
  const p = (c.params ?? {}) as Record<string, number>;
  const heads = p.numHeads ?? p.num_heads ?? p.nhead ?? 8;
  const L = i.length >= 2 ? i[i.length - 2] : i[0];
  const layers = p.numLayers ?? p.num_layers ?? 1;
  if (!(Number.isFinite(L) && L > 0)) return 0;
  // Window attention (Swin) scores each token against its own window only:
  // L x w^2 per head, not L x L. Swin-T's first stage is 3136 tokens in 7 x 7
  // windows, so L x L over-states the term 64 times.
  if (c.type === 'windowAttention') {
    const w = Number(p.windowSize ?? 7);
    return heads * L * Math.min(L, w > 0 ? w * w : L) * layers;
  }
  return heads * L * L * layers;
}

/** Whether a layer stores its score matrix under `attention`. */
export function storesScoresUnder(attention: AttentionImpl): (c: MLComponent) => boolean {
  return attention === 'eager'
    ? (c) => ATTENTION_TYPES.test(c.type) || ALWAYS_STORES_SCORES.test(c.type)
    : (c) => ALWAYS_STORES_SCORES.test(c.type);
}

/** One layer's per-sample memory terms, in elements, before the factors. */
export interface LayerMemoryTerms {
  outputs: number;
  scores: number;
  internal: number;
  recurrent: number;
}

/**
 * The per-sample elements one layer saves for backward, by term, or null when
 * its output shape did not propagate. `storesScores` says whether this layer's
 * score matrix is kept (see `storesScoresUnder`).
 */
export function layerMemoryTerms(c: MLComponent, shapes: ShapeMap, storesScores: (c: MLComponent) => boolean): LayerMemoryTerms | null {
  if (c.type === 'input' || c.type === 'output' || c.type === 'stickyNote') return null;
  const sh = shapes.get(c.id);
  const out = sh?.out ?? (c as { outputShape?: number[] }).outputShape;
  if (!out || !out.length || out.some(d => !Number.isFinite(d) || d <= 0)) return null;
  const outputs = out.reduce((a, b) => a * b, 1);
  const scores = storesScores(c) ? layerAttentionElems(c, shapes) : 0;
  const inShape = (sh?.in ?? null) as number[] | null;
  const p = (c.params ?? {}) as Record<string, unknown>;
  let internal = 0;
  const din = inShape?.length ? inShape[inShape.length - 1] : 0;
  if (!NOT_PER_TOKEN.test(c.type) && din >= 2 && inShape!.every(d => Number.isFinite(d) && d > 0)) {
    let params = estimateLayerParams(c.type, c.params, inShape ?? undefined) ?? 0;
    // A routed MoE runs each token through top-k experts (plus the shared
    // ones), not all of them.
    if (/moe/i.test(c.type)) {
      const e = Number(p.numExperts ?? 8), k = Number(p.topK ?? 2), s = Number(p.numSharedExperts ?? 0);
      if (e + s > 0) params *= Math.min(1, (k + s) / (e + s));
    }
    const tokens = outputs / out[out.length - 1];
    internal = Math.max(0, (tokens * params) / din - outputs);
  }
  let recurrent = 0;
  const gates = RECURRENT_GATES[c.type.toLowerCase()];
  if (gates) {
    const steps = inShape && inShape.length >= 2 ? inShape[inShape.length - 2] : 1;
    const hidden = Number(p.hiddenSize ?? p.hidden_size ?? 128);
    const layers = Number(p.numLayers ?? p.num_layers ?? 1);
    recurrent = steps * hidden * gates * layers * (p.bidirectional ? 2 : 1);
  }
  return { outputs, scores, internal, recurrent };
}

/** Per-sample memory terms over the whole model, in elements, plus the largest single tensor. */
export interface MemoryTerms extends LayerMemoryTerms {
  /** The largest single tensor (one layer's output or its stored score matrix). */
  largest: number;
}

export function memoryTermsFor(modelIn: ModelArchitecture, shapesIn: ShapeMap, storesScores: (c: MLComponent) => boolean): MemoryTerms | null {
  // A tied model's head is not a node; its seq x vocab output still is memory.
  const { model, shapes } = withTiedHead(modelIn, shapesIn);
  const t: MemoryTerms = { outputs: 0, scores: 0, internal: 0, recurrent: 0, largest: 0 };
  let seen = false;
  for (const c of model.components) {
    const l = layerMemoryTerms(c, shapes, storesScores);
    if (!l) continue;
    seen = true;
    t.outputs += l.outputs;
    t.scores += l.scores;
    t.internal += l.internal;
    t.recurrent += l.recurrent;
    t.largest = Math.max(t.largest, l.outputs, l.scores);
  }
  return seen ? t : null;
}

/** The factors applied to a set of terms: weighted per-sample elements. */
function weighted(t: LayerMemoryTerms & { largest?: number }): number {
  return t.outputs * OUTPUT_K + t.scores * ATTENTION_K + t.internal * INTERNAL_K + t.recurrent * RECURRENT_K + (t.largest ?? 0) * TRANSIENT_K;
}

function activationElemsFor(model: ModelArchitecture, shapes: ShapeMap, attention: AttentionImpl): number | null {
  const t = memoryTermsFor(model, shapes, storesScoresUnder(attention));
  return t == null ? null : weighted(t);
}

/** GB of activations for `elems` per-sample output elements at `batchSize`. One formula, so the inverse cannot drift. */
function activationGbAt(elems: number, batchSize: number): number {
  return (elems * batchSize * ACTIVATION_BYTES_PER_ELEMENT) / 1e9;
}

/**
 * What eager attention adds over SDPA, per sample, weighted: the stored score
 * matrices, and the larger transient when a score matrix is the largest
 * tensor. Zero for a graph with no attention.
 */
function attentionElemsFor(model: ModelArchitecture, shapes: ShapeMap): number {
  const eager = activationElemsFor(model, shapes, 'eager');
  const sdpa = activationElemsFor(model, shapes, 'sdpa');
  return eager == null || sdpa == null ? 0 : Math.max(0, eager - sdpa);
}

/**
 * Eager attention's stored score matrices at `batchSize`, GB: the term the
 * peak carries under `attention: 'eager'` and drops under SDPA or flash. Same
 * arithmetic the peak uses, so the two cannot drift.
 */
export function attentionScoresGbFor(model: ModelArchitecture, batchSize: number): number {
  const shapes = propagateShapes(model).shapes as ShapeMap;
  return activationGbAt(attentionElemsFor(model, shapes), Math.max(1, batchSize));
}

export function activationGbFor(
  model: ModelArchitecture,
  shapes: Map<string, { out?: number[] | null } | undefined>,
  batchSize: number,
  attention: AttentionImpl = DEFAULT_ATTENTION,
): number | null {
  const elems = activationElemsFor(model, shapes as ShapeMap, attention);
  return elems == null ? null : activationGbAt(elems, batchSize);
}

/** Headroom every card check uses: allocator fragmentation and the CUDA context. */
export const FIT_HEADROOM = 1.15;

/**
 * The largest batch that fits a card: the peak arithmetic run backwards.
 *
 * peak(b) = footprintGb + activationPerSampleGb x b, and a card of `gb` holds it
 * when peak(b) x 1.15 <= gb. Solved for b and floored, then nudged against
 * `activationGbAt` when the caller has it, so a batch this returns fits under
 * `buildPlan`'s own check bit for bit and the next one up does not.
 *
 * Null when activations are unknown (the answer would be "any batch", which is
 * the bug the activation term was added to fix) or when the weights and
 * optimizer state alone do not fit (no batch helps). Never 0.
 *
 * The 264 forum posts about reducing memory guess this number by halving the
 * batch until the OOM goes away; every input to the closed form is already on
 * the plan.
 */
export function maxBatchFor(
  f: { footprintGb: number; activationPerSampleGb: number | null; activationGbAt?: (batch: number) => number },
  gb: number,
): number | null {
  const per = f.activationPerSampleGb;
  if (per == null || !(per > 0) || !(gb > 0)) return null;
  const fits = (b: number) => (f.footprintGb + (f.activationGbAt ? f.activationGbAt(b) : per * b)) * FIT_HEADROOM <= gb;
  if (!fits(1)) return null;
  let b = Math.max(1, Math.floor((gb / FIT_HEADROOM - f.footprintGb) / per));
  while (b > 1 && !fits(b)) b--;
  while (fits(b + 1)) b++;
  return b;
}

// ── Splitting a model across cards ───────────────────────────────────────────

export interface DeviceSplit {
  /** 0-based card index. */
  card: number;
  /** Training memory this card carries, GB, before headroom. */
  gb: number;
  firstLayer: string;
  lastLayer: string;
  layers: number;
}

export interface DeviceMap {
  splits: DeviceSplit[];
  /** True when every card holds its range with 1.15x headroom and no layer was left over. */
  fits: boolean;
}

export interface TwoCardSplit extends DeviceMap {
  /** The listed card both halves were sized for, e.g. "A100 (40GB)". */
  gpu: string;
  gbPerCard: number;
}

/**
 * Kahn's order with the component index as the tie-break, so the same graph
 * always cuts in the same place. Nodes left by a cycle are appended, not dropped.
 * (Same algorithm as `autopilot.ts::topologicalOrder`; not imported, because
 * that module would pull the autopilot into the plan bundle.)
 */
function topoOrder(model: ModelArchitecture): MLComponent[] {
  const byId = new Map(model.components.map((c, i) => [c.id, i]));
  const indeg = new Map(model.components.map(c => [c.id, 0]));
  const next = new Map<string, string[]>(model.components.map(c => [c.id, []]));
  for (const e of model.connections ?? []) {
    if (!byId.has(e.from) || !byId.has(e.to)) continue;
    next.get(e.from)!.push(e.to);
    indeg.set(e.to, (indeg.get(e.to) ?? 0) + 1);
  }
  const ready = model.components.filter(c => indeg.get(c.id) === 0).map(c => c.id);
  const seen = new Set<string>();
  const out: MLComponent[] = [];
  while (ready.length) {
    ready.sort((a, b) => byId.get(a)! - byId.get(b)!);
    const id = ready.shift()!;
    if (seen.has(id)) continue;
    seen.add(id);
    out.push(model.components[byId.get(id)!]);
    for (const n of next.get(id) ?? []) {
      const d = indeg.get(n)! - 1;
      indeg.set(n, d);
      if (d === 0) ready.push(n);
    }
  }
  for (const c of model.components) if (!seen.has(c.id)) out.push(c);
  return out;
}

/**
 * A greedy contiguous split of the graph across cards (pipeline parallel, the
 * `device_map` people write by hand when "it would fit on two").
 *
 * Each layer weighs its own training memory: 16 bytes per parameter (fp32
 * weights, gradients, two Adam moments, the same constant as `footprintGb`)
 * plus its share of the activation term at `batchSize` (its own output, the
 * same per-layer sum `activationGbFor` adds up). Layers are walked in
 * topological order and packed onto card 0 until the next one would take it
 * past capacity / 1.15, then onto card 1, and so on, so every card gets one
 * contiguous range and the ranges sum to the plan's peak.
 *
 * Greedy first-fit, not balanced: it answers "can it be cut", and the cut it
 * reports is the first one that works. A layer bigger than one card, or layers
 * left after the last card, make `fits` false; the leftovers stay on the last
 * card so the split still accounts for every byte.
 */
export function deviceMapFor(model: ModelArchitecture, gpus: number[], opts: { batchSize?: number; attention?: AttentionImpl } = {}): DeviceMap {
  const batch = Math.max(1, opts.batchSize ?? 32);
  const attention = opts.attention ?? DEFAULT_ATTENTION;
  const shapes = propagateShapes(model).shapes as ShapeMap;
  const layers = topoOrder(model).filter(c => c.type !== 'input' && c.type !== 'output' && c.type !== 'stickyNote');
  const splits: DeviceSplit[] = [];
  if (!gpus.length || !layers.length) return { splits, fits: false };
  let fits = true;
  let cur: DeviceSplit | null = null;
  const stores = storesScoresUnder(attention);
  // The largest tensor's transient lands on the card that holds its layer.
  let largestId: string | null = null;
  let largest = 0;
  for (const c of layers) {
    const l = layerMemoryTerms(c, shapes, stores);
    if (l && Math.max(l.outputs, l.scores) > largest) { largest = Math.max(l.outputs, l.scores); largestId = c.id; }
  }
  for (const c of layers) {
    const inShape = shapes.get(c.id)?.in ?? undefined;
    const params = estimateLayerParams(c.type, c.params, inShape ?? undefined) ?? 0;
    const l = layerMemoryTerms(c, shapes, stores);
    const elems = l == null ? null : weighted({ ...l, largest: c.id === largestId ? largest : 0 });
    const w = (params * 16 * OPTIMIZER_K) / 1e9 + (elems == null ? 0 : activationGbAt(elems, batch));
    const cap = cur ? gpus[cur.card] / FIT_HEADROOM : 0;
    if (!cur || (cur.gb + w > cap && cur.layers > 0 && cur.card + 1 < gpus.length)) {
      cur = { card: cur ? cur.card + 1 : 0, gb: 0, firstLayer: c.name, lastLayer: c.name, layers: 0 };
      splits.push(cur);
    }
    cur.gb += w;
    cur.lastLayer = c.name;
    cur.layers++;
  }
  for (const sp of splits) if (sp.gb * FIT_HEADROOM > gpus[sp.card]) fits = false;
  return { splits, fits };
}

/**
 * The two-card answer the plan carries: for each listed card size, smallest
 * first, the first size one card of which cannot hold the peak and two of
 * which can. A model that fits the smallest listed card gets null (there is
 * nothing to split), and so does one that two of the largest cannot hold.
 *
 * Note the question is "I have two of these", not "what is the cheapest way
 * to train it": a model that fits one 80 GB card but not one 40 GB card gets
 * the two-A100-40 split, because that is the case the forum posts ask about.
 */
function twoCardSplitFor(model: ModelArchitecture, peakGb: number, params: number, batchSize: number, attention: AttentionImpl): TwoCardSplit | null {
  if (params <= 0) return null;
  const sizes = [...new Set(PREFLIGHT_GPUS.map(g => g.gb))].sort((a, b) => a - b);
  for (const gb of sizes) {
    if (peakGb * FIT_HEADROOM <= gb) return null; // one card of this size already holds it
    if (peakGb * FIT_HEADROOM > 2 * gb) continue;  // two cannot, whatever the cut
    const map = deviceMapFor(model, [gb, gb], { batchSize, attention });
    if (map.fits) {
      const gpu = PREFLIGHT_GPUS.find(g => g.gb === gb)!.name;
      return { gpu, gbPerCard: gb, ...map };
    }
  }
  return null;
}

function factsFor(
  model: ModelArchitecture,
  workload?: { samples: number; source: string },
  run?: TrainPlan,
  attention: AttentionImpl = DEFAULT_ATTENTION,
): Facts {
  const report = buildPreflightReport(model, { workload, plan: run });
  const m = report.metrics;
  const prop = propagateShapes(model);
  const first = model.components.find(c => c.type === 'input');
  const last = [...model.components].reverse().find(c => c.type === 'output');
  const tail = model.components[model.components.length - 1];
  const outputShape = last
    ? shapeOf(prop.shapes.get(last.id)?.in) ?? shapeOf(prop.shapes.get(last.id)?.out)
    : tail ? shapeOf(prop.shapes.get(tail.id)?.out) : null;
  const batchSize = Math.max(1, run?.batchSize ?? 32);
  const footprintGb = (m.trainFootprintBytes * OPTIMIZER_K) / 1e9;
  const attentionGb = m.params > 0 ? activationGbAt(attentionElemsFor(model, prop.shapes as ShapeMap), batchSize) : 0;
  const activationElems = m.params > 0 ? activationElemsFor(model, prop.shapes as ShapeMap, attention) : null;
  const activationGb = activationElems == null ? null : activationGbAt(activationElems, batchSize);
  const peakGb = footprintGb + (activationGb ?? 0);
  // The smallest card the PEAK fits, with the same headroom the card checks
  // use. `fitsGpu` stays the card the caller priced on; this is the sizing answer.
  const smallest = m.params > 0 ? PREFLIGHT_GPUS.find(g => fitsCard(peakGb, m.params, g.gb)) : undefined;
  return {
    name: model.name || 'model',
    layers: m.layers,
    params: m.params,
    footprintGb,
    activationGb,
    activationElems,
    attention,
    attentionGb,
    peakGb,
    estCostUsd: m.params > 0 && m.estTrainSec > 0 ? m.estCostUsd : null,
    estTrainSec: m.params > 0 && m.estTrainSec > 0 ? m.estTrainSec : null,
    samples: workload?.samples ?? 50_000,
    samplesSource: m.samplesAssumed ? null : (workload?.source ?? null),
    epochs: Math.max(1, run?.epochs ?? 10),
    batchSize,
    fitsGpu: m.params > 0 ? m.fitsGpu : null,
    smallestFitGpu: smallest?.name ?? null,
    blockers: report.findings.filter(f => f.severity === 'block').map(findingOf),
    warnings: report.findings.filter(f => f.severity === 'warn').map(findingOf),
    inputShape: first ? shapeOf(prop.shapes.get(first.id)?.out) ?? shapeOf(first.params?.shape) : null,
    outputShape,
    seqLen: tokenSeqLenOf(model),
  };
}

/**
 * Whether the training peak (weights, optimizer state and activations at the
 * plan's batch) fits a given card, with 1.15x headroom for allocator
 * fragmentation. Null when there is nothing to size (no parameters).
 */
function fitsCard(peakGb: number, params: number, gb: number): boolean | null {
  if (params <= 0) return null;
  return peakGb * FIT_HEADROOM <= gb;
}

/**
 * The cheapest listed card a training peak fits with headroom, by the same
 * check `smallestFitGpu` uses. Exported for callers that size a second peak
 * (the LoRA alternative on the Train stage's "Fits on" block) and must not
 * grow a second fit rule.
 */
export function smallestCardFor(peakGb: number, params: number): string | null {
  return PREFLIGHT_GPUS.find(g => fitsCard(peakGb, params, g.gb))?.name ?? null;
}

/** The cheapest listed card whose verdict is `fits`: the upper bound with headroom. */
export function smallestSafeCardFor(peakGb: number, params: number): string | null {
  return PREFLIGHT_GPUS.find(g => fitVerdict(peakGb, params, g.gb) === 'fits')?.name ?? null;
}

/** The verdict as a reader sees it: "fits", "borderline (measure once)", "does not fit". */
export function verdictWord(v: FitVerdict | null): string {
  return v == null ? 'n/a' : v === 'fits' ? 'fits' : v === 'borderline' ? 'borderline' : 'does not fit';
}

const UPPER_BOUND = { multiplier: UPPER_K, coverage: UPPER_COVERAGE, runs: MEMORY_CALIBRATION.upperRuns, multiplier90: MEMORY_CALIBRATION.upperK90 };

/** The upper bound in one clause, for every render. */
export function upperBoundPhrase(plan: Pick<ModelPlan, 'cost'>): string {
  const u = plan.cost.upperBound;
  return `upper bound ~${plan.cost.peakGbUpper.toFixed(1)} GB (the estimate x${u.multiplier}: held out by architecture, ${Math.round(u.coverage * 100)}% of ${u.runs} measured runs of 1 GB+ peaked at or under their own estimate x${u.multiplier})`;
}

const ATTENTION_LABEL: Record<AttentionImpl, string> = { sdpa: 'SDPA', flash: 'flash attention', eager: 'eager' };

/**
 * The attention assumption in words, or '' when it changes nothing (no score
 * matrix worth 0.05 GB). Shared by the assumptions sentence and both renders.
 */
export function attentionPhrase(attention: AttentionImpl, scoresGb: number | null): string {
  if (scoresGb == null || !(scoresGb > 0.05)) return '';
  return attention === 'eager'
    ? `attention: eager, scores stored (${scoresGb.toFixed(1)} GB of the peak)`
    : `attention: ${ATTENTION_LABEL[attention]}, scores not stored; eager would add ${scoresGb.toFixed(1)} GB`;
}

/** The fit, in one sentence: what it was fitted on and how it does held out, both ways. */
export function calibrationSentence(): string {
  const c = MEMORY_CALIBRATION;
  return `Six factors fitted on ${c.fittedRuns} measured runs across ${c.architectures} architectures, out-of-memory runs included, with the attention-score term only where the run stored scores; held out one architecture at a time, the median error is ${c.heldOutMedianPct}% above 1 GB and it flagged ${c.flagged} of the ${c.noFit} times a run did not fit a card; on ${c.afterFitRuns} runs at the edge of a 24 GB card measured after the fit, the median miss is ${c.afterFitMedianPct}%.`;
}

function attentionSentence(attention: AttentionImpl, scoresGb: number): string {
  const p = attentionPhrase(attention, scoresGb);
  return p ? `${p[0].toUpperCase()}${p.slice(1)}. ` : '';
}

/** ", 2048 tokens" after a batch, for a token graph; '' otherwise. Every render says the length it sized. */
function tokensAt(seqLen: number | null | undefined): string {
  return seqLen != null ? `, ${seqLen} tokens` : '';
}

/** The batch the plan was priced and sized at, read back from its own assumptions sentence. */
function batchOf(plan: Pick<ModelPlan, 'cost'>): string {
  const m = /at batch (\d+)/.exec(plan.cost.assumptions);
  return m ? m[1] : '32';
}

function gpuGb(prefix: string, fallback: number): number {
  const hit = PREFLIGHT_GPUS.find(g => g.name.startsWith(prefix));
  return hit ? hit.gb : fallback;
}

function paramSummary(c: MLComponent): string {
  const p = c.params ?? {};
  const keys = ['outChannels', 'outFeatures', 'embedDim', 'numHeads', 'hiddenSize', 'kernelSize', 'shape'];
  const bits: string[] = [];
  for (const k of keys) {
    if (p[k] != null) bits.push(`${k} ${JSON.stringify(p[k])}`);
    if (bits.length === 2) break;
  }
  return bits.length ? ` (${bits.join(', ')})` : '';
}

function byName(model: ModelArchitecture): Map<string, MLComponent> {
  const map = new Map<string, MLComponent>();
  for (const c of model.components) map.set(c.name, c); // last definition wins, same as diff
  return map;
}

function diffFor(head: ModelArchitecture, headFacts: Facts, base: ModelArchitecture): PlanDiff {
  const baseFacts = factsFor(base);
  const d = diffArchitectures(base, head);
  const baseBy = byName(base);
  const headBy = byName(head);

  const lines: string[] = [];
  for (const name of d.layersAdded) {
    const c = headBy.get(name);
    lines.push(`+ ${c?.type ?? 'layer'} ${name}${c ? paramSummary(c) : ''}`);
  }
  for (const name of d.layersRemoved) {
    const c = baseBy.get(name);
    lines.push(`- ${c?.type ?? 'layer'} ${name}`);
  }
  for (const ch of d.layersChanged) {
    if (ch.typeChanged) lines.push(`~ ${ch.name} type ${ch.typeChanged.from} -> ${ch.typeChanged.to}`);
    const before = baseBy.get(ch.name)?.params ?? {};
    const after = headBy.get(ch.name)?.params ?? {};
    for (const key of ch.paramsChanged ?? []) {
      lines.push(`~ ${ch.name}.${key} ${JSON.stringify(before[key])} -> ${JSON.stringify(after[key])}`);
    }
  }
  for (const e of d.connectionsAdded) lines.push(`+ edge ${e}`);
  for (const e of d.connectionsRemoved) lines.push(`- edge ${e}`);

  // Blast radius: everything downstream of a node that was added or changed.
  // Removed nodes have no downstream in the head graph; their effect shows up
  // as changed neighbours or broken shapes, which the blockers already carry.
  const touched = [...d.layersAdded, ...d.layersChanged.map(c => c.name)]
    .map(n => headBy.get(n))
    .filter((c): c is MLComponent => !!c);
  const blastRadius = touched.length
    ? analyzeImpact(head, touched, { includeUpstream: false }).totals.downstream
    : 0;

  const paramsDelta = headFacts.params - baseFacts.params;
  const baseLegal = baseFacts.blockers.length === 0;
  const headLegal = headFacts.blockers.length === 0;

  return {
    base: { name: baseFacts.name, layers: baseFacts.layers, params: baseFacts.params },
    added: d.layersAdded.length,
    removed: d.layersRemoved.length,
    changed: d.layersChanged.length,
    paramsDelta,
    paramsDeltaPct: baseFacts.params > 0 ? (paramsDelta / baseFacts.params) * 100 : null,
    // Same 16 bytes per parameter the pre-flight footprint uses (fp32 weights,
    // grads, two Adam moments). Activations are not in it, on either side.
    memoryDeltaGb: (paramsDelta * 16) / 1e9,
    costDeltaUsd: headFacts.estCostUsd != null && baseFacts.estCostUsd != null
      ? headFacts.estCostUsd - baseFacts.estCostUsd
      : null,
    blastRadius,
    lines,
    legalityChanged: baseLegal && !headLegal ? 'became_illegal' : !baseLegal && headLegal ? 'became_legal' : null,
  };
}

function summaryFor(f: Facts, plan: Pick<ModelPlan, 'cost'>, diff: PlanDiff | null, withheld?: boolean): string {
  const parts = [`${f.name}: ${f.layers} layer${f.layers === 1 ? '' : 's'}, ${fmtParamCount(f.params)} params`];
  if (withheld) {
    parts.push('cannot say whether it runs: the read was incomplete');
    if (f.estCostUsd != null) parts.push(`about ${fmtUsd(f.estCostUsd)} to train if it does`);
  } else if (f.blockers.length) {
    parts.push(`will not run (${f.blockers.length} blocker${f.blockers.length === 1 ? '' : 's'}: ${f.blockers[0].title})`);
    // The number the reader came for. "Quoted", never "saved": we cannot know
    // whether they would have let the run finish. Same verb as preventedSpend.ts.
    if (f.estCostUsd != null) parts.push(`the run it refuses was quoted ${fmtUsd(f.estCostUsd)}`);
  } else {
    parts.push(f.warnings.length ? `will run, ${f.warnings.length} warning${f.warnings.length === 1 ? '' : 's'}` : 'will run');
    const fits = plan.cost.gpuFits;
    const smallest = plan.cost.smallestFitGpu
      ? `${/^[AEIOU]/i.test(plan.cost.smallestFitGpu) ? 'an' : 'a'} ${plan.cost.smallestFitGpu}`
      : fits.T4 ? 'a T4' : fits.A100_40 ? 'an A100 40GB' : fits.H100_80 ? 'an H100 80GB' : null;
    const article = (g: string) => `${/^[AEIOU]/i.test(g) ? 'an' : 'a'} ${g}`;
    const safe = plan.cost.smallestSafeGpu;
    if (smallest && plan.cost.smallestFitGpu && safe !== plan.cost.smallestFitGpu) {
      parts.push(`fits ${smallest} at batch ${batchOf(plan)}, borderline there (measure once; ${safe ? `${article(safe)} holds the upper bound` : 'no listed card holds the upper bound'})`);
    } else if (smallest) parts.push(`fits ${smallest} at batch ${batchOf(plan)}`);
    else if (fits.T4 === false) parts.push('does not fit a single 80GB card');
    if (f.estCostUsd != null) parts.push(`about ${fmtUsd(f.estCostUsd)} to train`);
  }
  if (diff) {
    const delta = diff.paramsDelta === 0 ? 'no param change' : `params ${fmtSigned(diff.paramsDelta)}`;
    parts.push(`vs ${diff.base.name}: ${delta}${diff.legalityChanged === 'became_illegal' ? ', BECAME ILLEGAL' : diff.legalityChanged === 'became_legal' ? ', became legal' : ''}`);
  }
  return parts.join(', ');
}

/**
 * What a caller can send that is not a graph, and what the plan says about it.
 *
 * `buildPlan` is a public boundary (`/api/v1/plan` takes it from anyone, no key),
 * so it has the same contract as the other validators in
 * `untrustedBoundary.test.ts`: never throw, and never answer "will run" about
 * input it could not read. An unreadable payload comes back as a plan whose only
 * content is a blocker naming what was wrong, with `legal: false`, so nothing
 * downstream can mistake it for a design that passed.
 */
export function readGraph(input: unknown): { model: ModelArchitecture } | { blockers: PlanFinding[] } {
  const bad = (title: string, detail?: string): { blockers: PlanFinding[] } => ({ blockers: [{ title, detail, stage: 'preflight' }] });
  if (!input || typeof input !== 'object' || Array.isArray(input)) return bad('Unreadable graph', 'Expected an object with a components array.');
  const g = input as Partial<ModelArchitecture> & Record<string, unknown>;
  if (!Array.isArray(g.components)) return bad('Unreadable graph', 'components must be an array.');
  const ids = new Set<string>();
  for (const c of g.components as unknown[]) {
    if (!c || typeof c !== 'object' || Array.isArray(c)) return bad('Unreadable graph', 'Every component must be an object.');
    const comp = c as Partial<MLComponent> & Record<string, unknown>;
    if (typeof comp.type !== 'string' || !comp.type) return bad('Unreadable graph', `Component ${String(comp.id ?? comp.name ?? '?')} has no type.`);
    if (comp.params != null && (typeof comp.params !== 'object' || Array.isArray(comp.params))) return bad('Unreadable graph', `Component ${String(comp.id ?? comp.name ?? '?')} has params that are not an object.`);
    if (typeof comp.id === 'string') ids.add(comp.id);
    if (comp.type === 'input') {
      const shape = (comp.params as Record<string, unknown> | undefined)?.shape;
      if (Array.isArray(shape) && !shape.every(x => typeof x === 'number' && Number.isInteger(x) && x > 0)) {
        return bad('Input shape is not a list of positive integers', `Got ${JSON.stringify(shape)}.`);
      }
    }
  }
  const conns = Array.isArray(g.connections) ? (g.connections as unknown[]) : [];
  for (const e of conns) {
    if (!e || typeof e !== 'object') return bad('Unreadable graph', 'Every connection must be an object.');
    const edge = e as { from?: unknown; to?: unknown };
    if (typeof edge.from !== 'string' || typeof edge.to !== 'string') return bad('Unreadable graph', 'A connection is missing from/to.');
    if (edge.from === edge.to) return bad('Self-loop', `Connection ${edge.from} -> ${edge.to} points at itself.`);
    if (!ids.has(edge.from) || !ids.has(edge.to)) return bad('Connection to a missing layer', `${edge.from} -> ${edge.to} references a component that does not exist.`);
  }
  const real = (g.components as MLComponent[]).filter(c => c.type !== 'input' && c.type !== 'output' && c.type !== 'stickyNote');
  if (real.length === 0) return bad('Empty graph', 'No layers between input and output; nothing to run.');
  return {
    model: {
      id: typeof g.id === 'string' ? g.id : 'model',
      name: typeof g.name === 'string' ? g.name : 'model',
      components: g.components as MLComponent[],
      connections: conns as ModelArchitecture['connections'],
      ...(g.hyperparams && typeof g.hyperparams === 'object' ? { hyperparams: g.hyperparams as ModelArchitecture['hyperparams'] } : {}),
    },
  };
}

function unreadablePlan(blockers: PlanFinding[]): ModelPlan {
  return {
    version: 1,
    summary: `unreadable: will not run (${blockers[0]?.title ?? 'unreadable graph'})`,
    model: { name: 'unreadable', layers: 0, params: 0, inputShape: null, outputShape: null, fingerprint: '' },
    run: { legal: false, blockers, warnings: [] },
    cost: {
      estCostUsd: null, estTrainSec: null, fitsGpu: null, peakGb: 0, activationGb: null, smallestFitGpu: null,
      peakGbUpper: 0,
      upperBound: UPPER_BOUND,
      gpuVerdict: { T4: null, A100_40: null, H100_80: null },
      smallestSafeGpu: null,
      maxBatchSafe: { T4: null, A100_40: null, H100_80: null },
      shareable: null,
      maxBatch: { T4: null, A100_40: null, H100_80: null },
      twoCardSplit: null,
      attention: DEFAULT_ATTENTION,
      attentionScoresGb: null,
      seqLen: null,
      // Nothing was refused here that we can price: an unreadable payload never
      // became a run with a number on it.
      refusedRunUsd: null,
      gpuFits: { T4: null, A100_40: null, H100_80: null },
      assumptions: 'No estimate: the graph could not be read.',
    },
    diff: null,
    policy: null,
    history: null,
    change: null,
    lora: null,
    edit: null,
  };
}

export function buildPlan(input: unknown, opts: BuildPlanOptions = {}): ModelPlan {
  const read = readGraph(input);
  if ('blockers' in read) return unreadablePlan(read.blockers);
  // An unreadable seqLen is ignored rather than guessed at; the boundaries
  // (`readSeqLen`) refuse it before it gets here.
  const want = opts.seqLen === 'default' ? null : typeof opts.seqLen === 'number' && Number.isInteger(opts.seqLen) && opts.seqLen > 0 ? opts.seqLen : undefined;
  const sized = (m: ModelArchitecture) => (want === undefined ? m : withSeqLen(m, want).model);
  const model = sized(read.model);
  let base: ModelArchitecture | undefined;
  if (opts.base != null) {
    const b = readGraph(opts.base);
    // A base that cannot be read is not a diff; the head still gets its plan.
    base = 'model' in b ? sized(b.model) : undefined;
  }
  try {
    return buildPlanUnchecked(model, base, opts);
  } catch (e) {
    return unreadablePlan([{
      title: 'Could not analyse the graph',
      detail: e instanceof Error ? e.message : String(e),
      stage: 'preflight',
    }]);
  }
}

function buildPlanUnchecked(model: ModelArchitecture, base: ModelArchitecture | undefined, opts: BuildPlanOptions): ModelPlan {
  const attention = readAttention(opts.attention) ?? DEFAULT_ATTENTION;
  const f = factsFor(model, opts.workload, opts.run, attention);
  const gpuFits = {
    T4: fitsCard(f.peakGb, f.params, gpuGb('T4', 16)),
    A100_40: fitsCard(f.peakGb, f.params, gpuGb('A100 (40GB)', 40)),
    H100_80: fitsCard(f.peakGb, f.params, gpuGb('H100', 80)),
  };
  const elems = f.activationElems;
  const batchFacts = {
    footprintGb: f.footprintGb,
    activationPerSampleGb: elems == null ? null : activationGbAt(elems, 1),
    activationGbAt: elems == null ? undefined : (b: number) => activationGbAt(elems, b),
  };
  const maxBatch = f.params > 0
    ? {
      T4: maxBatchFor(batchFacts, gpuGb('T4', 16)),
      A100_40: maxBatchFor(batchFacts, gpuGb('A100 (40GB)', 40)),
      H100_80: maxBatchFor(batchFacts, gpuGb('H100', 80)),
    }
    : { T4: null, A100_40: null, H100_80: null };
  const peakGbUpper = f.params > 0 ? upperPeakGb(f.peakGb) : 0;
  const gpuVerdict = {
    T4: fitVerdict(f.peakGb, f.params, gpuGb('T4', 16)),
    A100_40: fitVerdict(f.peakGb, f.params, gpuGb('A100 (40GB)', 40)),
    H100_80: fitVerdict(f.peakGb, f.params, gpuGb('H100', 80)),
  };
  // The batch the UPPER bound fits at: both terms scaled by U, so the floor
  // (1 GB, under any listed card) never decides it.
  const safeFacts = {
    footprintGb: f.footprintGb * UPPER_K,
    activationPerSampleGb: elems == null ? null : activationGbAt(elems, 1) * UPPER_K,
    activationGbAt: elems == null ? undefined : (b: number) => activationGbAt(elems, b) * UPPER_K,
  };
  const maxBatchSafe = f.params > 0
    ? {
      T4: maxBatchFor(safeFacts, gpuGb('T4', 16)),
      A100_40: maxBatchFor(safeFacts, gpuGb('A100 (40GB)', 40)),
      H100_80: maxBatchFor(safeFacts, gpuGb('H100', 80)),
    }
    : { T4: null, A100_40: null, H100_80: null };
  const cost: ModelPlan['cost'] = {
    estCostUsd: f.estCostUsd,
    estTrainSec: f.estTrainSec,
    // Filled in below, once policy findings have had their say: a graph that
    // passes pre-flight and fails a house rule is refused just the same.
    refusedRunUsd: null,
    fitsGpu: f.fitsGpu,
    gpuFits,
    peakGb: f.peakGb,
    peakGbUpper,
    upperBound: UPPER_BOUND,
    gpuVerdict,
    smallestSafeGpu: f.params > 0 ? smallestSafeCardFor(f.peakGb, f.params) : null,
    maxBatchSafe,
    shareable: f.params > 0 ? shareableFor(peakGbUpper) : null,
    activationGb: f.activationGb,
    smallestFitGpu: f.smallestFitGpu,
    maxBatch,
    twoCardSplit: twoCardSplitFor(model, f.peakGb, f.params, f.batchSize, attention),
    attention,
    attentionScoresGb: f.activationGb == null ? null : f.attentionGb,
    seqLen: f.seqLen,
    // Written from what was actually priced, never typed alongside it: the
    // sentence used to say "50,000 samples (assumed)" unconditionally, so a
    // plan priced over 40 million rows would have carried a footnote about a
    // workload it did not use.
    assumptions:
      `Cost is a roofline estimate on the priced GPU for ${f.epochs} epochs at batch ${f.batchSize}${tokensAt(f.seqLen)} over `
      + `${f.samples.toLocaleString()} samples`
      + (f.samplesSource ? ` (from "${f.samplesSource}")` : ' (assumed; no dataset attached)')
      + (f.activationGb != null
        ? `. GPU fit is the training peak at batch ${f.batchSize}${tokensAt(f.seqLen)}, AdamW with bf16 autocast: weights, gradients and optimizer state (${f.footprintGb.toFixed(2)} GB, ${OPTIMIZER_K} x 16 bytes per parameter) plus activations (${f.activationGb.toFixed(1)} GB: every layer's output, the intermediates inside each layer, recurrent gate states and the largest tensor's backward copy${attention === 'eager' && f.attentionGb > 0.05 ? `, and ${f.attentionGb.toFixed(1)} GB of attention scores eager attention stores for backward` : ''}), with 1.15x headroom. ${attentionSentence(attention, f.attentionGb)}${calibrationSentence()}`
        : '. GPU fit is fp32 weights plus gradients plus two Adam moments (16 bytes per parameter) with 1.15x headroom; no shape propagated, so activations are not included.'),
  };
  const diff = base ? diffFor(model, f, base) : null;

  // Policy findings are the organisation's lines, kept apart from the
  // pre-flight ones by `stage: 'policy'` but counted the same way: a policy
  // blocker makes the plan not legal, which is what a red check means.
  const read = opts.policy != null ? readPolicy(opts.policy) : null;
  let policy: ModelPlan['policy'] = null;
  if (read) {
    const pf = policyFindings(read.policy, read.problems, model, f, gpuFits);
    f.blockers = [...f.blockers, ...pf.blockers];
    f.warnings = [...f.warnings, ...pf.warnings];
    policy = { applied: true, violations: pf.blockers.length + pf.warnings.length };
  } else if (opts.policy != null) {
    policy = { applied: false, violations: 0 };
  }
  // The change spec, read after policy so its gate sees the same base verdict
  // a reviewer would: a base that a house rule refuses is not a base anything
  // can be approved on. Its findings carry `stage: 'change'` and count the
  // same way policy lines do.
  let change: ModelPlan['change'] = null;
  let lora: LoraTargets | null = f.params > 0 ? loraTargetsFor(model) : null;
  if (opts.spec != null) {
    const readSpec = readChangeSpec(opts.spec);
    if (!readSpec) {
      f.warnings = [...f.warnings, { title: 'change: unreadable spec (expected an object)', stage: 'change' }];
    } else {
      const withheld = opts.incompleteRead && typeof opts.incompleteRead.reason === 'string';
      lora ??= loraTargetsFor(model);
      change = evaluateChangeSpec(model, readSpec.spec, readSpec.problems, {
        lora,
        baseFingerprint: architectureHashFromJson(model) ?? '',
        baseLegal: withheld ? null : f.blockers.length === 0,
        trainingPeak: adapter => trainingPeakFor({ params: f.params, peakGb: f.peakGb, activationGb: f.activationGb, lora }, adapter),
        params: f.params,
        estCostUsd: f.estCostUsd,
        batchSize: f.batchSize,
        seqLen: f.seqLen,
      });
      f.blockers = [...f.blockers, ...change.gate.blockers];
      f.warnings = [...f.warnings, ...change.gate.warnings];
    }
  }

  // Edits that run and are wrong. Diff-shaped like the change set: they need
  // the thing the edit started from, and say nothing about a graph alone.
  let edit: ModelPlan['edit'] = null;
  {
    const checked: Array<'graph' | 'config'> = [];
    const found: EditFinding[] = [];
    if (base) { checked.push('graph'); found.push(...checkGraphEdit(base, model)); }
    if (opts.config != null && opts.baseConfig != null && typeof opts.config === 'object' && typeof opts.baseConfig === 'object') {
      checked.push('config');
      found.push(...checkConfigEdit(opts.baseConfig, opts.config));
    }
    if (checked.length) {
      edit = { checked, findings: found };
      for (const x of found) {
        const pf: PlanFinding = { title: `edit: ${x.title}`, detail: x.detail, stage: 'edit', rule: x.rule };
        if (x.severity === 'block') f.blockers = [...f.blockers, pf];
        else f.warnings = [...f.warnings, pf];
      }
    }
  }

  // After policy and the change gate, because either refuses the run as surely
  // as a shape blocker does. Withheld verdicts get nothing: we did not refuse
  // that run, we declined to judge it.
  cost.refusedRunUsd = f.blockers.length > 0 ? f.estCostUsd : null;

  const history = Array.isArray(opts.history) && opts.history.length
    ? { rows: opts.history.slice(0, 20) }
    : null;

  // An incomplete graph cannot support a verdict of any kind: a layer the read
  // could not open might be the norm a policy requires, just as easily as it
  // might be the shape that made a blocker fire.
  const incomplete = opts.incompleteRead && typeof opts.incompleteRead.reason === 'string'
    ? { reason: opts.incompleteRead.reason }
    : null;

  const plan: ModelPlan = {
    version: 1,
    summary: '',
    model: {
      name: f.name,
      layers: f.layers,
      params: f.params,
      inputShape: f.inputShape,
      outputShape: f.outputShape,
      fingerprint: architectureHashFromJson(model) ?? '',
    },
    run: incomplete
      ? { legal: null, blockers: f.blockers, warnings: f.warnings, withheld: incomplete.reason }
      : { legal: f.blockers.length === 0, blockers: f.blockers, warnings: f.warnings },
    cost,
    diff,
    policy,
    history,
    change,
    lora: f.params > 0 ? lora : null,
    edit,
  };
  plan.summary = summaryFor(f, plan, diff, Boolean(incomplete));
  return plan;
}

/**
 * The one line a frontier model reading the diff cannot write, because it is
 * not in the diff: what this exact structure did the last time this
 * organisation trained it. Shape is fixed:
 *   Last time this structure trained here: valAcc 0.72, $0.40, 2026-08-21
 * Cost and duration appear only when the ledger has them; the metric and the
 * date always do.
 */
export function historySentence(r: PlanHistoryRow): string {
  const value = String(Number(r.value.toFixed(4)));
  const bits = [`${r.metric} ${value}`];
  if (r.epochs != null) bits.push(`${r.epochs} epochs`);
  if (r.estCostUsd != null) bits.push(fmtUsd(r.estCostUsd));
  if (r.wallSec != null) bits.push(fmtDuration(r.wallSec));
  bits.push(r.at.slice(0, 10));
  return `Last time this structure trained here: ${bits.join(', ')}`;
}

/**
 * The gate in one sentence: "ok · est train mem 23.1 GB (LoRA r=16) · int8
 * weights 0.6 GB · serving fits". Every number is one the estimates carry, so
 * the sentence cannot say more than the report does.
 */
export function changeGateSentence(ch: ChangeReport): string {
  const e = ch.estimates;
  const bits: string[] = [ch.gate.ok ? 'ok' : `REFUSED (${ch.gate.blockers.length} blocker${ch.gate.blockers.length === 1 ? '' : 's'})`];
  if (e.trainMemGb != null) bits.push(`est train mem ${(e.trainMemGb * CHANGE_HEADROOM).toFixed(1)} GB ${workloadPhrase(e.batchSize, e.seqLen)}${ch.spec.adapter ? ` (${fmtParamCount(e.trainableParams)} trainable)` : ''}`);
  if (e.weightBytes != null) bits.push(`${ch.spec.quant?.precision ?? 'fp16'} weights ${(e.weightBytes / 1e9).toFixed(2)} GB`);
  if (e.servingFits != null) bits.push(e.servingFits ? 'serving fits' : 'serving does NOT fit');
  if (ch.gate.warnings.length) bits.push(`${ch.gate.warnings.length} warning${ch.gate.warnings.length === 1 ? '' : 's'}`);
  return bits.join(' · ');
}

/** The two fixed-width lines the text plan carries for a change spec. */
function changeLines(ch: ChangeReport): string[] {
  return [
    `  change    ${describeChangeSpec(ch.spec)}   spec ${ch.specId}`,
    `  gate      ${changeGateSentence(ch)}`,
  ];
}

// ── LoRA targets ─────────────────────────────────────────────────────────────

export type LoraRole = 'q_proj' | 'k_proj' | 'v_proj' | 'o_proj' | 'gate' | 'up' | 'down' | 'fc' | 'head' | 'other';

export interface LoraModule {
  /** Graph layer name plus the projection, e.g. "attn.q_proj"; the layer's own name for a plain Linear. */
  name: string;
  /** The suffix PEFT matches in `target_modules`. */
  module: string;
  /** The graph component this module lives in. */
  layer: string;
  type: string;
  role: LoraRole;
  inFeatures: number;
  outFeatures: number;
  /** The base weight (plus bias where the estimator counts one). */
  params: number;
  /** Trainable parameters a rank-r adapter adds: r x (in + out). */
  lora: { r8: number; r16: number };
}

export interface LoraPreset {
  /** What to pass as PEFT `target_modules`. */
  targetModules: string[];
  modules: number;
  loraParams: { r8: number; r16: number };
  /** loraParams as a percent of the base model's parameters. */
  pctOfBase: { r8: number; r16: number };
}

export interface LoraTargets {
  baseParams: number;
  modules: LoraModule[];
  byRole: Partial<Record<LoraRole, { count: number; params: number }>>;
  presets: {
    /** q, k, v, o projections. */
    attention: LoraPreset;
    /** Every Linear except the output head. */
    allLinear: LoraPreset;
  };
  /** Weight-carrying layers whose projections this does not decompose (MoE experts, MLA, convs, ...). */
  uncovered: Array<{ name: string; type: string; params: number }>;
}

/** Composite attention types whose four projections are D -> D (the estimator's 4 d^2 [+ 4 d]). */
const MHA_TYPES = new Set(['attention', 'selfAttention', 'multiHeadAttention', 'crossModalAttention', 'crossAttention', 'coAttention', 'linearAttention', 'localAttention', 'causalAttention', 'windowAttention']);
/** Of those, the ones `estimateLayerParams` counts with biases. */
const MHA_BIASED = new Set(['attention', 'selfAttention', 'multiHeadAttention', 'crossModalAttention', 'crossAttention', 'coAttention', 'linearAttention', 'localAttention']);

function roleFromName(leaf: string): LoraRole {
  const n = leaf.toLowerCase();
  if (/(^|_)(q_proj|query|wq|q)$/.test(n)) return 'q_proj';
  if (/(^|_)(k_proj|key|wk|k)$/.test(n)) return 'k_proj';
  if (/(^|_)(v_proj|value|wv|v)$/.test(n)) return 'v_proj';
  if (/(^|_)(o_proj|out_proj|wo|attn_out)$/.test(n)) return 'o_proj';
  if (/gate/.test(n)) return 'gate';
  if (/(^|_)up(_proj)?$/.test(n)) return 'up';
  if (/(^|_)down(_proj)?$/.test(n)) return 'down';
  if (/(lm_)?head|classifier|logits/.test(n)) return 'head';
  if (/fc|mlp|ffn|dense|proj|linear/.test(n)) return 'fc';
  return 'other';
}

/**
 * Which modules a LoRA can sit on, and what each one adds.
 *
 * 147 of the forum posts behind this ask some form of "which target_modules";
 * the answer is a list of Linear layers and two numbers per layer, all of which
 * the graph has. A plain `linear` is listed under its own name, with its role
 * read from that name and a Linear feeding the output node read as the head.
 * Composite types are opened into the projections their parameter count is
 * made of, with the conventional PEFT names: attention into q/k/v/o (GQA with
 * its narrower k and v), `feedForward` into fc1/fc2, `swiglu` and `geglu` into
 * gate/up/down, `transformerBlock` into both. Anything else that carries
 * weights is listed in `uncovered` with its count rather than guessed at.
 *
 * The module names in a preset are the names a Hugging Face Llama-style
 * checkpoint uses for those projections; a checkpoint that fuses them (GPT-2's
 * `c_attn`) needs its own names, which is why every module also carries the
 * graph layer it came from.
 */
export function loraTargetsFor(model: ModelArchitecture, shapesIn?: ShapeMap): LoraTargets {
  const shapes = shapesIn ?? (propagateShapes(model).shapes as ShapeMap);
  const modules: LoraModule[] = [];
  const uncovered: LoraTargets['uncovered'] = [];
  const feedsOutput = new Set(
    (model.connections ?? [])
      .filter(e => model.components.find(c => c.id === e.to)?.type === 'output')
      .map(e => e.from),
  );
  let baseParams = 0;
  const add = (c: MLComponent, module: string, role: LoraRole, inF: number, outF: number, bias: boolean, own = false) => {
    if (!(inF > 0 && outF > 0)) return;
    modules.push({
      name: own ? c.name : `${c.name}.${module}`, module, layer: c.name, type: c.type, role,
      inFeatures: inF, outFeatures: outF, params: inF * outF + (bias ? outF : 0),
      lora: { r8: 8 * (inF + outF), r16: 16 * (inF + outF) },
    });
  };
  const n = (v: unknown, d = 0): number => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : d);
  for (const c of topoOrder(model)) {
    if (c.type === 'input' || c.type === 'output' || c.type === 'stickyNote') continue;
    const p = (c.params ?? {}) as Record<string, unknown>;
    const inShape = shapes.get(c.id)?.in ?? undefined;
    const lastDim = inShape && inShape.length ? inShape[inShape.length - 1] : 0;
    const total = estimateLayerParams(c.type, c.params, inShape ?? undefined) ?? 0;
    baseParams += total;
    const before = modules.length;
    const t = c.type as string;
    if (p.tied === true) continue;
    if (t === 'linear') {
      const leaf = (c.name || c.id).split('.').pop() || c.id;
      let role = roleFromName(leaf);
      if ((role === 'fc' || role === 'other') && feedsOutput.has(c.id)) role = 'head';
      add(c, leaf, role, n(p.inFeatures, lastDim), n(p.outFeatures), p.bias !== false, true);
    } else if (t === 'lmHead') {
      add(c, (c.name || 'lm_head').split('.').pop() || 'lm_head', 'head', n(p.inFeatures ?? p.hiddenSize ?? p.embedDim, lastDim), n(p.vocabSize ?? p.numEmbeddings), p.bias === true, true);
    } else if (MHA_TYPES.has(t)) {
      const d = n(p.embedDim ?? p.hiddenDim, t === 'causalAttention' ? 512 : t === 'windowAttention' ? 96 : 0);
      const b = MHA_BIASED.has(t);
      for (const r of ['q_proj', 'k_proj', 'v_proj', 'o_proj'] as const) add(c, r, r, d, d, b);
    } else if (t === 'groupedQueryAttention') {
      const D = n(p.embedDim, 4096);
      const H = n(p.numHeads, 32);
      const Hkv = n(p.numKVHeads, H);
      const hd = n(p.headDim, H > 0 ? Math.floor(D / H) : 128);
      add(c, 'q_proj', 'q_proj', D, H * hd, false);
      add(c, 'k_proj', 'k_proj', D, Hkv * hd, false);
      add(c, 'v_proj', 'v_proj', D, Hkv * hd, false);
      add(c, 'o_proj', 'o_proj', H * hd, D, false);
    } else if (t === 'feedForward') {
      const d = n(p.hiddenDim ?? p.embedDim);
      const ff = n(p.ffDim, d * 4);
      add(c, 'fc1', 'fc', d, ff, true);
      add(c, 'fc2', 'fc', ff, d, true);
    } else if (t === 'swiglu' || t === 'geglu') {
      const D = t === 'swiglu' ? n(p.embedDim ?? p.inFeatures, 4096) : n(p.dim, 512);
      const I = t === 'swiglu' ? n(p.intermediateSize ?? p.hiddenFeatures ?? p.ffDim, Math.round(D * 8 / 3)) : n(p.hiddenDim, D * 4);
      add(c, 'gate_proj', 'gate', D, I, false);
      add(c, 'up_proj', 'up', D, I, false);
      add(c, 'down_proj', 'down', I, D, false);
    } else if (t === 'transformerBlock') {
      const d = n(p.embedDim ?? p.hiddenDim ?? p.dModel);
      const ff = n(p.ffDim ?? p.dFf, d * 4);
      for (const r of ['q_proj', 'k_proj', 'v_proj', 'o_proj'] as const) add(c, r, r, d, d, true);
      add(c, 'fc1', 'fc', d, ff, true);
      add(c, 'fc2', 'fc', ff, d, true);
    }
    // Weights this did not open into modules: listed, never guessed.
    if (modules.length === before && total > 0 && !/norm|embed|positional|rope|alibi|layerScale|prelu|dyt/i.test(t)) {
      uncovered.push({ name: c.name, type: t, params: total });
    }
  }
  const byRole: LoraTargets['byRole'] = {};
  for (const m of modules) {
    const r = (byRole[m.role] ??= { count: 0, params: 0 });
    r.count++;
    r.params += m.params;
  }
  const preset = (pick: (m: LoraModule) => boolean): LoraPreset => {
    const ms = modules.filter(pick);
    const r8 = ms.reduce((a, m) => a + m.lora.r8, 0);
    const r16 = ms.reduce((a, m) => a + m.lora.r16, 0);
    const pct = (x: number) => (baseParams > 0 ? (x / baseParams) * 100 : 0);
    return {
      targetModules: [...new Set(ms.map(m => m.module))],
      modules: ms.length,
      loraParams: { r8, r16 },
      pctOfBase: { r8: pct(r8), r16: pct(r16) },
    };
  };
  const ATTN = new Set<LoraRole>(['q_proj', 'k_proj', 'v_proj', 'o_proj']);
  return {
    baseParams,
    modules,
    byRole,
    presets: {
      attention: preset(m => ATTN.has(m.role)),
      allLinear: preset(m => m.role !== 'head'),
    },
    uncovered,
  };
}

// ── Training peak under an adapter: ONE function ─────────────────────────────

/** What a training peak is sized from: the plan's full fine-tune numbers and its LoRA targets. */
export interface PeakInputs {
  params: number;
  /** The full fine-tune training peak (`cost.peakGb`), GB, before headroom. */
  peakGb: number;
  /** Activations at the plan's batch, GB; null when no shape propagated. */
  activationGb: number | null;
  lora: LoraTargets | null;
}

/** The plan's own numbers, in the shape `trainingPeakFor` reads. */
export function peakInputsOf(plan: Pick<ModelPlan, 'model' | 'cost' | 'lora'>): PeakInputs {
  return { params: plan.model.params, peakGb: plan.cost.peakGb, activationGb: plan.cost.activationGb, lora: plan.lora };
}

/**
 * Adapter parameters at rank `rank`: r x (in + out) summed over the modules the
 * targets name, or over PEFT's all-linear (every Linear but the head) when no
 * target is given, "all-linear" is given, or none of them names a module the
 * graph has. The fallback is the larger set on purpose: an unmatched name is a
 * naming difference far more often than an adapter on nothing.
 */
export function adapterParamsFor(lora: LoraTargets, rank: number, targets: string[] = []): number {
  const want = targets.map(t => t.toLowerCase()).filter(t => t && t !== 'all-linear' && t !== 'all_linear');
  const pick = (m: LoraModule) => want.some(t => m.module.toLowerCase() === t || m.role === t || m.name.toLowerCase().endsWith(`.${t}`));
  const named = want.length ? lora.modules.filter(pick) : [];
  const modules = named.length ? named : lora.modules.filter(m => m.role !== 'head');
  return modules.reduce((a, m) => a + (m.lora.r8 / 8) * rank, 0);
}

/**
 * The training peak, full fine-tune or adapter, GB before headroom. Every
 * path that prints a training number under LoRA reads it here: `rightsize`,
 * the `--lora` change record and the TrainingHandoffPanel. They used to call
 * two estimators and disagree by 1.8x on the same job (Qwen2.5-1.5B, LoRA r=16,
 * batch 8, 512 tokens: 6.8 GB here, 3.4 GB from costEstimator, whose activation
 * term reads ~0 on a graph converted from a Hugging Face config).
 *
 * From first principles, under an adapter:
 *   - the frozen base is held once in bf16: 2 bytes per parameter (0.5 under
 *     QLoRA's NF4), with no gradient and no optimizer state;
 *   - the adapters carry weights, gradients and AdamW state, the same
 *     OPTIMIZER_K x 16 bytes per parameter the full peak uses;
 *   - activations are the full fine-tune's, unchanged: the backward pass to the
 *     adapters still runs through every frozen layer, so what each layer saved
 *     for backward is still saved.
 * Without an adapter it is the plan's own peak, so the two cannot drift.
 */
export function trainingPeakFor(
  p: PeakInputs,
  adapter: { peft: string; rank: number; targets?: string[] } | null,
): { trainableParams: number; peakGb: number } | null {
  if (!(p.params > 0)) return null;
  if (!adapter) return { trainableParams: p.params, peakGb: p.peakGb };
  if (!p.lora) return null;
  const adapterParams = adapterParamsFor(p.lora, adapter.rank, adapter.targets ?? []);
  if (!(adapterParams > 0)) return null;
  const baseBytesPerParam = adapter.peft === 'qlora' ? 0.5 : 2;
  const peakGb = (p.activationGb ?? 0) + (p.params * baseBytesPerParam) / 1e9 + (adapterParams * 16 * OPTIMIZER_K) / 1e9;
  return { trainableParams: Math.round(adapterParams), peakGb };
}

/** The `--lora-targets` block: one line per preset, then per role. Plain text, no colour. */
export function renderLoraText(lora: LoraTargets): string {
  const pct = (x: number) => (x < 0.01 ? '<0.01%' : `${x.toFixed(2)}%`);
  const L: string[] = [];
  L.push(`LoRA targets   base ${fmtParamCount(lora.baseParams)} params, ${lora.modules.length} linear module${lora.modules.length === 1 ? '' : 's'}`);
  const row = (label: string, pr: LoraPreset) => {
    L.push(`  ${label.padEnd(11)}  r=8 +${fmtParamCount(pr.loraParams.r8)} (${pct(pr.pctOfBase.r8)})  r=16 +${fmtParamCount(pr.loraParams.r16)} (${pct(pr.pctOfBase.r16)})  over ${pr.modules} module${pr.modules === 1 ? '' : 's'}`);
    L.push(`  ${''.padEnd(11)}  target_modules=${JSON.stringify(pr.targetModules)}`);
  };
  row('attention', lora.presets.attention);
  row('all-linear', lora.presets.allLinear);
  const roles = Object.entries(lora.byRole) as Array<[LoraRole, { count: number; params: number }]>;
  if (roles.length) L.push(`  by role      ${roles.map(([r, v]) => `${r} ${v.count}`).join(' · ')}`);
  if (lora.uncovered.length) {
    const sum = lora.uncovered.reduce((a, u) => a + u.params, 0);
    L.push(`  not opened   ${lora.uncovered.length} layer${lora.uncovered.length === 1 ? '' : 's'} (${fmtParamCount(sum)} params): ${[...new Set(lora.uncovered.map(u => u.type))].join(', ')}`);
  }
  L.push('  r x (in + out) per module; the head is excluded from all-linear, as PEFT does.');
  return L.join('\n');
}

// ── Renderers ────────────────────────────────────────────────────────────────

const MAX_LIST = 3;

function yesNo(v: boolean | null): string {
  return v == null ? 'n/a' : v ? 'yes' : 'no';
}

function clip<T>(items: T[], render: (t: T) => string): string[] {
  const out = items.slice(0, MAX_LIST).map(render);
  if (items.length > MAX_LIST) out.push(`  ... ${items.length - MAX_LIST} more`);
  return out;
}

/** "T4 12 · A100 40GB 64 · H100 80GB 140 (est.)", or null when no card has an answer. */
function maxBatchLine(plan: Pick<ModelPlan, 'cost'>): string | null {
  const mb = plan.cost.maxBatch;
  if (!mb || (mb.T4 == null && mb.A100_40 == null && mb.H100_80 == null)) return null;
  const v = (x: number | null) => (x == null ? 'n/a' : x.toLocaleString('en-US'));
  return `T4 ${v(mb.T4)} · A100 40GB ${v(mb.A100_40)} · H100 80GB ${v(mb.H100_80)} (est.)`;
}

/** The same three cards at the upper bound, or null when it says nothing new. */
function safeBatchLine(plan: Pick<ModelPlan, 'cost'>): string | null {
  const mb = plan.cost.maxBatchSafe;
  if (!mb || (mb.T4 == null && mb.A100_40 == null && mb.H100_80 == null)) return null;
  const v = (x: number | null) => (x == null ? 'n/a' : x.toLocaleString('en-US'));
  return `T4 ${v(mb.T4)} · A100 40GB ${v(mb.A100_40)} · H100 80GB ${v(mb.H100_80)} (upper bound fits)`;
}

/**
 * One card's answer, as every render prints it: "yes" when the upper bound
 * fits, "BORDERLINE" when only the point estimate does, "no" otherwise. Read
 * from `gpuVerdict`; a plan from before the verdict existed falls back to the
 * boolean.
 */
function fitWord(plan: Pick<ModelPlan, 'cost'>, k: 'T4' | 'A100_40' | 'H100_80'): string {
  const v = plan.cost.gpuVerdict?.[k];
  if (v === undefined) return yesNo(plan.cost.gpuFits[k]);
  return v == null ? 'n/a' : v === 'fits' ? 'yes' : v === 'borderline' ? 'BORDERLINE' : 'no';
}

function fitsRow(plan: Pick<ModelPlan, 'cost'>): string {
  return `T4 16GB ${fitWord(plan, 'T4')} · A100 40GB ${fitWord(plan, 'A100_40')} · H100 80GB ${fitWord(plan, 'H100_80')}`;
}

/** "borderline on A100 40GB: ..." when any listed card is borderline, else null. */
export function borderlineSentence(plan: Pick<ModelPlan, 'cost'>): string | null {
  const v = plan.cost.gpuVerdict;
  if (!v) return null;
  const names: Record<string, string> = { T4: 'T4 16GB', A100_40: 'A100 40GB', H100_80: 'H100 80GB' };
  const cards = (Object.keys(names) as Array<keyof typeof v>).filter(k => v[k] === 'borderline').map(k => names[k]);
  if (!cards.length) return null;
  return `borderline on ${cards.join(', ')}: the point estimate fits, the upper bound with 1.15x headroom does not. Measure once (one step at this batch) before reserving.`;
}

/** "3 x T4 · 5 x A100 40GB ... · MIG A100-40 3g.20gb, H100 3g.40gb (memory only)" or null. */
export function shareLine(plan: Pick<ModelPlan, 'cost'>): string | null {
  const s = plan.cost.shareable;
  if (!s) return null;
  const pick = ['T4 (16GB)', 'A100 (40GB)', 'H100 (80GB)'];
  const cards = s.cards.filter(c => pick.includes(c.gpu)).map(c => `${c.copies} on ${c.gpu.replace(/ \((\d+GB)\)/, ' $1')}`);
  const mig = [s.mig.A100_40 ? `A100-40 ${s.mig.A100_40}` : null, s.mig.A100_80 ? `A100-80 ${s.mig.A100_80}` : null, s.mig.H100_80 ? `H100 ${s.mig.H100_80}` : null].filter(Boolean);
  return `${s.perCopyGb.toFixed(1)} GB a copy: ${cards.join(' · ')}${mig.length ? `; smallest MIG slice ${mig.join(', ')}` : '; no MIG slice holds it'} (memory only)`;
}

/** "2 x A100 (40GB): card 1 wte..fc5 (12 layers, 31.0 GB) · card 2 ..." or null. */
function splitLine(plan: Pick<ModelPlan, 'cost'>): string | null {
  const s = plan.cost.twoCardSplit;
  if (!s) return null;
  const part = (x: DeviceSplit) => `card ${x.card + 1} ${x.firstLayer}..${x.lastLayer} (${x.layers} layer${x.layers === 1 ? '' : 's'}, ${x.gb.toFixed(1)} GB)`;
  return `2 x ${s.gpu} at batch ${batchOf(plan)}: ${s.splits.map(part).join(' · ')} (est.)`;
}

/** Fixed-width, under 25 lines, shaped like a terraform plan. */
export function renderPlanText(plan: ModelPlan): string {
  const L: string[] = [];
  const m = plan.model;
  L.push(`Plan: ${m.name}   ${m.layers} layers · ${fmtParamCount(m.params)} params · fingerprint ${m.fingerprint || 'n/a'}`);
  L.push(`  shape     ${fmtShape(m.inputShape)} -> ${fmtShape(m.outputShape)}`);
  L.push(
    plan.run.legal == null
      ? `  will run  CANNOT SAY (${plan.run.withheld ?? 'the read was incomplete'})`
      : plan.run.legal
        ? `  will run  yes (${plan.run.blockers.length} blockers, ${plan.run.warnings.length} warnings)`
        : `  will run  NO  (${plan.run.blockers.length} blocker${plan.run.blockers.length === 1 ? '' : 's'})`,
  );
  // The fit is weights + gradients + two Adam moments, nothing else. On a real
  // training script at batch 128 x 2048 the plan said "A10G 24GB" for 27 of 28
  // runs whose measured peak was 22 to 66 GB, so the line says what it counts
  // until an activation model is calibrated on those rows.
  L.push(`  fits      ${fitsRow(plan)}   (peak ~${plan.cost.peakGb.toFixed(1)} GB at batch ${batchOf(plan)}${tokensAt(plan.cost.seqLen)}${plan.cost.activationGb == null ? ', activations unknown' : ', est.'})`);
  if (plan.cost.peakGbUpper > 0) L.push(`  upper     ${upperBoundPhrase(plan).slice('upper bound '.length)}`);
  const bl = borderlineSentence(plan);
  if (bl) L.push(`  measure   ${bl}`);
  const share = shareLine(plan);
  if (share) L.push(`  share     ${share}`);
  const att = attentionPhrase(plan.cost.attention, plan.cost.attentionScoresGb);
  if (att) L.push(`  attention ${att.slice('attention: '.length)}`);
  const mbLine = maxBatchLine(plan);
  if (mbLine) L.push(`  max batch ${mbLine}`);
  const sbLine = safeBatchLine(plan);
  if (sbLine) L.push(`  safe batch ${sbLine}`);
  const split = splitLine(plan);
  if (split) L.push(`  split     ${split}`);
  L.push(
    plan.cost.estCostUsd != null
      ? `  train     ~${fmtUsd(plan.cost.estCostUsd)} / ${fmtDuration(plan.cost.estTrainSec)} on ${plan.cost.fitsGpu ?? 'the priced GPU'}   (10 epochs, batch 32, 50k samples assumed)`
      : '  train     cost not estimable',
  );
  if (plan.run.blockers.length) {
    L.push('  blockers');
    L.push(...clip(plan.run.blockers, b => `    ! ${b.title}`));
  }
  if (plan.run.warnings.length) {
    L.push('  warnings');
    L.push(...clip(plan.run.warnings, w => `    - ${w.title}`));
  }
  if (plan.policy?.applied) {
    L.push(`  policy    ${plan.policy.violations === 0 ? 'all lines pass' : `${plan.policy.violations} line${plan.policy.violations === 1 ? '' : 's'} violated (listed above)`}`);
  }
  if (plan.history?.rows.length) {
    const more = plan.history.rows.length - 1;
    L.push(`  history   ${historySentence(plan.history.rows[0])}${more > 0 ? ` (+${more} earlier)` : ''}`);
  }
  if (plan.change) {
    L.push(...changeLines(plan.change));
  }
  const d = plan.diff;
  if (d) {
    L.push(`Changes vs ${d.base.name}:`);
    const pct = d.paramsDeltaPct == null ? '' : ` (${d.paramsDeltaPct >= 0 ? '+' : ''}${d.paramsDeltaPct.toFixed(0)}%)`;
    const mem = d.memoryDeltaGb == null ? '' : `   memory ${d.memoryDeltaGb >= 0 ? '+' : '-'}${Math.abs(d.memoryDeltaGb).toFixed(2)} GB`;
    const cost = d.costDeltaUsd == null ? '' : `   cost ${fmtSignedUsd(d.costDeltaUsd)}`;
    L.push(`  +${d.added} -${d.removed} ~${d.changed}   params ${fmtSigned(d.paramsDelta)}${pct}${mem}${cost}   blast radius ${d.blastRadius} layer${d.blastRadius === 1 ? '' : 's'}`);
    L.push(...clip(d.lines, l => `  ${l}`));
    if (d.legalityChanged === 'became_illegal') L.push('  LEGALITY  base ran, this does not');
    if (d.legalityChanged === 'became_legal') L.push('  LEGALITY  base did not run, this does');
  }
  if (plan.edit?.findings.length) {
    L.push(`Edits that run and are wrong (${plan.edit.checked.join(' + ')}):`);
    L.push(...clip(plan.edit.findings, x => `  ${x.severity === 'block' ? '!' : '-'} ${x.rule}: ${x.title}`));
  }
  return L.join('\n');
}

/** Markdown for a PR comment or a share page. */
export function renderPlanMarkdown(plan: ModelPlan): string {
  const m = plan.model;
  const d = plan.diff;
  const L: string[] = [];
  L.push(`**${plan.summary}**`, '');
  L.push('| | |', '|---|---|');
  L.push(`| Layers / params | ${m.layers} / ${fmtParamCount(m.params)}${d ? ` (${fmtSigned(d.paramsDelta)}${d.paramsDeltaPct == null ? '' : `, ${d.paramsDeltaPct >= 0 ? '+' : ''}${d.paramsDeltaPct.toFixed(0)}%`})` : ''} |`);
  L.push(`| Shape | \`${fmtShape(m.inputShape)}\` -> \`${fmtShape(m.outputShape)}\` |`);
  L.push(`| Will it run | ${
    plan.run.legal == null
      ? `**cannot say**: ${plan.run.withheld ?? 'the read was incomplete'}`
      : plan.run.legal
        ? `yes, ${plan.run.warnings.length} warning${plan.run.warnings.length === 1 ? '' : 's'}`
        : `**no**, ${plan.run.blockers.length} blocker${plan.run.blockers.length === 1 ? '' : 's'}`
  }${plan.run.legal == null ? '' : d?.legalityChanged === 'became_illegal' ? ' (**base ran, this does not**)' : d?.legalityChanged === 'became_legal' ? ' (base did not run, this does)' : ''} |`);
  L.push(`| GPU fit | T4 ${fitWord(plan, 'T4')} · A100 40GB ${fitWord(plan, 'A100_40')} · H100 80GB ${fitWord(plan, 'H100_80')}${d?.memoryDeltaGb != null ? ` (memory ${d.memoryDeltaGb >= 0 ? '+' : '-'}${Math.abs(d.memoryDeltaGb).toFixed(2)} GB)` : ''}, peak ~${plan.cost.peakGb.toFixed(1)} GB at batch ${batchOf(plan)}${tokensAt(plan.cost.seqLen)}${plan.cost.activationGb == null ? ' (activations unknown)' : ' (est.)'} |`);
  if (plan.cost.peakGbUpper > 0) L.push(`| Upper bound | ${upperBoundPhrase(plan).slice('upper bound '.length)} |`);
  const blm = borderlineSentence(plan);
  if (blm) L.push(`| **Borderline** | ${blm.slice(blm.indexOf(': ') + 2)} (${blm.slice('borderline on '.length, blm.indexOf(': '))}) |`);
  const shm = shareLine(plan);
  if (shm) L.push(`| Shareable | ${shm} |`);
  const att = attentionPhrase(plan.cost.attention, plan.cost.attentionScoresGb);
  if (att) L.push(`| Attention | ${att.slice('attention: '.length)} |`);
  const mb = maxBatchLine(plan);
  if (mb) L.push(`| Max batch | ${mb} |`);
  const sb = safeBatchLine(plan);
  if (sb) L.push(`| Safe batch | ${sb} |`);
  const sp = splitLine(plan);
  if (sp) L.push(`| Two-card split | ${sp} |`);
  L.push(`| Est. training | ${plan.cost.estCostUsd != null ? `~${fmtUsd(plan.cost.estCostUsd)} / ${fmtDuration(plan.cost.estTrainSec)} on ${plan.cost.fitsGpu ?? 'the priced GPU'}` : 'not estimable'}${d?.costDeltaUsd != null ? ` (${fmtSignedUsd(d.costDeltaUsd)})` : ''} |`);
  if (d) L.push(`| Blast radius | ${d.blastRadius} downstream layer${d.blastRadius === 1 ? '' : 's'} from ${d.added + d.changed} touched |`);
  L.push('');
  if (plan.run.blockers.length) {
    // Labelled for what they are: on an incomplete read these are things the
    // reader saw, not things it established, and calling them blockers would
    // reintroduce the verdict the plan just declined to give.
    L.push(plan.run.legal == null
      ? '**Findings from an incomplete read** (unverified: a layer this read could not open may explain, or cause, any of them)'
      : '**Blockers**');
    // An edit finding's detail is printed once, in its own section below.
    for (const b of plan.run.blockers.slice(0, 6)) L.push(`- ${b.title}${b.detail && b.stage !== 'edit' ? `: ${b.detail}` : ''}${b.fix ? ` Fix: ${b.fix}` : ''}`);
    if (plan.run.blockers.length > 6) L.push(`- and ${plan.run.blockers.length - 6} more`);
    L.push('');
  }
  if (plan.run.warnings.length) {
    L.push('**Warnings**');
    for (const w of plan.run.warnings.slice(0, 6)) L.push(`- ${w.title}${w.detail && w.stage !== 'edit' ? `: ${w.detail}` : ''}`);
    if (plan.run.warnings.length > 6) L.push(`- and ${plan.run.warnings.length - 6} more`);
    L.push('');
  }
  if (plan.policy?.applied) {
    L.push('**Policy**');
    const lines = [...plan.run.blockers, ...plan.run.warnings].filter(x => x.stage === 'policy');
    if (lines.length === 0) L.push('- every policy line passes');
    for (const x of lines.slice(0, 8)) L.push(`- ${x.title}${x.detail ? ` (\`${x.detail}\`)` : ''}`);
    L.push('');
  }
  if (plan.history?.rows.length) {
    const more = plan.history.rows.length - 1;
    L.push(`${historySentence(plan.history.rows[0])}${more > 0 ? ` (+${more} earlier run${more === 1 ? '' : 's'} on this structure)` : ''}`);
    L.push('');
  }
  if (plan.change) {
    const ch = plan.change;
    L.push(`**Change** (spec \`${ch.specId}\` on base \`${ch.baseFingerprint || 'n/a'}\`)`);
    L.push(`- ${describeChangeSpec(ch.spec)}`);
    L.push(`- gate: ${changeGateSentence(ch)}`);
    for (const x of [...ch.gate.blockers, ...ch.gate.warnings].slice(0, 8)) L.push(`- ${x.title}${x.detail ? ` (\`${x.detail}\`)` : ''}`);
    L.push('');
  }
  if (plan.edit?.findings.length) {
    L.push(renderEditFindingsMarkdown(plan.edit.findings, `**Edits that run and are wrong** (${plan.edit.checked.join(' + ')} compared with the base; nothing here raises an error)`));
    L.push('');
  }
  if (d && d.lines.length) {
    L.push(`**Changes vs ${d.base.name}** (+${d.added} -${d.removed} ~${d.changed})`);
    L.push('```');
    L.push(...d.lines.slice(0, 12));
    if (d.lines.length > 12) L.push(`... ${d.lines.length - 12} more`);
    L.push('```', '');
  }
  L.push(`<sub>${plan.cost.assumptions}</sub>`);
  return L.join('\n');
}
