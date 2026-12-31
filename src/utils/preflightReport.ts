/**
 * preflightReport — the "is this model ready to train?" report.
 *
 * Consolidates the checks that are otherwise scattered across the advisor,
 * shape inference, and the size estimators into ONE decisive artifact: a
 * readiness score, a verdict, and a flat list of findings graded
 * pass / info / warn / block. This is the pre-flight cockpit: everything you
 * want to know BEFORE spending GPU money.
 *
 * Pure + synchronous (no LLM, no network), so it can run live and gate the
 * training handoff. Reuses existing engines rather than re-deriving anything.
 */
import type { ModelArchitecture } from '@/types';
import { runAdvisorRules } from './architectureAdvisor';
import { FLOW_DEPENDENT_SHAPE_KINDS, downstreamOfInferredEdges, propagateShapes, type ShapeIssue } from './shapeInference';

/** Concrete, deterministic guidance per shape-issue kind. Shown as the "→ fix"
 *  line in the Pre-flight card so the user gets a real instruction even for
 *  issues that have no one-click auto-fix (e.g. elementwise merge mismatches). */
function shapeFixHint(s: ShapeIssue): string | undefined {
  const both = Array.isArray(s.actual) ? s.actual.join('×') : s.actual;
  switch (s.kind) {
    case 'no-input-shape':
      return 'Click the input layer and set its shape, e.g. [3, 224, 224] for images or [features] for tabular.';
    case 'merge-shape-mismatch':
      return `Both inputs to this ${s.componentType} must have the same shape (${both ?? 'they differ'}). Insert a Linear/reshape on the mismatched branch so the dimensions line up, or fix the upstream layer that changed the size.`;
    case 'linear-in-mismatch':
      return 'Set this layer\'s inFeatures to match the upstream output size (or use the Apply fix).';
    case 'norm-width-mismatch':
      return 'Size this norm to the width it receives (the upstream output size), or use the Apply fix.';
    case 'head-dim-divisibility':
      return 'embedDim must be divisible by numHeads. Pick a numHeads that divides embedDim (or use the Apply fix).';
    case 'gqa-head-divisibility':
      return 'numHeads must be divisible by numKVHeads. Adjust one so it divides evenly (or use the Apply fix).';
    case 'invalid-output-shape':
      return 'This layer produces a non-positive dimension. Check its kernel/stride/padding or out-features so the output stays positive.';
    case 'graph-cycle':
      return 'Remove the connection that feeds a later layer back into an earlier one. A recurrent step belongs inside one layer (LSTM, GRU), not as an edge.';
    case 'compute-error':
      return 'This layer\'s parameters are inconsistent and the shape cannot be computed. Open it and check the values.';
    default:
      return undefined;
  }
}
import { estimateLayerParams, fmtParams } from './paramEstimator';
import { estimateLayerFlops, fmtFlops, fmtBytes } from './flopsEstimator';
import { gpuById, rooflineTime } from './hardwareSpecs';
import { GPU_CATALOG } from './trainCost';
import { findMissingParams } from './requiredParams';
import {
  trainingMemoryFor,
  fewestShardedCards,
  shardedEstimates,
  flopsBreakdown,
  CUDA_CONTEXT_SOURCE,
  SHARDING_SOURCE,
  DEFAULT_OPTIMIZER,
  DEFAULT_PRECISION,
  type FlopsBreakdown,
  type ShardedEstimate,
  type TrainOptimizer,
  type TrainPrecision,
} from './trainingMemory';

/** One input modality the user's data provides (multimodal = several). */
export interface InputDataSpec {
  shape?: number[];        // e.g. [3,224,224] for images, [13] for tabular
  name?: string;           // optional label ("image", "text", …)
}

/** What the user knows about their training data, so we can check the model
 *  against it (the deepest pre-flight check: will this even fit my data?).
 *  `inputs` is the multimodal form (one entry per model input); `inputShape`
 *  is the legacy single-input field, kept in sync as inputs[0] for back-compat. */
/**
 * A training-set size somebody actually stated, and the words they stated it in.
 *
 * Pre-flight has always been able to use a real sample count, but only from a
 * dropped CSV: with no file it assumed 50,000 rows and said so. That default is
 * a teaching set, and it is why every price this product has ever printed was a
 * price for homework. A sentence that says "40M transactions" is a statement
 * about the workload as surely as a CSV is, and this is the type that carries
 * it, with its source substring, so the cost finding can quote where the number
 * came from instead of asserting it.
 */
export interface WorkloadReading {
  samples: number;
  /** Verbatim slice of whatever stated it, e.g. "40M transactions". */
  source: string;
}

export interface DataSpec {
  inputs?: InputDataSpec[]; // per-input shapes (multimodal)
  inputShape?: number[];    // legacy single-input shape = inputs[0]?.shape
  numClasses?: number;      // target classes / regression = 1 (dataset-level)
  classCounts?: number[];   // per-class counts (for imbalance), optional
  samples?: number;         // training examples (dataset-level)
  source?: 'manual' | 'csv';
}

/** Normalize either form to an array of input shapes (drops empty entries). */
export function dataSpecInputShapes(d?: DataSpec): number[][] {
  if (d?.inputs && d.inputs.length) return d.inputs.map(i => i.shape ?? []);
  if (d?.inputShape && d.inputShape.length) return [d.inputShape];
  return [];
}

export type PreflightSeverity = 'pass' | 'info' | 'warn' | 'block';
export type PreflightCategory = 'structure' | 'shapes' | 'data' | 'size' | 'hardware' | 'training';

export interface PreflightFinding {
  id: string;
  /**
   * The catalogue rule that fired, where one did.
   *
   * `id` is per-instance (`adv-<rule>-<components>`), which is the right key
   * for dedupe and the wrong one for a link: the reader wants the rule, and
   * `public/r/<ruleId>` is its page. Absent on findings this file raises
   * itself (cost, GPU fit, the data contract), which have no page.
   */
  ruleId?: string;
  category: PreflightCategory;
  severity: PreflightSeverity;
  title: string;
  detail: string;
  fix?: string;
  affectedIds?: string[];
}

/**
 * Training memory as three numbers with their provenance, replacing the old
 * `params x 16 B x 1.3` (which ignored batch, precision and activations).
 * `trainingMemory.ts` replays one step; see it for what is counted.
 */
export interface PreflightMemory {
  batchSize: number;
  precision: TrainPrecision;
  optimizer: TrainOptimizer;
  /** Weights + gradients + optimizer state, GB. */
  modelStatesGb: number;
  /** Activation-side bytes live at the peak, at the planned batch, GB. */
  activationsGb: number;
  /** Fixed CUDA context, GB, outside every allocator count. */
  overheadGb: number;
  /** Allocator peak (states live at the peak + activations), GB. */
  peakGb: number;
  /** What a card must hold: max(peak x 1.15, peak + overhead), GB. */
  needGb: number;
  peakAt: 'forward' | 'loss' | 'backward' | 'optimizer-step';
  peakLayer: string | null;
  activationsKnown: boolean;
  /** Model-state GB per card under ZeRO-2 / ZeRO-3 (FSDP) for 2, 4 and 8 cards. */
  sharded: ShardedEstimate[];
  /** The fewest cards of the largest offered size ZeRO-3 fits on, when one card does not hold it. */
  shardedFit: { gpus: number; gpu: string; perCardGb: number } | null;
  /** One sentence per assumption, for the title attribute and the agent. */
  assumptions: string;
}

/** Headroom on every card check: allocator fragmentation. The plan's `FIT_HEADROOM`, kept equal by a test. */
export const PREFLIGHT_FIT_HEADROOM = 1.15;

export interface PreflightMetrics {
  layers: number;          // non-IO components
  params: number;          // trainable parameter estimate
  flops: number;           // forward MACs estimate (multiply-accumulates, batch 1)
  /** The FLOP counts with their convention stated: MACs, forward FLOPs (x2), training FLOPs (x3 of forward). */
  flopsDetail?: FlopsBreakdown;
  /** Training memory: model states, activations at the planned batch, overhead, and the peak. */
  memory?: PreflightMemory;
  /** Every offered card the peak fits, cheapest first. */
  fitsCards?: string[];
  /**
   * The compute half of the cost line, labelled: training FLOPs over the run,
   * the card's dense bf16 peak, and the utilisation assumed (not measured).
   */
  compute?: { trainFlops: number; peakTflops: number; assumedMfu: number; computeSec: number };
  weightBytes: number;     // params * 4 (fp32)
  trainFootprintBytes: number; // weights + grads + Adam moments (~params * 16)
  /**
   * The GPU the cost is PRICED on: the plan's card, or the A10G default. Despite
   * the name it is not a fit verdict and never was; read `gpuFits` for that.
   * Kept under this name because every consumer (the plan, Autopilot, the
   * check API's `gpu`) already reads it as "the priced card".
   */
  fitsGpu: string | null;
  /** Whether the training footprint fits the priced card. Null with no params. */
  gpuFits?: boolean | null;
  /** The smallest offered card that fits, or null when none does (needs sharding). */
  smallestFitGpu?: string | null;
  estTrainSec: number;     // rough wall-clock to train (A10G, 10 epochs, batch 32)
  estCostUsd: number;      // rough $ for that run
  samplesAssumed: boolean; // true when sample count was a default, not from data
  /** The sample count the estimate used (a default when `samplesAssumed`). */
  samples?: number;
  epochs?: number;
  batchSize?: number;
  /** True when epochs or batch size came from the 10 / 32 default, not a plan. */
  planAssumed?: boolean;
}

export interface PreflightReport {
  score: number;                 // 0-100
  verdict: 'ready' | 'caution' | 'not-ready';
  findings: PreflightFinding[];
  metrics: PreflightMetrics;
  counts: { block: number; warn: number; info: number; pass: number };
}

// Common training GPUs. Rates are read from trainCost.ts::GPU_CATALOG, the one
// price table (until 2026-11-30 this was a hand copy that kept the pre-December
// rates after the catalogue moved); physics come from hardwareSpecs via
// `hwId`. `speed` is retained for back-compat but the step-time model below
// uses the roofline instead.
export interface GpuOption { name: string; gb: number; hourly: number; speed: number; hwId: string }
export const PREFLIGHT_GPUS: GpuOption[] = [
  { name: 'T4 (16GB)',     gb: 16,  hourly: GPU_CATALOG['T4'].hourlyUsd, speed: 0.55, hwId: 't4' },
  { name: 'L4 (24GB)',     gb: 24,  hourly: GPU_CATALOG['L4'].hourlyUsd, speed: 0.80, hwId: 'l4' },
  { name: 'A10G (24GB)',   gb: 24,  hourly: GPU_CATALOG['A10G'].hourlyUsd, speed: 1.00, hwId: 'a10g' },
  { name: 'L40S (48GB)',   gb: 48,  hourly: GPU_CATALOG['L40S'].hourlyUsd, speed: 2.50, hwId: 'l40s' },
  { name: 'A100 (40GB)',   gb: 40,  hourly: GPU_CATALOG['A100-40GB'].hourlyUsd, speed: 2.20, hwId: 'a100-40g' },
  { name: 'A100 (80GB)',   gb: 80,  hourly: GPU_CATALOG['A100-80GB'].hourlyUsd, speed: 2.40, hwId: 'a100-80g' },
  { name: 'H100 (80GB)',   gb: 80,  hourly: GPU_CATALOG['H100'].hourlyUsd, speed: 4.50, hwId: 'h100-sxm' },
];

export interface TrainPlan {
  gpu?: string;
  epochs?: number;
  batchSize?: number;
  /** Optimizer the memory is sized for; AdamW when absent. */
  optimizer?: TrainOptimizer;
  /** Precision the memory is sized for; bf16 mixed (fp32 weights, autocast) when absent. */
  precision?: TrainPrecision;
}

/** The utilisation the cost line assumes, stated wherever the line is printed. Not a measurement. */
export const ASSUMED_MFU = 0.35;

// ── Input modality (drives which "Your data" detectors make sense) ───────────
// Mirrors the heuristic in deployScriptGenerator.ts::detectModality, kept here
// so the pre-flight data row can adapt to what the model actually consumes
// instead of always offering CSV + image.
export type InputModality = 'vision' | 'nlp' | 'audio' | 'tabular';

/** Infer the modality of a single input node from its shape alone. */
export function modalityFromShape(shape: number[] | undefined): InputModality {
  if (!shape || shape.length === 0) return 'tabular';
  if (shape.length >= 3) return 'vision';           // [C,H,W] / [C,D,H,W]
  if (shape.length === 1 && shape[0] > 256) return 'audio'; // long 1-D signal
  return 'tabular';                                  // short vector (or tokens)
}

/** Infer the model's dominant input modality from layer types + input shape. */
export function detectInputModality(model: ModelArchitecture): InputModality {
  const types = new Set(model.components.map(c => c.type as string));
  const input = model.components.find(c => c.type === 'input');
  const shape = (input?.params?.shape as number[] | undefined) ?? [];
  if (types.has('embedding') || types.has('embeddingBag')) return 'nlp';
  if ((types.has('transformerBlock') || types.has('multiHeadAttention') || types.has('causalAttention') || types.has('attention'))
      && !types.has('conv2d')) return 'nlp';
  if (types.has('melSpectrogram') || types.has('audioConv') || types.has('mfcc')) return 'audio';
  if (types.has('conv1d') && shape.length === 1 && (shape[0] ?? 0) > 256) return 'audio';
  if (types.has('conv2d') || types.has('conv3d') || shape.length >= 3) return 'vision';
  return modalityFromShape(shape);
}

function categoryForAdvisor(cat: string): PreflightCategory {
  if (cat === 'structure') return 'structure';
  if (cat === 'performance') return 'training';
  return 'training'; // ordering / pattern are training-quality concerns
}

export function buildPreflightReport(
  model: ModelArchitecture,
  opts?: { dataSpec?: DataSpec; plan?: TrainPlan; workload?: WorkloadReading },
): PreflightReport {
  const findings: PreflightFinding[] = [];
  const comps = model.components.filter(c => c.type !== 'stickyNote');
  const realLayers = comps.filter(c => c.type !== 'input' && c.type !== 'output');

  // ── Shapes (correctness) ─────────────────────────────────────────────────
  const { shapes, issues: shapeIssues } = propagateShapes(model);
  // The same hold-back `lintModelGraph` applies: downstream of an edge the
  // importer or the tracer inferred, a propagated shape is a claim about an op
  // nobody drew, and refusing on it refuses models that just ran (Karpathy's
  // GPT baseline: 8 blockers on `ve_gate`, which reads x[..., :32] through a
  // slice the graph has no node for). A graph the two verifiers grade
  // differently is the worse bug, because /check and lint would disagree.
  const unreliableFlow = downstreamOfInferredEdges(model);
  for (const s of shapeIssues) {
    if (FLOW_DEPENDENT_SHAPE_KINDS.has(s.kind) && unreliableFlow.has(s.componentName ?? '')) continue;
    findings.push({
      id: `shape-${s.kind}-${s.componentId}`,
      // `kind` is the stable rule id the lint engine and lib/ruleProvenance.ts
      // both key on; the `id` above bakes in a component and cannot join.
      ruleId: s.kind,
      category: s.kind === 'no-input-shape' ? 'data' : 'shapes',
      // A shape that can't compute means the model literally won't run.
      severity: 'block',
      title: s.kind === 'no-input-shape' ? 'Input shape not set' : `Shape problem: ${s.componentType}`,
      detail: s.message,
      // Concrete guidance per issue kind, so even when there's no one-click fix
      // the user knows exactly what to change (not just "Fix with AI").
      fix: shapeFixHint(s),
      affectedIds: [s.componentId],
    });
  }

  // ── Structure / training-quality (advisor) ───────────────────────────────
  const accepted = model.acceptedAdvisorRules ?? [];
  const advisorIssues = runAdvisorRules(model).filter(i => !accepted.includes(i.ruleId));
  for (const a of advisorIssues) {
    findings.push({
      id: `adv-${a.id}`,
      ruleId: a.ruleId,
      category: categoryForAdvisor(a.category),
      severity: a.severity === 'error' ? 'block' : a.severity === 'warning' ? 'warn' : 'info',
      title: a.title,
      detail: a.message,
      fix: a.suggestion,
      affectedIds: a.affectedIds,
    });
  }

  // ── Layers missing a parameter they cannot run without ───────────────────
  // Nobody reported this before. Pre-flight checked shapes, cost, GPU fit and
  // the data contract; the `param-range` guardrail only inspects what the AGENT
  // proposes. So a Linear sitting on the canvas with no outFeatures, dragged in
  // by hand or arriving from an import, passed every check and then failed at
  // run time. The scan lived in a panel with no entry point outside the command
  // bar, which is the same as not existing.
  const missingParams = findMissingParams(comps);
  if (missingParams.length) {
    const first = missingParams[0];
    const others = missingParams.length - 1;
    const alsoText = others > 0
      ? ` ${others} other layer${others !== 1 ? 's' : ''} ${others !== 1 ? 'are' : 'is'} incomplete too.`
      : '';
    findings.push({
      id: 'structure-missing-params',
      category: 'structure',
      severity: 'block',
      title: missingParams.length === 1
        ? `"${first.componentName}" is missing ${first.params.join(', ')}`
        : `${missingParams.length} layers are missing required parameters`,
      detail: `"${first.componentName}" (${first.componentType}) has no value for `
        + `${first.params.join(', ')}.${alsoText} A layer without these cannot be built, `
        + 'so the run fails at construction rather than part way through.',
      fix: 'Select the layer and fill the empty fields in the inspector.',
      affectedIds: missingParams.map(m => m.componentId),
    });
  }

  // ── Data alignment ───────────────────────────────────────────────────────
  const inputComp = comps.find(c => c.type === 'input');
  const outputComp = comps.find(c => c.type === 'output');
  if (!inputComp) {
    findings.push({ id: 'data-no-input', category: 'data', severity: 'block',
      title: 'No Input node', detail: 'Add an Input layer so the model knows the shape of your data.',
      fix: 'Drag an Input from the I/O section and set its shape to your data.' });
  }
  if (inputComp && !outputComp) {
    findings.push({ id: 'data-no-output', category: 'data', severity: 'warn',
      title: 'No Output node', detail: 'The trainer will not know where the forward pass terminates.',
      fix: 'Connect the last layer to an Output node.' });
  }

  // ── Data alignment (model vs. the user's actual data) ────────────────────
  const dataSpec = opts?.dataSpec;
  if (dataSpec) {
    // Per-input alignment: pair each model Input node with the user's declared
    // data shape for that input (by order). Multimodal = several inputs.
    const inputComps = comps.filter(c => c.type === 'input');
    const specShapes = dataSpecInputShapes(dataSpec);
    const multi = inputComps.length > 1 || specShapes.length > 1;
    inputComps.forEach((ic, i) => {
      const modelInShape = ic.params?.shape as number[] | undefined;
      const dataShape = specShapes[i];
      if (!dataShape || !dataShape.length || !modelInShape || !modelInShape.length) return;
      const tag = multi ? ` (input ${i + 1}${ic.name ? ` "${ic.name}"` : ''})` : '';
      if (modelInShape.join('x') !== dataShape.join('x')) {
        findings.push({ id: `data-input-mismatch-${i}`, category: 'data', severity: 'block',
          title: `Input shape does not match your data${tag}`,
          detail: `The model's Input is [${modelInShape.join(', ')}] but your data is [${dataShape.join(', ')}].`,
          fix: `Set the Input shape to [${dataShape.join(', ')}].`,
          affectedIds: [ic.id] });
      } else {
        findings.push({ id: `data-input-ok-${i}`, category: 'data', severity: 'pass',
          title: `Input matches your data${tag}`, detail: `Input shape [${modelInShape.join(', ')}] lines up with your data.` });
      }
    });

    if (dataSpec.numClasses && dataSpec.numClasses > 0) {
      const outInShape = outputComp ? (shapes.get(outputComp.id)?.in as number[] | null) : null;
      const outDim = outInShape && outInShape.length ? outInShape[outInShape.length - 1] : undefined;
      if (outDim != null) {
        if (outDim !== dataSpec.numClasses) {
          findings.push({ id: 'data-output-mismatch', category: 'data', severity: 'block',
            title: 'Output size does not match your target',
            detail: `The model outputs ${outDim} value${outDim !== 1 ? 's' : ''} but your data has ${dataSpec.numClasses} class${dataSpec.numClasses !== 1 ? 'es' : ''}.`,
            fix: `Make the final layer output ${dataSpec.numClasses}.`,
            affectedIds: outputComp ? [outputComp.id] : undefined });
        } else {
          findings.push({ id: 'data-output-ok', category: 'data', severity: 'pass',
            title: 'Output matches your target', detail: `Final output of ${outDim} matches ${dataSpec.numClasses} class${dataSpec.numClasses !== 1 ? 'es' : ''}.` });
        }
      }
    }

    if (dataSpec.classCounts && dataSpec.classCounts.length > 1) {
      const positive = dataSpec.classCounts.filter(x => x > 0);
      const mx = Math.max(...positive), mn = Math.min(...positive);
      if (mn > 0 && mx / mn >= 10) {
        findings.push({ id: 'data-imbalance', category: 'data', severity: 'warn',
          title: 'Class imbalance', detail: `The most vs. least frequent class is about ${Math.round(mx / mn)}:1. Plain accuracy will be misleading.`,
          fix: 'Use class weights, resampling, or a balanced loss (e.g. focal loss).' });
      }
    }
  }

  // ── Size + budget ────────────────────────────────────────────────────────
  let params = 0, flops = 0;
  for (const c of realLayers) {
    const inShape = shapes.get(c.id)?.in as number[] | undefined;
    params += estimateLayerParams(c.type, c.params, inShape) ?? 0;
    const outShape = shapes.get(c.id)?.out as number[] | undefined;
    flops += estimateLayerFlops(c.type, c.params, inShape ?? [], outShape ?? []) ?? 0;
  }
  const weightBytes = params * 4;
  // Weights + grads + Adam's two moment buffers, all fp32: ~16 bytes / param.
  // Kept as it was: the plan's calibrated six-term peak (`modelPlan.ts`) reads
  // this field as its optimizer term, and that fit was measured against it.
  const trainFootprintBytes = params * 16;

  // ── Training plan (GPU + epochs + batch drive fit and cost) ──────────────
  const gpu = PREFLIGHT_GPUS.find(g => g.name === opts?.plan?.gpu) ?? PREFLIGHT_GPUS[2]; // default A10G
  const epochs = Math.max(1, opts?.plan?.epochs ?? 10);
  const batch = Math.max(1, opts?.plan?.batchSize ?? 32);
  const planAssumed = opts?.plan?.epochs == null || opts?.plan?.batchSize == null;

  // ── Memory: replay one step at the planned batch and precision ───────────
  // The fit used to be `params x 16 B x 1.3`, which never saw the batch. On
  // the 203 measured runs behind /memory-calibration.html it flagged 21 of 131
  // did-not-fit card checks; the replay flags 111 (scripts/memory-calibration/
  // liveness-compare.ts). A card holds the job when it holds the larger of the
  // peak with fragmentation headroom and the peak plus the CUDA context.
  const precision = opts?.plan?.precision ?? DEFAULT_PRECISION;
  const optimizer = opts?.plan?.optimizer ?? DEFAULT_OPTIMIZER;
  const tm = trainingMemoryFor(model, { batchSize: batch, precision, optimizer }, shapes as Parameters<typeof trainingMemoryFor>[2]);
  const needGb = Math.max(tm.peakGb * PREFLIGHT_FIT_HEADROOM, tm.totalGb);
  const fitsCards = params > 0 ? PREFLIGHT_GPUS.filter(g => needGb <= g.gb).map(g => g.name) : [];
  const smallestFit = params > 0 ? PREFLIGHT_GPUS.find(g => needGb <= g.gb) ?? null : null;
  const gpuFits: boolean | null = params > 0 ? needGb <= gpu.gb : null;
  const largestCard = PREFLIGHT_GPUS.reduce((a, g) => (g.gb > a.gb ? g : a), PREFLIGHT_GPUS[0]);
  const zero3 = params > 0 && !smallestFit ? fewestShardedCards(tm, largestCard.gb, PREFLIGHT_FIT_HEADROOM) : null;
  const precisionWord = precision === 'bf16-mixed' ? 'bf16 mixed precision' : precision === 'fp16-mixed' ? 'fp16 mixed precision' : precision === 'bf16' ? 'pure bf16' : 'fp32';
  const optimizerWord = optimizer === 'adamw' ? 'AdamW' : optimizer === 'adam' ? 'Adam' : optimizer === 'sgd-momentum' ? 'SGD with momentum' : 'SGD';
  const memAssumptions = `Batch ${batch}${planAssumed ? ' (assumed)' : ''}, ${precisionWord}, ${optimizerWord} (${tm.modelStates.bytesPerParam} B per parameter), fused attention, cross-entropy loss. `
    + 'Activations are the tensors each layer keeps for backward, replayed over the step and taken at the peak, not summed. '
    + `${CUDA_CONTEXT_SOURCE}. Arithmetic on the graph, not a measurement.`;
  const memory: PreflightMemory = {
    batchSize: batch,
    precision,
    optimizer,
    modelStatesGb: tm.modelStatesGb,
    activationsGb: tm.activationsGb,
    overheadGb: tm.overheadGb,
    peakGb: tm.peakGb,
    needGb,
    peakAt: tm.peakAt,
    peakLayer: tm.peakLayer,
    activationsKnown: tm.activationsKnown,
    sharded: params > 0 ? shardedEstimates(tm) : [],
    shardedFit: zero3 ? { gpus: zero3.gpus, gpu: largestCard.name, perCardGb: zero3.perCardGb } : null,
    assumptions: memAssumptions,
  };
  const g1 = (v: number) => v.toFixed(v < 1 ? 2 : 1);
  const threeNumbers = `model states ${g1(tm.modelStatesGb)} GB, activations ${tm.activationsKnown ? `${g1(tm.activationsGb)} GB at batch ${batch}` : 'unknown (no shape propagated)'}, CUDA context ${g1(tm.overheadGb)} GB`;

  // Hardware fit on the SELECTED gpu.
  if (params > 0) {
    if (gpuFits) {
      findings.push({ id: 'hw-fit', category: 'hardware', severity: 'pass',
        title: `Fits a ${gpu.name}`,
        detail: `Peak about ${g1(tm.totalGb)} GB: ${threeNumbers}.` });
    } else {
      // Which of the three is the one that does not fit, said out loud: a
      // single "does not fit" hides whether batch or optimizer is the lever.
      const statesAlone = tm.modelStatesGb * PREFLIGHT_FIT_HEADROOM > gpu.gb;
      const lever = statesAlone
        ? 'Model states alone exceed the card, so no batch size helps.'
        : `Activations at batch ${batch} are what push it over; a smaller batch or activation checkpointing lowers that term.`;
      const shard = zero3
        ? ` Sharded with ZeRO-3 / FSDP it needs about ${g1(zero3.perCardGb)} GB per card on ${zero3.gpus} x ${largestCard.name} (${SHARDING_SOURCE}, plus activations and context per card).`
        : '';
      findings.push({ id: 'hw-no-fit', category: 'hardware', severity: 'warn',
        title: `Will not fit a ${gpu.name}`,
        detail: `Peak about ${g1(tm.totalGb)} GB: ${threeNumbers}. ${lever}${smallestFit ? ` The smallest card that holds it is a ${smallestFit.name}.` : ' No single offered card holds it.'}${shard}` });
    }
  }

  // ── Rough training cost + time ───────────────────────────────────────────
  // Roofline step model, mirroring trainCost.ts: fixed launch overhead plus
  // max(compute time, memory-traffic time) on the selected GPU. Uses the real
  // sample count when a CSV was dropped.
  // Three sources, most specific first: a file the user dropped, a size their
  // sentence stated, and finally the 50,000-row default that is a guess and has
  // to say so. A stated workload is not a weaker fact than a CSV: it is the
  // only thing available before there is any data wired at all, which is
  // exactly when someone is deciding whether to pay for the run.
  const fromFile = dataSpec?.samples && dataSpec.samples > 0 ? dataSpec.samples : null;
  const fromSentence = opts?.workload && opts.workload.samples > 0 ? opts.workload.samples : null;
  const samples = fromFile ?? fromSentence ?? 50_000;
  const samplesAssumed = fromFile === null && fromSentence === null;
  const samplesFrom = fromFile !== null
    ? ''
    : fromSentence !== null ? ` (from "${opts!.workload!.source}")` : ' (assumed)';
  const hw = gpuById(gpu.hwId) ?? gpuById('a10g')!;
  // fwd+bwd FLOPs per step (flops is forward MACs at batch 1; backward ≈ 2×
  // forward); traffic ≈ 32 B/param (fp16 weights ×2 + fp32 grads/Adam r+w).
  const flopsPerStep = 2 * Math.max(flops, params) * 3 * batch;
  const roofline = rooflineTime(flopsPerStep, params * 32, hw, {
    computeUtilization: ASSUMED_MFU,
    memoryUtilization: 0.8,
  });
  const perStepSec = 0.005 + roofline.seconds;
  const steps = Math.max(1, Math.ceil(samples / batch));
  const estTrainSec = params > 0 ? 60 + epochs * steps * perStepSec : 0;
  const estCostUsd = (estTrainSec / 3600) * gpu.hourly;
  // The compute half of that time, stated as FLOPs over an assumed utilisation.
  const trainFlops = flopsPerStep * steps * epochs;
  const peakTflops = hw.bf16TFLOPS;
  const computeSec = peakTflops > 0 ? trainFlops / (peakTflops * 1e12 * ASSUMED_MFU) : 0;
  if (params > 0) {
    const hrs = estTrainSec / 3600;
    const timeStr = hrs >= 1 ? `${hrs.toFixed(1)}h` : `${Math.ceil(estTrainSec / 60)}m`;
    // Grouped above four figures. `~$3180.4` is the number nobody reads twice,
    // and it is the only number on this card a buyer cares about.
    const costStr = estCostUsd < 0.01 ? '<$0.01'
      : estCostUsd < 1 ? `~$${estCostUsd.toFixed(2)}`
      : estCostUsd < 1_000 ? `~$${estCostUsd.toFixed(1)}`
      : estCostUsd < 1e6 ? `~$${Math.round(estCostUsd).toLocaleString('en-US')}`
      : `~$${(estCostUsd / 1e6).toFixed(1)}M`;
    findings.push({ id: 'cost-estimate', category: 'size', severity: 'info',
      title: `Rough training cost: ${costStr}, ${timeStr}`,
      detail: `${epochs} epochs, batch ${batch}, on a ${gpu.name}, over ${samples.toLocaleString()} samples${samplesFrom}.`,
      fix: samplesAssumed ? 'Drop your CSV in "Your data" for an accurate sample count.' : undefined });
  }

  // Very large model heads-up (informational, not a problem).
  if (params >= 1e9) {
    findings.push({ id: 'size-large', category: 'size', severity: 'info',
      title: 'Large model', detail: `About ${(params / 1e9).toFixed(1)}B parameters. Expect serious GPU time and cost; consider parameter-efficient fine-tuning.` });
  }

  // ── Score + verdict ──────────────────────────────────────────────────────
  const counts = { block: 0, warn: 0, info: 0, pass: 0 };
  for (const f of findings) counts[f.severity]++;

  let score = 100 - counts.warn * 8 - counts.info * 2;
  if (counts.block > 0) score = Math.min(score, 35) - counts.block * 5;
  score = Math.max(0, Math.min(100, Math.round(score)));

  const verdict: PreflightReport['verdict'] =
    counts.block > 0 ? 'not-ready' : counts.warn > 0 ? 'caution' : 'ready';

  return {
    score,
    verdict,
    findings,
    metrics: {
      layers: realLayers.length,
      params,
      flops,
      flopsDetail: flopsBreakdown(flops),
      memory,
      fitsCards,
      compute: params > 0 ? { trainFlops, peakTflops, assumedMfu: ASSUMED_MFU, computeSec } : undefined,
      weightBytes,
      trainFootprintBytes,
      fitsGpu: gpu.name,
      gpuFits,
      smallestFitGpu: smallestFit?.name ?? null,
      estTrainSec,
      estCostUsd,
      samplesAssumed,
      samples,
      epochs,
      batchSize: batch,
      planAssumed,
    },
    counts,
  };
}

// ── Markdown export ──────────────────────────────────────────────────────────
// A clean, attributable readiness report a researcher can paste into a PR,
// paper appendix, or handoff doc. Carries a "Made with Neurarch" footer so a
// shared report drives traffic back (same distribution loop as the figure export).
export function preflightReportToMarkdown(report: PreflightReport, modelName = 'model'): string {
  const { score, verdict, findings, metrics, counts } = report;
  const verdictLabel = verdict === 'ready' ? 'Ready to train'
    : verdict === 'caution' ? 'Ready with cautions' : 'Not ready to train';
  const hrs = metrics.estTrainSec / 3600;
  const timeStr = metrics.estTrainSec ? (hrs >= 1 ? `${hrs.toFixed(1)}h` : `${Math.ceil(metrics.estTrainSec / 60)}m`) : 'n/a';
  const costStr = metrics.estTrainSec
    ? (metrics.estCostUsd < 0.01 ? '<$0.01' : metrics.estCostUsd < 1 ? `~$${metrics.estCostUsd.toFixed(2)}` : `~$${metrics.estCostUsd.toFixed(1)}`)
    : 'n/a';

  const lines: string[] = [];
  lines.push(`# Pre-flight report: ${modelName}`, '');
  lines.push(`**${verdictLabel}** · readiness **${score}/100**`);
  // The money line: blockers framed against the run they would have wasted.
  if (counts.block > 0 && metrics.estCostUsd > 0) {
    lines.push('', `> ${counts.block} blocker${counts.block !== 1 ? 's' : ''} caught before an estimated ${costStr} training run.`);
  }
  const cparts: string[] = [];
  if (counts.block) cparts.push(`${counts.block} blocker${counts.block !== 1 ? 's' : ''}`);
  if (counts.warn) cparts.push(`${counts.warn} warning${counts.warn !== 1 ? 's' : ''}`);
  if (counts.info) cparts.push(`${counts.info} note${counts.info !== 1 ? 's' : ''}`);
  if (cparts.length) lines.push('', cparts.join(' · '));

  lines.push('', '## Summary', '');
  lines.push(`- Layers: ${metrics.layers}`);
  lines.push(`- Parameters: ${fmtParams(metrics.params)}`);
  // `flops` is multiply-accumulates; printing it as "FLOPs" was off by 2.
  lines.push(`- Forward MACs per sample: ${fmtFlops(metrics.flops)} (FLOPs = 2 x MACs; training is about 3 x forward FLOPs)`);
  if (metrics.memory) {
    const mm = metrics.memory;
    const g = (v: number) => `${v.toFixed(v < 1 ? 2 : 1)} GB`;
    lines.push(`- Training memory at batch ${mm.batchSize}: model states ${g(mm.modelStatesGb)}, activations ${mm.activationsKnown ? g(mm.activationsGb) : 'unknown'}, overhead ${g(mm.overheadGb)} (peak ${g(mm.peakGb + mm.overheadGb)})`);
  } else {
    lines.push(`- Training footprint: ${fmtBytes(metrics.trainFootprintBytes)}`);
  }
  lines.push(`- GPU: ${metrics.fitsGpu ?? 'n/a'}`);
  lines.push(`- Estimated training cost: ${costStr} (${timeStr})${metrics.samplesAssumed ? ': assumes 50k samples' : ''}`);

  const groups: [PreflightSeverity, string][] = [['block', 'Blockers'], ['warn', 'Warnings'], ['info', 'Notes'], ['pass', 'Passing']];
  for (const [sev, label] of groups) {
    const g = findings.filter(f => f.severity === sev);
    if (!g.length) continue;
    lines.push('', `## ${label}`, '');
    for (const f of g) lines.push(`- **${f.title}** (${f.category}), ${f.detail}${f.fix ? ` _Fix: ${f.fix}_` : ''}`);
  }

  lines.push('', '---', '_Generated with Neurarch · neurarch.com_');
  return lines.join('\n');
}
