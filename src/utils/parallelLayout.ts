/**
 * parallelLayout: is this way of splitting a training job across GPUs legal,
 * balanced, and worth running? Answered before the job takes a reservation.
 *
 * Why this exists. ByteDance traced five months of LLM training on its own
 * cluster (Lin et al., "Understanding Stragglers in Large Model Training Using
 * What-if Analysis", OSDI 2025, arXiv:2505.05713):
 *   - 10.4% of allocated GPU-hours were wasted to stragglers (sec. 4.1);
 *   - 42.5% of the traced jobs straggle, i.e. run at least 10% slower than
 *     their straggler-free what-if (S >= 1.1, sec. 4.1 / 4.2);
 *   - worker (machine) problems, hardware or software, account for more than
 *     half the slowdown in only 1.7% of straggling jobs (sec. 5.1);
 *   - in 39.3% of jobs the last pipeline stage causes the majority of the
 *     slowdown (M_S >= 0.5, sec. 5.2): the stage carrying the LM head and the
 *     loss, which the paper measured at over 9x a transformer layer in its test
 *     job, under a partition that splits transformer layers evenly;
 *   - 21.4% of jobs were affected by sequence-length imbalance across ranks,
 *     with an average slowdown of 1.34 (sec. 5.3).
 * The causes it names first are configuration, not hardware: how the layers
 * were cut into stages and how sequences were spread across ranks. Runtime
 * tools see this after the GPU-hours are spent. Everything needed to see it
 * before launch is already in the typed graph: per-layer parameters, per-layer
 * FLOPs (`estimateLayerFlops`), per-layer saved activations
 * (`layerMemoryTerms`), and the card.
 *
 * What this module is, plainly:
 *   - Legality checks (`block`) are exact: a world size that does not multiply
 *     out, a TP degree that does not divide the heads, a stage split that does
 *     not sum to the blocks. These crash or refuse to start.
 *   - Balance, bubble, memory and sequence imbalance are DERIVED; nothing here
 *     is timed. A stage's time is the sum of its layers' times: each GEMM at
 *     its own size's efficiency on the card (`gemmEfficiency.ts`: the
 *     planner's 40% anchor on long GEMMs, less on short ones, a curve fitted
 *     offline from NeuSight's measured kernels; flat 40% on cards with no
 *     data), plus the memory-bound bytes (norms, elementwise, RoPE, the fp32
 *     loss: `MEM_BYTES_PER_ELEM`) at the card's bandwidth. A step is the
 *     1F1B or interleaved schedule simulated op by op (`pipelineSchedule.ts`,
 *     ported from Primus) at the layout's own microbatch count, and the
 *     recommended split is the one with the shortest simulated step. Read
 *     every "fits" with the same calibrated upper bound `buildPlan` uses.
 *   - Checked against measurements in scripts/layout-calibration/ (README,
 *     `calibration.test.ts`): on 2 and 4 L4 the predicted speedup of every
 *     split lands within 5.4 points of measured; on 2 x H100 within 2.3
 *     (5.7 with the flat 40%). Absolute step time is the weak side: 2% to 7%
 *     over on L4 and 23% to 27% over on H100, where the 40% anchor is low for
 *     long GEMMs. On vTrain's 160 pipeline-only A100 iterations, held out,
 *     predicted step time is off by 9.0% on average (33% with the flat 40%).
 *
 * Pure: no network, no store, no DOM. Same pattern as `configDataFit.ts`: the
 * report says which checks ran (`checked`) and which could not (`skipped`, with
 * the reason), so "no findings" is never read as "all checked".
 */
import type { MLComponent, ModelArchitecture } from '../types';
import { estimateLayerFlops } from './flopsEstimator';
import { estimateLayerParams } from './paramEstimator';
import { propagateShapes } from './shapeInference';
import { GPU_HARDWARE, gpuById, type GpuHardware } from './hardwareSpecs';
import { nonGemmOf, ropeOf, nonGemmMs, OPTIMIZER_BYTES_PER_PARAM, GRAD_ACCUM_BYTES_PER_PARAM, GEMM_KERNELS, NONGEMM_RATES, type KernelStack } from './nonGemmCost';
import { gemmMs, GEMM_CURVE_CARDS, GEMM_SHAPE_CARDS, GEMM_SHAPE_MODEL_CARDS, gemmShapeMs, attentionMs, type GemmAxis } from './gemmEfficiency';
import { simulatedStepTime } from './pipelineSchedule';
import { NODE_SIZE, COMPUTE_BOUND_MFU, tpCeilingFor } from './parallelismPlanner';
import {
  withSeqLen, layerMemoryTerms, storesScoresUnder, fitVerdict, upperPeakGb,
  OUTPUT_K, ATTENTION_K, INTERNAL_K, RECURRENT_K, TRANSIENT_K, OPTIMIZER_K,
  type FitVerdict, type LayerMemoryTerms,
} from './modelPlan';

// ── Input ────────────────────────────────────────────────────────────────────

export interface ParallelLayout {
  /** Tensor-parallel ways. */
  tp: number;
  /** Pipeline-parallel stages. */
  pp: number;
  /** Data-parallel replicas. */
  dp: number;
  /** Context-parallel ways (sequence split for attention). Default 1. */
  cp?: number;
  /** Expert-parallel ways for MoE layers, carved from dp x cp. Default 1. */
  ep?: number;
  /** GPUs the job is launched on; when given, tp x pp x dp x cp must equal it. */
  numGpus?: number;
  /** Card id or prefix from `hardwareSpecs` (h100, a100-80g, h200, b200, ...). Default h100-sxm. */
  gpu?: string;
  /** Sequences per microbatch. */
  microBatch: number;
  /** Sequences per optimizer step across all DP ranks. Give this or `gradAccum`. */
  globalBatch?: number;
  /** Microbatches per DP rank per step. */
  gradAccum?: number;
  /** Tokens per sequence. */
  seqLen: number;
  /** Pipeline schedule. Default 1F1B. */
  schedule?: '1f1b' | 'interleaved';
  /** Model chunks per pipeline rank under the interleaved schedule. */
  virtualStages?: number;
  /** Explicit transformer blocks per pipeline stage. Default: Megatron's even split. */
  layersPerStage?: number[];
  /** Embedding glued to stage 0 (true, Megatron's default) or counted as one of the layers in `layersPerStage`. */
  embeddingOnFirst?: boolean;
  /** LM head and loss glued to the last stage (true) or counted as one of the layers in `layersPerStage`. */
  headOnLast?: boolean;
  /** ZeRO stage over the dp x cp ranks: 1 shards optimizer state, 2 adds gradients, 3 adds weights. */
  zeroStage?: 0 | 1 | 2 | 3;
  /** FSDP: same sharding as ZeRO-3. */
  fsdp?: boolean;
  /** Full activation recompute per transformer block. */
  activationCheckpointing?: boolean;
  /** Sequence lengths the data loader produces, as counts. Enables the DP imbalance check. */
  seqLenHistogram?: Array<{ len: number; count: number }>;
  /**
   * The loss never materialises the full logits in fp32 (a fused or chunked
   * linear + cross-entropy, e.g. Liger's FusedLinearCrossEntropy or Megatron's
   * chunked loss). Default false: the stock path, `cross_entropy(logits.float())`,
   * which holds an fp32 copy of seq x vocab logits and its gradient on the last stage.
   */
  fusedCrossEntropy?: boolean;
  /**
   * The kernels the training stack runs outside its matmuls, read by the
   * opt-in non-GEMM model (`nonGemm` in `LayoutModelOptions`). 'eager' (the
   * default): stock PyTorch + transformers. 'fused': Megatron-LM / Transformer
   * Engine fused kernels, torch.compile, or a FlashAttention-era stack. See
   * `nonGemmCost.ts`.
   */
  kernelStack?: KernelStack;
  /**
   * The attention normalises q and k per head (Qwen3, OLMo-2). Default: true
   * when the graph has a qkNorm node. The HF converter does not emit one for
   * Qwen3, so a caller that knows says so.
   */
  qkNorm?: boolean;
}

// ── Output ───────────────────────────────────────────────────────────────────

export type LayoutRule =
  | 'world-size' | 'tp-heads' | 'tp-kv-heads' | 'tp-kv-replicated' | 'tp-hidden' | 'tp-ffn'
  | 'tp-crosses-node' | 'tp-past-link-ceiling' | 'pp-over-blocks' | 'layers-per-stage' | 'uneven-default-split'
  | 'batch-arithmetic' | 'ep-experts' | 'ep-ranks' | 'cp-seq' | 'cp-causal-balance'
  | 'interleaved-chunks' | 'interleaved-microbatches'
  | 'stage-imbalance' | 'pipeline-bubble' | 'stage-memory' | 'stage-memory-borderline' | 'dp-seq-imbalance' | 'tied-head';

export interface LayoutFinding {
  rule: LayoutRule;
  severity: 'block' | 'warn' | 'info';
  title: string;
  detail: string;
  fix: string;
}

export interface LayoutStage {
  index: number;
  /** Transformer blocks on this stage (1-based, inclusive), plus what is glued to it. */
  layers: { first: number | null; last: number | null; count: number; extras: string[] };
  /** Parameters this stage holds, before TP / EP / ZeRO sharding. */
  params: number;
  /** Forward + backward FLOPs per token on this stage (recompute included), before TP. */
  flopsPerToken: number;
  /**
   * Predicted forward + backward time for one microbatch on one GPU of this
   * stage: each GEMM at its size's efficiency on the card (`gemmEfficiency.ts`)
   * plus memory-bound bytes at the card's bandwidth (see `msBreakdown`). Null
   * on an unknown card. Not measured.
   */
  estMsPerMicrobatch: number | null;
  /** The two terms of `estMsPerMicrobatch`: matmuls (each GEMM's FLOPs / (peak x its efficiency)) and memory-bound ops (bytes / (bandwidth x efficiency)). */
  msBreakdown: { matmul: number; memoryBound: number } | null;
  /** Memory-bound bytes this stage moves per microbatch, forward + backward, per GPU (norms, elementwise, RoPE, the fp32 loss path). */
  memBoundGbPerMicrobatch: number;
  /** Saved activations for ONE microbatch on one GPU of this stage. */
  activationGbPerMicrobatch: number;
  /** The fp32 logits and their gradient held by the loss on this stage (0 when it carries no head, or under `fusedCrossEntropy`). Included in the peak. */
  lossLogitsGb: number;
  /** Microbatches whose activations this stage holds at once under the schedule. */
  inFlightMicrobatches: number;
  /** Weights + gradients + optimizer state on one GPU of this stage, after sharding. */
  stateGbPerGpu: number;
  /** Point estimate of the per-GPU training peak. */
  peakGbPerGpu: number;
  /** The calibrated conservative bound `buildPlan` uses (point x 1.43). */
  peakGbUpperPerGpu: number;
  fitsGpu: FitVerdict | null;
}

export interface LayoutReport {
  checked: string[];
  skipped: Array<{ check: string; reason: string }>;
  findings: LayoutFinding[];
  /** What the layout resolved to: the inputs after defaults. */
  resolved: {
    gpu: string | null;
    gpuMemoryGb: number | null;
    worldSize: number;
    microbatchesPerStep: number | null;
    globalBatch: number | null;
    blocks: number;
    layersPerStage: number[] | null;
    schedule: '1f1b' | 'interleaved';
    virtualStages: number;
    zeroStage: 0 | 1 | 2 | 3;
  };
  stages: LayoutStage[];
  imbalance: {
    /** What a stage's cost is: predicted time (bandwidth-aware, when the card is known) or FLOPs (unknown card). */
    costBasis: 'time' | 'flops';
    /** Slowest stage's cost over the mean stage's. 1 is perfectly balanced. */
    maxOverMean: number;
    slowestStage: number;
    /**
     * Predicted step-time slowdown vs a perfectly balanced split, at this
     * layout's microbatch count, through the pipeline step formula in `step`.
     * When the microbatch count is unknown it falls back to the asymptotic ratio.
     */
    estStepSlowdown: number;
    /** maxOverMean - 1: the slowdown as microbatches go to infinity (fill and drain ignored). Kept for comparison; overstates at small m. */
    asymptoticSlowdown: number;
    /** The step-time model the two `est*` fields come from. */
    step: {
      /** Microbatches per step the formula was evaluated at; null when unknown (asymptotic fallback). */
      microbatches: number | null;
      /** 't = m x max + (sum - max) / v' (v = 1 is 1F1B), or the asymptotic fallback. */
      formula: string;
      /** Predicted step time in ms, per DP rank, compute only (no DP all-reduce, no optimizer). Null when the card or m is unknown. */
      currentMs: number | null;
      balancedMs: number | null;
    };
    /**
     * Best contiguous split of the same blocks, and what it would buy: the
     * shortest simulated step when the schedule is simulated (`splitBySchedule`,
     * starting from the split that minimises the slowest stage), else the
     * min-max split, which is exact for the closed form.
     */
    rebalanced: { layersPerStage: number[]; maxOverMean: number; estStepSpeedup: number; asymptoticSpeedup: number; stepMs: number | null } | null;
  } | null;
  bubble: { fraction: number; microbatches: number; microbatchesForTarget: number | null } | null;
  dpSeqImbalance?: { expectedMaxOverMean: number; estSlowdown: number; packedEstimate: number; method: 'monte-carlo' | 'normal-approximation' };
  recommendations: string[];
  /** The sentence that travels with every number here. */
  basis: string;
}

/** Above this, the bubble earns a warning. */
export const BUBBLE_WARN = 0.15;
/** The paper's straggler threshold: a job is straggling when S >= 1.1. */
export const STRAGGLE_THRESHOLD = 0.10;
/** Sequence imbalance worth a warning. */
export const SEQ_IMBALANCE_WARN = 0.05;
/** Forward + backward FLOPs per logit for softmax cross-entropy. Reported in `flopsPerToken` and used for balance on an unknown card; on a known card the loss is timed by its bytes instead. */
export const LOSS_FLOPS_PER_LOGIT = 10;
/** Weights, gradients, two Adam moments in fp32: the 16 bytes `buildPlan` sizes with. */
const W_BYTES = 4, G_BYTES = 4, O_BYTES = 8;
const ACT_BYTES = 2;

/**
 * Achievable fraction of peak memory bandwidth for the memory-bound term. The
 * same 0.8 `decodeStepEstimate` in hardwareSpecs.ts defaults to; it is the one
 * efficiency constant of that term and was not fitted to the calibration runs.
 */
export const MEM_BW_EFFICIENCY = 0.8;

/**
 * Bytes each memory-bound op moves per element, forward + backward, counted
 * kernel by kernel from the stock PyTorch / transformers implementation (one
 * read of every input and one write of every output per kernel; bf16
 * activations, fp32 where the reference code upcasts). Counted, not fitted.
 * A stack with fused kernels (Transformer Engine, Apex, Liger) moves fewer
 * bytes, so on one of those these overprice the norms and the elementwise ops.
 */
export const MEM_BYTES_PER_ELEM = {
  /**
   * transformers' LlamaRMSNorm / Qwen3RMSNorm: fwd to(fp32) 6, pow 8, mean 4,
   * x*rsqrt 8, to(bf16) 6, *weight 4 = 36; bwd mirrors it with two gradient
   * paths summed (weight grad 8, cast 6, mul 16, mean 4, pow 12, sum 12, cast 6) = 64.
   */
  rmsNorm: 100,
  /** torch.nn.LayerNorm is one fused kernel each way: fwd read + write 4, bwd grad + input + write + weight-grad read 12. */
  layerNorm: 16,
  /** Residual add: fwd two reads + one write 6; bwd the gradient is summed where the residual stream forks, 6. */
  add: 12,
  /** SwiGLU per intermediate element: fwd silu 4 + mul 6; bwd mul (two grads) 12 + silu 6. */
  swiglu: 28,
  /** GELU MLP per intermediate element: fwd 4, bwd 6. */
  gelu: 10,
  /** RoPE per q / k element (transformers' rotate_half): fwd mul, neg, cat, mul, add = 26; bwd the same. */
  rope: 52,
  /**
   * Cross-entropy per logit on the stock path, `cross_entropy(logits.float())`:
   * fwd fp32 cast 6, log_softmax 12; bwd nll grad 4, log_softmax backward 12,
   * cast back to bf16 6 = 40.
   */
  crossEntropy: 40,
  /** Fused / chunked linear + cross-entropy: bf16 logits written and read once each way, never upcast whole. An assumption, not a count. */
  crossEntropyFused: 8,
} as const;

export const LAYOUT_BASIS =
  'Derived from the graph, not measured. A stage\'s time is the sum of its layers: each matmul at 40% of the card\'s peak when long and less when short '
  + '(a per-card curve fitted to NeuSight\'s measured kernels on H100, L4, A100, V100 and T4; flat 40% on other cards), plus memory-bound bytes '
  + '(norms, elementwise ops, RoPE, the fp32 loss) at 80% of its memory bandwidth. Step time comes from simulating the 1F1B or interleaved schedule at this layout\'s microbatch count. '
  + 'Predicted speedups of a split landed within 5.4 points of measured on 2 and 4 L4 and within 2.3 on 2 H100; absolute step time runs over, by up to 7% on L4 and 27% on H100. '
  + 'Memory uses the same per-layer terms and calibrated upper bound as the training-peak estimate, plus the fp32 logits on the stage with the loss. '
  + 'Nothing here was timed on a GPU.';

const DEFAULT_GPU = 'h100-sxm';

// ── Reading a layout from a request body or flags ────────────────────────────

const posInt = (v: unknown): number | null => {
  const n = typeof v === 'string' && v.trim() !== '' ? Number(v) : typeof v === 'number' ? v : NaN;
  return Number.isInteger(n) && n > 0 ? n : null;
};

/**
 * A layout from an API body (snake_case or camelCase), or an error sentence.
 * Unknown keys are ignored; a known key with an unreadable value is refused.
 */
export function readLayout(raw: unknown): ParallelLayout | { error: string } {
  if (raw == null || typeof raw !== 'object' || Array.isArray(raw)) return { error: '`layout` must be an object.' };
  const r = raw as Record<string, unknown>;
  const pick = (...names: string[]) => { const n = names.find(k => r[k] != null); return n == null ? null : { name: n, v: r[n] }; };
  const int = (required: boolean, ...names: string[]): number | undefined | { error: string } => {
    const p = pick(...names);
    if (!p) return required ? { error: `\`layout.${names[0]}\` is required.` } : undefined;
    const v = posInt(p.v);
    return v == null ? { error: `\`layout.${p.name}\` must be a positive integer.` } : v;
  };
  const out: Partial<ParallelLayout> = {};
  const spec: Array<[keyof ParallelLayout, boolean, string[]]> = [
    ['tp', false, ['tp', 'tensor_parallel']], ['pp', false, ['pp', 'pipeline_parallel']], ['dp', false, ['dp', 'data_parallel']],
    ['cp', false, ['cp', 'context_parallel']], ['ep', false, ['ep', 'expert_parallel']],
    ['numGpus', false, ['num_gpus', 'numGpus', 'gpus']],
    ['microBatch', true, ['micro_batch', 'microBatch', 'micro_batch_size']],
    ['globalBatch', false, ['global_batch', 'globalBatch', 'global_batch_size']],
    ['gradAccum', false, ['grad_accum', 'gradAccum', 'gradient_accumulation_steps']],
    ['seqLen', true, ['seq_len', 'seqLen']],
    ['virtualStages', false, ['virtual_stages', 'virtualStages', 'virtual_pipeline_stages']],
  ];
  for (const [key, req, names] of spec) {
    const v = int(req, ...names);
    if (v && typeof v === 'object') return v;
    if (v != null) (out as Record<string, unknown>)[key] = v;
  }
  out.tp = out.tp ?? 1; out.pp = out.pp ?? 1; out.dp = out.dp ?? 1;
  const gpu = pick('gpu');
  if (gpu) { if (typeof gpu.v !== 'string') return { error: '`layout.gpu` must be a string.' }; out.gpu = gpu.v; }
  const sch = pick('schedule');
  if (sch) {
    const s = String(sch.v).toLowerCase();
    if (s !== '1f1b' && s !== 'interleaved') return { error: '`layout.schedule` must be "1f1b" or "interleaved".' };
    out.schedule = s;
  }
  const lps = pick('layers_per_stage', 'layersPerStage');
  if (lps) {
    const arr = typeof lps.v === 'string' ? lps.v.split(',') : lps.v;
    if (!Array.isArray(arr) || !arr.length) return { error: `\`layout.${lps.name}\` must be a list of positive integers.` };
    const nums = arr.map(posInt);
    if (nums.some(n => n == null)) return { error: `\`layout.${lps.name}\` must be a list of positive integers.` };
    out.layersPerStage = nums as number[];
  }
  const ks = pick('kernel_stack', 'kernelStack');
  if (ks) {
    if (ks.v !== 'eager' && ks.v !== 'fused') return { error: `\`layout.${ks.name}\` must be "eager" or "fused".` };
    out.kernelStack = ks.v;
  }
  for (const [key, names] of [['embeddingOnFirst', ['embedding_on_first', 'embeddingOnFirst']], ['headOnLast', ['head_on_last', 'headOnLast']], ['fsdp', ['fsdp']], ['activationCheckpointing', ['activation_checkpointing', 'activationCheckpointing', 'recompute']], ['fusedCrossEntropy', ['fused_cross_entropy', 'fusedCrossEntropy', 'fused_ce']], ['qkNorm', ['qk_norm', 'qkNorm']]] as const) {
    const p = pick(...names);
    if (!p) continue;
    if (typeof p.v !== 'boolean') return { error: `\`layout.${p.name}\` must be true or false.` };
    (out as Record<string, unknown>)[key] = p.v;
  }
  const z = pick('zero_stage', 'zeroStage', 'zero');
  if (z) {
    const v = Number(z.v);
    if (![0, 1, 2, 3].includes(v)) return { error: `\`layout.${z.name}\` must be 0, 1, 2 or 3.` };
    out.zeroStage = v as 0 | 1 | 2 | 3;
  }
  const h = pick('seq_len_histogram', 'seqLenHistogram');
  if (h) {
    const hist = readHistogram(h.v);
    if ('error' in hist) return { error: `\`layout.${h.name}\`: ${hist.error}` };
    out.seqLenHistogram = hist.histogram;
  }
  return out as ParallelLayout;
}

/**
 * A histogram from `[{len, count}]`, `[[len, count]]`, or CSV text with two
 * columns (`len,count`, header optional). One reader, so the CLI and the API
 * cannot disagree about what a histogram is.
 */
export function readHistogram(raw: unknown): { histogram: Array<{ len: number; count: number }> } | { error: string } {
  let rows: Array<[unknown, unknown]> = [];
  if (typeof raw === 'string') {
    rows = raw.split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('#'))
      .map(l => l.split(/[,\t ]+/) as [unknown, unknown])
      .filter(([a]) => !/^[a-z_]/i.test(String(a)));
  } else if (Array.isArray(raw)) {
    rows = raw.map(e => (Array.isArray(e) ? [e[0], e[1]] : e && typeof e === 'object' ? [(e as Record<string, unknown>).len ?? (e as Record<string, unknown>).length, (e as Record<string, unknown>).count] : [null, null]));
  } else return { error: 'must be a list of {len, count} or two-column CSV text.' };
  const out: Array<{ len: number; count: number }> = [];
  for (const [a, b] of rows) {
    const len = posInt(a), count = Number(b);
    if (len == null || !(Number.isFinite(count) && count >= 0)) return { error: `unreadable row ${JSON.stringify([a, b])}; each row is a positive length and a non-negative count.` };
    if (count > 0) out.push({ len, count });
  }
  if (!out.length) return { error: 'no rows with a positive count.' };
  return { histogram: out };
}

/** A card from an id or an unambiguous prefix ("h100" -> h100-sxm). Null when unknown or ambiguous. */
export function resolveLayoutGpu(id: string | undefined): GpuHardware | null {
  const want = String(id ?? DEFAULT_GPU).toLowerCase().replace(/[^a-z0-9]/g, '');
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '');
  const exact = GPU_HARDWARE.find(g => norm(g.id) === want) ?? gpuById(String(id ?? DEFAULT_GPU));
  if (exact) return exact;
  const hits = GPU_HARDWARE.filter(g => norm(g.id).startsWith(want));
  return hits.length === 1 ? hits[0] : null;
}

// ── Reading the graph ────────────────────────────────────────────────────────

/** Kahn's order, index as the tie-break (same algorithm as modelPlan's). */
function topoOrder(model: ModelArchitecture): MLComponent[] {
  const idx = new Map(model.components.map((c, i) => [c.id, i]));
  const indeg = new Map(model.components.map(c => [c.id, 0]));
  const next = new Map<string, string[]>(model.components.map(c => [c.id, []]));
  for (const e of model.connections ?? []) {
    if (!idx.has(e.from) || !idx.has(e.to)) continue;
    next.get(e.from)!.push(e.to);
    indeg.set(e.to, (indeg.get(e.to) ?? 0) + 1);
  }
  const ready = model.components.filter(c => indeg.get(c.id) === 0).map(c => c.id);
  const seen = new Set<string>();
  const out: MLComponent[] = [];
  while (ready.length) {
    ready.sort((a, b) => idx.get(a)! - idx.get(b)!);
    const id = ready.shift()!;
    if (seen.has(id)) continue;
    seen.add(id);
    out.push(model.components[idx.get(id)!]);
    for (const n of next.get(id) ?? []) {
      const d = indeg.get(n)! - 1;
      indeg.set(n, d);
      if (d === 0) ready.push(n);
    }
  }
  for (const c of model.components) if (!seen.has(c.id)) out.push(c);
  return out;
}

const SKIP_TYPES = new Set(['input', 'output', 'stickyNote']);
const BLOCK_TYPES = /^(transformerBlock|transformerEncoder|transformerDecoder|transformerEncoderLayer|transformerDecoderLayer|ditBlock|llamaBlock|decoderBlock|encoderBlock)$/;

export interface BlockSplit {
  pre: MLComponent[];
  blocks: MLComponent[][];
  post: MLComponent[];
  /** How the blocks were found, for the report. */
  method: 'numbered-names' | 'block-components';
}

/**
 * The repeated blocks of a graph, in order, plus what sits before the first
 * (embedding) and after the last (final norm, head). Two readings, in order:
 *   1. Numbered names, the Hugging Face loader's convention (`Attention_7`,
 *      `RMSNorm_7_2`, `Add_7_ffn`): the first `_<n>` group is the block.
 *   2. One block component per block (`transformerBlock`, ...).
 * Null when neither finds at least two blocks: a pipeline split of a graph with
 * no repeated unit is not something to guess at.
 */
export function blocksOf(model: ModelArchitecture): BlockSplit | null {
  const order = topoOrder(model).filter(c => !SKIP_TYPES.has(c.type));
  // A multimodal graph numbers its encoder tower (`Vision_Attn_1` ..
  // `Vision_Attn_27`, `Audio_*`) and then its decoder from 1 again. Counting
  // the tower made the numbering non-monotone, so a VLM had no blocks, no stage
  // memory, and a full fine-tune of gemma-3-12b read "every stage fits". The
  // tower runs before the first decoder block, so it belongs to the first stage.
  const numOf = (c: MLComponent): number | null => {
    if (/^(Vision|Audio)_/.test(c.name ?? '')) return null;
    const m = /_(\d+)(?=_|$)/.exec(c.name ?? '');
    return m ? Number(m[1]) : null;
  };
  const numbered = order.map(numOf);
  const firstIdx = numbered.findIndex(n => n != null);
  let lastIdx = -1;
  for (let i = numbered.length - 1; i >= 0; i--) if (numbered[i] != null) { lastIdx = i; break; }
  if (firstIdx >= 0) {
    const blocks: MLComponent[][] = [];
    let cur: number | null = null;
    let monotone = true;
    for (let i = firstIdx; i <= lastIdx; i++) {
      const n = numbered[i];
      if (n != null && n !== cur) {
        if (cur != null && n < cur) monotone = false;
        cur = n;
        blocks.push([]);
      }
      blocks[blocks.length - 1].push(order[i]);
    }
    if (monotone && blocks.length >= 2) {
      return { pre: order.slice(0, firstIdx), blocks, post: order.slice(lastIdx + 1), method: 'numbered-names' };
    }
  }
  const bIdx = order.map((c, i) => (BLOCK_TYPES.test(c.type) ? i : -1)).filter(i => i >= 0);
  if (bIdx.length >= 2) {
    const blocks: MLComponent[][] = [];
    for (let k = 0; k < bIdx.length; k++) {
      const end = k + 1 < bIdx.length ? bIdx[k + 1] : bIdx[k] + 1;
      blocks.push(order.slice(bIdx[k], end));
    }
    return { pre: order.slice(0, bIdx[0]), blocks, post: order.slice(bIdx[bIdx.length - 1] + 1), method: 'block-components' };
  }
  return null;
}

/** The geometry the TP / EP checks divide: read off the graph's own layers. */
export interface LayoutGeometry {
  numHeads: number | null;
  numKVHeads: number | null;
  hidden: number | null;
  ffn: number | null;
  numExperts: number | null;
  vocab: number | null;
}

const ATTN = /attention|^mla$/i;
export function geometryOf(model: ModelArchitecture): LayoutGeometry {
  const g: LayoutGeometry = { numHeads: null, numKVHeads: null, hidden: null, ffn: null, numExperts: null, vocab: null };
  const num = (v: unknown) => (typeof v === 'number' && v > 0 ? v : null);
  for (const c of model.components) {
    const p = (c.params ?? {}) as Record<string, unknown>;
    if (g.numHeads == null && ATTN.test(c.type)) {
      g.numHeads = num(p.numHeads);
      g.numKVHeads = num(p.numKVHeads) ?? g.numHeads;
      g.hidden = g.hidden ?? num(p.embedDim);
    }
    if (g.ffn == null && /^(swiglu|feedForward|geglu|mlp)$/i.test(c.type)) g.ffn = num(p.intermediateSize) ?? num(p.ffDim) ?? num(p.hiddenFeatures);
    if (/moe/i.test(c.type)) {
      g.numExperts = g.numExperts ?? num(p.numExperts);
      g.ffn = g.ffn ?? num(p.expertDim) ?? num(p.ffDim);
    }
    if (c.type === 'embedding' && g.vocab == null) {
      g.vocab = num(p.vocabSize);
      g.hidden = g.hidden ?? num(p.embeddingDim);
    }
  }
  return g;
}

// ── Per-unit costs ───────────────────────────────────────────────────────────

type ShapeMap = Map<string, { in?: number[] | null; out?: number[] | null } | undefined>;

interface UnitCost {
  params: number;
  /** Of which sit in MoE experts (divided by EP as well as TP). */
  expertParams: number;
  /** Forward MACs for one sequence at seqLen. */
  macs: number;
  /**
   * The same MACs as the GEMMs that run them (one entry per kernel: Q, K, V,
   * attention, O, gate, up, down, the head), so each can be priced at its own
   * size's efficiency. Sums to `macs`.
   */
  gemms: number[];
  /** The same GEMMs with their shapes, for `gemmModel: 'shape'`. */
  gemmShapes: GemmShape[];
  /** Weighted saved-activation elements for one sequence (no transient term). */
  actElems: number;
  /** Largest single tensor in the unit, elements, for the transient term. */
  largest: number;
  /** Elements of the unit's output (what a recomputed block keeps). */
  boundaryElems: number;
  /** Logits per sequence, when the unit ends in the LM head. */
  logits: number;
  /** Memory-bound bytes moved forward + backward for one sequence (the loss is added by the caller, which knows the CE path). */
  memBytes: number;
  /** The opt-in non-GEMM model's bytes and kernel launches, forward + backward, one sequence (`nonGemmCost.ts`). */
  ngBytes: number;
  ngKernels: number;
}

function weightedNoTransient(l: LayerMemoryTerms): number {
  return l.outputs * OUTPUT_K + l.scores * ATTENTION_K + l.internal * INTERNAL_K + l.recurrent * RECURRENT_K;
}

/**
 * Memory-bound bytes, forward + backward, one sequence, for one layer. Matmuls
 * and fused attention return 0 here (they are priced by FLOPs); what is left is
 * what moves bytes without doing much arithmetic on them.
 */
export function memBoundBytes(c: MLComponent, shapes: ShapeMap, hasRope: boolean): number {
  const sh = shapes.get(c.id);
  const outS = (sh?.out ?? []) as number[];
  if (!outS.length) return 0;
  const elems = outS.reduce((a, b) => a * b, 1);
  const width = outS[outS.length - 1] || 1;
  const tokens = elems / width;
  const p = (c.params ?? {}) as Record<string, unknown>;
  const num = (v: unknown) => (typeof v === 'number' && v > 0 ? v : null);
  const B = MEM_BYTES_PER_ELEM;
  switch (c.type) {
    case 'rmsNorm': return elems * B.rmsNorm;
    case 'layerNorm': return elems * B.layerNorm;
    case 'add': return elems * B.add;
    case 'swiglu': case 'geglu': {
      const I = num(p.intermediateSize) ?? num(p.ffDim) ?? num(p.hiddenFeatures);
      return I ? tokens * I * B.swiglu : 0;
    }
    case 'feedForward': {
      const I = num(p.intermediateSize) ?? num(p.ffDim) ?? num(p.hiddenFeatures);
      return I ? tokens * I * B.gelu : 0;
    }
    case 'embedding': {
      // Gather (write + read the rows) forward; backward zero-fills a dense
      // vocab x dim gradient and accumulates the rows into it.
      const V = num(p.vocabSize), D = num(p.embeddingDim) ?? width;
      return (V ? V * D * ACT_BYTES : 0) + tokens * D * 10;
    }
    default:
      if (hasRope && ATTN.test(c.type)) {
        const H = num(p.numHeads), E = num(p.embedDim) ?? width;
        if (!H) return 0;
        const hd = num(p.headDim) ?? E / H;
        const kv = num(p.numKVHeads) ?? H;
        return tokens * (H + kv) * hd * B.rope;
      }
      return 0;
  }
}

/**
 * A layer's forward MACs for one sequence, split into the GEMMs that run them.
 * Known decoder layers are split kernel by kernel (from the same geometry
 * `estimateLayerFlops` reads); whatever is left over, and any other layer, is
 * one entry, so the parts always sum to the layer's MACs.
 */
export function gemmsOf(c: MLComponent, shapes: ShapeMap, macs: number): number[] {
  // The curve model priced a feedForward layer as one GEMM; kept so the shipped
  // numbers do not move with the shape split.
  if (c.type === 'feedForward') return macs > 0 ? [macs] : [];
  return gemmShapesOf(c, shapes, macs).map(g => g.macs);
}

/**
 * One GEMM of a layer, for one sequence: its forward MACs and, where the
 * geometry says so, its shape (M tokens x N outputs x K reduction, times
 * `batch` independent problems). `attn` marks the fused attention kernel,
 * which `gemmModel: 'shape'` prices as attention rather than as a GEMM.
 */
export interface GemmShape { macs: number; m?: number; n?: number; k?: number; batch?: number; attn?: boolean }

export function gemmShapesOf(c: MLComponent, shapes: ShapeMap, macs: number): GemmShape[] {
  if (!(macs > 0)) return [];
  const sh = shapes.get(c.id);
  const inS = (sh?.in ?? []) as number[];
  const outS = (sh?.out ?? []) as number[];
  const T = inS.length >= 2 ? inS[inS.length - 2] : 1;
  const p = (c.params ?? {}) as Record<string, unknown>;
  const num = (v: unknown) => (typeof v === 'number' && v > 0 ? v : null);
  const parts: GemmShape[] = [];
  const mm = (m: number, n: number, k: number): GemmShape => ({ macs: m * n * k, m, n, k });
  if (c.type === 'groupedQueryAttention' || c.type === 'multiHeadAttention' || c.type === 'causalAttention' || c.type === 'selfAttention' || c.type === 'attention') {
    const D = num(p.embedDim) ?? num(p.hiddenDim) ?? (inS[inS.length - 1] || null);
    if (D) {
      if (c.type === 'groupedQueryAttention') {
        const H = num(p.numHeads) ?? 32, kv = num(p.numKVHeads) ?? H;
        const hd = num(p.headDim) ?? Math.floor(D / H);
        parts.push(mm(T, H * hd, D), mm(T, kv * hd, D), mm(T, kv * hd, D),
          { macs: T * T * H * hd, m: T, n: T, k: hd, batch: H, attn: true }, mm(T, D, H * hd));
      } else {
        const H = num(p.numHeads) ?? 1;
        parts.push(mm(T, D, D), mm(T, D, D), mm(T, D, D), { macs: T * T * D, m: T, n: T, k: Math.max(1, Math.floor(D / H)), batch: H, attn: true }, mm(T, D, D));
      }
    }
  } else if (c.type === 'swiglu' || c.type === 'geglu') {
    const D = num(p.embedDim) ?? num(p.inFeatures), I = num(p.intermediateSize) ?? num(p.hiddenFeatures) ?? num(p.ffDim);
    if (D && I) parts.push(mm(T, I, D), mm(T, I, D), mm(T, D, I));
  } else if (c.type === 'feedForward') {
    const D = num(p.embedDim) ?? num(p.hiddenDim), I = num(p.ffDim) ?? (D ? 4 * D : null);
    if (D && I && Math.abs(2 * T * D * I - macs) <= macs * 1e-6) parts.push(mm(T, I, D), mm(T, D, I));
  } else if (c.type === 'linear') {
    const K = inS[inS.length - 1], N = outS[outS.length - 1];
    const tokens = K && N ? macs / (K * N) : 0;
    parts.push(tokens >= 1 && Number.isInteger(Math.round(tokens)) && Math.abs(tokens - Math.round(tokens)) < 1e-6 ? mm(Math.round(tokens), N, K) : { macs });
  }
  const known = parts.reduce((a, b) => a + b.macs, 0);
  if (known > macs * (1 + 1e-9)) return [{ macs }];
  const rest = macs - known;
  if (rest > macs * 1e-6) parts.push({ macs: rest });
  return parts;
}

function unitCost(comps: MLComponent[], shapes: ShapeMap, isPost: boolean, hasRope: boolean, stack: KernelStack = 'eager', qkNorm = false): UnitCost {
  const stores = storesScoresUnder('sdpa');
  const u: UnitCost = { params: 0, expertParams: 0, macs: 0, gemms: [], gemmShapes: [], actElems: 0, largest: 0, boundaryElems: 0, logits: 0, memBytes: 0, ngBytes: 0, ngKernels: 0 };
  for (const c of comps) {
    const sh = shapes.get(c.id);
    const inS = (sh?.in ?? []) as number[];
    const outS = (sh?.out ?? []) as number[];
    const p = estimateLayerParams(c.type, c.params, inS.length ? inS : undefined) ?? 0;
    u.params += p;
    if (/moe/i.test(c.type)) u.expertParams += p;
    const macs = estimateLayerFlops(c.type, (c.params ?? {}) as Record<string, unknown>, inS, outS) || 0;
    u.macs += macs;
    u.gemms.push(...gemmsOf(c, shapes, macs));
    u.gemmShapes.push(...gemmShapesOf(c, shapes, macs));
    u.memBytes += memBoundBytes(c, shapes, hasRope);
    const ng = nonGemmOf(c, outS, stack, qkNorm);
    const rp = hasRope ? ropeOf(c, outS, stack) : { bytes: 0, kernels: 0 };
    u.ngBytes += ng.bytes + rp.bytes;
    u.ngKernels += ng.kernels + rp.kernels;
    const l = layerMemoryTerms(c, shapes, stores);
    if (l) {
      u.actElems += weightedNoTransient(l);
      u.largest = Math.max(u.largest, l.outputs, l.scores);
    }
    if (outS.length) u.boundaryElems = outS.reduce((a, b) => a * b, 1);
  }
  if (isPost) {
    const head = [...comps].reverse().find(c => c.type === 'linear');
    const o = head ? (shapes.get(head.id)?.out ?? []) as number[] : [];
    if (o.length) u.logits = o.reduce((a, b) => a * b, 1);
  }
  return u;
}

// ── Partitioning ─────────────────────────────────────────────────────────────

/**
 * The contiguous split of `w` into `k` non-empty parts that minimises the
 * heaviest part, where part 0 also carries `head0` and the last part `tailK`.
 * Exact DP, O(k n^2); n is a few hundred at most.
 */
export function optimalPartition(w: number[], k: number, head0 = 0, tailK = 0): number[] | null {
  const n = w.length;
  if (k < 1 || k > n) return null;
  const pre = [0];
  for (const x of w) pre.push(pre[pre.length - 1] + x);
  const sum = (i: number, j: number) => pre[j] - pre[i];
  // f[s][j]: best max over the first s parts covering w[0..j)
  const f: number[][] = Array.from({ length: k + 1 }, () => new Array(n + 1).fill(Infinity));
  f[0][0] = 0;
  for (let s = 1; s <= k; s++) {
    for (let j = s; j <= n - (k - s); j++) {
      for (let i = s - 1; i < j; i++) {
        if (f[s - 1][i] === Infinity) continue;
        const part = sum(i, j) + (s === 1 ? head0 : 0) + (s === k ? tailK : 0);
        const v = Math.max(f[s - 1][i], part);
        if (v < f[s][j]) f[s][j] = v;
      }
    }
  }
  if (f[k][n] === Infinity) return null;
  // Many splits share the optimal slowest stage. Among them take the one with
  // the least spread (sum of squared stage costs), so the recommendation does
  // not pile every spare block onto one stage and starve another.
  const cap = f[k][n] * (1 + 1e-9);
  const g: number[][] = Array.from({ length: k + 1 }, () => new Array(n + 1).fill(Infinity));
  const arg2: number[][] = Array.from({ length: k + 1 }, () => new Array(n + 1).fill(-1));
  g[0][0] = 0;
  for (let s = 1; s <= k; s++) {
    for (let j = s; j <= n - (k - s); j++) {
      for (let i = s - 1; i < j; i++) {
        if (g[s - 1][i] === Infinity) continue;
        const part = sum(i, j) + (s === 1 ? head0 : 0) + (s === k ? tailK : 0);
        if (part > cap) continue;
        const val = g[s - 1][i] + part * part;
        if (val < g[s][j]) { g[s][j] = val; arg2[s][j] = i; }
      }
    }
  }
  const sizes: number[] = [];
  let j = n;
  for (let s = k; s >= 1; s--) { const i = arg2[s][j]; sizes.unshift(j - i); j = i; }
  return sizes;
}

/**
 * The contiguous split of `w` into `k` parts with the least `step(stageCosts)`,
 * for a step function that is not a function of the slowest stage alone (the
 * simulated schedule). Every split is tried when there are at most 20,000 of
 * them; past that, a descent from `seed` that moves one unit across one
 * boundary at a time. A split replaces the current one only when it is faster
 * by more than rounding, so ties keep `seed`. `microbatches` is only used for
 * pruning (a step is at least m x its slowest stage); 1 never prunes wrongly.
 */
export function splitBySchedule(w: number[], k: number, head0: number, tailK: number, step: (stages: number[]) => number, seed: number[], microbatches = 1): number[] {
  const mOf = microbatches;
  const n = w.length;
  const costs = (sizes: number[]) => {
    const out: number[] = []; let s = 0;
    sizes.forEach((c, i) => {
      let f = 0; for (let j = s; j < s + c; j++) f += w[j];
      if (i === 0) f += head0;
      if (i === sizes.length - 1) f += tailK;
      out.push(f); s += c;
    });
    return out;
  };
  let best = seed.slice(), bestT = step(costs(best));
  const better = (t: number) => t < bestT * (1 - 1e-9);
  let count = 1;
  for (let i = 0; i < k - 1; i++) count = (count * (n - 1 - i)) / (i + 1);
  if (count <= 20000) {
    // Prune with a bound that holds for any schedule: a rank runs every
    // microbatch through its own stage, so a step is at least m x the slowest
    // stage. A split whose slowest stage already reaches bestT / m cannot win.
    const pre = [0];
    for (const x of w) pre.push(pre[pre.length - 1] + x);
    const sizes = new Array(k).fill(1);
    const rec = (i: number, at: number) => {
      const left = n - at;
      const bound = bestT / Math.max(1, mOf);
      if (i === k - 1) {
        const last = pre[n] - pre[at] + tailK + (k === 1 ? head0 : 0);
        if (last >= bound) return;
        sizes[i] = left;
        const t = step(costs(sizes));
        if (better(t)) { best = sizes.slice(); bestT = t; }
        return;
      }
      for (let c = 1; c <= left - (k - 1 - i); c++) {
        const part = pre[at + c] - pre[at] + (i === 0 ? head0 : 0);
        if (part >= bound) break;
        sizes[i] = c;
        rec(i + 1, at + c);
      }
    };
    rec(0, 0);
    return best;
  }
  for (let moved = true; moved;) {
    moved = false;
    for (let b = 0; b < k - 1; b++) {
      for (const d of [1, -1]) {
        const s = best.slice();
        s[b] += d; s[b + 1] -= d;
        if (s[b] < 1 || s[b + 1] < 1) continue;
        const t = step(costs(s));
        if (better(t)) { best = s; bestT = t; moved = true; }
      }
    }
  }
  return best;
}

/** Megatron's default: blocks / pp each, the remainder on the earliest stages. */
export function evenSplit(blocks: number, pp: number): number[] {
  const base = Math.floor(blocks / pp), rem = blocks % pp;
  return Array.from({ length: pp }, (_, i) => base + (i < rem ? 1 : 0));
}

// ── Bubble and sequence imbalance ────────────────────────────────────────────

/**
 * Fraction of a pipeline step spent idle: (p-1)/v over (m + (p-1)/v), the
 * 1F1B bubble with v = 1 and the interleaved one with v model chunks per rank
 * (Narayanan et al., SC21).
 */
export function bubbleFraction(pp: number, microbatches: number, virtualStages = 1): number {
  if (pp <= 1 || microbatches <= 0) return 0;
  const x = (pp - 1) / Math.max(1, virtualStages);
  return x / (microbatches + x);
}

/**
 * Predicted time of one pipeline step from per-stage times for one microbatch
 * (forward + backward): t = m x max + (sum - max) / v.
 *
 * With v = 1 this is the 1F1B step, (m - 1) x max + sum: the slowest stage
 * paces the m microbatches in steady state, and fill plus drain cost every
 * other stage once. With v model chunks per rank (Megatron's interleaved
 * schedule) the fill and drain shrink by v: for equal stages it reduces to
 * m x t + (p - 1) x t / v, the bubble of Narayanan et al., SC21, sec. 2.2.2.
 *
 * On 2 and 4 L4 (scripts/layout-calibration/pipeline_ab_results.json) the
 * 1F1B form over MEASURED isolated stage times reproduced every measured step
 * within 1% to 6%. It leaves out communication, the DP all-reduce and the
 * optimizer step.
 *
 * The sum term is the same for every split of the same units, so the split
 * that minimises the slowest stage minimises this at every m and v. The check
 * itself now simulates the schedule (`pipelineSchedule.ts`) and keeps this
 * closed form for when it cannot: unknown m, or interleaved with m not a
 * multiple of pp. The two agree on equal stages and whenever the last stage
 * is the slowest; when an earlier one is, this overcharges the fill (on 2 x
 * H100 the measured fill and drain differ by 44 ms across splits, the
 * simulation by 50 ms, this formula by 13).
 */
export function pipelineStepTime(stageTimes: number[], microbatches: number, virtualStages = 1): number {
  if (!stageTimes.length) return 0;
  const max = Math.max(...stageTimes);
  const sum = stageTimes.reduce((a, b) => a + b, 0);
  return Math.max(1, microbatches) * max + (sum - max) / Math.max(1, virtualStages);
}

/** Smallest microbatch count that brings the bubble to `target` or under. */
export function microbatchesForBubble(pp: number, target: number, virtualStages = 1): number {
  const x = (pp - 1) / Math.max(1, virtualStages);
  return Math.max(1, Math.ceil((x * (1 - target)) / target - 1e-9));
}

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Inverse standard normal CDF (Acklam's rational approximation). */
function invNorm(p: number): number {
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  if (p < pl) { const q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
  if (p > 1 - pl) { const q = Math.sqrt(-2 * Math.log(1 - p)); return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
  const q = p - 0.5, r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

/**
 * E[max over `ranks` of per-rank work] / E[per-rank work], where each rank's
 * work per step is the sum over `perRank` sequences drawn from `hist` of
 * a*len + b*len^2 (the linear layers plus the attention score term), and the
 * same ratio for a token-packed batch: every rank gets the same token budget,
 * filled with whole sequences and the last one cut, so only the quadratic term
 * differs (attention masked per document).
 *
 * Monte Carlo with a fixed seed when the draw count is small enough; above
 * that, a normal approximation of the per-rank sum with Blom's expected-max
 * order statistic. Deterministic either way.
 */
export function seqImbalance(
  hist: Array<{ len: number; count: number }>,
  ranks: number,
  perRank: number,
  a: number,
  b: number,
  seed = 7,
): { expectedMaxOverMean: number; packedEstimate: number; method: 'monte-carlo' | 'normal-approximation' } {
  const total = hist.reduce((s, h) => s + h.count, 0);
  const lens = hist.map(h => h.len);
  const cdf: number[] = [];
  let acc = 0;
  for (const h of hist) { acc += h.count / total; cdf.push(acc); }
  const work = (L: number) => a * L + b * L * L;
  const meanLen = hist.reduce((s, h) => s + h.len * h.count, 0) / total;
  const meanW = hist.reduce((s, h) => s + work(h.len) * h.count, 0) / total;
  const varW = hist.reduce((s, h) => s + (work(h.len) - meanW) ** 2 * h.count, 0) / total;
  const budget = perRank * meanLen;
  if (ranks <= 1) return { expectedMaxOverMean: 1, packedEstimate: 1, method: 'monte-carlo' };
  const draws = ranks * perRank;
  if (draws <= 40_000) {
    const rnd = mulberry32(seed);
    const sample = () => { const u = rnd(); let i = 0; while (i < cdf.length - 1 && u > cdf[i]) i++; return lens[i]; };
    const trials = Math.max(50, Math.min(2000, Math.floor(2_000_000 / draws)));
    let sumRatio = 0, sumPacked = 0;
    for (let t = 0; t < trials; t++) {
      let mx = 0, sm = 0, pmx = 0, psm = 0;
      for (let r = 0; r < ranks; r++) {
        let w = 0;
        for (let k = 0; k < perRank; k++) w += work(sample());
        mx = Math.max(mx, w); sm += w;
        let left = budget, q = 0;
        while (left > 0) { const L = Math.min(sample(), left); q += L * L; left -= L; }
        const pw = a * budget + b * q;
        pmx = Math.max(pmx, pw); psm += pw;
      }
      sumRatio += mx / (sm / ranks);
      sumPacked += pmx / (psm / ranks);
    }
    return { expectedMaxOverMean: sumRatio / trials, packedEstimate: sumPacked / trials, method: 'monte-carlo' };
  }
  const z = invNorm((ranks - 0.375) / (ranks + 0.25));
  const mean = perRank * meanW;
  const ratio = 1 + (z * Math.sqrt(perRank * varW)) / mean;
  const meanL2 = hist.reduce((s, h) => s + h.len * h.len * h.count, 0) / total;
  const varL2 = hist.reduce((s, h) => s + (h.len * h.len - meanL2) ** 2 * h.count, 0) / total;
  const docs = budget / meanLen;
  const pMean = a * budget + b * docs * meanL2;
  const packed = 1 + (z * b * Math.sqrt(docs * varL2)) / pMean;
  return { expectedMaxOverMean: ratio, packedEstimate: packed, method: 'normal-approximation' };
}

// ── The check ────────────────────────────────────────────────────────────────

const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const gb = (x: number) => `${x.toFixed(1)} GB`;

/**
 * Which parts of the cost model to use. Both default on; the calibration
 * scripts turn them off to print what each one changes.
 */
export interface LayoutModelOptions {
  /** Price each GEMM at its own size's efficiency (`gemmEfficiency.ts`) rather than the flat 40%. */
  gemmCurve?: boolean;
  /** Step time from the simulated schedule (`pipelineSchedule.ts`) rather than the closed form. */
  simulateSchedule?: boolean;
  /** Where a bf16 GEMM sits on the FP32-measured curve (see `GemmAxis`). Default 'time'. */
  gemmAxis?: GemmAxis;
  /**
   * 'shape' prices each GEMM from its M x N x K on cards with a sustained
   * matmul number (`GEMM_SHAPE_CARDS`: published, or measured by us for L4),
   * and fused attention at its published or measured utilisation; other cards fall back to the curve. Default
   * 'curve' (the 40% anchor times the NeuSight shape). Opt-in: see
   * scripts/layout-calibration/README.md for why it is not the default.
   */
  gemmModel?: 'curve' | 'shape';
  /**
   * Price everything outside the GEMMs and attention op by op (`nonGemmCost.ts`):
   * bytes at achievable bandwidth plus a launch gap per kernel, under
   * `layout.kernelStack`, plus eager gradient accumulation and the optimizer
   * step. Replaces the memory-bound term. Opt-in; meant to go with
   * `gemmModel: 'shape'` (the curve's 40% anchor already absorbs some of this
   * time). See scripts/layout-calibration/README.md for why it is not the default.
   */
  nonGemm?: boolean;
}

export function checkParallelLayout(model: ModelArchitecture, layout: ParallelLayout, opts: LayoutModelOptions = {}): LayoutReport {
  const useCurve = opts.gemmCurve !== false;
  const checked: string[] = [];
  const skipped: LayoutReport['skipped'] = [];
  const findings: LayoutFinding[] = [];
  const recommendations: string[] = [];
  const add = (f: LayoutFinding) => findings.push(f);

  const tp = Math.max(1, Math.floor(layout.tp || 1));
  const pp = Math.max(1, Math.floor(layout.pp || 1));
  const dp = Math.max(1, Math.floor(layout.dp || 1));
  const cp = Math.max(1, Math.floor(layout.cp ?? 1));
  const ep = Math.max(1, Math.floor(layout.ep ?? 1));
  const micro = Math.max(1, Math.floor(layout.microBatch || 1));
  const seqLen = Math.max(1, Math.floor(layout.seqLen || 1));
  const schedule = layout.schedule ?? '1f1b';
  const v = schedule === 'interleaved' ? Math.max(1, Math.floor(layout.virtualStages ?? 2)) : 1;
  const zero: 0 | 1 | 2 | 3 = layout.fsdp ? 3 : (layout.zeroStage ?? 0);
  const embFirst = layout.embeddingOnFirst !== false;
  const headLast = layout.headOnLast !== false;
  const world = tp * pp * dp * cp;
  const gpu = resolveLayoutGpu(layout.gpu);
  const geo = geometryOf(model);

  // ── 1. Legality ────────────────────────────────────────────────────────────
  if (layout.numGpus != null) {
    checked.push('world-size');
    if (world !== layout.numGpus) {
      add({ rule: 'world-size', severity: 'block', title: `tp x pp x dp x cp = ${world}, but the job has ${layout.numGpus} GPUs`,
        detail: `${tp} x ${pp} x ${dp} x ${cp} = ${world}. The launcher refuses a world size that does not match the process count${world < layout.numGpus ? `, or ${layout.numGpus - world} GPUs sit idle` : ''}.`,
        fix: layout.numGpus % (tp * pp * cp) === 0 ? `Set dp = ${layout.numGpus / (tp * pp * cp)}.` : `Choose tp x pp x cp dividing ${layout.numGpus}.` });
    }
  } else skipped.push({ check: 'world-size', reason: 'numGpus not given; the product tp x pp x dp x cp is taken as the world size.' });

  // One list of legal TP degrees for every TP fix below: whole heads, KV heads
  // divided or exactly replicated, hidden and FFN widths split evenly. A list
  // per rule offered sizes another rule refuses (Qwen2.5-7B: TP 7 divides 28
  // heads but not 4 KV heads or the 18944 FFN).
  const legalTp: number[] = [];
  for (let d = 1; d <= NODE_SIZE; d++) {
    if (geo.numHeads != null && geo.numHeads % d !== 0) continue;
    if (geo.numKVHeads != null && geo.numKVHeads % d !== 0 && d % geo.numKVHeads !== 0) continue;
    if (geo.hidden != null && geo.hidden % d !== 0) continue;
    if (geo.ffn != null && geo.ffn % d !== 0) continue;
    legalTp.push(d);
  }
  const legalTpText = legalTp.length ? legalTp.join(', ') : `none up to ${NODE_SIZE}`;

  if (geo.numHeads != null) {
    checked.push('tp-heads');
    if (geo.numHeads % tp !== 0) {
      add({ rule: 'tp-heads', severity: 'block', title: `TP ${tp} does not divide ${geo.numHeads} attention heads`,
        detail: 'Megatron-style TP gives each rank whole heads; a remainder fails at model construction.',
        fix: `Use a TP degree that passes every TP rule for this model: ${legalTpText}.` });
    }
    if (geo.numKVHeads != null && geo.numKVHeads !== geo.numHeads) {
      checked.push('tp-kv-heads');
      if (geo.numKVHeads % tp !== 0) {
        if (tp % geo.numKVHeads === 0) {
          add({ rule: 'tp-kv-replicated', severity: 'warn', title: `TP ${tp} exceeds ${geo.numKVHeads} KV heads: each KV head is replicated ${tp / geo.numKVHeads}x`,
            detail: 'It runs, but every replica stores and computes the same K and V projections, so the KV weights and KV activations do not shrink past TP = KV heads.',
            fix: `Keep TP at or under ${geo.numKVHeads}, or accept the replication knowingly.` });
        } else {
          add({ rule: 'tp-kv-heads', severity: 'block', title: `TP ${tp} neither divides nor is a multiple of ${geo.numKVHeads} KV heads`,
            detail: 'Grouped-query attention needs whole KV heads per rank or an exact replication factor.',
            fix: `Use a TP degree that passes every TP rule for this model: ${legalTpText}.` });
        }
      }
    }
  } else skipped.push({ check: 'tp-heads', reason: 'no attention layer with a head count in the graph.' });

  if (geo.hidden != null) {
    checked.push('tp-hidden');
    if (geo.hidden % tp !== 0) add({ rule: 'tp-hidden', severity: 'block', title: `TP ${tp} does not divide hidden size ${geo.hidden}`, detail: 'Column- and row-parallel linears split the hidden dimension evenly across ranks.', fix: `Use a TP degree that passes every TP rule for this model: ${legalTpText}.` });
  }
  if (geo.ffn != null) {
    checked.push('tp-ffn');
    if (geo.ffn % tp !== 0) add({ rule: 'tp-ffn', severity: 'block', title: `TP ${tp} does not divide FFN width ${geo.ffn}`, detail: 'The MLP up and down projections are split along the intermediate dimension.', fix: `Use a TP degree that passes every TP rule for this model: ${legalTpText}.` });
  }
  checked.push('tp-node');
  if (tp > NODE_SIZE) {
    add({ rule: 'tp-crosses-node', severity: 'warn', title: `TP ${tp} spans more than one ${NODE_SIZE}-GPU node`,
      detail: 'Every layer does TP all-reduces; past the NVLink domain they run on the node fabric, an order of magnitude slower (the planner caps TP at one node for this reason).',
      fix: `Keep TP at ${NODE_SIZE} or under and move the rest of the split to PP or DP.` });
  } else if (gpu && tp > 1 && geo.ffn != null) {
    const ceiling = tpCeilingFor(gpu, geo.ffn);
    if (tp > ceiling) {
      add({ rule: 'tp-past-link-ceiling', severity: 'info', title: `TP ${tp} is past the ~${ceiling}-way ceiling for FFN width ${geo.ffn} on ${gpu.label}`,
        detail: 'Roofline estimate (scaling-book): past about ffDim x link bandwidth / peak FLOPs ways, the TP collectives cost more than the matmuls they split.',
        fix: `Consider TP ${ceiling} with more PP or DP.` });
    }
  }

  if (geo.numExperts != null) {
    checked.push('ep-experts');
    if (geo.numExperts % ep !== 0) add({ rule: 'ep-experts', severity: 'block', title: `EP ${ep} does not divide ${geo.numExperts} experts`, detail: 'Expert parallelism places whole experts on each rank.', fix: `Use an EP degree dividing ${geo.numExperts}.` });
    if ((dp * cp) % ep !== 0) add({ rule: 'ep-ranks', severity: 'block', title: `EP ${ep} does not divide dp x cp = ${dp * cp}`, detail: 'Expert-parallel groups are carved out of the data- and context-parallel ranks (Megatron-Core).', fix: `Use an EP degree dividing ${dp * cp}.` });
  } else if (ep > 1) {
    add({ rule: 'ep-experts', severity: 'block', title: `EP ${ep} on a graph with no MoE layer`, detail: 'There are no experts to distribute.', fix: 'Set ep = 1.' });
  }

  checked.push('cp-seq');
  if (cp > 1) {
    if (seqLen % cp !== 0) add({ rule: 'cp-seq', severity: 'block', title: `CP ${cp} does not divide sequence length ${seqLen}`, detail: 'Context parallelism gives each rank an equal slice of every sequence.', fix: `Use a sequence length divisible by ${2 * cp}, or a CP degree dividing ${seqLen}.` });
    else if (seqLen % (2 * cp) !== 0) add({ rule: 'cp-causal-balance', severity: 'warn', title: `Sequence length ${seqLen} is not divisible by 2 x CP = ${2 * cp}`, detail: 'Load-balanced causal CP splits each sequence into 2 x CP chunks so every rank gets an early and a late chunk; without it the last rank does most of the attention.', fix: `Pad or choose a sequence length divisible by ${2 * cp}.` });
  }

  // Batch arithmetic.
  let m: number | null = null;
  let globalBatch: number | null = null;
  checked.push('batch-arithmetic');
  if (layout.gradAccum != null) {
    m = layout.gradAccum;
    globalBatch = micro * m * dp;
    if (layout.globalBatch != null && layout.globalBatch !== globalBatch) {
      add({ rule: 'batch-arithmetic', severity: 'block', title: `global batch ${layout.globalBatch} != micro ${micro} x grad-accum ${m} x dp ${dp} = ${globalBatch}`,
        detail: 'Megatron and DeepSpeed both assert this identity at startup.', fix: `Set grad-accum to ${layout.globalBatch / (micro * dp)} if that is an integer, or change the global batch to ${globalBatch}.` });
    }
  } else if (layout.globalBatch != null) {
    globalBatch = layout.globalBatch;
    const q = layout.globalBatch / (micro * dp);
    if (!Number.isInteger(q)) {
      add({ rule: 'batch-arithmetic', severity: 'block', title: `global batch ${layout.globalBatch} is not a multiple of micro ${micro} x dp ${dp} = ${micro * dp}`,
        detail: 'The microbatches per step must be a whole number on every DP rank.', fix: `Use a global batch that is a multiple of ${micro * dp} (e.g. ${Math.max(1, Math.round(q)) * micro * dp}).` });
    } else m = q;
  } else skipped.push({ check: 'batch-arithmetic', reason: 'neither globalBatch nor gradAccum given.' });

  // ── Blocks and stage split ─────────────────────────────────────────────────
  const split = blocksOf(model);
  const resolvedBase = {
    gpu: gpu?.id ?? null, gpuMemoryGb: gpu?.memoryGB ?? null, worldSize: world,
    microbatchesPerStep: m, globalBatch, blocks: split?.blocks.length ?? 0, layersPerStage: null as number[] | null,
    schedule, virtualStages: v, zeroStage: zero,
  };
  if (!gpu) skipped.push({ check: 'stage-memory', reason: `unknown or ambiguous GPU "${layout.gpu}"; one of ${GPU_HARDWARE.map(g => g.id).join(', ')}.` });

  if (!split) {
    skipped.push({ check: 'stage-balance', reason: 'no repeated blocks found in the graph (numbered layer names or block components), so there is nothing to cut into stages.' });
    if (gpu) skipped.push({ check: 'stage-memory', reason: 'needs the stage split.' });
    return finish(null, [], null);
  }

  const nBlocks = split.blocks.length;
  // Units the split counts: blocks, plus the embedding / head when they are
  // counted as layers rather than glued to the end stages.
  const units = nBlocks + (embFirst ? 0 : 1) + (headLast ? 0 : 1);
  checked.push('pp-over-blocks');
  if (pp > units) {
    add({ rule: 'pp-over-blocks', severity: 'block', title: `PP ${pp} is more than the ${nBlocks} blocks`, detail: 'Every stage needs at least one block.', fix: `Use PP ${Math.min(units, 8)} or fewer.` });
  }
  let lps: number[];
  if (layout.layersPerStage) {
    checked.push('layers-per-stage');
    lps = layout.layersPerStage;
    const sum = lps.reduce((a, b) => a + b, 0);
    if (lps.length !== pp || sum !== units) {
      add({ rule: 'layers-per-stage', severity: 'block', title: `layersPerStage [${lps.join(', ')}] does not describe ${pp} stages of ${units} layers`,
        detail: `It has ${lps.length} entries summing to ${sum}; the graph has ${nBlocks} blocks${units !== nBlocks ? ` plus ${units - nBlocks} counted end layer${units - nBlocks > 1 ? 's' : ''}` : ''}, cut into PP ${pp}.`,
        fix: `Give ${pp} positive counts summing to ${units}.` });
    }
  } else {
    lps = evenSplit(units, Math.min(pp, units));
    if (units % pp !== 0 && pp <= units) {
      add({ rule: 'uneven-default-split', severity: 'warn', title: `${units} layers do not divide evenly into PP ${pp}`,
        detail: `Megatron-LM's default split asserts num_layers % pp == 0. The report assumes [${lps.join(', ')}].`,
        fix: 'Set the first and last stage layer counts explicitly (decoder_first/last_pipeline_num_layers) or choose a PP degree dividing the layer count.' });
    }
  }
  if (schedule === 'interleaved') {
    checked.push('interleaved-chunks');
    if (nBlocks % (pp * v) !== 0) {
      add({ rule: 'interleaved-chunks', severity: 'block', title: `${nBlocks} blocks do not split into PP ${pp} x ${v} virtual stages`, detail: 'The interleaved schedule gives each rank v equal model chunks.', fix: `Choose v with ${nBlocks} divisible by ${pp} x v.` });
    }
    if (m != null && pp > 1 && m % pp !== 0) {
      add({ rule: 'interleaved-microbatches', severity: 'warn', title: `${m} microbatches per step is not a multiple of PP ${pp}`, detail: 'Megatron-LM\'s interleaved schedule has required the microbatch count to be divisible by the pipeline size; check your version.', fix: `Use a microbatch count that is a multiple of ${pp}.` });
    }
  }
  if (findings.some(f => f.severity === 'block' && (f.rule === 'pp-over-blocks' || f.rule === 'layers-per-stage'))) {
    return finish(null, [], null);
  }

  // ── Costs per unit ─────────────────────────────────────────────────────────
  const sized = withSeqLen(model, seqLen).model;
  const shapes = propagateShapes(sized).shapes as ShapeMap;
  const hasRope = model.components.some(c => c.type === 'rope');
  const stack: KernelStack = layout.kernelStack ?? 'eager';
  const qkNorm = layout.qkNorm ?? model.components.some(c => c.type === 'qkNorm');
  const ngRate = NONGEMM_RATES[stack];
  const preC = unitCost(split.pre, shapes, false, hasRope, stack, qkNorm);
  const postC = unitCost(split.post, shapes, true, hasRope, stack, qkNorm);
  // A model with tie_word_embeddings (Qwen3-0.6B, Gemma, Llama-3.2-1B) comes
  // out of the HF converter with no LM head node: the weight is the
  // embedding's. The matmul is not shared, and under PP the last stage holds
  // its own copy of the matrix (Megatron keeps the tied embedding on both end
  // stages and all-reduces its gradient), so the head is costed here from the
  // vocabulary and width. Without this a tied model reports a last stage
  // lighter than the first, which is backwards.
  if (postC.logits === 0 && geo.vocab != null && geo.hidden != null) {
    postC.macs += seqLen * geo.hidden * geo.vocab;
    postC.gemms.push(seqLen * geo.hidden * geo.vocab);
    postC.gemmShapes.push({ macs: seqLen * geo.hidden * geo.vocab, m: seqLen, n: geo.vocab, k: geo.hidden });
    postC.logits = seqLen * geo.vocab;
    postC.params += geo.hidden * geo.vocab;
    postC.boundaryElems = Math.max(postC.boundaryElems, seqLen * geo.vocab);
    postC.largest = Math.max(postC.largest, seqLen * geo.vocab);
    postC.ngKernels += GEMM_KERNELS;
    // The converter drops the final norm with the tied head; every decoder has
    // one before the head, so its bytes are priced with the blocks' norm type.
    if (!split.post.some(c => /norm/i.test(c.type))) {
      const normType = split.blocks[0].find(c => /norm/i.test(c.type))?.type;
      postC.memBytes += seqLen * geo.hidden * (normType === 'layerNorm' ? MEM_BYTES_PER_ELEM.layerNorm : normType ? MEM_BYTES_PER_ELEM.rmsNorm : 0);
      const nr = normType === 'layerNorm' ? ngRate.layerNorm : normType ? ngRate.rmsNorm : null;
      if (nr) { postC.ngBytes += seqLen * geo.hidden * nr.bytes; postC.ngKernels += nr.kernels; }
    }
    if (headLast && pp > 1) add({ rule: 'tied-head', severity: 'info', title: 'Tied LM head costed on the last stage',
      detail: `The checkpoint ties the output head to the embedding (${geo.vocab} x ${geo.hidden}). The weight is shared; the matmul and the loss are not, and under PP the last stage keeps its own copy of the matrix.`,
      fix: 'Nothing to change; this says why the last stage is heavier than its block count suggests.' });
  }
  // The loss: memory-bound, priced by bytes. Its FLOPs stay in `flopsPerToken`
  // for the report but not in the time, where they would be counted twice.
  const fusedCe = layout.fusedCrossEntropy === true;
  postC.memBytes += postC.logits * (fusedCe ? MEM_BYTES_PER_ELEM.crossEntropyFused : MEM_BYTES_PER_ELEM.crossEntropy);
  // The non-GEMM model prices the loss the same way: fp32 cast, log_softmax,
  // nll and their backward on the stock path (six kernels), one fused kernel
  // each way otherwise.
  postC.ngBytes += postC.logits * (fusedCe ? MEM_BYTES_PER_ELEM.crossEntropyFused : MEM_BYTES_PER_ELEM.crossEntropy);
  postC.ngKernels += postC.logits > 0 ? (fusedCe ? 2 : 6) : 0;
  const blockC = split.blocks.map(b => unitCost(b, shapes, false, hasRope, stack, qkNorm));
  const recompute = layout.activationCheckpointing ? 4 / 3 : 1; // fwd + bwd(2x) + one more fwd
  const flopsPerTok = (u: UnitCost, isBlock: boolean) => ((6 * u.macs) / seqLen) * (isBlock ? recompute : 1);
  const lossPerTok = (postC.logits / seqLen) * LOSS_FLOPS_PER_LOGIT;
  // Predicted ms for one microbatch on one GPU: matmuls by FLOPs at the MFU
  // anchor, memory-bound ops by bytes at the card's bandwidth. Recompute
  // replays the forward, so a recomputed block's bytes scale like its FLOPs.
  const perGpu = micro / (tp * cp);
  // Each GEMM at its own size's efficiency (`gemmEfficiency.ts`): forward,
  // input-gradient and weight-gradient GEMMs each do the forward's FLOPs, so a
  // GEMM costs 3x its forward time, priced at the forward's size per GPU.
  const useShape = opts.gemmModel === 'shape' && !!gpu && GEMM_SHAPE_MODEL_CARDS.includes(gpu.id);
  const mmMs = (u: UnitCost, isBlock: boolean) => {
    if (!gpu) return 0;
    let t = 0;
    if (useShape) {
      const peak = gpu.bf16TFLOPS * 1e12, bw = gpu.memBandwidthGBs * 1e9, sus = GEMM_SHAPE_CARDS[gpu.id].sustainedOfPeak;
      const tokens = micro / cp;
      for (const g of u.gemmShapes) {
        if (g.m && g.n && g.k) {
          if (g.attn) {
            const a = attentionMs(gpu.id, 3 * 2 * g.macs * perGpu, peak);
            if (a != null) { t += a; continue; }
          }
          // Tokens scale M (micro batch, context parallel); TP splits N for
          // attention heads and column GEMMs, priced the same for row GEMMs.
          const b = (g.batch ?? 1) * (g.attn ? micro / tp : 1);
          const M = g.attn ? g.m / cp : g.m * tokens, N = g.attn ? g.n : g.n / tp, K = g.k;
          // A causal kernel's MACs are about half its full M x N x K x batch.
          const share = g.macs / (g.m * g.n * g.k * (g.batch ?? 1));
          t += share * ((gemmShapeMs(gpu.id, M, N, K, b, peak, bw) ?? 0) + (gemmShapeMs(gpu.id, M, K, N, b, peak, bw) ?? 0) + (gemmShapeMs(gpu.id, K, N, M, b, peak, bw) ?? 0));
        } else {
          t += ((3 * 2 * g.macs * perGpu) / (peak * sus)) * 1e3;
        }
      }
    } else {
      for (const g of u.gemms) t += 3 * gemmMs(useCurve ? gpu.id : '', 2 * g * perGpu, gpu.bf16TFLOPS * 1e12, COMPUTE_BOUND_MFU, opts.gemmAxis);
    }
    return t * (isBlock ? recompute : 1);
  };
  // The opt-in non-GEMM model (`nonGemmCost.ts`): every op outside the GEMMs
  // and the attention kernel by its bytes at achievable bandwidth plus a
  // launch gap per kernel, under the declared kernel stack, plus the eager
  // stack's per-microbatch weight-gradient accumulation (amortised over the
  // step's microbatches). The optimizer step is added to the step below.
  // Only where the shape model prices the GEMMs: the curve's 40% anchor was
  // set against whole steps and already absorbs part of this time (on L4,
  // adding it took the A/B step error from 4.4% to 24.0%).
  const useNonGemm = opts.nonGemm === true && useShape;
  const unitParamsPerGpu = (u: UnitCost) => (u.params - u.expertParams) / tp + u.expertParams / (tp * ep);
  const memMs = (u: UnitCost, isBlock: boolean) => {
    if (!gpu) return 0;
    const rc = isBlock ? recompute : 1;
    if (!useNonGemm) return ((u.memBytes * rc * perGpu) / (gpu.memBandwidthGBs * 1e9 * MEM_BW_EFFICIENCY)) * 1e3;
    const mb = m ?? 1;
    const accum = mb > 1 ? GRAD_ACCUM_BYTES_PER_PARAM[stack] * unitParamsPerGpu(u) * (mb - 1) / mb : 0;
    return nonGemmMs(u.ngBytes * rc * perGpu + accum, u.ngKernels * rc, gpu.memBandwidthGBs);
  };
  const costBasis: 'time' | 'flops' = gpu ? 'time' : 'flops';
  // The cost the balance and the partition compare: predicted time on a known
  // card, FLOPs otherwise (the old model, which understates the loss).
  const unitCostOf = (u: UnitCost, kind: 'pre' | 'block' | 'post') => {
    const isBlock = kind === 'block';
    if (costBasis === 'time') return mmMs(u, isBlock) + memMs(u, isBlock);
    return flopsPerTok(u, isBlock) + (kind === 'post' ? lossPerTok : 0);
  };
  const preF = flopsPerTok(preC, false);
  const postF = flopsPerTok(postC, false) + lossPerTok;
  const unitF: number[] = [];   // FLOPs per token, for the report
  const unitW: number[] = [];   // the balance cost
  const unitList: Array<{ kind: 'pre' | 'block' | 'post'; c: UnitCost; i?: number }> = [];
  if (!embFirst) { unitF.push(preF); unitW.push(unitCostOf(preC, 'pre')); unitList.push({ kind: 'pre', c: preC }); }
  blockC.forEach((c, i) => { unitF.push(flopsPerTok(c, true)); unitW.push(unitCostOf(c, 'block')); unitList.push({ kind: 'block', c, i }); });
  if (!headLast) { unitF.push(postF); unitW.push(unitCostOf(postC, 'post')); unitList.push({ kind: 'post', c: postC }); }
  const head0F = embFirst ? preF : 0, tailF = headLast ? postF : 0;
  const head0W = embFirst ? unitCostOf(preC, 'pre') : 0, tailW = headLast ? unitCostOf(postC, 'post') : 0;

  const stageRanges: Array<[number, number]> = [];
  { let s = 0; for (const n of lps) { stageRanges.push([s, s + n]); s += n; } }
  const stageSum = (sizes: number[], per: number[], h0: number, tk: number) => {
    const out: number[] = []; let s = 0;
    sizes.forEach((n, k) => {
      let f = 0; for (let j = s; j < s + n; j++) f += per[j];
      if (k === 0) f += h0;
      if (k === sizes.length - 1) f += tk;
      out.push(f); s += n;
    });
    return out;
  };

  // ── 2. Stage balance ───────────────────────────────────────────────────────
  const sf = stageSum(lps, unitF, head0F, tailF);
  const sw = stageSum(lps, unitW, head0W, tailW);
  const mean = sw.reduce((a, b) => a + b, 0) / sw.length;
  const maxW = Math.max(...sw);
  const slowest = sw.indexOf(maxW);
  // The step: the simulated schedule when the microbatch count is known and
  // the schedule can be built (interleaved needs m divisible by pp), else the
  // closed form. The two agree on equal stages and when the last stage is the
  // slowest; when an earlier stage is, the closed form overcharges the fill.
  const simulated = opts.simulateSchedule !== false && m != null && pp > 1 && (v === 1 || m % pp === 0);
  // Under the non-GEMM model the step also carries the optimizer: every stage
  // steps its own parameters after the flush, so the slowest one is added.
  const optMsOf = (u: UnitCost) => (useNonGemm && gpu ? nonGemmMs(OPTIMIZER_BYTES_PER_PARAM[stack] * unitParamsPerGpu(u) / (zero >= 1 ? dp * cp : 1), 0, gpu.memBandwidthGBs) : 0);
  const unitO = unitList.map(x => optMsOf(x.c));
  const optOf = (sizes: number[]) => (useNonGemm ? Math.max(...stageSum(sizes, unitO, embFirst ? optMsOf(preC) : 0, headLast ? optMsOf(postC) : 0)) : 0);
  const optNow = optOf(lps);
  const pipeOf = (stages: number[]) => (m == null ? null : simulated ? simulatedStepTime(stages, m, v) : pipelineStepTime(stages, m, v));
  const stepOf = (stages: number[], opt = optNow) => { const t = pipeOf(stages); return t == null ? null : t + opt; };
  const minMax = pp > 1 ? optimalPartition(unitW, pp, head0W, tailW) : null;
  // Under the closed form the min-max split is also the fastest (the sum term
  // is the same for every split). Under the simulated schedule it need not
  // be, so the split is chosen by simulated step, starting from the min-max one.
  const best = minMax && simulated ? splitBySchedule(unitW, pp, head0W, tailW, st => stepOf(st)!, minMax, m!) : minMax;
  const bestW = best ? stageSum(best, unitW, head0W, tailW) : sw;
  const bestMax = Math.max(...bestW);
  const balanced = sw.map(() => mean);
  const curStep = stepOf(sw), balStep = stepOf(balanced), bestStep = best ? stepOf(bestW, optOf(best)) : stepOf(bestW);
  const improves = best != null && (simulated && curStep != null && bestStep != null ? bestStep < curStep * (1 - 1e-9) : bestMax < maxW * (1 - 1e-9));
  const asymptoticSlowdown = maxW / mean - 1;
  const imbalance: NonNullable<LayoutReport['imbalance']> = {
    costBasis,
    maxOverMean: maxW / mean,
    slowestStage: slowest,
    estStepSlowdown: curStep != null && balStep != null ? curStep / balStep - 1 : asymptoticSlowdown,
    asymptoticSlowdown,
    step: {
      microbatches: m,
      formula: m == null ? 'max / mean (microbatches per step unknown, so fill and drain are left out and this overstates the gap)'
        : simulated ? `${v > 1 ? `interleaved schedule with v = ${v}` : '1F1B schedule'} simulated op by op, a port of Primus's simulator, m = ${m}, forward a third of each stage`
          : (v > 1 ? `t = m x max + (sum - max) / v, m = ${m}, v = ${v} (interleaved)` : `t = m x max + (sum - max), m = ${m} (1F1B)`),
      currentMs: costBasis === 'time' ? curStep : null,
      balancedMs: costBasis === 'time' ? balStep : null,
    },
    rebalanced: best && improves
      ? {
        layersPerStage: best,
        maxOverMean: bestMax / mean,
        estStepSpeedup: curStep != null && bestStep != null ? curStep / bestStep - 1 : maxW / bestMax - 1,
        asymptoticSpeedup: maxW / bestMax - 1,
        stepMs: costBasis === 'time' ? bestStep : null,
      }
      : null,
  };
  const costWord = costBasis === 'time' ? 'predicted time' : 'FLOPs';
  if (pp > 1) {
    checked.push('stage-balance');
    const what = slowest === pp - 1 && headLast ? ' (it also carries the LM head and the loss)' : slowest === 0 && embFirst ? ' (it also carries the embedding)' : '';
    if (imbalance.estStepSlowdown > 0.03) {
      const reb = imbalance.rebalanced;
      const per = costBasis === 'time' ? `Per-stage predicted ms per microbatch: ${sw.map(x => x.toFixed(1)).join(' | ')}.` : `Per-stage FLOPs/token: ${sf.map(x => fmtFlops(x)).join(' | ')} (unknown card, so FLOPs stand in for time and the memory-bound loss is understated).`;
      add({ rule: 'stage-imbalance', severity: imbalance.estStepSlowdown >= STRAGGLE_THRESHOLD && reb && reb.estStepSpeedup > 0.03 ? 'warn' : 'info',
        title: `Stage ${slowest} has ${pct(asymptoticSlowdown)} more ${costWord} than the mean stage${what}`,
        detail: `${per} Every microbatch waits on the slowest stage, so ${m != null ? `at ${m} microbatches per step the predicted step is ${pct(imbalance.estStepSlowdown)} longer than a perfectly balanced split (${imbalance.step.formula})` : `the step is up to ${pct(imbalance.estStepSlowdown)} longer than a perfectly balanced split (microbatches per step unknown; the fill and drain that shrink this are left out)`}. `
          + 'Predicted from the graph, not measured.',
        fix: reb ? `layersPerStage ${reb.layersPerStage.join(',')}: predicted ${pct(reb.estStepSpeedup)} faster steps${m != null ? ` at ${m} microbatches` : ''} (${pct(reb.asymptoticSpeedup)} as microbatches grow).` : 'No contiguous split of whole blocks does better; consider moving the loss onto its own layer (account_for_loss_in_pipeline_split).' });
    }
    if (imbalance.rebalanced) {
      recommendations.push(`Rebalance: layersPerStage ${imbalance.rebalanced.layersPerStage.join(',')} (now ${lps.join(',')}); slowest stage drops from ${imbalance.maxOverMean.toFixed(2)}x to ${imbalance.rebalanced.maxOverMean.toFixed(2)}x the mean, predicted ${pct(imbalance.rebalanced.estStepSpeedup)} faster per step${m != null ? ` at ${m} microbatches` : ''}.`);
    }
  } else skipped.push({ check: 'stage-balance', reason: 'PP 1: one stage, nothing to balance.' });

  // ── 3. Bubble ──────────────────────────────────────────────────────────────
  let bubble: LayoutReport['bubble'] = null;
  if (pp > 1 && m == null) {
    skipped.push({ check: 'pipeline-bubble', reason: 'the microbatches per step are unknown (no readable globalBatch or gradAccum); per-stage memory assumes at least PP microbatches in flight.' });
  } else if (pp > 1 && m != null) {
    const mb = m;
    const frac = bubbleFraction(pp, mb, v);
    const need = microbatchesForBubble(pp, BUBBLE_WARN, v);
    bubble = { fraction: frac, microbatches: mb, microbatchesForTarget: frac > BUBBLE_WARN ? need : null };
    checked.push('pipeline-bubble');
    if (frac > BUBBLE_WARN) {
      add({ rule: 'pipeline-bubble', severity: 'warn', title: `Pipeline bubble is ${pct(frac)} of each step`,
        detail: `${schedule === 'interleaved' ? `Interleaved (v=${v})` : '1F1B'} with PP ${pp} and ${mb} microbatch${mb === 1 ? '' : 'es'} per step: (p-1)${v > 1 ? '/v' : ''} / (m + (p-1)${v > 1 ? '/v' : ''}). Every GPU idles this share of the step.`,
        fix: `Use at least ${need} microbatches per step (raise grad-accum, lower micro-batch, or lower DP) to bring it under ${pct(BUBBLE_WARN)}${schedule === '1f1b' && pp > 2 ? '; the interleaved schedule also divides it by its virtual stages' : ''}.` });
      recommendations.push(`Bubble: ${need}+ microbatches per step brings it from ${pct(frac)} to under ${pct(BUBBLE_WARN)}.`);
    }
  }

  // ── 4. Per-stage memory ────────────────────────────────────────────────────
  const shardDp = dp * cp;
  const stateBytesPerParam = W_BYTES / (zero >= 3 ? shardDp : 1) + G_BYTES / (zero >= 2 ? shardDp : 1) + O_BYTES / (zero >= 1 ? shardDp : 1);
  const actFactor = (micro * ACT_BYTES) / (tp * cp) / 1e9; // sequence parallel assumed with TP
  const stages: LayoutStage[] = [];
  for (let k = 0; k < lps.length; k++) {
    const [s, e] = stageRanges[k];
    const parts = unitList.slice(s, e);
    if (k === 0 && embFirst) parts.unshift({ kind: 'pre', c: preC });
    if (k === lps.length - 1 && headLast) parts.push({ kind: 'post', c: postC });
    const blocksHere = parts.filter(p => p.kind === 'block').map(p => p.i! + 1);
    const extras = parts.filter(p => p.kind !== 'block').map(p => (p.kind === 'pre' ? 'embedding' : 'head+loss'));
    const params = parts.reduce((a, p) => a + p.c.params, 0);
    const expert = parts.reduce((a, p) => a + p.c.expertParams, 0);
    const paramsPerGpu = (params - expert) / tp + expert / (tp * ep);
    const stateGb = (paramsPerGpu * stateBytesPerParam * OPTIMIZER_K) / 1e9;
    // Activations for one microbatch on this stage. Under full recompute a
    // block keeps only its input; one block's full set is live while it
    // recomputes.
    let actElems = 0, largest = 0, maxBlock = 0;
    for (const p of parts) {
      largest = Math.max(largest, p.c.largest);
      if (layout.activationCheckpointing && p.kind === 'block') { actElems += p.c.boundaryElems * OUTPUT_K; maxBlock = Math.max(maxBlock, p.c.actElems); }
      else actElems += p.c.actElems;
    }
    actElems += maxBlock;
    const actPerMb = (actElems * actFactor);
    const transientGb = largest * TRANSIENT_K * actFactor;
    const mb = m ?? pp;
    const inflightBase = schedule === 'interleaved' ? (pp - k) * (1 + (pp - 1) / (pp * v)) : pp - k;
    const inflight = Math.min(mb * v, Math.max(1, inflightBase));
    // The stock loss upcasts the whole seq x vocab logits to fp32 and keeps that
    // and its gradient alive through the backward of the loss (2 x 4 bytes per
    // logit). One microbatch at a time reaches the loss, under 1F1B as under
    // grad accumulation. Measured on 2 and 4 L4: without this term the last
    // stage came in 2.7 to 2.9 GB over the point estimate, and above the upper
    // bound on a 9,9,9,1 split.
    const hasLoss = parts.some(p => p.kind === 'post');
    const lossLogitsGb = hasLoss && !fusedCe ? (2 * postC.logits * 4 * micro) / (tp * cp) / 1e9 : 0;
    const peak = stateGb + actPerMb * inflight + transientGb + lossLogitsGb;
    const flopsHere = sf[k];
    const mm = gpu ? parts.reduce((a, p) => a + mmMs(p.c, p.kind === 'block'), 0) : null;
    const mem = gpu ? parts.reduce((a, p) => a + memMs(p.c, p.kind === 'block'), 0) : null;
    const memBytes = parts.reduce((a, p) => a + p.c.memBytes * (p.kind === 'block' ? recompute : 1), 0) * perGpu;
    stages.push({
      index: k,
      layers: { first: blocksHere.length ? blocksHere[0] : null, last: blocksHere.length ? blocksHere[blocksHere.length - 1] : null, count: blocksHere.length, extras },
      params,
      flopsPerToken: flopsHere,
      estMsPerMicrobatch: mm != null && mem != null ? mm + mem : null,
      msBreakdown: mm != null && mem != null ? { matmul: mm, memoryBound: mem } : null,
      memBoundGbPerMicrobatch: memBytes / 1e9,
      activationGbPerMicrobatch: actPerMb,
      lossLogitsGb,
      inFlightMicrobatches: Math.round(inflight * 100) / 100,
      stateGbPerGpu: stateGb,
      peakGbPerGpu: peak,
      peakGbUpperPerGpu: upperPeakGb(peak),
      fitsGpu: gpu ? fitVerdict(peak, params, gpu.memoryGB) : null,
    });
  }
  if (gpu) {
    checked.push('stage-memory');
    const over = stages.filter(s => s.fitsGpu === 'does_not_fit');
    const border = stages.filter(s => s.fitsGpu === 'borderline');
    if (over.length) {
      const w = over.reduce((a, b) => (b.peakGbPerGpu > a.peakGbPerGpu ? b : a));
      add({ rule: 'stage-memory', severity: 'block', title: `Stage ${over.map(s => s.index).join(', ')} does not fit ${gpu.label}: ${gb(w.peakGbPerGpu)} per GPU on stage ${w.index}`,
        detail: `Weights, gradients and Adam state ${gb(w.stateGbPerGpu)} (ZeRO ${zero}, TP ${tp}${ep > 1 ? `, EP ${ep}` : ''}) plus activations for ${w.inFlightMicrobatches} in-flight microbatch${w.inFlightMicrobatches === 1 ? '' : 'es'} at ${gb(w.activationGbPerMicrobatch)} each. Derived, with the same per-layer terms as the training-peak estimate.`,
        fix: memoryFix(zero, layout.activationCheckpointing, micro, tp, pp) });
    } else if (border.length) {
      add({ rule: 'stage-memory-borderline', severity: 'warn', title: `Stage ${border.map(s => s.index).join(', ')} is borderline on ${gpu.label}`,
        detail: 'The point estimate fits, the calibrated upper bound (x1.43, 95% of held-out runs) with 1.15x headroom does not. Measure once before reserving the full job.',
        fix: memoryFix(zero, layout.activationCheckpointing, micro, tp, pp) });
    }
  }

  // ── 5. Sequence-length imbalance across DP ranks ───────────────────────────
  let dpSeq: LayoutReport['dpSeqImbalance'];
  if (!layout.seqLenHistogram?.length) {
    skipped.push({ check: 'dp-seq-imbalance', reason: 'no sequence-length histogram given (seqLenHistogram / --seq-hist); padded or packed fixed-length batches are assumed.' });
  } else if (dp <= 1) {
    skipped.push({ check: 'dp-seq-imbalance', reason: 'DP 1: no ranks to wait on each other.' });
  } else {
    checked.push('dp-seq-imbalance');
    // work(len) = a*len + b*len^2 from the graph itself: forward MACs at two lengths.
    const fAt = (L: number) => {
      const sh = propagateShapes(withSeqLen(model, L).model).shapes as ShapeMap;
      let s = 0;
      for (const c of model.components) {
        const x = sh.get(c.id);
        s += estimateLayerFlops(c.type, (c.params ?? {}) as Record<string, unknown>, (x?.in ?? []) as number[], (x?.out ?? []) as number[]) || 0;
      }
      return s;
    };
    const T = Math.max(2, seqLen - (seqLen % 2));
    const f1 = fAt(T), f2 = fAt(T / 2);
    const b = Math.max(0, (2 * (f1 - 2 * f2)) / (T * T));
    const a = Math.max(0, (f1 - b * T * T) / T);
    const r = seqImbalance(layout.seqLenHistogram, dp, micro * (m ?? 1), a, b);
    dpSeq = { expectedMaxOverMean: r.expectedMaxOverMean, estSlowdown: r.expectedMaxOverMean - 1, packedEstimate: r.packedEstimate, method: r.method };
    if (dpSeq.estSlowdown > SEQ_IMBALANCE_WARN) {
      add({ rule: 'dp-seq-imbalance', severity: 'warn', title: `Uneven sequence lengths make the slowest of ${dp} DP ranks ~${pct(dpSeq.estSlowdown)} slower than the mean`,
        detail: `Each rank draws ${micro * (m ?? 1)} sequences per step from your histogram; work per sequence is modelled as a*len + b*len^2 from this graph's FLOPs (attention is the len^2 term). Every rank waits for the slowest at the gradient all-reduce. ${r.method === 'monte-carlo' ? 'Monte Carlo, fixed seed' : 'Normal approximation'}; derived, not measured.`,
        fix: `Pack sequences to a fixed token budget per rank (with per-document attention masking), predicted ${pct(dpSeq.packedEstimate - 1)}; or bucket by length so ranks in a step draw similar lengths.` });
      recommendations.push(`Sequence packing: slowest-rank overhead ${pct(dpSeq.estSlowdown)} -> ${pct(dpSeq.packedEstimate - 1)} (predicted).`);
    }
  }

  return finish(imbalance, stages, bubble, dpSeq);

  function finish(imb: LayoutReport['imbalance'], st: LayoutStage[], bub: LayoutReport['bubble'], seq?: LayoutReport['dpSeqImbalance']): LayoutReport {
    const order = { block: 0, warn: 1, info: 2 } as const;
    findings.sort((x, y) => order[x.severity] - order[y.severity]);
    return {
      checked, skipped, findings,
      resolved: { ...resolvedBase, layersPerStage: st.length ? lps : null },
      stages: st, imbalance: imb, bubble: bub,
      ...(seq ? { dpSeqImbalance: seq } : {}),
      recommendations, basis: LAYOUT_BASIS,
    };
  }
}

function memoryFix(zero: number, ac: boolean | undefined, micro: number, tp: number, pp: number): string {
  const opts: string[] = [];
  if (zero < 1) opts.push('ZeRO-1 / distributed optimizer (shards the 8 bytes/param of Adam state across DP)');
  if (!ac) opts.push('activation checkpointing');
  if (micro > 1) opts.push('a smaller micro-batch');
  if (tp < NODE_SIZE) opts.push(`TP ${tp * 2}`);
  opts.push(`PP ${pp * 2}`);
  return `Options, cheapest first: ${opts.join('; ')}.`;
}


/** "1.23 GFLOP" style, for FLOPs (not MACs). */
export function fmtFlops(f: number): string {
  if (f >= 1e12) return `${(f / 1e12).toFixed(2)} TFLOP`;
  if (f >= 1e9) return `${(f / 1e9).toFixed(2)} GFLOP`;
  if (f >= 1e6) return `${(f / 1e6).toFixed(1)} MFLOP`;
  return `${Math.round(f)} FLOP`;
}

/** Plain-text rendering for the CLI. */
export function renderLayoutText(r: LayoutReport, name = 'model'): string {
  const L: string[] = [];
  const res = r.resolved;
  L.push(`Parallel layout check: ${name}`);
  L.push(`  ${res.worldSize} GPUs${res.gpu ? ` (${res.gpu}, ${res.gpuMemoryGb} GB)` : ''}, ${res.blocks} blocks, schedule ${res.schedule}${res.virtualStages > 1 ? ` v=${res.virtualStages}` : ''}, ZeRO ${res.zeroStage}`
    + `${res.microbatchesPerStep != null ? `, ${res.microbatchesPerStep} microbatches/step` : ''}${res.globalBatch != null ? `, global batch ${res.globalBatch}` : ''}`);
  if (r.stages.length) {
    L.push('');
    const head = ['stage', 'blocks', 'extra', 'params', 'FLOPs/tok', 'ms/mb*', 'mem-bound', 'vs mean', 'act/mb', 'in-flight', 'peak/GPU', 'upper', 'fits'];
    const byTime = r.stages.every(s => s.estMsPerMicrobatch != null);
    const cost = (s: LayoutStage) => (byTime ? s.estMsPerMicrobatch! : s.flopsPerToken);
    const mean = r.stages.reduce((a, s) => a + cost(s), 0) / r.stages.length;
    const rows = r.stages.map(s => [
      String(s.index),
      s.layers.count ? `${s.layers.first}-${s.layers.last} (${s.layers.count})` : '-',
      s.layers.extras.join('+') || '-',
      s.params >= 1e9 ? `${(s.params / 1e9).toFixed(2)}B` : `${(s.params / 1e6).toFixed(0)}M`,
      fmtFlops(s.flopsPerToken),
      s.estMsPerMicrobatch != null ? s.estMsPerMicrobatch.toFixed(0) : '-',
      s.msBreakdown && s.estMsPerMicrobatch ? `${Math.round((s.msBreakdown.memoryBound / s.estMsPerMicrobatch) * 100)}%` : '-',
      `${(cost(s) / mean).toFixed(2)}x`,
      gb(s.activationGbPerMicrobatch),
      String(s.inFlightMicrobatches),
      gb(s.peakGbPerGpu),
      gb(s.peakGbUpperPerGpu),
      s.fitsGpu == null ? 'n/a' : s.fitsGpu === 'does_not_fit' ? 'NO' : s.fitsGpu,
    ]);
    const w = head.map((h, i) => Math.max(h.length, ...rows.map(row => row[i].length)));
    const line = (cells: string[]) => '  ' + cells.map((c, i) => (i <= 2 ? c.padEnd(w[i]) : c.padStart(w[i]))).join('  ');
    L.push(line(head));
    for (const row of rows) L.push(line(row));
    L.push(`  * predicted fwd+bwd ms per microbatch per GPU: matmuls at up to ${Math.round(COMPUTE_BOUND_MFU * 100)}% of peak FLOPs (less for short GEMMs${r.resolved.gpu && GEMM_CURVE_CARDS.includes(r.resolved.gpu) ? `, from a measured curve for this card` : ', no measured curve for this card so flat'}) plus memory-bound bytes (the mem-bound share) at ${Math.round(MEM_BW_EFFICIENCY * 100)}% of memory bandwidth. Not measured.`);
    const loss = r.stages.find(s => s.lossLogitsGb > 0);
    if (loss) L.push(`  Stage ${loss.index}'s peak includes ${gb(loss.lossLogitsGb)} of fp32 logits and their gradient for the loss (--fused-ce if the loss is fused or chunked).`);
  }
  if (r.imbalance) {
    const im = r.imbalance;
    const unit = im.costBasis === 'time' ? 'predicted time' : 'FLOPs (unknown card)';
    L.push('');
    L.push(`  Balance: slowest stage ${im.slowestStage} at ${im.maxOverMean.toFixed(2)}x the mean stage's ${unit}.`);
    if (im.step.microbatches != null) {
      const ms = im.step.currentMs != null && im.step.balancedMs != null ? `: ${im.step.currentMs.toFixed(0)} ms vs ${im.step.balancedMs.toFixed(0)} ms balanced` : '';
      L.push(`  Predicted step at ${im.step.microbatches} microbatches (${im.step.formula.replace(/, m = \d+.*$/, '')})${ms}, ${pct(im.estStepSlowdown)} slower than a perfect split (${pct(im.asymptoticSlowdown)} as microbatches grow).`);
    } else {
      L.push(`  Microbatches per step unknown: up to ${pct(im.estStepSlowdown)} slower than a perfect split, the asymptotic ratio, which overstates the gap at small microbatch counts.`);
    }
    if (im.rebalanced) {
      const rb = im.rebalanced;
      L.push(`  Rebalanced split ${rb.layersPerStage.join(',')}: ${rb.maxOverMean.toFixed(2)}x, predicted ${pct(rb.estStepSpeedup)} faster per step${im.step.microbatches != null ? ` at ${im.step.microbatches} microbatches${rb.stepMs != null ? ` (${rb.stepMs.toFixed(0)} ms)` : ''}; ${pct(rb.asymptoticSpeedup)} as microbatches grow` : ''}.`);
    }
  }
  if (r.bubble) L.push(`  Bubble: ${pct(r.bubble.fraction)} at ${r.bubble.microbatches} microbatch${r.bubble.microbatches === 1 ? '' : 'es'}/step${r.bubble.microbatchesForTarget ? ` (${r.bubble.microbatchesForTarget}+ for under ${pct(BUBBLE_WARN)})` : ''}.`);
  if (r.dpSeqImbalance) L.push(`  DP sequence imbalance: slowest rank ${r.dpSeqImbalance.expectedMaxOverMean.toFixed(3)}x the mean; packed ${r.dpSeqImbalance.packedEstimate.toFixed(3)}x (${r.dpSeqImbalance.method}).`);
  L.push('');
  if (!r.findings.length) L.push('  No findings on the checks that ran.');
  for (const f of r.findings) {
    L.push(`  ${f.severity.padEnd(5)} ${f.title}`);
    L.push(`        ${f.detail}`);
    L.push(`        fix: ${f.fix}`);
  }
  L.push('');
  L.push(`  checked: ${r.checked.join(', ') || 'none'}`);
  for (const s of r.skipped) L.push(`  skipped ${s.check}: ${s.reason}`);
  L.push('');
  L.push(`  ${r.basis}`);
  return L.join('\n') + '\n';
}
