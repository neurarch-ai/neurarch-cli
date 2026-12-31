/**
 * trainingMemory: what a training step holds in GPU memory, as three numbers
 * with their provenance, and where in the step it peaks.
 *
 * Pre-flight used to size a run as `params x 16 B x 1.3`: weights, gradients
 * and Adam state, plus a 30% guess for everything else. It ignored the batch,
 * the precision and every activation, so a 2M-parameter CNN at batch 4096 and
 * at batch 1 got the same answer. This module replaces the guess with a
 * replay of one step.
 *
 * ── What is counted ──────────────────────────────────────────────────────────
 *
 * 1. Model states, by optimizer and precision: weights, gradients, optimizer
 *    state, and (under mixed precision) the 16-bit weight copies autocast makes
 *    and the matmul saves for backward.
 * 2. Activations, per node: the tensors each op keeps for its backward. This
 *    generalises Korthikanti et al. (arXiv 2205.05198), whose transformer layer
 *    is sbh(34 + 5as/h) bytes, to any graph: a Linear keeps its input, GELU its
 *    input, ReLU and softmax their output, dropout a one-byte mask, a norm its
 *    input. Applied to a transformer layer this reproduces the paper's terms;
 *    applied to a CNN it needs no transformer assumption. Dtypes follow the
 *    CUDA autocast lists: a matmul casts its input to 16 bits and saves the
 *    copy, a norm and a softmax run in fp32, an add promotes.
 * 3. A fixed CUDA context overhead, reported separately because no estimator
 *    counts it and `max_memory_allocated` does not see it.
 *
 * ── Peak, not sum ────────────────────────────────────────────────────────────
 *
 * Each tensor gets a lifetime over the step (forward in topological order, the
 * loss, backward in reverse, the optimizer step). A tensor nobody saves dies
 * after its last consumer runs forward; a saved one dies after the backward of
 * the earliest node that saved it. Parameter gradients appear as backward
 * reaches their layer and live until the step. The peak is the largest sum of
 * live bytes at any point, which is where xMem (arXiv 2510.21048) puts the
 * accuracy of a memory estimate: at the moment, not in the total. Shared
 * tensors are counted once, which is the other thing a sum gets wrong.
 *
 * ── What it does not do ──────────────────────────────────────────────────────
 *
 * No allocator simulation (block rounding, fragmentation), no kernel
 * workspaces, no data loader buffers. Unknown layer types fall back to the
 * output plus one intermediate per weight matrix. The numbers are arithmetic
 * on the graph and say nothing about accuracy.
 *
 * Pure: no I/O. Imports nothing from `modelPlan.ts`, which imports
 * `preflightReport.ts`, which imports this.
 */
import type { MLComponent, ModelArchitecture } from '@/types';
import { withTiedHead } from './tiedHead';
import { propagateShapes } from './shapeInference';
import { estimateLayerParams } from './paramEstimator';

export type TrainPrecision = 'bf16-mixed' | 'fp16-mixed' | 'fp32' | 'bf16';
export type TrainOptimizer = 'adamw' | 'adam' | 'sgd' | 'sgd-momentum';

export const DEFAULT_PRECISION: TrainPrecision = 'bf16-mixed';
export const DEFAULT_OPTIMIZER: TrainOptimizer = 'adamw';

/**
 * The CUDA context and the kernels it loads, outside every allocator count.
 * About 300 to 500 MB with lazy module loading, about 0.67 GB without, and
 * 0.9 to 1.1 GB reported for some PyTorch builds. 1 GB is the conservative
 * end of those reports, not a measurement of any one machine.
 */
export const CUDA_CONTEXT_GB = 1;
export const CUDA_CONTEXT_SOURCE = 'CUDA context, not counted by any allocator: about 0.3 to 0.5 GB with lazy loading, up to about 1.1 GB on some PyTorch builds; 1 GB assumed';

type ShapeMap = Map<string, { in?: number[] | null; out?: number[] | null } | undefined>;
type Dtype = 'f32' | 'half' | 'i64' | 'bool';

const BYTES: Record<Dtype, number> = { f32: 4, half: 2, i64: 8, bool: 1 };

export interface TrainingMemoryOptions {
  batchSize?: number;
  precision?: TrainPrecision;
  optimizer?: TrainOptimizer;
  /**
   * Whether an attention layer materialises and keeps its score matrix
   * (eager). False is SDPA / flash, which keep only a log-sum-exp per row.
   * Defaults to fused for every layer.
   */
  storesScores?: (c: MLComponent) => boolean;
  /**
   * The loss the step ends in. Cross-entropy (the default) keeps an fp32
   * log-softmax of the output; 'mean' is a plain reduction that keeps nothing,
   * which is what the memory calibration harness ran.
   */
  loss?: 'cross-entropy' | 'mean';
}

export interface ModelStates {
  /** Weights in their storage precision. */
  weightsGb: number;
  gradsGb: number;
  optimizerGb: number;
  /** Bytes per parameter for the three above, e.g. 16 for AdamW over fp32 weights. */
  bytesPerParam: number;
}

export interface TrainingMemory {
  params: number;
  batchSize: number;
  precision: TrainPrecision;
  optimizer: TrainOptimizer;
  /** Weights + gradients + optimizer state, all resident: the "model states" DeepSpeed counts. */
  modelStates: ModelStates;
  modelStatesGb: number;
  /** Activation-side bytes live at the peak: saved tensors, gradients in flight, 16-bit weight copies. */
  activationsGb: number;
  /** Parameter-side bytes live at the peak (states present at that moment, plus optimizer temporaries). */
  statesAtPeakGb: number;
  /** statesAtPeakGb + activationsGb: what `torch.cuda.max_memory_allocated` would report. */
  peakGb: number;
  overheadGb: number;
  /** peakGb + overheadGb: what the card must hold. */
  totalGb: number;
  /** Where in the step the peak falls. */
  peakAt: 'forward' | 'loss' | 'backward' | 'optimizer-step';
  /** The layer running at the peak, when the peak falls inside forward or backward. */
  peakLayer: string | null;
  /** Sum of every saved tensor at the batch, for comparison with the peak; GB. */
  savedSumGb: number;
  /** The largest single layer's parameter count (the ZeRO-3 gather bound). */
  largestLayerParams: number;
  /** True when at least one layer's output shape propagated. False means activations are unknown and counted as zero. */
  activationsKnown: boolean;
  /** Layers sized by the fallback (output + one intermediate per weight matrix). */
  fallbackLayers: number;
}

// ── Model states ─────────────────────────────────────────────────────────────

/**
 * Bytes per parameter for weights, gradients and optimizer state.
 *
 * Mixed precision keeps fp32 master weights and fp32 gradients (PyTorch AMP);
 * the 16-bit copies are transient and counted with activations. Pure bf16
 * stores everything at 2 bytes, optimizer moments included.
 */
export function stateBytes(precision: TrainPrecision, optimizer: TrainOptimizer): { weight: number; grad: number; optim: number; stepTemp: number } {
  const w = precision === 'bf16' ? 2 : 4;
  const g = w;
  const moments = optimizer === 'adam' || optimizer === 'adamw' ? 2 : optimizer === 'sgd-momentum' ? 1 : 0;
  // torch's multi-tensor Adam materialises sqrt(exp_avg_sq) for every
  // parameter at once (`_foreach_sqrt`), one more weight-sized buffer at the
  // step. SGD updates in place.
  const stepTemp = optimizer === 'adam' || optimizer === 'adamw' ? w : 0;
  return { weight: w, grad: g, optim: moments * w, stepTemp };
}

// ── ZeRO / FSDP ──────────────────────────────────────────────────────────────

export interface ShardedEstimate {
  gpus: number;
  /** Model-state GB per card, from DeepSpeed's estimator formulas. */
  zero2Gb: number;
  zero3Gb: number;
  /** Activations are not sharded by ZeRO: each card holds its own micro-batch's. */
  activationsGb: number;
}

/**
 * Model-state memory per card under ZeRO, as DeepSpeed's own estimators state
 * it for Adam under mixed precision (deepspeed/runtime/zero/stage_1_and_2.py
 * `estimate_zero2_model_states_mem_needs`, stage3.py
 * `estimate_zero3_model_states_mem_needs`, no offload):
 *
 *   ZeRO-2: 2P + 18P / N   (2: fp16 params; 18: fp16 grads 2 + fp32 grads 4 + fp32 params 4 + Adam 8)
 *   ZeRO-3: 4 x largest layer + 18P / N
 *
 * FSDP full sharding is the ZeRO-3 case. Model states only: activations,
 * buffers and the CUDA context come on top, per card.
 */
export function zeroModelStatesGb(params: number, largestLayerParams: number, gpus: number): { zero2Gb: number; zero3Gb: number } {
  const n = Math.max(1, Math.floor(gpus));
  return {
    zero2Gb: (2 * params + (18 * params) / n) / 1e9,
    zero3Gb: (4 * largestLayerParams + (18 * params) / n) / 1e9,
  };
}

export const SHARDING_SOURCE = 'DeepSpeed estimator formulas (estimate_zero2/3_model_states_mem_needs), Adam under mixed precision, no offload';

/** The per-card estimate for each card count; activations at the per-card batch. */
export function shardedEstimates(mem: TrainingMemory, gpuCounts: number[] = [2, 4, 8]): ShardedEstimate[] {
  return gpuCounts.map(n => ({
    gpus: n,
    ...zeroModelStatesGb(mem.params, mem.largestLayerParams, n),
    activationsGb: mem.activationsGb,
  }));
}

/**
 * The fewest cards (of `gpuCounts`) on which ZeRO-3 fits `cardGb`, per card,
 * with the same 1.15 headroom the single-card check uses, or null.
 */
export function fewestShardedCards(mem: TrainingMemory, cardGb: number, headroom = 1.15, gpuCounts: number[] = [2, 4, 8, 16, 32, 64]): { gpus: number; perCardGb: number } | null {
  for (const n of gpuCounts) {
    const z = zeroModelStatesGb(mem.params, mem.largestLayerParams, n);
    const per = z.zero3Gb + mem.activationsGb + mem.overheadGb;
    if (per * headroom <= cardGb) return { gpus: n, perCardGb: per };
  }
  return null;
}

// ── Per-node saved tensors ───────────────────────────────────────────────────

interface Tensor { id: string; bytes: number; dtype: Dtype }

interface NodeSave {
  /** Tensors this node keeps for its backward (may reference inputs). */
  saved: Tensor[];
  out: Tensor;
  /** Extra bytes the node's backward allocates and frees (e.g. grad of a score matrix). */
  backwardScratch: number;
  /** Extra bytes the node's forward allocates and frees before it returns (e.g. raw scores before softmax). */
  forwardScratch?: number;
  /** 16-bit weight copies the matmuls save (mixed precision only). */
  weightCopyBytes: number;
  fallback: boolean;
}

const ATTENTION_MHA = /^(multiHeadAttention|selfAttention|attention|causalAttention|crossAttention|crossModalAttention|targetAttention|windowAttention|localAttention|linearAttention)$/;
const GQA_LIKE = /^(groupedQueryAttention|mla)$/;
const MATMUL_LIKE = /^(linear|lmHead|projection|contrastiveHead|matryoshkaHead|dense|fc)$/;
const CONV_LIKE = /conv|patchEmbed|tubeletEmbed|patchMerger/i;
const NORM_FP32 = /^(layerNorm|rmsNorm|groupNorm|instanceNorm|qkNorm)$/;
const SAVES_OUTPUT = /^(relu|sigmoid|tanh|hardtanh|relu6)$/;
const SAVES_INPUT = /^(gelu|silu|swish|mish|elu|leakyRelu|prelu|selu|softplus|hardswish|batchNorm)$/;
const NO_SAVE = /^(add|residual|skipConnection|concatenate|concat|reshape|flatten|permute|transpose|view|squeeze|unsqueeze|identity|output|positionalEncoding|rope|alibi|avgpool2d|avgpool1d|adaptiveAvgPool2d|globalAvgPool2d|globalAvgPool1d|mean|upsample|split|slice)$/;
const VIEW_LIKE = /^(reshape|flatten|permute|transpose|view|squeeze|unsqueeze|identity|output)$/;
const EMBED_LIKE = /^(embedding|embeddingBag|timeEmbedding|positionEmbedding)$/;
const RECURRENT: Record<string, number> = { lstm: 4, gru: 3, rnn: 1, bidirectionalLSTM: 4 };

const prod = (s: number[] | null | undefined): number => (s && s.length ? s.reduce((a, b) => a * b, 1) : 0);
const finiteShape = (s: number[] | null | undefined): s is number[] =>
  !!s && s.length > 0 && s.every(d => Number.isFinite(d) && d > 0);
const num = (v: unknown, d: number): number => {
  const x = typeof v === 'number' ? v : Number(v);
  return Number.isFinite(x) && x > 0 ? x : d;
};

interface Ctx {
  low: Dtype;          // the 16-bit compute dtype, or f32 under fp32
  mixed: boolean;      // autocast-style mixed precision
  storesScores: (c: MLComponent) => boolean;
}

/** The input as the matmul saves it: a 16-bit copy under mixed precision when it arrives in fp32, the same tensor otherwise. */
function castIn(x: Tensor, ctx: Ctx, nodeId: string): Tensor {
  if (!ctx.mixed || x.dtype !== 'f32') return x;
  return { id: `cast:${x.id}:${nodeId}`, bytes: (x.bytes / 4) * 2, dtype: 'half' };
}

function make(id: string, elems: number, dtype: Dtype): Tensor {
  return { id, bytes: elems * BYTES[dtype], dtype };
}

/**
 * What one node keeps for backward, per sample, given its input tensors.
 * Exported for tests; the transformer case is checked against Korthikanti's
 * closed form there.
 */
function nodeSave(c: MLComponent, ins: Tensor[], shapes: ShapeMap, params: number, ctx: Ctx): NodeSave {
  const sh = shapes.get(c.id);
  const outShape = (sh?.out ?? null) as number[] | null;
  const inShape = (sh?.in ?? null) as number[] | null;
  const p = (c.params ?? {}) as Record<string, unknown>;
  const O = finiteShape(outShape) ? prod(outShape) : 0;
  const x: Tensor = ins[0] ?? make(`none:${c.id}`, 0, ctx.low);
  const lowB = BYTES[ctx.low];
  const promote = (ts: Tensor[]): Dtype => (ts.some(t => t.dtype === 'f32') ? 'f32' : ts[0]?.dtype === 'i64' ? 'f32' : ctx.low);
  const weightCopy = ctx.mixed ? params * 2 : 0;
  const t = c.type;
  const id = (k: string) => `${k}:${c.id}`;
  const D = outShape && outShape.length ? outShape[outShape.length - 1] : 0;
  const tokens = D > 0 ? O / D : 0;

  if (VIEW_LIKE.test(t)) return { saved: [], out: { ...x, id: x.id }, backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  if (t === 'input') return { saved: [], out: x, backwardScratch: 0, weightCopyBytes: 0, fallback: false };

  if (EMBED_LIKE.test(t)) {
    // Saves the index tensor, which the batch already holds. The lookup runs
    // in fp32 under autocast (embedding is on no cast list).
    return { saved: [], out: make(id('out'), O, ctx.mixed ? 'f32' : ctx.low), backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  }
  if (NO_SAVE.test(t)) {
    const dtype = promote(ins.length ? ins : [x]);
    return { saved: [], out: make(id('out'), O, dtype), backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  }
  if (t === 'multiply' || t === 'matmul') {
    return { saved: ins.map(i => castIn(i, ctx, c.id)), out: make(id('out'), O, ctx.mixed ? ctx.low : promote(ins)), backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  }
  if (t === 'dropout' || t === 'dropPath') {
    return { saved: [make(id('mask'), O, 'bool')], out: make(id('out'), O, x.dtype), backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  }
  if (t === 'softmax' || t === 'logSoftmax') {
    const out = make(id('out'), O, ctx.mixed ? 'f32' : x.dtype);
    return { saved: [out], out, backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  }
  if (SAVES_OUTPUT.test(t)) {
    const out = make(id('out'), O, x.dtype === 'i64' ? 'f32' : x.dtype);
    return { saved: [out], out, backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  }
  if (SAVES_INPUT.test(t)) {
    return { saved: [x], out: make(id('out'), O, x.dtype === 'i64' ? 'f32' : x.dtype), backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  }
  if (NORM_FP32.test(t)) {
    // fp32 under autocast: the input is upcast and the fp32 copy is saved.
    const saved = ctx.mixed && x.dtype !== 'f32' ? make(`up:${x.id}:${c.id}`, x.bytes / BYTES[x.dtype], 'f32') : x;
    return { saved: [saved], out: make(id('out'), O, ctx.mixed ? 'f32' : x.dtype), backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  }
  if (/^(maxpool1d|maxpool2d|maxpool3d)$/.test(t)) {
    return { saved: [x, make(id('idx'), O, 'i64')], out: make(id('out'), O, x.dtype), backwardScratch: 0, weightCopyBytes: 0, fallback: false };
  }
  if (MATMUL_LIKE.test(t) || CONV_LIKE.test(t)) {
    return { saved: [castIn(x, ctx, c.id)], out: make(id('out'), O, ctx.low), backwardScratch: 0, weightCopyBytes: weightCopy, fallback: false };
  }

  // Attention through nn.MultiheadAttention: in-projection, scores, context, out-projection.
  if (ATTENTION_MHA.test(t) && finiteShape(inShape) && inShape.length >= 2) {
    const T = inShape[inShape.length - 2];
    const d = inShape[inShape.length - 1];
    const heads = num(p.numHeads ?? p.num_heads ?? p.nhead, 8);
    const Tk = ins[1] && ins[1].bytes > 0 ? Math.round(ins[1].bytes / BYTES[ins[1].dtype] / d) || T : T;
    const xin = castIn(x, ctx, c.id);
    const kvIn = ins[1] ? castIn(ins[1], ctx, `${c.id}:kv`) : null;
    const q = make(id('q'), T * d, ctx.low);
    const kv = make(id('kv'), 2 * Tk * d, ctx.low);
    const context = make(id('ctx'), T * d, ctx.low);
    const saved: Tensor[] = [xin, q, kv, context];
    if (kvIn && kvIn.id !== xin.id) saved.push(kvIn);
    let scratch = 0;
    let fscratch = 0;
    if (ctx.storesScores(c)) {
      const window = t === 'windowAttention' ? Math.min(Tk, num(p.windowSize, 7) ** 2) : Tk;
      const scores = heads * T * window;
      // Softmax runs in fp32 under autocast and keeps its output; the bmm with
      // V keeps the probabilities again at 16 bits.
      saved.push(make(id('probs32'), scores, ctx.mixed ? 'f32' : ctx.low));
      if (ctx.mixed) saved.push(make(id('probs16'), scores, ctx.low));
      // Dropout on the probabilities keeps a one-byte mask and the dropped copy.
      if (Number(p.dropout ?? p.attnDropout ?? 0) > 0) saved.push(make(id('pmask'), scores, 'bool'), make(id('pdrop'), scores, ctx.low));
      // Forward, before softmax returns: the raw scores, and under autocast
      // their fp32 upcast. Backward: the gradient of the probabilities, its
      // fp32 upcast for the softmax backward, and the gradient of the scores.
      fscratch = scores * (ctx.mixed ? 2 + 4 : lowB);
      scratch = scores * (ctx.mixed ? 2 + 4 + 4 : 2 * lowB);
    } else {
      saved.push(make(id('lse'), heads * T, 'f32'));
    }
    return { saved, out: make(id('out'), O || T * d, ctx.low), backwardScratch: scratch, forwardScratch: fscratch, weightCopyBytes: weightCopy, fallback: false };
  }

  if (GQA_LIKE.test(t) && finiteShape(inShape) && inShape.length >= 2 && t === 'groupedQueryAttention') {
    const T = inShape[inShape.length - 2];
    const d = inShape[inShape.length - 1];
    const heads = num(p.numHeads, 32);
    const kvHeads = num(p.numKVHeads, 8);
    const hd = d / heads;
    const xin = castIn(x, ctx, c.id);
    const saved: Tensor[] = [
      xin,
      make(id('q'), T * d, ctx.low),
      make(id('kv'), 2 * T * kvHeads * hd, ctx.low),
      make(id('ctx'), T * d, ctx.low),
      make(id('lse'), heads * T, 'f32'),
    ];
    return { saved, out: make(id('out'), O || T * d, ctx.low), backwardScratch: 0, weightCopyBytes: weightCopy, fallback: false };
  }

  // nn.Sequential(Linear, ReLU, Linear): the input, the hidden activation once (ReLU's output is the second Linear's input).
  if (t === 'feedForward' && finiteShape(inShape)) {
    const d = inShape[inShape.length - 1];
    const T = prod(inShape) / d;
    const ff = num(p.ffDim ?? p.dFf ?? p.hiddenFeatures, 4 * d);
    const saved = [castIn(x, ctx, c.id), make(id('h'), T * ff, ctx.low)];
    return { saved, out: make(id('out'), O, ctx.low), backwardScratch: 0, weightCopyBytes: weightCopy, fallback: false };
  }

  // SwiGLU: gate and up projections, silu(gate), their product.
  if ((t === 'swiglu' || t === 'geglu') && finiteShape(inShape)) {
    const d = inShape[inShape.length - 1];
    const T = prod(inShape) / d;
    const I = num(p.intermediateSize ?? p.hiddenFeatures ?? p.ffDim, Math.round((d * 8) / 3));
    const saved = [castIn(x, ctx, c.id), make(id('gate'), T * I, ctx.low), make(id('up'), T * I, ctx.low), make(id('act'), T * I, ctx.low), make(id('prod'), T * I, ctx.low)];
    return { saved, out: make(id('out'), O, ctx.low), backwardScratch: 0, weightCopyBytes: weightCopy, fallback: false };
  }

  // nn.TransformerEncoderLayer (post-norm, ReLU, dropout 0.1, fused attention
  // since need_weights=False), or its decoder twin with a cross-attention.
  if (t === 'transformerBlock' && finiteShape(inShape) && inShape.length >= 2) {
    const T = inShape[inShape.length - 2];
    const d = num(p.embedDim ?? p.hiddenDim ?? p.dModel, inShape[inShape.length - 1]);
    const heads = num(p.numHeads, 8);
    const ff = num(p.ffDim ?? p.dFf, 4 * d);
    const decoder = ins.length >= 2;
    const f32 = ctx.mixed ? 'f32' : ctx.low;
    const saved: Tensor[] = [
      castIn(x, ctx, c.id),                       // in-projection input
      make(id('qkv'), 3 * T * d, ctx.low),        // q, k, v
      make(id('ctx'), T * d, ctx.low),            // attention output, out-projection input
      make(id('lse'), heads * T, 'f32'),
      make(id('m1'), T * d, 'bool'),              // dropout after attention
      make(id('n1'), T * d, f32),                 // norm1 input (fp32 under autocast)
      make(id('l1'), T * d, ctx.low),             // linear1 input
      make(id('h'), T * ff, ctx.low),             // ReLU output
      make(id('m2'), T * ff, 'bool'),             // dropout mask in the feed-forward
      make(id('h2'), T * ff, ctx.low),            // linear2 input
      make(id('m3'), T * d, 'bool'),
      make(id('n2'), T * d, f32),
    ];
    if (decoder) {
      saved.push(make(id('xq'), T * d, ctx.low), make(id('xctx'), T * d, ctx.low), make(id('xkv'), 2 * T * d, ctx.low), make(id('m4'), T * d, 'bool'), make(id('n3'), T * d, f32));
    }
    return { saved, out: make(id('out'), O || T * d, f32), backwardScratch: 0, weightCopyBytes: weightCopy, fallback: false };
  }

  const gates = RECURRENT[t];
  if (gates && finiteShape(inShape)) {
    const steps = inShape.length >= 2 ? inShape[inShape.length - 2] : 1;
    const hidden = num(p.hiddenSize ?? p.hidden_size, 128);
    const layers = num(p.numLayers ?? p.num_layers, 1);
    const dirs = p.bidirectional || t === 'bidirectionalLSTM' ? 2 : 1;
    // Gate pre-activations, cell and hidden state per step, per layer, per direction.
    const elems = steps * hidden * (gates + 2) * layers * dirs;
    return { saved: [castIn(x, ctx, c.id), make(id('rnn'), elems, ctx.low)], out: make(id('out'), O, ctx.low), backwardScratch: 0, weightCopyBytes: weightCopy, fallback: false };
  }

  // Fallback: the output, plus one intermediate per weight matrix per token
  // (tokens x params / input width), less the output already counted.
  const din = finiteShape(inShape) ? inShape[inShape.length - 1] : 0;
  let internal = 0;
  if (din >= 2 && tokens > 0 && !/embed|positional|^ema/i.test(t)) {
    let pp = params;
    if (/moe/i.test(t)) {
      const e = num(p.numExperts, 8), k = num(p.topK, 2), s = Number(p.numSharedExperts ?? 0);
      pp *= Math.min(1, (k + s) / (e + s));
    }
    internal = Math.max(0, (tokens * pp) / din - O);
  }
  const out = make(id('out'), O, ctx.low);
  const saved: Tensor[] = [castIn(x, ctx, c.id), out];
  if (internal > 0) saved.push(make(id('int'), internal, ctx.low));
  return { saved, out, backwardScratch: 0, weightCopyBytes: weightCopy, fallback: true };
}

// ── The replay ───────────────────────────────────────────────────────────────

function topo(model: ModelArchitecture): MLComponent[] {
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
    const cid = ready.shift()!;
    if (seen.has(cid)) continue;
    seen.add(cid);
    out.push(model.components[byId.get(cid)!]);
    for (const n of next.get(cid) ?? []) {
      const d = indeg.get(n)! - 1;
      indeg.set(n, d);
      if (d === 0) ready.push(n);
    }
  }
  for (const c of model.components) if (!seen.has(c.id)) out.push(c);
  return out;
}

/**
 * Replay one training step and return the three numbers. `shapes` may be
 * passed when the caller already propagated them.
 */
export function trainingMemoryFor(modelIn: ModelArchitecture, opts: TrainingMemoryOptions = {}, shapesIn?: ShapeMap): TrainingMemory {
  // A tied model's head is not a node; its seq x vocab output still is memory.
  const { model, shapes } = withTiedHead(modelIn, shapesIn ?? (propagateShapes(modelIn).shapes as ShapeMap));
  const batch = Math.max(1, Math.round(opts.batchSize ?? 32));
  const precision = opts.precision ?? DEFAULT_PRECISION;
  const optimizer = opts.optimizer ?? DEFAULT_OPTIMIZER;
  const mixed = precision === 'bf16-mixed' || precision === 'fp16-mixed';
  const ctx: Ctx = { low: precision === 'fp32' ? 'f32' : 'half', mixed, storesScores: opts.storesScores ?? (() => false) };

  const order = topo(model).filter(c => c.type !== 'stickyNote');
  const index = new Map(order.map((c, i) => [c.id, i]));
  const parents = new Map<string, string[]>(order.map(c => [c.id, []]));
  const children = new Map<string, string[]>(order.map(c => [c.id, []]));
  for (const e of model.connections ?? []) {
    if (!index.has(e.from) || !index.has(e.to)) continue;
    parents.get(e.to)!.push(e.from);
    children.get(e.from)!.push(e.to);
  }

  const n = order.length;
  const sb = stateBytes(precision, optimizer);
  let params = 0;
  let largestLayerParams = 0;
  const layerParams: number[] = [];
  const outOf = new Map<string, Tensor>();
  const saves: NodeSave[] = [];
  let anyShape = false;
  let fallbackLayers = 0;
  for (const c of order) {
    const inShape = (shapes.get(c.id)?.in ?? undefined) as number[] | undefined;
    const pc = c.type === 'input' || c.type === 'output' ? 0 : (estimateLayerParams(c.type, c.params, inShape) ?? 0);
    params += pc;
    largestLayerParams = Math.max(largestLayerParams, pc);
    layerParams.push(pc);
    let ins = (parents.get(c.id) ?? []).map(pid => outOf.get(pid)).filter((x): x is Tensor => !!x);
    if (c.type === 'input') {
      const s = (shapes.get(c.id)?.out ?? (c.params?.shape as number[] | undefined)) as number[] | null;
      const feedsLookup = (children.get(c.id) ?? []).some(k => EMBED_LIKE.test(order[index.get(k)!].type));
      const elems = finiteShape(s) ? prod(s) : 0;
      // Token ids are int64; anything else arrives as fp32 under mixed
      // precision and in the training dtype otherwise.
      ins = [make(`in:${c.id}`, elems, feedsLookup ? 'i64' : ctx.mixed ? 'f32' : ctx.low)];
    }
    const castable = /embed|norm|positional|^ema/i.test(c.type) ? 0 : pc;
    const s = nodeSave(c, ins, shapes, castable, ctx);
    if (finiteShape(shapes.get(c.id)?.out as number[] | null) && c.type !== 'input' && c.type !== 'output') anyShape = true;
    if (s.fallback && c.type !== 'input' && c.type !== 'output') fallbackLayers++;
    saves.push(s);
    outOf.set(c.id, s.out);
  }

  // Lifetimes, in step time: forward of node i is i, the loss is n, backward
  // of node i is 2n - i, the optimizer step is 2n + 1.
  const fwd = (i: number) => i;
  const bwd = (i: number) => 2 * n - i;
  const STEP = 2 * n + 1;
  interface Life { bytes: number; from: number; to: number }
  const lives = new Map<string, Life>();
  const extend = (t: Tensor, from: number, to: number, perSample = true) => {
    if (!(t.bytes > 0)) return;
    const bytes = perSample ? t.bytes * batch : t.bytes;
    const l = lives.get(t.id);
    if (l) { l.from = Math.min(l.from, from); l.to = Math.max(l.to, to); }
    else lives.set(t.id, { bytes, from, to });
  };

  let savedSum = 0;
  const seenSaved = new Set<string>();
  order.forEach((c, i) => {
    const s = saves[i];
    // The output: until its last consumer has run forward.
    const consumers = (children.get(c.id) ?? []).map(k => index.get(k)!);
    const lastUse = consumers.length ? Math.max(...consumers) : n; // a sink feeds the loss
    extend(s.out, fwd(i), fwd(lastUse));
    // Saved tensors: until this node's backward has run.
    for (const t of s.saved) {
      extend(t, fwd(i), bwd(i));
      if (!seenSaved.has(t.id)) { seenSaved.add(t.id); savedSum += t.bytes * batch; }
    }
    // 16-bit weight copies: made at the forward, kept for the backward.
    if (s.weightCopyBytes > 0) extend({ id: `wcopy:${c.id}`, bytes: s.weightCopyBytes, dtype: 'half' }, fwd(i), bwd(i), false);
    // The gradient of this node's output: from the backward of its last
    // consumer (or the loss) until this node's backward.
    // A view's gradient is a view of its consumer's, so it is not counted twice.
    const isView = s.saved.length === 0 && saves[i].out.id === (parents.get(c.id) ?? []).map(pid => outOf.get(pid)?.id)[0];
    if (!isView && c.type !== 'input') {
      extend({ id: `grad:${s.out.id}:${c.id}`, bytes: s.out.bytes, dtype: s.out.dtype }, consumers.length ? bwd(Math.max(...consumers)) : n, bwd(i));
    }
    if (s.backwardScratch > 0) extend({ id: `scratch:${c.id}`, bytes: s.backwardScratch, dtype: 'f32' }, bwd(i), bwd(i));
    if (s.forwardScratch) extend({ id: `fscratch:${c.id}`, bytes: s.forwardScratch, dtype: 'f32' }, fwd(i), fwd(i));
    // The batch itself is resident for the whole step.
    if (c.type === 'input') extend(s.out, 0, STEP);
  });

  // The loss. Cross-entropy under autocast runs in fp32: the 16-bit output is
  // upcast (transient), log-softmax keeps an fp32 copy, and backward starts
  // from an fp32 gradient cast back to the output's dtype. A plain reduction
  // (`out.float().mean()`, the calibration harness) keeps nothing: its fp32
  // copy dies at the loss and its gradient is an expanded scalar.
  const lossKind = opts.loss ?? 'cross-entropy';
  const sinks = order.filter(c => (children.get(c.id) ?? []).length === 0);
  for (const c of sinks) {
    const o = outOf.get(c.id);
    if (!o || !(o.bytes > 0)) continue;
    const elems = o.bytes / BYTES[o.dtype];
    // The model output stays referenced through the backward.
    extend(o, n, n + 1);
    if (lossKind === 'cross-entropy') {
      extend({ id: `lossup:${c.id}`, bytes: o.dtype === 'f32' ? 0 : elems * 4, dtype: 'f32' }, n, n);
      extend({ id: `logsm:${c.id}`, bytes: elems * 4, dtype: 'f32' }, n, n + 1);
      extend({ id: `lossgrad:${c.id}`, bytes: elems * 4, dtype: 'f32' }, n + 1, n + 1);
      if (o.dtype !== 'f32') extend({ id: `lossgrad16:${c.id}`, bytes: o.bytes, dtype: o.dtype }, n + 1, n + 1);
    } else {
      extend({ id: `loss32:${c.id}`, bytes: o.dtype === 'f32' ? 0 : elems * 4, dtype: 'f32' }, n, n);
      if (o.dtype !== 'f32') extend({ id: `lossgrad16:${c.id}`, bytes: o.bytes, dtype: o.dtype }, n + 1, n + 1);
    }
  }

  // Parameter-side bytes at time t: weights and optimizer state always (steady
  // state, after the first step allocated the moments), gradients from the
  // backward of their layer, the optimizer's temporary at the step.
  const weightsB = params * sb.weight;
  const optimB = params * sb.optim;
  const gradFrom: number[] = new Array(2 * n + 3).fill(0);
  layerParams.forEach((pc, i) => { if (pc > 0) gradFrom[bwd(i)] += pc * sb.grad; });
  const statesAt = (t: number): number => {
    let g = 0;
    for (let k = 0; k <= Math.min(t, STEP); k++) g += gradFrom[k] ?? 0;
    return weightsB + optimB + (t >= n ? g : 0) + (t === STEP ? params * sb.stepTemp : 0);
  };

  const actAt = new Array(STEP + 1).fill(0);
  for (const l of lives.values()) {
    for (let t = Math.max(0, l.from); t <= Math.min(STEP, l.to); t++) actAt[t] += l.bytes;
  }
  let peak = -1, peakT = 0;
  for (let t = 0; t <= STEP; t++) {
    const v = statesAt(t) + actAt[t];
    if (v > peak) { peak = v; peakT = t; }
  }
  const peakAt: TrainingMemory['peakAt'] = peakT === STEP ? 'optimizer-step' : peakT < n ? 'forward' : peakT === n ? 'loss' : 'backward';
  const layerAt = peakT < n ? order[peakT] : peakT > n && peakT < STEP ? order[2 * n - peakT] : null;
  const gb = (b: number) => b / 1e9;
  const modelStates: ModelStates = {
    weightsGb: gb(weightsB),
    gradsGb: gb(params * sb.grad),
    optimizerGb: gb(optimB),
    bytesPerParam: sb.weight + sb.grad + sb.optim,
  };
  const peakGb = gb(peak);
  const statesAtPeakGb = gb(statesAt(peakT));
  return {
    params,
    batchSize: batch,
    precision,
    optimizer,
    modelStates,
    modelStatesGb: modelStates.weightsGb + modelStates.gradsGb + modelStates.optimizerGb,
    activationsGb: gb(actAt[peakT]),
    statesAtPeakGb,
    peakGb,
    overheadGb: params > 0 ? CUDA_CONTEXT_GB : 0,
    totalGb: peakGb + (params > 0 ? CUDA_CONTEXT_GB : 0),
    peakAt,
    peakLayer: layerAt ? (layerAt.name || layerAt.type) : null,
    savedSumGb: gb(savedSum),
    largestLayerParams,
    activationsKnown: anyShape,
    fallbackLayers,
  };
}

/**
 * The transformer-layer closed form of Korthikanti et al. (2022), bytes per
 * layer: sbh(34 + 5as/h), all activations 16-bit, dropout masks 1 byte,
 * scores stored. Exported for the test that checks the per-node replay
 * reduces to it on a layer built the way the paper assumes.
 */
export function korthikantiLayerBytes(s: number, b: number, h: number, a: number): number {
  return s * b * h * (34 + (5 * a * s) / h);
}

// ── FLOPs, with the convention stated ────────────────────────────────────────

/**
 * The convention every FLOP number this module prints uses. `flopsEstimator`
 * returns multiply-accumulates (MACs); torch.utils.flop_counter and nanoGPT's
 * MFU count a multiply-add as 2 FLOPs, fvcore counts it as 1. A factor of two
 * between tools is the most common FLOP error there is, so the number carries
 * its convention with it.
 */
export const FLOP_CONVENTION = 'FLOPs count a multiply-add as 2 (torch.utils.flop_counter convention); backward is 2x forward; elementwise ops and norms count 0; causal attention is counted as full, about 2x what a causal kernel does';

export interface FlopsBreakdown {
  /** Forward multiply-accumulates per sample, as `flopsEstimator` reports them. */
  forwardMacs: number;
  /** Forward FLOPs per sample: 2 x MACs. */
  forwardFlops: number;
  /** Training FLOPs per sample: forward + backward (2x forward) = 3 x forward FLOPs. */
  trainFlopsPerSample: number;
  convention: string;
}

export function flopsBreakdown(forwardMacs: number): FlopsBreakdown {
  const f = Math.max(0, forwardMacs) * 2;
  return { forwardMacs: Math.max(0, forwardMacs), forwardFlops: f, trainFlopsPerSample: 3 * f, convention: FLOP_CONVENTION };
}
