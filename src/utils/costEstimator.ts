/**
 * Static cost estimator — pure, no-API analysis of model compute / memory cost.
 *
 * Computes:
 *   - parameter count per layer (and total)
 *   - activation memory at runtime (forward pass)
 *   - KV cache size for attention/transformer layers (LM inference)
 *   - per-step forward + backward time predicted on each GPU SKU
 *   - whether a given (batch, seqLen) fits in GPU memory at fp16 / bf16
 *
 * All estimates are static — no actual training runs. Numbers are approximate
 * (within 20-30% of measured) but accurate enough for "will this fit" and
 * "rough seconds per step" decisions during architecture design.
 */

import type { ModelArchitecture, MLComponent } from '@/types';
import { estimateLayerFlops } from './flopsEstimator';
import { estimateLayerParams } from './paramEstimator';
import type { CalibrationFactor } from './runHistory';
import {
  GPU_HARDWARE,
  PRECISION_BYTES,
  kvCachePerTokenBytes,
  rooflineTime,
  type RooflineBound,
} from './hardwareSpecs';

// ─────────────────────────────────────────────────────────────────────────────
// GPU spec table — derived from the shared hardwareSpecs source of truth.
// The GpuSpec shape is kept for existing consumers (TrainingHandoffPanel).
// ─────────────────────────────────────────────────────────────────────────────

export interface GpuSpec {
  id: string;
  label: string;
  /** GPU memory in GB (fp32 = 4B/value). */
  memoryGB: number;
  /** Peak BF16 TFLOPS (tensor core, sparsity off). */
  peakTFLOPS: number;
  /** Peak FP32 TFLOPS (CUDA core) — used when bf16 unavailable. */
  peakFP32TFLOPS: number;
  /** Memory bandwidth GB/s — the roofline's memory side. */
  memBandwidthGBs: number;
}

// Training-cost panels target CUDA GPUs (Modal, cloud SKUs); Apple and TPU
// rows live in hardwareSpecs for the analyzers and the serving calculator.
export const GPU_SPECS: GpuSpec[] = GPU_HARDWARE
  .filter(g => g.tier !== 'apple' && g.tier !== 'tpu')
  .map(g => ({
    id: g.id,
    label: g.label,
    memoryGB: g.memoryGB,
    peakTFLOPS: g.bf16TFLOPS,
    peakFP32TFLOPS: g.fp32TFLOPS,
    memBandwidthGBs: g.memBandwidthGBs,
  }));

/** Realistic peak utilization fraction. Real workloads rarely hit > ~50% of peak FLOPS. */
const UTILIZATION_FACTOR = 0.40;

/** Achievable fraction of peak HBM bandwidth (large-transfer measured rates). */
const BANDWIDTH_UTILIZATION = 0.80;

/** Backward pass is ~2× forward FLOPs (chain rule + parameter gradients). */
const BACKWARD_MULTIPLIER = 2.0;

// ─────────────────────────────────────────────────────────────────────────────
// Per-layer cost
// ─────────────────────────────────────────────────────────────────────────────

export interface LayerCost {
  componentId: string;
  name: string;
  type: string;
  /** Trainable parameters. */
  paramCount: number;
  /** Forward pass MACs (multiply-accumulates). 1 MAC = 2 FLOPs. */
  flopsMAC: number;
  /** Activation memory in bytes (output tensor, single element of batch). */
  activationBytes: number;
  /** KV cache bytes per token (only attention layers). 0 otherwise. */
  kvCachePerToken: number;
  /**
   * Forward arithmetic intensity: FLOPs ÷ bytes moved (weights + output
   * activations). Compare against a GPU's machine balance (peak FLOPs ÷
   * bandwidth, e.g. ~295 for H100 bf16): below it the layer is
   * memory-bandwidth-bound and a faster-TFLOPS GPU won't speed it up.
   */
  arithmeticIntensity: number;
  /**
   * Attention-score scratch (bytes, single sample) a non-Flash attention layer
   * materialises at prefill: numHeads × seqLen² × bytes (× window instead of
   * seqLen for sliding-window). FlashAttention tiles it away, so it is 0 when
   * the layer has `flashAttention: true`. This is the O(seq²) term that
   * dominates activation memory at long context.
   */
  attentionScratchBytes: number;
}

/** Compute parameter count for a single layer. */
function paramCountFor(c: MLComponent): number {
  const p = c.params || {};
  const n = (v: any, fb = 0) => {
    const x = typeof v === 'number' ? v : Number(v);
    return isFinite(x) && x > 0 ? x : fb;
  };

  switch (c.type) {
    case 'linear': {
      const inF  = n(p.inFeatures);
      const outF = n(p.outFeatures);
      const bias = p.bias === false ? 0 : 1;
      return inF * outF + bias * outF;
    }
    case 'conv2d':
    case 'conv3d':
    case 'transposeConv2d':
    case 'dilatedConv2d': {
      const Cin  = n(p.inChannels);
      const Cout = n(p.outChannels);
      const k    = n(p.kernelSize, 3);
      const kSpatial = c.type === 'conv3d' ? k * k * k : k * k;
      const groups = n(p.groups, 1);
      return (Cin / groups) * Cout * kSpatial + Cout;
    }
    case 'conv1d': {
      const Cin  = n(p.inChannels);
      const Cout = n(p.outChannels);
      const k    = n(p.kernelSize, 3);
      return Cin * Cout * k + Cout;
    }
    case 'depthwiseConv2d': {
      const Cin = n(p.inChannels);
      const dm  = n(p.depthMultiplier, 1);
      const k   = n(p.kernelSize, 3);
      return Cin * dm * k * k + Cin * dm;
    }
    case 'separableConv2d': {
      const Cin  = n(p.inChannels);
      const Cout = n(p.outChannels, Cin);
      const k    = n(p.kernelSize, 3);
      return Cin * k * k + Cin * Cout + Cout;
    }
    case 'embedding': {
      const vocab = n(p.numEmbeddings ?? p.vocabSize);
      const dim   = n(p.embeddingDim ?? p.embedDim);
      return vocab * dim;
    }
    case 'embeddingBag': {
      const vocab = n(p.vocabSize);
      const dim   = n(p.embeddingDim);
      return vocab * dim;
    }
    case 'positionalEncoding':
    case 'learnedPositionalEmbedding': {
      const maxLen = n(p.maxLen, 512);
      const dim    = n(p.embedDim ?? p.embeddingDim ?? p.dModel, 768);
      return maxLen * dim;
    }
    case 'multiHeadAttention':
    case 'selfAttention':
    case 'causalAttention': {
      const dim = n(p.embedDim ?? p.hiddenDim, 768);
      // Q, K, V, O projections: 4 × (dim × dim)
      return 4 * dim * dim + 4 * dim;
    }
    case 'groupedQueryAttention': {
      const dim    = n(p.embedDim, 768);
      const heads  = n(p.numHeads, 8);
      const kvHeads = n(p.numKVHeads, heads);
      // head_dim can be decoupled from dim/heads (e.g. Gemma's 256); honour it.
      const headDim = n(p.headDim, heads > 0 ? dim / heads : 64);
      const qDim = heads * headDim;
      const kvDim = kvHeads * headDim;
      // Q: dim × qDim; K, V: dim × kvDim; O: qDim × dim
      return dim * qDim + 2 * dim * kvDim + qDim * dim;
    }
    case 'feedForward': {
      const dim   = n(p.embedDim ?? p.hiddenDim, 768);
      const ffDim = n(p.ffDim ?? p.intermediateSize, dim * 4);
      // W1: dim × ffDim; W2: ffDim × dim; biases small ignored
      return dim * ffDim + ffDim * dim + ffDim + dim;
    }
    case 'swiglu': {
      const dim   = n(p.embedDim, 768);
      const ffDim = n(p.intermediateSize ?? p.ffDim, dim * 8 / 3);
      // SwiGLU: 3 projections (gate, up, down)
      return 3 * dim * ffDim + ffDim + dim;
    }
    case 'transformerBlock': {
      const dim   = n(p.hiddenDim ?? p.embedDim, 768);
      const ffDim = n(p.ffDim, dim * 4);
      // Attention (~4 dim²) + FFN (~2 dim·ffDim) + 2 LayerNorms
      return 4 * dim * dim + 2 * dim * ffDim + 4 * dim;
    }
    case 'lstm':
    case 'bidirectionalLSTM': {
      const inF    = n(p.inFeatures);
      const hidden = n(p.hiddenSize);
      const layers = n(p.numLayers, 1);
      const bidir  = c.type === 'bidirectionalLSTM' ? 2 : 1;
      return bidir * layers * 4 * (inF + hidden + 1) * hidden;
    }
    case 'gru':
    case 'bidirectionalGRU': {
      const inF    = n(p.inFeatures);
      const hidden = n(p.hiddenSize);
      const layers = n(p.numLayers, 1);
      const bidir  = c.type === 'bidirectionalGRU' ? 2 : 1;
      return bidir * layers * 3 * (inF + hidden + 1) * hidden;
    }
    case 'rnn': {
      const inF    = n(p.inFeatures);
      const hidden = n(p.hiddenSize);
      return (inF + hidden + 1) * hidden;
    }
    case 'batchNorm':
    case 'layerNorm':
    case 'rmsNorm':
    case 'instanceNorm':
    case 'groupNorm': {
      const ns = p.normalizedShape;
      const num = Array.isArray(ns) ? ns.reduce((a: number, b: number) => a * b, 1) : n(ns, 0);
      // 2 params (gamma, beta) per channel; rmsNorm has only 1
      return c.type === 'rmsNorm' ? num : 2 * num;
    }
    case 'rope':
    case 'alibi':
      return 0; // No learned params
    case 'patchEmbed': {
      const Cin = n(p.inChans, 3);
      const dim = n(p.embedDim, 768);
      const patch = n(p.patchSize, 16);
      return Cin * dim * patch * patch + dim;
    }
    // The token mixers the HF loader now builds for hybrid decoders. Their
    // exact counts live in paramEstimator; delegating keeps one formula, so a
    // Jamba or DeepSeek graph is not sized at zero for every non-GQA layer.
    case 'localAttention':
    case 'mla':
    case 'mamba':
    case 'mamba2':
    case 'gatedDeltaNet':
      return estimateLayerParams(c.type, c.params, c.inputShape as number[] | undefined);
    default:
      return 0;
  }
}

/** Activation bytes for the output of this layer (single sample, fp16 = 2 bytes). */
function activationBytesFor(c: MLComponent, outputShape: number[], bytesPerValue: number): number {
  if (!outputShape || outputShape.length === 0) return 0;
  const elements = outputShape.reduce((a, b) => a * b, 1);
  return elements * bytesPerValue;
}

/** KV cache per token for attention layers (canonical formula lives in
 *  hardwareSpecs.kvCachePerTokenBytes; this maps layer params onto it).
 *
 *  `seqLen`, when provided, caps sliding-window variants: their cache never
 *  holds more than `windowSize` tokens, so the per-token share amortised over
 *  a `seqLen` context is full × window/seqLen. Without `seqLen` the uncapped
 *  full-attention figure is returned (a safe upper bound). */
function kvCachePerTokenFor(c: MLComponent, bytesPerValue: number, seqLen?: number): number {
  const p = c.params || {};
  const n = (v: any, fb = 0) => {
    const x = typeof v === 'number' ? v : Number(v);
    return isFinite(x) && x > 0 ? x : fb;
  };
  // Standard per-token K+V bytes for a full-attention layer: kvHeads × headDim
  // resolves to dim, so this reduces to 2 × dim × bytes.
  const fullAttention = (dim: number, heads: number) =>
    kvCachePerTokenBytes({
      numLayers: 1, bytesPerValue,
      kvHeads: heads, headDim: heads > 0 ? dim / heads : dim,
    });
  // A multi-token-prediction module's attention is a draft layer for
  // speculative decoding; plain decoding does not run it or cache for it.
  if (p.mtp === true) return 0;
  switch (c.type) {
    case 'multiHeadAttention':
    case 'selfAttention':
    case 'causalAttention':
    case 'transformerBlock':
    case 'attention':
    case 'crossAttention':
    case 'differentialAttention':
    case 'nativeSparseAttention': {
      // The attention/cross/differential/NSA variants change the score
      // computation, not what gets cached: each still stores per-token K/V
      // at the full model width.
      const dim = n(p.embedDim ?? p.hiddenDim, 768);
      const heads = n(p.numHeads, 1);
      return fullAttention(dim, heads);
    }
    case 'localAttention':
    case 'windowAttention': {
      // Sliding-window: the cache is bounded at windowSize tokens.
      const dim = n(p.embedDim ?? p.hiddenDim, 768);
      const heads = n(p.numHeads, 1);
      const window = n(p.windowSize, c.type === 'localAttention' ? 256 : 7);
      // A sliding layer read from a config is GQA with a window: it caches
      // numKVHeads × headDim per token, not the full width.
      const gqa = c.type === 'localAttention' && (p.numKVHeads != null || p.headDim != null);
      const full = gqa
        ? kvCachePerTokenBytes({
            numLayers: 1, bytesPerValue,
            kvHeads: n(p.numKVHeads, heads),
            headDim: n(p.headDim, heads > 0 ? dim / heads : 64),
          })
        : fullAttention(dim, heads);
      if (seqLen && seqLen > window) return full * (window / seqLen);
      return full;
    }
    case 'linearAttention':
      // Genuinely O(1): linear attention keeps a constant-size running state
      // (numHeads × headDim × headDim), not per-token K/V, so the per-token
      // marginal cache cost is 0 by construction.
      return 0;
    case 'groupedQueryAttention': {
      const dim     = n(p.embedDim, 768);
      const heads   = n(p.numHeads, 8);
      const kvHeads = n(p.numKVHeads, heads);
      // head_dim can be decoupled from dim/heads (e.g. Gemma's 256); honour it
      // so the KV-cache figure matches paramCountFor's use of headDim above.
      const headDim = n(p.headDim, heads > 0 ? dim / heads : 64);
      return kvCachePerTokenBytes({ numLayers: 1, bytesPerValue, kvHeads, headDim });
    }
    case 'mla': {
      // Multi-head Latent Attention caches one low-rank latent per token
      // instead of per-head K/V — the whole point of the layer.
      const latent = n(p.kvLatentDim, 128);
      const ropeDim = n(p.ropeHeadDim, 0);
      return kvCachePerTokenBytes({ numLayers: 1, bytesPerValue, mlaLatentDim: latent, mlaRopeDim: ropeDim });
    }
    default:
      return 0;
  }
}

/**
 * KV cache bytes per generated token for a whole model (sums the attention
 * layers). Deterministic and shape-free, so the RL benchmark grader can use
 * it as a verifiable serving-efficiency constraint. Optional `seqLen` caps
 * sliding-window layers at their window; omitted = uncapped upper bound.
 */
export function kvBytesPerTokenForModel(model: ModelArchitecture, bytesPerValue = 2, seqLen?: number): number {
  return model.components.reduce((s, c) => s + kvCachePerTokenFor(c, bytesPerValue, seqLen), 0);
}

/**
 * Recurrent state one sequence holds, in bytes, for a layer whose memory does
 * not grow with context: a Mamba / Mamba-2 SSM state plus its conv window, or a
 * Gated DeltaNet's per-head key x value state plus its conv window. These
 * layers contribute 0 to the per-token KV figure above, which is right per
 * token and wrong per sequence: Jamba holds 8.7 MB and Nemotron-H 9B 72.8 MB
 * per sequence before the first token is generated.
 *
 * Only layers whose state follows from their params are counted; a Mamba-2 or
 * DeltaNet node without the config's head count (a hand-built template) has
 * no defined state size and returns 0 rather than a guess.
 */
function recurrentStatePerSequenceFor(c: MLComponent, bytesPerValue: number): number {
  const p = c.params || {};
  const n = (v: any, fb = 0) => {
    const x = typeof v === 'number' ? v : Number(v);
    return isFinite(x) && x > 0 ? x : fb;
  };
  switch (c.type) {
    case 'mamba': {
      const d = n(p.dModel ?? p.embedDim ?? p.hiddenDim, 256);
      const di = d * n(p.expand, 2);
      const taps = Math.max(0, n(p.dConv, 4) - 1);
      return (di * n(p.dState, 16) + taps * di) * bytesPerValue;
    }
    case 'mamba2': {
      const H = n(p.numHeads);
      if (!H) return 0;
      const di = H * n(p.headDim, 64);
      const S = n(p.dState, 128);
      const taps = Math.max(0, n(p.dConv, 4) - 1);
      const convDim = di + 2 * n(p.nGroups, 1) * S;
      return (di * S + taps * convDim) * bytesPerValue;
    }
    case 'gatedDeltaNet': {
      const Hk = n(p.numKeyHeads);
      if (!Hk) return 0;
      const Hv = n(p.numHeads, Hk);
      const dv = n(p.headDim, 128);
      const dk = n(p.keyHeadDim, dv);
      const taps = Math.max(0, n(p.convKernel, 4) - 1);
      return (Hv * dk * dv + taps * (2 * Hk * dk + Hv * dv)) * bytesPerValue;
    }
    default:
      return 0;
  }
}

/**
 * Fixed recurrent state per sequence for a whole model, bytes. Independent of
 * context length; add it once per sequence beside `kvBytesPerTokenForModel x
 * tokens`. Zero for a model with no recurrent layers, so existing callers that
 * ignore it lose nothing on an attention-only graph.
 */
export function recurrentStateBytesForModel(model: ModelArchitecture, bytesPerValue = 2): number {
  return model.components.reduce((s, c) => s + recurrentStatePerSequenceFor(c, bytesPerValue), 0);
}

const SCORE_ATTENTION_TYPES = new Set([
  'multiHeadAttention', 'selfAttention', 'causalAttention',
  'groupedQueryAttention', 'localAttention', 'transformerBlock',
]);

/**
 * Attention-score scratch (bytes, single sample) an attention layer materialises
 * at prefill: numHeads × seqLen × keyPositions × bytes. FlashAttention returns 0
 * (it never forms the full score matrix); sliding-window bounds keyPositions at
 * its window. This is the O(seq²) term FlashAttention exists to remove.
 */
function attentionScratchPerSampleFor(c: MLComponent, seqLen: number, bytesPerValue: number): number {
  if (!SCORE_ATTENTION_TYPES.has(c.type)) return 0;
  const p = c.params || {};
  if (p.flashAttention === true) return 0;
  const num = (v: any, fb: number) => {
    const x = typeof v === 'number' ? v : Number(v);
    return isFinite(x) && x > 0 ? x : fb;
  };
  const heads = num(p.numHeads, 8);
  const window = c.type === 'localAttention' ? num(p.windowSize, seqLen) : seqLen;
  const keyPositions = Math.min(seqLen, window);
  return heads * seqLen * keyPositions * bytesPerValue;
}

// ─────────────────────────────────────────────────────────────────────────────
// Whole-model cost
// ─────────────────────────────────────────────────────────────────────────────

export interface ModelCostInputs {
  /** Numeric precision for activations + weights at training time. */
  precision: 'fp32' | 'bf16' | 'fp16' | 'fp8';
  /** Batch size for the forward/backward step we're sizing. */
  batchSize: number;
  /** Sequence length (or token count). For LMs sets KV cache size; for vision use 1. */
  seqLen?: number;
  /**
   * Optimizer choice. Memory profile per trainable param (fp32 unless noted):
   *  - sgd               : 0 (no state)
   *  - lion              : 1× momentum
   *  - lion-8bit         : 0.25× int8 momentum
   *  - schedulefree-adamw: 1× exp-avg (no second moment)
   *  - adamw / adam      : 2× (m, v)
   *  - sophia            : 2× (m, hessian)
   *  - adamw-8bit        : 0.5× int8 (m, v)
   *  - muon              : 1× momentum (matrix params; scalars fall back to AdamW)
   */
  optimizer:
    | 'adam' | 'adamw' | 'sgd' | 'lion'
    | 'adamw-8bit' | 'lion-8bit'
    | 'schedulefree-adamw' | 'sophia' | 'muon';
  /** Whether gradient checkpointing is enabled (re-compute activations to halve activation memory). */
  gradientCheckpointing?: boolean;
  /**
   * Parameter-efficient fine-tuning mode.
   *  - 'none'  : full fine-tune (default).
   *  - 'lora'  : weights stay at training precision; only LoRA adapters get grads + optimizer state.
   *  - 'qlora' : base weights stored 4-bit (NF4, ~0.5 byte/param) + LoRA adapters in fp16.
   *  - 'dora'  : weight-decomposed LoRA; same memory profile as LoRA.
   * For LoRA/DoRA/QLoRA we approximate the adapter share as 0.5% of total params
   * (matches r=8 / target=all-linear on Llama-7B-class models within 2x).
   */
  peft?: 'none' | 'lora' | 'qlora' | 'dora';
  /** LoRA rank — only used when peft != 'none'. Higher = more capacity, more memory. */
  loraRank?: number;
  /**
   * Calibration factor from past runs of this exact graph. When present,
   * the per-GPU step-time prediction is multiplied by `stepSecondsMultiplier`
   * and the training-memory total by `peakMemoryMultiplier`. Lets the
   * recommendation use the user's measured numbers when available.
   */
  calibration?: CalibrationFactor | null;
}

export interface ModelCostReport {
  /** Per-layer breakdown sorted by FLOPs descending. */
  layers: LayerCost[];
  totals: {
    paramCount: number;
    /** Parameters that actually receive grads + optimizer state. Equal to
     *  paramCount when peft is 'none'; ≈ 0.5% of paramCount under LoRA family. */
    trainableParamCount: number;
    paramBytes: number;
    activationBytes: number;
    activationBytesWithBatch: number;
    /** O(seq²) attention scores (single sample); 0 under FlashAttention. */
    attentionScratchBytes: number;
    /** Same, multiplied by batch — what actually lands in VRAM. */
    attentionScratchBytesWithBatch: number;
    kvCacheBytesPerSeq: number;
    flopsMAC: number;
    flopsForwardPerStep: number;
    flopsBackwardPerStep: number;
    flopsTotalPerStep: number;
  };
  trainingMemory: {
    /** Weights at chosen precision. */
    weightsBytes: number;
    /** Gradients (same shape as weights; usually fp32). */
    gradBytes: number;
    /** Optimizer state (Adam = 2× fp32 weights). */
    optimizerBytes: number;
    /** Activations needed for backward pass (the dominant term for big models). */
    activationsBytes: number;
    /** Total. */
    totalBytes: number;
  };
  inferenceMemory: {
    weightsBytes: number;
    activationsBytes: number;
    kvCacheBytes: number;
    totalBytes: number;
  };
  /** Per-GPU predictions. */
  perGpu: GpuPrediction[];
}

export interface GpuPrediction {
  gpu: GpuSpec;
  /** Estimated forward+backward step time in seconds. */
  trainingStepSeconds: number;
  /** Estimated forward-only inference time in seconds (single batch). */
  inferenceStepSeconds: number;
  /** Which roofline side dominates the training step on this GPU. */
  trainingBoundBy: RooflineBound;
  /** Which roofline side dominates the inference step on this GPU. */
  inferenceBoundBy: RooflineBound;
  /** Whether training memory fits at current settings. */
  fitsTraining: boolean;
  /** Whether inference memory fits at current settings. */
  fitsInference: boolean;
  /** Headroom % for training (negative = OOM by that fraction). */
  trainingHeadroomPct: number;
  /** Plain-language fit explanation. */
  trainingNote: string;
  inferenceNote: string;
}

export function estimateModelCost(
  arch: ModelArchitecture,
  inputs: ModelCostInputs,
): ModelCostReport {
  const bpv = PRECISION_BYTES[inputs.precision] ?? 2;
  const seqLen = inputs.seqLen ?? 1;
  const batch = inputs.batchSize;

  // Per-layer breakdown
  const layers: LayerCost[] = [];
  for (const c of arch.components) {
    const inputShape  = c.inputShape  ?? [];
    const outputShape = c.outputShape ?? [];
    const paramCount = paramCountFor(c);
    const flopsMAC = estimateLayerFlops(c.type, c.params || {}, inputShape, outputShape);
    const activationBytes = activationBytesFor(c, outputShape, bpv);
    // Forward bytes moved ≈ weights read + activations written (batch 1).
    const bytesMoved = paramCount * bpv + activationBytes;
    layers.push({
      componentId: c.id,
      name: c.name,
      type: c.type,
      paramCount,
      flopsMAC,
      activationBytes,
      kvCachePerToken: kvCachePerTokenFor(c, bpv, seqLen),
      arithmeticIntensity: bytesMoved > 0 ? (flopsMAC * 2) / bytesMoved : 0,
      attentionScratchBytes: attentionScratchPerSampleFor(c, seqLen, bpv),
    });
  }

  // Sort by FLOPs for the breakdown view
  const sortedLayers = [...layers].sort((a, b) => b.flopsMAC - a.flopsMAC);

  // Totals
  const paramCount = layers.reduce((s, l) => s + l.paramCount, 0);
  const paramBytes = paramCount * bpv;
  const activationBytes = layers.reduce((s, l) => s + l.activationBytes, 0);
  const activationBytesWithBatch = activationBytes * batch;
  // O(seq²) attention scores — 0 for Flash / present otherwise. Batched, since
  // each sample forms its own score matrix.
  const attentionScratchBytes = layers.reduce((s, l) => s + l.attentionScratchBytes, 0);
  const attentionScratchBytesWithBatch = attentionScratchBytes * batch;
  const kvCacheBytesPerSeq = layers.reduce((s, l) => s + l.kvCachePerToken, 0) * seqLen;
  const flopsMAC = layers.reduce((s, l) => s + l.flopsMAC, 0);
  const flopsForwardPerStep = flopsMAC * 2 * batch; // 1 MAC = 2 FLOPs
  const flopsBackwardPerStep = flopsForwardPerStep * BACKWARD_MULTIPLIER;
  const flopsTotalPerStep = flopsForwardPerStep + flopsBackwardPerStep;

  // Training memory
  //
  // PEFT changes which params receive grads + optimizer state. Approximation:
  //   - 'none' : every param is trainable
  //   - 'lora' / 'dora' : adapter is ~0.5% of total params (r=8, target=all-linear).
  //     Base weights stay at training precision; adapters use the same precision.
  //   - 'qlora': base weights stored 4-bit (NF4, ~0.5 byte/param). Adapter still
  //     in training precision. Activations are unchanged (computed in fp16/bf16).
  const peftMode = inputs.peft ?? 'none';
  const loraRank = inputs.loraRank ?? 8;
  // Scale the adapter share modestly with rank (r=8 → 0.5%, r=32 → ~2%).
  const adapterShare = peftMode === 'none' ? 1 : Math.min(0.05, 0.005 * (loraRank / 8));
  const trainableParamCount = peftMode === 'none' ? paramCount : Math.ceil(paramCount * adapterShare);

  // Base-weight storage: fp16/bf16/fp32 normally, 4-bit under QLoRA.
  const baseWeightBytes = peftMode === 'qlora' ? paramCount * 0.5 : paramCount * bpv;
  // Adapter weights live at training precision on top of the base.
  const adapterWeightBytes = peftMode === 'none' ? 0 : trainableParamCount * bpv;
  const weightsBytes = baseWeightBytes + adapterWeightBytes;
  const gradBytes = trainableParamCount * 4; // fp32 grads on trainable params only
  let optimizerBytes = 0;
  switch (inputs.optimizer) {
    case 'adam':
    case 'adamw':
      // m + v + fp32 master weights
      optimizerBytes = trainableParamCount * 4 * 2 + trainableParamCount * 4;
      break;
    case 'adamw-8bit':
      // bitsandbytes 8-bit AdamW: int8 m + int8 v + fp32 master
      optimizerBytes = trainableParamCount * 1 * 2 + trainableParamCount * 4;
      break;
    case 'lion':
      // single fp32 momentum + fp32 master
      optimizerBytes = trainableParamCount * 4 + trainableParamCount * 4;
      break;
    case 'lion-8bit':
      // int8 momentum + fp32 master
      optimizerBytes = trainableParamCount * 1 + trainableParamCount * 4;
      break;
    case 'schedulefree-adamw':
      // Schedule-Free has one exp_avg z buffer (no v); + master
      optimizerBytes = trainableParamCount * 4 + trainableParamCount * 4;
      break;
    case 'sophia':
      // m + diagonal Hessian estimate + master
      optimizerBytes = trainableParamCount * 4 * 2 + trainableParamCount * 4;
      break;
    case 'muon':
      // Muon stores a single fp32 momentum for matrix params; scalars use
      // AdamW under the hood. Approximate at AdamW-like cost; in practice
      // Muon trims 30-40% off but our gold is "no surprise OOM", so we keep
      // the upper bound.
      optimizerBytes = trainableParamCount * 4 + trainableParamCount * 4;
      break;
    case 'sgd':
      optimizerBytes = 0;
      break;
  }
  // Attention scores join the activation pool that backward must retain. Flash
  // already zeroed them per-layer, so this only bites non-Flash long-context.
  const activationPoolWithBatch = activationBytesWithBatch + attentionScratchBytesWithBatch;
  const activationsForBackward = inputs.gradientCheckpointing
    ? activationPoolWithBatch * 0.5
    : activationPoolWithBatch;
  const trainingTotal = weightsBytes + gradBytes + optimizerBytes + activationsForBackward;

  const inferenceActivations = activationBytesWithBatch + attentionScratchBytesWithBatch;
  const inferenceTotal = weightsBytes + inferenceActivations + kvCacheBytesPerSeq * batch;

  // Calibration multipliers — default to 1 when no past runs exist.
  const stepCalibration = inputs.calibration?.stepSecondsMultiplier ?? 1;
  const memCalibration  = inputs.calibration?.peakMemoryMultiplier ?? 1;
  const calibratedTrainingTotal = trainingTotal * memCalibration;
  const calibratedInferenceTotal = inferenceTotal * memCalibration;

  // Per-GPU predictions — roofline, not FLOPs-only. A training step both
  // computes (FLOPs ÷ peak·MFU) and streams memory (weights fwd+bwd, gradient
  // writes, optimizer state read+write, activations out+back). Whichever is
  // slower sets the step time; small-batch or wide-shallow models are very
  // often on the memory side, which a pure-TFLOPS estimate gets badly wrong.
  const trainTrafficBytes =
    2 * weightsBytes +                       // weights read on forward + backward
    2 * gradBytes +                          // grads written, then read by optimizer
    2 * optimizerBytes +                     // optimizer state read + write
    2 * activationsForBackward;              // activations written fwd, read bwd
  const inferTrafficBytes =
    weightsBytes + inferenceActivations + kvCacheBytesPerSeq * batch;

  const perGpu: GpuPrediction[] = GPU_SPECS.map((gpu) => {
    const hw = GPU_HARDWARE.find(g => g.id === gpu.id)!;
    const rooflineOpts = {
      computeUtilization: UTILIZATION_FACTOR,
      memoryUtilization: BANDWIDTH_UTILIZATION,
    };
    const train = rooflineTime(flopsTotalPerStep, trainTrafficBytes, hw, rooflineOpts);
    const infer = rooflineTime(flopsForwardPerStep, inferTrafficBytes, hw, rooflineOpts);
    const trainingStepSeconds = train.seconds * stepCalibration;
    const inferenceStepSeconds = infer.seconds * stepCalibration;

    const usableBytes = gpu.memoryGB * 1024 ** 3 * 0.85; // 85% usable after CUDA overhead
    const fitsTraining = calibratedTrainingTotal <= usableBytes;
    const fitsInference = calibratedInferenceTotal <= usableBytes;
    const trainingHeadroomPct = ((usableBytes - calibratedTrainingTotal) / usableBytes) * 100;

    const trainingNote = fitsTraining
      ? `Fits with ${trainingHeadroomPct.toFixed(0)}% headroom`
      : `OOM by ${formatBytes(calibratedTrainingTotal - usableBytes)}`;
    const inferenceNote = fitsInference
      ? `Fits, ${formatBytes(usableBytes - calibratedInferenceTotal)} free`
      : `OOM by ${formatBytes(calibratedInferenceTotal - usableBytes)}`;

    return {
      gpu,
      trainingStepSeconds,
      inferenceStepSeconds,
      trainingBoundBy: train.boundBy,
      inferenceBoundBy: infer.boundBy,
      fitsTraining,
      fitsInference,
      trainingHeadroomPct,
      trainingNote,
      inferenceNote,
    };
  });

  return {
    layers: sortedLayers,
    totals: {
      paramCount,
      trainableParamCount,
      paramBytes,
      activationBytes,
      activationBytesWithBatch,
      attentionScratchBytes,
      attentionScratchBytesWithBatch,
      kvCacheBytesPerSeq,
      flopsMAC,
      flopsForwardPerStep,
      flopsBackwardPerStep,
      flopsTotalPerStep,
    },
    trainingMemory: {
      weightsBytes,
      gradBytes,
      optimizerBytes,
      activationsBytes: activationsForBackward,
      totalBytes: trainingTotal,
    },
    inferenceMemory: {
      weightsBytes,
      activationsBytes: inferenceActivations,
      kvCacheBytes: kvCacheBytesPerSeq * batch,
      totalBytes: inferenceTotal,
    },
    perGpu,
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// Formatting helpers
// ─────────────────────────────────────────────────────────────────────────────

export function formatBytes(bytes: number): string {
  if (!isFinite(bytes) || bytes <= 0) return ', ';
  const sign = bytes < 0 ? '-' : '';
  const abs = Math.abs(bytes);
  if (abs >= 1024 ** 3) return `${sign}${(abs / 1024 ** 3).toFixed(2)} GB`;
  if (abs >= 1024 ** 2) return `${sign}${(abs / 1024 ** 2).toFixed(1)} MB`;
  if (abs >= 1024)      return `${sign}${(abs / 1024).toFixed(1)} KB`;
  return `${sign}${abs.toFixed(0)} B`;
}

export function formatParams(n: number): string {
  if (!isFinite(n) || n <= 0) return ', ';
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return n.toString();
}

export function formatSeconds(s: number): string {
  if (!isFinite(s) || s <= 0) return ', ';
  // Drop into ns when the value is sub-microsecond — otherwise tiny models
  // all collapse to "0.0 µs" and the GPU comparison looks broken.
  if (s < 1e-6) return `${(s * 1e9).toFixed(1)} ns`;
  if (s < 0.001) return `${(s * 1e6).toFixed(1)} µs`;
  if (s < 1)     return `${(s * 1000).toFixed(1)} ms`;
  if (s < 60)    return `${s.toFixed(2)} s`;
  return `${(s / 60).toFixed(1)} min`;
}

export const DEFAULT_COST_INPUTS: ModelCostInputs = {
  precision: 'bf16',
  batchSize: 32,
  seqLen: 1,
  optimizer: 'adamw',
  gradientCheckpointing: false,
  peft: 'none',
  loraRank: 8,
};
