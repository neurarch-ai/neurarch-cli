/**
 * FLOPs estimator — Multiply-Accumulate Operations (MACs) per layer.
 *
 * Convention: 1 MAC = 2 FLOPs (one multiply + one add).
 * We return MACs; the caller can display as "MACs" or "FLOPs × 2".
 *
 * All estimates assume batch_size = 1 (caller multiplies by batch if needed).
 */

import { estimateLayerParams } from './paramEstimator';

/** Safe number coercion */
function n(v: any, fallback = 0): number {
  const x = typeof v === 'number' ? v : Number(v);
  return isFinite(x) && x > 0 ? x : fallback;
}

/** Spatial element count from shape (everything after batch + channel dims) */
function spatialElements(shape: number[]): number {
  if (shape.length < 3) return 1;
  return shape.slice(2).reduce((a, b) => a * b, 1);
}

/**
 * Estimate MACs (Multiply-Accumulate Operations) for a single layer.
 * Returns 0 if the layer has no multiply-accumulate ops (activations, pooling, etc.)
 */
export function estimateLayerFlops(
  type: string,
  params: Record<string, any>,
  inputShape: number[],  // no batch dim — e.g. [3, 224, 224] or [512]
  outputShape: number[], // same convention
): number {
  const p = params;

  // Token mixers the HF loader builds with the config's exact geometry: the
  // projections are T x (weights) MACs, which the exact parameter count
  // already holds, plus the attention term where the layer attends. Without
  // that geometry (a hand-built template) the generic cases below apply.
  {
    const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
    const exact =
      (type === 'mla' && n(p.qkNopeHeadDim) > 0 && n(p.vHeadDim) > 0 && n(p.numHeads) > 0) ||
      (type === 'mamba' && n(p.dtRank) > 0) ||
      (type === 'mamba2' && n(p.numHeads) > 0) ||
      (type === 'gatedDeltaNet' && n(p.numKeyHeads) > 0) ||
      (type === 'localAttention' && (p.numKVHeads != null || p.headDim != null));
    if (exact) {
      const proj = T * estimateLayerParams(type as any, p, inputShape);
      if (type === 'mla') return proj + T * T * n(p.numHeads) * (n(p.qkNopeHeadDim) + n(p.ropeHeadDim));
      if (type === 'localAttention') {
        const H = n(p.numHeads, 8);
        const hd = n(p.headDim, H > 0 ? Math.floor(n(p.embedDim, 512) / H) : 64);
        // Each query attends to at most windowSize keys.
        return proj + T * Math.min(T, n(p.windowSize, 256)) * H * hd;
      }
      return proj;
    }
  }

  switch (type) {
    // ── Linear / Dense ──────────────────────────────────────────────────────
    case 'linear': {
      const inF  = n(p.inFeatures  ?? inputShape[inputShape.length - 1]);
      const outF = n(p.outFeatures ?? outputShape[outputShape.length - 1]);
      // Batched: all dims except the last are "batch" — just multiply them through
      const batch = outputShape.slice(0, -1).reduce((a, b) => a * b, 1) || 1;
      return inF * outF * batch; // MACs
    }

    // ── Convolutions ─────────────────────────────────────────────────────────
    case 'conv2d': {
      const Cin  = n(p.inChannels  ?? inputShape[0],  1);
      const Cout = n(p.outChannels ?? outputShape[0], 1);
      const kH   = n(p.kernelSize, 3);
      const kW   = typeof p.kernelSize === 'object' ? n(p.kernelSize[1], kH) : kH;
      const groups = n(p.groups, 1);
      const Hout = outputShape[1] ?? 1;
      const Wout = outputShape[2] ?? 1;
      return (Cin / groups) * Cout * kH * kW * Hout * Wout;
    }
    case 'conv1d': {
      const Cin  = n(p.inChannels  ?? inputShape[0], 1);
      const Cout = n(p.outChannels ?? outputShape[0], 1);
      const kL   = n(p.kernelSize, 3);
      const Lout = outputShape[1] ?? 1;
      return Cin * Cout * kL * Lout;
    }
    case 'conv3d': {
      const Cin  = n(p.inChannels  ?? inputShape[0], 1);
      const Cout = n(p.outChannels ?? outputShape[0], 1);
      const k    = n(p.kernelSize, 3);
      const spat = spatialElements(outputShape);
      return Cin * Cout * k * k * k * spat;
    }
    case 'depthwiseConv2d': {
      const Cin = n(p.inChannels ?? inputShape[0], 1);
      const dm  = n(p.depthMultiplier, 1);
      const k   = n(p.kernelSize, 3);
      const spat = spatialElements(outputShape);
      return Cin * dm * k * k * spat;
    }
    case 'separableConv2d': {
      const Cin  = n(p.inChannels  ?? inputShape[0], 1);
      const Cout = n(p.outChannels ?? outputShape[0], Cin);
      const k    = n(p.kernelSize, 3);
      const spat = spatialElements(outputShape);
      const depthwise  = Cin * k * k * spat;
      const pointwise  = Cin * Cout * spat;
      return depthwise + pointwise;
    }
    case 'transposeConv2d': {
      // Same flop formula as conv (input and output swap roles)
      const Cin  = n(p.inChannels  ?? inputShape[0], 1);
      const Cout = n(p.outChannels ?? outputShape[0], 1);
      const k    = n(p.kernelSize, 3);
      const spat = spatialElements(outputShape);
      return Cin * Cout * k * k * spat;
    }

    // ── Attention ─────────────────────────────────────────────────────────────
    case 'multiHeadAttention':
    case 'attention':
    case 'selfAttention':
    case 'crossModalAttention':
    case 'causalAttention': {
      const D  = n(p.embedDim ?? p.hiddenDim ?? inputShape[inputShape.length - 1]);
      const T  = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      if (D === 0) return 0;
      // QKV projections: 3 × T × D × D
      const qkv = 3 * T * D * D;
      // Attention matrix: T × T × D (softmax negligible)
      const attn = T * T * D;
      // Output projection: T × D × D
      const out = T * D * D;
      return qkv + attn + out;
    }
    case 'windowAttention': {
      // Per-window attention: W²×W² instead of T×T; W = windowSize
      const D  = n(p.embedDim, 96);
      const W  = n(p.windowSize, 7);
      const T  = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : W * W;
      const numWindows = Math.max(1, Math.round(T / (W * W)));
      const wsq = W * W;
      return numWindows * (3 * wsq * D * D + wsq * wsq * D + wsq * D * D);
    }
    case 'groupedQueryAttention': {
      const D   = n(p.embedDim, 4096);
      const H   = n(p.numHeads, 32);
      const Hkv = n(p.numKVHeads, H);
      const T   = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      if (D === 0) return 0;
      // head_dim can be decoupled from D/H (e.g. Gemma's 256); honour it.
      const headDim = n(p.headDim, H > 0 ? Math.floor(D / H) : 128);
      const qDim = H * headDim;
      const kvDim = Hkv * headDim;
      // Q proj + KV proj (reduced) + attn + out proj
      const q_proj = T * D * qDim;
      const kv_proj = 2 * T * D * kvDim;
      const attn_w = T * T * qDim;
      const o_proj = T * qDim * D;
      return q_proj + kv_proj + attn_w + o_proj;
    }

    // ── Recurrent ─────────────────────────────────────────────────────────────
    case 'lstm': {
      const H = n(p.hiddenSize, 128);
      const I = n(p.inputSize ?? inputShape[inputShape.length - 1], H);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      const L = n(p.numLayers, 1);
      // Per gate, per timestep: I→H + H→H; 4 gates for LSTM
      const layer0 = 4 * T * (I * H + H * H);
      const layerRest = L > 1 ? (L - 1) * 4 * T * 2 * H * H : 0;
      return layer0 + layerRest;
    }
    case 'gru': {
      const H = n(p.hiddenSize, 128);
      const I = n(p.inputSize ?? inputShape[inputShape.length - 1], H);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      const L = n(p.numLayers, 1);
      const layer0 = 3 * T * (I * H + H * H);
      const layerRest = L > 1 ? (L - 1) * 3 * T * 2 * H * H : 0;
      return layer0 + layerRest;
    }
    case 'rnn': {
      const H = n(p.hiddenSize, 128);
      const I = n(p.inputSize ?? inputShape[inputShape.length - 1], H);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return T * (I * H + H * H);
    }
    case 'bidirectionalLSTM': {
      const H = n(p.hiddenSize, 128);
      const I = n(p.inputSize ?? inputShape[inputShape.length - 1], H);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return 2 * 4 * T * (I * H + H * H);
    }

    // ── Transformer block ─────────────────────────────────────────────────────
    case 'transformerBlock': {
      // See paramEstimator: templates written in paper notation say dModel/dFf.
      const D  = n(p.embedDim ?? p.hiddenDim ?? p.dModel);
      const ff = n(p.ffDim ?? p.dFf, D > 0 ? D * 4 : 0);
      const T  = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      if (D === 0) return 0;
      const mha = 4 * T * D * D + T * T * D; // QKV+O proj + attn weights
      const ffn = 2 * T * D * ff;             // up + down projections
      return mha + ffn;
    }

    // ── Feed-forward (MLP block) ──────────────────────────────────────────────
    case 'feedForward': {
      const D  = n(p.embedDim ?? p.hiddenDim);
      const ff = n(p.ffDim, D > 0 ? D * 4 : 0);
      const T  = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return D > 0 && ff > 0 ? 2 * T * D * ff : 0;
    }

    // ── Normalization (lightweight but non-zero) ──────────────────────────────
    case 'batchNorm':
    case 'layerNorm':
    case 'rmsNorm':
    case 'instanceNorm':
    case 'groupNorm': {
      // normalize + scale + shift ≈ 4–5 ops/element; we use 4
      const elems = outputShape.reduce((a, b) => a * b, 1);
      return Math.round(elems * 2); // 2 MACs: (x - μ)/σ * γ + β
    }

    // ── Pooling ───────────────────────────────────────────────────────────────
    case 'maxpool2d':
    case 'avgpool2d': {
      const k    = n(p.kernelSize, 2);
      const spat = spatialElements(outputShape);
      const C    = outputShape[0] ?? 1;
      return C * k * k * spat; // compare k² elements per output
    }
    case 'adaptiveAvgPool2d':
    case 'globalAvgPool2d': {
      const Cin   = inputShape[0] ?? 1;
      const inSpat = spatialElements(inputShape);
      return Cin * inSpat; // sum over spatial, divide (1 add per element)
    }

    // ── Activations (element-wise, ~1 MAC each) ───────────────────────────────
    case 'relu':
    case 'leakyRelu':
    case 'sigmoid':
    case 'tanh':
    case 'softmax': {
      return outputShape.reduce((a, b) => a * b, 1);
    }
    case 'gelu':
    case 'swish':
    case 'silu': {
      // GELU/Swish are heavier (~8 ops each), approximate
      return outputShape.reduce((a, b) => a * b, 1) * 4;
    }

    // ── Embedding lookup (0 MACs — just a gather) ────────────────────────────
    case 'embedding':
    case 'embeddingBag':
    case 'positionalEncoding':
    case 'rope':
      return 0;

    // ── Transformer extras ────────────────────────────────────────────────────
    case 'swiglu': {
      const D = n(p.embedDim ?? p.inFeatures, 4096);
      const I = n(p.intermediateSize ?? p.hiddenFeatures ?? p.ffDim, Math.round(D * 8 / 3));
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // gate(D→I) + up(D→I) + element-wise SiLU+mul + down(I→D)
      return T > 0 && D > 0 && I > 0 ? T * (2 * D * I + I + I * D) : 0;
    }
    case 'moeLayer': {
      const D = n(p.embedDim, 512);
      const E = n(p.numExperts, 8);
      const K = n(p.topK, 2);
      const I = n(p.expertDim ?? p.ffDim, Math.round(D * 8 / 3));
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // router: T·D·E  +  topK experts × swiglu cost per token
      return T > 0 && D > 0 && I > 0 ? T * D * E + K * T * (2 * D * I + I + I * D) : 0;
    }
    case 'patchEmbed': {
      const P    = n(p.patchSize, 16);
      const D    = n(p.embedDim, 768);
      const inC  = n(p.inChans ?? p.inChannels, 3);
      const H    = inputShape[1] ?? 224;
      const W    = inputShape[2] ?? 224;
      const nPat = Math.floor(H / P) * Math.floor(W / P);
      return inC * D * P * P * nPat; // convolution as patch proj
    }
    case 'seBlock': {
      const C    = n(p.channels, 64);
      const r    = n(p.reductionRatio ?? p.reduction, 16);
      const mid  = Math.max(1, Math.floor(C / r));
      const spat = spatialElements(inputShape);
      // GAP(C·spat) + FC1(C·mid) + FC2(mid·C)
      return C * spat + C * mid + mid * C;
    }
    case 'alibi':
    case 'dropPath':
    case 'layerScale':
      return 0;

    // ── Frontier architectures (2024-2025) ────────────────────────────────────
    case 'mla':
    case 'differentialAttention':
    case 'retention': {
      const D = n(p.embedDim ?? p.dModel, 512);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      if (D === 0) return 0;
      // QKV+O projections + attention/retention matrix
      return 4 * T * D * D + T * T * D;
    }
    case 'mamba2':
    case 'rwkv':
    case 'xlstm':
    case 'rgLru':
    case 'hyena':
    case 'tttLayer':
    case 'titansMemory': {
      // Sub-quadratic sequence mixers ~ linear in T with a few square projections
      const D = n(p.dModel ?? p.embedDim, 512);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return D > 0 ? 4 * T * D * D : 0;
    }
    case 'mixtureOfDepths': {
      const D = n(p.dModel, 512);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return D > 0 ? T * D : 0; // router cost only; routed block counts separately
    }
    case 'multiTokenPrediction': {
      const D = n(p.dModel, 512);
      const V = n(p.vocabSize, 32000);
      const k = n(p.numFutureTokens, 2);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return D > 0 && V > 0 ? k * T * D * V : 0;
    }
    case 'kan': {
      const inF = n(p.inFeatures, 128);
      const outF = n(p.outFeatures, 128);
      const grid = n(p.gridSize, 5);
      const order = n(p.splineOrder, 3);
      const batch = outputShape.slice(0, -1).reduce((a, b) => a * b, 1) || 1;
      return inF * outF * (grid + order + 1) * batch;
    }
    case 'geglu': {
      const D = n(p.dim, 512);
      const I = n(p.hiddenDim, D > 0 ? D * 4 : 0);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return D > 0 && I > 0 ? T * (2 * D * I + I + I * D) : 0;
    }
    case 'grn':
    case 'qkNorm': {
      const elems = outputShape.reduce((a, b) => a * b, 1);
      return Math.round(elems * 2);
    }

    // ── Frontier architectures (new batch) ────────────────────────────────────
    case 'deltaNet':
    case 'gatedDeltaNet':
    case 'gatedLinearAttention':
    case 's4Layer': {
      // Linear-time sequence mixers: ~ a few square projections per token, no T² term
      const D = n(p.dModel ?? p.embedDim, 512);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return D > 0 ? 4 * T * D * D : 0;
    }
    case 'nativeSparseAttention': {
      const D = n(p.embedDim, 512);
      const blk = n(p.blockSize, 64);
      const top = n(p.topBlocks, 16);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // projections + sparse attention over selected blocks only
      return D > 0 ? 4 * T * D * D + T * (top * blk) * D : 0;
    }
    case 'ditBlock': {
      const D = n(p.hiddenDim, 1152);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      if (D === 0) return 0;
      // attention (QKVO + scores) + MLP (4×)
      return 4 * T * D * D + T * T * D + 2 * T * D * (D * 4);
    }
    case 'sharedExpertMoE': {
      const D = n(p.embedDim, 4096);
      const s = n(p.numSharedExperts, 2);
      const K = n(p.topK, 6);
      const I = n(p.expertDim, 1408);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // router + (topK routed + shared) experts, each ~ gate+up+down
      return D > 0 && I > 0 ? T * D * n(p.numExperts, 64) + (K + s) * T * (2 * D * I + I + I * D) : 0;
    }
    case 'vectorQuantizer': {
      const cb = n(p.codebookSize, 8192);
      const D = n(p.embedDim, 256);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // nearest-neighbour distance to every codebook entry
      return cb > 0 && D > 0 ? T * cb * D : 0;
    }
    case 'residualVQ': {
      const q = n(p.numQuantizers, 8);
      const cb = n(p.codebookSize, 1024);
      const D = n(p.embedDim, 256);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return q > 0 && cb > 0 && D > 0 ? T * q * cb * D : 0;
    }
    case 'perceiverLatent': {
      const nL = n(p.numLatents, 64);
      const lD = n(p.latentDim, 768);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // latents cross-attend over the input sequence
      return lD > 0 ? nL * T * lD + 4 * nL * lD * lD : 0;
    }
    case 'convNeXtBlock': {
      const dim = n(p.dim, 96);
      const k = n(p.kernelSize, 7);
      const ex = n(p.expandRatio, 4);
      const spat = spatialElements(outputShape);
      // depthwise conv + two pointwise convs
      return dim > 0 ? dim * k * k * spat + 2 * dim * (dim * ex) * spat : 0;
    }
    case 'dyt':
    case 'film': {
      // element-wise scale/shift
      return outputShape.reduce((a, b) => a * b, 1);
    }
    case 'crossNetworkDCN': {
      const nL = n(p.numLayers, 3);
      const D = n(p.inputDim, 256);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return D > 0 ? T * nL * D * D : 0;
    }
    case 'ftTransformerBlock': {
      const D = n(p.dModel, 192);
      const ff = n(p.ffMult, 4);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      if (D === 0) return 0;
      return 4 * T * D * D + T * T * D + 2 * T * D * (D * ff);
    }
    case 'deformableAttention': {
      const D = n(p.embedDim, 256);
      const h = n(p.numHeads, 8);
      const pts = n(p.numPoints, 4);
      const lv = n(p.numLevels, 4);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // sparse sampling: linear in tokens, not quadratic
      return D > 0 ? 2 * T * D * D + T * (h * lv * pts) * D : 0;
    }
    case 'attentionPool': {
      const D = n(p.dim, 512);
      const seeds = n(p.numSeeds, 1);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // seeds attend over the full sequence
      return D > 0 ? seeds * T * D + 4 * seeds * D * D : 0;
    }
    // ── Recommendation: sequential / generative ──────────────────────────────
    case 'targetAttention': {
      const D = n(p.embedDim, 64);
      const H = n(p.hiddenDim, 36);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // One activation-unit MLP per behaviour, then a weighted sum. Linear in
      // the sequence length, which is exactly why DIN scales and full
      // self-attention over the same sequence does not.
      return D > 0 ? T * (4 * D * H + H) + T * D : 0;
    }
    case 'behaviorRetrieval': {
      if (String(p.mode ?? 'soft') === 'hard') return 0;
      const D = n(p.embedDim, 64);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return D > 0 ? T * D * D : 0;
    }
    case 'multiInterest': {
      const D = n(p.embedDim, 64);
      const K = n(p.numInterests, 4);
      const it = n(p.numIterations, 3);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return D > 0 ? T * D * D + it * T * K * D : 0;
    }
    case 'hstuBlock': {
      const D = n(p.embedDim, 512);
      const H = n(p.numHeads, 4);
      const dv = n(p.linearDim, 128);
      const dqk = n(p.attnDim, 128);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      if (D === 0) return 0;
      const proj = T * D * H * (2 * dv + 2 * dqk) + T * H * dv * D;
      const attn = T * T * H * (dqk + dv);
      return proj + attn;
    }

    // ── Video latents / world models ─────────────────────────────────────────
    case 'causalConv3d': {
      const inC = inputShape.length >= 4 ? inputShape[0] : n(p.inChannels, 1);
      const outC = n(p.outChannels, 128);
      const k = n(p.kernelSize, 3);
      const vox = outputShape.length >= 4
        ? outputShape[1] * outputShape[2] * outputShape[3]
        : 1;
      return inC * outC * k * k * k * vox;
    }
    case 'rssm': {
      const det = n(p.deterDim, 512);
      const st = n(p.stochDim, 32);
      const cls = Math.max(1, n(p.stochClasses, 1));
      const hid = n(p.hiddenDim, 512);
      const flat = st * cls;
      // One step: the GRU cell plus the prior and posterior heads.
      return 3 * (det + flat) * det + 2 * (det * hid + hid * flat);
    }
    case 'latentActionModel': {
      const inD = inputShape.length >= 1 ? inputShape[inputShape.length - 1] : 512;
      const hid = n(p.hiddenDim, 512);
      const lat = n(p.latentDim, 32);
      const T = inputShape.length >= 2 ? Math.max(1, inputShape[inputShape.length - 2] - 1) : 1;
      return T * (2 * inD * hid + hid * lat);
    }
    case 'jepaPredictor': {
      const D = n(p.embedDim, 768);
      const pd = n(p.predictorDim, 384);
      const depth = n(p.depth, 6);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      if (D === 0 || pd === 0) return 0;
      return 2 * T * D * pd + depth * (4 * T * pd * pd + T * T * pd + 2 * T * pd * (4 * pd));
    }
    case 'emaTarget':
      // The forward pass through the momentum copy is the encoder's own cost,
      // already counted on the branch this node shadows.
      return 0;

    // ── Multimodal connectors / retrieval objectives ─────────────────────────
    case 'patchMerger': {
      const k = Math.max(1, n(p.mergeSize, 2));
      const inD = n(p.inDim, inputShape.length >= 1 ? inputShape[inputShape.length - 1] : 1280);
      const outD = n(p.outDim, 3584);
      const merged = inD * k * k;
      const outTokens = outputShape.length >= 2 ? outputShape[outputShape.length - 2] : 1;
      return outTokens * (merged * merged + merged * outD);
    }
    case 'contrastiveHead': {
      const inD = inputShape.length >= 1 ? inputShape[inputShape.length - 1] : 0;
      const outD = n(p.projDim, 512);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      return T * inD * outD;
    }
    case 'matryoshkaHead':
      // A slice. Free.
      return 0;
    case 'lateInteraction': {
      // Every query token against every document token: the cost this design
      // trades a bigger index for, and the reason it is not a dot product.
      // Only the query side's shape reaches this function, so the document
      // length is taken as equal to it: an estimate, and stated as one rather
      // than quietly reported as the document length.
      const D = n(p.embedDim, inputShape.length >= 1 ? inputShape[inputShape.length - 1] : 128);
      const lq = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      const ld = n(p.docLen, lq);
      return lq * ld * D;
    }
    case 'revIN':
      // normalize + affine: element-wise over input
      return inputShape.reduce((a, b) => a * b, 1) * 2;
    case 'seriesDecomp':
      // moving average over the sequence
      return inputShape.reduce((a, b) => a * b, 1) * n(p.kernelSize, 25);
    case 'setAbstraction': {
      const mlp = Array.isArray(p.mlp) ? (p.mlp as number[]).map((x) => n(x, 0)) : [64, 64, 128];
      const numPoints = n(p.numPoints, 512);
      const numSamples = n(p.numSamples, 32);
      let inC = 3 + 3;
      let total = 0;
      for (const outC of mlp) {
        total += inC * outC; // 1x1 conv MAC per (point, sample)
        inC = outC;
      }
      return numPoints * numSamples * total;
    }
    case 'sparseConv3d': {
      const inC = n(p.inChannels, 32);
      const outC = n(p.outChannels, 64);
      const k = n(p.kernelSize, 3);
      const spat = spatialElements(outputShape);
      return inC > 0 && outC > 0 ? inC * outC * k * k * k * spat : 0;
    }
    case 'nerfPositionalEncoding':
      // sin/cos over each frequency
      return inputShape.reduce((a, b) => a * b, 1) * n(p.numFrequencies, 10) * 2;
    case 'dividedSpaceTimeAttention': {
      const D = n(p.embedDim, 768);
      const T = inputShape.length >= 2 ? inputShape[inputShape.length - 2] : 1;
      // two attention passes (space + time): projections + scores
      return D > 0 ? 2 * (4 * T * D * D + T * T * D) : 0;
    }
    case 'tubeletEmbed': {
      const D = n(p.embedDim, 768);
      const t = Array.isArray(p.tubeletSize) ? (p.tubeletSize as number[]).map((x) => n(x, 1)) : [2, 16, 16];
      const inC = n(p.inChans ?? p.inChannels, 3);
      const kvol = (t[0] || 1) * (t[1] || 1) * (t[2] || 1);
      const numTubelets = outputShape.length >= 1 ? outputShape[outputShape.length - 2] ?? 196 : 196;
      return D > 0 ? numTubelets * inC * D * kvol : 0;
    }

    // ── Dropout / Flatten / IO (0 MACs) ──────────────────────────────────────
    case 'dropout':
    case 'flatten':
    case 'input':
    case 'output':
      return 0;

    default:
      return 0;
  }
}

/**
 * Format a MAC/FLOPs count with G / M / K suffixes.
 * Returns "—" for zero.
 */
export function fmtFlops(macs: number): string {
  if (!isFinite(macs) || isNaN(macs) || macs <= 0) return ', ';
  if (macs >= 1e12) return `${(macs / 1e12).toFixed(2)} T`;
  if (macs >= 1e9)  return `${(macs / 1e9).toFixed(2)} G`;
  if (macs >= 1e6)  return `${(macs / 1e6).toFixed(1)} M`;
  if (macs >= 1e3)  return `${(macs / 1e3).toFixed(1)} K`;
  return macs.toString();
}

/** Format bytes with MB / KB suffixes */
export function fmtBytes(bytes: number): string {
  if (!isFinite(bytes) || bytes <= 0) return ', ';
  if (bytes >= 1_073_741_824) return `${(bytes / 1_073_741_824).toFixed(2)} GB`;
  if (bytes >= 1_048_576)     return `${(bytes / 1_048_576).toFixed(1)} MB`;
  if (bytes >= 1_024)         return `${(bytes / 1_024).toFixed(1)} KB`;
  return `${bytes} B`;
}
