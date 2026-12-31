import { ComponentType, MLComponent, TensorShape } from '@/types';

export interface ComponentDefinition {
  type: ComponentType;
  name: string;
  icon: string;
  category: 'basic' | 'cv' | 'nlp' | 'llm' | 'audio' | 'tabular' | 'rl' | 'graph' | 'multimodal' | 'activation' | 'normalization' | 'utility';
  defaultParams: Record<string, any>;
  computeOutputShape: (inputShape: TensorShape, params: Record<string, any>, allInputShapes?: TensorShape[]) => TensorShape;
}

// Conv params may be scalars OR per-dimension tuples/arrays (PyTorch accepts
// kernel_size=(3,5); the parser produces arrays for those). Resolve the value
// for spatial dimension `i`, falling back to the scalar / first entry.
const convDim = (v: any, i: number, fallback: number): number => {
  const raw = Array.isArray(v) ? (v[i] ?? v[0]) : v;
  const n = Number(raw);
  return Number.isFinite(n) ? n : fallback;
};

/** Standard conv output-length formula with dilation:
 *  floor((L + 2p - d*(k-1) - 1) / s + 1). With d=1 this reduces to the
 *  familiar floor((L + 2p - k) / s + 1). */
const convOutLen = (len: number, params: Record<string, any>, i: number): number => {
  const k = convDim(params.kernelSize, i, 3);
  const s = convDim(params.stride, i, 1);
  const p = convDim(params.padding, i, 0);
  const d = convDim(params.dilation, i, 1);
  return Math.floor((len + 2 * p - d * (k - 1) - 1) / s + 1);
};

// Helper function for conv output shape calculation
const conv2dOutputShape = (inputShape: TensorShape, params: Record<string, any>): TensorShape => {
  if (inputShape.length >= 3) {
    const [, h, w] = inputShape;
    const { outChannels } = params;
    return [outChannels, convOutLen(h, params, 0), convOutLen(w, params, 1)];
  }
  return inputShape;
};

// Batchless convention: conv1d input is [C, L] (channels, samples). Rank-3+
// inputs are treated as having leading batch-like dims, so channels sit at
// rank-2 and length at rank-1 in every case.
const conv1dOutputShape = (inputShape: TensorShape, params: Record<string, any>): TensorShape => {
  if (inputShape.length >= 2) {
    const l = inputShape[inputShape.length - 1];
    const { outChannels } = params;
    return [...inputShape.slice(0, -2), outChannels, convOutLen(l, params, 0)];
  }
  return inputShape;
};

const pool2dOutputShape = (inputShape: TensorShape, params: Record<string, any>): TensorShape => {
  if (inputShape.length >= 3) {
    const [c, h, w] = inputShape;
    // torch's MaxPool2d / AvgPool2d both take padding, and this ignored it, so
    // the graph reported a shape one pixel short of what the exported model
    // would really produce. ResNet's stem is the canonical case: its pool is
    // 3×3/2 with padding 1, which is what makes the ladder 56 → 28 → 14 → 7
    // rather than starting at 55.
    //
    // kernelSize / stride / padding may also be per-axis tuples (EEGNet pools
    // 1x4, then 1x8). Doing the arithmetic on the array itself yielded NaN,
    // which then propagated through every downstream layer and silently voided
    // the parameter count. convOutLen resolves each axis the way conv does; for
    // scalars it is the same formula this used to compute.
    const p = { ...params, stride: params.stride ?? params.kernelSize };
    return [c, convOutLen(h, p, 0), convOutLen(w, p, 1)];
  }
  return inputShape;
};

/** A recurrent layer's output shape.
 *
 * `returnSequences: false` means the layer hands on the last step only, which
 * is what the Keras exporter has always emitted (`return_sequences=False`) and
 * what a PyTorch author writes as `out[:, -1, :]`. The shape kept the time axis
 * regardless, so a graph that pooled or fused on the collapsed vector reported
 * a mismatch against a tensor the exported code never produces. Absent means
 * sequences, which is torch's own default. */
const recurrentOutputShape = (
  inputShape: TensorShape,
  params: Record<string, any>,
  multiplier: number,
): TensorShape => {
  const hidden = (params.hiddenSize || 128) * multiplier;
  if (params.returnSequences === false) return [hidden];
  if (inputShape.length >= 3) return [inputShape[0], inputShape[1], hidden];
  return [inputShape[0] || 1, hidden];
};

export const componentRegistry: Record<ComponentType, ComponentDefinition> = {
  // ========== Basic ==========
  input: {
    type: 'input',
    name: 'Input',
    icon: '📥',
    category: 'basic',
    defaultParams: { shape: [1, 28, 28] },
    computeOutputShape: (_, params) => params.shape || [1],
  },
  output: {
    type: 'output',
    name: 'Output',
    icon: '📤',
    category: 'basic',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  linear: {
    type: 'linear',
    name: 'Linear',
    icon: '⚡',
    category: 'basic',
    defaultParams: { outFeatures: 128 },
    // nn.Linear maps the LAST dim only; leading dims (seq, tokens, ...) pass
    // through. Collapsing to [outFeatures] used to fire false blocking
    // merge-shape mismatches on residual + projection patterns.
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        return [...inputShape.slice(0, -1), params.outFeatures];
      }
      return [params.outFeatures];
    },
  },
  flatten: {
    type: 'flatten',
    name: 'Flatten',
    icon: '📄',
    category: 'basic',
    defaultParams: {},
    computeOutputShape: (inputShape) => {
      const total = inputShape.reduce((a, b) => a * b, 1);
      return [total];
    },
  },

  // ========== CV - Computer Vision ==========
  conv2d: {
    type: 'conv2d',
    name: 'Conv2D',
    icon: '🔷',
    category: 'cv',
    defaultParams: { outChannels: 32, kernelSize: 3, stride: 1, padding: 1 },
    computeOutputShape: conv2dOutputShape,
  },
  conv3d: {
    type: 'conv3d',
    name: 'Conv3D',
    icon: '🧊',
    category: 'cv',
    defaultParams: { outChannels: 32, kernelSize: 3, stride: 1, padding: 1 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 4) {
        const [, d, h, w] = inputShape;
        const { outChannels } = params;
        return [outChannels, convOutLen(d, params, 0), convOutLen(h, params, 1), convOutLen(w, params, 2)];
      }
      return inputShape;
    },
  },
  depthwiseConv2d: {
    type: 'depthwiseConv2d',
    name: 'DepthwiseConv2D',
    icon: '🔹',
    category: 'cv',
    defaultParams: { depthMultiplier: 1, kernelSize: 3, stride: 1, padding: 1 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [c, h, w] = inputShape;
        const { depthMultiplier } = params;
        const outChannels = c * depthMultiplier;
        return [outChannels, convOutLen(h, params, 0), convOutLen(w, params, 1)];
      }
      return inputShape;
    },
  },
  separableConv2d: {
    type: 'separableConv2d',
    name: 'SeparableConv2D',
    icon: '🔶',
    category: 'cv',
    defaultParams: { outChannels: 64, kernelSize: 3, stride: 1, padding: 1 },
    computeOutputShape: conv2dOutputShape,
  },
  transposeConv2d: {
    type: 'transposeConv2d',
    name: 'TransposeConv2D',
    icon: '⬆️',
    category: 'cv',
    defaultParams: { outChannels: 32, kernelSize: 3, stride: 2, padding: 1 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [, h, w] = inputShape;
        const { outChannels } = params;
        // PyTorch ConvTranspose formula:
        // (L-1)*s - 2p + d*(k-1) + output_padding + 1
        const tOut = (len: number, i: number): number => {
          const k = convDim(params.kernelSize, i, 3);
          const s = convDim(params.stride, i, 1);
          const p = convDim(params.padding, i, 0);
          const d = convDim(params.dilation, i, 1);
          const op = convDim(params.outputPadding, i, 0);
          return (len - 1) * s - 2 * p + d * (k - 1) + op + 1;
        };
        return [outChannels, tOut(h, 0), tOut(w, 1)];
      }
      return inputShape;
    },
  },
  maxpool2d: {
    type: 'maxpool2d',
    name: 'MaxPool2D',
    icon: '⬇️',
    category: 'cv',
    defaultParams: { kernelSize: 2, stride: 2, padding: 0 },
    computeOutputShape: pool2dOutputShape,
  },
  avgpool2d: {
    type: 'avgpool2d',
    name: 'AvgPool2D',
    icon: '📊',
    category: 'cv',
    defaultParams: { kernelSize: 2, stride: 2, padding: 0 },
    computeOutputShape: pool2dOutputShape,
  },
  adaptiveMaxPool2d: {
    type: 'adaptiveMaxPool2d',
    name: 'AdaptiveMaxPool2D',
    icon: '📐',
    category: 'cv',
    defaultParams: { outputSize: [1, 1] },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [c] = inputShape;
        const raw = params.outputSize ?? [1, 1];
        const outputSize: number[] = Array.isArray(raw) ? raw : [raw, raw];
        return [c, ...outputSize];
      }
      return inputShape;
    },
  },
  adaptiveAvgPool2d: {
    type: 'adaptiveAvgPool2d',
    name: 'AdaptiveAvgPool2D',
    icon: '📐',
    category: 'cv',
    defaultParams: { outputSize: [1, 1] },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [c] = inputShape;
        const raw = params.outputSize ?? [1, 1];
        const outputSize: number[] = Array.isArray(raw) ? raw : [raw, raw];
        return [c, ...outputSize];
      }
      return inputShape;
    },
  },
  globalAvgPool2d: {
    type: 'globalAvgPool2d',
    name: 'GlobalAvgPool2D',
    icon: '🌐',
    category: 'cv',
    defaultParams: {},
    computeOutputShape: (inputShape) => {
      if (inputShape.length >= 3) {
        const [c] = inputShape;
        return [c];
      }
      return inputShape;
    },
  },
  upsample: {
    type: 'upsample',
    name: 'Upsample',
    icon: '🔺',
    category: 'cv',
    defaultParams: { scaleFactor: 2 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [c, h, w] = inputShape;
        const scale = params.scaleFactor || 2;
        return [c, h * scale, w * scale];
      }
      return inputShape;
    },
  },
  pixelShuffle: {
    type: 'pixelShuffle',
    name: 'PixelShuffle',
    icon: '🔲',
    category: 'cv',
    defaultParams: { upscaleFactor: 2 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [c, h, w] = inputShape;
        const r = params.upscaleFactor || 2;
        return [Math.floor(c / (r * r)), h * r, w * r];
      }
      return inputShape;
    },
  },

  // ========== NLP - Natural Language Processing ==========
  conv1d: {
    type: 'conv1d',
    name: 'Conv1D',
    icon: '🔸',
    category: 'nlp',
    defaultParams: { outChannels: 64, kernelSize: 3, stride: 1, padding: 1 },
    computeOutputShape: conv1dOutputShape,
  },
  maxpool1d: {
    type: 'maxpool1d',
    name: 'MaxPool1D',
    icon: '⬇️',
    category: 'nlp',
    defaultParams: { kernelSize: 2, stride: 2 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        const [c, l] = inputShape;
        // Tuple-valued kernelSize / stride are legal here too; see pool2dOutputShape.
        return [c, convOutLen(l, { ...params, stride: params.stride ?? params.kernelSize }, 0)];
      }
      return inputShape;
    },
  },
  avgpool1d: {
    type: 'avgpool1d',
    name: 'AvgPool1D',
    icon: '📊',
    category: 'nlp',
    defaultParams: { kernelSize: 2, stride: 2 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        const [c, l] = inputShape;
        // Tuple-valued kernelSize / stride are legal here too; see pool2dOutputShape.
        return [c, convOutLen(l, { ...params, stride: params.stride ?? params.kernelSize }, 0)];
      }
      return inputShape;
    },
  },
  embedding: {
    type: 'embedding',
    name: 'Embedding',
    icon: '🔤',
    category: 'nlp',
    defaultParams: { numEmbeddings: 30000, embeddingDim: 128 },
    // Embedding consumes integer token ids and APPENDS an embed dim:
    // [seq] -> [seq, dim], [1, seq] -> [1, seq, dim]. The old rank>=2 branch
    // replaced the last dim, silently deleting the sequence axis.
    computeOutputShape: (inputShape, params) => {
      const dim = params.embeddingDim || params.embedDim || 128;
      return [...inputShape, dim];
    },
  },
  segmentEmbedding: {
    type: 'segmentEmbedding',
    name: 'Segment Embedding',
    icon: '🪪',
    category: 'nlp',
    defaultParams: { numSegments: 2, embeddingDim: 768 },
    // Adds a segment lookup to existing hidden states: shape-preserving.
    // Overwriting the last dim with embeddingDim would mask real width
    // mismatches (same bug the plain embedding/positionalEncoding rules had).
    computeOutputShape: (inputShape) => [...inputShape],
  },
  lstm: {
    type: 'lstm',
    name: 'LSTM',
    icon: '🔄',
    category: 'nlp',
    defaultParams: { hiddenSize: 128, numLayers: 1, bidirectional: false },
    computeOutputShape: (inputShape, params) =>
      recurrentOutputShape(inputShape, params, params.bidirectional ? 2 : 1),
  },
  gru: {
    type: 'gru',
    name: 'GRU',
    icon: '🔀',
    category: 'nlp',
    defaultParams: { hiddenSize: 128, numLayers: 1, bidirectional: false },
    computeOutputShape: (inputShape, params) =>
      recurrentOutputShape(inputShape, params, params.bidirectional ? 2 : 1),
  },
  rnn: {
    type: 'rnn',
    name: 'RNN',
    icon: '↩️',
    category: 'nlp',
    defaultParams: { hiddenSize: 128, numLayers: 1 },
    computeOutputShape: (inputShape, params) =>
      recurrentOutputShape(inputShape, params, 1),
  },
  bidirectionalLSTM: {
    type: 'bidirectionalLSTM',
    name: 'BiLSTM',
    icon: '↔️',
    category: 'nlp',
    defaultParams: { hiddenSize: 128, numLayers: 1 },
    computeOutputShape: (inputShape, params) =>
      recurrentOutputShape(inputShape, params, 2),
  },
  bidirectionalGRU: {
    type: 'bidirectionalGRU',
    name: 'BiGRU',
    icon: '↔️',
    category: 'nlp',
    defaultParams: { hiddenSize: 128, numLayers: 1 },
    computeOutputShape: (inputShape, params) => {
      const hiddenSize = params.hiddenSize || 128;
      if (inputShape.length >= 3) {
        return [inputShape[0], inputShape[1], hiddenSize * 2];
      }
      return [inputShape[0] || 1, hiddenSize * 2];
    },
  },
  attention: {
    type: 'attention',
    name: 'Attention',
    icon: '👁️',
    category: 'nlp',
    defaultParams: { embedDim: 128, numHeads: 8 },
    computeOutputShape: (inputShape) => inputShape,
  },
  selfAttention: {
    type: 'selfAttention',
    name: 'Self-Attention',
    icon: '🔍',
    category: 'nlp',
    defaultParams: { embedDim: 128, numHeads: 8 },
    computeOutputShape: (inputShape) => inputShape,
  },
  crossAttention: {
    type: 'crossAttention',
    name: 'Cross-Attention',
    icon: '🔀',
    category: 'nlp',
    defaultParams: { embedDim: 512, numHeads: 8 },
    computeOutputShape: (inputShape) => inputShape,
  },
  globalAvgPool1d: {
    type: 'globalAvgPool1d',
    name: 'GlobalAvgPool1D',
    icon: '🌐',
    category: 'nlp',
    defaultParams: {},
    computeOutputShape: (inputShape) => {
      if (inputShape.length >= 2) return [inputShape[0]];
      return inputShape;
    },
  },
  depthwiseConv1d: {
    type: 'depthwiseConv1d',
    name: 'DepthwiseConv1D',
    icon: '🔹',
    category: 'nlp',
    defaultParams: { channels: 64, kernelSize: 31, padding: 15, stride: 1 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        const [c, l] = inputShape;
        const { kernelSize, stride = 1, padding = 0 } = params;
        return [c, Math.floor((l + 2 * padding - kernelSize) / stride + 1)];
      }
      return inputShape;
    },
  },

  // ========== LLM - Large Language Models ==========
  groupedQueryAttention: {
    type: 'groupedQueryAttention',
    name: 'Grouped Query Attn',
    icon: '👥',
    // flashAttention keeps attention memory O(seq) at prefill (no N×N score
    // matrix materialised); it changes runtime memory, not the math/shapes.
    category: 'llm',
    defaultParams: { embedDim: 4096, numHeads: 32, numKVHeads: 8, flashAttention: true },
    computeOutputShape: (inputShape) => inputShape,
  },
  causalAttention: {
    type: 'causalAttention',
    name: 'Causal Attention',
    icon: '🔒',
    category: 'llm',
    defaultParams: { embedDim: 512, numHeads: 8 },
    computeOutputShape: (inputShape) => inputShape,
  },
  multiHeadAttention: {
    type: 'multiHeadAttention',
    name: 'Multi-Head Attention',
    icon: '🎯',
    category: 'llm',
    defaultParams: { embedDim: 512, numHeads: 8, flashAttention: false },
    computeOutputShape: (inputShape) => inputShape,
  },
  localAttention: {
    type: 'localAttention',
    name: 'Local Attention',
    icon: '🪟',
    category: 'llm',
    defaultParams: { embedDim: 512, numHeads: 8, windowSize: 256 },
    computeOutputShape: (inputShape) => inputShape,
  },
  linearAttention: {
    type: 'linearAttention',
    name: 'Linear Attention',
    icon: '📈',
    category: 'llm',
    defaultParams: { embedDim: 512, numHeads: 8, featureMap: 'elu' },
    computeOutputShape: (inputShape) => inputShape,
  },
  transformerBlock: {
    type: 'transformerBlock',
    name: 'Transformer Block',
    icon: '⚙️',
    category: 'llm',
    defaultParams: { embedDim: 512, numHeads: 8, ffDim: 2048 },
    computeOutputShape: (inputShape) => inputShape,
  },
  positionalEncoding: {
    type: 'positionalEncoding',
    name: 'Positional Encoding',
    icon: '📍',
    category: 'llm',
    defaultParams: { maxLen: 512, embedDim: 512 },
    // Adding a positional encoding never changes the tensor shape. The old
    // behaviour overwrote the last dim with the layer's own embedDim, which
    // MASKED real width mismatches downstream instead of surfacing them
    // (the shape gate compares upstream width against attention/linear dims,
    // so passing the true input through lets that check fire).
    computeOutputShape: (inputShape) => inputShape,
  },
  learnedPositionalEmbedding: {
    type: 'learnedPositionalEmbedding',
    name: 'Learned Pos Embed',
    icon: '📍',
    category: 'llm',
    defaultParams: { maxLen: 512, embedDim: 768 },
    // Added to existing hidden states, like positionalEncoding: shape-preserving.
    computeOutputShape: (inputShape) => [...inputShape],
  },
  feedForward: {
    type: 'feedForward',
    name: 'Feed Forward',
    icon: '➡️',
    category: 'nlp',
    defaultParams: { embedDim: 512, ffDim: 2048 },
    computeOutputShape: (inputShape, params) => {
      // A feed-forward block maps hidden -> ff -> hidden, so its output width is
      // the hidden dim. Accept the common aliases for that dim (embedDim /
      // hiddenDim / dModel), and default to the INPUT's last dim (shape-
      // preserving) rather than a magic 512. The old `embedDim || 512` default
      // collapsed every HF-loaded transformer's FFN (which writes `hiddenDim`)
      // to 512, firing a false shape-mismatch blocker on the FFN residual add.
      const last = inputShape.length ? inputShape[inputShape.length - 1] : undefined;
      const out = (params.embedDim ?? params.hiddenDim ?? params.dModel ?? last ?? 512) as number;
      return inputShape.length >= 2 ? [...inputShape.slice(0, -1), out] : [out];
    },
  },
  rope: {
    type: 'rope',
    name: 'RoPE',
    icon: '🌀',
    category: 'llm',
    // scalingType extends usable context past the training length:
    //   none        — vanilla RoPE, no extrapolation
    //   linear      — Positional Interpolation (PI): divide positions by factor
    //   dynamic-ntk — NTK-aware dynamic scaling (adjusts base by factor)
    //   yarn        — YaRN (NTK-by-parts), best long-context retention
    // originalMaxPos is the training context; effective context ≈ originalMaxPos × scalingFactor.
    defaultParams: { dim: 128, scalingType: 'none', scalingFactor: 1, originalMaxPos: 2048 },
    computeOutputShape: (inputShape) => inputShape,
  },
  rmsNorm: {
    type: 'rmsNorm',
    name: 'RMSNorm',
    icon: '📐',
    category: 'normalization',
    defaultParams: { normalizedShape: 512 },
    computeOutputShape: (inputShape) => inputShape,
  },

  // ========== Audio ==========
  melSpectrogram: {
    type: 'melSpectrogram',
    name: 'Mel Spectrogram',
    icon: '🎵',
    category: 'audio',
    defaultParams: { nMelBands: 80, hopLength: 512 },
    computeOutputShape: (inputShape, params) => {
      // Input: [batch, time_samples], Output: [batch, nMelBands, time_frames]
      if (inputShape.length >= 2) {
        return [inputShape[0], params.nMelBands || 80, Math.floor(inputShape[1] / (params.hopLength || 512))];
      }
      return [params.nMelBands || 80, 128];
    },
  },
  mfcc: {
    type: 'mfcc',
    name: 'MFCC',
    icon: '🎼',
    category: 'audio',
    defaultParams: { nMFCC: 13 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        return [inputShape[0], params.nMFCC || 13, Math.floor(inputShape[1] / 512)];
      }
      return [params.nMFCC || 13, 128];
    },
  },
  stft: {
    type: 'stft',
    name: 'STFT',
    icon: '📻',
    category: 'audio',
    defaultParams: { nFFT: 2048, hopLength: 512 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        const nFFT = params.nFFT || 2048;
        const timeFrames = Math.floor(inputShape[1] / (params.hopLength || 512));
        return [inputShape[0], Math.floor(nFFT / 2) + 1, timeFrames];
      }
      return [1025, 128];
    },
  },
  audioConv: {
    type: 'audioConv',
    name: 'Audio Conv',
    icon: '🔊',
    category: 'audio',
    defaultParams: { outChannels: 64, kernelSize: 3, stride: 1 },
    computeOutputShape: conv1dOutputShape,
  },
  conformerBlock: {
    type: 'conformerBlock',
    name: 'Conformer Block',
    icon: '🎙️',
    category: 'audio',
    defaultParams: { dModel: 256, numHeads: 4, ffMult: 4, kernelSize: 31 },
    computeOutputShape: (inputShape) => inputShape,
  },

  // ========== Tabular ==========
  featureInteraction: {
    type: 'featureInteraction',
    name: 'Feature Interaction',
    icon: '🔗',
    category: 'tabular',
    defaultParams: { interactionDim: 64 },
    computeOutputShape: (inputShape, params, allInputShapes) => {
      // DLRM's interaction takes the dense vector and N embedding vectors, all
      // D wide, dots every pair, and concatenates the dense vector back on:
      // D + C(N+1, 2) features, rank 1. The old stub returned
      // [inputShape[0], interactionDim], inventing a rank-2 tensor and a width
      // unrelated to the graph, which is why the DLRM template's canonical
      // Top MLP (415 in) read as a mismatch against a fabricated 64.
      const dense = allInputShapes?.[0] ?? inputShape;
      const table = allInputShapes?.[1];
      const width = dense[dense.length - 1];
      if (table && table.length >= 2 && typeof width === 'number' && width > 0) {
        const n = table[0] + 1;                    // embedding rows plus the dense vector
        const pairs = (n * (n - 1)) / 2;
        return [width + pairs];
      }
      return [inputShape[0] || 1, params.interactionDim || 64];
    },
  },
  embeddingBag: {
    type: 'embeddingBag',
    name: 'EmbeddingBag',
    icon: '🎒',
    category: 'tabular',
    defaultParams: { vocabSize: 1000, embedDim: 32 },
    computeOutputShape: (inputShape, params) => {
      // The exporter reads `embeddingDim` and this read `embedDim`, so a
      // template setting one had its width honoured in the generated PyTorch
      // and silently ignored in every shape the app showed. Accept both.
      const dim = params.embedDim ?? params.embeddingDim ?? 32;
      return [inputShape[0] || 1, dim];
    },
  },
  tabnet: {
    type: 'tabnet',
    name: 'TabNet',
    icon: '📋',
    category: 'tabular',
    defaultParams: { featureDim: 64, decisionDim: 64 },
    computeOutputShape: (inputShape, params) => {
      return [inputShape[0] || 1, params.decisionDim || 64];
    },
  },

  // ========== Recommendation: sequential / generative (2018-2025) ==========
  // The nine shipped recommendation templates all predate 2020 and all model a
  // user as ONE vector produced by a permutation-invariant or fixed-window
  // encoder. The four nodes below are the structures the field actually moved
  // to, and each one changes a shape the downstream layers have to agree with,
  // which is the only reason a node earns a place here rather than a doc page.
  targetAttention: {
    type: 'targetAttention',
    name: 'Target Attention (DIN)',
    icon: '🎯',
    category: 'tabular',
    // DIN's local activation unit: the CANDIDATE item is the query and the
    // behaviour sequence is both key and value, so the sequence axis is
    // consumed and the layer hands on one interest vector per candidate.
    // That is what makes it different from selfAttention (shape-preserving)
    // and from crossAttention (keeps the query's own length).
    defaultParams: { embedDim: 64, hiddenDim: 36, activation: 'dice' },
    computeOutputShape: (inputShape, params, allInputShapes) => {
      // Two-input node: [candidate D] and [sequence L, D]. Read the width off
      // the sequence when we can see both, so a mis-set embedDim cannot
      // silently redefine the downstream contract.
      const ranked = (allInputShapes ?? []).filter(s => s.length >= 2);
      // The SEQUENCE is the longer of the two parents; the candidate is [1, D].
      // Picking the first parent instead made the answer depend on wiring order.
      const seq = ranked.sort((a, b) => b[b.length - 2] - a[a.length - 2])[0] ?? inputShape;
      const dim = seq.length >= 1 ? seq[seq.length - 1] : (params.embedDim ?? 64);
      return seq.length >= 2 ? [...seq.slice(0, -2), dim] : [dim];
    },
  },
  behaviorRetrieval: {
    type: 'behaviorRetrieval',
    name: 'Long-Sequence Retrieval (SIM/ETA GSU)',
    icon: '🔎',
    category: 'tabular',
    // The general search unit of SIM / ETA: a lifelong behaviour sequence
    // (10^4 events) is cut to topK before anything quadratic touches it. The
    // whole point is that the ESU downstream sees topK, not L, so the cost
    // arithmetic on this graph is wrong by orders of magnitude if the shape
    // does not say so. Hard mode (category match) has no parameters at all.
    defaultParams: { topK: 50, embedDim: 64, mode: 'soft' },
    computeOutputShape: (inputShape, params) => {
      const k = Math.max(1, Number(params.topK) || 50);
      if (inputShape.length >= 2) {
        const out = [...inputShape];
        out[out.length - 2] = k;
        return out;
      }
      return inputShape;
    },
  },
  multiInterest: {
    type: 'multiInterest',
    name: 'Multi-Interest Extractor (MIND/ComiRec)',
    icon: '🧭',
    category: 'tabular',
    // One user becomes K vectors, not one. Every downstream layer that assumed
    // a single user embedding (a dot product against an item, a Linear on the
    // last dim) is now operating on a rank it did not expect, which is exactly
    // the class of break the shape gate exists to catch.
    defaultParams: { embedDim: 64, numInterests: 4, numIterations: 3 },
    computeOutputShape: (inputShape, params) => {
      const k = Math.max(1, Number(params.numInterests) || 4);
      const dim = inputShape.length >= 1 ? inputShape[inputShape.length - 1] : (params.embedDim ?? 64);
      return inputShape.length >= 2 ? [...inputShape.slice(0, -2), k, dim] : [k, dim];
    },
  },
  // ========== Representation learning / retrieval objectives ==========
  // The two-tower template shipped with an encoder on each side and nothing at
  // all where the objective goes, which is the half of a retrieval model that
  // decides what the embeddings mean. These three are the ends that exist in
  // practice, and each one changes something a downstream layer has to agree
  // with rather than being a loss function in disguise.
  contrastiveHead: {
    type: 'contrastiveHead',
    name: 'Contrastive Head (InfoNCE / CLIP)',
    icon: '🎚️',
    category: 'multimodal',
    // Projects to the shared space, L2-normalises, and owns the temperature.
    // The normalisation is the part that matters downstream: after it, a dot
    // product is a cosine and is bounded, which is what makes the temperature
    // meaningful at all.
    defaultParams: { projDim: 512, temperature: 0.07, learnableTemp: true, normalize: true },
    computeOutputShape: (inputShape, params) => {
      const d = Number(params.projDim) || 512;
      return inputShape.length >= 1 ? [...inputShape.slice(0, -1), d] : [d];
    },
  },
  matryoshkaHead: {
    type: 'matryoshkaHead',
    name: 'Matryoshka Head (MRL)',
    icon: '🪆',
    category: 'multimodal',
    // Adds NO parameters. It is a promise about the embedding above it: every
    // listed prefix length is independently usable, so a caller can truncate
    // instead of running a second model. The promise is only well formed if
    // every nested dim actually fits inside the embedding, which is what the
    // matryoshka-dims-exceed-width rule checks.
    defaultParams: { embedDim: 768, nestedDims: [768, 512, 256, 128, 64] },
    computeOutputShape: (inputShape, params) => {
      const d = Number(params.embedDim) || (inputShape.length >= 1 ? inputShape[inputShape.length - 1] : 768);
      return inputShape.length >= 1 ? [...inputShape.slice(0, -1), d] : [d];
    },
  },
  lateInteraction: {
    type: 'lateInteraction',
    name: 'Late Interaction (ColBERT MaxSim)',
    icon: '🔗',
    category: 'multimodal',
    // Scores a query sequence against a document sequence by max-similarity per
    // query token, summed. BOTH sequence axes are consumed and one number comes
    // out, which is the whole difference from a single-vector retriever: the
    // document keeps its tokens until scoring time.
    defaultParams: { embedDim: 128, similarity: 'cosine', docLen: 180 },
    computeOutputShape: () => [1],
  },
  hstuBlock: {
    type: 'hstuBlock',
    name: 'HSTU Block',
    icon: '📈',
    category: 'tabular',
    // Hierarchical Sequential Transduction Unit (Zhai et al. 2024). Shape
    // preserving like a transformer block, but the pointwise aggregated
    // attention has no softmax and the projections are split u/v/q/k, so the
    // parameter and FLOP arithmetic is NOT a transformer block's and must not
    // be approximated with one.
    defaultParams: { embedDim: 512, numHeads: 4, linearDim: 128, attnDim: 128 },
    computeOutputShape: (inputShape) => inputShape,
  },

  // ========== Reinforcement Learning ==========
  dqnHead: {
    type: 'dqnHead',
    name: 'DQN Head',
    icon: '🎮',
    category: 'rl',
    defaultParams: { numActions: 4 },
    computeOutputShape: (inputShape, params) => {
      return [inputShape[0] || 1, params.numActions || 4];
    },
  },
  actorHead: {
    type: 'actorHead',
    name: 'Actor Head',
    icon: '🎭',
    category: 'rl',
    defaultParams: { numActions: 4 },
    computeOutputShape: (inputShape, params) => {
      return [inputShape[0] || 1, params.numActions || 4];
    },
  },
  criticHead: {
    type: 'criticHead',
    name: 'Critic Head',
    icon: '⭐',
    category: 'rl',
    defaultParams: {},
    computeOutputShape: (inputShape) => {
      return [inputShape[0] || 1, 1];
    },
  },
  policyNetwork: {
    type: 'policyNetwork',
    name: 'Policy Network',
    icon: '📜',
    category: 'rl',
    defaultParams: { numActions: 4 },
    computeOutputShape: (inputShape, params) => {
      return [inputShape[0] || 1, params.numActions || 4];
    },
  },
  valueNetwork: {
    type: 'valueNetwork',
    name: 'Value Network',
    icon: '💰',
    category: 'rl',
    defaultParams: {},
    computeOutputShape: (inputShape) => {
      return [inputShape[0] || 1, 1];
    },
  },

  // ========== Graph ML ==========
  graphConv: {
    type: 'graphConv',
    name: 'GraphConv',
    icon: '🕸️',
    category: 'graph',
    defaultParams: { outFeatures: 64 },
    computeOutputShape: (inputShape, params) => {
      // Input: [num_nodes, in_features], Output: [num_nodes, out_features]
      if (inputShape.length >= 2) {
        return [inputShape[0], params.outFeatures || 64];
      }
      return [inputShape[0] || 1, params.outFeatures || 64];
    },
  },
  graphAttention: {
    type: 'graphAttention',
    name: 'Graph Attention',
    icon: '🕷️',
    category: 'graph',
    defaultParams: { outFeatures: 64, numHeads: 1 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        return [inputShape[0], params.outFeatures || 64];
      }
      return [inputShape[0] || 1, params.outFeatures || 64];
    },
  },
  graphSAGE: {
    type: 'graphSAGE',
    name: 'GraphSAGE',
    icon: '📊',
    category: 'graph',
    defaultParams: { outFeatures: 64 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        return [inputShape[0], params.outFeatures || 64];
      }
      return [inputShape[0] || 1, params.outFeatures || 64];
    },
  },
  gcn: {
    type: 'gcn',
    name: 'GCN',
    icon: '🔗',
    category: 'graph',
    defaultParams: { outFeatures: 64 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        return [inputShape[0], params.outFeatures || 64];
      }
      return [inputShape[0] || 1, params.outFeatures || 64];
    },
  },
  gin: {
    type: 'gin',
    name: 'GIN',
    icon: '🔮',
    category: 'graph',
    defaultParams: { outFeatures: 64, eps: 0 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) return [inputShape[0], params.outFeatures || 64];
      return inputShape;
    },
  },
  gat: {
    type: 'gat',
    name: 'GAT',
    icon: '👁️‍🗨️',
    category: 'graph',
    defaultParams: { outFeatures: 64, numHeads: 8 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        const outDim = params.outFeatures || 64;
        const heads = params.numHeads || 8;
        return [inputShape[0], outDim * heads];
      }
      return [inputShape[0] || 1, (params.outFeatures || 64) * (params.numHeads || 8)];
    },
  },
  edgeConv: {
    type: 'edgeConv',
    name: 'EdgeConv',
    icon: '✂️',
    category: 'graph',
    defaultParams: { outFeatures: 64, k: 20 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) return [inputShape[0], params.outFeatures || 64];
      return [inputShape[0] || 1, params.outFeatures || 64];
    },
  },

  // ========== Multimodal ==========
  patchMerger: {
    type: 'patchMerger',
    name: 'Patch Merger (Qwen-VL / InternVL)',
    icon: '🧱',
    category: 'multimodal',
    // The token-count reducer every any-resolution VLM uses: a k x k spatial
    // group of visual tokens becomes ONE token k^2 times as wide, then a small
    // MLP maps that to the language model's width. Both axes move at once and
    // in opposite directions, which is why this is the most shape-error-prone
    // node in a VLM and why it is not `pixelShuffle` (that one is [C,H,W]
    // upsampling, a different op on a different rank).
    defaultParams: { mergeSize: 2, inDim: 1280, outDim: 3584 },
    computeOutputShape: (inputShape, params) => {
      const k = Math.max(1, Number(params.mergeSize) || 2);
      const out = Number(params.outDim) || 3584;
      if (inputShape.length >= 2) {
        const n = Math.max(1, Math.floor(inputShape[inputShape.length - 2] / (k * k)));
        return [...inputShape.slice(0, -2), n, out];
      }
      return [out];
    },
  },
  crossModalAttention: {
    type: 'crossModalAttention',
    name: 'Cross-Modal Attention',
    icon: '🔀',
    category: 'multimodal',
    defaultParams: { embedDim: 256, numHeads: 8 },
    computeOutputShape: (inputShape) => inputShape,
  },
  fusion: {
    type: 'fusion',
    name: 'Fusion',
    icon: '🔁',
    category: 'multimodal',
    defaultParams: { fusionDim: 256, method: 'concat' },
    computeOutputShape: (inputShape, params) => {
      if (params.method === 'concat') {
        // Concatenate along last dimension
        return [inputShape[0] || 1, params.fusionDim || 256];
      }
      // Add or multiply: same shape
      return inputShape;
    },
  },
  projection: {
    type: 'projection',
    name: 'Projection',
    icon: '➡️',
    category: 'multimodal',
    defaultParams: { outDim: 256 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        return [...inputShape.slice(0, -1), params.outDim || 256];
      }
      return [params.outDim || 256];
    },
  },
  coAttention: {
    type: 'coAttention',
    name: 'Co-Attention',
    icon: '🔁',
    category: 'multimodal',
    defaultParams: { embedDim: 512, numHeads: 8 },
    computeOutputShape: (inputShape) => inputShape,
  },

  // ========== Activation ==========
  relu: {
    type: 'relu',
    name: 'ReLU',
    icon: '⚡',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  relu6: {
    type: 'relu6',
    name: 'ReLU6',
    icon: '⚡',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  softplus: {
    type: 'softplus',
    name: 'Softplus',
    icon: '〜',
    category: 'activation',
    defaultParams: { beta: 1 },
    computeOutputShape: (inputShape) => inputShape,
  },
  leakyRelu: {
    type: 'leakyRelu',
    name: 'LeakyReLU',
    icon: '⚡',
    category: 'activation',
    defaultParams: { negativeSlope: 0.01 },
    computeOutputShape: (inputShape) => inputShape,
  },
  elu: {
    type: 'elu',
    name: 'ELU',
    icon: '⚡',
    category: 'activation',
    defaultParams: { alpha: 1.0 },
    computeOutputShape: (inputShape) => inputShape,
  },
  prelu: {
    type: 'prelu',
    name: 'PReLU',
    icon: '⚡',
    category: 'activation',
    defaultParams: { numParameters: 1 },
    computeOutputShape: (inputShape) => inputShape,
  },
  gelu: {
    type: 'gelu',
    name: 'GELU',
    icon: '✨',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  swish: {
    type: 'swish',
    name: 'Swish',
    icon: '💫',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  sigmoid: {
    type: 'sigmoid',
    name: 'Sigmoid',
    icon: '📈',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  tanh: {
    type: 'tanh',
    name: 'Tanh',
    icon: '🌊',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  softmax: {
    type: 'softmax',
    name: 'Softmax',
    icon: '📊',
    category: 'activation',
    defaultParams: { dim: -1 },
    computeOutputShape: (inputShape) => inputShape,
  },
  gumbelSoftmax: {
    type: 'gumbelSoftmax',
    name: 'Gumbel-Softmax',
    icon: '🎲',
    category: 'activation',
    defaultParams: { tau: 1.0, hard: false, dim: -1 },
    computeOutputShape: (inputShape) => inputShape,
  },

  // ========== Activation extras ==========
  selu: {
    type: 'selu',
    name: 'SELU',
    icon: '⚡',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  mish: {
    type: 'mish',
    name: 'Mish',
    icon: '〜',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  hardSwish: {
    type: 'hardSwish',
    name: 'HardSwish',
    icon: '⌒',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  hardSigmoid: {
    type: 'hardSigmoid',
    name: 'HardSigmoid',
    icon: '📈',
    category: 'activation',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  logSoftmax: {
    type: 'logSoftmax',
    name: 'LogSoftmax',
    icon: '📉',
    category: 'activation',
    defaultParams: { dim: -1 },
    computeOutputShape: (inputShape) => inputShape,
  },
  glu: {
    type: 'glu',
    name: 'GLU',
    icon: '🚪',
    category: 'activation',
    defaultParams: { dim: -1 },
    computeOutputShape: (inputShape, params) => {
      const dim = params.dim ?? -1;
      const idx = dim < 0 ? inputShape.length + dim : dim;
      const out = [...inputShape];
      out[idx] = Math.floor(inputShape[idx] / 2);
      return out;
    },
  },

  // ========== Normalization ==========
  batchNorm: {
    type: 'batchNorm',
    name: 'BatchNorm',
    icon: '📏',
    category: 'normalization',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  layerNorm: {
    type: 'layerNorm',
    name: 'LayerNorm',
    icon: '📐',
    category: 'normalization',
    defaultParams: { normalizedShape: [512] },
    computeOutputShape: (inputShape) => inputShape,
  },
  instanceNorm: {
    type: 'instanceNorm',
    name: 'InstanceNorm',
    icon: '📐',
    category: 'normalization',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  groupNorm: {
    type: 'groupNorm',
    name: 'GroupNorm',
    icon: '📑',
    category: 'normalization',
    defaultParams: { numGroups: 32 },
    computeOutputShape: (inputShape) => inputShape,
  },
  adaIN: {
    type: 'adaIN',
    name: 'AdaIN',
    icon: '🎨',
    category: 'normalization',
    defaultParams: { numFeatures: 512 },
    computeOutputShape: (inputShape) => inputShape,
  },
  spectralNorm: {
    type: 'spectralNorm',
    name: 'SpectralNorm',
    icon: '📡',
    category: 'normalization',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  weightNorm: {
    type: 'weightNorm',
    name: 'WeightNorm',
    icon: '⚖️',
    category: 'normalization',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  localResponseNorm: {
    type: 'localResponseNorm',
    name: 'LocalResponseNorm',
    icon: '📊',
    category: 'normalization',
    defaultParams: { size: 5, alpha: 1e-4, beta: 0.75, k: 2 },
    computeOutputShape: (inputShape) => inputShape,
  },
  pixelNorm: {
    type: 'pixelNorm',
    name: 'PixelNorm',
    icon: '🎨',
    category: 'normalization',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },

  // ========== LLM extras ==========
  swiglu: {
    type: 'swiglu',
    name: 'SwiGLU',
    icon: '⚡',
    category: 'llm',
    defaultParams: { embedDim: 4096, intermediateSize: 11008 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 1) {
        return [...inputShape.slice(0, -1), params.embedDim ?? inputShape[inputShape.length - 1]];
      }
      return inputShape;
    },
  },
  moeLayer: {
    type: 'moeLayer',
    name: 'MoE Layer',
    icon: '🔀',
    category: 'llm',
    defaultParams: { embedDim: 4096, numExperts: 8, topK: 2, expertDim: 14336 },
    // Shape passes through, but a router asked for more experts than exist is
    // a guaranteed config bug worth blocking at design time.
    computeOutputShape: (inputShape, params) => {
      const k = Number(params.topK ?? 2);
      const e = Number(params.numExperts ?? 8);
      if (Number.isFinite(k) && Number.isFinite(e) && k > e) {
        throw new Error(`moeLayer: topK (${k}) exceeds numExperts (${e})`);
      }
      return inputShape;
    },
  },
  alibi: {
    type: 'alibi',
    name: 'ALiBi',
    icon: '📐',
    category: 'llm',
    defaultParams: { numHeads: 8 },
    computeOutputShape: (inputShape) => inputShape,
  },
  lmHead: {
    type: 'lmHead',
    name: 'LM Head',
    icon: '🗣️',
    category: 'llm',
    defaultParams: { vocabSize: 50257 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 2) {
        return [...inputShape.slice(0, -1), params.vocabSize || 50257];
      }
      return [params.vocabSize || 50257];
    },
  },
  timeEmbedding: {
    type: 'timeEmbedding',
    name: 'Time Embedding',
    icon: '⏱️',
    category: 'llm',
    defaultParams: { dim: 256 },
    computeOutputShape: (_inputShape, params) => [params.dim || 256],
  },
  mamba: {
    type: 'mamba',
    name: 'Mamba (SSM)',
    icon: '🐍',
    category: 'llm',
    defaultParams: { dModel: 256, dState: 16, dConv: 4, expand: 2 },
    computeOutputShape: (inputShape) => inputShape,
  },
  relativePositionBias: {
    type: 'relativePositionBias',
    name: 'Relative Position Bias',
    icon: '📍',
    category: 'llm',
    defaultParams: { numHeads: 8, numBuckets: 32, maxDistance: 128 },
    computeOutputShape: (inputShape) => inputShape,
  },

  // ========== CV extras ==========
  fpn: {
    type: 'fpn',
    name: 'FPN',
    icon: '🔺',
    category: 'cv',
    defaultParams: { inChannels: [256, 512, 1024, 2048], outChannels: 256 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        return [params.outChannels || 256, inputShape[1], inputShape[2]];
      }
      return [params.outChannels || 256];
    },
  },
  invResidualBlock: {
    type: 'invResidualBlock',
    name: 'Inv. Residual (MBConv)',
    icon: '📱',
    category: 'cv',
    defaultParams: { inChannels: 32, outChannels: 32, expandRatio: 6, stride: 1 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [, h, w] = inputShape;
        const stride = params.stride || 1;
        return [params.outChannels || inputShape[0], Math.floor(h / stride), Math.floor(w / stride)];
      }
      return inputShape;
    },
  },
  deformableConv2d: {
    type: 'deformableConv2d',
    name: 'DeformableConv2D',
    icon: '🌀',
    category: 'cv',
    defaultParams: { outChannels: 64, kernelSize: 3, stride: 1, padding: 1 },
    computeOutputShape: conv2dOutputShape,
  },
  interpolate: {
    type: 'interpolate',
    name: 'Interpolate',
    icon: '🔺',
    category: 'cv',
    defaultParams: { scaleFactor: 2, mode: 'bilinear' },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [c, h, w] = inputShape;
        if (params.size) {
          const size: number[] = Array.isArray(params.size) ? params.size : [params.size, params.size];
          return [c, size[0], size[1]];
        }
        const scale = params.scaleFactor || 2;
        return [c, Math.floor(h * scale), Math.floor(w * scale)];
      }
      return inputShape;
    },
  },
  channelShuffle: {
    type: 'channelShuffle',
    name: 'Channel Shuffle',
    icon: '🔀',
    category: 'cv',
    defaultParams: { groups: 2 },
    computeOutputShape: (inputShape) => inputShape,
  },
  gridSample: {
    type: 'gridSample',
    name: 'Grid Sample',
    icon: '🗺️',
    category: 'cv',
    defaultParams: { mode: 'bilinear', paddingMode: 'zeros', alignCorners: false },
    computeOutputShape: (inputShape) => inputShape,
  },
  spatialPyramidPool: {
    type: 'spatialPyramidPool',
    name: 'Spatial Pyramid Pool',
    icon: '🔺',
    category: 'cv',
    defaultParams: { levels: [1, 2, 4] },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const c = inputShape[0];
        const levels: number[] = params.levels || [1, 2, 4];
        const total = levels.reduce((acc, l) => acc + l * l, 0);
        return [c * total];
      }
      return inputShape;
    },
  },
  dilatedConv2d: {
    type: 'dilatedConv2d',
    name: 'DilatedConv2D',
    icon: '🔷',
    category: 'cv',
    defaultParams: { outChannels: 32, kernelSize: 3, stride: 1, padding: 2, dilation: 2 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [, h, w] = inputShape;
        const { outChannels } = params;
        return [outChannels, convOutLen(h, params, 0), convOutLen(w, params, 1)];
      }
      return inputShape;
    },
  },
  globalMaxPool2d: {
    type: 'globalMaxPool2d',
    name: 'GlobalMaxPool2D',
    icon: '🌐',
    category: 'cv',
    defaultParams: {},
    computeOutputShape: (inputShape) => {
      if (inputShape.length >= 3) {
        return [inputShape[0]];
      }
      return inputShape;
    },
  },
  roiAlign: {
    type: 'roiAlign',
    name: 'RoIAlign',
    icon: '🎯',
    category: 'cv',
    defaultParams: { outputSize: [7, 7], spatialScale: 0.25 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [c] = inputShape;
        const size: number[] = Array.isArray(params.outputSize) ? params.outputSize : [params.outputSize, params.outputSize];
        return [c, size[0] ?? 7, size[1] ?? 7];
      }
      return inputShape;
    },
  },
  maxpool3d: {
    type: 'maxpool3d',
    name: 'MaxPool3D',
    icon: '⬇️',
    category: 'cv',
    defaultParams: { kernelSize: 2, stride: 2 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 4) {
        const [c, d, h, w] = inputShape;
        const { kernelSize, stride = kernelSize } = params;
        return [c, Math.floor((d - kernelSize) / stride + 1), Math.floor((h - kernelSize) / stride + 1), Math.floor((w - kernelSize) / stride + 1)];
      }
      return inputShape;
    },
  },
  avgpool3d: {
    type: 'avgpool3d',
    name: 'AvgPool3D',
    icon: '📊',
    category: 'cv',
    defaultParams: { kernelSize: 2, stride: 2 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 4) {
        const [c, d, h, w] = inputShape;
        const { kernelSize, stride = kernelSize } = params;
        return [c, Math.floor((d - kernelSize) / stride + 1), Math.floor((h - kernelSize) / stride + 1), Math.floor((w - kernelSize) / stride + 1)];
      }
      return inputShape;
    },
  },
  windowAttention: {
    type: 'windowAttention',
    name: 'Window Attention',
    icon: '🪟',
    category: 'cv',
    defaultParams: { embedDim: 96, numHeads: 3, windowSize: 7 },
    computeOutputShape: (inputShape) => inputShape,
  },
  seBlock: {
    type: 'seBlock',
    name: 'SE Block',
    icon: '🎯',
    category: 'cv',
    defaultParams: { channels: 64, reductionRatio: 16 },
    computeOutputShape: (inputShape) => inputShape,
  },
  patchEmbed: {
    type: 'patchEmbed',
    name: 'Patch Embed',
    icon: '🔲',
    category: 'cv',
    defaultParams: { imgSize: 224, patchSize: 16, embedDim: 768 },
    // Patch count comes from the ACTUAL upstream feature map when there is one,
    // and only falls back to the declared imgSize when this is the first layer
    // (rank < 3 input, or no parent). Reading imgSize unconditionally produced
    // NaN for every patchEmbed that omits it (the seeded HYB family and the
    // patch-tst template both do), and NaN silently poisoned every downstream
    // shape. Non-square inputs are handled per-axis rather than squared.
    // `clsToken: true` prepends ViT's learned class token, one more sequence
    // position (197 for ViT-B/16 rather than 196). `registerTokens: R` adds R
    // learned register tokens after it (DINOv2 with registers).
    computeOutputShape: (inputShape, params) => {
      const patch = params.patchSize || 16;
      const embedDim = params.embedDim ?? 768;
      const cls = (params.clsToken ? 1 : 0) + Math.max(0, Math.floor(Number(params.registerTokens) || 0));
      if (inputShape.length >= 3) {
        const [, h, w] = inputShape;
        return [Math.floor(h / patch) * Math.floor(w / patch) + cls, embedDim];
      }
      const side = Math.floor((params.imgSize ?? 224) / patch);
      return [side * side + cls, embedDim];
    },
  },

  // ========== Utility ==========
  reshape: {
    type: 'reshape',
    name: 'Reshape',
    icon: '🔄',
    category: 'utility',
    defaultParams: { shape: [512] },
    computeOutputShape: (_inputShape, params) => {
      return Array.isArray(params.shape) ? params.shape : [params.shape || 512];
    },
  },
  dropout: {
    type: 'dropout',
    name: 'Dropout',
    icon: '🎲',
    category: 'utility',
    defaultParams: { p: 0.5 },
    computeOutputShape: (inputShape) => inputShape,
  },
  residual: {
    type: 'residual',
    name: 'Residual',
    icon: '➕',
    category: 'utility',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  skipConnection: {
    type: 'skipConnection',
    name: 'Skip Connection',
    icon: '⏭️',
    category: 'utility',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  concatenate: {
    type: 'concatenate',
    name: 'Concatenate',
    icon: '🔗',
    category: 'utility',
    defaultParams: { dim: -1 },
    computeOutputShape: (inputShape, params, allInputShapes) => {
      const shapes = allInputShapes && allInputShapes.length > 1 ? allInputShapes : [inputShape, inputShape];
      const rank = shapes[0].length;
      const dim = params.dim === -1 ? rank - 1 : (params.dim ?? rank - 1);
      // Sum the concat dimension across all inputs; keep all other dims from first input
      const concatDimTotal = shapes.reduce((sum, s) => sum + (s[dim] ?? 0), 0);
      const out = [...shapes[0]];
      out[dim] = concatDimTotal;
      return out;
    },
  },
  add: {
    type: 'add',
    name: 'Add',
    icon: '➕',
    category: 'utility',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  multiply: {
    type: 'multiply',
    name: 'Multiply',
    icon: '✖️',
    category: 'utility',
    defaultParams: {},
    computeOutputShape: (inputShape) => inputShape,
  },
  dropPath: {
    type: 'dropPath',
    name: 'DropPath',
    icon: '🪂',
    category: 'utility',
    defaultParams: { dropRate: 0.1 },
    computeOutputShape: (inputShape) => inputShape,
  },
  layerScale: {
    type: 'layerScale',
    name: 'LayerScale',
    icon: '⚖️',
    category: 'utility',
    defaultParams: { dim: 512, initValues: 1e-5 },
    computeOutputShape: (inputShape) => inputShape,
  },
  split: {
    type: 'split',
    name: 'Split',
    icon: '✂️',
    category: 'utility',
    defaultParams: { sections: 2, dim: -1 },
    computeOutputShape: (inputShape, params) => {
      const dim = params.dim ?? -1;
      const sections = params.sections ?? 2;
      const idx = dim < 0 ? inputShape.length + dim : dim;
      if (idx >= 0 && idx < inputShape.length) {
        const out = [...inputShape];
        out[idx] = Math.floor(inputShape[idx] / sections);
        return out;
      }
      return inputShape;
    },
  },
  permute: {
    type: 'permute',
    name: 'Permute',
    icon: '↔️',
    category: 'utility',
    defaultParams: { dims: [0, 2, 1] },
    computeOutputShape: (inputShape, params) => {
      // Templates write `dims` two ways: batchless ([1, 0] on a [L, D] graph
      // tensor) and already-batched ([0, 2, 1], the runtime axes). The second
      // form used to fall through as a silent no-op here while the exporter
      // emitted a real permute, so the app showed one shape and the file did
      // something else. Normalise a leading-0 runtime form to batchless.
      const dims: number[] = params.dims ?? [0, 2, 1];
      if (dims.length === inputShape.length) return dims.map(d => inputShape[d]);
      if (dims.length === inputShape.length + 1 && dims[0] === 0) {
        return dims.slice(1).map(d => inputShape[d - 1]);
      }
      return inputShape;
    },
  },
  customModule: {
    type: 'customModule',
    name: 'Custom Module',
    icon: '🧩',
    category: 'utility',
    defaultParams: { _customLayerId: '' },
    computeOutputShape: (inputShape) => inputShape,
  },
  stickyNote: {
    type: 'stickyNote',
    name: 'Sticky Note',
    icon: '📝',
    category: 'utility',
    defaultParams: { _noteText: '', _noteColor: '#fef08a' },
    computeOutputShape: (inputShape) => inputShape,
  },
  squeeze: {
    type: 'squeeze',
    name: 'Squeeze',
    icon: '↕️',
    category: 'utility',
    defaultParams: { dim: null },
    computeOutputShape: (inputShape, params) => {
      if (params.dim !== null && params.dim !== undefined) {
        const idx = params.dim < 0 ? inputShape.length + params.dim : params.dim;
        if (inputShape[idx] === 1) {
          return [...inputShape.slice(0, idx), ...inputShape.slice(idx + 1)];
        }
        return inputShape;
      }
      return inputShape.filter((d: number) => d !== 1);
    },
  },
  unsqueeze: {
    type: 'unsqueeze',
    name: 'Unsqueeze',
    icon: '↔️',
    category: 'utility',
    defaultParams: { dim: 0 },
    computeOutputShape: (inputShape, params) => {
      const idx = (params.dim ?? 0) < 0 ? inputShape.length + 1 + params.dim : (params.dim ?? 0);
      const out = [...inputShape];
      out.splice(idx, 0, 1);
      return out;
    },
  },
  pad: {
    type: 'pad',
    name: 'Pad',
    icon: '🔲',
    category: 'utility',
    defaultParams: { padding: [0, 0, 0, 0] },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 3) {
        const [c, h, w] = inputShape;
        const p: number[] = params.padding || [0, 0, 0, 0];
        return [c, h + (p[2] ?? 0) + (p[3] ?? 0), w + (p[0] ?? 0) + (p[1] ?? 0)];
      }
      return inputShape;
    },
  },
  mean: {
    type: 'mean',
    name: 'Mean',
    icon: '➗',
    category: 'utility',
    defaultParams: { dim: -1, keepdim: false },
    computeOutputShape: (inputShape, params) => {
      const dim = params.dim ?? -1;
      const idx = dim < 0 ? inputShape.length + dim : dim;
      if (params.keepdim) {
        const out = [...inputShape];
        out[idx] = 1;
        return out;
      }
      return [...inputShape.slice(0, idx), ...inputShape.slice(idx + 1)];
    },
  },
  matmul: {
    type: 'matmul',
    name: 'MatMul',
    icon: '✖️',
    category: 'utility',
    defaultParams: {},
    computeOutputShape: (inputShape, _params, allInputShapes) => {
      const shapes = allInputShapes && allInputShapes.length >= 2 ? allInputShapes : [inputShape, inputShape];
      const a = shapes[0];
      const b = shapes[1];
      if (a.length >= 2 && b.length >= 2) {
        return [...a.slice(0, -1), b[b.length - 1]];
      }
      return inputShape;
    },
  },
  clamp: {
    type: 'clamp',
    name: 'Clamp',
    icon: '📌',
    category: 'utility',
    defaultParams: { min: 0, max: 1 },
    computeOutputShape: (inputShape) => inputShape,
  },
  norm: {
    type: 'norm',
    name: 'L2 Norm',
    icon: '📏',
    category: 'utility',
    defaultParams: { dim: -1, p: 2 },
    computeOutputShape: (inputShape) => inputShape,
  },
  vaeBottleneck: {
    type: 'vaeBottleneck',
    name: 'VAE Bottleneck',
    icon: '🧬',
    category: 'utility',
    defaultParams: { latentDim: 128 },
    computeOutputShape: (_inputShape, params) => [params.latentDim || 128],
  },
  miniBatchStdDev: {
    type: 'miniBatchStdDev',
    name: 'MiniBatch StdDev',
    icon: '📊',
    category: 'utility',
    defaultParams: { groupSize: 4 },
    computeOutputShape: (inputShape) => {
      if (inputShape.length >= 3) {
        return [inputShape[0] + 1, inputShape[1], inputShape[2]];
      }
      return inputShape;
    },
  },
  topK: {
    type: 'topK',
    name: 'TopK',
    icon: '🔝',
    category: 'utility',
    defaultParams: { k: 2, dim: -1, sorted: true },
    computeOutputShape: (inputShape, params) => {
      const dim = params.dim ?? -1;
      const idx = dim < 0 ? inputShape.length + dim : dim;
      const out = [...inputShape];
      out[idx] = params.k ?? 2;
      return out;
    },
  },
  gather: {
    type: 'gather',
    name: 'Gather',
    icon: '🪝',
    category: 'utility',
    // indexSize 0 = "same as input" (index tensor length unknown at design
    // time); a positive value resizes the gathered dim to the index length.
    defaultParams: { dim: 0, indexSize: 0 },
    computeOutputShape: (inputShape, params) => {
      const dim = Number(params.dim ?? 0);
      const idx = dim < 0 ? inputShape.length + dim : dim;
      if (idx < 0 || idx >= inputShape.length) {
        throw new Error(`gather: dim ${params.dim} out of range for rank ${inputShape.length}`);
      }
      const out = [...inputShape];
      const n = Number(params.indexSize);
      if (Number.isFinite(n) && n > 0) out[idx] = n;
      return out;
    },
  },
  scatter: {
    type: 'scatter',
    name: 'Scatter',
    icon: '💧',
    category: 'utility',
    defaultParams: { dim: 0 },
    // Output shape IS the self tensor's shape (passthrough is correct); the
    // only design-time checkable bug is an out-of-range dim.
    computeOutputShape: (inputShape, params) => {
      const dim = Number(params.dim ?? 0);
      const idx = dim < 0 ? inputShape.length + dim : dim;
      if (idx < 0 || idx >= inputShape.length) {
        throw new Error(`scatter: dim ${params.dim} out of range for rank ${inputShape.length}`);
      }
      return inputShape;
    },
  },
  stack: {
    type: 'stack',
    name: 'Stack',
    icon: '📚',
    category: 'utility',
    defaultParams: { dim: 0 },
    computeOutputShape: (inputShape, params) => {
      const dim = params.dim ?? 0;
      const idx = dim < 0 ? inputShape.length + dim + 1 : dim;
      const out = [...inputShape];
      out.splice(idx, 0, 1);
      return out;
    },
  },
  einsum: {
    type: 'einsum',
    name: 'Einsum',
    icon: '∑',
    category: 'utility',
    defaultParams: { equation: 'ij,jk->ik' },
    // Real equation-driven shape: the first operand's subscripts bind to the
    // incoming shape (rank must agree — that mismatch is THE einsum bug worth
    // catching before runtime). Output dims resolve from those bindings;
    // letters bound only by other operands are unknowable from one input, so
    // the shape stays passthrough in that case rather than guessing.
    computeOutputShape: (inputShape, params) => {
      const eq = String(params.equation ?? '').replace(/\s+/g, '');
      const m = eq.match(/^([a-zA-Z]+(?:,[a-zA-Z]+)*)->([a-zA-Z]*)$/);
      if (!m) return inputShape; // ellipsis / malformed: no claim
      const first = m[1].split(',')[0];
      const rhs = m[2];
      if (first.length !== inputShape.length) {
        throw new Error(`einsum: first operand '${first}' expects rank ${first.length}, input has rank ${inputShape.length} (equation "${eq}")`);
      }
      const bound = new Map<string, number>();
      [...first].forEach((ch, i) => bound.set(ch, inputShape[i]));
      if (![...rhs].every(ch => bound.has(ch))) return inputShape;
      return [...rhs].map(ch => bound.get(ch)!);
    },
  },

  // ========== Frontier architectures (2024-2025) ==========
  mla: {
    type: 'mla',
    name: 'Multi-Head Latent Attention',
    icon: '🧬',
    category: 'llm',
    defaultParams: { embedDim: 512, numHeads: 8, kvLatentDim: 128, ropeHeadDim: 64 },
    computeOutputShape: (inputShape) => inputShape,
  },
  mamba2: {
    type: 'mamba2',
    name: 'Mamba-2 (SSD)',
    icon: '🐍',
    category: 'llm',
    defaultParams: { dModel: 512, dState: 128, expand: 2, headDim: 64, chunkSize: 256 },
    computeOutputShape: (inputShape) => inputShape,
  },
  qkNorm: {
    type: 'qkNorm',
    name: 'QK-Norm',
    icon: '📐',
    category: 'normalization',
    defaultParams: { dim: 64, eps: 1e-6 },
    computeOutputShape: (inputShape) => inputShape,
  },
  multiTokenPrediction: {
    type: 'multiTokenPrediction',
    name: 'Multi-Token Prediction Head',
    icon: '🎰',
    category: 'llm',
    defaultParams: { vocabSize: 32000, numFutureTokens: 2, dModel: 512 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 1) {
        return [...inputShape.slice(0, -1), params.vocabSize || 32000];
      }
      return [params.vocabSize || 32000];
    },
  },
  xlstm: {
    type: 'xlstm',
    name: 'xLSTM',
    icon: '🔁',
    category: 'llm',
    defaultParams: { dModel: 512, numHeads: 4, variant: 'mLSTM' },
    computeOutputShape: (inputShape) => inputShape,
  },
  differentialAttention: {
    type: 'differentialAttention',
    name: 'Differential Attention',
    icon: '➖',
    category: 'llm',
    defaultParams: { embedDim: 512, numHeads: 8, lambdaInit: 0.8 },
    computeOutputShape: (inputShape) => inputShape,
  },
  rgLru: {
    type: 'rgLru',
    name: 'RG-LRU (Griffin)',
    icon: '🦅',
    category: 'llm',
    defaultParams: { dModel: 512, expand: 1 },
    computeOutputShape: (inputShape) => inputShape,
  },
  retention: {
    type: 'retention',
    name: 'Retention (RetNet)',
    icon: '🧲',
    category: 'llm',
    defaultParams: { dModel: 512, numHeads: 8 },
    computeOutputShape: (inputShape) => inputShape,
  },
  hyena: {
    type: 'hyena',
    name: 'Hyena',
    icon: '🌀',
    category: 'llm',
    defaultParams: { dModel: 512, order: 2, filterOrder: 64 },
    computeOutputShape: (inputShape) => inputShape,
  },
  rwkv: {
    type: 'rwkv',
    name: 'RWKV (Time-Mix)',
    icon: '⏳',
    category: 'llm',
    defaultParams: { dModel: 512 },
    computeOutputShape: (inputShape) => inputShape,
  },
  kan: {
    type: 'kan',
    name: 'KAN Layer',
    icon: '🪢',
    category: 'basic',
    defaultParams: { inFeatures: 128, outFeatures: 128, gridSize: 5, splineOrder: 3 },
    computeOutputShape: (inputShape, params) => {
      return [...inputShape.slice(0, -1), params.outFeatures || 128];
    },
  },
  mixtureOfDepths: {
    type: 'mixtureOfDepths',
    name: 'Mixture-of-Depths',
    icon: '🪜',
    category: 'llm',
    defaultParams: { dModel: 512, capacityFactor: 0.5 },
    computeOutputShape: (inputShape) => inputShape,
  },
  tttLayer: {
    type: 'tttLayer',
    name: 'Test-Time Training Layer',
    icon: '🧪',
    category: 'llm',
    defaultParams: { dModel: 512, innerSteps: 1 },
    computeOutputShape: (inputShape) => inputShape,
  },
  geglu: {
    type: 'geglu',
    name: 'GeGLU',
    icon: '⚡',
    category: 'activation',
    defaultParams: { dim: 512, hiddenDim: 2048 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length >= 1) {
        return [...inputShape.slice(0, -1), params.dim ?? inputShape[inputShape.length - 1]];
      }
      return inputShape;
    },
  },
  grn: {
    type: 'grn',
    name: 'Global Response Norm',
    icon: '🌐',
    category: 'normalization',
    defaultParams: { channels: 256, eps: 1e-6 },
    computeOutputShape: (inputShape) => inputShape,
  },
  titansMemory: {
    type: 'titansMemory',
    name: 'Titans Neural Memory',
    icon: '🗿',
    category: 'llm',
    defaultParams: { dModel: 512, memoryDepth: 2 },
    computeOutputShape: (inputShape) => inputShape,
  },
  deltaNet: {
    type: 'deltaNet',
    name: 'DeltaNet',
    icon: '🔺',
    category: 'llm',
    defaultParams: { dModel: 512, numHeads: 8 },
    computeOutputShape: (inputShape) => inputShape,
  },
  gatedDeltaNet: {
    type: 'gatedDeltaNet',
    name: 'Gated DeltaNet',
    icon: '🔻',
    category: 'llm',
    defaultParams: { dModel: 512, numHeads: 8, headDim: 64 },
    computeOutputShape: (inputShape) => inputShape,
  },
  sharedExpertMoE: {
    type: 'sharedExpertMoE',
    name: 'Shared-Expert MoE',
    icon: '🧩',
    category: 'llm',
    defaultParams: { embedDim: 4096, numExperts: 64, numSharedExperts: 2, topK: 6, expertDim: 1408 },
    computeOutputShape: (inputShape) => inputShape,
  },
  ditBlock: {
    type: 'ditBlock',
    name: 'DiT Block (AdaLN-Zero)',
    icon: '🎨',
    category: 'cv',
    defaultParams: { hiddenDim: 1152, numHeads: 16, condDim: 1152 },
    computeOutputShape: (inputShape) => inputShape,
  },
  vectorQuantizer: {
    type: 'vectorQuantizer',
    name: 'Vector Quantizer (VQ)',
    icon: '💎',
    category: 'utility',
    defaultParams: { codebookSize: 8192, embedDim: 256 },
    computeOutputShape: (inputShape) => inputShape,
  },
  perceiverLatent: {
    type: 'perceiverLatent',
    name: 'Perceiver Latent / Q-Former',
    icon: '🔮',
    category: 'multimodal',
    defaultParams: { numLatents: 64, latentDim: 768, numHeads: 8 },
    computeOutputShape: (inputShape, params) => {
      const numLatents = params.numLatents ?? 64;
      const latentDim = params.latentDim ?? 768;
      if (inputShape.length >= 2) return [...inputShape.slice(0, -2), numLatents, latentDim];
      return [numLatents, latentDim];
    },
  },
  convNeXtBlock: {
    type: 'convNeXtBlock',
    name: 'ConvNeXt Block',
    icon: '🧱',
    category: 'cv',
    defaultParams: { dim: 96, kernelSize: 7, expandRatio: 4 },
    computeOutputShape: (inputShape) => inputShape,
  },
  gatedLinearAttention: {
    type: 'gatedLinearAttention',
    name: 'Gated Linear Attention (GLA)',
    icon: '🌬️',
    category: 'llm',
    defaultParams: { dModel: 512, numHeads: 8, expandK: 0.5, expandV: 1 },
    computeOutputShape: (inputShape) => inputShape,
  },
  s4Layer: {
    type: 's4Layer',
    name: 'S4 / S5 (Structured SSM)',
    icon: '〰️',
    category: 'llm',
    defaultParams: { dModel: 512, dState: 64 },
    computeOutputShape: (inputShape) => inputShape,
  },
  dyt: {
    type: 'dyt',
    name: 'Dynamic Tanh (DyT)',
    icon: '📉',
    category: 'normalization',
    defaultParams: { dim: 512, alphaInit: 0.5 },
    computeOutputShape: (inputShape) => inputShape,
  },
  nativeSparseAttention: {
    type: 'nativeSparseAttention',
    name: 'Native Sparse Attention',
    icon: '🕸️',
    category: 'llm',
    defaultParams: { embedDim: 512, numHeads: 8, blockSize: 64, topBlocks: 16 },
    computeOutputShape: (inputShape) => inputShape,
  },
  film: {
    type: 'film',
    name: 'FiLM',
    icon: '🎚️',
    category: 'utility',
    defaultParams: { numFeatures: 256 },
    computeOutputShape: (inputShape) => inputShape,
  },
  residualVQ: {
    type: 'residualVQ',
    name: 'Residual VQ (RVQ)',
    icon: '💠',
    category: 'audio',
    defaultParams: { numQuantizers: 8, codebookSize: 1024, embedDim: 256 },
    computeOutputShape: (inputShape) => inputShape,
  },
  crossNetworkDCN: {
    type: 'crossNetworkDCN',
    name: 'DCN Cross Network',
    icon: '🔗',
    category: 'tabular',
    defaultParams: { numLayers: 3, inputDim: 256 },
    computeOutputShape: (inputShape) => inputShape,
  },
  ftTransformerBlock: {
    type: 'ftTransformerBlock',
    name: 'FT-Transformer',
    icon: '📋',
    category: 'tabular',
    defaultParams: { dModel: 192, numHeads: 8, ffMult: 4 },
    computeOutputShape: (inputShape) => inputShape,
  },
  deformableAttention: {
    type: 'deformableAttention',
    name: 'Deformable Attention',
    icon: '🧭',
    category: 'cv',
    defaultParams: { embedDim: 256, numHeads: 8, numPoints: 4, numLevels: 4 },
    computeOutputShape: (inputShape) => inputShape,
  },
  attentionPool: {
    type: 'attentionPool',
    name: 'Attention Pooling (PMA)',
    icon: '🎯',
    category: 'basic',
    defaultParams: { dim: 512, numHeads: 8, numSeeds: 1 },
    computeOutputShape: (inputShape, params) => {
      const numSeeds = params.numSeeds ?? 1;
      if (inputShape.length >= 2) {
        const lastDim = inputShape[inputShape.length - 1];
        if (numSeeds === 1) return [...inputShape.slice(0, -2), lastDim];
        return [...inputShape.slice(0, -2), numSeeds, lastDim];
      }
      return inputShape;
    },
  },

  // ========== Time-series / 3D / Video (2024-2025) ==========
  revIN: {
    type: 'revIN',
    name: 'Reversible Instance Norm',
    icon: '🔁',
    category: 'normalization',
    defaultParams: { numFeatures: 7, eps: 1e-5, affine: true },
    computeOutputShape: (inputShape) => inputShape,
  },
  seriesDecomp: {
    type: 'seriesDecomp',
    name: 'Series Decomposition',
    icon: '〽️',
    category: 'nlp',
    defaultParams: { kernelSize: 25 },
    // Autoformer decomposition emits seasonal + trend, BOTH input-shaped, so
    // passthrough is the true per-branch shape. The moving average needs an
    // odd kernel for symmetric padding to preserve length.
    computeOutputShape: (inputShape, params) => {
      const k = Number(params.kernelSize ?? 25);
      if (!Number.isFinite(k) || k < 1) {
        throw new Error(`seriesDecomp: kernelSize must be a positive integer, got ${params.kernelSize}`);
      }
      if (k % 2 === 0) {
        throw new Error(`seriesDecomp: kernelSize ${k} is even; the moving-average padding needs an odd kernel to keep sequence length`);
      }
      return inputShape;
    },
  },
  setAbstraction: {
    type: 'setAbstraction',
    name: 'PointNet++ Set Abstraction',
    icon: '🟢',
    category: 'cv',
    defaultParams: { numPoints: 512, radius: 0.2, numSamples: 32, mlp: [64, 64, 128] },
    computeOutputShape: (inputShape, params) => {
      const numPoints = params.numPoints ?? 512;
      const mlp = Array.isArray(params.mlp) ? params.mlp : [64, 64, 128];
      const lastDim = mlp.length > 0 ? mlp[mlp.length - 1] : 128;
      if (inputShape.length < 2) return [numPoints, 128];
      return [numPoints, lastDim];
    },
  },
  sparseConv3d: {
    type: 'sparseConv3d',
    name: 'Submanifold Sparse Conv3D',
    icon: '🔷',
    category: 'cv',
    defaultParams: { inChannels: 32, outChannels: 64, kernelSize: 3 },
    computeOutputShape: (inputShape, params) => {
      const outChannels = params.outChannels ?? 64;
      if (inputShape.length >= 4) {
        const [, d, h, w] = inputShape;
        return [outChannels, d, h, w];
      }
      return inputShape;
    },
  },
  nerfPositionalEncoding: {
    type: 'nerfPositionalEncoding',
    name: 'Fourier Feature Encoding',
    icon: '🌈',
    category: 'utility',
    defaultParams: { numFrequencies: 10, includeInput: true },
    computeOutputShape: (inputShape, params) => {
      const numFrequencies = params.numFrequencies ?? 10;
      const includeInput = params.includeInput ?? true;
      if (inputShape.length === 0) return inputShape;
      const out = [...inputShape];
      const last = out[out.length - 1];
      out[out.length - 1] = last * (2 * numFrequencies + (includeInput ? 1 : 0));
      return out;
    },
  },
  dividedSpaceTimeAttention: {
    type: 'dividedSpaceTimeAttention',
    name: 'Divided Space-Time Attention',
    icon: '🎞️',
    category: 'cv',
    defaultParams: { embedDim: 768, numHeads: 12 },
    computeOutputShape: (inputShape) => inputShape,
  },
  tubeletEmbed: {
    type: 'tubeletEmbed',
    name: 'Tubelet Embedding (3D Patch)',
    icon: '📹',
    category: 'cv',
    defaultParams: { tubeletSize: [2, 16, 16], embedDim: 768 },
    computeOutputShape: (inputShape, params) => {
      const embedDim = params.embedDim ?? 768;
      const tubelet = Array.isArray(params.tubeletSize) ? params.tubeletSize : [2, 16, 16];
      // Expect [C, T, H, W] (channels first, with temporal dim)
      if (inputShape.length >= 4) {
        const [, t, h, w] = inputShape;
        const [tt, th, tw] = tubelet;
        const numTubelets =
          Math.max(1, Math.floor(t / (tt || 1))) *
          Math.max(1, Math.floor(h / (th || 1))) *
          Math.max(1, Math.floor(w / (tw || 1)));
        return [numTubelets, embedDim];
      }
      return [196, embedDim];
    },
  },

  // ========== Video latents / world models (2023-2025) ==========
  causalConv3d: {
    type: 'causalConv3d',
    name: 'Causal Conv3D',
    icon: '🎞️',
    category: 'cv',
    // The building block of every modern video VAE: padding is applied to the
    // LEFT of the time axis only, so frame t never sees frame t+1 and the
    // encoder can be run on a growing clip. With temporalStride 1 the frame
    // count is preserved, which is the property the rest of the pipeline
    // depends on and which an ordinary conv3d silently breaks.
    defaultParams: { outChannels: 128, kernelSize: 3, stride: 1, temporalStride: 1, padding: 1 },
    computeOutputShape: (inputShape, params) => {
      if (inputShape.length < 4) return inputShape;
      const [, t, h, w] = inputShape;
      const outC = Number(params.outChannels) || 128;
      const k = Number(params.kernelSize) || 3;
      const sT = Math.max(1, Number(params.temporalStride) || 1);
      const s = Math.max(1, Number(params.stride) || 1);
      const p = Number(params.padding ?? Math.floor(k / 2));
      // Causal padding on time is k-1 on the left and 0 on the right, so the
      // length formula loses nothing when temporalStride is 1.
      const outT = Math.max(1, Math.floor((t - 1) / sT) + 1);
      const spat = (len: number) => Math.max(1, Math.floor((len + 2 * p - k) / s + 1));
      return [outC, outT, spat(h), spat(w)];
    },
  },
  rssm: {
    type: 'rssm',
    name: 'RSSM (Dreamer)',
    icon: '🌍',
    category: 'rl',
    // The recurrent state-space model: a DETERMINISTIC recurrent path and a
    // STOCHASTIC categorical latent, concatenated. Everything downstream (the
    // reward head, the decoder, the actor) reads that concatenation, so the
    // width is deterDim + stochDim * stochClasses and not deterDim, which is
    // the mistake a plain GRU node would encode.
    defaultParams: { deterDim: 512, stochDim: 32, stochClasses: 32, hiddenDim: 512 },
    computeOutputShape: (_inputShape, params) => {
      const det = Number(params.deterDim) || 512;
      const st = Number(params.stochDim) || 32;
      const cls = Math.max(1, Number(params.stochClasses) || 1);
      return [det + st * cls];
    },
  },
  latentActionModel: {
    type: 'latentActionModel',
    name: 'Latent Action Model (Genie)',
    icon: '🕹️',
    category: 'rl',
    // Genie's LAM infers a discrete action from a PAIR of consecutive frames,
    // so a T-frame clip yields T-1 actions. Getting that off-by-one wrong is
    // the single most common way this component is mis-wired.
    defaultParams: { latentDim: 32, codebookSize: 8, hiddenDim: 512 },
    computeOutputShape: (inputShape, params) => {
      const dim = Number(params.latentDim) || 32;
      if (inputShape.length >= 2) {
        const t = inputShape[inputShape.length - 2];
        return [...inputShape.slice(0, -2), Math.max(1, t - 1), dim];
      }
      return [dim];
    },
  },
  jepaPredictor: {
    type: 'jepaPredictor',
    name: 'JEPA Predictor',
    icon: '🧩',
    category: 'rl',
    // Predicts TARGET representations from CONTEXT representations, in
    // representation space rather than pixel space. Shape preserving in the
    // embedding width; the number of tokens is set by the mask, not by this
    // layer, so the token axis is passed through unchanged.
    defaultParams: { embedDim: 768, predictorDim: 384, depth: 6, numHeads: 12 },
    computeOutputShape: (inputShape) => inputShape,
  },
  emaTarget: {
    type: 'emaTarget',
    name: 'EMA Target / Stop-Gradient',
    icon: '🧊',
    category: 'utility',
    // Not a computation: a declaration that this branch is an
    // exponential-moving-average copy of its upstream and carries no gradient.
    // It exists so the graph can SAY the thing that keeps BYOL / SimSiam /
    // I-JEPA from collapsing, which makes the absence of it checkable.
    defaultParams: { momentum: 0.996, stopGradient: true },
    computeOutputShape: (inputShape) => inputShape,
  },
};

export function createComponent(
  type: ComponentType,
  position: { x: number; y: number },
  id?: string
): MLComponent {
  const def = componentRegistry[type];
  return {
    id: id || `comp-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
    type,
    name: def.name,
    position,
    params: { ...def.defaultParams },
    inputs: [],
    outputs: [],
  };
}

