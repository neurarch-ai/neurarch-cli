/**
 * weightInitAdvisor.ts
 * Maps layer types to recommended weight initialization strategies.
 */

import { ComponentType } from '../types';

export interface InitAdvice {
  method: string;       // short name, e.g. "Kaiming He"
  formula: string;      // key formula/value
  reason: string;       // one-line rationale
  pyTorch: string;      // PyTorch call
}

const ADVICE: Partial<Record<ComponentType, InitAdvice>> = {
  // ── Linear / Dense ────────────────────────────────────────────────────────
  linear: {
    method: 'Kaiming Uniform',
    formula: 'U(−√(6/fan_in), √(6/fan_in))',
    reason: 'Default for layers followed by ReLU; preserves activation variance.',
    pyTorch: 'nn.init.kaiming_uniform_(w, mode="fan_in", nonlinearity="relu")',
  },

  // ── Convolutions ─────────────────────────────────────────────────────────
  conv2d: {
    method: 'Kaiming Normal',
    formula: 'N(0, √(2 / fan_in))',
    reason: 'He init keeps variance stable through ReLU activations.',
    pyTorch: 'nn.init.kaiming_normal_(w, mode="fan_in", nonlinearity="relu")',
  },
  conv1d: {
    method: 'Kaiming Normal',
    formula: 'N(0, √(2 / fan_in))',
    reason: 'Same as Conv2d: He init for ReLU-based feature extraction.',
    pyTorch: 'nn.init.kaiming_normal_(w, mode="fan_in", nonlinearity="relu")',
  },
  depthwiseConv2d: {
    method: 'Kaiming Normal',
    formula: 'N(0, √(2 / fan_in))',
    reason: 'Depthwise conv has fan_in = kernel_h × kernel_w; apply He init.',
    pyTorch: 'nn.init.kaiming_normal_(w, mode="fan_in", nonlinearity="relu")',
  },

  // ── Attention / Transformer ───────────────────────────────────────────────
  multiHeadAttention: {
    method: 'Xavier Normal',
    formula: 'N(0, √(2 / (fan_in + fan_out)))',
    reason: 'Balanced input/output variance; standard for attention projections.',
    pyTorch: 'nn.init.xavier_normal_(w)',
  },
  causalAttention: {
    method: 'GPT-2 style (scaled Normal)',
    formula: 'N(0, 0.02 / √(2L))',
    reason: 'Scales down residual projections by depth to prevent explosion.',
    pyTorch: 'nn.init.normal_(w, std=0.02 / math.sqrt(2 * n_layers))',
  },
  groupedQueryAttention: {
    method: 'GPT-2 style (scaled Normal)',
    formula: 'N(0, 0.02 / √(2L))',
    reason: 'Matches LLaMA/Mistral init: residual outputs scaled by depth.',
    pyTorch: 'nn.init.normal_(w, std=0.02 / math.sqrt(2 * n_layers))',
  },
  transformerBlock: {
    method: 'Scaled Normal (residual)',
    formula: 'N(0, 0.02 / √(2L))',
    reason: 'Residual path init must scale with depth to keep output stable.',
    pyTorch: 'nn.init.normal_(w, std=0.02 / math.sqrt(2 * n_layers))',
  },
  feedForward: {
    method: 'Kaiming Normal + small output',
    formula: 'N(0, 0.02 / √(2L)) for out proj',
    reason: 'Input proj: He init; output proj scaled down as residual stream.',
    pyTorch: 'nn.init.kaiming_normal_(fc1.weight); nn.init.normal_(fc2.weight, std=0.02/√(2L))',
  },
  swiglu: {
    method: 'Scaled Normal',
    formula: 'N(0, 0.02 / √(2L))',
    reason: 'LLaMA-style: down_proj uses scaled init; gate/up use standard.',
    pyTorch: 'nn.init.normal_(down_proj.weight, std=0.02/math.sqrt(2*n_layers))',
  },

  // ── Embeddings ───────────────────────────────────────────────────────────
  embedding: {
    method: 'Normal (small)',
    formula: 'N(0, 1/√D)',
    reason: 'Small init prevents embedding norms from dominating early training.',
    pyTorch: 'nn.init.normal_(embed.weight, std=1/math.sqrt(d_model))',
  },

  // ── Normalization (biases, gains) ────────────────────────────────────────
  layerNorm: {
    method: 'Scale=1, Bias=0',
    formula: 'γ=1, β=0',
    reason: 'Identity init so early gradients flow unimpeded.',
    pyTorch: 'nn.init.ones_(ln.weight); nn.init.zeros_(ln.bias)',
  },
  rmsNorm: {
    method: 'Scale=1',
    formula: 'γ=1',
    reason: 'RMSNorm has no bias; init scale to 1 for identity pass-through.',
    pyTorch: 'nn.init.ones_(rms.weight)',
  },
  batchNorm: {
    method: 'Scale=1, Bias=0',
    formula: 'γ=1, β=0',
    reason: 'Same as LayerNorm: identity at init lets batch statistics stabilize.',
    pyTorch: 'nn.init.ones_(bn.weight); nn.init.zeros_(bn.bias)',
  },
  groupNorm: {
    method: 'Scale=1, Bias=0',
    formula: 'γ=1, β=0',
    reason: 'Standard normalisation layer init.',
    pyTorch: 'nn.init.ones_(gn.weight); nn.init.zeros_(gn.bias)',
  },

  // ── RNN ──────────────────────────────────────────────────────────────────
  lstm: {
    method: 'Orthogonal (hidden) + Xavier (input)',
    formula: 'W_h = orthonormal; W_x = Xavier',
    reason: 'Orthogonal hidden weights preserve gradient norms over long sequences.',
    pyTorch: 'nn.init.orthogonal_(lstm.weight_hh_l0); nn.init.xavier_uniform_(lstm.weight_ih_l0)',
  },
  gru: {
    method: 'Orthogonal (hidden) + Xavier (input)',
    formula: 'W_h = orthonormal; W_x = Xavier',
    reason: 'Same as LSTM: orthogonal init prevents vanishing/exploding in GRU.',
    pyTorch: 'nn.init.orthogonal_(gru.weight_hh_l0); nn.init.xavier_uniform_(gru.weight_ih_l0)',
  },

  // ── Output heads ─────────────────────────────────────────────────────────
  patchEmbed: {
    method: 'Kaiming Normal',
    formula: 'N(0, √(2 / fan_in))',
    reason: 'PatchEmbed is a Conv2d projection; He init standard.',
    pyTorch: 'nn.init.kaiming_normal_(patch_embed.proj.weight)',
  },

  // ── Activations (no weights, but biases) ─────────────────────────────────
  prelu: {
    method: 'PReLU slope init',
    formula: 'a = 0.25',
    reason: 'PyTorch default: close to leaky ReLU for stable start.',
    pyTorch: 'nn.init.constant_(prelu.weight, 0.25)',
  },
};

/** Get weight initialization advice for a given layer type */
export function getInitAdvice(type: ComponentType): InitAdvice | null {
  return ADVICE[type] ?? null;
}

// ── μP (Maximal Update Parameterization) advice ───────────────────────────

export interface MuPAdvice {
  scale: string;      // how init std changes with width
  lrScale: string;    // how LR should scale with width
  reason: string;
  paper: string;
}

/**
 * μP init guidance for large transformer scaling.
 * Reference: Yang et al. "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer" (2022)
 */
export function getMuPAdvice(hiddenDim: number, baselineDim = 256): MuPAdvice | null {
  if (!hiddenDim || hiddenDim <= 0) return null;
  const mup = (baselineDim / hiddenDim);
  return {
    scale:    `std ≈ σ_base × √(${baselineDim}/D) = σ_base × √${mup.toFixed(3)}`,
    lrScale:  `η_optimal ≈ η_base × (${baselineDim}/D) = η_base × ${mup.toFixed(3)}`,
    reason:   `μP scales init std and learning rate as 1/√D and 1/D respectively, enabling hyperparameter transfer from a small proxy model (D=${baselineDim}) to any width.`,
    paper:    'Yang et al., 2022 · arxiv:2203.03466',
  };
}
