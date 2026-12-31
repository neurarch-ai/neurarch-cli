import { ComponentType } from '@/types';

/** Safe number coercion — returns fallback for NaN / Infinity / negative */
function num(v: any, fallback = 0): number {
  const n = typeof v === 'number' ? v : Number(v);
  return isFinite(n) && n >= 0 ? n : fallback;
}

/** Grouped-query attention projections, bias-free: Q and O at numHeads·headDim,
 *  K and V at numKVHeads·headDim. Shared by GQA and sliding-window GQA. */
function gqaParams(p: Record<string, any>): number {
  const D = num(p.embedDim, 4096);
  const H = num(p.numHeads, 32);
  const Hkv = num(p.numKVHeads, H); // default = full MHA when KV heads unspecified
  // head_dim is often DECOUPLED from D/H (e.g. Gemma uses 256 regardless of
  // hidden_size), so honour an explicit headDim and only fall back to D/H.
  const headDim = num(p.headDim, H > 0 ? Math.floor(D / H) : 128);
  const qDim = H * headDim;    // Q projects to numHeads · headDim
  const kvDim = Hkv * headDim;  // K,V project to numKVHeads · headDim (GQA reduction)
  // Q: D×qDim, O: qDim×D, K/V: D×kvDim each (modern LLM attention has no bias)
  return D > 0 && headDim > 0 ? D * qDim + qDim * D + 2 * (D * kvDim) : 0;
}

/**
 * Estimate learnable parameter count for a single layer.
 * Returns 0 for parameter-free ops (activations, pooling, dropout, …).
 */
export function estimateLayerParams(
  type: ComponentType,
  params: Record<string, any> | undefined,
  inputShape?: number[],
): number {
  // Callers pass `comp.params` straight through, and freshly created / test
  // components may not have a params object at all — treat that as empty
  // rather than throwing on the first property read.
  const p = params ?? {};
  // Weight-tied layers share another layer's matrix (e.g. T5's encoder embedding,
  // decoder embedding, and LM head are one matrix; tie_word_embeddings models reuse
  // the input embedding as the output projection). The shared weight is counted on
  // the source layer, so a tied copy contributes zero — counting it again would
  // overcount by a full embedding matrix.
  if (p.tied === true) return 0;
  const inp = inputShape ?? [];
  const lastDim = inp.length > 0 ? inp[inp.length - 1] : 0;
  // Shapes are stored batchless ([C,H,W] / [C,L] / [C,D,H,W]), so the channel
  // dim is index 0, not index 1. Reading inp[1] (NCHW-with-batch) counted H as
  // channels: simple-cnn's first conv (1->32, k3) estimated 8096 instead of 320.
  const ch = inp.length >= 2 ? inp[0] : 1; // channel dim (batchless [C,...] layout)

  switch (type) {
    // ── Basic ────────────────────────────────────────────────────────────────
    case 'linear': {
      const inF = num(p.inFeatures ?? lastDim);
      const outF = num(p.outFeatures);
      return inF > 0 && outF > 0 ? inF * outF + outF : 0;
    }
    case 'flatten':
      return 0;

    // ── Convolution ──────────────────────────────────────────────────────────
    case 'conv2d': {
      const inC = num(p.inChannels ?? ch, 1);
      const outC = num(p.outChannels);
      const k = num(p.kernelSize, 3);
      return outC > 0 ? inC * outC * k * k + outC : 0;
    }
    case 'conv1d': {
      const inC = num(p.inChannels ?? ch, 1);
      const outC = num(p.outChannels);
      const k = num(p.kernelSize, 3);
      return outC > 0 ? inC * outC * k + outC : 0;
    }
    case 'conv3d': {
      const inC = num(p.inChannels ?? ch, 1);
      const outC = num(p.outChannels);
      const k = num(p.kernelSize, 3);
      return outC > 0 ? inC * outC * k * k * k + outC : 0;
    }
    case 'depthwiseConv2d': {
      const inC = num(p.inChannels ?? ch, 1);
      const k = num(p.kernelSize, 3);
      const dm = num(p.depthMultiplier, 1);
      return inC * dm * k * k + inC * dm;
    }
    case 'separableConv2d': {
      const inC = num(p.inChannels ?? ch, 1);
      const outC = num(p.outChannels, inC);
      const k = num(p.kernelSize, 3);
      return inC * k * k + inC * outC + outC; // depthwise + pointwise
    }
    case 'transposeConv2d': {
      const inC = num(p.inChannels ?? ch, 1);
      const outC = num(p.outChannels);
      const k = num(p.kernelSize, 3);
      return outC > 0 ? inC * outC * k * k + outC : 0;
    }
    case 'deformableConv2d':
    case 'dilatedConv2d': {
      // Dilation / deformable offsets change the receptive field, not the main
      // kernel's learnable weight count. (Deformable's small offset conv is
      // negligible next to the main kernel, so we omit it.)
      const inC = num(p.inChannels ?? ch, 1);
      const outC = num(p.outChannels);
      const k = num(p.kernelSize, 3);
      return outC > 0 ? inC * outC * k * k + outC : 0;
    }
    case 'invResidualBlock': {
      // MBConv: expand 1×1 → depthwise k×k → project 1×1 (MobileNet/EfficientNet).
      const inC = num(p.inChannels ?? ch, 32);
      const outC = num(p.outChannels, inC);
      const e = num(p.expandRatio, 6);
      const k = num(p.kernelSize, 3);
      const mid = inC * e;
      return mid > 0 ? inC * mid + mid + mid * k * k + mid + mid * outC + outC : 0;
    }

    // ── Pooling (no learnable params) ────────────────────────────────────────
    case 'maxpool2d':
    case 'avgpool2d':
    case 'adaptiveAvgPool2d':
    case 'globalAvgPool2d':
    case 'upsample':
      return 0;

    // ── NLP ─────────────────────────────────────────────────────────────────
    case 'embedding':
    case 'embeddingBag': {
      const V = num(p.vocabSize ?? p.numEmbeddings);
      const D = num(p.embeddingDim ?? p.embedDim);
      return V > 0 && D > 0 ? V * D : 0;
    }
    case 'learnedPositionalEmbedding': {
      const L = num(p.maxLen ?? p.maxPositions ?? p.numPositions);
      const D = num(p.embedDim ?? p.embeddingDim);
      return L > 0 && D > 0 ? L * D : 0;
    }
    case 'segmentEmbedding': {
      const S = num(p.numSegments ?? p.numTypes, 2);
      const D = num(p.embeddingDim ?? p.embedDim);
      return S > 0 && D > 0 ? S * D : 0;
    }
    case 'lstm': {
      const H = num(p.hiddenSize, 128);
      const I = num(p.inputSize ?? lastDim, H);
      const L = num(p.numLayers, 1);
      const dirs = p.bidirectional === true ? 2 : 1;
      // Layer 0 sees I inputs; layers >0 see H (or 2H when bidirectional).
      const layer0 = dirs * 4 * (I * H + H * H + 2 * H);
      const layerRest = L > 1 ? (L - 1) * dirs * 4 * (dirs * H * H + H * H + 2 * H) : 0;
      return layer0 + layerRest;
    }
    case 'gru': {
      const H = num(p.hiddenSize, 128);
      const I = num(p.inputSize ?? lastDim, H);
      const L = num(p.numLayers, 1);
      const dirs = p.bidirectional === true ? 2 : 1;
      const layer0 = dirs * 3 * (I * H + H * H + 2 * H);
      const layerRest = L > 1 ? (L - 1) * dirs * 3 * (dirs * H * H + H * H + 2 * H) : 0;
      return layer0 + layerRest;
    }
    case 'rnn': {
      const H = num(p.hiddenSize, 128);
      const I = num(p.inputSize ?? lastDim, H);
      return I * H + H * H + 2 * H;
    }
    case 'bidirectionalLSTM': {
      const H = num(p.hiddenSize, 128);
      const I = num(p.inputSize ?? lastDim, H);
      const L = num(p.numLayers, 1);
      // 2× single LSTM; layers >0 consume the 2H concatenated fwd+bwd stream.
      const layer0 = 2 * 4 * (I * H + H * H + 2 * H);
      const layerRest = L > 1 ? (L - 1) * 2 * 4 * (2 * H * H + H * H + 2 * H) : 0;
      return layer0 + layerRest;
    }
    case 'attention':
    case 'selfAttention':
    case 'multiHeadAttention': {
      const d = num(p.hiddenDim ?? p.embedDim);
      return d > 0 ? 4 * d * d + 4 * d : 0; // Q/K/V/O projections + biases
    }
    case 'crossModalAttention':
    case 'crossAttention':
    case 'coAttention':
    case 'linearAttention':
    case 'localAttention': {
      // A sliding-window layer read from a Hugging Face config (Gemma 2/3,
      // gpt-oss, Mistral) is grouped-query attention with a window: it carries
      // numKVHeads / headDim, and its projections are the GQA ones, bias-free.
      // The window changes the cache and the compute, never the weights.
      if (type === 'localAttention' && (p.numKVHeads != null || p.headDim != null)) {
        return gqaParams(p);
      }
      // Q/K/V/O projections (4·d²+4·d). Windowing / linear-kernel / cross
      // variants change compute, not the projection parameter count. (When a
      // separate context dim feeds K/V it is projected to d upstream.)
      const d = num(p.embedDim ?? p.hiddenDim);
      return d > 0 ? 4 * d * d + 4 * d : 0;
    }

    // ── LLM ─────────────────────────────────────────────────────────────────
    case 'feedForward': {
      const d = num(p.hiddenDim ?? p.embedDim);
      const ff = num(p.ffDim, d > 0 ? d * 4 : 0);
      // `bias: false` is a config fact (Nemotron-H's mlp_bias), never a default.
      const b = p.bias === false ? 0 : ff + d;
      return d > 0 && ff > 0 ? d * ff + ff * d + b : 0;
    }
    case 'transformerBlock': {
      // `dModel` / `dFf` are the names the paper-style templates use, and
      // shapeInference and the PyTorch generator both already accept them.
      // This did not, so BST's 64-wide encoder reported ZERO parameters on
      // its published architecture page while the exported file built a real
      // one. Same alias bug as embeddingBag's embedDim/embeddingDim.
      const d = num(p.embedDim ?? p.hiddenDim ?? p.dModel);
      const ff = num(p.ffDim ?? p.dFf, d > 0 ? d * 4 : 0);
      if (d <= 0) return 0;
      // MHA (4d²+4d) + FFN (d·ff+ff + ff·d+d) + 2×LayerNorm (4d)
      return 4 * d * d + 4 * d + d * ff + ff + ff * d + d + 4 * d;
    }
    case 'positionalEncoding':
    case 'rope':
      return 0; // learned or fixed, no gradient params

    // ── Normalization ────────────────────────────────────────────────────────
    case 'layerNorm':
    case 'batchNorm':
    case 'instanceNorm': {
      const feat = p.normalizedShape ?? p.numFeatures ?? lastDim;
      const f = num(Array.isArray(feat) ? feat[0] : feat);
      return f > 0 ? 2 * f : 0; // scale + bias
    }
    case 'groupNorm': {
      const c = num(p.numChannels ?? ch);
      return c > 0 ? 2 * c : 0;
    }

    // ── RL ───────────────────────────────────────────────────────────────────
    case 'policyNetwork':
    case 'valueNetwork': {
      const H = num(p.hiddenSize, 256);
      const inF = num(lastDim, H);
      // Approx 2-layer MLP
      return inF * H + H + H * H + H;
    }
    case 'dqnHead': {
      const H = num(p.hiddenSize ?? lastDim, 512);
      const A = num(p.numActions, 18);
      return H * A + A;
    }
    case 'actorHead': {
      const H = num(lastDim, 256);
      const A = num(p.numActions, 6);
      return H * A + A;
    }
    case 'criticHead': {
      const H = num(lastDim, 256);
      const O = num(p.outputDim, 1);
      return H * O + O;
    }

    // ── Graph ────────────────────────────────────────────────────────────────
    case 'graphConv':
    case 'gcn': {
      const inC = num(p.inChannels ?? p.inFeatures);
      const outC = num(p.outChannels ?? p.outFeatures);
      return inC > 0 && outC > 0 ? inC * outC + outC : 0;
    }
    case 'graphAttention':
    case 'gat': {
      const inC = num(p.inChannels ?? p.inFeatures ?? lastDim);
      const outC = num(p.outChannels ?? p.outFeatures);
      // Registry ships `numHeads`; accept legacy `heads` too. Reading only
      // `heads` silently undercounted GAT by the head count (8x at defaults).
      const heads = num(p.numHeads ?? p.heads, 1);
      return inC > 0 && outC > 0 ? heads * (inC * outC + 2 * outC) : 0;
    }
    case 'graphSAGE': {
      const inC = num(p.inChannels ?? p.inFeatures);
      const outC = num(p.outChannels ?? p.outFeatures);
      return inC > 0 && outC > 0 ? inC * 2 * outC + outC : 0;
    }

    // ── Multimodal ───────────────────────────────────────────────────────────
    case 'fusion': {
      const inD = num(lastDim);
      const d = num(p.fusionDim, 256);
      return d > 0 && inD > 0 ? inD * d + d : 0;
    }
    case 'projection': {
      const inD = num(p.inDim ?? lastDim);
      const outD = num(p.outDim);
      return inD > 0 && outD > 0 ? inD * outD + outD : 0;
    }

    // ── Tabular ──────────────────────────────────────────────────────────────
    case 'tabnet': {
      // Registry params are featureDim / decisionDim (the old code read
      // inputDim / numAttentionEmbeddings — keys that don't exist, so it always
      // returned 0). Estimate: input projection + a few shared GLU feature-FCs.
      const fd = num(p.featureDim, 64);
      const dd = num(p.decisionDim, 64);
      const inF = num(p.inputDim ?? lastDim, fd);
      const w = fd + dd;
      return w > 0 ? inF * w + w + 4 * w * w : 0;
    }
    case 'featureInteraction':
      return 0;

    // ── Audio ────────────────────────────────────────────────────────────────
    case 'audioConv': {
      const inC = num(p.inChannels ?? 1, 1);
      const outC = num(p.outChannels);
      const k = num(p.kernelSize, 3);
      return outC > 0 ? inC * outC * k + outC : 0;
    }
    case 'melSpectrogram':
    case 'mfcc':
    case 'stft':
      return 0;

    // ── New attention types ──────────────────────────────────────────────────
    case 'windowAttention': {
      const D = num(p.embedDim, 96);
      return D > 0 ? 4 * D * D : 0; // QKV + output projection (no KV reduction)
    }
    case 'groupedQueryAttention':
      return gqaParams(p);
    case 'causalAttention': {
      const D = num(p.embedDim, 512);
      return D > 0 ? 4 * D * D : 0; // same as MHA params
    }
    case 'adaptiveMaxPool2d':
      return 0; // no learnable params

    // ── New activations ──────────────────────────────────────────────────────
    case 'prelu': {
      // PReLU has one learnable parameter per channel (or one global)
      return num(p.numParameters, 1);
    }
    case 'rmsNorm': {
      const ns = num(p.normalizedShape ?? lastDim, 512);
      return ns; // weight only (no bias)
    }

    // ── Transformer extras ───────────────────────────────────────────────────
    case 'swiglu': {
      const D = num(p.embedDim ?? p.inFeatures, 4096);
      const I = num(p.intermediateSize ?? p.hiddenFeatures ?? p.ffDim, Math.round(D * 8 / 3));
      // gate_proj(D→I) + up_proj(D→I) + down_proj(I→D), all bias=False
      return D > 0 && I > 0 ? 3 * D * I : 0;
    }
    case 'moeLayer': {
      const D = num(p.embedDim, 512);
      const E = num(p.numExperts, 8);
      const I = num(p.expertDim ?? p.ffDim, Math.round(D * 8 / 3));
      // router: D×E + E experts each shaped like a SwiGLU FFN (gate, up, down),
      // or up + down only when the config says the experts are not gated
      // (Nemotron-H's relu2 experts).
      const m = p.gatedExperts === false ? 2 : 3;
      return D > 0 && I > 0 ? D * E + E * m * D * I : 0;
    }
    case 'patchEmbed': {
      // Conv2d(inChans, embedDim, kernel=patchSize, stride=patchSize) + embedDim bias,
      // plus the learned class token (embedDim) when one is prepended, and
      // registerTokens x embedDim for DINOv2's register tokens.
      const inC = num(p.inChans ?? p.inChannels, 3);
      const D   = num(p.embedDim, 768);
      const P   = num(p.patchSize, 16);
      const R   = Math.max(0, Math.floor(num(p.registerTokens, 0)));
      return inC * D * P * P + D + (p.clsToken ? D : 0) + R * D;
    }
    case 'seBlock': {
      // FC1: C→C/r, FC2: C/r→C (both with bias)
      const C = num(p.channels, 64);
      const r = num(p.reductionRatio ?? p.reduction, 16);
      const mid = Math.max(1, Math.floor(C / r));
      return C * mid + mid + mid * C + C;
    }
    case 'layerScale':
      // Learnable per-dim scale vector (γ), no bias
      return num(p.dim, 512);
    case 'alibi':
    case 'dropPath':
      return 0;

    // ── Frontier architectures (2024-2025) ────────────────────────────────────
    case 'mla': {
      const D = num(p.embedDim, 512);
      const kv = num(p.kvLatentDim, 128);
      // DeepSeek-V2/V3 attention, when the config's head geometry is on the node:
      // q_a (D→q_lora) + norm + q_b (q_lora→H·(nope+rope)), or a single q_proj
      // when there is no q_lora_rank (V2-Lite); kv_a_proj_with_mqa
      // (D→kv_lora+rope) + norm; kv_b (kv_lora→H·(nope+v)); o_proj (H·v→D).
      const H = num(p.numHeads);
      const nope = num(p.qkNopeHeadDim);
      const vd = num(p.vHeadDim);
      if (D > 0 && H > 0 && nope > 0 && vd > 0) {
        const rope = num(p.ropeHeadDim);
        const qk = nope + rope;
        const qLora = num(p.qLoraRank);
        const q = qLora > 0 ? D * qLora + qLora + qLora * H * qk : D * H * qk;
        return q + D * (kv + rope) + kv + kv * H * (nope + vd) + H * vd * D;
      }
      // Q/O projections (D×D each) + down/up KV latent projections (D×kv each)
      return D > 0 ? 2 * D * D + 2 * D * kv : 0;
    }
    case 'mamba2': {
      const D = num(p.dModel, 512);
      const E = num(p.expand, 2);
      const S = num(p.dState, 128);
      // The Mamba-2 mixer as transformers builds it (Mamba2Mixer / NemotronH),
      // when the config's head count is on the node. d_inner = heads × head_dim.
      // in_proj: D → 2·d_inner + 2·groups·d_state + heads; conv1d over
      // d_inner + 2·groups·d_state channels; dt_bias, A_log and D per head; a
      // gated RMSNorm over d_inner; out_proj d_inner → D.
      const H = num(p.numHeads);
      if (D > 0 && H > 0) {
        const di = H * num(p.headDim, 64);
        const G = num(p.nGroups, 1);
        const K = num(p.dConv, 4);
        const convDim = di + 2 * G * S;
        const inOut = 2 * di + 2 * G * S + H;
        const pb = p.projBias === true;
        return D * inOut + (pb ? inOut : 0)
          + convDim * K + (p.convBias === false ? 0 : convDim)
          + 3 * H + di
          + di * D + (pb ? D : 0);
      }
      const inner = D * E;
      // in_proj(D→2·inner) + out_proj(inner→D) + small SSM params (B, C, dt) ~ inner·S
      return D > 0 ? 2 * D * inner + inner * D + inner * S : 0;
    }
    case 'differentialAttention':
    case 'retention': {
      const D = num(p.embedDim ?? p.dModel, 512);
      return D > 0 ? 4 * D * D : 0; // QKV + output projection
    }
    case 'rgLru': {
      const D = num(p.dModel, 512);
      const E = num(p.expand, 1);
      const inner = D * E;
      // input + recurrence gate projections
      return D > 0 ? 2 * D * inner + 2 * inner : 0;
    }
    case 'hyena': {
      const D = num(p.dModel, 512);
      const fo = num(p.filterOrder, 64);
      const order = num(p.order, 2);
      // in/out projections + implicit filter MLP
      return D > 0 ? 2 * D * D + order * (D * fo + fo) : 0;
    }
    case 'rwkv':
    case 'xlstm': {
      const D = num(p.dModel, 512);
      // ~4 square projections for the time/channel-mix block
      return D > 0 ? 4 * D * D : 0;
    }
    case 'mixtureOfDepths': {
      const D = num(p.dModel, 512);
      return D > 0 ? D : 0; // router weight only (the routed block counts separately)
    }
    case 'tttLayer':
    case 'titansMemory': {
      const D = num(p.dModel, 512);
      const depth = num(p.memoryDepth, 2);
      // inner memory MLP of `depth` square layers
      return D > 0 ? depth * D * D : 0;
    }
    case 'multiTokenPrediction': {
      const D = num(p.dModel, 512);
      const V = num(p.vocabSize, 32000);
      const k = num(p.numFutureTokens, 2);
      // k independent vocab projection heads
      return D > 0 && V > 0 ? k * D * V : 0;
    }
    case 'kan': {
      const inF = num(p.inFeatures, 128);
      const outF = num(p.outFeatures, 128);
      const grid = num(p.gridSize, 5);
      const order = num(p.splineOrder, 3);
      // Each edge holds (gridSize + splineOrder) spline coefficients + base weight
      return inF > 0 && outF > 0 ? inF * outF * (grid + order + 1) : 0;
    }
    case 'geglu': {
      const D = num(p.dim, 512);
      const I = num(p.hiddenDim, D > 0 ? D * 4 : 0);
      // gate(D→I) + up(D→I) + down(I→D)
      return D > 0 && I > 0 ? 3 * D * I : 0;
    }
    case 'grn': {
      // Learnable per-channel gamma + beta
      const C = num(p.channels, 256);
      return C > 0 ? 2 * C : 0;
    }
    case 'qkNorm': {
      // RMSNorm weight over the per-head dim, for both q and k
      const d = num(p.dim, 64);
      return d > 0 ? 2 * d : 0;
    }

    // ── Frontier architectures (new batch) ────────────────────────────────────
    case 'deltaNet':
    case 'gatedDeltaNet':
    case 'gatedLinearAttention': {
      const d = num(p.dModel, 512);
      // Gated DeltaNet as Qwen3-Next builds it, when the config's key heads are
      // on the node: in_proj_qkvz (D → 2·key_dim + 2·value_dim), in_proj_ba
      // (D → 2·v_heads), a bias-free causal conv over q, k and v, dt_bias and
      // A_log per value head, a gated RMSNorm over the head dim, out_proj.
      const Hk = num(p.numKeyHeads);
      if (type === 'gatedDeltaNet' && d > 0 && Hk > 0) {
        const Hv = num(p.numHeads, Hk);
        const dv = num(p.headDim, 128);
        const dk = num(p.keyHeadDim, dv);
        const K = num(p.convKernel, 4);
        const keyDim = Hk * dk;
        const valDim = Hv * dv;
        return d * (2 * keyDim + 2 * valDim) + d * 2 * Hv
          + (2 * keyDim + valDim) * K + 2 * Hv + dv + valDim * d;
      }
      return d > 0 ? 4 * d * d : 0; // Q/K/V/O-style projections
    }
    case 'nativeSparseAttention': {
      const d = num(p.embedDim, 512);
      return d > 0 ? 4 * d * d : 0;
    }
    case 'sharedExpertMoE': {
      const d = num(p.embedDim, 4096);
      const e = num(p.numExperts, 64);
      const s = num(p.numSharedExperts, 2);
      const I = num(p.expertDim, 1408);
      // A shared expert can be wider than a routed one (Nemotron-H's
      // moe_shared_expert_intermediate_size); without the field they match.
      const Is = num(p.sharedExpertDim, I);
      const m = p.gatedExperts === false ? 2 : 3;
      // Latent MoE (Nemotron-3 Super's moe_latent_size): routed experts run in a
      // narrower latent space behind one D→latent and one latent→D projection;
      // the shared expert stays at full width.
      const lat = num(p.latentDim);
      if (d > 0 && I > 0 && lat > 0) return d * e + 2 * d * lat + e * m * lat * I + s * m * d * Is;
      // router: d×e  +  (routed + shared) experts each ~ gate+up+down
      return d > 0 && I > 0 ? d * e + e * m * d * I + s * m * d * Is : 0;
    }
    case 'ditBlock': {
      const d = num(p.hiddenDim, 1152);
      const cond = num(p.condDim, 1152);
      // attention (4d²) + MLP (4×, ~8d²) + AdaLN-Zero modulation (6 vectors from cond)
      return d > 0 ? 4 * d * d + 8 * d * d + 6 * cond * d : 0;
    }
    case 'vectorQuantizer': {
      const cb = num(p.codebookSize, 8192);
      const d = num(p.embedDim, 256);
      return cb > 0 && d > 0 ? cb * d : 0;
    }
    case 'residualVQ': {
      const q = num(p.numQuantizers, 8);
      const cb = num(p.codebookSize, 1024);
      const d = num(p.embedDim, 256);
      return q > 0 && cb > 0 && d > 0 ? q * cb * d : 0;
    }
    case 'perceiverLatent': {
      const nL = num(p.numLatents, 64);
      const lD = num(p.latentDim, 768);
      // learned latent array + cross-attention projections
      return lD > 0 ? nL * lD + 4 * lD * lD : 0;
    }
    case 'convNeXtBlock': {
      const dim = num(p.dim, 96);
      const k = num(p.kernelSize, 7);
      const ex = num(p.expandRatio, 4);
      // depthwise conv + two pointwise (expand / contract)
      return dim > 0 ? dim * k * k + dim + 2 * dim * (dim * ex) : 0;
    }
    case 's4Layer': {
      const d = num(p.dModel, 512);
      const s = num(p.dState, 64);
      return d > 0 ? d * s * 2 + d * 2 : 0;
    }
    case 'dyt': {
      // alpha scalar + per-channel gamma + beta
      const dim = num(p.dim, 512);
      return dim > 0 ? 2 * dim + 1 : 0;
    }
    case 'film': {
      // gamma + beta generators (per feature)
      const f = num(p.numFeatures, 256);
      return f > 0 ? 2 * f : 0;
    }
    case 'crossNetworkDCN': {
      const nL = num(p.numLayers, 3);
      const d = num(p.inputDim, 256);
      return d > 0 ? nL * (d * d + d) : 0;
    }
    case 'ftTransformerBlock': {
      const d = num(p.dModel, 192);
      const ff = num(p.ffMult, 4);
      // attention (4d²) + FFN (up + down)
      return d > 0 ? 4 * d * d + 2 * d * (d * ff) : 0;
    }
    case 'deformableAttention': {
      const d = num(p.embedDim, 256);
      const h = num(p.numHeads, 8);
      const pts = num(p.numPoints, 4);
      const lv = num(p.numLevels, 4);
      // value + output proj + sampling-offset and attention-weight predictors
      return d > 0 ? 2 * d * d + d * (h * lv * pts * 2) + d * (h * lv * pts) : 0;
    }
    case 'attentionPool': {
      const dim = num(p.dim, 512);
      const seeds = num(p.numSeeds, 1);
      // learned seed vectors + attention projections
      return dim > 0 ? seeds * dim + 4 * dim * dim : 0;
    }

    // ── Recommendation: sequential / generative ──────────────────────────────
    case 'targetAttention': {
      // DIN's local activation unit is an MLP over the concatenation
      // [q, k, q-k, q*k], i.e. 4D wide, down to one attention weight.
      const d = num(p.embedDim ?? lastDim, 64);
      const h = num(p.hiddenDim, 36);
      return d > 0 ? 4 * d * h + h + h + 1 : 0;
    }
    case 'behaviorRetrieval': {
      // Hard search (category match) is a lookup and learns nothing. Soft
      // search scores the sequence against the target through one bilinear
      // map, which is the only weight the GSU carries.
      if (String(p.mode ?? 'soft') === 'hard') return 0;
      const d = num(p.embedDim ?? lastDim, 64);
      return d > 0 ? d * d : 0;
    }
    case 'multiInterest': {
      // MIND's behaviour-to-interest routing shares one bilinear mapping S
      // across capsules; the K interest vectors themselves are computed, not
      // stored, which is why K does not appear here.
      const d = num(p.embedDim ?? lastDim, 64);
      return d > 0 ? d * d : 0;
    }
    case 'hstuBlock': {
      // f1 projects X into U, V, Q, K (each numHeads * width wide), f2 projects
      // the aggregated value back to D. Deliberately NOT the transformer-block
      // formula: HSTU has four projections, not three plus an FFN.
      const d = num(p.embedDim, 512);
      const h = num(p.numHeads, 4);
      const dv = num(p.linearDim, 128);
      const dqk = num(p.attnDim, 128);
      if (d <= 0) return 0;
      const inProj = d * h * (2 * dv + 2 * dqk);
      const outProj = h * dv * d;
      return inProj + outProj + 2 * d; // + the block's own norm
    }

    // ── Video latents / world models ─────────────────────────────────────────
    case 'causalConv3d': {
      const inC = num(p.inChannels ?? ch, 1);
      const outC = num(p.outChannels);
      const k = num(p.kernelSize, 3);
      // Causal padding changes WHERE the kernel sits, never how big it is, so
      // the weight count is a conv3d's.
      return outC > 0 ? inC * outC * k * k * k + outC : 0;
    }
    case 'rssm': {
      const det = num(p.deterDim, 512);
      const st = num(p.stochDim, 32);
      const cls = Math.max(1, num(p.stochClasses, 1));
      const hid = num(p.hiddenDim, 512);
      const stochFlat = st * cls;
      const embed = num(lastDim, 0); // the encoder output this posterior sees
      if (det <= 0) return 0;
      const gru = 3 * (det + stochFlat) * det + 3 * det;
      const prior = det * hid + hid + hid * stochFlat + stochFlat;
      const post = (det + embed) * hid + hid + hid * stochFlat + stochFlat;
      return gru + prior + post;
    }
    case 'latentActionModel': {
      // Genie's LAM reads a PAIR of frames, so its input projection is 2x the
      // per-frame width, and it owns the action codebook.
      const inD = num(lastDim, 512);
      const hid = num(p.hiddenDim, 512);
      const lat = num(p.latentDim, 32);
      const code = num(p.codebookSize, 8);
      return 2 * inD * hid + hid + hid * lat + lat + code * lat;
    }
    case 'jepaPredictor': {
      // A narrow transformer stack (predictorDim) with projections in and out
      // of the encoder width. The narrowness is the point: a predictor as wide
      // as the encoder is a second encoder.
      const d = num(p.embedDim, 768);
      const pd = num(p.predictorDim, 384);
      const depth = num(p.depth, 6);
      if (d <= 0 || pd <= 0) return 0;
      const blocks = depth * (4 * pd * pd + 2 * pd * (4 * pd));
      return d * pd + pd + pd * d + d + blocks;
    }
    case 'emaTarget':
      // A momentum copy of the branch above it. Its weights are that branch's
      // weights, counted there; counting them again would double the model.
      return 0;

    // ── Multimodal connectors / retrieval objectives ─────────────────────────
    case 'patchMerger': {
      // LayerNorm over the merged width, then Qwen2-VL's two-layer MLP from
      // that width to the language model's.
      const k = Math.max(1, num(p.mergeSize, 2));
      const inD = num(p.inDim ?? lastDim, 1280);
      const outD = num(p.outDim, 3584);
      const merged = inD * k * k;
      if (merged <= 0) return 0;
      return 2 * merged + merged * merged + merged + merged * outD + outD;
    }
    case 'contrastiveHead': {
      // CLIP's projection is bias-free; the one extra scalar is logit_scale,
      // and it is a real learned parameter, so it is counted.
      const inD = num(lastDim, 0);
      const outD = num(p.projDim, 512);
      if (inD <= 0 || outD <= 0) return 0;
      return inD * outD + (p.learnableTemp === false ? 0 : 1);
    }
    case 'matryoshkaHead':
      // Nothing. MRL is a training objective over an embedding that already
      // exists; reporting a size here would invent weights the model has not
      // got, which is the opposite of what this head is for.
      return 0;
    case 'lateInteraction':
      // MaxSim is arithmetic, not weights. ColBERT's down-projection is a
      // separate Linear in the graph, so it is counted where it is written.
      return 0;
    case 'revIN': {
      // affine gamma + beta per feature (only when affine)
      if (p.affine === false) return 0;
      const f = num(p.numFeatures, 7);
      return f > 0 ? 2 * f : 0;
    }
    case 'seriesDecomp':
      // moving-average decomposition: no learnable params
      return 0;
    case 'setAbstraction': {
      // shared MLP over (3 + prevDim) input; approximate with chained Conv1x1 layers
      const mlp = Array.isArray(p.mlp) ? (p.mlp as number[]).map((x) => num(x, 0)) : [64, 64, 128];
      let inC = 3 + 3; // xyz + relative coords (rough)
      let total = 0;
      for (const outC of mlp) {
        total += inC * outC + outC; // 1x1 conv + bias
        inC = outC;
      }
      return total;
    }
    case 'sparseConv3d': {
      const inC = num(p.inChannels, 32);
      const outC = num(p.outChannels, 64);
      const k = num(p.kernelSize, 3);
      return inC > 0 && outC > 0 ? inC * outC * k * k * k + outC : 0;
    }
    case 'nerfPositionalEncoding':
      // fixed Fourier basis: no learnable params
      return 0;
    case 'dividedSpaceTimeAttention': {
      const d = num(p.embedDim, 768);
      // two attention blocks (space + time), each with QKVO projections
      return d > 0 ? 2 * (4 * d * d) : 0;
    }
    case 'tubeletEmbed': {
      // Conv3d(inChans, embedDim, kernel=tubelet, stride=tubelet) + bias
      const D = num(p.embedDim, 768);
      const t = Array.isArray(p.tubeletSize) ? (p.tubeletSize as number[]).map((x) => num(x, 1)) : [2, 16, 16];
      const inC = num(p.inChans ?? p.inChannels, 3);
      const kvol = (t[0] || 1) * (t[1] || 1) * (t[2] || 1);
      return D > 0 ? inC * D * kvol + D : 0;
    }

    // ── Non-LLM coverage (audio / SSM / vision / diffusion) ──────────────────
    case 'conformerBlock': {
      // 2 half-step FFNs + MHSA + conv module (pointwise↑ + depthwise + pointwise↓).
      // Builders may pass an absolute ffDim OR a ratio ffMult — accept either.
      const d = num(p.dModel ?? p.embedDim ?? p.hiddenDim, 256);
      const k = num(p.kernelSize, 31);
      if (d <= 0) return 0;
      const ff = p.ffDim != null ? num(p.ffDim, d * 4) : d * num(p.ffMult, 4);
      const ffn = 2 * (2 * d * ff);          // two FFN modules, 2 matrices each
      const mha = 4 * d * d;                  // Q/K/V/O
      const conv = 2 * d * d + d * k + d * d; // pointwise↑, depthwise, pointwise↓
      return ffn + mha + conv + 6 * d;        // + norm/bias terms
    }
    case 'mamba': {
      // SSM block: in_proj (d→2·d·expand), depthwise conv1d, x_proj/A, out_proj.
      const d = num(p.dModel ?? p.embedDim ?? p.hiddenDim, 256);
      const e = num(p.expand, 2);
      const dState = num(p.dState, 16);
      const dConv = num(p.dConv, 4);
      if (d <= 0) return 0;
      const di = d * e;
      // The mixer exactly, when the config's dt_rank is on the node (Jamba,
      // MambaForCausalLM): in_proj, conv1d (+ bias), x_proj to dt_rank + 2·d_state,
      // dt_proj (dt_rank → d_inner, with bias), A_log, D, out_proj.
      const dtRank = num(p.dtRank);
      if (dtRank > 0) {
        const pb = p.projBias === true;
        return d * 2 * di + (pb ? 2 * di : 0)
          + di * dConv + (p.convBias === false ? 0 : di)
          + di * (dtRank + 2 * dState)
          + dtRank * di + di
          + di * dState + di
          + di * d + (pb ? d : 0);
      }
      return d * (2 * di) + di * dConv + di * (2 * dState) + di * dState + di * d;
    }
    case 'relativePositionBias': {
      // Learned bias table: numBuckets entries per head.
      const h = num(p.numHeads, 8);
      const b = num(p.numBuckets, 32);
      return h * b;
    }
    case 'fpn': {
      // 1×1 lateral per input level + a 3×3 output conv per level (all → outChannels).
      const outC = num(p.outChannels, 256);
      const ins = Array.isArray(p.inChannels)
        ? (p.inChannels as any[]).map((x) => num(x))
        : [num(p.inChannels, outC)];
      if (outC <= 0) return 0;
      let total = 0;
      for (const inC of ins) total += inC * outC + outC;       // lateral 1×1
      total += ins.length * (outC * outC * 9 + outC);          // output 3×3
      return total;
    }
    case 'timeEmbedding': {
      // Sinusoidal (param-free) + a 2-layer MLP at the model width.
      const d = num(p.dim ?? p.embedDim ?? p.hiddenDim, 256);
      return d > 0 ? 2 * d * d + 2 * d : 0;
    }
    case 'lmHead': {
      // Output projection to vocabulary (counted separately from tied embeddings).
      // Modern LMs project WITHOUT a vocab bias (GPT-2, LLaMA, T5, ...), so no
      // +V term unless the graph explicitly opts in with bias: true.
      const V = num(p.vocabSize ?? p.numEmbeddings);
      const d = num(p.inFeatures ?? p.hiddenSize ?? p.embedDim ?? lastDim);
      const bias = p.bias === true ? V : 0;
      return V > 0 && d > 0 ? d * V + bias : 0;
    }
    case 'adaIN': {
      // Affine scale + shift over the feature channels.
      const f = num(p.numFeatures ?? p.embedDim ?? lastDim);
      return f > 0 ? 2 * f : 0;
    }

    // ── No learnable params ──────────────────────────────────────────────────
    default:
      return 0;
  }
}

/**
 * Format a parameter count with K / M / B suffixes.
 * Returns "—" for zero, "?" for invalid.
 */
export function fmtParams(n: number): string {
  if (!isFinite(n) || isNaN(n)) return '?';
  if (n === 0) return ', ';
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return n.toString();
}
