/**
 * Block Library — macro building blocks for ML architectures.
 * Each block drops as a collapsed ComponentGroup containing pre-wired layers.
 * Think Minecraft: individual bricks (layers) + larger structures (blocks).
 */

import type { MLComponent, ComponentConnection, ComponentType } from '@/types';
import { BLOCK_CATEGORY_COLOR } from './categoryColors';
import type { BlockSpecNode, BlockSpecEdge } from './blockSpec';
import { BLOCK_UNITS } from './blockUnits';

// ── Types ──────────────────────────────────────────────────────────────────────

export interface BlockDef {
  id: string;
  name: string;
  icon: string;
  /** Technical "what's inside" — kept for reference / search; not shown in UI. */
  description: string;
  /**
   * Plain-language one-liner: what it is, when to pick it, where it's used.
   * Shown inline in the palette and in the hover preview card.
   */
  whenToUse?: string;
  category: BlockCategory;
  color: string;
  // Must equal the number of components buildBlockUnit() actually wires for this
  // block (single unit, repeat=1). buildBlockUnit is the source of truth; this is
  // a display mirror pinned to it by blockLibrary.test.ts, so the two can't drift.
  layerCount: number;
  tags?: string[];
  pairsWith?: string[];
  evolvesTo?: string;
  /** True when this block is meaningfully stacked N times (e.g. a transformer layer). */
  repeatable?: boolean;
  /** Default repeat count shown in the palette stepper. Defaults to 1 when omitted. */
  defaultRepeat?: number;
}

export type BlockCategory = 'general' | 'cv' | 'transformer' | 'sequence' | 'compound' | 'graph' | 'generative' | 'rl' | 'multimodal';

export interface BlockInstance {
  components: Omit<MLComponent, 'inputShape' | 'outputShape' | 'tensorValue'>[];
  connections: ComponentConnection[];
  groupMeta: { name: string; color: string };
}

// ── Category metadata ──────────────────────────────────────────────────────────

// Plain text — the palette renders a coloured category dot and a glyph next to
// these, so an emoji prefix here would be redundant and visually inconsistent.
export const BLOCK_CATEGORY_LABELS: Record<BlockCategory, string> = {
  general:     'General',
  cv:          'Conv Blocks',
  transformer: 'Transformer',
  sequence:    'Sequence',
  compound:    'Compound',
  graph:       'Graph ML',
  generative:  'Generative',
  rl:          'Reinforcement Learning',
  multimodal:  'Multimodal',
};

// Violet-family block accents live in the shared brand palette so blocks and
// layers read as one system. See utils/categoryColors.ts.
export const BLOCK_CATEGORY_COLORS: Record<BlockCategory, string> =
  BLOCK_CATEGORY_COLOR as Record<BlockCategory, string>;

// ── Registry ───────────────────────────────────────────────────────────────────

export const blockRegistry: BlockDef[] = [
  // ── General ──
  {
    id: 'linear-regression',
    name: 'Linear Regression',
    icon: '📈',
    description: 'Input → Linear → Output. Predicts a continuous value.',
    whenToUse: 'Predict a number (price, age, score) from numeric features. Simplest baseline for tabular regression, try first before reaching for trees or deep nets.',
    category: 'general',
    color: '#7c5cff',
    layerCount: 3,
    tags: ['regression', 'simple', 'tabular'],
  },
  {
    id: 'logistic-regression',
    name: 'Logistic Regression',
    icon: '🔀',
    description: 'Input → Linear → Sigmoid → Output. Binary classification baseline.',
    whenToUse: 'Predict yes/no from numeric features (spam, churn, click). Simplest binary classifier: strong baseline before reaching for XGBoost or neural nets.',
    category: 'general',
    color: '#7c5cff',
    layerCount: 4,
    tags: ['classification', 'binary', 'simple'],
  },
  {
    id: 'mlp',
    name: 'MLP (3-layer)',
    icon: '🧠',
    description: 'Fully connected: Input → Linear(256) → ReLU → Dropout → Linear(128) → ReLU → Linear → Output.',
    whenToUse: 'General-purpose tabular classifier or regressor. Pick when features are already meaningful numbers (no images / text), Kaggle tabular comps, fraud detection, simple predictors.',
    category: 'general',
    color: '#7c5cff',
    layerCount: 8,
    tags: ['mlp', 'fully connected', 'tabular', 'classification'],
  },
  {
    id: 'softmax-classifier',
    name: 'Softmax Classifier',
    icon: '🎯',
    description: 'Linear head → Softmax for multi-class output.',
    whenToUse: 'Standard multi-class output head. Drop on the end of any classifier (CNN, transformer, MLP) when picking 1-of-N classes, image labels, language classes, intent.',
    category: 'general',
    color: '#7c5cff',
    layerCount: 3,
    tags: ['classification', 'multiclass', 'head'],
  },

  // ── CV Blocks ──
  {
    id: 'conv-bn-relu',
    name: 'ConvBNReLU',
    icon: '🟥',
    description: 'Conv2d → BatchNorm → ReLU. The atomic CV building block.',
    whenToUse: 'The default CNN building block. Stack 5-20 of these to build any image classifier, ResNet, VGG, DarkNet, EfficientNet all start here.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 3,
    tags: ['conv', 'backbone', 'basic'],
    pairsWith: ['resnet-block', 'inception-module', 'se-block'],
    evolvesTo: 'resnet-block',
  },
  {
    id: 'resnet-block',
    name: 'ResNet Block',
    icon: '🔄',
    description: 'Two ConvBNReLU + skip connection Add → ReLU. Residual learning.',
    whenToUse: 'The standard CNN block once your network is more than ~10 layers deep. Skip connection lets you train much deeper without vanishing gradients, ResNet-18/34, detection backbones.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 7,
    tags: ['residual', 'skip connection', 'resnet'],
    pairsWith: ['conv-bn-relu', 'bottleneck-block', 'se-block'],
    evolvesTo: 'bottleneck-block',
  },
  {
    id: 'bottleneck-block',
    name: 'Bottleneck Block',
    icon: '⏳',
    description: 'Conv1×1 → Conv3×3 → Conv1×1 + skip. Used in ResNet-50+.',
    whenToUse: 'Cheaper ResNet block for very deep nets (50+ layers). The 1×1 squeeze-and-expand cuts compute ~4×, used in ResNet-50/101/152, ResNeXt.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 9,
    tags: ['bottleneck', 'resnet50', 'efficient'],
    pairsWith: ['resnet-block', 'se-block'],
  },
  {
    id: 'inception-module',
    name: 'Inception Module',
    icon: '🌟',
    description: '4 parallel conv paths (1×1, 1→3, 1→5, pool→1) → Concat.',
    whenToUse: 'Capture image features at multiple scales in parallel. Used in GoogLeNet / Inception v1, v4, heavier than ResNet, mostly historical interest now.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 8,
    tags: ['inception', 'googlenet', 'parallel', 'multi-scale'],
    pairsWith: ['resnet-block', 'se-block'],
  },
  {
    id: 'depthwise-sep-block',
    name: 'Depthwise Sep Block',
    icon: '⚡',
    description: 'DepthwiseConv → BN → ReLU → PointwiseConv → BN → ReLU. MobileNet building block.',
    whenToUse: 'Drop-in replacement for ConvBNReLU on mobile / edge. ~9× cheaper FLOPs at similar accuracy, MobileNet, Xception.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 6,
    tags: ['mobilenet', 'efficient', 'depthwise', 'lightweight'],
  },

  // ── Transformer ──
  {
    id: 'attention-block',
    name: 'Attention Block',
    icon: '👁️',
    description: 'Pre-norm: LayerNorm → MultiHeadAttention → residual Add.',
    whenToUse: 'The attention sublayer of a transformer (norm + MHA + residual). Pick when you want to roll your own transformer, most users want the pre-made Transformer Layer instead.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 3,
    tags: ['attention', 'mha', 'self-attention'],
    pairsWith: ['ffn-block', 'transformer-layer', 'cross-attention-block'],
    evolvesTo: 'transformer-layer',
  },
  {
    id: 'ffn-block',
    name: 'FFN Block',
    icon: '⚙️',
    description: 'Pre-norm: LayerNorm → FeedForward (2-layer MLP) → residual Add.',
    whenToUse: 'The feed-forward sublayer of a transformer. Pair with an Attention Block to build a transformer layer manually, usually you want the pre-made Transformer Layer block.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 3,
    tags: ['feedforward', 'mlp', 'transformer'],
    pairsWith: ['attention-block', 'transformer-layer'],
    evolvesTo: 'transformer-layer',
  },
  {
    id: 'transformer-layer',
    name: 'Transformer Layer',
    icon: '🔮',
    description: 'Full encoder layer: Attention Block + FFN Block with pre-norm residuals.',
    whenToUse: 'The standard transformer building block. Stack 6-24 of these for BERT-style encoders, ViT, or any seq-to-seq encoder.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 6,
    tags: ['encoder', 'bert', 'gpt', 'full layer'],
    pairsWith: ['attention-block', 'ffn-block', 'cross-attention-block'],
  },
  {
    id: 'cross-attention-block',
    name: 'Cross-Attention Block',
    icon: '🔗',
    description: 'LayerNorm → Cross-MHA (Q from decoder, K/V from encoder) → Add. Decoder building block.',
    whenToUse: 'Decoder-side attention that looks at encoder outputs. Use in seq2seq decoders: T5, BART, machine translation, image captioning.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 3,
    tags: ['cross attention', 'decoder', 'seq2seq', 't5', 'bart'],
  },

  // ── Sequence ──
  {
    id: 'lstm-encoder',
    name: 'LSTM Encoder',
    icon: '📜',
    description: 'Embedding → LSTM → Linear projection. Sequence encoding block.',
    whenToUse: 'Turn a token sequence into a context vector. Pick for short-to-medium sequences when transformers are overkill, text classification, simple NER, sentiment.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 3,
    tags: ['lstm', 'rnn', 'sequence', 'nlp'],
    pairsWith: ['bilstm-encoder', 'attention-block'],
    evolvesTo: 'bilstm-encoder',
  },
  {
    id: 'bilstm-encoder',
    name: 'BiLSTM Encoder',
    icon: '↔️',
    description: 'Embedding → Bidirectional LSTM → Linear. Reads sequence both ways.',
    whenToUse: 'Like LSTM Encoder but reads the sequence forward AND backward. Pick when the whole sequence is available (not autoregressive), tagging, NER, ELMo-style models.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 3,
    tags: ['bilstm', 'bidirectional', 'elmo', 'sequence'],
    pairsWith: ['lstm-encoder', 'attention-block'],
  },

  // ── Compound ──
  {
    id: 'two-tower',
    name: 'Two Tower Model',
    icon: '🏰',
    description: 'User tower + Item tower (each: Embedding → Linear → ReLU) → dot-product score. Retrieval/recommendation.',
    whenToUse: 'User tower + item tower → dot-product score. The recommendation / retrieval workhorse, YouTube, Spotify, ad ranking, search re-ranking.',
    category: 'compound',
    color: '#f59e0b',
    layerCount: 9,
    tags: ['recommendation', 'retrieval', 'two tower', 'embedding'],
    pairsWith: ['softmax-classifier', 'mlp'],
  },
  {
    id: 'autoencoder',
    name: 'Autoencoder',
    icon: '🔁',
    description: 'Encoder (Linear → ReLU → Linear) → bottleneck → Decoder (Linear → ReLU → Linear → Sigmoid).',
    whenToUse: 'Compress input through a bottleneck and reconstruct it. Use for unsupervised feature learning, denoising, and anomaly detection.',
    category: 'compound',
    color: '#f59e0b',
    layerCount: 8,
    tags: ['autoencoder', 'unsupervised', 'reconstruction', 'latent'],
  },
  {
    id: 'vae-encoder',
    name: 'VAE Encoder',
    icon: '🎲',
    description: 'Shared encoder → μ head + σ head (reparameterization). Variational bottleneck.',
    whenToUse: 'Encoder half of a VAE: outputs a probability distribution (μ, σ) instead of a vector. Use for generative modeling and structured latent spaces.',
    category: 'compound',
    color: '#f59e0b',
    layerCount: 5,
    tags: ['vae', 'variational', 'latent', 'generative'],
    pairsWith: ['mlp', 'softmax-classifier'],
  },

  // ── CV (new) ──
  {
    id: 'se-block',
    name: 'SE Block',
    icon: '🔍',
    description: 'Squeeze-and-Excitation: GlobalAvgPool → FC → ReLU → FC → Sigmoid → channel-wise scale. Used in SENet, EfficientNet.',
    whenToUse: 'Tiny channel-attention add-on for any CNN. Slot inside a ResNet / MobileNet block for ~1% accuracy boost at near-zero cost, used in SENet, EfficientNet.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 6,
    tags: ['squeeze excitation', 'channel attention', 'senet', 'efficientnet'],
  },
  {
    id: 'mbconv-block',
    name: 'MBConv Block',
    icon: '📱',
    description: 'Inverted residual: Conv1×1(expand) → BN → ReLU6 → DepthwiseConv → BN → ReLU6 → Conv1×1(project) → BN + skip. MobileNetV2 / EfficientNet.',
    whenToUse: 'The MobileNetV2 / EfficientNet building block. Pick when you need MobileNet-class efficiency, phones, edge devices, real-time inference.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 9,
    tags: ['mobilenet', 'efficientnet', 'inverted residual', 'mbconv', 'edge', 'mobile'],
  },
  {
    id: 'unet-skip-block',
    name: 'U-Net Skip Block',
    icon: '⬆️',
    description: 'Upsample → Concat with skip features → Conv → BN → ReLU → Conv → BN → ReLU. Decoder block for segmentation.',
    whenToUse: 'Decoder block for U-Net: upsamples and merges encoder skip features. Use for image segmentation, denoising, and diffusion U-Nets.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 8,
    tags: ['unet', 'segmentation', 'decoder', 'skip connection', 'upsampling'],
  },

  // ── Transformer (new) ──
  {
    id: 'causal-attention-block',
    name: 'Causal Attn Block',
    icon: '🔒',
    description: 'GPT-style: LayerNorm → Masked MHA → Add. Autoregressive: each token only attends to past tokens.',
    whenToUse: 'Attention sublayer for autoregressive language models. Each token only attends to past tokens, GPT, LLaMA, any text generator.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 3,
    tags: ['causal', 'gpt', 'autoregressive', 'masked attention', 'llm', 'decoder'],
  },
  {
    id: 'gqa-block',
    name: 'GQA Block',
    icon: '👥',
    description: 'Grouped Query Attention: fewer KV heads than Q heads. Used in LLaMA 3, Mistral, Qwen. Faster inference, same quality.',
    whenToUse: 'Modern decoder-LLM attention with fewer KV heads than Q heads. Cuts inference memory ~4× at the same quality, LLaMA 2/3, Mistral, Qwen.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 3,
    tags: ['gqa', 'grouped query', 'llama', 'mistral', 'qwen', 'efficient attention'],
  },
  {
    id: 'moe-block',
    name: 'MoE Block',
    icon: '🧪',
    description: 'Mixture of Experts: Router (Top-k gating) → Expert FFNs → Weighted sum. Used in GPT-4, Mixtral, DeepSeek.',
    whenToUse: 'Sparse FFN replacement: route each token to a few experts out of many. Pick when you want huge model capacity at fixed inference cost, Mixtral, GPT-4, DeepSeek.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 7,
    tags: ['mixture of experts', 'moe', 'gpt4', 'mixtral', 'deepseek', 'sparse'],
    pairsWith: ['transformer-layer', 'attention-block'],
  },

  // ── General (new) ──
  {
    id: 'lora-block',
    name: 'LoRA Adapter',
    icon: '🔧',
    description: 'Low-Rank Adaptation: parallel Linear(down, r=8) → Linear(up) added to frozen weight. Standard PEFT fine-tuning block.',
    whenToUse: 'Cheap fine-tuning adapter: train two tiny matrices instead of full weights. Pick whenever fine-tuning a large pretrained model on a small dataset (LLMs, diffusion).',
    category: 'general',
    color: '#7c5cff',
    layerCount: 3,
    tags: ['lora', 'fine-tuning', 'peft', 'adapter', 'low-rank', 'efficient'],
  },

  // ── Sequence (new) ──
  {
    id: 'conformer-block',
    name: 'Conformer Block',
    icon: '🎙️',
    description: 'Feed-Forward → Multi-Head Attention → Conv Module (DepthwiseConv1d) → Feed-Forward → LayerNorm. Used in Whisper, Conformer ASR.',
    whenToUse: 'Transformer + 1D conv hybrid for audio sequences. Pick for speech recognition / audio understanding, Whisper, ESPnet, voice assistants.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 10,
    tags: ['conformer', 'speech', 'audio', 'asr', 'whisper', 'conv-attention'],
  },

  // ── Graph ──
  {
    id: 'gcn-block',
    name: 'GCN Block',
    icon: '🕸️',
    description: 'Graph Convolutional Network: GraphConv → BatchNorm → ReLU → Dropout. Aggregates neighborhood features.',
    whenToUse: 'The vanilla graph neural network layer. Stack for node classification on small-to-medium graphs, citation networks, molecules, social graphs.',
    category: 'graph',
    color: '#3498db',
    layerCount: 4,
    tags: ['gcn', 'graph conv', 'graph neural network', 'gnn'],
    pairsWith: ['gat-block', 'gcn-block'],
    evolvesTo: 'gat-block',
  },
  {
    id: 'gat-block',
    name: 'GAT Block',
    icon: '📡',
    description: 'Graph Attention Network: GraphAttention → BatchNorm → ReLU → Dropout. Attentional neighborhood aggregation.',
    whenToUse: 'GCN with learned attention weights per neighbor. Pick when edges have varying importance or graphs are heterogeneous, recommendation, knowledge graphs.',
    category: 'graph',
    color: '#3498db',
    layerCount: 4,
    tags: ['gat', 'graph attention', 'gnn', 'heterogeneous'],
    pairsWith: ['gcn-block', 'gat-block'],
  },

  // ── CV (more) ──
  {
    id: 'convnext-block',
    name: 'ConvNeXt Block',
    icon: '🔷',
    description: 'Depthwise Conv7×7 → LN → Linear(expand) → GELU → Linear(contract) + skip. Modern ConvNet baseline.',
    whenToUse: 'Modern ConvNet block that matches transformer accuracy with pure convolution. Pick over ResNet for new image classifiers, ConvNeXt, ConvNeXt-V2.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 6,
    tags: ['convnext', 'modern', 'depthwise', 'inverted bottleneck'],
    pairsWith: ['resnet-block', 'mbconv-block'],
  },
  {
    id: 'cbam-block',
    name: 'CBAM Block',
    icon: '🎯',
    description: 'Channel Attention (AvgPool + MaxPool → FC → FC → Sigmoid) → Spatial Attention → scale. Dual-branch attention.',
    whenToUse: 'SE Block on steroids: channel + spatial attention. Slightly more accurate than SE Block at slightly more cost, drop into any CNN backbone.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 9,
    tags: ['cbam', 'channel attention', 'spatial attention', 'efficientnet'],
    pairsWith: ['se-block', 'resnet-block'],
  },

  // ── Transformer (more) ──
  {
    id: 'rope-attention-block',
    name: 'RoPE Attention Block',
    icon: '🌀',
    description: 'RMSNorm → RoPE positional encoding → GQA → Add. LLaMA / Mistral attention sublayer.',
    whenToUse: 'The attention sublayer used in modern open-weight LLMs. Pick when building LLaMA / Mistral / Qwen-style models.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 4,
    tags: ['rope', 'llama', 'mistral', 'rotary', 'gqa', 'llm'],
    pairsWith: ['swiglu-ffn-block', 'transformer-layer'],
  },
  {
    id: 'swiglu-ffn-block',
    name: 'SwiGLU FFN Block',
    icon: '⚡',
    description: 'RMSNorm → SwiGLU (gate × activation) → Add. LLaMA / PaLM FFN sublayer.',
    whenToUse: 'The FFN sublayer used in modern open-weight LLMs. Pair with RoPE Attention Block to build LLaMA / Mistral-style transformers.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 3,
    tags: ['swiglu', 'llama', 'palm', 'llm', 'gated mlp'],
    pairsWith: ['rope-attention-block'],
  },
  {
    id: 'vit-block',
    name: 'ViT Block',
    icon: '🔲',
    description: 'Patch Embed → Positional Encoding → Transformer Layer → MLP Head. Vision Transformer core.',
    whenToUse: 'Treat an image as a sequence of patches and run a transformer over them. Pick for large-data image classification or as a multimodal backbone, ViT, DINO, CLIP image tower.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 8,
    tags: ['vit', 'vision transformer', 'patch', 'image classification'],
    pairsWith: ['transformer-layer', 'attention-block'],
    evolvesTo: 'transformer-layer',
  },

  // ── Sequence (more) ──
  {
    id: 'gru-encoder',
    name: 'GRU Encoder',
    icon: '🔀',
    description: 'Embedding → GRU → Linear projection. Lighter alternative to LSTM encoder.',
    whenToUse: 'Lighter alternative to LSTM Encoder. Pick when you want LSTM-quality sequence modeling with ~25% fewer parameters, sequence tagging, simple NLP.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 3,
    tags: ['gru', 'rnn', 'sequence', 'nlp', 'efficient'],
    pairsWith: ['lstm-encoder', 'attention-block'],
  },
  {
    id: 'mamba-block',
    name: 'Mamba Block',
    icon: '🐍',
    description: 'RMSNorm → SSM (linear recurrence + selective scan) → Add. State space model for long sequences.',
    whenToUse: 'Linear-time alternative to attention for very long sequences. Pick when context length is the bottleneck, long-document modeling, DNA, audio.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 5,
    tags: ['mamba', 'ssm', 'state space', 'linear attention', 'efficient'],
    pairsWith: ['conformer-block', 'transformer-layer'],
  },

  // ── Compound (more) ──
  {
    id: 'contrastive-head',
    name: 'Contrastive Head',
    icon: '🔗',
    description: 'Linear → BatchNorm → ReLU → Linear → L2-normalize. Projection head for SimCLR / MoCo / CLIP.',
    whenToUse: 'Projection head used in self-supervised learning. Plug onto any encoder for SimCLR, MoCo, or CLIP-style contrastive pretraining.',
    category: 'compound',
    color: '#f59e0b',
    layerCount: 5,
    tags: ['simclr', 'contrastive', 'self-supervised', 'clip', 'projection head'],
    pairsWith: ['mlp', 'autoencoder'],
  },

  // ── Transformer (P0 additions) ──
  {
    id: 'decoder-layer',
    name: 'Decoder Layer',
    icon: '🔓',
    description: 'Full decoder: LayerNorm → Causal Self-Attn → Add → LayerNorm → Cross-Attn → Add → LayerNorm → FFN → Add. T5/BART/translation.',
    whenToUse: 'Full transformer decoder layer (causal self-attn + cross-attn + FFN). Use for seq2seq decoders: T5, BART, machine translation, summarization.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 9,
    tags: ['decoder', 't5', 'bart', 'cross-attention', 'seq2seq', 'translation'],
    pairsWith: ['transformer-layer', 'cross-attention-block'],
  },

  // ── CV (P1 additions) ──
  {
    id: 'densenet-block',
    name: 'DenseNet Block',
    icon: '🕸️',
    description: 'Dense connectivity: each layer receives all preceding feature maps via concat. Strong gradient flow. Widely used in medical imaging.',
    whenToUse: 'Each layer sees ALL previous feature maps via concat. Strong gradient flow with fewer params than ResNet, popular in medical imaging.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 8,
    tags: ['densenet', 'dense connection', 'concat', 'medical imaging'],
  },

  // ── Sequence (P1 additions) ──
  {
    id: 'tcn-block',
    name: 'TCN Block',
    icon: '📡',
    description: 'Temporal Conv Network: two dilated Conv1D + dropout + residual. Causal, parallelizable. Strong baseline for time series.',
    whenToUse: 'Causal dilated 1D conv block. Strong baseline for time series and sequence modeling, often competitive with LSTMs at lower latency.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 9,
    tags: ['tcn', 'temporal', 'dilated conv', 'time series', 'causal'],
  },

  // ── Compound (P2 additions) ──
  {
    id: 'siamese-block',
    name: 'Siamese Network',
    icon: '👯',
    description: 'Twin encoders (shared weights) process two inputs → distance metric. Face recognition, similarity learning, few-shot.',
    whenToUse: 'Twin encoders sharing weights for comparing two inputs. Use for face recognition, signature verification, similarity learning, few-shot tasks.',
    category: 'compound',
    color: '#f59e0b',
    layerCount: 8,
    tags: ['siamese', 'similarity', 'face recognition', 'contrastive', 'metric learning'],
    pairsWith: ['contrastive-head', 'mlp'],
  },

  // ── Graph (P2 additions) ──
  {
    id: 'graph-readout',
    name: 'Graph Readout',
    icon: '🌐',
    description: 'Graph classification head: GraphConv → ReLU → global mean pool → Linear → Output. Lifts node-level GNN to graph-level predictions.',
    whenToUse: 'Pool node features to a single graph vector + classifier head. Use as the final block in any graph-level model, molecule property prediction, graph classification.',
    category: 'graph',
    color: '#3498db',
    layerCount: 5,
    tags: ['graph classification', 'global pool', 'readout', 'gnn'],
    pairsWith: ['gcn-block', 'gat-block'],
  },

  // ── Generative ──
  {
    id: 'diffusion-block',
    name: 'Diffusion Block',
    icon: '🌀',
    description: 'Time-conditioned ResNet block: time emb projection → Conv → GroupNorm → SiLU → Conv + skip. Core UNet unit for DDPM/DDIM.',
    whenToUse: 'Time-conditioned ResNet block for diffusion models. The core unit of any DDPM / DDIM U-Net, Stable Diffusion, Imagen.',
    category: 'generative',
    color: '#7c5cff',
    layerCount: 9,
    tags: ['diffusion', 'ddpm', 'ddim', 'unet', 'stable diffusion', 'generative', 'time embedding'],
    pairsWith: ['se-block', 'unet-skip-block'],
  },
  {
    id: 'gan-generator-block',
    name: 'GAN Generator Block',
    icon: '🎨',
    description: 'ConvTranspose → BN → ReLU upsampling block. Stacks to build full generator.',
    whenToUse: 'Upsampling block for GAN generators. Stack 4-6 to build a DCGAN-style generator, small image generation, learning GANs.',
    category: 'generative',
    color: '#7c5cff',
    layerCount: 3,
    tags: ['gan', 'generator', 'generative', 'dcgan', 'upsampling'],
  },
  {
    id: 'gan-discriminator-block',
    name: 'GAN Discriminator Block',
    icon: '🔎',
    description: 'Conv → InstanceNorm → LeakyReLU downsampling block. Stacks to build discriminator / critic.',
    whenToUse: 'Downsampling block for GAN critics. Stack 4-6 to build a DCGAN-style discriminator.',
    category: 'generative',
    color: '#7c5cff',
    layerCount: 3,
    tags: ['gan', 'discriminator', 'critic', 'dcgan', 'downsampling'],
  },
  {
    id: 'dit-block',
    name: 'DiT Block',
    icon: '✨',
    description: 'Diffusion Transformer: AdaLN-Zero → Self-Attn → Add → AdaLN → FFN → Add. Used in SD3, DiT, Sora: the transformer alternative to UNet.',
    whenToUse: 'Transformer-based diffusion block (replaces UNet). Pick for modern image / video generation, Stable Diffusion 3, Sora, PixArt.',
    category: 'generative',
    color: '#7c5cff',
    layerCount: 6,
    tags: ['dit', 'diffusion transformer', 'stable diffusion 3', 'sora', 'adaLN', 'generative'],
    pairsWith: ['diffusion-block', 'transformer-layer'],
  },
  {
    id: 'vqvae-block',
    name: 'VQ-VAE Block',
    icon: '🎲',
    description: 'Vector Quantization: encoder → nearest codebook lookup (straight-through estimator) → decoder. DALL-E, VQGAN, AudioCodec.',
    whenToUse: 'Quantize continuous features into discrete codebook tokens. Use to turn images / audio into token sequences for autoregressive models, DALL-E, VQGAN, AudioLM.',
    category: 'generative',
    color: '#7c5cff',
    layerCount: 4,
    tags: ['vqvae', 'vector quantization', 'codebook', 'dalle', 'vqgan', 'discrete'],
    pairsWith: ['vae-encoder', 'autoencoder'],
  },
  // ── RL ──
  {
    id: 'actor-critic-block',
    name: 'Actor-Critic Block',
    icon: '🎮',
    description: 'Shared encoder → parallel Actor Linear head + Critic Linear head. Core of A2C, PPO, SAC policy networks.',
    whenToUse: 'Shared encoder + policy head + value head. The standard architecture for A2C / PPO / SAC RL agents.',
    category: 'rl',
    color: '#f97316',
    layerCount: 6,
    tags: ['rl', 'actor-critic', 'ppo', 'a2c', 'policy', 'value'],
    pairsWith: ['dqn-block'],
  },
  {
    id: 'dqn-block',
    name: 'DQN Block',
    icon: '🕹️',
    description: 'Conv feature extractor → Flatten → FC → Q-value head. Deep Q-Network for discrete action spaces.',
    whenToUse: 'Conv encoder + Q-value head for image-based RL. The classic Atari-playing agent architecture, discrete-action environments.',
    category: 'rl',
    color: '#f97316',
    layerCount: 7,
    tags: ['rl', 'dqn', 'q-learning', 'atari', 'discrete actions'],
    pairsWith: ['actor-critic-block'],
  },
  // ── Multimodal ──
  {
    id: 'clip-block',
    name: 'CLIP Block',
    icon: '🌐',
    description: 'Image tower (Conv + AvgPool) + Text tower (Embedding + Attn) + contrastive projection heads. Foundation of vision-language models.',
    whenToUse: 'Mini CLIP: image tower + text tower + contrastive heads. Pick to build image-text retrieval, zero-shot classifiers, or VLM backbones.',
    category: 'multimodal',
    color: '#7c5cff',
    layerCount: 10,
    tags: ['clip', 'contrastive', 'vision-language', 'zero-shot', 'image-text', 'openai'],
    pairsWith: ['cross-modal-fusion', 'contrastive-head'],
  },
  {
    id: 'cross-modal-fusion',
    name: 'Cross-Modal Fusion',
    icon: '🔗',
    description: 'CrossModalAttention → Fusion → Projection. Fuses visual and textual features for VQA, captioning, and multimodal retrieval.',
    whenToUse: 'Fuse vision + text features with cross-attention. Use as the merger in VLMs: VQA, image captioning, multimodal retrieval.',
    category: 'multimodal',
    color: '#7c5cff',
    layerCount: 3,
    tags: ['multimodal', 'fusion', 'vqa', 'cross-attention', 'vlm'],
    pairsWith: ['clip-block', 'transformer-layer'],
  },
  // ── Transformer extras ──
  {
    id: 'swin-block',
    name: 'Swin Block',
    icon: '🪟',
    description: 'Window Attention → LayerNorm → FFN with residuals. Shifted-window hierarchical ViT used in Swin Transformer, detection, segmentation.',
    whenToUse: 'Window-attention vision transformer block. Pick over ViT for detection / segmentation where high-res inputs matter, Swin Transformer.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 6,
    tags: ['swin', 'window attention', 'hierarchical', 'vision transformer', 'detection'],
    pairsWith: ['vit-block', 'fpn'],
    evolvesTo: 'vit-block',
  },
  // ── Sequence extras ──
  {
    id: 'wavenet-block',
    name: 'WaveNet Block',
    icon: '🌊',
    description: 'Dilated causal Conv1D → gated activation (tanh × sigmoid) → residual + skip. Stack to build WaveNet / WaveGlow audio generators.',
    whenToUse: 'Dilated causal Conv1D block for audio waveforms. Stack to build raw-audio generators, WaveNet, WaveGlow, neural vocoders.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 7,
    tags: ['wavenet', 'audio', 'dilated causal', 'generative audio', 'gated activation'],
    pairsWith: ['tcn-block', 'conformer-block'],
  },
  // ── Generative extras ──
  {
    id: 'stylegan-block',
    name: 'StyleGAN Block',
    icon: '🎨',
    description: 'AdaIN style modulation → Conv2D → noise injection (Add) → LeakyReLU. Core of StyleGAN2/3 synthesis network.',
    whenToUse: 'Style-modulated synthesis block with noise injection. The core unit of StyleGAN2 / 3: high-quality face / object generation.',
    category: 'generative',
    color: '#7c5cff',
    layerCount: 4,
    tags: ['stylegan', 'style transfer', 'adain', 'modulated conv', 'noise injection', 'generative'],
    pairsWith: ['gan-generator-block', 'vae-encoder'],
  },
  // ── Compound extras ──
  {
    id: 'encoder-decoder',
    name: 'Encoder-Decoder',
    icon: '↔️',
    description: 'Full seq2seq: Transformer encoder stack → Transformer decoder stack. Foundation of T5, BART, machine translation, summarization.',
    whenToUse: 'Full transformer encoder + decoder stack. The seq2seq foundation: T5, BART, machine translation, summarization.',
    category: 'compound',
    color: '#f59e0b',
    layerCount: 12,
    tags: ['encoder-decoder', 'seq2seq', 't5', 'bart', 'translation', 'summarization'],
    pairsWith: ['transformer-layer', 'decoder-layer'],
  },
  {
    id: 'u-net',
    name: 'U-Net (full)',
    icon: '🩻',
    description: 'Full UNet: encoder downsampling path → bottleneck → decoder upsampling path with skip connections. Image segmentation, diffusion U-Net.',
    whenToUse: 'Full encoder + decoder + skip connections. The go-to architecture for image segmentation and the backbone of every diffusion model.',
    category: 'compound',
    color: '#f59e0b',
    layerCount: 13,
    tags: ['unet', 'segmentation', 'medical', 'diffusion', 'skip connections'],
    pairsWith: ['unet-skip-block', 'diffusion-block'],
  },
  // ── Generative extras ──
  {
    id: 'vae-decoder',
    name: 'VAE Decoder',
    icon: '🔓',
    description: 'Mirror of VAE encoder: latent z → linear → ReLU → output reconstruction. Pairs with VAE Encoder for full VAE.',
    whenToUse: 'Latent z → reconstruction. Pair with VAE Encoder to build a full VAE for generation.',
    category: 'generative',
    color: '#7c5cff',
    layerCount: 4,
    tags: ['vae', 'decoder', 'generative', 'reconstruction'],
    pairsWith: ['vae-encoder'],
  },
  // ── Graph extras ──
  {
    id: 'graphsage-block',
    name: 'GraphSAGE Block',
    icon: '🕸️',
    description: 'GraphSAGE: neighbor sampling + aggregation → ReLU → Dropout. Inductive node embedding for large graphs.',
    whenToUse: 'Graph block that handles unseen nodes via neighbor sampling. Pick for production graph models on large / dynamic graphs, fraud detection, social networks.',
    category: 'graph',
    color: '#3498db',
    layerCount: 4,
    tags: ['graphsage', 'sage', 'inductive', 'graph', 'sampling'],
    pairsWith: ['gcn-block', 'gat-block'],
  },
  {
    id: 'gin-block',
    name: 'GIN Block',
    icon: '🕸️',
    description: 'Graph Isomorphism Network: sum aggregation → MLP → BatchNorm → ReLU. Maximally expressive GNN for graph classification.',
    whenToUse: 'Maximally expressive GNN for graph-level prediction. Pick for graph classification: molecular property prediction, OGB benchmarks.',
    category: 'graph',
    color: '#3498db',
    layerCount: 5,
    tags: ['gin', 'graph isomorphism', 'graph classification', 'expressive'],
    pairsWith: ['gcn-block', 'gat-block'],
  },
  // ── Transformer extras ──
  {
    id: 'adapter-block',
    name: 'Adapter Block',
    icon: '🔌',
    description: 'PEFT adapter: down-project → ReLU → up-project → residual. Inject into transformer layers for parameter-efficient fine-tuning.',
    whenToUse: 'Tiny bottleneck inserted into transformer layers for fine-tuning. Alternative to LoRA: Houlsby / Pfeiffer adapters, parameter-efficient tuning.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 4,
    tags: ['adapter', 'peft', 'fine-tuning', 'parameter-efficient', 'houlsby'],
    pairsWith: ['lora-block', 'transformer-layer'],
  },
  // ── CV extras ──
  {
    id: 'aspp-block',
    name: 'ASPP Block',
    icon: '🌐',
    description: 'Atrous Spatial Pyramid Pooling: parallel dilated convs at multiple rates → concat → 1×1 conv. DeepLab semantic segmentation.',
    whenToUse: 'Multi-rate dilated convs for capturing multi-scale context. Use in semantic segmentation models, DeepLab v2 / v3.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 6,
    tags: ['aspp', 'deeplab', 'semantic segmentation', 'dilated', 'atrous', 'multi-scale'],
    pairsWith: ['unet-skip-block', 'fpn'],
  },
  // ── Sequence extras ──
  {
    id: 'rwkv-block',
    name: 'RWKV Block',
    icon: '🌀',
    description: 'RWKV (Receptance-Weighted Key-Value): linear-time attention alternative with RNN-like inference. Time-mix + channel-mix.',
    whenToUse: 'Linear-attention sequence block with RNN-style inference. Pick when you want transformer quality with cheap streaming inference, RWKV LMs.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 6,
    tags: ['rwkv', 'linear attention', 'rnn-transformer', 'time-mix', 'channel-mix'],
    pairsWith: ['mamba-block', 'transformer-layer'],
  },
  // ── RL extras ──
  {
    id: 'ppo-block',
    name: 'PPO Block',
    icon: '🎯',
    description: 'PPO actor-critic with shared encoder, clipped policy head, and value head. Stable on-policy RL for continuous + discrete actions.',
    whenToUse: 'PPO actor-critic with clipped policy and value heads. The default RL architecture for Atari, MuJoCo, and OpenAI Five-style agents.',
    category: 'rl',
    color: '#f97316',
    layerCount: 7,
    tags: ['ppo', 'rl', 'on-policy', 'clipped objective', 'actor-critic', 'openai'],
    pairsWith: ['actor-critic-block'],
  },
  // ── CV (round 3) ──
  {
    id: 'shufflenet-block',
    name: 'ShuffleNet Block',
    icon: '🔀',
    description: 'Group conv → channel shuffle → depthwise conv → group conv → residual. Efficient mobile CNN with channel shuffling.',
    whenToUse: 'Even cheaper mobile CNN block via channel shuffling. Pick for very tight FLOP budgets, IoT, smartwatches, ARM-class CPUs.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 7,
    tags: ['shufflenet', 'mobile', 'channel shuffle', 'group conv', 'efficient'],
    pairsWith: ['mbconv-block', 'depthwise-sep-block'],
  },
  {
    id: 'res2net-block',
    name: 'Res2Net Block',
    icon: '🪜',
    description: 'Multi-scale residual block: split → hierarchical conv groups → concat → 1×1 conv. Captures features at multiple receptive fields.',
    whenToUse: 'Multi-scale residual block. Drop-in upgrade for ResNet that captures features at varied receptive fields, detection, fine-grained classification.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 7,
    tags: ['res2net', 'multi-scale', 'hierarchical', 'residual'],
    pairsWith: ['resnet-block', 'bottleneck-block'],
  },
  // ── Transformer (round 3) ──
  {
    id: 'perceiver-block',
    name: 'Perceiver Block',
    icon: '🔭',
    description: 'Latent array + cross-attention to byte input + self-attention on latents. DeepMind Perceiver: handles any modality with fixed compute.',
    whenToUse: 'Cross-attention to a fixed latent array, handles any input modality. Pick when input size varies wildly (audio, video, point cloud), Perceiver, Perceiver IO.',
    category: 'transformer',
    color: '#9b59b6',
    layerCount: 6,
    tags: ['perceiver', 'latent', 'cross-attention', 'deepmind', 'multimodal', 'general'],
    pairsWith: ['cross-attention-block', 'transformer-layer'],
  },
  // ── Sequence (round 3) ──
  {
    id: 's4-block',
    name: 'S4 Block',
    icon: '🌀',
    description: 'Structured State Space (S4): linear → SSM kernel → GLU → residual. Mamba\'s predecessor, O(N log N) sequence modeling.',
    whenToUse: 'Long-range state-space block (Mamba\'s predecessor). Use for very long sequences where attention is too expensive, Mamba is generally preferred today.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 5,
    tags: ['s4', 'state space', 'ssm', 'long range', 'mamba precursor'],
    pairsWith: ['mamba-block', 'rwkv-block'],
    evolvesTo: 'mamba-block',
  },
  // ── Generative (round 3) ──
  {
    id: 'flow-block',
    name: 'Normalizing Flow Block',
    icon: '🌊',
    description: 'Affine coupling layer: split → MLP scale-shift → element-wise transform → concat. Foundation of RealNVP, Glow, invertible generative models.',
    whenToUse: 'Invertible coupling layer for normalizing flows. Pick for exact-likelihood generative modeling, RealNVP, Glow.',
    category: 'generative',
    color: '#7c5cff',
    layerCount: 6,
    tags: ['flow', 'normalizing flow', 'realnvp', 'glow', 'invertible', 'generative'],
  },
  // ── Multimodal (round 3) ──
  {
    id: 'q-former-block',
    name: 'Q-Former Block',
    icon: '🧠',
    description: 'Learnable query tokens + cross-attention to image features + self-attention. BLIP-2 / Flamingo bridge between vision encoder and LLM.',
    whenToUse: 'Bridge between a frozen vision encoder and a frozen LLM. Pick to build small VLMs from existing models, BLIP-2, Flamingo, MiniGPT-4.',
    category: 'multimodal',
    color: '#7c5cff',
    layerCount: 5,
    tags: ['q-former', 'blip-2', 'flamingo', 'visual queries', 'multimodal', 'vlm'],
    pairsWith: ['clip-block', 'cross-modal-fusion'],
  },
  // ── Graph (round 3) ──
  {
    id: 'graph-transformer-block',
    name: 'Graph Transformer Block',
    icon: '🕸️',
    description: 'Nodes as tokens: positional encoding from Laplacian → multi-head self-attention → FFN. Modern GNN that scales beyond local message passing.',
    whenToUse: 'Treat graph nodes as tokens and run transformer attention. Pick for graphs where global context matters more than local message passing.',
    category: 'graph',
    color: '#3498db',
    layerCount: 6,
    tags: ['graph transformer', 'graphormer', 'self-attention', 'positional encoding', 'global'],
    pairsWith: ['gat-block', 'gin-block'],
  },
  // ── Compound (round 3) ──
  {
    id: 'bert-encoder-stack',
    name: 'BERT Encoder Stack',
    icon: '🏗️',
    description: 'Embedding + LearnedPosEmbed + 4× Transformer Layers. Mini BERT-style encoder: drop in for classification, NLU.',
    whenToUse: 'Pre-wired mini BERT (embedding + 4 transformer layers). Drop in as an NLP encoder: text classification, sentence embeddings, NLU.',
    category: 'compound',
    color: '#f59e0b',
    layerCount: 26,
    tags: ['bert', 'encoder stack', 'transformer', 'nlp', 'classification'],
    pairsWith: ['transformer-layer', 'encoder-decoder'],
  },
  // ── Time-series / 3D / Video (round 4) ──
  {
    id: 'patchtst-block',
    name: 'PatchTST Encoder',
    icon: '📈',
    description: 'RevIN + patch embedding + 2x channel-independent transformer encoder + LayerNorm. State-of-the-art long-horizon time-series forecasting.',
    whenToUse: 'Forecast long horizons from multivariate time series. Patches each series and runs a channel-independent transformer (strong on ETT, Weather, Traffic).',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 8,
    tags: ['time-series', 'forecasting', 'patchtst', 'revin', 'transformer', 'patching'],
    pairsWith: ['itransformer-block', 'transformer-layer'],
  },
  {
    id: 'itransformer-block',
    name: 'iTransformer Block',
    icon: '🔀',
    description: 'Variate-as-token: embed each variate as a token, then attention across variates plus a feed-forward. Inverted transformer for multivariate forecasting.',
    whenToUse: 'Multivariate forecasting where cross-variate correlations matter. Treats each variate (not each timestep) as a token, so attention learns variate relations.',
    category: 'sequence',
    color: '#65a30d',
    layerCount: 5,
    tags: ['time-series', 'forecasting', 'itransformer', 'multivariate', 'variate token'],
    pairsWith: ['patchtst-block', 'transformer-layer'],
  },
  {
    id: 'pointnet-sa-block',
    name: 'PointNet++ SA Block',
    icon: '🟢',
    description: 'Set Abstraction over local point neighborhoods followed by a shared MLP (linear + ReLU). Hierarchical point-cloud feature stage.',
    whenToUse: 'Build point-cloud encoders for 3D classification or segmentation. Stack several with growing radius to capture multi-scale geometry.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 5,
    tags: ['3d', 'point-cloud', 'pointnet', 'set abstraction', 'segmentation'],
    pairsWith: ['conv-bn-relu'],
  },
  {
    id: 'timesformer-block',
    name: 'TimeSformer Block',
    icon: '🎬',
    description: 'Tubelet embedding + divided space-time attention + feed-forward with LayerNorm. Factorized video transformer block.',
    whenToUse: 'Video understanding and action recognition. Divided space-time attention is far cheaper than joint attention on long clips.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 5,
    tags: ['video', 'timesformer', 'space-time attention', 'tubelet', 'action recognition'],
    pairsWith: ['vivit-block', 'transformer-layer'],
  },
  {
    id: 'vivit-block',
    name: 'ViViT Factorized Encoder',
    icon: '📽️',
    description: 'Tubelet embedding then a spatial transformer encoder followed by a temporal transformer encoder. Factorized video vision transformer.',
    whenToUse: 'Video classification with a clean spatial-then-temporal factorization. Pick when you want separate spatial and temporal encoders rather than divided attention.',
    category: 'cv',
    color: '#14b8a6',
    layerCount: 8,
    tags: ['video', 'vivit', 'factorized encoder', 'tubelet', 'spatio-temporal'],
    pairsWith: ['timesformer-block', 'transformer-layer'],
  },
];

// ── Repeatable blocks ──────────────────────────────────────────────────────────

/**
 * Blocks that are meaningfully stacked N times in series (a depth knob), mapped
 * to a sensible default depth. Compound / one-shot blocks (autoencoder, U-Net,
 * GAN generator, CLIP, ...) are intentionally absent: stacking them makes no sense.
 *
 * Applied to `blockRegistry` below so `repeatable` / `defaultRepeat` stay in one
 * place instead of scattered across ~30 block definitions.
 */
const REPEATABLE_DEFAULTS: Record<string, number> = {
  'transformer-layer':      6,
  'decoder-layer':          6,
  'attention-block':        4,
  'ffn-block':              4,
  'causal-attention-block': 6,
  'gqa-block':              6,
  'rope-attention-block':   6,
  'swiglu-ffn-block':       6,
  'vit-block':              6,
  'swin-block':             4,
  'conformer-block':        6,
  'mamba-block':            6,
  'rwkv-block':             6,
  'resnet-block':           4,
  'bottleneck-block':       4,
  'convnext-block':         4,
  'mbconv-block':           4,
  'densenet-block':         4,
  'lstm-encoder':           2,
  'gru-encoder':            2,
  'bilstm-encoder':         2,
  'tcn-block':              4,
  'gcn-block':              3,
  'gat-block':              3,
  'graphsage-block':        3,
  'gin-block':              3,
  'bert-encoder-stack':     2,
  'patchtst-block':         2,
  'itransformer-block':     3,
  'timesformer-block':      4,
  'vivit-block':            2,
};

for (const def of blockRegistry) {
  const d = REPEATABLE_DEFAULTS[def.id];
  if (d !== undefined) {
    def.repeatable = true;
    def.defaultRepeat = d;
  }
}

// ── Block category order ───────────────────────────────────────────────────────

export const BLOCK_CATEGORY_ORDER: BlockCategory[] = [
  'general', 'cv', 'transformer', 'sequence', 'compound', 'graph', 'generative', 'rl', 'multimodal',
];

// ── Block preview flow (for hover card) ───────────────────────────────────────

export interface FlowItem { name: string; type: string }
/**
 * A flow entry in the preview:
 * - seq: a single sequential layer
 * - parallel: multiple branches rendered side-by-side; each branch is a
 *   list of sequential items (e.g. Two Tower has 2 branches × 3 items each).
 */
export type FlowEntry =
  | { kind: 'seq';      item: FlowItem }
  | { kind: 'parallel'; branches: FlowItem[][] };

/**
 * Returns a structured preview flow for the hover card.
 *
 * Strategy:
 * 1. Group components by Y position — nodes at the same Y are parallel.
 * 2. Merge consecutive parallel Y-rows into a single `parallel` entry,
 *    assigning each node to its branch by nearest X coordinate.
 *    This turns Two Tower's 3 × 2-node rows into one block with 2 branches
 *    of 3 items each (much cleaner than 3 separate horizontal rows).
 * 3. Sequential nodes become `seq` entries.
 */
export function getBlockPreviewFlow(blockId: string): FlowEntry[] {
  try {
    const instance = createBlock(blockId, '__prev__');
    const { components } = instance;

    // ── Step 1: group by Y (5px grid) ────────────────────────────────────────
    const byY = new Map<number, typeof components>();
    for (const c of components) {
      const yKey = Math.round((c as any).position.y / 5) * 5;
      if (!byY.has(yKey)) byY.set(yKey, []);
      byY.get(yKey)!.push(c);
    }

    type IntermRow =
      | { kind: 'seq'; item: FlowItem }
      | { kind: 'par'; xItems: { x: number; item: FlowItem }[] };

    const intermRows: IntermRow[] = Array.from(byY.entries())
      .sort(([a], [b]) => a - b)
      .map(([, group]) => {
        if (group.length === 1) {
          const c = group[0];
          return { kind: 'seq' as const, item: { name: (c as any).name as string, type: (c as any).type as string } };
        }
        const sorted = [...group].sort((a, b) => (a as any).position.x - (b as any).position.x);
        return {
          kind: 'par' as const,
          xItems: sorted.map(c => ({
            x: (c as any).position.x as number,
            item: { name: (c as any).name as string, type: (c as any).type as string },
          })),
        };
      });

    // ── Step 2: merge consecutive par-rows into a single parallel block ───────
    const result: FlowEntry[] = [];
    let i = 0;
    while (i < intermRows.length) {
      const row = intermRows[i];
      if (row.kind === 'seq') { result.push({ kind: 'seq', item: row.item }); i++; continue; }

      // Collect the run of par rows
      const run: (IntermRow & { kind: 'par' })[] = [row];
      while (i + 1 < intermRows.length && intermRows[i + 1].kind === 'par') {
        i++;
        run.push(intermRows[i] as IntermRow & { kind: 'par' });
      }

      // Branch X anchors come from the first row (widest row)
      const anchorXs = run[0].xItems.map(xi => xi.x);
      const branches: FlowItem[][] = anchorXs.map(() => []);

      for (const pRow of run) {
        for (const xi of pRow.xItems) {
          // Assign to nearest anchor
          let best = 0, bestDist = Infinity;
          for (let b = 0; b < anchorXs.length; b++) {
            const d = Math.abs(xi.x - anchorXs[b]);
            if (d < bestDist) { bestDist = d; best = b; }
          }
          branches[best].push(xi.item);
        }
      }

      result.push({ kind: 'parallel', branches });
      i++;
    }

    return result.slice(0, 8);
  } catch { return []; }
}

// ── Factory helpers ────────────────────────────────────────────────────────────

// Spec node/edge types are shared with customBlockStorage via blockSpec.ts so the
// built-in and user-authored block representations can't silently diverge.
type CompSpec = BlockSpecNode;
type ConnSpec = BlockSpecEdge;

function slugScope(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '') || 'block';
}

function buildInstance(
  prefix: string,
  comps: CompSpec[],
  conns: ConnSpec[],
  groupName: string,
  groupColor: string,
): BlockInstance {
  // Every component in a block lives under a base scope derived from the block's
  // human name (e.g. "BERT Encoder Stack" → `bert_encoder_stack`). Lets the
  // ScopeFolderPanel show block contents as a hierarchical row even before the
  // user has touched the canvas group.
  const baseScope = slugScope(groupName);
  const components = comps.map(c => ({
    id: `${prefix}-${c.id}`,
    type: c.type,
    name: c.name,
    scope: c.scope ? `${baseScope}.${c.scope}` : baseScope,
    position: { x: c.x, y: c.y },
    params: c.params,
    inputs: [],
    outputs: [],
  }));

  const connections: ComponentConnection[] = conns.map((cn, i) => ({
    id: `${prefix}-conn-${i}`,
    from: `${prefix}-${cn.from}`,
    to: `${prefix}-${cn.to}`,
    fromPort: 'bottom' as const,
    toPort: 'top' as const,
  }));

  return { components, connections, groupMeta: { name: groupName, color: groupColor } };
}

const Y = 140; // vertical spacing between stacked layers

// ── Repeat (clone-and-chain) wrapper ─────────────────────────────────────────────

/**
 * Stack a single block unit `repeat` times in series.
 *
 * Generic and structure-agnostic: it clones the unit's components + connections
 * `repeat` times with fresh, prefix-scoped ids, offsets each copy vertically so
 * they don't overlap, and chains copy k's exit node to copy k+1's entry node.
 *
 * Entry node  = the component with no incoming connection within the unit.
 * Exit node   = the component with no outgoing connection within the unit.
 * When a unit has multiple / no clear entry or exit (rare parallel-only blocks),
 * we fall back to the first / last component by Y position. Connections between
 * copies use the same port convention as buildInstance (bottom → top).
 */
function repeatBlock(unit: BlockInstance, prefix: string, repeat: number): BlockInstance {
  if (repeat <= 1) return unit;

  const comps = unit.components;
  if (comps.length === 0) return unit;

  // Vertical span of one unit, so copies stack without overlapping.
  const ys = comps.map(c => (c.position as { x: number; y: number }).y);
  const unitHeight = (Math.max(...ys) - Math.min(...ys)) + Y;

  // Entry = no incoming edge; Exit = no outgoing edge (within the unit).
  const hasIncoming = new Set(unit.connections.map(cn => cn.to));
  const hasOutgoing = new Set(unit.connections.map(cn => cn.from));
  const byY = [...comps].sort(
    (a, b) => (a.position as any).y - (b.position as any).y,
  );
  const entry = comps.find(c => !hasIncoming.has(c.id)) ?? byY[0];
  const exit  = comps.find(c => !hasOutgoing.has(c.id)) ?? byY[byY.length - 1];

  const allComps: typeof unit.components = [];
  const allConns: typeof unit.connections = [];

  // Map a base component id to its copy-k id.
  const idForCopy = (baseId: string, k: number) =>
    k === 0 ? baseId : baseId.replace(`${prefix}-`, `${prefix}-r${k}-`);

  for (let k = 0; k < repeat; k++) {
    const yOffset = k * unitHeight;
    for (const c of comps) {
      allComps.push({
        ...c,
        id: idForCopy(c.id, k),
        name: `${c.name}.${k}`,
        position: { x: (c.position as any).x, y: (c.position as any).y + yOffset },
      });
    }
    for (const cn of unit.connections) {
      allConns.push({
        ...cn,
        id: idForCopy(cn.id, k),
        from: idForCopy(cn.from, k),
        to: idForCopy(cn.to, k),
      });
    }
    // Chain previous copy's exit into this copy's entry.
    if (k > 0) {
      allConns.push({
        id: `${prefix}-chain-${k}`,
        from: idForCopy(exit.id, k - 1),
        to: idForCopy(entry.id, k),
        fromPort: 'bottom',
        toPort: 'top',
      });
    }
  }

  return { components: allComps, connections: allConns, groupMeta: unit.groupMeta };
}

// ── Block factory ──────────────────────────────────────────────────────────────

/**
 * Build a block as ready-to-insert components + connections.
 *
 * `repeat` stacks the block's core unit N times in series (depth knob). Only
 * applies to blocks marked `repeatable` in the registry; for every other block
 * `repeat` is ignored and a single unit is returned. `repeat = 1` is byte-for-byte
 * identical to the un-repeated output, so existing call sites are unaffected.
 */
export function createBlock(blockId: string, prefix: string, repeat = 1): BlockInstance {
  const unit = buildBlockUnit(blockId, prefix);
  const def = blockRegistry.find(b => b.id === blockId);
  const effective = def?.repeatable ? Math.max(1, Math.floor(repeat)) : 1;
  return repeatBlock(unit, prefix, effective);
}

function buildBlockUnit(blockId: string, prefix: string): BlockInstance {
  // Built-in blocks are data (BLOCK_UNITS), unified with customBlockStorage.
  const unit = BLOCK_UNITS[blockId];
  if (!unit) throw new Error(`Unknown block id: ${blockId}`);
  return buildInstance(prefix, unit.comps, unit.conns, unit.name, unit.color);
}
