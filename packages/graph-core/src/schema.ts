/**
 * The serialized Neurarch model-graph schema. This is the ONE canonical
 * definition consumed by the Neurarch app and the neurarch-mcp server, so both
 * agree on exactly what a model file contains. Nothing here is runtime UI or
 * store state: every field survives a round-trip through a `.neurarch.json`.
 *
 * Keep this dependency-free and node + browser safe.
 */

// Tensor shape — e.g. [batch, channels, height, width]
export type TensorShape = number[];

// ML component types
// The canonical list of ML component types. A runtime array (not just a union)
// so servers/serializers can validate a type string at runtime; the ComponentType
// union is derived from it, keeping one source of truth for app + MCP.
export const COMPONENT_TYPES = [
  // Basic
  'input',
  'output',
  'linear',
  'flatten',
  // CV - Computer Vision
  'conv2d',
  'conv3d',
  'depthwiseConv2d',
  'separableConv2d',
  'transposeConv2d',
  'maxpool2d',
  'avgpool2d',
  'adaptiveAvgPool2d',
  'adaptiveMaxPool2d',
  'globalAvgPool2d',
  'globalMaxPool2d',
  'dilatedConv2d',
  'roiAlign',
  'maxpool3d',
  'avgpool3d',
  'upsample',
  'pixelShuffle',
  // NLP - Natural Language Processing
  'conv1d',
  'maxpool1d',
  'avgpool1d',
  'embedding',
  'segmentEmbedding',
  'lstm',
  'gru',
  'rnn',
  'bidirectionalLSTM',
  'bidirectionalGRU',
  'attention',
  'selfAttention',
  'crossAttention',
  'globalAvgPool1d',
  // LLM - Large Language Models
  'multiHeadAttention',
  'groupedQueryAttention',
  'causalAttention',
  'transformerBlock',
  'positionalEncoding',
  'feedForward',
  'rope',
  'lmHead',
  'timeEmbedding',
  'mamba',
  'relativePositionBias',
  'learnedPositionalEmbedding',
  'localAttention',
  'linearAttention',
  // Audio
  'melSpectrogram',
  'mfcc',
  'stft',
  'audioConv',
  'conformerBlock',
  'depthwiseConv1d',
  // Tabular
  'featureInteraction',
  'embeddingBag',
  'tabnet',
  // Recommendation (sequential / generative, 2018-2025)
  'targetAttention',
  'behaviorRetrieval',
  'multiInterest',
  'hstuBlock',
  // Representation learning / retrieval objectives
  'contrastiveHead',
  'matryoshkaHead',
  'lateInteraction',
  // Reinforcement Learning
  'dqnHead',
  'actorHead',
  'criticHead',
  'policyNetwork',
  'valueNetwork',
  // Graph ML
  'graphConv',
  'graphAttention',
  'graphSAGE',
  'gcn',
  'gat',
  'gin',
  'edgeConv',
  // Multimodal
  'patchMerger',
  'crossModalAttention',
  'fusion',
  'projection',
  'coAttention',
  // Activation
  'relu',
  'relu6',
  'leakyRelu',
  'elu',
  'prelu',
  'gelu',
  'swish',
  'selu',
  'mish',
  'hardSwish',
  'hardSigmoid',
  'logSoftmax',
  'glu',
  'softplus',
  'sigmoid',
  'tanh',
  'softmax',
  'gumbelSoftmax',
  // Normalization
  'batchNorm',
  'layerNorm',
  'instanceNorm',
  'groupNorm',
  'rmsNorm',
  'adaIN',
  'spectralNorm',
  'pixelNorm',
  'weightNorm',
  'localResponseNorm',
  // LLM extras
  'swiglu',
  'moeLayer',
  'alibi',
  // CV extras
  'seBlock',
  'patchEmbed',
  'windowAttention',
  'fpn',
  'invResidualBlock',
  'deformableConv2d',
  'interpolate',
  'channelShuffle',
  'gridSample',
  'spatialPyramidPool',
  // Frontier architectures (2024-2025)
  'mla',
  'mamba2',
  'qkNorm',
  'multiTokenPrediction',
  'xlstm',
  'differentialAttention',
  'rgLru',
  'retention',
  'hyena',
  'rwkv',
  'kan',
  'mixtureOfDepths',
  'tttLayer',
  'geglu',
  'grn',
  'titansMemory',
  'deltaNet',
  'gatedDeltaNet',
  'sharedExpertMoE',
  'ditBlock',
  'vectorQuantizer',
  'perceiverLatent',
  'convNeXtBlock',
  'gatedLinearAttention',
  's4Layer',
  'dyt',
  'nativeSparseAttention',
  'film',
  'residualVQ',
  'crossNetworkDCN',
  'ftTransformerBlock',
  'deformableAttention',
  'attentionPool',
  // Time-series / 3D / Video (2024-2025)
  'revIN',
  'seriesDecomp',
  'setAbstraction',
  'sparseConv3d',
  'nerfPositionalEncoding',
  'dividedSpaceTimeAttention',
  'tubeletEmbed',
  'causalConv3d',
  // World models / model-based RL (2018-2025)
  'rssm',
  'latentActionModel',
  'jepaPredictor',
  'emaTarget',
  // Utility
  'dropout',
  'reshape',
  'residual',
  'skipConnection',
  'concatenate',
  'add',
  'multiply',
  'dropPath',
  'layerScale',
  'split',
  'permute',
  'customModule',
  'stickyNote',
  'squeeze',
  'unsqueeze',
  'pad',
  'mean',
  'matmul',
  'clamp',
  'norm',
  'vaeBottleneck',
  'miniBatchStdDev',
  'topK',
  'gather',
  'scatter',
  'stack',
  'einsum',
] as const;

export type ComponentType = typeof COMPONENT_TYPES[number];

const KNOWN_TYPES = new Set<string>(COMPONENT_TYPES);
const stripped = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '');
const STRIPPED_TYPES = COMPONENT_TYPES.map(t => [t, stripped(t)] as const);

/**
 * Resolve a raw type string coming from an LLM to a canonical ComponentType:
 * PascalCase, snake_case, and near-alias names ('maxPool2d', 'max_pool_2d',
 * 'MaxPooling2D' -> 'maxpool2d'). This is the SAME algorithm the canvas store
 * has always applied; the headless applier (RL env, benchmark, grounded
 * runner) used to skip it, so one action sequence produced two different
 * graphs depending on the path, and a grounded run shipped a design whose
 * camelCased pooling layers went unresolved, unverifiable downstream, and
 * were dropped by the trainer codegen (below-random training result).
 * Returns null for a genuinely unknown type; callers decide severity.
 */
export function resolveComponentType(raw: string): ComponentType | null {
  if (KNOWN_TYPES.has(raw)) return raw as ComponentType;
  const lcc = raw.charAt(0).toLowerCase() + raw.slice(1);
  if (KNOWN_TYPES.has(lcc)) return lcc as ComponentType;
  const camel = raw.replace(/[-_](.)/g, (_, c: string) => c.toUpperCase());
  const camelLc = camel.charAt(0).toLowerCase() + camel.slice(1);
  if (KNOWN_TYPES.has(camelLc)) return camelLc as ComponentType;
  const rawStripped = stripped(raw);
  if (rawStripped.length === 0) return null;
  // Exact match ignoring case and separators beats any substring: the store's
  // historical longest-substring-wins rule resolved 'maxPool2d' to
  // 'adaptiveMaxPool2d' even though 'maxpool2d' matched exactly.
  const exact = STRIPPED_TYPES.find(([, t]) => t === rawStripped);
  if (exact) return exact[0];
  // Substring fallback: prefer the candidate closest in length to the input,
  // so a near-alias wins over a longer type that merely contains it.
  const sub = STRIPPED_TYPES
    .filter(([, t]) => t.includes(rawStripped) || rawStripped.includes(t))
    .sort((a, b) => Math.abs(a[1].length - rawStripped.length) - Math.abs(b[1].length - rawStripped.length))[0];
  return sub ? sub[0] : null;
}

// ML component interface
export interface MLComponent {
  id: string;
  type: ComponentType;
  name: string;
  scope?: string;            // dotted-path module hierarchy, e.g. "encoder.layer.0.attention". Consumers may fall back to parsing `name` when absent.
  position: { x: number; y: number };
  params: Record<string, any>;
  inputShape?: TensorShape;  // computed from upstream connections
  outputShape?: TensorShape; // computed output shape
  // Denormalized adjacency: these MUST equal what `ModelArchitecture.connections`
  // imply (connections are the single source of truth). They are a derived cache
  // for fast local lookups; never author them independently. New readers should
  // derive from `connections` (app: utils/graphIO inputsOf/outputsOf) so these
  // can eventually be dropped — a coordinated app + MCP change, since removing
  // them alters this shared serialization contract.
  inputs: string[];          // connected input component IDs (derived from connections)
  outputs: string[];         // connected output component IDs (derived from connections)
  tensorValue?: number[];    // current tensor values (1D flat array)
  initializationMethod?: string; // input component only
  notes?: string;            // user annotations for documentation
  augmentations?: string[];  // layer-level overlays: 'freeze' | 'quantize_int8' | 'gradient_checkpoint' | 'amp'
  colorTag?: string;         // user-assigned color label for visual grouping
  locked?: boolean;          // locked nodes cannot be moved or deleted
  lockedParams?: string[];   // param keys frozen from edits
  /** 1-based line of the source statement this layer was parsed from (code importer only). */
  sourceLine?: number;
  /** Class whose __init__ defined this layer (code importer only). */
  sourceClass?: string;
  /**
   * Where this layer came from. Populated by importers (paper / code / HF /
   * agent) and surfaced in the inspector + academic export. Letting layers
   * carry their own citation lets us auto-generate .bib entries and the
   * Methods section without re-asking the user.
   */
  provenance?: LayerProvenance;
}

/**
 * Origin metadata for a single layer. Plain interface so we can serialize/
 * deserialize without losing fields. `kind` is the discriminator the UI uses
 * to format hover cards and bibliography entries.
 */
export interface LayerProvenance {
  /** Where the layer came from: which importer / which manual action. */
  kind: 'paper' | 'code' | 'hf-model' | 'agent' | 'block-library' | 'manual';
  /** One-line human label, e.g. "He et al. 2016 — ResNet" or "imported from resnet.py:42". */
  label?: string;
  /**
   * Canonical source URL: arXiv abstract page, HuggingFace model page,
   * github.com permalink, etc. Used as the bibliography URL field.
   */
  url?: string;
  /** Free-form section/file citation, e.g. "Section 3.2" or "models/resnet.py". */
  section?: string;
  /** Source file line number when known (1-based, matching most editors). */
  line?: number;
  /** When this layer was imported (UTC ms), for "imported 2 days ago" affordances. */
  importedAt?: number;
  /** Bibliography entry id — stable, slug-safe (e.g. "he2016resnet"). */
  bibKey?: string;
  /** Authors / title / venue / year if known — used to render .bib entries. */
  authors?: string;
  title?: string;
  venue?: string;
  year?: number;
}

// Port direction
export type PortSide = 'top' | 'right' | 'bottom' | 'left';

// Component connection
export type EdgeRouting = 'bezier' | 'step' | 'straight';

/**
 * Why an edge exists, when it was not observed.
 *
 * A graph drawn on the canvas has edges someone drew: they are data flow by
 * construction. A graph reconstructed from a .py does not. The importer reads
 * `forward()` statement by statement and chains them, which is right for
 * `y = self.a(x); z = self.b(y)` and wrong for `q = self.head_q(x);
 * k = self.head_k(x)`, where the two projections are parallel branches off the
 * same input and the edge between them was never written by anyone.
 *
 * An edge with this field set is the importer's assumption, not the source's
 * claim, and every rule whose finding is ABOUT the adjacency ("norm after
 * activation", "two linears with nothing between them") must hold back on it:
 * on 59 real repositories those rules produced 73 findings, 0 of them real.
 *
 *   construction-order  the two statements are consecutive but no variable
 *                       carries the first one's output into the second, or the
 *                       importer never found a forward() and fell back to the
 *                       order the layers were constructed in.
 *   unmodelled-merge    the statement combined this value with an earlier one
 *                       (`x = x + self.attn(...)`) and the graph has no node
 *                       for that add. The chain skips over a residual the
 *                       source does have, so "no skip connections" is a
 *                       statement about the parse, not about the model.
 *   unmodelled-op       set by the tracer: the value really flowed from the
 *                       producer to this layer (autograd says so), but the
 *                       shape the layer received is not the shape the
 *                       producer emitted, so a slice, a view, a rotary
 *                       embedding or a fused kernel sits between them with no
 *                       node. A shape propagated across this edge is a claim
 *                       about an op nobody drew; the model itself just ran.
 */
export type EdgeInference = 'construction-order' | 'unmodelled-merge' | 'unmodelled-op';

export interface ComponentConnection {
  id: string;
  from: string;      // source component ID
  to: string;        // target component ID
  fromPort: PortSide;
  toPort: PortSide;
  label?: string;    // optional user-defined edge label
  routing?: EdgeRouting; // per-connection routing override
  bend?: number;     // bezier control-point lateral offset (0 = default tension)
  /** Set only by importers that infer topology rather than read it. Absent means observed. */
  inferred?: EdgeInference;
}

// Canvas annotation (sticky note anchored to canvas coordinates)
export interface CanvasAnnotation {
  id: string;
  x: number;
  y: number;
  text: string;
  color?: 'yellow' | 'blue' | 'green' | 'pink';
  width?: number;
  targetComponentId?: string;  // optional arrow callout target component ID
}

// Component group — collection of layers that can be collapsed into a single node
export interface ComponentGroup {
  id: string;
  name: string;
  componentIds: string[];
  collapsed: boolean;
  color?: string;                    // header accent color (defaults to blue)
  position?: { x: number; y: number }; // position used when collapsed (centroid of members)
  /** When set (>1), this group is a run of `repeat` identical blocks; the
   *  collapsed node renders the single block topology with a "× repeat" badge
   *  instead of the full member chain. Set by the level-of-detail control. */
  repeat?: number;
  /** Marks a group created by the level-of-detail control (vs a user group), so
   *  switching detail levels can rebuild only its own groups. */
  lod?: boolean;
}

// Model architecture definition
export interface HyperparamDef {
  value: number | string;
  type: 'float' | 'int' | 'str';
  description?: string;
}

/** Facts read from a checkpoint's safetensors header(s), never from its config. */
export interface ModelFileFacts {
  /** Weight files the header(s) came from (1, or the shard count). */
  files: number;
  tensorCount: number;
  /** Sum of every tensor's element count: the scalars actually stored. */
  paramCount: number;
  /** Distinct indexed blocks (`layers.N.`, `h.N.`, ...) the tensor names carry,
   *  or null when the names carry no block index at all (a CNN, a single tensor). */
  blockCount: number | null;
  /** Prefixes the blocks sit under (`model.layers`, `encoder.layer`, ...). More than
   *  one means an encoder-decoder or a multi-tower model, where a single
   *  `num_hidden_layers` is not the number to compare against. */
  scopes: string[];
  /** `num_hidden_layers` (normalised) from config.json, or null when absent. */
  declaredLayers: number | null;
}

export interface ModelArchitecture {
  id: string;
  name: string;
  description?: string;
  components: MLComponent[];
  connections: ComponentConnection[];
  annotations?: CanvasAnnotation[];
  groups?: ComponentGroup[];
  hyperparams?: Record<string, HyperparamDef>;
  /** True when the graph was reconstructed from a generic family template
   *  (e.g. a gated HF model whose real config.json was unreachable), so the
   *  param count and layer shapes are approximate, not the actual model.
   *  Drives the "≈ approximate" size badge. */
  approxParams?: boolean;
  /** Real total parameter count from HF safetensors metadata, available even
   *  when config.json is gated. Shown alongside the approximate template so the
   *  user sees the true size (e.g. 27.2B) instead of the template's estimate. */
  realParamCount?: number;
  /** What the published weight files actually contain, read from the
   *  safetensors header(s) alone (no weights downloaded), next to what
   *  config.json declared. This is the file's side of "what the model claims
   *  versus what the model is"; `realParamCount` is one scalar of it. Absent
   *  when the repo ships no safetensors or the header could not be read. */
  fileFacts?: ModelFileFacts;
  /** Gallery id this design was forked from (set on fork from the marketplace).
   *  Travels with the graph through the library so a later publish records
   *  fork lineage (published_models.forked_from); server-validated at publish,
   *  so a stale value just means no lineage. */
  forkedFrom?: string;
  /** Paper-import metadata — used by exporters to emit task-aware code. Optional. */
  paperMeta?: {
    taskSpec?: any;
    dataset?: any;
    backbone?: any;
    /** Source paper citation — populated when imported from a paper. Drives the
     *  BibTeX exporter and the citation footer in TikZ figures. */
    citation?: {
      title?: string;
      authors?: string[];
      year?: number;
      arxivId?: string;
      venue?: string;
      doi?: string;
      url?: string;
    };
  };
  /** Promoted AI outputs (pinned agent suggestions, accepted advisor rationales).
   *  Persisted with the model so the design rationale survives across sessions
   *  and gets included in the model-card export. */
  designNotes?: DesignNote[];
  /** Advisor rule IDs the user has explicitly accepted as known/intentional for
   *  this model. The advisor still computes them but the UI suppresses them. */
  acceptedAdvisorRules?: string[];
}

/** A single promoted AI output. Sources: 'agent' (pinned chat reply),
 *  'advisor' (accepted lint rationale), 'manual' (user-typed note). */
export interface DesignNote {
  id: string;
  source: 'agent' | 'advisor' | 'manual';
  /** Short title shown in compact lists (model card section header, etc.) */
  title: string;
  /** Full markdown body — agent reply text, advisor message + suggestion, or user note. */
  body: string;
  /** ISO timestamp when this was pinned. */
  createdAt: string;
  /** Component IDs this note refers to, if any. Used to pin notes to layers. */
  affectedIds?: string[];
  /** When source === 'advisor', the rule that fired. Used to dedupe / link back. */
  ruleId?: string;
}

// Tensor visualization config
export interface TensorVisualizationConfig {
  shape: TensorShape;
  color?: string;
  showValues?: boolean;
  scale?: number;
}
