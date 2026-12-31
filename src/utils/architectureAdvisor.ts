/**
 * Architecture Advisor — real-time rule engine for ML architecture linting.
 * Each rule is a pure function (ModelArchitecture → AdvisorIssue[]).
 * Rules are cheap to run and safe to execute on every model change.
 */
import { ModelArchitecture } from '@/types';
import { componentRegistry } from '@/components/MLComponents/componentRegistry';
import {
  HIGH_DROPOUT_P,
  DEEP_NO_RESIDUAL_MIN_LAYERS,
  DEEP_NO_NORM_MIN_LAYERS,
  VANISHING_MIN_LAYERS,
  LARGE_ACTIVATION_MAX_ELEMENTS,
  SWIGLU_RATIO_MIN,
  SWIGLU_RATIO_MAX,
  LARGE_LINEAR_MAX_PARAMS,
  KV_BUDGET_CONTEXT_TOKENS,
  KV_BUDGET_MAX_GB,
  SCALED_INIT_MIN_ATTENTION_LAYERS,
} from './lintThresholds';
import { getInitAdvice } from './weightInitAdvisor';

export type IssueSeverity = 'error' | 'warning' | 'info';
export type IssueCategory = 'structure' | 'ordering' | 'pattern' | 'performance';

/**
 * A machine-applicable fix for an issue. Only attached when the fix is
 * deterministic and safe (one obviously-correct edit); judgment calls stay
 * text-only in `suggestion`. Executed by the Advisor panel through the store
 * (updateComponent / deleteComponent / quickInsertLayer), so every fix is a
 * single undoable step.
 */
export type AdvisorFix =
  | { kind: 'update-params'; componentId: string; params: Record<string, unknown>; label: string }
  | { kind: 'delete-component'; componentId: string; label: string }
  | { kind: 'insert-on-connection'; connectionId: string; componentType: string; params?: Record<string, unknown>; label: string };

export interface AdvisorIssue {
  id: string;          // unique instance ID (rule + affected IDs)
  ruleId: string;      // which rule fired
  severity: IssueSeverity;
  category: IssueCategory;
  title: string;
  message: string;
  affectedIds: string[]; // component IDs to highlight on canvas
  suggestion?: string;   // actionable fix (prose)
  fix?: AdvisorFix;      // one-click fix (deterministic rules only)
}

/** Largest divisor of n that is <= max (>= 1). Snaps head/group counts. */
const largestDivisorAtMost = (n: number, max: number): number => {
  for (let d = Math.min(max, n); d >= 1; d--) if (n % d === 0) return d;
  return 1;
};

// ── Type sets (using string for flexibility) ──────────────────────────────────

const ACTIVATION_TYPES = new Set([
  'relu', 'gelu', 'swish', 'sigmoid', 'tanh', 'leakyRelu', 'softmax', 'silu',
]);
const NORM_TYPES = new Set([
  'batchNorm', 'layerNorm', 'instanceNorm', 'groupNorm', 'rmsNorm',
]);
const DEEP_LAYER_TYPES = new Set([
  'conv2d', 'conv1d', 'conv3d', 'linear',
  'depthwiseConv2d', 'separableConv2d', 'transposeConv2d',
]);
const RESIDUAL_TYPES = new Set([
  'residual', 'skipConnection', 'add',
]);
const ATTENTION_TYPES = new Set([
  'attention', 'selfAttention', 'multiHeadAttention',
  'groupedQueryAttention', 'causalAttention', 'mla',
]);
const PE_TYPES = new Set([
  // A learned relative bias is how T5 (and every model that copied it) tells
  // attention where tokens are. Leaving it out of this set made R14 warn that
  // "attention is permutation-invariant" on models whose whole positional
  // scheme was sitting on the canvas.
  'positionalEncoding', 'learnedPositionalEmbedding', 'rope', 'alibi', 'relativePositionBias',
]);
const VANISHING_ACTIVATIONS = new Set(['sigmoid', 'tanh']);

// ── Rule type ─────────────────────────────────────────────────────────────────

type RuleFn = (model: ModelArchitecture) => AdvisorIssue[];

// ── Rules ─────────────────────────────────────────────────────────────────────

/**
 * The edges a rule about ADJACENCY is allowed to speak for.
 *
 * A canvas graph has edges someone drew; a graph reconstructed from a .py has
 * edges the importer inferred, and `ComponentConnection.inferred` says which.
 * A rule whose whole claim is "these two layers are next to each other"
 * ("norm after activation", "two linears with nothing between them", "dropout
 * immediately before the output") is claiming something about an edge, so on
 * an edge the source never wrote it has nothing to say.
 *
 * This is not caution for its own sake. On 116 model files from 59 popular
 * repositories the engine produced 92 block+warn findings, hand-judged: 0 real,
 * 73 parser artefacts. Every artefact was this shape, most often two parallel
 * projections off the same input (`q = self.head_q(x); k = self.head_k(x)`)
 * read as one feeding the other.
 *
 * Rules about a layer's own parameters (head divisibility, dropout rate,
 * stride vs kernel) do NOT use this: they never mention an edge.
 */
const observedEdges = (model: ModelArchitecture): ModelArchitecture['connections'] =>
  model.connections.filter(c => !c.inferred);

/** True when the importer had to step over a merge it could not model. */
const hasUnmodelledMerge = (model: ModelArchitecture): boolean =>
  model.connections.some(c => c.inferred === 'unmodelled-merge');

/** R01 — Model has no Input node */
const noInputNode: RuleFn = (model) => {
  if (model.components.length > 0 && !model.components.some(c => c.type === 'input')) {
    return [{
      id: 'no-input-node',
      ruleId: 'no-input-node',
      // Warning, not error: a missing Input is the normal state while building
      // (e.g. right after dropping a block) and is trivially fixed, so it should
      // not raise a red "error" on a fresh, in-progress graph.
      severity: 'warning',
      category: 'structure',
      title: 'No Input node',
      message: 'The model has no Input node. Without an Input layer, tensor shapes cannot be propagated and generated code will be incomplete.',
      affectedIds: [],
      suggestion: 'Drag an Input layer from the I/O section of the component palette.',
    }];
  }
  return [];
};

/** R02 — Model has no Output node */
const noOutputNode: RuleFn = (model) => {
  if (model.components.length > 1 && !model.components.some(c => c.type === 'output')) {
    return [{
      id: 'no-output-node',
      ruleId: 'no-output-node',
      severity: 'warning',
      category: 'structure',
      title: 'No Output node',
      message: "The model has no Output node. The code generator won't know where the forward pass terminates.",
      affectedIds: [],
      suggestion: 'Connect the last layer to an Output node.',
    }];
  }
  return [];
};

/** R03 — Isolated components (no connections in or out) */
const isolatedComponents: RuleFn = (model) => {
  if (model.components.length < 2) return [];
  const connected = new Set<string>();
  model.connections.forEach(c => { connected.add(c.from); connected.add(c.to); });
  const isolated = model.components.filter(c => !connected.has(c.id));
  if (isolated.length === 0) return [];
  const names = isolated.map(c => `"${c.name}"`).join(', ');
  return [{
    id: 'isolated-components',
    ruleId: 'isolated-components',
    severity: 'warning',
    category: 'structure',
    title: `${isolated.length} isolated layer${isolated.length !== 1 ? 's' : ''}`,
    message: `${names} ${isolated.length === 1 ? 'has' : 'have'} no connections and will be excluded from generated code.`,
    affectedIds: isolated.map(c => c.id),
    suggestion: 'Connect these layers to the graph or delete them.',
  }];
};

/** R04 — Dead-end: non-output node has inputs but no outputs */
const deadEnds: RuleFn = (model) => {
  const hasOutgoing = new Set(model.connections.map(c => c.from));
  const issues: AdvisorIssue[] = [];
  for (const comp of model.components) {
    if (comp.type === 'output') continue;
    const hasIn = model.connections.some(c => c.to === comp.id);
    if (hasIn && !hasOutgoing.has(comp.id)) {
      issues.push({
        id: `dead-end-${comp.id}`,
        ruleId: 'dead-end',
        severity: 'warning',
        category: 'structure',
        title: `Dead-end: "${comp.name}"`,
        message: `"${comp.name}" receives input but its output is not connected. This layer will be unreachable in the forward pass.`,
        affectedIds: [comp.id],
        suggestion: 'Connect the output forward, or add an Output node if this is the final layer.',
      });
    }
  }
  return issues;
};

/** R05 — BatchNorm / LayerNorm placed after an activation function */
const bnAfterActivation: RuleFn = (model) => {
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    const from = model.components.find(c => c.id === conn.from);
    const to   = model.components.find(c => c.id === conn.to);
    if (!from || !to) continue;
    if (ACTIVATION_TYPES.has(from.type) && NORM_TYPES.has(to.type)) {
      issues.push({
        id: `bn-after-act-${conn.id}`,
        ruleId: 'bn-after-activation',
        severity: 'warning',
        category: 'ordering',
        title: 'Normalization after activation',
        message: `"${to.name}" (${to.type}) follows "${from.name}" (activation). The standard pre-activation order is Conv/Linear → Norm → Activation. Normalizing post-activation limits expressivity.`,
        affectedIds: [from.id, to.id],
        suggestion: 'Move the normalization layer before the activation function.',
      });
    }
  }
  return issues;
};

/** R06 — Dropout placed directly before BatchNorm */
const dropoutBeforeBN: RuleFn = (model) => {
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    const from = model.components.find(c => c.id === conn.from);
    const to   = model.components.find(c => c.id === conn.to);
    if (!from || !to) continue;
    if (from.type === 'dropout' && NORM_TYPES.has(to.type)) {
      issues.push({
        id: `dropout-bn-${conn.id}`,
        ruleId: 'dropout-before-bn',
        severity: 'info',
        category: 'ordering',
        title: 'Dropout before normalization',
        message: `"${from.name}" → "${to.name}": BatchNorm re-normalizes the random zeros introduced by Dropout, nullifying most of its regularization effect.`,
        affectedIds: [from.id, to.id],
        suggestion: 'Reorder to Conv → BN → Activation → Dropout.',
      });
    }
  }
  return issues;
};

/** R07 — Softmax/Sigmoid directly before Output (CrossEntropyLoss conflict) */
const outputActivation: RuleFn = (model) => {
  const outputNode = model.components.find(c => c.type === 'output');
  if (!outputNode) return [];
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model).filter(c => c.to === outputNode.id)) {
    const from = model.components.find(c => c.id === conn.from);
    if (!from) continue;
    if (from.type === 'softmax' || from.type === 'sigmoid') {
      issues.push({
        id: `output-act-${conn.id}`,
        ruleId: 'output-activation',
        severity: 'info',
        category: 'ordering',
        title: `Explicit ${from.type} before Output`,
        message: `"${from.name}" feeds directly into Output. PyTorch's nn.CrossEntropyLoss already applies log-softmax internally, an explicit Softmax causes double-application and degrades training stability.`,
        affectedIds: [from.id, outputNode.id],
        suggestion: 'Remove Softmax/Sigmoid for training. Restore it in a separate inference wrapper or ONNX export.',
        fix: {
          kind: 'delete-component',
          componentId: from.id,
          label: `Remove "${from.name}" and reconnect the graph`,
        },
      });
    }
  }
  return issues;
};

/** R08 — Normalization immediately before Output */
const bnAtOutput: RuleFn = (model) => {
  const outputNode = model.components.find(c => c.type === 'output');
  if (!outputNode) return [];
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model).filter(c => c.to === outputNode.id)) {
    const from = model.components.find(c => c.id === conn.from);
    if (!from) continue;
    if (NORM_TYPES.has(from.type)) {
      issues.push({
        id: `bn-output-${conn.id}`,
        ruleId: 'bn-at-output',
        severity: 'warning',
        category: 'ordering',
        title: 'Normalization immediately before Output',
        message: `"${from.name}" (${from.type}) is the last layer before Output. Normalizing the raw logits constrains the output range and breaks standard loss functions.`,
        affectedIds: [from.id, outputNode.id],
        suggestion: 'Move normalization before the final Linear/Conv layer.',
      });
    }
  }
  return issues;
};

/** R09 — Deep network (≥8 conv/linear layers) without any residual connections */
const deepNoResidual: RuleFn = (model) => {
  const deepLayers = model.components.filter(c => DEEP_LAYER_TYPES.has(c.type));
  if (deepLayers.length < DEEP_NO_RESIDUAL_MIN_LAYERS) return [];
  if (model.components.some(c => RESIDUAL_TYPES.has(c.type))) return [];
  // "No residual layers" is a claim about the whole graph, and the importer
  // already said it stepped over an add it could not model. That is the source
  // showing us a skip connection we failed to draw, so the absence is ours.
  // 30 of the 73 artefacts in the real-repo study were exactly this.
  if (hasUnmodelledMerge(model)) return [];
  return [{
    id: 'deep-no-residual',
    ruleId: 'deep-no-residual',
    severity: 'warning',
    category: 'pattern',
    title: `${deepLayers.length}-layer network without skip connections`,
    message: `${deepLayers.length} conv/linear layers detected but no residual (Add/Skip) layers. Networks deeper than ${DEEP_NO_RESIDUAL_MIN_LAYERS} layers are highly prone to vanishing gradients without skip connections.`,
    affectedIds: [],
    suggestion: 'Add Residual or Add layers every 2-4 layers (ResNet-style). For transformers, use the built-in TransformerBlock which includes residuals.',
  }];
};

/** R36 — A joint-embedding predictive design whose target branch is not stopped.
 *
 * BYOL / SimSiam / I-JEPA all train an online branch to predict a target branch
 * computed from the same input. The whole family has exactly one degenerate
 * solution: emit a constant. What rules it out is that the target branch is a
 * momentum copy carrying NO gradient, so the constant is never reinforced.
 * A predictor with a gradient-carrying target is not a slower design, it is a
 * design whose loss reaches zero without learning anything.
 *
 * This is static and cheap to see: the graph either declares the stop-gradient
 * or it does not. It warns rather than blocks because such a graph still
 * forward-passes, and because we have not measured the collapse ourselves.
 */
const jepaTargetNeedsStopGrad: RuleFn = (model) => {
  const predictors = model.components.filter(c => c.type === 'jepaPredictor');
  if (predictors.length === 0) return [];
  const stopped = model.components.some(
    c => c.type === 'emaTarget' || c.params?.stopGradient === true,
  );
  if (stopped) return [];
  return [{
    id: 'jepa-target-no-stop-grad',
    ruleId: 'jepa-target-no-stop-grad',
    severity: 'warning',
    category: 'pattern',
    title: 'Predictive branch with no stop-gradient on the target',
    message: `A JEPA predictor is present but no branch is marked as an EMA / stop-gradient target. Joint-embedding predictive objectives have a trivial solution (predict a constant), and the momentum target with no gradient is the only thing that rules it out.`,
    affectedIds: predictors.map(c => c.id),
    suggestion: 'Add an EMA Target / Stop-Gradient node at the end of the target encoder branch (or set stopGradient on it). BYOL and SimSiam both collapse without it.',
  }];
};

/** R37 — A Matryoshka head naming a prefix the embedding does not have.
 *
 * MRL's whole contract is that `embedding[:d]` is independently usable for each
 * listed d. A d larger than the embedding width names a prefix that does not
 * exist, so the promise the head publishes is false for that caller: they slice
 * to 1024 out of a 768-wide vector, get 768 back, and their index silently has
 * a different width than the one they asked for.
 *
 * Static, cross-field, and cheap: the head declares both numbers itself. It
 * blocks rather than warns because there is no reading of the graph under which
 * a prefix longer than the whole is what the author meant.
 */
const matryoshkaDimsExceedWidth: RuleFn = (model) => {
  const issues: AdvisorIssue[] = [];
  for (const c of model.components) {
    if (c.type !== 'matryoshkaHead') continue;
    const width = Number(c.params?.embedDim);
    const nested = Array.isArray(c.params?.nestedDims) ? (c.params.nestedDims as unknown[]) : [];
    if (!Number.isFinite(width) || width <= 0 || nested.length === 0) continue;
    const tooBig = nested.map(Number).filter(d => Number.isFinite(d) && d > width);
    if (tooBig.length === 0) continue;
    issues.push({
      id: `matryoshka-dims-exceed-width-${c.id}`,
      ruleId: 'matryoshka-dims-exceed-width',
      severity: 'error',
      category: 'structure',
      title: 'Matryoshka prefix wider than the embedding',
      message: `"${c.name}" publishes nested dimension(s) ${tooBig.join(', ')} against a ${width}-wide embedding. A prefix longer than the whole vector does not exist, so a caller who truncates to it silently gets ${width} instead.`,
      affectedIds: [c.id],
      suggestion: `Drop the dimensions above ${width}, or widen embedDim to at least ${Math.max(...tooBig)}.`,
    });
  }
  return issues;
};

/** Names a learned position table goes by: GPT-2's `wpe`, nanoGPT's `pos_emb`,
 *  BERT's `position_embeddings`. Matched on a word boundary so `posterior` and
 *  `compose` are not read as positions. */
const POSITION_TABLE_NAME = /(^|[._\s-])(wpe|pos|position|positions|positional)([._\s-]|_?emb|_?embed|_?embedding|_?embeddings|$)/i;

/** A segment / token-type table has a handful of rows (BERT's is 2). A table
 *  this small cannot index positions in any context a transformer is run at,
 *  so it never counts as one on structure alone. */
const MIN_POSITION_ROWS = 16;

/**
 * GPT-2 style position information: a plain `nn.Embedding` indexed by
 * `arange(t)` and summed into the token embedding. A traced graph sees two
 * `embedding` nodes feeding one `add`, because the tracer records modules, not
 * the `arange` that indexes the second one, so none of `PE_TYPES` appears even
 * though the model has a learned position table (nanoGPT, GPT-2, DocLM).
 *
 * An embedding counts when it is summed with another embedding at an `add` and
 * either is named like a position table or has enough rows to index positions
 * (which rules out a two-row segment table). An attention stack with a single
 * token embedding and nothing summed into it still gets the warning.
 */
const hasLearnedPositionTable = (model: ModelArchitecture): boolean => {
  const embeddings = model.components.filter(c => c.type === 'embedding');
  if (embeddings.length < 2) return false;
  const embById = new Map(embeddings.map(c => [c.id, c] as const));
  const typeById = new Map(model.components.map(c => [c.id, c.type] as const));
  // Every edge counts here, inferred ones included: the tracer marks the edge
  // out of the position table `unmodelled-op` because the `arange` feeding it
  // is not a module, and that edge is exactly the evidence.
  const embInputsByAdd = new Map<string, string[]>();
  for (const cn of model.connections ?? []) {
    if (!embById.has(cn.from) || typeById.get(cn.to) !== 'add') continue;
    const list = embInputsByAdd.get(cn.to) ?? [];
    if (!list.includes(cn.from)) list.push(cn.from);
    embInputsByAdd.set(cn.to, list);
  }
  for (const ids of embInputsByAdd.values()) {
    if (ids.length < 2) continue;
    for (const id of ids) {
      const e = embById.get(id)!;
      if (POSITION_TABLE_NAME.test(e.name ?? '') || POSITION_TABLE_NAME.test(e.id)) return true;
      const rows = Number(e.params?.vocabSize ?? e.params?.numEmbeddings);
      if (Number.isFinite(rows) && rows >= MIN_POSITION_ROWS) {
        // The token table is the larger one; a second table summed in with
        // enough rows to index a context is the position table.
        const others = ids.filter(o => o !== id).map(o => Number(embById.get(o)!.params?.vocabSize ?? embById.get(o)!.params?.numEmbeddings));
        if (others.some(n => Number.isFinite(n) && n > rows)) return true;
      }
    }
  }
  return false;
};

/** R10 — Attention layers without any positional encoding */
const attentionNoPE: RuleFn = (model) => {
  const attnNodes = model.components.filter(c => ATTENTION_TYPES.has(c.type));
  if (attnNodes.length === 0) return [];
  if (model.components.some(c => PE_TYPES.has(c.type))) return [];
  if (hasLearnedPositionTable(model)) return [];
  return [{
    id: 'attention-no-pe',
    ruleId: 'attention-no-pe',
    severity: 'warning',
    category: 'pattern',
    title: 'Attention without positional encoding',
    message: `${attnNodes.length} attention layer(s) present but no positional encoding found. Attention is permutation-invariant, without position information the model cannot distinguish token order.`,
    affectedIds: attnNodes.map(c => c.id),
    suggestion: 'Add a PositionalEncoding (sinusoidal) or RoPE layer before the first attention layer.',
  }];
};

/** R11 — Sigmoid/Tanh in deep networks (vanishing gradient risk) */
const vanishingGradientRisk: RuleFn = (model) => {
  const nonIO = model.components.filter(c => c.type !== 'input' && c.type !== 'output');
  if (nonIO.length < VANISHING_MIN_LAYERS) return [];
  return model.components
    .filter(c => VANISHING_ACTIVATIONS.has(c.type))
    .map(c => ({
      id: `vanishing-${c.id}`,
      ruleId: 'vanishing-gradient',
      severity: 'info' as IssueSeverity,
      category: 'pattern' as IssueCategory,
      title: `Vanishing gradient risk: "${c.name}"`,
      message: `${c.type === 'sigmoid' ? 'Sigmoid' : 'Tanh'} saturates to [0,1] / [-1,1], and its gradient approaches zero for large inputs. In networks deeper than ${VANISHING_MIN_LAYERS} layers, this halts learning in early layers.`,
      affectedIds: [c.id],
      suggestion: 'Use ReLU, GELU, or SiLU for hidden layers. Keep Sigmoid only at binary classification outputs; Tanh in specific contexts (GAN generators, LSTM gates).',
    }));
};

/** Longest run of consecutive conv layers with no normalization between them,
 *  walking the connection graph from the input (the order the network runs). */
const longestUnnormalizedConvRun = (model: ModelArchitecture): { run: number; ids: string[] } => {
  const byId = new Map(model.components.map(c => [c.id, c] as const));
  const next = new Map<string, string[]>();
  // A run of convs is only a run if the convs really do follow each other, so
  // an inferred edge ends the run rather than extending it.
  for (const cn of observedEdges(model)) next.set(cn.from, [...(next.get(cn.from) ?? []), cn.to]);
  const input = model.components.find(c => c.type === 'input');
  const seen = new Set<string>();
  let frontier = input ? [input.id] : [];
  let run: string[] = [];
  let best: string[] = [];
  while (frontier.length > 0) {
    const id = frontier.shift()!;
    if (seen.has(id)) continue;
    seen.add(id);
    const c = byId.get(id);
    if (c) {
      if (c.type === 'conv2d' || c.type === 'conv1d' || c.type === 'conv3d') {
        run = [...run, c.id];
        if (run.length > best.length) best = run;
      } else if (NORM_TYPES.has(c.type)) {
        run = [];
      }
    }
    frontier = [...frontier, ...(next.get(id) ?? [])];
  }
  return { run: best.length, ids: best };
};

/** R12 — Deep network with no normalization. Two triggers:
 *  (a) whole-net absence at depth (the original heuristic, info), and
 *  (b) a run of >= DEEP_CONV_RUN_WARN consecutive convs with no norm between
 *      them (warning). (b) is outcome-derived, not opinion: in the production
 *      training corpus (scripts/rl-benchmark/outcome-mining.ts, 2026-08-21,
 *      n=15 distinct designs), the length of the unnormalized conv run has
 *      Spearman -0.53 against relative trained accuracy, and every design
 *      with a run of 6 trained to 15-27% of the reference on an identical
 *      budget while shallower stacks reached 93-100%. */
const DEEP_CONV_RUN_WARN = 5;
const deepNoNorm: RuleFn = (model) => {
  const issues: AdvisorIssue[] = [];
  const { run, ids } = longestUnnormalizedConvRun(model);
  if (run >= DEEP_CONV_RUN_WARN) {
    issues.push({
      id: 'deep-no-norm-conv-run',
      ruleId: 'deep-no-norm',
      severity: 'warning',
      category: 'pattern',
      title: `${run} consecutive conv layers with no normalization`,
      message: `A conv stack this deep with no normalization between the layers trains poorly on realistic budgets. Measured in our production training corpus: designs with a run of ${run >= 6 ? run : 6} reached 15-27% of the reference accuracy on the same budget; shallower or normalized stacks reached 93-100%.`,
      affectedIds: ids,
      suggestion: 'Insert BatchNorm every 2-3 conv layers (or GroupNorm for small batches), and downsample with pooling or strides as depth grows.',
    });
  }
  const nonIO = model.components.filter(c => c.type !== 'input' && c.type !== 'output');
  if (nonIO.length >= DEEP_NO_NORM_MIN_LAYERS && !model.components.some(c => NORM_TYPES.has(c.type)) && run < DEEP_CONV_RUN_WARN) {
    issues.push({
      id: 'deep-no-norm',
      ruleId: 'deep-no-norm',
      severity: 'info',
      category: 'pattern',
      title: 'No normalization in deep network',
      message: `${nonIO.length} layers with no BatchNorm, LayerNorm, or GroupNorm. Without normalization, activations can explode or vanish across layers, causing slow or unstable training.`,
      affectedIds: [],
      suggestion: 'Add BatchNorm after Conv2d (CV tasks), LayerNorm after attention/FFN (NLP/LLM), or GroupNorm for small batch sizes.',
    });
  }
  return issues;
};

/** R13 — Very high dropout rate (p > 0.65) */
const highDropout: RuleFn = (model) => {
  return model.components
    .filter(c => c.type === 'dropout' && (c.params.p ?? 0.5) > HIGH_DROPOUT_P)
    .map(c => ({
      id: `high-dropout-${c.id}`,
      ruleId: 'high-dropout',
      severity: 'warning' as IssueSeverity,
      category: 'performance' as IssueCategory,
      title: `Excessive dropout: p=${c.params.p}`,
      message: `"${c.name}" drops ${Math.round((c.params.p ?? 0.5) * 100)}% of activations per forward pass. Rates above ${HIGH_DROPOUT_P} introduce so much noise that the model cannot learn stable representations.`,
      affectedIds: [c.id],
      suggestion: 'Use p ∈ [0.1, 0.5] for most hidden layers. p=0.1-0.2 for conv layers; p=0.3-0.5 for fully-connected layers.',
    }));
};

/** R14 — Very large activation tensor (>50 M elements = >200 MB/sample at float32).
 *  Aggregated into ONE finding: an oversized input dimension flows through every
 *  shape-preserving layer downstream, so per-layer reporting produced hundreds of
 *  copies of the same root cause (a 163K-context LLM template hit 369 of them). */
const largeActivation: RuleFn = (model) => {
  const offenders: Array<{ comp: (typeof model.components)[number]; elements: number }> = [];
  for (const comp of model.components) {
    if (!comp.inputShape || !Array.isArray(comp.inputShape)) continue;
    const def = componentRegistry[comp.type];
    if (!def) continue;
    try {
      const outShape = def.computeOutputShape(comp.inputShape as number[], comp.params);
      if (!Array.isArray(outShape)) continue;
      const elements = (outShape as number[]).reduce((a: number, b: number) => a * b, 1);
      if (elements > LARGE_ACTIVATION_MAX_ELEMENTS) offenders.push({ comp, elements });
    } catch { /* ignore shape compute errors */ }
  }
  if (offenders.length === 0) return [];
  offenders.sort((a, b) => b.elements - a.elements);
  const top = offenders[0];
  const mb = Math.round(top.elements * 4 / 1_048_576);
  const others = offenders.length - 1;
  return [{
    id: `large-act-${top.comp.id}`,
    ruleId: 'large-activation',
    severity: 'warning',
    category: 'performance',
    title: others > 0
      ? `Large activations: ~${mb} MB/sample across ${offenders.length} layers`
      : `Large activation: ~${mb} MB/sample`,
    message: others > 0
      ? `"${top.comp.name}" outputs ${(top.elements / 1_000_000).toFixed(1)}M elements (~${mb} MB float32/sample), and ${others} more layer${others !== 1 ? 's' : ''} carry similarly large tensors downstream of the same oversized dimension. At batch_size=32 the largest layer alone requires ~${mb * 32} MB of activation memory.`
      : `"${top.comp.name}" outputs ${(top.elements / 1_000_000).toFixed(1)}M elements (~${mb} MB float32/sample). At batch_size=32 this single layer requires ~${mb * 32} MB of activation memory.`,
    affectedIds: offenders.map(o => o.comp.id),
    suggestion: 'Shrink the oversized input dimension (sequence length / spatial size), or add pooling / strided convolutions before the first large layer. Use AMP (float16) to halve activation memory.',
  }];
};

// ── Transformer-specific rules ────────────────────────────────────────────────

/** R15 — MoE without auxiliary loss reminder.
 *
 * One finding per model, not per layer. The advice is identical for every MoE
 * layer in a graph and is about the training loop rather than any one node, so
 * emitting it 53 times across the gallery (four on Jamba alone) buried the
 * findings that were about the graph. Every layer is still named in
 * affectedIds, so the canvas highlights all of them. */
const moeNoAuxLoss: RuleFn = (model) => {
  const moes = model.components.filter(c => c.type === 'moeLayer');
  if (moes.length === 0) return [];
  const many = moes.length > 1;
  return [{
    id: `moe-aux-${moes[0].id}`, ruleId: 'moe-no-aux-loss',
    severity: 'info' as const, category: 'pattern',
    title: many
      ? `${moes.length} MoE layers: add auxiliary load-balancing loss`
      : `MoE "${moes[0].name}": add auxiliary load-balancing loss`,
    message: `MoE layers require an auxiliary router z-loss + load-balance loss during training to prevent expert collapse. This is not visible in the architecture diagram but must be in the training loop.${many ? ` Applies to all ${moes.length}: ${moes.map(c => c.name).join(', ')}.` : ''}`,
    affectedIds: moes.map(c => c.id),
    suggestion: `Add a note on ${many ? 'these layers' : 'this layer'}. Typical aux_loss coefficient: 1e-2 (Mixtral/Switch Transformer).`,
  }];
};

/** R16 — GQA numHeads must be divisible by numKVHeads */
const gqaHeadMismatch: RuleFn = (model) => {
  return model.components
    .filter(c => c.type === 'groupedQueryAttention')
    .filter(c => {
      const H = Number(c.params.numHeads) || 32;
      const Hkv = Number(c.params.numKVHeads) || 8;
      return H % Hkv !== 0;
    })
    .map(c => {
      const H = Number(c.params.numHeads) || 32;
      const Hkv = Number(c.params.numKVHeads) || 8;
      const snapped = largestDivisorAtMost(H, Hkv);
      return {
        id: `gqa-mismatch-${c.id}`, ruleId: 'gqa-head-mismatch',
        severity: 'error' as const, category: 'structure',
        title: `GQA "${c.name}": numHeads not divisible by numKVHeads`,
        message: `numHeads (${H}) must be divisible by numKVHeads (${Hkv}) for grouped-query attention to work correctly.`,
        affectedIds: [c.id],
        suggestion: `Set numKVHeads to a divisor of ${H}, e.g. ${snapped}.`,
        fix: {
          kind: 'update-params' as const,
          componentId: c.id,
          params: { numKVHeads: snapped },
          label: `Set numKVHeads to ${snapped}`,
        },
      };
    });
};

/** R17 — SwiGLU intermediateSize convention */
const swigluDimConvention: RuleFn = (model) => {
  return model.components
    .filter(c => c.type === 'swiglu')
    .filter(c => {
      const D = Number(c.params.embedDim ?? c.params.inFeatures) || 4096;
      const I = Number(c.params.intermediateSize ?? c.params.hiddenFeatures ?? c.params.ffDim);
      if (!I) return false;
      const ratio = I / D;
      return ratio < SWIGLU_RATIO_MIN || ratio > SWIGLU_RATIO_MAX;
    })
    .map(c => {
      const D = Number(c.params.embedDim ?? c.params.inFeatures) || 4096;
      const I = Number(c.params.intermediateSize ?? c.params.hiddenFeatures ?? c.params.ffDim) || 0;
      const recommended = Math.round(Math.round(D * 8 / 3 / 256) * 256);
      return {
        id: `swiglu-dim-${c.id}`, ruleId: 'swiglu-dim-convention',
        severity: 'info' as const, category: 'performance',
        title: `SwiGLU "${c.name}": intermediateSize looks non-standard`,
        message: `LLaMA uses intermediateSize ≈ ⌊(8/3 × D) / 256⌋ × 256. Current: ${I} (${(I / D).toFixed(2)}× embedDim). Expected: ~${recommended}.`,
        affectedIds: [c.id],
        suggestion: `Set intermediateSize to ${recommended} for embedDim=${D}.`,
      };
    });
};

/** R18 — Conv feeds directly into Linear with no Flatten / pooling in between */
const CONV_TYPES = new Set([
  'conv1d', 'conv2d', 'conv3d',
  'depthwiseConv2d', 'separableConv2d', 'transposeConv2d',
]);
const linearAfterConvNoFlatten: RuleFn = (model) => {
  const byId = new Map(model.components.map(c => [c.id, c]));
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    const from = byId.get(conn.from);
    const to   = byId.get(conn.to);
    if (!from || !to) continue;
    if (CONV_TYPES.has(from.type) && to.type === 'linear') {
      issues.push({
        id: `conv-linear-${conn.id}`,
        ruleId: 'linear-after-conv-no-flatten',
        severity: 'error',
        category: 'structure',
        title: `Conv feeds Linear without flattening: "${from.name}" → "${to.name}"`,
        message: `"${from.name}" (${from.type}) outputs a multi-dimensional feature map but connects straight into "${to.name}" (Linear), which expects a flat [batch, features] tensor. At runtime this raises a shape error (or silently mis-multiplies the spatial dims).`,
        affectedIds: [from.id, to.id],
        suggestion: 'Insert a Flatten (keep spatial info) or a Global Average Pool (collapse spatial dims) between the convolution and the Linear layer.',
        fix: {
          kind: 'insert-on-connection',
          connectionId: conn.id,
          componentType: 'flatten',
          label: `Insert Flatten between "${from.name}" and "${to.name}"`,
        },
      });
    }
  }
  return issues;
};

/** R19 — Two activation functions wired back-to-back */
const redundantActivation: RuleFn = (model) => {
  const byId = new Map(model.components.map(c => [c.id, c]));
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    const from = byId.get(conn.from);
    const to   = byId.get(conn.to);
    if (!from || !to) continue;
    if (ACTIVATION_TYPES.has(from.type) && ACTIVATION_TYPES.has(to.type)) {
      const same = from.type === to.type;
      issues.push({
        id: `redundant-act-${conn.id}`,
        ruleId: 'redundant-activation',
        severity: 'warning',
        category: 'ordering',
        title: `Back-to-back activations: "${from.name}" → "${to.name}"`,
        message: same
          ? `"${from.name}" and "${to.name}" are both ${from.type}. Applying the same activation twice adds compute but no expressivity, almost always a duplicated line.`
          : `"${from.name}" (${from.type}) feeds straight into "${to.name}" (${to.type}). Stacking two activations with no Linear/Conv between them is rarely intended, e.g. a ReLU before a Softmax clips logits to ≥ 0 and distorts the output distribution.`,
        affectedIds: [from.id, to.id],
        suggestion: 'Remove one activation, or insert the Linear/Conv/Norm layer that belongs between them.',
      });
    }
  }
  return issues;
};

/** R20 — Two Linear layers connected with no activation between them */
const consecutiveLinearNoActivation: RuleFn = (model) => {
  const byId = new Map(model.components.map(c => [c.id, c]));
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    const from = byId.get(conn.from);
    const to   = byId.get(conn.to);
    if (!from || !to) continue;
    if (from.type === 'linear' && to.type === 'linear') {
      issues.push({
        id: `consecutive-linear-${conn.id}`,
        ruleId: 'consecutive-linear-no-activation',
        severity: 'info',
        category: 'pattern',
        title: `Linear → Linear with no activation: "${from.name}" → "${to.name}"`,
        message: `"${from.name}" feeds directly into "${to.name}" with no activation between them. Two stacked linear maps collapse into one (W₂·W₁), so the extra layer costs parameters but adds no representational power.`,
        affectedIds: [from.id, to.id],
        suggestion: 'Add a non-linearity (ReLU/GELU) between them. If this is a deliberate low-rank / factorized projection (down-proj → up-proj), this hint is safe to ignore.',
      });
    }
  }
  return issues;
};

/** R21 — Dropout placed immediately before the Output node */
const dropoutAtOutput: RuleFn = (model) => {
  const outputNode = model.components.find(c => c.type === 'output');
  if (!outputNode) return [];
  const byId = new Map(model.components.map(c => [c.id, c]));
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model).filter(c => c.to === outputNode.id)) {
    const from = byId.get(conn.from);
    if (!from || from.type !== 'dropout') continue;
    issues.push({
      id: `dropout-output-${conn.id}`,
      ruleId: 'dropout-at-output',
      severity: 'warning',
      category: 'ordering',
      title: `Dropout immediately before Output: "${from.name}"`,
      message: `"${from.name}" (Dropout) is the last layer before Output. In training it randomly zeroes the final logits themselves, injecting noise straight into the loss; at eval it is a no-op, so train and eval behaviour diverge. Dropout belongs before the final projection, not after it.`,
      affectedIds: [from.id, outputNode.id],
      suggestion: 'Move the Dropout before the final Linear/Conv that produces the logits.',
    });
  }
  return issues;
};

/** R22 — Convolution whose stride is larger than its kernel size */
// Downsampling convs only; transposeConv2d uses stride as an upsample factor, so
// stride > kernel is normal there and must not flag.
const STRIDED_CONV_TYPES = new Set([
  'conv1d', 'conv2d', 'conv3d', 'depthwiseConv1d', 'depthwiseConv2d', 'separableConv2d',
]);
// A 1×1 conv on a residual skip path is the second legitimate exception, and it
// is not a rare one: it is `downsample` in every torchvision ResNet, where the
// shortcut has to match a main branch that changed both channels and stride. It
// looks identical to the typo this rule catches (kernel 1, stride 2) and it is
// not one. The information argument does not apply either: the main branch of
// that block already reads every pixel, and the shortcut exists only to carry
// the residual into a shape the add will accept. Flagging it meant the most
// cited CNN in existence loaded with a caution against its own reference
// implementation.
const RESIDUAL_PASSTHROUGH = new Set<string>(['batchNorm', 'layerNorm', 'groupNorm', 'instanceNorm']);
const ELEMENTWISE_MERGE_TYPES = new Set<string>(['add', 'multiply', 'mean']);
function isProjectionShortcut(model: ModelArchitecture, convId: string, kernel: number): boolean {
  if (kernel !== 1) return false;
  const byId = new Map(model.components.map(c => [c.id, c]));
  // conv → [norm] → merge. Two hops is the whole shape of a shortcut; anything
  // longer is a real branch and gets judged on its own merits.
  let frontier = [convId];
  for (let hop = 0; hop < 3 && frontier.length; hop++) {
    const next: string[] = [];
    for (const id of frontier) {
      for (const e of model.connections.filter(x => x.from === id)) {
        const to = byId.get(e.to);
        if (!to) continue;
        if (ELEMENTWISE_MERGE_TYPES.has(to.type)) return true;
        if (RESIDUAL_PASSTHROUGH.has(to.type)) next.push(to.id);
      }
    }
    frontier = next;
  }
  return false;
}

const convStrideGtKernel: RuleFn = (model) => {
  return model.components
    .filter(c => STRIDED_CONV_TYPES.has(c.type))
    .map(c => ({ c, k: Number(c.params.kernelSize), s: Number(c.params.stride) }))
    .filter(({ k, s }) => Number.isFinite(k) && Number.isFinite(s) && k > 0 && s > k)
    .filter(({ c, k }) => !isProjectionShortcut(model, c.id, k))
    .map(({ c, k, s }) => ({
      id: `conv-stride-gt-kernel-${c.id}`,
      ruleId: 'conv-stride-gt-kernel',
      severity: 'warning' as IssueSeverity,
      category: 'structure' as IssueCategory,
      title: `Conv stride exceeds kernel: "${c.name}"`,
      message: `"${c.name}" has stride ${s} > kernelSize ${k}. Each step the kernel jumps ${s - k} pixel(s) past its own footprint, so a band of the input is never read, a silent loss of information. Non-overlapping patches use stride == kernel (e.g. ViT 16/16); stride > kernel is almost always a typo.`,
      affectedIds: [c.id],
      suggestion: `Set stride ≤ kernelSize (${k}); use stride == kernelSize for non-overlapping patches.`,
    }));
};

/** R23 — A flattened / linear (non-spatial) tensor fed straight into a Conv */
// Mirror of R18 (conv → linear): a Conv needs a [C, H, W] feature map, but
// Flatten / Linear emit a flat [batch, features] vector. transposeConv2d is
// excluded as a `to` because generators legitimately do Linear → reshape →
// ConvTranspose (the reshape is often implicit and not a graph node).
const SPATIAL_CONV_TYPES = new Set([
  'conv1d', 'conv2d', 'conv3d', 'depthwiseConv1d', 'depthwiseConv2d', 'separableConv2d',
]);
const nonSpatialIntoConv: RuleFn = (model) => {
  const byId = new Map(model.components.map(c => [c.id, c]));
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    const from = byId.get(conn.from);
    const to   = byId.get(conn.to);
    if (!from || !to) continue;
    if ((from.type === 'flatten' || from.type === 'linear') && SPATIAL_CONV_TYPES.has(to.type)) {
      issues.push({
        id: `non-spatial-into-conv-${conn.id}`,
        ruleId: 'non-spatial-into-conv',
        severity: 'warning',
        category: 'structure',
        title: `Non-spatial tensor into Conv: "${from.name}" → "${to.name}"`,
        message: `"${from.name}" (${from.type}) emits a flat [batch, features] vector, but "${to.name}" (${to.type}) expects a [channels, …spatial] feature map. The forward pass raises a shape error unless the dimensions are restored first.`,
        affectedIds: [from.id, to.id],
        suggestion: 'Insert a Reshape / Unflatten to rebuild the spatial dims before the convolution.',
      });
    }
  }
  return issues;
};

/** R24 — Two normalization layers wired back-to-back */
const doubleNorm: RuleFn = (model) => {
  const byId = new Map(model.components.map(c => [c.id, c]));
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    const from = byId.get(conn.from);
    const to   = byId.get(conn.to);
    if (!from || !to) continue;
    if (NORM_TYPES.has(from.type) && NORM_TYPES.has(to.type)) {
      issues.push({
        id: `double-norm-${conn.id}`,
        ruleId: 'double-norm',
        severity: 'info',
        category: 'pattern',
        title: `Back-to-back normalization: "${from.name}" → "${to.name}"`,
        message: `"${from.name}" (${from.type}) feeds directly into "${to.name}" (${to.type}). Normalizing an already-normalized tensor is redundant, the second layer mostly re-centres/re-scales what the first produced and just burns its own learnable parameters.`,
        affectedIds: [from.id, to.id],
        suggestion: 'Keep a single normalization layer here, or move one of them next to the layer whose activations it should stabilize.',
      });
    }
  }
  return issues;
};

/** R25 — Two positional encodings on ONE stream.
 *
 * Counting them was wrong. Two PE layers in a graph is not a defect by itself:
 * CLIP positions its vision tower and its text tower separately, Whisper
 * positions the encoder and the decoder, and every dual-tower retrieval model
 * does the same. Both were flagged, which is the expensive kind of wrong,
 * because a rule that fires on correct architectures teaches people to dismiss
 * the whole advisor.
 *
 * What actually double-counts position is two schemes on the same tensor. So
 * the question is reachability, not arithmetic: flag a pair only when one PE
 * can reach the other through the graph. */
const duplicatePositionalEncoding: RuleFn = (model) => {
  const pes = model.components.filter(c => PE_TYPES.has(c.type));
  if (pes.length < 2) return [];

  const outgoing = new Map<string, string[]>();
  for (const conn of observedEdges(model)) {
    const list = outgoing.get(conn.from);
    if (list) list.push(conn.to);
    else outgoing.set(conn.from, [conn.to]);
  }
  const peById = new Map(pes.map(c => [c.id, c]));

  for (const pe of pes) {
    const seen = new Set<string>([pe.id]);
    const stack = [...(outgoing.get(pe.id) ?? [])];
    while (stack.length > 0) {
      const id = stack.pop() as string;
      if (seen.has(id)) continue;
      seen.add(id);
      const downstream = peById.get(id);
      if (downstream) {
        return [{
          id: 'duplicate-positional-encoding',
          ruleId: 'duplicate-positional-encoding',
          severity: 'info',
          category: 'pattern',
          title: 'Position injected twice on one stream',
          message: `"${pe.name}" (${pe.type}) and "${downstream.name}" (${downstream.type}) both add position to the same tensor. Stacking absolute + rotary, or two of the same, double-counts position and tends to hurt more than help. Separate towers with one each (a vision and a text branch, an encoder and a decoder) are not this.`,
          affectedIds: [pe.id, downstream.id],
          suggestion: 'Keep a single positional scheme on this path: sinusoidal OR learned OR RoPE / ALiBi.',
        }];
      }
      stack.push(...(outgoing.get(id) ?? []));
    }
  }
  return [];
};

/** R26 — A spatial pooling layer fed straight into a Linear with no flatten */
// Global pools (globalAvgPool*) already collapse spatial dims to [C], so a Linear
// after them is fine; only pools that KEEP spatial dims are flagged.
const SPATIAL_POOL_TYPES = new Set([
  'maxpool2d', 'avgpool2d', 'maxpool1d', 'avgpool1d', 'adaptiveMaxPool2d', 'adaptiveAvgPool2d',
]);
const poolIntoLinearNoFlatten: RuleFn = (model) => {
  const byId = new Map(model.components.map(c => [c.id, c]));
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    const from = byId.get(conn.from);
    const to   = byId.get(conn.to);
    if (!from || !to) continue;
    if (SPATIAL_POOL_TYPES.has(from.type) && to.type === 'linear') {
      issues.push({
        id: `pool-into-linear-${conn.id}`,
        ruleId: 'pool-into-linear-no-flatten',
        severity: 'warning',
        category: 'structure',
        title: `Pooling feeds Linear without flattening: "${from.name}" → "${to.name}"`,
        message: `"${from.name}" (${from.type}) still carries [channels, …spatial] dims, but "${to.name}" (Linear) expects a flat [batch, features] tensor. At runtime this raises a shape error.`,
        affectedIds: [from.id, to.id],
        suggestion: 'Insert a Flatten (keep spatial info) or a Global Average Pool (collapse spatial dims) between the pooling and the Linear layer.',
        fix: {
          kind: 'insert-on-connection',
          connectionId: conn.id,
          componentType: 'flatten',
          label: `Insert Flatten between "${from.name}" and "${to.name}"`,
        },
      });
    }
  }
  return issues;
};

/** R27 — A Flatten fed directly into an attention layer */
const flattenIntoAttention: RuleFn = (model) => {
  const byId = new Map(model.components.map(c => [c.id, c]));
  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    const from = byId.get(conn.from);
    const to   = byId.get(conn.to);
    if (!from || !to) continue;
    if (from.type === 'flatten' && ATTENTION_TYPES.has(to.type)) {
      issues.push({
        id: `flatten-into-attention-${conn.id}`,
        ruleId: 'flatten-into-attention',
        severity: 'warning',
        category: 'structure',
        title: `Flatten before attention: "${from.name}" → "${to.name}"`,
        message: `"${from.name}" (Flatten) collapses the sequence dimension into one long vector, but "${to.name}" (${to.type}) attends over a [sequence, dim] tensor. Flattening first leaves a length-1 sequence, so attention has nothing to relate.`,
        affectedIds: [from.id, to.id],
        suggestion: 'Remove the Flatten before attention; keep the [sequence, dim] layout and flatten (or pool) only after the attention stack.',
      });
    }
  }
  return issues;
};

/** R28 — ConvTranspose with kernelSize not divisible by stride (checkerboard) */
const transposeConvCheckerboard: RuleFn = (model) => {
  return model.components
    .filter(c => c.type === 'transposeConv2d')
    .map(c => ({ c, k: Number(c.params.kernelSize), s: Number(c.params.stride) }))
    .filter(({ k, s }) => Number.isFinite(k) && Number.isFinite(s) && s > 1 && k % s !== 0)
    .map(({ c, k, s }) => ({
      id: `transposeconv-checkerboard-${c.id}`,
      ruleId: 'transposeconv-checkerboard',
      severity: 'info' as IssueSeverity,
      category: 'pattern' as IssueCategory,
      title: `Checkerboard risk: "${c.name}"`,
      message: `ConvTranspose "${c.name}" has kernelSize ${k} not divisible by stride ${s}. The uneven kernel overlap during upsampling deposits more weight on some output pixels than others, producing checkerboard artifacts.`,
      affectedIds: [c.id],
      suggestion: `Make kernelSize a multiple of stride (e.g. ${s * Math.max(2, Math.round(k / s))}), or upsample with Upsample + Conv (resize-convolution) instead.`,
    }));
};

/** R29 — GroupNorm whose channel count is not divisible by numGroups */
const groupNormDivisibility: RuleFn = (model) => {
  const issues: AdvisorIssue[] = [];
  for (const c of model.components) {
    if (c.type !== 'groupNorm') continue;
    const groups = Number(c.params.numGroups);
    // Channels: explicit constructor arg (code import) or inferred input shape (canvas).
    const channels = Number(
      c.params.numChannels ?? (Array.isArray(c.inputShape) ? c.inputShape[0] : undefined),
    );
    if (!Number.isFinite(groups) || !Number.isFinite(channels) || groups <= 0 || channels <= 0) continue;
    if (channels % groups !== 0) {
      const divisor = [1, 2, 4, 8, 16, 32].filter(d => channels % d === 0).pop() ?? 1;
      issues.push({
        id: `groupnorm-divisibility-${c.id}`,
        ruleId: 'groupnorm-divisibility',
        severity: 'error',
        category: 'structure',
        title: `GroupNorm "${c.name}": channels not divisible by numGroups`,
        message: `GroupNorm "${c.name}" has numGroups=${groups} but ${channels} channels. ${channels} % ${groups} = ${channels % groups}; PyTorch requires the channel count to be an exact multiple of numGroups.`,
        affectedIds: [c.id],
        suggestion: `Set numGroups to a divisor of ${channels}, e.g. ${divisor}.`,
        fix: {
          kind: 'update-params',
          componentId: c.id,
          params: { numGroups: divisor },
          label: `Set numGroups to ${divisor}`,
        },
      });
    }
  }
  return issues;
};

/** R30 — A single Linear layer with an enormous parameter count */
const hugeLinearParams: RuleFn = (model) => {
  const issues: AdvisorIssue[] = [];
  for (const c of model.components) {
    if (c.type !== 'linear') continue;
    const outF = Number(c.params.outFeatures);
    const inF = Number(
      c.params.inFeatures ?? (Array.isArray(c.inputShape) ? c.inputShape[c.inputShape.length - 1] : undefined),
    );
    if (!Number.isFinite(inF) || !Number.isFinite(outF) || inF <= 0 || outF <= 0) continue;
    const count = inF * outF;
    if (count > LARGE_LINEAR_MAX_PARAMS) {
      const gb = (count * 4 / 1_073_741_824).toFixed(1);
      issues.push({
        id: `huge-linear-${c.id}`,
        ruleId: 'huge-linear-params',
        severity: 'warning',
        category: 'performance',
        title: `Very large Linear: "${c.name}" (~${Math.round(count / 1e6)}M params)`,
        message: `Linear "${c.name}" is ${inF} × ${outF} = ${Math.round(count / 1e6)}M parameters (~${gb} GB float32). A single dense layer this large usually means a feature map was flattened without pooling first; embedding / vocab-projection heads are the expected exception.`,
        affectedIds: [c.id],
        suggestion: 'Add a Global Average Pool or more downsampling before the Linear, or factorize it (low-rank / bottleneck projection).',
      });
    }
  }
  return issues;
};

/**
 * R31 — LLM-scale stack on full multi-head attention. At real model scale the
 * KV cache, not the weights, dominates serving memory, so production LLMs use
 * grouped-query or latent attention. This is design advice (a tradeoff, not a
 * bug), so it is INFO and deliberately gated hard: it only fires on a genuine
 * transformer stack (≥ MHA_SERVING_MIN_LAYERS attention layers) at LLM width
 * (embedDim ≥ MHA_SERVING_MIN_DIM) that uses full MHA everywhere — never on a
 * toy transformer, and never when GQA or MLA is already present.
 */
const MHA_SERVING_MIN_LAYERS = 6;
const MHA_SERVING_MIN_DIM = 2048;
const MHA_FAMILY = new Set(['multiHeadAttention', 'selfAttention', 'causalAttention']);

const fullMhaServingCost: RuleFn = (model) => {
  // Already using a reduced-cache scheme anywhere → nothing to advise.
  if (model.components.some(c => c.type === 'mla')) return [];
  const reducedGqa = model.components.some(c =>
    c.type === 'groupedQueryAttention' &&
    Number(c.params.numKVHeads) > 0 &&
    Number(c.params.numKVHeads) < Number(c.params.numHeads ?? c.params.numKVHeads),
  );
  if (reducedGqa) return [];

  // Count full-MHA attention layers and grab a representative embedDim.
  const mhaLayers = model.components.filter(c => {
    if (MHA_FAMILY.has(c.type)) return true;
    // A GQA layer with numKVHeads == numHeads (or unset) IS full MHA.
    if (c.type === 'groupedQueryAttention') {
      const q = Number(c.params.numHeads);
      const kv = Number(c.params.numKVHeads);
      return !(kv > 0 && q > 0 && kv < q);
    }
    return false;
  });
  if (mhaLayers.length < MHA_SERVING_MIN_LAYERS) return [];

  const dims = mhaLayers
    .map(c => Number(c.params.embedDim ?? c.params.hiddenDim ?? c.params.dModel))
    .filter(d => Number.isFinite(d) && d > 0);
  if (dims.length === 0) return [];
  const embedDim = Math.round(dims.reduce((a, b) => a + b, 0) / dims.length);
  if (embedDim < MHA_SERVING_MIN_DIM) return [];

  // fp16 KV cache per token across the counted layers: 2 (K+V) × dim × 2 bytes.
  const kvPerTokenKB = (mhaLayers.length * 2 * embedDim * 2) / 1024;
  return [{
    id: 'full-mha-serving',
    ruleId: 'full-mha-serving-cost',
    severity: 'info',
    category: 'performance',
    title: `Full multi-head attention at LLM scale (~${kvPerTokenKB.toFixed(0)} KB/token KV cache)`,
    message: `${mhaLayers.length} attention layers at embedDim ${embedDim} cache full per-head K/V: about ${kvPerTokenKB.toFixed(0)} KB per token at fp16, which dominates memory at long context. Grouped-query attention (e.g. 8:1) would cut this ~8×; multi-head latent attention (MLA) shrinks it ~10× or more. This is the move production LLMs make; it does not change the parameter count.`,
    affectedIds: mhaLayers.map(c => c.id),
    suggestion: 'Switch attention to groupedQueryAttention (set numKVHeads below numHeads, e.g. numHeads/4) or mla (a low-rank cached latent).',
  }];
};

// ── Training-recipe rules (R32–R35) ──────────────────────────────────────────
// The rules above stop at graph topology. These four reach into the training
// recipe where the graph makes the recipe checkable: initialization vs the
// activations actually present, depth-scaled init on deep transformer stacks,
// the LM-head/vocab contract, and the serving KV budget at a reference context.

const SATURATING_ACTIVATIONS = new Set(['sigmoid', 'tanh']);
const WEIGHTED_INIT_TYPES = new Set([
  'linear', 'conv1d', 'conv2d', 'conv3d',
  'depthwiseConv2d', 'separableConv2d', 'transposeConv2d',
]);

/** R32 — He/Kaiming default init feeding a saturating activation */
const initActivationMismatch: RuleFn = (model) => {
  const byId = new Map(model.components.map(c => [c.id, c]));
  const affected: string[] = [];
  const actNames = new Set<string>();
  for (const conn of observedEdges(model)) {
    const from = byId.get(conn.from);
    const to = byId.get(conn.to);
    if (!from || !to) continue;
    if (WEIGHTED_INIT_TYPES.has(from.type) && SATURATING_ACTIVATIONS.has(to.type)) {
      affected.push(from.id, to.id);
      actNames.add(to.type);
    }
  }
  if (affected.length === 0) return [];
  return [{
    id: 'init-activation-mismatch',
    ruleId: 'init-activation-mismatch',
    severity: 'info',
    category: 'pattern',
    title: `Default init assumes ReLU, but ${[...actNames].join('/')} follows`,
    message: 'PyTorch initializes Linear/Conv with Kaiming (He) init, which is derived for ReLU-family activations. Feeding a saturating activation (sigmoid/tanh) from a He-initialized layer starts training in the saturated tails, shrinking early gradients.',
    affectedIds: [...new Set(affected)],
    suggestion: 'Initialize these layers with Xavier instead: nn.init.xavier_uniform_(w, gain=nn.init.calculate_gain("sigmoid"|"tanh")), or switch the activation to a ReLU-family one.',
  }];
};

/** R33 — Deep attention stack without depth-scaled initialization */
const deepAttentionDefaultInit: RuleFn = (model) => {
  const attn = model.components.filter(c => ATTENTION_TYPES.has(c.type));
  if (attn.length < SCALED_INIT_MIN_ATTENTION_LAYERS) return [];
  const advice = getInitAdvice('causalAttention');
  return [{
    id: 'deep-attention-default-init',
    ruleId: 'deep-attention-default-init',
    severity: 'info',
    category: 'pattern',
    title: `${attn.length} attention layers: use depth-scaled init`,
    message: `At ${attn.length} stacked attention layers, residual-branch outputs add up; unscaled init lets activation variance grow with depth. GPT-2/LLaMA-family models scale the residual projections by depth${advice ? ` (${advice.formula})` : ''}.`,
    affectedIds: attn.map(c => c.id),
    suggestion: advice
      ? `Scale residual output projections by depth: ${advice.pyTorch}`
      : 'Scale residual output projections by 1/sqrt(2 · numLayers).',
  }];
};

/** R34 — LM head width disagrees with the embedding vocab */
const lmHeadVocabMismatch: RuleFn = (model) => {
  const vocabs = model.components
    .filter(c => c.type === 'embedding')
    .map(c => Number(c.params.vocabSize))
    .filter(v => Number.isFinite(v) && v > 0);
  if (vocabs.length === 0) return [];
  if (!model.components.some(c => ATTENTION_TYPES.has(c.type))) return [];

  const byId = new Map(model.components.map(c => [c.id, c]));
  const outputIds = new Set(model.components.filter(c => c.type === 'output').map(c => c.id));
  if (outputIds.size === 0) return [];

  const issues: AdvisorIssue[] = [];
  for (const conn of observedEdges(model)) {
    if (!outputIds.has(conn.to)) continue;
    const head = byId.get(conn.from);
    if (!head || head.type !== 'linear') continue;
    const out = Number(head.params.outFeatures);
    if (!Number.isFinite(out) || out <= 0) continue;
    if (vocabs.includes(out)) continue;
    issues.push({
      id: `lm-head-vocab-${head.id}`,
      ruleId: 'lm-head-vocab-mismatch',
      severity: 'info',
      category: 'structure',
      title: `Head projects to ${out}, embedding vocab is ${vocabs[0]}`,
      message: `"${head.name}" feeds the output with outFeatures ${out}, but the embedding vocabulary is ${vocabs.join('/')}. For a language model the head must project back to vocab size (and is usually weight-tied to the embedding). If this is a classifier head over ${out} classes, ignore.`,
      affectedIds: [head.id],
      suggestion: `If this model predicts tokens, set outFeatures to ${vocabs[0]} and consider tying the head to the embedding weights.`,
    });
  }
  return issues;
};

/** R35 — KV cache blows the serving budget at the reference context */
const kvCacheContextBudget: RuleFn = (model) => {
  let perTokenBytes = 0;
  const affected: string[] = [];
  for (const c of model.components) {
    if (!ATTENTION_TYPES.has(c.type) || c.type === 'mla') continue; // MLA caches a small latent
    const embedDim = Number(c.params.embedDim ?? c.params.hiddenDim ?? c.params.dModel);
    const numHeads = Number(c.params.numHeads);
    if (!Number.isFinite(embedDim) || embedDim <= 0) continue;
    const kvHeads = c.type === 'groupedQueryAttention' &&
      Number(c.params.numKVHeads) > 0 && Number(c.params.numKVHeads) < numHeads
        ? Number(c.params.numKVHeads)
        : numHeads;
    const headDim = Number.isFinite(numHeads) && numHeads > 0 ? embedDim / numHeads : embedDim;
    const kvWidth = Number.isFinite(kvHeads) && kvHeads > 0 ? kvHeads * headDim : embedDim;
    perTokenBytes += 2 /* K+V */ * kvWidth * 2 /* fp16 */;
    affected.push(c.id);
  }
  if (perTokenBytes === 0) return [];
  const totalGB = (perTokenBytes * KV_BUDGET_CONTEXT_TOKENS) / 1e9;
  if (totalGB <= KV_BUDGET_MAX_GB) return [];
  return [{
    id: 'kv-cache-context-budget',
    ruleId: 'kv-cache-context-budget',
    severity: 'warning',
    category: 'performance',
    title: `KV cache ≈ ${totalGB.toFixed(1)} GB at ${KV_BUDGET_CONTEXT_TOKENS.toLocaleString()} tokens (fp16, 1 sequence)`,
    message: `Across ${affected.length} attention layers this design caches ${(perTokenBytes / 1024).toFixed(0)} KB per token, so a single ${KV_BUDGET_CONTEXT_TOKENS.toLocaleString()}-token sequence needs ~${totalGB.toFixed(1)} GB of KV cache before weights or activations. That exceeds the ${KV_BUDGET_MAX_GB} GB budget this rule assumes for serving headroom.`,
    affectedIds: affected,
    suggestion: 'Cut KV width: raise the GQA ratio (fewer numKVHeads), switch to MLA, reduce depth or embedDim, or accept a shorter serving context.',
  }];
};

// ── Rule registry ─────────────────────────────────────────────────────────────

const ALL_RULES: RuleFn[] = [
  noInputNode,        // R01 structure  error
  noOutputNode,       // R02 structure  warning
  isolatedComponents, // R03 structure  warning
  deadEnds,           // R04 structure  warning
  bnAfterActivation,  // R05 ordering   warning
  dropoutBeforeBN,    // R06 ordering   info
  outputActivation,   // R07 ordering   info
  bnAtOutput,         // R08 ordering   warning
  deepNoResidual,     // R09 pattern    warning
  attentionNoPE,      // R10 pattern    warning
  vanishingGradientRisk, // R11 pattern info
  deepNoNorm,         // R12 pattern    info
  highDropout,        // R13 performance warning
  largeActivation,    // R14 performance warning
  moeNoAuxLoss,       // R15 pattern    info
  gqaHeadMismatch,    // R16 structure  error
  swigluDimConvention,// R17 performance info
  linearAfterConvNoFlatten, // R18 structure error
  redundantActivation,      // R19 ordering   warning
  consecutiveLinearNoActivation, // R20 pattern info
  dropoutAtOutput,          // R21 ordering   warning
  convStrideGtKernel,       // R22 structure  warning
  nonSpatialIntoConv,       // R23 structure  warning
  doubleNorm,               // R24 pattern    info
  duplicatePositionalEncoding, // R25 pattern info
  poolIntoLinearNoFlatten,  // R26 structure  warning
  flattenIntoAttention,     // R27 structure  warning
  transposeConvCheckerboard, // R28 pattern   info
  groupNormDivisibility,    // R29 structure  error
  hugeLinearParams,         // R30 performance warning
  fullMhaServingCost,       // R31 performance info
  initActivationMismatch,   // R32 pattern    info
  deepAttentionDefaultInit, // R33 pattern    info
  lmHeadVocabMismatch,      // R34 structure  info
  kvCacheContextBudget,     // R35 performance warning
  jepaTargetNeedsStopGrad,  // R36 pattern    warning
  matryoshkaDimsExceedWidth,// R37 structure  error
];

/**
 * Stable list of every ruleId the advisor can emit. Consumed by the CI lint
 * action (so it knows which findings come from the shared graph engine vs. its
 * own code-level regex rules) and asserted against public/rules.html by
 * lintEngine.test.ts so the documented catalogue can never silently drift.
 */
export const ADVISOR_RULE_IDS: string[] = [
  'no-input-node',
  'no-output-node',
  'isolated-components',
  'dead-end',
  'bn-after-activation',
  'dropout-before-bn',
  'output-activation',
  'bn-at-output',
  'deep-no-residual',
  'attention-no-pe',
  'vanishing-gradient',
  'deep-no-norm',
  'high-dropout',
  'large-activation',
  'moe-no-aux-loss',
  'gqa-head-mismatch',
  'swiglu-dim-convention',
  'linear-after-conv-no-flatten',
  'redundant-activation',
  'consecutive-linear-no-activation',
  'dropout-at-output',
  'conv-stride-gt-kernel',
  'non-spatial-into-conv',
  'double-norm',
  'duplicate-positional-encoding',
  'pool-into-linear-no-flatten',
  'flatten-into-attention',
  'transposeconv-checkerboard',
  'groupnorm-divisibility',
  'huge-linear-params',
  'full-mha-serving-cost',
  'init-activation-mismatch',
  'deep-attention-default-init',
  'lm-head-vocab-mismatch',
  'kv-cache-context-budget',
  'jepa-target-no-stop-grad',
  'matryoshka-dims-exceed-width',
];

/**
 * Issue ids that exist only because the training corpus produced them, i.e.
 * findings no purely static reading of the graph would have suggested. Excluding
 * them reconstructs the verifier as it stood before that outcome was mined,
 * which is what makes "did the corpus make the verifier better?" a measurable
 * question instead of a claim (see scripts/rl-benchmark/CALIBRATION.md).
 *
 * Add an entry here the moment a rule's threshold or severity is set from
 * measured outcomes, and record its provenance in lib/ruleProvenance.ts.
 */
export const OUTCOME_MINED_ISSUE_IDS: readonly string[] = [
  // deep-no-norm's consecutive-conv-run trigger. Mined 2026-08-21 from n=15
  // designs, Spearman -0.53 of run length against relative trained accuracy.
  // The whole-net `deep-no-norm` info issue predates the corpus and stays.
  'deep-no-norm-conv-run',
];

export interface AdvisorOptions {
  /**
   * Drop issues with these ids. Post-filtering is exact for scoring purposes:
   * archScore counts only errors and warnings, so suppressing a warning here is
   * indistinguishable from the rule never having fired. It is NOT exact for
   * issue lists that care about info-severity findings, because a rule whose
   * mined branch fired may have skipped an info branch it would otherwise emit.
   */
  excludeIssueIds?: readonly string[];
}

// ── Public API ────────────────────────────────────────────────────────────────

/** Run all rules and return a flat, deduplicated list of issues. */
export function runAdvisorRules(model: ModelArchitecture, opts: AdvisorOptions = {}): AdvisorIssue[] {
  if (model.components.length === 0) return [];
  const issues: AdvisorIssue[] = [];
  for (const rule of ALL_RULES) {
    try {
      issues.push(...rule(model));
    } catch (e) {
      // Defensive: a buggy rule must not crash the advisor
      console.warn('[ArchitectureAdvisor] Rule error:', e);
    }
  }
  if (!opts.excludeIssueIds?.length) return issues;
  const drop = new Set(opts.excludeIssueIds);
  return issues.filter(i => !drop.has(i.id));
}

/**
 * Given all active issues, return the worst severity for a specific component.
 * Returns null if the component has no issues.
 */
export function getComponentIssueSeverity(
  compId: string,
  issues: AdvisorIssue[],
): IssueSeverity | null {
  let highest: IssueSeverity | null = null;
  for (const issue of issues) {
    if (!issue.affectedIds.includes(compId)) continue;
    if (issue.severity === 'error') return 'error';
    if (issue.severity === 'warning') highest = 'warning';
    else if (!highest) highest = 'info';
  }
  return highest;
}
