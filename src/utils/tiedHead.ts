/**
 * The LM head a tied model has but its graph does not.
 *
 * With `tie_word_embeddings`, the checkpoint stores one vocab x hidden matrix
 * and the model multiplies by it twice: once as the input embedding, once as
 * the output head. The Hugging Face converter emits no head node for these
 * (the parameter is already counted on the embedding, and an extra node would
 * move the structural fingerprint, which is param-blind and joins the ledger),
 * and marks the embedding `tiedHead: true` instead.
 *
 * The training-memory estimators still have to see the head's output: seq x
 * vocab logits per sample, the largest tensor in a small language model, kept
 * for backward and upcast to fp32 by the loss. Without it a tied Qwen3-0.6B or
 * Llama-3.2-1B was sized as if its last layer were hidden-wide. So both
 * estimators (`memoryTermsFor`, the formula `buildPlan` fits on, and
 * `trainingMemoryFor`, the liveness replay) call this first: it returns a copy
 * of the graph with a zero-parameter `linear` (`tied: true`) before the sink,
 * and its shape, exactly what an untied model's real head contributes. The
 * stored graph, its fingerprint, its layer count and its parameter count do
 * not change.
 *
 * `parallelLayout` has done the same for stage time and the loss stage's fp32
 * logits since #323 (it synthesises the head from the embedding's vocabulary
 * when the last unit has no logits), so this brings the single-card estimates
 * into line with it.
 */
import type { ModelArchitecture, MLComponent } from '@/types';

type ShapeEntry = { in?: number[] | null; out?: number[] | null } | undefined;
type Shapes = Map<string, ShapeEntry>;

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? v : null);

/** The embedding a tied model's head shares, or null when there is none or the graph already has a vocab-wide head. */
export function tiedHeadSource(model: ModelArchitecture): { embedding: MLComponent; vocab: number; dim: number } | null {
  const emb = model.components.find(c => c.type === 'embedding' && (c.params as Record<string, unknown> | undefined)?.tiedHead === true);
  if (!emb) return null;
  const p = emb.params as Record<string, unknown>;
  const vocab = num(p.vocabSize);
  const dim = num(p.embeddingDim);
  if (vocab == null || dim == null) return null;
  const hasHead = model.components.some(c => {
    if (!/^(linear|lmHead)$/.test(c.type)) return false;
    const q = (c.params ?? {}) as Record<string, unknown>;
    return num(q.outFeatures) === vocab;
  });
  return hasHead ? null : { embedding: emb, vocab, dim };
}

/**
 * The graph and shapes with the tied head inserted before the model's sink,
 * or the inputs unchanged when the model is not a tied model missing its head
 * or the sink's input shape is unknown.
 */
export function withTiedHead<S extends Shapes>(model: ModelArchitecture, shapes: S): { model: ModelArchitecture; shapes: S; added: boolean } {
  const src = tiedHeadSource(model);
  if (!src) return { model, shapes, added: false };
  const hasChildren = new Set((model.connections ?? []).map(e => e.from));
  const output = model.components.find(c => c.type === 'output');
  // The node that feeds the sink: the output node's parent, or the last
  // component nothing reads from.
  const feedEdge = output ? (model.connections ?? []).find(e => e.to === output.id) : undefined;
  const feeder = feedEdge
    ? model.components.find(c => c.id === feedEdge.from)
    : [...model.components].reverse().find(c => c.type !== 'stickyNote' && !hasChildren.has(c.id));
  if (!feeder) return { model, shapes, added: false };
  const inShape = (shapes.get(feeder.id)?.out ?? null) as number[] | null;
  if (!inShape || !inShape.length || inShape[inShape.length - 1] !== src.dim) return { model, shapes, added: false };

  const head: MLComponent = {
    id: `${src.embedding.id}::tied-head`, type: 'linear', name: 'LM_Head (tied)',
    position: { x: 0, y: 0 },
    params: { inFeatures: src.dim, outFeatures: src.vocab, bias: false, tied: true },
    inputs: [], outputs: [],
  } as MLComponent;
  const outShape = [...inShape.slice(0, -1), src.vocab];
  const connections = (model.connections ?? []).map(e => (feedEdge && e === feedEdge ? { ...e, from: head.id } : e));
  connections.push({ id: `${head.id}::in`, from: feeder.id, to: head.id, fromPort: 'bottom', toPort: 'top' } as (typeof connections)[number]);
  const at = output ? model.components.indexOf(output) : model.components.length;
  const components = [...model.components.slice(0, at), head, ...model.components.slice(at)];
  const next = new Map(shapes) as S;
  next.set(head.id, { in: inShape, out: outShape });
  if (output) next.set(output.id, { ...(shapes.get(output.id) ?? {}), in: outShape, out: outShape });
  return { model: { ...model, components, connections }, shapes: next, added: true };
}
