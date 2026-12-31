/**
 * Tensor fingerprints and what they say about a derivative's weights.
 *
 * The tensor index (outside git: a Modal Volume, `tensor-index.jsonl.gz`) holds, per model at a revision, the
 * first 16 hex of the sha256 of every tensor's raw bytes, written by
 * `scripts/tensor-index/modal_fingerprint.py` (Modal, streamed, nothing kept).
 * Two tables compare without either side's weights, which is how a model that
 * declares a `base_model` is placed against that base: byte-identical, head
 * only, a sparse edit, a broad change, a dtype cast, a requantization, or a
 * different structure.
 *
 * What a verdict does NOT say: a tensor hash is equal or not. "sparse" counts
 * whole tensors, so its element share is an upper bound (MIT's edit of
 * Qwen3.5-0.8B touched 64 columns of 2 tensors, 0.015% of elements, and reads
 * here as 2 of 488 tensors). Nothing here says what an edit does to behaviour.
 *
 * PURE.
 */

/** One row of the tensor index. `t` maps tensor name to [sha256 first 16 hex, element count, safetensors dtype]. */
export interface TensorIndexRow { repo: string; sha: string; at: string; t: Record<string, [string, number] | [string, number, string]> }

export type LineageVerdict = 'identical' | 'head-only' | 'sparse' | 'full' | 'recast' | 'requantized' | 'different-structure';

export interface WeightLineage {
  verdict: LineageVerdict;
  /** Tensors present on both sides after name alignment. */
  common: number;
  changed: number;
  onlyBase: number;
  onlyDerivative: number;
  /** Elements in changed tensors over elements in common tensors: an upper bound on the share actually edited. */
  changedElementShare: number;
  /**
   * Changed tensors whose dtype also changed (BF16 to F16, say). A cast changes
   * every byte, so their hashes cannot say whether the values were edited.
   */
  recast: number;
  /** The dtype pairs behind `recast`, e.g. ["BF16>F16"]. */
  casts: string[];
  /** Up to five changed tensor names (derivative spelling), sorted. For requantized: kept tensors that changed. */
  examples: string[];
  /**
   * Set when one side stores some layers in a quantized encoding the other does
   * not (AWQ, GPTQ, FP8, NVFP4, MXFP4, MLX): those layers cannot hash equal by
   * construction, so they are counted apart, and what can still be compared is
   * every tensor kept in its original encoding.
   */
  requant?: {
    direction: 'quantized' | 'dequantized' | 'converted'; layers: number; kept: number; keptChanged: number; keptRecast: number;
    /** Kinds of the unquantized tensors that changed at the same dtype, by name: norm, embedding, head, bias, router, other. */
    keptChangedKinds?: Record<string, number>;
  };
}

/** Name prefixes a re-export adds or drops without changing the tensor (Hub conventions seen in the index). */
export const NAME_PREFIXES = ['', 'model.', 'model.language_model.', 'language_model.model.', 'language_model.', 'transformer.', 'model.text_model.'];

/** Tensors that classification heads and output projections live in. A change confined to them is "head-only". */
export const HEAD_PATTERN = /(^|\.)(classifier|score|lm_head|pooler|qa_outputs|head|heads|output_layer)(\.|$)/;

/**
 * Tensor names a quantized encoding adds beside (or in place of) a layer's
 * weight: FP8 `weight_scale_inv`, NVFP4 `weight_scale` / `weight_scale_2` /
 * `input_scale`, AWQ and GPTQ `qweight` / `qzeros` / `scales` / `g_idx`, MLX
 * `scales` / `biases`, MXFP4 `_blocks` / `_scales`, compressed-tensors
 * `weight_packed` / `weight_shape`, bitsandbytes 4-bit `weight.absmax` /
 * `weight.quant_map` / `weight.quant_state.bitsandbytes__nf4` (and nested_*).
 * The capture strips to the layer's name.
 */
export const QUANT_SUFFIX = /(?:\.weight\.|[._])(absmax|nested_absmax|quant_map|nested_quant_map|quant_state\.bitsandbytes__\w+|weight_scale_inv|weight_scale_2|weight_scale|weight_global_scale|input_scale|input_global_scale|weight_zero_point|weight_packed|weight_shape|qweight|qzeros|scales|g_idx|biases|blocks|k_scale|v_scale)$/;
/** Storage dtypes that only a quantized encoding uses (packed ints, FP8, FP4). */
export const QUANT_DTYPE = /^(F8_|F4|E2M1|U8$|I8$|U32$|I32$|U4$|I4$)/;
/** What a tensor is, read from its name only. Used to say which unquantized tensors moved, never why. */
export function tensorKind(name: string): 'norm' | 'embedding' | 'head' | 'bias' | 'router' | 'other' {
  if (/(^|\.)(lm_head|output)\.|(^|\.)score\./.test(name)) return 'head';
  if (/norm|(^|\.)ln_?\w*\./i.test(name)) return 'norm';
  if (/embed|(^|\.)wte\./i.test(name)) return 'embedding';
  if (/router|e_score_correction|(^|\.)gate\.weight$/.test(name)) return 'router';
  if (/\.bias$|_bias$/.test(name)) return 'bias';
  return 'other';
}

const layerOf = (name: string) => (QUANT_SUFFIX.test(name) ? name.replace(QUANT_SUFFIX, '') : name.replace(/\.(weight|bias)$/, ''));

const strip = (name: string, prefix: string) => (prefix && name.startsWith(prefix) ? name.slice(prefix.length) : prefix ? null : name);

/** Re-key a table under the prefix strip that leaves the most names; returns the stripped map (original names kept as values). */
function keyed(names: string[], prefix: string): Map<string, string> {
  const m = new Map<string, string>();
  for (const n of names) { const s = strip(n, prefix); m.set(s ?? n, n); }
  return m;
}

/** Every name with the longest known prefix it carries stripped; null when two names would collide. */
function canonical(names: string[]): Map<string, string> | null {
  const byLength = [...NAME_PREFIXES].filter(Boolean).sort((x, y) => y.length - x.length);
  const m = new Map<string, string>();
  for (const n of names) {
    const p = byLength.find((x) => n.startsWith(x));
    const k = p ? n.slice(p.length) : n;
    if (m.has(k)) return null;
    m.set(k, n);
  }
  return m;
}

/**
 * The prefix strips that align the two tables on the most names: one prefix per
 * side, or each name's own longest prefix (an MLX export spells the text model
 * `language_model.model.*` and its head `language_model.lm_head`, where the
 * base has `model.language_model.*` and a bare `lm_head`).
 */
export function alignNames(base: string[], derivative: string[]): { base: Map<string, string>; derivative: Map<string, string>; common: string[] } {
  let best = { base: keyed(base, ''), derivative: keyed(derivative, ''), common: [] as string[] };
  const consider = (a: Map<string, string>, b: Map<string, string>) => {
    const common = [...a.keys()].filter((k) => b.has(k));
    if (common.length > best.common.length) best = { base: a, derivative: b, common };
  };
  for (const pa of NAME_PREFIXES) for (const pb of NAME_PREFIXES) consider(keyed(base, pa), keyed(derivative, pb));
  const ca = canonical(base), cb = canonical(derivative);
  if (ca && cb) consider(ca, cb);
  best.common.sort();
  return best;
}

/**
 * Place a derivative's weights against its declared base.
 * - identical: every tensor on both sides, every hash equal
 * - head-only: only head tensors changed or were added/removed, at most 4
 * - sparse: at most 5% of common tensors changed and no tensor added or removed
 * - requantized: one side stores some layers quantized and the other does not;
 *   those layers are counted apart and the verdict is about the tensors both keep
 * - full: anything else with at least half the tensors aligned (the sentence
 *   says how much differs, not whether it was a fine-tune)
 * - different-structure: fewer than half of either side aligns, or more than
 *   10% of either side was added or dropped (whisper-large-v3-turbo drops 672
 *   of large-v3's 1259 tensors: a smaller decoder, not a fine-tune)
 */
export function weightLineage(base: TensorIndexRow, derivative: TensorIndexRow): WeightLineage {
  const al = alignNames(Object.keys(base.t), Object.keys(derivative.t));
  const nb = al.base.size, nd = al.derivative.size;
  const common = al.common;
  const changedKeys = common.filter((k) => base.t[al.base.get(k)!][0] !== derivative.t[al.derivative.get(k)!][0]);
  const dtypeOf = (row: TensorIndexRow, name: string) => row.t[name]?.[2];
  const castOf = (k: string) => {
    const a = dtypeOf(base, al.base.get(k)!), b = dtypeOf(derivative, al.derivative.get(k)!);
    return a && b && a !== b ? `${a}>${b}` : null;
  };
  const recastKeys = changedKeys.filter((k) => castOf(k));
  const casts = [...new Set(recastKeys.map((k) => castOf(k)!))].sort();
  const onlyBase = [...al.base.keys()].filter((k) => !al.derivative.has(k));
  const onlyDerivative = [...al.derivative.keys()].filter((k) => !al.base.has(k));
  const elems = (ks: string[]) => ks.reduce((s, k) => s + (derivative.t[al.derivative.get(k)!]?.[1] ?? 0), 0);
  const commonElems = elems(common);
  const share = commonElems ? elems(changedKeys) / commonElems : 0;
  const touched = [...changedKeys, ...onlyBase, ...onlyDerivative];
  // One side quantized, the other not: count the quantized layers apart and
  // judge structure and edits on what both sides keep in its original encoding.
  const qBase = [...al.base.keys()].filter((k) => QUANT_SUFFIX.test(k));
  const qDer = [...al.derivative.keys()].filter((k) => QUANT_SUFFIX.test(k));
  // Both sides quantized, in different encodings (MiniMax-M2.5 ships FP8 with
  // `weight_scale_inv`; nvidia's NVFP4 build has `weight_scale` / `weight_scale_2`
  // / `input_scale`): a conversion. The same encoding on both sides is not one, and
  // falls through to the ordinary verdicts (a fine-tune of an FP8 model).
  const suffixes = (ks: string[]) => [...new Set(ks.map((k) => QUANT_SUFFIX.exec(k)![1]))].sort().join(',');
  const converted = qDer.length > 0 && qBase.length > 0 && suffixes(qDer) !== suffixes(qBase);
  if ((qDer.length > 0) !== (qBase.length > 0) || converted) {
    // A packed or FP8 weight is re-encoded even where no scale tensor names it.
    const byDtype = (side: TensorIndexRow, m: Map<string, string>) => [...m.keys()].filter((k) => QUANT_DTYPE.test(dtypeOf(side, m.get(k)!) ?? ''));
    const layers = new Set([...qDer, ...qBase, ...(qDer.length ? byDtype(derivative, al.derivative) : []), ...(qBase.length ? byDtype(base, al.base) : [])].map(layerOf));
    const inQ = (k: string) => layers.has(layerOf(k));
    const kept = common.filter((k) => !inQ(k));
    const keptChanged = changedKeys.filter((k) => !inQ(k));
    const restBase = onlyBase.filter((k) => !inQ(k)), restDer = onlyDerivative.filter((k) => !inQ(k));
    const nb2 = nb - [...al.base.keys()].filter(inQ).length, nd2 = nd - [...al.derivative.keys()].filter(inQ).length;
    if (kept.length >= Math.min(nb2, nd2) / 2 && restBase.length <= nb2 * 0.1 && restDer.length <= nd2 * 0.1) {
      return {
        verdict: 'requantized', common: common.length, changed: changedKeys.length, onlyBase: onlyBase.length, onlyDerivative: onlyDerivative.length,
        changedElementShare: Math.round(share * 1e6) / 1e6, recast: recastKeys.length,
        // The casts the sentence names are those of kept tensors; a re-encoded layer's dtype change is the quantization.
        casts: [...new Set(keptChanged.map(castOf).filter((c): c is string => !!c))].sort(),
        examples: keptChanged.filter((k) => !castOf(k)).map((k) => al.derivative.get(k)!).sort().slice(0, 5),
        requant: {
          direction: converted ? 'converted' : qDer.length ? 'quantized' : 'dequantized', layers: layers.size, kept: kept.length,
          keptChanged: keptChanged.length, keptRecast: keptChanged.filter((k) => castOf(k)).length,
          keptChangedKinds: keptChanged.filter((k) => !castOf(k)).reduce<Record<string, number>>((m, k) => { const t = tensorKind(k); m[t] = (m[t] ?? 0) + 1; return m; }, {}),
        },
      };
    }
  }
  let verdict: LineageVerdict;
  if (common.length < Math.min(nb, nd) / 2 || onlyBase.length > nb * 0.1 || onlyDerivative.length > nd * 0.1) verdict = 'different-structure';
  else if (touched.length === 0) verdict = 'identical';
  else if (touched.length <= 4 && touched.every((k) => HEAD_PATTERN.test(k))) verdict = 'head-only';
  else if (onlyBase.length === 0 && onlyDerivative.length === 0 && changedKeys.length <= Math.max(1, Math.floor(common.length * 0.05))) verdict = 'sparse';
  else verdict = 'full';
  // Every changed tensor also changed dtype: a cast, about which the hashes say nothing more.
  if ((verdict === 'full' || verdict === 'sparse') && onlyBase.length === 0 && onlyDerivative.length === 0 && recastKeys.length === changedKeys.length) verdict = 'recast';
  return {
    verdict, common: common.length, changed: changedKeys.length, onlyBase: onlyBase.length, onlyDerivative: onlyDerivative.length,
    changedElementShare: Math.round(share * 1e6) / 1e6, recast: recastKeys.length, casts,
    examples: changedKeys.map((k) => al.derivative.get(k)!).sort().slice(0, 5),
  };
}

const KIND_WORD: Record<string, [string, string]> = { norm: ['norm weight', 'norm weights'], embedding: ['embedding', 'embeddings'], head: ['output head', 'output heads'], bias: ['bias', 'biases'], router: ['router tensor', 'router tensors'], other: ['other tensor', 'other tensors'] };
function kindsText(kinds: Record<string, number> | undefined, total: number): string {
  const entries = Object.entries(kinds ?? {}).sort((a, b) => b[1] - a[1]);
  if (!entries.length) return `${total} tensors`;
  if (entries.length === 1) return `all ${KIND_WORD[entries[0][0]][1]}`;
  return entries.map(([k, n]) => `${n} ${KIND_WORD[k][n === 1 ? 0 : 1]}`).join(', ');
}

/** One sentence for a page. */
export function lineageSentence(baseRepo: string, w: WeightLineage): string {
  const pct = (x: number) => (x === 0 ? '0%' : x < 0.001 ? '<0.1%' : `${(x * 100).toFixed(x < 0.01 ? 2 : 1)}%`);
  switch (w.verdict) {
    case 'identical': return `Weights are byte-identical to ${baseRepo}: all ${w.common} tensors hash the same.`;
    case 'head-only': return `Weights match ${baseRepo} except the head: ${w.changed + w.onlyBase + w.onlyDerivative} head tensor${w.changed + w.onlyBase + w.onlyDerivative === 1 ? '' : 's'} changed, the other ${w.common - w.changed} identical.`;
    case 'sparse': return `A sparse edit of ${baseRepo}: ${w.changed} of ${w.common} tensors changed (at most ${pct(w.changedElementShare)} of elements), the rest byte-identical.`;
    // Says what differs, never how it was made: an abliteration touching 106 of
    // 775 tensors and a fine-tune touching all of them both land here.
    case 'full': return `Differs from ${baseRepo} in ${w.changed} of ${w.common} aligned tensors (at most ${pct(w.changedElementShare)} of elements)${w.recast ? `, ${w.recast} of them also cast (${w.casts.join(', ').replace(/>/g, ' to ')})` : ''}${w.onlyBase + w.onlyDerivative ? `; ${w.onlyDerivative} added and ${w.onlyBase} dropped` : ''}${w.common - w.changed ? `; the other ${w.common - w.changed} are byte-identical` : ''}.`;
    case 'recast': return `Every tensor that differs from ${baseRepo} is also stored in another dtype (${w.casts.join(', ').replace(/>/g, ' to ')}): ${w.changed} of ${w.common}. A cast changes every byte, so the hashes cannot say whether values were also edited${w.common - w.changed ? `; the other ${w.common - w.changed} are byte-identical` : ''}.`;
    case 'requantized': {
      const q = w.requant!;
      const what = q.direction === 'quantized' ? `A quantization of ${baseRepo}`
        : q.direction === 'dequantized' ? `A dequantization of ${baseRepo}`
          : `A conversion of ${baseRepo} from one quantized encoding to another`;
      const same = q.kept - q.keptChanged, edited = q.keptChanged - q.keptRecast;
      const parts = [
        same ? `${same} byte-identical to the base` : '',
        q.keptRecast ? `${q.keptRecast} cast to another dtype (${w.casts.join(', ').replace(/>/g, ' to ')}), so their hashes cannot compare values` : '',
        edited ? `${edited} changed at the same dtype (${kindsText(q.keptChangedKinds, edited)})` : '',
      ].filter(Boolean);
      const kept = q.kept === 0 ? 'no tensor is left unquantized to compare'
        : `of the ${q.kept} tensors left unquantized, ${parts.join(', ')}`;
      // Some methods legitimately rewrite kept tensors (AWQ folds its scales into the
      // norms), so a same-dtype change is reported, never called an edit.
      return `${what}: ${q.layers} layer${q.layers === 1 ? '' : 's'} re-encoded; ${kept}.`;
    }
    case 'different-structure': return w.common === 0
      ? `Declares ${baseRepo} as its base, but no tensor names align, so the weights cannot be compared tensor by tensor.`
      : `Declares ${baseRepo} as its base but has a different set of tensors: ${w.common} align (${w.changed} of them changed), ${w.onlyDerivative} are new and ${w.onlyBase} of the base's are gone.`;
  }
}

/** Compact a fingerprint result (Modal job output) into an index row. */
export function indexRowOf(result: { repo: string; sha: string; tensors: Record<string, [string, number[], string, string]> }, at: string): TensorIndexRow {
  const t: Record<string, [string, number, string]> = {};
  // Some repos ship the same weights twice: Mistral's own `consolidated*.safetensors`
  // next to Hugging Face shards (Mistral-7B-v0.3, Ministral-3-3B-Base, Voxtral-Mini-4B).
  // Two naming schemes for one set of tensors made every derivative look like it
  // dropped half the base. Keep the Hugging Face set, which config.json describes.
  const files = new Set(Object.values(result.tensors).map((v) => v[3]));
  const dup = [...files].some((f) => /^consolidated.*\.safetensors$/.test(f)) && [...files].some((f) => !/^consolidated.*\.safetensors$/.test(f));
  for (const [name, [dtype, shape, hash, file]] of Object.entries(result.tensors).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) {
    if (dup && /^consolidated.*\.safetensors$/.test(file)) continue;
    t[name] = [hash, shape.reduce((p, x) => p * x, 1), dtype];
  }
  return { repo: result.repo, sha: result.sha, at, t };
}
