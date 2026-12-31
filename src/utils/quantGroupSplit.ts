/**
 * Quantization group size against tensor parallelism.
 *
 * A group- or block-quantized checkpoint stores one scale per G consecutive
 * input columns of a weight (NVFP4: 16, MXFP4: 32, GPTQ / AWQ: usually 128), or
 * one per [n, k] tile (fp8 block quant, compressed-tensors `block`). Tensor
 * parallelism gives each rank a contiguous slice of every split layer:
 *
 *   - a row-parallel layer (o_proj, down_proj, the experts' w2, the shared
 *     expert's down_proj) is split along its INPUT, so rank r holds input
 *     columns [r*K/tp, (r+1)*K/tp);
 *   - a column-parallel layer (q/k/v, gate/up) is split along its OUTPUT; vLLM
 *     loads a block mismatch there for merged layers, so only the MoE gate/up
 *     case is refused, and that is tp-quant-block's.
 *
 * When K/tp is not a multiple of G (or of a block's k), the slice boundary falls inside a scale group. vLLM then either
 * refuses at load (compressed-tensors WNA16 and Marlin through
 * `verify_group_size_divides_partition`, AWQ "The input size is not aligned",
 * ModelOpt NVFP4 linear layers, fp8 block quant "is not divisible by weight
 * quantization block_k") or, for NVFP4 / MXFP4 under compressed-tensors and the
 * NVFP4 MoE down projection, loads without an error and multiplies every rank's
 * codes by another group's scales (vllm-project/vllm#66211: GSM8K 24.3% at
 * TP 4, 1.4% at TP 8 on RedHatAI/gemma-4-26B-A4B-it-NVFP4; #49949 is the same
 * split on Nemotron-3-Nano failing loudly in Marlin).
 *
 * Everything here is read from config.json. A layer is only judged when its
 * width and its quantization are both stated: a layer the checkpoint's ignore
 * list could keep 16-bit, a scheme whose group size is not written down, or a
 * target list this cannot evaluate is reported as not checked, never as a pass.
 *
 * `group_size` in the KV cache planner (serveConfigCheck vllmKvCapacity) is the
 * KV block group, an unrelated quantity.
 */

export type QuantAxis = 'input' | 'output';

/** One split layer the quantization constrains, as data (it rides on TpGeometry). */
export interface QuantSplit {
  /** Module name as HF writes it (o_proj, down_proj, experts.down_proj, ...). */
  layer: string;
  /** What TP splits: heads for attention, columns for an FFN. */
  units: number;
  /** Width of one unit (head_dim for attention, 1 for an FFN). */
  unitWidth: number;
  /** The full split dimension (units x unitWidth); a group at least this wide is not split. */
  width: number;
  axis: QuantAxis;
  /** Per-rank width must be a multiple of this. */
  multiple: number;
  /** Expert layer (its rule changes under expert parallelism). */
  expert?: boolean;
}

export interface QuantGrouping {
  /** Human label: "compressed-tensors NVFP4 (tensor_group, 16)". */
  label: string;
  /** Scale group along the input (k) dimension. */
  groupK: number;
  /** Block size along the output (n) dimension, block-structured schemes only. */
  blockN: number | null;
  /** Where the numbers were read, as a config path. */
  readFrom: string;
  /** Integer weight-only group quant (GPTQ / AWQ / WNA16): the MoE path halves the group instead of splitting it. */
  intGroup: boolean;
  /** FP4 (NVFP4 / MXFP4): the case vLLM can load silently with the wrong scales. */
  fp4: boolean;
  /** Ignore / exclude entries that are not about a vision or audio tower. */
  exclude: string[];
}

export type GroupingRead = { kind: 'none' } | { kind: 'unreadable'; reason: string } | { kind: 'grouped'; g: QuantGrouping };

const posInt = (v: unknown): number | null => (typeof v === 'number' && Number.isInteger(v) && v > 0 ? v : null);
const obj = (v: unknown): Record<string, unknown> | null => (v && typeof v === 'object' && !Array.isArray(v) ? v as Record<string, unknown> : null);
const strs = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []);
/** Entries naming a vision / audio tower or a projector: not the language model layers this reads. */
const TOWER = /vision|visual|vit\b|image|audio|speech|whisper|mm_projector|multi_modal|embed_vision|patch_embed|siglip|perceiver/i;
const notTower = (xs: string[]) => xs.filter((x) => !TOWER.test(x));

/** The checkpoint's group / block structure, read from quantization_config only. */
export function quantGroupingOf(config: Record<string, unknown> | null | undefined, textConfig?: Record<string, unknown> | null): GroupingRead {
  const qc = obj(config?.quantization_config) ?? obj(config?.compression_config) ?? obj(textConfig?.quantization_config);
  if (!qc) return { kind: 'none' };
  const method = String(qc.quant_method ?? '').toLowerCase();
  const inner = obj(qc.quantization);
  const producer = obj(qc.producer)?.name;

  // NVIDIA ModelOpt: <= 0.29 writes {producer, quantization: {quant_algo, group_size, exclude_modules}}
  // (hf_quant_config.json merged in); later releases write quant_method "modelopt" with the same keys beside it.
  if (producer === 'modelopt' || method.startsWith('modelopt')) {
    const src = inner ?? qc;
    const algo = String(src.quant_algo ?? qc.quant_algo ?? '').toUpperCase();
    if (algo !== 'NVFP4') return { kind: 'none' };
    const g = posInt(src.group_size ?? qc.group_size);
    if (g == null) return { kind: 'unreadable', reason: 'the ModelOpt NVFP4 config states no group_size.' };
    return { kind: 'grouped', g: { label: `ModelOpt NVFP4 (group_size ${g})`, groupK: g, blockN: null, readFrom: `quantization_config${inner ? '.quantization' : ''}.group_size`, intGroup: false, fp4: true,
      exclude: notTower([...strs(src.exclude_modules), ...strs(qc.exclude_modules), ...strs(qc.ignore)]) } };
  }

  if (method === 'compressed-tensors') {
    const groups = Object.entries(obj(qc.config_groups) ?? {}).map(([k, v]) => [k, obj(v)] as const).filter(([, v]) => v && obj(v.weights));
    if (!groups.length) return { kind: 'none' };
    const sig = (w: Record<string, unknown>) => JSON.stringify([w.strategy, w.group_size, w.block_structure, w.num_bits, w.type]);
    const first = obj(groups[0][1]!.weights)!;
    if (groups.some(([, v]) => sig(obj(v!.weights)!) !== sig(first))) return { kind: 'unreadable', reason: `the checkpoint has ${groups.length} config_groups with different weight schemes, and which layers each targets is not resolved here.` };
    const targets = groups.flatMap(([, v]) => strs(v!.targets));
    const strategy = String(first.strategy ?? '').toLowerCase();
    if (strategy !== 'group' && strategy !== 'tensor_group' && strategy !== 'block') return { kind: 'none' };
    if (!targets.includes('Linear')) return { kind: 'unreadable', reason: `config_groups target ${targets.length ? targets.map((t) => `"${t}"`).join(', ') : 'nothing'} rather than every Linear, and which layers that selects is not resolved here.` };
    const fp = first.type === 'float';
    const bits = posInt(first.num_bits);
    const fp4 = fp && bits === 4;
    const name = fp4 ? (posInt(first.group_size) === 16 ? 'NVFP4' : 'FP4') : fp && bits === 8 ? 'FP8' : `W${bits ?? '?'}`;
    const exclude = notTower(strs(qc.ignore));
    if (strategy === 'block') {
      const bs = Array.isArray(first.block_structure) ? (first.block_structure as unknown[]).map(posInt) : [];
      if (bs.length !== 2 || bs[0] == null || bs[1] == null) return { kind: 'unreadable', reason: 'weights.strategy is "block" with no two-number block_structure.' };
      return { kind: 'grouped', g: { label: `compressed-tensors ${name} (block ${bs[0]}x${bs[1]})`, groupK: bs[1]!, blockN: bs[0]!, readFrom: 'quantization_config.config_groups[*].weights.block_structure', intGroup: false, fp4, exclude } };
    }
    const g = posInt(first.group_size);
    if (g == null) return { kind: 'unreadable', reason: `weights.strategy is "${strategy}" with no positive group_size.` };
    return { kind: 'grouped', g: { label: `compressed-tensors ${name} (${strategy}, group_size ${g})`, groupK: g, blockN: null, readFrom: 'quantization_config.config_groups[*].weights.group_size', intGroup: !fp, fp4, exclude } };
  }

  if (/^(awq|gptq|awq_marlin|gptq_marlin)$/.test(method)) {
    const g = typeof qc.group_size === 'number' ? qc.group_size : null;
    if (g === -1) return { kind: 'none' };
    if (posInt(g) == null) return { kind: 'unreadable', reason: `the ${method} config states no group_size.` };
    if (obj(qc.dynamic) && Object.keys(obj(qc.dynamic)!).length) return { kind: 'unreadable', reason: 'the GPTQ config carries per-module "dynamic" overrides, and which layers they change is not resolved here.' };
    const base = method.replace('_marlin', '').toUpperCase();
    return { kind: 'grouped', g: { label: `${base} (group_size ${g})`, groupK: g!, blockN: null, readFrom: 'quantization_config.group_size', intGroup: true, fp4: false,
      exclude: notTower([...strs(qc.modules_to_not_convert), ...strs(qc.ignored_layers)]) } };
  }

  if (Array.isArray(qc.weight_block_size)) {
    const bs = (qc.weight_block_size as unknown[]).map(posInt);
    if (bs.length !== 2 || bs[0] == null || bs[1] == null) return { kind: 'unreadable', reason: 'weight_block_size is not two positive numbers.' };
    return { kind: 'grouped', g: { label: `${method || 'fp8'} block quant (weight_block_size [${bs[0]}, ${bs[1]}])`, groupK: bs[1]!, blockN: bs[0]!, readFrom: 'quantization_config.weight_block_size', intGroup: false, fp4: false,
      exclude: notTower([...strs(qc.ignored_layers), ...strs(qc.modules_to_not_convert)]) } };
  }
  // mxfp4 (gpt-oss), bitsandbytes, gguf, per-tensor / per-channel fp8: no group the config states, or none TP splits.
  return { kind: 'none' };
}

/** In-layer module paths a kind can have, across the HF families this reads. */
const CANDIDATES: Record<string, string[]> = {
  'o_proj': ['self_attn.o_proj', 'self_attn.dense', 'self_attn.out_proj', 'attn.o_proj', 'attention.o_proj', 'attention.wo', 'mixer.o_proj'],
  'down_proj': ['mlp.down_proj', 'mlp.fc2', 'mlp.c_proj', 'feed_forward.w2', 'feed_forward.down_proj', 'mixer.down_proj'],
  'experts.down_proj': ['mlp.experts.0.down_proj', 'mlp.experts.down_proj', 'block_sparse_moe.experts.0.w2', 'feed_forward.experts.0.w2', 'feed_forward.experts.down_proj', 'mixer.experts.0.down_proj', 'moe.experts.0.down_proj', 'experts.0.down_proj', 'experts.down_proj'],
  'shared_expert.down_proj': ['mlp.shared_expert.down_proj', 'mlp.shared_experts.down_proj', 'mixer.shared_experts.down_proj', 'feed_forward.shared_expert.down_proj'],
};
const globRe = (p: string) => new RegExp(`^${p.replace(/[.+^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\?/g, '.')}$`);

/**
 * The ignore entries that could keep this layer kind unquantized. Matching is
 * deliberately broad (substring, prefix, fnmatch, `re:`), because a wrong
 * "this layer is quantized" is a false refusal and a wrong "it might not be"
 * only costs a not-checked line.
 */
export function excludesTouching(kind: string, exclude: string[]): string[] {
  const cands = (CANDIDATES[kind] ?? []).map((c) => c.replace(/\.0\./g, '.N.'));
  return exclude.filter((e) => {
    if (e.startsWith('re:')) {
      let re: RegExp;
      try { re = new RegExp(e.slice(3)); } catch { return true; }
      return cands.some((c) => re.test(`model.layers.0.${c.replace(/\.N\./g, '.0.')}`));
    }
    if (/(^|\.)layers(\.(\d+|\*))?$/.test(e)) return true; // a whole decoder layer (or all of them) kept 16-bit
    const p = e.replace(/^.*?layers\.(\d+|\*)\./, '').replace(/\.\d+\./g, '.N.').replace(/\.\d+$/, '.N');
    if (!p) return false;
    return cands.some((c) => c === p || c.startsWith(`${p}.`) || c.endsWith(`.${p}`) || c.includes(p) || (/[*?]/.test(p) && globRe(p).test(c)));
  });
}

/** `unread`: a layer whose width or presence the config does not settle; `split` is what it would be if it exists. */
export interface SplitRead { splits: QuantSplit[]; unread: Array<{ layer: string; reason: string; split?: QuantSplit }> }

/**
 * The row-parallel layers of the language model whose input widths the config
 * states, with the multiple each per-rank slice must be. Column-parallel layers
 * are not listed: vLLM's merged column layers (QKV, gate/up) set
 * `allow_fp8_block_shape_mismatch` and load a block_n mismatch
 * (vllm/model_executor/layers/linear.py), and the MoE gate/up block_n split is
 * tp-quant-block's. Experts are left out under expert parallelism (each rank
 * holds whole experts), and for an integer group scheme, whose MoE path
 * (moe_wna16) halves the group to fit instead of splitting it.
 */
export function quantSplitsOf(tc: Record<string, unknown>, g: QuantGrouping, opts: { expertParallel?: boolean } = {}): SplitRead {
  const splits: QuantSplit[] = [];
  const unread: SplitRead['unread'] = [];
  const heads = posInt(tc.num_attention_heads) ?? posInt(tc.n_head);
  const hidden = posInt(tc.hidden_size) ?? posInt(tc.d_model);
  const mla = posInt(tc.kv_lora_rank) != null;
  const headDim = posInt(tc.head_dim) ?? (heads && hidden && hidden % heads === 0 ? hidden / heads : null);
  const experts = posInt(tc.num_experts) ?? posInt(tc.num_local_experts) ?? posInt(tc.n_routed_experts);
  const inter = posInt(tc.intermediate_size) ?? posInt(tc.ffn_dim);
  const moeInter = posInt(tc.moe_intermediate_size);
  const add = (s: Omit<QuantSplit, 'width'>) => splits.push({ ...s, width: s.units * s.unitWidth });

  // Attention: o_proj's input is heads x the value head width. MLA and MiMo state v_head_dim; Gemma 4's
  // full-attention layers use global_head_dim; MiMo's sliding-window layers carry their own heads and widths.
  if (heads != null) {
    const vDim = posInt(tc.v_head_dim) ?? (mla ? null : headDim);
    const oShapes: Array<[number | null, number | null]> = [[heads, vDim], [heads, posInt(tc.global_head_dim)]];
    if (posInt(tc.swa_num_attention_heads) != null) oShapes.push([posInt(tc.swa_num_attention_heads), posInt(tc.swa_v_head_dim) ?? posInt(tc.swa_head_dim)]);
    const seen = new Set<string>();
    for (const [h, d] of oShapes) {
      if (h == null || d == null || seen.has(`${h}x${d}`)) continue;
      seen.add(`${h}x${d}`);
      add({ layer: 'o_proj', units: h, unitWidth: d, axis: 'input', multiple: g.groupK });
    }
    if (vDim == null) unread.push({ layer: 'o_proj', reason: mla ? 'an MLA config with no v_head_dim.' : 'no head_dim, and hidden_size does not divide by the heads.' });
  }

  // FFN widths. Dense-only models: intermediate_size. MoE: the expert width is moe_intermediate_size when stated,
  // else intermediate_size (Mixtral, gpt-oss); intermediate_size is a dense FFN only where the config says dense layers exist.
  const ffn = (layer: string, units: number, expert = false) => {
    add({ layer: `${layer}down_proj`, units, unitWidth: 1, axis: 'input', multiple: g.groupK, expert });
  };
  if (experts == null) {
    if (inter != null) ffn('', inter);
  } else {
    const expertW = moeInter ?? inter;
    if (expertW != null && !opts.expertParallel && !g.intGroup) ffn('experts.', expertW, true);
    const shared = posInt(tc.shared_expert_intermediate_size) ?? posInt(tc.moe_shared_expert_intermediate_size)
      ?? (posInt(tc.n_shared_experts) && moeInter ? posInt(tc.n_shared_experts)! * moeInter : null);
    if (shared != null) ffn('shared_expert.', shared);
    if (moeInter != null && inter != null && inter !== moeInter) {
      const denseLayers = tc.enable_moe_block === true || (posInt(tc.first_k_dense_replace) ?? 0) > 0
        || (Array.isArray(tc.mlp_only_layers) && tc.mlp_only_layers.length > 0) || (posInt(tc.decoder_sparse_step) ?? 1) > 1;
      if (denseLayers) ffn('', inter);
      else unread.push({ layer: 'down_proj', reason: `intermediate_size ${inter} differs from moe_intermediate_size ${moeInter}, and the config does not say which layers, if any, are dense.`,
        split: { layer: 'down_proj', units: inter, unitWidth: 1, width: inter, axis: 'input', multiple: g.groupK } });
    }
  }
  return { splits, unread };
}

/** The CANDIDATES key an ignore entry is matched against for a split's layer. */
export const kindOf = (layer: string): string => layer;

/** The splits a TP size must respect for certain: the ones no ignore entry could exempt. */
export function certainSplits(r: SplitRead, g: QuantGrouping): QuantSplit[] {
  return r.splits.filter((s) => !excludesTouching(kindOf(s.layer), g.exclude).length);
}

/** Per-rank width of a split at TP `tp`, or null when the split itself is illegal (another rule's refusal). */
export function perRank(s: QuantSplit, tp: number): number | null {
  if (s.units % tp === 0) return (s.units / tp) * s.unitWidth;
  return null;
}

/** Whether TP `tp` leaves a partial group or block in this split. A group at least the full width is never split. */
export function splitBreaks(s: QuantSplit, tp: number): boolean {
  if (tp <= 1) return false;
  if (s.axis === 'input' && s.multiple >= s.width) return false;
  const w = perRank(s, tp);
  return w != null && w % s.multiple !== 0;
}
