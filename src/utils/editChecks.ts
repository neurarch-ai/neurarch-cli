/**
 * editChecks.ts: edits that load, run, and are wrong.
 *
 * A coding agent fixes what fails loudly. The edits here do not fail at all:
 * the resize "succeeds", the save "succeeds", the adapter attaches. Nothing
 * raises, so there is nothing for the agent to iterate on, and the first sign
 * of the mistake is a training run that learned the wrong thing. Every case in
 * this file is a public upstream report of exactly that:
 *
 *  - `resize_token_embeddings` on Gemma 4 grows `embed_tokens` and leaves
 *    `embed_tokens_per_layer` and the output embeddings at the old vocabulary
 *    (huggingface/transformers#45276).
 *  - `tie_word_embeddings` is not written back on save for a customised model,
 *    so the reload unties the head (huggingface/transformers#38160).
 *  - a second adapter whose `target_modules` match nothing is accepted without
 *    a word (huggingface/peft#3533).
 *  - a `target_modules` entry that names a wrapper class rather than an
 *    `nn.Linear` (Gemma4ClippableLinear, huggingface/peft#3129).
 *
 * Three readers, all deterministic and all pure:
 *
 *  - `checkGraphEdit(base, head)`: two graphs, the same pair the plan already
 *    diffs. Finds token-indexed tensors that kept the old vocabulary and tied
 *    heads that stopped being tied.
 *  - `checkConfigEdit(base, head)`: two Hugging Face `config.json` objects. The
 *    same two questions, plus config keys that have to move together and did
 *    not (heads, head_dim, hidden_size, kv heads; context length vs RoPE
 *    scaling). Divisibility that an existing rule already names is reported
 *    under THAT rule's id, so one mistake never carries two names.
 *  - `checkLoraTargets(model, targets, inventory)`: one graph and a PEFT
 *    `target_modules`, matched the way PEFT matches it.
 *
 * What this never says: that an edit is a good idea. A deliberate untie or a
 * deliberate context extension is reported as what it is, a change the config
 * and the weights have to agree on, and the reader decides.
 */
import type { MLComponent, ModelArchitecture } from '@/types';
import type { LoraModule, LoraTargets } from './modelPlan';

export type EditSeverity = 'block' | 'warn';

/** The rule ids this file owns. Two existing shape ids are reused for config divisibility. */
export const EDIT_RULE_IDS = [
  'vocab-resize-incomplete',
  'weight-tying-lost',
  'attention-config-drift',
  'rope-context-drift',
  'lora-target-no-match',
  'lora-target-partial',
  'lora-target-wrapper',
] as const;
export type EditRuleId = (typeof EDIT_RULE_IDS)[number];

/**
 * Where each failure has been reported upstream. These are public reports of
 * the failure happening, NOT a measurement of how often it happens, which is
 * why they are not in `lib/ruleProvenance.ts`: that file is for rules with a
 * study behind them and is read by ranking.
 */
export const EDIT_RULE_SEEN_IN: Record<EditRuleId, string[]> = {
  'vocab-resize-incomplete': [
    'https://github.com/huggingface/transformers/issues/45276',
    'https://github.com/huggingface/transformers/issues/39921',
  ],
  'weight-tying-lost': [
    'https://github.com/huggingface/transformers/issues/38160',
    'https://github.com/huggingface/peft/issues/2944',
  ],
  'attention-config-drift': [],
  'rope-context-drift': [
    'https://huggingface.co/Qwen/Qwen3-30B-A3B/discussions/7',
  ],
  'lora-target-no-match': ['https://github.com/huggingface/peft/issues/3533'],
  'lora-target-partial': ['https://github.com/huggingface/peft/issues/3533'],
  'lora-target-wrapper': ['https://github.com/huggingface/peft/issues/3129'],
};

export interface EditFinding {
  rule: EditRuleId | 'head-dim-divisibility' | 'gqa-head-divisibility';
  severity: EditSeverity;
  title: string;
  detail: string;
  /** The tensors, config keys or modules the finding is about. */
  subjects: string[];
}

const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`;
const list = (xs: string[], max = 6) => xs.slice(0, max).join(', ') + (xs.length > max ? `, and ${xs.length - max} more` : '');

// ── Graph edits ──────────────────────────────────────────────────────────────

/** Layer types whose row count is the vocabulary. */
const VOCAB_ROW_TYPES = new Set(['embedding', 'embeddingBag', 'lmHead']);

/** The vocabulary-indexed field of a component, when it has one: [field, value]. */
function vocabField(c: MLComponent): [string, number] | null {
  const p = (c.params ?? {}) as Record<string, unknown>;
  if (!VOCAB_ROW_TYPES.has(c.type as string)) return null;
  for (const k of ['vocabSize', 'numEmbeddings']) {
    const v = num(p[k]);
    if (v != null) return [k, v];
  }
  return null;
}

/** A Linear's output width, the only way a plain Linear head is token-indexed. */
function linearOut(c: MLComponent): number | null {
  return c.type === 'linear' ? num((c.params ?? {}).outFeatures) : null;
}

function byName(m: ModelArchitecture): Map<string, MLComponent> {
  const out = new Map<string, MLComponent>();
  for (const c of m.components ?? []) if (c && typeof c.name === 'string') out.set(c.name, c);
  return out;
}

/** "the input embedding", "a per-layer embedding", "the output head": what a tensor is, in words. */
function roleOf(c: MLComponent): string {
  const n = c.name.toLowerCase();
  if (/per_?layer/.test(n)) return 'per-layer embedding';
  if (c.type === 'lmHead' || c.type === 'linear' || /head|logit/.test(n)) return 'output head';
  return 'embedding';
}

/** The input embedding of a graph: the first vocab-row layer that is not a head. */
function inputEmbedding(m: ModelArchitecture): MLComponent | null {
  return (m.components ?? []).find(c => (c.type === 'embedding' || c.type === 'embeddingBag') && vocabField(c) != null) ?? null;
}

function embedDimOf(c: MLComponent): number | null {
  const p = c.params ?? {};
  return num(p.embeddingDim) ?? num(p.embedDim);
}

export function checkGraphEdit(base: ModelArchitecture, head: ModelArchitecture): EditFinding[] {
  const out: EditFinding[] = [];
  const b = byName(base);
  const h = byName(head);

  // ── (a) the vocabulary moved; did every tensor indexed by it move too ────
  const resized: Array<{ name: string; from: number; to: number }> = [];
  for (const [name, hc] of h) {
    const bc = b.get(name);
    if (!bc) continue;
    const bf = vocabField(bc);
    const hf = vocabField(hc);
    if (bf && hf && bf[1] !== hf[1]) resized.push({ name, from: bf[1], to: hf[1] });
  }
  // A head written as a plain Linear also counts as resized when its width moved.
  const baseVocabs = new Set((base.components ?? []).map(vocabField).filter((x): x is [string, number] => !!x).map(x => x[1]));
  for (const [name, hc] of h) {
    const bc = b.get(name);
    const bo = bc ? linearOut(bc) : null;
    const ho = linearOut(hc);
    if (bo != null && ho != null && bo !== ho && baseVocabs.has(bo)) resized.push({ name, from: bo, to: ho });
  }
  const resizedNames = new Set(resized.map(r => r.name));
  const byFrom = new Map<number, number>();
  for (const r of resized) if (!byFrom.has(r.from)) byFrom.set(r.from, r.to);
  for (const [from, to] of byFrom) {
    const stale: MLComponent[] = [];
    for (const [name, hc] of h) {
      if (resizedNames.has(name)) continue;
      const bc = b.get(name);
      if (!bc) continue;
      const bv = vocabField(bc)?.[1] ?? linearOut(bc);
      const hv = vocabField(hc)?.[1] ?? linearOut(hc);
      if (bv === from && hv === from) stale.push(hc);
    }
    if (!stale.length) continue;
    const names = stale.map(c => `${c.name} (${roleOf(c)})`);
    out.push({
      rule: 'vocab-resize-incomplete',
      severity: 'block',
      title: `vocabulary resized ${from} -> ${to}, but ${plural(stale.length, 'token-indexed tensor')} kept ${from} rows: ${list(names)}`,
      detail:
        `${list(resized.filter(r => r.from === from).map(r => r.name))} moved to ${to}. `
        + `Token ids ${from} to ${to - 1} index past the end of every tensor listed, so the new tokens either fault on lookup or are never produced by the head. `
        + 'Nothing raises at resize or save time. Resize these with the input embedding, or resize through a path that knows about them.',
      subjects: stale.map(c => c.name),
    });
  }

  // ── (b) a tied head that stopped being tied ──────────────────────────────
  const untied: string[] = [];
  for (const [name, bc] of b) {
    if ((bc.params ?? {}).tied !== true) continue;
    const hc = h.get(name);
    if (hc && (hc.params ?? {}).tied !== true) untied.push(name);
  }
  if (untied.length) {
    out.push({
      rule: 'weight-tying-lost',
      severity: 'warn',
      title: `weight tying removed from ${list(untied)}`,
      detail: 'The base shares the output head with the input embedding; the change gives the head its own matrix. '
        + 'That adds vocab x hidden trainable parameters and the two copies drift apart from the first step. If this was a save/reload round trip rather than a decision, the tie flag was lost on save.',
      subjects: untied,
    });
  }
  const tiedApart = (m: ModelArchitecture): string[] => {
    const emb = inputEmbedding(m);
    if (!emb) return [];
    const V = vocabField(emb)?.[1];
    const D = embedDimOf(emb);
    const bad: string[] = [];
    for (const c of m.components ?? []) {
      if ((c.params ?? {}).tied !== true || c === emb) continue;
      const p = c.params ?? {};
      const out = num(p.outFeatures) ?? num(p.vocabSize);
      const inn = num(p.inFeatures) ?? num(p.hiddenSize) ?? num(p.embedDim);
      if ((out != null && V != null && out !== V) || (inn != null && D != null && inn !== D)) bad.push(c.name);
    }
    return bad;
  };
  const baseApart = new Set(tiedApart(base));
  const apart = tiedApart(head).filter(n => !baseApart.has(n));
  if (apart.length) {
    const emb = inputEmbedding(head)!;
    out.push({
      rule: 'weight-tying-lost',
      severity: 'warn',
      title: `${list(apart)} is declared tied to ${emb.name} but no longer has its shape`,
      detail: `${emb.name} is ${vocabField(emb)?.[1]} x ${embedDimOf(emb) ?? '?'}. A tie between two matrices of different shapes cannot hold: depending on the loader the tie is skipped, or the head is re-pointed at the embedding and the edit to the head is discarded.`,
      subjects: apart,
    });
  }
  // A tied head removed and an untied one added under a different name.
  const baseTied = (base.components ?? []).filter(c => (c.params ?? {}).tied === true && !h.has(c.name));
  if (baseTied.length && !untied.length) {
    const V = inputEmbedding(head) ? vocabField(inputEmbedding(head)!)?.[1] : null;
    const added = (head.components ?? []).filter(c => !b.has(c.name) && (c.params ?? {}).tied !== true
      && ((c.type === 'linear' && num((c.params ?? {}).outFeatures) === V) || c.type === 'lmHead'));
    if (V != null && added.length) {
      out.push({
        rule: 'weight-tying-lost',
        severity: 'warn',
        title: `tied head ${list(baseTied.map(c => c.name))} replaced by untied ${list(added.map(c => c.name))}`,
        detail: 'The new head projects to the vocabulary with its own weights; the base shared them with the input embedding.',
        subjects: added.map(c => c.name),
      });
    }
  }
  return out;
}

// ── Config edits ─────────────────────────────────────────────────────────────

type Cfg = Record<string, unknown>;
const NESTED = ['text_config', 'llm_config', 'language_config', 'language_model_config', 'decoder_config'];

function isObj(v: unknown): v is Cfg {
  return !!v && typeof v === 'object' && !Array.isArray(v);
}

/** Every config path that names a vocabulary, at the top level and in the nested text config. */
const VOCAB_KEYS = ['vocab_size', 'vocab_size_per_layer_input', 'padded_vocab_size', 'n_vocab'];
/** What a vocabulary key sizes, in tensor names a reader recognises. */
const VOCAB_TENSOR: Record<string, string> = {
  vocab_size: 'embed_tokens / lm_head',
  vocab_size_per_layer_input: 'embed_tokens_per_layer',
  padded_vocab_size: 'embed_tokens / lm_head (padded)',
  n_vocab: 'embed_tokens / lm_head',
};

function vocabPaths(c: Cfg): Map<string, number> {
  const out = new Map<string, number>();
  for (const k of VOCAB_KEYS) { const v = num(c[k]); if (v != null) out.set(k, v); }
  for (const s of NESTED) {
    const sub = c[s];
    if (!isObj(sub)) continue;
    for (const k of VOCAB_KEYS) { const v = num(sub[k]); if (v != null) out.set(`${s}.${k}`, v); }
  }
  return out;
}

/** A key read the way transformers reads it for the text decoder: nested first, then the top level. */
function textKey(c: Cfg, k: string): unknown {
  for (const s of NESTED) {
    const sub = c[s];
    if (isObj(sub) && sub[k] !== undefined && sub[k] !== null) return sub[k];
  }
  return c[k];
}

/** The largest RoPE scaling factor the config declares, in either spelling. */
function ropeFactor(c: Cfg): number | null {
  const found: number[] = [];
  const scan = (v: unknown, depth: number) => {
    if (!isObj(v) || depth > 2) return;
    const f = num(v.factor);
    if (f != null) found.push(f);
    for (const x of Object.values(v)) scan(x, depth + 1);
  };
  scan(textKey(c, 'rope_scaling'), 0);
  scan(textKey(c, 'rope_parameters'), 0);
  return found.length ? Math.max(...found) : null;
}

export function checkConfigEdit(baseIn: unknown, headIn: unknown): EditFinding[] {
  if (!isObj(baseIn) || !isObj(headIn)) return [];
  const base = baseIn;
  const head = headIn;
  const out: EditFinding[] = [];

  // ── (a) vocabulary ───────────────────────────────────────────────────────
  const bv = vocabPaths(base);
  const hv = vocabPaths(head);
  const moved = [...hv].filter(([k, v]) => bv.has(k) && bv.get(k) !== v).map(([k, v]) => ({ k, from: bv.get(k)!, to: v }));
  const fromTo = new Map<number, number>();
  for (const m of moved) if (!fromTo.has(m.from)) fromTo.set(m.from, m.to);
  for (const [from, to] of fromTo) {
    const stale = [...hv].filter(([k, v]) => bv.get(k) === from && v === from).map(([k]) => k);
    if (!stale.length) continue;
    const leaf = (k: string) => k.split('.').pop()!;
    out.push({
      rule: 'vocab-resize-incomplete',
      severity: 'block',
      title: `${list(moved.filter(m => m.from === from).map(m => m.k))} moved ${from} -> ${to}, but ${list(stale)} stayed ${from}`,
      detail:
        `${list(stale.map(k => `${k} sizes ${VOCAB_TENSOR[leaf(k)] ?? 'a token-indexed tensor'}`))}. `
        + `A token id at or above ${from} indexes past the end of it. resize_token_embeddings does not touch every vocabulary-sized tensor on every architecture (Gemma 3n and Gemma 4 per-layer embeddings are the known case), and the save writes whatever it was left with, so the config disagrees with itself and nothing raises.`,
      subjects: stale,
    });
  }

  // ── (b) weight tying ─────────────────────────────────────────────────────
  const tiePaths = ['tie_word_embeddings', ...NESTED.map(s => `${s}.tie_word_embeddings`)];
  const at = (c: Cfg, p: string): unknown => {
    const [a, k] = p.includes('.') ? p.split('.') : [null, p];
    return a ? (isObj(c[a]) ? (c[a] as Cfg)[k] : undefined) : c[k];
  };
  const wasTied = tiePaths.filter(p => at(base, p) === true);
  if (wasTied.length) {
    const flipped = wasTied.filter(p => at(head, p) === false);
    const dropped = wasTied.filter(p => at(head, p) === undefined);
    const stillTied = tiePaths.some(p => at(head, p) === true);
    if (flipped.length) {
      out.push({
        rule: 'weight-tying-lost',
        severity: 'warn',
        title: `${list(flipped)} changed true -> false: the output head is no longer the input embedding`,
        detail: 'On reload the head gets its own vocab x hidden matrix, initialised from whatever the checkpoint stored for it (or randomly when it stored none), and training moves the two apart. If this came from save_pretrained on a model that was tied, the flag was lost on save.',
        subjects: flipped,
      });
    } else if (dropped.length && !stillTied) {
      out.push({
        rule: 'weight-tying-lost',
        severity: 'warn',
        title: `${list(dropped)} was true and is absent from the changed config`,
        detail: 'Absent means the config class default decides, and that default is not the value the base declared on every class. A save that drops the flag (transformers#38160) reloads untied with no error.',
        subjects: dropped,
      });
    }
  }

  // ── (c) attention keys that move together ────────────────────────────────
  const g = (c: Cfg, k: string) => num(textKey(c, k));
  const H0 = g(base, 'num_attention_heads'); const H1 = g(head, 'num_attention_heads');
  const K0 = g(base, 'num_key_value_heads'); const K1 = g(head, 'num_key_value_heads');
  const D0 = g(base, 'hidden_size'); const D1 = g(head, 'hidden_size');
  const d0 = g(base, 'head_dim'); const d1 = g(head, 'head_dim');
  const changedAttn = H0 !== H1 || K0 !== K1 || D0 !== D1 || d0 !== d1;
  if (changedAttn && H1 != null) {
    const baseGqaOk = H0 == null || K0 == null || (K0 > 0 && H0 % K0 === 0);
    if (K1 != null && (K1 <= 0 || H1 % K1 !== 0) && baseGqaOk) {
      out.push({
        rule: 'gqa-head-divisibility',
        severity: 'block',
        title: `num_attention_heads ${H1} is not a multiple of num_key_value_heads ${K1}`,
        detail: `Each key/value head serves num_attention_heads / num_key_value_heads query heads; ${H1} / ${K1} is not a whole number, so the attention module cannot be built. The base had ${H0} / ${K0}.`,
        subjects: ['num_attention_heads', 'num_key_value_heads'],
      });
    }
    const baseDivOk = d0 != null || H0 == null || D0 == null || D0 % H0 === 0;
    if (d1 == null && D1 != null && H1 > 0 && D1 % H1 !== 0 && baseDivOk) {
      out.push({
        rule: 'head-dim-divisibility',
        severity: 'block',
        title: `hidden_size ${D1} is not divisible by num_attention_heads ${H1}, and no head_dim is declared`,
        detail: `With no head_dim the head width is hidden_size / num_attention_heads = ${(D1 / H1).toFixed(2)}, which is not an integer.`,
        subjects: ['hidden_size', 'num_attention_heads'],
      });
    }
    // head_dim was hidden_size / heads in the base, the change moved one side and kept head_dim.
    if (d0 != null && d1 === d0 && H0 != null && D0 != null && H0 * d0 === D0 && D1 != null && H1 * d1 !== D1) {
      const moved2 = [D0 !== D1 ? `hidden_size ${D0} -> ${D1}` : null, H0 !== H1 ? `num_attention_heads ${H0} -> ${H1}` : null].filter(Boolean) as string[];
      out.push({
        rule: 'attention-config-drift',
        severity: 'warn',
        title: `head_dim stayed ${d1} while ${moved2.join(' and ')}: attention is now ${H1} x ${d1} = ${H1 * d1} wide against hidden_size ${D1}`,
        detail: `In the base, head_dim was exactly hidden_size / num_attention_heads (${D0} / ${H0}). An explicit head_dim is honoured as written, so q_proj becomes ${D1} -> ${H1 * d1} and o_proj ${H1 * d1} -> ${D1}. That builds and runs; it is a different model from the one the edit described. Set head_dim to ${Number.isInteger(D1 / H1) ? D1 / H1 : 'hidden_size / num_attention_heads'} or remove it.`,
        subjects: ['head_dim', ...(D0 !== D1 ? ['hidden_size'] : []), ...(H0 !== H1 ? ['num_attention_heads'] : [])],
      });
    }
    if (H0 != null && H0 !== H1 && K0 != null && K1 === K0 && K1 > 0 && H1 % K1 === 0) {
      const from = K0 === H0 ? 'multi-head attention' : `groups of ${H0 / K0}`;
      const to = K1 === H1 ? 'multi-head attention' : `groups of ${H1 / K1}`;
      out.push({
        rule: 'attention-config-drift',
        severity: 'warn',
        title: `num_attention_heads moved ${H0} -> ${H1} and num_key_value_heads stayed ${K1}: ${from} became ${to}`,
        detail: `k_proj and v_proj keep ${K1} heads, so each key/value head now serves ${H1 / K1} query heads instead of ${H0 / K0}. The KV cache and the pretrained k/v weights are sized for the old split. If the head count was meant to scale, scale num_key_value_heads with it.`,
        subjects: ['num_attention_heads', 'num_key_value_heads'],
      });
    }
  }

  // ── (c) context length against RoPE scaling ──────────────────────────────
  const M0 = g(base, 'max_position_embeddings'); const M1 = g(head, 'max_position_embeddings');
  const f0 = ropeFactor(base); const f1 = ropeFactor(head);
  if (M0 != null && M1 != null) {
    if (M1 > M0 && f0 === f1) {
      out.push({
        rule: 'rope-context-drift',
        severity: 'warn',
        title: `max_position_embeddings raised ${M0} -> ${M1} with ${f1 == null ? 'no RoPE scaling' : `the RoPE scaling factor unchanged at ${f1}`}`,
        detail: `The config now admits ${M1}-token inputs, and nothing changed how positions past ${M0} are encoded. The model runs at those lengths and its positions beyond the trained range are extrapolated rather than interpolated. Raise the scaling factor by ${(M1 / M0).toFixed(2)}x with the length, or leave the length where it was.`,
        subjects: ['max_position_embeddings', 'rope_scaling'],
      });
    } else if (f0 !== f1 && M0 === M1 && f1 != null) {
      out.push({
        rule: 'rope-context-drift',
        severity: 'warn',
        title: `RoPE scaling factor moved ${f0 ?? 'none'} -> ${f1} and max_position_embeddings stayed ${M1}`,
        detail: 'Every position is now encoded for the scaled range, and the declared context is still the old one. Runtimes size the window from max_position_embeddings (vLLM\'s default max_model_len), so the extension is never used while short inputs pay for it.',
        subjects: ['rope_scaling', 'max_position_embeddings'],
      });
    } else if (f0 != null && f1 != null && f0 !== f1 && M0 !== M1) {
      const rm = M1 / M0;
      const rf = f1 / f0;
      if (Math.abs(rm / rf - 1) > 0.01) {
        out.push({
          rule: 'rope-context-drift',
          severity: 'warn',
          title: `max_position_embeddings moved x${rm.toFixed(2)} (${M0} -> ${M1}) and the RoPE factor moved x${rf.toFixed(2)} (${f0} -> ${f1})`,
          detail: 'The two were in step in the base and are not now: one of them describes a context the other does not.',
          subjects: ['max_position_embeddings', 'rope_scaling'],
        });
      }
    }
  }
  return out;
}

/** True when an object reads like a Hugging Face model config rather than any JSON file named config.json. */
export function looksLikeHFConfig(v: unknown): boolean {
  if (!isObj(v)) return false;
  if (typeof v.model_type === 'string' || Array.isArray(v.architectures)) return true;
  return NESTED.some(s => isObj(v[s]) && typeof (v[s] as Cfg).model_type === 'string');
}

// ── LoRA targets ─────────────────────────────────────────────────────────────

/** Layer types PEFT's LoRA can inject into directly. */
const PEFT_SUPPORTED = new Set(['linear', 'lmHead', 'embedding', 'conv1d', 'conv2d', 'conv3d']);
const ATTN_ROLES = new Set(['q_proj', 'k_proj', 'v_proj', 'o_proj']);
const SKIP_TYPES = new Set(['input', 'output', 'stickyNote']);

export interface LoraMatch {
  /** The target_modules as given: a list, or one string (a regex, or "all-linear"). */
  targets: string[] | string;
  /** Linear (and other PEFT-supported) modules the targets hit. */
  matched: Array<{ name: string; type: string }>;
  /** Hits per list entry; empty for a regex or a preset. */
  perTarget: Array<{ target: string; count: number }>;
  /** Hits on modules PEFT cannot inject into (attention blocks, norms, wrapper classes). */
  wrappers: Array<{ name: string; type: string }>;
  /**
   * True when some hit was on a projection this graph names by convention (a
   * q_proj opened out of an attention block, not a Linear with its own name),
   * so the hit says the graph has that projection, not that the checkpoint
   * calls it by that path.
   */
  byConvention: boolean;
  findings: EditFinding[];
}

interface Candidate {
  key: string;
  leaf: string;
  type: string;
  supported: boolean;
  module?: LoraModule;
  /** The name was invented by the inventory (a projection inside a composite layer), not read from a checkpoint. */
  invented: boolean;
}

/**
 * What a checkpoint calls the projections the inventory names by convention.
 * Only consulted for invented names: a graph built from config.json does not
 * know that GPT-2 calls its fused qkv `c_attn`, so `c_attn` must not read as a
 * name that matches nothing there. On a graph whose Linears carry their own
 * names (a trace, a parsed .py) the names are compared exactly, as PEFT does.
 */
const CHECKPOINT_ALIASES: Record<string, string[]> = {
  query: ['q_proj'], wq: ['q_proj'], q: ['q_proj'],
  key: ['k_proj'], wk: ['k_proj'], k: ['k_proj'],
  value: ['v_proj'], wv: ['v_proj'], v: ['v_proj'],
  out_proj: ['o_proj'], wo: ['o_proj', 'fc2', 'down_proj'], o: ['o_proj'], dense: ['o_proj', 'fc2'], c_proj: ['o_proj', 'fc2'],
  c_attn: ['q_proj', 'k_proj', 'v_proj'], query_key_value: ['q_proj', 'k_proj', 'v_proj'], qkv: ['q_proj', 'k_proj', 'v_proj'],
  qkv_proj: ['q_proj', 'k_proj', 'v_proj'], wqkv: ['q_proj', 'k_proj', 'v_proj'], w_pack: ['q_proj', 'k_proj', 'v_proj'], in_proj: ['q_proj', 'k_proj', 'v_proj'],
  w1: ['gate_proj', 'fc1'], w3: ['up_proj'], w2: ['down_proj', 'fc2'], gate_up_proj: ['gate_proj', 'up_proj'],
  c_fc: ['fc1'], wi: ['fc1', 'up_proj'], dense_h_to_4h: ['fc1'], dense_4h_to_h: ['fc2'], fc_in: ['fc1'], fc_out: ['fc2'],
};

const leafOf = (s: string) => s.split('.').pop() ?? s;

/**
 * Match a PEFT `target_modules` against the graph the way PEFT does: a list
 * entry matches a module whose full name equals it or ends in "." + it; a
 * single string is a regular expression matched against the whole name;
 * "all-linear" is every Linear except the output head.
 *
 * A projection the inventory opened out of a composite layer has a name the
 * inventory invented (`q_proj` inside a `groupedQueryAttention`), so for those
 * only the last segment of an entry is compared, plus the checkpoint aliases
 * above. `byConvention` says when a hit was decided that way.
 */
export function checkLoraTargets(model: ModelArchitecture, targetsIn: string[] | string, inventory: LoraTargets): LoraMatch {
  const comps = (model.components ?? []).filter(c => c && !SKIP_TYPES.has(c.type as string));
  const byNameMap = new Map(comps.map(c => [c.name, c]));
  const path = (c: MLComponent | undefined, fallback: string) => (c?.scope && c.scope.length ? c.scope : (c?.name ?? fallback));

  const candidates: Candidate[] = [];
  const opened = new Set<string>();
  for (const m of inventory.modules) {
    const c = byNameMap.get(m.layer);
    const own = m.name === m.layer;
    const key = own ? path(c, m.name) : `${path(c, m.layer)}.${m.module}`;
    candidates.push({ key, leaf: m.module, type: own ? m.type : 'linear', supported: true, module: m, invented: !own });
    if (own) opened.add(m.layer);
  }
  for (const c of comps) {
    if (opened.has(c.name)) continue;
    if ((c.type === 'linear' || c.type === 'lmHead') && (c.params ?? {}).tied === true) continue;
    const key = path(c, c.name);
    candidates.push({ key, leaf: leafOf(key), type: c.type as string, supported: PEFT_SUPPORTED.has(c.type as string), invented: false });
  }

  const findings: EditFinding[] = [];
  const perTarget: LoraMatch['perTarget'] = [];
  let hits: Candidate[] = [];
  const shown = Array.isArray(targetsIn) ? JSON.stringify(targetsIn) : JSON.stringify(targetsIn);

  const isAllLinear = (t: string) => t.toLowerCase() === 'all-linear';
  const entryMatches = (t: string, c: Candidate) => {
    if (c.key === t || c.key.endsWith(`.${t}`)) return true;
    if (!c.invented) return false;
    const lt = leafOf(t);
    return c.leaf === lt || (CHECKPOINT_ALIASES[lt.toLowerCase()] ?? []).includes(c.leaf);
  };
  const allLinear = () => candidates.filter(c => c.module && c.module.role !== 'head');

  if (typeof targetsIn === 'string') {
    if (isAllLinear(targetsIn)) hits = allLinear();
    else {
      let re: RegExp | null = null;
      try { re = new RegExp(`^(?:${targetsIn})$`); } catch { re = null; }
      if (!re) {
        findings.push({
          rule: 'lora-target-no-match',
          severity: 'block',
          title: `target_modules ${shown} is not a valid regular expression`,
          detail: 'PEFT reads a string target_modules as a regular expression matched against each full module name.',
          subjects: [targetsIn],
        });
      } else {
        const r = re;
        hits = candidates.filter(c => r.test(c.key) || (c.invented && r.test(c.leaf)));
      }
    }
  } else {
    const seen = new Set<Candidate>();
    for (const t of targetsIn) {
      const got = isAllLinear(t) ? allLinear() : candidates.filter(c => entryMatches(t, c));
      perTarget.push({ target: t, count: got.length });
      for (const c of got) seen.add(c);
    }
    hits = [...seen];
  }

  const matched = hits.filter(c => c.supported);
  const wrappers = hits.filter(c => !c.supported);
  const linearLeaves = [...new Set(candidates.filter(c => c.supported && c.module).map(c => c.leaf))];

  if (!findings.length && matched.length === 0) {
    findings.push({
      rule: 'lora-target-no-match',
      severity: 'block',
      title: `LoRA target_modules ${shown} match${Array.isArray(targetsIn) && targetsIn.length !== 1 ? '' : 'es'} no Linear module in the graph${wrappers.length ? ` (only ${plural(wrappers.length, 'non-Linear module')})` : ''}`,
      detail:
        'An adapter with nothing to attach to trains zero parameters. A first adapter like this raises in PEFT; a second one on the same model is accepted silently (peft#3533). '
        + (linearLeaves.length ? `Linear module names in this graph: ${list(linearLeaves, 12)}.` : 'This graph has no Linear module to target.'),
      subjects: Array.isArray(targetsIn) ? targetsIn : [targetsIn],
    });
  }

  if (matched.length) {
    // An entry that matched nothing while the others matched: PEFT only errors when ALL miss.
    const dead = perTarget.filter(p => p.count === 0).map(p => p.target);
    if (dead.length) {
      findings.push({
        rule: 'lora-target-partial',
        severity: 'warn',
        title: `${plural(dead.length, 'target')} matched nothing: ${list(dead)}`,
        detail: `The adapter attaches to the other entries and says nothing about these. Linear module names here: ${list(linearLeaves, 12)}.`,
        subjects: dead,
      });
    }
    // An attention projection hit in some layers and not others.
    const partialRoles: string[] = [];
    for (const role of ATTN_ROLES) {
      const total = candidates.filter(c => c.module?.role === role).length;
      const got = matched.filter(c => c.module?.role === role).length;
      if (got > 0 && got < total) partialRoles.push(`${role} in ${got} of ${total} layers`);
    }
    if (partialRoles.length) {
      findings.push({
        rule: 'lora-target-partial',
        severity: 'warn',
        title: `the targets reach only part of the attention stack: ${partialRoles.join('; ')}`,
        detail: 'The pattern names a projection in some layers and misses it in the rest, so the adapter changes some layers and leaves the others exactly as pretrained. If the layer range was deliberate, ignore this.',
        subjects: partialRoles,
      });
    }
  }

  if (wrappers.length) {
    const w = wrappers.map(c => `${c.key} (${c.type})`);
    findings.push({
      rule: 'lora-target-wrapper',
      severity: 'warn',
      title: `target_modules hit ${plural(wrappers.length, 'module')} that ${wrappers.length === 1 ? 'is' : 'are'} not a Linear: ${list(w)}`,
      detail: 'PEFT injects LoRA into nn.Linear, nn.Embedding, nn.Conv1d/2d/3d and transformers Conv1D. A class that holds a Linear without being one (Gemma4ClippableLinear, peft#3129), a whole attention block, or a norm is refused or skipped. Target the Linear inside it by its own name.',
      subjects: wrappers.map(c => c.key),
    });
  }

  return {
    targets: targetsIn,
    matched: matched.map(c => ({ name: c.key, type: c.type })),
    perTarget,
    wrappers: wrappers.map(c => ({ name: c.key, type: c.type })),
    byConvention: !(typeof targetsIn === 'string' && isAllLinear(targetsIn)) && hits.some(c => c.invented),
    findings,
  };
}

/** One markdown block for a list of edit findings: what the PR comment prints for a config.json. */
export function renderEditFindingsMarkdown(findings: EditFinding[], heading = '**Edits that run and are wrong**'): string {
  if (!findings.length) return '';
  const L = heading ? [heading] : [];
  for (const f of findings) L.push(`- ${f.severity === 'block' ? '**block**' : 'warn'} \`${f.rule}\`: ${f.title}. ${f.detail}`);
  return L.join('\n');
}
