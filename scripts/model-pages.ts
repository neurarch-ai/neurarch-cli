/**
 * `/m/` — one page per real published model, and the only number on any of
 * them that we cannot tune.
 *
 * `/a/` publishes 36 of OUR templates. Every figure on those pages is derived,
 * which is the right claim, and it is also unfalsifiable: a reader has nothing
 * to check it against. These pages take 40 checkpoints people actually download
 * from Hugging Face, reconstruct each one from its `config.json` alone with no
 * weights read anywhere, and print our parameter count NEXT TO the number of
 * scalars in the published weight files (`safetensors.total`).
 *
 * That comparison is the whole point, in both directions:
 *
 *  - Where it agrees, a reader can verify in one click that a structural
 *    derivation reproduces a real checkpoint. Nothing else we publish can be
 *    checked by a stranger in under a minute.
 *  - Where it disagrees, the page says so, at the size of the disagreement. It
 *    has already been worth it: diffing these 40 is what found that
 *    `distilbert-base-uncased` came back as BERT-base, 62% too large, because
 *    four config keys were missing from the alias table.
 *
 * ── What "published" is, exactly ────────────────────────────────────────────
 *
 * `safetensors.total` from the Hub API: the number of scalars actually stored
 * in the checkpoint. It is not the paper's headline figure and it is not always
 * a parameter count. Three things make it something else, all of them readable
 * from the config BEFORE the delta is computed, which is why the classification
 * below keys off the config and never off the size of the miss:
 *
 *  - `quantized`     packed storage. An FP4 checkpoint stores several logical
 *                    parameters per element, so the file's tensor count is not
 *                    a parameter count in either direction.
 *  - `multi-tower`   the config declares vision / audio / text sub-configs. The
 *                    checkpoint carries every tower; the graph carries the ones
 *                    the reader builds.
 *  - `shared-weights` the checkpoint reuses one block's weights across N layers
 *                    (ALBERT's `num_hidden_groups`). A structural graph counts
 *                    N blocks because there are N blocks.
 *
 * One more thing the file can contain that the model does not: a tied
 * embedding written to disk twice (`lm_head.weight` beside
 * `model.embed_tokens.weight`). That one is not an exclusion. It is read off
 * the safetensors header (`scripts/storedHead.ts`, committed as
 * `public/models/_stored-heads.json`), and the second copy is added to the
 * derived side of the comparison with a line on the page that says so.
 *
 * The headline agreement rate is computed over `comparable` models only, and
 * the count of each exclusion is printed beside it. Selecting on the delta
 * instead would be the single most flattering bug available here, the same one
 * `lib/rankCandidates.ts` refuses in its tie handling.
 *
 * ── Where the inputs come from ──────────────────────────────────────────────
 *
 * `public/models/<key>/hf.json`, committed, written by
 * `npm run fetch:model-snapshots` (the only networked step). This generator is
 * hermetic, so `model-pages.test.ts` can rebuild it in memory and diff against
 * what is committed, the same freshness gate `/a/`, `/d/` and `/r/` have.
 *
 * NEVER hand-edit anything under `public/m/`. Edit this file.
 */
import fs from 'node:fs';
import path from 'node:path';
import { convertHFConfigToModel, normalizeAndAugmentConfig, notModelledFor } from '../src/utils/hfModelLoader';
import {
  buildPlan, type ModelPlan, maxBatchFor, deviceMapFor, trainingPeakFor, tokenSeqLenOf,
  FIT_HEADROOM, OPTIMIZER_K, UPPER_K, UPPER_COVERAGE, withSeqLen,
} from '../src/utils/modelPlan';
import { inferencePeakFor } from '../src/utils/inferenceMemory';
import { head, FOOT, SITE } from './architecture-pages';
import { propagateShapes } from '../src/utils/shapeInference';
import { componentRegistry } from '../src/components/MLComponents/componentRegistry';
import { lintModelGraph, type EngineFinding } from '../src/utils/lintGraph';
import type { ModelArchitecture, TensorShape } from '../src/types';
import { storedTwice, type StoredTwice, type TensorInfo } from './storedHead';

/** Agreement this close counts as reproducing the checkpoint. Chosen before
 *  the numbers were looked at: 2% is under the size of one layer in every model
 *  in the set, so a miss that small cannot be a structural misreading. */
export const AGREE_TOLERANCE = 0.02;

export interface Snapshot {
  modelId: string;
  name: string;
  modelType: string;
  pipelineTag: string | null;
  downloads: number;
  familyDownloads: number;
  publishedParams: number;
  publishedSource: string;
  fetchedAt: string;
  config: Record<string, unknown>;
  /**
   * hf_quant_config.json, when config.json names no quantization and the repo
   * ships this file (NVIDIA ModelOpt <= 0.29). Kept apart from `config` so
   * `classify` reads the config as the repo states it; a reader that sizes
   * memory merges it with `withHfQuantConfig` (src/utils/serveConfigCheck.ts),
   * as vLLM does.
   */
  hfQuantConfig?: Record<string, unknown>;
  /**
   * The head and input-embedding tensors the checkpoint's safetensors headers
   * list (`scripts/storedHead.ts`). Joined from `_stored-heads.json` at build
   * time and read live by the CLI. Absent means nobody read the header, which
   * is not the same as "stored once", and the build refuses it for `/m/`.
   */
  storedTensors?: { tensors: TensorInfo[]; source: string; fetchedAt: string } | null;
}

export type Comparability = 'comparable' | 'quantized' | 'custom-code' | 'multi-tower' | 'shared-weights';

export interface ModelFacts {
  key: string;
  snap: Snapshot;
  plan: ModelPlan;
  derivedParams: number;
  /**
   * A tied matrix the checkpoint writes to disk twice, or null. Decided by the
   * header (`storedTwice`), never by the miss. When set, the comparison is
   * derived + `storedTwice.extra` against the file: those scalars are in the
   * file and are one matrix in the model.
   */
  storedTwice: StoredTwice | null;
  /** (derived + storedTwice.extra) / published. 1 is exact. */
  ratio: number;
  /** |ratio - 1|, the number the table sorts and the headline counts. */
  absDelta: number;
  comparability: Comparability;
  /** Why it is not comparable, in the sentence the page prints. Null when it is. */
  caveat: string | null;
  /** Config-declared mechanisms the graph does not carry (`notModelledFor`), one sentence each. */
  notModelled: string[];
  agrees: boolean;
  layers: { index: number; name: string; typeLabel: string; outShape: string }[];
  /** Tokens per sample the structure table's shapes were propagated at: the config's maximum context. Null for a non-token input. */
  structureSeqLen: number | null;
  findings: EngineFinding[];
  sizing: Sizing;
}

// ── Sizing: what fits where ──────────────────────────────────────────────────

/** The cards a platform lead books, by memory size. Two 80 GB parts share a row because they are one answer. */
export const SIZING_CARDS: ReadonlyArray<{ label: string; gb: number }> = [
  { label: 'T4', gb: 16 },
  { label: 'L4', gb: 24 },
  { label: 'A100', gb: 40 },
  { label: 'A100 / H100', gb: 80 },
  { label: 'H200', gb: 141 },
];

/** `buildPlan` sizes activations at this batch when no run is passed; the per-sample term is read back from it. */
export const PLAN_BATCH = 32;
/** Serving context: prompt plus generated tokens, capped at the model's own context. */
export const SERVE_TOKENS = 4096;
export const LORA_RANK = 16;

/** One card's answer for one job: the largest batch, a two-card split, or nothing. */
export type CardAnswer =
  /**
   * `upperBatch` is the largest batch the conservative peak (x UPPER_K) fits;
   * null means the card holds batch 1 on the point estimate only: borderline.
   */
  | { kind: 'batch'; batch: number; upperBatch?: number | null }
  | { kind: 'split'; first: number; second: number }
  | { kind: 'none' }
  | { kind: 'unknown' };

export interface Floor { h200: number; gb80: number }

export interface Sizing {
  /** Tokens per sample the training numbers were sized at. */
  trainSeqLen: number | null;
  /** Full fine-tune peak at batch 1, GB before headroom; null when no activation propagated. */
  fullBatch1Gb: number | null;
  /** Weights + gradients + AdamW state alone, GB: what no batch size removes. */
  fullFixedGb: number;
  /** LoRA r=16 all-linear peak at batch 1, GB before headroom; null without targets or activations. */
  loraBatch1Gb: number | null;
  loraTrainableParams: number | null;
  /** Serving numbers at bf16; null when weights could not be counted. */
  serve: null | {
    tokens: number;
    weightsGb: number;
    kvPerSequenceGb: number;
    statePerSequenceGb: number;
  };
  cards: Array<{ label: string; gb: number; full: CardAnswer; lora: CardAnswer; serve: CardAnswer }>;
  /**
   * Per job, when no row above holds it (not one card, not a two-card split):
   * the fewest cards of each large size whose memory adds up to the batch-1
   * peak with headroom, as if it sharded perfectly evenly. A floor, not a plan.
   */
  floors: { full: Floor | null; lora: Floor | null; serve: Floor | null };
}

function sizingFor(model: ModelArchitecture, plan: ModelPlan): Sizing {
  const c = plan.cost;
  const params = plan.model.params;
  const fullFixedGb = c.activationGb == null ? c.peakGb : c.peakGb - c.activationGb;
  const perSample = c.activationGb == null ? null : c.activationGb / PLAN_BATCH;
  const lora = trainingPeakFor(
    { params, peakGb: c.peakGb, activationGb: 0, lora: plan.lora },
    { peft: 'lora', rank: LORA_RANK, targets: ['all-linear'] },
  );
  const loraFixedGb = lora?.peakGb ?? null;
  const ctx = tokenSeqLenOf(model);
  const serveTokens = Math.min(SERVE_TOKENS, ctx ?? SERVE_TOKENS);
  // Serving is sized for a token model only: a KV cache at 4k tokens is not a
  // question an image classifier has, and its weights alone are not a sizing.
  const inf = ctx == null ? null : inferencePeakFor(model, { batch: 1, promptTokens: serveTokens, genTokens: 0, precision: 'bf16' });
  const serve = inf
    ? { tokens: serveTokens, weightsGb: inf.weightsGb, kvPerSequenceGb: inf.kvPerSequenceGb, statePerSequenceGb: inf.stateBytesPerSequence / 1e9 }
    : null;

  const train = (fixed: number | null, gb: number): CardAnswer => {
    if (fixed == null || perSample == null) return { kind: 'unknown' };
    const b = maxBatchFor({ footprintGb: fixed, activationPerSampleGb: perSample }, gb);
    const upper = maxBatchFor({ footprintGb: fixed * UPPER_K, activationPerSampleGb: perSample * UPPER_K }, gb);
    return b == null ? { kind: 'none' } : { kind: 'batch', batch: b, upperBatch: upper };
  };
  const cards = SIZING_CARDS.map(({ label, gb }) => {
    let full = train(fullFixedGb, gb);
    // One card cannot hold batch 1; the split is the greedy pipeline cut the
    // plan's own twoCardSplit uses, at batch 1 rather than the plan's 32.
    if (full.kind === 'none' && perSample != null && (fullFixedGb + perSample) * FIT_HEADROOM <= 2 * gb) {
      // At the length the plan sized, not the config's maximum `model` carries.
      const map = deviceMapFor(withSeqLen(model, c.seqLen).model, [gb, gb], { batchSize: 1, attention: c.attention });
      if (map.fits && map.splits.length === 2) full = { kind: 'split', first: map.splits[0].layers, second: map.splits[1].layers };
    }
    let srv: CardAnswer = { kind: 'unknown' };
    if (serve) {
      const per = serve.kvPerSequenceGb + serve.statePerSequenceGb;
      if ((serve.weightsGb + per) * FIT_HEADROOM > gb) srv = { kind: 'none' };
      else if (per > 0) {
        let b = Math.max(1, Math.floor((gb / FIT_HEADROOM - serve.weightsGb) / per));
        while (b > 1 && (serve.weightsGb + per * b) * FIT_HEADROOM > gb) b--;
        srv = { kind: 'batch', batch: b };
      }
    }
    return { label, gb, full, lora: train(loraFixedGb, gb), serve: srv };
  });
  const fullBatch1Gb = perSample == null ? null : fullFixedGb + perSample;
  const loraBatch1Gb = loraFixedGb == null || perSample == null ? null : loraFixedGb + perSample;
  const serveBatch1Gb = serve ? serve.weightsGb + serve.kvPerSequenceGb + serve.statePerSequenceGb : null;
  const floor = (job: 'full' | 'lora' | 'serve', gb: number | null): Floor | null =>
    gb == null || cards.some((x) => x[job].kind === 'batch' || x[job].kind === 'split')
      ? null
      : { h200: Math.ceil((gb * FIT_HEADROOM) / 141), gb80: Math.ceil((gb * FIT_HEADROOM) / 80) };
  return {
    trainSeqLen: c.seqLen,
    fullBatch1Gb,
    fullFixedGb,
    loraBatch1Gb,
    loraTrainableParams: lora?.trainableParams ?? null,
    serve,
    cards,
    floors: { full: floor('full', fullBatch1Gb), lora: floor('lora', loraBatch1Gb), serve: floor('serve', serveBatch1Gb) },
  };
}

export const floorCell = (f: Floor | null): string => (f ? `at least ${f.h200} x H200 or ${f.gb80} x 80 GB` : '');

/** The number printed in a card cell. Plain text; the HTML render adds the class. */
export function cardCell(a: CardAnswer): string {
  switch (a.kind) {
    case 'batch': return a.upperBatch === null ? `batch ${a.batch}, borderline` : `batch ${a.batch}`;
    case 'split': return `2 cards at batch 1 (${a.first} + ${a.second} layers)`;
    case 'none': return 'does not fit at batch 1';
    default: return 'not sized';
  }
}

function fmtGb(gb: number): string {
  if (gb >= 1000) return `${(gb / 1000).toFixed(2)} TB`;
  if (gb >= 100) return `${gb.toFixed(0)} GB`;
  if (gb >= 10) return `${gb.toFixed(1)} GB`;
  if (gb >= 0.1) return `${gb.toFixed(2)} GB`;
  return `${(gb * 1000).toFixed(gb * 1000 >= 10 ? 0 : 1)} MB`;
}

// ── The answer to the search, in the page's own numbers ─────────────────────
//
// People land on these pages asking "how much GPU memory to fine-tune <model>"
// or "<model> VRAM requirements". The title, the meta description and the
// first heading answer that with numbers the page already prints below: the
// batch-1 peak from `sizingFor` and the smallest row of the card table that
// holds it. Nothing here computes a new number, and every sentence carries the
// qualifier the table carries (batch 1, the sequence length, LoRA's rank and
// base precision, estimate not measurement).

/** Titles longer than this are cut off in a search result. */
export const TITLE_MAX = 60;

/** The smallest row of the card table that holds a job at batch 1, in words; null when the table says nothing. */
export function smallestCardPhrase(s: Sizing, job: 'full' | 'lora'): string | null {
  const single = s.cards.find((c) => c[job].kind === 'batch');
  if (single) {
    const a = single[job] as Extract<CardAnswer, { kind: 'batch' }>;
    return a.upperBatch === null
      ? `borderline on one ${single.label} ${single.gb} GB`
      : `fits one ${single.label} ${single.gb} GB`;
  }
  const split = s.cards.find((c) => c[job].kind === 'split');
  if (split) return `2 x ${split.label} ${split.gb} GB, split by layer`;
  const floor = s.floors[job];
  if (floor) return `at least ${floor.h200} x H200 sharded`;
  return null;
}

/**
 * The page title: as much of the answer as fits in TITLE_MAX, richest first.
 * A number beats the brand, so each wording is tried with the brand and then
 * without it before a poorer wording is tried.
 */
export function pageTitle(name: string, s: Sizing): string {
  const full = s.fullBatch1Gb == null ? null : fmtGb(s.fullBatch1Gb);
  const lora = s.loraBatch1Gb == null ? null : fmtGb(s.loraBatch1Gb);
  const brand = ' | Neurarch';
  const candidates = [
    ...(full && lora ? [`${name} fine-tune VRAM: ${full} full, ${lora} LoRA`, `${name} VRAM: ${full} full, ${lora} LoRA`] : []),
    ...(full ? [`${name} fine-tune VRAM: ${full} full`, `${name} VRAM: ${full} full fine-tune`, `${name} VRAM: ${full} full`] : []),
    `${name} fine-tune VRAM`,
    `${name} VRAM`,
  ];
  for (const c of candidates) {
    if (c.length + brand.length <= TITLE_MAX) return c + brand;
    if (c.length <= TITLE_MAX) return c;
  }
  return name;
}

/** The first sentence of the description and of the page: what fine-tuning takes, with the table's qualifiers. */
export function fineTuneAnswer(f: Pick<ModelFacts, 'snap' | 'sizing' | 'comparability'>): string | null {
  const s = f.sizing;
  if (s.fullBatch1Gb == null) return null;
  const at = s.trainSeqLen != null ? `at batch 1 and ${s.trainSeqLen} tokens` : 'at batch 1';
  const fullCard = smallestCardPhrase(s, 'full');
  const parts = [`Fine-tuning ${f.snap.name} ${at} takes about ${fmtGb(s.fullBatch1Gb)} of GPU memory for a full fine-tune${fullCard ? ` (${fullCard})` : ''}`];
  if (s.loraBatch1Gb != null) {
    const loraCard = smallestCardPhrase(s, 'lora');
    parts.push(`${fmtGb(s.loraBatch1Gb)} with LoRA r=${LORA_RANK} on a bf16 base${loraCard ? ` (${loraCard})` : ''}`);
  }
  const scope = f.comparability === 'multi-tower' ? ', for the towers the graph reconstructs'
    : f.comparability === 'custom-code' ? ', reading the config under transformers semantics'
    : '';
  return `${parts.join(', and ')}. Estimated from the model's structure${scope}, not measured.`;
}

/** The assumptions, printed once under the table. Built from the same constants the numbers used. */
export function sizingAssumptions(f: Pick<ModelFacts, 'sizing' | 'structureSeqLen' | 'plan'>): string {
  const s = f.sizing;
  const seq = s.trainSeqLen != null ? `${s.trainSeqLen} tokens per sample` : 'the input shape in the structure table';
  const ctxNote = s.trainSeqLen != null && f.structureSeqLen != null && s.trainSeqLen < f.structureSeqLen
    ? ` (2048, or the model's context when shorter; the structure table is at the config's maximum, ${f.structureSeqLen})`
    : s.trainSeqLen != null ? ' (2048, or the model\'s context when shorter)' : '';
  const attn = f.plan.cost.attention === 'eager' ? 'eager attention' : 'SDPA attention (no score matrix stored)';
  const parts = [
    `Training: ${seq}${ctxNote}, AdamW with bf16 autocast, ${attn}, ${FIT_HEADROOM}x headroom on every card.`,
    `Full fine-tune holds weights, gradients and optimizer state (${OPTIMIZER_K} x 16 bytes per parameter) plus activations.`,
    `LoRA is r=${LORA_RANK} on every linear layer but the head, base frozen in bf16 (2 bytes per parameter), adapters at full AdamW state, same activations.`,
    'A two-card split is a contiguous layer cut (pipeline parallel), computed only where one card cannot hold batch 1.',
    ...(f.sizing.cards.some((c) => (c.full.kind === 'batch' && c.full.upperBatch === null) || (c.lora.kind === 'batch' && c.lora.upperBatch === null))
      ? [`"Borderline" means the card holds batch 1 on the estimate but not on the conservative peak (the estimate x ${UPPER_K}, at or above the measured peak on ${Math.round(UPPER_COVERAGE * 100)}% of held-out runs): measure one step before reserving it.`]
      : []),
    ...(f.sizing.floors.full || f.sizing.floors.lora || f.sizing.floors.serve
      ? ['"Sharded" is a floor: the batch-1 peak with headroom divided across cards as if it split perfectly evenly (FSDP / ZeRO-3 for training, tensor parallel for serving), with no communication buffers counted.']
      : []),
  ];
  if (s.serve) {
    parts.push(`Serving: bf16 weights plus the KV cache of ${s.serve.tokens} tokens per sequence${s.serve.statePerSequenceGb > 0 ? ' plus the fixed recurrent state of the SSM / linear-attention layers' : ''}; prefill working set, CUDA context and framework reserve not counted.`);
  }
  return parts.join(' ');
}

/** The did-not-fit count from the generated calibration table, quoted beside every estimate. */
export interface CalibrationQuote {
  /** Card checks where a measured run did not fit. */
  noFit: number;
  /** Of those, how many the held-out estimate flagged before launch. */
  flagged: number;
}

/** Read from `public/memory-calibration.json`, never typed: the same pair the landing quotes. */
export function calibrationQuote(publicDir: string): CalibrationQuote {
  const j = JSON.parse(fs.readFileSync(path.join(publicDir, 'memory-calibration.json'), 'utf8')) as {
    noFitChecks: number; summary: Array<{ key: string; saidFitsButOom: number }>;
  };
  const held = j.summary.find((x) => x.key === 'heldOut');
  if (!held) throw new Error('memory-calibration.json has no heldOut row');
  return { noFit: j.noFitChecks, flagged: j.noFitChecks - held.saidFitsButOom };
}

export function calibrationSentence(q: CalibrationQuote): string {
  return `These are estimates from the graph, not measurements. Against measured runs, held out by architecture, the estimate flagged ${q.flagged} of the ${q.noFit} jobs that did not fit their card and said "fits" on the other ${q.noFit - q.flagged}.`;
}

export interface BuildResult {
  facts: ModelFacts[];
  files: Record<string, string>;
  held: string[];
  skipped: string[];
}

const esc = (s: string): string =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

const fmtShape = (s: TensorShape | null | undefined): string =>
  Array.isArray(s) && s.length > 0 ? s.join(' × ') : '';

function fmtParams(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(n / 1e9 >= 100 ? 0 : 2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n / 1e6 >= 100 ? 0 : 1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

function fmtDownloads(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(n / 1e6 >= 100 ? 0 : 1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return String(n);
}

/** Signed percentage, e.g. "+1.4%" or "-62.5%". */
function fmtDelta(ratio: number): string {
  const pct = (ratio - 1) * 100;
  const digits = Math.abs(pct) < 10 ? 2 : Math.abs(pct) < 100 ? 1 : 0;
  return `${pct >= 0 ? '+' : ''}${pct.toFixed(digits)}%`;
}

/**
 * Read from the config, never from the delta. See the header: classifying on
 * the size of the miss would let the headline rate be tuned by moving models
 * out of the comparable set the moment they embarrass it.
 */
/**
 * Every `*_config` object anywhere in the config that carries model dimensions.
 *
 * At any depth, because a declaration one level down is still a declaration:
 * `Qwen3-ASR-1.7B` puts `audio_config` and `text_config` inside `thinker_config`,
 * and a top-level-only search called that a single-tower model and then reported
 * it 93% too small. The dimension test is the one `normalizeAndAugmentConfig`
 * already uses, so "has sub-models" means the same thing here as it does in the
 * loader.
 */
export function subModelKeys(config: Record<string, any>, depth = 0): string[] {
  if (depth > 3 || !config || typeof config !== 'object') return [];
  const found: string[] = [];
  for (const [k, v] of Object.entries(config)) {
    if (!v || typeof v !== 'object' || Array.isArray(v)) continue;
    const dims = v.hidden_size || v.d_model || v.n_embd || v.num_hidden_layers || v.num_layers;
    if (k.endsWith('_config') && dims) found.push(k);
    found.push(...subModelKeys(v, depth + 1));
  }
  return found;
}

/** The `/m/<key>` slug. The snapshot fetcher writes files named by it and the
 *  CLI links to the page by it, so it lives here rather than in either. */
export function keyFor(modelId: string): string {
  return modelId
    .split('/')
    .pop()!
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '');
}

export function classify(config: Record<string, any>): { kind: Comparability; caveat: string | null } {
  const q = config.quantization_config ?? config.text_config?.quantization_config;
  if (q) {
    const method = String(q.quant_method ?? 'a packing scheme');
    return {
      kind: 'quantized',
      caveat: `This checkpoint is stored quantized (${method}). The tensor count in the file counts stored elements under a packing scheme, not logical parameters, so the two numbers below are not measuring the same thing in either direction.`,
    };
  }
  // `auto_map` is the config saying, in the config, that the architecture is
  // defined by a Python file in the repository rather than by `transformers`.
  // Our reconstruction reads those keys under `transformers` semantics, so for
  // these repos it was never reading the same model, and the two numbers were
  // never measuring the same thing. This is the same class of statement as
  // multi-tower: decided by the presence of a key, before any delta exists.
  // It is worth stating why this is not selection on the delta with extra
  // steps, because it moves the headline a long way: the rule was written from
  // 1,190 scanned checkpoints where repos WITHOUT `auto_map` reproduce at 79%
  // with a 0.4% median miss and repos WITH it reproduce at 26% with a 16%
  // median. A rule that splits a corpus that cleanly is describing something
  // real about what a config declares, and it would have been the same rule
  // had it been written before the scan.
  if (config.auto_map) {
    const entries = Object.values(config.auto_map as Record<string, unknown>).map(String);
    const file = entries.find((v) => v.includes('--') === false && v.includes('.'))?.split('.')[0];
    return {
      kind: 'custom-code',
      caveat: `This repository ships its own modeling code (\`auto_map\`${file ? `, e.g. \`${file}.py\`` : ''}), so \`config.json\` names a class in the repo rather than an architecture \`transformers\` defines. The graph below is what those config keys mean under \`transformers\` semantics, which is not necessarily what the repo's own file builds. A gap here is a statement about what we read, not about the checkpoint.`,
    };
  }
  // Not a list of key names. A nested object that carries model dimensions IS a
  // sub-model, and this is the same predicate `normalizeAndAugmentConfig` uses
  // to decide a config has sub-configs at all. Writing the rule as a definition
  // rather than a list is what stops it from being tuned: adding `audio_config`
  // the day an audio model embarrasses the table would be selection on the
  // delta with extra steps.
  const towers = subModelKeys(config);
  if (towers.length >= 2) {
    return {
      kind: 'multi-tower',
      caveat: `The config declares ${towers.length} sub-models (${towers.join(', ')}). The published checkpoint carries all of them; the graph below carries the towers the reader reconstructs. A gap here is a statement about what we read, not about the checkpoint.`,
    };
  }
  const groups = Number(config.num_hidden_groups ?? 0);
  const layers = Number(config.num_hidden_layers ?? 0);
  if (groups > 0 && layers > 0 && groups < layers) {
    return {
      kind: 'shared-weights',
      caveat: `This checkpoint reuses ${groups === 1 ? 'one block' : `${groups} blocks`} of weights across ${layers} layers (\`num_hidden_groups\`). The graph counts ${layers} blocks because there are ${layers} blocks in the forward pass, so a structural count is necessarily larger than the file.`,
    };
  }
  return { kind: 'comparable', caveat: null };
}

export function factsFor(key: string, snap: Snapshot): ModelFacts | { skipped: string } {
  const normalised = normalizeAndAugmentConfig({ ...snap.config, _configSource: 'config' } as any, snap.modelId);
  const { components, connections } = convertHFConfigToModel(snap.modelId, normalised);
  const model: ModelArchitecture = {
    id: key, name: snap.name, components, connections, createdAt: '', updatedAt: '',
  } as ModelArchitecture;
  // Sized at the same default sequence length the CLI uses (2048, or the
  // config's context when shorter), so the page and `npx neurarch` print one
  // peak for one checkpoint. max_position_embeddings is a limit, not a length.
  const plan = buildPlan(model, { seqLen: 'default' });
  if (plan.run.legal === false) {
    return { skipped: `${key}: our verifier says the reconstructed graph will not forward-pass (${plan.run.blockers[0]?.title ?? 'blocked'})` };
  }
  const derivedParams = plan.model.params;
  if (!derivedParams) return { skipped: `${key}: the reconstruction carries no parameters` };

  const { kind, caveat } = classify(snap.config as any);
  const twice = snap.storedTensors ? storedTwice(snap.config as any, snap.storedTensors.tensors) : null;
  const ratio = (derivedParams + (twice?.extra ?? 0)) / snap.publishedParams;
  const absDelta = Math.abs(ratio - 1);
  const prop = propagateShapes(model);
  const structureSeqLen = tokenSeqLenOf(model);
  const layers = components.map((c, i) => ({
    index: i + 1,
    name: String(c.name ?? c.type),
    typeLabel: componentRegistry[c.type as keyof typeof componentRegistry]?.name ?? String(c.type),
    outShape: fmtShape(prop.shapes.get(c.id)?.out),
  }));

  return {
    key, snap, plan, derivedParams, storedTwice: twice, ratio, absDelta,
    comparability: kind, caveat,
    notModelled: notModelledFor(normalised),
    agrees: kind === 'comparable' && absDelta <= AGREE_TOLERANCE,
    layers,
    structureSeqLen,
    findings: lintModelGraph(model),
    sizing: sizingFor(model, plan),
  };
}

/**
 * The line the page and the CLI print when the file stores a tied matrix twice.
 * One function, so the two cannot word it differently.
 */
export function storedTwiceSentence(t: StoredTwice): string {
  const n = t.extra >= 1e9 ? `${(t.extra / 1e9).toFixed(2)}B` : `${(t.extra / 1e6).toFixed(1)}M`;
  return `The checkpoint stores the tied embedding twice: +${n} (\`${t.head}\` and \`${t.embedding}\`, ${t.shape.join(' x ')}). The model has one such matrix and the count above has it once; the delta compares that count plus the second copy against the file.`;
}

// ── The headline, in one place so the page and the JSON cannot disagree ──────

export interface Agreement {
  comparable: number;
  agreeing: number;
  /** Median |derived/published - 1| over the comparable set. */
  medianAbsDelta: number;
  excluded: Record<Exclude<Comparability, 'comparable'>, number>;
}

export function agreement(facts: ModelFacts[]): Agreement {
  const comparable = facts.filter((f) => f.comparability === 'comparable');
  const sorted = [...comparable].map((f) => f.absDelta).sort((a, b) => a - b);
  const mid = sorted.length === 0 ? 0
    : sorted.length % 2 ? sorted[(sorted.length - 1) / 2]
    : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2;
  return {
    comparable: comparable.length,
    agreeing: comparable.filter((f) => f.agrees).length,
    medianAbsDelta: mid,
    excluded: {
      quantized: facts.filter((f) => f.comparability === 'quantized').length,
      'custom-code': facts.filter((f) => f.comparability === 'custom-code').length,
      'multi-tower': facts.filter((f) => f.comparability === 'multi-tower').length,
      'shared-weights': facts.filter((f) => f.comparability === 'shared-weights').length,
    },
  };
}

export function headlineSentence(a: Agreement): string {
  return `${a.agreeing} of ${a.comparable} comparable checkpoints are reproduced within ${(AGREE_TOLERANCE * 100).toFixed(0)}% from config alone; the median miss is ${(a.medianAbsDelta * 100).toFixed(1)}%.`;
}

// ── The pages ────────────────────────────────────────────────────────────────

/** Only what `/a/arch.css` does not already carry. Kept small on purpose: two
 *  page families that drift apart visually read as two products. */
const EXTRA_CSS = `
  <style>
    .cmp { display: grid; grid-template-columns: 1fr 1fr auto; gap: 12px; align-items: stretch; margin: 0 0 10px; }
    .cmp .box { border: 1px solid var(--line); border-radius: 11px; background: var(--card); padding: 13px 16px; }
    .cmp .box .k { font-size: 11px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; color: var(--soft); }
    .cmp .box .v { font-size: 25px; font-weight: 800; letter-spacing: -.02em; margin-top: 2px; }
    .cmp .box .n { font-size: 12px; color: var(--soft); font-variant-numeric: tabular-nums; }
    .cmp .box.delta { min-width: 132px; text-align: center; display: flex; flex-direction: column; justify-content: center; }
    .cmp .box.delta.ok { border-color: #b8e2cf; background: #f2fbf7; }
    .cmp .box.delta.ok .v { color: var(--ok); }
    .cmp .box.delta.off { border-color: #ecd7a8; background: #fdf8ee; }
    .cmp .box.delta.off .v { color: var(--warn); }
    .caveat { border-left: 3px solid var(--warn); background: #fdf8ee; border-radius: 0 8px 8px 0; padding: 11px 14px; font-size: 13.5px; color: var(--muted); margin: 0 0 14px; }
    table.m { width: 100%; border-collapse: collapse; font-size: 13.5px; }
    table.m th, table.m td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
    table.m th { font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: var(--soft); }
    table.m td.num { text-align: right; font-variant-numeric: tabular-nums; }
    table.m td.ok { color: var(--ok); font-weight: 600; }
    table.m td.off { color: var(--warn); font-weight: 600; }
    table.m td.na { color: var(--soft); }
    table.m td.split { color: var(--warn); }
    table.m td.edge { color: var(--warn); }
    table.m.sizing td { font-variant-numeric: tabular-nums; }
    table.m.sizing td.num { text-align: left; }
    table.m.sizing tr.floor td { color: var(--muted); font-style: italic; }
    .tag { display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: .03em; text-transform: uppercase; padding: 2px 7px; border-radius: 999px; border: 1px solid var(--line); color: var(--soft); }
    /* The phone. The shared sheet at /a/arch.css carries the rest of it; these
       rules are the ones that only exist here. The 132px floor under the delta
       box held the three-column row wider than a phone screen and gave the page
       a 24px
       horizontal scroll, which is the worst kind: the page moves under a thumb
       and nothing is at the end of it. The two counts stay side by side because
       the comparison IS the page; the delta drops underneath them. */
    @media (max-width: 600px) {
      .cmp { grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 9px; }
      .cmp .box { padding: 11px 12px; }
      .cmp .box .v { font-size: 21px; }
      .cmp .box.delta { grid-column: 1 / -1; min-width: 0; }
      table.m th, table.m td { padding: 7px 9px; white-space: normal; }
      table.m td.num, table.m td.na { white-space: nowrap; }
    }
  </style>
`;

function deltaBox(f: ModelFacts): string {
  const cls = f.comparability !== 'comparable' ? '' : f.agrees ? 'ok' : 'off';
  return `<div class="box delta ${cls}"><div class="k">Delta</div><div class="v">${esc(fmtDelta(f.ratio))}</div></div>`;
}

/** The cost half of the plan's assumptions sentence; the memory half is replaced by `sizingAssumptions`. */
export function costAssumptions(plan: ModelPlan): string {
  const a = plan.cost.assumptions;
  const i = a.indexOf('. GPU fit is');
  return i === -1 ? a : a.slice(0, i + 1);
}

function cellHtml(a: CardAnswer): string {
  const cls = a.kind === 'batch' ? (a.upperBatch === null ? 'num edge' : 'num') : a.kind === 'split' ? 'split' : a.kind === 'none' ? 'off' : 'na';
  return `<td class="${cls}">${esc(cardCell(a))}</td>`;
}

function sizingHtml(f: ModelFacts, calib: CalibrationQuote): string {
  const s = f.sizing;
  const seq = s.trainSeqLen != null ? ` at ${s.trainSeqLen} tokens` : '';
  const stat = (k: string, v: string) => `      <div class="stat"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`;
  const stats = [
    stat(`Full fine-tune, batch 1${seq}`, s.fullBatch1Gb == null ? 'not sized' : fmtGb(s.fullBatch1Gb)),
    stat(`LoRA r=${LORA_RANK}, batch 1${seq}`, s.loraBatch1Gb == null ? 'not sized' : fmtGb(s.loraBatch1Gb)),
    ...(s.serve ? [
      stat('Serve: bf16 weights', fmtGb(s.serve.weightsGb)),
      stat(`Serve: KV cache, ${s.serve.tokens} tokens`, fmtGb(s.serve.kvPerSequenceGb)),
      ...(s.serve.statePerSequenceGb > 0 ? [stat('Serve: recurrent state', fmtGb(s.serve.statePerSequenceGb))] : []),
    ] : []),
  ];
  const serveHead = s.serve ? `Serve bf16, ${s.serve.tokens} tokens` : 'Serve bf16';
  const hasFloor = Boolean(s.floors.full || s.floors.lora || (s.serve && s.floors.serve));
  return `
    <h2 id="memory">Memory: what fits on which card</h2>
    <p class="sub">Largest batch per card. Training is sized at <b>${s.trainSeqLen != null ? `${s.trainSeqLen} tokens` : 'the input shape below'}</b> per sample${s.serve ? `, serving at <b>${s.serve.tokens} tokens</b> per sequence` : ''}.</p>
    <div class="stats">
${stats.join('\n')}
    </div>
    <div class="table-wrap" style="margin-top:10px">
      <table class="m sizing">
        <thead><tr><th>Card</th><th>Full fine-tune</th><th>LoRA r=${LORA_RANK}</th>${s.serve ? `<th>${esc(serveHead)}</th>` : ''}</tr></thead>
        <tbody>
${s.cards.map((c) => `          <tr><td>${esc(c.label)} <span class="na">${c.gb} GB</span></td>${cellHtml(c.full)}${cellHtml(c.lora)}${s.serve ? cellHtml(c.serve) : ''}</tr>`).join('\n')}
${hasFloor ? `          <tr class="floor"><td>Sharded, by memory alone</td><td>${esc(floorCell(s.floors.full))}</td><td>${esc(floorCell(s.floors.lora))}</td>${s.serve ? `<td>${esc(floorCell(s.floors.serve))}</td>` : ''}</tr>\n` : ''}        </tbody>
      </table>
    </div>
    <p class="sub" style="margin-top:8px">${esc(sizingAssumptions(f))}</p>
    <p class="caveat">${esc(calibrationSentence(calib))} <a href="/memory-calibration.html">Every measured run</a>.</p>
`;
}

/**
 * The other half of the page: what changed upstream. The change tracker
 * (scripts/modelChanges.ts, scripts/modelAdvisories.ts) keeps a revision
 * history, OSV advisories and a badge for every model it follows, and a
 * reader who came here to ask "will it fit" usually needs "did it change"
 * next. Linked only when the tracker follows this exact Hugging Face id, so a
 * link never lands on a 404. The set is read from the tracker's own rows
 * (`trackedModelIds`), the same rows the feeds are built from.
 */
export function changesHtml(modelId: string): string {
  return `    <h2>What changed upstream</h2>
    <div class="card">
      <p style="margin:0 0 10px">The change tracker follows <code>${esc(modelId)}</code>: every revision it has read, what changed in the config, tokenizer, chat template or weights between them, and an OSV advisory per change.</p>
      <div class="chips">
        <a class="chip" href="${esc(feedPagePath(modelId))}">Revision history and changes</a>
        <a class="chip" href="/changes-feeds/badge/${esc(modelId)}.json">Badge JSON</a>
        <a class="chip" href="/changes-feeds/advisories/index.json">OSV advisories</a>
        <a class="chip" href="/changes/">All tracked changes</a>
      </div>
    </div>

`;
}

function changesMarkdown(modelId: string): string {
  return `## What changed upstream

The change tracker follows \`${modelId}\`.

- Revision history and changes: ${SITE}${feedPagePath(modelId)}
- Badge JSON: ${SITE}/changes-feeds/badge/${modelId}.json
- OSV advisories: ${SITE}/changes-feeds/advisories/index.json

`;
}

/** `/changes-feeds/models/<org>/<name>.html`, the path scripts/modelAdvisories.ts::modelPagePath writes. */
export const feedPagePath = (modelId: string): string => `/changes-feeds/models/${modelId}.html`;

/** Hugging Face ids the change tracker follows: the distinct ids in its snapshot rows. */
export function trackedModelIds(dataDir = path.resolve(__dirname, '..', 'data', 'model-changes')): Set<string> {
  const p = path.join(dataDir, 'snapshots.jsonl');
  if (!fs.existsSync(p)) return new Set();
  return new Set(fs.readFileSync(p, 'utf8').split('\n').filter(Boolean).map((l) => (JSON.parse(l) as { id: string }).id));
}

export function pageHtml(f: ModelFacts, all: ModelFacts[], calib: CalibrationQuote, tracked: ReadonlySet<string> = new Set()): string {
  const { snap } = f;
  const canonical = `${SITE}/m/${f.key}.html`;
  const title = pageTitle(snap.name, f.sizing);
  const answer = fineTuneAnswer(f);
  const twiceNote = f.storedTwice ? ', counting the tied embedding the file stores twice' : '';
  const description = answer
    ? `${answer} Batch sizes per card for T4, L4, A100, H100 and H200; ${fmtParams(f.derivedParams)} parameters derived from config.json, ` +
      `${fmtDelta(f.ratio)} against the published checkpoint${twiceNote}.`
    : `${snap.name} reconstructed from its config.json alone: ${fmtParams(f.derivedParams)} parameters ` +
      `against ${fmtParams(snap.publishedParams)} in the published checkpoint (${fmtDelta(f.ratio)}${twiceNote}), ` +
      `every tensor shape propagated, memory footprint, GPU fit and what one training run would cost.`;
  const cost = f.plan.cost;
  const related = all.filter((o) => o.key !== f.key && o.snap.modelType === snap.modelType).slice(0, 4);

  const ld = {
    '@context': 'https://schema.org',
    '@type': 'TechArticle',
    headline: title.replace(/ \| Neurarch$/, ''),
    description,
    url: canonical,
    isPartOf: { '@type': 'WebSite', name: 'Neurarch', url: SITE },
    about: { '@type': 'SoftwareSourceCode', name: snap.name, codeRepository: `https://huggingface.co/${snap.modelId}` },
  };

  return head(title, description, canonical,
    `  <script type="application/ld+json">${JSON.stringify(ld)}</script>\n${EXTRA_CSS}`) + `
  <main>
    <p class="crumb"><a href="/m/">Models</a> / ${esc(snap.modelType)}</p>
    <h1>${answer ? `${esc(snap.name)}: GPU memory to fine-tune` : esc(snap.name)}</h1>
${answer ? `    <p class="lead">${esc(answer)} <a href="#memory">What fits on which card</a>.</p>
` : ''}    <p class="lead">
      Reconstructed from <a href="https://huggingface.co/${esc(snap.modelId)}/blob/main/config.json" rel="nofollow">its own <code>config.json</code></a>
      with no weights read. ${fmtDownloads(snap.downloads)} downloads on Hugging Face.
    </p>

    <h2 style="margin-top:8px">Our count against the checkpoint</h2>
    <p class="sub">The left number comes from the graph. The right one is the number of scalars in the published weight files. Nothing on this page was tuned to make them agree.</p>
    <div class="cmp">
      <div class="box"><div class="k">Derived from structure</div><div class="v">${esc(fmtParams(f.derivedParams))}</div><div class="n">${f.derivedParams.toLocaleString('en-US')} parameters</div></div>
      <div class="box"><div class="k">In the published checkpoint</div><div class="v">${esc(fmtParams(snap.publishedParams))}</div><div class="n">${snap.publishedParams.toLocaleString('en-US')} scalars &middot; <a href="${esc(snap.publishedSource)}" rel="nofollow">safetensors.total</a>, read ${esc(snap.fetchedAt)}</div></div>
      ${deltaBox(f)}
    </div>
${f.storedTwice ? `    <p class="caveat"><span class="tag">stored twice</span> ${esc(storedTwiceSentence(f.storedTwice))} <a href="${esc(snap.storedTensors!.source)}" rel="nofollow">Header read ${esc(snap.storedTensors!.fetchedAt)}</a>.</p>\n` : ''}${f.caveat ? `    <p class="caveat"><span class="tag">${esc(f.comparability)}</span> ${esc(f.caveat)}</p>\n` : ''}${f.notModelled.length ? `    <div class="caveat"><span class="tag">not modelled</span> The config declares these and the graph does not carry them:<ul>${f.notModelled.map((n) => `<li>${esc(n)}</li>`).join('')}</ul></div>\n` : ''}
    <h2>What it costs to run</h2>
    <p class="sub">${esc(costAssumptions(f.plan))}</p>
    <div class="stats">
      <div class="stat"><div class="k">Layers</div><div class="v">${f.plan.model.layers}</div></div>
      <div class="stat"><div class="k">Will it forward-pass</div><div class="v ${f.plan.run.legal ? 'ok' : 'warn'}">${f.plan.run.legal ? 'Yes' : 'Withheld'}</div></div>
      <div class="stat"><div class="k">Priced on</div><div class="v" style="font-size:16px">${esc(cost.fitsGpu ?? 'n/a')}</div></div>
      <div class="stat"><div class="k">Est. one run</div><div class="v">${cost.estCostUsd === null ? 'n/a' : '$' + cost.estCostUsd.toFixed(2)}</div></div>
    </div>
${sizingHtml(f, calib)}
    <h2>Structure</h2>
    <p class="sub">${f.layers.length} nodes. Output shapes are propagated from the input shape, batch dimension excluded${f.structureSeqLen != null ? `, at <b>${f.structureSeqLen} tokens</b>: the config's maximum context${f.sizing.trainSeqLen != null && f.sizing.trainSeqLen !== f.structureSeqLen ? `, not the ${f.sizing.trainSeqLen} the memory above is sized at` : ''}` : ''}.</p>
    <div class="table-wrap">
      <table class="m">
        <thead><tr><th></th><th>Layer</th><th>Type</th><th>Output shape</th></tr></thead>
        <tbody>
${f.layers.map((l) => `          <tr><td class="na">${l.index}</td><td>${esc(l.name)}</td><td>${esc(l.typeLabel)}</td><td class="na">${esc(l.outShape)}</td></tr>`).join('\n')}
        </tbody>
      </table>
    </div>

    <h2>What the verifier says</h2>
    <div class="card">
${f.findings.length === 0
    ? `      <p style="margin:0">No finding on the reconstructed graph. <a href="/rules.html">See the checks</a>.</p>`
    : f.findings.map((x) => `      <div class="finding"><span class="sev ${esc(x.severity)}">${esc(x.severity)}</span><span>${esc(x.message)}<br /><span class="rule">${esc(x.rule)}</span></span></div>`).join('\n')}
    </div>

${tracked.has(snap.modelId) ? changesHtml(snap.modelId) : ''}    <h2>Do this to your own model</h2>
    <div class="card">
      <p style="margin:0 0 10px">Same numbers, on a model in your repo, in one command. No account.</p>
      <pre><code>pip install neurarch-trace
neurarch-trace ${esc(snap.modelId)} --plan --share</code></pre>
      <div class="chips">
        <a class="chip" href="/m/${esc(f.key)}.md">Markdown twin</a>
        <a class="chip" href="/m/index.json">Index JSON</a>
        <a class="chip" href="/developer.html">POST /api/v1/plan</a>
      </div>
    </div>
${related.length === 0 ? '' : `
    <h2>Other ${esc(snap.modelType)} checkpoints</h2>
    <div class="grid">
${related.map((r) => `      <a class="card" href="/m/${esc(r.key)}.html"><div class="c-title">${esc(r.snap.name)}</div><div class="c-sub">${esc(fmtParams(r.derivedParams))} derived · ${esc(fmtDelta(r.ratio))} against the checkpoint</div></a>`).join('\n')}
    </div>`}
  </main>
` + FOOT;
}

function sizingMarkdown(f: ModelFacts, calib: CalibrationQuote): string {
  const s = f.sizing;
  const lines = [
    '## Memory: what fits on which card',
    '',
    `Training at ${s.trainSeqLen != null ? `${s.trainSeqLen} tokens` : 'the input shape'} per sample${s.serve ? `, serving at ${s.serve.tokens} tokens per sequence` : ''}.`,
    '',
    '| | |',
    '|---|---|',
    `| Full fine-tune, batch 1 | ${s.fullBatch1Gb == null ? 'not sized' : fmtGb(s.fullBatch1Gb)} |`,
    `| LoRA r=${LORA_RANK}, batch 1 | ${s.loraBatch1Gb == null ? 'not sized' : fmtGb(s.loraBatch1Gb)} |`,
    ...(s.serve ? [
      `| Serve: bf16 weights | ${fmtGb(s.serve.weightsGb)} |`,
      `| Serve: KV cache, ${s.serve.tokens} tokens | ${fmtGb(s.serve.kvPerSequenceGb)} |`,
      ...(s.serve.statePerSequenceGb > 0 ? [`| Serve: recurrent state | ${fmtGb(s.serve.statePerSequenceGb)} |`] : []),
    ] : []),
    '',
    `| Card | Full fine-tune | LoRA r=${LORA_RANK} |${s.serve ? ` Serve bf16, ${s.serve.tokens} tokens |` : ''}`,
    `|---|---|---|${s.serve ? '---|' : ''}`,
    ...s.cards.map((c) => `| ${c.label} (${c.gb} GB) | ${cardCell(c.full)} | ${cardCell(c.lora)} |${s.serve ? ` ${cardCell(c.serve)} |` : ''}`),
    ...(s.floors.full || s.floors.lora || (s.serve && s.floors.serve)
      ? [`| Sharded, by memory alone | ${floorCell(s.floors.full)} | ${floorCell(s.floors.lora)} |${s.serve ? ` ${floorCell(s.floors.serve)} |` : ''}`]
      : []),
    '',
    sizingAssumptions(f),
    '',
    `> ${calibrationSentence(calib)} Every measured run: ${SITE}/memory-calibration.html`,
    '',
  ];
  return lines.join('\n');
}

export function pageMarkdown(f: ModelFacts, calib: CalibrationQuote, tracked: ReadonlySet<string> = new Set()): string {
  const { snap } = f;
  const answer = fineTuneAnswer(f);
  return `# ${answer ? `${snap.name}: GPU memory to fine-tune` : snap.name}
${answer ? `\n${answer}\n` : ''}
Hugging Face: \`${snap.modelId}\`
Reconstructed from \`config.json\` alone. No weights were read.

| | |
|---|---|
| Derived from structure | ${f.derivedParams.toLocaleString('en-US')} |
| In the published checkpoint | ${snap.publishedParams.toLocaleString('en-US')} (safetensors.total, ${snap.fetchedAt}) |
${f.storedTwice ? `| Stored twice | +${f.storedTwice.extra.toLocaleString('en-US')} (${f.storedTwice.head}, ${f.storedTwice.embedding}) |\n` : ''}| Delta | ${fmtDelta(f.ratio)} |
| Comparability | ${f.comparability} |
| Layers | ${f.plan.model.layers} |
| Priced on | ${snap.publishedParams > 0 ? (f.plan.cost.fitsGpu ?? 'n/a') : 'n/a'} |
| Est. one run | ${f.plan.cost.estCostUsd === null ? 'n/a' : '$' + f.plan.cost.estCostUsd.toFixed(2)} |
${f.caveat ? `\n> ${f.caveat}\n` : ''}${f.notModelled.length ? `\nNot modelled (declared in config.json, absent from the graph):\n\n${f.notModelled.map((n) => `- ${n}`).join('\n')}\n` : ''}
${sizingMarkdown(f, calib)}
## Structure

Output shapes${f.structureSeqLen != null ? ` at ${f.structureSeqLen} tokens, the config's maximum context${f.sizing.trainSeqLen != null && f.sizing.trainSeqLen !== f.structureSeqLen ? ` (memory above is sized at ${f.sizing.trainSeqLen})` : ''}` : ''}, batch dimension excluded.

| # | Layer | Type | Output shape |
|---|---|---|---|
${f.layers.map((l) => `| ${l.index} | ${l.name} | ${l.typeLabel} | ${l.outShape} |`).join('\n')}

${tracked.has(snap.modelId) ? changesMarkdown(snap.modelId) : ''}## Do this to your own model

\`\`\`
pip install neurarch-trace
neurarch-trace ${snap.modelId} --plan --share
\`\`\`

- Page: ${SITE}/m/${f.key}.html
- All models: ${SITE}/m/index.json
- The checks: ${SITE}/r/index.json
`;
}

// ── The index, which is the artifact worth sharing ───────────────────────────

const r3 = (x: number | null) => (x == null ? null : Math.round(x * 1000) / 1000);
const upperJson = (a: CardAnswer) => (a.kind === 'batch' ? (a.upperBatch ?? 0) : answerJson(a));
const answerJson = (a: CardAnswer) =>
  a.kind === 'batch' ? a.batch : a.kind === 'split' ? { cards: 2, batch: 1, layersPerCard: [a.first, a.second] } : a.kind === 'none' ? 0 : null;

/** The sizing in the index. Per card: a batch, 0 for "does not fit at batch 1", a split object, or null when not sized. */
function memoryJson(f: ModelFacts) {
  const s = f.sizing;
  return {
    trainSeqLen: s.trainSeqLen,
    structureSeqLen: f.structureSeqLen,
    fullBatch1Gb: r3(s.fullBatch1Gb),
    loraR16Batch1Gb: r3(s.loraBatch1Gb),
    serve: s.serve ? { tokens: s.serve.tokens, weightsGb: r3(s.serve.weightsGb), kvPerSequenceGb: r3(s.serve.kvPerSequenceGb), statePerSequenceGb: r3(s.serve.statePerSequenceGb) } : null,
    shardedFloor: s.floors,
    maxBatch: Object.fromEntries(s.cards.map((c) => [String(c.gb), { full: answerJson(c.full), loraR16: answerJson(c.lora), serve: answerJson(c.serve) }])),
    maxBatchUpper: Object.fromEntries(s.cards.map((c) => [String(c.gb), { full: upperJson(c.full), loraR16: upperJson(c.lora) }])),
  };
}

export function indexJson(facts: ModelFacts[], held: string[]): string {
  const a = agreement(facts);
  return JSON.stringify({
    generatedBy: 'scripts/model-pages.ts',
    what: 'Parameter counts derived from config.json alone, against the published checkpoint.',
    memoryKey: 'memory.maxBatch is keyed by card GB (16 T4, 24 L4, 40 A100, 80 A100/H100, 141 H200): a batch, 0 = does not fit at batch 1, an object = two-card split at batch 1, null = not sized. GB figures are before 1.15x headroom; training at memory.trainSeqLen tokens, serving bf16 at memory.serve.tokens. memory.maxBatchUpper is the same for the conservative peak (the estimate x the upper multiplier on /memory-calibration.json): 0 there and a batch in maxBatch means borderline, the card holds batch 1 on the estimate only.',
    tolerance: AGREE_TOLERANCE,
    agreement: a,
    headline: headlineSentence(a),
    heldBack: held,
    models: facts.map((f) => ({
      key: f.key,
      modelId: f.snap.modelId,
      name: f.snap.name,
      modelType: f.snap.modelType,
      downloads: f.snap.downloads,
      derivedParams: f.derivedParams,
      publishedParams: f.snap.publishedParams,
      publishedSource: f.snap.publishedSource,
      storedTwice: f.storedTwice ? f.storedTwice.extra : 0,
      ratio: Number(f.ratio.toFixed(6)),
      comparability: f.comparability,
      agrees: f.agrees,
      layers: f.plan.model.layers,
      estCostUsd: f.plan.cost.estCostUsd,
      pricedOn: f.plan.cost.fitsGpu,
      memory: memoryJson(f),
      page: `${SITE}/m/${f.key}.html`,
      markdown: `${SITE}/m/${f.key}.md`,
      huggingFace: `https://huggingface.co/${f.snap.modelId}`,
    })),
  }, null, 2) + '\n';
}

export function indexHtml(facts: ModelFacts[], held: string[]): string {
  const a = agreement(facts);
  const canonical = `${SITE}/m/`;
  const title = `Parameter counts derived from structure, against ${facts.length} real checkpoints | Neurarch`;
  const description = headlineSentence(a) + ' Every model, every miss, and the ones held back.';
  const rows = [...facts].sort((x, y) => y.snap.downloads - x.snap.downloads);

  return head(title, description, canonical, EXTRA_CSS) + `
  <main>
    <p class="crumb"><a href="/a/">Architectures</a> / Real checkpoints</p>
    <h1>We derive a model's size from its structure. Here is every time we checked.</h1>
    <p class="lead">
      ${esc(headlineSentence(a))}
      Each row reconstructs a checkpoint from its <code>config.json</code> with no weights read, then puts our
      parameter count next to the number of scalars actually in the published weight files.
    </p>

    <div class="stats">
      <div class="stat"><div class="k">Checkpoints</div><div class="v">${facts.length}</div></div>
      <div class="stat"><div class="k">Comparable</div><div class="v">${a.comparable}</div></div>
      <div class="stat"><div class="k">Within ${(AGREE_TOLERANCE * 100).toFixed(0)}%</div><div class="v ok">${a.agreeing}</div></div>
      <div class="stat"><div class="k">Median miss</div><div class="v">${(a.medianAbsDelta * 100).toFixed(1)}%</div></div>
    </div>
    <p class="sub">
      Excluded from that rate, by a rule read off the config before any delta was computed:
      ${a.excluded['custom-code']} custom modeling code, ${a.excluded.quantized} quantized,
      ${a.excluded['multi-tower']} multi-tower, ${a.excluded['shared-weights']} weight-sharing.
      They are still in the table, with the reason on each page.
    </p>

    <div class="table-wrap">
      <table class="m">
        <thead><tr><th>Model</th><th class="num">Downloads</th><th class="num">Derived</th><th class="num">Published</th><th class="num">Delta</th><th>Note</th></tr></thead>
        <tbody>
${rows.map((f) => `          <tr><td><a href="/m/${esc(f.key)}.html">${esc(f.snap.name)}</a></td><td class="num na">${esc(fmtDownloads(f.snap.downloads))}</td><td class="num">${esc(fmtParams(f.derivedParams))}</td><td class="num">${esc(fmtParams(f.snap.publishedParams))}</td><td class="num ${f.comparability !== 'comparable' ? 'na' : f.agrees ? 'ok' : 'off'}">${esc(fmtDelta(f.ratio))}</td><td class="na">${f.comparability === 'comparable' ? (f.storedTwice ? 'stored twice' : '') : esc(f.comparability)}</td></tr>`).join('\n')}
        </tbody>
      </table>
    </div>

    <h2>Why publish the misses</h2>
    <div class="card">
      <p style="margin:0 0 8px">Because they are the only reason to believe the hits. A derived number with nothing to check it against is a number you have to take our word for, and this table exists so nobody has to.</p>
      <p style="margin:0">It has already paid for itself once: diffing these rows is what found that <code>distilbert-base-uncased</code> came back as BERT-base, 62% too large, because four of its config keys were missing from our alias table. That was live, silent, and nothing in the product would have told you.</p>
    </div>

    <h2>Held back${held.length ? ` (${held.length})` : ''}</h2>
    <p class="sub">Candidates from the same download-ordered pool that never became a page. Listed because a set of ${facts.length} assembled from a larger pool is a selection.</p>
    <div class="card">
${held.length === 0 ? '      <p style="margin:0">None.</p>' : `      <ul style="margin:0; padding-left:18px">
${held.map((h) => `        <li>${esc(h)}</li>`).join('\n')}
      </ul>`}
    </div>

    <h2>Do this to your own model</h2>
    <div class="card">
      <pre><code>pip install neurarch-trace
neurarch-trace path/to/model.py:MyModel --input 1,3,224,224 --plan --share</code></pre>
      <div class="chips">
        <a class="chip" href="/m/index.json">This table as JSON</a>
        <a class="chip" href="/a/">Our own architectures</a>
        <a class="chip" href="/developer.html">POST /api/v1/plan</a>
      </div>
    </div>
  </main>
` + FOOT;
}

// ── Build ────────────────────────────────────────────────────────────────────

/** `_stored-heads.json`'s rows by key: the header evidence, or why it could not be read. */
export function readStoredHeads(modelsDir: string): Record<string, { tensors: TensorInfo[]; source: string; fetchedAt: string } | { error: string }> {
  const p = path.join(modelsDir, '_stored-heads.json');
  return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, 'utf8')).rows ?? {} : {};
}

export function buildModelPages(publicDir: string): BuildResult {
  const dir = path.join(publicDir, 'models');
  // Every `_held*.json` in the directory, not just the one the network fetcher
  // writes: that file is rewritten wholesale on each fetch, so a second source
  // of candidates has to keep its rejects somewhere the fetcher will not erase.
  const held: string[] = fs.readdirSync(dir)
    .filter((f) => f.startsWith('_held') && f.endsWith('.json'))
    .sort()
    .flatMap((f) => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')).held ?? []);

  const keys = fs.readdirSync(dir)
    .filter((k) => !k.startsWith('_') && fs.existsSync(path.join(dir, k, 'hf.json')))
    .sort();

  const stored = readStoredHeads(dir);
  const facts: ModelFacts[] = [];
  const skipped: string[] = [];
  for (const key of keys) {
    const snap = JSON.parse(fs.readFileSync(path.join(dir, key, 'hf.json'), 'utf8')) as Snapshot;
    const row = stored[key];
    if (!row) throw new Error(`${key}: no row in models/_stored-heads.json; run npm run fetch:stored-heads -- ${key}`);
    snap.storedTensors = 'error' in row ? null : { tensors: row.tensors, source: row.source, fetchedAt: row.fetchedAt };
    const r = factsFor(key, snap);
    if ('skipped' in r) skipped.push(r.skipped);
    else facts.push(r);
  }

  const allHeld = [...held, ...skipped];
  const calib = calibrationQuote(publicDir);
  const tracked = trackedModelIds();
  const files: Record<string, string> = {};
  for (const f of facts) {
    files[path.join('m', `${f.key}.html`)] = pageHtml(f, facts, calib, tracked);
    files[path.join('m', `${f.key}.md`)] = pageMarkdown(f, calib, tracked);
  }
  files[path.join('m', 'index.html')] = indexHtml(facts, allHeld);
  files[path.join('m', 'index.json')] = indexJson(facts, allHeld);

  return { facts, files, held: allHeld, skipped };
}

export const SITEMAP_START = '  <!-- models:start (generated by scripts/model-pages.ts) -->';
export const SITEMAP_END = '  <!-- models:end -->';

export function sitemapWith(existing: string, facts: ModelFacts[]): string {
  const block = [
    SITEMAP_START,
    `  <url><loc>${SITE}/m/</loc><changefreq>monthly</changefreq><priority>0.8</priority></url>`,
    ...facts.map((f) => `  <url><loc>${SITE}/m/${f.key}.html</loc><changefreq>monthly</changefreq><priority>0.6</priority></url>`),
    SITEMAP_END,
  ].join('\n');
  const start = existing.indexOf(SITEMAP_START);
  const end = existing.indexOf(SITEMAP_END);
  if (start === -1 || end === -1) {
    return existing.replace('</urlset>', `${block}\n</urlset>`);
  }
  return existing.slice(0, start) + block + existing.slice(end + SITEMAP_END.length);
}
