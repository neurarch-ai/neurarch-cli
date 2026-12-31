/**
 * rightsize: "requested vs needed" over a team's past GPU jobs.
 *
 * The engine behind `npx neurarch rightsize <jobs.csv>`. The buyer is whoever
 * owns the GPU bill, and the question is the one they already ask out loud:
 * "everyone over-requests by two to three times, by how much, in dollars?". For
 * each job it puts what was REQUESTED (card x count) next to what the job
 * NEEDED (the calibrated training peak from `buildPlan`), names the smallest
 * request that holds that peak, and prices the difference over the hours the
 * reservation was held.
 *
 * Three things it refuses to do, each pinned by `rightsize.test.ts`:
 *
 *  - It never claims a saving on a row it cannot stand behind. An `under` row
 *    (the predicted peak does not fit what was requested, so the job either
 *    OOMed or relied on something the graph does not declare) and an `unknown`
 *    row (no graph) contribute zero to the total, and the headline says how
 *    many rows that is.
 *  - It never prints a number without the memory model it came from: the
 *    method paragraph and the price source are part of the report, not a
 *    footnote a caller can drop.
 *  - It never contacts the network from a test: the model loader is injected.
 *
 * Pure apart from `defaultLoader`, which is the only place a file is read or
 * the Hub is asked for a config.
 */
import { readAttention, UPPER_K, UPPER_COVERAGE, OPTIMIZER_K, calibrationSentence, DEFAULT_SEQ_LEN, type AttentionImpl, type ModelPlan } from '../src/utils/modelPlan';
import { judgeJob, untrustworthy, peakFor } from '../src/utils/rightsizeJob';
import { DEFAULT_CARDS, PRICE_SOURCE, HEADROOM, classify, labelOf, type Card, type Config, type Verdict } from '../src/utils/rightsizeCore';
export { DEFAULT_CARDS, PRICE_SOURCE, HEADROOM, classify, labelOf, type Card, type Config, type Verdict };
import { fetchHFModelConfig, convertHFConfigToModel } from '../src/utils/hfModelLoader';
import type { ModelArchitecture } from '../src/types';

/** Every spelling a scheduler or a person writes for a card, to its id. */
const CARD_ALIASES: Array<[RegExp, string]> = [
  [/^(nvidia)?t4(16(gb)?)?$/, 'T4'],
  [/^(nvidia)?l4(24(gb)?)?$/, 'L4'],
  [/^(nvidia)?a10g?(24(gb)?)?$/, 'A10G'],
  [/^(nvidia)?l40s?(48(gb)?)?$/, 'L40S'],
  [/^(nvidia)?a100(sxm|pcie)?40(gb)?$/, 'A100-40'],
  [/^(nvidia)?a100(sxm|pcie)?80(gb)?$/, 'A100-80'],
  [/^(nvidia)?h100(sxm|pcie|nvl)?(80(gb)?)?$/, 'H100'],
  [/^(nvidia)?h200(sxm|nvl)?(141(gb)?)?$/, 'H200'],
];

/**
 * "8xH100", "2 x A100-80", "a100_40gb" -> { card, count }. A bare "A100" is
 * refused rather than guessed: the two A100s differ by 2x in memory, which is
 * the entire subject of this report.
 */
export function parseGpu(raw: string, gpusColumn?: string): { card: string; count: number } | { error: string } {
  const s = String(raw ?? '').trim();
  if (!s) return { error: 'no gpu given' };
  let count = 1;
  let name = s;
  const m = /^(\d+)\s*[x×*]\s*(.+)$/i.exec(s) ?? /^(.+?)\s*[x×*]\s*(\d+)$/i.exec(s);
  if (m) {
    if (/^\d+$/.test(m[1])) { count = Number(m[1]); name = m[2]; } else { name = m[1]; count = Number(m[2]); }
  }
  if (gpusColumn != null && String(gpusColumn).trim() !== '') {
    const n = Number(gpusColumn);
    if (!Number.isInteger(n) || n < 1) return { error: `gpus "${gpusColumn}" is not a positive integer` };
    if (m && n !== count) return { error: `gpu "${s}" says ${count} cards and gpus says ${n}` };
    count = n;
  }
  if (!Number.isInteger(count) || count < 1) return { error: `card count in "${s}" is not a positive integer` };
  const norm = name.toLowerCase().replace(/[^a-z0-9]/g, '');
  if (/^(nvidia)?a100(sxm|pcie)?$/.test(norm)) return { error: `"${name}" is ambiguous: say A100-40 or A100-80` };
  const hit = CARD_ALIASES.find(([re]) => re.test(norm));
  if (!hit) return { error: `unknown card "${name}" (known: ${DEFAULT_CARDS.map(c => c.id).join(', ')})` };
  return { card: hit[1], count };
}

/**
 * A `--prices` file: `{ "H100": 2.49, "A100-80": 1.79 }` (USD per GPU-hour).
 * Keys go through the same aliasing as the CSV. Cards it does not name keep
 * their default price, and the report says which ones were overridden.
 */
export function applyPrices(json: unknown, base: Card[] = DEFAULT_CARDS): { cards: Card[]; overridden: string[] } | { error: string } {
  if (!json || typeof json !== 'object' || Array.isArray(json)) return { error: 'prices must be a JSON object of card -> USD per GPU-hour' };
  const cards = base.map(c => ({ ...c }));
  const overridden: string[] = [];
  for (const [k, v] of Object.entries(json as Record<string, unknown>)) {
    const p = parseGpu(k);
    if ('error' in p) return { error: `prices: ${p.error}` };
    const n = typeof v === 'number' ? v : Number(v);
    if (!Number.isFinite(n) || n < 0) return { error: `prices: ${k} is not a non-negative number` };
    cards.find(c => c.id === p.card)!.hourly = n;
    overridden.push(p.card);
  }
  return { cards, overridden };
}

// ── CSV ──────────────────────────────────────────────────────────────────────

/** RFC 4180 enough: quoted fields, doubled quotes, CRLF. */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) {
      if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (ch === '"') q = false;
      else field += ch;
    } else if (ch === '"') q = true;
    else if (ch === ',') { row.push(field); field = ''; }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      if (row.some(f => f.trim() !== '')) rows.push(row);
      row = [];
    } else field += ch;
  }
  row.push(field);
  if (row.some(f => f.trim() !== '')) rows.push(row);
  return rows;
}

export interface JobRow {
  jobId: string;
  model: string;
  card: string;
  count: number;
  batch: number;
  hours: number;
  seqLen: number | null;
  loraRank: number | null;
  attention: Attention;
}

/**
 * How attention ran. `sdpa` (the default) and `flash` keep no score matrix for
 * backward; `eager` keeps batch x heads x L x L per layer. PyTorch's
 * scaled_dot_product_attention is the Hugging Face default, so eager is the
 * case a CSV has to name. The type and the reader are `modelPlan.ts`'s, so this
 * report and every other plan size the same model the same way.
 */
export type Attention = AttentionImpl;

export const DEFAULT_BATCH = 32;
/** Sequence length a token model is sized at when the CSV does not say. One
 *  constant and one function (`withSeqLen`) in `modelPlan.ts`, shared with the
 *  plain CLI and `/api/v1/plan`, so the two reports cannot size one model two ways. */
export { DEFAULT_SEQ_LEN };

export function parseJobs(text: string): { jobs: Array<JobRow | { jobId: string; model: string; error: string }> } | { error: string } {
  const rows = parseCsv(text.replace(/^\uFEFF/, ''));
  if (rows.length === 0) return { error: 'the CSV is empty' };
  const header = rows[0].map(h => h.trim().toLowerCase());
  const col = (name: string) => header.indexOf(name);
  for (const need of ['job_id', 'model', 'gpu', 'hours']) {
    if (col(need) < 0) return { error: `the CSV has no "${need}" column (header: ${header.join(', ')})` };
  }
  const jobs: Array<JobRow | { jobId: string; model: string; error: string }> = [];
  for (const r of rows.slice(1)) {
    const get = (name: string) => (col(name) >= 0 ? (r[col(name)] ?? '').trim() : '');
    const jobId = get('job_id') || `row ${jobs.length + 1}`;
    const model = get('model');
    const fail = (error: string) => jobs.push({ jobId, model, error });
    if (!model) { fail('no model given'); continue; }
    const g = parseGpu(get('gpu'), col('gpus') >= 0 ? get('gpus') : undefined);
    if ('error' in g) { fail(g.error); continue; }
    const hours = Number(get('hours'));
    if (!Number.isFinite(hours) || hours < 0) { fail(`hours "${get('hours')}" is not a non-negative number`); continue; }
    const batchRaw = get('batch');
    const batch = batchRaw === '' ? DEFAULT_BATCH : Number(batchRaw);
    if (!Number.isInteger(batch) || batch < 1) { fail(`batch "${batchRaw}" is not a positive integer`); continue; }
    const seqRaw = get('seq_len');
    const seqLen = seqRaw === '' ? null : Number(seqRaw);
    if (seqLen != null && (!Number.isInteger(seqLen) || seqLen < 1)) { fail(`seq_len "${seqRaw}" is not a positive integer`); continue; }
    const loraRaw = get('lora_rank');
    const loraRank = loraRaw === '' ? null : Number(loraRaw);
    if (loraRank != null && (!Number.isInteger(loraRank) || loraRank < 1)) { fail(`lora_rank "${loraRaw}" is not a positive integer`); continue; }
    const attRaw = get('attention');
    const attention = readAttention(attRaw);
    if (attention == null) { fail(`attention "${attRaw}" is not one of sdpa, flash, eager`); continue; }
    jobs.push({ jobId, model, card: g.card, count: g.count, batch, hours, seqLen, loraRank, attention });
  }
  return { jobs };
}

// ── Sizing ───────────────────────────────────────────────────────────────────




export interface JobResult {
  jobId: string;
  model: string;
  requested: (Config & { label: string }) | null;
  batch: number | null;
  hours: number | null;
  seqLen: number | null;
  loraRank: number | null;
  attention: Attention | null;
  verdict: Verdict;
  /** Why the row is unknown, or what to know about it. */
  reason: string | null;
  /** Predicted training peak, GB, before headroom. */
  peakGb: number | null;
  /** peakGb x 1.15: what a request must hold. */
  needGb: number | null;
  /** Smallest single card (by memory) whose capacity holds needGb, or null. */
  smallestCard: string | null;
  /** The conservative peak (`peakGbUpper`) x 1.15. */
  upperNeedGb: number | null;
  /**
   * `borderline` when the capacity the verdict rests on (the right-sized
   * request for an `over` row, the request itself otherwise) holds needGb and
   * not upperNeedGb: measure once. Null for `under` and `unknown` rows.
   */
  fit: 'fits' | 'borderline' | null;
  /** The cheapest request that holds needGb with no more cards than were asked for. */
  rightSized: (Config & { label: string }) | null;
  spentUsd: number;
  savedUsd: number;
  /** Straight from the plan, for the JSON caller. */
  plan: Pick<ModelPlan['cost'], 'peakGb' | 'activationGb' | 'smallestFitGpu' | 'maxBatch' | 'twoCardSplit'> | null;
  params: number | null;
}




export { untrustworthy, peakFor };

export type LoadModel = (ref: string) => Promise<{ model: ModelArchitecture } | { error: string }>;

/** Accept a bare graph, or one wrapped as `{ model }` / `{ graph }`. */
export function graphFromJson(json: unknown): ModelArchitecture | null {
  if (!json || typeof json !== 'object') return null;
  const o = json as Record<string, unknown>;
  for (const g of [o, o.model, o.graph, o.architecture]) {
    if (g && typeof g === 'object' && Array.isArray((g as { components?: unknown }).components)) return g as unknown as ModelArchitecture;
  }
  return null;
}

/** A graph from an HF config, the same path `priceHFModel` takes. */
export function graphFromHFConfig(modelId: string, config: Record<string, unknown>): ModelArchitecture {
  return {
    id: modelId, name: modelId.split('/').pop() ?? modelId,
    ...convertHFConfigToModel(modelId, { ...config, _configSource: 'config' } as never),
    createdAt: '', updatedAt: '',
  } as ModelArchitecture;
}

/** A path ending in .json is a graph on disk; anything else is an HF id. */
export const isGraphPath = (ref: string) => /\.json$/i.test(ref);

/** The only function here that touches the disk or the network. */
export const defaultLoader: LoadModel = async (ref) => {
  if (isGraphPath(ref)) {
    try {
      const { readFile } = await import('node:fs/promises');
      const g = graphFromJson(JSON.parse(await readFile(ref, 'utf8')));
      return g ? { model: g } : { error: `${ref} has no components array` };
    } catch (e) {
      return { error: `could not read ${ref}: ${e instanceof Error ? e.message : String(e)}` };
    }
  }
  const config = await fetchHFModelConfig(ref);
  if (!config) return { error: `Hugging Face has no readable config.json for "${ref}" (check the id, or set HF_TOKEN for a gated repo)` };
  try {
    return { model: graphFromHFConfig(ref, config as unknown as Record<string, unknown>) };
  } catch (e) {
    return { error: `could not build a graph from ${ref}'s config: ${e instanceof Error ? e.message : String(e)}` };
  }
};

export interface RightsizeReport {
  jobs: JobResult[];
  totals: {
    jobs: number;
    gpuHours: number;
    spentUsd: number;
    savedUsd: number;
    /** savedUsd / spentUsd, 0 when nothing was spent. */
    share: number;
    byVerdict: Record<Verdict, number>;
  };
  prices: { cards: Card[]; overridden: string[]; source: string };
}

export async function rightsize(
  csv: string,
  opts: { loadModel?: LoadModel; cards?: Card[]; overridden?: string[] } = {},
): Promise<RightsizeReport | { error: string }> {
  const parsed = parseJobs(csv);
  if ('error' in parsed) return parsed;
  const cards = opts.cards ?? DEFAULT_CARDS;
  const load = opts.loadModel ?? defaultLoader;
  const cache = new Map<string, Promise<{ model: ModelArchitecture } | { error: string }>>();
  const results: JobResult[] = [];
  for (const j of parsed.jobs) {
    const empty = { batch: null, hours: null, seqLen: null, loraRank: null, attention: null, peakGb: null, needGb: null, smallestCard: null, upperNeedGb: null, fit: null, rightSized: null, spentUsd: 0, savedUsd: 0, plan: null, params: null };
    if ('error' in j) {
      results.push({ jobId: j.jobId, model: j.model, requested: null, ...empty, verdict: 'unknown', reason: j.error });
      continue;
    }
    const card = cards.find(c => c.id === j.card)!;
    const req: Config = { card: card.id, count: j.count, gb: card.gb * j.count, hourly: card.hourly * j.count };
    const requested = { ...req, label: labelOf(req) };
    const spentUsd = req.hourly * j.hours;
    const base = { ...empty, jobId: j.jobId, model: j.model, requested, batch: j.batch, hours: j.hours, loraRank: j.loraRank, attention: j.attention, spentUsd };
    if (!cache.has(j.model)) cache.set(j.model, load(j.model));
    const loaded = await cache.get(j.model)!;
    if ('error' in loaded) { results.push({ ...base, verdict: 'unknown', reason: loaded.error }); continue; }
    const r = judgeJob(loaded.model, j, req, cards);
    if (r.verdict === 'unknown') { results.push({ ...base, seqLen: r.seqLen, verdict: 'unknown', reason: r.reason }); continue; }
    const p = r.plan.cost;
    results.push({
      ...base,
      seqLen: r.seqLen,
      verdict: r.verdict,
      reason: r.reason,
      peakGb: r.peakGb,
      needGb: r.needGb,
      smallestCard: r.smallestCard,
      upperNeedGb: r.upperNeedGb,
      fit: r.fit,
      rightSized: r.rightSized,
      savedUsd: r.savedUsd,
      plan: { peakGb: p.peakGb, activationGb: p.activationGb, smallestFitGpu: p.smallestFitGpu, maxBatch: p.maxBatch, twoCardSplit: p.twoCardSplit },
      params: r.plan.model.params,
    });
  }
  const byVerdict: Record<Verdict, number> = { 'right-sized': 0, over: 0, under: 0, unknown: 0 };
  for (const r of results) byVerdict[r.verdict]++;
  const spentUsd = results.reduce((a, r) => a + r.spentUsd, 0);
  const savedUsd = results.reduce((a, r) => a + r.savedUsd, 0);
  return {
    jobs: results,
    totals: {
      jobs: results.length,
      gpuHours: results.reduce((a, r) => a + (r.requested && r.hours != null ? r.requested.count * r.hours : 0), 0),
      spentUsd,
      savedUsd,
      share: spentUsd > 0 ? savedUsd / spentUsd : 0,
      byVerdict,
    },
    prices: { cards, overridden: opts.overridden ?? [], source: PRICE_SOURCE },
  };
}

// ── Report ───────────────────────────────────────────────────────────────────

export const METHOD =
  'Needed memory is the training peak `buildPlan` predicts from the graph: weights, gradients and optimizer state '
  + `(${OPTIMIZER_K} x 16 bytes per parameter) plus activations (fitted factors on every layer's output, the intermediates inside each layer, `
  + 'recurrent gate states, the largest tensor\'s backward copy, and stored attention scores), '
  + `with ${HEADROOM}x headroom for allocator fragmentation and the CUDA context. `
  + 'It estimates the training peak under AdamW with bf16 autocast; inference jobs and other optimizers will differ. '
  + `${calibrationSentence()} `
  + '(every run: https://www.neurarch.com/memory-calibration.html). '
  + 'The score term counts only the attention score matrices eager attention stores for backward; '
  + 'PyTorch SDPA (the Hugging Face default) and flash attention do not keep them, so the plan, like every other plan, leaves that term out '
  + "unless the CSV's attention column says eager. "
  + `Token models are sized at the CSV's seq_len, or ${DEFAULT_SEQ_LEN} tokens (the model's context if shorter) when it is blank. `
  + 'A job with lora_rank is sized with the base frozen in bf16 (2 bytes per parameter) and adapters on every Linear but the head carrying AdamW state. '
  + 'A multi-card job is sized as one model sharded across its cards (FSDP / ZeRO-3 style): the peak at the global batch (per-device batch x cards) '
  + 'against the summed capacity. Plain DDP keeps a full copy on every card, so for a DDP job read the single-card peak at the per-device batch instead. '
  + "A request is right-sized when it is the smallest capacity that holds the peak or one size up; the right-sized request is the cheapest single card "
  + 'that holds it, and several cards only when no single card does. The not-needed figure assumes the same wall hours: a slower card can lengthen a run, '
  + 'so the figure is reservation capacity paid for and not needed, not a promise about a cheaper run. '
  + `Every verdict is also checked against the conservative peak, the estimate x ${UPPER_K} (held out by architecture, ${Math.round(UPPER_COVERAGE * 100)}% of measured runs of 1 GB or more peaked at or under it): `
  + 'a row whose capacity holds the estimate and not the conservative peak is marked borderline ("measure once"), and an over row that is borderline claims as not needed only what the conservative peak would free.';

export const DOES_NOT_KNOW = [
  'Data loader memory: pinned host buffers, prefetch queues and worker processes on the GPU host.',
  'Custom kernels beyond the attention column: fused optimizers, fused losses and other custom ops can add or remove memory it does not see.',
  'Activation checkpointing, unless the graph declares it: a checkpointed job needs less than this predicts.',
  'Multi-node communication buffers (NCCL, all-gather and reduce-scatter staging) and pipeline bubbles.',
  'Throughput: whether the job asked for more cards to finish sooner. This is a memory verdict, not a speed one.',
  'Inference, evaluation and non-AdamW optimizers: the peak here is training under AdamW.',
  'Output logits upcast to fp32, and per-token entropy or log-probabilities over a large vocabulary (as TRL computes them): batch x tokens x vocabulary x 4 bytes, which on a 150k-token vocabulary can be several GB on its own.',
];

const usd = (n: number) => (Math.abs(n) >= 1000 ? `$${Math.round(n).toLocaleString('en-US')}` : `$${n.toFixed(2)}`);
const gb = (n: number | null) => (n == null ? '' : n >= 10 ? n.toFixed(0) : n.toFixed(1));
const md = (s: string) => s.replace(/\|/g, '\\|');

export function headline(r: RightsizeReport): string {
  const t = r.totals;
  const skipped = t.byVerdict.under + t.byVerdict.unknown;
  return `${t.jobs} jobs, ${t.gpuHours.toLocaleString('en-US', { maximumFractionDigits: 1 })} GPU-hours, ${usd(t.spentUsd)} spent; `
    + `${usd(t.savedUsd)} of that was reserved capacity no job needed`
    + (skipped ? `, claiming nothing on ${skipped} row${skipped === 1 ? '' : 's'} marked under or unknown` : '')
    + '.';
}

export function renderMarkdown(r: RightsizeReport): string {
  const L: string[] = [];
  L.push('# GPU right-sizing: requested vs needed', '');
  L.push(`**${headline(r)}**`, '');
  const v = r.totals.byVerdict;
  L.push(`${v.over} over, ${v['right-sized']} right-sized, ${v.under} under, ${v.unknown} unknown.`, '');
  L.push('| job | model | requested | batch | hours | needed (GB) | smallest card | verdict | right-sized request | spent | reserved, not needed | note |');
  L.push('|---|---|---|---:|---:|---:|---|---|---|---:|---:|---|');
  for (const j of r.jobs) {
    const extras = [
      j.seqLen != null ? `seq ${j.seqLen}` : '',
      j.loraRank != null ? `LoRA r=${j.loraRank}` : '',
      j.attention === 'eager' ? 'eager attention' : '',
    ].filter(Boolean).join(', ');
    const note = [extras, j.reason ?? ''].filter(Boolean).join('; ');
    L.push(`| ${md(j.jobId)} | ${md(j.model)} | ${j.requested?.label ?? ''} | ${j.batch ?? ''} | ${j.hours ?? ''} | ${gb(j.needGb)} | ${j.smallestCard ?? (j.needGb != null ? 'none single' : '')} | ${j.verdict}${j.fit === 'borderline' ? ' (borderline)' : ''} | ${j.verdict === 'over' ? j.rightSized?.label ?? '' : j.verdict === 'right-sized' ? 'as requested' : ''} | ${usd(j.spentUsd)} | ${j.savedUsd > 0 ? usd(j.savedUsd) : '-'} | ${md(note)} |`);
  }
  L.push('', '## Method', '', METHOD, '');
  L.push('## Prices', '', `Default: ${r.prices.source}.`
    + (r.prices.overridden.length ? ` Overridden by --prices: ${r.prices.overridden.join(', ')}.` : ' Pass --prices to use your own rates.'), '');
  L.push('| card | GB | $/GPU-hour |', '|---|---:|---:|');
  for (const c of r.prices.cards) L.push(`| ${c.id} | ${c.gb} | ${c.hourly.toFixed(2)} |`);
  L.push('', '## What this does not know', '');
  for (const d of DOES_NOT_KNOW) L.push(`- ${d}`);
  L.push('', 'No saving is claimed for an `under` row (the predicted peak does not fit what was requested) or an `unknown` row (no graph). Derived, not measured: nothing here was run.', '');
  return L.join('\n');
}
