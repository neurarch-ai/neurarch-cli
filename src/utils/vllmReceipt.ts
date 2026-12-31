/**
 * The receipt: what vLLM measured at startup, printed next to what serve-check
 * predicted for the same launch. Two inputs are read, both written by vLLM
 * itself (Apache-2.0; only the file format and the rules are carried over):
 *
 *   1. A startup plan, `{VLLM_CACHE_ROOT}/startup_plan/startup_plan_<fp>.json`,
 *      written when VLLM_ENABLE_STARTUP_PLAN=1 (vllm/v1/worker/startup_plan.py,
 *      first released in v0.26.0). Its payload is
 *      `{schema, fingerprint, kv_cache_memory_bytes, free_memory_baseline}`.
 *      `kv_cache_memory_bytes` is the `--kv-cache-memory` value gpu_worker.py
 *      suggests "to fit into requested memory": requested memory minus the
 *      measured weights, non-torch, peak activation and the CUDA graph pool vLLM
 *      actually captured, minus a 150 MiB redundancy buffer.
 *   2. A startup log: the lines vLLM prints while it sizes the cache
 *      ("Available KV cache memory", "GPU KV cache size", "Maximum
 *      concurrency", "Estimated CUDA graph memory", "CUDA graph pool memory",
 *      "Model loading took", "Applying persisted startup plan", the
 *      `--kv-cache-memory=` suggestion).
 *
 * vLLM's own stale-plan rules are honoured, not relaxed: a plan whose schema is
 * not 1, whose `fingerprint` does not match the name it was stored under, whose
 * byte counts are not positive integers, is a plan vLLM would ignore, so it is
 * not quoted as a measurement either. The fingerprint itself is a hash of
 * vLLM's internal config, device and torch build and cannot be recomputed
 * outside vLLM, so the receipt says which launch it was told the plan belongs
 * to and never claims to have verified the match. A baseline above the card's
 * total memory was recorded on a different card and is refused.
 */

const GiB = 1024 ** 3;
const MiB = 1024 ** 2;

/** startup_plan.py PLAN_SCHEMA_VERSION. */
export const STARTUP_PLAN_SCHEMA = 1;
/** gpu_worker.py: "leave a small buffer (=150MiB) to avoid OOM". */
export const STARTUP_PLAN_REDUNDANCY_BYTES = 150 * MiB;
export const STARTUP_PLAN_SINCE = '0.26.0';
const SRC = 'vllm-project/vllm vllm/v1/worker/startup_plan.py, vllm/v1/worker/gpu_worker.py';

export interface StartupPlanRead {
  kind: 'startup-plan';
  file: string | null;
  fingerprint: string | null;
  kvCacheMemoryBytes: number | null;
  freeMemoryBaselineBytes: number | null;
  /** True only when vLLM itself would load and apply this plan on a matching boot. */
  usable: boolean;
  /** Why vLLM would ignore it, one sentence each. Empty when usable. */
  refused: string[];
}

export interface StartupLogRead {
  kind: 'startup-log';
  file: string | null;
  vllmVersion: string | null;
  availableKvGib: number | null;
  kvCacheTokens: number | null;
  maxConcurrency: { tokensPerRequest: number; x: number } | null;
  modelLoadingGib: number | null;
  cudaGraphEstimateGib: number | null;
  cudaGraphActualGib: number | null;
  graphCapture: { piecewise: { n: number; largest: number } | null; full: { n: number; largest: number } | null } | null;
  encoderProfile: { budgetTokens: number; items: number; modality: string } | null;
  /** The `--kv-cache-memory=N` value vLLM suggested "to fit into requested memory". */
  suggestedKvCacheMemoryBytes: number | null;
  /** Set when this boot applied a persisted plan, so it measured nothing itself. */
  appliedPlan: { fingerprint: string; kvCacheMemoryBytes: number } | null;
  /** Set when a plan was found but refused for less free memory than its baseline. */
  planRefusedFreeMemory: boolean;
  /** Set when --kv-cache-memory was given: profiling was skipped and the KV size is the user's. */
  kvFromFlag: boolean;
}

export type ReceiptInput = StartupPlanRead | StartupLogRead;

const int = (v: unknown): number | null => (typeof v === 'number' && Number.isInteger(v) ? v : null);

/** Read one startup plan file the way `_load_plan` and `_applicable_kv_cache_memory_bytes` do. */
export function readStartupPlan(text: string, file: string | null = null): StartupPlanRead {
  const refused: string[] = [];
  let j: Record<string, unknown> | null = null;
  try {
    const v = JSON.parse(text);
    if (v && typeof v === 'object' && !Array.isArray(v)) j = v as Record<string, unknown>;
  } catch { /* handled below */ }
  if (!j) {
    return { kind: 'startup-plan', file, fingerprint: null, kvCacheMemoryBytes: null, freeMemoryBaselineBytes: null, usable: false,
      refused: ['not JSON: vLLM logs "Ignoring unreadable startup plan" and profiles from scratch'] };
  }
  const fingerprint = typeof j.fingerprint === 'string' ? j.fingerprint : null;
  const kv = int(j.kv_cache_memory_bytes);
  const base = int(j.free_memory_baseline);
  if (j.schema !== STARTUP_PLAN_SCHEMA) refused.push(`schema ${JSON.stringify(j.schema ?? null)} is not ${STARTUP_PLAN_SCHEMA}: vLLM ignores a plan written by a different schema`);
  if (!fingerprint) refused.push('no fingerprint: vLLM ignores it');
  const named = file ? /startup_plan_([0-9a-f]+)\.json$/i.exec(file.split(/[\\/]/).pop() ?? '')?.[1] ?? null : null;
  if (fingerprint && file && named && named !== fingerprint) refused.push(`stored as startup_plan_${named}.json but carries fingerprint ${fingerprint}: vLLM looks a plan up by its fingerprint and ignores a mismatch`);
  if (kv == null) refused.push('kv_cache_memory_bytes is not an integer: vLLM does not apply it');
  else if (kv <= 0) refused.push(`kv_cache_memory_bytes is ${kv}: vLLM does not apply a non-positive value`);
  if (base == null) refused.push('free_memory_baseline is not an integer: vLLM does not apply it');
  return { kind: 'startup-plan', file, fingerprint, kvCacheMemoryBytes: kv, freeMemoryBaselineBytes: base, usable: refused.length === 0, refused };
}

const num = (s: string | undefined) => (s == null ? null : Number(s.replace(/,/g, '')));

/** Read the sizing lines out of a vLLM startup log. Only the first engine start in the text is read. */
export function readStartupLog(text: string, file: string | null = null): StartupLogRead {
  const first = (re: RegExp) => re.exec(text);
  const ver = first(/vLLM API server version (\d+\.\d+\.\d+[\w.+-]*)/) ?? first(/Initializing a V1 LLM engine \(v(\d+\.\d+\.\d+[\w.+-]*)\)/) ?? first(/vLLM Version\s*:\s*(\d+\.\d+\.\d+[\w.+-]*)/) ?? first(/\bvllm[= ](\d+\.\d+\.\d+)\b/);
  const kv = first(/Available KV cache memory: (-?[\d.]+) GiB/);
  const tok = first(/GPU KV cache size: ([\d,]+) tokens/);
  const conc = first(/Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x/);
  const load = first(/Model loading took ([\d.]+) Gi?B/);
  const est = first(/Estimated CUDA graph memory: (-?[\d.]+) GiB total/);
  const pool = first(/CUDA graph pool memory: (-?[\d.]+) GiB \(actual\), (-?[\d.]+) GiB \(estimated\)/);
  const prof = first(/Profiling CUDA graph memory: ([^\n]*)/);
  const enc = first(/Encoder cache will be initialized with a budget of (\d+) tokens, and profiled with (\d+) (\w+) items/);
  const sug = first(/Replace gpu_memory_utilization config with `--kv-cache-memory=(\d+)`/);
  const applied = first(/Applying persisted startup plan \(fingerprint ([0-9a-f]+)\): kv_cache_memory_bytes=(\d+)/);
  const mode = (m: string) => {
    const r = prof ? new RegExp(`${m}=(\\d+) \\(largest=(\\d+)\\)`).exec(prof[1]) : null;
    return r ? { n: Number(r[1]), largest: Number(r[2]) } : null;
  };
  return {
    kind: 'startup-log', file,
    vllmVersion: ver ? ver[1] : null,
    availableKvGib: num(kv?.[1]),
    kvCacheTokens: num(tok?.[1]),
    maxConcurrency: conc ? { tokensPerRequest: num(conc[1])!, x: Number(conc[2]) } : null,
    modelLoadingGib: num(load?.[1]),
    cudaGraphEstimateGib: num(est?.[1]) ?? num(pool?.[2]),
    cudaGraphActualGib: num(pool?.[1]),
    graphCapture: prof ? { piecewise: mode('PIECEWISE'), full: mode('FULL') } : null,
    encoderProfile: enc ? { budgetTokens: Number(enc[1]), items: Number(enc[2]), modality: enc[3] } : null,
    suggestedKvCacheMemoryBytes: sug?.[1] ? Number(sug[1]) : null,
    appliedPlan: applied ? { fingerprint: applied[1], kvCacheMemoryBytes: Number(applied[2]) } : null,
    planRefusedFreeMemory: /Startup plan not applied: current free memory/.test(text),
    kvFromFlag: /reserved [\d.]+ GiB memory for KV Cache as specified by kv_cache_memory_bytes/.test(text) && !applied,
  };
}

/** A file is a plan when it parses as a JSON object with a schema or fingerprint; anything else is read as a log. */
export function readReceiptInput(text: string, file: string | null = null): ReceiptInput {
  const t = text.trimStart();
  if (t.startsWith('{')) {
    try {
      const j = JSON.parse(t);
      if (j && typeof j === 'object' && ('schema' in j || 'fingerprint' in j || 'kv_cache_memory_bytes' in j)) return readStartupPlan(text, file);
    } catch { /* a log that starts with a brace */ }
  }
  return readStartupLog(text, file);
}

/** What the receipt compares against: the prediction for the same launch. */
export interface ReceiptPrediction {
  /** Predicted "Available KV cache memory", GiB per GPU. */
  kvGib: number;
  tokens: number;
  maxConcurrency: number;
  servedLen: number;
  weightsGib: number;
  /** The CUDA graph term in the prediction, GiB (0 when not subtracted). */
  cudaGraphGib: number;
  cardTotalGib: number;
  engineVersion: string | null;
  engineVersionAssumed: boolean;
}

export interface ReceiptRow { what: string; predicted: number; measured: number; unit: 'GiB' | 'tokens' | 'x'; errPct: number; note?: string }
export interface Receipt {
  source: string;
  rows: ReceiptRow[];
  /** Sentences that bound what the rows mean: refusals, a plan applied, a version mismatch. */
  notes: string[];
  /** False when nothing measured could be compared (a refused plan, a log with no sizing lines). */
  compared: boolean;
}

const pct = (p: number, m: number) => (m === 0 ? NaN : ((p - m) / m) * 100);
const g2 = (b: number) => b / GiB;

/** Put each measured figure next to its prediction. Plans from several ranks: vLLM sizes every rank to the smallest. */
export function buildReceipt(inputs: ReceiptInput[], p: ReceiptPrediction): Receipt {
  const rows: ReceiptRow[] = [];
  const notes: string[] = [];
  const plans = inputs.filter((x): x is StartupPlanRead => x.kind === 'startup-plan');
  const logs = inputs.filter((x): x is StartupLogRead => x.kind === 'startup-log');
  const names = inputs.map(x => x.file ?? '(stdin)');
  const versionNote = (v: string | null) => {
    if (!v || !p.engineVersion) return;
    const a = v.split(/[^\d]+/).slice(0, 3).join('.'), b = p.engineVersion.split(/[^\d]+/).slice(0, 3).join('.');
    if (a !== b) notes.push(`the log is vLLM ${v}; the prediction used ${p.engineVersion}${p.engineVersionAssumed ? ' (assumed)' : ''}. Pass --vllm-version ${a} so both describe the same release.`);
  };

  const usable = plans.filter(x => x.usable);
  for (const x of plans) for (const r of x.refused) notes.push(`${x.file ?? 'plan'}: ${r}. Not quoted as a measurement.`);
  for (const x of usable) {
    if (x.freeMemoryBaselineBytes! > p.cardTotalGib * GiB * 1.001) {
      notes.push(`${x.file ?? 'plan'}: recorded with ${g2(x.freeMemoryBaselineBytes!).toFixed(2)} GiB free, more than this card's ${p.cardTotalGib.toFixed(2)} GiB total: it was measured on a different card and vLLM would not apply it here either. Not quoted.`);
    }
  }
  const fit = usable.filter(x => x.freeMemoryBaselineBytes! <= p.cardTotalGib * GiB * 1.001);
  if (fit.length) {
    const kv = Math.min(...fit.map(x => x.kvCacheMemoryBytes!));
    // The plan value is what vLLM measured minus the 150 MiB buffer, with the CUDA graph pool it actually captured.
    const pred = p.kvGib - g2(STARTUP_PLAN_REDUNDANCY_BYTES);
    rows.push({ what: `KV cache memory per GPU (startup plan${fit.length > 1 ? `, smallest of ${fit.length} ranks` : ''})`, predicted: pred, measured: g2(kv), unit: 'GiB', errPct: pct(pred, g2(kv)),
      note: 'plan value = requested memory - measured weights, non-torch, peak activation and the CUDA graph pool actually captured - 150 MiB; the prediction has the 150 MiB taken off to match' });
    notes.push(`a startup plan's fingerprint is a hash of vLLM's own config, device and torch build; it cannot be recomputed here, so this receipt assumes the plan was recorded for the launch command given. vLLM re-profiles on any mismatch and only applies a plan when free memory is at least the recorded ${g2(Math.min(...fit.map(x => x.freeMemoryBaselineBytes!))).toFixed(2)} GiB.`);
  }

  for (const L of logs) {
    versionNote(L.vllmVersion);
    if (L.appliedPlan) {
      notes.push(`${L.file ?? 'log'}: this boot applied a persisted startup plan (fingerprint ${L.appliedPlan.fingerprint}) and skipped profiling, so its KV size (${g2(L.appliedPlan.kvCacheMemoryBytes).toFixed(2)} GiB) is the plan's, measured on an earlier boot.`);
      rows.push({ what: 'KV cache memory per GPU (plan applied at boot)', predicted: p.kvGib - g2(STARTUP_PLAN_REDUNDANCY_BYTES), measured: g2(L.appliedPlan.kvCacheMemoryBytes), unit: 'GiB',
        errPct: pct(p.kvGib - g2(STARTUP_PLAN_REDUNDANCY_BYTES), g2(L.appliedPlan.kvCacheMemoryBytes)) });
    } else if (L.kvFromFlag) {
      notes.push(`${L.file ?? 'log'}: --kv-cache-memory was set, so vLLM skipped profiling and the KV size is the flag's value, not a measurement.`);
    } else if (L.availableKvGib != null) {
      rows.push({ what: 'Available KV cache memory per GPU', predicted: p.kvGib, measured: L.availableKvGib, unit: 'GiB', errPct: pct(p.kvGib, L.availableKvGib) });
    }
    if (L.planRefusedFreeMemory) notes.push(`${L.file ?? 'log'}: vLLM found a plan but refused it for less free memory than its baseline, and profiled from scratch.`);
    if (L.kvCacheTokens != null && !L.kvFromFlag) rows.push({ what: 'GPU KV cache size', predicted: p.tokens, measured: L.kvCacheTokens, unit: 'tokens', errPct: pct(p.tokens, L.kvCacheTokens) });
    if (L.maxConcurrency && !L.kvFromFlag) {
      if (L.maxConcurrency.tokensPerRequest === p.servedLen) rows.push({ what: `Maximum concurrency at ${p.servedLen.toLocaleString('en-US')} tokens`, predicted: p.maxConcurrency, measured: L.maxConcurrency.x, unit: 'x', errPct: pct(p.maxConcurrency, L.maxConcurrency.x) });
      else notes.push(`the log's concurrency line is for ${L.maxConcurrency.tokensPerRequest.toLocaleString('en-US')} tokens per request; the prediction is for ${p.servedLen.toLocaleString('en-US')}, so they are not compared.`);
    }
    if (L.modelLoadingGib != null) rows.push({ what: 'Model loading (weights per GPU)', predicted: p.weightsGib, measured: L.modelLoadingGib, unit: 'GiB', errPct: pct(p.weightsGib, L.modelLoadingGib) });
    if (L.cudaGraphEstimateGib != null) rows.push({ what: "CUDA graph memory (vLLM's own estimate)", predicted: p.cudaGraphGib, measured: L.cudaGraphEstimateGib, unit: 'GiB', errPct: pct(p.cudaGraphGib, L.cudaGraphEstimateGib),
      note: L.cudaGraphActualGib != null ? `vLLM then captured ${L.cudaGraphActualGib.toFixed(2)} GiB; the KV budget used the estimate` : undefined });
    if (L.suggestedKvCacheMemoryBytes != null) rows.push({ what: 'KV cache memory vLLM suggests for --kv-cache-memory', predicted: p.kvGib - g2(STARTUP_PLAN_REDUNDANCY_BYTES), measured: g2(L.suggestedKvCacheMemoryBytes), unit: 'GiB',
      errPct: pct(p.kvGib - g2(STARTUP_PLAN_REDUNDANCY_BYTES), g2(L.suggestedKvCacheMemoryBytes)) });
  }
  if (!rows.length && !notes.length) notes.push(`nothing in ${names.join(', ')} that vLLM prints while sizing the cache (no "Available KV cache memory", "GPU KV cache size" or startup plan payload).`);
  return { source: `${names.join(', ')} (format: ${SRC})`, rows, notes, compared: rows.length > 0 };
}

export function renderReceiptText(r: Receipt): string {
  const f = (v: number, u: ReceiptRow['unit']) => (u === 'tokens' ? Math.round(v).toLocaleString('en-US') : u === 'x' ? `${v.toFixed(2)}x` : `${v.toFixed(2)} GiB`);
  let s = '\nReceipt: what vLLM measured, next to the prediction\n';
  s += `  from ${r.source}\n`;
  for (const row of r.rows) {
    const e = Number.isFinite(row.errPct) ? `${row.errPct >= 0 ? '+' : ''}${row.errPct.toFixed(1)}%` : 'n/a';
    s += `  ${row.what}: predicted ${f(row.predicted, row.unit)}, measured ${f(row.measured, row.unit)} (${e})\n`;
    if (row.note) s += `      ${row.note}\n`;
  }
  for (const n of r.notes) s += `  note: ${n}\n`;
  return s + '\n';
}

/** The prediction side of a receipt, from a serve-check report (vLLM, engine arithmetic only). */
export function predictionFromReport(r: {
  engine: string;
  resolved: { servedLen: number | null; engineVersion: string | null; engineVersionAssumed: boolean };
  memory: { method: string; kvCapacityGbPerGpu: number; tokenCapacity: number; maxConcurrentFullLength: number; weightsGbPerGpu: number; cardTotalGib?: number; reserve?: Array<{ what: string; gib: number }> } | null;
}): ReceiptPrediction | null {
  const m = r.memory;
  if (r.engine !== 'vllm' || !m || m.method !== 'engine' || r.resolved.servedLen == null || m.cardTotalGib == null) return null;
  return {
    kvGib: (m.kvCapacityGbPerGpu * 1e9) / GiB,
    tokens: m.tokenCapacity,
    maxConcurrency: m.maxConcurrentFullLength,
    servedLen: r.resolved.servedLen,
    weightsGib: (m.weightsGbPerGpu * 1e9) / GiB,
    cudaGraphGib: (m.reserve ?? []).filter(t => /CUDA graph/i.test(t.what)).reduce((s, t) => s + t.gib, 0),
    cardTotalGib: m.cardTotalGib,
    engineVersion: r.resolved.engineVersion,
    engineVersionAssumed: r.resolved.engineVersionAssumed,
  };
}
