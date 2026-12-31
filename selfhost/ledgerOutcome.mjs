/**
 * The measured side of the admission ledger: the `outcome` row and, for an
 * outcome that names the launch it measured (a benchmark report), the join to
 * the prediction for exactly that launch. Pure: no filesystem, no network, no
 * clock, so the self-hosted verifier (`selfhost/ledger.mjs`), the hosted
 * record (`api/v1/[action].ts`) and `neurarch ledger outcome` (through
 * `packages/neurarch-cli/policy.bundle.mjs`) validate and join with the same
 * code.
 *
 * Two shapes of outcome:
 *
 *  - Workload outcome: posted by a pod or an operator, named by namespace and
 *    name (the identity a pod can learn about itself from the downward API).
 *    Joined in `summarize` to the latest admission of that workload.
 *  - Launch outcome: carries `launch` (what the server said it was running:
 *    model, revision, engine, tp, pp, max-model-len) and `benchmark` (what a
 *    load generator measured against it). Today the only writer is
 *    `neurarch ledger outcome --guidellm report.json`. `benchmarkJoin` finds
 *    the one prediction made for exactly that launch, or says why there is
 *    none; a measurement is never assigned to a launch by a near match.
 */

export const LEDGER_RESULTS = ['started', 'completed', 'oom', 'failed'];
/** Load generators whose reports `neurarch ledger outcome` reads. */
export const BENCHMARK_TOOLS = ['guidellm'];
const MAX_STR = 253; // a Kubernetes object name
const MAX_RUNS = 50;

const str = (v, n = MAX_STR) => (typeof v === 'string' && v.trim() ? v.trim().slice(0, n) : null);
const num = (v) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null);
const posInt = (v) => (Number.isInteger(v) && v >= 1 ? v : null);
const count = (v) => (Number.isInteger(v) && v >= 0 ? v : 0);
const round = (v, d = 3) => (v == null ? null : Math.round(v * 10 ** d) / 10 ** d);
const COMMIT = /^[0-9a-f]{40}$/;
const obj = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : null);
const pcts = (v) => {
  const o = obj(v);
  if (!o) return null;
  const out = { mean: num(o.mean), p50: num(o.p50), p90: num(o.p90), p95: num(o.p95), p99: num(o.p99) };
  return Object.values(out).some((x) => x != null) ? out : null;
};

function launchOf(l) {
  return {
    model: str(l.model, 200),
    revision: str(l.revision, 80),
    pinned: COMMIT.test(String(l.revision ?? '')),
    engine: str(l.engine, 20),
    engine_version: str(l.engine_version, 40),
    tp: posInt(l.tp),
    pp: posInt(l.pp),
    dp: posInt(l.dp),
    max_model_len: posInt(l.max_model_len),
    dtype: str(l.dtype, 40),
    quantization: str(l.quantization, 40),
    kv_cache_dtype: str(l.kv_cache_dtype, 40),
    gpu_memory_utilization: num(l.gpu_memory_utilization),
    block_size: posInt(l.block_size),
    max_num_seqs: posInt(l.max_num_seqs),
    gpu: str(l.gpu, 40),
    file: str(l.file, 300),
  };
}

function benchmarkOf(b) {
  const rq = obj(b.requests) ?? {};
  return {
    tool: b.tool,
    tool_version: str(b.tool_version, 40),
    report_version: posInt(b.report_version),
    server_config: str(b.server_config, 200),
    requests: { successful: count(rq.successful), errored: count(rq.errored), incomplete: count(rq.incomplete) },
    error_rate: num(b.error_rate),
    peak_output_tokens_per_second: num(b.peak_output_tokens_per_second),
    preemptions: num(b.preemptions),
    kv_cache_usage_max: num(b.kv_cache_usage_max),
    runs: (Array.isArray(b.runs) ? b.runs.slice(0, MAX_RUNS) : []).filter(obj).map((r) => {
      const q = obj(r.requests) ?? {};
      return {
        strategy: str(r.strategy, 40),
        rate: num(r.rate),
        duration_s: num(r.duration_s),
        requests: { successful: count(q.successful), errored: count(q.errored), incomplete: count(q.incomplete) },
        requests_per_second: num(r.requests_per_second),
        output_tokens_per_second: num(r.output_tokens_per_second),
        ttft_ms: pcts(r.ttft_ms),
        itl_ms: pcts(r.itl_ms),
        preemptions: num(r.preemptions),
        kv_cache_usage_max: num(r.kv_cache_usage_max),
      };
    }),
  };
}

/** Validate a POST /v1/outcome body into a row, or say what is wrong with it. */
export function outcomeRow(body, at) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return { error: 'Body must be a JSON object.' };
  const launch = body.launch == null ? null : obj(body.launch);
  if (body.launch != null && !launch) return { error: 'launch must be an object: what the server reported it was running.' };
  const w = body.workload && typeof body.workload === 'object' ? body.workload : {};
  const namespace = str(w.namespace) ?? 'default';
  const name = str(w.name);
  // A launch outcome is identified by the launch it measured; a workload name is optional and only narrows the join.
  if (!name && !launch) return { error: 'workload.name is required: the name of the Job, Deployment or other object the webhook admitted.' };
  if (launch && !str(launch.model, 200)) return { error: 'launch.model is required: the model the server reported it was serving.' };
  const result = str(body.result, 20);
  if (!LEDGER_RESULTS.includes(result)) return { error: `result must be one of ${LEDGER_RESULTS.join(', ')}.` };
  const m = body.measured && typeof body.measured === 'object' ? body.measured : {};
  const measured = {
    peak_gb: num(m.peak_gb),
    kv_tokens: num(m.kv_tokens),
    max_concurrency: num(m.max_concurrency),
    ...(launch ? { kv_blocks: num(m.kv_blocks) } : {}),
  };
  for (const [k, v] of Object.entries(m)) {
    if (k in measured && v != null && measured[k] == null) return { error: `measured.${k} must be a non-negative number.` };
  }
  const weightsDigest = body.weights_digest == null ? null : str(body.weights_digest, 64)?.toLowerCase() ?? '';
  if (weightsDigest != null && !/^[0-9a-f]{64}$/.test(weightsDigest)) return { error: 'weights_digest must be the 64-hex digest `neurarch weights-diff` prints.' };
  let benchmark = null;
  if (body.benchmark != null) {
    const b = obj(body.benchmark);
    if (!b) return { error: 'benchmark must be an object.' };
    if (!BENCHMARK_TOOLS.includes(b.tool)) return { error: `benchmark.tool must be one of ${BENCHMARK_TOOLS.join(', ')}.` };
    if (!launch) return { error: 'a benchmark outcome needs launch: what the server reported it was running, so the measurement can be joined to the prediction for that launch.' };
    benchmark = benchmarkOf(b);
  }
  return {
    kind: 'outcome',
    at,
    workload: name ? { namespace, kind: str(w.kind), name } : null,
    container: str(body.container),
    result,
    measured,
    weights_digest: weightsDigest,
    source: str(body.source, 200),
    ...(launch ? { launch: launchOf(launch) } : {}),
    ...(benchmark ? { benchmark } : {}),
  };
}

// ── the join ───────────────────────────────────────────────────────────────

const lc = (v) => (typeof v === 'string' ? v.toLowerCase() : v);
const release = (v) => (typeof v === 'string' ? v.replace(/^[A-Za-z]+ /, '').replace(/^v/, '') : null);
const short = (rev) => (rev ? String(rev).slice(0, 12) : 'no revision');

/**
 * The prediction made for exactly the launch a launch outcome measured, or why
 * there is none. `rows` are the ledger rows written before the outcome (file
 * order); only those at or before `outcome.at` are read, because a prediction
 * made after the measurement predicted nothing.
 *
 * A prediction matches when it names the same model, the same 40-hex commit,
 * vLLM, and the same tp, pp and max-model-len, and, where both sides state
 * them, the same engine release and card. An admission container is one site
 * per workload and container, a gate launch one site per repository and file;
 * the latest prediction at each site is the one in force. More than one site
 * left is not narrowed by guessing: the outcome stays unjoined and says how to
 * name the launch (`workload`, or `launch.file`).
 */
export function benchmarkJoin(rows, outcome) {
  const L = outcome?.launch;
  if (!L?.model) return { status: 'unjoined', reason: 'The outcome names no launch.' };
  if (L.engine !== 'vllm') return { status: 'unjoined', reason: 'The report did not say which engine served it (no vllm_server_info collector), so the server\'s commit, tp, pp and max-model-len are unknown and no prediction can be matched to it.' };
  if (!L.revision) return { status: 'unjoined', reason: `The server reported no revision for ${L.model}: it loaded whatever the default branch pointed to, so which bytes ran cannot be told and no prediction is matched to it.` };
  if (!L.pinned) return { status: 'unjoined', reason: `The server loaded ${L.model} at revision "${L.revision}", a branch or tag, not a commit: it moves, so no prediction is matched to it.` };
  if (L.tp == null || L.pp == null || L.max_model_len == null) return { status: 'unjoined', reason: 'The server\'s configuration did not state tp, pp and max-model-len, so the launch cannot be identified.' };
  const t = Date.parse(outcome.at);
  const before = (r) => !Number.isFinite(t) || !Number.isFinite(Date.parse(r?.at)) || Date.parse(r.at) <= t;
  const wantWorkload = outcome.workload?.name ? `${outcome.workload.namespace ?? 'default'}/${outcome.workload.name}` : null;

  const sites = new Map();
  let sameModelCommit = 0;
  let legacy = 0;
  const differs = new Set();
  const consider = (site, cand) => {
    if (cand.model !== L.model || cand.revision !== L.revision) return;
    sameModelCommit++;
    if (cand.tp === undefined) { legacy++; return; }
    if (cand.engine !== 'vllm') { differs.add('engine'); return; }
    if (cand.tp !== L.tp) { differs.add('tp'); return; }
    if (cand.pp !== L.pp) { differs.add('pp'); return; }
    if (cand.max_model_len !== L.max_model_len) { differs.add('max-model-len'); return; }
    if (L.engine_version && cand.engine_version && !cand.engine_version_assumed && release(cand.engine_version) !== release(L.engine_version)) { differs.add('engine release'); return; }
    if (L.gpu && cand.card && lc(cand.card) !== lc(L.gpu)) { differs.add('card'); return; }
    sites.set(site, cand); // file order: a later prediction at the same site replaces the earlier one
  };

  for (const r of rows ?? []) {
    if (!before(r)) continue;
    if (r?.kind === 'admission' && !L.file && Array.isArray(r.containers)) {
      const key = `${r.workload?.namespace ?? 'default'}/${r.workload?.name ?? ''}`;
      if (wantWorkload && key !== wantWorkload) continue;
      for (const c of r.containers) {
        if (!c?.pinned || c.not_judged) continue;
        consider(`admission ${key}${c.container ? ` ${c.container}` : ''}`, {
          kind: 'admission', at: r.at, site: key, container: c.container ?? null, model: c.model, revision: c.revision,
          engine: c.engine, engine_version: c.engine_version, engine_version_assumed: false, card: c.gpu ?? null,
          tp: c.tp, pp: c.pp, max_model_len: c.max_model_len, predicted: c.predicted ?? null,
          predicts_start: r.verdict === 'allow' || r.verdict === 'warn' ? true : r.verdict === 'refuse' ? false : null, verdict: r.verdict,
        });
      }
    } else if (r?.kind === 'gate' && !wantWorkload && Array.isArray(r.launches)) {
      for (const l of r.launches) {
        if (L.file && l?.file !== L.file) continue;
        const key = `${r.subject?.repo ?? 'no repository recorded'}:${l?.file ?? ''}`;
        consider(`gate ${key}`, {
          kind: 'gate', at: r.at, site: key, container: null, model: l?.model, revision: l?.revision,
          engine: l?.engine, engine_version: l?.engine_version, engine_version_assumed: !!l?.engine_version_assumed, card: l?.card ?? null,
          tp: l?.tp, pp: l?.pp, max_model_len: l?.max_model_len, predicted: l?.predicted ?? null,
          predicts_start: typeof l?.blocked === 'boolean' ? !l.blocked : null, verdict: r.verdict,
        });
      }
    }
  }

  const id = `${L.model}@${short(L.revision)} (tp ${L.tp}, pp ${L.pp}, max-model-len ${L.max_model_len})`;
  const scope = wantWorkload ? ` for workload ${wantWorkload}` : L.file ? ` in launch file ${L.file}` : '';
  if (!sites.size) {
    let reason = `No prediction before this outcome names ${id}${scope}.`;
    if (sameModelCommit) {
      const bits = [];
      if (differs.size) bits.push(`differ in ${[...differs].join(', ')}`);
      if (legacy) bits.push(`${legacy} were recorded before predictions carried tp, pp and max-model-len`);
      reason += ` ${sameModelCommit} prediction${sameModelCommit === 1 ? '' : 's'} name the same model and commit but ${bits.join('; ')}, so ${sameModelCommit === 1 ? 'it is' : 'they are'} a different launch.`;
    }
    return { status: 'unjoined', reason };
  }
  if (sites.size > 1) {
    const names = [...sites.keys()];
    return { status: 'unjoined', reason: `${sites.size} launches match ${id} exactly (${names.slice(0, 4).join('; ')}${names.length > 4 ? '; ...' : ''}); which one was measured is not guessed. Name it: --workload namespace/name for an admitted workload, or --file <launch file> for a gate run.` };
  }
  const to = [...sites.values()][0];
  const notes = [];
  const comparisons = [];
  const pk = to.predicted?.kv_blocks;
  const mk = outcome.measured?.kv_blocks;
  if (pk != null && mk != null && pk > 0) {
    if (to.card && L.gpu) comparisons.push({ quantity: 'kv_blocks', predicted: pk, measured: mk, miss: round((mk - pk) / pk) });
    else notes.push(to.card ? `KV blocks not compared: the report does not name the GPU, and the prediction was for ${to.card}. Pass --gpu ${to.card} if that is the card it ran on.` : 'KV blocks not compared: the prediction was made with no card.');
  }
  return {
    status: 'joined',
    to: { kind: to.kind, at: to.at, site: to.site, container: to.container, verdict: to.verdict, predicts_start: to.predicts_start, card: to.card },
    comparisons,
    notes,
  };
}
