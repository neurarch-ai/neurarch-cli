/**
 * A GuideLLM benchmark report (https://github.com/vllm-project/guidellm, Apache-2.0) read as the
 * MEASURED side of the admission record: one `outcome` body for `POST /v1/outcome` or a ledger file,
 * which `selfhost/ledgerOutcome.mjs::outcomeRow` then validates like any other. Pure: the CLI reads
 * the file and writes the row.
 *
 * What is read, and from where (report schema `metadata.version: 2`,
 * src/guidellm/benchmark/schemas/report.py):
 *
 *  - The launch: every `benchmarks[].collectors[]` entry of kind `vllm_server_info`
 *    (src/guidellm/collectors/vllm_server_info.py) carries the server's own resolved `vllm_config`,
 *    fetched from vLLM's `/server_info?config_format=json` after each benchmark. Model, revision,
 *    tp, pp, dp, max-model-len, block size and `cache_config.num_gpu_blocks` (summed over data
 *    parallel engines by vLLM's core client) come from there and nowhere else. Without that collector
 *    the launch is only the backend's model name, and the row is recorded but never joined.
 *  - The measurement: `benchmarks[].metrics` (request totals, requests and output tokens per second,
 *    time to first token and inter-token latency percentiles, successful requests), plus
 *    `vllm:num_preemptions` and `vllm:kv_cache_usage_perc` when a `prometheus` collector scraped the
 *    server, and `DCGM_FI_DEV_FB_USED` when one scraped dcgm-exporter. Nothing is recomputed.
 *
 * Refused rather than guessed: an unknown report version (a field read under the wrong schema is a
 * wrong measurement), and a report whose server configurations disagree on the launch (one report
 * measured more than one launch, so the numbers belong to none of them).
 */

/** The GuideLLM report schema versions this reader knows. */
export const GUIDELLM_REPORT_VERSIONS = [2] as const;

export interface GuidellmOptions {
  /** The workload that ran the server, when the operator names it: narrows the join to that admission. */
  workload?: { namespace?: string | null; name: string; kind?: string | null } | null;
  /** The launch file of a gate run, when the operator names it: narrows the join to that gate launch. */
  file?: string | null;
  /** The card the server ran on. The report does not say; without it KV blocks are not compared. */
  gpu?: string | null;
  /** The vLLM release the server ran. `/server_info`'s configuration does not carry it. */
  engineVersion?: string | null;
}

export type GuidellmRead = { body: Record<string, unknown>; notes: string[] } | { error: string };

type Obj = Record<string, unknown>;
const obj = (v: unknown): Obj | null => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : null);
const at = (v: unknown, ...path: string[]): unknown => path.reduce<unknown>((o, k) => obj(o)?.[k], v);
const num = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null);
const int = (v: unknown): number | null => (Number.isInteger(v) && (v as number) >= 1 ? (v as number) : null);
// The collector writes "[REDACTED]" over what it filters; that is no value, not a value.
const text = (v: unknown): string | null => (typeof v === 'string' && v.trim() && v !== '[REDACTED]' ? v.trim() : null);
const round = (v: number | null, d = 3) => (v == null ? null : Math.round(v * 10 ** d) / 10 ** d);

/** The launch identity a `vllm_config` states. */
function launchFrom(cfg: Obj) {
  const dp = int(at(cfg, 'parallel_config', 'data_parallel_size')) ?? 1;
  const blocks = int(at(cfg, 'cache_config', 'num_gpu_blocks'));
  return {
    model: text(at(cfg, 'model_config', 'model')),
    revision: text(at(cfg, 'model_config', 'revision')),
    tp: int(at(cfg, 'parallel_config', 'tensor_parallel_size')) ?? 1,
    pp: int(at(cfg, 'parallel_config', 'pipeline_parallel_size')) ?? 1,
    dp,
    max_model_len: int(at(cfg, 'model_config', 'max_model_len')),
    dtype: text(at(cfg, 'model_config', 'dtype')),
    quantization: text(at(cfg, 'model_config', 'quantization')),
    kv_cache_dtype: text(at(cfg, 'cache_config', 'cache_dtype')),
    gpu_memory_utilization: num(at(cfg, 'cache_config', 'gpu_memory_utilization')),
    block_size: int(at(cfg, 'cache_config', 'block_size')),
    max_num_seqs: int(at(cfg, 'scheduler_config', 'max_num_seqs')),
    // vLLM's core client sums num_gpu_blocks over data parallel engines; the prediction is per engine.
    kv_blocks: blocks != null && blocks % dp === 0 ? blocks / dp : null,
  };
}
type Launch = ReturnType<typeof launchFrom>;
const IDENTITY: Array<keyof Launch> = ['model', 'revision', 'tp', 'pp', 'dp', 'max_model_len', 'dtype', 'quantization', 'kv_cache_dtype', 'block_size'];

const series = (c: Obj | undefined, group: string, name: string): Obj[] => {
  const s = at(c, group, name);
  return Array.isArray(s) ? s.map(obj).filter((x): x is Obj => !!x) : [];
};
const maxOf = (xs: Array<number | null>) => { const v = xs.filter((x): x is number => x != null); return v.length ? Math.max(...v) : null; };
const sumOf = (xs: Array<number | null>) => { const v = xs.filter((x): x is number => x != null); return v.length ? v.reduce((a, b) => a + b, 0) : null; };

/** One benchmark's percentiles of a StatusDistributionSummary, over its successful requests. */
function dist(summary: unknown) {
  const d = obj(at(summary, 'successful'));
  if (!d) return null;
  const p = obj(d.percentiles) ?? {};
  const out = { mean: round(num(d.mean)), p50: round(num(p.p50)), p90: round(num(p.p90)), p95: round(num(p.p95)), p99: round(num(p.p99)) };
  return Object.values(out).some((x) => x != null) ? out : null;
}

/**
 * Read a parsed GuideLLM report into an outcome body. `{ error }` when the report is not one this
 * reader can read without guessing; `notes` are the sentences the CLI prints next to the row.
 */
export function guidellmOutcome(report: unknown, opts: GuidellmOptions = {}): GuidellmRead {
  const r = obj(report);
  const meta = obj(r?.metadata);
  if (!r || !meta || !('version' in meta)) return { error: 'This is not a GuideLLM benchmark report: it has no metadata.version. Pass the JSON GuideLLM writes with --output-path (benchmarks.json).' };
  const version = meta.version;
  if (!GUIDELLM_REPORT_VERSIONS.includes(version as 2)) {
    return { error: `GuideLLM report schema version ${JSON.stringify(version)} is not one this reader knows (it reads version ${GUIDELLM_REPORT_VERSIONS.join(', ')}). Nothing was recorded: a field read under the wrong schema would be a wrong measurement. Update neurarch, or open an issue with the report's guidellm_version (${text(meta.guidellm_version) ?? 'not stated'}).` };
  }
  const benches = Array.isArray(r.benchmarks) ? r.benchmarks.map(obj).filter((b): b is Obj => !!b) : [];
  if (!benches.length) return { error: 'The report holds no benchmarks: GuideLLM wrote it before any run finished, so there is nothing measured to record.' };

  const notes: string[] = [];
  const servers: Launch[] = [];
  const errors = new Set<string>();
  let infoCollectors = 0;
  const runs = benches.map((b) => {
    const cols = Array.isArray(b.collectors) ? b.collectors.map(obj).filter((c): c is Obj => !!c) : [];
    for (const c of cols.filter((c) => c.kind === 'vllm_server_info')) {
      infoCollectors++;
      const cfg = obj(c.vllm_config);
      if (cfg) servers.push(launchFrom(cfg));
      else errors.add(text(c.error) ?? 'no vllm_config');
    }
    const prom = cols.filter((c) => c.kind === 'prometheus' && !c.error);
    const m = obj(b.metrics) ?? {};
    const totals = obj(m.request_totals) ?? {};
    const strategy = obj(at(b, 'config', 'strategy')) ?? {};
    const start = num(at(b, 'scheduler_metrics', 'measure_start_time'));
    const end = num(at(b, 'scheduler_metrics', 'measure_end_time'));
    return {
      strategy: text(strategy.type_),
      rate: num(strategy.rate) ?? num(strategy.streams) ?? null,
      duration_s: round(num(b.duration) ?? (start != null && end != null && end >= start ? end - start : null)),
      requests: { successful: num(totals.successful) ?? 0, errored: num(totals.errored) ?? 0, incomplete: num(totals.incomplete) ?? 0 },
      requests_per_second: round(num(at(m, 'requests_per_second', 'successful', 'mean'))),
      output_tokens_per_second: round(num(at(m, 'output_tokens_per_second', 'successful', 'mean'))),
      ttft_ms: dist(m.time_to_first_token_ms),
      itl_ms: dist(m.inter_token_latency_ms),
      preemptions: sumOf(prom.flatMap((c) => series(c, 'counters', 'vllm:num_preemptions').map((s) => num(s.increase)))),
      kv_cache_usage_max: round(maxOf(prom.flatMap((c) => [...series(c, 'gauges', 'vllm:kv_cache_usage_perc'), ...series(c, 'gauges', 'vllm:gpu_cache_usage_perc')].map((s) => num(at(s, 'summary', 'max')))))),
      // dcgm-exporter reports framebuffer used in MiB.
      fb_used_mib: maxOf(prom.flatMap((c) => series(c, 'gauges', 'DCGM_FI_DEV_FB_USED').map((s) => num(at(s, 'summary', 'max'))))),
    };
  });

  // Every server configuration in the report must name the same launch, or the numbers belong to none.
  let launch: Launch | null = servers[0] ?? null;
  for (const s of servers.slice(1)) {
    const diff = IDENTITY.filter((k) => s[k] !== launch![k]);
    if (diff.length) {
      return { error: `The report read more than one server configuration and they disagree on ${diff.join(', ')} (${diff.map((k) => `${JSON.stringify(launch![k])} and ${JSON.stringify(s[k])}`).join('; ')}). One report measured more than one launch, so its numbers cannot be assigned to any one of them. Benchmark each launch with its own report.` };
    }
    if (s.kv_blocks !== launch!.kv_blocks) launch = { ...launch!, kv_blocks: null };
  }
  let serverConfig: string;
  if (launch) serverConfig = 'read';
  else if (infoCollectors) { serverConfig = `collector error: ${[...errors].join(', ')}`.slice(0, 200); notes.push(`The vllm_server_info collector ran but read no configuration (${[...errors].join(', ')}), so the launch is known only by the model the client asked for, and this outcome cannot be joined to a prediction.`); }
  else { serverConfig = 'not collected'; notes.push('The report has no vllm_server_info collector, so the server\'s commit, tp, pp and max-model-len are unknown and this outcome cannot be joined to a prediction. Rerun GuideLLM with --collector kind=vllm_server_info,url=http://<server>/server_info.'); }

  const backendModel = text(at(r, 'config', 'spec', 'backend', 'model')) ?? text(at(benches[0], 'config', 'backend', 'model'));
  const model = launch?.model ?? backendModel;
  if (!model) return { error: 'The report names no model: no vllm_server_info configuration and no backend model. Nothing was recorded, because a measurement of an unnamed model joins to nothing.' };
  if (launch && !launch.revision) notes.push(`The server reported no revision for ${model}: it loaded whatever the default branch pointed to, so this outcome is recorded but not joined to a prediction.`);
  if (launch && launch.kv_blocks == null) notes.push('The server reported no KV block count (or replicas disagreed), so KV capacity is not compared.');

  const sum = (k: 'successful' | 'errored' | 'incomplete') => runs.reduce((n, x) => n + x.requests[k], 0);
  const requests = { successful: sum('successful'), errored: sum('errored'), incomplete: sum('incomplete') };
  const all = requests.successful + requests.errored + requests.incomplete;
  if (requests.errored) notes.push(`${requests.errored} request${requests.errored === 1 ? '' : 's'} errored. GuideLLM does not say why: a server out of memory and a client timeout both count.`);
  const fb = maxOf(runs.map((x) => x.fb_used_mib));

  const body = {
    workload: opts.workload?.name ? { namespace: opts.workload.namespace ?? 'default', name: opts.workload.name, kind: opts.workload.kind ?? null } : null,
    // GuideLLM reports requests, not the server's exit: a run with no successful request is the one thing it can call a failure.
    result: requests.successful > 0 ? 'completed' : 'failed',
    measured: { peak_gb: fb == null ? null : round((fb * 1024 * 1024) / 1e9), kv_tokens: null, max_concurrency: null, kv_blocks: launch?.kv_blocks ?? null },
    source: `guidellm ${text(meta.guidellm_version) ?? 'version not stated'}`,
    launch: {
      model,
      revision: launch?.revision ?? null,
      engine: launch ? 'vllm' : null,
      engine_version: opts.engineVersion ?? null,
      tp: launch?.tp ?? null, pp: launch?.pp ?? null, dp: launch?.dp ?? null,
      max_model_len: launch?.max_model_len ?? null,
      dtype: launch?.dtype ?? null, quantization: launch?.quantization ?? null, kv_cache_dtype: launch?.kv_cache_dtype ?? null,
      gpu_memory_utilization: launch?.gpu_memory_utilization ?? null, block_size: launch?.block_size ?? null, max_num_seqs: launch?.max_num_seqs ?? null,
      gpu: opts.gpu ?? null,
      file: opts.file ?? null,
    },
    benchmark: {
      tool: 'guidellm',
      tool_version: text(meta.guidellm_version),
      report_version: version,
      server_config: serverConfig,
      requests,
      error_rate: all ? round(requests.errored / all, 4) : null,
      peak_output_tokens_per_second: maxOf(runs.map((x) => x.output_tokens_per_second)),
      preemptions: sumOf(runs.map((x) => x.preemptions)),
      kv_cache_usage_max: maxOf(runs.map((x) => x.kv_cache_usage_max)),
      runs: runs.map(({ fb_used_mib: _fb, ...x }) => x),
    },
  };
  return { body, notes };
}
