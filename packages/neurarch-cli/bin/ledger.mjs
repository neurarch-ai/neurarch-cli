/**
 * neurarch ledger export: the admission record as files someone else reads.
 * neurarch ledger live: what is live, per repository and model.
 * neurarch ledger outcome: a benchmark report appended as the MEASURED side.
 *
 * Reads the hosted record (GET https://www.neurarch.com/api/v1/ledger with
 * NEURARCH_API_KEY), a self-hosted verifier's (--url, NEURARCH_SELFHOST_TOKEN),
 * or a local file `neurarch gate --ledger <file>` appended to (--from), keeps
 * the rows in the date range, and writes them as CSV or JSON, or as an audit
 * pack: records.json, records.csv and a README that counts them. The cells are
 * read from the rows as they were written; nothing is recomputed.
 *
 * Network: only the --url (default www.neurarch.com) when --from is not given.
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const DEFAULT_URL = 'https://www.neurarch.com/api/v1/ledger';

const HELP = `neurarch ledger export: the admission record as CSV, JSON or an audit pack
(and neurarch ledger live: what is live, per repository and model; ledger live --help)
(and neurarch ledger outcome: a GuideLLM report as what was measured; ledger outcome --help)

  npx neurarch ledger export [--since YYYY-MM-DD] [--until YYYY-MM-DD]
      [--format csv | json] [--out FILE] [--audit-pack DIR]
      [--from ledger.jsonl | --url https://verifier.internal]

Reads, by default, the hosted admission record: GET ${DEFAULT_URL}
with NEURARCH_API_KEY (nrk_...), the rows \`neurarch gate --ledger
https://www.neurarch.com/api/v1/gate\` and the training hooks wrote under your
keys. --url reads a self-hosted verifier's GET /v1/ledger instead
(NEURARCH_SELFHOST_TOKEN is sent when set). --from reads a local file that
\`neurarch gate --ledger <file>\` or the verifier appended to, and sends nothing.

--since and --until are UTC days, both inclusive, both optional (default: every
record). --format csv (default) or json; --out writes to a file instead of
stdout. The CSV has one line per record:

  received_at, kind, verdict, override_by, override_reason, repo, commit, ref,
  by, run_url, models, launches, because

--audit-pack DIR writes three files into DIR: records.json (every record in the
range, as stored), records.csv, and README.md, which states the range, counts
the records by kind and the gate runs by verdict, and lists every override with
who, when and why. It is the record of each release decision with who, when and
what was checked, as the gate wrote it.

Exit 0 when written, 1 when the record could not be read, 2 on a usage error.
`;

const die = (msg, code = 2) => { process.stderr.write(`neurarch ledger: ${msg}\n`); return code; };

export async function ledgerCommand(args) {
  if (!args.length || args[0] === '-h' || args[0] === '--help') { process.stdout.write(HELP); return args.length ? 0 : 2; }
  if (args[0] === 'live') return liveCommand(args.slice(1));
  if (args[0] === 'outcome') return outcomeCommand(args.slice(1));
  if (args[0] !== 'export') return die(`unknown subcommand ${args[0]}: run \`neurarch ledger export\`, \`neurarch ledger live\` or \`neurarch ledger outcome\` (--help)`);
  const o = { format: 'csv' };
  const rest = args.slice(1);
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    const val = (name) => { const v = a.startsWith(`${name}=`) ? a.slice(name.length + 1) : (a === name ? rest[++i] : undefined); return v == null || v.startsWith('--') ? null : v; };
    const take = (name, key) => { const v = val(name); if (v == null) return `${name} needs a value`; o[key] = v; return null; };
    let err = null;
    if (a === '-h' || a === '--help') { process.stdout.write(HELP); return 0; }
    else if (a === '--since' || a.startsWith('--since=')) err = take('--since', 'since');
    else if (a === '--until' || a.startsWith('--until=')) err = take('--until', 'until');
    else if (a === '--format' || a.startsWith('--format=')) err = take('--format', 'format');
    else if (a === '--out' || a.startsWith('--out=')) err = take('--out', 'out');
    else if (a === '--audit-pack' || a.startsWith('--audit-pack=')) err = take('--audit-pack', 'pack');
    else if (a === '--from' || a.startsWith('--from=')) err = take('--from', 'from');
    else if (a === '--url' || a.startsWith('--url=')) err = take('--url', 'url');
    else err = `unknown argument ${a} (--help)`;
    if (err) return die(err);
  }
  if (o.format !== 'csv' && o.format !== 'json') return die('--format must be csv or json');
  if (o.from && o.url) return die('give --from (a local file) or --url (a verifier), not both');
  if (o.pack && o.out) return die('--audit-pack writes its own files; drop --out');

  const L = await import('../policy.bundle.mjs');
  const range = L.parseLedgerRange({ since: o.since, until: o.until });
  if (range.error) return die(range.error);

  let entries;
  let source;
  let truncated = false;
  if (o.from) {
    let text;
    try { text = readFileSync(o.from, 'utf8'); } catch (e) { return die(`cannot read ${o.from}: ${e instanceof Error ? e.message : String(e)}`, 1); }
    entries = [];
    let torn = 0;
    for (const line of text.split('\n')) {
      if (!line.trim()) continue;
      try { entries.push(JSON.parse(line)); } catch { torn++; }
    }
    if (torn) process.stderr.write(`neurarch ledger: ${torn} line${torn === 1 ? '' : 's'} of ${o.from} ${torn === 1 ? 'is' : 'are'} not JSON and ${torn === 1 ? 'was' : 'were'} skipped.\n`);
    source = o.from;
  } else {
    let url;
    try { url = new URL(o.url ?? DEFAULT_URL); } catch { return die(`--url ${o.url} is not a URL`); }
    // The apex host redirects to www and the redirect drops the Authorization header.
    if (url.hostname === 'neurarch.com') url.hostname = 'www.neurarch.com';
    const hosted = url.hostname === 'www.neurarch.com';
    // The hosted record lives under /api; a verifier answers /v1/ledger at its own base.
    if (!/\/v1\/ledger\/?$/.test(url.pathname)) url.pathname = hosted && /^\/?$/.test(url.pathname) ? '/api/v1/ledger' : `${url.pathname.replace(/\/+$/, '')}/v1/ledger`;
    const token = hosted ? process.env.NEURARCH_API_KEY : (process.env.NEURARCH_SELFHOST_TOKEN || process.env.NEURARCH_API_KEY);
    if (hosted && !token) return die('the hosted record needs an API key: set NEURARCH_API_KEY (nrk_..., from the account menu, API keys), or pass --from <ledger.jsonl> for a local file');
    if (range.since) url.searchParams.set('since', range.since);
    if (range.until) url.searchParams.set('until', range.until);
    url.searchParams.set('format', 'json');
    let body;
    try {
      const res = await fetch(url, { headers: { accept: 'application/json', ...(token ? { authorization: `Bearer ${token}` } : {}) }, signal: AbortSignal.timeout(60_000) });
      const text = await res.text();
      try { body = JSON.parse(text); } catch { body = null; }
      if (!res.ok) return die(`${url.origin}${url.pathname} answered HTTP ${res.status}${body?.error ? `: ${body.error}` : ''}`, 1);
      if (!body || !Array.isArray(body.rows)) return die(`${url.origin}${url.pathname} did not return a ledger (no rows array)`, 1);
    } catch (e) {
      return die(`could not read ${url.origin}${url.pathname}: ${e instanceof Error ? e.message : String(e)}`, 1);
    }
    entries = body.rows;
    truncated = body.truncated === true;
    source = `${url.origin}${url.pathname}`;
  }
  // Filtered here too: a self-hosted verifier from before the range parameters returns everything.
  entries = entries.filter((e) => L.inLedgerRange(e, range));
  if (truncated) process.stderr.write(`neurarch ledger: the range holds more than ${entries.length} records and the export stopped there. Export a narrower range for the rest.\n`);

  let version = '0';
  try { version = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version; } catch { /* keep 0 */ }
  const meta = { since: range.since, until: range.until, exportedAt: new Date().toISOString(), source, tool: `neurarch ${version}`, truncated };

  if (o.pack) {
    const files = L.auditPack(entries, meta);
    try {
      mkdirSync(o.pack, { recursive: true });
      for (const [name, contents] of Object.entries(files)) writeFileSync(join(o.pack, name), contents);
    } catch (e) { return die(`cannot write the audit pack to ${o.pack}: ${e instanceof Error ? e.message : String(e)}`, 1); }
    const overrides = entries.filter((e) => (e.row ?? e).override).length;
    process.stdout.write(`Audit pack: ${entries.length} record${entries.length === 1 ? '' : 's'}, ${overrides} override${overrides === 1 ? '' : 's'}, written to ${o.pack} (records.json, records.csv, README.md).\n`);
    return 0;
  }
  const out = o.format === 'csv' ? L.ledgerCsv(entries) : `${JSON.stringify(L.ledgerExportJson(entries, meta), null, 2)}\n`;
  if (o.out) {
    try { writeFileSync(o.out, out); } catch (e) { return die(`cannot write ${o.out}: ${e instanceof Error ? e.message : String(e)}`, 1); }
    process.stderr.write(`neurarch ledger: ${entries.length} record${entries.length === 1 ? '' : 's'} written to ${o.out}.\n`);
  } else process.stdout.write(out);
  return 0;
}

const LIVE_HELP = `neurarch ledger live: what is live, per repository and model

  npx neurarch ledger live [--from ledger.jsonl | --url https://verifier.internal] [--json]

One line per repository and model id: the newest gate run that let the model
through (an admit, or a refuse or review someone let through with
\`gate --override\`), with the commit the model was pinned or resolved to, the
engine and card a launch named, who ran it, when, and the CI run. A refusal
nobody overrode did not go live, so it never replaces the line before it; it is
printed under that line. Rows with no repository group under
"(no repository recorded)". The counts cover overrides and refusals in the last
30 days.

Reads, by default, the hosted admission record: GET ${DEFAULT_URL}?view=live
with NEURARCH_API_KEY. --url reads a self-hosted verifier's GET /v1/ledger
(NEURARCH_SELFHOST_TOKEN is sent when set). --from reads a local file that
\`neurarch gate --ledger <file>\` appended to, and sends nothing. --json prints
the view as JSON instead of a table.

Exit 0 when printed, 1 when the record could not be read, 2 on a usage error.
`;

async function liveCommand(rest) {
  const o = {};
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    const val = (name) => { const v = a.startsWith(`${name}=`) ? a.slice(name.length + 1) : (a === name ? rest[++i] : undefined); return v == null || v.startsWith('--') ? null : v; };
    if (a === '-h' || a === '--help') { process.stdout.write(LIVE_HELP); return 0; }
    if (a === '--json') { o.json = true; continue; }
    let key = null;
    if (a === '--from' || a.startsWith('--from=')) key = 'from';
    else if (a === '--url' || a.startsWith('--url=')) key = 'url';
    else return die(`unknown argument ${a} (ledger live --help)`);
    const v = val(`--${key}`);
    if (v == null) return die(`--${key} needs a value`);
    o[key] = v;
  }
  if (o.from && o.url) return die('give --from (a local file) or --url (a verifier), not both');
  const L = await import('../policy.bundle.mjs');
  let view;
  if (o.from) {
    let text;
    try { text = readFileSync(o.from, 'utf8'); } catch (e) { return die(`cannot read ${o.from}: ${e instanceof Error ? e.message : String(e)}`, 1); }
    const rows = [];
    let torn = 0;
    for (const line of text.split('\n')) {
      if (!line.trim()) continue;
      try { rows.push(JSON.parse(line)); } catch { torn++; }
    }
    if (torn) process.stderr.write(`neurarch ledger: ${torn} line${torn === 1 ? '' : 's'} of ${o.from} ${torn === 1 ? 'is' : 'are'} not JSON and ${torn === 1 ? 'was' : 'were'} skipped.\n`);
    view = L.whatIsLive(rows);
  } else {
    let url;
    try { url = new URL(o.url ?? DEFAULT_URL); } catch { return die(`--url ${o.url} is not a URL`); }
    // The apex host redirects to www and the redirect drops the Authorization header.
    if (url.hostname === 'neurarch.com') url.hostname = 'www.neurarch.com';
    const hosted = url.hostname === 'www.neurarch.com';
    // The hosted record lives under /api; a verifier answers /v1/ledger at its own base.
    if (!/\/v1\/ledger\/?$/.test(url.pathname)) url.pathname = hosted && /^\/?$/.test(url.pathname) ? '/api/v1/ledger' : `${url.pathname.replace(/\/+$/, '')}/v1/ledger`;
    const token = hosted ? process.env.NEURARCH_API_KEY : (process.env.NEURARCH_SELFHOST_TOKEN || process.env.NEURARCH_API_KEY);
    if (hosted && !token) return die('the hosted record needs an API key: set NEURARCH_API_KEY (nrk_..., from the account menu, API keys), or pass --from <ledger.jsonl> for a local file');
    url.searchParams.set('view', 'live');
    let body;
    try {
      const res = await fetch(url, { headers: { accept: 'application/json', ...(token ? { authorization: `Bearer ${token}` } : {}) }, signal: AbortSignal.timeout(60_000) });
      const text = await res.text();
      try { body = JSON.parse(text); } catch { body = null; }
      if (!res.ok) return die(`${url.origin}${url.pathname} answered HTTP ${res.status}${body?.error ? `: ${body.error}` : ''}`, 1);
    } catch (e) {
      return die(`could not read ${url.origin}${url.pathname}: ${e instanceof Error ? e.message : String(e)}`, 1);
    }
    if (body && Array.isArray(body.live) && body.counts) view = body;
    // A self-hosted verifier from before view=live returns its newest rows: compute the view from those, and say so.
    else if (body && Array.isArray(body.rows)) {
      process.stderr.write(`neurarch ledger: ${url.origin} does not answer view=live; the view below is computed from the ${body.rows.length} newest rows it returned.\n`);
      view = L.whatIsLive(body.rows);
    } else return die(`${url.origin}${url.pathname} did not return a ledger`, 1);
  }
  if (o.json) process.stdout.write(`${JSON.stringify(view, null, 2)}\n`);
  else {
    process.stdout.write(L.whatIsLiveText(view));
    if (view.truncated) process.stderr.write('neurarch ledger: the record holds more gate runs than one view reads; a model let through only before the newest 10000 is not shown.\n');
  }
  return 0;
}

const OUTCOME_HELP = `neurarch ledger outcome: a GuideLLM benchmark report as what was measured

  npx neurarch ledger outcome --guidellm benchmarks.json
      [--ledger ledger.jsonl | --url https://verifier.internal]
      [--workload namespace/name | --file <launch file>] [--gpu <card>]
      [--engine-version 0.x.y] [--json]

Reads the JSON report GuideLLM writes (report schema version 2) and appends one
outcome line to the admission record: the launch the server said it was running
(model, revision, tp, pp, max-model-len, KV cache blocks), read from GuideLLM's
vllm_server_info collector, and what GuideLLM measured (requests, errors,
throughput, time to first token and inter-token latency percentiles, and vLLM
preemptions and KV cache usage when a prometheus collector scraped the server).

The line is joined to the prediction for exactly that launch: an admission or a
gate run that named the same model, the same 40-character commit, vLLM, and the
same tp, pp and max-model-len. Nothing near is accepted. With no such
prediction, or more than one, the line is still written and said to be
unjoined, with the reason. --workload names the admitted workload that ran the
server and --file the launch file of a gate run, to say which one when several
match. Run GuideLLM with
  --collector kind=vllm_server_info,url=http://<server>/server_info
or the launch is only a model name and is never joined.

--gpu states the card the server ran on (the report does not say); KV blocks
are compared with the prediction only when it is stated and matches.
--engine-version states the vLLM release, for the same reason.

--ledger appends to a local file (and joins against the lines already in it).
--url posts to a self-hosted verifier's POST /v1/outcome
(NEURARCH_SELFHOST_TOKEN is sent when set), which joins against its own record;
https://www.neurarch.com/api/v1/outcome writes to the hosted record with
NEURARCH_API_KEY. With neither, the line is printed and nothing is written.

A report of an unknown schema version, or one whose server configurations name
more than one launch, is refused and nothing is written.

Exit 0 when written (joined or not), 1 when the report was refused or the line
could not be written, 2 on a usage error.
`;

const fmt = (n) => (n == null ? 'n/a' : Number(n).toLocaleString('en-US', { maximumFractionDigits: 1 }));

async function outcomeCommand(rest) {
  const o = {};
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    const val = (name) => { const v = a.startsWith(`${name}=`) ? a.slice(name.length + 1) : (a === name ? rest[++i] : undefined); return v == null || v.startsWith('--') ? null : v; };
    if (a === '-h' || a === '--help') { process.stdout.write(OUTCOME_HELP); return 0; }
    if (a === '--json') { o.json = true; continue; }
    const key = ['guidellm', 'ledger', 'url', 'workload', 'file', 'gpu', 'engine-version'].find((k) => a === `--${k}` || a.startsWith(`--${k}=`));
    if (!key) return die(`unknown argument ${a} (ledger outcome --help)`);
    const v = val(`--${key}`);
    if (v == null) return die(`--${key} needs a value`);
    o[key] = v;
  }
  if (!o.guidellm) return die('--guidellm <report.json> is required: the JSON report GuideLLM wrote (ledger outcome --help)');
  if (o.ledger && o.url) return die('give --ledger (a local file) or --url (a verifier), not both');
  if (o.workload && o.file) return die('give --workload (an admitted workload) or --file (a gate run\'s launch file), not both');
  let workload = null;
  if (o.workload) {
    const m = /^(?:([^/\s]+)\/)?([^/\s]+)$/.exec(o.workload);
    if (!m) return die('--workload is namespace/name (or a name, in the default namespace)');
    workload = { namespace: m[1] ?? 'default', name: m[2] };
  }
  let report;
  try { report = JSON.parse(readFileSync(o.guidellm, 'utf8')); } catch (e) {
    return die(`cannot read ${o.guidellm} as JSON: ${e instanceof Error ? e.message : String(e)}. Pass the .json report (GuideLLM --outputs json); a YAML or CSV report is not read.`, 1);
  }
  const L = await import('../policy.bundle.mjs');
  const read = L.guidellmOutcome(report, { workload, file: o.file ?? null, gpu: o.gpu ?? null, engineVersion: o['engine-version'] ?? null });
  if (read.error) return die(read.error, 1);

  const at = new Date().toISOString();
  let row = L.outcomeRow(read.body, at);
  if (row.error) return die(`the report read into a line the ledger refuses: ${row.error}`, 1);
  let join = null;
  let written = null;
  if (o.ledger) {
    let prior = [];
    if (existsSync(o.ledger)) {
      let text;
      try { text = readFileSync(o.ledger, 'utf8'); } catch (e) { return die(`cannot read ${o.ledger}: ${e instanceof Error ? e.message : String(e)}`, 1); }
      for (const line of text.split('\n')) { if (line.trim()) { try { prior.push(JSON.parse(line)); } catch { /* a torn line is skipped, as the verifier skips it */ } } }
    }
    join = L.benchmarkJoin(prior, row);
    try { appendFileSync(o.ledger, `${JSON.stringify(row)}\n`); } catch (e) { return die(`the line was not written to ${o.ledger}: ${e instanceof Error ? e.message : String(e)}`, 1); }
    written = `appended to ${o.ledger}`;
  } else if (o.url) {
    let url;
    try { url = new URL(o.url); } catch { return die(`--url ${o.url} is not a URL`); }
    if (url.hostname === 'neurarch.com') url.hostname = 'www.neurarch.com';
    const hosted = url.hostname === 'www.neurarch.com';
    if (!/\/v1\/outcome\/?$/.test(url.pathname)) url.pathname = hosted && /^\/?$/.test(url.pathname) ? '/api/v1/outcome' : `${url.pathname.replace(/\/+$/, '')}/v1/outcome`;
    const token = hosted ? process.env.NEURARCH_API_KEY : (process.env.NEURARCH_SELFHOST_TOKEN || process.env.NEURARCH_API_KEY);
    if (hosted && !token) return die('the hosted record needs an API key: set NEURARCH_API_KEY (nrk_..., from the account menu, API keys), or pass --ledger <file>');
    let body;
    try {
      const res = await fetch(url, { method: 'POST', headers: { 'content-type': 'application/json', accept: 'application/json', ...(token ? { authorization: `Bearer ${token}` } : {}) }, body: JSON.stringify(read.body), signal: AbortSignal.timeout(60_000) });
      const t = await res.text();
      try { body = JSON.parse(t); } catch { body = null; }
      if (!res.ok) return die(`${url.origin}${url.pathname} answered HTTP ${res.status}${body?.error ? `: ${body.error}` : ''}. The line was not written.`, 1);
    } catch (e) { return die(`could not post to ${url.origin}${url.pathname}: ${e instanceof Error ? e.message : String(e)}. The line was not written.`, 1); }
    if (body?.row) row = body.row;
    join = body?.join ?? null;
    written = `posted to ${url.origin}${url.pathname}`;
  }

  if (o.json) { process.stdout.write(`${JSON.stringify({ row, join, written: written ?? null, notes: read.notes }, null, 2)}\n`); return 0; }
  const l = row.launch;
  const b = row.benchmark;
  const out = [];
  out.push(`neurarch ledger outcome: ${b.tool} ${b.tool_version ?? ''} report, ${b.runs.length} run${b.runs.length === 1 ? '' : 's'}`.replace(/  +/g, ' '));
  out.push(`  launch    ${l.model}@${l.revision ? (l.pinned ? l.revision.slice(0, 12) : `${l.revision} (not a commit)`) : 'no revision'}${l.tp != null ? `, tp ${l.tp}, pp ${l.pp}${l.dp > 1 ? `, dp ${l.dp}` : ''}, max-model-len ${fmt(l.max_model_len)}` : ''}${l.engine ? `, ${l.engine}${l.engine_version ? ` ${l.engine_version}` : ''}` : ''}${l.gpu ? ` on ${l.gpu}` : ''}`);
  const worst = (k) => b.runs.reduce((m, r) => (r[k]?.p99 != null && (m == null || r[k].p99 > m) ? r[k].p99 : m), null);
  out.push(`  measured  ${fmt(b.requests.successful)} successful, ${fmt(b.requests.errored)} errored, ${fmt(b.requests.incomplete)} incomplete; peak ${fmt(b.peak_output_tokens_per_second)} output tok/s; TTFT p99 up to ${fmt(worst('ttft_ms'))} ms, ITL p99 up to ${fmt(worst('itl_ms'))} ms${row.measured.kv_blocks != null ? `; KV blocks ${fmt(row.measured.kv_blocks)} per engine` : ''}${b.preemptions != null ? `; ${fmt(b.preemptions)} preemptions` : ''}`);
  if (join?.status === 'joined') {
    const t = join.to;
    out.push(`  joined    ${t.kind} ${t.site}${t.container ? ` (${t.container})` : ''}, ${t.at}: verdict ${t.verdict ?? 'n/a'}${t.predicts_start === true ? ', predicted to start' : t.predicts_start === false ? ', predicted not to start as written' : ''}`);
    for (const c of join.comparisons) out.push(`            ${c.quantity} predicted ${fmt(c.predicted)}, measured ${fmt(c.measured)} (${c.miss >= 0 ? '+' : ''}${Math.round(c.miss * 100)}%)`);
    for (const n of join.notes) out.push(`            ${n}`);
  } else if (join) out.push(`  NOT joined  ${join.reason}`);
  else if (written) out.push('  join      the server did not say; GET /v1/ledger (summary.benchmarks) does.');
  for (const n of read.notes) out.push(`  note      ${n}`);
  out.push(written ? `  ${written}` : '  Not written: pass --ledger <file> or --url <verifier>. The line:');
  process.stdout.write(`${out.join('\n')}\n`);
  if (!written) process.stdout.write(`${JSON.stringify(row)}\n`);
  return 0;
}
