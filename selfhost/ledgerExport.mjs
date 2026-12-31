/**
 * The admission record as a file someone else reads: a date range, a CSV with
 * one line per record, a JSON file with every record as stored, and an audit
 * pack (both files plus a README that counts them).
 *
 * Pure, no imports, so one copy serves three callers: the hosted API
 * (`GET /api/v1/ledger?format=csv`, `api/account/admission?format=csv`), the
 * CLI (`neurarch ledger export`, through policy.bundle.mjs) and the
 * self-hosted verifier. Nothing here recomputes a verdict: every cell is read
 * from the row as it was written, and a cell the row does not carry is empty.
 *
 * Input rows come in two shapes and both are accepted: a stored row
 * (`{ kind, at, ... }`, what a ledger file and `GET /v1/ledger` hold), or a
 * table row (`{ received_at, kind, verdict, row }`, what the hosted table
 * returns). `received_at` is the table's column when there is one, else the
 * row's own `at`.
 */

export const LEDGER_CSV_COLUMNS = ['received_at', 'kind', 'verdict', 'override_by', 'override_reason', 'repo', 'commit', 'ref', 'by', 'run_url', 'models', 'launches', 'because'];

/** The most rows one export returns. A range with more says it was cut, in `truncated`. */
export const LEDGER_EXPORT_CAP = 10000;

const DAY = /^\d{4}-\d{2}-\d{2}$/;
const validDay = (d) => DAY.test(d) && !Number.isNaN(Date.parse(`${d}T00:00:00.000Z`)) && new Date(`${d}T00:00:00.000Z`).toISOString().slice(0, 10) === d;

/**
 * `since` and `until` as UTC days, both inclusive, either optional. Returns the
 * half-open interval in ISO time (`from` inclusive, `before` exclusive), or an
 * error a caller can print as it is.
 */
export function parseLedgerRange({ since, until } = {}) {
  const s = since == null || since === '' ? null : String(since);
  const u = until == null || until === '' ? null : String(until);
  if (s != null && !validDay(s)) return { error: `since must be a date as YYYY-MM-DD (got ${s.slice(0, 40)}).` };
  if (u != null && !validDay(u)) return { error: `until must be a date as YYYY-MM-DD (got ${u.slice(0, 40)}).` };
  if (s != null && u != null && s > u) return { error: `since (${s}) is after until (${u}).` };
  const before = u == null ? null : new Date(Date.parse(`${u}T00:00:00.000Z`) + 86400000).toISOString();
  return { since: s, until: u, from: s == null ? null : `${s}T00:00:00.000Z`, before };
}

const entryOf = (e) => {
  if (e && typeof e === 'object' && e.row && typeof e.row === 'object' && !Array.isArray(e.row)) {
    return { receivedAt: typeof e.received_at === 'string' ? e.received_at : (typeof e.row.at === 'string' ? e.row.at : null), row: e.row };
  }
  const row = e && typeof e === 'object' ? e : {};
  return { receivedAt: typeof row.at === 'string' ? row.at : null, row };
};

/** Whether a record falls in a parsed range. A record with no time is kept only when the range is open. */
export function inLedgerRange(entry, range) {
  const { receivedAt } = entryOf(entry);
  if (!range || (range.from == null && range.before == null)) return true;
  const t = Date.parse(receivedAt ?? '');
  if (Number.isNaN(t)) return false;
  if (range.from != null && t < Date.parse(range.from)) return false;
  if (range.before != null && t >= Date.parse(range.before)) return false;
  return true;
}

const s = (v) => (v == null ? '' : String(v));
const join = (xs) => xs.filter((x) => x != null && x !== '').join('; ');

/** One record as the CSV's columns, read from the row as written. */
export function ledgerCsvRecord(entry) {
  const { receivedAt, row } = entryOf(entry);
  const kind = s(row.kind ?? entry?.kind);
  const sub = row.subject && typeof row.subject === 'object' ? row.subject : {};
  const ov = row.override && typeof row.override === 'object' ? row.override : null;
  const out = Object.fromEntries(LEDGER_CSV_COLUMNS.map((c) => [c, '']));
  out.received_at = s(receivedAt);
  out.kind = kind;
  out.verdict = s(row.verdict ?? row.decision ?? row.result ?? entry?.verdict);
  out.override_by = s(ov?.by);
  // A gate override carries a reason; a skip annotation carries only how it was skipped.
  out.override_reason = s(ov?.reason ?? ov?.how);
  if (kind === 'gate') {
    out.repo = s(sub.repo);
    out.commit = s(sub.commit);
    out.ref = s(sub.ref);
    out.by = s(sub.by);
    out.run_url = s(sub.run_url);
    out.models = join((Array.isArray(row.models) ? row.models : []).map((m) => (m?.id ? `${m.id}@${m.pinned ?? 'unpinned'}` : null)));
    out.launches = join((Array.isArray(row.launches) ? row.launches : []).map((l) => {
      if (!l || typeof l !== 'object') return null;
      const engine = l.engine_version ? (String(l.engine_version).toLowerCase().startsWith(String(l.engine ?? '').toLowerCase()) ? l.engine_version : `${l.engine ?? ''} ${l.engine_version}`) : s(l.engine);
      return `${l.file ?? ''}: ${engine} on ${l.card ? `${l.gpus ?? 1} x ${l.card}` : 'no card'}`.trim();
    }));
    out.because = join(Array.isArray(row.because) ? row.because : []);
  } else if (kind === 'submit') {
    out.models = s(row.model);
    out.launches = join((Array.isArray(row.requests) ? row.requests : []).map((r) => (r?.card ? `${r.count ?? 1} x ${r.card}: ${r.action ?? ''}${r.rule ? ` (${r.rule})` : ''}` : null)));
    out.because = s(row.not_judged);
  } else if (kind === 'admission') {
    out.models = join((Array.isArray(row.containers) ? row.containers : []).map((c) => (c?.model ? `${c.model}@${c.pinned ? c.revision : 'unpinned'}` : null)));
    out.launches = row.workload ? `${row.workload.namespace ?? 'default'}/${row.workload.kind ?? ''}/${row.workload.name ?? ''}` : '';
    out.because = join(Array.isArray(row.rules) ? row.rules : []);
  } else if (kind === 'outcome') {
    out.launches = row.workload ? `${row.workload.namespace ?? 'default'}/${row.workload.name ?? ''}` : '';
    // A benchmark of a launch: the model at the revision the server reported, and what measured it.
    if (row.launch?.model) out.models = s(`${row.launch.model}@${row.launch.pinned ? row.launch.revision : 'unpinned'}`);
    if (row.benchmark) out.because = s(`${row.source ?? row.benchmark.tool}: ${row.benchmark.requests?.successful ?? 0} successful, ${row.benchmark.requests?.errored ?? 0} errored`);
  }
  return out;
}

/**
 * One CSV cell. Quoted when it holds a comma, a quote or a line break; a cell
 * that a spreadsheet would run as a formula (starting with =, +, -, @, tab or
 * carriage return) is prefixed with a single quote, the OWASP rule for CSV
 * written from values someone else supplied (a repository name, an override reason).
 */
export function csvCell(v) {
  let x = s(v);
  if (/^[=+\-@\t\r]/.test(x)) x = `'${x}`;
  return /[",\r\n]/.test(x) ? `"${x.replace(/"/g, '""')}"` : x;
}

/** The CSV, header first, one line per record, in the order given. */
export function ledgerCsv(entries) {
  const lines = [LEDGER_CSV_COLUMNS.join(',')];
  for (const e of entries ?? []) {
    const r = ledgerCsvRecord(e);
    lines.push(LEDGER_CSV_COLUMNS.map((c) => csvCell(r[c])).join(','));
  }
  return `${lines.join('\r\n')}\r\n`;
}

/** The JSON export: every record as stored, with the range it was asked for and whether the cap cut it. */
export function ledgerExportJson(entries, { since = null, until = null, exportedAt, source = null, truncated = false } = {}) {
  const rows = (entries ?? []).map((e) => entryOf(e).row);
  return { exported_at: exportedAt ?? null, source, range: { since, until }, count: rows.length, truncated: !!truncated, rows };
}

const oneLine = (x) => s(x).replace(/\s+/g, ' ').trim();

/**
 * What an audit pack's README says: the range, how many records of each kind,
 * gate runs by verdict, and every override with who, when and why. Counts are
 * of the rows in the pack, nothing else.
 */
export function auditPackReadme(entries, { since = null, until = null, exportedAt, source = null, tool = 'neurarch', truncated = false } = {}) {
  const list = (entries ?? []).map(entryOf);
  const times = list.map((e) => e.receivedAt).filter(Boolean).sort();
  const byKind = {};
  for (const e of list) byKind[e.row.kind ?? 'unknown'] = (byKind[e.row.kind ?? 'unknown'] ?? 0) + 1;
  const gates = list.filter((e) => e.row.kind === 'gate');
  const verdicts = ['admit', 'review', 'refuse'].map((v) => {
    const runs = gates.filter((g) => g.row.verdict === v);
    return { v, runs: runs.length, overridden: runs.filter((g) => g.row.override).length };
  });
  const overrides = list.filter((e) => e.row.override && typeof e.row.override === 'object');
  const L = [];
  L.push('# Admission record export', '');
  L.push(`Range: ${since ?? 'the first record'} to ${until ?? 'the last record'} (UTC days, both inclusive).`);
  if (source) L.push(`Source: ${source}.`);
  L.push(`Exported: ${exportedAt ?? 'time not recorded'}, by ${tool}.`);
  L.push(`Records: ${list.length}${times.length ? `, received from ${times[0]} to ${times[times.length - 1]}` : ''}.`);
  if (truncated) L.push(`The range held more records than one export returns; this pack has the first ${list.length}. Export a narrower range for the rest.`);
  L.push('');
  L.push('This is the record of each release decision as the gate wrote it: who, when, and what was checked. Nothing in it is recomputed here.', '');
  L.push('## Records by kind', '');
  if (!list.length) L.push('No records in this range.');
  for (const [k, n] of Object.entries(byKind).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) L.push(`- ${k}: ${n}`);
  L.push('', '## Gate runs by verdict', '');
  L.push('| verdict | runs | of which overridden |', '| --- | --- | --- |');
  for (const x of verdicts) L.push(`| ${x.v} | ${x.runs} | ${x.overridden} |`);
  L.push('', 'An overridden run keeps the verdict the gate gave it. The override records who let it through anyway and why.', '');
  L.push('## Overrides', '');
  if (!overrides.length) L.push('None in this range.');
  for (const e of overrides) {
    const r = e.row;
    const o = r.override;
    const sub = r.subject ?? {};
    const where = r.kind === 'gate'
      ? `${sub.repo ?? 'no repository recorded'}${sub.commit ? `@${String(sub.commit).slice(0, 12)}` : ''}${sub.ref ? ` (${sub.ref})` : ''}`
      : r.kind === 'submit' ? `${r.source ?? 'submit'}${r.cluster ? ` ${r.cluster}` : ''}: ${r.model ?? 'model not named'}`
        : r.workload ? `${r.workload.namespace ?? 'default'}/${r.workload.name ?? ''}` : r.kind;
    const verdict = r.verdict ?? r.decision ?? 'not recorded';
    const why = o.reason ? oneLine(o.reason) : o.how ? oneLine(o.how) : 'no reason recorded';
    const because = Array.isArray(r.because) && r.because.length ? ` (${r.because.map(oneLine).join('; ')})` : '';
    L.push(`- ${o.at ?? e.receivedAt ?? 'time not recorded'}: ${r.kind} on ${oneLine(where)}, verdict ${verdict}${because}. Overridden by ${o.by ? oneLine(o.by) : 'nobody recorded'}: ${why}.${sub.run_url ? ` Run: ${sub.run_url}` : ''}`);
  }
  L.push('', '## Files', '');
  L.push('- `records.json`: every record in the range, as stored, with the range and the export time.');
  L.push(`- \`records.csv\`: one line per record, columns ${LEDGER_CSV_COLUMNS.join(', ')}. For a submit, \`launches\` lists the GPU requests; for an admission or an outcome it names the workload. A cell that starts with = + - or @ is prefixed with a single quote so a spreadsheet shows it as text.`);
  L.push('- Line format: https://www.neurarch.com/schema/admission-ledger-v1.json', '');
  return L.join('\n');
}

/** The three files of an audit pack, as name to contents. */
export function auditPack(entries, meta = {}) {
  return {
    'records.json': `${JSON.stringify(ledgerExportJson(entries, meta), null, 2)}\n`,
    'records.csv': ledgerCsv(entries),
    'README.md': auditPackReadme(entries, meta),
  };
}
