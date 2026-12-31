/**
 * "Where you stand": what the public change record holds for every model a repository references,
 * since its pin or over the last 30 days. `neurarch gate` prints it after the verdict (--no-summary
 * to leave it out); `neurarch status [paths]` prints it alone. The summary is graded by
 * src/utils/policy/standing.ts; this file only reads.
 *
 * Network: one GET of the public change record (www.neurarch.com/changes/index.json), the file scan
 * already reads. No model id is in the request; every lookup happens on this machine. The Hub is read
 * by the scan. Nothing it reads can change a verdict or an exit code.
 */
import { execFile } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { RECORD_STARTS_ON } from './watch.mjs';

const SELF = fileURLToPath(new URL('./neurarch.mjs', import.meta.url));

const HELP = `neurarch status: where the models your code pulls stand, upstream

  npx neurarch status [paths...] [--json]

For every Hugging Face model the files reference (the same reader as scan),
with the file and line: whether it is pinned to a commit, and what the public
daily change record at neurarch.com/changes holds for it (chat template,
weights, config, tokenizer, licence or gating, a repository that was removed
or changed owner), with dates and a link to the model's page in the record:

  pinned      what was recorded after the pinned commit
  not pinned  what was recorded in the last 30 days, each of which reached
              every load of main

A model the record does not track, a pin it cannot place, or a record that
could not be read is printed as "not checked" with the reason, never as "no
changes". The daily record starts on ${RECORD_STARTS_ON}; earlier rows come from each
model's Hub git history.

neurarch gate prints the same summary after its verdict (--no-summary to leave
it out) and carries it under "standing" in --json and --record. It never
changes the verdict or the exit code. Exit 0, or 2 on a usage error.
`;

const readSource = async (src, f, ms) => {
  if (!/^https?:/.test(src)) { try { return { body: JSON.parse(readFileSync(src, 'utf8')) }; } catch (e) { return { error: e instanceof Error ? e.message : String(e) }; } }
  try {
    const r = await f(src, { signal: AbortSignal.timeout(ms) });
    if (!r.ok) { try { await r.body?.cancel(); } catch { /* nothing to cancel */ } return { error: `HTTP ${r.status}`, status: r.status }; }
    return { body: await r.json() };
  } catch (e) { return { error: e?.name === 'TimeoutError' ? `no answer in ${ms / 1000} s` : 'unreachable' }; }
};

/**
 * Reads the record and builds the summary for the scan's models. `models` is the scan's JSON `models`.
 * Never throws: whatever could not be read is in the result as "not checked".
 */
export async function standingFor(models, deps = {}) {
  const f = deps.fetch ?? globalThis.fetch;
  const env = deps.env ?? process.env;
  const L = deps.L ?? await import('../policy.bundle.mjs');
  const FEED = env.NEURARCH_CHANGES_URL || 'https://www.neurarch.com/changes/index.json';
  const input = models.map((m) => ({ id: m.id, hubId: m.hubId ?? null, pinned: m.pinned ?? null, mainSha: m.mainSha ?? null, pinnedDate: m.pinnedDate ?? null, sites: m.sites ?? [] }));
  const today = (deps.today ?? new Date().toISOString()).slice(0, 10);
  if (!input.length) return L.buildStanding({ models: [], record: null, recordUrl: FEED, today });
  const read = await readSource(FEED, f, 30_000);
  const feed = read.body?.changes ? read.body : null;
  const record = feed ? { changes: feed.changes, lanes: feed.lanes ?? [], observations: feed.observations ?? [], counts: feed.counts } : null;
  // Which models the record holds a history of, changed or not: a list in the record itself, read here,
  // so no model id is sent to anyone to ask.
  const presence = {};
  const held = Array.isArray(feed?.historyIds) ? new Set(feed.historyIds) : null;
  for (const id of L.idsNeedingPresence(input, record)) presence[id] = held ? (held.has(id) ? { state: 'listed' } : { state: 'absent' }) : { state: 'unknown', why: 'the published record has no list of the models it holds' };
  return L.buildStanding({ models: input, record, recordError: feed ? undefined : (read.error ?? 'no change rows in it'), recordUrl: FEED, presence, today });
}

export async function statusCommand(args) {
  const o = { paths: [] };
  for (const a of args) {
    if (a === '-h' || a === '--help') { process.stdout.write(HELP); return 0; }
    if (a === '--json') o.json = true;
    else if (a.startsWith('-')) { process.stderr.write(`neurarch status: unknown flag ${a} (--help)\n`); return 2; }
    else o.paths.push(a);
  }
  if (!o.paths.length) o.paths.push('.');
  // The scan's reader and its Hub reads (the pin's date, main), without the checks status does not print.
  const scanned = await new Promise((done) => execFile(process.execPath, [SELF, 'scan', ...o.paths, '--json', '--no-template', '--no-adapter', '--no-engine'], { maxBuffer: 256 * 1024 * 1024, env: { ...process.env, NO_COLOR: '1' } }, (err, stdout, stderr) => done({ code: err ? (typeof err.code === 'number' ? err.code : 2) : 0, stdout, stderr })));
  let scan = null;
  try { scan = JSON.parse(scanned.stdout); } catch { scan = null; }
  if (!scan) { process.stderr.write(scanned.stderr || 'neurarch status: the scan produced no result\n'); return 2; }
  const L = await import('../policy.bundle.mjs');
  const standing = await standingFor(scan.models ?? [], { L });
  if (o.json) { process.stdout.write(JSON.stringify({ files: scan.files, standing }, null, 2) + '\n'); return 0; }
  const tty = process.stdout.isTTY && !process.env.NO_COLOR;
  const c = (code, s) => (tty ? `\u001b[${code}m${s}\u001b[0m` : String(s));
  process.stdout.write(`\n  ${c('1', 'neurarch status')}  ${scan.files} file${scan.files === 1 ? '' : 's'} read\n\n${L.standingText(standing, c).join('\n')}\n\n`);
  return 0;
}
