/**
 * `neurarch watch [paths...]`: what changed upstream since each pinned model,
 * as a scheduled alert. Model discovery is the scan's (scanModelRefs through
 * policy.bundle.mjs); the events come from neurarch.com/changes/index.json,
 * neurarch.com/retirements/index.json and the Hub's main, graded by
 * src/utils/policy/upstreamWatch.ts. With --github-issue, one issue per model,
 * found again on the next run by a marker in its body and updated in place.
 *
 * Network: huggingface.co, www.neurarch.com and (with --github-issue and a
 * token) the GitHub API. Only public model ids leave the machine, plus the
 * issue text to the repository's own GitHub.
 */
import { readFileSync, statSync } from 'node:fs';
import { relative, resolve, sep } from 'node:path';
import { walk } from './scan.mjs';

/** The day the daily tracker first ran (data/model-changes/runs.jsonl, first row). Before it, rows come from Hub git history. */
export const RECORD_STARTS_ON = '2026-10-18';

const posix = (p) => p.split(sep).join('/');

const HELP = `neurarch watch: what changed upstream since the models your code pins

  npx neurarch watch [paths...] [--json] [--since YYYY-MM-DD] [--github-issue] [--fail-on kinds]

Finds the Hugging Face models your code pulls (the same reader as scan), and
for each one pinned to a commit lists what the change record at
neurarch.com/changes holds for it after that commit's date:

  chat-template        the template changed and renders a different prompt,
                       or changed and was not rendered
  weights              the weight files' hashes moved
  structural, tokenizer, generation-defaults
                       config, tokenizer or generation_config keys changed
  erased-commit        a head the daily record saw is no longer on main
  licence              the card's licence, the LICENSE file or gating changed
  remote-code          the Python the loader runs from the repo changed
  repository           the owner changed, or the repository stopped answering
  retirement           a host dated the model for removal
  new-commit           main is at a commit newer than your pin

A format-only re-save, a metadata key and a template edit that renders the
same prompt are not listed. Each event has its date, what changed, the
record's link, and the files that pin the model.

The daily record starts on ${RECORD_STARTS_ON}. Earlier rows come from each
model's Hub git history where the Hub still has it, so a commit erased before
then is not in the record.

  --since D       count events after D instead of after the pinned commit
                  (also lists events for unpinned references)
  --github-issue  open or update one issue per model with events, titled
                  "Upstream change: <model> (<kinds>)". Needs GITHUB_TOKEN and
                  GITHUB_REPOSITORY (set inside GitHub Actions); without them
                  it prints what it would post. Issues are found again by the
                  marker <!-- neurarch-watch:<model> --> and never closed.
  --fail-on K     exit 1 when an event of one of these kinds is found
                  (comma-separated, e.g. chat-template,weights,erased-commit)

Exit 0 after a completed comparison, whatever it found (it is an alert, not a
gate). Exit 1 when the change record could not be read (nothing was
compared), when the GitHub API refused a write, or on --fail-on. Exit 2 on a
usage error.
`;

const readSource = async (src, f) => {
  if (!/^https?:/.test(src)) { try { return JSON.parse(readFileSync(src, 'utf8')); } catch { return null; } }
  try {
    const r = await f(src, { signal: AbortSignal.timeout(30_000) });
    return r.ok ? await r.json() : null;
  } catch { return null; }
};

const SEV_KIND = new Set(['chat-template', 'weights', 'erased-commit', 'remote-code', 'licence', 'repository']);

export async function watchCommand(args, deps = {}) {
  const f = deps.fetch ?? globalThis.fetch;
  const env = deps.env ?? process.env;
  const out = deps.out ?? process.stdout;
  const err = deps.err ?? process.stderr;
  const root = deps.cwd ?? process.cwd();
  const tty = !deps.out && process.stdout.isTTY && !env.NO_COLOR;
  const c = (code, s) => (tty ? `\x1b[${code}m${s}\x1b[0m` : String(s));
  const L = await import('../policy.bundle.mjs');
  const FEED = env.NEURARCH_CHANGES_URL || 'https://www.neurarch.com/changes/index.json';
  const RETIREMENTS = env.NEURARCH_RETIREMENTS_URL || 'https://www.neurarch.com/retirements/index.json';

  const o = { paths: [], failOn: [] };
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === '-h' || a === '--help') { out.write(HELP); return 0; }
    if (a === '--json') o.json = true;
    else if (a === '--github-issue') o.issue = true;
    else if (a === '--since' || a.startsWith('--since=')) {
      const v = a.includes('=') ? a.slice(8) : args[++i];
      if (!v || !/^\d{4}-\d{2}-\d{2}/.test(v) || Number.isNaN(Date.parse(v))) { err.write('neurarch watch: --since needs a date, YYYY-MM-DD\n'); return 2; }
      o.since = v;
    } else if (a === '--fail-on' || a.startsWith('--fail-on=')) {
      const v = a.includes('=') ? a.slice(10) : args[++i];
      const p = L.parseFailOn(v ?? '');
      if ('error' in p) { err.write(`neurarch watch: ${p.error}\n`); return 2; }
      o.failOn = p.kinds;
    } else if (a.startsWith('-')) { err.write(`neurarch watch: unknown flag ${a} (--help)\n`); return 2; }
    else o.paths.push(a);
  }
  if (!o.paths.length) o.paths.push('.');

  // ── discovery: the scan's reader ──
  const refs = [];
  let files = 0;
  for (const p of o.paths) {
    const abs = resolve(root, p);
    try { statSync(abs); } catch { err.write(`neurarch watch: ${p}: no such file or directory\n`); return 2; }
    for (const file of walk(abs, (x) => L.refFileKind(posix(x)))) {
      let text;
      try { text = readFileSync(file, 'utf8'); } catch { continue; }
      files++;
      const rel = posix(relative(root, file)) || posix(file);
      for (const h of L.scanModelRefs(rel, text)) if (h.repoType === 'model' && h.repo.includes('/')) refs.push(h);
    }
  }
  const models = new Map();
  for (const h of refs) {
    if (!models.has(h.repo)) models.set(h.repo, { id: h.repo, pins: new Map(), unpinned: [] });
    const m = models.get(h.repo);
    const site = `${h.path}:${h.line}`;
    if (h.pinned && h.revision) {
      if (!m.pins.has(h.revision)) m.pins.set(h.revision, []);
      if (!m.pins.get(h.revision).includes(site)) m.pins.get(h.revision).push(site);
    } else if (!m.unpinned.includes(site)) m.unpinned.push(site);
  }

  // ── the record ──
  const [feed, retire] = await Promise.all([readSource(FEED, f), readSource(RETIREMENTS, f)]);
  if (models.size && !feed?.changes) {
    err.write(`neurarch watch: the change record could not be read (${FEED}); nothing was compared.\n`);
    if (o.json) out.write(JSON.stringify({ files, record: null, models: [] }, null, 2) + '\n');
    return 1;
  }
  const record = { changes: feed?.changes ?? [], lanes: feed?.lanes ?? [], observations: feed && 'observations' in feed ? feed.observations : undefined };
  const hfHeaders = env.HF_TOKEN ? { Authorization: `Bearer ${env.HF_TOKEN}` } : {};
  const hub = async (id, rev) => readSource(`https://huggingface.co/api/models/${id}/revision/${encodeURIComponent(rev)}`, (u, init) => f(u, { ...init, headers: hfHeaders }));

  const today = (deps.today ?? new Date().toISOString()).slice(0, 10);
  const results = [];
  for (const m of [...models.values()].sort((a, b) => a.id.localeCompare(b.id))) {
    const main = m.pins.size || o.since ? await hub(m.id, 'main') : null;
    const pins = [];
    for (const [pinned, sites] of m.pins) {
      const at = await hub(m.id, pinned);
      const res = L.watchEvents({ id: m.id, pinned, pinnedDate: at?.lastModified, since: o.since, main: main ? { sha: main.sha, lastModified: main.lastModified } : null, record, retirements: retire?.rows ?? [], today });
      pins.push({ pinned, sites, cut: res.cut, notes: res.notes, events: res.events });
    }
    let floating = null;
    if (m.unpinned.length && o.since) {
      const res = L.watchEvents({ id: m.id, since: o.since, main: null, record, retirements: retire?.rows ?? [], today });
      floating = { sites: m.unpinned, events: res.events };
    }
    const events = L.mergeEvents([...pins.map((p) => p.events.map((e) => ({ ...e, pins: [p.pinned] }))), ...(floating ? [floating.events] : [])]);
    // Each event names the files that pin the model at a commit the event postdates.
    for (const e of events) e.files = pins.filter((p) => p.events.some((x) => x.key === e.key)).flatMap((p) => p.sites).concat(floating?.events.some((x) => x.key === e.key) ? floating.sites : []);
    results.push({ id: m.id, tracked: record.changes.some((x) => x.id === m.id), mainSha: main?.sha ?? null, pins: pins.map(({ events: _e, ...p }) => p), unpinnedSites: m.unpinned, events });
  }

  // ── the issues ──
  let issues = null;
  let issueFailed = false;
  if (o.issue) {
    const token = env.GITHUB_TOKEN;
    const repo = env.GITHUB_REPOSITORY;
    const api = (env.GITHUB_API_URL || 'https://api.github.com').replace(/\/$/, '');
    const dry = !token || !repo;
    const gh = async (method, path, body) => {
      const r = await f(`${api}${path}`, { method, headers: { Authorization: `Bearer ${token}`, Accept: 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'neurarch-watch', ...(body ? { 'Content-Type': 'application/json' } : {}) }, ...(body ? { body: JSON.stringify(body) } : {}), signal: AbortSignal.timeout(30_000) });
      const text = await r.text();
      if (!r.ok) throw new Error(`${method} ${path}: HTTP ${r.status} ${text.slice(0, 200)}`);
      return text ? JSON.parse(text) : null;
    };
    issues = [];
    const withEvents = results.filter((r) => r.events.length);
    let existing = [];
    if (!dry && withEvents.length) {
      try {
        // Labelled issues first (all states); then open issues, in case the label was dropped on create.
        const seen = new Map();
        for (const q of [`labels=${L.WATCH_LABEL}&state=all`, 'state=open']) {
          for (let page = 1; page <= 10; page++) {
            const rows = await gh('GET', `/repos/${repo}/issues?${q}&per_page=100&page=${page}`);
            for (const i of rows ?? []) if (!i.pull_request) seen.set(i.number, i);
            if (!rows || rows.length < 100) break;
          }
        }
        existing = [...seen.values()];
      } catch (e) {
        err.write(`neurarch watch: could not list issues in ${repo}: ${e.message}\n`);
        issueFailed = true;
      }
    }
    for (const r of withEvents) {
      const sites = r.pins.flatMap((p) => p.sites.map((s) => ({ site: s, pinned: p.pinned })));
      const title = L.watchIssueTitle(r.id, r.events);
      const body = L.watchIssueBody(r.id, r.events, sites, { url: FEED, startsOn: RECORD_STARTS_ON });
      if (dry) { issues.push({ model: r.id, action: 'dry-run', title, body }); continue; }
      if (issueFailed) continue;
      const plan = L.planIssue(existing, r.id, title, body);
      try {
        if (plan.action === 'create') {
          const made = await gh('POST', `/repos/${repo}/issues`, { title, body, labels: [L.WATCH_LABEL] });
          issues.push({ model: r.id, action: 'created', number: made?.number, url: made?.html_url, ...(plan.closed ? { previous: plan.closed } : {}) });
        } else if (plan.action === 'update') {
          const upd = await gh('PATCH', `/repos/${repo}/issues/${plan.number}`, { title, body });
          issues.push({ model: r.id, action: 'updated', number: plan.number, url: upd?.html_url });
        } else issues.push({ model: r.id, action: 'unchanged', number: plan.number });
      } catch (e) {
        err.write(`neurarch watch: ${r.id}: ${e.message}\n`);
        issueFailed = true;
      }
    }
    if (dry && withEvents.length) issues.dryRun = !token ? 'GITHUB_TOKEN is not set' : 'GITHUB_REPOSITORY is not set';
  }

  const all = results.flatMap((r) => r.events);
  const code = issueFailed ? 1 : L.watchExitCode(all, o.failOn);

  if (o.json) {
    out.write(JSON.stringify({ files, record: { url: FEED, dailySince: RECORD_STARTS_ON, observations: record.observations !== undefined }, retirementRecord: retire ? RETIREMENTS : null, since: o.since ?? null, models: results, ...(issues ? { issues, ...(issues.dryRun ? { issuesDryRun: issues.dryRun } : {}) } : {}) }, null, 2) + '\n');
    return code;
  }

  const pinned = results.filter((r) => r.pins.length).length;
  out.write(`\n  ${c('1', 'neurarch watch')}  ${files} file${files === 1 ? '' : 's'} read, ${results.length} model${results.length === 1 ? '' : 's'} (${pinned} pinned), ${all.length} upstream event${all.length === 1 ? '' : 's'}\n`);
  out.write(`  ${c('2', `record: ${FEED} (daily since ${RECORD_STARTS_ON}; earlier rows from Hub git history)`)}\n`);
  if (!retire) out.write(`  ${c('33', 'host retirement record unavailable')} (${RETIREMENTS}); retirement dates are not listed\n`);
  for (const r of results) {
    const head = r.pins.length ? r.pins.map((p) => p.pinned.slice(0, 12)).join(', ') : null;
    out.write(`\n  ${c('1', r.id)}${head ? ` @ ${head}` : c('33', ' (not pinned)')}${r.tracked ? '' : c('2', '  not in the tracked set; only the Hub\'s main and host dates are compared')}\n`);
    for (const p of r.pins) {
      out.write(`  ${c('2', `pinned at ${p.sites.slice(0, 4).join(', ')}${p.sites.length > 4 ? ` +${p.sites.length - 4}` : ''}${p.cut ? `; events after ${p.cut.slice(0, 10)}` : ''}`)}\n`);
      for (const n of p.notes) out.write(`  ${c('33', n)}\n`);
    }
    if (r.unpinnedSites.length) out.write(`  ${c('33', `not pinned at ${r.unpinnedSites.slice(0, 4).join(', ')}${r.unpinnedSites.length > 4 ? ` +${r.unpinnedSites.length - 4}` : ''}: watch needs a pin to compare against (npx neurarch pin-check prints the revision to add)`)}\n`);
    for (const e of r.events) {
      out.write(`    ${e.date.slice(0, 10)}  ${c(SEV_KIND.has(e.kind) ? '31' : '33', e.kinds.join(', ').padEnd(20))} ${e.what}\n`);
      out.write(`    ${' '.repeat(12)}${c('2', e.source)}\n`);
    }
  }
  if (issues) {
    if (issues.dryRun) out.write(`\n  ${c('1', '--github-issue')}  dry run (${issues.dryRun}); would post:\n`);
    else out.write(`\n  ${c('1', '--github-issue')}  ${issues.length} issue${issues.length === 1 ? '' : 's'}\n`);
    for (const i of issues) {
      if (i.action === 'dry-run') {
        out.write(`\n    title: ${i.title}\n`);
        for (const line of i.body.trimEnd().split('\n')) out.write(`    | ${line}\n`);
      } else out.write(`    ${i.action.padEnd(9)} #${i.number ?? '?'}  ${i.model}${i.url ? `  ${i.url}` : ''}\n`);
    }
    if (!issues.length) out.write('    nothing to post: no pinned model has an upstream event\n');
  }
  out.write('\n');
  return code;
}
