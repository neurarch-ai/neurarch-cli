/**
 * What is live: from an admission record, the newest gate decision that let
 * each model through in each repository. One line per (repository, model id):
 * the commit the model was pinned or resolved to, the engine and card a launch
 * named for it, the verdict, the override if the change went through on
 * someone's word, who ran it, when, and the CI run.
 *
 * Pure, no imports, so one copy serves three callers, like ledgerExport.mjs:
 * the hosted API (`GET /api/v1/ledger?view=live`, `api/account/admission?view=live`),
 * the CLI (`neurarch ledger live`, through policy.bundle.mjs) and the
 * self-hosted verifier (`GET /v1/ledger?view=live`).
 *
 * "Let through" means a gate row whose verdict is admit, or one that carries an
 * override (a refuse or review someone let through with `gate --override`). A
 * refusal nobody overrode did not go live, so it never replaces the line before
 * it; it is reported next to that line as `later_not_admitted`. Nothing is
 * recomputed: every field is read from the row as written.
 *
 * Rows come in the two shapes ledgerExport.mjs accepts: a stored row, or a
 * table row `{ received_at, kind, verdict, row }`.
 */

export const NO_REPO = '(no repository recorded)';
export const LIVE_WINDOW_DAYS = 30;

const entryOf = (e) => {
  if (e && typeof e === 'object' && e.row && typeof e.row === 'object' && !Array.isArray(e.row)) {
    return { at: typeof e.received_at === 'string' ? e.received_at : (typeof e.row.at === 'string' ? e.row.at : null), row: e.row };
  }
  const row = e && typeof e === 'object' ? e : {};
  return { at: typeof row.at === 'string' ? row.at : null, row };
};

const str = (v) => (typeof v === 'string' && v.trim() ? v : null);
const time = (iso) => { const t = Date.parse(iso ?? ''); return Number.isNaN(t) ? -Infinity : t; };
const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

/** The engine as one string: "vllm 0.11.0", with the release only when the launch stated it. */
function engineOf(l) {
  const engine = str(l.engine);
  const v = str(l.engine_version);
  if (!v || l.engine_version_assumed === true) return engine;
  if (engine && v.toLowerCase().startsWith(engine.toLowerCase())) return v;
  return engine ? `${engine} ${v}` : v;
}

/**
 * Which of two decisions is newer: the later time, and on the same time the one
 * further down the input (a ledger is appended in order). Returns true when `b`
 * is newer than `a`.
 */
const newer = (a, b) => (b.t !== a.t ? b.t > a.t : b.i > a.i);

/**
 * The live view of a record. `now` (ISO time or epoch ms) fixes the 30-day
 * window, so the counts are reproducible; it defaults to the clock.
 */
export function whatIsLive(rows, { now } = {}) {
  const nowMs = now == null ? Date.now() : (typeof now === 'number' ? now : Date.parse(now));
  const windowStart = nowMs - LIVE_WINDOW_DAYS * 86400000;
  const live = new Map();
  const notAdmitted = new Map();
  let overrides30 = 0;
  let refused30 = 0;
  let gates = 0;
  (rows ?? []).forEach((e, i) => {
    const { at, row } = entryOf(e);
    if (row.kind !== 'gate') return;
    gates++;
    const t = time(at);
    const ov = row.override && typeof row.override === 'object' && !Array.isArray(row.override) ? row.override : null;
    const recent = t >= windowStart && t <= nowMs;
    if (recent && ov) overrides30++;
    if (recent && row.verdict === 'refuse' && !ov) refused30++;
    const let_through = row.verdict === 'admit' || !!ov;
    const sub = row.subject && typeof row.subject === 'object' ? row.subject : {};
    const repo = str(sub.repo);
    const launches = (Array.isArray(row.launches) ? row.launches : []).filter((l) => l && typeof l === 'object');
    for (const m of Array.isArray(row.models) ? row.models : []) {
      const id = m && typeof m === 'object' ? str(m.id) : null;
      if (!id) continue;
      const key = `${repo ?? ''}\u0000${id}`;
      const cand = { t, i, at, row, m, repo, sub, ov, launches };
      const map = let_through ? live : notAdmitted;
      const prev = map.get(key);
      if (!prev || newer(prev, cand)) map.set(key, cand);
    }
  });

  const out = [];
  for (const [key, c] of live) {
    const { m, row, sub, ov } = c;
    // The launch that names this model; the first by file when several do, so the line does not depend on order.
    const named = c.launches.filter((l) => str(l.model) === m.id).sort((a, b) => cmp(String(a.file ?? ''), String(b.file ?? '')));
    const l = named[0] ?? null;
    const later = notAdmitted.get(key);
    out.push({
      repo: c.repo ?? NO_REPO,
      repo_recorded: c.repo != null,
      model: m.id,
      commit: str(m.pinned) ?? str(m.resolved_to),
      pinned: !!str(m.pinned),
      adapter_of: str(m.adapter_of),
      repo_commit: str(sub.commit),
      ref: str(sub.ref),
      engine: l ? engineOf(l) : null,
      card: l && str(l.card) ? `${Number.isInteger(l.gpus) && l.gpus > 0 ? l.gpus : 1} x ${l.card}` : null,
      launch_file: l ? str(l.file) : null,
      verdict: row.verdict,
      override: ov ? { by: str(ov.by), reason: str(ov.reason) ?? str(ov.how), at: str(ov.at) } : null,
      by: str(sub.by),
      at: c.at,
      run_url: str(sub.run_url),
      later_not_admitted: later && newer(c, later) ? { verdict: later.row.verdict ?? null, at: later.at, run_url: str(later.sub.run_url) } : null,
    });
  }
  // Repositories by name with the unrecorded group last, then models by id.
  out.sort((a, b) => (a.repo_recorded !== b.repo_recorded ? (a.repo_recorded ? -1 : 1) : cmp(a.repo, b.repo)) || cmp(a.model, b.model));
  return {
    as_of: Number.isNaN(nowMs) ? null : new Date(nowMs).toISOString(),
    counts: {
      models_live: out.length,
      repositories: new Set(out.map((x) => x.repo)).size,
      overrides_30d: overrides30,
      refused_30d: refused30,
      gate_runs: gates,
    },
    live: out,
  };
}

/**
 * The `view` query parameter, shared by the three routes. `null` when absent (the route answers as before),
 * `'live'`, or an error to answer 400 with. A live view is the whole record's present state, so it takes no
 * date range and no file format.
 */
export function ledgerViewOf(query) {
  const q = query ?? {};
  const one = (v) => (Array.isArray(v) ? v[0] : v);
  const view = one(q.view);
  if (view == null || view === '') return null;
  if (String(view).toLowerCase() !== 'live') return { error: 'view must be live.' };
  for (const k of ['since', 'until', 'format']) {
    if (one(q[k]) != null && one(q[k]) !== '') return { error: `view=live is the latest decision per repository and model; it takes no ${k}. Drop ${k}, or drop view for an export.` };
  }
  return 'live';
}

const short = (sha) => (sha ? String(sha).slice(0, 12) : '');

/** The Hub page of the commit a model was pinned or resolved to, or null without a full commit. */
export function hubCommitUrl(model, commit) {
  return model && commit && /^[0-9a-f]{40}$/.test(commit) ? `https://huggingface.co/${model}/commit/${commit}` : null;
}

/** The live view as plain text, one line per model, for a terminal. */
export function whatIsLiveText(view) {
  const c = view.counts;
  const L = [];
  L.push(`  What is live  ${c.models_live} model${c.models_live === 1 ? '' : 's'} in ${c.repositories} repositor${c.repositories === 1 ? 'y' : 'ies'}, ${c.overrides_30d} override${c.overrides_30d === 1 ? '' : 's'} and ${c.refused_30d} refusal${c.refused_30d === 1 ? '' : 's'} in the last ${LIVE_WINDOW_DAYS} days`);
  if (!view.live.length) {
    L.push('', c.gate_runs
      ? '  No gate run in this record let a model through yet.'
      : '  Nothing recorded yet. Record each run with: npx neurarch gate . --ledger https://www.neurarch.com/api/v1/gate (NEURARCH_API_KEY set), or --ledger ledger.jsonl for a local file.');
    return `${L.join('\n')}\n`;
  }
  const head = ['repository', 'model', 'commit', 'verdict', 'engine on card', 'by', 'when'];
  const cells = view.live.map((x) => [
    x.repo,
    x.model,
    x.commit ? `${short(x.commit)}${x.pinned ? '' : ' (resolved)'}` : 'none',
    x.override ? `${x.verdict}, overridden` : x.verdict,
    x.engine || x.card ? `${x.engine ?? 'engine not named'}${x.card ? ` on ${x.card}` : ''}` : '',
    x.by ?? '',
    x.at ? String(x.at).replace('T', ' ').slice(0, 16) : '',
  ]);
  const w = head.map((h, i) => Math.max(h.length, ...cells.map((r) => r[i].length)));
  const line = (r) => `  ${r.map((v, i) => v.padEnd(w[i])).join('  ').trimEnd()}`;
  L.push('', line(head));
  for (let k = 0; k < cells.length; k++) {
    L.push(line(cells[k]));
    const x = view.live[k];
    if (x.override) L.push(`    overridden by ${x.override.by ?? 'nobody recorded'}: ${x.override.reason ?? 'no reason recorded'}`);
    if (x.later_not_admitted) L.push(`    a later run was ${({ refuse: 'refused', review: 'held for review' })[x.later_not_admitted.verdict] ?? 'not admitted'} at ${x.later_not_admitted.at ?? 'a time not recorded'} and did not go live`);
    if (x.run_url) L.push(`    run: ${x.run_url}`);
  }
  return `${L.join('\n')}\n`;
}
