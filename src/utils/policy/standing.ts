/**
 * "Where you stand": the short summary `neurarch gate` prints after its verdict, and `neurarch status`
 * prints on its own. For every model the repository references (with file:line), whether it is pinned
 * to a commit, and what the public daily change record at neurarch.com/changes holds for it: since the
 * pin when there is one, over the last 30 days when there is not.
 *
 * The point is a first run that is worth something even when nothing blocks. The rule that keeps it
 * honest is the gate's: a source that could not be read (the record offline, a model the record does
 * not track, a pin it cannot place) is "not checked" with the reason, never "no changes". Every "no
 * recorded change" line carries the day the daily record starts.
 *
 * Pure: no network, no clock. The CLI reads the record and the per-model presence and passes `today`.
 */
import { watchEvents, WATCH_KIND_LABEL, type WatchKind, type WatchRecord } from './upstreamWatch';
import { recordedSince } from './modelScan';

/** The day the daily tracker first ran (data/model-changes/runs.jsonl, first row). Before it, rows come from Hub git history. */
export const RECORD_STARTS_ON = '2026-10-18';
/** How far back an unpinned reference is read: what reached every load of main lately. */
export const STANDING_WINDOW_DAYS = 30;
/** Models shown in the text; the JSON carries all of them. */
export const STANDING_TEXT_MODELS = 6;
const SITE = 'https://www.neurarch.com';
/** The model's page in the change record (`/changes-feeds/models/<org>/<name>.html`, written for every model it holds). */
export const changesPageFor = (id: string) => `${SITE}/changes-feeds/models/${id}.html`;

export interface StandingModelInput {
  id: string;
  /** The id the Hub answers with, when it differs (a renamed or aliased repository). */
  hubId?: string | null;
  pinned: string | null;
  /** The Hub's main today. */
  mainSha?: string | null;
  /** The pinned commit's date from the Hub, when it answered. */
  pinnedDate?: string | null;
  sites: string[];
}

/**
 * Whether the record knows a model that has no change rows: `listed` when it holds a history with no
 * change in it, `absent` when it does not track the id, `unknown` when that could not be read.
 */
export type RecordPresence = { state: 'listed' } | { state: 'absent' } | { state: 'unknown'; why: string };

export interface StandingInput {
  models: StandingModelInput[];
  /** The change record as read, or null when it could not be read. */
  record: (WatchRecord & { counts?: { tracked?: number } }) | null;
  /** Why the record could not be read, said to the reader. */
  recordError?: string;
  recordUrl: string;
  /** Per id, for ids with no change rows in the record. A missing entry reads as unknown. */
  presence?: Record<string, RecordPresence>;
  /** YYYY-MM-DD. */
  today: string;
}

export interface StandingEvent { date: string; kinds: WatchKind[]; what: string; source: string }

export interface StandingModel {
  id: string;
  pinned: string | null;
  sites: string[];
  /** Whether main has moved past the pin (null when unpinned or the Hub gave no main). */
  mainMoved: boolean | null;
  /** changed: the record holds events in the window; unchanged: it holds none; not-checked: it could not say. */
  status: 'changed' | 'unchanged' | 'not-checked';
  /** What the record was read over: after the pin's date, or the last 30 days. */
  window: { kind: 'since-pin'; from: string | null } | { kind: 'last-days'; days: number; from: string };
  events: StandingEvent[];
  /** Present when status is not-checked. */
  reason?: string;
  /** The model's page in the change record, when the record has one. */
  page: string | null;
  /** For an unpinned model with nothing in the window: the date of its newest recorded change, when it has one. */
  latest?: string;
}

export interface Standing {
  recordUrl: string;
  recordStartsOn: string;
  windowDays: number;
  today: string;
  /** False when the record itself could not be read: every model is then not checked. */
  recordRead: boolean;
  models: StandingModel[];
}

const day = (iso: string) => iso.slice(0, 10);
const minusDays = (ymd: string, n: number) => new Date(Date.parse(`${ymd}T00:00:00Z`) - n * 86_400_000).toISOString().slice(0, 10);

/** The record's ids for a model: the id in the code, and the Hub's own name for it when that differs. */
const idsOf = (m: StandingModelInput) => [...new Set([m.id, ...(m.hubId ? [m.hubId] : [])])];

export function buildStanding(input: StandingInput): Standing {
  const { record, today } = input;
  const from30 = minusDays(today, STANDING_WINDOW_DAYS);
  const models: StandingModel[] = input.models.map((m) => {
    const base = { id: m.id, pinned: m.pinned, sites: m.sites, mainMoved: m.pinned && m.mainSha ? !m.mainSha.toLowerCase().startsWith(m.pinned.toLowerCase()) : null };
    const window: StandingModel['window'] = m.pinned ? { kind: 'since-pin', from: m.pinnedDate ? day(m.pinnedDate) : null } : { kind: 'last-days', days: STANDING_WINDOW_DAYS, from: from30 };
    const notChecked = (reason: string, page: string | null = null): StandingModel => ({ ...base, status: 'not-checked', window, events: [], reason, page });
    if (!record) return notChecked(`the change record could not be read${input.recordError ? ` (${input.recordError})` : ''}`);
    // The id the record knows the model by: one with change rows first, else one it lists.
    const ids = idsOf(m);
    const withRows = ids.find((id) => record.changes.some((c) => c.id === id) || (record.lanes ?? []).some((l) => l.id === id) || (record.observations ?? []).some((o) => o.id === id));
    const listed = withRows ? undefined : ids.find((id) => input.presence?.[id]?.state === 'listed');
    const rid = withRows ?? listed;
    if (!rid) {
      const unknown = ids.map((id) => input.presence?.[id]).find((p) => !p || p.state === 'unknown');
      if (unknown) return notChecked(`whether the change record tracks it could not be read (${unknown.state === 'unknown' ? unknown.why : 'not asked'})`);
      const n = record.counts?.tracked;
      return notChecked(`not in the change record${n ? ` (it tracks ${n} models daily)` : ''}`);
    }
    const page = changesPageFor(rid);
    // In the record with no row of any kind: nothing was recorded for it, whenever the pin was made.
    if (!withRows) return { ...base, status: 'unchanged', window, events: [], page };
    if (m.pinned && recordedSince(record.changes, rid, m.pinned, m.pinnedDate ?? undefined) === null) return notChecked(`the pinned commit ${m.pinned.slice(0, 12)} is not in the record and the Hub gave no date for it`, page);
    const res = m.pinned
      ? watchEvents({ id: rid, pinned: m.pinned, pinnedDate: m.pinnedDate ?? undefined, main: null, record, retirements: [], today })
      : watchEvents({ id: rid, since: from30, main: null, record, retirements: [], today });
    const win: StandingModel['window'] = m.pinned ? { kind: 'since-pin', from: res.cut ? day(res.cut) : null } : window;
    const events = res.events.filter((e) => e.kind !== 'new-commit' && e.kind !== 'retirement').map((e) => ({ date: e.date, kinds: e.kinds, what: e.what, source: e.source }));
    const all = !m.pinned && !events.length ? watchEvents({ id: rid, since: '0000-01-01', main: null, record, retirements: [], today }).events.filter((e) => e.kind !== 'new-commit' && e.kind !== 'retirement') : [];
    return { ...base, status: events.length ? 'changed' : 'unchanged', window: win, events, page, ...(all.length ? { latest: day(all[0].date) } : {}) };
  });
  return { recordUrl: input.recordUrl, recordStartsOn: RECORD_STARTS_ON, windowDays: STANDING_WINDOW_DAYS, today, recordRead: !!record, models };
}

/** The models the summary should read from the record under, for the presence lookup: ids with no rows at all. */
export function idsNeedingPresence(models: StandingModelInput[], record: WatchRecord | null): string[] {
  if (!record) return [];
  const has = (id: string) => record.changes.some((c) => c.id === id) || (record.lanes ?? []).some((l) => l.id === id) || (record.observations ?? []).some((o) => o.id === id);
  return [...new Set(models.filter((m) => !idsOf(m).some(has)).flatMap(idsOf))];
}

/** A short line of events: newest first, at most three, each a date and the kinds. */
function eventsLine(es: StandingEvent[]): string {
  const shown = es.slice(0, 3).map((e) => `${day(e.date)} ${e.kinds.map((k) => WATCH_KIND_LABEL[k]).join(' + ')}`);
  return `${shown.join('; ')}${es.length > 3 ? `; +${es.length - 3} more` : ''}`;
}

/**
 * The text block. Two lines per model, a third with the page when something changed, capped at
 * STANDING_TEXT_MODELS models, what changed shown first. `c(code, s)` colours (identity under NO_COLOR).
 */
export function standingText(s: Standing, c: (code: string, s: string) => string = (_k, x) => x): string[] {
  const pinned = s.models.filter((m) => m.pinned).length;
  const out: string[] = [];
  out.push(`  ${c('1', 'Where you stand')}  ${s.models.length} model${s.models.length === 1 ? '' : 's'}, ${pinned} pinned to a commit  ${c('2', `record: ${s.recordUrl.replace(/^https:\/\/www\./, '').replace(/\/index\.json$/, '/')} (daily since ${s.recordStartsOn})`)}`);
  if (!s.models.length) { out.push(`    ${c('2', 'no Hugging Face model reference was found in these files')}`); return out; }
  if (!s.recordRead) {
    out.push(`    ${c('33', 'not checked')}: ${s.models[0].reason}. Nothing about upstream changes is said below.`);
  }
  // What changed first, then the rest in the order the files name them: the cap should cut the quiet ones.
  const rank = { changed: 0, unchanged: 1, 'not-checked': 1 } as const;
  const ordered = s.models.map((m, i) => [m, i] as const).sort((x, y) => rank[x[0].status] - rank[y[0].status] || x[1] - y[1]).map(([m]) => m);
  for (const m of ordered.slice(0, STANDING_TEXT_MODELS)) {
    const sites = `${m.sites.slice(0, 2).join(', ')}${m.sites.length > 2 ? ` +${m.sites.length - 2}` : ''}`;
    const pin = m.pinned ? `@ ${m.pinned.slice(0, 12)}${m.mainMoved ? c('33', ' (main has moved)') : m.mainMoved === false ? c('2', ' (main is here)') : ''}` : c('33', 'not pinned');
    out.push(`    ${c('1', m.id)} ${pin}  ${c('2', sites)}`);
    if (!s.recordRead) continue;
    if (m.status === 'not-checked') { out.push(`      ${c('33', 'not checked')}: ${m.reason}`); continue; }
    const span = m.window.kind === 'since-pin' ? `since the pin${m.window.from ? ` (${m.window.from})` : ''}` : `in the last ${m.window.days} days`;
    if (m.status === 'unchanged') {
      const early = m.window.kind === 'since-pin' && m.window.from && m.window.from < s.recordStartsOn;
      out.push(`      ${c('32', 'no recorded change')} ${span}${m.latest ? ` (latest ${m.latest})` : ''}; the daily record starts ${s.recordStartsOn}${early ? ', earlier rows from Hub git history' : ''}`);
      continue;
    }
    const lead = m.pinned ? `${m.events.length} recorded change${m.events.length === 1 ? '' : 's'} ${span}` : `${m.events.length} recorded change${m.events.length === 1 ? '' : 's'} ${span}, which an unpinned load picks up`;
    out.push(`      ${c('33', lead)}: ${eventsLine(m.events)}`);
    if (m.page) out.push(`      ${c('2', m.page)}`);
  }
  if (s.models.length > STANDING_TEXT_MODELS) out.push(`    ${c('2', `+${s.models.length - STANDING_TEXT_MODELS} more model${s.models.length - STANDING_TEXT_MODELS === 1 ? '' : 's'}: neurarch status --json lists every one`)}`);
  return out;
}
