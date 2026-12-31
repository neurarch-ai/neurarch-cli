/**
 * `neurarch watch`: what changed upstream since a repository's pins, as events.
 *
 * The CLI (packages/neurarch-cli/bin/watch.mjs) finds the pinned Hugging Face
 * models with the scan's reader, then reads neurarch.com/changes/index.json
 * (change rows, the licence and security lanes, the observations only a daily
 * observer has), neurarch.com/retirements/index.json and the Hub's main. This
 * module turns those reads into events and into the GitHub issue that carries
 * them. Pure: no network, no clock.
 *
 * Only what can change what a pinned deployment does, or whether it may keep
 * running, is an event. A format-only re-save, a metadata key and a template
 * edit that renders the same prompt are left out.
 */
import { recordedSince, type RecordedChange } from './modelScan';
import { mdCell } from './plainText';
import { retirementsFor, HOST_LABEL, type RetirementRow } from './hostRetirements';

export const WATCH_KINDS = [
  'chat-template', 'weights', 'erased-commit', 'licence', 'remote-code', 'retirement', 'repository',
  'structural', 'tokenizer', 'generation-defaults', 'new-commit',
] as const;
export type WatchKind = (typeof WATCH_KINDS)[number];

/** How each kind reads in an issue title. */
export const WATCH_KIND_LABEL: Record<WatchKind, string> = {
  'chat-template': 'chat template',
  weights: 'weights',
  'erased-commit': 'erased commit',
  licence: 'licence',
  'remote-code': 'remote code',
  retirement: 'host retirement',
  repository: 'repository owner',
  structural: 'config',
  tokenizer: 'tokenizer',
  'generation-defaults': 'generation defaults',
  'new-commit': 'new commit',
};

/** Title order: what a reader should look at first. */
const KIND_RANK: Record<WatchKind, number> = Object.fromEntries(WATCH_KINDS.map((k, i) => [k, i])) as Record<WatchKind, number>;

export interface WatchEvent {
  model: string;
  kind: WatchKind;
  /** Every kind the event carries (a commit can change the template and the config at once). */
  kinds: WatchKind[];
  /** ISO date of the upstream event (commit date, or when the tracker saw it). */
  date: string;
  what: string;
  source: string;
  /** Stable identity, for de-duplication across pins of one model. */
  key: string;
}

/** One row of the change record's `lanes[]`, the fields read here. */
export interface RecordLane { id: string; kind: string; date: string; sentence: string; commit?: string | null; lane?: string; toSha?: string }
/** One row of the change record's `observations[]`. */
export type RecordObservation =
  | { kind: 'rewritten'; id: string; at: string; lostSha: string; newSha: string; commits: number }
  | { kind: 'owner'; id: string; at: string; before: { author: string | null; canonicalId: string }; after: { author: string | null; canonicalId: string } }
  | { kind: 'gone'; id: string; at: string; status: number };

export interface WatchRecord {
  changes: RecordedChange[];
  lanes?: RecordLane[] | null;
  /** undefined when the published record predates the field: the erased-commit check is then not run. */
  observations?: RecordObservation[] | null;
}

export interface WatchInput {
  id: string;
  /** The pinned commit, or undefined when the reference floats. */
  pinned?: string;
  /** The pin's commit date from the Hub, when it answered. */
  pinnedDate?: string;
  /** --since, as YYYY-MM-DD or an ISO date. Replaces the pin's date as the cut. */
  since?: string;
  /** The Hub's main: commit and date. */
  main?: { sha?: string; lastModified?: string } | null;
  record: WatchRecord;
  retirements?: RetirementRow[] | null;
  /** YYYY-MM-DD, for the tense of a host date. */
  today?: string;
}

export interface WatchResult {
  events: WatchEvent[];
  /** The date events are counted after, or null when the pin could not be placed. */
  cut: string | null;
  /** Said to the reader when something could not be compared. */
  notes: string[];
}

const hit = (sha: string | undefined, pin: string) => !!sha && sha.toLowerCase().startsWith(pin.toLowerCase());
const day = (iso: string) => iso.slice(0, 10);

/** Which watch kinds a change row carries; empty when nothing in it is behaviour-relevant. */
export function changeKinds(c: RecordedChange & { keys?: Array<{ file?: string; key?: string; formatOnly?: unknown }> }): WatchKind[] {
  if (c.formatOnly) return [];
  const out: WatchKind[] = [];
  if ((c.keys ?? []).some((k) => k.file === 'weights' && k.key === 'safetensors' && !k.formatOnly)) out.push('weights');
  const verdict = c.templateRender?.verdict;
  if (c.classes.includes('template') && verdict !== 'cosmetic') out.push('chat-template');
  for (const k of ['structural', 'tokenizer', 'generation-defaults'] as const) if (c.classes.includes(k)) out.push(k);
  return [...new Set(out)].sort((a, b) => KIND_RANK[a] - KIND_RANK[b]);
}

function changeWhat(c: RecordedChange, kinds: WatchKind[]): string {
  const v = c.templateRender?.verdict;
  if (kinds.includes('chat-template') && v === 'unrendered' && !/render/i.test(c.sentence)) return `${c.sentence} The template text changed; whether it renders a different prompt was not checked.`;
  return c.sentence;
}

/** Events for one model reference. */
export function watchEvents(r: WatchInput): WatchResult {
  const notes: string[] = [];
  const events: WatchEvent[] = [];
  const mine = r.record.changes.filter((c) => c.id === r.id).sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));

  // The cut: --since, else the pin's place in the recorded chain, else the Hub's date for the pin.
  let cut: string | null = null;
  let rows: RecordedChange[] | null;
  if (r.since) {
    cut = r.since;
    rows = mine.filter((c) => c.date > r.since!);
  } else if (r.pinned) {
    rows = recordedSince(r.record.changes, r.id, r.pinned, r.pinnedDate);
    const at = mine.find((c) => hit(c.toSha, r.pinned!));
    cut = r.pinnedDate ?? at?.date ?? null;
    if (rows === null) notes.push(`The pinned commit ${r.pinned.slice(0, 12)} is not in the recorded history and the Hub gave no date for it, so recorded changes since it are not listed.`);
  } else {
    return { events: [], cut: null, notes: [`Not pinned to a commit, so there is nothing to compare against. Pin it first (npx neurarch pin-check prints the revision to add), or pass --since <date>.`] };
  }

  for (const c of rows ?? []) {
    const kinds = changeKinds(c);
    if (!kinds.length) continue;
    events.push({ model: r.id, kind: kinds[0], kinds, date: c.date, what: changeWhat(c, kinds), source: c.commit ?? `https://huggingface.co/${r.id}/commits/main`, key: `change:${c.toSha ?? c.date}` });
  }

  const after = (d: string) => cut !== null && d > cut;
  for (const l of r.record.lanes ?? []) {
    if (l.id !== r.id || !after(l.date)) continue;
    const kind: WatchKind | null = l.lane === 'security' || l.kind.startsWith('remote-code') ? 'remote-code' : l.kind === 'licence' || l.kind === 'licence-file' || l.kind === 'gating' ? 'licence' : null;
    if (!kind) continue;
    events.push({ model: r.id, kind, kinds: [kind], date: l.date, what: l.sentence, source: l.commit ?? `https://huggingface.co/${r.id}/commits/main`, key: `lane:${l.kind}:${l.toSha ?? l.date}` });
  }

  if (r.record.observations === undefined) notes.push('The published record has no observations field yet, so commits erased from main are not checked.');
  for (const o of r.record.observations ?? []) {
    if (o.id !== r.id) continue;
    const yours = o.kind === 'rewritten' && !!r.pinned && hit(o.lostSha, r.pinned);
    if (!yours && !after(o.at)) continue;
    if (o.kind === 'rewritten') {
      const what = yours
        ? `The commit you pin, ${o.lostSha.slice(0, 12)}, was at the head of main and is no longer in its history (seen ${day(o.at)}; main is now ${o.newSha.slice(0, 12)}). A load pinned to it may stop resolving, and the record holds the only copy of what it contained.`
        : `main was rewritten: the head ${o.lostSha.slice(0, 12)} the daily record saw is no longer in its history (seen ${day(o.at)}; main is now ${o.newSha.slice(0, 12)}).`;
      events.push({ model: r.id, kind: 'erased-commit', kinds: ['erased-commit'], date: o.at, what, source: `https://huggingface.co/${r.id}/commits/main`, key: `obs:rewritten:${o.lostSha}` });
    } else if (o.kind === 'owner') {
      events.push({ model: r.id, kind: 'repository', kinds: ['repository'], date: o.at, what: `The Hub now reports this repository as ${o.after.canonicalId} (owner ${o.after.author ?? 'unknown'}), was ${o.before.canonicalId} (owner ${o.before.author ?? 'unknown'}), seen ${day(o.at)}. Check who controls the name before moving the pin.`, source: `https://huggingface.co/${o.after.canonicalId}`, key: `obs:owner:${o.at}` });
    } else if (o.kind === 'gone') {
      events.push({ model: r.id, kind: 'repository', kinds: ['repository'], date: o.at, what: `The repository stopped answering (HTTP ${o.status}) on ${day(o.at)}. A deleted name can be registered again by someone else.`, source: `https://huggingface.co/${r.id}`, key: `obs:gone:${o.at}` });
    }
  }

  for (const t of retirementsFor(r.id, r.retirements ?? [])) {
    // A host date before the cut is not news since the pin.
    if (cut !== null && t.date < day(cut)) continue;
    events.push({ model: r.id, kind: 'retirement', kinds: ['retirement'], date: t.date, what: `${HOST_LABEL[t.host]} ${r.today && t.date < r.today ? 'retired it from' : 'retires it from'} ${t.service} on ${t.date}${t.replacement ? `; the host suggests ${t.replacement}` : ''}. Your own copy is unaffected; this matters if you fine-tune or serve it there.`, source: t.source.replace(/\.md$/, ''), key: `retire:${t.host}:${t.service}:${t.date}` });
  }

  const m = r.main;
  if (r.pinned && m?.sha && !hit(m.sha, r.pinned) && (!m.lastModified || cut === null || m.lastModified > cut)) {
    events.push({ model: r.id, kind: 'new-commit', kinds: ['new-commit'], date: m.lastModified ?? cut ?? '', what: `main is at ${m.sha.slice(0, 12)}${m.lastModified ? `, committed ${day(m.lastModified)}` : ''}; you pin ${r.pinned.slice(0, 12)}. Run neurarch gate at ${m.sha.slice(0, 12)} before moving the pin.`, source: `https://huggingface.co/${r.id}/commits/main`, key: `main:${m.sha}` });
  }

  return { events: sortEvents(events), cut, notes };
}

/** Newest first; a tie keeps a fixed order so an issue body does not churn. */
export function sortEvents(es: WatchEvent[]): WatchEvent[] {
  return [...es].sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : KIND_RANK[a.kind] - KIND_RANK[b.kind] || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0)));
}

/** Events of several pins of one model, each once. */
export function mergeEvents(lists: WatchEvent[][]): WatchEvent[] {
  const seen = new Map<string, WatchEvent>();
  for (const l of lists) for (const e of l) if (!seen.has(e.key)) seen.set(e.key, e);
  return sortEvents([...seen.values()]);
}

/** Exit code for `--fail-on`: 1 when any event carries one of the kinds. */
export function watchExitCode(events: WatchEvent[], failOn: readonly string[]): 0 | 1 {
  if (!failOn.length) return 0;
  const want = new Set(failOn);
  return events.some((e) => e.kinds.some((k) => want.has(k))) ? 1 : 0;
}

/** Parses `--fail-on a,b`; unknown kinds are a usage error, named. */
export function parseFailOn(v: string): { kinds: WatchKind[] } | { error: string } {
  const parts = v.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length) return { error: '--fail-on needs a comma-separated list of kinds' };
  const bad = parts.filter((p) => !(WATCH_KINDS as readonly string[]).includes(p));
  if (bad.length) return { error: `--fail-on: unknown kind ${bad.join(', ')} (kinds: ${WATCH_KINDS.join(', ')})` };
  return { kinds: parts as WatchKind[] };
}

// ── The GitHub issue ─────────────────────────────────────────────────────────

export const WATCH_LABEL = 'neurarch-watch';
export const watchMarker = (model: string) => `<!-- neurarch-watch:${model} -->`;

export function watchIssueTitle(model: string, events: WatchEvent[]): string {
  const kinds = [...new Set(events.flatMap((e) => e.kinds))].filter((k) => k !== 'new-commit' || events.every((e) => e.kind === 'new-commit'));
  kinds.sort((a, b) => KIND_RANK[a] - KIND_RANK[b]);
  const shown = kinds.slice(0, 2).map((k) => WATCH_KIND_LABEL[k]);
  return `Upstream change: ${model} (${shown.join(', ')}${kinds.length > 2 ? `, +${kinds.length - 2} more` : ''})`;
}

export interface PinSite { site: string; pinned: string }

/** The issue body. No timestamp of the run, so an unchanged state renders the same body and is not re-posted. */
export function watchIssueBody(model: string, events: WatchEvent[], sites: PinSite[], record: { url: string; startsOn: string }): string {
  const pins = [...new Set(sites.map((s) => s.pinned))];
  const lines = [
    watchMarker(model),
    `\`neurarch watch\` compared the pin${pins.length === 1 ? '' : 's'} of [${model}](https://huggingface.co/${model}) in this repository against the upstream change record and found ${events.length} event${events.length === 1 ? '' : 's'} after the pinned commit.`,
    '',
    '### Pinned at',
    '',
    ...sites.map((s) => `- \`${s.site}\` at \`${s.pinned.slice(0, 12)}\``),
    '',
    '### What changed upstream, newest first',
    '',
    '| Date | Kind | What changed | Source |',
    '| --- | --- | --- | --- |',
    ...events.map((e) => `| ${day(e.date)} | ${e.kinds.map((k) => WATCH_KIND_LABEL[k]).join(', ')} | ${mdCell(e.what)} | [link](${e.source}) |`),
    '',
    '### Next step',
    '',
    `Before you move the pin, run \`npx neurarch gate .\` with the new commit in place, so the scan, the serving check and the template check run at that commit. To see what the template does at both commits: \`npx neurarch template-check ${model} --from ${(pins[0] ?? '').slice(0, 12)}\`.`,
    '',
    `Read from ${record.url}. The daily record starts on ${record.startsOn}; earlier rows come from the model's Hub git history, where the Hub still has it, so a commit erased before ${record.startsOn} is not in it. This issue is updated in place on the next run and is never closed automatically.`,
  ];
  return lines.join('\n') + '\n';
}

export interface IssueRef { number: number; state: string; body?: string | null; title?: string; html_url?: string }

/** What to do with the issues already in the repository: the newest open one with the marker is updated; a closed one is left closed. */
export function planIssue(existing: IssueRef[], model: string, title: string, body: string):
  | { action: 'create'; title: string; body: string; closed?: number }
  | { action: 'update'; number: number; title: string; body: string }
  | { action: 'unchanged'; number: number } {
  const marker = watchMarker(model);
  const mine = existing.filter((i) => (i.body ?? '').includes(marker)).sort((a, b) => b.number - a.number);
  const open = mine.find((i) => i.state === 'open');
  if (open) return open.body === body && open.title === title ? { action: 'unchanged', number: open.number } : { action: 'update', number: open.number, title, body };
  const closed = mine[0];
  // Someone closed it and nothing changed since: that is their decision, leave it.
  if (closed && closed.body === body) return { action: 'unchanged', number: closed.number };
  return { action: 'create', title, body, ...(closed ? { closed: closed.number } : {}) };
}
