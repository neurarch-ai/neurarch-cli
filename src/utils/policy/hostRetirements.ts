/**
 * Host retirement dates: when a hosted platform stops serving or fine-tuning an open-weight model.
 *
 * Read from each host's own documentation (scripts/host-retirements.ts writes
 * /retirements/index.json daily). A team that fine-tunes on a host, or serves a base through one, learns
 * the date from an email; a repository that pulls the same id learns it from `scan`.
 *
 * Severity is always low. A host retiring a model changes nothing for a team that serves its own copy,
 * and `scan` cannot tell which teams use the host, so the finding is a dated fact, never a reason to stop
 * a release. PURE: parsers take text, the matcher takes rows.
 */
import type { ScanFinding } from './modelScan';
import { decodeEntities, stripTags } from './plainText';

export type RetirementHost = 'together' | 'tinker' | 'openai' | 'anthropic';
export type RetirementService = 'serverless inference' | 'fine-tuning' | 'training and sampling' | 'API';

export interface RetirementRow {
  host: RetirementHost;
  service: RetirementService;
  /** The id exactly as the host writes it. */
  model: string;
  /** YYYY-MM-DD */
  date: string;
  replacement: string | null;
  source: string;
}

export interface RetirementRecord {
  generatedBy: string;
  what: string;
  /** Per host: when it was last read, and whether the read succeeded. */
  hosts: Record<string, { readAt: string; ok: boolean; source: string }>;
  notRead: { host: string; why: string }[];
  rows: RetirementRow[];
}

export const RETIREMENT_RECORD_URL = 'https://www.neurarch.com/retirements/index.json';
export const HOST_LABEL: Record<RetirementHost, string> = { together: 'Together AI', tinker: 'Tinker', openai: 'OpenAI', anthropic: 'Anthropic' };
export const RETIREMENT_SOURCES: Record<RetirementHost, string> = {
  together: 'https://docs.together.ai/docs/deprecations.md',
  tinker: 'https://tinker-docs.thinkingmachines.ai/tinker/model-deprecations/',
  openai: 'https://developers.openai.com/api/docs/deprecations.md',
  anthropic: 'https://docs.claude.com/en/docs/about-claude/model-deprecations.md',
};

/** Hosts whose ids are API model names (no org), read from code as string literals rather than Hub ids. */
export const API_HOSTS: RetirementHost[] = ['openai', 'anthropic'];

const MONTHS: Record<string, string> = { january: '01', february: '02', march: '03', april: '04', may: '05', june: '06', july: '07', august: '08', september: '09', october: '10', november: '11', december: '12' };

/** "2026-12-09", "June 12, 2026" or "Dec 1, 2026" (bold or not) to YYYY-MM-DD, or null. */
export function isoDate(s: string): string | null {
  const t = s.replace(/\*/g, '').trim();
  if (/^\d{4}-\d{2}-\d{2}$/.test(t)) return t;
  const m = t.match(/^([A-Za-z]+)\.?\s+(\d{1,2}),\s*(\d{4})$/);
  const month = m && (MONTHS[m[1].toLowerCase()] ?? Object.entries(MONTHS).find(([k]) => k.startsWith(m[1].toLowerCase()) && m[1].length >= 3)?.[1]);
  if (m && month) return `${m[3]}-${month}-${m[2].padStart(2, '0')}`;
  return null;
}

const cell = (s: string) => s.replace(/`/g, '').replace(/\\\*/g, '').trim();

/**
 * Together's deprecations page (markdown): "Scheduled deprecations" (serverless inference, future),
 * "Deprecation history" / "Inference" and "Fine-tuning". Each table's first column is the date and
 * the second the model; a third column is the replacement where the table has one.
 */
export function parseTogether(md: string, source = RETIREMENT_SOURCES.together): RetirementRow[] {
  const rows: RetirementRow[] = [];
  let service: RetirementService | null = null;
  let hasReplacement = false;
  for (const line of md.split('\n')) {
    const h = line.match(/^(#{2,3})\s+(.+?)\s*$/);
    if (h) {
      const title = h[2].toLowerCase();
      if (title === 'scheduled deprecations' || title === 'inference') service = 'serverless inference';
      else if (title === 'fine-tuning') service = 'fine-tuning';
      else if (h[1] === '##' && title !== 'deprecation history') service = null;
      continue;
    }
    if (!service || !line.startsWith('|')) continue;
    const cells = line.split('|').slice(1, -1).map(cell);
    if (/^removal date$/i.test(cells[0] ?? '')) { hasReplacement = /replacement/i.test(cells[2] ?? ''); continue; }
    const date = isoDate(cells[0] ?? '');
    if (!date || !cells[1]) continue;
    rows.push({ host: 'together', service, model: cells[1], date, replacement: hasReplacement && cells[2] ? cells[2] : null, source });
  }
  return rows;
}

/** Tinker's deprecations page (HTML, one table: retirement date, deprecated model, recommended replacement). */
export function parseTinker(html: string, source = RETIREMENT_SOURCES.tinker): RetirementRow[] {
  const rows: RetirementRow[] = [];
  const text = (s: string) => decodeEntities(stripTags(s)).replace(/\s+/g, ' ').trim();
  for (const tr of html.match(/<tr[\s\S]*?<\/tr>/gi) ?? []) {
    const cells = (tr.match(/<td[\s\S]*?<\/td>/gi) ?? []).map(text);
    if (cells.length < 2) continue;
    const date = isoDate(cells[0]);
    if (!date || !cells[1]) continue;
    rows.push({ host: 'tinker', service: 'training and sampling', model: cells[1], date, replacement: cells[2] || null, source });
  }
  return rows;
}

/**
 * OpenAI's deprecations page (markdown): every table whose header reads "Shutdown date | Affected model"
 * (the endpoint and feature tables are skipped). One row per backticked model id in the cell, since one
 * line often names a model and its dated snapshots.
 */
export function parseOpenAI(md: string, source = RETIREMENT_SOURCES.openai): RetirementRow[] {
  const rows: RetirementRow[] = [];
  let on = false, replCol = -1;
  for (const line of md.split('\n')) {
    if (!line.startsWith('|')) { on = false; continue; }
    const cells = line.split('|').slice(1, -1).map((c) => c.trim());
    if (/^shutdown date$/i.test(cells[0] ?? '')) { on = /^affected model/i.test(cells[1] ?? ''); replCol = cells.findIndex((c) => /recommended/i.test(c)); continue; }
    if (!on) continue;
    const date = isoDate(cells[0] ?? '');
    if (!date) continue;
    const repl = replCol >= 0 ? (cells[replCol] ?? '').match(/`([^`]+)`/)?.[1] ?? null : null;
    for (const m of (cells[1] ?? '').matchAll(/`([A-Za-z0-9][\w.:-]*)`/g)) rows.push({ host: 'openai', service: 'API', model: m[1], date, replacement: repl, source });
  }
  return rows;
}

/**
 * Anthropic's model deprecations page (markdown): the "Model status" table for each deprecated or retired
 * model and its retirement date (a date only, never "Not sooner than ..." or "To be announced"), and the
 * history tables for the recommended replacement.
 */
export function parseAnthropic(md: string, source = RETIREMENT_SOURCES.anthropic): RetirementRow[] {
  const replacement = new Map<string, string>();
  for (const line of md.split('\n')) {
    const cells = line.startsWith('|') ? line.split('|').slice(1, -1).map((c) => c.replace(/`/g, '').trim()) : [];
    if (cells.length >= 3 && isoDate(cells[0]) && /^claude-/.test(cells[1]) && /^claude-/.test(cells[2])) replacement.set(cells[1], cells[2]);
  }
  const rows: RetirementRow[] = [];
  let on = false;
  for (const line of md.split('\n')) {
    if (!line.startsWith('|')) { on = false; continue; }
    const cells = line.split('|').slice(1, -1).map((c) => c.replace(/`/g, '').trim());
    if (/^api model name$/i.test(cells[0] ?? '')) { on = true; continue; }
    if (!on || !/^(deprecated|retired)$/i.test(cells[1] ?? '')) continue;
    const date = isoDate(cells[3] ?? '');
    if (!date || !/^claude-/.test(cells[0])) continue;
    rows.push({ host: 'anthropic', service: 'API', model: cells[0], date, replacement: replacement.get(cells[0]) ?? null, source });
  }
  return rows;
}

/** Union by (host, service, model, date): a row the host later drops from its page stays recorded. */
export function mergeRows(prior: RetirementRow[], fresh: RetirementRow[]): RetirementRow[] {
  const key = (r: RetirementRow) => `${r.host}|${r.service}|${r.model.toLowerCase()}|${r.date}`;
  const out = new Map<string, RetirementRow>();
  for (const r of prior) out.set(key(r), r);
  for (const r of fresh) out.set(key(r), r);
  return [...out.values()].sort((a, b) => (a.date < b.date ? 1 : a.date > b.date ? -1 : key(a).localeCompare(key(b))));
}

/** A bare name as Tinker writes it ("Llama-3.1-70B (Base)") reduced to the part a Hub id ends with. */
const bareName = (s: string) => s.replace(/\s*\(.*?\)\s*/g, '').trim().toLowerCase();

/** Rows about this Hub id: exact `org/name` for hosts that write Hub ids, the name part for those that do not. */
export function retirementsFor(hubId: string, rows: RetirementRow[]): RetirementRow[] {
  const id = hubId.toLowerCase();
  const name = id.split('/').pop() ?? id;
  return rows.filter((r) => !API_HOSTS.includes(r.host) && (r.model.includes('/') ? r.model.toLowerCase() === id : bareName(r.model) === name));
}

/** One low finding per row, newest first, at most three, phrased with the date relative to `today`. */
export function retirementFindings(hubId: string, rows: RetirementRow[], today: string): ScanFinding[] {
  return retirementsFor(hubId, rows).slice(0, 3).map((r) => {
    const when = r.date >= today ? `removes it from ${r.service} on ${r.date}` : `removed it from ${r.service} on ${r.date}`;
    return {
      lane: 'hygiene' as const,
      severity: 'low' as const,
      kind: 'host-retirement',
      message: `${HOST_LABEL[r.host]} ${when}${r.model.includes('/') ? '' : ` (listed as ${r.model})`}. This matters if you fine-tune or serve it there; your own copy is unaffected.`,
      ...(r.replacement ? { fix: `the host suggests ${r.replacement}` } : {}),
      url: r.source.replace(/\.md$/, ''),
    };
  });
}

/**
 * Hosted API model ids a file names, among `known` (the ids the record has a date for): a quoted string
 * (`model="gpt-4o-2024-08-06"`, `"claude-3-haiku-20240307"`), with or without a LiteLLM-style provider
 * prefix (`openai/...`, `anthropic/...`), or an unquoted YAML value (`model: anthropic/claude-...`).
 * Only ids in the record are reported, so an arbitrary string is never read as a model.
 */
export function apiModelRefs(text: string, known: ReadonlySet<string>): { id: string; line: number }[] {
  const out: { id: string; line: number }[] = [];
  const seen = new Set<string>();
  const lines = text.split('\n');
  const re = /["'`](?:(?:openai|anthropic|azure|bedrock)\/)?([A-Za-z0-9][\w.:-]{2,80})["'`]|\bmodel(?:_name)?\s*:\s*(?:(?:openai|anthropic|azure)\/)?([A-Za-z0-9][\w.:-]{2,80})\s*$/g;
  lines.forEach((l, i) => {
    for (const m of l.matchAll(re)) {
      const id = m[1] ?? m[2];
      if (id && known.has(id) && !seen.has(`${id}@${i}`)) { seen.add(`${id}@${i}`); out.push({ id, line: i + 1 }); }
    }
  });
  return out;
}

/**
 * The finding for a hosted API model the code names. Past its date the calls fail, so medium: a release
 * that ships it is worth a person's look. Before its date, low, with the date and the host's replacement.
 */
export function apiRetirementFindings(id: string, rows: RetirementRow[], today: string): ScanFinding[] {
  const r = rows.filter((x) => API_HOSTS.includes(x.host) && x.model === id).sort((a, b) => (a.date < b.date ? -1 : 1))[0];
  if (!r) return [];
  const past = r.date < today;
  return [{
    lane: 'hygiene',
    severity: past ? 'medium' : 'low',
    kind: 'api-retirement',
    message: past
      ? `${HOST_LABEL[r.host]} retired ${id} on ${r.date}: calls to it fail.`
      : `${HOST_LABEL[r.host]} retires ${id} on ${r.date}; calls to it fail from then.`,
    ...(r.replacement ? { fix: `the host suggests ${r.replacement}` } : {}),
    url: r.source.replace(/\.md$/, ''),
  }];
}
