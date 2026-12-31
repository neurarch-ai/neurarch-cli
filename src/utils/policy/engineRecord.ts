/**
 * The serving engine is a dependency too.
 *
 * A team pins the model and then moves the engine: vLLM published 31 releases
 * in 2026, and each one can change the tool-call parser, the way a chat
 * template is rendered, how an adapter is loaded or which quantization path a
 * checkpoint takes, under the same model id. This module turns the engine's own
 * release notes into rows a scan can read: for a deployment file that states an
 * engine version, which later releases record a change that names the model
 * family it serves.
 *
 * What it is: the upstream changelog, sorted by what it touches and which
 * model family it names, with the pull request behind each line.
 * What it is not: a verdict. A row says the engine changed something for this
 * family in that release; whether the change helps or breaks a given deployment
 * is not in a release note, and nothing here claims it.
 *
 * Pure: no filesystem, no network, no clock. `scripts/engine-change-record.ts`
 * fetches the releases and writes the published file; the CLI fetches that file.
 */
import type { ScanFinding } from './modelScan';
import { stripTags } from './plainText';

export type EngineChangeKind = 'adapter' | 'tool-calling' | 'prompt' | 'quantization' | 'breaking' | 'security' | 'model';

export interface EngineChangeRow {
  /** The release that carries the change, as `major.minor.patch`. */
  version: string;
  date: string;
  /** The release-note section the line sits under. */
  section: string;
  kind: EngineChangeKind;
  /** The line, markdown removed, cut to a readable length. */
  text: string;
  prs: number[];
  /** Model families the line names (see `FAMILIES`); empty when it names none. */
  families: string[];
}

export interface EngineRelease { version: string; tag: string; date: string; url: string; rows: number }

/** The serving engines with a release record. */
export type ServingEngineName = 'vllm' | 'sglang';
export const ENGINE_LABEL: Record<ServingEngineName, string> = { vllm: 'vLLM', sglang: 'SGLang' };

export interface EngineRecord {
  engine: ServingEngineName;
  source: string;
  /** The newest release date in the file: a dated reading, not a live count. */
  asOf: string;
  releases: EngineRelease[];
  rows: EngineChangeRow[];
}

/**
 * Family names as release notes and model ids spell them. Order matters where
 * one name contains another (`paligemma` before `gemma`, `codellama` is llama).
 */
const FAMILIES: Array<[string, RegExp]> = [
  ['paligemma', /pali-?gemma/i],
  ['gemma', /\bgemma|(?<![a-z])t5gemma|embeddinggemma/i],
  ['qwen', /qwen|\bqwq\b/i],
  ['llama', /llama(?!\.cpp|[-_ ]?cpp|index)/i],
  ['deepseek', /deepseek/i],
  ['glm', /\bglm\b|\bglm-?\d|chatglm|cogvlm|cogagent/i],
  ['kimi', /\bkimi\b|moonshot/i],
  ['mistral', /mistral|mixtral|ministral|devstral|magistral|voxtral|pixtral|codestral/i],
  ['nemotron', /nemotron/i],
  ['gpt-oss', /gpt-?oss/i],
  ['phi', /\bphi-?\d|\bphi\b(?=[- ]?(\d|silica|mini|medium|vision))/i],
  ['granite', /granite/i],
  ['minicpm', /minicpm/i],
  ['internvl', /internvl|internlm/i],
  ['hermes', /hermes/i],
  ['minimax', /minimax/i],
  ['ernie', /ernie/i],
  ['hunyuan', /hunyuan/i],
  ['llava', /llava/i],
  ['whisper', /whisper/i],
  ['cohere', /\bcommand-?[ar]\b|\baya\b|cohere/i],
  ['smol', /smol(lm|vlm)/i],
  ['bge', /\bbge\b/i],
  ['jina', /\bjina/i],
  ['nomic', /nomic/i],
];

/** Every family a line of text names. */
export function familiesIn(text: string): string[] {
  const out: string[] = [];
  let rest = text;
  for (const [name, re] of FAMILIES) {
    if (!re.test(rest)) continue;
    out.push(name);
    // `paligemma` must not also count as `gemma`.
    if (name === 'paligemma') rest = rest.replace(/pali-?gemma/gi, ' ');
  }
  return out;
}

/** The family a Hub id belongs to, from the repository name first and the owner second. */
export function familyOf(modelId: string): string | undefined {
  const [owner, name] = modelId.includes('/') ? modelId.split('/', 2) : ['', modelId];
  return familiesIn(name)[0] ?? familiesIn(owner)[0];
}

const KIND_RULES: Array<[EngineChangeKind, RegExp]> = [
  ['adapter', /\blora\b|\bdora\b|\bpeft\b|\badapters?\b/i],
  ['tool-calling', /tool[- _]?(call|pars|choice|use)|function[- ]call|\btool parser|reasoning[- _]pars|\bparser\b/i],
  ['prompt', /chat[- _]?template|\btemplate\b|\brenderer\b|\btokeniz|special tokens?|\bbos\b|\beos\b|system prompt|prompt format/i],
  ['quantization', /quanti[sz]|\bfp8\b|\bawq\b|\bgptq\b|\bgguf\b|bitsandbytes|\bint[48]\b|nvfp4|\bw4a16\b|\bw8a8\b|\bmxfp/i],
];

/**
 * What a release-note line touches, or null when it is none of the things a
 * release gate reads. The words of the line decide first, then the heading it
 * sits under; Security and breaking-change headings decide on their own. A line
 * under a model-support heading that names a family and nothing else is kept
 * as `model`.
 */
export function classifyEngineChange(text: string, section: string): EngineChangeKind | null {
  if (/breaking|deprecat|before you upgrade/i.test(section)) return 'breaking';
  if (/^security/i.test(section)) return 'security';
  for (const [kind, re] of KIND_RULES) if (re.test(text)) return kind;
  for (const [kind, re] of KIND_RULES) if (re.test(section)) return kind;
  if (/model support|new models/i.test(section) && familiesIn(text).length) return 'model';
  return null;
}

const MAX_TEXT = 240;
/** En and em dashes, by code point so this file holds none. */
const NUMBER_RANGE = new RegExp(`(\\d)\\s*[${String.fromCharCode(0x2013)}${String.fromCharCode(0x2014)}]\\s*(\\d)`, 'g');
const LONG_DASH = new RegExp(`\\s*[${String.fromCharCode(0x2013)}${String.fromCharCode(0x2014)}]\\s*`, 'g');

function plain(line: string): string {
  const s = stripTags(line
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1'))
    .replace(/[*`]+/g, '')
    // Release notes are someone else's prose; ours carries no long dashes. A dash between two numbers is a range.
    .replace(NUMBER_RANGE, '$1 to $2')
    .replace(LONG_DASH, ', ')
    .replace(/\s+/g, ' ')
    .replace(/^[\s:,;.]+|[\s:,;]+$/g, '')
    .trim();
  return s.length > MAX_TEXT ? `${s.slice(0, MAX_TEXT - 3).replace(/\s+\S*$/, '')}...` : s;
}

/** `v0.33.0rc3` published under the title "v0.33.0" is release 0.33.0. */
export function releaseVersion(tag: string, name: string | null | undefined, body: string | null | undefined): string | undefined {
  const heading = /^#\s+(?:vLLM\s+)?v?(\d+\.\d+\.\d+)\s*$/m.exec(body ?? '')?.[1];
  const titled = /v?(\d+\.\d+\.\d+)(?!\w)/.exec(name ?? '')?.[1];
  return heading ?? titled ?? /v?(\d+\.\d+\.\d+)/.exec(tag)?.[1];
}

const prsIn = (s: string) => [...new Set([...s.matchAll(/#(\d{3,6})\b/g)].map((m) => Number(m[1])))];

/**
 * One bullet often lists several changes, each ending in its pull requests:
 * "a (#1), b (#2); c (#3)". Split after each parenthesised reference, so a row
 * is one change with its own pull requests, and text with no reference stays
 * attached to the change it introduces.
 */
export function splitClauses(text: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let cur = '';
  const refEnded = () => /\(#[^()]*\)$/.test(cur.trimEnd()) || /#\d{3,6}$/.test(cur.trimEnd());
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '(') depth++;
    if (ch === ')') depth = Math.max(0, depth - 1);
    if (depth === 0 && (ch === ';' || (ch === ',' && refEnded()))) { parts.push(cur); cur = ''; continue; }
    cur += ch;
    if (depth === 0 && refEnded() && /^\s+and\s+/.test(text.slice(i + 1))) { parts.push(cur); cur = ''; i += /^\s+and/.exec(text.slice(i + 1))![0].length; }
  }
  if (cur.trim()) parts.push(cur);
  // A piece with no reference belongs with the next one that has it.
  const out: string[] = [];
  let carry = '';
  for (const p of parts) {
    const piece = `${carry}${p}`;
    if (prsIn(p).length) { out.push(piece.trim()); carry = ''; } else carry = `${piece.trim()}; `;
  }
  if (carry.trim()) { if (out.length) out[out.length - 1] += `; ${carry.replace(/;\s*$/, '').trim()}`; else out.push(carry.replace(/;\s*$/, '').trim()); }
  return out.filter(Boolean);
}

const SKIP_SECTION = /^(release artifacts|python wheels|docker images|other artifacts|install|new contributors|contributors|dependencies|build|documentation|tl;dr|full changelog)\b/i;
const SUMMARY_TOP = /^(highlights|tl;dr)\b/i;

interface Draft extends EngineChangeRow { top: string; depth: number }

/**
 * The rows of one release's notes. vLLM's notes have had three shapes in one
 * year (topics as third-level headings under "Highlights"; topics as
 * second-level headings after a "Highlights" summary; tables plus collapsed
 * topic blocks), so this reads structure rather than a fixed outline: any
 * heading or collapsed-block title is a section, a bold bullet is a label its
 * nested bullets inherit, and a table row is a change. A summary line whose
 * pull requests appear again under a topic is dropped in favour of the topic's.
 */
export function parseEngineRelease(r: { tag: string; name?: string | null; date: string; body?: string | null }): { version: string; rows: EngineChangeRow[] } | null {
  const version = releaseVersion(r.tag, r.name, r.body);
  if (!version) return null;
  const drafts: Draft[] = [];
  const lines = (r.body ?? '').split(/\r?\n/);
  let top = '';
  let section = '';
  let depth = 0;
  let parent = '';
  const add = (label: string, body: string) => {
    for (const piece of splitClauses(body)) {
      const clause = piece.replace(/^\s*and\s+/i, '');
      const text = plain(label ? `${label}: ${clause}` : clause);
      if (!text) continue;
      const kind = classifyEngineChange(`${label} ${clause}`, section);
      if (!kind) continue;
      const prs = prsIn(clause);
      if (!prs.length && kind !== 'breaking' && kind !== 'security') continue;
      const families = familiesIn(clause);
      drafts.push({ version, date: r.date, section, kind, text, prs, families: families.length ? families : familiesIn(label), top, depth });
    }
  };
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    // A level-one heading counts too. SGLang 0.5.8 puts its whole changelog under "# What's Changed"
    // after a "## Security" section; read only from level two, every line of the changelog sat under
    // Security and 957 rows were filed as security changes.
    const h = /^(#{1,4})\s+(.+?)\s*$/.exec(raw);
    if (h) {
      const title = plain(h[2]);
      if (h[1].length <= 2) { top = title; depth = 2; } else depth = h[1].length;
      section = title; parent = '';
      continue;
    }
    const sum = /<summary>(.*?)<\/summary>/i.exec(raw);
    if (sum) { section = plain(sum[1]); depth = 3; parent = ''; if (SKIP_SECTION.test(top) && /full changelog/i.test(top)) top = 'Changelog'; continue; }
    if (SKIP_SECTION.test(section) || (SKIP_SECTION.test(top) && section === top)) continue;
    // A bold line on its own ("**Breaking Changes:**") heads the bullets under it.
    const bold = /^\*\*([^*]+?):?\*\*:?\s*$/.exec(raw.trim());
    if (bold && !/^\s*[*-]\s/.test(raw)) { section = plain(bold[1]); depth = Math.max(depth, 3); parent = ''; continue; }
    if (/^\s*\|/.test(raw)) {
      // Header and separator rows are not changes.
      if (/^\s*\|[\s:|-]+\|\s*$/.test(raw) || /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1] ?? '')) continue;
      const cells = raw.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
      const refs = cells.filter((c) => /^(#\d+[,\s]*)+$/.test(c)).join(' ');
      const words = cells.filter((c) => c && !/^(#\d+[,\s]*)+$/.test(c) && !new RegExp(`^[${String.fromCharCode(0x2014)}-]$`).test(c));
      if (!words.length) continue;
      const said = words.join(': ');
      const kind = classifyEngineChange(said, section);
      if (kind) drafts.push({ version, date: r.date, section, kind, text: plain(said), prs: prsIn(refs), families: familiesIn(said), top, depth });
      continue;
    }
    const b = /^(\s*)[*-]\s+(.+)$/.exec(raw);
    if (!b || !section) continue;
    const nested = b[1].length > 0;
    const lab = /^\*\*(.+?)\*\*:?\s*(.*)$/.exec(b[2]);
    if (!nested) {
      if (lab) {
        parent = plain(lab[1]);
        if (lab[2].trim()) add(parent, lab[2]);
      } else {
        // A plain bullet that ends in a colon introduces the bullets under it.
        parent = /:\s*$/.test(b[2]) ? plain(b[2]) : '';
        add('', b[2]);
      }
    } else if (lab && lab[2].trim()) add(parent ? `${parent}, ${plain(lab[1])}` : plain(lab[1]), lab[2]);
    else add(parent, lab ? lab[1] : b[2]);
  }
  // A summary (Highlights, TL;DR) repeats the topics when the notes have topics elsewhere.
  const hasTopics = drafts.some((d) => !SUMMARY_TOP.test(d.top));
  const isSummary = (d: Draft) => SUMMARY_TOP.test(d.top) && (hasTopics || d.depth === 2) && d.kind !== 'breaking';
  const rows: EngineChangeRow[] = [];
  const claimed = new Set<number>();
  const texts = new Set<string>();
  const keep = (d: Draft) => {
    if (d.prs.length ? d.prs.every((p) => claimed.has(p)) : texts.has(d.text)) return;
    d.prs.forEach((p) => claimed.add(p));
    texts.add(d.text);
    rows.push({ version: d.version, date: d.date, section: d.section, kind: d.kind, text: d.text, prs: d.prs, families: d.families });
  };
  drafts.filter((d) => !isSummary(d)).forEach(keep);
  drafts.filter(isSummary).forEach(keep);
  return { version, rows };
}

function cmp(a: string, b: string): number {
  const x = a.split('.').map(Number);
  const y = b.split('.').map(Number);
  for (let i = 0; i < 3; i++) if ((x[i] ?? 0) !== (y[i] ?? 0)) return (x[i] ?? 0) - (y[i] ?? 0);
  return 0;
}
const norm = (v: string) => { const m = /^v?(\d+)\.(\d+)(?:\.(\d+))?/.exec(v); return m ? `${m[1]}.${m[2]}.${m[3] ?? 0}` : undefined; };

export interface EngineSince {
  engine: ServingEngineName;
  version: string;
  latest: string;
  /** Releases in the record newer than `version`. */
  behind: number;
  family?: string;
  /** Later rows that name the family, newest first. */
  rows: EngineChangeRow[];
  /** Later LoRA rows that name no family, counted when the file serves an adapter. */
  adapterRows: number;
  /** Later rows under a breaking-change or removal heading: they apply whatever the model is. */
  breaking: EngineChangeRow[];
  byKind: Partial<Record<EngineChangeKind, number>>;
}

/**
 * What later releases record for the family a model belongs to. Null when the
 * version cannot be read, or the record does not know a newer release.
 */
export function engineChangesSince(record: EngineRecord, version: string | undefined, modelId: string, opts: { adapter?: boolean } = {}): EngineSince | null {
  const v = version ? norm(version) : undefined;
  if (!v || !record.releases.length) return null;
  const newer = record.releases.filter((r) => cmp(r.version, v) > 0);
  if (!newer.length) return null;
  const latest = record.releases.map((r) => r.version).sort(cmp).pop() as string;
  const family = familyOf(modelId);
  const later = record.rows.filter((r) => cmp(r.version, v) > 0);
  const rows = family ? later.filter((r) => r.families.includes(family)).sort((a, b) => cmp(b.version, a.version)) : [];
  const adapterRows = opts.adapter ? later.filter((r) => r.kind === 'adapter' && !r.families.length).length : 0;
  const breaking = later.filter((r) => r.kind === 'breaking' && !(family && r.families.includes(family))).sort((a, b) => cmp(b.version, a.version));
  const byKind: Partial<Record<EngineChangeKind, number>> = {};
  for (const r of rows) byKind[r.kind] = (byKind[r.kind] ?? 0) + 1;
  return { engine: record.engine ?? 'vllm', version: v, latest, behind: newer.length, family, rows, adapterRows, breaking, byKind };
}

const KIND_ORDER: EngineChangeKind[] = ['tool-calling', 'prompt', 'adapter', 'quantization', 'security', 'breaking', 'model'];
const KIND_WORD: Record<EngineChangeKind, string> = {
  adapter: 'adapter loading', 'tool-calling': 'tool calling', prompt: 'prompt rendering', quantization: 'quantization', breaking: 'breaking change', security: 'security', model: 'model support',
};
const FAMILY_NAME: Record<string, string> = { qwen: 'Qwen', llama: 'Llama', gemma: 'Gemma', deepseek: 'DeepSeek', glm: 'GLM', kimi: 'Kimi', mistral: 'Mistral', nemotron: 'Nemotron', 'gpt-oss': 'gpt-oss', phi: 'Phi', granite: 'Granite', minicpm: 'MiniCPM', internvl: 'InternVL', hermes: 'Hermes', minimax: 'MiniMax', ernie: 'ERNIE', hunyuan: 'Hunyuan', llava: 'LLaVA', whisper: 'Whisper', cohere: 'Cohere', smol: 'Smol', bge: 'BGE', jina: 'Jina', nomic: 'Nomic', paligemma: 'PaliGemma' };

export const ENGINE_RECORD_URL = 'https://www.neurarch.com/engine-changes/vllm.json';
/** Where each engine's record is published. */
export const ENGINE_RECORD_URLS: Record<ServingEngineName, string> = {
  vllm: ENGINE_RECORD_URL,
  sglang: 'https://www.neurarch.com/engine-changes/sglang.json',
};

/**
 * One behavior-lane note per model served by a stated engine version that the
 * record knows a newer release for. Low severity by design: it is a pointer to
 * what to read before an upgrade, and to what a newer engine already changed
 * for this family. It never blocks.
 */
export function assessEngine(since: EngineSince | null): ScanFinding[] {
  if (!since) return [];
  const { rows, adapterRows, breaking } = since;
  if (!rows.length && !adapterRows && !breaking.length) return [];
  const fam = since.family ? (FAMILY_NAME[since.family] ?? since.family) : '';
  // What a deployment feels first comes first: the parser, the prompt, the adapter, the checkpoint format.
  const rank = (k: EngineChangeKind) => KIND_ORDER.indexOf(k);
  const kinds = (Object.entries(since.byKind) as Array<[EngineChangeKind, number]>).sort((a, b) => rank(a[0]) - rank(b[0])).map(([k, n]) => `${n} ${KIND_WORD[k]}`).join(', ');
  const lead = [...rows].sort((a, b) => rank(a.kind) - rank(b.kind) || cmp(b.version, a.version))[0];
  const parts: string[] = [];
  if (rows.length) parts.push(`${rows.length} change${rows.length === 1 ? '' : 's'} that name${rows.length === 1 ? 's' : ''} ${fam} (${kinds})`);
  if (adapterRows) parts.push(`${adapterRows} LoRA change${adapterRows === 1 ? '' : 's'} that name no model`);
  if (breaking.length) parts.push(`${breaking.length} breaking change${breaking.length === 1 ? '' : 's'} or removal${breaking.length === 1 ? '' : 's'}`);
  const said = parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}` : parts[0];
  const quote = (r: EngineChangeRow) => `${r.text}${r.prs.length && !r.text.includes(`#${r.prs[0]}`) ? ` (#${r.prs[0]})` : ''}`;
  const examples = [lead ? `For ${fam}, in ${lead.version}: ${quote(lead)}.` : '', breaking[0] ? `Newest removal, in ${breaking[0].version}: ${quote(breaking[0])}.` : ''].filter(Boolean).join(' ');
  return [{
    lane: 'behavior',
    severity: 'low',
    kind: 'engine-changes-since',
    message: `Served by ${ENGINE_LABEL[since.engine] ?? since.engine} ${since.version}, ${since.behind} release${since.behind === 1 ? '' : 's'} behind ${since.latest}. Later release notes record ${said}. ${examples}`.replace(/\.\.+/g, '.').replace(/\s+$/, ''),
    fix: 'Read these before moving the engine, and compare one output on the old and the new engine before go-live. The release notes say what changed, not whether it changes your outputs.',
    url: ENGINE_RECORD_URL,
  }];
}
