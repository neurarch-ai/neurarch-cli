/**
 * `neurarch scan`: a dependency scan for the models a repository pulls.
 *
 * `scanModelRefs` (pinCheck.ts) finds every Hugging Face download with a
 * literal repo id, pinned or not. For each one the CLI reads the Hub API at
 * the pinned commit and at `main`, and the recorded change history from
 * neurarch.com/changes/index.json; this module turns those reads into graded
 * findings. Pure: no network, no clock, so every rule is a unit test.
 *
 * Two lanes, never mixed:
 *   - `security`: code that runs on load changed or is unpinned, weights in a
 *     format that executes on load, a template with a trigger-shaped branch.
 *   - `behavior`: not a vulnerability; the prompt, stop tokens or defaults the
 *     model gets changed. Calling these security issues would overstate them.
 */

export type ScanLane = 'security' | 'behavior' | 'hygiene';
export type ScanSeverity = 'high' | 'medium' | 'low';

export interface HubSibling { rfilename: string; blobId?: string; lfs?: { sha256?: string } | null }
/** The subset of `GET /api/models/{id}/revision/{rev}?blobs=true` read here. */
export interface HubInfo {
  sha?: string;
  lastModified?: string;
  siblings?: HubSibling[];
  config?: { auto_map?: Record<string, unknown>; tokenizer_config?: { auto_map?: unknown } } | null;
}

/** One row of neurarch.com/changes/index.json `changes[]`, the fields read here. */
export interface RecordedChange {
  id: string;
  date: string;
  classes: string[];
  sentence: string;
  fromSha?: string;
  toSha?: string;
  commit?: string;
  formatOnly?: boolean;
  templateRender?: { verdict?: string } | null;
  safety?: Array<{ kind: string; basis?: string }> | null;
  consequence?: { eos?: unknown } | null;
}

export interface ScanFinding {
  lane: ScanLane;
  severity: ScanSeverity;
  kind: string;
  message: string;
  /** What to do, as concretely as the inputs allow. */
  fix?: string;
  url?: string;
}

const PICKLE = /\.(bin|pt|pth|pkl|ckpt)$/i;

/** Python the loader imports from the repo (`auto_map`), and from which repositories. */
export function remoteCodeOf(info: HubInfo | null | undefined, self?: string): { declared: boolean; crossRepo: string[] } {
  const refs: string[] = [];
  const take = (v: unknown) => {
    if (typeof v === 'string') refs.push(v);
    else if (Array.isArray(v)) v.forEach(take);
    else if (v && typeof v === 'object') Object.values(v).forEach(take);
  };
  take(info?.config?.auto_map);
  take(info?.config?.tokenizer_config?.auto_map);
  // `own/repo--module.Class` naming the model's own repository is the same repo to transformers, so revision= pins it.
  const crossRepo = [...new Set(refs.filter((r) => r.includes('--')).map((r) => r.split('--')[0]))].filter((r) => r !== self).sort();
  return { declared: refs.length > 0, crossRepo };
}

/** `.py` files in the repo, by path, with their git blob id. */
export function codeFiles(info: HubInfo | null | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  for (const s of info?.siblings ?? []) if (s.rfilename.endsWith('.py')) out[s.rfilename] = s.blobId ?? '';
  return out;
}

/** `.py` files added, removed or edited between two reads. */
export function codeChanged(before: HubInfo | null | undefined, after: HubInfo | null | undefined): string[] {
  const a = codeFiles(before);
  const b = codeFiles(after);
  return [...new Set([...Object.keys(a), ...Object.keys(b)])].filter((f) => a[f] !== b[f]).sort();
}

/** Which class of file a repo path is, for "what differs between my pin and main". */
export type FileClass = 'weights' | 'tokenizer' | 'config' | 'code' | 'licence' | 'other';
const WEIGHT_FILE = /\.(safetensors|bin|pt|pth|gguf|h5|msgpack|onnx|ckpt)$/i;
const TOKENIZER_FILE = /(^|\/)(tokenizer\.json|tokenizer_config\.json|special_tokens_map\.json|vocab\.json|vocab\.txt|merges\.txt|added_tokens\.json|[\w.-]*\.model|chat_template\.(jinja|json))$/i;
const CONFIG_FILE = /(^|\/)(config|generation_config|preprocessor_config|processor_config)\.json$/i;
const LICENCE_FILE = /(^|\/)(LICEN[CS]E|NOTICE|USE_POLICY)(\.\w+)?$/i;
export function fileClass(path: string): FileClass {
  if (WEIGHT_FILE.test(path) && !/training_args|optimizer/.test(path)) return 'weights';
  if (TOKENIZER_FILE.test(path)) return 'tokenizer';
  if (CONFIG_FILE.test(path)) return 'config';
  if (/\.py$/i.test(path)) return 'code';
  if (LICENCE_FILE.test(path)) return 'licence';
  return 'other';
}

/**
 * Files that differ between two revisions of one repo, by content hash (the
 * LFS sha256 for weights, the git blob id otherwise). `changed` is a file in
 * both with different content; a weight file that only appears or disappears
 * is listed apart, because adding a safetensors copy changes no numbers.
 */
export function filesDiffer(before: HubInfo | null | undefined, after: HubInfo | null | undefined): { changed: string[]; added: string[]; removed: string[] } | null {
  if (!before?.siblings?.length || !after?.siblings?.length) return null;
  const key = (x: HubSibling) => x.lfs?.sha256 ?? x.blobId;
  const a = new Map(before.siblings.map((x) => [x.rfilename, key(x)]));
  const b = new Map(after.siblings.map((x) => [x.rfilename, key(x)]));
  // Without hashes on both sides nothing can be said; say nothing.
  if (![...a.values()].some(Boolean) || ![...b.values()].some(Boolean)) return null;
  const changed = [...a.keys()].filter((f) => b.has(f) && a.get(f) && b.get(f) && a.get(f) !== b.get(f)).sort();
  const added = [...b.keys()].filter((f) => !a.has(f)).sort();
  const removed = [...a.keys()].filter((f) => !b.has(f)).sort();
  return { changed, added, removed };
}

export type WeightFormat = 'safetensors' | 'pickle-only' | 'none';
export function weightFormat(info: HubInfo | null | undefined): WeightFormat {
  const names = (info?.siblings ?? []).map((s) => s.rfilename);
  if (names.some((n) => n.endsWith('.safetensors') || n.endsWith('.gguf'))) return 'safetensors';
  if (names.some((n) => PICKLE.test(n) && !n.includes('optimizer') && !n.includes('training_args'))) return 'pickle-only';
  return 'none';
}

/**
 * Recorded changes that landed after `pinnedSha`. The history is a chain of
 * from/to commits, so the pin is located in it first; when it is not in the
 * chain (a commit the tracker never snapshotted), `pinnedDate` from the Hub is
 * the cut. With neither, nothing is claimed.
 */
export function recordedSince(changes: RecordedChange[], id: string, pinnedSha: string | undefined, pinnedDate?: string): RecordedChange[] | null {
  const mine = changes.filter((c) => c.id === id).sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));
  if (!pinnedSha) return mine;
  const short = pinnedSha.toLowerCase();
  const hit = (s?: string) => !!s && s.toLowerCase().startsWith(short);
  const at = mine.findIndex((c) => hit(c.toSha));
  if (at >= 0) return mine.slice(at + 1);
  const from = mine.findIndex((c) => hit(c.fromSha));
  if (from >= 0) return mine.slice(from);
  if (pinnedDate) return mine.filter((c) => c.date > pinnedDate);
  return null;
}

const TRIGGER_KINDS = new Set(['conditional-literal', 'outside-safe-subset']);

export interface RefInput {
  id: string;
  /** The commit the code pins, or undefined when it floats. */
  pinned?: string;
  /** Whether the call site passes `code_revision=` (Python only; undefined when unknown). */
  codeRevision?: boolean;
  atPin?: HubInfo | null;
  atMain?: HubInfo | null;
  /**
   * How the read at the pin went, when `atPin` is absent: 'missing' when the Hub answered 404 for the
   * revision while answering for main (the commit does not exist, so nothing pinned to it loads),
   * 'unread' when it gave no answer (rate limit, network). undefined keeps the old reading.
   */
  pinRead?: 'missing' | 'unread';
  /** neurarch.com/changes/index.json `changes`, or null when it could not be read. */
  recorded?: RecordedChange[] | null;
  /** Whether the id is in the tracked set (a missing history then means "not tracked", not "no changes"). */
  tracked?: boolean;
  /** Result of rendering the chat template at the pin and at main (checkRevision), when both had one. */
  templateVerdict?: 'same' | 'different' | null;
  /**
   * false when every reference is a serving image's env var and nothing sets
   * TRUST_REMOTE_CODE: TEI and TGI then run their own implementation, not the
   * repository's Python, so the remote-code findings would be wrong. undefined
   * (a Python load, a vllm launch) keeps them.
   */
  remoteCodeRuns?: boolean;
  /** neurarch.com/changes/index.json `lanes` rows with `lane: 'security'` (remote code moved, a code-loading config field appeared). */
  securityRecorded?: Array<{ id: string; kind: string; date: string; sentence: string; commit?: string | null; lane?: string }> | null;
  /** config.json as served at main and at the pin (the API's `config` drops most fields). */
  rawConfigMain?: Record<string, unknown> | null;
  rawConfigPin?: Record<string, unknown> | null;
}

/** Config fields that name an attention implementation; a value shaped `owner/repo` is a Hub repository whose code is fetched. */
const ATTN_FIELDS = ['_attn_implementation_internal', '_attn_implementation', 'attn_implementation'];
const HUB_REPO = /^[A-Za-z0-9][\w.-]*\/[\w.-]+(?::[\w.-]+)?$/;

/** `[field, value]` pairs in a config (top level and one level of sub-configs) that point code loading at a Hub repository. */
export function attnRepoRefs(cfg: Record<string, unknown> | null | undefined): Array<[string, string]> {
  const out: Array<[string, string]> = [];
  const visit = (o: unknown, prefix: string, depth: number) => {
    if (!o || typeof o !== 'object' || Array.isArray(o)) return;
    for (const [k, v] of Object.entries(o as Record<string, unknown>)) {
      if (ATTN_FIELDS.includes(k) && typeof v === 'string' && HUB_REPO.test(v)) out.push([prefix + k, v]);
      else if (depth < 1 && v && typeof v === 'object') visit(v, `${prefix}${k}.`, depth + 1);
    }
  };
  visit(cfg, '', 0);
  return out;
}

/**
 * The files whose own `auto_map` the Hub's summary drops. `GET /api/models/{id}` copies four token fields out of
 * tokenizer_config.json and nothing else, so a tokenizer or processor that is Python in the repository (Qwen4:
 * `tokenization_qwen4.Qwen4Tokenizer`) read as "no remote code" and an unpinned load of it was a medium, not a high.
 * Read only when the summary shows no auto_map and the repository root holds Python: one request, on few models.
 */
export const CODE_MAP_FILES = ['tokenizer_config.json', 'processor_config.json', 'preprocessor_config.json'] as const;
export function codeMapFilesToRead(info: HubInfo | null | undefined): string[] {
  if (!info || remoteCodeOf(info).declared) return [];
  const files = (info.siblings ?? []).map((x) => x.rfilename);
  if (!files.some((f) => /^[^/]+\.py$/.test(f))) return [];
  return CODE_MAP_FILES.filter((f) => files.includes(f));
}
/** The summary with the auto_map of each file read (parsed JSON, or null when unread) folded in. */
export function withCodeMaps(info: HubInfo, read: Array<unknown>): HubInfo {
  const maps = read.map((j) => (j && typeof j === 'object' ? (j as { auto_map?: unknown }).auto_map : undefined)).filter((m) => m != null);
  if (!maps.length) return info;
  return { ...info, config: { ...(info.config ?? {}), tokenizer_config: { ...(info.config?.tokenizer_config ?? {}), auto_map: maps } } };
}

const changeUrl = (c: RecordedChange) => c.commit;

/** Findings for one model reference. Ordered by lane, then severity. */
export function assessRef(r: RefInput): ScanFinding[] {
  const out: ScanFinding[] = [];
  const main = r.atMain ?? null;
  const pin = r.pinned ? (r.atPin ?? null) : main;
  const declared = remoteCodeOf(main ?? pin, r.id);
  const code = r.remoteCodeRuns === false ? { declared: false, crossRepo: [] as string[] } : declared;
  const moved = !!(r.pinned && main?.sha && !main.sha.toLowerCase().startsWith(r.pinned.toLowerCase()));

  const pinAbsent = !!(r.pinned && !r.atPin && main);
  if (pinAbsent && r.pinRead === 'missing') {
    out.push({ lane: 'hygiene', severity: 'high', kind: 'pin-not-found', message: `The Hub has no revision ${r.pinned} in ${r.id} (it answers 404 for it, and answers for main): a load or a launch pinned to it fails before it starts. A typo, or a commit removed from the history.`, fix: main?.sha ? `Pin a commit the repository has; main points at ${main.sha}.` : 'Pin a 40-character commit the repository has.', url: `https://huggingface.co/${r.id}/commits/main` });
  } else if (pinAbsent && r.pinRead === 'unread') {
    out.push({ lane: 'hygiene', severity: 'low', kind: 'unreadable', message: `The Hub did not answer for the pinned revision ${(r.pinned ?? '').slice(0, 12)} (rate limiting or unreachable), so nothing at the pin was checked.` });
  }

  // ── security ──
  if (code.declared && !r.pinned) {
    out.push({ lane: 'security', severity: 'high', kind: 'remote-code-unpinned', message: `Loads Python from the model repository (auto_map) and is not pinned: with trust_remote_code, whatever ${r.id} has on main runs in your process.`, fix: `Pin revision= to a commit you have read${code.crossRepo.length ? `, and code_revision= for ${code.crossRepo.join(', ')}` : ''}.` });
  }
  if (code.crossRepo.length && r.codeRevision !== true) {
    out.push({ lane: 'security', severity: r.pinned ? 'high' : 'medium', kind: 'remote-code-cross-repo', message: `Its auto_map imports code from ${code.crossRepo.join(', ')}. Loaded with trust_remote_code=True, transformers pins that code only with code_revision=; revision= alone pins ${r.id} and still loads the other repository's main.`, fix: `Pass code_revision=<commit of ${code.crossRepo[0]}>, or vendor the module.`, url: 'https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/dynamic_module_utils.py#L595-L602' });
  }
  if (moved && r.atPin && main) {
    const files = codeChanged(r.atPin, main);
    if (files.length) out.push({ lane: 'security', severity: 'high', kind: 'remote-code-changed', message: `Python in the repository changed since your pin: ${files.join(', ')}. Moving the pin runs different code.`, fix: `Read the diff before moving the pin: https://huggingface.co/${r.id}/compare (or git diff ${r.pinned!.slice(0, 12)} main in a clone).` });
  }
  const fmtNow = weightFormat(main ?? pin);
  if (fmtNow === 'pickle-only') {
    const was = r.pinned && r.atPin ? weightFormat(r.atPin) : null;
    out.push({ lane: 'security', severity: was === 'safetensors' ? 'high' : 'medium', kind: was === 'safetensors' ? 'weights-to-pickle' : 'weights-pickle-only', message: was === 'safetensors' ? 'Weights moved from safetensors to a pickle format (.bin/.pt) since your pin; loading pickle can execute code.' : 'Weights are only in a pickle format (.bin/.pt); loading pickle can execute code (torch.load weights_only was bypassed in CVE-2025-32434, fixed in torch 2.6.0).', fix: 'Prefer a safetensors revision, or load with torch>=2.6 and weights_only=True.' });
  }
  const attnNow = attnRepoRefs(r.rawConfigMain ?? (r.pinned ? r.rawConfigPin : null));
  const attnPin = new Set(attnRepoRefs(r.rawConfigPin).map(([k, v]) => `${k}=${v}`));
  for (const [field, repo] of attnNow) {
    const added = r.pinned && r.rawConfigPin && !attnPin.has(`${field}=${repo}`);
    out.push({ lane: 'security', severity: 'high', kind: 'config-remote-attention', message: `config.json${added ? ' gained' : ' sets'} ${field} = "${repo}"${added ? ' since your pin' : ''}: a Hub repository named as the attention implementation. transformers before 5.3.0 downloads and runs that repository's code on load, with trust_remote_code=False (CVE-2026-4372).`, fix: 'Use transformers >= 5.3.0, and read why a model config names another repository before loading it.', url: 'https://github.com/advisories/GHSA-29pf-2h5f-8g72' });
  }
  const pinDate = r.pinned ? r.atPin?.lastModified : undefined;
  for (const l of r.securityRecorded ?? []) {
    if (l.lane !== 'security' || l.id !== r.id) continue;
    if (r.pinned && (!pinDate || l.date <= pinDate)) continue; // before the pin, or the pin's date is unknown: claim nothing
    if (l.kind === 'remote-code-config' && attnNow.length) continue; // already reported from the config itself
    if (l.kind === 'remote-code' && r.pinned && moved) continue; // remote-code-changed names the files
    const held = l.kind === 'remote-code-repo' && r.codeRevision === true;
    out.push({ lane: 'security', severity: held ? 'low' : l.kind === 'remote-code-config' || (l.kind === 'remote-code-repo' && r.pinned) ? 'high' : 'medium', kind: `recorded-${l.kind}`, message: `${l.date.slice(0, 10)}: ${l.sentence}${held ? ' Your code_revision holds the code you pinned.' : ''}`, ...(l.commit ? { url: l.commit } : {}) });
  }
  const since = recordedSince(r.recorded ?? [], r.id, r.pinned, r.atPin?.lastModified);
  const relevant = (since ?? []).filter((c) => !c.formatOnly);
  const triggers = relevant.flatMap((c) => (c.safety ?? []).filter((s) => TRIGGER_KINDS.has(s.kind)).map(() => c));
  for (const c of [...new Set(triggers)]) {
    out.push({ lane: 'security', severity: 'medium', kind: 'template-trigger-branch', message: `${c.date.slice(0, 10)}: the chat template gained a branch on a literal string, the shape published template backdoors use. Not evidence of one; read it. ${c.sentence}`, url: changeUrl(c) });
  }

  // ── behavior ──
  if (!r.pinned) {
    out.push({ lane: 'hygiene', severity: 'medium', kind: 'unpinned', message: `Not pinned to a commit: every run loads whatever ${r.id} has on main that day.`, fix: main?.sha ? `revision="${main.sha}"` : 'Pin revision= to a 40-character commit.' });
  }
  if (r.templateVerdict === 'different') {
    out.push({ lane: 'behavior', severity: 'high', kind: 'template-render-changed', message: 'The chat template at main renders a different prompt than at your pin (system, multi-turn or tool-call conversation).', fix: `npx neurarch template-check ${r.id} --from ${r.pinned?.slice(0, 12)}` });
  }
  if (moved && r.atPin && main) {
    // What the Hub itself says differs between the pin and main, whether or not the model is in the recorded history.
    const d = filesDiffer(r.atPin, main);
    if (d) {
      const list = (fs: string[]) => fs.slice(0, 4).join(', ') + (fs.length > 4 ? ` +${fs.length - 4}` : '');
      const of = (cls: FileClass, fs: string[]) => fs.filter((f) => fileClass(f) === cls);
      const weights = [...of('weights', d.changed), ...of('weights', d.removed)];
      const tok = [...of('tokenizer', d.changed), ...of('tokenizer', d.added), ...of('tokenizer', d.removed)];
      const cfg = of('config', d.changed);
      const lic = [...of('licence', d.changed), ...of('licence', d.added)];
      if (weights.length) out.push({ lane: 'behavior', severity: 'high', kind: 'weights-changed', message: `Weight files differ between your pin and main: ${list(weights)}. Moving the pin loads different weights under the same name.`, fix: 'Re-run your evaluation at the new commit before moving the pin.' });
      if (tok.length || cfg.length) out.push({ lane: 'behavior', severity: 'medium', kind: 'files-changed', message: `Changed since your pin: ${list([...tok, ...cfg])}.${r.templateVerdict === 'same' ? ' The chat template still renders the same prompt on the fixed conversations.' : ''}` });
      if (lic.length) out.push({ lane: 'hygiene', severity: 'medium', kind: 'licence-file-changed', message: `The licence text changed since your pin (${list(lic)}). Read it before moving the pin.` });
      const model = [...d.changed, ...d.added, ...d.removed].filter((f) => fileClass(f) !== 'other');
      if (!model.length) {
        const rest = [...d.changed, ...d.added, ...d.removed];
        out.push({ lane: 'hygiene', severity: 'low', kind: 'pin-behind-docs-only', message: `main has moved since your pin, and no model file differs${rest.length ? ` (only ${list(rest)})` : ''}. Moving the pin loads the same weights, tokenizer, config and code.` });
      }
    }
  }
  for (const c of relevant) {
    const eos = c.consequence?.eos != null;
    const render = c.templateRender?.verdict === 'rendering-changed';
    const sev: ScanSeverity = eos || render ? 'high' : c.classes.some((k) => k === 'structural' || k === 'tokenizer' || k === 'generation-defaults' || k === 'template') ? 'medium' : 'low';
    if (r.pinned) out.push({ lane: 'behavior', severity: sev, kind: `upstream-${c.classes[0] ?? 'change'}`, message: c.sentence, url: changeUrl(c) });
  }
  if (!r.pinned && relevant.length) {
    const last = relevant[relevant.length - 1];
    out.push({ lane: 'behavior', severity: 'low', kind: 'upstream-history', message: `${relevant.length} recorded upstream change${relevant.length === 1 ? '' : 's'} to ${r.id}; the latest, ${last.date.slice(0, 10)}: ${last.sentence}`, url: `https://www.neurarch.com/changes/` });
  }
  if (r.pinned && !moved && main?.sha) {
    out.push({ lane: 'hygiene', severity: 'low', kind: 'pin-current', message: 'Pinned at the commit main points at now.' });
  }
  if (r.pinned && since === null && r.tracked && !(pinAbsent && r.pinRead)) {
    out.push({ lane: 'behavior', severity: 'low', kind: 'pin-not-located', message: 'The pinned commit is not in the recorded history and its date could not be read, so recorded changes since it are not listed.' });
  }
  const rank = { security: 0, behavior: 1, hygiene: 2 } as const;
  const sevRank = { high: 0, medium: 1, low: 2 } as const;
  return out.sort((a, b) => rank[a.lane] - rank[b.lane] || sevRank[a.severity] - sevRank[b.severity]);
}

/** Exit code: 1 when any high finding exists. */
export const scanExitCode = (all: ScanFinding[][]) => (all.some((fs) => fs.some((f) => f.severity === 'high')) ? 1 : 0);


// ── --fix: hold the code you run today ──────────────────────────────────────

/** The index just past the `)` matching the `(` at `open`, skipping strings and comments; -1 when unbalanced. */
function matchParen(src: string, open: number): number {
  let depth = 0;
  for (let i = open; i < src.length; i++) {
    const c = src[i];
    if (c === '#') { while (i < src.length && src[i] !== '\n') i++; continue; }
    if (c === '"' || c === "'") {
      const triple = src.startsWith(c.repeat(3), i);
      const d = triple ? c.repeat(3) : c;
      i += d.length;
      while (i < src.length && !src.startsWith(d, i)) { if (src[i] === '\\') i++; i++; }
      i += d.length - 1;
      continue;
    }
    if (c === '(' || c === '[' || c === '{') depth++;
    else if (c === ')' || c === ']' || c === '}') { depth--; if (depth === 0) return i + 1; }
  }
  return -1;
}

/** Add `items` (already rendered `key=value`) as the last arguments of the call spanning [open, close). */
function appendArgs(src: string, open: number, close: number, items: string[]): string {
  const inner = src.slice(open + 1, close - 1);
  let end = close - 1;
  while (end > open + 1 && /\s/.test(src[end - 1])) end--;
  const multiline = inner.includes('\n');
  const trailingComma = src[end - 1] === ',';
  if (!multiline) {
    const sep = end === open + 1 ? '' : trailingComma ? ' ' : ', ';
    return src.slice(0, end) + sep + items.join(', ') + src.slice(end);
  }
  const lastLineStart = src.lastIndexOf('\n', end - 1) + 1;
  const indent = /^\s*/.exec(src.slice(lastLineStart, end))![0];
  const body = items.map((x) => `${indent}${x},`).join('\n');
  return src.slice(0, end) + (trailingComma ? '' : ',') + '\n' + body + src.slice(end);
}

const ST_CALLS = /(^|\.)(SentenceTransformer|CrossEncoder|SparseEncoder)$/;

/**
 * Edit one Python call site so the code it runs is held: `code_revision=`
 * (and `revision=` when the call has none). sentence-transformers forwards
 * code_revision only through `model_kwargs` and `config_kwargs`, so it goes
 * there, merged into a literal dict when one is already written. Returns the
 * new source, or a reason the site was left alone (a `**kwargs` call, a dict
 * built elsewhere): an edit we cannot make safely is reported, never guessed.
 */
export function fixPythonCall(src: string, line: number, api: string, set: { revision?: string; codeRevision?: string }): { src: string } | { skipped: string } {
  const lines = src.split('\n');
  const startOfLine = lines.slice(0, line - 1).reduce((n, l) => n + l.length + 1, 0);
  const name = api.split('.').pop()!;
  const re = new RegExp(`\\b${name}\\s*\\(`, 'g');
  re.lastIndex = startOfLine;
  const m = re.exec(src);
  if (!m || m.index > startOfLine + (lines[line - 1]?.length ?? 0)) return { skipped: `could not find ${api}( at line ${line}` };
  const open = m.index + m[0].length - 1;
  const close = matchParen(src, open);
  if (close < 0) return { skipped: 'unbalanced call' };
  const call = src.slice(open, close);
  if (/\*\*\s*\w/.test(call)) return { skipped: 'the call passes **kwargs; add code_revision where that dict is built' };
  const items: string[] = [];
  if (set.revision && !/\brevision\s*=/.test(call.replace(/code_revision/g, ''))) items.push(`revision="${set.revision}"`);
  let out = src;
  if (set.codeRevision && !/code_revision/.test(call)) {
    if (ST_CALLS.test(api)) {
      for (const kw of ['model_kwargs', 'config_kwargs']) {
        const k = new RegExp(`\\b${kw}\\s*=\\s*`).exec(call);
        if (k) {
          const at = open + k.index + k[0].length;
          if (out[at] !== '{') return { skipped: `${kw} is not a literal dict; add "code_revision": "${set.codeRevision}" to it` };
          out = out.slice(0, at + 1) + `"code_revision": "${set.codeRevision}", ` + out.slice(at + 1);
        } else items.push(`${kw}={"code_revision": "${set.codeRevision}"}`);
      }
    } else items.push(`code_revision="${set.codeRevision}"`);
  }
  if (!items.length && out === src) return { skipped: 'already holds both' };
  const close2 = matchParen(out, open);
  return { src: items.length ? appendArgs(out, open, close2, items) : out };
}

/** Same for a shell launch (`vllm serve`): append the flags to the logical line. */
export function fixShellLine(src: string, line: number, set: { revision?: string; codeRevision?: string }): { src: string } | { skipped: string } {
  const lines = src.split('\n');
  let end = line - 1;
  while (end < lines.length - 1 && /\\\s*$/.test(lines[end])) end++;
  const logical = lines.slice(line - 1, end + 1).join('\n');
  const add: string[] = [];
  if (set.revision && !/--revision\b/.test(logical)) add.push(`--revision ${set.revision}`);
  if (set.codeRevision && !/--code-revision\b/.test(logical)) add.push(`--code-revision ${set.codeRevision}`);
  if (!add.length) return { skipped: 'already holds both' };
  const l = lines[end];
  const cm = /\s+#.*$/.exec(l);
  const body = cm ? l.slice(0, cm.index) : l;
  lines[end] = `${body.replace(/\s+$/, '')} ${add.join(' ')}${cm ? cm[0] : ''}`;
  return { src: lines.join('\n') };
}

// ── --bom: CycloneDX 1.6 with the findings mapped to NIST ──────────────────

/** Which recommendation each finding kind is evidence for. Recommendations, not requirements, and the BOM says so. */
export const NIST_MAP: Record<string, string[]> = {
  security: ['NIST SP 800-218A PW.4.4 (verify integrity, provenance and security of acquired AI models; scan for malicious content before use)'],
  behavior: ['NIST SP 800-218A PW.4.4 (verify acquired AI components, including configuration parameters, before use)'],
  hygiene: ['NIST SP 800-218A PS.3.1 (version and track AI models in asset inventories)', 'NIST AI 600-1 GV-1.6-003 (record versions of underlying models)'],
};
const CVE_OF: Record<string, string> = { 'config-remote-attention': 'CVE-2026-4372', 'weights-pickle-only': 'CVE-2025-32434', 'weights-to-pickle': 'CVE-2025-32434' };

export interface BomModel {
  id: string;
  pinned?: string;
  mainSha?: string | null;
  sites: string[];
  codeRepos?: Array<{ id: string; sha?: string | null; held: boolean }>;
  findings: ScanFinding[];
}

const purl = (id: string, sha?: string | null) => `pkg:huggingface/${id}${sha ? `@${sha.toLowerCase()}` : ''}`;

/** A CycloneDX 1.6 BOM for the models a repository pulls. Pure: the caller passes the clock and the serial. */
export function scanBom(models: BomModel[], meta: { tool: string; version: string; timestamp: string; serial: string }) {
  const components: Array<Record<string, unknown>> = [];
  const dependencies: Array<{ ref: string; dependsOn: string[] }> = [];
  const vulnerabilities: Array<Record<string, unknown>> = [];
  const seen = new Set<string>();
  for (const m of models) {
    const ref = purl(m.id, m.pinned ?? m.mainSha);
    if (seen.has(ref)) continue;
    seen.add(ref);
    components.push({
      'bom-ref': ref, type: 'machine-learning-model', name: m.id, version: m.pinned ?? (m.mainSha ? `main@${m.mainSha}` : 'main'), purl: ref,
      externalReferences: [{ type: 'distribution', url: `https://huggingface.co/${m.id}${m.pinned ? `/tree/${m.pinned}` : ''}` }],
      properties: [
        { name: 'neurarch:pinned', value: m.pinned ? 'true' : 'false' },
        ...(m.mainSha ? [{ name: 'neurarch:upstreamMain', value: m.mainSha }] : []),
        ...m.sites.map((s) => ({ name: 'neurarch:callSite', value: s })),
      ],
    });
    const deps: string[] = [];
    for (const c of m.codeRepos ?? []) {
      const cref = purl(c.id, c.sha);
      deps.push(cref);
      if (!seen.has(cref)) {
        seen.add(cref);
        components.push({ 'bom-ref': cref, type: 'library', name: c.id, version: c.sha ?? 'main', purl: cref, description: 'Python modules imported through auto_map from another repository', properties: [{ name: 'neurarch:codeRevisionHeld', value: c.held ? 'true' : 'false' }] });
      }
    }
    if (deps.length) dependencies.push({ ref, dependsOn: deps });
    for (const f of m.findings) {
      if (f.kind === 'pin-current') continue;
      const cve = CVE_OF[f.kind];
      vulnerabilities.push({
        'bom-ref': `${ref}#${f.kind}-${vulnerabilities.length}`,
        id: cve ?? `NEURARCH-${f.kind}`,
        source: cve ? { name: 'NVD', url: `https://nvd.nist.gov/vuln/detail/${cve}` } : { name: 'neurarch', url: 'https://www.neurarch.com/changes/' },
        ratings: [{ severity: f.severity === 'high' ? 'high' : f.severity === 'medium' ? 'medium' : 'low', method: 'other' }],
        description: f.message,
        ...(f.fix ? { recommendation: f.fix } : {}),
        affects: [{ ref }],
        properties: [{ name: 'neurarch:lane', value: f.lane }, ...NIST_MAP[f.lane].map((v) => ({ name: 'neurarch:maps-to', value: v })), ...(f.url ? [{ name: 'neurarch:evidence', value: f.url }] : [])],
      });
    }
  }
  return {
    bomFormat: 'CycloneDX', specVersion: '1.6', serialNumber: meta.serial, version: 1,
    metadata: {
      timestamp: meta.timestamp,
      tools: { components: [{ type: 'application', name: meta.tool, version: meta.version }] },
      properties: [
        { name: 'neurarch:maps-to', value: 'NIST SP 800-218A PS.3.2 (provenance data for all components, e.g. in an SBOM)' },
        { name: 'neurarch:maps-to', value: 'NIST AI 600-1 GV-1.6-003 (inventory records versions of underlying models)' },
        { name: 'neurarch:note', value: 'The NIST items are recommendations. This BOM is evidence toward them, not a certification. Lanes: security = code that runs on load or weights that can execute; behavior = what the model receives changed, not a vulnerability; hygiene = not pinned.' },
      ],
    },
    components, dependencies, vulnerabilities,
  };
}
