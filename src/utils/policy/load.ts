/**
 * Read `.neurarch.yml`, resolve its `extends` chain, and merge it into one
 * effective `Policy`.
 *
 * Preset references (grammar designed here; Renovate's AGPL resolver was read
 * for the idea of a source prefix, a `//path` and a `#tag`, and no code was
 * taken):
 *
 *   neurarch>strict                      built in, no network
 *   local>policies/ml.yml                a file, relative to the file that names it
 *   github>acme/neurarch-policy          default.yml (then .neurarch.yml) at the default branch
 *   github>acme/neurarch-policy//gpu.yml#v3   a path at a tag
 *
 * Precedence: presets first, in the order listed, each one's own `extends`
 * before it; the file that names them last. Maps merge key by key, lists
 * (`cards`, `cards_allowed`, `engines`) are replaced, waivers accumulate.
 * `ignore_presets` in the root file skips a reference wherever it appears.
 *
 * The network is never touched here: `PresetSource` is injected, and the CLI
 * passes one that fetches; tests pass a map.
 */
import { parseDocument, LineCounter, isSeq, type Node as YamlNode } from 'yaml';
import { readPolicyDoc, waiverFromDoc, type PolicyDoc } from './schema';
import { BUILTIN_PRESETS, RULE_RENAMES } from './builtinPresets';
import { CHECKERS, type Finding, type Policy, type WaiverInput } from './types';

export interface PresetRef {
  kind: 'neurarch' | 'local' | 'github';
  raw: string;
  name?: string;
  path?: string;
  org?: string;
  repo?: string;
  tag?: string;
}

export interface PresetSource {
  /** Read a local file by absolute or repo-relative path. */
  readLocal(path: string): Promise<string>;
  /** Fetch a file from a GitHub repo at a ref (undefined: default branch). */
  fetchGithub(ref: { org: string; repo: string; path: string; tag?: string }): Promise<string>;
}

export function parsePresetRef(raw: string): PresetRef | null {
  const s = raw.trim();
  let m = /^neurarch>([a-z0-9-]+)$/.exec(s);
  if (m) return { kind: 'neurarch', raw: s, name: m[1] };
  m = /^local>(.+)$/.exec(s);
  if (m) return { kind: 'local', raw: s, path: m[1] };
  m = /^github>([\w.-]+)\/([\w.-]+)(?:\/\/([^#\s]+))?(?:#(\S+))?$/.exec(s);
  if (m) return { kind: 'github', raw: s, org: m[1], repo: m[2], path: m[3], tag: m[4] };
  return null;
}

const withExt = (p: string) => (/\.(ya?ml|json)$/i.test(p) ? p : `${p}.yml`);

function dirOf(p: string): string {
  const i = p.lastIndexOf('/');
  return i < 0 ? '' : p.slice(0, i);
}

function joinPath(base: string, rel: string): string {
  if (rel.startsWith('/')) return rel;
  const parts = (base ? `${base}/${rel}` : rel).split('/');
  const out: string[] = [];
  for (const p of parts) {
    if (p === '..') out.pop();
    else if (p !== '.' && p !== '') out.push(p);
  }
  return (base.startsWith('/') ? '/' : '') + out.join('/');
}

/** Parse YAML text into a validated document, with the line of each waiver. */
export function parsePolicyText(text: string, label: string): { doc?: PolicyDoc; errors: string[] } {
  const lc = new LineCounter();
  const ydoc = parseDocument(text, { lineCounter: lc, prettyErrors: false, uniqueKeys: true });
  if (ydoc.errors.length) {
    return { errors: ydoc.errors.map((e) => `${label}: YAML: ${e.message.split('\n')[0]}${e.linePos?.[0] ? ` (line ${e.linePos[0].line})` : ''}`) };
  }
  const lines: number[] = [];
  const ws = ydoc.get('waivers', true) as YamlNode | undefined;
  if (ws && isSeq(ws)) {
    for (const item of ws.items) {
      const r = (item as YamlNode | null)?.range;
      lines.push(r ? lc.linePos(r[0]).line : 0);
    }
  }
  const raw = text.trim() === '' ? {} : ydoc.toJS();
  const r = readPolicyDoc(raw, lines);
  return r.doc ? r : { errors: r.errors.map((e) => `${label}: ${e}`) };
}

interface Loaded { doc: PolicyDoc; origin: WaiverInput['origin']; ref: string }

const MAX_DEPTH = 8;

/**
 * Walk `extends` depth first. Returns the documents in merge order (deepest
 * preset first, the root file last).
 */
async function collect(
  doc: PolicyDoc,
  origin: WaiverInput['origin'],
  ref: string,
  baseDir: string,
  src: PresetSource,
  ignore: Set<string>,
  stack: string[],
  cache: Map<string, PolicyDoc>,
  errors: string[],
): Promise<Loaded[]> {
  const out: Loaded[] = [];
  for (const e of doc.extends) {
    if (ignore.has(e)) continue;
    const pr = parsePresetRef(e);
    if (!pr) { errors.push(`${ref}: cannot read preset reference ${JSON.stringify(e)}`); continue; }
    const key = pr.kind === 'local' ? `local>${joinPath(baseDir, pr.path!)}` : pr.raw;
    if (stack.includes(key)) { errors.push(`${ref}: preset cycle ${[...stack, key].join(' -> ')}`); continue; }
    if (stack.length >= MAX_DEPTH) { errors.push(`${ref}: presets nest deeper than ${MAX_DEPTH}`); continue; }
    let child = cache.get(key);
    let childDir = baseDir;
    if (pr.kind === 'local') childDir = dirOf(joinPath(baseDir, pr.path!));
    if (!child) {
      let text: string | undefined;
      try {
        if (pr.kind === 'neurarch') {
          text = BUILTIN_PRESETS[pr.name!];
          if (text == null) { errors.push(`${ref}: no built-in preset ${pr.raw} (built in: ${Object.keys(BUILTIN_PRESETS).map((n) => `neurarch>${n}`).join(', ')})`); continue; }
        } else if (pr.kind === 'local') {
          text = await src.readLocal(joinPath(baseDir, withExt(pr.path!)));
        } else {
          const paths = pr.path ? [withExt(pr.path)] : ['default.yml', '.neurarch.yml'];
          let lastErr: unknown;
          for (const p of paths) {
            try { text = await src.fetchGithub({ org: pr.org!, repo: pr.repo!, path: p, tag: pr.tag }); break; } catch (err) { lastErr = err; }
          }
          if (text == null) throw lastErr ?? new Error('not found');
        }
      } catch (err) {
        errors.push(`${ref}: cannot read preset ${pr.raw}: ${(err as Error)?.message ?? err}`);
        continue;
      }
      const parsed = parsePolicyText(text, pr.raw);
      if (!parsed.doc) { errors.push(...parsed.errors); continue; }
      child = parsed.doc;
      cache.set(key, child);
    }
    const childOrigin: WaiverInput['origin'] = pr.kind === 'local'
      ? { kind: 'preset', preset: pr.raw, file: joinPath(baseDir, withExt(pr.path!)) }
      : { kind: 'preset', preset: pr.raw };
    out.push(...await collect(child, childOrigin, pr.raw, childDir, src, ignore, [...stack, key], cache, errors));
  }
  out.push({ doc, origin, ref });
  return out;
}

export interface LoadResult {
  policy?: Policy;
  errors: string[];
  /** Findings about the policy file itself (renamed rules, unknown checkers). */
  findings: Finding[];
}

/**
 * Load a policy from its text. `file` is the repo-relative path it was read
 * from (waivers point at it, `local>` resolves against its directory).
 */
export async function loadPolicy(text: string, file: string, src: PresetSource): Promise<LoadResult> {
  const root = parsePolicyText(text, file);
  if (!root.doc) return { errors: root.errors, findings: [] };
  const errors: string[] = [];
  const chain = await collect(root.doc, { kind: 'policy', file }, file, dirOf(file), src, new Set(root.doc.ignore_presets), [file], new Map(), errors);
  if (errors.length) return { errors, findings: [] };
  return mergeChain(chain, file);
}

function mergeChain(chain: Loaded[], file: string): LoadResult {
  const findings: Finding[] = [];
  const policy: Policy = { version: 1, defaults: {}, rules: {}, budget: {}, engines: [], waivers: [], renamed_rules: { ...RULE_RENAMES }, presets: [], file };
  for (const { doc, origin, ref } of chain) {
    if (origin.kind === 'preset') policy.presets.push(ref);
    Object.assign(policy.defaults, doc.defaults);
    Object.assign(policy.rules, doc.rules);
    Object.assign(policy.budget, doc.budget);
    if (doc.engines) policy.engines = [...doc.engines];
    Object.assign(policy.renamed_rules, doc.renamed_rules);
    for (const w of doc.waivers) policy.waivers.push(waiverFromDoc(w, origin));
  }
  // Renames: an override or a waiver written against an old id keeps working.
  const rename = (id: string, where: string, line?: number) => {
    const to = policy.renamed_rules[id];
    if (!to || to === id) return id;
    findings.push({ checker: 'policy', rule: 'policy/rule-renamed', severity: 'info', title: `${id} is now ${to}`, detail: `${where} names ${id}, which was renamed; it is applied as ${to}.`, fix: `Write ${to} in ${where}.`, path: file, line });
    return to;
  };
  const rules: Record<string, Policy['rules'][string]> = {};
  for (const [k, v] of Object.entries(policy.rules)) rules[rename(k, 'rules')] = v;
  policy.rules = rules;
  for (const w of policy.waivers) w.rule = rename(w.rule, w.origin.kind === 'policy' ? 'a waiver' : `a waiver from ${w.origin.preset}`, w.origin.line);
  // A namespace no checker reports under is almost always a typo, and a typo in
  // a waiver is a waiver that silently never applies.
  for (const id of [...Object.keys(policy.rules), ...policy.waivers.map((w) => w.rule)]) {
    const ns = id.split('/')[0];
    if (id !== '*' && !(CHECKERS as readonly string[]).includes(ns)) {
      findings.push({ checker: 'policy', rule: 'policy/unknown-rule', severity: 'warn', title: `${id}: no checker reports under \`${ns}/\``, detail: `Known namespaces: ${CHECKERS.join(', ')}.`, fix: 'Fix the rule id; as written it matches nothing.', path: file });
    }
  }
  return { policy, errors: [], findings };
}
