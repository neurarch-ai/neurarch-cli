/**
 * Baselines: judge only what is new (SonarQube's "new code" idea, at the level
 * of findings rather than lines).
 *
 * `neurarch baseline <command>` runs the command and writes every finding it
 * produced to `.neurarch/baseline.json` as (rule id, fingerprint). Later runs
 * mark a finding whose fingerprint is in the file as `existing`: it is still
 * printed with `--all` and still in SARIF (as `baselineState: unchanged`), but
 * it no longer fails the run. A finding not in the file is `new` and gates.
 *
 * The fingerprint (`neurarchFinding/v1`) is the checker, the rule, the model,
 * the source path and the finding's title with every number replaced by `#`.
 * Numbers are dropped on purpose: "stage 3 needs 85 GB" becoming "stage 3 needs
 * 91 GB" is the same known problem getting worse, not a new one, and a baseline
 * keyed on the number would call every re-estimate new. A different rule, model
 * or file is always new.
 */
import { stableHash } from './hash';
import type { Finding } from './types';

export const BASELINE_PATH = '.neurarch/baseline.json';

export interface BaselineEntry {
  fingerprint: string;
  rule: string;
  checker: string;
  model?: string;
  path?: string;
  title: string;
}

export interface BaselineFile {
  version: 1;
  tool: 'neurarch';
  /** YYYY-MM-DD of the last write. */
  updated: string;
  findings: BaselineEntry[];
}

export function findingFingerprint(f: Pick<Finding, 'checker' | 'rule' | 'model' | 'path' | 'title'>): string {
  const title = f.title.replace(/\d+(?:[.,]\d+)*/g, '#').replace(/\s+/g, ' ').trim();
  return stableHash(['neurarchFinding/v1', f.checker, f.rule, f.model ?? '', f.path ?? '', title].join('\u0000'));
}

export function readBaseline(text: string): { baseline?: BaselineFile; error?: string } {
  let j: unknown;
  try { j = JSON.parse(text); } catch (e) { return { error: `not JSON: ${(e as Error).message}` }; }
  const b = j as Partial<BaselineFile>;
  if (!b || b.version !== 1 || !Array.isArray(b.findings)) return { error: 'not a neurarch baseline (expected version 1 and a findings list)' };
  if (!b.findings.every((e) => e && typeof e.fingerprint === 'string' && typeof e.rule === 'string')) return { error: 'a baseline entry has no fingerprint or rule' };
  return { baseline: b as BaselineFile };
}

/** The scope a run covers: one checker over one model from one file. */
const scopeOf = (e: { checker: string; model?: string; path?: string }) => `${e.checker}\u0000${e.model ?? ''}\u0000${e.path ?? ''}`;

/**
 * Write a run into a baseline. Entries from the scopes this run covered are
 * replaced (a finding that was fixed leaves the baseline); every other scope is
 * kept, so one file can hold the layout run, the serve-check and the data fit.
 * `scopes` lists the scopes that ran even when they produced no finding.
 */
export function mergeBaseline(prev: BaselineFile | undefined, findings: Finding[], scopes: Array<{ checker: string; model?: string; path?: string }>, date: string): BaselineFile {
  const ran = new Set([...scopes.map(scopeOf), ...findings.map(scopeOf)]);
  const kept = (prev?.findings ?? []).filter((e) => !ran.has(scopeOf(e)));
  const seen = new Set<string>();
  const added: BaselineEntry[] = [];
  for (const f of findings) {
    const fingerprint = findingFingerprint(f);
    if (seen.has(fingerprint)) continue;
    seen.add(fingerprint);
    added.push({ fingerprint, rule: f.rule, checker: f.checker, ...(f.model ? { model: f.model } : {}), ...(f.path ? { path: f.path } : {}), title: f.title });
  }
  const all = [...kept, ...added].sort((a, b) => scopeOf(a).localeCompare(scopeOf(b)) || a.rule.localeCompare(b.rule) || a.fingerprint.localeCompare(b.fingerprint));
  return { version: 1, tool: 'neurarch', updated: date, findings: all };
}

export function baselineSet(b: BaselineFile | undefined): Set<string> {
  return new Set((b?.findings ?? []).map((e) => e.fingerprint));
}
