/**
 * The one decision: given what the checkers found, what does this repo's
 * policy say, and does the run pass?
 *
 * Order, and why:
 * 1. Budget lines add their own findings (they are policy, not checker output).
 * 2. `rules:` sets each finding's level. An exact rule id sets it outright; a
 *    wildcard (`memory/*`, `*`) re-levels only what the checker reported as a
 *    warning or a block, so `"*": warn` makes a repo advisory without turning
 *    every informational note into a warning.
 * 3. Waivers (the file's, its presets', and inline ones from the source file)
 *    mark a finding as accepted until a date, by an owner.
 * 4. The baseline marks a finding the repo already had as existing.
 * 5. A finding gates the run when its level is block, it is not waived, and it
 *    is not in the baseline.
 *
 * Without a policy file the levels are the checkers' own and there are no
 * waivers; a baseline still applies if one exists.
 */
import { budgetFindings } from './adapters';
import { baselineSet, findingFingerprint, type BaselineFile } from './baseline';
import { matchWaiver, resolveWaivers, type WaiverDeps } from './waivers';
import type { BudgetFacts, EvalContext, Finding, Judged, Policy, ResolvedWaiver, RuleLevel, WaiverInput } from './types';

export function levelFor(rules: Record<string, RuleLevel> | undefined, f: Finding): RuleLevel {
  if (!rules) return f.severity;
  if (rules[f.rule]) return rules[f.rule];
  if (f.severity === 'info') return 'info';
  const ns = `${f.rule.split('/')[0]}/*`;
  return rules[ns] ?? rules['*'] ?? f.severity;
}

export interface EvaluateInput {
  policy?: Policy;
  findings: Finding[];
  facts?: BudgetFacts[];
  /** Waivers from comments in the source file. */
  inline?: WaiverInput[];
  /** Findings about the policy or the source file (load, inline parse). */
  policyFindings?: Finding[];
  baseline?: BaselineFile;
  ctx: EvalContext;
}

export interface Evaluation {
  judged: Judged[];
  waivers: ResolvedWaiver[];
  exitCode: 0 | 1;
  counts: { gating: number; waived: number; existing: number; off: number; total: number };
}

export function evaluate(input: EvaluateInput, deps: WaiverDeps): Evaluation {
  const { policy, ctx } = input;
  const budget = budgetFindings(policy, input.facts ?? [], ctx);
  const resolved = resolveWaivers([...(policy?.waivers ?? []), ...(input.inline ?? [])], deps);
  const all: Finding[] = [...input.findings, ...budget, ...(input.policyFindings ?? []), ...resolved.findings];
  const known = baselineSet(input.baseline);

  const judged: Judged[] = all.map((f) => {
    const effective = levelFor(policy?.rules, f);
    const w = effective === 'off' ? undefined : matchWaiver(resolved.waivers, f, ctx);
    const fingerprint = findingFingerprint({ ...f, model: f.model ?? ctx.model, path: f.path ?? ctx.path });
    // Policy findings describe the policy file itself; a baseline written
    // while a waiver was fresh must not hide that it has since expired.
    const baseline: Judged['baseline'] = input.baseline && !f.rule.startsWith('policy/') ? (known.has(fingerprint) ? 'existing' : 'new') : undefined;
    return {
      ...f,
      effective,
      fingerprint,
      ...(w ? { waiver: { owner: w.owner!, reason: w.reason!, expires: w.expires, kind: w.origin.kind, file: w.origin.file, line: w.origin.line } } : {}),
      ...(baseline ? { baseline } : {}),
      gates: effective === 'block' && !w && baseline !== 'existing',
    };
  });

  const counts = {
    gating: judged.filter((j) => j.gates).length,
    waived: judged.filter((j) => j.waiver).length,
    existing: judged.filter((j) => j.baseline === 'existing').length,
    off: judged.filter((j) => j.effective === 'off').length,
    total: judged.length,
  };
  return { judged, waivers: resolved.waivers, exitCode: counts.gating ? 1 : 0, counts };
}
