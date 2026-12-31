/**
 * The waiver engine: settle each waiver's dates, decide whether it is valid
 * and in force, and match it to findings.
 *
 * Trivy's `.trivyignore.yaml` and Snyk's `.snyk` both treat a waiver with no
 * expiry as permanent, and Snyk's own docs note that a date it cannot read also
 * makes the ignore permanent. Here neither can happen:
 *
 * - `expires` missing or unreadable -> `created + 30 days`, and an info finding
 *   says the default was taken, so nobody believes they wrote a date they did not.
 * - `created` missing -> the git blame date of the waiver's line, else the first
 *   run that saw it (recorded by the caller, so it does not move), else today,
 *   recorded. Never "now" on every parse, which would renew the waiver forever.
 * - No owner or no reason -> the waiver does not apply, and says why. An
 *   unowned exception is the one nobody renews or removes.
 * - Expired -> the finding it covered is back, and the expiry is a finding too.
 *
 * Time comes from `deps.now`, never from `Date.now()` directly, so tests pin
 * the clock instead of sleeping (Trivy reads its clock from the context for the
 * same reason).
 */
import { DATE, isValidDate } from './schema';
import { stableHash } from './hash';
import type { EvalContext, Finding, ResolvedWaiver, WaiverInput } from './types';

export const DEFAULT_WAIVER_DAYS = 30;

export interface WaiverDeps {
  now: () => Date;
  /** YYYY-MM-DD of the commit that last touched the waiver's line, or null. */
  createdFromBlame?: (w: WaiverInput) => string | null;
  /** The date a waiver with this key was first seen, from the caller's store. */
  firstSeen?: (key: string) => string | null;
  /** Record a first-seen date; called at most once per key per run. */
  recordFirstSeen?: (key: string, date: string) => void;
}

export const today = (now: Date) => now.toISOString().slice(0, 10);

export function addDays(date: string, days: number): string {
  const d = new Date(`${date}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

/** The identity of a waiver: what it covers and where it is written, not its dates. */
export function waiverKey(w: WaiverInput): string {
  return stableHash([w.rule, w.model ?? '', w.path ?? '', w.cluster ?? '', w.origin.kind, w.origin.file ?? w.origin.preset ?? ''].join('\u0000'));
}

function where(w: WaiverInput): string {
  if (w.origin.kind === 'inline') return `${w.origin.file}:${w.origin.line}`;
  if (w.origin.kind === 'preset') return `preset ${w.origin.preset}`;
  return `${w.origin.file ?? '.neurarch.yml'}${w.origin.line ? `:${w.origin.line}` : ''}`;
}

function scopeText(w: WaiverInput): string {
  const s = [w.model && `model ${w.model}`, w.path && `path ${w.path}`, w.cluster && `cluster ${w.cluster}`].filter(Boolean);
  return s.length ? s.join(', ') : 'everywhere';
}

function policyFinding(w: WaiverInput, rule: string, severity: Finding['severity'], title: string, detail: string, fix: string): Finding {
  return {
    checker: 'policy', rule, severity, title, detail, fix,
    path: w.origin.kind === 'preset' ? undefined : w.origin.file,
    line: w.origin.line,
  };
}

export function resolveWaivers(inputs: WaiverInput[], deps: WaiverDeps): { waivers: ResolvedWaiver[]; findings: Finding[] } {
  const now = today(deps.now());
  const findings: Finding[] = [];
  const waivers: ResolvedWaiver[] = [];
  for (const w of inputs) {
    const key = waiverKey(w);
    const problems: string[] = [];

    let created: string | undefined;
    let createdSource: ResolvedWaiver['createdSource'] = 'written';
    if (w.created != null && !isValidDate(w.created)) problems.push(`created ${JSON.stringify(w.created)} is not a YYYY-MM-DD date`);
    if (isValidDate(w.created)) created = w.created;
    if (!created) {
      const b = deps.createdFromBlame?.(w);
      if (isValidDate(b ?? undefined)) { created = b!; createdSource = 'git-blame'; }
    }
    if (!created) {
      const f = deps.firstSeen?.(key);
      if (isValidDate(f ?? undefined)) { created = f!; createdSource = 'first-seen'; }
    }
    if (!created) {
      created = now;
      createdSource = 'today';
      deps.recordFirstSeen?.(key, now);
    }

    let expires: string;
    let expiresSource: ResolvedWaiver['expiresSource'] = 'written';
    // A written expiry is a date someone chose. Only a written `created` after it can contradict it (a typo
    // to flag); a created date the run derived (git blame, first seen, today) cannot, so an expiry already
    // past stays past instead of being revived as created + 30 days.
    if (isValidDate(w.expires) && (w.expires >= created || createdSource !== 'written')) {
      expires = w.expires;
    } else {
      expires = addDays(created, DEFAULT_WAIVER_DAYS);
      expiresSource = 'defaulted';
      const why = w.expires == null ? 'has no expiry'
        : !DATE.test(w.expires) || !isValidDate(w.expires) ? `has an expiry ${JSON.stringify(w.expires)} that is not a YYYY-MM-DD date`
        : `expires ${w.expires}, before it was created (${created})`;
      findings.push(policyFinding(w, 'policy/waiver-expiry-defaulted', 'info',
        `Waiver for ${w.rule} ${why}: it applies until ${expires} (created + ${DEFAULT_WAIVER_DAYS} days)`,
        `Written at ${where(w)}; created ${created} (${createdSource === 'written' ? 'as written' : createdSource === 'git-blame' ? 'from git blame' : createdSource === 'first-seen' ? 'first seen by a run' : 'today, now recorded'}). A waiver never applies forever.`,
        `Write \`expires: ${expires}\` (or another date) on the waiver.`));
    }

    if (!w.owner?.trim()) problems.push('no owner');
    if (!w.reason?.trim()) problems.push('no reason');
    const invalid = !w.owner?.trim() || !w.reason?.trim() ? problems.filter((p) => p === 'no owner' || p === 'no reason').join(' and ') : undefined;
    if (problems.length) {
      findings.push(policyFinding(w, 'policy/waiver-invalid', 'warn',
        `Waiver for ${w.rule} at ${where(w)}: ${problems.join('; ')}${invalid ? '; it does not apply' : ''}`,
        invalid ? 'A waiver needs an owner (who renews or removes it) and a reason (why the finding is accepted). Without them it is ignored and the finding it covered still counts.' : 'The date was ignored and the next source was used.',
        invalid ? 'Add `owner:` and `reason:` to the waiver.' : 'Write the date as YYYY-MM-DD.'));
    }

    // In force through the whole of its expiry day (UTC).
    const expired = now > expires;
    if (expired && !invalid) {
      findings.push(policyFinding(w, 'policy/waiver-expired', 'warn',
        `Waiver for ${w.rule} (${scopeText(w)}) expired on ${expires}`,
        `Owner ${w.owner}; reason: ${w.reason}. Written at ${where(w)}. The findings it covered count again.`,
        `Renew it with a new \`expires:\` if the reason still holds, or remove it.`));
    }
    waivers.push({ ...w, created, createdSource, expires, expiresSource, invalid, expired, key });
  }
  return { waivers, findings };
}

/** `*` within a segment, `**` across segments, `?` one character. */
export function globToRegExp(glob: string): RegExp {
  let re = '';
  for (let i = 0; i < glob.length; i++) {
    const c = glob[i];
    if (c === '*') {
      if (glob[i + 1] === '*') {
        i++;
        if (glob[i + 1] === '/') { i++; re += '(?:.*/)?'; } else re += '.*';
      } else re += '[^/]*';
    } else if (c === '?') re += '[^/]';
    else re += c.replace(/[.+^${}()|[\]\\]/g, '\\$&');
  }
  return new RegExp(`^${re}$`, 'i');
}

const globMatch = (glob: string | undefined, value: string | undefined) =>
  glob == null || glob === '*' || glob === '**' || (value != null && globToRegExp(glob).test(value));

function ruleMatches(waiverRule: string, rule: string): boolean {
  if (waiverRule === rule) return true;
  if (waiverRule.endsWith('/*')) return rule.startsWith(waiverRule.slice(0, -1));
  return false;
}

/**
 * The waiver in force for this finding, if any. `policy/*` findings are never
 * waivable: a waiver that silences its own expiry would be permanent again.
 */
export function matchWaiver(waivers: ResolvedWaiver[], f: Finding, ctx: EvalContext): ResolvedWaiver | undefined {
  if (f.rule.startsWith('policy/')) return undefined;
  const model = f.model ?? ctx.model;
  const path = f.path ?? ctx.path;
  return waivers.find((w) => {
    if (w.invalid || w.expired) return false;
    if (!ruleMatches(w.rule, f.rule)) return false;
    // An inline waiver lives in a file and covers runs checked from that file.
    if (w.origin.kind === 'inline' && w.origin.file !== path) return false;
    return globMatch(w.model, model) && globMatch(w.path, path) && globMatch(w.cluster, ctx.cluster);
  });
}
