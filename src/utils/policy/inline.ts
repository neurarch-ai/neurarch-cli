/**
 * Inline waivers: a comment in the file a run was checked from (a launch
 * script, an sbatch file, a recipe YAML), read by the same engine as the
 * waivers in `.neurarch.yml`.
 *
 *   # neurarch-ignore: serve/context-over-derived reason="YaRN validated to 64k" owner=@ana expires=2026-12-01
 *   // neurarch-ignore: layout/pipeline-bubble,layout/stage-imbalance owner=@li reason="PP fixed by the cluster"
 *   -- neurarch-ignore: memory/request-does-not-fit owner=ops reason=canary
 *
 * Accepted comment markers: `#`, `//`, `--`. The rule list is comma
 * separated; `key=value` pairs follow, with "double" or 'single' quotes for a
 * value with spaces. Scope is the file it is written in: our findings are about
 * a whole launch, not a line, so a line-level scope (Semgrep's `nosemgrep`)
 * would only pretend to be precise. Without `created=`, the date comes from
 * git blame of the comment's line, exactly as for the policy file.
 *
 * Checkov turns a missing reason into "No comment provided"; here a missing
 * reason or owner makes the waiver not apply, and says so (waivers.ts).
 */
import { RULE_KEY } from './schema';
import type { WaiverInput } from './types';

const LINE = /(?:^|\s)(?:#|\/\/|--)\s*neurarch-ignore\s*:\s*(\S+)(.*)$/i;
const PAIR = /([a-z_]+)\s*=\s*("([^"]*)"|'([^']*)'|(\S+))/gi;

export interface InlineParse {
  waivers: WaiverInput[];
  /** Lines that look like a waiver and cannot be read, with why. */
  problems: Array<{ line: number; message: string }>;
}

export function parseInlineWaivers(text: string, file: string): InlineParse {
  const waivers: WaiverInput[] = [];
  const problems: InlineParse['problems'] = [];
  text.split(/\r\n|\r|\n/).forEach((src, i) => {
    const m = LINE.exec(src);
    if (!m) return;
    const line = i + 1;
    const rules = m[1].split(',').map((r) => r.trim()).filter(Boolean);
    const bad = rules.filter((r) => !RULE_KEY.test(r) || r === '*');
    if (!rules.length || bad.length) {
      problems.push({ line, message: `neurarch-ignore names ${bad.length ? bad.map((b) => JSON.stringify(b)).join(', ') : 'no rule'}; write checker/rule (a bare * is not accepted inline)` });
      return;
    }
    const kv: Record<string, string> = {};
    for (const p of m[2].matchAll(PAIR)) kv[p[1].toLowerCase()] = p[3] ?? p[4] ?? p[5];
    const unknown = Object.keys(kv).filter((k) => !['reason', 'owner', 'expires', 'created', 'model', 'cluster'].includes(k));
    if (unknown.length) problems.push({ line, message: `neurarch-ignore: unknown key ${unknown.join(', ')} (reason, owner, expires, created, model, cluster)` });
    for (const rule of rules) {
      waivers.push({
        rule,
        reason: kv.reason, owner: kv.owner, expires: kv.expires, created: kv.created,
        model: kv.model, cluster: kv.cluster,
        origin: { kind: 'inline', file, line },
      });
    }
  });
  return { waivers, problems };
}
