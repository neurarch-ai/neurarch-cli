/**
 * SARIF 2.1.0 for every pre-check (layout, serve-check, data fit, memory plan,
 * lint, change gate, budget lines, and the policy file's own findings), in the
 * shape GitHub code scanning reads.
 *
 * - One run per invocation, `automationDetails.id = neurarch/<command>/<scope>/`,
 *   so two runs over two launch files upload as two categories instead of the
 *   second replacing the first (codeql-action rejects two runs with one
 *   category in a delivery).
 * - Every rule carries `shortDescription`, `fullDescription`, `help` (text and
 *   markdown), `defaultConfiguration.level`, and `properties.precision` /
 *   `problem.severity` / `tags`. No `security-severity`: these are not security
 *   rules, and GitHub reserves that field for them.
 * - Each result carries `partialFingerprints.primaryLocationLineHash` (GitHub's
 *   own algorithm, sarifFingerprint.ts) and `neurarchFinding/v1` (ours, the
 *   baseline key), so an API upload deduplicates like an Action upload.
 * - A waived finding stays in the file with a `suppressions` entry carrying the
 *   owner, the reason and the expiry, rather than vanishing: the record of what
 *   was accepted, by whom and until when, is the point of a waiver.
 * - With a baseline, results carry `baselineState` (`new` / `unchanged`), and
 *   unchanged ones are left out unless `includeExisting` (`--all`).
 */
import { anchorLine, type ChangedLines } from './anchor';
import { allLineHashes } from './sarifFingerprint';
import { PIN_RULE_META } from './pinCheck';
import type { Judged, RuleLevel } from './types';

export const SARIF_SCHEMA = 'https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json';

export interface SarifInput {
  /** `layout`, `serve-check`, `check` (the main path). */
  command: string;
  model?: string;
  /** The file the run was checked from, repo-relative. */
  source?: string;
  /** The policy file, repo-relative, when one was read. */
  policyFile?: string;
  judged: Judged[];
  changed?: ChangedLines;
  includeExisting?: boolean;
  toolVersion: string;
  /** Read a repo-relative file for anchoring and line hashes; undefined when absent. */
  readText: (path: string) => string | undefined;
}

const LEVEL: Record<RuleLevel, 'error' | 'warning' | 'note' | 'none'> = { block: 'error', warn: 'warning', info: 'note', off: 'none' };
const PROBLEM: Record<RuleLevel, 'error' | 'warning' | 'recommendation'> = { block: 'error', warn: 'warning', info: 'recommendation', off: 'recommendation' };

/** Derived from config arithmetic: very high. A memory peak is an estimate with a calibrated error: high. */
const PRECISION: Record<string, string> = { layout: 'very-high', serve: 'very-high', 'data-fit': 'very-high', lint: 'very-high', change: 'high', memory: 'high', budget: 'very-high', policy: 'very-high', admission: 'high', pin: 'high' };

/** What each checker is, for a rule's fullDescription: the numbers belong to the result, not the rule. */
const CHECKER_TEXT: Record<string, string> = {
  layout: 'Parallel layout pre-check: TP / PP / DP / CP / EP legality against the model, per-stage balance and memory, derived from the config, not timed.',
  serve: 'Serving launch pre-check (vLLM, SGLang, llama.cpp): parallelism, context length, weights plus KV cache per GPU, dtype and quantization against the card, chat template and sampler defaults, derived from the config files.',
  'data-fit': 'Data fit pre-check: the data the job feeds (sequence length, tokenizer, labels, image size, channels) against what the config accepts. A failure crashes on the first batch.',
  memory: 'Memory plan: the predicted training or inference peak, with the policy headroom, against the card. An estimate with a calibrated error, not a measurement.',
  lint: 'Graph lint over the model reconstructed from config.json.',
  change: 'Change record gate (LoRA, quantization, serving card) over the base model.',
  budget: 'Budget line from the repository policy file (.neurarch.yml).',
  policy: 'The repository policy file itself: waivers that expired, have no owner, or took a default expiry.',
  admission: 'Admission verdict from a scheduler hook (SkyPilot, SLURM).',
  pin: 'Hugging Face download pinning (neurarch pin-check), aligned with Bandit B615: a download without a commit sha loads whatever the branch points at when the job runs.',
};

const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 80) || 'run';
const humanize = (rule: string) => {
  const [ns, id] = rule.split('/');
  return `${ns}: ${(id ?? '').replace(/-/g, ' ')}`;
};

export function buildSarif(input: SarifInput): Record<string, unknown> {
  const shown = input.judged.filter((j) => j.effective !== 'off' && (input.includeExisting || j.baseline !== 'existing'));

  const ruleIds = [...new Set(shown.map((j) => j.rule))].sort();
  const rules = ruleIds.map((id) => {
    const first = shown.find((j) => j.rule === id)!;
    const level = first.effective;
    const meta = (PIN_RULE_META as Record<string, { code: string; bandit: string; summary: string } | undefined>)[id];
    const full = `${CHECKER_TEXT[first.checker] ?? 'Neurarch pre-check.'} Rule ${id}${meta ? ` (${meta.code}). ${meta.summary}` : '.'}`;
    const help = [`Example from this run: ${first.title}.`, first.detail ?? null, first.fix ? `Fix: ${first.fix}` : null].filter(Boolean).join('\n\n');
    return {
      id,
      name: id.replace(/[/-](\w)/g, (_, c: string) => c.toUpperCase()),
      shortDescription: { text: humanize(id) },
      fullDescription: { text: full },
      help: { text: help, markdown: `**${humanize(id)}**\n\n${help}\n\nSeverity in this repo is set by \`.neurarch.yml\` (\`rules: { ${id}: off | info | warn | block }\`).` },
      defaultConfiguration: { level: LEVEL[level] },
      ...(meta ? { helpUri: 'https://www.neurarch.com/changes-feeds/' } : {}),
      properties: { precision: PRECISION[first.checker] ?? 'high', 'problem.severity': PROBLEM[level], tags: ['neurarch', first.checker, ...(meta ? [meta.code, `bandit-${meta.bandit}`, 'external/cwe/cwe-494'] : [])] },
    };
  });
  const ruleIndex = new Map(ruleIds.map((id, i) => [id, i]));

  const texts = new Map<string, string | undefined>();
  const text = (p: string) => { if (!texts.has(p)) texts.set(p, input.readText(p)); return texts.get(p); };
  const hashes = new Map<string, Map<number, string>>();
  const hashOf = (p: string, line: number) => {
    const t = text(p);
    if (t == null) return undefined;
    if (!hashes.has(p)) hashes.set(p, allLineHashes(t));
    return hashes.get(p)!.get(line);
  };

  const results = shown.map((j) => {
    let uri: string | undefined;
    let line: number | undefined;
    if (j.path && j.line) { uri = j.path; line = j.line; }
    else if (j.path ?? input.source) {
      uri = j.path ?? input.source!;
      line = anchorLine(j.rule, j.model ?? input.model, text(uri), input.changed?.get(uri)).line;
    } else if (input.policyFile) { uri = input.policyFile; line = 1; }
    const lh = uri && line ? hashOf(uri, line) : undefined;
    const msg = [j.title, j.fix ? `Fix: ${j.fix}` : null, j.waiver ? `Waived by ${j.waiver.owner} until ${j.waiver.expires}: ${j.waiver.reason}` : null].filter(Boolean).join(' ');
    return {
      ruleId: j.rule,
      ruleIndex: ruleIndex.get(j.rule),
      level: LEVEL[j.effective],
      message: { text: msg },
      locations: uri
        ? [{ physicalLocation: { artifactLocation: { uri }, region: { startLine: line ?? 1 } } }]
        : [{ logicalLocations: [{ name: j.model ?? input.model ?? 'model', kind: 'module' }] }],
      partialFingerprints: { ...(lh ? { primaryLocationLineHash: lh } : {}), 'neurarchFinding/v1': j.fingerprint },
      ...(j.baseline ? { baselineState: j.baseline === 'existing' ? 'unchanged' : 'new' } : {}),
      ...(j.waiver
        ? { suppressions: [{ kind: j.waiver.kind === 'inline' ? 'inSource' : 'external', status: 'accepted', justification: `${j.waiver.reason} (owner ${j.waiver.owner}, expires ${j.waiver.expires})` }] }
        : {}),
      properties: { checker: j.checker, ...(j.model ?? input.model ? { model: j.model ?? input.model } : {}), checkerSeverity: j.severity },
    };
  });

  const scope = slug(input.source ?? input.model ?? 'run');
  return {
    $schema: SARIF_SCHEMA,
    version: '2.1.0',
    runs: [{
      tool: { driver: { name: 'neurarch', informationUri: 'https://neurarch.com', semanticVersion: input.toolVersion, rules } },
      automationDetails: { id: `neurarch/${input.command}/${scope}/` },
      results,
      ...(input.policyFile ? { properties: { policyFile: input.policyFile } } : {}),
    }],
  };
}
