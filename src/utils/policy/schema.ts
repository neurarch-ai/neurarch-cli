/**
 * `.neurarch.yml` v1: the JSON Schema that is published at
 * https://neurarch.com/schema/neurarch-policy-v1.json, and the reader that
 * enforces the same contract at run time with messages a person can act on.
 *
 * Two validators of one format drift, so `schema.test.ts` runs a battery of
 * documents through both this reader and Ajv over the published schema and
 * requires the same verdict, and `public/schema/neurarch-policy-v1.json` is
 * rebuilt in memory and diffed (`npm run build:policy-schema` writes it).
 *
 * The shape borrows ideas, not code: `version` from Socket's `socket.yml`,
 * waiver fields from Trivy's `.trivyignore.yaml` and Snyk's `.snyk` (both
 * Apache-2.0), `extends` grammar designed here after Renovate's (AGPL-3.0,
 * read for design only).
 */
import type { RuleLevel, WaiverInput } from './types';

export const SCHEMA_ID = 'https://neurarch.com/schema/neurarch-policy-v1.json';
export const POLICY_FILE_NAMES = ['.neurarch.yml', '.neurarch.yaml'] as const;

/** `<checker>/<rule>`, `<checker>/*`, or `*`. Rule ids are lowercase, digits, `-` and `.`. */
export const RULE_KEY = /^(\*|[a-z][a-z0-9-]*\/(\*|[a-z0-9][a-z0-9.-]*))$/;
export const DATE = /^\d{4}-\d{2}-\d{2}$/;
const LEVELS: RuleLevel[] = ['off', 'info', 'warn', 'block'];
const PRESET_REF = /^(neurarch>[a-z0-9-]+|local>.+|github>[\w.-]+\/[\w.-]+(\/\/[^#\s]+)?(#[^\s]+)?)$/;

export const POLICY_SCHEMA = {
  $schema: 'http://json-schema.org/draft-07/schema#',
  $id: SCHEMA_ID,
  title: 'Neurarch policy file (.neurarch.yml)',
  description: 'What the Neurarch pre-checks treat as blocking in this repository: rule severities, budget lines, defaults, presets, and waivers that carry an owner and an expiry.',
  type: 'object',
  additionalProperties: false,
  required: ['version'],
  properties: {
    $schema: { type: 'string' },
    version: { const: 1, description: 'Schema version. Only 1 exists.' },
    extends: {
      description: 'Presets merged before this file, in order; this file wins. `neurarch>recommended`, `local>path/to/preset.yml`, `github>org/repo//path.yml#tag`.',
      oneOf: [
        { type: 'string', pattern: PRESET_REF.source },
        { type: 'array', items: { type: 'string', pattern: PRESET_REF.source } },
      ],
    },
    ignore_presets: {
      type: 'array',
      items: { type: 'string' },
      description: 'Preset references to skip wherever they appear in the extends chain.',
    },
    defaults: {
      type: 'object',
      additionalProperties: false,
      properties: {
        gpu: { type: 'string', description: 'Card a check assumes when the command names none, e.g. h100.' },
        cards: { type: 'array', items: { type: 'string' }, description: 'The fleet: the cards a fit is judged against.' },
        headroom: { type: 'number', minimum: 1, maximum: 2, description: 'Multiplier on a predicted peak before it is compared with a card (default 1.15).' },
        seq_len: { type: 'integer', minimum: 1, description: 'Tokens per sample a check assumes when the command names none.' },
        modelaudit: { type: 'boolean', description: 'Run ModelAudit (promptfoo/modelaudit, when it is installed) over the weights scan and gate find on this machine, as if --modelaudit were given. --no-modelaudit turns it off for one run.' },
      },
    },
    rules: {
      type: 'object',
      description: 'Severity per rule id: off, info, warn or block. Keys are `<checker>/<rule>`, `<checker>/*` or `*`; the most specific key wins.',
      propertyNames: { pattern: RULE_KEY.source },
      additionalProperties: { enum: LEVELS },
    },
    budget: {
      type: 'object',
      additionalProperties: false,
      properties: {
        max_params: {
          description: 'Largest parameter count a model may have, as a number or 8B / 800M / 1.5e9.',
          oneOf: [{ type: 'number', exclusiveMinimum: 0 }, { type: 'string', pattern: '^\\d+(\\.\\d+)?\\s*([kKmMbBtT]|e\\d+)?$' }],
        },
        max_cost_per_run_usd: { type: 'number', exclusiveMinimum: 0, description: 'Largest quoted cost of one run, in USD at list price.' },
        cards_allowed: { type: 'array', items: { type: 'string' }, description: 'Cards a job may request. `a100` allows every A100.' },
      },
    },
    engines: {
      type: 'array',
      items: { enum: ['vllm', 'sglang', 'llamacpp'] },
      description: 'Serving engines a launch may use. Absent or empty: any.',
    },
    renamed_rules: {
      type: 'object',
      description: 'Old rule id -> new rule id, so a rename never invalidates a waiver or an override.',
      propertyNames: { pattern: RULE_KEY.source },
      additionalProperties: { type: 'string', pattern: RULE_KEY.source },
    },
    waivers: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['rule'],
        properties: {
          rule: { type: 'string', pattern: RULE_KEY.source },
          model: { type: 'string', description: 'Glob over the model id.' },
          path: { type: 'string', description: 'Glob over the repo-relative source path.' },
          cluster: { type: 'string', description: 'Glob over the cluster name.' },
          reason: { type: 'string', description: 'Why this is accepted. A waiver with no reason does not apply.' },
          owner: { type: 'string', description: 'Who renews or removes it. A waiver with no owner does not apply.' },
          created: { type: 'string', description: 'YYYY-MM-DD. When absent: the git blame date of the line, else the first run that saw it (recorded).' },
          expires: { type: 'string', description: 'YYYY-MM-DD, last day the waiver applies. Absent or unreadable: created + 30 days, never forever.' },
        },
      },
    },
  },
} as const;

export interface RawWaiver {
  rule: string;
  model?: string;
  path?: string;
  cluster?: string;
  reason?: string;
  owner?: string;
  created?: string;
  expires?: string;
}

/** One policy document as written (a file or a preset), validated, not yet merged. */
export interface PolicyDoc {
  version: 1;
  extends: string[];
  ignore_presets: string[];
  defaults: { gpu?: string; cards?: string[]; headroom?: number; seq_len?: number; modelaudit?: boolean };
  rules: Record<string, RuleLevel>;
  budget: { max_params?: number; max_cost_per_run_usd?: number; cards_allowed?: string[] };
  engines?: string[];
  renamed_rules: Record<string, string>;
  waivers: Array<RawWaiver & { line?: number }>;
}

/** `8B` -> 8e9. Null for anything else. */
export function parseCount(v: unknown): number | null {
  if (typeof v === 'number') return Number.isFinite(v) && v > 0 ? v : null;
  if (typeof v !== 'string') return null;
  const m = /^(\d+(?:\.\d+)?)\s*([kKmMbBtT]|e\d+)?$/.exec(v.trim());
  if (!m) return null;
  const n = Number(m[1]);
  const s = m[2];
  if (!s) return n;
  if (s[0] === 'e') return n * 10 ** Number(s.slice(1));
  return n * { k: 1e3, m: 1e6, b: 1e9, t: 1e12 }[s.toLowerCase() as 'k' | 'm' | 'b' | 't'];
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const strList = (v: unknown) => Array.isArray(v) && v.every((x) => typeof x === 'string');

/** A date as YAML may hand it over (string, or a Date from a 1.1 timestamp). */
export function dateString(v: unknown): string | undefined {
  if (v instanceof Date && !Number.isNaN(v.getTime())) return v.toISOString().slice(0, 10);
  if (typeof v === 'string') return v.trim();
  return undefined;
}

/** A real calendar date in YYYY-MM-DD, not just the shape. */
export function isValidDate(s: string | undefined): s is string {
  if (!s || !DATE.test(s)) return false;
  const d = new Date(`${s}T00:00:00Z`);
  return !Number.isNaN(d.getTime()) && d.toISOString().slice(0, 10) === s;
}

/**
 * Validate a parsed document. Errors are fatal (the file is not used: a
 * policy half-read is a policy nobody wrote). `waiverLines[i]` is the 1-based
 * line of waiver i when the caller has it.
 *
 * Dates are NOT errors here: an unreadable `expires` is a waiver with a
 * defaulted expiry and a finding, decided in waivers.ts, because refusing the
 * whole file over one bad date would turn every other rule off.
 */
export function readPolicyDoc(raw: unknown, waiverLines: number[] = []): { doc?: PolicyDoc; errors: string[] } {
  const errors: string[] = [];
  if (!isObj(raw)) return { errors: ['the file is not a mapping (expected `version: 1` and keys under it)'] };
  const known = Object.keys(POLICY_SCHEMA.properties);
  for (const k of Object.keys(raw)) if (!known.includes(k)) errors.push(`unknown key \`${k}\` (known: ${known.filter((x) => x !== '$schema').join(', ')})`);
  if (raw.version !== 1) errors.push(`\`version\` must be 1, got ${JSON.stringify(raw.version)}`);

  let ext: string[] = [];
  if (raw.extends != null) {
    if (typeof raw.extends === 'string') ext = [raw.extends];
    else if (strList(raw.extends)) ext = raw.extends as string[];
    else errors.push('`extends` must be a preset reference or a list of them');
    for (const e of ext) if (!PRESET_REF.test(e)) errors.push(`\`extends\`: ${JSON.stringify(e)} is not a preset reference (neurarch>name, local>path, github>org/repo//path#tag)`);
  }
  if (raw.ignore_presets != null && !strList(raw.ignore_presets)) errors.push('`ignore_presets` must be a list of strings');

  const defaults: PolicyDoc['defaults'] = {};
  if (raw.defaults != null) {
    if (!isObj(raw.defaults)) errors.push('`defaults` must be a mapping');
    else {
      const d = raw.defaults;
      for (const k of Object.keys(d)) if (!['gpu', 'cards', 'headroom', 'seq_len', 'modelaudit'].includes(k)) errors.push(`\`defaults\`: unknown key \`${k}\` (gpu, cards, headroom, seq_len, modelaudit)`);
      if (d.gpu != null) { if (typeof d.gpu === 'string') defaults.gpu = d.gpu; else errors.push('`defaults.gpu` must be a string'); }
      if (d.cards != null) { if (strList(d.cards)) defaults.cards = d.cards as string[]; else errors.push('`defaults.cards` must be a list of card names'); }
      if (d.headroom != null) {
        if (typeof d.headroom === 'number' && d.headroom >= 1 && d.headroom <= 2) defaults.headroom = d.headroom;
        else errors.push('`defaults.headroom` must be a number from 1 to 2');
      }
      if (d.modelaudit != null) { if (typeof d.modelaudit === 'boolean') defaults.modelaudit = d.modelaudit; else errors.push('`defaults.modelaudit` must be true or false'); }
      if (d.seq_len != null) {
        if (Number.isInteger(d.seq_len) && (d.seq_len as number) >= 1) defaults.seq_len = d.seq_len as number;
        else errors.push('`defaults.seq_len` must be a positive integer');
      }
    }
  }

  const rules: Record<string, RuleLevel> = {};
  if (raw.rules != null) {
    if (!isObj(raw.rules)) errors.push('`rules` must be a mapping of rule id to off | info | warn | block');
    else for (const [k, v] of Object.entries(raw.rules)) {
      if (!RULE_KEY.test(k)) { errors.push(`\`rules\`: ${JSON.stringify(k)} is not a rule id (checker/rule, checker/*, or *)`); continue; }
      if (!LEVELS.includes(v as RuleLevel)) { errors.push(`\`rules.${k}\` must be one of off, info, warn, block; got ${JSON.stringify(v)}`); continue; }
      rules[k] = v as RuleLevel;
    }
  }

  const budget: PolicyDoc['budget'] = {};
  if (raw.budget != null) {
    if (!isObj(raw.budget)) errors.push('`budget` must be a mapping');
    else {
      const b = raw.budget;
      for (const k of Object.keys(b)) if (!['max_params', 'max_cost_per_run_usd', 'cards_allowed'].includes(k)) errors.push(`\`budget\`: unknown key \`${k}\` (max_params, max_cost_per_run_usd, cards_allowed)`);
      if (b.max_params != null) {
        const n = parseCount(b.max_params);
        if (n == null) errors.push(`\`budget.max_params\` must be a count like 8B, 800M or 8000000000; got ${JSON.stringify(b.max_params)}`);
        else budget.max_params = n;
      }
      if (b.max_cost_per_run_usd != null) {
        if (typeof b.max_cost_per_run_usd === 'number' && b.max_cost_per_run_usd > 0) budget.max_cost_per_run_usd = b.max_cost_per_run_usd;
        else errors.push('`budget.max_cost_per_run_usd` must be a positive number');
      }
      if (b.cards_allowed != null) { if (strList(b.cards_allowed)) budget.cards_allowed = b.cards_allowed as string[]; else errors.push('`budget.cards_allowed` must be a list of card names'); }
    }
  }

  let engines: string[] | undefined;
  if (raw.engines != null) {
    if (!strList(raw.engines)) errors.push('`engines` must be a list (vllm, sglang, llamacpp)');
    else {
      engines = (raw.engines as string[]);
      for (const e of engines) if (!['vllm', 'sglang', 'llamacpp'].includes(e)) errors.push(`\`engines\`: unknown engine ${JSON.stringify(e)} (vllm, sglang, llamacpp)`);
    }
  }

  const renamed: Record<string, string> = {};
  if (raw.renamed_rules != null) {
    if (!isObj(raw.renamed_rules)) errors.push('`renamed_rules` must be a mapping of old id to new id');
    else for (const [k, v] of Object.entries(raw.renamed_rules)) {
      if (!RULE_KEY.test(k) || typeof v !== 'string' || !RULE_KEY.test(v)) errors.push(`\`renamed_rules\`: ${k} -> ${JSON.stringify(v)} must map a rule id to a rule id`);
      else renamed[k] = v;
    }
  }

  const waivers: PolicyDoc['waivers'] = [];
  if (raw.waivers != null) {
    if (!Array.isArray(raw.waivers)) errors.push('`waivers` must be a list');
    else raw.waivers.forEach((w, i) => {
      const at = `\`waivers[${i}]\`${waiverLines[i] ? ` (line ${waiverLines[i]})` : ''}`;
      if (!isObj(w)) { errors.push(`${at} must be a mapping`); return; }
      for (const k of Object.keys(w)) if (!['rule', 'model', 'path', 'cluster', 'reason', 'owner', 'created', 'expires'].includes(k)) errors.push(`${at}: unknown key \`${k}\``);
      if (typeof w.rule !== 'string' || !RULE_KEY.test(w.rule)) { errors.push(`${at}: \`rule\` must be a rule id (checker/rule)`); return; }
      for (const k of ['model', 'path', 'cluster', 'reason', 'owner'] as const) {
        if (w[k] != null && typeof w[k] !== 'string') errors.push(`${at}: \`${k}\` must be a string`);
      }
      waivers.push({
        rule: w.rule,
        model: w.model as string | undefined,
        path: w.path as string | undefined,
        cluster: w.cluster as string | undefined,
        reason: w.reason as string | undefined,
        owner: w.owner as string | undefined,
        created: dateString(w.created),
        expires: dateString(w.expires),
        line: waiverLines[i],
      });
    });
  }

  if (errors.length) return { errors };
  return {
    errors,
    doc: {
      version: 1,
      extends: ext,
      ignore_presets: (raw.ignore_presets as string[] | undefined) ?? [],
      defaults,
      rules,
      budget,
      engines,
      renamed_rules: renamed,
      waivers,
    },
  };
}

/** The waiver shape the engine takes, from a document entry. */
export function waiverFromDoc(w: PolicyDoc['waivers'][number], origin: WaiverInput['origin']): WaiverInput {
  const { line, ...rest } = w;
  return { ...rest, origin: { ...origin, line: line ?? origin.line } };
}
